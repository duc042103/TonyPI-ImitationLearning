"""Train an ACT policy on the TonyPi stair-climbing LeRobot dataset (v3.0 format).

Based on lerobot/examples/training/train_policy.py, with full TensorBoard logging:
  train/*   loss, l1_loss, kld_loss, grad_norm, lr, epoch
  perf/*    steps_per_sec, data_time, gpu_mem
  val/*     l1_loss on held-out episodes (every --val_freq steps)
  images/*  sample camera frames
  params/*, grads/*  histograms

Usage:
    python train_tonypi_act.py
    python train_tonypi_act.py --steps 30000 --batch_size 32
    tensorboard --logdir /home/pai/Downloads/outputs --port 6006
"""

import argparse
import random
import time
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from lerobot.configs import FeatureType
from lerobot.datasets import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.policies import make_pre_post_processors
from lerobot.policies.act import ACTConfig, ACTPolicy
from lerobot.utils.feature_utils import dataset_to_policy_features


def make_loader(ds, args, train, device):
    return torch.utils.data.DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=train,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=train,
        persistent_workers=train and args.num_workers > 0,
    )


@torch.no_grad()
def validate(policy, loader, preprocessor, max_batches):
    policy.eval()
    tot, n = 0.0, 0
    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        loss, _ = policy.forward(preprocessor(batch))
        tot += loss.item()
        n += 1
    policy.train()
    return tot / max(n, 1)


def save(policy, pre, post, path):
    policy.save_pretrained(path)
    pre.save_pretrained(path)
    post.save_pretrained(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="/home/pai/Downloads/v2-30")
    p.add_argument("--repo_id", default="local/tonypi_stairs_v2")
    p.add_argument("--output", default="/home/pai/Downloads/outputs/tonypi_act_v2-30")
    p.add_argument("--steps", type=int, default=30000)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--chunk_size", type=int, default=30)  # fps=15 -> 2 s horizon
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--log_freq", type=int, default=50)
    p.add_argument("--tb_freq", type=int, default=10)
    p.add_argument("--val_freq", type=int, default=500)
    p.add_argument("--val_episodes", type=int, default=3)
    p.add_argument("--img_freq", type=int, default=2000)
    p.add_argument("--hist_freq", type=int, default=1000)
    p.add_argument("--save_freq", type=int, default=5000)
    p.add_argument("--seed", type=int, default=1000)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    meta = LeRobotDatasetMetadata(args.repo_id, root=args.root)
    features = dataset_to_policy_features(meta.features)
    output_features = {k: f for k, f in features.items() if f.type is FeatureType.ACTION}
    # ACT uses observation.state + camera images (imu / command are not consumed by ACT).
    input_features = {
        k: f for k, f in features.items() if k == "observation.state" or f.type is FeatureType.VISUAL
    }
    print("inputs :", {k: f.shape for k, f in input_features.items()})
    print("outputs:", {k: f.shape for k, f in output_features.items()})

    cfg = ACTConfig(
        input_features=input_features,
        output_features=output_features,
        chunk_size=args.chunk_size,
        n_action_steps=args.chunk_size,
        optimizer_lr=args.lr,
        device=str(device),
    )
    policy = ACTPolicy(cfg)
    policy.train().to(device)
    preprocessor, postprocessor = make_pre_post_processors(cfg, dataset_stats=meta.stats)

    # Train / validation split by episode.
    all_eps = list(range(meta.total_episodes))
    random.Random(args.seed).shuffle(all_eps)
    val_eps = sorted(all_eps[: args.val_episodes])
    train_eps = sorted(all_eps[args.val_episodes :])
    print("train episodes:", train_eps)
    print("val episodes  :", val_eps)

    delta_timestamps = {"action": [i / meta.fps for i in cfg.action_delta_indices]}
    train_ds = LeRobotDataset(args.repo_id, root=args.root, episodes=train_eps, delta_timestamps=delta_timestamps)
    val_ds = (
        LeRobotDataset(args.repo_id, root=args.root, episodes=val_eps, delta_timestamps=delta_timestamps)
        if val_eps
        else None
    )
    print(f"train frames={train_ds.num_frames}  val frames={val_ds.num_frames if val_ds else 0}  fps={meta.fps}")

    optimizer = cfg.get_optimizer_preset().build(policy.get_optim_params())
    train_loader = make_loader(train_ds, args, True, device)
    val_loader = make_loader(val_ds, args, False, device) if val_ds else None
    steps_per_epoch = len(train_loader)

    writer = SummaryWriter(log_dir=str(out / "tensorboard"))
    writer.add_text(
        "config",
        "```\n" + "\n".join(f"{k}: {v}" for k, v in vars(args).items())
        + f"\ntrain_episodes: {train_eps}\nval_episodes: {val_eps}\n"
        + f"params: {sum(p.numel() for p in policy.parameters())/1e6:.1f}M\n```",
        0,
    )

    step, done = 0, False
    t_start = time.time()
    t_last, data_t = time.time(), 0.0
    t_data = time.time()
    while not done:
        for batch in train_loader:
            data_t += time.time() - t_data
            if step % args.img_freq == 0:
                for k in input_features:
                    if k.startswith("observation.images"):
                        writer.add_images(f"images/{k}", batch[k][:4].float().clamp(0, 1), step)

            batch = preprocessor(batch)
            loss, info = policy.forward(batch)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), 10.0).item()
            if step % args.hist_freq == 0:
                for n, prm in policy.named_parameters():
                    if prm.requires_grad and prm.grad is not None:
                        writer.add_histogram(f"params/{n}", prm.detach().float().cpu(), step)
                        writer.add_histogram(f"grads/{n}", prm.grad.detach().float().cpu(), step)
            optimizer.step()
            optimizer.zero_grad()
            step += 1

            if step % args.tb_freq == 0 or step == 1:
                now = time.time()
                writer.add_scalar("train/loss", loss.item(), step)
                for k, v in (info or {}).items():
                    if isinstance(v, (int, float)):
                        writer.add_scalar(f"train/{k}", v, step)
                writer.add_scalar("train/grad_norm", grad_norm, step)
                writer.add_scalar("train/lr", optimizer.param_groups[0]["lr"], step)
                writer.add_scalar("train/epoch", step / steps_per_epoch, step)
                if step > 1:
                    sps = args.tb_freq / (now - t_last)
                    writer.add_scalar("perf/steps_per_sec", sps, step)
                    writer.add_scalar("perf/eta_minutes", (args.steps - step) / sps / 60, step)
                    writer.add_scalar("perf/elapsed_minutes", (now - t_start) / 60, step)
                    writer.add_scalar("perf/data_time_per_step", data_t / args.tb_freq, step)
                if device.type == "cuda":
                    writer.add_scalar("perf/gpu_mem_gb", torch.cuda.max_memory_allocated() / 1e9, step)
                t_last, data_t = now, 0.0

            if step % args.log_freq == 0 or step == 1:
                el = time.time() - t_start
                eta = el / step * (args.steps - step)
                print(
                    f"step {step}/{args.steps} loss {loss.item():.4f} grad {grad_norm:.2f} "
                    f"| elapsed {el/60:.1f}m ETA {eta/60:.1f}m "
                    f"(done ~{time.strftime('%H:%M', time.localtime(time.time() + eta))})",
                    flush=True,
                )

            if val_loader and step % args.val_freq == 0:
                v = validate(policy, val_loader, preprocessor, max_batches=40)
                writer.add_scalar("val/l1_loss", v, step)
                print(f"  [val] step {step} l1_loss {v:.4f}", flush=True)
                t_last = time.time()

            if step % args.save_freq == 0:
                save(policy, preprocessor, postprocessor, out / f"step_{step}")
            writer.flush() if step % 100 == 0 else None
            if step >= args.steps:
                done = True
                break
            t_data = time.time()

    save(policy, preprocessor, postprocessor, out)
    writer.close()
    print("saved to", out)


if __name__ == "__main__":
    main()
