"""Export a LeRobot ACT checkpoint to a single ONNX file for the TonyPi (Pi) deploy.

The ONNX graph contains normalisation + model + un-normalisation:
    inputs : state  (1,16) raw servo pulses
             head   (1,3,480,640) RGB float in [0,1]
             leg    (1,3,640,480) RGB float in [0,1]
    output : actions (1,chunk,16) raw servo pulses

Usage: python export_act_onnx.py [--ckpt DIR] [--out FILE]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from safetensors.torch import load_file

from lerobot.configs import FeatureType
from lerobot.datasets import LeRobotDatasetMetadata
from lerobot.policies import make_pre_post_processors
from lerobot.policies.act import ACTConfig, ACTPolicy
from lerobot.utils.feature_utils import dataset_to_policy_features


class Wrapper(nn.Module):
    def __init__(self, policy, stats, cams):
        super().__init__()
        self.m = policy.model
        self.cams = cams

        def buf(name, x):
            self.register_buffer(name, torch.tensor(np.asarray(x), dtype=torch.float32))

        buf("s_mean", stats["observation.state"]["mean"])
        buf("s_std", stats["observation.state"]["std"])
        buf("a_mean", stats["action"]["mean"])
        buf("a_std", stats["action"]["std"])
        for c in cams:
            k = f"observation.images.{c}"
            buf(f"{c}_mean", np.asarray(stats[k]["mean"]).reshape(1, 3, 1, 1))
            buf(f"{c}_std", np.asarray(stats[k]["std"]).reshape(1, 3, 1, 1))

    def forward(self, state, head, leg):
        imgs = {"head": head, "leg": leg}
        batch = {
            "observation.state": (state - self.s_mean) / (self.s_std + 1e-8),
            "observation.images": [
                (imgs[c] - getattr(self, f"{c}_mean")) / (getattr(self, f"{c}_std") + 1e-8) for c in self.cams
            ],
        }
        a = self.m(batch)[0]
        return a * self.a_std + self.a_mean


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/home/pai/Downloads/outputs/tonypi_act_v2-30")
    ap.add_argument("--root", default="/home/pai/Downloads/v2-30")
    ap.add_argument("--repo_id", default="local/tonypi_stairs_v2")
    ap.add_argument("--out", default="/home/pai/Downloads/outputs/tonypi_act_v2-30/act_tonypi.onnx")
    args = ap.parse_args()

    # NOTE: ACTPolicy.from_pretrained() breaks on Python 3.14 (draccus), so rebuild the config
    # the same way train_tonypi_act.py did and load the weights directly.
    meta = LeRobotDatasetMetadata(args.repo_id, root=args.root)
    features = dataset_to_policy_features(meta.features)
    out_f = {k: f for k, f in features.items() if f.type is FeatureType.ACTION}
    in_f = {k: f for k, f in features.items() if k == "observation.state" or f.type is FeatureType.VISUAL}
    saved = json.loads((Path(args.ckpt) / "config.json").read_text())
    cfg = ACTConfig(input_features=in_f, output_features=out_f, chunk_size=saved["chunk_size"],
                    n_action_steps=saved["n_action_steps"], device="cpu")
    policy = ACTPolicy(cfg)
    policy.load_state_dict(load_file(Path(args.ckpt) / "model.safetensors"))
    policy.cpu().eval()
    cams = [k.split(".")[-1] for k in cfg.image_features]
    assert cams == ["head", "leg"], cams
    w = Wrapper(policy, meta.stats, cams).eval()

    shapes = {c: cfg.image_features[f"observation.images.{c}"].shape for c in cams}
    state = torch.tensor(np.asarray(meta.stats["observation.state"]["mean"]), dtype=torch.float32)[None]
    head = torch.rand(1, *shapes["head"])
    leg = torch.rand(1, *shapes["leg"])

    # Reference: the real LeRobot pre/post-processing + policy.
    pre, post = make_pre_post_processors(cfg, dataset_stats=meta.stats)
    with torch.no_grad():
        ref = post(policy.predict_action_chunk(pre({
            "observation.state": state[0], "observation.images.head": head[0], "observation.images.leg": leg[0],
        })))
        mine = w(state, head, leg)
    ref = ref.reshape(mine.shape)
    print("wrapper vs lerobot pipeline max|diff| =", (ref - mine).abs().max().item())

    torch.onnx.export(
        w, (state, head, leg), args.out,
        input_names=["state", "head", "leg"], output_names=["actions"],
        opset_version=18, dynamo=False,
    )
    print("exported", args.out)

    import onnxruntime as ort

    sess = ort.InferenceSession(args.out, providers=["CPUExecutionProvider"])
    o = sess.run(None, {"state": state.numpy(), "head": head.numpy(), "leg": leg.numpy()})[0]
    print("onnx vs torch max|diff| =", np.abs(o - mine.numpy()).max())

    a_min = np.asarray(meta.stats["action"]["min"]).tolist()
    a_max = np.asarray(meta.stats["action"]["max"]).tolist()
    Path(args.out).with_suffix(".json").write_text(json.dumps({
        "fps": meta.fps, "chunk_size": cfg.chunk_size, "action_min": a_min, "action_max": a_max,
        "action_names": meta.features["action"]["names"],
        "cams": cams, "img_shapes": {c: list(shapes[c]) for c in cams},
    }, indent=1))
    print("meta ->", Path(args.out).with_suffix(".json"))


if __name__ == "__main__":
    main()
