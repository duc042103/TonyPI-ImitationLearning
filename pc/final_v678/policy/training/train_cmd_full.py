"""Train a command classifier (action-group level) for TonyPi from the v2-30 cache.

Input : head + leg image (cached 112x112 RGB) + servo state (16)
Output: command id (the action group the robot should run next)

Split : val episodes 9, 18, 23 (same as the joint-space ACT run). Rest = train.
Log   : TensorBoard in <out>/tensorboard  (loss, acc, per-class recall, lr, confusion)
Usage : python train_cmd_classifier.py --epochs 8
"""
import argparse
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torch.utils.tensorboard import SummaryWriter

NAMES = {0: 'none', 1: 'go_forward', 2: 'back_fast', 3: 'left_move', 4: 'right_move',
         5: 'turn_left', 6: 'turn_right', 7: 'stand', 8: 'climb_stairs',
         9: 'turn_left_small_step', 10: 'turn_right_small_step', 11: 'down_floor'}
VAL_EPS = [9, 18, 23]
RESNET = os.path.expanduser('~/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth')


class Net(nn.Module):
    def __init__(self, n_cls):
        super().__init__()
        bb = torchvision.models.resnet18(weights=None)
        bb.load_state_dict(torch.load(RESNET, map_location='cpu'))
        bb.fc = nn.Identity()
        self.bb = bb                      # shared backbone for both cameras
        self.cam_emb = nn.Parameter(torch.zeros(2, 512))
        self.state = nn.Sequential(nn.Linear(16, 64), nn.ReLU(), nn.Linear(64, 64))
        self.head = nn.Sequential(nn.Linear(512 * 2 + 64, 256), nn.ReLU(), nn.Dropout(0.3),
                                  nn.Linear(256, n_cls))

    def forward(self, head, leg, state):
        # head and leg have different H/W at full resolution -> run backbone separately
        z = torch.cat([self.bb(head), self.bb(leg), self.state(state)], 1)
        return self.head(z)


class Cat:
    """Ghep 2 memmap (cung shape tru so frame) ma khong copy: H[idx] lay tu dung file."""
    def __init__(self, a, b):
        self.a, self.b, self.na = a, b, len(a)
        self.shape = (len(a) + len(b),) + a.shape[1:]

    def __getitem__(self, idx):
        idx = np.asarray(idx)
        out = np.empty((len(idx),) + self.a.shape[1:], np.uint8)
        m = idx < self.na
        out[m] = self.a[idx[m]]
        out[~m] = self.b[idx[~m] - self.na]
        return out


def to_tensor(x, dev, aug=False):
    x = torch.from_numpy(x).to(dev, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
    if aug:
        B = x.shape[0]
        # brightness/contrast jitter + small random shift
        x = x * (0.8 + 0.4 * torch.rand(B, 1, 1, 1, device=dev))
        x = x + 0.08 * (torch.rand(B, 3, 1, 1, device=dev) - 0.5)
        H, W = x.shape[2], x.shape[3]
        pad = 12
        x = F.pad(x, (pad, pad, pad, pad), mode='replicate')
        i, j = np.random.randint(0, 2 * pad + 1, 2)
        x = x[:, :, i:i + H, j:j + W]
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    return (x.clamp(0, 1) - mean) / std


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', default='/home/pai/Downloads/cache_full_v2_30')
    ap.add_argument('--out', default='/home/pai/Downloads/outputs/cmd_classifier')
    ap.add_argument('--epochs', type=int, default=8)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--cache2', default='', help='cache thu hai (vd v4_cmd): episode cua no luon nam trong train')
    ap.add_argument('--balance', default='sqrt', choices=['sqrt', 'full', 'sampler'],
                    help='sqrt: trong so can bang can bac hai (cu); full: nghich dao tan suat day du; '
                         'sampler: lay mau can bang theo lop, loss khong trong so')
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    dev = torch.device('cuda')

    c = lambda n: np.load(os.path.join(args.cache, n + '.npy'), mmap_mode='r')
    H = np.load(os.path.join(args.cache, 'imgs_head.npy'), mmap_mode='r')   # full-res, read from disk
    L = np.load(os.path.join(args.cache, 'imgs_leg.npy'), mmap_mode='r')
    S = np.asarray(c('state')).astype(np.float32)
    Y = np.asarray(c('command')).astype(np.int64)
    E = np.asarray(c('episode'))
    if args.cache2:
        c2 = lambda n: np.load(os.path.join(args.cache2, n + '.npy'), mmap_mode='r')
        n1 = len(S)
        H = Cat(H, c2('imgs_head'))
        L = Cat(L, c2('imgs_leg'))
        S = np.concatenate([S, np.asarray(c2('state')).astype(np.float32)])
        Y = np.concatenate([Y, np.asarray(c2('command')).astype(np.int64)])
        E = np.concatenate([E, np.asarray(c2('episode'))])
        print('cache1 frames', n1, 'cache2 frames', len(S) - n1)

    ids = sorted(np.unique(Y).tolist())            # command ids present in data
    to_idx = {k: i for i, k in enumerate(ids)}
    Yi = np.array([to_idx[k] for k in Y], np.int64)
    s_mean, s_std = S.mean(0), S.std(0) + 1e-6
    Sn = (S - s_mean) / s_std
    tr = np.where(~np.isin(E, VAL_EPS))[0]
    va = np.where(np.isin(E, VAL_EPS))[0]
    print('classes:', [NAMES[k] for k in ids])
    print('train frames', len(tr), 'val frames', len(va))

    cnt = np.bincount(Yi[tr], minlength=len(ids)).astype(np.float32)
    inv = cnt.sum() / (len(ids) * np.maximum(cnt, 1))          # full inverse frequency
    # 'full' bi gioi han ty le toi da 10x so voi lop nho nhat: trong so nghich dao day du lam loss sup do
    w = inv ** 0.5 if args.balance == 'sqrt' else np.clip(inv / inv.min(), 1, 10)
    if args.balance == 'sampler':
        w = np.ones_like(inv)                                  # sampler da can bang, loss khong can
    w = torch.tensor(w / w.mean(), device=dev, dtype=torch.float32)
    print('class weights:', dict(zip([NAMES[k] for k in ids], w.cpu().numpy().round(2))))

    net = Net(len(ids)).to(dev).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * (len(tr) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)
    writer = SummaryWriter(log_dir=os.path.join(args.out, 'tensorboard'))
    writer.add_text('config', str(vars(args)) + f'\nclasses: {[NAMES[k] for k in ids]}', 0)

    def evaluate():
        net.eval()
        preds = []
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            for i in range(0, len(va), 64):
                b = va[i:i + 64]
                out = net(to_tensor(H[b], dev), to_tensor(L[b], dev),
                          torch.from_numpy(Sn[b]).to(dev))
                preds.append(out.float().argmax(1).cpu().numpy())
        net.train()
        p = np.concatenate(preds)
        return p, (p == Yi[va]).mean()

    step, best = 0, -1
    t0 = time.time()
    for ep in range(args.epochs):
        if args.balance == 'sampler':
            pw = (1.0 / cnt)[Yi[tr]]                           # moi frame co xac suat ~ 1/(so frame cua lop)
            perm = np.random.choice(tr, size=len(tr), replace=True, p=pw / pw.sum())
        else:
            perm = np.random.permutation(tr)
        for i in range(0, len(perm) - args.batch + 1, args.batch):
            b = np.sort(perm[i:i + args.batch])
            with torch.autocast('cuda', dtype=torch.bfloat16):
                out = net(to_tensor(H[b], dev, True), to_tensor(L[b], dev, True),
                          torch.from_numpy(Sn[b]).to(dev) + 0.05 * torch.randn(len(b), 16, device=dev))
                loss = F.cross_entropy(out.float(), torch.from_numpy(Yi[b]).to(dev),
                                       weight=w, label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            if step % 20 == 0:
                writer.add_scalar('train/loss', loss.item(), step)
                writer.add_scalar('train/lr', sched.get_last_lr()[0], step)
        pred, acc = evaluate()
        yv = Yi[va]
        recalls = []
        for k, name in enumerate(NAMES[x] for x in ids):
            m = yv == k
            r = float((pred[m] == k).mean()) if m.any() else float('nan')
            if m.any():
                recalls.append(r)
            writer.add_scalar(f'val_recall/{name}', r, step)
        macro = float(np.mean(recalls))
        writer.add_scalar('val/acc', acc, step)
        writer.add_scalar('val/macro_recall', macro, step)
        print(f'epoch {ep+1}/{args.epochs}  loss {loss.item():.3f}  val_acc {acc:.3f}  '
              f'val_macro_recall {macro:.3f}  ({(time.time()-t0)/60:.1f} min)', flush=True)
        if macro > best:
            best = macro
            torch.save({'model': net.state_dict(), 'ids': ids, 'names': [NAMES[k] for k in ids],
                        's_mean': s_mean, 's_std': s_std}, os.path.join(args.out, 'best.pt'))
    # confusion matrix of the best checkpoint
    ck = torch.load(os.path.join(args.out, 'best.pt'), weights_only=False)
    net.load_state_dict(ck['model'])
    pred, acc = evaluate()
    n = len(ids)
    cm = np.zeros((n, n), int)
    for t, p in zip(Yi[va], pred):
        cm[t, p] += 1
    print('\nconfusion (rows=true, cols=pred):')
    print('%-22s' % '' + ' '.join('%6s' % NAMES[k][:6] for k in ids))
    for i, k in enumerate(ids):
        print('%-22s' % NAMES[k] + ' '.join('%6d' % x for x in cm[i]))
    print('best macro recall %.3f  acc %.3f' % (best, acc))
    true_cnt = np.bincount(Yi[va], minlength=n)
    pred_cnt = np.bincount(pred, minlength=n)
    print('\nval distribution   true vs predicted:')
    for i, k in enumerate(ids):
        print('%-22s %6d %6d' % (NAMES[k], true_cnt[i], pred_cnt[i]))
    writer.close()


if __name__ == '__main__':
    main()

