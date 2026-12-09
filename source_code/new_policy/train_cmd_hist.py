"""Train bo chon ACTION GROUP cho TonyPi tu: anh head + anh leg + LICH SU action group.

    Dau vao : head  (anh camera dau)
              leg   (anh camera chan)
              hist  K action group DA CHAY gan nhat (moi nhat o cuoi), vd [climb_stairs, go_forward]
    Dau ra  : action group nen chay TIEP THEO (logits tren cac lop)
    (KHONG dung servo state / IMU)

Du lieu: cache full-res tao boi cache_full_v2_30.py / cache_full_v4_cmd.py
    (imgs_head.npy, imgs_leg.npy, command.npy, episode.npy; frame xep theo thu tu thoi gian)

Cach tao nhan va lich su tu cot `command` (theo tung episode):
  - Moi doan lien tiep cung 1 lenh (khac 'none') = 1 lan chay action group.
    go_forward / back_fast (giu nut, chay lap) duoc tach thanh tung vong (CYCLE_S),
    nen trong luc di thang, lich su se co go_forward -> model hoc duoc "di tiep".
  - hist cua 1 frame = K lan chay da XONG truoc frame do ('none' bi bo qua).
    Dau episode chua co gi -> dien token START.
  - --label next (mac dinh): frame 'none' nam trong khoang nghi ngan (<= --max-gap s) giua 2 lenh
    duoc gan nhan = lenh SAP chay. Day dung la luc robot dung yen cho quyet dinh, giong luc deploy.
    Khoang nghi dai hon / cuoi episode giu nhan 'none'. --label current = nhan goc cua dataset.

Chong viec model chi hoc thuoc chuoi lenh ma bo qua anh: --hist-dropout (thay ngau nhien
1 phan lich su bang token MASK khi train). Log them val/acc_no_hist (che het lich su) de biet
model dua vao anh bao nhieu.

    python train_cmd_hist.py --cache /home/pai/Downloads/cache_full_v2_30 \
        --cache2 /home/pai/Downloads/cache_full_v4_cmd --out outputs/cmd_hist --epochs 20
    tensorboard --logdir outputs/cmd_hist/tensorboard
    # chi xuat lai ONNX tu best.pt:
    python train_cmd_hist.py --out outputs/cmd_hist --export-only

Ket qua trong --out: best.pt, cmd_hist_tonypi.onnx + cmd_hist_tonypi.json (chep ca 2 sang Pi).
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

# Giong record_newformat.py (them moi o CUOI de giu chi so cu)
COMMANDS = ['none', 'go_forward', 'back_fast', 'left_move', 'right_move',
            'turn_left', 'turn_right', 'stand', 'climb_stairs',
            'turn_left_small_step', 'turn_right_small_step', 'down_floor']
NONE = 0
START = len(COMMANDS)          # chua co lenh nao (dau episode)
MASK = len(COMMANDS) + 1       # lich su bi che (hist-dropout luc train)
VOCAB = len(COMMANDS) + 2
CONTINUOUS = {'go_forward': 0.5, 'back_fast': 1.0}   # lenh chay lap: do dai 1 vong (s), lay tu file .d6a
VAL_EPS = [9, 18, 23]
RESNET = os.path.expanduser('~/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth')
IM_MEAN = [0.485, 0.456, 0.406]
IM_STD = [0.229, 0.224, 0.225]


# ---------------------------------------------------------------- nhan + lich su
def segments(c):
    """[(cmd, start, end)] cac doan lien tiep cung gia tri."""
    cut = np.flatnonzero(np.diff(c)) + 1
    return [(int(c[s]), int(s), int(e)) for s, e in zip(np.r_[0, cut], np.r_[cut, len(c)])]


def build_labels_and_history(cmd, ep, K, fps, label_mode='next', max_gap=1.0):
    """Tra ve (label (N,), hist (N,K)) cho cac frame xep theo thoi gian, nhom theo episode."""
    N = len(cmd)
    label = cmd.astype(np.int64).copy()
    hist = np.full((N, K), START, np.int64)
    gap_frames = int(round(max_gap * fps))
    ep_cut = np.flatnonzero(np.diff(ep)) + 1
    for a, b in zip(np.r_[0, ep_cut], np.r_[ep_cut, N]):
        c = cmd[a:b]
        segs = segments(c)
        done = []                                          # cac lan chay da xong
        for i, (k, s, e) in enumerate(segs):
            if k == NONE:
                h = done[-K:]
                if h:
                    hist[a + s:a + e, K - len(h):] = h
                if label_mode == 'next' and i + 1 < len(segs) and (e - s) <= gap_frames:
                    label[a + s:a + e] = segs[i + 1][0]
                continue
            cyc = CONTINUOUS.get(COMMANDS[k]) if k < len(COMMANDS) else None
            cyc_f = max(1, int(round(cyc * fps))) if cyc else None
            for t in range(s, e):
                n_done = (t - s) // cyc_f if cyc_f else 0
                h = (done + [k] * n_done)[-K:]
                if h:
                    hist[a + t, K - len(h):] = h
            done += [k] * (max(1, int(round((e - s) / cyc_f))) if cyc_f else 1)
    return label, hist


# ---------------------------------------------------------------- model
class Net(nn.Module):
    def __init__(self, n_cls, K, emb=32, pretrained=True):
        super().__init__()
        bb = torchvision.models.resnet18(weights=None)
        if not pretrained:
            pass                                           # nap trong so tu checkpoint sau
        elif os.path.exists(RESNET):
            bb.load_state_dict(torch.load(RESNET, map_location='cpu'))
        else:
            try:
                bb = torchvision.models.resnet18(weights='IMAGENET1K_V1')
            except Exception as ex:  # khong co mang: train tu dau
                print('!!! khong tai duoc ResNet18 ImageNet (%s) -> khoi tao ngau nhien' % ex)
        bb.fc = nn.Identity()
        self.bb = bb                                       # dung chung cho 2 camera
        self.K = K
        self.emb = nn.Embedding(VOCAB, emb)
        self.hist = nn.Sequential(nn.Linear(K * emb, 64), nn.ReLU(), nn.Linear(64, 64))
        self.head = nn.Sequential(nn.Linear(512 * 2 + 64, 256), nn.ReLU(), nn.Dropout(0.3),
                                  nn.Linear(256, n_cls))

    def forward(self, head, leg, hist):
        h = self.hist(self.emb(hist).flatten(1))           # giu thu tu vi tri trong lich su
        return self.head(torch.cat([self.bb(head), self.bb(leg), h], 1))


class Wrap(nn.Module):
    """Do thi ONNX: anh RGB 0..255 (1,3,H,W) + hist int64 (1,K) -> logits."""
    def __init__(self, net):
        super().__init__()
        self.net = net
        self.register_buffer('m', torch.tensor(IM_MEAN).view(1, 3, 1, 1))
        self.register_buffer('s', torch.tensor(IM_STD).view(1, 3, 1, 1))

    def forward(self, head, leg, hist):
        return self.net((head / 255.0 - self.m) / self.s, (leg / 255.0 - self.m) / self.s, hist)


# ---------------------------------------------------------------- du lieu
class Cat:
    """Ghep 2 memmap ma khong copy."""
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


def to_tensor(x, dev, hw, aug=False):
    x = torch.from_numpy(np.ascontiguousarray(x)).to(dev, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
    if tuple(x.shape[2:]) != tuple(hw):
        x = F.interpolate(x, size=hw, mode='bilinear', antialias=True, align_corners=False)
    if aug:
        B = x.shape[0]
        x = x * (0.8 + 0.4 * torch.rand(B, 1, 1, 1, device=dev))          # do sang / tuong phan
        x = x + 0.08 * (torch.rand(B, 3, 1, 1, device=dev) - 0.5)          # lech mau
        H, W = x.shape[2], x.shape[3]
        pad = max(2, int(round(0.025 * max(H, W))))
        x = F.pad(x, (pad, pad, pad, pad), mode='replicate')
        i, j = np.random.randint(0, 2 * pad + 1, 2)
        x = x[:, :, i:i + H, j:j + W]                                     # dich anh nho
    m = torch.tensor(IM_MEAN, device=dev).view(1, 3, 1, 1)
    s = torch.tensor(IM_STD, device=dev).view(1, 3, 1, 1)
    return (x.clamp(0, 1) - m) / s


def load(cache):
    c = lambda n: np.load(os.path.join(cache, n + '.npy'), mmap_mode='r')
    return c('imgs_head'), c('imgs_leg'), np.asarray(c('command')).astype(np.int64), np.asarray(c('episode'))


# ---------------------------------------------------------------- export
def export(out_dir):
    ck = torch.load(os.path.join(out_dir, 'best.pt'), map_location='cpu', weights_only=False)
    a = ck['args']
    net = Net(len(ck['ids']), a['hist_len'], pretrained=False)
    net.load_state_dict(ck['model'])
    w = Wrap(net).eval()
    (hh, hw_), (lh, lw) = ck['img_hw']['head'], ck['img_hw']['leg']
    head = torch.rand(1, 3, hh, hw_) * 255
    leg = torch.rand(1, 3, lh, lw) * 255
    hist = torch.full((1, a['hist_len']), START, dtype=torch.int64)
    onnx_path = os.path.join(out_dir, 'cmd_hist_tonypi.onnx')
    torch.onnx.export(w, (head, leg, hist), onnx_path, input_names=['head', 'leg', 'hist'],
                      output_names=['logits'], opset_version=17, dynamo=False)
    import onnxruntime as ort
    sess = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
    o = sess.run(None, {'head': head.numpy(), 'leg': leg.numpy(), 'hist': hist.numpy()})[0]
    with torch.no_grad():
        print('onnx vs torch max|diff| = %.2e' % np.abs(o - w(head, leg, hist).numpy()).max())
    meta = {'classes': ck['names'], 'class_ids': ck['ids'], 'commands': COMMANDS,
            'start_token': START, 'hist_len': a['hist_len'], 'skip_none_in_hist': True,
            'continuous': list(CONTINUOUS), 'fps': a['fps'],
            'img_hw': {'head': [hh, hw_], 'leg': [lh, lw]}, 'input_range': 'RGB 0..255, NCHW float32'}
    json.dump(meta, open(os.path.splitext(onnx_path)[0] + '.json', 'w'), indent=1)
    print('exported', onnx_path, '+ .json')


# ---------------------------------------------------------------- train
def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument('--cache', default='/home/pai/Downloads/cache_full_v2_30')
    ap.add_argument('--cache2', default='', help='cache thu hai (vd cache_full_v4_cmd): luon nam trong train')
    ap.add_argument('--out', default='/home/pai/Downloads/outputs/cmd_hist')
    ap.add_argument('--val-eps', default=','.join(map(str, VAL_EPS)))
    ap.add_argument('--hist-len', type=int, default=3, help='K: so action group gan nhat dua vao model')
    ap.add_argument('--hist-dropout', type=float, default=0.25, help='xac suat che moi o lich su khi train')
    ap.add_argument('--label', default='next', choices=['next', 'current'])
    ap.add_argument('--max-gap', type=float, default=1.0, help='khoang none <= bao nhieu giay thi gan nhan lenh sau')
    ap.add_argument('--fps', type=float, default=15)
    ap.add_argument('--img-scale', type=float, default=1.0, help='0.5 = train/deploy o nua do phan giai (nhanh hon tren Pi)')
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--balance', default='sqrt', choices=['sqrt', 'full', 'sampler'])
    ap.add_argument('--export-only', action='store_true')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.export_only:
        return export(args.out)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    amp = dev.type == 'cuda'
    from torch.utils.tensorboard import SummaryWriter

    # ---- du lieu: nhan + lich su tinh RIENG cho tung cache (moi cache co episode rieng)
    H, L, C, E = load(args.cache)
    Y, Hs = build_labels_and_history(C, E, args.hist_len, args.fps, args.label, args.max_gap)
    if args.cache2:
        H2, L2, C2, E2 = load(args.cache2)
        if np.isin(np.unique(E2), np.unique(E)).any():
            raise SystemExit('episode id cua cache2 trung cache1 -> tao cache2 voi --offset')
        Y2, Hs2 = build_labels_and_history(C2, E2, args.hist_len, args.fps, args.label, args.max_gap)
        print('cache1 frames', len(Y), 'cache2 frames', len(Y2))
        H, L = Cat(H, H2), Cat(L, L2)
        Y, Hs, E = np.concatenate([Y, Y2]), np.concatenate([Hs, Hs2]), np.concatenate([E, E2])
    img_hw = {'head': tuple(int(round(x * args.img_scale)) for x in H.shape[1:3]),
              'leg': tuple(int(round(x * args.img_scale)) for x in L.shape[1:3])}
    print('kich thuoc anh vao model:', img_hw)

    ids = sorted(np.unique(Y).tolist())
    to_idx = {k: i for i, k in enumerate(ids)}
    Yi = np.array([to_idx[k] for k in Y], np.int64)
    names = [COMMANDS[k] for k in ids]
    val_eps = [int(x) for x in args.val_eps.split(',') if x != '']
    tr = np.where(~np.isin(E, val_eps))[0]
    va = np.where(np.isin(E, val_eps))[0]
    print('classes:', names)
    print('train frames', len(tr), 'val frames', len(va))
    if len(va) == 0:
        raise SystemExit('Khong co frame validation: kiem tra --val-eps')

    cnt = np.bincount(Yi[tr], minlength=len(ids)).astype(np.float32)
    inv = cnt.sum() / (len(ids) * np.maximum(cnt, 1))
    w = inv ** 0.5 if args.balance == 'sqrt' else np.clip(inv / inv.min(), 1, 10)
    if args.balance == 'sampler':
        w = np.ones_like(inv)
    w = torch.tensor(w / w.mean(), device=dev, dtype=torch.float32)
    print('so frame / lop (train):', dict(zip(names, cnt.astype(int))))

    net = Net(len(ids), args.hist_len).to(dev).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = max(1, args.epochs * (len(tr) // args.batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)
    writer = SummaryWriter(log_dir=os.path.join(args.out, 'tensorboard'))
    writer.add_text('config', str(vars(args)) + f'\nclasses: {names}', 0)

    def batch_tensors(b, aug):
        hist = torch.from_numpy(Hs[b]).to(dev)
        if aug and args.hist_dropout > 0:
            hist = torch.where(torch.rand(hist.shape, device=dev) < args.hist_dropout,
                               torch.full_like(hist, MASK), hist)
        return to_tensor(H[b], dev, img_hw['head'], aug), to_tensor(L[b], dev, img_hw['leg'], aug), hist

    def evaluate(mask_hist=False):
        net.eval()
        preds = []
        with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
            for i in range(0, len(va), 64):
                hd, lg, hist = batch_tensors(va[i:i + 64], False)
                if mask_hist:
                    hist = torch.full_like(hist, MASK)
                preds.append(net(hd, lg, hist).float().argmax(1).cpu().numpy())
        net.train()
        p = np.concatenate(preds)
        return p, float((p == Yi[va]).mean())

    step, best, t0 = 0, -1.0, time.time()
    for ep in range(args.epochs):
        if args.balance == 'sampler':
            pw = (1.0 / np.maximum(cnt, 1))[Yi[tr]]
            perm = np.random.choice(tr, size=len(tr), replace=True, p=pw / pw.sum())
        else:
            perm = np.random.permutation(tr)
        for i in range(0, len(perm) - args.batch + 1, args.batch):
            b = np.sort(perm[i:i + args.batch])
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
                out = net(*batch_tensors(b, True))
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
        _, acc_nh = evaluate(mask_hist=True)
        yv = Yi[va]
        recalls = []
        for k, name in enumerate(names):
            m = yv == k
            if m.any():
                r = float((pred[m] == k).mean())
                recalls.append(r)
                writer.add_scalar(f'val_recall/{name}', r, step)
        macro = float(np.mean(recalls))
        writer.add_scalar('val/acc', acc, step)
        writer.add_scalar('val/macro_recall', macro, step)
        writer.add_scalar('val/acc_no_hist', acc_nh, step)
        print(f'epoch {ep + 1}/{args.epochs}  loss {loss.item():.3f}  val_acc {acc:.3f}  '
              f'macro_recall {macro:.3f}  acc_no_hist {acc_nh:.3f}  ({(time.time() - t0) / 60:.1f} min)',
              flush=True)
        if macro > best:
            best = macro
            torch.save({'model': net.state_dict(), 'ids': ids, 'names': names,
                        'img_hw': {k: list(v) for k, v in img_hw.items()},
                        'args': {'hist_len': args.hist_len, 'fps': args.fps, 'label': args.label}},
                       os.path.join(args.out, 'best.pt'))

    # ---- confusion matrix cua best
    ck = torch.load(os.path.join(args.out, 'best.pt'), map_location=dev, weights_only=False)
    net.load_state_dict(ck['model'])
    pred, acc = evaluate()
    n = len(ids)
    cm = np.zeros((n, n), int)
    for t, p in zip(Yi[va], pred):
        cm[t, p] += 1
    print('\nconfusion (hang = that, cot = du doan):')
    print('%-22s' % '' + ' '.join('%6s' % s[:6] for s in names))
    for i in range(n):
        print('%-22s' % names[i] + ' '.join('%6d' % x for x in cm[i]))
    print('best macro recall %.3f  acc %.3f' % (best, acc))
    writer.close()
    export(args.out)


if __name__ == '__main__':
    main()
