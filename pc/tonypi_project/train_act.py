#!/usr/bin/env python3
# coding=utf8
"""
Train ACT (Action Chunking with Transformers) tren dataset TonyPi (LeRobot v3.0
ghi boi record_newformat.py). Chay tren PC co GPU.

Kien truc giong lerobot/policies/act/modeling_act.py:
  - ResNet18 (ImageNet, FrozenBatchNorm) dung chung cho moi camera
  - Transformer encoder (4 lop) + decoder (1 lop), du doan 1 "chunk" action
  - CVAE: encoder (4 lop) nen chuoi action thanh latent z (chi dung khi train)
  - Loss = L1(action) + kl_weight * KL

Cai dat tren PC:
    pip install torch torchvision opencv-python pandas pyarrow tensorboard matplotlib av

Chay:
    python train_act.py --data /duong/dan/climb_stairs --out runs/act_stairs
    # xem tien trinh (cua so khac):
    tensorboard --logdir runs        -> mo http://localhost:6006

Ket qua trong --out:
    best.pt / last.pt / step_XXXXXX.pt   checkpoint (model + config + thong ke chuan hoa)
    metrics.csv                         loss theo step
    tb/                                 log tensorboard (loss, lr, grad, bieu do du doan)
Chep best.pt (hoac last.pt) sang robot va chay deploy_act.py.
"""
import os
import sys
import json
import math
import time
import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision.ops.misc import FrozenBatchNorm2d

EPISODES_META = 'meta/episodes/chunk-000/file-000.parquet'
DATA_PATH = 'data/chunk-{c:03d}/file-{f:03d}.parquet'
VIDEO_PATH = 'videos/{k}/chunk-{c:03d}/file-{f:03d}.mp4'
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# =====================================================================
#                               MODEL
# =====================================================================
def sinusoid_1d(n, d):
    pos = torch.arange(n, dtype=torch.float32)[:, None]
    i = torch.arange(d, dtype=torch.float32)[None, :]
    ang = pos / torch.pow(10000.0, 2 * (i // 2) / d)
    out = torch.zeros(n, d)
    out[:, 0::2] = torch.sin(ang[:, 0::2])
    out[:, 1::2] = torch.cos(ang[:, 1::2])
    return out


class SinePos2D(nn.Module):
    """Positional embedding 2D kieu DETR cho feature map (B,C,H,W) -> (1,2*d,H,W)."""

    def __init__(self, d):
        super().__init__()
        self.d = d

    def forward(self, x):
        h, w = x.shape[-2:]
        y = torch.arange(1, h + 1, dtype=torch.float32, device=x.device)[:, None].expand(h, w)
        xx = torch.arange(1, w + 1, dtype=torch.float32, device=x.device)[None, :].expand(h, w)
        eps, scale = 1e-6, 2 * math.pi
        y = y / (h + eps) * scale
        xx = xx / (w + eps) * scale
        t = torch.arange(self.d, dtype=torch.float32, device=x.device)
        t = 10000 ** (2 * (t // 2) / self.d)
        px, py = xx[..., None] / t, y[..., None] / t
        px = torch.stack((px[..., 0::2].sin(), px[..., 1::2].cos()), -1).flatten(2)
        py = torch.stack((py[..., 0::2].sin(), py[..., 1::2].cos()), -1).flatten(2)
        return torch.cat((py, px), -1).permute(2, 0, 1)[None]


class EncoderLayer(nn.Module):
    def __init__(self, d, heads, ff, p):
        super().__init__()
        self.attn = nn.MultiheadAttention(d, heads, dropout=p)
        self.l1, self.l2 = nn.Linear(d, ff), nn.Linear(ff, d)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.d0, self.d1, self.d2 = nn.Dropout(p), nn.Dropout(p), nn.Dropout(p)

    def forward(self, x, pos, pad=None):
        q = k = x + pos
        x = self.n1(x + self.d1(self.attn(q, k, x, key_padding_mask=pad)[0]))
        return self.n2(x + self.d2(self.l2(self.d0(F.relu(self.l1(x))))))


class Encoder(nn.Module):
    def __init__(self, n, d, heads, ff, p):
        super().__init__()
        self.layers = nn.ModuleList([EncoderLayer(d, heads, ff, p) for _ in range(n)])

    def forward(self, x, pos, pad=None):
        for l in self.layers:
            x = l(x, pos, pad)
        return x


class DecoderLayer(nn.Module):
    def __init__(self, d, heads, ff, p):
        super().__init__()
        self.sa = nn.MultiheadAttention(d, heads, dropout=p)
        self.ca = nn.MultiheadAttention(d, heads, dropout=p)
        self.l1, self.l2 = nn.Linear(d, ff), nn.Linear(ff, d)
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.d0, self.d1, self.d2, self.d3 = (nn.Dropout(p) for _ in range(4))

    def forward(self, x, mem, qpos, mpos):
        q = k = x + qpos
        x = self.n1(x + self.d1(self.sa(q, k, x)[0]))
        x = self.n2(x + self.d2(self.ca(x + qpos, mem + mpos, mem)[0]))
        return self.n3(x + self.d3(self.l2(self.d0(F.relu(self.l1(x))))))


class ACT(nn.Module):
    """Dau vao: state (B,S) raw, imu (B,6) raw, imgs list[(B,3,H,W) RGB 0..1].
    Chuan hoa nam BEN TRONG model (buffer) -> deploy chi can dua du lieu tho."""

    def __init__(self, cfg, stats=None, pretrained=True):
        super().__init__()
        self.cfg = cfg
        d = cfg['dim']
        S, A, C = cfg['state_dim'], cfg['action_dim'], cfg['chunk_size']
        self.use_imu = cfg['use_imu']

        weights = 'IMAGENET1K_V1' if pretrained else None
        rn = torchvision.models.resnet18(weights=weights, norm_layer=FrozenBatchNorm2d)
        self.backbone = nn.Sequential(*list(rn.children())[:-2])   # -> (B,512,h,w)
        self.img_proj = nn.Conv2d(512, d, 1)
        self.pos2d = SinePos2D(d // 2)

        # CVAE encoder
        self.vae_cls = nn.Embedding(1, d)
        self.vae_state = nn.Linear(S, d)
        self.vae_action = nn.Linear(A, d)
        self.vae_enc = Encoder(cfg['vae_layers'], d, cfg['heads'], cfg['ff'], cfg['dropout'])
        self.latent_proj = nn.Linear(d, 2 * cfg['latent_dim'])
        self.register_buffer('vae_pos', sinusoid_1d(2 + C, d)[:, None, :])

        # encoder / decoder chinh
        self.latent_in = nn.Linear(cfg['latent_dim'], d)
        self.state_in = nn.Linear(S, d)
        self.imu_in = nn.Linear(6, d) if self.use_imu else None
        self.pos1d = nn.Embedding(3 if self.use_imu else 2, d)
        self.encoder = Encoder(cfg['enc_layers'], d, cfg['heads'], cfg['ff'], cfg['dropout'])
        self.decoder = nn.ModuleList([DecoderLayer(d, cfg['heads'], cfg['ff'], cfg['dropout'])
                                      for _ in range(cfg['dec_layers'])])
        self.dec_norm = nn.LayerNorm(d)
        self.query_pos = nn.Embedding(C, d)
        self.head = nn.Linear(d, A)

        # chuan hoa
        def buf(name, v, n):
            v = torch.zeros(n) if v is None else torch.as_tensor(v, dtype=torch.float32)
            self.register_buffer(name, v)
        st = stats or {}
        buf('state_mean', st.get('state_mean'), S)
        buf('state_std', st.get('state_std', [1.0] * S), S)
        buf('action_mean', st.get('action_mean'), A)
        buf('action_std', st.get('action_std', [1.0] * A), A)
        buf('imu_mean', st.get('imu_mean'), 6)
        buf('imu_std', st.get('imu_std', [1.0] * 6), 6)
        self.register_buffer('img_mean', torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer('img_std', torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def norm_action(self, a):
        return (a - self.action_mean) / self.action_std

    def unnorm_action(self, a):
        return a * self.action_std + self.action_mean

    def forward(self, state, imgs, imu=None, actions=None, is_pad=None):
        B = state.shape[0]
        C = self.cfg['chunk_size']
        s = (state - self.state_mean) / self.state_std

        # ---- latent z ----
        if actions is not None:
            a = self.norm_action(actions)
            tok = torch.cat([self.vae_cls.weight[None].expand(B, 1, -1),
                             self.vae_state(s)[:, None], self.vae_action(a)], 1).transpose(0, 1)
            pad = None
            if is_pad is not None:
                pad = torch.cat([torch.zeros(B, 2, dtype=torch.bool, device=s.device), is_pad], 1)
            out = self.vae_enc(tok, self.vae_pos, pad)[0]
            mu, logvar = self.latent_proj(out).chunk(2, -1)
            z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
        else:
            mu = logvar = None
            z = torch.zeros(B, self.cfg['latent_dim'], device=s.device)

        # ---- token cho encoder ----
        toks = [self.latent_in(z), self.state_in(s)]
        if self.use_imu:
            toks.append(self.imu_in((imu - self.imu_mean) / self.imu_std))
        toks = torch.stack(toks, 0)                               # (n,B,d)
        pos = self.pos1d.weight[:, None, :].expand(-1, B, -1)
        img_toks, img_pos = [], []
        for im in imgs:
            f = self.backbone((im - self.img_mean) / self.img_std)
            p = self.pos2d(f).to(f.dtype)
            f = self.img_proj(f)
            img_toks.append(f.flatten(2).permute(2, 0, 1))          # (hw,B,d)
            img_pos.append(p.flatten(2).permute(2, 0, 1).expand(-1, B, -1))
        x = torch.cat([toks] + img_toks, 0)
        xpos = torch.cat([pos] + img_pos, 0)
        mem = self.encoder(x, xpos)

        # ---- decoder ----
        qpos = self.query_pos.weight[:, None, :].expand(-1, B, -1)
        y = torch.zeros_like(qpos)
        for l in self.decoder:
            y = l(y, mem, qpos, xpos)
        y = self.dec_norm(y).transpose(0, 1)                     # (B,C,d)
        return self.head(y), mu, logvar                          # action da chuan hoa

    @torch.no_grad()
    def predict(self, state, imgs, imu=None):
        """Tra ve chunk action THO (don vi pulse servo) (B,C,A)."""
        pred, _, _ = self.forward(state, imgs, imu)
        return self.unnorm_action(pred)


def build_model(ckpt, device='cpu'):
    """Tao model tu checkpoint (dung cho deploy)."""
    m = ACT(ckpt['config'], ckpt['stats'], pretrained=False)
    m.load_state_dict(ckpt['model'])
    return m.to(device).eval()


# =====================================================================
#                               DATA
# =====================================================================
def decode_video(path, size):
    """Doc mp4 -> list anh RGB uint8 da resize ve size=(W,H)."""
    import cv2
    frames = []
    try:
        import av
        with av.open(path) as c:
            for fr in c.decode(video=0):
                im = fr.to_ndarray(format='rgb24')
                frames.append(cv2.resize(im, size, interpolation=cv2.INTER_AREA))
        return frames
    except ImportError:
        pass
    cap = cv2.VideoCapture(path)
    while True:
        ok, im = cap.read()
        if not ok:
            break
        frames.append(cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), size,
                                 interpolation=cv2.INTER_AREA))
    cap.release()
    return frames


class TonyPiDataset(torch.utils.data.Dataset):
    def __init__(self, root, cams, img_scale, chunk, cache_dir, episodes=None, augment=False):
        self.root, self.chunk, self.augment = root, chunk, augment
        info = json.load(open(os.path.join(root, 'meta', 'info.json')))
        meta = pd.read_parquet(os.path.join(root, EPISODES_META))
        if episodes is not None:
            meta = meta[meta['episode_index'].isin(episodes)]
        all_cams = [k for k, v in info['features'].items() if v['dtype'] == 'video']
        self.cams = [k for k in all_cams if k.split('.')[-1] in cams or k in cams]
        if not self.cams:
            raise SystemExit('Khong tim thay camera %s trong dataset (co: %s)' % (cams, all_cams))
        self.sizes = {}
        for k in self.cams:
            h, w = info['features'][k]['shape'][:2]
            self.sizes[k] = (int(round(w * img_scale)), int(round(h * img_scale)))

        states, actions, imus, self.index, self.ep_range = [], [], [], [], {}
        g = 0
        for _, row in meta.iterrows():
            ep = int(row['episode_index'])
            df = pd.read_parquet(os.path.join(root, DATA_PATH.format(
                c=int(row['data/chunk_index']), f=int(row['data/file_index']))))
            n = len(df)
            states.append(np.stack(df['observation.state'].values).astype(np.float32))
            actions.append(np.stack(df['action'].values).astype(np.float32))
            imus.append(np.stack(df['observation.imu'].values).astype(np.float32))
            self.ep_range[ep] = (g, g + n)
            self.index += [(ep, g + i) for i in range(n)]
            g += n
        self.N = g
        self.state = np.concatenate(states)
        self.action = np.concatenate(actions)
        self.imu = np.concatenate(imus)
        self.meta = meta
        self.cache = {k: self._build_cache(k, cache_dir) for k in self.cams}
        self.mm = {}

    def _build_cache(self, key, cache_dir):
        """Giai ma video 1 lan -> file .u8 (memmap) de doc nhanh khi train."""
        W, H = self.sizes[key]
        os.makedirs(cache_dir, exist_ok=True)
        import hashlib
        eps = os.path.abspath(self.root) + ':' + '-'.join(str(e) for e in sorted(self.ep_range))
        tag = '%s_%dx%d_%s' % (key.split('.')[-1], W, H, hashlib.md5(eps.encode()).hexdigest()[:10])
        path = os.path.join(cache_dir, tag + '.u8')
        done = path + '.done'
        if os.path.exists(done):
            return path
        print('[data] Giai ma video %s -> %s (%dx%d), chi lam 1 lan...' % (key, path, W, H))
        mm = np.memmap(path, dtype=np.uint8, mode='w+', shape=(self.N, H, W, 3))
        t = time.time()
        for _, row in self.meta.iterrows():
            ep = int(row['episode_index'])
            a, b = self.ep_range[ep]
            vp = os.path.join(self.root, VIDEO_PATH.format(
                k=key, c=int(row['videos/%s/chunk_index' % key]),
                f=int(row['videos/%s/file_index' % key])))
            frames = decode_video(vp, (W, H))
            if len(frames) < b - a:
                print('  [CANH BAO] ep%d %s: video %d frame < data %d frame -> lap frame cuoi'
                      % (ep, key, len(frames), b - a))
                frames += [frames[-1]] * (b - a - len(frames))
            mm[a:b] = np.stack(frames[:b - a])
        mm.flush()
        del mm
        open(done, 'w').write('ok')
        print('[data] xong sau %.0fs' % (time.time() - t))
        return path

    def stats(self):
        def ms(x):
            return x.mean(0).tolist(), np.maximum(x.std(0), 1e-2).tolist()
        sm, ss = ms(self.state)
        am, as_ = ms(self.action)
        im, is_ = ms(self.imu)
        return {'state_mean': sm, 'state_std': ss, 'action_mean': am, 'action_std': as_,
                'imu_mean': im, 'imu_std': is_,
                'action_min': self.action.min(0).tolist(), 'action_max': self.action.max(0).tolist()}

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        ep, g = self.index[i]
        a, b = self.ep_range[ep]
        end = min(g + self.chunk, b)
        act = self.action[g:end]
        pad = np.zeros(self.chunk, dtype=bool)
        if len(act) < self.chunk:
            pad[len(act):] = True
            act = np.concatenate([act, np.repeat(act[-1:], self.chunk - len(act), 0)])
        imgs = []
        for k in self.cams:
            if k not in self.mm:
                W, H = self.sizes[k]
                self.mm[k] = np.memmap(self.cache[k], dtype=np.uint8, mode='r',
                                       shape=(self.N, H, W, 3))
            im = torch.from_numpy(np.array(self.mm[k][g])).permute(2, 0, 1).float() / 255
            if self.augment:
                im = im * float(np.random.uniform(0.85, 1.15)) + float(np.random.uniform(-0.05, 0.05))
                im = im.clamp(0, 1)
            imgs.append(im)
        return {'state': torch.from_numpy(self.state[g]), 'imu': torch.from_numpy(self.imu[g]),
                'action': torch.from_numpy(act), 'is_pad': torch.from_numpy(pad), 'imgs': imgs}


# =====================================================================
#                               TRAIN
# =====================================================================
def kl_div(mu, logvar):
    return (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp())).sum(-1).mean()


def to_dev(batch, dev):
    out = {k: v.to(dev, non_blocking=True) for k, v in batch.items() if k != 'imgs'}
    out['imgs'] = [im.to(dev, non_blocking=True) for im in batch['imgs']]
    return out


def plot_pred(model, batch, names, step, tb):
    """Ve chunk du doan vs that cho vai khop (dua vao tensorboard)."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return
    pred = model.predict(batch['state'][:1], [im[:1] for im in batch['imgs']],
                         batch['imu'][:1]).cpu().numpy()[0]
    gt = batch['action'][0].cpu().numpy()
    var = gt.std(0)
    joints = np.argsort(-var)[:6]                 # 6 khop chuyen dong nhieu nhat
    fig, axs = plt.subplots(2, 3, figsize=(12, 5))
    for ax, j in zip(axs.flat, joints):
        ax.plot(gt[:, j], label='that', color='tab:blue')
        ax.plot(pred[:, j], label='du doan', color='tab:orange', ls='--')
        ax.set_title(names[j], fontsize=9)
    axs.flat[0].legend(fontsize=7)
    fig.suptitle('step %d - chunk action (val)' % step)
    fig.tight_layout()
    tb.add_figure('val/chunk_pred', fig, step)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    g = ap.add_argument_group('du lieu')
    g.add_argument('--data', required=True, help='thu muc dataset (co meta/, data/, videos/)')
    g.add_argument('--out', default='runs/act', help='thu muc luu checkpoint + log')
    g.add_argument('--cams', default='head,leg', help='camera dung de train, vd "head" hoac "head,leg"')
    g.add_argument('--img-scale', type=float, default=0.5,
                   help='thu nho anh (0.5: 640x480 -> 320x240). Nho hon = nhanh hon khi deploy tren Pi')
    g.add_argument('--use-imu', action=argparse.BooleanOptionalAction, default=True)
    g.add_argument('--val-episodes', type=int, default=-1,
                   help='so episode de validation (-1 = tu dong ~10%%, 0 = khong co val)')
    g.add_argument('--augment', action=argparse.BooleanOptionalAction, default=True,
                   help='doi do sang/tuong phan anh ngau nhien')
    g.add_argument('--cache-dir', default='', help='noi luu video da giai ma (mac dinh <out>/cache)')
    g = ap.add_argument_group('model ACT')
    g.add_argument('--chunk-size', type=int, default=50, help='so action du doan moi lan')
    g.add_argument('--dim', type=int, default=512)
    g.add_argument('--heads', type=int, default=8)
    g.add_argument('--ff', type=int, default=3200)
    g.add_argument('--enc-layers', type=int, default=4)
    g.add_argument('--dec-layers', type=int, default=1)
    g.add_argument('--vae-layers', type=int, default=4)
    g.add_argument('--latent-dim', type=int, default=32)
    g.add_argument('--dropout', type=float, default=0.1)
    g.add_argument('--kl-weight', type=float, default=10.0)
    g.add_argument('--pretrained', action=argparse.BooleanOptionalAction, default=True,
                   help='ResNet18 ImageNet (can internet lan dau)')
    g = ap.add_argument_group('training')
    g.add_argument('--steps', type=int, default=50000)
    g.add_argument('--batch-size', type=int, default=8)
    g.add_argument('--lr', type=float, default=1e-5)
    g.add_argument('--lr-backbone', type=float, default=1e-5)
    g.add_argument('--weight-decay', type=float, default=1e-4)
    g.add_argument('--grad-clip', type=float, default=10.0)
    g.add_argument('--cosine', action='store_true', help='giam lr theo cosine (mac dinh: lr co dinh)')
    g.add_argument('--amp', action=argparse.BooleanOptionalAction, default=True,
                   help='mixed precision tren GPU (nhanh, it VRAM)')
    g.add_argument('--workers', type=int, default=4)
    g.add_argument('--device', default='auto', help='auto / cuda / cuda:1 / cpu')
    g.add_argument('--seed', type=int, default=0)
    g.add_argument('--resume', default='', help='duong dan checkpoint de train tiep')
    g = ap.add_argument_group('theo doi')
    g.add_argument('--log-every', type=int, default=100)
    g.add_argument('--eval-every', type=int, default=1000)
    g.add_argument('--save-every', type=int, default=5000)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device(('cuda' if torch.cuda.is_available() else 'cpu')
                       if args.device == 'auto' else args.device)
    os.makedirs(args.out, exist_ok=True)
    print('Thiet bi:', dev, torch.cuda.get_device_name(dev) if dev.type == 'cuda' else '')
    if dev.type != 'cuda':
        print('[CANH BAO] Khong co GPU -> train se RAT cham.')

    # ---- chia train / val theo episode ----
    meta = pd.read_parquet(os.path.join(args.data, EPISODES_META))
    eps = sorted(meta['episode_index'].tolist())
    nval = args.val_episodes if args.val_episodes >= 0 else \
        (max(1, round(len(eps) * 0.1)) if len(eps) >= 5 else 0)
    rng = np.random.RandomState(args.seed)
    val_eps = sorted(rng.choice(eps, nval, replace=False).tolist()) if nval else []
    train_eps = [e for e in eps if e not in val_eps]
    print('Episode: %d train, %d val %s' % (len(train_eps), len(val_eps), val_eps))

    cams = [c.strip() for c in args.cams.split(',') if c.strip()]
    cache = args.cache_dir or os.path.join(args.out, 'cache')
    train_ds = TonyPiDataset(args.data, cams, args.img_scale, args.chunk_size, cache,
                             train_eps, augment=args.augment)
    val_ds = TonyPiDataset(args.data, cams, args.img_scale, args.chunk_size, cache,
                           val_eps) if val_eps else None
    print('Frame: %d train, %d val | camera: %s' % (
        len(train_ds), len(val_ds) if val_ds else 0,
        ', '.join('%s %dx%d' % (k, *train_ds.sizes[k]) for k in train_ds.cams)))

    info = json.load(open(os.path.join(args.data, 'meta', 'info.json')))
    names = info['features']['action']['names']
    cfg = {
        'state_dim': train_ds.state.shape[1], 'action_dim': train_ds.action.shape[1],
        'cams': train_ds.cams, 'img_sizes': {k: list(v) for k, v in train_ds.sizes.items()},
        'img_scale': args.img_scale, 'use_imu': args.use_imu, 'fps': info['fps'],
        'chunk_size': args.chunk_size, 'dim': args.dim, 'heads': args.heads, 'ff': args.ff,
        'enc_layers': args.enc_layers, 'dec_layers': args.dec_layers,
        'vae_layers': args.vae_layers, 'latent_dim': args.latent_dim, 'dropout': args.dropout,
        'state_names': info['features']['observation.state']['names'], 'action_names': names,
    }
    stats = train_ds.stats()
    model = ACT(cfg, stats, pretrained=args.pretrained and not args.resume).to(dev)
    n_par = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print('Model ACT: %.1fM tham so' % (n_par / 1e6))

    bb = [p for n, p in model.named_parameters() if n.startswith('backbone') and p.requires_grad]
    other = [p for n, p in model.named_parameters() if not n.startswith('backbone') and p.requires_grad]
    opt = torch.optim.AdamW([{'params': other, 'lr': args.lr},
                             {'params': bb, 'lr': args.lr_backbone}],
                            weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, (lambda s: 0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps)))
        if args.cosine else (lambda s: 1.0))
    use_amp = args.amp and dev.type == 'cuda'
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    step, best = 0, float('inf')
    if args.resume:
        ck = torch.load(args.resume, map_location='cpu', weights_only=False)
        model.load_state_dict(ck['model'])
        if 'optimizer' in ck:
            opt.load_state_dict(ck['optimizer'])
        step, best = ck.get('step', 0), ck.get('best_val', best)
        stats = ck['stats']
        print('Train tiep tu %s (step %d)' % (args.resume, step))
    with open(os.path.join(args.out, 'config.json'), 'w') as f:
        json.dump({'train_args': vars(args), 'model': cfg}, f, indent=2)

    loader = torch.utils.data.DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True,
        num_workers=args.workers, pin_memory=dev.type == 'cuda',
        persistent_workers=args.workers > 0)
    vloader = torch.utils.data.DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers) if val_ds else None

    tb = None
    try:
        from torch.utils.tensorboard import SummaryWriter
        tb = SummaryWriter(os.path.join(args.out, 'tb'))
        print('Theo doi: tensorboard --logdir %s  -> http://localhost:6006' % args.out)
    except ImportError:
        print('(chua cai tensorboard -> chi in ra man hinh + metrics.csv)')
    csv_path = os.path.join(args.out, 'metrics.csv')
    if not os.path.exists(csv_path):
        open(csv_path, 'w').write('step,loss,l1,kld,lr,grad_norm,val_l1,sec_per_step\n')

    def save(path, extra=None):
        torch.save({'model': model.state_dict(), 'config': cfg, 'stats': stats, 'step': step,
                    'best_val': best, 'optimizer': opt.state_dict(), **(extra or {})}, path)

    def evaluate():
        model.eval()
        tot, n, first = 0.0, 0, None
        with torch.no_grad():
            for i, b in enumerate(vloader):
                b = to_dev(b, dev)
                with torch.autocast(dev.type, enabled=use_amp):
                    pred, _, _ = model(b['state'], b['imgs'], b['imu'])
                tgt = model.norm_action(b['action'])
                l1 = (F.l1_loss(pred.float(), tgt, reduction='none') * ~b['is_pad'][..., None]).mean()
                tot += l1.item(); n += 1
                first = first or b
                if i >= 50:
                    break
        model.train()
        return tot / max(n, 1), first

    print('Bat dau train %d step, batch %d ...' % (args.steps, args.batch_size))
    model.train()
    it = iter(loader)
    acc = {'loss': 0, 'l1': 0, 'kld': 0, 'gn': 0}
    t_log = time.time()
    t_start = time.time()
    s0 = step
    try:
        while step < args.steps:
            try:
                b = next(it)
            except StopIteration:
                it = iter(loader)
                b = next(it)
            b = to_dev(b, dev)
            with torch.autocast(dev.type, enabled=use_amp):
                pred, mu, logvar = model(b['state'], b['imgs'], b['imu'], b['action'], b['is_pad'])
            tgt = model.norm_action(b['action'])
            l1 = (F.l1_loss(pred.float(), tgt, reduction='none') * ~b['is_pad'][..., None]).mean()
            kld = kl_div(mu.float(), logvar.float())
            loss = l1 + args.kl_weight * kld
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            acc['loss'] += loss.item(); acc['l1'] += l1.item(); acc['kld'] += kld.item()
            acc['gn'] += float(gn)

            if step % args.log_every == 0 or step == args.steps:
                k = args.log_every if step % args.log_every == 0 else step % args.log_every
                m = {x: v / k for x, v in acc.items()}
                dt = (time.time() - t_log) / k
                eta = (args.steps - step) * (time.time() - t_start) / max(step - s0, 1)
                lr = opt.param_groups[0]['lr']
                mem = torch.cuda.max_memory_allocated(dev) / 1e9 if dev.type == 'cuda' else 0
                print('step %6d/%d | loss %.4f  l1 %.4f  kld %.4f | grad %.2f | lr %.1e | '
                      '%.3fs/step | GPU %.1fGB | con %s' % (
                          step, args.steps, m['loss'], m['l1'], m['kld'], m['gn'], lr, dt, mem,
                          time.strftime('%H:%M:%S', time.gmtime(eta))), flush=True)
                if tb:
                    tb.add_scalar('train/loss', m['loss'], step)
                    tb.add_scalar('train/l1', m['l1'], step)
                    tb.add_scalar('train/kld', m['kld'], step)
                    tb.add_scalar('train/grad_norm', m['gn'], step)
                    tb.add_scalar('train/lr', lr, step)
                    tb.add_scalar('perf/sec_per_step', dt, step)
                    if dev.type == 'cuda':
                        tb.add_scalar('perf/gpu_mem_gb', mem, step)
                open(csv_path, 'a').write('%d,%.5f,%.5f,%.5f,%.2e,%.3f,,%.4f\n' % (
                    step, m['loss'], m['l1'], m['kld'], lr, m['gn'], dt))
                acc = {x: 0 for x in acc}
                t_log = time.time()

            if vloader and (step % args.eval_every == 0 or step == args.steps):
                vl1, vb = evaluate()
                tag = ''
                if vl1 < best:
                    best = vl1
                    save(os.path.join(args.out, 'best.pt'))
                    tag = '  <- tot nhat, da luu best.pt'
                print('  [val] step %d: l1 %.4f (tot nhat %.4f)%s' % (step, vl1, best, tag))
                if tb:
                    tb.add_scalar('val/l1', vl1, step)
                    model.eval()
                    plot_pred(model, vb, names, step, tb)
                    model.train()
                open(csv_path, 'a').write('%d,,,,,,%.5f,\n' % (step, vl1))

            if step % args.save_every == 0:
                save(os.path.join(args.out, 'step_%06d.pt' % step))
                save(os.path.join(args.out, 'last.pt'))
    except KeyboardInterrupt:
        print('\nDung som (Ctrl+C) -> luu last.pt')
    save(os.path.join(args.out, 'last.pt'))
    if not vloader:
        save(os.path.join(args.out, 'best.pt'))
    print('Xong. Checkpoint: %s (best.pt / last.pt)' % args.out)
    if tb:
        tb.close()


if __name__ == '__main__':
    main()
