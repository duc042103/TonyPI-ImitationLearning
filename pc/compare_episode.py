"""Chay model tren 1 episode da ghi (cache full-res) va so sanh voi lenh that.
Khong dung robot. In ra cac doan lien tiep (lenh that vs lenh model doan).

    python3 compare_episode.py --episode 18 --ckpt outputs/cmd_full_v4_full/best.pt --cache /home/pai/Downloads/cache_full_v2_30
"""
import argparse
import os
import sys
import numpy as np
import torch

sys.path.insert(0, '/home/pai/Downloads')
from train_cmd_full import Net, NAMES  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--episode', type=int, required=True)
ap.add_argument('--ckpt', required=True)
ap.add_argument('--cache', default='/home/pai/Downloads/cache_full_v2_30')
args = ap.parse_args()

ck = torch.load(args.ckpt, map_location='cpu', weights_only=False)
net = Net(len(ck['ids']))
net.load_state_dict(ck['model'])
net.eval()

c = lambda n: np.load(os.path.join(args.cache, n + '.npy'), mmap_mode='r')
E = np.asarray(c('episode'))
idx = np.where(E == args.episode)[0]
if len(idx) == 0:
    sys.exit('Khong co episode %d trong cache' % args.episode)
Hd = c('imgs_head')
Ld = c('imgs_leg')
S = np.asarray(c('state')).astype(np.float32)[idx]
Y = np.asarray(c('command')).astype(np.int64)[idx]
names = ck['names']
id_to_idx = {k: i for i, k in enumerate(ck['ids'])}

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def prep(x):
    t = torch.from_numpy(np.ascontiguousarray(x)).permute(0, 3, 1, 2).float() / 255.0
    return (t - MEAN) / STD


preds = []
with torch.no_grad():
    for i in range(0, len(idx), 32):
        b = idx[i:i + 32]
        s = torch.from_numpy((S[i:i + 32] - ck['s_mean']) / ck['s_std']).float()
        out = net(prep(Hd[b]), prep(Ld[b]), s)
        preds.append(out.argmax(1).numpy())
pred = np.concatenate(preds)
pred_names = [names[p] for p in pred]
true_names = [NAMES[int(y)] for y in Y]

acc = np.mean([t == p for t, p in zip(true_names, pred_names)])
print('episode %d: %d frames, frame accuracy %.1f%%' % (args.episode, len(idx), 100 * acc))

def runs(seq):
    out, start = [], 0
    for i in range(1, len(seq) + 1):
        if i == len(seq) or seq[i] != seq[start]:
            out.append((start, i - 1, seq[start]))
            start = i
    return out

print('\nLenh that (frame_start-frame_end: lenh):')
for a, b, n in runs(true_names):
    print('  %4d-%4d (%5.1fs): %s' % (a, b, (b - a + 1) / 15, n))
print('\nLenh model doan (frame_start-frame_end: lenh):')
for a, b, n in runs(pred_names):
    print('  %4d-%4d (%5.1fs): %s' % (a, b, (b - a + 1) / 15, n))
