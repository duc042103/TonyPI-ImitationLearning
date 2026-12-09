"""Ve bieu do duong theo thoi gian: action group da ghi (nhan) va model du doan, cho 10 episode v4_cmd."""
import os, sys
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, '/home/pai/Downloads')
from train_cmd_full import Net, NAMES  # noqa

CACHE = '/home/pai/Downloads/cache_full_v4_cmd'
CKPT = '/home/pai/Downloads/outputs/cmd_full_v4_full/best.pt'
OUT = '/home/pai/Downloads/chart_out/action_group_timeline.png'
EPS = list(range(1000, 1010))
FPS = 15

ck = torch.load(CKPT, map_location='cpu', weights_only=False)
net = Net(len(ck['ids'])); net.load_state_dict(ck['model']); net.eval()
names = ck['names']
c = lambda n: np.load(os.path.join(CACHE, n + '.npy'), mmap_mode='r')
E = np.asarray(c('episode')); Y = np.asarray(c('command')).astype(int)
S = np.asarray(c('state')).astype(np.float32)
Hd, Ld = c('imgs_head'), c('imgs_leg')
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
prep = lambda x: (torch.from_numpy(np.ascontiguousarray(x)).permute(0, 3, 1, 2).float() / 255 - MEAN) / STD

# nhan xuat hien trong cac episode nay, theo thu tu ten
all_ids = sorted(set(Y[np.isin(E, EPS)].tolist()))
ylabels = [NAMES[k] for k in all_ids]
pos = {k: i for i, k in enumerate(all_ids)}
id2idx = {k: i for i, k in enumerate(ck['ids'])}

fig, axes = plt.subplots(len(EPS), 1, figsize=(12, 2.2 * len(EPS)), sharex=True)
for ax, ep in zip(axes, EPS):
    idx = np.where(E == ep)[0]
    t = np.arange(len(idx)) / FPS
    true_y = [pos[k] for k in Y[idx]]
    preds = []
    with torch.no_grad():
        for i in range(0, len(idx), 32):
            b = idx[i:i + 32]
            s = torch.from_numpy((S[b] - ck['s_mean']) / ck['s_std']).float()
            preds.append(net(prep(Hd[b]), prep(Ld[b]), s).argmax(1).numpy())
    pred = np.concatenate(preds)
    pred_y = [pos[ck['ids'][p]] for p in pred]
    acc = np.mean(np.array(Y[idx]) == np.array([ck['ids'][p] for p in pred]))
    ax.step(t, true_y, where='post', color='#2b8a3e', lw=2, label='nhan da ghi')
    ax.step(t, np.array(pred_y) + 0.12, where='post', color='#c92a2a', lw=1, ls='--', label='model du doan')
    ax.set_yticks(range(len(all_ids))); ax.set_yticklabels(ylabels, fontsize=7)
    ax.set_title('episode %d  (%d frame, dung %.0f%%)' % (ep - 1000, len(idx), 100 * acc), fontsize=9, loc='left')
    ax.grid(axis='x', alpha=0.3)
axes[0].legend(loc='upper right', fontsize=8)
axes[-1].set_xlabel('thoi gian (giay)')
fig.suptitle('Action group theo thoi gian: nhan da ghi vs model (v4_cmd, episode 0-9)', fontsize=11)
fig.tight_layout(rect=[0, 0, 1, 0.98])
fig.savefig(OUT, dpi=110)
print('saved', OUT)
