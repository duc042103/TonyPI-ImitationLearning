"""Ve bieu do cac lenh (command / action group) duoc dung trong dataset TonyPi (LeRobot v3.0).

    python plot_commands.py --root /home/pai/Downloads/v2-30
    python plot_commands.py --root /home/pai/Downloads/v4_cmd --out v4_commands.png

Bieu do gom 3 phan:
  1. So giay moi lenh duoc chay (tong tat ca episode)
  2. So lan bam lenh (so doan lien tiep cung 1 lenh)
  3. Dong thoi gian lenh cua tung episode
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

COMMANDS = ['none', 'go_forward', 'back_fast', 'left_move', 'right_move',
            'turn_left', 'turn_right', 'stand', 'climb_stairs',
            'turn_left_small_step', 'turn_right_small_step', 'down_floor']

ap = argparse.ArgumentParser()
ap.add_argument('--root', required=True, help='thu muc dataset (co meta/ va data/)')
ap.add_argument('--out', default='commands.png')
ap.add_argument('--max-episodes', type=int, default=40, help='so episode toi da ve o phan timeline')
args = ap.parse_args()

fps = 15
info_path = os.path.join(args.root, 'meta', 'info.json')
if os.path.exists(info_path):
    fps = json.load(open(info_path)).get('fps', fps)

files = sorted(glob.glob(os.path.join(args.root, 'data', 'chunk-*', 'file-*.parquet')))
if not files:
    raise SystemExit('Khong thay file parquet trong %s/data' % args.root)
df = pd.concat([pd.read_parquet(f, columns=['episode_index', 'frame_index', 'command']) for f in files])
df = df.sort_values(['episode_index', 'frame_index']).reset_index(drop=True)
df['command'] = df['command'].astype(int)
name = lambda k: COMMANDS[k] if 0 <= k < len(COMMANDS) else 'cmd_%d' % k

# 1. thoi gian moi lenh
secs = df['command'].value_counts().sort_index() / fps
# 2. so doan lien tiep (so lan robot bat dau 1 lenh), khong tinh 'none'
seg = df[(df['command'] != df.groupby('episode_index')['command'].shift())]
starts = seg['command'].value_counts().sort_index()

used = sorted(set(secs.index) | set(starts.index))
labels = [name(k) for k in used]
cmap = plt.get_cmap('tab20')
color = {k: cmap(i % 20) for i, k in enumerate(used)}

eps = sorted(df['episode_index'].unique())[:args.max_episodes]
fig = plt.figure(figsize=(14, 8 + 0.28 * len(eps)))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 0.35 + 0.05 * len(eps)])

ax = fig.add_subplot(gs[0, 0])
v = [secs.get(k, 0) for k in used]
ax.barh(labels, v, color=[color[k] for k in used])
for i, x in enumerate(v):
    ax.text(x, i, ' %.0fs (%.0f%%)' % (x, 100 * x / sum(v)), va='center', fontsize=8)
ax.set_title('Thoi gian moi lenh (tong %d episode, %.1f phut)' % (df['episode_index'].nunique(), sum(v) / 60))
ax.set_xlabel('giay')
ax.invert_yaxis()

ax = fig.add_subplot(gs[0, 1])
v = [starts.get(k, 0) for k in used]
ax.barh(labels, v, color=[color[k] for k in used])
for i, x in enumerate(v):
    ax.text(x, i, ' %d' % x, va='center', fontsize=8)
ax.set_title('So lan bat dau lenh (so doan lien tiep)')
ax.invert_yaxis()

ax = fig.add_subplot(gs[1, :])
for row, ep in enumerate(eps):
    d = df[df['episode_index'] == ep]
    c = d['command'].values
    cut = np.flatnonzero(np.diff(c)) + 1
    for a, b in zip(np.r_[0, cut], np.r_[cut, len(c)]):
        ax.barh(row, (b - a) / fps, left=a / fps, color=color[c[a]], height=0.8)
ax.set_yticks(range(len(eps)))
ax.set_yticklabels(['ep %d' % e for e in eps], fontsize=7)
ax.invert_yaxis()
ax.set_xlabel('thoi gian (giay)')
ax.set_title('Dong thoi gian lenh theo episode')
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=color[k]) for k in used], labels=labels,
          ncol=min(6, len(used)), loc='upper center', bbox_to_anchor=(0.5, -0.12), fontsize=8)

fig.tight_layout()
fig.savefig(args.out, dpi=120, bbox_inches='tight')
print('Da luu', args.out)
print(pd.DataFrame({'giay': secs.reindex(used).fillna(0).round(1).values,
                    'so_lan': starts.reindex(used).fillna(0).astype(int).values}, index=labels))
