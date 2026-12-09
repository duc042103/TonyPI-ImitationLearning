"""Tao cache mau tu v6_train: anh head/leg full-res (memmap uint8), state, nhan, episode."""
import glob, os, sys
import av
import numpy as np
import pandas as pd

ROOT = '/home/pai/Downloads/staircmd_train'
OUT = os.path.join(ROOT, 'cache')
LABELS = ['none', 'go_forward', 'left_move', 'right_move', 'climb_stairs',
          'turn_left_small_step', 'turn_right_small_step']
L2I = {n: i for i, n in enumerate(LABELS)}

s = pd.read_csv(os.path.join(ROOT, 'samples.csv'))
s = s[s['label'].isin(LABELS)].reset_index(drop=True)
N = len(s)
print('samples', N, flush=True)

state_by = {}
for f in sorted(glob.glob(os.path.join(ROOT, 'data/chunk-*/file-*.parquet'))):
    d = pd.read_parquet(f, columns=['episode_index', 'frame_index', 'observation.state', 'command'])
    for ep, g in d.groupby('episode_index'):
        g = g.sort_values('frame_index')
        state_by[int(ep)] = (g['frame_index'].values, np.stack(g['observation.state'].values).astype(np.float32))

H = np.lib.format.open_memmap(os.path.join(OUT, 'imgs_head.npy'), mode='w+', dtype=np.uint8, shape=(N, 480, 640, 3))
L = np.lib.format.open_memmap(os.path.join(OUT, 'imgs_leg.npy'), mode='w+', dtype=np.uint8, shape=(N, 640, 480, 3))
S = np.zeros((N, 16), np.float32)
Y = np.zeros(N, np.int64)
E = np.zeros(N, np.int64)

for ep, g in s.groupby('episode'):
    rows = g.index.values
    fidx = g['frame_index'].values
    want = dict(zip(fidx.tolist(), rows.tolist()))
    fi, st = state_by[int(ep)]
    pos = {f: k for k, f in enumerate(fi.tolist())}
    for r, f in zip(rows, fidx):
        S[r] = st[pos[int(f)]]
        Y[r] = L2I[s.at[r, 'label']]
        E[r] = int(ep)
    for key, dst in (('observation.images.head', H), ('observation.images.leg', L)):
        path = os.path.join(ROOT, 'videos/%s/chunk-000/file-%03d.mp4' % (key, int(ep)))
        k = 0
        with av.open(path) as c:
            for i, frm in enumerate(c.decode(video=0)):
                if i in want:
                    dst[want[i]] = frm.to_ndarray(format='rgb24')
                    k += 1
                if i >= fidx.max():
                    break
        if k != len(rows):
            print('WARN ep', ep, key, 'got', k, 'of', len(rows), flush=True)
    print('ep', ep, 'done', len(rows), flush=True)

H.flush(); L.flush()
np.save(os.path.join(OUT, 'state.npy'), S)
np.save(os.path.join(OUT, 'label.npy'), Y)
np.save(os.path.join(OUT, 'episode.npy'), E)
np.save(os.path.join(OUT, 'frame_index.npy'), s['frame_index'].values.astype(np.int64))
import json
json.dump(LABELS, open(os.path.join(OUT, 'labels.json'), 'w'))
print('done', N, flush=True)

