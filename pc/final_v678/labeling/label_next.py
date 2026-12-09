"""Gan nhan 'lenh tiep theo' (thay cho cua so 0.5s + none khi cho).

Quy tac (frame rảnh busy=0):
  - Co lan bam ke tiep trong --window giay  -> nhan = lenh do (robot luon phai lam buoc ke tiep).
  - Sau lan bam CUOI cung cua episode, neu lan bam cuoi la climb_stairs (da leo len bac cuoi)
    -> 'none' (dung yen o buoc cuoi).
  - Con lai (cho qua lau / dat lai robot / episode ket thuc bang lenh khac) -> BO, khong gan none.
"""
import argparse, glob, json, os
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--root', required=True)
ap.add_argument('--window', type=float, default=3.0)
ap.add_argument('--out', required=True)
args = ap.parse_args()

rows = []
for f in sorted(glob.glob(os.path.join(args.root, 'data/chunk-*/file-*.parquet'))):
    d = pd.read_parquet(f, columns=['episode_index', 'frame_index', 'timestamp', 'busy'])
    for ep, g in d.groupby('episode_index'):
        g = g.sort_values('frame_index')
        t = g['timestamp'].values.astype(float)
        busy = g['busy'].values.astype(int)
        fr = g['frame_index'].values
        ev = [json.loads(l) for l in open(os.path.join(args.root, 'meta/events/episode_%06d.jsonl' % ep))]
        req = sorted([(e['t'], e['act']) for e in ev if e['type'] == 'request' and e.get('act') not in (None, 'none')])
        ends = [e['t'] for e in ev if e['type'] == 'action_end']
        if not req:
            continue
        rt = np.array([r[0] for r in req])
        last_t, last_act = req[-1]
        last_end = max([x for x in ends if x >= last_t], default=last_t)
        for i in range(len(t)):
            if busy[i]:
                continue
            j = np.searchsorted(rt, t[i], side='right')
            if j < len(rt):
                if rt[j] - t[i] <= args.window:
                    rows.append((int(ep), int(fr[i]), round(float(t[i]), 3), req[j][1], 0))
            elif last_act == 'climb_stairs' and t[i] >= last_end:
                rows.append((int(ep), int(fr[i]), round(float(t[i]), 3), 'none', 0))
df = pd.DataFrame(rows, columns=['episode', 'frame_index', 't', 'label', 'busy'])
df.to_csv(args.out, index=False)
print('samples', len(df), 'episodes', df.episode.nunique())
print(df.label.value_counts().to_string())
print('none per episode: eps with none =', df[df.label == 'none'].episode.nunique())

