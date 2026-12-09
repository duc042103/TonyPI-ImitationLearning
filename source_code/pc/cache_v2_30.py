"""Decode v2-30 videos once into small uint8 arrays for fast training.

Output (in --out dir):
  imgs_head.npy  (N,S,S,3) uint8   head camera, resized to SxS
  imgs_leg.npy   (N,S,S,3) uint8   leg camera,  resized to SxS
  state.npy      (N,16)    float32
  command.npy    (N,)      int64   label = command id at that frame
  episode.npy    (N,)      int64
  frame.npy      (N,)      int64
"""
import argparse
import os
import json
import numpy as np
import pandas as pd
import cv2
import av

ap = argparse.ArgumentParser()
ap.add_argument('--root', default='/home/pai/Downloads/v2-30')
ap.add_argument('--out', default='/home/pai/Downloads/cache_v2_30')
ap.add_argument('--size', type=int, default=112)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

info = json.load(open(os.path.join(args.root, 'meta', 'info.json')))
n_ep = info['total_episodes']
S = args.size


def decode(path, n):
    frames = []
    with av.open(path) as c:
        for f in c.decode(video=0):
            im = f.to_ndarray(format='rgb24')
            frames.append(cv2.resize(im, (S, S), interpolation=cv2.INTER_AREA))
            if len(frames) >= n:
                break
    arr = np.stack(frames)
    if len(arr) < n:  # video ngan hon bang: lap frame cuoi
        arr = np.concatenate([arr, np.repeat(arr[-1:], n - len(arr), axis=0)])
    return arr


H, L, St, C, E, F = [], [], [], [], [], []
mismatch = []
for ep in range(n_ep):
    d = pd.read_parquet(os.path.join(args.root, f'data/chunk-000/file-{ep:03d}.parquet'))
    n = len(d)
    hv = os.path.join(args.root, f'videos/observation.images.head/chunk-000/file-{ep:03d}.mp4')
    lv = os.path.join(args.root, f'videos/observation.images.leg/chunk-000/file-{ep:03d}.mp4')
    h = decode(hv, n)
    l = decode(lv, n)
    with av.open(hv) as c:
        nv = c.streams.video[0].frames
    if nv and abs(nv - n) > 2:
        mismatch.append((ep, n, nv))
    H.append(h); L.append(l)
    St.append(np.stack(d['observation.state'].values).astype(np.float32))
    C.append(d['command'].values.astype(np.int64))
    E.append(np.full(n, ep, np.int64))
    F.append(d['frame_index'].values.astype(np.int64))
    print('ep', ep, 'frames', n, flush=True)

np.save(os.path.join(args.out, 'imgs_head.npy'), np.concatenate(H))
np.save(os.path.join(args.out, 'imgs_leg.npy'), np.concatenate(L))
np.save(os.path.join(args.out, 'state.npy'), np.concatenate(St))
np.save(os.path.join(args.out, 'command.npy'), np.concatenate(C))
np.save(os.path.join(args.out, 'episode.npy'), np.concatenate(E))
np.save(os.path.join(args.out, 'frame.npy'), np.concatenate(F))
print('done. mismatches (ep, parquet_frames, video_frames):', mismatch)
