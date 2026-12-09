"""Decode v4_cmd (21 episodes) videos at FULL resolution into uint8 memmaps.

Output (in --out dir), same layout as cache_full_v2_30 but written frame by frame:
  imgs_head.npy (N,480,640,3) uint8 ; imgs_leg.npy (N,640,480,3) uint8
  state.npy (N,16) float32 ; command.npy (N,) int64 ; episode.npy (N,) int64 (= 1000 + episode_index)
"""
import argparse
import glob
import json
import os
import av
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--root', default='/home/pai/Downloads/v4_cmd')
ap.add_argument('--out', default='/home/pai/Downloads/cache_full_v4_cmd')
ap.add_argument('--offset', type=int, default=1000)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

info = json.load(open(os.path.join(args.root, 'meta', 'info.json')))
files = sorted(glob.glob(os.path.join(args.root, 'data/chunk-000/file-*.parquet')))
dfs = [pd.read_parquet(f) for f in files]
N = sum(len(d) for d in dfs)
print('episodes', len(files), 'frames', N)

H = np.lib.format.open_memmap(os.path.join(args.out, 'imgs_head.npy'), mode='w+', dtype=np.uint8, shape=(N, 480, 640, 3))
L = np.lib.format.open_memmap(os.path.join(args.out, 'imgs_leg.npy'), mode='w+', dtype=np.uint8, shape=(N, 640, 480, 3))
S = np.zeros((N, 16), np.float32)
C = np.zeros(N, np.int64)
E = np.zeros(N, np.int64)

def decode_into(path, dst, start, n):
    k = 0
    with av.open(path) as c:
        for f in c.decode(video=0):
            if k >= n:
                break
            dst[start + k] = f.to_ndarray(format='rgb24')
            k += 1
    if k < n:   # video ngan hon parquet: lap frame cuoi
        dst[start + k:start + n] = dst[start + k - 1]
    return k

pos, mismatch = 0, []
for f, d in zip(files, dfs):
    ep = int(d['episode_index'].iloc[0])
    n = len(d)
    hv = os.path.join(args.root, f'videos/observation.images.head/chunk-000/file-{ep:03d}.mp4')
    lv = os.path.join(args.root, f'videos/observation.images.leg/chunk-000/file-{ep:03d}.mp4')
    kh = decode_into(hv, H, pos, n)
    kl = decode_into(lv, L, pos, n)
    if kh != n or kl != n:
        mismatch.append((ep, n, kh, kl))
    S[pos:pos + n] = np.stack(d['observation.state'].values).astype(np.float32)
    C[pos:pos + n] = d['command'].values.astype(np.int64)
    E[pos:pos + n] = args.offset + ep
    pos += n
    print('ep', ep, 'frames', n, flush=True)

H.flush(); L.flush()
np.save(os.path.join(args.out, 'state.npy'), S)
np.save(os.path.join(args.out, 'command.npy'), C)
np.save(os.path.join(args.out, 'episode.npy'), E)
print('done. frames', pos, 'video/parquet mismatches (ep, parquet, head, leg):', mismatch)
