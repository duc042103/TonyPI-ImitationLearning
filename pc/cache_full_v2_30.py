"""Cache v2-30 frames at ORIGINAL resolution into disk memmaps (no resizing)."""
import os, json
import numpy as np, pandas as pd, av
ROOT='/home/pai/Downloads/v2-30'; OUT='/home/pai/Downloads/cache_full_v2_30'
os.makedirs(OUT, exist_ok=True)
info=json.load(open(f'{ROOT}/meta/info.json')); n_ep=info['total_episodes']
dfs=[pd.read_parquet(f'{ROOT}/data/chunk-000/file-{ep:03d}.parquet') for ep in range(n_ep)]
N=sum(len(d) for d in dfs)
hh,hw=info['features']['observation.images.head']['shape'][:2]
lh,lw=info['features']['observation.images.leg']['shape'][:2]
H=np.lib.format.open_memmap(f'{OUT}/imgs_head.npy',mode='w+',dtype=np.uint8,shape=(N,hh,hw,3))
L=np.lib.format.open_memmap(f'{OUT}/imgs_leg.npy',mode='w+',dtype=np.uint8,shape=(N,lh,lw,3))
def fill(arr,path,start,n):
    i=0
    with av.open(path) as c:
        for f in c.decode(video=0):
            if i>=n: break
            arr[start+i]=f.to_ndarray(format='rgb24'); i+=1
    if i<n: arr[start+i:start+n]=arr[start+i-1]
    return i
start=0
for ep,d in enumerate(dfs):
    n=len(d)
    fill(H,f'{ROOT}/videos/observation.images.head/chunk-000/file-{ep:03d}.mp4',start,n)
    fill(L,f'{ROOT}/videos/observation.images.leg/chunk-000/file-{ep:03d}.mp4',start,n)
    start+=n
    if ep%5==0: print('ep',ep,'done',flush=True)
H.flush(); L.flush()
np.save(f'{OUT}/state.npy',np.concatenate([np.stack(d['observation.state'].values) for d in dfs]).astype(np.float32))
np.save(f'{OUT}/command.npy',np.concatenate([d['command'].values for d in dfs]).astype(np.int64))
np.save(f'{OUT}/episode.npy',np.concatenate([np.full(len(d),ep,np.int64) for ep,d in enumerate(dfs)]))
print('ALL DONE', N, flush=True)
