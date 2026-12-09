import av, numpy as np, cv2, glob, pandas as pd, sys, os
from multiprocessing import Pool
R='/home/pai/Downloads/staircmd_train'
def work(ep):
    n=int(len(pd.read_parquet(f'{R}/data/chunk-000/file-{ep:03d}.parquet',columns=['index'])))
    keep=set(range(n-60,n)); fr={}
    with av.open(f'{R}/videos/observation.images.leg/chunk-000/file-{ep:03d}.mp4') as c:
        for i,f in enumerate(c.decode(video=0)):
            if i in keep: fr[i]=f.to_ndarray(format='rgb24')
    idx=sorted(fr)
    small=np.stack([cv2.resize(fr[i],(24,32),interpolation=cv2.INTER_AREA) for i in idx])
    big=cv2.resize(fr[idx[-1]],(120,160))
    return ep,np.array(idx),small,big
if __name__=='__main__':
    with Pool(6) as p: res=p.map(work,range(83))
    np.savez('/tmp/claude-1000/s/332726205132/scratchpad/tail.npz',
        **{f'idx{e}':i for e,i,s,b in res},**{f'small{e}':s for e,i,s,b in res},**{f'big{e}':b for e,i,s,b in res})
    print('ok')

