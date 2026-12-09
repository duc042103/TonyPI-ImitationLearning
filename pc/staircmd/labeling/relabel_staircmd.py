import json, numpy as np, pandas as pd, sys
TAU=float(sys.argv[1]) if len(sys.argv)>1 else 0.30
R='/home/pai/Downloads/staircmd_train'
z=np.load('tail.npz')
def feat(x):
    v=x.reshape(len(x),-1).astype(np.float32); v-=v.mean(1,keepdims=True); return v/np.linalg.norm(v,axis=1,keepdims=True)
ref=feat(np.concatenate([z['small%d'%e][-10:] for e in (80,81,82)])).mean(0); ref/=np.linalg.norm(ref)
s=pd.read_csv('staircmd_samples_all.csv'); s=s[s.label!='none']          # bo none cu (rule ket thuc)
import glob, os
d=pd.concat([pd.read_parquet(f,columns=['episode_index','frame_index','timestamp','busy']) for f in sorted(glob.glob(R+'/data/chunk-000/*.parquet'))])
rows=[]
for ep,g in d.groupby('episode_index'):
    g=g.sort_values('frame_index'); t=g.timestamp.values; busy=g.busy.values; fr=g.frame_index.values
    ev=[json.loads(l) for l in open(R+'/meta/events/episode_%06d.jsonl'%ep)]
    req=[e['t'] for e in ev if e['type']=='request' and e.get('act') not in (None,'none')]
    ends=[e['t'] for e in ev if e['type']=='action_end']
    if not req: continue
    lt=max(req); le=max([x for x in ends if x>=lt],default=lt)
    idx=z['idx%d'%ep]; sim=feat(z['small%d'%ep])@ref; sm=dict(zip(idx.tolist(),sim.tolist()))
    for i in range(len(t)):
        if busy[i] or t[i]<le: continue
        f=int(fr[i])
        if f in sm and sm[f]>=TAU: rows.append((int(ep),f,round(float(t[i]),3),'none',0))
n=pd.DataFrame(rows,columns=['episode','frame_index','t','label','busy'])
out=pd.concat([s,n]).sort_values(['episode','frame_index']).reset_index(drop=True)
out.to_csv('staircmd_samples_all2.csv',index=False)
print('tau',TAU,'none',len(n),'eps with none',n.episode.nunique()); print(out.label.value_counts().to_string())
print('none per ep:',n.groupby('episode').size().to_dict())

