"""staircmd_train = v67_train (symlink, ep 0..66) + v8 (ep += 67, index += 64328)."""
import os, shutil
import pandas as pd
V67='/home/pai/Downloads/v67_train'; V8='/home/pai/Downloads/v8_raw'; OUT='/home/pai/Downloads/staircmd_train'
OFF_EP=67; OFF_IDX=64328
for sub in ('data/chunk-000','meta/events','videos/observation.images.head/chunk-000','videos/observation.images.leg/chunk-000'):
    os.makedirs(f'{OUT}/{sub}',exist_ok=True)
def link(src,dst):
    if os.path.lexists(dst): os.remove(dst)
    os.symlink(os.path.realpath(src),dst)
for i in range(OFF_EP):
    link(f'{V67}/data/chunk-000/file-{i:03d}.parquet',f'{OUT}/data/chunk-000/file-{i:03d}.parquet')
    link(f'{V67}/meta/events/episode_{i:06d}.jsonl',f'{OUT}/meta/events/episode_{i:06d}.jsonl')
    for k in ('head','leg'):
        link(f'{V67}/videos/observation.images.{k}/chunk-000/file-{i:03d}.mp4',f'{OUT}/videos/observation.images.{k}/chunk-000/file-{i:03d}.mp4')
fr=0
for i in range(16):
    d=pd.read_parquet(f'{V8}/data/chunk-000/file-{i:03d}.parquet')
    assert d.episode_index.nunique()==1 and int(d.episode_index.iloc[0])==0 or int(d.episode_index.iloc[0])==i, (i,d.episode_index.unique())
    d['episode_index']=OFF_EP+i; d['index']=d['index']+OFF_IDX
    d.to_parquet(f'{OUT}/data/chunk-000/file-{i+OFF_EP:03d}.parquet'); fr+=len(d)
    shutil.copyfile(f'{V8}/meta/events/episode_{i:06d}.jsonl',f'{OUT}/meta/events/episode_{i+OFF_EP:06d}.jsonl')
    for k in ('head','leg'):
        link(f'{V8}/videos/observation.images.{k}/chunk-000/file-{i:03d}.mp4',f'{OUT}/videos/observation.images.{k}/chunk-000/file-{i+OFF_EP:03d}.mp4')
shutil.copyfile(f'{V67}/meta/info.json',f'{OUT}/meta/info.json')
print('v8 frames',fr,'-> episodes 0..82 in',OUT)

