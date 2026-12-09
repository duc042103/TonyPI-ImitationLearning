import sys, json, numpy as np, torch
sys.path.insert(0,'/home/pai/Downloads')
from train_cmd_full import Net, to_tensor
C='/home/pai/Downloads/staircmd_train/cache'
H=np.load(C+'/imgs_head.npy',mmap_mode='r'); L=np.load(C+'/imgs_leg.npy',mmap_mode='r')
S=np.load(C+'/state.npy'); Y=np.load(C+'/label.npy'); E=np.load(C+'/episode.npy'); LAB=json.load(open(C+'/labels.json'))
VAL=[35,36,37,38,39,45,49,52,53,70,74,79,81]
va=np.where(np.isin(E,VAL))[0]; dev=torch.device('cuda')
def run(ck_path):
    ck=torch.load(ck_path,weights_only=False,map_location='cpu'); net=Net(len(ck['names'])).to(dev).eval()
    net.load_state_dict(ck['model']); Sn=(S-ck['s_mean'])/ck['s_std']; P=[]
    with torch.no_grad(), torch.autocast('cuda',dtype=torch.bfloat16):
        for i in range(0,len(va),64):
            b=va[i:i+64]; P.append(net(to_tensor(H[b],dev),to_tensor(L[b],dev),torch.from_numpy(Sn[b]).float().to(dev)).float().argmax(1).cpu().numpy())
    return np.concatenate(P)
preds={'v67 (khong co v8)':run('/home/pai/Downloads/v67_train/out2/best.pt'),'StairCmd v1 (co v8)':run('/home/pai/Downloads/staircmd_train/out/best.pt')}
yv=Y[va]; ev=E[va]
groups={'TOAN BO val':np.ones(len(va),bool),'val cu (ep 35-53, v6/v7)':ev<67,'val v8 (ep 70,74,79,81) - v67 chua thay':ev>=67}
for gn,m in groups.items():
    print('\n==',gn,'n=',int(m.sum()))
    print('%-24s'%'lenh',' '.join('%18s'%k for k in preds))
    rows=[]
    for k,l in enumerate(LAB):
        mk=m&(yv==k)
        if mk.sum()==0: continue
        print('%-24s'%l,' '.join('%12.2f (n=%d)'%((p[mk]==k).mean(),mk.sum()) for p in preds.values()))
    for kn,p in preds.items():
        rec=[(p[m&(yv==k)]==k).mean() for k in range(len(LAB)) if (m&(yv==k)).any()]
        print('  %-20s acc %.3f macro %.3f'%(kn,(p[m]==yv[m]).mean(),np.mean(rec)))

