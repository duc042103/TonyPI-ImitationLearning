"""Train bo phan loai lenh tren cache mau v6 (head+leg full-res + servo). Val = episode >= 35."""
import os, sys, time, json
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, '/home/pai/Downloads')
from train_cmd_full import Net, to_tensor  # noqa

ROOT = '/home/pai/Downloads/staircmd_train'
C = os.path.join(ROOT, 'cache')
OUT = os.path.join(ROOT, 'out')
os.makedirs(OUT, exist_ok=True)
EPOCHS = 40
BATCH = 32
LR = 3e-4
VAL_FROM = 35
MAX_MIN = 35.0          # gioi han thoi gian train (phut)
dev = torch.device('cuda')
torch.manual_seed(0); np.random.seed(0)

LABELS = json.load(open(os.path.join(C, 'labels.json')))
H = np.load(os.path.join(C, 'imgs_head.npy'), mmap_mode='r')
L = np.load(os.path.join(C, 'imgs_leg.npy'), mmap_mode='r')
S = np.load(os.path.join(C, 'state.npy'))
Y = np.load(os.path.join(C, 'label.npy'))
E = np.load(os.path.join(C, 'episode.npy'))
K = len(LABELS)
VAL_EPS = [35, 36, 37, 38, 39, 45, 49, 52, 53, 70, 74, 79, 81]
isv = np.isin(E, VAL_EPS)
tr = np.where(~isv)[0]
va = np.where(isv)[0]
s_mean, s_std = S[tr].mean(0), S[tr].std(0) + 1e-6
Sn = (S - s_mean) / s_std
print('train', len(tr), 'val', len(va), flush=True)

cnt = np.bincount(Y[tr], minlength=K).astype(np.float32)
inv = cnt.sum() / (K * np.maximum(cnt, 1))
w = np.clip(inv / inv[cnt > 0].min(), 1, 10)          # nghich dao, gioi han 10x
w = torch.tensor(w / w.mean(), device=dev, dtype=torch.float32)
print('counts', dict(zip(LABELS, cnt.astype(int).tolist())), flush=True)

net = Net(K).to(dev).to(memory_format=torch.channels_last)
opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4)
steps = EPOCHS * (len(tr) // BATCH)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps, pct_start=0.1)

def evaluate():
    net.eval(); preds = []
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        for i in range(0, len(va), 64):
            b = va[i:i + 64]
            out = net(to_tensor(H[b], dev), to_tensor(L[b], dev), torch.from_numpy(Sn[b]).to(dev))
            preds.append(out.float().argmax(1).cpu().numpy())
    net.train()
    p = np.concatenate(preds)
    rec = {}
    for k in range(K):
        m = Y[va] == k
        if m.any():
            rec[LABELS[k]] = float((p[m] == k).mean())
    return p, float((p == Y[va]).mean()), rec

best, t0 = -1, time.time()
log = open(os.path.join(OUT, 'train.log'), 'w')
for ep in range(EPOCHS):
    perm = np.random.permutation(tr)
    for i in range(0, len(perm) - BATCH + 1, BATCH):
        b = np.sort(perm[i:i + BATCH])
        with torch.autocast('cuda', dtype=torch.bfloat16):
            out = net(to_tensor(H[b], dev, True), to_tensor(L[b], dev, True),
                      torch.from_numpy(Sn[b]).to(dev) + 0.05 * torch.randn(len(b), 16, device=dev))
            loss = F.cross_entropy(out.float(), torch.from_numpy(Y[b]).to(dev), weight=w, label_smoothing=0.05)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    p, acc, rec = evaluate()
    present = [v for v in rec.values()]
    macro = float(np.mean(present))
    el = (time.time() - t0) / 60
    msg = 'epoch %d/%d loss %.3f val_acc %.3f val_macro %.3f (%.1f min) recall %s' % (
        ep + 1, EPOCHS, loss.item(), acc, macro, el, {k: round(v, 2) for k, v in rec.items()})
    print(msg, flush=True); log.write(msg + '\n'); log.flush()
    if macro > best:
        best = macro
        torch.save({'model': net.state_dict(), 'ids': list(range(K)), 'names': LABELS,
                    's_mean': s_mean, 's_std': s_std}, os.path.join(OUT, 'best.pt'))
    if el > MAX_MIN:
        print('dung vi het thoi gian', flush=True); log.write('stopped: time limit\n'); break

ck = torch.load(os.path.join(OUT, 'best.pt'), weights_only=False)
net.load_state_dict(ck['model'])
p, acc, rec = evaluate()
cm = np.zeros((K, K), int)
for t, q in zip(Y[va], p):
    cm[t, q] += 1
print('\nbest val macro %.3f acc %.3f' % (best, acc))
print('confusion (rows true, cols pred):', LABELS, flush=True)
print(cm)
print('per-class recall:', {k: round(v, 3) for k, v in rec.items()}, flush=True)

