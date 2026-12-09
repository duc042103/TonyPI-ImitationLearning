"""Export the FULL-RESOLUTION command classifier (train_cmd_full.py, best.pt) to ONNX for the Pi.

Graph inputs (raw values, normalisation is inside the graph):
  head  (1,3,480,640) float32 RGB in [0,255]
  leg   (1,3,640,480) float32 RGB in [0,255]
  state (1,16)        float32 raw servo pulses
Output: logits (1,n_classes). Class order is in the json sidecar.
"""
import json
import sys
import numpy as np
import torch
import torch.nn as nn
import onnxruntime as ort

sys.path.insert(0, '/home/pai/Downloads')
from train_cmd_full import Net  # noqa: E402

CKPT = '/home/pai/Downloads/outputs/cmd_full_v4_full/best.pt'
CACHE = '/home/pai/Downloads/cache_full_v2_30'
OUT_DIR = '/home/pai/Downloads/outputs/cmd_full_v4_full'
OUT = OUT_DIR + '/cmd_v4full_tonypi.onnx'
HEAD_HW = (480, 640)
LEG_HW = (640, 480)


class Wrap(nn.Module):
    def __init__(self, net, s_mean, s_std):
        super().__init__()
        self.net = net
        self.register_buffer('s_mean', torch.tensor(s_mean, dtype=torch.float32)[None])
        self.register_buffer('s_std', torch.tensor(s_std, dtype=torch.float32)[None])
        self.register_buffer('im_mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('im_std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def prep(self, x):
        return (x / 255.0 - self.im_mean) / self.im_std

    def forward(self, head, leg, state):
        return self.net(self.prep(head), self.prep(leg), (state - self.s_mean) / self.s_std)


ck = torch.load(CKPT, map_location='cpu', weights_only=False)
net = Net(len(ck['ids']))
net.load_state_dict(ck['model'])
net.eval()
w = Wrap(net, ck['s_mean'], ck['s_std']).eval()

# reference check on one REAL cached frame plus one random input
H = np.load(CACHE + '/imgs_head.npy', mmap_mode='r')
L = np.load(CACHE + '/imgs_leg.npy', mmap_mode='r')
S = np.load(CACHE + '/state.npy').astype(np.float32)
i = 1000
real_h = torch.from_numpy(np.ascontiguousarray(H[i])).permute(2, 0, 1)[None].float()
real_l = torch.from_numpy(np.ascontiguousarray(L[i])).permute(2, 0, 1)[None].float()
real_s = torch.from_numpy(S[i])[None]
torch.manual_seed(0)
rand_h = torch.rand(1, 3, *HEAD_HW) * 255
rand_l = torch.rand(1, 3, *LEG_HW) * 255
rand_s = torch.from_numpy(np.asarray(ck['s_mean'], np.float32))[None]

with torch.no_grad():
    ref_real = w(real_h, real_l, real_s).numpy()
    ref_rand = w(rand_h, rand_l, rand_s).numpy()

torch.onnx.export(w, (rand_h, rand_l, rand_s), OUT, input_names=['head', 'leg', 'state'],
                  output_names=['logits'], opset_version=18, dynamo=False)

sess = ort.InferenceSession(OUT, providers=['CPUExecutionProvider'])
out_real = sess.run(None, {'head': real_h.numpy(), 'leg': real_l.numpy(), 'state': real_s.numpy()})[0]
out_rand = sess.run(None, {'head': rand_h.numpy(), 'leg': rand_l.numpy(), 'state': rand_s.numpy()})[0]
print('max |onnx - torch| real frame =', float(np.abs(out_real - ref_real).max()))
print('max |onnx - torch| random     =', float(np.abs(out_rand - ref_rand).max()))

meta = {'classes': ck['names'], 'ids': [int(x) for x in ck['ids']],
        'img_hw': {'head': list(HEAD_HW), 'leg': list(LEG_HW)}}
json.dump(meta, open(OUT.replace('.onnx', '.json'), 'w'), indent=1)
print('saved', OUT, 'classes', meta['classes'])
