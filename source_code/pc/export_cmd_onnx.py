"""Export the command classifier (best.pt) to ONNX for the Pi.

Graph inputs (raw values, normalisation is inside the graph):
  head  (1,3,112,112) float32 RGB in [0,255]
  leg   (1,3,112,112) float32 RGB in [0,255]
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
from train_cmd_classifier import Net  # noqa: E402

CKPT = '/home/pai/Downloads/outputs/cmd_classifier/best.pt'
OUT = '/home/pai/Downloads/outputs/cmd_classifier/cmd_tonypi.onnx'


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

torch.manual_seed(0)
head = torch.rand(1, 3, 112, 112) * 255
leg = torch.rand(1, 3, 112, 112) * 255
state = torch.from_numpy(np.asarray(ck['s_mean'], np.float32))[None]
with torch.no_grad():
    ref = w(head, leg, state).numpy()

torch.onnx.export(w, (head, leg, state), OUT, input_names=['head', 'leg', 'state'],
                  output_names=['logits'], opset_version=18, dynamo=False)

sess = ort.InferenceSession(OUT, providers=['CPUExecutionProvider'])
out = sess.run(None, {'head': head.numpy(), 'leg': leg.numpy(), 'state': state.numpy()})[0]
print('max |onnx - torch| =', float(np.abs(out - ref).max()))
meta = {'classes': ck['names'], 'ids': [int(i) for i in ck['ids']], 'img_size': 112}
json.dump(meta, open(OUT.replace('.onnx', '.json'), 'w'), indent=1)
print('saved', OUT, 'classes', meta['classes'])
