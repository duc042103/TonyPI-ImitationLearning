#!/usr/bin/python3
# coding=utf8
"""
CHAN DOAN (chi doc, KHONG cu dong robot): kiem tra dau vao cua bo phan loai.
Moi giay in: do sang trung binh cua 2 camera, ma hash cua frame (de biet frame co doi khong),
16 gia tri servo, va du doan cua model.

    python3 diag_cmd_inputs.py --model /home/pi/cmd/cmd_full_tonypi.onnx --seconds 40
"""
import os
import sys
import json
import time
import hashlib
import argparse

import cv2
import numpy as np
import onnxruntime as ort

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import record_newformat as R  # noqa: E402

SERVO_IDS = list(range(1, 17))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--seconds', type=float, default=40)
    args = ap.parse_args()

    meta = json.load(open(os.path.splitext(args.model)[0] + '.json'))
    sess = ort.InferenceSession(args.model, providers=['CPUExecutionProvider'])
    HW = {k: tuple(v) for k, v in meta['img_hw'].items()}
    classes = meta['classes']

    R.board.enable_reception(True)
    cfgs = []
    for key in ('observation.images.head', 'observation.images.leg'):
        c = [c for c in R.CAMERAS if c['key'] == key]
        if not c or not os.path.exists(c[0]['dev']):
            sys.exit('Khong thay camera %s' % key)
        cfgs.append(c[0])
    cams = {c['key'].split('.')[-1]: R.UVCCamera(c) for c in cfgs}
    for cam in cams.values():
        if not cam.wait():
            sys.exit('Khong mo duoc camera %s' % cam.key)
    sensors = R.SensorReader(SERVO_IDS)

    print('t(s) | head: bright hash | leg: bright hash | servo[1..16] | pred', flush=True)
    t0 = time.time()
    try:
        while time.time() - t0 < args.seconds:
            feed, info = {}, []
            for name in ('head', 'leg'):
                f = cams[name].frame
                if f is None:
                    break
                small = cv2.resize(f, (32, 32), interpolation=cv2.INTER_AREA)
                info.append('%5.1f %s' % (float(f.mean()), hashlib.md5(small.tobytes()).hexdigest()[:6]))
                h_, w_ = HW[name]
                im = cv2.resize(f, (w_, h_), interpolation=cv2.INTER_AREA)
                feed[name] = np.ascontiguousarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None],
                                                  dtype=np.float32)
            if len(feed) < 2:
                time.sleep(0.2)
                continue
            state, _ = sensors.get()
            feed['state'] = np.asarray([state], dtype=np.float32)
            logits = sess.run(None, feed)[0][0]
            p = np.exp(logits - logits.max())
            p /= p.sum()
            pred = '%s %.0f%%' % (classes[int(p.argmax())], 100 * p.max())
            print('%5.1f | %s | %s | %s | %s' % (time.time() - t0, info[0], info[1],
                  ' '.join('%d' % v for v in state), pred), flush=True)
            time.sleep(1.0)
    except KeyboardInterrupt:
        print('\nDung.')
    finally:
        sensors.running = False
        for cam in cams.values():
            cam.close()


if __name__ == '__main__':
    main()
