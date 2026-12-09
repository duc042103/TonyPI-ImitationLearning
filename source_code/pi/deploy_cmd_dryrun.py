#!/usr/bin/python3
# coding=utf8
"""
DRY-RUN cua bo phan loai lenh (action group) tren TonyPi.
Chi doc camera + servo va IN ra lenh model se chon. KHONG chay action group, KHONG gui lenh servo.

    python3 deploy_cmd_dryrun.py --model /home/pi/cmd/cmd_tonypi.onnx --seconds 60
"""
import os
import sys
import json
import time
import argparse

import cv2
import numpy as np
import onnxruntime as ort

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import record_newformat as R  # noqa: E402  (camera + servo doc, giong luc ghi)

SERVO_IDS = list(range(1, 17))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--seconds', type=float, default=60)
    ap.add_argument('--period', type=float, default=1.0, help='giay giua 2 lan du doan')
    ap.add_argument('--view-port', type=int, default=8080, help='trang xem 2 camera (0 = tat)')
    args = ap.parse_args()

    meta = json.load(open(os.path.splitext(args.model)[0] + '.json'))
    sess = ort.InferenceSession(args.model, providers=['CPUExecutionProvider'])
    sz = meta.get('img_size')
    if 'img_hw' in meta:   # model full-res: moi camera co kich thuoc rieng (H, W)
        HW = {k: tuple(v) for k, v in meta['img_hw'].items()}
    else:
        HW = {'head': (sz, sz), 'leg': (sz, sz)}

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
    R.lock_cameras(list(cams.values()))
    if args.view_port:
        class Status:
            current = 'cmd-dryrun'
        live = R.LiveData(sensors, Status())
        R.start_viewer(list(cams.values()), args.view_port, live)
        print('[VIEW] Xem 2 camera: http://192.168.149.1:%d' % args.view_port)
    print('[dry-run] Khong cu dong robot. Ctrl+C de thoat.')
    print('classes:', meta['classes'])

    t0 = time.time()
    try:
        while time.time() - t0 < args.seconds:
            feed = {}
            for name in ('head', 'leg'):
                f = cams[name].frame
                if f is None:
                    break
                h_, w_ = HW[name]
                im = cv2.resize(f, (w_, h_), interpolation=cv2.INTER_AREA)
                feed[name] = np.ascontiguousarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None],
                                                  dtype=np.float32)
            if len(feed) < 2:
                time.sleep(0.1)
                continue
            state, _ = sensors.get()
            feed['state'] = np.asarray([state], dtype=np.float32)
            logits = sess.run(None, feed)[0][0]
            p = np.exp(logits - logits.max())
            p /= p.sum()
            k = int(p.argmax())
            top = ', '.join('%s %.0f%%' % (meta['classes'][i], 100 * p[i])
                            for i in np.argsort(-p)[:3])
            print('[%5.1fs] -> %-22s (%s)' % (time.time() - t0, meta['classes'][k], top), flush=True)
            time.sleep(args.period)
    except KeyboardInterrupt:
        print('\nDung.')
    finally:
        sensors.running = False
        for cam in cams.values():
            cam.close()


if __name__ == '__main__':
    main()
