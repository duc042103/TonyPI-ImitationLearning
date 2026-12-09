#!/usr/bin/python3
# coding=utf8
"""
Deploy bo phan loai lenh (action group) len TonyPi, CO NGUOI XAC NHAN TUNG LENH.

    # 1. chi xem model se chon gi (khong cu dong)
    python3 deploy_cmd.py --model /home/pi/cmd/cmd_tonypi.onnx
    # 2. cho phep robot chay action group (moi lenh deu hoi xac nhan)
    python3 deploy_cmd.py --model /home/pi/cmd/cmd_tonypi.onnx --execute

Quy tac an toan:
  - Khong co --execute thi KHONG bao gio gui lenh den robot.
  - Chi chay lenh trong ALLOWED, va chi khi model chon cung 1 lenh CONFIRM_N lan lien tiep voi xac suat >= --min-prob.
  - Moi lenh chay can ban nhan Enter. 's' = bo qua, 'q' = dung.
  - Co gioi han so lenh (--max-actions). Ctrl+C: dung action group, ve tu the dung.
  - Sau moi lenh co thoi gian nghi (--cooldown) va phai du CONFIRM_N du doan moi moi duoc chay lenh tiep.
"""
import os
import sys
import json
import time
import argparse
import subprocess

import cv2
import numpy as np
import onnxruntime as ort

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import record_newformat as R  # noqa: E402

AGC = R.AGC
SERVO_IDS = list(range(1, 17))
ALLOWED = {'go_forward', 'left_move', 'right_move', 'climb_stairs',
           'turn_left_small_step', 'turn_right_small_step'}
CONFIRM_N = 3


def service_busy():
    return [s for s in ('tonypi', 'joystick')
            if subprocess.run(['systemctl', 'is-active', s], capture_output=True, text=True).stdout.strip() == 'active']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--execute', action='store_true', help='cho phep robot chay lenh (mac dinh: chi xem)')
    ap.add_argument('--min-prob', type=float, default=0.6)
    ap.add_argument('--period', type=float, default=1.0)
    ap.add_argument('--cooldown', type=float, default=2.0)
    ap.add_argument('--max-actions', type=int, default=5)
    ap.add_argument('--view-port', type=int, default=8080)
    args = ap.parse_args()

    meta = json.load(open(os.path.splitext(args.model)[0] + '.json'))
    sess = ort.InferenceSession(args.model, providers=['CPUExecutionProvider'])
    sz = meta.get('img_size')
    if 'img_hw' in meta:   # model full-res: moi camera co kich thuoc rieng (H, W)
        HW = {k: tuple(v) for k, v in meta['img_hw'].items()}
    else:
        HW = {'head': (sz, sz), 'leg': (sz, sz)}
    classes = meta['classes']

    if args.execute:
        busy = service_busy()
        if busy:
            sys.exit('Hay tat service truoc: sudo systemctl stop ' + ' '.join(busy))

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
            current = 'cmd-deploy'
        R.start_viewer(list(cams.values()), args.view_port, R.LiveData(sensors, Status()))
        print('[VIEW] http://192.168.149.1:%d' % args.view_port)

    mode = 'THUC THI (--execute)' if args.execute else 'CHI XEM (khong cu dong)'
    print('Che do: %s | lenh duoc phep: %s' % (mode, sorted(ALLOWED)))
    if args.execute:
        input('Robot se dung o tu the STAND. Dat robot dung dung vi tri, co nguoi do, roi Enter de bat dau... ')
        AGC.runActionGroup('stand')
        time.sleep(0.5)

    recent, done_actions = [], 0
    try:
        while True:
            if done_actions >= args.max_actions:
                print('Da dat gioi han %d lenh -> dung.' % args.max_actions)
                break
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
            name, prob = classes[k], float(p[k])
            print('-> %-22s %.0f%%' % (name, 100 * prob), flush=True)

            recent.append(name if prob >= args.min_prob else None)
            recent = recent[-CONFIRM_N:]
            ready = (len(recent) == CONFIRM_N and recent[0] is not None and len(set(recent)) == 1
                     and recent[0] in ALLOWED)
            if ready:
                cmd = recent[0]
                print('Model de nghi: %s (%d lan lien tiep)' % (cmd, CONFIRM_N))
                if not args.execute:
                    recent = []
                else:
                    ans = input('  Enter = chay, s = bo qua, q = dung: ').strip().lower()
                    recent = []
                    if ans == 'q':
                        break
                    if ans == '':
                        AGC.runActionGroup(cmd, times=1, with_stand=True)
                        done_actions += 1
                        print('  da chay %s (%d/%d)' % (cmd, done_actions, args.max_actions), flush=True)
                        time.sleep(args.cooldown)
            time.sleep(args.period)
    except KeyboardInterrupt:
        print('\nDung (Ctrl+C)')
    finally:
        if args.execute:
            AGC.stopActionGroup()
            time.sleep(0.5)
            AGC.runActionGroup('stand')
        sensors.running = False
        for cam in cams.values():
            cam.close()
        print('Thoat.')


if __name__ == '__main__':
    main()
