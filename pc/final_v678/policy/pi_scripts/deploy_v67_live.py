#!/usr/bin/python3
# coding=utf8
"""
Chay robot TU DONG LIEN TUC bang model v67 (real-time). Ban dung canh robot de quan sat.

    python3 deploy_v67_live.py --model /home/pi/cmd/cmd_v67_tonypi.onnx

DIEU KHIEN (go vao terminal dang chay script):
    Enter  = TAM DUNG / TIEP TUC (robot dung yen, model van du doan nhung khong chay lenh)
    q + Enter = THOAT (ve tu the stand)
    Ctrl+C = DUNG KHAN CAP (dung action group, ve tu the stand)

AN TOAN:
  - Chi chay lenh trong --allow. Moi lenh phai duoc model chon lien tiep N lan voi xac suat >= nguong.
    climb_stairs bi kho hon: 3 lan lien tiep va xac suat >= 0.90 (v67 hay nham 'none' -> climb_stairs).
  - Phat hien nga: do huong trong luc (IMU) luc robot dung yen truoc/sau moi lenh. Lech > --fall-deg so voi
    luc bat dau -> dung han, khong chay them lenh nao.
  - Chay cung 1 lenh qua --max-repeat lan lien tiep -> tu dong TAM DUNG de ban kiem tra.
  - Sau moi lenh co --cooldown giay nghi va phai du lai N du doan moi.
  - Khong co --execute thi chi xem, khong cu dong.
"""
import os
import sys
import json
import time
import math
import argparse
import threading
import subprocess

import cv2
import numpy as np
import onnxruntime as ort

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import record_newformat as R  # noqa: E402

AGC = R.AGC
SERVO_IDS = list(range(1, 17))
DEFAULT_ALLOW = 'go_forward,left_move,right_move,turn_right_small_step,climb_stairs'
STRICT = {'climb_stairs': (3, 0.90)}   # lenh nguy hiem: (so lan xac nhan, xac suat toi thieu)


def service_busy():
    return [s for s in ('tonypi', 'joystick')
            if subprocess.run(['systemctl', 'is-active', s], capture_output=True, text=True).stdout.strip() == 'active']


def gravity_dir(sensors, n=8, dt=0.05):  # luc khoi dong lay n=8; luc chay dung tilt_deg (3 mau, nhanh)
    """Huong trong luc trung binh (vector don vi) tu IMU luc robot dung yen."""
    acc = []
    for _ in range(n):
        _, imu = sensors.get()
        a = np.asarray(imu[:3], dtype=np.float64)
        if np.linalg.norm(a) > 1e-6:
            acc.append(a)
        time.sleep(dt)
    if not acc:
        return None
    m = np.mean(acc, axis=0)
    return m / np.linalg.norm(m)


def tilt_deg(sensors, base):
    if base is None:
        return 0.0
    g = gravity_dir(sensors, n=3, dt=0.02)
    if g is None:
        return 0.0
    return math.degrees(math.acos(float(np.clip(np.dot(g, base), -1, 1))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--watch-only', action='store_true', help='chi xem, khong cho robot cu dong')
    ap.add_argument('--allow', default=DEFAULT_ALLOW, help='cac lenh duoc phep, cach nhau dau phay')
    ap.add_argument('--min-prob', type=float, default=0.4)
    ap.add_argument('--climb-prob', type=float, default=0.9, help='xac suat toi thieu cho climb_stairs')
    ap.add_argument('--climb-confirm', type=int, default=3)
    ap.add_argument('--none-scale', type=float, default=0.3, help='nhan xac suat none voi he so nay (nho hon = it dung yen hon, 1 = tat)')
    ap.add_argument('--confirm', type=int, default=1, help='so du doan lien tiep giong nhau de chay')
    ap.add_argument('--period', type=float, default=0.0)
    ap.add_argument('--cooldown', type=float, default=0.0)
    ap.add_argument('--max-repeat', type=int, default=12, help='cung 1 lenh lien tiep qua so nay thi tam dung')
    ap.add_argument('--max-seconds', type=float, default=0, help='0 = khong gioi han')
    ap.add_argument('--fall-deg', type=float, default=35.0)
    ap.add_argument('--log', default='/home/pi/cmd/live_v67_%s.csv' % time.strftime('%Y%m%d_%H%M%S'))
    ap.add_argument('--head-pitch', type=float, default=50, help='do cui dau (giong luc record, mac dinh 50)')
    ap.add_argument('--view-port', type=int, default=8080)
    args = ap.parse_args()
    execute = not args.watch_only
    strict = {'climb_stairs': (args.climb_confirm, args.climb_prob)}
    allowed = set(x.strip() for x in args.allow.split(',') if x.strip())

    meta = json.load(open(os.path.splitext(args.model)[0] + '.json'))
    so = ort.SessionOptions()
    so.intra_op_num_threads = os.cpu_count() or 4
    sess = ort.InferenceSession(args.model, sess_options=so, providers=['CPUExecutionProvider'])
    HW = {k: tuple(v) for k, v in meta['img_hw'].items()}
    classes = meta['classes']
    bad = allowed - set(classes)
    if bad:
        sys.exit('Lenh khong co trong model: %s' % sorted(bad))

    if execute:
        busy = service_busy()
        if busy:
            sys.exit('Hay tat service truoc: sudo systemctl kill -s SIGKILL ' + ' '.join(busy))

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

    def set_head():
        # GIONG LUC RECORD: cui dau xuong (servo 1) va de servo 2 o giua. Thieu buoc nay camera dau nhin thang
        # -> anh khac hoan toan du lieu train.
        pulse = max(500, min(2500, int(1500 - args.head_pitch * 11.1)))
        R.ctl.board.pwm_servo_set_position(0.5, [[1, pulse], [2, 1504]])
        print('Dau cui %.0f do (pulse %d)' % (args.head_pitch, pulse), flush=True)
        time.sleep(0.8)
    set_head()
    R.lock_cameras(list(cams.values()))
    if args.view_port:
        class Status:
            current = 'v67-live'
        R.start_viewer(list(cams.values()), args.view_port, R.LiveData(sensors, Status()))
        print('[VIEW] http://192.168.149.1:%d' % args.view_port)

    print('Che do: %s | lenh duoc phep: %s' % ('TU CHAY LIEN TUC' if execute else 'CHI XEM', sorted(allowed)))
    base = None
    if execute:
        input('Dat robot dung dung vi tri truoc bac thang, ban dung canh san sang do robot. Enter de bat dau... ')
        AGC.runActionGroup('stand')
        time.sleep(1.0)
        set_head()   # stand co the dua dau ve vi tri cu
        time.sleep(0.7)
        base = gravity_dir(sensors)
        if base is None:
            print('!!! Khong doc duoc IMU -> KHONG co phat hien nga. Ban phai tu canh chung.')
        else:
            print('Da luu huong dung (IMU). Nga neu lech > %.0f do.' % args.fall_deg)

    state_lock = threading.Lock()
    ctl = {'paused': False, 'quit': False}

    def stdin_loop():
        while not ctl['quit']:
            try:
                s = sys.stdin.readline()
            except Exception:
                return
            if s == '':
                return
            with state_lock:
                if s.strip().lower() == 'q':
                    ctl['quit'] = True
                    print('>>> THOAT sau lenh hien tai', flush=True)
                else:
                    ctl['paused'] = not ctl['paused']
                    print('>>> %s' % ('TAM DUNG (Enter de tiep tuc)' if ctl['paused'] else 'TIEP TUC'), flush=True)
    threading.Thread(target=stdin_loop, daemon=True).start()

    recent, last_cmd, repeat, n_done, last_tilt = [], None, 0, 0, 0.0
    logf = open(args.log, 'w')
    logf.write('t,pred,conf,executed,tilt,' + ','.join('p_' + c for c in classes) + '\n')
    print('[LOG] ' + args.log)
    print('Enter = tam dung/tiep tuc | q+Enter = thoat | Ctrl+C = dung khan cap\n')
    t0 = time.time()
    try:
        while not ctl['quit']:
            if args.max_seconds and time.time() - t0 > args.max_seconds:
                print('Het %.0f giay -> dung.' % args.max_seconds)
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
            p_raw = p.copy()
            if 'none' in classes and args.none_scale != 1.0:
                p = p.copy()
                p[classes.index('none')] *= args.none_scale
                p /= p.sum()
            k = int(p.argmax())
            name, prob = classes[k], float(p[k])
            executed = ''
            tilt = 0.0

            if ctl['paused']:
                recent = []
                print('[PAUSE] -> %-22s %.0f%%' % (name, 100 * prob), flush=True)
            else:
                n_need, p_need = strict.get(name, (args.confirm, args.min_prob))
                ok = name in allowed and prob >= p_need
                recent.append(name if ok else None)
                recent = recent[-8:]
                print('-> %-22s %.0f%%%s' % (name, 100 * prob, '' if ok else '  (bo qua)'), flush=True)
                tail = recent[-n_need:]
                ready = ok and len(tail) == n_need and all(x == name for x in tail)
                if ready and execute:
                    tilt = last_tilt   # da do ngay sau lenh truoc, khong do lai de khoi mat thoi gian
                    repeat = repeat + 1 if name == last_cmd else 1
                    last_cmd = name
                    if repeat > args.max_repeat:
                        print('!!! Da chay %s %d lan lien tiep -> TAM DUNG. Kiem tra robot roi Enter de tiep tuc.'
                              % (name, args.max_repeat), flush=True)
                        ctl['paused'] = True
                        repeat = 0
                        recent = []
                    else:
                        executed = name
                        n_done += 1
                        print('=== CHAY %s (lenh #%d) ===' % (name, n_done), flush=True)
                        AGC.runActionGroup(name, times=1, with_stand=True)
                        time.sleep(args.cooldown)
                        tilt = last_tilt = tilt_deg(sensors, base)
                        print('    xong, do nghieng %.0f do' % tilt, flush=True)
                        recent = []
                        if tilt > args.fall_deg:
                            print('!!! ROBOT CO THE DA NGA (lech %.0f do) -> DUNG.' % tilt)
                            logf.write('%.2f,%s,%.3f,%s,%.1f,%s\n' % (time.time() - t0, name, prob, executed, tilt,
                                                                      ','.join('%.3f' % x for x in p_raw)))
                            break
                elif ready:
                    recent = []
            logf.write('%.2f,%s,%.3f,%s,%.1f,%s\n' % (time.time() - t0, name, prob, executed, tilt,
                                                      ','.join('%.3f' % x for x in p_raw)))
            logf.flush()
            time.sleep(args.period)
    except KeyboardInterrupt:
        print('\nDUNG KHAN CAP (Ctrl+C)')
    finally:
        ctl['quit'] = True
        if execute:
            AGC.stopActionGroup()
            time.sleep(0.5)
            AGC.runActionGroup('stand')
        sensors.running = False
        for cam in cams.values():
            cam.close()
        print('Thoat. Tong %d lenh da chay. Log: %s' % (n_done, args.log))


if __name__ == '__main__':
    main()

