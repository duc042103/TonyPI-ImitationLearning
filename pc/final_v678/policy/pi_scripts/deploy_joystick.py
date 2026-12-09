#!/usr/bin/python3
# coding=utf8
"""
Dieu khien robot bang TAY CAM, bam nut MODE de BAT/TAT che do POLICY (model tu chay).

    sudo systemctl stop --no-block tonypi joystick; sleep 1; sudo systemctl kill -s SIGKILL tonypi joystick
    cd /home/pi/TonyPi/data_collection && python3 deploy_joystick.py --model /home/pi/cmd/cmd_v678_tonypi.onnx

Che do THU CONG (mac dinh, giong luc record):
    D-pad / can trai : tien (giu de di), lui, buoc ngang trai/phai
    L2 / R2          : xoay trai / xoay phai
    X (SQUARE)       : climb_stairs      B (CIRCLE): down_floor      L1: stand
Bam MODE  -> 1 BIP ngan  -> chay POLICY (model tu chay lien tuc, tay cam bi khoa tru MODE va L1)
Bam MODE lan nua (hoac L1) -> 2 bip -> dung policy, robot ve tu the dung, quay lai THU CONG.
Policy tu dung (3 bip) khi: phat hien nga, hoac chay 1 lenh qua --max-repeat lan lien tiep.
Ctrl+C: dung khan cap.

Neu bam MODE ma khong co gi xay ra: nut MODE cua tay cam co chi so khac. Chay
    python3 deploy_joystick.py --model x --show-buttons
bam tung nut de xem chi so, roi dung --mode-button <chi so>.
"""
import os
import sys
import json
import time
import argparse
import threading

import cv2
import numpy as np
import onnxruntime as ort
import pygame

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import record_newformat as R  # noqa: E402
import deploy_v67_live as D   # noqa: E402  (dung lai gravity_dir, tilt_deg, service_busy)

AGC = R.AGC
SERVO_IDS = list(range(1, 17))
DEFAULT_ALLOW = 'go_forward,left_move,right_move,turn_left_small_step,turn_right_small_step,climb_stairs'


class Policy:
    def __init__(self, sess, classes, HW, cams, sensors, args, base, logf, t0):
        self.sess, self.classes, self.HW = sess, classes, HW
        self.cams, self.sensors, self.args, self.base = cams, sensors, args, base
        self.logf, self.t0 = logf, t0
        self.allowed = set(x.strip() for x in args.allow.split(',') if x.strip())
        self.strict = {'climb_stairs': (args.climb_confirm, args.climb_prob)}
        self.on = False
        self.reason = ''
        self.th = None
        self.n_done = 0

    def start(self):
        self.on = True
        self.reason = ''
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()

    def stop(self):
        self.on = False
        AGC.stopActionGroup()
        if self.th is not None:
            self.th.join(timeout=8)

    def _predict(self):
        feed = {}
        for name in ('head', 'leg'):
            f = self.cams[name].frame
            if f is None:
                return None
            h_, w_ = self.HW[name]
            im = cv2.resize(f, (w_, h_), interpolation=cv2.INTER_AREA)
            feed[name] = np.ascontiguousarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None],
                                              dtype=np.float32)
        state, _ = self.sensors.get()
        feed['state'] = np.asarray([state], dtype=np.float32)
        logits = self.sess.run(None, feed)[0][0]
        p = np.exp(logits - logits.max())
        p /= p.sum()
        p_raw = p.copy()
        if 'none' in self.classes and self.args.none_scale != 1.0:
            p = p.copy()
            p[self.classes.index('none')] *= self.args.none_scale
            p /= p.sum()
        k = int(p.argmax())
        return self.classes[k], float(p[k]), p_raw

    def _log(self, name, prob, executed, tilt, p_raw):
        self.logf.write('%.2f,POLICY,%s,%.3f,%s,%.1f,%s\n' % (
            time.time() - self.t0, name, prob, executed, tilt, ','.join('%.3f' % x for x in p_raw)))
        self.logf.flush()

    def _loop(self):
        recent, last_cmd, repeat, last_tilt = [], None, 0, 0.0
        while self.on:
            r = self._predict()
            if r is None:
                time.sleep(0.1)
                continue
            name, prob, p_raw = r
            n_need, p_need = self.strict.get(name, (self.args.confirm, self.args.min_prob))
            ok = name in self.allowed and prob >= p_need
            recent.append(name if ok else None)
            recent = recent[-8:]
            print('-> %-22s %.0f%%%s' % (name, 100 * prob, '' if ok else '  (bo qua)'), flush=True)
            tail = recent[-n_need:]
            ready = ok and len(tail) == n_need and all(x == name for x in tail)
            executed = ''
            if ready and self.on:
                repeat = repeat + 1 if name == last_cmd else 1
                last_cmd = name
                if repeat > self.args.max_repeat:
                    self.reason = 'chay %s qua %d lan lien tiep' % (name, self.args.max_repeat)
                    self.on = False
                    self._log(name, prob, '', last_tilt, p_raw)
                    break
                executed = name
                self.n_done += 1
                print('=== CHAY %s (lenh #%d) ===' % (name, self.n_done), flush=True)
                AGC.runActionGroup(name, times=1, with_stand=True)
                if not self.on:
                    self._log(name, prob, executed, last_tilt, p_raw)
                    break
                time.sleep(self.args.cooldown)
                last_tilt = D.tilt_deg(self.sensors, self.base)
                print('    xong, do nghieng %.0f do' % last_tilt, flush=True)
                recent = []
                if last_tilt > self.args.fall_deg:
                    self.reason = 'FALL: robot lech %.0f do' % last_tilt
                    self.on = False
                    self._log(name, prob, executed, last_tilt, p_raw)
                    break
            self._log(name, prob, executed, last_tilt, p_raw)
            time.sleep(self.args.period)
        self.on = False


def show_buttons():
    pygame.display.init()
    pygame.joystick.init()
    while pygame.joystick.get_count() == 0:
        print('Chua thay tay cam...')
        time.sleep(1)
        pygame.joystick.quit(); pygame.joystick.init()
    js = pygame.joystick.Joystick(0); js.init()
    print('Tay cam:', js.get_name(), '| so nut:', js.get_numbuttons(), '| Ctrl+C de thoat')
    prev = [0] * js.get_numbuttons()
    try:
        while True:
            pygame.event.pump()
            for i in range(js.get_numbuttons()):
                v = js.get_button(i)
                if v and not prev[i]:
                    print('Nut so %d' % i, flush=True)
                prev[i] = v
            time.sleep(0.02)
    except KeyboardInterrupt:
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--mode-button', type=int, default=12, help='chi so nut MODE (xem --show-buttons)')
    ap.add_argument('--show-buttons', action='store_true', help='in chi so nut khi bam roi thoat')
    ap.add_argument('--allow', default=DEFAULT_ALLOW)
    ap.add_argument('--min-prob', type=float, default=0.3)
    ap.add_argument('--none-scale', type=float, default=1.0)
    ap.add_argument('--climb-prob', type=float, default=0.5)
    ap.add_argument('--climb-confirm', type=int, default=2)
    ap.add_argument('--confirm', type=int, default=1)
    ap.add_argument('--period', type=float, default=0.0)
    ap.add_argument('--cooldown', type=float, default=0.0)
    ap.add_argument('--max-repeat', type=int, default=12)
    ap.add_argument('--fall-deg', type=float, default=35.0)
    ap.add_argument('--head-pitch', type=float, default=50)
    ap.add_argument('--log', default='/home/pi/cmd/joy_%s.csv' % time.strftime('%Y%m%d_%H%M%S'))
    ap.add_argument('--view-port', type=int, default=8080)
    args = ap.parse_args()

    if args.show_buttons:
        show_buttons()
        return

    meta = json.load(open(os.path.splitext(args.model)[0] + '.json'))
    so = ort.SessionOptions()
    so.intra_op_num_threads = os.cpu_count() or 4
    sess = ort.InferenceSession(args.model, sess_options=so, providers=['CPUExecutionProvider'])
    HW = {k: tuple(v) for k, v in meta['img_hw'].items()}
    classes = meta['classes']
    bad = set(x.strip() for x in args.allow.split(',') if x.strip()) - set(classes)
    if bad:
        sys.exit('Lenh khong co trong model: %s' % sorted(bad))
    busy = D.service_busy()
    if busy:
        sys.exit('Hay tat service truoc: sudo systemctl stop --no-block %s; sleep 1; '
                 'sudo systemctl kill -s SIGKILL %s' % (' '.join(busy), ' '.join(busy)))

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

    def set_head():   # giong luc record: cui dau xuong
        pulse = max(500, min(2500, int(1500 - args.head_pitch * 11.1)))
        R.ctl.board.pwm_servo_set_position(0.5, [[1, pulse], [2, 1504]])
        print('Dau cui %.0f do (pulse %d)' % (args.head_pitch, pulse), flush=True)
        time.sleep(0.8)

    AGC.runActionGroup('stand')
    time.sleep(1.0)
    set_head()
    R.lock_cameras(list(cams.values()))

    class Status:
        current = 'MANUAL'
    if args.view_port:
        R.start_viewer(list(cams.values()), args.view_port, R.LiveData(sensors, Status()))
        print('[VIEW] http://192.168.149.1:%d' % args.view_port)

    time.sleep(0.7)
    base = D.gravity_dir(sensors)
    if base is None:
        print('!!! Khong doc duoc IMU -> KHONG co phat hien nga.')

    js, B = R.open_joystick()
    mode_btn = args.mode_button
    if mode_btn >= js.get_numbuttons():
        print('!!! Tay cam chi co %d nut, --mode-button %d khong hop le. Chay --show-buttons de xem.'
              % (js.get_numbuttons(), mode_btn))
    known = set(B.values()) | {mode_btn}
    warned = set()
    logf = open(args.log, 'w')
    logf.write('t,mode,pred,conf,executed,tilt,' + ','.join('p_' + c for c in classes) + '\n')
    t0 = time.time()
    policy = Policy(sess, classes, HW, cams, sensors, args, base, logf, t0)
    mover = R.Mover()
    mode = 'manual'
    prev = {k: 0 for k in B}
    prev_mode = 0
    prev_act = None
    print('\nSan sang. THU CONG. Bam MODE (nut so %d) de chay POLICY, bam lai de dung. Ctrl+C = dung khan cap.\n'
          '[LOG] %s' % (mode_btn, args.log), flush=True)

    def to_manual(beep_kind):
        policy.stop()
        AGC.runActionGroup('stand')
        mode_set('manual')
        R.beep(beep_kind)

    def mode_set(m):
        nonlocal mode
        mode = m
        Status.current = 'POLICY' if m == 'policy' else 'MANUAL'
        print('>>> CHE DO: %s' % ('POLICY (model tu chay)' if m == 'policy' else 'THU CONG'), flush=True)

    try:
        while True:
            pygame.event.pump()
            btn = {k: js.get_button(v) for k, v in B.items()}
            pressed = {k for k in B if btn[k] and not prev[k]}
            prev = btn
            m_now = js.get_button(mode_btn) if mode_btn < js.get_numbuttons() else 0
            mode_pressed = bool(m_now and not prev_mode)
            prev_mode = m_now
            for i in range(js.get_numbuttons()):
                if i not in known and js.get_button(i) and i not in warned:
                    warned.add(i)
                    print('(nut so %d chua gan. Neu day la MODE: --mode-button %d)' % (i, i), flush=True)

            if mode == 'policy':
                if not policy.on:   # policy tu dung (nga / lap qua nhieu)
                    print('!!! POLICY TU DUNG: %s' % (policy.reason or 'ket thuc'), flush=True)
                    to_manual('error')
                elif mode_pressed or 'L1' in pressed:
                    to_manual('save')
                time.sleep(0.01)
                continue

            if mode_pressed:
                if mover.busy():
                    AGC.stopActionGroup()
                    mover.th.join(timeout=5)
                mode_set('policy')
                R.beep('start')
                policy.start()
                time.sleep(0.01)
                continue

            # --- THU CONG (giong recorder) ---
            act = None
            if 'SQUARE' in pressed:
                act = 'climb_stairs'
            elif 'CIRCLE' in pressed:
                act = 'down_floor'
            elif 'L1' in pressed:
                act = 'stand'
            elif btn['L2']:
                act = R.TURN_LEFT
            elif btn['R2']:
                act = R.TURN_RIGHT
            else:
                hx, hy = js.get_hat(0) if js.get_numhats() > 0 else (0, 0)
                lx, ly = js.get_axis(0), js.get_axis(1)
                if hy == 1 or ly < -0.5:
                    act = 'go_forward'
                elif hy == -1 or ly > 0.5:
                    act = 'back_fast'
                elif hx == -1 or lx < -0.5:
                    act = 'left_move'
                elif hx == 1 or lx > 0.5:
                    act = 'right_move'
            if act != prev_act:
                prev_act = act
            if act is None or (act not in R.CONTINUOUS and mover.current in R.CONTINUOUS):
                mover.stop_continuous()
            if act is not None:
                mover.run(act, times=0 if act in R.CONTINUOUS else 1)
            time.sleep(0.01)
    except KeyboardInterrupt:
        print('\nDUNG KHAN CAP (Ctrl+C)')
    finally:
        policy.on = False
        AGC.stopActionGroup()
        time.sleep(0.5)
        AGC.runActionGroup('stand')
        sensors.running = False
        for cam in cams.values():
            cam.close()
        print('Thoat. Log: %s' % args.log)


if __name__ == '__main__':
    main()

