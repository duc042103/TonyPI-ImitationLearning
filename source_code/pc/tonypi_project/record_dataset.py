#!/usr/bin/python3
# coding=utf8
"""
Ghi dataset tho cho TonyPi bang tay cam (de train ACT tren PC).

Moi frame ghi:
  - image   : anh camera 480x640 (JPEG, BGR)
  - state   : vi tri do duoc cua 10 servo chan (ID 1-5, 9-13)
  - imu     : ax, ay, az, gx, gy, gz
  - action  : vi tri DICH (lenh gui xuong) cua 10 servo chan
  - command : action group dang chay (chi so trong meta.json/commands)

Tay cam:
  START          : bat dau ghi (1 bip) / dung va luu (2 bip)
  SELECT         : dang ghi -> huy episode hien tai; khong ghi -> xoa episode cuoi (1 bip dai)
  X              : ve tu the dung (stand)
  D-pad/can trai : len = tien (giu de di), xuong = lui (giu de di),
                   trai/phai = buoc ngang
  L2 / R2        : re trai / re phai

Cach dung:
    sudo systemctl stop tonypi joystick
    python3 /home/pi/TonyPi/data_collection/record_dataset.py --out /home/pi/tonypi_dataset/climbing --task "climb stairs"
    ... Ctrl+C de thoat
    sudo systemctl start tonypi joystick
"""
import os
import sys
import json
import time
import shutil
import argparse
import threading
import subprocess

import cv2
import numpy as np

os.environ['SDL_VIDEODRIVER'] = 'dummy'
import pygame

import hiwonder.Camera as Camera
import hiwonder.ActionGroupControl as AGC

LEG_IDS = [1, 2, 3, 4, 5, 9, 10, 11, 12, 13]
IMU_NAMES = ['ax', 'ay', 'az', 'gx', 'gy', 'gz']
COMMANDS = ['none', 'go_forward', 'back_fast', 'left_move', 'right_move',
            'turn_left', 'turn_right', 'stand']
CONTINUOUS = ('go_forward', 'back_fast')  # giu nut de di, tha ra thi dung

BUTTONS_DEFAULT = {'TRIANGLE': 0, 'CIRCLE': 1, 'CROSS': 2, 'SQUARE': 3,
                   'L1': 4, 'R1': 5, 'L2': 6, 'R2': 7, 'SELECT': 8, 'START': 9}
BUTTONS_SHANWAN = {'CROSS': 0, 'CIRCLE': 1, 'SQUARE': 3, 'TRIANGLE': 4,
                   'L1': 6, 'R1': 7, 'L2': 8, 'R2': 9, 'SELECT': 10, 'START': 11}

board = AGC.board
ctl = AGC.ctl


def beep(kind):
    if kind == 'start':
        board.set_buzzer(1900, 0.1, 0.1, 1)
    elif kind == 'save':
        board.set_buzzer(1900, 0.1, 0.1, 2)
    elif kind == 'delete':
        board.set_buzzer(1000, 0.6, 0.1, 1)
    elif kind == 'error':
        board.set_buzzer(600, 0.2, 0.1, 3)


# ---------- Bat lenh servo (action) ----------
_target_lock = threading.Lock()
_targets = {}
_orig_set = ctl.set_bus_servo_pulse


def _hooked_set(servo_id, pulse, use_time):
    with _target_lock:
        _targets[int(servo_id)] = int(pulse)
    return _orig_set(servo_id, pulse, use_time)


ctl.set_bus_servo_pulse = _hooked_set


# ---------- Chay action group ----------
class Mover:
    def __init__(self):
        self.th = None
        self.current = 'none'

    def busy(self):
        return self.th is not None and self.th.is_alive()

    def run(self, name, times=1):
        if self.busy():
            return
        self.current = name

        def _run():
            try:
                AGC.runActionGroup(name, times=times, with_stand=True)
            finally:
                self.current = 'none'

        self.th = threading.Thread(target=_run, daemon=True)
        self.th.start()

    def stop_continuous(self):
        if self.current in CONTINUOUS:
            AGC.stopActionGroup()


# ---------- Ghi du lieu ----------
class Recorder:
    def __init__(self, cam, mover, out, fps, task):
        self.cam, self.mover = cam, mover
        self.out, self.fps, self.task = out, fps, task
        self.recording = False
        self.th = None
        self.tmp_dir = None
        self.last_imu = [0.0] * 6
        self.state = None

    def next_index(self):
        eps = [d for d in os.listdir(self.out)
               if d.startswith('episode_') and not d.endswith('.tmp')]
        return len(eps)

    def read_state(self):
        if self.state is None:
            self.state = [500] * len(LEG_IDS)
        out = []
        for i, sid in enumerate(LEG_IDS):
            v = ctl.get_bus_servo_pulse(sid)
            out.append(self.state[i] if v is None else v)
        self.state = out
        return out

    def read_imu(self):
        d = board.get_imu()
        if d is not None:
            self.last_imu = list(d)
        return self.last_imu

    def start(self):
        self.ep_name = 'episode_%06d' % self.next_index()
        self.tmp_dir = os.path.join(self.out, self.ep_name + '.tmp')
        shutil.rmtree(self.tmp_dir, ignore_errors=True)
        os.makedirs(os.path.join(self.tmp_dir, 'images'))
        state = self.read_state()
        with _target_lock:
            for sid, v in zip(LEG_IDS, state):
                _targets.setdefault(sid, v)
        self.recording = True
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()
        print('[REC] Bat dau ghi', self.ep_name)

    def _loop(self):
        period = 1.0 / self.fps
        ts, states, imus, actions, cmds = [], [], [], [], []
        late = 0
        img_shape = None
        t0 = time.time()
        next_t = t0
        idx = 0
        while self.recording:
            frame = self.cam.frame
            if frame is None:
                time.sleep(0.005)
                continue
            img = frame.copy()
            t = time.time() - t0
            state = self.read_state()
            imu = self.read_imu()
            with _target_lock:
                act = [_targets.get(sid, s) for sid, s in zip(LEG_IDS, state)]
            cmd = COMMANDS.index(self.mover.current) if self.mover.current in COMMANDS else 0

            cv2.imwrite(os.path.join(self.tmp_dir, 'images', '%06d.jpg' % idx), img,
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            img_shape = list(img.shape)
            ts.append(t); states.append(state); imus.append(imu)
            actions.append(act); cmds.append(cmd)
            idx += 1

            next_t += period
            wait = next_t - time.time()
            if wait > 0:
                time.sleep(wait)
            else:
                late += 1
                next_t = time.time()
        self.result = dict(ts=ts, states=states, imus=imus, actions=actions,
                           cmds=cmds, late=late, img_shape=img_shape)

    def stop(self, save=True):
        self.recording = False
        self.th.join()
        r = self.result
        if not save or len(r['ts']) < 2:
            shutil.rmtree(self.tmp_dir, ignore_errors=True)
            print('[REC] Da huy episode')
            return False
        np.savez(os.path.join(self.tmp_dir, 'data.npz'),
                 timestamp=np.array(r['ts'], dtype=np.float64),
                 state=np.array(r['states'], dtype=np.float32),
                 imu=np.array(r['imus'], dtype=np.float32),
                 action=np.array(r['actions'], dtype=np.float32),
                 command=np.array(r['cmds'], dtype=np.int64))
        dur = r['ts'][-1]
        meta = {
            'task': self.task,
            'fps_target': self.fps,
            'fps_real': (len(r['ts']) - 1) / dur if dur > 0 else 0,
            'num_frames': len(r['ts']),
            'late_frames': r['late'],
            'duration_s': dur,
            'image_shape': r['img_shape'],
            'image_color': 'BGR (cv2)',
            'state_names': ['servo%d' % i for i in LEG_IDS],
            'imu_names': IMU_NAMES,
            'action_names': ['servo%d' % i for i in LEG_IDS],
            'commands': COMMANDS,
        }
        with open(os.path.join(self.tmp_dir, 'meta.json'), 'w') as f:
            json.dump(meta, f, indent=2)
        final = os.path.join(self.out, self.ep_name)
        os.rename(self.tmp_dir, final)
        print('[REC] Da luu %s: %d frame, %.1fs, fps thuc %.1f, tre %d frame'
              % (final, meta['num_frames'], dur, meta['fps_real'], r['late']))
        return True

    def delete_last(self):
        eps = sorted(d for d in os.listdir(self.out)
                     if d.startswith('episode_') and not d.endswith('.tmp'))
        if not eps:
            print('[REC] Khong co episode de xoa')
            return False
        shutil.rmtree(os.path.join(self.out, eps[-1]))
        print('[REC] Da xoa', eps[-1])
        return True


def service_active(name):
    r = subprocess.run(['systemctl', 'is-active', name], capture_output=True, text=True)
    return r.stdout.strip() == 'active'


def open_joystick():
    pygame.display.init()
    pygame.joystick.init()
    while pygame.joystick.get_count() == 0:
        print('Chua thay tay cam, dang cho...')
        time.sleep(1)
        pygame.joystick.quit(); pygame.joystick.init()
    js = pygame.joystick.Joystick(0)
    js.init()
    name = js.get_name()
    bmap = BUTTONS_SHANWAN if 'SHANWAN' in name.upper() else BUTTONS_DEFAULT
    print('Tay cam:', name)
    return js, bmap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='/home/pi/tonypi_dataset')
    ap.add_argument('--fps', type=float, default=15)
    ap.add_argument('--task', default='walk', help='mo ta task cho ca phien ghi')
    args = ap.parse_args()

    busy = [s for s in ('tonypi', 'joystick') if service_active(s)]
    if busy:
        print('Hay tat service truoc: sudo systemctl stop', ' '.join(busy))
        sys.exit(1)

    os.makedirs(args.out, exist_ok=True)
    board.enable_reception(True)

    cam = Camera.Camera(resolution=(640, 480))
    cam.camera_open()
    for _ in range(100):
        if cam.frame is not None:
            break
        time.sleep(0.05)
    if cam.frame is None:
        print('Khong mo duoc camera')
        sys.exit(1)

    js, B = open_joystick()
    mover = Mover()
    rec = Recorder(cam, mover, args.out, args.fps, args.task)

    AGC.runActionGroup('stand')
    print('San sang. START = ghi/dung, SELECT = xoa, X = dung thang. Ctrl+C de thoat.')
    print('Da co %d episode trong %s' % (rec.next_index(), args.out))

    prev = {k: 0 for k in B}
    try:
        while True:
            pygame.event.pump()
            btn = {k: js.get_button(v) for k, v in B.items()}
            pressed = {k for k in B if btn[k] and not prev[k]}
            prev = btn

            # --- Nut ghi du lieu ---
            if 'START' in pressed:
                if not rec.recording:
                    rec.start()
                    beep('start')
                else:
                    ok = rec.stop(save=True)
                    beep('save' if ok else 'error')
            if 'SELECT' in pressed:
                if rec.recording:
                    rec.stop(save=False)
                    beep('delete')
                else:
                    beep('delete' if rec.delete_last() else 'error')

            # --- Nut dieu khien robot ---
            act = None
            if 'CROSS' in pressed:
                act = 'stand'
            elif btn['L2']:
                act = 'turn_left'
            elif btn['R2']:
                act = 'turn_right'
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

            if act is None or (act not in CONTINUOUS and mover.current in CONTINUOUS):
                mover.stop_continuous()
            if act is not None:
                mover.run(act, times=0 if act in CONTINUOUS else 1)

            time.sleep(0.01)
    except KeyboardInterrupt:
        pass
    finally:
        if rec.recording:
            rec.stop(save=True)
        AGC.stopActionGroup()
        cam.camera_close()
        print('Thoat.')


if __name__ == '__main__':
    main()
