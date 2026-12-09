#!/usr/bin/python3
# coding=utf8
"""
Chay policy ACT da train (train_act.py) tren robot TonyPi. Chay la robot di luon.

    sudo systemctl stop tonypi joystick
    python3 /home/pi/TonyPi/data_collection/deploy_act.py --ckpt /home/pi/act/best.pt

Cach hoat dong:
  - Mo camera + khoa mau/do sang GIONG HET luc ghi dataset (record_newformat.lock_cameras)
  - Robot dung day (stand), cui dau --head-pitch (phai giong luc ghi), dem nguoc 3s
  - 1 thread chay model lien tuc: lay anh + state moi nhat -> du doan 1 chunk action
  - Vong dieu khien chay dung fps cua dataset, moi buoc gui 1 action trong chunk moi nhat
    (bu tre: chunk tinh tu buoc k0, dang o buoc k -> dung action thu k-k0)
  - Ctrl+C: dung, robot ve tu the dung

Xem camera + bieu do realtime: http://192.168.149.1:8080 (--view-port 0 de tat)
Can file train_act.py (chua model) nam cung thu muc.
"""
import os
import sys
import time
import argparse
import threading

import cv2
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import record_newformat as R          # camera, servo, cam bien, trang xem (giong luc ghi)
from train_act import build_model

AGC, ctl, board = R.AGC, R.ctl, R.board


class PolicyRunner:
    def __init__(self, model, cfg, cams, sensors, device):
        self.model, self.cfg, self.cams, self.sensors, self.dev = model, cfg, cams, sensors, device
        self.cam_by_key = {c.key: c for c in cams}
        self.lock = threading.Lock()
        self.chunk, self.k0 = None, 0
        self.step = 0                    # buoc dieu khien hien tai (main loop tang)
        self.infer_ms = 0.0
        self.running = True
        self.th = threading.Thread(target=self._loop, daemon=True)

    def obs(self):
        state, imu = self.sensors.get()
        imgs = []
        for k in self.cfg['cams']:
            f = self.cam_by_key[k].frame
            W, H = self.cfg['img_sizes'][k]
            im = cv2.cvtColor(cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            imgs.append(torch.from_numpy(im).permute(2, 0, 1)[None].float().div(255).to(self.dev))
        st = torch.tensor([state], dtype=torch.float32, device=self.dev)
        iu = torch.tensor([imu], dtype=torch.float32, device=self.dev)
        return st, imgs, iu

    def _loop(self):
        while self.running:
            k0 = self.step
            st, imgs, iu = self.obs()
            t = time.time()
            with torch.inference_mode():
                chunk = self.model.predict(st, imgs, iu)[0].cpu().numpy()
            dt = (time.time() - t) * 1000
            with self.lock:
                self.chunk, self.k0 = chunk, k0
                self.infer_ms = dt if not self.infer_ms else 0.8 * self.infer_ms + 0.2 * dt

    def current(self, k):
        with self.lock:
            if self.chunk is None:
                return None, 0
            i = k - self.k0
            return self.chunk[min(i, len(self.chunk) - 1)], i


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument('--ckpt', required=True, help='checkpoint tu train_act.py (best.pt / last.pt)')
    ap.add_argument('--head-pitch', type=float, default=80, help='goc cui dau (GIONG luc ghi data)')
    ap.add_argument('--fps', type=float, default=0, help='0 = dung fps cua dataset')
    ap.add_argument('--move-ms', type=int, default=0,
                    help='thoi gian servo di toi moi action (0 = 1 chu ky = 1000/fps)')
    ap.add_argument('--duration', type=float, default=0, help='tu dung sau N giay (0 = chay mai)')
    ap.add_argument('--margin', type=float, default=30,
                    help='gioi han action trong [min-margin, max+margin] cua dataset')
    ap.add_argument('--threads', type=int, default=4, help='so luong CPU cho model')
    ap.add_argument('--view-port', type=int, default=8080, help='0 = tat trang xem')
    ap.add_argument('--dry-run', action='store_true', help='chi chay model, KHONG gui lenh servo')
    args = ap.parse_args()

    busy = [s for s in ('tonypi', 'joystick') if R.service_active(s)]
    if busy:
        print('Hay tat service truoc: sudo systemctl stop', ' '.join(busy))
        sys.exit(1)

    # ---- model ----
    torch.set_num_threads(args.threads)
    dev = torch.device('cpu')
    ck = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    cfg, stats = ck['config'], ck['stats']
    model = build_model(ck, dev)
    fps = args.fps or cfg['fps']
    period = 1.0 / fps
    move_ms = args.move_ms or int(1000 / fps)
    servo_ids = [int(n.replace('servo', '')) for n in cfg['action_names']]
    lo = np.array(stats['action_min']) - args.margin
    hi = np.array(stats['action_max']) + args.margin
    print('[policy] %s (step %s) | camera %s | chunk %d | fps %.0f' % (
        args.ckpt, ck.get('step'), [k.split('.')[-1] for k in cfg['cams']],
        cfg['chunk_size'], fps))

    # ---- phan cung ----
    board.enable_reception(True)
    cfgs = []
    for k in cfg['cams']:
        c = [c for c in R.CAMERAS if c['key'] == k]
        if not c or not os.path.exists(c[0]['dev']):
            print('Khong thay camera %s ma model can' % k)
            sys.exit(1)
        cfgs.append(c[0])
    cams = [R.UVCCamera(c) for c in cfgs]
    for c in cams:
        if not c.wait():
            print('Khong mo duoc camera %s' % c.key)
            sys.exit(1)
    sensors = R.SensorReader(servo_ids)

    if not args.dry_run:
        AGC.runActionGroup('stand')
        head_pulse = max(500, min(2500, int(1500 - args.head_pitch * 11.1)))
        ctl.set_pwm_servo_pulse(1, head_pulse, 500)
        time.sleep(0.6)
    R.lock_cameras(cams)

    class Status:            # cho trang xem
        current = 'policy'
    if args.view_port:
        live = R.LiveData(sensors, Status())
        R.start_viewer(cams, args.view_port, live)

    runner = PolicyRunner(model, cfg, cams, sensors, dev)
    runner.th.start()
    print('[policy] Dang khoi dong model...')
    while runner.chunk is None:
        time.sleep(0.05)
    print('[policy] Model chay %.0f ms/lan. Bat dau sau 3s (Ctrl+C de dung)...' % runner.infer_ms)
    for i in (3, 2, 1):
        print('  %d...' % i)
        time.sleep(1)

    R.VIEW.update(rec=True, ep=0, t0=time.time(), head=args.head_pitch, cmd='policy')
    t_start = time.time()
    next_t = time.time()
    k, late, stale = 0, 0, 0
    try:
        while True:
            runner.step = k
            a, idx = runner.current(k)
            if idx >= cfg['chunk_size']:
                stale += 1          # model cham hon chunk -> giu action cuoi
            a = np.clip(a, lo, hi)
            if not args.dry_run:
                mt = 500 if k == 0 else move_ms      # buoc dau di cham vao vi tri
                for sid, p in zip(servo_ids, a):
                    ctl.set_bus_servo_pulse(sid, int(round(p)), mt)
                if k == 0:
                    time.sleep(0.5)
            if k % int(fps * 2) == 0:
                print('[policy] t=%5.1fs | model %4.0f ms | dung action #%d trong chunk | '
                      'tre %d | het chunk %d' % (time.time() - t_start, runner.infer_ms,
                                                  idx, late, stale), flush=True)
            k += 1
            if args.duration and time.time() - t_start > args.duration:
                print('[policy] Het %.0fs -> dung' % args.duration)
                break
            next_t += period
            w = next_t - time.time()
            if w > 0:
                time.sleep(w)
            else:
                late += 1
                next_t = time.time()
    except KeyboardInterrupt:
        print('\n[policy] Dung (Ctrl+C)')
    finally:
        runner.running = False
        runner.th.join(timeout=5)       # cho model chay xong lan cuoi roi moi thoat
        R.VIEW.update(rec=False)
        if not args.dry_run:
            AGC.runActionGroup('stand')
        sensors.running = False
        for c in cams:
            c.close()
        print('Thoat.')


if __name__ == '__main__':
    main()
