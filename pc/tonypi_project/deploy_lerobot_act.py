#!/usr/bin/python3
# coding=utf8
"""
Chay policy ACT train bang LeRobot (train_tonypi_act.py -> export_act_onnx.py) tren robot TonyPi.
Khong can cai lerobot tren Pi, chi can: onnxruntime, numpy, opencv (pip3 install onnxruntime).

    sudo systemctl stop tonypi joystick
    python3 deploy_lerobot_act.py --model /home/pi/act/act_tonypi.onnx --dry-run   # thu truoc, khong gui lenh servo
    python3 deploy_lerobot_act.py --model /home/pi/act/act_tonypi.onnx

Can copy 2 file cung ten: act_tonypi.onnx + act_tonypi.json (tu outputs/tonypi_act_v2-30/).
Phai dat file nay canh record_newformat.py (dung lai camera/servo/cam bien giong luc ghi data).

Cach hoat dong giong deploy_act.py: 1 thread chay model lien tuc -> chunk action moi nhat;
vong dieu khien gui 1 action / buoc theo fps cua dataset; Ctrl+C -> dung, robot ve tu the dung.
"""
import os
import sys
import json
import time
import argparse
import signal
import threading

import cv2
import numpy as np
import onnxruntime as ort

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import record_newformat as R          # camera, servo, cam bien (giong luc ghi)

AGC, ctl, board = R.AGC, R.ctl, R.board


class PolicyRunner:
    def __init__(self, sess, meta, cams, sensors, ens=8, n_keep=3):
        self.sess, self.meta, self.sensors = sess, meta, sensors
        self.ens, self.chunks, self.n_keep = ens, [], n_keep   # chunks: [(k0, chunk)] cu -> moi
        self.cam_by_key = {c.key.split('.')[-1]: c for c in cams}
        self.lock = threading.Lock()
        self.chunk, self.k0 = None, 0
        self.step = 0
        self.infer_ms = 0.0
        self.running = True
        self.th = threading.Thread(target=self._loop, daemon=True)

    def obs(self):
        state, _imu = self.sensors.get()          # ACT (LeRobot) khong dung IMU
        feed = {'state': np.asarray([state], dtype=np.float32)}
        for name in self.meta['cams']:
            f = self.cam_by_key[name].frame       # BGR, da xoay giong luc ghi (head 480x640, leg 640x480)
            c, h, w = self.meta['img_shapes'][name]
            if f.shape[0] != h or f.shape[1] != w:
                f = cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
            feed[name] = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
        return feed

    def _loop(self):
        while self.running:
            k0 = self.step
            feed = self.obs()
            t = time.time()
            chunk = self.sess.run(None, feed)[0][0]          # (chunk, 16) pulse servo tho
            dt = (time.time() - t) * 1000
            with self.lock:
                self.chunk, self.k0 = chunk, k0
                self.chunks = (self.chunks + [(k0, self.step, chunk)])[-self.n_keep:]
                self.infer_ms = dt if not self.infer_ms else 0.8 * self.infer_ms + 0.2 * dt

    def current(self, k):
        with self.lock:
            if self.chunk is None:
                return None, 0
            i = k - self.k0                       # model cham -> dung action thu k-k0 cua chunk (bu tre)
            if self.ens <= 0:
                return self.chunk[min(i, len(self.chunk) - 1)], i
            # Crossfade: khi chunk moi ve, chuyen DAN tu chunk cu sang chunk moi trong 'ens' buoc
            # (thay vi nhay dot ngot) -> robot bot giat. Cung 1 buoc k lay action tu ca 2 chunk.
            out = None
            for (k0, k_arr, ch) in self.chunks:
                idx = min(k - k0, len(ch) - 1)
                if idx < 0:
                    continue
                act = ch[idx]
                if out is None:
                    out = act
                else:
                    al = min(1.0, (k - k_arr + 1) / self.ens)
                    out = (1 - al) * out + al * act
            return out, i


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument('--model', required=True, help='file .onnx (canh no phai co file .json cung ten)')
    ap.add_argument('--head-pitch', type=float, default=80, help='goc cui dau (GIONG luc ghi data)')
    ap.add_argument('--fps', type=float, default=0, help='0 = dung fps cua dataset')
    ap.add_argument('--move-ms', type=int, default=0, help='thoi gian servo di toi moi action (0 = 1000/fps)')
    ap.add_argument('--duration', type=float, default=0, help='tu dung sau N giay (0 = chay mai)')
    ap.add_argument('--margin', type=float, default=30, help='gioi han action trong [min-margin, max+margin]')
    ap.add_argument('--blend', type=float, default=8,
                    help='so buoc chuyen dan tu chunk cu sang chunk moi (0 = tat, nhay thang)')
    ap.add_argument('--threads', type=int, default=4, help='so CPU cho model')
    ap.add_argument('--view-port', type=int, default=8080, help='0 = tat trang xem')
    ap.add_argument('--dry-run', action='store_true', help='chi chay model, KHONG gui lenh servo')
    args = ap.parse_args()

    # SSH dut / kill -> van chay khoi 'finally' de robot ve tu the dung (mac dinh SIGHUP giet ngay)
    def _stop(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGHUP, _stop)
    signal.signal(signal.SIGTERM, _stop)

    busy = [s for s in ('tonypi', 'joystick') if R.service_active(s)]
    if busy:
        print('Hay tat service truoc: sudo systemctl stop', ' '.join(busy))
        sys.exit(1)

    meta = json.load(open(os.path.splitext(args.model)[0] + '.json'))
    so = ort.SessionOptions()
    so.intra_op_num_threads = args.threads
    sess = ort.InferenceSession(args.model, so, providers=['CPUExecutionProvider'])
    fps = args.fps or meta['fps']
    period = 1.0 / fps
    move_ms = args.move_ms or int(1000 / fps)
    servo_ids = [int(n.replace('servo', '')) for n in meta['action_names']]
    lo = np.array(meta['action_min']) - args.margin
    hi = np.array(meta['action_max']) + args.margin
    print('[policy] %s | camera %s | chunk %d | fps %.0f' % (args.model, meta['cams'], meta['chunk_size'], fps))

    board.enable_reception(True)
    cfgs = []
    for name in meta['cams']:
        c = [c for c in R.CAMERAS if c['key'].split('.')[-1] == name]
        if not c or not os.path.exists(c[0]['dev']):
            print('Khong thay camera %s ma model can' % name)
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

    class Status:
        current = 'policy'
    if args.view_port:
        live = R.LiveData(sensors, Status())
        R.start_viewer(cams, args.view_port, live)

    runner = PolicyRunner(sess, meta, cams, sensors, ens=args.blend)
    runner.th.start()
    print('[policy] Dang khoi dong model...')
    while runner.chunk is None:
        time.sleep(0.05)
    print('[policy] Model chay %.0f ms/lan (chunk %d buoc = %.1fs). Bat dau sau 3s (Ctrl+C de dung)...'
          % (runner.infer_ms, meta['chunk_size'], meta['chunk_size'] / fps))
    if runner.infer_ms > 1000.0 * meta['chunk_size'] / fps:
        print('[policy] CANH BAO: model cham hon 1 chunk -> robot se giu action cuoi. Tang --threads / giam do phan giai.')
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
            if idx >= meta['chunk_size']:
                stale += 1
            a = np.clip(a, lo, hi)
            if not args.dry_run:
                mt = 500 if k == 0 else move_ms
                for sid, p in zip(servo_ids, a):
                    ctl.set_bus_servo_pulse(sid, int(round(p)), mt)
                if k == 0:
                    time.sleep(0.5)
            if k % int(fps * 2) == 0:
                print('[policy] t=%5.1fs | model %4.0f ms | action #%d trong chunk | tre %d | het chunk %d'
                      % (time.time() - t_start, runner.infer_ms, idx, late, stale), flush=True)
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
        runner.th.join(timeout=10)
        R.VIEW.update(rec=False)
        if not args.dry_run:
            AGC.runActionGroup('stand')
        sensors.running = False
        for c in cams:
            c.close()
        print('Thoat.')


if __name__ == '__main__':
    main()
