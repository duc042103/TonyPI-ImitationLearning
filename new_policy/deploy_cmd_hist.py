#!/usr/bin/python3
# coding=utf8
"""
Deploy bo chon action group (train_cmd_hist.py) len TonyPi, CO NGUOI XAC NHAN TUNG LENH.

    Dau vao model: anh head + anh leg + K action group da chay gan nhat
    Dau ra      : action group chay tiep theo
    (khong doc servo state)

    # 1. chi xem (robot KHONG cu dong). Lenh duoc de nghi se duoc "gia lap" la da chay
    #    de lich su van cap nhat -> xem duoc chuoi quyet dinh cua model.
    python3 deploy_cmd_hist.py --model /home/pi/cmd/cmd_hist_tonypi.onnx
    # 2. cho phep robot chay (moi lenh deu hoi xac nhan)
    python3 deploy_cmd_hist.py --model /home/pi/cmd/cmd_hist_tonypi.onnx --execute
    # bat dau voi lich su co san (vd robot vua leo 1 bac):
    python3 deploy_cmd_hist.py --model ... --init-history climb_stairs

Can 2 file cung ten: cmd_hist_tonypi.onnx + cmd_hist_tonypi.json; dat file nay canh record_newformat.py.

Quy tac an toan (giong deploy_cmd.py):
  - Khong co --execute thi KHONG gui lenh nao den robot.
  - Chi chay lenh trong --allowed, khi model chon cung 1 lenh --confirm lan lien tiep voi xac suat >= --min-prob.
  - Moi lenh can nhan Enter. 's' = bo qua, 'r' = xoa lich su, 'q' = dung.
  - Gioi han --max-actions lenh. Ctrl+C: dung action group, ve tu the dung.
  - go_forward / back_fast chay 1 vong moi lan (lich su ghi 1 lan) - giong cach tach vong luc train.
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

DEFAULT_ALLOWED = 'go_forward,left_move,right_move,climb_stairs,turn_left_small_step,turn_right_small_step'


class HistoryPolicy:
    """Boc model ONNX + lich su action group. Khong phu thuoc robot -> test duoc tren PC."""

    def __init__(self, model_path, threads=4):
        self.meta = json.load(open(os.path.splitext(model_path)[0] + '.json'))
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(model_path, so, providers=['CPUExecutionProvider'])
        self.commands = self.meta['commands']
        self.classes = self.meta['classes']
        self.K = self.meta['hist_len']
        self.start = self.meta['start_token']
        self.hw = {k: tuple(v) for k, v in self.meta['img_hw'].items()}
        self.history = []                                  # ten cac action group da chay

    def push(self, name):
        if name == 'none' and self.meta.get('skip_none_in_hist', True):
            return
        self.history.append(name)

    def hist_tokens(self):
        h = [self.commands.index(n) for n in self.history[-self.K:]]
        return np.asarray([[self.start] * (self.K - len(h)) + h], dtype=np.int64)

    def prep(self, frame_bgr, cam):
        h, w = self.hw[cam]
        im = cv2.resize(frame_bgr, (w, h), interpolation=cv2.INTER_AREA)
        return np.ascontiguousarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None], dtype=np.float32)

    def predict(self, head_bgr, leg_bgr):
        """-> (ten lenh, xac suat, mang xac suat tat ca lop)"""
        logits = self.sess.run(None, {'head': self.prep(head_bgr, 'head'), 'leg': self.prep(leg_bgr, 'leg'),
                                      'hist': self.hist_tokens()})[0][0]
        p = np.exp(logits - logits.max())
        p /= p.sum()
        k = int(p.argmax())
        return self.classes[k], float(p[k]), p


def service_busy():
    return [s for s in ('tonypi', 'joystick')
            if subprocess.run(['systemctl', 'is-active', s], capture_output=True, text=True).stdout.strip() == 'active']


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument('--model', required=True)
    ap.add_argument('--execute', action='store_true', help='cho phep robot chay lenh (mac dinh: chi xem)')
    ap.add_argument('--allowed', default=DEFAULT_ALLOWED, help='cac lenh duoc phep chay, cach nhau dau phay')
    ap.add_argument('--init-history', default='', help='lich su ban dau, vd "go_forward,climb_stairs"')
    ap.add_argument('--min-prob', type=float, default=0.6)
    ap.add_argument('--confirm', type=int, default=3, help='so lan du doan giong nhau lien tiep')
    ap.add_argument('--period', type=float, default=0.5, help='giay giua 2 lan du doan')
    ap.add_argument('--cooldown', type=float, default=1.0, help='nghi sau moi lenh truoc khi du doan tiep')
    ap.add_argument('--max-actions', type=int, default=5)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--view-port', type=int, default=8080, help='0 = tat trang xem camera')
    args = ap.parse_args()

    import record_newformat as R     # camera giong luc ghi (import o day de HistoryPolicy test duoc khong can robot)
    AGC = R.AGC

    pol = HistoryPolicy(args.model, args.threads)
    allowed = {s.strip() for s in args.allowed.split(',') if s.strip()}
    unknown = allowed - set(pol.classes)
    if unknown:
        print('Canh bao: model khong co lop', sorted(unknown))
    for n in [s.strip() for s in args.init_history.split(',') if s.strip()]:
        if n not in pol.commands:
            sys.exit('Lenh khong hop le trong --init-history: %s' % n)
        pol.push(n)

    if args.execute:
        busy = service_busy()
        if busy:
            sys.exit('Hay tat service truoc: sudo systemctl stop ' + ' '.join(busy))

    cams = {}
    for key in ('observation.images.head', 'observation.images.leg'):
        c = [c for c in R.CAMERAS if c['key'] == key]
        if not c or not os.path.exists(c[0]['dev']):
            sys.exit('Khong thay camera %s' % key)
        cams[key.split('.')[-1]] = R.UVCCamera(c[0])
    for cam in cams.values():
        if not cam.wait():
            sys.exit('Khong mo duoc camera %s' % cam.key)
    R.lock_cameras(list(cams.values()))               # khoa mau/do sang giong luc ghi
    if args.view_port:
        R.start_viewer(list(cams.values()), args.view_port)
        print('[VIEW] http://<IP robot>:%d' % args.view_port)

    print('Che do: %s' % ('THUC THI (--execute)' if args.execute else 'CHI XEM (gia lap, khong cu dong)'))
    print('Lenh duoc phep: %s | lich su K=%d: %s' % (sorted(allowed), pol.K, pol.history or '[trong]'))
    if args.execute:
        input('Robot se ve tu the STAND. Dat robot dung vi tri, co nguoi do, roi Enter... ')
        AGC.runActionGroup('stand')
        time.sleep(0.5)

    recent, done = [], 0
    try:
        while done < args.max_actions:
            hf, lf = cams['head'].frame, cams['leg'].frame
            if hf is None or lf is None:
                time.sleep(0.1)
                continue
            t = time.time()
            name, prob, _ = pol.predict(hf, lf)
            R.VIEW['cmd'] = '%s %.0f%%' % (name, 100 * prob)
            print('-> %-22s %3.0f%%  (%.0f ms)  hist=%s' % (name, 100 * prob, 1000 * (time.time() - t),
                                                          pol.history[-pol.K:]), flush=True)
            recent = (recent + [name if prob >= args.min_prob else None])[-args.confirm:]
            ready = (len(recent) == args.confirm and recent[0] is not None and len(set(recent)) == 1)
            if not ready:
                time.sleep(args.period)
                continue
            cmd, recent = recent[0], []
            if cmd == 'none':
                time.sleep(args.period)        # model muon dung yen
                continue
            if cmd not in allowed:
                print('  (bo qua %s: khong nam trong --allowed)' % cmd)
                time.sleep(args.period)
                continue
            print('Model de nghi: %s (%d lan lien tiep)' % (cmd, args.confirm))
            if not args.execute:
                pol.push(cmd)
                done += 1
                print('  [gia lap] coi nhu da chay %s (%d/%d)' % (cmd, done, args.max_actions), flush=True)
                time.sleep(args.cooldown)
                continue
            ans = input('  Enter = chay, s = bo qua, r = xoa lich su, q = dung: ').strip().lower()
            if ans == 'q':
                break
            if ans == 'r':
                pol.history = []
                print('  da xoa lich su')
            elif ans == '':
                AGC.runActionGroup(cmd, times=1, with_stand=True)
                pol.push(cmd)
                done += 1
                print('  da chay %s (%d/%d)' % (cmd, done, args.max_actions), flush=True)
                time.sleep(args.cooldown)
        else:
            print('Da dat gioi han %d lenh -> dung.' % args.max_actions)
    except KeyboardInterrupt:
        print('\nDung (Ctrl+C)')
    finally:
        if args.execute:
            AGC.stopActionGroup()
            time.sleep(0.5)
            AGC.runActionGroup('stand')
        for cam in cams.values():
            cam.close()
        print('Lich su cuoi:', pol.history)


if __name__ == '__main__':
    main()
