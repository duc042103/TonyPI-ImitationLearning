#!/usr/bin/python3
# coding=utf8
"""PolicyRunner: dong goi policy (model ONNX) de Joystick_policy.py bat/tat bang nut MODE.
Khoi tao LAZY o lan bam MODE dau tien (mo camera, nap model, cui dau) roi giu nguyen cho cac lan sau."""
import os
import sys
import json
import time
import argparse

import onnxruntime as ort

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import record_newformat as R  # noqa: E402
import deploy_v67_live as D   # noqa: E402
import deploy_joystick as J   # noqa: E402

AGC = R.AGC


class PolicyRunner:
    def __init__(self, model, view_port=8081, **over):
        self.args = argparse.Namespace(
            allow=J.DEFAULT_ALLOW, min_prob=0.3, none_scale=1.0, climb_prob=0.5, climb_confirm=2,
            confirm=1, period=0.0, cooldown=0.0, max_repeat=12, fall_deg=35.0, head_pitch=50.0)
        for k, v in over.items():
            setattr(self.args, k, v)
        meta = json.load(open(os.path.splitext(model)[0] + '.json'))
        so = ort.SessionOptions()
        so.intra_op_num_threads = os.cpu_count() or 4
        self.sess = ort.InferenceSession(model, sess_options=so, providers=['CPUExecutionProvider'])
        self.HW = {k: tuple(v) for k, v in meta['img_hw'].items()}
        self.classes = meta['classes']
        R.board.enable_reception(True)
        cfgs = []
        for key in ('observation.images.head', 'observation.images.leg'):
            c = [c for c in R.CAMERAS if c['key'] == key]
            if not c or not os.path.exists(c[0]['dev']):
                raise RuntimeError('Khong thay camera %s' % key)
            cfgs.append(c[0])
        self.cams = {c['key'].split('.')[-1]: R.UVCCamera(c) for c in cfgs}
        for cam in self.cams.values():
            if not cam.wait():
                raise RuntimeError('Khong mo duoc camera %s' % cam.key)
        self.sensors = R.SensorReader(list(range(1, 17)))
        self.set_head()
        R.lock_cameras(list(self.cams.values()))
        if view_port:
            class Status:
                current = 'POLICY'
            try:
                R.start_viewer(list(self.cams.values()), view_port, R.LiveData(self.sensors, Status()))
                print('[VIEW] http://192.168.149.1:%d' % view_port, flush=True)
            except OSError as e:
                print('(khong mo duoc trang xem camera: %s)' % e, flush=True)
        self.logf = open('/home/pi/cmd/joypolicy_%s.csv' % time.strftime('%Y%m%d_%H%M%S'), 'w')
        self.logf.write('t,mode,pred,conf,executed,tilt,' + ','.join('p_' + c for c in self.classes) + '\n')
        self.t0 = time.time()
        self.policy = None
        self.ready = True

    def set_head(self):
        pulse = max(500, min(2500, int(1500 - self.args.head_pitch * 11.1)))
        R.ctl.board.pwm_servo_set_position(0.5, [[1, pulse], [2, 1504]])
        print('Dau cui %.0f do (pulse %d)' % (self.args.head_pitch, pulse), flush=True)
        time.sleep(0.8)

    @property
    def active(self):
        return self.policy is not None and self.policy.on

    @property
    def reason(self):
        return self.policy.reason if self.policy is not None else ''

    def start(self):
        AGC.runActionGroup('stand')
        time.sleep(1.0)
        self.set_head()
        time.sleep(0.7)
        base = D.gravity_dir(self.sensors)
        if base is None:
            print('!!! Khong doc duoc IMU -> KHONG co phat hien nga.', flush=True)
        self.policy = J.Policy(self.sess, self.classes, self.HW, self.cams, self.sensors, self.args,
                               base, self.logf, self.t0)
        self.policy.start()

    def stop(self):
        if self.policy is not None:
            self.policy.stop()
        AGC.runActionGroup('stand')

