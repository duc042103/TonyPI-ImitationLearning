#!/usr/bin/python3
# coding=utf8
"""
Ghi dataset cho TonyPi bang tay cam, luu theo format LeRobotDataset v3.0
(dung truc tiep voi LeRobotDataset / train ACT tren PC).

Dua tren record_dataset.py, chi khac cach luu:

  dataset_root/
  |-- meta/
  |   |-- info.json                       schema, fps, robot_type, features
  |   |-- stats.json                      min/max/mean/std/count de normalize
  |   |-- tasks.parquet                   mo ta task (index) -> task_index
  |   `-- episodes/chunk-000/file-000.parquet   bien episode, do dai, metadata
  |-- data/chunk-XXX/file-XXX.parquet     state, action, timestamp, ...
  `-- videos/<camera key>/chunk-XXX/file-XXX.mp4   (1 thu muc / camera)

Moi episode duoc ghi thanh 1 file parquet + 1 file mp4 rieng
(file_index = episode_index % 1000, chunk_index = episode_index // 1000).
Format v3.0 cho phep dieu nay: meta/episodes ghi ro episode nam o file nao
va doan thoi gian nao (from_timestamp / to_timestamp) trong video.

Features moi frame:
  observation.images.head : video camera dau robot 640x480
  observation.images.leg  : video camera chan 640x480
  observation.state       : vi tri do duoc cua cac bus servo (mac dinh ID 1-16)
  observation.imu         : ax, ay, az, gx, gy, gz
  action                  : vi tri DICH (lenh gui xuong) cua cac servo do
  command                 : action group dang chay (chi so trong COMMANDS)
  timestamp, frame_index, episode_index, index, task_index

Tay cam:
  START          : bat dau ghi (1 bip) / dung va luu (2 bip)
  SELECT         : dang ghi -> huy episode hien tai; khong ghi -> xoa episode cuoi (1 bip dai)
  Y / A          : ngang dau camera len / cui xuong (moi lan 5 do)
  X              : buoc len bac (climb_stairs)
  B              : buoc xuong bac (down_floor)
  L1             : ve tu the dung (stand)
  D-pad/can trai : len = tien (giu de di), xuong = lui (giu de di),
                   trai/phai = buoc ngang
  L2 / R2        : xoay trai / xoay phai (buoc nho)

Cach dung:
    sudo systemctl stop tonypi joystick
    python3 /home/pi/TonyPi/data_collection/record_newformat.py \
        --root /home/pi/tonypi_lerobot/climb_stairs --task "climb the stairs"
    ... Ctrl+C de thoat
    sudo systemctl start tonypi joystick

Can: pandas, pyarrow (<18 neu numpy 1.x), ffmpeg.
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
import pandas as pd

os.environ['SDL_VIDEODRIVER'] = 'dummy'
import pygame

import hiwonder.ActionGroupControl as AGC

CODEBASE_VERSION = 'v3.0'
ROBOT_TYPE = 'tonypi'
CHUNKS_SIZE = 1000
# Moi camera: mo theo USB id co dinh (khong phu thuoc /dev/videoN)
# cap = do phan giai doc tu camera, out = do phan giai luu vao dataset (W, H)
# rotate: xoay anh 0 / 90 / 180 / 270 do (camera lap nguoc thi dat 180)
# 2 camera CUNG LOAI (Sonix USB 2.0) -> co cung ten USB, nen phan biet theo CONG USB
# (/dev/v4l/by-path). KHONG doi cong cam day camera, neu doi thi sua 'dev' ben duoi.
#   xem cong: ls -l /dev/v4l/by-path/
# fps: 2 camera YUYV 640x480 chung 1 bus USB 2.0 -> 30 fps moi cai la QUA bang thong
# (camera bi tut ~8 fps). Dataset ghi 15 fps nen dat 15 cho ca 2 la du.
CAMERAS = [
    # camera dau (cong USB 0:2)
    {'key': 'observation.images.head',
     'dev': '/dev/v4l/by-path/platform-xhci-hcd.0-usb-0:2:1.0-video-index0',
     'fourcc': 'YUYV', 'cap': (640, 480), 'out': (640, 480), 'rotate': 180, 'fps': 15},
    # camera chan (cong USB 0:1)
    {'key': 'observation.images.leg',
     'dev': '/dev/v4l/by-path/platform-xhci-hcd.0-usb-0:1:1.0-video-index0',
     'fourcc': 'YUYV', 'cap': (640, 480), 'out': (480, 640), 'rotate': 270, 'fps': 15},
]
ROTATE_CODE = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180,
               270: cv2.ROTATE_90_COUNTERCLOCKWISE}

IMU_NAMES = ['ax', 'ay', 'az', 'gx', 'gy', 'gz']
COMMANDS = ['none', 'go_forward', 'back_fast', 'left_move', 'right_move',
            'turn_left', 'turn_right', 'stand', 'climb_stairs',
            # them moi o CUOI de giu nguyen chi so cu cua dataset da ghi
            'turn_left_small_step', 'turn_right_small_step', 'down_floor']
TURN_LEFT, TURN_RIGHT = 'turn_left_small_step', 'turn_right_small_step'  # xoay goc nho
HEAD_STEP = 5            # so do moi lan bam Y/A
HEAD_MIN, HEAD_MAX = 0, 90
CONTINUOUS = ('go_forward', 'back_fast')  # giu nut de di, tha ra thi dung

BUTTONS_DEFAULT = {'TRIANGLE': 0, 'CIRCLE': 1, 'CROSS': 2, 'SQUARE': 3,
                   'L1': 4, 'R1': 5, 'L2': 6, 'R2': 7, 'SELECT': 8, 'START': 9}
BUTTONS_SHANWAN = {'CROSS': 0, 'CIRCLE': 1, 'SQUARE': 3, 'TRIANGLE': 4,
                   'L1': 6, 'R1': 7, 'L2': 8, 'R2': 9, 'SELECT': 10, 'START': 11}

DATA_PATH = 'data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet'
VIDEO_PATH = 'videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4'
EPISODES_META = 'meta/episodes/chunk-000/file-000.parquet'

board = AGC.board
ctl = AGC.ctl


# SDK goc doi phan hoi servo bang queue.get(block=True) KHONG timeout: neu 1 goi tin bi mat
# (vd co process khac cung doc /dev/ttyAMA0) thi thread doc cam bien treo vinh vien
# -> state ket o 500, IMU = 0. Them timeout de bo qua lan doc loi va chay tiep.
import hiwonder.ros_robot_controller_sdk as _rrc  # noqa: E402


def _read_and_unpack_timeout(servo_id, cmd, unpack, _b=board):
    import queue as _q
    import struct as _s
    with _b.servo_read_lock:
        try:
            while True:   # bo goi tin cu con sot trong queue
                _b.bus_servo_queue.get_nowait()
        except _q.Empty:
            pass
        _b.buf_write(_rrc.PacketFunction.PACKET_FUNC_BUS_SERVO, [cmd, servo_id])
        try:
            data = _b.bus_servo_queue.get(timeout=0.05)
        except _q.Empty:
            return None
        servo_id, cmd, success, *info = _s.unpack(unpack, data)
        if success == 0:
            return info


board.bus_servo_read_and_unpack = _read_and_unpack_timeout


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


# ---------- Camera USB (doc lien tuc trong thread rieng) ----------
class UVCCamera:
    def __init__(self, cfg):
        self.cfg = cfg
        self.key = cfg['key']
        self.dev = os.path.realpath(cfg['dev'])   # /dev/videoN cho v4l2-ctl
        self.out_w, self.out_h = cfg['out']
        self.frame = None
        self.lut = None          # bu mau co dinh (B,G,R) sau khi khoa white balance
        self.running = True
        self.cap = None
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()

    def _open(self):
        cap = cv2.VideoCapture(self.dev, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.cfg['fourcc']))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.cfg['cap'][0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cfg['cap'][1])
        cap.set(cv2.CAP_PROP_FPS, self.cfg.get('fps', 30))
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _loop(self):
        while self.running:
            if self.cap is None or not self.cap.isOpened():
                self.cap = self._open()
                if not self.cap.isOpened():
                    time.sleep(0.5)
                    continue
            ok, f = self.cap.read()
            if not ok:
                self.frame = None
                self.cap.release()
                self.cap = None
                time.sleep(0.2)
                continue
            rot = self.cfg.get('rotate', 0)
            if rot:
                f = cv2.rotate(f, ROTATE_CODE[rot])
            if f.shape[1] != self.out_w or f.shape[0] != self.out_h:
                f = cv2.resize(f, (self.out_w, self.out_h), interpolation=cv2.INTER_AREA)
            if self.lut is not None:
                f = cv2.LUT(f, self.lut)
            self.frame = f

    def set_gains(self, gains):
        if gains is None:
            self.lut = None
            return
        x = np.arange(256, dtype=np.float32)
        self.lut = np.stack([np.clip(x * g, 0, 255) for g in gains], 1) \
            .astype(np.uint8).reshape(256, 1, 3)

    def wait(self, timeout=5.0):
        t = time.time()
        while self.frame is None and time.time() - t < timeout:
            time.sleep(0.05)
        return self.frame is not None

    def close(self):
        self.running = False
        self.th.join(timeout=1)
        if self.cap is not None:
            self.cap.release()


# ---------- Xem camera truc tiep tren may tinh (MJPEG qua HTTP) ----------
VIEW = {'rec': False, 'ep': 0, 'head': 0, 'cmd': 'none', 't0': 0.0}


def compose(cams, h=480):
    """Ghep anh tat ca camera canh nhau, cung chieu cao h."""
    tiles = []
    for c in cams:
        f = c.frame
        if f is None:
            f = np.zeros((c.out_h, c.out_w, 3), np.uint8)
        w = int(round(f.shape[1] * h / f.shape[0]))
        f = cv2.resize(f, (w, h))
        cv2.putText(f, c.key.split('.')[-1], (10, h - 45), 0, 0.6, (0, 255, 0), 2)
        tiles.append(f)
    return np.hstack(tiles)


# ---------- Lich su du lieu cho bieu do realtime ----------
class LiveData:
    """Lay mau state/action/imu/command ~15 Hz, giu lai `seconds` giay gan nhat."""

    def __init__(self, sensors, mover, seconds=10, hz=15):
        from collections import deque
        self.sensors, self.mover, self.hz = sensors, mover, hz
        self.buf = deque(maxlen=seconds * hz)
        self.lock = threading.Lock()
        self.t0 = time.time()
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while True:
            state, imu = self.sensors.get()
            with _target_lock:
                act = [float(_targets.get(i, s)) for i, s in zip(self.sensors.ids, state)]
            cur = self.mover.current
            row = [round(time.time() - self.t0, 3), state, act, imu,
                   COMMANDS.index(cur) if cur in COMMANDS else 0]
            with self.lock:
                self.buf.append(row)
            time.sleep(1.0 / self.hz)

    def json(self):
        with self.lock:
            rows = list(self.buf)
        return json.dumps({
            'names': ['servo%d' % i for i in self.sensors.ids],
            'commands': COMMANDS, 'imu_names': IMU_NAMES,
            't': [r[0] for r in rows], 'state': [r[1] for r in rows],
            'action': [r[2] for r in rows], 'imu': [r[3] for r in rows],
            'cmd': [r[4] for r in rows], 'view': VIEW}).encode()


PLOT_JS = r"""
<div id="plots"></div>
<script>
const C = {state:'#4da3ff', action:'#ff9f40', grid:'#333', txt:'#ccc'};
const IMUC = ['#ff6b6b','#51cf66','#4da3ff','#ffd43b','#cc5de8','#22b8cf'];
let made = false;
function mk(id, title, w, h){
  const d = document.createElement('div'); d.className='p';
  d.innerHTML = '<div class="t">'+title+'</div><canvas id="'+id+'" width="'+w+'" height="'+h+'"></canvas>';
  document.getElementById('plots').appendChild(d);
}
function line(cv, t, series, colors, lo, hi){
  const g = cv.getContext('2d'), W = cv.width, H = cv.height;
  g.fillStyle = '#181818'; g.fillRect(0,0,W,H);
  if (t.length < 2) return;
  const t0 = t[0], t1 = t[t.length-1] || 1;
  if (lo === undefined){ lo = 1e9; hi = -1e9;
    for (const s of series) for (const v of s){ if(v<lo)lo=v; if(v>hi)hi=v; } }
  if (hi - lo < 1e-6){ hi += 1; lo -= 1; }
  const pad = (hi-lo)*0.08; lo -= pad; hi += pad;
  const X = v => (v-t0)/(t1-t0+1e-9)*(W-2)+1, Y = v => H-1-(v-lo)/(hi-lo)*(H-2);
  g.fillStyle = C.txt; g.font = '10px sans-serif';
  g.fillText(hi.toFixed(0), 2, 10); g.fillText(lo.toFixed(0), 2, H-3);
  series.forEach((s,k) => { g.strokeStyle = colors[k]; g.lineWidth = 1.3; g.beginPath();
    s.forEach((v,i) => i ? g.lineTo(X(t[i]),Y(v)) : g.moveTo(X(t[i]),Y(v))); g.stroke(); });
}
async function tick(){
  try {
    const d = await (await fetch('/data')).json();
    if (!made){
      d.names.forEach((n,i) => mk('s'+i, n, 230, 90));
      mk('imu_a', 'IMU gia toc (ax ay az)', 470, 110);
      mk('imu_g', 'IMU con quay (gx gy gz)', 470, 110);
      mk('cmd', 'command', 470, 110);
      made = true;
    }
    const col = i => r => r[i];
    d.names.forEach((n,i) => line(document.getElementById('s'+i), d.t,
        [d.state.map(col(i)), d.action.map(col(i))], [C.state, C.action]));
    line(document.getElementById('imu_a'), d.t, [0,1,2].map(j => d.imu.map(col(j))), IMUC.slice(0,3));
    line(document.getElementById('imu_g'), d.t, [3,4,5].map(j => d.imu.map(col(j))), IMUC.slice(3));
    line(document.getElementById('cmd'), d.t, [d.cmd], ['#51cf66'], 0, d.commands.length-1);
    const last = d.cmd.length ? d.commands[d.cmd[d.cmd.length-1]] : '-';
    document.querySelector('#cmd').previousSibling.textContent = 'command: ' + last;
  } catch(e) {}
  setTimeout(tick, 200);
}
tick();
</script>
"""


def start_viewer(cams, port, live=None):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    page = ('<html><head><meta charset="utf-8"><title>TonyPi camera</title><style>'
            'body{margin:0;background:#111;color:#ccc;font-family:sans-serif;text-align:center}'
            '#cam{max-width:100%%;max-height:%s}'
            '#plots{display:flex;flex-wrap:wrap;justify-content:center;gap:6px;padding:6px}'
            '.p{background:#181818;padding:2px}.t{font-size:11px;text-align:left}'
            '.lg{font-size:12px;padding:4px}</style></head><body>'
            '<img id="cam" src="/stream">%s</body></html>') % (
        ('55vh', '<div class="lg"><span style="color:#4da3ff">&#9632; state (do)</span> &nbsp; '
                 '<span style="color:#ff9f40">&#9632; action (lenh)</span> &nbsp; '
                 '10 giay gan nhat</div>' + PLOT_JS) if live else ('100vh', ''))
    page = page.encode()

    def overlay(img):
        img = img.copy()
        if VIEW['rec']:
            cv2.circle(img, (20, 22), 9, (0, 0, 255), -1)
            txt = 'REC ep %d  %.1fs' % (VIEW['ep'], time.time() - VIEW['t0'])
            cv2.putText(img, txt, (36, 30), 0, 0.7, (0, 0, 255), 2)
        else:
            cv2.putText(img, 'STANDBY (START de ghi)', (10, 30), 0, 0.7, (0, 255, 255), 2)
        cv2.putText(img, 'dau %d do | %s' % (VIEW['head'], VIEW['cmd']),
                    (10, img.shape[0] - 15), 0, 0.6, (255, 255, 255), 2)
        return img

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path == '/data' and live is not None:
                body = live.json()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path != '/stream':
                self.send_response(200)
                self.send_header('Content-Type', 'text/html')
                self.end_headers()
                self.wfile.write(page)
                return
            self.send_response(200)
            self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
            self.end_headers()
            try:
                while True:
                    f = compose(cams)
                    if f is not None:
                        ok, jpg = cv2.imencode('.jpg', overlay(f), [cv2.IMWRITE_JPEG_QUALITY, 70])
                        self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\n\r\n'
                                         + jpg.tobytes() + b'\r\n')
                    time.sleep(1 / 15)
            except (BrokenPipeError, ConnectionResetError):
                pass

    srv = ThreadingHTTPServer(('0.0.0.0', port), H)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    ips = subprocess.run(['hostname', '-I'], capture_output=True, text=True).stdout.split()
    # chi in dia chi wifi do robot phat (192.168.149.x); khong co thi in tat ca
    ips = [ip for ip in ips if ip.startswith('192.168.149.')] or ips
    for ip in ips:
        print('[VIEW] Xem camera: http://%s:%d' % (ip, port))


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


# ---------- Doc servo + IMU lien tuc (khong chan vong ghi) ----------
class SensorReader:
    def __init__(self, servo_ids):
        self.ids = servo_ids
        self.lock = threading.Lock()
        self.state = [500.0] * len(servo_ids)
        self.imu = [0.0] * 6
        self.hz = 0.0
        self.running = True
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()

    def _loop(self):
        n, t0 = 0, time.time()
        while self.running:
            st = list(self.state)
            for i, sid in enumerate(self.ids):
                v = ctl.get_bus_servo_pulse(sid)
                if v is not None:
                    st[i] = float(v)
            d = board.get_imu()
            with self.lock:
                self.state = st
                if d is not None:
                    self.imu = [float(x) for x in d]
            n += 1
            if time.time() - t0 >= 2.0:
                self.hz = n / (time.time() - t0)
                n, t0 = 0, time.time()

    def get(self):
        with self.lock:
            return list(self.state), list(self.imu)


# ---------- Thong ke ----------
def feature_stats(arr):
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    return {'min': arr.min(0), 'max': arr.max(0), 'mean': arr.mean(0),
            'std': arr.std(0), 'count': np.array([len(arr)])}


def image_stats(img_dir, n_frames, max_samples=100):
    """Thong ke anh RGB [0,1] theo kenh, shape (3,1,1) giong LeRobot."""
    idxs = np.unique(np.linspace(0, n_frames - 1, min(n_frames, max_samples)).astype(int))
    imgs = []
    for i in idxs:
        im = cv2.imread(os.path.join(img_dir, '%06d.jpg' % i))
        if im is None:
            continue
        im = cv2.resize(im, (im.shape[1] // 4, im.shape[0] // 4), interpolation=cv2.INTER_AREA)
        imgs.append(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
    x = np.stack(imgs).astype(np.float64) / 255.0  # N,H,W,3
    x = x.reshape(-1, 3)
    r = lambda v: v.reshape(3, 1, 1)
    return {'min': r(x.min(0)), 'max': r(x.max(0)), 'mean': r(x.mean(0)),
            'std': r(x.std(0)), 'count': np.array([len(imgs)])}


def aggregate_stats(stats_list):
    """Gop thong ke nhieu episode (mean co trong so, phuong sai gop)."""
    out = {}
    for key in stats_list[0]:
        ss = [s[key] for s in stats_list]
        cnt = np.array([s['count'][0] for s in ss], dtype=np.float64)
        w = cnt / cnt.sum()
        shape = (-1,) + (1,) * ss[0]['mean'].ndim
        means = np.stack([s['mean'] for s in ss])
        stds = np.stack([s['std'] for s in ss])
        mean = (means * w.reshape(shape)).sum(0)
        var = ((stds ** 2 + (means - mean) ** 2) * w.reshape(shape)).sum(0)
        out[key] = {'min': np.min(np.stack([s['min'] for s in ss]), 0),
                    'max': np.max(np.stack([s['max'] for s in ss]), 0),
                    'mean': mean, 'std': np.sqrt(var),
                    'count': np.array([int(cnt.sum())])}
    return out


def to_np(x):
    """Doi gia tri doc tu parquet (list long nhau / object array) ve np.ndarray."""
    if isinstance(x, np.ndarray) and x.dtype == object:
        return np.array([to_np(e) for e in x])
    return np.asarray(x)


def jsonable(d):
    if isinstance(d, dict):
        return {k: jsonable(v) for k, v in d.items()}
    if isinstance(d, np.ndarray):
        return d.tolist()
    if isinstance(d, (np.integer,)):
        return int(d)
    if isinstance(d, (np.floating,)):
        return float(d)
    return d


# ---------- Ghi dataset LeRobot v3.0 ----------
class LeRobotWriter:
    def __init__(self, root, fps, servo_ids, vcodec, cams):
        self.root, self.fps, self.vcodec = root, int(fps), vcodec
        # cams: list (key, h, w)
        self.cams = [(c['key'], c['out'][1], c['out'][0]) for c in cams]
        self.servo_names = ['servo%d' % i for i in servo_ids]
        os.makedirs(os.path.join(root, 'meta'), exist_ok=True)
        info_p = os.path.join(root, 'meta', 'info.json')
        if os.path.exists(info_p):
            with open(info_p) as f:
                old = json.load(f)
            old_cams = sorted(k for k, v in old['features'].items() if v['dtype'] == 'video')
            if old.get('total_episodes', 0) == 0:
                old_cams = sorted(k for k, _, _ in self.cams)   # dataset rong -> cho doi cau hinh
                old['fps'] = self.fps
                old['features']['observation.state']['names'] = self.servo_names
            if old.get('codebase_version') != CODEBASE_VERSION or old.get('fps') != self.fps \
                    or old['features']['observation.state']['names'] != self.servo_names \
                    or old_cams != sorted(k for k, _, _ in self.cams):
                raise RuntimeError('Dataset da co o %s nhung khac fps/servo/camera/version. '
                                   'Hay dung --root khac.' % root)
            self.vcodec_name = old['features'][old_cams[0]]['info']['video.codec']
        else:
            self.vcodec_name = 'av1' if 'av1' in vcodec else 'h264'
        self.episodes = self._load_episodes()
        self.tasks = self._load_tasks()

    # ----- doc meta hien co -----
    def _load_episodes(self):
        p = os.path.join(self.root, EPISODES_META)
        return pd.read_parquet(p) if os.path.exists(p) else None

    def _load_tasks(self):
        p = os.path.join(self.root, 'meta', 'tasks.parquet')
        if os.path.exists(p):
            df = pd.read_parquet(p)
            return list(df.sort_values('task_index').index)
        return []

    @property
    def num_episodes(self):
        return 0 if self.episodes is None else len(self.episodes)

    @property
    def num_frames(self):
        return 0 if self.episodes is None else int(self.episodes['length'].sum())

    # ----- features -----
    def features(self):
        n = len(self.servo_names)
        feats = {}
        for key, h, w in self.cams:
            feats[key] = {
                'dtype': 'video', 'shape': [h, w, 3],
                'names': ['height', 'width', 'channels'],
                'info': {'video.height': h, 'video.width': w,
                         'video.codec': self.vcodec_name, 'video.pix_fmt': 'yuv420p',
                         'video.is_depth_map': False, 'video.fps': self.fps,
                         'video.channels': 3, 'has_audio': False},
            }
        return {
            **feats,
            'observation.state': {'dtype': 'float32', 'shape': [n], 'names': self.servo_names},
            'observation.imu': {'dtype': 'float32', 'shape': [6], 'names': IMU_NAMES},
            'action': {'dtype': 'float32', 'shape': [n], 'names': self.servo_names},
            'command': {'dtype': 'int64', 'shape': [1], 'names': None},
            'timestamp': {'dtype': 'float32', 'shape': [1], 'names': None},
            'frame_index': {'dtype': 'int64', 'shape': [1], 'names': None},
            'episode_index': {'dtype': 'int64', 'shape': [1], 'names': None},
            'index': {'dtype': 'int64', 'shape': [1], 'names': None},
            'task_index': {'dtype': 'int64', 'shape': [1], 'names': None},
        }

    # ----- ma hoa video -----
    def encode_video(self, img_dir, out_path):
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        cmd = ['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(self.fps),
               '-i', os.path.join(img_dir, '%06d.jpg'), '-c:v', self.vcodec,
               '-pix_fmt', 'yuv420p', '-g', '2']
        if self.vcodec == 'libsvtav1':
            cmd += ['-crf', '30', '-preset', '10']
        else:
            cmd += ['-crf', '23', '-preset', 'veryfast']
        env = dict(os.environ, SVT_LOG='1')  # chi in loi cua SVT-AV1
        subprocess.run(cmd + [out_path], check=True, env=env)

    # ----- luu 1 episode -----
    def save_episode(self, img_dirs, r, task, extra):
        ep = self.num_episodes
        start = self.num_frames
        n = len(r['states'])
        chunk, fidx = ep // CHUNKS_SIZE, ep % CHUNKS_SIZE

        if task not in self.tasks:
            self.tasks.append(task)
        task_idx = self.tasks.index(task)

        # 1) video (moi camera 1 file)
        print('[REC] Dang ma hoa %d video (%s)...' % (len(self.cams), self.vcodec))
        t = time.time()
        for key, _, _ in self.cams:
            vrel = VIDEO_PATH.format(video_key=key, chunk_index=chunk, file_index=fidx)
            self.encode_video(img_dirs[key], os.path.join(self.root, vrel))
        print('[REC] Video xong sau %.1fs' % (time.time() - t))

        # 2) data parquet
        cols = {
            'observation.state': np.asarray(r['states'], np.float32),
            'observation.imu': np.asarray(r['imus'], np.float32),
            'action': np.asarray(r['actions'], np.float32),
            'command': np.asarray(r['cmds'], np.int64),
            'timestamp': (np.arange(n) / self.fps).astype(np.float32),
            'frame_index': np.arange(n, dtype=np.int64),
            'episode_index': np.full(n, ep, np.int64),
            'index': np.arange(start, start + n, dtype=np.int64),
            'task_index': np.full(n, task_idx, np.int64),
        }
        df = pd.DataFrame({k: (list(v) if v.ndim > 1 else v) for k, v in cols.items()})
        drel = DATA_PATH.format(chunk_index=chunk, file_index=fidx)
        os.makedirs(os.path.dirname(os.path.join(self.root, drel)), exist_ok=True)
        df.to_parquet(os.path.join(self.root, drel), index=False)

        # 3) thong ke episode
        stats = {k: feature_stats(v) for k, v in cols.items()}
        for key, _, _ in self.cams:
            stats[key] = image_stats(img_dirs[key], n)

        # 4) meta/episodes
        row = {
            'episode_index': ep, 'tasks': [task], 'length': n,
            'data/chunk_index': chunk, 'data/file_index': fidx,
            'dataset_from_index': start, 'dataset_to_index': start + n,
            'meta/episodes/chunk_index': 0, 'meta/episodes/file_index': 0,
        }
        for key, _, _ in self.cams:
            row['videos/%s/chunk_index' % key] = chunk
            row['videos/%s/file_index' % key] = fidx
            row['videos/%s/from_timestamp' % key] = 0.0
            row['videos/%s/to_timestamp' % key] = n / self.fps
        for feat, s in stats.items():
            for name, v in s.items():
                row['stats/%s/%s' % (feat, name)] = v.tolist()
        row.update(extra)
        new = pd.DataFrame([row])
        self.episodes = new if self.episodes is None else \
            pd.concat([self.episodes, new], ignore_index=True)
        self._write_meta()
        return ep, n

    def delete_last(self):
        if not self.num_episodes:
            return None
        last = self.episodes.iloc[-1]
        ep = int(last['episode_index'])
        chunk, fidx = int(last['data/chunk_index']), int(last['data/file_index'])
        rels = [DATA_PATH.format(chunk_index=chunk, file_index=fidx)] + \
            [VIDEO_PATH.format(video_key=k, chunk_index=chunk, file_index=fidx)
             for k, _, _ in self.cams]
        for rel in rels:
            p = os.path.join(self.root, rel)
            if os.path.exists(p):
                os.remove(p)
        self.episodes = self.episodes.iloc[:-1].reset_index(drop=True)
        if not len(self.episodes):
            self.episodes = None
            os.remove(os.path.join(self.root, EPISODES_META))
        self._write_meta()
        return ep

    # ----- ghi lai toan bo meta -----
    def _write_meta(self):
        meta = os.path.join(self.root, 'meta')
        # tasks.parquet: index = chuoi task, cot task_index
        tdf = pd.DataFrame({'task_index': np.arange(len(self.tasks), dtype=np.int64)},
                           index=pd.Index(self.tasks, name='task'))
        tdf.to_parquet(os.path.join(meta, 'tasks.parquet'))

        stats = {}
        if self.episodes is not None:
            p = os.path.join(self.root, EPISODES_META)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            self.episodes.to_parquet(p, index=False)
            ep_stats = []
            for _, row in self.episodes.iterrows():
                s = {}
                for col in self.episodes.columns:
                    if col.startswith('stats/'):
                        _, feat, name = col.split('/', 2)
                        s.setdefault(feat, {})[name] = to_np(row[col])
                ep_stats.append(s)
            stats = aggregate_stats(ep_stats)
        self._dump(os.path.join(meta, 'stats.json'), jsonable(stats))

        info = {
            'codebase_version': CODEBASE_VERSION,
            'robot_type': ROBOT_TYPE,
            'total_episodes': self.num_episodes,
            'total_frames': self.num_frames,
            'total_tasks': len(self.tasks),
            'chunks_size': CHUNKS_SIZE,
            'data_files_size_in_mb': 100,
            'video_files_size_in_mb': 500,
            'fps': self.fps,
            'splits': {'train': '0:%d' % self.num_episodes},
            'data_path': DATA_PATH,
            'video_path': VIDEO_PATH,
            'features': self.features(),
        }
        self._dump(os.path.join(meta, 'info.json'), info)

    @staticmethod
    def _dump(path, obj):
        tmp = path + '.tmp'
        with open(tmp, 'w') as f:
            json.dump(obj, f, indent=4)
        os.replace(tmp, path)


# ---------- Ghi du lieu ----------
class Recorder:
    def __init__(self, cams, mover, sensors, writer, fps, task):
        self.cams, self.mover, self.sensors, self.writer = cams, mover, sensors, writer
        self.fps, self.task = fps, task
        self.recording = False
        self.th = None
        self.tmp_dir = os.path.join(writer.root, '.tmp_episode')
        self.img_dirs = {c.key: os.path.join(self.tmp_dir, c.key) for c in cams}

    def start(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)
        for d in self.img_dirs.values():
            os.makedirs(d)
        state, _ = self.sensors.get()
        with _target_lock:
            for sid, v in zip(self.sensors.ids, state):
                _targets.setdefault(sid, v)
        self.recording = True
        VIEW.update(ep=self.writer.num_episodes, t0=time.time())
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()
        ep = self.writer.num_episodes
        print('[REC] >>> DANG GHI episode thu %d (episode_index=%d) - bam START de dung'
              % (ep + 1, ep), flush=True)

    def _loop(self):
        period = 1.0 / self.fps
        ts, states, imus, actions, cmds = [], [], [], [], []
        late = 0
        t0 = time.time()
        next_t = t0
        idx = 0
        ids = self.sensors.ids
        while self.recording:
            frames = [c.frame for c in self.cams]
            if any(f is None for f in frames):
                time.sleep(0.005)
                continue
            ts.append(time.time() - t0)
            state, imu = self.sensors.get()
            with _target_lock:
                act = [float(_targets.get(sid, s)) for sid, s in zip(ids, state)]
            cur = self.mover.current
            cmd = COMMANDS.index(cur) if cur in COMMANDS else 0

            for c, f in zip(self.cams, frames):
                cv2.imwrite(os.path.join(self.img_dirs[c.key], '%06d.jpg' % idx), f,
                            [cv2.IMWRITE_JPEG_QUALITY, 95])
            states.append(state); imus.append(imu); actions.append(act); cmds.append(cmd)
            idx += 1

            next_t += period
            wait = next_t - time.time()
            if wait > 0:
                time.sleep(wait)
            else:
                late += 1
                next_t = time.time()
        self.result = dict(ts=ts, states=states, imus=imus, actions=actions,
                           cmds=cmds, late=late)

    def stop(self, save=True):
        self.recording = False
        self.th.join()
        r = self.result
        n = len(r['ts'])
        if not save or n < 2:
            shutil.rmtree(self.tmp_dir, ignore_errors=True)
            print('[REC] Da huy episode')
            return False
        dur = r['ts'][-1]
        fps_real = (n - 1) / dur if dur > 0 else 0.0
        try:
            ep, n = self.writer.save_episode(
                self.img_dirs, r, self.task,
                extra={'fps_real': float(fps_real), 'late_frames': int(r['late'])})
        except Exception as e:
            print('[REC] LOI khi luu episode:', e)
            return False
        finally:
            shutil.rmtree(self.tmp_dir, ignore_errors=True)
        print('[REC] Da luu episode thu %d (episode_index=%d): %d frame, %.1fs, fps thuc %.1f, '
              'tre %d frame -> tong %d episode trong %s'
              % (ep + 1, ep, n, dur, fps_real, r['late'], self.writer.num_episodes,
                 self.writer.root), flush=True)
        if fps_real < 0.9 * self.fps:
            print('[REC] CANH BAO: fps thuc thap hon %d -> video/timestamp bi lech. '
                  'Thu giam --fps.' % self.fps)
        return True


def lock_cameras(cams):
    """Khoa exposure + white balance cho tung camera (giong luc ghi dataset).
    Dung chung cho record / replay / deploy de anh giong nhau."""
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import calib_camera
        white = calib_camera.load_white()   # tu: calib_camera.py --white
        for c in cams:
            w = white.get(c.key)
            print('[camera] %s:' % c.key, end=' ')
            c.set_gains(None)
            if not calib_camera.has_ctrl(c.dev, 'auto_exposure'):
                # camera khong cho chinh tay -> de auto, chi giu fps co dinh
                if calib_camera.has_ctrl(c.dev, 'exposure_dynamic_framerate'):
                    calib_camera.v4l2_set(c.dev, exposure_dynamic_framerate=0)
                print('camera khong ho tro khoa exposure/white balance -> de AUTO '
                      '(mau/do sang co the thay doi theo canh)')
                continue
            if w:
                if 'saturation' in w:
                    calib_camera.v4l2_set(c.dev, saturation=w['saturation'])
                res = calib_camera.lock_auto(lambda c=c: c.frame, dev=c.dev,
                                             wb_temp=w['wb_temp'], gains=w['gains'])
            elif c.key.endswith('.head') and \
                    calib_camera.apply_saved(verbose=False, dev=c.dev) is not None:
                continue
            else:
                print('(chua calib giay trang -> mau co the lech giua 2 camera)', end=' ')
                res = calib_camera.lock_auto(lambda c=c: c.frame, dev=c.dev)
            c.set_gains(res.get('gains'))
    except Exception as e:
        print('[calib] khong nap duoc thong so camera: %s' % e)



def service_active(name):
    r = subprocess.run(['systemctl', 'is-active', name], capture_output=True, text=True)
    # 'deactivating' = dang tat nhung process van con chay -> van tranh tay cam/servo
    return r.stdout.strip() in ('active', 'activating', 'deactivating', 'reloading')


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
    ap.add_argument('--root', default='/home/pi/tonypi_lerobot/v2-20',
                    help='thu muc goc cua dataset LeRobot')
    ap.add_argument('--fps', type=int, default=15)
    ap.add_argument('--task', default='climb the stairs',
                    help='mo ta task bang ngon ngu tu nhien (luu vao tasks.parquet)')
    ap.add_argument('--servos', default='1-16',
                    help='ID bus servo ghi vao state/action, vd "1-16" hoac "1,2,3,4,5,9,10,11,12,13"')
    ap.add_argument('--vcodec', default='libx264', choices=['libsvtav1', 'libx264'],
                    help='libsvtav1 = mac dinh cua LeRobot; libx264 nhanh hon tren Pi')
    ap.add_argument('--cams', default='head,leg',
                    help='camera dung de ghi, vd "head,leg" hoac "head"')
    ap.add_argument('--view-port', type=int, default=8080,
                    help='cong web xem camera truc tiep (0 = tat)')
    ap.add_argument('--live-plot', action=argparse.BooleanOptionalAction, default=True,
                    help='ve bieu do khop/IMU/command realtime tren trang xem camera '
                         '(--no-live-plot de tat)')
    ap.add_argument('--head-pitch', type=float, default=50,
                    help='so do cui dau xuong (0 = nhin ngang). Servo PWM 1, ~11.1 pulse/do')
    args = ap.parse_args()

    if '-' in args.servos:
        a, b = args.servos.split('-')
        servo_ids = list(range(int(a), int(b) + 1))
    else:
        servo_ids = [int(x) for x in args.servos.split(',')]

    busy = [s for s in ('tonypi', 'joystick') if service_active(s)]
    if busy:
        print('Hay tat service truoc: sudo systemctl stop', ' '.join(busy))
        sys.exit(1)

    want = [x.strip() for x in args.cams.split(',') if x.strip()]
    cfgs = [c for c in CAMERAS if c['key'].split('.')[-1] in want]
    if len(cfgs) != len(want):
        print('Camera khong hop le: %s (co: %s)' % (
            args.cams, ', '.join(c['key'].split('.')[-1] for c in CAMERAS)))
        sys.exit(1)
    for c in cfgs:
        if not os.path.exists(c['dev']):
            print('Khong thay camera %s (%s). Kiem tra day cam USB.' % (c['key'], c['dev']))
            sys.exit(1)

    writer = LeRobotWriter(args.root, args.fps, servo_ids, args.vcodec, cfgs)
    board.enable_reception(True)

    cams = [UVCCamera(c) for c in cfgs]
    for c in cams:
        if not c.wait():
            print('Khong mo duoc camera %s (%s)' % (c.key, c.dev))
            sys.exit(1)
        print('[CAM] %s: %s -> luu %dx%d' % (c.key, c.dev, c.out_w, c.out_h))
    js, B = open_joystick()
    mover = Mover()
    sensors = SensorReader(servo_ids)
    rec = Recorder(cams, mover, sensors, writer, args.fps, args.task)

    AGC.runActionGroup('stand')
    head_pulse = max(500, min(2500, int(1500 - args.head_pitch * 11.1)))
    # 1 lenh cho ca 2 servo dau (gui 2 lenh sat nhau thi lenh sau co the bi mat)
    # servo 1 = cui/ngang, servo 2 = xoay trai/phai ve giua (servo_config.yaml: servo2)
    ctl.board.pwm_servo_set_position(0.5, [[1, head_pulse], [2, 1504]])
    print('Dau cui %.0f do (pulse %d)' % (args.head_pitch, head_pulse))
    time.sleep(0.6)  # cho dau cui xong roi moi khoa camera theo canh that
    lock_cameras(cams)

    if args.view_port:
        live = LiveData(sensors, mover) if args.live_plot else None
        start_viewer(cams, args.view_port, live)
    print('San sang. START = ghi/dung, SELECT = xoa, Y/A = dau len/xuong, '
          'X = buoc len bac, B = buoc xuong bac, L1 = dung thang, '
          'L2/R2 = xoay trai/phai. Ctrl+C de thoat.')
    print('Dataset %s: %d episode, %d frame, task="%s"'
          % (args.root, writer.num_episodes, writer.num_frames, args.task))
    time.sleep(2.5)
    print('Toc do doc servo+IMU: %.1f Hz (nen >= fps=%d)' % (sensors.hz, args.fps))
    if sensors.hz < 1:
        print('!!! CANH BAO: khong doc duoc servo/IMU (0 Hz). Kiem tra khong co script nao khac '
              'dang mo /dev/ttyAMA0, roi chay lai. Data ghi luc nay se co state=500, IMU=0.')

    head_pitch = args.head_pitch
    prev = {k: 0 for k in B}
    try:
        while True:
            pygame.event.pump()
            btn = {k: js.get_button(v) for k, v in B.items()}
            pressed = {k for k in B if btn[k] and not prev[k]}
            prev = btn
            VIEW.update(rec=rec.recording, head=head_pitch, cmd=mover.current)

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
                    ep = writer.delete_last()
                    if ep is None:
                        print('[REC] Khong co episode de xoa')
                        beep('error')
                    else:
                        print('[REC] Da xoa episode %d' % ep)
                        beep('delete')

            # --- Goc dau camera: Y (TRIANGLE) = len, A (CROSS) = xuong ---
            if 'TRIANGLE' in pressed or 'CROSS' in pressed:
                d = -HEAD_STEP if 'TRIANGLE' in pressed else HEAD_STEP
                head_pitch = max(HEAD_MIN, min(HEAD_MAX, head_pitch + d))
                head_pulse = int(1500 - head_pitch * 11.1)
                ctl.set_pwm_servo_pulse(1, head_pulse, 200)
                print('Dau cui %d do (pulse %d)%s' % (head_pitch, head_pulse,
                      '  [CANH BAO: dang ghi]' if rec.recording else ''), flush=True)

            # --- Nut dieu khien robot ---
            act = None
            if 'SQUARE' in pressed:          # X
                act = 'climb_stairs'
            elif 'CIRCLE' in pressed:        # B
                act = 'down_floor'
            elif 'L1' in pressed:
                act = 'stand'
            elif btn['L2']:
                act = TURN_LEFT
            elif btn['R2']:
                act = TURN_RIGHT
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
        sensors.running = False
        AGC.stopActionGroup()
        for c in cams:
            c.close()
        print('Thoat.')


if __name__ == '__main__':
    main()
