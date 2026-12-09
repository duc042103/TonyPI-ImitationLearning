#!/usr/bin/python3
# coding=utf8
"""
Calib camera TonyPi de mau KHONG bi doi khi robot buoc / nhin sang canh khac.

Nguyen nhan mau bi doi (vang -> trang): camera dang de AUTO exposure + AUTO
white balance. Khi khung hinh doi (nhin xuong mat toi/sang), camera tu chinh
lai do sang va can bang trang -> mau vang bi chay sang thanh trang.

Script nay:
  1. Tat auto exposure + auto white balance (khoa cung).
  2. Quet nhieu muc exposure x nhiet do mau, do mau that cua tung mau
     (yellow / green / blue) dat giua camera, chon bo thong so cho mau
     dung + dam nhat + khong bi chay sang.
  3. Luu vao /home/pi/TonyPi/camera_calib.json (thong so camera + nguong HSV
     cua tung mau). record_newformat.py tu dong nap file nay khi chay.

Cach dung (phai tat chuong trinh khac dang dung camera truoc):
    python3 calib_camera.py            # calib: lan luot dat tung mau vao giua camera
    python3 calib_camera.py --apply    # chi nap lai thong so da luu
    python3 calib_camera.py --check    # quay 10s, kiem tra mau co on dinh khong
    python3 calib_camera.py --reset    # tra camera ve auto

Trong luc calib, anh xem truoc luu o /home/pi/calib_preview.jpg (mo trong
VSCode, tu cap nhat) de canh mau vao o vuong giua.
"""
import os
import sys
import json
import time
import argparse
import subprocess
import threading

import cv2
import numpy as np

DEV = os.path.realpath('/dev/v4l/by-path/platform-xhci-hcd.0-usb-0:2:1.0-video-index0')
CALIB_FILE = '/home/pi/TonyPi/camera_calib.json'
PREVIEW = '/home/pi/calib_preview.jpg'
OUT_DIR = '/home/pi/calib_camera_out'

# vung hue chap nhan (OpenCV: 0-180)
COLORS = {
    'yellow': (18, 38),
    'green': (40, 90),
    'blue': (92, 130),
}
TARGET_MIN, TARGET_MAX = 90, 150   # do sang trung binh chap nhan khi khoa exposure
EXPOSURE_MAX = 600                  # 60 ms; lon hon -> anh nhoe khi robot buoc
EXPOSURES = [60, 90, 130, 180, 250, 350, 500]
WB_TEMPS = list(range(2800, 6501, 400))


# ---------- dieu khien v4l2 ----------
def v4l2_set(dev=None, **ctrl):
    """Dat tung control, thu lai toi da 5 lan va doc lai de xac nhan
    (camera USB doi khi tra loi 'Connection timed out')."""
    dev = dev or DEV
    ok_all = True
    for name, val in ctrl.items():
        ok = False
        for attempt in range(5):
            r = subprocess.run(['v4l2-ctl', '-d', dev, '-c', '%s=%s' % (name, val)],
                               capture_output=True, text=True)
            if r.returncode == 0:
                g = subprocess.run(['v4l2-ctl', '-d', dev, '-C', name],
                                   capture_output=True, text=True)
                try:
                    ok = int(g.stdout.split(':')[1].split()[0]) == int(val)
                except Exception:
                    ok = False
                if ok:
                    break
            time.sleep(0.1 * (attempt + 1))
        if not ok:
            ok_all = False
            print('[v4l2] KHONG dat duoc %s=%s tren %s: %s' % (
                name, val, dev, (r.stderr or '').strip()))
    return ok_all


def v4l2_get(name):
    r = subprocess.run(['v4l2-ctl', '-d', DEV, '-C', name], capture_output=True, text=True)
    try:
        return int(r.stdout.split(':')[1])
    except Exception:
        return None


def apply_controls(c, dev=None):
    # thu tu quan trong: tat auto truoc roi moi dat gia tri tay
    v4l2_set(dev, auto_exposure=1, white_balance_automatic=0)
    v4l2_set(dev, exposure_time_absolute=c['exposure'], white_balance_temperature=c['wb_temp'])
    rest = {k: v for k, v in c.items() if k not in ('exposure', 'wb_temp')}
    if rest:
        v4l2_set(dev, **rest)


def has_ctrl(dev, name):
    r = subprocess.run(['v4l2-ctl', '-d', dev or DEV, '--list-ctrls'], capture_output=True, text=True)
    return (' %s ' % name) in r.stdout


def apply_saved(path=CALIB_FILE, verbose=True, dev=None):
    """Goi ham nay SAU KHI camera da mo. Tra ve dict calib hoac None."""
    if not os.path.exists(path):
        if verbose:
            print('[calib] chua co %s -> camera van de AUTO' % path)
        return None
    with open(path) as f:
        cal = json.load(f)
    apply_controls(cal['controls'], dev)
    if verbose:
        print('[calib] da khoa camera: exposure=%d, wb=%dK' % (
            cal['controls']['exposure'], cal['controls']['wb_temp']))
    return cal


def lock_auto(get_frame, settle=0.4, dev=None, wb_temp=None, gains=None):
    """Tat AUTO exposure + AUTO white balance, giu dung do sang/mau ma auto
    dang cho. get_frame() tra ve frame BGR moi nhat. Tra ve dict controls."""
    def grab():
        time.sleep(settle)
        return get_frame().reshape(-1, 3).astype(np.float32).mean(0)  # B,G,R

    v4l2_set(dev, auto_exposure=3, white_balance_automatic=1)
    time.sleep(3.0)                      # cho auto on dinh
    ref = grab()
    # auto doi khi cho anh qua sang/toi (vua doi canh) -> gioi han do sang muc tieu
    ref_v = float(np.clip(ref.mean(), TARGET_MIN, TARGET_MAX))
    if ref_v != ref.mean():
        print('(auto cho do sang %.0f -> dung %.0f)' % (ref.mean(), ref_v), end=' ')
    chroma = lambda m: np.array([m[0] / max(m[1], 1), m[2] / max(m[1], 1)])  # B/G, R/G
    ref_c = chroma(ref)

    # 1) white balance: chon nhiet do mau co B/G va R/G gan luc auto nhat
    #    (neu da calib giay trang thi dung luon wb_temp + gains da luu)
    v4l2_set(dev, white_balance_automatic=0)
    best_t, best_d = wb_temp or 4000, 1e9
    for t in ([] if wb_temp else range(2800, 6501, 300)):
        v4l2_set(dev, white_balance_temperature=t)
        d = np.abs(chroma(grab()) - ref_c).sum()
        if d < best_d:
            best_t, best_d = t, d
    v4l2_set(dev, white_balance_temperature=best_t)

    # 2) exposure: tim nhi phan cho do sang trung binh giong luc auto
    if not v4l2_set(dev, auto_exposure=1):
        raise RuntimeError('camera %s khong chuyen duoc sang exposure tay' % dev)
    if has_ctrl(dev, 'exposure_dynamic_framerate'):
        v4l2_set(dev, exposure_dynamic_framerate=0)   # giu fps co dinh
    lo, hi = 1, EXPOSURE_MAX
    for _ in range(9):
        mid = (lo + hi) // 2
        v4l2_set(dev, exposure_time_absolute=mid)
        if grab().mean() < ref_v:
            lo = mid
        else:
            hi = mid
    exp = (lo + hi) // 2
    v4l2_set(dev, exposure_time_absolute=exp)

    # 3) camera co white balance tay bi lech (vd Innomaker bi xanh la) -> bu bang
    #    he so co dinh cho tung kenh B,G,R (tinh 1 lan, khong doi trong luc ghi)
    if wb_temp:
        print('[camera] da TAT auto: exposure=%d, white_balance=%dK, bu mau theo giay trang'
              ' B,G,R = %s' % (exp, best_t, ','.join('%.2f' % g for g in gains)))
        return {'exposure': exp, 'wb_temp': best_t, 'gains': gains}
    m = grab()
    gains = np.array([ref[0] / max(m[0], 1), ref[1] / max(m[1], 1), ref[2] / max(m[2], 1)])
    gains = gains / gains[1]                      # giu kenh G, chi chinh B va R
    if np.abs(gains - 1).max() < 0.05:
        gains = None                              # lech it -> khong can bu
    print('[camera] da TAT auto: exposure=%d, white_balance=%dK (do sang %.0f)%s'
          % (exp, best_t, ref_v,
             '' if gains is None else ', bu mau B,G,R = %.2f,%.2f,%.2f' % tuple(gains)))
    return {'exposure': exp, 'wb_temp': best_t,
            'gains': None if gains is None else [float(g) for g in gains]}


# ---------- doc camera (giong hiwonder.Camera: YUYV, VideoCapture(-1)) ----------
class Cam:
    def __init__(self):
        self.cap = cv2.VideoCapture(DEV, cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('Y', 'U', 'Y', 'V'))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.frame = None
        self.stamp = 0
        self.run = True
        threading.Thread(target=self._loop, daemon=True).start()
        t = time.time()
        while self.frame is None and time.time() - t < 5:
            time.sleep(0.05)
        if self.frame is None:
            print('Khong mo duoc camera. Co chuong trinh khac dang dung camera?\n'
                  '  -> sudo systemctl stop tonypi; tat record_newformat.py')
            sys.exit(1)

    def _loop(self):
        while self.run:
            ok, f = self.cap.read()
            if ok:
                self.frame, self.stamp = f, time.time()

    def fresh(self, settle=0.35):
        """Doi camera on dinh sau khi doi thong so roi lay 1 frame moi."""
        time.sleep(settle)
        t0 = time.time()
        while self.stamp < t0:
            time.sleep(0.01)
        return self.frame.copy()

    def close(self):
        self.run = False
        time.sleep(0.1)
        self.cap.release()


def roi(img):
    h, w = img.shape[:2]
    return img[h // 3: 2 * h // 3, w // 3: 2 * w // 3]


def draw_roi(img, text=''):
    img = img.copy()
    h, w = img.shape[:2]
    cv2.rectangle(img, (w // 3, h // 3), (2 * w // 3, 2 * h // 3), (0, 0, 255), 2)
    if text:
        cv2.putText(img, text, (10, 30), 0, 0.8, (0, 0, 255), 2)
    return img


def measure(img):
    """Do mau vung giua: hue (trung binh vong tron), S, V, ti le pixel bi chay."""
    r = roi(img)
    hsv = cv2.cvtColor(r, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)
    ang = hsv[:, 0] * (2 * np.pi / 180)
    h = (np.degrees(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())) / 2) % 180
    clip = (r.reshape(-1, 3) >= 250).any(1).mean()
    return {'h': float(h), 's': float(np.median(hsv[:, 1])),
            'v': float(np.median(hsv[:, 2])), 'clip': float(clip)}


def hue_out(h, lo, hi):
    if lo <= h <= hi:
        return 0.0
    d = min(abs(h - lo), abs(h - hi))
    return min(d, 180 - d)


def score(m, color):
    lo, hi = COLORS[color]
    return (3.0 * hue_out(m['h'], lo, hi)      # sai mau
            + 300 * m['clip']                  # bi chay trang
            + max(0, 70 - m['v'])              # qua toi
            + max(0, m['v'] - 235) * 2         # gan chay
            - 0.5 * m['s'])                    # mau cang dam cang tot


# ---------- cac che do ----------
def do_calib(cam, colors):
    os.makedirs(OUT_DIR, exist_ok=True)
    # mau xem truoc bang auto de nguoi dung canh
    v4l2_set(auto_exposure=3, white_balance_automatic=1)
    combos = [(e, t) for e in EXPOSURES for t in WB_TEMPS]
    table = {}   # color -> {(e,t): measure}
    for color in colors:
        print('\n>>> Dat vat mau %s vao O VUONG DO giua camera (mo %s de xem).'
              % (color.upper(), PREVIEW))
        stop = threading.Event()

        def preview():
            while not stop.is_set():
                cv2.imwrite(PREVIEW, draw_roi(cam.frame, 'dat mau %s vao o vuong' % color))
                time.sleep(0.3)
        th = threading.Thread(target=preview, daemon=True)
        th.start()
        input('    Xong thi nhan Enter... ')
        stop.set(); th.join()

        v4l2_set(auto_exposure=1, white_balance_automatic=0)
        table[color] = {}
        print('    Dang quet %d bo thong so...' % len(combos))
        for k, (e, t) in enumerate(combos):
            v4l2_set(exposure_time_absolute=e, white_balance_temperature=t)
            table[color][(e, t)] = measure(cam.fresh())
            if k % len(WB_TEMPS) == 0:
                print('      exposure %d...' % e)
        cv2.imwrite(os.path.join(OUT_DIR, 'sample_%s.jpg' % color), cam.frame)
        v4l2_set(auto_exposure=3, white_balance_automatic=1)

    # chon bo thong so tot nhat cho TAT CA mau cung luc
    best = min(combos, key=lambda c: sum(score(table[col][c], col) for col in colors))
    e, t = best
    print('\n=== Ket qua: exposure=%d, wb_temp=%dK ===' % (e, t))
    print('  %-7s %6s %6s %6s %6s   %s' % ('mau', 'hue', 'S', 'V', 'chay%', 'vung hue'))
    cal_colors = {}
    ok = True
    for col in colors:
        m = table[col][best]
        lo, hi = COLORS[col]
        flag = 'OK' if hue_out(m['h'], lo, hi) == 0 and m['clip'] < 0.05 else 'XEM LAI'
        ok &= flag == 'OK'
        print('  %-7s %6.1f %6.0f %6.0f %6.1f   %d-%d  %s' % (
            col, m['h'], m['s'], m['v'], 100 * m['clip'], lo, hi, flag))
        cal_colors[col] = {
            'hue': round(m['h'], 1), 's': round(m['s']), 'v': round(m['v']),
            'hsv_lo': [int(max(0, m['h'] - 10)), int(max(40, m['s'] - 70)), int(max(40, m['v'] - 90))],
            'hsv_hi': [int(min(180, m['h'] + 10)), 255, 255],
        }
    # so sanh voi auto (bat lai auto va do lai mau cuoi cung dang dat)
    cal = {'controls': {'exposure': e, 'wb_temp': t},
           'colors': cal_colors,
           'created': time.strftime('%Y-%m-%d %H:%M:%S')}
    with open(CALIB_FILE, 'w') as f:
        json.dump(cal, f, indent=2)
    apply_controls(cal['controls'])
    cv2.imwrite(os.path.join(OUT_DIR, 'after_calib.jpg'), cam.fresh(0.5))
    print('\nDa luu %s va khoa camera.' % CALIB_FILE)
    print('Anh mau: %s' % OUT_DIR)
    if not ok:
        print('Co mau chua dat: thu them den / doi vi tri roi calib lai, '
              'hoac sua vung hue trong COLORS dau file.')


def do_check(cam, seconds):
    """Quay N giay voi thong so da khoa: in % dien tich moi mau theo thoi gian."""
    cal = apply_saved()
    if cal is None:
        return
    os.makedirs(OUT_DIR, exist_ok=True)
    print('Quay %ds, hay cho robot nhin qua cac bac / buoc thu...' % seconds)
    exp0 = v4l2_get('exposure_time_absolute')
    vw = cv2.VideoWriter(os.path.join(OUT_DIR, 'check.mp4'),
                         cv2.VideoWriter_fourcc(*'mp4v'), 10, (640, 480))
    t0 = time.time()
    rows = []
    while time.time() - t0 < seconds:
        f = cam.fresh(0.08)
        hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
        vis = f.copy()
        row = {}
        for k, (col, c) in enumerate(cal['colors'].items()):
            m = cv2.inRange(hsv, np.array(c['hsv_lo']), np.array(c['hsv_hi']))
            row[col] = 100 * m.mean() / 255
            cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            bgr = {'yellow': (0, 255, 255), 'green': (0, 255, 0), 'blue': (255, 0, 0)}.get(col, (255, 255, 255))
            cv2.drawContours(vis, [c_ for c_ in cnts if cv2.contourArea(c_) > 300], -1, bgr, 2)
            cv2.putText(vis, '%s %.0f%%' % (col, row[col]), (10, 30 + 28 * k), 0, 0.8, bgr, 2)
        white = ((hsv[..., 1] < 40) & (hsv[..., 2] > 200)).mean() * 100
        row['trang_chay'] = white
        cv2.putText(vis, 'trang/chay %.0f%%' % white, (10, 30 + 28 * len(cal['colors'])), 0, 0.8,
                    (255, 255, 255), 2)
        vw.write(vis)
        rows.append(row)
    vw.release()
    exp1 = v4l2_get('exposure_time_absolute')
    print('  exposure truoc/sau: %s / %s %s' % (exp0, exp1,
          '(khoa OK)' if exp0 == exp1 else '(BI DOI -> camera khong giu thong so!)'))
    for col in rows[0]:
        v = np.array([r[col] for r in rows])
        print('  %-10s dien tich: TB %5.1f%%  max %5.1f%%' % (col, v.mean(), v.max()))
    print('  Video co ve vien mau: %s' % os.path.join(OUT_DIR, 'check.mp4'))
    print('  Neu vung vang ma bi tinh la trang/chay -> giam exposure (sua camera_calib.json).')


WHITE_FILE = '/home/pi/TonyPi/camera_white.json'


def load_white():
    try:
        with open(WHITE_FILE) as f:
            return json.load(f)
    except Exception:
        return {}


def do_white():
    """Can bang trang + do bao hoa cho TAT CA camera theo cung 1 to giay trang
    va 1 vat mau -> mau giua cac camera giong nhau."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import record_newformat as R
    cams = [R.UVCCamera(c) for c in R.CAMERAS if os.path.exists(c['dev'])]
    for c in cams:
        if not c.wait():
            print('Khong mo duoc %s' % c.key); return
    stop = threading.Event()

    def preview():
        while not stop.is_set():
            tiles = []
            for c in cams:
                f = c.frame
                if f is not None:
                    f = cv2.resize(f, (int(f.shape[1] * 360 / f.shape[0]), 360))
                    tiles.append(draw_roi(f, c.key.split('.')[-1]))
            if tiles:
                cv2.imwrite(PREVIEW, np.hstack(tiles))
            time.sleep(0.3)
    threading.Thread(target=preview, daemon=True).start()

    def roi_mean(c):
        time.sleep(0.5)
        return roi(c.frame).reshape(-1, 3).astype(np.float32).mean(0)

    def roi_sat(c):
        time.sleep(0.5)
        return float(np.median(cv2.cvtColor(roi(c.frame), cv2.COLOR_BGR2HSV)[..., 1]))

    out = {}
    print('Xem truoc: %s (mo trong VSCode, tu cap nhat)' % PREVIEW)
    # ---- 1) giay trang ----
    for c in cams:
        name = c.key.split('.')[-1]
        input('\n>>> Dat GIAY TRANG che kin O VUONG DO cua camera %s, nhan Enter... ' % name)
        c.set_gains(None)
        v4l2_set(c.dev, auto_exposure=1, white_balance_automatic=0)
        if has_ctrl(c.dev, 'exposure_dynamic_framerate'):
            v4l2_set(c.dev, exposure_dynamic_framerate=0)
        # exposure cho giay trang ~ 170 (khong bi chay)
        lo, hi = 1, 2000
        v4l2_set(c.dev, white_balance_temperature=4600)
        for _ in range(10):
            mid = (lo + hi) // 2
            v4l2_set(c.dev, exposure_time_absolute=mid)
            if roi_mean(c).mean() < 170:
                lo = mid
            else:
                hi = mid
        # nhiet do mau lam giay trang trung tinh nhat (it phai bu nhat)
        best_t, best_d = 4600, 1e9
        for t in range(2800, 6501, 300):
            v4l2_set(c.dev, white_balance_temperature=t)
            m = roi_mean(c)
            d = abs(m[0] / m[1] - 1) + abs(m[2] / m[1] - 1)
            if d < best_d:
                best_t, best_d = t, d
        v4l2_set(c.dev, white_balance_temperature=best_t)
        m = roi_mean(c)
        gains = [float(m[1] / m[0]), 1.0, float(m[1] / m[2])]
        c.set_gains(gains)
        chk = roi_mean(c)
        print('    %s: wb=%dK, bu B,G,R = %.2f,%.2f,%.2f -> giay trang B,G,R = %.0f,%.0f,%.0f'
              % (name, best_t, gains[0], gains[1], gains[2], chk[0], chk[1], chk[2]))
        out[c.key] = {'wb_temp': best_t, 'gains': gains}

    # ---- 2) do bao hoa: lam camera phu co mau dam giong camera dau ----
    if len(cams) > 1 and input('\nChinh do dam mau cho giong nhau? Can 1 vat CO MAU '
                               '(vd bac cau thang). [Y/n] ').strip().lower() != 'n':
        sat = {}
        for c in cams:
            input('>>> Dat vat mau vao O VUONG DO cua camera %s, nhan Enter... '
                  % c.key.split('.')[-1])
            sat[c.key] = roi_sat(c)
            if c is not cams[0]:
                target = sat[cams[0].key]
                r = subprocess.run(['v4l2-ctl', '-d', c.dev, '--get-ctrl', 'saturation'],
                                   capture_output=True, text=True)
                lo, hi = 0, 128
                for _ in range(7):
                    mid = (lo + hi) // 2
                    v4l2_set(c.dev, saturation=mid)
                    if roi_sat(c) < target:
                        lo = mid
                    else:
                        hi = mid
                v4l2_set(c.dev, saturation=(lo + hi) // 2)
                out[c.key]['saturation'] = (lo + hi) // 2
                print('    %s: saturation=%d (S=%.0f, camera dau S=%.0f)' % (
                    c.key.split('.')[-1], (lo + hi) // 2, roi_sat(c), target))
    stop.set()
    with open(WHITE_FILE, 'w') as f:
        json.dump(out, f, indent=2)
    time.sleep(0.4)
    tiles = [cv2.resize(c.frame, (int(c.frame.shape[1] * 360 / c.frame.shape[0]), 360))
             for c in cams]
    os.makedirs(OUT_DIR, exist_ok=True)
    cv2.imwrite(os.path.join(OUT_DIR, 'white_after.jpg'), np.hstack(tiles))
    print('\nDa luu %s. Anh sau calib: %s' % (WHITE_FILE, os.path.join(OUT_DIR, 'white_after.jpg')))
    for c in cams:
        c.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--apply', action='store_true', help='chi nap thong so da luu')
    ap.add_argument('--check', action='store_true', help='quay thu va kiem tra mau')
    ap.add_argument('--white', action='store_true',
                    help='can bang trang 2 camera theo giay trang cho mau giong nhau')
    ap.add_argument('--reset', action='store_true', help='tra camera ve auto')
    ap.add_argument('--seconds', type=int, default=10)
    ap.add_argument('--colors', default='yellow,green,blue')
    args = ap.parse_args()

    if args.reset:
        v4l2_set(auto_exposure=3, white_balance_automatic=1)
        print('Camera ve AUTO.')
        return
    if args.white:
        do_white()
        return
    if args.apply:
        apply_saved()
        return
    cam = Cam()
    try:
        if args.check:
            do_check(cam, args.seconds)
        else:
            do_calib(cam, [c.strip() for c in args.colors.split(',') if c.strip()])
    finally:
        cam.close()


if __name__ == '__main__':
    main()
