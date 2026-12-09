#!/usr/bin/python3
# coding=utf8
"""
Xem truc tiep 2 camera (dau + chan) qua trinh duyet.
    sudo systemctl stop tonypi      # neu dich vu dang chiem camera
    python3 /home/pi/TonyPi/data_collection/view_2cams.py
Mo trinh duyet: http://<IP robot>:8090   (Ctrl+C de thoat)
Cau hinh camera lay tu record_newformat.py (CAMERAS).
"""
import os, sys, time, threading
import cv2
import numpy as np
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = 8090
CAMERAS = [
    ('HEAD', '/dev/v4l/by-path/platform-xhci-hcd.0-usb-0:2:1.0-video-index0', 180),
    ('LEG',  '/dev/v4l/by-path/platform-xhci-hcd.0-usb-0:1:1.0-video-index0', 0),
]
frames = {}


def blank(name, msg):
    img = np.zeros((480, 640, 3), np.uint8)
    cv2.putText(img, '%s: %s' % (name, msg), (20, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    return img


def grab(name, dev, rot):
    while True:
        if not os.path.exists(dev):
            frames[name] = blank(name, 'khong thay camera'); time.sleep(1); continue
        cap = cv2.VideoCapture(os.path.realpath(dev), cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'YUYV'))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 15)
        while True:
            ok, img = cap.read()
            if not ok:
                frames[name] = blank(name, 'mat tin hieu'); break
            if rot == 180:
                img = cv2.rotate(img, cv2.ROTATE_180)
            cv2.putText(img, name, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            frames[name] = img
        cap.release(); time.sleep(1)


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def do_GET(self):
        if self.path != '/stream':
            self.send_response(200); self.send_header('Content-Type', 'text/html'); self.end_headers()
            self.wfile.write(b'<html><body style="background:#111;margin:0">'
                             b'<img src="/stream" style="width:100%"></body></html>')
            return
        self.send_response(200)
        self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=f'); self.end_headers()
        try:
            while True:
                imgs = [cv2.resize(frames.get(n, blank(n, 'dang mo...')), (640, 480)) for n, _, _ in CAMERAS]
                ok, jpg = cv2.imencode('.jpg', np.hstack(imgs), [cv2.IMWRITE_JPEG_QUALITY, 80])
                self.wfile.write(b'--f\r\nContent-Type: image/jpeg\r\n\r\n' + jpg.tobytes() + b'\r\n')
                time.sleep(1 / 15)
        except (BrokenPipeError, ConnectionResetError):
            pass


if __name__ == '__main__':
    for c in CAMERAS:
        threading.Thread(target=grab, args=c, daemon=True).start()
    print('Mo trinh duyet: http://<IP robot>:%d  (Ctrl+C de thoat)' % PORT)
    try:
        ThreadingHTTPServer(('0.0.0.0', PORT), H).serve_forever()
    except KeyboardInterrupt:
        sys.exit(0)
