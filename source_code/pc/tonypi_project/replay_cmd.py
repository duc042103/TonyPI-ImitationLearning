#!/usr/bin/python3
# coding=utf8
"""
Replay 1 episode bang ACTION GROUP cua robot (hoan toan KHONG gui goc servo).

Dataset luu lenh (cot `command`) theo tung khung hinh. Script doc chuoi lenh do,
gom thanh cac doan lien tiep, roi chay dung action group cua hang cho tung doan:
  go_forward / back_fast : lap action group trong thoi gian cua doan
  cac lenh con lai       : chay 1 lan (climb_stairs = 8.3 s, khop 125 khung hinh)
  none                   : dung yen dung thoi gian

    sudo systemctl stop tonypi joystick
    python3 replay_cmd.py --root /home/pi/tonypi_v2-30 --episode 15 --dry-run   # chi in ke hoach
    python3 replay_cmd.py --root /home/pi/tonypi_v2-30 --episode 15

Ctrl+C: dung action group va ve tu the dung.
"""
import os
import sys
import time
import json
import argparse
import itertools
import subprocess

import pandas as pd

DATA_PATH = 'data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet'
EPISODES_META = 'meta/episodes/chunk-000/file-000.parquet'
# giong COMMANDS trong record_newformat.py (them moi o cuoi se khong doi chi so cu)
COMMANDS = ['none', 'go_forward', 'back_fast', 'left_move', 'right_move',
            'turn_left', 'turn_right', 'stand', 'climb_stairs',
            'turn_left_small_step', 'turn_right_small_step', 'down_floor']
CONTINUOUS = ('go_forward', 'back_fast')   # lap theo thoi gian
# do dai 1 vong action group (ms, lay tu file .d6a); lenh giu nut lap nhieu vong
CYCLE_S = {'go_forward': 0.5, 'back_fast': 1.0, 'left_move': 1.3, 'right_move': 1.3,
           'turn_left': 1.0, 'turn_right': 1.0}


def plan(root, episode, fps_default=15):
    meta = pd.read_parquet(os.path.join(root, EPISODES_META))
    row = meta[meta['episode_index'] == episode]
    if row.empty:
        sys.exit('Khong co episode %d' % episode)
    row = row.iloc[0]
    df = pd.read_parquet(os.path.join(root, DATA_PATH.format(
        chunk_index=int(row['data/chunk_index']), file_index=int(row['data/file_index']))))
    info = json.load(open(os.path.join(root, 'meta', 'info.json')))
    fps = float(info.get('fps', fps_default))
    runs, t = [], 0
    for cid, g in itertools.groupby(df['command'].values):
        n = len(list(g))
        name = COMMANDS[int(cid)] if int(cid) < len(COMMANDS) else 'none'
        runs.append((name, n / fps, t / fps))
        t += n
    return runs, fps


def service_busy():
    out = []
    for s in ('tonypi', 'joystick'):
        r = subprocess.run(['systemctl', 'is-active', s], capture_output=True, text=True)
        if r.stdout.strip() == 'active':
            out.append(s)
    return out


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument('--root', default='/home/pi/tonypi_lerobot/climb_stairs')
    ap.add_argument('--episode', type=int, required=True)
    ap.add_argument('--dry-run', action='store_true', help='chi in ke hoach, KHONG cho robot chay')
    ap.add_argument('--no-stand', action='store_true', help='khong ve stand truoc/sau')
    args = ap.parse_args()

    runs, fps = plan(args.root, args.episode)
    total = sum(d for _, d, _ in runs)
    print('Episode %d: %d doan lenh, tong %.1f s' % (args.episode, len(runs), total))
    for name, dur, start in runs:
        print('  %6.1fs  %-22s %5.1fs' % (start, name, dur))

    if args.dry_run:
        print('\n[dry-run] khong chay robot.')
        return

    busy = service_busy()
    if busy:
        sys.exit('Hay tat service truoc: sudo systemctl stop ' + ' '.join(busy))

    import hiwonder.ActionGroupControl as AGC   # import o day de dry-run khong dong vao phan cung

    if not args.no_stand:
        AGC.runActionGroup('stand')
        time.sleep(0.5)
    t0 = time.time()
    try:
        for name, dur, start in runs:
            wait = start - (time.time() - t0)
            if wait > 0:
                time.sleep(wait)
            print('[%5.1fs] %-22s (%.1fs)' % (time.time() - t0, name, dur), flush=True)
            if name == 'none':
                continue
            if name in CYCLE_S:
                times = max(1, round(dur / CYCLE_S[name]))
                AGC.runActionGroup(name, times=times, with_stand=False)
            else:
                AGC.runActionGroup(name, times=1, with_stand=True)
        print('Xong sau %.1fs (ke hoach %.1fs)' % (time.time() - t0, total))
    except KeyboardInterrupt:
        print('\nDung (Ctrl+C)')
        AGC.stopActionGroup()
    finally:
        if not args.no_stand:
            time.sleep(0.5)
            AGC.runActionGroup('stand')


if __name__ == '__main__':
    main()
