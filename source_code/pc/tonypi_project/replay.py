#!/usr/bin/python3
# coding=utf8
"""
Replay 1 episode da ghi: gui lai chuoi lenh servo len robot dung toc do luc ghi.

    sudo systemctl stop tonypi joystick
    python3 /home/pi/TonyPi/data_collection/replay.py --episode 0
    python3 replay.py --episode 3 --source state --speed 0.5     # cham 1/2, theo vi tri do
    python3 replay.py --list                                     # liet ke cac episode

--source action : gui lai dung LENH da gui luc ghi (cot `action`)
--source state  : gui lai VI TRI DO duoc (cot `observation.state`) - muot hon
Dung replay de kiem tra: neu robot lam lai duoc dung dong tac -> action ghi dung,
policy hoc tu action nay cung se chay duoc.
Ctrl+C de dung, robot ve tu the dung.
"""
import os
import sys
import json
import time
import argparse

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import record_newformat as R

AGC, ctl, board = R.AGC, R.ctl, R.board


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument('--root', default='/home/pi/tonypi_lerobot/climb_stairs')
    ap.add_argument('--episode', type=int, default=None)
    ap.add_argument('--list', action='store_true', help='liet ke episode roi thoat')
    ap.add_argument('--source', choices=['action', 'state'], default='action')
    ap.add_argument('--speed', type=float, default=1.0, help='0.5 = cham 1/2, 2 = nhanh gap doi')
    ap.add_argument('--start', type=float, default=0, help='bat dau tu giay thu')
    ap.add_argument('--end', type=float, default=0, help='dung o giay thu (0 = het episode)')
    ap.add_argument('--head-pitch', type=float, default=80)
    ap.add_argument('--move-ms', type=int, default=0, help='0 = 1 chu ky (1000/fps/speed)')
    ap.add_argument('--no-stand', action='store_true', help='khong ve tu the dung truoc/sau')
    ap.add_argument('--dry-run', action='store_true', help='chi in, KHONG gui lenh servo')
    args = ap.parse_args()

    meta = pd.read_parquet(os.path.join(args.root, R.EPISODES_META))
    info = json.load(open(os.path.join(args.root, 'meta', 'info.json')))
    fps = float(info['fps'])
    if args.list or args.episode is None:
        print('%-8s %8s %8s  %s' % ('episode', 'frame', 'giay', 'task'))
        for _, r in meta.iterrows():
            print('%-8d %8d %8.1f  %s' % (r['episode_index'], r['length'], r['length'] / fps,
                                          list(r['tasks'])))
        if args.episode is None:
            print('\nChon episode: --episode N')
        return
    row = meta[meta['episode_index'] == args.episode]
    if row.empty:
        print('Khong co episode %d (co %d episode, --list de xem)' % (args.episode, len(meta)))
        sys.exit(1)
    row = row.iloc[0]
    df = pd.read_parquet(os.path.join(args.root, R.DATA_PATH.format(
        chunk_index=int(row['data/chunk_index']), file_index=int(row['data/file_index']))))
    col = 'action' if args.source == 'action' else 'observation.state'
    traj = np.stack(df[col].values)
    names = info['features']['action']['names']
    servo_ids = [int(n.replace('servo', '')) for n in names]
    a = int(args.start * fps)
    b = int(args.end * fps) if args.end else len(traj)
    traj = traj[a:b]
    period = 1.0 / (fps * args.speed)
    move_ms = args.move_ms or int(1000 * period)
    print('Replay episode %d: %d frame (%.1fs -> %.1fs), nguon=%s, toc do x%.2f, move %d ms' % (
        args.episode, len(traj), a / fps, b / fps, col, args.speed, move_ms))

    if not args.dry_run:
        busy = [s for s in ('tonypi', 'joystick') if R.service_active(s)]
        if busy:
            print('Hay tat service truoc: sudo systemctl stop', ' '.join(busy))
            sys.exit(1)
        board.enable_reception(True)
        if not args.no_stand:
            AGC.runActionGroup('stand')
        ctl.set_pwm_servo_pulse(1, max(500, min(2500, int(1500 - args.head_pitch * 11.1))), 500)
        # di cham toi tu the dau tien cua episode
        for sid, p in zip(servo_ids, traj[0]):
            ctl.set_bus_servo_pulse(sid, int(round(p)), 1000)
        time.sleep(1.2)
        for i in (3, 2, 1):
            print('  %d...' % i)
            time.sleep(1)

    t0 = time.time()
    next_t = t0
    late = 0
    try:
        for i, p in enumerate(traj):
            if not args.dry_run:
                for sid, v in zip(servo_ids, p):
                    ctl.set_bus_servo_pulse(sid, int(round(v)), move_ms)
            if i % int(fps) == 0:
                print('  t=%5.1fs  frame %d/%d  tre %d' % ((a + i) / fps, a + i, a + len(traj), late),
                      flush=True)
            next_t += period
            w = next_t - time.time()
            if w > 0:
                time.sleep(w)
            else:
                late += 1
                next_t = time.time()
        print('Xong sau %.1fs (dung ra %.1fs)' % (time.time() - t0, len(traj) * period))
    except KeyboardInterrupt:
        print('\nDung (Ctrl+C)')
    finally:
        if not args.dry_run and not args.no_stand:
            time.sleep(0.5)
            AGC.runActionGroup('stand')


if __name__ == '__main__':
    main()
