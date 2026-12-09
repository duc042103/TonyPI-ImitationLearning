#!/usr/bin/python3
# coding=utf8
"""
Kiem tra chat luong dataset LeRobot v3.0 ghi boi record_newformat.py.

Doc het: meta (info/stats/tasks/episodes), data parquet (state, action, imu,
command), video mp4 -> in bao cao + canh bao, va ve graph PNG cho moi episode.

Cach dung:
    python3 /home/pi/TonyPi/data_collection/check_dataset.py \
        --root /home/pi/tonypi_lerobot/climb_stairs
    # chi xem episode 0 va 2:
    python3 check_dataset.py --root ... --episodes 0,2

Ket qua luu o <root>/check/:
    summary.png               tong quan ca dataset
    episode_XXX.png           state vs action tung servo, imu, command, video
    episode_XXX_frames_<cam>.jpg  luoi anh trich tu video moi camera
"""
import os
import json
import argparse

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

EPISODES_META = 'meta/episodes/chunk-000/file-000.parquet'
DATA_PATH = 'data/chunk-{c:03d}/file-{f:03d}.parquet'
VIDEO_PATH = 'videos/{k}/chunk-{c:03d}/file-{f:03d}.mp4'
COMMANDS = ['none', 'go_forward', 'back_fast', 'left_move', 'right_move',
            'turn_left', 'turn_right', 'stand', 'climb_stairs',
            'turn_left_small_step', 'turn_right_small_step', 'down_floor']

# nguong canh bao
MIN_LEN_S = 3.0          # episode ngan hon -> nghi ngo
FPS_TOL = 0.05           # lech fps thuc te > 5%
DARK, BRIGHT = 40, 215   # do sang trung binh anh
BLUR = 30.0              # variance of Laplacian < nguong -> mo
STATIC_PULSE = 2.0       # servo gan nhu khong doi trong ca episode
TRACK_ERR = 150          # |action - state| trung binh lon -> servo khong theo kip / ket


class Report:
    def __init__(self):
        self.warn, self.err = [], []

    def w(self, msg):
        self.warn.append(msg)
        print('  [CANH BAO] ' + msg)

    def e(self, msg):
        self.err.append(msg)
        print('  [LOI] ' + msg)


def stack(col):
    return np.stack([np.asarray(x, np.float32) for x in col]) if len(col) else np.zeros((0, 0))


def read_video(path, n_samples=12):
    """Tra ve (so frame, fps, kich thuoc, brightness/blur tung frame, anh mau)."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return None
    fps = cap.get(cv2.CAP_PROP_FPS)
    bright, blur, frames = [], [], []
    shape = (0, 0)
    while True:
        ok, f = cap.read()
        if not ok:
            break
        shape = f.shape[:2]
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(g, (160, 120))
        bright.append(float(small.mean()))
        blur.append(float(cv2.Laplacian(small, cv2.CV_64F).var()))
        frames.append(cv2.resize(f, (320, int(320 * f.shape[0] / f.shape[1]))))
    cap.release()
    n = len(frames)
    idx = np.linspace(0, n - 1, min(n_samples, n)).astype(int) if n else []
    samples = [(i, frames[i]) for i in idx]
    return {'n': n, 'fps': fps, 'bright': np.array(bright), 'blur': np.array(blur),
            'samples': samples, 'shape': shape}


def frame_grid(samples, out_path, fps):
    if not samples:
        return
    cols = 4
    rows = (len(samples) + cols - 1) // cols
    h, w = samples[0][1].shape[:2]
    grid = np.zeros((rows * h, cols * w, 3), np.uint8)
    for k, (i, f) in enumerate(samples):
        f = f.copy()
        cv2.putText(f, 'f%d  %.1fs' % (i, i / fps), (6, 22), 0, 0.6, (0, 0, 255), 2)
        r, c = divmod(k, cols)
        grid[r * h:(r + 1) * h, c * w:(c + 1) * w] = f
    cv2.imwrite(out_path, grid)


def check_episode(root, info, row, out_dir, rep):
    ep = int(row['episode_index'])
    fps = info['fps']
    c, f = int(row['data/chunk_index']), int(row['data/file_index'])
    print('\n=== Episode %d ===' % ep)

    dp = os.path.join(root, DATA_PATH.format(c=c, f=f))
    if not os.path.exists(dp):
        rep.e('ep%d: thieu file data %s' % (ep, dp))
        return None
    df = pd.read_parquet(dp)
    n = len(df)
    print('  frames: %d (%.1fs)  task: %s' % (n, n / fps, list(row['tasks'])))

    # ---- metadata khop nhau ----
    if n != int(row['length']):
        rep.e('ep%d: parquet co %d frame nhung meta ghi length=%d' % (ep, n, row['length']))
    if n / fps < MIN_LEN_S:
        rep.w('ep%d: qua ngan (%.1fs)' % (ep, n / fps))
    if not (df['frame_index'].values == np.arange(n)).all():
        rep.e('ep%d: frame_index khong lien tuc' % ep)
    if (df['episode_index'] != ep).any():
        rep.e('ep%d: episode_index sai' % ep)
    if not (df['index'].values == np.arange(row['dataset_from_index'],
                                            row['dataset_to_index'])).all():
        rep.e('ep%d: index toan cuc khong khop dataset_from/to_index' % ep)
    if 'fps_real' in row and pd.notna(row['fps_real']):
        fr = float(row['fps_real'])
        print('  fps thuc te khi ghi: %.2f  (late_frames=%s)' % (fr, row.get('late_frames')))
        if abs(fr - fps) / fps > FPS_TOL:
            rep.w('ep%d: fps thuc te %.2f lech fps %d' % (ep, fr, fps))
        if int(row.get('late_frames', 0) or 0) > 0.05 * n:
            rep.w('ep%d: %d frame bi tre (>5%%)' % (ep, row['late_frames']))

    state = stack(df['observation.state'])
    action = stack(df['action'])
    imu = stack(df['observation.imu'])
    cmd = df['command'].values.astype(int)
    names = info['features']['observation.state']['names']
    imu_names = info['features']['observation.imu']['names']

    # ---- NaN / gia tri bat thuong ----
    for nm, arr in (('state', state), ('action', action), ('imu', imu)):
        bad = ~np.isfinite(arr)
        if bad.any():
            rep.e('ep%d: %s co %d gia tri NaN/inf' % (ep, nm, bad.sum()))
    if (state <= 0).all(axis=0).any():
        ids = [names[i] for i in np.where((state <= 0).all(axis=0))[0]]
        rep.e('ep%d: state = 0 suot episode (khong doc duoc servo?): %s' % (ep, ids))

    # ---- servo ----
    s_rng = state.max(0) - state.min(0)
    a_rng = action.max(0) - action.min(0)
    err = np.abs(action - state).mean(0)
    print('  %-8s %8s %8s %8s %8s' % ('servo', 'st_min', 'st_max', 'act_rng', '|a-s|'))
    for i, nm in enumerate(names):
        print('  %-8s %8.0f %8.0f %8.0f %8.1f' % (nm, state[:, i].min(), state[:, i].max(),
                                                 a_rng[i], err[i]))
    still = [nm for i, nm in enumerate(names) if s_rng[i] < STATIC_PULSE]
    if len(still) == len(names):
        rep.e('ep%d: KHONG servo nao chuyen dong -> robot dung yen ca episode?' % ep)
    elif still:
        print('  servo khong doi (binh thuong neu la tay/dau): %s' % still)
    if (a_rng < STATIC_PULSE).all():
        rep.e('ep%d: action khong doi -> hook lenh servo khong hoat dong?' % ep)
    for i, nm in enumerate(names):
        if err[i] > TRACK_ERR:
            rep.w('ep%d: %s lech action-state TB %.0f pulse (servo ket/khong theo kip?)'
                  % (ep, nm, err[i]))
    # state bi dong bang (doc lai cung gia tri qua lau)
    frozen = (np.abs(np.diff(state, axis=0)).sum(1) == 0)
    run, longest = 0, 0
    for v in frozen:
        run = run + 1 if v else 0
        longest = max(longest, run)
    moving = (cmd != 0).mean() if len(cmd) else 0
    if longest > 3 * fps and moving > 0.5:
        rep.w('ep%d: state dung im %d frame lien tiep trong khi dang chay lenh' % (ep, longest))

    # ---- imu ----
    if (imu.std(0) == 0).all():
        rep.e('ep%d: IMU khong doi -> khong doc duoc IMU' % ep)
    acc = np.linalg.norm(imu[:, :3], axis=1)
    print('  IMU |acc| TB %.2f (min %.2f, max %.2f)' % (acc.mean(), acc.min(), acc.max()))

    # ---- command ----
    vals, cnt = np.unique(cmd, return_counts=True)
    cs = ', '.join('%s=%.0f%%' % (COMMANDS[v] if v < len(COMMANDS) else v, 100 * k / n)
                   for v, k in zip(vals, cnt))
    print('  command: ' + cs)
    if (cmd == 0).all():
        rep.w('ep%d: khong co lenh nao (command luon none)' % ep)
    task_cmd = COMMANDS.index('climb_stairs')
    if 'stair' in ' '.join(row['tasks']) and task_cmd not in vals:
        rep.w('ep%d: task leo cau thang nhung khong co lenh climb_stairs' % ep)

    # ---- video (moi camera) ----
    vids = {}
    for key in [k for k, v in info['features'].items() if v['dtype'] == 'video']:
        short = key.split('.')[-1]
        vp = os.path.join(root, VIDEO_PATH.format(k=key,
                                                  c=int(row['videos/%s/chunk_index' % key]),
                                                  f=int(row['videos/%s/file_index' % key])))
        vid = read_video(vp) if os.path.exists(vp) else None
        if vid is None:
            rep.e('ep%d: khong mo duoc video %s' % (ep, vp))
            continue
        vids[short] = vid
        print('  video %s: %d frame, %.1f fps, %dx%d, %.1f MB' % (
            short, vid['n'], vid['fps'], vid['shape'][1], vid['shape'][0],
            os.path.getsize(vp) / 1e6))
        if vid['n'] != n:
            rep.e('ep%d %s: video co %d frame, data co %d frame' % (ep, short, vid['n'], n))
        if abs(vid['fps'] - fps) > 0.5:
            rep.w('ep%d %s: fps video %.1f != %d' % (ep, short, vid['fps'], fps))
        b, bl = vid['bright'], vid['blur']
        if len(b):
            print('    do sang TB %.0f, do net TB %.0f' % (b.mean(), bl.mean()))
            if (b < DARK).mean() > 0.2:
                rep.w('ep%d %s: %.0f%% frame qua toi' % (ep, short, 100 * (b < DARK).mean()))
            if (b > BRIGHT).mean() > 0.2:
                rep.w('ep%d %s: %.0f%% frame qua sang' % (ep, short, 100 * (b > BRIGHT).mean()))
            if (bl < BLUR).mean() > 0.3:
                rep.w('ep%d %s: %.0f%% frame bi mo' % (ep, short, 100 * (bl < BLUR).mean()))
            dup = (np.abs(np.diff(b)) < 1e-6).mean() if len(b) > 1 else 0
            if dup > 0.2:
                rep.w('ep%d %s: %.0f%% frame giong het frame truoc (camera dung hinh?)'
                      % (ep, short, 100 * dup))
        frame_grid(vid['samples'],
                   os.path.join(out_dir, 'episode_%03d_frames_%s.jpg' % (ep, short)), fps)

    # ---- plot ----
    t = np.arange(n) / fps
    k = len(names)
    ncol = 4
    nrow_s = (k + ncol - 1) // ncol
    fig = plt.figure(figsize=(18, 3 * nrow_s + 9))
    gs = fig.add_gridspec(nrow_s + 3, ncol)
    for i, nm in enumerate(names):
        ax = fig.add_subplot(gs[i // ncol, i % ncol])
        ax.plot(t, action[:, i], color='tab:orange', lw=1, label='action (lenh)')
        ax.plot(t, state[:, i], color='tab:blue', lw=1, label='state (do)')
        ax.set_title(nm, fontsize=9)
        ax.tick_params(labelsize=7)
        if i == 0:
            ax.legend(fontsize=7)
    ax = fig.add_subplot(gs[nrow_s, :2])
    for j in range(3):
        ax.plot(t, imu[:, j], lw=1, label=imu_names[j])
    ax.set_title('IMU gia toc'); ax.legend(fontsize=7)
    ax = fig.add_subplot(gs[nrow_s, 2:])
    for j in range(3, 6):
        ax.plot(t, imu[:, j], lw=1, label=imu_names[j])
    ax.set_title('IMU con quay'); ax.legend(fontsize=7)
    ax = fig.add_subplot(gs[nrow_s + 1, :])
    ax.step(t, cmd, where='post')
    ax.set_yticks(range(len(COMMANDS))); ax.set_yticklabels(COMMANDS, fontsize=7)
    ax.set_title('command')
    ax = fig.add_subplot(gs[nrow_s + 2, :])
    ax2 = ax.twinx()
    for short, vid in vids.items():
        if len(vid['bright']):
            tv = np.arange(len(vid['bright'])) / fps
            ax.plot(tv, vid['bright'], label='do sang %s' % short)
            ax2.plot(tv, vid['blur'], lw=0.8, ls='--', label='do net %s' % short)
    ax.axhline(DARK, ls=':', c='k'); ax2.axhline(BLUR, ls=':', c='tab:red')
    ax.set_ylabel('do sang (net lien)'); ax2.set_ylabel('do net (net dut)')
    ax.legend(fontsize=7, loc='upper left'); ax2.legend(fontsize=7, loc='upper right')
    ax.set_title('video'); ax.set_xlabel('thoi gian (s)')
    fig.suptitle('Episode %d - %d frame - %.1fs' % (ep, n, n / fps))
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'episode_%03d.png' % ep), dpi=80)
    plt.close(fig)
    return {'ep': ep, 'len': n / fps, 'cmd': cmd, 'state': state, 'action': action}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='/home/pi/tonypi_lerobot/climb_stairs')
    ap.add_argument('--episodes', default='', help='vd "0,2,5"; bo trong = tat ca')
    ap.add_argument('--out', default='', help='thu muc luu graph (mac dinh <root>/check)')
    args = ap.parse_args()

    root = args.root
    out_dir = args.out or os.path.join(root, 'check')
    os.makedirs(out_dir, exist_ok=True)
    rep = Report()

    # ---- meta ----
    print('=== Dataset %s ===' % root)
    with open(os.path.join(root, 'meta', 'info.json')) as fh:
        info = json.load(fh)
    print('  version %s, robot %s, fps %s, codec %s' % (
        info.get('codebase_version'), info.get('robot_type'), info['fps'],
        [v['info'].get('video.codec') for v in info['features'].values()
         if v['dtype'] == 'video'][0]))
    print('  camera: %s' % ', '.join('%s %dx%d' % (k, v['shape'][1], v['shape'][0])
                                    for k, v in info['features'].items() if v['dtype'] == 'video'))
    for k in ('total_episodes', 'total_frames', 'total_tasks'):
        if k in info:
            print('  %s: %s' % (k, info[k]))
    tasks = pd.read_parquet(os.path.join(root, 'meta', 'tasks.parquet'))
    print('  tasks: %s' % list(tasks.index))
    if not os.path.exists(os.path.join(root, 'meta', 'stats.json')):
        rep.e('thieu meta/stats.json')
    eps = pd.read_parquet(os.path.join(root, EPISODES_META))
    print('  %d episode, %d frame, %.1f phut'
          % (len(eps), eps['length'].sum(), eps['length'].sum() / info['fps'] / 60))
    if 'total_episodes' in info and info['total_episodes'] != len(eps):
        rep.e('info.json total_episodes=%s nhung meta/episodes co %d'
              % (info['total_episodes'], len(eps)))
    if not (eps['episode_index'].values == np.arange(len(eps))).all():
        rep.e('episode_index trong meta khong lien tuc 0..N-1')

    want = set(int(x) for x in args.episodes.split(',') if x.strip())
    results = []
    for _, row in eps.iterrows():
        if want and int(row['episode_index']) not in want:
            continue
        r = check_episode(root, info, row, out_dir, rep)
        if r:
            results.append(r)

    # ---- tong quan ----
    if results:
        fig, axs = plt.subplots(1, 3, figsize=(16, 4))
        axs[0].bar([r['ep'] for r in results], [r['len'] for r in results])
        axs[0].set_title('Do dai episode (s)'); axs[0].set_xlabel('episode')
        allc = np.concatenate([r['cmd'] for r in results])
        cnt = np.bincount(allc, minlength=len(COMMANDS))
        axs[1].barh(COMMANDS, cnt[:len(COMMANDS)] / info['fps'])
        axs[1].set_title('Tong thoi gian moi command (s)')
        st = np.concatenate([r['state'] for r in results])
        axs[2].boxplot(st, showfliers=False)
        axs[2].set_xticklabels(info['features']['observation.state']['names'],
                               rotation=90, fontsize=7)
        axs[2].set_title('Phan bo state moi servo (tat ca episode)')
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, 'summary.png'), dpi=80)
        plt.close(fig)

    print('\n=== KET QUA ===')
    print('  %d loi, %d canh bao' % (len(rep.err), len(rep.warn)))
    for m in rep.err:
        print('  [LOI] ' + m)
    for m in rep.warn:
        print('  [CANH BAO] ' + m)
    if not rep.err and not rep.warn:
        print('  Dataset OK.')
    print('  Graph luu o: %s' % out_dir)


if __name__ == '__main__':
    main()
