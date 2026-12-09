# TonyPi Pro Stair Climbing: StairCmd Imitation Learning

Teach a Hiwonder **TonyPi Pro** humanoid to approach and climb stairs from teleoperated demonstrations. A person drives the robot with a gamepad; the Raspberry Pi records both cameras, the servo positions and every button press. A classifier, **StairCmd**, then learns to choose the same next command the operator would have chosen. On the robot, StairCmd picks one of seven commands and the robot runs the matching built-in Hiwonder action group.

**Task:** start at the marked pose, approach the first riser, climb to the landing, and stop at the finish.

**Workflow:** Setup → Connect → Hardware check → Gamepad practice → Record → Validate → Labels → Cache → Train → Export → Deploy → Evaluate.

**Included in this repository:** the source code, the complete 83-episode dataset (5.4 GB), the labels, the training log, and the selected model **StairCmd v1** (ONNX + PyTorch). Large files are stored with Git LFS.

## Contents

0. [Before you start](#0-before-you-start)
1. [Workstation setup (training PC)](#1-workstation-setup-training-pc)
2. [Raspberry Pi setup](#2-raspberry-pi-setup)
3. [Connect and check the hardware](#3-connect-and-check-the-hardware)
4. [Gamepad controls](#4-gamepad-controls)
5. [Record demonstrations](#5-record-demonstrations)
6. [Validate the dataset](#6-validate-the-dataset)
7. [Labels](#7-labels)
8. [Build the training cache](#8-build-the-training-cache)
9. [Train StairCmd](#9-train-staircmd)
10. [Export to ONNX](#10-export-to-onnx)
11. [Deploy on the robot](#11-deploy-on-the-robot)
12. [Policy architecture and execution](#12-policy-architecture-and-execution)
13. [Results and reporting](#13-results-and-reporting)
14. [Troubleshooting](#14-troubleshooting)
15. [Repository structure](#15-repository-structure)
16. [Authors and license](#16-authors-and-license)

## 0. Before you start

- **Robot.** A TonyPi Pro with a Raspberry Pi 5, the Hiwonder controller board, 16 bus servos (IDs 1–16), a PWM head servo, an IMU, and the Hiwonder robot image. The image provides the `hiwonder` Python SDK and the `tonypi` / `joystick` system services. The SDK is **not** in this repository.
- **Cameras.** Two identical USB cameras. The head camera goes in USB port **0:2** and the leg camera in USB port **0:1**. The scripts open the cameras by port, so do not swap the cables.
- **Gamepad.** The Hiwonder USB gamepad receiver, plugged into the Pi.
- **Training PC.** Ubuntu x86_64 with an NVIDIA GPU. Training uses CUDA and bfloat16. You need about 6 GB for the dataset and about 20 GB more for the image cache.
- **Course.** Fixed, non-slip stairs. Mark the start, landing and finish. Keep lighting, start pose and head angle the same across all sessions.

Run every command block in the terminal it names (**PC** or **Pi**). Fix any error before you go to the next step.

> [!WARNING]
> The robot moves on its own in Section 11. Keep people and objects off the course. A spotter must stay beside the robot and be able to reach the power switch. Ctrl+C in the terminal is the software emergency stop.

## 1. Workstation setup (training PC)

**PC.** Install the system tools and Git LFS, then clone the repository with all large files:

```bash
sudo apt update
sudo apt install -y git git-lfs ffmpeg python3-venv python3-pip
git lfs install
git clone https://github.com/duc042103/TonyPI-ImitationLearning.git
cd TonyPI-ImitationLearning
git lfs pull
```

> [!NOTE]
> Expected result: `git lfs pull` downloads about 5.5 GB. Afterwards `ls -lh artifacts/staircmd_v1/` shows `staircmd_v1.onnx` and `staircmd_v1.pt` at about 44 MB each. If they are only ~130 bytes, they are still LFS pointer files: run `git lfs pull` again.

Check that the files are complete:

```bash
sha256sum -c data/staircmd_v1/SHA256SUMS --quiet && echo "Checksums OK"
```

> [!NOTE]
> Expected result: `Checksums OK`. Any line ending in `FAILED` means that file is corrupt or still a pointer.

Create a Python environment for training:

```bash
python3 -m venv ~/staircmd-venv
source ~/staircmd-venv/bin/activate
pip install --upgrade pip
pip install torch torchvision av numpy pandas pyarrow opencv-python onnx onnxruntime tensorboard matplotlib
```

The model starts from ImageNet ResNet18 weights. The code reads them from `~/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth`. Download them once:

```bash
python -c "import torchvision; torchvision.models.resnet18(weights='IMAGENET1K_V1')"
ls ~/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.is_bf16_supported())"
```

> [!NOTE]
> Expected result: the `ls` prints the file path, and the last line ends with `True True`. If CUDA is `False`, fix the NVIDIA driver before training.

Open a new terminal later? Run `source ~/staircmd-venv/bin/activate` and `cd` into the repository first.

## 2. Raspberry Pi setup

### 2.1 Log in to the Pi

Power on the robot and wait about 40 s. Connect the PC to the robot's Wi-Fi hotspot. The scripts print viewer links at `192.168.149.1`, the robot's hotspot address.

**PC:**

```bash
ssh pi@192.168.149.1
```

> [!NOTE]
> Expected result: the Pi shell prompt. If nothing happens within 30 s, check that the PC is on the robot's Wi-Fi.

### 2.2 Install packages and copy the code

**Pi.** The robot image already contains the Hiwonder SDK. Install the remaining packages and give your user access to the cameras and serial port:

```bash
sudo apt update
sudo apt install -y git git-lfs ffmpeg v4l-utils python3-pip python3-opencv python3-numpy python3-pandas python3-pygame
pip3 install "numpy<2" pandas "pyarrow<18" pygame onnxruntime
sudo usermod -aG video,dialout "$USER"
sudo reboot
```

After the reboot, log in again. Clone the repository **without** the 5 GB dataset, then download only the model:

```bash
git lfs install
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/duc042103/TonyPI-ImitationLearning.git ~/TonyPI-ImitationLearning
cd ~/TonyPI-ImitationLearning
git lfs pull --include="artifacts/staircmd_v1/*"
```

Copy the robot scripts into one folder. The deployment scripts import `record_newformat.py`, so it **must** be in the same folder:

```bash
mkdir -p ~/TonyPi/data_collection ~/cmd
cp ~/TonyPI-ImitationLearning/pi/*.py ~/TonyPi/data_collection/
cp ~/TonyPI-ImitationLearning/pc/staircmd/policy/pi_scripts/*.py ~/TonyPi/data_collection/
cp ~/TonyPI-ImitationLearning/artifacts/staircmd_v1/staircmd_v1.onnx \
   ~/TonyPI-ImitationLearning/artifacts/staircmd_v1/staircmd_v1.json ~/cmd/
ls ~/TonyPi/data_collection ~/cmd
```

> [!NOTE]
> Expected result: `~/TonyPi/data_collection` lists `record_newformat.py`, `check_dataset.py`, `deploy_joystick.py`, `deploy_v67_live.py`, `policy_runner.py`, `Joystick_policy.py` and the other Pi scripts. `~/cmd` lists `staircmd_v1.onnx` and `staircmd_v1.json` (about 44 MB and 276 bytes).

Use `pi/record_newformat.py`, not the copies under `pc/`: only the `pi/` version has the serial-read timeout that stops the sensor thread from freezing.

### 2.3 Check imports

```bash
python3 -c "import cv2, numpy, pandas, pygame, pyarrow, onnxruntime; print('Python packages OK')"
python3 -c "import hiwonder.ActionGroupControl; print('Hiwonder SDK OK')"
```

> [!NOTE]
> Expected result: `Python packages OK` and `Hiwonder SDK OK`. If the SDK import fails, the robot image is missing the vendor SDK; reinstall the approved TonyPi image.

## 3. Connect and check the hardware

Do this at the start of **every** session. The robot does not move in this section.

### 3.1 Stop the vendor services

Only one program may read the servo bus (`/dev/ttyAMA0`) at a time. **Pi:**

```bash
sudo systemctl stop tonypi joystick
systemctl is-active tonypi joystick
```

> [!NOTE]
> Expected result: two lines `inactive`. Restart them after the session with `sudo systemctl start tonypi joystick`.

### 3.2 Check the cameras

```bash
ls -l /dev/v4l/by-path/
v4l2-ctl --list-devices
```

> [!NOTE]
> Expected result: entries for `platform-xhci-hcd.0-usb-0:2:1.0-video-index0` (head) and `platform-xhci-hcd.0-usb-0:1:1.0-video-index0` (leg). If a port number differs, move the cable back to the right port. Otherwise edit the `'dev'` paths in `CAMERAS` at the top of `record_newformat.py`.

Both cameras record YUYV 640×480 at 15 fps. Do not raise them to 30 fps: two cameras on one USB 2.0 bus then drop to about 8 fps.

### 3.3 Check cameras, servos and the model together (dry run)

This loads StairCmd, reads both cameras and the servos, and prints what the model would do. The robot does **not** move.

```bash
cd ~/TonyPi/data_collection
python3 deploy_cmd_dryrun.py --model ~/cmd/staircmd_v1.onnx --seconds 30
```

> [!NOTE]
> Expected result: `[VIEW] Xem 2 camera: http://192.168.149.1:8080`, `[dry-run] Khong cu dong robot. Ctrl+C de thoat.`, the seven class names, then one line per second such as `[  3.0s] -> go_forward (...)`. Open the link in the PC browser: both images must be live and upright.

For a lower-level check, `diag_cmd_inputs.py` prints the mean brightness and a hash of each camera frame every second, so a frozen camera is easy to spot. It also prints the 16 servo values and the model prediction:

```bash
python3 diag_cmd_inputs.py --model ~/cmd/staircmd_v1.onnx --seconds 40
```

> [!NOTE]
> Expected result: the frame hashes change every second and the servo values are plausible (around 500–2500). All servos stuck at 500 means the servo bus is not being read: see Section 14.

## 4. Gamepad controls

Practise with these buttons before recording. They are the same in the recorder (Section 5) and in manual mode of the deployment script (Section 11).

| Button | Recorder (`record_newformat.py`) | Deployment (`deploy_joystick.py`) |
|---|---|---|
| START | Start recording (1 beep) / stop and save (2 beeps) | – |
| SELECT | While recording: discard this episode. While idle: delete the last episode | – |
| D-pad up / left stick up | `go_forward` (hold to keep walking) | Same |
| D-pad down / left stick down | `back_fast` (hold) | Same |
| D-pad left / right | `left_move` / `right_move` | Same |
| L2 / R2 | `turn_left_small_step` / `turn_right_small_step` | Same |
| X (SQUARE) | `climb_stairs`: step up one stair | Same |
| B (CIRCLE) | `down_floor`: step down | Same |
| L1 | `stand` | `stand`; in policy mode: stop the policy |
| Y / A | Raise / lower the head camera by 5° | – |
| MODE (button 12) | – | Toggle policy mode on/off |

The button numbers depend on the gamepad. The scripts detect SHANWAN pads automatically; other pads use the default map. To check what number each button sends:

```bash
python3 deploy_joystick.py --model ~/cmd/staircmd_v1.onnx --show-buttons
```

> [!NOTE]
> Expected result: `Tay cam: <name> | so nut: <N> | Ctrl+C de thoat`, then `Nut so <i>` for each press. Note the number of the MODE button; Section 11 uses it.

## 5. Record demonstrations

Complete Section 3 first. **Pi:**

```bash
cd ~/TonyPi/data_collection
python3 record_newformat.py --root /home/pi/tonypi_lerobot/stairs_session1 --task "climb the stairs"
```

Useful options: `--fps 15` (default), `--head-pitch 50` (default head tilt, and the value deployment uses), `--view-port 8080` (`0` turns off the browser viewer), `--servos 1-16` (default).

> [!NOTE]
> Expected result: `[CAM] observation.images.head: ... -> luu 640x480`, `[CAM] observation.images.leg: ... -> luu 480x640`, `Dau cui 50 do ...`, `San sang. START = ghi/dung, ...`, `Dataset ...: N episode, ...`, and `Toc do doc servo+IMU: X Hz (nen >= fps=15)`. If you see `!!! CANH BAO: khong doc duoc servo/IMU (0 Hz)`, press Ctrl+C: another process holds the servo bus (Section 14).

Record one episode:

1. Put the robot on the start mark in the standing pose.
2. Press **START** (1 beep).
3. Drive the course with the buttons from Section 4: approach, line up, climb (X), and stop at the finish.
4. Press **START** again to save (2 beeps), or **SELECT** to discard.
5. Reset the robot to the start and repeat.

Press Ctrl+C to quit, then run `sudo systemctl start tonypi joystick` to restore the vendor services.

Each frame stores the head image (640×480), the leg image (480×640, rotated), 16 servo positions, 6 IMU values, the running action group and a `busy` flag. Every button press is also written to `meta/events/episode_XXXXXX.jsonl`. The labeling step needs these event files.

**Driving rules** (they keep the demonstrations consistent):

- Use the same start pose, head angle (50°) and course direction in every episode.
- Wait for each action group to finish before pressing the next button.
- End every successful episode with the robot standing on the top stair. The labeler marks the frames after a final `climb_stairs` as `none` (stop).

Copy finished sessions to the PC for training. **PC:**

```bash
rsync -av pi@192.168.149.1:/home/pi/tonypi_lerobot/stairs_session1/ data/stairs_session1/
```

## 6. Validate the dataset

`check_dataset.py` reads the metadata, Parquet files and videos, prints warnings, and draws plots for each episode. It runs on the Pi or on the PC (`matplotlib` is required).

**PC** (or the same command on the Pi with the Pi path):

```bash
python pi/check_dataset.py --root data/stairs_session1
python pi/check_dataset.py --root data/stairs_session1 --episodes 0,2
```

> [!NOTE]
> Expected result: for each episode a block `=== Episode N ===` with the frame count, the real recording fps, a servo table, the mean IMU `|acc|`, the command sequence and the video frame counts. Lines starting with `[LOI]` (error) or `[CANH BAO]` (warning) need attention. Plots are saved to `<root>/check/`: `summary.png`, `episode_XXX.png` and frame grids per camera.

Check that:

- the recording fps is close to 15 and the video frame count matches the Parquet row count;
- both cameras show live, upright images;
- the servo values change while the robot moves (servo values stuck at 500 mean the servo bus was not read);
- the commands match what you did.

To review the episodes in the supplied dataset:

```bash
python pi/check_dataset.py --root data/staircmd_v1/dataset --episodes 0,40,70
```

> [!IMPORTANT]
> `data/staircmd_v1/dataset/meta/info.json` was copied from an earlier 40-episode version and still says 40 episodes / 36,086 frames. The real totals are **83 episodes and 99,014 frames**. Do not trust the totals in that file.

## 7. Labels

The supplied labels are ready to use. Re-run this section only if you record new data.

### 7.1 How labels are made

StairCmd learns **"which button will the operator press next?"**. `pc/staircmd/labeling/label_next.py` applies these rules to frames where the robot is idle (`busy = 0`):

- If the operator presses a command within the next `--window` seconds (default 3 s), the frame gets that command.
- After the last press of an episode, if that press was `climb_stairs` (the robot is on the top stair), the frame gets `none`.
- All other idle frames (long waits, resets) are dropped.

Frames where an action group is running (`busy = 1`) are never used.

### 7.2 Supplied label files

| File | Content |
|---|---|
| `data/staircmd_v1/labeling/samples_all_full.csv` | All labeled frames (33,405 rows) |
| `data/staircmd_v1/labeling/samples_thinned_used_for_training.csv` | Every 5th frame, used for training (10,267 rows) |
| `data/staircmd_v1/samples.csv` | Same as the thinned file; read by the cache builder |
| `data/staircmd_v1/labeling/end_scene_similarity_per_episode.json` | Similarity of each episode's last frame to the "finished" scene, used to place `none` labels |

Columns: `episode, frame_index, t, label, busy`.

### 7.3 Re-label new data

**PC:**

```bash
python pc/staircmd/labeling/label_next.py --root data/stairs_session1 --window 3.0 --out data/stairs_session1/labels_all.csv
```

> [!NOTE]
> Expected result: `samples <N> episodes <M>`, a count per label, and `none per episode: eps with none = <K>`.

Then keep every 5th frame per episode, as in the supplied training file, and save the result as `samples.csv` in the dataset root (the cache builder reads that name).

`tailfeat.py` and `relabel_staircmd.py` refine the `none` labels by comparing the last frames of each episode with the finished scene. Both have hard-coded paths at the top (`R = '/home/pai/Downloads/staircmd_train'`; `tailfeat.py` writes `tail.npz` to a temporary folder that `relabel_staircmd.py` reads from the current directory). Edit those paths before running them. `merge_staircmd.py` documents how the three recording rounds (v6, v7, v8) were merged into one dataset; the supplied dataset is already merged.

## 8. Build the training cache

The training scripts read a fixed folder, `/home/pai/Downloads/staircmd_train`. Create it and link the dataset into it, so the cache is written outside the repository. **PC**, from the repository root:

```bash
export STAIRCMD_ROOT=/home/pai/Downloads/staircmd_train
mkdir -p "$STAIRCMD_ROOT/cache"
for f in data videos meta samples.csv; do ln -sfn "$PWD/data/staircmd_v1/dataset/$f" "$STAIRCMD_ROOT/$f"; done
ls -l "$STAIRCMD_ROOT"
```

If your user is not `pai`, change the folder in the scripts once:

```bash
sed -i "s#/home/pai/Downloads#$HOME/Downloads#g" pc/staircmd/policy/training/*.py pc/staircmd/labeling/*.py
```

…and set `STAIRCMD_ROOT=$HOME/Downloads/staircmd_train` above.

Build the cache. It decodes only the labeled frames at full resolution into memory-mapped arrays (about 19 GB):

```bash
cd pc/staircmd/policy/training
python build_cache.py
```

> [!NOTE]
> Expected result: `samples 10267`, one `ep <N> done <count>` line per episode, then `done 10267`. The cache folder contains `imgs_head.npy`, `imgs_leg.npy`, `state.npy`, `label.npy`, `episode.npy`, `frame_index.npy` and `labels.json`. A line `WARN ep ... got k of n` means that video has fewer frames than expected: check that episode.

## 9. Train StairCmd

**PC**, in `pc/staircmd/policy/training`:

```bash
python train.py 2>&1 | tee train_run_new.log
```

> [!NOTE]
> Expected result: `train 8334 val 1933`, the class counts, then one line per epoch:
> `epoch 21/40 loss 0.268 val_acc 0.845 val_macro 0.849 (6.0 min) recall {...}`.
> At the end: `best val macro ... acc ...`, the confusion matrix and `per-class recall: {...}`.
> The checkpoint is `/home/pai/Downloads/staircmd_train/out/best.pt`.

**Settings** (in `train.py`, no command-line flags):

| Setting | Value |
|---|---|
| Epochs / batch | 40 / 32 (stops early after 35 min) |
| Optimizer | AdamW, learning rate 3e-4, weight decay 1e-4, OneCycle schedule (10 % warm-up) |
| Loss | Cross-entropy with class weights (capped at 10×) and label smoothing 0.05 |
| Augmentation | Brightness/contrast jitter, random shift up to ±12 px, Gaussian noise 0.05 on the normalised servo state |
| Precision | bfloat16 autocast on CUDA |
| Seed | 0 |
| Validation episodes | 35, 36, 37, 38, 39, 45, 49, 52, 53, 70, 74, 79, 81 |
| Checkpoint rule | Keep the epoch with the highest validation macro recall |

Keep the validation episodes unchanged when you compare a new run with the supplied log (`pc/staircmd/policy/training/train_run.log`). Training on the supplied data took about 11.5 minutes.

Optional: compare two checkpoints on the same validation set. Edit the two checkpoint paths in `cmp_models.py`, then run:

```bash
python cmp_models.py
```

> [!NOTE]
> Expected result: per-class recall for each checkpoint on all validation episodes, on the older episodes (35–53) and on the newest episodes (70, 74, 79, 81), with accuracy and macro recall for each group.

## 10. Export to ONNX

`export_staircmd.py` wraps the network with its normalisation, exports ONNX (opset 18), checks ONNX against PyTorch, and writes the JSON metadata. Set the output folder first; the script expects it to exist. **PC**, in `pc/staircmd/policy/training`:

```bash
mkdir -p ~/staircmd_export
sed -i "s#^OUT_DIR = .*#OUT_DIR = '$HOME/staircmd_export'#" export_staircmd.py
python export_staircmd.py
```

> [!NOTE]
> Expected result: `max |onnx - torch| random     = <small number, around 1e-4 or less>` and
> `saved .../staircmd_export/staircmd_v1.onnx classes ['none', 'go_forward', 'left_move', 'right_move', 'climb_stairs', 'turn_left_small_step', 'turn_right_small_step']`.

The export produces two files that belong together: `staircmd_v1.onnx` and `staircmd_v1.json`. The deployment script finds the JSON by replacing `.onnx` with `.json`, so always keep them side by side with the same base name. For a new model, rename both (for example `staircmd_v2.onnx` / `staircmd_v2.json`) and record the SHA-256 of each.

Copy a new model to the robot. **PC:**

```bash
scp ~/staircmd_export/staircmd_v1.onnx ~/staircmd_export/staircmd_v1.json pi@192.168.149.1:/home/pi/cmd/
```

## 11. Deploy on the robot

Complete Section 3 (services stopped, cameras and servos checked) before every run.

### 11.1 Start the policy script

**Pi:**

```bash
cd ~/TonyPi/data_collection
python3 deploy_joystick.py --model /home/pi/cmd/staircmd_v1.onnx
```

If MODE is not button 12 on your gamepad, add `--mode-button <number>` (from Section 4).

> [!NOTE]
> Expected result: the robot stands, `Dau cui 50 do (pulse ...)`, `[VIEW] http://192.168.149.1:8080`, then
> `San sang. THU CONG. Bam MODE (nut so 12) de chay POLICY, bam lai de dung. Ctrl+C = dung khan cap.` and `[LOG] /home/pi/cmd/joy_<date>_<time>.csv`.
> If you see `!!! Khong doc duoc IMU -> KHONG co phat hien nga.`, fall detection is off: stop and fix the IMU first.

### 11.2 Run a trial

1. The script starts in **manual mode**. Drive the robot to the start mark with the buttons from Section 4.
2. The spotter takes position beside the robot.
3. Press **MODE** (1 short beep): **policy mode**. The model now chooses and runs commands by itself. The gamepad is locked except MODE and L1.
4. Watch the terminal. Each prediction prints `-> <command> <prob>%`, and each executed command prints `=== CHAY <command> (lenh #N) ===` followed by the measured tilt.
5. Press **MODE** or **L1** (2 beeps) to stop the policy. The robot stands and returns to manual mode.
6. The policy also stops by itself (3 beeps) when the robot tilts more than 35° (a fall), or when the same command runs more than 12 times in a row.
7. **Ctrl+C** is the emergency stop: it stops the action group and stands the robot.

Every prediction is logged to `/home/pi/cmd/joy_<date>_<time>.csv` with the columns `t, mode, pred, conf, executed, tilt, p_none, ..., p_turn_right_small_step`. Keep this file for every trial.

After the session: `sudo systemctl start tonypi joystick`.

### 11.3 Safety gates and options

The defaults below are the tested configuration. Report any change as a separate configuration. Do not lower thresholds to work around a failure.

| Option | Default | Effect |
|---|---|---|
| `--allow` | `go_forward,left_move,right_move,turn_left_small_step,turn_right_small_step,climb_stairs` | Only these commands may run |
| `--min-prob` | 0.3 | Minimum probability to run a command |
| `--confirm` | 1 | Identical predictions in a row needed before a command runs |
| `--climb-prob` | 0.5 | Minimum probability for `climb_stairs` |
| `--climb-confirm` | 2 | `climb_stairs` must be predicted 2 times in a row |
| `--max-repeat` | 12 | Stop after the same command runs this many times in a row |
| `--fall-deg` | 35 | Stop when the IMU tilt from the start pose exceeds this |
| `--head-pitch` | 50 | Head tilt in degrees; must match recording |
| `--none-scale` | 1.0 | Multiplies the probability of `none` (1.0 = off) |
| `--period` / `--cooldown` | 0 / 0 | Extra wait between predictions / after a command (s) |
| `--log` | `/home/pi/cmd/joy_<time>.csv` | Prediction log |
| `--view-port` | 8080 | Camera viewer port (0 = off) |

### 11.4 Other ways to run the policy

| Script | Use |
|---|---|
| `Joystick_policy.py` | Replaces the vendor gamepad program. Manual control works as usual; MODE stops the `tonypi` service, loads the model (`POLICY_MODEL`, default `/home/pi/cmd/staircmd_v1.onnx`) through `policy_runner.py` and runs the policy. MODE or START stops it and restarts `tonypi`. Needs password-less `sudo` for `systemctl`. Run with `POLICY_MODEL=/home/pi/cmd/staircmd_v1.onnx MODE_BUTTON=12 python3 Joystick_policy.py`. |
| `deploy_cmd.py` | Step-by-step mode: observation only unless `--execute`; every command waits for Enter (`s` = skip, `q` = quit); limited to `--max-actions` (default 5). Use for the first supervised tests. Example: `python3 deploy_cmd.py --model ~/cmd/staircmd_v1.onnx --execute` |
| `deploy_v67_live.py` | Runner for the earlier v67 model, with stricter gates (`--climb-prob 0.9`, `--climb-confirm 3`). `deploy_joystick.py` imports its fall-detection helpers. Do not mix its settings with `deploy_joystick.py`. |

## 12. Policy architecture and execution

StairCmd is a classifier, not a joint controller. It chooses **which** pre-programmed Hiwonder action group to run; the action group moves the joints.

```text
 head camera (3×480×640) ──► ResNet18 ──► 512 ─┐
 leg camera  (3×640×480) ──► ResNet18 ──► 512 ─┼─► concat 1088 ─► Linear 256 ─► ReLU ─► Dropout 0.3 ─► Linear 7 ─► logits
 servo state (16)        ──► MLP 16→64→64 ─────┘
            (both cameras share one ResNet18)
```

| | Details |
|---|---|
| **Inputs** (ONNX) | `head` float32 (1, 3, 480, 640), `leg` float32 (1, 3, 640, 480): RGB 0–255; `state` float32 (1, 16): raw servo pulses. Image and state normalisation are inside the ONNX graph. |
| **Output** | `logits` (1, 7) in the class order of `staircmd_v1.json`: `none`, `go_forward`, `left_move`, `right_move`, `climb_stairs`, `turn_left_small_step`, `turn_right_small_step` |
| **Size** | About 11.5 million parameters, 44 MB |
| **Runtime** | ONNX Runtime on the Pi CPU |

**One control step on the robot:**

```text
read both cameras + 16 servos ─► StairCmd ─► softmax ─► gates (allow-list, probability, confirm)
      ▲                                                        │
      └── check IMU tilt ◄── run the Hiwonder action group ◄───┘
```

| Learned by StairCmd | Fixed rules / vendor code |
|---|---|
| Which command comes next | The joint motion of every command (Hiwonder action groups) |
| When to climb | Allow-list and probability thresholds |
| When to stop (`none`) | `climb_stairs` needs 2 confirmations and ≥ 0.5 probability |
| | Fall stop at 35° tilt; stop after 12 repeats of one command |

## 13. Results and reporting

### 13.1 Offline validation (StairCmd v1)

Dataset: 83 episodes, 99,014 frames, 15 fps, recorded in three rounds (v6: episodes 0–39, v7: 40–66, v8: 67–82). Training used 8,334 samples; validation used 1,933 samples from the 13 held-out episodes. Source: `pc/staircmd/policy/training/train_run.log`.

| Metric | Value |
|---|---|
| Validation accuracy | **0.845** |
| Validation macro recall | **0.849** (best epoch: 21 of 40) |

| Class | Recall |
|---|---|
| `none` | 1.000 |
| `go_forward` | 1.000 |
| `left_move` | 1.000 |
| `turn_left_small_step` | 0.860 |
| `turn_right_small_step` | 0.728 |
| `right_move` | 0.722 |
| `climb_stairs` | 0.634 |

Confusion matrix (rows = true, columns = predicted, same class order):

```text
none                   [184   0   0   0   0   0   0]
go_forward             [  0 158   0   0   0   0   0]
left_move              [  0   0 334   0   0   0   0]
right_move             [  0   0   2 205  48   0  29]
climb_stairs           [  0   6  17  18 135  11  26]
turn_left_small_step   [  0   0  33   3  30 416   2]
turn_right_small_step  [  0   5   7  30  33   0 201]
```

Most errors are between `climb_stairs`, `right_move` and `turn_right_small_step`: the positioning steps just before a climb look alike. These are offline results only. They do not show that the robot climbs the stairs.

### 13.2 Physical evaluation protocol

No physical trial results are included yet. The project's proposed protocol:

- 10 trials on the fixed course, 45 s limit per trial.
- **Success:** the robot reaches the finish within 45 s with no fall and no human help.
- **Target:** at least 8 of 10 successful trials.

### 13.3 What to report

- Success rate as *successful / total trials*, plus the median and range of completion time.
- Falls, emergency stops and interventions, with the stage where each failure happened.
- Model file and SHA-256 (`sha256sum /home/pi/cmd/staircmd_v1.onnx`), the exact `deploy_joystick.py` options, and the head pitch.
- The CSV log of every trial, including failed ones.

The report template is `docs/final_report.docx` (PDF: `docs/final_report.pdf`). Fill in the ten-trial table once trial data exists.

## 14. Troubleshooting

| Symptom | Fix |
|---|---|
| `Hay tat service truoc: sudo systemctl stop ...` | The vendor services are running. Run `sudo systemctl stop tonypi joystick` (if they do not stop: `sudo systemctl kill -s SIGKILL tonypi joystick`) and start again. |
| `!!! CANH BAO: khong doc duoc servo/IMU (0 Hz)`, or every servo reads 500 and the IMU reads 0 | Another process is reading `/dev/ttyAMA0`. Stop the vendor services and close any other robot script, then restart. |
| `Khong thay camera ...` / `Khong mo duoc camera ...` | Check `ls -l /dev/v4l/by-path/`. Head must be on port 0:2 and leg on port 0:1. Replug the cable or fix the `'dev'` paths in `record_newformat.py`. |
| One camera drops to about 8 fps | Keep both cameras at 15 fps (two YUYV streams share one USB 2.0 bus). |
| `ModuleNotFoundError: record_newformat` or `deploy_v67_live` | Copy `pi/*.py` and `pc/staircmd/policy/pi_scripts/*.py` into the same folder (Section 2.2). |
| `FileNotFoundError` for `staircmd_v1.json` | Put the JSON next to the ONNX file with the same base name. |
| ONNX or `.pt` file is only ~130 bytes / `InvalidProtobuf` | It is a Git LFS pointer. Run `git lfs pull` (on the Pi: `git lfs pull --include="artifacts/staircmd_v1/*"`). |
| Pressing MODE does nothing | Run `deploy_joystick.py --model ... --show-buttons`, find the MODE number, and pass `--mode-button <number>`. The script also prints `(nut so N chua gan. Neu day la MODE: --mode-button N)` for unknown buttons. |
| `Lenh khong co trong model: [...]` | A name in `--allow` is not one of the seven classes. Use only class names from `staircmd_v1.json`. |
| `!!! Khong doc duoc IMU -> KHONG co phat hien nga.` | The IMU did not answer at start-up, so there is no fall stop. Do not run the policy; fix the servo bus as above. |
| `!!! POLICY TU DUNG: FALL: robot lech <N> do` | The tilt exceeded `--fall-deg`. Inspect the robot before continuing. |
| `!!! POLICY TU DUNG: chay <cmd> qua 12 lan lien tiep` | The model repeated one command (often stuck in front of a stair). Reposition in manual mode; do not raise `--max-repeat`. |
| `FileNotFoundError: .../resnet18-f37072fd.pth` | Download the ResNet18 weights (Section 1). |
| `FileNotFoundError: /home/pai/Downloads/...` | Create the training folder (Section 8) or change the paths with the `sed` command in Section 8. |
| Export fails with a missing folder | Create the output folder and set `OUT_DIR` in `export_staircmd.py` (Section 10). |
| `CUDA available: False` / bfloat16 errors | Training requires an NVIDIA GPU with bfloat16 support and a working driver. |
| A tool reports 40 episodes / 36,086 frames | `meta/info.json` is stale (Section 6). The real totals are 83 episodes / 99,014 frames. |

## 15. Repository structure

The repository is organized into five top-level folders; each has its own `README.md`.

| Path | Content |
|---|---|
| `source_code/` | **All source code** (see [`source_code/README.md`](source_code/README.md)) |
| `source_code/pi/` | Raspberry Pi scripts: recorder `record_newformat.py` (use this version), `check_dataset.py`, `deploy_cmd.py`, `deploy_cmd_dryrun.py`, `diag_cmd_inputs.py` |
| `source_code/pc/staircmd/labeling/` | Label generation: `label_next.py`, `tailfeat.py`, `relabel_staircmd.py`, `merge_staircmd.py` |
| `source_code/pc/staircmd/policy/training/` | `build_cache.py`, `train_cmd_full.py`, `train.py`, `cmp_models.py`, `export_staircmd.py`, `train_run.log` |
| `source_code/pc/staircmd/policy/pi_scripts/` | Robot runtime: `deploy_joystick.py`, `policy_runner.py`, `Joystick_policy.py`, `deploy_v67_live.py` |
| `source_code/pc/` (other files) | Earlier experiments: ACT policy (`train_tonypi_act.py`, `export_act_onnx.py`), smaller classifiers, plotting |
| `source_code/pc/tonypi_project/` | Earlier copies of the Pi tools, plus `view_2cams.py`, `calib_camera.py`, `replay.py`, `replay_cmd.py`, `train_act.py` |
| `source_code/new_policy/` | Experiment: command history instead of servo state as input |
| `source_code/tools/` | Report and slide builders, command plots |
| `source_code/configs/pipeline.template.yaml` | Template for recording the exact configuration of a run |
| `source_code/code_guide_staircmd.md` | How the recorder, labeling, training/export and deployment scripts fit together |
| `dataset/` | **Recorded demonstrations** (see [`dataset/README.md`](dataset/README.md)) |
| `dataset/staircmd_v1/dataset/` | LeRobot v3.0 dataset: 83 Parquet files, 166 MP4 videos, `meta/events/` (Git LFS) |
| `dataset/staircmd_v1/labeling/` | Label files and end-scene similarity scores |
| `dataset/staircmd_v1/SHA256SUMS` | Checksums of the dataset and model files |
| `policy/` | **Trained policy and exports** (see [`policy/README.md`](policy/README.md)) |
| `policy/staircmd_v1/` | StairCmd v1: `staircmd_v1.onnx`, `staircmd_v1.json`, `staircmd_v1.pt` (Git LFS) |
| `policy/staircmd_manual.md` | StairCmd data, training and supervised Pi deployment manual |
| `report/` | **Reports & docs**: final report (docx/pdf), presentation, operation manual, preparation checklist (see [`report/README.md`](report/README.md)) |
| `video/` | **Demonstration video** (Git LFS) |
| `requirements-pi.txt` | Pi Python packages |

> Note: the step-by-step command blocks earlier in this README still use the pre-reorganization paths (e.g. `pc/`, `pi/`, `artifacts/staircmd_v1/`, `data/staircmd_v1/`). Prepend the new top-level folder (`source_code/`, `policy/`, `dataset/`) when running them.

## 16. Authors and license

Tran Buu Thach Nguyen · Anh Duc Pham · Hung Le Nguyen

No license has been chosen yet. Add the project team's license and third-party notices before public release, and confirm that robot images and videos may be shared. This is not an official Hiwonder package; the Hiwonder SDK and action groups belong to Hiwonder.

StairCmd v1 was previously called "v678" (after the v6, v7 and v8 recording rounds).
