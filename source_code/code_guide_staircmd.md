# TonyPi StairCmd Code Guide

This guide explains how the recording, labeling, training, export, and deployment components fit together. The latest StairCmd v1 labeling and model pipeline is under `pc/staircmd/`. The hardware recorder used with the robot is `pi/record_newformat.py`.

## End-to-end flow

`pi/record_newformat.py` records video, sensor state, and events → `data/staircmd_v1/labeling/` creates command labels → `pc/staircmd/policy/training/build_cache.py` prepares the training cache → `train_cmd_full.py` defines the classifier and `train.py` trains it → `export_staircmd.py` exports ONNX and its JSON metadata → `pc/staircmd/policy/pi_scripts/deploy_joystick.py` runs the policy on the robot.

## Recording: LeRobot v3

`pi/record_newformat.py` is the Raspberry Pi recorder for the LeRobot v3.0 dataset. Each frame records head and leg camera images, 16 servo channels, six IMU values, action group, timestamp, and frame/episode/task indices. Camera video is stored alongside the Parquet tables. Request and action-end events are stored under `meta/events/` for later labeling.

The controller notes in the source describe these controls: START begins/stops and saves an episode; SELECT cancels the current episode (or deletes the last episode when idle); X requests an upward step; B requests a downward step; L1 returns to a standing pose; the D-pad controls forward/backward/lateral movement; L2/R2 turn; and Y/A change the head camera angle. Confirm the actual mapping on the target controller before recording.

The recorder requires cameras on the expected USB paths, the Hiwonder SDK, OpenCV, NumPy, pandas, PyArrow, and ffmpeg. Only one process at a time should read `/dev/ttyAMA0`. Check both cameras and the robot state before creating an episode.

## Labeling (StairCmd v1)

- `data/staircmd_v1/labeling/label_next.py` reads Parquet and event data. For frames where `busy=0`, it assigns the next requested command when that command arrives within a three-second window.
- `relabel_staircmd.py` and `merge_staircmd.py` revise and merge labels across the v6/v7/v8 dataset versions.
- `tailfeat.py` extracts features used by the labeling rules.
- `end_scene_similarity_per_episode.json` records final-scene similarity used to constrain `none` labels.

The StairCmd v1 dataset contains 83 episodes and 99,014 frames. The full labeled table contains 33,509 samples; 10,267 samples were selected for training. `data/staircmd_v1/dataset/meta/info.json` was carried over from v6 and still reports 40 episodes/36,086 frames. Do not use those stale totals for StairCmd v1. Validate the dataset and checksum manifest before rebuilding.

## Training and checkpoint selection

- `build_cache.py` reads the dataset and labels, then creates head/leg image, state, label, and episode arrays for training.
- `train_cmd_full.py` defines the classifier with two image inputs and a 16-value state input, and seven command outputs. It also handles image resizing and normalization.
- `train.py` trains for 40 epochs with batch size 32, AdamW, and a learning-rate schedule. It assumes CUDA and bfloat16 autocasting. Cache and output paths are hard-coded under `/home/pai/Downloads/staircmd_train`; update these paths and confirm the GPU/runtime before using a different workstation.
- Validation uses episodes 35–39, 45, 49, 52, 53, 70, 74, 79, and 81. Keep this split unchanged when comparing against the supplied log.
- `cmp_models.py` compares the earlier v67 checkpoint with StairCmd v1 on the validation set.

The supplied log reports accuracy 0.845 and macro recall 0.849. Per-class recall is: `none` 1.000, `go_forward` 1.000, `left_move` 1.000, `right_move` 0.722, `climb_stairs` 0.634, `turn_left_small_step` 0.860, and `turn_right_small_step` 0.728. These are offline results; no physical robot trial results were supplied.

## Export and deployment

`export_staircmd.py` loads a checkpoint, preserves its normalization statistics, and exports ONNX inputs `head`, `leg`, and `state`, with `logits` as output. It also creates a JSON file describing the class order and image dimensions. Keep these files from the same export together:

- `artifacts/staircmd_v1/staircmd_v1.onnx`
- `artifacts/staircmd_v1/staircmd_v1.json`

`deploy_joystick.py` is the joystick-controlled policy entry point. The robot starts in manual mode. MODE toggles policy mode; L1 also returns to manual mode. The policy reads both cameras and robot state, then applies an allowlist, confidence thresholds, a separate confirmation for `climb_stairs`, a repeat limit, and an IMU tilt check. Prediction and executed-command logs are written to CSV. Source defaults include `min-prob=0.3`, `climb-prob=0.5`, `climb-confirm=2`, `max-repeat=12`, `fall-deg=35`, and a 50-degree head angle; verify the exact deployed revision and arguments on the robot.

`deploy_v67_live.py` is a separate live/diagnostic runner with different gates. Do not mix its settings with `deploy_joystick.py`. `policy_runner.py` lazy-loads the policy and is called by `Joystick_policy.py` when MODE is pressed. The compatible hardware modules (`record_newformat.py`, `deploy_v67_live.py`, and `deploy_joystick.py`) must all be available on the Python import path.

Safe sequence: verify imports, model, cameras, and sensors → confirm controller mapping → observe with the robot secured → only then perform supervised motion tests with a spotter and a physical stop. Stop immediately if a sensor or camera fails, the robot falls or becomes unstable, or a person enters the test area.

## Key files

| Purpose | Path |
| --- | --- |
| Raspberry Pi recorder | `pi/record_newformat.py` |
| Label generation | `data/staircmd_v1/labeling/*.py` |
| Cache and training | `pc/staircmd/policy/training/` |
| Raspberry Pi deployment | `pc/staircmd/policy/pi_scripts/` |
| Class order and model dimensions | `artifacts/staircmd_v1/staircmd_v1.json` |
| Training log | `pc/staircmd/policy/training/train_run.log` |
| Complete StairCmd v1 dataset | `data/staircmd_v1/dataset/` |

Paths, controller mappings, and safety gates may differ across robot images. Confirm the exact files copied to the Pi; source notes do not replace hardware checks.
