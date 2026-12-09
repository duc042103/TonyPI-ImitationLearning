# TonyPi Stair-Climbing Preparation Checklist

Use this checklist before recording data, training, or running a policy. Training is performed on an Ubuntu workstation; data collection and robot deployment are performed on the TonyPi Raspberry Pi. Record the versions used for every session.

## Ubuntu training workstation

- [ ] Ubuntu x86_64 and a CUDA-capable GPU compatible with PyTorch in `pc/staircmd/policy/training/train.py`; the script uses CUDA and bfloat16.
- [ ] Enough free disk space for the StairCmd v1 dataset (about 5.4 GB raw) and image cache/training outputs; the cache may be larger than the raw dataset.
- [ ] Python and packages compatible with the source: PyTorch/torchvision, NumPy, pandas, PyArrow, OpenCV, ffmpeg, and ONNX Runtime for export/comparison.
- [ ] Git and Git LFS installed; after cloning the repository, run `git lfs pull` to retrieve video, Parquet, and model files.
- [ ] Correct dataset version selected; record checksums, episode split, and run logs.
- [ ] Update hard-coded `/home/pai/Downloads/staircmd_train` paths if using a different machine or directory.
- [ ] Use validation episodes 35–39, 45, 49, 52, 53, 70, 74, 79, and 81 when comparing with the StairCmd v1 log.

## TonyPi robot and Raspberry Pi

- [ ] TonyPi Pro with Pi 5 running Ubuntu 64-bit ARM and the Hiwonder vendor SDK from the approved robot image.
- [ ] Robot and Pi power supplies/batteries are charged; wiring and controller board are checked; servo calibration and standing pose are understood.
- [ ] Head and leg cameras are secure and use the expected USB mapping (0:2 and 0:1); `/dev/v4l/by-path/` matches the recorder and both images have the correct orientation.
- [ ] The board SDK can read servos and IMU through `/dev/ttyAMA0`; no other service is holding the serial stream.
- [ ] The joystick is recognized; run `deploy_joystick.py --show-buttons` to confirm MODE/L1 and the other button mappings.
- [ ] OpenCV, NumPy, pygame, and ONNX Runtime are compatible with the OS/CPU; verify imports before enabling the robot.
- [ ] `staircmd_v1.onnx` and the same-export JSON are in the same directory; the `.pt` checkpoint is only needed on the training machine.
- [ ] Deployment scripts and imported modules (`record_newformat.py`, `deploy_v67_live.py`) come from the same revision.

## Course and physical safety

- [ ] Stairs/obstacles are secured and non-slip; mark the start, landing, finish, and travel direction.
- [ ] Record the start pose, head pitch, course direction, and reset procedure; keep them consistent between trials.
- [ ] Keep people and loose objects out of the route; secure the robot during checks; assign a spotter to stay beside the robot.
- [ ] Know the physical stop, stop word, battery disconnect location, and recovery procedure; do not rely only on Ctrl+C.
- [ ] Begin with camera/sensor checks and observation mode; enable motion only when the spotter and stop method are ready.
- [ ] Stop immediately if the robot falls, a sensor/video stream fails, servo state is abnormal, movement is unexpected, or a person enters the route.

## Controller, model, and trial records

- [ ] MODE and L1 have been checked; the controller starts in manual mode.
- [ ] Review the allowlist, probability threshold, climb confirmation, maximum repeats, and fall threshold in the exact deployed file.
- [ ] CSV log path is writable and has enough space; record trial ID, model hash, robot/configuration, time, outcome, fall, intervention, and failure stage.
- [ ] The 10-trial / 45-second timeout / 8-of-10 target is a proposed protocol, not a measured result.
- [ ] After every trial, stop and inspect the robot before resetting; retain failed-trial logs.

## Items to verify

The StairCmd v1 dataset contains 83 episodes and 99,014 frames. `data/staircmd_v1/dataset/meta/info.json` still reports the old v6 totals (40 episodes, 36,086 frames). The dataset records 16 servo-state channels, while the report's platform description mentions 17 degrees of freedom. Confirm the hardware channel mapping before finalizing the report.
