# StairCmd command policy: reproduction and operation manual

**Authors:** Tran Buu Thach Nguyen · Anh Duc Pham · Hung Le Nguyen

## What this policy does

The StairCmd v1 classifier reads the head and leg RGB cameras plus 16 servo-state values, then chooses one of seven command labels. The model input sizes are head 480×640 and leg 640×480. Class order is defined in `artifacts/staircmd_v1/staircmd_v1.json`; keep that JSON beside the matching ONNX model.

The supplied validation log reports accuracy 0.845 and macro recall 0.849 on held-out episodes. Recall is lower for stair climbing (0.634), right movement (0.722), and small right turn (0.728). These figures describe the offline validation split only. No physical success rate was provided.

## Dataset and workstation training

The source bundle identifies the StairCmd v1 dataset as 83 episodes and 99,014 frames. It contains 10,267 training samples and 33,509 labeled samples. The complete dataset is included at `data/staircmd_v1/dataset/` (83 Parquet files and 166 camera videos) using Git LFS. Install Git LFS and run `git lfs pull` before rebuilding.

1. Inspect `data/staircmd_v1/README.md` (repository `data/README.md`) for the stale v6 metadata warning. Do not use the 40-episode count in the carried-over `meta/info.json` as the StairCmd v1 total.
2. Use the scripts in `pc/staircmd/labeling/` to regenerate or revise labels only after confirming their paths and event schema match the dataset copy.
3. Use `pc/staircmd/policy/training/` for cache building, training, comparison, and ONNX export. Several scripts contain environment-specific paths and GPU assumptions. Review and set those paths and dependencies for the workstation before running.
4. Preserve the dataset version, episode split, exact command, environment, logs, selected checkpoint, ONNX export, matching JSON, and checksums with the run. Keep the supplied validation split (episodes 35–39, 45, 49, 52, 53, 70, 74, 79, 81) unchanged when comparing against the reported metrics.

## Raspberry Pi preparation

The runtime scripts are in `pc/staircmd/policy/pi_scripts/`. They require the TonyPi vendor `hiwonder` SDK, working head and leg cameras, servo/IMU access, a supported `pygame` controller, OpenCV, NumPy, and ONNX Runtime for the Pi's OS and CPU architecture. The repository includes the ONNX model at `artifacts/staircmd_v1/staircmd_v1.onnx` and matching metadata JSON. Download Git LFS objects before copying them to the Pi. The vendor SDK is not part of this repository and must be installed from the approved TonyPi robot image.

1. Install the vendor SDK and compatible runtime packages using the robot's supported software image. Confirm both camera devices, servo/IMU reads, joystick input, and model loading before allowing a policy action.
2. Copy the complete `policy/pi_scripts` folder to one directory on the Pi so its Python imports resolve. Place the StairCmd v1 ONNX file and its matching JSON together in an accessible model directory.
3. Keep people clear of the course. Secure the robot and use a spotter who can reach the physical stop. Check battery, stairs, camera view, servo state, and IMU state. Do not run with a sensor failure, a blocked route, or an unstable robot.
4. First use `deploy_joystick.py --show-buttons` to verify controller button indices; this exits after displaying the mapping and does not start the policy.
5. Start the supervised controller script with the model path, for example:

```bash
python3 deploy_joystick.py --model /home/pi/cmd/staircmd_v1.onnx
```

The script starts in manual joystick mode. The MODE button toggles policy mode; MODE again or L1 returns to manual mode. Ctrl+C exits. The script logs predictions and executed commands to a CSV. Check the actual command-line defaults in the deployed revision before use.

## Stop and recover

Stop immediately with Ctrl+C or the controller's policy-off control if the robot moves unexpectedly, loses camera or sensor data, falls, or approaches a person or the edge of the course. Use the robot's physical stop and the approved recovery procedure if software controls do not respond. Do not restart until the cause is understood and the robot, cameras, sensors, and course have been checked again.

Do not increase command repetition or lower confidence thresholds to work around a failure. The supplied source has defaults and safeguards, but those do not replace a spotter, physical stop, or supervised low-risk trial.
