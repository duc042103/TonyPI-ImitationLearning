# TonyPi Pro Stair Task

Code and reporting files for collecting demonstrations, preparing training data, training a robot policy, and running supervised trials on TonyPi Pro.

> **v678 release bundle:** source code, labels, validation evidence, the complete 83-episode dataset, and the selected ONNX/PyTorch models are included. MP4, Parquet, ONNX, and PT binaries use Git LFS; install Git LFS before cloning or pulling.

## Repository map

```text
pc/                  Workstation-side tools, including the final v678 policy pipeline
pc/tonypi_project/   Workstation mirror of robot-side collection and deployment utilities
pi/                  Raspberry Pi data collection, dataset checks and deployment tools
new_policy/          Experimental policy that uses recent command history
tools/               Dataset and command plotting utilities
docs/                Report, presentation, existing operation manual and v678 policy manual
configs/             Reproduction configuration template
data/v678/           v678 labels, metadata, and complete dataset (large files via Git LFS)
artifacts/v678/      v678 ONNX input metadata and ONNX/PyTorch models (Git LFS)
media/               Demo video
requirements-pi.txt  Raspberry Pi Python runtime packages
```

## Hardware and software connections

```mermaid
flowchart LR
  subgraph Robot[Physical robot]
    Head[Head camera\nUSB port 0:2]
    Leg[Leg camera\nUSB port 0:1]
    Servo[Bus servos]
    IMU[IMU]
    Board[Hiwonder controller board]
    Servo <--> Board
    IMU --> Board
  end
  subgraph Pi[Raspberry Pi 5 · Ubuntu]
    V4L[V4L2 / OpenCV camera input]
    SDK[Robot board SDK\nserial /dev/ttyAMA0]
    Record[Python recorder / deployer]
    Head -->|USB| V4L
    Leg -->|USB| V4L
    Board <-->|UART / board SDK| SDK
    V4L --> Record
    SDK --> Record
  end
  Dataset[(Dataset\nParquet + MP4)]
  Workstation[Training workstation\nvalidation → training → export]
  Model[(Model + JSON metadata)]
  Laptop[Operator laptop\nviewer :8080]
  Record --> Dataset
  Dataset --> Workstation
  Workstation --> Model
  Model --> Record
  Laptop <-->|same Wi-Fi / LAN| Pi
```

The camera device paths in `pi/record_newformat.py` are tied to physical USB ports 0:2 and 0:1. The source reads servo state and IMU data through the controller SDK; it warns about a competing reader on `/dev/ttyAMA0`. Use the TonyPi Pro wiring instructions for exact harness and power details.

## Ubuntu setup on Raspberry Pi 5

The deployment environment assumes Ubuntu 64-bit ARM. Install OS packages first, then create a virtual environment that can see Ubuntu's OpenCV and the robot vendor SDK:

```bash
sudo apt update
sudo apt install -y git python3 python3-venv python3-pip python3-dev \
  build-essential ffmpeg v4l-utils python3-opencv python3-numpy \
  python3-pandas python3-pygame
sudo usermod -aG video,dialout "$USER"
sudo reboot
```

After reboot, clone the public repository and run:

```bash
git lfs install
git clone https://github.com/duc042103/tonypi-stair-climbing.git ~/tonypi-stair-climbing
cd ~/tonypi-stair-climbing
git lfs pull
cd ~/tonypi-stair-climbing
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-pi.txt
```

The Pi code imports `hiwonder.ActionGroupControl`; the vendor SDK is not part of this repository and must be available from the approved TonyPi robot image. See [`docs/operation_manual.pptx`](docs/operation_manual.pptx) for the project setup and [`docs/policy_v678_manual.md`](docs/policy_v678_manual.md) for the final v678 policy procedure. Ubuntu provides `python3-opencv` for ARM64, and ONNX Runtime lists the CPU package for Linux ARM64; check the installed Ubuntu/Python versions before finalizing a frozen environment.

Check camera device mapping and Python imports before running hardware scripts:

```bash
uname -m
ls -l /dev/v4l/by-path/
v4l2-ctl --list-devices
python -c "import cv2, numpy, pandas, pygame, pyarrow, onnxruntime"
python -c "import hiwonder.ActionGroupControl"
```

If the model viewer is used, connect the operator laptop to the same Wi-Fi/LAN as the Pi and open the URL printed by the script (port 8080 by default). The current source prints `http://192.168.149.1:8080`; use the runtime's printed address.

## Six-step workflow

1. Define the stair course, task directions, start/finish markers and pass criteria.
2. Prepare the robot, cameras, IMU, servo bus, stair rig and safety controls.
3. Collect teleoperated demonstrations with synchronized observations and action labels.
4. Validate episode boundaries, timestamps, sensor ranges, camera streams and action tracking.
5. Train candidate policies, compare held-out results and record the selected checkpoint.
6. Deploy in supervised trials, log every attempt and summarize outcomes.

## Final v678 command policy

The supplied final bundle describes a LeRobot v3 dataset with **83 episodes and 99,014 frames**. The command classifier was trained from 10,267 selected samples and predicts seven classes: `none`, `go_forward`, `left_move`, `right_move`, `climb_stairs`, `turn_left_small_step`, and `turn_right_small_step`.

The supplied training log reports validation accuracy **0.845** and macro recall **0.849**. Validation used episodes 35–39, 45, 49, 52, 53, 70, 74, 79, and 81. Recall is weaker for `climb_stairs` (0.634), `right_move` (0.722), and `turn_right_small_step` (0.728). These are offline validation results, not physical stair trial results.

Scripts and labels are in `pc/final_v678/`, the full dataset is under `data/v678/dataset_v678/`, and the ONNX input/class metadata plus ONNX and PyTorch model files are under `artifacts/v678/`. Large media, Parquet, and model files are stored as Git LFS objects. The source `dataset_v678/meta/info.json` still reports the earlier 40-episode v6 totals; use the v678 figures above and the release-specific audit, not those stale totals. See `data/v678/SHA256SUMS` for dataset and model checksums.

Use the [v678 policy manual](docs/policy_v678_manual.md) for workstation reproduction and supervised Raspberry Pi operation.

## Reproduction

### 1. Choose the matching runtime

Training and analysis scripts run on a workstation; collection and robot deployment run on the Raspberry Pi. Use the environment and hardware configuration that matches the selected script. The source bundle does not contain a pinned dependency lockfile, so record the actual Python, operating system, CUDA/CPU runtime and package versions in `configs/pipeline.template.yaml` before reporting a reproducible run.

### 2. Provide the dataset

Place or link the approved dataset under `data/`. Do not mix train and validation episodes. The recording utilities describe a frame-aligned dataset with camera observations, servo state, IMU values, actions, command labels and episode metadata. Confirm the final schema with the dataset validator before training.

### 3. Inspect and validate

Use the dataset-checking utilities under `pi/` or `pc/tonypi_project/` for the format they support. Use replay and plotting utilities to review camera/action timing and episode quality. Preserve the validator output with the dataset version.

### 4. Train and preserve the run

Select a training entry point under `pc/` or `new_policy/` after checking its `--help` output and source-level defaults. Store the exact command, configuration, seed, environment, run logs and checkpoint under `artifacts/` or an approved external storage location. Do not assume scripts with similar names use interchangeable inputs.

### 5. Deploy cautiously

Use the Pi-side deployment script that matches the selected model format. The command-class deployment utility is observation-only unless its explicit execution flag is provided. Its source includes an action allowlist, repeated-prediction and confidence gates, operator confirmation, an action limit and cooldown. Verify those settings in the exact deployed revision; do not bypass them to troubleshoot a fault. Run the procedure in `docs/operation_manual.pptx` with a spotter and confirmed stop method.

## Safety

- Keep the robot supervised and the route clear during physical trials.
- Confirm the hardware emergency stop and safe recovery procedure with the robot owner before enabling movement.
- Start in observation-only mode and check both cameras and live state first.
- Stop on a fall, unstable motion, sensor loss, camera freeze, unexpected command or person entering the test area.
- Record robot, model and configuration versions for every physical trial.

## Project outputs

- `docs/final_report.pdf` — six-step report, results and individual contributions (up to 10 pages).
- `docs/project_presentation.pptx` — project presentation.
- `docs/operation_manual.pptx` — supervised operation instructions.
- `media/demo_tonyPI.mp4` — demonstration video.
- `data/README.md` — v678 dataset contents, Git LFS and checksums.
- `artifacts/README.md` — v678 checkpoint and model storage requirements.
- `docs/policy_v678_manual.md` — v678 data, training and supervised Pi deployment procedure.

## Remaining evaluation evidence

The v678 offline training metrics and selected class recalls are included above and in `pc/final_v678/policy/training/train_run.log`. The supplied bundle does not include a physical trial log, so no real-robot success rate is claimed. The editable report is `docs/final_report.docx`; update it and the PDF when verified trial evidence is available. The manuals and slide decks are included under `docs/`.

## Authors

Tran Buu Thach Nguyen · Anh Duc Pham · Hung Le Nguyen

## License and attribution

Add the project team's approved license and third-party notices before public release. Confirm whether the demo video and robot imagery may be shared publicly.

## Preparation and code references

- [`docs/preparation_checklist.md`](docs/preparation_checklist.md) — local Ubuntu workstation, TonyPi/Pi, joystick, stair course, model, and safety readiness.
- [`docs/code_guide_v678.md`](docs/code_guide_v678.md) — how the recorder, v678 labeling, training/export, and Pi deployment scripts fit together.
- [`docs/slide_redesign_prompt.md`](docs/slide_redesign_prompt.md) — a reusable prompt to redesign the operation manual and project presentation with stable typography and more diagrams.
- [`docs/final_report.docx`](docs/final_report.docx) — editable report source; physical trial outcomes are still pending.
