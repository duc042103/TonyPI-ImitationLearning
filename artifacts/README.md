# StairCmd v1 model artifacts

The selected ONNX model (`staircmd_v1/staircmd_v1.onnx`, about 45.9 MB) and PyTorch checkpoint (`staircmd_v1/staircmd_v1.pt`, about 45.9 MB) are included and stored with Git LFS. Their matching input/class metadata is `staircmd_v1/staircmd_v1.json`. Install Git LFS and run `git lfs pull` before deployment. Verify the ONNX model and metadata belong to the same export.

The supplied run log is in `pc/staircmd/policy/training/train_run.log`. Offline validation reports accuracy 0.845 and macro recall 0.849. These offline metrics are not evidence of successful physical stair climbing. Dataset and model SHA-256 checksums are in `data/staircmd_v1/SHA256SUMS`.
