# v678 policy artifacts

The selected ONNX model (`v678/cmd_v678_tonypi.onnx`, about 45.9 MB) and PyTorch checkpoint (`v678/best_v678.pt`, about 45.9 MB) are included and stored with Git LFS. Their matching input/class metadata is `v678/cmd_v678_tonypi.json`. Install Git LFS and run `git lfs pull` before deployment. Verify the ONNX model and metadata belong to the same export.

The supplied run log is in `pc/final_v678/policy/training/train_run.log`. Offline validation reports accuracy 0.845 and macro recall 0.849. These offline metrics are not evidence of successful physical stair climbing. Dataset and model SHA-256 checksums are in `data/v678/SHA256SUMS`.
