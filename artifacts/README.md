# v678 policy artifacts

The supplied run log is available at `pc/final_v678/policy/training/train_run.log`; the class order and camera dimensions are recorded in `artifacts/v678/cmd_v678_tonypi.json`.

The ONNX model (about 45.9 MB) and PyTorch checkpoint (about 45.9 MB) are not included in this Git update. Put the matching binary artifacts in an approved release or artifact store and add stable links plus SHA-256 checksums here. Keep the ONNX file and its JSON metadata together and verify they belong to the same v678 export before deployment.

Offline validation in the supplied log: accuracy 0.845, macro recall 0.849. This is not evidence of successful physical stair climbing.
