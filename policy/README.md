# policy

Policy đã train (StairCmd v1) và bản export để chạy trên robot.

| File | Chức năng |
|------|-----------|
| `staircmd_v1/staircmd_v1.pt` | Checkpoint PyTorch — policy tốt nhất sau train. |
| `staircmd_v1/staircmd_v1.onnx` | Bản export ONNX để inference trên robot Pi. |
| `staircmd_v1/staircmd_v1.json` | Metadata/cấu hình đi kèm ONNX (input/output, chuẩn hoá, danh sách command). |
| `staircmd_manual.md` | Hướng dẫn train/export/nạp/chạy policy StairCmd. |

> Train → `.pt` (các script `train*` trong `source_code/`), export → `.onnx` (`export_staircmd.py`), deploy → `source_code/pi/deploy_cmd.py`. File `.pt`/`.onnx` lưu bằng **Git LFS**.
