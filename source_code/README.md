# source_code

Toàn bộ mã nguồn của dự án. Tài liệu chi tiết về cách các script khớp nhau: [`code_guide_staircmd.md`](code_guide_staircmd.md).

> Chức năng mô tả theo tên & vai trò trong pipeline. Phần lớn script chạy `python <file>.py --help` để xem tham số.

## `pc/` — chạy trên máy tính (record, xử lý dữ liệu, train, export)
| Nhóm | File | Chức năng |
|------|------|-----------|
| Ghi/kiểm tra | `record_newformat.py`, `tonypi_project/record_dataset.py`, `tonypi_project/record_newformat.py` | Ghi demonstration (ảnh 2 cam + servo/command). |
| | `tonypi_project/view_2cams.py`, `tonypi_project/calib_camera.py` | Xem/căn chỉnh 2 camera. |
| | `tonypi_project/check_dataset.py`, `compare_episode.py` | Kiểm tra & so sánh dataset. |
| Nhãn | `staircmd/labeling/{label_next,relabel_staircmd,merge_staircmd,tailfeat}.py` | Dán nhãn action group / gộp / trích đặc trưng. |
| Cache | `cache_v2_30.py`, `cache_full_v2_30.py`, `cache_full_v4_cmd.py`, `staircmd/policy/training/build_cache.py` | Build cache huấn luyện. |
| Train | `train_tonypi_act.py`, `tonypi_project/train_act.py`, `train_cmd_classifier.py`, `train_cmd_full.py`, `staircmd/policy/training/{train,train_cmd_full,cmp_models}.py` | Huấn luyện policy / so sánh model. |
| Export | `export_act_onnx.py`, `export_cmd_onnx.py`, `export_cmd_full_onnx.py`, `export_cmd_v4full_onnx.py`, `staircmd/policy/training/export_staircmd.py` | Export policy sang ONNX. |
| Deploy/test | `tonypi_project/{deploy_act,deploy_lerobot_act,deploy_cmd,deploy_cmd_dryrun,replay,replay_cmd,diag_cmd_inputs}.py`, `staircmd/policy/pi_scripts/*` | Chạy/phát lại policy; `pi_scripts/` là bản deploy cho robot. |
| Khác | `chart_out/plot_actions.py` | Vẽ biểu đồ action. |

## `pi/` — chạy trên robot (Raspberry Pi)
`record_newformat.py` (ghi dữ liệu), `deploy_cmd.py` (chạy policy), `deploy_cmd_dryrun.py` (chạy thử), `check_dataset.py`, `diag_cmd_inputs.py`.

## `new_policy/` — biến thể dùng lịch sử command
`train_cmd_hist.py` (train có history), `deploy_cmd_hist.py` (deploy).

## `tools/` — tiện ích báo cáo
`build_final_report.py`, `build_project_deliverables.py`, `check_deliverables.py`, `plot_commands.py`, `render_report_contact_sheet.py`.

## `configs/`
`pipeline.template.yaml` — template cấu hình pipeline (đường dẫn, tham số train/export/deploy).
