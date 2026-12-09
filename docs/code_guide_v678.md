# Giai thich code pipeline TonyPi v678

Tai lieu nay mo ta luong thu thap du lieu, tao nhan, train va chay policy lenh v678. Cac file trong `pc/final_v678/` la bo code train/deploy duoc them tu thu muc `tonypi_final`; recorder phan cung dung code Pi hien co trong `pi/`.

## Luong chinh

`pi/record_newformat.py` ghi video, sensor va event -> `data/v678/labeling/` tao nhan lenh tiep theo -> `pc/final_v678/policy/training/build_cache.py` tao cache -> `train_cmd_full.py` dinh nghia classifier, `train.py` train checkpoint -> `export_v678.py` tao ONNX + JSON -> `pc/final_v678/policy/pi_scripts/deploy_joystick.py` chay tren robot.

## Thu thap: recorder LeRobot v3

`pi/record_newformat.py` la recorder Pi cho dataset v3.0. Moi frame ghi camera head/leg, 16 kenh servo, IMU 6 chieu, action group, timestamp, frame/episode/task index. Video camera duoc ghi song song voi bang Parquet. Event request/action-end duoc giu trong `meta/events/` de co the gan nhan sau.

Nut tay cam theo ghi chu trong source: START bat/dung va luu episode; SELECT huy episode dang ghi (hoac xoa episode cuoi khi khong ghi); X yeu cau len bac, B yeu cau xuong bac, L1 ve tu the dung; D-pad dieu khien tien/lui/di ngang, L2/R2 xoay; Y/A doi goc camera dau. Kiem tra mapping thuc te truoc buoi ghi.

Recorder can camera o dung USB path, Hiwonder SDK, OpenCV, NumPy, pandas, PyArrow va ffmpeg. Chi mot process duoc doc serial `/dev/ttyAMA0` tai mot thoi diem. Hai camera va state can duoc kiem tra truoc khi tao episode.

## Tao nhan cho v678

- `data/v678/labeling/label_next.py`: duyet Parquet va event; voi frame `busy=0`, gan lenh request tiep theo neu lenh den trong cua so 3 giay.
- `relabel_v678.py` va `merge_v678.py`: dieu chinh/gop nhan giua cac phien ban v6/v7/v8.
- `tailfeat.py`: trich dac trung can thiet cho quy tac nhan.
- `end_scene_similarity_per_episode.json`: ghi muc do giong cua canh cuoi dung de gioi han nhan `none`.

Bo du lieu v678 co 83 episode va 99,014 frame. Bang nhan day du co 33,509 mau; file dung train co 10,267 mau. `data/v678/dataset_v678/meta/info.json` la metadata sao tu v6 va van ghi 40 episode/36,086 frame; khong dung cac tong nay cho v678. Kiem tra dataset/manifest truoc moi lan rebuild.

## Train va chon checkpoint

- `build_cache.py` doc dataset va nhan, tao cac mang anh head/leg, state, label va episode cho train.
- `train_cmd_full.py` dinh nghia classifier dau vao hai anh + state 16 chieu, dau ra 7 lenh. File cung xu ly resize/normalization.
- `train.py` train 40 epoch, batch 32, AdamW va learning rate schedule; dung CUDA va autocast bfloat16. Script dang hard-code cache/output trong `/home/pai/Downloads/v678_train`; chuyen may phai cap nhat path va bao dam GPU/runtime tuong thich.
- Tap validation gom episode 35–39, 45, 49, 52, 53, 70, 74, 79, 81. Khong doi split neu muon so sanh voi log goc.
- `cmp_models.py` so sanh checkpoint v67 va v678 tren tap validation.

Log duoc cung cap bao cao accuracy 0.845 va macro recall 0.849. Recall theo lop: `none` 1.000, `go_forward` 1.000, `left_move` 1.000, `right_move` 0.722, `climb_stairs` 0.634, `turn_left_small_step` 0.860, `turn_right_small_step` 0.728. Day la ket qua offline; chua co bang thu robot vat ly.

## Export va deploy

`export_v678.py` nap checkpoint, giu thong ke normalization va xuat ONNX inputs `head`, `leg`, `state`, output `logits`. Script tao JSON cung ten de khai bao thu tu lop va kich thuoc anh. Hai file phai cung mot checkpoint va dat canh nhau:

- `artifacts/v678/cmd_v678_tonypi.onnx`
- `artifacts/v678/cmd_v678_tonypi.json`

`deploy_joystick.py` la entry point policy bang tay cam. Mac dinh robot vao manual mode. MODE bat/tat policy; L1 cung dua ve manual. Policy doc hai camera va state, ap dung allow-list, nguong xac suat, xac nhan rieng cho `climb_stairs`, gioi han lap lenh va kiem tra do nghieng IMU. Log du doan/lenh da chay duoc ghi CSV. Gia tri mac dinh trong source gom `min-prob=0.3`, `climb-prob=0.5`, `climb-confirm=2`, `max-repeat=12`, `fall-deg=35`, goc dau 50 do; doc lai dung revision va tham so tren robot truoc khi chay.

`deploy_v67_live.py` la runner live/diagnostic co cac gate khac voi `deploy_joystick.py`; khong trộn tham so giua hai entry point. `policy_runner.py` lazy-load policy va duoc `Joystick_policy.py` goi khi bam MODE. Ca hai can cac module hardware tuong thich (`record_newformat.py`, `deploy_v67_live.py`, `deploy_joystick.py`) nam trong path Python dung.

Thu tu thu an toan: kiem tra import/model/camera/sensor -> xac nhan mapping nut -> quan sat khi robot duoc giu an toan -> chi sau do moi thu motion co spotter va physical stop. Dung ngay neu sensor/camera mat, robot nga/khong on dinh hoac co nguoi vao khu vuc.

## File chinh

| Muc dich | Duong dan |
| --- | --- |
| Pi recorder | `pi/record_newformat.py` |
| Tao nhan | `data/v678/labeling/*.py` |
| Cache va train | `pc/final_v678/policy/training/` |
| Pi deploy | `pc/final_v678/policy/pi_scripts/` |
| Thu tu lop/kich thuoc model | `artifacts/v678/cmd_v678_tonypi.json` |
| Log train | `pc/final_v678/policy/training/train_run.log` |
| Dataset v678 day du | `data/v678/dataset_v678/` |

Mau lenh, path, joystick mapping va safety gate trong source co the khac nhau theo robot image. Xac nhan dung file da copy len Pi; khong xem cac ghi chu trong source nhu thay the cho kiem tra phan cung.
