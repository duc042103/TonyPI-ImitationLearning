# Checklist chuan bi TonyPi stair climbing

Dung checklist nay truoc khi ghi du lieu, train hoac chay policy. Training chay tren workstation Ubuntu; thu thap va deploy chay tren TonyPi Pi. Danh dau/ghi lai phien ban da dung cho moi buoi.

## Workstation Ubuntu de train

- [ ] Ubuntu x86_64 va CUDA GPU phu hop voi PyTorch trong `pc/final_v678/policy/training/train.py`; script su dung CUDA va bfloat16.
- [ ] Du dung luong cho dataset v678 (khoang 5.4 GB raw) va cache anh/training output; cache co the lon hon raw dataset.
- [ ] Python va cac goi phu hop voi source: PyTorch/torchvision, NumPy, pandas, PyArrow, OpenCV, ffmpeg va ONNX Runtime cho khau export/so sanh.
- [ ] Git va Git LFS cai dat; repo cloned xong da chay `git lfs pull` de lay video, Parquet va model.
- [ ] Dataset copy dung version; ghi checksum, split episode va log cua moi run.
- [ ] Cap nhat cac path hard-code `/home/pai/Downloads/v678_train` trong script neu thu muc/may khac.
- [ ] Xac nhan validation episodes 35–39, 45, 49, 52, 53, 70, 74, 79, 81 neu so sanh voi log v678.

## TonyPi robot va Raspberry Pi

- [ ] TonyPi Pro, Pi 5 chay Ubuntu 64-bit ARM va Hiwonder vendor SDK tu robot image duoc phe duyet.
- [ ] Power supply/pin robot va Pi du, dây và board controller duoc kiem tra; servo calibration va tu the dung biet ro.
- [ ] Camera head va leg gan chac, dung USB mapping 0:2 va 0:1; `/dev/v4l/by-path/` khop voi recorder; hai hinh anh dung chieu.
- [ ] Board SDK truy cap duoc servo va IMU qua `/dev/ttyAMA0`; khong co service khac giu doc serial stream.
- [ ] Kiem tra joystick duoc nhan; chay `deploy_joystick.py --show-buttons` de xac nhan MODE/L1 va cac nut.
- [ ] Cai OpenCV, NumPy, pygame, ONNX Runtime phu hop voi OS/CPU; kiem tra import truoc khi mo robot.
- [ ] ONNX `cmd_v678_tonypi.onnx` va JSON cung ten nam cung thu muc; checkpoint `.pt` chi can tren may train.
- [ ] Hai script deploy va cac module import (`record_newformat.py`, `deploy_v67_live.py`) la cung mot revision.

## Kurs va an toan vat ly

- [ ] Cau thang/obstacle duoc co dinh, be mat khong truot; danh dau start, landing, finish va huong chay.
- [ ] Start pose, head pitch, course direction va reset procedure duoc ghi lai va giu giong nhau qua cac lan thu.
- [ ] Route sach nguoi/vat can; robot duoc giu an toan khi kiem tra; co spotter tap trung ben robot.
- [ ] Biet nut physical stop, stop word, vi tri pin cut-off va quy trinh recovery; khong chi dua vao Ctrl+C.
- [ ] Bat dau bang kiem tra camera/sensor va quan sat; chi motion khi spotter va stop da san sang.
- [ ] Dung ngay neu robot nga, sensor/video mat, servo state bat thuong, chuyen dong khong du doan hoac nguoi vao route.

## Tay cam, model va trial record

- [ ] MODE va L1 da thu; ban dau controller o manual mode.
- [ ] Allow-list, probability threshold, climb confirmation, max-repeat va fall threshold duoc xem lai tren dung deployed file.
- [ ] Log CSV co duong dan ghi duoc va du dung luong; ghi trial ID, model hash, robot/configuration, thoi gian, ket qua, fall, intervention va failure stage.
- [ ] Cac tieu chi 10 trial / timeout 45 giay / target 8-of-10 la protocol de xuat, chua phai ket qua do.
- [ ] Sau moi trial, robot da dung va duoc kiem tra truoc khi reset; khong xoa log that bai.

## Thong tin can doi chieu

Dataset v678 co 83 episodes va 99,014 frames; `data/v678/dataset_v678/meta/info.json` van ghi tong v6 cu (40 episodes, 36,086 frames). Dataset co 16 servo state channels, trong khi mo ta platform trong report co nhac 17-DOF. Xac nhan mapping phan cung truoc khi chot report.
