# dataset

Dữ liệu demonstration ghi trong quá trình teleop robot (định dạng **LeRobot**), dùng để train policy.

## Cấu trúc
```
dataset/staircmd_v1/
├── SHA256SUMS                 # checksum để kiểm tra toàn vẹn
├── samples.csv               # bảng tổng hợp mẫu đã chọn để train
├── labeling/                 # kết quả dán nhãn action group
├── meta/                     # metadata dataset (số episode, fps, schema, events)
└── dataset/
    ├── data/chunk-000/file-0XX.parquet          # 1 file/episode: chuỗi servo + command theo thời gian
    └── videos/
        ├── observation.images.head/chunk-000/   # video camera HEAD (góc nhìn robot), 1 mp4/episode
        └── observation.images.leg/chunk-000/     # video camera LEG, 1 mp4/episode
```
- **83 episode**. Mỗi episode: 1 video head + 1 video leg + 1 parquet + nhãn/sự kiện.

## Nội dung
| File | Thông tin |
|------|-----------|
| `*.parquet` | Trạng thái 16 servo (state), lệnh servo (action/command), action group, timestamp, frame index. |
| `videos/.../*.mp4` | Khung hình 2 camera, đồng bộ timestamp với parquet. |
| `meta/events/episode_*.jsonl` | Nhãn/sự kiện episode (STANDBY, go_forward, climb_stairs...). |
| `samples.csv` | Danh sách mẫu đã chọn cho training. |
| `SHA256SUMS` | Băm SHA-256 xác thực dữ liệu. |

> File `.parquet`, `.mp4` lưu bằng **Git LFS** — chạy `git lfs pull` sau khi clone.
