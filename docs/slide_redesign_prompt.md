# Prompt thiet ke lai TonyPi manual va presentation

Sao chep prompt duoi day vao ChatGPT cung hai file PowerPoint hien co: `docs/operation_manual.pptx` va `docs/project_presentation.pptx`. Dinh kem README, code guide, checklist, report va dataset/model metadata lam nguon su that. Hay tao mot ban deck moi co the sua tiep; khong ghi de ban goc cho den khi da render va duyet.

---

**Prompt**

Ban la chuyen gia bien tap slide ky thuat va thiet ke tai lieu robot hoc. Hay chinh sua ca hai PowerPoint TonyPi: operation manual va project presentation. Muc tieu la tai lieu chi tiet, de theo doi khi setup/train/deploy, co nhieu hinh minh hoa va so do ro rang. Giu noi dung edit duoc trong PowerPoint, giu ten tac gia va khong thay doi cac ket qua/chi so neu khong co nguon.

### Nguon va su that bat buoc

- Repo: https://github.com/duc042103/tonypi-stair-climbing
- Authors: Tran Buu Thach Nguyen, Anh Duc Pham, Hung Le Nguyen.
- TonyPi Pro + Raspberry Pi 5; hai camera head/leg; IMU; 16 kenh servo trong dataset. Bao cao cu co mo ta 17-DOF, can ghi ro day la sai lech can doi chieu, khong tu chon mot con so de xoa mau thuan.
- Dataset LeRobot v678: 83 episodes, 99,014 frames, 15 fps; chia goc v6 (episode 0-39), v7 (40-66), v8 (67-82). Bang nhan day du 33,509 mau; tap train 10,267 mau. `meta/info.json` cu ghi v6 (40 episodes/36,086 frames), khong dung lam tong v678.
- Classifier 7 lop: none, go_forward, left_move, right_move, climb_stairs, turn_left_small_step, turn_right_small_step. Accuracy validation 0.845, macro recall 0.849 tren cac episode 35-39,45,49,52,53,70,74,79,81. Recall yeu hon: climb_stairs 0.634, right_move 0.722, turn_right_small_step 0.728.
- Cac metric tren la offline validation, khong phai ti le leo cau thang thanh cong. Chua co physical trial log; de xuat 10 trials / 45 giay / 8-of-10 la protocol, khong phai ket qua.
- Model ONNX va JSON cung ten phai di cung nhau. Neu model/du lieu chua co trong file dau vao, yeu cau truy cap Git LFS thay vi gia dinh missing.
- Safety: robot luon co spotter, physical stop va route trong; khong dua vao model/terminal lam emergency stop duy nhat.

### Dinh huong thiet ke

1. 16:9, luoi can le va margins nhat quan, tieu de/section/footers co vi tri co dinh. Dung mot theme navy/teal/trang, contrast cao; dung Arial hoac Calibri.
2. Giu co chu on dinh: title 30-36 pt, heading 22-26 pt, body 18-22 pt, caption 14-16 pt, footer 10-12 pt. Khong co body text nho hon 14 pt; neu khong vua, tach slide hoac rut gon chu.
3. Moi slide chi co mot thong diep chinh. Dung paragraphs ngan, callout cho thong so, table khi can doi chieu. Tranh slide day dac va copy nguyen README.
4. Tang hinh minh hoa: so do robot va hai camera; wiring/data-flow; stair course voi start/landing/finish; pipeline record-label-train-export-deploy; hinh minh hoa event-to-label; chart metrics/per-class recall; state machine manual/policy/stop; checklist icon/diagram cho pre-run. Uu tien anh/video project goc neu ro va duoc phep dung. Neu khong co anh, ve vector schematic don gian, ghi chu la so do, khong gia lam anh robot that.
5. Neu tao chart, ghi split va sample size. Cho bieu do recall, hien thi day du 7 lop va lam noi bat 3 lop yeu hon; khong chi chon so dep.
6. Giu nguyen cac gioi han/safety conditions trong manual. Khong them wiring pin, servo pulse, camera angle, training run, success rate hay hardware facts khong co trong nguon.

### Noi dung mong muon

**Project presentation:** gioi thieu muc tieu va tac gia; course/task sequence; robot/platform; dataset va label pipeline; classifier va validation results; gioi han/error classes; deployment flow; safety; protocol physical evaluation; ket luan va cac ket qua con thieu.

**Operation manual:** prerequisites/workstation; Pi/Ubuntu setup; camera/joystick/SDK checks; lay dataset/model tu repo Git LFS; giai thich class order va JSON; chay recorder; chay train/export tren workstation; copy ONNX+JSON len Pi; xac nhan MODE mapping; khoi dong manual-mode; bat/tat policy; xem CSV log; stop/recovery; troubleshooting; checklist truoc va sau trial. Tach lenh workstation va Pi, ghi thu muc lam viec, va danh dau lenh nao co the tao chuyen dong.

### Kiem tra truoc khi ban giao

- Giu lai source PowerPoint edit duoc; khong chuyen toan bo slide thanh mot anh.
- Render moi slide thanh anh, doc het chu, sua overflow/cut-off, overlap va co chu bat thuong; so sanh font/layout giua cac slide cung loai.
- Kiem tra tat ca con so, class order, ten file va link repo voi source; xoa cac claim/report placeholders cu da duoc thay bang du lieu moi, nhung de physical trial la pending neu chua co log.
- Ban giao hai `.pptx` moi, PDF preview neu co, va ghi ngan gon nhung slide da thay doi cung nguon anh/so lieu.

---
