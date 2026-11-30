# Báo cáo Day 16 · Buổi 1 Track 4

**Mã số:** 2A202604019 · **Seed (in từ `set_student`):** 1081580357 · **Phiên:** 351b05ab

## 0. Kết quả
Accuracy val của bản nộp 91.9% · Số lần chạy trong `runs.csv` 93

## 1. Vì sao bản khởi điểm (thí nghiệm A) học kém?
- **Loss bước 0:** `3,77`, khớp sát giá trị đoán ngẫu nhiên đều trên 43 lớp ($\ln 43 = 3,76$). Phép kiểm này **loại trừ** lỗi hàm loss, lỗi số lớp/gán nhãn và lỗi khởi tạo khiến mạng bão hoà ngay từ đầu.
- **Overfit 1 batch (16 ảnh, 200 bước):** cấu hình A (`normalize=False`) giảm loss rất chậm (`3,7883 → 3,4001` ở bước 50 → `1,8727` ở bước 199, không học thuộc nổi 16 ảnh); chỉ cần bật `normalize=True` là loss tụt nhanh về gần 0 (`3,8366 → 0,2194` ở bước 50 → `0,0185` ở bước 199). Phép kiểm này **loại trừ** lỗi kiến trúc MLP, lỗi backprop/vòng lặp huấn luyện và thiếu dung lượng mô hình.
- **Thống kê đặc trưng đầu vào:** HOG (1764 cột) có trung bình từng cột `0,019…0,318`, độ lệch chuẩn `0,047…0,205`; lưới màu (48 cột) có trung bình `0,267…0,390`, độ lệch chuẩn `0,186…0,275`. Các đặc trưng đều lệch dương (không quy tâm quanh 0) và lệch nhau về thang đo/phương sai, làm bề mặt loss kéo dẹt nên SGD không momentum (`lr=0.01`) bước rất chậm.
- **So sánh trước/sau (B so với A):** chỉ bật `normalize=True` (trừ mean, chia std tính trên train) giúp `train_acc` tăng từ **53,37% → 97,90%**, `val_acc` vọt từ **45,35% → 88,29%** (+42,94 điểm %), và `val_loss` giảm từ `2,152 → 0,445`.

## 2. Bảng thí nghiệm (mỗi lần chỉ đổi một thứ)
*(Tóm tắt chuỗi thí nghiệm nhất quán từ dòng 51–93 trong `runs.csv`, khớp với output lưu trong `starter.ipynb`.)*

| Mã | Lượt tham chiếu | Tham số thay đổi | Dự đoán val (%) | Kết quả val (%) | Hiện tượng | Vì sao |
|---|---|---|---:|---:|---|---|
| **A** | Khởi điểm | `normalize=False, sgd, lr=0.01, mom=0, hidden=[128]` | 46,0 | 45,35 | Underfit | Đầu vào chưa chuẩn hoá, lệch thang đo nên loss giảm rất chậm (train 53,4%, val 45,4%) |
| **B** | A | `normalize=True` | 90,0 | 88,29 | Ổn | Chuẩn hoá quy tâm 0, đồng đều thang đo giữa 1812 đặc trưng → hội tụ nhanh hẳn |
| **C** | B | `momentum=0.1` / `0.5` / `0.9` | 89,0 / 90,0 / 91,0 | 88,63 / 89,97 / 90,39 | Ổn → hơi overfit nhẹ | Quán tính giảm dao động và tăng tốc hội tụ; `0.9` đạt train 100%, val 90,39% |
| **D** | C (`mom=0.9`) | `lr=1e-4` / `1e-3` / `1e-2` / `0.1` / `0.5` | 23,0 / 65,0 / 91,0 / 90,0 / 85,0 | 51,58 / 88,32 / 90,39 / 84,42 / 29,25 | Underfit → Ổn → Dao động → Phân kỳ (gradient nổ) | `1e-4` quá nhỏ; `0.01` tối ưu cho SGD+mom=0.9; `0.1` val_loss vọt 5,259; `0.5` nổ gradient ($9\times 10^{16}$, `diverged=1`) |
| **E** | C | `optimizer=adam` / `adamw` / `rmsprop` (giữ `lr=0.01`) | 89,0 / 88,0 / 85,0 | 87,47 / 87,47 / 87,80 | Dao động mạnh, val_loss nổ | `lr=0.01` quá lớn cho adaptive optimizer: val_loss vọt lên 8,51 (Adam/AdamW) và 835,5 (RMSProp) |
| **E-lr** | E (`adamw`) | `lr=1e-3` / `3e-4` / `1e-4` | 91,0 / 91,5 / 90,0 | 90,93 / 90,39 / 89,69 | Overfit ở `1e-3` / chậm ở `1e-4` | Giảm `lr=1e-3` hợp với AdamW nên val tăng +3,46 điểm lên 90,93%, nhưng `train_loss=0,0009` & `val_loss` nhích `0,301→0,316` |
| **F** | C | `batch_size=16` / `128` / `1024` | 85,0 / 91,0 / 95,0 | 90,44 / 90,39 / 89,10 | Ổn → Underfit nhẹ ở 1024 | Batch 1024 giảm số bước cập nhật mỗi epoch 8 lần → 10 epoch chưa hội tụ hết |
| **F-lr** | F (`bs=1024`) | `lr=1e-3` / `0.05` | 85,0 / 90,0 | 55,45 / 90,57 | Underfit nặng → Ổn | Batch lớn cần tăng `lr=0.05` để bù ít bước cập nhật, vượt lại mốc C |
| **G** | C | `hidden=(64,)` / `(512, 256)` / `(1024, 512, 256)` | 90,0 / 90,0 / 90,0 | 91,40 / 90,98 / 89,79 | Ổn → Overfit dần | Khi chưa có regularization, mạng gọn `(64,)` ít học vẹt nhất (`val_loss=0,295`); 3 lớp quá lớn làm `val_loss` tăng `0,402` |
| **H** | G (`[1024,512,256]`) | `epochs=20` | 90,0 | 89,79 | Overfit rõ | Train chạm 100% (`train_loss=0,001`), val đứng im 89,79% còn `val_loss` leo từ `0,361 → 0,431` |
| **M** | C | 6 lớp `(256,)*6`, `act=relu` / `tanh` / `sigmoid` | 30,0 / 75,0 / 5,0 | 81,81 / 84,99 / 4,65 | Chậm / Ổn / Gradient biến mất | Sigmoid có đạo hàm ≤ 0,25 qua 6 lớp làm gradient lớp đầu tụt còn `4e-5` (so với lớp cuối `0,57`), không học được |
| **I** | E-lr (`adamw, lr=1e-3`) | `dropout=0.3` | 92,0 | 90,54 | Dao động cuối chu kỳ | Đạt đỉnh `91,76%` ở epoch 6 nhưng `lr=1e-3` không giảm dần khiến epoch 7–10 bật khỏi đáy, `val_loss` lên `0,383` |
| **J** | I | `weight_decay=0.01` | 91,0 | 90,62 | Dao động cuối chu kỳ | Nhích nhẹ so với I nhưng vẫn nhảy cuối vì `lr` giữ cố định |
| **K** | J | `scheduler="cosine"` | 92,0 | 91,65 | Ổn (cải thiện mạnh) | Hạ dần `lr` về 0 chặn pha dao động cuối: `val_loss` rơi `0,381 → 0,285` (đáy `0,280`), val tăng +1,03 điểm |
| **L1** | K | `label_smoothing=0.01` | 92,0 | 91,03 | Ổn | Mức làm mềm nhãn 0,01 làm giảm nhẹ val và tăng `val_loss` lên `0,306` |
| **L2** | L1 | `input_noise=0.05` | 91,0 | 91,60 | Ổn | Nhiễu nhẹ đầu vào kéo val bật lại +0,57 điểm (`val_loss` giảm `0,306 → 0,295`) |
| **X** | K | `hidden=(512, 256)` | 92,0 | 91,89 | Ổn (tốt nhất) | Khi đã có `dropout+wd+cosine` bảo vệ, nâng dung lượng lên 2 lớp đẩy val lên kỷ lục **91,89%** |
| **final** | X | Chạy lại cấu hình X với `seed_offset=0` | 92,0 | 91,89 | Ổn | Tái lập chính xác cấu hình tốt nhất, gradient ổn (`L1/L3 = 0,698`, lớn nhất `2,7`) |

### 2b. Ba hình đã chọn để trình chiếu
1. **Underfit — Thí nghiệm A (`L.viz.curves(rA)`):** Thấy cả `train_acc` (`53,4%`) và `val_acc` (`45,4%`) cùng thấp và hai đường loss vẫn đang đi xuống ở epoch 10 (`3,65 → 2,02` và `3,54 → 2,15`); vì 1812 đặc trưng chưa chuẩn hoá làm mặt loss dẹt nên SGD không momentum học chậm; sửa bằng bật `normalize=True` (B vọt lên `88,3%`) và thêm `momentum=0.9` (C lên `90,4%`).
2. **Overfit — Thí nghiệm H (`L.viz.curves(rH)`):** Thấy `train_acc` chạm `100,0%` (`train_loss = 0,001`) nhưng `val_acc` đứng im ở `89,8%` và `val_loss` chạm đáy `0,361` rồi leo ngược lên `0,431` (khoảng cách train−val `+10,2` điểm); vì mạng 3 lớp quá nhiều tham số, chạy 20 epoch không regularization nên học vẹt tập train; sửa bằng kiến trúc vừa phải `(512, 256)`, thêm `dropout=0.3`, `weight_decay=0.01` với `adamw` và `scheduler="cosine"` (đạt `91,9%`).
3. **Phân kỳ / Gradient nổ — Thí nghiệm D với `lr=0.5` (`L.viz.curves(rD)`):** Thấy mô hình phân kỳ (`diverged=1`), loss nổ lên $2,29\times 10^{34}$ / `inf`, độ lớn gradient vọt lên $\approx 9\times 10^{16}$ và `val_acc` sập còn `29,3%`; vì `lr=0.5` kết hợp `momentum=0.9` tạo bước cập nhật vượt quá thung lũng loss làm trọng số phình to; sửa bằng giảm `lr` về `0.01` với SGD hoặc `1e-3` với AdamW. *(Bổ sung: `L.viz.gradients(rM)` trên mạng 6 lớp `sigmoid` cho thấy gradient biến mất kiểu bậc thang từ `L7 = 0,57` xuống `L1 = 4e-5`, `val = 4,65%`, sửa bằng đổi sang `ReLU`.)*

## 3. Cấu hình cuối
- **Thành phần `final` (`val = 91,89%`, ~1,07 triệu tham số ≤ 2 triệu):** `normalize=True` (bắt buộc để ổn định thang đo đầu vào) · `hidden=(512, 256), activation="relu"` (đủ sức biểu diễn trên 1812 đặc trưng mà không quá sâu) · `optimizer="adamw", lr=0.001` (học nhanh và mượt hơn SGD ở lr phù hợp) · `dropout=0.3` + `weight_decay=0.01` (cơ chế *decoupled weight decay* của AdamW kết hợp tắt ngẫu nhiên 30% nơ-ron giúp chống overfit) · **kỹ thuật ngoài bài giảng `scheduler="cosine"`** (hạ dần learning rate theo đường cos về 0 ở các epoch cuối, loại bỏ hoàn toàn pha nhảy bật khỏi đáy như thấy ở I/J và kéo `val_loss` của mạch `[128]` giảm mạnh từ `0,381 → 0,285`). `batch_size=128`, `epochs=10`.
- **Phân tích theo lớp:** Accuracy `91,89%` nhưng **macro-F1 chỉ `88,53%`** (biển STOP lớp 14 đạt precision `0,95`, recall `0,99`) do hai lớp hiếm là **lớp 37 (`Go straight or left`, 120 ảnh train)** bị nhầm **30/30 ảnh val** sang **lớp 35 (`Ahead only`)** và **lớp 40 (`Roundabout mandatory`, 210 ảnh train)** bị nhầm sang các biển tròn khác (`36`, `14`, `1`) — cả hai đều có `F1 = 0,00`. Nguyên nhân kết hợp giữa **ít dữ liệu** (mỗi lớp hiếm trong `val` chỉ có đúng 1 khối 30 ảnh cùng một biển vật lý) và **hình dạng rất giống nhau** ở độ phân giải 32×32 (mũi tên rẽ nhỏ khó tách qua HOG; tương tự nhóm biển tốc độ `30↔50`, `120→100`, `60→80`).
- **3 lần chạy tốt nhất (cấu hình khác nhau):** `X / final` (`91,89%`), `K` (`91,65%`), `L2` (`91,60%`).
- **3 lần chạy tệ nhất (cấu hình khác nhau):** `M` sigmoid 6 lớp (`4,65%`), `D` `lr=1e-4, mom=0.5` (`22,89%`), `F-lr` `bs=1024, lr=1e-3, mom=0.5` (`26,93%`) — cùng lượt phân kỳ `D` `lr=0.5, mom=0.9` (`29,25%`, `diverged=1`).

## 4. Điều tôi KHÔNG chắc
- **Nhiễu theo seed:** Chạy cấu hình `final` qua 3 seed (`seed_offset = 0, 1, 2`) cho `val` dao động **`91,89% → 92,22%` (chênh `0,34` điểm %)**. Vì khoảng cách giữa `X` (`91,89%`, `val_loss = 0,369`) và `K` (`91,65%`, `val_loss = 0,285`) chỉ là `0,24` điểm (nhỏ hơn biên độ dao động theo seed), chưa chắc tuyệt đối trên tập test `X` tốt hơn `K`.
- **Giới hạn của `val`:** Tập val chỉ có 3.870 ảnh và chia theo khối 30 ảnh/biển vật lý; với lớp hiếm như 37 và 40 chỉ có duy nhất 1 khối trong val nên F1 theo lớp biến động rất mạnh, và việc chọn cấu hình lặp lại trên cùng tập val có thể hơi khớp vào val.
- **Điều chưa thử:** Chưa tăng `epochs` (20–25) trên cấu hình `final` `(512, 256)`, chưa thử `input_noise=0.05–0.1` hay `label_smoothing=0.1` trên mạng 2 lớp này, chưa thử `dropout=0.4–0.5` cho `(512, 256)` và chưa thử `scheduler="onecycle"` với `adamw`.

## 5. Nếu có thêm 30 phút, tôi sẽ thử gì và dự đoán kết quả
Từ mốc `final` (`91,89%`, `val_loss = 0,369`, khoảng cách `train − val = +8,1` điểm), tôi sẽ thử tuần tự (mỗi lần 1 thay đổi):
1. **Tăng `epochs=20` giữ `scheduler="cosine"`:** giúp `adamw` + `dropout=0.3` có thêm bước hội tụ khi `lr` hạ chậm hơn; dự đoán val đạt **92,3–92,8%**.
2. **Thử `label_smoothing=0.1` hoặc `input_noise=0.05–0.1` trên mốc tốt nhất ở (1):** vì `final` đang có `val_loss = 0,369` khá cao so với `K` (`0,285`), chứng tỏ mô hình 2 lớp hơi tự tin quá mức; dự đoán giảm `val_loss` và đưa val lên **92,5–93,1%**.
3. **Thử `dropout=0.4` cho `(512, 256)` nếu khoảng cách train–val vẫn > 7 điểm:** giảm học vẹt ở tầng 512 nơ-ron; dự đoán val đạt **92,6–93,2%**.
