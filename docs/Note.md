# Ghi Chú Các Module Áp Dụng — EoMT ViT-S (ADE20K)

Hệ thống cải tiến EoMT ViT-S (`640×640`, ADE20K) gồm **8 module**, chia thành 3 nhóm theo thời điểm hoạt động: **chạy lúc suy luận** (thêm `~1.02M` tham số), **chỉ chạy lúc train** (`0 ms` khi suy luận), và **hậu xử lý đầu ra**.

```mermaid
flowchart LR
    IMG["Ảnh RGB 640x640"] --> VIT["ViT-S Backbone<br/>12 khối (lưới 40x40)"]
    VIT -->|"+ ViT Feature Fusion"| SB["ScaleBlock<br/>40x40 -> 160x160"]
    IMG -->|"+ ImageGuide (320/160)"| SB
    SB --> HEAD["Mask & Class Head<br/>(+ MaskPool)"]
    HEAD --> UP["Selective Upsampler<br/>160->320 (vật nhỏ)"]
    UP --> POST["Hậu xử lý:<br/>Effective Score + Small Rescue"]
    SB -. "Chỉ lúc Train" .-> AUX["Dense Panoptic Aux<br/>& Small-Obj Sampling"]
```

---

## Nhóm 1: Kiến trúc chạy cả lúc Train & Suy luận

### 1. ViT Feature Fusion
- **Mã nguồn:** [`eomt_extensions/vit_fusion.py`](../eomt_extensions/vit_fusion.py)
- **Vấn đề gốc:** EoMT chỉ lấy đầu ra của khối cuối cùng (khối 12) để vẽ mask. Lên tới tầng sâu nhất thì thông tin chi tiết về vị trí và vật nhỏ đã bị mờ đi.
- **Cách làm:** Gom thêm đặc trưng từ 3 khối giữa `[2, 5, 8]` (còn nhiều chi tiết không gian) trộn với khối cuối `(11)` trước khi phóng ảnh lên `160×160`.
- **Điểm an toàn:** Nhánh trộn này nhân với hệ số cổng `γ = 0` lúc mới bắt đầu train (`zero-init`) để không làm sốc trọng số pretrain sẵn có.

### 2. ImageGuide (`stem320`)
- **Mã nguồn:** [`eomt_extensions/edge_and_pointrend.py`](../eomt_extensions/edge_and_pointrend.py)
- **Vấn đề gốc:** Từ lưới thô `40×40` (mỗi ô rộng `16×16 px`), mạng phóng mù lên `160×160` rồi `640×640` mà không hề nhìn lại ảnh RGB gốc, nên viền vật thể bị nhòe và răng cưa.
- **Cách làm:** Thêm một nhánh tích chập cực nhẹ (2 lớp `Conv 3×3` tại `320×320`) đọc trực tiếp ảnh RGB gốc để lấy thông tin cạnh thật, rồi bơm vào đặc trưng `160×160` (cũng `zero-init`) và cấp cho bộ phóng biên ở bước sau.

### 3. MaskPool
- **Mã nguồn:** [`eomt_extensions/mask_pool.py`](../eomt_extensions/mask_pool.py)
- **Vấn đề gốc:** Vật nhỏ rất hay bị nhận nhầm lớp (`Wrong Class ~30%`) vì vector `query` sau các khối Transformer mang nhiều ngữ cảnh chung của cả ảnh hơn là đặc trưng cục bộ đúng chỗ vật đứng.
- **Cách làm:** Lấy chính vùng `mask` mà `query` vừa vẽ ra ở độ phân giải `160×160`, gom trung bình đặc trưng bên trong vùng đó rồi cộng ngược lại vào `query` trước khi đưa qua đầu phân loại (`class_head`). Nhờ nhìn đúng đặc trưng bên trong hình hài của chính mình, mạng gọi tên lớp chuẩn hơn.

### 4. Selective Small-Object Upsampler (`160→320`)
- **Mã nguồn:** [`eomt_extensions/edge_and_pointrend.py`](../eomt_extensions/edge_and_pointrend.py)
- **Vấn đề gốc:** Phóng mask từ `160×160` lên `640×640` bằng nội suy `bilinear` làm bo tròn, mất nét các vật nhỏ (cột đèn, chai lọ, biển báo). Còn kiểu tinh chỉnh tự do từng điểm (`PointHead` cũ) lại dễ trừ quá tay làm thủng mask thành vùng trống (`VOID`).
- **Cách làm:** Dựa vào cạnh ảnh từ `ImageGuide` (`320×320`), module học 9 trọng số cộng lồi (`W ≥ 0`, tổng bằng `1`) trên ô `3×3` xung quanh mỗi pixel để pha màu mask theo đúng mép vật. Vì tổng trọng số luôn bằng `1`, nó không bao giờ tự đục lỗ `VOID`.
- **Chọn lọc (`Selective`):** Lúc suy luận chỉ bật cho các vật `Things` nhỏ (`≤ 128 px²` ở lưới `160×160`); còn nền rộng (`Stuff`) và vật lớn giữ nguyên `bilinear` để không bị vân nền làm nhăn biên.

---

## Nhóm 2: Giám sát & Tối ưu — Chỉ chạy lúc Train (`0 ms` khi suy luận)

### 5. Small-Object Sampling (Adaptive)
- **Mã nguồn:** [`eomt_extensions/small_obj_sampling.py`](../eomt_extensions/small_obj_sampling.py)
- **Vấn đề gốc:** Khi tính loss mask, EoMT lấy mẫu điểm đều trên toàn ảnh nên vật nhỏ chiếm quá ít điểm, mạng học qua loa.
- **Cách làm:** Ưu tiên lấy thêm điểm xung quanh vùng biên vật nhỏ (số điểm tự co giãn theo diện tích vật thay vì ép cứng), đồng thời nhân `1.3×` mức phạt phân loại sai cho vật nhỏ (`< 1024 px²`).

### 6. Dense Panoptic Aux (Offset-Only)
- **Mã nguồn:** [`eomt_extensions/dense_semantic_aux.py`](../eomt_extensions/dense_semantic_aux.py)
- **Vấn đề gốc:** Giám sát qua 200 `query` khá thưa, khiến 50 lớp nền (`Stuff` như tường, đường, sàn, trời) học chưa chặt và các vật đứng sát nhau dễ bị dính làm một.
- **Cách làm:** Gắn thêm 2 đầu phụ tạm thời lên bản đồ `160×160`:
  - Một đầu phân loại từng pixel cho **50 lớp Stuff + 1 lớp gộp Thing** (kéo chất lượng nền tăng mạnh mà không ép các vật `Things` giống nhau hòa thành 1 cục).
  - Một đầu dự đoán **vector hướng về tâm (`offset`)** để tách ranh giới hai vật đứng sát nhau (bỏ nhánh dự đoán đốm tâm vì dễ làm nhòe vật nhỏ).
- **Lịch tắt dần:** Trọng số đầu phụ giữ nguyên đến `5/6` chặng train rồi giảm dần về `0` ở cuối để mạng tập trung tối đa cho đầu ra chính.

### 7. `skip_dead_aux` & Optimizer Tuning
- **Mã nguồn:** [`eomt_extensions/eomt_full.py`](../eomt_extensions/eomt_full.py), [`eomt_extensions/train_runner.py`](../eomt_extensions/train_runner.py)
- **`skip_dead_aux`:** EoMT tắt dần cơ chế masked-attention ở các tầng giải mã trung gian về cuối quá trình train. Module này tắt luôn loss phụ của tầng nào đã hết mask để tránh xung đột gradient và giúp train nhanh hơn (`0.84 → 1.39 step/s`).
- **`Optimizer Tuning`:** Cấu hình gốc kẹp gradient quá gắt (`clip = 0.01`, `AdamW eps = 1e-8`) khiến các module mới lắp thêm học rất chậm. Ta nới `clip = 0.1`, hạ `eps = 1e-9` và cấp `2×` tốc độ học riêng cho các nhánh mới.

---

## Nhóm 3: Hậu xử lý lúc Suy luận (Không cần train lại)

### 8. Effective Score + Small Rescue
- **Mã nguồn:** [`eomt_extensions/eval_suite.py`](../eomt_extensions/eval_suite.py)
- **Vấn đề gốc:** Cách lọc mặc định chỉ nhìn điểm tự tin phân loại (`score > 0.8`), dễ giữ lại các mask nhòe nhưng tự tin ảo, đồng thời thẳng tay xóa mất các vật nhỏ vì vật nhỏ ít khi đạt điểm tự tin cao quá `0.8`.
- **Cách làm:**
  - **Effective Score:** Đánh giá mỗi ứng viên bằng kết hợp độ tự tin phân loại và độ sắc nét của mask (`score^0.75 × sharpness^0.25`).
  - **Small Rescue:** Hạ nhẹ ngưỡng lọc riêng cho các ứng viên vật nhỏ để cứu những vật đúng nhưng bị điểm tự tin hơi thấp.

---

## Tóm tắt nhanh

| Module | Lúc hoạt động | Giải quyết bệnh gì? | Tốn thêm lúc Infer? |
| :--- | :--- | :--- | :--- |
| **ViT Feature Fusion** | Train + Infer | Mất chi tiết không gian ở tầng sâu | Rất ít |
| **ImageGuide (`stem320`)** | Train + Infer | Phóng `40→160` mù cạnh, nhòe viền | Ít |
| **MaskPool** | Train + Infer | Nhầm lớp (`Wrong Class`) | `~0.3M` params |
| **Selective Upsampler** | Train + Infer | Mất nét vật nhỏ khi phóng `160→320` | Nhỏ (chỉ chạy vật nhỏ) |
| **Small-Obj Sampling** | Chỉ Train | Vật nhỏ nhận quá ít điểm tính loss | `0` |
| **Dense Panoptic Aux** | Chỉ Train | Nền `Stuff` yếu, vật sát nhau dính biên | `0` |
| **`skip_dead_aux` + Opt** | Chỉ Train | Xung đột gradient cuối chặng, head mới khó học | `0` |
| **Effective Score + Rescue** | Hậu xử lý | Bỏ sót vật nhỏ & giữ mask nhòe | Không đáng kể |
