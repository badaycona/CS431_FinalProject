# Báo Cáo Tổng Kết Thực Nghiệm & Cải Tiến EoMT ViT-S trên ADE20K Panoptic Segmentation

> **Môn học:** CS431 — Các kỹ thuật học sâu và ứng dụng  
> **Bài toán:** ADE20K Panoptic & Derived Semantic Segmentation (`640×640`, `150` lớp: `100 Things + 50 Stuff`, `31 epochs`, `effective_batch_size = 16`, khởi tạo từ `tue-mps/coco_panoptic_eomt_small_640_2x`).  
> **Kết quả đỉnh (`ViT Fusion + ImageGuide + MaskPool + Dense Panoptic Aux Offset-Only 5/6 + Selective Small-Object Upsampler`):** **`40.17% PQ All`** (`PQ Things 38.55%`, `PQ Stuff 43.40%`, `PQ Small 14.94%`, `mIoU_panoptic 45.41%`, `mIoU_semantic_soft 48.12%`, `bIoU 61.66%`, `72.8 FPS` trên Colab L4, `0.34 GB` Peak VRAM, `25.00M` infer params) — vượt **`+4.18% PQ All`** so với **`Baseline Masked (Standard)`** (`35.99%`) và **`+1.21% PQ All`** so với **`Baseline + Effective Score + Small Rescue`** (`38.96%`).

---

## 1. Động Lực, Định Nghĩa Thước Đo & Các Bất Biến Kỹ Thuật Cốt Lõi

### 1.1. Hai thước đo `mIoU Toàn cảnh` vs `mIoU Ngữ nghĩa mềm` (`eval_suite.py`)
- **`mIoU Toàn cảnh` (`miou_panoptic`):** Tính mIoU sau khi đã chuyển toàn bộ truy vấn thành **1 bản đồ phân vùng panoptic duy nhất** (`to_per_pixel_preds_panoptic_unified`). Các pixel bị loại bởi ngưỡng lọc độ tự tin / tỷ lệ chồng lấn hoặc có `sigmoid < 0.5` trở thành **`VOID` (nhãn `150`)** và bị tính làm sai/bỏ sót. Đây là thước đo thực chất nhất cho luồng **Panoptic → Semantic**.
- **`mIoU Ngữ nghĩa mềm` (`miou_semantic_soft`):** Tính từ xác suất phân bố mềm toàn ảnh `argmax_c Σ_k p_k(c) · σ(mask_k)` trên cả 150 lớp **không lọc ngưỡng và không có `VOID`**, phản ánh năng lực phân loại tiềm ẩn trước bước lọc hậu xử lý. Khoảng chênh `mIoU Ngữ nghĩa mềm (48.15%) − mIoU Toàn cảnh (40.11%) = 8.04%` trên `Baseline Masked` cho thấy tỷ lệ pixel bị bỏ trống thành `VOID` bởi lọc cứng ngưỡng `0.8`.

### 1.2. Ba nút thắt cốt lõi trên EoMT ViT-S gốc
1. **Kiến trúc đơn tỉ lệ `40×40` & thiếu dẫn đường cạnh (`640×640` → `160×160`):** Tại tầng vào (`PatchEmbed 16×16`), mỗi ô ảnh `16×16` chiếu đủ `768` kênh RGB thành một vector token `384` chiều (`Lưới 40×40`). Tuy nhiên, khác với các mạng phân vùng có kim tự tháp đa tỉ lệ (`160² → 80² → 40² → 20²`), EoMT ViT-S giữ nguyên duy nhất lưới `40×40` qua toàn bộ `12` khối Transformer, chỉ lấy đầu ra của **duy nhất khối cuối (khối 12)** rồi dùng `2× ScaleBlock` (`ConvTranspose2d 2×2`) nâng mù `40×40 → 160×160` và nội suy `bilinear` lên `640×640` **mà không có kết nối tắt từ ảnh RGB gốc**. Số đo thật trên `Baseline Masked` (`2,000` ảnh val): `PQ Small` chỉ đạt `13.61%` (tụt `-32.38%` so với `PQ Large = 45.99%`), `SQ Small = 45.78%`, `RQ Small = 18.91%`, `bIoU = 59.89%`.
2. **Suy giảm giám sát 50 lớp `Stuff` và nhầm lớp ở vật nhỏ:** Giám sát điểm thưa trên 200 query khiến `PQ Stuff` của `Baseline Masked` dừng ở `39.52%`, trong khi phân loại vật nhỏ gặp tỷ lệ `Wrong Class = 29.97%` và `VOID_other = 25.86%`.
3. **Bẫy tối ưu hóa kế thừa từ `eomt_3`:** Cấu hình gốc dùng `gradient_clip_val = 0.01` kết hợp `AdamW eps = 1e-8` bóp chặt gradient của các module khởi tạo mới (`eps` chiếm tới `47.9%–58.5%` mẫu số cập nhật của nhánh Dẫn đường ảnh gốc ở Ep 1 và `17.0%` ở Ep 30).

---

## 2. Kiến Trúc Cải Tiến Tổng Thể (Bản Hoàn Thiện)

Hệ thống cải tiến gồm **4 nhánh phối hợp** (chỉ tăng thêm `~1.02M` tham số suy luận so với `Baseline` `23.98M`, đạt `72.8–79.2 FPS` trên L4):

1. **Nhánh 1 — `ViT Feature Fusion [2, 5, 8, 11]` + `ImageGuide` Edge Stem (`stem320`):**
   - Trích patch tokens tại các khối trung gian `[2, 5, 8]` kết hợp khối cuối `(11)`, chuẩn hóa `LayerNorm` riêng từng tầng rồi cộng vào bản đồ `40×40` qua cổng khởi tạo bằng 0 (`γ = 0`).
   - `ImageGuide` dùng 2 lớp tích chập `3×3` tại độ phân giải `320×320` (`32` kênh) rồi giảm xuống `160×160` (`64` kênh) cộng trực tiếp vào đầu ra khối giải chập `ScaleBlock`.
2. **Nhánh 2 — `MaskPool` trước Đầu phân loại + `Small-Object Upsampler (160→320)` Chọn lọc:**
   - **`MaskPool` (`~0.3M` params, `γ` khởi tạo `= 0`):** Gom trung bình đặc trưng `160×160` bên trong vùng `mask_logits > 0` (đã tách gradient `detach()`) cộng phần dư vào vector truy vấn trước `class_head` để giảm nhầm lớp.
   - **`EdgeAwareUpsampler (160→320)`:** Thay thế `PointHead Refiner` cũ (vốn gây tụt `-0.41%` đến `-0.23%` do mù truy vấn và đẩy pixel thành `VOID`). Mô-đun dự đoán 9 trọng số tổ hợp lồi `W = softmax(log_bilinear + ΔW)` trên cửa sổ `3×3` quanh mỗi pixel (khởi tạo `ΔW = 0` khớp chính xác `bilinear`, tách gradient mặt nạ thô, nhãn GT `nearest`, `point_coefficient = 0.5`) → đảm bảo **0 khe `VOID`**.
   - **`Selective Upsampler` (chọn lọc vật nhỏ):** Khi suy luận, chỉ áp `EdgeAwareUpsampler` cho ứng viên `Things` nhỏ (`area_160 ≤ 128 px²`, tương đương `≤ 2,048 px²` trên `640×640`); giữ nguyên `bilinear` cho `Stuff` và vật lớn để không bị vân nền kéo nhăn biên.
3. **Nhánh 3 — Giám sát phụ lúc Train (0 ms Infer): `Small-Object Sampling` + `Dense Panoptic Aux`:**
   - **`Adaptive Small-Object Sampling` (`adaptive_density` + `1.3× CE`):** Số điểm quanh vật nhỏ tự co giãn theo diện tích vùng nở `A_dil`, kết hợp tăng `1.3×` phạt phân loại đúng lớp cho các vật `< 1024 px²`.
   - **`Dense Panoptic Aux (Offset-Only)` (`50 Stuff + 1 Thing` + vector offset `0.5`):** **Tắt hẳn nhánh loss Tâm (`center_weight = 0.0`)** vốn kẹt sàn `~0.50`, giữ trọng số phụ trợ ngữ nghĩa `0.15` ở mức `1.0` tới **`5/6` tổng số bước (`Ep 26`)** rồi giảm tuyến tính về `0` ở `Ep 26 → 31`.
4. **Nhánh 4 — `Optimizer Tuning`, `skip_dead_aux` & Hậu xử lý (`Effective Score + Small Rescue`):**
   - Tự tắt nhánh loss phụ của các tầng giải mã đã tắt mask (`skip_dead_aux = True`, tăng tốc `0.84 → 1.39 step/s`).
   - `Optimizer Tuning`: nới `gradient_clip_val = 0.1`, hạ `AdamW eps = 1e-9`, `2×` tốc độ học cho các head mới, tắt `weight_decay` cho tham số 1D/bias/queries.
   - Áp dụng hậu xử lý **`Effective Score`** (`score^0.75 × sharpness^0.25`) + **`Small Rescue`** đồng bộ lên cả `Baseline` lẫn bản cải tiến khi đánh giá chuẩn Kirillov (`eval_suite.py`).

---

## 3. Bảng Tổng Hợp Thực Nghiệm Theo Cấu Hình (ADE20K Val, 2,000 ảnh, Chuẩn Kirillov)

> *Lưu ý chuẩn đo:* Tất cả các dòng `Standard` và `Effective Score + Small Rescue` đều chấm trên cùng mã nguồn `eval_suite.py` (chuẩn Kirillov nghiêm ngặt). Toàn bộ các ô số liệu `PQ`, `SQ All`, `RQ All` đã được điền đủ (`37.89 / 40.77 / 44.78` cho cấu hình giảm sớm `2/3` do người dùng bổ sung từ log thực nghiệm local, và `76.28 / 48.16` cho `Baseline + Eff. Score` trích từ notebook Baseline).

| Cấu hình thí nghiệm (EoMT ViT-S · 31 epochs) | Eval Mode | `PQ All` | `PQ Th` | `PQ St` | `PQ Small` | `SQ All` | `RQ All` | `mIoU_pan` | `mIoU_soft` | `bIoU` | `FPS` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline Unmasked** *(Người 2)* | Lightning `ep=30` | `35.60` | `34.00` | `38.70` | — | — | — | — | — | — | — |
| **Baseline Masked** *(EoMT Official)* | Standard | `35.99` | `34.68` | `38.63` | `13.61` | `75.68` | `44.23` | `40.11` | `48.15` | `59.89` | `132.7` *(5070Ti)* |
| **Baseline Masked** *(EoMT Official)* | `Eff. Score + Small Rescue` | `38.96` | **`38.68`** | `39.52` | **`16.94`** | `76.28` | `48.16` | `44.23` | `48.15` | `61.15` | `132.7` *(5070Ti)* |
| **Full Combined** *(4-Layer Aux Fixed)* | `Eff. Score` (`OFF / PointHead`) | `38.46 / 38.57` | `37.33 / 37.38` | `40.72 / 40.95` | `14.90 / 15.05` | `74.96 / 75.27` | `46.99 / 47.23` | `44.36 / 44.38` | `48.11 / 48.35` | `61.50 / 61.33` | `89.7 / 44.5` *(L4)* |
| **`+ skip_dead_aux`** *(Refiner OFF)* | `Eff. Score + Small Rescue` | `39.33` | `37.64` | `42.70` | `15.53` | `76.11` | `48.27` | `45.33` | `47.81` | `61.50` | `89.7` *(L4)* |
| **`+ skip_dead_aux`** *(PointHead Refiner ON)* | `Eff. Score + Small Rescue` | `38.92` | `37.26` | `42.23` | `15.05` | `75.93` | `47.90` | `44.72` | `47.81` | `60.56` | `54.1` *(L4)* |
| **Dense Sem+Offset** *(2/3 Decay, 0 MaskPool)* | `Eff. Score` (`OFF / Upsampler`) | `38.85 / 38.72` | `37.89 / —` | `40.77 / —` | `14.63 / 14.88` | `76.45 / 75.89` | `47.48 / 47.64` | `44.78 / —` | `48.15` | `61.60 / 61.41` | `94.7 / 92.2` *(RTX)* |
| **Dense Panoptic Aux (5/6) + Opt Tuning** | Standard (`OFF`) | `36.66` | `34.44` | `41.10` | `11.52` | `76.88` | `44.38` | `41.82` | `48.76` | `60.66` | `100.6` *(RTX)* |
| **Dense Panoptic Aux (5/6) + Opt Tuning** | `Eff. Score` (`Refiner OFF`) | `40.06` | `38.42` | `43.35` | `14.64` | **`79.74`** | `48.76` | **`46.03`** | **`48.76`** | **`61.75`** | `102.6` *(RTX)* |
| **Dense Panoptic Aux (5/6) + Opt Tuning** | `Eff. Score` (`PointHead ON`) | `39.83` | `38.22` | `43.05` | `14.44` | `79.22` | `48.47` | `45.86` | `48.76` | `61.50` | `70.8` *(RTX)* |
| **MaskPool + Offset-Only (5/6)** *(ep29)* | `Eff. Score` (`Refiner OFF`) | `40.07` | `38.40` | `43.40` | `14.48` | `78.54` | `49.07` | `45.35` | `48.12` | `61.66` | `79.2` *(L4)* |
| **MaskPool + Offset-Only (5/6)** *(ep29)* | `Eff. Score` (`Upsampler All`) | `40.00` | `38.28` | `43.44` | `14.82` | `77.93` | `49.31` | `45.31` | `48.12` | `61.45` | `69.2` *(L4)* |
| **Final: MaskPool + Small-Obj Upsampler ★** | **`Eff. Score` (`Selective`)** | **`40.17`** | **`38.55`** | **`43.40`** | **`14.94`** | `78.24` | **`49.36`** | `45.41` | `48.12` | `61.66` | **`72.8`** *(L4)* |
| *Final: Last Checkpoint (`ep31 · Selective`)* | *`Eff. Score` (`Selective`)* | *`40.15`* | *`38.46`* | *`43.53`* | *`15.12`* | *`78.80`* | *`49.35`* | *`45.51`* | *`47.80`* | *`61.47`* | *`71.4` (L4)* |

### 3.1. Phân rã tác động theo từng cải tiến lên `SQ All` (Độ khớp hình dạng) & `RQ All` (Nhận diện)
- **`Effective Score + Small Rescue` (trên Baseline):** Đẩy **`RQ All` tăng vọt `+3.93%`** (`44.23% → 48.16%`, `RQ Small` `18.91% → 23.67%`) nhờ cứu vật nhỏ & lọc tự tin kép, đồng thời nâng nhẹ **`SQ All` `+0.60%`** (`75.68% → 76.28%`) do bỏ bớt mặt nạ biên nhòe.
- **`skip_dead_aux`:** Tắt loss phụ ở các tầng giải mã đã hết mask gỡ xung đột gradient cuối chặng → tăng **đồng thời** **`SQ All` `+1.15%`** (`74.96% → 76.11%`) và **`RQ All` `+1.28%`** (`46.99% → 48.27%`).
- **`Optimizer Tuning` + Giữ `Dense Panoptic Aux` tới `5/6`:** Tạo **bước nhảy lớn nhất cho `SQ All` (`76.11% → 79.74%`, `+3.63%`, đỉnh `SQ` toàn chuỗi)** kèm `RQ All` tăng lên `48.76%`; ngược lại giảm sớm ở `2/3` (không `MaskPool`) khiến `SQ All` dừng ở `76.45%` và **`RQ All` rơi xuống `47.48%`**.
- **`MaskPool`:** Tác động đúng bản chất phân loại vùng — đẩy **`RQ All` (`48.76% → 49.07%`)** và `RQ Things` (`47.22% → 47.54%`), đánh đổi `-1.20% SQ All` (`79.74% → 78.54%`).
- **`PointHead Refiner` (cũ) vs `Selective Small-Object Upsampler`:** `PointHead` cũ làm tụt **cả hai** (`SQ −0.52%`, `RQ −0.29%`). `Upsampler All K` tăng `RQ Small` (`20.08% → 20.93%`) nhưng kéo **`SQ All` giảm `-0.61%`** (`78.54% → 77.93%`) do ảnh hưởng Stuff. Khi chuyển sang **`Selective Upsampler`** (`area_160 ≤ 128 px²`), mô hình giữ trọn **đỉnh `RQ All = 49.36%`** (`+5.13%` vs Baseline Std; `RQ Small = 21.05%`) và **hồi phục `SQ All` (`77.93% → 78.24%`)**, bảo toàn nguyên vẹn `SQ Stuff = 77.03%`.

---

## 4. Phân Tích Chuyên Sâu Các Phát Hiện Từ Ablation

### 4.1. Vai trò của lịch giảm trọng số `Dense Aux Decay` (`2/3` vs `5/6`)
- Chuỗi validation từ `metrics.jsonl` của cấu hình **Dense Semantic + Offset (giảm sớm ở `2/3`, không `MaskPool`)** tại `Ep 2 → 31` (`39,184` steps) cho thấy:
  - `Ep 20`: `PQ All 35.83%`, `PQ Things 32.46%`, **`PQ Stuff 42.55%` (đỉnh)**, `PQ Small 10.89%`, `mIoU 39.02%`.
  - `Ep 22 → 24` *(ngay sau khi bắt đầu giảm sớm Dense Aux tại mốc `2/3`)*: `PQ Stuff` rơi liên tiếp xuống `40.92%` rồi **`39.63%`** (`-2.92%`).
  - `Ep 26 → 31`: `PQ Stuff` chỉ hồi về `40.97%` (`-1.58%` dưới đỉnh `Ep 20`), kéo bản đánh giá Kirillov dừng ở `38.85%`.
- Trên **Final Model** (giữ Dense Aux scale `= 1.0` tới đúng mốc **`5/6 = Ep 26`**), `PQ Stuff` tăng liên tục lên **`42.48%` (Ep 28)** trên Lightning val và đạt **`43.40%`** (`43.53%` ở `last.ckpt`) trên chuẩn Kirillov.
- Việc tắt **`center_weight = 0.0`** giúp giải phóng nhánh đặc trưng `160×160`, làm sai số độ dời offset giảm sâu hơn **`-38%`** (`0.194` vs `0.314` tại `Ep 18` so với cấu hình `Dense Panoptic Aux` full).

### 4.2. Cơ chế Khởi tạo bằng 0 (`Zero-Init`) & Bằng chứng Mở cổng (`gamma_stats.json`)
Tất cả các nhánh nối thêm vào mô hình COCO pretrain (`Hợp nhất đa tầng`, `MaskPool`, `Dẫn đường biên`) đều nhân hệ số cổng **`γ = 0`** lúc khởi tạo để ở bước `0` mạng chạy khớp `100%` trọng số gốc và không gây sốc gradient. Đo lại trọng số thực tế tại checkpoint `Ep 29`:
- **Cổng Hợp nhất Đa tầng (`384` kênh):** `|trung bình| = 0.0861`, `|đỉnh| = 0.2912`, `std = 0.1026`.
- **Cổng `MaskPool` (`384` kênh):** `|trung bình| = 0.0817`, `|đỉnh| = 0.2729`, `std = 0.0934`.
- **Cổng Dẫn đường Biên (`384×64`):** `|trung bình| = 0.0112`, `|đỉnh| = 0.1136`.

Kết quả đối chứng giữa Bản Hoàn thiện (`40.07%` khi tắt Refiner) và cấu hình Không `MaskPool` / giảm `2/3` (`38.85%`) cho thấy `MaskPool` giúp đẩy nhanh tốc độ hội tụ `PQ Things` trước khoảng 3 epoch (`Ep 21: 33.53%` so với `Ep 24: 33.52%`) và nâng `PQ Things` lên **`38.55%`**.

### 4.3. Giải mã bản đồ nhiệt `|σ(320) − σ(bilinear)|` & hiệu quả của Phóng biên Chọn lọc
- Trong `|σ(320) − σ(bilinear)|`, `σ(·)` là **xác suất thuộc đối tượng (từ 0 đến 1)** tại mỗi pixel. Bản đồ nhiệt (`upsampler_edge_diff.png`) đo độ lệch tuyệt đối giữa bộ phóng biên `160→320` và nội suy `bilinear`: vùng lõi bên trong vật thể/nền bằng **`0.00`** (màu đen — hoàn toàn không làm biến dạng lõi, 0 khe VOID), trong khi các vùng sáng (`0.25–0.45`) bám đúng mép cột đèn, cầu vượt, xe và biển báo.
- Khi bật phóng biên cho toàn bộ `K` truy vấn, bộ trọng số chung `3×3` dễ làm nhiễu nhẹ biên các vùng nền rộng nhiều vân (`SQ All` tụt `-0.61%`, `PQ All` `40.07% → 40.00%`). Khi chỉ áp chọn lọc cho **`Things` nhỏ (`area_160 ≤ 128 px²`)**:
  - Giữ trọn phần tăng vật nhỏ: **`PQ Small` tăng `+0.46%`** (`14.48% → 14.94%`, `RQ Small +0.97%`; đạt **`15.12%`** ở `last.ckpt`).
  - Bảo toàn `100%` `PQ Stuff` (`43.40%`) và `bIoU` (`61.66%`), đạt đỉnh **`40.17% PQ All`** với tốc độ **`72.83 FPS`** và **`0.34 GB` Peak VRAM**.

### 4.4. Đối chứng Nhánh Độc lập (Small Sampling vs Dense Semantic Aux — `BAO_CAO_P2_P3.md`)
> *Cảnh báo so sánh:* Chuỗi thực nghiệm độc lập của Người 3 (`31 epochs`, ký hiệu `B_P2 / B_P3 / B_P2_P3` trong báo cáo gốc) chạy **không có trọng số pretrain COCO Panoptic** (chỉ nạp backbone DINOv2 `timm`, các head khởi tạo ngẫu nhiên) và chấm bằng mã tự viết riêng (`không dùng panopticapi`), nên **không so trực tiếp giá trị tuyệt đối** với bảng COCO-pretrained ở Mục 3. Trong nội bộ cùng seed `42`:

| Cấu hình độc lập (Không COCO pretrain) | `PQ` (Val) | `PQ_Th` | `PQ_St` | `PQ_S` (Val / Ext) | `SQ_small / RQ_small` | `mIoU_pan` | `mIoU_soft` / `bIoU` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Small Sampling Only` *(rim 7×7, 25% điểm)* | `29.28` | `31.85` | `18.20` | `9.53 / 8.18` | `65.88 / 12.41` | `40.27` | `13.02 / 30.26` |
| **`Dense Semantic Aux Only`** *(Conv2d 384→150, decay 5/6)* | **`31.34`** | **`33.79`** | **`20.77`** | **`15.00 / 11.39`** | **`66.25 / 17.20`** | **`41.92`** | **`13.61 / 30.70`** |
| `Fixed Small Sampling + Dense Sem Aux` | `29.67` | `32.38` | `17.99` | `9.61 / 7.97` | `65.44 / 12.18` | `41.25` | `13.14 / 30.28` |

1. **`Dense Semantic Aux` đóng góp tích cực trên mọi chỉ số:** Nhánh phụ ngữ nghĩa dẫn đầu toàn bộ `9` chỉ số val (`PQ +2.06`, `PQ_S +5.47`, `mIoU +1.65` so với `Small Sampling Only`) lẫn `7` chỉ số Extended Eval.
2. **Xác nhận độc lập hiệu ứng giảm Dense Aux sau `Ep 25`:** Khi trọng số phụ trợ giảm từ `0.2 → 0.0` sau mốc `5/6`, `PQ` giảm nhẹ (`31.34 → 31.01`) và `PQ_St` giảm (`20.77 → 19.12`).
3. **Cơ sở nâng cấp lấy mẫu vật nhỏ:** Trong thử nghiệm độc lập trên, bật lấy mẫu `25%` cố định cùng `Dense Semantic Aux` làm `PQ_S` rơi `15.00 → 9.61`. Vì vậy ở Final Model, nhóm chuyển sang **`Adaptive Small-Object Sampling`** (`adaptive_density`) kèm tăng phạt **`1.3× CE` cho vật nhỏ**.

### 4.5. Quy ước Đọc Ảnh Định tính (`qual_case_*.png`)
- **Màu sắc giữa `Ground Truth` và `Ours` khác nhau:** Bản đồ Panoptic tô màu theo **chỉ số phân vùng (`segment ID`)** đánh lại độc lập trên GT và dự đoán (không cố định 1 màu cho mỗi lớp). Hai cột `refiner_off` và `small_only` có màu các vùng nền lớn trùng nhau 100% vì chung thứ tự truy vấn. Trên bảng IoU từng lớp (`per_class_eval_refiner_small_only.csv`), các lớp chính đạt IoU cao: `sky = 94.49%`, `ceiling = 86.42%`, `road = 85.33%`, `floor = 84.20%`, `wall = 78.96%`, `sidewalk = 68.79%`.
- **Viền và mảng đen (`[20, 20, 20]`, `6.50%` diện tích ở `qual_case_0`, `GT = 0%`):** Là các pixel **`VOID`** (`class_id = 150`, `segment_id = -1`) chưa được gán mặt nạ sau hậu xử lý ([eval_suite.py](../eomt_extensions/eval_suite.py#L236-L259)) do: (1) tại đường chuyển tiếp giữa 2 vùng, xác suất mặt nạ của cả 2 truy vấn cùng rơi dưới `0.5`; (2) ở vùng tối dưới gầm cầu vượt, truy vấn bị loại ở bước lọc tin cậy (`< 0.68`) hoặc tỷ lệ sống sót sau tranh chấp (`< 0.70`).

---

## 5. Hạn Chế & Hướng Mở Rộng
- **Khoảng cách `RQ Small` so với `Baseline Masked`:** Dù Final Model vượt đậm `Baseline Masked` ở `PQ All (+1.21%)`, `PQ Stuff (+3.88%)` và `mIoU_panoptic (+1.18%)`, nhánh `Things Small` (`14.94–15.12%`) vẫn thấp hơn `Baseline Masked + Effective Score` (`16.94%`) do `Dense Panoptic Aux` ưu tiên độ đồng nhất cho `Stuff` và `MaskPool` ở `160×160` bị giới hạn độ phân giải với vật cực nhỏ.
- **Sửa lỗi tràn số `PolyLR` ở bước cuối (`Step 39,140/39,153`):** Kẹp `max(0.0, 1.0 - step / total_steps) ** 0.9` để tránh số âm lũy thừa phân số sinh số phức trong `AdamW`.
- **Hướng mở rộng:** Tách trọng số `EdgeAwareUpsampler` theo điều kiện từng truy vấn hoặc nâng trực tiếp bản đồ đặc trưng lên `320×320` cho riêng nhóm truy vấn vật nhỏ.
