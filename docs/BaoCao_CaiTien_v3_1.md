# Báo Cáo Chẩn Đoán `v3` & Thiết Kế Bản Cải Tiến `v3.1` (EoMT ViT-S ADE20K)

> **Phạm vi:** Đối chiếu thực nghiệm giữa **Baseline Masked**, **Ours `v2`**, **Ours `v3`** và bản sửa lỗi kiến trúc **`v3.1`** trên bài toán ADE20K Panoptic Segmentation (`640×640`, `31 epochs`, `effective_batch=16`).  
> **Gói mã nguồn & Notebook bàn giao:** `eomt_extensions.zip` (`10` module `extensions/*.py`) và `notebooks/active/Train_EoMT_ViTS_SettingB_v3_1_Final.ipynb`.

---

## 1. Bảng Đối Chiếu Thực Nghiệm: Baseline Masked vs `v2` vs `v3`

Tất cả số liệu dưới đây đo thống nhất theo chuẩn Kirillov (`eval_suite.py`, 2,000 ảnh ADE20K val):

| Chỉ số | Baseline Masked (`raw`) | Ours `v3` (`raw`) | Baseline Masked (`E3+Rescue`) | Ours `v2` (`E3+Rescue`, OFF) | Ours `v3` (`E3+Rescue`, OFF) | Ours `v3` (`E3+Rescue`, ON) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`PQ All`** | `35.99` | **`36.66`** (`+0.67`) | `38.96` | `39.33` | **`40.06`** (`+1.10`) | `39.83` (`-0.23` vs OFF) |
| **`PQ Things`** | `34.68` | `34.44` (`-0.24`) | **`38.68`** | `37.64` | `38.42` (`+0.78` vs v2) | `38.22` |
| **`PQ Stuff`** | `38.63` | **`41.10`** (`+2.47`) | `39.52` | `42.70` | **`43.35`** (`+3.83`) | `43.05` |
| **`PQ Small`** | **`13.61`** | `11.52` (`-2.09`) | **`16.94`** | `15.53` | `14.64` (`-2.30`) | `14.44` |
| **`SQ / RQ Small`** | `45.78 / 18.91` | `46.30 / 15.76` | `51.53 / 23.67` | `53.34 / 21.64` | `53.01 / 19.95` | `52.88 / 19.68` |
| **`mIoU (panoptic)`** | `40.11` | **`41.82`** (`+1.71`) | `44.23` | `45.33` | **`46.03`** (`+1.80`) | `45.86` |
| **`bIoU`** | `59.89` | **`60.66`** (`+0.77`) | `61.15` | `61.50` | **`61.75`** (`+0.60`) | `61.50` (`-0.25`) |
| **`FPS / Params`** | `128.7 / 23.98M` | `100.6 / 24.86M` | `132.7 / 23.98M` | `89.7 (L4) / 24.81M` | `102.6 / 24.86M` | `70.8 / 24.86M` |

**Nhận định cốt lõi:**
- `v3` (`refiner_off`) đạt kỷ lục mới **`40.06% PQ`** (`+1.10%` vs Baseline, `+0.73%` vs `v2`), `PQ Stuff +3.83%`, `PQ Things` hồi mạnh `+0.78%` so với `v2`.
- Tuy nhiên, `v3` bộc lộ **3 nút thắt đã được chứng minh bằng log thật** (`metrics.csv`, `cm_pan_refiner_off/on.npy`, `per_class_eval_refiner_off/on.csv`):
  1. **Refiner `PointHead` v3 phản tác dụng:** kéo tụt `-0.23% PQ`, `-0.25% bIoU`, làm tăng `+976,689 px` VOID, mất `-96 TP` (`55%` do biến mất hẳn segment), và **61/90 lớp có `dTP == 0` vẫn tụt `SQ`** (`median ΔSQ = -0.0515`).
  2. **`PQ Small` tụt sâu (`-2.30%` vs Baseline):** toàn bộ mất mát nằm ở `RQ Small` (`19.95%` vs `23.67%`), trong khi `SQ Small` cao hơn Baseline (`53.01%` vs `51.53%`).
  3. **Sụt FPS & lỗi hệ thống:** `stem640` làm tụt `-22%` FPS nền; `benchmark_inference` phóng toàn bộ 200 query lên `640×640` làm phình VRAM `+0.23 GB`; epoch cuối (`ep=31`, `37.83%` val PQ) không được lưu checkpoint do `VAL_EVERY_N_EPOCHS=2`.

---

## 2. Chẩn Đoán Gốc Rễ & Thay Đổi Cụ Thể Từ `v3` Sang `v3.1`

### 2.1. Thay `PointHead` v3 bằng **Phương án A: `EdgeAwareUpsampler 160→320`**

**Vì sao `PointHead` v3 hỏng?**
- `loss_point` kẹt phẳng quanh `0.475` suốt 25 epoch (chiếm **`33.1%` tổng loss** ở ep 30 với `point_coefficient=2.0`) do 3 nguyên nhân: (a) nội suy `bilinear` trên nhãn GT nhị phân tạo sàn entropy `~0.084`, (b) `stem640` chỉ có 1 lớp `Conv 3×3` (`RF = 3×3 px`, mù ngữ cảnh), và (c) không `detach` `coarse` khiến mạng chính `24.8M` nuốt mất gradient thay cho `PointHead`.
- `PointHead` cộng/trừ tự do từng mask độc lập nên dễ đẩy cả 2 vật kề nhau xuống `< 0`, sinh khe VOID (`+977k px`) và xóa segment nhỏ.

![Trực quan hóa tại sao PointHead v3 gây lỗi vs Phương án A chỉnh biên sắc nét](assets/refiner_1_pixel_intuition.png)

**Cách `v3.1` (`EdgeAwareUpsampler`) giải quyết triệt để:**
- **`ImageGuide` chuyển sang `320×320` (`guide_mode="320"`):** bỏ `stem640`, dùng **2 lớp `Conv 3×3` tại `320×320` (`32ch`)** để đủ vùng nhìn phân biệt cạnh thật với vân nền, đồng thời giữ `fine_160 (64ch)` cho P1.
- **Tổ hợp lồi `3×3` dùng chung mọi mask:** ghép `fine_320 (32ch)` + `proj(upscaled_160.detach()) (32ch)` để dự đoán 9 trọng số `W = softmax(log_bilinear_prior + ΔW)` (lớp cuối `zero-init` → bước 0 trùng khớp 100% `bilinear`). Vì `W ≥ 0, ΣW = 1` và áp chung cho mọi mask, **bất khả thi về mặt toán học để sinh khe VOID hay xóa mất lõi vật thể**.
- **Train = Eval 100% & `detach()` sạch:** `loss_upsampler` tính BCE + Dice ở `320×320` trên `pred.detach()` với nhãn GT `mode="nearest"`, hạ `point_coefficient: 2.0 → 0.5`.

![So sánh kiến trúc Refiner: v3 hiện tại vs Phương án A vs Phương án B](assets/refiner_2_arch_compare.png)

---

### 2.2. Cân bằng lại `ADAPTIVE_MIN_SCALE` (`fast_dataset.py`)
- **Vấn đề ở `v2`/`v3`:** `FastPanopticTransforms` dùng `obj_areas.min()` với `min_obj_px_after_scale=12.0`, `cap=0.55`, `prob=1.0` → đa số ảnh ADE20K bị khóa ở `scale ∈ [0.55, 2.0]`, mất sạch pha zoom-out `[0.1, 0.55]` của Baseline (vốn biến vật vừa/lớn thành nguồn mẫu vật nhỏ dồi dào).
- **Sửa ở `v3.1`:** thêm **`adaptive_prob = 0.5`** (50% giữ nguyên LSJ `[0.1, 2.0]` như Baseline, 50% bật adaptive), đổi `min()` → phân vị **`p25`**, hạ `min_obj_px_after_scale: 12.0 → 8.0`, `floor: 0.20 → 0.10`, `cap: 0.55 → 0.35`.

### 2.3. Tinh gọn P3 Panoptic Aux (`dense_semantic_aux.py`, `eomt_full.py`)
- **Vấn đề ở `v3`:** nhánh `center` (Gaussian `sigma_min=1.2` ≈ đốm rộng `36 px` ở `640`) làm chập tâm các vật nhỏ sát nhau và có `loss_p3_center` đứng phẳng `0.44–0.50` suốt 25 epoch; lịch decay `5/6` (`ep 26→31`) quá trễ.
- **Sửa ở `v3.1`:** giữ nguyên `sem51` (`50 Stuff + 1 Thing` đang kéo `PQ Stuff +3.83%`), **tắt hẳn `center` (`center_weight = 0.0`)**, giữ nhẹ **`offset_weight = 0.5`** (tách biên 2 vật sát nhau mà không nhòe), đặt **`p3_sem_weight = 0.15`** và đẩy lịch decay sớm hơn về **`2/3` (`ep 21→31`)**.

### 2.4. Sửa hệ thống Eval, Lịch Val & Lưu Checkpoint (`eval_suite.py`, `train_runner.py`)
- Bật **`use_mask_pool = True`** (`MaskPoolClassRefiner`, `~0.3M` tham số, `gamma` zero-init): gom đặc trưng trực tiếp trên `upscaled_160` bên trong vùng mask dương của từng query bổ trợ `class_head` (giảm nhầm lớp cho cả `Things` nhỏ lẫn các cặp `Stuff` gần nhau).
- Áp dụng `AdaptiveValScheduleCallback` (`VAL_EVERY_N_EPOCHS = 3`, `VAL_DENSE_FROM_EPOCH = 26` → `14` lần val), `SAVE_EVERY_N_STEPS = 2500`, `USE_TORCH_COMPILE = True` cho GPU L4.
- Sửa `benchmark_inference`: đo đúng trên `K=20` ứng viên thay vì phóng toàn bộ 200 query lên `640×640`.
- Auto-detect `refiner_mode` (`upsampler` / `pointrend_v3` / `pointrend_v2`) và `use_mask_pool` từ checkpoint để giữ tương thích ngược hoàn toàn với checkpoint `v2` và `v3`.
- Lưu tường minh `final-epXX-pqXX.ckpt` sau `trainer.validate` cuối và cập nhật `pick_best_ckpt` nhận diện tự động, không còn bỏ sót epoch 31.

---

## 3. Bảng Tóm Tắt Thay Đổi Baseline vs `v3` vs `v3.1`

| Hạng mục | Baseline Masked | Ours `v3` | Ours `v3.1` (Mới) |
| :--- | :--- | :--- | :--- |
| **Scale Jittering** | LSJ `[0.1, 2.0]` cố định | Adaptive `min()`, `cap=0.55`, `prob=1.0` | Adaptive `p25`, `cap=0.35`, `floor=0.10`, **`prob=0.5`** |
| **`ImageGuide`** | Không có | `stem640` (1 lớp `3×3`, `16ch`) + `fine_160` | **`stem320` (2 lớp `3×3`, `32ch`)** + `fine_160` |
| **Refiner** | Không có | `PointHead` MLP `640×640`, 8,192 điểm, không detach | **`EdgeAwareUpsampler 160→320`** (tổ hợp lồi `3×3`, `detach`, zero-init) |
| **`point_coefficient` / GT** | — | `2.0` / nội suy `bilinear` | **`0.5`** / **`nearest`** |
| **P3 Aux (chỉ lúc train)** | Không có | `sem51 + center(10.0) + offset(1.0)`, `w=0.2`, decay `5/6` | **`sem51 + offset(0.5)` (`center=0`)**, `w=0.15`, **decay `2/3`** |
| **MaskPool (`class_head`)** | Không có | Không có | **`MaskPoolClassRefiner` (`160×160`, `gamma=0`)** |
| **Eval & Checkpoint cuối** | Standard / E3 | `benchmark` phóng 200q; sót ckpt `ep=31` | `benchmark` đúng `K=20`; val `3/1 (ep≥26)`; **tự lưu `final-ep*.ckpt`** |

---

## 4. Bằng Chứng Kiểm Chứng Thực Tế Trên CPU (100% Đã Chạy)

Mọi thay đổi đều đã được kiểm chứng trực tiếp bằng Python trên CPU trước khi đóng gói:

1. **`FastPanopticTransforms`:** `min_scale = 0.10`, `max_scale = 0.35`, tỷ lệ bật adaptive thực tế `51%` (khớp `adaptive_prob = 0.5`).
2. **Zero-init & Tổ hợp lồi (`EdgeAwareUpsampler`):** sai lệch tối đa so với `F.interpolate(..., mode='bilinear')` tại bước 0 = **`2.05e-04`**; sai số tổng trọng số `|ΣW - 1| = 1.79e-07`, mọi `W ≥ 0`.
3. **Chứng minh học sắc biên thực chất (không vô nghĩa):** trên bài toán biên chéo tổng hợp (lệch 1 ô lưới thô), sau **30 bước** tối ưu:
   - `Bilinear` chuẩn: `BCE = 0.1814`, `IoU = 0.8994`
   - `EdgeAwareUpsampler`: **`BCE = 0.0518` (`-71%`)**, **`IoU = 0.9979` (`+9.85%`)**.
4. **Kiểm tra `detach` (`loss_upsampler`):** `weight_net[-1].grad != 0`, trong khi `upscaled_160.grad = None` và `masks_queries_logits.grad = None`.
5. **P3 `PanopticAuxHead`:** `center = 0.0000`, `offset = 0.2133`, `sem51 = 5.0447`, gradient chảy bình thường về `upscaled_160`.
6. **Full `run_sanity_gate` (5/5 pass trên CPU):** Zero-init (`160=0.00e+00`, `cls=2.38e-07`, `up=2.94e-04`), `configure_optimizers` (`238` groups, `eps=1e-9`), `training_step` + `backward` + `grad flow`, `SKIP_DEAD_AUX_LOSS (4→3→1)`, và `eval_step`.
7. **`pick_best_ckpt` & Đóng gói:** nhận diện đúng `final-ep30-pq0.3783.ckpt`; `eomt_extensions.zip` (`54,646 bytes`, `10` file `extensions/*.py`) và `notebooks/active/Train_EoMT_ViTS_SettingB_v3_1_Final.ipynb` (`8` cells) đã sẵn sàng chạy.
