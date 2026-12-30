# Improving EoMT ViT-S for ADE20K Panoptic Segmentation

**CS431 — Deep Learning Techniques & Applications (UIT – VNUHCM)**

This repository contains the modular extensions, training/evaluation notebooks, and experimental reports for improving **Encoder-only Mask Transformer (EoMT ViT-S)** on **ADE20K Panoptic Segmentation** (`640×640`, `150` classes: `100 Things + 50 Stuff`, `2,000` validation images).

> Note: Large model checkpoints, datasets, and full raw logs are excluded from Git. Checkpoints and full experiment artifacts are available upon request.

## Key Result

| Configuration (`EoMT ViT-S`, `31 epochs`, Kirillov `eval_suite.py`) | Eval Mode | `PQ All` | `PQ Things` | `PQ Stuff` | `PQ Small` | `mIoU_pan` | `bIoU` | `FPS` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline Masked *(EoMT Official)* | Standard | `35.99` | `34.68` | `38.63` | `13.61` | `40.11` | `59.89` | `132.7` *(5070Ti)* |
| Baseline Masked *(EoMT Official)* | `Eff. Score + Small Rescue` | `38.96` | `38.68` | `39.52` | `16.94` | `44.23` | `61.15` | `132.7` *(5070Ti)* |
| Dense Panoptic Aux (`5/6` decay) + Opt Tuning | `Eff. Score` *(Refiner OFF)* | `40.06` | `38.42` | `43.35` | `14.64` | **`46.03`** | **`61.75`** | `102.6` *(RTX)* |
| **Final: ViT Fusion + ImageGuide + MaskPool + Offset-Only Aux (`5/6`) + Selective Upsampler** | **`Eff. Score` *(Selective)*** | **`40.17`** | **`38.55`** | **`43.40`** | **`14.94`** | `45.41` | `61.66` | **`72.8`** *(L4)* |

- **`+4.18% PQ All`** over Baseline Masked (Standard), **`+1.21% PQ All`** over Baseline Masked + `Eff. Score + Small Rescue`.
- Only **`+1.02M` inference parameters** (`23.98M → 25.00M`), **`0.34 GB` peak VRAM** on Colab L4.

## Architecture & Research Contributions

1. **Multi-layer ViT Feature Fusion (`[2, 5, 8, 11]`) + `ImageGuide` Edge Stem (`320→160`):** Zero-initialized (`γ = 0`) residual fusion from intermediate Transformer blocks plus RGB edge guidance before mask decoding.
2. **`MaskPool` before Classification Head:** Pools `160×160` features inside `mask_logits > 0` (`detach()`ed) to reduce class confusion on Things queries.
3. **Training-only Dense Panoptic Aux (Offset-Only, `5/6` Decay) + Adaptive Small-Object Sampling:** Removes stalled center loss (`center_weight = 0.0`), cutting offset error by **`38%`** (`0.314 → 0.194` at Ep 18) and keeping auxiliary supervision active through `5/6` of training.
4. **`Selective EdgeAwareUpsampler (160→320)`:** Replaces `PointHead` refiner (which degraded both `PQ` and `bIoU` by creating `VOID` pixels) with a convex `3×3` combination applied selectively to small Things (`area_160 ≤ 128 px²`), preserving `Stuff` boundaries and `0` artificial `VOID` gaps.
5. **Diagnostics & Optimization:** `skip_dead_aux` (`0.84 → 1.39 step/s`), tuned `AdamW eps = 1e-9` & `gradient_clip_val = 0.1` to prevent gradient starvation on newly initialized modules, and unified Kirillov evaluation (`eval_suite.py`).

## Qualitative Diagnostics

### Edge-aware upsampler delta `|σ(320) − σ(bilinear)|`
![Edge-aware upsampler delta](assets/upsampler_edge_diff.png)

### ADE20K Panoptic Predictions
![Qualitative Case 0](assets/qual_case_0.png)

## Repository Structure

```text
.
├── eomt_extensions/                 # Modular PyTorch extensions & Kirillov eval suite
│   ├── eomt_full.py                 # Integrated EoMT model with extensions
│   ├── vit_fusion.py                # Multi-layer ViT fusion (zero-init gate)
│   ├── mask_pool.py                 # Detached mask pooling before class head
│   ├── dense_semantic_aux.py        # Training-only dense panoptic/offset aux head
│   ├── edge_and_pointrend.py        # EdgeAwareUpsampler & PointHead baseline
│   ├── small_obj_sampling.py        # Adaptive small-object point sampling
│   ├── train_runner.py              # Training loop & optimizer tuning
│   ├── eval_suite.py                # Unified Kirillov PQ / SQ / RQ / mIoU / bIoU eval
│   └── fast_dataset.py              # ADE20K dataset loader
├── notebooks/active/
│   ├── Train_EoMT_ViTS_Baseline_Masked_31ep.ipynb
│   ├── Train_EoMT_ViTS_SettingB_v3_1_Final.ipynb
│   └── Eval_EoMT_ViTS_Diagnostic.ipynb
├── docs/
│   ├── BaoCao_TongKet_CS431_Final.md   # Full experimental & ablation report (Vietnamese)
│   └── BaoCao_CaiTien_v3_1.md          # Diagnostic report: v3 -> v3.1
└── assets/                             # Qualitative & diagnostic visualizations
```

## Full Reports

- [Full Experimental & Ablation Report (`BaoCao_TongKet_CS431_Final.md`)](docs/BaoCao_TongKet_CS431_Final.md)
- [v3 → v3.1 Diagnostic Report (`BaoCao_CaiTien_v3_1.md`)](docs/BaoCao_CaiTien_v3_1.md)

## Known Limitations

- Small-object `RQ Small` (`14.94–15.12%`) still trails Baseline Masked + Effective Score (`16.94%`), suggesting query-conditioned upsampling or higher-resolution feature maps for small Things as a next step.
