import gc
import glob
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from scipy.ndimage import binary_erosion
from tqdm.auto import tqdm

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from models.vit import ViT
from extensions.edge_and_pointrend import fast_guided_filter_masks, select_candidate_queries
from extensions.eomt_full import EoMTFull, MaskClassificationPanopticFull, compute_panoptic_segment_stats
from extensions.fast_dataset import FastADE20KPanoptic


ADE20K_CLASSES = [
    "wall", "building", "sky", "floor", "tree", "ceiling", "road", "bed", "windowpane", "grass",
    "cabinet", "sidewalk", "person", "earth", "door", "table", "mountain", "plant", "curtain", "chair",
    "car", "water", "painting", "sofa", "shelf", "house", "sea", "mirror", "rug", "field",
    "armchair", "seat", "fence", "desk", "rock", "wardrobe", "lamp", "bathtub", "railing", "cushion",
    "base", "box", "column", "signboard", "chest of drawers", "counter", "sand", "sink", "skyscraper", "fireplace",
    "refrigerator", "grandstand", "path", "stairs", "runway", "case", "pool table", "pillow", "screen door", "stairway",
    "river", "bridge", "bookcase", "blind", "coffee table", "toilet", "flower", "book", "hill", "bench",
    "countertop", "stove", "palm", "kitchen island", "computer", "swivel chair", "boat", "bar", "arcade machine", "hovel",
    "bus", "towel", "light", "truck", "tower", "chandelier", "awning", "streetlight", "booth", "television receiver",
    "airplane", "dirt track", "apparel", "pole", "land", "bannister", "escalator", "ottoman", "bottle", "buffet",
    "poster", "stage", "van", "ship", "fountain", "conveyer belt", "canopy", "washer", "plaything", "swimming pool",
    "stool", "barrel", "basket", "waterfall", "tent", "bag", "minibike", "cradle", "oven", "ball",
    "food", "step", "tank", "trade name", "microwave", "pot", "animal", "bicycle", "lake", "dishwasher",
    "screen", "blanket", "sculpture", "hood", "sconce", "vase", "traffic light", "tray", "ashcan", "fan",
    "pier", "crt screen", "plate", "monitor", "bulletin board", "shower", "radiator", "glass", "clock", "flag",
]


@torch.no_grad()
def _compute_boundary_iou_torch(
    pred_t: torch.Tensor,
    gt_t: torch.Tensor,
    ignore_idx: int = 150,
    ratio: float = 0.02,
) -> float:
    """Phiên bản tách chiều 1D max_pool2d trên GPU (tương đương 100% scipy binary_erosion border_value=0)."""
    h, w = gt_t.shape
    d = max(1, int(round(ratio * math.hypot(h, w))))
    valid = gt_t != ignore_idx
    classes = torch.unique(gt_t[valid])
    num_cls = int(classes.numel())
    if num_cls == 0:
        return float("nan")
    gt_eq = gt_t[None] == classes[:, None, None]
    pr_eq = (pred_t[None] == classes[:, None, None]) & valid[None]
    both = torch.cat([gt_eq, pr_eq], dim=0)  # (2C, H, W)
    inv = (~both).to(torch.float16 if gt_t.is_cuda else torch.float32)[None]
    inv = F.pad(inv, (d, d, 0, 0), value=1.0)
    inv = F.max_pool2d(inv, kernel_size=(1, 2 * d + 1), stride=1, padding=0)
    inv = F.pad(inv, (0, 0, d, d), value=1.0)
    inv = F.max_pool2d(inv, kernel_size=(2 * d + 1, 1), stride=1, padding=0)
    eroded = inv[0] < 0.5
    bnd = both ^ eroded
    gt_b, pr_b = bnd[:num_cls], bnd[num_cls:]
    inter = int((gt_b & pr_b).sum().item())
    union = int((gt_b | pr_b).sum().item())
    return float(inter / union) if union > 0 else float("nan")


def compute_boundary_iou_image(
    pred_sem: Union[np.ndarray, torch.Tensor],
    gt_sem: Union[np.ndarray, torch.Tensor],
    ignore_idx: int = 150,
    ratio: float = 0.02,
) -> float:
    if torch.cuda.is_available():
        gt_t = gt_sem.to(device="cuda", dtype=torch.int64) if torch.is_tensor(gt_sem) else torch.as_tensor(gt_sem, device="cuda", dtype=torch.int64)
        pr_t = pred_sem.to(device="cuda", dtype=torch.int64) if torch.is_tensor(pred_sem) else torch.as_tensor(pred_sem, device="cuda", dtype=torch.int64)
        return _compute_boundary_iou_torch(pr_t, gt_t, ignore_idx=ignore_idx, ratio=ratio)

    pred_np = pred_sem.detach().cpu().numpy() if torch.is_tensor(pred_sem) else pred_sem
    gt_np = gt_sem.detach().cpu().numpy() if torch.is_tensor(gt_sem) else gt_sem
    h, w = gt_np.shape
    d = max(1, int(round(ratio * math.hypot(h, w))))
    struct = np.ones((2 * d + 1, 2 * d + 1), dtype=bool)
    classes = np.unique(gt_np)
    classes = classes[classes != ignore_idx]
    if len(classes) == 0:
        return float("nan")
    inter_sum, union_sum = 0, 0
    valid = gt_np != ignore_idx
    for c in classes:
        gt_c = gt_np == c
        pr_c = (pred_np == c) & valid
        gt_b = gt_c ^ binary_erosion(gt_c, structure=struct, border_value=0)
        pr_b = pr_c ^ binary_erosion(pr_c, structure=struct, border_value=0)
        inter_sum += int(np.logical_and(gt_b, pr_b).sum())
        union_sum += int(np.logical_or(gt_b, pr_b).sum())
    return float(inter_sum / union_sum) if union_sum > 0 else float("nan")


@torch.no_grad()
def benchmark_inference(pl_model, refiner_on: bool, n_warmup: int = 10, n_iters: int = 40) -> Tuple[float, float, float]:
    dev = next(pl_model.parameters()).device
    dummy = torch.randint(0, 256, (1, 3, 640, 640), device=dev, dtype=torch.uint8)
    use_cuda = dev.type == "cuda"
    native_bf16 = use_cuda and torch.cuda.get_device_capability(dev)[0] >= 8 and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if native_bf16 else torch.float16

    if use_cuda:
        torch.cuda.reset_peak_memory_stats(dev)
        torch.cuda.synchronize(dev)

    is_upsampler = (
        getattr(pl_model.network, "refiner_mode", None) == "upsampler"
        and pl_model.network.ext_refiner is not None
        and pl_model.network.ext_refiner.upsampler is not None
    )
    pl_model.network.eval_refiner = refiner_on and (not is_upsampler)
    pl_model.network._refiner_valid_sizes = [(640, 640)]

    def _run_once():
        ml_list, _ = pl_model(dummy)
        if refiner_on and is_upsampler:
            ml_k = ml_list[-1][0, :20]  # Benchmark thực tế trên K=20 ứng viên thay vì 200 query
            f320 = pl_model.network._last_guide_feat[0]
            u160 = pl_model.network._last_upscaled
            _ = pl_model.network.ext_refiner.refine_kept_upsampler(ml_k, f320, u160)

    for _ in range(n_warmup):
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
            _run_once()
    if use_cuda:
        torch.cuda.synchronize(dev)

    t0 = time.perf_counter()
    for _ in range(n_iters):
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
            _run_once()
    if use_cuda:
        torch.cuda.synchronize(dev)
    elapsed = max(1e-6, time.perf_counter() - t0)
    peak_gb = (torch.cuda.max_memory_allocated(dev) / (1024 ** 3)) if use_cuda else 0.0
    del dummy
    if use_cuda:
        torch.cuda.empty_cache()
    return n_iters / elapsed, (elapsed / n_iters) * 1000.0, peak_gb


def to_per_pixel_preds_panoptic_unified(
    cand_masks_list: List[torch.Tensor],
    cand_indices_list: Optional[List[torch.Tensor]],
    class_logits: torch.Tensor,
    stuff_classes_local: List[int],
    num_classes: int = 150,
    mask_thresh: float = 0.80,
    overlap_thresh: float = 0.80,
    use_e3: bool = True,
    e3_alpha: float = 0.75,
    e3_thresh: float = 0.68,
    e3_overlap: float = 0.70,
    small_rescue: bool = True,
    small_score_min: float = 0.40,
    small_obj_min: float = 0.80,
    small_sharp_min: float = 0.75,
    small_area_range: Tuple[int, int] = (16, 1024),
    small_overlap_thresh: float = 0.60,
    use_guided_upsample: bool = False,
    orig_imgs_rgb: Optional[List[torch.Tensor]] = None,
    overlap_by_final_area: bool = False,
) -> List[torch.Tensor]:
    """Hợp nhất hậu xử lý E3 + Small Rescue + Guided Filter (tùy chọn).
    Hỗ trợ cả mask thưa đã lọc trước K ứng viên (cand_indices_list != None) lẫn full 200 query.
    """
    probs = class_logits.softmax(dim=-1)
    p_no_obj = probs[:, :, -1]
    fg_scores, fg_classes = probs[:, :, :-1].max(dim=-1)
    top_scores, top_classes = probs.max(dim=-1)
    s_set = set(int(c) for c in stuff_classes_local)
    preds_list = []

    for i in range(len(cand_masks_list)):
        ml_i = cand_masks_list[i]
        H, W = ml_i.shape[-2], ml_i.shape[-1]
        preds = -torch.ones((H, W, 2), dtype=torch.long, device=class_logits.device)
        preds[:, :, 0] = num_classes
        if ml_i.shape[0] == 0:
            preds_list.append(preds)
            continue

        if cand_indices_list is not None:
            q_ids = cand_indices_list[i].to(class_logits.device)
        else:
            q_ids = torch.arange(ml_i.shape[0], device=class_logits.device)

        masks = ml_i.sigmoid()
        if use_guided_upsample and orig_imgs_rgb is not None:
            img_01 = orig_imgs_rgb[i].to(device=masks.device, dtype=torch.float32) / 255.0
            masks = fast_guided_filter_masks(img_01, masks, radius=2, eps=1e-3)

        top_s_i = top_scores[i, q_ids]
        top_c_i = top_classes[i, q_ids]
        fg_s_i = fg_scores[i, q_ids]
        fg_c_i = fg_classes[i, q_ids]
        p_no_i = p_no_obj[i, q_ids]

        if use_e3:
            cls_lb = e3_thresh ** (1.0 / e3_alpha)
            cand_e3 = top_c_i.ne(num_classes) & (top_s_i > cls_lb)
            eff_scores = masks.new_zeros(len(q_ids))
            if bool(cand_e3.any().item()):
                sub_idx = torch.where(cand_e3)[0]
                mq = masks[sub_idx]
                fg_q = mq >= 0.5
                cnt_q = fg_q.flatten(1).sum(1)
                sum_q = torch.where(fg_q, mq, mq.new_zeros(())).flatten(1).sum(1)
                mask_scores = torch.where(cnt_q > 0, sum_q / cnt_q.clamp(min=1), masks.new_zeros(len(sub_idx)))
                eff_scores[sub_idx] = (top_s_i[sub_idx].clamp(min=1e-6) ** e3_alpha) * (
                    mask_scores.clamp(min=1e-6) ** (1.0 - e3_alpha)
                )
            cur_thresh, cur_overlap = e3_thresh, e3_overlap
        else:
            eff_scores = top_s_i
            cur_thresh, cur_overlap = mask_thresh, overlap_thresh

        keep = top_c_i.ne(num_classes) & (eff_scores > cur_thresh)
        segment_id = 0
        stuff_segment_ids: Dict[int, int] = {}
        thing_occupied = torch.zeros((H, W), dtype=torch.bool, device=class_logits.device)

        if bool(keep.any().item()):
            segments = -torch.ones((H, W), dtype=torch.long, device=class_logits.device)
            kept_masks = masks[keep]
            kept_scores = eff_scores[keep]
            mask_ids = (kept_scores[:, None, None] * kept_masks).argmax(0)
            k_arange = torch.arange(len(kept_masks), device=class_logits.device)[:, None, None]
            orig_masks = kept_masks >= 0.5
            new_masks = mask_ids[None] == k_arange
            final_masks = orig_masks & new_masks
            orig_areas = orig_masks.flatten(1).sum(1).tolist()
            new_areas = new_masks.flatten(1).sum(1).tolist()
            final_areas = final_masks.flatten(1).sum(1).tolist()
            segment_and_class_ids = []

            for k, class_id in enumerate(top_c_i[keep].tolist()):
                orig_area = orig_areas[k]
                ratio_area = final_areas[k] if overlap_by_final_area else new_areas[k]
                if orig_area == 0 or new_areas[k] == 0 or final_areas[k] == 0 or (ratio_area / orig_area < cur_overlap):
                    continue
                if class_id in s_set:
                    if class_id in stuff_segment_ids:
                        segments[final_masks[k]] = stuff_segment_ids[class_id]
                        continue
                    stuff_segment_ids[class_id] = segment_id
                segments[final_masks[k]] = segment_id
                segment_and_class_ids.append((segment_id, class_id))
                segment_id += 1

            if segment_and_class_ids:
                cls_lut = torch.full((segment_id + 1,), num_classes, dtype=torch.long, device=class_logits.device)
                is_th_lut = torch.zeros((segment_id + 1,), dtype=torch.bool, device=class_logits.device)
                for sid, cid in segment_and_class_ids:
                    cls_lut[sid + 1] = cid
                    if cid not in s_set:
                        is_th_lut[sid + 1] = True
                preds[:, :, 1] = torch.where(segments >= 0, segments, preds[:, :, 1])
                preds[:, :, 0] = cls_lut[segments + 1]
                thing_occupied = is_th_lut[segments + 1]

        if small_rescue:
            cand_mask = (~keep) & (fg_s_i >= small_score_min) & ((1.0 - p_no_i) >= small_obj_min)
            if bool(cand_mask.any().item()):
                cand_locs = torch.where(cand_mask)[0]
                cids = fg_c_i[cand_locs].tolist()
                valid_locs = [idx for idx, cid in zip(cand_locs.tolist(), cids) if cid not in s_set]
                if valid_locs:
                    min_a, max_a = small_area_range
                    om_all = masks[valid_locs] >= 0.5
                    areas_all = om_all.flatten(1).sum(1).tolist()
                    rescued = []
                    for pos, (loc_idx, area) in enumerate(zip(valid_locs, areas_all)):
                        if area < min_a or area >= max_a:
                            continue
                        om = om_all[pos]
                        sharpness = float(masks[loc_idx][om].mean().item())
                        if sharpness < small_sharp_min:
                            continue
                        rescued.append((float(fg_s_i[loc_idx].item()) * sharpness, int(fg_c_i[loc_idx].item()), om, area))

                    rescued.sort(key=lambda x: x[0], reverse=True)
                    for _, cid, om, area in rescued:
                        avail = om & (~thing_occupied)
                        avail_area = int(avail.sum().item())
                        if avail_area < min_a or (avail_area / area) < small_overlap_thresh:
                            continue
                        preds[:, :, 0] = torch.where(avail, cid, preds[:, :, 0])
                        preds[:, :, 1] = torch.where(avail, segment_id, preds[:, :, 1])
                        thing_occupied |= avail
                        segment_id += 1

        preds_list.append(preds)
    return preds_list


def _update_pq_buckets_vectorized(pred_pp: Union[np.ndarray, torch.Tensor], gt_pp: Union[np.ndarray, torch.Tensor], pq_stats: dict, cm_pan: np.ndarray, num_classes: int = 150):
    cm_img, co, g_areas, p_areas, g_cls, p_cls, g_void, p_void, G, P = compute_panoptic_segment_stats(
        pred_pp, gt_pp, num_classes=num_classes
    )
    cm_pan += cm_img

    def _bucket_of(area: int) -> str:
        if area < 1024:
            return "small"
        if area < 9216:
            return "medium"
        return "large"

    matched_g, matched_p = set(), set()
    for pi in range(1, P):
        pc = int(p_cls[pi])
        pa = int(p_areas[pi])
        if pa == 0 or not (0 <= pc < num_classes):
            continue
        for gi in range(1, G):
            if gi in matched_g or int(g_cls[gi]) != pc:
                continue
            inter = int(co[gi, pi])
            if inter == 0:
                continue
            ga = int(g_areas[gi])
            iou = inter / (pa + ga - inter)
            if iou > 0.5:
                matched_g.add(gi)
                matched_p.add(pi)
                for bk in ("all", _bucket_of(ga)):
                    pq_stats[bk]["tp"][pc] += 1.0
                    pq_stats[bk]["iou"][pc] += iou
                break

    for gi in range(1, G):
        gc = int(g_cls[gi])
        ga = int(g_areas[gi])
        if gi in matched_g or ga == 0 or not (0 <= gc < num_classes):
            continue
        if g_void[gi] / max(1, ga) > 0.5:
            continue
        for bk in ("all", _bucket_of(ga)):
            pq_stats[bk]["fn"][gc] += 1.0

    for pi in range(1, P):
        pc = int(p_cls[pi])
        pa = int(p_areas[pi])
        if pi in matched_p or pa == 0 or not (0 <= pc < num_classes):
            continue
        if p_void[pi] / max(1, pa) > 0.5:
            continue
        for bk in ("all", _bucket_of(pa)):
            pq_stats[bk]["fp"][pc] += 1.0


def _summarize_pq(stat: dict, mask: np.ndarray) -> Tuple[float, float, float]:
    denom = stat["tp"] + 0.5 * stat["fp"] + 0.5 * stat["fn"]
    valid = (denom > 0) & mask
    if not valid.any():
        return 0.0, 0.0, 0.0
    pq = float((stat["iou"][valid] / denom[valid]).mean()) * 100.0
    rq = float((stat["tp"][valid] / denom[valid]).mean()) * 100.0
    sq = float(np.where(stat["tp"][valid] > 0, stat["iou"][valid] / np.maximum(stat["tp"][valid], 1.0), 0.0).mean()) * 100.0
    return pq, sq, rq


@torch.no_grad()
def run_full_eval(
    ckpt_path: str,
    cfg: dict,
    stuff_classes: List[int],
    val_loader,
    refiner_on: bool = True,
    use_e3: bool = True,
    small_rescue: bool = True,
    use_guided_upsample: bool = False,
    refiner_small_only: bool = False,
    device: Optional[torch.device] = None,
    save_details_dir: Optional[str] = None,
    pass_tag: str = "",
) -> dict:
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    comp = cfg["components"]
    is_setting_b = cfg.get("attn_setting") == "B_masked_anneal"

    ckpt_obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = {k.replace("._orig_mod", ""): v for k, v in ckpt_obj.get("state_dict", ckpt_obj).items()}

    sd_has_upsampler = any("ext_refiner.upsampler." in k for k in sd.keys())
    sd_has_refiner_v3 = any("stem640" in k or "query_proj" in k for k in sd.keys())
    if sd_has_upsampler:
        refiner_mode = "upsampler"
        refiner_v3 = False
    elif sd_has_refiner_v3:
        refiner_mode = "pointrend_v3"
        refiner_v3 = True
    else:
        refiner_mode = str(cfg.get("refiner_mode", comp.get("refiner_mode", "pointrend_v2")))
        refiner_v3 = (refiner_mode == "pointrend_v3")

    sd_has_p3_panoptic = any("ext_sem_head.sem_head" in k for k in sd.keys())
    if "p3_panoptic_aux" in cfg:
        p3_panoptic_aux = bool(cfg["p3_panoptic_aux"])
    elif "p3_panoptic_aux" in comp:
        p3_panoptic_aux = bool(comp["p3_panoptic_aux"])
    else:
        p3_panoptic_aux = sd_has_p3_panoptic
    if any("ext_sem_head." in k for k in sd.keys()) and p3_panoptic_aux != sd_has_p3_panoptic:
        print(
            f"[Eval WARN] Config p3_panoptic_aux={p3_panoptic_aux} != ckpt ({sd_has_p3_panoptic}) -> tự khớp theo ckpt.",
            flush=True,
        )
        p3_panoptic_aux = sd_has_p3_panoptic

    sd_has_mask_pool = any("ext_mask_pool." in k for k in sd.keys())
    if "use_mask_pool" in cfg:
        use_mask_pool = bool(cfg["use_mask_pool"])
    elif "use_mask_pool" in comp:
        use_mask_pool = bool(comp["use_mask_pool"])
    else:
        use_mask_pool = sd_has_mask_pool
    if any("ext_mask_pool." in k for k in sd.keys()) and use_mask_pool != sd_has_mask_pool:
        print(
            f"[Eval WARN] Config use_mask_pool={use_mask_pool} != ckpt ({sd_has_mask_pool}) -> tự khớp theo ckpt.",
            flush=True,
        )
        use_mask_pool = sd_has_mask_pool

    encoder = ViT(backbone_name="vit_small_patch14_reg4_dinov2", img_size=(640, 640), ckpt_path="skip")
    net = EoMTFull(
        encoder=encoder,
        num_classes=150,
        num_q=200,
        num_blocks=3,
        masked_attn_enabled=is_setting_b,
        use_vit_fusion=comp["vit_fusion"],
        use_p1=comp["image_guide_p1"],
        use_pointrend=comp["pointrend_refiner"],
        use_p3=comp["p3_dense_sem"],
        refiner_keep_thresh=comp.get("refiner_keep_thresh", 0.80),
        refiner_align_small_rescue=small_rescue,
        eval_refiner=False,  # Tự gọi refine_kept_single trực tiếp trên K ứng viên ở vòng lặp bên dưới
        eval_last_layer_only=True,
        refiner_v3=refiner_v3,
        refiner_mode=refiner_mode,
        p3_panoptic_aux=p3_panoptic_aux,
        use_mask_pool=use_mask_pool,
        stuff_classes=stuff_classes,
    )
    pl_model = MaskClassificationPanopticFull(
        network=net,
        img_size=(640, 640),
        num_classes=150,
        stuff_classes=stuff_classes,
        attn_mask_annealing_enabled=is_setting_b,
        ckpt_path=None,
        load_ckpt_class_head=False,
        p3_panoptic_aux=p3_panoptic_aux,
        use_mask_pool=use_mask_pool,
    )
    missing, unexpected = pl_model.load_state_dict(sd, strict=False)
    print(
        f"Loaded ckpt (refiner={refiner_on}, v3={refiner_v3}, p3_pan={p3_panoptic_aux}, mask_pool={use_mask_pool}, guided={use_guided_upsample}) | "
        f"missing={len(missing)}, unexpected={len(unexpected)}",
        flush=True,
    )

    pl_model = pl_model.to(dev).eval()
    if is_setting_b:
        pl_model.network.attn_mask_probs.zero_()
        pl_model.network.masked_attn_enabled = False

    fps, latency_ms, peak_vram = benchmark_inference(pl_model, refiner_on=refiner_on)
    pl_model.network.eval_refiner = False  # Tắt full-200 refine trong forward, dùng K-only refine_kept_single bên dưới

    use_cuda = dev.type == "cuda"
    native_bf16 = use_cuda and torch.cuda.get_device_capability(dev)[0] >= 8 and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if native_bf16 else torch.float16
    e3_cls_lb = (0.68 ** (1.0 / 0.75)) if use_e3 else None

    buckets = ("all", "small", "medium", "large")
    pq_stats = {
        b: {"tp": np.zeros(150), "fp": np.zeros(150), "fn": np.zeros(150), "iou": np.zeros(150)}
        for b in buckets
    }
    cm_pan = np.zeros((150, 151), dtype=np.int64)
    cm_soft = np.zeros((150, 150), dtype=np.int64)
    biou_scores: List[float] = []

    with torch.inference_mode():
        for imgs, targets in tqdm(val_loader, desc=f"Eval refiner={refiner_on} guided={use_guided_upsample}"):
            imgs_dev = [im.to(dev) for im in imgs]
            tgts_dev = [{k: v.to(dev) if torch.is_tensor(v) else v for k, v in t.items()} for t in targets]
            img_sizes = [im.shape[-2:] for im in imgs_dev]
            valid_sizes = [pl_model.scale_img_size_instance_panoptic(sz) for sz in img_sizes]
            t_imgs = pl_model.resize_and_pad_imgs_instance_panoptic(imgs_dev)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                ml_list, cl_list = pl_model(t_imgs)

            ml_160 = ml_list[-1].float()
            cl_last = cl_list[-1].float()
            guide_feat = pl_model.network._last_guide_feat
            query_emb = getattr(pl_model.network, "_last_query_emb", None)

            # 1) Semantic soft mIoU: tính einsum ở 160x160 trước rồi mới phóng 150 kênh về (H_orig, W_orig)
            sem_160 = torch.einsum("bqhw,bqc->bchw", ml_160.sigmoid(), cl_last.softmax(-1)[..., :-1])

            # 2) Lọc trước K ứng viên ngay tại 160x160 cho CẢ Refiner ON lẫn Refiner OFF!
            cand_masks_rev: List[torch.Tensor] = []
            cand_indices: List[torch.Tensor] = []
            target_hw = tuple(pl_model.img_size)
            for i in range(len(imgs_dev)):
                keep_i, fg_s_i = select_candidate_queries(
                    cl_last[i],
                    keep_thresh=comp.get("refiner_keep_thresh", 0.80),
                    align_small_rescue=small_rescue,
                    e3_cls_lb=e3_cls_lb,
                )
                q_idx = torch.where(keep_i)[0]
                cand_indices.append(q_idx)
                sh, sw = valid_sizes[i]
                oh, ow = img_sizes[i]
                if len(q_idx) == 0:
                    cand_masks_rev.append(ml_160.new_empty((0, oh, ow)))
                    continue
                mk_160 = ml_160[i, q_idx]
                if refiner_on and pl_model.network.ext_refiner is not None and guide_feat is not None:
                    if refiner_mode == "upsampler" and pl_model.network.ext_refiner.upsampler is not None:
                        f320_i = guide_feat[0][i : i + 1] if isinstance(guide_feat, tuple) else guide_feat[i : i + 1]
                        u160_i = pl_model.network._last_upscaled[i : i + 1]
                        if refiner_small_only:
                            pred_cls = cl_last[i, q_idx, :-1].argmax(dim=-1)
                            stuff_t = torch.as_tensor(list(stuff_classes), device=pred_cls.device, dtype=pred_cls.dtype)
                            is_stuff = torch.isin(pred_cls, stuff_t)
                            area_160 = (mk_160 > 0).flatten(1).sum(dim=1)
                            sm_mask = (~is_stuff) & (area_160 <= 128)
                            mk_640 = F.interpolate(mk_160[:, None], size=target_hw, mode="bilinear", align_corners=False)[:, 0]
                            if bool(sm_mask.any().item()):
                                mk_320_sm = pl_model.network.ext_refiner.refine_kept_upsampler(mk_160[sm_mask], f320_i, u160_i)
                                mk_640[sm_mask] = F.interpolate(
                                    mk_320_sm[:, None], size=target_hw, mode="bilinear", align_corners=False
                                )[:, 0]
                        else:
                            mk_320 = pl_model.network.ext_refiner.refine_kept_upsampler(mk_160, f320_i, u160_i)
                            mk_640 = F.interpolate(mk_320[:, None], size=target_hw, mode="bilinear", align_corners=False)[:, 0]
                    else:
                        fine_i = (
                            (guide_feat[0][i : i + 1], guide_feat[1][i : i + 1])
                            if isinstance(guide_feat, tuple)
                            else guide_feat[i : i + 1]
                        )
                        q_emb_k = query_emb[i, q_idx] if query_emb is not None else None
                        mk_640 = pl_model.network.ext_refiner.refine_kept_single(
                            mk_160,
                            fg_s_i[q_idx],
                            fine_i,
                            valid_hw=(sh, sw),
                            query_emb_k=q_emb_k,
                            target_hw=target_hw,
                        )
                        if mk_640.shape[-2:] != target_hw:
                            mk_640 = F.interpolate(
                                mk_640[:, None], size=target_hw, mode="bilinear", align_corners=False
                            )[:, 0]
                else:
                    mk_640 = F.interpolate(mk_160[:, None], size=target_hw, mode="bilinear", align_corners=False)[:, 0]
                mk_crop = mk_640[:, :sh, :sw]
                mk_orig = F.interpolate(mk_crop[None], size=(oh, ow), mode="bilinear", align_corners=False)[0]
                cand_masks_rev.append(mk_orig)

            pp_preds = to_per_pixel_preds_panoptic_unified(
                cand_masks_rev,
                cand_indices,
                cl_last,
                stuff_classes,
                num_classes=150,
                use_e3=use_e3,
                small_rescue=small_rescue,
                use_guided_upsample=use_guided_upsample,
                orig_imgs_rgb=imgs_dev,
            )
            pp_tgts = pl_model.to_per_pixel_targets_panoptic(tgts_dev)

            for i in range(len(imgs_dev)):
                sh, sw = valid_sizes[i]
                oh, ow = img_sizes[i]
                _update_pq_buckets_vectorized(pp_preds[i], pp_tgts[i], pq_stats, cm_pan, num_classes=150)

                gt_cat_t = pp_tgts[i][:, :, 0]
                valid_t = (gt_cat_t >= 0) & (gt_cat_t < 150)
                if bool(valid_t.any().item()):
                    sem_crop = F.interpolate(sem_160[i : i + 1], size=pl_model.img_size, mode="bilinear", align_corners=False)[0, :, :sh, :sw]
                    sem_orig = F.interpolate(sem_crop[None], size=(oh, ow), mode="bilinear", align_corners=False)[0]
                    pred_soft_t = sem_orig.argmax(0)
                    cm_soft += torch.bincount(
                        gt_cat_t[valid_t].to(torch.int64) * 150 + pred_soft_t[valid_t].to(torch.int64),
                        minlength=150 * 150,
                    ).reshape(150, 150).cpu().numpy()

                pr_cat_t = pp_preds[i][:, :, 0]
                biou_img = compute_boundary_iou_image(
                    torch.where(pr_cat_t < 150, pr_cat_t, 150),
                    torch.where(valid_t, gt_cat_t, 150),
                    ignore_idx=150,
                )
                if not math.isnan(biou_img):
                    biou_scores.append(biou_img)

    all_mask = np.ones(150, dtype=bool)
    stuff_mask = np.zeros(150, dtype=bool)
    for c in stuff_classes:
        stuff_mask[int(c)] = True
    thing_mask = ~stuff_mask

    pq_all, sq_all, rq_all = _summarize_pq(pq_stats["all"], all_mask)
    pq_small, sq_small, rq_small = _summarize_pq(pq_stats["small"], thing_mask)
    pq_med, sq_med, rq_med = _summarize_pq(pq_stats["medium"], thing_mask)
    pq_large, sq_large, rq_large = _summarize_pq(pq_stats["large"], thing_mask)
    pq_th, sq_th, rq_th = _summarize_pq(pq_stats["all"], thing_mask)
    pq_st, sq_st, rq_st = _summarize_pq(pq_stats["all"], stuff_mask)

    tp_p = np.diag(cm_pan[:, :150])
    fp_p = cm_pan[:, :150].sum(axis=0) - tp_p
    fn_p = cm_pan.sum(axis=1) - tp_p
    u_p = tp_p + fp_p + fn_p
    per_cls_iou_pan = np.where(u_p > 0, tp_p / np.maximum(u_p, 1) * 100.0, np.nan)
    miou_pan = float(np.nanmean(per_cls_iou_pan)) if np.any(u_p > 0) else 0.0

    tp_s = np.diag(cm_soft)
    fp_s = cm_soft.sum(axis=0) - tp_s
    fn_s = cm_soft.sum(axis=1) - tp_s
    u_s = tp_s + fp_s + fn_s
    per_cls_iou_soft = np.where(u_s > 0, tp_s / np.maximum(u_s, 1) * 100.0, np.nan)
    miou_soft = float(np.nanmean(per_cls_iou_soft)) if np.any(u_s > 0) else 0.0
    macc = float(np.nanmean(np.where(cm_soft.sum(axis=1) > 0, tp_s / np.maximum(cm_soft.sum(axis=1), 1) * 100.0, np.nan))) if cm_soft.sum() > 0 else 0.0
    freq = cm_soft.sum(axis=1) / max(1, cm_soft.sum())
    fwiou = float(np.nansum(freq * np.where(u_s > 0, tp_s / np.maximum(u_s, 1) * 100.0, 0.0)))

    if save_details_dir:
        os.makedirs(save_details_dir, exist_ok=True)
        suffix = f"_{pass_tag}" if pass_tag else ""
        st_all = pq_stats["all"]
        denom_c = st_all["tp"] + 0.5 * st_all["fp"] + 0.5 * st_all["fn"]
        pq_c = np.where(denom_c > 0, st_all["iou"] / np.maximum(denom_c, 1e-9) * 100.0, np.nan)
        rq_c = np.where(denom_c > 0, st_all["tp"] / np.maximum(denom_c, 1e-9) * 100.0, np.nan)
        sq_c = np.where(
            denom_c > 0,
            np.where(st_all["tp"] > 0, st_all["iou"] / np.maximum(st_all["tp"], 1.0) * 100.0, 0.0),
            np.nan,
        )
        df_cls = pd.DataFrame(
            {
                "class_id": np.arange(150, dtype=int),
                "is_stuff": stuff_mask.astype(bool),
                "pq": np.round(pq_c, 4),
                "sq": np.round(sq_c, 4),
                "rq": np.round(rq_c, 4),
                "iou_pan": np.round(per_cls_iou_pan, 4),
                "iou_soft": np.round(per_cls_iou_soft, 4),
                "tp": st_all["tp"].astype(int),
                "fp": st_all["fp"].astype(int),
                "fn": st_all["fn"].astype(int),
            }
        )
        df_cls.to_csv(os.path.join(save_details_dir, f"per_class_eval{suffix}.csv"), index=False)
        np.save(os.path.join(save_details_dir, f"cm_pan{suffix}.npy"), cm_pan)
        np.save(os.path.join(save_details_dir, f"cm_soft{suffix}.npy"), cm_soft)

    total_p = sum(p.numel() for p in pl_model.network.parameters())
    train_p = sum(p.numel() for p in pl_model.network.parameters() if p.requires_grad)
    infer_p = sum(p.numel() for n, p in pl_model.network.named_parameters() if "ext_sem_head" not in n)

    del pl_model, net, encoder
    gc.collect()
    if use_cuda:
        torch.cuda.empty_cache()

    return {
        "refiner_on": refiner_on,
        "e3_on": use_e3,
        "small_rescue": small_rescue,
        "guided_upsample": use_guided_upsample,
        "pq_all": round(pq_all, 2),
        "sq_all": round(sq_all, 2),
        "rq_all": round(rq_all, 2),
        "pq_small": round(pq_small, 2),
        "sq_small": round(sq_small, 2),
        "rq_small": round(rq_small, 2),
        "pq_medium": round(pq_med, 2),
        "sq_medium": round(sq_med, 2),
        "rq_medium": round(rq_med, 2),
        "pq_large": round(pq_large, 2),
        "sq_large": round(sq_large, 2),
        "rq_large": round(rq_large, 2),
        "pq_th": round(pq_th, 2),
        "sq_th": round(sq_th, 2),
        "rq_th": round(rq_th, 2),
        "pq_st": round(pq_st, 2),
        "sq_st": round(sq_st, 2),
        "rq_st": round(rq_st, 2),
        "miou_panoptic": round(miou_pan, 2),
        "miou_semantic_soft": round(miou_soft, 2),
        "biou": round(float(np.mean(biou_scores) * 100.0), 2) if biou_scores else 0.0,
        "macc": round(macc, 2),
        "fwiou": round(fwiou, 2),
        "fps": round(fps, 2),
        "latency_ms": round(latency_ms, 2),
        "peak_vram_gb": round(peak_vram, 2),
        "params_total_m": round(total_p / 1e6, 2),
        "params_train_m": round(train_p / 1e6, 2),
        "params_infer_m": round(infer_p / 1e6, 2),
    }


def pick_best_ckpt(ckpt_dir: str) -> str:
    cands = glob.glob(os.path.join(ckpt_dir, "best-pq-*.ckpt")) + glob.glob(
        os.path.join(ckpt_dir, "final-ep*-pq*.ckpt")
    )
    if cands:
        def _parse_pq(p):
            m = re.search(r"pq([0-9]+\.[0-9]+)\.ckpt$", os.path.basename(p))
            return float(m.group(1)) if m else -1.0
        return max(cands, key=_parse_pq)
    last = os.path.join(ckpt_dir, "last.ckpt")
    if os.path.exists(last):
        return last
    raise FileNotFoundError(f"Không tìm thấy checkpoint nào trong {ckpt_dir}")


def run_eval_suite(
    run_dir: str,
    local_data_dir: str,
    ckpt_path: Optional[str] = None,
    use_e3: bool = True,
    small_rescue: bool = True,
    use_guided_upsample: bool = False,
    stuff_classes: Optional[List[int]] = None,
    include_raw_standard: bool = True,
) -> pd.DataFrame:
    with open(os.path.join(run_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    if stuff_classes is None:
        with open(os.path.join(_REPO_ROOT, "configs/dinov2/ade20k/panoptic/eomt_large_640.yaml"), "r") as f:
            stuff_classes = yaml.safe_load(f)["data"]["init_args"]["stuff_classes"]

    target_ckpt = ckpt_path or pick_best_ckpt(os.path.join(run_dir, "checkpoints"))
    print("Evaluating checkpoint:", target_ckpt, flush=True)

    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) if torch.cuda.is_available() else 0.0
    eval_bs = 16 if vram_gb >= 20 else (8 if vram_gb >= 11 else 4)
    data = FastADE20KPanoptic(
        path=local_data_dir,
        stuff_classes=stuff_classes,
        img_size=(640, 640),
        batch_size=eval_bs,
        num_workers=int(cfg.get("num_workers", 4)),
    )
    data.setup("validate")
    val_loader = data.val_dataloader()

    json_path = os.path.join(run_dir, "eval_summary.json")
    csv_path = os.path.join(run_dir, "eval_summary.csv")
    details_dir = os.path.join(run_dir, "eval_details")
    results = {}

    def _flush_results():
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        pd.DataFrame(list(results.values()), index=list(results.keys())).to_csv(csv_path)

    if include_raw_standard and (use_e3 or small_rescue):
        results["raw_standard"] = run_full_eval(
            target_ckpt, cfg, stuff_classes, val_loader,
            refiner_on=False, use_e3=False, small_rescue=False, use_guided_upsample=False,
            save_details_dir=details_dir, pass_tag="raw_standard",
        )
        _flush_results()

    results["refiner_off"] = run_full_eval(
        target_ckpt, cfg, stuff_classes, val_loader,
        refiner_on=False, use_e3=use_e3, small_rescue=small_rescue, use_guided_upsample=False,
        save_details_dir=details_dir, pass_tag="refiner_off",
    )
    _flush_results()

    if cfg["components"].get("pointrend_refiner", True):
        results["refiner_on"] = run_full_eval(
            target_ckpt, cfg, stuff_classes, val_loader,
            refiner_on=True, use_e3=use_e3, small_rescue=small_rescue, use_guided_upsample=False,
            save_details_dir=details_dir, pass_tag="refiner_on",
        )
        _flush_results()

        if cfg["components"].get("refiner_mode") == "upsampler":
            results["refiner_small_only"] = run_full_eval(
                target_ckpt, cfg, stuff_classes, val_loader,
                refiner_on=True, use_e3=use_e3, small_rescue=small_rescue, use_guided_upsample=False,
                refiner_small_only=True,
                save_details_dir=details_dir, pass_tag="refiner_small_only",
            )
            _flush_results()

    if use_guided_upsample:
        results["refiner_off_guided"] = run_full_eval(
            target_ckpt, cfg, stuff_classes, val_loader,
            refiner_on=False, use_e3=use_e3, small_rescue=small_rescue, use_guided_upsample=True,
            save_details_dir=details_dir, pass_tag="refiner_off_guided",
        )
        _flush_results()

    df = pd.DataFrame(list(results.values()), index=list(results.keys()))
    print(f"Đã lưu eval_summary.json, eval_summary.csv & eval_details/ vào: {run_dir}", flush=True)
    return df
