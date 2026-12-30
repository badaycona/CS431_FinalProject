import math
from typing import Dict, List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class DenseSemanticAuxHead(nn.Module):
    """P3 cũ (v2): Đầu Conv 1x1 dự đoán 150 lớp ADE20K (giữ lại để tương thích ngược checkpoint v2)."""

    def __init__(self, embed_dim: int = 384, num_classes: int = 150):
        super().__init__()
        self.head = nn.Conv2d(embed_dim, num_classes, kernel_size=1)

    def forward(self, upscaled: torch.Tensor) -> torch.Tensor:
        return self.head(upscaled)


class PanopticAuxHead(nn.Module):
    """P3 mới (v3 — Aux Panoptic, chỉ bật lúc Train, 0 tham số/latency khi Inference):
    - Nhánh 1 (sem_head): 51 lớp = 50 lớp Stuff riêng biệt + 1 lớp gộp 'Thing' (giữ +3% Stuff mà không kéo dính instance Things).
    - Nhánh 2 (inst_head): 3 kênh cho Things = 1 kênh Center Heatmap + 2 kênh Center Offset (dy, dx) để tách instance sát nhau.
    """

    def __init__(self, embed_dim: int = 384, num_stuff: int = 50):
        super().__init__()
        self.num_stuff = num_stuff
        self.sem_head = nn.Conv2d(embed_dim, num_stuff + 1, kernel_size=1)
        self.inst_head = nn.Conv2d(embed_dim, 3, kernel_size=1)

    def forward(self, upscaled: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.sem_head(upscaled), self.inst_head(upscaled)


@torch.no_grad()
def build_semantic_targets(
    targets: List[dict],
    out_hw: tuple,
    device: torch.device,
    ignore_index: int = 255,
) -> torch.Tensor:
    H_out, W_out = out_hw
    sem_maps = []
    for tgt in targets:
        sem = torch.full((H_out, W_out), ignore_index, dtype=torch.long, device=device)
        masks = tgt["masks"]
        labels = tgt["labels"]
        if len(masks) > 0:
            m_low = (
                F.interpolate(
                    masks[:, None].to(device=device, dtype=torch.float32),
                    size=(H_out, W_out),
                    mode="nearest",
                )[:, 0]
                > 0.5
            )
            areas = m_low.flatten(1).sum(dim=1)
            order = torch.argsort(areas, descending=True)
            for idx in order.tolist():
                sem[m_low[idx]] = int(labels[idx])
        sem_maps.append(sem)
    return torch.stack(sem_maps, dim=0)


def compute_dense_semantic_loss(
    logits: torch.Tensor,
    targets: List[dict],
    num_classes: int = 150,
    ignore_index: int = 255,
) -> torch.Tensor:
    sem_gt = build_semantic_targets(targets, logits.shape[-2:], device=logits.device, ignore_index=ignore_index)
    return _ce_plus_present_dice(logits, sem_gt, num_classes=num_classes, ignore_index=ignore_index)


def _ce_plus_present_dice(
    logits: torch.Tensor,
    sem_gt: torch.Tensor,
    num_classes: int,
    ignore_index: int = 255,
) -> torch.Tensor:
    valid = sem_gt != ignore_index
    if not bool(valid.any().item()):
        return logits.sum() * 0.0
    ce = F.cross_entropy(logits.float(), sem_gt, ignore_index=ignore_index)
    probs = logits.float().softmax(dim=1)
    gt_safe = sem_gt.clamp(min=0, max=num_classes - 1)
    one_hot = F.one_hot(gt_safe, num_classes=num_classes).permute(0, 3, 1, 2).float()
    valid_f = valid[:, None].float()
    probs = probs * valid_f
    one_hot = one_hot * valid_f
    inter = (probs * one_hot).sum(dim=(0, 2, 3))
    denom = probs.sum(dim=(0, 2, 3)) + one_hot.sum(dim=(0, 2, 3))
    present = one_hot.sum(dim=(0, 2, 3)) > 0
    dice = (
        1.0 - ((2.0 * inter[present] + 1.0) / (denom[present] + 1.0)).mean()
        if bool(present.any().item())
        else ce.new_tensor(0.0)
    )
    return ce + dice


@torch.no_grad()
def build_panoptic_aux_targets(
    targets: List[dict],
    out_hw: Tuple[int, int],
    stuff_to_compact: torch.Tensor,
    num_stuff: int,
    device: torch.device,
    ignore_index: int = 255,
    offset_norm: float = 16.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Tạo target trên lưới 160x160 cho PanopticAuxHead (Small-on-Top):
    - sem_gt (B, H, W): 0..num_stuff-1 cho Stuff, num_stuff cho mọi Thing, 255 cho VOID.
    - center_gt (B, H, W) in [0, 1]: Gaussian 2D quanh tâm khối Thing (tính tâm từ mask 640x640 / 4.0).
    - offset_gt (B, 2, H, W): (cy - y, cx - x) / offset_norm tại pixel thuộc Thing.
    - offset_mask (B, H, W) bool: pixel thuộc Thing có nhãn hợp lệ.
    """
    H_out, W_out = out_hw
    stuff_map_dev = stuff_to_compact.to(device=device, dtype=torch.long)
    yy_1d = torch.arange(H_out, dtype=torch.float32, device=device)
    xx_1d = torch.arange(W_out, dtype=torch.float32, device=device)
    yy = yy_1d[:, None]  # (H_out, 1)
    xx = xx_1d[None, :]  # (1, W_out)

    sem_list, ctr_list, off_list, omask_list = [], [], [], []

    for tgt in targets:
        masks = tgt["masks"]
        labels = tgt["labels"]
        if len(masks) == 0:
            sem = torch.full((H_out, W_out), ignore_index, dtype=torch.long, device=device)
            ctr = torch.zeros((H_out, W_out), dtype=torch.float32, device=device)
            off = torch.zeros((2, H_out, W_out), dtype=torch.float32, device=device)
            omask = torch.zeros((H_out, W_out), dtype=torch.bool, device=device)
        else:
            H_full, W_full = masks.shape[-2], masks.shape[-1]
            sy = float(H_out) / max(1.0, float(H_full))
            sx = float(W_out) / max(1.0, float(W_full))
            m_full = masks.to(device=device) > 0.5  # (M, H_full, W_full)
            m_f = m_full.float()
            areas_full = m_f.flatten(1).sum(dim=1)  # (M,)
            order = torch.argsort(areas_full, descending=True)  # Small-on-Top: lớn nhất trước, nhỏ nhất sau

            m_f_ord = m_f[order]
            areas_ord = areas_full[order]
            labels_ord = labels.to(device=device, dtype=torch.long)[order]

            n_map = stuff_map_dev.shape[0]
            valid_lbl = (labels_ord >= 0) & (labels_ord < n_map) & (areas_ord > 0)
            safe_lbl = labels_ord.clamp(0, max(0, n_map - 1))
            compact_ord = torch.where(valid_lbl, stuff_map_dev[safe_lbl], -1)
            sem_cls_ord = torch.where(valid_lbl, torch.where(compact_ord >= 0, compact_ord, num_stuff), ignore_index)
            is_thing_ord = valid_lbl & (compact_ord < 0)

            m_low_ord = F.interpolate(m_f_ord[:, None], size=(H_out, W_out), mode="nearest")[:, 0] > 0.5  # (M, H_out, W_out)
            M = m_low_ord.shape[0]

            ranks = torch.arange(1, M + 1, device=device, dtype=torch.int32)[:, None, None]
            owner = ((m_low_ord & valid_lbl[:, None, None]).to(torch.int32) * ranks).amax(dim=0)
            sem_lut = torch.cat([sem_cls_ord.new_tensor([ignore_index]), sem_cls_ord])
            sem = sem_lut[owner]

            thing_owner = ((m_low_ord & is_thing_ord[:, None, None]).to(torch.int32) * ranks).amax(dim=0)
            omask = thing_owner > 0

            y_full = torch.arange(H_full, dtype=torch.float32, device=device)
            x_full = torch.arange(W_full, dtype=torch.float32, device=device)
            safe_areas = areas_ord.clamp(min=1.0)
            cy_all = (m_f_ord.sum(dim=-1) @ y_full) / safe_areas * sy
            cx_all = (m_f_ord.sum(dim=-2) @ x_full) / safe_areas * sx

            cy_lut = torch.cat([cy_all.new_zeros(1), cy_all])
            cx_lut = torch.cat([cx_all.new_zeros(1), cx_all])
            off_y = torch.where(omask, (cy_lut[thing_owner] - yy) / offset_norm, 0.0)
            off_x = torch.where(omask, (cx_lut[thing_owner] - xx) / offset_norm, 0.0)
            off = torch.stack([off_y, off_x], dim=0)

            area_low_all = (areas_ord * (sy * sx)).clamp(min=1.0)
            sigma_all = (area_low_all.sqrt() * 0.35).clamp(min=1.2, max=4.0)
            inv_2var = 1.0 / (2.0 * sigma_all * sigma_all)
            dy_all = yy_1d[None, :] - cy_all[:, None]  # (M, H_out)
            dx_all = xx_1d[None, :] - cx_all[:, None]  # (M, W_out)
            rad_all = torch.ceil(3.0 * sigma_all)
            gy = torch.exp(-(dy_all * dy_all) * inv_2var[:, None]) * (dy_all.abs() <= rad_all[:, None] + 0.5).float()
            gx = torch.exp(-(dx_all * dx_all) * inv_2var[:, None]) * (dx_all.abs() <= rad_all[:, None] + 0.5).float()
            g_all = (gy[:, :, None] * gx[:, None, :]) * is_thing_ord[:, None, None].float()
            ctr = g_all.amax(dim=0)

        sem_list.append(sem)
        ctr_list.append(ctr)
        off_list.append(off)
        omask_list.append(omask)

    return (
        torch.stack(sem_list, dim=0),
        torch.stack(ctr_list, dim=0),
        torch.stack(off_list, dim=0),
        torch.stack(omask_list, dim=0),
    )


def compute_panoptic_aux_loss(
    aux_outputs: Tuple[torch.Tensor, torch.Tensor],
    targets: List[dict],
    stuff_to_compact: torch.Tensor,
    num_stuff: int = 50,
    ignore_index: int = 255,
    center_weight: float = 0.0,
    offset_weight: float = 0.5,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Tổng hợp loss Aux Panoptic:
    - sem51: CE + Dice_present trên 51 lớp (50 Stuff + 1 Thing)
    - center: tắt mặc định (center_weight=0.0) để tránh nhòe vật nhỏ & loss kẹt phẳng
    - offset: SmoothL1 trên các pixel thuộc Thing (tách instance sát nhau, weight=0.5).
    """
    sem_logits, inst_logits = aux_outputs
    sem_gt, ctr_gt, off_gt, omask = build_panoptic_aux_targets(
        targets, sem_logits.shape[-2:], stuff_to_compact, num_stuff=num_stuff,
        device=sem_logits.device, ignore_index=ignore_index,
    )
    valid = sem_gt != ignore_index
    loss_sem = _ce_plus_present_dice(sem_logits, sem_gt, num_classes=num_stuff + 1, ignore_index=ignore_index)

    if center_weight > 0.0 and bool(valid.any().item()):
        ctr_pred = inst_logits[:, 0].float().sigmoid()
        w_ctr = torch.where(ctr_gt > 0.05, ctr_gt.new_tensor(10.0), ctr_gt.new_tensor(1.0))
        loss_ctr = (F.mse_loss(ctr_pred[valid], ctr_gt[valid], reduction="none") * w_ctr[valid]).mean() * center_weight
    else:
        loss_ctr = inst_logits.sum() * 0.0

    if bool(omask.any().item()):
        off_pred = inst_logits[:, 1:3].float().permute(0, 2, 3, 1)[omask]  # (N_th, 2)
        off_tgt = off_gt.permute(0, 2, 3, 1)[omask]
        loss_off = F.smooth_l1_loss(off_pred, off_tgt, beta=0.1) * offset_weight
    else:
        loss_off = inst_logits.sum() * 0.0

    total = loss_sem + loss_ctr + loss_off
    return total, {"sem51": loss_sem.detach(), "center": loss_ctr.detach(), "offset": loss_off.detach()}
