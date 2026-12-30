import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from transformers.models.mask2former.modeling_mask2former import (
    Mask2FormerHungarianMatcher,
    pair_wise_dice_loss,
    pair_wise_sigmoid_cross_entropy_loss,
    sample_point,
)


@torch.no_grad()
def _vectorized_sample_from_masks(
    bool_masks: torch.Tensor,
    n_samples: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Lấy mẫu có hoàn lại n_samples tọa độ [0,1]^2 từ từng mask trong bool_masks (S, H, W)
    CHỈ bằng 1 lần torch.nonzero + gather trên GPU (không vòng lặp Python theo từng vật).
    Trả về (coords (S, n_samples, 2), has_pixels (S,) bool).
    """
    S, H, W = bool_masks.shape
    device = bool_masks.device
    if S == 0 or n_samples <= 0:
        return torch.empty((S, max(0, n_samples), 2), dtype=torch.float32, device=device), torch.zeros(
            S, dtype=torch.bool, device=device
        )

    nz = torch.nonzero(bool_masks, as_tuple=False)  # (T, 3): [s_idx, y, x]
    if nz.numel() == 0:
        return torch.rand((S, n_samples, 2), dtype=torch.float32, device=device), torch.zeros(
            S, dtype=torch.bool, device=device
        )

    counts = torch.bincount(nz[:, 0], minlength=S)  # (S,)
    has_px = counts > 0
    offsets = torch.cumsum(counts, dim=0) - counts  # (S,)
    safe_counts = counts.clamp(min=1).float()

    rand_u = torch.rand((S, n_samples), dtype=torch.float32, device=device)
    local_pick = (rand_u * safe_counts[:, None]).long().clamp(max=counts.clamp(min=1)[:, None] - 1)
    flat_idx = (offsets[:, None] + local_pick).clamp(max=nz.shape[0] - 1)

    picked = nz[flat_idx]  # (S, n_samples, 3)
    cy = (picked[:, :, 1].float() + torch.rand((S, n_samples), device=device)) / float(H)
    cx = (picked[:, :, 2].float() + torch.rand((S, n_samples), device=device)) / float(W)
    coords = torch.stack([cx.clamp(0.0, 1.0), cy.clamp(0.0, 1.0)], dim=-1)
    return coords, has_px


@torch.no_grad()
def sample_points_small_obj_aware(
    pred_logits: torch.Tensor,
    gt_masks: torch.Tensor,
    uncertainty_fn,
    base_sampler,
    num_points: int,
    oversample_ratio: float = 3.0,
    importance_ratio: float = 0.75,
    small_ratio: float = 0.25,
    area_thresh: int = 1024,
    rim_kernel: int = 7,
    adaptive_density: bool = True,
    density_factor: float = 1.0,
    min_small_points_ref: int = 192,
) -> torch.Tensor:
    """P2a (Vectorized GPU + Adaptive theo số pixel GT nhỏ):
    - GT >= area_thresh: 100% base_sampler chuẩn.
    - 0 < area < area_thresh: tính số điểm thích ứng n_small = clamp(round(density_factor * A_dil * scale), min_pts, max_pts)
      thay vì ép cố định 25% vào vật siêu nhỏ; không dùng vòng lặp Python/torch.where trên từng mask.
    """
    M, _, H, W = gt_masks.shape
    if M == 0 or small_ratio <= 0.0:
        return base_sampler(pred_logits, uncertainty_fn, num_points, oversample_ratio, importance_ratio)

    areas = (gt_masks[:, 0] > 0.5).flatten(1).sum(dim=1)
    small_mask = (areas > 0) & (areas < area_thresh)
    if not bool(small_mask.any().item()):
        return base_sampler(pred_logits, uncertainty_fn, num_points, oversample_ratio, importance_ratio)

    device = gt_masks.device
    max_pts = max(1, int(round(num_points * small_ratio)))
    out = base_sampler(pred_logits, uncertainty_fn, num_points, oversample_ratio, importance_ratio).float()

    small_idx = torch.where(small_mask)[0]
    pad = rim_kernel // 2
    small_gt = (gt_masks[small_idx] > 0.5).float()
    dilated = F.max_pool2d(small_gt, kernel_size=rim_kernel, stride=1, padding=pad)[:, 0] > 0.5

    small_coords, has_px = _vectorized_sample_from_masks(dilated, max_pts)

    if adaptive_density:
        scale_n = float(num_points) / 12544.0
        min_pts = max(1, min(max_pts, int(round(min_small_points_ref * scale_n))))
        a_dil = dilated.flatten(1).sum(dim=1).float()
        n_small_vec = (a_dil * (density_factor * scale_n)).round().long().clamp(min=min_pts, max=max_pts)
    else:
        n_small_vec = torch.full((len(small_idx),), max_pts, dtype=torch.long, device=device)

    n_small_vec = torch.where(has_px, n_small_vec, torch.zeros_like(n_small_vec))
    col_idx = torch.arange(max_pts, device=device)[None, :]
    use_small = col_idx < n_small_vec[:, None]
    out_small_slice = out[small_idx, :max_pts]
    out[small_idx, :max_pts] = torch.where(use_small[:, :, None], small_coords, out_small_slice)
    return out


@torch.no_grad()
def sample_points_balanced_boundary(
    pred_logits: torch.Tensor,
    gt_masks: torch.Tensor,
    uncertainty_fn,
    base_sampler,
    num_points: int,
    oversample_ratio: float = 3.0,
    importance_ratio: float = 0.75,
    rim_kernel: int = 7,
    boundary_pos_frac: float = 0.40,
    boundary_neg_frac: float = 0.40,
) -> torch.Tensor:
    """Lấy mẫu cân bằng 50/50 dương-âm quanh biên GT cho PointHead (triệt tiêu bias đẩy fg -> void):
    - 40% điểm sát mép trong (pos_band: gt & ~eroded(gt), nhãn y=1)
    - 40% điểm sát mép ngoài (neg_band: dilated(gt) & ~gt, nhãn y=0)
    - 20% điểm bất định chuẩn toàn ảnh (giữ phủ nền & lõi).
    Vectorized hoàn toàn trên GPU.
    """
    M, _, H, W = gt_masks.shape
    if M == 0:
        return base_sampler(pred_logits, uncertainty_fn, num_points, oversample_ratio, importance_ratio)

    n_pos = max(1, int(round(num_points * boundary_pos_frac)))
    n_neg = max(1, int(round(num_points * boundary_neg_frac)))
    n_pos = min(n_pos, num_points // 2)
    n_neg = min(n_neg, num_points - n_pos)

    out = base_sampler(pred_logits, uncertainty_fn, num_points, oversample_ratio, importance_ratio).float()

    pad = rim_kernel // 2
    gt_f = (gt_masks[:, 0] > 0.5).float()[:, None]  # (M, 1, H, W)
    dilated = F.max_pool2d(gt_f, kernel_size=rim_kernel, stride=1, padding=pad)[:, 0] > 0.5
    eroded = (-F.max_pool2d(-gt_f, kernel_size=rim_kernel, stride=1, padding=pad))[:, 0] > 0.5
    gt_b = gt_f[:, 0] > 0.5

    pos_band = gt_b & (~eroded)
    # Với vật mảnh/nhỏ mà eroded == False hoàn toàn, pos_band == gt_b; dự phòng nếu rỗng dùng gt_b
    pos_has = pos_band.flatten(1).any(dim=1)
    pos_src = torch.where(pos_has[:, None, None], pos_band, gt_b)
    neg_band = dilated & (~gt_b)

    pos_coords, has_pos = _vectorized_sample_from_masks(pos_src, n_pos)
    neg_coords, has_neg = _vectorized_sample_from_masks(neg_band, n_neg)

    out[:, :n_pos] = torch.where(has_pos[:, None, None], pos_coords, out[:, :n_pos])
    out[:, n_pos : n_pos + n_neg] = torch.where(has_neg[:, None, None], neg_coords, out[:, n_pos : n_pos + n_neg])
    return out


class SmallObjAwareMatcher(Mask2FormerHungarianMatcher):
    """P2b (Adaptive theo số pixel GT nhỏ trong ảnh):
    - Tính tổng diện tích hợp A_union của tất cả vùng (GT nhỏ + rim 7x7) trong ảnh.
    - Trích đúng n_small = clamp(round(density_factor * A_union * scale), min_pts, max_pts) điểm cho vật nhỏ;
      phần còn lại rải đều toàn ảnh (ảnh có 1 vật nhỏ chỉ trích ~2%, giữ 98% đều cho vật lớn).
    """

    def __init__(
        self,
        cost_class: float = 2.0,
        cost_mask: float = 5.0,
        cost_dice: float = 5.0,
        num_points: int = 12544,
        small_ratio: float = 0.25,
        area_thresh: int = 1024,
        rim_kernel: int = 7,
        adaptive_density: bool = True,
        density_factor: float = 1.0,
        min_small_points_ref: int = 192,
    ):
        super().__init__(
            cost_class=cost_class,
            cost_mask=cost_mask,
            cost_dice=cost_dice,
            num_points=num_points,
        )
        self.small_ratio = small_ratio
        self.area_thresh = area_thresh
        self.rim_kernel = rim_kernel
        self.adaptive_density = adaptive_density
        self.density_factor = density_factor
        self.min_small_points_ref = min_small_points_ref

    @torch.no_grad()
    def _sample_shared_coords(self, target_mask: torch.Tensor, apply_p2b: bool) -> torch.Tensor:
        device = target_mask.device
        if (not apply_p2b) or self.small_ratio <= 0.0 or target_mask.shape[0] == 0:
            return torch.rand(1, self.num_points, 2, device=device)

        _, _, H, W = target_mask.shape
        areas = (target_mask[:, 0] > 0.5).flatten(1).sum(dim=1)
        small_sel = (areas > 0) & (areas < self.area_thresh)
        if not bool(small_sel.any().item()):
            return torch.rand(1, self.num_points, 2, device=device)

        pad = self.rim_kernel // 2
        small_gt = (target_mask[small_sel] > 0.5).float()
        union_rim = F.max_pool2d(small_gt, kernel_size=self.rim_kernel, stride=1, padding=pad)[:, 0].amax(dim=0) > 0.5
        ys, xs = torch.where(union_rim)
        a_union = len(ys)
        if a_union == 0:
            return torch.rand(1, self.num_points, 2, device=device)

        max_pts = max(1, int(round(self.num_points * self.small_ratio)))
        if self.adaptive_density:
            scale_n = float(self.num_points) / 12544.0
            min_pts = max(1, min(max_pts, int(round(self.min_small_points_ref * scale_n))))
            n_small = max(min_pts, min(max_pts, int(round(a_union * self.density_factor * scale_n))))
        else:
            n_small = max_pts

        n_uniform = max(0, self.num_points - n_small)
        pick = torch.randint(0, a_union, (n_small,), device=device)
        cx = (xs[pick].float() + torch.rand(n_small, device=device)) / float(W)
        cy = (ys[pick].float() + torch.rand(n_small, device=device)) / float(H)
        small_pts = torch.stack([cx.clamp(0.0, 1.0), cy.clamp(0.0, 1.0)], dim=-1)[None]
        if n_uniform == 0:
            return small_pts
        uni_pts = torch.rand(1, n_uniform, 2, device=device)
        return torch.cat([uni_pts, small_pts], dim=1)

    @torch.no_grad()
    def forward(
        self,
        masks_queries_logits: torch.Tensor,
        class_queries_logits: torch.Tensor,
        mask_labels,
        class_labels,
        apply_p2b: bool = False,
    ):
        indices = []
        batch_size = masks_queries_logits.shape[0]
        for i in range(batch_size):
            if len(mask_labels[i]) == 0 or len(class_labels[i]) == 0:
                empty = torch.empty(0, dtype=torch.int64)
                indices.append((empty, empty))
                continue

            pred_probs = class_queries_logits[i].softmax(-1)
            pred_mask = masks_queries_logits[i]
            cost_class = -pred_probs[:, class_labels[i]]

            target_mask = mask_labels[i].to(pred_mask)[:, None]
            pred_mask_4d = pred_mask[:, None]

            point_coordinates = self._sample_shared_coords(target_mask, apply_p2b=apply_p2b)
            target_pts = sample_point(
                target_mask, point_coordinates.repeat(target_mask.shape[0], 1, 1), align_corners=False
            ).squeeze(1)
            pred_pts = sample_point(
                pred_mask_4d, point_coordinates.repeat(pred_mask_4d.shape[0], 1, 1), align_corners=False
            ).squeeze(1)

            cost_mask = pair_wise_sigmoid_cross_entropy_loss(pred_pts.float(), target_pts.float())
            cost_dice = pair_wise_dice_loss(pred_pts.float(), target_pts.float())
            cost_matrix = self.cost_mask * cost_mask + self.cost_class * cost_class + self.cost_dice * cost_dice
            cost_matrix = torch.nan_to_num(cost_matrix.clamp(min=-1e10, max=1e10), nan=0.0)

            src_i, tgt_i = linear_sum_assignment(cost_matrix.cpu().numpy())
            indices.append((torch.as_tensor(src_i, dtype=torch.int64), torch.as_tensor(tgt_i, dtype=torch.int64)))

        return indices


def compute_area_weights(gt_masks: torch.Tensor, ref_area: float = 1024.0, max_w: float = 4.0) -> torch.Tensor:
    areas = (gt_masks[:, 0] > 0.5).flatten(1).sum(dim=1).float().clamp(min=1.0)
    return torch.sqrt(ref_area / areas).clamp(min=1.0, max=max_w)
