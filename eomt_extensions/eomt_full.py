from typing import Dict, List, Optional, Sequence, Tuple, Union
import math
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.mask2former.modeling_mask2former import sample_point, sigmoid_cross_entropy_loss

from models.eomt import EoMT
from training.mask_classification_panoptic import MaskClassificationPanoptic
from training.mask_classification_loss import MaskClassificationLoss
from training.two_stage_warmup_poly_schedule import TwoStageWarmupPolySchedule
from extensions.vit_fusion import ViTFeatureFusion
from extensions.edge_and_pointrend import GuideToUpscaleProj, BoundaryRefiner
from extensions.mask_pool import MaskPoolClassRefiner
from extensions.small_obj_sampling import (
    SmallObjAwareMatcher,
    sample_points_small_obj_aware,
    sample_points_balanced_boundary,
    compute_area_weights,
)
from extensions.dense_semantic_aux import (
    DenseSemanticAuxHead,
    PanopticAuxHead,
    compute_dense_semantic_loss,
    compute_panoptic_aux_loss,
)


class EoMTFull(EoMT):
    """Subclass sạch của EoMT gốc: ViT Feature Fusion + ImageGuide(P1) + Top-2 Fast PointRend/Refiner + P3 Aux Head."""

    def __init__(
        self,
        encoder: nn.Module,
        num_classes: int,
        num_q: int,
        num_blocks: int = 3,
        masked_attn_enabled: bool = False,
        use_vit_fusion: bool = True,
        fusion_layers: Sequence[int] = (2, 5, 8),
        use_p1: bool = True,
        use_pointrend: bool = True,
        use_p3: bool = True,
        use_mask_pool: bool = False,
        freeze_l1: bool = False,
        refiner_keep_thresh: float = 0.80,
        refiner_align_small_rescue: bool = True,
        eval_refiner: bool = True,
        eval_last_layer_only: bool = True,
        skip_dead_aux_loss: bool = True,
        refiner_v3: bool = True,
        refiner_mode: Optional[str] = None,
        p3_panoptic_aux: bool = True,
        stuff_classes: Optional[Sequence[int]] = None,
    ):
        super().__init__(
            encoder=encoder,
            num_classes=num_classes,
            num_q=num_q,
            num_blocks=num_blocks,
            masked_attn_enabled=masked_attn_enabled,
        )
        embed_dim = self.encoder.backbone.embed_dim
        self.use_vit_fusion = use_vit_fusion
        self.fusion_layers = tuple(fusion_layers)
        self.use_p1 = use_p1
        self.use_pointrend = use_pointrend
        self.use_p3 = use_p3
        self.use_mask_pool = use_mask_pool
        self.eval_refiner = eval_refiner
        self.eval_last_layer_only = eval_last_layer_only
        self.skip_dead_aux_loss = skip_dead_aux_loss
        if refiner_mode is None:
            refiner_mode = "upsampler" if refiner_v3 else "pointrend_v2"
        self.refiner_mode = refiner_mode
        self.refiner_v3 = (refiner_mode == "pointrend_v3")
        self.p3_panoptic_aux = p3_panoptic_aux

        self.ext_fusion = ViTFeatureFusion(embed_dim, self.fusion_layers) if self.use_vit_fusion else None
        self.ext_refiner = (
            BoundaryRefiner(
                64,
                256,
                steps=1 if refiner_mode in ("upsampler", "pointrend_v3") else 2,
                num_points=8192,
                keep_thresh=refiner_keep_thresh,
                align_small_rescue=refiner_align_small_rescue,
                embed_dim=embed_dim,
                refiner_v3=self.refiner_v3,
                refiner_mode=refiner_mode,
            )
            if (self.use_p1 or self.use_pointrend)
            else None
        )
        self.ext_guide_proj = GuideToUpscaleProj(64, embed_dim) if self.use_p1 else None
        self.ext_mask_pool = MaskPoolClassRefiner(embed_dim) if self.use_mask_pool else None
        if self.use_p3:
            if self.p3_panoptic_aux:
                num_stuff = len(stuff_classes) if stuff_classes is not None else 50
                self.ext_sem_head = PanopticAuxHead(embed_dim, num_stuff=num_stuff)
            else:
                self.ext_sem_head = DenseSemanticAuxHead(embed_dim, num_classes=num_classes)
        else:
            self.ext_sem_head = None

        self._last_sem_aux_logits: Optional[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]] = None
        self._last_guide_feat: Optional[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]] = None
        self._last_query_emb: Optional[torch.Tensor] = None
        self._last_upscaled: Optional[torch.Tensor] = None
        self._refiner_valid_sizes = None

        if freeze_l1:
            l1_end = len(self.encoder.backbone.blocks) - self.num_blocks
            for name, param in self.encoder.backbone.named_parameters():
                if name.startswith("blocks."):
                    if int(name.split(".")[1]) < l1_end:
                        param.requires_grad = False
                elif not name.startswith("norm"):
                    param.requires_grad = False

    def _predict_ext(
        self,
        x: torch.Tensor,
        mid_patches: Optional[List[torch.Tensor]] = None,
        compute_aux: bool = False,
    ):
        q = x[:, : self.num_q, :]
        patch_tokens = x[:, self.num_q + self.encoder.backbone.num_prefix_tokens :, :]
        if self.ext_fusion is not None and mid_patches is not None:
            patch_tokens = self.ext_fusion(patch_tokens, mid_patches)

        spatial = patch_tokens.transpose(1, 2).reshape(
            patch_tokens.shape[0], -1, *self.encoder.backbone.patch_embed.grid_size
        )
        upscaled = self.upscale(spatial)

        if self.ext_guide_proj is not None and self._last_guide_feat is not None:
            g = self._last_guide_feat[1] if isinstance(self._last_guide_feat, tuple) else self._last_guide_feat
            if g.shape[-2:] != upscaled.shape[-2:]:
                g = F.interpolate(g, size=upscaled.shape[-2:], mode="bilinear", align_corners=False)
            upscaled = upscaled + self.ext_guide_proj(g)

        if compute_aux:
            self._last_upscaled = upscaled
            if self.training and self.ext_sem_head is not None:
                self._last_sem_aux_logits = self.ext_sem_head(upscaled)

        mask_emb = self.mask_head(q)
        if compute_aux:
            self._last_query_emb = mask_emb
        mask_logits = torch.einsum("bqc, bchw -> bqhw", mask_emb, upscaled)

        q_cls = self.ext_mask_pool(q, upscaled, mask_logits) if self.ext_mask_pool is not None else q
        class_logits = self.class_head(q_cls)
        return mask_logits, class_logits

    @torch.compiler.disable
    def _is_prob_active(self, block_rel_idx: int) -> bool:
        return float(self.attn_mask_probs[block_rel_idx].item()) > 0.0

    def forward(self, img: torch.Tensor):
        x_norm = (img - self.encoder.pixel_mean) / self.encoder.pixel_std
        self._last_guide_feat = self.ext_refiner.guide(x_norm) if self.ext_refiner is not None else None
        self._last_sem_aux_logits = None
        self._last_query_emb = None
        self._last_upscaled = None

        rope = None
        if hasattr(self.encoder.backbone, "rope_embeddings"):
            rope = self.encoder.backbone.rope_embeddings(x_norm)

        x = self.encoder.backbone.patch_embed(x_norm)
        if hasattr(self.encoder.backbone, "_pos_embed"):
            x = self.encoder.backbone._pos_embed(x)

        attn_mask = None
        mask_logits_per_layer, class_logits_per_layer = [], []
        l1_count = len(self.encoder.backbone.blocks) - self.num_blocks
        captured: Dict[int, torch.Tensor] = {}

        mids = None
        for i, block in enumerate(self.encoder.backbone.blocks):
            if i == l1_count:
                mids = (
                    [captured[idx] for idx in self.fusion_layers]
                    if (self.ext_fusion is not None and len(captured) == len(self.fusion_layers))
                    else None
                )
                x = torch.cat((self.q.weight[None, :, :].expand(x.shape[0], -1, -1), x), dim=1)

            if self.masked_attn_enabled and i >= l1_count:
                prob_active = self._is_prob_active(i - l1_count)
                need_pred = (
                    (prob_active or (not self.skip_dead_aux_loss))
                    if self.training
                    else (prob_active or (not self.eval_last_layer_only))
                )
                if need_pred:
                    ml, cl = self._predict_ext(self.encoder.backbone.norm(x), mid_patches=mids, compute_aux=False)
                    mask_logits_per_layer.append(ml)
                    class_logits_per_layer.append(cl)
                    attn_mask = self._attn_mask(x, ml, i) if prob_active else None
                else:
                    attn_mask = None

            attn = block.attn if hasattr(block, "attn") else block.attention
            attn_out = self._attn(attn, block.norm1(x), attn_mask, rope=rope)
            if hasattr(block, "ls1"):
                x = x + block.ls1(attn_out)
            elif hasattr(block, "layer_scale1"):
                x = x + block.layer_scale1(attn_out)

            mlp_out = block.mlp(block.norm2(x))
            if hasattr(block, "ls2"):
                x = x + block.ls2(mlp_out)
            elif hasattr(block, "layer_scale2"):
                x = x + block.layer_scale2(mlp_out)

            if self.ext_fusion is not None and i in self.fusion_layers:
                captured[i] = x[:, self.encoder.backbone.num_prefix_tokens :, :]

        ml, cl = self._predict_ext(self.encoder.backbone.norm(x), mid_patches=mids, compute_aux=True)

        if (not self.training) and self.use_pointrend and self.eval_refiner and self.ext_refiner is not None:
            if self.refiner_mode == "upsampler" and self.ext_refiner.upsampler is not None:
                fine_320 = self._last_guide_feat[0] if isinstance(self._last_guide_feat, tuple) else self._last_guide_feat
                w_320 = self.ext_refiner.upsampler.predict_weights(fine_320, self._last_upscaled)
                ml = self.ext_refiner.upsampler.upsample_masks(ml, w_320)
            else:
                ml = self.ext_refiner.refine(
                    ml,
                    cl,
                    self._last_guide_feat,
                    valid_sizes=self._refiner_valid_sizes,
                    query_emb=self._last_query_emb,
                    target_hw=(img.shape[-2], img.shape[-1]),
                )

        mask_logits_per_layer.append(ml)
        class_logits_per_layer.append(cl)
        return mask_logits_per_layer, class_logits_per_layer


class MaskClassificationLossFull(MaskClassificationLoss):
    """Loss mở rộng: P2a (Loss Sampling) + P2b (Matcher Sampling) + PointLoss BCE chuẩn + P3 Dense Semantic."""

    def __init__(
        self,
        num_points: int,
        oversample_ratio: float,
        importance_sample_ratio: float,
        mask_coefficient: float,
        dice_coefficient: float,
        class_coefficient: float,
        num_labels: int,
        no_object_coefficient: float,
        p2_small_sampling: bool = True,
        p2b_matcher_sampling: bool = True,
        p2_ratio: float = 0.25,
        p2_area_thresh: int = 1024,
        p2_area_weight: bool = False,
        point_coefficient: float = 1.0,
        point_num_points: int = 2048,
        p3_sem_weight: float = 0.15,
        p2_adaptive_density: bool = True,
        p2_density_factor: float = 1.0,
        p2_min_small_points_ref: int = 192,
        small_ce_weight: float = 1.3,
        balanced_point_sampling: bool = True,
    ):
        super().__init__(
            num_points=num_points,
            oversample_ratio=oversample_ratio,
            importance_sample_ratio=importance_sample_ratio,
            mask_coefficient=mask_coefficient,
            dice_coefficient=dice_coefficient,
            class_coefficient=class_coefficient,
            num_labels=num_labels,
            no_object_coefficient=no_object_coefficient,
        )
        self.p2_small_sampling = p2_small_sampling
        self.p2b_matcher_sampling = p2b_matcher_sampling
        self.p2_ratio = p2_ratio
        self.p2_area_thresh = p2_area_thresh
        self.p2_area_weight = p2_area_weight
        self.point_coefficient = point_coefficient
        self.point_num_points = point_num_points
        self.p3_sem_weight = p3_sem_weight
        self.p2_adaptive_density = p2_adaptive_density
        self.p2_density_factor = p2_density_factor
        self.p2_min_small_points_ref = p2_min_small_points_ref
        self.small_ce_weight = small_ce_weight
        self.balanced_point_sampling = balanced_point_sampling

        # Thay HungarianMatcher chuẩn bằng SmallObjAwareMatcher (P2b, chỉ bật ở tầng cuối apply_p2b=True)
        self.matcher = SmallObjAwareMatcher(
            cost_class=class_coefficient,
            cost_mask=mask_coefficient,
            cost_dice=dice_coefficient,
            num_points=num_points,
            small_ratio=p2_ratio if p2b_matcher_sampling else 0.0,
            area_thresh=p2_area_thresh,
            adaptive_density=p2_adaptive_density,
            density_factor=p2_density_factor,
            min_small_points_ref=p2_min_small_points_ref,
        )

    def _calc_num_masks(self, indices, device: torch.device) -> torch.Tensor:
        num_masks = sum(len(tgt) for (_, tgt) in indices)
        num_masks_tensor = torch.as_tensor(num_masks, dtype=torch.float, device=device)
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(num_masks_tensor)
            world_size = dist.get_world_size()
        else:
            world_size = 1
        return torch.clamp(num_masks_tensor / world_size, min=1.0)

    def loss_masks(self, masks_queries_logits, mask_labels, indices, apply_p2: bool = True):
        if not (self.p2_small_sampling and apply_p2):
            return super().loss_masks(masks_queries_logits, mask_labels, indices)

        src_idx = self._get_predictions_permutation_indices(indices)
        tgt_idx = self._get_targets_permutation_indices(indices)
        src_masks = masks_queries_logits[src_idx][:, None]
        if src_masks.numel() == 0:
            zero = masks_queries_logits.sum() * 0.0
            return {"loss_mask": zero, "loss_dice": zero}

        tgt_masks = self._pad_images_to_max_in_batch(mask_labels)[0][tgt_idx][:, None]
        with torch.no_grad():
            coords = sample_points_small_obj_aware(
                src_masks,
                tgt_masks,
                self.calculate_uncertainty,
                self.sample_points_using_uncertainty,
                self.num_points,
                self.oversample_ratio,
                self.importance_sample_ratio,
                small_ratio=self.p2_ratio,
                area_thresh=self.p2_area_thresh,
                adaptive_density=self.p2_adaptive_density,
                density_factor=self.p2_density_factor,
                min_small_points_ref=self.p2_min_small_points_ref,
            )
            pt_labels = sample_point(tgt_masks, coords, align_corners=False).squeeze(1)

        pt_logits = sample_point(src_masks, coords, align_corners=False).squeeze(1)
        num_masks = self._calc_num_masks(indices, src_masks.device)

        probs = pt_logits.float().sigmoid()
        num = 2.0 * (probs * pt_labels.float()).sum(1)
        den = probs.sum(1) + pt_labels.float().sum(1)

        if self.p2_area_weight:
            w = compute_area_weights(tgt_masks, ref_area=float(self.p2_area_thresh))[:, None]
            loss_mask = (
                F.binary_cross_entropy_with_logits(pt_logits.float(), pt_labels.float(), reduction="none") * w
            ).mean(1).sum() / num_masks
            loss_dice = ((1.0 - (num + 1.0) / (den + 1.0)) * w[:, 0]).sum() / num_masks
        else:
            loss_mask = sigmoid_cross_entropy_loss(pt_logits.float(), pt_labels.float(), num_masks)
            loss_dice = (1.0 - (num + 1.0) / (den + 1.0)).sum() / num_masks

        return {"loss_mask": loss_mask, "loss_dice": loss_dice}

    def loss_labels(
        self,
        class_queries_logits,
        class_labels,
        indices,
        mask_labels=None,
        apply_small_ce: bool = False,
    ):
        if not (apply_small_ce and self.small_ce_weight != 1.0 and mask_labels is not None):
            return super().loss_labels(class_queries_logits, class_labels, indices)

        batch_size, num_queries = class_queries_logits.shape[:2]
        device = class_queries_logits.device
        target_classes = torch.full(
            (batch_size, num_queries), self.num_labels, dtype=torch.int64, device=device
        )
        src_idx = self._get_predictions_permutation_indices(indices)
        if len(src_idx[0]) > 0:
            target_classes_o = torch.cat([t[J] for t, (_, J) in zip(class_labels, indices)]).to(
                device=device, dtype=torch.int64
            )
            target_classes[src_idx] = target_classes_o

        q_weights = torch.ones((batch_size, num_queries), dtype=torch.float32, device=device)
        for b, (src_q, tgt_i) in enumerate(indices):
            if len(src_q) == 0 or len(mask_labels[b]) == 0:
                continue
            masks_b = mask_labels[b]
            areas = (masks_b[tgt_i.to(masks_b.device)] > 0.5).flatten(1).sum(dim=1)
            is_small = (areas > 0) & (areas < self.p2_area_thresh)
            src_dev = src_q.to(device)
            small_dev = is_small.to(device)
            w_vals = torch.where(small_dev, q_weights.new_tensor(float(self.small_ce_weight)), q_weights.new_tensor(1.0))
            q_weights[b, src_dev] = w_vals

        empty_w = self.empty_weight.to(device=device, dtype=torch.float32)
        per_q = F.cross_entropy(
            class_queries_logits.transpose(1, 2).float(),
            target_classes,
            weight=empty_w,
            reduction="none",
        )
        denom = (empty_w[target_classes] * q_weights).sum().clamp(min=1e-6)
        return {"loss_cross_entropy": (per_q * q_weights).sum() / denom}

    def loss_points(self, masks_queries_logits, mask_labels, indices, point_fn, query_emb=None):
        src_idx = self._get_predictions_permutation_indices(indices)
        tgt_idx = self._get_targets_permutation_indices(indices)
        pred = masks_queries_logits[src_idx][:, None]
        if pred.numel() == 0:
            return {"loss_point": masks_queries_logits.sum() * 0.0}

        tgt = self._pad_images_to_max_in_batch(mask_labels)[0][tgt_idx][:, None]
        with torch.no_grad():
            if self.balanced_point_sampling:
                coords = sample_points_balanced_boundary(
                    pred,
                    tgt,
                    self.calculate_uncertainty,
                    self.sample_points_using_uncertainty,
                    self.point_num_points,
                    self.oversample_ratio,
                    self.importance_sample_ratio,
                )
            elif self.p2_small_sampling:
                coords = sample_points_small_obj_aware(
                    pred,
                    tgt,
                    self.calculate_uncertainty,
                    self.sample_points_using_uncertainty,
                    self.point_num_points,
                    self.oversample_ratio,
                    self.importance_sample_ratio,
                    small_ratio=self.p2_ratio,
                    area_thresh=self.p2_area_thresh,
                    adaptive_density=self.p2_adaptive_density,
                    density_factor=self.p2_density_factor,
                    min_small_points_ref=self.p2_min_small_points_ref,
                )
            else:
                coords = self.sample_points_using_uncertainty(
                    pred,
                    self.calculate_uncertainty,
                    self.point_num_points,
                    self.oversample_ratio,
                    self.importance_sample_ratio,
                )
            labels = sample_point(tgt, coords, align_corners=False).squeeze(1)

        counts = [len(s) for s, _ in indices]
        matched_q = query_emb[src_idx] if query_emb is not None else None
        logits = point_fn(pred, coords, counts, matched_q).squeeze(1)
        num_masks = self._calc_num_masks(indices, logits.device)
        return {"loss_point": sigmoid_cross_entropy_loss(logits.float(), labels.float(), num_masks)}

    def loss_upsampler(self, masks_queries_logits, mask_labels, indices, upsampler, upsample_weights):
        """Phương án A: BCE + Dice trên mask 320x320 từ EdgeAwareUpsampler (pred.detach(), GT nearest)."""
        src_idx = self._get_predictions_permutation_indices(indices)
        tgt_idx = self._get_targets_permutation_indices(indices)
        pred = masks_queries_logits[src_idx].detach()  # (M, 160, 160) — BẮT BUỘC detach!
        if pred.numel() == 0:
            return {"loss_point": upsample_weights.sum() * 0.0}

        tgt = self._pad_images_to_max_in_batch(mask_labels)[0][tgt_idx][:, None]  # (M, 1, H, W)
        w_m = upsample_weights[src_idx[0]]  # (M, 9, 320, 320)
        pred_320 = upsampler.upsample_masks(pred[:, None], w_m)[:, 0]  # (M, 320, 320)
        tgt_320 = F.interpolate(tgt.float(), size=pred_320.shape[-2:], mode="nearest")[:, 0]

        num_masks = self._calc_num_masks(indices, pred_320.device)
        bce = sigmoid_cross_entropy_loss(pred_320.float().flatten(1), tgt_320.float().flatten(1), num_masks)
        probs = pred_320.float().sigmoid().flatten(1)
        tgt_f = tgt_320.float().flatten(1)
        inter = 2.0 * (probs * tgt_f).sum(1)
        denom = probs.sum(1) + tgt_f.sum(1)
        dice = (1.0 - (inter + 1.0) / (denom + 1.0)).sum() / num_masks
        return {"loss_point": bce + dice}

    def loss_total(self, losses_all_layers, log_fn) -> torch.Tensor:
        loss_total = None
        for loss_key, loss in losses_all_layers.items():
            log_fn(f"losses/train_{loss_key}", loss, sync_dist=True)
            if "mask" in loss_key:
                weighted_loss = loss * self.mask_coefficient
            elif "dice" in loss_key:
                weighted_loss = loss * self.dice_coefficient
            elif "cross_entropy" in loss_key:
                weighted_loss = loss * self.class_coefficient
            elif "point" in loss_key:
                weighted_loss = loss * self.point_coefficient
            elif "p3_dense_sem" in loss_key or "p3_panoptic_aux" in loss_key:
                weighted_loss = loss * self.p3_sem_weight
            else:
                raise ValueError(f"Unknown loss key: {loss_key}")
            loss_total = weighted_loss if loss_total is None else torch.add(loss_total, weighted_loss)

        log_fn("losses/train_loss_total", loss_total, sync_dist=True, prog_bar=True)
        return loss_total


def compute_panoptic_segment_stats(pred_pp, gt_pp, num_classes: int = 150):
    """Tính nhanh bảng giao GxP, diện tích, lớp và lượng pixel VOID của từng segment trên GPU (hoặc CPU).
    Trả về (cm_pan_img, g_areas, p_areas, g_cls, p_cls, g_void, p_void, G, P) với chỉ số 0 là VOID."""
    if not torch.is_tensor(pred_pp):
        pred_pp = torch.as_tensor(pred_pp)
    if not torch.is_tensor(gt_pp):
        gt_pp = torch.as_tensor(gt_pp, device=pred_pp.device)

    pred_cat_t = pred_pp[:, :, 0].to(torch.int64)
    pred_seg_t = pred_pp[:, :, 1].to(torch.int64)
    gt_cat_t = gt_pp[:, :, 0].to(torch.int64)
    gt_seg_t = gt_pp[:, :, 1].to(torch.int64)

    valid_gt_t = (gt_cat_t >= 0) & (gt_cat_t < num_classes)
    if bool(valid_gt_t.any().item()):
        pr_v = torch.where(pred_cat_t[valid_gt_t] < num_classes, pred_cat_t[valid_gt_t], num_classes)
        cm_pan_img = (
            torch.bincount(
                gt_cat_t[valid_gt_t] * (num_classes + 1) + pr_v,
                minlength=num_classes * (num_classes + 1),
            )
            .reshape(num_classes, num_classes + 1)
            .cpu()
            .numpy()
        )
    else:
        cm_pan_img = np.zeros((num_classes, num_classes + 1), dtype=np.int64)

    g_pos = gt_seg_t >= 0
    p_pos = pred_seg_t >= 0
    g_max = int(gt_seg_t.max().item()) if bool(g_pos.any().item()) else -1
    p_max = int(pred_seg_t.max().item()) if bool(p_pos.any().item()) else -1

    if g_max <= 4095 and p_max <= 4095:
        g_shift = torch.where(g_pos, gt_seg_t + 1, 0).reshape(-1)
        p_shift = torch.where(p_pos, pred_seg_t + 1, 0).reshape(-1)
        G, P = max(1, g_max + 2), max(1, p_max + 2)
    else:
        g_raw = torch.where(g_pos, gt_seg_t, -1).reshape(-1)
        p_raw = torch.where(p_pos, pred_seg_t, -1).reshape(-1)
        g_ids, g_inv = torch.unique(g_raw, return_inverse=True)
        p_ids, p_inv = torch.unique(p_raw, return_inverse=True)
        # Đảm bảo vị trí 0 ứng với void (-1) nếu có
        g_shift = torch.where(g_raw >= 0, g_inv + (0 if int(g_ids[0].item()) < 0 else 1), 0)
        p_shift = torch.where(p_raw >= 0, p_inv + (0 if int(p_ids[0].item()) < 0 else 1), 0)
        G = int(g_shift.max().item()) + 1
        P = int(p_shift.max().item()) + 1

    co_t = torch.bincount(g_shift * P + p_shift, minlength=G * P).reshape(G, P)
    g_areas_t = co_t.sum(dim=1)
    p_areas_t = co_t.sum(dim=0)

    g_cls_t = torch.full((G,), -1, dtype=torch.int64, device=gt_pp.device)
    vg = g_shift > 0
    if bool(vg.any().item()):
        g_cls_t.scatter_(0, g_shift[vg], gt_cat_t.reshape(-1)[vg])

    p_cls_t = torch.full((P,), -1, dtype=torch.int64, device=pred_pp.device)
    vp = p_shift > 0
    if bool(vp.any().item()):
        p_cls_t.scatter_(0, p_shift[vp], pred_cat_t.reshape(-1)[vp])

    void_flat = (~valid_gt_t).reshape(-1).to(torch.int64)
    g_void_t = torch.bincount(g_shift, weights=void_flat, minlength=G)
    p_void_t = torch.bincount(p_shift, weights=void_flat, minlength=P)

    return (
        cm_pan_img,
        co_t.cpu().numpy(),
        g_areas_t.cpu().numpy(),
        p_areas_t.cpu().numpy(),
        g_cls_t.cpu().numpy(),
        p_cls_t.cpu().numpy(),
        g_void_t.cpu().numpy(),
        p_void_t.cpu().numpy(),
        G,
        P,
    )


class MaskClassificationPanopticFull(MaskClassificationPanoptic):
    """LightningModule đầy đủ: P2a + P2b + PointLoss + P3, vectorized val & GPU resize."""

    def __init__(
        self,
        network: EoMTFull,
        img_size: tuple,
        num_classes: int,
        stuff_classes: list,
        attn_mask_annealing_enabled: bool,
        attn_mask_annealing_start_steps: Optional[list] = None,
        attn_mask_annealing_end_steps: Optional[list] = None,
        lr: float = 1e-4,
        llrd: float = 0.8,
        llrd_l2_enabled: bool = True,
        lr_mult: float = 1.0,
        weight_decay: float = 0.05,
        num_points: int = 12544,
        oversample_ratio: float = 3.0,
        importance_sample_ratio: float = 0.75,
        poly_power: float = 0.9,
        warmup_steps: list = [500, 1000],
        no_object_coefficient: float = 0.1,
        mask_coefficient: float = 5.0,
        dice_coefficient: float = 5.0,
        class_coefficient: float = 2.0,
        mask_thresh: float = 0.8,
        overlap_thresh: float = 0.8,
        ckpt_path: Optional[str] = None,
        delta_weights: bool = False,
        load_ckpt_class_head: bool = False,
        p2_small_sampling: bool = True,
        p2b_matcher_sampling: bool = True,
        p2_ratio: float = 0.25,
        p2_area_thresh: int = 1024,
        p2_area_weight: bool = False,
        point_coefficient: float = 1.0,
        point_num_points: int = 2048,
        p3_dense_sem: bool = True,
        p3_sem_weight: float = 0.15,
        p3_sem_decay: bool = True,
        eval_last_layer_only: bool = True,
        p2_adaptive_density: bool = True,
        small_ce_weight: float = 1.3,
        balanced_point_sampling: bool = True,
        p3_panoptic_aux: bool = True,
        use_mask_pool: bool = False,
        color_jitter_on_gpu: bool = False,
        head_lr_mult: float = 2.0,
        adamw_eps: float = 1e-9,
        separate_no_decay: bool = True,
    ):
        super().__init__(
            network=network,
            img_size=img_size,
            num_classes=num_classes,
            stuff_classes=stuff_classes,
            attn_mask_annealing_enabled=attn_mask_annealing_enabled,
            attn_mask_annealing_start_steps=attn_mask_annealing_start_steps,
            attn_mask_annealing_end_steps=attn_mask_annealing_end_steps,
            lr=lr,
            llrd=llrd,
            llrd_l2_enabled=llrd_l2_enabled,
            lr_mult=lr_mult,
            weight_decay=weight_decay,
            num_points=num_points,
            oversample_ratio=oversample_ratio,
            importance_sample_ratio=importance_sample_ratio,
            poly_power=poly_power,
            warmup_steps=warmup_steps,
            no_object_coefficient=no_object_coefficient,
            mask_coefficient=mask_coefficient,
            dice_coefficient=dice_coefficient,
            class_coefficient=class_coefficient,
            mask_thresh=mask_thresh,
            overlap_thresh=overlap_thresh,
            ckpt_path=ckpt_path,
            delta_weights=delta_weights,
            load_ckpt_class_head=load_ckpt_class_head,
        )
        self.save_hyperparameters(ignore=["_class_path", "network"])
        self.p3_dense_sem = p3_dense_sem
        self.p3_sem_weight = p3_sem_weight
        self.p3_sem_decay = p3_sem_decay
        self.eval_last_layer_only = eval_last_layer_only
        self.p3_panoptic_aux = p3_panoptic_aux
        self.use_mask_pool = use_mask_pool
        self.color_jitter_on_gpu = color_jitter_on_gpu
        self.head_lr_mult = head_lr_mult
        self.adamw_eps = adamw_eps
        self.separate_no_decay = separate_no_decay

        stuff_to_compact = torch.full((num_classes,), -1, dtype=torch.int64)
        for compact_idx, cls_id in enumerate(sorted(set(int(c) for c in stuff_classes))):
            if 0 <= cls_id < num_classes:
                stuff_to_compact[cls_id] = compact_idx
        self.register_buffer("stuff_to_compact", stuff_to_compact, persistent=False)
        self._num_stuff = int((stuff_to_compact >= 0).sum().item())

        if self.eval_last_layer_only:
            thing_classes = [i for i in range(num_classes) if i not in stuff_classes]
            self.init_metrics_panoptic(thing_classes, stuff_classes, 1)

        self.criterion = MaskClassificationLossFull(
            num_points=num_points,
            oversample_ratio=oversample_ratio,
            importance_sample_ratio=importance_sample_ratio,
            mask_coefficient=mask_coefficient,
            dice_coefficient=dice_coefficient,
            class_coefficient=class_coefficient,
            num_labels=num_classes,
            no_object_coefficient=no_object_coefficient,
            p2_small_sampling=p2_small_sampling,
            p2b_matcher_sampling=p2b_matcher_sampling,
            p2_ratio=p2_ratio,
            p2_area_thresh=p2_area_thresh,
            p2_area_weight=p2_area_weight,
            point_coefficient=point_coefficient,
            point_num_points=point_num_points,
            p3_sem_weight=p3_sem_weight,
            p2_adaptive_density=p2_adaptive_density,
            small_ce_weight=small_ce_weight,
            balanced_point_sampling=balanced_point_sampling,
        )
        self._val_thing_set = set(i for i in range(num_classes) if i not in stuff_classes)
        self._reset_aux_val_stats()

    @torch.no_grad()
    def _gpu_color_jitter(self, imgs: torch.Tensor) -> torch.Tensor:
        """Vectorized photometric color jitter trên GPU cho batch (B, 3, H, W) phạm vi [0, 255]."""
        if not torch.is_tensor(imgs) or imgs.ndim != 4 or imgs.shape[1] != 3:
            return imgs
        orig_dtype = imgs.dtype
        B = imgs.shape[0]
        device = imgs.device
        x = imgs.float() / 255.0

        # Brightness: +/- 32/255 (p=0.5 per image)
        b_apply = (torch.rand((B, 1, 1, 1), device=device) < 0.5).float()
        b_delta = (torch.rand((B, 1, 1, 1), device=device) * 2.0 - 1.0) * (32.0 / 255.0)
        x = (x + b_apply * b_delta).clamp(0.0, 1.0)

        # Contrast: [0.5, 1.5] around per-image grayscale luminance mean (p=0.5 per image)
        c_apply = torch.rand((B, 1, 1, 1), device=device) < 0.5
        c_factor = 0.5 + torch.rand((B, 1, 1, 1), device=device)
        gray = 0.2989 * x[:, 0:1] + 0.5870 * x[:, 1:2] + 0.1140 * x[:, 2:3]
        gray_mean = gray.mean(dim=(-2, -1), keepdim=True)
        x_c = (gray_mean + (x - gray_mean) * c_factor).clamp(0.0, 1.0)
        x = torch.where(c_apply, x_c, x)

        # Saturation: [0.5, 1.5] blend with per-pixel grayscale (p=0.5 per image)
        s_apply = torch.rand((B, 1, 1, 1), device=device) < 0.5
        s_factor = 0.5 + torch.rand((B, 1, 1, 1), device=device)
        gray = 0.2989 * x[:, 0:1] + 0.5870 * x[:, 1:2] + 0.1140 * x[:, 2:3]
        x_s = (gray + (x - gray) * s_factor).clamp(0.0, 1.0)
        x = torch.where(s_apply, x_s, x)

        # Hue: +/- 18 deg (+/- 18/360 turns) via Rodrigues rotation around (1,1,1)/sqrt(3) (p=0.5 per image)
        h_apply = torch.rand((B, 1, 1, 1), device=device) < 0.5
        theta = (torch.rand((B, 1, 1, 1), device=device) * 2.0 - 1.0) * (18.0 * math.pi / 180.0)
        cos_t = torch.cos(theta)
        sin_t = torch.sin(theta)
        inv_sqrt3 = 1.0 / math.sqrt(3.0)
        r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
        mean_rgb = (r + g + b) / 3.0
        cross_r = (b - g) * inv_sqrt3
        cross_g = (r - b) * inv_sqrt3
        cross_b = (g - r) * inv_sqrt3
        r_rot = r * cos_t + cross_r * sin_t + mean_rgb * (1.0 - cos_t)
        g_rot = g * cos_t + cross_g * sin_t + mean_rgb * (1.0 - cos_t)
        b_rot = b * cos_t + cross_b * sin_t + mean_rgb * (1.0 - cos_t)
        x_h = torch.cat([r_rot, g_rot, b_rot], dim=1).clamp(0.0, 1.0)
        x = torch.where(h_apply, x_h, x)

        out = (x * 255.0).clamp(0.0, 255.0)
        if orig_dtype in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
            return out.round().to(orig_dtype)
        return out.to(orig_dtype)

    def configure_optimizers(self):
        encoder_param_names = {
            n for n, _ in self.network.encoder.backbone.named_parameters()
        }
        backbone_param_groups = []
        other_param_groups = []
        backbone_blocks = len(self.network.encoder.backbone.blocks)
        block_i = backbone_blocks

        l2_blocks = torch.arange(
            backbone_blocks - self.network.num_blocks, backbone_blocks
        ).tolist()

        no_decay_keywords = (
            "bias",
            "norm",
            "pos_embed",
            "q.weight",
            "cls_token",
            "reg_token",
            "gamma",
            "ls1",
            "ls2",
            "layer_scale",
        )
        head_lr_keywords = ("ext_", "class_head", "q.weight")

        for name, param in reversed(list(self.named_parameters())):
            if not param.requires_grad:
                continue
            lr = self.lr
            wd = self.weight_decay
            if self.separate_no_decay and (
                param.ndim <= 1 or any(kw in name for kw in no_decay_keywords)
            ):
                wd = 0.0

            if name.replace("network.encoder.backbone.", "") in encoder_param_names:
                name_list = name.split(".")

                is_block = False
                for i, key in enumerate(name_list):
                    if key == "blocks":
                        block_i = int(name_list[i + 1])
                        is_block = True

                if is_block or block_i == 0:
                    if self.lr_mult != 1.0:
                        lr *= self.lr_mult
                    else:
                        lr *= self.llrd ** (backbone_blocks - 1 - block_i)

                if "backbone.norm" in name:
                    lr = self.lr

                if (
                    is_block
                    and (block_i in l2_blocks)
                    and ((not self.llrd_l2_enabled) or (self.lr_mult != 1.0))
                ):
                    lr = self.lr

                backbone_param_groups.append(
                    {"params": [param], "lr": lr, "weight_decay": wd, "name": name}
                )
            else:
                if any(kw in name for kw in head_lr_keywords):
                    lr = self.lr * self.head_lr_mult
                other_param_groups.append(
                    {"params": [param], "lr": lr, "weight_decay": wd, "name": name}
                )

        param_groups = backbone_param_groups + other_param_groups
        optimizer = torch.optim.AdamW(param_groups, eps=self.adamw_eps)

        total_steps = (
            int(getattr(self.trainer, "estimated_stepping_batches", 0) or 0)
            if self._trainer is not None
            else 1000
        )
        if total_steps <= 0:
            total_steps = 1000

        scheduler = TwoStageWarmupPolySchedule(
            optimizer,
            num_backbone_params=len(backbone_param_groups),
            warmup_steps=self.warmup_steps,
            total_steps=total_steps,
            poly_power=self.poly_power,
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }

    def _reset_aux_val_stats(self):
        self._sm_tp = np.zeros(self.num_classes, dtype=np.float64)
        self._sm_fp = np.zeros(self.num_classes, dtype=np.float64)
        self._sm_fn = np.zeros(self.num_classes, dtype=np.float64)
        self._sm_iou = np.zeros(self.num_classes, dtype=np.float64)
        self._cm_pan = np.zeros((self.num_classes, self.num_classes + 1), dtype=np.int64)

    def block_postfix(self, block_idx):
        if self.eval_last_layer_only:
            return ""
        return super().block_postfix(block_idx)

    @torch.compiler.disable
    def resize_and_pad_imgs_instance_panoptic(self, imgs):
        """Phóng & pad ngay trên GPU/tensor (tránh vòng CPU -> PIL -> GPU chậm ở bản gốc)."""
        transformed_imgs = []
        for img in imgs:
            new_h, new_w = self.scale_img_size_instance_panoptic(img.shape[-2:])
            resized = F.interpolate(
                img[None].float(),
                size=(new_h, new_w),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )[0].round().clamp(0, 255).to(img.dtype)
            pad_h = max(0, self.img_size[-2] - new_h)
            pad_w = max(0, self.img_size[-1] - new_w)
            padded = F.pad(resized, (0, pad_w, 0, pad_h), value=0)
            transformed_imgs.append(padded)
        return torch.stack(transformed_imgs)

    def current_p3_scale(self) -> float:
        if not self.p3_dense_sem or self.p3_sem_weight <= 0:
            return 0.0
        if not self.p3_sem_decay or self._trainer is None:
            return 1.0
        total = int(getattr(self.trainer, "estimated_stepping_batches", 0) or 0)
        if total <= 0:
            return 1.0
        decay_start = int(round(total * 2.0 / 3.0))
        gs = int(self.global_step)
        if gs < decay_start:
            return 1.0
        return max(0.0, 1.0 - (gs - decay_start) / max(1, total - decay_start))

    def training_step(self, batch, batch_idx):
        imgs, targets = batch
        if self.color_jitter_on_gpu and self.training:
            imgs = self._gpu_color_jitter(imgs)
        mask_logits_per_layer, class_logits_per_layer = self(imgs)
        losses_all = {}

        point_fn = None
        upsampler_weights = None
        if self.network.use_pointrend and self.network.ext_refiner is not None and self.criterion.point_coefficient > 0:
            fine = self.network._last_guide_feat
            if (
                getattr(self.network, "refiner_mode", None) == "upsampler"
                and self.network.ext_refiner.upsampler is not None
                and self.network._last_upscaled is not None
            ):
                fine_320 = fine[0] if isinstance(fine, tuple) else fine
                upsampler_weights = self.network.ext_refiner.upsampler.predict_weights(
                    fine_320, self.network._last_upscaled
                )
            else:
                point_fn = lambda coarse, coords, counts, q_emb=None: self.network.ext_refiner.point_logits(
                    fine, coarse, coords, counts, query_emb=q_emb
                )

        n_layers = len(mask_logits_per_layer)
        self.log("train/active_layers", float(n_layers), sync_dist=False)

        mask_labels_all = [t["masks"].to(mask_logits_per_layer[0].dtype) for t in targets]
        class_labels_all = [t["labels"].long() for t in targets]

        for i, (ml, cl) in enumerate(zip(mask_logits_per_layer, class_logits_per_layer)):
            is_last = (i == n_layers - 1)
            mask_labels = mask_labels_all
            class_labels = class_labels_all
            indices = self.criterion.matcher(
                masks_queries_logits=ml,
                mask_labels=mask_labels,
                class_queries_logits=cl,
                class_labels=class_labels,
                apply_p2b=is_last,
            )
            layer_losses = {
                **self.criterion.loss_masks(ml, mask_labels, indices, apply_p2=is_last),
                **self.criterion.loss_labels(
                    cl, class_labels, indices, mask_labels=mask_labels, apply_small_ce=is_last
                ),
            }
            if is_last and upsampler_weights is not None:
                layer_losses.update(
                    self.criterion.loss_upsampler(
                        ml, mask_labels, indices, self.network.ext_refiner.upsampler, upsampler_weights
                    )
                )
            elif is_last and point_fn is not None:
                layer_losses.update(
                    self.criterion.loss_points(
                        ml, mask_labels, indices, point_fn, query_emb=self.network._last_query_emb
                    )
                )

            postfix = "" if is_last else f"_block_{-n_layers + i + 1}"
            for k, v in layer_losses.items():
                losses_all[f"{k}{postfix}"] = v

        p3_scale = self.current_p3_scale()
        if (
            self.p3_dense_sem
            and self.network._last_sem_aux_logits is not None
            and self.p3_sem_weight > 0
            and p3_scale > 0
        ):
            if self.p3_panoptic_aux and isinstance(self.network._last_sem_aux_logits, tuple):
                total_p3, p3_parts = compute_panoptic_aux_loss(
                    self.network._last_sem_aux_logits,
                    targets,
                    self.stuff_to_compact,
                    num_stuff=self._num_stuff,
                )
                losses_all["p3_panoptic_aux"] = total_p3 * p3_scale
                self.log("losses/train_p3_sem51", p3_parts["sem51"], sync_dist=True)
                self.log("losses/train_p3_center", p3_parts["center"], sync_dist=True)
                self.log("losses/train_p3_offset", p3_parts["offset"], sync_dist=True)
            else:
                losses_all["p3_dense_sem"] = (
                    compute_dense_semantic_loss(
                        self.network._last_sem_aux_logits, targets, num_classes=self.num_classes
                    )
                    * p3_scale
                )

        return self.criterion.loss_total(losses_all, self.log)

    @torch.compiler.disable
    def _update_small_and_sem_val(self, preds_pan: list, targets_pp: list):
        for pred_pp_t, gt_pp_t in zip(preds_pan, targets_pp):
            cm_img, co, g_areas, p_areas, g_first, p_first, g_void, p_void, G, P = compute_panoptic_segment_stats(
                pred_pp_t, gt_pp_t, num_classes=self.num_classes
            )
            self._cm_pan += cm_img

            matched_g, matched_p = set(), set()
            for pi in range(1, P):
                pc = int(p_first[pi])
                pa = int(p_areas[pi])
                if pa == 0 or not (0 <= pc < self.num_classes):
                    continue
                for gi in range(1, G):
                    if gi in matched_g or int(g_first[gi]) != pc:
                        continue
                    inter = int(co[gi, pi])
                    if inter == 0:
                        continue
                    ga = int(g_areas[gi])
                    iou = inter / (pa + ga - inter)
                    if iou > 0.5:
                        matched_g.add(gi)
                        matched_p.add(pi)
                        if ga < 1024:
                            self._sm_tp[pc] += 1.0
                            self._sm_iou[pc] += iou
                        break

            for gi in range(1, G):
                gc = int(g_first[gi])
                ga = int(g_areas[gi])
                if gi in matched_g or ga == 0 or not (0 <= gc < self.num_classes) or ga >= 1024:
                    continue
                if g_void[gi] / max(1, ga) > 0.5:
                    continue
                self._sm_fn[gc] += 1.0

            for pi in range(1, P):
                pc = int(p_first[pi])
                pa = int(p_areas[pi])
                if pi in matched_p or pa == 0 or not (0 <= pc < self.num_classes) or pa >= 1024:
                    continue
                if p_void[pi] / max(1, pa) > 0.5:
                    continue
                self._sm_fp[pc] += 1.0

    def eval_step(self, batch, batch_idx=None, log_prefix=None):
        imgs, targets = batch
        img_sizes = [img.shape[-2:] for img in imgs]
        transformed_imgs = self.resize_and_pad_imgs_instance_panoptic(imgs)
        self.network._refiner_valid_sizes = [self.scale_img_size_instance_panoptic(sz) for sz in img_sizes]
        mask_logits_per_layer, class_logits_per_layer = self(transformed_imgs)

        is_crowds = [target["is_crowd"] for target in targets]
        targets_pp = self.to_per_pixel_targets_panoptic(targets)

        if self.eval_last_layer_only:
            layers = [(0, mask_logits_per_layer[-1], class_logits_per_layer[-1])]
            last_k = 0
        else:
            n_layers = len(mask_logits_per_layer)
            layers = [(i, ml, cl) for i, (ml, cl) in enumerate(zip(mask_logits_per_layer, class_logits_per_layer))]
            last_k = n_layers - 1

        for idx_k, mask_logits, class_logits in layers:
            mask_logits = F.interpolate(mask_logits, self.img_size, mode="bilinear", align_corners=False)
            mask_logits = self.revert_resize_and_pad_logits_instance_panoptic(mask_logits, img_sizes)
            preds = self.to_per_pixel_preds_panoptic(
                mask_logits, class_logits, self.stuff_classes, self.mask_thresh, self.overlap_thresh
            )
            self.update_metrics_panoptic(preds, targets_pp, is_crowds, idx_k)
            if idx_k == last_k:
                self._update_small_and_sem_val(preds, targets_pp)

    def on_validation_epoch_end(self):
        self._on_eval_epoch_end_panoptic("val")
        thing_mask = np.zeros(self.num_classes, dtype=bool)
        for c in self._val_thing_set:
            thing_mask[c] = True

        denom = self._sm_tp + 0.5 * self._sm_fp + 0.5 * self._sm_fn
        valid = (denom > 0) & thing_mask
        if valid.any():
            pq_s = float((self._sm_iou[valid] / denom[valid]).mean())
            rq_s = float((self._sm_tp[valid] / denom[valid]).mean())
            sq_s = float(
                np.where(self._sm_tp[valid] > 0, self._sm_iou[valid] / np.maximum(self._sm_tp[valid], 1.0), 0.0).mean()
            )
        else:
            pq_s = rq_s = sq_s = 0.0

        tp = np.diag(self._cm_pan[:, : self.num_classes])
        fp = self._cm_pan[:, : self.num_classes].sum(axis=0) - tp
        fn = self._cm_pan.sum(axis=1) - tp
        u = tp + fp + fn
        miou_pan = float(np.nanmean(np.where(u > 0, tp / np.maximum(u, 1), np.nan)))

        self.log("metrics/val_pq_things_small", pq_s)
        self.log("metrics/val_sq_things_small", sq_s)
        self.log("metrics/val_rq_things_small", rq_s)
        self.log("metrics/val_miou_from_panoptic", miou_pan)
        self._reset_aux_val_stats()


def load_coco_weights_strictly(model: MaskClassificationPanopticFull, ckpt_path: str, is_setting_b: bool = False):
    if ckpt_path.endswith(".safetensors"):
        from safetensors.torch import load_file

        sd = load_file(ckpt_path)
    else:
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = raw.get("state_dict", raw)

    drop_keys = ("class_head", "class_predictor", "criterion.empty_weight")
    if is_setting_b:
        drop_keys = drop_keys + ("attn_mask_probs",)
    filtered = {k: v for k, v in sd.items() if not any(dk in k for dk in drop_keys)}

    model_sd = model.state_dict()
    matched = {}
    for k, v in filtered.items():
        clean_k = k.replace("._orig_mod", "")
        if clean_k in model_sd and model_sd[clean_k].shape == v.shape:
            matched[clean_k] = v
        elif ("network." + clean_k) in model_sd and model_sd["network." + clean_k].shape == v.shape:
            matched["network." + clean_k] = v

    ratio = len(matched) / max(1, len(model_sd))
    print(f"Loaded COCO pretrained keys: {len(matched)}/{len(model_sd)} ({ratio*100:.1f}%)", flush=True)
    if ratio < 0.35:
        raise RuntimeError(
            f"Checkpoint key mismatch! Matched only {ratio*100:.1f}%. "
            f"Ckpt sample={list(sd.keys())[:5]} vs Model sample={list(model_sd.keys())[:5]}."
        )
    model.load_state_dict(matched, strict=False)
    if is_setting_b:
        model.network.attn_mask_probs.fill_(1.0)


def run_sanity_gate(eomt_dir: str, stuff_classes: list, device: Optional[torch.device] = None):
    """Sanity Gate nhanh trước khi train (settingB_v3): kiểm tra zero-init, optimizer, P2a/P2b/SmallCE, P3 PanopticAux, Refiner v3, SKIP_DEAD_AUX_LOSS."""
    from models.vit import ViT

    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    B, H, W = 2, 640, 640

    enc_ref = ViT(img_size=(H, W), backbone_name="vit_small_patch14_reg4_dinov2", ckpt_path="skip")
    net_ref = EoMT(encoder=enc_ref, num_classes=150, num_q=200, num_blocks=3, masked_attn_enabled=False).eval().to(dev)

    enc_full = ViT(img_size=(H, W), backbone_name="vit_small_patch14_reg4_dinov2", ckpt_path="skip")
    net_full = EoMTFull(
        encoder=enc_full,
        num_classes=150,
        num_q=200,
        num_blocks=3,
        masked_attn_enabled=False,
        use_vit_fusion=True,
        use_p1=True,
        use_pointrend=True,
        use_p3=True,
        skip_dead_aux_loss=True,
        refiner_v3=True,
        p3_panoptic_aux=True,
        use_mask_pool=True,
        stuff_classes=stuff_classes,
    ).eval().to(dev)
    net_full.load_state_dict(net_ref.state_dict(), strict=False)

    x_test = torch.rand(B, 3, H, W, device=dev)
    with torch.no_grad():
        ml_ref, cl_ref = net_ref(x_test)
        net_full.eval_refiner = False
        ml_p1, cl_p1 = net_full(x_test)
        net_full.eval_refiner = True
        ml_full, _ = net_full(x_test)
    max_diff_160 = (ml_ref[-1] - ml_p1[-1]).abs().max().item()
    assert max_diff_160 < 1e-4, f"Zero-init equivalence (160x160) failed! max_diff={max_diff_160}"
    max_diff_cls = (cl_ref[-1] - cl_p1[-1]).abs().max().item()
    assert max_diff_cls < 1e-4, f"Zero-init equivalence (MaskPool class) failed! max_diff={max_diff_cls}"
    ref_up = F.interpolate(ml_ref[-1], size=ml_full[-1].shape[-2:], mode="bilinear", align_corners=False)
    max_diff_up = (ref_up - ml_full[-1]).abs().max().item()
    assert max_diff_up < 1e-3, f"Zero-init equivalence (Refiner {ml_full[-1].shape[-2:]}) failed! max_diff={max_diff_up}"
    print(
        f"[Sanity 1/5] Zero-init v3.1+MaskPool OK (160={max_diff_160:.2e}, cls={max_diff_cls:.2e}, up={max_diff_up:.2e})",
        flush=True,
    )

    lit = MaskClassificationPanopticFull(
        network=net_full,
        img_size=(H, W),
        num_classes=150,
        stuff_classes=stuff_classes,
        attn_mask_annealing_enabled=False,
        ckpt_path=None,
        load_ckpt_class_head=False,
        p2_small_sampling=True,
        p2b_matcher_sampling=True,
        p2_ratio=0.25,
        p2_area_thresh=1024,
        p2_area_weight=False,
        p2_adaptive_density=True,
        small_ce_weight=1.3,
        balanced_point_sampling=True,
        point_coefficient=1.0,
        point_num_points=2048,
        p3_dense_sem=True,
        p3_panoptic_aux=True,
        use_mask_pool=True,
        p3_sem_weight=0.2,
        p3_sem_decay=True,
        eval_last_layer_only=True,
        color_jitter_on_gpu=True,
        head_lr_mult=2.0,
        adamw_eps=1e-9,
        separate_no_decay=True,
    ).to(dev)
    lit.log = lambda *a, **kw: None

    opt_cfg = lit.configure_optimizers()
    opt = opt_cfg["optimizer"]
    assert abs(opt.defaults["eps"] - 1e-9) < 1e-12, f"Unexpected AdamW eps: {opt.defaults['eps']}"
    by_name = {pg["name"]: pg for pg in opt.param_groups}
    assert abs(by_name["network.class_head.weight"]["initial_lr"] - lit.lr * lit.head_lr_mult) < 1e-12
    assert by_name["network.ext_fusion.gamma"]["weight_decay"] == 0.0
    assert by_name["network.ext_mask_pool.gamma"]["weight_decay"] == 0.0
    assert abs(by_name["network.ext_mask_pool.gamma"]["initial_lr"] - lit.lr * lit.head_lr_mult) < 1e-12
    assert by_name["network.q.weight"]["weight_decay"] == 0.0
    assert abs(by_name["network.q.weight"]["initial_lr"] - lit.lr * lit.head_lr_mult) < 1e-12
    print(f"[Sanity 2/5] configure_optimizers v3 OK (groups={len(opt.param_groups)}, eps={opt.defaults['eps']:.0e})", flush=True)

    lit.train()
    stuff_set = set(int(c) for c in stuff_classes)
    thing_lbl = next((c for c in range(150) if c not in stuff_set), 7)
    stuff_lbl = next((c for c in range(150) if c in stuff_set), 0)

    gt_m = torch.zeros(2, H, W, dtype=torch.bool, device=dev)
    gt_m[0, 100:115, 100:115] = True  # small Thing: 225 px^2 < 1024
    gt_m[1, 50:400, 50:400] = True    # large Stuff
    tgts = [
        {"masks": gt_m, "labels": torch.tensor([thing_lbl, stuff_lbl], device=dev), "is_crowd": torch.tensor([False, False], device=dev)},
        {"masks": gt_m[:0], "labels": torch.tensor([], dtype=torch.long, device=dev), "is_crowd": torch.tensor([], dtype=torch.bool, device=dev)},
    ]
    imgs_u8 = (x_test * 255.0).to(torch.uint8)
    native_bf16 = dev.type == "cuda" and torch.cuda.get_device_capability(dev)[0] >= 8 and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if native_bf16 else torch.float16
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(dev.type == "cuda")):
        loss = lit.training_step((imgs_u8, tgts), 0)
    assert torch.isfinite(loss), f"Loss not finite: {loss}"
    loss.backward()
    assert net_full.ext_fusion.gamma.grad is not None
    assert net_full.ext_mask_pool.gamma.grad is not None
    assert net_full.ext_mask_pool.mlp[0].weight.grad is not None
    assert net_full.ext_guide_proj.proj.weight.grad is not None
    if net_full.refiner_mode == "upsampler":
        assert net_full.ext_refiner.guide.stem320[0][0].weight.grad is not None
        assert net_full.ext_refiner.upsampler.weight_net[-1].weight.grad is not None
    else:
        assert net_full.ext_refiner.guide.stem640[0].weight.grad is not None
        assert net_full.ext_refiner.query_proj.weight.grad is not None
        assert net_full.ext_refiner.head.out.weight.grad is not None
    assert net_full.ext_sem_head.sem_head.weight.grad is not None
    assert net_full.ext_sem_head.inst_head.weight.grad is not None
    print(f"[Sanity 3/5] Train forward+backward+grad flow v4 (P2a+P2b+SmallCE+PanopticAux+MaskPool+EmptyGT) OK | loss={loss.item():.3f}", flush=True)

    # Check Setting B active layers shrinking: 4 -> 3 -> 1 when probs drop to 0
    lit.train()
    net_full.masked_attn_enabled = True
    net_full.attn_mask_probs.copy_(torch.tensor([1.0, 1.0, 1.0], device=dev))
    with torch.no_grad():
        assert len(net_full(x_test)[0]) == 4
        net_full.attn_mask_probs.copy_(torch.tensor([0.0, 1.0, 1.0], device=dev))
        assert len(net_full(x_test)[0]) == 3
        net_full.attn_mask_probs.copy_(torch.tensor([0.0, 0.0, 0.0], device=dev))
        assert len(net_full(x_test)[0]) == 1
    print("[Sanity 4/5] Setting B SKIP_DEAD_AUX_LOSS (4 -> 3 -> 1 layers) OK", flush=True)

    lit.eval()
    net_full.eval_refiner = True
    with torch.no_grad():
        lit.eval_step(([imgs_u8[0], imgs_u8[1]], [tgts[0], tgts[0]]), 0)
    print("[Sanity 5/5] Eval step (Refiner v3 + Vectorized Val) OK -> ALL SANITY GATES PASSED!", flush=True)

    del enc_ref, net_ref, enc_full, net_full, lit, loss, x_test, imgs_u8
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
