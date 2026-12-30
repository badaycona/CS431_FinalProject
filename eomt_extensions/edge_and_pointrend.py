from typing import List, Optional, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F


def point_sample(x: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
    """Nội suy đặc trưng/logit tại tọa độ chuẩn hóa [0, 1]. x: (N, C, H, W), coords: (N, P, 2) -> (N, C, P)."""
    grid = coords[:, :, None].to(x.dtype) * 2.0 - 1.0
    return F.grid_sample(x, grid, align_corners=False).squeeze(-1)


class ImageGuide(nn.Module):
    """CNN nhẹ đa tỉ lệ cho EoMT:
    - guide_mode='320' (Phương án A mới): 2 lớp Conv 3x3 tại 320x320 (32ch, RF=7x7 trên ảnh 640) -> fine_320,
      rồi down160 + ctx160 -> fine_160 (64ch) cho P1.
    - guide_mode='640' (tương thích checkpoint v3 cũ): stem640 (16ch) + down320 + down160 + ctx160.
    - multiscale=False (tương thích checkpoint v2 cũ): chỉ xuất fine_160.
    """

    def __init__(self, dim: int = 64, high_dim: int = 32, multiscale: bool = True, guide_mode: str = "320"):
        super().__init__()
        self.dim = dim
        self.high_dim = high_dim
        self.multiscale = multiscale
        self.guide_mode = guide_mode if multiscale else "legacy"

        def blk(in_ch: int, out_ch: int, stride: int, groups: int = 8) -> nn.Sequential:
            g = min(groups, out_ch)
            while out_ch % g != 0:
                g -= 1
            return nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False),
                nn.GroupNorm(g, out_ch),
                nn.GELU(),
            )

        if self.guide_mode == "320":
            self.stem320 = nn.Sequential(
                blk(3, high_dim, stride=2, groups=8),
                blk(high_dim, high_dim, stride=1, groups=8),
            )
            self.down160 = blk(high_dim, dim, stride=2, groups=8)
            self.ctx160 = blk(dim, dim, stride=1, groups=8)
        elif self.guide_mode == "640":
            self.stem640 = blk(3, high_dim, stride=1, groups=4)
            self.down320 = blk(high_dim, dim // 2, stride=2, groups=8)
            self.down160 = blk(dim // 2, dim, stride=2, groups=8)
            self.ctx160 = blk(dim, dim, stride=1, groups=8)
        else:
            self.net = nn.Sequential(
                blk(3, dim // 2, 2, groups=8),
                blk(dim // 2, dim, 2, groups=8),
                blk(dim, dim, 1, groups=8),
            )

    def forward(self, img: torch.Tensor) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        if self.guide_mode == "legacy":
            return self.net(img)
        if self.guide_mode == "320":
            fine_320 = self.stem320(img)
            fine_160 = self.ctx160(self.down160(fine_320))
            return fine_320, fine_160
        fine_640 = self.stem640(img)
        x = self.down320(fine_640)
        x = self.down160(x)
        fine_160 = self.ctx160(x)
        return fine_640, fine_160


class EdgeAwareUpsampler(nn.Module):
    """Phương án A: Phóng biên tổ hợp lồi 160x160 -> 320x320 (kiểu CARAFE/SAPA/FADE).
    - Nhận fine_320 (32ch, có grad) + proj(upscaled_160.detach()) (32ch, ngữ nghĩa DINOv2).
    - Dự đoán 9 trọng số lân cận 3x3: W = softmax(log_bilinear_prior + delta_w), zero-init -> bước 0 = bilinear 100%.
    - Tổ hợp lồi (W >= 0, sum(W) = 1) dùng chung cho mọi mask -> không thể tạo khe VOID hay xóa segment.
    """

    def __init__(self, fine_dim: int = 32, embed_dim: int = 384, hidden_dim: int = 32):
        super().__init__()
        self.sem_proj = nn.Sequential(
            nn.Conv2d(embed_dim, 32, kernel_size=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
        )
        self.weight_net = nn.Sequential(
            nn.Conv2d(fine_dim + 32, hidden_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, hidden_dim),
            nn.GELU(),
            nn.Conv2d(hidden_dim, 9, kernel_size=3, padding=1),
        )
        nn.init.zeros_(self.weight_net[-1].weight)
        nn.init.zeros_(self.weight_net[-1].bias)

        # Bilinear 2x (align_corners=False) exact weights on 3x3 neighborhood (row-major 0..8, center=4)
        prior = torch.zeros(1, 9, 2, 2, dtype=torch.float32)
        # sub-pixel (0, 0): top-left (-0.25, -0.25) -> (0,0)=1/16, (0,1)=3/16, (1,0)=3/16, (1,1)=9/16
        prior[0, [0, 1, 3, 4], 0, 0] = torch.tensor([1.0, 3.0, 3.0, 9.0]) / 16.0
        # sub-pixel (0, 1): top-right (-0.25, +0.25) -> (0,1)=3/16, (0,2)=1/16, (1,1)=9/16, (1,2)=3/16
        prior[0, [1, 2, 4, 5], 0, 1] = torch.tensor([3.0, 1.0, 9.0, 3.0]) / 16.0
        # sub-pixel (1, 0): bottom-left (+0.25, -0.25) -> (1,0)=3/16, (1,1)=9/16, (2,0)=1/16, (2,1)=3/16
        prior[0, [3, 4, 6, 7], 1, 0] = torch.tensor([3.0, 9.0, 1.0, 3.0]) / 16.0
        # sub-pixel (1, 1): bottom-right (+0.25, +0.25) -> (1,1)=9/16, (1,2)=3/16, (2,1)=3/16, (2,2)=1/16
        prior[0, [4, 5, 7, 8], 1, 1] = torch.tensor([9.0, 3.0, 3.0, 1.0]) / 16.0
        self.register_buffer("bilinear_log_prior", torch.log(prior.clamp(min=1e-5)), persistent=False)

    def predict_weights(self, fine_320: torch.Tensor, upscaled_160: torch.Tensor) -> torch.Tensor:
        sem_160 = self.sem_proj(upscaled_160.detach().to(dtype=fine_320.dtype))
        sem_320 = F.interpolate(sem_160, size=fine_320.shape[-2:], mode="bilinear", align_corners=False)
        delta_w = self.weight_net(torch.cat([fine_320, sem_320], dim=1))
        H2, W2 = delta_w.shape[-2], delta_w.shape[-1]
        prior = self.bilinear_log_prior.to(dtype=delta_w.dtype, device=delta_w.device)
        prior_full = prior.repeat(1, 1, (H2 + 1) // 2, (W2 + 1) // 2)[:, :, :H2, :W2]
        return F.softmax((prior_full + delta_w).float(), dim=1).to(delta_w.dtype)

    @staticmethod
    def upsample_masks(masks_160: torch.Tensor, weights_320: torch.Tensor) -> torch.Tensor:
        """Phóng (B, K, H, W) -> (B, K, 2H, 2W) bằng tổ hợp lồi 3x3 weights_320 (B, 9, 2H, 2W)."""
        squeeze_b = False
        if masks_160.ndim == 3:
            masks_160 = masks_160.unsqueeze(0)
            squeeze_b = True
        B, K, H, W = masks_160.shape
        if K == 0:
            out = masks_160.new_empty((B, 0, H * 2, W * 2))
            return out[0] if squeeze_b else out
        padded = F.pad(masks_160.reshape(B * K, 1, H, W), (1, 1, 1, 1), mode="replicate")
        unfolded = F.unfold(padded, kernel_size=3).view(B, K, 9, H, W)
        unfolded_2x = unfolded.repeat_interleave(2, dim=-2).repeat_interleave(2, dim=-1)
        H2, W2 = weights_320.shape[-2], weights_320.shape[-1]
        if unfolded_2x.shape[-2:] != (H2, W2):
            unfolded_2x = unfolded_2x[:, :, :, :H2, :W2]
        out = (unfolded_2x * weights_320[:, None].to(unfolded_2x.dtype)).sum(dim=2)
        return out[0] if squeeze_b else out


class GuideToUpscaleProj(nn.Module):
    """P1: Conv 1x1 zero-init cộng đặc trưng cạnh ImageGuide (64ch, 160x160) thẳng vào đầu ra Upscale (384ch)."""

    def __init__(self, in_dim: int = 64, out_dim: int = 384):
        super().__init__()
        self.proj = nn.Conv2d(in_dim, out_dim, kernel_size=1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, guide_feat: torch.Tensor) -> torch.Tensor:
        return self.proj(guide_feat)


class PointHead(nn.Module):
    """Query-Conditioned PointRend MLP:
    - Đầu vào: fine (fine_640 + fine_160 = 80ch) + query_feat (32ch, chiếu từ mask_head(q)) + coarse (1ch).
    - Đầu ra kẹp biên độ: coarse + residual_scale * tanh(out(x)), zero-init -> diff=0.0 tại bước 0.
    - Hỗ trợ query_dim=0 và residual_scale=None để tương thích ngược checkpoint v2.
    """

    def __init__(
        self,
        in_dim: int = 80,
        hidden: int = 256,
        num_layers: int = 3,
        query_dim: int = 32,
        residual_scale: Optional[float] = 2.0,
    ):
        super().__init__()
        self.query_dim = query_dim
        self.residual_scale = residual_scale
        self.fcs = nn.ModuleList()
        dim = in_dim + query_dim + 1
        for _ in range(num_layers):
            self.fcs.append(nn.Conv1d(dim, hidden, kernel_size=1))
            dim = hidden + 1
        self.out = nn.Conv1d(dim, 1, kernel_size=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(
        self,
        fine: torch.Tensor,
        coarse: torch.Tensor,
        query_feat: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        coarse = coarse.to(dtype=fine.dtype, device=fine.device)
        if query_feat is not None and self.query_dim > 0:
            x = torch.cat([fine, query_feat.to(dtype=fine.dtype, device=fine.device), coarse], dim=1)
        else:
            x = torch.cat([fine, coarse], dim=1)
        for fc in self.fcs:
            x = torch.cat([F.relu(fc(x)), coarse], dim=1)
        delta = self.out(x)
        if self.residual_scale is not None and self.residual_scale > 0:
            delta = float(self.residual_scale) * torch.tanh(delta)
        return coarse + delta


def select_candidate_queries(
    class_logits_1img: torch.Tensor,
    keep_thresh: float = 0.80,
    align_small_rescue: bool = True,
    small_fg_min: float = 0.40,
    small_obj_min: float = 0.80,
    e3_cls_lb: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Lọc query ứng viên trên 1 ảnh: khớp cả luồng chuẩn, E3 và Small Rescue, loại 100% no-object rác."""
    probs = class_logits_1img.softmax(-1)
    p_no_obj = probs[:, -1]
    fg_scores, _ = probs[:, :-1].max(-1)
    top_scores, top_classes = probs.max(-1)
    not_no_obj = top_classes.ne(class_logits_1img.shape[-1] - 1)

    keep = not_no_obj & (top_scores > keep_thresh)
    if e3_cls_lb is not None:
        keep = keep | (not_no_obj & (top_scores > e3_cls_lb))
    if align_small_rescue:
        keep = keep | ((fg_scores >= small_fg_min) & ((1.0 - p_no_obj) >= small_obj_min))
    return keep, fg_scores


@torch.no_grad()
def fast_guided_filter_masks(
    guide_rgb_01: torch.Tensor,
    masks_prob: torch.Tensor,
    radius: int = 2,
    eps: float = 1e-3,
) -> torch.Tensor:
    """Fast Guided Filter (grayscale luminance guide, cửa sổ 2r+1) tinh chỉnh xác suất K mask trên ảnh 640x640."""
    if masks_prob.shape[0] == 0:
        return masks_prob
    ksize = 2 * radius + 1
    I = (
        0.299 * guide_rgb_01[0] + 0.587 * guide_rgb_01[1] + 0.114 * guide_rgb_01[2]
    )[None, None].float()
    P = masks_prob[:, None].float()

    def box(x: torch.Tensor) -> torch.Tensor:
        return F.avg_pool2d(x, kernel_size=ksize, stride=1, padding=radius)

    mean_I = box(I)
    mean_II = box(I * I)
    var_I = (mean_II - mean_I * mean_I).clamp(min=0.0)

    mean_P = box(P)
    mean_IP = box(I * P)
    cov_IP = mean_IP - mean_I * mean_P

    a = cov_IP / (var_I + eps)
    b = mean_P - a * mean_I
    q = box(a) * I + box(b)
    return q[:, 0].clamp(0.0, 1.0).to(masks_prob.dtype)


class BoundaryRefiner(nn.Module):
    """Query-Conditioned 1-Step BoundaryRefiner (v3) & tương thích ngược v2:
    - v3: ImageGuide xuất (fine_640 [16ch], fine_160 [64ch]); ghép query_proj (32ch từ mask_head(q));
      chạy ĐÚNG 1 vòng trực tiếp tại 640x640 (khớp 100% Train=Eval); kẹp biên độ 2.0*tanh;
      khóa chống tạo khe rỗng VOID giữa Top-1 và Top-2 ở biên tranh chấp.
    """

    def __init__(
        self,
        guide_dim: int = 64,
        hidden: int = 256,
        steps: int = 1,
        num_points: int = 8192,
        keep_thresh: float = 0.80,
        align_small_rescue: bool = True,
        active_thresh: float = 0.05,
        embed_dim: int = 384,
        high_dim: int = 16,
        query_dim: int = 32,
        residual_scale: Optional[float] = 2.0,
        anti_void_guard: bool = True,
        refiner_v3: bool = True,
        refiner_mode: Optional[str] = None,
    ):
        super().__init__()
        if refiner_mode is None:
            refiner_mode = "pointrend_v3" if refiner_v3 else "pointrend_v2"
        self.refiner_mode = refiner_mode
        self.refiner_v3 = (refiner_mode == "pointrend_v3")
        self.anti_void_guard = anti_void_guard
        self.steps = 1 if refiner_mode in ("upsampler", "pointrend_v3") else steps
        self.num_points = num_points
        self.keep_thresh = keep_thresh
        self.align_small_rescue = align_small_rescue
        self.active_thresh = active_thresh

        if refiner_mode == "upsampler":
            self.guide = ImageGuide(dim=guide_dim, high_dim=32, multiscale=True, guide_mode="320")
            self.upsampler = EdgeAwareUpsampler(fine_dim=32, embed_dim=embed_dim, hidden_dim=32)
            self.query_proj = None
            self.head = None
        elif refiner_mode == "pointrend_v3":
            self.guide = ImageGuide(dim=guide_dim, high_dim=high_dim, multiscale=True, guide_mode="640")
            self.upsampler = None
            self.query_proj = nn.Linear(embed_dim, query_dim)
            self.head = PointHead(
                in_dim=high_dim + guide_dim,
                hidden=hidden,
                query_dim=query_dim,
                residual_scale=residual_scale,
            )
        else:
            self.guide = ImageGuide(dim=guide_dim, high_dim=0, multiscale=False, guide_mode="legacy")
            self.upsampler = None
            self.query_proj = None
            self.head = PointHead(
                in_dim=guide_dim,
                hidden=hidden,
                query_dim=0,
                residual_scale=None,
            )

    @torch.no_grad()
    def refine_kept_upsampler(
        self,
        mk_160: torch.Tensor,
        fine_320_1img: torch.Tensor,
        upscaled_160_1img: torch.Tensor,
    ) -> torch.Tensor:
        """Phương án A: phóng K mask (K, 160, 160) -> (K, 320, 320) bằng EdgeAwareUpsampler."""
        if self.upsampler is None or mk_160.shape[0] == 0:
            return F.interpolate(mk_160[:, None], scale_factor=2, mode="bilinear", align_corners=False)[:, 0]
        w_320 = self.upsampler.predict_weights(fine_320_1img, upscaled_160_1img)
        return self.upsampler.upsample_masks(mk_160, w_320)

    def _sample_multiscale_fine(
        self,
        fine: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        coords_split: List[torch.Tensor],
    ) -> torch.Tensor:
        if isinstance(fine, tuple):
            f640, f160 = fine
            c640, c160 = f640.shape[1], f160.shape[1]
            B_split = len(coords_split)
            if B_split == 1:
                c = coords_split[0]
                if len(c) == 0:
                    return f160.new_zeros((0, c640 + c160, 0))
                P = c.shape[1]
                flat_c = c.reshape(1, -1, 2)
                p640 = point_sample(f640[0:1], flat_c).view(c640, -1, P).transpose(0, 1)
                p160 = point_sample(f160[0:1], flat_c).view(c160, -1, P).transpose(0, 1)
                return torch.cat([p640, p160], dim=1)

            max_c = max((len(c) for c in coords_split), default=0)
            if max_c == 0:
                return f160.new_zeros((0, c640 + c160, 0))
            
            first_c = coords_split[0]
            P = first_c.shape[1] if len(first_c) > 0 else coords_split[next(i for i, c in enumerate(coords_split) if len(c) > 0)].shape[1]
            
            coords_pad = first_c.new_zeros((B_split, max_c * P, 2))
            for b, c in enumerate(coords_split):
                n_pts = len(c)
                if n_pts > 0:
                    coords_pad[b, :n_pts * P] = c.reshape(-1, 2)

            pts640 = point_sample(f640, coords_pad).view(B_split, c640, max_c, P).permute(0, 2, 1, 3)
            pts160 = point_sample(f160, coords_pad).view(B_split, c160, max_c, P).permute(0, 2, 1, 3)
            pts = torch.cat([pts640, pts160], dim=2)

            chunks = []
            for b, c in enumerate(coords_split):
                n_pts = len(c)
                if n_pts > 0:
                    chunks.append(pts[b, :n_pts])
            if not chunks:
                return f160.new_zeros((0, c640 + c160, 0))
            return torch.cat(chunks, dim=0)

        C = fine.shape[1]
        B_split = len(coords_split)
        if B_split == 1:
            c = coords_split[0]
            if len(c) == 0:
                return fine.new_zeros((0, C, 0))
            P = c.shape[1]
            return point_sample(fine[0:1], c.reshape(1, -1, 2)).view(C, -1, P).transpose(0, 1)

        max_c = max((len(c) for c in coords_split), default=0)
        if max_c == 0:
            return fine.new_zeros((0, C, 0))
        
        first_c = coords_split[0]
        P = first_c.shape[1] if len(first_c) > 0 else coords_split[next(i for i, c in enumerate(coords_split) if len(c) > 0)].shape[1]
        
        coords_pad = first_c.new_zeros((B_split, max_c * P, 2))
        for b, c in enumerate(coords_split):
            n_pts = len(c)
            if n_pts > 0:
                coords_pad[b, :n_pts * P] = c.reshape(-1, 2)

        pts = point_sample(fine, coords_pad).view(B_split, C, max_c, P).permute(0, 2, 1, 3)
        chunks = []
        for b, c in enumerate(coords_split):
            n_pts = len(c)
            if n_pts > 0:
                chunks.append(pts[b, :n_pts])
        if not chunks:
            return fine.new_zeros((0, C, 0))
        return torch.cat(chunks, dim=0)

    def point_logits(
        self,
        fine: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        coarse: torch.Tensor,
        coords: torch.Tensor,
        counts: List[int],
        query_emb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if coarse.shape[0] == 0 or sum(counts) == 0:
            return coarse.new_zeros((0, 1, coords.shape[1]))
        P = coords.shape[1]
        fine_pts = self._sample_multiscale_fine(fine, list(coords.split(counts)))
        coarse_pts = point_sample(coarse, coords)
        q_pts = None
        if self.query_proj is not None and query_emb is not None:
            q_pts = self.query_proj(query_emb.to(dtype=fine_pts.dtype, device=fine_pts.device))[:, :, None].expand(-1, -1, P)
        return self.head(fine_pts, coarse_pts, query_feat=q_pts)

    def _pick_uncertain_top2(
        self,
        mk: torch.Tensor,
        scores_k: torch.Tensor,
        valid_hw: Optional[Tuple[int, int]] = None,
        canvas_hw: Optional[Tuple[int, int]] = None,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Trả về (flat_pixel_indices [P], top_query_indices [top_m, P]) chỉ trong vùng ảnh hợp lệ."""
        K, H, W = mk.shape
        if K == 0:
            return None, None
        top_m = min(2, K)
        probs = mk.sigmoid()
        top = (scores_k[:, None, None] * probs).topk(top_m, dim=0)
        margin = top.values[0] - top.values[1] if top_m > 1 else torch.ones_like(mk[0])
        winner = probs.gather(0, top.indices[:1])[0]
        near_half = 2.0 * (winner - 0.5).abs()
        u = torch.where(top.values[0] > self.active_thresh, torch.minimum(margin, near_half), near_half)

        if valid_hw is not None and canvas_hw is not None:
            sh_s = max(1, min(H, round(valid_hw[0] * H / canvas_hw[0])))
            sw_s = max(1, min(W, round(valid_hw[1] * W / canvas_hw[1])))
            u_valid = u[:sh_s, :sw_s]
            P = min(self.num_points, sh_s * sw_s)
            local_idx = u_valid.reshape(-1).topk(P, largest=False).indices
            py = local_idx // sw_s
            px = local_idx % sw_s
            idx = py * W + px
        else:
            P = min(self.num_points, H * W)
            idx = u.reshape(-1).topk(P, largest=False).indices

        top_q = top.indices.reshape(top_m, -1).gather(1, idx[None].expand(top_m, -1))
        return idx, top_q

    @torch.no_grad()
    def refine_kept_single(
        self,
        mk_160: torch.Tensor,
        scores_k: torch.Tensor,
        fine_1img: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        valid_hw: Optional[Tuple[int, int]] = None,
        query_emb_k: Optional[torch.Tensor] = None,
        target_hw: Tuple[int, int] = (640, 640),
    ) -> torch.Tensor:
        """Tinh chỉnh K query đã chọn: (K, h0, w0) -> (K, 640, 640).
        - v3: 1 bước duy nhất trực tiếp trên 640x640, dùng (fine_640, fine_160) + query_proj + anti-VOID guard.
        - v2: giữ nguyên 2 bước 160->320->640 cho tương thích checkpoint cũ.
        """
        K, h0, w0 = mk_160.shape
        if self.refiner_v3:
            H_out, W_out = target_hw
            if K == 0:
                return mk_160.new_empty((0, H_out, W_out))
            mk = F.interpolate(mk_160[:, None], size=(H_out, W_out), mode="bilinear", align_corners=False)
            idx, top_q = self._pick_uncertain_top2(mk[:, 0], scores_k, valid_hw=valid_hw, canvas_hw=(H_out, W_out))
            if idx is None or top_q is None:
                return mk[:, 0]
            top_m, P = top_q.shape
            coords = torch.stack(((idx % W_out + 0.5) / float(W_out), (idx // W_out + 0.5) / float(H_out)), dim=-1)

            if isinstance(fine_1img, tuple):
                f640, f160 = fine_1img
                p640 = point_sample(f640, coords[None])  # (1, 16, P)
                p160 = point_sample(f160, coords[None])  # (1, 64, P)
                fine_pts = torch.cat([p640, p160], dim=1).expand(top_m, -1, -1)
            else:
                fine_pts = point_sample(fine_1img, coords[None]).expand(top_m, -1, -1)

            q_pts = None
            if self.query_proj is not None and query_emb_k is not None:
                q_proj_k = self.query_proj(query_emb_k.to(dtype=fine_pts.dtype, device=fine_pts.device))  # (K, 32)
                # Gather query vector tương ứng với từng vị trí top_q: (top_m, P, 32) -> (top_m, 32, P)
                q_pts = q_proj_k[top_q].permute(0, 2, 1).contiguous()

            mk_flat = mk.view(K, H_out * W_out)
            coarse_pts = mk_flat[top_q, idx[None].expand(top_m, -1)][:, None, :]  # (top_m, 1, P)
            new_pts = self.head(fine_pts, coarse_pts, query_feat=q_pts)[:, 0, :].to(mk.dtype)  # (top_m, P)

            if self.anti_void_guard and top_m == 2:
                old_pair = coarse_pts[:, 0, :].to(mk.dtype)
                old_max = old_pair.max(dim=0).values
                old_min = old_pair.min(dim=0).values
                new_max = new_pts.max(dim=0).values
                # Biên tranh chấp giữa 2 vật thể đang sống -> giữ người thắng giữa Top-1/Top-2 không rơi thành VOID
                disputed_crack = (old_max > 0.0) & (old_min > -1.0) & (new_max <= 0.0)
                if bool(disputed_crack.any().item()):
                    shift = torch.where(disputed_crack, (0.05 - new_max).clamp(min=0.0), new_pts.new_zeros(()))
                    new_pts = new_pts + shift[None, :]

            mk_flat[top_q, idx[None].expand(top_m, -1)] = new_pts
            return mk[:, 0]

        # Legacy v2 path (2-step 160->320->640)
        canvas_hw = (h0 * (2 ** self.steps), w0 * (2 ** self.steps))
        if K == 0:
            return mk_160.new_empty((0, canvas_hw[0], canvas_hw[1]))
        mk = mk_160[:, None]
        for _ in range(self.steps):
            mk = F.interpolate(mk, scale_factor=2, mode="bilinear", align_corners=False)
            _, _, H, W = mk.shape
            idx, top_q = self._pick_uncertain_top2(mk[:, 0], scores_k, valid_hw=valid_hw, canvas_hw=canvas_hw)
            if idx is None or top_q is None:
                continue
            top_m, P = top_q.shape
            coords = torch.stack(((idx % W + 0.5) / float(W), (idx // W + 0.5) / float(H)), dim=-1)
            fine_src = fine_1img[1] if isinstance(fine_1img, tuple) else fine_1img
            fine_pts = point_sample(fine_src, coords[None]).expand(top_m, -1, -1)
            mk_flat = mk.view(K, H * W)
            coarse_pts = mk_flat[top_q, idx[None].expand(top_m, -1)][:, None, :]
            new_pts = self.head(fine_pts, coarse_pts)[:, 0, :].to(mk.dtype)
            mk_flat[top_q, idx[None].expand(top_m, -1)] = new_pts
        return mk[:, 0]

    @torch.no_grad()
    def refine(
        self,
        mask_logits: torch.Tensor,
        class_logits: torch.Tensor,
        fine: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        valid_sizes: Optional[List[Tuple[int, int]]] = None,
        e3_cls_lb: Optional[float] = None,
        query_emb: Optional[torch.Tensor] = None,
        target_hw: Tuple[int, int] = (640, 640),
    ) -> torch.Tensor:
        """Tương thích giao diện (B, Q, h0, w0) -> (B, Q, H_out, W_out)."""
        B, Q, h0, w0 = mask_logits.shape
        H_out, W_out = target_hw if self.refiner_v3 else (h0 * (2 ** self.steps), w0 * (2 ** self.steps))
        out = F.interpolate(mask_logits, size=(H_out, W_out), mode="bilinear", align_corners=False)
        for i in range(B):
            keep, fg_scores = select_candidate_queries(
                class_logits[i],
                keep_thresh=self.keep_thresh,
                align_small_rescue=self.align_small_rescue,
                e3_cls_lb=e3_cls_lb,
            )
            if not bool(keep.any().item()):
                continue
            vhw = valid_sizes[i] if valid_sizes is not None else None
            fine_i = (fine[0][i : i + 1], fine[1][i : i + 1]) if isinstance(fine, tuple) else fine[i : i + 1]
            q_i = query_emb[i, keep] if query_emb is not None else None
            refined_k = self.refine_kept_single(
                mask_logits[i, keep],
                fg_scores[keep],
                fine_i,
                valid_hw=vhw,
                query_emb_k=q_i,
                target_hw=(H_out, W_out),
            )
            out[i, keep] = refined_k.to(out.dtype)
        return out
