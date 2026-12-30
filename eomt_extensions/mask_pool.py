import torch
import torch.nn as nn


class MaskPoolClassRefiner(nn.Module):
    """Mask-Pooled High-Res Class Refinement trên bản đồ 160x160 (zero-init residual)."""

    def __init__(self, embed_dim: int = 384):
        super().__init__()
        self.norm = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        self.gamma = nn.Parameter(torch.zeros(embed_dim))

    def forward(
        self,
        q: torch.Tensor,
        upscaled: torch.Tensor,
        mask_logits: torch.Tensor,
    ) -> torch.Tensor:
        """
        q: (B, Q, C)
        upscaled: (B, C, H, W)
        mask_logits: (B, Q, H, W)
        """
        m = mask_logits.detach()
        pos = (m > 0).to(dtype=torch.float32)
        w_raw = torch.sigmoid(m.float()) * pos
        w_sum = w_raw.sum(dim=(-2, -1), keepdim=True)
        has_fg = (w_sum.squeeze(-1).squeeze(-1) > 1e-4).unsqueeze(-1).to(dtype=q.dtype)
        w = (w_raw / w_sum.clamp(min=1e-6)).to(dtype=upscaled.dtype)
        f_obj = torch.einsum("bqhw,bchw->bqc", w, upscaled)
        delta = self.mlp(self.norm(f_obj)).to(dtype=q.dtype) * self.gamma.to(dtype=q.dtype) * has_fg
        return q + delta
