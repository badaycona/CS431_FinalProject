from typing import Sequence
import torch
import torch.nn as nn


class ViTFeatureFusion(nn.Module):
    """Hợp nhất patch tokens đa tầng từ L1 [2, 5, 8] + tầng cuối L2 qua LayerNorm độc lập & zero-init residual."""

    def __init__(self, embed_dim: int = 384, fusion_layers: Sequence[int] = (2, 5, 8)):
        super().__init__()
        self.fusion_layers = tuple(fusion_layers)
        n_branches = len(self.fusion_layers) + 1
        self.norms = nn.ModuleList([nn.LayerNorm(embed_dim) for _ in range(n_branches)])
        self.proj = nn.Linear(n_branches * embed_dim, embed_dim)
        self.gamma = nn.Parameter(torch.zeros(embed_dim))

    def forward(self, final_patches: torch.Tensor, mid_patches: Sequence[torch.Tensor]) -> torch.Tensor:
        if len(mid_patches) != len(self.fusion_layers):
            raise ValueError(f"Expected {len(self.fusion_layers)} mid layers, got {len(mid_patches)}")
        normed = [
            self.norms[i](feat.to(dtype=final_patches.dtype, device=final_patches.device))
            for i, feat in enumerate(mid_patches)
        ]
        normed.append(self.norms[-1](final_patches))
        delta = self.proj(torch.cat(normed, dim=-1))
        return final_patches + self.gamma.to(dtype=delta.dtype, device=delta.device) * delta
