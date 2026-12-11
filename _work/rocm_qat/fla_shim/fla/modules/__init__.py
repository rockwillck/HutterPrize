from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class FusedRMSNormGated(nn.Module):
    """Pure-PyTorch replacement for fla.modules.FusedRMSNormGated.

    Matches fused_rmsnorm_gated_reference in pysrc/kda_reference.py:
        y = (x / sqrt(mean(x^2) + eps)) * weight * sigmoid(g)
    where variance mean is computed in fp32 over the last dimension.
    """

    def __init__(self, hidden_size: int, eps: float = 1e-5, activation: str = "sigmoid", **kwargs):
        super().__init__()
        self.hidden_size = hidden_size
        self.eps = eps
        self.activation = activation
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=torch.float32))

    def forward(self, x: Tensor, g: Tensor) -> Tensor:
        in_dtype = x.dtype
        xf = x.float()
        var = xf.square().mean(dim=-1, keepdim=True)
        rstd = torch.rsqrt(var + self.eps)
        y = xf * rstd * self.weight.float()
        if self.activation == "sigmoid":
            y = y * torch.sigmoid(g.float())
        elif self.activation in ("silu", "swish"):
            y = y * F.silu(g.float())
        elif self.activation is not None:
            raise ValueError(f"Unsupported activation: {self.activation}")
        return y.to(in_dtype)
