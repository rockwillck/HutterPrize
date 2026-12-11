from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def causal_conv1d(
    x: Tensor,
    weight: Tensor,
    bias: Tensor | None = None,
    activation: str | None = "silu",
    cu_seqlens: Tensor | None = None,
    initial_state: Tensor | None = None,
    output_final_state: bool = False,
    **kwargs,
):
    """Pure-PyTorch vectorized shift-multiply-add causal conv1d (avoids MIOpen conv1d fallbacks on ROCm).

    Args:
        x: [B, T, D]
        weight: [D, W] where weight[:, W - 1] multiplies newest sample t and weight[:, 0] multiplies t - (W - 1).
        cu_seqlens: optional 1D int tensor [N_docs + 1] (requires B == 1). Zeroes state across document boundaries.
        initial_state: optional [B, W - 1, D] left-context tail from the prior chunk.
        output_final_state: if True, also return detached [B, W - 1, D] tail for stateful carry.
    Returns:
        (out, final_state) where out has shape [B, T, D].
    """
    B, T, D = x.shape
    W = weight.shape[-1]
    in_dtype = x.dtype

    wt = weight.to(in_dtype)
    if W > 1:
        if initial_state is not None:
            xp = torch.cat([initial_state.to(in_dtype), x], dim=1)  # [B, (W - 1) + T, D]
        else:
            xp = F.pad(x, (0, 0, W - 1, 0))  # [B, (W - 1) + T, D]
    else:
        xp = x

    # Pure elementwise shifted multiply-add (zero MIOpen calls)
    y = xp[:, (W - 1) : (W - 1 + T), :] * wt[:, W - 1]
    for j in range(W - 2, -1, -1):
        y = y + xp[:, j : (j + T), :] * wt[:, j]

    if bias is not None:
        y = y + bias.to(in_dtype)

    if cu_seqlens is not None and W > 1:
        assert B == 1, "cu_seqlens requires B == 1"
        bounds = cu_seqlens.to(torch.int64)
        starts = bounds[1:-1]
        starts = starts[(starts > 0) & (starts < T)]
        if starts.numel() > 0:
            offsets = torch.arange(W - 1, device=x.device, dtype=torch.int64)
            fix_pos = (starts.unsqueeze(1) + offsets.unsqueeze(0)).reshape(-1)
            fix_pos = fix_pos[fix_pos < T].unique()
            doc_idx = torch.bucketize(fix_pos, bounds[1:], right=True)
            doc_starts = bounds[doc_idx]
            tap_offsets = torch.arange(-(W - 1), 1, device=x.device, dtype=torch.int64)
            sample_pos = fix_pos.unsqueeze(1) + tap_offsets.unsqueeze(0)
            valid = sample_pos >= doc_starts.unsqueeze(1)
            clamped_pos = sample_pos.clamp(min=0)
            vals = x[0, clamped_pos, :] * valid.unsqueeze(-1).to(in_dtype)
            recomp = (vals * wt.transpose(0, 1).unsqueeze(0)).sum(dim=1)
            if bias is not None:
                recomp = recomp + bias.to(in_dtype).unsqueeze(0)
            y = y.clone()
            y[0, fix_pos, :] = recomp

    if activation == "silu":
        y = F.silu(y)
    elif activation is not None:
        raise ValueError(f"Unsupported activation: {activation}")
    final_state = xp[:, -(W - 1) :, :].detach() if (output_final_state and W > 1) else None
    return y, final_state
