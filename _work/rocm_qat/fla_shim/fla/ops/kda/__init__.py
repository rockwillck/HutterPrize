from __future__ import annotations

import torch
from torch import Tensor

SOFTPLUS_THRESHOLD = 20.0
L2NORM_EPS = 1e-6


def _kda_softplus(x: Tensor) -> Tensor:
    return torch.where(x > SOFTPLUS_THRESHOLD, x, torch.log1p(torch.exp(x.clamp(max=SOFTPLUS_THRESHOLD))))


def _l2norm(x: Tensor, eps: float = L2NORM_EPS) -> Tensor:
    return x * torch.rsqrt(x.square().sum(dim=-1, keepdim=True) + eps)


_CONST_CACHE: dict[tuple[int, torch.device], tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]] = {}


def _get_consts(C: int, device: torch.device):
    key = (C, device)
    c = _CONST_CACHE.get(key)
    if c is None:
        j = torch.arange(C, device=device).view(C, 1, 1)
        t = torch.arange(C, device=device).view(1, C, 1)
        s = torch.arange(C, device=device).view(1, 1, C)
        tril_map = ((s < j) & (j <= t)).to(torch.float32).reshape(C, C * C).contiguous()
        pref_map = torch.triu(torch.ones((C, C), dtype=torch.float32, device=device))
        suf_map = torch.triu(torch.ones((C, C), dtype=torch.float32, device=device), diagonal=1)
        causal_ge = torch.tril(torch.ones((C, C), dtype=torch.bool, device=device))
        causal_gt = torch.tril(torch.ones((C, C), dtype=torch.bool, device=device), diagonal=-1)
        eye = torch.eye(C, dtype=torch.float32, device=device)
        c = (tril_map, pref_map, suf_map, causal_ge, causal_gt, eye)
        _CONST_CACHE[key] = c
    return c


def _invert_unit_lower_tri(A: Tensor, C: int, eye: Tensor) -> Tensor:
    """Exact inverse (I + A)^{-1} for strictly-lower-triangular [..., C, C] via log2(C) factors."""
    inv = eye - A
    p = A @ A
    step = 2
    while step < C:
        inv = (eye + p) @ inv
        step *= 2
        if step < C:
            p = p @ p
    return inv


def _chunk_kda_exact_5d(
    qn_flat: Tensor,
    kn_flat: Tensor,
    vf_flat: Tensor,
    bf_flat: Tensor,
    gt_flat: Tensor,
    cu_seqlens: Tensor | None,
    initial_state: Tensor | None,
    output_final_state: bool,
    B: int,
    T: int,
    H: int,
    K: int,
    V: int,
    C: int,
    N_chunks: int,
    T_pad: int,
    in_dtype: torch.dtype,
):
    BH = B * H
    device = qn_flat.device
    if cu_seqlens is not None:
        assert B == 1, "cu_seqlens requires B == 1"
        cu = cu_seqlens.to(torch.int64)
        pos = torch.arange(T_pad, device=device, dtype=torch.int64)
        doc_ids = torch.bucketize(pos, cu[1:], right=True)
        doc_c = doc_ids.view(N_chunks, C)
        doc_prev = torch.empty(N_chunks, dtype=torch.int64, device=device)
        doc_prev[0] = -2
        if N_chunks > 1:
            doc_prev[1:] = doc_c[:-1, -1]
        same_doc = (doc_c.unsqueeze(-1) == doc_c.unsqueeze(-2))
        same_prev = (doc_c == doc_prev.unsqueeze(-1))
        same_end = (doc_c == doc_c[:, -1:].clone())
        prev_to_end = (doc_prev == doc_c[:, -1])
    else:
        same_doc = same_prev = same_end = prev_to_end = None

    tril_map, pref_map, suf_map, causal_ge, causal_gt, eye = _get_consts(C, device)

    sum_prev = torch.einsum("jt,bnjk->bntk", pref_map, gt_flat)
    d_prev = torch.exp(sum_prev)
    if same_prev is not None:
        d_prev = d_prev * same_prev.view(1, N_chunks, C, 1).to(d_prev.dtype)

    d_end = d_prev[:, :, -1, :]
    if prev_to_end is not None:
        d_end = d_end * prev_to_end.view(1, N_chunks, 1).to(d_end.dtype)

    sum_to_end = torch.einsum("sj,bnjk->bnsk", suf_map, gt_flat)
    d_to_end = torch.exp(sum_to_end)
    if same_end is not None:
        d_to_end = d_to_end * same_end.view(1, N_chunks, C, 1).to(d_to_end.dtype)

    bytes_per_chunk_slice = max(1, BH * C * C * K * 4)
    chunk_blk = max(1, min(N_chunks, (256 * 1024 * 1024) // bytes_per_chunk_slice))

    A_parts = []
    QK_parts = []
    for cs in range(0, N_chunks, chunk_blk):
        ce = min(cs + chunk_blk, N_chunks)
        nb = ce - cs
        g_sl = gt_flat[:, cs:ce]
        s_ts = (g_sl.reshape(BH * nb, C, K).transpose(1, 2) @ tril_map).view(BH, nb, K, C, C).permute(0, 1, 3, 4, 2)
        d_ts = torch.exp(s_ts)
        if same_doc is not None:
            m_ge = (same_doc[cs:ce] & causal_ge).view(1, nb, C, C, 1).to(d_ts.dtype)
        else:
            m_ge = causal_ge.view(1, 1, C, C, 1).to(d_ts.dtype)
        kd_ts = d_ts * kn_flat[:, cs:ce].unsqueeze(2) * m_ge
        A_b = torch.einsum("bntk,bntsk->bnts", kn_flat[:, cs:ce], kd_ts)
        QK_b = torch.einsum("bntk,bntsk->bnts", qn_flat[:, cs:ce], kd_ts)
        A_parts.append(A_b * causal_gt.view(1, 1, C, C).to(A_b.dtype))
        QK_parts.append(QK_b)

    A_mat = torch.cat(A_parts, dim=1)
    QK_mat = torch.cat(QK_parts, dim=1)

    A_scaled = bf_flat.unsqueeze(-1) * A_mat
    T_inv = _invert_unit_lower_tri(A_scaled, C, eye)

    rhs_v = bf_flat.unsqueeze(-1) * vf_flat
    W_v = torch.matmul(T_inv, rhs_v)
    k_prev_scaled = bf_flat.unsqueeze(-1) * kn_flat * d_prev
    K_prev_coeff = torch.matmul(T_inv, k_prev_scaled)
    Q_prev_coeff = qn_flat * d_prev
    k_to_end = kn_flat * d_to_end

    o_intra = torch.matmul(QK_mat, W_v)
    Q_state_coeff = Q_prev_coeff - torch.matmul(QK_mat, K_prev_coeff)

    if initial_state is None:
        S = torch.zeros((BH, K, V), dtype=torch.float32, device=device)
    else:
        S = initial_state.float().reshape(BH, K, V)

    o_chunks = []
    for c in range(N_chunks):
        if c == 0 and initial_state is None:
            u_c = W_v[:, 0]
            o_c = o_intra[:, 0]
        else:
            u_c = W_v[:, c] - torch.bmm(K_prev_coeff[:, c], S)
            o_c = o_intra[:, c] + torch.bmm(Q_state_coeff[:, c], S)
        o_chunks.append(o_c)
        S = d_end[:, c].unsqueeze(-1) * S + torch.bmm(k_to_end[:, c].transpose(1, 2), u_c)

    o = torch.stack(o_chunks, dim=1).reshape(B, H, T_pad, V)[:, :, :T, :].permute(0, 2, 1, 3).contiguous()
    final_state = S.reshape(B, H, K, V) if output_final_state else None
    return o.to(in_dtype), final_state


def chunk_kda(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    A_log: Tensor | None = None,
    dt_bias: Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = True,
    use_gate_in_kernel: bool = True,
    cu_seqlens: Tensor | None = None,
    scale: float | None = None,
    initial_state: Tensor | None = None,
    output_final_state: bool = False,
    chunk_size: int | None = None,
    **kwargs,
):
    """5D-free factorized chunked parallel + state-recurrent KDA matching fla.ops.kda.chunk_kda."""
    assert q.ndim == 4 and k.shape == q.shape and v.ndim == 4
    B, T, H, K = q.shape
    V = v.shape[-1]
    in_dtype = q.dtype
    device = q.device

    if chunk_size is None:
        # C=16 bounds exp(+-G_s) <= exp(75) for 99.88% of TF1 chunks -> ~0.1% fallback
        chunk_size = 16 if T >= 16 else max(1, T)

    if scale is None:
        scale = K ** -0.5

    qf = q.float()
    kf = k.float()
    vf = v.float()
    bf = beta.float()

    if use_qk_l2norm_in_kernel:
        qn = _l2norm(qf) * scale
        kn = _l2norm(kf)
    else:
        qn = qf * scale
        kn = kf

    if use_gate_in_kernel:
        assert A_log is not None and dt_bias is not None
        x_g = g.float() + dt_bias.float().view(1, 1, H, K)
        gate = -torch.exp(A_log.float()).view(1, 1, H, 1) * _kda_softplus(x_g)
    else:
        gate = g.float()

    C = chunk_size
    N_chunks = (T + C - 1) // C
    T_pad = N_chunks * C
    pad = T_pad - T

    if pad > 0:
        qn = torch.cat([qn, qn.new_zeros(B, pad, H, K)], dim=1)
        kn = torch.cat([kn, kn.new_zeros(B, pad, H, K)], dim=1)
        vf = torch.cat([vf, vf.new_zeros(B, pad, H, V)], dim=1)
        bf = torch.cat([bf, bf.new_zeros(B, pad, H)], dim=1)
        gate = torch.cat([gate, gate.new_zeros(B, pad, H, K)], dim=1)

    BH = B * H
    qn_flat = qn.permute(0, 2, 1, 3).reshape(BH, N_chunks, C, K)
    kn_flat = kn.permute(0, 2, 1, 3).reshape(BH, N_chunks, C, K)
    vf_flat = vf.permute(0, 2, 1, 3).reshape(BH, N_chunks, C, V)
    bf_flat = bf.permute(0, 2, 1).reshape(BH, N_chunks, C)
    gt_flat = gate.permute(0, 2, 1, 3).reshape(BH, N_chunks, C, K)

    if cu_seqlens is not None:
        return _chunk_kda_exact_5d(
            qn_flat, kn_flat, vf_flat, bf_flat, gt_flat, cu_seqlens,
            initial_state, output_final_state, B, T, H, K, V, C, N_chunks, T_pad, in_dtype
        )

    G = gt_flat.cumsum(dim=2)
    G_mid = G[:, :, C // 2 : C // 2 + 1, :].detach()
    G_s = G - G_mid
    # Since t < s computes exp(G_s[t] - G_s[s]) <= exp(2 * max|G_s|), keep max|G_s| <= 42.0 (2*42=84 < 88.7 fp32 exp limit)
    bad_mask = (G_s.abs().amax(dim=(-2, -1)) > 42.0)
    has_bad = bool(bad_mask.any().item())
    G_s_safe = torch.where(bad_mask.unsqueeze(-1).unsqueeze(-1), torch.zeros_like(G_s), G_s) if has_bad else G_s

    tril_map, _, _, causal_ge, causal_gt, eye = _get_consts(C, device)

    exp_p = torch.exp(G_s_safe)
    exp_m = torch.exp(-G_s_safe)
    qp = qn_flat * exp_p
    kp = kn_flat * exp_p
    km = kn_flat * exp_m
    QK_mat = torch.matmul(qp, km.transpose(-1, -2)) * causal_ge
    A_mat = torch.matmul(kp, km.transpose(-1, -2)) * causal_gt

    if has_bad:
        bad_idx = bad_mask.reshape(-1).nonzero(as_tuple=False).squeeze(-1)
        M_bad = int(bad_idx.numel())
        gn_b = gt_flat.reshape(BH * N_chunks, C, K)[bad_idx]
        kn_b = kn_flat.reshape(BH * N_chunks, C, K)[bad_idx]
        qn_b = qn_flat.reshape(BH * N_chunks, C, K)[bad_idx]
        mb_blk = max(1, min(M_bad, (32 * 1024 * 1024) // max(1, C * C * K * 4)))
        A_b_list = []
        QK_b_list = []
        c_ge_b = causal_ge.view(1, C, C, 1).float()
        c_gt_b = causal_gt.view(1, C, C).float()
        for bs in range(0, M_bad, mb_blk):
            be = min(bs + mb_blk, M_bad)
            g_sl = gn_b[bs:be]
            s_ts = (g_sl.transpose(1, 2) @ tril_map).view(be - bs, K, C, C).permute(0, 2, 3, 1)
            kd_ts = torch.exp(s_ts) * kn_b[bs:be].unsqueeze(1) * c_ge_b
            A_b_list.append(torch.einsum("mtk,mtsk->mts", kn_b[bs:be], kd_ts) * c_gt_b)
            QK_b_list.append(torch.einsum("mtk,mtsk->mts", qn_b[bs:be], kd_ts))
        A_bad = torch.cat(A_b_list, dim=0)
        QK_bad = torch.cat(QK_b_list, dim=0)
        QK_mat = QK_mat.reshape(BH * N_chunks, C, C).index_put((bad_idx,), QK_bad).reshape(BH, N_chunks, C, C)
        A_mat = A_mat.reshape(BH * N_chunks, C, C).index_put((bad_idx,), A_bad).reshape(BH, N_chunks, C, C)

    d_prev = torch.exp(G)
    d_end = d_prev[:, :, -1, :]
    d_to_end = torch.exp(G[:, :, -1:, :] - G)

    A_scaled = bf_flat.unsqueeze(-1) * A_mat
    T_inv = _invert_unit_lower_tri(A_scaled, C, eye)

    rhs_v = bf_flat.unsqueeze(-1) * vf_flat
    W_v = torch.matmul(T_inv, rhs_v)
    k_prev_scaled = bf_flat.unsqueeze(-1) * kn_flat * d_prev
    K_prev_coeff = torch.matmul(T_inv, k_prev_scaled)
    Q_prev_coeff = qn_flat * d_prev
    k_to_end = kn_flat * d_to_end

    o_intra = torch.matmul(QK_mat, W_v)
    Q_state_coeff = Q_prev_coeff - torch.matmul(QK_mat, K_prev_coeff)

    if initial_state is None:
        S = torch.zeros((BH, K, V), dtype=torch.float32, device=device)
    else:
        S = initial_state.float().reshape(BH, K, V)

    # Pre-split chunk tensors along N_chunks to cut Python indexing overhead in the recurrence loop
    Wv_l = W_v.unbind(1)
    oi_l = o_intra.unbind(1)
    Kp_l = K_prev_coeff.unbind(1)
    Qs_l = Q_state_coeff.unbind(1)
    de_l = d_end.unbind(1)
    kte_l = k_to_end.transpose(-1, -2).unbind(1)

    o_chunks = []
    for c in range(N_chunks):
        if c == 0 and initial_state is None:
            u_c = Wv_l[0]
            o_c = oi_l[0]
        else:
            u_c = Wv_l[c] - torch.bmm(Kp_l[c], S)
            o_c = oi_l[c] + torch.bmm(Qs_l[c], S)
        o_chunks.append(o_c)
        S = de_l[c].unsqueeze(-1) * S + torch.bmm(kte_l[c], u_c)

    o = torch.stack(o_chunks, dim=1).reshape(B, H, T_pad, V)[:, :, :T, :].permute(0, 2, 1, 3).contiguous()
    final_state = S.reshape(B, H, K, V) if output_final_state else None
    return o.to(in_dtype), final_state
