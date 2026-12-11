#!/usr/bin/env python3
"""Step C: Zero-shot Non-Uniform Symmetric INT8 LUT & ECSQ Quantization Probe on Uncut 64-Strat."""
import os
os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
os.environ.setdefault("TFT_GEOMETRY", "poc8m_w2048")
os.environ.setdefault("ZCTX_ARM", "pkd")
os.environ.setdefault("ZCTX_SEED", "20260901")
os.environ.setdefault("PK_LAST_X0ROW", "1")
os.environ.setdefault("PK_REDIRMERGE", "1")
os.environ.setdefault("PK_SLOT_DIM", "16")

import argparse
import json
import math
import sys
import time
import types
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.dirname(HERE)
SRC_REPO = os.path.join(WORK, "cmix-neif-src")
TRAIN_TF = os.path.join(SRC_REPO, "training", "tf")
for p in (
    HERE,
    os.path.join(HERE, "fla_shim"),
    os.path.join(TRAIN_TF, "tree_upstream"),
    os.path.join(TRAIN_TF, "tree_overlay"),
    os.path.join(TRAIN_TF, "3_train"),
    os.path.join(TRAIN_TF, "3_train", "tree"),
    os.path.join(TRAIN_TF, "3_train", "export"),
    os.path.join(TRAIN_TF, "3_train", "export", "export4"),
    os.path.join(TRAIN_TF, "3_train", "export", "np2"),
):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ["TFT_TREE"] = os.path.join(TRAIN_TF, "tree_overlay")

import rx3a
import stateful_tf1 as stf
import full_enwik9_qat_v4 as v4
from fisher_stepdown_qat import get_quantized_weight_modules

NON_Q_OVERHEAD_B = 71300


def to_blocks_2d(qmod, tensor: torch.Tensor) -> tuple[torch.Tensor, tuple[int, ...]]:
    blocks = qmod.reshape_input(tensor.detach()).float()
    bshape = tuple(blocks.shape)
    return blocks.permute(1, 0, 2).reshape(bshape[1], -1), bshape


def from_blocks_2d(mat_2d: torch.Tensor, bshape: tuple[int, ...], orig_shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    return mat_2d.reshape(bshape[1], bshape[0], bshape[2]).permute(1, 0, 2).reshape(orig_shape).to(dtype)


def per_tensor_h0_bytes(q_ints: torch.Tensor, qmax: int = 7) -> float:
    q = q_ints.reshape(-1).to(torch.int64) + qmax
    counts = torch.bincount(q, minlength=2 * qmax + 1).double()
    tot = float(counts.sum().item())
    if tot <= 0:
        return 0.0
    p = counts / tot
    nz = p > 0
    h_bits = float((-(counts[nz] * torch.log2(p[nz])).sum()).item())
    return h_bits / 8.0


def fit_uniform_rows(w2d: torch.Tensor, qrow: torch.Tensor, eps: float = 1e-5) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Find best BF16 per-row scale & quantized integers in [-qmax_r, qmax_r] minimizing L2 MSE."""
    R, C = w2d.shape
    qmax = qrow.view(R, 1).float().clamp_min(1.0)
    amax = w2d.abs().amax(dim=1, keepdim=True)
    s0 = (amax / qmax).clamp_min(eps)
    alphas = torch.linspace(0.65, 1.05, 41, device=w2d.device, dtype=torch.float32)

    s_best = torch.empty((R,), device=w2d.device, dtype=torch.float32)
    q_best = torch.empty((R, C), device=w2d.device, dtype=torch.int32)
    for r0 in range(0, R, 512):
        r1 = min(R, r0 + 512)
        wc = w2d[r0:r1]  # [r, C]
        qc = qmax[r0:r1]  # [r, 1]
        sc = (s0[r0:r1] * alphas.view(1, -1)).to(torch.bfloat16).float().clamp_min(eps)  # [r, A]
        q_cand = (wc[:, None, :] / sc[:, :, None]).round().clamp(-qc[:, None, :], qc[:, None, :])
        err = (q_cand * sc[:, :, None] - wc[:, None, :]).square().sum(dim=-1)  # [r, A]
        idx = err.argmin(dim=1)
        ar = torch.arange(r1 - r0, device=w2d.device)
        s_best[r0:r1] = sc[ar, idx]
        q_best[r0:r1] = q_cand[ar, idx].to(torch.int32)
    w_rec = q_best.float() * s_best.view(-1, 1)
    return w_rec, s_best, q_best


def fit_sym_int8_lut_tier(
    w_sub: torch.Tensor,
    f_sub: torch.Tensor | None,
    m: int,
    n_iters: int = 8,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
    """
    Symmetric 1D (Fisher-weighted) Lloyd-Max LUT with M = 2*m + 1 levels centered at 0,
    snapped to positive int8 centroids L[0..m] with L[0]=0, 1 <= L[1] < ... < L[m] = 127,
    and per-row BF16 scales s_eff_r such that w_rec = s_eff_r * sign * L[k].
    Returns (w_rec, s_eff_bf16_float, q_signed [-m..m], L_pos[0..m]).
    """
    R, C = w_sub.shape
    if R == 0:
        return w_sub, torch.empty(0, device=w_sub.device), torch.empty((0, C), dtype=torch.int32, device=w_sub.device), [0]

    fw = f_sub if f_sub is not None else torch.ones_like(w_sub)
    fw = fw.clamp_min(1e-12)

    # Start with best uniform scale
    qrow_u = torch.full((R,), float(m), device=w_sub.device)
    _, s_unif, _ = fit_uniform_rows(w_sub, qrow_u, eps=eps)
    s_row = (s_unif * float(m)).clamp_min(eps)  # [R], peak magnitude level (corresponds to c[m] = 1.0)
    c = torch.linspace(0.0, 1.0, m + 1, device=w_sub.device, dtype=torch.float32)

    abs_w = w_sub.abs()
    sgn_w = torch.where(w_sub >= 0, 1.0, -1.0)

    for _ in range(n_iters):
        # Assign magnitudes to nearest c[0..m] per weight
        u = abs_w / s_row.view(-1, 1)  # [R, C]
        # Midpoints between c[0..m]
        mids = 0.5 * (c[:-1] + c[1:])  # [m]
        k = torch.bucketize(u.contiguous(), mids)  # [R, C] in 0..m
        # Update positive centroids c[1..m] weighted by fw * s_row^2
        sr2 = (s_row * s_row).view(-1, 1)
        w_num = fw * s_row.view(-1, 1) * abs_w
        w_den = fw * sr2
        c_new = torch.zeros_like(c)
        for j in range(1, m + 1):
            mask = (k == j)
            den = w_den[mask].sum()
            if den > 0:
                c_new[j] = w_num[mask].sum() / den
            else:
                c_new[j] = c[j]
        c_new[0] = 0.0
        # Sort and normalize so c[m] = 1.0
        c_new[1:], _ = torch.sort(c_new[1:])
        cmax = c_new[m].clamp_min(1e-6)
        c = c_new / cmax

        # Closed-form optimal per-row scale s_row
        ck = c[k]
        num_r = (fw * abs_w * ck).sum(dim=1)
        den_r = (fw * ck * ck).sum(dim=1).clamp_min(1e-12)
        s_row = (num_r / den_r).clamp_min(eps)

    # Snap positive centroids to strictly increasing int8 in [0..127] with L[m] = 127
    L = [0] * (m + 1)
    for j in range(1, m + 1):
        val = int(round(127.0 * float(c[j].item())))
        val = max(val, L[j - 1] + 1)
        val = min(val, 127 - (m - j))
        L[j] = val
    L[m] = 127

    L_t = torch.tensor(L, device=w_sub.device, dtype=torch.float32)
    s_eff = (s_row / 127.0).to(torch.bfloat16).float().clamp_min(eps)
    # Final exact reassignment with int8 LUT and BF16 scale
    u_fin = abs_w / s_eff.view(-1, 1)
    mids_fin = 0.5 * (L_t[:-1] + L_t[1:])
    k_fin = torch.bucketize(u_fin.contiguous(), mids_fin)
    q_signed = torch.where(k_fin == 0, torch.zeros_like(k_fin), torch.where(w_sub >= 0, k_fin, -k_fin)).to(torch.int32)
    w_rec = s_eff.view(-1, 1) * (sgn_w * L_t[k_fin])
    return w_rec, s_eff, q_signed, L


def fit_ecsq_int8_lut(
    w_sub: torch.Tensor,
    f_sub: torch.Tensor,
    m: int,
    lam_ent: float,
    n_iters: int = 8,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
    """
    Entropy-Constrained Scalar Quantization with symmetric int8 LUT + diagonal Fisher:
      arg min_{k in [-m..m]} 0.5 * F_norm * (w - s_eff * L_full[k])^2 + lam_ent * (-log2 P(k))
    Note: normalize F_sub by its global median/mean so lam_ent is scale-invariant across weights?
    Better: use raw Fisher F_sub (mean (d NLL/dw)^2) directly!
    """
    R, C = w_sub.shape
    w_rec, s_eff, q_signed, L = fit_sym_int8_lut_tier(w_sub, f_sub, m=m, n_iters=6, eps=eps)
    L_full = torch.tensor([-L[j] for j in range(m, 0, -1)] + L, device=w_sub.device, dtype=torch.float32)  # [2m+1]

    counts = torch.bincount(q_signed.reshape(-1) + m, minlength=2 * m + 1).double() + 1.0
    p = (counts / counts.sum()).to(w_sub.device, dtype=torch.float32)
    bits_vec = (-torch.log2(p)).to(torch.float32)  # [2m+1]

    f_use = f_sub.clamp_min(1e-12)
    # Chunk rows to avoid OOM on large vocab/MLP tensors
    for _ in range(n_iters):
        q_new = torch.empty_like(q_signed)
        for r0 in range(0, R, 512):
            r1 = min(R, r0 + 512)
            wc = w_sub[r0:r1]  # [r, C]
            fc = f_use[r0:r1]  # [r, C]
            sc = s_eff[r0:r1].view(-1, 1, 1)  # [r, 1, 1]
            recon = sc * L_full.view(1, 1, -1)  # [r, 1, 2m+1]
            dist = 0.5 * fc[:, :, None] * (wc[:, :, None] - recon).square()
            cost = dist + lam_ent * bits_vec.view(1, 1, -1)
            idx = cost.argmin(dim=-1)  # [r, C] in 0..2m
            q_new[r0:r1] = (idx - m).to(torch.int32)

        q_signed = q_new
        # Update P(k)
        counts = torch.bincount(q_signed.reshape(-1) + m, minlength=2 * m + 1).double() + 1.0
        p = (counts / counts.sum()).to(w_sub.device, dtype=torch.float32)
        bits_vec = (-torch.log2(p)).to(torch.float32)

        # Update positive centroids L and per-row s_eff
        lk = L_full[q_signed + m]  # [R, C]
        num_r = (f_use * w_sub * lk).sum(dim=1)
        den_r = (f_use * lk * lk).sum(dim=1)
        nz_r = den_r > 1e-12
        s_new = torch.where(nz_r, num_r / den_r.clamp_min(1e-12), s_eff).abs().to(torch.bfloat16).float().clamp_min(eps)
        s_eff = s_new

    w_rec = s_eff.view(-1, 1) * L_full[q_signed + m]
    return w_rec, s_eff, q_signed, L


def fit_ecsq_uniform(
    w_sub: torch.Tensor,
    f_sub: torch.Tensor,
    m: int,
    lam_ent: float,
    n_iters: int = 8,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Drop-in Fisher-weighted ECSQ on uniform integer grid [-m..m] (exports directly to .c6 with 0 C++ changes).
    """
    R, C = w_sub.shape
    qrow_u = torch.full((R,), float(m), device=w_sub.device)
    w_rec, s_eff, q_signed = fit_uniform_rows(w_sub, qrow_u, eps=eps)
    L_full = torch.arange(-m, m + 1, device=w_sub.device, dtype=torch.float32)

    counts = torch.bincount(q_signed.reshape(-1) + m, minlength=2 * m + 1).double() + 1.0
    p = (counts / counts.sum()).to(w_sub.device, dtype=torch.float32)
    bits_vec = (-torch.log2(p)).to(torch.float32)

    f_use = f_sub.clamp_min(1e-12)
    for _ in range(n_iters):
        q_new = torch.empty_like(q_signed)
        for r0 in range(0, R, 512):
            r1 = min(R, r0 + 512)
            wc = w_sub[r0:r1]
            fc = f_use[r0:r1]
            sc = s_eff[r0:r1].view(-1, 1, 1)
            recon = sc * L_full.view(1, 1, -1)
            dist = 0.5 * fc[:, :, None] * (wc[:, :, None] - recon).square()
            cost = dist + lam_ent * bits_vec.view(1, 1, -1)
            idx = cost.argmin(dim=-1)
            q_new[r0:r1] = (idx - m).to(torch.int32)

        q_signed = q_new
        counts = torch.bincount(q_signed.reshape(-1) + m, minlength=2 * m + 1).double() + 1.0
        p = (counts / counts.sum()).to(w_sub.device, dtype=torch.float32)
        bits_vec = (-torch.log2(p)).to(torch.float32)

        lk = L_full[q_signed + m]
        num_r = (f_use * w_sub * lk).sum(dim=1)
        den_r = (f_use * lk * lk).sum(dim=1)
        nz_r = den_r > 1e-12
        s_new = torch.where(nz_r, num_r / den_r.clamp_min(1e-12), s_eff).abs().to(torch.bfloat16).float().clamp_min(eps)
        s_eff = s_new

    w_rec = s_eff.view(-1, 1) * L_full[q_signed + m]
    return w_rec, s_eff, q_signed


def compute_fisher_row_selections(qmods, fisher, q2_frac: float = 0.0, q3_frac: float = 0.0, q2_qmax: int = 1):
    """Select Fisher-lowest rows from eligible qrow==7 rows to demote to q3 (m=3) and optional q2 (m=q2_qmax)."""
    # Reuse logic from qrow_fisher_qat: search scale multipliers on CPU/GPU cleanly
    row_scores_q3 = {}
    row_scores_q2 = {}
    elig_map = {}
    all_q3 = []
    all_q2 = []

    mult_q3 = torch.linspace(1.5, 2.8, 15, dtype=torch.float32)
    mult_q2 = torch.linspace(2.0, 6.0, 21, dtype=torch.float32)

    for wname, _, w, qmod in qmods:
        w2d, _ = to_blocks_2d(qmod, w)
        w2d_cpu = w2d.cpu()
        f2d_cpu, _ = to_blocks_2d(qmod, fisher[wname])
        f2d_cpu = f2d_cpu.cpu()
        qrow_cpu = qmod.qrow.detach().cpu()
        R, C = w2d_cpu.shape

        s7 = (w2d_cpu.abs().amax(dim=1) / 7.0).clamp_min(1e-5)
        elig3 = (qrow_cpu == 7.0) & (s7 >= 1e-5)
        if "unembedding" in wname:
            elig3.zero_()
        elig2 = elig3.clone()
        if any(s in wname for s in ("unembedding", "embedding", "forget_gate", "output_gate")):
            elig2.zero_()
        elig_map[wname] = (qrow_cpu.clone(), elig3, elig2)

        def score_for(qmax_val: int, mults: torch.Tensor, elig_mask: torch.Tensor):
            sc_out = torch.full((R,), float("inf"), dtype=torch.float32)
            if not elig_mask.any():
                return sc_out
            for r0 in range(0, R, 256):
                r1 = min(R, r0 + 256)
                wc = w2d_cpu[r0:r1]
                fc = f2d_cpu[r0:r1]
                sc_c = (s7[r0:r1, None] * mults[None, :]).to(torch.bfloat16).float().clamp_min(1e-5)
                qc = (wc[:, None, :] / sc_c[:, :, None]).round().clamp(-float(qmax_val), float(qmax_val))
                err = 0.5 * (fc[:, None, :] * (qc * sc_c[:, :, None] - wc[:, None, :]).square()).sum(dim=-1)
                sc_out[r0:r1] = err.min(dim=1).values / float(C)
            return sc_out

        s3 = score_for(3, mult_q3, elig3)
        row_scores_q3[wname] = s3
        if elig3.any():
            all_q3.append(s3[elig3])
        if q2_frac > 0.0:
            s2 = score_for(q2_qmax, mult_q2, elig2)
            row_scores_q2[wname] = s2
            if elig2.any():
                all_q2.append(s2[elig2])

    flat3 = torch.cat(all_q3)
    n_elig = int(flat3.numel())
    qrow_out = {}

    if q2_frac > 0.0:
        flat2 = torch.cat(all_q2)
        th2 = float(torch.quantile(flat2, min(q2_frac, 0.9999)).item())
        sel2_map = {}
        rem3 = []
        for wname, _, _, _ in qmods:
            qorig, elig3, elig2 = elig_map[wname]
            sel2 = elig2 & (row_scores_q2[wname] <= th2)
            sel2_map[wname] = sel2
            rem = elig3 & (~sel2)
            if rem.any():
                rem3.append(row_scores_q3[wname][rem])
        rem3_t = torch.cat(rem3)
        target_q3 = min(int(round(q3_frac * n_elig)), int(rem3_t.numel())) if q3_frac > 0 else 0
        th3 = -1.0 if target_q3 <= 0 else (float("inf") if target_q3 >= int(rem3_t.numel()) else float(torch.quantile(rem3_t, min(float(target_q3) / float(rem3_t.numel()), 0.999999)).item()))
        for wname, _, _, _ in qmods:
            qorig, elig3, _ = elig_map[wname]
            nq = qorig.clone()
            sel2 = sel2_map[wname]
            sel3 = elig3 & (~sel2) & (row_scores_q3[wname] <= th3)
            nq[sel2] = float(q2_qmax)
            nq[sel3] = 3.0
            qrow_out[wname] = nq
    else:
        th3 = float(torch.quantile(flat3, min(q3_frac, 0.9999)).item()) if q3_frac > 0 else -1.0
        for wname, _, _, _ in qmods:
            qorig, elig3, _ = elig_map[wname]
            nq = qorig.clone()
            if q3_frac > 0:
                nq[elig3 & (row_scores_q3[wname] <= th3)] = 3.0
            qrow_out[wname] = nq
    return qrow_out


def patch_weight_quant_identity_(qmods, enabled: bool, orig_forwards: dict):
    for wname, _, _, qmod in qmods:
        if enabled:
            def id_fwd(self, input, initialize_scales_steps, return_ints):
                return input
            qmod.forward = types.MethodType(id_fwd, qmod)
        else:
            qmod.forward = orig_forwards[wname]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bf16-ckpt", default=os.path.join(HERE, "runs", "v15_bf16_uncut_probe", "best.tch"))
    ap.add_argument("--teacher-ckpt", default=os.path.join(HERE, "roundtrip_out", "strict_fp32.tch"))
    ap.add_argument("--qrow-npz", default=os.path.join(HERE, "roundtrip_out", "qrow.npz"))
    ap.add_argument("--fisher-cache", default=os.path.join(HERE, "fisher_full64.pt"))
    ap.add_argument("--out-json", default=os.path.join(HERE, "probe_lut_quant_results.json"))
    args = ap.parse_args()

    dev = torch.device("cuda")
    t0 = time.perf_counter()
    ds = v4.BedFullDataset(bed_dir=v4.BED_FULL_WSL)
    val_docs_strat = list(dict.fromkeys(np.linspace(5, ds.n_docs - 1, 64, dtype=int).tolist()))
    val_cache = stf.build_doc_cache(ds, val_docs_strat)
    tbase = json.load(open(os.path.join(HERE, "teacher_uncut_baseline_v4.json")))
    bpb_t = float(tbase["bpb_teacher_strat"])
    cfgj = json.load(open(os.path.join(HERE, "cfg_rocm_qat.json")))

    # Load Fisher
    fisher_path = args.fisher_cache if os.path.exists(args.fisher_cache) else os.path.join(HERE, "fisher_shuf48.pt")
    fisher = torch.load(fisher_path, map_location="cpu", weights_only=True)
    print(f"[probe_lut] Loaded Fisher from {os.path.basename(fisher_path)} in {time.perf_counter()-t0:.1f}s | teacher_strat={bpb_t:.5f}", flush=True)

    results = []

    # 1. BF16 Raw eval (phase=bf16)
    raw_bf16, _ = rx3a.build_model(cfgj, "bf16", dev, main=False)
    rx3a.load_init(raw_bf16, args.bf16_ckpt, strict=False, device=dev, main=False)
    _, bpb_bf16, _ = stf.evaluate_uncut_stateful(raw_bf16, ds, val_docs_strat, dev, chunk_len=2048, batch_size=8, doc_cache=val_cache)
    dbpb_bf16 = bpb_bf16 - bpb_t
    stream_bf16 = dbpb_bf16 * v4.CMIX_BYTES_PER_BPB
    results.append({"name": "bf16_raw", "bpb": bpb_bf16, "dbpb": dbpb_bf16, "c6_B": None, "dc6_B": None, "stream_B": stream_bf16, "est_s_B": None})
    print(f"  [bf16_raw] strat={bpb_bf16:.5f} ({dbpb_bf16:+.5f}, stream={stream_bf16:+,.0f} B)", flush=True)
    del raw_bf16
    torch.cuda.empty_cache()

    # 2. Build QAT model (load shipped scales first for activation quantizers)
    raw, _ = rx3a.build_model(cfgj, "qat", dev, main=False)
    rx3a.load_init(raw, args.teacher_ckpt, strict=False, device=dev, main=False)
    rx3a.install_mixed(raw, args.qrow_npz, main=False)
    qmods = get_quantized_weight_modules(raw)
    orig_forwards = {wname: qmod.forward for wname, _, _, qmod in qmods}

    # 2a. Sanity check shipped teacher_ckpt H0 + bpb
    h0_shipped = 0.0
    total_params = 0
    with torch.no_grad():
        for wname, _, w, qmod in qmods:
            q_int = qmod(w.detach(), initialize_scales_steps=None, return_ints=True)
            h0_shipped += per_tensor_h0_bytes(q_int, qmax=7)
            total_params += w.numel()
    c6_shipped = int(round(h0_shipped + NON_Q_OVERHEAD_B))
    _, bpb_ref, _ = stf.evaluate_uncut_stateful(raw, ds, val_docs_strat, dev, chunk_len=2048, batch_size=8, doc_cache=val_cache)
    print(f"  [shipped_ref] params={total_params:,} | H0={h0_shipped:,.0f} B | c6_est={c6_shipped:,} B (true=3,744,629) | strat={bpb_ref:.5f}", flush=True)

    # Load bf16_ckpt weights over shipped_ref (keeps activation quantizer scales from teacher_ckpt)
    rx3a.load_init(raw, args.bf16_ckpt, strict=False, device=dev, main=False)
    base_weights = {wname: w.detach().clone() for wname, _, w, _ in qmods}
    shipped_qrow = {wname: qmod.qrow.detach().clone() for wname, _, _, qmod in qmods}

    def run_variant(name: str, qrow_map: dict, mode: str, lut_overhead_B: int = 0, lam_ent: float = 0.0):
        patch_weight_quant_identity_(qmods, enabled=(mode != "unif"), orig_forwards=orig_forwards)
        total_h0 = 0.0
        with torch.no_grad():
            for wname, _, w, qmod in qmods:
                w_orig = base_weights[wname]
                qr_dev = qrow_map[wname].to(dev)
                qmod.qrow.data.copy_(qr_dev)
                w2d, bshape = to_blocks_2d(qmod, w_orig)
                R, C = w2d.shape
                f2d, _ = to_blocks_2d(qmod, fisher[wname].to(dev))

                if mode == "unif":
                    w.data.copy_(w_orig)
                    _, s_best, q_best = fit_uniform_rows(w2d, qr_dev)
                    qmod.scale.data.copy_(s_best.to(qmod.scale.dtype))
                    q_chk = qmod(w.detach(), initialize_scales_steps=None, return_ints=True)
                    total_h0 += per_tensor_h0_bytes(q_chk, qmax=7)
                elif mode in ("lut", "ecsq", "ecsq_unif"):
                    w_rec_2d = torch.empty_like(w2d)
                    q_all = torch.zeros((R, C), device=dev, dtype=torch.int32)
                    # Fit per distinct qmax tier present in qr_dev
                    unique_qm = sorted(set(int(x) for x in qr_dev.cpu().tolist()))
                    for qm in unique_qm:
                        rm = (qr_dev == float(qm))
                        if not rm.any():
                            continue
                        if mode == "lut":
                            wr, _, qs, _ = fit_sym_int8_lut_tier(w2d[rm], f2d[rm], m=qm)
                        elif mode == "ecsq":
                            wr, _, qs, _ = fit_ecsq_int8_lut(w2d[rm], f2d[rm], m=qm, lam_ent=lam_ent)
                        else:
                            wr, _, qs = fit_ecsq_uniform(w2d[rm], f2d[rm], m=qm, lam_ent=lam_ent)
                        w_rec_2d[rm] = wr
                        q_all[rm] = qs
                    w.data.copy_(from_blocks_2d(w_rec_2d, bshape, w.shape, w.dtype))
                    total_h0 += per_tensor_h0_bytes(q_all, qmax=7)

        c6_est = int(round(total_h0 + NON_Q_OVERHEAD_B + lut_overhead_B))
        dc6 = c6_est - v4.SHIPPED_C5_BYTES
        _, bpb_v, _ = stf.evaluate_uncut_stateful(raw, ds, val_docs_strat, dev, chunk_len=2048, batch_size=8, doc_cache=val_cache)
        dbpb = bpb_v - bpb_t
        stream_b = dbpb * v4.CMIX_BYTES_PER_BPB
        est_s = 2 * dc6 + stream_b
        row = {"name": name, "bpb": bpb_v, "dbpb": dbpb, "c6_B": c6_est, "dc6_B": dc6, "stream_B": stream_b, "est_s_B": est_s}
        results.append(row)
        print(
            f"  [{name:24s}] strat={bpb_v:.5f} ({dbpb:+.5f}) | c6={c6_est:,} ({dc6:+,} B, 2x={2*dc6:+,}) | stream={stream_b:+,.0f} | EST_S={est_s:+,.0f} B",
            flush=True,
        )

    # Run variants matching Step C
    run_variant("unif_q4_shipped_qrow", shipped_qrow, mode="unif", lut_overhead_B=0)
    run_variant("lut_i8_q4_shipped_qrow", shipped_qrow, mode="lut", lut_overhead_B=155 * 7)

    # Precompute Fisher row splits on base bf16 weights
    qrow_q3_55 = compute_fisher_row_selections(qmods, fisher, q2_frac=0.0, q3_frac=0.55)
    run_variant("unif_q3_55", qrow_q3_55, mode="unif", lut_overhead_B=0)
    run_variant("lut_i8_q3_55", qrow_q3_55, mode="lut", lut_overhead_B=155 * 10)

    qrow_q3_70_q5_15 = compute_fisher_row_selections(qmods, fisher, q2_frac=0.15, q3_frac=0.70, q2_qmax=2)
    run_variant("lut_i8_q3_70_q5_15", qrow_q3_70_q5_15, mode="lut", lut_overhead_B=155 * 12)

    qrow_q3_70_q2_15 = compute_fisher_row_selections(qmods, fisher, q2_frac=0.15, q3_frac=0.70, q2_qmax=1)
    run_variant("lut_i8_q3_70_q2_15", qrow_q3_70_q2_15, mode="lut", lut_overhead_B=155 * 11)

    for lam in (3e-12, 1e-11, 3e-11, 1e-10, 3e-10):
        run_variant(f"ecsq_unif_q4_{lam:.0e}", shipped_qrow, mode="ecsq_unif", lut_overhead_B=0, lam_ent=lam)
        run_variant(f"ecsq_lut_q4_{lam:.0e}", shipped_qrow, mode="ecsq", lut_overhead_B=155 * 7, lam_ent=lam)

    with open(args.out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[probe_lut] Saved {len(results)} results to {args.out_json} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
