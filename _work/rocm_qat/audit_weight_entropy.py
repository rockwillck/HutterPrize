#!/usr/bin/env python3
"""Step 1: Audit zero-loss conditional entropy ceiling of strict_fp32.tch weights (CPU)."""
import json
import math
import os
import sys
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
):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ["TFT_TREE"] = os.path.join(TRAIN_TF, "tree_overlay")

import rx3a
from fisher_stepdown_qat import get_quantized_weight_modules


def entropy_bytes_from_counts(counts: torch.Tensor) -> float:
    tot = float(counts.sum().item())
    if tot <= 0:
        return 0.0
    p = counts.double() / tot
    nz = p > 0
    h = float((-(counts.double()[nz] * torch.log2(p[nz])).sum()).item())
    return h / 8.0


def cond_entropy_bytes(sym: torch.Tensor, ctx: torch.Tensor, k_ctx: int, n_sym: int = 15, offset: int = 7) -> tuple[float, float]:
    s = sym.reshape(-1).to(torch.int64) + offset
    c = ctx.reshape(-1).to(torch.int64)
    n = s.numel()
    joint = c * n_sym + s
    counts = torch.bincount(joint, minlength=k_ctx * n_sym).reshape(k_ctx, n_sym).double()
    tot_bits = 0.0
    used_ctx = 0
    for k in range(k_ctx):
        row = counts[k]
        rsum = float(row.sum().item())
        if rsum > 0:
            used_ctx += 1
            p = row / rsum
            nz = p > 0
            tot_bits += float((-(row[nz] * torch.log2(p[nz])).sum()).item())
    raw_B = tot_bits / 8.0
    # BIC / KT parameter overhead penalty: 0.5 * (used_ctx - 1) * (active_syms - 1) * log2(N) / 8
    active_syms = int((counts.sum(dim=0) > 0).sum().item())
    pen_B = 0.5 * max(used_ctx - 1, 0) * max(active_syms - 1, 0) * math.log2(max(n, 2)) / 8.0
    return raw_B, raw_B + pen_B


def mag_bin(t: torch.Tensor) -> torch.Tensor:
    a = t.abs()
    b = torch.zeros_like(a, dtype=torch.int64)
    b = torch.where((a >= 1) & (a <= 2), torch.ones_like(b), b)
    b = torch.where((a >= 3) & (a <= 4), torch.full_like(b, 2), b)
    b = torch.where(a >= 5, torch.full_like(b, 3), b)
    return b


def main():
    dev = torch.device("cpu")
    cfgj = json.load(open(os.path.join(HERE, "cfg_rocm_qat.json")))
    raw, _ = rx3a.build_model(cfgj, "qat", dev, main=False)
    rx3a.load_init(raw, os.path.join(HERE, "roundtrip_out", "strict_fp32.tch"), strict=False, device=dev, main=False)
    rx3a.install_mixed(raw, os.path.join(HERE, "roundtrip_out", "qrow.npz"), main=False)
    qmods = get_quantized_weight_modules(raw)

    tot_params = 0
    h0_tot = 0.0
    sc4_raw = sc4_adj = 0.0
    pr_raw = pr_adj = 0.0
    pc_raw = pc_adj = 0.0
    m2d_raw = m2d_adj = 0.0

    with torch.no_grad():
        for wname, _, w, qmod in qmods:
            q_int = qmod(w.detach(), initialize_scales_steps=None, return_ints=True).to(torch.int64)
            blocks = qmod.reshape_input(q_int.float()).to(torch.int64)
            bshape = blocks.shape
            q2d = blocks.permute(1, 0, 2).reshape(bshape[1], -1)  # [R, C]
            R, C = q2d.shape
            tot_params += q2d.numel()

            # Baseline H0
            h0_tot += entropy_bytes_from_counts(torch.bincount(q2d.reshape(-1) + 7, minlength=15))

            # Condition on 4 quartiles of |scale| per row
            abs_sc = qmod.scale.detach().to(torch.bfloat16).float().abs().reshape(-1)
            if R >= 4:
                qs = torch.quantile(abs_sc, torch.tensor([0.25, 0.50, 0.75]))
                sc_bin = torch.bucketize(abs_sc, qs).clamp(0, 3)
            else:
                sc_bin = torch.zeros(R, dtype=torch.int64)
            sc_ctx = sc_bin.view(R, 1).expand(R, C)
            r1, a1 = cond_entropy_bytes(q2d, sc_ctx, k_ctx=4)
            sc4_raw += r1
            sc4_adj += a1

            # Prev row (along columns within row: q[r, c-1])
            prev_c = torch.zeros_like(q2d)
            if C > 1:
                prev_c[:, 1:] = q2d[:, :-1]
            r2, a2 = cond_entropy_bytes(q2d, prev_c + 7, k_ctx=15)
            pr_raw += r2
            pr_adj += a2

            # Prev col (along rows within col: q[r-1, c])
            prev_r = torch.zeros_like(q2d)
            if R > 1:
                prev_r[1:, :] = q2d[:-1, :]
            r3, a3 = cond_entropy_bytes(q2d, prev_r + 7, k_ctx=15)
            pc_raw += r3
            pc_adj += a3

            # 2D mag bin (4x4 = 16 contexts)
            m_left = mag_bin(prev_c)
            m_up = mag_bin(prev_r)
            m2d_ctx = m_left * 4 + m_up
            r4, a4 = cond_entropy_bytes(q2d, m2d_ctx, k_ctx=16)
            m2d_raw += r4
            m2d_adj += a4

    # Audit ALL 315 scale tensors + remaining bf16/float tensors
    all_scales = []
    scale_count = 0
    for name, buf in list(raw.named_parameters()) + list(raw.named_buffers()):
        if name.endswith(".scale"):
            scale_count += 1
            all_scales.append(buf.detach().to(torch.bfloat16).view(torch.uint16).reshape(-1).to(torch.int64))
    sc_cat = torch.cat(all_scales)
    sc_raw_bytes = sc_cat.numel() * 2
    sc_exp = (sc_cat >> 7) & 0xFF
    sc_man = sc_cat & 0x7F
    sc_sgn = (sc_cat >> 15) & 1
    sc_h0_exp = entropy_bytes_from_counts(torch.bincount(sc_exp, minlength=256))
    sc_h0_man = entropy_bytes_from_counts(torch.bincount(sc_man, minlength=128))
    sc_h0_sgn = entropy_bytes_from_counts(torch.bincount(sc_sgn, minlength=2))
    # Delta along rows inside each scale array
    delta_exp_list, delta_man_list = [], []
    for t in all_scales:
        e = (t >> 7) & 0xFF
        m = t & 0x7F
        de = torch.empty_like(e)
        dm = torch.empty_like(m)
        de[0] = e[0]
        dm[0] = m[0]
        if t.numel() > 1:
            de[1:] = (e[1:] - e[:-1]) & 0xFF
            dm[1:] = (m[1:] - m[:-1]) & 0x7F
        delta_exp_list.append(de)
        delta_man_list.append(dm)
    de_cat = torch.cat(delta_exp_list)
    dm_cat = torch.cat(delta_man_list)
    sc_d_exp = entropy_bytes_from_counts(torch.bincount(de_cat, minlength=256))
    sc_d_man = entropy_bytes_from_counts(torch.bincount(dm_cat, minlength=128))

    print(f"=== STRICT_FP32 WEIGHT ENTROPY AUDIT (q_params={tot_params:,}, scale_arrays={scale_count}) ===")
    rows = [
        ("H0_per_tensor", h0_tot, h0_tot),
        ("H_cond_scale4", sc4_raw, sc4_adj),
        ("H_cond_prev_row", pr_raw, pr_adj),
        ("H_cond_prev_col", pc_raw, pc_adj),
        ("H_cond_abs_2d", m2d_raw, m2d_adj),
    ]
    for label, rb, ab in rows:
        dr = rb - h0_tot
        da = ab - h0_tot
        print(f"  {label:18s} | raw={rb:10,.0f} B ({dr:+8,.0f}, 2x={2*dr:+9,.0f}) | adj_KT={ab:10,.0f} B ({da:+8,.0f}, 2x={2*da:+9,.0f})")

    sc_h0_tot = sc_h0_sgn + sc_h0_exp + sc_h0_man
    sc_d_tot = sc_h0_sgn + sc_d_exp + sc_d_man
    print(f"\n=== BF16 SCALES ({sc_cat.numel():,} values = {sc_raw_bytes:,} raw B) ===")
    print(f"  raw_bf16       : {sc_raw_bytes:8,d} B")
    print(f"  H0(sgn+exp+man): {sc_h0_tot:8,.0f} B (sgn={sc_h0_sgn:,.0f}, exp={sc_h0_exp:,.0f}, man={sc_h0_man:,.0f}) | save={sc_h0_tot-sc_raw_bytes:+,.0f} (2x={2*(sc_h0_tot-sc_raw_bytes):+,.0f})")
    print(f"  Delta_H0       : {sc_d_tot:8,.0f} B (sgn={sc_h0_sgn:,.0f}, d_exp={sc_d_exp:,.0f}, d_man={sc_d_man:,.0f}) | save={sc_d_tot-sc_raw_bytes:+,.0f} (2x={2*(sc_d_tot-sc_raw_bytes):+,.0f})")


if __name__ == "__main__":
    main()
