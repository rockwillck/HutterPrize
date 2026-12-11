#!/usr/bin/env python3
"""Lossless weight-container v7 headroom audit on an exported .c6 container.

Decodes the .c6 container using np2_v6.py, replays encoding to attribute exact
coded bytes per encoding type and canonical tensor family (cn), and computes
empirical Shannon entropies (+ adaptive KT model-cost estimates) for:
  - Pooled H(v | alpha, width_bucket)
  - Per-canonical-family H(v | alpha, cn, width_bucket)
  - Per-tensor H(v | alpha, tensor, width_bucket)
  - Order-1 row context H(v | alpha, width_bucket, prev_abs_bin)
  - 2D context H(v | alpha, width_bucket, prev_abs_bin, above_abs_bin)
  - Magnitude/sign split H(|v| | alpha, width_bucket) + P(v != 0) bits
  - Non-int4 tensors (F32HC, F32HI, BF16C, PLANE4, RAW): exact bytes, delta & mantissa headroom.
"""
import argparse
import glob
import math
import os
import struct
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import np2_v6 as v6  # noqa: E402
import np2_container as np2c  # noqa: E402
import weights_compress_v3 as wc  # noqa: E402


ENC_NAMES = {
    wc.ENC_RAW: "ENC_RAW",
    wc.ENC_INT4: "ENC_INT4",
    wc.ENC_BF16: "ENC_BF16",
    wc.ENC_PLANE4: "ENC_PLANE4",
    wc.ENC_ROPE_SIN: "ENC_ROPE_SIN",
    wc.ENC_ROPE_COS: "ENC_ROPE_COS",
    wc.ENC_INT4W: "ENC_INT4W",
    wc.ENC_F32HI: "ENC_F32HI",
    wc.ENC_BF16C: "ENC_BF16C",
    wc.ENC_F32HC: "ENC_F32HC",
    v6.ENC_INT4Q: "ENC_INT4Q",
}


def enc_bits_now(enc: wc.BinEncoder) -> float:
    return (len(enc.out) + enc.cache_size - 1) * 8.0 + (32.0 - math.log2(max(enc.range, 1)))


def entropy_from_hist(hist: np.ndarray) -> tuple[float, int, int]:
    """Compute (total_bits, n_symbols, nonzero_ctx_bins) from count array whose last axis is alphabet."""
    flat = hist.reshape(-1, hist.shape[-1])
    row_sums = flat.sum(axis=1)
    active = row_sums > 0
    if not np.any(active):
        return 0.0, 0, 0
    sub = flat[active].astype(np.float64)
    rs = row_sums[active].astype(np.float64)[:, None]
    nz = sub > 0
    bits = float(-np.sum(sub[nz] * np.log2(sub[nz] / rs.repeat(sub.shape[1], axis=1)[nz])))
    n_sym = int(row_sums.sum())
    n_ctx = int(active.sum())
    return bits, n_sym, n_ctx


def kt_overhead_bits(hist: np.ndarray) -> float:
    """Approximate adaptive coding redundancy: ~0.5 * (|support| - 1) * log2(N_ctx) bits per active context."""
    flat = hist.reshape(-1, hist.shape[-1])
    rs = flat.sum(axis=1)
    active = rs > 1
    if not np.any(active):
        return 0.0
    sub = flat[active]
    k_eff = (sub > 0).sum(axis=1)
    # 0.5 bits per active transition/leaf * log2(N)
    oh = 0.5 * np.maximum(k_eff - 1, 0) * np.log2(rs[active])
    return float(oh.sum())


def abs_bin(av: int) -> int:
    # 0 -> 0, 1 -> 1, 2 -> 2, 3..4 -> 3, 5..7 -> 4
    if av <= 2:
        return av
    if av <= 4:
        return 3
    return 4


def bf16_deltas_and_trunc(u16: np.ndarray) -> dict:
    """Check lossless delta & lossy mantissa truncation bit-savings on uint16 BF16 array."""
    flat = u16.ravel().astype(np.int32)
    h0 = np.bincount(flat, minlength=65536)
    bits_0, _, _ = entropy_from_hist(h0[None, :])
    # Signed modular uint16 difference along rows/elements
    diffs = (flat[1:] - flat[:-1]) & 0xFFFF
    hd = np.bincount(diffs, minlength=65536)
    bits_d, _, _ = entropy_from_hist(hd[None, :])
    # Keep top (16-k) bits (drop k mantissa LSBs)
    trunc = {}
    for k in (1, 2, 3):
        shifted = flat >> k
        ht = np.bincount(shifted, minlength=1 << (16 - k))
        bt, _, _ = entropy_from_hist(ht[None, :])
        trunc[k] = bt / 8.0
    return {
        "n": int(flat.size),
        "raw_B": int(flat.size * 2),
        "h0_B": bits_0 / 8.0,
        "h_delta_B": bits_d / 8.0,
        "trunc_B": trunc,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("c6_path", nargs="?", default=None)
    args = ap.parse_args()

    if args.c6_path is None:
        cand = sorted(glob.glob(os.path.join(HERE, "runs", "full_e5_safe_q3_55_hid25_600", "step_600", "*.c6")))
        if not cand:
            raise FileNotFoundError("Could not find FULL_E5_SAFE step_600 .c6 file")
        c6_path = cand[0]
    else:
        c6_path = args.c6_path

    c6_bytes = os.path.getsize(c6_path)
    print(f"Auditing: {c6_path} ({c6_bytes:,} B)")

    es_orig = v6.read_container_v6(c6_path)
    gs = np2c.np_groups(es_orig, True, True)

    # Re-run the exact np_groups permutation & instrumented v6 encode to measure exact bytes
    es = [np2c.Ent(e.name, e.code, e.a.copy()) for e in es_orig]
    inA = [False] * len(es)
    keyflag = [0] * len(es)
    for g in gs:
        for v in (g.rows_at, g.elem_at, g.cols_at):
            for t, _ in v:
                inA[t] = True
        inA[g.key] = True
        keyflag[g.key] = g.flag

    encs = v6.encodings_v6(es, True)
    last = max(i for i in range(len(es)) if inA[i])
    ia = list(range(last + 1))
    ib = list(range(last + 1, len(es)))

    # Get permuted `es` cleanly using encode_np_v6 (or reuse exact bit-for-bit order if already canonical)
    blob_check, K, es_perm = v6.encode_np_v6(es, True, gs, True)
    assert len(blob_check) == c6_bytes, f"Size mismatch on re-encode: {len(blob_check)} vs {c6_bytes}"

    # Now do an instrumented single pass over `es_perm` for Stream A and Stream B
    enc_bytes_by_type = defaultdict(float)
    head_bytes_by_type = defaultdict(float)
    val_bytes_by_cn = defaultdict(float)
    cnt_by_type = defaultdict(int)
    elems_by_type = defaultdict(int)
    per_tensor_rows = []

    ea, models, tmpl = v6.new_state_v6()
    b0 = enc_bits_now(ea)
    for idx_in_stream, indices in enumerate((ia, ib)):
        if idx_in_stream == 0:
            encoder = ea
        else:
            a_end_bits = enc_bits_now(ea)
            v6.reset_for_b_v6(models, True)
            encoder = wc.BinEncoder()
            b0 = enc_bits_now(encoder)

        for i in indices:
            flag = keyflag[i] if idx_in_stream == 0 else 0
            b_start = enc_bits_now(encoder)
            cn = np2c.code_head(encoder, models, tmpl, es_perm[i], encs[i] | flag)
            b_head = enc_bits_now(encoder)
            v6.code_values_v6(encoder, models, es_perm[i], encs[i], cn)
            b_end = enc_bits_now(encoder)

            hb = (b_head - b_start) / 8.0
            vb = (b_end - b_head) / 8.0
            ename = ENC_NAMES.get(encs[i], str(encs[i]))
            head_bytes_by_type[ename] += hb
            enc_bytes_by_type[ename] += vb
            val_bytes_by_cn[cn] += vb
            cnt_by_type[ename] += 1
            elems_by_type[ename] += int(es_perm[i].a.size)
            per_tensor_rows.append((es_perm[i].name, cn, ename, tuple(es_perm[i].a.shape), hb, vb))

    a_finished = ea.finish()
    # Histograms for quantized int4 tensors (ENC_INT4W and ENC_INT4Q)
    cns_int4 = []
    cn_to_id = {}
    for e, enc in zip(es_perm, encs):
        if enc in (wc.ENC_INT4W, v6.ENC_INT4Q):
            cn, _ = wc._canon_name(e.name)
            if cn not in cn_to_id:
                cn_to_id[cn] = len(cns_int4)
                cns_int4.append(cn)

    n_cn = len(cns_int4)
    n_int4_t = sum(1 for enc in encs if enc in (wc.ENC_INT4W, v6.ENC_INT4Q))
    t_to_id = {}
    tid = 0
    for i, enc in enumerate(encs):
        if enc in (wc.ENC_INT4W, v6.ENC_INT4Q):
            t_to_id[i] = tid
            tid += 1

    # Shapes:
    # h_pooled: (3, 24, 15) -> [alpha, width_bucket, v+7]
    # h_cn:     (n_cn, 3, 24, 15)
    # h_ten:    (n_int4_t, 3, 24, 15)
    # h_o1:     (3, 24, 5, 15)  -> prev_abs_bin
    # h_2d:     (3, 24, 5, 5, 15) -> (prev_abs_bin, above_abs_bin)
    h_pooled = np.zeros((3, 24, 15), dtype=np.int64)
    h_cn = np.zeros((n_cn, 3, 24, 15), dtype=np.int64)
    h_ten = np.zeros((n_int4_t, 3, 24, 15), dtype=np.int64)
    h_o1 = np.zeros((3, 24, 5, 15), dtype=np.int64)
    h_2d = np.zeros((3, 24, 5, 5, 15), dtype=np.int64)

    int4_zero_rows = 0
    int4_total_rows = 0
    alpha_counts = [0, 0, 0]
    int4_actual_val_bytes = 0.0

    # Non-int4 stats
    bf16c_arrays = []
    f32hc_arrays = []
    f32hi_arrays = []
    plane4_arrays = []

    for i, (e, enc) in enumerate(zip(es_perm, encs)):
        cn, _ = wc._canon_name(e.name)
        if enc in (wc.ENC_INT4W, v6.ENC_INT4Q):
            int4_actual_val_bytes += per_tensor_rows[i][5]
            q2 = e.a.astype(np.int32).reshape(e.rows(), -1)
            rows_cnt, cols_cnt = q2.shape
            cs = [0] * cols_cnt
            n = T = N = 0
            cid = cn_to_id[cn]
            ti = t_to_id[i]
            above_bins = [0] * cols_cnt
            for row in q2:
                int4_total_rows += 1
                if not row.any():
                    int4_zero_rows += 1
                    continue
                mx = int(np.abs(row).max())
                alpha = 0 if (enc == wc.ENC_INT4W or mx > 3) else (1 if mx > 1 else 2)
                alpha_counts[alpha] += 1
                rs = 0
                prev_b = 0
                next_above = [0] * cols_cnt
                for j, v in enumerate(row.tolist()):
                    b = wc._width_bucket(T, N, rs, j, cs[j], n)
                    sym = v + 7
                    h_pooled[alpha, b, sym] += 1
                    h_cn[cid, alpha, b, sym] += 1
                    h_ten[ti, alpha, b, sym] += 1
                    ab_above = above_bins[j]
                    h_o1[alpha, b, prev_b, sym] += 1
                    h_2d[alpha, b, prev_b, ab_above, sym] += 1

                    av = v if v >= 0 else -v
                    cur_ab = abs_bin(av)
                    prev_b = cur_ab
                    next_above[j] = cur_ab

                    if alpha == 0:
                        a = av
                    elif alpha == 1:
                        a = v6.kU7[av]
                    else:
                        a = v6.kU3[av]
                    rs += a
                    cs[j] += a
                    T += a
                    N += 1
                above_bins = next_above
                n += 1
        elif enc == wc.ENC_BF16C:
            bf16c_arrays.append((e.name, e.a.view(np.uint16).ravel()))
        elif enc == wc.ENC_F32HC:
            u32 = e.a.view(np.uint32).ravel()
            f32hc_arrays.append((e.name, (u32 >> 16).astype(np.uint16)))
        elif enc == wc.ENC_F32HI:
            u32 = e.a.view(np.uint32).ravel()
            f32hi_arrays.append((e.name, (u32 >> 16).astype(np.uint16)))
        elif enc == wc.ENC_PLANE4:
            plane4_arrays.append((e.name, e.code, e.a))

    print("\n=== 1. CONTAINER BYTE ATTRIBUTION BY ENCODING ===")
    print(f"{'Encoding':<14} {'Tensors':>7} {'Elems':>11} {'Meta B':>10} {'Values B':>12} {'Total B':>12}")
    tot_meta = tot_val = 0.0
    for ename in sorted(cnt_by_type.keys(), key=lambda x: enc_bytes_by_type[x] + head_bytes_by_type[x], reverse=True):
        hb = head_bytes_by_type[ename]
        vb = enc_bytes_by_type[ename]
        tot_meta += hb
        tot_val += vb
        print(f"{ename:<14} {cnt_by_type[ename]:>7d} {elems_by_type[ename]:>11,d} {hb:>10.1f} {vb:>12.1f} {hb+vb:>12.1f}")
    print(f"Header+finish overhead (header=24B, finish/align): {c6_bytes - tot_meta - tot_val:+.1f} B | K (bits-back) = {K:,} B | File = {c6_bytes:,} B")

    print("\n=== 2. TOP 15 CANONICAL FAMILIES BY CODED BYTES ===")
    for cn, vb in sorted(val_bytes_by_cn.items(), key=lambda x: x[1], reverse=True)[:15]:
        print(f"  {cn:<44} {vb:>11,.1f} B")

    print("\n=== 3. QUANTIZED INT4 ENTROPY & HEADROOM AUDIT ===")
    print(f"Total int4 rows={int4_total_rows:,} | zero_rows={int4_zero_rows:,} | alpha_rows={alpha_counts}")
    print(f"Actual v6 coded bytes (zrow + alpha + values) = {int4_actual_val_bytes:,.1f} B")

    # Estimate zrow + alpha header cost (~1-2 bits per nonzero row)
    nz_rows = int4_total_rows - int4_zero_rows
    p_z = int4_zero_rows / max(int4_total_rows, 1)
    h_zrow_B = (-int4_total_rows * (p_z * math.log2(max(p_z, 1e-12)) + (1 - p_z) * math.log2(max(1 - p_z, 1e-12)))) / 8.0
    p_a = [c / max(nz_rows, 1) for c in alpha_counts]
    h_alpha_B = (-sum(c * math.log2(max(p, 1e-12)) for c, p in zip(alpha_counts, p_a) if c > 0)) / 8.0
    flag_B = h_zrow_B + h_alpha_B

    def report_model(label: str, hist: np.ndarray, ref_B: float) -> None:
        bits, nsym, nctx = entropy_from_hist(hist)
        kt_B = kt_overhead_bits(hist) / 8.0
        h_B = bits / 8.0 + flag_B
        eff_B = h_B + kt_B
        diff = eff_B - ref_B
        print(f"  {label:<38} | H={h_B:>10,.1f} B | +KT={kt_B:>8,.1f} B ({nctx:>6,} ctx) | Est={eff_B:>10,.1f} B | vs v6={diff:>+9,.1f} B (2x={2*diff:>+10,.1f} B)")

    report_model("Pooled (alpha, wb)", h_pooled, int4_actual_val_bytes)
    report_model("Per-family (alpha, cn, wb)", h_cn, int4_actual_val_bytes)
    report_model("Per-tensor (alpha, tensor, wb)", h_ten, int4_actual_val_bytes)
    report_model("Order-1 left (alpha, wb, prev_abs)", h_o1, int4_actual_val_bytes)
    report_model("2D (alpha, wb, prev_abs, above_abs)", h_2d, int4_actual_val_bytes)

    # Magnitude / sign split check
    h_abs = np.zeros((3, 24, 8), dtype=np.int64)
    for k in range(15):
        v = k - 7
        h_abs[:, :, abs(v)] += h_pooled[:, :, k]
    abs_bits, nsym_tot, _ = entropy_from_hist(h_abs)
    nz_count = int(h_abs[:, :, 1:].sum())
    # If signs were uniformly 50/50 for all |v|>0, total value bits would be abs_bits + nz_count
    bits_pool, _, _ = entropy_from_hist(h_pooled)
    sign_bias_B = (abs_bits + nz_count - bits_pool) / 8.0
    print(f"  Magnitude/sign bias vs 50/50 sign: {sign_bias_B:,.1f} B (max theoretical savings from sign asymmetry)")

    print("\n=== 4. NON-INT4 TENSORS (F32HC, F32HI, BF16C, PLANE4) ===")
    for label, arrs in [("BF16C (scales)", bf16c_arrays), ("F32HC (mlp/norms)", f32hc_arrays), ("F32HI", f32hi_arrays)]:
        if not arrs:
            continue
        cat = np.concatenate([a for _, a in arrs])
        st = bf16_deltas_and_trunc(cat)
        print(
            f"  {label:<18}: n={st['n']:>7,d} | raw={st['raw_B']:>8,d} B | h0={st['h0_B']:>7.1f} B | "
            f"h_delta={st['h_delta_B']:>7.1f} B | trunc(1/2/3b)={st['trunc_B'][1]:.0f}/{st['trunc_B'][2]:.0f}/{st['trunc_B'][3]:.0f} B"
        )
    if plane4_arrays:
        p4_bytes = sum(a.nbytes for _, _, a in plane4_arrays)
        print(f"  PLANE4 tensors ({len(plane4_arrays)}): raw={p4_bytes:,d} B, actual coded={enc_bytes_by_type['ENC_PLANE4']:.1f} B")


if __name__ == "__main__":
    main()
