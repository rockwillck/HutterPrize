#!/usr/bin/env python3
"""Bit-exact BFSGA002 container reader & writer in Python/NumPy.

Matches C++ `src/tf1/weights_io_compressed.cpp` (`BFSGA002`) byte-for-byte on decode,
and provides a fast NumPy encoder with per-matrix integer `beta[7]` sign-predictor fitting.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.dirname(HERE)
SRC_REPO = os.path.join(WORK, "cmix-neif-src")
TRAIN_TF = os.path.join(SRC_REPO, "training", "tf")
for p in (
    HERE,
    os.path.join(TRAIN_TF, "tree_upstream"),
    os.path.join(TRAIN_TF, "tree_overlay"),
    os.path.join(TRAIN_TF, "3_train"),
    os.path.join(TRAIN_TF, "3_train", "export"),
    os.path.join(TRAIN_TF, "3_train", "export", "export4"),
    os.path.join(TRAIN_TF, "3_train", "export", "np2"),
):
    if p not in sys.path:
        sys.path.insert(0, p)

import np2_container as np2c  # noqa: E402
import weights_compress_v3 as wc  # noqa: E402

MAGIC_BFSGA002 = b"BFSGA002"


def _np_encode_bit_reset(models, np2: bool) -> None:
    np2c.reset_for_b(models, np2)


def _extract_sign_features(A_signed: np.ndarray, P_signed: np.ndarray | None):
    """Precompute exact C++ DecodeBfsgaInt4 features [N_nz, 7] (int64), av [N_nz], pos [N_nz].

    A_signed has shape [rows, cols], dtype int32.
    """
    rows, cols = A_signed.shape
    trans = rows < cols
    A = (A_signed.T if trans else A_signed).astype(np.int64, copy=False)
    if P_signed is None:
        P = np.zeros_like(A)
    else:
        P = (P_signed.T if trans else P_signed).astype(np.int64, copy=False)

    R, D = A.shape
    gram = np.zeros((D, D), dtype=np.int64)
    col = np.zeros(D, dtype=np.int64)
    pair_col = np.zeros(D, dtype=np.int64)

    feats_list = []
    av_list = []
    pos_list = []

    for r in range(0, R, 32):
        nr = min(32, R - r)
        Ar = A[r : r + nr]   # [nr, D]
        Pr = P[r : r + nr]   # [nr, D]
        row_s = np.zeros(nr, dtype=np.int64)
        prow_s = np.zeros(nr, dtype=np.int64)

        for j in range(0, D, 8):
            nj = min(8, D - j)
            xr = Ar[:, j : j + nj]  # [nr, nj]
            pr = Pr[:, j : j + nj]  # [nr, nj]
            av = np.abs(xr)
            nz = av != 0
            if nz.any():
                if j > 0:
                    gdot = Ar[:, :j] @ gram[:j, j : j + nj]  # [nr, nj]
                else:
                    gdot = np.zeros((nr, nj), dtype=np.int64)
                f0 = np.clip((8 * gdot) // (r + 64), -256, 256)
                f1 = np.clip((64 * col[j : j + nj]) // (r + 32), -256, 256)[None, :]
                f1 = np.broadcast_to(f1, (nr, nj))
                f2 = np.clip((64 * row_s) // (j + 32), -256, 256)[:, None]
                f2 = np.broadcast_to(f2, (nr, nj))
                f3 = np.clip(pr * 8, -256, 256)
                f4 = np.clip(pr * ((4 * pair_col[j : j + nj]) // (r + 32))[None, :], -256, 256)
                f5 = np.clip(pr * ((4 * prow_s) // (j + 32))[:, None], -256, 256)
                f6 = np.full((nr, nj), 16, dtype=np.int64)

                st_f = np.stack(
                    [f0[nz], f1[nz], f2[nz], f3[nz], f4[nz], f5[nz], f6[nz]],
                    axis=1,
                )
                feats_list.append(st_f)
                av_list.append(av[nz])
                pos_list.append((xr[nz] > 0).astype(np.int64))

            row_s += xr.sum(axis=1)
            prow_s += (xr * pr).sum(axis=1)

        col += Ar.sum(axis=0)
        pair_col += (Ar * Pr).sum(axis=0)
        nz_r = np.any(Ar != 0, axis=1)
        if nz_r.any():
            Anz = Ar[nz_r]
            gram += Anz.T @ Anz

    if not feats_list:
        return (
            np.zeros((0, 7), dtype=np.int64),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype=np.int64),
        )
    return (
        np.concatenate(feats_list, axis=0),
        np.concatenate(av_list, axis=0),
        np.concatenate(pos_list, axis=0),
    )


def _fit_beta7(feats: np.ndarray, av: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """Fit int8 beta[7] predicting y in {-1, +1} from quantized features via scaled ridge regression."""
    if len(pos) < 32:
        return np.zeros(7, dtype=np.int8)
    y = (2.0 * pos - 1.0)
    # Match pred = clip((fb * av) // 768, -16, 16)
    X = feats.astype(np.float64) * (av.astype(np.float64)[:, None] / 768.0)
    # Center-regularized ridge solution -> scale so dynamic range matches pred in [-16..16]
    XtX = X.T @ X + 256.0 * np.eye(7, dtype=np.float64)
    Xty = X.T @ y
    w = np.linalg.solve(XtX, Xty)
    # Optimal scalar multiplier alpha in {2,4,6,8,12,16,24,32} maximizing |corr(pred, y)| or MSE of pred/16
    best_beta = np.clip(np.round(w * 12.0), -127, 127).astype(np.int8)
    best_loss = 1e18
    for scale in (4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0):
        cand = np.clip(np.round(w * scale), -127, 127).astype(np.int8)
        fb = (feats @ cand.astype(np.int64))
        pred = np.clip((fb * av) // 768, -16, 16)
        # Squared correlation / binomial loss proxy on [-16..16] mapped to p in [0.05..0.95]
        p = np.clip(0.5 + pred * (0.45 / 16.0), 0.02, 0.98)
        loss = -float(np.mean(pos * np.log(p) + (1 - pos) * np.log(1.0 - p)))
        if loss < best_loss:
            best_loss = loss
            best_beta = cand
    return best_beta


def _bfsga_role(cn: str) -> int:
    if ".mlp.up." in cn:
        return 0
    if ".mlp.down." in cn:
        return 1
    if ".attention." in cn:
        return 2
    return 3


def _peer_for_tensor(decoded_map: dict, ci_name: str, blk: int, rows: int, cols: int):
    if blk < 0:
        return None
    if ci_name == "blocks.#.mlp.down.weight.q":
        pname, ptrans = f"blocks.{blk}.mlp.up.weight.q", True
    elif ci_name == "blocks.#.attention.key_projection.weight.q":
        pname, ptrans = f"blocks.{blk}.attention.query_projection.weight.q", False
    elif ci_name == "blocks.#.attention.value_projection.weight.q":
        pname, ptrans = f"blocks.{blk}.attention.key_projection.weight.q", False
    else:
        return None
    pa = decoded_map.get(pname)
    if pa is None:
        return None
    pr = pa.shape[0] if pa.ndim > 1 else 1
    pc = pa.size // pr if pr else 0
    pm = pa.reshape(pr, pc)
    er, ec = (pc, pr) if ptrans else (pr, pc)
    if er != rows or ec != cols:
        return None
    return pm.T if ptrans else pm


def read_container_bfsga002(path: str, return_meta: bool = False):
    """Exact Python replica of src/tf1/weights_io_compressed.cpp BFSGA002 LoadId."""
    data = open(path, "rb").read()
    assert data[:8] == MAGIC_BFSGA002, f"Expected {MAGIC_BFSGA002!r}, got {data[:8]!r}"
    n_tensors, nA, lenA, K, lenM, lenS = struct.unpack("<6I", data[8:32])
    pos = 32
    A = b"\0" + data[pos : pos + lenA]
    pos += lenA
    M_bytes = data[pos : pos + lenM]
    pos += lenM
    S_bytes = data[pos : pos + lenS]
    pos += lenS
    par_view = memoryview(data)[pos:]
    par_off = 0

    dec = wc.BinDecoder(A)
    mag_dec = wc.BinDecoder(M_bytes)
    sign_dec = wc.BinDecoder(S_bytes)

    bfsga_zt = wc._count_tree(1)
    bfsga_mt = [wc._count_tree(3) for _ in range(4 * 24 * 3)]
    bfsga_st = [wc._count_tree(1) for _ in range(8 * 33)]

    models = wc._ModelsV3(v4=True, v5=True)
    tmpl = wc._Template()
    known = {}
    decoded_by_name = {}
    es = []
    betas = []
    x = 0

    def get_meta() -> int:
        b = dec.decode_ctree(models.meta_tree(), 8, wc.CNT_LIMIT_META)
        models.meta_prev = b
        return b

    def get_name() -> str:
        n = get_meta()
        chars = bytearray()
        c2 = c1 = 0
        for _ in range(n):
            ch = dec.decode_ctree(models.name_tree(c2, c1), 8, wc.CNT_LIMIT_NAME)
            chars.append(ch)
            c2, c1 = c1, ch
        return chars.decode()

    def get_hdr() -> list[int]:
        hdr = [get_meta(), get_meta()]
        hdr += [get_meta() for _ in range(4 * hdr[1] + 1)]
        return hdr

    for i in range(n_tensors):
        if i == nA:
            b_tail = bytes(par_view[par_off:])
            dec = wc.BinDecoder(b"\0" + x.to_bytes(K, "little") + b_tail)
            _np_encode_bit_reset(models, True)

        if dec.decode_ctree(models.tname, 1, wc.CNT_LIMIT_TMPL):
            cn = tmpl.predicted()
            if cn.startswith("blocks.#."):
                blk = (tmpl.prev_blk if dec.decode_ctree(models.tblock, 1, wc.CNT_LIMIT_TMPL)
                       else tmpl.prev_blk + 1)
                name = "blocks.%d%s" % (blk, cn[8:])
            else:
                blk = -1
                name = cn
        else:
            name = get_name()
            cn, blk = wc._canon_name(name)
        hdr = tmpl.meta[cn] if dec.decode_ctree(models.tmeta, 1, wc.CNT_LIMIT_TMPL) else get_hdr()
        tmpl.update(cn, blk, hdr)
        code, ndim = hdr[0], hdr[1]
        shape = tuple(sum(hdr[2 + 4 * d + j] << (8 * j) for j in range(4)) for d in range(ndim))
        count = int(np.prod(shape)) if ndim else 1
        enc_byte = hdr[-1]
        npkey = enc_byte & np2c.FLAG_MASK
        encoding = enc_byte & ~np2c.FLAG_MASK
        dtype = np.dtype(wc._DTYPE_TO_NUMPY[code])
        rows = shape[0] if ndim > 1 else 1
        cols = count // rows if rows else 0

        if encoding == wc.ENC_INT4W and i < nA:
            role = _bfsga_role(cn)
            decode_ctree = mag_dec.decode_ctree
            decode_sign = sign_dec.decode_ctree
            live = [decode_ctree(bfsga_zt, 1, 1023) == 0 for _ in range(rows)]
            q_abs = np.zeros((rows, cols), dtype=np.int32)
            cs = [0] * cols
            co = [0] * cols
            n = T = N = 0
            for r0 in range(rows):
                if not live[r0]:
                    continue
                rs = ro = 0
                rowv = [0] * cols
                for k in range(cols):
                    M = (T * 65536 + 64 * 190054) // (N + 64)
                    if M < 1:
                        M = 1
                    rr = (rs * 65536 + 64 * M) // (k + 64)
                    cc = (cs[k] * 65536 + 64 * M) // (n + 64)
                    b = (8 * rr * cc) // (M * 65536)
                    b = 0 if b < 8 else (23 if b > 31 else b - 8)
                    s_odd = (ro * 64) // (k + 16) + (co[k] * 64) // (n + 16)
                    ob = 0 if s_odd < 4 else (1 if s_odd < 16 else 2)
                    ctx = (role * 24 + b) * 3 + ob
                    sym = decode_ctree(bfsga_mt[ctx], 3, 2047)
                    v = 2 * (sym & 3) + (sym >> 2)
                    rowv[k] = v
                    rs += v
                    cs[k] += v
                    T += v
                    N += 1
                    if v & 1:
                        ro += 1
                        co[k] += 1
                q_abs[r0] = rowv
                n += 1

            peer = _peer_for_tensor(decoded_by_name, cn, blk, rows, cols)
            beta = np.frombuffer(par_view[par_off : par_off + 7], dtype=np.int8).astype(np.int64)
            par_off += 7
            betas.append((name, beta.copy()))

            trans = rows < cols
            A = (q_abs.T if trans else q_abs).astype(np.int64, copy=True)
            P = np.zeros_like(A) if peer is None else (peer.T if trans else peer).astype(np.int64, copy=False)
            R, D = A.shape
            gram = np.zeros((D, D), dtype=np.int64)
            col_s = np.zeros(D, dtype=np.int64)
            pair_col = np.zeros(D, dtype=np.int64)

            for r in range(0, R, 32):
                nr = min(32, R - r)
                Ar = A[r : r + nr]
                Pr = P[r : r + nr]
                row_s = np.zeros(nr, dtype=np.int64)
                prow_s = np.zeros(nr, dtype=np.int64)
                for j in range(0, D, 8):
                    nj = min(8, D - j)
                    xr = Ar[:, j : j + nj]
                    pr = Pr[:, j : j + nj]
                    gdot = (Ar[:, :j] @ gram[:j, j : j + nj]) if j > 0 else np.zeros((nr, nj), dtype=np.int64)
                    # Process entries in exact C++ order (ri=0..nr-1, ji=0..nj-1)
                    b_col = col_s[j : j + nj]
                    b_pcol = pair_col[j : j + nj]
                    for ri in range(nr):
                        rs_i = int(row_s[ri])
                        prs_i = int(prow_s[ri])
                        f2 = (64 * rs_i) // (j + 32)
                        f2 = -256 if f2 < -256 else (256 if f2 > 256 else f2)
                        f5_base = (4 * prs_i) // (j + 32)
                        for ji in range(nj):
                            av = int(xr[ri, ji])
                            if av == 0:
                                continue
                            f0 = (8 * int(gdot[ri, ji])) // (r + 64)
                            f0 = -256 if f0 < -256 else (256 if f0 > 256 else f0)
                            f1 = (64 * int(b_col[ji])) // (r + 32)
                            f1 = -256 if f1 < -256 else (256 if f1 > 256 else f1)
                            b_p = int(pr[ri, ji])
                            f3 = b_p * 8
                            f3 = -256 if f3 < -256 else (256 if f3 > 256 else f3)
                            f4 = b_p * ((4 * int(b_pcol[ji])) // (r + 32))
                            f4 = -256 if f4 < -256 else (256 if f4 > 256 else f4)
                            f5 = b_p * f5_base
                            f5 = -256 if f5 < -256 else (256 if f5 > 256 else f5)
                            fb = (
                                f0 * int(beta[0]) + f1 * int(beta[1]) + f2 * int(beta[2])
                                + f3 * int(beta[3]) + f4 * int(beta[4]) + f5 * int(beta[5])
                                + 16 * int(beta[6])
                            )
                            pred = (fb * av) // 768
                            pred = -16 if pred < -16 else (16 if pred > 16 else pred)
                            ctx = 33 * av + pred + 16
                            pos_b = decode_sign(bfsga_st[ctx], 1, 4095)
                            xr[ri, ji] = av if pos_b else -av
                    row_s += xr.sum(axis=1)
                    prow_s += (xr * pr).sum(axis=1)
                col_s += Ar.sum(axis=0)
                pair_col += (Ar * Pr).sum(axis=0)
                nz_r = np.any(Ar != 0, axis=1)
                if nz_r.any():
                    Anz = Ar[nz_r]
                    gram += Anz.T @ Anz

            q_out = (A.T if trans else A).astype(np.int8)
            array = q_out.reshape(shape)
        elif encoding == wc.ENC_INT4W:
            decode_ctree = dec.decode_ctree
            q2 = np.zeros((rows, cols), dtype=np.int8)
            cs = [0] * cols
            n = T = N = 0
            t4 = models.int4w
            for r0 in range(rows):
                if decode_ctree(models.zrow, 1, wc.CNT_LIMIT_ZROW):
                    continue
                rs = 0
                rowv = [0] * cols
                for j in range(cols):
                    b = wc._width_bucket(T, N, rs, j, cs[j], n)
                    v = decode_ctree(t4[b], 4, wc.CNT_LIMIT_INT4W) - 7
                    rowv[j] = v
                    a = v if v >= 0 else -v
                    rs += a
                    cs[j] += a
                    T += a
                    N += 1
                q2[r0] = rowv
                n += 1
            array = q2.reshape(shape)
        elif encoding in (wc.ENC_F32HI, wc.ENC_F32HC):
            vals = np.empty(count, dtype=np.uint32)
            if encoding == wc.ENC_F32HC:
                s = models.f32hc_set(cn)
            last = wc.F32HC_COLS - 1
            lb = 5 if (encoding == wc.ENC_F32HC and i < nA and not npkey) else 8
            sh = 8 - lb
            for k in range(count):
                if encoding == wc.ENC_F32HC:
                    j = k % cols
                    hi = dec.decode_ctree(s[j if j < last else last], 8, wc.CNT_LIMIT_F32HC)
                else:
                    hi = dec.decode_tree(models.f32_hi, 8)
                lo = dec.decode_tree(models.f32_lo_tree(hi), lb) << sh
                vals[k] = ((hi << 8) | lo) << 16
            array = vals.view(np.float32).reshape(shape)
        elif encoding == wc.ENC_BF16C:
            s = models.bf16c_set(cn)
            vals = np.empty(count, dtype=np.uint16)
            lb = 7 if (i < nA and not npkey) else 8
            sh = 8 - lb
            for k in range(count):
                hi = dec.decode_tree(s[0], 8)
                vals[k] = (hi << 8) | (dec.decode_tree(models.bf16c_lo_tree(s, hi), lb) << sh)
            array = vals.reshape(shape)
        elif encoding == wc.ENC_BF16:
            vals = np.empty(count, dtype=np.uint16)
            for k in range(count):
                hi = dec.decode_tree(models.bf16_hi, 8)
                vals[k] = (hi << 8) | dec.decode_tree(models.bf16_lo_tree(hi), 8)
            array = vals.reshape(shape)
        elif encoding == wc.ENC_PLANE4:
            raw = bytes(
                dec.decode_ctree(models.cplane[k & 3], 8, wc.CNT_LIMIT_PLANE01)
                if (k & 3) < 2
                else dec.decode_tree(models.plane[k & 3], 8)
                for k in range(count * 4)
            )
            array = np.frombuffer(raw, dtype=dtype).reshape(shape)
        elif encoding in (wc.ENC_ROPE_SIN, wc.ENC_ROPE_COS):
            _, inv = known["rope.inv_freq"]
            array = wc.cuda_rope_table(inv, shape[0], cos=encoding == wc.ENC_ROPE_COS)
        elif encoding == wc.ENC_RAW:
            raw = bytes(dec.decode_tree(models.raw, 8) for _ in range(count * dtype.itemsize))
            array = np.frombuffer(raw, dtype=dtype).reshape(shape)
        else:
            np2c.die(f"unsupported encoding {encoding} in BFSGA002")

        known[name] = (code, array)
        if encoding == wc.ENC_INT4W:
            decoded_by_name[name] = array
        es.append(np2c.Ent(name, code, array))
        if npkey:
            flag = npkey
            if flag == np2c.FLAG_ALL:
                blocks = [(0, rows)]
            elif flag == np2c.FLAG_BLOCKS:
                blocks = [(r0, 64) for r0 in range(0, rows, 64)]
            else:
                blocks = [(0, 64)]
            for r0, cnt in blocks:
                kr = np2c.key_rows(es, len(es) - 1, r0, cnt)
                rest = sorted(kr)
                for j in range(cnt):
                    d = rest.index(kr[j])
                    rest.pop(d)
                    x = x * (cnt - j) + d
    if x.bit_length() > 8 * K:
        np2c.die(f"BFSGA002 carried number longer than K={K}")
    if return_meta:
        return es, {"header": (n_tensors, nA, lenA, K, lenM, lenS), "betas": dict(betas)}
    return es


def encode_bfsga002(es: list[np2c.Ent], k: bool = True, gs=None, fixed_betas: dict | None = None) -> tuple[bytes, int, list[np2c.Ent], dict]:
    """Encode list of Ent tensors into BFSGA002 format with bounded Lehmer carry + magnitude/sign split."""
    es = [np2c.Ent(e.name, e.code, e.a) for e in es]
    if gs is None:
        gs = np2c.np_groups(es, True, True)

    inA = [False] * len(es)
    keyflag = [0] * len(es)
    for g in gs:
        for v in (g.rows_at, g.elem_at, g.cols_at):
            for t, _ in v:
                inA[t] = True
        inA[g.key] = True
        assert g.flag in (np2c.FLAG_ALL, np2c.FLAG_BLOCKS, np2c.FLAG_FIRST)
        keyflag[g.key] = g.flag

    enc = np2c.encodings(es, k)
    last = max(i for i in range(len(es)) if inA[i])
    ia = list(range(last + 1))
    ib = list(range(last + 1, len(es)))

    def _code_non_int4_streamA(enc_obj, models_obj, e_obj, enc_i, cn_str, kp_flag, is_stream_a):
        if is_stream_a and not kp_flag and enc_i in (wc.ENC_F32HC, wc.ENC_BF16C):
            cols_e = e_obj.cols()
            if enc_i == wc.ENC_F32HC:
                u32 = e_obj.a.view(np.uint32).reshape(-1)
                bf = ((u32 >> 16) & 0xFFFF).tolist()
                # Round bottom 3 bits (lb=5, sh=3) cleanly to match lb=5 decoder
                s_hc = models_obj.f32hc_set(cn_str)
                last_c = wc.F32HC_COLS - 1
                for idx_k, v16 in enumerate(bf):
                    vr = ((v16 + 3 + ((v16 >> 3) & 1)) >> 3) if (v16 & 0x7FFF) != 0x7F80 else (v16 >> 3)
                    # Note: if rounding increments exponent into inf or carried into hi, apply on u16
                    vr16 = ((v16 + 3 + ((v16 >> 3) & 1)) & 0xFFF8) if (v16 & 7) else v16
                    hi_v = (vr16 >> 8) & 0xFF
                    lo_v = (vr16 & 0xFF) >> 3
                    j_c = idx_k % cols_e
                    enc_obj.encode_ctree(s_hc[j_c if j_c < last_c else last_c], 8, hi_v, wc.CNT_LIMIT_F32HC)
                    enc_obj.encode_tree(models_obj.f32_lo_tree(hi_v), 5, lo_v)
            else:
                u16 = e_obj.a.view(np.uint16).reshape(-1).tolist()
                s_bc = models_obj.bf16c_set(cn_str)
                for v16 in u16:
                    vr16 = ((v16 + ((v16 >> 1) & 1)) & 0xFFFE) if (v16 & 1) else v16
                    hi_v = (vr16 >> 8) & 0xFF
                    lo_v = (vr16 & 0xFF) >> 1
                    enc_obj.encode_tree(s_bc[0], 8, hi_v)
                    enc_obj.encode_tree(models_obj.bf16c_lo_tree(s_bc, hi_v), 7, lo_v)
            return
        np2c.code_values(enc_obj, models_obj, e_obj, enc_i, cn_str)

    # Dry-run Stream A template + non-int4 models so Stream B starts from identical models
    scratch = wc.BinEncoder()
    models = wc._ModelsV3(v4=True, v5=True)
    tmpl = wc._Template()
    for i in ia:
        cn = np2c.code_head(scratch, models, tmpl, es[i], enc[i] | keyflag[i])
        if enc[i] != wc.ENC_INT4W:
            _code_non_int4_streamA(scratch, models, es[i], enc[i], cn, keyflag[i], True)
    _np_encode_bit_reset(models, True)
    eb = wc.BinEncoder()
    for i in ib:
        cn = np2c.code_head(eb, models, tmpl, es[i], enc[i])
        np2c.code_values(eb, models, es[i], enc[i], cn)
    B = eb.finish()
    cap_K = np2c.capacity_bytes(gs)
    if len(B) < 2:
        np2c.die("stream B too short")
    if B[0] != 0:
        np2c.die("stream B does not start with zero cache byte")
    K = min(cap_K, len(B) - 2)

    X = int.from_bytes(B[1 : 1 + K], "little")
    digs = [[0] * g.n for g in gs]
    for gi in range(len(gs) - 1, -1, -1):
        n = gs[gi].n
        for j in range(n - 1, -1, -1):
            X, digs[gi][j] = divmod(X, n - j)
    assert X == 0, "carried number overflowed capacity"

    for gi, g in enumerate(gs):
        kr = np2c.key_rows(es, g.key, g.r0, g.n)
        idx = sorted(range(g.n), key=lambda x_: kr[x_])
        for j in range(1, g.n):
            if kr[idx[j - 1]] == kr[idx[j]]:
                np2c.die(f"group {g.name}: duplicate key rows")
        perm = [idx.pop(d) for d in digs[gi]]
        np2c.apply_perm(es, g, perm)

    # Encode Stream A (non-INT4W payloads + all headers) + separate mag_enc / sign_enc + par for Stream A INT4W
    ea = wc.BinEncoder()
    mag_enc = wc.BinEncoder()
    sign_enc = wc.BinEncoder()
    bfsga_zt = wc._count_tree(1)
    bfsga_mt = [wc._count_tree(3) for _ in range(4 * 24 * 3)]
    bfsga_st = [wc._count_tree(1) for _ in range(8 * 33)]
    models = wc._ModelsV3(v4=True, v5=True)
    tmpl = wc._Template()
    par_bytes = bytearray()
    decoded_by_name = {}
    info_betas = {}

    for i in ia:
        e = es[i]
        cn = np2c.code_head(ea, models, tmpl, e, enc[i] | keyflag[i])
        if enc[i] != wc.ENC_INT4W:
            _code_non_int4_streamA(ea, models, e, enc[i], cn, keyflag[i], True)
            continue

        q2 = e.a.astype(np.int32).reshape(e.rows(), e.cols())
        decoded_by_name[e.name] = q2
        _, blk = wc._canon_name(e.name)
        role = _bfsga_role(cn)
        rows, cols = q2.shape

        # Live rows & magnitude coding (matches DecodeBfsgaInt4 identically)
        row_nz = np.any(q2 != 0, axis=1).tolist()
        for is_live in row_nz:
            mag_enc.encode_ctree(bfsga_zt, 1, 0 if is_live else 1, 1023)

        q_abs = np.abs(q2)
        cs = [0] * cols
        co = [0] * cols
        n = T = N = 0
        mt_base = role * 24 * 3
        encode_ctree_m = mag_enc.encode_ctree
        for r0 in range(rows):
            if not row_nz[r0]:
                continue
            rs = ro = 0
            row_vals = q_abs[r0].tolist()
            for k_col, v in enumerate(row_vals):
                M = (T * 65536 + 64 * 190054) // (N + 64)
                if M < 1:
                    M = 1
                rr = (rs * 65536 + 64 * M) // (k_col + 64)
                cc = (cs[k_col] * 65536 + 64 * M) // (n + 64)
                b = (8 * rr * cc) // (M * 65536)
                b = 0 if b < 8 else (23 if b > 31 else b - 8)
                s_odd = (ro * 64) // (k_col + 16) + (co[k_col] * 64) // (n + 16)
                ob = 0 if s_odd < 4 else (1 if s_odd < 16 else 2)
                ctx = mt_base + b * 3 + ob
                sym = ((v & 1) << 2) | (v >> 1)
                encode_ctree_m(bfsga_mt[ctx], 3, sym, 2047)
                rs += v
                cs[k_col] += v
                T += v
                N += 1
                if v & 1:
                    ro += 1
                    co[k_col] += 1
            n += 1

        # Sign predictor & coding
        peer = _peer_for_tensor(decoded_by_name, cn, blk, rows, cols)
        feats, av, pos_arr = _extract_sign_features(q2, peer)
        if fixed_betas is not None and e.name in fixed_betas:
            beta = np.asarray(fixed_betas[e.name], dtype=np.int8)
        else:
            beta = _fit_beta7(feats, av, pos_arr)
        par_bytes.extend(beta.astype(np.int8).tobytes())
        info_betas[e.name] = beta.tolist()

        if len(av) > 0:
            fb = feats @ beta.astype(np.int64)
            preds = np.clip((fb * av) // 768, -16, 16)
            ctxs = (33 * av + preds + 16).tolist()
            encode_ctree_s = sign_enc.encode_ctree
            for ctx, pb in zip(ctxs, pos_arr.tolist()):
                encode_ctree_s(bfsga_st[ctx], 1, pb, 4095)

    A = ea.finish()
    M_bytes = mag_enc.finish()
    S_bytes = sign_enc.finish()
    assert A[0] == 0
    header = MAGIC_BFSGA002 + struct.pack("<6I", len(es), len(ia), len(A) - 1, K, len(M_bytes), len(S_bytes))
    blob = header + A[1:] + M_bytes + S_bytes + bytes(par_bytes) + B[1 + K :]
    return blob, K, es, {
        "n_tensors": len(es),
        "nA": len(ia),
        "lenA": len(A) - 1,
        "K": K,
        "cap_K": cap_K,
        "lenM": len(M_bytes),
        "lenS": len(S_bytes),
        "lenPar": len(par_bytes),
        "lenBtail": len(B) - 1 - K,
        "total_bytes": len(blob),
    }


def export_bfsga002_from_raw(raw, tag_dir: str, out_c5_path: str) -> dict:
    """Export strict checkpoint -> export_v3_ar -> wpack2_bf16 -> RoPE/prune/zero-row -> BFSGA002 (.c5) + roundtrip check."""
    import torch
    from pysrc.export_weights import read_tensor_file

    os.makedirs(tag_dir, exist_ok=True)
    exp_dir = os.path.join(tag_dir, "exported")
    os.makedirs(exp_dir, exist_ok=True)
    strict_path = os.path.join(tag_dir, "ckpt_strict.tch")
    qrow_path = os.path.join(tag_dir, "qrow.npz")

    qrows = {}
    for name, mod in raw.named_modules():
        if name.endswith(".quantize_weight") and hasattr(mod, "qrow"):
            qrows[name] = mod.qrow.detach().cpu().numpy().astype(np.float32)
    np.savez(qrow_path, **qrows)
    sdo = {k: v.cpu() for k, v in raw.state_dict().items() if not k.endswith(".qrow")}
    for m, v in qrows.items():
        sdo[m + ".qrow"] = torch.from_numpy(v.copy())
    torch.save(sdo, strict_path)

    fake_pkg = os.path.join(HERE, "roundtrip_out", "fake_pkg")
    cfg_exp = dict(json.load(open(os.path.join(HERE, "cfg_rocm_qat.json"))))
    cfg_exp["phase"] = "fp32"
    cfg_exp["mixed"] = qrow_path
    cfg_exp_path = os.path.join(exp_dir, "cfg_export.json")
    json.dump(cfg_exp, open(cfg_exp_path, "w"), indent=1)

    paths = [
        os.path.join(HERE, "fla_shim"),
        os.path.join(TRAIN_TF, "tree_upstream"),
        os.path.join(TRAIN_TF, "tree_overlay"),
        os.path.join(TRAIN_TF, "3_train"),
        os.path.join(TRAIN_TF, "3_train", "export"),
        os.path.join(TRAIN_TF, "3_train", "export", "export4"),
        os.path.join(TRAIN_TF, "3_train", "export", "np2"),
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(paths)
    env["EXPORT_DEVICE"] = "cpu"
    env["PK_DUMP_DIR"] = fake_pkg

    exp4 = os.path.join(TRAIN_TF, "3_train", "export", "export4")
    raw_bin = os.path.join(exp_dir, "weights-poc8m_w2048.bin")
    bf16_bin = os.path.join(exp_dir, "weights.bf16.bin")

    for cmd in [
        [sys.executable, os.path.join(TRAIN_TF, "3_train", "export", "export_v3_ar.py"), cfg_exp_path, strict_path, exp_dir],
        [sys.executable, os.path.join(exp4, "wpack2_bf16.py"), raw_bin, bf16_bin],
    ]:
        r = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if r.returncode != 0:
            print("FAILED:", cmd)
            print("STDOUT:", r.stdout)
            print("STDERR:", r.stderr)
            r.check_returncode()

    ts = read_tensor_file(bf16_bin)
    inv = ts["rope.inv_freq"][1]

    kms = {}
    pruned_counts = []
    for l in range(len(raw.blocks)):
        s = np.abs(ts[f"blocks.{l}.mlp.up.weight.scale"][1]) > (2.0 ** -20)
        uq = ts[f"blocks.{l}.mlp.up.weight.q"][1]
        dq = ts[f"blocks.{l}.mlp.down.weight.q"][1]
        alive = s & np.any(uq != 0, axis=1) & np.any(dq != 0, axis=0)
        kms[l] = alive
        pruned_counts.append(int((~alive).sum()))

    entries = []
    for n, (c, a) in ts.items():
        if n == "rope.sin":
            a = wc.cuda_rope_table(inv, a.shape[0], cos=False)
        elif n == "rope.cos":
            a = wc.cuda_rope_table(inv, a.shape[0], cos=True)
        elif n.startswith("blocks.") and ".mlp." in n:
            l = int(n.split(".")[1])
            km = kms[l]
            if n in (f"blocks.{l}.mlp.up.weight.q", f"blocks.{l}.mlp.up.weight.scale"):
                a = np.ascontiguousarray(a[km])
            elif n == f"blocks.{l}.mlp.down.weight.q":
                a = np.ascontiguousarray(a[:, km])
        entries.append((n, c, a))

    entries, zero_rep = wc.zero_collapsed_rows(entries, wc.ZERO_ROWS_LOG2)
    es = [np2c.Ent(n, c, a) for (n, c, a) in entries]
    nd, _ = np2c.zero_dead_key_dims(es, True)
    gs = np2c.np_groups(es, True, True)
    blob, K, perm, info = encode_bfsga002(es, k=True, gs=gs, fixed_betas=None)
    os.makedirs(os.path.dirname(os.path.abspath(out_c5_path)), exist_ok=True)
    with open(out_c5_path, "wb") as f:
        f.write(blob)
    back = read_container_bfsga002(out_c5_path)
    same = len(back) == len(perm) and all(b.same(p) for b, p in zip(back, perm))
    assert same, "BFSGA002 round-trip readback mismatch!"
    shutil.rmtree(exp_dir, ignore_errors=True)
    return {
        "bfsga_bytes": len(blob),
        "K_bytes": K,
        "lenA": info["lenA"],
        "lenM": info["lenM"],
        "lenS": info["lenS"],
        "dead_kda": nd,
        "zeroed_attn": len(zero_rep),
        "pruned_mlp_per_layer": pruned_counts,
        "pruned_mlp_total": sum(pruned_counts),
        "readback": True,
    }


def _self_test():
    ref = r"\\wsl.localhost\Ubuntu\home\william_choi-kim\hutter_work\brainfreeze_src\weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5"
    t0 = time.perf_counter()
    es, meta = read_container_bfsga002(ref, return_meta=True)
    dt_dec = time.perf_counter() - t0
    sha_orig = np2c.tensors_sha(es)
    print(f"[BFSGA002 decode] {len(es)} tensors in {dt_dec:.2f}s | hdr={meta['header']} | sha={sha_orig[:16]}", flush=True)

    # First check encoding with the exact shipped betas to verify byte-for-byte reproduction
    t1 = time.perf_counter()
    blob_exact, K1, perm1, info1 = encode_bfsga002(es, k=True, fixed_betas=meta["betas"])
    dt_enc1 = time.perf_counter() - t1
    ref_bytes = open(ref, "rb").read()
    print(f"[BFSGA002 re-encode fixed_betas] {len(blob_exact):,} B (ref={len(ref_bytes):,} B, diff={len(blob_exact)-len(ref_bytes):+,} B, exact={blob_exact == ref_bytes}) in {dt_enc1:.2f}s | {info1}", flush=True)
    back1 = open("/tmp/bfsga_test1.c5", "wb") if os.name != "nt" else None
    tmp1 = os.path.join(HERE, "_tmp_bfsga_exact.c5")
    open(tmp1, "wb").write(blob_exact)
    es1 = read_container_bfsga002(tmp1)
    assert len(es1) == len(perm1) and all(a.same(b) for a, b in zip(es1, perm1)), "Roundtrip mismatch (fixed betas)!"
    os.remove(tmp1)

    # Now test fresh beta fitting from scratch
    t2 = time.perf_counter()
    blob_fit, K2, perm2, info2 = encode_bfsga002(es, k=True, fixed_betas=None)
    dt_enc2 = time.perf_counter() - t2
    tmp2 = os.path.join(HERE, "_tmp_bfsga_fit.c5")
    open(tmp2, "wb").write(blob_fit)
    es2 = read_container_bfsga002(tmp2)
    assert len(es2) == len(perm2) and all(a.same(b) for a, b in zip(es2, perm2)), "Roundtrip mismatch (fitted betas)!"
    os.remove(tmp2)
    print(f"[BFSGA002 re-encode fitted betas] {len(blob_fit):,} B (vs ref={len(blob_fit)-len(ref_bytes):+,} B, readback=OK) in {dt_enc2:.2f}s | {info2}", flush=True)


if __name__ == "__main__":
    _self_test()
