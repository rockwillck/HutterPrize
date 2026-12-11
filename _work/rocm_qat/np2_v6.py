#!/usr/bin/env python3
"""Mixed-alphabet NP2 v6 (FX2TFWP6, ENC_INT4Q) container encoder, decoder, and QAT exporter.

Matches C++ layout in `src/tf1/weights_io_compressed.cpp` and `training/tf/3_train/export/np2/tf1_np_codec.cpp`:
  - Per-row tightest alphabet alpha in {0: q4 [-7..7], 1: q3 [-3..3], 2: q2 [-1..1]}
  - Adaptive 1-bit counting trees qa0[prev], qa1[prev] (limit CNT_LIMIT_QALPHA = 1023)
  - Separate 24 width-context trees for q4 (4-bit), q3 (3-bit cint4q7), q2 (2-bit cint4q3)
  - Width statistics track |q| scaled to 15-level units: kU7=(0,2,5,7,9), kU3=(0,7,14)
"""
import hashlib
import json
import os
import struct
import subprocess
import sys

import numpy as np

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

import np2_container as np2c  # noqa: E402
import weights_compress_v3 as wc  # noqa: E402

MAGIC_NP_V6 = b"FX2TFWN6"
MAGIC_NP2_V6 = b"FX2TFWP6"
ENC_INT4Q = 9
CNT_LIMIT_QALPHA = 1023

kU7 = (0, 2, 5, 7, 9)
kU3 = (0, 7, 14)


def new_state_v6() -> tuple:
    models = wc._ModelsV3(v4=True, v5=True)
    _reset_q4_models(models)
    return wc.BinEncoder(), models, wc._Template()


def _reset_q4_models(models) -> None:
    models.qa0 = [wc._count_tree(1) for _ in range(3)]
    models.qa1 = [wc._count_tree(1) for _ in range(3)]
    models.cint4q7 = [wc._count_tree(3) for _ in range(wc.W_NB)]
    models.cint4q3 = [wc._count_tree(2) for _ in range(wc.W_NB)]


def reset_for_b_v6(models, np2: bool) -> None:
    np2c.reset_for_b(models, np2)
    _reset_q4_models(models)


def encodings_v6(es: list, k: bool = True) -> list[int]:
    """Same encoding selection as v5, upgrading ENC_INT4W -> ENC_INT4Q when >=16 rows have 0 < max|row| <= 3."""
    base = np2c.encodings(es, k)
    out = []
    for e, enc in zip(es, base):
        if enc == wc.ENC_INT4W:
            q2 = e.m2().astype(np.int32)
            row_max = np.abs(q2).max(axis=1)
            coarse = int(((row_max > 0) & (row_max <= 3)).sum())
            if coarse >= 16:
                enc = ENC_INT4Q
        out.append(enc)
    return out


def code_values_v6(enc, models, e: np2c.Ent, encoding: int, cn: str) -> None:
    if encoding != ENC_INT4Q:
        np2c.code_values(enc, models, e, encoding, cn)
        return
    encode_ctree = enc.encode_ctree
    t4 = models.int4w
    t7 = models.cint4q7
    t3 = models.cint4q3
    q2 = e.a.astype(np.int32).reshape(e.rows(), -1)
    cs = [0] * q2.shape[1]
    n = T = N = 0
    prev = 0
    for row in q2:
        zero = 0 if row.any() else 1
        encode_ctree(models.zrow, 1, zero, wc.CNT_LIMIT_ZROW)
        if zero:
            continue
        mx = int(np.abs(row).max())
        alpha = 0 if mx > 3 else (1 if mx > 1 else 2)
        encode_ctree(models.qa0[prev], 1, 1 if alpha != 0 else 0, CNT_LIMIT_QALPHA)
        if alpha:
            encode_ctree(models.qa1[prev], 1, alpha - 1, CNT_LIMIT_QALPHA)
        prev = alpha
        rs = 0
        for j, v in enumerate(row.tolist()):
            b = wc._width_bucket(T, N, rs, j, cs[j], n)
            if alpha == 0:
                encode_ctree(t4[b], 4, v + 7, wc.CNT_LIMIT_INT4W)
                a = v if v >= 0 else -v
            elif alpha == 1:
                encode_ctree(t7[b], 3, v + 3, wc.CNT_LIMIT_INT4W)
                a = kU7[v if v >= 0 else -v]
            else:
                encode_ctree(t3[b], 2, v + 1, wc.CNT_LIMIT_INT4W)
                a = kU3[v if v >= 0 else -v]
            rs += a
            cs[j] += a
            T += a
            N += 1
        n += 1


def decode_tensor_v6(dec, models, tmpl, known: dict) -> tuple:
    """Decode one tensor of a v5 or v6 NP/NP2 stream; returns (Ent, enc_byte)."""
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

    def get_hdr() -> list:
        hdr = [get_meta(), get_meta()]
        hdr += [get_meta() for _ in range(4 * hdr[1] + 1)]
        return hdr

    if dec.decode_ctree(models.tname, 1, wc.CNT_LIMIT_TMPL):
        cn = tmpl.predicted()
        if cn is None:
            np2c.die("template name without a predecessor")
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
    encoding = enc_byte & ~np2c.FLAG_MASK
    dtype = np.dtype(wc._DTYPE_TO_NUMPY[code])

    if encoding in (wc.ENC_INT4W, ENC_INT4Q):
        decode_ctree = dec.decode_ctree
        rows = shape[0] if ndim > 1 else 1
        cols = count // rows if rows else 0
        q2 = np.zeros((rows, cols), dtype=np.int8)
        cs = [0] * cols
        n = T = N = 0
        prev = 0
        t4 = models.int4w
        t7 = models.cint4q7
        t3 = models.cint4q3
        for r in range(rows):
            if decode_ctree(models.zrow, 1, wc.CNT_LIMIT_ZROW):
                continue
            alpha = 0
            if encoding == ENC_INT4Q:
                if decode_ctree(models.qa0[prev], 1, CNT_LIMIT_QALPHA):
                    alpha = 1 + decode_ctree(models.qa1[prev], 1, CNT_LIMIT_QALPHA)
                prev = alpha
            rs = 0
            rowv = [0] * cols
            for j in range(cols):
                b = wc._width_bucket(T, N, rs, j, cs[j], n)
                if alpha == 0:
                    v = decode_ctree(t4[b], 4, wc.CNT_LIMIT_INT4W) - 7
                    a = v if v >= 0 else -v
                elif alpha == 1:
                    v = decode_ctree(t7[b], 3, wc.CNT_LIMIT_INT4W) - 3
                    a = kU7[v if v >= 0 else -v]
                else:
                    v = decode_ctree(t3[b], 2, wc.CNT_LIMIT_INT4W) - 1
                    a = kU3[v if v >= 0 else -v]
                rowv[j] = v
                rs += a
                cs[j] += a
                T += a
                N += 1
            q2[r] = rowv
            n += 1
        array = q2.reshape(shape)
    elif encoding in (wc.ENC_F32HI, wc.ENC_F32HC):
        vals = np.empty(count, dtype=np.uint32)
        if encoding == wc.ENC_F32HC:
            s = models.f32hc_set(cn)
            cols = count // (shape[0] if ndim > 1 else 1)
            last = wc.F32HC_COLS - 1
        for i in range(count):
            if encoding == wc.ENC_F32HC:
                j = i % cols
                hi = dec.decode_ctree(s[j if j < last else last], 8, wc.CNT_LIMIT_F32HC)
            else:
                hi = dec.decode_tree(models.f32_hi, 8)
            lo = dec.decode_tree(models.f32_lo_tree(hi), 8)
            vals[i] = ((hi << 8) | lo) << 16
        array = vals.view(np.float32).reshape(shape)
    elif encoding == wc.ENC_BF16C:
        s = models.bf16c_set(cn)
        vals = np.empty(count, dtype=np.uint16)
        for i in range(count):
            hi = dec.decode_tree(s[0], 8)
            vals[i] = (hi << 8) | dec.decode_tree(models.bf16c_lo_tree(s, hi), 8)
        array = vals.reshape(shape)
    elif encoding == wc.ENC_BF16:
        vals = np.empty(count, dtype=np.uint16)
        for i in range(count):
            hi = dec.decode_tree(models.bf16_hi, 8)
            vals[i] = (hi << 8) | dec.decode_tree(models.bf16_lo_tree(hi), 8)
        array = vals.reshape(shape)
    elif encoding == wc.ENC_PLANE4:
        raw = bytes(
            dec.decode_ctree(models.cplane[i & 3], 8, wc.CNT_LIMIT_PLANE01)
            if (i & 3) < 2
            else dec.decode_tree(models.plane[i & 3], 8)
            for i in range(count * 4)
        )
        array = np.frombuffer(raw, dtype=dtype).reshape(shape)
    elif encoding in (wc.ENC_ROPE_SIN, wc.ENC_ROPE_COS):
        _, inv = known["rope.inv_freq"]
        array = wc.cuda_rope_table(inv, shape[0], cos=encoding == wc.ENC_ROPE_COS)
    elif encoding == wc.ENC_RAW:
        raw = bytes(dec.decode_tree(models.raw, 8) for _ in range(count * dtype.itemsize))
        array = np.frombuffer(raw, dtype=dtype).reshape(shape)
    else:
        np2c.die("encoding %d of %s is not a v5/v6 encoding" % (encoding, name))
    known[name] = (code, array)
    return np2c.Ent(name, code, array), enc_byte


def encode_np_v6(es: list, k: bool, gs: list, np2: bool = True) -> tuple:
    es = [np2c.Ent(e.name, e.code, e.a) for e in es]
    inA = [False] * len(es)
    keyflag = [0] * len(es)
    for g in gs:
        for v in (g.rows_at, g.elem_at, g.cols_at):
            for t, _ in v:
                inA[t] = True
                if not np2 and es[t].code == wc.DTYPE_FLOAT32:
                    np2c.die("group %s moves the f32 tensor %s: format NP2 only" % (g.name, es[t].name))
        inA[g.key] = True
        if g.flag not in (np2c.FLAG_ALL, np2c.FLAG_BLOCKS) and not (np2 and g.flag == np2c.FLAG_FIRST):
            np2c.die("group %s: key flag 0x%02x" % (g.name, g.flag))
        if keyflag[g.key] and keyflag[g.key] != g.flag:
            np2c.die("tensor %s: two key flags" % es[g.key].name)
        keyflag[g.key] = g.flag

    enc = encodings_v6(es, k)
    last = max(i for i in range(len(es)) if inA[i])
    ia = list(range(last + 1))
    ib = list(range(last + 1, len(es)))

    scratch, models, tmpl = new_state_v6()
    for i in ia:
        cn = np2c.code_head(scratch, models, tmpl, es[i], enc[i] | keyflag[i])
        code_values_v6(scratch, models, es[i], enc[i], cn)
    reset_for_b_v6(models, np2)
    eb = wc.BinEncoder()
    for i in ib:
        cn = np2c.code_head(eb, models, tmpl, es[i], enc[i])
        code_values_v6(eb, models, es[i], enc[i], cn)
    B = eb.finish()

    K = np2c.capacity_bytes(gs)
    if len(B) < K + 2:
        np2c.die("stream B too short for K")
    if B[0] != 0:
        np2c.die("stream B does not start with the zero cache byte")

    X = int.from_bytes(B[1 : 1 + K], "little")
    digs = [[0] * g.n for g in gs]
    for gi in range(len(gs) - 1, -1, -1):
        n = gs[gi].n
        for j in range(n - 1, -1, -1):
            X, digs[gi][j] = divmod(X, n - j)
    if X:
        np2c.die("carried number does not fit")

    for gi, g in enumerate(gs):
        kr = np2c.key_rows(es, g.key, g.r0, g.n)
        idx = sorted(range(g.n), key=lambda x: kr[x])
        for j in range(1, g.n):
            if kr[idx[j - 1]] == kr[idx[j]]:
                np2c.die("group %s: two equal key rows, the order is not readable" % g.name)
        perm = [idx.pop(d) for d in digs[gi]]
        np2c.apply_perm(es, g, perm)

    ea, models, tmpl = new_state_v6()
    for i in ia:
        cn = np2c.code_head(ea, models, tmpl, es[i], enc[i] | keyflag[i])
        code_values_v6(ea, models, es[i], enc[i], cn)
    A = ea.finish()
    if A[0] != 0:
        np2c.die("stream A does not start with the zero cache byte")
    magic = MAGIC_NP2_V6 if np2 else MAGIC_NP_V6
    out = magic + struct.pack("<4I", len(es), len(ia), len(A) - 1, K)
    return out + A[1:] + B[1 + K :], K, es


def read_container_v6(path: str) -> list:
    data = open(path, "rb").read()
    magic = data[:8]
    if magic == wc.MAGIC_V5:
        return np2c.ents_of(wc.read_tensor_file_v3(path))
    if magic in (np2c.MAGIC_NP, np2c.MAGIC_NP2):
        return np2c.read_container(path)
    if magic not in (MAGIC_NP_V6, MAGIC_NP2_V6):
        np2c.die("%s: magic %r is not v5/v6 or NP/NP2" % (path, magic))
    np2 = magic == MAGIC_NP2_V6
    n, nA, lenA, K = struct.unpack("<4I", data[8:24])
    A = b"\0" + data[24 : 24 + lenA]
    tail = data[24 + lenA :]
    dec = wc.BinDecoder(A)
    models = wc._ModelsV3(v4=True, v5=True)
    _reset_q4_models(models)
    tmpl = wc._Template()
    known = {}
    es = []
    x = 0
    for _ in range(nA):
        e, enc_byte = decode_tensor_v6(dec, models, tmpl, known)
        es.append(e)
        flag = enc_byte & np2c.FLAG_MASK
        if not flag:
            continue
        if flag == np2c.FLAG_ALL:
            blocks = [(0, e.rows())]
        elif flag == np2c.FLAG_BLOCKS:
            blocks = [(r0, 64) for r0 in range(0, e.rows(), 64)]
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
        np2c.die("carried number longer than K = %d B" % K)
    reset_for_b_v6(models, np2)
    dec = wc.BinDecoder(b"\0" + x.to_bytes(K, "little") + tail)
    for _ in range(n - nA):
        es.append(decode_tensor_v6(dec, models, tmpl, known)[0])
    return es


def convert_v5_to_v6(in_v5_path: str, out_v6_path: str) -> dict:
    es = read_container_v6(in_v5_path)
    gs = np2c.np_groups(es, True, True)
    blob, K, perm = encode_np_v6(es, True, gs, True)
    os.makedirs(os.path.dirname(os.path.abspath(out_v6_path)), exist_ok=True)
    with open(out_v6_path, "wb") as f:
        f.write(blob)
    back = read_container_v6(out_v6_path)
    same = len(back) == len(perm) and all(b.same(p) for b, p in zip(back, perm))
    assert same, "NP2 v6 conversion readback mismatch!"
    in_bytes = os.path.getsize(in_v5_path)
    return {
        "in_bytes": in_bytes,
        "out_bytes": len(blob),
        "delta_bytes": len(blob) - in_bytes,
        "K_bytes": K,
        "readback": True,
        "sha256": hashlib.sha256(blob).hexdigest(),
    }


def export_np2_v6(raw, tag_dir: str, out_v6_path: str) -> dict:
    """Export strict checkpoint -> export_v3_ar -> wpack2_bf16 -> RoPE-strip + dead-MLP-prune + NP2 v6 pack."""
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
    blob, K, perm = encode_np_v6(es, True, gs, True)
    with open(out_v6_path, "wb") as f:
        f.write(blob)
    back = read_container_v6(out_v6_path)
    same = len(back) == len(perm) and all(b.same(p) for b, p in zip(back, perm))
    assert same, "NP2 v6 round-trip readback mismatch!"
    return {
        "c5_bytes": len(blob),
        "c6_bytes": len(blob),
        "K_bytes": K,
        "dead_kda": nd,
        "zeroed_attn": len(zero_rep),
        "pruned_mlp_per_layer": pruned_counts,
        "pruned_mlp_total": sum(pruned_counts),
    }


def main() -> None:
    av = sys.argv[1:]
    if len(av) == 3 and av[0] == "convert":
        res = convert_v5_to_v6(av[1], av[2])
        print(
            f"Converted v5 -> v6: {res['in_bytes']:,} B -> {res['out_bytes']:,} B "
            f"(delta={res['delta_bytes']:+,} B, 2x={2*res['delta_bytes']:+,} B, K={res['K_bytes']} B, readback={res['readback']})"
        )
        return
    if len(av) == 2 and av[0] == "read":
        es = read_container_v6(av[1])
        print(f"{len(es)} tensors, sha256={np2c.tensors_sha(es)}")
        return
    print("Usage:\n  np2_v6.py convert <in.c5> <out.c6>\n  np2_v6.py read <container>")
    sys.exit(2)


if __name__ == "__main__":
    main()
