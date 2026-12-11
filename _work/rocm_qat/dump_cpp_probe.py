#!/usr/bin/env python3
"""Dump 8 front BedFullDataset docs [18.93M..35M] for standalone C++ TransformerOpt vs Python check."""
import gc
import json
import os
import struct
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.dirname(HERE)
TRAIN_TF = os.path.join(WORK, "cmix-neif-src", "training", "tf")
for p in (
    HERE,
    os.path.join(HERE, "fla_shim"),
    os.path.join(TRAIN_TF, "tree_upstream"),
    os.path.join(TRAIN_TF, "tree_overlay"),
    os.path.join(TRAIN_TF, "2_package"),
    os.path.join(TRAIN_TF, "3_train"),
    os.path.join(TRAIN_TF, "3_train", "tree"),
    os.path.join(TRAIN_TF, "3_train", "export"),
    os.path.join(TRAIN_TF, "3_train", "export", "export4"),
    os.path.join(TRAIN_TF, "3_train", "export", "np2"),
):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
os.environ.setdefault("TFT_GEOMETRY", "poc8m_w2048")
os.environ.setdefault("ZCTX_ARM", "pkd")
os.environ.setdefault("ZCTX_SEED", "20260901")
os.environ.setdefault("PK_LAST_X0ROW", "1")
os.environ.setdefault("PK_REDIRMERGE", "1")
os.environ.setdefault("PK_SLOT_DIM", "16")
os.environ["TFT_TREE"] = os.path.join(TRAIN_TF, "tree_overlay")

import dumpv2
import zpdump
import rx3a
import full_enwik9_qat_v3 as v3
from diag_c6_gap import find_front_docs, load_qat


def extract_trunc_doc(ds: v3.BedFullDataset, a: int, max_rows: int = 2048):
    r0 = int(ds.doc_row_starts[a])
    r1 = int(ds.doc_row_starts[a + 1])
    sub = np.array(ds.R[r0:r1], copy=True)
    f = dumpv2.felder(sub)
    L = r1 - r0
    dr = np.array([0, L], dtype=np.int64)
    ziel, ziel_tok, bewerte, _ = dumpv2.zielspalten(
        f, dr, ds.v, doc_ziel=np.array([0], dtype=np.int64), strom_tok=ds.stream_tok
    )
    valid_src = np.nonzero(sub["src"] >= 0)[0]
    if len(valid_src):
        bewerte[int(valid_src[-1])] = False
    prior_pos = dumpv2.priorziel(f, ziel)
    ps = np.where(prior_pos >= 1, prior_pos - 1, -1)
    valid = ps >= 0
    pm_idx = np.where(valid, ds.stream_to_ppmd[np.clip(ps, 0, ds.n_strom - 1)], 0)
    pri = np.array(ds.priors_mm[pm_idx], dtype=np.float16, copy=True)
    if not valid.all():
        pri[~valid] = ds.prior0
    eingabe = zpdump.packe(f["tok"], f["p1"], f["p2"], f["mb"], f["mc"], 2)

    Lu = min(L, max_rows)
    return {
        "L": Lu,
        "tok": np.asarray(f["tok"][:Lu], dtype=np.uint8),
        "p1": np.asarray(f["p1"][:Lu], dtype=np.int32),
        "p2": np.asarray(f["p2"][:Lu], dtype=np.int32),
        "mb": np.asarray(f["mb"][:Lu], dtype=np.int32),
        "mc": np.asarray(f["mc"][:Lu], dtype=np.int32),
        "y": np.asarray(ziel_tok[:Lu], dtype=np.uint8),
        "mask": np.asarray(bewerte[:Lu], dtype=np.uint8),
        "pri_f16": np.ascontiguousarray(pri[:Lu]),
        "eingabe": np.ascontiguousarray(eingabe[:Lu]),
    }


def main():
    dev = torch.device("cuda")
    cfgj = json.load(open(os.path.join(HERE, "cfg_rocm_qat.json")))
    ds = v3.BedFullDataset()
    front_docs = find_front_docs(ds, lo=18932807, hi=35000000, max_docs=128)
    chosen = front_docs[:8]

    out_dir = r"\\wsl.localhost\Ubuntu\tmp\tf1_probe"
    os.makedirs(out_dir, exist_ok=True)
    bin_path = os.path.join(out_dir, "docs.bin")

    docs = []
    tot_tok = 0
    tot_scored = 0
    with open(bin_path, "wb") as fp:
        fp.write(struct.pack("<i", len(chosen)))
        for a in chosen:
            d = extract_trunc_doc(ds, a, max_rows=2048)
            docs.append(d)
            L = d["L"]
            tot_tok += L
            tot_scored += int(d["mask"].sum())
            fp.write(struct.pack("<i", L))
            fp.write(d["tok"].tobytes())
            fp.write(d["p1"].tobytes())
            fp.write(d["p2"].tobytes())
            fp.write(d["mb"].tobytes())
            fp.write(d["mc"].tobytes())
            fp.write(d["y"].tobytes())
            fp.write(d["mask"].tobytes())
            fp.write(d["pri_f16"].view(np.uint16).tobytes())

    print(f"[dump] Wrote {len(docs)} docs ({tot_tok:,} rows, {tot_scored:,} scored) -> {bin_path}", flush=True)

    # Build exact per-doc varlen batches (1 doc per batch so cu_seqlens is exact per-doc reset)
    batches = []
    for d in docs:
        L = d["L"]
        batches.append((
            torch.from_numpy(d["eingabe"])[None, :],
            torch.from_numpy(d["y"].astype(np.int64))[None, :],
            torch.from_numpy(d["mask"].astype(bool))[None, :],
            torch.from_numpy(d["pri_f16"])[None, :],
            torch.tensor([[0, L]], dtype=torch.int32),
        ))

    models = [
        ("shipped", os.path.join(HERE, "roundtrip_out", "strict_fp32.tch"), os.path.join(HERE, "roundtrip_out", "qrow.npz")),
        ("full_e3", os.path.join(HERE, "runs", "full_e3_gentle_q25_hid25_400", "step_400", "ckpt_strict.tch"), os.path.join(HERE, "runs", "full_e3_gentle_q25_hid25_400", "step_400", "qrow.npz")),
        ("v12_s1200", os.path.join(HERE, "runs", "v12_q3_55_cont_lr5e5", "step_1200", "ckpt_strict.tch"), os.path.join(HERE, "runs", "v12_q3_55_cont_lr5e5", "step_1200", "qrow.npz")),
        ("v12_s1800", os.path.join(HERE, "runs", "v12_q3_55_cont_lr5e5", "step_1800", "ckpt_strict.tch"), os.path.join(HERE, "runs", "v12_q3_55_cont_lr5e5", "step_1800", "qrow.npz")),
        ("v12_q4_s900", os.path.join(HERE, "runs", "v12_direct_q4_lr4e5", "step_900", "ckpt_strict.tch"), os.path.join(HERE, "runs", "v12_direct_q4_lr4e5", "step_900", "qrow.npz")),
    ]

    raw_teacher = load_qat(cfgj, models[0][1], models[0][2], dev)
    py_results = []
    for name, ckpt, qrow in models:
        raw = raw_teacher if name == "shipped" else load_qat(cfgj, ckpt, qrow, dev)
        _, bpb, _ = v3.evaluate_val(raw, batches, dev)
        h = v3.eval_hidden_cos(raw, raw_teacher, batches, dev)
        rec = {"name": name, "py_bpb": bpb, "py_cos_xn": h["cos_xn"], "py_mse_xn": h["mse_xn"]}
        py_results.append(rec)
        print(f"[PY] {name:11s} | py_bpb={bpb:.5f} | py_cos_xn={h['cos_xn']:.5f} | py_mse_xn={h['mse_xn']:.5f}", flush=True)
        if name != "shipped":
            del raw
            gc.collect()
            torch.cuda.empty_cache()

    json.dump(py_results, open(os.path.join(HERE, "cpp_probe_py.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
