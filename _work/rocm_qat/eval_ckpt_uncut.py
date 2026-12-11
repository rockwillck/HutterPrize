#!/usr/bin/env python3
"""Evaluate existing quantized .c6 checkpoints on true uncut UNCUT_64_STRAT & UNCUT_32_FRONT."""
import argparse
import json
import os
import sys
import time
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
):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ["TFT_TREE"] = os.path.join(TRAIN_TF, "tree_overlay")

import rx3a
import stateful_tf1 as stf
import full_enwik9_qat_v4 as v4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--item", action="append", required=True, help="name,ckpt_path,qrow_path,c6_path")
    ap.add_argument("--teacher-ckpt", default=os.path.join(HERE, "roundtrip_out", "strict_fp32.tch"))
    args = ap.parse_args()

    dev = torch.device("cuda")
    t0 = time.perf_counter()
    ds = v4.BedFullDataset(bed_dir=v4.BED_FULL_WSL)
    val_docs_strat = list(dict.fromkeys(np.linspace(5, ds.n_docs - 1, 64, dtype=int).tolist()))
    val_docs_front = v4.find_front_docs(ds)
    val_cache = stf.build_doc_cache(ds, val_docs_strat + val_docs_front)
    tbase = json.load(open(os.path.join(HERE, "teacher_uncut_baseline_v4.json")))
    bpb_t_strat = float(tbase["bpb_teacher_strat"])
    bpb_t_front = float(tbase["bpb_teacher_front"])
    cfgj = json.load(open(os.path.join(HERE, "cfg_rocm_qat.json")))

    print(f"[eval_uncut] Teacher strat={bpb_t_strat:.5f} | front={bpb_t_front:.5f} (loaded in {time.perf_counter()-t0:.1f}s)", flush=True)

    for spec in args.item:
        name, ckpt_path, qrow_path, c6_path = spec.split(",", 3)
        raw, _ = rx3a.build_model(cfgj, "qat", dev, main=False)
        rx3a.load_init(raw, args.teacher_ckpt, strict=False, device=dev, main=False)
        rx3a.load_init(raw, ckpt_path, strict=False, device=dev, main=False)
        rx3a.install_mixed(raw, qrow_path, main=False)
        stf.install_stateful_hooks(raw)
        raw.eval()

        _, bpb_s, _ = stf.evaluate_uncut_stateful(raw, ds, val_docs_strat, dev, chunk_len=2048, batch_size=8, doc_cache=val_cache)
        _, bpb_f, _ = stf.evaluate_uncut_stateful(raw, ds, val_docs_front, dev, chunk_len=2048, batch_size=8, doc_cache=val_cache)
        c6_bytes = os.path.getsize(c6_path)
        dc6 = c6_bytes - v4.SHIPPED_C5_BYTES
        dbpb_s = bpb_s - bpb_t_strat
        dbpb_f = bpb_f - bpb_t_front
        stream_s, est_s = v4.eval_uncut_s_delta(dc6, dbpb_s)
        print(
            f"  [{name:14s}] strat={bpb_s:.5f} ({dbpb_s:+.5f}, stream={stream_s:+,.0f} B) | "
            f"front={bpb_f:.5f} ({dbpb_f:+.5f}) | c6={c6_bytes:,} B ({dc6:+,} B, 2x={2*dc6:+,} B) | "
            f"EST_S_UNCUT = {est_s:+,.0f} B",
            flush=True,
        )
        del raw
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
