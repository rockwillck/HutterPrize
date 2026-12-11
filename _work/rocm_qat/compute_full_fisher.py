#!/usr/bin/env python3
"""Compute stratified full-enwik9 diagonal Fisher (fisher_full64.pt) across all 172,458 docs + zero-shot q3_frac sweep."""
import os
os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
os.environ.setdefault("TFT_GEOMETRY", "poc8m_w2048")
os.environ.setdefault("ZCTX_ARM", "pkd")
os.environ.setdefault("ZCTX_SEED", "20260901")
os.environ.setdefault("PK_LAST_X0ROW", "1")
os.environ.setdefault("PK_REDIRMERGE", "1")
os.environ.setdefault("PK_SLOT_DIM", "16")

import dataclasses
import json
import sys
import time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.dirname(HERE)
TRAIN_TF = os.path.join(WORK, "cmix-neif-src", "training", "tf")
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
from c40_data import C40Dataset
from batched_c1_qat import evaluate_val
from fisher_stepdown_qat import get_quantized_weight_modules
from full_enwik9_qat import StreamingChunkSampler, get_strat_teacher_baseline
from qrow_fisher_qat import apply_q3_frac_, prepare_q3_row_candidates, snapshot_state_with_qrow
from active_center_qat import eval_stream_delta


def main():
    dev = torch.device("cuda")
    t0 = time.perf_counter()
    pkg_dir = os.path.join(WORK, "pkg_full")
    ds = C40Dataset(pkg_dir=pkg_dir)

    ev_raw = np.linspace(5, ds.n_docs - 1, 256, dtype=int).tolist()
    val_docs_strat = list(dict.fromkeys(ev_raw))
    val_set = set(val_docs_strat)
    val_batches_strat = ds.build_varlen_batches(val_docs_strat, max_tokens=4096, max_total_scored=262144)

    # Stratified Fisher docs: docs 0..4 + 250 evenly spaced docs across the full 1B dataset (excluding val_set)
    cand_docs = [0, 1, 2, 3, 4] + [int(a) for a in np.linspace(5, ds.n_docs - 1, 256, dtype=int) if int(a) not in val_set]
    fisher_docs = list(dict.fromkeys(cand_docs))
    sampler = StreamingChunkSampler(ds, fisher_docs, seq_len=2048, seed=777)

    cfgj = json.load(open(os.path.join(HERE, "cfg_rocm_qat.json")))
    raw, _ = rx3a.build_model(cfgj, "qat", dev, main=False)
    rx3a.load_init(raw, os.path.join(HERE, "roundtrip_out", "strict_fp32.tch"), strict=False, device=dev, main=False)
    rx3a.install_mixed(raw, os.path.join(HERE, "roundtrip_out", "qrow.npz"), main=False)
    qmods = get_quantized_weight_modules(raw)

    cache_json = os.path.join(HERE, "teacher_strat_baseline_pkg_full.json")
    tbase = get_strat_teacher_baseline(cfgj, val_batches_strat, dev, cache_json, raw_teacher=raw)
    bpb_t = tbase["bpb_teacher_strat"]
    print(f"[Fisher] Strat Teacher Baseline ({tbase['tok_strat']:,} tok): {bpb_t:.5f} bpb", flush=True)

    out_pt = os.path.join(HERE, "fisher_full64.pt")
    if os.path.exists(out_pt):
        F_dict = torch.load(out_pt, map_location="cpu", weights_only=True)
        print(f"[Fisher] Loaded existing {out_pt} ({len(F_dict)} tensors)", flush=True)
    else:
        for p in raw.parameters():
            p.requires_grad_(True)
        raw.train()
        raw.cfg = dataclasses.replace(raw.cfg, gradient_checkpointing=False)
        for b in raw.blocks:
            b.cfg = raw.cfg

        F_dict = {wname: torch.zeros_like(w.data, dtype=torch.float32, device="cpu") for wname, _, w, _ in qmods}
        n_batches = 64
        batch_size = 8
        tok_sum = 0
        t_f = time.perf_counter()
        for bi in range(n_batches):
            xb, yb, mb, pb = sampler.next_batch(batch_size)
            xb, yb, mb, pb = xb.to(dev), yb.to(dev), mb.to(dev), pb.to(dev)
            raw.zero_grad(set_to_none=True)
            loss_sum = raw(input_tokens=xb, priors=pb, loss_mask=mb, output_tokens=yb, cumulative_sequence_lengths=None, override_window_size=None)
            nt = int(mb.sum())
            tok_sum += nt
            (loss_sum / max(nt, 1)).backward()
            for wname, _, w, _ in qmods:
                if w.grad is not None:
                    F_dict[wname].add_(w.grad.detach().float().square().cpu())
            if (bi + 1) % 16 == 0:
                print(f"  fisher batch {bi+1}/{n_batches} ({tok_sum:,} tok, {time.perf_counter()-t_f:.1f}s)", flush=True)
        for wname in F_dict:
            F_dict[wname].div_(n_batches)
        raw.zero_grad(set_to_none=True)
        torch.save(F_dict, out_pt)
        print(f"[Fisher] Saved {out_pt} ({tok_sum:,} tok in {time.perf_counter()-t_f:.1f}s)", flush=True)

    # Zero-shot q3_frac sweep on pkg_full strat_val
    raw.eval()
    orig_state = snapshot_state_with_qrow(qmods)
    row_info, flat_scores, base_ent_B = prepare_q3_row_candidates(qmods, F_dict)
    print("\n=== Full-enwik9 Zero-Shot q3_frac Sweep (strat_val) ===", flush=True)
    for frac in (0.35, 0.45, 0.55, 0.65):
        est_ent_B, q3_rows, q3_wpct, _ = apply_q3_frac_(qmods, orig_state, row_info, flat_scores, frac)
        dc5_est = est_ent_B - base_ent_B
        _, bpb_v, _ = evaluate_val(raw, val_batches_strat, dev)
        dbpb = bpb_v - bpb_t
        stream_est, s_est = eval_stream_delta(dc5_est, dbpb)
        print(
            f"  q3_frac={frac:.2f} (q3_rows={q3_rows:6,d}, {q3_wpct:5.1f}% w): est_inc_c5={dc5_est:+9,.0f} B (2x={2*dc5_est:+9,.0f} B) "
            f"| strat_delta={dbpb:+.5f} bpb (stream={stream_est:+9,.0f} B) => EST_S_STRAT={s_est:+10,.0f} B",
            flush=True,
        )
    print(f"Total time: {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
