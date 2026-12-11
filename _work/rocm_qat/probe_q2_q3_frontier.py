#!/usr/bin/env python3
"""Probe exact zero-shot Fisher (q2, q3) mixed-alphabet Pareto frontier with NP2 v6."""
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
    os.path.join(TRAIN_TF, "2_package"),
    os.path.join(TRAIN_TF, "3_train"),
    os.path.join(TRAIN_TF, "3_train", "tree"),
    os.path.join(TRAIN_TF, "3_train", "export"),
    os.path.join(TRAIN_TF, "3_train", "export", "export4"),
    os.path.join(TRAIN_TF, "3_train", "export", "np2"),
):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ["TFT_TREE"] = os.path.join(TRAIN_TF, "tree_overlay")

import rx3a  # noqa: E402
import np2_v6  # noqa: E402
import stateful_tf1 as stf  # noqa: E402
import full_enwik9_qat_v4 as v4  # noqa: E402
from fisher_stepdown_qat import get_quantized_weight_modules  # noqa: E402
from qrow_fisher_qat import (  # noqa: E402
    apply_q2_q3_frac_,
    prepare_q2_row_candidates,
    prepare_q3_row_candidates,
    snapshot_state_with_qrow,
)

CONFIGS = [
    (0.00, 0.75),
    (0.00, 0.90),
    (0.00, 0.98),
    (0.15, 0.75),
    (0.30, 0.60),
    (0.45, 0.45),
    (0.60, 0.35),
]


def main():
    dev = torch.device("cuda")
    t0 = time.perf_counter()
    ds = v4.BedFullDataset(bed_dir=v4.BED_FULL_WSL)
    val_docs_32 = list(dict.fromkeys(np.linspace(5, ds.n_docs - 1, 32, dtype=int).tolist()))
    val_cache = stf.build_doc_cache(ds, val_docs_32)
    cfgj = json.load(open(os.path.join(HERE, "cfg_rocm_qat.json")))
    fisher_dict = torch.load(os.path.join(HERE, "fisher_shuf48.pt"), map_location="cpu", weights_only=True)

    raw, _ = rx3a.build_model(cfgj, "qat", dev, main=False)
    rx3a.load_init(raw, os.path.join(HERE, "roundtrip_out", "strict_fp32.tch"), strict=False, device=dev, main=False)
    rx3a.install_mixed(raw, os.path.join(HERE, "roundtrip_out", "qrow.npz"), main=False)
    stf.install_stateful_hooks(raw)
    raw.eval()

    _, bpb_t32, tok_32 = stf.evaluate_uncut_stateful(
        raw, ds, val_docs_32, dev, chunk_len=2048, batch_size=8, doc_cache=val_cache
    )
    print(f"[probe_q2q3] Teacher baseline on {len(val_docs_32)} uncut docs ({tok_32:,} tok): {bpb_t32:.5f} ({time.perf_counter()-t0:.1f}s)", flush=True)

    qmods = get_quantized_weight_modules(raw)
    orig_state = snapshot_state_with_qrow(qmods)
    row_info_q3, flat_q3, base_ent_B = prepare_q3_row_candidates(qmods, fisher_dict)
    row_info_q2, flat_q2, _ = prepare_q2_row_candidates(qmods, fisher_dict)

    out_root = os.path.join(HERE, "runs", "probe_q2q3_frontier")
    os.makedirs(out_root, exist_ok=True)
    results = []

    for q2_frac, q3_frac in CONFIGS:
        tag = f"q2_{int(round(q2_frac*100)):02d}_q3_{int(round(q3_frac*100)):02d}"
        tag_dir = os.path.join(out_root, tag)
        c6_path = os.path.join(tag_dir, f"{tag}.c6")
        est_ent_B, q2_r, q3_r, q2_w, q3_w = apply_q2_q3_frac_(
            qmods, orig_state, row_info_q3, flat_q3, row_info_q2, flat_q2, q2_frac, q3_frac
        )
        _, bpb_s, _ = stf.evaluate_uncut_stateful(
            raw, ds, val_docs_32, dev, chunk_len=2048, batch_size=8, doc_cache=val_cache
        )
        einfo = np2_v6.export_np2_v6(raw, tag_dir, c6_path)
        c6_bytes = int(einfo["c6_bytes"])
        dc6 = c6_bytes - v4.SHIPPED_C5_BYTES
        dbpb = bpb_s - bpb_t32
        stream_s, est_s = v4.eval_uncut_s_delta(dc6, dbpb)
        rec = {
            "tag": tag,
            "q2_frac": q2_frac,
            "q3_frac": q3_frac,
            "q2_rows": q2_r,
            "q3_rows": q3_r,
            "q2_weight_pct": q2_w,
            "q3_weight_pct": q3_w,
            "est_ent_delta_B": est_ent_B - base_ent_B,
            "bpb_strat_32": bpb_s,
            "delta_bpb": dbpb,
            "stream_delta_B": stream_s,
            "c6_bytes": c6_bytes,
            "delta_c6_B": dc6,
            "two_x_dc6_B": 2 * dc6,
            "EST_S_UNCUT_zeroshot": est_s,
        }
        results.append(rec)
        print(
            f"  [{tag}] q2={q2_w:4.1f}% q3={q3_w:4.1f}% | bpb={bpb_s:.5f} ({dbpb:+.5f}, stream={stream_s:+,.0f} B) | "
            f"c6={c6_bytes:,} B ({dc6:+,} B, 2x={2*dc6:+,} B) | EST_S_ZS={est_s:+,.0f} B",
            flush=True,
        )

    res_path = os.path.join(out_root, "results.json")
    json.dump({"bpb_teacher_32": bpb_t32, "tok_32": tok_32, "results": results}, open(res_path, "w"), indent=1)
    print(f"[probe_q2q3] Wrote {res_path}", flush=True)


if __name__ == "__main__":
    main()
