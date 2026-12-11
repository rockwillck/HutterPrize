#!/usr/bin/env python3
"""Probe Fisher per-weight integer step-down on v22 (q3=75%) and q3=90% with exact NP2 v6 + 32-doc uncut eval."""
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
from active_center_qat import print_weight_hist  # noqa: E402
from fisher_stepdown_qat import (  # noqa: E402
    apply_stepdown_,
    get_quantized_weight_modules,
    prepare_stepdown_candidates,
)
from qrow_fisher_qat import (  # noqa: E402
    apply_q3_frac_,
    prepare_q3_row_candidates,
    snapshot_state_with_qrow,
)


def run_stepdown_sweep(tag_prefix, raw, qmods, info, flat_scores, bpb_t32, ds, val_docs_32, val_cache, dev, out_root, configs):
    out = []
    for frac, extra_pass in configs:
        tag = f"{tag_prefix}_sd{int(round(frac * 100)):02d}" + ("_x2" if extra_pass else "")
        tag_dir = os.path.join(out_root, tag)
        c6_path = os.path.join(tag_dir, f"{tag}.c6")

        thresh = float(torch.quantile(flat_scores, min(frac, 0.9999)).item()) if frac > 0.0 else -1.0
        new_ent_B, _, stepped_cnt = apply_stepdown_(raw, qmods, info, thresh, extra_pass=extra_pass)
        hist = print_weight_hist(qmods, tag)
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
            "frac": frac,
            "extra_pass": extra_pass,
            "stepped_cnt": stepped_cnt,
            "z_pct": hist["z_pct"],
            "est_ent_B": new_ent_B,
            "bpb_strat_32": bpb_s,
            "delta_bpb": dbpb,
            "stream_delta_B": stream_s,
            "c6_bytes": c6_bytes,
            "delta_c6_B": dc6,
            "two_x_dc6_B": 2 * dc6,
            "EST_S_ZS": est_s,
        }
        out.append(rec)
        print(
            f"  [{tag:18s}] z={hist['z_pct']:5.2f}% | bpb={bpb_s:.5f} ({dbpb:+.5f}, stream={stream_s:+,.0f} B) | "
            f"c6={c6_bytes:,} B ({dc6:+,} B, 2x={2*dc6:+,} B) | EST_S_ZS={est_s:+,.0f} B",
            flush=True,
        )
    return out


def main():
    dev = torch.device("cuda")
    t0 = time.perf_counter()
    ds = v4.BedFullDataset(bed_dir=v4.BED_FULL_WSL)
    val_docs_32 = list(dict.fromkeys(np.linspace(5, ds.n_docs - 1, 32, dtype=int).tolist()))
    val_cache = stf.build_doc_cache(ds, val_docs_32)
    cfgj = json.load(open(os.path.join(HERE, "cfg_rocm_qat.json")))
    fisher_dict = torch.load(os.path.join(HERE, "fisher_shuf48.pt"), map_location="cpu", weights_only=True)

    frontier_json = os.path.join(HERE, "runs", "probe_q2q3_frontier", "results.json")
    if os.path.exists(frontier_json):
        bpb_t32 = float(json.load(open(frontier_json))["bpb_teacher_32"])
        print(f"[probe_sd] Loaded Teacher 32-doc baseline: {bpb_t32:.5f} (setup {time.perf_counter()-t0:.1f}s)", flush=True)
    else:
        raw_t, _ = rx3a.build_model(cfgj, "qat", dev, main=False)
        rx3a.load_init(raw_t, os.path.join(HERE, "roundtrip_out", "strict_fp32.tch"), strict=False, device=dev, main=False)
        rx3a.install_mixed(raw_t, os.path.join(HERE, "roundtrip_out", "qrow.npz"), main=False)
        stf.install_stateful_hooks(raw_t)
        raw_t.eval()
        _, bpb_t32, _ = stf.evaluate_uncut_stateful(
            raw_t, ds, val_docs_32, dev, chunk_len=2048, batch_size=8, doc_cache=val_cache
        )
        del raw_t
        torch.cuda.empty_cache()

    out_root = os.path.join(HERE, "runs", "probe_v22_stepdown")
    os.makedirs(out_root, exist_ok=True)
    all_results = []

    # Part A: v22_v21_tiny_anneal Fisher step-down
    print("\n=== Part A: v22_v21_tiny_anneal + Fisher step-down ===", flush=True)
    raw, _ = rx3a.build_model(cfgj, "qat", dev, main=False)
    rx3a.load_init(raw, os.path.join(HERE, "runs", "v22_v21_tiny_anneal", "best.tch"), strict=False, device=dev, main=False)
    rx3a.install_mixed(raw, os.path.join(HERE, "runs", "v22_v21_tiny_anneal", "step_400", "qrow.npz"), main=False)
    stf.install_stateful_hooks(raw)
    raw.eval()
    _, bpb_v22, _ = stf.evaluate_uncut_stateful(
        raw, ds, val_docs_32, dev, chunk_len=2048, batch_size=8, doc_cache=val_cache
    )
    print(f"  [v22 base on 32d] bpb={bpb_v22:.5f} ({bpb_v22-bpb_t32:+.5f})", flush=True)
    qmods = get_quantized_weight_modules(raw)
    info_a, flat_a, _, _ = prepare_stepdown_candidates(raw, qmods, fisher_dict)
    all_results.extend(
        run_stepdown_sweep(
            "v22", raw, qmods, info_a, flat_a, bpb_t32, ds, val_docs_32, val_cache, dev, out_root,
            [(0.10, False), (0.20, False), (0.30, False), (0.40, False), (0.55, False), (0.55, True)],
        )
    )
    del raw, info_a, flat_a, qmods
    torch.cuda.empty_cache()

    # Part B: strict_fp32 -> q3=90% + Fisher step-down
    print("\n=== Part B: strict_fp32 q3=90% + Fisher step-down ===", flush=True)
    raw, _ = rx3a.build_model(cfgj, "qat", dev, main=False)
    rx3a.load_init(raw, os.path.join(HERE, "roundtrip_out", "strict_fp32.tch"), strict=False, device=dev, main=False)
    rx3a.install_mixed(raw, os.path.join(HERE, "roundtrip_out", "qrow.npz"), main=False)
    stf.install_stateful_hooks(raw)
    raw.eval()
    qmods = get_quantized_weight_modules(raw)
    orig_state = snapshot_state_with_qrow(qmods)
    row_info_q3, flat_q3, _ = prepare_q3_row_candidates(qmods, fisher_dict)
    _, q3_r, q3_w, _ = apply_q3_frac_(qmods, orig_state, row_info_q3, flat_q3, 0.90)
    print(f"  Applied q3=0.90 -> q3_rows={q3_r:,} ({q3_w:.1f}%)", flush=True)
    info_b, flat_b, _, _ = prepare_stepdown_candidates(raw, qmods, fisher_dict)
    all_results.extend(
        run_stepdown_sweep(
            "q3_90", raw, qmods, info_b, flat_b, bpb_t32, ds, val_docs_32, val_cache, dev, out_root,
            [(0.25, False), (0.40, False)],
        )
    )

    res_path = os.path.join(out_root, "results.json")
    json.dump({"bpb_teacher_32": bpb_t32, "bpb_v22_32": bpb_v22, "results": all_results}, open(res_path, "w"), indent=1)
    print(f"[probe_sd] Wrote {res_path}", flush=True)


if __name__ == "__main__":
    main()
