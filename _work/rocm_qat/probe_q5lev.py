#!/usr/bin/env python3
"""Probe 5-level symmetric quantization (qrow=2, [-2..2]) mixed with q3 and q4 on 32 uncut docs."""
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
    _prepare_q_row_candidates,
    pooled_entropy_bytes,
    prepare_q3_row_candidates,
    restore_state_with_qrow_,
    snapshot_state_with_qrow,
)

CONFIGS = [
    (0.15, 0.75),
    (0.25, 0.65),
    (0.50, 0.40),
    (0.70, 0.25),
    (0.90, 0.08),
]


def apply_q5_q3_frac_(qmods, orig_state, row_info_q3, flat_q3, row_info_q5, flat_q5, q5_frac: float, q3_frac: float):
    """Select disjoint q5 (5-level, qrow=2) and q3 (7-level, qrow=3) rows by Fisher error."""
    restore_state_with_qrow_(qmods, orig_state)
    n_elig = int(flat_q3.numel())
    thresh_q5 = float(torch.quantile(flat_q5, min(q5_frac, 0.9999)).item()) if q5_frac > 0.0 else -1.0

    sel5_map = {}
    rem_scores_list = []
    for wname, _, _, _ in qmods:
        r5 = row_info_q5[wname]
        r3 = row_info_q3[wname]
        sel5 = r5["elig"] & (r5["row_score"] <= thresh_q5)
        sel5_map[wname] = sel5
        rem = r3["elig"] & (~sel5)
        if rem.any():
            rem_scores_list.append(r3["row_score"][rem])

    rem_scores = torch.cat(rem_scores_list) if rem_scores_list else torch.empty(0, dtype=torch.float32)
    target_q3 = min(int(round(q3_frac * n_elig)), int(rem_scores.numel())) if q3_frac > 0.0 else 0
    if target_q3 <= 0 or rem_scores.numel() == 0:
        thresh_q3 = -1.0
    elif target_q3 >= int(rem_scores.numel()):
        thresh_q3 = float("inf")
    else:
        thresh_q3 = float(torch.quantile(rem_scores, min(float(target_q3) / float(rem_scores.numel()), 0.999999)).item())

    pools = {
        1: torch.zeros(15, dtype=torch.float64),
        2: torch.zeros(15, dtype=torch.float64),
        3: torch.zeros(15, dtype=torch.float64),
        7: torch.zeros(15, dtype=torch.float64),
    }
    q5_rows = q3_rows = q5_weights = q3_weights = tot_weights = 0
    with torch.no_grad():
        for wname, _, w, qmod in qmods:
            r5 = row_info_q5[wname]
            r3 = row_info_q3[wname]
            sel5 = sel5_map[wname]
            sel3 = r3["elig"] & (~sel5) & (r3["row_score"] <= thresh_q3)
            new_qrow = r3["qrow_orig"].clone()
            new_qrow[sel5] = 2.0
            new_qrow[sel3] = 3.0

            qmod.qrow.data.copy_(new_qrow.to(qmod.qrow.dtype).to(qmod.qrow.device))
            if sel5.any() or sel3.any():
                s5_dev = r5["s_opt"].to(qmod.scale.dtype).to(qmod.scale.device)
                s3_dev = r3["s_opt"].to(qmod.scale.dtype).to(qmod.scale.device)
                sel5_dev = sel5.to(qmod.scale.device)
                sel3_dev = sel3.to(qmod.scale.device)
                s_new = torch.where(sel5_dev.view_as(qmod.scale.data), s5_dev, qmod.scale.data)
                s_new = torch.where(sel3_dev.view_as(qmod.scale.data), s3_dev, s_new)
                qmod.scale.data.copy_(s_new)

                w5_dev = r5["q5"].float().to(w.device) * s5_dev.float().view(-1, 1)
                w3_dev = r3["q3"].float().to(w.device) * s3_dev.float().view(-1, 1)
                w_new = torch.where(sel5_dev.view(-1, 1), w5_dev.to(w.dtype), w.data)
                w_new = torch.where(sel3_dev.view(-1, 1), w3_dev.to(w.dtype), w_new)
                w.data.copy_(w_new)

            q_eff = torch.where(sel5.unsqueeze(1), r5["q5"], torch.where(sel3.unsqueeze(1), r3["q3"], r3["q7"]))
            for qm in (1, 2, 3, 7):
                rm = (new_qrow == float(qm))
                if rm.any():
                    pools[qm] += torch.bincount(q_eff[rm].reshape(-1) + 7, minlength=15).double()

            c5 = int(sel5.sum().item())
            c3 = int(sel3.sum().item())
            q5_rows += c5
            q3_rows += c3
            q5_weights += c5 * r3["cols"]
            q3_weights += c3 * r3["cols"]
            tot_weights += w.numel()

    est_ent_B = pooled_entropy_bytes(pools)
    return est_ent_B, q5_rows, q3_rows, 100.0 * q5_weights / max(tot_weights, 1), 100.0 * q3_weights / max(tot_weights, 1)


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
        print(f"[probe_q5lev] Loaded Teacher 32-doc baseline: {bpb_t32:.5f} (setup {time.perf_counter()-t0:.1f}s)", flush=True)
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

    raw, _ = rx3a.build_model(cfgj, "qat", dev, main=False)
    rx3a.load_init(raw, os.path.join(HERE, "roundtrip_out", "strict_fp32.tch"), strict=False, device=dev, main=False)
    rx3a.install_mixed(raw, os.path.join(HERE, "roundtrip_out", "qrow.npz"), main=False)
    stf.install_stateful_hooks(raw)
    raw.eval()

    qmods = get_quantized_weight_modules(raw)
    orig_state = snapshot_state_with_qrow(qmods)
    row_info_q3, flat_q3, base_ent_B = prepare_q3_row_candidates(qmods, fisher_dict)
    row_info_q5, flat_q5, _ = _prepare_q_row_candidates(
        qmods,
        fisher_dict,
        qmax=2,
        mult=torch.linspace(2.0, 4.2, 23, dtype=torch.float32),
        qkey="q5",
        exclude_substrs=("unembedding",),
    )

    out_root = os.path.join(HERE, "runs", "probe_q5lev")
    os.makedirs(out_root, exist_ok=True)
    results = []

    for q5_frac, q3_frac in CONFIGS:
        tag = f"q5_{int(round(q5_frac * 100)):02d}_q3_{int(round(q3_frac * 100)):02d}"
        tag_dir = os.path.join(out_root, tag)
        c6_path = os.path.join(tag_dir, f"{tag}.c6")

        est_ent_B, q5_r, q3_r, q5_w, q3_w = apply_q5_q3_frac_(
            qmods, orig_state, row_info_q3, flat_q3, row_info_q5, flat_q5, q5_frac, q3_frac
        )
        _, bpb_s, _ = stf.evaluate_uncut_stateful(
            raw, ds, val_docs_32, dev, chunk_len=2048, batch_size=8, doc_cache=val_cache
        )
        einfo = np2_v6.export_np2_v6(raw, tag_dir, c6_path)
        c6_bytes = int(einfo["c6_bytes"])
        dc6 = c6_bytes - v4.SHIPPED_C5_BYTES
        dbpb = bpb_s - bpb_t32
        stream_s, est_s_v6 = v4.eval_uncut_s_delta(dc6, dbpb)

        est_v7_bytes = int(round(est_ent_B)) + 71300
        dc7 = est_v7_bytes - v4.SHIPPED_C5_BYTES
        _, est_s_v7 = v4.eval_uncut_s_delta(dc7, dbpb)

        rec = {
            "tag": tag,
            "q5_frac": q5_frac,
            "q3_frac": q3_frac,
            "q5_rows": q5_r,
            "q3_rows": q3_r,
            "q5_weight_pct": q5_w,
            "q3_weight_pct": q3_w,
            "pooled_ent_B": est_ent_B,
            "est_ent_delta_B": est_ent_B - base_ent_B,
            "bpb_strat_32": bpb_s,
            "delta_bpb": dbpb,
            "stream_delta_B": stream_s,
            "c6_bytes": c6_bytes,
            "delta_c6_B": dc6,
            "two_x_dc6_B": 2 * dc6,
            "EST_S_v6_ZS": est_s_v6,
            "est_v7_bytes": est_v7_bytes,
            "delta_c7_B": dc7,
            "two_x_dc7_B": 2 * dc7,
            "EST_S_v7_ZS": est_s_v7,
        }
        results.append(rec)
        print(
            f"  [{tag}] q5={q5_w:4.1f}% q3={q3_w:4.1f}% | bpb={bpb_s:.5f} ({dbpb:+.5f}, stream={stream_s:+,.0f} B) | "
            f"v6 c6={c6_bytes:,} B ({dc6:+,} B, 2x={2*dc6:+,} B) EST_S_v6={est_s_v6:+,.0f} B | "
            f"v7~={est_v7_bytes:,} B ({dc7:+,} B, 2x={2*dc7:+,} B) EST_S_v7={est_s_v7:+,.0f} B",
            flush=True,
        )

    res_path = os.path.join(out_root, "results.json")
    json.dump({"bpb_teacher_32": bpb_t32, "results": results}, open(res_path, "w"), indent=1)
    print(f"[probe_q5lev] Wrote {res_path}", flush=True)


if __name__ == "__main__":
    main()
