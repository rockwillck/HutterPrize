#!/usr/bin/env python3
"""Fast zero-shot sweep of (mlp_prune, q3_frac) on full_enwik9_qat stratified val + stripped v6 entropy."""
import dataclasses
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from full_enwik9_qat import (  # noqa: E402
    apply_aligned_mlp_prune_,
    eval_hidden_cos,
    eval_stream_delta,
    get_strat_teacher_baseline,
)
import rx3a  # noqa: E402
from qrow_fisher_qat import (  # noqa: E402
    C40Dataset,
    apply_q3_frac_,
    evaluate_val,
    get_quantized_weight_modules,
    pooled_entropy_bytes,
    prepare_q3_row_candidates,
    restore_state_with_qrow_,
    snapshot_state_with_qrow,
)
from barrier_mlp_qat import prepare_mlp_prune_candidates  # noqa: E402


def stripped_pooled_entropy_bytes(qmods, dead_by_layer: dict[int, torch.Tensor]) -> float:
    """Exact pooled symbol entropy excluding dead MLP rows/cols (matching export_np2_v6 strip)."""
    pools = {
        1: torch.zeros(15, dtype=torch.float64),
        3: torch.zeros(15, dtype=torch.float64),
        7: torch.zeros(15, dtype=torch.float64),
    }
    n_pruned = sum(int(d.sum().item()) for d in dead_by_layer.values())
    with torch.no_grad():
        for wname, _, w, qmod in qmods:
            q = qmod(w.detach(), initialize_scales_steps=None, return_ints=True).cpu().to(torch.int32)
            qr = qmod.qrow.detach().cpu()
            if wname.startswith("blocks.") and wname.endswith(".mlp.up.weight") and dead_by_layer:
                l = int(wname.split(".")[1])
                alive = ~dead_by_layer[l]
                q = q[alive, :]
                qr = qr[alive]
            elif wname.startswith("blocks.") and wname.endswith(".mlp.down.weight") and dead_by_layer:
                l = int(wname.split(".")[1])
                alive = ~dead_by_layer[l]
                q = q[:, alive]
            for qm in (1, 3, 7):
                rm = qr == float(qm)
                if rm.any():
                    pools[qm] += torch.bincount(q[rm].reshape(-1) + 7, minlength=15).double()
    return pooled_entropy_bytes(pools) - 2.0 * n_pruned


def main() -> None:
    pkg_dir = os.path.join(os.path.dirname(HERE), "pkg_full")
    ds = C40Dataset(pkg_dir=pkg_dir)
    ev_raw = torch.linspace(5, ds.n_docs - 1, 256).round().long().tolist()
    val_docs_strat = list(dict.fromkeys(ev_raw))
    val_batches = ds.build_varlen_batches(val_docs_strat, max_tokens=4096, max_total_scored=262144)

    dev = torch.device("cuda")
    cfgj = json.load(open(os.path.join(HERE, "cfg_rocm_qat.json")))
    tbase = get_strat_teacher_baseline(cfgj, val_batches, dev, os.path.join(HERE, "teacher_strat_baseline_pkg_full.json"))
    bpb_t = tbase["bpb_teacher_strat"]
    print(f"Strat Teacher Baseline: {bpb_t:.5f} bpb", flush=True)

    teacher, _ = rx3a.build_model(cfgj, "qat", dev, main=False)
    rx3a.load_init(teacher, os.path.join(HERE, "roundtrip_out", "strict_fp32.tch"), strict=False, device=dev, main=False)
    rx3a.install_mixed(teacher, os.path.join(HERE, "roundtrip_out", "qrow.npz"), main=False)
    teacher.eval()
    teacher.cfg = dataclasses.replace(teacher.cfg, gradient_checkpointing=False)
    for b in teacher.blocks:
        b.cfg = teacher.cfg

    raw, _ = rx3a.build_model(cfgj, "qat", dev, main=False)
    rx3a.load_init(raw, os.path.join(HERE, "roundtrip_out", "strict_fp32.tch"), strict=False, device=dev, main=False)
    rx3a.install_mixed(raw, os.path.join(HERE, "roundtrip_out", "qrow.npz"), main=False)
    raw.eval()
    raw.cfg = dataclasses.replace(raw.cfg, gradient_checkpointing=False)
    for b in raw.blocks:
        b.cfg = raw.cfg

    qmods = get_quantized_weight_modules(raw)
    base_stripped_B = stripped_pooled_entropy_bytes(qmods, {})
    fisher_dict = torch.load(os.path.join(HERE, "fisher_full64.pt"), map_location="cpu", weights_only=True)
    m_info, m_costs, _, _ = prepare_mlp_prune_candidates(raw, qmods, fisher_dict, min_keep_per_layer=128)
    orig_clean = snapshot_state_with_qrow(qmods)

    print(f"\n{'mlp_prune':>9} {'q3':>6} {'pruned':>7} {'est_dc5':>10} {'strat_bpb':>10} {'dbpb':>9} {'cos_xn':>8} {'EST_S_STRAT':>12}")
    for mp in (0.00, 0.06, 0.08, 0.10, 0.12, 0.16):
        restore_state_with_qrow_(qmods, orig_clean)
        dead_by_layer, n_pruned, _, _ = apply_aligned_mlp_prune_(qmods, m_info, m_costs, mp, align=16)
        pruned_state = snapshot_state_with_qrow(qmods)
        r3_info, flat3, _ = prepare_q3_row_candidates(qmods, fisher_dict)
        if n_pruned > 0:
            new_scores = []
            for wname, _, _, _ in qmods:
                el = r3_info[wname]["elig"]
                if wname.startswith("blocks.") and wname.endswith(".mlp.up.weight"):
                    l = int(wname.split(".")[1])
                    el = el & (~dead_by_layer[l])
                    r3_info[wname]["elig"] = el
                if el.any():
                    new_scores.append(r3_info[wname]["row_score"][el])
            flat3 = torch.cat(new_scores)

        for q3 in (0.00, 0.30, 0.45, 0.55):
            if q3 > 0.0:
                apply_q3_frac_(qmods, pruned_state, r3_info, flat3, q3)
            else:
                restore_state_with_qrow_(qmods, pruned_state)
            est_dc5 = stripped_pooled_entropy_bytes(qmods, dead_by_layer) - base_stripped_B
            _, bpb, _ = evaluate_val(raw, val_batches, dev)
            hc = eval_hidden_cos(raw, teacher, val_batches[:4], dev)
            dbpb = bpb - bpb_t
            _, s_est = eval_stream_delta(est_dc5, dbpb)
            print(
                f"{mp:9.2f} {q3:6.2f} {n_pruned:7,d} {est_dc5:+10,.0f} {bpb:10.5f} {dbpb:+9.5f} {hc['cos_xn']:8.5f} {s_est:+12,.0f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
