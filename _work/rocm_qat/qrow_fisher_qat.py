#!/usr/bin/env python3
"""Fisher Mixed-Bit Allocation (qrow: 7 -> 3) + c1_rate_v2 + Teacher-KL QAT on Radeon 8060S."""
import os
os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
os.environ.setdefault("TFT_GEOMETRY", "poc8m_w2048")
os.environ.setdefault("ZCTX_ARM", "pkd")
os.environ.setdefault("ZCTX_SEED", "20260901")
os.environ.setdefault("PK_LAST_X0ROW", "1")
os.environ.setdefault("PK_REDIRMERGE", "1")
os.environ.setdefault("PK_SLOT_DIM", "16")

import argparse
import dataclasses
import json
import math
import sys
import time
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
    os.path.join(TRAIN_TF, "3_train", "export"),
    os.path.join(TRAIN_TF, "3_train", "export", "export4"),
    os.path.join(TRAIN_TF, "3_train", "export", "np2"),
):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ["TFT_TREE"] = os.path.join(TRAIN_TF, "tree_overlay")

import rx3a
import c1_rate_v2
from c40_data import C40Dataset
from batched_c1_qat import (
    SHIPPED_C5_BYTES,
    build_fixed_chunks,
    clamp_all_scales_,
    evaluate_val,
    export_np2,
)
from fisher_stepdown_qat import (
    build_zero_masks,
    compute_or_load_fisher,
    get_quantized_weight_modules,
    get_teacher_baselines,
)
from active_center_qat import (
    eval_stream_delta,
    print_weight_hist,
)


def snapshot_state_with_qrow(qmods):
    return {
        wname: (w.detach().clone(), qmod.scale.detach().clone(), qmod.qrow.detach().clone())
        for wname, _, w, qmod in qmods
    }


def restore_state_with_qrow_(qmods, orig_state):
    with torch.no_grad():
        for wname, _, w, qmod in qmods:
            ow, os_, oq = orig_state[wname]
            w.data.copy_(ow)
            qmod.scale.data.copy_(os_)
            qmod.qrow.data.copy_(oq)


def pooled_entropy_bytes(pool_counts: dict[int, torch.Tensor]) -> float:
    tot_bits = 0.0
    for qm, c in pool_counts.items():
        tot = float(c.sum().item())
        if tot <= 0:
            continue
        p = c / tot
        nz = p > 0
        h = -(p[nz] * torch.log2(p[nz])).sum()
        tot_bits += float(h.item()) * tot
    return tot_bits / 8.0


def _prepare_q_row_candidates(
    qmods,
    F,
    qmax: int,
    mult: torch.Tensor,
    qkey: str,
    exclude_substrs: tuple[str, ...] = ("unembedding",),
):
    """For every eligible qrow==7 row, search BF16 scales `mult * s_old` minimizing Fisher error for [-qmax, qmax]."""
    row_info = {}
    all_scores = []
    base_pools = {1: torch.zeros(15, dtype=torch.float64), 3: torch.zeros(15, dtype=torch.float64), 7: torch.zeros(15, dtype=torch.float64)}
    mult = mult.to(dtype=torch.float32)

    with torch.no_grad():
        for wname, _, w, qmod in qmods:
            s7_bf16 = qmod.scale.detach().to(torch.bfloat16).float().cpu()
            q7 = qmod(w.detach(), initialize_scales_steps=None, return_ints=True).cpu().to(torch.int32)
            qrow_cpu = qmod.qrow.detach().cpu()

            for qm in (1, 3, 7):
                rmask = (qrow_cpu == float(qm))
                if rmask.any():
                    base_pools[qm] += torch.bincount(q7[rmask].reshape(-1) + 7, minlength=15).double()

            R, C = q7.shape
            elig = (qrow_cpu == 7.0) & (s7_bf16.abs() >= 1e-5)
            if any(s in wname for s in exclude_substrs):
                elig.zero_()

            best_err = torch.full((R,), float("inf"), dtype=torch.float32)
            s_opt = s7_bf16.clone()
            q_opt = q7.clone()

            if elig.any():
                w7 = q7.float() * s7_bf16.view(-1, 1)
                F_mod = F[wname].float()
                for r0 in range(0, R, 256):
                    r1 = min(r0 + 256, R)
                    s_c = (s7_bf16[r0:r1, None] * mult[None, :]).to(torch.bfloat16).float()
                    s_c = torch.where(s_c >= 0, s_c.clamp_min(1e-5), s_c.clamp_max(-1e-5))
                    w_c = w7[r0:r1]
                    fc = F_mod[r0:r1]
                    q_cand = (w_c[:, None, :] / s_c[:, :, None]).round().clamp(-float(qmax), float(qmax))
                    diff_sq = (q_cand * s_c[:, :, None] - w_c[:, None, :]).square()
                    err = 0.5 * (fc[:, None, :] * diff_sq).sum(dim=-1)
                    bidx = err.argmin(dim=1)
                    ar = torch.arange(r1 - r0)
                    best_err[r0:r1] = err[ar, bidx]
                    s_opt[r0:r1] = s_c[ar, bidx]
                    q_opt[r0:r1] = q_cand[ar, bidx].to(torch.int32)

            row_score = best_err / float(C)
            if elig.any():
                all_scores.append(row_score[elig])

            row_info[wname] = {
                "q7": q7,
                qkey: q_opt,
                "s_opt": s_opt,
                "qrow_orig": qrow_cpu,
                "elig": elig,
                "row_score": row_score,
                "cols": C,
            }

    flat_scores = torch.cat(all_scores)
    base_ent_B = pooled_entropy_bytes(base_pools)
    print(
        f"[{qkey}_prep] Eligible q7 rows={flat_scores.numel():,}, base pooled entropy={base_ent_B:,.0f} B",
        flush=True,
    )
    return row_info, flat_scores, base_ent_B


def prepare_q3_row_candidates(qmods, F):
    """For every eligible qrow==7 row, search 17 BF16 scales in [1.6..2.8]*s_old minimizing Fisher error."""
    return _prepare_q_row_candidates(qmods, F, qmax=3, mult=torch.linspace(1.6, 2.8, 17, dtype=torch.float32), qkey="q3")


def prepare_q2_row_candidates(qmods, F):
    """For every eligible non-embedding/non-gate qrow==7 row, search 21 BF16 scales in [2.4..6.4]*s_old for [-1, 1]."""
    return _prepare_q_row_candidates(
        qmods,
        F,
        qmax=1,
        mult=torch.linspace(2.4, 6.4, 21, dtype=torch.float32),
        qkey="q2",
        exclude_substrs=("unembedding", "embedding", "forget_gate", "output_gate"),
    )


def apply_q3_frac_(qmods, orig_state, row_info, flat_scores, q3_frac: float):
    restore_state_with_qrow_(qmods, orig_state)
    thresh = float(torch.quantile(flat_scores, min(q3_frac, 0.9999)).item()) if q3_frac > 0 else -1.0

    pools = {1: torch.zeros(15, dtype=torch.float64), 3: torch.zeros(15, dtype=torch.float64), 7: torch.zeros(15, dtype=torch.float64)}
    q3_rows = 0
    q3_weights = 0
    tot_weights = 0
    with torch.no_grad():
        for wname, _, w, qmod in qmods:
            rec = row_info[wname]
            sel = rec["elig"] & (rec["row_score"] <= thresh)
            new_qrow = rec["qrow_orig"].clone()
            new_qrow[sel] = 3.0

            if sel.any():
                sel_dev = sel.to(qmod.qrow.device)
                qmod.qrow.data.copy_(new_qrow.to(qmod.qrow.dtype).to(qmod.qrow.device))
                s_new_dev = rec["s_opt"].to(qmod.scale.dtype).to(qmod.scale.device)
                qmod.scale.data.copy_(torch.where(sel_dev.view_as(qmod.scale.data), s_new_dev, qmod.scale.data))

            # Estimate pooled symbol entropy using q3 for selected rows and q7 for unchanged rows
            q_eff = torch.where(sel.unsqueeze(1), rec["q3"], rec["q7"])
            for qm in (1, 3, 7):
                rm = (new_qrow == float(qm))
                if rm.any():
                    pools[qm] += torch.bincount(q_eff[rm].reshape(-1) + 7, minlength=15).double()

            cnt_sel = int(sel.sum().item())
            q3_rows += cnt_sel
            q3_weights += cnt_sel * rec["cols"]
            tot_weights += w.numel()

    est_ent_B = pooled_entropy_bytes(pools)
    return est_ent_B, q3_rows, 100.0 * q3_weights / max(tot_weights, 1), thresh


def apply_q2_q3_frac_(qmods, orig_state, row_info_q3, flat_q3, row_info_q2, flat_q2, q2_frac: float, q3_frac: float):
    """Select disjoint q2 (3-level) and q3 (7-level) rows by Fisher error, setting qrow, scale, and w = q*s."""
    restore_state_with_qrow_(qmods, orig_state)
    n_elig = int(flat_q3.numel())
    thresh_q2 = float(torch.quantile(flat_q2, min(q2_frac, 0.9999)).item()) if q2_frac > 0.0 else -1.0

    sel2_map = {}
    rem_scores_list = []
    for wname, _, _, _ in qmods:
        r2 = row_info_q2[wname]
        r3 = row_info_q3[wname]
        sel2 = r2["elig"] & (r2["row_score"] <= thresh_q2)
        sel2_map[wname] = sel2
        rem = r3["elig"] & (~sel2)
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

    pools = {1: torch.zeros(15, dtype=torch.float64), 3: torch.zeros(15, dtype=torch.float64), 7: torch.zeros(15, dtype=torch.float64)}
    q2_rows = q3_rows = q2_weights = q3_weights = tot_weights = 0
    with torch.no_grad():
        for wname, _, w, qmod in qmods:
            r2 = row_info_q2[wname]
            r3 = row_info_q3[wname]
            sel2 = sel2_map[wname]
            sel3 = r3["elig"] & (~sel2) & (r3["row_score"] <= thresh_q3)
            new_qrow = r3["qrow_orig"].clone()
            new_qrow[sel2] = 1.0
            new_qrow[sel3] = 3.0

            qmod.qrow.data.copy_(new_qrow.to(qmod.qrow.dtype).to(qmod.qrow.device))
            if sel2.any() or sel3.any():
                s2_dev = r2["s_opt"].to(qmod.scale.dtype).to(qmod.scale.device)
                s3_dev = r3["s_opt"].to(qmod.scale.dtype).to(qmod.scale.device)
                sel2_dev = sel2.to(qmod.scale.device)
                sel3_dev = sel3.to(qmod.scale.device)
                s_new = torch.where(sel2_dev.view_as(qmod.scale.data), s2_dev, qmod.scale.data)
                s_new = torch.where(sel3_dev.view_as(qmod.scale.data), s3_dev, s_new)
                qmod.scale.data.copy_(s_new)

                w2_dev = r2["q2"].float().to(w.device) * s2_dev.view(-1, 1)
                w3_dev = r3["q3"].float().to(w.device) * s3_dev.view(-1, 1)
                w_new = torch.where(sel2_dev.view(-1, 1), w2_dev.to(w.dtype), w.data)
                w_new = torch.where(sel3_dev.view(-1, 1), w3_dev.to(w.dtype), w_new)
                w.data.copy_(w_new)

            q_eff = torch.where(sel2.unsqueeze(1), r2["q2"], torch.where(sel3.unsqueeze(1), r3["q3"], r3["q7"]))
            for qm in (1, 3, 7):
                rm = (new_qrow == float(qm))
                if rm.any():
                    pools[qm] += torch.bincount(q_eff[rm].reshape(-1) + 7, minlength=15).double()

            c2 = int(sel2.sum().item())
            c3 = int(sel3.sum().item())
            q2_rows += c2
            q3_rows += c3
            q2_weights += c2 * r3["cols"]
            q3_weights += c3 * r3["cols"]
            tot_weights += w.numel()

    est_ent_B = pooled_entropy_bytes(pools)
    return est_ent_B, q2_rows, q3_rows, 100.0 * q2_weights / max(tot_weights, 1), 100.0 * q3_weights / max(tot_weights, 1)


def count_qrow(qmods):
    c = {1: 0, 3: 0, 7: 0}
    for _, _, _, qmod in qmods:
        qr = qmod.qrow.detach().cpu()
        for k in c:
            c[k] += int((qr == float(k)).sum().item())
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="q3f1_sweep")
    ap.add_argument("--init-ckpt", default=os.path.join(HERE, "roundtrip_out", "strict_fp32.tch"))
    ap.add_argument("--fisher-cache", default=os.path.join(HERE, "fisher_shuf48.pt"))
    ap.add_argument("--mode", choices=["sweep", "run"], default="sweep")
    ap.add_argument("--q3-fracs", default="0.25,0.40,0.55,0.70,0.85")
    ap.add_argument("--force-frac", type=float, default=None)
    ap.add_argument("--ood-start-doc", type=int, default=3840)
    ap.add_argument("--fisher-batches", type=int, default=48)
    ap.add_argument("--recover-steps", type=int, default=240)
    ap.add_argument("--eval-every", type=int, default=80)
    ap.add_argument("--lr", type=float, default=8e-5)
    ap.add_argument("--scale-lr", type=float, default=2e-5)
    ap.add_argument("--lam-c1", type=float, default=4e-7)
    args = ap.parse_args()

    dev = torch.device("cuda")
    ds = C40Dataset()
    ood_docs = [a for a in range(args.ood_start_doc, ds.n_docs)]
    in_val_docs = [a for a in ds.val_docs if a < args.ood_start_doc]
    train_docs_clean = [a for a in ds.train_docs if 5 <= a < args.ood_start_doc]

    ood_batches = ds.build_varlen_batches(ood_docs, max_tokens=4096, max_total_scored=262144)
    val_batches = ds.build_varlen_batches(in_val_docs, max_tokens=4096, max_total_scored=262144)
    fast_val = val_batches[:16]
    fast_ood = ood_batches[:16]
    X, Y, M, P = build_fixed_chunks(ds, train_docs_clean, seq_len=2048)
    n_chunks = X.shape[0]
    print(f"[{args.name}] Clean train chunks={n_chunks:,} (docs<{args.ood_start_doc}), OOD docs={len(ood_docs):,}", flush=True)

    cfgj = json.load(open(os.path.join(HERE, "cfg_rocm_qat.json")))
    tbase = get_teacher_baselines(cfgj, val_batches, ood_batches, dev, os.path.join(HERE, "teacher_ood_baseline.json"))
    bpb_t_val, bpb_t_ood = tbase["bpb_teacher_val"], tbase["bpb_teacher_ood"]

    raw, _ = rx3a.build_model(cfgj, "qat", dev, main=False)
    rx3a.load_init(raw, args.init_ckpt, strict=False, device=dev, main=False)
    rx3a.install_mixed(raw, os.path.join(HERE, "roundtrip_out", "qrow.npz"), main=False)
    qmods = get_quantized_weight_modules(raw)
    orig_state = snapshot_state_with_qrow(qmods)

    _, bpb0_fast, _ = evaluate_val(raw, fast_val, dev)
    _, bpb0_fast_ood, _ = evaluate_val(raw, fast_ood, dev)
    print(f"[{args.name}] Init teacher: fast_val={bpb0_fast:.5f} | fast_ood={bpb0_fast_ood:.5f} | qrow={count_qrow(qmods)}", flush=True)

    fisher_dict = compute_or_load_fisher(raw, X, Y, M, P, qmods, args.fisher_cache, dev, n_batches=args.fisher_batches)
    row_info, flat_scores, base_ent_B = prepare_q3_row_candidates(qmods, fisher_dict)

    run_root = os.path.join(HERE, "runs", args.name)
    os.makedirs(run_root, exist_ok=True)

    sweep_rows = []
    if args.mode == "sweep" or args.force_frac is None:
        fracs = [float(x) for x in args.q3_fracs.split(",")]
        print("\n=== Phase 1: Fisher Mixed-Bit (qrow 7 -> 3) Zero-Shot Sweep ===", flush=True)
        for frac in fracs:
            est_ent_B, q3_rows, q3_wpct, thresh = apply_q3_frac_(qmods, orig_state, row_info, flat_scores, frac)
            dc5_est = est_ent_B - base_ent_B
            _, bpb_fv, _ = evaluate_val(raw, fast_val, dev)
            _, bpb_fo, _ = evaluate_val(raw, fast_ood, dev)
            dfv = bpb_fv - bpb0_fast
            dfo = bpb_fo - bpb0_fast_ood
            _, inc_s_iv = eval_stream_delta(dc5_est, dfv)
            _, inc_s_ood = eval_stream_delta(dc5_est, dfo)
            row = {
                "frac": frac,
                "q3_rows": q3_rows,
                "q3_weights_pct": q3_wpct,
                "est_inc_c5": dc5_est,
                "fast_val_delta": dfv,
                "fast_ood_delta": dfo,
                "inc_S_inval": inc_s_iv,
                "inc_S_ood": inc_s_ood,
            }
            sweep_rows.append(row)
            print(
                f"  q3_frac={frac:.2f} (q3_rows={q3_rows:6,d}, {q3_wpct:5.1f}% w): est_inc_c5={dc5_est:+9,.0f} B "
                f"| fast_val={dfv:+.5f} | fast_ood={dfo:+.5f} | inc_S_inval={inc_s_iv:+10,.0f} B | inc_S_ood={inc_s_ood:+10,.0f} B",
                flush=True,
            )

    restore_state_with_qrow_(qmods, orig_state)
    if args.mode == "sweep":
        json.dump({"teacher_baseline": tbase, "sweep": sweep_rows}, open(os.path.join(run_root, "summary.json"), "w"), indent=1)
        return

    sel_frac = args.force_frac
    if sel_frac is None:
        cand = [r for r in sweep_rows if r["fast_ood_delta"] <= 0.035] or sweep_rows
        sel_frac = min(cand, key=lambda r: r["inc_S_ood"])["frac"]

    est_ent_B, q3_rows, q3_wpct, _ = apply_q3_frac_(qmods, orig_state, row_info, flat_scores, sel_frac)
    print(f"\n>>> Applied q3_frac={sel_frac:.2f}: q3_rows={q3_rows:,} ({q3_wpct:.1f}% weights), est_inc_c5={est_ent_B-base_ent_B:+,.0f} B, qrow={count_qrow(qmods)} <<<", flush=True)

    # Step 0 (pre-recovery) eval + bit-exact NP2 export
    _, bpb_pre_val, _ = evaluate_val(raw, val_batches, dev)
    _, bpb_pre_ood, _ = evaluate_val(raw, ood_batches, dev)
    pre_dir = os.path.join(run_root, "step_0_pre")
    exp_pre = export_np2(raw, pre_dir, os.path.join(pre_dir, f"{args.name}_pre.c5"))
    dc5_pre = exp_pre["c5_bytes"] - SHIPPED_C5_BYTES
    stream_iv_pre, s_iv_pre = eval_stream_delta(dc5_pre, bpb_pre_val - bpb_t_val)
    stream_ood_pre, s_ood_pre = eval_stream_delta(dc5_pre, bpb_pre_ood - bpb_t_ood)
    pre_rec = {
        "qrow_counts": count_qrow(qmods),
        "in_val": bpb_pre_val,
        "delta_bpb_val": bpb_pre_val - bpb_t_val,
        "ood_bpb": bpb_pre_ood,
        "ood_delta_bpb": bpb_pre_ood - bpb_t_ood,
        "est_stream_inval": stream_iv_pre,
        "est_stream_ood": stream_ood_pre,
        "delta_c5": dc5_pre,
        "est_S_inval": s_iv_pre,
        "est_S_ood": s_ood_pre,
        "readback": True,
        **exp_pre,
    }
    print(
        f"[{args.name} @ step 0 (pre)] in_val={bpb_pre_val:.5f} ({bpb_pre_val-bpb_t_val:+.5f}) | "
        f"OOD={bpb_pre_ood:.5f} ({bpb_pre_ood-bpb_t_ood:+.5f}, stream={stream_ood_pre:+,.0f} B) | "
        f"c5={exp_pre['c5_bytes']:,} B ({dc5_pre:+,} B, 2x={2*dc5_pre:+,} B) | readback=True => EST_S_INVAL={s_iv_pre:+,.0f} B | EST_S_OOD={s_ood_pre:+,.0f} B",
        flush=True,
    )
    print_weight_hist(qmods, "step 0 pre")

    # Setup C1 AFTER setting qrow so pool_id=2 (qmax=3) and pool_id=3 (qmax=7) partition cleanly
    rate_cfg = {
        "rate_term": {
            "lambda": args.lam_c1,
            "lambda_units": "mean_nats_per_weight_bit",
            "every": 1,
            "tau": 0.25,
            "chunk_elements": 65536,
            "topology_mode": "snapshot_export_rules",
            "export_rules": {"force_id7": True, "zero_rows_log2": -20.0, "prune_mlp": True, "clamp_sparse": False},
        }
    }
    c1_rate_v2.setup(raw, rate_cfg)
    raw.cfg = dataclasses.replace(raw.cfg, gradient_checkpointing=False)
    for b in raw.blocks:
        b.cfg = raw.cfg

    scale_params, main_params = [], []
    for n, p in raw.named_parameters():
        p.requires_grad_(True)
        (scale_params if n.endswith(".scale") else main_params).append(p)
    all_params = main_params + scale_params
    opt = torch.optim.AdamW([
        {"params": main_params, "lr": args.lr, "weight_decay": 0.0},
        {"params": scale_params, "lr": args.scale_lr, "weight_decay": 0.0},
    ])

    warmup = 16
    total_steps = args.recover_steps
    def lr_lambda(step_idx):
        if step_idx < warmup:
            return float(step_idx + 1) / float(warmup)
        t = (step_idx - warmup) / float(max(total_steps - warmup, 1))
        return 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * min(max(t, 0.0), 1.0)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    raw_teacher, _ = rx3a.build_model(cfgj, "qat", dev, main=False)
    rx3a.load_init(raw_teacher, os.path.join(HERE, "roundtrip_out", "strict_fp32.tch"), strict=False, device=dev, main=False)
    rx3a.install_mixed(raw_teacher, os.path.join(HERE, "roundtrip_out", "qrow.npz"), main=False)
    raw_teacher.eval()
    raw_teacher.cfg = dataclasses.replace(raw_teacher.cfg, gradient_checkpointing=False)
    for b in raw_teacher.blocks:
        b.cfg = raw_teacher.cfg
    for p in raw_teacher.parameters():
        p.requires_grad_(False)

    perm = torch.randperm(n_chunks, generator=torch.Generator().manual_seed(123))
    raw.train()
    tok_acc = 0
    loss_acc = 0.0
    last_rate_B = 0.0
    zero_masks = None
    t_tr = time.perf_counter()
    rec_results = []
    batch_size = 8

    print(
        f"\n=== Phase 2: Mixed-Bit Teacher-KL + C1 QAT (steps={total_steps}, lr={args.lr}, scale_lr={args.scale_lr}, "
        f"lam_c1={args.lam_c1} [160..210], no zero_masks until 210) ===",
        flush=True,
    )
    for step in range(1, total_steps + 1):
        b0 = ((step - 1) * batch_size) % n_chunks
        if b0 + batch_size > n_chunks:
            perm = torch.randperm(n_chunks, generator=torch.Generator().manual_seed(123 + step))
            b0 = 0
        idx = perm[b0 : b0 + batch_size]
        xb, mb, pb = X[idx].to(dev), M[idx].to(dev), P[idx].to(dev)
        nt = int(mb.sum())

        with torch.no_grad():
            logits_t = raw_teacher.compute_logits(input_tokens=xb, priors=pb, cumulative_sequence_lengths=None, override_window_size=None)
        logits_s = raw.compute_logits(input_tokens=xb, priors=pb, cumulative_sequence_lengths=None, override_window_size=None)
        log_pt = torch.nn.functional.log_softmax(logits_t.float(), dim=-1)
        log_ps = torch.nn.functional.log_softmax(logits_s.float(), dim=-1)
        kl_tok = (log_pt.exp() * (log_pt - log_ps)).sum(dim=-1)
        loss = (kl_tok * mb.float()).sum() / max(nt, 1)
        assert torch.isfinite(loss), f"Non-finite KL loss at step {step}"

        if step <= 160:
            lam_eff = args.lam_c1
        elif step < 210:
            lam_eff = args.lam_c1 * float(210 - step) / 50.0
        else:
            lam_eff = 0.0

        opt.zero_grad(set_to_none=True)
        loss.backward()
        if lam_eff > 0.0:
            c1_stat = c1_rate_v2.add_grad(raw, lam_eff, step, grad_normalizer=1.0)
            last_rate_B = c1_stat.get("weight_symbol_entropy_proxy_B", last_rate_B)
        if zero_masks is not None:
            for wname, _, w, _ in qmods:
                if w.grad is not None:
                    w.grad[zero_masks[wname]] = 0.0
        torch.nn.utils.clip_grad_norm_(all_params, 1.0)
        opt.step()
        sched.step()
        if zero_masks is not None:
            with torch.no_grad():
                for wname, _, w, _ in qmods:
                    w.data[zero_masks[wname]] = 0.0
        clamp_all_scales_(raw, min_scale=1e-5)

        if step == 210:
            zero_masks = build_zero_masks(qmods)
            with torch.no_grad():
                for wname, _, w, _ in qmods:
                    w.data[zero_masks[wname]] = 0.0
            print(f"  [step 210] Locked {sum(int(z.sum()) for z in zero_masks.values()):,} zeros for 30 pure-KL polish steps", flush=True)

        tok_acc += nt
        loss_acc += float(loss.item()) * max(nt, 1)
        if step == 1 or step % 20 == 0 or step == total_steps:
            dt = time.perf_counter() - t_tr
            print(
                f"  step {step:3d}/{total_steps}: kl_bpb={(loss_acc/max(tok_acc,1))/math.log(2):.5f} "
                f"| lam={lam_eff:.1e} | rate_B={last_rate_B:,.0f} | tok/s={tok_acc/max(dt,1e-6):,.0f}",
                flush=True,
            )

        if step % args.eval_every == 0 or step == total_steps:
            qr_cnt = count_qrow(qmods)
            hist = print_weight_hist(qmods, f"step {step}")
            _, bpb_v, _ = evaluate_val(raw, val_batches, dev)
            _, bpb_o, _ = evaluate_val(raw, ood_batches, dev)
            raw.train()
            sdir = os.path.join(run_root, f"step_{step}")
            oc5 = os.path.join(sdir, f"{args.name}_s{step}.c5")
            einfo = export_np2(raw, sdir, oc5)
            dc5 = einfo["c5_bytes"] - SHIPPED_C5_BYTES
            dbpb_v = bpb_v - bpb_t_val
            ood_dbpb = bpb_o - bpb_t_ood
            stream_iv, s_iv = eval_stream_delta(dc5, dbpb_v)
            stream_ood, s_ood = eval_stream_delta(dc5, ood_dbpb)
            rec = {
                "step": step,
                "qrow_counts": qr_cnt,
                "hist": hist,
                "bpb_val": bpb_v,
                "delta_bpb_val": dbpb_v,
                "bpb_ood": bpb_o,
                "ood_delta_bpb": ood_dbpb,
                "est_stream_inval": stream_iv,
                "est_stream_ood": stream_ood,
                "delta_c5": dc5,
                "est_S_inval": s_iv,
                "est_S_ood": s_ood,
                "readback": True,
                **einfo,
            }
            rec_results.append(rec)
            print(
                f"[{args.name} @ step {step}] qrow={qr_cnt} | in_val={bpb_v:.5f} ({dbpb_v:+.5f}) | "
                f"OOD={bpb_o:.5f} ({ood_dbpb:+.5f}, stream={stream_ood:+,.0f} B) | "
                f"c5={einfo['c5_bytes']:,} B ({dc5:+,} B, 2x={2*dc5:+,} B) | readback=True => EST_S_INVAL={s_iv:+,.0f} B | EST_S_OOD={s_ood:+,.0f} B",
                flush=True,
            )

    json.dump({
        "teacher_baseline": tbase,
        "selected_frac": sel_frac,
        "sweep": sweep_rows,
        "pre_recovery": pre_rec,
        "recovery": rec_results,
    }, open(os.path.join(run_root, "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
