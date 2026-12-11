#!/usr/bin/env python3
"""Active-Alphabet Barrier-Jumping Step-Down & Structured Fisher MLP Pruning + Teacher-KL QAT."""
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
    tensor_entropy_bytes,
)

FULL_STREAM_BYTES = 487298491


def snapshot_orig_weights(qmods):
    return {
        wname: (w.detach().clone(), qmod.scale.detach().clone())
        for wname, _, w, qmod in qmods
    }


def restore_orig_weights_(qmods, orig_state):
    with torch.no_grad():
        for wname, _, w, qmod in qmods:
            ow, os_ = orig_state[wname]
            w.data.copy_(ow)
            qmod.scale.data.copy_(os_)


def prepare_barrier_candidates(qmods, F):
    """Score active-alphabet downward jumps: |q|<=2 -> 0, 3..4 -> sign*2, >=5 -> sign*4."""
    info = {}
    all_scores = []
    base_ent_B = 0.0
    total_nz = 0
    with torch.no_grad():
        for wname, _, w, qmod in qmods:
            sc = qmod.scale.detach().to(torch.bfloat16).float().cpu()
            q0 = qmod(w.detach(), initialize_scales_steps=None, return_ints=True).cpu().to(torch.int32)
            base_ent_B += tensor_entropy_bytes(q0)

            counts = torch.bincount(q0.reshape(-1) + 7, minlength=15).double()
            p = (counts + 1.0) / (counts.sum() + 15.0)
            info_b = -torch.log2(p)

            abs_q = q0.abs()
            sgn = torch.sign(q0)
            q_new = torch.where(
                abs_q <= 2,
                torch.zeros_like(q0),
                torch.where(abs_q <= 4, sgn * 2, sgn * 4),
            )
            save_bits = (info_b[(q0 + 7).long()] - info_b[(q_new + 7).long()]).clamp_min(1e-3)
            dq_w = (q0 - q_new).double() * sc.double().view(-1, 1)
            cost = 0.5 * F[wname].double() * dq_w.square()
            score = (cost / save_bits).float()

            nz = q0 != 0
            if "unembedding" in wname:
                nz.zero_()
            if ".mlp." not in wname and q0.ndim == 2:
                row_max_idx = cost.argmax(dim=1, keepdim=True)
                protect = torch.zeros_like(nz)
                protect.scatter_(1, row_max_idx, True)
                nz = nz & ~(protect & (abs_q <= 2))

            nz_scores = score[nz]
            total_nz += nz_scores.numel()
            all_scores.append(nz_scores)
            info[wname] = {
                "q0": q0,
                "q_new": q_new,
                "sc_bf16": qmod.scale.detach().to(torch.bfloat16).cpu(),
                "nz_mask": nz,
                "scores": score,
            }

    flat_scores = torch.cat(all_scores)
    print(
        f"[barrier] Prepared {len(qmods)} tensors: eligible non-zeros={total_nz:,}, base_ent={base_ent_B:,.0f} B",
        flush=True,
    )
    return info, flat_scores, base_ent_B


def apply_barrier_(qmods, orig_state, info, thresh: float):
    restore_orig_weights_(qmods, orig_state)
    new_ent_B = 0.0
    stepped_cnt = 0
    zeroed_cnt = 0
    with torch.no_grad():
        for wname, _, w, qmod in qmods:
            rec = info[wname]
            step = rec["nz_mask"] & (rec["scores"] <= thresh)
            scnt = int(step.sum().item())
            stepped_cnt += scnt
            q0 = rec["q0"]
            q1 = torch.where(step, rec["q_new"], q0)
            zeroed_cnt += int(((q0 != 0) & (q1 == 0)).sum().item())
            new_ent_B += tensor_entropy_bytes(q1)
            if scnt > 0:
                w_step = (q1.float() * rec["sc_bf16"].float().view(-1, 1)).to(w.dtype).to(w.device)
                step_dev = step.to(w.device)
                w.data.copy_(torch.where(step_dev, w_step, w.data))
    zero_masks = build_zero_masks(qmods)
    return new_ent_B, zero_masks, stepped_cnt, zeroed_cnt


def prepare_mlp_prune_candidates(raw, qmods, F, min_keep_per_layer: int = 128):
    """Compute exact 2nd-order Fisher neuron removal cost for all 16x1024 MLP neurons."""
    qmod_map = {wname: (w, qmod) for wname, _, w, qmod in qmods}
    n_layers = len(raw.blocks)
    layer_info = []
    other_ent_B = 0.0
    mlp_base_ent_B = 0.0

    with torch.no_grad():
        for wname, _, w, qmod in qmods:
            if ".mlp." not in wname:
                q0 = qmod(w.detach(), initialize_scales_steps=None, return_ints=True).cpu().to(torch.int32)
                other_ent_B += tensor_entropy_bytes(q0)

        all_eligible_costs = []
        for l in range(n_layers):
            up_name = f"blocks.{l}.mlp.up.weight"
            dn_name = f"blocks.{l}.mlp.down.weight"
            w_up, qm_up = qmod_map[up_name]
            w_dn, qm_dn = qmod_map[dn_name]

            q_up = qm_up(w_up.detach(), initialize_scales_steps=None, return_ints=True).cpu().to(torch.int32)
            s_up = qm_up.scale.detach().to(torch.bfloat16).float().cpu().view(-1, 1)
            q_dn = qm_dn(w_dn.detach(), initialize_scales_steps=None, return_ints=True).cpu().to(torch.int32)
            s_dn = qm_dn.scale.detach().to(torch.bfloat16).float().cpu().view(-1, 1)

            mlp_base_ent_B += tensor_entropy_bytes(q_up) + tensor_entropy_bytes(q_dn)

            w_up_q = q_up.double() * s_up.double()
            w_dn_q = q_dn.double() * s_dn.double()
            c_up = 0.5 * (F[up_name].double() * w_up_q.square()).sum(dim=1)
            c_dn = 0.5 * (F[dn_name].double() * w_dn_q.square()).sum(dim=0)
            ncost = (c_up + c_dn).float()

            d_mlp = ncost.numel()
            elig = torch.ones(d_mlp, dtype=torch.bool)
            if min_keep_per_layer > 0:
                _, top_idx = torch.topk(ncost, k=min(min_keep_per_layer, d_mlp), largest=True)
                elig[top_idx] = False

            all_eligible_costs.append(ncost[elig])
            layer_info.append({
                "layer": l,
                "up_name": up_name,
                "dn_name": dn_name,
                "q_up": q_up,
                "q_dn": q_dn,
                "cost": ncost,
                "elig": elig,
            })

    base_ent_B = other_ent_B + mlp_base_ent_B
    flat_costs = torch.cat(all_eligible_costs)
    print(
        f"[mlp_prune] Prepared {n_layers} layers ({sum(x['cost'].numel() for x in layer_info):,} neurons, "
        f"eligible={flat_costs.numel():,}, min_keep/layer={min_keep_per_layer}), base_ent={base_ent_B:,.0f} B",
        flush=True,
    )
    return layer_info, flat_costs, other_ent_B, base_ent_B


def apply_mlp_prune_(qmods, orig_state, layer_info, flat_costs, other_ent_B: float, frac: float):
    restore_orig_weights_(qmods, orig_state)
    qmod_map = {wname: (w, qmod) for wname, _, w, qmod in qmods}
    tot_neurons = sum(x["cost"].numel() for x in layer_info)
    k_target = min(int(round(frac * tot_neurons)), flat_costs.numel())
    thresh = float(torch.kthvalue(flat_costs, max(k_target, 1)).values.item()) if k_target > 0 else -1.0

    mlp_ent_B = 0.0
    pruned_per_layer = []
    with torch.no_grad():
        for rec in layer_info:
            dead = rec["elig"] & (rec["cost"] <= thresh)
            alive = ~dead
            n_dead = int(dead.sum().item())
            pruned_per_layer.append(n_dead)

            w_up, _ = qmod_map[rec["up_name"]]
            w_dn, _ = qmod_map[rec["dn_name"]]
            if n_dead > 0:
                dead_dev = dead.to(w_up.device)
                w_up.data[dead_dev, :] = 0.0
                w_dn.data[:, dead_dev] = 0.0

            if alive.any():
                mlp_ent_B += tensor_entropy_bytes(rec["q_up"][alive, :])
                mlp_ent_B += tensor_entropy_bytes(rec["q_dn"][:, alive])

    total_pruned = sum(pruned_per_layer)
    new_ent_B = other_ent_B + mlp_ent_B - 2.0 * total_pruned
    zero_masks = build_zero_masks(qmods)
    return new_ent_B, zero_masks, total_pruned, pruned_per_layer


def eval_stream_delta(dc5: float, dbpb: float) -> tuple[float, float]:
    stream_b = 0.50 * dbpb * FULL_STREAM_BYTES / 8.0
    return stream_b, 2.0 * dc5 + stream_b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="b1_sweep")
    ap.add_argument("--init-ckpt", default=os.path.join(HERE, "runs", "p3_kl_polish240", "step_240", "ckpt_strict.tch"))
    ap.add_argument("--fisher-cache", default=os.path.join(HERE, "fisher_shuf48.pt"))
    ap.add_argument("--mode", choices=["sweep", "barrier", "mlp_prune"], default="sweep")
    ap.add_argument("--barrier-fracs", default="0.05,0.10,0.15,0.20")
    ap.add_argument("--mlp-fracs", default="0.08,0.14,0.20,0.25")
    ap.add_argument("--force-frac", type=float, default=None)
    ap.add_argument("--ood-start-doc", type=int, default=3840)
    ap.add_argument("--fisher-batches", type=int, default=48)
    ap.add_argument("--recover-steps", type=int, default=240)
    ap.add_argument("--anneal-start-step", type=int, default=150)
    ap.add_argument("--anneal-end-step", type=int, default=200)
    ap.add_argument("--eval-every", type=int, default=80)
    ap.add_argument("--lr", type=float, default=8e-5)
    ap.add_argument("--scale-lr", type=float, default=2e-5)
    ap.add_argument("--lam-c1", type=float, default=1.2e-7)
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
    orig_state = snapshot_orig_weights(qmods)

    _, bpb0_fast, _ = evaluate_val(raw, fast_val, dev)
    _, bpb0_fast_ood, _ = evaluate_val(raw, fast_ood, dev)
    _, bpb0_full, _ = evaluate_val(raw, val_batches, dev)
    _, bpb0_ood, _ = evaluate_val(raw, ood_batches, dev)
    print(
        f"[{args.name}] Init ckpt: in_val={bpb0_full:.5f} ({bpb0_full-bpb_t_val:+.5f}) | "
        f"OOD={bpb0_ood:.5f} ({bpb0_ood-bpb_t_ood:+.5f}) | fast_val={bpb0_fast:.5f} | fast_ood={bpb0_fast_ood:.5f}",
        flush=True,
    )

    fisher_dict = compute_or_load_fisher(raw, X, Y, M, P, qmods, args.fisher_cache, dev, n_batches=args.fisher_batches)
    run_root = os.path.join(HERE, "runs", args.name)
    os.makedirs(run_root, exist_ok=True)

    b_info, b_scores, b_base_ent = prepare_barrier_candidates(qmods, fisher_dict)
    m_info, m_costs, m_other_ent, m_base_ent = prepare_mlp_prune_candidates(raw, qmods, fisher_dict, min_keep_per_layer=128)

    def run_barrier_point(frac: float):
        thresh = float(torch.quantile(b_scores, min(frac, 0.9999)).item())
        ent_B, zms, scnt, zcnt = apply_barrier_(qmods, orig_state, b_info, thresh)
        dc5_est = ent_B - b_base_ent
        _, bpb_fv, _ = evaluate_val(raw, fast_val, dev)
        _, bpb_fo, _ = evaluate_val(raw, fast_ood, dev)
        dfv = bpb_fv - bpb0_fast
        dfo = bpb_fo - bpb0_fast_ood
        _, inc_s_iv = eval_stream_delta(dc5_est, dfv)
        _, inc_s_ood = eval_stream_delta(dc5_est, dfo)
        return {
            "kind": "barrier",
            "frac": frac,
            "thresh": thresh,
            "stepped_cnt": scnt,
            "zeroed_cnt": zcnt,
            "est_inc_c5": dc5_est,
            "fast_val_delta": dfv,
            "fast_ood_delta": dfo,
            "inc_S_inval": inc_s_iv,
            "inc_S_ood": inc_s_ood,
            "zero_masks": zms,
        }

    def run_mlp_point(frac: float):
        ent_B, zms, n_pruned, per_layer = apply_mlp_prune_(qmods, orig_state, m_info, m_costs, m_other_ent, frac)
        dc5_est = ent_B - m_base_ent
        _, bpb_fv, _ = evaluate_val(raw, fast_val, dev)
        _, bpb_fo, _ = evaluate_val(raw, fast_ood, dev)
        dfv = bpb_fv - bpb0_fast
        dfo = bpb_fo - bpb0_fast_ood
        _, inc_s_iv = eval_stream_delta(dc5_est, dfv)
        _, inc_s_ood = eval_stream_delta(dc5_est, dfo)
        return {
            "kind": "mlp_prune",
            "frac": frac,
            "pruned_neurons": n_pruned,
            "pruned_per_layer": per_layer,
            "est_inc_c5": dc5_est,
            "fast_val_delta": dfv,
            "fast_ood_delta": dfo,
            "inc_S_inval": inc_s_iv,
            "inc_S_ood": inc_s_ood,
            "zero_masks": zms,
        }

    sweep_rows = []
    if args.mode in ("sweep", "barrier") and (args.mode == "sweep" or args.force_frac is None):
        b_fracs = [float(x) for x in args.barrier_fracs.split(",")]
        print("\n=== Phase 1A: Barrier-Jumping Fisher Step-Down Sweep ===", flush=True)
        for frac in b_fracs:
            row = run_barrier_point(frac)
            sweep_rows.append({k: v for k, v in row.items() if k != "zero_masks"})
            print(
                f"  [barrier] frac={frac:.2f} (stepped={row['stepped_cnt']:7,d}, new_zeros={row['zeroed_cnt']:7,d}): "
                f"est_inc_c5={row['est_inc_c5']:+9,.0f} B | fast_val={row['fast_val_delta']:+.5f} | fast_ood={row['fast_ood_delta']:+.5f} "
                f"| inc_S_inval={row['inc_S_inval']:+10,.0f} B | inc_S_ood={row['inc_S_ood']:+10,.0f} B",
                flush=True,
            )

    if args.mode in ("sweep", "mlp_prune") and (args.mode == "sweep" or args.force_frac is None):
        m_fracs = [float(x) for x in args.mlp_fracs.split(",")]
        print("\n=== Phase 1B: Structured Fisher MLP Neuron Pruning Sweep ===", flush=True)
        for frac in m_fracs:
            row = run_mlp_point(frac)
            sweep_rows.append({k: v for k, v in row.items() if k != "zero_masks"})
            print(
                f"  [mlp_prune] frac={frac:.2f} (pruned={row['pruned_neurons']:5,d}/16384): "
                f"est_inc_c5={row['est_inc_c5']:+9,.0f} B | fast_val={row['fast_val_delta']:+.5f} | fast_ood={row['fast_ood_delta']:+.5f} "
                f"| inc_S_inval={row['inc_S_inval']:+10,.0f} B | inc_S_ood={row['inc_S_ood']:+10,.0f} B",
                flush=True,
            )

    restore_orig_weights_(qmods, orig_state)
    if args.mode == "sweep":
        json.dump({"sweep": sweep_rows}, open(os.path.join(run_root, "summary.json"), "w"), indent=1)
        return

    # Select / apply target perturbation
    if args.force_frac is not None:
        sel_frac = args.force_frac
    else:
        cand = [r for r in sweep_rows if r["kind"] == args.mode and r["est_inc_c5"] <= -150000 and r["fast_ood_delta"] <= 0.06]
        if not cand:
            cand = [r for r in sweep_rows if r["kind"] == args.mode]
        sel_frac = min(cand, key=lambda r: r["inc_S_ood"])["frac"]

    chosen = run_barrier_point(sel_frac) if args.mode == "barrier" else run_mlp_point(sel_frac)
    zero_masks = chosen["zero_masks"]
    print(f"\n>>> Applied {args.mode} frac={sel_frac:.2f}: est_inc_c5={chosen['est_inc_c5']:+,.0f} B, fast_ood={chosen['fast_ood_delta']:+.5f} <<<", flush=True)

    # Step 0 (pre-recovery) full eval + bit-exact NP2 export
    _, bpb_pre_val, _ = evaluate_val(raw, val_batches, dev)
    _, bpb_pre_ood, _ = evaluate_val(raw, ood_batches, dev)
    pre_dir = os.path.join(run_root, "step_0_pre")
    exp_pre = export_np2(raw, pre_dir, os.path.join(pre_dir, f"{args.name}_pre.c5"))
    dc5_pre = exp_pre["c5_bytes"] - SHIPPED_C5_BYTES
    stream_iv_pre, s_iv_pre = eval_stream_delta(dc5_pre, bpb_pre_val - bpb_t_val)
    stream_ood_pre, s_ood_pre = eval_stream_delta(dc5_pre, bpb_pre_ood - bpb_t_ood)
    pre_rec = {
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
        f"c5={exp_pre['c5_bytes']:,} B ({dc5_pre:+,} B, 2x={2*dc5_pre:+,} B) | pruned_mlp={exp_pre['pruned_mlp_total']} | "
        f"readback=True => EST_S_INVAL={s_iv_pre:+,.0f} B | EST_S_OOD={s_ood_pre:+,.0f} B",
        flush=True,
    )

    # Setup C1 AFTER pruning so dead MLP neurons are excluded from C1 rate pools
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
    t_tr = time.perf_counter()
    rec_results = []
    batch_size = 8
    a0, a1 = args.anneal_start_step, args.anneal_end_step

    print(
        f"\n=== Phase 2: Pure Teacher-KL Recovery (steps={total_steps}, warmup={warmup}, lr={args.lr}, "
        f"scale_lr={args.scale_lr}, floor=0.15, lam={args.lam_c1} anneal {a0}..{a1}) ===",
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
        assert torch.isfinite(loss), f"Non-finite loss at recovery step {step}"

        if step <= a0:
            lam_eff = args.lam_c1
        elif step < a1:
            lam_eff = args.lam_c1 * float(a1 - step) / float(max(a1 - a0, 1))
        else:
            lam_eff = 0.0

        opt.zero_grad(set_to_none=True)
        loss.backward()
        if lam_eff > 0.0:
            c1_stat = c1_rate_v2.add_grad(raw, lam_eff, step, grad_normalizer=1.0)
            last_rate_B = c1_stat.get("weight_symbol_entropy_proxy_B", last_rate_B)
        for wname, _, w, _ in qmods:
            if w.grad is not None:
                w.grad[zero_masks[wname]] = 0.0
        torch.nn.utils.clip_grad_norm_(all_params, 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            for wname, _, w, _ in qmods:
                w.data[zero_masks[wname]] = 0.0
        clamp_all_scales_(raw, min_scale=1e-5)

        if step == a1:
            fresh_zm = build_zero_masks(qmods)
            with torch.no_grad():
                for wname, _, w, _ in qmods:
                    if "unembedding" in wname:
                        continue
                    comb = zero_masks[wname] | fresh_zm[wname]
                    if ".mlp." not in wname and w.ndim == 2:
                        max_col = w.detach().float().abs().argmax(dim=1, keepdim=True)
                        comb.scatter_(1, max_col, False)
                    zero_masks[wname] = comb
                    w.data[zero_masks[wname]] = 0.0
            print(f"  [step {step}] Refreshed zero_masks cleanly: pinned {sum(int(z.sum()) for z in zero_masks.values()):,} zeros for pure KL polish", flush=True)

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
                f"[{args.name} @ step {step}] in_val={bpb_v:.5f} ({dbpb_v:+.5f}) | "
                f"OOD={bpb_o:.5f} ({ood_dbpb:+.5f}, stream={stream_ood:+,.0f} B) | "
                f"c5={einfo['c5_bytes']:,} B ({dc5:+,} B, 2x={2*dc5:+,} B) | pruned_mlp={einfo['pruned_mlp_total']} | "
                f"readback=True => EST_S_INVAL={s_iv:+,.0f} B | EST_S_OOD={s_ood:+,.0f} B",
                flush=True,
            )

    json.dump({
        "teacher_baseline": tbase,
        "mode": args.mode,
        "selected_frac": sel_frac,
        "sweep": sweep_rows,
        "pre_recovery": pre_rec,
        "recovery": rec_results,
    }, open(os.path.join(run_root, "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
