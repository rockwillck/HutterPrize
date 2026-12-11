#!/usr/bin/env python3
"""Fisher-Guided Integer Step-Down + Zero-Pinned Gentle QAT Recovery (F1) on Radeon 8060S."""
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
import numpy as np
import torch
import torch.nn.functional as F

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


def get_quantized_weight_modules(raw):
    """Return ordered list of (weight_param_name, owner_module, weight_param, quantize_weight_mod)."""
    mods = dict(raw.named_modules())
    out = []
    for qname, qmod in mods.items():
        if qname.endswith(".quantize_weight") and hasattr(qmod, "quant") and not getattr(qmod, "batched", False):
            owner_name = qname[: -len(".quantize_weight")]
            owner = mods[owner_name]
            out.append((owner_name + ".weight", owner, owner.weight, qmod))
    assert len(out) == 155, f"Expected 155 weight quantizers, got {len(out)}"
    return out


def compute_or_load_fisher(raw, X, Y, M, P, qmods, cache_path: str, dev, n_batches: int = 16, batch_size: int = 8):
    if os.path.exists(cache_path):
        F = torch.load(cache_path, map_location="cpu", weights_only=True)
        print(f"Loaded diagonal Fisher for {len(F)} tensors from {cache_path}", flush=True)
        return F

    t0 = time.perf_counter()
    for p in raw.parameters():
        p.requires_grad_(True)
    raw.train()
    raw.cfg = dataclasses.replace(raw.cfg, gradient_checkpointing=False)
    for b in raw.blocks:
        b.cfg = raw.cfg

    F = {wname: torch.zeros_like(w.data, dtype=torch.float32, device="cpu") for wname, _, w, _ in qmods}
    f_perm = torch.randperm(len(X), generator=torch.Generator().manual_seed(777))
    tok_sum = 0
    for bi in range(n_batches):
        s0 = (bi * batch_size) % len(X)
        idx = f_perm[s0 : s0 + batch_size]
        xb = X[idx].to(dev)
        yb = Y[idx].to(dev)
        mb = M[idx].to(dev)
        pb = P[idx].to(dev)
        raw.zero_grad(set_to_none=True)
        loss_sum = raw(
            input_tokens=xb,
            priors=pb,
            loss_mask=mb,
            output_tokens=yb,
            cumulative_sequence_lengths=None,
            override_window_size=None,
        )
        nll = loss_sum / mb.sum().clamp_min(1)
        nll.backward()
        tok_sum += int(mb.sum())
        for wname, _, w, _ in qmods:
            if w.grad is not None:
                F[wname].add_(w.grad.detach().float().square().cpu())

    for wname in F:
        F[wname].div_(n_batches)
    raw.zero_grad(set_to_none=True)
    torch.save(F, cache_path)
    print(f"Computed diagonal Fisher over {n_batches}x{batch_size} ({tok_sum:,} tokens) in {time.perf_counter()-t0:.1f}s -> {cache_path}", flush=True)
    return F


def tensor_entropy_bytes(q: torch.Tensor) -> float:
    counts = torch.bincount(q.reshape(-1) + 7, minlength=15).double()
    tot = counts.sum().clamp_min(1.0)
    p = counts / tot
    nz = p > 0
    h = -(p[nz] * torch.log2(p[nz])).sum()
    return float(h.item() * q.numel() / 8.0)


def prepare_stepdown_candidates(raw, qmods, F):
    """Precompute exact integer arrays q0, scales, non-zero scores, and base entropy for all 155 tensors."""
    info = {}
    all_scores = []
    base_ent_B = 0.0
    total_nz = 0

    with torch.no_grad():
        for idx_m, (wname, _, w, qmod) in enumerate(qmods):
            sc = qmod.scale.detach().to(torch.bfloat16).float().cpu()  # [R]
            q0 = qmod(w.detach(), initialize_scales_steps=None, return_ints=True).cpu().to(torch.int32)  # [R, C]
            base_ent_B += tensor_entropy_bytes(q0)

            counts = torch.bincount(q0.reshape(-1) + 7, minlength=15).double()
            p = (counts + 1.0) / (counts.sum() + 15.0)
            info_b = -torch.log2(p)

            q_new = torch.where(q0 > 0, q0 - 1, torch.where(q0 < 0, q0 + 1, q0))
            save_bits = (info_b[(q0 + 7).long()] - info_b[(q_new + 7).long()]).clamp_min(1e-3)
            cost = 0.5 * F[wname].double() * (sc.double().view(-1, 1).square())
            score = (cost / save_bits).float()

            nz = q0 != 0
            # Protect stream-B unembedding weights (0.4% of model; NP2 carries B[1..K] for free and requires len(B) >= K+2)
            if "unembedding" in wname:
                nz.zero_()
            # Guard non-MLP rows: never allow ALL weights of a non-MLP row to be stepped to 0
            # (prevents two equal all-zero key rows in non-MLP tensors during NP2 encoding)
            if ".mlp." not in wname and q0.ndim == 2:
                # For each row, forbid stepping the single highest-cost weight when |q|==1 could leave row empty:
                row_max_idx = cost.argmax(dim=1, keepdim=True)
                protect = torch.zeros_like(nz)
                protect.scatter_(1, row_max_idx, True)
                nz = nz & ~(protect & (q0.abs() == 1))

            nz_idx = nz.nonzero(as_tuple=False)  # [K, 2] or [K, ...]
            nz_scores = score[nz]
            total_nz += nz_scores.numel()
            all_scores.append(nz_scores)
            info[wname] = {
                "q0": q0,
                "sc_bf16": qmod.scale.detach().to(torch.bfloat16).cpu(),
                "orig_w": w.detach().clone(),
                "orig_s": qmod.scale.detach().clone(),
                "nz_mask": nz,
                "scores": score,
            }

    flat_scores = torch.cat(all_scores)
    print(f"Prepared 155 tensors: total stepdown-eligible non-zeros = {total_nz:,}, base entropy = {base_ent_B:,.0f} B", flush=True)
    return info, flat_scores, base_ent_B, total_nz


def apply_stepdown_(raw, qmods, info, thresh: float, extra_pass: bool = False):
    """Apply q -> q - sign(q) for all eligible weights with score <= thresh; returns ent_B and zero_masks."""
    new_ent_B = 0.0
    zero_masks = {}
    stepped_cnt = 0
    with torch.no_grad():
        for wname, _, w, qmod in qmods:
            rec = info[wname]
            step = rec["nz_mask"] & (rec["scores"] <= thresh)
            stepped_cnt += int(step.sum().item())
            q0 = rec["q0"]
            q1 = torch.where(step, torch.where(q0 > 0, q0 - 1, q0 + 1), q0)
            if extra_pass:
                # Optional 2nd step toward 0 for weights that are STILL >= 2 and very cheap
                step2 = (q1.abs() >= 2) & (rec["scores"] * 1.5 <= thresh)
                q1 = torch.where(step2, torch.where(q1 > 0, q1 - 1, q1 + 1), q1)
                stepped_cnt += int(step2.sum().item())
            new_ent_B += tensor_entropy_bytes(q1)
            w_new = q1.float() * rec["sc_bf16"].float().view(-1, 1)
            w.data.copy_(w_new.to(w.dtype).to(w.device))
            qmod.scale.data.copy_(rec["orig_s"].to(qmod.scale.device))
            zm = (q1 == 0).to(w.device)
            if "unembedding" in wname:
                zm.zero_()
            zero_masks[wname] = zm
    return new_ent_B, zero_masks, stepped_cnt


def get_teacher_baselines(cfgj, val_batches, ood_batches, dev, cache_json: str):
    if os.path.exists(cache_json):
        return json.load(open(cache_json))
    raw_t, _ = rx3a.build_model(cfgj, "qat", dev, main=False)
    rx3a.load_init(raw_t, os.path.join(HERE, "roundtrip_out", "strict_fp32.tch"), strict=False, device=dev, main=False)
    rx3a.install_mixed(raw_t, os.path.join(HERE, "roundtrip_out", "qrow.npz"), main=False)
    _, bpb_v, vtok = evaluate_val(raw_t, val_batches, dev)
    _, bpb_o, otok = evaluate_val(raw_t, ood_batches, dev)
    del raw_t
    torch.cuda.empty_cache()
    res = {"bpb_teacher_val": bpb_v, "bpb_teacher_ood": bpb_o, "vtok": vtok, "otok": otok}
    json.dump(res, open(cache_json, "w"), indent=1)
    return res


def build_zero_masks(qmods):
    """Build zero-pinning masks from current integer quantization, protecting unembedding and >=1 weight/row outside MLP."""
    zms = {}
    with torch.no_grad():
        for wname, _, w, qmod in qmods:
            q0 = qmod(w.detach(), initialize_scales_steps=None, return_ints=True)
            zm = q0 == 0
            if "unembedding" in wname:
                zm.zero_()
            elif ".mlp." not in wname and w.ndim == 2:
                max_col = w.detach().float().abs().argmax(dim=1, keepdim=True)
                zm.scatter_(1, max_col, False)
            zms[wname] = zm.to(w.device)
    return zms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="fisher_f1")
    ap.add_argument("--init-ckpt", default=os.path.join(HERE, "roundtrip_out", "strict_fp32.tch"))
    ap.add_argument("--fisher-cache", default=os.path.join(HERE, "fisher_c40.pt"))
    ap.add_argument("--ood-start-doc", type=int, default=3840)
    ap.add_argument("--fracs", default="0.10,0.20,0.30,0.40")
    ap.add_argument("--fisher-batches", type=int, default=16)
    ap.add_argument("--recover-steps", type=int, default=120)
    ap.add_argument("--anneal-start-step", type=int, default=0)
    ap.add_argument("--anneal-end-step", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--skip-stepdown", action="store_true")
    ap.add_argument("--max-init-ood-delta", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=8e-5)
    ap.add_argument("--scale-lr", type=float, default=1e-5)
    ap.add_argument("--lam-c1", type=float, default=3e-7)
    ap.add_argument("--use-teacher-kl", action="store_true")
    ap.add_argument("--phase1-only", action="store_true")
    ap.add_argument("--force-frac", type=float, default=None)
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
    print(f"[{args.name}] Clean train chunks={n_chunks:,} (docs<{args.ood_start_doc}), OOD docs={len(ood_docs):,} ({sum(int(m.sum()) for _,_,m,_,_ in ood_batches):,} tok)", flush=True)

    cfgj = json.load(open(os.path.join(HERE, "cfg_rocm_qat.json")))
    tbase = get_teacher_baselines(cfgj, val_batches, ood_batches, dev, os.path.join(HERE, "teacher_ood_baseline.json"))
    bpb_t_val, bpb_t_ood = tbase["bpb_teacher_val"], tbase["bpb_teacher_ood"]
    print(f"[{args.name}] Shipped Teacher Baseline: in_val={bpb_t_val:.5f} bpb | OOD={bpb_t_ood:.5f} bpb ({tbase['otok']:,} tok)", flush=True)

    raw, cfg = rx3a.build_model(cfgj, "qat", dev, main=False)
    rx3a.load_init(raw, args.init_ckpt, strict=False, device=dev, main=False)
    rx3a.install_mixed(raw, os.path.join(HERE, "roundtrip_out", "qrow.npz"), main=False)
    qmods = get_quantized_weight_modules(raw)

    _, bpb0_fast, _ = evaluate_val(raw, fast_val, dev)
    _, bpb0_fast_ood, _ = evaluate_val(raw, fast_ood, dev)
    _, bpb0_full, vtok = evaluate_val(raw, val_batches, dev)
    _, bpb0_ood, otok = evaluate_val(raw, ood_batches, dev)
    init_ood_delta = bpb0_ood - bpb_t_ood
    print(f"[{args.name}] Init ckpt: in_val={bpb0_full:.5f} | OOD={bpb0_ood:.5f} (vs teacher: {init_ood_delta:+.5f} bpb) | fast_ood={bpb0_fast_ood:.5f}", flush=True)
    if init_ood_delta > args.max_init_ood_delta:
        print(f"[RE-PLAN GUARD HIT] Init checkpoint OOD delta {init_ood_delta:+.5f} > +{args.max_init_ood_delta:.3f} bpb! Stopping.", flush=True)
        return

    run_root = os.path.join(HERE, "runs", args.name)
    os.makedirs(run_root, exist_ok=True)
    if args.skip_stepdown:
        sweep_rows = []
        sel_frac = 0.0
        pre_recovery_info = None
        zero_masks = build_zero_masks(qmods)
        pinned_tot = sum(int(zm.sum().item()) for zm in zero_masks.values())
        print(f"[{args.name}] --skip-stepdown: pinned {pinned_tot:,} existing zero weights; entering Phase 2 directly", flush=True)
    else:
        fisher_dict = compute_or_load_fisher(raw, X, Y, M, P, qmods, args.fisher_cache, dev, n_batches=args.fisher_batches)
        info, flat_scores, base_ent_B, total_nz = prepare_stepdown_candidates(raw, qmods, fisher_dict)

        # Phase 1 sweep evaluated on BOTH fast_val and fast_ood
        fracs = [float(x) for x in args.fracs.split(",")]
        sweep_rows = []
        print("\n=== Phase 1: Shuffled-Fisher Step-Down Sweep (fast in-val + fast OOD) ===", flush=True)
        for frac in fracs:
            thresh = float(torch.quantile(flat_scores, min(frac, 0.9999)).item())
            ent_B, _, scnt = apply_stepdown_(raw, qmods, info, thresh)
            _, bpb_fv, _ = evaluate_val(raw, fast_val, dev)
            _, bpb_fo, _ = evaluate_val(raw, fast_ood, dev)
            dc5_est = ent_B - base_ent_B
            dfv = bpb_fv - bpb0_fast
            dfo = bpb_fo - bpb0_fast_ood
            stream_ood_est = 0.50 * dfo * 487298491 / 8.0
            s_ood_est = 2.0 * dc5_est + stream_ood_est
            sweep_rows.append((frac, thresh, ent_B, dc5_est, bpb_fv, dfv, bpb_fo, dfo, s_ood_est, scnt))
            print(
                f"  frac={frac:.2f} (stepped={scnt:7,d}): est_inc_c5={dc5_est:+9,.0f} B | fast_val={dfv:+.5f} | fast_ood={dfo:+.5f} "
                f"| inc_S_ood={s_ood_est:+10,.0f} B",
                flush=True,
            )

        # Guard on incremental savings & OOD shock
        low_frac_rows = [r for r in sweep_rows if r[0] <= 0.13]
        if (all(r[3] > -100000 for r in sweep_rows) or (low_frac_rows and all(r[7] > 0.05 for r in low_frac_rows))) and args.force_frac is None:
            print("\n[RE-PLAN GUARD HIT] Shuffled Fisher sweep saved <100 KB or exceeded +0.05 bpb OOD at 0.08..0.12. Stopping.", flush=True)
            json.dump({"teacher_baseline": tbase, "init_ood": bpb0_ood, "sweep": sweep_rows}, open(os.path.join(run_root, "summary.json"), "w"), indent=1)
            return

        if args.phase1_only:
            return

        # Select best frac optimizing strict OOD S with est_inc_c5 <= -150 KB and fast_ood_delta <= +0.05
        if args.force_frac is not None:
            best = min(sweep_rows, key=lambda r: abs(r[0] - args.force_frac))
        else:
            in_band = [r for r in sweep_rows if r[3] <= -150000 and r[7] <= 0.05]
            if not in_band:
                in_band = [r for r in sweep_rows if r[3] <= -100000 and r[7] <= 0.06] or sweep_rows
            best = min(in_band, key=lambda r: r[8])

        sel_frac, sel_thresh, _, sel_dc5_est, _, _, _, sel_dfo, _, sel_cnt = best
        print(f"\n>>> Selected Fisher point: frac={sel_frac:.2f} (stepped={sel_cnt:,}, est_inc_c5={sel_dc5_est:+,.0f} B, fast_ood={sel_dfo:+.5f}) <<<", flush=True)

        ent_B, zero_masks, _ = apply_stepdown_(raw, qmods, info, sel_thresh)
        _, bpb_pre_val, _ = evaluate_val(raw, val_batches, dev)
        _, bpb_pre_ood, _ = evaluate_val(raw, ood_batches, dev)
        pre_dir = os.path.join(run_root, "step_0_pre")
        pre_c5 = os.path.join(pre_dir, f"{args.name}_pre.c5")
        exp_pre = export_np2(raw, pre_dir, pre_c5)
        dc5_pre = exp_pre["c5_bytes"] - SHIPPED_C5_BYTES
        ood_dbpb_pre = bpb_pre_ood - bpb_t_ood
        stream_ood_pre = 0.50 * ood_dbpb_pre * 487298491 / 8.0
        s_ood_pre = 2.0 * dc5_pre + stream_ood_pre
        pre_recovery_info = {"in_val": bpb_pre_val, "ood_bpb": bpb_pre_ood, "ood_delta_bpb": ood_dbpb_pre, "delta_c5": dc5_pre, "est_S_ood": s_ood_pre, **exp_pre}
        print(
            f"[{args.name} PRE-REC] in_val={bpb_pre_val:.5f} | OOD={bpb_pre_ood:.5f} ({ood_dbpb_pre:+.5f}, stream={stream_ood_pre:+,.0f} B) "
            f"| c5={exp_pre['c5_bytes']:,} B ({dc5_pre:+,} B, 2x={2*dc5_pre:+,} B) => EST_S_OOD={s_ood_pre:+,.0f} B",
            flush=True,
        )

    # Phase 2: Zero-Pinned Gentle QAT Recovery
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
        if n.endswith(".scale"):
            scale_params.append(p)
        else:
            main_params.append(p)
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
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(max(t, 0.0), 1.0)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    g = torch.Generator().manual_seed(123)
    perm = torch.randperm(n_chunks, generator=g)

    raw_teacher = None
    if args.use_teacher_kl:
        raw_teacher, _ = rx3a.build_model(cfgj, "qat", dev, main=False)
        rx3a.load_init(raw_teacher, os.path.join(HERE, "roundtrip_out", "strict_fp32.tch"), strict=False, device=dev, main=False)
        rx3a.install_mixed(raw_teacher, os.path.join(HERE, "roundtrip_out", "qrow.npz"), main=False)
        raw_teacher.eval()
        raw_teacher.cfg = dataclasses.replace(raw_teacher.cfg, gradient_checkpointing=False)
        for b in raw_teacher.blocks:
            b.cfg = raw_teacher.cfg
        for p in raw_teacher.parameters():
            p.requires_grad_(False)

    raw.train()
    tok_acc = 0
    loss_acc = 0.0
    last_rate_B = 0.0
    t_tr = time.perf_counter()
    rec_results = []
    batch_size = 8
    a0 = args.anneal_start_step if args.anneal_start_step > 0 else int(0.75 * total_steps)
    a1 = args.anneal_end_step if args.anneal_end_step > 0 else total_steps

    print(f"\n=== Phase 2: Zero-Pinned Gentle QAT Recovery (steps={total_steps}, warmup={warmup}, lr={args.lr}, scale_lr={args.scale_lr}, lam={args.lam_c1} anneal {a0}..{a1}, teacher_kl={args.use_teacher_kl}) ===", flush=True)
    for step in range(1, total_steps + 1):
        b0 = ((step - 1) * batch_size) % n_chunks
        if b0 + batch_size > n_chunks:
            perm = torch.randperm(n_chunks, generator=torch.Generator().manual_seed(123 + step))
            b0 = 0
        idx = perm[b0 : b0 + batch_size]
        xb, yb, mb, pb = X[idx].to(dev), Y[idx].to(dev), M[idx].to(dev), P[idx].to(dev)

        nt = int(mb.sum())
        if args.use_teacher_kl:
            with torch.no_grad():
                logits_t = raw_teacher.compute_logits(input_tokens=xb, priors=pb, cumulative_sequence_lengths=None, override_window_size=None)
            logits_s = raw.compute_logits(input_tokens=xb, priors=pb, cumulative_sequence_lengths=None, override_window_size=None)
            log_pt = torch.nn.functional.log_softmax(logits_t.float(), dim=-1)
            log_ps = torch.nn.functional.log_softmax(logits_s.float(), dim=-1)
            kl_tok = (log_pt.exp() * (log_pt - log_ps)).sum(dim=-1)
            loss = (kl_tok * mb.float()).sum() / max(nt, 1)
            loss_sum_val = float(loss.item()) * max(nt, 1)
        else:
            loss_sum = raw(input_tokens=xb, priors=pb, loss_mask=mb, output_tokens=yb, cumulative_sequence_lengths=None, override_window_size=None)
            loss = loss_sum / max(nt, 1)
            loss_sum_val = float(loss_sum.item())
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
        loss_acc += loss_sum_val
        if step == 1 or step % 20 == 0 or step == total_steps:
            dt = time.perf_counter() - t_tr
            tag = "kl_bpb" if args.use_teacher_kl else "train_bpb"
            print(
                f"  step {step:3d}/{total_steps}: {tag}={(loss_acc/max(tok_acc,1))/math.log(2):.5f} "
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
            stream_ood = 0.50 * ood_dbpb * 487298491 / 8.0
            s_ood = 2.0 * dc5 + stream_ood
            rec = {
                "step": step,
                "bpb_val": bpb_v,
                "delta_bpb_val": dbpb_v,
                "bpb_ood": bpb_o,
                "ood_delta_bpb": ood_dbpb,
                "est_stream_ood": stream_ood,
                "delta_c5": dc5,
                "est_S_ood": s_ood,
                **einfo,
            }
            rec_results.append(rec)
            print(
                f"[{args.name} @ step {step}] in_val={bpb_v:.5f} ({dbpb_v:+.5f}) | OOD={bpb_o:.5f} ({ood_dbpb:+.5f}, stream={stream_ood:+,.0f} B) "
                f"| c5={einfo['c5_bytes']:,} B ({dc5:+,} B, 2x={2*dc5:+,} B) => EST_S_OOD = {s_ood:+,.0f} B",
                flush=True,
            )

    json.dump({
        "teacher_baseline": tbase,
        "init_ood_bpb": bpb0_ood,
        "init_ood_delta": init_ood_delta,
        "sweep": sweep_rows,
        "selected_frac": sel_frac,
        "pre_recovery": pre_recovery_info,
        "recovery": rec_results,
    }, open(os.path.join(run_root, "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
