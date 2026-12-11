#!/usr/bin/env python3
"""Barrier-Free Active-Center Soft-Rate + C1 Snap + Teacher-KL QAT on Radeon 8060S."""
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
    get_quantized_weight_modules,
    get_teacher_baselines,
)

FULL_STREAM_BYTES = 487298491
ACTIVE_CENTERS = (-7.0, -4.0, -2.0, 0.0, 2.0, 4.0, 7.0)


@torch.no_grad()
def add_active_center_grad_(qmods, lam_active: float, tau_active: float = 1.5, chunk_elements: int = 65536) -> float:
    """Two-pass global soft-rate gradient over active centers C=[-7,-4,-2,0,2,4,7] without dead-bin barriers."""
    dev = qmods[0][2].device
    C = torch.tensor(ACTIVE_CENTERS, device=dev, dtype=torch.float32)
    counts = torch.zeros(len(ACTIVE_CENTERS), device=dev, dtype=torch.float32)

    included = [(wname, w, qmod) for wname, _, w, qmod in qmods if "unembedding" not in wname and w.ndim == 2]

    # Pass 1: accumulate global 7-bin soft counts
    for _, w, qmod in included:
        wf = w.detach().float().reshape(-1)
        sf = qmod.scale.detach().to(torch.bfloat16).float().view(-1, 1).expand_as(w).reshape(-1)
        for i in range(0, wf.numel(), chunk_elements):
            x = (wf[i : i + chunk_elements] / sf[i : i + chunk_elements]).clamp(-7.5, 7.5)
            logits = (2.0 * x[:, None] * C[None, :] - C[None, :].square()) / tau_active
            a = logits.softmax(dim=-1)
            counts.add_(a.sum(dim=0))

    p = counts / counts.sum().clamp_min(1.0)
    logp = torch.log2(p.clamp_min(1e-30))
    rate_B = float((-(counts * logp).sum()).item() / 8.0)

    # Pass 2: accumulate scaled gradient into w.grad
    for wname, w, qmod in included:
        wf = w.detach().float().reshape(-1)
        sf = qmod.scale.detach().to(torch.bfloat16).float().view(-1, 1).expand_as(w).reshape(-1)
        g_flat = torch.empty_like(wf)
        for i in range(0, wf.numel(), chunk_elements):
            sc = sf[i : i + chunk_elements]
            x = (wf[i : i + chunk_elements] / sc).clamp(-7.5, 7.5)
            logits = (2.0 * x[:, None] * C[None, :] - C[None, :].square()) / tau_active
            a = logits.softmax(dim=-1)
            E_c = (a * C[None, :]).sum(dim=-1, keepdim=True)
            g_flat[i : i + chunk_elements] = (-2.0 / tau_active) * (a * (C[None, :] - E_c) * logp[None, :]).sum(dim=-1) / sc
        assert torch.isfinite(g_flat).all(), f"Nonfinite active-center gradient in {wname}"
        add_g = (lam_active * g_flat.view_as(w)).to(w.dtype)
        if w.grad is None:
            w.grad = add_g
        else:
            w.grad.add_(add_g)

    return rate_B


@torch.no_grad()
def add_laplace_l1_grad_(qmods, lam_l1: float, eps_smooth: float = 0.25) -> float:
    """Smooth Laplace L1 shrinkage gradient across normalized integer weights x = w / scale."""
    abs_sum = 0.0
    tot_el = 0
    for wname, _, w, qmod in qmods:
        if "unembedding" in wname or w.ndim != 2:
            continue
        sf = qmod.scale.detach().to(torch.bfloat16).float().view(-1, 1)
        x = w.detach().float() / sf
        sf_div = sf.abs().clamp_min(2e-3)
        g = lam_l1 * torch.tanh(x / eps_smooth) / sf_div
        assert torch.isfinite(g).all(), f"Nonfinite L1 grad in {wname}"
        add_g = g.to(w.dtype)
        if w.grad is None:
            w.grad = add_g
        else:
            w.grad.add_(add_g)
        abs_sum += float(x.abs().sum().item())
        tot_el += w.numel()
    return abs_sum / max(tot_el, 1)


@torch.no_grad()
def print_weight_hist(qmods, tag: str):
    tot = 0
    hist = torch.zeros(17, dtype=torch.long)
    for _, _, w, qmod in qmods:
        q = qmod(w.detach(), initialize_scales_steps=None, return_ints=True).cpu().int()
        tot += q.numel()
        for v in range(-8, 9):
            hist[v + 8] += int((q == v).sum())
    c = lambda v: int(hist[v + 8])
    z = c(0)
    a1 = c(-1) + c(1)
    a2 = c(-2) + c(2)
    a3 = c(-3) + c(3)
    a4 = c(-4) + c(4)
    a56 = c(-5) + c(5) + c(-6) + c(6)
    a7 = c(-7) + c(7)
    print(
        f"  [{tag}] tot={tot:,} | z={z:,} ({100.0*z/tot:.2f}%) | |1|={a1:,} | |2|={a2:,} | "
        f"|3|={a3:,} | |4|={a4:,} | |5..6|={a56:,} | |7|={a7:,}",
        flush=True,
    )
    return {"tot": tot, "z": z, "z_pct": 100.0 * z / tot, "a1": a1, "a2": a2, "a3": a3, "a4": a4, "a56": a56, "a7": a7}


def eval_stream_delta(dc5: float, dbpb: float) -> tuple[float, float]:
    stream_b = 0.50 * dbpb * FULL_STREAM_BYTES / 8.0
    return stream_b, 2.0 * dc5 + stream_b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="bf1_active_c1_240")
    ap.add_argument("--init-ckpt", default=os.path.join(HERE, "runs", "p3_kl_polish240", "step_240", "ckpt_strict.tch"))
    ap.add_argument("--ood-start-doc", type=int, default=3840)
    ap.add_argument("--recover-steps", type=int, default=240)
    ap.add_argument("--eval-every", type=int, default=80)
    ap.add_argument("--lr", type=float, default=8e-5)
    ap.add_argument("--scale-lr", type=float, default=2e-5)
    ap.add_argument("--lam-active", type=float, default=4e-7)
    ap.add_argument("--tau-active", type=float, default=1.5)
    ap.add_argument("--lam-c1", type=float, default=8e-8)
    ap.add_argument("--lam-l1", type=float, default=0.0)
    args = ap.parse_args()

    dev = torch.device("cuda")
    ds = C40Dataset()
    ood_docs = [a for a in range(args.ood_start_doc, ds.n_docs)]
    in_val_docs = [a for a in ds.val_docs if a < args.ood_start_doc]
    train_docs_clean = [a for a in ds.train_docs if 5 <= a < args.ood_start_doc]

    ood_batches = ds.build_varlen_batches(ood_docs, max_tokens=4096, max_total_scored=262144)
    val_batches = ds.build_varlen_batches(in_val_docs, max_tokens=4096, max_total_scored=262144)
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
    zero_masks = build_zero_masks(qmods)
    pinned_init = sum(int(zm.sum().item()) for zm in zero_masks.values())

    _, bpb0_full, _ = evaluate_val(raw, val_batches, dev)
    _, bpb0_ood, _ = evaluate_val(raw, ood_batches, dev)
    print(
        f"[{args.name}] Init ckpt: in_val={bpb0_full:.5f} ({bpb0_full-bpb_t_val:+.5f}) | "
        f"OOD={bpb0_ood:.5f} ({bpb0_ood-bpb_t_ood:+.5f}) | pinned_zeros={pinned_init:,}",
        flush=True,
    )
    init_hist = print_weight_hist(qmods, "init")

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

    run_root = os.path.join(HERE, "runs", args.name)
    os.makedirs(run_root, exist_ok=True)
    perm = torch.randperm(n_chunks, generator=torch.Generator().manual_seed(123))
    raw.train()
    tok_acc = 0
    loss_acc = 0.0
    last_act_rate_B = 0.0
    last_mean_q = 0.0
    t_tr = time.perf_counter()
    rec_results = []
    batch_size = 8

    print(
        f"\n=== Barrier-Free Active-Center + Laplace-L1 + C1 Snap QAT (steps={total_steps}, lr={args.lr}, scale_lr={args.scale_lr}, "
        f"lam_act={args.lam_active} [140..190], tau={args.tau_active}, lam_l1={args.lam_l1} [140..190], lam_c1={args.lam_c1} [180..210]) ===",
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

        if step <= 140:
            lam_act_eff = args.lam_active
        elif step < 190:
            lam_act_eff = args.lam_active * float(190 - step) / 50.0
        else:
            lam_act_eff = 0.0

        if step <= 180:
            lam_c1_eff = args.lam_c1
        elif step < 210:
            lam_c1_eff = args.lam_c1 * float(210 - step) / 30.0
        else:
            lam_c1_eff = 0.0

        if step <= 140:
            lam_l1_eff = args.lam_l1
        elif step < 190:
            lam_l1_eff = args.lam_l1 * float(190 - step) / 50.0
        else:
            lam_l1_eff = 0.0

        opt.zero_grad(set_to_none=True)
        loss.backward()
        if lam_act_eff > 0.0:
            last_act_rate_B = add_active_center_grad_(qmods, lam_act_eff, args.tau_active)
        if lam_l1_eff > 0.0:
            last_mean_q = add_laplace_l1_grad_(qmods, lam_l1_eff)
        if lam_c1_eff > 0.0:
            c1_rate_v2.add_grad(raw, lam_c1_eff, step, grad_normalizer=1.0)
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

        if step == 210:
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
            print(f"  [step 210] Refreshed zero_masks cleanly: pinned {sum(int(z.sum()) for z in zero_masks.values()):,} zeros for pure KL polish", flush=True)

        tok_acc += nt
        loss_acc += float(loss.item()) * max(nt, 1)
        if step == 1 or step % 20 == 0 or step == total_steps:
            dt = time.perf_counter() - t_tr
            print(
                f"  step {step:3d}/{total_steps}: kl_bpb={(loss_acc/max(tok_acc,1))/math.log(2):.5f} "
                f"| lam_act={lam_act_eff:.1e} | lam_l1={lam_l1_eff:.1e} | lam_c1={lam_c1_eff:.1e} "
                f"| act_rate_B={last_act_rate_B:,.0f} | mean_q={last_mean_q:.3f} | tok/s={tok_acc/max(dt,1e-6):,.0f}",
                flush=True,
            )

        if step % args.eval_every == 0 or step == total_steps:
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
                f"[{args.name} @ step {step}] in_val={bpb_v:.5f} ({dbpb_v:+.5f}) | "
                f"OOD={bpb_o:.5f} ({ood_dbpb:+.5f}, stream={stream_ood:+,.0f} B) | "
                f"c5={einfo['c5_bytes']:,} B ({dc5:+,} B, 2x={2*dc5:+,} B) | pruned_mlp={einfo['pruned_mlp_total']} | "
                f"readback=True => EST_S_INVAL={s_iv:+,.0f} B | EST_S_OOD={s_ood:+,.0f} B",
                flush=True,
            )

    json.dump({
        "teacher_baseline": tbase,
        "init_hist": init_hist,
        "recovery": rec_results,
    }, open(os.path.join(run_root, "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
