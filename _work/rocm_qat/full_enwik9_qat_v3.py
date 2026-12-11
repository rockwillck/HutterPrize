#!/usr/bin/env python3
"""Prefetched streaming QAT / BF16 trainer over WSL bed_full with FastMuon and checkpoint saving (v3)."""
import os
os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
os.environ.setdefault("TFT_GEOMETRY", "poc8m_w2048")
os.environ.setdefault("ZCTX_ARM", "pkd")
os.environ.setdefault("ZCTX_SEED", "20260901")
os.environ.setdefault("PK_LAST_X0ROW", "1")
os.environ.setdefault("PK_REDIRMERGE", "1")
os.environ.setdefault("PK_SLOT_DIM", "16")

import argparse
import collections
import dataclasses
import json
import math
import queue
import sys
import threading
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

import rx3a
import c1_rate_v2
import pysrc.attention_function as af
from fastmuon import FastMuon


def install_fast_causal_sdpa_():
    """Use AOTriton flash/mem-efficient SDPA when cu_seqlens is None and T <= window_size."""
    orig_sdpa = af.sdpa_attention_function

    def fast_sdpa(args: af.AttentionFunctionArguments):
        win_ok = args.window_size is None or args.sequence_length <= int(args.window_size)
        if args.cumulative_sequence_lengths is None and win_ok:
            q = args.queries.transpose(-2, -3)
            k = args.keys.transpose(-2, -3)
            v = args.values.transpose(-2, -3)
            return F.scaled_dot_product_attention(
                query=q, key=k, value=v, attn_mask=None,
                scale=args.scale, dropout_p=args.dropout,
                is_causal=True, enable_gqa=(q.size(1) != k.size(1)),
            ).transpose(-2, -3)
        return orig_sdpa(args)

    af.sdpa_attention_function = fast_sdpa


def install_fast_quantize_():
    """Avoid per-call torch.tensor(epsilon, device=...) CPU->GPU syncs inside QuantizeFunction and PerRowQuantize."""
    import pysrc.quantization as pq

    @staticmethod
    def _fast_qf_forward(ctx, blocks, flat_scale, quant, return_ints):
        assert quant.block_size is not None
        assert quant.buckets >= 2

        input_dtype = blocks.dtype
        blocks = blocks.to(quant.arithmetic_dtype)

        assert blocks.ndim == 3
        assert flat_scale.ndim == 1
        assert blocks.size(1) == flat_scale.numel()
        assert blocks.size(2) == quant.block_size

        scale = flat_scale.unsqueeze(0).unsqueeze(-1).to(quant.scale_dtype).type_as(blocks)
        if quant.epsilon is not None:
            scale = (2 * (scale >= 0).type_as(scale) - 1) * scale.abs().clamp_min(quant.epsilon)

        scaled_blocks = blocks / scale

        if quant.buckets == 2:
            quantized_blocks = pq.nonzero_sign(scaled_blocks)
            dequantized_blocks = scale * quantized_blocks
        elif quant.buckets in (3, 4):
            n_levels, shift = pq._stretched_elastic_params(quant.buckets)
            clamped = scaled_blocks.clamp(
                -pq._STRETCHED_ELASTIC_CLIP_VAL, pq._STRETCHED_ELASTIC_CLIP_VAL
            )
            quantized_blocks = ((clamped * n_levels - shift).round() + shift) / n_levels
            dequantized_blocks = scale * quantized_blocks
        else:
            quantized_blocks = scaled_blocks.round().clamp(quant.qmin, quant.qmax)
            dequantized_blocks = scale * quantized_blocks

        ctx.save_for_backward(scaled_blocks)
        ctx.quant = quant

        if return_ints:
            return quantized_blocks.to(torch.int64)

        return dequantized_blocks.to(input_dtype)

    @staticmethod
    def _fast_per_row_forward(ctx, blocks, flat_scale, quant, qrow):
        input_dtype = blocks.dtype
        blocks = blocks.to(quant.arithmetic_dtype)
        scale = flat_scale.unsqueeze(0).unsqueeze(-1).to(quant.scale_dtype).type_as(blocks)
        if quant.epsilon is not None:
            scale = (2 * (scale >= 0).type_as(scale) - 1) * scale.abs().clamp_min(quant.epsilon)
        scaled = blocks / scale
        q = qrow.view(1, -1, 1).type_as(scaled)
        quantized = torch.maximum(torch.minimum(scaled.round(), q), -q)
        ctx.save_for_backward(scaled, q)
        ctx.quant = quant
        return (scale * quantized).to(input_dtype)

    pq.QuantizeFunction.forward = _fast_qf_forward
    rx3a.PerRowQuantize.forward = _fast_per_row_forward


install_fast_causal_sdpa_()
install_fast_quantize_()
from batched_c1_qat import (
    SHIPPED_C5_BYTES,
    clamp_all_scales_,
    evaluate_val,
    export_np2,
)
from fisher_stepdown_qat import (
    build_zero_masks,
    get_quantized_weight_modules,
)
from active_center_qat import (
    add_laplace_l1_grad_,
    eval_stream_delta,
    print_weight_hist,
)
from full_enwik9_qat_v2 import (
    BED_FULL_WSL,
    BedFullDataset,
    StreamingChunkSampler,
    apply_aligned_mlp_prune_,
    eval_hidden_cos,
    get_strat_teacher_baseline,
)


class PrefetchSampler:
    """Background-thread prefetcher + chunk reservoir shuffle overlapping WSL 9P reads with GPU compute."""

    def __init__(self, inner: StreamingChunkSampler, batch_size: int, max_prefetch: int = 4, pool_size: int = 192, seed: int = 123):
        self.inner = inner
        self.batch_size = int(batch_size)
        self.pool_size = max(int(pool_size), self.batch_size * 4)
        self.rng = np.random.default_rng(int(seed) + 999)
        self._pool: list[tuple] = []
        self.q: queue.Queue = queue.Queue(maxsize=max_prefetch)
        self._stop = threading.Event()
        self._err: BaseException | None = None
        self.epoch = inner.epoch
        self._thr = threading.Thread(target=self._worker, daemon=True)
        self._thr.start()

    def _refill_pool(self):
        while len(self._pool) < self.pool_size:
            while not self.inner.ready:
                self.inner._emit_from_doc(self.inner._next_doc())
            while self.inner.ready and len(self._pool) < self.pool_size * 2:
                self._pool.append(self.inner.ready.popleft())

    def _next_shuffled_batch(self):
        self._refill_pool()
        idxs = self.rng.choice(len(self._pool), size=self.batch_size, replace=False)
        xs, ys, ms, ps = [], [], [], []
        # Pop in descending index order for O(1) swap-pop removal
        for idx in sorted(idxs.tolist(), reverse=True):
            last = self._pool.pop()
            if idx < len(self._pool):
                x, y, m, p = self._pool[idx]
                self._pool[idx] = last
            else:
                x, y, m, p = last
            xs.append(x)
            ys.append(y)
            ms.append(m)
            ps.append(p)
        return torch.stack(xs, dim=0), torch.stack(ys, dim=0), torch.stack(ms, dim=0), torch.stack(ps, dim=0)

    def _worker(self):
        try:
            while not self._stop.is_set():
                batch = self._next_shuffled_batch()
                ep = self.inner.epoch
                while not self._stop.is_set():
                    try:
                        self.q.put((batch, ep), timeout=0.2)
                        break
                    except queue.Full:
                        continue
        except BaseException as e:
            self._err = e
            self.q.put((None, self.inner.epoch))

    def next_batch(self):
        if self._err is not None:
            raise self._err
        batch, ep = self.q.get()
        if batch is None and self._err is not None:
            raise self._err
        self.epoch = ep
        return batch

    def close(self):
        self._stop.set()


def save_ckpt(raw, path: str):
    sd = {k: v.detach().cpu() for k, v in raw.state_dict().items()}
    torch.save(sd, path)


def build_optimizers(
    raw,
    opt_name: str,
    lr: float,
    scale_lr: float,
    total_steps: int,
    warmup_steps: int | None = None,
    eta_min: float = 0.10,
    freeze_names: set[str] | None = None,
):
    scale_params, muon_params, adam_params = [], [], []
    for n, p in raw.named_parameters():
        if freeze_names and n in freeze_names:
            p.requires_grad_(False)
            continue
        p.requires_grad_(True)
        if n.endswith(".scale"):
            scale_params.append(p)
        elif opt_name == "fastmuon" and n.startswith("blocks.") and p.ndim == 2:
            muon_params.append(p)
        else:
            adam_params.append(p)

    all_params = muon_params + adam_params + scale_params
    adam_groups = [{"params": adam_params, "lr": lr, "weight_decay": 0.0}]
    if scale_params:
        adam_groups.append({"params": scale_params, "lr": scale_lr, "weight_decay": 0.0})

    opts = [torch.optim.AdamW(adam_groups, betas=(0.95, 0.99))]
    if muon_params:
        opts.append(
            FastMuon(
                muon_params,
                lr=lr,
                weight_decay=0.0,
                momentum=0.95,
                adjust_lr_fn="match_rms_adamw",
            )
        )

    warmup = warmup_steps if warmup_steps is not None else min(48, max(total_steps // 16, 1))

    def lr_lambda(step_idx: int) -> float:
        if step_idx < warmup:
            return float(step_idx + 1) / float(warmup)
        t = (step_idx - warmup) / float(max(total_steps - warmup, 1))
        return eta_min + (1.0 - eta_min) * 0.5 * (1.0 + math.cos(math.pi * min(max(t, 0.0), 1.0)))

    scheds = [torch.optim.lr_scheduler.LambdaLR(o, lr_lambda) for o in opts]
    return opts, scheds, all_params, len(muon_params), len(adam_params), len(scale_params)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bed-dir", default=BED_FULL_WSL)
    ap.add_argument("--name", default="v11_test")
    ap.add_argument("--phase", choices=["qat", "bf16"], default="qat")
    ap.add_argument("--opt", choices=["fastmuon", "adamw"], default="fastmuon")
    ap.add_argument("--init-ckpt", default=os.path.join(HERE, "roundtrip_out", "strict_fp32.tch"))
    ap.add_argument("--qrow-npz", default=os.path.join(HERE, "roundtrip_out", "qrow.npz"))
    ap.add_argument("--q2-frac", type=float, default=0.0)
    ap.add_argument("--q3-frac", type=float, default=0.0)
    ap.add_argument("--mlp-prune", type=float, default=0.0)
    ap.add_argument("--max-prune-layer", type=int, default=16)
    ap.add_argument("--export-v6", action="store_true")
    ap.add_argument("--fisher-cache", default=os.path.join(HERE, "fisher_shuf48.pt"))
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--eval-every", type=int, default=125)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--eval-docs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--scale-lr", type=float, default=5e-5)
    ap.add_argument("--kl-weight", type=float, default=0.0)
    ap.add_argument("--hid-weight", type=float, default=0.0)
    ap.add_argument("--lam-c1", type=float, default=0.0)
    ap.add_argument("--lam-l1", type=float, default=0.0)
    ap.add_argument("--anneal-start", type=int, default=999999)
    ap.add_argument("--anneal-end", type=int, default=999999)
    ap.add_argument("--c1-every", type=int, default=1)
    ap.add_argument("--train-eval-docs", type=int, default=64)
    ap.add_argument("--base-scales-ckpt", nargs="?", const="", default=os.path.join(HERE, "roundtrip_out", "strict_fp32.tch"))
    ap.add_argument("--pin-zeros", action="store_true")
    ap.add_argument("--include-all-docs", action="store_true")
    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args()

    t0 = time.perf_counter()
    ds = BedFullDataset(bed_dir=args.bed_dir)
    n_ev = min(args.eval_docs, max(ds.n_docs - 5, 1))
    ev_raw = np.linspace(5, ds.n_docs - 1, n_ev, dtype=int).tolist()
    val_docs_strat = list(dict.fromkeys(ev_raw))
    val_set = set(val_docs_strat)
    train_docs = [a for a in range(0, ds.n_docs) if args.include_all_docs or a not in val_set]

    base_sampler = StreamingChunkSampler(
        ds, train_docs, seq_len=args.seq_len, seed=args.seed, priority_docs=None
    )
    sampler = PrefetchSampler(base_sampler, batch_size=args.batch_size, max_prefetch=4, pool_size=192, seed=args.seed)
    print(
        f"[{args.name}] phase={args.phase} opt={args.opt} B={args.batch_size} T={args.seq_len} "
        f"(n_docs={ds.n_docs:,}, train_docs={len(train_docs):,}, strat_val_docs={len(val_docs_strat):,}) "
        f"loaded in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )

    dev = torch.device("cuda")
    val_batches_strat = ds.build_varlen_batches(val_docs_strat, max_tokens=4096, max_total_scored=262144)
    train_batches_eval = None
    if args.train_eval_docs > 0 and train_docs:
        n_tr_ev = min(args.train_eval_docs, len(train_docs))
        tr_ev = [train_docs[i] for i in np.linspace(0, len(train_docs) - 1, n_tr_ev, dtype=int).tolist()]
        train_batches_eval = ds.build_varlen_batches(list(dict.fromkeys(tr_ev)), max_tokens=4096, max_total_scored=131072)
    cache_json = os.path.join(HERE, "teacher_strat_baseline_bed_full_c32.json")

    cfgj = json.load(open(os.path.join(HERE, "cfg_rocm_qat.json")))
    use_teacher = (args.kl_weight > 0.0 or args.hid_weight > 0.0)
    raw_teacher = None
    if use_teacher or not os.path.exists(cache_json):
        raw_teacher, _ = rx3a.build_model(cfgj, "qat", dev, main=False)
        rx3a.load_init(raw_teacher, os.path.join(HERE, "roundtrip_out", "strict_fp32.tch"), strict=False, device=dev, main=False)
        rx3a.install_mixed(raw_teacher, os.path.join(HERE, "roundtrip_out", "qrow.npz"), main=False)
        raw_teacher.eval()
        raw_teacher.cfg = dataclasses.replace(raw_teacher.cfg, gradient_checkpointing=False)
        for b in raw_teacher.blocks:
            b.cfg = raw_teacher.cfg
        for p in raw_teacher.parameters():
            p.requires_grad_(False)

    tbase = get_strat_teacher_baseline(cfgj, val_batches_strat, dev, cache_json, raw_teacher=raw_teacher)
    bpb_t_strat = tbase["bpb_teacher_strat"]
    if not use_teacher and raw_teacher is not None:
        del raw_teacher
        raw_teacher = None
        torch.cuda.empty_cache()

    print(f"[{args.name}] C=32 Strat Teacher Baseline ({tbase['tok_strat']:,} tok): {bpb_t_strat:.5f} bpb", flush=True)

    raw, _ = rx3a.build_model(cfgj, args.phase, dev, main=False)
    if (
        args.phase == "qat"
        and args.base_scales_ckpt
        and os.path.exists(args.base_scales_ckpt)
        and os.path.abspath(args.init_ckpt) != os.path.abspath(args.base_scales_ckpt)
    ):
        print(f"[{args.name}] Loading base scales from {args.base_scales_ckpt}", flush=True)
        rx3a.load_init(raw, args.base_scales_ckpt, strict=False, device=dev, main=False)
    rx3a.load_init(raw, args.init_ckpt, strict=False, device=dev, main=False)

    qmods = []
    mlp_zero_masks = {}
    dead_by_layer = {}
    zero_masks = None

    if args.phase == "qat":
        rx3a.install_mixed(raw, args.qrow_npz, main=False)
        qmods = get_quantized_weight_modules(raw)
        if args.mlp_prune > 0.0 or args.q2_frac > 0.0 or args.q3_frac > 0.0:
            fisher_dict = torch.load(args.fisher_cache, map_location="cpu", weights_only=True)
        if args.mlp_prune > 0.0:
            from barrier_mlp_qat import prepare_mlp_prune_candidates
            m_info, m_costs, _, _ = prepare_mlp_prune_candidates(raw, qmods, fisher_dict, min_keep_per_layer=128)
            dead_by_layer, total_pruned, pruned_per_layer, mlp_zero_masks = apply_aligned_mlp_prune_(
                qmods, m_info, m_costs, args.mlp_prune, align=16, min_keep_per_layer=128, max_prune_layer=args.max_prune_layer
            )
            print(f"[{args.name}] Pruned {total_pruned:,}/16,384 MLP neurons: {pruned_per_layer}", flush=True)
        if args.q2_frac > 0.0 or args.q3_frac > 0.0:
            from qrow_fisher_qat import (
                apply_q2_q3_frac_,
                apply_q3_frac_,
                count_qrow,
                prepare_q2_row_candidates,
                prepare_q3_row_candidates,
                snapshot_state_with_qrow,
            )
            orig_state = snapshot_state_with_qrow(qmods)
            row_info_q3, flat_q3, base_ent_B = prepare_q3_row_candidates(qmods, fisher_dict)
            if dead_by_layer:
                kept = []
                for wname, _, _, _ in qmods:
                    el = row_info_q3[wname]["elig"]
                    if wname.startswith("blocks.") and wname.endswith(".mlp.up.weight"):
                        el = el & (~dead_by_layer[int(wname.split(".")[1])])
                        row_info_q3[wname]["elig"] = el
                    if el.any():
                        kept.append(row_info_q3[wname]["row_score"][el])
                flat_q3 = torch.cat(kept)
            if args.q2_frac > 0.0:
                row_info_q2, flat_q2, _ = prepare_q2_row_candidates(qmods, fisher_dict)
                if dead_by_layer:
                    kept2 = []
                    for wname, _, _, _ in qmods:
                        el = row_info_q2[wname]["elig"]
                        if wname.startswith("blocks.") and wname.endswith(".mlp.up.weight"):
                            el = el & (~dead_by_layer[int(wname.split(".")[1])])
                            row_info_q2[wname]["elig"] = el
                        if el.any():
                            kept2.append(row_info_q2[wname]["row_score"][el])
                    flat_q2 = torch.cat(kept2)
                est_ent_B, q2_r, q3_r, q2_w, q3_w = apply_q2_q3_frac_(
                    qmods, orig_state, row_info_q3, flat_q3, row_info_q2, flat_q2, args.q2_frac, args.q3_frac
                )
                print(
                    f"[{args.name}] Applied q2={args.q2_frac:.2f}, q3={args.q3_frac:.2f}: "
                    f"q2={q2_r:,} ({q2_w:.1f}%), q3={q3_r:,} ({q3_w:.1f}%), est_inc={est_ent_B-base_ent_B:+,.0f} B, qrow={count_qrow(qmods)}",
                    flush=True,
                )
            else:
                est_ent_B, q3_r, q3_w, _ = apply_q3_frac_(qmods, orig_state, row_info_q3, flat_q3, args.q3_frac)
                print(
                    f"[{args.name}] Applied q3={args.q3_frac:.2f}: q3={q3_r:,} ({q3_w:.1f}%), "
                    f"est_inc={est_ent_B-base_ent_B:+,.0f} B, qrow={count_qrow(qmods)}",
                    flush=True,
                )
        zero_masks = build_zero_masks(qmods) if args.pin_zeros else None
        if mlp_zero_masks:
            if zero_masks is None:
                zero_masks = {wn: torch.zeros_like(w.data, dtype=torch.bool) for wn, _, w, _ in qmods}
            for wn, mm in mlp_zero_masks.items():
                zero_masks[wn] = zero_masks[wn] | mm

    _, bpb0_strat, _ = evaluate_val(raw, val_batches_strat, dev)
    init_hcos = eval_hidden_cos(raw, raw_teacher, val_batches_strat[:4], dev)
    hcos_msg = f" | cos_xn={init_hcos['cos_xn']:.5f}" if init_hcos else ""
    print(f"[{args.name}] Init strat_val={bpb0_strat:.5f} ({bpb0_strat - bpb_t_strat:+.5f} bpb){hcos_msg}", flush=True)
    init_hist = print_weight_hist(qmods, "init") if args.phase == "qat" else None

    run_root = os.path.join(HERE, "runs", args.name)
    os.makedirs(run_root, exist_ok=True)
    best_ckpt_path = os.path.join(run_root, "best.tch")

    if args.phase == "qat" and args.lam_c1 > 0.0:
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

    total_steps = args.steps
    opts, scheds, all_params, n_muon, n_adam, n_scl = build_optimizers(
        raw, args.opt, args.lr, args.scale_lr, total_steps
    )
    print(
        f"[{args.name}] Optimizers: {args.opt} (muon={n_muon}, adam={n_adam}, scale={n_scl}) | "
        f"lr={args.lr}, scale_lr={args.scale_lr}, kl_w={args.kl_weight}, hid_w={args.hid_weight}",
        flush=True,
    )

    raw.train()
    tok_acc = 0
    loss_acc = 0.0
    last_kl = last_nll = last_mxn = last_mhsc = 0.0
    t_tr = time.perf_counter()
    rec_results = []
    best_score = 1e18
    a0, a1 = args.anneal_start, args.anneal_end

    hid_cache = {}
    capture_hid = [False]
    hid_hooks = []
    if args.hid_weight > 0.0:
        assert raw_teacher is not None
        def _cap(key):
            def _fn(_mod, args_in):
                if capture_hid[0]:
                    hid_cache[key] = args_in[0]
            return _fn
        hid_hooks.append(raw_teacher.blocks[-1].mlp.register_forward_pre_hook(_cap("hsc_t")))
        hid_hooks.append(raw_teacher.unembedding.register_forward_pre_hook(_cap("xn_t")))
        hid_hooks.append(raw.blocks[-1].mlp.register_forward_pre_hook(_cap("hsc_s")))
        hid_hooks.append(raw.unembedding.register_forward_pre_hook(_cap("xn_s")))

    try:
      consec_nan = 0
      for step in range(1, total_steps + 1):
        xb, yb, mb, pb = sampler.next_batch()
        xb, yb, mb, pb = xb.to(dev, non_blocking=True), yb.to(dev, non_blocking=True), mb.to(dev, non_blocking=True), pb.to(dev, non_blocking=True)
        nt = int(mb.sum())

        if use_teacher:
            capture_hid[0] = (args.hid_weight > 0.0)
            try:
                with torch.no_grad():
                    logits_t = raw_teacher.compute_logits(input_tokens=xb, priors=pb, cumulative_sequence_lengths=None, override_window_size=None)
                logits_s = raw.compute_logits(input_tokens=xb, priors=pb, cumulative_sequence_lengths=None, override_window_size=None)
            finally:
                capture_hid[0] = False

            log_pt = F.log_softmax(logits_t.float(), dim=-1)
            log_ps = F.log_softmax(logits_s.float(), dim=-1)
            mf = mb.float()
            kl_loss = ((log_pt.exp() * (log_pt - log_ps)).sum(dim=-1) * mf).sum() / max(nt, 1)
            nll_tok = F.nll_loss(log_ps.view(-1, log_ps.size(-1)), yb.view(-1).long(), reduction="none").view_as(mf)
            nll_loss = (nll_tok * mf).sum() / max(nt, 1)
            last_kl = float(kl_loss.item())
            last_nll = float(nll_loss.item())
            if args.kl_weight <= 0.0:
                loss = nll_loss
            elif args.kl_weight < 1.0:
                loss = args.kl_weight * kl_loss + (1.0 - args.kl_weight) * nll_loss
            else:
                loss = kl_loss

            if args.hid_weight > 0.0:
                mf_h = mf.unsqueeze(-1)
                denom_h = max(nt, 1) * hid_cache["xn_s"].size(-1)
                mse_xn = ((hid_cache["xn_s"].float() - hid_cache["xn_t"].float()).pow(2) * mf_h).sum() / denom_h
                mse_sc = ((hid_cache["hsc_s"].float() - hid_cache["hsc_t"].float()).pow(2) * mf_h).sum() / denom_h
                last_mxn = float(mse_xn.item())
                last_mhsc = float(mse_sc.item())
                loss = loss + args.hid_weight * (mse_xn + mse_sc)
        else:
            loss_sum = raw(input_tokens=xb, priors=pb, loss_mask=mb, output_tokens=yb, cumulative_sequence_lengths=None, override_window_size=None)
            loss = loss_sum / max(nt, 1)
            last_nll = float(loss.item())

        if not torch.isfinite(loss):
            consec_nan += 1
            print(f"  [warn] skipping non-finite loss at step {step} (consec={consec_nan})", flush=True)
            hid_cache.clear()
            for o in opts:
                o.zero_grad(set_to_none=True)
            assert consec_nan < 5, f"Aborting: {consec_nan} consecutive non-finite losses at step {step}"
            continue
        consec_nan = 0

        decay = 1.0 if step <= a0 else (float(a1 - step) / float(max(a1 - a0, 1)) if step < a1 else 0.0)
        lam_c1_eff = args.lam_c1 * decay
        lam_l1_eff = args.lam_l1 * decay

        for o in opts:
            o.zero_grad(set_to_none=True)
        loss.backward()
        hid_cache.clear()

        if args.phase == "qat" and lam_c1_eff > 0.0 and (step % max(args.c1_every, 1) == 0):
            saved_unemb = [
                (w, w.grad.clone() if w.grad is not None else None)
                for wname, _, w, _ in qmods
                if "unembedding" in wname
            ]
            c1_rate_v2.add_grad(raw, lam_c1_eff * max(args.c1_every, 1), step, grad_normalizer=1.0)
            for w, prev_g in saved_unemb:
                if prev_g is None:
                    w.grad = None
                else:
                    w.grad.copy_(prev_g)
        if args.phase == "qat" and lam_l1_eff > 0.0:
            add_laplace_l1_grad_(qmods, lam_l1_eff)
        if zero_masks is not None:
            for wname, _, w, _ in qmods:
                if w.grad is not None:
                    w.grad[zero_masks[wname]] = 0.0

        torch.nn.utils.clip_grad_norm_(all_params, 1.0)
        for o in opts:
            o.step()
        for sc in scheds:
            sc.step()

        if zero_masks is not None:
            with torch.no_grad():
                for wname, _, w, _ in qmods:
                    w.data[zero_masks[wname]] = 0.0
        if args.phase == "qat":
            clamp_all_scales_(raw, min_scale=1e-5)

        tok_acc += nt
        loss_acc += float(loss.item()) * max(nt, 1)
        if step == 1 or step % 25 == 0 or step == total_steps:
            dt = time.perf_counter() - t_tr
            hid_str = f" | kl={last_kl:.4f} nll={last_nll:.4f} mxn={last_mxn:.4f}" if use_teacher else f" | nll={last_nll:.4f}"
            print(
                f"  step {step:4d}/{total_steps}: obj_bpb={(loss_acc/max(tok_acc,1))/math.log(2):.5f}{hid_str} "
                f"| ep={sampler.epoch} | tok/s={tok_acc/max(dt,1e-6):,.0f}",
                flush=True,
            )

        if step % args.eval_every == 0 or step == total_steps:
            _, bpb_s, _ = evaluate_val(raw, val_batches_strat, dev)
            bpb_tr = evaluate_val(raw, train_batches_eval, dev)[1] if train_batches_eval else None
            hcos = eval_hidden_cos(raw, raw_teacher, val_batches_strat[:4], dev)
            raw.train()
            dbpb_s = bpb_s - bpb_t_strat
            tr_msg = f" train={bpb_tr:.5f}" if bpb_tr is not None else ""
            tr_rec = {"bpb_train_sample": bpb_tr} if bpb_tr is not None else {}

            if args.phase == "bf16":
                stream_s, _ = eval_stream_delta(0, dbpb_s)
                is_best = bpb_s < best_score
                if is_best:
                    best_score = bpb_s
                    save_ckpt(raw, best_ckpt_path)
                rec = {
                    "step": step,
                    "bpb_strat": bpb_s,
                    **tr_rec,
                    "delta_bpb_strat": dbpb_s,
                    "est_stream_strat": stream_s,
                    "tok_per_s": tok_acc / max(time.perf_counter() - t_tr, 1e-6),
                    "is_best": is_best,
                }
                rec_results.append(rec)
                print(
                    f"[{args.name} @ step {step}] strat_bpb={bpb_s:.5f}{tr_msg} ({dbpb_s:+.5f}, stream={stream_s:+,.0f} B) "
                    f"| best={'YES' if is_best else 'no'} | tok/s={rec['tok_per_s']:,.0f}",
                    flush=True,
                )
            else:
                hist = print_weight_hist(qmods, f"step {step}")
                sdir = os.path.join(run_root, f"step_{step}")
                if args.export_v6:
                    import np2_v6
                    oc_path = os.path.join(sdir, f"{args.name}_s{step}.c6")
                    einfo = np2_v6.export_np2_v6(raw, sdir, oc_path)
                else:
                    oc_path = os.path.join(sdir, f"{args.name}_s{step}.c5")
                    einfo = export_np2(raw, sdir, oc_path)
                dc5 = einfo["c5_bytes"] - SHIPPED_C5_BYTES
                stream_s, s_strat = eval_stream_delta(dc5, dbpb_s)
                is_best = s_strat < best_score
                if is_best:
                    best_score = s_strat
                    save_ckpt(raw, best_ckpt_path)
                rec = {
                    "step": step,
                    "hist": hist,
                    "bpb_strat": bpb_s,
                    **tr_rec,
                    "delta_bpb_strat": dbpb_s,
                    "est_stream_strat": stream_s,
                    "delta_c5": dc5,
                    "EST_S_STRAT": s_strat,
                    "tok_per_s": tok_acc / max(time.perf_counter() - t_tr, 1e-6),
                    "is_best": is_best,
                    "readback": True,
                    **(hcos if hcos else {}),
                    **einfo,
                }
                rec_results.append(rec)
                ctag = "c6" if args.export_v6 else "c5"
                print(
                    f"[{args.name} @ step {step}] strat_bpb={bpb_s:.5f}{tr_msg} ({dbpb_s:+.5f}, stream={stream_s:+,.0f} B) | "
                    f"{ctag}={einfo['c5_bytes']:,} B ({dc5:+,} B, 2x={2*dc5:+,} B) | "
                    f"EST_S_STRAT = {s_strat:+,.0f} B | best={'YES' if is_best else 'no'}",
                    flush=True,
                )

            json.dump({
                "bed_dir": args.bed_dir,
                "phase": args.phase,
                "opt": args.opt,
                "batch_size": args.batch_size,
                "teacher_baseline": tbase,
                "init_hist": init_hist,
                "recovery": rec_results,
            }, open(os.path.join(run_root, "summary.json"), "w"), indent=1)
    finally:
        sampler.close()
        for hk in hid_hooks:
            hk.remove()


if __name__ == "__main__":
    main()
