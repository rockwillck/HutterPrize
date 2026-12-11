#!/usr/bin/env python3
"""Stateful uncut-document TBPTT QAT / BF16 trainer over WSL bed_full (v4).

Fixes the cold-start mid-document slicing bug of v2/v3 by carrying KDA S, causal_conv1d
tails, W=2048 KV caches, and RoPE offsets across consecutive [B, 2048] chunks of each
document, resetting individual slots cleanly at document boundaries, and evaluating on
100% uncut documents (strat_uncut + front_uncut) with the empirically calibrated alpha=0.68
cmix transfer factor.
"""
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
import queue
import sys
import threading
import time
import types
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
from batched_c1_qat import SHIPPED_C5_BYTES, clamp_all_scales_, export_np2
from fisher_stepdown_qat import build_zero_masks, get_quantized_weight_modules
from active_center_qat import add_laplace_l1_grad_, print_weight_hist
from full_enwik9_qat_v2 import BED_FULL_WSL, BedFullDataset, apply_aligned_mlp_prune_
from full_enwik9_qat_v3 import build_optimizers, install_fast_quantize_, save_ckpt
import stateful_tf1 as stf

# Empirically calibrated cmix transfer on enwik9 full stream (60,912,311 tokens * ~0.68)
CMIX_FULL_TOKENS = 60_912_311.0
CMIX_ALPHA = 0.68
CMIX_BYTES_PER_BPB = CMIX_FULL_TOKENS * CMIX_ALPHA  # ~41,420,371 B / bpb

install_fast_quantize_()


def find_front_docs(ds: BedFullDataset, lo: int = 18932807, hi: int = 35000000, max_docs: int = 32) -> list[int]:
    src = np.asarray(ds.R["src"])
    starts = ds.doc_row_starts
    picked = []
    for a in range(ds.n_docs):
        r0 = int(starts[a])
        r1 = int(starts[a + 1])
        sub_s = src[r0:r1]
        pos = sub_s[sub_s >= 0]
        if len(pos) == 0:
            continue
        s0 = int(pos[0])
        if s0 > hi:
            break
        if s0 >= lo:
            picked.append(a)
    if len(picked) > max_docs:
        idxs = np.linspace(0, len(picked) - 1, max_docs, dtype=int).tolist()
        picked = [picked[i] for i in dict.fromkeys(idxs)]
    return picked


def eval_uncut_s_delta(dc_bytes: int, delta_bpb_strat: float) -> tuple[float, float]:
    stream_delta = delta_bpb_strat * CMIX_BYTES_PER_BPB
    return stream_delta, 2.0 * dc_bytes + stream_delta


def _sync_frozen_weights_(qmods) -> None:
    """Sync underlying float weights to scale * frozen_q_int before export/save."""
    with torch.no_grad():
        for _, _, w, qm in qmods:
            sc = qm.scale.detach().view(1, -1, 1).to(qm.quant.scale_dtype).float()
            blocks = qm.reshape_input(w.data)
            w.data.copy_((sc * qm.frozen_q_int.view_as(blocks)).to(w.data.dtype).view_as(w.data))


class StatefulDocStreamSampler:
    """Background-prefetched B-slot document cursor producing [B, chunk_len] batches + reset_mask."""

    def __init__(self, ds: BedFullDataset, doc_ids: list[int], batch_size: int, seq_len: int = 2048, seed: int = 123, max_prefetch: int = 4):
        self.ds = ds
        self.doc_ids = np.array(doc_ids, dtype=np.int64)
        self.batch_size = int(batch_size)
        self.seq_len = int(seq_len)
        self.rng = np.random.default_rng(int(seed))
        self.order = self.rng.permutation(len(self.doc_ids))
        self.ord_pos = 0
        self.epoch = 0

        self.prior0_row = torch.from_numpy(ds.prior0).to(dtype=torch.float16)
        self._slots: list[tuple | None] = [None] * self.batch_size
        self._pos = [0] * self.batch_size
        self._reset_next = [True] * self.batch_size

        self.q: queue.Queue = queue.Queue(maxsize=max_prefetch)
        self._stop = threading.Event()
        self._err: BaseException | None = None
        self._thr = threading.Thread(target=self._worker, daemon=True)
        self._thr.start()

    def _next_doc_id(self) -> int:
        if self.ord_pos >= len(self.order):
            self.epoch += 1
            self.order = self.rng.permutation(len(self.doc_ids))
            self.ord_pos = 0
        did = int(self.doc_ids[self.order[self.ord_pos]])
        self.ord_pos += 1
        return did

    def _load_slot(self, s: int):
        did = self._next_doc_id()
        x, y, m, p = self.ds.doc_arrays(did)
        self._slots[s] = (
            np.ascontiguousarray(x),
            np.ascontiguousarray(y.astype(np.int64)),
            np.ascontiguousarray(m),
            np.ascontiguousarray(p),
            len(x),
        )
        self._pos[s] = 0

    def _build_next_batch(self):
        B, T = self.batch_size, self.seq_len
        for s in range(B):
            if self._slots[s] is None:
                self._load_slot(s)

        reset_mask = torch.tensor(self._reset_next, dtype=torch.bool)
        xb = torch.zeros((B, T), dtype=torch.int64)
        yb = torch.zeros((B, T), dtype=torch.int64)
        mb = torch.zeros((B, T), dtype=torch.bool)
        pb = self.prior0_row.view(1, 1, -1).expand(B, T, -1).clone()

        next_reset = [False] * B
        for s in range(B):
            x, y, m, p, L = self._slots[s]
            pos = self._pos[s]
            take = min(T, L - pos)
            xb[s, :take] = torch.from_numpy(x[pos : pos + take])
            yb[s, :take] = torch.from_numpy(y[pos : pos + take])
            mb[s, :take] = torch.from_numpy(m[pos : pos + take])
            pb[s, :take] = torch.from_numpy(p[pos : pos + take])
            pos += take
            if pos >= L:
                self._load_slot(s)
                next_reset[s] = True
            else:
                self._pos[s] = pos

        self._reset_next = next_reset
        return xb, yb, mb, pb, reset_mask

    def _worker(self):
        try:
            while not self._stop.is_set():
                batch = self._build_next_batch()
                ep = self.epoch
                while not self._stop.is_set():
                    try:
                        self.q.put((batch, ep), timeout=0.2)
                        break
                    except queue.Full:
                        continue
        except BaseException as e:
            self._err = e
            self.q.put((None, self.epoch))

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


def get_uncut_teacher_baseline(ds, val_docs_strat, val_docs_front, val_cache, dev, cache_json: str, raw_teacher=None, cfgj=None):
    if os.path.exists(cache_json):
        return json.load(open(cache_json))
    own = raw_teacher is None
    if own:
        raw_teacher, _ = rx3a.build_model(cfgj, "qat", dev, main=False)
        rx3a.load_init(raw_teacher, os.path.join(HERE, "roundtrip_out", "strict_fp32.tch"), strict=False, device=dev, main=False)
        rx3a.install_mixed(raw_teacher, os.path.join(HERE, "roundtrip_out", "qrow.npz"), main=False)
    raw_teacher.eval()
    _, bpb_s, tok_s = stf.evaluate_uncut_stateful(raw_teacher, ds, val_docs_strat, dev, chunk_len=2048, batch_size=8, doc_cache=val_cache)
    _, bpb_f, tok_f = stf.evaluate_uncut_stateful(raw_teacher, ds, val_docs_front, dev, chunk_len=2048, batch_size=8, doc_cache=val_cache)
    if own:
        del raw_teacher
        torch.cuda.empty_cache()
    res = {
        "bpb_teacher_strat": bpb_s,
        "tok_strat": tok_s,
        "bpb_teacher_front": bpb_f,
        "tok_front": tok_f,
    }
    json.dump(res, open(cache_json, "w"), indent=1)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bed-dir", default=BED_FULL_WSL)
    ap.add_argument("--name", default="v14_test")
    ap.add_argument("--phase", choices=["qat", "bf16"], default="qat")
    ap.add_argument("--opt", choices=["fastmuon", "adamw"], default="adamw")
    ap.add_argument("--init-ckpt", default=os.path.join(HERE, "roundtrip_out", "strict_fp32.tch"))
    ap.add_argument("--qrow-npz", default=os.path.join(HERE, "roundtrip_out", "qrow.npz"))
    ap.add_argument("--q2-frac", type=float, default=0.0)
    ap.add_argument("--q3-frac", type=float, default=0.0)
    ap.add_argument("--mlp-prune", type=float, default=0.0)
    ap.add_argument("--max-prune-layer", type=int, default=16)
    ap.add_argument("--export-v6", action="store_true")
    ap.add_argument("--fisher-cache", default=os.path.join(HERE, "fisher_shuf48.pt"))
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--eval-docs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=4e-5)
    ap.add_argument("--scale-lr", type=float, default=2e-5)
    ap.add_argument("--kl-weight", type=float, default=0.30)
    ap.add_argument("--hid-weight", type=float, default=0.20)
    ap.add_argument("--lam-c1", type=float, default=5e-9)
    ap.add_argument("--lam-l1", type=float, default=0.0)
    ap.add_argument("--anneal-start", type=int, default=450)
    ap.add_argument("--anneal-end", type=int, default=580)
    ap.add_argument("--c1-every", type=int, default=4)
    ap.add_argument("--base-scales-ckpt", nargs="?", const="", default=os.path.join(HERE, "roundtrip_out", "strict_fp32.tch"))
    ap.add_argument("--pin-zeros", action="store_true")
    ap.add_argument("--pin-dead-mlp", action="store_true")
    ap.add_argument("--include-all-docs", action="store_true")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--warmup", type=int, default=32)
    ap.add_argument("--eta-min", type=float, default=0.10)
    ap.add_argument("--freeze-q-ints", action="store_true")
    ap.add_argument("--save-opt", action="store_true")
    ap.add_argument("--resume-opt", default="")
    args = ap.parse_args()

    t0 = time.perf_counter()
    ds = BedFullDataset(bed_dir=args.bed_dir)
    n_ev = min(args.eval_docs, max(ds.n_docs - 5, 1))
    val_docs_strat = list(dict.fromkeys(np.linspace(5, ds.n_docs - 1, n_ev, dtype=int).tolist()))
    val_docs_front = find_front_docs(ds, lo=18932807, hi=35000000, max_docs=32)
    val_set = set(val_docs_strat) | set(val_docs_front)
    train_docs = [a for a in range(0, ds.n_docs) if args.include_all_docs or a not in val_set]

    val_cache = stf.build_doc_cache(ds, val_docs_strat + val_docs_front)
    sampler = StatefulDocStreamSampler(ds, train_docs, batch_size=args.batch_size, seq_len=args.seq_len, seed=args.seed)
    print(
        f"[{args.name}] v4-stateful phase={args.phase} opt={args.opt} B={args.batch_size} T={args.seq_len} "
        f"(train_docs={len(train_docs):,}, uncut_strat={len(val_docs_strat)}, uncut_front={len(val_docs_front)}) "
        f"loaded in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )

    dev = torch.device("cuda")
    cfgj = json.load(open(os.path.join(HERE, "cfg_rocm_qat.json")))
    use_teacher = (args.kl_weight > 0.0 or args.hid_weight > 0.0)
    cache_json = os.path.join(HERE, "teacher_uncut_baseline_v4.json")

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

    tbase = get_uncut_teacher_baseline(ds, val_docs_strat, val_docs_front, val_cache, dev, cache_json, raw_teacher=raw_teacher, cfgj=cfgj)
    bpb_t_strat = tbase["bpb_teacher_strat"]
    bpb_t_front = tbase["bpb_teacher_front"]
    if not use_teacher and raw_teacher is not None:
        del raw_teacher
        raw_teacher = None
        torch.cuda.empty_cache()

    print(
        f"[{args.name}] Uncut Teacher Baseline: strat={bpb_t_strat:.5f} ({tbase['tok_strat']:,} tok) | "
        f"front={bpb_t_front:.5f} ({tbase['tok_front']:,} tok)",
        flush=True,
    )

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
    freeze_names = None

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
        if args.pin_dead_mlp:
            qmod_by_name = {wn: (w, qm) for wn, _, w, qm in qmods}
            pinned_counts = []
            with torch.no_grad():
                for l in range(len(raw.blocks)):
                    up_n = f"blocks.{l}.mlp.up.weight"
                    dn_n = f"blocks.{l}.mlp.down.weight"
                    up_w, up_qm = qmod_by_name[up_n]
                    dn_w, dn_qm = qmod_by_name[dn_n]
                    uq = up_qm(up_w.detach(), initialize_scales_steps=None, return_ints=True)
                    dq = dn_qm(dn_w.detach(), initialize_scales_steps=None, return_ints=True)
                    sc_ok = up_qm.scale.detach().float().abs() > (2.0 ** -20)
                    alive = sc_ok & (uq != 0).any(dim=1) & (dq != 0).any(dim=0)
                    dead = ~alive
                    pinned_counts.append(int(dead.sum().item()))
                    if dead.any():
                        up_w.data[dead] = 0.0
                        dn_w.data[:, dead] = 0.0
                        up_m = dead.unsqueeze(1).expand_as(up_w.data).clone()
                        dn_m = dead.unsqueeze(0).expand_as(dn_w.data).clone()
                        mlp_zero_masks[up_n] = mlp_zero_masks[up_n] | up_m if up_n in mlp_zero_masks else up_m
                        mlp_zero_masks[dn_n] = mlp_zero_masks[dn_n] | dn_m if dn_n in mlp_zero_masks else dn_m
            print(f"[{args.name}] Pinned {sum(pinned_counts):,} existing dead MLP neurons: {pinned_counts}", flush=True)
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
        if args.freeze_q_ints:
            freeze_names = {wn for wn, _, _, _ in qmods}
            with torch.no_grad():
                for wname, _, w, qm in qmods:
                    q_int = qm(w.detach(), initialize_scales_steps=None, return_ints=True).to(torch.float32)
                    qm.register_buffer("frozen_q_int", q_int, persistent=False)

                    def _frozen_fwd(self, input, initialize_scales_steps, return_ints):
                        if return_ints:
                            return self.frozen_q_int.to(torch.int64).view(input.shape)
                        blocks = self.reshape_input(input)
                        sc = self.scale.view(1, -1, 1).to(self.quant.scale_dtype).type_as(blocks)
                        return (sc * self.frozen_q_int.view_as(blocks)).to(input.dtype).view(input.shape)

                    qm.forward = types.MethodType(_frozen_fwd, qm)
            print(f"[{args.name}] Froze integer grids on {len(freeze_names)} quantized tensors (--freeze-q-ints)", flush=True)

    raw.cfg = dataclasses.replace(raw.cfg, gradient_checkpointing=False)
    for b in raw.blocks:
        b.cfg = raw.cfg

    stf.install_stateful_hooks(raw)
    if raw_teacher is not None:
        stf.install_stateful_hooks(raw_teacher)

    _, bpb0_s, _ = stf.evaluate_uncut_stateful(raw, ds, val_docs_strat, dev, chunk_len=2048, batch_size=8, doc_cache=val_cache)
    _, bpb0_f, _ = stf.evaluate_uncut_stateful(raw, ds, val_docs_front, dev, chunk_len=2048, batch_size=8, doc_cache=val_cache)
    init_hcos = stf.eval_hidden_cos_uncut_stateful(raw, raw_teacher, ds, val_docs_strat[:8], dev, chunk_len=2048, batch_size=4, doc_cache=val_cache)
    hcos_msg = f" | cos_xn={init_hcos['cos_xn']:.5f}" if init_hcos else ""
    print(
        f"[{args.name}] Init uncut: strat={bpb0_s:.5f} ({bpb0_s-bpb_t_strat:+.5f}) | "
        f"front={bpb0_f:.5f} ({bpb0_f-bpb_t_front:+.5f}){hcos_msg}",
        flush=True,
    )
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

    total_steps = args.steps
    opts, scheds, all_params, n_muon, n_adam, n_scl = build_optimizers(
        raw, args.opt, args.lr, args.scale_lr, total_steps, warmup_steps=args.warmup,
        eta_min=args.eta_min, freeze_names=freeze_names,
    )
    if args.resume_opt and os.path.exists(args.resume_opt):
        sd_list = torch.load(args.resume_opt, map_location="cpu", weights_only=False)
        assert len(sd_list) == len(opts), f"resume-opt count mismatch: {len(sd_list)} vs {len(opts)}"
        for o, sd in zip(opts, sd_list):
            o.load_state_dict(sd)
        print(f"[{args.name}] Resumed optimizer state from {args.resume_opt}", flush=True)
    print(
        f"[{args.name}] Optimizers: {args.opt} (muon={n_muon}, adam={n_adam}, scale={n_scl}) | "
        f"lr={args.lr}, scale_lr={args.scale_lr}, eta_min={args.eta_min}, warmup={args.warmup}, "
        f"kl_w={args.kl_weight}, hid_w={args.hid_weight}, lam_c1={args.lam_c1}",
        flush=True,
    )

    carry_s = stf.StatefulCarry(raw, args.batch_size, dev)
    carry_t = stf.StatefulCarry(raw_teacher, args.batch_size, dev) if use_teacher else None

    raw.train()
    torch.cuda.reset_peak_memory_stats(dev)
    tok_acc = 0
    loss_acc = 0.0
    last_kl = last_nll = last_mxn = last_mhsc = 0.0
    t_tr = time.perf_counter()
    rec_results = []
    best_score = bpb0_s if args.phase == "bf16" else 1e18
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
            xb, yb, mb, pb, reset_mask = sampler.next_batch()
            xb = xb.to(dev, non_blocking=True)
            yb = yb.to(dev, non_blocking=True)
            mb = mb.to(dev, non_blocking=True)
            pb = pb.to(dev, non_blocking=True)
            reset_mask = reset_mask.to(dev, non_blocking=True)
            nt = int(mb.sum().item())

            carry_s.reset_slots(reset_mask)
            if carry_t is not None:
                carry_t.reset_slots(reset_mask)

            if use_teacher:
                capture_hid[0] = (args.hid_weight > 0.0)
                try:
                    with torch.no_grad(), stf.stateful_context(raw_teacher, carry_t):
                        logits_t = raw_teacher.compute_logits(input_tokens=xb, priors=pb, cumulative_sequence_lengths=None, override_window_size=None)
                    with stf.stateful_context(raw, carry_s):
                        logits_s = raw.compute_logits(input_tokens=xb, priors=pb, cumulative_sequence_lengths=None, override_window_size=None)
                finally:
                    capture_hid[0] = False

                log_pt = F.log_softmax(logits_t.float(), dim=-1)
                log_ps = F.log_softmax(logits_s.float(), dim=-1)
                mf = mb.float()
                denom_nt = max(nt, 1)
                kl_loss = ((log_pt.exp() * (log_pt - log_ps)).sum(dim=-1) * mf).sum() / denom_nt
                nll_tok = F.nll_loss(log_ps.view(-1, log_ps.size(-1)), yb.view(-1).long(), reduction="none").view_as(mf)
                nll_loss = (nll_tok * mf).sum() / denom_nt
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
                    denom_h = denom_nt * hid_cache["xn_s"].size(-1)
                    mse_xn = ((hid_cache["xn_s"].float() - hid_cache["xn_t"].float()).pow(2) * mf_h).sum() / denom_h
                    mse_sc = ((hid_cache["hsc_s"].float() - hid_cache["hsc_t"].float()).pow(2) * mf_h).sum() / denom_h
                    last_mxn = float(mse_xn.item())
                    last_mhsc = float(mse_sc.item())
                    loss = loss + args.hid_weight * (mse_xn + mse_sc)
            else:
                with stf.stateful_context(raw, carry_s):
                    loss_sum = raw(input_tokens=xb, priors=pb, loss_mask=mb, output_tokens=yb, cumulative_sequence_lengths=None, override_window_size=None)
                loss = loss_sum / max(nt, 1)
                last_nll = float(loss.item())

            if not torch.isfinite(loss):
                consec_nan += 1
                print(f"  [warn] skipping non-finite loss at step {step} (consec={consec_nan})", flush=True)
                hid_cache.clear()
                carry_s.reset_slots(torch.ones(args.batch_size, dtype=torch.bool, device=dev))
                if carry_t is not None:
                    carry_t.reset_slots(torch.ones(args.batch_size, dtype=torch.bool, device=dev))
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
                _, bpb_s, _ = stf.evaluate_uncut_stateful(raw, ds, val_docs_strat, dev, chunk_len=2048, batch_size=8, doc_cache=val_cache)
                _, bpb_f, _ = stf.evaluate_uncut_stateful(raw, ds, val_docs_front, dev, chunk_len=2048, batch_size=8, doc_cache=val_cache)
                hcos = stf.eval_hidden_cos_uncut_stateful(raw, raw_teacher, ds, val_docs_strat[:8], dev, chunk_len=2048, batch_size=4, doc_cache=val_cache)
                raw.train()
                dbpb_s = bpb_s - bpb_t_strat
                dbpb_f = bpb_f - bpb_t_front
                peak_alloc_gb = torch.cuda.max_memory_allocated(dev) / (1024 ** 3)
                peak_res_gb = torch.cuda.max_memory_reserved(dev) / (1024 ** 3)
                tps = tok_acc / max(time.perf_counter() - t_tr, 1e-6)

                if args.phase == "bf16":
                    stream_s, s_uncut = eval_uncut_s_delta(0, dbpb_s)
                    is_best = bpb_s < best_score
                    if is_best:
                        best_score = bpb_s
                        save_ckpt(raw, best_ckpt_path)
                    rec = {
                        "step": step,
                        "bpb_strat_uncut": bpb_s,
                        "delta_bpb_strat_uncut": dbpb_s,
                        "bpb_front_uncut": bpb_f,
                        "delta_bpb_front_uncut": dbpb_f,
                        "est_stream_uncut": stream_s,
                        "EST_S_UNCUT": s_uncut,
                        "tok_per_s": tps,
                        "peak_alloc_gb": peak_alloc_gb,
                        "peak_res_gb": peak_res_gb,
                        "is_best": is_best,
                        **(hcos if hcos else {}),
                    }
                    rec_results.append(rec)
                    print(
                        f"[{args.name} @ step {step}] strat={bpb_s:.5f} ({dbpb_s:+.5f}) front={bpb_f:.5f} ({dbpb_f:+.5f}) "
                        f"stream={stream_s:+,.0f} B | best={'YES' if is_best else 'no'} | tok/s={tps:,.0f} | vram={peak_res_gb:.2f}GB",
                        flush=True,
                    )
                else:
                    if args.freeze_q_ints:
                        _sync_frozen_weights_(qmods)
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
                    stream_s, s_uncut = eval_uncut_s_delta(dc5, dbpb_s)
                    is_best = s_uncut < best_score
                    if is_best:
                        best_score = s_uncut
                        save_ckpt(raw, best_ckpt_path)
                    rec = {
                        "step": step,
                        "hist": hist,
                        "bpb_strat_uncut": bpb_s,
                        "delta_bpb_strat_uncut": dbpb_s,
                        "bpb_front_uncut": bpb_f,
                        "delta_bpb_front_uncut": dbpb_f,
                        "est_stream_uncut": stream_s,
                        "delta_c5": dc5,
                        "EST_S_UNCUT": s_uncut,
                        "tok_per_s": tps,
                        "peak_alloc_gb": peak_alloc_gb,
                        "peak_res_gb": peak_res_gb,
                        "is_best": is_best,
                        "readback": True,
                        **(hcos if hcos else {}),
                        **einfo,
                    }
                    rec_results.append(rec)
                    ctag = "c6" if args.export_v6 else "c5"
                    cx_str = f" | cos_xn={hcos['cos_xn']:.5f}" if hcos else ""
                    print(
                        f"[{args.name} @ step {step}] strat={bpb_s:.5f} ({dbpb_s:+.5f}, stream={stream_s:+,.0f} B) | "
                        f"front={bpb_f:.5f} ({dbpb_f:+.5f}){cx_str} | "
                        f"{ctag}={einfo['c5_bytes']:,} B ({dc5:+,} B, 2x={2*dc5:+,} B) | "
                        f"EST_S_UNCUT = {s_uncut:+,.0f} B | best={'YES' if is_best else 'no'} | vram={peak_res_gb:.2f}GB",
                        flush=True,
                    )

                if args.save_opt:
                    opt_sds = [o.state_dict() for o in opts]
                    torch.save(opt_sds, os.path.join(run_root, "opt_last.pt"))
                    if is_best:
                        torch.save(opt_sds, os.path.join(run_root, "opt_best.pt"))

                json.dump({
                    "bed_dir": args.bed_dir,
                    "phase": args.phase,
                    "opt": args.opt,
                    "batch_size": args.batch_size,
                    "seq_len": args.seq_len,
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
