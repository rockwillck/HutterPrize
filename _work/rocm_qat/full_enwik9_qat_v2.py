#!/usr/bin/env python3
"""Memory-safe streaming QAT directly over WSL bed_full (zero pkg_full disk duplication)."""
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
import re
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

import dumpv2
from zctx import zpdump, zpaket
import rx3a
import c1_rate_v2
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

BED_FULL_WSL = r"\\wsl.localhost\Ubuntu\home\william_choi-kim\hutter_work\bed_full"
PRIOR0_HDR = r"\\wsl.localhost\Ubuntu\home\william_choi-kim\hutter_work\src\src\tf1\tf1_prior0_set_v14.h"
INDEX_CACHE = os.path.join(HERE, "bed_full_idx_cache.npz")


def load_prior0() -> np.ndarray:
    txt = open(PRIOR0_HDR, "r", encoding="utf-8").read()
    hex_vals = re.findall(r"0x([0-9a-fA-F]{4})", txt)
    assert len(hex_vals) == 208, f"Expected 208 prior0 values, got {len(hex_vals)}"
    u16 = np.array([int(x, 16) for x in hex_vals], dtype=np.uint16)
    return u16.view(np.float16).copy()


class BedFullDataset:
    """Memmapped C40Dataset-compatible reader over all of enwik9 directly from WSL bed_full."""

    def __init__(self, bed_dir: str = BED_FULL_WSL, v: int = 208):
        t0 = time.perf_counter()
        self.v = v
        zpaket.set_vocabulary(v)
        dump_dir = os.path.join(bed_dir, "dump")
        pri_dir = os.path.join(bed_dir, "priors")

        self.R = np.memmap(os.path.join(dump_dir, "paket-zeilen.bin"), dtype=dumpv2.SATZ, mode="r")
        assert int(self.R["src"][0]) == -2, "Missing PKD header in paket-zeilen.bin"
        self.R = self.R[1:]

        self.zonen = np.memmap(os.path.join(dump_dir, "zonenmaske.u8"), dtype=np.uint8, mode="r")
        self.ppmd_bytes = np.memmap(os.path.join(pri_dir, "ppmd-bytes.uint8"), dtype=np.uint8, mode="r")
        self.ppmd_quelle = np.memmap(os.path.join(pri_dir, "ppmd-quelle.u8"), dtype=np.uint8, mode="r")
        self.n_priors = len(self.ppmd_bytes)
        self.priors_mm = np.memmap(
            os.path.join(pri_dir, "ppmd-probs.float16"), dtype=np.float16, mode="r", shape=(self.n_priors, v)
        )
        self.prior0 = load_prior0()
        self.n_strom = len(self.zonen)

        if os.path.exists(INDEX_CACHE):
            z = np.load(INDEX_CACHE)
            self.stream_to_ppmd = z["stream_to_ppmd"]
            self.doc_row_starts = z["doc_row_starts"]
            assert len(self.stream_to_ppmd) == self.n_strom
        else:
            print("[BedFullDataset] Building doc_row_starts & stream_to_ppmd index cache (one-time ~15s)...", flush=True)
            q_arr = np.asarray(self.ppmd_quelle)
            self.stream_to_ppmd = np.nonzero(q_arr == 0)[0].astype(np.int64)
            assert len(self.stream_to_ppmd) == self.n_strom, (len(self.stream_to_ppmd), self.n_strom)
            fl = np.asarray(self.R["fl"])
            starts = np.nonzero((fl & dumpv2.DOKANFANG) != 0)[0].astype(np.int64)
            self.doc_row_starts = np.append(starts, np.int64(len(self.R)))
            np.savez(INDEX_CACHE, stream_to_ppmd=self.stream_to_ppmd, doc_row_starts=self.doc_row_starts)

        self.stream_tok = np.asarray(self.ppmd_bytes[self.stream_to_ppmd])
        self.n_docs = len(self.doc_row_starts) - 1
        print(
            f"[BedFullDataset] Ready: {self.n_docs:,} docs, {len(self.R):,} rows, "
            f"{self.n_strom:,} stream bytes in {time.perf_counter()-t0:.1f}s",
            flush=True,
        )

    def doc_arrays(self, a: int):
        r0 = int(self.doc_row_starts[a])
        r1 = int(self.doc_row_starts[a + 1])
        sub = np.array(self.R[r0:r1], copy=True)
        f = dumpv2.felder(sub)
        L = r1 - r0
        dr = np.array([0, L], dtype=np.int64)
        ziel, ziel_tok, bewerte, _ = dumpv2.zielspalten(
            f, dr, self.v, doc_ziel=np.array([0], dtype=np.int64), strom_tok=self.stream_tok
        )
        valid_src = np.nonzero(sub["src"] >= 0)[0]
        if len(valid_src):
            bewerte[int(valid_src[-1])] = False
        prior_pos = dumpv2.priorziel(f, ziel)
        ps = np.where(prior_pos >= 1, prior_pos - 1, -1)
        valid = ps >= 0
        pm_idx = np.where(valid, self.stream_to_ppmd[np.clip(ps, 0, self.n_strom - 1)], 0)
        pri = np.array(self.priors_mm[pm_idx], dtype=np.float16, copy=True)
        if not valid.all():
            pri[~valid] = self.prior0
        eingabe = zpdump.packe(f["tok"], f["p1"], f["p2"], f["mb"], f["mc"], 2)
        return eingabe, ziel_tok, bewerte, pri

    def build_varlen_batches(self, doc_list: list[int], max_tokens: int = 4096, max_total_scored: int | None = None):
        batches = []
        scored_acc = 0
        cur_x, cur_y, cur_m, cur_p = [], [], [], []
        cu = [0]
        cur_len = 0

        def flush():
            nonlocal cur_x, cur_y, cur_m, cur_p, cu, cur_len
            if cur_len == 0:
                return
            batches.append((
                torch.from_numpy(np.concatenate(cur_x))[None, :],
                torch.from_numpy(np.concatenate(cur_y))[None, :],
                torch.from_numpy(np.concatenate(cur_m))[None, :],
                torch.from_numpy(np.concatenate(cur_p, axis=0))[None, :],
                torch.tensor([cu], dtype=torch.int32),
            ))
            cur_x, cur_y, cur_m, cur_p = [], [], [], []
            cu = [0]
            cur_len = 0

        for a in doc_list:
            x, y, m, p = self.doc_arrays(a)
            L = len(x)
            off = 0
            while off < L:
                take = min(max_tokens, L - off)
                if cur_len > 0 and cur_len + take > max_tokens:
                    flush()
                    if max_total_scored is not None and scored_acc >= max_total_scored:
                        return batches
                cur_x.append(x[off : off + take])
                cur_y.append(y[off : off + take])
                cur_m.append(m[off : off + take])
                cur_p.append(p[off : off + take])
                cur_len += take
                cu.append(cur_len)
                scored_acc += int(m[off : off + take].sum())
                off += take
                if cur_len == max_tokens:
                    flush()
                    if max_total_scored is not None and scored_acc >= max_total_scored:
                        return batches
        flush()
        return batches


class StreamingChunkSampler:
    """Low-RAM streaming [B, seq_len] sampler over BedFullDataset."""

    def __init__(self, ds: BedFullDataset, doc_ids: list[int], seq_len: int = 2048, seed: int = 123, priority_docs: list[int] | None = None):
        self.ds = ds
        self.doc_ids = np.array(doc_ids, dtype=np.int64)
        self.seq_len = int(seq_len)
        self.rng = np.random.default_rng(seed)
        self.order = self.rng.permutation(len(self.doc_ids))
        if priority_docs:
            pset = set(int(d) for d in priority_docs)
            id_to_idx = {int(d): i for i, d in enumerate(self.doc_ids)}
            keep = [idx for idx in self.order if int(self.doc_ids[idx]) not in pset]
            p_idxs = [id_to_idx[d] for d in priority_docs if d in id_to_idx]
            for k, p_idx in enumerate(p_idxs):
                slot = min(len(keep), 120 + k * 700)
                keep.insert(slot, p_idx)
            self.order = np.array(keep, dtype=self.order.dtype)
        self.pos = 0
        self.epoch = 0
        self.ready = collections.deque()
        self.rem_x = self.rem_y = self.rem_m = self.rem_p = None

    def _next_doc(self) -> int:
        if self.pos >= len(self.order):
            self.epoch += 1
            self.order = self.rng.permutation(len(self.doc_ids))
            self.pos = 0
        d = int(self.doc_ids[self.order[self.pos]])
        self.pos += 1
        return d

    def _emit_from_doc(self, doc_id: int):
        x, y, m, p = self.ds.doc_arrays(doc_id)
        L = len(x)
        S = self.seq_len
        off = 0
        while off + S <= L:
            self.ready.append((
                torch.from_numpy(np.ascontiguousarray(x[off : off + S])),
                torch.from_numpy(np.ascontiguousarray(y[off : off + S])),
                torch.from_numpy(np.ascontiguousarray(m[off : off + S])),
                torch.from_numpy(np.ascontiguousarray(p[off : off + S])),
            ))
            off += S
        if off < L:
            tx, ty, tm, tp = x[off:], y[off:], m[off:], p[off:]
            if self.rem_x is None:
                self.rem_x = np.ascontiguousarray(tx)
                self.rem_y = np.ascontiguousarray(ty)
                self.rem_m = np.ascontiguousarray(tm)
                self.rem_p = np.ascontiguousarray(tp)
            else:
                self.rem_x = np.concatenate([self.rem_x, tx], axis=0)
                self.rem_y = np.concatenate([self.rem_y, ty], axis=0)
                self.rem_m = np.concatenate([self.rem_m, tm], axis=0)
                self.rem_p = np.concatenate([self.rem_p, tp], axis=0)
            while self.rem_x is not None and len(self.rem_x) >= S:
                self.ready.append((
                    torch.from_numpy(np.ascontiguousarray(self.rem_x[:S])),
                    torch.from_numpy(np.ascontiguousarray(self.rem_y[:S])),
                    torch.from_numpy(np.ascontiguousarray(self.rem_m[:S])),
                    torch.from_numpy(np.ascontiguousarray(self.rem_p[:S])),
                ))
                if len(self.rem_x) == S:
                    self.rem_x = self.rem_y = self.rem_m = self.rem_p = None
                else:
                    self.rem_x = np.ascontiguousarray(self.rem_x[S:])
                    self.rem_y = np.ascontiguousarray(self.rem_y[S:])
                    self.rem_m = np.ascontiguousarray(self.rem_m[S:])
                    self.rem_p = np.ascontiguousarray(self.rem_p[S:])

    def next_batch(self, batch_size: int):
        while len(self.ready) < batch_size:
            self._emit_from_doc(self._next_doc())
        xs, ys, ms, ps = [], [], [], []
        for _ in range(batch_size):
            x, y, m, p = self.ready.popleft()
            xs.append(x)
            ys.append(y)
            ms.append(m)
            ps.append(p)
        return torch.stack(xs, dim=0), torch.stack(ys, dim=0), torch.stack(ms, dim=0), torch.stack(ps, dim=0)


def get_strat_teacher_baseline(cfgj, val_batches_strat, dev, cache_json: str, raw_teacher=None):
    if os.path.exists(cache_json):
        return json.load(open(cache_json))
    own_model = raw_teacher is None
    if own_model:
        raw_teacher, _ = rx3a.build_model(cfgj, "qat", dev, main=False)
        rx3a.load_init(raw_teacher, os.path.join(HERE, "roundtrip_out", "strict_fp32.tch"), strict=False, device=dev, main=False)
        rx3a.install_mixed(raw_teacher, os.path.join(HERE, "roundtrip_out", "qrow.npz"), main=False)
    raw_teacher.eval()
    _, bpb_t, tok_t = evaluate_val(raw_teacher, val_batches_strat, dev)
    if own_model:
        del raw_teacher
        torch.cuda.empty_cache()
    res = {"bpb_teacher_strat": bpb_t, "tok_strat": tok_t}
    json.dump(res, open(cache_json, "w"), indent=1)
    return res


@torch.no_grad()
def eval_hidden_cos(raw, raw_teacher, batches, dev):
    if raw_teacher is None:
        return None
    raw.eval()
    raw_teacher.eval()
    cache_t, cache_s = {}, {}
    ht1 = raw_teacher.blocks[-1].mlp.register_forward_pre_hook(lambda _m, a: cache_t.__setitem__("hsc", a[0].detach()))
    ht2 = raw_teacher.unembedding.register_forward_pre_hook(lambda _m, a: cache_t.__setitem__("xn", a[0].detach()))
    hs1 = raw.blocks[-1].mlp.register_forward_pre_hook(lambda _m, a: cache_s.__setitem__("hsc", a[0].detach()))
    hs2 = raw.unembedding.register_forward_pre_hook(lambda _m, a: cache_s.__setitem__("xn", a[0].detach()))
    cos_xn_sum, cos_hsc_sum, mse_xn_sum, mse_hsc_sum, tok_tot = 0.0, 0.0, 0.0, 0.0, 0
    try:
        for xb, _yb, mb, pb, cu in batches:
            xb, pb = xb.to(dev), pb.to(dev)
            cu = cu.to(dev) if cu is not None else None
            _ = raw_teacher.compute_logits(input_tokens=xb, priors=pb, cumulative_sequence_lengths=cu, override_window_size=None)
            _ = raw.compute_logits(input_tokens=xb, priors=pb, cumulative_sequence_lengths=cu, override_window_size=None)
            mf = mb.to(dev).bool()
            nt = int(mf.sum())
            tok_tot += nt
            xt, xs = cache_t["xn"].float()[mf], cache_s["xn"].float()[mf]
            ht, hs = cache_t["hsc"].float()[mf], cache_s["hsc"].float()[mf]
            cos_xn_sum += float(F.cosine_similarity(xs, xt, dim=-1).sum().item())
            cos_hsc_sum += float(F.cosine_similarity(hs, ht, dim=-1).sum().item())
            mse_xn_sum += float((xs - xt).pow(2).mean(dim=-1).sum().item())
            mse_hsc_sum += float((hs - ht).pow(2).mean(dim=-1).sum().item())
    finally:
        ht1.remove()
        ht2.remove()
        hs1.remove()
        hs2.remove()
    raw.train()
    return {
        "cos_xn": cos_xn_sum / max(tok_tot, 1),
        "cos_hsc": cos_hsc_sum / max(tok_tot, 1),
        "mse_xn": mse_xn_sum / max(tok_tot, 1),
        "mse_hsc": mse_hsc_sum / max(tok_tot, 1),
    }


def apply_aligned_mlp_prune_(qmods, layer_info, flat_costs, frac: float, align: int = 16, min_keep_per_layer: int = 128, max_prune_layer: int = 16):
    """Prune lowest-Fisher MLP neurons while keeping surviving d_mlp per layer divisible by `align`."""
    qmod_map = {wname: (w, qmod) for wname, _, w, qmod in qmods}
    if frac <= 0.0:
        dead_by_layer = {rec["layer"]: torch.zeros(rec["cost"].numel(), dtype=torch.bool) for rec in layer_info}
        return dead_by_layer, 0, [0] * len(layer_info), {}

    elig_costs = [rec["cost"][rec["elig"]] for rec in layer_info if rec["layer"] < max_prune_layer and rec["elig"].any()]
    flat_elig = torch.cat(elig_costs)
    tot_elig = flat_elig.numel()
    k_target = min(int(round(frac * tot_elig)), tot_elig)
    thresh = float(torch.kthvalue(flat_elig, max(k_target, 1)).values.item()) if k_target > 0 else -1.0

    dead_by_layer = {}
    pruned_per_layer = []
    mlp_zero_masks = {}
    with torch.no_grad():
        for rec in layer_info:
            l = rec["layer"]
            d_mlp = rec["cost"].numel()
            if l >= max_prune_layer:
                n_dead = 0
                dead = torch.zeros(d_mlp, dtype=torch.bool)
            else:
                raw_dead = rec["elig"] & (rec["cost"] <= thresh)
                raw_alive = d_mlp - int(raw_dead.sum().item())
                min_keep = min(min_keep_per_layer, d_mlp)
                target_alive = ((raw_alive + align // 2) // align) * align
                target_alive = max(min_keep, min(d_mlp, target_alive))
                n_dead = d_mlp - target_alive

                eff_cost = rec["cost"].clone()
                eff_cost[~rec["elig"]] = float("inf")
                dead = torch.zeros(d_mlp, dtype=torch.bool)
                if n_dead > 0:
                    _, order = torch.sort(eff_cost, descending=False)
                    dead[order[:n_dead]] = True

            dead_by_layer[l] = dead
            pruned_per_layer.append(n_dead)

            w_up, _ = qmod_map[rec["up_name"]]
            w_dn, _ = qmod_map[rec["dn_name"]]
            up_mask = torch.zeros_like(w_up.data, dtype=torch.bool)
            dn_mask = torch.zeros_like(w_dn.data, dtype=torch.bool)
            if n_dead > 0:
                dead_dev = dead.to(w_up.device)
                w_up.data[dead_dev, :] = 0.0
                w_dn.data[:, dead_dev] = 0.0
                up_mask[dead_dev, :] = True
                dn_mask[:, dead_dev] = True
            mlp_zero_masks[rec["up_name"]] = up_mask
            mlp_zero_masks[rec["dn_name"]] = dn_mask

    return dead_by_layer, sum(pruned_per_layer), pruned_per_layer, mlp_zero_masks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bed-dir", default=BED_FULL_WSL)
    ap.add_argument("--name", default="v9_test")
    ap.add_argument("--init-ckpt", default=os.path.join(HERE, "roundtrip_out", "strict_fp32.tch"))
    ap.add_argument("--qrow-npz", default=os.path.join(HERE, "roundtrip_out", "qrow.npz"))
    ap.add_argument("--q2-frac", type=float, default=0.0)
    ap.add_argument("--q3-frac", type=float, default=0.0)
    ap.add_argument("--mlp-prune", type=float, default=0.0)
    ap.add_argument("--max-prune-layer", type=int, default=16)
    ap.add_argument("--export-v6", action="store_true")
    ap.add_argument("--fisher-cache", default=os.path.join(HERE, "fisher_shuf48.pt"))
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--eval-every", type=int, default=400)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--eval-docs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=8e-5)
    ap.add_argument("--scale-lr", type=float, default=1.5e-5)
    ap.add_argument("--kl-weight", type=float, default=0.30)
    ap.add_argument("--hid-weight", type=float, default=0.40)
    ap.add_argument("--lam-c1", type=float, default=0.0)
    ap.add_argument("--lam-l1", type=float, default=0.0)
    ap.add_argument("--anneal-start", type=int, default=999999)
    ap.add_argument("--anneal-end", type=int, default=999999)
    ap.add_argument("--pin-zeros", action="store_true")
    ap.add_argument("--include-all-docs", action="store_true")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--test-sampler", action="store_true")
    ap.add_argument("--smoke-export-only", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    ds = BedFullDataset(bed_dir=args.bed_dir)
    n_ev = min(args.eval_docs, max(ds.n_docs - 5, 1))
    ev_raw = np.linspace(5, ds.n_docs - 1, n_ev, dtype=int).tolist()
    val_docs_strat = list(dict.fromkeys(ev_raw))
    val_set = set(val_docs_strat)
    train_docs = [a for a in range(0, ds.n_docs) if args.include_all_docs or a not in val_set]

    sampler = StreamingChunkSampler(ds, train_docs, seq_len=args.seq_len, seed=args.seed, priority_docs=[0, 1, 2, 3, 4])
    print(
        f"[{args.name}] bed={args.bed_dir} (n_docs={ds.n_docs:,}, train_docs={len(train_docs):,}, "
        f"strat_val_docs={len(val_docs_strat):,}) loaded in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )

    if args.test_sampler:
        for bi in range(1, 4):
            xb, yb, mb, pb = sampler.next_batch(args.batch_size)
            assert xb.shape == (args.batch_size, args.seq_len), xb.shape
            assert yb.shape == (args.batch_size, args.seq_len), yb.shape
            assert mb.shape == (args.batch_size, args.seq_len), mb.shape
            assert pb.shape == (args.batch_size, args.seq_len, ds.v), pb.shape
            assert int(mb.sum()) > 0
            assert torch.isfinite(pb.float()).all()
            print(f"  [test-sampler batch {bi}] X={tuple(xb.shape)} P={tuple(pb.shape)} scored_tok={int(mb.sum()):,}", flush=True)
        print("[test-sampler] PASSED cleanly.", flush=True)
        return

    dev = torch.device("cuda")
    val_batches_strat = ds.build_varlen_batches(val_docs_strat, max_tokens=4096, max_total_scored=262144)
    cache_json = os.path.join(HERE, "teacher_strat_baseline_bed_full.json")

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

    print(f"[{args.name}] Strat Teacher Baseline ({tbase['tok_strat']:,} tok): {bpb_t_strat:.5f} bpb", flush=True)

    raw, _ = rx3a.build_model(cfgj, "qat", dev, main=False)
    rx3a.load_init(raw, args.init_ckpt, strict=False, device=dev, main=False)
    rx3a.install_mixed(raw, args.qrow_npz, main=False)
    qmods = get_quantized_weight_modules(raw)
    mlp_zero_masks = {}
    dead_by_layer = {}
    if args.mlp_prune > 0.0 or args.q2_frac > 0.0 or args.q3_frac > 0.0:
        fisher_dict = torch.load(args.fisher_cache, map_location="cpu", weights_only=True)
    if args.mlp_prune > 0.0:
        from barrier_mlp_qat import prepare_mlp_prune_candidates
        m_info, m_costs, _, _ = prepare_mlp_prune_candidates(raw, qmods, fisher_dict, min_keep_per_layer=128)
        dead_by_layer, total_pruned, pruned_per_layer, mlp_zero_masks = apply_aligned_mlp_prune_(
            qmods, m_info, m_costs, args.mlp_prune, align=16, min_keep_per_layer=128, max_prune_layer=args.max_prune_layer
        )
        alive_widths = [1024 - p for p in pruned_per_layer]
        print(
            f"[{args.name}] Applied mlp_prune={args.mlp_prune:.2f} (align=16, max_l={args.max_prune_layer}): "
            f"pruned={total_pruned:,}/16,384 neurons, alive_widths={alive_widths}",
            flush=True,
        )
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
            kept_scores = []
            for wname, _, _, _ in qmods:
                el = row_info_q3[wname]["elig"]
                if wname.startswith("blocks.") and wname.endswith(".mlp.up.weight"):
                    l = int(wname.split(".")[1])
                    el = el & (~dead_by_layer[l])
                    row_info_q3[wname]["elig"] = el
                if el.any():
                    kept_scores.append(row_info_q3[wname]["row_score"][el])
            flat_q3 = torch.cat(kept_scores)
        if args.q2_frac > 0.0:
            row_info_q2, flat_q2, _ = prepare_q2_row_candidates(qmods, fisher_dict)
            if dead_by_layer:
                kept_scores2 = []
                for wname, _, _, _ in qmods:
                    el = row_info_q2[wname]["elig"]
                    if wname.startswith("blocks.") and wname.endswith(".mlp.up.weight"):
                        l = int(wname.split(".")[1])
                        el = el & (~dead_by_layer[l])
                        row_info_q2[wname]["elig"] = el
                    if el.any():
                        kept_scores2.append(row_info_q2[wname]["row_score"][el])
                flat_q2 = torch.cat(kept_scores2)
            est_ent_B, q2_rows, q3_rows, q2_wpct, q3_wpct = apply_q2_q3_frac_(
                qmods, orig_state, row_info_q3, flat_q3, row_info_q2, flat_q2, args.q2_frac, args.q3_frac
            )
            print(
                f"[{args.name}] Applied q2_frac={args.q2_frac:.2f}, q3_frac={args.q3_frac:.2f}: "
                f"q2_rows={q2_rows:,} ({q2_wpct:.1f}% w), q3_rows={q3_rows:,} ({q3_wpct:.1f}% w), "
                f"est_inc_c5={est_ent_B-base_ent_B:+,.0f} B, qrow={count_qrow(qmods)}",
                flush=True,
            )
        else:
            est_ent_B, q3_rows, q3_wpct, _ = apply_q3_frac_(qmods, orig_state, row_info_q3, flat_q3, args.q3_frac)
            print(
                f"[{args.name}] Applied q3_frac={args.q3_frac:.2f}: q3_rows={q3_rows:,} ({q3_wpct:.1f}% w), "
                f"est_inc_c5={est_ent_B-base_ent_B:+,.0f} B, qrow={count_qrow(qmods)}",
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
    hcos_msg = f" | cos_xn={init_hcos['cos_xn']:.5f} cos_hsc={init_hcos['cos_hsc']:.5f}" if init_hcos else ""
    print(f"[{args.name}] Init ckpt strat_val={bpb0_strat:.5f} ({bpb0_strat - bpb_t_strat:+.5f} bpb){hcos_msg}", flush=True)
    init_hist = print_weight_hist(qmods, "init")

    run_root = os.path.join(HERE, "runs", args.name)
    os.makedirs(run_root, exist_ok=True)
    if args.smoke_export_only:
        import np2_v6
        sdir = os.path.join(run_root, "step_0")
        oc_path = os.path.join(sdir, f"{args.name}_s0.c6")
        einfo = np2_v6.export_np2_v6(raw, sdir, oc_path)
        print(f"[smoke_export_only] c6={einfo['c6_bytes']:,} B, pruned_mlp_per_layer={einfo['pruned_mlp_per_layer']}", flush=True)
        return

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

    warmup = min(48, max(args.steps // 16, 1))
    total_steps = args.steps
    def lr_lambda(step_idx):
        if step_idx < warmup:
            return float(step_idx + 1) / float(warmup)
        t = (step_idx - warmup) / float(max(total_steps - warmup, 1))
        return 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * min(max(t, 0.0), 1.0)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    raw.train()
    tok_acc = 0
    loss_acc = 0.0
    last_rate_B = last_mean_q = last_kl = last_nll = last_mxn = last_mhsc = 0.0
    t_tr = time.perf_counter()
    rec_results = []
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

    print(
        f"\n=== BedFull Streaming QAT (steps={total_steps}, kl_w={args.kl_weight}, hid_w={args.hid_weight}, lr={args.lr}, "
        f"scale_lr={args.scale_lr}, lam_c1={args.lam_c1}, lam_l1={args.lam_l1}, pin_zeros={args.pin_zeros}) ===",
        flush=True,
    )
    try:
      consec_nan = 0
      for step in range(1, total_steps + 1):
        xb, yb, mb, pb = sampler.next_batch(args.batch_size)
        xb, yb, mb, pb = xb.to(dev), yb.to(dev), mb.to(dev), pb.to(dev)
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
            opt.zero_grad(set_to_none=True)
            assert consec_nan < 5, f"Aborting: {consec_nan} consecutive non-finite losses at step {step}"
            continue
        consec_nan = 0

        if step <= a0:
            decay = 1.0
        elif step < a1:
            decay = float(a1 - step) / float(max(a1 - a0, 1))
        else:
            decay = 0.0
        lam_c1_eff = args.lam_c1 * decay
        lam_l1_eff = args.lam_l1 * decay

        opt.zero_grad(set_to_none=True)
        loss.backward()
        hid_cache.clear()
        if lam_c1_eff > 0.0:
            saved_unemb = [
                (w, w.grad.clone() if w.grad is not None else None)
                for wname, _, w, _ in qmods
                if "unembedding" in wname
            ]
            c1_stat = c1_rate_v2.add_grad(raw, lam_c1_eff, step, grad_normalizer=1.0)
            for w, prev_g in saved_unemb:
                if prev_g is None:
                    w.grad = None
                else:
                    w.grad.copy_(prev_g)
            last_rate_B = c1_stat.get("weight_symbol_entropy_proxy_B", last_rate_B)
        if lam_l1_eff > 0.0:
            last_mean_q = add_laplace_l1_grad_(qmods, lam_l1_eff)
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

        tok_acc += nt
        loss_acc += float(loss.item()) * max(nt, 1)
        if step == 1 or step % 40 == 0 or step == total_steps:
            dt = time.perf_counter() - t_tr
            hid_str = f" | kl={last_kl:.4f} nll={last_nll:.4f} mxn={last_mxn:.4f} mhsc={last_mhsc:.4f}" if args.hid_weight > 0.0 else ""
            print(
                f"  step {step:4d}/{total_steps}: obj_bpb={(loss_acc/max(tok_acc,1))/math.log(2):.5f}{hid_str} "
                f"| ep={sampler.epoch} | tok/s={tok_acc/max(dt,1e-6):,.0f}",
                flush=True,
            )

        if step % args.eval_every == 0 or step == total_steps:
            hist = print_weight_hist(qmods, f"step {step}")
            _, bpb_s, _ = evaluate_val(raw, val_batches_strat, dev)
            hcos = eval_hidden_cos(raw, raw_teacher, val_batches_strat[:4], dev)
            raw.train()
            sdir = os.path.join(run_root, f"step_{step}")
            if args.export_v6:
                import np2_v6
                oc_path = os.path.join(sdir, f"{args.name}_s{step}.c6")
                einfo = np2_v6.export_np2_v6(raw, sdir, oc_path)
            else:
                oc_path = os.path.join(sdir, f"{args.name}_s{step}.c5")
                einfo = export_np2(raw, sdir, oc_path)
            dc5 = einfo["c5_bytes"] - SHIPPED_C5_BYTES
            dbpb_s = bpb_s - bpb_t_strat
            stream_s, s_strat = eval_stream_delta(dc5, dbpb_s)
            rec = {
                "step": step,
                "hist": hist,
                "bpb_strat": bpb_s,
                "delta_bpb_strat": dbpb_s,
                "est_stream_strat": stream_s,
                "delta_c5": dc5,
                "EST_S_STRAT": s_strat,
                "readback": True,
                **(hcos if hcos else {}),
                **einfo,
            }
            rec_results.append(rec)
            ctag = "c6" if args.export_v6 else "c5"
            hstr = f" | cos_xn={hcos['cos_xn']:.5f} cos_hsc={hcos['cos_hsc']:.5f}" if hcos else ""
            print(
                f"[{args.name} @ step {step}] strat_bpb={bpb_s:.5f} ({dbpb_s:+.5f}, stream={stream_s:+,.0f} B) | "
                f"{ctag}={einfo['c5_bytes']:,} B ({dc5:+,} B, 2x={2*dc5:+,} B) | pruned_mlp={einfo['pruned_mlp_total']}{hstr} | "
                f"readback=True => EST_S_STRAT = {s_strat:+,.0f} B",
                flush=True,
            )
    finally:
        for hk in hid_hooks:
            hk.remove()

    json.dump({
        "bed_dir": args.bed_dir,
        "teacher_baseline": tbase,
        "init_hist": init_hist,
        "recovery": rec_results,
    }, open(os.path.join(run_root, "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
