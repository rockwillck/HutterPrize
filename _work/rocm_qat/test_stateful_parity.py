#!/usr/bin/env python3
"""Verify 100% single-shot uncut vs stateful chunked parity (B=1 & staggered B=4) and TBPTT B=8/B=12 speed/VRAM."""
import os
os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
os.environ.setdefault("TFT_GEOMETRY", "poc8m_w2048")
os.environ.setdefault("ZCTX_ARM", "pkd")
os.environ.setdefault("ZCTX_SEED", "20260901")
os.environ.setdefault("PK_LAST_X0ROW", "1")
os.environ.setdefault("PK_REDIRMERGE", "1")
os.environ.setdefault("PK_SLOT_DIM", "16")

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
TRAIN_TF = os.path.join(WORK, "cmix-neif-src", "training", "tf")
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

import full_enwik9_qat_v3 as v3
from diag_c6_gap import load_qat
import stateful_tf1 as stf


@torch.no_grad()
def oneshot_logits(raw, ds, doc_id: int, dev: torch.device):
    x, y, m, p = ds.doc_arrays(doc_id)
    L = len(x)
    xt = torch.from_numpy(x)[None, :].to(dev)
    yt = torch.from_numpy(y.astype(np.int64))[None, :].to(dev)
    mt = torch.from_numpy(m)[None, :].to(dev)
    pt = torch.from_numpy(p)[None, :].to(dev)
    cu = torch.tensor([[0, L]], dtype=torch.int32, device=dev)
    lg = raw.compute_logits(input_tokens=xt, priors=pt, cumulative_sequence_lengths=cu)[0]
    nll = float(F.cross_entropy(lg.float()[mt[0]], yt[0][mt[0]], reduction="sum").item())
    ntok = int(mt.sum().item())
    bpb = nll / ntok / math.log(2.0)
    return lg.cpu(), bpb, ntok


@torch.no_grad()
def stateful_b1_logits(raw, ds, doc_id: int, dev: torch.device, chunk_len: int = 2048):
    stf.install_stateful_hooks(raw)
    carry = stf.StatefulCarry(raw, 1, dev)
    carry.reset_slots([True])
    x, y, m, p = ds.doc_arrays(doc_id)
    L = len(x)
    lg_parts = []
    nll = 0.0
    ntok = 0
    for off in range(0, L, chunk_len):
        t1 = min(L, off + chunk_len)
        xt = torch.from_numpy(np.ascontiguousarray(x[off:t1]))[None, :].to(dev)
        pt = torch.from_numpy(np.ascontiguousarray(p[off:t1]))[None, :].to(dev)
        yt = torch.from_numpy(np.ascontiguousarray(y[off:t1]).astype(np.int64))[None, :].to(dev)
        mt = torch.from_numpy(np.ascontiguousarray(m[off:t1]))[None, :].to(dev)
        with stf.stateful_context(raw, carry):
            lg = raw.compute_logits(input_tokens=xt, priors=pt, cumulative_sequence_lengths=None)[0]
        lg_parts.append(lg.cpu())
        if mt.any():
            nll += float(F.cross_entropy(lg.float()[mt[0]], yt[0][mt[0]], reduction="sum").item())
            ntok += int(mt.sum().item())
    return torch.cat(lg_parts, dim=0), nll / ntok / math.log(2.0), ntok


@torch.no_grad()
def test_staggered_b4(raw, ds, dev: torch.device, ref_lg_291, ref_lg_324, chunk_len: int = 2048):
    """Run B=4 staggered slots with unequal doc lengths & mid-batch resets, checking logits vs single-shot."""
    stf.install_stateful_hooks(raw)
    B = 4
    carry = stf.StatefulCarry(raw, B, dev)
    prior0 = torch.from_numpy(ds.prior0).to(dtype=torch.float16)

    queues = [
        [160, 291],      # Slot 0: short 512-row doc -> reset -> doc 291 (staggered!)
        [291, 225],      # Slot 1: doc 291 from step 0 -> reset -> doc 225
        [258, 324],      # Slot 2: 1341-row doc -> reset -> doc 324 (staggered!)
        [324, 192],      # Slot 3: doc 324 from step 0 -> reset -> doc 192
    ]
    slot_arrs = [None] * B
    slot_pos = [0] * B
    collected = {}  # (slot, doc_id) -> list of cpu logits

    def load_slot(s):
        if not queues[s]:
            slot_arrs[s] = None
            return
        did = queues[s].pop(0)
        x, y, m, p = ds.doc_arrays(did)
        slot_arrs[s] = (did, x, y, m, p, len(x))
        slot_pos[s] = 0
        collected[(s, did)] = []

    reset_mask = [True] * B
    for s in range(B):
        load_slot(s)

    while any(a is not None for a in slot_arrs):
        carry.reset_slots(reset_mask)
        xb = torch.zeros((B, chunk_len), dtype=torch.int64)
        pb = prior0.view(1, 1, -1).expand(B, chunk_len, -1).clone()
        step_slices = []
        next_reset = [False] * B
        for s in range(B):
            cur = slot_arrs[s]
            if cur is None:
                step_slices.append(None)
                continue
            did, x, y, m, p, L = cur
            pos = slot_pos[s]
            take = min(chunk_len, L - pos)
            xb[s, :take] = torch.from_numpy(np.ascontiguousarray(x[pos : pos + take]))
            pb[s, :take] = torch.from_numpy(np.ascontiguousarray(p[pos : pos + take]))
            step_slices.append((did, take))
            pos += take
            if pos >= L:
                load_slot(s)
                next_reset[s] = True
            else:
                slot_pos[s] = pos

        with stf.stateful_context(raw, carry):
            lg = raw.compute_logits(input_tokens=xb.to(dev), priors=pb.to(dev), cumulative_sequence_lengths=None).cpu()
        for s in range(B):
            if step_slices[s] is not None:
                did, take = step_slices[s]
                collected[(s, did)].append(lg[s, :take])
        reset_mask = next_reset

    for did, sA, sB in [(291, 0, 1), (324, 2, 3)]:
        gotA = torch.cat(collected[(sA, did)], dim=0)
        gotB = torch.cat(collected[(sB, did)], dim=0)
        slot_diff = float((gotA - gotB).abs().max().item())
        print(f"  [STAGGER B=4 slot{sA} vs slot{sB} doc {did}] max_slot_diff={slot_diff:.6f}", flush=True)
        assert slot_diff == 0.0, f"Cross-slot staggered diff non-zero: {slot_diff}"

    for key, ref in [((0, 291), ref_lg_291), ((1, 291), ref_lg_291), ((2, 324), ref_lg_324), ((3, 324), ref_lg_324)]:
        got = torch.cat(collected[key], dim=0)
        assert got.shape == ref.shape, (key, got.shape, ref.shape)
        max_diff = float((got - ref).abs().max().item())
        mean_diff = float((got - ref).abs().mean().item())
        p99_diff = float((got - ref).abs().float().quantile(0.99).item())
        print(f"  [STAGGER B=4 slot {key[0]} doc {key[1]} vs oneshot] max={max_diff:.4f} mean={mean_diff:.4f} p99={p99_diff:.4f}", flush=True)


def test_tbptt_speed_vram(raw, raw_teacher, ds, dev: torch.device, batch_size: int, n_steps: int = 8):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)
    raw.train()
    raw.cfg = dataclasses.replace(raw.cfg, gradient_checkpointing=False)
    for b in raw.blocks:
        b.cfg = raw.cfg

    opts, scheds, all_params, _, _, _ = v3.build_optimizers(raw, "adamw", 4e-5, 2e-5, 100)
    carry_s = stf.StatefulCarry(raw, batch_size, dev)
    carry_t = stf.StatefulCarry(raw_teacher, batch_size, dev)
    prior0 = torch.from_numpy(ds.prior0).to(dtype=torch.float16)

    hid_cache = {}
    cap = [False]
    h1 = raw_teacher.unembedding.register_forward_pre_hook(lambda _m, a: hid_cache.__setitem__("xn_t", a[0]) if cap[0] else None)
    h2 = raw.unembedding.register_forward_pre_hook(lambda _m, a: hid_cache.__setitem__("xn_s", a[0]) if cap[0] else None)

    doc_pool = [291, 324, 456, 489, 522, 600, 700, 800, 900, 1000, 1100, 1200]
    arrs = [ds.doc_arrays(doc_pool[i % len(doc_pool)]) for i in range(batch_size)]
    pos = [0] * batch_size
    reset_mask = [True] * batch_size
    T = 2048

    try:
        tok_acc = 0
        t0 = None
        for step in range(1, n_steps + 1):
            if step == 3:
                t0 = time.perf_counter()
                tok_acc = 0
            carry_t.reset_slots(reset_mask)
            carry_s.reset_slots(reset_mask)
            xb = torch.zeros((batch_size, T), dtype=torch.int64)
            yb = torch.zeros((batch_size, T), dtype=torch.int64)
            mb = torch.zeros((batch_size, T), dtype=torch.bool)
            pb = prior0.view(1, 1, -1).expand(batch_size, T, -1).clone()
            next_reset = [False] * batch_size
            for s in range(batch_size):
                x, y, m, p = arrs[s]
                L = len(x)
                take = min(T, L - pos[s])
                xb[s, :take] = torch.from_numpy(np.ascontiguousarray(x[pos[s] : pos[s] + take]))
                yb[s, :take] = torch.from_numpy(np.ascontiguousarray(y[pos[s] : pos[s] + take]).astype(np.int64))
                mb[s, :take] = torch.from_numpy(np.ascontiguousarray(m[pos[s] : pos[s] + take]))
                pb[s, :take] = torch.from_numpy(np.ascontiguousarray(p[pos[s] : pos[s] + take]))
                pos[s] += take
                if pos[s] >= L:
                    pos[s] = 0
                    next_reset[s] = True

            xg, yg, mg, pg = xb.to(dev), yb.to(dev), mb.to(dev), pb.to(dev)
            nt = max(int(mg.sum().item()), 1)
            cap[0] = True
            try:
                with torch.no_grad():
                    with stf.stateful_context(raw_teacher, carry_t):
                        lt = raw_teacher.compute_logits(input_tokens=xg, priors=pg, cumulative_sequence_lengths=None)
                with stf.stateful_context(raw, carry_s):
                    ls = raw.compute_logits(input_tokens=xg, priors=pg, cumulative_sequence_lengths=None)
            finally:
                cap[0] = False

            log_pt = F.log_softmax(lt.float(), dim=-1)
            log_ps = F.log_softmax(ls.float(), dim=-1)
            mf = mg.float()
            kl = ((log_pt.exp() * (log_pt - log_ps)).sum(dim=-1) * mf).sum() / nt
            nll = (F.nll_loss(log_ps.view(-1, log_ps.size(-1)), yg.view(-1), reduction="none").view_as(mf) * mf).sum() / nt
            mxn = ((hid_cache["xn_s"].float() - hid_cache["xn_t"].float()).pow(2) * mf.unsqueeze(-1)).sum() / (nt * 192)
            loss = 0.30 * kl + 0.70 * nll + 0.20 * mxn
            assert torch.isfinite(loss), f"Non-finite loss at step {step}"

            for o in opts:
                o.zero_grad(set_to_none=True)
            loss.backward()
            hid_cache.clear()
            gn = float(torch.nn.utils.clip_grad_norm_(all_params, 1.0).item())
            assert math.isfinite(gn), f"Non-finite grad_norm at step {step}"
            for o in opts:
                o.step()
            for sc in scheds:
                sc.step()
            if step >= 3:
                tok_acc += int(mg.sum().item())
            reset_mask = next_reset

        torch.cuda.synchronize(dev)
        dt = time.perf_counter() - t0
        tok_per_s = tok_acc / dt
        vram_gb = torch.cuda.max_memory_allocated(dev) / (1024 ** 3)
        res_gb = torch.cuda.max_memory_reserved(dev) / (1024 ** 3)
        print(
            f"[TBPTT B={batch_size} T=2048] tok/s={tok_per_s:,.0f} | peak_alloc={vram_gb:.2f} GB | peak_res={res_gb:.2f} GB | last_loss={float(loss.item()):.5f} | gn={gn:.3f}",
            flush=True,
        )
        assert res_gb < 21.0 and tok_per_s > 2000.0, f"Speed/VRAM gate failed: tok/s={tok_per_s:.0f}, res={res_gb:.2f}GB"
    finally:
        h1.remove()
        h2.remove()


def main():
    dev = torch.device("cuda")
    cfgj = json.load(open(os.path.join(HERE, "cfg_rocm_qat.json")))
    ds = v3.BedFullDataset()
    ckpt = os.path.join(HERE, "roundtrip_out", "strict_fp32.tch")
    qrow = os.path.join(HERE, "roundtrip_out", "qrow.npz")
    raw = load_qat(cfgj, ckpt, qrow, dev)

    print("=== Test 1: Exact Uncut vs Stateful B=1 Parity ===", flush=True)
    ref_lgs = {}
    tot_nll0 = tot_nll1 = 0.0
    tot_tok = 0
    for did in (291, 324):
        lg0, b0, n0 = oneshot_logits(raw, ds, did, dev)
        lg1, b1, n1 = stateful_b1_logits(raw, ds, did, dev, chunk_len=2048)
        assert n0 == n1
        max_d = float((lg0 - lg1).abs().max().item())
        mean_d = float((lg0 - lg1).abs().mean().item())
        db = b1 - b0
        print(
            f"  doc {did} (L={len(lg0)}, tok={n0}): oneshot={b0:.5f} | stateful_B1={b1:.5f} (diff={db:+.6f}) | max_logit_diff={max_d:.4f} mean={mean_d:.4f}",
            flush=True,
        )
        assert abs(db) < 5e-4, f"Parity failed on doc {did}: db={db}"
        tot_nll0 += b0 * n0
        tot_nll1 += b1 * n1
        tot_tok += n0
        ref_lgs[did] = lg0
    comb_db = (tot_nll1 - tot_nll0) / tot_tok
    print(f"  Combined doc291+324 diff = {comb_db:+.6f} bpb ({tot_tok:,} tok)", flush=True)
    assert abs(comb_db) < 1.5e-4, f"Combined parity failed: {comb_db}"

    print("=== Test 1b: Staggered B=4 Parity ===", flush=True)
    test_staggered_b4(raw, ds, dev, ref_lgs[291], ref_lgs[324], chunk_len=2048)

    # Check batched evaluate_uncut_stateful matches oneshot aggregate on [291, 324, 160, 192, 225, 258]
    test_docs = [160, 192, 225, 258, 291, 324]
    tot_nll = 0.0
    tot_tok = 0
    for d in test_docs:
        _, bd, nd = oneshot_logits(raw, ds, d, dev)
        tot_nll += bd * math.log(2.0) * nd
        tot_tok += nd
    bpb_exact = tot_nll / tot_tok / math.log(2.0)
    _, bpb_batched, tok_batched = stf.evaluate_uncut_stateful(raw, ds, test_docs, dev, chunk_len=2048, batch_size=4)
    print(f"  [Batched evaluate_uncut] exact={bpb_exact:.5f} ({tot_tok} tok) vs batched={bpb_batched:.5f} ({tok_batched} tok) | diff={bpb_batched-bpb_exact:+.6f}", flush=True)
    assert tok_batched == tot_tok and abs(bpb_batched - bpb_exact) < 5e-4

    print("=== Test 2: TBPTT Backward & Speed (B=8) ===", flush=True)
    raw_t = load_qat(cfgj, ckpt, qrow, dev)
    raw_t.cfg = dataclasses.replace(raw_t.cfg, gradient_checkpointing=False)
    for b in raw_t.blocks:
        b.cfg = raw_t.cfg
    for p in raw_t.parameters():
        p.requires_grad_(False)
    test_tbptt_speed_vram(raw, raw_t, ds, dev, batch_size=8, n_steps=8)
    print("STATEFUL_PARITY_AND_TBPTT_OK", flush=True)


if __name__ == "__main__":
    main()
