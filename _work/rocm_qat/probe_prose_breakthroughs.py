#!/usr/bin/env python3
"""Front 3 (Step 3): GPU Prose Breakthrough Probe:
  (b) SEMCACHE 2.0 (fast vectorized causal diag whitening, compact 48d/64d keys, prev1/prev2 boost, gated blend) on sim_cache_200k.pt
  (a) TF1 Context Window Extension (2048 vs 2560 vs 3072 vs 4096) on real bed_full long articles
  (c) Sparse-Activation FastWeights 2.0 (blocks 12..15 vs 4..15 vs 0..15, dual-timescale fast+slow, AdaGrad)
"""
from __future__ import annotations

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
import re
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
):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ["TFT_TREE"] = os.path.join(TRAIN_TF, "tree_overlay")

import dumpv2
from zctx import zpdump, zpaket
import rx3a

BED_FULL_WSL = r"\\wsl.localhost\Ubuntu\home\william_choi-kim\hutter_work\bed_full"
PRIOR0_HDR = r"\\wsl.localhost\Ubuntu\home\william_choi-kim\hutter_work\src\src\tf1\tf1_prior0_set_v14.h"
SIM_CACHE = os.path.join(HERE, "sim_cache_200k.pt")
SOFTPLUS_INV_1 = 0.5413248546129181
TOTAL_CODED_TOKENS_TEXT = 485_000_000.0


def load_prior0() -> np.ndarray:
    txt = open(PRIOR0_HDR, "r", encoding="utf-8").read()
    hex_vals = re.findall(r"0x([0-9a-fA-F]{4})", txt)
    assert len(hex_vals) == 208, f"Expected 208 prior0 values, got {len(hex_vals)}"
    u16 = np.array([int(x, 16) for x in hex_vals], dtype=np.uint16)
    return u16.view(np.float16).copy()


class BedFullReader:
    """Reads real articles + exact aligned PPMd priors directly from WSL bed_full via ppmd-quelle.u8."""

    def __init__(self, max_scan_rows: int = 80_000_000):
        t0 = time.perf_counter()
        zpaket.set_vocabulary(208)
        dump_dir = os.path.join(BED_FULL_WSL, "dump")
        pri_dir = os.path.join(BED_FULL_WSL, "priors")

        self.R = np.memmap(os.path.join(dump_dir, "paket-zeilen.bin"), dtype=dumpv2.SATZ, mode="r")
        assert int(self.R["src"][0]) == -2, "Missing PKD header"
        self.R = self.R[1:]

        self.zonen = np.memmap(os.path.join(dump_dir, "zonenmaske.u8"), dtype=np.uint8, mode="r")
        self.ppmd_bytes = np.memmap(os.path.join(pri_dir, "ppmd-bytes.uint8"), dtype=np.uint8, mode="r")
        self.ppmd_quelle = np.memmap(os.path.join(pri_dir, "ppmd-quelle.u8"), dtype=np.uint8, mode="r")
        self.n_priors = len(self.ppmd_bytes)
        self.priors_mm = np.memmap(
            os.path.join(pri_dir, "ppmd-probs.float16"), dtype=np.float16, mode="r", shape=(self.n_priors, 208)
        )
        self.prior0 = load_prior0()
        self.n_strom = len(self.zonen)

        # Build exact stream_to_ppmd via ppmd-quelle == 0 cleanly
        q_arr = np.asarray(self.ppmd_quelle)
        self.stream_to_ppmd = np.nonzero(q_arr == 0)[0].astype(np.int64)
        assert len(self.stream_to_ppmd) == self.n_strom, (len(self.stream_to_ppmd), self.n_strom)
        self.stream_tok = np.asarray(self.ppmd_bytes[self.stream_to_ppmd])

        # Scan first max_scan_rows of paket-zeilen.bin (~80M rows ~ 10-15% of enwik9) for long articles + exact pos>=2048 ratio
        n_scan = min(len(self.R), max_scan_rows)
        fl = np.asarray(self.R["fl"][:n_scan])
        self.doc_row_starts = np.nonzero((fl & dumpv2.DOKANFANG) != 0)[0].astype(np.int64)
        self.n_docs = len(self.doc_row_starts) - 1
        lens = np.diff(self.doc_row_starts)
        text_lens = lens[5:]
        tot_tok = int(text_lens.sum())
        gt2048_tok = int(np.maximum(text_lens - 2048, 0).sum())
        gt4096_tok = int(np.maximum(text_lens - 4096, 0).sum())
        self.frac_gt2048 = gt2048_tok / max(1, tot_tok)
        self.frac_gt4096 = gt4096_tok / max(1, tot_tok)
        print(
            f"[BedFull] Loaded {self.n_docs:,} docs from first {n_scan:,} rows in {time.perf_counter()-t0:.1f}s | "
            f"pos>=2048 frac={100*self.frac_gt2048:.2f}% | pos>=4096 frac={100*self.frac_gt4096:.2f}%",
            flush=True,
        )

    def doc_arrays(self, d: int):
        r0 = int(self.doc_row_starts[d])
        r1 = int(self.doc_row_starts[d + 1])
        sub = np.array(self.R[r0:r1], copy=True)
        f = dumpv2.felder(sub)
        L = r1 - r0
        dr = np.array([0, L], dtype=np.int64)
        valid_src = sub["src"][sub["src"] >= 0]
        ziel, ziel_tok, bewerte, _ = dumpv2.zielspalten(
            f, dr, 208, doc_ziel=np.array([0], dtype=np.int64), strom_tok=self.stream_tok
        )
        last_stream_row = int(np.nonzero(sub["src"] >= 0)[0][-1]) if len(valid_src) else L - 1
        bewerte[last_stream_row] = False

        prior_pos = dumpv2.priorziel(f, ziel)
        ps = np.where(prior_pos >= 1, prior_pos - 1, -1)
        valid = ps >= 0
        pm_idx = np.where(valid, self.stream_to_ppmd[np.clip(ps, 0, self.n_strom - 1)], 0)
        pri = np.array(self.priors_mm[pm_idx], dtype=np.float16, copy=True)
        if not valid.all():
            pri[~valid] = self.prior0
        eingabe = zpdump.packe(f["tok"], f["p1"], f["p2"], f["mb"], f["mc"], 2)
        return eingabe, ziel_tok, bewerte, pri


@torch.no_grad()
def phase_b_semcache2_probe(dev):
    print("\n=== PART (b): SEMCACHE 2.0 (Fast Vectorized Whitening, Compact 48d/64d Keys, Prev1/Prev2 Boost, Gated Blend) ===", flush=True)
    data = torch.load(SIM_CACHE, map_location="cpu", weights_only=True)
    h_sc = data["h_sc"].float()
    h_l12 = data["h_l12"].float()
    rlog = data["raw_logits"].to(dev).float()
    pterm = data["prior_term"].to(dev).float()
    plm0 = data["plm_out"].to(dev).float()
    y = data["y"].to(dev).long()
    mask = data["mask"].to(dev).bool()
    bset = set(int(b) for b in data["doc_bounds"].tolist())
    sc = float(data["softcap"].item())
    N = h_sc.shape[0]
    ln2 = math.log(2.0)

    base_lg = sc * (rlog / sc).tanh() + F.softplus(plm0 + SOFTPLUS_INV_1) * pterm
    base_probs = F.softmax(base_lg, dim=-1)
    p_top1 = base_probs.amax(dim=-1)
    n_sc = int(mask.sum())
    base_bpb = (-float(torch.log(base_probs[mask].gather(1, y[mask].unsqueeze(1)).clamp_min(1e-30)).sum().item()) / n_sc) / ln2
    print(f"  [Baseline TF1] {n_sc:,} scored tokens | bpb={base_bpb:.5f}", flush=True)

    # Strictly causal prev1 / prev2 token IDs
    y_cpu = y.cpu().numpy()
    m_cpu = mask.cpu().numpy()
    p1_c = np.full(N, -1, dtype=np.int16)
    p2_c = np.full(N, -1, dtype=np.int16)
    cur1 = -1; cur2 = -1
    for t in range(N):
        if t in bset:
            cur1 = -1; cur2 = -1
        p1_c[t] = cur1
        p2_c[t] = cur2
        if m_cpu[t]:
            cur2 = cur1
            cur1 = int(y_cpu[t])
    prev1 = torch.from_numpy(p1_c).to(dev)
    prev2 = torch.from_numpy(p2_c).to(dev)

    # Vectorized strictly causal mean & diag std over calibration positions (mask & p_top1 < 0.90)
    cal = ((mask & (p_top1 < 0.90)).cpu().to(torch.float64))  # [N]
    def build_key(raw_cpu, whiten: bool):
        x64 = raw_cpu.to(torch.float64)
        xc = x64 * cal[:, None]
        csum = torch.cumsum(xc, dim=0)
        csum2 = torch.cumsum(xc * x64, dim=0)
        cnt = torch.cumsum(cal, dim=0)
        # Strictly causal: stats BEFORE position t (shift right by 1)
        sum_prev = F.pad(csum[:-1], (0, 0, 1, 0))
        sum2_prev = F.pad(csum2[:-1], (0, 0, 1, 0))
        cnt_prev = F.pad(cnt[:-1], (1, 0))
        c_safe = cnt_prev.clamp_min(1.0)[:, None]
        mu = sum_prev / c_safe
        if whiten:
            var = (sum2_prev / c_safe) - mu * mu
            inv_std = torch.rsqrt(var.clamp_min(0.0) + 1e-4)
            out = torch.where(cnt_prev[:, None] >= 2.0, (x64 - mu) * inv_std, x64)
        else:
            out = torch.where(cnt_prev[:, None] >= 2.0, x64 - mu, x64)
        return F.normalize(out.float().to(dev), dim=-1)

    k_sc_raw = build_key(h_sc, whiten=False)
    k_sc_wh = build_key(h_sc, whiten=True)
    k_l12_wh = build_key(h_l12, whiten=True)

    g = torch.Generator(device=dev).manual_seed(2026)
    P64 = torch.linalg.qr(torch.randn(192, 64, generator=g, device=dev))[0]
    P48 = P64[:, :48].contiguous()
    k_sc_wh64 = F.normalize(k_sc_wh @ P64, dim=-1)
    k_sc_wh48 = F.normalize(k_sc_wh @ P48, dim=-1)

    store_mask = mask & (p_top1 < 0.95)
    look_mask = mask & (p_top1 < 0.99)
    store_idx = torch.nonzero(store_mask, as_tuple=False).squeeze(1)
    store_y = y[store_idx]
    store_p1 = prev1[store_idx]
    store_p2 = prev2[store_idx]
    look_pos = torch.nonzero(look_mask, as_tuple=False).squeeze(1)
    V = base_probs.shape[1]

    def eval_knn(name, keys, temp=0.02, beta1=0.0, beta2=0.0, rec_alpha=0.0, top_k=32, sim_gate=0.80):
        t0 = time.perf_counter()
        k_store = keys[store_idx]
        p_knn_all = base_probs.clone()
        smax_all = torch.zeros(N, device=dev, dtype=torch.float32)
        B = 512
        for i0 in range(0, len(look_pos), B):
            qpos = look_pos[i0 : i0 + B]
            qk = keys[qpos]
            valid_end = int(torch.searchsorted(store_idx, qpos[-1] - 1024, right=True).item())
            if valid_end == 0:
                continue
            sims = qk @ k_store[:valid_end].T
            ages = qpos[:, None] - store_idx[:valid_end][None, :]
            if beta1 != 0.0:
                qp1 = prev1[qpos][:, None]
                sp1 = store_p1[:valid_end][None, :]
                sims = sims + beta1 * ((qp1 >= 0) & (qp1 == sp1)).float()
            if beta2 != 0.0:
                qp2 = prev2[qpos][:, None]
                sp2 = store_p2[:valid_end][None, :]
                sims = sims + beta2 * ((qp2 >= 0) & (qp2 == sp2)).float()
            if rec_alpha > 0.0:
                sims = sims - rec_alpha * torch.log1p(ages.clamp_min(0).float() / 10000.0)
            sims.masked_fill_(ages < 1024, -1e9)
            topv, topi = sims.topk(min(top_k, valid_end), dim=-1)
            row_ok = topv[:, 0] > -1e4
            smax_all[qpos] = torch.where(row_ok, topv[:, 0], torch.zeros_like(topv[:, 0]))
            w = torch.softmax(topv / temp, dim=-1) * row_ok[:, None].float()
            pk = torch.zeros(len(qpos), V, device=dev, dtype=torch.float32)
            pk.scatter_add_(1, store_y[topi], w)
            mass = pk.sum(dim=-1, keepdim=True)
            p_knn_all[qpos] = torch.where(mass > 0.0, pk / mass.clamp_min(1e-12), base_probs[qpos])

        pb_m = base_probs[mask]
        pk_m = p_knn_all[mask]
        sm_m = smax_all[mask]
        gate_hi = (sm_m >= sim_gate).unsqueeze(1)
        pct_hi = 100.0 * float(gate_hi.float().mean().item())
        mean_cos = float(smax_all[look_pos].mean().item())
        ym = y[mask].unsqueeze(1)

        best_d = 0.0; best_w = 0.0
        for w in (0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40):
            eff_w = torch.where(gate_hi, torch.full_like(sm_m, w).unsqueeze(1), torch.zeros_like(sm_m).unsqueeze(1))
            pm = ((1.0 - eff_w) * pb_m + eff_w * pk_m).clamp_min(1e-30)
            bpb = (-float(torch.log(pm.gather(1, ym)).sum().item()) / n_sc) / ln2
            if (bpb - base_bpb) < best_d:
                best_d = bpb - base_bpb
                best_w = w
        est_kb = best_d * TOTAL_CODED_TOKENS_TEXT / 8.0 / 1024.0
        print(
            f"  [{name:34s}] mean_s={mean_cos:.3f} hit>={sim_gate:.2f}:{pct_hi:4.1f}% | "
            f"dbpb={best_d:+.5f} (w={best_w:.2f}) | est={est_kb:+7.1f} KB ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )
        return p_knn_all, gate_hi, best_d

    p_raw, g_raw, _ = eval_knn("1.Base_mean(h_sc,192d)", k_sc_raw, sim_gate=0.82)
    p_wh, g_wh, _ = eval_knn("2.Whiten_diag(h_sc,192d)", k_sc_wh, sim_gate=0.80)
    eval_knn("3.Compact_wh(h_sc,64d)", k_sc_wh64, sim_gate=0.80)
    eval_knn("4.Compact_wh(h_sc,48d)", k_sc_wh48, sim_gate=0.80)
    eval_knn("5a.Wh192+prev1(b=0.05)", k_sc_wh, beta1=0.05, sim_gate=0.82)
    p_p1, g_p1, _ = eval_knn("5b.Wh192+prev1(b=0.10)", k_sc_wh, beta1=0.10, sim_gate=0.85)
    eval_knn("5c.Wh192+prev1(0.05)+prev2(0.03)", k_sc_wh, beta1=0.05, beta2=0.03, sim_gate=0.85)
    eval_knn("6.Wh192+recency(0.005)", k_sc_wh, rec_alpha=0.005, sim_gate=0.80)
    p_l12_raw, g_l0, _ = eval_knn("7a.Whiten_l12(no_prev)", k_l12_wh, sim_gate=0.80)
    p_l12_p1, g_l1, _ = eval_knn("7b.Whiten_l12+prev1(0.10)", k_l12_wh, beta1=0.10, sim_gate=0.85)

    pb_m = base_probs[mask]
    ym = y[mask].unsqueeze(1)
    def best_2c(pa, ga, pb_, gb):
        pam, pbm = pa[mask], pb_[mask]
        bd = 0.0; bw = (0.0, 0.0)
        for w1 in (0.10, 0.15, 0.25, 0.35):
            for w2 in (0.05, 0.10, 0.15, 0.20):
                ew1 = torch.where(ga, torch.tensor(w1, device=dev), torch.tensor(0.0, device=dev))
                ew2 = torch.where(gb, torch.tensor(w2, device=dev), torch.tensor(0.0, device=dev))
                ew0 = 1.0 - ew1 - ew2
                pm = (ew0 * pb_m + ew1 * pam + ew2 * pbm).clamp_min(1e-30)
                bpb = (-float(torch.log(pm.gather(1, ym)).sum().item()) / n_sc) / ln2
                if (bpb - base_bpb) < bd:
                    bd = bpb - base_bpb; bw = (w1, w2)
        return bd, bw

    d2_base, bw0 = best_2c(p_raw, g_raw, p_l12_raw, g_l0)
    d2_new, bw1 = best_2c(p_p1, g_p1, p_l12_p1, g_l1)
    diff2 = d2_new - d2_base
    print(f"  [2-Cache Comparison] base={d2_base:+.5f} {bw0} -> new(wh+prev1)={d2_new:+.5f} {bw1} | delta={diff2:+.5f} bpb (~{diff2*TOTAL_CODED_TOKENS_TEXT/8/1024:+.1f} KB)", flush=True)


@torch.no_grad()
def phase_ac_window_and_fw2(dev):
    reader = BedFullReader(max_scan_rows=80_000_000)
    lens = np.diff(reader.doc_row_starts)
    cand = [int(d) for d in range(5, reader.n_docs) if 4200 <= lens[d] <= 16384]
    picks = [cand[i] for i in np.linspace(0, len(cand) - 1, min(35, len(cand)), dtype=int)]
    docs = [reader.doc_arrays(d) for d in picks]
    tot_tok = sum(len(x) for x, _, _, _ in docs)
    tot_sc = sum(int(m.sum()) for _, _, m, _ in docs)
    sc_gt2048 = sum(int(m[2048:].sum()) for _, _, m, _ in docs)
    print(f"\n=== PART (a): TF1 CONTEXT WINDOW EXTENSION ({len(docs)} long docs, {tot_tok:,} tok, {tot_sc:,} scored, {sc_gt2048:,} at pos>=2048) ===", flush=True)

    cfgj = json.load(open(os.path.join(HERE, "cfg_rocm_qat.json")))
    raw, _ = rx3a.build_model(cfgj, "qat", dev, main=False)
    rx3a.load_init(raw, os.path.join(HERE, "roundtrip_out", "strict_fp32.tch"), strict=False, device=dev, main=False)
    rx3a.install_mixed(raw, os.path.join(HERE, "roundtrip_out", "qrow.npz"), main=False)
    raw.cfg = dataclasses.replace(raw.cfg, gradient_checkpointing=False)
    for b in raw.blocks:
        b.cfg = raw.cfg
    raw.eval()

    ln2 = math.log(2.0)
    win_res = {}
    for w in (2048, 2560, 3072, 4096):
        t0 = time.perf_counter()
        nll_lo = nll_hi = 0.0
        n_lo = n_hi = 0
        for x, y, m, p in docs:
            xb = torch.from_numpy(x)[None, :].to(dev)
            yb = torch.from_numpy(y).to(dev).long()
            mb = torch.from_numpy(m).to(dev).bool()
            pb = torch.from_numpy(p)[None, :].to(dev)
            xn = raw.compute_last_activation(input_tokens=xb, priors=pb, cumulative_sequence_lengths=None, override_window_size=w)
            lg = raw.last_activation_to_logits(xn, priors=pb)[0].float()
            ce = F.cross_entropy(lg, yb, reduction="none")
            m_lo = mb.clone(); m_lo[2048:] = False
            m_hi = mb.clone(); m_hi[:2048] = False
            if m_lo.any():
                nll_lo += float(ce[m_lo].sum().item()); n_lo += int(m_lo.sum())
            if m_hi.any():
                nll_hi += float(ce[m_hi].sum().item()); n_hi += int(m_hi.sum())
        bpb_lo = (nll_lo / n_lo) / ln2
        bpb_hi = (nll_hi / n_hi) / ln2
        bpb_all = ((nll_lo + nll_hi) / (n_lo + n_hi)) / ln2
        win_res[w] = (bpb_lo, bpb_hi, bpb_all)
        d_hi = bpb_hi - win_res[2048][1]
        est_kb = d_hi * reader.frac_gt2048 * TOTAL_CODED_TOKENS_TEXT / 8.0 / 1024.0
        print(f"  [Window={w:4d}] bpb(<2048)={bpb_lo:.5f} | bpb(>=2048)={bpb_hi:.5f} (delta={d_hi:+.5f}) | est_enwik9={est_kb:+7.1f} KB ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Part (c): Extract sparse MLP relu^2 activations (blocks 0..15)
    print("\n=== PART (c): SPARSE FAST-WEIGHTS 2.0 PROBE (blocks 0..15, dual timescale, AdaGrad) ===", flush=True)
    sub_docs = docs[:18]
    h_caps = [None] * 16
    hooks = []
    for li in range(16):
        def mk_hk(idx):
            return lambda _m, a: h_caps.__setitem__(idx, a[0].detach())
        hooks.append(raw.blocks[li].mlp.down.register_forward_pre_hook(mk_hk(li)))

    sc_list = []
    try:
        for x, y, m, p in sub_docs:
            xb = torch.from_numpy(x)[None, :].to(dev)
            yb = torch.from_numpy(y).long()
            mb = torch.from_numpy(m).bool()
            pb = torch.from_numpy(p)[None, :].to(dev)
            xn = raw.compute_last_activation(input_tokens=xb, priors=pb, cumulative_sequence_lengths=None, override_window_size=2048)
            raw_lg = raw.unembedding(xn, initialize_scales=rx3a.InitializeScales(None, None))
            plm_out = raw.logit_mixing_head(xn, initialize_scales=rx3a.InitializeScales(None, None))
            p_log = pb.float().log().clamp(min=raw.cfg.prior_logprob_cap)
            p_term = p_log - p_log.mean(dim=-1, keepdim=True)

            idx32 = []
            val32 = []
            for li in range(16):
                hm = h_caps[li][0].float()
                _, ti = hm.abs().topk(32, dim=-1)
                sv = hm.gather(1, ti)
                idx32.append(ti.to(torch.int16).cpu())
                val32.append(sv.half().cpu())
            sc_list.append(dict(
                xn=xn[0].float().cpu(),
                rlog=raw_lg[0].float().cpu(),
                pterm=p_term[0].float().cpu(),
                plm0=plm_out[0, :, 0].float().cpu(),
                y=yb.cpu(),
                mask=mb.cpu(),
                idx32=torch.stack(idx32, dim=0),
                val32=torch.stack(val32, dim=0),
            ))
    finally:
        for hk in hooks:
            hk.remove()

    W_u = raw.unembedding.weight.detach().float().cpu()
    Wu_mat = W_u if W_u.shape == (208, 192) else W_u.T
    sc = float(raw.cfg.logit_softcap)
    inv_sc = 1.0 / sc

    tot_sc_c = sum(int(d["mask"].sum()) for d in sc_list)
    nll0 = 0.0
    for d in sc_list:
        m = d["mask"]
        lg = sc * (d["rlog"][m] * inv_sc).tanh() + F.softplus(d["plm0"][m].unsqueeze(-1) + SOFTPLUS_INV_1) * d["pterm"][m]
        nll0 += float(F.cross_entropy(lg, d["y"][m], reduction="sum").item())
    bpb0 = (nll0 / tot_sc_c) / ln2
    print(f"  [FW2 Subset Static TF1] {tot_sc_c:,} scored tok | Wu={tuple(Wu_mat.shape)} | bpb={bpb0:.5f}", flush=True)

    def eval_fw(name, first_blk=12, kap_base=0.006, gamma_slow=1.0, fast_kap=0.0, fast_gamma=0.996, adagrad=False):
        t0 = time.perf_counter()
        nblk = 16 - first_blk
        dW = torch.zeros(nblk, 1024, 192, dtype=torch.float32)
        dWf = torch.zeros(4, 1024, 192, dtype=torch.float32) if fast_kap > 0 else None
        g2 = torch.ones(nblk, 1024, dtype=torch.float32) * 1e-3 if adagrad else None
        step_u = 0
        nll_s = 0.0

        for d in sc_list:
            rlog = d["rlog"]; pterm = d["pterm"]; plm0 = d["plm0"]
            y = d["y"]; mask = d["mask"]; idx32 = d["idx32"]; val32 = d["val32"]
            L = len(y)
            for t in range(L):
                if not bool(mask[t]):
                    continue
                dx = torch.zeros(192, dtype=torch.float32)
                h_norms = 0.0
                for b in range(nblk):
                    bi = first_blk + b
                    ii = idx32[bi, t].long()
                    vv = val32[bi, t].float()
                    dx.addmv_(dW[b, ii].T, vv)
                    if dWf is not None and bi >= 12:
                        dx.addmv_(dWf[bi - 12, ii].T, vv)
                    h_norms += float((vv * vv).sum().item())

                delta_lg = Wu_mat @ dx
                raw_t = rlog[t] + delta_lg
                pw = math.log1p(math.exp(float(plm0[t].item()) + SOFTPLUS_INV_1))
                th = (raw_t * inv_sc).tanh()
                lg_t = sc * th + pw * pterm[t]
                lp_t = F.log_softmax(lg_t, dim=0)
                yt = int(y[t].item())
                nll_s -= float(lp_t[yt].item())

                probs = lp_t.exp()
                probs[yt] -= 1.0
                g_raw = probs * (1.0 - th * th)
                gx = g_raw @ Wu_mat

                step_u += 1
                kap_t = 1.5e-3 + (kap_base - 1.5e-3) / (1.0 + step_u / 8000.0)
                denom = 1.0 + h_norms
                for b in range(nblk):
                    bi = first_blk + b
                    ii = idx32[bi, t].long()
                    vv = val32[bi, t].float()
                    if gamma_slow < 1.0:
                        dW[b].mul_(gamma_slow)
                    if adagrad:
                        g2[b, ii] += (vv * vv) * float((gx * gx).mean().item())
                        sc_b = kap_t / torch.sqrt(g2[b, ii])
                        dW[b, ii] -= (sc_b * vv)[:, None] * gx[None, :]
                    else:
                        dW[b, ii] -= ((kap_t / denom) * vv)[:, None] * gx[None, :]
                    if dWf is not None and bi >= 12:
                        bf = bi - 12
                        dWf[bf].mul_(fast_gamma)
                        dWf[bf, ii] -= ((fast_kap / denom) * vv)[:, None] * gx[None, :]

        bpb = (nll_s / tot_sc_c) / ln2
        dbpb = bpb - bpb0
        est_kb = dbpb * TOTAL_CODED_TOKENS_TEXT / 8.0 / 1024.0
        print(f"  [{name:34s}] bpb={bpb:.5f} (delta={dbpb:+.5f}) | est_enwik9={est_kb:+8.1f} KB ({time.perf_counter()-t0:.1f}s)", flush=True)

    eval_fw("FW_b12..15 (release-like)", first_blk=12, kap_base=0.006)
    eval_fw("FW_b4..15 (our shipped v7/v8i)", first_blk=4, kap_base=0.006)
    eval_fw("FW_b0..15 (all 16 blocks)", first_blk=0, kap_base=0.006)
    eval_fw("FW_b4..15+fast(kap=0.015,g=0.996)", first_blk=4, kap_base=0.006, fast_kap=0.015, fast_gamma=0.996)
    eval_fw("FW_b0..15+fast(kap=0.020,g=0.995)", first_blk=0, kap_base=0.006, fast_kap=0.020, fast_gamma=0.995)
    eval_fw("FW_b4..15+AdaGrad", first_blk=4, kap_base=0.02, adagrad=True)


def main():
    dev = torch.device("cuda")
    phase_b_semcache2_probe(dev)
    phase_ac_window_and_fw2(dev)


if __name__ == "__main__":
    main()
