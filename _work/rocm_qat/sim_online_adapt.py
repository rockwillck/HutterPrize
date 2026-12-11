#!/usr/bin/env python3
"""Offline simulator on ~200K pkg_full tokens: FastWeights 2.0 (online dU+db+plm) & SEMCACHE 2.0 (whitened/multi-layer)."""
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
    os.path.join(TRAIN_TF, "3_train"),
    os.path.join(TRAIN_TF, "3_train", "tree"),
):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ["TFT_TREE"] = os.path.join(TRAIN_TF, "tree_overlay")

import rx3a
from c40_data import C40Dataset


CACHE_PATH = os.path.join(HERE, "sim_cache_200k.pt")
SOFTPLUS_INV_1 = 0.5413248546129181


def phase_a_extract(max_scored_target: int = 200000):
    if os.path.exists(CACHE_PATH):
        print(f"[Phase A] Reusing cached {CACHE_PATH}", flush=True)
        return torch.load(CACHE_PATH, map_location="cpu", weights_only=True)

    t0 = time.perf_counter()
    dev = torch.device("cuda")
    ds = C40Dataset(pkg_dir=os.path.join(WORK, "pkg_full"))
    cfgj = json.load(open(os.path.join(HERE, "cfg_rocm_qat.json")))
    raw, cfg = rx3a.build_model(cfgj, "qat", dev, main=False)
    rx3a.load_init(raw, os.path.join(HERE, "roundtrip_out", "strict_fp32.tch"), strict=False, device=dev, main=False)
    rx3a.install_mixed(raw, os.path.join(HERE, "roundtrip_out", "qrow.npz"), main=False)
    raw.cfg = dataclasses.replace(raw.cfg, gradient_checkpointing=False)
    for b in raw.blocks:
        b.cfg = raw.cfg
    raw.eval()

    # Sample ~20-60 articles stratified across enwik9 (skipping 0..4 metadata/slot articles) to get ~200K contiguous scored tokens
    cand_docs = np.linspace(50, ds.n_docs - 50, 80, dtype=int).tolist()
    hcap = {}
    hk1 = raw.blocks[-1].mlp.register_forward_pre_hook(lambda _m, a: hcap.__setitem__("h_sc", a[0].detach()))
    hk2 = raw.blocks[12].attention.register_forward_pre_hook(lambda _m, a: hcap.__setitem__("h_l12", a[0].detach()))

    xs, hscs, hl12s, rlogs, pterms, plmouts, ys, ms, bnds = [], [], [], [], [], [], [], [], []
    scored_tot = 0
    loss_ref_sum = 0.0
    loss_rec_sum = 0.0
    pos_acc = 0

    try:
        with torch.no_grad():
            for d in cand_docs:
                x, y, m, p = ds.doc_arrays(int(d))
                L = len(x)
                # Keep full contiguous articles up to 16384 tokens
                if L > 16384:
                    continue
                xb = torch.from_numpy(x)[None, :].to(dev)
                yb = torch.from_numpy(y)[None, :]
                mb = torch.from_numpy(m)[None, :]
                pb = torch.from_numpy(p)[None, :].to(dev)

                xn = raw.compute_last_activation(input_tokens=xb, priors=pb, cumulative_sequence_lengths=None, override_window_size=None)
                logits_ref = raw.last_activation_to_logits(xn, priors=pb)

                # Reconstruct exact components
                raw_lg = raw.unembedding(xn, initialize_scales=rx3a.InitializeScales(None, None))
                plm_out = raw.logit_mixing_head(xn, initialize_scales=rx3a.InitializeScales(None, None))
                p_log = pb.float().log().clamp(min=raw.cfg.prior_logprob_cap)
                p_term = p_log - p_log.mean(dim=-1, keepdim=True)

                sc = raw.cfg.logit_softcap
                rec_lg = sc * (raw_lg.float() / sc).tanh() + F.softplus(plm_out.float() + SOFTPLUS_INV_1) * p_term
                mf = mb[0].bool()
                nt = int(mf.sum())
                if nt == 0:
                    continue
                l_ref = float(F.cross_entropy(logits_ref[0][mf].float(), yb[0][mf].to(dev).long(), reduction="sum").item())
                l_rec = float(F.cross_entropy(rec_lg[0][mf].to(dev), yb[0][mf].to(dev).long(), reduction="sum").item())
                loss_ref_sum += l_ref
                loss_rec_sum += l_rec

                xs.append(xn[0].half().cpu())
                hscs.append(hcap["h_sc"][0].half().cpu())
                hl12s.append(hcap["h_l12"][0].half().cpu())
                rlogs.append(raw_lg[0].half().cpu())
                pterms.append(p_term[0].half().cpu())
                plmouts.append(plm_out[0].half().cpu())
                ys.append(yb[0].cpu())
                ms.append(mf.cpu())
                bnds.append(pos_acc)
                pos_acc += L
                scored_tot += nt
                if scored_tot >= max_scored_target:
                    break
    finally:
        hk1.remove()
        hk2.remove()

    bpb_ref = (loss_ref_sum / scored_tot) / math.log(2.0)
    bpb_rec = (loss_rec_sum / scored_tot) / math.log(2.0)
    assert abs(bpb_ref - bpb_rec) < 2e-4, f"Reconstruction mismatch: {bpb_ref:.6f} vs {bpb_rec:.6f}"
    print(
        f"[Phase A] Extracted {len(bnds)} docs, {pos_acc:,} rows ({scored_tot:,} scored tok) in {time.perf_counter()-t0:.1f}s "
        f"| bpb_ref={bpb_ref:.6f} vs bpb_rec={bpb_rec:.6f} (diff={bpb_rec-bpb_ref:+.6f})",
        flush=True,
    )
    data = {
        "xn": torch.cat(xs, dim=0),
        "h_sc": torch.cat(hscs, dim=0),
        "h_l12": torch.cat(hl12s, dim=0),
        "raw_logits": torch.cat(rlogs, dim=0),
        "prior_term": torch.cat(pterms, dim=0),
        "plm_out": torch.cat(plmouts, dim=0),
        "y": torch.cat(ys, dim=0),
        "mask": torch.cat(ms, dim=0),
        "doc_bounds": torch.tensor(bnds, dtype=torch.int64),
        "softcap": torch.tensor(float(raw.cfg.logit_softcap)),
        "bpb_ref": torch.tensor(bpb_ref),
    }
    torch.save(data, CACHE_PATH)
    return data


@torch.no_grad()
def phase_b_fastweights2(data, dev):
    print("\n=== Phase B: FastWeights 2.0 (Strictly Causal Token-by-Token Online Head Adaptation) ===", flush=True)
    # Use CPU tensors so 208x192 (156 KB, L2-resident!) has zero GPU kernel-launch overhead
    xn = data["xn"].cpu().float()       # [N, 192]
    rlog = data["raw_logits"].cpu().float()
    pterm = data["prior_term"].cpu().float()
    plm0 = data["plm_out"].cpu().float()
    y = data["y"].cpu().long()
    mask = data["mask"].cpu().bool()
    sc = float(data["softcap"].item())
    inv_sc = 1.0 / sc
    bset = set(int(b) for b in data["doc_bounds"].tolist())
    N, D = xn.shape
    V = rlog.shape[1]
    ln2 = math.log(2.0)

    # Static Teacher probabilities on every scored token (for 50/50 & optimal mixture estimate with FW2)
    base_lg = sc * (rlog * inv_sc).tanh() + F.softplus(plm0 + SOFTPLUS_INV_1) * pterm
    base_lps = F.log_softmax(base_lg, dim=-1)
    n_sc = int(mask.sum())
    base_nll = float(F.nll_loss(base_lps[mask], y[mask], reduction="sum").item())
    base_bpb = (base_nll / n_sc) / ln2
    print(f"  [Baseline Static Teacher] {n_sc:,} scored tok | bpb={base_bpb:.5f}", flush=True)

    # Precompute numpy/torch helpers for fast inner loop
    inv_n2_arr = (1.0 / (xn.pow(2).sum(dim=-1) + 1.0)).tolist()
    mask_list = mask.tolist()
    y_list = y.tolist()
    scored_pos = [i for i, m in enumerate(mask_list) if m]
    idx_map = {pos: k for k, pos in enumerate(scored_pos)}

    def eval_config(name, lr_u=0.0, gamma_u=1.0, lr_b=0.0, gamma_b=0.995, lr_plm=0.0, reset_doc=False, slow_lr_u=0.0):
        dU = torch.zeros(V, D, dtype=torch.float32) if lr_u > 0 else None
        dU_slow = torch.zeros(V, D, dtype=torch.float32) if slow_lr_u > 0 else None
        db = torch.zeros(V, dtype=torch.float32) if lr_b > 0 else None
        d_plm = 0.0

        lps_out = torch.empty(n_sc, V, dtype=torch.float32)
        nll_sum = 0.0
        t0 = time.perf_counter()

        for t in range(N):
            if reset_doc and t in bset:
                if dU is not None:
                    dU.zero_()
                if db is not None:
                    db.zero_()
            if not mask_list[t]:
                if gamma_u < 1.0 and dU is not None:
                    dU.mul_(gamma_u)
                if gamma_b < 1.0 and db is not None:
                    db.mul_(gamma_b)
                continue

            xt = xn[t]
            raw_t = rlog[t].clone()
            if dU is not None:
                raw_t.addmv_(dU, xt)
            if dU_slow is not None:
                raw_t.addmv_(dU_slow, xt)
            if db is not None:
                raw_t.add_(db)

            plm_arg = float(plm0[t].item()) + d_plm + SOFTPLUS_INV_1
            # softplus(z) = log(1 + exp(z)) cleanly capped
            pw = math.log1p(math.exp(plm_arg)) if plm_arg < 20.0 else plm_arg
            th = (raw_t * inv_sc).tanh()
            lg_t = sc * th + pw * pterm[t]
            lp_t = F.log_softmax(lg_t, dim=0)
            yt = y_list[t]
            nll_sum -= float(lp_t[yt].item())
            lps_out[idx_map[t]] = lp_t

            # Causal gradient dL / d(lg_t) = p - one_hot(y)
            dl = lp_t.exp()
            dl[yt] -= 1.0
            g_raw = dl * (1.0 - th * th)

            inv_n2 = inv_n2_arr[t]
            if dU is not None:
                if gamma_u < 1.0:
                    dU.mul_(gamma_u)
                dU.addr_(g_raw, xt, alpha=-(lr_u * inv_n2))

            if dU_slow is not None:
                dU_slow.addr_(g_raw, xt, alpha=-(slow_lr_u * inv_n2))

            if db is not None:
                if gamma_b < 1.0:
                    db.mul_(gamma_b)
                db.add_(g_raw, alpha=-lr_b)

            if lr_plm > 0.0:
                g_pw = float(torch.dot(dl, pterm[t]).item())
                sig = 1.0 / (1.0 + math.exp(-plm_arg))
                d_plm -= lr_plm * g_pw * sig

        bpb = (nll_sum / n_sc) / ln2
        dbpb = bpb - base_bpb
        lps_b = base_lps[mask]
        ym = y[mask].unsqueeze(1)
        best_mix_bpb = base_bpb
        best_a = 0.0
        for a in (0.15, 0.25, 0.35, 0.50, 0.70, 0.85, 1.00):
            m_lp = torch.logaddexp(lps_b + math.log(max(1.0 - a, 1e-9)), lps_out + math.log(max(a, 1e-9)))
            mb = (-float(m_lp.gather(1, ym).sum().item()) / n_sc) / ln2
            if mb < best_mix_bpb:
                best_mix_bpb = mb
                best_a = a
        mix50 = (-float((torch.logaddexp(lps_b, lps_out) - math.log(2.0)).gather(1, ym).sum().item()) / n_sc) / ln2
        print(
            f"  [{name:34s}] solo={bpb:.5f} ({dbpb:+.5f} bpb) | mix50={mix50-base_bpb:+.5f} | best({best_a:.2f})={best_mix_bpb-base_bpb:+.5f} bpb ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

    eval_config("db_fast(lr=0.02,g=0.995)", lr_b=0.02, gamma_b=0.995)
    eval_config("dU_slow(lr=0.02,g=1.0)", lr_u=0.02, gamma_u=1.0)
    eval_config("dU_slow(lr=0.08,g=1.0)", lr_u=0.08, gamma_u=1.0)
    eval_config("dU_fast(lr=0.25,g=0.995)", lr_u=0.25, gamma_u=0.995)
    eval_config("dU_fast(lr=0.50,g=0.997,rst)", lr_u=0.50, gamma_u=0.997, reset_doc=True)
    eval_config("dU_fast+db(0.4/0.02,g=0.995,rst)", lr_u=0.40, gamma_u=0.995, lr_b=0.02, gamma_b=0.995, reset_doc=True)
    eval_config("dual(slow0.05+fast0.4,db,plm)", lr_u=0.40, gamma_u=0.995, lr_b=0.02, gamma_b=0.995, slow_lr_u=0.05, lr_plm=0.01, reset_doc=True)
    eval_config("dual(slow0.08+fast0.7,db,plm)", lr_u=0.70, gamma_u=0.996, lr_b=0.03, gamma_b=0.995, slow_lr_u=0.08, lr_plm=0.02, reset_doc=False)


@torch.no_grad()
def phase_c_semcache2(data, dev):
    print("\n=== Phase C: SEMCACHE 2.0 (Causal Key Whitening, Multi-Layer Fusion, Recency/Temp) ===", flush=True)
    h_sc = data["h_sc"].to(dev).float()
    h_l12 = data["h_l12"].to(dev).float()
    rlog = data["raw_logits"].to(dev).float()
    pterm = data["prior_term"].to(dev).float()
    plm0 = data["plm_out"].to(dev).float()
    y = data["y"].to(dev).long()
    mask = data["mask"].to(dev).bool()
    sc = float(data["softcap"].item())
    N = h_sc.shape[0]
    ln2 = math.log(2.0)

    base_lg = sc * (rlog / sc).tanh() + F.softplus(plm0 + SOFTPLUS_INV_1) * pterm
    base_probs = F.softmax(base_lg, dim=-1)
    p_top1 = base_probs.amax(dim=-1)
    n_sc = int(mask.sum())
    base_bpb = (-float(torch.log(base_probs[mask].gather(1, y[mask].unsqueeze(1)).clamp_min(1e-30)).sum().item()) / n_sc) / ln2

    def build_key(raw_x, whiten: bool):
        # Strictly causal online running mean (and variance if whiten) at store/calq positions
        out = torch.empty_like(raw_x)
        mu = torch.zeros(raw_x.shape[1], device=dev, dtype=torch.float32)
        m2 = torch.zeros(raw_x.shape[1], device=dev, dtype=torch.float32)
        cnt = 0
        for t in range(N):
            if mask[t] and float(p_top1[t].item()) < 0.90:
                cnt += 1
                delta = raw_x[t] - mu
                mu.add_(delta / float(cnt))
                delta2 = raw_x[t] - mu
                m2.add_(delta * delta2)
            if cnt >= 2:
                if whiten:
                    inv_std = torch.rsqrt(m2 / float(cnt - 1) + 1e-4)
                    out[t] = (raw_x[t] - mu) * inv_std
                else:
                    out[t] = raw_x[t] - mu
            else:
                out[t] = raw_x[t]
        return F.normalize(out, dim=-1)

    g = torch.Generator(device=dev).manual_seed(2026)
    proj = (torch.randint(0, 2, (384, 128), generator=g, device=dev, dtype=torch.float32) * 2.0 - 1.0) / math.sqrt(128.0)

    k_sc_raw = build_key(h_sc, whiten=False)
    k_sc_wh = build_key(h_sc, whiten=True)
    k_l12_wh = build_key(h_l12, whiten=True)
    k_fused_wh = F.normalize(torch.cat([k_sc_wh, k_l12_wh], dim=-1) @ proj, dim=-1)

    # Precompute causal store/lookup positions
    store_mask = mask & (p_top1 < 0.95)
    look_mask = mask & (p_top1 < 0.99)
    store_idx = torch.nonzero(store_mask, as_tuple=False).squeeze(1)
    store_y = y[store_idx]
    V = base_probs.shape[1]

    def eval_knn(name, keys, temp=0.02, recency_alpha=0.0, top_k=32):
        # Vectorized chunked causal top-k over stored entries (up to ~120K store entries) with age >= 1024
        t0 = time.perf_counter()
        k_store = keys[store_idx]  # [Ns, D]
        look_pos = torch.nonzero(look_mask, as_tuple=False).squeeze(1)
        p_knn_all = base_probs.clone()  # at non-lookup pos, knn == base -> diff=0
        # Chunk over look_pos
        B = 512
        Ns = len(store_idx)
        for i0 in range(0, len(look_pos), B):
            qpos = look_pos[i0 : i0 + B]
            qk = keys[qpos]  # [b, D]
            # Find max store index <= qpos - 1024
            valid_end = int(torch.searchsorted(store_idx, qpos[-1] - 1024, right=True).item())
            if valid_end == 0:
                continue
            sims = qk @ k_store[:valid_end].T  # [b, valid_end]
            ages = qpos[:, None] - store_idx[:valid_end][None, :]
            sims.masked_fill_(ages < 1024, -1e9)
            if recency_alpha > 0.0:
                # Apply recency bonus carefully only to valid entries
                score = sims - recency_alpha * torch.log1p(ages.clamp_min(0).float() / 10000.0)
                topv, topi = score.topk(min(top_k, valid_end), dim=-1)
            else:
                topv, topi = sims.topk(min(top_k, valid_end), dim=-1)
            # Softmax over top-k
            row_ok = topv[:, 0] > -1e4
            w = torch.softmax(topv / temp, dim=-1) * row_ok[:, None].float()
            ty = store_y[topi]  # [b, k]
            pk = torch.zeros(len(qpos), V, device=dev, dtype=torch.float32)
            pk.scatter_add_(1, ty, w)
            # Smooth small floor with uniform/base where empty
            mass = pk.sum(dim=-1, keepdim=True)
            pk = torch.where(mass > 0.0, pk / mass.clamp_min(1e-12), base_probs[qpos])
            p_knn_all[qpos] = pk

        # Sweep blend weights alpha with base_probs
        pb_m = base_probs[mask]
        pk_m = p_knn_all[mask]
        ym = y[mask].unsqueeze(1)
        best_bpb = base_bpb
        best_w = 0.0
        w20_bpb = base_bpb
        for w in (0.05, 0.10, 0.15, 0.20, 0.30, 0.40):
            pm = ((1.0 - w) * pb_m + w * pk_m).clamp_min(1e-30)
            bpb = (-float(torch.log(pm.gather(1, ym)).sum().item()) / n_sc) / ln2
            if abs(w - 0.20) < 1e-6:
                w20_bpb = bpb
            if bpb < best_bpb:
                best_bpb = bpb
                best_w = w
        print(
            f"  [{name:34s}] w=0.20:{w20_bpb-base_bpb:+.5f} | best({best_w:.2f})={best_bpb-base_bpb:+.5f} bpb ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )
        return p_knn_all

    p1 = eval_knn("1.Base_mean(h_sc,T=0.02)", k_sc_raw, temp=0.02)
    p2 = eval_knn("2.Whitened(h_sc,T=0.02)", k_sc_wh, temp=0.02)
    eval_knn("3.Whitened(h_sc,T=0.03)", k_sc_wh, temp=0.03)
    eval_knn("4.Whitened(h_sc,T=0.02,rec=0.002)", k_sc_wh, temp=0.02, recency_alpha=0.002)
    p5 = eval_knn("5.Whitened(h_l12,T=0.02)", k_l12_wh, temp=0.02)
    eval_knn("6.Fused128_wh(sc+l12,T=0.02)", k_fused_wh, temp=0.02)

    # Check 2-cache blend p2 + p5 (separate wh_sc + wh_l12) vs p1
    pb_m = base_probs[mask]
    ym = y[mask].unsqueeze(1)
    p2m, p5m = p2[mask], p5[mask]
    best_2c = base_bpb
    for w1, w2 in ((0.15, 0.10), (0.20, 0.15), (0.25, 0.15), (0.20, 0.20)):
        pm = ((1.0 - w1 - w2) * pb_m + w1 * p2m + w2 * p5m).clamp_min(1e-30)
        bpb = (-float(torch.log(pm.gather(1, ym)).sum().item()) / n_sc) / ln2
        best_2c = min(best_2c, bpb)
    print(f"  [7.Separate 2-cache(wh_sc+wh_l12) ] best_blend={best_2c-base_bpb:+.5f} bpb", flush=True)


def main():
    dev = torch.device("cuda")
    data = phase_a_extract(200000)
    phase_b_fastweights2(data, dev)
    phase_c_semcache2(data, dev)


if __name__ == "__main__":
    main()
