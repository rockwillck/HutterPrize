#!/usr/bin/env python3
"""30s Diagnostic: Isolate Cause B (.c5 export parity) vs Cause A (hidden-state drift for BITLSTM & SEMCACHE)."""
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
    os.path.join(TRAIN_TF, "3_train", "export"),
    os.path.join(TRAIN_TF, "3_train", "export", "export4"),
    os.path.join(TRAIN_TF, "3_train", "export", "np2"),
):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ["TFT_TREE"] = os.path.join(TRAIN_TF, "tree_overlay")

import rx3a
import np2_container
from c40_data import C40Dataset
from batched_c1_qat import evaluate_val
from fisher_stepdown_qat import get_quantized_weight_modules
from pysrc.export_weights import _ACTIVATION_SCALE_SUFFIXES

MLP_UP = re.compile(r"^blocks\.(\d+)\.mlp\.up\.weight$")
MLP_DOWN = re.compile(r"^blocks\.(\d+)\.mlp\.down\.weight$")


def bf16_to_f32(arr: np.ndarray) -> np.ndarray:
    if arr.dtype == np.uint16:
        return (arr.astype(np.uint32) << 16).view(np.float32)
    return arr.astype(np.float32)


def load_model(cfgj, ckpt_path: str, qrow_path: str, dev, eval_mode: bool = True):
    raw, _ = rx3a.build_model(cfgj, "qat", dev, main=False)
    rx3a.load_init(raw, ckpt_path, strict=False, device=dev, main=False)
    rx3a.install_mixed(raw, qrow_path, main=False)
    raw.cfg = dataclasses.replace(raw.cfg, gradient_checkpointing=False)
    for b in raw.blocks:
        b.cfg = raw.cfg
    if eval_mode:
        raw.eval()
    return raw


def build_model_from_c5(cfgj, c5_path: str, dev):
    es = np2_container.read_container(c5_path)
    cont = {e.name: e.a for e in es}
    raw, _ = rx3a.build_model(cfgj, "fp32", dev, main=False)
    sd = raw.state_dict()
    new = {}
    qrows = {}
    pruned = {}
    zero_rows = {}
    for key, ref in sd.items():
        if key.endswith(".qrow") or key.endswith(".quantize_weight.scale"):
            continue
        if key.endswith(".weight") and (key[:-7] + ".quantize_weight.scale") in sd:
            q = cont[key + ".q"].astype(np.int32)
            s = bf16_to_f32(cont[key + ".scale"])
            shape = tuple(ref.shape)
            m_up, m_dn = MLP_UP.match(key), MLP_DOWN.match(key)
            if q.shape != shape:
                if m_up:
                    n = shape[0] - q.shape[0]
                    pruned[int(m_up.group(1))] = n
                    q = np.concatenate([q, np.zeros((n,) + shape[1:], np.int32)], 0)
                    s = np.concatenate([s, np.full(n, np.float32(np.median(s)), np.float32)])
                elif m_dn:
                    n = shape[1] - q.shape[1]
                    q = np.concatenate([q, np.zeros((shape[0], n), np.int32)], 1)
                else:
                    raise RuntimeError(f"Unexpected shape {key}: {q.shape} vs {shape}")
            z = (s == 0)
            if z.any():
                assert not q[z].any(), key
                s = s.copy()
                s[z] = np.float32(1e-30)
                zero_rows[key] = int(z.sum())
            w = q.astype(np.float32) * s.reshape((-1,) + (1,) * (q.ndim - 1))
            mq = np.abs(q.reshape(q.shape[0], -1)).max(1)
            qrows[key[:-7] + ".quantize_weight"] = (
                np.where(mq <= 1, 1, np.where(mq <= 3, 3, 7)).astype(np.float32)
                if not m_dn
                else np.full(q.shape[0], 7, np.float32)
            )
            new[key] = torch.from_numpy(np.ascontiguousarray(w)).to(ref.dtype)
            sk = key[:-7] + ".quantize_weight.scale"
            new[sk] = torch.from_numpy(s.copy()).reshape(sd[sk].shape).to(sd[sk].dtype)
        elif key.endswith(_ACTIVATION_SCALE_SUFFIXES):
            v = bf16_to_f32(cont[key])
            new[key] = torch.from_numpy(v.copy()).reshape(ref.shape).to(ref.dtype)
        else:
            v = bf16_to_f32(cont[key]) if cont[key].dtype == np.uint16 else cont[key]
            assert tuple(v.shape) == tuple(ref.shape), (key, v.shape, ref.shape)
            new[key] = torch.from_numpy(np.ascontiguousarray(v)).to(ref.dtype)

    missing, unexpected = raw.load_state_dict(new, strict=False)
    missing = [k for k in missing if not k.endswith(".qrow")]
    assert not missing and not unexpected, (missing, unexpected)

    # Install qrow matching the container integers
    mods = dict(raw.named_modules())
    for mname, qr in qrows.items():
        mods[mname].qrow = torch.tensor(qr, dtype=torch.float32, device=dev)
    raw.cfg = dataclasses.replace(raw.cfg, gradient_checkpointing=False)
    for b in raw.blocks:
        b.cfg = raw.cfg
    raw.eval()
    return raw, cont, pruned, zero_rows


@torch.no_grad()
def inspect_weight_diffs(rb_ckpt, rb_c5, cont):
    q_ckpt = {wname: (w, qmod) for wname, _, w, qmod in get_quantized_weight_modules(rb_ckpt)}
    q_c5 = {wname: (w, qmod) for wname, _, w, qmod in get_quantized_weight_modules(rb_c5)}
    max_w_diff = 0.0
    max_w_name = ""
    diff_tensors = []
    for wname, (wc, qmc) in q_ckpt.items():
        weff_ckpt = qmc(wc, initialize_scales_steps=None, return_ints=False).float()
        w5, qm5 = q_c5[wname]
        weff_c5 = qm5(w5, initialize_scales_steps=None, return_ints=False).float()
        d = float((weff_ckpt - weff_c5).abs().max().item())
        if d > max_w_diff:
            max_w_diff = d
            max_w_name = wname
        if d > 1e-4:
            q1 = qmc(wc, initialize_scales_steps=None, return_ints=True)
            q2 = qm5(w5, initialize_scales_steps=None, return_ints=True)
            neq = int((q1 != q2).sum().item())
            diff_tensors.append((wname, d, neq))
    print(f"[Parity weights] max_abs_diff={max_w_diff:.3e} ({max_w_name}), tensors>1e-4: {len(diff_tensors)}", flush=True)
    for rec in diff_tensors[:15]:
        print("   diff:", rec, flush=True)

    # Check non-quantized params (scales, unquantized bf16, q_*, logit_mixing_head)
    sd1 = rb_ckpt.state_dict()
    sd2 = rb_c5.state_dict()
    max_other_diff = 0.0
    max_other_name = ""
    for k in sd1:
        if k.endswith(".qrow") or k in q_ckpt:
            continue
        d = float((sd1[k].float() - sd2[k].float()).abs().max().item())
        if d > max_other_diff:
            max_other_diff = d
            max_other_name = k
        if d > 1e-3:
            print(f"   [Parity other diff] {k}: max={d:.3e}", flush=True)
    print(f"[Parity other] max_abs_diff={max_other_diff:.3e} ({max_other_name})", flush=True)


@torch.no_grad()
def capture_hidden_and_logits(model, batches, dev):
    h_sc_list = []
    def pre_hook(_mod, args):
        h_sc_list.append(args[0].detach().float().cpu())
    hk = model.blocks[-1].mlp.register_forward_pre_hook(pre_hook)
    xn_list, logits_list, y_list, m_list = [], [], [], []
    try:
        for xb, yb, mb, pb, cu in batches:
            xb, pb = xb.to(dev), pb.to(dev)
            cu = cu.to(dev) if cu is not None else None
            xn = model.compute_last_activation(input_tokens=xb, priors=pb, cumulative_sequence_lengths=cu, override_window_size=None)
            lg = model.last_activation_to_logits(xn, priors=pb)
            xn_list.append(xn.detach().float().cpu())
            logits_list.append(lg.detach().float().cpu())
            y_list.append(yb)
            m_list.append(mb)
    finally:
        hk.remove()
    return xn_list, h_sc_list, logits_list, y_list, m_list


def compare_vs_teacher(name, t_data, s_data):
    xn_t, hsc_t, lg_t, ys, ms = t_data
    xn_s, hsc_s, lg_s, _, _ = s_data
    cos_xn_sum, cos_hsc_sum, mse_xn_sum, mse_hsc_sum = 0.0, 0.0, 0.0, 0.0
    rel_xn_num, rel_xn_den, rel_hsc_num, rel_hsc_den = 0.0, 0.0, 0.0, 0.0
    kl_sum, nll_t_sum, nll_s_sum, tok_tot = 0.0, 0.0, 0.0, 0
    for xt, xs, ht, hs, lt, ls, y, m in zip(xn_t, xn_s, hsc_t, hsc_s, lg_t, lg_s, ys, ms):
        mf = m.bool()
        nt = int(mf.sum())
        tok_tot += nt
        xt_m, xs_m = xt[mf], xs[mf]
        ht_m, hs_m = ht[mf], hs[mf]
        cos_xn_sum += float(F.cosine_similarity(xs_m, xt_m, dim=-1).sum().item())
        cos_hsc_sum += float(F.cosine_similarity(hs_m, ht_m, dim=-1).sum().item())
        mse_xn_sum += float((xs_m - xt_m).pow(2).mean(dim=-1).sum().item())
        mse_hsc_sum += float((hs_m - ht_m).pow(2).mean(dim=-1).sum().item())
        rel_xn_num += float((xs_m - xt_m).pow(2).sum().item())
        rel_xn_den += float(xt_m.pow(2).sum().item())
        rel_hsc_num += float((hs_m - ht_m).pow(2).sum().item())
        rel_hsc_den += float(ht_m.pow(2).sum().item())

        lpt = F.log_softmax(lt[mf], dim=-1)
        lps = F.log_softmax(ls[mf], dim=-1)
        ym = y[mf].long()
        kl_sum += float((lpt.exp() * (lpt - lps)).sum().item())
        nll_t_sum += float(F.nll_loss(lpt, ym, reduction="sum").item())
        nll_s_sum += float(F.nll_loss(lps, ym, reduction="sum").item())

    ln2 = math.log(2.0)
    bpb_t = (nll_t_sum / tok_tot) / ln2
    bpb_s = (nll_s_sum / tok_tot) / ln2
    kl_bpb = (kl_sum / tok_tot) / ln2
    print(
        f"[{name:10s}] delta_bpb={bpb_s-bpb_t:+.5f} | KL={kl_bpb:.5f} bpb | "
        f"cos(xn)={cos_xn_sum/tok_tot:.5f} relL2(xn)={math.sqrt(rel_xn_num/rel_xn_den):.4f} mse(xn)={mse_xn_sum/tok_tot:.4f} | "
        f"cos(h_sc)={cos_hsc_sum/tok_tot:.5f} relL2(h_sc)={math.sqrt(rel_hsc_num/rel_hsc_den):.4f} mse(h_sc)={mse_hsc_sum/tok_tot:.4f}",
        flush=True,
    )


def main():
    dev = torch.device("cuda")
    cfgj = json.load(open(os.path.join(HERE, "cfg_rocm_qat.json")))
    ds = C40Dataset()
    eval_batches = ds.build_varlen_batches(list(range(5, 300)), max_tokens=4096, max_total_scored=131072)

    print("=== 1. Cause B: .c5 Export Parity Check on BF1_s160 ===", flush=True)
    bf1_dir = os.path.join(HERE, "runs", "bf1_active_c1_240", "step_160")
    rb_ckpt = load_model(cfgj, os.path.join(bf1_dir, "ckpt_strict.tch"), os.path.join(bf1_dir, "qrow.npz"), dev)
    rb_c5, cont, pruned, zero_rows = build_model_from_c5(cfgj, os.path.join(bf1_dir, "bf1_active_c1_240_s160.c5"), dev)
    print(f"c5 metadata: entries={len(cont)}, pruned_mlp={sum(pruned.values())} ({pruned}), zero_rows={zero_rows}", flush=True)
    inspect_weight_diffs(rb_ckpt, rb_c5, cont)
    _, b_ckpt, nt = evaluate_val(rb_ckpt, eval_batches, dev)
    _, b_c5, _ = evaluate_val(rb_c5, eval_batches, dev)
    print(f"[Parity eval docs_5_300 ({nt:,} tok)] rb_ckpt={b_ckpt:.5f} bpb vs rb_c5={b_c5:.5f} bpb (diff={b_c5-b_ckpt:+.5f})", flush=True)
    del rb_c5
    torch.cuda.empty_cache()

    print("\n=== 2. Cause A: Hidden-State Drift (xn for BITLSTM, h_sc for SEMCACHE) ===", flush=True)
    small_batches = eval_batches[:4]
    rt = load_model(cfgj, os.path.join(HERE, "roundtrip_out", "strict_fp32.tch"), os.path.join(HERE, "roundtrip_out", "qrow.npz"), dev)
    t_data = capture_hidden_and_logits(rt, small_batches, dev)
    del rt
    torch.cuda.empty_cache()

    # Check BF1_s160, Q3F1_s80, K1_s100
    b_data = capture_hidden_and_logits(rb_ckpt, small_batches, dev)
    compare_vs_teacher("BF1_s160", t_data, b_data)
    del rb_ckpt
    torch.cuda.empty_cache()

    q3_dir = os.path.join(HERE, "runs", "q3f1_q25_240", "step_80")
    rq = load_model(cfgj, os.path.join(q3_dir, "ckpt_strict.tch"), os.path.join(q3_dir, "qrow.npz"), dev)
    q_data = capture_hidden_and_logits(rq, small_batches, dev)
    compare_vs_teacher("Q3F1_s80", t_data, q_data)
    del rq
    torch.cuda.empty_cache()

    k1_dir = os.path.join(HERE, "runs", "fisher_kl_k1", "step_100")
    k1_qr = os.path.join(k1_dir, "qrow.npz") if os.path.exists(os.path.join(k1_dir, "qrow.npz")) else os.path.join(HERE, "roundtrip_out", "qrow.npz")
    rk = load_model(cfgj, os.path.join(k1_dir, "ckpt_strict.tch"), k1_qr, dev)
    k_data = capture_hidden_and_logits(rk, small_batches, dev)
    compare_vs_teacher("K1_s100", t_data, k_data)


if __name__ == "__main__":
    main()
