#!/usr/bin/env python3
"""Evaluate cmix-neif-brainfreeze 16L checkpoint (FX2_ACT_U8) and 100M Mega-Teacher on uncut panels."""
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
import types
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.dirname(HERE)
SRC_REPO = os.path.join(WORK, "cmix-neif-src")
TRAIN_TF = os.path.join(SRC_REPO, "training", "tf")
BF_TRAIN = r"\\wsl.localhost\Ubuntu\home\william_choi-kim\hutter_work\brainfreeze_src\train"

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
    BF_TRAIN,
):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ["TFT_TREE"] = os.path.join(TRAIN_TF, "tree_overlay")

# Register pure-PyTorch fla.ops.attnres shim before importing teacher_model
_attnres_mod = types.ModuleType("fla.ops.attnres")
def _fused_attnres_shim(w, sources, ones, rms_eps=1e-6):
    v0 = sources[0]
    logits = []
    w_cast = w.to(v0.dtype)
    for v in sources:
        inv_rms = torch.rsqrt(v.float().square().mean(dim=-1) + rms_eps)
        logits.append((v @ w_cast).float() * inv_rms)
    probs = torch.stack(logits, dim=0).softmax(dim=0).to(v0.dtype)
    out = probs[0].unsqueeze(-1) * sources[0]
    for i in range(1, len(sources)):
        out = out + probs[i].unsqueeze(-1) * sources[i]
    return out
_attnres_mod.fused_attnres = _fused_attnres_shim
import fla.ops as _fla_ops
_fla_ops.attnres = _attnres_mod
sys.modules["fla.ops.attnres"] = _attnres_mod

import rx3a  # noqa: E402
import stateful_tf1 as stf  # noqa: E402
from pysrc.quantization import Quantize  # noqa: E402
from fisher_stepdown_qat import get_quantized_weight_modules  # noqa: E402
from active_center_qat import print_weight_hist  # noqa: E402
from full_enwik9_qat_v2 import BED_FULL_WSL, BedFullDataset  # noqa: E402
from full_enwik9_qat_v4 import find_front_docs  # noqa: E402
import teacher_model as tm  # noqa: E402


def install_fx2_act_u8_(raw, halve_init_scale: bool = False):
    n = 0
    for name, mod in raw.named_modules():
        if not name.endswith(".mlp.down.quantize_activation"):
            continue
        mod.quant = dataclasses.replace(mod.quant, buckets=509)
        mod.forward = types.MethodType(Quantize.forward, mod)
        if halve_init_scale:
            with torch.no_grad():
                mod.scale.data.mul_(0.5)
        n += 1
        assert mod.quant.qmax == 254 and mod.quant.qmin == -254, (mod.quant.qmin, mod.quant.qmax)
    print(f"[FX2_ACT_U8] Enabled buckets=509 (qmax=254) on {n} mlp.down layers", flush=True)
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-student", action="store_true")
    args = ap.parse_args()

    # Fast maskless SDPA when cu_1d is None and seq_len <= window_size
    _orig_sdpa_varlen = tm._sdpa_varlen
    def _fast_sdpa_varlen(q, k, v, cu_1d, window_size):
        _, seq_len, _, _ = q.shape
        if cu_1d is None and (window_size is None or seq_len <= int(window_size)):
            return F.scaled_dot_product_attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                attn_mask=None,
                is_causal=True,
                enable_gqa=(q.size(2) != k.size(2)),
            ).transpose(1, 2)
        return _orig_sdpa_varlen(q, k, v, cu_1d, window_size)
    tm._sdpa_varlen = _fast_sdpa_varlen

    dev = torch.device("cuda")
    cfgj = json.load(open(os.path.join(HERE, "cfg_rocm_qat.json")))
    ds = BedFullDataset(bed_dir=BED_FULL_WSL)
    val_docs_strat = list(dict.fromkeys(np.linspace(5, ds.n_docs - 1, 64, dtype=int).tolist()))
    val_docs_front = find_front_docs(ds, lo=18932807, hi=35000000, max_docs=32)
    val_cache = stf.build_doc_cache(ds, val_docs_strat + val_docs_front)

    if args.skip_student:
        bpb_s, tok_s = 1.457054, 197369
        bpb_f, tok_f = 1.366824, 115686
        hist = {"z_pct": 26.13, "tot": 9241392}
        qrow_counts = {1: 101, 7: 39250, 3: 4}
    else:
        # 1. Evaluate brainfreeze_final_u8_ep4.tch + qat_lam58_e20_qrow.npz with FX2_ACT_U8
        bf_ckpt = os.path.join(HERE, "bf_ckpt", "brainfreeze_final_u8_ep4.tch")
        bf_qrow = os.path.join(HERE, "bf_ckpt", "qat_lam58_e20_qrow.npz")
        raw, _ = rx3a.build_model(cfgj, "qat", dev, main=False)
        rx3a.load_init(raw, bf_ckpt, strict=False, device=dev, main=False)
        rx3a.install_mixed(raw, bf_qrow, main=False)
        install_fx2_act_u8_(raw, halve_init_scale=False)
        raw.cfg = dataclasses.replace(raw.cfg, gradient_checkpointing=False)
        for b in raw.blocks:
            b.cfg = raw.cfg
        stf.install_stateful_hooks(raw)
        raw.eval()

        qmods = get_quantized_weight_modules(raw)
        hist = print_weight_hist(qmods, "brainfreeze_u8_ep4")
        qrow_counts = {}
        for _, _, _, qm in qmods:
            vals, cnts = torch.unique(qm.qrow.detach().cpu(), return_counts=True)
            for v, c in zip(vals.tolist(), cnts.tolist()):
                qrow_counts[int(v)] = qrow_counts.get(int(v), 0) + int(c)
        print(f"[brainfreeze_u8_ep4] qrow_counts={qrow_counts}", flush=True)

        _, bpb_s, tok_s = stf.evaluate_uncut_stateful(raw, ds, val_docs_strat, dev, chunk_len=2048, batch_size=8, doc_cache=val_cache)
        _, bpb_f, tok_f = stf.evaluate_uncut_stateful(raw, ds, val_docs_front, dev, chunk_len=2048, batch_size=8, doc_cache=val_cache)
        print(
            f"[brainfreeze_u8_ep4] strat={bpb_s:.5f} ({tok_s:,} tok) | front={bpb_f:.5f} ({tok_f:,} tok) "
            f"[vs 2.0 teacher 1.45530/1.36466: {bpb_s-1.45530:+.5f}/{bpb_f-1.36466:+.5f}]",
            flush=True,
        )

        del raw
        torch.cuda.empty_cache()

    # 2. Load Mega-Teacher 100M BF16 + eval 8 strat docs (chunked at T=2048) + throughput/VRAM benchmark
    t_ckpt = os.path.join(HERE, "bf_ckpt", "mega_teacher_100m_e24.pt")
    tcfg = tm.make_config(
        "100m",
        activation_dtype="bfloat16",
        attention_impl="sdpa",
        grad_ckpt="none",
        compile_submodules=False,
    )
    teacher = tm.MegaTeacher(tcfg).to(dev).eval()
    tsd = torch.load(t_ckpt, map_location=dev, weights_only=True)
    teacher.load_state_dict(tsd, strict=True)
    print(f"[mega_teacher_100m] Loaded {sum(p.numel() for p in teacher.parameters()):,} params in bf16 (sdpa + fla_shim)", flush=True)

    tot_nats = 0.0
    tot_toks = 0
    ln2 = math.log(2.0)
    with torch.inference_mode():
        for did in val_docs_strat[:8]:
            x_np, y_np, m_np, p_np = val_cache[did]
            L = len(x_np)
            doc_nats = 0.0
            doc_nt = 0
            for s in range(0, L, 2048):
                e = min(s + 2048, L)
                xb = torch.from_numpy(x_np[s:e]).unsqueeze(0).to(dev, dtype=torch.int64)
                yb = torch.from_numpy(y_np[s:e]).unsqueeze(0).to(dev, dtype=torch.int64)
                mb = torch.from_numpy(m_np[s:e]).unsqueeze(0).to(dev, dtype=torch.bool)
                pb = torch.from_numpy(p_np[s:e]).unsqueeze(0).to(dev)
                logits = teacher.compute_logits(input_tokens=xb, priors=pb, cumulative_sequence_lengths=None)
                lp = F.log_softmax(logits.float(), dim=-1)
                nll = F.nll_loss(lp.view(-1, lp.size(-1)), yb.view(-1), reduction="none").view_as(mb)
                doc_nats += float((nll * mb.float()).sum().item())
                doc_nt += int(mb.sum().item())
            tot_nats += doc_nats
            tot_toks += doc_nt
            print(f"  doc {did:6d} len={L:5d} scored={doc_nt:5d} bpt={(doc_nats/max(doc_nt,1))/ln2:.5f}", flush=True)
    t_bpt8 = (tot_nats / max(tot_toks, 1)) / ln2
    print(f"[mega_teacher_100m] 8-doc chunk2048 strat bpt={t_bpt8:.5f} ({tot_toks:,} tok)", flush=True)

    # Throughput / VRAM benchmark at batch_size=4, seq_len=2048
    torch.cuda.reset_peak_memory_stats(dev)
    bx = torch.randint(0, 208, (4, 2048), dtype=torch.int64, device=dev)
    bp = torch.full((4, 2048, 208), 1.0 / 208.0, dtype=torch.float16, device=dev)
    with torch.inference_mode():
        _ = teacher.compute_logits(input_tokens=bx, priors=bp, cumulative_sequence_lengths=None)
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        iters = 4
        for _ in range(iters):
            _ = teacher.compute_logits(input_tokens=bx, priors=bp, cumulative_sequence_lengths=None)
        torch.cuda.synchronize(dev)
        dt = time.perf_counter() - t0
    tps = (iters * 4 * 2048) / max(dt, 1e-6)
    vram_gb = torch.cuda.max_memory_reserved(dev) / (1024 ** 3)
    print(f"[mega_teacher_100m] B=4,T=2048 bench: {tps:,.0f} tok/s | peak_vram={vram_gb:.2f} GB", flush=True)

    out = {
        "brainfreeze_u8_ep4": {
            "bpb_strat_uncut": bpb_s,
            "tok_strat": tok_s,
            "bpb_front_uncut": bpb_f,
            "tok_front": tok_f,
            "hist": hist,
            "qrow_counts": qrow_counts,
        },
        "mega_teacher_100m_e24": {
            "bpt_8doc_strat": t_bpt8,
            "tok_8doc": tot_toks,
            "b4_t2048_tok_per_s": tps,
            "peak_vram_gb": vram_gb,
        },
    }
    out_p = os.path.join(HERE, "bf_baseline_v4.json")
    json.dump(out, open(out_p, "w"), indent=1)
    print(f"Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
