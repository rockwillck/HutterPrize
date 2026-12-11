#!/usr/bin/env python3
"""Stateful uncut-document QAT on cmix-neif-brainfreeze with FX2_ACT_U8, step_rate=1 d(rate)/ds,
live 100M Mega-Teacher causal-gated KD, and bit-exact BFSGA002 export.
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
import shutil
import sys
import time
import types
import numpy as np
import torch
import torch.nn as nn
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

# Register pure-PyTorch fla.ops.attnres shim BEFORE importing teacher_model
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
import bfsga_codec  # noqa: E402
import stateful_tf1 as stf  # noqa: E402
import teacher_model as tm  # noqa: E402
from pysrc.quantization import Quantize  # noqa: E402
from active_center_qat import print_weight_hist  # noqa: E402
from fisher_stepdown_qat import get_quantized_weight_modules  # noqa: E402
from full_enwik9_qat_v2 import BED_FULL_WSL, BedFullDataset  # noqa: E402
from full_enwik9_qat_v3 import install_fast_quantize_, save_ckpt  # noqa: E402
from full_enwik9_qat_v4 import CMIX_BYTES_PER_BPB, StatefulDocStreamSampler, find_front_docs  # noqa: E402

install_fast_quantize_()

BF_REF_BYTES = 3223848
BF_REF_STRAT = 1.457054
BF_REF_FRONT = 1.366824
UNIFORM_W4_CENTERS = tuple(range(-7, 8))
SCALE_FLOOR = 1e-5


def install_fx2_act_u8_(raw: nn.Module, halve_init_scale: bool = False) -> int:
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
        assert mod.quant.qmax == 254 and mod.quant.qmin == -254
    print(f"[FX2_ACT_U8] Enabled buckets=509 (qmax=254) on {n} mlp.down layers (halve={int(halve_init_scale)})", flush=True)
    return n


def install_frozen_q_bf16_scales_(raw: nn.Module):
    """Freeze all weight int codes q and attach signed BF16-STE scale-only forward."""
    frozen_info = []
    n_q = 0
    for mname, mod in raw.named_modules():
        if not isinstance(mod, Quantize) or getattr(mod, "batched", False) or not hasattr(mod, "qrow"):
            continue
        if len(mod.size) != 2:
            continue
        parent_name = mname.rsplit(".", 1)[0]
        parent = raw.get_submodule(parent_name)
        with torch.no_grad():
            q_fixed = mod(parent.weight, None, True).to(torch.float32)
            s0 = mod.scale.detach().float().bfloat16().float()
            s0 = torch.where(s0 >= 0, s0.abs().clamp_min(SCALE_FLOOR), -s0.abs().clamp_min(SCALE_FLOOR))
            mod.scale.data.copy_(s0)
        parent.weight.requires_grad_(False)
        mod.register_buffer("q_fixed_buf", q_fixed, persistent=False)
        n_q += q_fixed.numel()

        def _frozen_q_fwd(self, input, initialize_scales_steps=None, return_ints=False):
            if return_ints:
                return self.q_fixed_buf.to(torch.int64)
            s_raw = self.scale.float()
            s_bf16 = s_raw.bfloat16().float()
            s_bf16 = torch.where(s_bf16 >= 0, s_bf16.abs().clamp_min(SCALE_FLOOR), -s_bf16.abs().clamp_min(SCALE_FLOOR))
            s_ste = s_raw + (s_bf16 - s_raw).detach()
            return (self.q_fixed_buf * s_ste.view(-1, 1)).to(input.dtype)

        mod.forward = types.MethodType(_frozen_q_fwd, mod)
        frozen_info.append((parent, mod))
    print(f"[FROZEN-Q] Froze {len(frozen_info)} matrices ({n_q:,} ints) with BF16-STE scales", flush=True)
    return frozen_info


@torch.no_grad()
def commit_frozen_q_weights_(frozen_info) -> None:
    for parent, mod in frozen_info:
        s_bf16 = mod.scale.data.float().bfloat16().float()
        s_bf16 = torch.where(s_bf16 >= 0, s_bf16.abs().clamp_min(SCALE_FLOOR), -s_bf16.abs().clamp_min(SCALE_FLOOR))
        mod.scale.data.copy_(s_bf16)
        parent.weight.data.copy_((mod.q_fixed_buf * s_bf16.view(-1, 1)).to(parent.weight.dtype))


@torch.no_grad()
def guard_scales_signed_(raw: nn.Module, floor: float = SCALE_FLOOR) -> int:
    hits = 0
    for mod in raw.modules():
        if isinstance(mod, Quantize) and hasattr(mod, "scale") and isinstance(mod.scale, nn.Parameter):
            s = mod.scale.data
            low = s.abs() < floor
            if bool(low.any()):
                hits += int(low.sum().item())
                mod.scale.data.copy_(torch.where(s >= 0, s.abs().clamp_min(floor), -s.abs().clamp_min(floor)))
    return hits


class UniformRateController:
    """Exact pooled soft-histogram C1 rate-distortion penalty with step-rate scale gradient."""

    def __init__(self, raw: nn.Module, *, tau: float = 0.25, step_rate: bool = True, zero_rows_log2: float = -20.0, chunk_elements: int = 65536):
        self.tau = float(tau)
        self.step_rate = bool(step_rate)
        self.zero_rows_log2 = float(zero_rows_log2)
        self.chunk_elements = int(chunk_elements)
        mods = dict(raw.named_modules())
        self.records = []
        for name, mod in mods.items():
            if not name.endswith(".quantize_weight") or getattr(mod, "batched", False):
                continue
            owner_name = name[: -len(".quantize_weight")]
            w = mods[owner_name].weight
            assert w.ndim == 2, (owner_name, w.shape)
            s_bf16 = mod.scale.detach().bfloat16().float().reshape(-1)
            active_rows = torch.ones_like(s_bf16, dtype=torch.bool) if ".mlp." in name else (s_bf16.abs() >= (2.0 ** self.zero_rows_log2))
            self.records.append(dict(
                name=owner_name + ".weight",
                weight=w,
                scale=mod.scale,
                qrow=mod.qrow,
                active_rows=active_rows.to(w.device),
            ))
        self.device = self.records[0]["weight"].device
        self.centers = torch.tensor(UNIFORM_W4_CENTERS, device=self.device, dtype=torch.float32)

    @torch.no_grad()
    def _eval_pool(self, w_eff: torch.Tensor, s_abs: torch.Tensor):
        n = w_eff.numel()
        centers = self.centers
        L = centers.numel()
        lim = float(centers[-1].item()) + 12.0
        counts = torch.zeros((L,), dtype=torch.float64, device=self.device)
        for b in range(0, n, self.chunk_elements):
            e = min(b + self.chunk_elements, n)
            x = (w_eff[b:e] / s_abs[b:e]).clamp(-lim, lim)
            d = x[:, None] - centers[None, :]
            a = ((-d * d) / self.tau).softmax(dim=-1)
            counts.add_(a.sum(dim=0, dtype=torch.float64))
        probs = (counts / max(n, 1)).to(torch.float32)
        logp = torch.where(probs > 0, probs.log2(), torch.zeros_like(probs))
        rate = -(counts * logp.double()).sum().to(torch.float32)

        g_weff = torch.empty_like(w_eff)
        for b in range(0, n, self.chunk_elements):
            e = min(b + self.chunk_elements, n)
            x_raw = w_eff[b:e] / s_abs[b:e]
            in_clamp = (x_raw >= -lim) & (x_raw <= lim)
            x = x_raw.clamp(-lim, lim)
            d = x[:, None] - centers[None, :]
            a = ((-d * d) / self.tau).softmax(dim=-1)
            ed = (a * d).sum(dim=-1, keepdim=True)
            g = (-2.0 / self.tau) * (a * (ed - d) * logp[None, :]).sum(dim=-1) / s_abs[b:e]
            g_weff[b:e] = torch.where(in_clamp, g, torch.zeros_like(g))
        return rate, g_weff

    @torch.no_grad()
    def add_grad(self, coeff: float) -> dict:
        coeff = float(coeff)
        if coeff <= 0.0:
            return dict(applied=0, rate_bits=0.0, proxy_B=0.0)
        lim = float(self.centers[-1].item()) + 12.0
        w_parts, s_parts, slice_info = [], [], []
        off = 0
        for ri, rec in enumerate(self.records):
            w = rec["weight"].detach().float()
            s_bf16 = rec["scale"].detach().reshape(-1).bfloat16().float()
            active_r = rec["active_rows"] & (s_bf16.abs() >= SCALE_FLOOR)
            if not bool(active_r.any()):
                continue
            sgn = torch.where(s_bf16 >= 0, torch.ones_like(s_bf16), -torch.ones_like(s_bf16))
            s_abs = s_bf16.abs().clamp_min(1e-30)
            w_act = w[active_r] * sgn[active_r, None]
            s_act = s_abs[active_r, None].expand_as(w_act)
            n_el = w_act.numel()
            w_parts.append(w_act.reshape(-1))
            s_parts.append(s_act.reshape(-1))
            slice_info.append((ri, off, n_el, active_r, sgn, s_bf16))
            off += n_el
        if not w_parts:
            return dict(applied=0, rate_bits=0.0, proxy_B=0.0)
        w_cat = torch.cat(w_parts).contiguous()
        s_cat = torch.cat(s_parts).contiguous()
        rate_p, g_weff_cat = self._eval_pool(w_cat, s_cat)
        total_rate = float(rate_p.item())
        for ri, off_i, n_el, active_r, sgn, s_bf16 in slice_info:
            rec = self.records[ri]
            w_param = rec["weight"]
            s_param = rec["scale"]
            cols = w_param.shape[1]
            g_weff_act = g_weff_cat[off_i : off_i + n_el].view(-1, cols)
            g_w_act = g_weff_act * sgn[active_r, None]
            if w_param.requires_grad:
                g_w_full = torch.zeros_like(w_param, dtype=torch.float32)
                g_w_full[active_r] = g_w_act
                if w_param.grad is None:
                    w_param.grad = g_w_full.to(w_param.dtype).mul(coeff)
                else:
                    w_param.grad.add_(g_w_full.to(w_param.dtype), alpha=coeff)
            if self.step_rate and s_param.requires_grad:
                w_act_orig = w_param.detach().float()[active_r]
                x_act = (w_act_orig / s_bf16[active_r, None]).clamp(-lim, lim)
                gs_act = -(x_act * g_w_act).sum(dim=1)
                q_act = rec["qrow"].detach().float()[active_r].clamp_min(1.0)
                gs_act = gs_act / torch.sqrt(w_param.numel() * q_act)
                gs_full = torch.zeros(w_param.shape[0], device=self.device, dtype=torch.float32)
                gs_full[active_r] = gs_act
                gs_full = gs_full.reshape_as(s_param).to(s_param.dtype)
                if s_param.grad is None:
                    s_param.grad = gs_full.mul(coeff)
                else:
                    s_param.grad.add_(gs_full, alpha=coeff)
        return dict(applied=1, rate_bits=total_rate, proxy_B=total_rate / 8.0)


def causal_kd_alpha(priors: torch.Tensor, base_alpha: float) -> torch.Tensor:
    with torch.no_grad():
        p_max = priors.float().amax(dim=-1)
        gate = torch.where(
            p_max >= 0.99,
            torch.full_like(p_max, 0.20),
            torch.where(p_max >= 0.90, torch.full_like(p_max, 0.60), torch.ones_like(p_max)),
        )
    return float(base_alpha) * gate


def save_qrow_npz(raw: nn.Module, out_path: str) -> None:
    qrows = {}
    for name, mod in raw.named_modules():
        if name.endswith(".quantize_weight") and hasattr(mod, "qrow"):
            qrows[name] = mod.qrow.detach().cpu().numpy().astype(np.float32)
    np.savez(out_path, **qrows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--init-ckpt", required=True)
    ap.add_argument("--qrow-npz", required=True)
    ap.add_argument("--teacher-ckpt", default="")
    ap.add_argument("--bed-dir", default=BED_FULL_WSL)
    ap.add_argument("--u8-mlp-down", action="store_true")
    ap.add_argument("--u8-halve-init-scale", action="store_true")
    ap.add_argument("--freeze-q-ints", action="store_true")
    ap.add_argument("--include-all-docs", action="store_true")
    ap.add_argument("--opt-steps", type=int, default=400)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--eval-docs", type=int, default=64)
    ap.add_argument("--no-eval-init", action="store_true")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--scale-lr", type=float, default=1.5e-4)
    ap.add_argument("--warmup", type=int, default=16)
    ap.add_argument("--eta-min", type=float, default=0.02)
    ap.add_argument("--lam", type=float, default=2.0e-8)
    ap.add_argument("--tau", type=float, default=0.25)
    ap.add_argument("--step-rate", action="store_true")
    ap.add_argument("--lam-anneal-start", type=int, default=280)
    ap.add_argument("--lam-anneal-end", type=int, default=360)
    ap.add_argument("--kd-alpha", type=float, default=0.30)
    ap.add_argument("--kd-zero-step", type=int, default=280)
    ap.add_argument("--causal-kd-gate", action="store_true")
    ap.add_argument("--seed", type=int, default=4001)
    args = ap.parse_args()

    # Fast maskless SDPA for teacher at T <= window_size
    _orig_sdpa_varlen = tm._sdpa_varlen
    def _fast_sdpa_varlen(q, k, v, cu_1d, window_size):
        _, seq_len, _, _ = q.shape
        if cu_1d is None and (window_size is None or seq_len <= int(window_size)):
            return F.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                attn_mask=None, is_causal=True, enable_gqa=(q.size(2) != k.size(2)),
            ).transpose(1, 2)
        return _orig_sdpa_varlen(q, k, v, cu_1d, window_size)
    tm._sdpa_varlen = _fast_sdpa_varlen

    t0 = time.perf_counter()
    torch.manual_seed(args.seed)
    dev = torch.device("cuda")
    cfgj = json.load(open(os.path.join(HERE, "cfg_rocm_qat.json")))

    ds = BedFullDataset(bed_dir=args.bed_dir)
    val_docs_strat = list(dict.fromkeys(np.linspace(5, ds.n_docs - 1, min(args.eval_docs, max(ds.n_docs - 5, 1)), dtype=int).tolist()))
    val_docs_front = find_front_docs(ds, lo=18932807, hi=35000000, max_docs=32)
    val_set = set(val_docs_strat) | set(val_docs_front)
    train_docs = [a for a in range(0, ds.n_docs) if args.include_all_docs or a not in val_set]
    val_cache = stf.build_doc_cache(ds, val_docs_strat + val_docs_front)
    sampler = StatefulDocStreamSampler(ds, train_docs, batch_size=args.batch_size, seq_len=args.seq_len, seed=args.seed)

    raw, _ = rx3a.build_model(cfgj, "qat", dev, main=False)
    rx3a.load_init(raw, args.init_ckpt, strict=False, device=dev, main=False)
    rx3a.install_mixed(raw, args.qrow_npz, main=False)
    if args.u8_mlp_down:
        install_fx2_act_u8_(raw, halve_init_scale=args.u8_halve_init_scale)

    raw.cfg = dataclasses.replace(raw.cfg, gradient_checkpointing=False)
    for b in raw.blocks:
        b.cfg = raw.cfg

    frozen_info = install_frozen_q_bf16_scales_(raw) if args.freeze_q_ints else None
    stf.install_stateful_hooks(raw)

    qmods = get_quantized_weight_modules(raw)
    teacher = None
    if args.teacher_ckpt and args.kd_alpha > 0.0:
        tcfg = tm.make_config("100m", activation_dtype="bfloat16", attention_impl="sdpa", grad_ckpt="none", compile_submodules=False)
        teacher = tm.MegaTeacher(tcfg).to(dev).eval()
        teacher.load_state_dict(torch.load(args.teacher_ckpt, map_location=dev, weights_only=True), strict=True)
        for p in teacher.parameters():
            p.requires_grad_(False)
        print(f"[{args.name}] Loaded 100M MegaTeacher from {args.teacher_ckpt}", flush=True)

    # Parameter groups for AdamW (wd=0.0 across all params including scales, matching brainfreeze)
    scale_params = []
    other_params = []
    for pname, p in raw.named_parameters():
        if not p.requires_grad:
            continue
        if pname.endswith(".quantize_weight.scale") or pname.endswith(".quantize_activation.scale") or pname.endswith(".scale"):
            scale_params.append(p)
        else:
            other_params.append(p)

    opt_groups = []
    if other_params:
        opt_groups.append({"params": other_params, "lr": args.lr, "base_lr": args.lr, "weight_decay": 0.0})
    if scale_params:
        opt_groups.append({"params": scale_params, "lr": args.scale_lr, "base_lr": args.scale_lr, "weight_decay": 0.0})
    opt = torch.optim.AdamW(opt_groups, betas=(0.95, 0.99), eps=1e-8, weight_decay=0.0)
    all_train_params = [p for g in opt_groups for p in g["params"]]

    rate_ctrl = UniformRateController(raw, tau=args.tau, step_rate=args.step_rate) if args.lam > 0.0 and not args.freeze_q_ints else None

    run_root = os.path.join(HERE, "runs", args.name)
    os.makedirs(run_root, exist_ok=True)
    best_ckpt = os.path.join(run_root, "best.tch")
    best_qrow = os.path.join(run_root, "best_qrow.npz")
    best_c5 = os.path.join(run_root, "best.c5")
    summary_p = os.path.join(run_root, "summary.json")

    rec_results = []
    best_s_vs_bf = 1e18

    def run_eval_and_export(step_idx: int, tps: float = 0.0):
        nonlocal best_s_vs_bf
        raw.eval()
        if frozen_info is not None:
            commit_frozen_q_weights_(frozen_info)
        _, bpb_s, _ = stf.evaluate_uncut_stateful(raw, ds, val_docs_strat, dev, chunk_len=2048, batch_size=8, doc_cache=val_cache)
        _, bpb_f, _ = stf.evaluate_uncut_stateful(raw, ds, val_docs_front, dev, chunk_len=2048, batch_size=8, doc_cache=val_cache)
        raw.train()
        hist = print_weight_hist(qmods, f"opt_step {step_idx}")
        sdir = os.path.join(run_root, f"step_{step_idx}")
        oc5 = os.path.join(sdir, f"{args.name}_s{step_idx}.c5")
        einfo = bfsga_codec.export_bfsga002_from_raw(raw, sdir, oc5)
        dc5 = einfo["bfsga_bytes"] - BF_REF_BYTES
        stream_delta = (bpb_s - BF_REF_STRAT) * CMIX_BYTES_PER_BPB
        s_vs_bf = 2.0 * dc5 + stream_delta
        is_best = s_vs_bf < best_s_vs_bf
        if is_best:
            best_s_vs_bf = s_vs_bf
            save_ckpt(raw, best_ckpt)
            save_qrow_npz(raw, best_qrow)
            shutil.copyfile(oc5, best_c5)
        vram_gb = torch.cuda.max_memory_reserved(dev) / (1024 ** 3)
        rec = {
            "opt_step": step_idx,
            "bpb_strat_uncut": bpb_s,
            "delta_bpb_vs_bf": bpb_s - BF_REF_STRAT,
            "bpb_front_uncut": bpb_f,
            "delta_front_vs_bf": bpb_f - BF_REF_FRONT,
            "stream_vs_bf": stream_delta,
            "delta_c5_vs_bf": dc5,
            "EST_S_VS_BF": s_vs_bf,
            "is_best": is_best,
            "tok_per_s": tps,
            "vram_gb": vram_gb,
            "hist": hist,
            **einfo,
        }
        rec_results.append(rec)
        print(
            f"[{args.name} @ step {step_idx}] strat={bpb_s:.5f} ({bpb_s-BF_REF_STRAT:+.5f}, stream={stream_delta:+,.0f} B) | "
            f"front={bpb_f:.5f} ({bpb_f-BF_REF_FRONT:+.5f}) | "
            f"BFSGA002={einfo['bfsga_bytes']:,} B ({dc5:+,} B, 2x={2*dc5:+,} B) | "
            f"EST_S_VS_BF = {s_vs_bf:+,.0f} B | best={'YES' if is_best else 'no'} | vram={vram_gb:.2f}GB",
            flush=True,
        )
        json.dump({"args": vars(args), "records": rec_results}, open(summary_p, "w"), indent=1)
        return rec

    print(
        f"[{args.name}] Loaded in {time.perf_counter()-t0:.1f}s | train_docs={len(train_docs):,} | "
        f"opt_steps={args.opt_steps} x grad_accum={args.grad_accum} (B={args.batch_size}, T={args.seq_len}) | "
        f"lam={args.lam}, step_rate={args.step_rate}, kd_alpha={args.kd_alpha}->0@{args.kd_zero_step}",
        flush=True,
    )

    if not args.no_eval_init:
        run_eval_and_export(0, tps=0.0)

    carry_s = stf.StatefulCarry(raw, args.batch_size, dev)
    raw.train()
    torch.cuda.reset_peak_memory_stats(dev)
    tok_acc = 0
    t_tr = time.perf_counter()
    consec_nan = 0

    try:
        for opt_step in range(1, args.opt_steps + 1):
            # Cosine LR with linear warmup
            if opt_step <= args.warmup and args.warmup > 0:
                lr_mult = float(opt_step) / float(args.warmup)
            else:
                prog = float(opt_step - args.warmup) / float(max(args.opt_steps - args.warmup, 1))
                lr_mult = args.eta_min + (1.0 - args.eta_min) * 0.5 * (1.0 + math.cos(math.pi * min(max(prog, 0.0), 1.0)))
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * lr_mult

            # Lam & KD schedules
            if opt_step <= args.lam_anneal_start:
                lam_eff = args.lam
            elif opt_step < args.lam_anneal_end:
                lam_eff = args.lam * float(args.lam_anneal_end - opt_step) / float(max(args.lam_anneal_end - args.lam_anneal_start, 1))
            else:
                lam_eff = 0.0

            base_alpha = (
                args.kd_alpha * max(0.0, 1.0 - float(opt_step - 1) / float(max(args.kd_zero_step, 1)))
                if (teacher is not None and opt_step <= args.kd_zero_step and args.kd_alpha > 0.0)
                else 0.0
            )
            if teacher is not None and opt_step > args.kd_zero_step:
                del teacher
                teacher = None
                torch.cuda.empty_cache()
                print(f"[{args.name}] Freed 100M teacher after kd_zero_step={args.kd_zero_step}", flush=True)

            opt.zero_grad(set_to_none=True)
            step_ce = step_kl = 0.0
            step_tok = 0
            nan_hit = False

            for mb_idx in range(args.grad_accum):
                xb, yb, mb, pb, reset_mask = sampler.next_batch()
                xb = xb.to(dev, non_blocking=True)
                yb = yb.to(dev, non_blocking=True)
                mb = mb.to(dev, non_blocking=True)
                pb = pb.to(dev, non_blocking=True)
                reset_mask = reset_mask.to(dev, non_blocking=True)
                nt = int(mb.sum().item())
                carry_s.reset_slots(reset_mask)

                if base_alpha > 0.0 and teacher is not None:
                    with torch.no_grad():
                        logits_t = teacher.compute_logits(input_tokens=xb, priors=pb, cumulative_sequence_lengths=None)
                        log_pt = F.log_softmax(logits_t.float(), dim=-1)
                        del logits_t
                    with stf.stateful_context(raw, carry_s):
                        logits_s = raw.compute_logits(input_tokens=xb, priors=pb, cumulative_sequence_lengths=None, override_window_size=None)
                    log_ps = F.log_softmax(logits_s.float(), dim=-1)
                    mf = mb.float()
                    denom = max(nt, 1)
                    ce_tok = F.nll_loss(log_ps.view(-1, log_ps.size(-1)), yb.view(-1).long(), reduction="none").view_as(mf)
                    kl_tok = (log_pt.exp() * (log_pt - log_ps)).sum(dim=-1)
                    a_tok = causal_kd_alpha(pb, base_alpha) if args.causal_kd_gate else torch.full_like(ce_tok, base_alpha)
                    loss = (((1.0 - a_tok) * ce_tok + a_tok * kl_tok) * mf).sum() / denom
                    step_ce += float((ce_tok * mf).sum().item())
                    step_kl += float((kl_tok * mf).sum().item())
                    del log_pt, logits_s, log_ps
                else:
                    with stf.stateful_context(raw, carry_s):
                        loss_sum = raw(input_tokens=xb, priors=pb, loss_mask=mb, output_tokens=yb, cumulative_sequence_lengths=None, override_window_size=None)
                    loss = loss_sum / max(nt, 1)
                    step_ce += float(loss_sum.item())

                if not torch.isfinite(loss):
                    nan_hit = True
                    break
                (loss / float(args.grad_accum)).backward()
                step_tok += nt
                tok_acc += nt

            if nan_hit:
                consec_nan += 1
                print(f"  [warn] non-finite loss at opt_step {opt_step} (consec={consec_nan})", flush=True)
                carry_s.reset_slots(torch.ones(args.batch_size, dtype=torch.bool, device=dev))
                opt.zero_grad(set_to_none=True)
                assert consec_nan < 5, f"Too many NaNs at step {opt_step}"
                continue
            consec_nan = 0

            rate_info = rate_ctrl.add_grad(lam_eff) if rate_ctrl is not None else {"rate_bits": 0.0, "proxy_B": 0.0}
            torch.nn.utils.clip_grad_norm_(all_train_params, 1.0)
            opt.step()
            guard_scales_signed_(raw)

            if opt_step == 1 or opt_step % 5 == 0 or opt_step == args.opt_steps:
                dt = time.perf_counter() - t_tr
                ce_bpt = (step_ce / max(step_tok, 1)) / math.log(2.0)
                kl_bpt = (step_kl / max(step_tok, 1)) / math.log(2.0)
                vram_gb = torch.cuda.max_memory_reserved(dev) / (1024 ** 3)
                print(
                    f"  opt_step {opt_step:3d}/{args.opt_steps} | ce={ce_bpt:.5f} kl={kl_bpt:.4f} a={base_alpha:.3f} | "
                    f"lam={lam_eff:.2e} H0~{rate_info['proxy_B']:,.0f} B | ep={sampler.epoch} | tok/s={tok_acc/max(dt,1e-6):,.0f} | vram={vram_gb:.1f}GB",
                    flush=True,
                )

            if opt_step % args.eval_every == 0 or opt_step == args.opt_steps:
                tps = tok_acc / max(time.perf_counter() - t_tr, 1e-6)
                run_eval_and_export(opt_step, tps=tps)
                torch.save({"opt": opt.state_dict(), "opt_step": opt_step}, os.path.join(run_root, "opt_last.pt"))
    finally:
        sampler.close()


if __name__ == "__main__":
    main()
