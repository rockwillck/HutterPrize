#!/usr/bin/env python3
"""Sequential Layerwise MLP QAT + C1 Rate-Distortion Pruning & 3-Bit Compression on pkg_c40."""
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
    os.path.join(TRAIN_TF, "3_train"),
    os.path.join(TRAIN_TF, "3_train", "tree"),
):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ["TFT_TREE"] = os.path.join(TRAIN_TF, "tree_overlay")

import rx3a
import arch
import c1_rate_v2
from c40_data import C40Dataset
from pysrc.model import InitializeScales, rms_norm


def evaluate_val(raw, val_batches, dev):
    raw.eval()
    loss_sum = 0.0
    tok_sum = 0
    with torch.no_grad():
        for x, y, m, p, cu in val_batches:
            loss = raw(
                input_tokens=x.to(dev),
                priors=p.to(dev),
                loss_mask=m.to(dev),
                output_tokens=y.to(dev),
                cumulative_sequence_lengths=cu.to(dev),
            )
            loss_sum += float(loss.item())
            tok_sum += int(m.sum())
    nats = loss_sum / tok_sum
    bpb = nats / math.log(2.0)
    return nats, bpb, tok_sum


def collect_teacher_cache(raw, train_batches, dev):
    """Single @torch.no_grad() forward pass caching (h_in[l], y_ref[l]) and exact neuron energy per layer."""
    n_layers = len(raw.blocks)
    cached_in = [[] for _ in range(n_layers)]
    cached_out = [[] for _ in range(n_layers)]
    act_e4 = torch.zeros((n_layers, raw.cfg.d_mlp), dtype=torch.float64, device=dev)
    n_tok = 0
    no_init = InitializeScales(None, None)

    hooks = []
    for l, blk in enumerate(raw.blocks):
        def make_hook(layer_idx, mlp_mod):
            def hook_fn(mod, args, out):
                h_in = args[0]  # [B, T, D] bf16
                cached_in[layer_idx].append(h_in.detach().reshape(-1, h_in.shape[-1]).to(torch.bfloat16).cpu())
                cached_out[layer_idx].append(out.detach().reshape(-1, out.shape[-1]).to(torch.bfloat16).cpu())
                # Exact post-relu^2 activation norm: relu(up(h))^2
                up_out = mlp_mod.up(h_in, initialize_scales=no_init)
                a = F.relu(up_out).square().float()
                act_e4[layer_idx] += a.square().sum(dim=(0, 1)).double()
            return hook_fn
        hooks.append(blk.mlp.register_forward_hook(make_hook(l, blk.mlp)))

    raw.eval()
    t0 = time.perf_counter()
    with torch.no_grad():
        for x, y, m, p, cu in train_batches:
            _ = raw.compute_last_activation(
                input_tokens=x.to(dev),
                priors=p.to(dev),
                cumulative_sequence_lengths=cu.to(dev),
            )
            n_tok += x.shape[0] * x.shape[1]
    for h in hooks:
        h.remove()

    # Compute true output variance contribution imp[l, j] = mean(relu^4(up_j)) * ||down[:, j]||^2
    imp = torch.zeros((n_layers, raw.cfg.d_mlp), dtype=torch.float64)
    for l, blk in enumerate(raw.blocks):
        w_down = blk.mlp.down.weight.detach().float()
        col_norm2 = w_down.square().sum(dim=0).cpu().double()
        imp[l] = (act_e4[l].cpu() / max(n_tok, 1)) * col_norm2

    H_in = [torch.cat(cached_in[l], dim=0) for l in range(n_layers)]
    Y_ref = [torch.cat(cached_out[l], dim=0) for l in range(n_layers)]
    print(f"Cached {n_tok:,} teacher tokens across {n_layers} layers in {time.perf_counter()-t0:.1f}s ({n_tok/(time.perf_counter()-t0):,.0f} tok/s)")
    return H_in, Y_ref, imp


def allocate_pruning_and_q3(imp: torch.Tensor, prune_frac: float, q3_frac: float, max_prune_per_layer: int = 512):
    """Allocate per-layer multiple-of-64 pruning globally + 3-bit assignment on weakest kept neurons."""
    n_layers, d_mlp = imp.shape
    target_blocks = int(round(prune_frac * n_layers * d_mlp / 64.0))
    # Sort neurons inside each layer by importance; group into 64-neuron candidate drop blocks
    layer_orders = [torch.argsort(imp[l], descending=False) for l in range(n_layers)]
    blocks = []
    for l in range(n_layers):
        max_b = max_prune_per_layer // 64
        for b in range(max_b):
            idxs = layer_orders[l][b * 64 : (b + 1) * 64]
            score = float(imp[l, idxs].sum().item())
            blocks.append((score, l, b, idxs))
    blocks.sort(key=lambda t: t[0])

    # Take weakest target_blocks globally
    keep_masks = torch.ones((n_layers, d_mlp), dtype=torch.bool)
    pruned_per_layer = [0] * n_layers
    for score, l, b, idxs in blocks[:target_blocks]:
        keep_masks[l, idxs] = False
        pruned_per_layer[l] += 64

    # Among kept neurons globally, assign weakest q3_frac to qrow=3 in mlp.up
    kept_scores = imp[keep_masks]
    q3_thresh = float(torch.quantile(kept_scores, q3_frac).item()) if q3_frac > 0 else -1.0
    q3_masks = keep_masks & (imp <= q3_thresh)

    kept_total = int(keep_masks.sum().item())
    q3_total = int(q3_masks.sum().item())
    print(f"Global prune alloc: kept {kept_total:,}/{n_layers*d_mlp:,} ({100*kept_total/(n_layers*d_mlp):.1f}%), qrow=3 on {q3_total:,} kept up-rows ({100*q3_total/max(kept_total,1):.1f}%)")
    print(f"Per-layer kept widths: {[d_mlp - p for p in pruned_per_layer]}")
    return keep_masks, q3_masks, pruned_per_layer


def soft_rate_mlp(up_mod, dn_mod, keep_mask_dev, qrow_up, tau=0.25):
    """Differentiable entropy proxy on active INT4 / INT3 rows of an MLP block."""
    # Sample/compute directly on [d_mlp, 192] & [192, d_mlp_kept] — only ~393K params per layer!
    centers = torch.arange(-7, 8, device=up_mod.weight.device, dtype=torch.float32)
    rates = []
    for mod, w_sub, s_vec, q_vec in [
        (up_mod, up_mod.weight[keep_mask_dev].float(), up_mod.quantize_weight.scale[keep_mask_dev].detach().bfloat16().float(), qrow_up[keep_mask_dev]),
        (dn_mod, dn_mod.weight[:, keep_mask_dev].float(), dn_mod.quantize_weight.scale.detach().bfloat16().float(), torch.full((dn_mod.weight.shape[0],), 7.0, device=up_mod.weight.device)),
    ]:
        safe_s = s_vec.abs().clamp_min(1e-20)[:, None]
        x = w_sub / safe_s  # [R, C]
        # [R, C, 15]
        logits = (2.0 * x.unsqueeze(-1) * centers - centers.square()) / tau
        allowed = centers.abs().view(1, 1, -1) <= q_vec.view(-1, 1, 1)
        a = logits.masked_fill(~allowed, -1e9).softmax(dim=-1)
        probs = a.mean(dim=(0, 1))
        ent = -(probs * torch.where(probs > 1e-12, probs.log2(), torch.zeros_like(probs))).sum()
        rates.append(ent * w_sub.numel())
    return sum(rates)


def _clamp_mlp_scales_(mlp, keep: torch.Tensor | None = None, min_scale: float = 1e-5) -> None:
    """Keep active quantizer scales bounded away from zero (epsilon=None avoids 0/0 NaN)."""
    for qmod in (mlp.up.quantize_weight, mlp.down.quantize_weight):
        s = qmod.scale.data
        small = s.abs() < min_scale
        if small.any():
            safe = torch.where(s >= 0, torch.full_like(s, min_scale), torch.full_like(s, -min_scale))
            s.copy_(torch.where(small, safe, s))
    if keep is not None:
        mlp.up.quantize_weight.scale.data[~keep] = 1e-30


def stage_a_layerwise(raw, H_in, Y_ref, keep_masks, q3_masks, dev, steps: int = 150, batch_tok: int = 16384):
    """Fast sequential layerwise MLP QAT refit on cached activations (pure MSE distillation)."""
    n_layers = len(raw.blocks)
    no_init = InitializeScales(None, None)
    raw.train()
    N = H_in[0].shape[0]
    t0 = time.perf_counter()
    print(f"\n=== Stage A: Layerwise MLP QAT (steps={steps}, B={batch_tok}, pure MSE + ridge refit) ===", flush=True)

    for l in range(n_layers):
        mlp = raw.blocks[l].mlp
        keep = keep_masks[l].to(dev)
        q3 = q3_masks[l].to(dev)

        # Never widen existing low-bit rows; only tighten rows moving 7 -> 3
        orig_qrow = mlp.up.quantize_weight.qrow.clone()
        new_qrow = torch.minimum(orig_qrow, torch.where(q3, torch.tensor(3.0, device=dev), torch.tensor(7.0, device=dev)))
        mlp.up.quantize_weight.qrow.copy_(new_qrow)
        tightened = (new_qrow < orig_qrow) & keep

        with torch.no_grad():
            mlp.up.weight[~keep] = 0.0
            mlp.down.weight[:, ~keep] = 0.0
            for j_q in tightened.nonzero().flatten():
                mx = mlp.up.weight[j_q].float().abs().max().clamp_min(1e-5)
                qmax_j = float(new_qrow[j_q].item())
                mlp.up.quantize_weight.scale[j_q] = max(mx / qmax_j, 1e-5)
            _clamp_mlp_scales_(mlp, keep)

        hin_dev = H_in[l].to(dev)   # [N, 192]
        yref_dev = Y_ref[l].to(dev)  # [N, 192]
        idx0 = torch.arange(0, min(N, 65536), device=dev)

        def eval_mse():
            with torch.no_grad():
                y = mlp(hin_dev[idx0], initialize_scales=no_init).float()
                ref = yref_dev[idx0].float()
                return float((y - ref).square().mean() / ref.square().mean().clamp_min(1e-12))

        rel_before = eval_mse()

        def snap_state():
            return (
                mlp.up.weight.detach().clone(),
                mlp.up.quantize_weight.scale.detach().clone(),
                mlp.down.weight.detach().clone(),
                mlp.down.quantize_weight.scale.detach().clone(),
            )

        def load_state(st):
            with torch.no_grad():
                mlp.up.weight.copy_(st[0])
                mlp.up.quantize_weight.scale.copy_(st[1])
                mlp.down.weight.copy_(st[2])
                mlp.down.quantize_weight.scale.copy_(st[3])

        best_rel = rel_before
        best_state = snap_state()

        # 1) Exact GPU float64 ridge least-squares refit of mlp.down[:, keep] using quantized post-relu^2 activations
        K = int(keep.sum().item())
        if K > 0 and K < keep.numel():
            with torch.no_grad():
                G = torch.zeros((K, K), dtype=torch.float64, device=dev)
                B_rhs = torch.zeros((K, yref_dev.shape[1]), dtype=torch.float64, device=dev)
                for s0 in range(0, N, 32768):
                    xb = hin_dev[s0 : s0 + 32768]
                    yb = yref_dev[s0 : s0 + 32768].double()
                    a_full = F.relu(mlp.up(xb, initialize_scales=no_init)).square()
                    if mlp.down.quantize_activation is not None:
                        a_full = mlp.down.quantize_activation(a_full, initialize_scales_steps=None, return_ints=False)
                    ak = a_full[:, keep].double()
                    G.addmm_(ak.t(), ak)
                    B_rhs.addmm_(ak.t(), yb)
                ridge = (1e-4 * G.trace() / max(K, 1)).clamp_min(1e-8)
                G.diagonal().add_(ridge)
                w_sol = torch.linalg.solve(G, B_rhs).t()  # [192, K]
                cand_w = torch.zeros_like(mlp.down.weight)
                cand_w[:, keep] = w_sol.to(mlp.down.weight.dtype)
                cand_s = (cand_w.float().abs().amax(dim=1) / 7.0).clamp_min(1e-5).to(mlp.down.quantize_weight.scale.dtype)
                mlp.down.weight.copy_(cand_w)
                mlp.down.quantize_weight.scale.copy_(cand_s)
                rel_ridge = eval_mse()
                if math.isfinite(rel_ridge) and rel_ridge < best_rel:
                    best_rel = rel_ridge
                    best_state = snap_state()
                else:
                    load_state(best_state)

        # 2) Gentle QAT AdamW keeping best state on idx0
        if steps > 0:
            w_params = [mlp.up.weight, mlp.down.weight]
            s_params = [mlp.up.quantize_weight.scale, mlp.down.quantize_weight.scale]
            opt = torch.optim.AdamW([
                {"params": w_params, "lr": 2e-4, "weight_decay": 0.0},
                {"params": s_params, "lr": 2e-5, "weight_decay": 0.0},
            ])
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2e-6)

            for st in range(steps):
                idx = torch.randint(0, N, (batch_tok,), device=dev)
                xb = hin_dev[idx]
                yb = yref_dev[idx].float()
                pred = mlp(xb, initialize_scales=no_init).float()
                loss = (pred - yb).square().mean()
                if not torch.isfinite(loss):
                    break
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(w_params + s_params, 1.0)
                opt.step()
                sched.step()
                with torch.no_grad():
                    mlp.up.weight[~keep] = 0.0
                    mlp.down.weight[:, ~keep] = 0.0
                    _clamp_mlp_scales_(mlp, keep)
                if (st + 1) % 25 == 0 or (st + 1) == steps:
                    rel_cur = eval_mse()
                    if math.isfinite(rel_cur) and rel_cur < best_rel:
                        best_rel = rel_cur
                        best_state = snap_state()
            load_state(best_state)
            del opt

        rel_after = eval_mse()
        del hin_dev, yref_dev
        print(f"  L{l:02d} (kept={int(keep.sum()):4d}, q3={int(q3.sum()):4d}): rel_MSE {rel_before:.4f} -> {rel_after:.4f}", flush=True)
    print(f"Stage A done in {time.perf_counter()-t0:.1f}s", flush=True)


def stage_b_polish(raw, polish_batches, keep_masks, lam_c1: float, dev):
    """Short end-to-end NLL polish on real pkg_c40 tokens updating MLPs + head + q_final."""
    n_layers = len(raw.blocks)
    w_params = []
    s_params = []
    for p in raw.parameters():
        p.requires_grad_(False)
    for l, blk in enumerate(raw.blocks):
        for p in [blk.mlp.up.weight, blk.mlp.down.weight, blk.q_mlp.w]:
            p.requires_grad_(True)
            w_params.append(p)
        for p in [blk.mlp.up.quantize_weight.scale, blk.mlp.down.quantize_weight.scale]:
            p.requires_grad_(True)
            s_params.append(p)
    for p in [raw.blocks[-1].q_final.w, raw.logit_mixing_head.weight]:
        p.requires_grad_(True)
        w_params.append(p)

    trainable = w_params + s_params
    opt = torch.optim.AdamW([
        {"params": w_params, "lr": 8e-5, "weight_decay": 0.0},
        {"params": s_params, "lr": 1e-5, "weight_decay": 0.0},
    ])
    steps = len(polish_batches)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=1e-6)

    raw.train()
    raw.cfg = dataclasses.replace(raw.cfg, gradient_checkpointing=False)
    for b in raw.blocks:
        b.cfg = raw.cfg

    keep_devs = [keep_masks[l].to(dev) for l in range(n_layers)]
    t0 = time.perf_counter()
    tot_loss = 0.0
    tot_tok = 0
    print(f"\n=== Stage B: End-to-End Varlen NLL Polish ({steps} steps, lam_c1={lam_c1:.2e}) ===", flush=True)
    for i, (x, y, m, p, cu) in enumerate(polish_batches):
        loss_sum = raw(
            input_tokens=x.to(dev),
            priors=p.to(dev),
            loss_mask=m.to(dev),
            output_tokens=y.to(dev),
            cumulative_sequence_lengths=cu.to(dev),
        )
        nt = int(m.sum())
        nll = loss_sum / max(nt, 1)
        rate_loss = torch.zeros((), device=dev)
        if lam_c1 > 0:
            for l, blk in enumerate(raw.blocks):
                rate_loss = rate_loss + soft_rate_mlp(blk.mlp.up, blk.mlp.down, keep_devs[l], blk.mlp.up.quantize_weight.qrow)
        obj = nll + lam_c1 * rate_loss
        assert torch.isfinite(obj), f"Non-finite Stage B loss at step {i}: nll={nll.item()}, rate={rate_loss.item()}"
        opt.zero_grad(set_to_none=True)
        obj.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            for l, blk in enumerate(raw.blocks):
                kp = keep_devs[l]
                blk.mlp.up.weight[~kp] = 0.0
                blk.mlp.down.weight[:, ~kp] = 0.0
                _clamp_mlp_scales_(blk.mlp, kp)
        tot_loss += float(loss_sum.item())
        tot_tok += nt
        if (i + 1) % 32 == 0 or (i + 1) == steps:
            print(f"  step {i+1:3d}/{steps}: train_bpb={(tot_loss/max(tot_tok,1))/math.log(2):.4f}, tok/s={tot_tok/(time.perf_counter()-t0):,.0f}", flush=True)


def export_candidate(raw, qrow_path, strict_path, exp_dir, out_np2_path, keep_masks):
    """Save strict checkpoint + updated qrow.npz, run export_v3_ar -> wpack2_bf16 -> fast direct NP2 with full verify."""
    import subprocess
    os.makedirs(exp_dir, exist_ok=True)
    qrows = {}
    for name, mod in raw.named_modules():
        if name.endswith(".quantize_weight") and hasattr(mod, "qrow"):
            qrows[name] = mod.qrow.detach().cpu().numpy().astype(np.float32)
    np.savez(qrow_path, **qrows)
    sdo = {k: v.cpu() for k, v in raw.state_dict().items() if not k.endswith(".qrow")}
    for m, v in qrows.items():
        sdo[m + ".qrow"] = torch.from_numpy(v.copy())
    torch.save(sdo, strict_path)

    fake_pkg = os.path.join(HERE, "roundtrip_out", "fake_pkg")
    cfg_exp = dict(json.load(open(os.path.join(HERE, "cfg_rocm_qat.json"))))
    cfg_exp["phase"] = "fp32"
    cfg_exp["mixed"] = qrow_path
    cfg_exp_path = os.path.join(exp_dir, "cfg_export.json")
    json.dump(cfg_exp, open(cfg_exp_path, "w"), indent=1)

    paths = [
        os.path.join(HERE, "fla_shim"),
        os.path.join(TRAIN_TF, "tree_upstream"),
        os.path.join(TRAIN_TF, "tree_overlay"),
        os.path.join(TRAIN_TF, "3_train"),
        os.path.join(TRAIN_TF, "3_train", "tree"),
        os.path.join(TRAIN_TF, "3_train", "export"),
        os.path.join(TRAIN_TF, "3_train", "export", "export4"),
        os.path.join(TRAIN_TF, "3_train", "export", "np2"),
    ]
    for p in reversed(paths):
        if p not in sys.path:
            sys.path.insert(0, p)
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(paths)
    env["EXPORT_DEVICE"] = "cpu"
    env["PK_DUMP_DIR"] = fake_pkg

    exp4 = os.path.join(TRAIN_TF, "3_train", "export", "export4")
    raw_bin = os.path.join(exp_dir, "weights-poc8m_w2048.bin")
    bf16_bin = os.path.join(exp_dir, "weights.bf16.bin")

    for cmd in [
        [sys.executable, os.path.join(TRAIN_TF, "3_train", "export", "export_v3_ar.py"), cfg_exp_path, strict_path, exp_dir],
        [sys.executable, os.path.join(exp4, "wpack2_bf16.py"), raw_bin, bf16_bin],
    ]:
        r = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if r.returncode != 0:
            print("FAILED:", cmd)
            print("STDOUT:", r.stdout); print("STDERR:", r.stderr)
            r.check_returncode()
        if r.stdout.strip():
            print(" ->", r.stdout.strip().splitlines()[-1], flush=True)

    # Fast in-memory prune + zero collapsed rows + NP2 pack + readback verify (~20-40s vs 15m!)
    import weights_compress_v3 as wc3
    import np2_container
    from pysrc.export_weights import read_tensor_file
    tensors = read_tensor_file(bf16_bin)
    inv_freq = tensors["rope.inv_freq"][1]
    entries = []
    # Prune exact keep_masks for MLP blocks (and force CUDA-exact rope.sin/cos so NP2 strips 33.5MB tables)
    km_np = {l: keep_masks[l].cpu().numpy() for l in range(len(raw.blocks))}
    for name, (code, arr) in tensors.items():
        if name == "rope.sin":
            arr = wc3.cuda_rope_table(inv_freq, arr.shape[0], cos=False)
        elif name == "rope.cos":
            arr = wc3.cuda_rope_table(inv_freq, arr.shape[0], cos=True)
        elif name.startswith("blocks.") and ".mlp." in name:
            l = int(name.split(".")[1])
            km = km_np[l]
            if name == f"blocks.{l}.mlp.up.weight.q" or name == f"blocks.{l}.mlp.up.weight.scale":
                arr = np.ascontiguousarray(arr[km])
            elif name == f"blocks.{l}.mlp.down.weight.q":
                arr = np.ascontiguousarray(arr[:, km])
        entries.append((name, code, arr))

    entries, zero_rep = wc3.zero_collapsed_rows(entries, wc3.ZERO_ROWS_LOG2)
    es = [np2_container.Ent(n, c, a) for (n, c, a) in entries]
    nd, qm = np2_container.zero_dead_key_dims(es, True)
    gs = np2_container.np_groups(es, True, True)
    blob, K, perm = np2_container.encode_np(es, True, gs, True)
    with open(out_np2_path, "wb") as f:
        f.write(blob)
    back = np2_container.read_container(out_np2_path)
    same = len(back) == len(perm) and all(b.same(p) for b, p in zip(back, perm))
    assert same, "NP2 round-trip readback mismatch!"
    print(f" -> Direct NP2 pack OK: {len(blob):,} B, K={K} B, dead_kda={nd}, zeroed_attn={len(zero_rep)}, verified bit-identical", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--prune-frac", type=float, required=True)
    ap.add_argument("--q3-frac", type=float, required=True)
    ap.add_argument("--lam-c1", type=float, default=5.5e-9)
    ap.add_argument("--cache-tokens", type=int, default=393216)
    ap.add_argument("--polish-tokens", type=int, default=524288)
    ap.add_argument("--stage-a-steps", type=int, default=150)
    ap.add_argument("--cache-file", default="")
    ap.add_argument("--export", action="store_true")
    args = ap.parse_args()

    dev = torch.device("cuda")
    ds = C40Dataset()
    val_batches = ds.build_varlen_batches(ds.val_docs, max_tokens=4096, max_total_scored=262144)
    # Use docs well past slot 0..3 so we capture real article prose; slice cache + polish cleanly
    cache_batches = ds.build_varlen_batches(ds.train_docs[5:], max_tokens=4096, max_total_scored=args.cache_tokens)
    polish_batches = ds.build_varlen_batches(ds.train_docs[5 + len(cache_batches) * 2 :], max_tokens=4096, max_total_scored=args.polish_tokens)

    cfgj = json.load(open(os.path.join(HERE, "cfg_rocm_qat.json")))
    raw, cfg = rx3a.build_model(cfgj, "qat", dev, main=False)
    rx3a.load_init(raw, os.path.join(HERE, "roundtrip_out", "strict_fp32.tch"), strict=False, device=dev, main=False)
    rx3a.install_mixed(raw, os.path.join(HERE, "roundtrip_out", "qrow.npz"), main=False)

    if args.cache_file and os.path.exists(args.cache_file):
        ck = torch.load(args.cache_file, map_location="cpu", weights_only=True)
        nats0, bpb0, vtok = ck["nats0"], ck["bpb0"], ck["vtok"]
        H_in, Y_ref, imp = ck["H_in"], ck["Y_ref"], ck["imp"]
        print(f"[{args.name}] Loaded cached baseline ({bpb0:.5f} bpb) + {H_in[0].shape[0]:,} teacher tokens from {args.cache_file}", flush=True)
    else:
        nats0, bpb0, vtok = evaluate_val(raw, val_batches, dev)
        print(f"[{args.name}] BASELINE EVAL: {bpb0:.5f} bpb ({nats0:.5f} nats) on {vtok:,} val tokens", flush=True)
        H_in, Y_ref, imp = collect_teacher_cache(raw, cache_batches, dev)
        # Subsample to at most 524,288 tokens for fast Stage A + compact cache file
        if H_in[0].shape[0] > 524288:
            sub = torch.linspace(0, H_in[0].shape[0] - 1, 524288).long()
            H_in = [h[sub].contiguous() for h in H_in]
            Y_ref = [y[sub].contiguous() for y in Y_ref]
        if args.cache_file:
            os.makedirs(os.path.dirname(os.path.abspath(args.cache_file)), exist_ok=True)
            torch.save({"nats0": nats0, "bpb0": bpb0, "vtok": vtok, "H_in": H_in, "Y_ref": Y_ref, "imp": imp}, args.cache_file)
            print(f"[{args.name}] Saved teacher cache ({H_in[0].shape[0]:,} tokens) to {args.cache_file}", flush=True)

    keep_masks, q3_masks, pruned_per_layer = allocate_pruning_and_q3(imp, args.prune_frac, args.q3_frac)

    stage_a_layerwise(raw, H_in, Y_ref, keep_masks, q3_masks, dev, steps=args.stage_a_steps)
    del H_in, Y_ref

    nats_a, bpb_a, _ = evaluate_val(raw, val_batches, dev)
    print(f"[{args.name}] POST-STAGE-A EVAL: {bpb_a:.5f} bpb (delta={bpb_a - bpb0:+.5f} bpb)", flush=True)
    assert math.isfinite(bpb_a), f"Non-finite POST-STAGE-A EVAL: {bpb_a}"

    stage_b_polish(raw, polish_batches, keep_masks, args.lam_c1, dev)
    nats_b, bpb_b, _ = evaluate_val(raw, val_batches, dev)
    print(f"[{args.name}] POST-STAGE-B EVAL: {bpb_b:.5f} bpb (delta={bpb_b - bpb0:+.5f} bpb)", flush=True)
    assert math.isfinite(bpb_b), f"Non-finite POST-STAGE-B EVAL: {bpb_b}"

    # Measure exact entropy proxy / weight stats
    out_dir = os.path.join(HERE, "runs", args.name)
    os.makedirs(out_dir, exist_ok=True)
    strict_path = os.path.join(out_dir, f"{args.name}_strict.tch")
    qrow_path = os.path.join(out_dir, f"{args.name}_qrow.npz")
    meta = {
        "name": args.name,
        "bpb_base": bpb0,
        "bpb_stage_a": bpb_a,
        "bpb_stage_b": bpb_b,
        "delta_bpb": bpb_b - bpb0,
        "pruned_per_layer": pruned_per_layer,
        "kept_neurons": int(keep_masks.sum()),
        "q3_up_rows": int(q3_masks.sum()),
    }

    if args.export:
        exp_dir = os.path.join(out_dir, "exported")
        out_np2 = os.path.join(out_dir, f"{args.name}.c5")
        export_candidate(raw, qrow_path, strict_path, exp_dir, out_np2, keep_masks)
        c5_sz = os.path.getsize(out_np2)
        dc5 = c5_sz - 3744629
        # Damping factor ~0.50 from cmix mixer on 487.3M scored tokens
        stream_est = 0.50 * (bpb_b - bpb0) * 487298491 / 8.0
        s_est = 2.0 * dc5 + stream_est
        meta.update({"c5_bytes": c5_sz, "delta_c5": dc5, "est_stream_delta": stream_est, "est_S_delta": s_est})
        print(f"[{args.name}] EXPORT NP2: {c5_sz:,} B (delta_c5={dc5:+,} B, 2x={2*dc5:+,} B) | est_stream={stream_est:+,.0f} B -> EST S DELTA = {s_est:+,.0f} B", flush=True)
    else:
        qrows = {n: m.qrow.detach().cpu().numpy().astype(np.float32) for n, m in raw.named_modules() if n.endswith(".quantize_weight") and hasattr(m, "qrow")}
        np.savez(qrow_path, **qrows)
        sdo = {k: v.cpu() for k, v in raw.state_dict().items() if not k.endswith(".qrow")}
        torch.save(sdo, strict_path)

    json.dump(meta, open(os.path.join(out_dir, "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
