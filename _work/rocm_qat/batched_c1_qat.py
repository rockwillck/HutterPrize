#!/usr/bin/env python3
"""Full-model batched C1 Rate-Distortion QAT on Radeon 8060S using pkg_c40."""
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
import subprocess
import sys
import time
import numpy as np
import torch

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
    os.path.join(TRAIN_TF, "3_train", "export"),
    os.path.join(TRAIN_TF, "3_train", "export", "export4"),
    os.path.join(TRAIN_TF, "3_train", "export", "np2"),
):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ["TFT_TREE"] = os.path.join(TRAIN_TF, "tree_overlay")

import rx3a
import c1_rate_v2
from c40_data import C40Dataset
from pysrc.quantization import Quantize


SHIPPED_C5_BYTES = 3744629


def build_fixed_chunks(ds: C40Dataset, doc_ids: list[int], seq_len: int = 2048):
    """Build contiguous [N, seq_len] training chunks cleanly without cross-doc leakage where docs >= seq_len,
    and bin-packed remaining shorter docs so almost all tokens participate."""
    xs, ys, ms, ps = [], [], [], []
    # 1) Whole non-overlapping seq_len slices from docs >= seq_len; leftovers collected for packing
    rem_x, rem_y, rem_m, rem_p = [], [], [], []
    rem_len = 0
    for a in doc_ids:
        x, y, m, p = ds.doc_arrays(a)
        L = len(x)
        off = 0
        while off + seq_len <= L:
            xs.append(torch.from_numpy(x[off : off + seq_len].copy()))
            ys.append(torch.from_numpy(y[off : off + seq_len].copy()))
            ms.append(torch.from_numpy(m[off : off + seq_len].copy()))
            ps.append(torch.from_numpy(p[off : off + seq_len].copy()))
            off += seq_len
        if off < L:
            rem_x.append(x[off:])
            rem_y.append(y[off:])
            rem_m.append(m[off:])
            rem_p.append(p[off:])
            rem_len += L - off

    if rem_len >= seq_len:
        cat_x = np.concatenate(rem_x, axis=0)
        cat_y = np.concatenate(rem_y, axis=0)
        cat_m = np.concatenate(rem_m, axis=0)
        cat_p = np.concatenate(rem_p, axis=0)
        n_rem = len(cat_x) // seq_len
        for i in range(n_rem):
            s0, s1 = i * seq_len, (i + 1) * seq_len
            xs.append(torch.from_numpy(cat_x[s0:s1].copy()))
            ys.append(torch.from_numpy(cat_y[s0:s1].copy()))
            ms.append(torch.from_numpy(cat_m[s0:s1].copy()))
            ps.append(torch.from_numpy(cat_p[s0:s1].copy()))

    return (
        torch.stack(xs, dim=0),
        torch.stack(ys, dim=0),
        torch.stack(ms, dim=0),
        torch.stack(ps, dim=0),
    )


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


def clamp_all_scales_(raw, min_scale: float = 1e-5):
    """Ensure no active Quantize.scale crosses 0.0 (Quantize has epsilon=None -> 0/0 NaN)."""
    with torch.no_grad():
        for mod in raw.modules():
            if isinstance(mod, Quantize):
                s = mod.scale.data
                small = s.abs() < min_scale
                if small.any():
                    safe = torch.where(s >= 0, torch.full_like(s, min_scale), torch.full_like(s, -min_scale))
                    s.copy_(torch.where(small, safe, s))


def export_np2(raw, tag_dir: str, out_np2_path: str):
    """Export strict checkpoint -> export_v3_ar -> wpack2_bf16 -> RoPE-strip + dead-MLP-prune + NP2 pack."""
    import weights_compress_v3 as wc3
    import np2_container
    from pysrc.export_weights import read_tensor_file

    os.makedirs(tag_dir, exist_ok=True)
    exp_dir = os.path.join(tag_dir, "exported")
    os.makedirs(exp_dir, exist_ok=True)
    strict_path = os.path.join(tag_dir, "ckpt_strict.tch")
    qrow_path = os.path.join(tag_dir, "qrow.npz")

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

    ts = read_tensor_file(bf16_bin)
    inv = ts["rope.inv_freq"][1]

    # Identify alive MLP neurons (must have |up.scale| > 2^-20 AND non-zero up.q row AND non-zero down.q col)
    kms = {}
    pruned_counts = []
    for l in range(len(raw.blocks)):
        s = np.abs(ts[f"blocks.{l}.mlp.up.weight.scale"][1]) > (2.0 ** -20)
        uq = ts[f"blocks.{l}.mlp.up.weight.q"][1]
        dq = ts[f"blocks.{l}.mlp.down.weight.q"][1]
        alive = s & np.any(uq != 0, axis=1) & np.any(dq != 0, axis=0)
        # Keep multiple of 64 if needed or exact alive? cmix supports arbitrary kept width,
        # but check multiple-of-16 alignment just in case by checking prune_dead_neurons contract:
        kms[l] = alive
        pruned_counts.append(int((~alive).sum()))

    entries = []
    for n, (c, a) in ts.items():
        if n == "rope.sin":
            a = wc3.cuda_rope_table(inv, a.shape[0], cos=False)
        elif n == "rope.cos":
            a = wc3.cuda_rope_table(inv, a.shape[0], cos=True)
        elif n.startswith("blocks.") and ".mlp." in n:
            l = int(n.split(".")[1])
            km = kms[l]
            if n in (f"blocks.{l}.mlp.up.weight.q", f"blocks.{l}.mlp.up.weight.scale"):
                a = np.ascontiguousarray(a[km])
            elif n == f"blocks.{l}.mlp.down.weight.q":
                a = np.ascontiguousarray(a[:, km])
        entries.append((n, c, a))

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
    return {
        "c5_bytes": len(blob),
        "K_bytes": K,
        "dead_kda": nd,
        "zeroed_attn": len(zero_rep),
        "pruned_mlp_per_layer": pruned_counts,
        "pruned_mlp_total": sum(pruned_counts),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--lam-c1", type=float, default=1.2e-8)
    ap.add_argument("--steps", type=int, default=160)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--scale-lr", type=float, default=5e-5)
    ap.add_argument("--eval-every", type=int, default=80)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    dev = torch.device("cuda")
    t_start = time.perf_counter()
    ds = C40Dataset()
    val_batches = ds.build_varlen_batches(ds.val_docs, max_tokens=4096, max_total_scored=262144)
    X, Y, M, P = build_fixed_chunks(ds, ds.train_docs[5:], seq_len=args.seq_len)
    n_chunks = X.shape[0]
    print(f"[{args.name}] Built {n_chunks:,} fixed chunks [{n_chunks}, {args.seq_len}] ({n_chunks*args.seq_len:,} tokens) in {time.perf_counter()-t_start:.1f}s", flush=True)

    cfgj = json.load(open(os.path.join(HERE, "cfg_rocm_qat.json")))
    raw, cfg = rx3a.build_model(cfgj, "qat", dev, main=False)
    rx3a.load_init(raw, os.path.join(HERE, "roundtrip_out", "strict_fp32.tch"), strict=False, device=dev, main=False)
    rx3a.install_mixed(raw, os.path.join(HERE, "roundtrip_out", "qrow.npz"), main=False)

    # Check step 0 baseline val
    nats0, bpb0, vtok = evaluate_val(raw, val_batches, dev)
    print(f"[{args.name}] STEP 0 BASELINE: {bpb0:.5f} bpb ({nats0:.5f} nats) on {vtok:,} val tokens", flush=True)

    # Setup upstream C1 pooled soft rate across ALL 155 quantized weight tensors
    rate_cfg = {
        "rate_term": {
            "lambda": args.lam_c1,
            "lambda_units": "mean_nats_per_weight_bit",
            "every": 1,
            "tau": 0.25,
            "chunk_elements": 65536,
            "topology_mode": "snapshot_export_rules",
            "export_rules": {
                "force_id7": True,
                "zero_rows_log2": -20.0,
                "prune_mlp": True,
                "clamp_sparse": False,
            },
        }
    }
    c1_info = c1_rate_v2.setup(raw, rate_cfg)
    print(f"[{args.name}] C1 setup: {c1_info}", flush=True)

    # Disable gradient checkpointing during batched training for ~1.3x faster throughput (~39 GiB VRAM at B=8)
    raw.cfg = dataclasses.replace(raw.cfg, gradient_checkpointing=False)
    for b in raw.blocks:
        b.cfg = raw.cfg

    scale_params, main_params = [], []
    for n, p in raw.named_parameters():
        p.requires_grad_(True)
        if n.endswith(".scale"):
            scale_params.append(p)
        else:
            main_params.append(p)
    all_params = main_params + scale_params
    opt = torch.optim.AdamW([
        {"params": main_params, "lr": args.lr, "weight_decay": 0.0},
        {"params": scale_params, "lr": args.scale_lr, "weight_decay": 0.0},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(args.steps, 1), eta_min=0.05 * args.lr)

    # Deterministic chunk permutation
    g = torch.Generator().manual_seed(42)
    perm = torch.randperm(n_chunks, generator=g)

    run_root = os.path.join(HERE, "runs", args.name)
    os.makedirs(run_root, exist_ok=True)
    results = []

    raw.train()
    tok_acc = 0
    loss_acc = 0.0
    t_tr = time.perf_counter()
    for step in range(1, args.steps + 1):
        b0 = ((step - 1) * args.batch_size) % n_chunks
        if b0 + args.batch_size > n_chunks:
            g_ep = torch.Generator().manual_seed(42 + step)
            perm = torch.randperm(n_chunks, generator=g_ep)
            b0 = 0
        idx = perm[b0 : b0 + args.batch_size]
        xb = X[idx].to(dev, non_blocking=True)
        yb = Y[idx].to(dev, non_blocking=True)
        mb = M[idx].to(dev, non_blocking=True)
        pb = P[idx].to(dev, non_blocking=True)

        loss_sum = raw(
            input_tokens=xb,
            priors=pb,
            loss_mask=mb,
            output_tokens=yb,
            cumulative_sequence_lengths=None,
            override_window_size=None,
        )
        nt = int(mb.sum())
        nll = loss_sum / max(nt, 1)
        assert torch.isfinite(nll), f"Non-finite NLL at step {step}"

        opt.zero_grad(set_to_none=True)
        nll.backward()
        c1_stat = c1_rate_v2.add_grad(raw, args.lam_c1, step, grad_normalizer=1.0)
        torch.nn.utils.clip_grad_norm_(all_params, 1.0)
        opt.step()
        sched.step()
        clamp_all_scales_(raw)

        tok_acc += nt
        loss_acc += float(loss_sum.item())

        if step == 1 or step % 10 == 0 or step == args.steps:
            dt = time.perf_counter() - t_tr
            print(
                f"  step {step:3d}/{args.steps}: train_bpb={(loss_acc/max(tok_acc,1))/math.log(2):.5f} "
                f"| rate_B={c1_stat.get('weight_symbol_entropy_proxy_B', 0):,.0f} "
                f"| tok/s={tok_acc/max(dt,1e-6):,.0f}",
                flush=True,
            )

        if not args.dry_run and (step % args.eval_every == 0 or step == args.steps):
            nats_v, bpb_v, _ = evaluate_val(raw, val_batches, dev)
            raw.train()
            step_dir = os.path.join(run_root, f"step_{step}")
            out_c5 = os.path.join(step_dir, f"{args.name}_s{step}.c5")
            exp_info = export_np2(raw, step_dir, out_c5)
            dc5 = exp_info["c5_bytes"] - SHIPPED_C5_BYTES
            dbpb = bpb_v - bpb0
            stream_est = 0.50 * dbpb * 487298491 / 8.0
            s_est = 2.0 * dc5 + stream_est
            rec = {
                "step": step,
                "bpb_val": bpb_v,
                "delta_bpb": dbpb,
                "est_stream_delta": stream_est,
                "delta_c5": dc5,
                "est_S_delta": s_est,
                **exp_info,
            }
            results.append(rec)
            print(
                f"[{args.name} @ step {step}] VAL {bpb_v:.5f} bpb ({dbpb:+.5f}, stream={stream_est:+,.0f} B) "
                f"| c5={exp_info['c5_bytes']:,} B ({dc5:+,} B, 2x={2*dc5:+,} B, pruned_mlp={exp_info['pruned_mlp_total']}) "
                f"=> EST S DELTA = {s_est:+,.0f} B",
                flush=True,
            )

    json.dump({"baseline_bpb": bpb0, "lam_c1": args.lam_c1, "results": results}, open(os.path.join(run_root, "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
