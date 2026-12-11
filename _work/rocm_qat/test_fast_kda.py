"""Verify numerical parity, val bpb parity, and B=32 throughput of 5D-free chunk_kda."""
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
import sys
import time
import numpy as np
import torch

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

import fla.ops.kda as kda_mod
import rx3a
from batched_c1_qat import evaluate_val
from full_enwik9_qat_v2 import BedFullDataset


def test_numeric_parity(dev):
    torch.manual_seed(42)
    B, T, H, K, V = 4, 512, 4, 64, 64
    q0 = torch.randn(B, T, H, K, device=dev, dtype=torch.float32)
    k0 = torch.randn(B, T, H, K, device=dev, dtype=torch.float32)
    v0 = torch.randn(B, T, H, V, device=dev, dtype=torch.float32)
    g0 = torch.randn(B, T, H, K, device=dev, dtype=torch.float32) * 0.5 - 1.0
    beta0 = torch.sigmoid(torch.randn(B, T, H, device=dev, dtype=torch.float32))
    A_log = torch.randn(H, device=dev, dtype=torch.float32) * 0.2
    dt_bias = torch.randn(H, K, device=dev, dtype=torch.float32) * 0.1

    # Fast path (C=32)
    q1, k1, v1, g1, b1 = [t.clone().detach().requires_grad_(True) for t in (q0, k0, v0, g0, beta0)]
    o1, _ = kda_mod.chunk_kda(q1, k1, v1, g1, b1, A_log=A_log, dt_bias=dt_bias, chunk_size=32)
    loss_w = torch.randn_like(o1)
    (o1 * loss_w).sum().backward()

    # Exact 5D path (C=32)
    q2, k2, v2, g2, b2 = [t.clone().detach().requires_grad_(True) for t in (q0, k0, v0, g0, beta0)]
    qn = kda_mod._l2norm(q2) * (K ** -0.5)
    kn = kda_mod._l2norm(k2)
    gate = -torch.exp(A_log).view(1, 1, H, 1) * kda_mod._kda_softplus(g2 + dt_bias.view(1, 1, H, K))
    N_chunks = T // 32
    o2, _ = kda_mod._chunk_kda_exact_5d(
        qn.permute(0, 2, 1, 3).reshape(B * H, N_chunks, 32, K),
        kn.permute(0, 2, 1, 3).reshape(B * H, N_chunks, 32, K),
        v2.permute(0, 2, 1, 3).reshape(B * H, N_chunks, 32, V),
        b2.permute(0, 2, 1).reshape(B * H, N_chunks, 32),
        gate.permute(0, 2, 1, 3).reshape(B * H, N_chunks, 32, K),
        None, None, False, B, T, H, K, V, 32, N_chunks, T, torch.float32,
    )
    (o2 * loss_w).sum().backward()

    print(f"[PARITY FP32] fwd max_abs_diff = {(o1 - o2).abs().max().item():.2e}")
    for nm, a, b in [("dq", q1.grad, q2.grad), ("dk", k1.grad, k2.grad), ("dv", v1.grad, v2.grad), ("dg", g1.grad, g2.grad), ("dbeta", b1.grad, b2.grad)]:
        print(f"  {nm:5s} max_abs_diff = {(a - b).abs().max().item():.2e}")


def set_activation_dtype_(raw, dtype: torch.dtype):
    raw.cfg = dataclasses.replace(raw.cfg, activation_dtype=dtype)
    for mod in raw.modules():
        if hasattr(mod, "cfg"):
            mod.cfg = raw.cfg


def bench_model(raw, B, T, dev, tag):
    raw.train()
    xb = torch.randint(0, 208, (B, T), device=dev, dtype=torch.int64)
    pb = torch.full((B, T, 208), 1.0 / 208.0, device=dev, dtype=torch.float16)
    # Warmup
    out = raw.compute_logits(input_tokens=xb, priors=pb, cumulative_sequence_lengths=None, override_window_size=None)
    out.float().sum().backward()
    raw.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    for _ in range(3):
        out = raw.compute_logits(input_tokens=xb, priors=pb, cumulative_sequence_lengths=None, override_window_size=None)
        torch.cuda.synchronize()
        out.float().sum().backward()
        raw.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / 3.0
    print(f"[BENCH {tag}] B={B}, T={T} ({B*T:,} tok/step): {dt:.3f}s/step => {(B*T)/dt:,.0f} tok/s | peak_vram={torch.cuda.max_memory_allocated()/1e9:.2f} GB", flush=True)


def main():
    dev = torch.device("cuda")
    test_numeric_parity(dev)

    cfgj = json.load(open(os.path.join(HERE, "cfg_rocm_qat.json")))
    raw, _ = rx3a.build_model(cfgj, "qat", dev, main=False)
    rx3a.load_init(raw, os.path.join(HERE, "roundtrip_out", "strict_fp32.tch"), strict=False, device=dev, main=False)
    rx3a.install_mixed(raw, os.path.join(HERE, "roundtrip_out", "qrow.npz"), main=False)
    raw.cfg = dataclasses.replace(raw.cfg, gradient_checkpointing=False)
    for b in raw.blocks:
        b.cfg = raw.cfg

    # Check strat val parity (first 8 batches for fast verification, or full 256 docs)
    ds = BedFullDataset()
    ev_raw = np.linspace(5, ds.n_docs - 1, 256, dtype=int).tolist()
    val_docs_strat = list(dict.fromkeys(ev_raw))
    val_batches = ds.build_varlen_batches(val_docs_strat, max_tokens=4096, max_total_scored=262144)
    raw.eval()
    _, bpb_v, tok_v = evaluate_val(raw, val_batches, dev)
    print(f"[STRAT VAL] tok={tok_v:,}, bpb={bpb_v:.5f} (baseline=1.49564)", flush=True)

    bench_model(raw, 32, 2048, dev, "FP32_ACT")
    set_activation_dtype_(raw, torch.bfloat16)
    bench_model(raw, 32, 2048, dev, "BF16_ACT")


if __name__ == "__main__":
    main()
