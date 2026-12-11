"""Step G1b verification: extreme-decay selective fallback parity, bad_frac, B=16/32 throughput, and warm_bf16 check."""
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
from full_enwik9_qat_v2 import BedFullDataset, StreamingChunkSampler


def test_extreme_decay_parity(dev):
    torch.manual_seed(7)
    B, T, H, K, V = 4, 256, 4, 64, 64
    q0 = torch.randn(B, T, H, K, device=dev, dtype=torch.float32)
    k0 = torch.randn(B, T, H, K, device=dev, dtype=torch.float32)
    v0 = torch.randn(B, T, H, V, device=dev, dtype=torch.float32)
    # Trigger strong decay so ~20%+ of chunks exceed G_s > 38
    g0 = torch.randn(B, T, H, K, device=dev, dtype=torch.float32) * 2.5 - 3.5
    beta0 = torch.sigmoid(torch.randn(B, T, H, device=dev, dtype=torch.float32))
    A_log = torch.zeros(H, device=dev, dtype=torch.float32) + 0.5
    dt_bias = torch.zeros(H, K, device=dev, dtype=torch.float32)

    gate_chk = -torch.exp(A_log).view(1, 1, H, 1) * kda_mod._kda_softplus(g0 + dt_bias.view(1, 1, H, K))
    gt = gate_chk.permute(0, 2, 1, 3).reshape(B * H, T // 32, 32, K)
    G = gt.cumsum(dim=2)
    G_s = G - G[:, :, 16:17, :]
    bad_frac = float((G_s.abs().amax(dim=(-2, -1)) > 38.0).float().mean().item())

    q1, k1, v1, g1, b1 = [t.clone().detach().requires_grad_(True) for t in (q0, k0, v0, g0, beta0)]
    o1, _ = kda_mod.chunk_kda(q1, k1, v1, g1, b1, A_log=A_log, dt_bias=dt_bias, chunk_size=32)
    loss_w = torch.randn_like(o1)
    (o1 * loss_w).sum().backward()

    q2, k2, v2, g2, b2 = [t.clone().detach().requires_grad_(True) for t in (q0, k0, v0, g0, beta0)]
    qn = kda_mod._l2norm(q2) * (K ** -0.5)
    kn = kda_mod._l2norm(k2)
    gate2 = -torch.exp(A_log).view(1, 1, H, 1) * kda_mod._kda_softplus(g2 + dt_bias.view(1, 1, H, K))
    o2, _ = kda_mod._chunk_kda_exact_5d(
        qn.permute(0, 2, 1, 3).reshape(B * H, T // 32, 32, K),
        kn.permute(0, 2, 1, 3).reshape(B * H, T // 32, 32, K),
        v2.permute(0, 2, 1, 3).reshape(B * H, T // 32, 32, V),
        b2.permute(0, 2, 1).reshape(B * H, T // 32, 32),
        gate2.permute(0, 2, 1, 3).reshape(B * H, T // 32, 32, K),
        None, None, False, B, T, H, K, V, 32, T // 32, T, torch.float32,
    )
    (o2 * loss_w).sum().backward()
    print(f"[EXTREME PARITY] bad_frac={bad_frac:.3f} | fwd max_diff={(o1-o2).abs().max().item():.2e}")
    for nm, a, b in [("dq", q1.grad, q2.grad), ("dk", k1.grad, k2.grad), ("dv", v1.grad, v2.grad), ("dg", g1.grad, g2.grad), ("dbeta", b1.grad, b2.grad)]:
        assert torch.isfinite(a).all(), f"NaN in {nm}"
        print(f"  {nm:5s} max_diff={(a-b).abs().max().item():.2e}")


def measure_bad_frac_and_bench(raw, ds, dev):
    # Measure bad_frac on 1 real TF1 batch B=16, T=2048
    train_docs = list(range(10, 500))
    sampler = StreamingChunkSampler(ds, train_docs, seq_len=2048, seed=123)
    xb16, yb16, mb16, pb16 = sampler.next_batch(16)

    orig_kda = kda_mod.chunk_kda
    bad_fracs = []
    def spy_kda(q, k, v, g, beta, A_log=None, dt_bias=None, **kw):
        B, T, H, K = q.shape
        x_g = g.float() + dt_bias.float().view(1, 1, H, K)
        gate = -torch.exp(A_log.float()).view(1, 1, H, 1) * kda_mod._kda_softplus(x_g)
        C = 16
        gt = gate.permute(0, 2, 1, 3).reshape(B * H, T // C, C, K)
        G = gt.cumsum(dim=2)
        G_s = G - G[:, :, C // 2 : C // 2 + 1, :]
        bad_fracs.append(float((G_s.abs().amax(dim=(-2, -1)) > 72.0).float().mean().item()))
        return orig_kda(q, k, v, g, beta, A_log=A_log, dt_bias=dt_bias, **kw)

    for m in list(sys.modules.values()):
        if getattr(m, "chunk_kda", None) is orig_kda:
            setattr(m, "chunk_kda", spy_kda)
    with torch.no_grad():
        _ = raw.compute_logits(input_tokens=xb16.to(dev), priors=pb16.to(dev), cumulative_sequence_lengths=None, override_window_size=None)
    for m in list(sys.modules.values()):
        if getattr(m, "chunk_kda", None) is spy_kda:
            setattr(m, "chunk_kda", orig_kda)
    print(f"[REAL TF1 BAD_FRAC B=16] mean={np.mean(bad_fracs):.5f}, max={np.max(bad_fracs):.5f}, per_layer={[round(x,4) for x in bad_fracs]}", flush=True)

    # Benchmark B=16 and B=32 (T=2048) forward+backward
    raw.train()
    for B in (16, 32):
        xb = xb16[:1].repeat(B, 1).to(dev)
        pb = pb16[:1].repeat(B, 1, 1).to(dev)
        yb = yb16[:1].repeat(B, 1).to(dev)
        mb = mb16[:1].repeat(B, 1).to(dev)
        loss = raw(input_tokens=xb, priors=pb, loss_mask=mb, output_tokens=yb, cumulative_sequence_lengths=None, override_window_size=None)
        loss.backward()
        raw.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        n_iters = 4
        for _ in range(n_iters):
            loss = raw(input_tokens=xb, priors=pb, loss_mask=mb, output_tokens=yb, cumulative_sequence_lengths=None, override_window_size=None)
            loss.backward()
            raw.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / n_iters
        print(f"[BENCH TF1 QAT] B={B}, T=2048 ({B*2048:,} tok/step): {dt:.3f}s/step => {(B*2048)/dt:,.0f} tok/s | peak_vram={torch.cuda.max_memory_allocated()/1e9:.2f} GB", flush=True)


def main():
    dev = torch.device("cuda")
    test_extreme_decay_parity(dev)

    ds = BedFullDataset()
    cfgj = json.load(open(os.path.join(HERE, "cfg_rocm_qat.json")))
    raw, _ = rx3a.build_model(cfgj, "qat", dev, main=False)
    rx3a.load_init(raw, os.path.join(HERE, "roundtrip_out", "strict_fp32.tch"), strict=False, device=dev, main=False)
    rx3a.install_mixed(raw, os.path.join(HERE, "roundtrip_out", "qrow.npz"), main=False)
    raw.cfg = dataclasses.replace(raw.cfg, gradient_checkpointing=False)
    for b in raw.blocks:
        b.cfg = raw.cfg

    measure_bad_frac_and_bench(raw, ds, dev)

    # Check warm_bf16.tch vs strict_fp32.tch (unquantized phase="bf16") on strat val
    val_docs_strat = list(dict.fromkeys(np.linspace(5, ds.n_docs - 1, 256, dtype=int).tolist()))
    val_batches = ds.build_varlen_batches(val_docs_strat, max_tokens=4096, max_total_scored=262144)
    del raw
    torch.cuda.empty_cache()

    for label, ckpt in [("strict_fp32_bf16", "strict_fp32.tch"), ("warm_bf16", "warm_bf16.tch")]:
        m_bf, _ = rx3a.build_model(cfgj, "bf16", dev, main=False)
        rx3a.load_init(m_bf, os.path.join(HERE, "roundtrip_out", ckpt), strict=False, device=dev, main=False)
        _, bpb_v, tok_v = evaluate_val(m_bf, val_batches, dev)
        print(f"[VAL {label}] tok={tok_v:,}, bpb={bpb_v:.5f}", flush=True)
        del m_bf
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
