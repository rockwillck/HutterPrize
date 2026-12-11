import os
os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
import sys
import time
import math
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(HERE, "fla_shim"))
sys.path.insert(0, os.path.join(ROOT, "_work", "cmix-neif-src", "training", "tf", "tree_upstream"))

from fla.ops.kda import chunk_kda
from fla.modules import FusedRMSNormGated
from fla.modules.conv.causal_conv1d import causal_conv1d
from pysrc.kda_reference import (
    kda_recurrent_reference,
    fused_rmsnorm_gated_reference,
    causal_conv1d_silu_reference,
)


def max_err(a, b):
    return float((a.float() - b.float()).abs().max().item())


def run_kda_check(dev, B, T, chunk_size, cu):
    torch.manual_seed(42 + B + chunk_size)
    H, K, V = 3, 64, 64
    q = torch.randn(B, T, H, K, device=dev, requires_grad=True)
    k = torch.randn(B, T, H, K, device=dev, requires_grad=True)
    v = torch.randn(B, T, H, V, device=dev, requires_grad=True)
    g = (torch.randn(B, T, H, K, device=dev) * math.sqrt(2.0)).detach().requires_grad_(True)
    beta = torch.sigmoid(torch.randn(B, T, H, device=dev)).detach().requires_grad_(True)
    A_log = torch.empty(H, device=dev).uniform_(1.0, 16.0).log().detach().requires_grad_(True)
    dt_bias = torch.randn(H * K, device=dev, requires_grad=True)

    q_r = q.detach().clone().requires_grad_(True)
    k_r = k.detach().clone().requires_grad_(True)
    v_r = v.detach().clone().requires_grad_(True)
    g_r = g.detach().clone().requires_grad_(True)
    beta_r = beta.detach().clone().requires_grad_(True)
    A_r = A_log.detach().clone().requires_grad_(True)
    dt_r = dt_bias.detach().clone().requires_grad_(True)

    refs = []
    for bi in range(B):
        refs.append(kda_recurrent_reference(q_r[bi:bi+1], k_r[bi:bi+1], v_r[bi:bi+1], g_r[bi:bi+1], beta_r[bi:bi+1], A_r, dt_r, cu, dtype=torch.float32))
    o_ref = torch.cat(refs, dim=0)
    o_shim, _ = chunk_kda(q, k, v, g, beta, A_log, dt_bias, use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True, cu_seqlens=cu, chunk_size=chunk_size)

    fwd_err = max_err(o_shim, o_ref)
    grad_out = torch.randn_like(o_ref)
    (o_ref * grad_out).sum().backward()
    (o_shim * grad_out).sum().backward()
    bwd_errs = {
        nm: max_err(g1, g2)
        for nm, g1, g2 in [
            ("dq", q.grad, q_r.grad), ("dk", k.grad, k_r.grad), ("dv", v.grad, v_r.grad),
            ("dg", g.grad, g_r.grad), ("dbeta", beta.grad, beta_r.grad),
            ("dA_log", A_log.grad, A_r.grad), ("ddt", dt_bias.grad, dt_r.grad),
        ]
    }
    print(f"[B={B} T={T} C={chunk_size} cu={'yes' if cu is not None else 'no'}] fwd={fwd_err:.2e} max_bwd={max(bwd_errs.values()):.2e} {bwd_errs}")
    assert fwd_err < 1e-4, f"fwd error {fwd_err}"
    assert max(bwd_errs.values()) < 5e-4, f"bwd error {bwd_errs}"


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", dev, torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu")

    run_kda_check(dev, B=1, T=256, chunk_size=32, cu=torch.tensor([0, 47, 131, 256], dtype=torch.int32, device=dev))
    run_kda_check(dev, B=4, T=256, chunk_size=64, cu=None)

    # causal_conv1d check (both cu_seqlens and batched)
    T, D, W = 256, 192, 4
    cu = torch.tensor([0, 47, 131, 256], dtype=torch.int32, device=dev)
    xc = torch.randn(1, T, D, device=dev, requires_grad=True)
    wc = torch.randn(D, W, device=dev, requires_grad=True)
    xcr = xc.detach().clone().requires_grad_(True)
    wcr = wc.detach().clone().requires_grad_(True)
    yc, _ = causal_conv1d(xc, wc, activation="silu", cu_seqlens=cu)
    ycr = causal_conv1d_silu_reference(xcr, wcr, cu)
    ec = max_err(yc, ycr)
    go_c = torch.randn_like(ycr)
    (yc * go_c).sum().backward()
    (ycr * go_c).sum().backward()
    edc = max(max_err(xc.grad, xcr.grad), max_err(wc.grad, wcr.grad))
    print(f"causal_conv1d fwd={ec:.2e} bwd={edc:.2e}")
    assert ec < 1e-5 and edc < 1e-4

    # Batched T=2048 B=8 bf16 KDA speed check
    B, T2, H, K, V = 8, 2048, 3, 64, 64
    qb = torch.randn(B, T2, H, K, device=dev, dtype=torch.bfloat16, requires_grad=True)
    kb = torch.randn(B, T2, H, K, device=dev, dtype=torch.bfloat16, requires_grad=True)
    vb = torch.randn(B, T2, H, V, device=dev, dtype=torch.bfloat16, requires_grad=True)
    gb = torch.randn(B, T2, H, K, device=dev, dtype=torch.bfloat16, requires_grad=True)
    bb = torch.sigmoid(torch.randn(B, T2, H, device=dev, dtype=torch.bfloat16)).detach().requires_grad_(True)
    A_log = torch.empty(H, device=dev).uniform_(1.0, 16.0).log().detach().requires_grad_(True)
    dt_bias = torch.randn(H * K, device=dev, requires_grad=True)
    for _ in range(3):
        ob, _ = chunk_kda(qb, kb, vb, gb, bb, A_log, dt_bias, True, True, chunk_size=64)
        ob.sum().backward()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        ob, _ = chunk_kda(qb, kb, vb, gb, bb, A_log, dt_bias, True, True, chunk_size=64)
        ob.sum().backward()
    torch.cuda.synchronize()
    dt_s = (time.perf_counter() - t0) / 10
    print(f"Single-layer chunk_kda B={B} T={T2} C=64 bf16 fwd+bwd: {dt_s*1000:.2f} ms ({B*T2/dt_s:,.0f} tok/s)")
    print("ALL OPTIMIZED FLA SHIM TESTS PASSED!")


if __name__ == "__main__":
    main()
