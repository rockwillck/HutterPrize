"""Step G2b verification: is_causal=True AOTriton SDPA parity, GQA vs repeat_interleave, and B=12/16 throughput."""
import os
os.environ["TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"] = "1"
os.environ.setdefault("TFT_GEOMETRY", "poc8m_w2048")
os.environ.setdefault("ZCTX_ARM", "pkd")
os.environ.setdefault("ZCTX_SEED", "20260901")
os.environ.setdefault("PK_LAST_X0ROW", "1")
os.environ.setdefault("PK_REDIRMERGE", "1")
os.environ.setdefault("PK_SLOT_DIM", "16")

import dataclasses, json, sys, time, torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.dirname(HERE)
TRAIN_TF = os.path.join(WORK, "cmix-neif-src", "training", "tf")
for p in (HERE, os.path.join(HERE, "fla_shim"), os.path.join(TRAIN_TF, "tree_upstream"), os.path.join(TRAIN_TF, "tree_overlay"), os.path.join(TRAIN_TF, "2_package"), os.path.join(TRAIN_TF, "3_train"), os.path.join(TRAIN_TF, "3_train", "tree")):
    sys.path.insert(0, p)
os.environ["TFT_TREE"] = os.path.join(TRAIN_TF, "tree_overlay")

import pysrc.attention_function as af
import rx3a


def make_fast_sdpa(orig_fn, use_repeat: bool):
    def fast_sdpa(args: af.AttentionFunctionArguments):
        win_ok = args.window_size is None or args.sequence_length <= int(args.window_size)
        if args.cumulative_sequence_lengths is None and win_ok:
            q = args.queries.transpose(-2, -3)
            k = args.keys.transpose(-2, -3)
            v = args.values.transpose(-2, -3)
            hq, hk = q.size(1), k.size(1)
            if use_repeat and hq != hk:
                rep = hq // hk
                k = k.repeat_interleave(rep, dim=1)
                v = v.repeat_interleave(rep, dim=1)
                gqa = False
            else:
                gqa = (hq != hk)
            return F.scaled_dot_product_attention(
                query=q, key=k, value=v, attn_mask=None,
                scale=args.scale, dropout_p=args.dropout,
                is_causal=True, enable_gqa=gqa,
            ).transpose(-2, -3)
        return orig_fn(args)
    return fast_sdpa


def test_sdpa_variants(dev):
    torch.manual_seed(0)
    B, T, Hq, Hk, D = 12, 2048, 3, 1, 64
    q0 = torch.randn(B, T, Hq, D, device=dev, dtype=torch.bfloat16)
    k0 = torch.randn(B, T, Hk, D, device=dev, dtype=torch.bfloat16)
    v0 = torch.randn(B, T, Hk, D, device=dev, dtype=torch.bfloat16)
    gw = torch.randn_like(q0)
    orig_fn = af.sdpa_attention_function

    # Baseline ref (subset B=4 so it's quick)
    q_ref = q0[:4].clone().detach().requires_grad_(True)
    k_ref = k0[:4].clone().detach().requires_grad_(True)
    v_ref = v0[:4].clone().detach().requires_grad_(True)
    args_ref = af.AttentionFunctionArguments(
        queries=q_ref, keys=k_ref, values=v_ref, cumulative_sequence_lengths=None,
        max_variable_sequence_length=None, window_size=2048, scale=None, dropout=0.0,
        implementation="sdpa", flex_attention_block_mask=None,
    )
    o_ref = orig_fn(args_ref)
    (o_ref * gw[:4]).sum().backward()

    results = {}
    for label, use_repeat in [("enable_gqa", False), ("repeat_kv", True)]:
        fn = make_fast_sdpa(orig_fn, use_repeat)
        q1 = q0[:4].clone().detach().requires_grad_(True)
        k1 = k0[:4].clone().detach().requires_grad_(True)
        v1 = v0[:4].clone().detach().requires_grad_(True)
        args1 = af.AttentionFunctionArguments(
            queries=q1, keys=k1, values=v1, cumulative_sequence_lengths=None,
            max_variable_sequence_length=None, window_size=2048, scale=None, dropout=0.0,
            implementation="sdpa", flex_attention_block_mask=None,
        )
        o1 = fn(args1)
        (o1 * gw[:4]).sum().backward()
        fwd_d = (o1.float() - o_ref.float()).abs().max().item()
        dq_d = (q1.grad.float() - q_ref.grad.float()).abs().max().item()
        dk_d = (k1.grad.float() - k_ref.grad.float()).abs().max().item()
        dv_d = (v1.grad.float() - v_ref.grad.float()).abs().max().item()
        assert all(torch.isfinite(x).all() for x in (o1, q1.grad, k1.grad, v1.grad))

        # Benchmark 4 attention layers at B=12
        qb = q0.clone().detach().requires_grad_(True)
        kb = k0.clone().detach().requires_grad_(True)
        vb = v0.clone().detach().requires_grad_(True)
        ab = af.AttentionFunctionArguments(
            queries=qb, keys=kb, values=vb, cumulative_sequence_lengths=None,
            max_variable_sequence_length=None, window_size=2048, scale=None, dropout=0.0,
            implementation="sdpa", flex_attention_block_mask=None,
        )
        fn(ab).sum().backward(); qb.grad = kb.grad = vb.grad = None
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        for _ in range(4):
            fn(ab).sum().backward(); qb.grad = kb.grad = vb.grad = None
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        vram = torch.cuda.max_memory_allocated() / 1e9
        print(f"[SDPA {label:10s}] fwd_d={fwd_d:.2e} dq={dq_d:.2e} dk={dk_d:.2e} dv={dv_d:.2e} | 4-layer B=12: {dt:.3f}s, peak={vram:.2f} GB", flush=True)
        results[label] = (dt, vram, fwd_d, max(dq_d, dk_d, dv_d))
    return results


def main():
    dev = torch.device("cuda")
    res = test_sdpa_variants(dev)
    best_label = min(res, key=lambda k: (res[k][1], res[k][0]))
    use_repeat = (best_label == "repeat_kv")
    print(f"Selected SDPA fast path: {best_label}", flush=True)
    af.sdpa_attention_function = make_fast_sdpa(af.sdpa_attention_function, use_repeat)

    cfgj = json.load(open(os.path.join(HERE, "cfg_rocm_qat.json")))
    raw, _ = rx3a.build_model(cfgj, "qat", dev, main=False)
    rx3a.load_init(raw, os.path.join(HERE, "roundtrip_out", "strict_fp32.tch"), strict=False, device=dev, main=False)
    rx3a.install_mixed(raw, os.path.join(HERE, "roundtrip_out", "qrow.npz"), main=False)
    raw.train()
    raw.cfg = dataclasses.replace(raw.cfg, gradient_checkpointing=False)
    for b in raw.blocks:
        b.cfg = raw.cfg

    for B in (12, 16):
        xb = torch.randint(0, 208, (B, 2048), device=dev, dtype=torch.int64)
        yb = torch.randint(0, 208, (B, 2048), device=dev, dtype=torch.int64)
        mb = torch.ones((B, 2048), device=dev, dtype=torch.bool)
        pb = torch.full((B, 2048, 208), 1.0 / 208, device=dev, dtype=torch.float16)
        loss = raw(input_tokens=xb, priors=pb, loss_mask=mb, output_tokens=yb, cumulative_sequence_lengths=None, override_window_size=None)
        loss.backward(); raw.zero_grad(set_to_none=True); torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        for _ in range(4):
            loss = raw(input_tokens=xb, priors=pb, loss_mask=mb, output_tokens=yb, cumulative_sequence_lengths=None, override_window_size=None)
            loss.backward(); raw.zero_grad(set_to_none=True); torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / 4.0
        print(f"[FULL TF1 + FAST_SDPA] B={B:2d}: {dt:.3f}s/step => {(B*2048)/dt:,.0f} tok/s | peak={torch.cuda.max_memory_allocated()/1e9:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
