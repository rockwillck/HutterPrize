import os

os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")

import argparse
import ctypes
import io
import lzma
import math
import time
import numpy as np
import torch
import torch.nn.functional as F

from model_gqa import MODEL_CONFIGS, MuonAdamW, OnlineGQATransformer


def build_ste_params(model: torch.nn.Module, qbits: int, group_size: int) -> dict[str, torch.Tensor]:
    """Straight-through estimator (STE) per-group weight fake quantization for 2D weights."""
    qmax = float((1 << (qbits - 1)) - 1)
    qmin = -qmax
    fq = {}
    for name, p in model.named_parameters():
        if p.ndim == 2:
            rows, cols = p.shape
            pad = (group_size - (cols % group_size)) % group_size
            t = p.float()
            t_pad = F.pad(t, (0, pad)) if pad > 0 else t
            g = t_pad.view(rows, -1, group_size)
            with torch.no_grad():
                scales = g.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / qmax
                q = torch.clamp(torch.round(g / scales), qmin, qmax)
                dq = (q * scales).view(rows, -1)[:, :cols].to(p.dtype)
            fq[name] = p + (dq - p).detach()
        else:
            fq[name] = p
    return fq


def quantize_and_measure_lzma(state: dict[str, torch.Tensor], qbits: int = 4, group_size: int = 64):
    """Quantize 2D weights per-group to qbits, compress via LZMA-9, and return (dequant_state, raw_bytes, lzma_bytes)."""
    qmax = (1 << (qbits - 1)) - 1  # 7 for 4-bit, 3 for 3-bit
    qmin = -qmax
    buf = io.BytesIO()
    dequant = {}

    for k, v in state.items():
        t = v.detach().cpu().float()
        if t.ndim == 2:
            rows, cols = t.shape
            pad = (group_size - (cols % group_size)) % group_size
            t_pad = F.pad(t, (0, pad)) if pad > 0 else t
            g = t_pad.view(rows, -1, group_size)
            scales = g.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / float(qmax)
            q = torch.clamp(torch.round(g / scales), qmin, qmax).to(torch.int8)
            dq = (q.float() * scales).view(rows, -1)[:, :cols].to(v.dtype)
            dequant[k] = dq

            q_flat = q.numpy().reshape(-1)
            if qbits == 4:
                u = (q_flat + 8).astype(np.uint8)
                if len(u) % 2 == 1:
                    u = np.append(u, 0)
                packed = ((u[0::2] & 0xF) | ((u[1::2] & 0xF) << 4)).astype(np.uint8)
                buf.write(packed.tobytes())
            elif qbits == 3:
                u = (q_flat + 3).astype(np.uint8)
                buf.write(u.tobytes())
            else:
                buf.write(q_flat.tobytes())
            buf.write(scales.half().numpy().tobytes())
        else:
            dequant[k] = t.to(v.dtype)
            buf.write(t.half().numpy().tobytes())

    raw_bytes = buf.getvalue()
    comp = lzma.compress(raw_bytes, preset=9)
    return dequant, len(raw_bytes), len(comp)


@torch.no_grad()
def eval_model_bpb(model, tokens_np, win_starts, eval_idxs, W, V, device, raw_bpt):
    model.eval()
    tot_nats = 0.0
    tot_tok = 0
    for b0 in range(0, len(eval_idxs), 64):
        idx_s = win_starts[eval_idxs[b0 : b0 + 64]]
        bx = np.stack([tokens_np[s : s + W] for s in idx_s]).astype(np.int64)
        by = np.stack([tokens_np[s + 1 : s + W + 1] for s in idx_s]).astype(np.int64)
        xg = torch.from_numpy(bx).to(device)
        yg = torch.from_numpy(by).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits, _ = model(xg)
        loss = F.cross_entropy(logits.float().reshape(-1, V), yg.reshape(-1), reduction="sum")
        tot_nats += float(loss.item())
        tot_tok += xg.numel()
    return (tot_nats / tot_tok) / math.log(2.0) / raw_bpt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("input_u16")
    p.add_argument("--arch", choices=list(MODEL_CONFIGS.keys()), default="small")
    p.add_argument("--vocab-size", type=int, default=16384)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--lr-muon", type=float, default=0.02)
    p.add_argument("--lr-adam", type=float, default=3e-3)
    p.add_argument("--min-lr-ratio", type=float, default=0.05)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--qat-bits", type=int, default=0)
    p.add_argument("--group-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--raw-bytes", type=int, default=0)
    p.add_argument("--out-ckpt", type=str, required=True)
    args = p.parse_args()

    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tokens_np = np.fromfile(args.input_u16, dtype=np.uint16)
        n_tok = len(tokens_np)
        W = args.seq_len
        B = args.batch
        V = args.vocab_size

        n_win = (n_tok - 1) // W
        total_steps = max(1, int(round((n_win / B) * args.epochs)))

        cfg = MODEL_CONFIGS[args.arch]
        torch.manual_seed(args.seed)
        model = OnlineGQATransformer(vocab_size=V, max_seq=max(W + 16, 1024), **cfg).to(device)
        n_params = sum(p.numel() for p in model.parameters())

        warmup = max(10, min(200, total_steps // 15))
        # Disable internal inv-sqrt decay so we drive an exact warmup + cosine schedule externally
        opt = MuonAdamW(
            model,
            lr_muon=args.lr_muon,
            lr_adam=args.lr_adam,
            betas=(0.9, 0.99),
            weight_decay=args.weight_decay,
            use_muon=True,
            warmup_steps=0,
            decay_tau=0.0,
            min_lr_ratio=1.0,
        )

        print(
            f"Pass-1 Base Train: arch={args.arch} ({n_params/1e6:.2f}M) V={V} W={W} B={B} "
            f"epochs={args.epochs} steps={total_steps:,} warmup={warmup} min_ratio={args.min_lr_ratio} qat_bits={args.qat_bits}",
            flush=True,
        )

        rng = np.random.default_rng(args.seed)
        win_starts = np.arange(n_win, dtype=np.int64) * W
        eval_count = min(n_win, 20 * 64)
        eval_idxs = rng.choice(n_win, size=eval_count, replace=False)

        order = rng.permutation(n_win)
        ptr = 0
        t0 = time.time()
        loss_ema = None
        raw_bpt = (args.raw_bytes / n_tok) if args.raw_bytes > 0 else 3.0
        qat_start = int(0.7 * total_steps)

        for step in range(1, total_steps + 1):
            if step <= warmup:
                mult = step / float(warmup)
            else:
                prog = (step - warmup) / float(max(1, total_steps - warmup))
                mult = args.min_lr_ratio + 0.5 * (1.0 - args.min_lr_ratio) * (1.0 + math.cos(math.pi * prog))
            opt.lr_muon = args.lr_muon * mult
            opt.lr_adam = args.lr_adam * mult

            if ptr + B > len(order):
                order = rng.permutation(n_win)
                ptr = 0
            idx_starts = win_starts[order[ptr : ptr + B]]
            ptr += B

            batch_x = np.stack([tokens_np[s : s + W] for s in idx_starts]).astype(np.int64)
            batch_y = np.stack([tokens_np[s + 1 : s + W + 1] for s in idx_starts]).astype(np.int64)
            x_g = torch.from_numpy(batch_x).to(device, non_blocking=True)
            y_g = torch.from_numpy(batch_y).to(device, non_blocking=True)

            model.train()
            opt.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                if args.qat_bits > 0 and step >= qat_start:
                    fq_params = build_ste_params(model, args.qat_bits, args.group_size)
                    logits, _ = torch.func.functional_call(model, fq_params, (x_g,))
                else:
                    logits, _ = model(x_g)
            loss = F.cross_entropy(logits.float().reshape(-1, V), y_g.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            lv = float(loss.item())
            loss_ema = lv if loss_ema is None else (0.95 * loss_ema + 0.05 * lv)
            if step % max(1, total_steps // 10) == 0 or step == total_steps:
                dt = time.time() - t0
                bpb = loss_ema / math.log(2.0) / raw_bpt
                toks_done = step * B * W
                print(
                    f"  [step {step:5d}/{total_steps:5d} | {dt:6.1f}s ({toks_done/1e3/max(1e-3,dt):6.1f} ktok/s) | lr={mult:.3f}] "
                    f"ema_loss={loss_ema:.3f} approx_bpb={bpb:.3f}",
                    flush=True,
                )

        fp_bpb = eval_model_bpb(model, tokens_np, win_starts, eval_idxs, W, V, device, raw_bpt)
        print(f"Eval (20 batches) FP/BF16: {fp_bpb:.4f} bpb", flush=True)

        orig_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        stem = args.out_ckpt[:-3] if args.out_ckpt.endswith(".pt") else args.out_ckpt
        for qb in (4, 3):
            deq_state, raw_q_bytes, lzma_bytes = quantize_and_measure_lzma(
                orig_state, qbits=qb, group_size=args.group_size
            )
            out_path = f"{stem}_q{qb}.pt"
            torch.save(deq_state, out_path)
            model.load_state_dict({k: v.to(device) for k, v in deq_state.items()})
            q_bpb = eval_model_bpb(model, tokens_np, win_starts, eval_idxs, W, V, device, raw_bpt)
            print(
                f"Quantized q{qb} (g={args.group_size}): raw={raw_q_bytes:,} B -> "
                f"LZMA-9={lzma_bytes:,} B ({lzma_bytes/1e6:.3f} MB, {lzma_bytes*8.0/n_params:.2f} b/param) | "
                f"eval_bpb={q_bpb:.4f} (+{q_bpb - fp_bpb:.4f}) -> {out_path}",
                flush=True,
            )
    finally:
        if os.name == "nt":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__ == "__main__":
    main()
