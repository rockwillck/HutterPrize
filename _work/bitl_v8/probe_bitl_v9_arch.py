"""Front C: GPU Architecture Ceiling Probe for BITLSTM v9 on text1 (40M train / 10M held-out val)."""
import lzma
import math
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

BITL_DIR = r"c:\Users\William Choi-Kim\Desktop\Hutter\_work\bitl_v8"
STORE_DIR = r"c:\Users\William Choi-Kim\Desktop\Hutter\_work\pk2_v8\all"
RUNS_DIR = r"c:\Users\William Choi-Kim\Desktop\Hutter\_work\bitl_v8_runs"
sys.path.insert(0, BITL_DIR)
import tb_train_v8 as t  # noqa: E402

F_TR = 30_979_072
T_TR = 70_979_072
F_EV = 70_979_072
T_EV = 80_979_072
TOTAL_TEXT_BITS = (1_053_643_776 - 30_979_072) + (1_703_839_042 - 1_053_643_776)  # ~1.673B text1+text2


def quant_lzma_bytes(model: nn.Module) -> tuple[int, int]:
    """Quantize parameters to fp16 with q3-style 4-bit mantissa truncation and measure lzma-6 size."""
    raw = bytearray()
    n_p = 0
    for p in model.parameters():
        arr = p.detach().float().cpu().numpy().ravel()
        n_p += arr.size
        u = arr.view(np.uint32).astype(np.uint64)
        h = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
        s = 7 - 3  # q3
        h = ((h + (1 << (s - 1)) - 1 + ((h >> s) & 1)) >> s) << s
        raw.extend(h.astype("<u2").tobytes())
    return n_p, len(lzma.compress(bytes(raw), preset=6))


class Arch1L(nn.Module):
    def __init__(self, inw, C=48):
        super().__init__()
        self.inp = nn.Linear(inw, C)
        self.lstm = nn.LSTM(C, C, batch_first=True)
        self.out = nn.Linear(C, 1)

    def forward_hc(self, x, hc=None):
        z = self.inp(x)
        a = z * torch.sigmoid(z)
        h, hc2 = self.lstm(a, hc)
        return self.out(h).squeeze(-1), hc2

    def forward(self, x):
        return self.forward_hc(x, None)[0]


class Arch2LRes(nn.Module):
    def __init__(self, inw, C=48):
        super().__init__()
        self.inp = nn.Linear(inw, C)
        self.l1 = nn.LSTM(C, C, batch_first=True)
        self.ln = nn.LayerNorm(C)
        self.l2 = nn.LSTM(C, C, batch_first=True)
        self.w_g = nn.Linear(C, C * 2)
        self.w_v = nn.Linear(C, C * 2)
        self.w_o = nn.Linear(C * 2, 1)

    def forward_hc(self, x, hc=None):
        hc1 = hc[0] if hc is not None else None
        hc2 = hc[1] if hc is not None else None
        z = self.inp(x)
        a = F.silu(z)
        h1, hc1n = self.l1(a, hc1)
        r1 = self.ln(a + h1)
        h2, hc2n = self.l2(r1, hc2)
        u = r1 + h2
        out = self.w_o(F.silu(self.w_g(u)) * self.w_v(u)).squeeze(-1)
        return out, (hc1n, hc2n)

    def forward(self, x):
        return self.forward_hc(x, None)[0]


class Arch1LBilin(nn.Module):
    def __init__(self, inw, C=96, R=16, dx=55):
        super().__init__()
        self.dx = dx
        self.inp = nn.Linear(inw, C)
        self.lstm = nn.LSTM(C, C, batch_first=True)
        self.out = nn.Linear(C, 1)
        self.ph = nn.Linear(C, R, bias=False)
        self.px = nn.Linear(dx, R, bias=False)
        self.pb = nn.Linear(R, 1, bias=False)

    def forward_hc(self, x, hc=None):
        z = self.inp(x)
        a = F.silu(z)
        h, hc2 = self.lstm(a, hc)
        bil = self.pb(self.ph(h) * self.px(x[:, :, : self.dx]))
        return (self.out(h) + bil).squeeze(-1), hc2

    def forward(self, x):
        return self.forward_hc(x, None)[0]


class Arch1LConv8(nn.Module):
    def __init__(self, inw, C=64, k=8):
        super().__init__()
        self.k = k
        self.dw = nn.Conv1d(inw, inw, kernel_size=k, groups=inw)
        self.inp = nn.Linear(inw * 2, C)
        self.lstm = nn.LSTM(C, C, batch_first=True)
        self.w_g = nn.Linear(C, C * 2)
        self.w_v = nn.Linear(C, C * 2)
        self.w_o = nn.Linear(C * 2, 1)

    def forward_hc(self, x, hc=None):
        # x: [B, W, inw] -> causal conv1d
        # Note: for batched streamed eval with 2048 warmup, boundary zero-pad error affects only first 7 warmup steps
        xc = F.pad(x.transpose(1, 2), (self.k - 1, 0))
        c = self.dw(xc).transpose(1, 2)
        cat = torch.cat([x, F.silu(c)], dim=-1)
        z = F.silu(self.inp(cat))
        h, hc2 = self.lstm(z, hc)
        out = self.w_o(F.silu(self.w_g(h)) * self.w_v(h)).squeeze(-1)
        return out, hc2

    def forward(self, x):
        return self.forward_hc(x, None)[0]


@torch.no_grad()
def eval_10m(model, store, arm, dev):
    model.eval()
    W = 1024
    warmup = 2048
    B_eval = 256
    L = T_EV - F_EV
    seg_len = (L + B_eval - 1) // B_eval
    a_t = torch.tensor([F_EV + k * seg_len for k in range(B_eval) if F_EV + k * seg_len < T_EV], dtype=torch.int64)
    b_t = torch.clamp(a_t + seg_len, max=T_EV)
    run_start = torch.clamp(a_t - warmup, min=F_EV)
    run_start[0] = F_EV
    n_steps = int(((b_t - run_start).max().item() + W - 1) // W)
    a_dev = a_t.to(dev)
    b_dev = b_t.to(dev)
    w_off = torch.arange(W, dtype=torch.int64, device=dev)[None, :]
    hc = None
    sb = sh = 0.0
    nb = 0
    for s in range(n_steps):
        starts = run_start + s * W
        x, tt, bp, bit, ovr, valid = t.make_batch(store, arm, starts, W, F_EV, T_EV, dev, vorbit_reset=(s == 0))
        delta, hc = model.forward_hc(x, hc)
        if isinstance(hc[0], tuple):
            hc = tuple((a.contiguous(), b.contiguous()) for a, b in hc)
        else:
            hc = (hc[0].contiguous(), hc[1].contiguous())
        abs_pos = starts.to(dev)[:, None] + w_off
        ev_valid = valid & (abs_pos >= a_dev[:, None]) & (abs_pos < b_dev[:, None])
        b_, h_, n_ = t.kosten(delta, tt, bp, bit, ovr, ev_valid)
        sb += b_; sh += h_; nb += n_
    assert nb == L, (nb, L)
    return sb / 8.0, sh / 8.0, (sh - sb) / 8.0


def train_and_eval(name, model, store, arm, dev, epochs=8, steps_ep=160, B=256, seq=1024, lr_max=2.5e-3):
    t0 = time.time()
    model = model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr_max, weight_decay=1e-4)
    tot_steps = epochs * steps_ep
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tot_steps, eta_min=1e-4)
    rng = np.random.default_rng(1234)
    best_d = 1e18
    for ep in range(1, epochs + 1):
        model.train()
        for _ in range(steps_ep):
            starts = torch.from_numpy(rng.integers(F_TR, T_TR - seq, size=B, dtype=np.int64))
            x, tt, _bp, bit, ovr, valid = t.make_batch(store, arm, starts, seq, F_TR, T_TR, dev, vorbit_reset=True)
            opt.zero_grad(set_to_none=True)
            delta = model(x)
            d = torch.clamp(delta, -t.CLAMP, t.CLAMP)
            loss_m = F.binary_cross_entropy_with_logits(tt + d, bit, reduction="none")
            mask = valid & (~ovr)
            loss = loss_m[mask].mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        if ep in (4, epochs):
            _, _, dB = eval_10m(model, store, arm, dev)
            if dB < best_d:
                best_d = dB
            print(f"  [{name:18s}] ep {ep}/{epochs} val_10M={dB:+.1f} B ({time.time()-t0:.1f}s)", flush=True)
    n_p, lzb = quant_lzma_bytes(model)
    scale_full = TOTAL_TEXT_BITS / (T_EV - F_EV)
    proj_payload = best_d * scale_full
    # Compare vs Phase 4 48c reference weight cost (~23KB lzma per slot => 46KB * 2 = 92KB across 2 text slots)
    print(f"RESULT {name:18s} | params={n_p:6,} | lzma1slot={lzb:6,} B (2slot*2x={4*lzb:7,} B) | best_val10M={best_d:+9.1f} B | scaled_text={proj_payload:+10.0f} B | net_vs_base={proj_payload + 4*lzb:+10.0f} B | {time.time()-t0:.1f}s", flush=True)


def main():
    torch.backends.cudnn.enabled = False
    dev = torch.device("cuda")
    S = t.StorePK2(STORE_DIR)
    # First evaluate Phase 4 shipped text1_c48_q3_best.nblb on exact 10M held-out span [70979072, 80979072)
    blob = t.blob_read(os.path.join(RUNS_DIR, "text1_c48_q3_best.nblb"))
    arm = t.ArmV8("probe", cells=blob["C"], n1=blob["n1"], nhid=32, use_sse=True)
    ref = t.KopfV8(arm).load_blob(blob).to(dev)
    sb, sh, db_ref = eval_10m(ref, S, arm, dev)
    print(f"REF Phase4 text1_c48_q3 @ val_10M [{F_EV},{T_EV}): base={sb:.1f} B head={sh:.1f} B delta_B={db_ref:+.1f} B", flush=True)

    archs = [
        ("1L_LSTM_c32", Arch1L(arm.inw, C=32)),
        ("1L_LSTM_c48", Arch1L(arm.inw, C=48)),
        ("2L_ResLSTM_c48", Arch2LRes(arm.inw, C=48)),
        ("1L_LSTM_c96_bilin", Arch1LBilin(arm.inw, C=96, R=16)),
        ("1L_LSTM_c64_conv8", Arch1LConv8(arm.inw, C=64, k=8)),
    ]
    for name, mod in archs:
        train_and_eval(name, mod, S, arm, dev)


if __name__ == "__main__":
    main()
