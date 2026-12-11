#!/usr/bin/env python3
"""tb_train_v8.py: GPU trainer & QFT fine-tuner for upgraded BITLSTM v8 (n1=43, cells=48, kFeatSse, seq=0 or 1024)."""
import argparse
import math
import os
import struct
import time
import warnings
import numpy as np
import torch
import torch.nn.functional as F

INV_T = 1.0 / 12.203
CLAMP = 8.0
F16_ONE = 0x3C00
CANON_KEEP_V8 = [j for j in range(1, 43) if j != 23]  # 41 kept columns


class Rng:
    M = (1 << 64) - 1

    def __init__(self, seed):
        self.s = seed & self.M

    def next(self):
        self.s = (self.s + 0x9E3779B97F4A7C15) & self.M
        z = self.s
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & self.M
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & self.M
        return z ^ (z >> 31)

    def uniform(self, b):
        r = np.float32(self.next() >> 40)
        u = r * np.float32(1.0 / 16777216.0)
        return np.float32((np.float32(2.0) * u - np.float32(1.0)) * np.float32(b))


class ArmV8:
    def __init__(self, name, cells=48, n1=43, nhid=32, use_sse=True, zero_cols=(), zero_hid=False):
        self.name = name
        self.C = int(cells)
        self.n1 = int(n1)
        self.keep = [j for j in range(1, self.n1) if j != 23]
        self.n1keep = len(self.keep)
        self.nsse = 2 if use_sse else 0
        self.nhid = int(nhid)
        self.kPrev = self.n1keep + 12 + self.nsse
        self.kHid = self.kPrev + 1
        self.nin = self.n1keep + 12 + self.nsse + self.nhid
        self.inw = ((self.nin + 1) + 7) & ~7
        zx = [self.keep.index(j) for j in zero_cols if j in self.keep]
        if zero_hid:
            zx += list(range(self.kHid, self.kHid + self.nhid))
        self.zero_x = sorted(set(zx))


def blob_init(arm, seed):
    C, inw, nin = arm.C, arm.inw, arm.nin
    rng = Rng(seed)
    bin_lim = np.float32(1.0) / np.sqrt(np.float32(inw))
    win = np.zeros((C, inw), np.float32)
    binv = np.zeros(C, np.float32)
    for r in range(C):
        for j in range(inw):
            win[r, j] = rng.uniform(bin_lim)
        win[r, nin + 1 :] = 0.0
        binv[r] = rng.uniform(bin_lim)
    hid_lim = np.float32(1.0) / np.sqrt(np.float32(C))
    wih = np.array([rng.uniform(hid_lim) for _ in range(4 * C * C)], np.float32).reshape(4 * C, C)
    whh = np.array([rng.uniform(hid_lim) for _ in range(4 * C * C)], np.float32).reshape(4 * C, C)
    bg = np.array([rng.uniform(hid_lim) for _ in range(4 * C)], np.float32)
    bg[C : 2 * C] += np.float32(1.0)
    if arm.zero_x:
        win[:, arm.zero_x] = 0.0
    return dict(
        C=C, nin=nin, inw=inw, n1=arm.n1,
        win=win, bin=binv, wih=wih, whh=whh, bg=bg,
        wout=np.zeros(C, np.float32), bout=np.zeros(1, np.float32),
    )


def blob_read(path):
    d = open(path, "rb").read()
    assert d[:4] == b"NBLB", path
    ver, C, nin, inw, n1 = struct.unpack_from("<Iiiii", d, 4)
    n = C * inw + C + 8 * C * C + 4 * C + C + 1
    if ver == 1:
        v = np.frombuffer(d, "<f4", n, 24).astype(np.float32)
    elif ver == 2:
        v = (np.frombuffer(d, "<u2", n, 24).astype(np.uint32) << 16).view(np.float32)
    else:
        raise ValueError(f"Unsupported NBLB ver={ver}")
    o = 0
    out = dict(C=C, nin=nin, inw=inw, n1=n1)
    for k, s in (("win", C * inw), ("bin", C), ("wih", 4 * C * C), ("whh", 4 * C * C), ("bg", 4 * C), ("wout", C), ("bout", 1)):
        out[k] = v[o : o + s].copy()
        o += s
    out["win"] = out["win"].reshape(C, inw)
    out["wih"] = out["wih"].reshape(4 * C, C)
    out["whh"] = out["whh"].reshape(4 * C, C)
    return out


def round_bf16_k(w: torch.Tensor, k: int) -> torch.Tensor:
    u = w.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    h = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
    s = 7 - k
    if s > 0:
        h = ((h + (1 << (s - 1)) - 1 + ((h >> s) & 1)) >> s) << s
    h = h & 0xFFFF
    hs = torch.where(h >= 0x8000, h - 0x10000, h)
    return (hs << 16).to(torch.int32).view(torch.float32)


def blob_write(path, b, ver=2, k=7):
    hdr = b"NBLB" + struct.pack("<Iiiii", ver, b["C"], b["nin"], b["inw"], b["n1"])
    v = np.concatenate([np.asarray(b[nm], np.float32).ravel() for nm in ("win", "bin", "wih", "whh", "bg", "wout", "bout")])
    if ver == 1:
        body = v.astype("<f4").tobytes()
    else:
        u = v.view(np.uint32).astype(np.uint64)
        h = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
        s = 7 - k
        if s > 0:
            h = ((h + (1 << (s - 1)) - 1 + ((h >> s) & 1)) >> s) << s
        body = h.astype("<u2").tobytes()
    with open(path, "wb") as f:
        f.write(hdr + body)
    return len(hdr) + len(body)


def widen_blob(in_path, out_path, target_C, ver=2, k=7):
    b = blob_read(in_path)
    C0, inw, nin, n1 = b["C"], b["inw"], b["nin"], b["n1"]
    assert target_C >= C0
    w_ih = np.zeros((4 * target_C, target_C), np.float32)
    w_hh = np.zeros((4 * target_C, target_C), np.float32)
    bg = np.zeros(4 * target_C, np.float32)
    for g in range(4):
        w_ih[g * target_C : g * target_C + C0, :C0] = b["wih"][g * C0 : (g + 1) * C0]
        w_hh[g * target_C : g * target_C + C0, :C0] = b["whh"][g * C0 : (g + 1) * C0]
        bg[g * target_C : g * target_C + C0] = b["bg"][g * C0 : (g + 1) * C0]
    win = np.zeros((target_C, inw), np.float32)
    win[:C0] = b["win"]
    binv = np.zeros(target_C, np.float32)
    binv[:C0] = b["bin"]
    wout = np.zeros(target_C, np.float32)
    wout[:C0] = b["wout"]
    nb = dict(C=target_C, nin=nin, inw=inw, n1=n1, win=win, bin=binv, wih=w_ih, whh=w_hh, bg=bg, wout=wout, bout=b["bout"])
    return blob_write(out_path, nb, ver=ver, k=k)


class StorePK2:
    def __init__(self, d):
        meta = dict(l.split("=", 1) for l in open(os.path.join(d, "meta.txt")).read().split())
        assert meta.get("format") == "pk2", d
        self.r0, self.r1 = int(meta["r0"]), int(meta["r1"])
        self.npk, self.nhid = int(meta["npk"]), int(meta["nhid"])
        self.fcols = [int(c) for c in meta["fcols"].split(",")]
        self.bitcols = [int(c) for c in meta["bitcols"].split(",")]
        self.terncols = [int(c) for c in meta["terncols"].split(",")]
        assert self.fcols == list(range(1, 23)) + [35, 36, 37, 39, 40, 41]
        assert self.bitcols == list(range(24, 34))
        assert self.terncols == [34, 38, 42]
        self.N = self.r1 - self.r0
        Nh = ((self.r1 - 1) >> 3) + 1 - (self.r0 >> 3)
        rec = np.memmap(os.path.join(d, "rec.raw"), np.int16, "r", shape=(self.N, self.npk))
        hid = np.memmap(os.path.join(d, "hid.raw"), np.float16, "r", shape=(Nh, self.nhid))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.rec = torch.from_numpy(rec)
            self.hid = torch.from_numpy(hid)
        self.colmap = list(range(1, 43))


def decode_pk2(R):
    """R int16 [M, 32] -> (keep_cols float32 [M, 41], bpos int64 [M], bp int32 [M], fl int32 [M], m1 float32 [M])."""
    pk = R[:, 1].to(torch.int32) & 0xFFFF
    tz = R[:, 3].to(torch.int32)
    bp = R[:, 0].to(torch.int32) & 0xFFFF
    fl = pk & 3
    m1 = R[:, 2].view(torch.float16).float()
    bpos = ((pk >> 2) & 7).to(torch.int64)
    cols = torch.empty((R.shape[0], 41), dtype=torch.float32, device=R.device)
    cols[:, 0:22] = R[:, 4:26].view(torch.float16).float()                 # 1..22
    for i in range(10):                                                     # 24..33 -> keep 22..31
        cols[:, 22 + i] = ((pk >> (5 + i)) & 1).float()
    cols[:, 32] = ((tz & 3) - 1).float()                                    # 34 -> keep 32
    cols[:, 33:36] = R[:, 26:29].view(torch.float16).float()                # 35, 36, 37 -> keep 33..35
    cols[:, 36] = (((tz >> 2) & 3) - 1).float()                             # 38 -> keep 36
    cols[:, 37:40] = R[:, 29:32].view(torch.float16).float()                # 39, 40, 41 -> keep 37..39
    cols[:, 40] = (((tz >> 4) & 3) - 1).float()                             # 42 -> keep 40
    return cols, bpos, bp, fl, m1


class KopfV8(torch.nn.Module):
    def __init__(self, arm):
        super().__init__()
        C = arm.C
        self.arm = arm
        self.inp = torch.nn.Linear(arm.inw, C)
        self.lstm = torch.nn.LSTM(C, C, batch_first=True)
        self.out = torch.nn.Linear(C, 1)

    def load_blob(self, b):
        a = self.arm
        assert (b["C"], b["nin"], b["inw"]) == (a.C, a.nin, a.inw)
        with torch.no_grad():
            self.inp.weight.copy_(torch.from_numpy(b["win"]))
            self.inp.bias.copy_(torch.from_numpy(b["bin"]))
            self.lstm.weight_ih_l0.copy_(torch.from_numpy(b["wih"]))
            self.lstm.weight_hh_l0.copy_(torch.from_numpy(b["whh"]))
            self.lstm.bias_ih_l0.copy_(torch.from_numpy(b["bg"]))
            self.lstm.bias_hh_l0.zero_()
            self.out.weight.copy_(torch.from_numpy(b["wout"]).view(1, -1))
            self.out.bias.copy_(torch.from_numpy(b["bout"]).view(1))
        return self

    def blob(self):
        a = self.arm
        g = lambda t: t.detach().float().cpu().numpy().copy()
        win = g(self.inp.weight)
        win[:, a.nin + 1 :] = 0.0
        if a.zero_x:
            win[:, a.zero_x] = 0.0
        return dict(
            C=a.C, nin=a.nin, inw=a.inw, n1=a.n1,
            win=win, bin=g(self.inp.bias),
            wih=g(self.lstm.weight_ih_l0), whh=g(self.lstm.weight_hh_l0),
            bg=g(self.lstm.bias_ih_l0) + g(self.lstm.bias_hh_l0),
            wout=g(self.out.weight).ravel(), bout=g(self.out.bias).ravel(),
        )

    def params(self):
        return [
            self.inp.weight, self.inp.bias,
            self.lstm.weight_ih_l0, self.lstm.weight_hh_l0, self.lstm.bias_ih_l0,
            self.out.weight, self.out.bias,
        ]

    def forward_hc(self, x, hc=None):
        z = self.inp(x)
        a = z * torch.sigmoid(z)
        h, hc2 = self.lstm(a, hc)
        return self.out(h).squeeze(-1), hc2

    def forward(self, x):
        return self.forward_hc(x, None)[0]


def make_batch(store: StorePK2, arm: ArmV8, starts_abs: torch.Tensor, W: int, F_start: int, T_end: int, device, vorbit_reset=True):
    """Build exact feature tensor x [B, W, inw] starting at each absolute index in `starts_abs`."""
    B = len(starts_abs)
    pad = 256  # lookback for prev_bit (1) + exact causal 256-bit mean(|sd|)
    offs = torch.arange(-pad, W, dtype=torch.int64)
    abs_idx = starts_abs[:, None] + offs[None, :]  # [B, pad + W]
    valid_ctx = abs_idx >= store.r0
    clamped = abs_idx.clamp(store.r0, store.r1 - 1) - store.r0
    R = store.rec[clamped.reshape(-1)].to(device, non_blocking=True)
    cols_all, bpos_all, bp_all, fl_all, m1_all = decode_pk2(R)
    cols_all = cols_all.view(B, pad + W, 41)
    bpos_all = bpos_all.view(B, pad + W)
    bp_all = bp_all.view(B, pad + W)
    fl_all = fl_all.view(B, pad + W)
    m1_all = m1_all.view(B, pad + W)
    vctx_dev = valid_ctx.to(device)

    p1_all = bp_all.float() / 65536.0
    tt_all = torch.log(p1_all / (1.0 - p1_all))
    abs_sd_all = torch.where(vctx_dev, (tt_all - m1_all).abs(), torch.zeros_like(tt_all))
    bita_all = ((fl_all >> 1) & 1).float()

    rel_pos = (starts_abs[:, None] + torch.arange(W, dtype=torch.int64)[None, :] - F_start).to(device)
    valid = (rel_pos >= 0) & ((starts_abs[:, None] + torch.arange(W, dtype=torch.int64)[None, :]).to(device) < T_end)

    x = torch.zeros((B, W, arm.inw), dtype=torch.float32, device=device)
    n1 = arm.n1keep
    x[:, :, :n1] = cols_all[:, pad:, :]
    x[:, :, n1] = m1_all[:, pad:]
    tt = tt_all[:, pad:]
    tl = tt * INV_T
    x[:, :, n1 + 1] = tl
    x[:, :, n1 + 2] = tl * tl
    x[:, :, n1 + 3] = torch.sign(tt)
    bpos = bpos_all[:, pad:].clamp(0, 7)
    x.scatter_(2, (n1 + 4 + bpos).unsqueeze(-1), 1.0)

    if arm.nsse == 2:
        sd = tt - m1_all[:, pad:]
        x[:, :, n1 + 12] = sd * INV_T
        cs = F.pad(abs_sd_all.double().cumsum(dim=1), (1, 0), value=0.0)
        hi_pos = torch.arange(pad, pad + W, device=device)
        lo_pos = (hi_pos - 256).clamp(min=0)
        sd_sum = (cs[:, hi_pos] - cs[:, lo_pos]).float()
        glob_i = (starts_abs.to(device)[:, None] + torch.arange(W, device=device)[None, :]).clamp(min=1, max=256).float()
        x[:, :, n1 + 13] = (sd_sum / glob_i) * INV_T

    if vorbit_reset:
        prev_ok = (rel_pos - 1) >= 0
    else:
        prev_ok = (starts_abs.to(device)[:, None] + torch.arange(W, device=device)[None, :] - 1) >= store.r0
    x[:, :, arm.kPrev] = torch.where(prev_ok, bita_all[:, pad - 1 : pad - 1 + W], torch.full_like(tt, 0.5))

    if arm.nhid > 0:
        hi = ((starts_abs[:, None] + torch.arange(W, dtype=torch.int64)[None, :]).clamp(store.r0, store.r1 - 1) >> 3) - (store.r0 >> 3)
        Hh = store.hid[hi.reshape(-1)].to(device, non_blocking=True).float().view(B, W, store.nhid)
        x[:, :, arm.kHid : arm.kHid + arm.nhid] = Hh[:, :, : arm.nhid]

    if arm.zero_x:
        x[:, :, arm.zero_x] = 0.0

    bp = bp_all[:, pad:]
    bit = bita_all[:, pad:]
    ovr = (fl_all[:, pad:] & 1).bool()
    return x, tt, bp, bit, ovr, valid


def kosten(delta, tt, bp, bit, ovr, valid):
    d = delta.clamp(-CLAMP, CLAMP)
    pnew = torch.sigmoid(tt + d)
    q = torch.floor(65534.0 * pnew + 1.0).clamp(1, 65535)
    q = torch.where(ovr, bp.to(q.dtype), q)
    pb = bp.double() / 65536.0
    ph = q.double() / 65536.0
    b = bit.bool()
    cb = -torch.log2(torch.where(b, pb, 1.0 - pb))
    ch = -torch.log2(torch.where(b, ph, 1.0 - ph))
    return float(cb[valid].sum()), float(ch[valid].sum()), int(valid.sum())


@torch.no_grad()
def evaluate(model, store, arm, F_start, T_end, seq, device, eval_chunk=131072):
    model.eval()
    sb = sh = 0.0
    nbits = 0
    if seq == 0:
        L = T_end - F_start
        W = 1024
        warmup = 2048
        B_eval = min(1024, max(1, (L + 8191) // 8192))
        seg_len = (L + B_eval - 1) // B_eval
        a_list = []
        b_list = []
        for k in range(B_eval):
            ak = F_start + k * seg_len
            if ak >= T_end:
                break
            a_list.append(ak)
            b_list.append(min(T_end, ak + seg_len))
        a_t = torch.tensor(a_list, dtype=torch.int64)
        b_t = torch.tensor(b_list, dtype=torch.int64)
        run_start = torch.clamp(a_t - warmup, min=F_start)
        run_start[0] = F_start
        n_steps = int(((b_t - run_start).max().item() + W - 1) // W)
        a_dev = a_t.to(device)
        b_dev = b_t.to(device)
        w_off = torch.arange(W, dtype=torch.int64, device=device)[None, :]
        hc = None
        for s in range(n_steps):
            starts = run_start + s * W
            x, tt, bp, bit, ovr, valid = make_batch(
                store, arm, starts, W, F_start, T_end, device, vorbit_reset=(s == 0)
            )
            delta, hc = model.forward_hc(x, hc)
            hc = (hc[0].contiguous(), hc[1].contiguous())
            abs_pos = starts.to(device)[:, None] + w_off
            ev_valid = valid & (abs_pos >= a_dev[:, None]) & (abs_pos < b_dev[:, None])
            b_, h_, n_ = kosten(delta, tt, bp, bit, ovr, ev_valid)
            sb += b_; sh += h_; nbits += n_
        assert nbits == L, f"eval bit count mismatch: {nbits} != {L}"
    else:
        bs = max(1, min(64, max(1, (T_end - F_start + seq - 1) // seq)))
        for s in range(F_start, T_end, seq * bs):
            starts = torch.arange(s, min(T_end, s + seq * bs), seq, dtype=torch.int64)
            x, tt, bp, bit, ovr, valid = make_batch(store, arm, starts, seq, F_start, T_end, device, vorbit_reset=True)
            delta = model(x)
            b_, h_, n_ = kosten(delta, tt, bp, bit, ovr, valid)
            sb += b_; sh += h_; nbits += n_
    return dict(bits=nbits, base_B=sb / 8.0, head_B=sh / 8.0, delta_B=(sh - sb) / 8.0)


class AdamC:
    B1 = float(np.float32(0.9))
    B2 = float(np.float32(0.999))
    EPS = float(np.float32(1e-8))

    def __init__(self, params):
        self.p = params
        self.m = [torch.zeros_like(p) for p in params]
        self.v = [torch.zeros_like(p) for p in params]
        self.b1t = 1.0
        self.b2t = 1.0
        self.n = 0

    def zero_grad(self, set_to_none=True):
        for p in self.p:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()

    @torch.no_grad()
    def step(self, lr, clip=1.0):
        gs = [p.grad for p in self.p]
        ss = sum(float((g.double() ** 2).sum()) for g in gs)
        if not math.isfinite(ss):
            return False
        nrm = math.sqrt(ss)
        sc = float(np.float32(clip / nrm)) if (clip > 0 and nrm > clip) else 1.0
        self.b1t *= self.B1
        self.b2t *= self.B2
        lrt = float(np.float32(lr * math.sqrt(1.0 - self.b2t) / (1.0 - self.b1t)))
        for p, g, m, v in zip(self.p, gs, self.m, self.v):
            if sc != 1.0:
                g = g * sc
            m.mul_(self.B1).add_(g, alpha=1.0 - self.B1)
            v.mul_(self.B2).addcmul_(g, g, value=1.0 - self.B2)
            p.sub_(lrt * m / (v.sqrt() + self.EPS))
        self.n += 1
        return True


def lr_cos(step, total, lr0, lr1):
    v = int(round(lr1 + (lr0 - lr1) * 0.5 * (1.0 + math.cos(math.pi * max(step - 1, 0) / max(total - 1, 1)))))
    return float(np.float32(v / 1_000_000.0))


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "widen":
        n = widen_blob(sys.argv[2], sys.argv[3], int(sys.argv[4]))
        print(f"WIDEN_OK {sys.argv[3]} {n} B")
        return

    ap = argparse.ArgumentParser()
    ap.add_argument("store")
    ap.add_argument("F", type=int)
    ap.add_argument("T", type=int)
    ap.add_argument("out")
    ap.add_argument("--cells", type=int, default=48)
    ap.add_argument("--seq", type=int, default=0, help="0=continuous state carry (TBPTT chunk 1024), >0=reset window")
    ap.add_argument("--chunk", type=int, default=1024)
    ap.add_argument("--sse", action="store_true", default=True)
    ap.add_argument("--no-sse", action="store_false", dest="sse")
    ap.add_argument("--zero-cols", default="")
    ap.add_argument("--zero-hid", action="store_true")
    ap.add_argument("--epochs", type=int, default=64)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr0", type=float, default=3000.0)
    ap.add_argument("--lr1", type=float, default=30.0)
    ap.add_argument("--qft-k", type=int, default=0, help="If >0, straight-through mantissa-bit QFT from --init-blob")
    ap.add_argument("--init-blob", default="")
    ap.add_argument("--seed", type=int, default=1112363057)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--eval-every", type=int, default=16)
    ap.add_argument("--eval-chunk", type=int, default=131072)
    ap.add_argument("--ckpt-every", type=int, default=16)
    ap.add_argument("--blobs", default="16,32,64,96,128,192,256,384,512")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-steps", type=int, default=0, help="Benchmark N steps of epoch 1 and exit")
    a = ap.parse_args()

    dev = a.device
    if str(dev).startswith("cuda") and getattr(torch.version, "hip", None) is not None:
        torch.backends.cudnn.enabled = False
    zc = [int(c) for c in a.zero_cols.split(",") if c != ""]
    arm = ArmV8(f"v8_{a.cells}", cells=a.cells, n1=43, nhid=32, use_sse=a.sse, zero_cols=zc, zero_hid=a.zero_hid)
    store = StorePK2(a.store)
    m = KopfV8(arm).to(dev)
    if a.init_blob:
        m.load_blob(blob_read(a.init_blob))
    else:
        m.load_blob(blob_init(arm, a.seed))
    ps = m.params()
    opt = AdamC(ps)
    L = a.T - a.F

    if a.seq == 0:
        B_eff = max(1, min(a.batch, max(1, L // a.chunk)))
        stream_len = ((L // B_eff) // a.chunk) * a.chunk
        spe = max(1, stream_len // a.chunk)
    else:
        W = a.seq
        nfull = max(1, L // W)
        B_eff = min(a.batch, nfull)
        spe = max(1, nfull // B_eff)
        gen = torch.Generator().manual_seed(a.seed)

    total_steps = max(1, spe * a.epochs)
    step = 0
    start_e = 1
    best_delta = float("inf")
    best_blob = None
    ckpt_path = a.out + ".ckpt.pt"
    blobs_set = set(int(x) for x in a.blobs.split(",") if x)

    if a.resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        m.load_state_dict(ck["model"])
        for t, v in zip(opt.m, ck["adam_m"]):
            t.copy_(v.to(dev))
        for t, v in zip(opt.v, ck["adam_v"]):
            t.copy_(v.to(dev))
        opt.b1t, opt.b2t, opt.n = ck["b1t"], ck["b2t"], ck["n"]
        step = ck["step"]
        start_e = ck["epoch"] + 1
        best_delta = ck["best_delta"]
        best_blob = ck["best_blob"]
        if a.seq != 0 and "gen" in ck:
            gen.set_state(ck["gen"])
        print(f"RESUME {a.out} from epoch {start_e}/{a.epochs} step={step} best_delta={best_delta:+.1f}", flush=True)

    print(
        f"=== {os.path.basename(a.out)} C={arm.C} [F={a.F}, T={a.T}) L={L:,} seq={a.seq} chunk={a.chunk} "
        f"B={B_eff} spe={spe} epochs={a.epochs} lr={a.lr0}->{a.lr1} qft_k={a.qft_k} sse={arm.nsse==2} inw={arm.inw} ===",
        flush=True,
    )

    def save_ckpt(ep):
        ck = dict(
            model=m.state_dict(),
            adam_m=[t.detach().cpu() for t in opt.m],
            adam_v=[t.detach().cpu() for t in opt.v],
            b1t=opt.b1t, b2t=opt.b2t, n=opt.n,
            step=step, epoch=ep, best_delta=best_delta, best_blob=best_blob,
        )
        if a.seq != 0:
            ck["gen"] = gen.get_state()
        torch.save(ck, ckpt_path + ".tmp")
        os.replace(ckpt_path + ".tmp", ckpt_path)

    for e in range(start_e, a.epochs + 1):
        t0 = time.time()
        m.train()
        sb = sh = 0.0
        nb = nskip = 0
        lr = 0.0
        if a.seq == 0:
            hc = None
            stream_starts = torch.arange(B_eff, dtype=torch.int64) * stream_len + a.F
            for s in range(spe):
                step += 1
                lr = lr_cos(step, total_steps, a.lr0, a.lr1)
                starts = stream_starts + s * a.chunk
                x, tt, bp, bit, ovr, valid = make_batch(store, arm, starts, a.chunk, a.F, a.T, dev, vorbit_reset=(s == 0))
                if a.qft_k > 0:
                    saved = [p.detach().clone() for p in ps]
                    with torch.no_grad():
                        for p in ps:
                            p.copy_(round_bf16_k(p.detach(), a.qft_k))
                delta, hc_new = m.forward_hc(x, hc)
                hc = (hc_new[0].detach(), hc_new[1].detach())
                with torch.no_grad():
                    b_, h_, n_ = kosten(delta.detach(), tt, bp, bit, ovr, valid)
                sb += b_; sh += h_; nb += n_
                mask = valid & ~ovr
                nv = int(mask.sum())
                loss = (F.binary_cross_entropy_with_logits(tt + delta, bit, reduction="none") * mask).sum() / max(nv, 1)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if a.qft_k > 0:
                    with torch.no_grad():
                        for p, sv in zip(ps, saved):
                            p.copy_(sv)
                if arm.zero_x and ps[0].grad is not None:
                    ps[0].grad[:, arm.zero_x] = 0.0
                if not opt.step(lr):
                    nskip += 1
                if a.max_steps and (s + 1) >= a.max_steps:
                    if str(dev).startswith("cuda"):
                        torch.cuda.synchronize()
                    dt = time.time() - t0
                    print(f"PROBE {s+1} steps in {dt:.2f}s ({dt/(s+1):.3f}s/step -> {dt/(s+1)*spe/60:.1f} min/ep, train_dB={(sh-sb)/8:+.1f})", flush=True)
                    return
        else:
            perm = torch.randperm(max(1, L // a.seq), generator=gen).tolist()
            for b in range(spe):
                step += 1
                lr = lr_cos(step, total_steps, a.lr0, a.lr1)
                wins = torch.tensor(sorted(perm[b * B_eff : (b + 1) * B_eff]), dtype=torch.int64)
                starts = a.F + wins * a.seq
                x, tt, bp, bit, ovr, valid = make_batch(store, arm, starts, a.seq, a.F, a.T, dev, vorbit_reset=True)
                if a.qft_k > 0:
                    saved = [p.detach().clone() for p in ps]
                    with torch.no_grad():
                        for p in ps:
                            p.copy_(round_bf16_k(p.detach(), a.qft_k))
                delta = m(x)
                with torch.no_grad():
                    b_, h_, n_ = kosten(delta.detach(), tt, bp, bit, ovr, valid)
                sb += b_; sh += h_; nb += n_
                mask = valid & ~ovr
                nv = int(mask.sum())
                loss = (F.binary_cross_entropy_with_logits(tt + delta, bit, reduction="none") * mask).sum() / max(nv, 1)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if a.qft_k > 0:
                    with torch.no_grad():
                        for p, sv in zip(ps, saved):
                            p.copy_(sv)
                if arm.zero_x and ps[0].grad is not None:
                    ps[0].grad[:, arm.zero_x] = 0.0
                if not opt.step(lr):
                    nskip += 1
                if a.max_steps and (b + 1) >= a.max_steps:
                    if str(dev).startswith("cuda"):
                        torch.cuda.synchronize()
                    dt = time.time() - t0
                    print(f"PROBE {b+1} steps in {dt:.2f}s ({dt/(b+1):.3f}s/step -> {dt/(b+1)*spe/60:.1f} min/ep, train_dB={(sh-sb)/8:+.1f})", flush=True)
                    return

        if str(dev).startswith("cuda"):
            torch.cuda.synchronize()
        dt = time.time() - t0
        print(f"epoch {e}/{a.epochs} lr={lr:.6g} {dt:.1f}s skip={nskip} train_dB={(sh-sb)/8:+.1f}", flush=True)

        if e in blobs_set:
            blob_write(f"{a.out}_e{e}.nblb", m.blob(), ver=2, k=(a.qft_k if a.qft_k > 0 else 7))

        if (a.eval_every and e % a.eval_every == 0) or e == a.epochs:
            if a.qft_k > 0:
                saved = [p.detach().clone() for p in ps]
                with torch.no_grad():
                    for p in ps:
                        p.copy_(round_bf16_k(p.detach(), a.qft_k))
            r = evaluate(m, store, arm, a.F, a.T, a.seq, dev, eval_chunk=a.eval_chunk)
            cur_blob = m.blob()
            if a.qft_k > 0:
                with torch.no_grad():
                    for p, sv in zip(ps, saved):
                        p.copy_(sv)
            print(f"[e{e}] bits={r['bits']:,} base_B={r['base_B']:.1f} head_B={r['head_B']:.1f} delta_B={r['delta_B']:+.1f}", flush=True)
            if r["delta_B"] < best_delta:
                best_delta = r["delta_B"]
                best_blob = cur_blob
                blob_write(a.out + "_best.nblb", best_blob, ver=2, k=(a.qft_k if a.qft_k > 0 else 7))
        if (a.ckpt_every and e % a.ckpt_every == 0) or e == a.epochs:
            save_ckpt(e)

    assert best_blob is not None
    blob_write(a.out + "_best.nblb", best_blob, ver=2, k=(a.qft_k if a.qft_k > 0 else 7))
    blob_write(a.out + "_last.nblb", m.blob(), ver=2, k=(a.qft_k if a.qft_k > 0 else 7))
    print(f"TRAIN_OK {a.out}_best.nblb best_delta_B={best_delta:+.1f} C={arm.C} nin={arm.nin} inw={arm.inw} n1={arm.n1}")


if __name__ == "__main__":
    import sys
    main()
