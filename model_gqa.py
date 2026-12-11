import ctypes
import math
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


MODEL_CONFIGS = {
    "tiny": dict(n_layers=4, d_model=256, n_heads=4, n_kv_heads=2, d_ff=768),
    "small": dict(n_layers=6, d_model=384, n_heads=6, n_kv_heads=2, d_ff=1024),
    "med": dict(n_layers=8, d_model=512, n_heads=8, n_kv_heads=2, d_ff=1536),
    "large": dict(n_layers=12, d_model=640, n_heads=10, n_kv_heads=2, d_ff=1792),
}


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return F.rms_norm(x, (x.shape[-1],), weight, eps)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, nh, T, hd], cos/sin: [1, 1, T, hd//2]
    d2 = x.shape[-1] // 2
    x1 = x[..., :d2]
    x2 = x[..., d2:]
    out1 = x1 * cos - x2 * sin
    out2 = x2 * cos + x1 * sin
    return torch.cat((out1, out2), dim=-1)


class GQABlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, d_ff: int, n_layers: int):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        q_dim = n_heads * self.head_dim
        kv_dim = n_kv_heads * self.head_dim

        self.norm1 = nn.Parameter(torch.ones(d_model))
        self.w_qkv = nn.Linear(d_model, q_dim + 2 * kv_dim, bias=False)
        self.q_norm = nn.Parameter(torch.ones(self.head_dim))
        self.k_norm = nn.Parameter(torch.ones(self.head_dim))
        self.w_o = nn.Linear(q_dim, d_model, bias=False)

        self.norm2 = nn.Parameter(torch.ones(d_model))
        self.w_gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

        self.q_dim = q_dim
        self.kv_dim = kv_dim

        # Scaled residual init
        res_std = 0.02 / math.sqrt(2.0 * n_layers)
        nn.init.normal_(self.w_qkv.weight, std=0.02)
        nn.init.normal_(self.w_o.weight, std=res_std)
        nn.init.normal_(self.w_gate_up.weight, std=0.02)
        nn.init.normal_(self.w_down.weight, std=res_std)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = rms_norm(x, self.norm1)
        qkv = self.w_qkv(h)
        q, k, v = qkv.split((self.q_dim, self.kv_dim, self.kv_dim), dim=-1)

        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = rms_norm(q, self.q_norm)
        k = rms_norm(k, self.k_norm)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        attn = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, enable_gqa=(self.n_kv_heads != self.n_heads)
        )
        attn = attn.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.w_o(attn)

        h2 = rms_norm(x, self.norm2)
        gu = self.w_gate_up(h2)
        gate, up = gu.chunk(2, dim=-1)
        x = x + self.w_down(F.silu(gate) * up)
        return x

    def forward_txl(
        self,
        x: torch.Tensor,
        cos_q: torch.Tensor,
        sin_q: torch.Tensor,
        cos_k: torch.Tensor,
        sin_k: torch.Tensor,
        k_mem: torch.Tensor | None,
        v_mem: torch.Tensor | None,
        attn_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, K, D = x.shape
        h = rms_norm(x, self.norm1)
        qkv = self.w_qkv(h)
        q, k, v = qkv.split((self.q_dim, self.kv_dim, self.kv_dim), dim=-1)

        q = rms_norm(q.view(B, K, self.n_heads, self.head_dim).transpose(1, 2), self.q_norm)
        # Store un-rotated k_raw so cached keys keep exact relative RoPE distances across chunks.
        k_raw = rms_norm(k.view(B, K, self.n_kv_heads, self.head_dim).transpose(1, 2), self.k_norm)
        v = v.view(B, K, self.n_kv_heads, self.head_dim).transpose(1, 2)

        k_all_raw = k_raw if k_mem is None else torch.cat((k_mem, k_raw), dim=2)
        v_all = v if v_mem is None else torch.cat((v_mem, v), dim=2)

        q = apply_rope(q, cos_q, sin_q)
        k_all = apply_rope(k_all_raw, cos_k, sin_k)

        rep = self.n_heads // self.n_kv_heads
        if rep > 1:
            k_att = k_all.repeat_interleave(rep, dim=1)
            v_att = v_all.repeat_interleave(rep, dim=1)
        else:
            k_att, v_att = k_all, v_all

        attn = F.scaled_dot_product_attention(q, k_att, v_att, attn_mask=attn_mask)
        attn = attn.transpose(1, 2).contiguous().view(B, K, D)
        x = x + self.w_o(attn)

        h2 = rms_norm(x, self.norm2)
        gu = self.w_gate_up(h2)
        gate, up = gu.chunk(2, dim=-1)
        x = x + self.w_down(F.silu(gate) * up)
        return x, k_all_raw, v_all

    def forward_kv(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        start_pos: int,
    ) -> torch.Tensor:
        B, T, D = x.shape
        h = rms_norm(x, self.norm1)
        qkv = self.w_qkv(h)
        q, k, v = qkv.split((self.q_dim, self.kv_dim, self.kv_dim), dim=-1)

        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = rms_norm(q, self.q_norm)
        k = rms_norm(k, self.k_norm)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        k_cache[:, :, start_pos : start_pos + T, :] = k
        v_cache[:, :, start_pos : start_pos + T, :] = v
        k_view = k_cache[:, :, : start_pos + T, :]
        v_view = v_cache[:, :, : start_pos + T, :]

        attn = F.scaled_dot_product_attention(
            q, k_view, v_view, is_causal=(T > 1), enable_gqa=(self.n_kv_heads != self.n_heads)
        )
        attn = attn.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.w_o(attn)

        h2 = rms_norm(x, self.norm2)
        gu = self.w_gate_up(h2)
        gate, up = gu.chunk(2, dim=-1)
        x = x + self.w_down(F.silu(gate) * up)
        return x

    def forward_txl(
        self,
        x: torch.Tensor,
        cos_q: torch.Tensor,
        sin_q: torch.Tensor,
        cos_k: torch.Tensor,
        sin_k: torch.Tensor,
        k_mem: torch.Tensor | None,
        v_mem: torch.Tensor | None,
        attn_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, K, D = x.shape
        h = rms_norm(x, self.norm1)
        qkv = self.w_qkv(h)
        q, k, v = qkv.split((self.q_dim, self.kv_dim, self.kv_dim), dim=-1)

        q = rms_norm(q.view(B, K, self.n_heads, self.head_dim).transpose(1, 2), self.q_norm)
        # Store un-rotated k_raw so cached keys keep exact relative RoPE distances across chunks.
        k_raw = rms_norm(k.view(B, K, self.n_kv_heads, self.head_dim).transpose(1, 2), self.k_norm)
        v = v.view(B, K, self.n_kv_heads, self.head_dim).transpose(1, 2)

        k_all_raw = k_raw if k_mem is None else torch.cat((k_mem, k_raw), dim=2)
        v_all = v if v_mem is None else torch.cat((v_mem, v), dim=2)

        q = apply_rope(q, cos_q, sin_q)
        k_all = apply_rope(k_all_raw, cos_k, sin_k)

        rep = self.n_heads // self.n_kv_heads
        if rep > 1:
            k_att = k_all.repeat_interleave(rep, dim=1)
            v_att = v_all.repeat_interleave(rep, dim=1)
        else:
            k_att, v_att = k_all, v_all

        attn = F.scaled_dot_product_attention(q, k_att, v_att, attn_mask=attn_mask)
        attn = attn.transpose(1, 2).contiguous().view(B, K, D)
        x = x + self.w_o(attn)

        h2 = rms_norm(x, self.norm2)
        gu = self.w_gate_up(h2)
        gate, up = gu.chunk(2, dim=-1)
        x = x + self.w_down(F.silu(gate) * up)
        return x, k_all_raw, v_all


class OnlineGQATransformer(nn.Module):
    def __init__(
        self,
        vocab_size: int = 16384,
        n_layers: int = 6,
        d_model: int = 384,
        n_heads: int = 6,
        n_kv_heads: int = 2,
        d_ff: int = 1024,
        max_seq: int = 2048,
        rope_base: float = 10000.0,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.n_layers = n_layers
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads

        self.emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.emb.weight, std=0.02)

        self.blocks = nn.ModuleList(
            [GQABlock(d_model, n_heads, n_kv_heads, d_ff, n_layers) for _ in range(n_layers)]
        )
        self.norm_f = nn.Parameter(torch.ones(d_model))

        inv_freq = 1.0 / (rope_base ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))
        t = torch.arange(max_seq, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        self.register_buffer("cos_buf", freqs.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin_buf", freqs.sin()[None, None, :, :], persistent=False)

    def forward(self, idx: torch.Tensor, last_k: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        B, T = idx.shape
        x = self.emb(idx)
        cos = self.cos_buf[:, :, :T, :].to(dtype=x.dtype)
        sin = self.sin_buf[:, :, :T, :].to(dtype=x.dtype)
        for blk in self.blocks:
            x = blk(x, cos, sin)
        h = rms_norm(x, self.norm_f)
        if last_k is not None:
            h = h[:, -last_k:, :]
        logits = F.linear(h, self.emb.weight)
        return logits, h

    def alloc_kv_cache(self, batch_size: int, max_len: int, device: torch.device, dtype: torch.dtype):
        shape = (batch_size, self.n_kv_heads, max_len, self.head_dim)
        return [
            (torch.empty(shape, device=device, dtype=dtype), torch.empty(shape, device=device, dtype=dtype))
            for _ in range(self.n_layers)
        ]

    def forward_kv(
        self, idx: torch.Tensor, kv_cache, start_pos: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, T = idx.shape
        x = self.emb(idx)
        cos = self.cos_buf[:, :, start_pos : start_pos + T, :].to(dtype=x.dtype)
        sin = self.sin_buf[:, :, start_pos : start_pos + T, :].to(dtype=x.dtype)
        for li, blk in enumerate(self.blocks):
            k_c, v_c = kv_cache[li]
            x = blk.forward_kv(x, cos, sin, k_c, v_c, start_pos)
        h = rms_norm(x, self.norm_f)
        logits = F.linear(h, self.emb.weight)
        return logits, h

    def alloc_txl_mem(self) -> list[tuple[torch.Tensor | None, torch.Tensor | None]]:
        return [(None, None) for _ in range(self.n_layers)]

    def forward_txl(
        self,
        idx: torch.Tensor,
        mem_kv: list[tuple[torch.Tensor | None, torch.Tensor | None]],
        max_mem: int,
        attn_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        _, K = idx.shape
        M = 0 if mem_kv[0][0] is None else mem_kv[0][0].size(2)
        L = M + K
        if attn_mask is None:
            attn_mask = torch.ones(K, L, device=idx.device, dtype=torch.bool).tril(diagonal=M)

        x = self.emb(idx)
        cos_q = self.cos_buf[:, :, M:L, :].to(dtype=x.dtype)
        sin_q = self.sin_buf[:, :, M:L, :].to(dtype=x.dtype)
        cos_k = self.cos_buf[:, :, :L, :].to(dtype=x.dtype)
        sin_k = self.sin_buf[:, :, :L, :].to(dtype=x.dtype)

        new_mem: list[tuple[torch.Tensor, torch.Tensor]] = []
        for li, blk in enumerate(self.blocks):
            k_m, v_m = mem_kv[li]
            x, k_all, v_all = blk.forward_txl(x, cos_q, sin_q, cos_k, sin_k, k_m, v_m, attn_mask)
            new_mem.append((k_all[:, :, -max_mem:].detach(), v_all[:, :, -max_mem:].detach()))
        h = rms_norm(x, self.norm_f)
        logits = F.linear(h, self.emb.weight)
        return logits, h, new_mem


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    if G.size(0) > G.size(1):
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if G.size(0) > G.size(1):
        X = X.T
    return X


class MuonAdamW:
    """Hybrid optimizer: Muon on 2D hidden Transformer matrices, AdamW on embeddings & norms, with LR warmup+decay."""

    def __init__(
        self,
        model: nn.Module,
        lr_muon: float = 0.015,
        lr_adam: float = 3e-3,
        momentum: float = 0.95,
        betas: tuple[float, float] = (0.9, 0.99),
        weight_decay: float = 0.01,
        use_muon: bool = True,
        warmup_steps: int = 100,
        decay_tau: float = 400.0,
        min_lr_ratio: float = 0.15,
    ):
        self.muon_params = []
        adam_decay_params = []
        adam_nodecay_params = []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if use_muon and p.ndim == 2 and "emb" not in name:
                self.muon_params.append(p)
            elif p.ndim == 2 and "emb" not in name:
                adam_decay_params.append(p)
            else:
                adam_nodecay_params.append(p)

        self.lr_muon = lr_muon
        self.lr_adam = lr_adam
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.warmup_steps = warmup_steps
        self.decay_tau = decay_tau
        self.min_lr_ratio = min_lr_ratio
        self.step_num = 0

        self.muon_bufs = [torch.zeros_like(p) for p in self.muon_params]
        param_groups = []
        if adam_decay_params:
            param_groups.append({"params": adam_decay_params, "lr": lr_adam, "weight_decay": weight_decay})
        if adam_nodecay_params:
            param_groups.append({"params": adam_nodecay_params, "lr": lr_adam, "weight_decay": 0.0})
        self.adamw = torch.optim.AdamW(param_groups, lr=lr_adam, betas=betas)

    def _lr_scale(self) -> float:
        if self.warmup_steps > 0 and self.step_num <= self.warmup_steps:
            return self.step_num / float(self.warmup_steps)
        if self.decay_tau <= 0.0:
            return 1.0
        t = max(0, self.step_num - max(0, self.warmup_steps))
        return max(self.min_lr_ratio, 1.0 / math.sqrt(1.0 + t / self.decay_tau))

    @torch.no_grad()
    def step(self):
        self.step_num += 1
        lr_scale = self._lr_scale()
        for pg in self.adamw.param_groups:
            pg["lr"] = self.lr_adam * lr_scale
        self.adamw.step()
        step_muon = self.lr_muon * lr_scale
        for p, buf in zip(self.muon_params, self.muon_bufs):
            if p.grad is None:
                continue
            g = p.grad
            buf.mul_(self.momentum).add_(g)
            # Nesterov momentum
            g_nes = g.add(buf, alpha=self.momentum)
            orth = zeropower_via_newtonschulz5(g_nes, steps=5)
            dim_scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
            if self.weight_decay > 0.0:
                p.mul_(1.0 - step_muon * self.weight_decay)
            p.add_(orth.to(p.dtype), alpha=-step_muon * dim_scale)

    def zero_grad(self):
        self.adamw.zero_grad(set_to_none=True)
        for p in self.muon_params:
            p.grad = None


class GPUSemCache:
    """Causal Semantic Retrieval Cache (SEMCACHE) on GPU."""

    def __init__(
        self,
        d_model: int,
        d_key: int = 64,
        capacity: int = 32768,
        topk: int = 8,
        device: torch.device = torch.device("cuda"),
        seed: int = 42,
        deterministic_topk: bool = False,
    ):
        self.d_key = d_key
        self.capacity = capacity
        self.topk = topk
        self.device = device
        self.deterministic_topk = deterministic_topk

        g = torch.Generator(device="cpu").manual_seed(seed)
        proj = torch.randn(d_model, d_key, generator=g)
        q, _ = torch.linalg.qr(proj, mode="reduced")
        self.proj = q.to(device=device, dtype=torch.float16)

        self.keys = torch.zeros(capacity, d_key, device=device, dtype=torch.float16)
        self.vals = torch.zeros(capacity, device=device, dtype=torch.int64)
        self.idx_arange = torch.arange(capacity, device=device, dtype=torch.int64)
        self.write_ptr = 0
        self.valid_len = 0

    @torch.no_grad()
    def query_topk(
        self,
        hidden: torch.Tensor,  # [B, K, d_model]
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if self.valid_len < self.topk:
            return None, None

        B, K, D = hidden.shape
        N = B * K
        q = hidden.reshape(N, D).to(torch.float16) @ self.proj
        q = F.normalize(q.float(), dim=-1).to(torch.float16)

        k_mat = self.keys[: self.valid_len]
        v_vec = self.vals[: self.valid_len]
        idx_vec = self.idx_arange[: self.valid_len]

        # Sub-batch matmul to bound VRAM under ~256 MB
        sub = 1024
        top_sims = torch.empty(N, self.topk, device=self.device, dtype=torch.float32)
        top_idxs = torch.empty(N, self.topk, device=self.device, dtype=torch.int64)
        for s in range(0, N, sub):
            e = min(N, s + sub)
            sim_f = (q[s:e] @ k_mat.T).float()
            if self.deterministic_topk:
                key = (sim_f * 16384.0).to(torch.int64) * self.capacity + idx_vec
                _, ti = torch.topk(key, self.topk, dim=-1)
                ts = sim_f.gather(1, ti)
            else:
                ts, ti = torch.topk(sim_f, self.topk, dim=-1)
            top_sims[s:e] = ts
            top_idxs[s:e] = ti

        return v_vec[top_idxs], top_sims  # [N, topk], [N, topk]

    @torch.no_grad()
    def query_and_mix(
        self,
        hidden: torch.Tensor,       # [B, K, d_model]
        probs: torch.Tensor,        # [B, K, V] float32
        alpha: float = 0.15,
        inv_temp: float = 16.0,
        sim_thresh: float = 0.55,
    ) -> tuple[torch.Tensor, float]:
        if alpha <= 0.0:
            return probs, 0.0
        top_toks, top_sims = self.query_topk(hidden)
        if top_toks is None or top_sims is None:
            return probs, 0.0

        B, K, _ = hidden.shape
        N = B * K
        max_sim = top_sims[:, :1]   # [N, 1]
        gate = alpha * torch.sigmoid((max_sim - sim_thresh) * 12.0)  # [N, 1]
        w = F.softmax(top_sims * inv_temp, dim=-1) * gate  # [N, topk]

        probs_flat = probs.reshape(N, -1).clone()
        probs_flat.mul_(1.0 - gate)
        probs_flat.scatter_add_(1, top_toks, w)
        return probs_flat.reshape(B, K, -1), float(gate.mean().item())

    @torch.no_grad()
    def update(self, hidden: torch.Tensor, targets: torch.Tensor, valid_mask: torch.Tensor | None = None):
        B, K, D = hidden.shape
        N = B * K
        k_flat = hidden.reshape(N, D)
        t_flat = targets.reshape(N)
        if valid_mask is not None:
            vm = valid_mask.reshape(N)
            if not torch.any(vm):
                return
            k_flat = k_flat[vm]
            t_flat = t_flat[vm]
            N = k_flat.size(0)

        k_new = k_flat.to(torch.float16) @ self.proj
        k_new = F.normalize(k_new.float(), dim=-1).to(torch.float16)
        t_new = t_flat.to(torch.int64)

        if N >= self.capacity:
            k_new = k_new[-self.capacity :]
            t_new = t_new[-self.capacity :]
            N = self.capacity

        end = self.write_ptr + N
        if end <= self.capacity:
            self.keys[self.write_ptr : end] = k_new
            self.vals[self.write_ptr : end] = t_new
        else:
            first = self.capacity - self.write_ptr
            self.keys[self.write_ptr :] = k_new[:first]
            self.vals[self.write_ptr :] = t_new[:first]
            rem = N - first
            self.keys[:rem] = k_new[first:]
            self.vals[:rem] = t_new[first:]

        self.write_ptr = (self.write_ptr + N) % self.capacity
        self.valid_len = min(self.capacity, self.valid_len + N)


class PerStreamSemCache:
    """Per-stream long-range Semantic Retrieval Cache (SEMCACHE) via batched matmul."""

    def __init__(
        self,
        d_model: int,
        B: int,
        d_key: int = 64,
        cap_per_stream: int = 16384,
        topk: int = 8,
        device: torch.device = torch.device("cuda"),
        seed: int = 42,
        deterministic_topk: bool = False,
    ):
        self.B = B
        self.d_key = d_key
        self.capacity = cap_per_stream
        self.topk = topk
        self.device = device
        self.deterministic_topk = deterministic_topk

        g = torch.Generator(device="cpu").manual_seed(seed)
        proj = torch.randn(d_model, d_key, generator=g)
        q, _ = torch.linalg.qr(proj, mode="reduced")
        self.proj = q.to(device=device, dtype=torch.float16)

        self.keys = torch.zeros(B, cap_per_stream, d_key, device=device, dtype=torch.float16)
        self.vals = torch.zeros(B, cap_per_stream, device=device, dtype=torch.int64)
        self.slot_valid = torch.zeros(B, cap_per_stream, device=device, dtype=torch.bool)
        self.idx_arange = torch.arange(cap_per_stream, device=device, dtype=torch.int64).view(1, 1, cap_per_stream)
        self.write_ptr = 0
        self.valid_len = 0

    @torch.no_grad()
    def query_topk(
        self,
        hidden: torch.Tensor,  # [B, K, d_model]
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if self.valid_len < self.topk:
            return None, None

        B, K, D = hidden.shape
        q = (hidden.to(torch.float16) @ self.proj)  # [B, K, d_key]
        q = F.normalize(q.float(), dim=-1).to(torch.float16)

        k_mat = self.keys[:, : self.valid_len]      # [B, L, d_key]
        v_mat = self.vals[:, : self.valid_len]      # [B, L]
        sv = self.slot_valid[:, : self.valid_len]   # [B, L]

        sim_f = torch.bmm(q, k_mat.transpose(1, 2)).float()  # [B, K, L]
        sim_f.masked_fill_(~sv.unsqueeze(1), -1e4)

        if self.deterministic_topk:
            key = (sim_f * 16384.0).to(torch.int64) * self.capacity + self.idx_arange[:, :, : self.valid_len]
            _, ti = torch.topk(key, self.topk, dim=-1)
            ts = sim_f.gather(2, ti)
        else:
            ts, ti = torch.topk(sim_f, self.topk, dim=-1)

        top_toks = v_mat.unsqueeze(1).expand(B, K, -1).gather(2, ti)
        return top_toks.reshape(B * K, self.topk), ts.reshape(B * K, self.topk)

    @torch.no_grad()
    def update(self, hidden: torch.Tensor, targets: torch.Tensor, valid_mask: torch.Tensor | None = None):
        B, K, D = hidden.shape
        k_new = hidden.to(torch.float16) @ self.proj
        k_new = F.normalize(k_new.float(), dim=-1).to(torch.float16)
        t_new = targets.to(torch.int64)
        v_new = valid_mask.bool() if valid_mask is not None else torch.ones((B, K), device=self.device, dtype=torch.bool)

        if K >= self.capacity:
            k_new = k_new[:, -self.capacity :]
            t_new = t_new[:, -self.capacity :]
            v_new = v_new[:, -self.capacity :]
            K = self.capacity

        end = self.write_ptr + K
        if end <= self.capacity:
            self.keys[:, self.write_ptr : end] = k_new
            self.vals[:, self.write_ptr : end] = t_new
            self.slot_valid[:, self.write_ptr : end] = v_new
        else:
            first = self.capacity - self.write_ptr
            self.keys[:, self.write_ptr :] = k_new[:, :first]
            self.vals[:, self.write_ptr :] = t_new[:, :first]
            self.slot_valid[:, self.write_ptr :] = v_new[:, :first]
            rem = K - first
            self.keys[:, :rem] = k_new[:, first:]
            self.vals[:, :rem] = t_new[:, first:]
            self.slot_valid[:, :rem] = v_new[:, first:]

        self.write_ptr = (self.write_ptr + K) % self.capacity
        self.valid_len = min(self.capacity, self.valid_len + K)


class PerStreamFastHead(nn.Module):
    """Per-stream low-rank fast-weight residual LM head for zero-drift Pass-2 online adaptation."""

    def __init__(
        self,
        B: int,
        d_model: int,
        vocab_size: int,
        rank: int = 16,
        lr: float = 0.03,
        decay: float = 0.99,
        device: torch.device = torch.device("cuda"),
        seed: int = 77,
    ):
        super().__init__()
        self.B = B
        self.V = vocab_size
        self.decay = decay

        g = torch.Generator(device="cpu").manual_seed(seed)
        u_init = torch.randn(B, d_model, rank, generator=g, dtype=torch.float32) * 0.02
        self.U = nn.Parameter(u_init.to(device))
        self.V_mat = nn.Parameter(torch.zeros(B, rank, vocab_size, device=device, dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros(B, vocab_size, device=device, dtype=torch.float32))
        self.opt = torch.optim.Adam(self.parameters(), lr=lr)

    def predict_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        h = hidden.float()
        return torch.bmm(torch.bmm(h, self.U), self.V_mat) + self.bias.unsqueeze(1)

    def update(
        self,
        hidden: torch.Tensor,       # [B, K, D] detached
        base_logits: torch.Tensor,  # [B, K, V] detached float32
        targets: torch.Tensor,      # [B, K] int64
        valid_mask: torch.Tensor,   # [B, K] bool
    ):
        if not torch.any(valid_mask):
            return
        if self.decay < 1.0:
            with torch.no_grad():
                self.V_mat.mul_(self.decay)
                self.bias.mul_(self.decay)

        self.opt.zero_grad(set_to_none=True)
        res = self.predict_logits(hidden.detach())
        train_targets = torch.where(valid_mask, targets, torch.full_like(targets, -100))
        loss = F.cross_entropy((base_logits.detach() + res).reshape(-1, self.V), train_targets.reshape(-1), ignore_index=-100)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
        self.opt.step()


class OnlineTokenMatchCache:
    """Fast causal per-stream 2-gram longest-match copy + article recency predictor (CPU NumPy)."""

    def __init__(self, B: int, vocab_size: int = 16384, hash_bits: int = 17):
        self.B = B
        self.V = vocab_size
        self.mh_mask = (1 << hash_bits) - 1
        self.match_head = np.full((B, 1 << hash_bits), -1, dtype=np.int32)
        self.history = [np.empty(0, dtype=np.uint16) for _ in range(B)]
        self.hist_chunks = [[] for _ in range(B)]
        self.match_pos = np.zeros(B, dtype=np.int32)
        self.match_len = np.zeros(B, dtype=np.int32)
        self.prev1 = np.ones(B, dtype=np.uint32)
        self.prev2 = np.ones(B, dtype=np.uint32)
        # Per-stream history flat ring buffer (up to 524,288 tokens/stream = 64 MB total)
        self.ring_cap = 1 << 19
        self.ring = np.zeros((B, self.ring_cap), dtype=np.uint16)
        self.pos = np.zeros(B, dtype=np.int32)

        self.b_idx = np.arange(B)

    def predict_step(self, match_weight: float = 0.25) -> tuple[np.ndarray, np.ndarray]:
        B = self.B
        pred_toks = np.zeros(B, dtype=np.int64)
        pred_gates = np.zeros(B, dtype=np.float32)
        if match_weight <= 0.0:
            return pred_toks, pred_gates
        active = self.match_len >= 2
        if np.any(active):
            ab = self.b_idx[active]
            mpos = self.match_pos[ab] & (self.ring_cap - 1)
            pred_toks[ab] = self.ring[ab, mpos]
            ml = np.minimum(self.match_len[ab] - 2, 6).astype(np.float32)
            pred_gates[ab] = match_weight * (0.35 + 0.10 * ml)
        return pred_toks, pred_gates

    def update_step(self, tok_u16: np.ndarray, valid_b: np.ndarray | None = None):
        tok = tok_u16.astype(np.uint32)
        p = self.pos
        b_idx = self.b_idx
        act = valid_b.astype(bool) if valid_b is not None else np.ones(self.B, dtype=bool)
        if not np.any(act):
            return

        need_hash = act & (p >= 2)
        if np.any(need_hash):
            hb = b_idx[need_hash]
            v = ((self.prev2[hb] << 16) | self.prev1[hb]).astype(np.uint32)
            v ^= v >> 16
            v = (v * np.uint32(0x7FEB352D)) & np.uint32(0xFFFFFFFF)
            v ^= v >> 15
            v = (v * np.uint32(0x846CA68B)) & np.uint32(0xFFFFFFFF)
            v ^= v >> 16
            mh = v & self.mh_mask

            cand = self.match_head[hb, mh]
            self.match_head[hb, mh] = p[hb]

            has_m = self.match_len[hb] > 0
            if np.any(has_m):
                mb = hb[has_m]
                mp = self.match_pos[mb] & (self.ring_cap - 1)
                hit = self.ring[mb, mp] == tok[mb]
                self.match_pos[mb[hit]] += 1
                self.match_len[mb[hit]] += 1
                self.match_len[mb[~hit]] = 0

            need_m = (self.match_len[hb] == 0) & (cand >= 2) & ((p[hb] - cand) < (self.ring_cap - 4))
            if np.any(need_m):
                nb = hb[need_m]
                cp = cand[need_m]
                c1 = self.ring[nb, (cp - 1) & (self.ring_cap - 1)] == self.prev1[nb]
                c2 = self.ring[nb, (cp - 2) & (self.ring_cap - 1)] == self.prev2[nb]
                c3 = self.ring[nb, cp & (self.ring_cap - 1)] == tok[nb]
                good = c1 & c2 & c3
                gb = nb[good]
                self.match_pos[gb] = cp[good] + 1
                self.match_len[gb] = 3

        ab = b_idx[act]
        self.ring[ab, p[ab] & (self.ring_cap - 1)] = tok[ab].astype(np.uint16)
        self.pos[ab] += 1
        self.prev2[ab] = self.prev1[ab]
        self.prev1[ab] = tok[ab]

    def predict_and_update_chunk(
        self,
        targets_bk: np.ndarray,  # [B, K] uint16
        probs: torch.Tensor,     # [B, K, V] float32 on GPU
        match_weight: float = 0.25,
        valid_bk: np.ndarray | None = None,
    ) -> tuple[torch.Tensor, float]:
        if match_weight <= 0.0:
            return probs, 0.0
        B, K = targets_bk.shape
        pred_toks = np.zeros((B, K), dtype=np.int64)
        pred_gates = np.zeros((B, K), dtype=np.float32)

        for s in range(K):
            pt, pg = self.predict_step(match_weight)
            pred_toks[:, s] = pt
            pred_gates[:, s] = pg
            self.update_step(targets_bk[:, s], None if valid_bk is None else valid_bk[:, s])

        gates_t = torch.from_numpy(pred_gates).to(device=probs.device).unsqueeze(-1)
        toks_t = torch.from_numpy(pred_toks).to(device=probs.device).unsqueeze(-1)
        out = probs * (1.0 - gates_t)
        out.scatter_add_(2, toks_t, gates_t)
        return out, float((pred_gates > 0).mean())


class P3CtxWrapper:
    """Ctypes wrapper around p3_ctx.dll (Cross-stream Match Cache + Multi-order PPM)."""

    def __init__(self, B: int, vocab_size: int = 16384, max_cand: int = 8, dll_path: str = "./p3_ctx.dll"):
        self.B = B
        self.V = vocab_size
        self.C = max_cand
        lib = ctypes.CDLL(os.path.abspath(dll_path))
        self._u16p = ctypes.POINTER(ctypes.c_uint16)
        self._u8p = ctypes.POINTER(ctypes.c_uint8)
        self._i32p = ctypes.POINTER(ctypes.c_int32)
        self._f32p = ctypes.POINTER(ctypes.c_float)

        lib.p3ctx_create.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32]
        lib.p3ctx_create.restype = ctypes.c_void_p
        lib.p3ctx_destroy.argtypes = [ctypes.c_void_p]
        lib.p3ctx_step_chunk.argtypes = [
            ctypes.c_void_p, self._u16p, self._u8p, ctypes.c_uint32,
            self._i32p, self._f32p, self._i32p, self._f32p, self._f32p,
        ]
        lib.p3ctx_predict_step.argtypes = [
            ctypes.c_void_p, self._i32p, self._f32p, self._i32p, self._f32p, self._f32p,
        ]
        lib.p3ctx_update_step.argtypes = [ctypes.c_void_p, self._u16p, self._u8p]

        self.lib = lib
        self.handle = lib.p3ctx_create(B, vocab_size, max_cand)
        if not self.handle:
            raise RuntimeError("p3ctx_create failed")

        # Reusable step buffers for decode
        self._s_mt = np.empty(B, dtype=np.int32)
        self._s_mf = np.empty(B, dtype=np.float32)
        self._s_ct = np.empty((B, max_cand), dtype=np.int32)
        self._s_cp = np.empty((B, max_cand), dtype=np.float32)
        self._s_ft = np.empty((B, 8), dtype=np.float32)

    def step_chunk(self, toks_bk: np.ndarray, valid_bk: np.ndarray):
        B, cur_k = toks_bk.shape
        tb = np.ascontiguousarray(toks_bk, dtype=np.uint16)
        vb = np.ascontiguousarray(valid_bk, dtype=np.uint8)
        mt = np.empty((B, cur_k), dtype=np.int32)
        mf = np.empty((B, cur_k), dtype=np.float32)
        ct = np.empty((B, cur_k, self.C), dtype=np.int32)
        cp = np.empty((B, cur_k, self.C), dtype=np.float32)
        ft = np.empty((B, cur_k, 8), dtype=np.float32)
        self.lib.p3ctx_step_chunk(
            self.handle,
            tb.ctypes.data_as(self._u16p),
            vb.ctypes.data_as(self._u8p),
            cur_k,
            mt.ctypes.data_as(self._i32p),
            mf.ctypes.data_as(self._f32p),
            ct.ctypes.data_as(self._i32p),
            cp.ctypes.data_as(self._f32p),
            ft.ctypes.data_as(self._f32p),
        )
        return mt, ct, cp, ft

    def predict_step(self):
        self.lib.p3ctx_predict_step(
            self.handle,
            self._s_mt.ctypes.data_as(self._i32p),
            self._s_mf.ctypes.data_as(self._f32p),
            self._s_ct.ctypes.data_as(self._i32p),
            self._s_cp.ctypes.data_as(self._f32p),
            self._s_ft.ctypes.data_as(self._f32p),
        )
        return self._s_mt, self._s_ct, self._s_cp, self._s_ft

    def update_step(self, tok_u16: np.ndarray, valid_u8: np.ndarray):
        tb = np.ascontiguousarray(tok_u16, dtype=np.uint16)
        vb = np.ascontiguousarray(valid_u8, dtype=np.uint8)
        self.lib.p3ctx_update_step(self.handle, tb.ctypes.data_as(self._u16p), vb.ctypes.data_as(self._u8p))

    def close(self):
        if getattr(self, "handle", None):
            self.lib.p3ctx_destroy(self.handle)
            self.handle = None


class OnlineAdaptiveMixer(nn.Module):
    """Hybrid linear + sparse log-linear online-trained gating MLP blending TF + GPUSemCache + Match + PPM."""

    def __init__(self, n_feats: int = 11, hidden: int = 48, lr: float = 0.015):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_feats, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 8),  # [g_tf, g_sem, g_match, g_ppm, raw_sem_temp, b_sem, b_match, b_ppm]
        )
        with torch.no_grad():
            self.net[2].bias.copy_(torch.tensor([1.6, -0.4, -0.2, -0.2, 0.0, -1.5, -1.0, -1.0]))
        self.opt = torch.optim.Adam(self.parameters(), lr=lr)

    def build_meta(
        self,
        probs_tf: torch.Tensor,         # [N, V] float32
        sem_sims: torch.Tensor | None,  # [N, S] or None
        ctx_feats: torch.Tensor,        # [N, 8] float32
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        N = probs_tf.size(0)
        dev = probs_tf.device
        tf_p1 = probs_tf.max(dim=-1, keepdim=True).values

        if sem_sims is not None:
            sem_max = sem_sims[:, 0:1].clamp(0.0, 1.0)
            sem_gap = (sem_sims[:, 0:1] - sem_sims[:, -1:]).clamp(0.0, 1.0)
            has_sem = True
        else:
            sem_max = torch.zeros((N, 1), device=dev, dtype=torch.float32)
            sem_gap = sem_max
            has_sem = False

        feats = torch.cat([tf_p1, sem_max, sem_gap, ctx_feats], dim=-1)  # [N, 11]
        out = self.net(feats)
        gate_logits = out[:, :4].clone()
        if not has_sem:
            gate_logits[:, 1] = -1e4
        has_match = ctx_feats[:, 1] > 0.5
        gate_logits[:, 2] = torch.where(has_match, gate_logits[:, 2], torch.full_like(gate_logits[:, 2], -1e4))
        has_ppm = ctx_feats[:, 4] > 1e-6
        gate_logits[:, 3] = torch.where(has_ppm, gate_logits[:, 3], torch.full_like(gate_logits[:, 3], -1e4))

        w = F.softmax(gate_logits, dim=-1)
        sem_inv_temp = 4.0 + 24.0 * torch.sigmoid(out[:, 4:5])
        boost_scales = 5.0 * torch.sigmoid(out[:, 5:8])  # [b_sem, b_match, b_ppm] in (0, 5)
        return w, sem_inv_temp, boost_scales

    def _sparse_cands_and_Z(
        self,
        probs_tf: torch.Tensor,         # [N, V]
        w: torch.Tensor,                # [N, 4]
        sem_inv_temp: torch.Tensor,     # [N, 1]
        boost_scales: torch.Tensor,     # [N, 3]
        sem_toks: torch.Tensor | None,
        sem_sims: torch.Tensor | None,
        match_tok: torch.Tensor,
        ppm_toks: torch.Tensor,
        ppm_probs: torch.Tensor,
        ctx_feats: torch.Tensor,
    ):
        V = probs_tf.size(1)
        w_tf, w_sem, w_match, w_ppm = w[:, 0:1], w[:, 1:2], w[:, 2:3], w[:, 3:4]
        b_sem, b_match, b_ppm = boost_scales[:, 0:1], boost_scales[:, 1:2], boost_scales[:, 2:3]

        ppm_sum = ppm_probs.sum(dim=-1, keepdim=True).clamp(0.0, 1.0)
        tf_coef = w_tf + w_ppm * (1.0 - ppm_sum)

        has_match = ctx_feats[:, 1:2] > 0.5
        m_conf = 0.5 + 0.5 * ctx_feats[:, 0:1]
        m_tok_c = match_tok.clamp(0, V - 1).unsqueeze(-1)
        p_tok_c = ppm_toks.clamp(0, V - 1)

        cand_tok_parts = [m_tok_c, p_tok_c]
        cand_val_parts = [has_match, ppm_probs > 0.0]
        slot_lin_parts = [torch.where(has_match, w_match, torch.zeros_like(w_match)), ppm_probs * w_ppm]
        delta_parts = [torch.where(has_match, b_match * m_conf, torch.zeros_like(b_match)), ppm_probs * b_ppm]

        sem_w = None
        if sem_sims is not None and sem_toks is not None:
            sem_w = F.softmax(sem_sims * sem_inv_temp, dim=-1)
            s_tok_c = sem_toks.clamp(0, V - 1)
            cand_tok_parts.append(s_tok_c)
            cand_val_parts.append(torch.ones_like(s_tok_c, dtype=torch.bool))
            slot_lin_parts.append(sem_w * w_sem)
            delta_parts.append(sem_w * b_sem)

        cand_toks = torch.cat(cand_tok_parts, dim=1)     # [N, M]
        cand_valid = torch.cat(cand_val_parts, dim=1)    # [N, M] bool
        slot_lin = torch.cat(slot_lin_parts, dim=1)      # [N, M]
        cand_delta = torch.cat(delta_parts, dim=1)       # [N, M]

        # Exact duplicate merging across the M <= 17 candidate slots
        same = (cand_toks[:, :, None] == cand_toks[:, None, :]) & cand_valid[:, None, :] & cand_valid[:, :, None]
        first_occ = (~same.tril(diagonal=-1).any(dim=2)) & cand_valid
        same_f = same.float()
        uniq_delta = (same_f * cand_delta[:, None, :]).sum(dim=2).clamp(0.0, 6.0)

        p_tf_c = probs_tf.gather(1, cand_toks)
        extra_lin_c = (same_f * slot_lin[:, None, :]).sum(dim=2)
        p_lin_c = tf_coef * p_tf_c + extra_lin_c

        add_mass = torch.where(first_occ, p_lin_c * torch.expm1(uniq_delta), torch.zeros_like(p_lin_c))
        Z = (1.0 + add_mass.sum(dim=1, keepdim=True)).clamp_min(1e-7)
        return cand_toks, first_occ, uniq_delta, add_mass, Z, tf_coef, sem_w

    @torch.no_grad()
    def predict_dense(
        self,
        probs_tf: torch.Tensor,         # [N, V] float32
        sem_toks: torch.Tensor | None,
        sem_sims: torch.Tensor | None,
        match_tok: torch.Tensor,        # [N] int64
        ppm_toks: torch.Tensor,         # [N, C] int64
        ppm_probs: torch.Tensor,        # [N, C] float32
        ctx_feats: torch.Tensor,        # [N, 8] float32
    ) -> tuple[torch.Tensor, tuple[float, float, float]]:
        w, sem_inv_temp, boost_scales = self.build_meta(probs_tf, sem_sims, ctx_feats)
        cand_toks, first_occ, _, add_mass, Z, tf_coef, sem_w = self._sparse_cands_and_Z(
            probs_tf, w, sem_inv_temp, boost_scales, sem_toks, sem_sims, match_tok, ppm_toks, ppm_probs, ctx_feats
        )
        w_sem, w_match, w_ppm = w[:, 1:2], w[:, 2:3], w[:, 3:4]

        idx_parts = [ppm_toks.clamp(min=0), match_tok.clamp(min=0).unsqueeze(-1)]
        val_parts = [ppm_probs * w_ppm, torch.where(ctx_feats[:, 1:2] > 0.5, w_match, torch.zeros_like(w_match))]
        if sem_w is not None and sem_toks is not None:
            idx_parts.append(sem_toks)
            val_parts.append(sem_w * w_sem)
        idx_parts.append(cand_toks)
        val_parts.append(add_mass)

        mixed = probs_tf * tf_coef
        mixed.scatter_add_(1, torch.cat(idx_parts, dim=1), torch.cat(val_parts, dim=1))
        mixed.div_(Z)
        return mixed, (float(w_sem.mean().item()), float(w_match.mean().item()), float(w_ppm.mean().item()))

    def step_score_and_update(
        self,
        probs_tf: torch.Tensor,         # [N, V] float32 (detached)
        sem_toks: torch.Tensor | None,
        sem_sims: torch.Tensor | None,
        match_tok: torch.Tensor,        # [N] int64
        ppm_toks: torch.Tensor,         # [N, C] int64
        ppm_probs: torch.Tensor,        # [N, C] float32
        ctx_feats: torch.Tensor,        # [N, 8] float32
        targets: torch.Tensor,          # [N] int64
        valid_mask: torch.Tensor,       # [N] bool
        train: bool = True,
    ) -> tuple[torch.Tensor, tuple[float, float, float]]:
        has_valid = bool(torch.any(valid_mask).item()) if train else False
        with torch.set_grad_enabled(has_valid):
            w, sem_inv_temp, boost_scales = self.build_meta(probs_tf, sem_sims, ctx_feats)
            cand_toks, first_occ, uniq_delta, _, Z, tf_coef, sem_w = self._sparse_cands_and_Z(
                probs_tf, w, sem_inv_temp, boost_scales, sem_toks, sem_sims, match_tok, ppm_toks, ppm_probs, ctx_feats
            )
            y = targets.unsqueeze(-1)
            with torch.no_grad():
                p_tf_y = probs_tf.gather(1, y)
                p_match_y = ((match_tok.unsqueeze(-1) == y) & (ctx_feats[:, 1:2] > 0.5)).float()
                p_ppm_y = (ppm_probs * (ppm_toks == y).float()).sum(dim=-1, keepdim=True)
                sem_hit = (sem_toks == y).float() if sem_toks is not None else None
                hit_y = (cand_toks == y) & first_occ

            p_lin_y = tf_coef * p_tf_y + w[:, 2:3] * p_match_y + w[:, 3:4] * p_ppm_y
            if sem_w is not None and sem_hit is not None:
                p_lin_y = p_lin_y + w[:, 1:2] * (sem_w * sem_hit).sum(dim=-1, keepdim=True)

            boost_y = (hit_y.float() * uniq_delta).sum(dim=1, keepdim=True)
            p_final_y = (p_lin_y * torch.exp(boost_y)) / Z

            p_y = p_final_y.squeeze(-1).detach()
            if has_valid:
                self.opt.zero_grad(set_to_none=True)
                loss = -torch.log(p_final_y.squeeze(-1).clamp_min(1e-7))[valid_mask].mean()
                loss.backward()
                self.opt.step()

        return p_y, (float(w[:, 1].mean().item()), float(w[:, 2].mean().item()), float(w[:, 3].mean().item()))
