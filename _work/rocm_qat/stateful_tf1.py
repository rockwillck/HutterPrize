#!/usr/bin/env python3
"""Stateful chunked forward/TBPTT wrapper for TF1 (KDA + conv1d + W=2048 Window Attn + RoPE).

Allows training and evaluating multi-chunk documents in fixed [B, chunk_len] batches with
zero cross-document bleed and zero cold-start mid-document state resets, without modifying
any files inside cmix-neif-src/.
"""
from __future__ import annotations

from contextlib import contextmanager
import math
import types
import numpy as np
import torch
import torch.nn.functional as F

import pysrc.model as pm
from pysrc.model import (
    Attention,
    KimiLinearAttention,
    RoPEArgs,
    make_rope_args as _orig_make_rope_args,
    rms_norm,
    rope as _orig_rope,
)
import arch as arch_mod
from fla.modules.conv.causal_conv1d import causal_conv1d as _shim_causal_conv1d
from fla.ops.kda import chunk_kda as _shim_chunk_kda


ROPE_MAX_LEN = 131072
_STATEFUL_CTX: tuple[object, "StatefulCarry"] | None = None
_PATCHED_GLOBALS = False


class StatefulCarry:
    """Per-slot recurrent state for KDA (S + conv_q/k/v) and Window Attention KV cache + RoPE offset."""

    def __init__(self, raw, batch_size: int, device: torch.device):
        cfg = raw.cfg
        self.raw = raw
        self.batch_size = int(batch_size)
        self.device = device
        self.window_size = int(cfg.window_size)
        self.cache_len = self.window_size - 1
        self.conv_tail = int(cfg.kimi_linear_convolution_size) - 1
        d_kda = int(cfg.kimi_linear_n_heads * cfg.kimi_linear_d_head)

        self.rope_offset = torch.zeros((self.batch_size,), dtype=torch.int64, device=device)
        self.valid_len = torch.zeros((self.batch_size,), dtype=torch.int64, device=device)

        self.kda_s: dict[int, torch.Tensor] = {}
        self.conv_q: dict[int, torch.Tensor] = {}
        self.conv_k: dict[int, torch.Tensor] = {}
        self.conv_v: dict[int, torch.Tensor] = {}
        self.kv_k: dict[int, torch.Tensor] = {}
        self.kv_v: dict[int, torch.Tensor] = {}

        for l in range(cfg.n_layers):
            if cfg.kimi_linear and cfg.kimi_linear[l]:
                self.kda_s[l] = torch.zeros(
                    (self.batch_size, cfg.kimi_linear_n_heads, cfg.kimi_linear_d_head, cfg.kimi_linear_d_head),
                    dtype=torch.float32,
                    device=device,
                )
                self.conv_q[l] = torch.zeros(
                    (self.batch_size, self.conv_tail, d_kda), dtype=cfg.activation_dtype, device=device
                )
                self.conv_k[l] = torch.zeros(
                    (self.batch_size, self.conv_tail, d_kda), dtype=cfg.activation_dtype, device=device
                )
                self.conv_v[l] = torch.zeros(
                    (self.batch_size, self.conv_tail, d_kda), dtype=cfg.activation_dtype, device=device
                )
            else:
                self.kv_k[l] = torch.zeros(
                    (self.batch_size, self.cache_len, cfg.n_key_value_heads, cfg.d_head),
                    dtype=cfg.attention_dtype,
                    device=device,
                )
                self.kv_v[l] = torch.zeros(
                    (self.batch_size, self.cache_len, cfg.n_key_value_heads, cfg.d_head),
                    dtype=cfg.attention_dtype,
                    device=device,
                )

        self._step_attn_mask: torch.Tensor | None = None
        self._mask_T: int = -1

    def reset_slots(self, reset_mask: torch.Tensor | list[bool]) -> None:
        """Zero recurrent states for slots where reset_mask[b] is True (no CPU-GPU sync)."""
        if not isinstance(reset_mask, torch.Tensor):
            rm = torch.tensor(reset_mask, dtype=torch.bool, device=self.device)
        else:
            rm = reset_mask.to(device=self.device, dtype=torch.bool)
        if rm.ndim != 1 or rm.numel() != self.batch_size:
            raise ValueError(f"reset_mask must have shape [{self.batch_size}], got {tuple(rm.shape)}")

        keep1 = (~rm)
        self.rope_offset.mul_(keep1.to(torch.int64))
        self.valid_len.mul_(keep1.to(torch.int64))

        k4 = keep1.view(self.batch_size, 1, 1, 1)
        k3 = keep1.view(self.batch_size, 1, 1)
        for l in self.kda_s:
            self.kda_s[l].mul_(k4.to(self.kda_s[l].dtype))
            self.conv_q[l].mul_(k3.to(self.conv_q[l].dtype))
            self.conv_k[l].mul_(k3.to(self.conv_k[l].dtype))
            self.conv_v[l].mul_(k3.to(self.conv_v[l].dtype))
        for l in self.kv_k:
            self.kv_k[l].mul_(k4.to(self.kv_k[l].dtype))
            self.kv_v[l].mul_(k4.to(self.kv_v[l].dtype))

        self._step_attn_mask = None

    def get_attn_mask(self, T: int) -> torch.Tensor:
        """Build [B, 1, T, cache_len + T] bool mask once per chunk step (reused across all 4 Attention layers)."""
        if self._step_attn_mask is not None and self._mask_T == T:
            return self._step_attn_mask
        B = self.batch_size
        C = self.cache_len
        tot = C + T
        q_pos = C + torch.arange(T, dtype=torch.int64, device=self.device).view(T, 1)
        k_pos = torch.arange(tot, dtype=torch.int64, device=self.device).view(1, tot)
        causal_win = (k_pos <= q_pos) & ((q_pos - k_pos) < self.window_size)  # [T, C + T]
        valid_start = (C - self.valid_len).view(B, 1)  # [B, 1]
        k_valid = k_pos >= valid_start  # [B, C + T]
        mask = causal_win.view(1, 1, T, tot) & k_valid.view(B, 1, 1, tot)
        self._step_attn_mask = mask
        self._mask_T = T
        return mask

    def advance(self, T: int) -> None:
        self.rope_offset.add_(T)
        self.valid_len.add_(T).clamp_(max=self.cache_len)
        self._step_attn_mask = None

    def detach_(self) -> None:
        for l in self.kda_s:
            self.kda_s[l] = self.kda_s[l].detach()
            self.conv_q[l] = self.conv_q[l].detach()
            self.conv_k[l] = self.conv_k[l].detach()
            self.conv_v[l] = self.conv_v[l].detach()
        for l in self.kv_k:
            self.kv_k[l] = self.kv_k[l].detach()
            self.kv_v[l] = self.kv_v[l].detach()


def _get_rope_tables(raw, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    cache = getattr(raw, "_stateful_rope_tables", None)
    if cache is not None and cache[0].device == device and cache[0].dtype == raw.cfg.activation_dtype:
        return cache
    full = _orig_make_rope_args(ROPE_MAX_LEN, raw.cfg, device)
    assert full is not None
    cache = (full.sines.contiguous(), full.cosines.contiguous())
    raw._stateful_rope_tables = cache
    return cache


def _conv_stateful(conv_mod, x: torch.Tensor, initialize_scales, init_state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    assert x.dtype == conv_mod.cfg.activation_dtype
    if conv_mod.quantize_activation is not None:
        x = conv_mod.quantize_activation(
            x, initialize_scales_steps=initialize_scales.activation_steps, return_ints=False
        )
    weight = conv_mod.weight
    if conv_mod.quantize_weight is not None:
        weight = conv_mod.quantize_weight(
            weight, initialize_scales_steps=initialize_scales.weight_steps, return_ints=False
        )
    return _shim_causal_conv1d(
        x=x,
        weight=weight.type_as(x),
        activation="silu",
        cu_seqlens=None,
        initial_state=init_state,
        output_final_state=True,
    )


def _ensure_patched_globals():
    global _PATCHED_GLOBALS
    if _PATCHED_GLOBALS:
        return

    def _patched_make_rope_args(sequence_length: int, cfg, device: torch.device):
        ctx = _STATEFUL_CTX
        if ctx is None:
            return _orig_make_rope_args(sequence_length, cfg, device)
        raw, carry = ctx
        sin_tab, cos_tab = _get_rope_tables(raw, device)
        pos = carry.rope_offset.view(-1, 1) + torch.arange(sequence_length, dtype=torch.int64, device=device).view(1, -1)
        pos = pos.clamp_(max=ROPE_MAX_LEN - 1)
        return RoPEArgs(sines=sin_tab[pos], cosines=cos_tab[pos])

    def _patched_rope(x: torch.Tensor, args: RoPEArgs | None) -> torch.Tensor:
        if args is None or args.sines.ndim == 2:
            return _orig_rope(x, args)
        # args.sines: [B, T, d_head // 2]
        assert args.sines.ndim == 3 and x.ndim == 4
        sines = args.sines[:, :, None, :]
        cosines = args.cosines[:, :, None, :]
        x0 = x[..., ::2]
        x1 = x[..., 1::2]
        y0 = x0 * cosines + x1 * sines
        y1 = x0 * (-sines) + x1 * cosines
        return torch.stack((y0, y1), -1).flatten(start_dim=-2)

    pm.make_rope_args = _patched_make_rope_args
    arch_mod.make_rope_args = _patched_make_rope_args
    pm.rope = _patched_rope

    _orig_kda_fwd = KimiLinearAttention.forward

    def _patched_kda_fwd(self, x, cumulative_sequence_lengths, value_embedding, initialize_scales):
        ctx = _STATEFUL_CTX
        owner_id = getattr(self, "_stateful_owner_id", None)
        if ctx is None or id(ctx[0]) != owner_id:
            return _orig_kda_fwd(self, x, cumulative_sequence_lengths, value_embedding, initialize_scales)
        assert cumulative_sequence_lengths is None and value_embedding is None
        carry = ctx[1]
        l = self._stateful_layer_idx
        batch_size, sequence_length, _ = x.shape

        queries = self.query_projection(x, initialize_scales=initialize_scales)
        keys = self.key_projection(x, initialize_scales=initialize_scales)
        values = self.value_projection(x, initialize_scales=initialize_scales)

        queries, cq = _conv_stateful(self.query_convolution, queries, initialize_scales, carry.conv_q[l])
        keys, ck = _conv_stateful(self.key_convolution, keys, initialize_scales, carry.conv_k[l])
        values, cv = _conv_stateful(self.value_convolution, values, initialize_scales, carry.conv_v[l])
        carry.conv_q[l] = cq
        carry.conv_k[l] = ck
        carry.conv_v[l] = cv

        forget_gate = self.forget_gate_projection(x, initialize_scales=initialize_scales)
        beta = self.beta_projection(x, initialize_scales=initialize_scales).sigmoid()
        output_gate = self.output_gate_projection(x, initialize_scales=initialize_scales)

        head_shape = (batch_size, sequence_length, self.cfg.kimi_linear_n_heads, self.cfg.kimi_linear_d_head)
        queries = queries.view(head_shape)
        keys = keys.view(head_shape)
        values = values.view(head_shape)
        forget_gate = forget_gate.view(head_shape)
        output_gate = output_gate.view(head_shape)

        output, final_s = _shim_chunk_kda(
            q=queries,
            k=keys,
            v=values,
            g=forget_gate,
            beta=beta,
            A_log=self.log_baseline_decay_rate,
            dt_bias=self.dt_bias,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            cu_seqlens=None,
            initial_state=carry.kda_s[l],
            output_final_state=True,
        )
        carry.kda_s[l] = final_s.detach()

        output = self.output_fused_norm_gate(output, output_gate)
        output = output.view(batch_size, sequence_length, self.cfg.kimi_linear_n_heads * self.cfg.kimi_linear_d_head)
        return self.output_projection(output, initialize_scales=initialize_scales)

    KimiLinearAttention.forward = _patched_kda_fwd

    _orig_attn_fwd = Attention.forward

    def _patched_attn_fwd(
        self,
        x,
        cumulative_sequence_lengths,
        rope_args,
        value_embedding,
        window_size,
        flex_attention_block_mask,
        initialize_scales,
        layer,
    ):
        ctx = _STATEFUL_CTX
        owner_id = getattr(self, "_stateful_owner_id", None)
        if ctx is None or id(ctx[0]) != owner_id:
            return _orig_attn_fwd(
                self,
                x,
                cumulative_sequence_lengths,
                rope_args,
                value_embedding,
                window_size,
                flex_attention_block_mask,
                initialize_scales,
                layer,
            )
        assert cumulative_sequence_lengths is None
        carry = ctx[1]
        l = self._stateful_layer_idx
        batch_size, sequence_length, _ = x.shape

        latent_or_x = (
            self.latent_projection(x, initialize_scales=initialize_scales) if self.cfg.d_mla is not None else x
        )
        q = self.query_projection(x, initialize_scales=initialize_scales).view(
            batch_size, sequence_length, self.cfg.n_query_heads, self.cfg.d_head
        )
        k = self.key_projection(latent_or_x, initialize_scales=initialize_scales).view(
            batch_size, sequence_length, self.cfg.n_key_value_heads, self.cfg.d_head
        )
        v = self.value_projection(latent_or_x, initialize_scales=initialize_scales).view(
            batch_size, sequence_length, self.cfg.n_key_value_heads, self.cfg.d_head
        )

        if self.cfg.value_embedding_pattern is not None:
            coef = self.value_embedding_coefficients()
            if value_embedding is not None:
                v = coef[0] * v + coef[1] * value_embedding
            else:
                v = coef[0] * v

        if self.cfg.query_key_norm:
            q = rms_norm(q)
            k = rms_norm(k)
            if self.cfg.query_key_norm_gain:
                q = q * self.query_norm_gain().view(self.cfg.n_query_heads, self.cfg.d_head)
                k = k * self.key_norm_gain().view(self.cfg.n_key_value_heads, self.cfg.d_head)

        if self.cfg.rope_base is not None:
            q = pm.rope(q, rope_args)
            k = pm.rope(k, rope_args)

        if self.cfg.qkv_quantization is not None:
            q = self.quantize_queries(q, initialize_scales_steps=initialize_scales.activation_steps, return_ints=False)
            k = self.quantize_keys(k, initialize_scales_steps=initialize_scales.activation_steps, return_ints=False)
            v = self.quantize_values(v, initialize_scales_steps=initialize_scales.activation_steps, return_ints=False)

        qa = q.to(self.cfg.attention_dtype)
        ka = k.to(self.cfg.attention_dtype)
        va = v.to(self.cfg.attention_dtype)

        k_full = torch.cat([carry.kv_k[l], ka], dim=1)
        v_full = torch.cat([carry.kv_v[l], va], dim=1)
        carry.kv_k[l] = k_full[:, -carry.cache_len :].detach()
        carry.kv_v[l] = v_full[:, -carry.cache_len :].detach()

        mask = carry.get_attn_mask(sequence_length)
        y = F.scaled_dot_product_attention(
            query=qa.transpose(-2, -3),
            key=k_full.transpose(-2, -3),
            value=v_full.transpose(-2, -3),
            attn_mask=mask,
            scale=self.cfg.attention_scale,
            dropout_p=self.cfg.dropout if self.training else 0.0,
            is_causal=False,
            enable_gqa=(qa.size(-2) != k_full.size(-2)),
        ).transpose(-2, -3).to(self.cfg.activation_dtype)

        y = self.output_projection(
            y.contiguous().view(batch_size, sequence_length, self.cfg.n_query_heads * self.cfg.d_head),
            initialize_scales=initialize_scales,
        )
        if self.cfg.dropout != 0:
            y = F.dropout(y, self.cfg.dropout, training=self.training)
        return y

    Attention.forward = _patched_attn_fwd
    _PATCHED_GLOBALS = True


def install_stateful_hooks(raw) -> None:
    """Attach layer indices and compute_last_activation auto-advance hook to `raw`."""
    _ensure_patched_globals()
    if getattr(raw, "_stateful_hooks_installed", False):
        return
    assert raw.cfg.window_size_multipliers is None or all(
        m in (None, 1) for m in raw.cfg.window_size_multipliers
    ), "stateful_tf1 assumes uniform window_size_multiplier=1 on Attention layers"
    raw_id = id(raw)
    for l, b in enumerate(raw.blocks):
        b.attention._stateful_owner_id = raw_id
        b.attention._stateful_layer_idx = l

    orig_cla = raw.compute_last_activation

    def _wrapped_cla(self, input_tokens, *args, **kwargs):
        ctx = _STATEFUL_CTX
        if ctx is None or ctx[0] is not self:
            return orig_cla(input_tokens, *args, **kwargs)
        carry = ctx[1]
        T = int(input_tokens.size(1))
        try:
            out = orig_cla(input_tokens, *args, **kwargs)
        finally:
            carry._step_attn_mask = None
        carry.advance(T)
        return out

    raw.compute_last_activation = types.MethodType(_wrapped_cla, raw)
    raw._stateful_hooks_installed = True


@contextmanager
def stateful_context(raw, carry: StatefulCarry):
    """Run forward passes on `raw` while carrying and advancing `carry`."""
    global _STATEFUL_CTX
    install_stateful_hooks(raw)
    prev = _STATEFUL_CTX
    _STATEFUL_CTX = (raw, carry)
    try:
        yield carry
    finally:
        _STATEFUL_CTX = prev


def build_doc_cache(ds, doc_ids: list[int]) -> dict[int, tuple]:
    """Pre-load contiguous (x, y_i64, m, p) arrays for validation docs so repeated evals avoid WSL 9P I/O."""
    cache: dict[int, tuple] = {}
    for a in doc_ids:
        if a in cache:
            continue
        x, y, m, p = ds.doc_arrays(a)
        cache[a] = (
            np.ascontiguousarray(x),
            np.ascontiguousarray(y.astype(np.int64)),
            np.ascontiguousarray(m),
            np.ascontiguousarray(p),
        )
    return cache


def _get_doc(ds, doc_cache: dict[int, tuple] | None, a: int):
    if doc_cache is not None and a in doc_cache:
        return doc_cache[a]
    x, y, m, p = ds.doc_arrays(a)
    return (
        np.ascontiguousarray(x),
        np.ascontiguousarray(y.astype(np.int64)),
        np.ascontiguousarray(m),
        np.ascontiguousarray(p),
    )


@torch.no_grad()
def evaluate_uncut_stateful(
    raw,
    ds,
    doc_ids: list[int],
    dev: torch.device,
    chunk_len: int = 2048,
    batch_size: int = 8,
    doc_cache: dict[int, tuple] | None = None,
) -> tuple[float, float, int]:
    """Evaluate a list of full documents UNCUT in [batch_size, chunk_len] stateful slots."""
    install_stateful_hooks(raw)
    was_train = raw.training
    raw.eval()

    # Sort descending by length so long docs overlap instead of tailing solo in B slots
    sorted_ids = sorted(doc_ids, key=lambda a: int(ds.doc_row_starts[a + 1] - ds.doc_row_starts[a]), reverse=True)
    B = min(batch_size, max(len(sorted_ids), 1))
    carry = StatefulCarry(raw, B, dev)
    prior0 = torch.from_numpy(ds.prior0).to(dtype=torch.float16)

    slot_doc: list[tuple | None] = [None] * B
    slot_pos = [0] * B
    doc_idx = 0
    loss_sum = 0.0
    tok_sum = 0

    def _load_next(s: int) -> bool:
        nonlocal doc_idx
        if doc_idx >= len(sorted_ids):
            slot_doc[s] = None
            slot_pos[s] = 0
            return False
        a = sorted_ids[doc_idx]
        doc_idx += 1
        x, y, m, p = _get_doc(ds, doc_cache, a)
        slot_doc[s] = (a, x, y, m, p, len(x))
        slot_pos[s] = 0
        return True

    reset_mask = [True] * B
    for s in range(B):
        _load_next(s)

    while any(d is not None for d in slot_doc):
        carry.reset_slots(reset_mask)
        # Dynamic chunk length avoids wasting compute on the final short tail
        max_rem = max((d[5] - slot_pos[s]) for s, d in enumerate(slot_doc) if d is not None)
        T = min(chunk_len, max_rem)

        xb = torch.zeros((B, T), dtype=torch.int64)
        yb = torch.zeros((B, T), dtype=torch.int64)
        mb = torch.zeros((B, T), dtype=torch.bool)
        pb = prior0.view(1, 1, -1).expand(B, T, -1).clone()

        next_reset = [False] * B
        for s in range(B):
            d = slot_doc[s]
            if d is None:
                continue
            _a, x, y, m, p, L = d
            pos = slot_pos[s]
            take = min(T, L - pos)
            xb[s, :take] = torch.from_numpy(x[pos : pos + take])
            yb[s, :take] = torch.from_numpy(y[pos : pos + take])
            mb[s, :take] = torch.from_numpy(m[pos : pos + take])
            pb[s, :take] = torch.from_numpy(p[pos : pos + take])
            pos += take
            if pos >= L:
                _load_next(s)
                next_reset[s] = True
            else:
                slot_pos[s] = pos

        with stateful_context(raw, carry):
            loss = raw(
                input_tokens=xb.to(dev),
                priors=pb.to(dev),
                loss_mask=mb.to(dev),
                output_tokens=yb.to(dev),
                cumulative_sequence_lengths=None,
            )
        loss_sum += float(loss.item())
        tok_sum += int(mb.sum().item())
        reset_mask = next_reset

    if was_train:
        raw.train()
    nats = loss_sum / max(tok_sum, 1)
    return nats, nats / math.log(2.0), tok_sum


@torch.no_grad()
def eval_hidden_cos_uncut_stateful(
    raw,
    raw_teacher,
    ds,
    doc_ids: list[int],
    dev: torch.device,
    chunk_len: int = 2048,
    batch_size: int = 4,
    doc_cache: dict[int, tuple] | None = None,
) -> dict[str, float]:
    """Measure cosine similarity and MSE of `xn` (input to unembedding) and `hsc` vs teacher on uncut docs."""
    if raw_teacher is None:
        return {}
    install_stateful_hooks(raw)
    install_stateful_hooks(raw_teacher)
    was_tr = raw.training
    raw.eval()
    raw_teacher.eval()

    cache_t, cache_s = {}, {}
    ht1 = raw_teacher.blocks[-1].mlp.register_forward_pre_hook(lambda _m, a: cache_t.__setitem__("hsc", a[0].detach()))
    ht2 = raw_teacher.unembedding.register_forward_pre_hook(lambda _m, a: cache_t.__setitem__("xn", a[0].detach()))
    hs1 = raw.blocks[-1].mlp.register_forward_pre_hook(lambda _m, a: cache_s.__setitem__("hsc", a[0].detach()))
    hs2 = raw.unembedding.register_forward_pre_hook(lambda _m, a: cache_s.__setitem__("xn", a[0].detach()))

    sorted_ids = sorted(doc_ids, key=lambda a: int(ds.doc_row_starts[a + 1] - ds.doc_row_starts[a]), reverse=True)
    B = min(batch_size, max(len(sorted_ids), 1))
    carry_t = StatefulCarry(raw_teacher, B, dev)
    carry_s = StatefulCarry(raw, B, dev)
    prior0 = torch.from_numpy(ds.prior0).to(dtype=torch.float16)

    slot_doc = [None] * B
    slot_pos = [0] * B
    doc_idx = 0

    def _load_next(s: int) -> bool:
        nonlocal doc_idx
        if doc_idx >= len(sorted_ids):
            slot_doc[s] = None
            slot_pos[s] = 0
            return False
        a = sorted_ids[doc_idx]
        doc_idx += 1
        x, y, m, p = _get_doc(ds, doc_cache, a)
        slot_doc[s] = (a, x, y, m, p, len(x))
        slot_pos[s] = 0
        return True

    reset_mask = [True] * B
    for s in range(B):
        _load_next(s)

    cos_xn_sum = cos_hsc_sum = mse_xn_sum = mse_hsc_sum = 0.0
    tok_tot = 0
    try:
        while any(d is not None for d in slot_doc):
            carry_t.reset_slots(reset_mask)
            carry_s.reset_slots(reset_mask)
            max_rem = max((d[5] - slot_pos[s]) for s, d in enumerate(slot_doc) if d is not None)
            T = min(chunk_len, max_rem)
            xb = torch.zeros((B, T), dtype=torch.int64)
            mb = torch.zeros((B, T), dtype=torch.bool)
            pb = prior0.view(1, 1, -1).expand(B, T, -1).clone()
            next_reset = [False] * B
            for s in range(B):
                d = slot_doc[s]
                if d is None:
                    continue
                _a, x, _y, m, p, L = d
                pos = slot_pos[s]
                take = min(T, L - pos)
                xb[s, :take] = torch.from_numpy(x[pos : pos + take])
                mb[s, :take] = torch.from_numpy(m[pos : pos + take])
                pb[s, :take] = torch.from_numpy(p[pos : pos + take])
                pos += take
                if pos >= L:
                    _load_next(s)
                    next_reset[s] = True
                else:
                    slot_pos[s] = pos

            nt = int(mb.sum().item())
            if nt > 0:
                xg, pg, mg = xb.to(dev), pb.to(dev), mb.to(dev)
                with stateful_context(raw_teacher, carry_t):
                    raw_teacher.compute_logits(input_tokens=xg, priors=pg, cumulative_sequence_lengths=None)
                with stateful_context(raw, carry_s):
                    raw.compute_logits(input_tokens=xg, priors=pg, cumulative_sequence_lengths=None)
                for k_name, c_acc in (("xn", 0), ("hsc", 1)):
                    st = cache_s[k_name][mg].float()
                    tt = cache_t[k_name][mg].float()
                    cs = float(F.cosine_similarity(st, tt, dim=-1).sum().item())
                    ms = float((st - tt).pow(2).mean(dim=-1).sum().item())
                    if c_acc == 0:
                        cos_xn_sum += cs
                        mse_xn_sum += ms
                    else:
                        cos_hsc_sum += cs
                        mse_hsc_sum += ms
                tok_tot += nt
            reset_mask = next_reset
    finally:
        ht1.remove()
        ht2.remove()
        hs1.remove()
        hs2.remove()
        if was_tr:
            raw.train()
    denom = max(tok_tot, 1)
    return {
        "cos_xn": cos_xn_sum / denom,
        "cos_hsc": cos_hsc_sum / denom,
        "mse_xn": mse_xn_sum / denom,
        "mse_hsc": mse_hsc_sum / denom,
        "hid_tok": tok_tot,
    }

