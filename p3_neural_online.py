import os

os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")

import argparse
import ctypes
import math
import time
import numpy as np
import torch
import torch.nn.functional as F

from model_gqa import (
    GPUSemCache,
    MODEL_CONFIGS,
    MuonAdamW,
    OnlineAdaptiveMixer,
    OnlineGQATransformer,
    OnlineTokenMatchCache,
    P3CtxWrapper,
    PerStreamFastHead,
    PerStreamSemCache,
)


def load_p3_dll(dll_path: str = "./p3_rans.dll"):
    lib = ctypes.CDLL(os.path.abspath(dll_path))
    u16_p = ctypes.POINTER(ctypes.c_uint16)
    u32_p = ctypes.POINTER(ctypes.c_uint32)
    u64_p = ctypes.POINTER(ctypes.c_uint64)
    f32_p = ctypes.POINTER(ctypes.c_float)

    lib.p3_enc_create.argtypes = [
        u16_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_float, ctypes.c_char_p, u64_p, u64_p,
    ]
    lib.p3_enc_create.restype = ctypes.c_void_p

    lib.p3_enc_push_chunk.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, f32_p]
    lib.p3_enc_push_chunk.restype = ctypes.c_int

    lib.p3_enc_finish.argtypes = [ctypes.c_void_p]
    lib.p3_enc_finish.restype = ctypes.c_uint64

    lib.p3_dec_create.argtypes = [
        ctypes.c_char_p, ctypes.c_float,
        u32_p, u32_p, u64_p, u64_p, u64_p, u64_p,
    ]
    lib.p3_dec_create.restype = ctypes.c_void_p

    lib.p3_dec_step_probs.argtypes = [ctypes.c_void_p, ctypes.c_uint64, f32_p, u16_p]
    lib.p3_dec_step_probs.restype = ctypes.c_int

    lib.p3_dec_finish.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.p3_dec_finish.restype = ctypes.c_int
    return lib


def partition_round_robin_np(tokens: np.ndarray, B: int) -> tuple[list[np.ndarray], np.ndarray, int]:
    n_tok = len(tokens)
    if n_tok == 0:
        return [np.empty(0, dtype=np.uint16) for _ in range(B)], np.zeros(B, dtype=np.int64), 0
    art_starts = np.flatnonzero(tokens == 1)
    if len(art_starts) == 0 or art_starts[0] != 0:
        art_starts = np.concatenate(([0], art_starts))
    n_art = len(art_starts)
    art_ends = np.empty(n_art, dtype=np.int64)
    art_ends[:-1] = art_starts[1:]
    art_ends[-1] = n_tok

    buckets = [[] for _ in range(B)]
    for a in range(n_art):
        buckets[a % B].append(tokens[art_starts[a] : art_ends[a]])
    streams = [np.concatenate(buckets[b]) if buckets[b] else np.empty(0, dtype=np.uint16) for b in range(B)]
    slen = np.array([len(s) for s in streams], dtype=np.int64)
    return streams, slen, n_art


def partition_contiguous_np(tokens: np.ndarray, B: int) -> tuple[list[np.ndarray], np.ndarray, int]:
    """Split articles into B balanced contiguous topic blocks so streams stay diverse across batch B."""
    n_tok = len(tokens)
    if n_tok == 0:
        return [np.empty(0, dtype=np.uint16) for _ in range(B)], np.zeros(B, dtype=np.int64), 0
    art_starts = np.flatnonzero(tokens == 1)
    if len(art_starts) == 0 or art_starts[0] != 0:
        art_starts = np.concatenate(([0], art_starts))
    n_art = len(art_starts)
    art_ends = np.empty(n_art, dtype=np.int64)
    art_ends[:-1] = art_starts[1:]
    art_ends[-1] = n_tok
    art_lens = art_ends - art_starts
    cum = np.cumsum(art_lens)

    streams = []
    prev_a = 0
    for b in range(B):
        if b == B - 1:
            next_a = n_art
        else:
            target = (b + 1) * n_tok / B
            next_a = int(np.searchsorted(cum, target, side="left"))
            if prev_a < n_art and next_a <= prev_a:
                next_a = prev_a + 1
            max_a = n_art - (B - 1 - b)
            if next_a > max_a and max_a >= prev_a:
                next_a = max_a
        if prev_a < next_a:
            s_idx = art_starts[prev_a]
            e_idx = art_ends[next_a - 1]
            streams.append(tokens[s_idx:e_idx])
        else:
            streams.append(np.empty(0, dtype=np.uint16))
        prev_a = next_a
    slen = np.array([len(s) for s in streams], dtype=np.int64)
    return streams, slen, n_art


def build_model_and_opt(args, device: torch.device):
    cfg = MODEL_CONFIGS[args.arch]
    torch.manual_seed(args.seed)
    max_seq = max(args.window + 16, args.txl_mem + args.chunk + 16, 1024)
    model = OnlineGQATransformer(
        vocab_size=args.vocab_size,
        max_seq=max_seq,
        **cfg,
    ).to(device)
    if getattr(args, "init_ckpt", ""):
        state = torch.load(args.init_ckpt, map_location=device, weights_only=True)
        model.load_state_dict(state)
    opt = MuonAdamW(
        model,
        lr_muon=args.lr_muon,
        lr_adam=args.lr_adam,
        betas=(0.9, args.beta2),
        weight_decay=args.weight_decay,
        use_muon=(args.opt == "muon"),
        warmup_steps=args.warmup,
        decay_tau=args.decay_tau,
        min_lr_ratio=args.min_lr_ratio,
    )
    n_params = sum(p.numel() for p in model.parameters())
    return model, opt, cfg, n_params


def run_encode_or_eval(args):
    if args.exact_kv:
        torch.use_deterministic_algorithms(True, warn_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    tokens_np = np.fromfile(args.input_u16, dtype=np.uint16)
    n_tok = len(tokens_np)

    B = args.batch
    K = args.chunk
    W = args.window
    M = args.txl_mem
    V = args.vocab_size

    if args.encode_out and args.partition != "rr":
        raise SystemExit("--encode-out currently requires --partition rr")
    part_fn = partition_contiguous_np if args.partition == "block" else partition_round_robin_np
    streams, slen, n_art = part_fn(tokens_np, B)
    max_slen = int(slen.max())
    pad_streams = np.zeros((B, max_slen), dtype=np.int64)
    for b in range(B):
        if slen[b] > 0:
            pad_streams[b, : slen[b]] = streams[b]
    streams_t = torch.from_numpy(pad_streams)  # CPU int64 [B, max_slen]

    enc_handle = None
    dll = None
    if args.encode_out:
        dll = load_p3_dll()
        out_slen = (ctypes.c_uint64 * B)()
        out_max = ctypes.c_uint64(0)
        tok_ptr = tokens_np.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
        enc_handle = dll.p3_enc_create(
            tok_ptr, n_tok, B, V, ctypes.c_float(0.0),
            args.encode_out.encode("utf-8"), out_slen, ctypes.byref(out_max),
        )
        if not enc_handle:
            raise RuntimeError("p3_enc_create failed")

    model, opt, cfg, n_params = build_model_and_opt(args, device)
    sem_enabled = (args.alpha_sem > 0.0) or args.use_ctx
    if not sem_enabled:
        sem_cache = None
    elif args.per_stream_sem > 0:
        sem_cache = PerStreamSemCache(
            cfg["d_model"], B=B, d_key=64, cap_per_stream=args.per_stream_sem, topk=args.sem_topk,
            device=device, deterministic_topk=bool(args.exact_kv or args.encode_out),
        )
    else:
        sem_cache = GPUSemCache(
            cfg["d_model"], d_key=64, capacity=args.sem_cap, topk=args.sem_topk,
            device=device, deterministic_topk=bool(args.exact_kv or args.encode_out),
        )
    fast_head = (
        PerStreamFastHead(
            B=B, d_model=cfg["d_model"], vocab_size=V, rank=args.fast_head_rank,
            lr=args.fast_head_lr, decay=args.fast_head_decay, device=device,
        )
        if args.fast_head_rank > 0
        else None
    )
    ctx_engine = P3CtxWrapper(B, vocab_size=V, max_cand=8) if args.use_ctx else None
    mixer = OnlineAdaptiveMixer(lr=args.mixer_lr).to(device) if args.use_ctx else None
    match_cache = OnlineTokenMatchCache(B, vocab_size=V) if (not args.use_ctx and args.match_weight > 0.0) else None

    kv_dtype = torch.float32 if args.exact_fp32 else torch.bfloat16
    txl_mem = model.alloc_txl_mem() if M > 0 else None
    txl_step_mem = model.alloc_txl_mem() if (M > 0 and args.exact_kv) else None
    mask_cache: dict[tuple[int, int], torch.Tensor] = {}

    def get_txl_mask(k_len: int, m_len: int) -> torch.Tensor:
        key = (k_len, m_len)
        mk = mask_cache.get(key)
        if mk is None:
            mk = torch.ones(k_len, m_len + k_len, device=device, dtype=torch.bool).tril(diagonal=m_len)
            mask_cache[key] = mk
        return mk

    mode_str = f"TXL(M={M},K={K})" if M > 0 else f"Win(W={W},K={K})"
    sem_str = f"ps_sem={args.per_stream_sem}" if args.per_stream_sem > 0 else f"sem={args.sem_cap}"
    fh_str = f" fh(r={args.fast_head_rank},lr={args.fast_head_lr})" if args.fast_head_rank > 0 else ""
    ctx_str = f"p3_ctx+AdaptiveMixer {sem_str}{fh_str}" if args.use_ctx else f"alpha_sem={args.alpha_sem} match={args.match_weight}"
    print(
        f"Config: arch={args.arch} ({n_params/1e6:.2f}M) opt={args.opt} part={args.partition} B={B} V={V} {mode_str} "
        f"{ctx_str} exact_kv={args.exact_kv} device={device} toks={n_tok:,} max_slen={max_slen:,}",
        flush=True,
    )

    bos = torch.ones((B, 1), dtype=torch.int64, device=device)
    slen_t = torch.from_numpy(slen).to(device)
    total_nats = 0.0
    total_tf_nats = 0.0
    total_coded_toks = 0
    sem_gate_acc = 0.0
    match_gate_acc = 0.0
    ppm_gate_acc = 0.0
    chunks_done = 0

    t_start_wall = time.time()
    raw_bytes_approx = args.raw_bytes if args.raw_bytes > 0 else n_tok * 3

    try:
        for t0 in range(0, max_slen, K):
            t1 = min(max_slen, t0 + K)
            cur_k = t1 - t0

            tgt_cpu = streams_t[:, t0:t1]  # [B, cur_k]
            tgt_gpu = tgt_cpu.to(device, non_blocking=True)
            valid_mask = (torch.arange(t0, t1, device=device).unsqueeze(0) < slen_t.unsqueeze(1))
            valid_np = (np.arange(t0, t1)[None, :] < slen[:, None]).astype(np.uint8)

            # Build causal inputs
            if M > 0:
                prev_tok_gpu = bos if t0 == 0 else streams_t[:, t0 - 1 : t0].to(device, non_blocking=True)
                inp_window = torch.cat([prev_tok_gpu, tgt_gpu[:, :-1]], dim=1) if cur_k > 1 else prev_tok_gpu
                ctx_len = 0
            else:
                ctx_len = min(t0, W - cur_k)
                if t0 == 0:
                    inp_window = torch.cat([bos, tgt_gpu[:, :-1]], dim=1) if cur_k > 1 else bos
                    prefix_gpu = bos[:, :0]
                else:
                    prefix_gpu = streams_t[:, t0 - ctx_len : t0].to(device, non_blocking=True)
                    inp_window = torch.cat([prefix_gpu, tgt_gpu[:, :-1]], dim=1) if cur_k > 1 else prefix_gpu

            # Step A: Causal forward pass BEFORE seeing targets
            need_train = (cur_k >= 2 or t0 > 0) and (args.lr_muon > 0.0 or args.lr_adam > 0.0)
            tr_logits = None
            new_mem = None
            if args.exact_kv:
                model.eval()
                with torch.no_grad():
                    if M > 0:
                        logits_list, hidden_list = [], []
                        prev_tok = bos if t0 == 0 else streams_t[:, t0 - 1 : t0].to(device)
                        for s in range(cur_k):
                            cur_m = 0 if txl_step_mem[0][0] is None else txl_step_mem[0][0].size(2)
                            with torch.amp.autocast("cuda", dtype=kv_dtype, enabled=(device.type == "cuda" and kv_dtype != torch.float32)):
                                lg, hd, txl_step_mem = model.forward_txl(prev_tok, txl_step_mem, M, attn_mask=get_txl_mask(1, cur_m))
                            logits_list.append(lg)
                            hidden_list.append(hd)
                            prev_tok = tgt_gpu[:, s : s + 1]
                        logits = torch.cat(logits_list, dim=1)
                        hidden = torch.cat(hidden_list, dim=1)
                    else:
                        kv = model.alloc_kv_cache(B, max(1, ctx_len + cur_k), device=device, dtype=kv_dtype)
                        if t0 == 0:
                            prev_tok = bos
                            start_pos = 0
                        else:
                            if ctx_len > 1:
                                with torch.amp.autocast("cuda", dtype=kv_dtype, enabled=(device.type == "cuda" and kv_dtype != torch.float32)):
                                    model.forward_kv(prefix_gpu[:, :-1], kv, 0)
                            prev_tok = prefix_gpu[:, -1:]
                            start_pos = ctx_len - 1
                        logits_list, hidden_list = [], []
                        for s in range(cur_k):
                            with torch.amp.autocast("cuda", dtype=kv_dtype, enabled=(device.type == "cuda" and kv_dtype != torch.float32)):
                                lg, hd = model.forward_kv(prev_tok, kv, start_pos + s)
                            logits_list.append(lg)
                            hidden_list.append(hd)
                            prev_tok = tgt_gpu[:, s : s + 1]
                        logits = torch.cat(logits_list, dim=1)
                        hidden = torch.cat(hidden_list, dim=1)
            else:
                model.train()
                with torch.set_grad_enabled(need_train):
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        if M > 0:
                            cur_m = 0 if txl_mem[0][0] is None else txl_mem[0][0].size(2)
                            tr_logits, tr_hidden, new_mem = model.forward_txl(
                                inp_window, txl_mem, M, attn_mask=get_txl_mask(cur_k, cur_m)
                            )
                        else:
                            tr_logits, tr_hidden = model(inp_window, last_k=cur_k)
                    logits = tr_logits.detach()
                    hidden = tr_hidden.detach()

            # Step B: Mixing + Scoring + rANS encode
            logits_base = logits.float()
            if fast_head is not None:
                with torch.no_grad():
                    logits_eff = logits_base + fast_head.predict_logits(hidden)
            else:
                logits_eff = logits_base
            probs_tf = F.softmax(logits_eff, dim=-1)  # [B, cur_k, V]
            p_tf_tgt = probs_tf.gather(2, tgt_gpu.unsqueeze(-1)).squeeze(-1).clamp_min(1e-12)
            total_tf_nats += float((-torch.log(p_tf_tgt) * valid_mask).sum().item())

            if args.use_ctx:
                assert ctx_engine is not None and mixer is not None
                N = B * cur_k
                if sem_cache is not None:
                    if args.exact_kv:
                        st_list, ss_list = [], []
                        for s in range(cur_k):
                            st_s, ss_s = sem_cache.query_topk(hidden[:, s : s + 1, :])
                            if st_s is None:
                                st_list = None
                                break
                            st_list.append(st_s)
                            ss_list.append(ss_s)
                        if st_list is not None:
                            # stack [B, cur_k, S] -> reshape [B*cur_k, S]
                            sem_toks = torch.stack(st_list, dim=1).reshape(N, -1)
                            sem_sims = torch.stack(ss_list, dim=1).reshape(N, -1)
                        else:
                            sem_toks, sem_sims = None, None
                    else:
                        sem_toks, sem_sims = sem_cache.query_topk(hidden)
                else:
                    sem_toks, sem_sims = None, None

                mt_np, ct_np, cp_np, ft_np = ctx_engine.step_chunk(
                    tgt_cpu.numpy().astype(np.uint16), valid_np
                )
                match_tok_g = torch.from_numpy(mt_np).to(device=device, dtype=torch.int64).reshape(N)
                ppm_toks_g = torch.from_numpy(ct_np).to(device=device, dtype=torch.int64).reshape(N, -1)
                ppm_probs_g = torch.from_numpy(cp_np).to(device=device, dtype=torch.float32).reshape(N, -1)
                ctx_feats_g = torch.from_numpy(ft_np).to(device=device, dtype=torch.float32).reshape(N, 8)
                probs_tf_flat = probs_tf.reshape(N, V)

                if enc_handle is not None:
                    probs_dense, (sg, mg, pg) = mixer.predict_dense(
                        probs_tf_flat, sem_toks, sem_sims, match_tok_g, ppm_toks_g, ppm_probs_g, ctx_feats_g
                    )
                    probs_dense = probs_dense * ((1048576.0 - V) / 1048576.0) + (1.0 / 1048576.0)
                    probs_bkv = probs_dense.reshape(B, cur_k, V)
                    p_tgt = probs_bkv.gather(2, tgt_gpu.unsqueeze(-1)).squeeze(-1)
                    probs_sbv = np.ascontiguousarray(probs_bkv.transpose(0, 1).cpu().numpy(), dtype=np.float32)
                    rc = dll.p3_enc_push_chunk(
                        enc_handle, t0, cur_k, probs_sbv.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                    )
                    if rc != 0:
                        raise RuntimeError(f"p3_enc_push_chunk failed: {rc}")
                    mixer.step_score_and_update(
                        probs_tf_flat, sem_toks, sem_sims, match_tok_g, ppm_toks_g, ppm_probs_g, ctx_feats_g,
                        tgt_gpu.reshape(N), valid_mask.reshape(N), train=True,
                    )
                else:
                    p_y, (sg, mg, pg) = mixer.step_score_and_update(
                        probs_tf_flat, sem_toks, sem_sims, match_tok_g, ppm_toks_g, ppm_probs_g, ctx_feats_g,
                        tgt_gpu.reshape(N), valid_mask.reshape(N), train=True,
                    )
                    p_tgt = (p_y.reshape(B, cur_k) * ((1048576.0 - V) / 1048576.0)) + (1.0 / 1048576.0)
                sem_gate_acc += sg
                match_gate_acc += mg
                ppm_gate_acc += pg
            else:
                with torch.no_grad():
                    probs = probs_tf
                    if sem_cache is not None:
                        if args.exact_kv:
                            mixed_steps = []
                            sg_sum = 0.0
                            for s in range(cur_k):
                                ps, sgs = sem_cache.query_and_mix(
                                    hidden[:, s : s + 1, :], probs[:, s : s + 1, :],
                                    alpha=args.alpha_sem, inv_temp=args.sem_temp,
                                )
                                mixed_steps.append(ps)
                                sg_sum += sgs
                            probs = torch.cat(mixed_steps, dim=1)
                            sem_gate_acc += sg_sum / cur_k
                        else:
                            probs, sg = sem_cache.query_and_mix(
                                hidden, probs, alpha=args.alpha_sem, inv_temp=args.sem_temp
                            )
                            sem_gate_acc += sg
                    if match_cache is not None:
                        probs, mg = match_cache.predict_and_update_chunk(
                            tgt_cpu.numpy().astype(np.uint16), probs,
                            match_weight=args.match_weight, valid_bk=valid_np,
                        )
                        match_gate_acc += mg

                    probs = probs * ((1048576.0 - V) / 1048576.0) + (1.0 / 1048576.0)
                    p_tgt = probs.gather(2, tgt_gpu.unsqueeze(-1)).squeeze(-1)
                    if enc_handle is not None:
                        probs_sbv = np.ascontiguousarray(probs.transpose(0, 1).cpu().numpy(), dtype=np.float32)
                        rc = dll.p3_enc_push_chunk(
                            enc_handle, t0, cur_k, probs_sbv.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                        )
                        if rc != 0:
                            raise RuntimeError(f"p3_enc_push_chunk failed: {rc}")

            total_nats += float((-torch.log(p_tgt.clamp_min(1e-12)) * valid_mask).sum().item())
            total_coded_toks += int(valid_mask.sum().item())

            # Step C: Causal updates AFTER scoring/coding chunk
            if fast_head is not None:
                fast_head.update(hidden, logits_base, tgt_gpu, valid_mask)
            if sem_cache is not None:
                sem_cache.update(hidden, tgt_gpu, valid_mask)

            if need_train:
                model.train()
                opt.zero_grad()
                train_targets = torch.where(valid_mask, tgt_gpu, torch.full_like(tgt_gpu, -100))
                if tr_logits is None:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        if M > 0:
                            cur_m = 0 if txl_mem[0][0] is None else txl_mem[0][0].size(2)
                            tr_logits, _, new_mem = model.forward_txl(
                                inp_window, txl_mem, M, attn_mask=get_txl_mask(cur_k, cur_m)
                            )
                        else:
                            tr_logits, _ = model(inp_window, last_k=cur_k)
                loss = F.cross_entropy(tr_logits.float().reshape(-1, V), train_targets.reshape(-1), ignore_index=-100)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            elif M > 0 and new_mem is None:
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    cur_m = 0 if txl_mem[0][0] is None else txl_mem[0][0].size(2)
                    _, _, new_mem = model.forward_txl(inp_window, txl_mem, M, attn_mask=get_txl_mask(cur_k, cur_m))

            if M > 0:
                txl_mem = new_mem

            chunks_done += 1
            if chunks_done % args.log_every == 0 or t1 == max_slen:
                dt = time.time() - t_start_wall
                comp_bytes = total_nats / math.log(2.0) / 8.0
                tf_bytes = total_tf_nats / math.log(2.0) / 8.0
                scale_raw = raw_bytes_approx * (total_coded_toks / max(1, n_tok))
                bpb = comp_bytes * 8.0 / max(1.0, scale_raw)
                tf_bpb = tf_bytes * 8.0 / max(1.0, scale_raw)
                pct = 100.0 * total_coded_toks / max(1, n_tok)
                proj_mb = comp_bytes * (n_tok / max(1, total_coded_toks)) / 1e6
                g_str = (
                    f"sem={sem_gate_acc/chunks_done:.3f} m={match_gate_acc/chunks_done:.3f} ppm={ppm_gate_acc/chunks_done:.3f}"
                    if args.use_ctx
                    else f"sem_g={sem_gate_acc/chunks_done:.3f} m_g={match_gate_acc/chunks_done:.3f}"
                )
                print(
                    f"  [{pct:5.1f}% | {total_coded_toks:9,d} tok | {dt:6.1f}s ({total_coded_toks/1e3/max(1e-3,dt):6.1f} ktok/s)] "
                    f"tf_bpb={tf_bpb:.3f} mix_bpb={bpb:.3f} | proj_art={proj_mb:.3f} MB | {g_str}",
                    flush=True,
                )

        if enc_handle is not None:
            final_sz = dll.p3_enc_finish(enc_handle)
            print(f"Real .p3n compressed size: {final_sz:,} bytes ({final_sz*8.0/raw_bytes_approx:.4f} bpb)")
    finally:
        if ctx_engine is not None:
            ctx_engine.close()


def run_decode(args):
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    dll = load_p3_dll()
    c_B = ctypes.c_uint32()
    c_V = ctypes.c_uint32()
    c_ntok = ctypes.c_uint64()
    c_nart = ctypes.c_uint64()
    c_slen = (ctypes.c_uint64 * 256)()
    c_max_slen = ctypes.c_uint64()

    dec_handle = dll.p3_dec_create(
        args.decode_in.encode("utf-8"), ctypes.c_float(0.0),
        ctypes.byref(c_B), ctypes.byref(c_V), ctypes.byref(c_ntok),
        ctypes.byref(c_nart), c_slen, ctypes.byref(c_max_slen),
    )
    if not dec_handle:
        raise RuntimeError("p3_dec_create failed")

    B = int(c_B.value)
    V = int(c_V.value)
    max_slen = int(c_max_slen.value)
    slen = np.array([c_slen[b] for b in range(B)], dtype=np.int64)
    slen_t = torch.from_numpy(slen).to(device)
    K = args.chunk
    W = args.window
    M = args.txl_mem

    args.vocab_size = V
    args.batch = B
    model, opt, cfg, _ = build_model_and_opt(args, device)
    sem_enabled = (args.alpha_sem > 0.0) or args.use_ctx
    if not sem_enabled:
        sem_cache = None
    elif args.per_stream_sem > 0:
        sem_cache = PerStreamSemCache(
            cfg["d_model"], B=B, d_key=64, cap_per_stream=args.per_stream_sem, topk=args.sem_topk,
            device=device, deterministic_topk=True,
        )
    else:
        sem_cache = GPUSemCache(
            cfg["d_model"], d_key=64, capacity=args.sem_cap, topk=args.sem_topk,
            device=device, deterministic_topk=True,
        )
    fast_head = (
        PerStreamFastHead(
            B=B, d_model=cfg["d_model"], vocab_size=V, rank=args.fast_head_rank,
            lr=args.fast_head_lr, decay=args.fast_head_decay, device=device,
        )
        if args.fast_head_rank > 0
        else None
    )
    ctx_engine = P3CtxWrapper(B, vocab_size=V, max_cand=8) if args.use_ctx else None
    mixer = OnlineAdaptiveMixer(lr=args.mixer_lr).to(device) if args.use_ctx else None
    match_cache = OnlineTokenMatchCache(B, vocab_size=V) if (not args.use_ctx and args.match_weight > 0.0) else None

    kv_dtype = torch.float32 if args.exact_fp32 else torch.bfloat16
    streams_cpu = torch.zeros((B, max_slen), dtype=torch.int64)
    bos = torch.ones((B, 1), dtype=torch.int64, device=device)
    out_toks_c = (ctypes.c_uint16 * B)()

    txl_mem = model.alloc_txl_mem() if M > 0 else None
    txl_step_mem = model.alloc_txl_mem() if M > 0 else None
    mask_cache: dict[tuple[int, int], torch.Tensor] = {}

    def get_txl_mask(k_len: int, m_len: int) -> torch.Tensor:
        key = (k_len, m_len)
        mk = mask_cache.get(key)
        if mk is None:
            mk = torch.ones(k_len, m_len + k_len, device=device, dtype=torch.bool).tril(diagonal=m_len)
            mask_cache[key] = mk
        return mk

    t0_wall = time.time()
    try:
        for t0 in range(0, max_slen, K):
            t1 = min(max_slen, t0 + K)
            cur_k = t1 - t0
            ctx_len = 0 if M > 0 else min(t0, W - cur_k)

            model.eval()
            kv = None if M > 0 else model.alloc_kv_cache(B, max(1, ctx_len + cur_k), device=device, dtype=kv_dtype)
            with torch.no_grad():
                if M > 0:
                    prev_tok = bos if t0 == 0 else streams_cpu[:, t0 - 1 : t0].to(device)
                elif t0 == 0:
                    prev_tok = bos
                    start_pos = 0
                    prefix_gpu = bos[:, :0]
                else:
                    prefix_gpu = streams_cpu[:, t0 - ctx_len : t0].to(device)
                    if ctx_len > 1:
                        with torch.amp.autocast("cuda", dtype=kv_dtype, enabled=(device.type == "cuda" and kv_dtype != torch.float32)):
                            model.forward_kv(prefix_gpu[:, :-1], kv, 0)
                    prev_tok = prefix_gpu[:, -1:]
                    start_pos = ctx_len - 1

                hidden_list = []
                base_logits_list = []
                probs_tf_list = []
                sem_tok_list, sem_sim_list = [], []
                mt_list, ct_list, cp_list, ft_list = [], [], [], []
                decoded_chunk = torch.zeros((B, cur_k), dtype=torch.int64, device=device)

                for s in range(cur_k):
                    with torch.amp.autocast("cuda", dtype=kv_dtype, enabled=(device.type == "cuda" and kv_dtype != torch.float32)):
                        if M > 0:
                            cur_m = 0 if txl_step_mem[0][0] is None else txl_step_mem[0][0].size(2)
                            lg, hd, txl_step_mem = model.forward_txl(prev_tok, txl_step_mem, M, attn_mask=get_txl_mask(1, cur_m))
                        else:
                            lg, hd = model.forward_kv(prev_tok, kv, start_pos + s)
                    hidden_list.append(hd)
                    lg_f = lg.float()
                    base_logits_list.append(lg_f)
                    if fast_head is not None:
                        lg_eff = lg_f + fast_head.predict_logits(hd)
                    else:
                        lg_eff = lg_f
                    probs_tf_s = F.softmax(lg_eff, dim=-1)  # [B, 1, V]
                    step_val_np = ((t0 + s) < slen).astype(np.uint8)

                    if args.use_ctx:
                        assert ctx_engine is not None and mixer is not None
                        probs_tf_list.append(probs_tf_s.squeeze(1))
                        st_s, ss_s = sem_cache.query_topk(hd) if sem_cache is not None else (None, None)
                        sem_tok_list.append(st_s)
                        sem_sim_list.append(ss_s)
                        mt_s, ct_s, cp_s, ft_s = ctx_engine.predict_step()
                        mt_s_cp, ct_s_cp, cp_s_cp, ft_s_cp = mt_s.copy(), ct_s.copy(), cp_s.copy(), ft_s.copy()
                        mt_list.append(mt_s_cp); ct_list.append(ct_s_cp); cp_list.append(cp_s_cp); ft_list.append(ft_s_cp)

                        probs_s, _ = mixer.predict_dense(
                            probs_tf_s.squeeze(1), st_s, ss_s,
                            torch.from_numpy(mt_s_cp).to(device=device, dtype=torch.int64),
                            torch.from_numpy(ct_s_cp).to(device=device, dtype=torch.int64),
                            torch.from_numpy(cp_s_cp).to(device=device, dtype=torch.float32),
                            torch.from_numpy(ft_s_cp).to(device=device, dtype=torch.float32),
                        )
                        probs_s = probs_s * ((1048576.0 - V) / 1048576.0) + (1.0 / 1048576.0)
                        pr_np = np.ascontiguousarray(probs_s.cpu().numpy(), dtype=np.float32)
                    else:
                        probs = probs_tf_s
                        if sem_cache is not None:
                            probs, _ = sem_cache.query_and_mix(hd, probs, alpha=args.alpha_sem, inv_temp=args.sem_temp)
                        if match_cache is not None:
                            pt, pg = match_cache.predict_step(args.match_weight)
                            gates_t = torch.from_numpy(pg).to(device).view(B, 1, 1)
                            toks_t = torch.from_numpy(pt).to(device).view(B, 1, 1)
                            probs = probs * (1.0 - gates_t)
                            probs.scatter_add_(2, toks_t, gates_t)
                        probs = probs * ((1048576.0 - V) / 1048576.0) + (1.0 / 1048576.0)
                        pr_np = np.ascontiguousarray(probs.squeeze(1).cpu().numpy(), dtype=np.float32)

                    rc = dll.p3_dec_step_probs(
                        dec_handle, t0 + s, pr_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), out_toks_c
                    )
                    if rc != 0:
                        raise RuntimeError(f"p3_dec_step_probs failed: {rc}")

                    dec_np = np.ctypeslib.as_array(out_toks_c).copy()
                    if args.use_ctx:
                        ctx_engine.update_step(dec_np, step_val_np)
                    elif match_cache is not None:
                        match_cache.update_step(dec_np, step_val_np)
                    dec_t = torch.from_numpy(dec_np.astype(np.int64)).to(device)
                    decoded_chunk[:, s] = dec_t
                    streams_cpu[:, t0 + s] = torch.from_numpy(dec_np.astype(np.int64))
                    prev_tok = dec_t.unsqueeze(1)

                hidden = torch.cat(hidden_list, dim=1)

            valid_mask = (torch.arange(t0, t1, device=device).unsqueeze(0) < slen_t.unsqueeze(1))
            if args.use_ctx:
                N = B * cur_k
                probs_tf_flat = torch.stack(probs_tf_list, dim=1).reshape(N, V)
                if sem_tok_list[0] is not None:
                    sem_toks = torch.stack(sem_tok_list, dim=1).reshape(N, -1)
                    sem_sims = torch.stack(sem_sim_list, dim=1).reshape(N, -1)
                else:
                    sem_toks, sem_sims = None, None
                mixer.step_score_and_update(
                    probs_tf_flat, sem_toks, sem_sims,
                    torch.from_numpy(np.stack(mt_list, axis=1)).to(device=device, dtype=torch.int64).reshape(N),
                    torch.from_numpy(np.stack(ct_list, axis=1)).to(device=device, dtype=torch.int64).reshape(N, -1),
                    torch.from_numpy(np.stack(cp_list, axis=1)).to(device=device, dtype=torch.float32).reshape(N, -1),
                    torch.from_numpy(np.stack(ft_list, axis=1)).to(device=device, dtype=torch.float32).reshape(N, 8),
                    decoded_chunk.reshape(N), valid_mask.reshape(N), train=True,
                )

            if fast_head is not None:
                base_logits_chunk = torch.cat(base_logits_list, dim=1)
                fast_head.update(hidden, base_logits_chunk, decoded_chunk, valid_mask)

            if sem_cache is not None:
                sem_cache.update(hidden, decoded_chunk, valid_mask)

            if M > 0:
                prev_tok_gpu = bos if t0 == 0 else streams_cpu[:, t0 - 1 : t0].to(device)
                inp_window = torch.cat([prev_tok_gpu, decoded_chunk[:, :-1]], dim=1) if cur_k > 1 else prev_tok_gpu
            elif t0 == 0:
                inp_window = torch.cat([bos, decoded_chunk[:, :-1]], dim=1) if cur_k > 1 else bos
            else:
                inp_window = torch.cat([prefix_gpu, decoded_chunk[:, :-1]], dim=1) if cur_k > 1 else prefix_gpu

            if (cur_k >= 2 or t0 > 0) and (args.lr_muon > 0.0 or args.lr_adam > 0.0):
                model.train()
                opt.zero_grad()
                train_targets = torch.where(valid_mask, decoded_chunk, torch.full_like(decoded_chunk, -100))
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    if M > 0:
                        cur_m = 0 if txl_mem[0][0] is None else txl_mem[0][0].size(2)
                        tr_logits, _, txl_mem = model.forward_txl(inp_window, txl_mem, M, attn_mask=get_txl_mask(cur_k, cur_m))
                    else:
                        tr_logits, _ = model(inp_window, last_k=cur_k)
                loss = F.cross_entropy(tr_logits.float().reshape(-1, V), train_targets.reshape(-1), ignore_index=-100)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            elif M > 0 and (args.lr_muon > 0.0 or args.lr_adam > 0.0):
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    cur_m = 0 if txl_mem[0][0] is None else txl_mem[0][0].size(2)
                    _, _, txl_mem = model.forward_txl(inp_window, txl_mem, M, attn_mask=get_txl_mask(cur_k, cur_m))

        rc = dll.p3_dec_finish(dec_handle, args.decode_out.encode("utf-8"))
        if rc != 0:
            raise RuntimeError(f"p3_dec_finish failed: {rc}")
        print(f"Decoded {c_ntok.value:,} tokens in {time.time()-t0_wall:.2f}s -> {args.decode_out}")
    finally:
        if ctx_engine is not None:
            ctx_engine.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("input_u16", nargs="?")
    p.add_argument("--arch", choices=list(MODEL_CONFIGS.keys()), default="small")
    p.add_argument("--opt", choices=["muon", "adamw"], default="muon")
    p.add_argument("--lr-muon", type=float, default=0.015)
    p.add_argument("--lr-adam", type=float, default=3e-3)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--decay-tau", type=float, default=400.0)
    p.add_argument("--min-lr-ratio", type=float, default=0.15)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--beta2", type=float, default=0.99)
    p.add_argument("--partition", choices=["block", "rr"], default="block")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--window", type=int, default=512)
    p.add_argument("--chunk", type=int, default=128)
    p.add_argument("--txl-mem", type=int, default=0)
    p.add_argument("--vocab-size", type=int, default=16384)
    p.add_argument("--alpha-sem", type=float, default=0.15)
    p.add_argument("--sem-cap", type=int, default=32768)
    p.add_argument("--per-stream-sem", type=int, default=0)
    p.add_argument("--sem-topk", type=int, default=8)
    p.add_argument("--sem-temp", type=float, default=16.0)
    p.add_argument("--match-weight", type=float, default=0.25)
    p.add_argument("--use-ctx", action="store_true")
    p.add_argument("--mixer-lr", type=float, default=0.015)
    p.add_argument("--fast-head-rank", type=int, default=0)
    p.add_argument("--fast-head-lr", type=float, default=0.03)
    p.add_argument("--fast-head-decay", type=float, default=0.99)
    p.add_argument("--raw-bytes", type=int, default=0)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--init-ckpt", type=str, default="")
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--encode-out", type=str, default="")
    p.add_argument("--decode-in", type=str, default="")
    p.add_argument("--decode-out", type=str, default="")
    p.add_argument("--exact-kv", action="store_true")
    p.add_argument("--exact-fp32", action="store_true")
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()

    if os.name == "nt":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        if args.decode_in:
            run_decode(args)
        else:
            if not args.input_u16:
                raise SystemExit("Need input_u16")
            run_encode_or_eval(args)
    finally:
        if os.name == "nt":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__ == "__main__":
    main()
