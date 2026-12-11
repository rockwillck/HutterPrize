import os
os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
import numpy as np
import torch
import torch.nn.functional as F

from model_gqa import GPUSemCache, MuonAdamW, OnlineAdaptiveMixer, OnlineGQATransformer, P3CtxWrapper
from p3_neural_online import partition_round_robin_np


def run_trace(streams_np, slen, steps_total=96, K=32, M=64, V=16384):
    device = torch.device("cuda")
    B = streams_np.shape[0]
    torch.manual_seed(1337)
    model = OnlineGQATransformer(vocab_size=V, n_layers=2, d_model=128, n_heads=4, n_kv_heads=2, d_ff=256, max_seq=256).to(device)
    opt = MuonAdamW(model, lr_muon=0.02, lr_adam=3e-3, use_muon=True)
    sem_cache = GPUSemCache(128, d_key=32, capacity=4096, topk=4, device=device)
    ctx_engine = P3CtxWrapper(B, vocab_size=V, max_cand=8)
    mixer = OnlineAdaptiveMixer(lr=0.015).to(device)

    mem_kv = model.alloc_txl_mem()
    bos = torch.ones((B, 1), dtype=torch.int64, device=device)
    slen_t = torch.from_numpy(slen).to(device)
    streams_t = torch.from_numpy(streams_np.astype(np.int64))

    trace_p = []
    try:
        for t0 in range(0, steps_total, K):
            t1 = min(steps_total, t0 + K)
            cur_k = t1 - t0
            tgt_cpu = streams_t[:, t0:t1]
            tgt_gpu = tgt_cpu.to(device)
            valid_mask = torch.arange(t0, t1, device=device).unsqueeze(0) < slen_t.unsqueeze(1)
            valid_np = (np.arange(t0, t1)[None, :] < slen[:, None]).astype(np.uint8)
            prev_tok_gpu = bos if t0 == 0 else streams_t[:, t0 - 1 : t0].to(device)
            inp = torch.cat([prev_tok_gpu, tgt_gpu[:, :-1]], dim=1) if cur_k > 1 else prev_tok_gpu

            model.train()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=False):
                cur_m = 0 if mem_kv[0][0] is None else mem_kv[0][0].size(2)
                mask = torch.ones(cur_k, cur_m + cur_k, device=device, dtype=torch.bool).tril(diagonal=cur_m)
                tr_logits, tr_hidden, new_mem = model.forward_txl(inp, mem_kv, M, attn_mask=mask)

            probs_tf = F.softmax(tr_logits.detach().float(), dim=-1)
            sem_toks, sem_sims = sem_cache.query_topk(tr_hidden.detach())
            mt, ct, cp, ft = ctx_engine.step_chunk(tgt_cpu.numpy().astype(np.uint16), valid_np)

            N = B * cur_k
            mixed, _ = mixer.predict_dense(
                probs_tf.reshape(N, V),
                sem_toks,
                sem_sims,
                torch.from_numpy(mt).to(device=device, dtype=torch.int64).reshape(N),
                torch.from_numpy(ct).to(device=device, dtype=torch.int64).reshape(N, -1),
                torch.from_numpy(cp).to(device=device, dtype=torch.float32).reshape(N, -1),
                torch.from_numpy(ft).to(device=device, dtype=torch.float32).reshape(N, 8),
            )
            trace_p.append(mixed.reshape(B, cur_k, V).cpu())

            mixer.step_score_and_update(
                probs_tf.reshape(N, V),
                sem_toks,
                sem_sims,
                torch.from_numpy(mt).to(device=device, dtype=torch.int64).reshape(N),
                torch.from_numpy(ct).to(device=device, dtype=torch.int64).reshape(N, -1),
                torch.from_numpy(cp).to(device=device, dtype=torch.float32).reshape(N, -1),
                torch.from_numpy(ft).to(device=device, dtype=torch.float32).reshape(N, 8),
                tgt_gpu.reshape(N),
                valid_mask.reshape(N),
                train=True,
            )
            sem_cache.update(tr_hidden.detach(), tgt_gpu, valid_mask)

            opt.zero_grad()
            tt = torch.where(valid_mask, tgt_gpu, torch.full_like(tgt_gpu, -100))
            loss = F.cross_entropy(tr_logits.float().reshape(-1, V), tt.reshape(-1), ignore_index=-100)
            loss.backward()
            opt.step()
            mem_kv = new_mem
    finally:
        ctx_engine.close()

    return torch.cat(trace_p, dim=1)  # [B, steps_total, V]


if __name__ == "__main__":
    toks = np.fromfile("_work/tok_64k.u16", dtype=np.uint16)
    B = 8
    streams, slen, _ = partition_round_robin_np(toks, B)
    steps = 96
    arr = np.zeros((B, steps), dtype=np.uint16)
    for b in range(B):
        k = min(steps, int(slen[b]))
        arr[b, :k] = streams[b][:k]

    arr2 = arr.copy()
    cut = 75
    arr2[:, cut:] = (arr2[:, cut:] + 123) % 16384

    p1 = run_trace(arr, np.minimum(slen, steps), steps_total=steps)
    p2 = run_trace(arr2, np.minimum(slen, steps), steps_total=steps)
    diff_before = (p1[:, : cut + 1, :] - p2[:, : cut + 1, :]).abs().max().item()
    diff_after = (p1[:, cut + 1 :, :] - p2[:, cut + 1 :, :]).abs().max().item()
    print(f"E2E Causality (fp32): max_diff[<=cut {cut}] = {diff_before:.2e} | max_diff[>cut] = {diff_after:.4f}")
    assert diff_before < 1e-6, f"CAUSALITY LEAK: {diff_before}"
    print("E2E TXL + SemCache + p3_ctx + AdaptiveMixer CAUSALITY PASSED!")
