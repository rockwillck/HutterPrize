#!/usr/bin/env python3
"""Verify exact .c5 load (int mismatch == 0), fast batched GPU QAT fwd+bwd speed/VRAM on Radeon 8060S, and .c5 round-trip."""
import os
os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
import dataclasses
import json
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.dirname(HERE)
SRC_REPO = os.path.join(WORK, "cmix-neif-src")
TRAIN_TF = os.path.join(SRC_REPO, "training", "tf")

PATHS = [
    os.path.join(HERE, "fla_shim"),
    os.path.join(TRAIN_TF, "tree_upstream"),
    os.path.join(TRAIN_TF, "tree_overlay"),
    os.path.join(TRAIN_TF, "3_train"),
    os.path.join(TRAIN_TF, "3_train", "tree"),
    os.path.join(TRAIN_TF, "3_train", "export"),
    os.path.join(TRAIN_TF, "3_train", "export", "export4"),
    os.path.join(TRAIN_TF, "3_train", "export", "np2"),
]
for p in reversed(PATHS):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ["TFT_TREE"] = os.path.join(TRAIN_TF, "tree_overlay")
os.environ["TFT_GEOMETRY"] = "poc8m_w2048"
os.environ["ZCTX_ARM"] = "pkd"
os.environ["ZCTX_SEED"] = "20260901"
os.environ["PK_LAST_X0ROW"] = "1"
os.environ["PK_REDIRMERGE"] = "1"
os.environ["PK_SLOT_DIM"] = "16"

import numpy as np
import torch

import arch
import rx3a

C5_IN = os.path.join(SRC_REPO, "weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5")
CFG_PATH = os.path.join(HERE, "cfg_rocm_qat.json")
OUT_DIR = os.path.join(HERE, "roundtrip_out")
os.makedirs(OUT_DIR, exist_ok=True)


def step1_container_to_tch():
    import np2_container
    unpacked_v5 = os.path.join(OUT_DIR, "shipped_unpacked_v5.c5")
    if not os.path.exists(unpacked_v5):
        print("=== Step 0: Unpack NP2 -> v5 ===", flush=True)
        es = np2_container.read_container(C5_IN)
        blob = np2_container.encode_plain(es, True)
        with open(unpacked_v5, "wb") as f:
            f.write(blob)
        print(f"Unpacked {len(es)} tensors -> {unpacked_v5} ({len(blob):,} B)", flush=True)

    strict_tch = os.path.join(OUT_DIR, "strict_fp32.tch")
    warm_tch = os.path.join(OUT_DIR, "warm_bf16.tch")
    qrow_npz = os.path.join(OUT_DIR, "qrow.npz")
    rep_json = os.path.join(OUT_DIR, "conv_report.json")
    if not (os.path.exists(strict_tch) and os.path.exists(qrow_npz)):
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(PATHS)
        cmd = [
            sys.executable,
            os.path.join(TRAIN_TF, "3_train", "container_to_tch.py"),
            "--container", unpacked_v5,
            "--cfg", CFG_PATH,
            "--strict", strict_tch,
            "--warm", warm_tch,
            "--qrow", qrow_npz,
            "--report", rep_json,
        ]
        print("=== Step 1: container_to_tch ===", flush=True)
        t0 = time.time()
        r = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if r.returncode != 0:
            print("STDOUT:", r.stdout)
            print("STDERR:", r.stderr)
            r.check_returncode()
        print(r.stdout.strip(), flush=True)
        rep = json.load(open(rep_json))
        assert rep["int_check"]["mismatch"] == 0, f"int_check mismatch: {rep['int_check']}"
        print(f"container_to_tch OK in {time.time()-t0:.1f}s: int_check={rep['int_check']}", flush=True)
    else:
        print("=== Step 1: Reusing verified strict_fp32.tch + qrow.npz ===", flush=True)
    return strict_tch, qrow_npz


def step2_gpu_benchmark(strict_tch, qrow_npz):
    print("\n=== Step 2: Batched GPU QAT fwd+bwd benchmark on Radeon 8060S (AOTriton=1, shift-add conv, C=64 KDA) ===", flush=True)
    cfgj = json.load(open(CFG_PATH))
    dev = torch.device("cuda")

    configs = [
        (False, 4, 2048),
        (False, 8, 2048),
        (False, 16, 2048),
        (True, 16, 2048),
    ]
    for ckpt_grad in (False, True):
        cfgj_run = json.loads(json.dumps(cfgj))
        cfgj_run["overrides"] = dict(cfgj["overrides"])
        # For fixed-length T=2048 batched chunks, window_size=None hits sdpa(is_causal=True, attn_mask=None)
        # which has exact receptive field <= 2048 AND triggers fused AOTriton FlashAttention!
        cfgj_run["overrides"]["window_size"] = None
        raw, cfg = rx3a.build_model(cfgj_run, "qat", dev, main=False)
        raw.cfg = dataclasses.replace(raw.cfg, gradient_checkpointing=ckpt_grad)
        for b in raw.blocks:
            b.cfg = raw.cfg
        rx3a.load_init(raw, strict_tch, strict=False, device=dev, main=False)
        rx3a.install_mixed(raw, qrow_npz, main=False)
        raw.train()

        for cg, B, T in configs:
            if cg != ckpt_grad:
                continue
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)
            tok = torch.randint(0, 208, (B, T), device=dev, dtype=torch.int64)
            p1 = torch.roll(tok, 1, dims=1); p1[:, 0] = 216
            p2 = torch.roll(tok, 2, dims=1); p2[:, :2] = 216
            x_pack = tok | (p1 << 8) | (p2 << 16) | (208 << 24)
            y_tok = torch.randint(0, 208, (B, T), device=dev, dtype=torch.int64)
            pri = torch.full((B, T, 208), 1.0 / 208.0, device=dev, dtype=torch.float16)
            mask = torch.ones((B, T), device=dev, dtype=torch.bool)

            def run_one():
                for p in raw.parameters():
                    p.grad = None
                loss = raw(
                    input_tokens=x_pack,
                    priors=pri,
                    loss_mask=mask,
                    output_tokens=y_tok,
                    cumulative_sequence_lengths=None,
                )
                loss.backward()
                return float(loss.item())

            try:
                _ = run_one()
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                n_it = 3
                for _ in range(n_it):
                    lval = run_one()
                torch.cuda.synchronize()
                dt = (time.perf_counter() - t0) / n_it
                vram_gb = torch.cuda.max_memory_allocated(dev) / (1024 ** 3)
                toks = B * T
                print(
                    f"ckpt={str(ckpt_grad):5s} B={B:2d} T={T}: {dt*1000:7.1f} ms/step, "
                    f"{toks/dt:8,.0f} tok/s, peak_VRAM={vram_gb:.2f} GiB",
                    flush=True,
                )
            except Exception as e:
                print(f"ckpt={ckpt_grad} B={B} T={T} FAILED: {e!r}", flush=True)
        del raw


def step3_export_roundtrip(strict_tch, qrow_npz):
    print("\n=== Step 3: Export .c5 round-trip ===", flush=True)
    fake_pkg = os.path.join(OUT_DIR, "fake_pkg")
    os.makedirs(fake_pkg, exist_ok=True)
    meta = {
        "arme": [
            "paket", "match", "z3", "z3_klein", "z3_quelle2", "z3_wahl2",
            "block2", "syn", "alias", "a2", "a2n", "x0row", "redirmerge",
            "okb_alias", "census", "censwert", "textanfang7", "autart2",
            "autokb3", "textform7",
        ]
    }
    json.dump(meta, open(os.path.join(fake_pkg, "dump-meta.json"), "w"), indent=1)

    cfg_exp = dict(json.load(open(CFG_PATH)))
    cfg_exp["phase"] = "fp32"
    cfg_exp["mixed"] = qrow_npz
    cfg_exp_path = os.path.join(OUT_DIR, "cfg_export.json")
    json.dump(cfg_exp, open(cfg_exp_path, "w"), indent=1)

    exp_dir = os.path.join(OUT_DIR, "exported")
    os.makedirs(exp_dir, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(PATHS)
    env["EXPORT_DEVICE"] = "cpu"
    env["PK_DUMP_DIR"] = fake_pkg

    r = subprocess.run(
        [sys.executable, os.path.join(TRAIN_TF, "3_train", "export", "export_v3_ar.py"), cfg_exp_path, strict_tch, exp_dir],
        env=env, capture_output=True, text=True,
    )
    if r.returncode != 0:
        print("STDOUT:", r.stdout)
        print("STDERR:", r.stderr)
        r.check_returncode()
    print(r.stdout.strip(), flush=True)

    raw_bin = os.path.join(exp_dir, "weights-poc8m_w2048.bin")
    bf16_bin = os.path.join(exp_dir, "weights.bf16.bin")
    c3_path = os.path.join(exp_dir, "weights.c3")
    c4_path = os.path.join(exp_dir, "weights.c4")
    c5_path = os.path.join(exp_dir, "weights.c5")
    np2_path = os.path.join(exp_dir, "weights_np2.c5")
    for p in (bf16_bin, c3_path, c4_path, c5_path, np2_path):
        if os.path.exists(p):
            os.remove(p)

    exp4 = os.path.join(TRAIN_TF, "3_train", "export", "export4")
    np2p = os.path.join(TRAIN_TF, "3_train", "export", "np2", "np2_container.py")

    for cmd in [
        [sys.executable, os.path.join(exp4, "wpack2_bf16.py"), raw_bin, bf16_bin],
        [sys.executable, os.path.join(exp4, "weights_compress_v3.py"), "compress3", bf16_bin, c3_path],
        [sys.executable, os.path.join(exp4, "convert_container_v4.py"), c3_path, c4_path],
        [sys.executable, os.path.join(exp4, "convert_container_v5.py"), c4_path, c5_path],
        [sys.executable, np2p, "np", c5_path, np2_path, "k", "fw", "np2", "dead"],
    ]:
        res = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if res.returncode != 0:
            print("CMD FAILED:", cmd)
            print("STDOUT:", res.stdout)
            print("STDERR:", res.stderr)
            res.check_returncode()
        if res.stdout.strip():
            print(" ->", res.stdout.strip().splitlines()[-1], flush=True)

    orig_sz = os.path.getsize(C5_IN)
    new_sz = os.path.getsize(np2_path)
    print(f"Original .c5: {orig_sz:,} B | Round-trip NP2 .c5: {new_sz:,} B | diff={new_sz - orig_sz:+,} B", flush=True)


def main():
    strict_tch, qrow_npz = step1_container_to_tch()
    step2_gpu_benchmark(strict_tch, qrow_npz)
    step3_export_roundtrip(strict_tch, qrow_npz)


if __name__ == "__main__":
    main()
