#!/usr/bin/env python3
"""Exact memmap loader for pkg_c40 matching zctx/dumpv2.py & zctx/zpdump.py contracts."""
from __future__ import annotations

import os
os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
os.environ.setdefault("TFT_GEOMETRY", "poc8m_w2048")
os.environ.setdefault("ZCTX_ARM", "pkd")
os.environ.setdefault("ZCTX_SEED", "20260901")
os.environ.setdefault("PK_LAST_X0ROW", "1")
os.environ.setdefault("PK_REDIRMERGE", "1")
os.environ.setdefault("PK_SLOT_DIM", "16")
import sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.dirname(HERE)
TRAIN_TF = os.path.join(WORK, "cmix-neif-src", "training", "tf")
for p in (
    os.path.join(HERE, "fla_shim"),
    os.path.join(TRAIN_TF, "tree_upstream"),
    os.path.join(TRAIN_TF, "tree_overlay"),
    os.path.join(TRAIN_TF, "2_package"),
):
    if p not in sys.path:
        sys.path.insert(0, p)

import dumpv2
from zctx import zpdump, zpaket


class C40Dataset:
    def __init__(self, pkg_dir: str | None = None, v: int = 208):
        self.pkg_dir = pkg_dir or os.path.join(WORK, "pkg_c40")
        self.v = v
        zpaket.set_vocabulary(v)
        self.daten, _, _ = dumpv2.lade(os.path.join(self.pkg_dir, "zeilen.dump"), mmap=True)
        self.doc_rows = np.fromfile(os.path.join(self.pkg_dir, "doc-rows.int64"), dtype=np.int64)
        self.doc_ziel = np.fromfile(os.path.join(self.pkg_dir, "doc-last-ziel.int32"), dtype=np.int32).astype(np.int64)
        self.tokens = np.fromfile(os.path.join(self.pkg_dir, "ppmd-bytes.uint8"), dtype=np.uint8)
        self.priors_mm = np.memmap(
            os.path.join(self.pkg_dir, "ppmd-probs.float16"),
            dtype=np.float16,
            mode="r",
            shape=(len(self.tokens), v),
        )
        self.prior0 = np.fromfile(os.path.join(self.pkg_dir, "z3-prior0.float16"), dtype=np.float16)
        self.n_docs = len(self.doc_ziel)
        assert len(self.doc_rows) == self.n_docs + 1

        # Deterministic 90/10 split: every 10th doc held out for validation, skipping doc 0..3 slot docs from val
        self.val_docs = [a for a in range(10, self.n_docs, 10)]
        self.train_docs = [a for a in range(self.n_docs) if a not in set(self.val_docs)]

    def doc_arrays(self, a: int):
        r0 = int(self.doc_rows[a])
        r1 = int(self.doc_rows[a + 1])
        f = dumpv2.felder(self.daten[r0:r1])
        L = r1 - r0
        dr = np.array([0, L], dtype=np.int64)
        ziel, ziel_tok, bewerte, _ = dumpv2.zielspalten(
            f, dr, self.v, doc_ziel=np.array([self.doc_ziel[a]]), strom_tok=self.tokens
        )
        prior_pos = dumpv2.priorziel(f, ziel)
        eingabe = zpdump.packe(f["tok"], f["p1"], f["p2"], f["mb"], f["mc"], 2)
        ps = np.where(prior_pos >= 0, prior_pos - 1, -1)
        valid = ps >= 0
        pri = np.array(self.priors_mm[np.where(valid, ps, 0)], dtype=np.float16, copy=True)
        if not valid.all():
            pri[~valid] = self.prior0
        return eingabe, ziel_tok, bewerte, pri

    def build_varlen_batches(self, doc_list: list[int], max_tokens: int = 4096, max_total_scored: int | None = None):
        """Pack whole/truncated documents into [1, T] micro-batches with exact cu_seqlens."""
        batches = []
        scored_acc = 0
        cur_x, cur_y, cur_m, cur_p = [], [], [], []
        cu = [0]
        cur_len = 0

        def flush():
            nonlocal cur_x, cur_y, cur_m, cur_p, cu, cur_len
            if cur_len == 0:
                return
            batches.append((
                torch.from_numpy(np.concatenate(cur_x))[None, :],
                torch.from_numpy(np.concatenate(cur_y))[None, :],
                torch.from_numpy(np.concatenate(cur_m))[None, :],
                torch.from_numpy(np.concatenate(cur_p, axis=0))[None, :],
                torch.tensor([cu], dtype=torch.int32),
            ))
            cur_x, cur_y, cur_m, cur_p = [], [], [], []
            cu = [0]
            cur_len = 0

        for a in doc_list:
            x, y, m, p = self.doc_arrays(a)
            L = len(x)
            # If single doc exceeds max_tokens, split into max_tokens slices cleanly (matches piece-cut logic)
            off = 0
            while off < L:
                take = min(max_tokens, L - off)
                if cur_len > 0 and cur_len + take > max_tokens:
                    flush()
                    if max_total_scored is not None and scored_acc >= max_total_scored:
                        return batches
                cur_x.append(x[off : off + take])
                cur_y.append(y[off : off + take])
                cur_m.append(m[off : off + take])
                cur_p.append(p[off : off + take])
                cur_len += take
                cu.append(cur_len)
                scored_acc += int(m[off : off + take].sum())
                off += take
                if cur_len == max_tokens:
                    flush()
                    if max_total_scored is not None and scored_acc >= max_total_scored:
                        return batches
        flush()
        return batches


if __name__ == "__main__":
    os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
    import json, time, math
    import dataclasses
    for p in (
        os.path.join(TRAIN_TF, "3_train"),
        os.path.join(TRAIN_TF, "3_train", "tree"),
    ):
        if p not in sys.path:
            sys.path.insert(0, p)
    os.environ["TFT_TREE"] = os.path.join(TRAIN_TF, "tree_overlay")
    os.environ["TFT_GEOMETRY"] = "poc8m_w2048"
    os.environ["ZCTX_ARM"] = "pkd"
    os.environ["ZCTX_SEED"] = "20260901"
    os.environ["PK_LAST_X0ROW"] = "1"
    os.environ["PK_REDIRMERGE"] = "1"
    os.environ["PK_SLOT_DIM"] = "16"
    import rx3a

    ds = C40Dataset()
    print(f"C40 loaded: n_docs={ds.n_docs}, train_docs={len(ds.train_docs)}, val_docs={len(ds.val_docs)}, n_tokens={len(ds.tokens):,}")
    val_batches = ds.build_varlen_batches(ds.val_docs, max_tokens=4096, max_total_scored=262144)
    total_tok = sum(int(m.sum()) for _, _, m, _, _ in val_batches)
    print(f"Built {len(val_batches)} val varlen batches covering {total_tok:,} scored tokens")

    cfgj = json.load(open(os.path.join(HERE, "cfg_rocm_qat.json")))
    dev = torch.device("cuda")
    raw, cfg = rx3a.build_model(cfgj, "qat", dev, main=False)
    rx3a.load_init(raw, os.path.join(HERE, "roundtrip_out", "strict_fp32.tch"), strict=False, device=dev, main=False)
    rx3a.install_mixed(raw, os.path.join(HERE, "roundtrip_out", "qrow.npz"), main=False)
    raw.eval()

    loss_sum = 0.0
    tok_sum = 0
    t0 = time.perf_counter()
    with torch.no_grad():
        for i, (x, y, m, p, cu) in enumerate(val_batches):
            loss = raw(
                input_tokens=x.to(dev),
                priors=p.to(dev),
                loss_mask=m.to(dev),
                output_tokens=y.to(dev),
                cumulative_sequence_lengths=cu.to(dev),
            )
            loss_sum += float(loss.item())
            tok_sum += int(m.sum())
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    nats = loss_sum / tok_sum
    bpb = nats / math.log(2.0)
    print(f"BASELINE TEACHER EVAL (pkg_c40 val): {tok_sum:,} scored tokens in {dt:.1f}s ({tok_sum/dt:,.0f} tok/s) -> {nats:.5f} nats/tok = {bpb:.5f} bits/tok")
    assert bpb < 2.0, f"Sanity check failed: bpb={bpb}"
