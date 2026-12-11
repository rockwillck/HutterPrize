#!/usr/bin/env python3
"""Forensic check (A-E) comparing strat_val, front_val [18.93M..35M], hidden cos, C=1 KDA, and .c6 readback."""
import gc
import json
import os
import sys
import time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.dirname(HERE)
TRAIN_TF = os.path.join(WORK, "cmix-neif-src", "training", "tf")
for p in (
    HERE,
    os.path.join(HERE, "fla_shim"),
    os.path.join(TRAIN_TF, "tree_upstream"),
    os.path.join(TRAIN_TF, "tree_overlay"),
    os.path.join(TRAIN_TF, "2_package"),
    os.path.join(TRAIN_TF, "3_train"),
    os.path.join(TRAIN_TF, "3_train", "tree"),
    os.path.join(TRAIN_TF, "3_train", "export"),
    os.path.join(TRAIN_TF, "3_train", "export", "export4"),
    os.path.join(TRAIN_TF, "3_train", "export", "np2"),
):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
os.environ.setdefault("TFT_GEOMETRY", "poc8m_w2048")
os.environ.setdefault("ZCTX_ARM", "pkd")
os.environ.setdefault("ZCTX_SEED", "20260901")
os.environ.setdefault("PK_LAST_X0ROW", "1")
os.environ.setdefault("PK_REDIRMERGE", "1")
os.environ.setdefault("PK_SLOT_DIM", "16")
os.environ["TFT_TREE"] = os.path.join(TRAIN_TF, "tree_overlay")

import rx3a
import fla.ops.kda as kda_mod
import np2_v6
import full_enwik9_qat_v3 as v3


def find_front_docs(ds: v3.BedFullDataset, lo: int = 18932807, hi: int = 35000000, max_docs: int = 128) -> list[int]:
    src = np.asarray(ds.R["src"])
    starts = ds.doc_row_starts
    picked = []
    # Find each doc's first non-negative stream offset via doc start/next row
    for a in range(ds.n_docs):
        r0 = int(starts[a])
        r1 = int(starts[a + 1])
        sub_s = src[r0:r1]
        pos = sub_s[sub_s >= 0]
        if len(pos) == 0:
            continue
        s0 = int(pos[0])
        if s0 > hi:
            break
        if s0 >= lo:
            picked.append(a)
    if len(picked) > max_docs:
        idxs = np.linspace(0, len(picked) - 1, max_docs, dtype=int).tolist()
        picked = [picked[i] for i in dict.fromkeys(idxs)]
    return picked


def check_c6_integrity(raw, c6_path: str):
    es = np2_v6.read_container_v6(c6_path)
    emap = {e.name: e for e in es}
    qmods = {wn: (w, qmod) for wn, _, w, qmod in v3.get_quantized_weight_modules(raw)}

    # Unpermuted tensors vs row-permuted tensors (np2 permutes group dims like mlp hidden/kda)
    targets = [
        "unembedding.weight",
        "blocks.0.mlp.up.weight",
        "blocks.8.mlp.down.weight",
        "blocks.12.attn.query_proj.weight",
        "blocks.12.attn.value_proj.weight",
    ]
    # fallback if key names differ
    for k in list(qmods.keys()):
        if "blocks.12.attn" in k and k not in targets:
            targets.append(k)
            break

    print(f"=== (E) .c6 Integrity Check ({os.path.basename(c6_path)}) ===", flush=True)
    for wn in targets:
        if wn not in qmods:
            print(f"  [skip] {wn} not in model qmods", flush=True)
            continue
        qk = wn + ".q"
        sk = wn + ".scale"
        if qk not in emap or sk not in emap:
            print(f"  [skip] {qk}/{sk} not in container", flush=True)
            continue
        w, qmod = qmods[wn]
        with torch.no_grad():
            fq = qmod(w.detach(), initialize_scales_steps=None, return_ints=False).float().cpu().numpy()
        q_c6 = emap[qk].a.astype(np.float32)
        s_u16 = emap[sk].a
        s_c6 = torch.from_numpy(s_u16.view(np.uint16)).view(torch.bfloat16).float().numpy()
        if s_c6.ndim == 1 and q_c6.ndim == 2:
            if s_c6.shape[0] == q_c6.shape[0]:
                deq_c6 = q_c6 * s_c6[:, None]
            else:
                deq_c6 = q_c6 * s_c6[None, :]
        else:
            deq_c6 = q_c6 * s_c6

        if fq.shape != deq_c6.shape:
            print(f"  {wn}: shape model={fq.shape} c6={deq_c6.shape}", flush=True)
            continue
        direct_diff = float(np.max(np.abs(fq - deq_c6)))
        # Row L2 sorted diff catches exact equality modulo np2 row/col permutation
        n_m = np.sort(np.linalg.norm(fq, axis=1))
        n_c = np.sort(np.linalg.norm(deq_c6, axis=1))
        row_norm_diff = float(np.max(np.abs(n_m - n_c)))
        col_norm_diff = float(np.max(np.abs(np.sort(np.linalg.norm(fq, axis=0)) - np.sort(np.linalg.norm(deq_c6, axis=0)))))
        print(
            f"  {wn}: direct_max_diff={direct_diff:.6f} | sorted_row_norm_diff={row_norm_diff:.6e} | sorted_col_norm_diff={col_norm_diff:.6e}",
            flush=True,
        )


def patch_kda_chunk(chunk_sz: int | None):
    orig = getattr(kda_mod, "_orig_chunk_kda", kda_mod.chunk_kda)
    kda_mod._orig_chunk_kda = orig
    if chunk_sz is None:
        fn = orig
    else:
        def fn(*args, **kwargs):
            kwargs["chunk_size"] = chunk_sz
            return orig(*args, **kwargs)
    for m in list(sys.modules.values()):
        d = getattr(m, "__dict__", None)
        if not isinstance(d, dict):
            continue
        cur = d.get("chunk_kda")
        prev = d.get("_patched_chunk_kda")
        if cur is orig or (prev is not None and cur is prev):
            d["chunk_kda"] = fn
            d["_patched_chunk_kda"] = fn


def load_qat(cfgj, ckpt_path: str, qrow_path: str, dev):
    raw, _ = rx3a.build_model(cfgj, "qat", dev, main=False)
    rx3a.load_init(raw, ckpt_path, strict=False, device=dev, main=False)
    rx3a.install_mixed(raw, qrow_path, main=False)
    raw.eval()
    return raw


def main():
    dev = torch.device("cuda")
    cfgj = json.load(open(os.path.join(HERE, "cfg_rocm_qat.json")))
    ds = v3.BedFullDataset()

    ev_raw = np.linspace(5, ds.n_docs - 1, 256, dtype=int).tolist()
    val_docs_strat = list(dict.fromkeys(ev_raw))
    val_batches_strat = ds.build_varlen_batches(val_docs_strat, max_tokens=4096, max_total_scored=262144)

    front_docs = find_front_docs(ds, lo=18932807, hi=35000000, max_docs=128)
    front_batches = ds.build_varlen_batches(front_docs, max_tokens=4096, max_total_scored=262144)
    print(f"[diag] front_docs={len(front_docs)} in [18.93M..35M], front_batches={len(front_batches)}", flush=True)

    models = [
        ("shipped", os.path.join(HERE, "roundtrip_out", "strict_fp32.tch"), os.path.join(HERE, "roundtrip_out", "qrow.npz")),
        ("full_e3", os.path.join(HERE, "runs", "full_e3_gentle_q25_hid25_400", "step_400", "ckpt_strict.tch"), os.path.join(HERE, "runs", "full_e3_gentle_q25_hid25_400", "step_400", "qrow.npz")),
        ("v12_s1200", os.path.join(HERE, "runs", "v12_q3_55_cont_lr5e5", "step_1200", "ckpt_strict.tch"), os.path.join(HERE, "runs", "v12_q3_55_cont_lr5e5", "step_1200", "qrow.npz")),
        ("v12_s1800", os.path.join(HERE, "runs", "v12_q3_55_cont_lr5e5", "step_1800", "ckpt_strict.tch"), os.path.join(HERE, "runs", "v12_q3_55_cont_lr5e5", "step_1800", "qrow.npz")),
        ("v12_q4_s900", os.path.join(HERE, "runs", "v12_direct_q4_lr4e5", "step_900", "ckpt_strict.tch"), os.path.join(HERE, "runs", "v12_direct_q4_lr4e5", "step_900", "qrow.npz")),
    ]

    raw_teacher = load_qat(cfgj, models[0][1], models[0][2], dev)
    _, s_t, _ = v3.evaluate_val(raw_teacher, val_batches_strat, dev)
    _, f_t, _ = v3.evaluate_val(raw_teacher, front_batches, dev)
    print(f"[teacher shipped] strat_bpb={s_t:.5f} | front_bpb={f_t:.5f}", flush=True)

    results = []
    for name, ckpt, qrow in models:
        t0 = time.perf_counter()
        if name == "shipped":
            raw = raw_teacher
        else:
            raw = load_qat(cfgj, ckpt, qrow, dev)

        _, s_b, _ = v3.evaluate_val(raw, val_batches_strat, dev)
        _, f_b, _ = v3.evaluate_val(raw, front_batches, dev)
        hs = v3.eval_hidden_cos(raw, raw_teacher, val_batches_strat[:8], dev)
        hf = v3.eval_hidden_cos(raw, raw_teacher, front_batches[:8], dev)

        c1_info = {}
        if name in ("shipped", "v12_s1200"):
            _, b_c16, _ = v3.evaluate_val(raw, front_batches[:2], dev)
            patch_kda_chunk(1)
            _, b_c1, _ = v3.evaluate_val(raw, front_batches[:2], dev)
            patch_kda_chunk(None)
            c1_info = {"front2_c16": b_c16, "front2_c1": b_c1, "c1_minus_c16": b_c1 - b_c16}

        if name == "v12_s1200":
            c6_p = os.path.join(HERE, "runs", "v12_q3_55_cont_lr5e5", "step_1200", "v12_q3_55_cont_lr5e5_s1200.c6")
            check_c6_integrity(raw, c6_p)

        row = {
            "name": name,
            "strat_bpb": s_b,
            "d_strat": s_b - s_t,
            "front_bpb": f_b,
            "d_front": f_b - f_t,
            "strat_cos_xn": hs["cos_xn"],
            "strat_mse_xn": hs["mse_xn"],
            "front_cos_xn": hf["cos_xn"],
            "front_mse_xn": hf["mse_xn"],
            **c1_info,
        }
        results.append(row)
        print(
            f"[RESULT] {name:11s} | strat={s_b:.5f} ({s_b-s_t:+.5f}) | front={f_b:.5f} ({f_b-f_t:+.5f}) | "
            f"cos_xn(s/f)={hs['cos_xn']:.5f}/{hf['cos_xn']:.5f} | mse_xn(s/f)={hs['mse_xn']:.5f}/{hf['mse_xn']:.5f}"
            + (f" | c16={c1_info['front2_c16']:.5f} c1={c1_info['front2_c1']:.5f} diff={c1_info['c1_minus_c16']:+.6f}" if c1_info else "")
            + f" ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )
        if name != "shipped":
            del raw
            gc.collect()
            torch.cuda.empty_cache()

    out_json = os.path.join(HERE, "diag_c6_gap_results.json")
    json.dump(results, open(out_json, "w"), indent=2)
    print(f"Saved {out_json}", flush=True)


if __name__ == "__main__":
    main()
