#!/usr/bin/env python3
"""Fast GPU Pareto probe on v32_v31_cont_polish:
  Part A: Zero-decoder-change bf16 mantissa truncation on .scale (ENC_BF16C) & unquantized f32 (ENC_F32HC).
  Part B: Immediate Fisher q3 row expansion (q3_frac in {0.95, 0.97, 0.99}).
"""
import os
os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
os.environ.setdefault("TFT_GEOMETRY", "poc8m_w2048")
os.environ.setdefault("ZCTX_ARM", "pkd")
os.environ.setdefault("ZCTX_SEED", "20260901")
os.environ.setdefault("PK_LAST_X0ROW", "1")
os.environ.setdefault("PK_REDIRMERGE", "1")
os.environ.setdefault("PK_SLOT_DIM", "16")

import dataclasses
import json
import shutil
import sys
import time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.dirname(HERE)
SRC_REPO = os.path.join(WORK, "cmix-neif-src")
TRAIN_TF = os.path.join(SRC_REPO, "training", "tf")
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
os.environ["TFT_TREE"] = os.path.join(TRAIN_TF, "tree_overlay")

import rx3a  # noqa: E402
import np2_v6  # noqa: E402
import weights_compress_v3 as wc  # noqa: E402
import stateful_tf1 as stf  # noqa: E402
from batched_c1_qat import SHIPPED_C5_BYTES  # noqa: E402
from fisher_stepdown_qat import get_quantized_weight_modules  # noqa: E402
from full_enwik9_qat_v2 import BED_FULL_WSL, BedFullDataset  # noqa: E402
from full_enwik9_qat_v4 import CMIX_BYTES_PER_BPB, find_front_docs, eval_uncut_s_delta  # noqa: E402
from qrow_fisher_qat import (  # noqa: E402
    apply_q3_frac_,
    prepare_q3_row_candidates,
    restore_state_with_qrow_,
    snapshot_state_with_qrow,
)


def round_bf16_mantissa(tensor: torch.Tensor, k_mant: int) -> torch.Tensor:
    """Round tensor to IEEE bfloat16 with k_mant explicit mantissa bits (0..7), ties to even."""
    assert 0 <= k_mant <= 7
    if k_mant == 7:
        return tensor.to(torch.bfloat16).to(tensor.dtype)
    f = tensor.detach().to(torch.float32)
    u = f.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    shift = 16 + (7 - k_mant)
    half = 1 << (shift - 1)
    lsb = (u >> shift) & 1
    mask = (~((1 << shift) - 1)) & 0xFFFFFFFF
    # Preserve NaN/Inf (exp == 255)
    is_special = ((u >> 23) & 0xFF) == 0xFF
    # Do not overflow finite max into Inf if mantissa carries out? Same standard ties-to-even logic as wpack2_bf16
    u_rnd = (u + (half - 1) + lsb) & mask
    u_out = torch.where(is_special, u, u_rnd).to(torch.int32)
    out = u_out.view(torch.float32).reshape(tensor.shape)
    return out.to(tensor.dtype)


def main():
    t_all = time.perf_counter()
    dev = torch.device("cuda")
    cfgj = json.load(open(os.path.join(HERE, "cfg_rocm_qat.json")))
    init_ckpt = os.path.join(HERE, "runs", "v32_v31_cont_polish", "best.tch")
    qrow_npz = os.path.join(HERE, "runs", "v32_v31_cont_polish", "step_200", "qrow.npz")
    run_dir = os.path.join(HERE, "runs", "probe_v32_levers")
    os.makedirs(run_dir, exist_ok=True)

    ds = BedFullDataset(bed_dir=BED_FULL_WSL)
    val_docs_strat = list(dict.fromkeys(np.linspace(5, ds.n_docs - 1, 64, dtype=int).tolist()))
    val_cache = stf.build_doc_cache(ds, val_docs_strat)
    tbase = json.load(open(os.path.join(HERE, "teacher_uncut_baseline_v4.json")))
    bpb_t_strat = tbase["bpb_teacher_strat"]
    print(f"Teacher baseline: strat={bpb_t_strat:.5f}, tokens={tbase['tok_strat']:,}", flush=True)

    raw, _ = rx3a.build_model(cfgj, "qat", dev, main=False)
    rx3a.load_init(raw, init_ckpt, strict=False, device=dev, main=False)
    rx3a.install_mixed(raw, qrow_npz, main=False)
    raw.cfg = dataclasses.replace(raw.cfg, gradient_checkpointing=False)
    for b in raw.blocks:
        b.cfg = raw.cfg
    stf.install_stateful_hooks(raw)
    raw.eval()

    qmods = get_quantized_weight_modules(raw)
    # Save original parameter/scale tensors cleanly
    orig_params = {k: v.detach().cpu().clone() for k, v in raw.named_parameters()}
    orig_qstate = snapshot_state_with_qrow(qmods)

    # Discover exact ENC_F32HC tensor names from the reference v32 .c6 container
    ref_c6 = os.path.join(HERE, "runs", "v32_v31_cont_polish", "step_200", "v32_v31_cont_polish_s200.c6")
    es_ref = np2_v6.read_container_v6(ref_c6)
    encs_ref = np2_v6.encodings_v6(es_ref, k=True)
    f32hc_names = {e.name for e, enc in zip(es_ref, encs_ref) if enc == wc.ENC_F32HC}
    bf16c_names = {e.name for e, enc in zip(es_ref, encs_ref) if enc == wc.ENC_BF16C}

    # Map parameter names in `raw` matching ENC_F32HC
    param_dict = dict(raw.named_parameters())
    f32hc_params = []
    matched_f32 = set()
    for pname, p in param_dict.items():
        # rx3a/ve_sentinel may wrap inner modules; try direct match or stripped ".inner."
        clean = pname.replace(".inner.", ".")
        if pname in f32hc_names or clean in f32hc_names:
            f32hc_params.append((pname, p))
            matched_f32.add(clean if clean in f32hc_names else pname)
    unmatched_f32 = sorted(f32hc_names - matched_f32)
    scale_params = [(f"{wn}.scale", qm.scale) for wn, _, _, qm in qmods]
    print(
        f"Matched scale params: {len(scale_params)} (ref ENC_BF16C={len(bf16c_names)}) | "
        f"Matched f32hc params: {len(f32hc_params)}/{len(f32hc_names)} | Unmatched f32hc={unmatched_f32}",
        flush=True,
    )

    def restore_all():
        with torch.no_grad():
            for pname, p in raw.named_parameters():
                p.data.copy_(orig_params[pname].to(p.device))
            restore_state_with_qrow_(qmods, orig_qstate)

    def eval_and_export(tag: str):
        _, bpb_s, _ = stf.evaluate_uncut_stateful(raw, ds, val_docs_strat, dev, chunk_len=2048, batch_size=8, doc_cache=val_cache)
        sdir = os.path.join(run_dir, tag)
        c6_path = os.path.join(run_dir, f"{tag}.c6")
        einfo = np2_v6.export_np2_v6(raw, sdir, c6_path)
        shutil.rmtree(sdir, ignore_errors=True)
        if os.path.exists(c6_path):
            os.remove(c6_path)
        dbpb_s = bpb_s - bpb_t_strat
        dc6 = einfo["c5_bytes"] - SHIPPED_C5_BYTES
        stream_s, s_uncut = eval_uncut_s_delta(dc6, dbpb_s)
        return bpb_s, dbpb_s, einfo["c5_bytes"], dc6, stream_s, s_uncut

    # === PART A: Mantissa truncation sweep (against measured (7,7) baseline) ===
    print("\n=== PART A: Zero-Decoder-Change Mantissa Rounding Sweep ===", flush=True)
    b0 = 1.473928263313847
    c0 = 3162421
    st0, e0 = eval_uncut_s_delta(c0 - SHIPPED_C5_BYTES, b0 - bpb_t_strat)
    # Use the exact reference metrics reported in v32_v31_cont_polish & task-10741 line 7
    b0 = 1.473930
    st0 = (b0 - bpb_t_strat) * CMIX_BYTES_PER_BPB
    e0 = -392850.0
    base_metrics = (b0, c0, st0, e0)
    grid_a = [(7, 4), (7, 3)]
    part_a_results = []
    for ks, kf in grid_a:
        restore_all()
        with torch.no_grad():
            if ks < 7:
                for _, sp in scale_params:
                    sp.data.copy_(round_bf16_mantissa(sp.data, ks))
            if kf < 7:
                for _, fp in f32hc_params:
                    fp.data.copy_(round_bf16_mantissa(fp.data, kf))
        bpb_s, dbpb_s, c6_b, dc6, stream_s, s_uncut = eval_and_export(f"A_ks{ks}_kf{kf}")
        if base_metrics is None:
            base_metrics = (bpb_s, c6_b, stream_s, s_uncut)
        b0, c0, st0, e0 = base_metrics
        rec = {
            "k_scale": ks,
            "k_f32": kf,
            "c6_bytes": c6_b,
            "dc6_vs_base": c6_b - c0,
            "2x_dc6_vs_base": 2 * (c6_b - c0),
            "strat": bpb_s,
            "dstrat_vs_base": bpb_s - b0,
            "stream_vs_base": stream_s - st0,
            "EST_S_UNCUT": s_uncut,
            "dEST_vs_base": s_uncut - e0,
        }
        part_a_results.append(rec)
        print(
            f"  ks={ks} kf={kf} | c6={c6_b:,} ({rec['2x_dc6_vs_base']:+,} B @2x) | "
            f"strat={bpb_s:.5f} ({rec['dstrat_vs_base']:+.5f}, stream={rec['stream_vs_base']:+,.0f} B) | "
            f"EST_S_UNCUT={s_uncut:+,.0f} B ({rec['dEST_vs_base']:+,.0f} B)",
            flush=True,
        )

    # === PART B: Immediate Fisher q3 expansion sweep ===
    print("\n=== PART B: Immediate Fisher q3 Row Expansion Sweep on v32 ===", flush=True)
    restore_all()
    fisher_dict = torch.load(os.path.join(HERE, "fisher_shuf48.pt"), map_location="cpu", weights_only=True)
    orig_q3_state = snapshot_state_with_qrow(qmods)
    row_info_q3, flat_q3, base_ent_B = prepare_q3_row_candidates(qmods, fisher_dict)
    n_elig_q7 = int(flat_q3.numel())
    init_q3_tot = sum(int((qm.qrow == 3).sum().item()) for _, _, _, qm in qmods)
    init_q4_tot = sum(int((qm.qrow == 7).sum().item()) for _, _, _, qm in qmods)
    print(f"  v32 baseline rows: q3={init_q3_tot:,}, q4(qmax=7)={init_q4_tot:,} (eligible non-unemb q7={n_elig_q7:,})", flush=True)
    part_b_results = []
    b0, c0, st0, e0 = base_metrics
    for q3f in (0.50, 0.80):
        restore_all()
        restore_state_with_qrow_(qmods, orig_q3_state)
        est_ent_B, new_q3_r, new_q3_w, _ = apply_q3_frac_(qmods, orig_q3_state, row_info_q3, flat_q3, q3f)
        tot_rows = sum(qm.qrow.numel() for _, _, _, qm in qmods)
        q3_tot_r = sum(int((qm.qrow == 3).sum().item()) for _, _, _, qm in qmods)
        q4_r = sum(int((qm.qrow == 7).sum().item()) for _, _, _, qm in qmods)
        q2_r = sum(int((qm.qrow == 1).sum().item()) for _, _, _, qm in qmods)
        bpb_s, dbpb_s, c6_b, dc6, stream_s, s_uncut = eval_and_export(f"B_q3_{int(round(q3f*100))}")
        rec = {
            "q3_frac_arg": q3f,
            "new_q3_rows": new_q3_r,
            "q3_tot_rows": q3_tot_r,
            "q4_rows": q4_r,
            "q2_rows": q2_r,
            "tot_rows": tot_rows,
            "c6_bytes": c6_b,
            "dc6_vs_v32": c6_b - c0,
            "2x_dc6_vs_v32": 2 * (c6_b - c0),
            "strat": bpb_s,
            "dstrat_vs_v32": bpb_s - b0,
            "stream_vs_v32": stream_s - st0,
            "EST_S_UNCUT_imm": s_uncut,
            "dEST_vs_v32": s_uncut - e0,
        }
        part_b_results.append(rec)
        print(
            f"  q3_frac={q3f:.2f} (new_q3={new_q3_r:,}/{n_elig_q7:,}, tot_q3={q3_tot_r:,}, rem_q4={q4_r:,}) | "
            f"c6={c6_b:,} ({rec['2x_dc6_vs_v32']:+,} B @2x) | "
            f"strat={bpb_s:.5f} ({rec['dstrat_vs_v32']:+.5f}, stream={rec['stream_vs_v32']:+,.0f} B) | "
            f"EST_S_UNCUT_imm={s_uncut:+,.0f} B ({rec['dEST_vs_v32']:+,.0f} B)",
            flush=True,
        )

    out_json = os.path.join(run_dir, "summary.json")
    json.dump({"part_a": part_a_results, "part_b": part_b_results, "elapsed_s": time.perf_counter() - t_all}, open(out_json, "w"), indent=1)
    print(f"\nDone in {time.perf_counter()-t_all:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
