#!/usr/bin/env python3
"""Calibrate exact Laplace-L1 lam_l1 against uncut v4 KL+HID task gradient scale on v23."""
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
import sys
import time
import torch
import torch.nn.functional as F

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
import stateful_tf1 as stf  # noqa: E402
import full_enwik9_qat_v4 as v4  # noqa: E402
from fisher_stepdown_qat import get_quantized_weight_modules  # noqa: E402


def main():
    dev = torch.device("cuda")
    t0 = time.perf_counter()
    ds = v4.BedFullDataset(bed_dir=v4.BED_FULL_WSL)
    cfgj = json.load(open(os.path.join(HERE, "cfg_rocm_qat.json")))

    raw_teacher, _ = rx3a.build_model(cfgj, "qat", dev, main=False)
    rx3a.load_init(raw_teacher, os.path.join(HERE, "roundtrip_out", "strict_fp32.tch"), strict=False, device=dev, main=False)
    rx3a.install_mixed(raw_teacher, os.path.join(HERE, "roundtrip_out", "qrow.npz"), main=False)
    raw_teacher.eval()
    raw_teacher.cfg = dataclasses.replace(raw_teacher.cfg, gradient_checkpointing=False)
    for b in raw_teacher.blocks:
        b.cfg = raw_teacher.cfg
    for p in raw_teacher.parameters():
        p.requires_grad_(False)
    stf.install_stateful_hooks(raw_teacher)

    raw, _ = rx3a.build_model(cfgj, "qat", dev, main=False)
    rx3a.load_init(raw, os.path.join(HERE, "runs", "v23_q3_91_from_v22", "best.tch"), strict=False, device=dev, main=False)
    rx3a.install_mixed(raw, os.path.join(HERE, "runs", "v23_q3_91_from_v22", "step_800", "qrow.npz"), main=False)
    raw.cfg = dataclasses.replace(raw.cfg, gradient_checkpointing=False)
    for b in raw.blocks:
        b.cfg = raw.cfg
    stf.install_stateful_hooks(raw)
    raw.train()

    qmods = get_quantized_weight_modules(raw)

    hid_cache = {}
    capture_hid = [True]
    hid_hooks = []

    def _cap(key):
        def _fn(_mod, args_in):
            if capture_hid[0]:
                hid_cache[key] = args_in[0]
        return _fn

    hid_hooks.append(raw_teacher.blocks[-1].mlp.register_forward_pre_hook(_cap("hsc_t")))
    hid_hooks.append(raw_teacher.unembedding.register_forward_pre_hook(_cap("xn_t")))
    hid_hooks.append(raw.blocks[-1].mlp.register_forward_pre_hook(_cap("hsc_s")))
    hid_hooks.append(raw.unembedding.register_forward_pre_hook(_cap("xn_s")))

    sampler = v4.StatefulDocStreamSampler(ds, list(range(ds.n_docs)), batch_size=8, seq_len=2048, seed=1010)
    carry_s = stf.StatefulCarry(raw, 8, dev)
    carry_t = stf.StatefulCarry(raw_teacher, 8, dev)

    try:
        xb, yb, mb, pb, reset_mask = sampler.next_batch()
        xb = xb.to(dev, non_blocking=True)
        yb = yb.to(dev, non_blocking=True)
        mb = mb.to(dev, non_blocking=True)
        pb = pb.to(dev, non_blocking=True)
        reset_mask = reset_mask.to(dev, non_blocking=True)
        nt = max(int(mb.sum().item()), 1)

        carry_s.reset_slots(reset_mask)
        carry_t.reset_slots(reset_mask)

        with torch.no_grad(), stf.stateful_context(raw_teacher, carry_t):
            logits_t = raw_teacher.compute_logits(input_tokens=xb, priors=pb, cumulative_sequence_lengths=None, override_window_size=None)
        with stf.stateful_context(raw, carry_s):
            logits_s = raw.compute_logits(input_tokens=xb, priors=pb, cumulative_sequence_lengths=None, override_window_size=None)
        capture_hid[0] = False

        log_pt = F.log_softmax(logits_t.float(), dim=-1)
        log_ps = F.log_softmax(logits_s.float(), dim=-1)
        mf = mb.float()
        kl_loss = ((log_pt.exp() * (log_pt - log_ps)).sum(dim=-1) * mf).sum() / nt
        nll_tok = F.nll_loss(log_ps.view(-1, log_ps.size(-1)), yb.view(-1).long(), reduction="none").view_as(mf)
        nll_loss = (nll_tok * mf).sum() / nt

        mf_h = mf.unsqueeze(-1)
        denom_h = nt * hid_cache["xn_s"].size(-1)
        mse_xn = ((hid_cache["xn_s"].float() - hid_cache["xn_t"].float()).pow(2) * mf_h).sum() / denom_h
        mse_sc = ((hid_cache["hsc_s"].float() - hid_cache["hsc_t"].float()).pow(2) * mf_h).sum() / denom_h
        loss = 0.50 * kl_loss + 0.50 * nll_loss + 0.20 * (mse_xn + mse_sc)
        assert torch.isfinite(loss), f"Non-finite loss: {loss}"

        raw.zero_grad(set_to_none=True)
        loss.backward()
        hid_cache.clear()
    finally:
        for h in hid_hooks:
            h.remove()
        sampler.close()

    g_list = []
    u_list = []
    for wname, _, w, qmod in qmods:
        if "unembedding" in wname or w.ndim != 2:
            continue
        assert w.grad is not None and torch.isfinite(w.grad).all(), f"Invalid grad in {wname}"
        sf = qmod.scale.detach().to(torch.bfloat16).float().view(-1, 1)
        x = w.detach().float() / sf
        u = torch.tanh(x / 0.25) / sf
        assert torch.isfinite(u).all(), f"Non-finite u in {wname}"
        g_list.append(w.grad.detach().float().abs().reshape(-1))
        u_list.append(u.abs().reshape(-1))

    g_all = torch.cat(g_list)
    u_all = torch.cat(u_list)
    rms_task = float(g_all.square().mean().sqrt().item())
    med_task = float(g_all.median().item())
    rms_u = float(u_all.square().mean().sqrt().item())
    med_u = float(u_all.median().item())

    print(
        f"[cal_l1_scale] tokens={nt:,} | kl={float(kl_loss):.4f} nll={float(nll_loss):.4f} "
        f"mxn={float(mse_xn):.4f} mhsc={float(mse_sc):.4f} ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )
    print(
        f"[cal_l1_scale] rms_task={rms_task:.6e} med_task={med_task:.6e} | "
        f"rms_u={rms_u:.6e} med_u={med_u:.6e}",
        flush=True,
    )
    for ratio in (0.05, 0.15, 0.25, 0.40):
        lam = ratio * rms_task / rms_u
        print(f"  ratio={ratio:.2f} -> lam_l1={lam:.6e}", flush=True)
    suggested = 0.25 * rms_task / rms_u
    print(f"SUGGESTED_LAM_L1={suggested:.6e}", flush=True)


if __name__ == "__main__":
    main()
