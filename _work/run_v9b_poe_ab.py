#!/usr/bin/env python3
"""Step 3: Isolated 500k byte_poe A/B on spare core 8 (CMX_BYTEPOE=0 vs 1)."""
import os
import shutil
import subprocess

HW = os.path.expanduser("~/hutter_work")
BIN = f"{HW}/build_p0_v9b/cmix"
RUN_DIR = f"{HW}/runs/v9b_poe_ab500k"


def main():
    if os.path.exists(RUN_DIR):
        shutil.rmtree(RUN_DIR)
    os.makedirs(RUN_DIR, exist_ok=True)
    shutil.copyfile(f"{HW}/runs/v12_g3b_c6_35m/slice500k.bin", f"{RUN_DIR}/slice500k.bin")
    shutil.copyfile(f"{HW}/bed/.dict", f"{RUN_DIR}/.dict")
    shutil.copyfile(f"{HW}/bed/censpruef_vs3.bin", f"{RUN_DIR}/.vs3")
    shutil.copyfile(f"{HW}/src/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5", f"{RUN_DIR}/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5")

    # Inspect byte_poe.h gate/skip logic
    bph = open(f"{HW}/build_p0_v9b/src/byte_poe.h").read()
    print("=== byte_poe.h summary ===")
    for i, ln in enumerate(bph.splitlines(), 1):
        if any(k in ln for k in ("0.99", "skip", "Predict", "UpdatePrev", "p1 >", "pmax", "Entropy")):
            print(f"  L{i}: {ln}")

    base_env = os.environ.copy()
    base_env.update({
        "OMP_NUM_THREADS": "1",
        "CMX_AT": "5",
        "CMX_Z3LR": "1.6",
        "CMX_ZVAR": "132",
        "CMX_WL_MIXGRAD": "0.3",
        "CMX_WL_TEXT": "1",
        "CMX_FX_LAZY": "1",
        "CMX_FW_BLOCKS": "8",
        "CMX_SEMIN": "2",
        "CMX_SEMKEY2": "12",
        "CMX_SEMKEY2_USE": "3",
        "CMX_ADEPTH_TAU": "7.0",
        "CMX_SEM_FLIP1": "4",
        "CMX_SEM_FLIP2": "2",
        "CMX_SEM_PRE1": "256",
        "CMX_SEM_PRE2": "160",
        "CMX_SEM_QP1": "970",
        "CMX_SEM_QP2": "930",
        "CMX_SEM_SP2": "950",
        "BITL_SEQ": "0",
    })

    res = {}
    for poe in ("0", "1"):
        env = base_env.copy()
        env["CMX_BYTEPOE"] = poe
        out_f = f"{RUN_DIR}/out_poe{poe}.cmx"
        cmd = ["taskset", "-c", "8", BIN, "-n", "slice500k.bin", out_f]
        p = subprocess.run(cmd, cwd=RUN_DIR, env=env, capture_output=True, text=True)
        txt = p.stdout + p.stderr
        open(f"{RUN_DIR}/arm_{poe}.log", "w").write(txt)
        assert p.returncode == 0, f"Arm poe={poe} failed:\n{txt[-400:]}"
        cmxend = [ln for ln in txt.splitlines() if ln.startswith("CMXEND")]
        cfg_tel = [ln for ln in txt.splitlines() if "bytepoe" in ln or "CMXCFG" in ln]
        toks = cmxend[-1].split() if cmxend else []
        b = int(toks[2]) if len(toks) >= 3 else os.path.getsize(out_f)
        t_s = float(toks[4]) if len(toks) >= 5 else 0.0
        res[poe] = (b, t_s, os.path.getsize(out_f), cfg_tel)
        print(f"[Arm BYTEPOE={poe}] CMXEND={b:,} B | file={os.path.getsize(out_f):,} B | time={t_s:.2f}s")
        for c in cfg_tel[:2]:
            print(" ", c)

    b0, t0, _, _ = res["0"]
    b1, t1, _, _ = res["1"]
    print(f"[DELTA BYTEPOE 1 vs 0] delta_bytes={b1-b0:+,} B | delta_time={t1-t0:+.2f}s ({100.0*(t1-t0)/max(t0,1e-6):+.2f}%)")


if __name__ == "__main__":
    main()
