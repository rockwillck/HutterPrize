#!/usr/bin/env python3
"""Step 2: Smoke-test v17_polish_e22_uncut_s400.c6 in cmix_p0_v8g on core 8 + inspect byte_poe call sites."""
import os
import shutil
import subprocess

HW = os.path.expanduser("~/hutter_work")
C6_WIN = "/mnt/c/Users/William Choi-Kim/Desktop/Hutter/_work/rocm_qat/runs/v17_polish_e22_uncut/step_400/v17_polish_e22_uncut_s400.c6"
RUN_DIR = f"{HW}/runs/v17_s400_smoke500k"
BIN = f"{HW}/bin/cmix_p0_v8g"


def main():
    # Inspect byte_poe call sites in build_p0_v9b/src/predictor.cpp
    print("=== build_p0_v9b/src/predictor.cpp byte_poe references ===")
    pred_lines = open(f"{HW}/build_p0_v9b/src/predictor.cpp").read().splitlines()
    shown = 0
    for i, ln in enumerate(pred_lines, 1):
        if "byte_poe" in ln or "bytepoe" in ln or "BytePoe" in ln:
            print(f"  L{i}: {ln}")
            shown += 1
            if shown >= 28:
                break

    # Smoke-test v17_s400.c6 in cmix_p0_v8g on spare core 8
    if os.path.exists(RUN_DIR):
        shutil.rmtree(RUN_DIR)
    os.makedirs(RUN_DIR, exist_ok=True)
    shutil.copyfile(C6_WIN, f"{RUN_DIR}/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5")
    shutil.copyfile(f"{HW}/bed/.dict", f"{RUN_DIR}/.dict")
    shutil.copyfile(f"{HW}/bed/censpruef_vs3.bin", f"{RUN_DIR}/.vs3")
    shutil.copyfile(f"{HW}/runs/v12_g3b_c6_35m/slice500k.bin", f"{RUN_DIR}/slice500k.bin")

    env = os.environ.copy()
    env.update({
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
    cmd = ["taskset", "-c", "8", BIN, "-n", "slice500k.bin", "out.cmx"]
    p = subprocess.run(cmd, cwd=RUN_DIR, env=env, capture_output=True, text=True)
    txt = p.stdout + p.stderr
    open(f"{RUN_DIR}/smoke.log", "w").write(txt)
    print(f"\n[v17_s400_smoke500k] rc={p.returncode}")
    for ln in txt.splitlines():
        if any(k in ln for k in ("CMXEND", "CMXCFG", "encoding ", "error", "E[0-9]")):
            print(" ", ln)
    assert p.returncode == 0, f"v17_s400 failed in cmix_p0_v8g rc={p.returncode}"


if __name__ == "__main__":
    main()
