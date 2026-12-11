#!/usr/bin/env python3
"""Smoke-test v21_polish_v13b_q3_75_uncut_s800.c6 in cmix_p0_v8g on 500k slice."""
import os
import shutil
import subprocess

HW = os.path.expanduser("~/hutter_work")
C6_WIN = "/mnt/c/Users/William Choi-Kim/Desktop/Hutter/_work/rocm_qat/runs/v21_polish_v13b_q3_75_uncut/step_800/v21_polish_v13b_q3_75_uncut_s800.c6"
RUN_DIR = f"{HW}/runs/v21_s800_smoke500k"
BIN = f"{HW}/bin/cmix_p0_v8g"


def main():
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
        "CMX_SEM_FLIP1": "4",
        "CMX_SEM_FLIP2": "2",
        "CMX_SEM_PRE1": "256",
        "CMX_SEM_PRE2": "160",
        "CMX_SEM_QP1": "970",
        "CMX_SEM_QP2": "930",
        "CMX_SEM_SP2": "950",
        "BITL_SEQ": "0",
    })
    cmd = ["taskset", "-c", "0", BIN, "-n", "slice500k.bin", "out.cmx"]
    p = subprocess.run(cmd, cwd=RUN_DIR, env=env, capture_output=True, text=True)
    txt = p.stdout + p.stderr
    open(f"{RUN_DIR}/smoke.log", "w").write(txt)
    print(f"[v21_s800_smoke500k] rc={p.returncode}")
    for ln in txt.splitlines():
        if any(k in ln for k in ("CMXEND", "CMXCFG", "progress", "encoding ", "error", "E[0-9]")) or "bytes ->" in ln:
            print(" ", ln)
    out_sz = os.path.getsize(f"{RUN_DIR}/out.cmx") if os.path.exists(f"{RUN_DIR}/out.cmx") else -1
    print(f"[v21_s800_smoke500k] out.cmx={out_sz:,} B")
    assert p.returncode == 0, f"v21_s800 failed in cmix_p0_v8g rc={p.returncode}"


if __name__ == "__main__":
    main()
