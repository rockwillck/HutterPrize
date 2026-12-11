#!/usr/bin/env python3
"""Launch live 35M cmix_p0_v8g benchmark with v21_polish_v13b_q3_75_uncut_s800.c6 on core 0 matching solo_v8i_35m."""
import os
import shutil
import subprocess

HW = os.path.expanduser("~/hutter_work")
RUN_DIR = f"{HW}/runs/v21_s800_v8i_35m"
BIN = f"{HW}/bin/cmix_p0_v8g"
C6_SRC = "/mnt/c/Users/William Choi-Kim/Desktop/Hutter/_work/rocm_qat/runs/v21_polish_v13b_q3_75_uncut/step_800/v21_polish_v13b_q3_75_uncut_s800.c6"


def main():
    if os.path.exists(RUN_DIR):
        shutil.rmtree(RUN_DIR)
    os.makedirs(RUN_DIR, exist_ok=True)
    shutil.copyfile(f"{HW}/bed/.dict", f"{RUN_DIR}/.dict")
    shutil.copyfile(f"{HW}/bed/censpruef_vs3.bin", f"{RUN_DIR}/.vs3")
    shutil.copyfile(C6_SRC, f"{RUN_DIR}/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5")

    env = os.environ.copy()
    env.update({
        "OMP_NUM_THREADS": "1",
        "CMX_LOG_EVERY": "5000000",
        "CMX_STOP_AT": "35000463",
        "CMX_AT": "15282095,19432272,25000271,29999931,35000463",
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

    cmd = [
        "/usr/bin/time", "-v",
        "taskset", "-c", "0",
        BIN, "-n", f"{HW}/bed/censpruef_strom.bin", f"{RUN_DIR}/aus",
    ]
    log_p = f"{RUN_DIR}/run.log"
    with open(log_p, "w") as lf:
        proc = subprocess.run(cmd, cwd=RUN_DIR, env=env, stdout=lf, stderr=subprocess.STDOUT)
    print(f"[v21_s800_v8i_35m] Finished rc={proc.returncode}")
    for ln in open(log_p).read().splitlines():
        if any(k in ln for k in ("CMXCFG", "CMXMARK", "CMX ", "CMX stop", "Elapsed", "Maximum resident", "E[0-9]")):
            print(" ", ln)


if __name__ == "__main__":
    main()
