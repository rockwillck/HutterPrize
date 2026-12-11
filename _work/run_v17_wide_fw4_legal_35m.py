#!/usr/bin/env python3
"""Launch 35M benchmark of cmix_p0_v17_legal_fast with CMX_FW_BLOCKS=4 + wide v15 search params (legal ~9.85 GiB) on core 0."""
import os
import shutil
import subprocess

HW = os.path.expanduser("~/hutter_work")
RUN_DIR = f"{HW}/runs/v17_wide_fw4_legal_35m"
BIN = f"{HW}/bin/cmix_p0_v17_legal_fast"
SHIPPED_C5 = f"{HW}/src/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5"


def main():
    assert os.path.getsize(SHIPPED_C5) == 3744629
    if os.path.exists(RUN_DIR):
        shutil.rmtree(RUN_DIR)
    os.makedirs(RUN_DIR, exist_ok=True)
    shutil.copyfile(f"{HW}/bed/.dict", f"{RUN_DIR}/.dict")
    shutil.copyfile(f"{HW}/bed/censpruef_vs3.bin", f"{RUN_DIR}/.vs3")
    shutil.copyfile(SHIPPED_C5, f"{RUN_DIR}/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5")

    env = os.environ.copy()
    env.update({
        "OMP_NUM_THREADS": "1",
        "CMX_LOG_EVERY": "5000000",
        "CMX_STOP_AT": "35000463",
        "CMX_AT": "15282095,18932807,19432272,25000271,29999931,35000463",
        "CMX_Z3LR": "1.6",
        "CMX_ZVAR": "132",
        "CMX_WL_MIXGRAD": "0.3",
        "CMX_WL_TEXT": "1",
        "CMX_FX_LAZY": "1",
        "CMX_FXLS": "0",
        "CMX_FW_BLOCKS": "4",
        "CMX_FW_DU": "0",
        "CMX_SEMIN": "2",
        "CMX_SEMKEY2": "12",
        "CMX_SEMKEY2_USE": "3",
        "CMX_SEM_FLIP1": "9",
        "CMX_SEM_FLIP2": "5",
        "CMX_SEM_PRE1": "512",
        "CMX_SEM_PRE2": "320",
        "CMX_SEM_QP1": "990",
        "CMX_SEM_QP2": "950",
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
    print(f"[v17_wide_fw4_legal_35m] Finished rc={proc.returncode}")
    for ln in open(log_p).read().splitlines():
        if any(k in ln for k in ("CMXCFG", "CMXMARK", "CMX ", "CMX stop", "Elapsed", "Maximum resident", "E[0-9]")):
            print(" ", ln)


if __name__ == "__main__":
    main()
