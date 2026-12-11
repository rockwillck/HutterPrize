#!/usr/bin/env python3
"""Launch 35M benchmark of bf_base_bench (cmix-neif-brainfreeze) on CPU core 0."""
import os
import shutil
import subprocess

HW = os.path.expanduser("~/hutter_work")
RUN_DIR = f"{HW}/runs/bf_base_35m"
BIN = f"{HW}/bin/bf_base_bench"
SHIPPED_W = f"{HW}/brainfreeze_src/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5"


def main():
    assert os.path.getsize(SHIPPED_W) == 3223848
    if os.path.exists(RUN_DIR):
        shutil.rmtree(RUN_DIR)
    os.makedirs(RUN_DIR, exist_ok=True)
    shutil.copyfile(f"{HW}/bed/.dict", f"{RUN_DIR}/.dict")
    if os.path.exists(f"{HW}/bed/.dict.ta"):
        shutil.copyfile(f"{HW}/bed/.dict.ta", f"{RUN_DIR}/.dict.ta")
    shutil.copyfile(f"{HW}/bed/censpruef_vs3.bin", f"{RUN_DIR}/.vs3")
    shutil.copyfile(SHIPPED_W, f"{RUN_DIR}/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5")

    env = os.environ.copy()
    env.update({
        "OMP_NUM_THREADS": "1",
        "BF_LOG_EVERY": "5000000",
        "BF_STOP_AT": "35000463",
        "BF_AT": "15282095,18932807,19432272,20000000,25000000,29999931,30000000,35000000,35000463",
    })

    cmd = [
        "/usr/bin/time", "-v",
        "taskset", "-c", "0",
        BIN, "-n", f"{HW}/bed/censpruef_strom.bin", f"{RUN_DIR}/aus",
    ]
    log_p = f"{RUN_DIR}/run.log"
    with open(log_p, "w") as lf:
        proc = subprocess.run(cmd, cwd=RUN_DIR, env=env, stdout=lf, stderr=subprocess.STDOUT)
    print(f"[bf_base_35m] Finished rc={proc.returncode}")
    for ln in open(log_p).read().splitlines():
        if any(k in ln for k in ("BFCFG", "BF ", "Elapsed", "Maximum resident", "E[0-9]", "progress")):
            print(" ", ln)


if __name__ == "__main__":
    main()
