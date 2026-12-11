#!/usr/bin/env python3
"""Verify 500k encode+decode and run 35M benchmark of cmix_p0_v17_legal_fast with v14_sem16 flags + v32.c6 on core 0."""
import os
import shutil
import subprocess

HW = os.path.expanduser("~/hutter_work")
RUN_DIR = f"{HW}/runs/v17_sem16_v32_35m"
TMP_500K = "/tmp/v17_v32_500k"
BIN = f"{HW}/bin/cmix_p0_v17_legal_fast"
C6_SRC = "/mnt/c/Users/William Choi-Kim/Desktop/Hutter/_work/rocm_qat/runs/v32_v31_cont_polish/step_200/v32_v31_cont_polish_s200.c6"


def common_env():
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
        "CMX_FW_BLOCKS": "8",
        "CMX_FW_DU": "0",
        "CMX_SEMIN": "2",
        "CMX_SEMKEY2": "12",
        "CMX_SEMKEY2_USE": "3",
        "CMX_SEM_FLIP1": "7",
        "CMX_SEM_FLIP2": "4",
        "CMX_SEM_PRE1": "384",
        "CMX_SEM_PRE2": "256",
        "CMX_SEM_QP1": "970",
        "CMX_SEM_QP2": "930",
        "CMX_SEM_SP2": "950",
        "BITL_SEQ": "0",
    })
    return env


def main():
    assert os.path.getsize(C6_SRC) == 3162421, f"Unexpected size: {os.path.getsize(C6_SRC)}"
    with open(C6_SRC, "rb") as f:
        magic = f.read(8)
    assert magic == b"FX2TFWP6", f"Unexpected magic: {magic!r}"

    # 1. Quick 500k encode + decode bit-exact verification
    if os.path.exists(TMP_500K):
        shutil.rmtree(TMP_500K)
    os.makedirs(TMP_500K, exist_ok=True)
    shutil.copyfile(f"{HW}/bed/.dict", f"{TMP_500K}/.dict")
    if os.path.exists(f"{HW}/bed/.dict.ta"):
        shutil.copyfile(f"{HW}/bed/.dict.ta", f"{TMP_500K}/.dict.ta")
    shutil.copyfile(f"{HW}/bed/censpruef_vs3.bin", f"{TMP_500K}/.vs3")
    shutil.copyfile(C6_SRC, f"{TMP_500K}/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5")

    in_500k = f"{TMP_500K}/in_500k.bin"
    with open(f"{HW}/bed/censpruef_strom.bin", "rb") as fi, open(in_500k, "wb") as fo:
        fo.write(fi.read(500000))

    env5 = common_env()
    env5.pop("CMX_STOP_AT", None)
    env5.pop("CMX_AT", None)

    enc_log = f"{TMP_500K}/enc.log"
    dec_log = f"{TMP_500K}/dec.log"
    with open(enc_log, "w") as lf:
        r1 = subprocess.run(["taskset", "-c", "0", BIN, "-n", in_500k, f"{TMP_500K}/aus.cm"], cwd=TMP_500K, env=env5, stdout=lf, stderr=subprocess.STDOUT)
    assert r1.returncode == 0, f"500k encode failed rc={r1.returncode}:\n{open(enc_log).read()}"
    with open(dec_log, "w") as lf:
        r2 = subprocess.run(["taskset", "-c", "0", BIN, "-d", f"{TMP_500K}/aus.cm", f"{TMP_500K}/rec.bin"], cwd=TMP_500K, env=env5, stdout=lf, stderr=subprocess.STDOUT)
    temp_p = f"{TMP_500K}/rec.bin.cmix.temp"
    assert os.path.exists(temp_p) and os.path.getsize(temp_p) == 500000, f"500k decode temp missing/bad size (rc={r2.returncode}):\n{open(dec_log).read()}"
    rcmp = subprocess.run(["cmp", "-s", in_500k, temp_p])
    assert rcmp.returncode == 0, "500k cmp mismatch on rec.bin.cmix.temp!"
    aus_sz = os.path.getsize(f"{TMP_500K}/aus.cm")
    print(f"[v17_sem16_v32_500k] Verified bit-exact (-n/-d cmp=0), aus={aus_sz:,} B", flush=True)
    shutil.rmtree(TMP_500K, ignore_errors=True)

    # 2. Full 0->35M benchmark
    if os.path.exists(RUN_DIR):
        shutil.rmtree(RUN_DIR)
    os.makedirs(RUN_DIR, exist_ok=True)
    shutil.copyfile(f"{HW}/bed/.dict", f"{RUN_DIR}/.dict")
    if os.path.exists(f"{HW}/bed/.dict.ta"):
        shutil.copyfile(f"{HW}/bed/.dict.ta", f"{RUN_DIR}/.dict.ta")
    shutil.copyfile(f"{HW}/bed/censpruef_vs3.bin", f"{RUN_DIR}/.vs3")
    shutil.copyfile(C6_SRC, f"{RUN_DIR}/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5")

    cmd = [
        "/usr/bin/time", "-v",
        "taskset", "-c", "0",
        BIN, "-n", f"{HW}/bed/censpruef_strom.bin", f"{RUN_DIR}/aus",
    ]
    log_p = f"{RUN_DIR}/run.log"
    with open(log_p, "w") as lf:
        proc = subprocess.run(cmd, cwd=RUN_DIR, env=common_env(), stdout=lf, stderr=subprocess.STDOUT)
    print(f"[v17_sem16_v32_35m] Finished rc={proc.returncode}")
    for ln in open(log_p).read().splitlines():
        if any(k in ln for k in ("CMXCFG", "CMXMARK", "CMX ", "CMX stop", "Elapsed", "Maximum resident", "E[0-9]")):
            print(" ", ln)


if __name__ == "__main__":
    main()
