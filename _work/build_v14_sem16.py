#!/usr/bin/env python3
"""Copy build_p0_v13_speed -> build_p0_v14_sem16, patch kL=16/kFlip=9/kPre=512, compile & verify 500k RT."""
import lzma
import os
import shutil
import subprocess
import sys

HW = os.path.expanduser("~/hutter_work")
SRC_DIR = f"{HW}/build_p0_v13_speed"
DST_DIR = f"{HW}/build_p0_v14_sem16"
OUT_BIN = f"{HW}/bin/cmix_p0_v14_sem16"
V8G_BIN = f"{HW}/bin/cmix_p0_v8g"
SHIPPED_C5 = f"{HW}/src/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5"


def replace_exact(txt: str, old: str, new: str, expected_count: int, label: str) -> str:
    cnt = txt.count(old)
    assert cnt == expected_count, f"[{label}] expected count={expected_count}, got {cnt}"
    return txt.replace(old, new)


def main():
    assert os.path.getsize(SHIPPED_C5) == 3744629
    if "--skip-build" not in sys.argv:
        if os.path.exists(DST_DIR):
            shutil.rmtree(DST_DIR)
        subprocess.run(["cp", "-a", SRC_DIR, DST_DIR], check=True)
        os.chdir(DST_DIR)

        sc_p = f"{DST_DIR}/src/semantic_cache.h"
        sc = open(sc_p, "r").read()
        sc = replace_exact(
            sc,
            "constexpr int kL = 12;                 // v8g 12 SimHash tables (12*17=204 % 4 == 0)",
            "constexpr int kL = 16;                 // v14 16 SimHash tables (16*17=272 % 4 == 0)",
            1,
            "semantic_cache.h kL=16",
        )
        sc = replace_exact(
            sc,
            "constexpr int kFlip = 7;               // v8g max extra buckets per table (8 probes)",
            "constexpr int kFlip = 9;               // v14 max extra buckets per table (10 probes)",
            1,
            "semantic_cache.h kFlip=9",
        )
        sc = replace_exact(
            sc,
            "constexpr int kPre = 256;              // v8g max cosine re-rank candidates",
            "constexpr int kPre = 512;              // v14 max cosine re-rank candidates",
            1,
            "semantic_cache.h kPre=512",
        )
        open(sc_p, "w").write(sc)

        cm_p = f"{DST_DIR}/src/cmx_meas.h"
        cm = open(cm_p, "r").read()
        cm = replace_exact(
            cm,
            "  if (g_sem_flip1 < 0 || g_sem_flip1 > 7 || g_sem_flip2 < 0 || g_sem_flip2 > 7 ||\n      g_sem_pre1 < 32 || g_sem_pre1 > 256 || g_sem_pre2 < 32 || g_sem_pre2 > 256 ||",
            "  if (g_sem_flip1 < 0 || g_sem_flip1 > 9 || g_sem_flip2 < 0 || g_sem_flip2 > 9 ||\n      g_sem_pre1 < 32 || g_sem_pre1 > 512 || g_sem_pre2 < 32 || g_sem_pre2 > 512 ||",
            1,
            "cmx_meas.h sem_flip/pre bounds",
        )
        open(cm_p, "w").write(cm)

        print("[build_v14_sem16] Patched semantic_cache.h + cmx_meas.h cleanly; compiling make prof_use -j4...", flush=True)
        log_p = f"{HW}/bin/build_p0_v14_sem16.log"
        with open(log_p, "w") as lf:
            proc = subprocess.run(["make", "CC=clang++-18", "prof_use", "-j4"], cwd=DST_DIR, stdout=lf, stderr=subprocess.STDOUT)
        if proc.returncode != 0:
            print("BUILD FAILED! Tail:")
            print("\n".join(open(log_p).read().splitlines()[-40:]))
            sys.exit(1)

        shutil.copyfile(f"{DST_DIR}/cmix", OUT_BIN)
        os.chmod(OUT_BIN, 0o755)
        print(f"[build_v14_sem16] Built {OUT_BIN}", flush=True)

    raw_v8g = open(V8G_BIN, "rb").read()
    raw_v14 = open(OUT_BIN, "rb").read()
    xz_v8g = len(lzma.compress(raw_v8g, format=lzma.FORMAT_XZ, preset=6))
    xz_v14 = len(lzma.compress(raw_v14, format=lzma.FORMAT_XZ, preset=6))
    lz_v8g = len(lzma.compress(raw_v8g, format=lzma.FORMAT_ALONE, preset=6))
    lz_v14 = len(lzma.compress(raw_v14, format=lzma.FORMAT_ALONE, preset=6))
    print(
        f"[size] v8g: raw={len(raw_v8g):,} xz6={xz_v8g:,} lzma6={lz_v8g:,}\n"
        f"[size] v14: raw={len(raw_v14):,} xz6={xz_v14:,} lzma6={lz_v14:,} | delta_xz6={xz_v14-xz_v8g:+,} B (2x={2*(xz_v14-xz_v8g):+,} B)",
        flush=True,
    )

    rt_dir = f"{HW}/runs/v14_sem16_rt500k"
    if os.path.exists(rt_dir):
        shutil.rmtree(rt_dir)
    os.makedirs(rt_dir, exist_ok=True)
    shutil.copyfile(f"{HW}/runs/v12_g3b_c6_35m/slice500k.bin", f"{rt_dir}/slice500k.bin")
    shutil.copyfile(f"{HW}/bed/.dict", f"{rt_dir}/.dict")
    shutil.copyfile(f"{HW}/bed/censpruef_vs3.bin", f"{rt_dir}/.vs3")
    shutil.copyfile(SHIPPED_C5, f"{rt_dir}/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5")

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
        "CMX_SEM_FLIP1": "7",
        "CMX_SEM_FLIP2": "4",
        "CMX_SEM_PRE1": "384",
        "CMX_SEM_PRE2": "256",
        "CMX_SEM_QP1": "970",
        "CMX_SEM_QP2": "930",
        "CMX_SEM_SP2": "950",
        "BITL_SEQ": "0",
    })

    p_enc = subprocess.run(["taskset", "-c", "0", OUT_BIN, "-n", "slice500k.bin", "out_v14.cmx"], cwd=rt_dir, env=env, capture_output=True, text=True)
    open(f"{rt_dir}/enc.log", "w").write(p_enc.stdout + p_enc.stderr)
    assert p_enc.returncode == 0, f"v14 500k enc failed rc={p_enc.returncode}:\n{p_enc.stderr[-400:]}"

    shutil.copyfile(f"{HW}/bed/censpruef_vs3.bin", f"{rt_dir}/.vs3")
    p_dec = subprocess.run(["taskset", "-c", "0", OUT_BIN, "-d", "out_v14.cmx", "dec_v14"], cwd=rt_dir, env=env, capture_output=True, text=True)
    open(f"{rt_dir}/dec.log", "w").write(p_dec.stdout + p_dec.stderr)
    temp_p = f"{rt_dir}/dec_v14.cmix.temp"
    assert os.path.exists(temp_p) and os.path.getsize(temp_p) == 500000, f"decode missing/bad temp size; dec rc={p_dec.returncode}"
    cmp_dec = subprocess.run(["cmp", "slice500k.bin", "dec_v14.cmix.temp"], cwd=rt_dir)
    assert cmp_dec.returncode == 0, "500k decode bit-exact cmp FAILED!"
    s_v14 = os.path.getsize(f"{rt_dir}/out_v14.cmx")
    print(f"[500k RT VERIFIED] out_v14.cmx={s_v14:,} B AND dec_v14.cmix.temp == slice500k.bin (cmp=0)!", flush=True)


if __name__ == "__main__":
    main()
