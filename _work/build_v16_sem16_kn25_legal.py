#!/usr/bin/env python3
"""Copy build_p0_v15_sem16_kn25 -> build_p0_v16_sem16_kn25_legal:
  - Keep kL=16, kNLog1=25 (2x primary key ring), kNLog=24 (secondary), shared sem_.hist, partial-cutoff sort
  - Set kB=16 (16-bit bucket index) and kM2=15 (15 slots on secondary cache, kM=31 on primary)
  -> Total SEMCACHE drops to 4,208 MiB (-176 MiB vs v14_sem16's 4,384 MiB) so 35M Peak RSS stays <= 9.90 GiB!
Compile with clang++-18 prof_use -j4 and verify 500k encode + -d decode + Peak RSS <= 10.00 GiB.
"""
import lzma
import os
import re
import shutil
import subprocess
import sys

HW = os.path.expanduser("~/hutter_work")
SRC_DIR = f"{HW}/build_p0_v15_sem16_kn25"
DST_DIR = f"{HW}/build_p0_v16_sem16_kn25_legal"
OUT_BIN = f"{HW}/bin/cmix_p0_v16_sem16_kn25_legal"
V14_BIN = f"{HW}/bin/cmix_p0_v14_sem16"
V8G_BIN = f"{HW}/bin/cmix_p0_v8g"
SHIPPED_C5 = f"{HW}/src/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5"


def replace_exact(txt: str, old: str, new: str, expected_count: int, label: str) -> str:
    cnt = txt.count(old)
    assert cnt == expected_count, f"[{label}] expected count={expected_count}, got {cnt}"
    return txt.replace(old, new)


def patch_files():
    sc_p = f"{DST_DIR}/src/semantic_cache.h"
    sc = open(sc_p, "r").read()
    sc = replace_exact(
        sc,
        "constexpr int kB = 17;                 // v8g 2-cache bits per table",
        "constexpr int kB = 16;                 // v16 16-bit tables (16*16=256 % 4 == 0)",
        1,
        "semantic_cache.h kB=16",
    )
    sc = replace_exact(
        sc,
        "constexpr int kM = 31;                 // v8g deep 31-slot buckets\n#endif",
        "constexpr int kM = 31;                 // v8g deep 31-slot buckets\n#endif\nconstexpr int kM2 = 15;                // v16 15-slot buckets on secondary cache (total SEMCACHE 4,208 MiB)",
        1,
        "semantic_cache.h kM2=15",
    )
    open(sc_p, "w").write(sc)

    pred_p = f"{DST_DIR}/src/predictor.cpp"
    pred = open(pred_p, "r").read()

    marker = "__attribute__((noinline)) COLD_SIZE_ATTR void Predictor::CmxSem2Init(int sk)"
    idx = pred.index(marker)
    head = pred[:idx]
    tail = pred[idx:]

    # 1) Template SemPfBucket and SemOldest in head
    head = replace_exact(
        head,
        """static inline void SemPfBucket(const semantic_cache::Slot* b) {
  const uintptr_t e = (uintptr_t)(b + semantic_cache::kM) - 1;
  for (uintptr_t a = (uintptr_t)b & ~(uintptr_t)63; a <= e; a += 64) __builtin_prefetch((const void*)a);
}""",
        """template <int M = semantic_cache::kM>
static inline void SemPfBucket(const semantic_cache::Slot* b) {
  const uintptr_t e = (uintptr_t)(b + M) - 1;
  for (uintptr_t a = (uintptr_t)b & ~(uintptr_t)63; a <= e; a += 64) __builtin_prefetch((const void*)a);
}""",
        1,
        "template SemPfBucket",
    )

    old_oldest = """static inline int SemOldest(const semantic_cache::Slot* sl) {
  if constexpr (semantic_cache::kM == 31) {"""
    new_oldest = """template <int M = semantic_cache::kM>
static inline int SemOldest(const semantic_cache::Slot* sl) {
  if constexpr (M == 31) {"""
    head = replace_exact(head, old_oldest, new_oldest, 1, "template SemOldest header")
    head = replace_exact(
        head,
        """#if PORT_CMX_MEAS
  if (semantic_cache::kM != 15) {
    int um = 0;
    for (int u = 1; u < semantic_cache::kM; ++u) if (sl[u].e1 < sl[um].e1) um = u;
    return um;
  }
#else
  static_assert(semantic_cache::kM == 15 || semantic_cache::kM == 31, "15 or 31 slots per bucket");
#endif""",
        """#if PORT_CMX_MEAS
  if constexpr (M != 15) {
    int um = 0;
    for (int u = 1; u < M; ++u) if (sl[u].e1 < sl[um].e1) um = u;
    return um;
  }
#else
  static_assert(M == 15 || M == 31, "15 or 31 slots per bucket");
#endif""",
        1,
        "template SemOldest body",
    )

    # 2) Use kM2 across CmxSem2Init and CmxSem2Byte (tail only)
    for pat, rep, cnt, lbl in [
        ("((size_t)kL << kB) * kM * sizeof(Slot)", "((size_t)kL << kB) * kM2 * sizeof(Slot)", 2, "CmxSem2Init slot bytes"),
        ("SemPfBucket(s.slot + bix[tp] * kM)", "SemPfBucket<kM2>(s.slot + bix[tp] * kM2)", 1, "CmxSem2Byte initial pf"),
        ("SemPfBucket(s.slot + bix[tp + kPf] * kM)", "SemPfBucket<kM2>(s.slot + bix[tp + kPf] * kM2)", 1, "CmxSem2Byte loop pf"),
        ("* kM;", "* kM2;", 2, "CmxSem2Byte slot offset * kM2"),
        ("SemOldest(sl)", "SemOldest<kM2>(sl)", 1, "CmxSem2Byte SemOldest<kM2>"),
        ("for (int u = 0; u < kM; ++u)", "for (int u = 0; u < kM2; ++u)", 1, "CmxSem2Byte u < kM2"),
    ]:
        tail = replace_exact(tail, pat, rep, cnt, lbl)

    rem_km = re.findall(r"\bkM\b", tail)
    assert not rem_km, f"Unexpected remaining kM in CmxSem2 section: {rem_km}"
    open(pred_p, "w").write(head + tail)


def main():
    assert os.path.getsize(SHIPPED_C5) == 3744629
    if "--skip-build" not in sys.argv:
        if os.path.exists(DST_DIR):
            shutil.rmtree(DST_DIR)
        subprocess.run(["cp", "-a", SRC_DIR, DST_DIR], check=True)
        patch_files()
        print("[build_v16_sem16_kn25_legal] Patched semantic_cache.h + predictor.cpp cleanly; compiling make prof_use -j4...", flush=True)
        log_p = f"{HW}/bin/build_p0_v16_sem16_kn25_legal.log"
        with open(log_p, "w") as lf:
            proc = subprocess.run(["make", "CC=clang++-18", "prof_use", "-j4"], cwd=DST_DIR, stdout=lf, stderr=subprocess.STDOUT)
        if proc.returncode != 0:
            print("BUILD FAILED! Tail:")
            print("\n".join(open(log_p).read().splitlines()[-40:]))
            sys.exit(1)
        shutil.copyfile(f"{DST_DIR}/cmix", OUT_BIN)
        os.chmod(OUT_BIN, 0o755)
        print(f"[build_v16_sem16_kn25_legal] Built {OUT_BIN}", flush=True)

    raw_v8g = open(V8G_BIN, "rb").read()
    raw_v14 = open(V14_BIN, "rb").read()
    raw_v16 = open(OUT_BIN, "rb").read()
    xz_v8g = len(lzma.compress(raw_v8g, format=lzma.FORMAT_XZ, preset=6))
    xz_v14 = len(lzma.compress(raw_v14, format=lzma.FORMAT_XZ, preset=6))
    xz_v16 = len(lzma.compress(raw_v16, format=lzma.FORMAT_XZ, preset=6))
    lz_v14 = len(lzma.compress(raw_v14, format=lzma.FORMAT_ALONE, preset=6))
    lz_v16 = len(lzma.compress(raw_v16, format=lzma.FORMAT_ALONE, preset=6))
    print(
        f"[size] v8g: raw={len(raw_v8g):,} xz6={xz_v8g:,}\n"
        f"[size] v14: raw={len(raw_v14):,} xz6={xz_v14:,} lzma6={lz_v14:,}\n"
        f"[size] v16: raw={len(raw_v16):,} xz6={xz_v16:,} lzma6={lz_v16:,} | vs v14 xz6={xz_v16-xz_v14:+,} B | vs v8g xz6={xz_v16-xz_v8g:+,} B (2x={2*(xz_v16-xz_v8g):+,} B)",
        flush=True,
    )

    rt_dir = f"{HW}/runs/v16_sem16_kn25_legal_rt500k"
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
        "CMX_SEM_FLIP1": "8",
        "CMX_SEM_FLIP2": "4",
        "CMX_SEM_PRE1": "448",
        "CMX_SEM_PRE2": "256",
        "CMX_SEM_QP1": "985",
        "CMX_SEM_QP2": "935",
        "CMX_SEM_SP2": "950",
        "BITL_SEQ": "0",
    })

    p_enc = subprocess.run(
        ["/usr/bin/time", "-v", "taskset", "-c", "0", OUT_BIN, "-n", "slice500k.bin", "out_v16.cmx"],
        cwd=rt_dir, env=env, capture_output=True, text=True,
    )
    enc_txt = p_enc.stdout + p_enc.stderr
    open(f"{rt_dir}/enc.log", "w").write(enc_txt)
    assert p_enc.returncode == 0, f"v16 500k enc failed rc={p_enc.returncode}:\n{enc_txt[-600:]}"

    m_rss = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", enc_txt)
    rss_kib = int(m_rss.group(1)) if m_rss else -1
    m_ela = re.search(r"Elapsed \(wall clock\) time \([^)]+\):\s*(\S+)", enc_txt)
    ela_s = m_ela.group(1) if m_ela else "?"
    assert 0 < rss_kib <= 10485760, f"500k Peak RSS {rss_kib:,} KiB exceeded 10,485,760 KiB!"

    shutil.copyfile(f"{HW}/bed/censpruef_vs3.bin", f"{rt_dir}/.vs3")
    p_dec = subprocess.run(["taskset", "-c", "0", OUT_BIN, "-d", "out_v16.cmx", "dec_v16"], cwd=rt_dir, env=env, capture_output=True, text=True)
    open(f"{rt_dir}/dec.log", "w").write(p_dec.stdout + p_dec.stderr)
    temp_p = f"{rt_dir}/dec_v16.cmix.temp"
    assert os.path.exists(temp_p) and os.path.getsize(temp_p) == 500000, f"decode missing/bad temp size; dec rc={p_dec.returncode}"
    cmp_dec = subprocess.run(["cmp", "slice500k.bin", "dec_v16.cmix.temp"], cwd=rt_dir)
    assert cmp_dec.returncode == 0, "500k decode bit-exact cmp FAILED!"
    s_v16 = os.path.getsize(f"{rt_dir}/out_v16.cmx")
    print(
        f"[500k RT VERIFIED] out_v16.cmx={s_v16:,} B | dec_v16.cmix.temp == slice500k.bin (cmp=0) | "
        f"Peak RSS={rss_kib:,} KiB ({rss_kib/(1024*1024):.3f} GiB) | Elapsed={ela_s}",
        flush=True,
    )


if __name__ == "__main__":
    main()
