#!/usr/bin/env python3
"""Copy build_p0_v14_sem16 -> build_p0_v15_sem16_kn25:
  1) Primary SEMCACHE 2x key ring: kNLog1=25 (kN1 = 33,554,432) in SemInit & SemByteStart (+1,136 MiB).
  2) Share 64 MiB byte history ring sem_.hist with cmx_sk_[sk]->hist (-64 MiB), removing redundant write in CmxSem2Byte.
  3) Bit-exact partial-cutoff counting sort in SemByteStart & CmxSem2Byte (only scatter hm <= h_cut covering >= 2*cmx_pre, rare fallback for hm > h_cut).
Compile with clang++-18 prof_use -j4 and verify 500k byte identity vs v14_sem16, -d decode, and Peak RSS <= 10.00 GiB.
"""
import lzma
import os
import re
import shutil
import subprocess
import sys

HW = os.path.expanduser("~/hutter_work")
SRC_DIR = f"{HW}/build_p0_v14_sem16"
DST_DIR = f"{HW}/build_p0_v15_sem16_kn25"
OUT_BIN = f"{HW}/bin/cmix_p0_v15_sem16_kn25"
V14_BIN = f"{HW}/bin/cmix_p0_v14_sem16"
V8G_BIN = f"{HW}/bin/cmix_p0_v8g"
V14_500K_OUT = f"{HW}/runs/v14_sem16_rt500k/out_v14.cmx"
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
        "constexpr uint32_t kN = 1u << kNLog;",
        "constexpr uint32_t kN = 1u << kNLog;\nconstexpr int kNLog1 = 25;             // primary cache 2x key ring\nconstexpr uint32_t kN1 = 1u << kNLog1;",
        1,
        "semantic_cache.h kNLog1/kN1",
    )
    open(sc_p, "w").write(sc)

    pred_p = f"{DST_DIR}/src/predictor.cpp"
    pred = open(pred_p, "r").read()

    # Split into Sem region (before CmxSem2Init) and CmxSem2 region (from CmxSem2Init onward)
    marker = "__attribute__((noinline)) COLD_SIZE_ATTR void Predictor::CmxSem2Init(int sk)"
    idx = pred.index(marker)
    head = pred[:idx]
    tail = pred[idx:]

    # 1) In SemInit & SemByteStart (head): kN -> kN1 on primary cache arrays/masks
    # Check exact counts in head before replacing
    for pat, rep, cnt, lbl in [
        ("SemTable((size_t)kN * kKB, false)", "SemTable((size_t)kN1 * kKB, false)", 1, "SemInit key"),
        ("SemTable((size_t)kN, false)", "SemTable((size_t)kN1, false)", 1, "SemInit val"),
        ("SemTable((size_t)kN * 4, false)", "SemTable((size_t)kN1 * 4, false)", 1, "SemInit epos"),
        ("SemTable((size_t)kN * 2, false)", "SemTable((size_t)kN1 * 2, false)", 1, "SemInit kn2"),
        ("const size_t n[6] = {(size_t)kN * kKB, (size_t)kN, ((size_t)kL << kB) * kM * sizeof(Slot),\n                         (size_t)kN * 4, (size_t)kHist, (size_t)kN * 2};",
         "const size_t n[6] = {(size_t)kN1 * kKB, (size_t)kN1, ((size_t)kL << kB) * kM * sizeof(Slot),\n                         (size_t)kN1 * 4, (size_t)kHist, (size_t)kN1 * 2};",
         1, "SemInit raum n[6]"),
        ("(kN - 1)", "(kN1 - 1)", 6, "SemByteStart kN-1 masks"),
        ("s.nins > kN ? s.nins - kN : 0", "s.nins > kN1 ? s.nins - kN1 : 0", 1, "SemByteStart oldest"),
    ]:
        head = replace_exact(head, pat, rep, cnt, lbl)

    # 2) In CmxSem2Init & CmxSem2Byte (tail): share sem_.hist (-64 MiB), remove redundant s.hist write
    tail = replace_exact(
        tail,
        "  semantic_cache::State& s = *cmx_sk_[sk];\n  s.key = (uint8_t*)SemTable((size_t)kN * kKB, false);\n  s.val = (uint8_t*)SemTable((size_t)kN, false);\n  s.slot = (Slot*)SemTable(((size_t)kL << kB) * kM * sizeof(Slot), true);\n  s.epos = (uint32_t*)SemTable((size_t)kN * 4, false);\n  s.hist = (uint8_t*)SemTable((size_t)kHist, false);\n  s.kn2 = (uint16_t*)SemTable((size_t)kN * 2, false);",
        "  if (!sem_.key) SemInit();\n  semantic_cache::State& s = *cmx_sk_[sk];\n  s.key = (uint8_t*)SemTable((size_t)kN * kKB, false);\n  s.val = (uint8_t*)SemTable((size_t)kN, false);\n  s.slot = (Slot*)SemTable(((size_t)kL << kB) * kM * sizeof(Slot), true);\n  s.epos = (uint32_t*)SemTable((size_t)kN * 4, false);\n  s.hist = sem_.hist;\n  s.kn2 = (uint16_t*)SemTable((size_t)kN * 2, false);",
        1,
        "CmxSem2Init share sem_.hist",
    )
    tail = replace_exact(
        tail,
        """  {
    const size_t n[6] = {(size_t)kN * kKB, (size_t)kN, ((size_t)kL << kB) * kM * sizeof(Slot),
                         (size_t)kN * 4, (size_t)kHist, (size_t)kN * 2};
    void* const t[6] = {s.key, s.val, s.slot, s.epos, s.hist, s.kn2};
    unsigned long long sum = 0;
    for (int i = 0; i < 6; ++i) sum += n[i];
    if (ppmd_page::raum(sum))
      for (int i = 0; i < 6; ++i) memset(t[i], 0, n[i]);
  }""",
        """  {
    const size_t n[5] = {(size_t)kN * kKB, (size_t)kN, ((size_t)kL << kB) * kM * sizeof(Slot),
                         (size_t)kN * 4, (size_t)kN * 2};
    void* const t[5] = {s.key, s.val, s.slot, s.epos, s.kn2};
    unsigned long long sum = 0;
    for (int i = 0; i < 5; ++i) sum += n[i];
    if (ppmd_page::raum(sum))
      for (int i = 0; i < 5; ++i) memset(t[i], 0, n[i]);
  }""",
        1,
        "CmxSem2Init raum n[5]",
    )
    tail = replace_exact(
        tail,
        "  if (spos > 0) {\n    const uint8_t pb = (uint8_t)strom_pb;\n    s.hist[(spos - 1) & (kHist - 1)] = pb;\n",
        "  if (spos > 0) {\n    const uint8_t pb = (uint8_t)strom_pb;\n",
        1,
        "CmxSem2Byte skip redundant s.hist write",
    )

    # 3) Bit-exact partial-cutoff counting sort in BOTH SemByteStart (head) and CmxSem2Byte (tail)
    old_sort_head = """  for (int h = 1; h < kSk + 2; ++h) cnt[h] += cnt[h - 1];   // cnt[h] = start of distance h
  for (int i = 0; i < nc; ++i) s.ord_e[cnt[s.cand_hm[i]]++] = s.cand_e[i];
  // after the placement cnt[h] is the end of distance h
  // an entry met again comes from another table with the same sketch, so it
  // has the same distance: the selected entries are a set (open addressing,
  // slots of other lookups carry an older stamp)
  int npre = 0;
  uint32_t pid[kPre];
  {
    if (++s.dstamp == 0) {   // wrap: forget all stamps
      for (int x = 0; x < kDedup; ++x) s.dst[x] = 0;
      s.dstamp = 1;
    }
    const uint32_t st = s.dstamp;
    const int nall = cnt[kSk];   // the end of the last distance = all candidates
    for (int i = 0; i < nall && npre < cmx_pre; ++i) {
      const uint32_t e = s.ord_e[i];
      for (uint32_t x = (e * 0x9E3779B1u) >> (32 - kDedupLog);; x = (x + 1) & (kDedup - 1)) {
        if (s.dst[x] != st) {
          s.dst[x] = st;
          s.dke[x] = e;
          pid[npre++] = e;
          if (npre <= 8) {
            __builtin_prefetch(s.key + (size_t)(e & (kN1 - 1)) * kKB);
            __builtin_prefetch(s.kn2 + (size_t)(e & (kN1 - 1)));
          }
          break;
        }
        if (s.dke[x] == e) break;
      }
    }
  }"""

    def make_new_sort(n_const: str) -> str:
        return f"""  for (int h = 1; h < kSk + 2; ++h) cnt[h] += cnt[h - 1];   // cnt[h] = start of distance h
  int h_cut = 0;
  while (h_cut < kSk && cnt[h_cut + 1] < cmx_pre * 2) ++h_cut;
  for (int i = 0; i < nc; ++i) {{
    const int hm = s.cand_hm[i];
    if (hm <= h_cut) s.ord_e[cnt[hm]++] = s.cand_e[i];
  }}
  // after pass 1 cnt[h_cut] equals original cnt[h_cut + 1] = exact end of distance h_cut
  int npre = 0;
  uint32_t pid[kPre];
  {{
    if (++s.dstamp == 0) {{   // wrap: forget all stamps
      for (int x = 0; x < kDedup; ++x) s.dst[x] = 0;
      s.dstamp = 1;
    }}
    const uint32_t st = s.dstamp;
    const int n1 = cnt[h_cut];
    int i_dedup = 0;
    for (; i_dedup < n1 && npre < cmx_pre; ++i_dedup) {{
      const uint32_t e = s.ord_e[i_dedup];
      for (uint32_t x = (e * 0x9E3779B1u) >> (32 - kDedupLog);; x = (x + 1) & (kDedup - 1)) {{
        if (s.dst[x] != st) {{
          s.dst[x] = st;
          s.dke[x] = e;
          pid[npre++] = e;
          if (npre <= 8) {{
            __builtin_prefetch(s.key + (size_t)(e & ({n_const} - 1)) * kKB);
            __builtin_prefetch(s.kn2 + (size_t)(e & ({n_const} - 1)));
          }}
          break;
        }}
        if (s.dke[x] == e) break;
      }}
    }}
    if (npre < cmx_pre && h_cut < kSk) {{
      for (int i = 0; i < nc; ++i) {{
        const int hm = s.cand_hm[i];
        if (hm > h_cut) s.ord_e[cnt[hm]++] = s.cand_e[i];
      }}
      const int nall = cnt[kSk];
      for (; i_dedup < nall && npre < cmx_pre; ++i_dedup) {{
        const uint32_t e = s.ord_e[i_dedup];
        for (uint32_t x = (e * 0x9E3779B1u) >> (32 - kDedupLog);; x = (x + 1) & (kDedup - 1)) {{
          if (s.dst[x] != st) {{
            s.dst[x] = st;
            s.dke[x] = e;
            pid[npre++] = e;
            if (npre <= 8) {{
              __builtin_prefetch(s.key + (size_t)(e & ({n_const} - 1)) * kKB);
              __builtin_prefetch(s.kn2 + (size_t)(e & ({n_const} - 1)));
            }}
            break;
          }}
          if (s.dke[x] == e) break;
        }}
      }}
    }}
  }}"""

    old_sort_tail = old_sort_head.replace("kN1", "kN")
    head = replace_exact(head, old_sort_head, make_new_sort("kN1"), 1, "SemByteStart partial-cutoff sort")
    tail = replace_exact(tail, old_sort_tail, make_new_sort("kN"), 1, "CmxSem2Byte partial-cutoff sort")

    open(pred_p, "w").write(head + tail)


def main():
    assert os.path.getsize(SHIPPED_C5) == 3744629
    assert os.path.getsize(V14_500K_OUT) == 146871
    if "--skip-build" not in sys.argv:
        if os.path.exists(DST_DIR):
            shutil.rmtree(DST_DIR)
        subprocess.run(["cp", "-a", SRC_DIR, DST_DIR], check=True)
        patch_files()
        print("[build_v15_sem16_kn25] Patched semantic_cache.h + predictor.cpp cleanly; compiling make prof_use -j4...", flush=True)
        log_p = f"{HW}/bin/build_p0_v15_sem16_kn25.log"
        with open(log_p, "w") as lf:
            proc = subprocess.run(["make", "CC=clang++-18", "prof_use", "-j4"], cwd=DST_DIR, stdout=lf, stderr=subprocess.STDOUT)
        if proc.returncode != 0:
            print("BUILD FAILED! Tail:")
            print("\n".join(open(log_p).read().splitlines()[-40:]))
            sys.exit(1)
        shutil.copyfile(f"{DST_DIR}/cmix", OUT_BIN)
        os.chmod(OUT_BIN, 0o755)
        print(f"[build_v15_sem16_kn25] Built {OUT_BIN}", flush=True)

    raw_v8g = open(V8G_BIN, "rb").read()
    raw_v14 = open(V14_BIN, "rb").read()
    raw_v15 = open(OUT_BIN, "rb").read()
    xz_v8g = len(lzma.compress(raw_v8g, format=lzma.FORMAT_XZ, preset=6))
    xz_v14 = len(lzma.compress(raw_v14, format=lzma.FORMAT_XZ, preset=6))
    xz_v15 = len(lzma.compress(raw_v15, format=lzma.FORMAT_XZ, preset=6))
    lz_v14 = len(lzma.compress(raw_v14, format=lzma.FORMAT_ALONE, preset=6))
    lz_v15 = len(lzma.compress(raw_v15, format=lzma.FORMAT_ALONE, preset=6))
    print(
        f"[size] v8g: raw={len(raw_v8g):,} xz6={xz_v8g:,}\n"
        f"[size] v14: raw={len(raw_v14):,} xz6={xz_v14:,} lzma6={lz_v14:,}\n"
        f"[size] v15: raw={len(raw_v15):,} xz6={xz_v15:,} lzma6={lz_v15:,} | vs v14 xz6={xz_v15-xz_v14:+,} B | vs v8g xz6={xz_v15-xz_v8g:+,} B (2x={2*(xz_v15-xz_v8g):+,} B)",
        flush=True,
    )

    rt_dir = f"{HW}/runs/v15_sem16_kn25_rt500k"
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

    p_enc = subprocess.run(
        ["/usr/bin/time", "-v", "taskset", "-c", "0", OUT_BIN, "-n", "slice500k.bin", "out_v15.cmx"],
        cwd=rt_dir, env=env, capture_output=True, text=True,
    )
    enc_txt = p_enc.stdout + p_enc.stderr
    open(f"{rt_dir}/enc.log", "w").write(enc_txt)
    assert p_enc.returncode == 0, f"v15 500k enc failed rc={p_enc.returncode}:\n{enc_txt[-600:]}"

    m_rss = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", enc_txt)
    rss_kib = int(m_rss.group(1)) if m_rss else -1
    m_ela = re.search(r"Elapsed \(wall clock\) time.*?:\s*(\S+)", enc_txt)
    ela_s = m_ela.group(1) if m_ela else "?"
    assert 0 < rss_kib <= 10485760, f"500k Peak RSS {rss_kib:,} KiB exceeded 10,485,760 KiB!"

    s_v15 = os.path.getsize(f"{rt_dir}/out_v15.cmx")
    assert s_v15 == 146871, f"Expected 146,871 B, got {s_v15:,} B"
    cmp_enc = subprocess.run(["cmp", V14_500K_OUT, f"{rt_dir}/out_v15.cmx"])
    assert cmp_enc.returncode == 0, "500k out_v15.cmx != out_v14.cmx byte-for-byte!"

    shutil.copyfile(f"{HW}/bed/censpruef_vs3.bin", f"{rt_dir}/.vs3")
    p_dec = subprocess.run(["taskset", "-c", "0", OUT_BIN, "-d", "out_v15.cmx", "dec_v15"], cwd=rt_dir, env=env, capture_output=True, text=True)
    open(f"{rt_dir}/dec.log", "w").write(p_dec.stdout + p_dec.stderr)
    temp_p = f"{rt_dir}/dec_v15.cmix.temp"
    assert os.path.exists(temp_p) and os.path.getsize(temp_p) == 500000, f"decode missing/bad temp size; dec rc={p_dec.returncode}"
    cmp_dec = subprocess.run(["cmp", "slice500k.bin", "dec_v15.cmix.temp"], cwd=rt_dir)
    assert cmp_dec.returncode == 0, "500k decode bit-exact cmp FAILED!"
    print(
        f"[500k RT VERIFIED] out_v15.cmx == out_v14.cmx ({s_v15:,} B, cmp=0) | "
        f"dec_v15.cmix.temp == slice500k.bin (cmp=0) | Peak RSS={rss_kib:,} KiB ({rss_kib/(1024*1024):.3f} GiB) | Elapsed={ela_s}",
        flush=True,
    )


if __name__ == "__main__":
    main()
