#!/usr/bin/env python3
"""Copy build_p0_v8g -> build_p0_v13_speed, port bit-exact AVX2 SEMCACHE speedup + runner -d fix, compile & verify 500k identity/RT."""
import lzma
import os
import shutil
import subprocess
import sys

HW = os.path.expanduser("~/hutter_work")
SRC_DIR = f"{HW}/build_p0_v8g"
DST_DIR = f"{HW}/build_p0_v13_speed"
OUT_BIN = f"{HW}/bin/cmix_p0_v13_speed"
V8G_BIN = f"{HW}/bin/cmix_p0_v8g"
SHIPPED_C5 = f"{HW}/src/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5"


def replace_exact(txt: str, old: str, new: str, expected_count: int, label: str) -> str:
    cnt = txt.count(old)
    assert cnt == expected_count, f"[{label}] expected count={expected_count}, got {cnt}"
    return txt.replace(old, new)


def main():
    assert os.path.getsize(SHIPPED_C5) == 3744629, f"Unexpected shipped c5 size at {SHIPPED_C5}"
    if "--skip-build" not in sys.argv:
        if os.path.exists(DST_DIR):
            shutil.rmtree(DST_DIR)
        subprocess.run(["cp", "-a", SRC_DIR, DST_DIR], check=True)
        os.chdir(DST_DIR)

        # 1. Patch src/semantic_cache.h
        sc_p = f"{DST_DIR}/src/semantic_cache.h"
        sc = open(sc_p, "r").read()
        sc = replace_exact(
            sc,
            "struct State {\n  uint8_t* key;     // kN x kKB (ring of int4 keys)\n",
            "struct State {\n  uint8_t* key;     // kN x kKB (ring of int4+8 biased nibble keys)\n  uint16_t* kn2;    // kN squared norms (<= 6272) for exact inverse-sqrt lookup\n",
            1,
            "semantic_cache.h State::kn2",
        )
        open(sc_p, "w").write(sc)

        # 2. Patch src/predictor.cpp
        pr_p = f"{DST_DIR}/src/predictor.cpp"
        pr = open(pr_p, "r").read()

        old_put4 = """// int4 ring key, max |k| -> 7, low nibble first
// (k * f rounded to nearest as lrintf, 32 components per step; |k| <= 127)
static inline void SemPut4(uint8_t* dst, const int8_t* k) {
  constexpr int n = semantic_cache::kD;
  static_assert(n % 32 == 0, "key length");
  __m256i am = _mm256_setzero_si256();
  for (int a = 0; a < n; a += 32) am = _mm256_max_epu8(am, _mm256_abs_epi8(_mm256_loadu_si256((const __m256i*)(k + a))));
  __m128i m8 = _mm_max_epu8(_mm256_castsi256_si128(am), _mm256_extracti128_si256(am, 1));
  m8 = _mm_max_epu8(m8, _mm_srli_si128(m8, 8));
  m8 = _mm_max_epu8(m8, _mm_srli_si128(m8, 4));
  m8 = _mm_max_epu8(m8, _mm_srli_si128(m8, 2));
  m8 = _mm_max_epu8(m8, _mm_srli_si128(m8, 1));
  const int m = _mm_cvtsi128_si32(m8) & 0xFF;
  const float f = m > 0 ? 7.0f / (float)m : 0.0f;
  const __m256 fv = _mm256_set1_ps(f);
  const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
  const __m256i lo4 = _mm256_set1_epi16(0x000F), hi4 = _mm256_set1_epi16(0x00F0);
  for (int a = 0; a < n; a += 32) {
    __m256i r[4];
    for (int i = 0; i < 4; ++i)
      r[i] = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(k + a + 8 * i)))), fv));
    // components a..a+31 as int8 in order, then byte j = (c[2j] & 15) | (c[2j+1] & 15) << 4
    const __m256i b = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(_mm256_packs_epi32(r[0], r[1]), _mm256_packs_epi32(r[2], r[3])), perm);
    const __m256i w = _mm256_or_si256(_mm256_and_si256(b, lo4), _mm256_and_si256(_mm256_srli_epi16(b, 4), hi4));
    const __m256i o = _mm256_permute4x64_epi64(_mm256_packus_epi16(w, w), 0x08);
    _mm_storeu_si128((__m128i*)(dst + (a >> 1)), _mm256_castsi256_si128(o));
  }
}"""
        new_put4 = """static double g_sem_inv_sqrt[8193];

// int4+8 biased unsigned nibble ring key, max |k| -> 7, low nibble first; returns exact kn2 = sum(r_a^2)
static inline uint16_t SemPut4(uint8_t* dst, const int8_t* k) {
  constexpr int n = semantic_cache::kD;
  static_assert(n % 32 == 0, "key length");
  __m256i am = _mm256_setzero_si256();
  for (int a = 0; a < n; a += 32) am = _mm256_max_epu8(am, _mm256_abs_epi8(_mm256_loadu_si256((const __m256i*)(k + a))));
  __m128i m8 = _mm_max_epu8(_mm256_castsi256_si128(am), _mm256_extracti128_si256(am, 1));
  m8 = _mm_max_epu8(m8, _mm_srli_si128(m8, 8));
  m8 = _mm_max_epu8(m8, _mm_srli_si128(m8, 4));
  m8 = _mm_max_epu8(m8, _mm_srli_si128(m8, 2));
  m8 = _mm_max_epu8(m8, _mm_srli_si128(m8, 1));
  const int m = _mm_cvtsi128_si32(m8) & 0xFF;
  const float f = m > 0 ? 7.0f / (float)m : 0.0f;
  const __m256 fv = _mm256_set1_ps(f);
  const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
  const __m256i lo4 = _mm256_set1_epi16(0x000F), hi4 = _mm256_set1_epi16(0x00F0);
  const __m256i bias8 = _mm256_set1_epi8(8), one16 = _mm256_set1_epi16(1);
  __m256i n2v = _mm256_setzero_si256();
  for (int a = 0; a < n; a += 32) {
    __m256i r[4];
    for (int i = 0; i < 4; ++i)
      r[i] = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)(k + a + 8 * i)))), fv));
    const __m256i b = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(_mm256_packs_epi32(r[0], r[1]), _mm256_packs_epi32(r[2], r[3])), perm);
    const __m256i ab = _mm256_abs_epi8(b);
    n2v = _mm256_add_epi32(n2v, _mm256_madd_epi16(_mm256_maddubs_epi16(ab, ab), one16));
    const __m256i bu = _mm256_add_epi8(b, bias8);
    const __m256i w = _mm256_or_si256(_mm256_and_si256(bu, lo4), _mm256_and_si256(_mm256_srli_epi16(bu, 4), hi4));
    const __m256i o = _mm256_permute4x64_epi64(_mm256_packus_epi16(w, w), 0x08);
    _mm_storeu_si128((__m128i*)(dst + (a >> 1)), _mm256_castsi256_si128(o));
  }
  const __m128i n128 = _mm_add_epi32(_mm256_castsi256_si128(n2v), _mm256_extracti128_si256(n2v, 1));
  const __m128i nw = _mm_hadd_epi32(n128, n128);
  const __m128i nw2 = _mm_hadd_epi32(nw, nw);
  return (uint16_t)_mm_cvtsi128_si32(nw2);
}"""
        pr = replace_exact(pr, old_put4, new_put4, 1, "SemPut4")

        old_sem_init = """  s.epos = (uint32_t*)SemTable((size_t)kN * 4, false);
  s.hist = (uint8_t*)SemTable((size_t)kHist, false);
  if (!s.key || !s.val || !s.slot || !s.epos || !s.hist) {
    msg_note(553);
    exit(1);
  }
  // Resident now, at the first stream byte, behind room made in the PPMd
  // pool.  Lookups and entries start at the text; the bucket table is read
  // before it is written, and on a kernel that answers a write to the huge
  // zero page with a huge page its first few hundred entries made all 960 MiB
  // resident within 100 ms, after the pool had grown.  All of
  // it is resident at the end anyway.  Zero-filled, so no value changes.
  {
    const size_t n[5] = {(size_t)kN * kKB, (size_t)kN, ((size_t)kL << kB) * kM * sizeof(Slot),
                         (size_t)kN * 4, (size_t)kHist};
    void* const t[5] = {s.key, s.val, s.slot, s.epos, s.hist};
    unsigned long long sum = 0;
    for (int i = 0; i < 5; ++i) sum += n[i];
    if (ppmd_page::raum(sum))
      for (int i = 0; i < 5; ++i) memset(t[i], 0, n[i]);
  }
  // one generator, in this order: projection, table hyperplanes, sketch hyperplanes
  uint64_t r = 0x5EC0CAC4E2ULL;"""

        new_sem_init = """  s.epos = (uint32_t*)SemTable((size_t)kN * 4, false);
  s.hist = (uint8_t*)SemTable((size_t)kHist, false);
  s.kn2 = (uint16_t*)SemTable((size_t)kN * 2, false);
  if (!s.key || !s.val || !s.slot || !s.epos || !s.hist || !s.kn2) {
    msg_note(553);
    exit(1);
  }
  // Resident now, at the first stream byte, behind room made in the PPMd
  // pool.  Lookups and entries start at the text; the bucket table is read
  // before it is written, and on a kernel that answers a write to the huge
  // zero page with a huge page its first few hundred entries made all 960 MiB
  // resident within 100 ms, after the pool had grown.  All of
  // it is resident at the end anyway.  Zero-filled, so no value changes.
  {
    const size_t n[6] = {(size_t)kN * kKB, (size_t)kN, ((size_t)kL << kB) * kM * sizeof(Slot),
                         (size_t)kN * 4, (size_t)kHist, (size_t)kN * 2};
    void* const t[6] = {s.key, s.val, s.slot, s.epos, s.hist, s.kn2};
    unsigned long long sum = 0;
    for (int i = 0; i < 6; ++i) sum += n[i];
    if (ppmd_page::raum(sum))
      for (int i = 0; i < 6; ++i) memset(t[i], 0, n[i]);
  }
  // one generator, in this order: projection, table hyperplanes, sketch hyperplanes
  g_sem_inv_sqrt[0] = 0.0;
  for (int i = 1; i <= 8192; ++i) g_sem_inv_sqrt[i] = 1.0 / sqrt((double)i);
  uint64_t r = 0x5EC0CAC4E2ULL;"""
        pr = replace_exact(pr, old_sem_init, new_sem_init, 1, "SemInit")

        old_sem2_init = """  s.epos = (uint32_t*)SemTable((size_t)kN * 4, false);
  s.hist = (uint8_t*)SemTable((size_t)kHist, false);
  if (!s.key || !s.val || !s.slot || !s.epos || !s.hist) {
    msg_note(553);
    exit(1);
  }
  // Resident now, at the first stream byte, behind room made in the PPMd
  // pool.  Lookups and entries start at the text; the bucket table is read
  // before it is written, and on a kernel that answers a write to the huge
  // zero page with a huge page its first few hundred entries made all 960 MiB
  // resident within 100 ms, after the pool had grown.  All of
  // it is resident at the end anyway.  Zero-filled, so no value changes.
  {
    const size_t n[5] = {(size_t)kN * kKB, (size_t)kN, ((size_t)kL << kB) * kM * sizeof(Slot),
                         (size_t)kN * 4, (size_t)kHist};
    void* const t[5] = {s.key, s.val, s.slot, s.epos, s.hist};
    unsigned long long sum = 0;
    for (int i = 0; i < 5; ++i) sum += n[i];
    if (ppmd_page::raum(sum))
      for (int i = 0; i < 5; ++i) memset(t[i], 0, n[i]);
  }
  // one generator, in this order: projection, table hyperplanes, sketch hyperplanes
  uint64_t r = 0x5EC0CAC4E2ULL ^"""

        new_sem2_init = """  s.epos = (uint32_t*)SemTable((size_t)kN * 4, false);
  s.hist = (uint8_t*)SemTable((size_t)kHist, false);
  s.kn2 = (uint16_t*)SemTable((size_t)kN * 2, false);
  if (!s.key || !s.val || !s.slot || !s.epos || !s.hist || !s.kn2) {
    msg_note(553);
    exit(1);
  }
  // Resident now, at the first stream byte, behind room made in the PPMd
  // pool.  Lookups and entries start at the text; the bucket table is read
  // before it is written, and on a kernel that answers a write to the huge
  // zero page with a huge page its first few hundred entries made all 960 MiB
  // resident within 100 ms, after the pool had grown.  All of
  // it is resident at the end anyway.  Zero-filled, so no value changes.
  {
    const size_t n[6] = {(size_t)kN * kKB, (size_t)kN, ((size_t)kL << kB) * kM * sizeof(Slot),
                         (size_t)kN * 4, (size_t)kHist, (size_t)kN * 2};
    void* const t[6] = {s.key, s.val, s.slot, s.epos, s.hist, s.kn2};
    unsigned long long sum = 0;
    for (int i = 0; i < 6; ++i) sum += n[i];
    if (ppmd_page::raum(sum))
      for (int i = 0; i < 6; ++i) memset(t[i], 0, n[i]);
  }
  // one generator, in this order: projection, table hyperplanes, sketch hyperplanes
  uint64_t r = 0x5EC0CAC4E2ULL ^"""
        pr = replace_exact(pr, old_sem2_init, new_sem2_init, 1, "CmxSem2Init")

        pr = replace_exact(
            pr,
            "    SemPut4(s.key + (size_t)ri * kKB, s.ck);",
            "    s.kn2[ri] = SemPut4(s.key + (size_t)ri * kKB, s.ck);",
            2,
            "SemPut4 call sites",
        )

        pr = replace_exact(
            pr,
            "          if (npre <= 8) __builtin_prefetch(s.key + (size_t)(e & (kN - 1)) * kKB);   // prime first 8 ring keys",
            "          if (npre <= 8) {\n            __builtin_prefetch(s.key + (size_t)(e & (kN - 1)) * kKB);\n            __builtin_prefetch(s.kn2 + (size_t)(e & (kN - 1)));\n          }",
            2,
            "Lookup prime prefetch",
        )

        old_cos = """  static_assert(kKB == 64, "two 32-byte halves per ring key");
  __m256i cev[2], cov[2], aev[2], aov[2];
  {
    alignas(32) int8_t ce[kKB], co[kKB];
    for (int c = 0; c < kKB; ++c) { ce[c] = s.ck[2 * c]; co[c] = s.ck[2 * c + 1]; }
    for (int v = 0; v < 2; ++v) {
      cev[v] = _mm256_load_si256((const __m256i*)(ce + 32 * v));
      cov[v] = _mm256_load_si256((const __m256i*)(co + 32 * v));
      aev[v] = _mm256_abs_epi8(cev[v]);
      aov[v] = _mm256_abs_epi8(cov[v]);
    }
  }
  const __m256i m0f = _mm256_set1_epi8(0x0F), m08 = _mm256_set1_epi8(8), one16 = _mm256_set1_epi16(1);
  for (int a = 0; a < npre; ++a) {
    if (a + 8 < npre) __builtin_prefetch(s.key + (size_t)(pid[a + 8] & (kN - 1)) * kKB);
    const uint32_t ri = pid[a] & (kN - 1);
    const uint8_t* kk = s.key + (size_t)ri * kKB;
    __m256i da = _mm256_setzero_si256(), na = _mm256_setzero_si256();
    for (int v = 0; v < 2; ++v) {
      const __m256i x = _mm256_loadu_si256((const __m256i*)(kk + 32 * v));
      const __m256i lo = _mm256_sub_epi8(_mm256_xor_si256(_mm256_and_si256(x, m0f), m08), m08);
      const __m256i hi = _mm256_sub_epi8(_mm256_xor_si256(_mm256_and_si256(_mm256_srli_epi16(x, 4), m0f), m08), m08);
      da = _mm256_add_epi16(da, _mm256_maddubs_epi16(aev[v], _mm256_sign_epi8(lo, cev[v])));
      da = _mm256_add_epi16(da, _mm256_maddubs_epi16(aov[v], _mm256_sign_epi8(hi, cov[v])));
      const __m256i al = _mm256_abs_epi8(lo), ah = _mm256_abs_epi8(hi);
      na = _mm256_add_epi16(na, _mm256_maddubs_epi16(al, al));
      na = _mm256_add_epi16(na, _mm256_maddubs_epi16(ah, ah));
    }
    const __m256i t = _mm256_hadd_epi32(_mm256_madd_epi16(da, one16), _mm256_madd_epi16(na, one16));
    const __m128i u = _mm_add_epi32(_mm256_castsi256_si128(t), _mm256_extracti128_si256(t, 1));
    const __m128i w = _mm_hadd_epi32(u, u);
    const int32_t d = _mm_cvtsi128_si32(w);
    const uint32_t kn2 = (uint32_t)_mm_extract_epi32(w, 1);
    const double sim = kn2 > 0 ? d * qn / sqrt((double)kn2) : 0.0;"""

        new_cos = """  static_assert(kKB == 64, "two 32-byte halves per ring key");
  __m256i cev[2], cov[2];
  int32_t bias_d = 0;
  {
    alignas(32) int8_t ce[kKB], co[kKB];
    int32_t sum_c = 0;
    for (int c = 0; c < kKB; ++c) {
      ce[c] = s.ck[2 * c];
      co[c] = s.ck[2 * c + 1];
      sum_c += (int32_t)ce[c] + (int32_t)co[c];
    }
    bias_d = 8 * sum_c;
    for (int v = 0; v < 2; ++v) {
      cev[v] = _mm256_load_si256((const __m256i*)(ce + 32 * v));
      cov[v] = _mm256_load_si256((const __m256i*)(co + 32 * v));
    }
  }
  const __m256i m0f = _mm256_set1_epi8(0x0F), one16 = _mm256_set1_epi16(1);
  for (int a = 0; a < npre; ++a) {
    if (a + 8 < npre) {
      const uint32_t p_ri = pid[a + 8] & (kN - 1);
      __builtin_prefetch(s.key + (size_t)p_ri * kKB);
      __builtin_prefetch(s.kn2 + (size_t)p_ri);
    }
    const uint32_t ri = pid[a] & (kN - 1);
    const uint8_t* kk = s.key + (size_t)ri * kKB;
    __m256i da = _mm256_setzero_si256();
    for (int v = 0; v < 2; ++v) {
      const __m256i x = _mm256_loadu_si256((const __m256i*)(kk + 32 * v));
      da = _mm256_add_epi16(da, _mm256_maddubs_epi16(_mm256_and_si256(x, m0f), cev[v]));
      da = _mm256_add_epi16(da, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(x, 4), m0f), cov[v]));
    }
    const __m256i t = _mm256_madd_epi16(da, one16);
    const __m128i u = _mm_add_epi32(_mm256_castsi256_si128(t), _mm256_extracti128_si256(t, 1));
    const __m128i w = _mm_hadd_epi32(u, u);
    const __m128i w2 = _mm_hadd_epi32(w, w);
    const int32_t d = _mm_cvtsi128_si32(w2) - bias_d;
    const uint32_t kn2 = s.kn2[ri];
    const double sim = kn2 > 0 ? (double)d * qn * g_sem_inv_sqrt[kn2] : 0.0;"""
        pr = replace_exact(pr, old_cos, new_cos, 2, "AVX2 inner cosine loops")
        open(pr_p, "w").write(pr)

        # 3. Patch src/runner.cpp (-d reads CMX_* under PORT_CMX_MEAS=1)
        rn_p = f"{DST_DIR}/src/runner.cpp"
        rn = open(rn_p, "r").read()
        rn = replace_exact(
            rn,
            "if (argc > 1 && argv[1][0] == '-' && (argv[1][1] == 'e' || argv[1][1] == 'n') && argv[1][2] == '\\0') cmx_meas::Read();",
            "if (argc > 1 && argv[1][0] == '-' && (argv[1][1] == 'e' || argv[1][1] == 'n' || argv[1][1] == 'd') && argv[1][2] == '\\0') cmx_meas::Read();",
            1,
            "runner.cpp -d Read",
        )
        open(rn_p, "w").write(rn)

        print("[build_v13_speed] Patched cleanly; compiling with make prof_use -j4...", flush=True)
        log_p = f"{HW}/bin/build_p0_v13_speed.log"
        with open(log_p, "w") as lf:
            proc = subprocess.run(["make", "CC=clang++-18", "prof_use", "-j4"], cwd=DST_DIR, stdout=lf, stderr=subprocess.STDOUT)
        if proc.returncode != 0:
            print("BUILD FAILED! Tail:")
            print("\n".join(open(log_p).read().splitlines()[-40:]))
            sys.exit(1)

        shutil.copyfile(f"{DST_DIR}/cmix", OUT_BIN)
        os.chmod(OUT_BIN, 0o755)
        print(f"[build_v13_speed] Built {OUT_BIN}", flush=True)

    raw_v8g = open(V8G_BIN, "rb").read()
    raw_v13 = open(OUT_BIN, "rb").read()
    xz_v8g = len(lzma.compress(raw_v8g, format=lzma.FORMAT_XZ, preset=6))
    xz_v13 = len(lzma.compress(raw_v13, format=lzma.FORMAT_XZ, preset=6))
    lz_v8g = len(lzma.compress(raw_v8g, format=lzma.FORMAT_ALONE, preset=6))
    lz_v13 = len(lzma.compress(raw_v13, format=lzma.FORMAT_ALONE, preset=6))
    print(
        f"[size] v8g: raw={len(raw_v8g):,} xz6={xz_v8g:,} lzma6={lz_v8g:,}\n"
        f"[size] v13: raw={len(raw_v13):,} xz6={xz_v13:,} lzma6={lz_v13:,} | delta_xz6={xz_v13-xz_v8g:+,} B (2x={2*(xz_v13-xz_v8g):+,} B)",
        flush=True,
    )

    # Bit-exact 500k identity check (v8g vs v13) + -d round-trip
    rt_dir = f"{HW}/runs/v13_speed_rt500k"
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
        "CMX_SEM_FLIP1": "4",
        "CMX_SEM_FLIP2": "2",
        "CMX_SEM_PRE1": "256",
        "CMX_SEM_PRE2": "160",
        "CMX_SEM_QP1": "970",
        "CMX_SEM_QP2": "930",
        "CMX_SEM_SP2": "950",
        "BITL_SEQ": "0",
    })

    p_v8g = subprocess.run(["taskset", "-c", "0", V8G_BIN, "-n", "slice500k.bin", "out_v8g.cmx"], cwd=rt_dir, env=env, capture_output=True, text=True)
    open(f"{rt_dir}/v8g.log", "w").write(p_v8g.stdout + p_v8g.stderr)
    assert p_v8g.returncode == 0, f"v8g 500k failed rc={p_v8g.returncode}:\n{p_v8g.stderr[-400:]}"

    shutil.copyfile(f"{HW}/bed/censpruef_vs3.bin", f"{rt_dir}/.vs3")
    p_v13 = subprocess.run(["taskset", "-c", "0", OUT_BIN, "-n", "slice500k.bin", "out_v13.cmx"], cwd=rt_dir, env=env, capture_output=True, text=True)
    open(f"{rt_dir}/v13.log", "w").write(p_v13.stdout + p_v13.stderr)
    assert p_v13.returncode == 0, f"v13 500k failed rc={p_v13.returncode}:\n{p_v13.stderr[-400:]}"

    cmp_enc = subprocess.run(["cmp", "out_v8g.cmx", "out_v13.cmx"], cwd=rt_dir)
    s_v8g = os.path.getsize(f"{rt_dir}/out_v8g.cmx")
    s_v13 = os.path.getsize(f"{rt_dir}/out_v13.cmx")
    assert cmp_enc.returncode == 0, f"500k IDENTITY MISMATCH: out_v8g={s_v8g} vs out_v13={s_v13}"

    shutil.copyfile(f"{HW}/bed/censpruef_vs3.bin", f"{rt_dir}/.vs3")
    p_dec = subprocess.run(["taskset", "-c", "0", OUT_BIN, "-d", "out_v13.cmx", "dec_v13"], cwd=rt_dir, env=env, capture_output=True, text=True)
    open(f"{rt_dir}/dec.log", "w").write(p_dec.stdout + p_dec.stderr)
    temp_p = f"{rt_dir}/dec_v13.cmix.temp"
    assert os.path.exists(temp_p) and os.path.getsize(temp_p) == 500000, f"decode missing/bad temp size; dec rc={p_dec.returncode}"
    cmp_dec = subprocess.run(["cmp", "slice500k.bin", "dec_v13.cmix.temp"], cwd=rt_dir)
    assert cmp_dec.returncode == 0, "500k decode bit-exact cmp FAILED!"
    print(f"[500k VERIFIED] out_v8g.cmx == out_v13.cmx ({s_v13:,} B, cmp=0) AND dec_v13.cmix.temp == slice500k.bin (cmp=0)!", flush=True)


if __name__ == "__main__":
    main()
