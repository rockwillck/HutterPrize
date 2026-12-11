#!/usr/bin/env bash
set -euo pipefail
rm -rf ~/hutter_work/build_p0_v8d
cp -a ~/hutter_work/build_p0_v3 ~/hutter_work/build_p0_v8d
cd ~/hutter_work/build_p0_v8d

# 1. Standalone AVX2 SemOldest31 unit test (100,000 random buckets)
cat > /tmp/test_semoldest31.cpp <<'CPP'
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <x86intrin.h>

struct Slot {
  uint32_t e1;
  uint32_t s2;
  uint64_t s01;
};

static int SemOldest31_scalar(const Slot* sl) {
  int um = 0;
  for (int u = 1; u < 31; ++u) if (sl[u].e1 < sl[um].e1) um = u;
  return um;
}

static int SemOldest31_avx2(const Slot* sl) {
  const __m256i* v = (const __m256i*)sl;
  const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
  const __m256i e0 = _mm256_permutevar8x32_epi32(_mm256_unpacklo_epi64(
      _mm256_unpacklo_epi32(_mm256_loadu_si256(v), _mm256_loadu_si256(v + 1)),
      _mm256_unpacklo_epi32(_mm256_loadu_si256(v + 2), _mm256_loadu_si256(v + 3))), perm);
  const __m256i e1 = _mm256_permutevar8x32_epi32(_mm256_unpacklo_epi64(
      _mm256_unpacklo_epi32(_mm256_loadu_si256(v + 4), _mm256_loadu_si256(v + 5)),
      _mm256_unpacklo_epi32(_mm256_loadu_si256(v + 6), _mm256_loadu_si256(v + 7))), perm);
  const __m256i e2 = _mm256_permutevar8x32_epi32(_mm256_unpacklo_epi64(
      _mm256_unpacklo_epi32(_mm256_loadu_si256(v + 8), _mm256_loadu_si256(v + 9)),
      _mm256_unpacklo_epi32(_mm256_loadu_si256(v + 10), _mm256_loadu_si256(v + 11))), perm);
  const __m256i e3 = _mm256_setr_epi32(
      (int)sl[24].e1, (int)sl[25].e1, (int)sl[26].e1, (int)sl[27].e1,
      (int)sl[28].e1, (int)sl[29].e1, (int)sl[30].e1, -1);
  __m256i mn = _mm256_min_epu32(_mm256_min_epu32(e0, e1), _mm256_min_epu32(e2, e3));
  mn = _mm256_min_epu32(mn, _mm256_permute2x128_si256(mn, mn, 1));
  mn = _mm256_min_epu32(mn, _mm256_shuffle_epi32(mn, 0x4E));
  mn = _mm256_min_epu32(mn, _mm256_shuffle_epi32(mn, 0xB1));
  const unsigned k =
      ((unsigned)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(e0, mn)))) |
      ((unsigned)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(e1, mn))) << 8) |
      ((unsigned)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(e2, mn))) << 16) |
      ((unsigned)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(e3, mn))) << 24);
  return __builtin_ctz(k);
}

int main() {
  uint64_t rng = 0x123456789abcdef0ULL;
  auto next32 = [&]() -> uint32_t {
    rng ^= rng >> 12;
    rng ^= rng << 25;
    rng ^= rng >> 27;
    return (uint32_t)((rng * 0x2545F4914F6CDD1DULL) >> 32);
  };
  Slot sl[31];
  for (int it = 0; it < 100000; ++it) {
    int mode = it % 10;
    for (int u = 0; u < 31; ++u) {
      sl[u].s2 = next32();
      sl[u].s01 = ((uint64_t)next32() << 32) | next32();
      if (mode == 0) sl[u].e1 = 0u;
      else if (mode == 1) sl[u].e1 = (u < (it % 31)) ? (1u + (next32() % 100u)) : 0u;
      else if (mode == 2) sl[u].e1 = 0xFFFFFFFCu + (next32() & 3u);
      else if (mode == 3) sl[u].e1 = (u == (it % 31)) ? 1u : (0x80000000u + (next32() % 500u));
      else sl[u].e1 = (it & 1) ? next32() : (10u + (next32() % 8u));
    }
    int a = SemOldest31_scalar(sl);
    int b = SemOldest31_avx2(sl);
    if (a != b) {
      std::fprintf(stderr, "MISMATCH at it=%d mode=%d scalar=%d avx2=%d\n", it, mode, a, b);
      return 1;
    }
  }
  std::printf("SEMOLDEST31_UNIT_OK 100000\n");
  return 0;
}
CPP
clang++-18 -O3 -march=x86-64-v3 /tmp/test_semoldest31.cpp -o /tmp/test_semoldest31
/tmp/test_semoldest31
rm -f /tmp/test_semoldest31.cpp /tmp/test_semoldest31

# 2. Patch semantic_cache.h, cmx_meas.h, predictor.cpp for cmix_p0_v8d
python3 - <<'PY'
# (a) src/semantic_cache.h (#else branch for PORT_ENTRY 0, matching p0_v8 geometry)
with open("src/semantic_cache.h", "r") as f:
    sc = f.read()

sc_reps = [
    ("constexpr int kB = 18;                 // bits per table",
     "constexpr int kB = 17;                 // v8d 2-cache 10GiB-legal bits per table"),
    ("constexpr int kM = 15;                 // newest entries kept per bucket",
     "constexpr int kM = 31;                 // v8d deeper bucket slots"),
    ("constexpr int kFlip = 3;               // extra buckets per table",
     "constexpr int kFlip = 5;               // v8d 6 probes/table"),
    ("constexpr int kG = 4;                  // follower generations",
     "constexpr int kG = 6;                  // deeper follower generations (kNb=224 <= 256)"),
    ("constexpr int kWtMax = 24;             // bytes a neighbour is followed",
     "constexpr int kWtMax = 48;             // longer neighbour continuation tracking"),
    ("constexpr int kWhLog = 25;             // stream history ring of 2^kWhLog bytes",
     "constexpr int kWhLog = 26;             // boosted stream history ring of 2^kWhLog bytes"),
    ("constexpr int kPre = 128;              // candidates re-ranked by the cosine",
     "constexpr int kPre = 256;              // v8d cosine re-rank candidates"),
    ("constexpr int kDedupLog = 9;           // set of the kPre selected candidates",
     "constexpr int kDedupLog = 10;          // set of the kPre selected candidates (>= 2*kPre)"),
]
for i, (t, r) in enumerate(sc_reps):
    c = sc.count(t)
    assert c == 1, f"sc_rep {i} count={c}"
    sc = sc.replace(t, r, 1)
with open("src/semantic_cache.h", "w") as f:
    f.write(sc)

# (b) src/cmx_meas.h
with open("src/cmx_meas.h", "r") as f:
    cm = f.read()

cm_reps = [
    ("inline int g_fxls = 0;\n",
     "inline int g_fxls = 0;\n"
     "inline int g_sem_qp1 = 990;   // override semantic_cache::kQpE3 for primary cache (release 990)\n"
     "inline int g_sem_qp2 = 990;   // override semantic_cache::kQpE3 for extra cache(s) (release 990)\n"
     "inline int g_sem_sp2 = 950;   // override semantic_cache::kSpE3 for extra cache(s) (release 950)\n"),
    ("  g_fxls = (int)Env(\"CMX_FXLS\");\n"
     "  g_fwoff = (int)Env(\"CMX_FWOFF\");\n"
     "  g_cm_ticks = (int)Env(\"CMX_CM_TICKS\");\n"
     "  g_valtel = (int)Env(\"CMX_VALTEL\");\n"
     "  g_valtel_groups = getenv(\"CMX_VALTEL_GROUPS\");\n"
     "  if (g_valtel_groups && !*g_valtel_groups) g_valtel_groups = nullptr;\n"
     "  if (g_fxls < 0 || g_fxls > 1 || g_fwoff < 0 || g_fwoff > 1 || g_cm_ticks < 0 || g_cm_ticks > 2 || g_valtel < 0) {",
     "  g_fxls = (int)Env(\"CMX_FXLS\");\n"
     "  if (getenv(\"CMX_SEM_QP1\")) g_sem_qp1 = (int)Env(\"CMX_SEM_QP1\");\n"
     "  if (getenv(\"CMX_SEM_QP2\")) g_sem_qp2 = (int)Env(\"CMX_SEM_QP2\");\n"
     "  if (getenv(\"CMX_SEM_SP2\")) g_sem_sp2 = (int)Env(\"CMX_SEM_SP2\");\n"
     "  if (g_sem_qp1 < 500 || g_sem_qp1 > 1000 || g_sem_qp2 < 500 || g_sem_qp2 > 1000 || g_sem_sp2 < 500 || g_sem_sp2 > 1000) {\n"
     "    fprintf(stderr, \"CMX_SEM_QP1=%d / CMX_SEM_QP2=%d / CMX_SEM_SP2=%d out of 500..1000\\n\", g_sem_qp1, g_sem_qp2, g_sem_sp2);\n"
     "    exit(2);\n"
     "  }\n"
     "  g_fwoff = (int)Env(\"CMX_FWOFF\");\n"
     "  g_cm_ticks = (int)Env(\"CMX_CM_TICKS\");\n"
     "  g_valtel = (int)Env(\"CMX_VALTEL\");\n"
     "  g_valtel_groups = getenv(\"CMX_VALTEL_GROUPS\");\n"
     "  if (g_valtel_groups && !*g_valtel_groups) g_valtel_groups = nullptr;\n"
     "  if (g_fxls < 0 || g_fxls > 2 || g_fwoff < 0 || g_fwoff > 1 || g_cm_ticks < 0 || g_cm_ticks > 2 || g_valtel < 0) {"),
    ("      g_fwoff || g_cm_ticks || g_valtel) {",
     "      g_fwoff || g_cm_ticks || g_valtel || g_sem_qp1 != 990 || g_sem_qp2 != 990 || g_sem_sp2 != 950) {"),
    ("            g_valtel_groups ? g_valtel_groups : \"-\");\n"
     "    fflush(stderr);\n"
     "  }",
     "            g_valtel_groups ? g_valtel_groups : \"-\");\n"
     "    fprintf(stderr, \"CMXCFG_V8D sem_qp1=%d sem_qp2=%d sem_sp2=%d fxls=%d\\n\", g_sem_qp1, g_sem_qp2, g_sem_sp2, g_fxls);\n"
     "    fflush(stderr);\n"
     "  }"),
    ("  g_fxls = 0;\n",
     "  g_fxls = 0;\n  g_sem_qp1 = 990;\n  g_sem_qp2 = 990;\n  g_sem_sp2 = 950;\n"),
]
for i, (t, r) in enumerate(cm_reps):
    c = cm.count(t)
    assert c == 1, f"cm_rep {i} count={c}"
    cm = cm.replace(t, r, 1)
with open("src/cmx_meas.h", "w") as f:
    f.write(cm)

# (c) src/predictor.cpp
with open("src/predictor.cpp", "r") as f:
    pr = f.read()

old_semoldest = """static inline int SemOldest(const semantic_cache::Slot* sl) {
#if PORT_CMX_MEAS
  // research SEMCACHE capacity builds (driver 11-07, SEMCONST kM != 15): the same rule as the scan in the comment
  if (semantic_cache::kM != 15) {
    int um = 0;
    for (int u = 1; u < semantic_cache::kM; ++u) if (sl[u].e1 < sl[um].e1) um = u;
    return um;
  }
#else
  static_assert(semantic_cache::kM == 15, "15 slots per bucket");
#endif"""

new_semoldest = """static inline int SemOldest(const semantic_cache::Slot* sl) {
  if constexpr (semantic_cache::kM == 31) {
    const __m256i* v = (const __m256i*)sl;
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    const __m256i e0 = _mm256_permutevar8x32_epi32(_mm256_unpacklo_epi64(
        _mm256_unpacklo_epi32(_mm256_loadu_si256(v), _mm256_loadu_si256(v + 1)),
        _mm256_unpacklo_epi32(_mm256_loadu_si256(v + 2), _mm256_loadu_si256(v + 3))), perm);
    const __m256i e1 = _mm256_permutevar8x32_epi32(_mm256_unpacklo_epi64(
        _mm256_unpacklo_epi32(_mm256_loadu_si256(v + 4), _mm256_loadu_si256(v + 5)),
        _mm256_unpacklo_epi32(_mm256_loadu_si256(v + 6), _mm256_loadu_si256(v + 7))), perm);
    const __m256i e2 = _mm256_permutevar8x32_epi32(_mm256_unpacklo_epi64(
        _mm256_unpacklo_epi32(_mm256_loadu_si256(v + 8), _mm256_loadu_si256(v + 9)),
        _mm256_unpacklo_epi32(_mm256_loadu_si256(v + 10), _mm256_loadu_si256(v + 11))), perm);
    const __m256i e3 = _mm256_setr_epi32(
        (int)sl[24].e1, (int)sl[25].e1, (int)sl[26].e1, (int)sl[27].e1,
        (int)sl[28].e1, (int)sl[29].e1, (int)sl[30].e1, -1);
    __m256i mn = _mm256_min_epu32(_mm256_min_epu32(e0, e1), _mm256_min_epu32(e2, e3));
    mn = _mm256_min_epu32(mn, _mm256_permute2x128_si256(mn, mn, 1));
    mn = _mm256_min_epu32(mn, _mm256_shuffle_epi32(mn, 0x4E));
    mn = _mm256_min_epu32(mn, _mm256_shuffle_epi32(mn, 0xB1));
    const unsigned k =
        ((unsigned)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(e0, mn)))) |
        ((unsigned)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(e1, mn))) << 8) |
        ((unsigned)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(e2, mn))) << 16) |
        ((unsigned)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(e3, mn))) << 24);
    return __builtin_ctz(k);
  }
#if PORT_CMX_MEAS
  if (semantic_cache::kM != 15) {
    int um = 0;
    for (int u = 1; u < semantic_cache::kM; ++u) if (sl[u].e1 < sl[um].e1) um = u;
    return um;
  }
#else
  static_assert(semantic_cache::kM == 15 || semantic_cache::kM == 31, "15 or 31 slots per bucket");
#endif"""

assert pr.count(old_semoldest) == 1, "SemOldest block mismatch"
pr = pr.replace(old_semoldest, new_semoldest, 1)

# Early break on empty slot in both SemByteStart and CmxSem2Byte (exact count == 2)
old_empty = "      if (e1 == 0u || (uint64_t)(e1 - 1u) < oldest) continue;"
new_empty = "      if (e1 == 0u) break;\n      if ((uint64_t)(e1 - 1u) < oldest) continue;"
c_empty = pr.count(old_empty)
assert c_empty == 2, f"old_empty count={c_empty}"
pr = pr.replace(old_empty, new_empty)

# Per-cache kQpE3 / kSpE3 overrides
old_qp1 = """  const bool q_ok = p1 < (double)kQpE3 / 1000.0;   // looked up
  const bool s_ok = p1 < (double)kSpE3 / 1000.0;   // stored
#if PORT_CMX_MEAS"""
new_qp1 = """#if PORT_CMX_MEAS
  const bool q_ok = p1 < (double)cmx_meas::g_sem_qp1 / 1000.0;   // looked up (research CMX_SEM_QP1)
#else
  const bool q_ok = p1 < (double)kQpE3 / 1000.0;   // looked up
#endif
  const bool s_ok = p1 < (double)kSpE3 / 1000.0;   // stored
#if PORT_CMX_MEAS"""
assert pr.count(old_qp1) == 1, "old_qp1 count mismatch"
pr = pr.replace(old_qp1, new_qp1, 1)

old_qp2 = """  const int t1 = treff_.a1;   // top-1 of this live row (TreffByteStart of the release byte start)
  double sum = 0.0, rest = 0.0;
  for (int i = 0; i < 256; ++i) { sum += (double)t[i]; if (i != t1) rest += (double)t[i]; }
  if (!(sum > 0.0)) return;
  const float cmiss = rest > 0.0 ? (float)(-semantic_cache::Log2(rest / sum)) : 64.0f;
  const double p1 = 1.0 - exp2(-(double)cmiss);
  const bool q_ok = p1 < (double)kQpE3 / 1000.0;   // looked up
  const bool s_ok = p1 < (double)kSpE3 / 1000.0;   // stored"""
new_qp2 = """  const int t1 = treff_.a1;   // top-1 of this live row (TreffByteStart of the release byte start)
  double sum = 0.0, rest = 0.0;
  for (int i = 0; i < 256; ++i) { sum += (double)t[i]; if (i != t1) rest += (double)t[i]; }
  if (!(sum > 0.0)) return;
  const float cmiss = rest > 0.0 ? (float)(-semantic_cache::Log2(rest / sum)) : 64.0f;
  const double p1 = 1.0 - exp2(-(double)cmiss);
#if PORT_CMX_MEAS
  const bool q_ok = p1 < (double)cmx_meas::g_sem_qp2 / 1000.0;   // looked up (research CMX_SEM_QP2)
  const bool s_ok = p1 < (double)cmx_meas::g_sem_sp2 / 1000.0;   // stored (research CMX_SEM_SP2)
#else
  const bool q_ok = p1 < (double)kQpE3 / 1000.0;   // looked up
  const bool s_ok = p1 < (double)kSpE3 / 1000.0;   // stored
#endif"""
assert pr.count(old_qp2) == 1, "old_qp2 count mismatch"
pr = pr.replace(old_qp2, new_qp2, 1)

# Article-only CMX_FXLS=2
old_fxls = "  if (__builtin_expect(cmx_meas::g_fxls != 0, 0)) cmx_meas::g_fxls_off = adm_loff_;"
new_fxls = "  if (__builtin_expect(cmx_meas::g_fxls != 0, 0)) cmx_meas::g_fxls_off = (cmx_meas::g_fxls == 1 || cmx_meas::g_region >= 2) ? adm_loff_ : false;"
assert pr.count(old_fxls) == 1, "old_fxls count mismatch"
pr = pr.replace(old_fxls, new_fxls, 1)

with open("src/predictor.cpp", "w") as f:
    f.write(pr)

print("Patched semantic_cache.h, cmx_meas.h, predictor.cpp cleanly for cmix_p0_v8d.")
PY

make CC=clang++-18 prof_use -j2 > ~/hutter_work/bin/build_p0_v8d.log 2>&1 || {
  echo "BUILD FAILED:"
  tail -n 30 ~/hutter_work/bin/build_p0_v8d.log
  exit 1
}

cp -f cmix ~/hutter_work/bin/cmix_p0_v8d
chmod +x ~/hutter_work/bin/cmix_p0_v8d
ls -lh ~/hutter_work/bin/cmix_p0_v8d

# 3. 500K smoke test on Core 0 with full v8d env vars
SD="$HOME/hutter_work/runs/smoke_p0_v8d"
rm -rf "$SD" && mkdir -p "$SD"
cd "$SD"
cp -f ~/hutter_work/bed/.dict .dict
cp -f ~/hutter_work/bed/censpruef_vs3.bin .vs3
cp -f ~/hutter_work/src/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5 weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5
unset CMX_SEMKEYS CMX_SEM_SP2 || true
CMX_STOP_AT=500000 CMX_SEMKEY2=12 CMX_FW_BLOCKS=8 BITL_SEQ=0 CMX_FX_LAZY=1 CMX_FXLS=2 CMX_MIXSKIP_TEXT=1 CMX_MIXSKIP_L0=12 CMX_MIXSKIP_L1=8 CMX_SEM_QP1=950 CMX_SEM_QP2=910 CMX_ZVAR=132 CMX_Z3LR=1.6 CMX_SEMIN=2 CMX_WL_MIXGRAD=0.3 CMX_WL_TEXT=1 OMP_NUM_THREADS=1 \
  /usr/bin/time -v taskset -c 0 ~/hutter_work/bin/cmix_p0_v8d -n ~/hutter_work/bed/censpruef_strom.bin ./aus > smoke.log 2>&1
rc=$?
echo "SMOKE exit=$rc"
grep -E "CMX |CMXTEL|CMXCFG|CMX stop|Maximum resident|E[0-9]|error" smoke.log || true
rm -rf "$SD"
echo "BUILD_P0_V8D_DONE"
