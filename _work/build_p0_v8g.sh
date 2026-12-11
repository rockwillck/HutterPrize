#!/usr/bin/env bash
set -euo pipefail
rm -rf ~/hutter_work/build_p0_v8g
cp -a ~/hutter_work/build_p0_v3 ~/hutter_work/build_p0_v8g
cd ~/hutter_work/build_p0_v8g

python3 - <<'PY'
# (a) src/semantic_cache.h (#else branch for PORT_ENTRY 0, plus kL and kPf)
with open("src/semantic_cache.h", "r") as f:
    sc = f.read()

sc_reps = [
    ("constexpr int kL = 16;                 // SimHash tables",
     "constexpr int kL = 12;                 // v8g 12 SimHash tables (12*17=204 % 4 == 0)"),
    ("constexpr int kB = 18;                 // bits per table",
     "constexpr int kB = 17;                 // v8g 2-cache bits per table"),
    ("constexpr int kM = 15;                 // newest entries kept per bucket",
     "constexpr int kM = 31;                 // v8g deep 31-slot buckets"),
    ("constexpr int kFlip = 3;               // extra buckets per table",
     "constexpr int kFlip = 7;               // v8g max extra buckets per table (8 probes)"),
    ("constexpr int kPf = 8;                 // buckets prefetched ahead of the scan",
     "constexpr int kPf = 2;                 // v8g L1D-friendly 2-bucket (16-line) prefetch"),
    ("constexpr int kG = 4;                  // follower generations",
     "constexpr int kG = 6;                  // deeper follower generations (kNb=224 <= 256)"),
    ("constexpr int kWtMax = 24;             // bytes a neighbour is followed",
     "constexpr int kWtMax = 48;             // longer neighbour continuation tracking"),
    ("constexpr int kWhLog = 25;             // stream history ring of 2^kWhLog bytes",
     "constexpr int kWhLog = 26;             // boosted stream history ring of 2^kWhLog bytes"),
    ("constexpr int kPre = 128;              // candidates re-ranked by the cosine",
     "constexpr int kPre = 256;              // v8g max cosine re-rank candidates"),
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
     "inline int g_sem_flip1 = 3;   // probes-1 for primary cache (0..semantic_cache::kFlip)\n"
     "inline int g_sem_flip2 = 3;   // probes-1 for extra cache(s) (0..semantic_cache::kFlip)\n"
     "inline int g_sem_pre1 = 128;  // cosine re-rank candidates for primary cache (32..semantic_cache::kPre)\n"
     "inline int g_sem_pre2 = 128;  // cosine re-rank candidates for extra cache(s) (32..semantic_cache::kPre)\n"
     "inline int g_sem_qp1 = 990;   // kQpE3 override for primary cache\n"
     "inline int g_sem_qp2 = 990;   // kQpE3 override for extra cache(s)\n"
     "inline int g_sem_sp2 = 950;   // kSpE3 override for extra cache(s)\n"),
    ("  g_fxls = (int)Env(\"CMX_FXLS\");\n",
     "  g_fxls = (int)Env(\"CMX_FXLS\");\n"
     "  if (getenv(\"CMX_SEM_FLIP1\")) g_sem_flip1 = (int)Env(\"CMX_SEM_FLIP1\");\n"
     "  if (getenv(\"CMX_SEM_FLIP2\")) g_sem_flip2 = (int)Env(\"CMX_SEM_FLIP2\");\n"
     "  if (getenv(\"CMX_SEM_PRE1\")) g_sem_pre1 = (int)Env(\"CMX_SEM_PRE1\");\n"
     "  if (getenv(\"CMX_SEM_PRE2\")) g_sem_pre2 = (int)Env(\"CMX_SEM_PRE2\");\n"
     "  if (getenv(\"CMX_SEM_QP1\")) g_sem_qp1 = (int)Env(\"CMX_SEM_QP1\");\n"
     "  if (getenv(\"CMX_SEM_QP2\")) g_sem_qp2 = (int)Env(\"CMX_SEM_QP2\");\n"
     "  if (getenv(\"CMX_SEM_SP2\")) g_sem_sp2 = (int)Env(\"CMX_SEM_SP2\");\n"
     "  if (g_sem_flip1 < 0 || g_sem_flip1 > 7 || g_sem_flip2 < 0 || g_sem_flip2 > 7 ||\n"
     "      g_sem_pre1 < 32 || g_sem_pre1 > 256 || g_sem_pre2 < 32 || g_sem_pre2 > 256 ||\n"
     "      g_sem_qp1 < 500 || g_sem_qp1 > 1000 || g_sem_qp2 < 500 || g_sem_qp2 > 1000 ||\n"
     "      g_sem_sp2 < 500 || g_sem_sp2 > 1000) {\n"
     "    fprintf(stderr, \"Invalid CMX_SEM_* v8g knob: flip=%d/%d pre=%d/%d qp=%d/%d sp2=%d\\n\",\n"
     "            g_sem_flip1, g_sem_flip2, g_sem_pre1, g_sem_pre2, g_sem_qp1, g_sem_qp2, g_sem_sp2);\n"
     "    exit(2);\n"
     "  }\n"),
    ("      g_fwoff || g_cm_ticks || g_valtel) {",
     "      g_fwoff || g_cm_ticks || g_valtel || g_sem_flip1 != 3 || g_sem_flip2 != 3 ||\n"
     "      g_sem_pre1 != 128 || g_sem_pre2 != 128 || g_sem_qp1 != 990 || g_sem_qp2 != 990 || g_sem_sp2 != 950) {"),
    ("            g_valtel_groups ? g_valtel_groups : \"-\");\n"
     "    fflush(stderr);\n"
     "  }",
     "            g_valtel_groups ? g_valtel_groups : \"-\");\n"
     "    fprintf(stderr, \"CMXCFG_V8G flip=%d/%d pre=%d/%d qp=%d/%d sp2=%d\\n\",\n"
     "            g_sem_flip1, g_sem_flip2, g_sem_pre1, g_sem_pre2, g_sem_qp1, g_sem_qp2, g_sem_sp2);\n"
     "    fflush(stderr);\n"
     "  }"),
    ("  g_fxls = 0;\n",
     "  g_fxls = 0;\n"
     "  g_sem_flip1 = 3;\n"
     "  g_sem_flip2 = 3;\n"
     "  g_sem_pre1 = 128;\n"
     "  g_sem_pre2 = 128;\n"
     "  g_sem_qp1 = 990;\n"
     "  g_sem_qp2 = 990;\n"
     "  g_sem_sp2 = 950;\n"),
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

# 1. Zero-loss AVX2 SemOldest for kM == 31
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

# 2. Zero-loss early break on empty slot in both SemByteStart and CmxSem2Byte (exact count == 2)
old_empty = "      if (e1 == 0u || (uint64_t)(e1 - 1u) < oldest) continue;"
new_empty = "      if (e1 == 0u) break;\n      if ((uint64_t)(e1 - 1u) < oldest) continue;"
c_empty = pr.count(old_empty)
assert c_empty == 2, f"old_empty count={c_empty}"
pr = pr.replace(old_empty, new_empty)

# 3. Primary cache (SemByteStart): qp1, flip1, pre1
old_qp1 = """  const bool q_ok = p1 < (double)kQpE3 / 1000.0;   // looked up
  const bool s_ok = p1 < (double)kSpE3 / 1000.0;   // stored
#if PORT_CMX_MEAS"""
new_qp1 = """#if PORT_CMX_MEAS
  const bool q_ok = p1 < (double)cmx_meas::g_sem_qp1 / 1000.0;   // looked up (v8g CMX_SEM_QP1)
#else
  const bool q_ok = p1 < (double)kQpE3 / 1000.0;   // looked up
#endif
  const bool s_ok = p1 < (double)kSpE3 / 1000.0;   // stored
#if PORT_CMX_MEAS"""
assert pr.count(old_qp1) == 1, "old_qp1 count mismatch"
pr = pr.replace(old_qp1, new_qp1, 1)

old_sem1 = """  size_t bix[kL * kProbe];
  {
    const uint32_t part = (uint32_t)((((uint64_t)strom_pb + 1u) * 0x9E3779B97F4A7C15ull) >> (64 - kB));
    int32_t dh[kL * kB];
    SemDotPm1<kD>(&s.hyp[0][0], kL * kB, s.ck, dh);
    for (int tb = 0; tb < kL; ++tb) {
      uint32_t h = 0;
      int32_t ad[kB];   // |dot| per bit position (position kB-1-j for hyperplane j)
      for (int j = 0; j < kB; ++j) {
        const int32_t d = dh[tb * kB + j];
        h = (h << 1) | (d > 0 ? 1u : 0u);
#if PORT_CMX_MEAS
        if (__builtin_expect(cmx_meas::g_semtel, 0)) cmx_meas::g_sem_hyp1[tb * kB + j] += d > 0 ? 1u : 0u;   // research CMX_SEMTEL
#endif
        ad[kB - 1 - j] = d < 0 ? -d : d;
      }
      h ^= part;
      s.chb[tb] = h;
      // the kFlip least certain positions, ties to the lower position
      int ord[kB];
      for (int pp = 0; pp < kB; ++pp) {
        int j = pp;
        while (j > 0 && ad[ord[j - 1]] > ad[pp]) { ord[j] = ord[j - 1]; --j; }
        ord[j] = pp;
      }
      bix[tb * kProbe] = ((size_t)tb << kB) + h;
      for (int fl = 1; fl < kProbe; ++fl) bix[tb * kProbe + fl] = ((size_t)tb << kB) + (h ^ (1u << ord[fl - 1]));
    }
  }
  // the first buckets of the scan load while the sketch is computed
  if (q_ok)
    for (int tp = 0; tp < kPf; ++tp) SemPfBucket(s.slot + bix[tp] * kM);
  uint64_t q01 = 0;
  uint32_t q2 = 0;
  {
    int32_t dk[kSk];
    SemDotPm1<kD>(&s.skp[0][0], kSk, s.ck, dk);
    for (int j = 0; j < kSk; ++j) {
      if (dk[j] > 0) {
        if (j < 64) q01 |= 1ull << j; else q2 |= 1u << (j - 64);
      }
    }
  }
  s.c01 = q01;
  s.c2 = q2;
  s.pend = s_ok;
  if (!q_ok) return;   // stored, not looked up
#if PORT_CMX_MEAS
  if (__builtin_expect(cmx_meas::g_semdump != nullptr, 0)) cmx_meas::g_semrec.flags |= 2u;
#endif
  // 6. query: the buckets in table order (own, then the flipped ones),
  // sketch distances of the valid entries at least kGap stream bytes back;
  // counting sort by distance keeps the visiting order on ties, an entry met
  // again is skipped; the kPre first are re-ranked by the int4 cosine
  constexpr int kNB = kL * kProbe;
  const uint64_t oldest = s.nins > kN ? s.nins - kN : 0;
  const uint64_t enear = spos + 1 >= (uint64_t)kGap ? s.nh[(spos + 1 - kGap) & 4095] : 0;
  int nc = 0;
  int cnt[kSk + 2];
  for (int h = 0; h < kSk + 2; ++h) cnt[h] = 0;
  for (int tp = 0; tp < kNB; ++tp) {
    if (tp + kPf < kNB) SemPfBucket(s.slot + bix[tp + kPf] * kM);
    const Slot* sl = s.slot + bix[tp] * kM;
    for (int u = 0; u < kM; ++u) {
      const uint32_t e1 = sl[u].e1;
      if (e1 == 0u) break;
      if ((uint64_t)(e1 - 1u) < oldest) continue;
      if ((uint64_t)(e1 - 1u) >= enear) continue;
      const int hm = __builtin_popcountll(q01 ^ sl[u].s01) + __builtin_popcount(q2 ^ sl[u].s2);
      s.cand_hm[nc] = (uint8_t)hm;
      s.cand_e[nc] = e1 - 1u;
      ++cnt[hm + 1];
      ++nc;
    }
  }
  for (int h = 1; h < kSk + 2; ++h) cnt[h] += cnt[h - 1];   // cnt[h] = start of distance h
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
    for (int i = 0; i < nall && npre < kPre; ++i) {"""

new_sem1 = """#if PORT_CMX_MEAS
  const int cmx_probe = cmx_meas::g_sem_flip1 + 1;
  const int cmx_pre = cmx_meas::g_sem_pre1;
#else
  constexpr int cmx_probe = kProbe;
  constexpr int cmx_pre = kPre;
#endif
  size_t bix[kL * kProbe];
  {
    const uint32_t part = (uint32_t)((((uint64_t)strom_pb + 1u) * 0x9E3779B97F4A7C15ull) >> (64 - kB));
    int32_t dh[kL * kB];
    SemDotPm1<kD>(&s.hyp[0][0], kL * kB, s.ck, dh);
    for (int tb = 0; tb < kL; ++tb) {
      uint32_t h = 0;
      int32_t ad[kB];   // |dot| per bit position (position kB-1-j for hyperplane j)
      for (int j = 0; j < kB; ++j) {
        const int32_t d = dh[tb * kB + j];
        h = (h << 1) | (d > 0 ? 1u : 0u);
#if PORT_CMX_MEAS
        if (__builtin_expect(cmx_meas::g_semtel, 0)) cmx_meas::g_sem_hyp1[tb * kB + j] += d > 0 ? 1u : 0u;   // research CMX_SEMTEL
#endif
        ad[kB - 1 - j] = d < 0 ? -d : d;
      }
      h ^= part;
      s.chb[tb] = h;
      // the kFlip least certain positions, ties to the lower position
      int ord[kB];
      for (int pp = 0; pp < kB; ++pp) {
        int j = pp;
        while (j > 0 && ad[ord[j - 1]] > ad[pp]) { ord[j] = ord[j - 1]; --j; }
        ord[j] = pp;
      }
      bix[tb * cmx_probe] = ((size_t)tb << kB) + h;
      for (int fl = 1; fl < cmx_probe; ++fl) bix[tb * cmx_probe + fl] = ((size_t)tb << kB) + (h ^ (1u << ord[fl - 1]));
    }
  }
  // the first buckets of the scan load while the sketch is computed
  if (q_ok)
    for (int tp = 0; tp < kPf && tp < kL * cmx_probe; ++tp) SemPfBucket(s.slot + bix[tp] * kM);
  uint64_t q01 = 0;
  uint32_t q2 = 0;
  {
    int32_t dk[kSk];
    SemDotPm1<kD>(&s.skp[0][0], kSk, s.ck, dk);
    for (int j = 0; j < kSk; ++j) {
      if (dk[j] > 0) {
        if (j < 64) q01 |= 1ull << j; else q2 |= 1u << (j - 64);
      }
    }
  }
  s.c01 = q01;
  s.c2 = q2;
  s.pend = s_ok;
  if (!q_ok) return;   // stored, not looked up
#if PORT_CMX_MEAS
  if (__builtin_expect(cmx_meas::g_semdump != nullptr, 0)) cmx_meas::g_semrec.flags |= 2u;
#endif
  // 6. query: the buckets in table order (own, then the flipped ones),
  // sketch distances of the valid entries at least kGap stream bytes back;
  // counting sort by distance keeps the visiting order on ties, an entry met
  // again is skipped; the cmx_pre first are re-ranked by the int4 cosine
  const int kNB = kL * cmx_probe;
  const uint64_t oldest = s.nins > kN ? s.nins - kN : 0;
  const uint64_t enear = spos + 1 >= (uint64_t)kGap ? s.nh[(spos + 1 - kGap) & 4095] : 0;
  int nc = 0;
  int cnt[kSk + 2];
  for (int h = 0; h < kSk + 2; ++h) cnt[h] = 0;
  for (int tp = 0; tp < kNB; ++tp) {
    if (tp + kPf < kNB) SemPfBucket(s.slot + bix[tp + kPf] * kM);
    const Slot* sl = s.slot + bix[tp] * kM;
    for (int u = 0; u < kM; ++u) {
      const uint32_t e1 = sl[u].e1;
      if (e1 == 0u) break;
      if ((uint64_t)(e1 - 1u) < oldest) continue;
      if ((uint64_t)(e1 - 1u) >= enear) continue;
      const int hm = __builtin_popcountll(q01 ^ sl[u].s01) + __builtin_popcount(q2 ^ sl[u].s2);
      s.cand_hm[nc] = (uint8_t)hm;
      s.cand_e[nc] = e1 - 1u;
      ++cnt[hm + 1];
      ++nc;
    }
  }
  for (int h = 1; h < kSk + 2; ++h) cnt[h] += cnt[h - 1];   // cnt[h] = start of distance h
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
    for (int i = 0; i < nall && npre < cmx_pre; ++i) {"""

assert pr.count(old_sem1) == 1, "old_sem1 count mismatch"
pr = pr.replace(old_sem1, new_sem1, 1)

# 4. Extra cache(s) (CmxSem2Byte): qp2, sp2, flip2, pre2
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
  const bool q_ok = p1 < (double)cmx_meas::g_sem_qp2 / 1000.0;   // looked up (v8g CMX_SEM_QP2)
  const bool s_ok = p1 < (double)cmx_meas::g_sem_sp2 / 1000.0;   // stored (v8g CMX_SEM_SP2)"""
assert pr.count(old_qp2) == 1, "old_qp2 count mismatch"
pr = pr.replace(old_qp2, new_qp2, 1)

old_sem2 = """  size_t bix[kL * kProbe];
  {
    const uint32_t part = (uint32_t)((((uint64_t)strom_pb + 1u) * 0x9E3779B97F4A7C15ull) >> (64 - kB));
    int32_t dh[kL * kB];
    SemDotPm1<kD>(&s.hyp[0][0], kL * kB, s.ck, dh);
    for (int tb = 0; tb < kL; ++tb) {
      uint32_t h = 0;
      int32_t ad[kB];   // |dot| per bit position (position kB-1-j for hyperplane j)
      for (int j = 0; j < kB; ++j) {
        const int32_t d = dh[tb * kB + j];
        h = (h << 1) | (d > 0 ? 1u : 0u);
        ad[kB - 1 - j] = d < 0 ? -d : d;
      }
      h ^= part;
      s.chb[tb] = h;
      // the kFlip least certain positions, ties to the lower position
      int ord[kB];
      for (int pp = 0; pp < kB; ++pp) {
        int j = pp;
        while (j > 0 && ad[ord[j - 1]] > ad[pp]) { ord[j] = ord[j - 1]; --j; }
        ord[j] = pp;
      }
      bix[tb * kProbe] = ((size_t)tb << kB) + h;
      for (int fl = 1; fl < kProbe; ++fl) bix[tb * kProbe + fl] = ((size_t)tb << kB) + (h ^ (1u << ord[fl - 1]));
    }
  }
  // the first buckets of the scan load while the sketch is computed
  if (q_ok)
    for (int tp = 0; tp < kPf; ++tp) SemPfBucket(s.slot + bix[tp] * kM);
  uint64_t q01 = 0;
  uint32_t q2 = 0;
  {
    int32_t dk[kSk];
    SemDotPm1<kD>(&s.skp[0][0], kSk, s.ck, dk);
    for (int j = 0; j < kSk; ++j) {
      if (dk[j] > 0) {
        if (j < 64) q01 |= 1ull << j; else q2 |= 1u << (j - 64);
      }
    }
  }
  s.c01 = q01;
  s.c2 = q2;
  s.pend = s_ok;
  if (!q_ok) return;   // stored, not looked up
  // 6. query: the buckets in table order (own, then the flipped ones),
  // sketch distances of the valid entries at least kGap stream bytes back;
  // counting sort by distance keeps the visiting order on ties, an entry met
  // again is skipped; the kPre first are re-ranked by the int4 cosine
  constexpr int kNB = kL * kProbe;
  const uint64_t oldest = s.nins > kN ? s.nins - kN : 0;
  const uint64_t enear = spos + 1 >= (uint64_t)kGap ? s.nh[(spos + 1 - kGap) & 4095] : 0;
  int nc = 0;
  int cnt[kSk + 2];
  for (int h = 0; h < kSk + 2; ++h) cnt[h] = 0;
  for (int tp = 0; tp < kNB; ++tp) {
    if (tp + kPf < kNB) SemPfBucket(s.slot + bix[tp + kPf] * kM);
    const Slot* sl = s.slot + bix[tp] * kM;
    for (int u = 0; u < kM; ++u) {
      const uint32_t e1 = sl[u].e1;
      if (e1 == 0u) break;
      if ((uint64_t)(e1 - 1u) < oldest) continue;
      if ((uint64_t)(e1 - 1u) >= enear) continue;
      const int hm = __builtin_popcountll(q01 ^ sl[u].s01) + __builtin_popcount(q2 ^ sl[u].s2);
      s.cand_hm[nc] = (uint8_t)hm;
      s.cand_e[nc] = e1 - 1u;
      ++cnt[hm + 1];
      ++nc;
    }
  }
  for (int h = 1; h < kSk + 2; ++h) cnt[h] += cnt[h - 1];   // cnt[h] = start of distance h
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
    for (int i = 0; i < nall && npre < kPre; ++i) {"""

new_sem2 = """  const int cmx_probe = cmx_meas::g_sem_flip2 + 1;
  const int cmx_pre = cmx_meas::g_sem_pre2;
  size_t bix[kL * kProbe];
  {
    const uint32_t part = (uint32_t)((((uint64_t)strom_pb + 1u) * 0x9E3779B97F4A7C15ull) >> (64 - kB));
    int32_t dh[kL * kB];
    SemDotPm1<kD>(&s.hyp[0][0], kL * kB, s.ck, dh);
    for (int tb = 0; tb < kL; ++tb) {
      uint32_t h = 0;
      int32_t ad[kB];   // |dot| per bit position (position kB-1-j for hyperplane j)
      for (int j = 0; j < kB; ++j) {
        const int32_t d = dh[tb * kB + j];
        h = (h << 1) | (d > 0 ? 1u : 0u);
        ad[kB - 1 - j] = d < 0 ? -d : d;
      }
      h ^= part;
      s.chb[tb] = h;
      // the kFlip least certain positions, ties to the lower position
      int ord[kB];
      for (int pp = 0; pp < kB; ++pp) {
        int j = pp;
        while (j > 0 && ad[ord[j - 1]] > ad[pp]) { ord[j] = ord[j - 1]; --j; }
        ord[j] = pp;
      }
      bix[tb * cmx_probe] = ((size_t)tb << kB) + h;
      for (int fl = 1; fl < cmx_probe; ++fl) bix[tb * cmx_probe + fl] = ((size_t)tb << kB) + (h ^ (1u << ord[fl - 1]));
    }
  }
  // the first buckets of the scan load while the sketch is computed
  if (q_ok)
    for (int tp = 0; tp < kPf && tp < kL * cmx_probe; ++tp) SemPfBucket(s.slot + bix[tp] * kM);
  uint64_t q01 = 0;
  uint32_t q2 = 0;
  {
    int32_t dk[kSk];
    SemDotPm1<kD>(&s.skp[0][0], kSk, s.ck, dk);
    for (int j = 0; j < kSk; ++j) {
      if (dk[j] > 0) {
        if (j < 64) q01 |= 1ull << j; else q2 |= 1u << (j - 64);
      }
    }
  }
  s.c01 = q01;
  s.c2 = q2;
  s.pend = s_ok;
  if (!q_ok) return;   // stored, not looked up
  // 6. query: the buckets in table order (own, then the flipped ones),
  // sketch distances of the valid entries at least kGap stream bytes back;
  // counting sort by distance keeps the visiting order on ties, an entry met
  // again is skipped; the cmx_pre first are re-ranked by the int4 cosine
  const int kNB = kL * cmx_probe;
  const uint64_t oldest = s.nins > kN ? s.nins - kN : 0;
  const uint64_t enear = spos + 1 >= (uint64_t)kGap ? s.nh[(spos + 1 - kGap) & 4095] : 0;
  int nc = 0;
  int cnt[kSk + 2];
  for (int h = 0; h < kSk + 2; ++h) cnt[h] = 0;
  for (int tp = 0; tp < kNB; ++tp) {
    if (tp + kPf < kNB) SemPfBucket(s.slot + bix[tp + kPf] * kM);
    const Slot* sl = s.slot + bix[tp] * kM;
    for (int u = 0; u < kM; ++u) {
      const uint32_t e1 = sl[u].e1;
      if (e1 == 0u) break;
      if ((uint64_t)(e1 - 1u) < oldest) continue;
      if ((uint64_t)(e1 - 1u) >= enear) continue;
      const int hm = __builtin_popcountll(q01 ^ sl[u].s01) + __builtin_popcount(q2 ^ sl[u].s2);
      s.cand_hm[nc] = (uint8_t)hm;
      s.cand_e[nc] = e1 - 1u;
      ++cnt[hm + 1];
      ++nc;
    }
  }
  for (int h = 1; h < kSk + 2; ++h) cnt[h] += cnt[h - 1];   // cnt[h] = start of distance h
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
    for (int i = 0; i < nall && npre < cmx_pre; ++i) {"""

assert pr.count(old_sem2) == 1, "old_sem2 count mismatch"
pr = pr.replace(old_sem2, new_sem2, 1)

# 5. Pipelined 8-ahead s.key prefetch in both SemByteStart and CmxSem2Byte (exact count == 2 each)
old_dedup_pf = "          __builtin_prefetch(s.key + (size_t)(e & (kN - 1)) * kKB);   // its ring key, for the re-rank"
new_dedup_pf = "          if (npre <= 8) __builtin_prefetch(s.key + (size_t)(e & (kN - 1)) * kKB);   // prime first 8 ring keys"
c_dpf = pr.count(old_dedup_pf)
assert c_dpf == 2, f"old_dedup_pf count={c_dpf}"
pr = pr.replace(old_dedup_pf, new_dedup_pf)

old_cos_hdr = """  for (int a = 0; a < npre; ++a) {
    const uint32_t ri = pid[a] & (kN - 1);"""
new_cos_hdr = """  for (int a = 0; a < npre; ++a) {
    if (a + 8 < npre) __builtin_prefetch(s.key + (size_t)(pid[a + 8] & (kN - 1)) * kKB);
    const uint32_t ri = pid[a] & (kN - 1);"""
c_cos = pr.count(old_cos_hdr)
assert c_cos == 2, f"old_cos_hdr count={c_cos}"
pr = pr.replace(old_cos_hdr, new_cos_hdr)

with open("src/predictor.cpp", "w") as f:
    f.write(pr)

print("Patched semantic_cache.h, cmx_meas.h, predictor.cpp cleanly for cmix_p0_v8g.")
PY

make CC=clang++-18 prof_use -j2 > ~/hutter_work/bin/build_p0_v8g.log 2>&1 || {
  echo "BUILD FAILED:"
  tail -n 30 ~/hutter_work/bin/build_p0_v8g.log
  exit 1
}

cp -f cmix ~/hutter_work/bin/cmix_p0_v8g
chmod +x ~/hutter_work/bin/cmix_p0_v8g
ls -lh ~/hutter_work/bin/cmix_p0_v8g

# 500K smoke test on Core 0 with full v8g env vars
SD="$HOME/hutter_work/runs/smoke_p0_v8g"
rm -rf "$SD" && mkdir -p "$SD"
cd "$SD"
cp -f ~/hutter_work/bed/.dict .dict
cp -f ~/hutter_work/bed/censpruef_vs3.bin .vs3
cp -f ~/hutter_work/src/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5 weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5
unset CMX_FXLS CMX_MIXSKIP_TEXT CMX_MIXSKIP_L0 CMX_MIXSKIP_L1 CMX_SEMKEYS CMX_SEM_SP2 CMX_ADEPTH_TAU CMX_ADEPTH_MODE CMX_ADEPTH_TAU_CODE || true
CMX_STOP_AT=500000 CMX_SEMKEY2=12 CMX_FW_BLOCKS=8 BITL_SEQ=0 CMX_FX_LAZY=1 CMX_SEM_FLIP1=5 CMX_SEM_PRE1=256 CMX_SEM_QP1=970 CMX_SEM_FLIP2=3 CMX_SEM_PRE2=192 CMX_SEM_QP2=930 CMX_ZVAR=132 CMX_Z3LR=1.6 CMX_SEMIN=2 CMX_WL_MIXGRAD=0.3 CMX_WL_TEXT=1 OMP_NUM_THREADS=1 \
  /usr/bin/time -v taskset -c 0 ~/hutter_work/bin/cmix_p0_v8g -n ~/hutter_work/bed/censpruef_strom.bin ./aus > smoke.log 2>&1
rc=$?
echo "SMOKE exit=$rc"
grep -E "CMX |CMXTEL|CMXCFG|CMX stop|Maximum resident|E[0-9]|error" smoke.log || true
rm -rf "$SD"
echo "BUILD_P0_V8G_DONE"
