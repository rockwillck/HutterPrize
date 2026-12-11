import os, sys

root = sys.argv[1]

def replace_once(rel_path, target, replacement):
    p = os.path.join(root, rel_path)
    with open(p, "r", encoding="utf-8") as f:
        txt = f.read()
    cnt = txt.count(target)
    if cnt != 1:
        raise RuntimeError(f"{rel_path}: expected 1 match for {target!r}, found {cnt}")
    txt = txt.replace(target, replacement, 1)
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        f.write(txt)
    print("Patched", rel_path)

# 1. src/cmx_meas.h
replace_once(
    "src/cmx_meas.h",
    "inline bool g_z3_on = false;",
    "inline bool g_z3_on = false;\ninline bool g_meta_done = false;\nalignas(32) inline float g_l12_key[192] = {};"
)

# 2. src/runner.cpp
replace_once(
    "src/runner.cpp",
    "    if (metablock::mk.MetaEndet()) {\n      ppmd_meta::block_fertig = true;\n    }",
    "    if (metablock::mk.MetaEndet()) {\n      ppmd_meta::block_fertig = true;\n#if PORT_CMX_MEAS\n      cmx_meas::g_meta_done = true;\n#endif\n    }"
)

# 3. src/bit_head.cpp
replace_once(
    "src/bit_head.cpp",
    "  const long long cmx_seq = cmx_meas::g_bitl_seq;",
    "  const long long cmx_seq = (cmx_meas::g_bitl_seq == 0 && !cmx_meas::g_meta_done) ? 1024 : cmx_meas::g_bitl_seq;"
)

# 4. src/tf1/opt/model_opt.cpp
replace_once(
    "src/tf1/opt/model_opt.cpp",
    "      if (__builtin_expect((cmx_meas::g_sk_lmask >> l) & 1u, 0) && !kv_last)\n        std::memcpy(cmx_meas::g_sk_key[l], r->x, sizeof(float) * D);",
    "      if (__builtin_expect((cmx_meas::g_sk_lmask >> l) & 1u, 0) && !kv_last)\n        std::memcpy(cmx_meas::g_sk_key[l], r->x, sizeof(float) * D);\n      if (l == 12 && !kv_last)\n        std::memcpy(cmx_meas::g_l12_key, r->x, sizeof(float) * D);"
)

# 5. src/semantic_cache.h
replace_once(
    "src/semantic_cache.h",
    "  int8_t proj[kD][192];",
    "  int8_t proj[kD][192];\n  int8_t proj12[kD][192];"
)
replace_once(
    "src/semantic_cache.h",
    "  double kmu[192];\n  uint32_t kcnt;\n  float kmuf[192];   // the mean as float once kcnt == kCen (kmf: set)",
    "  double kmu[192];\n  double kmu12[192];\n  uint32_t kcnt;\n  float kmuf[192];   // the mean as float once kcnt == kCen (kmf: set)\n  float kmuf12[192];"
)

# 6. src/predictor.cpp - SemInit proj12
replace_once(
    "src/predictor.cpp",
    "  uint64_t r = 0x5EC0CAC4E2ULL;\n  for (int a = 0; a < kD; ++a)\n    for (int c = 0; c < 192; ++c) s.proj[a][c] = (SemRng(r) >> 31) ? 1 : -1;",
    "  uint64_t r = 0x5EC0CAC4E2ULL;\n  for (int a = 0; a < kD; ++a)\n    for (int c = 0; c < 192; ++c) s.proj[a][c] = (SemRng(r) >> 31) ? 1 : -1;\n  uint64_t r12 = 0x5EC0CAC4E2ULL ^ (12ULL * 0x9E3779B97F4A7C15ULL);\n  for (int a = 0; a < kD; ++a)\n    for (int c = 0; c < 192; ++c) s.proj12[a][c] = (SemRng(r12) >> 31) ? 1 : -1;"
)

# 7. src/predictor.cpp - SemByteStart fused L15 + L12 key
old_block = """  float xc[192];
  {
    const bool kc_ok = p1 < (double)kCalqE3 / 1000.0;
#if PORT_CMX_MEAS
    const uint32_t cmx_kcen = cmx_meas::g_sem_kcen ? cmx_meas::g_sem_kcen : kCen;   // research CMX_SEM_KCEN
    if (kc_ok && s.kcnt < cmx_kcen) {
#else
    if (kc_ok && s.kcnt < kCen) {
#endif
      for (int c = 0; c < 192; ++c) s.kmu[c] += (double)x[c];
      ++s.kcnt;
    }
    const double inv = s.kcnt ? 1.0 / (double)s.kcnt : 0.0;
#if PORT_CMX_MEAS
    if (s.kcnt < cmx_kcen) {
#else
    if (s.kcnt < kCen) {
#endif
      for (int c = 0; c < 192; ++c) xc[c] = x[c] - (float)(s.kmu[c] * inv);
    } else {   // frozen: the float mean once
      if (!s.kmf) {
        for (int c = 0; c < 192; ++c) s.kmuf[c] = (float)(s.kmu[c] * inv);
        s.kmf = 1;
      }
      for (int c = 0; c < 192; ++c) xc[c] = x[c] - s.kmuf[c];
    }
    x = xc;
  }
  alignas(32) int8_t q[192];
  {
    float m = 0.0f;
    for (int c = 0; c < 192; ++c) { const float a = fabsf(x[c]); if (a > m) m = a; }
    // x / (m / 127) as the compiler evaluates it: x * (127 / m); clamped to
    // +-127, rounded to nearest (as lrintf), eight lanes at a time
    const __m256 rv = _mm256_set1_ps(m > 0.0f ? 127.0f / m : 1.0f);
    const __m256 hi = _mm256_set1_ps(127.0f), lo = _mm256_set1_ps(-127.0f);
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    for (int c = 0; c < 192; c += 32) {
      __m256i v[4];
      for (int i = 0; i < 4; ++i)
        v[i] = _mm256_cvtps_epi32(_mm256_max_ps(_mm256_min_ps(_mm256_mul_ps(_mm256_loadu_ps(x + c + 8 * i), rv), hi), lo));
      const __m256i b = _mm256_packs_epi16(_mm256_packs_epi32(v[0], v[1]), _mm256_packs_epi32(v[2], v[3]));
      _mm256_store_si256((__m256i*)(q + c), _mm256_permutevar8x32_epi32(b, perm));
    }
  }
  int32_t y[kD];
  SemDotPm1<192>(&s.proj[0][0], kD, q, y);"""

new_block = """  const float* x12 = cmx_meas::g_l12_key;
  float xc[192], xc12[192];
  {
    const bool kc_ok = p1 < (double)kCalqE3 / 1000.0;
    const uint32_t cmx_kcen = cmx_meas::g_sem_kcen ? cmx_meas::g_sem_kcen : kCen;
    if (kc_ok && s.kcnt < cmx_kcen) {
      for (int c = 0; c < 192; ++c) {
        s.kmu[c] += (double)x[c];
        s.kmu12[c] += (double)x12[c];
      }
      ++s.kcnt;
    }
    const double inv = s.kcnt ? 1.0 / (double)s.kcnt : 0.0;
    if (s.kcnt < cmx_kcen) {
      for (int c = 0; c < 192; ++c) {
        xc[c] = x[c] - (float)(s.kmu[c] * inv);
        xc12[c] = x12[c] - (float)(s.kmu12[c] * inv);
      }
    } else {
      if (!s.kmf) {
        for (int c = 0; c < 192; ++c) {
          s.kmuf[c] = (float)(s.kmu[c] * inv);
          s.kmuf12[c] = (float)(s.kmu12[c] * inv);
        }
        s.kmf = 1;
      }
      for (int c = 0; c < 192; ++c) {
        xc[c] = x[c] - s.kmuf[c];
        xc12[c] = x12[c] - s.kmuf12[c];
      }
    }
    x = xc;
  }
  auto quant192 = [](const float* src, int8_t* dst) {
    float m = 0.0f;
    for (int c = 0; c < 192; ++c) { const float a = fabsf(src[c]); if (a > m) m = a; }
    const __m256 rv = _mm256_set1_ps(m > 0.0f ? 127.0f / m : 1.0f);
    const __m256 hi = _mm256_set1_ps(127.0f), lo = _mm256_set1_ps(-127.0f);
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    for (int c = 0; c < 192; c += 32) {
      __m256i v[4];
      for (int i = 0; i < 4; ++i)
        v[i] = _mm256_cvtps_epi32(_mm256_max_ps(_mm256_min_ps(_mm256_mul_ps(_mm256_loadu_ps(src + c + 8 * i), rv), hi), lo));
      const __m256i b = _mm256_packs_epi16(_mm256_packs_epi32(v[0], v[1]), _mm256_packs_epi32(v[2], v[3]));
      _mm256_store_si256((__m256i*)(dst + c), _mm256_permutevar8x32_epi32(b, perm));
    }
  };
  alignas(32) int8_t q[192], q12[192];
  quant192(x, q);
  quant192(xc12, q12);
  int32_t y[kD], y12[kD];
  SemDotPm1<192>(&s.proj[0][0], kD, q, y);
  SemDotPm1<192>(&s.proj12[0][0], kD, q12, y12);
  for (int a = 0; a < kD; ++a) y[a] = (2 * y[a] + y12[a]) / 3;"""

replace_once("src/predictor.cpp", old_block, new_block)
print("All build_l12 edits applied cleanly.")
