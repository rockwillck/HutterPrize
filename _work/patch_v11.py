#!/usr/bin/env python3
"""Patch build_p0_v11 with CMX_SEM_WHITEN, CMX_SEM2_NOPB, and CMX_FW_ART (all default 0, 0 B parity)."""
import os

ROOT = os.path.expanduser("~/hutter_work/build_p0_v11")


def rep1(path: str, old: str, new: str, tag: str):
    p = os.path.join(ROOT, path)
    txt = open(p, "r").read()
    cnt = txt.count(old)
    assert cnt == 1, f"[{tag}] expected 1 match in {path}, got {cnt}"
    open(p, "w").write(txt.replace(old, new, 1))
    print(f"OK [{tag}] -> {path}")


# 1. src/cmx_meas.h
rep1(
    "src/cmx_meas.h",
    "inline int g_sem_sp2 = 950;   // kSpE3 override for extra cache(s)",
    """inline int g_sem_sp2 = 950;   // kSpE3 override for extra cache(s)
inline int g_sem_whiten = 0;  // v11 CMX_SEM_WHITEN: 1 = standardize SEMCACHE keys by running mean/std
inline int g_sem2_nopb = 0;   // v11 CMX_SEM2_NOPB: 1 = drop prev-byte XOR on cache2, 2 = drop on half tables (1&2)
inline int g_fw_art = 0;      // v11 CMX_FW_ART: 1/2 = per-article fw schedule reset (denom 8000 / 2000)""",
    "cmx_meas_decls",
)

rep1(
    "src/cmx_meas.h",
    '  if (getenv("CMX_SEM_SP2")) g_sem_sp2 = (int)Env("CMX_SEM_SP2");',
    """  if (getenv("CMX_SEM_SP2")) g_sem_sp2 = (int)Env("CMX_SEM_SP2");
  if (getenv("CMX_SEM_WHITEN")) g_sem_whiten = (int)Env("CMX_SEM_WHITEN");
  if (getenv("CMX_SEM2_NOPB")) g_sem2_nopb = (int)Env("CMX_SEM2_NOPB");
  if (getenv("CMX_FW_ART")) g_fw_art = (int)Env("CMX_FW_ART");""",
    "cmx_meas_env",
)

rep1(
    "src/cmx_meas.h",
    '      g_sem_pre1 != 128 || g_sem_pre2 != 128 || g_sem_qp1 != 990 || g_sem_qp2 != 990 || g_sem_sp2 != 950) {',
    '      g_sem_pre1 != 128 || g_sem_pre2 != 128 || g_sem_qp1 != 990 || g_sem_qp2 != 990 || g_sem_sp2 != 950 || g_sem_whiten || g_sem2_nopb || g_fw_art) {',
    "cmx_meas_changed",
)

rep1(
    "src/cmx_meas.h",
    """    fprintf(stderr, "CMXCFG_V8G flip=%d/%d pre=%d/%d qp=%d/%d sp2=%d\\n",
            g_sem_flip1, g_sem_flip2, g_sem_pre1, g_sem_pre2, g_sem_qp1, g_sem_qp2, g_sem_sp2);""",
    """    fprintf(stderr, "CMXCFG_V8G flip=%d/%d pre=%d/%d qp=%d/%d sp2=%d\\n",
            g_sem_flip1, g_sem_flip2, g_sem_pre1, g_sem_pre2, g_sem_qp1, g_sem_qp2, g_sem_sp2);
    if (g_sem_whiten || g_sem2_nopb || g_fw_art) {
      fprintf(stderr, "CMXCFG_V11 sem_whiten=%d sem2_nopb=%d fw_art=%d\\n", g_sem_whiten, g_sem2_nopb, g_fw_art);
    }""",
    "cmx_meas_log",
)

rep1(
    "src/cmx_meas.h",
    "  g_sem_sp2 = 950;",
    """  g_sem_sp2 = 950;
  g_sem_whiten = 0;
  g_sem2_nopb = 0;
  g_fw_art = 0;""",
    "cmx_meas_entry",
)

# 2. src/semantic_cache.h
rep1(
    "src/semantic_cache.h",
    """  double kmu[192];
  uint32_t kcnt;
  float kmuf[192];   // the mean as float once kcnt == kCen (kmf: set)
  int kmf;""",
    """  double kmu[192];
  double ksq[192];
  uint32_t kcnt;
  float kmuf[192];   // the mean as float once kcnt == kCen (kmf: set)
  float kistd[192];  // inverse std when CMX_SEM_WHITEN=1
  int kmf;""",
    "sem_state_fields",
)

# 3. src/predictor.cpp - Cache 1 standardization
rep1(
    "src/predictor.cpp",
    """#if PORT_CMX_MEAS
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
    }""",
    """#if PORT_CMX_MEAS
    const uint32_t cmx_kcen = cmx_meas::g_sem_kcen ? cmx_meas::g_sem_kcen : kCen;   // research CMX_SEM_KCEN
    if (kc_ok && s.kcnt < cmx_kcen) {
      if (cmx_meas::g_sem_whiten) {
        for (int c = 0; c < 192; ++c) {
          const double vc = (double)x[c];
          s.kmu[c] += vc;
          s.ksq[c] += vc * vc;
        }
      } else {
        for (int c = 0; c < 192; ++c) s.kmu[c] += (double)x[c];
      }
      ++s.kcnt;
    }
    const double inv = s.kcnt ? 1.0 / (double)s.kcnt : 0.0;
    if (s.kcnt < cmx_kcen) {
      if (cmx_meas::g_sem_whiten && s.kcnt >= 32) {
        for (int c = 0; c < 192; ++c) {
          const double mu = s.kmu[c] * inv;
          const double var = s.ksq[c] * inv - mu * mu;
          const float istd = 1.0f / sqrtf((float)(var > 1e-4 ? var : 1e-4));
          xc[c] = (x[c] - (float)mu) * istd;
        }
      } else {
        for (int c = 0; c < 192; ++c) xc[c] = x[c] - (float)(s.kmu[c] * inv);
      }
    } else {   // frozen: the float mean once
      if (!s.kmf) {
        if (cmx_meas::g_sem_whiten) {
          for (int c = 0; c < 192; ++c) {
            const double mu = s.kmu[c] * inv;
            const double var = s.ksq[c] * inv - mu * mu;
            s.kmuf[c] = (float)mu;
            s.kistd[c] = 1.0f / sqrtf((float)(var > 1e-4 ? var : 1e-4));
          }
        } else {
          for (int c = 0; c < 192; ++c) s.kmuf[c] = (float)(s.kmu[c] * inv);
        }
        s.kmf = 1;
      }
      if (cmx_meas::g_sem_whiten) {
        for (int c = 0; c < 192; ++c) xc[c] = (x[c] - s.kmuf[c]) * s.kistd[c];
      } else {
        for (int c = 0; c < 192; ++c) xc[c] = x[c] - s.kmuf[c];
      }
    }
#else
    if (kc_ok && s.kcnt < kCen) {
      for (int c = 0; c < 192; ++c) s.kmu[c] += (double)x[c];
      ++s.kcnt;
    }
    const double inv = s.kcnt ? 1.0 / (double)s.kcnt : 0.0;
    if (s.kcnt < kCen) {
      for (int c = 0; c < 192; ++c) xc[c] = x[c] - (float)(s.kmu[c] * inv);
    } else {   // frozen: the float mean once
      if (!s.kmf) {
        for (int c = 0; c < 192; ++c) s.kmuf[c] = (float)(s.kmu[c] * inv);
        s.kmf = 1;
      }
      for (int c = 0; c < 192; ++c) xc[c] = x[c] - s.kmuf[c];
    }
#endif""",
    "pred_c1_whiten",
)

# 4. src/predictor.cpp - Cache 1 hash nopb (only mode 2 skips upper half tables)
rep1(
    "src/predictor.cpp",
    """#if PORT_CMX_MEAS
  const int cmx_probe = cmx_meas::g_sem_flip1 + 1;""",
    """#if PORT_CMX_MEAS
  const int cmx_probe = cmx_meas::g_sem_flip1 + 1;""",
    "check_c1_ctx",
)
# Find exact unique block for Cache 1 h ^= part
rep1(
    "src/predictor.cpp",
    """#if PORT_CMX_MEAS
        if (__builtin_expect(cmx_meas::g_semtel, 0)) cmx_meas::g_sem_hyp1[tb * kB + j] += d > 0 ? 1u : 0u;   // research CMX_SEMTEL
#endif
        ad[kB - 1 - j] = d < 0 ? -d : d;
      }
      h ^= part;""",
    """#if PORT_CMX_MEAS
        if (__builtin_expect(cmx_meas::g_semtel, 0)) cmx_meas::g_sem_hyp1[tb * kB + j] += d > 0 ? 1u : 0u;   // research CMX_SEMTEL
#endif
        ad[kB - 1 - j] = d < 0 ? -d : d;
      }
#if PORT_CMX_MEAS
      if (!(cmx_meas::g_sem2_nopb == 2 && tb >= kL / 2)) h ^= part;
#else
      h ^= part;
#endif""",
    "pred_c1_nopb",
)

# 5. src/predictor.cpp - Cache 2 standardization & hash nopb
rep1(
    "src/predictor.cpp",
    """  const float* x = cmx_meas::g_sk_layer[sk] == cmx_meas::kSkRel ? tf1_engine_->LastKey()
                                                               : cmx_meas::g_sk_key[cmx_meas::g_sk_layer[sk]];
  float xc[192];
  {
    const bool kc_ok = p1 < (double)kCalqE3 / 1000.0;
    if (kc_ok && s.kcnt < kCen) {
      for (int c = 0; c < 192; ++c) s.kmu[c] += (double)x[c];
      ++s.kcnt;
    }
    const double inv = s.kcnt ? 1.0 / (double)s.kcnt : 0.0;
    if (s.kcnt < kCen) {
      for (int c = 0; c < 192; ++c) xc[c] = x[c] - (float)(s.kmu[c] * inv);
    } else {   // frozen: the float mean once
      if (!s.kmf) {
        for (int c = 0; c < 192; ++c) s.kmuf[c] = (float)(s.kmu[c] * inv);
        s.kmf = 1;
      }
      for (int c = 0; c < 192; ++c) xc[c] = x[c] - s.kmuf[c];
    }
    x = xc;
  }""",
    """  const float* x = cmx_meas::g_sk_layer[sk] == cmx_meas::kSkRel ? tf1_engine_->LastKey()
                                                               : cmx_meas::g_sk_key[cmx_meas::g_sk_layer[sk]];
  float xc[192];
  {
    const bool kc_ok = p1 < (double)kCalqE3 / 1000.0;
    if (kc_ok && s.kcnt < kCen) {
      if (cmx_meas::g_sem_whiten) {
        for (int c = 0; c < 192; ++c) {
          const double vc = (double)x[c];
          s.kmu[c] += vc;
          s.ksq[c] += vc * vc;
        }
      } else {
        for (int c = 0; c < 192; ++c) s.kmu[c] += (double)x[c];
      }
      ++s.kcnt;
    }
    const double inv = s.kcnt ? 1.0 / (double)s.kcnt : 0.0;
    if (s.kcnt < kCen) {
      if (cmx_meas::g_sem_whiten && s.kcnt >= 32) {
        for (int c = 0; c < 192; ++c) {
          const double mu = s.kmu[c] * inv;
          const double var = s.ksq[c] * inv - mu * mu;
          const float istd = 1.0f / sqrtf((float)(var > 1e-4 ? var : 1e-4));
          xc[c] = (x[c] - (float)mu) * istd;
        }
      } else {
        for (int c = 0; c < 192; ++c) xc[c] = x[c] - (float)(s.kmu[c] * inv);
      }
    } else {   // frozen: the float mean once
      if (!s.kmf) {
        if (cmx_meas::g_sem_whiten) {
          for (int c = 0; c < 192; ++c) {
            const double mu = s.kmu[c] * inv;
            const double var = s.ksq[c] * inv - mu * mu;
            s.kmuf[c] = (float)mu;
            s.kistd[c] = 1.0f / sqrtf((float)(var > 1e-4 ? var : 1e-4));
          }
        } else {
          for (int c = 0; c < 192; ++c) s.kmuf[c] = (float)(s.kmu[c] * inv);
        }
        s.kmf = 1;
      }
      if (cmx_meas::g_sem_whiten) {
        for (int c = 0; c < 192; ++c) xc[c] = (x[c] - s.kmuf[c]) * s.kistd[c];
      } else {
        for (int c = 0; c < 192; ++c) xc[c] = x[c] - s.kmuf[c];
      }
    }
    x = xc;
  }""",
    "pred_c2_whiten",
)

rep1(
    "src/predictor.cpp",
    """      for (int j = 0; j < kB; ++j) {
        const int32_t d = dh[tb * kB + j];
        h = (h << 1) | (d > 0 ? 1u : 0u);
        ad[kB - 1 - j] = d < 0 ? -d : d;
      }
      h ^= part;""",
    """      for (int j = 0; j < kB; ++j) {
        const int32_t d = dh[tb * kB + j];
        h = (h << 1) | (d > 0 ? 1u : 0u);
        ad[kB - 1 - j] = d < 0 ? -d : d;
      }
      if (!(cmx_meas::g_sem2_nopb == 1 || (cmx_meas::g_sem2_nopb == 2 && tb >= kL / 2))) h ^= part;""",
    "pred_c2_nopb",
)

# 6. src/tf1/opt/model_opt.cpp - CMX_FW_ART
rep1(
    "src/tf1/opt/model_opt.cpp",
    "  uint64_t fw_t;      // update counter of the step schedule",
    """  uint64_t fw_t;      // update counter of the step schedule
  uint64_t fw_art_t;  // per-article update counter""",
    "mopt_fw_art_decl",
)

rep1(
    "src/tf1/opt/model_opt.cpp",
    """    t = 0;  // invalidates the KV rings (validity is [0, t] within an article)
    rope_off = rope_position_offset;""",
    """    fw_art_t = 0;
    t = 0;  // invalidates the KV rings (validity is [0, t] within an article)
    rope_off = rope_position_offset;""",
    "mopt_fw_art_reset",
)

rep1(
    "src/tf1/opt/model_opt.cpp",
    """#if PORT_CMX_MEAS
    const double kap = __builtin_expect(cmx_meas::g_fwk_mul != 1.0, 0)
        ? cmx_meas::g_fwk_mul * (1500.0e-6 + (6000.0e-6 - 1500.0e-6) / (1.0 + double(fw_t) / 8000.0))
        : (1500.0e-6 + (6000.0e-6 - 1500.0e-6) / (1.0 + double(fw_t) / 8000.0));
#else
    const double kap =
        (1500.0e-6 + (6000.0e-6 - 1500.0e-6) / (1.0 + double(fw_t) / 8000.0))
        ;
#endif
    fw_t++;""",
    """#if PORT_CMX_MEAS
    const double fw_cnt = cmx_meas::g_fw_art ? double(fw_art_t) : double(fw_t);
    const double fw_den = (cmx_meas::g_fw_art >= 2) ? 2000.0 : 8000.0;
    const double kap = __builtin_expect(cmx_meas::g_fwk_mul != 1.0, 0)
        ? cmx_meas::g_fwk_mul * (1500.0e-6 + (6000.0e-6 - 1500.0e-6) / (1.0 + fw_cnt / fw_den))
        : (1500.0e-6 + (6000.0e-6 - 1500.0e-6) / (1.0 + fw_cnt / fw_den));
#else
    const double kap =
        (1500.0e-6 + (6000.0e-6 - 1500.0e-6) / (1.0 + double(fw_t) / 8000.0))
        ;
#endif
    fw_t++;
    fw_art_t++;""",
    "mopt_fw_art_sched",
)

print("PATCH_V11_OK")
