#!/usr/bin/env python3
"""Copy ~/hutter_work/build_p0_v14_sem16 -> ~/hutter_work/build_p0_v17_legal_fast:
  1) src/predictor.cpp: share 64 MiB sem_.hist across primary & secondary caches (-64 MiB -> ~9.84 GiB)
     and bit-exact partial-cutoff counting sort in SemByteStart & CmxSem2Byte (keep kN=24/24, kB=17, kM=31/31).
  2) src/cmx_meas.h: add CMX_FW_DU runtime knob (default 0.0).
  3) src/tf1/opt/glue.{h,cpp}: add head_plm_softcap_softmax_savec / head_plm_softcap_softmax_reusec.
  4) src/tf1/opt/model_opt.cpp: reuse prior_c + runtime-gated CMX_FW_DU online unembedding/bias/PLM head.
  5) makefile: test TF1_CXXFLAGS += -flto in prof_use; auto-revert only if 500k identity fails or xz6 bloat > 2 KB.
Verify 500k bit-exact identity (CMX_FW_DU=0) vs v14_sem16 and encode/decode lockstep (CMX_FW_DU=2.0).
"""
import lzma
import os
import re
import shutil
import subprocess
import sys

HW = os.path.expanduser("~/hutter_work")
SRC_DIR = f"{HW}/build_p0_v14_sem16"
DST_DIR = f"{HW}/build_p0_v17_legal_fast"
OUT_BIN = f"{HW}/bin/cmix_p0_v17_legal_fast"
V14_BIN = f"{HW}/bin/cmix_p0_v14_sem16"
V8G_BIN = f"{HW}/bin/cmix_p0_v8g"
V14_500K_OUT = f"{HW}/runs/v14_sem16_rt500k/out_v14.cmx"
SHIPPED_C5 = f"{HW}/src/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5"


def replace_exact(txt: str, old: str, new: str, expected_count: int, label: str) -> str:
    cnt = txt.count(old)
    assert cnt == expected_count, f"[{label}] expected count={expected_count}, got {cnt}"
    return txt.replace(old, new)


def patch_files():
    # 1. src/predictor.cpp: share sem_.hist (-64 MiB) + partial-cutoff counting sort (kN unchanged)
    pred_p = f"{DST_DIR}/src/predictor.cpp"
    pred = open(pred_p, "r").read()
    marker = "__attribute__((noinline)) COLD_SIZE_ATTR void Predictor::CmxSem2Init(int sk)"
    idx = pred.index(marker)
    head = pred[:idx]
    tail = pred[idx:]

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

    old_sort = """  for (int h = 1; h < kSk + 2; ++h) cnt[h] += cnt[h - 1];   // cnt[h] = start of distance h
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
            __builtin_prefetch(s.key + (size_t)(e & (kN - 1)) * kKB);
            __builtin_prefetch(s.kn2 + (size_t)(e & (kN - 1)));
          }
          break;
        }
        if (s.dke[x] == e) break;
      }
    }
  }"""

    new_sort = """  for (int h = 1; h < kSk + 2; ++h) cnt[h] += cnt[h - 1];   // cnt[h] = start of distance h
  int h_cut = 0;
  while (h_cut < kSk && cnt[h_cut + 1] < cmx_pre * 2) ++h_cut;
  for (int i = 0; i < nc; ++i) {
    const int hm = s.cand_hm[i];
    if (hm <= h_cut) s.ord_e[cnt[hm]++] = s.cand_e[i];
  }
  // after pass 1 cnt[h_cut] equals original cnt[h_cut + 1] = exact end of distance h_cut
  int npre = 0;
  uint32_t pid[kPre];
  {
    if (++s.dstamp == 0) {   // wrap: forget all stamps
      for (int x = 0; x < kDedup; ++x) s.dst[x] = 0;
      s.dstamp = 1;
    }
    const uint32_t st = s.dstamp;
    const int n1 = cnt[h_cut];
    int i_dedup = 0;
    for (; i_dedup < n1 && npre < cmx_pre; ++i_dedup) {
      const uint32_t e = s.ord_e[i_dedup];
      for (uint32_t x = (e * 0x9E3779B1u) >> (32 - kDedupLog);; x = (x + 1) & (kDedup - 1)) {
        if (s.dst[x] != st) {
          s.dst[x] = st;
          s.dke[x] = e;
          pid[npre++] = e;
          if (npre <= 8) {
            __builtin_prefetch(s.key + (size_t)(e & (kN - 1)) * kKB);
            __builtin_prefetch(s.kn2 + (size_t)(e & (kN - 1)));
          }
          break;
        }
        if (s.dke[x] == e) break;
      }
    }
    if (npre < cmx_pre && h_cut < kSk) {
      for (int i = 0; i < nc; ++i) {
        const int hm = s.cand_hm[i];
        if (hm > h_cut) s.ord_e[cnt[hm]++] = s.cand_e[i];
      }
      const int nall = cnt[kSk];
      for (; i_dedup < nall && npre < cmx_pre; ++i_dedup) {
        const uint32_t e = s.ord_e[i_dedup];
        for (uint32_t x = (e * 0x9E3779B1u) >> (32 - kDedupLog);; x = (x + 1) & (kDedup - 1)) {
          if (s.dst[x] != st) {
            s.dst[x] = st;
            s.dke[x] = e;
            pid[npre++] = e;
            if (npre <= 8) {
              __builtin_prefetch(s.key + (size_t)(e & (kN - 1)) * kKB);
              __builtin_prefetch(s.kn2 + (size_t)(e & (kN - 1)));
            }
            break;
          }
          if (s.dke[x] == e) break;
        }
      }
    }
  }"""

    head = replace_exact(head, old_sort, new_sort, 1, "SemByteStart partial-cutoff sort")
    tail = replace_exact(tail, old_sort, new_sort, 1, "CmxSem2Byte partial-cutoff sort")
    open(pred_p, "w").write(head + tail)

    # 2. src/cmx_meas.h: add g_fw_du / CMX_FW_DU
    cm_p = f"{DST_DIR}/src/cmx_meas.h"
    cm = open(cm_p, "r").read()
    cm = replace_exact(
        cm,
        "inline double g_fwk_mul = 1.0;",
        "inline double g_fwk_mul = 1.0;\ninline double g_fw_du = 0.0;",
        1,
        "cmx_meas.h g_fw_du decl",
    )
    cm = replace_exact(
        cm,
        '  g_fwk_mul = EnvD("CMX_FWK_MUL", 1.0);',
        '  g_fwk_mul = EnvD("CMX_FWK_MUL", 1.0);\n  g_fw_du = EnvD("CMX_FW_DU", 0.0);\n  if (g_fw_du < 0.0) g_fw_du = 0.0;',
        1,
        "cmx_meas.h Read CMX_FW_DU",
    )
    cm = replace_exact(
        cm,
        "g_sem_pre1 != 128 || g_sem_pre2 != 128 || g_sem_qp1 != 990 || g_sem_qp2 != 990 || g_sem_sp2 != 950) {",
        "g_sem_pre1 != 128 || g_sem_pre2 != 128 || g_sem_qp1 != 990 || g_sem_qp2 != 990 || g_sem_sp2 != 950 || g_fw_du != 0.0) {",
        1,
        "cmx_meas.h CMXCFG condition",
    )
    cm = replace_exact(
        cm,
        '    fprintf(stderr, "CMXCFG_V8G flip=%d/%d pre=%d/%d qp=%d/%d sp2=%d\\n",\n            g_sem_flip1, g_sem_flip2, g_sem_pre1, g_sem_pre2, g_sem_qp1, g_sem_qp2, g_sem_sp2);',
        '    fprintf(stderr, "CMXCFG_V8G flip=%d/%d pre=%d/%d qp=%d/%d sp2=%d fw_du=%.6g\\n",\n            g_sem_flip1, g_sem_flip2, g_sem_pre1, g_sem_pre2, g_sem_qp1, g_sem_qp2, g_sem_sp2, g_fw_du);',
        1,
        "cmx_meas.h CMXCFG_V8G print",
    )
    cm = replace_exact(
        cm,
        "  g_fwk_mul = 1.0;",
        "  g_fwk_mul = 1.0;\n  g_fw_du = 0.0;",
        1,
        "cmx_meas.h EntryApply reset g_fw_du",
    )
    open(cm_p, "w").write(cm)

    # 3. src/tf1/opt/glue.h & src/tf1/opt/glue.cpp
    gh_p = f"{DST_DIR}/src/tf1/opt/glue.h"
    gh = open(gh_p, "r").read()
    gh = replace_exact(
        gh,
        "void head_plm_softcap_softmax(float* l, const float* prior, float hdot,\n                              float* probs);",
        "void head_plm_softcap_softmax(float* l, const float* prior, float hdot,\n                              float* probs);\n"
        "void head_plm_softcap_softmax_savec(float* l, const float* prior, float hdot,\n                                    float* probs, float* prior_c_out);\n"
        "void head_plm_softcap_softmax_reusec(float* l, const float* prior_c, float hdot,\n                                     float* probs, float* softcap_out);",
        1,
        "glue.h savec/reusec decls",
    )
    open(gh_p, "w").write(gh)

    gc_p = f"{DST_DIR}/src/tf1/opt/glue.cpp"
    gc = open(gc_p, "r").read()
    old_plm_end = """  const float den = hsum256_naive(_mm256_add_ps(acc0, acc1));
  const __m256 vden = _mm256_set1_ps(den);
  for (int i = 0; i < 208; i += 8)
    _mm256_storeu_ps(probs + i,
                     _mm256_div_ps(_mm256_loadu_ps(probs + i), vden));
}

void probs_to_f16"""
    new_plm_end = """  const float den = hsum256_naive(_mm256_add_ps(acc0, acc1));
  const __m256 vden = _mm256_set1_ps(den);
  for (int i = 0; i < 208; i += 8)
    _mm256_storeu_ps(probs + i,
                     _mm256_div_ps(_mm256_loadu_ps(probs + i), vden));
}

void head_plm_softcap_softmax_savec(float* l, const float* prior, float hdot,
                                    float* probs, float* prior_c_out) {
  const __m256 v15 = _mm256_set1_ps(15.0f);
  alignas(32) float a[208];
  for (int i = 0; i < 208; i += 8)
    _mm256_store_ps(a + i, _mm256_div_ps(_mm256_loadu_ps(l + i), v15));
  for (int i = 0; i < 208; i += 16) {
    _mm256_storeu_ps(l + i, _mm256_mul_ps(v15, tanh256_ps(_mm256_load_ps(a + i))));
    _mm256_storeu_ps(l + i + 8,
                     _mm256_mul_ps(v15, tanh256_ps(_mm256_load_ps(a + i + 8))));
  }
  const __m256 vmin = _mm256_set1_ps(1.17549435e-38f);
  const __m256 vcap = _mm256_set1_ps(-12.0f);
  alignas(32) float c[208];
  __m256 cs0 = _mm256_setzero_ps();
  __m256 cs1 = _mm256_setzero_ps();
  for (int i = 0; i < 208; i += 16) {
    __m256 c0 = _mm256_max_ps(
        log256_ps(_mm256_max_ps(_mm256_loadu_ps(prior + i), vmin)), vcap);
    __m256 c1 = _mm256_max_ps(
        log256_ps(_mm256_max_ps(_mm256_loadu_ps(prior + i + 8), vmin)), vcap);
    _mm256_store_ps(c + i, c0);
    _mm256_store_ps(c + i + 8, c1);
    cs0 = _mm256_add_ps(cs0, c0);
    cs1 = _mm256_add_ps(cs1, c1);
  }
  const __m256 vmean =
      _mm256_set1_ps(hsum256_naive(_mm256_add_ps(cs0, cs1)) / 208.0f);
  const __m256 vw =
      softplus256_ps(_mm256_set1_ps(hdot + 0.5413248546129181f));
  __m256 vmax0 = _mm256_set1_ps(-INFINITY);
  __m256 vmax1 = vmax0;
  for (int i = 0; i < 208; i += 16) {
    __m256 pc0 = _mm256_sub_ps(_mm256_load_ps(c + i), vmean);
    __m256 pc1 = _mm256_sub_ps(_mm256_load_ps(c + i + 8), vmean);
    _mm256_storeu_ps(prior_c_out + i, pc0);
    _mm256_storeu_ps(prior_c_out + i + 8, pc1);
    __m256 l0 = _mm256_fmadd_ps(vw, pc0, _mm256_loadu_ps(l + i));
    __m256 l1 = _mm256_fmadd_ps(vw, pc1, _mm256_loadu_ps(l + i + 8));
    _mm256_storeu_ps(l + i, l0);
    _mm256_storeu_ps(l + i + 8, l1);
    vmax0 = _mm256_max_ps(vmax0, l0);
    vmax1 = _mm256_max_ps(vmax1, l1);
  }
  const __m256 vm = _mm256_set1_ps(hmax256(_mm256_max_ps(vmax0, vmax1)));
  __m256 acc0 = _mm256_setzero_ps();
  __m256 acc1 = _mm256_setzero_ps();
  for (int i = 0; i < 208; i += 16) {
    __m256 e0 = exp256_ps(_mm256_sub_ps(_mm256_loadu_ps(l + i), vm));
    __m256 e1 = exp256_ps(_mm256_sub_ps(_mm256_loadu_ps(l + i + 8), vm));
    _mm256_storeu_ps(probs + i, e0);
    _mm256_storeu_ps(probs + i + 8, e1);
    acc0 = _mm256_add_ps(acc0, e0);
    acc1 = _mm256_add_ps(acc1, e1);
  }
  const float den = hsum256_naive(_mm256_add_ps(acc0, acc1));
  const __m256 vden = _mm256_set1_ps(den);
  for (int i = 0; i < 208; i += 8)
    _mm256_storeu_ps(probs + i,
                     _mm256_div_ps(_mm256_loadu_ps(probs + i), vden));
}

void head_plm_softcap_softmax_reusec(float* l, const float* prior_c, float hdot,
                                     float* probs, float* softcap_out) {
  const __m256 v15 = _mm256_set1_ps(15.0f);
  alignas(32) float a[208];
  for (int i = 0; i < 208; i += 8)
    _mm256_store_ps(a + i, _mm256_div_ps(_mm256_loadu_ps(l + i), v15));
  for (int i = 0; i < 208; i += 16) {
    __m256 c0 = _mm256_mul_ps(v15, tanh256_ps(_mm256_load_ps(a + i)));
    __m256 c1 = _mm256_mul_ps(v15, tanh256_ps(_mm256_load_ps(a + i + 8)));
    _mm256_storeu_ps(l + i, c0);
    _mm256_storeu_ps(l + i + 8, c1);
    _mm256_storeu_ps(softcap_out + i, c0);
    _mm256_storeu_ps(softcap_out + i + 8, c1);
  }
  const __m256 vw =
      softplus256_ps(_mm256_set1_ps(hdot + 0.5413248546129181f));
  __m256 vmax0 = _mm256_set1_ps(-INFINITY);
  __m256 vmax1 = vmax0;
  for (int i = 0; i < 208; i += 16) {
    __m256 l0 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(prior_c + i),
                                _mm256_loadu_ps(l + i));
    __m256 l1 = _mm256_fmadd_ps(vw, _mm256_loadu_ps(prior_c + i + 8),
                                _mm256_loadu_ps(l + i + 8));
    _mm256_storeu_ps(l + i, l0);
    _mm256_storeu_ps(l + i + 8, l1);
    vmax0 = _mm256_max_ps(vmax0, l0);
    vmax1 = _mm256_max_ps(vmax1, l1);
  }
  const __m256 vm = _mm256_set1_ps(hmax256(_mm256_max_ps(vmax0, vmax1)));
  __m256 acc0 = _mm256_setzero_ps();
  __m256 acc1 = _mm256_setzero_ps();
  for (int i = 0; i < 208; i += 16) {
    __m256 e0 = exp256_ps(_mm256_sub_ps(_mm256_loadu_ps(l + i), vm));
    __m256 e1 = exp256_ps(_mm256_sub_ps(_mm256_loadu_ps(l + i + 8), vm));
    _mm256_storeu_ps(probs + i, e0);
    _mm256_storeu_ps(probs + i + 8, e1);
    acc0 = _mm256_add_ps(acc0, e0);
    acc1 = _mm256_add_ps(acc1, e1);
  }
  const float den = hsum256_naive(_mm256_add_ps(acc0, acc1));
  const __m256 vden = _mm256_set1_ps(den);
  for (int i = 0; i < 208; i += 8)
    _mm256_storeu_ps(probs + i,
                     _mm256_div_ps(_mm256_loadu_ps(probs + i), vden));
}

void probs_to_f16"""
    gc = replace_exact(gc, old_plm_end, new_plm_end, 1, "glue.cpp savec/reusec")
    open(gc_p, "w").write(gc)

    # 4. src/tf1/opt/model_opt.cpp
    mo_p = f"{DST_DIR}/src/tf1/opt/model_opt.cpp"
    mo = open(mo_p, "r").read()
    mo = replace_exact(
        mo,
        "  alignas(64) float fw_logits[208],\n                    fw_probs208[208];",
        "  alignas(64) float fw_logits[208],\n                    fw_probs208[208];\n"
        "  alignas(64) float fw_prior_c[V];\n"
        "  alignas(64) float fw_dU[V][D];\n"
        "  alignas(64) float fw_db[V];\n"
        "  float fw_dplm;\n"
        "  float fw_hdot;",
        1,
        "model_opt.cpp fw_dU members",
    )
    mo = replace_exact(
        mo,
        """    qgemv_f32(M.unembed.m, fw_q, fw_logits);
    alignas(64) float raw[208];
    std::memcpy(raw, fw_logits, sizeof(raw));
    head_softcap_softmax(fw_logits, fw_probs208);  // fw_logits -> 15 tanh(l/15)
    head_plm_softcap_softmax(raw, prior_f32, dot192(M.plm_w, fw_xn), fw_probs208);""",
        """    qgemv_f32(M.unembed.m, fw_q, fw_logits);
#if PORT_CMX_MEAS
    if (__builtin_expect(cmx_meas::g_fw_du > 0.0, 0)) {
      for (int o = 0; o < V; o++) fw_logits[o] += dot192(fw_dU[o], fw_xn) + fw_db[o];
    }
#endif
    float hdot = dot192(M.plm_w, fw_xn);
#if PORT_CMX_MEAS
    if (__builtin_expect(cmx_meas::g_fw_du > 0.0, 0)) {
      hdot += fw_dplm;
      fw_hdot = hdot;
    }
#endif
    alignas(64) float raw[208];
    std::memcpy(raw, fw_logits, sizeof(raw));
    head_plm_softcap_softmax_reusec(raw, fw_prior_c, hdot, fw_probs208, fw_logits);""",
        1,
        "model_opt.cpp fw_head",
    )
    mo = replace_exact(
        mo,
        """    const double kap =
        (1500.0e-6 + (6000.0e-6 - 1500.0e-6) / (1.0 + double(fw_t) / 8000.0))
        ;
#endif
    fw_t++;""",
        """    const double kap =
        (1500.0e-6 + (6000.0e-6 - 1500.0e-6) / (1.0 + double(fw_t) / 8000.0))
        ;
#endif
#if PORT_CMX_MEAS
    if (__builtin_expect(cmx_meas::g_fw_du > 0.0, 0)) {
      const float ku = static_cast<float>(cmx_meas::g_fw_du * kap);
      const float step_u = ku / (1.0f + float(D));
      const float step_b = ku * 0.25f;
      for (int o = 0; o < V; o++) {
        const float g = dl[o];
        fw_db[o] -= step_b * g;
        if (std::fabs(g) > 1e-4f) {
          const __m256 vs = _mm256_set1_ps(step_u * g);
          float* row = fw_dU[o];
          for (int i = 0; i < D; i += 8)
            _mm256_store_ps(row + i, _mm256_sub_ps(_mm256_load_ps(row + i),
                                                   _mm256_mul_ps(vs, _mm256_load_ps(fw_xn + i))));
        }
      }
      float g_plm = 0.0f, c2 = 0.0f;
      for (int o = 0; o < V; o++) {
        const float d = fw_probs208[o] - (o == int(y) ? 1.0f : 0.0f);
        const float ci = fw_prior_c[o];
        g_plm += d * ci;
        c2 += ci * ci;
      }
      const float sig = 1.0f / (1.0f + std::exp(-(fw_hdot + 0.5413248546129181f)));
      fw_dplm -= step_b * (sig * g_plm) / (1.0f + c2);
      if (fw_dplm > 2.0f) fw_dplm = 2.0f;
      else if (fw_dplm < -2.0f) fw_dplm = -2.0f;
    }
#endif
    fw_t++;""",
        1,
        "model_opt.cpp fw_update",
    )
    mo = replace_exact(
        mo,
        "head_plm_softcap_softmax(logits, prior_f32, dot192(M.plm_w, xn), probs208);",
        "head_plm_softcap_softmax_savec(logits, prior_f32, dot192(M.plm_w, xn), probs208, fw_prior_c);",
        1,
        "model_opt.cpp step savec",
    )
    open(mo_p, "w").write(mo)

    # 5. makefile: add prof_use: TF1_CXXFLAGS += -flto
    mk_p = f"{DST_DIR}/makefile"
    mk = open(mk_p, "r").read()
    mk = replace_exact(
        mk,
        "prof_use: CPPFLAGS_PART-THAT-SHOULD-BE-FAST += -flto",
        "prof_use: CPPFLAGS_PART-THAT-SHOULD-BE-FAST += -flto\nprof_use: TF1_CXXFLAGS += -flto",
        1,
        "makefile TF1_CXXFLAGS += -flto",
    )
    open(mk_p, "w").write(mk)


def compile_bin(log_suffix: str = "") -> None:
    log_p = f"{HW}/bin/build_p0_v17_legal_fast{log_suffix}.log"
    with open(log_p, "w") as lf:
        proc = subprocess.run(["make", "CC=clang++-18", "prof_use", "-j4"], cwd=DST_DIR, stdout=lf, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        print("BUILD FAILED! Tail:")
        print("\n".join(open(log_p).read().splitlines()[-40:]))
        sys.exit(1)
    shutil.copyfile(f"{DST_DIR}/cmix", OUT_BIN)
    os.chmod(OUT_BIN, 0o755)
    print(f"[build_v17_legal_fast] Built {OUT_BIN} (log={log_p})", flush=True)


def run_500k(fw_du_val: str, tag: str, check_v14_identity: bool) -> tuple[int, int, str]:
    rt_dir = f"{HW}/runs/v17_legal_fast_{tag}_rt500k"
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
        "CMX_FW_DU": fw_du_val,
    })

    p_enc = subprocess.run(
        ["/usr/bin/time", "-v", "taskset", "-c", "0", OUT_BIN, "-n", "slice500k.bin", "out_v17.cmx"],
        cwd=rt_dir, env=env, capture_output=True, text=True,
    )
    enc_txt = p_enc.stdout + p_enc.stderr
    open(f"{rt_dir}/enc.log", "w").write(enc_txt)
    assert p_enc.returncode == 0, f"v17 {tag} 500k enc failed rc={p_enc.returncode}:\n{enc_txt[-600:]}"

    m_rss = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", enc_txt)
    rss_kib = int(m_rss.group(1)) if m_rss else -1
    m_ela = re.search(r"Elapsed \(wall clock\) time \([^)]+\):\s*(\S+)", enc_txt)
    ela_s = m_ela.group(1) if m_ela else "?"
    assert 0 < rss_kib <= 10485760, f"500k Peak RSS {rss_kib:,} KiB exceeded 10,485,760 KiB!"

    if fw_du_val != "0" and fw_du_val != "0.0":
        assert f"fw_du={fw_du_val.rstrip('.0')}" in enc_txt or "fw_du=2" in enc_txt, (
            f"Expected fw_du={fw_du_val} in CMXCFG_V8G! Tail:\n{enc_txt[:600]}"
        )

    s_v17 = os.path.getsize(f"{rt_dir}/out_v17.cmx")
    if check_v14_identity:
        cmp_enc = subprocess.run(["cmp", V14_500K_OUT, f"{rt_dir}/out_v17.cmx"])
        if cmp_enc.returncode != 0 or s_v17 != 146871:
            return s_v17, rss_kib, f"MISMATCH_V14:{ela_s}"

    shutil.copyfile(f"{HW}/bed/censpruef_vs3.bin", f"{rt_dir}/.vs3")
    p_dec = subprocess.run(
        ["taskset", "-c", "0", OUT_BIN, "-d", "out_v17.cmx", "dec_v17"],
        cwd=rt_dir, env=env, capture_output=True, text=True,
    )
    open(f"{rt_dir}/dec.log", "w").write(p_dec.stdout + p_dec.stderr)
    temp_p = f"{rt_dir}/dec_v17.cmix.temp"
    assert os.path.exists(temp_p) and os.path.getsize(temp_p) == 500000, f"decode missing/bad temp size; dec rc={p_dec.returncode}"
    cmp_dec = subprocess.run(["cmp", "slice500k.bin", "dec_v17.cmix.temp"], cwd=rt_dir)
    assert cmp_dec.returncode == 0, f"500k {tag} decode bit-exact cmp FAILED!"
    return s_v17, rss_kib, ela_s


def main():
    assert os.path.getsize(SHIPPED_C5) == 3744629
    assert os.path.getsize(V14_500K_OUT) == 146871
    if "--skip-build" not in sys.argv:
        if os.path.exists(DST_DIR):
            shutil.rmtree(DST_DIR)
        subprocess.run(["cp", "-a", SRC_DIR, DST_DIR], check=True)
        patch_files()
        print("[build_v17_legal_fast] Patched predictor/cmx_meas/glue/model_opt/makefile; compiling prof_use -j4...", flush=True)
        compile_bin()

    raw_v8g = open(V8G_BIN, "rb").read()
    raw_v14 = open(V14_BIN, "rb").read()
    xz_v8g = len(lzma.compress(raw_v8g, format=lzma.FORMAT_XZ, preset=6))
    xz_v14 = len(lzma.compress(raw_v14, format=lzma.FORMAT_XZ, preset=6))

    raw_v17 = open(OUT_BIN, "rb").read()
    xz_v17 = len(lzma.compress(raw_v17, format=lzma.FORMAT_XZ, preset=6))
    print(
        f"[size] v8g: xz6={xz_v8g:,} | v14: xz6={xz_v14:,} | v17: raw={len(raw_v17):,} xz6={xz_v17:,} "
        f"(vs v14={xz_v17-xz_v14:+,} B, vs v8g={xz_v17-xz_v8g:+,} B)",
        flush=True,
    )

    s_du0, rss0, ela0 = run_500k("0", "du0", check_v14_identity=True)
    if "--skip-build" not in sys.argv and (ela0.startswith("MISMATCH_V14") or (xz_v17 - xz_v14) > 2048):
        print(f"[build_v17_legal_fast] Reverting TF1_CXXFLAGS += -flto (du0={s_du0}, xz_delta={xz_v17-xz_v14:+,}) and rebuilding...", flush=True)
        mk_p = f"{DST_DIR}/makefile"
        mk = open(mk_p, "r").read()
        mk = replace_exact(
            mk,
            "prof_use: CPPFLAGS_PART-THAT-SHOULD-BE-FAST += -flto\nprof_use: TF1_CXXFLAGS += -flto",
            "prof_use: CPPFLAGS_PART-THAT-SHOULD-BE-FAST += -flto",
            1,
            "makefile revert TF1_CXXFLAGS += -flto",
        )
        open(mk_p, "w").write(mk)
        compile_bin("_nolto")
        raw_v17 = open(OUT_BIN, "rb").read()
        xz_v17 = len(lzma.compress(raw_v17, format=lzma.FORMAT_XZ, preset=6))
        print(
            f"[size nolto] v17: raw={len(raw_v17):,} xz6={xz_v17:,} (vs v14={xz_v17-xz_v14:+,} B, vs v8g={xz_v17-xz_v8g:+,} B)",
            flush=True,
        )
        s_du0, rss0, ela0 = run_500k("0", "du0", check_v14_identity=True)

    assert not ela0.startswith("MISMATCH_V14") and s_du0 == 146871, f"500k CMX_FW_DU=0 identity FAILED! got {s_du0}, {ela0}"
    print(f"[500k du=0 VERIFIED] out_v17.cmx == out_v14.cmx ({s_du0:,} B, cmp=0) | dec cmp=0 | RSS={rss0:,} KiB | Elapsed={ela0}", flush=True)

    s_du2, rss2, ela2 = run_500k("2.0", "du2", check_v14_identity=False)
    print(f"[500k du=2.0 VERIFIED] out_v17.cmx={s_du2:,} B ({s_du2-s_du0:+,} B vs du=0) | dec cmp=0 | RSS={rss2:,} KiB | Elapsed={ela2}", flush=True)


if __name__ == "__main__":
    main()
