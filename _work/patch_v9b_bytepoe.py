import os
from pathlib import Path

SRC = Path("/home/william_choi-kim/hutter_work/build_p0_v9b/src")

BYTE_POE_H = r"""#ifndef BYTE_POE_H
#define BYTE_POE_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include "semantic_cache.h"
#include "transformer.h"

namespace byte_poe {

struct State {
  static constexpr int kV = transformer::kSetSize;  // 208
  static constexpr int kCtx = 72;                   // 4 cls x 6 pb_grp x 3 mlen_bin
  static constexpr int kNF = 7;                     // ltf, lfw, lpp, lsc1, lsc2, mfeat, gfeat
  static constexpr int kNE = 5;                     // ptf, pfw, ppp, psc1, psc2

  float w_poe[kCtx][kNF];
  float g2_poe[kCtx][kNF];
  float a_moe[kCtx][kNE];
  uint8_t i2b[kV];
  bool inited = false;

  bool has_prev = false;
  int prev_ctx = 0;
  int prev_m_idx = -1;
  int prev_g_idx = -1;
  float prev_m_val = 0.0f;
  float prev_g_val = 0.0f;
  float prev_p[kNE][kV];
  float prev_logp[kNE][kV];
  float prev_poe[kV];
  float prev_moe[kV];

  void Init() {
    for (int i = 0; i < kV; ++i) i2b[i] = 0;
    for (int b = 0; b < 256; ++b) {
      if (transformer::InSet(b)) {
        const int idx = transformer::g_b2i[b];
        if (idx >= 0 && idx < kV) i2b[idx] = static_cast<uint8_t>(b);
      }
    }
    static constexpr float kInitW[kNF] = {0.45f, 0.30f, 0.25f, 0.12f, 0.08f, 0.40f, 0.25f};
    static constexpr float kInitA[kNE] = {0.35f, 0.25f, 0.20f, 0.12f, 0.08f};
    for (int c = 0; c < kCtx; ++c) {
      for (int k = 0; k < kNF; ++k) {
        w_poe[c][k] = kInitW[k];
        g2_poe[c][k] = 1.0f;
      }
      for (int e = 0; e < kNE; ++e) {
        a_moe[c][e] = kInitA[e];
      }
    }
    has_prev = false;
    inited = true;
  }

  inline void UpdatePrev(int strom_pb) {
    if (!has_prev) return;
    has_prev = false;
    strom_pb &= 0xFF;
    if (!transformer::InSet(strom_pb)) return;
    const int target = transformer::g_b2i[strom_pb];
    if (target < 0 || target >= kV) return;
    const int c = prev_ctx;

    // 1. PoE cross-entropy AdaGrad update
    constexpr float kLrPoe = 0.06f;
    for (int e = 0; e < kNE; ++e) {
      float dot = 0.0f;
      const float* __restrict__ lp = prev_logp[e];
      for (int i = 0; i < kV; ++i) dot += prev_poe[i] * lp[i];
      const float g = dot - lp[target];
      g2_poe[c][e] += g * g;
      float w = w_poe[c][e] - (kLrPoe / sqrtf(g2_poe[c][e])) * g;
      if (w < -0.5f) w = -0.5f;
      else if (w > 4.0f) w = 4.0f;
      w_poe[c][e] = w;
    }
    if (prev_m_idx >= 0) {
      const float g = (prev_poe[prev_m_idx] - (target == prev_m_idx ? 1.0f : 0.0f)) * prev_m_val;
      g2_poe[c][5] += g * g;
      float w = w_poe[c][5] - (kLrPoe / sqrtf(g2_poe[c][5])) * g;
      if (w < -0.5f) w = -0.5f;
      else if (w > 4.0f) w = 4.0f;
      w_poe[c][5] = w;
    }
    if (prev_g_idx >= 0) {
      const float g = (prev_poe[prev_g_idx] - (target == prev_g_idx ? 1.0f : 0.0f)) * prev_g_val;
      g2_poe[c][6] += g * g;
      float w = w_poe[c][6] - (kLrPoe / sqrtf(g2_poe[c][6])) * g;
      if (w < -0.5f) w = -0.5f;
      else if (w > 4.0f) w = 4.0f;
      w_poe[c][6] = w;
    }

    // 2. MoE exponentiated gradient (Hedge) update
    const float p_mix = prev_moe[target] > 1e-7f ? prev_moe[target] : 1e-7f;
    float asum = 0.0f;
    for (int e = 0; e < kNE; ++e) {
      float r = prev_p[e][target] / p_mix;
      if (r > 50.0f) r = 50.0f;
      float upd = 0.04f * (r - 1.0f);
      if (upd > 2.0f) upd = 2.0f;
      else if (upd < -2.0f) upd = -2.0f;
      float na = a_moe[c][e] * expf(upd);
      if (na < 1e-3f) na = 1e-3f;
      a_moe[c][e] = na;
      asum += na;
    }
    const float ainv = 1.0f / asum;
    for (int e = 0; e < kNE; ++e) a_moe[c][e] *= ainv;
  }

  inline void NormAndLog256(const float* src256, float* dst_p, float* dst_log) {
    float s = 0.0f;
    for (int i = 0; i < kV; ++i) {
      float v = src256[i2b[i]];
      if (!(v > 0.0f)) v = 0.0f;
      dst_p[i] = v;
      s += v;
    }
    if (!(s > 0.0f)) {
      const float u = 1.0f / static_cast<float>(kV);
      const float lu = logf(u);
      for (int i = 0; i < kV; ++i) {
        dst_p[i] = u;
        dst_log[i] = lu;
      }
      return;
    }
    const float inv = 1.0f / s;
    for (int i = 0; i < kV; ++i) {
      const float p = dst_p[i] * inv;
      dst_p[i] = p;
      dst_log[i] = logf(p > 1e-5f ? p : 1e-5f);
    }
  }

  inline void BuildSem(const semantic_cache::State* sc, const float* p_tf, const float* lp_tf,
                       float* dst_p, float* dst_log) {
    if (!sc || sc->nn <= 0 || !(sc->wsum > 0.0)) {
      for (int i = 0; i < kV; ++i) {
        dst_p[i] = p_tf[i];
        dst_log[i] = lp_tf[i];
      }
      return;
    }
    for (int i = 0; i < kV; ++i) dst_p[i] = 0.05f * p_tf[i];
    const float inv_w = 0.95f / static_cast<float>(sc->wsum);
    const int ngr = sc->ngr;
    for (int g = 0; g < ngr; ++g) {
      const int b = sc->gb[g];
      if (transformer::InSet(b)) {
        const int idx = transformer::g_b2i[b];
        if (idx >= 0 && idx < kV) dst_p[idx] += inv_w * static_cast<float>(sc->gm[g][0]);
      }
    }
    float s = 0.0f;
    for (int i = 0; i < kV; ++i) s += dst_p[i];
    const float inv = s > 0.0f ? (1.0f / s) : (1.0f / static_cast<float>(kV));
    for (int i = 0; i < kV; ++i) {
      const float p = dst_p[i] * inv;
      dst_p[i] = p;
      dst_log[i] = logf(p > 1e-5f ? p : 1e-5f);
    }
  }

  inline void Step(int strom_pb,
                   const float* tf256, const float* fw256, const float* pp256,
                   const semantic_cache::State& sem1, const semantic_cache::State* sem2,
                   int m_byte, int m_len, bool have_gram, int gram_byte,
                   float* out_poe, float* out_moe) {
    if (!inited) Init();
    NormAndLog256(tf256, prev_p[0], prev_logp[0]);
    NormAndLog256(fw256, prev_p[1], prev_logp[1]);
    NormAndLog256(pp256, prev_p[2], prev_logp[2]);
    BuildSem(&sem1, prev_p[0], prev_logp[0], prev_p[3], prev_logp[3]);
    BuildSem(sem2, prev_p[0], prev_logp[0], prev_p[4], prev_logp[4]);

    const int m_idx = (m_len > 0 && m_byte >= 0 && m_byte < 256 && transformer::InSet(m_byte))
                          ? transformer::g_b2i[m_byte]
                          : -1;
    const float m_val = (m_idx >= 0) ? 0.25f * log1pf(static_cast<float>(m_len)) : 0.0f;
    const int g_idx = (have_gram && gram_byte >= 0 && gram_byte < 256 && transformer::InSet(gram_byte))
                          ? transformer::g_b2i[gram_byte]
                          : -1;
    const float g_val = (g_idx >= 0) ? 1.0f : 0.0f;

    const int cls = (sem1.nn > 0 && sem1.cls >= 1 && sem1.cls <= 3) ? sem1.cls : 0;
    const int pb = strom_pb & 0xFF;
    const int pb_grp = (pb == ' ' || pb == '\n') ? 0
        : ((pb >= 'a' && pb <= 'z') || (pb >= 'A' && pb <= 'Z')) ? 1
        : (pb >= '0' && pb <= '9') ? 2
        : (pb >= 0x80) ? 3
        : (pb == '[' || pb == ']' || pb == '|' || pb == '=' || pb == '{' || pb == '}' || pb == '<' || pb == '>') ? 4
        : 5;
    const int mb = (m_len <= 0) ? 0 : (m_len < 16 ? 1 : 2);
    const int ctx = (cls * 6 + pb_grp) * 3 + mb;

    const float* w = w_poe[ctx];
    const float* a = a_moe[ctx];
    float logits[kV];
    float max_l = -1e30f;
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3], w4 = w[4];
    for (int i = 0; i < kV; ++i) {
      float z = w0 * prev_logp[0][i] + w1 * prev_logp[1][i] + w2 * prev_logp[2][i]
              + w3 * prev_logp[3][i] + w4 * prev_logp[4][i];
      logits[i] = z;
    }
    if (m_idx >= 0) logits[m_idx] += w[5] * m_val;
    if (g_idx >= 0) logits[g_idx] += w[6] * g_val;
    for (int i = 0; i < kV; ++i) {
      if (logits[i] > max_l) max_l = logits[i];
    }
    float esum = 0.0f;
    for (int i = 0; i < kV; ++i) {
      float e = expf(logits[i] - max_l);
      prev_poe[i] = e;
      esum += e;
    }
    const float einv = esum > 0.0f ? (1.0f / esum) : (1.0f / static_cast<float>(kV));
    const float a0 = a[0], a1 = a[1], a2 = a[2], a3 = a[3], a4 = a[4];
    for (int i = 0; i < kV; ++i) {
      const float po = prev_poe[i] * einv;
      prev_poe[i] = po;
      out_poe[i] = po;
      const float mo = a0 * prev_p[0][i] + a1 * prev_p[1][i] + a2 * prev_p[2][i]
                     + a3 * prev_p[3][i] + a4 * prev_p[4][i];
      prev_moe[i] = mo;
      out_moe[i] = mo;
    }

    prev_ctx = ctx;
    prev_m_idx = m_idx;
    prev_m_val = m_val;
    prev_g_idx = g_idx;
    prev_g_val = g_val;
    has_prev = true;
  }
};

}  // namespace byte_poe

#endif
"""

def replace_exact(text: str, old: str, new: str, label: str) -> str:
    cnt = text.count(old)
    if cnt != 1:
        raise RuntimeError(f"{label}: expected 1 match, found {cnt}")
    return text.replace(old, new)

def main():
    (SRC / "byte_poe.h").write_text(BYTE_POE_H, encoding="utf-8", newline="\n")
    print("Wrote byte_poe.h")

    # 1. cmx_meas.h
    p = SRC / "cmx_meas.h"
    s = p.read_text(encoding="utf-8")
    s = replace_exact(
        s,
        "inline int g_nsk = 0;",
        "inline int g_nsk = 0;\ninline int g_bytepoe = 0;",
        "cmx_meas decl",
    )
    s = replace_exact(
        s,
        '  g_valtel_groups = getenv("CMX_VALTEL_GROUPS");',
        '  g_bytepoe = (int)Env("CMX_BYTEPOE");\n  g_valtel_groups = getenv("CMX_VALTEL_GROUPS");',
        "cmx_meas read",
    )
    s = replace_exact(
        s,
        '  if (g_fxls < 0 || g_fxls > 1 || g_fwoff < 0 || g_fwoff > 1 || g_cm_ticks < 0 || g_cm_ticks > 2 || g_valtel < 0) {',
        '  if (g_fxls < 0 || g_fxls > 1 || g_fwoff < 0 || g_fwoff > 1 || g_cm_ticks < 0 || g_cm_ticks > 2 || g_valtel < 0 || g_bytepoe < 0 || g_bytepoe > 1) {',
        "cmx_meas check",
    )
    s = replace_exact(
        s,
        '      g_fwoff || g_cm_ticks || g_valtel) {',
        '      g_fwoff || g_cm_ticks || g_valtel || g_bytepoe) {',
        "cmx_meas print cond",
    )
    s = replace_exact(
        s,
        '            " semin_selftest=%d semkey2=%d semkey2_use=%d semkeys=%s fxls=%d fwoff=%d cm_ticks=%d valtel=%d valtel_groups=%s\\n",',
        '            " semin_selftest=%d semkey2=%d semkey2_use=%d semkeys=%s fxls=%d fwoff=%d cm_ticks=%d valtel=%d valtel_groups=%s bytepoe=%d\\n",',
        "cmx_meas fmt",
    )
    s = replace_exact(
        s,
        '            g_valtel_groups ? g_valtel_groups : "-");',
        '            g_valtel_groups ? g_valtel_groups : "-", g_bytepoe);',
        "cmx_meas args",
    )
    s = replace_exact(
        s,
        '  g_fwoff = 0;\n',
        '  g_fwoff = 0;\n  g_bytepoe = 0;\n',
        "cmx_meas entryapply",
    )
    p.write_text(s, encoding="utf-8", newline="\n")
    print("Patched cmx_meas.h")

    # 2. predictor.h
    p = SRC / "predictor.h"
    s = p.read_text(encoding="utf-8")
    s = replace_exact(
        s,
        '#include "mixer_precond.h"\n',
        '#include "mixer_precond.h"\n#include "port_cfg.h"\n#include "byte_poe.h"\n#include <memory>\n',
        "predictor.h includes",
    )
    s = replace_exact(
        s,
        '  void SemByteStart(int pb);\n',
        '  void SemByteStart(int pb);\n#if PORT_CMX_MEAS\n  void BytePoeStep(int strom_pb);\n#endif\n',
        "predictor.h BytePoeStep",
    )
    s = replace_exact(
        s,
        '  std::optional<Tf1Slot> tf1_slot_;\n',
        '  std::optional<Tf1Slot> tf1_slot_;\n'
        '#if PORT_CMX_MEAS\n'
        '  std::optional<Tf1Slot> poe_slot_;\n'
        '  std::optional<Tf1Slot> moe_slot_;\n'
        '  std::unique_ptr<byte_poe::State> byte_poe_;\n'
        '  unsigned int poe_index_ = 0;\n'
        '  unsigned int poe_col_ = 0;\n'
        '  float poe_slot_output_ = 0.0f;\n'
        '  float moe_slot_output_ = 0.0f;\n'
        '  void BytePoePerceive(int bit);\n'
        '  void BytePoeSetInputs(unsigned int i);\n'
        '  void BytePoeSetStage1();\n'
        '#endif\n',
        "predictor.h members",
    )
    p.write_text(s, encoding="utf-8", newline="\n")
    print("Patched predictor.h")

    # 3. predictor.cpp
    p = SRC / "predictor.cpp"
    s = p.read_text(encoding="utf-8")
    s = replace_exact(
        s,
        '  if (__builtin_expect(cmx_meas::g_sk2_mix, 0)) num += (unsigned long long)cmx_meas::g_nsk;\n#endif\n  return num;',
        '  if (__builtin_expect(cmx_meas::g_sk2_mix, 0)) num += (unsigned long long)cmx_meas::g_nsk;\n'
        '  if (__builtin_expect(cmx_meas::g_bytepoe != 0, 0)) num += 2;\n#endif\n  return num;',
        "predictor.cpp GetNumModels",
    )
    s = replace_exact(
        s,
        '    fflush(stderr);\n  }\n#endif\n  layers_[1].SetNumModels(input_size);',
        '    fflush(stderr);\n  }\n'
        '  if (__builtin_expect(cmx_meas::g_bytepoe != 0, 0)) {\n'
        '    poe_slot_.emplace(vocab_);\n'
        '    moe_slot_.emplace(vocab_);\n'
        '    byte_poe_ = std::make_unique<byte_poe::State>();\n'
        '    byte_poe_->Init();\n'
        '    poe_col_ = (unsigned int)input_size;\n'
        '    input_size += 2;\n'
        '    fprintf(stderr, "CMXTEL bytepoe init mode=%d layer0_cols=%zu,%zu final_mixer_cols=%u,%u\\n",\n'
        '            cmx_meas::g_bytepoe, layers_[0].Inputs().size() - 2, layers_[0].Inputs().size() - 1,\n'
        '            poe_col_, poe_col_ + 1);\n'
        '    fflush(stderr);\n'
        '  }\n#endif\n  layers_[1].SetNumModels(input_size);',
        "predictor.cpp AddMixers",
    )
    s = replace_exact(
        s,
        '  FwSetInput(input_index++);\n  SemSetInput(input_index++);\n  CMXK_LAP(CK_SLOTP, cmx_ck)',
        '  FwSetInput(input_index++);\n  SemSetInput(input_index++);\n'
        '#if PORT_CMX_MEAS\n'
        '  if (__builtin_expect(cmx_meas::g_bytepoe != 0, 0)) {\n'
        '    if (__builtin_expect(cmx_meas::g_sk2_mix, 0)) input_index += (unsigned int)cmx_meas::g_nsk;\n'
        '    BytePoeSetInputs(input_index);\n'
        '    input_index += 2;\n'
        '  }\n'
        '#endif\n'
        '  CMXK_LAP(CK_SLOTP, cmx_ck)',
        "predictor.cpp Predict inputs",
    )
    s = replace_exact(
        s,
        '#if PORT_CMX_MEAS\n  if (__builtin_expect(cmx_meas::g_semin == 2, 0)) CmxSemInCols();   // research CMX_SEMIN=2: the two final-mixer columns\n#endif\n\n  const float m1raw = MxsBayMix',
        '#if PORT_CMX_MEAS\n'
        '  if (__builtin_expect(cmx_meas::g_semin == 2, 0)) CmxSemInCols();   // research CMX_SEMIN=2: the two final-mixer columns\n'
        '  if (__builtin_expect(cmx_meas::g_bytepoe != 0, 0)) BytePoeSetStage1();\n'
        '#endif\n\n  const float m1raw = MxsBayMix',
        "predictor.cpp Predict stage1",
    )
    s = replace_exact(
        s,
        '  tf1_slot_->Perceive(bit);\n  FwPerceive(bit);\n  CMXK_LAP(CK_SLOTU, cmx_ck)',
        '  tf1_slot_->Perceive(bit);\n  FwPerceive(bit);\n'
        '#if PORT_CMX_MEAS\n'
        '  if (__builtin_expect(cmx_meas::g_bytepoe != 0, 0)) BytePoePerceive(bit);\n'
        '#endif\n'
        '  CMXK_LAP(CK_SLOTU, cmx_ck)',
        "predictor.cpp Perceive",
    )

    BYTEPOE_IMPL = r"""
#if PORT_CMX_MEAS
__attribute__((noinline)) void Predictor::BytePoeSetInputs(unsigned int i) {
  poe_index_ = i;
  layers_[0].SetInput(i, poe_slot_output_);
  layers_[0].SetInput(i + 1, moe_slot_output_);
}
__attribute__((noinline)) void Predictor::BytePoeSetStage1() {
  layers_[1].SetStretchedInput(poe_col_, layers_[0].Inputs()[poe_index_]);
  layers_[1].SetStretchedInput(poe_col_ + 1, layers_[0].Inputs()[poe_index_ + 1]);
}
__attribute__((noinline)) void Predictor::BytePoePerceive(int bit) {
  poe_slot_->Perceive(bit);
  moe_slot_->Perceive(bit);
  poe_slot_output_ = poe_slot_->Predict()[0];
  moe_slot_output_ = moe_slot_->Predict()[0];
}
__attribute__((noinline)) void Predictor::BytePoeStep(int strom_pb) {
  byte_poe_->UpdatePrev(strom_pb);
  if (!(manager_.tf1_gate_ctx1 == 0 && tf1_slot_->KtxLive())) {
    poe_slot_->SetProbsOff();
    moe_slot_->SetProbsOff();
    poe_slot_output_ = poe_slot_->Predict()[0];
    moe_slot_output_ = moe_slot_->Predict()[0];
    return;
  }
  int best_byte = -1;
  int best_len = 0;
  for (unsigned int q = 0; q < tf1_match_count_; ++q) {
    const int l = (int)match_models_[tf1_match_base_ + q].MatchLength();
    if (l > best_len) {
      best_len = l;
      best_byte = (int)match_models_[tf1_match_base_ + q].MatchByte();
    }
  }
  const bool have_gram = grammar_match_->HaveExpectation();
  const int gram_byte = have_gram ? (int)grammar_match_->ExpectedByte() : -1;
  const semantic_cache::State* sem2 = (cmx_meas::g_nsk > 0) ? cmx_sk_[0] : nullptr;
  float out_poe[byte_poe::State::kV];
  float out_moe[byte_poe::State::kV];
  byte_poe_->Step(
      strom_pb,
      &tf1_slot_->BytePredict()[0],
      &fw_slot_->BytePredict()[0],
      &byte_model_->BytePredict()[0],
      sem_,
      sem2,
      best_byte,
      best_len,
      have_gram,
      gram_byte,
      out_poe,
      out_moe);
  poe_slot_->SetProbs(out_poe);
  moe_slot_->SetProbs(out_moe);
  poe_slot_output_ = poe_slot_->Predict()[0];
  moe_slot_output_ = moe_slot_->Predict()[0];
}
#endif
"""
    s = replace_exact(
        s,
        '__attribute__((noinline)) void Predictor::SemSetInput(unsigned int i) {',
        BYTEPOE_IMPL + '\n__attribute__((noinline)) void Predictor::SemSetInput(unsigned int i) {',
        "predictor.cpp impl insert",
    )
    p.write_text(s, encoding="utf-8", newline="\n")
    print("Patched predictor.cpp")

    # 4. runner.cpp
    p = SRC / "runner.cpp"
    s = p.read_text(encoding="utf-8")
    s = replace_exact(
        s,
        '      if (__builtin_expect(cmx_meas::g_nsk != 0, 0)) p->CmxSem2ByteStart(sem_pb);   // research CMX_SEMKEYS (as in Decompress)\n',
        '      if (__builtin_expect(cmx_meas::g_nsk != 0, 0)) p->CmxSem2ByteStart(sem_pb);   // research CMX_SEMKEYS (as in Decompress)\n'
        '      if (__builtin_expect(cmx_meas::g_bytepoe != 0, 0)) p->BytePoeStep(sem_pb);\n',
        "runner.cpp Compress hook",
    )
    s = replace_exact(
        s,
        '    if (__builtin_expect(cmx_meas::g_nsk != 0, 0)) p->CmxSem2ByteStart(sem_pb);   // research CMX_SEMKEYS (as in Compress)\n',
        '    if (__builtin_expect(cmx_meas::g_nsk != 0, 0)) p->CmxSem2ByteStart(sem_pb);   // research CMX_SEMKEYS (as in Compress)\n'
        '    if (__builtin_expect(cmx_meas::g_bytepoe != 0, 0)) p->BytePoeStep(sem_pb);\n',
        "runner.cpp Decompress hook",
    )
    p.write_text(s, encoding="utf-8", newline="\n")
    print("Patched runner.cpp")

if __name__ == "__main__":
    main()
