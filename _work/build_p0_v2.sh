#!/usr/bin/env bash
set -euo pipefail
rm -rf ~/hutter_work/build_p0_v2
cp -a ~/hutter_work/build_p0 ~/hutter_work/build_p0_v2
cd ~/hutter_work/build_p0_v2

python3 - <<'PY'
# 1. Patch src/bit_head.cpp
with open("src/bit_head.cpp", "r") as f:
    bh = f.read()

assert '#include <cstring>' in bh or '#include <string.h>' in bh
if '#include <cstdlib>' not in bh:
    bh = bh.replace('#include "bit_head.h"', '#include "bit_head.h"\n#include <cstdlib>\n#include <cstdio>', 1)

t_head = "  float nparams_pad_check = 0.0f;"  # unused check below
t_fields = "  int nparams = 0;\n"
r_fields = (
    "  int nparams = 0;\n"
    "  // ---- online output-head residual (Zeroed in .bss; configured in Init()) ----\n"
    "  float dwout[64];\n"
    "  float dbout;\n"
    "  float last_d;\n"
    "  float online_lr;\n"
    "  float online_decay;\n"
)
assert bh.count(t_fields) == 1
bh = bh.replace(t_fields, r_fields, 1)

t_next = "void Head::NextSlot() {\n  ++slot;\n  trig = 0;\n  prev_bit = 0.5f;"
r_next = (
    "void Head::NextSlot() {\n  ++slot;\n  trig = 0;\n  prev_bit = 0.5f;\n"
    "  std::memset(dwout, 0, sizeof(dwout));\n  dbout = 0.0f;\n  last_d = 0.0f;"
)
assert bh.count(t_next) == 1
bh = bh.replace(t_next, r_next, 1)

t_init = "  s.prev_bit = 0.5f;\n  s.hid_byte = ~0ULL;"
r_init = (
    "  s.prev_bit = 0.5f;\n  s.hid_byte = ~0ULL;\n"
    "#if PORT_CMX_MEAS\n"
    "  s.online_decay = 0.9995f;\n"
    "  if (const char* v = std::getenv(\"CMX_BITL_LR\")) s.online_lr = (float)std::atof(v);\n"
    "  if (const char* v = std::getenv(\"CMX_BITL_DECAY\")) {\n"
    "    const float g = (float)std::atof(v);\n"
    "    if (g > 0.0f && g <= 1.0f) s.online_decay = g;\n"
    "  }\n"
    "  if (s.online_lr > 0.0f) {\n"
    "    std::fprintf(stderr, \"CMX_BITL_ONLINE enabled: lr=%.6g decay=%.6g\\n\", (double)s.online_lr, (double)s.online_decay);\n"
    "    std::fflush(stderr);\n"
    "  }\n"
    "#endif"
)
assert bh.count(t_init) == 1
bh = bh.replace(t_init, r_init, 1)

t_adj = "  float d = s.delta;\n  if (d > s.clamp) d = s.clamp;"
r_adj = (
    "  float d = s.delta;\n"
    "#if PORT_CMX_MEAS\n"
    "  if (s.online_lr > 0.0f) {\n"
    "    float rd = s.dbout;\n"
    "    for (int r = 0; r < s.cells; ++r) rd += s.dwout[r] * s.h[r];\n"
    "    d += rd;\n"
    "  }\n"
    "  s.last_d = d;\n"
    "#endif\n"
    "  if (d > s.clamp) d = s.clamp;"
)
assert bh.count(t_adj) == 1
bh = bh.replace(t_adj, r_adj, 1)

t_obs = "void Observe(int bit) {\n  Head& s = g_head;"
r_obs = (
    "void Observe(int bit) {\n  Head& s = g_head;\n"
    "#if PORT_CMX_MEAS\n"
    "  if (!s.skip && s.online_lr > 0.0f) {\n"
    "    float d_cl = s.last_d;\n"
    "    if (d_cl > s.clamp) d_cl = s.clamp;\n"
    "    else if (d_cl < -s.clamp) d_cl = -s.clamp;\n"
    "    const float err = Sigmoidf(s.t + d_cl) - (float)bit;\n"
    "    const float g = s.online_decay;\n"
    "    float h2 = 1.0f;\n"
    "    for (int r = 0; r < s.cells; ++r) h2 += s.h[r] * s.h[r];\n"
    "    const float step = s.online_lr / h2;\n"
    "    s.dbout = g * s.dbout - step * err;\n"
    "    for (int r = 0; r < s.cells; ++r) s.dwout[r] = g * s.dwout[r] - step * err * s.h[r];\n"
    "  }\n"
    "#endif"
)
assert bh.count(t_obs) == 1
bh = bh.replace(t_obs, r_obs, 1)

with open("src/bit_head.cpp", "w") as f:
    f.write(bh)

# 2. Patch src/tf1/opt/model_opt.cpp
with open("src/tf1/opt/model_opt.cpp", "r") as f:
    mo = f.read()

if "<cstdlib>" not in mo:
    mo = mo.replace("#include <cstdio>", "#include <cstdio>\n#include <cstdlib>", 1)

t_fw_fields = "  float* fw_dW;\n"
r_fw_fields = (
    "  float* fw_dW;\n"
    "#if PORT_CMX_MEAS\n"
    "  static constexpr int FWF = 4;\n"
    "  float* fw_dWf;\n"
    "  float fw_alpha;\n"
    "  double fw_fast_kap;\n"
    "  float fw_fast_gamma;\n"
    "#endif\n"
)
assert mo.count(t_fw_fields) == 1
mo = mo.replace(t_fw_fields, r_fw_fields, 1)

t_fw_ctor = (
    "    const size_t fw_sz = sizeof(float) * size_t(FWK) * DMLP * D;\n"
    "    spool.alloc(kda_sz + kv_sz + fw_sz);\n"
    "    spool.trim(kda_sz + kv_sz + fw_sz);\n"
    "    fw_dW = reinterpret_cast<float*>(spool.p + kda_sz + kv_sz);"
)
r_fw_ctor = (
    "    const size_t fw_sz = sizeof(float) * size_t(FWK) * DMLP * D;\n"
    "#if PORT_CMX_MEAS\n"
    "    fw_fast_gamma = 0.996f;\n"
    "    fw_alpha = 1.0f;\n"
    "    if (const char* v = std::getenv(\"CMX_FW_FAST_KAP\")) fw_fast_kap = std::atof(v);\n"
    "    if (const char* v = std::getenv(\"CMX_FW_FAST_GAMMA\")) {\n"
    "      const float g = static_cast<float>(std::atof(v));\n"
    "      if (g > 0.0f && g <= 1.0f) fw_fast_gamma = g;\n"
    "    }\n"
    "    const size_t fwf_sz = (fw_fast_kap > 0.0 && FWK >= FWF) ? (sizeof(float) * size_t(FWF) * DMLP * D) : 0;\n"
    "#else\n"
    "    const size_t fwf_sz = 0;\n"
    "#endif\n"
    "    spool.alloc(kda_sz + kv_sz + fw_sz + fwf_sz);\n"
    "    spool.trim(kda_sz + kv_sz + fw_sz + fwf_sz);\n"
    "    fw_dW = reinterpret_cast<float*>(spool.p + kda_sz + kv_sz);\n"
    "#if PORT_CMX_MEAS\n"
    "    if (fwf_sz > 0) {\n"
    "      fw_dWf = reinterpret_cast<float*>(spool.p + kda_sz + kv_sz + fw_sz);\n"
    "      std::fprintf(stderr, \"CMX_FW_FAST enabled: blocks=%d kap=%.6g gamma=%.6g ram_kb=%zu\\n\", FWF, fw_fast_kap, (double)fw_fast_gamma, fwf_sz / 1024);\n"
    "      std::fflush(stderr);\n"
    "    }\n"
    "#endif"
)
assert mo.count(t_fw_ctor) == 1
mo = mo.replace(t_fw_ctor, r_fw_ctor, 1)

t_fw_apply = (
    "      for (int u = 0; u < 8; u++) _mm256_store_ps(fw_dx + jc + 8 * u, a[u]);\n"
    "    }\n"
    "    for (int k = 0; k < nnz; k++) pt[lst[k]] = -1;"
)
r_fw_apply = (
    "      for (int u = 0; u < 8; u++) _mm256_store_ps(fw_dx + jc + 8 * u, a[u]);\n"
    "    }\n"
    "#if PORT_CMX_MEAS\n"
    "    if (fw_dWf != nullptr) {\n"
    "      const int bf = b - (FWK - FWF);\n"
    "      if (bf >= 0) {\n"
    "        const float* const dWfb = fw_dWf + size_t(bf) * DMLP * D;\n"
    "        for (int jc = 0; jc < D; jc += 64) {\n"
    "          __m256 a[8];\n"
    "          for (int u = 0; u < 8; u++) a[u] = _mm256_load_ps(fw_dx + jc + 8 * u);\n"
    "          for (int k = 0; k < nnz; k++) {\n"
    "            const float* col = dWfb + size_t(lst[k]) * D + jc;\n"
    "            const __m256 vh = _mm256_set1_ps(h[k] * fw_alpha);\n"
    "            for (int u = 0; u < 8; u++)\n"
    "              a[u] = _mm256_add_ps(a[u], _mm256_mul_ps(_mm256_load_ps(col + 8 * u), vh));\n"
    "          }\n"
    "          for (int u = 0; u < 8; u++) _mm256_store_ps(fw_dx + jc + 8 * u, a[u]);\n"
    "        }\n"
    "      }\n"
    "    }\n"
    "#endif\n"
    "    for (int k = 0; k < nnz; k++) pt[lst[k]] = -1;"
)
assert mo.count(t_fw_apply) == 1
mo = mo.replace(t_fw_apply, r_fw_apply, 1)

t_fw_upd = (
    "        fw_pt[b][j] = u;\n"
    "        fw_pc[b][j] = step * sh[k];\n"
    "      }\n"
    "    }\n"
    "  }"
)
r_fw_upd = (
    "        fw_pt[b][j] = u;\n"
    "        fw_pc[b][j] = step * sh[k];\n"
    "      }\n"
    "    }\n"
    "#if PORT_CMX_MEAS\n"
    "    if (fw_dWf != nullptr) {\n"
    "      float hsh_f = 0.0f;\n"
    "      const int b0 = FWK - FWF;\n"
    "      for (int bf = 0; bf < FWF; bf++) {\n"
    "        const int b = b0 + bf;\n"
    "        const float* const h = fw_h[b];\n"
    "        const float* const sh = fw_sh[b];\n"
    "        for (int k = 0; k < fw_nnz[b]; k++) hsh_f += h[k] * sh[k];\n"
    "      }\n"
    "      fw_alpha *= fw_fast_gamma;\n"
    "      if (fw_alpha < 1e-3f) {\n"
    "        const size_t ntot = size_t(FWF) * DMLP * D;\n"
    "        for (size_t i = 0; i < ntot; i++) fw_dWf[i] *= fw_alpha;\n"
    "        fw_alpha = 1.0f;\n"
    "      }\n"
    "      const float step_f = float(fw_fast_kap) / ((1.0f + hsh_f) * fw_alpha);\n"
    "      for (int bf = 0; bf < FWF; bf++) {\n"
    "        const int b = b0 + bf;\n"
    "        const uint16_t* const idx = fw_idx[b];\n"
    "        const float* const sh = fw_sh[b];\n"
    "        float* const dWfb = fw_dWf + size_t(bf) * DMLP * D;\n"
    "        for (int k = 0; k < fw_nnz[b]; k++) {\n"
    "          fw_col_step(dWfb + size_t(idx[k]) * D, step_f * sh[k], gx);\n"
    "        }\n"
    "      }\n"
    "    }\n"
    "#endif\n"
    "  }"
)
assert mo.count(t_fw_upd) == 1
mo = mo.replace(t_fw_upd, r_fw_upd, 1)

with open("src/tf1/opt/model_opt.cpp", "w") as f:
    f.write(mo)
print("Patched src/bit_head.cpp and src/tf1/opt/model_opt.cpp cleanly.")
PY

make CC=clang++-18 prof_use -j > ~/hutter_work/bin/build_p0_v2.log 2>&1
cp -f cmix ~/hutter_work/bin/cmix_p0_v2
chmod +x ~/hutter_work/bin/cmix_p0_v2
ls -lh ~/hutter_work/bin/cmix_p0_v2

# 10s smoke test (500K bytes)
SD="$HOME/hutter_work/runs/smoke_p0_v2"
mkdir -p "$SD"
cd "$SD"
cp -f ~/hutter_work/bed/.dict .dict
cp -f ~/hutter_work/bed/censpruef_vs3.bin .vs3
cp -f ~/hutter_work/src/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5 weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5
rm -f out.cmix.tmp aus
CMX_STOP_AT=500000 BITL_SEQ=0 CMX_FX_LAZY=1 CMX_FW_BLOCKS=4 CMX_FXLS=1 CMX_BITL_LR=0.003 CMX_BITL_DECAY=0.9995 CMX_FW_FAST_KAP=0.025 CMX_FW_FAST_GAMMA=0.996 OMP_NUM_THREADS=1 \
  taskset -c 6 ~/hutter_work/bin/cmix_p0_v2 -n ~/hutter_work/bed/censpruef_strom.bin ./aus
echo "SMOKE TEST COMPLETE"
