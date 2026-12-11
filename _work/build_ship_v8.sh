#!/usr/bin/env bash
set -euo pipefail
# Phase 5: Build clean PORT_ENTRY=1 shipping comp9 from pristine ~/hutter_work/src
# Usage: build_ship_v8.sh <kFlip> <kPre> <fw_blocks> <c6_path> <bitl_weights_h> [use_4slot=0]

KFLIP="${1:?usage: build_ship_v8.sh <kFlip> <kPre> <fw_blocks> <c6_path> <bitl_weights_h> [use_4slot]}"
KPRE="${2:?}"
FW_BLOCKS="${3:?}"
C6_PATH="${4:?}"
BITL_H="${5:?}"
USE_4SLOT="${6:-0}"

SRC_PRISTINE="$HOME/hutter_work/src"
DST="$HOME/hutter_work/build_ship_v8"
rm -rf "$DST"
cp -a "$SRC_PRISTINE" "$DST"
cd "$DST"

cp -f "$C6_PATH" weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5
cp -f "$BITL_H" src/bit_head_weights.h
rm -rf pgo_data run

python3 - "$KFLIP" "$KPRE" "$FW_BLOCKS" "$USE_4SLOT" <<'PY'
import sys

kflip = int(sys.argv[1])
kpre = int(sys.argv[2])
fw_blocks = int(sys.argv[3])
use_4slot = int(sys.argv[4])

# 1. src/semantic_cache.h (#if PORT_ENTRY geometry overrides)
with open("src/semantic_cache.h", "r") as f:
    sc = f.read()

sc_reps = [
    ("constexpr int kB = 18;                 // bits per table",
     "#if PORT_ENTRY\nconstexpr int kB = 17;\n#else\nconstexpr int kB = 18;\n#endif"),
    ("constexpr int kM{63};   // entry recipe A (release 15)",
     "constexpr int kM{31};   // v8 2-cache 10GiB-legal M=31"),
    ("constexpr int kFlip{15};   // entry recipe A (release 3)",
     f"constexpr int kFlip{{{kflip}}};   // v8 speed-legal kFlip"),
    ("constexpr int kNLog{25};   // entry recipe A (release 24)",
     "constexpr int kNLog{24};   // v8 2-cache 10GiB-legal NLog=24"),
    ("constexpr int kG = 4;                  // follower generations",
     "#if PORT_ENTRY\nconstexpr int kG = 6;\n#else\nconstexpr int kG = 4;\n#endif"),
    ("constexpr int kWtMax = 24;             // bytes a neighbour is followed",
     "#if PORT_ENTRY\nconstexpr int kWtMax = 48;\n#else\nconstexpr int kWtMax = 24;\n#endif"),
    ("constexpr int kPre{512};   // entry recipe A (release 128)",
     f"constexpr int kPre{{{kpre}}};   // v8 speed-legal kPre"),
]
for i, (t, r) in enumerate(sc_reps):
    c = sc.count(t)
    assert c == 1, f"sc_rep {i} count={c}"
    sc = sc.replace(t, r, 1)
with open("src/semantic_cache.h", "w") as f:
    f.write(sc)

# 2. src/cmx_meas.h (EntryApply sets exact v8 recipe on both encode and decode)
with open("src/cmx_meas.h", "r") as f:
    cm = f.read()

cm_reps = [
    ("constexpr int kEntrySkN = 2;                       // CMX_SEMKEYS=R,12\n"
     "constexpr int kEntrySkLayer[kSkMax] = {kSkRel, 12, -1};",
     "constexpr int kEntrySkN = 1;                       // CMX_SEMKEY2=12 (2 caches total: R + L12)\n"
     "constexpr int kEntrySkLayer[kSkMax] = {12, -1, -1};"),
    ("constexpr int kEntryFwFirst = 4;                   // CMX_FW_BLOCKS=4",
     f"constexpr int kEntryFwFirst = {fw_blocks};         // CMX_FW_BLOCKS={fw_blocks}"),
    ("  g_z3_mul = 1.0f;\n  g_z3_on = false;\n  g_zvar = 0;",
     "  g_z3_mul = 1.6f;\n  g_z3_on = false;\n  g_zvar = 132;"),
    ("  g_semin = 0;\n  g_semx = false;\n  g_semin_st = 0;",
     "  g_semin = 2;\n  g_semx = true;\n  g_semin_st = 0;"),
    ("  g_wl_on = false;\n  g_wl_kappa = 0.0f;\n  g_wl_text = false;\n  g_wl_live = true;\n  g_fx_lazy = 0;",
     "  g_wl_on = true;\n  g_wl_kappa = 0.3f;\n  g_wl_text = true;\n  g_wl_live = false;\n  g_fx_lazy = 1;"),
]
for i, (t, r) in enumerate(cm_reps):
    c = cm.count(t)
    assert c == 1, f"cm_rep {i} count={c}"
    cm = cm.replace(t, r, 1)
with open("src/cmx_meas.h", "w") as f:
    f.write(cm)

# 3. src/runner.cpp: move g_z3_on (MetaEndet) and g_wl_live (Endet) into shared AfterStreamByte()
with open("src/runner.cpp", "r") as f:
    rn = f.read()

old_asb = """    if (metablock::mk.MetaEndet()) {
      ppmd_meta::block_fertig = true;
    }
    if (metablock::mk.Endet()) {
      p->WordlblBlockEnde();
    }"""
new_asb = """    if (metablock::mk.MetaEndet()) {
      ppmd_meta::block_fertig = true;
#if PORT_CMX_MEAS
      if (cmx_meas::g_z3_mul != 1.0f) cmx_meas::g_z3_on = true;
#endif
    }
    if (metablock::mk.Endet()) {
      p->WordlblBlockEnde();
#if PORT_CMX_MEAS
      if (cmx_meas::g_wl_text) cmx_meas::g_wl_live = true;
#endif
    }"""
assert rn.count(old_asb) == 1, "runner.cpp AfterStreamByte anchor mismatch"
rn = rn.replace(old_asb, new_asb, 1)
with open("src/runner.cpp", "w") as f:
    f.write(rn)

# 4. src/predictor.cpp: SemAppend writes 8 SEMCACHE columns (4 release + 4 layer-12)
with open("src/predictor.cpp", "r") as f:
    pred = f.read()

old_sem = """// The column count is the one the head adds to its row (bit_head.h).
namespace semantic_head_cols { constexpr int kCols = 4; }
static_assert(semantic_head_cols::kCols == 4, "SemAppend() writes four columns, HEAD_SEM_COLS must say so");

__attribute__((noinline)) void Predictor::SemAppend() {
  static_assert(22 + 13 + semantic_head_cols::kCols <= (int)(sizeof(sem_s1buf_) / sizeof(sem_s1buf_[0])),
                "the stage-1 row, the columns of MlAppend() and the cache columns must fit sem_s1buf_");
  semantic_cache::State& s = sem_;
  const int n = bitl_n_stage1_;
  float* row = sem_s1buf_;   // the row plus the cache columns
  for (int j = 0; j < n; ++j) row[j] = bitl_stage1_[j];
  bitl_stage1_ = row;
  float* o = row + n;
  for (int j = 0; j < semantic_head_cols::kCols; ++j) o[j] = 0.0f;
  if (s.rok) {   // the main readout of this bit (SemPredBit)
    o[0] = (float)s.rx;
    o[1] = (float)s.rc;
    o[2] = s.b_smax;
    o[3] = s.agr ? 1.0f : -1.0f;
  }
  s.b_x0 = o[0];
  bitl_n_stage1_ = n + semantic_head_cols::kCols;
}"""
new_sem = """// The column count is the one the head adds to its row (bit_head.h).
namespace semantic_head_cols { constexpr int kCols = 8; }
static_assert(semantic_head_cols::kCols == 8, "SemAppend() writes eight columns (rel + L12)");

__attribute__((noinline)) void Predictor::SemAppend() {
  static_assert(22 + 13 + semantic_head_cols::kCols <= (int)(sizeof(sem_s1buf_) / sizeof(sem_s1buf_[0])),
                "the stage-1 row, the columns of MlAppend() and the cache columns must fit sem_s1buf_");
  semantic_cache::State& s = sem_;
  const int n = bitl_n_stage1_;
  float* row = sem_s1buf_;   // the row plus the cache columns
  for (int j = 0; j < n; ++j) row[j] = bitl_stage1_[j];
  bitl_stage1_ = row;
  float* o = row + n;
  for (int j = 0; j < semantic_head_cols::kCols; ++j) o[j] = 0.0f;
  if (s.rok) {   // the main readout of this bit (SemPredBit)
    o[0] = (float)s.rx;
    o[1] = (float)s.rc;
    o[2] = s.b_smax;
    o[3] = s.agr ? 1.0f : -1.0f;
  }
#if PORT_CMX_MEAS
  if (cmx_meas::g_nsk >= 1 && cmx_sk_[0] != nullptr && cmx_sk_[0]->rok) {
    const semantic_cache::State& s2 = *cmx_sk_[0];
    o[4] = (float)s2.rx;
    o[5] = (float)s2.rc;
    o[6] = s2.b_smax;
    o[7] = s2.agr ? 1.0f : -1.0f;
  }
#endif
  s.b_x0 = o[0];
  bitl_n_stage1_ = n + semantic_head_cols::kCols;
}"""
assert pred.count(old_sem) == 1, "SemAppend mismatch in predictor.cpp"
pred = pred.replace(old_sem, new_sem, 1)
with open("src/predictor.cpp", "w") as f:
    f.write(pred)

# 5. src/tf1/weights_io_compressed.cpp: add ENC_INT4Q (.c6) support
with open("src/tf1/weights_io_compressed.cpp", "r") as f:
    wio = f.read()

wio_reps = [
    ("  ENC_BF16C = 8,  // v5: row scale, trees per canonical name\n"
     "  ENC_F32HC = 10,  // v5 + K: f32 high byte per canonical name and column\n",
     "  ENC_BF16C = 8,  // v5: row scale, trees per canonical name\n"
     "  ENC_INT4Q = 9,  // v6: int4 with tightest row alphabet (15/7/3 levels)\n"
     "  ENC_F32HC = 10,  // v5 + K: f32 high byte per canonical name and column\n"),
    ("  CNT_LIMIT_INT4W = 4095,    // v5: the 24 width-context int4 trees\n"
     "  CNT_LIMIT_F32HC = 255,     // v5 + K: the high-byte trees of ENC_F32HC\n",
     "  CNT_LIMIT_INT4W = 4095,    // v5: the 24 width-context int4 trees\n"
     "  CNT_LIMIT_QALPHA = 1023,   // v6: row alphabet selection flags\n"
     "  CNT_LIMIT_F32HC = 255,     // v5 + K: the high-byte trees of ENC_F32HC\n"),
    ("  CountNode cint4w[24 * 16];    // ENC_INT4W, 24 width contexts\n",
     "  CountNode cint4w[24 * 16];    // ENC_INT4W, 24 width contexts\n"
     "  CountNode qa0[3], qa1[3];     // ENC_INT4Q row alphabet context flags\n"
     "  CountNode cint4q7[24 * 8];    // ENC_INT4Q 7-level rows\n"
     "  CountNode cint4q3[24 * 4];    // ENC_INT4Q 3-level rows\n"),
    ("  FrischCN(m->cint4w, 24 * 16);\n  m->zrow = CountNode();\n",
     "  FrischCN(m->cint4w, 24 * 16);\n  FrischCN(m->qa0, 3);\n  FrischCN(m->qa1, 3);\n"
     "  FrischCN(m->cint4q7, 24 * 8);\n  FrischCN(m->cint4q3, 24 * 4);\n  m->zrow = CountNode();\n"),
    ("  FrischCN(m->cint4w, 24 * 16);\n  Frisch16(m->f32hl, 257 * 256);\n",
     "  FrischCN(m->cint4w, 24 * 16);\n  FrischCN(m->qa0, 3);\n  FrischCN(m->qa1, 3);\n"
     "  FrischCN(m->cint4q7, 24 * 8);\n  FrischCN(m->cint4q3, 24 * 4);\n  Frisch16(m->f32hl, 257 * 256);\n"),
    ("      case ENC_INT4W: {\n"
     "        // one zero-row flag per row, then the values through the tree of the\n"
     "        // width context (T, N over the coded rows, cs[k] column sums of |q|,\n"
     "        // n coded rows so far); a zero row stays as calloc left it\n"
     "        int8_t* out = reinterpret_cast<int8_t*>(t.data);\n"
     "        uint64_t* cs = static_cast<uint64_t*>(std::calloc(cols, sizeof(uint64_t)));\n"
     "        uint64_t n = 0, T = 0, N = 0;\n"
     "        for (size_t r0 = 0; r0 < rows; r0++) {\n"
     "          int8_t* row = out + r0 * cols;\n"
     "          if (dec.decode_cbit(&m->zrow, CNT_LIMIT_ZROW)) continue;\n"
     "          uint64_t rs = 0;\n"
     "          for (size_t k = 0; k < cols; k++) {\n"
     "            uint64_t M = (T * 65536 + 64 * 190054) / (N + 64);\n"
     "            if (M < 1) M = 1;\n"
     "            uint64_t rr = (rs * 65536 + 64 * M) / (k + 64);\n"
     "            uint64_t cc = (cs[k] * 65536 + 64 * M) / (n + 64);\n"
     "            uint64_t b = (8 * rr * cc) / (M * 65536);\n"
     "            b = b < 8 ? 0 : (b > 8 + 23 ? 23 : b - 8);\n"
     "            int v = int(dec.decode_ctree(&m->cint4w[b * 16], 4, CNT_LIMIT_INT4W)) - 7;\n"
     "            row[k] = int8_t(v);\n"
     "            uint64_t a = uint64_t(v < 0 ? -v : v);\n"
     "            rs += a;\n"
     "            cs[k] += a;\n"
     "            T += a;\n"
     "            N++;\n"
     "          }\n"
     "          n++;\n"
     "        }\n"
     "        std::free(cs);\n"
     "        break;\n"
     "      }",
     "      case ENC_INT4W:\n"
     "      case ENC_INT4Q: {\n"
     "        static const uint8_t kU7[5] = {0, 2, 5, 7, 9};\n"
     "        static const uint8_t kU3[3] = {0, 7, 14};\n"
     "        int8_t* out = reinterpret_cast<int8_t*>(t.data);\n"
     "        uint64_t* cs = static_cast<uint64_t*>(std::calloc(cols, sizeof(uint64_t)));\n"
     "        uint64_t n = 0, T = 0, N = 0;\n"
     "        int prev = 0;\n"
     "        for (size_t r0 = 0; r0 < rows; r0++) {\n"
     "          int8_t* row = out + r0 * cols;\n"
     "          if (dec.decode_cbit(&m->zrow, CNT_LIMIT_ZROW)) continue;\n"
     "          int alpha = 0;\n"
     "          if (encoding == ENC_INT4Q) {\n"
     "            if (dec.decode_cbit(&m->qa0[prev], CNT_LIMIT_QALPHA))\n"
     "              alpha = 1 + dec.decode_cbit(&m->qa1[prev], CNT_LIMIT_QALPHA);\n"
     "            prev = alpha;\n"
     "          }\n"
     "          uint64_t rs = 0;\n"
     "          for (size_t k = 0; k < cols; k++) {\n"
     "            uint64_t M = (T * 65536 + 64 * 190054) / (N + 64);\n"
     "            if (M < 1) M = 1;\n"
     "            uint64_t rr = (rs * 65536 + 64 * M) / (k + 64);\n"
     "            uint64_t cc = (cs[k] * 65536 + 64 * M) / (n + 64);\n"
     "            uint64_t b = (8 * rr * cc) / (M * 65536);\n"
     "            b = b < 8 ? 0 : (b > 8 + 23 ? 23 : b - 8);\n"
     "            int v = alpha == 0 ? int(dec.decode_ctree(&m->cint4w[b * 16], 4, CNT_LIMIT_INT4W)) - 7\n"
     "                  : alpha == 1 ? int(dec.decode_ctree(&m->cint4q7[b * 8], 3, CNT_LIMIT_INT4W)) - 3\n"
     "                               : int(dec.decode_ctree(&m->cint4q3[b * 4], 2, CNT_LIMIT_INT4W)) - 1;\n"
     "            row[k] = int8_t(v);\n"
     "            uint64_t a = uint64_t(v < 0 ? -v : v);\n"
     "            if (alpha == 1) a = kU7[a];\n"
     "            else if (alpha == 2) a = kU3[a];\n"
     "            rs += a;\n"
     "            cs[k] += a;\n"
     "            T += a;\n"
     "            N++;\n"
     "          }\n"
     "          n++;\n"
     "        }\n"
     "        std::free(cs);\n"
     "        break;\n"
     "      }"),
]
for i, (t, r) in enumerate(wio_reps):
    c = wio.count(t)
    assert c == 1, f"wio_rep {i} count={c}"
    wio = wio.replace(t, r, 1)
with open("src/tf1/weights_io_compressed.cpp", "w") as f:
    f.write(wio)

# 6. src/bit_head.cpp: cells=48, n1=43, feat=kFeatSse, seq=0, wlen=1024, NextSlot zeros h/c, static_assert=(48,87,88,43)
with open("src/bit_head.cpp", "r") as f:
    bh = f.read()

bh_reps = [
    ("  static constexpr int cells = 32;", "  static constexpr int cells = 48;"),
    ("  static constexpr int n1 = 22 + 13 + 4;", "  static constexpr int n1 = 22 + 13 + 8;"),
    ("  static constexpr int nsse = ((0) & kFeatSse) ? kSseExtra : 0;",
     "  static constexpr int nsse = ((kFeatSse) & kFeatSse) ? kSseExtra : 0;"),
    ("  static constexpr int seq = 1024;", "  static constexpr int seq = 0;"),
    ("  static constexpr int feat = 0;", "  static constexpr int feat = kFeatSse;"),
    ("  static constexpr int wlen = (seq > 0) ? seq : 64;",
     "  static constexpr int wlen = (seq > 0) ? seq : 1024;"),
    ("static_assert(7 == 0 ||\n"
     "                  (32 == Head::cells && 81 == Head::nin &&\n"
     "                   88 == Head::inw && 39 == Head::n1),\n"
     "              \"the stamped slot blobs have another geometry (cells/inputs/input width/stage-1 width) than this head\");",
     "static_assert(48 == Head::cells && 87 == Head::nin &&\n"
     "                  88 == Head::inw && 43 == Head::n1,\n"
     "              \"bit_head v8 geometry mismatch\");"),
    ("  if (SlotHas(slot)) {\n    LoadBlob();\n  }\n}",
     "  for (int r = 0; r < cells; ++r) { h[r] = 0.0f; c[r] = 0.0f; }\n"
     "  if (SlotHas(slot)) {\n    LoadBlob();\n  }\n}"),
]
for i, (t, r) in enumerate(bh_reps):
    c = bh.count(t)
    assert c == 1, f"bh_rep {i} count={c}"
    bh = bh.replace(t, r, 1)

if use_4slot:
    old_sw = """  if (s.slot == 0) {
    if (tf_gate::ctx.zone == 3u) s.seen3 = 1;
    else if (s.seen3 && s.trig == 0) s.trig = s.i + 1;
  } else if (s.slot == 1 && s.trig == 0 &&
             tf_gate::ctx.pages >= (unsigned int)143227) {
    s.trig = s.i + 1;
  }"""
    new_sw = """  if (s.slot == 0) {
    if (tf_gate::ctx.zone == 3u) s.seen3 = 1;
    else if (s.seen3 && s.trig == 0) s.trig = s.i + 1;
  } else if (s.slot == 1 && s.trig == 0 &&
             tf_gate::ctx.pages >= (unsigned int)70000) {
    s.trig = s.i + 1;
  } else if (s.slot == 2 && s.trig == 0 &&
             tf_gate::ctx.pages >= (unsigned int)143227) {
    s.trig = s.i + 1;
  }"""
    assert bh.count(old_sw) == 1, "slot switch anchor mismatch"
    bh = bh.replace(old_sw, new_sw, 1)

with open("src/bit_head.cpp", "w") as f:
    f.write(bh)

print("build_ship_v8 source patches applied cleanly.")
PY

bash build.sh
cp -f comp9 ~/hutter_work/bin/comp9_v8_ship
ls -lh comp9 ~/hutter_work/bin/comp9_v8_ship
echo "BUILD_SHIP_V8_DONE"
