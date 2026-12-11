#!/usr/bin/env bash
set -euo pipefail
rm -rf ~/hutter_work/build_trace_v8
cp -a ~/hutter_work/build_p0_v8 ~/hutter_work/build_trace_v8
cd ~/hutter_work/build_trace_v8

python3 - <<'PY'
# 1. Patch src/predictor.cpp: expose 8 SEMCACHE columns (4 from release sem_, 4 from cmx_sk_[0] layer 12)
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

assert pred.count(old_sem) == 1, "SemAppend block mismatch"
pred = pred.replace(old_sem, new_sem, 1)
with open("src/predictor.cpp", "w") as f:
    f.write(pred)

# 2. Patch src/bit_head.cpp for trace writer + n1=43 + cells=48 + feat=kFeatSse + seq=0 + zone marks
with open("src/bit_head.cpp", "r") as f:
    bh = f.read()

bh_reps = [
    ("  static constexpr int cells = 32;",
     "  static constexpr int cells = 48;"),
    ("  static constexpr int n1 = 22 + 13 + 4;",
     "  static constexpr int n1 = 22 + 13 + 8;"),
    ("  static constexpr int nsse = ((0) & kFeatSse) ? kSseExtra : 0;",
     "  static constexpr int nsse = ((1) & kFeatSse) ? kSseExtra : 0;"),
    ("  static constexpr int seq = 1024;",
     "  static constexpr int seq = 0;"),
    ("  static constexpr int feat = 0;",
     "  static constexpr int feat = kFeatSse;"),
    ("""  FILE* thid_unused = nullptr;""", """  FILE* thid_unused = nullptr;"""), # placeholder not used
]
for t, r in bh_reps[:5]:
    assert bh.count(t) == 1, f"missing in bit_head.cpp: {t}"
    bh = bh.replace(t, r, 1)

old_assert = """static_assert(7 == 0 ||
                  (32 == Head::cells && 81 == Head::nin &&
                   88 == Head::inw && 39 == Head::n1),
              "the stamped slot blobs have another geometry (cells/inputs/input width/stage-1 width) than this head");"""
assert bh.count(old_assert) == 1, "static_assert mismatch"
bh = bh.replace(old_assert, "// trace-only build: geometry is 48/87/88/43 (unpacked NBLB)", 1)

old_helper = "inline float Sigmoidf(float x) { return 1.0f / (1.0f + std::exp(-x)); }"
new_helper = """static int EnvInt(const char* name, int dflt) {
  const char* v = std::getenv(name);
  if (v == nullptr || *v == '\\0') return dflt;
  return (int)std::strtol(v, nullptr, 10);
}
static unsigned long long EnvU64(const char* name, unsigned long long dflt) {
  const char* v = std::getenv(name);
  if (v == nullptr || *v == '\\0') return dflt;
  return std::strtoull(v, nullptr, 10);
}
inline float Sigmoidf(float x) { return 1.0f / (1.0f + std::exp(-x)); }"""
assert bh.count(old_helper) == 1
bh = bh.replace(old_helper, new_helper, 1)

old_fields = """  static constexpr bool SlotHas(int k) { return kBlobTafelN[k] != 0; }
  void NextSlot();"""
new_fields = """  static constexpr bool SlotHas(int k) { return kBlobTafelN[k] != 0; }
  void NextSlot();
  // ---- trace writer + BITL_MARK zone boundary telemetry ----
  FILE* trace_f = nullptr;
  unsigned char* trace_buf = nullptr;
  int trace_rec = 0, trace_cap = 0, trace_n = 0;
  unsigned long long* twin_start = nullptr;
  unsigned long long* twin_end = nullptr;
  int twin_n = 0, twin_active = 1;
  unsigned long long tcols = 0ULL;
  int* tcolidx = nullptr;
  int tncol = 0;
  FILE* thid_f = nullptr;
  int taproj = 0; float* taP = nullptr; float* taC = nullptr;
  int mark_seen3 = 0, mark_meta = 0, mark_p70 = 0, mark_p143 = 0, mark_p180 = 0;
  void TraceOpen();
  void TraceAuxOpen();
  int InTraceWindow() const;
  void TraceAux();
  void TraceRecord(unsigned int base_p, const float* stage1, int n_stage1,
                   float m1raw, int override_active);
  void TraceBit(int bit);
  void TraceFlush();
  void TraceClose();"""
assert bh.count(old_fields) == 1
bh = bh.replace(old_fields, new_fields, 1)

old_free = """  std::free(hidP); std::free(hidC);
  std::memset(this, 0, sizeof(*this));"""
new_free = """  std::free(hidP); std::free(hidC);
  std::free(taP); std::free(taC);
  std::free(twin_start); std::free(twin_end);
  std::free(tcolidx); std::free(trace_buf);
  std::memset(this, 0, sizeof(*this));"""
assert bh.count(old_free) == 1
bh = bh.replace(old_free, new_free, 1)

old_load = "  if (SlotHas(0)) LoadBlob();   // slot 0 runs its blob frozen or learns online from the draw"
new_load = "  // trace-only build skips LoadBlob (n1=43, cells=48, kFeatSse, seq=0)"
assert bh.count(old_load) == 1
bh = bh.replace(old_load, new_load, 1)

old_end_ns = """void Head::Apply() { ApplyT<opt, prec>(); }

void Head::Backward(float y) { BackwardT<opt, prec>(y); }

}  // namespace"""
new_end_ns = """void Head::Apply() { ApplyT<opt, prec>(); }

void Head::Backward(float y) { BackwardT<opt, prec>(y); }

void TraceAtExit() { g_head.TraceClose(); }

void Head::TraceOpen() {
  const char* p = std::getenv("CMIX_BITL_TRACE");
  if (p == nullptr || *p == '\\0') return;
  trace_f = std::fopen(p, "wb");
  if (trace_f == nullptr) return;
  const char* w = std::getenv("CMIX_BITL_TRACE_WINDOWS");
  if (w != nullptr && *w != '\\0') {
    int n = 1;
    for (const char* q = w; *q; ++q) if (*q == ',') ++n;
    twin_start = (unsigned long long*)std::calloc((size_t)n, 8);
    twin_end = (unsigned long long*)std::calloc((size_t)n, 8);
    const char* q = w;
    while (*q && twin_n < n) {
      char* e = nullptr;
      const unsigned long long st = std::strtoull(q, &e, 10);
      if (e == q || *e != ':') break;
      q = e + 1;
      const unsigned long long ln = std::strtoull(q, &e, 10);
      if (e == q) break;
      twin_start[twin_n] = st;
      twin_end[twin_n] = st + ln;
      ++twin_n;
      q = (*e == ',') ? e + 1 : e;
    }
  }
  tcols = EnvU64("CMIX_BITL_TRACE_COLS", 0ULL);
  if (tcols != 0ULL) {
    tcolidx = (int*)std::calloc((size_t)(n1 > 0 ? n1 : 1), sizeof(int));
    tncol = 0;
    for (int j = 0; j < n1; ++j) {
      const bool keep = (j >= 64) || ((tcols >> j) & 1ULL);
      if (keep) tcolidx[tncol++] = j;
    }
    if (tncol == 0) { tcols = 0ULL; std::free(tcolidx); tcolidx = nullptr; }
  }
  const int ncol = (tcols != 0ULL) ? tncol : (int)n1;
  unsigned int hdr[5] = {0x4c544942u, (tcols != 0ULL) ? 3u : 2u,
                         (unsigned int)n1,
                         (unsigned int)(8 + 4 * ncol),
                         (unsigned int)twin_n};
  std::fwrite(hdr, sizeof(hdr), 1, trace_f);
  for (int k = 0; k < twin_n; ++k) {
    unsigned long long se[2] = {twin_start[k], twin_end[k]};
    std::fwrite(se, sizeof(se), 1, trace_f);
  }
  if (tcols != 0ULL) std::fwrite(&tcols, sizeof(tcols), 1, trace_f);
  trace_rec = 8 + 4 * ncol;
  trace_cap = 65536;
  trace_buf = (unsigned char*)std::calloc((size_t)trace_cap * trace_rec, 1);
  trace_n = 0;
  std::atexit(TraceAtExit);
}

void Head::TraceAuxOpen() {
  const char* p = std::getenv("CMIX_BITL_TRACE_AUX");
  if (p == nullptr || *p == '\\0') return;
  thid_f = std::fopen(p, "wb");
  if (thid_f == nullptr) return;
  taproj = EnvInt("CMIX_BITL_TRACE_AUX_PROJ", 0);
  if (taproj >= aux_n_hid || taproj < 0) taproj = 0;
  if (taproj > 0 && aux_n_hid > 0) {
    taP = Alloc(taproj * aux_n_hid);
    taC = Alloc(taproj);
    Rng prng(0x4849445052ULL);   // "HIDPR"
    const float sc = 1.0f / std::sqrt((float)aux_n_hid);
    for (int r = 0; r < taproj; ++r) {
      for (int cc = 0; cc < aux_n_hid; ++cc) {
        taP[r * aux_n_hid + cc] = (prng.Uniform(1.0f) >= 0.0f) ? sc : -sc;
      }
    }
  }
  unsigned int h2[7] = {0x315a4142u, (unsigned int)aux_n_tf,
                        (unsigned int)(taproj > 0 ? taproj : aux_n_hid),
                        (unsigned int)((taproj > 0) ? 1 : 0),
                        0u, 0u,
                        (unsigned int)((aux_zone != nullptr) ? 1 : 0)};
  std::fwrite(h2, sizeof(h2), 1, thid_f);
}

int Head::InTraceWindow() const {
  if (twin_n <= 0) return 1;
  const unsigned long long b = i >> 3;
  for (int k = 0; k < twin_n; ++k) {
    if (b >= twin_start[k] && b < twin_end[k]) return 1;
  }
  return 0;
}

void Head::TraceAux() {
  if (thid_f == nullptr) return;
  if ((i & 7ULL) != 0ULL) return;
  if (!InTraceWindow()) return;
  if (aux_n_tf > 0) {
    float z4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const float* v = (aux_tf != nullptr) ? aux_tf : z4;
    std::fwrite(v, sizeof(float), (size_t)aux_n_tf, thid_f);
  }
  if (aux_n_hid > 0 && aux_hid != nullptr) {
    if (taproj > 0) {
      for (int r = 0; r < taproj; ++r) {
        const float* pr = taP + (size_t)r * aux_n_hid;
        float acc = 0.0f;
        for (int cc = 0; cc < aux_n_hid; ++cc) acc += pr[cc] * aux_hid[cc];
        taC[r] = acc;
      }
      std::fwrite(taC, sizeof(float), (size_t)taproj, thid_f);
    } else {
      std::fwrite(aux_hid, sizeof(float), (size_t)aux_n_hid, thid_f);
    }
  }
  if (aux_zone != nullptr) {
    const float v = (float)*aux_zone;
    std::fwrite(&v, sizeof(float), 1, thid_f);
  }
}

void Head::TraceRecord(unsigned int base_p, const float* stage1, int n_stage1,
                       float m1raw, int override_active) {
  if (trace_f == nullptr) return;
  twin_active = InTraceWindow();
  if (!twin_active) return;
  unsigned char* r = trace_buf + (size_t)trace_n * trace_rec;
  const unsigned short bp = (unsigned short)base_p;
  std::memcpy(r, &bp, 2);
  r[2] = (unsigned char)(override_active ? 1 : 0);
  r[3] = 0;
  std::memcpy(r + 4, &m1raw, 4);
  if (tcols != 0ULL) {
    for (int k = 0; k < tncol; ++k) {
      const int j = tcolidx[k];
      const float v = (j < n_stage1) ? stage1[j] : 0.0f;
      std::memcpy(r + 8 + 4 * k, &v, 4);
    }
    return;
  }
  for (int j = 0; j < n1; ++j) {
    const float v = (j < n_stage1) ? stage1[j] : 0.0f;
    std::memcpy(r + 8 + 4 * j, &v, 4);
  }
}

void Head::TraceBit(int bit) {
  if (trace_f == nullptr || !twin_active) return;
  unsigned char* r = trace_buf + (size_t)trace_n * trace_rec;
  if (bit) r[2] |= 2;
  if (++trace_n >= trace_cap) TraceFlush();
}

void Head::TraceFlush() {
  if (trace_f == nullptr || trace_n == 0) return;
  std::fwrite(trace_buf, (size_t)trace_rec, (size_t)trace_n, trace_f);
  trace_n = 0;
}

void Head::TraceClose() {
  if (thid_f != nullptr) {
    std::fflush(thid_f); std::fclose(thid_f); thid_f = nullptr;
  }
  if (trace_f == nullptr) return;
  TraceFlush();
  std::fclose(trace_f);
  trace_f = nullptr;
}

}  // namespace"""
assert bh.count(old_end_ns) == 1
bh = bh.replace(old_end_ns, new_end_ns, 1)

old_init = """  s.Build();
  return true;"""
new_init = """  s.Build();
  s.TraceOpen();
  s.TraceAuxOpen();
  return true;"""
assert bh.count(old_init) == 1
bh = bh.replace(old_init, new_init, 1)

old_shut = """void Shutdown() {
  if (g_init_done) g_head.Free();
  g_init_done = false;
}"""
new_shut = """void Shutdown() {
  if (g_init_done) {
    g_head.TraceClose();
    g_head.Free();
  }
  g_init_done = false;
}"""
assert bh.count(old_shut) == 1
bh = bh.replace(old_shut, new_shut, 1)

old_adj = """__attribute__((noinline))
unsigned int Adjust(unsigned int base_p, const float* stage1, int n_stage1,
                    float m1raw, int override_active) {
  Head& s = g_head;
  if (__builtin_expect(s.i == 0, 0) && n_stage1 != Head::n1) {
    msg_stop(53)

;
    std::fflush(stderr);
    std::abort();
  }"""
new_adj = """__attribute__((noinline))
unsigned int Adjust(unsigned int base_p, const float* stage1, int n_stage1,
                    float m1raw, int override_active) {
  Head& s = g_head;
  if (__builtin_expect(s.i == 0, 0) && n_stage1 != Head::n1) {
    std::fprintf(stderr, "BITL TRACE n1 mismatch: got %d expected %d\\n", n_stage1, Head::n1);
    std::fflush(stderr);
    std::abort();
  }
  if (!s.mark_seen3 && tf_gate::ctx.zone == 3u) s.mark_seen3 = 1;
  else if (s.mark_seen3 && !s.mark_meta && tf_gate::ctx.zone != 3u) {
    s.mark_meta = 1;
    std::fprintf(stderr, "BITL_MARK meta_end bit=%llu\\n", s.i);
  }
  if (!s.mark_p70 && tf_gate::ctx.pages >= 70000u) {
    s.mark_p70 = 1;
    std::fprintf(stderr, "BITL_MARK page=70000 bit=%llu\\n", s.i);
  }
  if (!s.mark_p143 && tf_gate::ctx.pages >= 143227u) {
    s.mark_p143 = 1;
    std::fprintf(stderr, "BITL_MARK page=143227 bit=%llu\\n", s.i);
  }
  if (!s.mark_p180 && tf_gate::ctx.pages >= 180000u) {
    s.mark_p180 = 1;
    std::fprintf(stderr, "BITL_MARK page=180000 bit=%llu\\n", s.i);
  }
  s.TraceRecord(base_p, stage1, n_stage1, m1raw, override_active);
  s.TraceAux();
  return base_p;"""
assert bh.count(old_adj) == 1
bh = bh.replace(old_adj, new_adj, 1)

old_obs = """__attribute__((noinline))
void Observe(int bit) {
  Head& s = g_head;"""
new_obs = """__attribute__((noinline))
void Observe(int bit) {
  Head& s = g_head;
  s.TraceBit(bit);
  s.prev_bit = (float)bit;
  s.i = s.i + 1;
  return;"""
assert bh.count(old_obs) == 1
bh = bh.replace(old_obs, new_obs, 1)

with open("src/bit_head.cpp", "w") as f:
    f.write(bh)

# 3. Patch src/runner.cpp: ensure bit_head::Shutdown() flushes trace buffers on both CMX_STOP_AT (_exit) and normal Compress end
with open("src/runner.cpp", "r") as f:
    rn = f.read()

rn_inc = '#include "predictor.h"'
assert rn.count(rn_inc) == 1
rn = rn.replace(rn_inc, '#include "predictor.h"\n#include "bit_head.h"', 1)

rn_stop = '    SemDumpClose();\n    MatchDumpClose();\n    e.Flush();'
assert rn.count(rn_stop) == 1
rn = rn.replace(rn_stop, '    SemDumpClose();\n    MatchDumpClose();\n    bit_head::Shutdown();\n    e.Flush();', 1)

rn_end = '  e.Flush();\n#if PORT_CMX_MEAS\n  if (cmx_meas::g_hook) {'
assert rn.count(rn_end) == 1
rn = rn.replace(rn_end, '  bit_head::Shutdown();\n  e.Flush();\n#if PORT_CMX_MEAS\n  if (cmx_meas::g_hook) {', 1)

with open("src/runner.cpp", "w") as f:
    f.write(rn)

print("Patched predictor.cpp (8 SEMCACHE cols -> n1=43), bit_head.cpp (trace writer), and runner.cpp (flush on stop/end) cleanly.")
PY

make CC=clang++-18 prof_use -j2 > ~/hutter_work/bin/build_trace_v8.log 2>&1 || {
  echo "BUILD FAILED:"
  tail -n 30 ~/hutter_work/bin/build_trace_v8.log
  exit 1
}

cp -f cmix ~/hutter_work/bin/cmix_trace_v8
chmod +x ~/hutter_work/bin/cmix_trace_v8
ls -lh ~/hutter_work/bin/cmix_trace_v8

# 500K smoke test on spare Core 8 with trace + kanal output and binary format verification
SD="$HOME/hutter_work/runs/smoke_trace_v8"
rm -rf "$SD" && mkdir -p "$SD"
cd "$SD"
cp -f ~/hutter_work/bed/.dict .dict
cp -f ~/hutter_work/bed/censpruef_vs3.bin .vs3
cp -f ~/hutter_work/src/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5 weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5
CMX_STOP_AT=500000 CMX_SEMKEY2=12 CMX_FW_BLOCKS=8 BITL_SEQ=0 CMX_FX_LAZY=1 CMX_FXLS=1 CMX_ZVAR=132 CMX_Z3LR=1.6 CMX_SEMIN=2 CMX_WL_MIXGRAD=0.3 CMX_WL_TEXT=1 \
  CMIX_BITL_TRACE="$SD/spur.bin" CMIX_BITL_TRACE_AUX="$SD/kanal.bin" CMIX_BITL_TRACE_AUX_PROJ=32 OMP_NUM_THREADS=1 \
  /usr/bin/time -v taskset -c 8 ~/hutter_work/bin/cmix_trace_v8 -n ~/hutter_work/bed/censpruef_strom.bin ./aus > smoke.log 2>&1
rc=$?
echo "SMOKE exit=$rc"
grep -E "CMX |CMXTEL semkey2|CMX stop|BITL_MARK|Maximum resident|E[0-9]|error" smoke.log || true

python3 - "$SD/spur.bin" "$SD/kanal.bin" <<'PY'
import sys, struct, os, math
spur_p, kanal_p = sys.argv[1], sys.argv[2]
sb = os.path.getsize(spur_p)
kb = os.path.getsize(kanal_p)
with open(spur_p, "rb") as f:
    mg, ver, n1, rec, nw = struct.unpack("<5I", f.read(20))
    data_s = f.read(min(sb - 20, 10000 * rec))
assert mg == 0x4C544942 and ver == 2 and n1 == 43 and rec == 180 and nw == 0, (hex(mg), ver, n1, rec, nw)
assert (sb - 20) % rec == 0, (sb, rec)
nrec = (sb - 20) // rec
assert nrec > 1_000_000, nrec
for i in range(0, len(data_s), rec):
    bp, fl, _ = struct.unpack_from("<HBB", data_s, i)
    assert 1 <= bp <= 65535 and (fl & ~3) == 0
    vals = struct.unpack_from("<44f", data_s, i + 4)
    assert all(math.isfinite(x) for x in vals)
with open(kanal_p, "rb") as f:
    kh = struct.unpack("<7I", f.read(28))
    data_k = f.read(min(kb - 28, 2000 * 148))
assert kh[0] == 0x315A4142 and kh[1] == 4 and kh[2] == 32 and kh[3] == 1 and kh[6] == 1, kh
assert (kb - 28) % 148 == 0
krows = (kb - 28) // 148
assert krows in (nrec // 8, (nrec + 7) // 8), (krows, nrec)
for i in range(0, len(data_k), 148):
    vals = struct.unpack_from("<37f", data_k, i)
    assert all(math.isfinite(x) for x in vals)
print(f"TRACE_OK spur={sb:,} B ({nrec:,} recs, n1={n1}, rec={rec}) kanal={kb:,} B ({krows:,} rows, proj=32) finite=True")
PY

rm -rf "$SD"
echo "BUILD_TRACE_V8_DONE"
