#!/usr/bin/env python3
"""Copy build_p0_v8g -> build_p0_v12_bitl, wire 48-cell BITLSTM weights + 8 SEMCACHE cols + kFeatSse, compile & verify 500k RT."""
import lzma
import os
import shutil
import subprocess
import sys

HW = os.path.expanduser("~/hutter_work")
SRC_DIR = f"{HW}/build_p0_v8g"
DST_DIR = f"{HW}/build_p0_v12_bitl"
HDR_ASCII = f"{HW}/final_weights/bit_head_weights_c48_ascii.h"
OUT_BIN = f"{HW}/bin/cmix_p0_v12_bitl"


def main():
    skip_build = "--skip-build" in sys.argv
    if not skip_build:
        if os.path.exists(DST_DIR):
            shutil.rmtree(DST_DIR)
        subprocess.run(["cp", "-a", SRC_DIR, DST_DIR], check=True)
        os.chdir(DST_DIR)

        # 1. Copy converted 48-cell ASCII weights header
        shutil.copyfile(HDR_ASCII, f"{DST_DIR}/src/bit_head_weights.h")

        # 2. Patch src/predictor.cpp: expose 8 SEMCACHE columns (4 release sem_ + 4 cmx_sk_[0] L12)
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

        # 3. Patch src/bit_head.cpp for geo=(48, 87, 88, 43) & kFeatSse
        with open("src/bit_head.cpp", "r") as f:
            bh = f.read()

        reps = [
            ("  static constexpr int cells = 32;", "  static constexpr int cells = 48;"),
            ("  static constexpr int n1 = 22 + 13 + 4;", "  static constexpr int n1 = 22 + 13 + 8;"),
            ("  static constexpr int nsse = ((0) & kFeatSse) ? kSseExtra : 0;", "  static constexpr int nsse = ((1) & kFeatSse) ? kSseExtra : 0;"),
            ("  static constexpr int feat = 0;", "  static constexpr int feat = kFeatSse;"),
            (
                """static_assert(7 == 0 ||
                  (32 == Head::cells && 81 == Head::nin &&
                   88 == Head::inw && 39 == Head::n1),
              "the stamped slot blobs have another geometry (cells/inputs/input width/stage-1 width) than this head");""",
                """static_assert(7 == 0 ||
                  (48 == Head::cells && 87 == Head::nin &&
                   88 == Head::inw && 43 == Head::n1),
              "the stamped slot blobs have another geometry (cells/inputs/input width/stage-1 width) than this head");""",
            ),
        ]
        for old_s, new_s in reps:
            c = bh.count(old_s)
            assert c == 1, f"bit_head.cpp count={c} for: {old_s[:60]}"
            bh = bh.replace(old_s, new_s, 1)
        with open("src/bit_head.cpp", "w") as f:
            f.write(bh)

        # 4. Patch src/runner.cpp: allow -d to read CMX_* env vars when PORT_CMX_MEAS=1
        with open("src/runner.cpp", "r") as f:
            rn = f.read()
        old_rn = "if (argc > 1 && argv[1][0] == '-' && (argv[1][1] == 'e' || argv[1][1] == 'n') && argv[1][2] == '\\0') cmx_meas::Read();"
        new_rn = "if (argc > 1 && argv[1][0] == '-' && (argv[1][1] == 'e' || argv[1][1] == 'n' || argv[1][1] == 'd') && argv[1][2] == '\\0') cmx_meas::Read();"
        assert rn.count(old_rn) == 1, f"runner.cpp count={rn.count(old_rn)}"
        rn = rn.replace(old_rn, new_rn, 1)
        with open("src/runner.cpp", "w") as f:
            f.write(rn)

        print("[build_v12_bitl] Cleanly patched predictor.cpp + bit_head.cpp + runner.cpp; compiling with prof_use...")
        log_p = f"{HW}/bin/build_p0_v12_bitl.log"
        with open(log_p, "w") as lf:
            proc = subprocess.run(["make", "CC=clang++-18", "prof_use", "-j4"], stdout=lf, stderr=subprocess.STDOUT)
        if proc.returncode != 0:
            print("BUILD FAILED! Tail:")
            print("\n".join(open(log_p).read().splitlines()[-30:]))
            sys.exit(1)

        shutil.copyfile(f"{DST_DIR}/cmix", OUT_BIN)
        os.chmod(OUT_BIN, 0o755)

    # Compare binary raw and xz-6 / lzma-6 size vs build_p0_v8g/cmix
    raw_v8g = open(f"{SRC_DIR}/cmix", "rb").read()
    raw_v12 = open(f"{DST_DIR}/cmix", "rb").read()
    xz_v8g = len(lzma.compress(raw_v8g, format=lzma.FORMAT_XZ, preset=6))
    xz_v12 = len(lzma.compress(raw_v12, format=lzma.FORMAT_XZ, preset=6))
    lz_v8g = len(lzma.compress(raw_v8g, format=lzma.FORMAT_ALONE, preset=6))
    lz_v12 = len(lzma.compress(raw_v12, format=lzma.FORMAT_ALONE, preset=6))
    print(
        f"[size] v8g: raw={len(raw_v8g):,} xz6={xz_v8g:,} lzma6={lz_v8g:,}\n"
        f"[size] v12: raw={len(raw_v12):,} xz6={xz_v12:,} lzma6={lz_v12:,} | delta_xz6={xz_v12-xz_v8g:+,} (2x={2*(xz_v12-xz_v8g):+,} B)"
    )

    # 500k encode + decode bit-exact roundtrip
    rt_dir = f"{HW}/runs/v12_bitl_rt500k"
    if os.path.exists(rt_dir):
        shutil.rmtree(rt_dir)
    os.makedirs(rt_dir, exist_ok=True)
    shutil.copyfile(f"{HW}/runs/v12_g3b_c6_35m/slice500k.bin", f"{rt_dir}/slice500k.bin")
    shutil.copyfile(f"{HW}/bed/.dict", f"{rt_dir}/.dict")
    shutil.copyfile(f"{HW}/bed/censpruef_vs3.bin", f"{rt_dir}/.vs3")
    shutil.copyfile(f"{HW}/src/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5", f"{rt_dir}/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5")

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
        "CMX_ADEPTH_TAU": "7.0",
        "CMX_SEM_FLIP1": "4",
        "CMX_SEM_FLIP2": "2",
        "CMX_SEM_PRE1": "256",
        "CMX_SEM_PRE2": "160",
        "CMX_SEM_QP1": "970",
        "CMX_SEM_QP2": "930",
        "CMX_SEM_SP2": "950",
        "BITL_SEQ": "0",
    })
    enc_cmd = ["taskset", "-c", "8", OUT_BIN, "-n", "slice500k.bin", "slice500k.cmx"]
    p_enc = subprocess.run(enc_cmd, cwd=rt_dir, env=env, capture_output=True, text=True)
    open(f"{rt_dir}/enc.log", "w").write(p_enc.stdout + p_enc.stderr)
    assert p_enc.returncode == 0, f"500k enc failed rc={p_enc.returncode}:\n{p_enc.stderr[-500:]}"

    shutil.copyfile(f"{HW}/bed/censpruef_vs3.bin", f"{rt_dir}/.vs3")
    dec_cmd = ["taskset", "-c", "8", OUT_BIN, "-d", "slice500k.cmx", "slice500k.dec"]
    p_dec = subprocess.run(dec_cmd, cwd=rt_dir, env=env, capture_output=True, text=True)
    open(f"{rt_dir}/dec.log", "w").write(p_dec.stdout + p_dec.stderr)

    temp_p = f"{rt_dir}/slice500k.dec.cmix.temp"
    assert os.path.exists(temp_p), f"missing {temp_p}; dec rc={p_dec.returncode}, stderr={p_dec.stderr[-300:]}"
    temp_sz = os.path.getsize(temp_p)
    assert temp_sz == 500000, f"expected 500,000 B decoded temp, got {temp_sz:,} B (dec rc={p_dec.returncode}, log={open(rt_dir+'/dec.log').read()[-200:]})"
    p_cmp = subprocess.run(["cmp", "slice500k.bin", "slice500k.dec.cmix.temp"], cwd=rt_dir)
    assert p_cmp.returncode == 0, "500k bit-exact cmp FAILED on slice500k.dec.cmix.temp!"
    cmx_sz = os.path.getsize(f"{rt_dir}/slice500k.cmx")
    print(f"[500k RT PASS] slice500k.cmx={cmx_sz:,} B | slice500k.dec.cmix.temp={temp_sz:,} B | bit-exact cmp=0!")
    for ln in (p_enc.stdout + p_enc.stderr).splitlines():
        if any(k in ln for k in ("CMXCFG", "CMXEND", "CMXTEL", "encoding ")):
            print(" ", ln)


if __name__ == "__main__":
    main()
