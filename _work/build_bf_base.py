#!/usr/bin/env python3
"""Clone ~/hutter_work/brainfreeze_src -> ~/hutter_work/build_bf_base, add env-gated BF_STOP_AT/BF_LOG_EVERY/BF_AT/-n bed harness + BF_ALLOW_ANY_WEIGHTS, build prof_use -> ~/hutter_work/bin/bf_base_bench, and verify 500k -n/-d."""
import os
import re
import shutil
import subprocess
import sys

HW = os.path.expanduser("~/hutter_work")
SRC_DIR = f"{HW}/brainfreeze_src"
DST_DIR = f"{HW}/build_bf_base"
OUT_BIN = f"{HW}/bin/bf_base_bench"
SHIPPED_W = f"{SRC_DIR}/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5"


def replace_exact(txt: str, old: str, new: str, count: int = 1, label: str = "") -> str:
    n = txt.count(old)
    assert n == count, f"{label}: expected {count} occurrences, found {n}"
    return txt.replace(old, new, count)


def patch_files():
    # 1. src/tf1/weights_io_compressed.cpp: allow alternate weight containers via BF_ALLOW_ANY_WEIGHTS
    w_p = f"{DST_DIR}/src/tf1/weights_io_compressed.cpp"
    w_txt = open(w_p, "r").read()
    w_txt = replace_exact(
        w_txt,
        "  if (h != 0xd9a7e2cfa83ce2c0ULL)\n    msg_stop(207)\n;",
        "  if (!std::getenv(\"BF_ALLOW_ANY_WEIGHTS\") && h != 0xd9a7e2cfa83ce2c0ULL)\n    msg_stop(207);",
        1,
        "weights_io_compressed FNV gate",
    )
    open(w_p, "w").write(w_txt)

    # 2. src/runner.cpp: add BF_STOP_AT/BF_LOG_EVERY/BF_AT telemetry in Compress() + -n CmxBedMain harness
    r_p = f"{DST_DIR}/src/runner.cpp"
    r_txt = open(r_p, "r").read()

    # Add <chrono> and <vector>/<sstream> cleanly near top
    r_txt = replace_exact(
        r_txt,
        "#include <algorithm>",
        "#include <algorithm>\n#include <chrono>",
        1,
        "runner.cpp include chrono",
    )

    # Add helpers and bench config before Compress()
    bench_helpers = """namespace bf_bench {
static inline unsigned long long EnvU64(const char* k, unsigned long long def = 0) {
  const char* v = std::getenv(k);
  return (v && *v) ? std::strtoull(v, nullptr, 10) : def;
}
static inline std::vector<unsigned long long> ParseAt(const char* k) {
  std::vector<unsigned long long> out;
  const char* v = std::getenv(k);
  if (!v || !*v) return out;
  const char* p = v;
  while (*p) {
    char* end = nullptr;
    unsigned long long val = std::strtoull(p, &end, 10);
    if (end == p) { ++p; continue; }
    out.push_back(val);
    p = (*end == ',') ? end + 1 : end;
  }
  std::sort(out.begin(), out.end());
  out.erase(std::unique(out.begin(), out.end()), out.end());
  return out;
}
}  // namespace bf_bench

void Compress(unsigned long long input_bytes, FILE* is,"""
    r_txt = replace_exact(
        r_txt,
        "void Compress(unsigned long long input_bytes, FILE* is,",
        bench_helpers,
        1,
        "runner.cpp bf_bench helpers",
    )

    # Setup benchmark variables at top of Compress()
    comp_init_old = """void Compress(unsigned long long input_bytes, FILE* is,
    FILE* os, unsigned long long* output_bytes, Predictor* p) {
  Encoder e(os, p);"""
    comp_init_new = """void Compress(unsigned long long input_bytes, FILE* is,
    FILE* os, unsigned long long* output_bytes, Predictor* p) {
  Encoder e(os, p);
  const unsigned long long bf_stop_at = bf_bench::EnvU64("BF_STOP_AT", 0);
  const unsigned long long bf_log_every = bf_bench::EnvU64("BF_LOG_EVERY", bf_stop_at ? 5000000ULL : 0ULL);
  const std::vector<unsigned long long> bf_at = bf_bench::ParseAt("BF_AT");
  size_t bf_at_idx = 0;
  const auto bf_t0 = std::chrono::steady_clock::now();
  bool bf_stopped = false;
  if (bf_stop_at || bf_log_every || !bf_at.empty()) {
    std::fprintf(stderr, "BFCFG stop_at=%llu log_every=%llu n_at=%zu\\n",
                 bf_stop_at, bf_log_every, bf_at.size());
  }"""
    r_txt = replace_exact(r_txt, comp_init_old, comp_init_new, 1, "Compress init")

    # Instrument inside Compress loop right before ++pos;
    loop_old = """        HUGEPAGE_TICK(pos);
        console_progress::Tick(pos, input_bytes);
      }
      ++pos;
    }
  }"""
    loop_new = """        HUGEPAGE_TICK(pos);
        console_progress::Tick(pos, input_bytes);
      }
      ++pos;
      if (__builtin_expect(bf_log_every || !bf_at.empty() || bf_stop_at, 0)) {
        const bool hit_mod = (bf_log_every > 0) && ((pos % bf_log_every) == 0);
        bool hit_at = false;
        while (bf_at_idx < bf_at.size() && pos >= bf_at[bf_at_idx]) {
          if (pos == bf_at[bf_at_idx]) hit_at = true;
          ++bf_at_idx;
        }
        const bool hit_stop = (bf_stop_at > 0) && (pos >= bf_stop_at);
        if (hit_mod || hit_at || hit_stop) {
          const double sec = std::chrono::duration<double>(
              std::chrono::steady_clock::now() - bf_t0).count();
          const size_t ob = e.OutputSize();
          std::fprintf(stderr, "BF %llu %zu %.3f %.1f\\n",
                       pos, ob, (double)ob * 8.0, sec);
          std::fflush(stderr);
        }
        if (hit_stop) {
          bf_stopped = true;
          break;
        }
      }
    }
    if (bf_stopped) break;
  }"""
    r_txt = replace_exact(r_txt, loop_old, loop_new, 1, "Compress telemetry loop")

    # Inject BfRunBed / BfBedMain right before main(int argc, char** argv)
    bed_fn = """static bool BfRunBed(const char* in, const char* out, unsigned long long* ib, unsigned long long* ob) {
  FILE* temp_in = fopen(in, "rb");
  if (!temp_in) return false;
  FILE* data_out = fopen(out, "wb");
  if (!data_out) { fclose(temp_in); return false; }
  fseek(temp_in, 0L, SEEK_END);
  const unsigned long long temp_bytes = ftell(temp_in);
  fseek(temp_in, 0L, SEEK_SET);
  *ib = temp_bytes;
  std::vector<bool> vocab(256, false);
  vocab_frozen::FillVocab(&vocab);
  WriteHeaderVocfix(temp_bytes, true, data_out);
  dict_article::strom = temp_bytes;
  dict_article::wrt = true;
  if (!MetablockInert()) dict_article::Verbergen();
  Predictor p(vocab);
  HUGEPAGE_COLLAPSE("c-init");
  malloc_trim(0);
  console_progress::PhaseEnd();
  Compress(temp_bytes, temp_in, data_out, ob, &p);
  if (!MetablockInert() && bf_bench::EnvU64("BF_STOP_AT", 0) == 0) dict_article::Pruefen();
  fclose(temp_in);
  fclose(data_out);
  return true;
}

__attribute__((noinline)) static int BfBedMain(const char* in, const char* out) {
  srand((unsigned int)run_options::ParamI("seed", SEED));
  progress_steps = run_options::ParamI("progress_steps", 10000);
  if (progress_steps < 1) progress_steps = 10000;
  console_progress::Start(true, out);
  unsigned long long ib = 0, ob = 0;
  if (!BfRunBed(in, out, &ib, &ob)) {
    std::fprintf(stderr, "BF bed -n failed\\n");
    return 7;
  }
  const double t = console_progress::End(true);
  printf("%lld bytes -> %lld bytes in %1.2f s.\\n", ib, ob, t);
  return 0;
}

int main(int argc, char** argv) {"""
    r_txt = replace_exact(r_txt, "int main(int argc, char** argv) {", bed_fn, 1, "BfBedMain before main")

    # Hook -n right before PredictorLayoutTagFast check
    r_txt = replace_exact(
        r_txt,
        "  if (PredictorLayoutTagFast() != ((unsigned long long)sizeof(Predictor) * 4ULL",
        "  if (argc == 4 && strcmp(argv[1], \"-n\") == 0) return BfBedMain(argv[2], argv[3]);\n"
        "  if (PredictorLayoutTagFast() != ((unsigned long long)sizeof(Predictor) * 4ULL",
        1,
        "main -n dispatch",
    )
    open(r_p, "w").write(r_txt)


def compile_bin():
    os.makedirs(f"{HW}/bin", exist_ok=True)
    subprocess.run(["make", "CC=clang++-18", "prof_use", "-j8"], cwd=DST_DIR, check=True)
    shutil.copyfile(f"{DST_DIR}/cmix", OUT_BIN)
    os.chmod(OUT_BIN, 0o755)
    print(f"[build_bf_base] Built {OUT_BIN} ({os.path.getsize(OUT_BIN):,} B)", flush=True)


def verify_500k():
    rt_dir = "/tmp/bf_base_500k"
    if os.path.exists(rt_dir):
        shutil.rmtree(rt_dir)
    os.makedirs(rt_dir, exist_ok=True)
    shutil.copyfile(f"{HW}/bed/.dict", f"{rt_dir}/.dict")
    if os.path.exists(f"{HW}/bed/.dict.ta"):
        shutil.copyfile(f"{HW}/bed/.dict.ta", f"{rt_dir}/.dict.ta")
    shutil.copyfile(f"{HW}/bed/censpruef_vs3.bin", f"{rt_dir}/.vs3")
    shutil.copyfile(SHIPPED_W, f"{rt_dir}/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5")

    with open(f"{HW}/bed/censpruef_strom.bin", "rb") as fi, open(f"{rt_dir}/slice500k.bin", "wb") as fo:
        fo.write(fi.read(500000))

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"

    p_enc = subprocess.run(
        ["/usr/bin/time", "-v", "taskset", "-c", "0", OUT_BIN, "-n", "slice500k.bin", "out_bf.cmx"],
        cwd=rt_dir, env=env, capture_output=True, text=True,
    )
    enc_txt = p_enc.stdout + p_enc.stderr
    open(f"{rt_dir}/enc.log", "w").write(enc_txt)
    assert p_enc.returncode == 0, f"500k encode failed rc={p_enc.returncode}:\n{enc_txt}"
    m_rss = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", enc_txt)
    rss_kib = int(m_rss.group(1)) if m_rss else -1
    assert 0 < rss_kib <= 10485760, f"RSS {rss_kib:,} KiB exceeded 10,485,760 KiB"
    sz = os.path.getsize(f"{rt_dir}/out_bf.cmx")

    shutil.copyfile(f"{HW}/bed/censpruef_vs3.bin", f"{rt_dir}/.vs3")
    p_dec = subprocess.run(
        ["taskset", "-c", "0", OUT_BIN, "-d", "out_bf.cmx", "dec_bf"],
        cwd=rt_dir, env=env, capture_output=True, text=True,
    )
    open(f"{rt_dir}/dec.log", "w").write(p_dec.stdout + p_dec.stderr)
    temp_p = f"{rt_dir}/dec_bf.cmix.temp"
    assert os.path.exists(temp_p) and os.path.getsize(temp_p) == 500000, f"decode missing temp: rc={p_dec.returncode}"
    rcmp = subprocess.run(["cmp", "-s", f"{rt_dir}/slice500k.bin", temp_p])
    assert rcmp.returncode == 0, "500k decode cmp mismatch!"
    print(f"[bf_base 500k VERIFIED] out={sz:,} B | dec temp cmp=0 | RSS={rss_kib:,} KiB", flush=True)


def main():
    assert os.path.getsize(SHIPPED_W) == 3223848
    if "--skip-build" not in sys.argv:
        if os.path.exists(DST_DIR):
            shutil.rmtree(DST_DIR)
        subprocess.run(["cp", "-a", SRC_DIR, DST_DIR], check=True)
        patch_files()
        compile_bin()
    verify_500k()


if __name__ == "__main__":
    main()
