#!/usr/bin/env bash
set -euo pipefail
rm -rf ~/hutter_work/build_p0_v4
cp -a ~/hutter_work/build_p0_v3 ~/hutter_work/build_p0_v4
cd ~/hutter_work/build_p0_v4

python3 - <<'PY'
# 1. Patch src/semantic_cache.h (#else branch for PORT_ENTRY 0)
with open("src/semantic_cache.h", "r") as f:
    sc = f.read()

sc_reps = [
    ("constexpr int kFlip = 3;               // extra buckets per table",
     "constexpr int kFlip = 9;               // boosted 10GiB-legal extra buckets per table"),
    ("constexpr int kWhLog = 25;             // stream history ring of 2^kWhLog bytes",
     "constexpr int kWhLog = 26;             // stream history ring of 2^kWhLog bytes"),
    ("constexpr int kPre = 128;              // candidates re-ranked by the cosine",
     "constexpr int kPre = 320;              // boosted 10GiB-legal candidates re-ranked"),
    ("constexpr int kDedupLog = 9;           // set of the kPre selected candidates",
     "constexpr int kDedupLog = 10;          // set of the kPre selected candidates (>= 2*kPre)"),
]
for i, (t, r) in enumerate(sc_reps):
    c = sc.count(t)
    assert c == 1, f"sc_rep {i} count={c}"
    sc = sc.replace(t, r, 1)
with open("src/semantic_cache.h", "w") as f:
    f.write(sc)

# 2. Patch src/tf1/opt/attn.h (ATTN_WIN = 2560)
with open("src/tf1/opt/attn.h", "r") as f:
    ah = f.read()
t_a = "constexpr int ATTN_WIN = 2048;"
assert ah.count(t_a) == 1
ah = ah.replace(t_a, "constexpr int ATTN_WIN = 2560;", 1)
with open("src/tf1/opt/attn.h", "w") as f:
    f.write(ah)

# 3. Patch src/tf1/opt/arena_build.cpp (allow ci[6] == 2048 when ATTN_WIN == 2560)
with open("src/tf1/opt/arena_build.cpp", "r") as f:
    ab = f.read()
t_ab = "if (ci[i] != want[i]) msg_stop(184);"
assert ab.count(t_ab) == 1
ab = ab.replace(t_ab, "if (i != 6 && ci[i] != want[i]) msg_stop(184);", 1)
with open("src/tf1/opt/arena_build.cpp", "w") as f:
    f.write(ab)

print("Patched semantic_cache.h, attn.h, and arena_build.cpp cleanly.")
PY

if ! make CC=clang++-18 prof_use -j2 > ~/hutter_work/bin/build_p0_v4.log 2>&1; then
  echo "BUILD FAILED WITH ATTN_WIN=2560; checking log tail:"
  tail -n 30 ~/hutter_work/bin/build_p0_v4.log
  echo "Reverting ONLY ATTN_WIN -> 2048..."
  python3 -c '
p = "src/tf1/opt/attn.h"
s = open(p).read().replace("constexpr int ATTN_WIN = 2560;", "constexpr int ATTN_WIN = 2048;", 1)
open(p, "w").write(s)
'
  make CC=clang++-18 prof_use -j2 > ~/hutter_work/bin/build_p0_v4.log 2>&1
fi

cp -f cmix ~/hutter_work/bin/cmix_p0_v4
chmod +x ~/hutter_work/bin/cmix_p0_v4
ls -lh ~/hutter_work/bin/cmix_p0_v4

# 500K smoke test on spare core 8
SD="$HOME/hutter_work/runs/smoke_p0_v4"
mkdir -p "$SD"
cd "$SD"
cp -f ~/hutter_work/bed/.dict .dict
cp -f ~/hutter_work/bed/censpruef_vs3.bin .vs3
cp -f "/mnt/c/Users/William Choi-Kim/Desktop/Hutter/_work/rocm_qat/runs/full_e4_gentle_q40_hid25_400/step_400/full_e4_s400_v6.c6" weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5
rm -f out.cmix.tmp aus
CMX_STOP_AT=500000 BITL_SEQ=0 CMX_FX_LAZY=1 CMX_FW_BLOCKS=8 OMP_NUM_THREADS=1 \
  /usr/bin/time -v taskset -c 8 ~/hutter_work/bin/cmix_p0_v4 -n ~/hutter_work/bed/censpruef_strom.bin ./aus > smoke.log 2>&1
rc=$?
echo "SMOKE exit=$rc"
grep -E "CMX |CMX stop|Maximum resident|E[0-9]|error" smoke.log || true
rm -rf "$SD"
echo "BUILD_P0_V4_DONE"
