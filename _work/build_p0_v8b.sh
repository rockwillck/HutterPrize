#!/usr/bin/env bash
set -euo pipefail
rm -rf ~/hutter_work/build_p0_v8b
cp -a ~/hutter_work/build_p0_v3 ~/hutter_work/build_p0_v8b
cd ~/hutter_work/build_p0_v8b

python3 - <<'PY'
# Patch src/semantic_cache.h (#else branch for PORT_ENTRY 0):
# Speed-safe 2x kNLog=24 caches (release + layer 12), kB=18, kM=15, kFlip=2, kPre=128, kDedupLog=9, deeper followers (kG=6, kWtMax=48, kWhLog=26)
with open("src/semantic_cache.h", "r") as f:
    sc = f.read()

sc_reps = [
    ("constexpr int kFlip = 3;               // extra buckets per table",
     "constexpr int kFlip = 2;               // speed-safe 2-cache extra buckets per table"),
    ("constexpr int kG = 4;                  // follower generations",
     "constexpr int kG = 6;                  // deeper follower generations (kNb=224 <= 256)"),
    ("constexpr int kWtMax = 24;             // bytes a neighbour is followed",
     "constexpr int kWtMax = 48;             // longer neighbour continuation tracking"),
    ("constexpr int kWhLog = 25;             // stream history ring of 2^kWhLog bytes",
     "constexpr int kWhLog = 26;             // boosted stream history ring of 2^kWhLog bytes"),
]
for i, (t, r) in enumerate(sc_reps):
    c = sc.count(t)
    assert c == 1, f"sc_rep {i} count={c}"
    sc = sc.replace(t, r, 1)
with open("src/semantic_cache.h", "w") as f:
    f.write(sc)

print("Patched semantic_cache.h cleanly for cmix_p0_v8b.")
PY

make CC=clang++-18 prof_use -j2 > ~/hutter_work/bin/build_p0_v8b.log 2>&1 || {
  echo "BUILD FAILED:"
  tail -n 30 ~/hutter_work/bin/build_p0_v8b.log
  exit 1
}

cp -f cmix ~/hutter_work/bin/cmix_p0_v8b
chmod +x ~/hutter_work/bin/cmix_p0_v8b
ls -lh ~/hutter_work/bin/cmix_p0_v8b

# 500K smoke test on Core 0 with locked v8b knobs (FXLS=0, FW_BLOCKS=12)
SD="$HOME/hutter_work/runs/smoke_p0_v8b"
rm -rf "$SD" && mkdir -p "$SD"
cd "$SD"
cp -f ~/hutter_work/bed/.dict .dict
cp -f ~/hutter_work/bed/censpruef_vs3.bin .vs3
cp -f ~/hutter_work/src/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5 weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5
unset CMX_FXLS CMX_SEMKEYS || true
CMX_STOP_AT=500000 CMX_SEMKEY2=12 CMX_FW_BLOCKS=12 BITL_SEQ=0 CMX_FX_LAZY=1 CMX_ZVAR=132 CMX_Z3LR=1.6 CMX_SEMIN=2 CMX_WL_MIXGRAD=0.3 CMX_WL_TEXT=1 OMP_NUM_THREADS=1 \
  /usr/bin/time -v taskset -c 0 ~/hutter_work/bin/cmix_p0_v8b -n ~/hutter_work/bed/censpruef_strom.bin ./aus > smoke.log 2>&1
rc=$?
echo "SMOKE exit=$rc"
grep -E "CMX |CMXTEL semkey2|CMXCFG|CMX stop|Maximum resident|E[0-9]|error" smoke.log || true
rm -rf "$SD"
echo "BUILD_P0_V8B_DONE"
