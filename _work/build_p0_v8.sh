#!/usr/bin/env bash
set -euo pipefail
rm -rf ~/hutter_work/build_p0_v8
cp -a ~/hutter_work/build_p0_v3 ~/hutter_work/build_p0_v8
cd ~/hutter_work/build_p0_v8

python3 - <<'PY'
# Patch src/semantic_cache.h (#else branch for PORT_ENTRY 0):
# Speed-safe 2x kNLog=24 caches (release + layer 12), kFlip=5, kPre=256, deeper followers (kG=6, kWtMax=48)
with open("src/semantic_cache.h", "r") as f:
    sc = f.read()

sc_reps = [
    ("constexpr int kB = 18;                 // bits per table",
     "constexpr int kB = 17;                 // 2-cache kNLog=24 10GiB-legal bits per table"),
    ("constexpr int kM = 15;                 // newest entries kept per bucket",
     "constexpr int kM = 31;                 // boosted 2-cache 10GiB-legal newest entries per bucket"),
    ("constexpr int kFlip = 3;               // extra buckets per table",
     "constexpr int kFlip = 5;               // speed-safe 2-cache extra buckets per table"),
    ("constexpr int kG = 4;                  // follower generations",
     "constexpr int kG = 6;                  // deeper follower generations (kNb=224 <= 256)"),
    ("constexpr int kWtMax = 24;             // bytes a neighbour is followed",
     "constexpr int kWtMax = 48;             // longer neighbour continuation tracking"),
    ("constexpr int kWhLog = 25;             // stream history ring of 2^kWhLog bytes",
     "constexpr int kWhLog = 26;             // boosted stream history ring of 2^kWhLog bytes"),
    ("constexpr int kPre = 128;              // candidates re-ranked by the cosine",
     "constexpr int kPre = 256;              // speed-safe candidates re-ranked by the cosine"),
    ("constexpr int kDedupLog = 9;           // set of the kPre selected candidates",
     "constexpr int kDedupLog = 10;          // set of the kPre selected candidates (>= 2*kPre)"),
]
for i, (t, r) in enumerate(sc_reps):
    c = sc.count(t)
    assert c == 1, f"sc_rep {i} count={c}"
    sc = sc.replace(t, r, 1)
with open("src/semantic_cache.h", "w") as f:
    f.write(sc)

print("Patched semantic_cache.h cleanly for cmix_p0_v8.")
PY

make CC=clang++-18 prof_use -j2 > ~/hutter_work/bin/build_p0_v8.log 2>&1 || {
  echo "BUILD FAILED:"
  tail -n 30 ~/hutter_work/bin/build_p0_v8.log
  exit 1
}

cp -f cmix ~/hutter_work/bin/cmix_p0_v8
chmod +x ~/hutter_work/bin/cmix_p0_v8
ls -lh ~/hutter_work/bin/cmix_p0_v8

# 500K smoke test on spare Core 8 with the full v8 runtime-safe + compression-winning knob set
SD="$HOME/hutter_work/runs/smoke_p0_v8"
mkdir -p "$SD"
cd "$SD"
cp -f ~/hutter_work/bed/.dict .dict
cp -f ~/hutter_work/bed/censpruef_vs3.bin .vs3
cp -f ~/hutter_work/src/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5 weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5
rm -f out.cmix.tmp aus
CMX_STOP_AT=500000 CMX_SEMKEY2=12 CMX_FW_BLOCKS=8 BITL_SEQ=0 CMX_FX_LAZY=1 CMX_FXLS=1 CMX_ZVAR=132 CMX_Z3LR=1.6 CMX_SEMIN=2 CMX_WL_MIXGRAD=0.3 CMX_WL_TEXT=1 OMP_NUM_THREADS=1 \
  /usr/bin/time -v taskset -c 8 ~/hutter_work/bin/cmix_p0_v8 -n ~/hutter_work/bed/censpruef_strom.bin ./aus > smoke.log 2>&1
rc=$?
echo "SMOKE exit=$rc"
grep -E "CMX |CMXTEL semkey2|CMXCFG|CMX stop|Maximum resident|E[0-9]|error" smoke.log || true
rm -rf "$SD"
echo "BUILD_P0_V8_DONE"
