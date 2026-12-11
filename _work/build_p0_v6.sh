#!/usr/bin/env bash
set -euo pipefail
rm -rf ~/hutter_work/build_p0_v6
cp -a ~/hutter_work/build_p0_v3 ~/hutter_work/build_p0_v6
cd ~/hutter_work/build_p0_v6

python3 - <<'PY'
# Patch src/semantic_cache.h (#else branch for PORT_ENTRY 0): high-recall compact 3-cache budget (~3.57 GiB for 3 caches)
with open("src/semantic_cache.h", "r") as f:
    sc = f.read()

sc_reps = [
    ("constexpr int kB = 18;                 // bits per table",
     "constexpr int kB = 17;                 // compact 3-cache 10GiB-legal bits per table"),
    ("constexpr int kM = 15;                 // newest entries kept per bucket",
     "constexpr int kM = 23;                 // boosted 3-cache 10GiB-legal newest entries per bucket"),
    ("constexpr int kFlip = 3;               // extra buckets per table",
     "constexpr int kFlip = 9;               // boosted 3-cache 10GiB-legal extra buckets per table"),
    ("constexpr int kNLog = 24;              // key ring of 2^kNLog entries",
     "constexpr int kNLog = 23;              // compact 3-cache 10GiB-legal key ring of 2^kNLog entries"),
    ("constexpr int kWhLog = 25;             // stream history ring of 2^kWhLog bytes",
     "constexpr int kWhLog = 26;             // boosted stream history ring of 2^kWhLog bytes"),
    ("constexpr int kPre = 128;              // candidates re-ranked by the cosine",
     "constexpr int kPre = 384;              // boosted candidates re-ranked by the cosine"),
    ("constexpr int kDedupLog = 9;           // set of the kPre selected candidates",
     "constexpr int kDedupLog = 10;          // set of the kPre selected candidates (>= 2*kPre)"),
]
for i, (t, r) in enumerate(sc_reps):
    c = sc.count(t)
    assert c == 1, f"sc_rep {i} count={c}"
    sc = sc.replace(t, r, 1)
with open("src/semantic_cache.h", "w") as f:
    f.write(sc)

print("Patched semantic_cache.h cleanly for cmix_p0_v6.")
PY

make CC=clang++-18 prof_use -j2 > ~/hutter_work/bin/build_p0_v6.log 2>&1 || {
  echo "BUILD FAILED:"
  tail -n 30 ~/hutter_work/bin/build_p0_v6.log
  exit 1
}

cp -f cmix ~/hutter_work/bin/cmix_p0_v6
chmod +x ~/hutter_work/bin/cmix_p0_v6
ls -lh ~/hutter_work/bin/cmix_p0_v6

# 500K smoke test WITH CMX_SEMKEYS=R,12 CMX_FW_BLOCKS=4 BITL_SEQ=0 CMX_FX_LAZY=1 on spare core 8
SD="$HOME/hutter_work/runs/smoke_p0_v6"
mkdir -p "$SD"
cd "$SD"
cp -f ~/hutter_work/bed/.dict .dict
cp -f ~/hutter_work/bed/censpruef_vs3.bin .vs3
cp -f ~/hutter_work/src/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5 weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5
rm -f out.cmix.tmp aus
CMX_STOP_AT=500000 CMX_SEMKEYS=R,12 CMX_FW_BLOCKS=4 BITL_SEQ=0 CMX_FX_LAZY=1 OMP_NUM_THREADS=1 \
  /usr/bin/time -v taskset -c 8 ~/hutter_work/bin/cmix_p0_v6 -n ~/hutter_work/bed/censpruef_strom.bin ./aus > smoke.log 2>&1
rc=$?
echo "SMOKE exit=$rc"
grep -E "CMX |CMXTEL semkey2|CMX stop|Maximum resident|E[0-9]|error" smoke.log || true
rm -rf "$SD"
echo "BUILD_P0_V6_DONE"
