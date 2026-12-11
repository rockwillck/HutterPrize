#!/usr/bin/env bash
set -euo pipefail
rm -rf ~/hutter_work/build_p0_v5
cp -a ~/hutter_work/build_p0_v3 ~/hutter_work/build_p0_v5
cd ~/hutter_work/build_p0_v5

python3 - <<'PY'
# Patch src/semantic_cache.h (#else branch for PORT_ENTRY 0): compact 3-cache budget (~3.12 GiB for 3 caches)
with open("src/semantic_cache.h", "r") as f:
    sc = f.read()

sc_reps = [
    ("constexpr int kB = 18;                 // bits per table",
     "constexpr int kB = 17;                 // compact 3-cache 10GiB-legal bits per table"),
    ("constexpr int kNLog = 24;              // key ring of 2^kNLog entries",
     "constexpr int kNLog = 23;              // compact 3-cache 10GiB-legal key ring of 2^kNLog entries"),
    ("constexpr int kPre = 128;              // candidates re-ranked by the cosine",
     "constexpr int kPre = 192;              // boosted candidates re-ranked by the cosine"),
]
for i, (t, r) in enumerate(sc_reps):
    c = sc.count(t)
    assert c == 1, f"sc_rep {i} count={c}"
    sc = sc.replace(t, r, 1)
with open("src/semantic_cache.h", "w") as f:
    f.write(sc)

print("Patched semantic_cache.h cleanly for cmix_p0_v5.")
PY

make CC=clang++-18 prof_use -j2 > ~/hutter_work/bin/build_p0_v5.log 2>&1 || {
  echo "BUILD FAILED:"
  tail -n 30 ~/hutter_work/bin/build_p0_v5.log
  exit 1
}

cp -f cmix ~/hutter_work/bin/cmix_p0_v5
chmod +x ~/hutter_work/bin/cmix_p0_v5
ls -lh ~/hutter_work/bin/cmix_p0_v5

# 500K smoke test WITH CMX_SEMKEYS=R,12 (3 caches) on spare core 8
SD="$HOME/hutter_work/runs/smoke_p0_v5"
mkdir -p "$SD"
cd "$SD"
cp -f ~/hutter_work/bed/.dict .dict
cp -f ~/hutter_work/bed/censpruef_vs3.bin .vs3
cp -f ~/hutter_work/src/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5 weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5
rm -f out.cmix.tmp aus
CMX_STOP_AT=500000 CMX_SEMKEYS=R,12 BITL_SEQ=0 CMX_FX_LAZY=1 OMP_NUM_THREADS=1 \
  /usr/bin/time -v taskset -c 8 ~/hutter_work/bin/cmix_p0_v5 -n ~/hutter_work/bed/censpruef_strom.bin ./aus > smoke.log 2>&1
rc=$?
echo "SMOKE exit=$rc"
grep -E "CMX |CMXTEL semkey2|CMX stop|Maximum resident|E[0-9]|error" smoke.log || true
rm -rf "$SD"
echo "BUILD_P0_V5_DONE"
