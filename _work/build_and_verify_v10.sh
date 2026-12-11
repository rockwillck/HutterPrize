#!/usr/bin/env bash
set -euo pipefail
cd ~/hutter_work/build_p0_v10_prune
python3 "/mnt/c/Users/William Choi-Kim/Desktop/Hutter/_work/patch_v10_prune.py"
make CC=clang++-18 prof_use -j2 > ~/hutter_work/bin/build_p0_v10_prune.log 2>&1 || {
  echo "BUILD FAILED:"
  tail -n 40 ~/hutter_work/bin/build_p0_v10_prune.log
  exit 1
}
cp -f cmix ~/hutter_work/bin/cmix_p0_v10_prune
chmod +x ~/hutter_work/bin/cmix_p0_v10_prune
ls -lh ~/hutter_work/bin/cmix_p0_v10_prune

run_500k() {
  local name="$1" bin="$2" prune="$3"
  local d="$HOME/hutter_work/runs/$name"
  rm -rf "$d" && mkdir -p "$d"
  cd "$d"
  cp -f ~/hutter_work/bed/.dict .dict
  cp -f ~/hutter_work/bed/censpruef_vs3.bin .vs3
  cp -f ~/hutter_work/src/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5 weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5
  rm -f out.cmix.tmp aus
  CMX_STOP_AT=500000 CMX_FXPRUNE="$prune" \
    CMX_SEMKEY2=12 CMX_FW_BLOCKS=4 BITL_SEQ=0 CMX_FX_LAZY=1 CMX_ZVAR=132 CMX_Z3LR=1.6 CMX_SEMIN=2 CMX_WL_MIXGRAD=0.3 CMX_WL_TEXT=1 \
    OMP_NUM_THREADS=1 /usr/bin/time -v taskset -c 8 "$bin" -n ~/hutter_work/bed/censpruef_strom.bin ./aus > smoke.log 2>&1
  echo "=== $name rc=$? ==="
  grep -E "CMXCFG|CMX |CMX stop|Maximum resident|E[0-9]|error" smoke.log || true
}

run_500k "smoke_v10_v7ref" "$HOME/hutter_work/bin/cmix_p0_v7" 0
run_500k "smoke_v10_p0"    "$HOME/hutter_work/bin/cmix_p0_v10_prune" 0
run_500k "smoke_v10_p1"    "$HOME/hutter_work/bin/cmix_p0_v10_prune" 1
echo "BUILD_AND_SMOKE_V10_DONE"
