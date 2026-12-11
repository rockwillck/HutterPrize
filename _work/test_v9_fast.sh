#!/usr/bin/env bash
set -euo pipefail
cd ~/hutter_work/build_p0_v9
make CC=clang++-18 prof_use -j8 > ~/hutter_work/bin/build_p0_v9_fast.log 2>&1 || {
  echo "BUILD FAILED:"
  tail -n 30 ~/hutter_work/bin/build_p0_v9_fast.log
  exit 1
}
cp -f cmix ~/hutter_work/bin/cmix_p0_v9_fast
chmod +x ~/hutter_work/bin/cmix_p0_v9_fast

for tag in v7 v9_fast; do
  SD="$HOME/hutter_work/runs/smoke_${tag}"
  rm -rf "$SD" && mkdir -p "$SD"
  cd "$SD"
  cp -f ~/hutter_work/bed/.dict .dict
  cp -f ~/hutter_work/bed/censpruef_vs3.bin .vs3
  cp -f ~/hutter_work/src/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5 weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5
  BIN="$HOME/hutter_work/bin/cmix_p0_${tag}"
  CMX_STOP_AT=500000 CMX_SEMKEY2=12 CMX_FW_BLOCKS=4 BITL_SEQ=0 CMX_FX_LAZY=1 \
    CMX_ZVAR=132 CMX_Z3LR=1.6 CMX_SEMIN=2 CMX_WL_MIXGRAD=0.3 CMX_WL_TEXT=1 OMP_NUM_THREADS=1 \
    /usr/bin/time -v taskset -c 8 "$BIN" -n ~/hutter_work/bed/censpruef_strom.bin ./aus > smoke.log 2>&1
  echo "=== $tag ==="
  grep -E "CMX |CMX stop|Elapsed|Maximum resident" smoke.log || true
done
cmp ~/hutter_work/runs/smoke_v7/aus ~/hutter_work/runs/smoke_v9_fast/aus && echo "CMP_500K_EXACT_0B_DIFF"
