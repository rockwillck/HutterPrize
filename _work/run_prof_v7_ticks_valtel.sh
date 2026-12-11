#!/usr/bin/env bash
set -euo pipefail
SD="$HOME/hutter_work/runs/prof_v7_ticks20m"
rm -rf "$SD" && mkdir -p "$SD"
cd "$SD"
cp -f ~/hutter_work/bed/.dict .dict
cp -f ~/hutter_work/bed/censpruef_vs3.bin .vs3
cp -f ~/hutter_work/src/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5 weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5
CMX_STOP_AT=20000000 CMX_CM_TICKS=2 CMX_VALTEL=64 CMX_SEMKEY2=12 CMX_FW_BLOCKS=4 BITL_SEQ=0 CMX_FX_LAZY=1 \
  CMX_ZVAR=132 CMX_Z3LR=1.6 CMX_SEMIN=2 CMX_WL_MIXGRAD=0.3 CMX_WL_TEXT=1 OMP_NUM_THREADS=1 \
  /usr/bin/time -v taskset -c 4 ~/hutter_work/bin/cmix_p0_v7 -n ~/hutter_work/bed/censpruef_strom.bin ./aus > ticks20m.log 2>&1
echo "TICKS20M_DONE rc=$?"
tail -n 60 ticks20m.log
