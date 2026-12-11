#!/usr/bin/env bash
set -euo pipefail
D="$HOME/hutter_work/runs/smoke_v10_mlp16"
rm -rf "$D" && mkdir -p "$D" && cd "$D"
cp -f ~/hutter_work/bed/.dict .dict
cp -f ~/hutter_work/bed/censpruef_vs3.bin .vs3
cp -f "/mnt/c/Users/William Choi-Kim/Desktop/Hutter/_work/rocm_qat/runs/v9_smoke_mlp16/step_0/v9_smoke_mlp16_s0.c6" weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5
CMX_STOP_AT=500000 CMX_FXPRUNE=1 CMX_SEMKEY2=12 CMX_FW_BLOCKS=4 BITL_SEQ=0 CMX_FX_LAZY=1 CMX_ZVAR=132 CMX_Z3LR=1.6 CMX_SEMIN=2 CMX_WL_MIXGRAD=0.3 CMX_WL_TEXT=1 OMP_NUM_THREADS=1 \
  taskset -c 0 ~/hutter_work/bin/cmix_p0_v10_prune -n ~/hutter_work/bed/censpruef_strom.bin ./aus > smoke.log 2>&1
rc=$?
echo "MLP16_LOAD_RC=$rc"
grep -E "CMX |CMX stop|E[0-9]|error|abort|stop" smoke.log || tail -n 20 smoke.log
rm -rf "$D"
