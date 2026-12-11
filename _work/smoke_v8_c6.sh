#!/usr/bin/env bash
set -euo pipefail
# Stop leftover p0_v7_e10 PID if still alive
for p in $(pgrep -f "p0_v7_e10_40m" || true); do kill -9 "$p" || true; done
ps -eo pid,psr,etime,rss,args | grep cmix_p0 | grep -v grep || true

SD="$HOME/hutter_work/runs/smoke_v8_c6_1m"
rm -rf "$SD" && mkdir -p "$SD"
cd "$SD"
cp -f ~/hutter_work/bed/.dict .dict
cp -f ~/hutter_work/bed/censpruef_vs3.bin .vs3
cp -f ~/hutter_work/final_weights/final_v8.c6 weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5
unset CMX_FXLS CMX_SEMKEYS || true
export CMX_STOP_AT="1000000"
export CMX_SEMKEY2=12
export CMX_FW_BLOCKS=8
export BITL_SEQ=0
export CMX_FX_LAZY=1
export CMX_ZVAR=132
export CMX_Z3LR=1.6
export CMX_SEMIN=2
export CMX_WL_MIXGRAD=0.3
export CMX_WL_TEXT=1
export OMP_NUM_THREADS=1

/usr/bin/time -v taskset -c 6 ~/hutter_work/bin/cmix_p0_v8 -n ~/hutter_work/bed/censpruef_strom.bin ./aus > smoke.log 2>&1
rc=$?
echo "SMOKE_V8_C6 exit=$rc"
grep -E "CMX |CMXCFG|CMXTEL|CMX stop|Maximum resident|E[0-9]|error" smoke.log || true
rm -rf "$SD"
