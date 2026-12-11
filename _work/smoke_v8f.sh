#!/usr/bin/env bash
set -euo pipefail
SD="$HOME/hutter_work/runs/smoke_p0_v8f"
rm -rf "$SD" && mkdir -p "$SD"
cd "$SD"
cp -f ~/hutter_work/bed/.dict .dict
cp -f ~/hutter_work/bed/censpruef_vs3.bin .vs3
cp -f ~/hutter_work/src/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5 weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5

unset CMX_FXLS CMX_MIXSKIP_TEXT CMX_MIXSKIP_L0 CMX_MIXSKIP_L1 CMX_SEMKEYS CMX_SEM_SP2 CMX_ADEPTH_MODE CMX_ADEPTH_TAU_CODE || true
export CMX_STOP_AT=500000
export CMX_SEMKEY2=12
export CMX_FW_BLOCKS=10
export CMX_ADEPTH_TAU=5.2
export CMX_SEM_QP1=960
export CMX_SEM_QP2=920
export BITL_SEQ=0
export CMX_FX_LAZY=1
export CMX_ZVAR=132
export CMX_Z3LR=1.6
export CMX_SEMIN=2
export CMX_WL_MIXGRAD=0.3
export CMX_WL_TEXT=1
export OMP_NUM_THREADS=1

/usr/bin/time -v taskset -c 0 ~/hutter_work/bin/cmix_p0_v8d -n ~/hutter_work/bed/censpruef_strom.bin ./aus > smoke.log 2>&1
rc=$?
echo "SMOKE exit=$rc"
grep -E "CMX |CMXTEL|CMXCFG|CMX stop|Maximum resident|E[0-9]|error" smoke.log || true
rm -rf "$SD"
