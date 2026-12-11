#!/usr/bin/env bash
set -euo pipefail
D="$HOME/hutter_work/runs/v10_fxprune1_40m"
rm -rf "$D" && mkdir -p "$D"
cd "$D"
cp -f ~/hutter_work/bed/.dict .dict
cp -f ~/hutter_work/bed/censpruef_vs3.bin .vs3
cp -f ~/hutter_work/src/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5 weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5
rm -f out.cmix.tmp aus
export CMX_STOP_AT="40000554"
export CMX_LOG_EVERY="5000000"
export CMX_AT="15282095,19432272,25000271,29999931,35000463,40000554"
export CMX_FXPRUNE=1
export CMX_SEMKEY2=12
export CMX_FW_BLOCKS=4
export BITL_SEQ=0
export CMX_FX_LAZY=1
export CMX_ZVAR=132
export CMX_Z3LR=1.6
export CMX_SEMIN=2
export CMX_WL_MIXGRAD=0.3
export CMX_WL_TEXT=1
export OMP_NUM_THREADS=1
C5_SZ=$(stat -c%s weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5)
echo "[v10_fxprune1_40m] core=0 bin=~/hutter_work/bin/cmix_p0_v10_prune c5_bytes=$C5_SZ CMX_FXPRUNE=1 + v7_knobs start=$(date)" > run.log
/usr/bin/time -v taskset -c 0 ~/hutter_work/bin/cmix_p0_v10_prune -n ~/hutter_work/bed/censpruef_strom.bin ./aus >> run.log 2>&1 || true
echo "[v10_fxprune1_40m] FINISHED rc=$? $(date)" >> run.log
rm -f ppm.page aus
grep -E "CMX |CMXMARK|CMX stop|Maximum resident|FINISHED|E[0-9]" run.log || true
