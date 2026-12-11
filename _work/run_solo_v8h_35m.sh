#!/usr/bin/env bash
set -euo pipefail
# Solo uncontended Core-0 timing & compression check for v8h (cmix_p0_v8g) up to 35,000,463 B
D="$HOME/hutter_work/runs/solo_v8h_35m"
rm -rf "$D" && mkdir -p "$D"
cd "$D"
cp -f ~/hutter_work/bed/.dict .dict
cp -f ~/hutter_work/bed/censpruef_vs3.bin .vs3
cp -f ~/hutter_work/src/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5 weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5

unset CMX_FXLS CMX_MIXSKIP_TEXT CMX_MIXSKIP_L0 CMX_MIXSKIP_L1 CMX_SEMKEYS CMX_SEM_SP2 CMX_ADEPTH_TAU CMX_ADEPTH_MODE CMX_ADEPTH_TAU_CODE || true
export CMX_STOP_AT="35000463"
export CMX_LOG_EVERY="5000000"
export CMX_AT="15282095,19432272,25000271,29999931,35000463"
export CMX_SEMKEY2=12
export CMX_FW_BLOCKS=12
export BITL_SEQ=0
export CMX_FX_LAZY=1
export CMX_SEM_FLIP1=4
export CMX_SEM_PRE1=224
export CMX_SEM_QP1=970
export CMX_SEM_FLIP2=2
export CMX_SEM_PRE2=160
export CMX_SEM_QP2=930
export CMX_ZVAR=132
export CMX_Z3LR=1.6
export CMX_SEMIN=2
export CMX_WL_MIXGRAD=0.3
export CMX_WL_TEXT=1
export OMP_NUM_THREADS=1

echo "[solo_v8h_35m] core=0 bin=~/hutter_work/bin/cmix_p0_v8g kL=12 kB=17 kM=31 kPf=2 flip=4/2 pre=224/160 qp=970/930 fw=12 fxls=0 tau=7.0 start=$(date)" > run.log
/usr/bin/time -v taskset -c 0 ~/hutter_work/bin/cmix_p0_v8g -n ~/hutter_work/bed/censpruef_strom.bin ./aus >> run.log 2>&1
rc=$?
echo "[solo_v8h_35m] FINISHED rc=$rc $(date)" >> run.log
rm -f ppm.page aus
grep -E "CMX |CMXMARK|CMXCFG|CMX stop|Maximum resident|FINISHED" run.log || true
