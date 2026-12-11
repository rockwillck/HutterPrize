#!/usr/bin/env bash
set -euo pipefail
D="$HOME/hutter_work/runs/p0_v7_e10_40m"
mkdir -p "$D"
cd "$D"
cp -f ~/hutter_work/bed/.dict .dict
cp -f ~/hutter_work/bed/censpruef_vs3.bin .vs3
cp -f "/mnt/c/Users/William Choi-Kim/Desktop/Hutter/_work/rocm_qat/runs/full_e10_sweet_q3_30_c1_500/step_500/full_e10_sweet_q3_30_c1_500_s500.c6" weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5
rm -f out.cmix.tmp aus
export CMX_STOP_AT="40000554"
export CMX_LOG_EVERY="5000000"
export CMX_AT="15282095,19432272,25000271,29999931,35000463,40000554"
export CMX_SEMKEY2=12
export CMX_FW_BLOCKS=4
export BITL_SEQ=0
export CMX_FX_LAZY=1
export OMP_NUM_THREADS=1
C5_SZ=$(stat -c%s weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5)
[ "$C5_SZ" -eq 3594243 ]
echo "[p0_v7_e10_40m] core=6 bin=~/hutter_work/bin/cmix_p0_v7 c5_bytes=$C5_SZ CMX_SEMKEY2=12 CMX_FW_BLOCKS=4 BITL_SEQ=0 CMX_FX_LAZY=1" > run.log
/usr/bin/time -v taskset -c 6 ~/hutter_work/bin/cmix_p0_v7 -n ~/hutter_work/bed/censpruef_strom.bin ./aus >> run.log 2>&1 || true
echo "[p0_v7_e10_40m] FINISHED rc=$? $(date)" >> run.log
