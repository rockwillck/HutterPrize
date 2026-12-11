#!/usr/bin/env bash
set -euo pipefail
D="$HOME/hutter_work/runs/bf1_40m_e"
mkdir -p "$D"
cd "$D"
cp -f ~/hutter_work/bed/.dict .dict
cp -f ~/hutter_work/bed/censpruef_vs3.bin .vs3
cp -f "/mnt/c/Users/William Choi-Kim/Desktop/Hutter/_work/rocm_qat/runs/bf1_active_c1_240/step_160/bf1_active_c1_240_s160.c5" weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5
rm -f out.cmix.tmp aus
export CMX_STOP_AT="40000554"
export CMX_AT="15282095,19432272,25000271,29999931,35000463,40000554"
export OMP_NUM_THREADS=1
C5_SZ=$(stat -c%s weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5)
echo "[bf1_40m_e] core=0 bin=~/hutter_work/bin/cmix_dyn_e c5_bytes=$C5_SZ stop=$CMX_STOP_AT at=$CMX_AT" > run.log
/usr/bin/time -v taskset -c 0 ~/hutter_work/bin/cmix_dyn_e -n ~/hutter_work/bed/censpruef_strom.bin ./aus >> run.log 2>&1 || true
echo "[bf1_40m_e] FINISHED rc=$? $(date)" >> run.log
