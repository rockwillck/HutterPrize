#!/usr/bin/env bash
set -euo pipefail
D="$HOME/hutter_work/runs/p0_e3_v6_40m"
mkdir -p "$D"
cd "$D"
cp -f ~/hutter_work/bed/.dict .dict
cp -f ~/hutter_work/bed/censpruef_vs3.bin .vs3
cp -f "/mnt/c/Users/William Choi-Kim/Desktop/Hutter/_work/rocm_qat/runs/full_e3_gentle_q25_hid25_400/step_400/full_e3_gentle_q25_hid25_400_s400.c6" weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5
rm -f out.cmix.tmp aus
export CMX_STOP_AT="40000554"
export CMX_AT="15282095,19432272,25000271,29999931,35000463,40000554"
export OMP_NUM_THREADS=1
C6_SZ=$(stat -c%s weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5)
echo "[p0_e3_v6_40m] core=6 bin=~/hutter_work/bin/cmix_p0_v3 c6_bytes=$C6_SZ (release defaults + FULL_E3_GENTLE s400 v6)" > run.log
/usr/bin/time -v taskset -c 6 ~/hutter_work/bin/cmix_p0_v3 -n ~/hutter_work/bed/censpruef_strom.bin ./aus >> run.log 2>&1 || true
echo "[p0_e3_v6_40m] FINISHED rc=$? $(date)" >> run.log
