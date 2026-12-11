#!/usr/bin/env bash
set -euo pipefail
D="$HOME/hutter_work/runs/p0_v5_3cache_40m"
mkdir -p "$D"
cd "$D"
cp -f ~/hutter_work/bed/.dict .dict
cp -f ~/hutter_work/bed/censpruef_vs3.bin .vs3
cp -f ~/hutter_work/src/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5 weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5
rm -f out.cmix.tmp aus
export CMX_STOP_AT="40000554"
export CMX_AT="15282095,19432272,25000271,29999931,35000463,40000554"
export CMX_SEMKEYS="R,12"
export BITL_SEQ=0
export CMX_FX_LAZY=1
export OMP_NUM_THREADS=1
C5_SZ=$(stat -c%s weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5)
echo "[p0_v5_3cache_40m] core=2 bin=~/hutter_work/bin/cmix_p0_v5 c5_bytes=$C5_SZ CMX_SEMKEYS=R,12 BITL_SEQ=0 CMX_FX_LAZY=1 (kB=17, kNLog=23, kM=15, kPre=192, ATTN_WIN=2048)" > run.log
/usr/bin/time -v taskset -c 2 ~/hutter_work/bin/cmix_p0_v5 -n ~/hutter_work/bed/censpruef_strom.bin ./aus >> run.log 2>&1 || true
echo "[p0_v5_3cache_40m] FINISHED rc=$? $(date)" >> run.log
