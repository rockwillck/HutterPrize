#!/usr/bin/env bash
set -euo pipefail
CORE="${1:-4}"
mkdir -p ~/hutter_work/runs/v11_fw_art_35m
cd ~/hutter_work/runs/v11_fw_art_35m
cp -f ~/hutter_work/bed/.dict .dict
cp -f ~/hutter_work/bed/censpruef_vs3.bin .vs3
cp -f ~/hutter_work/src/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5 weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5
rm -f aus out.cmix.tmp

CMX_LOG_EVERY=0 \
CMX_AT=18930000,30000000,35000000 \
CMX_STOP_AT=35000000 \
CMX_SEMKEY2=12 CMX_SEMKEY2_USE=3 CMX_FX_LAZY=1 \
CMX_SEM_FLIP1=4 CMX_SEM_FLIP2=2 CMX_SEM_PRE1=256 CMX_SEM_PRE2=160 \
CMX_SEM_QP1=970 CMX_SEM_QP2=930 CMX_FW_BLOCKS=8 CMX_ZVAR=132 CMX_Z3LR=1.6 \
CMX_SEMIN=2 CMX_WL_MIXGRAD=0.3 CMX_WL_TEXT=1 \
BITL_SEQ=0 CMX_FW_ART=1 OMP_NUM_THREADS=1 \
/usr/bin/time -v taskset -c "${CORE}" ~/hutter_work/bin/cmix_p0_v11 -n ~/hutter_work/bed/censpruef_strom.bin ./aus > run.log 2>&1
echo "FWART_35M_DONE rc=$?"
grep -E "CMX |CMXMARK|CMX stop|CMXCFG|Elapsed|Maximum resident" run.log || true
