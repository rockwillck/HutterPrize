#!/usr/bin/env bash
set -euo pipefail
mkdir -p /tmp/c2_meta_audit
cd /tmp/c2_meta_audit
cp -f ~/hutter_work/bed/.dict .dict
cp -f ~/hutter_work/bed/censpruef_vs3.bin .vs3
cp -f ~/hutter_work/src/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5 weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5
rm -f aus.v8i aus.base out.cmix.tmp

echo "=== Running v8i (-n censpruef_strom.bin) to 13023920 ==="
CMX_LOG_EVERY=0 \
CMX_AT=3740000,13023920 \
CMX_STOP_AT=13023920 \
CMX_SEM_FLIP1=4 CMX_SEM_FLIP2=2 CMX_SEM_PRE1=256 CMX_SEM_PRE2=160 \
CMX_SEM_QP1=970 CMX_SEM_QP2=930 CMX_FW_BLOCKS=8 CMX_ZVAR=132 CMX_Z3LR=1.6 \
CMX_SEMIN=2 CMX_WL_MIXGRAD=0.3 CMX_WL_TEXT=1 CMX_SEMKEYS=R,12 CMX_SEMKEY2_USE=3 \
BITL_SEQ=0 OMP_NUM_THREADS=1 \
/usr/bin/time -v taskset -c 2 /home/william_choi-kim/hutter_work/bin/cmix_p0_v8g -n /home/william_choi-kim/hutter_work/bed/censpruef_strom.bin ./aus.v8i > v8i_meta.log 2>&1
grep -E "CMX |CMXMARK|CMX stop|Elapsed|Maximum resident" v8i_meta.log || true

echo "=== Running baseline (-n censpruef_strom.bin) to 13023920 ==="
CMX_LOG_EVERY=0 \
CMX_AT=3740000,13023920 \
CMX_STOP_AT=13023920 \
OMP_NUM_THREADS=1 \
/usr/bin/time -v taskset -c 2 /home/william_choi-kim/hutter_work/bin/cmix_p0_v8g -n /home/william_choi-kim/hutter_work/bed/censpruef_strom.bin ./aus.base > base_meta.log 2>&1
grep -E "CMX |CMXMARK|CMX stop|Elapsed|Maximum resident" base_meta.log || true
