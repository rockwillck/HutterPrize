#!/usr/bin/env bash
set -euo pipefail
CORE="${1:-0}"
mkdir -p ~/hutter_work/runs/v12_s1200_c6_35m
cd ~/hutter_work/runs/v12_s1200_c6_35m
cp -f ~/hutter_work/bed/.dict .dict
cp -f ~/hutter_work/bed/censpruef_vs3.bin .vs3
cp -f "/mnt/c/Users/William Choi-Kim/Desktop/Hutter/_work/rocm_qat/runs/v12_q3_55_cont_lr5e5/step_1200/v12_q3_55_cont_lr5e5_s1200.c6" weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5
ls -l weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5

rm -f slice500k.bin slice500k.cmx slice500k.dec slice500k.dec.cmix.temp rt500k_enc.log rt500k_dec.log aus out.cmix.tmp
head -c 500000 ~/hutter_work/bed/censpruef_strom.bin > slice500k.bin

OMP_NUM_THREADS=1 \
taskset -c "${CORE}" ~/hutter_work/bin/cmix_p0_v8g -n slice500k.bin slice500k.cmx > rt500k_enc.log 2>&1

OMP_NUM_THREADS=1 \
taskset -c "${CORE}" ~/hutter_work/bin/cmix_p0_v8g -d slice500k.cmx slice500k.dec > rt500k_dec.log 2>&1 || true

test -s slice500k.dec.cmix.temp
cmp slice500k.bin slice500k.dec.cmix.temp
echo "RT_500K_CMP_OK $(wc -c < slice500k.cmx)"
rm -f slice500k.bin slice500k.cmx slice500k.dec slice500k.dec.cmix.temp aus out.cmix.tmp

CMX_LOG_EVERY=0 \
CMX_AT=18930000,30000000,35000000 \
CMX_STOP_AT=35000000 \
CMX_SEMKEY2=12 CMX_SEMKEY2_USE=3 CMX_FX_LAZY=1 \
CMX_SEM_FLIP1=4 CMX_SEM_FLIP2=2 CMX_SEM_PRE1=256 CMX_SEM_PRE2=160 \
CMX_SEM_QP1=970 CMX_SEM_QP2=930 CMX_FW_BLOCKS=8 CMX_ZVAR=132 CMX_Z3LR=1.6 \
CMX_SEMIN=2 CMX_WL_MIXGRAD=0.3 CMX_WL_TEXT=1 \
BITL_SEQ=0 OMP_NUM_THREADS=1 \
/usr/bin/time -v taskset -c "${CORE}" ~/hutter_work/bin/cmix_p0_v8g -n ~/hutter_work/bed/censpruef_strom.bin ./aus > run.log 2>&1
echo "S1200_C6_35M_DONE rc=$?"
grep -E "CMX |CMXMARK|CMX stop|CMXCFG|Elapsed|Maximum resident" run.log || true
