#!/usr/bin/env bash
set -euo pipefail
# Phase 3: Solo uncontended full enwik9 trace dump with final_v8.c6 and locked v8i engine
# Usage: run_full_trace_v8.sh <trace_bin> <c6_path> <fw_blocks>

TRACE_BIN="${1:-$HOME/hutter_work/bin/cmix_trace_v8}"
C6_PATH="${2:-$HOME/hutter_work/final_weights/final_v8.c6}"
FW_BLOCKS="${3:-8}"

D="$HOME/hutter_work/trace_v8"
rm -rf "$D" && mkdir -p "$D"
cd "$D"
cp -f ~/hutter_work/bed/.dict .dict
cp -f ~/hutter_work/bed/censpruef_vs3.bin .vs3
cp -f "$C6_PATH" weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5

unset CMX_STOP_AT CMX_FXLS CMX_MIXSKIP_TEXT CMX_MIXSKIP_L0 CMX_MIXSKIP_L1 CMX_SEMKEYS CMX_SEM_SP2 CMX_ADEPTH_TAU CMX_ADEPTH_MODE CMX_ADEPTH_TAU_CODE || true
export CMX_LOG_EVERY="25000000"
export CMX_SEMKEY2=12
export CMX_FW_BLOCKS="$FW_BLOCKS"
export BITL_SEQ=0
export CMX_FX_LAZY=1
export CMX_SEM_FLIP1=4
export CMX_SEM_PRE1=256
export CMX_SEM_QP1=970
export CMX_SEM_FLIP2=2
export CMX_SEM_PRE2=160
export CMX_SEM_QP2=930
export CMX_ZVAR=132
export CMX_Z3LR=1.6
export CMX_SEMIN=2
export CMX_WL_MIXGRAD=0.3
export CMX_WL_TEXT=1
export CMIX_BITL_TRACE="$D/spur.bin"
export CMIX_BITL_TRACE_AUX="$D/kanal.bin"
export CMIX_BITL_TRACE_AUX_PROJ=32
export OMP_NUM_THREADS=1

echo "[trace_v8] start=$(date) bin=$TRACE_BIN c6=$(stat -c%s weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5) fw=$FW_BLOCKS flip=4/2 pre=256/160 qp=970/930" > trace.log
/usr/bin/time -v taskset -c 0 "$TRACE_BIN" -n ~/hutter_work/bed/censpruef_strom.bin ./aus >> trace.log 2>&1
rc=$?
echo "[trace_v8] DONE rc=$rc $(date)" >> trace.log
grep -E "BITL_MARK|CMX |CMXMARK|CMXCFG|Maximum resident|aus" trace.log || true
ls -lh "$D"
exit $rc
