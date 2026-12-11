#!/usr/bin/env bash
set -euo pipefail
# Solo uncontended speed + compression check on Core 0 (zero other cmix processes running!)
# Compares ~/hutter_work/bin/cmix_p0 (base) vs candidate binary over censpruef_strom.bin up to 25,000,271 B
# Specifically compares article-segment speed (19,432,272 -> 25,000,271) and total speed + peak RSS.

CAND_NAME="${1:?usage: run_solo_speed_check.sh <name> <bin_path> <fw_blocks>}"
CAND_BIN="${2:?}"
FW_BLOCKS="${3:?}"

run_one() {
  local label="$1" bin="$2" mode="$3"
  local d="$HOME/hutter_work/runs/solo_${label}"
  rm -rf "$d" && mkdir -p "$d"
  cd "$d"
  cp -f ~/hutter_work/bed/.dict .dict
  cp -f ~/hutter_work/bed/censpruef_vs3.bin .vs3
  cp -f ~/hutter_work/src/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5 weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5
  export CMX_STOP_AT="25000271"
  export CMX_AT="15282095,19432272,25000271"
  export OMP_NUM_THREADS=1
  if [[ "$mode" == "v8" ]]; then
    export CMX_SEMKEY2=12
    export CMX_FW_BLOCKS="$FW_BLOCKS"
    export BITL_SEQ=0
    export CMX_FX_LAZY=1
    export CMX_ZVAR=132
    export CMX_Z3LR=1.6
    export CMX_SEMIN=2
    export CMX_WL_MIXGRAD=0.3
    export CMX_WL_TEXT=1
  else
    unset CMX_SEMKEY2 CMX_FW_BLOCKS BITL_SEQ CMX_FX_LAZY CMX_ZVAR CMX_Z3LR CMX_SEMIN CMX_WL_MIXGRAD CMX_WL_TEXT CMX_FXLS || true
  fi
  echo "[$label] bin=$bin mode=$mode fw=$FW_BLOCKS start=$(date)" > run.log
  /usr/bin/time -v taskset -c 0 "$bin" -n ~/hutter_work/bed/censpruef_strom.bin ./aus >> run.log 2>&1 || true
  grep -E "CMX |CMXMARK|CMX stop|Maximum resident" run.log || true
}

run_one "base_25m" "$HOME/hutter_work/bin/cmix_p0" "base"
run_one "$CAND_NAME" "$CAND_BIN" "v8"
