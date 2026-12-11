#!/usr/bin/env bash
set -euo pipefail
STROM=~/hutter_work/bed/censpruef_strom.bin
ORIG_C5=~/hutter_work/src/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5
PRUNE15_C5="/mnt/c/Users/William Choi-Kim/Desktop/Hutter/_work/prune15.c5"

setup_dir() {
  local name=$1 c5=$2
  local d=~/hutter_work/runs/$name
  rm -rf "$d" && mkdir -p "$d"
  cp ~/hutter_work/bed/.dict "$d/.dict"
  cp ~/hutter_work/bed/censpruef_vs3.bin "$d/.vs3"
  cp "$c5" "$d/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5"
}

launch() {
  local name=$1 core=$2 bin=$3 c5=$4
  shift 4
  setup_dir "$name" "$c5"
  (
    cd ~/hutter_work/runs/"$name"
    env CMX_LOG_EVERY=2500000 CMX_AT=8197915,17478690,22000000,26000000,30000000 CMX_STOP_AT=30000000 "$@" \
      /usr/bin/time -v taskset -c "$core" "$bin" -n "$STROM" out.bin > run.log 2>&1
  ) &
}

launch base_30m     0 ~/hutter_work/bin/cmix_base "$ORIG_C5"
launch prune15_30m  2 ~/hutter_work/bin/cmix_prune "$PRUNE15_C5"
launch fw4_lazy_30m 4 ~/hutter_work/bin/cmix_base "$ORIG_C5"     CMX_FW_BLOCKS=4 CMX_FX_LAZY=1 BITL_SEQ=0
launch l12_30m      6 ~/hutter_work/bin/cmix_l12  "$ORIG_C5"     CMX_FX_LAZY=1 BITL_SEQ=0
wait
for name in base_30m prune15_30m fw4_lazy_30m l12_30m; do
  echo "=== $name ==="
  grep -E "^CMX(CFG|MARK| stop| [0-9])|Elapsed|Maximum resident|Exit status" ~/hutter_work/runs/$name/run.log || true
done
