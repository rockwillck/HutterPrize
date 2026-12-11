#!/usr/bin/env bash
set -euo pipefail
BED=~/hutter_work/bed/censpruef_kanon.bin
BIN=~/hutter_work/bin/cmix_base

setup_dir() {
  local d=~/hutter_work/runs/$1
  rm -rf "$d" && mkdir -p "$d"
  cp ~/hutter_work/bed/.dict "$d/.dict"
  cp ~/hutter_work/bed/censpruef_vs3.bin "$d/.vs3"
  ln -sf ~/hutter_work/src/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5 "$d/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5"
}

launch() {
  local name=$1 core=$2
  shift 2
  setup_dir "$name"
  (
    cd ~/hutter_work/runs/"$name"
    env CMX_LOG_EVERY=2000000 CMX_AT=4000000,13020000,20000000 CMX_STOP_AT=20000000 "$@" \
      /usr/bin/time -v taskset -c "$core" "$BIN" -n "$BED" out.bin > run.log 2>&1
  ) &
}

launch base   0 CMX_BYTECOST=1
launch bitl0  2 BITL_SEQ=0
launch fxlazy 4 CMX_FX_LAZY=1
launch fw4    6 CMX_FW_BLOCKS=4
wait
for name in base bitl0 fxlazy fw4; do
  echo "=== $name ==="
  grep -E "^CMX(CFG|MARK| stop| [0-9])|Elapsed|Maximum resident" ~/hutter_work/runs/$name/run.log || true
done
