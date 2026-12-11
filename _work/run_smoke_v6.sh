#!/usr/bin/env bash
set -euo pipefail

run_one() {
  local tag="$1"
  local bin="$2"
  local wpath="$3"
  local sd="$HOME/hutter_work/runs/smoke_v6_${tag}"
  mkdir -p "$sd"
  cd "$sd"
  cp -f ~/hutter_work/bed/.dict .dict
  cp -f ~/hutter_work/bed/censpruef_vs3.bin .vs3
  cp -f "$wpath" weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5
  rm -f out.cmix.tmp aus
  CMX_STOP_AT=500000 BITL_SEQ=1024 OMP_NUM_THREADS=1 \
    taskset -c 8 "$bin" -n ~/hutter_work/bed/censpruef_strom.bin ./aus > run.log 2>&1
  echo "exit=$?"
  grep -E "CMX |CMX stop|CMX_BITL|CMX_FW|E[0-9]|error" run.log || true
  rm -rf "$sd"
}

echo "=== (a0) p0 baseline binary + shipped v5 ==="
run_one base_p0 "$HOME/hutter_work/bin/cmix_p0" "$HOME/hutter_work/src/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5"

echo "=== (a1) p0_v3 binary + shipped v5 ==="
run_one base_v3 "$HOME/hutter_work/bin/cmix_p0_v3" "$HOME/hutter_work/src/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5"

echo "=== (b) p0_v3 binary + E4_s200 v5 ==="
run_one e4_v5 "$HOME/hutter_work/bin/cmix_p0_v3" "/mnt/c/Users/William Choi-Kim/Desktop/Hutter/_work/rocm_qat/runs/full_e4_gentle_q40_hid25_400/step_200/full_e4_gentle_q40_hid25_400_s200.c5"

echo "=== (c) p0_v3 binary + E4_s200 v6 ==="
run_one e4_v6 "$HOME/hutter_work/bin/cmix_p0_v3" "/mnt/c/Users/William Choi-Kim/Desktop/Hutter/_work/rocm_qat/runs/full_e4_gentle_q40_hid25_400/step_200/full_e4_s200_v6.c6"
echo "SMOKE_V6_ALL_DONE"
