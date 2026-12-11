#!/usr/bin/env bash
set -euo pipefail
mkdir -p ~/hutter_work/bed_full/priors
cd ~/hutter_work/bed_full/priors
cp -f ~/hutter_work/src/dictionary/english.dic .dict
cp -f ~/hutter_work/bed/censpruef_vs3.bin .vs3
ln -sf /dev/null aus
/usr/bin/time -v taskset -c 6 env \
  NEIF_TF1_WEIGHTS=none \
  NEIF_TF1_SAVE_PRIORS="$(pwd)/ppmd-probs.float16" \
  NEIF_PPMD_ONLY_BYTES="$(pwd)/ppmd-bytes.uint8" \
  NEIF_PPMD_ONLY_QUELLE="$(pwd)/ppmd-quelle.u8" \
  OMP_NUM_THREADS=1 \
  ~/hutter_work/bin/cmix_priors -n ~/hutter_work/bed/censpruef_kanon.bin ./aus > ~/hutter_work/bed_full/priors.log 2>&1
