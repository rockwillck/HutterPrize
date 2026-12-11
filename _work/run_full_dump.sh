#!/usr/bin/env bash
set -euo pipefail
mkdir -p ~/hutter_work/bed_full/dump
cd ~/hutter_work/bed_full/dump
cp -f ~/hutter_work/src/dictionary/english.dic .dict
cp -f ~/hutter_work/bed/censpruef_vs3.bin .vs3
ln -sf /dev/null aus
/usr/bin/time -v taskset -c 4 env \
  NEIF_TF1_WEIGHTS=none \
  NEIF_TF1_PAKET_DUMP=./ \
  NEIF_TF1_GATE_DUMP="$(pwd)/zonenmaske.u8" \
  NEIF_TF1_MATCH_DUMP=./ \
  NEIF_TF1_SAVE_PRIORS=/dev/null \
  OMP_NUM_THREADS=1 \
  ~/hutter_work/bin/cmix_dump -n ~/hutter_work/bed/censpruef_kanon.bin ./aus > ~/hutter_work/bed_full/dump.log 2>&1
