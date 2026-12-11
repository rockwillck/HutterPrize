#!/usr/bin/env bash
set -euo pipefail
python3 - <<'PY'
p = '/mnt/c/Users/William Choi-Kim/Desktop/Hutter/_work/patch_v11.py'
exec(compile(open(p).read(), p, 'exec'))
PY

cd ~/hutter_work/build_p0_v11
make CC=clang++-18 prof_use -j4 > ~/hutter_work/bin/build_p0_v11.log 2>&1 || {
  echo "BUILD FAILED:"
  tail -n 40 ~/hutter_work/bin/build_p0_v11.log
  exit 1
}
cp -f cmix ~/hutter_work/bin/cmix_p0_v11
chmod +x ~/hutter_work/bin/cmix_p0_v11
ls -lh ~/hutter_work/bin/cmix_p0_v11

echo "=== Running 500K 0 B parity test vs cmix_p0_v8g ==="
rm -rf /tmp/parity_v11_v8g /tmp/parity_v11_v11
mkdir -p /tmp/parity_v11_v8g /tmp/parity_v11_v11
for d in /tmp/parity_v11_v8g /tmp/parity_v11_v11; do
  cp -f ~/hutter_work/bed/.dict "$d/.dict"
  cp -f ~/hutter_work/bed/censpruef_vs3.bin "$d/.vs3"
  cp -f ~/hutter_work/src/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5 "$d/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5"
done

(cd /tmp/parity_v11_v8g && CMX_LOG_EVERY=0 CMX_STOP_AT=500000 CMX_SEM_FLIP1=4 CMX_SEM_FLIP2=2 CMX_SEM_PRE1=256 CMX_SEM_PRE2=160 CMX_SEM_QP1=970 CMX_SEM_QP2=930 CMX_FW_BLOCKS=8 CMX_ZVAR=132 CMX_Z3LR=1.6 CMX_SEMIN=2 CMX_WL_MIXGRAD=0.3 CMX_WL_TEXT=1 CMX_SEMKEYS=R,12 CMX_SEMKEY2_USE=3 BITL_SEQ=0 OMP_NUM_THREADS=1 ~/hutter_work/bin/cmix_p0_v8g -n ~/hutter_work/bed/censpruef_strom.bin ./aus > run.log 2>&1)
(cd /tmp/parity_v11_v11 && CMX_LOG_EVERY=0 CMX_STOP_AT=500000 CMX_SEM_FLIP1=4 CMX_SEM_FLIP2=2 CMX_SEM_PRE1=256 CMX_SEM_PRE2=160 CMX_SEM_QP1=970 CMX_SEM_QP2=930 CMX_FW_BLOCKS=8 CMX_ZVAR=132 CMX_Z3LR=1.6 CMX_SEMIN=2 CMX_WL_MIXGRAD=0.3 CMX_WL_TEXT=1 CMX_SEMKEYS=R,12 CMX_SEMKEY2_USE=3 BITL_SEQ=0 OMP_NUM_THREADS=1 ~/hutter_work/bin/cmix_p0_v11 -n ~/hutter_work/bed/censpruef_strom.bin ./aus > run.log 2>&1)

echo "--- v8g 500K ---"
grep -E "CMX |CMX stop|CMXCFG" /tmp/parity_v11_v8g/run.log || true
echo "--- v11 500K (all v11 knobs off) ---"
grep -E "CMX |CMX stop|CMXCFG" /tmp/parity_v11_v11/run.log || true
cmp /tmp/parity_v11_v8g/aus /tmp/parity_v11_v11/aus && echo "PARITY_500K_EXACT_0B_DIFF"
