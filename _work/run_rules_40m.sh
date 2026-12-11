#!/usr/bin/env bash
set -euo pipefail
mkdir -p ~/hutter_work/runs/base_40m ~/hutter_work/runs/rules_40m

cat > ~/hutter_work/runs/run_rarm.sh <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
NAME="$1"
CORE="$2"
BIN="$3"
STROM="$4"
AT="$5"
STOP="$6"
D="$HOME/hutter_work/runs/$NAME"
mkdir -p "$D"
cd "$D"
cp -f ~/hutter_work/bed/.dict .dict
cp -f ~/hutter_work/bed/censpruef_vs3.bin .vs3
cp -f ~/hutter_work/src/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5 weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5
rm -f out.cmix.tmp aus
export CMX_STOP_AT="$STOP"
export CMX_AT="$AT"
export OMP_NUM_THREADS=1
echo "[$NAME] core=$CORE bin=$BIN stop=$STOP at=$AT" > run.log
/usr/bin/time -v taskset -c "$CORE" "$BIN" -n "$STROM" ./aus >> run.log 2>&1 || true
echo "[$NAME] FINISHED rc=$? $(date)" >> run.log
EOF
chmod +x ~/hutter_work/runs/run_rarm.sh

bash ~/hutter_work/runs/run_rarm.sh base_40m 12 ~/hutter_work/bin/cmix_base ~/hutter_work/bed/censpruef_strom.bin "15282095,19432272,25000271,29999931,35000463,40000554" 40000554 &
p1=$!
bash ~/hutter_work/runs/run_rarm.sh rules_40m 14 ~/hutter_work/bin/cmix_rules ~/hutter_work/bed_rules/strom_r12.bin "15282095,19432272,24985023,29958500,34937080,39889876" 39889876 &
p2=$!
wait $p1 $p2
for d in base_40m rules_40m; do
  echo "=== $d ==="
  grep -E "CMX |CMXMARK|STOP|Elapsed|Maximum resident|FINISHED" ~/hutter_work/runs/$d/run.log || true
done
