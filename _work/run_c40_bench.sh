#!/usr/bin/env bash
set -euo pipefail
mkdir -p ~/hutter_work/bed_c40/dump ~/hutter_work/bed_c40/priors
python3 - <<'PY'
import os
bed = os.path.expanduser("~/hutter_work/bed")
c40 = os.path.expanduser("~/hutter_work/bed_c40")
with open(bed + "/censpruef_kanon.bin", "rb") as f:
    data = f.read(40000000)
for anc in (b"  </page>\n", b"  \x4c\x2f\xdf\x98\x4e\x0a"):
    pos = data.rfind(anc)
    if pos > 0:
        cut = pos + len(anc)
        print("Found anchor", anc, "cut =", cut)
        with open(c40 + "/c40.bin", "wb") as out:
            out.write(data[:cut])
        break
else:
    raise SystemExit("No page anchor found in first 40MB of censpruef_kanon.bin")
PY
cp -f ~/hutter_work/bed/.dict ~/hutter_work/bed_c40/dump/.dict
cp -f ~/hutter_work/bed/censpruef_vs3.bin ~/hutter_work/bed_c40/dump/.vs3
ln -sf /dev/null ~/hutter_work/bed_c40/dump/aus
cp -f ~/hutter_work/bed/.dict ~/hutter_work/bed_c40/priors/.dict
cp -f ~/hutter_work/bed/censpruef_vs3.bin ~/hutter_work/bed_c40/priors/.vs3
ln -sf /dev/null ~/hutter_work/bed_c40/priors/aus
( cd ~/hutter_work/bed_c40/dump && NEIF_TF1_WEIGHTS=none NEIF_TF1_PAKET_DUMP=./ NEIF_TF1_GATE_DUMP="$PWD/zonenmaske.u8" NEIF_TF1_MATCH_DUMP=./ NEIF_TF1_SAVE_PRIORS=/dev/null OMP_NUM_THREADS=1 /usr/bin/time -v taskset -c 8 ~/hutter_work/bin/cmix_dump -n ../c40.bin ./aus ) > ~/hutter_work/bed_c40/dump.log 2>&1 &
p1=$!
( cd ~/hutter_work/bed_c40/priors && NEIF_TF1_WEIGHTS=none NEIF_TF1_SAVE_PRIORS="$PWD/ppmd-probs.float16" NEIF_PPMD_ONLY_BYTES="$PWD/ppmd-bytes.uint8" NEIF_PPMD_ONLY_QUELLE="$PWD/ppmd-quelle.u8" OMP_NUM_THREADS=1 /usr/bin/time -v taskset -c 10 ~/hutter_work/bin/cmix_priors -n ../c40.bin ./aus ) > ~/hutter_work/bed_c40/priors.log 2>&1 &
p2=$!
wait $p1
rc1=$?
wait $p2
rc2=$?
echo "DONE rc1=$rc1 rc2=$rc2"
tail -n 25 ~/hutter_work/bed_c40/dump.log
echo "---"
tail -n 25 ~/hutter_work/bed_c40/priors.log
