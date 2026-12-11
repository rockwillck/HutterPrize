#!/usr/bin/env bash
set -euo pipefail
HERE=~/hutter_work/src_up/training/tf/2_package
DD=~/hutter_work/bed_c40/dump
DP=~/hutter_work/bed_c40/priors
PKG=~/hutter_work/pkg_c40
W=~/hutter_work/pkg_c40_work
BK=~/hutter_work/bed/censpruef_strom.bin
mkdir -p "$PKG" "$W"
export VOCAB_BITMAP="$HERE/vocab-bitmap.u8"

NR=$(stat -c%s "$DD/zonenmaske.u8")
KOD="$W/coder_prefix.bin"
head -c $(( NR - 6 )) "$BK" > "$KOD"

python3 "$HERE/zone_cut.py" cut "$DD/zonenmaske.u8" > "$W/cut.txt"
TS=$(tail -1 "$W/cut.txt")
NTOK=$(( NR - TS ))
python3 "$HERE/zone_cut.py" gate "$DD/zonenmaske.u8" "$TS" "$W/gate_cut.u8"
SKIP=$(python3 "$HERE/zone_cut.py" skip "$DD/paket-zeilen.bin" "$TS")
echo "C40: NR=$NR TS=$TS NTOK=$NTOK SKIP=$SKIP"

ARME="paket,match,z3,z3_klein,z3_quelle2,z3_wahl2,block2,syn,alias,a2,a2n,x0row,redirmerge,okb_alias,census,censwert,textanfang7,autart2,autokb3,textform7"
taskset -c 8,10 python3 "$HERE/mk_pkgdump.py" "$DD/paket-zeilen.bin" "$PKG" \
  --gate "$W/gate_cut.u8" --n-tokens "$NTOK" --skip "$SKIP" --shift "$TS" \
  --v 208 --nsent 8 --x 2 --x0row --redirmerge --fenster 2048 --arme "$ARME"

cp "$W/gate_cut.u8" "$PKG/zonenmaske.u8"
cp "$VOCAB_BITMAP" "$PKG/vocab-bitmap.u8"
taskset -c 8,10 python3 "$HERE/ppmd_bytes.py" "$DD/paket-zeilen.bin" "$TS" "$NTOK" "$PKG" "$KOD"

# Trim priors cleanly into $PKG (copy ppmd-probs.float16 via trim_inplace on a copy so bed_c40 stays raw!)
taskset -c 8,10 python3 "$HERE/trim_quelle.py" "$DP/ppmd-quelle.u8" "$TS" "$NR" \
  "$DP/ppmd-bytes.uint8" "$KOD" "$W/trimmaske.u8" "$W/ppmd-bytes_strom.uint8"
# Extract kept rows directly into $PKG/ppmd-probs.float16 using fast numpy chunked boolean mask:
taskset -c 8,10 python3 - "$DP/ppmd-probs.float16" "$W/trimmaske.u8" "$PKG/ppmd-probs.float16" "$NTOK" <<'PY'
import sys, numpy as np
src, maskp, dst, ntok = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
mask = np.fromfile(maskp, dtype=np.uint8) == 0
keep_n = int(mask.sum())
assert keep_n == ntok, (keep_n, ntok)
mm = np.memmap(src, dtype=np.uint16, mode="r", shape=(len(mask), 208))
blk = 1 << 20
written = 0
with open(dst, "wb") as out:
    for i in range(0, len(mask), blk):
        sel = mm[i:i+blk][mask[i:i+blk]]
        if len(sel):
            out.write(np.ascontiguousarray(sel).tobytes())
            written += len(sel)
assert written == ntok, (written, ntok)
print(f"Wrote trimmed ppmd-probs.float16: {written:,} rows ({written * 416:,} B)")
PY
ls -lh "$PKG"
