#!/usr/bin/env bash
set -euo pipefail

if [ ! -x "$HOME/hutter_work/.venv_pack/bin/python" ]; then
  "$HOME/.local/bin/uv" venv "$HOME/hutter_work/.venv_pack" --python python3
  "$HOME/.local/bin/uv" pip install --python "$HOME/hutter_work/.venv_pack/bin/python" numpy
fi

PY="$HOME/hutter_work/.venv_pack/bin/python"
"$PY" -c "import numpy; print('WSL pack numpy:', numpy.__version__)"

D="$HOME/hutter_work/pk2_v8/all"
rm -rf "$D"
mkdir -p "$D"

"$PY" "/mnt/c/Users/William Choi-Kim/Desktop/Hutter/_work/bitl_v8/tb_cut_v8.py" pack \
  "$D" \
  "$HOME/hutter_work/trace_v8/spur.bin" \
  "$HOME/hutter_work/trace_v8/kanal.bin"

echo "--- VERIFY SIZES & META ---"
REC_SZ=$(stat -c%s "$D/rec.raw")
HID_SZ=$(stat -c%s "$D/hid.raw")
echo "rec.raw=$REC_SZ (expected 109045698688)"
echo "hid.raw=$HID_SZ (expected 13630712384)"
test "$REC_SZ" -eq 109045698688
test "$HID_SZ" -eq 13630712384

cat "$D/meta.txt"
grep -q "r0=0 r1=1703839042 n1=43 nhid=32 npk=32" "$D/meta.txt"

"$PY" - "$D/seg/spur_0.json" <<'PY'
import json, sys
j = json.load(open(sys.argv[1]))
assert j["bad_flags"] == 0 and j["bad_bpos"] == 0, j
assert sum(j["bad_bit"]) == 0 and sum(j["bad_tern"]) == 0, j
assert j["rows"] == 1703839042, j["rows"]
print("JSON_VERIFY_OK rows=", j["rows"], "ones=", j["ones"], "ovr=", j["ovr"])
PY

echo "--- ALL INTEGRITY CHECKS PASSED: REMOVING RAW TRACE FILES ---"
rm -f "$HOME/hutter_work/trace_v8/spur.bin" \
      "$HOME/hutter_work/trace_v8/kanal.bin" \
      "$HOME/hutter_work/trace_v8/aus" \
      "$HOME/hutter_work/trace_v8/ppm.page"

df -h ~ /mnt/c
echo "PACK_PK2_V8_ALL_DONE"
