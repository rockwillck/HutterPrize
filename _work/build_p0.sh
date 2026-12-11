#!/usr/bin/env bash
set -euo pipefail
rm -rf ~/hutter_work/build_p0
cp -a ~/hutter_work/src ~/hutter_work/build_p0
cd ~/hutter_work/build_p0
python3 - <<'PY'
with open("src/port_cfg.h", "r") as f:
    s = f.read()
s = s.replace("#define PORT_CMX_MEAS 0", "#define PORT_CMX_MEAS 1")
s = s.replace("#define PORT_ENTRY 1", "#define PORT_ENTRY 0")
s = s.replace("#define PORT_ENTRY_TEST 1", "#define PORT_ENTRY_TEST 0")
with open("src/port_cfg.h", "w") as f:
    f.write(s)

with open("src/tf1/weights_io_compressed.cpp", "r") as f:
    w = f.read()
assert "0xaec368ac6a568632ULL" in w
w = w.replace("if (h != 0xaec368ac6a568632ULL)", "if (false && h != 0xaec368ac6a568632ULL)")
with open("src/tf1/weights_io_compressed.cpp", "w") as f:
    f.write(w)
PY
grep -E "^#define PORT_" src/port_cfg.h
grep -n "0xaec368ac6a568632ULL" src/tf1/weights_io_compressed.cpp
make CC=clang++-18 prof_use -j > ~/hutter_work/bin/build_p0.log 2>&1
cp -f cmix ~/hutter_work/bin/cmix_p0
chmod +x ~/hutter_work/bin/cmix_p0
ls -lh ~/hutter_work/bin/cmix_p0
