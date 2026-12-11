#!/usr/bin/env python3
import difflib
import glob
import os

HOME = os.path.expanduser("~/hutter_work")

print("=== bit_head_weights.h sizes ===")
paths = [
    f"{HOME}/src/src/bit_head_weights.h",
    f"{HOME}/build_p0_v8g/src/bit_head_weights.h",
    f"{HOME}/final_weights/bit_head_weights.h",
]
for p in paths:
    if os.path.exists(p):
        sz = os.path.getsize(p)
        print(f"  {p}: {sz:,} B")
        with open(p, "r", errors="replace") as f:
            for i in range(15):
                ln = f.readline()
                if not ln:
                    break
                print(f"    {i+1:2d}: {ln.rstrip()}")
    else:
        print(f"  {p}: MISSING")

print("\n=== diff -u bit_head.cpp (src vs build_p0_v8g, first 60 lines) ===")
with open(f"{HOME}/src/src/bit_head.cpp") as f1, open(f"{HOME}/build_p0_v8g/src/bit_head.cpp") as f2:
    diff_lines = list(difflib.unified_diff(f1.readlines(), f2.readlines(), fromfile="src/bit_head.cpp", tofile="build_p0_v8g/bit_head.cpp"))
for ln in diff_lines[:60]:
    print("  " + ln.rstrip())

print("\n=== WSL runs summary ===")
for d in ("solo_base_35m", "solo_v8i_35m", "v9_bytepoe_40m", "v10_fxprune1_40m", "v12_g3b_c6_35m"):
    dp = f"{HOME}/runs/{d}"
    print(f"--- {d} ---")
    if not os.path.exists(dp):
        print("  MISSING")
        continue
    files = sorted(os.listdir(dp))
    for fn in files:
        fp = os.path.join(dp, fn)
        print(f"  {fn}: {os.path.getsize(fp):,} B")
    for fn in files:
        if fn.endswith((".log", ".txt", ".out", ".json")):
            fp = os.path.join(dp, fn)
            with open(fp, "r", errors="replace") as f:
                lines = f.read().splitlines()
            print(f"  [tail of {fn}]:")
            for ln in lines[-8:]:
                print("    " + ln)
