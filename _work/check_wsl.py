#!/usr/bin/env python3
import os, subprocess
for d in ["base_30m", "prune15_30m", "fw4_lazy_30m", "l12_30m", "base_40m", "rules_40m"]:
    p = os.path.expanduser(f"~/hutter_work/runs/{d}/run.log")
    if os.path.exists(p):
        lines = [l for l in open(p, errors="ignore").read().splitlines() if l.startswith(("CMX ", "CMXMARK", "progress"))]
        print(d, lines[-3:])
