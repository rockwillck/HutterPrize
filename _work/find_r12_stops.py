#!/usr/bin/env python3
import os

anc = b"  \x4c\x2f\xdf\x98\x4e\x0a"
base_p = os.path.expanduser("~/hutter_work/bed/censpruef_strom.bin")
r12_p = os.path.expanduser("~/hutter_work/bed_rules/strom_r12.bin")

def scan_anchors(path, limit=45_000_000):
    with open(path, "rb") as f:
        b = f.read(limit)
    out = []
    pos = 0
    while True:
        i = b.find(anc, pos)
        if i == -1:
            break
        end = i + len(anc)
        nl = b.find(b"\x0a", end)
        title = b[end:nl] if nl != -1 else b""
        out.append((end, title))
        pos = end
    return out

ab = scan_anchors(base_p, 45_000_000)
ar = scan_anchors(r12_p, 45_000_000)
print(f"Anchors in first 45MB: base={len(ab)}, r12={len(ar)}")
# Find the index of anfang (19432272)
anf_idx = next(i for i, (off, _) in enumerate(ab) if off == 19432272)
print(f"Anfang anchor idx={anf_idx}, base_off={ab[anf_idx][0]}, r12_off={ar[anf_idx][0]}, same_title={ab[anf_idx][1] == ar[anf_idx][1]}")

for target in (25_000_000, 30_000_000, 35_000_000, 40_000_000):
    k = min(range(len(ab)), key=lambda i: abs(ab[i][0] - target))
    print(f"target~{target//1000000}M: k={k}, base_off={ab[k][0]}, r12_off={ar[k][0]}, diff={ar[k][0]-ab[k][0]:+,}, same_title={ab[k][1] == ar[k][1]}, title={ab[k][1][:40]!r}")
