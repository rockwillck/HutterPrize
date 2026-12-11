#!/usr/bin/env python3
import lzma, os
anc = b"  \x4c\x2f\xdf\x98\x4e\x0a"
b0 = open(os.path.expanduser("~/hutter_work/bed/censpruef_strom.bin"), "rb")
b1 = open(os.path.expanduser("~/hutter_work/bed_rules/strom_r12.bin"), "rb")
b2 = open(os.path.expanduser("~/hutter_work/bed_rules/strom_r123.bin"), "rb")
for f in (b0, b1, b2):
    f.seek(19432272)
s0, s1, s2 = b0.read(20_000_000), b1.read(20_000_000), b2.read(20_000_000)
p0, p1, p2 = s0.split(anc)[:4000], s1.split(anc)[:4000], s2.split(anc)[:4000]
x0, x1, x2 = anc.join(p0), anc.join(p1), anc.join(p2)
print(f"4000 pages raw: base={len(x0):,} | r12={len(x1):,} ({len(x1)-len(x0):+,}) | r123={len(x2):,} ({len(x2)-len(x0):+,}, vs r12={len(x2)-len(x1):+,})")
base_c = len(lzma.compress(x0, preset=6))
r12_c = len(lzma.compress(x1, preset=6))
r123_c = len(lzma.compress(x2, preset=6))
print(f"  base  lzma-6: {base_c:,} B")
print(f"  r12   lzma-6: {r12_c:,} B ({r12_c-base_c:+,} B, survival={100*(r12_c-base_c)/(len(x1)-len(x0)):.1f}%)")
print(f"  r123  lzma-6: {r123_c:,} B ({r123_c-base_c:+,} B, vs r12={r123_c-r12_c:+,} B, total survival={100*(r123_c-base_c)/(len(x2)-len(x0)):.1f}%)")
