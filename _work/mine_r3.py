#!/usr/bin/env python3
"""Mine candidate R3 reversible transforms on BOTH pre-WRT (.main_phda9prepr) and post-R1+R2 (strom_r12.bin)."""
import collections
import lzma
import os
import re
import time

PHDA9 = os.path.expanduser("~/hutter_work/bed/.main_phda9prepr")
STROM = os.path.expanduser("~/hutter_work/bed_rules/strom_r12.bin")
DICT_PATH = os.path.expanduser("~/hutter_work/bed/.dict")

t0 = time.perf_counter()
with open(PHDA9, "rb") as f:
    f.seek(20_000_000)
    raw = f.read(50_000_000)
print(f"Loaded {len(raw):,} B pre-WRT slice from {PHDA9} in {time.perf_counter()-t0:.2f}s")
txt = raw.decode("latin1")

# 1) Exact section headers (== Foo ==) in pre-WRT
sec_re = re.compile(r"\n(={2,4}\s*[^=\n]{2,50}\s*={2,4})(?=\n)")
secs = collections.Counter(sec_re.findall(txt))
print("\n=== Top 20 Exact Section Headers (50MB pre-WRT) ===")
for s, cnt in secs.most_common(20):
    print(f"  {cnt:6d} x {s!r:40s} = {cnt*len(s):9,d} B (10x full ~{cnt*len(s)*10/1024:.0f} KB)")

# 2) Infobox / Taxobox / Template field prefixes (\n| field = )
fld_re = re.compile(r"\n(\|\s*[A-Za-z0-9_ .-]{1,35}\s*=\s*)")
flds = collections.Counter(fld_re.findall(txt))
print("\n=== Top 25 Template/Infobox Field Prefixes (50MB pre-WRT) ===")
for k, cnt in flds.most_common(25):
    print(f"  {cnt:6d} x {k!r:35s} = {cnt*len(k):9,d} B")

# 3) Repeated multi-byte markup hotspots
for name, pat in [
    ("Infobox ", re.compile(r"\{\{Infobox\s+([A-Za-z0-9_ -]{2,35})")),
    ("Taxobox ", re.compile(r"\{\{Taxobox\b")),
    ("http://", re.compile(r"http://(?:www\.)?([A-Za-z0-9.-]{3,35})")),
    ("<ref", re.compile(r"<ref(?:\s+name=[^>]{1,30})?>")),
    ("{{cite ", re.compile(r"\{\{cite\s+([A-Za-z0-9_-]{2,20})")),
    ("[[Category:", re.compile(r"\[\[Category:([^\]|\n]{2,50})")),
]:
    hits = pat.findall(txt)
    if hits and isinstance(hits[0], tuple):
        hits = [h[0] for h in hits]
    c = collections.Counter(hits)
    print(f"  {name:12s}: total={sum(c.values()):7,d} | top5={c.most_common(5)}")

# 4) Prototype 4MB lzma check AFTER WRT-aware estimation (only lines/patterns multi-word or punctuation that WRT doesn't already collapse to 1B!)
sub_txt = txt[:4_000_000]
c0 = len(lzma.compress(sub_txt.encode("latin1"), preset=6))
top_secs = [s for s, cnt in secs.most_common(64) if cnt >= 8]
top_flds = [k for k, cnt in flds.most_common(128) if cnt >= 15]
sub_x = sub_txt
for i, s in enumerate(top_secs):
    sub_x = sub_x.replace("\n" + s + "\n", f"\n\x01S{chr(33+i)}\n")
for i, k in enumerate(top_flds):
    sub_x = sub_x.replace("\n" + k, f"\n\x01F{chr(33+i)}")
sub_x = sub_x.replace("http://www.", "\x01W").replace("http://", "\x01H").replace("[[Category:", "\x01C").replace("{{cite ", "\x01T")
c1 = len(lzma.compress(sub_x.encode("latin1"), preset=6))
print(f"\n4MB pre-WRT prototype (Top64 headers + Top128 fields + http/Cat/cite):")
print(f"  raw: {len(sub_txt):,} -> {len(sub_x):,} B ({len(sub_x)-len(sub_txt):+,} B)")
print(f"  lzma-6: {c0:,} -> {c1:,} B ({c1-c0:+,} B = {100*(c1-c0)/c0:+.2f}%)")

# 5) Also inspect strom_r12.bin post-R1+R2 link/category markers directly!
words = []
cur = bytearray()
for b in open(DICT_PATH, "rb").read():
    if 97 <= b <= 122: cur.append(b)
    elif cur: words.append(bytes(cur).decode()); cur.clear()
if cur: words.append(bytes(cur).decode())

def dec_wrt(bs):
    out = []
    i = 0
    while i < len(bs):
        b = bs[i]
        if 0x80 <= b <= 0xCF:
            idx = b - 0x80
            out.append(words[idx] if idx < len(words) else f"<{b:02x}>")
            i += 1
        elif 0xD0 <= b <= 0xFF and i + 1 < len(bs) and 0x80 <= bs[i+1] <= 0xCF:
            idx = 80 + (b - 0xD0) * 80 + (bs[i+1] - 0x80)
            out.append(words[idx] if idx < len(words) else f"<{b:02x}{bs[i+1]:02x}>")
            i += 2
        elif b < 0x20 and b not in (9, 10):
            out.append(f"\\x{b:02x}")
            i += 1
        else:
            out.append(chr(b))
            i += 1
    return "".join(out)

with open(STROM, "rb") as f:
    f.seek(19_432_272)
    r12 = f.read(10_000_000)
# Count remaining literal `| ` inside `[[...|...]]` or after link marker 0x05 (`kMk`? check rule_stages constants!)
# Inspect sample decoded pages
anc = b"  \x4c\x2f\xdf\x98\x4e\x0a"
pgs = r12.split(anc)[1:4]
print("\n=== Sample WRT-decoded R1+R2 page snippets (first 220 chars each) ===")
for pi, pg in enumerate(pgs):
    print(f"Page {pi}: {dec_wrt(pg[:240])!r}")
