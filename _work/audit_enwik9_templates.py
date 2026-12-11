#!/usr/bin/env python3
"""Fast single-pass streaming audit of untouched repetitive structures in enwik9."""
import re
import time
from collections import Counter, defaultdict

PATH = r"c:\Users\William Choi-Kim\Desktop\Hutter\enwik9"

RE_YEAR = re.compile(rb"^\d+(?: BC)?$")
RE_DECADE = re.compile(rb"^\d+s$")
RE_DATE = re.compile(rb"^(?:January|February|March|April|May|June|July|August|September|October|November|December) \d+$")
RE_TMPL = re.compile(rb"\{\{([^{}|\n]{1,40})")
RE_INTERLANG = re.compile(rb"\[\[[a-z]{2,3}(?:-[a-z]{2,8})?:[^\n\]]{1,120}\]\]")
RE_CAT = re.compile(rb"\[\[Category:[^\n\]]{1,120}\]\]")
RE_STUB = re.compile(rb"\{\{[^\n{}]{0,40}-stub\}\}")
RE_URL = re.compile(rb"https?://[^\s<>\[\]|\"']+")
RE_TABLE = re.compile(rb"\{\|[\s\S]*?\|\}")

t0 = time.perf_counter()
n_pages = 0
tot_bytes = 0
fam_pages = defaultdict(int)
fam_bytes = defaultdict(int)

interlang_cnt = interlang_bytes = 0
cat_cnt = cat_bytes = 0
stub_cnt = stub_bytes = 0
url_cnt = url_bytes = 0
table_cnt = table_bytes = 0
tmpl_cnt = Counter()
phrase_sample = Counter()

def iter_pages(path):
    buf = b""
    with open(path, "rb") as f:
        while True:
            chunk = f.read(8 * 1024 * 1024)
            if not chunk:
                break
            buf += chunk
            pos = 0
            while True:
                s = buf.find(b"<page>", pos)
                if s < 0:
                    buf = buf[max(pos, len(buf) - 16):]
                    break
                e = buf.find(b"</page>", s)
                if e < 0:
                    buf = buf[s:]
                    break
                yield buf[s : e + 7]
                pos = e + 7

for idx, pg in enumerate(iter_pages(PATH)):
    n_pages += 1
    plen = len(pg)
    tot_bytes += plen

    ts = pg.find(b"<title>")
    te = pg.find(b"</title>", ts + 7) if ts >= 0 else -1
    title = pg[ts + 7 : te] if (ts >= 0 and te >= 0) else b""

    if b"#REDIRECT" in pg or b"#redirect" in pg:
        fam = "redirects"
    elif title.startswith(b"Image:"):
        fam = "ns_Image"
    elif title.startswith(b"Wikipedia:"):
        fam = "ns_Wikipedia"
    elif title.startswith(b"Template:"):
        fam = "ns_Template"
    elif title.startswith(b"Category:"):
        fam = "ns_Category"
    elif title.startswith(b"Help:") or title.startswith(b"Portal:") or title.startswith(b"MediaWiki:"):
        fam = "ns_Other"
    elif b"(disambiguation)" in title or b"{{disambig" in pg or b"{{Disambig" in pg:
        fam = "disambiguation"
    elif RE_YEAR.match(title) or RE_DECADE.match(title) or RE_DATE.match(title):
        fam = "calendar_year_date"
    elif b"United States Census Bureau" in pg or b"As of the [[census]]" in pg or b"As of the census" in pg:
        fam = "us_census_rambot"
    elif b"commune in the" in pg or b"communes of the" in pg:
        fam = "french_communes"
    elif b"is a comune" in pg or b"comune &lt;" in pg or b"[[Comune]]" in pg:
        fam = "italian_comuni"
    elif b"main-belt asteroid" in pg or b"Minor Planet" in pg or b"minor planet" in pg:
        fam = "asteroids_minor_planets"
    else:
        fam = "other_articles"
    fam_pages[fam] += 1
    fam_bytes[fam] += plen

    if b"{{Taxobox" in pg or b"{{taxobox" in pg:
        fam_pages["has_taxobox"] += 1
        fam_bytes["has_taxobox"] += plen
    if b"{{Infobox" in pg or b"{{infobox" in pg:
        fam_pages["has_infobox"] += 1
        fam_bytes["has_infobox"] += plen
    if b"{|" in pg:
        fam_pages["has_wikitable"] += 1
        fam_bytes["has_wikitable"] += plen
        for m in RE_TABLE.findall(pg):
            table_cnt += 1
            table_bytes += len(m)

    if b"[[" in pg:
        for m in RE_INTERLANG.findall(pg):
            interlang_cnt += 1
            interlang_bytes += len(m)
        if b"[[Category:" in pg:
            for m in RE_CAT.findall(pg):
                cat_cnt += 1
                cat_bytes += len(m)

    if b"-stub}}" in pg:
        for m in RE_STUB.findall(pg):
            stub_cnt += 1
            stub_bytes += len(m)

    if b"http" in pg:
        for m in RE_URL.findall(pg):
            url_cnt += 1
            url_bytes += len(m)

    if b"{{" in pg:
        for tname in RE_TMPL.findall(pg):
            tmpl_cnt[tname.strip().decode("utf-8", "replace")] += 1

    # Sample repeated 45-byte boilerplate lines across 1-in-8 pages
    if (idx & 7) == 0:
        seen_pg = set()
        for line in pg.split(b"\n"):
            ls = line.strip()
            if 40 <= len(ls) <= 220 and not ls.startswith((b"<", b"[[", b"{{", b"|", b"!")):
                key = ls[:60]
                if key not in seen_pg:
                    seen_pg.add(key)
                    phrase_sample[key.decode("utf-8", "replace")] += 1

dt = time.perf_counter() - t0
print(f"Audited {n_pages:,} pages, {tot_bytes:,} B in {dt:.1f}s")
print("\n--- Page Families ---")
for k, nb in sorted(fam_bytes.items(), key=lambda kv: -kv[1]):
    print(f"  {k:24s}: {fam_pages[k]:9,d} pages | {nb:13,d} B ({100*nb/tot_bytes:5.2f}%)")

print("\n--- Structural Features ---")
print(f"  Wikitables ({{|...|}})  : {table_cnt:9,d} occ   | {table_bytes:13,d} B")
print(f"  Interlang ([[xx:...]])  : {interlang_cnt:9,d} occ   | {interlang_bytes:13,d} B")
print(f"  Categories ([[Cat:...]]): {cat_cnt:9,d} occ   | {cat_bytes:13,d} B")
print(f"  Stubs ({{{{...-stub}}}})   : {stub_cnt:9,d} occ   | {stub_bytes:13,d} B")
print(f"  URLs (http...)          : {url_cnt:9,d} occ   | {url_bytes:13,d} B")

print("\n--- Top 25 {{Template Names ---")
for nm, c in tmpl_cnt.most_common(25):
    print(f"  {c:8,d}  {nm}")

print("\n--- Top 20 Repeated 40+B Boilerplate Lines (1/8 page sample, multiply x8) ---")
for s, c in phrase_sample.most_common(20):
    if c >= 10:
        print(f"  {c:6,d} (~{8*c:7,d})  {s!r}")
