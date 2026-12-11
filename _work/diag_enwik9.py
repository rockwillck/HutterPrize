import os, re
import numpy as np

tsv_path = os.path.join("_work", "cmix-neif-src", "doc", "stream_rate.tsv")
rows = []
with open(tsv_path) as f:
    for line in f:
        line = line.strip()
        if not line or line.startswith("#") or line.startswith("from_byte"):
            continue
        a, b, out, bpb = line.split("\t")
        rows.append((int(a), int(b), int(out), float(bpb)))

tot_in = rows[-1][1]
tot_out = sum(r[2] for r in rows)
print(f"stream_rate.tsv: total_stream={tot_in:,} B, total_coded={tot_out:,} B ({tot_out*8/tot_in:.4f} bpb)")

# Print 5% buckets
print("\n=== Stream Rate by 5% Bucket (of 501,062,281 B) ===")
n = len(rows)
step = max(1, n // 20)
for i in range(0, n, step):
    chunk = rows[i:i+step]
    s0, s1 = chunk[0][0], chunk[-1][1]
    out_b = sum(r[2] for r in chunk)
    bpb = out_b * 8.0 / (s1 - s0)
    print(f"  {s0/1e6:6.2f}M - {s1/1e6:6.2f}M : coded={out_b/1e6:6.3f} MB | bpb={bpb:.4f}")

print("\n=== First 4% (Meta + Census + Text Start + Redirects) ===")
for r in rows[:40]:
    if r[0] < 20_000_000:
        print(f"  {r[0]:9,d} - {r[1]:9,d} : out={r[2]:7,d} B | bpb={r[3]:.4f}")

# Scan enwik9 page families
print("\n=== Scanning enwik9 Page & Pattern Families ===")
patterns = {
    "redirect": re.compile(r"#REDIRECT", re.I),
    "taxobox": re.compile(r"\{\{\s*taxobox", re.I),
    "infobox": re.compile(r"\{\{\s*infobox|class=\"infobox\"", re.I),
    "census_us": re.compile(r"United States Census|Census Bureau|census designated place|CDP", re.I),
    "disambig": re.compile(r"\{\{\s*(?:disambig|dab|hndis|geodis)", re.I),
    "stub": re.compile(r"\{\{[a-z0-9_-]+-stub\}\}", re.I),
    "commune_fr": re.compile(r"commune in the .* department|French commune", re.I),
    "asteroid": re.compile(r"\[\[Minor planet|\{\{\s*(?:Minor planet|Infobox Planet)", re.I),
    "year_page": re.compile(r"^(?:\d{1,4}(?: BC)?|(?:January|February|March|April|May|June|July|August|September|October|November|December) \d{1,2})$"),
    "ngc_ic": re.compile(r"NGC \d|New General Catalogue", re.I),
}

cat_re = re.compile(r"\[\[Category:[^\]]+\]\]")
iw_re = re.compile(r"\[\[(?:[a-z]{2,3}|simple|zh-min-nan|roa-rup|nds-nl|bat-smg|fiu-vro|be-x-old|map-bms):[^\]]+\]\]")
ext_re = re.compile(r"https?://[^\s\]<\"]+")
ref_re = re.compile(r"<ref[^>]*>.*?</ref>|\{\{cite [^}]+\}\}", re.I | re.S)
coord_re = re.compile(r"\{\{\s*(?:coor|Coord)[^}]+\}\}")

counts = {k: [0, 0] for k in patterns}
extra_bytes = {"Category": [0, 0], "Interwiki": [0, 0], "URLs": [0, 0], "Coord/Coor": [0, 0], "Images": [0, 0]}
img_re = re.compile(r"\[\[(?:Image|File):[^\n\]]+", re.I)

n_pages = 0
n_meta_bytes = 0
n_text_bytes = 0
with open("enwik9", "rb") as f:
    data = f.read().decode("utf-8", errors="replace")

for m in re.finditer(r"<page>(.*?)</page>", data, re.S):
    n_pages += 1
    blk = m.group(1)
    tm = re.search(r"<title>(.*?)</title>", blk)
    title = tm.group(1) if tm else ""
    txm = re.search(r"<text[^>]*>(.*?)</text>", blk, re.S)
    text = txm.group(1) if txm else ""
    tlen = len(text.encode("utf-8"))
    n_meta_bytes += len(blk.encode("utf-8")) - tlen
    n_text_bytes += tlen
    for k, rx in patterns.items():
        if k == "year_page":
            hit = bool(rx.match(title))
        else:
            hit = bool(rx.search(text[:2000] if k != "stub" else text[-1500:]))
        if hit:
            counts[k][0] += 1
            counts[k][1] += tlen
    for name, rx in [("Category", cat_re), ("Interwiki", iw_re), ("URLs", ext_re), ("Coord/Coor", coord_re), ("Images", img_re)]:
        hits = rx.findall(text)
        if hits:
            extra_bytes[name][0] += len(hits)
            extra_bytes[name][1] += sum(len(h.encode("utf-8")) for h in hits)

print(f"Total pages={n_pages:,} | raw_meta_tags={n_meta_bytes/1e6:.2f} MB | raw_text={n_text_bytes/1e6:.2f} MB")
for k, (c, b) in sorted(counts.items(), key=lambda x: -x[1][1]):
    print(f"  Page family {k:12s}: {c:7,d} pages | {b/1e6:7.2f} MB raw text")
for k, (c, b) in sorted(extra_bytes.items(), key=lambda x: -x[1][1]):
    print(f"  Inline span {k:12s}: {c:7,d} spans | {b/1e6:7.2f} MB raw text")
