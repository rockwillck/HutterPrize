"""Front 1B: Offline audit of article reordering & untouched structural gains on enwik9."""
import lzma
import os
import re
import time
from collections import Counter, defaultdict

BED = r"\\wsl.localhost\Ubuntu\home\william_choi-kim\hutter_work\bed"


def extract_features(text: bytes):
    s = text.decode("latin-1", errors="replace")
    links = set(re.findall(r"\[\[([^|\]]+)", s))
    cats = [c for c in links if c.startswith("Category:")]
    # Lowercase >=5 char rare/content words
    words = set(re.findall(r"[a-z]{5,}", s.lower()))
    return links, cats, words


def audit_reorder():
    path = os.path.join(BED, ".main_reordered")
    sz = os.path.getsize(path)
    # Grab 24 MB from middle body (~150 MB)
    off = 150_000_000
    with open(path, "rb") as f:
        f.seek(off)
        buf = f.read(24_000_000)

    # Split at </page> boundaries
    parts = buf.split(b"</page>")
    # drop truncated head & tail
    pages = [p + b"</page>" for p in parts[1:-1] if len(p) > 40]
    # cap around 20 MB
    kept = []
    tot = 0
    for p in pages:
        if tot + len(p) > 20_000_000:
            break
        kept.append(p)
        tot += len(p)
    n = len(kept)
    print(f"=== Reorder audit on {n} consecutive middle articles ({tot:,} B) from offset {off:,} ===", flush=True)

    t0 = time.time()
    raw_orig = b"".join(kept)
    c_orig = len(lzma.compress(raw_orig, preset=6))
    print(f"  Original cmix order : raw={len(raw_orig):,} B | lzma-6={c_orig:,} B ({time.time()-t0:.1f}s)", flush=True)

    feats = [extract_features(p) for p in kept]
    df = Counter()
    for links, _, words in feats:
        for w in links:
            df[("L", w)] += 1
        for w in words:
            df[("W", w)] += 1

    # Keep tokens with 2 <= df <= n/10
    inv_idx = defaultdict(list)
    tok_lists = []
    max_df = max(10, n // 10)
    for i, (links, cats, words) in enumerate(feats):
        toks = []
        for w in links:
            k = ("L", w)
            if 2 <= df[k] <= max_df:
                toks.append((k, 3.0 / df[k]))
        for w in cats:
            k = ("L", w)
            if 2 <= df[k] <= max_df:
                toks.append((k, 5.0 / df[k]))
        for w in words:
            k = ("W", w)
            if 2 <= df[k] <= max_df:
                toks.append((k, 1.0 / df[k]))
        toks.sort(key=lambda x: -x[1])
        toks = toks[:40]
        tok_lists.append(dict(toks))
        for k, _ in toks:
            inv_idx[k].append(i)

    # Greedy nearest-neighbor TSP
    used = [False] * n
    order = [0]
    used[0] = True
    cur = 0
    for _ in range(n - 1):
        scores = defaultdict(float)
        for k, w1 in tok_lists[cur].items():
            for j in inv_idx[k]:
                if not used[j]:
                    scores[j] += w1 * tok_lists[j][k]
        if scores:
            nxt = max(scores.items(), key=lambda x: x[1])[0]
        else:
            nxt = next(i for i, u in enumerate(used) if not u)
        used[nxt] = True
        order.append(nxt)
        cur = nxt

    raw_tsp = b"".join(kept[i] for i in order)
    c_tsp = len(lzma.compress(raw_tsp, preset=6))
    print(f"  Greedy TF-IDF/Link  : raw={len(raw_tsp):,} B | lzma-6={c_tsp:,} B (delta={c_tsp - c_orig:+,} B)", flush=True)

    # Sort by primary category
    cat_order = sorted(range(n), key=lambda i: (feats[i][1][0] if feats[i][1] else "~", kept[i][:80]))
    raw_cat = b"".join(kept[i] for i in cat_order)
    c_cat = len(lzma.compress(raw_cat, preset=6))
    print(f"  Category-sorted     : raw={len(raw_cat):,} B | lzma-6={c_cat:,} B (delta={c_cat - c_orig:+,} B)", flush=True)


def audit_structures():
    path = os.path.join(BED, ".main_phda9prepr")
    sz = os.path.getsize(path)
    print(f"\n=== Structural scan of .main_phda9prepr ({sz:,} B) ===", flush=True)
    counts = Counter()
    raw_bytes = Counter()
    samples_url = []
    # Stream in chunks scanning lines/blocks
    with open(path, "rb") as f:
        data = f.read()
    # 1. URLs
    urls = re.findall(rb"https?://[^\s<>\[\]\"'|]+", data)
    counts["urls"] = len(urls)
    raw_bytes["urls"] = sum(len(u) for u in urls)
    # 2. Wiki tables {| ... |} (non-nested fast scan)
    tables = re.findall(rb"\{\|.*?\|\}", data, flags=re.S)
    counts["tables"] = len(tables)
    raw_bytes["tables"] = sum(len(t) for t in tables)
    # 3. Infoboxes {{Infobox ...
    infoboxes = re.findall(rb"\{\{[Ii]nfobox[^\n]*\n(?:[ \t]*\|[^\n]*\n)*[ \t]*\}\}", data)
    counts["infobox"] = len(infoboxes)
    raw_bytes["infobox"] = sum(len(x) for x in infoboxes)
    # 4. Taxoboxes {{Taxobox
    taxoboxes = re.findall(rb"\{\{[Tt]axobox[^\n]*\n(?:[ \t]*\|[^\n]*\n)*[ \t]*\}\}", data)
    counts["taxobox"] = len(taxoboxes)
    raw_bytes["taxobox"] = sum(len(x) for x in taxoboxes)
    # 5. Category lines
    cats = re.findall(rb"\[\[Category:[^\]\n]+\]\]", data)
    counts["category"] = len(cats)
    raw_bytes["category"] = sum(len(x) for x in cats)
    # 6. Interwiki [[xx:...]] (2-3 letter lang codes)
    inter = re.findall(rb"\[\[[a-z]{2,3}(?:-[a-z]+)?\:[^\]\n]+\]\]", data)
    counts["interwiki"] = len(inter)
    raw_bytes["interwiki"] = sum(len(x) for x in inter)
    # 7. Ref tags <ref...>...</ref> or citations {{cite ...}}
    cites = re.findall(rb"\{\{cite [^}\n]{10,400}\}\}", data, flags=re.I)
    counts["cite"] = len(cites)
    raw_bytes["cite"] = sum(len(x) for x in cites)

    for k in ["tables", "urls", "category", "interwiki", "infobox", "taxobox", "cite"]:
        print(f"  {k:10s}: count={counts[k]:8,d} | raw_bytes={raw_bytes[k]:11,d} B ({100.0*raw_bytes[k]/sz:5.2f}%)", flush=True)


if __name__ == "__main__":
    audit_reorder()
    audit_structures()
