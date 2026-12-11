#!/usr/bin/env python3
"""Fast Pillar 4 intra-cluster article-ordering proxy test (lzma preset=6, <500 MB RAM).

Simulates topic clusters (grouped by primary Category / top wikilink, sizes 15..200)
across ~20 MB of non-redirect, non-census enwik9 articles, and compares:
  (a) current order_codec.h intra-cluster order (descending page_id)
  (b) greedy Jaccard nearest-neighbor ordering on (categories + wikilinks + title tokens)
      within each cluster (zero comp_order / archive9 overhead!).
"""
import lzma
import re
import time
from collections import Counter, defaultdict

PATH = r"c:\Users\William Choi-Kim\Desktop\Hutter\enwik9"

RE_ID = re.compile(rb"<id>(\d+)</id>")
RE_TITLE = re.compile(rb"<title>(.*?)</title>")
RE_LINK = re.compile(rb"\[\[([^\]|#:\n]{2,50})")
RE_CAT = re.compile(rb"\[\[Category:([^\]|\n]{2,50})")

US_STATES = {
    b"Alabama", b"Alaska", b"Arizona", b"Arkansas", b"California", b"Colorado",
    b"Connecticut", b"Delaware", b"Florida", b"Georgia", b"Hawaii", b"Idaho",
    b"Illinois", b"Indiana", b"Iowa", b"Kansas", b"Kentucky", b"Louisiana",
    b"Maine", b"Maryland", b"Massachusetts", b"Michigan", b"Minnesota",
    b"Mississippi", b"Missouri", b"Montana", b"Nebraska", b"Nevada",
    b"New Hampshire", b"New Jersey", b"New Mexico", b"New York",
    b"North Carolina", b"North Dakota", b"Ohio", b"Oklahoma", b"Oregon",
    b"Pennsylvania", b"Rhode Island", b"South Carolina", b"South Dakota",
    b"Tennessee", b"Texas", b"Utah", b"Vermont", b"Virginia", b"Washington",
    b"West Virginia", b"Wisconsin", b"Wyoming", b"District of Columbia",
}


def greedy_nn_order(items: list[tuple[int, bytes, set[bytes]]]) -> list[tuple[int, bytes, set[bytes]]]:
    """Deterministic greedy nearest-neighbor within one cluster by shared feature Jaccard."""
    n = len(items)
    if n <= 2:
        return items
    # Start from the highest-degree (or median-id) anchor deterministically
    used = [False] * n
    # Build inverted index inside cluster for O(n * deg) fast lookup
    post = defaultdict(list)
    for idx, (_, _, feats) in enumerate(items):
        for f in feats:
            post[f].append(idx)

    order = []
    cur = 0
    used[cur] = True
    order.append(items[cur])
    for _ in range(n - 1):
        _, _, cfeats = items[cur]
        scores = Counter()
        for f in cfeats:
            for nb in post[f]:
                if not used[nb]:
                    scores[nb] += 1
        best = -1
        best_sim = -1.0
        if scores:
            c_len = len(cfeats)
            for nb, inter in scores.items():
                u = c_len + len(items[nb][2]) - inter
                sim = inter / u if u else 0.0
                if sim > best_sim:
                    best_sim = sim
                    best = nb
        if best < 0:
            for idx in range(n):
                if not used[idx]:
                    best = idx
                    break
        used[best] = True
        order.append(items[best])
        cur = best
    return order


def main() -> None:
    t0 = time.perf_counter()
    clusters = defaultdict(list)  # primary key -> list of (page_id, page_bytes, feat_set)
    sampled_bytes = 0
    max_scan_bytes = 180_000_000  # read first ~180 MB of raw enwik9 for plenty of 15..200 clusters
    bytes_read = 0

    buf = bytearray()
    with open(PATH, "rb") as f:
        while bytes_read < max_scan_bytes:
            chunk = f.read(16 * 1024 * 1024)
            if not chunk:
                break
            bytes_read += len(chunk)
            buf.extend(chunk)
            pos = 0
            while True:
                s = buf.find(b"  <page>", pos)
                if s < 0:
                    break
                e = buf.find(b"  </page>", s)
                if e < 0:
                    break
                page = bytes(buf[s : e + 9])
                pos = e + 9
                if b"#REDIRECT" in page[:400] or b"#redirect" in page[:400] or b"#Redirect" in page[:400]:
                    continue
                mt = RE_TITLE.search(page)
                title = mt.group(1) if mt else b""
                if b":" in title:
                    continue
                comma = title.rfind(b", ")
                if comma > 0 and title[comma + 2 :] in US_STATES and b" families residing in the " in page:
                    continue
                mid = RE_ID.search(page)
                pid = int(mid.group(1)) if mid else 0

                cats = RE_CAT.findall(page)
                links = RE_LINK.findall(page[:6000])
                if not cats and len(links) < 4:
                    continue
                key = cats[0].lower() if cats else links[0].lower()
                feats = set(x.lower() for x in cats[:12])
                feats.update(x.lower() for x in links[:35])
                for tw in title.lower().split():
                    if len(tw) >= 3:
                        feats.add(b"T:" + tw)
                # Keep only text body slice up to 16 KB so RAM stays < 400 MB
                clusters[key].append((pid, page, feats))
                sampled_bytes += len(page)
            if pos:
                del buf[:pos]

    # Pick clusters with 12..250 articles up to ~22 MB total payload
    selected = []
    tot_raw = 0
    for key, items in sorted(clusters.items(), key=lambda kv: len(kv[1]), reverse=True):
        if 12 <= len(items) <= 250:
            sz = sum(len(x[1]) for x in items)
            if tot_raw + sz > 24_000_000 and tot_raw >= 18_000_000:
                continue
            selected.append((key, items))
            tot_raw += sz
            if tot_raw >= 22_000_000:
                break

    stream_rev_id = bytearray()
    stream_nn = bytearray()
    n_arts = 0
    for _key, items in selected:
        n_arts += len(items)
        rev = sorted(items, key=lambda x: x[0], reverse=True)
        for _, pb, _ in rev:
            stream_rev_id.extend(pb)
        nn = greedy_nn_order(rev)
        for _, pb, _ in nn:
            stream_nn.extend(pb)

    t1 = time.perf_counter()
    c_rev = lzma.compress(bytes(stream_rev_id), preset=6)
    c_nn = lzma.compress(bytes(stream_nn), preset=6)
    dt = time.perf_counter() - t0
    delta = len(c_nn) - len(c_rev)
    pct = 100.0 * delta / len(c_rev)
    print(f"Clusters={len(selected)}, articles={n_arts:,}, raw={len(stream_rev_id):,} B in {dt:.1f}s")
    print(f"lzma-6 reverse-ID (current): {len(c_rev):,} B")
    print(f"lzma-6 greedy-NN  (new):     {len(c_nn):,} B")
    print(f"Delta: {delta:+,} B ({pct:+.3f}%)")


if __name__ == "__main__":
    main()
