#!/usr/bin/env python3
"""Audit remaining byte redundancy in censpruef_strom.bin (and raw enwik9) for Step B."""
import collections
import math
import os
import re
import time
import zlib

STROM_PATH = "/home/william_choi-kim/hutter_work/bed/censpruef_strom.bin"
ENWIK9_PATH = "/home/william_choi-kim/hutter_work/enwik9"

TEXT_START = 15282095
FIRST_ARTICLE = 18932807
ANKER = b"  L/\xdf\x98N\n"


def shannon_h0_bytes(counts: list[int], total: int) -> float:
    if total <= 0:
        return 0.0
    h = 0.0
    for c in counts:
        if c > 0:
            p = c / total
            h -= p * math.log2(p)
    return h * total / 8.0


def audit_strom():
    t0 = time.perf_counter()
    sz = os.path.getsize(STROM_PATH)
    with open(STROM_PATH, "rb") as f:
        data = f.read()
    assert len(data) == sz
    print(f"=== STROM OVERVIEW ({sz:,} B) ===")
    pre_meta = data[:TEXT_START]
    pre_art = data[TEXT_START:FIRST_ARTICLE]
    art = data[FIRST_ARTICLE:]
    text = data[TEXT_START:]

    for label, buf in [
        ("pre_text [0..15.28M)", pre_meta),
        ("front_text [15.28M..18.93M)", pre_art),
        ("articles [18.93M..end)", art),
        ("all_text [15.28M..end)", text),
    ]:
        zlen = len(zlib.compress(buf[:8_000_000], level=6)) if len(buf) > 8_000_000 else len(zlib.compress(buf, level=6))
        scale = len(buf) / min(len(buf), 8_000_000)
        n_ank = buf.count(ANKER)
        print(f"  {label:28s}: {len(buf):11,d} B | anchors={n_ank:7,d} ({n_ank*len(ANKER):9,d} B) | ~zlib6={zlen*scale:11,.0f} B")

    # Split text into pages on ANKER
    pages = text.split(ANKER)
    n_pages = len(pages)
    lens = [len(p) for p in pages]
    lens_sorted = sorted(lens)
    buckets = [(0, 64), (65, 128), (129, 256), (257, 512), (513, 1024), (1025, 2048), (2049, 4096), (4097, 16384), (16385, 10**9)]
    print(f"\n=== STROM PAGE LENGTHS (n_pages={n_pages:,}, anchor_overhead={(n_pages-1)*len(ANKER):,d} B) ===")
    for lo, hi in buckets:
        sub = [x for x in lens if lo <= x <= hi]
        b_tot = sum(sub)
        print(f"  [{lo:5d}..{str(hi) if hi<10**8 else 'inf':>5s}]: {len(sub):7,d} pages ({100*len(sub)/n_pages:5.2f}%) | {b_tot:11,d} B ({100*b_tot/len(text):5.2f}%)")

    # Byte histogram on all_text
    hist = [0] * 256
    # Fast byte count via memoryview / counts of 0..255
    for b in range(256):
        hist[b] = text.count(bytes([b]))
    h0_b = shannon_h0_bytes(hist, len(text))
    n_at = hist[ord("@")]
    n_nl = hist[10]
    n_hi = sum(hist[128:])
    n_ctrl = sum(hist[1:32]) - hist[9] - hist[10] - hist[13]
    print(f"\n=== STROM BYTE STATS (all_text={len(text):,d} B) ===")
    print(f"  H0={h0_b:,.0f} B ({8*h0_b/len(text):.4f} bpb) | '@'={n_at:,d} ({100*n_at/len(text):.2f}%) | '\\n'={n_nl:,d} | ctrl(1..31)={n_ctrl:,d} | high(>=128)={n_hi:,d} ({100*n_hi/len(text):.2f}%)")

    # Inspect what pre_art [15.28M..18.93M) is!
    pre_pages = pre_art.split(ANKER)
    pre_lens = sorted(len(p) for p in pre_pages)
    print(f"\n=== FRONT TEXT [15.28M..18.93M) ({len(pre_art):,d} B, {len(pre_pages):,d} pages, median={pre_lens[len(pre_lens)//2]} B, p90={pre_lens[int(0.9*len(pre_lens))]} B) ===")
    print("  Samples of front_text pages:")
    for p in pre_pages[:5]:
        print("   ", repr(p[:120]))

    # Line-level redundancy across strom all_text
    line_counts = collections.Counter()
    prefix_counts = collections.Counter()
    line_bytes = collections.Counter()
    prefix_bytes = collections.Counter()
    n_lines = 0
    # Process in chunks to keep memory modest
    for ln in text.splitlines(keepends=True):
        n_lines += 1
        ll = len(ln)
        if ll >= 4:
            line_counts[ln] += 1
            line_bytes[ln] += ll
        if ll >= 12:
            pr = ln[:16]
            prefix_counts[pr] += 1
            prefix_bytes[pr] += ll
    print(f"\n=== STROM REPEATED EXACT LINES (total_lines={n_lines:,d}, unique>=4B={len(line_counts):,d}) ===")
    top_lines = sorted(line_bytes.items(), key=lambda kv: kv[1], reverse=True)[:18]
    tot_top50_line_excess = sum(b - len(k) for k, b in sorted(line_bytes.items(), key=lambda kv: kv[1], reverse=True)[:200])
    print(f"  Top-200 repeated exact lines gross excess bytes: {tot_top50_line_excess:,d} B")
    for ln, totb in top_lines:
        cnt = line_counts[ln]
        print(f"  cnt={cnt:7,d} len={len(ln):4d} tot={totb:10,d} B | {repr(ln[:80])}")

    print(f"\n=== STROM TOP 16-BYTE LINE PREFIXES (by total line bytes) ===")
    for pr, totb in sorted(prefix_bytes.items(), key=lambda kv: kv[1], reverse=True)[:15]:
        cnt = prefix_counts[pr]
        print(f"  cnt={cnt:7,d} tot={totb:10,d} B | {repr(pr)}")

    # Structural sink patterns inside strom all_text
    # Check interwiki links, URLs, double brackets, pipe tables, markers
    patterns = [
        ("http/https URLs", rb"https?://[^\s\]\|<]+"),
        ("double-bracket [[...]]", rb"\[\[[^\n\[\]]{2,80}\]\]"),
        ("category/cat-like", rb"\[\[[a-z]{2,12}:[^\n\]]+\]\]"),
        ("double-newline \\n\\n", rb"\n\n"),
        ("ctrl+token (0x01..0x09)", rb"[\x01-\x08]"),
        ("escaped @word tokens (@[a-z]+)", rb"@[a-z]{1,16}"),
        ("digits runs (\\d+)", rb"\d+"),
        ("pipe/table lines (\\n\\|)", rb"\n\|[^\n]{0,120}"),
        ("star bullet lines (\\n\\*)", rb"\n\*[^\n]{0,120}"),
        ("colon-paren interwiki/lang", rb"\n[a-z]{2,3}:"),
    ]
    print(f"\n=== STROM PATTERN BYTE FOOTPRINTS ===")
    for pname, pat in patterns:
        rx = re.compile(pat)
        cnt = 0
        tot = 0
        for m in rx.finditer(text):
            cnt += 1
            tot += m.end() - m.start()
        print(f"  {pname:32s}: matches={cnt:9,d} | bytes={tot:11,d} ({100*tot/len(text):5.2f}%)")

    # Classify strom pages into candidate structural / template-heavy sinks
    sink_stats = collections.defaultdict(lambda: [0, 0, 0])  # pages, raw_bytes, zlib_sample_sum
    # Sample zlib per category for compressibility estimate
    for idx, p in enumerate(pages):
        plen = len(p)
        first_nl = p.find(b"\n")
        title = p[:first_nl] if first_nl != -1 else p[:60]
        if plen <= 160:
            cat = "tiny_page (<=160B)"
        elif b"redirect" in p[:120].lower() or (plen <= 300 and b"[[" in p and p.count(b"\n") <= 4):
            cat = "short_link_or_redir (<=300B)"
        elif b"disambigu" in p.lower() or b"(disamb" in title.lower():
            cat = "disambiguation"
        elif b"asteroid" in p[:600].lower() or b"minor planet" in p[:600].lower() or b"perihelion" in p.lower():
            cat = "asteroid / minor planet"
        elif b"census" in p.lower() and (b"county" in p.lower() or b"township" in p.lower() or b"population" in p.lower()):
            cat = "US census / town / county"
        elif b"commune" in p[:500].lower() and (b"depart" in p[:600].lower() or b"france" in p[:600].lower() or b"insee" in p.lower()):
            cat = "French commune / geo"
        elif b"list of " in title.lower() or title.startswith(b"@list"):
            cat = "List of ..."
        elif b"year " in p[:200].lower() or re.match(rb"^@?\d{3,4}\b", title):
            cat = "year / date / number"
        elif b"species" in p[:500].lower() or b"genus" in p[:500].lower() or b"taxobox" in p[:500].lower():
            cat = "taxonomy / species"
        elif p.count(b"\n*") > 20 or (p.count(b"[[") > 25 and plen > 1500 and p.count(b"\n") / max(1, plen) > 0.04):
            cat = "list/link/bullet dense"
        else:
            cat = "other_articles"
        st = sink_stats[cat]
        st[0] += 1
        st[1] += plen
        if st[0] <= 200:
            st[2] += len(zlib.compress(p, level=6))

    print(f"\n=== STROM PAGE CLUSTERS (heuristic on token stream) ===")
    for cat, (npages, nb, zb) in sorted(sink_stats.items(), key=lambda kv: kv[1][1], reverse=True):
        print(f"  {cat:28s}: pages={npages:7,d} | bytes={nb:11,d} ({100*nb/len(text):5.2f}%) | avg={nb/max(1,npages):7.1f} B")

    print(f"\n[audit_strom done in {time.perf_counter()-t0:.1f}s]")


def audit_enwik9_summary():
    if not os.path.exists(ENWIK9_PATH):
        print("\n=== ENWIK9 not found, skipping ===")
        return
    t0 = time.perf_counter()
    # Stream-parse <page> titles & text lengths in enwik9 without huge RAM
    cats = collections.defaultdict(lambda: [0, 0])
    n_pages = 0
    n_redir = 0
    b_redir = 0
    n_interwiki = 0
    b_interwiki = 0
    n_xml_tags = 0
    b_xml_tags = 0
    rx_iw = re.compile(rb"\[\[[a-z]{2,3}(?:-[a-z]+)*:[^\n\]]+\]\]")
    rx_cat = re.compile(rb"\[\[Category:[^\n\]]+\]\]")
    b_cat_links = 0
    n_cat_links = 0

    with open(ENWIK9_PATH, "rb") as f:
        buf = b""
        chunk_sz = 16 * 1024 * 1024
        while True:
            chunk = f.read(chunk_sz)
            if not chunk:
                break
            buf += chunk
            pos = 0
            while True:
                p0 = buf.find(b"<page>", pos)
                if p0 == -1:
                    buf = buf[max(0, len(buf) - 16):]
                    break
                p1 = buf.find(b"</page>", p0)
                if p1 == -1:
                    buf = buf[p0:]
                    break
                page = buf[p0:p1 + 7]
                pos = p1 + 7
                n_pages += 1
                t0_i = page.find(b"<title>")
                t1_i = page.find(b"</title>")
                title = page[t0_i + 7:t1_i] if (t0_i != -1 and t1_i != -1) else b""
                if b"<redirect" in page or page.find(b"#REDIRECT") != -1 or page.find(b"#redirect") != -1:
                    n_redir += 1
                    b_redir += len(page)
                for m in rx_iw.finditer(page):
                    n_interwiki += 1
                    b_interwiki += m.end() - m.start()
                for m in rx_cat.finditer(page):
                    n_cat_links += 1
                    b_cat_links += m.end() - m.start()

                # Classify raw page
                low_p = page[:1500].lower()
                low_t = title.lower()
                if b"census" in low_p and (b"county" in low_p or b"township" in low_p or b"city" in low_p):
                    c = "US Census / geography"
                elif b"commune" in low_p and (b"france" in low_p or b"insee" in low_p or b"department" in low_p):
                    c = "French communes"
                elif b"asteroid" in low_p or b"minor planet" in low_p or re.match(rb"^\d+\s+[A-Z]", title):
                    c = "Asteroids / numbered objects"
                elif low_t.startswith(b"wikipedia:") or low_t.startswith(b"template:") or low_t.startswith(b"category:") or low_t.startswith(b"image:"):
                    c = "Non-main namespaces"
                elif b"(disambiguation)" in low_t or b"{{disambig" in low_p:
                    c = "Disambiguation"
                elif low_t.startswith(b"list of "):
                    c = "List of ..."
                elif b"infobox" in low_p:
                    c = "Has Infobox"
                else:
                    c = "Other mainspace"
                cats[c][0] += 1
                cats[c][1] += len(page)
            else:
                buf = buf[pos:]

    print(f"\n=== RAW ENWIK9 SUMMARY (pages={n_pages:,d}, time={time.perf_counter()-t0:.1f}s) ===")
    print(f"  Redirects: {n_redir:,d} pages, {b_redir:,d} raw B")
    print(f"  Interwiki links [[xx:...]] total raw B: {b_interwiki:,d} B ({n_interwiki:,d} links)")
    print(f"  Category links [[Category:...]] raw B: {b_cat_links:,d} B ({n_cat_links:,d} links)")
    for c, (np_, nb) in sorted(cats.items(), key=lambda kv: kv[1][1], reverse=True):
        print(f"  {c:28s}: {np_:7,d} pages | {nb:11,d} raw B ({100*nb/1e9:5.2f}%)")


if __name__ == "__main__":
    audit_strom()
    audit_enwik9_summary()
