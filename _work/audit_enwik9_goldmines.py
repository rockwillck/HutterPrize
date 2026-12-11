#!/usr/bin/env python3
"""Read-only goldmine audit of stream_rate.tsv, enwik9 (1 GB), and cmix-neif-src assets."""
import collections
import os
import re
import time

ROOT = r"c:\Users\William Choi-Kim\Desktop\Hutter"
SRC = os.path.join(ROOT, "_work", "cmix-neif-src")
ENWIK9 = os.path.join(ROOT, "enwik9")
STREAM_RATE = os.path.join(SRC, "doc", "stream_rate.tsv")


def audit_stream_rate() -> None:
    print("=== 1. STREAM_RATE.TSV REGION & WINDOW SUMMARY ===")
    rows = []
    with open(STREAM_RATE, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip() or line.startswith("#") or line.startswith("from_byte"):
                continue
            a, b, out_b, bpb = line.strip().split("\t")
            rows.append((int(a), int(b), int(out_b), float(bpb)))

    regions = [
        ("0..3.74M (meta)", 0, 3_743_139),
        ("3.74M..13.02M (census_meta)", 3_743_139, 13_023_914),
        ("13.02M..15.28M (text_start)", 13_023_914, 15_282_095),
        ("15.28M..18.93M (redirects)", 15_282_095, 18_932_807),
        ("18.93M..501.06M (main_body)", 18_932_807, 600_000_000),
    ]
    reg_raw = collections.Counter()
    reg_out = collections.Counter()
    tot_raw = 0
    tot_out = 0
    for a, b, out_b, _ in rows:
        tot_raw += (b - a)
        tot_out += out_b
        # Allocate proportionally if a window straddles a region boundary
        for rname, rs, re_ in regions:
            ov = min(b, re_) - max(a, rs)
            if ov > 0:
                frac = ov / (b - a)
                reg_raw[rname] += ov
                reg_out[rname] += out_b * frac

    print(f"Total windows: {len(rows):,}, span: {tot_raw:,} B, coded total: {tot_out:,} B ({8*tot_out/tot_raw:.4f} bpb)")
    for rname, _, _ in regions:
        rb = reg_raw[rname]
        ob = reg_out[rname]
        print(f"  {rname:30s}: raw={rb:12,.0f} B | coded={ob:12,.0f} B ({ob/max(tot_out,1)*100:5.2f}%) | avg={8*ob/max(rb,1):.4f} bpb")

    print("\nTop 15 highest-cost ~0.5 MB windows:")
    top_w = sorted(rows, key=lambda x: x[2], reverse=True)[:15]
    for idx, (a, b, out_b, bpb) in enumerate(top_w, 1):
        print(f"  #{idx:2d}: [{a:9,d} .. {b:9,d}] raw={b-a:,} B -> coded={out_b:7,d} B ({bpb:.4f} bpb)")


def audit_comp9_assets() -> None:
    print("\n=== 2. COMP9 ASSETS & WEIGHTS/PACKER SIZES ===")
    candidates = [
        "weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5",
        os.path.join("src", "bit_head_weights.h"),
        os.path.join("dictionary", "english.dic"),
        os.path.join("dictionary", "english.hints"),
        "encoder_split.lds",
        "comp9.args",
    ]
    for rel in candidates:
        p = os.path.join(SRC, rel)
        sz = os.path.getsize(p) if os.path.exists(p) else -1
        print(f"  {rel:50s}: {sz:10,d} B")

    for sub in ("dictionary", os.path.join("src", "readalike_prepr"), os.path.join("tools_src", "packer")):
        d = os.path.join(SRC, sub)
        if not os.path.isdir(d):
            continue
        files = sorted(f for f in os.listdir(d) if os.path.isfile(os.path.join(d, f)))
        tot = sum(os.path.getsize(os.path.join(d, f)) for f in files)
        print(f"\n  Dir {sub} ({len(files)} files, sum={tot:,} B):")
        for f in files:
            p = os.path.join(d, f)
            sz = os.path.getsize(p)
            if sz >= 10_000 or sub != os.path.join("src", "readalike_prepr"):
                print(f"    {f:40s}: {sz:10,d} B")


def audit_enwik9() -> None:
    print("\n=== 3. FULL ENWIK9 (1,000,000,000 B) GOLDMINE SCAN ===")
    t0 = time.perf_counter()

    # Regexes compiled for speed on str chunks per <page>
    re_title = re.compile(r"<title>(.*?)</title>", re.DOTALL)
    re_tmpl = re.compile(r"\{\{\s*([^{}|\n/<>]{1,60})")
    re_interwiki = re.compile(r"^\[\[([a-z]{2,3}(?:-[a-z]+)?|simple|zh-min-nan|nds|als|bar|bpy|ceb|war):[^\n\]]+\]\]", re.MULTILINE)
    re_cat = re.compile(r"\[\[Category:[^\n\]]+\]\]")
    re_url = re.compile(r"https?://[^\s\]<>|\"]+")
    re_isbn = re.compile(r"\bISBN(?:-1[03])?[:\s]*[0-9X\-]{9,17}")
    re_infobox_hdr = re.compile(r"\{\{\s*[Ii]nfobox[\s_]")

    bot_patterns = {
        "us_census_rambot": re.compile(r"is a (?:city|town|village|borough|census-designated place|CDP|unincorporated community|township) in [^.\n]{0,80} County,", re.I),
        "fr_commune": re.compile(r"(?:commune in the [^.\n]{0,60} department|\{\{\s*[Ff]rench commune|\{\{Communes du )", re.I),
        "it_comune": re.compile(r"(?:\{\{\s*[Cc]omune\b|comune(?: \(municipality\))? in the Province of )", re.I),
        "pl_gmina_powiat": re.compile(r"(?:\{\{\s*(?:Gmina|Infobox Polish|Powiat)|is a village in the administrative district of Gmina )", re.I),
        "de_municipality": re.compile(r"(?:municipality in the district of |\{\{\s*Infobox German |\bGemeinde\b)", re.I),
        "sv_se_municipality": re.compile(r"(?:locality situated in [^.\n]{0,60} Municipality|municipality in [^.\n]{0,60} County, Sweden)", re.I),
        "br_municipality": re.compile(r"municipality in the state of [^.\n]{0,60} in Brazil", re.I),
        "jp_municipality": re.compile(r"(?:located in [^.\n]{0,60} Prefecture, Japan|\{\{\s*Infobox Japanese)", re.I),
        "asteroid_planet": re.compile(r"(?:main-belt asteroid|minor planet|discovered on [^.\n]{0,80} at \{\{|Orbital characteristics)", re.I),
        "species_taxobox": re.compile(r"\{\{\s*[Tt]axobox"),
        "ngc_star_astro": re.compile(r"(?:New General Catalogue|\{\{\s*(?:Starbox|Galaxybox|Constellation))", re.I),
        "airport_icao": re.compile(r"(?:\{\{\s*Airport|ICAO:|IATA:[^\n]{0,120}airport)", re.I),
        "fips_postal_area": re.compile(r"(?:FIPS code|GNIS feature ID|Area code|ZIP code)", re.I),
        "year_date_stub": re.compile(r"^\d{1,4}(?: BC)?$|^(?:January|February|March|April|May|June|July|August|September|October|November|December) \d{1,2}$"),
        "sports_season_cup": re.compile(r"(?:\{\{\s*(?:football|soccer|baseball|basketball|Infobox (?:Football|NFL|NBA|NHL|MLB|Player))|World Cup|Olympic)", re.I),
        "election_table": re.compile(r"(?:\{\{\s*Election|Election box|presidential election|parliamentary election)", re.I),
        "redirect_page": re.compile(r"#REDIRECT\s*\[\[", re.I),
        "disambig_page": re.compile(r"\{\{\s*(?:disambig|hndis|geodis|numberdis)\b", re.I),
    }

    tmpl_cnt = collections.Counter()
    tmpl_bytes = collections.Counter()
    bot_cnt = collections.Counter()
    bot_bytes = collections.Counter()

    # Exact raw pattern totals
    cat_bytes = 0
    cat_pages = 0
    iw_bytes = 0
    iw_pages = 0
    ref_bytes = 0
    ref_pages = 0
    url_bytes = 0
    url_pages = 0
    isbn_cnt = 0
    infobox_bytes = 0
    infobox_pages = 0

    total_pages = 0
    total_page_bytes = 0

    buf = b""
    page_open = b"<page>"
    page_close = b"</page>"
    with open(ENWIK9, "rb") as f:
        while True:
            chunk = f.read(16 * 1024 * 1024)
            if not chunk and not buf:
                break
            buf += chunk
            pos = 0
            while True:
                s = buf.find(page_open, pos)
                if s < 0:
                    buf = buf[max(pos, len(buf) - 16):]
                    break
                e = buf.find(page_close, s)
                if e < 0:
                    buf = buf[s:]
                    break
                e_end = e + len(page_close)
                page_b = buf[s:e_end]
                pos = e_end

                total_pages += 1
                p_len = len(page_b)
                total_page_bytes += p_len
                txt = page_b.decode("utf-8", errors="ignore")

                mt = re_title.search(txt)
                title = mt.group(1) if mt else ""

                # Template counts + approximate template slice length (up to matching }} or newline cap)
                for m in re_tmpl.finditer(txt):
                    name = m.group(1).strip().replace("_", " ")
                    if not name:
                        continue
                    tmpl_cnt[name] += 1
                    st = m.start()
                    nxt = txt.find("}}", st + 2)
                    if nxt != -1 and nxt - st <= 4096:
                        tmpl_bytes[name] += (nxt + 2 - st)
                    else:
                        tmpl_bytes[name] += min(64, p_len - st)

                # Bot/stub families
                matched_any = False
                for bname, bpat in bot_patterns.items():
                    if bname == "year_date_stub":
                        hit = bool(bpat.match(title))
                    else:
                        hit = bool(bpat.search(txt))
                    if hit:
                        bot_cnt[bname] += 1
                        bot_bytes[bname] += p_len
                        matched_any = True

                # Interwiki links
                iw_len = 0
                if "\n[[" in txt:
                    for m in re_interwiki.finditer(txt):
                        iw_len += m.end() - m.start()
                if iw_len > 0:
                    iw_pages += 1
                    iw_bytes += iw_len

                # Categories
                if "[[Category:" in txt:
                    cats = [m.end() - m.start() for m in re_cat.finditer(txt)]
                    if cats:
                        cat_pages += 1
                        cat_bytes += sum(cats)

                # Refs (O(N) string scan)
                if "<ref" in txt:
                    rlen = 0
                    rp = 0
                    while True:
                        rs = txt.find("<ref", rp)
                        if rs < 0:
                            break
                        gt = txt.find(">", rs)
                        if gt < 0:
                            break
                        if txt[gt - 1:gt] == "/":
                            rlen += (gt + 1 - rs)
                            rp = gt + 1
                        else:
                            re_end = txt.find("</ref>", gt + 1)
                            if re_end != -1 and re_end - rs <= 8192:
                                rlen += (re_end + 6 - rs)
                                rp = re_end + 6
                            else:
                                rp = gt + 1
                    if rlen > 0:
                        ref_pages += 1
                        ref_bytes += rlen

                # URLs
                if "http" in txt:
                    ub = sum(m.end() - m.start() for m in re_url.finditer(txt))
                    if ub > 0:
                        url_pages += 1
                        url_bytes += ub

                # ISBN
                if "ISBN" in txt:
                    isbn_cnt += len(re_isbn.findall(txt))

                # Infoboxes (O(N) non-backtracking scan)
                ibx_len = 0
                for m in re_infobox_hdr.finditer(txt):
                    st = m.start()
                    nxt_close = txt.find("\n}}", st)
                    if nxt_close != -1 and nxt_close - st <= 16384:
                        ibx_len += (nxt_close + 3 - st)
                    else:
                        ibx_len += min(1024, p_len - st)
                if ibx_len > 0:
                    infobox_pages += 1
                    infobox_bytes += ibx_len

                if total_pages % 50000 == 0:
                    print(f"  ... scanned {total_pages:,} pages in {time.perf_counter()-t0:.1f}s", flush=True)

            if not chunk:
                break

    dt = time.perf_counter() - t0
    print(f"Done: {total_pages:,} pages, {total_page_bytes:,} page bytes in {dt:.1f}s\n")

    print("--- A. Structural / Markup Goldmines ---")
    print(f"  Categories [[Category:...]]: {cat_pages:7,d} pages | {cat_bytes:12,d} raw B ({cat_bytes/1e6:.2f} MB)")
    print(f"  Interwiki links [[xx:...]] : {iw_pages:7,d} pages | {iw_bytes:12,d} raw B ({iw_bytes/1e6:.2f} MB)")
    print(f"  <ref>...</ref> tags        : {ref_pages:7,d} pages | {ref_bytes:12,d} raw B ({ref_bytes/1e6:.2f} MB)")
    print(f"  HTTP/HTTPS URLs            : {url_pages:7,d} pages | {url_bytes:12,d} raw B ({url_bytes/1e6:.2f} MB)")
    print(f"  Infoboxes {{{{Infobox...}}}}   : {infobox_pages:7,d} pages | {infobox_bytes:12,d} raw B ({infobox_bytes/1e6:.2f} MB)")
    print(f"  ISBN occurrences           : {isbn_cnt:7,d} matches")

    print("\n--- B. Bot / Repetitive Article Families (not mutually exclusive) ---")
    for bname, b in sorted(bot_bytes.items(), key=lambda x: x[1], reverse=True):
        print(f"  {bname:22s}: {bot_cnt[bname]:7,d} pages | {b:13,d} raw B ({b/1e6:6.2f} MB)")

    print("\n--- C. Top 30 Template Prefixes by Occurrences ---")
    for name, c in tmpl_cnt.most_common(30):
        print(f"  {name:35s}: {c:7,d} hits | ~{tmpl_bytes[name]:11,d} raw B")

    print("\n--- D. Top 30 Template Prefixes by Raw Template Bytes ---")
    for name, b in tmpl_bytes.most_common(30):
        print(f"  {name:35s}: {tmpl_cnt[name]:7,d} hits | ~{b:11,d} raw B")


if __name__ == "__main__":
    audit_stream_rate()
    audit_comp9_assets()
    audit_enwik9()
