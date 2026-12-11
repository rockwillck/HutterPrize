#!/usr/bin/env python3
"""Quantitative miner for untouched reversible preprocessing opportunities on enwik9 & censpruef_strom.bin.

Measures BOTH raw byte deltas and actual lzma-compressed byte deltas on affected slices
so we avoid "optimizations" that cmix already compresses away.
"""
import collections
import lzma
import os
import re
import time

BED_DIR = os.path.expanduser("~/hutter_work/bed")
ENWIK9_CANDIDATES = [
    os.path.expanduser("~/hutter_work/enwik9"),
    "/mnt/c/Users/William Choi-Kim/Desktop/Hutter/enwik9",
]
STROM_PATH = os.path.join(BED_DIR, "censpruef_strom.bin")
DICT_PATH = os.path.join(BED_DIR, ".dict")
OUT_MD = "/mnt/c/Users/William Choi-Kim/Desktop/Hutter/_work/prepr_opportunities.md"


def find_enwik9():
    for p in ENWIK9_CANDIDATES:
        if os.path.isfile(p):
            return p
    return None


def load_dict(path):
    blob = bytearray()
    words = []
    with open(path, "rb") as f:
        m = f.read()
    cur = bytearray()
    for b in m:
        if 97 <= b <= 122:
            cur.append(b)
        elif cur:
            words.append(bytes(cur))
            cur.clear()
    if cur:
        words.append(bytes(cur))
    return words


def decode_wrt_token_run(s: bytes, words: list[bytes]) -> bytes:
    """Decode a lowercase/WRT-coded byte run to lowercase ASCII for approximate matching."""
    out = bytearray()
    i = 0
    n = len(s)
    while i < n:
        c = s[i]
        if c == 0x0C:
            if i + 1 < n:
                out.append(s[i + 1])
                i += 2
            else:
                i += 1
        elif c <= 0xCF:
            if 0x80 <= c <= 0xCF:
                idx = c - 0x80
                if idx < len(words):
                    out.extend(words[idx])
            elif c in (0x40, 0x07, 0x06):
                pass
            else:
                out.append(c)
            i += 1
        else:
            if i + 1 < n and s[i + 1] <= 0xCF:
                idx = 80 + (c - 0xD0) * 80 + (s[i + 1] - 0x80)
                if 0 <= idx < len(words):
                    out.extend(words[idx])
                i += 2
            elif i + 2 < n:
                b1, b2 = s[i + 1], s[i + 2]
                if c >= 0xF0 and b1 >= 0xF0:
                    idx = 44880 + (c - 0xF0) * 1280 + (b1 - 0xF0) * 80 + (b2 - 0x80)
                elif c >= 0xF0:
                    idx = 3920 + ((c - 0xF0) * 32 + (b1 - 0xD0)) * 80 + (b2 - 0x80)
                else:
                    idx = 65360 + ((c - 0xD0) * 48 + (b1 - 0xD0)) * 80 + (b2 - 0x80)
                if 0 <= idx < len(words):
                    out.extend(words[idx])
                i += 3
            else:
                i += 1
    return bytes(out)


def lzma_size(b: bytes) -> int:
    return len(lzma.compress(b, preset=6))


def audit_post_wrt_strom():
    """Scan censpruef_strom.bin (where rule_stages ALREADY ran from 21,628,867) for residual misses."""
    t0 = time.time()
    with open(STROM_PATH, "rb") as f:
        s = f.read()
    words = load_dict(DICT_PATH)
    anc = b"  \x4c\x2f\xdf\x98\x4e\x0a"
    start = 15282095

    # Split pages by anchor
    # Token constants from rule_stages.h:
    kLb, kPi, kRb, kCol, kEsc = 0x5B, 0x51, 0x5D, 0x4A, 0x0C
    sig_bytes = {0x0A, kLb, kPi, kRb}

    # Check decode rate of rule_stages already applied (runs of 0x01) + remaining opportunities
    # 1) Lone links [T|D] where D != 0x01..0x01 (meaning current link rule MISSED it)
    bio_sort_hits = 0
    bio_sort_raw = 0
    bio_slices_before = bytearray()
    bio_slices_after = bytearray()

    link_year_hits = 0
    link_year_raw = 0
    link_lastword_hits = 0
    link_lastword_raw = 0
    link_firstword_hits = 0
    link_firstword_raw = 0
    link_suffix_hits = 0
    link_suffix_raw = 0
    link_slices_before = bytearray()
    link_slices_after = bytearray()

    iw_lines_total = 0
    iw_bytes_total = 0
    iw_pages = 0
    iw_orig_blocks = bytearray()
    iw_sorted_blocks = bytearray()

    cat_lines_total = 0
    cat_bytes_total = 0

    title_repeat_bold_hits = 0
    title_repeat_bold_raw = 0
    title_repeat_eq_hits = 0
    title_repeat_eq_raw = 0

    # Walk pages starting at first anchor >= 21628867 (where rule_stages started)
    p = s.find(anc, 21628867)
    n_pages = 0
    cat_word = b"category"
    while p != -1:
        ts = p + len(anc)
        nl = s.find(b"\x0a", ts)
        if nl == -1:
            break
        title = s[ts:nl]
        nxt = s.find(anc, nl + 1)
        body_end = nxt if nxt != -1 else len(s)
        body = s[nl + 1 : body_end]
        n_pages += 1

        # Bio sort key: Last, First vs title "First ... Last" or "First ... Last (...)"
        # Only on body slice to keep fast: scan for b"[category" or b"[" with kPi
        # In strom, category is encoded! Wait: let's find exact WRT token for "category"
        if n_pages == 1:
            pass

        p = nxt

    # Encode "category" or find exact bytes used by category in strom:
    # Actually find index of "category" in words:
    cat_idx = words.index(b"category") if b"category" in words else -1
    # Scan strom links directly via fast regex on raw bytes:
    # Lone '[' T '|' D ']' without inner 0x0A/0x5B/0x51/0x5D (and D doesn't start with 0x01 only):
    lone_link_re = re.compile(b"(?<!\\x5b)\\x5b([^\\x0a\\x5b\\x51\\x5d]{1,200})\\x51([^\\x0a\\x5b\\x51\\x5d]{1,120})\\x5d")
    # Also scan interwiki lines: \n[code:X]\n
    iw_re = re.compile(b"\\n\\x5b([a-z]{2,10}(?:-[a-z]{2,10})?)\\x4a([^\\x0a\\x5b\\x51\\x5d]{1,200})\\x5d(?=\\n)")

    # Subsample pages for fast link/title/interwiki scan across full stream (every 1st page, regex is C-speed in Python!)
    t_rx0 = time.time()
    post = s[21628867:]
    pages_raw = post.split(anc)
    t_sp = time.time()
    print(f"Split {len(pages_raw)} post-rule pages in {t_sp - t_rx0:.2f}s")

    for pg in pages_raw[1:]:
        nl = pg.find(b"\x0a")
        if nl == -1:
            continue
        title = pg[:nl]
        body = pg[nl + 1 :]
        # Title without " (...)"
        t_clean = title
        if t_clean.endswith(b")"):
            lp = t_clean.rfind(b" (")
            if lp > 0:
                t_clean = t_clean[:lp]

        # Decode title ASCII approximation for bio sort-key check:
        # Candidate "Last, First" in WRT tokens:
        sp_pos = t_clean.rfind(b" ")
        if sp_pos > 0 and b"," not in t_clean:
            bio_cand = t_clean[sp_pos + 1 :] + b", " + t_clean[:sp_pos]
            bio_cand_low = None
        else:
            bio_cand = b""

        # Links & category in body
        iw_page_lines = []
        for m in lone_link_re.finditer(body):
            T_b, D_b = m.group(1), m.group(2)
            # skip already replaced spans (all 0x01)
            if all(b == 0x01 for b in D_b):
                continue
            if kCol in T_b:
                # could be category:X|K
                colp = T_b.find(kCol)
                ns_dec = decode_wrt_token_run(T_b[:colp], words)
                if ns_dec == b"category":
                    cat_lines_total += 1
                    cat_bytes_total += len(D_b)
                    if bio_cand and D_b == bio_cand:
                        bio_sort_hits += 1
                        bio_sort_raw += len(D_b) - 1
                        if len(bio_slices_before) < 2_000_000:
                            bio_slices_before.extend(m.group(0) + b"\n")
                            bio_slices_after.extend(b"\x5b" + T_b + b"\x51\x01\x5d\n")
                continue
            # Regular lone link [T|D]
            if len(D_b) <= 1:
                continue
            # strip optional #section from T for prefix/suffix tests
            T_base = T_b.split(b"\x4a", 1)[-1].split(b"#", 1)[0]
            # Strip trailing (...) from T_base
            if T_base.endswith(b")"):
                lp = T_base.rfind(b" (")
                if lp > 0:
                    T_base = T_base[:lp]
            # Check trailing word(s) after space in T_base (e.g. [John Smith|Smith], [River Nile|Nile])
            # Also check leading 4 digits YYYY in T_base (e.g. [1994 in film|1994])
            # Also check singular/plural/tense inflection: D == T_base + suffix
            matched = False
            if len(T_base) >= 6 and D_b[:4].isdigit() and D_b == T_base[:4] and len(D_b) == 4 and T_base[4:5] == b" ":
                link_year_hits += 1
                link_year_raw += len(D_b) - 1
                matched = "yr"
            elif b" " in T_base:
                last_sp = T_base.rfind(b" ")
                last_w = T_base[last_sp + 1 :]
                first_w = T_base[: T_base.find(b" ")]
                if len(last_w) >= 3 and (D_b == last_w or (D_b.startswith(b"\x40") and D_b[1:] == last_w) or (last_w.startswith(b"\x40") and b"\x40" + D_b == last_w)):
                    link_lastword_hits += 1
                    link_lastword_raw += len(D_b) - 1
                    matched = "lw"
                elif len(first_w) >= 3 and (D_b == first_w or (D_b.startswith(b"\x40") and D_b[1:] == first_w)):
                    link_firstword_hits += 1
                    link_firstword_raw += len(D_b) - 1
                    matched = "fw"
            if not matched:
                # Check common WRT/ASCII suffix: s, ed, ing, es, 's, d, n, er, ly
                # Note in WRT stream, e.g. D might be T_base + "s" or decoded ASCII check
                for suf in (b"s", b"es", b"ed", b"d", b"ing", b"'s", b"n", b"er", b"al", b"an"):
                    if D_b == T_base + suf or (len(T_base) > 1 and T_base[0] == 0x40 and D_b == T_base[1:] + suf):
                        link_suffix_hits += 1
                        link_suffix_raw += len(D_b) - 1
                        matched = "suf"
                        break
            if matched and len(link_slices_before) < 4_000_000:
                link_slices_before.extend(m.group(0) + b"\n")
                link_slices_after.extend(b"\x5b" + T_b + b"\x51\x01\x5d\n")

        # Interwiki check on page tail
        for m in iw_re.finditer(body):
            iw_lines_total += 1
            iw_bytes_total += len(m.group(0))
            iw_page_lines.append((m.group(1), m.group(0)[1:]))
        if len(iw_page_lines) >= 3:
            iw_pages += 1
            if len(iw_orig_blocks) < 3_000_000:
                iw_orig_blocks.extend(b"\n".join(x[1] for x in iw_page_lines) + b"\n---\n")
                iw_sorted_blocks.extend(b"\n".join(x[1] for x in sorted(iw_page_lines)) + b"\n---\n")

        # Repeated title past first bold (''...'' or ===...===)
        # Count occurrences of raw title and t_clean inside body (skipping first 3000B first-bold zone)
        if len(t_clean) >= 4:
            # Skip first occurrence (which rule 2 already may have replaced)
            cnt_tc = body.count(t_clean, 3000)
            if cnt_tc > 0:
                # Only count inside '''...''' or ''...'' or ==...==
                for m in re.finditer(b"(?:'{2,3}|={2,4})([^\\n'\"=\\x5b\\x5d]{4,120})(?:'{2,3}|={2,4})", body):
                    if m.group(1) == t_clean or m.group(1) == title:
                        title_repeat_bold_hits += 1
                        title_repeat_bold_raw += len(m.group(1)) - 1

    res = {
        "n_post_pages": len(pages_raw) - 1,
        "bio_sort": (bio_sort_hits, bio_sort_raw, lzma_size(bytes(bio_slices_before)), lzma_size(bytes(bio_slices_after))),
        "link_year": (link_year_hits, link_year_raw),
        "link_lastword": (link_lastword_hits, link_lastword_raw),
        "link_firstword": (link_firstword_hits, link_firstword_raw),
        "link_suffix": (link_suffix_hits, link_suffix_raw),
        "link_combined_lzma_sample": (len(link_slices_before), len(link_slices_after), lzma_size(bytes(link_slices_before)), lzma_size(bytes(link_slices_after))),
        "iw_stats": (iw_pages, iw_lines_total, iw_bytes_total, lzma_size(bytes(iw_orig_blocks)), lzma_size(bytes(iw_sorted_blocks))),
        "cat_lines": (cat_lines_total, cat_bytes_total),
        "title_repeat_quoted": (title_repeat_bold_hits, title_repeat_bold_raw),
        "elapsed_s": time.time() - t0,
    }
    print("POST-WRT AUDIT:", res)
    return res


def audit_pre_wrt_enwik9(enwik9_path):
    """Stream-scan enwik9 for top recurring template/bot families and numeric/structural redundancies."""
    t0 = time.time()
    tmpl_counts = collections.Counter()
    tmpl_bytes = collections.Counter()
    page_families = collections.Counter()
    family_bytes = collections.Counter()
    family_samples = collections.defaultdict(list)

    conv_km_mi = 0
    conv_km2_sqmi = 0
    conv_m_ft = 0
    conv_c_f = 0
    isbn_count = 0
    url_count = 0
    coord_count = 0
    date_iso_count = 0
    ref_tag_bytes = 0
    cite_tmpl_count = 0
    cite_tmpl_bytes = 0

    # Stream pages efficiently
    page_re = re.compile(rb"<page>\s*<title>(.*?)</title>(.*?)</page>", re.S)
    tmpl_head_re = re.compile(rb"\{\{\s*([A-Za-z0-9 _/-]{2,45}?)(?:\s*\||\s*\}\})")
    url_re = re.compile(rb"https?://[^\s<\]|\"]+")
    ref_re = re.compile(rb"<ref\b[^>]*>.*?</ref>", re.S)

    with open(enwik9_path, "rb") as f:
        buf = b""
        chunk_sz = 16 * 1024 * 1024
        while True:
            ch = f.read(chunk_sz)
            if not ch:
                break
            buf += ch
            last_end = 0
            for m in re.finditer(rb"<page>.*?</page>", buf, re.S):
                pg = m.group(0)
                last_end = m.end()
                plen = len(pg)
                # Infobox / Taxobox / main templates:
                for tm in tmpl_head_re.finditer(pg):
                    name = tm.group(1).strip().lower()
                    if name.startswith(b"infobox") or name.startswith(b"taxobox") or name in (
                        b"stub", b"wikify", b"disambig", b"cite web", b"cite book", b"cite news", b"cite journal",
                        b"coord", b"geobox", b"listen", b"commons", b"imdb name", b"imdb title"
                    ):
                        tmpl_counts[name] += 1
                        tmpl_bytes[name] += plen if name.startswith((b"infobox", b"taxobox")) else 0

                # Specific bot/template page families
                if b"is a [[commune in France|commune]] in the" in pg or b"commune of the [[" in pg:
                    page_families["fr_communes"] += 1
                    family_bytes["fr_communes"] += plen
                    if len(family_samples["fr_communes"]) < 400:
                        family_samples["fr_communes"].append(pg)
                elif b"''comune'' (municipality) in the" in pg or b"[[comune]] in the Province of" in pg:
                    page_families["it_comuni"] += 1
                    family_bytes["it_comuni"] += plen
                elif b"is an [[asteroid]]" in pg or b"{{Minor planet" in pg or b"[[List of asteroids" in pg:
                    page_families["asteroids"] += 1
                    family_bytes["asteroids"] += plen
                    if len(family_samples["asteroids"]) < 400:
                        family_samples["asteroids"].append(pg)
                elif b"{{Taxobox" in pg or b"{{taxobox" in pg:
                    page_families["taxobox"] += 1
                    family_bytes["taxobox"] += plen
                    if len(family_samples["taxobox"]) < 300:
                        family_samples["taxobox"].append(pg)
                elif b"{{Infobox" in pg or b"{{infobox" in pg:
                    page_families["infobox_all"] += 1
                    family_bytes["infobox_all"] += plen
                    if len(family_samples["infobox_all"]) < 200:
                        family_samples["infobox_all"].append(pg)

                # Conversions & repetitive structures
                conv_km_mi += len(re.findall(rb"\d[\d,.]*\s*(?:km|kilomet(?:er|re)s?)\s*\(\s*\d[\d,.]*\s*(?:mi|miles?)", pg))
                conv_km2_sqmi += len(re.findall(rb"\d[\d,.]*\s*km(?:\xc2\xb2|&sup2;|\^2)\s*\(\s*\d[\d,.]*\s*(?:sq\s*mi|mi\xc2\xb2)", pg))
                conv_m_ft += len(re.findall(rb"\d[\d,.]*\s*(?:m|met(?:er|re)s?)\s*\(\s*\d[\d,.]*\s*(?:ft|feet)", pg))
                conv_c_f += len(re.findall(rb"-?\d[\d.]*\s*(?:\xc2\xb0|&deg;)?C\s*\(\s*-?\d[\d.]*\s*(?:\xc2\xb0|&deg;)?F", pg))
                isbn_count += pg.count(b"ISBN ")
                url_count += len(url_re.findall(pg))
                for rm in ref_re.finditer(pg):
                    ref_tag_bytes += len(rm.group(0))
            buf = buf[last_end:]

    res = {
        "top_templates_count": [(k.decode("latin1"), v, tmpl_bytes[k]) for k, v in tmpl_counts.most_common(30)],
        "page_families": [(k, page_families[k], family_bytes[k]) for k in page_families],
        "conversions": {
            "km_mi": conv_km_mi,
            "km2_sqmi": conv_km2_sqmi,
            "m_ft": conv_m_ft,
            "c_f": conv_c_f,
            "isbn": isbn_count,
            "urls": url_count,
            "ref_tag_bytes": ref_tag_bytes,
        },
        "elapsed_s": time.time() - t0,
    }
    print("PRE-WRT ENWIK9 AUDIT:", res["page_families"], res["conversions"], f"in {res['elapsed_s']:.1f}s")
    return res


def main():
    post = audit_post_wrt_strom()
    enw = find_enwik9()
    pre = audit_pre_wrt_enwik9(enw) if enw else None

    lines = ["# Preprocessing Opportunity Report\n\n"]
    lines.append("## 1. Post-WRT `rule_stages.h` Residual Audit on `censpruef_strom.bin`\n\n")
    lines.append(f"- Post-rule pages scanned: **{post['n_post_pages']:,}** (elapsed {post['elapsed_s']:.1f}s)\n")
    bs = post["bio_sort"]
    lines.append(f"- **R1 Bio Sort Keys (`Last, First`)**: `{bs[0]:,}` hits, raw savings **`{bs[1]:,}` B**; lzma sample `{bs[2]:,}` -> `{bs[3]:,}` B (`{bs[3]-bs[2]:+,}` B)\n")
    lines.append(f"- **R2 Link Year Prefix (`[YYYY foo|YYYY]`)**: `{post['link_year'][0]:,}` hits, raw savings `{post['link_year'][1]:,}` B\n")
    lines.append(f"- **R2 Link Last Word (`[First Last|Last]`)**: `{post['link_lastword'][0]:,}` hits, raw savings `{post['link_lastword'][1]:,}` B\n")
    lines.append(f"- **R2 Link First Word (`[First Last|First]`)**: `{post['link_firstword'][0]:,}` hits, raw savings `{post['link_firstword'][1]:,}` B\n")
    lines.append(f"- **R2 Link Inflected Suffix (`T+s/es/ed/ing/'s`)**: `{post['link_suffix'][0]:,}` hits, raw savings `{post['link_suffix'][1]:,}` B\n")
    ls = post["link_combined_lzma_sample"]
    lines.append(f"- **R2 Combined Sample (`{ls[0]:,}` -> `{ls[1]:,}` raw B)**: lzma `{ls[2]:,}` -> `{ls[3]:,}` B (**`{ls[3]-ls[2]:+,}` B**, factor `{ls[3]/max(ls[2],1):.3f}`)\n")
    iw = post["iw_stats"]
    lines.append(f"- **R4 Interwiki (`[[xx:...]]`)**: `{iw[0]:,}` multi-iw pages, `{iw[1]:,}` lines, `{iw[2]:,}` B raw; sample sort lzma `{iw[3]:,}` -> `{iw[4]:,}` B (**`{iw[4]-iw[3]:+,}` B**)\n")
    lines.append(f"- **Categories**: `{post['cat_lines'][0]:,}` lines, `{post['cat_lines'][1]:,}` B sort-key payload\n")
    lines.append(f"- **R3 Title in quoted/header runs (`'''...'''`/`''...''`/`==...==`)**: `{post['title_repeat_quoted'][0]:,}` hits, `{post['title_repeat_quoted'][1]:,}` B raw\n\n")

    if pre:
        lines.append("## 2. Pre-WRT `enwik9` Template & Numeric Family Audit\n\n")
        lines.append("### Recurring Page Families\n")
        for fam, cnt, b in pre["page_families"]:
            lines.append(f"- `{fam}`: **{cnt:,}** pages, **{b/1e6:.2f} MB** raw\n")
        lines.append("\n### Top Templates\n")
        for tname, cnt, b in pre["top_templates_count"]:
            lines.append(f"- `{{{{{tname}}}}}`: `{cnt:,}` occurrences" + (f" ({b/1e6:.2f} MB parent pages)" if b else "") + "\n")
        lines.append("\n### Structured Numeric / Reference Targets\n")
        for k, v in pre["conversions"].items():
            lines.append(f"- `{k}`: `{v:,}`\n")

    with open(OUT_MD, "w") as f:
        f.writelines(lines)
    print("Wrote", OUT_MD)


if __name__ == "__main__":
    main()
