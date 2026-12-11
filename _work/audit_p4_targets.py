#!/usr/bin/env python3
"""Fast read-only Pillar 4 audit over enwik9:
1. Skipped census-class pages (why ~503 Rambot pages fail censblock_seite.h Teile/Nimmt)
2. Infobox & prose numeric repeats / unit spellings missed by computed_values.h
3. Date / Birth / Death / Table / Coordinate patterns not yet fed as TF1 copy hints
"""
import re
import time
from collections import Counter

PATH = r"c:\Users\William Choi-Kim\Desktop\Hutter\enwik9"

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

KCEN_PHRASES = (
    b"According to the [[United States Census Bureau]],",
    b"According to the [[U.S. Census Bureau]],",
    b"As of the [[2000]] census,",
    b"According to the [[2000]] census, ",
    b"According to the [[United States Census Bureau|U.S. Census Bureau]],",
    b"According to the [[US Census Bureau]], ",
    b"According to the U.S. Census,",
    b"As of the 2000 ",
    b"As of the census of 2000,",
)

RE_TITLE = re.compile(rb"<title>(.*?)</title>")
RE_UNITS_EXTRA = re.compile(
    rb"\d[\d.,]*\s+(?:sq\s*mi|sq\s*km|km\xc2\xb2|mi\xc2\xb2|km\^2|mi\^2|m\xc2\xb2|ft\xc2\xb2|sq\s*ft|square\s+kilomet(?:er|re)s?|square\s+feet|cubic\s+met(?:er|re)s?|cubic\s+feet|kilograms?|tonnes?|metric\s+tons?|knots?|m/s|km/h)\b",
    re.I,
)
RE_SUP2 = re.compile(rb"\d[\d.,]*\s*(?:km|mi|m|ft)\xc2\xb2")
RE_SQ_ABBR = re.compile(rb"\d[\d.,]*\s*sq\.?\s*(?:mi|km|ft|yd|m)\b", re.I)
RE_INFOBOX_NUM = re.compile(rb"(?m)^\s*\|\s*([A-Za-z0-9_ ]{2,28}?)\s*=\s*([0-9][0-9,\.]{1,14})\b")
RE_PERS_BIRTH = re.compile(rb"(?:\(\s*(?:born\s+)?|\bb\.\s*|'''[^']{2,60}'''\s*\([^)]*?\b)(1[4-9]\d\d|200[0-6])\b")
RE_COORD_DEC = re.compile(rb"\{\{[Cc]oor[^}\n]{4,60}\}\}|\b\d{1,2}\.\d{3,6}[,\s]+-?\d{1,3}\.\d{3,6}\b")
RE_YEAR_LIST = re.compile(rb"(?m)^\*\s*\[\[(1[5-9]\d\d|200\d)\]\]")


def main() -> None:
    t0 = time.perf_counter()
    n_pages = 0
    census_caught = 0
    census_caught_bytes = 0
    census_missed_kcen = 0
    census_missed_kcen_bytes = 0
    miss_reasons = Counter()

    rambot_words_missed = 0
    rambot_missed_bytes = 0

    sup2_hits = 0
    sq_abbr_hits = 0
    infobox_num_pages = 0
    infobox_exact_repeats = 0
    infobox_exact_digits_bytes = 0
    coord_pages = 0
    coord_hits = 0
    year_list_lines = 0
    pers_birth_pages = 0
    pers_birth_no_persondata = 0

    buf = bytearray()
    with open(PATH, "rb") as f:
        while True:
            chunk = f.read(16 * 1024 * 1024)
            if not chunk:
                break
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
                n_pages += 1

                mt = RE_TITLE.search(page)
                title = mt.group(1) if mt else b""
                tx0 = page.find(b"<text")
                gt = page.find(b">", tx0) if tx0 >= 0 else -1
                tx1 = page.rfind(b"</text>")
                body = page[gt + 1 : tx1] if (gt >= 0 and tx1 > gt and page[gt - 1 : gt] != b"/") else b""

                # Check censblock_seite.h Teile & Nimmt
                comma = title.rfind(b", ")
                has_state = comma > 0 and title[comma + 2 :] in US_STATES
                has_phr = (
                    b" people, " in body
                    and b" households, and " in body
                    and b" families residing in the " in body
                )
                if has_state and has_phr:
                    census_caught += 1
                    census_caught_bytes += len(page)
                    continue

                has_kcen = any(p in body for p in KCEN_PHRASES)
                if has_kcen or has_phr:
                    census_missed_kcen += 1
                    census_missed_kcen_bytes += len(page)
                    if not has_state and has_phr:
                        miss_reasons["no_comma_us_state_title_but_has_census_sentence"] += 1
                    elif has_state and not has_phr:
                        miss_reasons["has_us_state_title_kcen_but_modified_sentence"] += 1
                    else:
                        miss_reasons["neither_state_nor_full_sentence"] += 1
                    if b"The racial makeup of the " in body or b"According to the [[United States Census Bureau]]" in body:
                        rambot_words_missed += 1
                        rambot_missed_bytes += len(page)
                    continue

                # Non-census article opportunities:
                if body and not body.startswith(b"#REDIRECT") and not body.startswith(b"#redirect"):
                    if b"\xc2\xb2" in body:
                        sup2_hits += len(RE_SUP2.findall(body))
                    if b"sq " in body or b"Sq " in body:
                        sq_abbr_hits += len(RE_SQ_ABBR.findall(body))
                    if b"{{" in body and b"|" in body:
                        ib_matches = RE_INFOBOX_NUM.findall(body[:4096])
                        if ib_matches:
                            vals = {v for _, v in ib_matches if len(v) >= 3 and not (len(v) == 4 and v[:2] in (b"18", b"19", b"20"))}
                            if vals:
                                infobox_num_pages += 1
                                rest = body[1500:]
                                for v in vals:
                                    cnt = rest.count(v)
                                    if cnt > 0:
                                        infobox_exact_repeats += cnt
                                        infobox_exact_digits_bytes += cnt * len(v)
                    if b"{{coor" in body.lower():
                        hits = RE_COORD_DEC.findall(body)
                        if hits:
                            coord_pages += 1
                            coord_hits += len(hits)
                    if b"\n* [[" in body:
                        year_list_lines += len(RE_YEAR_LIST.findall(body))
                    if RE_PERS_BIRTH.search(body[:1200]):
                        pers_birth_pages += 1
                        if b"DATE OF BIRTH" not in body:
                            pers_birth_no_persondata += 1
            if pos:
                del buf[:pos]

    dt = time.perf_counter() - t0
    print(f"Scanned {n_pages:,} pages in {dt:.1f}s")
    print(f"Census caught by Teile+Nimmt: {census_caught:,} pages ({census_caught_bytes/1e6:.2f} MB)")
    print(f"Census/kCen MISSED pages: {census_missed_kcen:,} pages ({census_missed_kcen_bytes/1e6:.2f} MB)")
    for k, v in miss_reasons.most_common():
        print(f"  reason[{k}]: {v:,}")
    print(f"  Rambot-phrase missed subset: {rambot_words_missed:,} pages ({rambot_missed_bytes/1e6:.2f} MB)")
    print("\nNon-census zero-byte TF1 hint / transform opportunities:")
    print(f"  UTF-8 superscript ^2 units (e.g. km\\xc2\\xb2): {sup2_hits:,} occurrences")
    print(f"  Abbreviated sq units (sq mi/sq km/sq ft):      {sq_abbr_hits:,} occurrences")
    print(f"  Infobox non-year numbers repeated later in body: {infobox_exact_repeats:,} repeats across {infobox_num_pages:,} pages ({infobox_exact_digits_bytes/1e3:.1f} KB raw digits)")
    print(f"  Coordinate templates/decimals ({{{{coor...}}}}):   {coord_hits:,} hits across {coord_pages:,} pages")
    print(f"  Chronological '* [[YYYY]]' list items:         {year_list_lines:,} lines")
    print(f"  Lead birth-year without Persondata:            {pers_birth_no_persondata:,} / {pers_birth_pages:,} bio pages")


if __name__ == "__main__":
    main()
