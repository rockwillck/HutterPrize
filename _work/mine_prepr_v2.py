#!/usr/bin/env python3
"""Deep scan of unmatched category sort keys, link suffixes/prefixes in censpruef_strom.bin,
and .main_phda9prepr post-phda9 opportunities."""
import collections
import os
import re
import time

BED_DIR = os.path.expanduser("~/hutter_work/bed")
STROM_PATH = os.path.join(BED_DIR, "censpruef_strom.bin")
DICT_PATH = os.path.join(BED_DIR, ".dict")
PHDA9_PATH = os.path.join(BED_DIR, ".main_phda9prepr")
OUT_MD = "/mnt/c/Users/William Choi-Kim/Desktop/Hutter/_work/prepr_opportunities.md"


def load_dict(path):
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


def encode_word_map(words):
    """Exact WRT encoding for single lowercase ASCII words."""
    # From rule_stages.h CodeIdx inverse:
    w2tok = {}
    for idx, w in enumerate(words):
        if idx < 80:
            w2tok[w] = bytes([0x80 + idx])
        elif idx < 80 + 32 * 80:  # 2-byte
            k = idx - 80
            b0 = 0xD0 + (k // 80)
            b1 = 0x80 + (k % 80)
            w2tok[w] = bytes([b0, b1])
        # Stop at 2640 for quick common words like "the", "a", "an", "category"
        if idx > 3000:
            break
    return w2tok


def main():
    t0 = time.time()
    words = load_dict(DICT_PATH)
    w2tok = encode_word_map(words)
    for w in (b"category", b"the", b"of", b"in", b"and", b"list", b"a", b"an"):
        print(f"WRT token for {w!r}: idx={words.index(w) if w in words else -1}, tok={w2tok.get(w)!r}")

    with open(STROM_PATH, "rb") as f:
        s = f.read()
    anc = b"  \x4c\x2f\xdf\x98\x4e\x0a"
    pages = s[21628867:].split(anc)[1:]

    cat_tok = w2tok[b"category"]
    # Exact pattern for [category:X|K] or [Category:X|K]
    cat_re = re.compile(rb"\x5b(?:\x40)?" + re.escape(cat_tok) + rb"\x4a([^\x0a\x5b\x51\x5d]{1,200})\x51([^\x0a\x5b\x51\x5d]{1,200})\x5d")

    the_cap = b"\x40" + w2tok[b"the"] + b" "  # "The " in WRT
    a_cap = b"\x40" + b"\xc4" + b" "         # wait: in WRT, "A " might be 0x40 + 0xC4 ("a")! Let's inspect actual titles starting with "The " or "A "
    cat_stats = collections.Counter()
    cat_bytes = collections.Counter()
    unmatched_samples = []

    for pg in pages:
        nl = pg.find(b"\x0a")
        if nl == -1:
            continue
        title = pg[:nl]
        body = pg[nl + 1 :]
        t_clean = title
        if t_clean.endswith(b")"):
            lp = t_clean.rfind(b" (")
            if lp > 0:
                t_clean = t_clean[:lp]

        # Build candidates
        cands = {}
        if b"," not in t_clean and b" " in t_clean:
            sp_last = t_clean.rfind(b" ")
            cands["last_comma_first"] = t_clean[sp_last + 1 :] + b", " + t_clean[:sp_last]
            sp_first = t_clean.find(b" ")
            cands["first_rest_comma"] = t_clean[sp_first + 1 :] + b", " + t_clean[:sp_first]
        if t_clean.startswith(the_cap):
            cands["strip_the_comma"] = t_clean[len(the_cap) :] + b", " + the_cap[:-1]
            cands["strip_the_only"] = t_clean[len(the_cap) :]
        # Plural / quote stripped?
        for m in cat_re.finditer(body):
            K = m.group(2)
            if all(b == 0x01 for b in K):
                cat_stats["already_M"] += 1
                continue
            hit = None
            for nm, cv in cands.items():
                if K == cv:
                    hit = nm
                    break
            if hit is None and K.startswith(b"\x40") and K[1:] == t_clean:
                hit = "tog_title"
            elif hit is None and t_clean.startswith(b"\x40") and K == t_clean[1:]:
                hit = "low_title"
            elif hit is None and (t_clean + b", " == K[:len(t_clean)+2]):
                hit = "title_prefix_comma"
            if hit:
                cat_stats[hit] += 1
                cat_bytes[hit] += len(K) - 1
            else:
                cat_stats["unmatched"] += 1
                cat_bytes["unmatched"] += len(K)
                if len(unmatched_samples) < 25:
                    unmatched_samples.append((title, K))

    # Also check link [T|D] candidates more finely
    lone_link_re = re.compile(rb"(?<!\x5b)\x5b([^\x0a\x5b\x51\x5d]{1,200})\x51([^\x0a\x5b\x51\x5d]{1,120})\x5d")
    link_stats = collections.Counter()
    link_bytes = collections.Counter()
    of_tok = w2tok.get(b"of", b"of")
    for pg in pages[::2]:  # every 2nd page (still 85k pages, very fast)
        for m in lone_link_re.finditer(pg):
            T_b, D_b = m.group(1), m.group(2)
            if all(b == 0x01 for b in D_b) or len(D_b) <= 1 or b"\x4a" in T_b:
                continue
            T_base = T_b.split(b"#", 1)[0]
            if T_base.endswith(b")"):
                lp = T_base.rfind(b" (")
                if lp > 0:
                    T_base = T_base[:lp]
            # Check comma-cut? Already in rule_stages!
            if b" " in T_base:
                sp1 = T_base.find(b" ")
                sp2 = T_base.rfind(b" ")
                fw = T_base[:sp1]
                lw = T_base[sp2 + 1 :]
                rest_after_first = T_base[sp1 + 1 :]
                before_last = T_base[:sp2]
                if len(D_b) == 4 and D_b[:4].isdigit() and T_base[:5] == D_b + b" ":
                    link_stats["year_4"] += 1; link_bytes["year_4"] += len(D_b) - 1
                elif len(fw) >= 3 and (D_b == fw or D_b == b"\x40" + fw or b"\x40" + D_b == fw):
                    link_stats["first_word"] += 1; link_bytes["first_word"] += len(D_b) - 1
                elif len(lw) >= 3 and (D_b == lw or D_b == b"\x40" + lw or b"\x40" + D_b == lw):
                    link_stats["last_word"] += 1; link_bytes["last_word"] += len(D_b) - 1
                elif T_base.startswith(the_cap) and (D_b == rest_after_first or D_b == rest_after_first[1:]):
                    link_stats["strip_The"] += 1; link_bytes["strip_The"] += len(D_b) - 1
                elif D_b == before_last or (before_last.startswith(b"\x40") and D_b == before_last[1:]):
                    link_stats["drop_last_word"] += 1; link_bytes["drop_last_word"] += len(D_b) - 1

    print("CAT_STATS:", cat_stats)
    print("CAT_BYTES:", cat_bytes)
    print("UNMATCHED CAT SAMPLES:", [(t[:35], k[:35]) for t, k in unmatched_samples[:12]])
    print("LINK_STATS (x2 for full):", {k: (v * 2, link_bytes[k] * 2) for k, v in link_stats.items()})

    with open(OUT_MD, "a") as f:
        f.write("\n## 3. Deep Sort-Key & Link Candidate Breakdown (`mine_prepr_v2.py`)\n\n")
        f.write("### Category Sort Keys\n")
        for k, v in cat_stats.most_common():
            f.write(f"- `{k}`: `{v:,}` hits (`{cat_bytes[k]:,}` B raw)\n")
        f.write("\n### Link Display Text Candidates (extrapolated x2 from 50% sample)\n")
        for k, v in link_stats.most_common():
            f.write(f"- `{k}`: `{v*2:,}` hits (`{link_bytes[k]*2:,}` B raw)\n")
    print(f"Elapsed {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
