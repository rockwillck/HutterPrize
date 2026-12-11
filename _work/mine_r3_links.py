#!/usr/bin/env python3
"""Mine remaining structural link/sort-key opportunities AFTER R1+R2 on ~/hutter_work/bed_rules/strom_r12.bin."""
import collections
import os
import time

STROM = os.path.expanduser("~/hutter_work/bed_rules/strom_r12.bin")
DICT_PATH = os.path.expanduser("~/hutter_work/bed/.dict")
ANFANG = 19432272
ANC = b"  \x4c\x2f\xdf\x98\x4e\x0a"
kMk, kLb, kPi, kRb, kCol, kEsc = 0x01, 0x5B, 0x51, 0x5D, 0x4A, 0x0C

# Load WRT word table for readability in diagnostics
words = []
cur = bytearray()
for b in open(DICT_PATH, "rb").read():
    if 97 <= b <= 122: cur.append(b)
    elif cur: words.append(bytes(cur).decode()); cur.clear()
if cur: words.append(bytes(cur).decode())

def dec(bs):
    out, i = [], 0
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

t0 = time.perf_counter()
stats = collections.Counter()
save_bytes = collections.Counter()
examples = collections.defaultdict(list)

# Stream in 80MB chunks aligned cleanly on page anchor ANC
with open(STROM, "rb") as f:
    f.seek(ANFANG)
    rem = b""
    total_pages = 0
    total_bytes = 0
    while True:
        chunk = f.read(80 * 1024 * 1024)
        if not chunk:
            parts = (rem).split(ANC)
            rem = b""
        else:
            buf = rem + chunk
            parts = buf.split(ANC)
            rem = parts.pop()
        for pg in parts:
            if not pg:
                continue
            total_pages += 1
            total_bytes += len(pg)
            nl = pg.find(b"\n")
            title = pg[:nl] if nl >= 0 else b""
            seen_links = collections.Counter()
            n = len(pg)
            i = 0
            while i < n:
                if pg[i] != kLb or (i > 0 and pg[i - 1] == kLb) or (i + 1 < n and pg[i + 1] == kLb):
                    i += 1
                    continue
                # Find unescaped kPi or kRb inside link (skip nested '[' / 0x0C escapes)
                j = i + 1
                pi_pos = -1
                ok = True
                while j < n:
                    b = pg[j]
                    if b == kEsc:
                        j += 2
                        continue
                    if b == kLb or b == 0x0A:
                        ok = False
                        break
                    if b == kPi and pi_pos < 0:
                        pi_pos = j
                    elif b == kRb:
                        break
                    j += 1
                if not ok or j >= n or pg[j] != kRb:
                    i += 1
                    continue
                if pi_pos > i and j > pi_pos + 1:
                    tgt = pg[i + 1 : pi_pos]
                    lbl = pg[pi_pos + 1 : j]
                    # Skip already-collapsed kMk links
                    if not all(c == kMk for c in lbl):
                        stats["unreplaced_piped"] += 1
                        save_bytes["unreplaced_piped_len"] += len(lbl)
                        seen_links[(tgt, lbl)] += 1
                        if seen_links[(tgt, lbl)] > 1:
                            stats["repeat_same_page"] += 1
                            save_bytes["repeat_same_page"] += max(0, len(lbl) - 2)
                        # Strip namespace kCol from target for base
                        col = tgt.find(kCol)
                        base = tgt[col + 1 :] if col >= 0 else tgt
                        # Toggle first char case helper
                        def eq_ci_first(a, b):
                            if a == b: return True
                            if len(a) != len(b) or not a: return False
                            if a[1:] != b[1:]: return False
                            return (a[0] ^ 0x20) == b[0] and ((65 <= a[0] <= 90) or (97 <= a[0] <= 122))
                        # 1) Suffix: lbl starts with base (up to first-char toggle) + <=6 bytes
                        if len(lbl) > len(base) and len(lbl) - len(base) <= 8 and eq_ci_first(lbl[: len(base)], base):
                            suf = lbl[len(base) :]
                            stats["suffix_link"] += 1
                            save_bytes["suffix_link"] += max(0, len(base) - 2)
                            if len(examples["suffix_link"]) < 8:
                                examples["suffix_link"].append((dec(tgt), dec(lbl), dec(suf)))
                        # 2) Multi-word 2-word prefix/suffix or word subset of base
                        elif base and lbl != base:
                            bw = base.split(b" ")
                            lw = lbl.split(b" ")
                            if len(bw) >= 3 and len(lw) >= 2 and all(w in bw for w in lw):
                                stats["word_subset_2plus"] += 1
                                save_bytes["word_subset_2plus"] += max(0, len(lbl) - 2)
                                if len(examples["word_subset_2plus"]) < 8:
                                    examples["word_subset_2plus"].append((dec(tgt), dec(lbl)))
                            elif ":" in dec(base) or kCol in base:
                                stats["colon_link"] += 1
                                save_bytes["colon_link"] += max(0, len(lbl) - 3)
                            elif len(lbl) >= 4 and (lbl in base or lbl.lower() in base.lower()):
                                stats["substr_ci"] += 1
                                save_bytes["substr_ci"] += max(0, len(lbl) - 3)
                                if len(examples["substr_ci"]) < 8:
                                    examples["substr_ci"].append((dec(tgt), dec(lbl)))
                            else:
                                if len(examples["other_piped"]) < 15:
                                    examples["other_piped"].append((dec(tgt), dec(lbl)))
                i = j + 1
        if not chunk:
            break

print(f"Scanned {total_pages:,} pages ({total_bytes:,} B) in {time.perf_counter()-t0:.1f}s")
print("=== Remaining Piped Link Stats ===")
for k, v in stats.most_common():
    print(f"  {k:22s}: count={v:9,d} | est_raw_save={save_bytes.get(k, save_bytes.get(k+'_len', 0)):10,d} B")
print(f"  total raw piped lbl bytes left: {save_bytes['unreplaced_piped_len']:,} B")
for k, exs in examples.items():
    print(f"\nExamples [{k}]:")
    for e in exs:
        print(" ", e)
