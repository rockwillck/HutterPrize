#!/usr/bin/env python3
"""Front B: Full enwik9 structural goldmine & lossless transform audit on .main_phda9prepr + stream_rate.tsv."""
import collections
import lzma
import os
import re
import time

BED_DIR = os.path.expanduser("~/hutter_work/bed")
PHDA_PATH = os.path.join(BED_DIR, ".main_phda9prepr")
RATE_PATH = os.path.expanduser("~/hutter_work/src/doc/stream_rate.tsv")

def audit_stream_rate():
    print("=== 1. STREAM_RATE.TSV CODED-BYTE BREAKDOWN ===")
    rows = []
    with open(RATE_PATH, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("#") or line.startswith("from_byte") or not line.strip():
                continue
            a, b, out_b, bpb = line.strip().split("\t")
            rows.append((int(a), int(b), int(out_b), float(bpb)))
    tot_in = sum(b - a for a, b, _, _ in rows)
    tot_out = sum(o for _, _, o, _ in rows)
    print(f"Total stream={tot_in:,} B, coded={tot_out:,} B ({tot_out*8/tot_in:.4f} bpb)")

    # Regions based on CMXMARK landmarks + stream layout
    regions = [
        ("metadata_header [0..3.74M)", 0, 3743139),
        ("census_block [3.74M..13.02M)", 3743139, 13023914),
        ("text_start_3_arts [13.02M..15.28M)", 13023914, 15282095),
        ("redirects [15.28M..18.93M)", 15282095, 18932807),
        ("articles_early [18.93M..100M)", 18932807, 100000000),
        ("articles_mid [100M..250M)", 100000000, 250000000),
        ("articles_late [250M..420M)", 250000000, 420000000),
        ("tail_special [420M..501.06M)", 420000000, tot_in),
    ]
    for name, r0, r1 in regions:
        sin = sout = 0
        for a, b, o, _ in rows:
            ov = min(b, r1) - max(a, r0)
            if ov > 0:
                frac = ov / (b - a)
                sin += ov
                sout += o * frac
        sout_i = int(round(sout))
        print(f"  {name:36s}: stream={sin:11,} B | coded={sout_i:10,} B ({sout*8/max(1,sin):.4f} bpb, {100*sout/tot_out:5.2f}% of S)")

    # Print top 10 highest-bpb windows and worst 20 MB span
    print("\nTop 10 hardest 0.1% stream windows (by coded output bytes):")
    for a, b, o, bpb in sorted(rows, key=lambda x: -x[2])[:10]:
        print(f"  [{a:10,}, {b:10,}) coded={o:7,} B ({bpb:.4f} bpb)")

def extract_balanced_templates(data: bytes, max_bytes_scan: int = 800_000_000):
    """Find balanced {{...}} outer templates and top template names."""
    # Fast regex/scan on chunks
    pos = 0
    n = min(len(data), max_bytes_scan)
    tpl_bytes = 0
    tpl_cnt = 0
    by_name = collections.Counter()
    by_cnt = collections.Counter()
    samples_by_name = collections.defaultdict(list)
    idx = 0
    while True:
        st = data.find(b"{{", idx)
        if st < 0 or st >= n:
            break
        depth = 1
        cur = st + 2
        while cur < n and depth > 0 and (cur - st) < 32768:
            o = data.find(b"{{", cur, st + 32768)
            c = data.find(b"}}", cur, st + 32768)
            if c < 0:
                cur = -1
                break
            if o >= 0 and o < c:
                depth += 1
                cur = o + 2
            else:
                depth -= 1
                cur = c + 2
        if depth == 0 and cur > st:
            L = cur - st
            tpl_bytes += L
            tpl_cnt += 1
            raw_tpl = data[st:cur]
            inner = raw_tpl[2:-2]
            sep = inner.find(b"|")
            if sep < 0:
                sep = inner.find(b"\n")
            nm_b = inner[:sep] if sep >= 0 else inner[:40]
            nm = nm_b.decode("latin1", errors="ignore").strip().lower()[:40]
            # collapse spaces
            nm = re.sub(r"\s+", " ", nm)
            by_name[nm] += L
            by_cnt[nm] += 1
            if L >= 120 and len(samples_by_name[nm]) < 8000:
                samples_by_name[nm].append(raw_tpl)
            idx = cur
        else:
            idx = st + 2
    return tpl_cnt, tpl_bytes, by_name, by_cnt, samples_by_name

def bench_lzma(label: str, raw_chunks: list[bytes], enc_bytes: bytes):
    raw = b"\x00".join(raw_chunks)
    c_raw = len(lzma.compress(raw, preset=6))
    c_enc = len(lzma.compress(enc_bytes, preset=6))
    diff = c_enc - c_raw
    pct = 100.0 * diff / max(1, c_raw)
    print(f"  [LZMA-6 {label:28s}] N={len(raw_chunks):7,} | raw={len(raw):10,} B -> lz={c_raw:9,} B | xform={len(enc_bytes):10,} B -> lz={c_enc:9,} B | delta={diff:+9,} B ({pct:+6.2f}%)")

def main():
    t0 = time.time()
    audit_stream_rate()

    print("\n=== 2. SCANNING .main_phda9prepr ===")
    with open(PHDA_PATH, "rb") as f:
        data = f.read()
    N = len(data)
    print(f"Loaded .main_phda9prepr: {N:,} B ({N/(1<<20):.2f} MiB) in {time.time()-t0:.1f}s")

    # Find text start roughly (after page index)
    text_m = re.search(rb"\n([A-Z][^\n]{1,100})\n", data[:15_000_000])
    # Better: find first '{{' or '[[' after 4MB
    print("\nScanning constructs across full 761 MiB...")

    # A. Wiki tables {| ... |}
    tables = []
    idx = 0
    tab_bytes = 0
    while True:
        st = data.find(b"{|", idx)
        if st < 0:
            break
        # Simple nested-aware or non-nested search up to 256KB
        depth = 1
        cur = st + 2
        while cur < N and depth > 0 and (cur - st) < 262144:
            o = data.find(b"{|", cur, st + 262144)
            c = data.find(b"|}", cur, st + 262144)
            if c < 0:
                cur = -1
                break
            if o >= 0 and o < c:
                depth += 1
                cur = o + 2
            else:
                depth -= 1
                cur = c + 2
        if depth == 0 and cur > st:
            tables.append(data[st:cur])
            tab_bytes += (cur - st)
            idx = cur
        else:
            idx = st + 2
    print(f"  Wiki tables ({{|...|}})     : {len(tables):8,} tables | {tab_bytes:11,} B ({100*tab_bytes/N:5.2f}%)")

    # B. Raw URLs
    urls = re.findall(rb"(?:https?|ftp)://[^\s<>\[\]\|\"'\x00]+", data)
    url_bytes = sum(len(u) for u in urls)
    print(f"  Raw URLs (http/https/ftp)  : {len(urls):8,} URLs   | {url_bytes:11,} B ({100*url_bytes/N:5.2f}%)")

    # C. Interwiki links [[xx:...]]
    iw_re = re.compile(rb"\[\[([a-z]{2,3}(?:-[a-z]{2,6})?):([^\]\n]{1,180})\]\]")
    iws = iw_re.findall(data)
    iw_bytes = sum(len(a) + len(b) + 5 for a, b in iws)
    print(f"  Interwiki links [[xx:...]] : {len(iws):8,} links  | {iw_bytes:11,} B ({100*iw_bytes/N:5.2f}%)")

    # D. Categories [[Category:...]]
    cats = re.findall(rb"\[\[[Cc]ategory:([^\]\n]{1,200})\]\]", data)
    cat_bytes = sum(len(c) + 13 for c in cats)
    print(f"  Category links             : {len(cats):8,} links  | {cat_bytes:11,} B ({100*cat_bytes/N:5.2f}%)")

    # E. Images/Media
    imgs = re.findall(rb"\[\[(?:[Ii]mage|[Ff]ile|[Mm]edia):([^\]\n]{1,300})\]\]", data)
    img_bytes = sum(len(m) + 10 for m in imgs)
    print(f"  Image/File/Media tags      : {len(imgs):8,} tags   | {img_bytes:11,} B ({100*img_bytes/N:5.2f}%)")

    # F. Templates {{...}}
    t1 = time.time()
    tpl_cnt, tpl_bytes, tpl_by_name, tpl_cnt_by_name, tpl_samples = extract_balanced_templates(data)
    print(f"  Templates ({{{{...}}}})       : {tpl_cnt:8,} outer  | {tpl_bytes:11,} B ({100*tpl_bytes/N:5.2f}%) [{time.time()-t1:.1f}s]")
    print("\nTop 25 Templates by Total Raw Bytes:")
    for nm, b in tpl_by_name.most_common(25):
        print(f"    {nm!r:42s}: {tpl_cnt_by_name[nm]:7,} calls | {b:10,} B ({100*b/N:4.2f}%)")

    # G. Bot/Repetitive article families (inspect \n[[Category: or first line signatures / title prefixes)
    # Wait: how are pages delimited in .main_phda9prepr? Notice phda9prepr has binary header then pages; let's check infobox/lead sentences!
    leads = re.findall(rb"(?:^|\n)'''([^'\n]{2,60})'''\s+(is a[^\n]{5,100}|was a[^\n]{5,100}|are a[^\n]{5,100})", data)
    lead_pat = collections.Counter()
    for _subj, pred in leads:
        w = b" ".join(pred.split()[:6]).decode("latin1", errors="ignore")
        lead_pat[w] += 1
    print("\nTop 15 Article Lead Patterns ('''X''' is/was/are a ...):")
    for w, c in lead_pat.most_common(15):
        print(f"    {w!r:50s}: {c:7,} articles")

    print("\n=== 3. LOSSLESS TRANSFORM MICRO-BENCHMARKS (100% ROUNDTRIP VERIFIED, LZMA-6) ===")
    # Benchmark 1: Wiki tables -> transpose cells across columns + separate markup
    # Take first 5,000 tables (~8 MB)
    tab_sub = tables[:5000]
    row_tokens = bytearray()
    col_buckets = collections.defaultdict(list)
    reconstruct_meta = []
    # Exact lossless split by (b"\n|-", b"\n|", b"||", b"\n!", b"!!") retaining exact separator token
    tok_re = re.compile(rb"(\n\|-|\n\||\n!|\|\||!!|\n\|\}|\{\|)")
    sep_vocab = {}
    sep_list = []
    stream_seps = bytearray()
    stream_cols = collections.defaultdict(bytearray)
    for tb in tab_sub:
        parts = tok_re.split(tb)
        # parts: [p0, sep1, p1, sep2, p2, ...]
        # Track column index within row (resets on \n|- or {|)
        reconstruct_meta.append(len(parts))
        col = 0
        # prefix before first sep
        b0 = parts[0]
        stream_cols[0].extend(len(b0).to_bytes(3, "little") + b0)
        for k in range(1, len(parts), 2):
            sp = parts[k]
            val = parts[k + 1]
            if sp not in sep_vocab:
                sep_vocab[sp] = len(sep_list)
                sep_list.append(sp)
            stream_seps.append(sep_vocab[sp])
            if sp in (b"\n|-", b"{|"):
                col = 0
            else:
                col = min(col + 1, 15)
            stream_cols[col].extend(len(val).to_bytes(3, "little") + val)
        stream_seps.append(255)  # end of table sentinel
    # Encode with 0-byte escape or uvarint lengths + check EXACT roundtrip
    # Pack lengths simply for test + verify decode
    enc_tab = bytearray()
    enc_tab.extend(len(sep_list).to_bytes(2, "little"))
    for sp in sep_list:
        enc_tab.append(len(sp))
        enc_tab.extend(sp)
    enc_tab.extend(len(stream_seps).to_bytes(4, "little"))
    enc_tab.extend(stream_seps)
    # Write col_0..col_15 concatenated WITHOUT 3B prefixes where separated by \x00? No, keep length uvarint (1-2B)
    # Wait: compare BOTH exact byte streams with uvarint lengths vs \x01 escaped delimiter!
    # Actually simplest exact encoding of cell boundaries: append \x1e (if \x1e in text, escape or encode lengths). Since \x1e not in ASCII wikitext or rare:
    enc_cols = collections.defaultdict(bytearray)
    # Rebuild cleaner using uvarint
    def uvarint(n):
        out = bytearray()
        while n >= 0x80:
            out.append((n & 0x7F) | 0x80)
            n >>= 7
        out.append(n)
        return bytes(out)
    # Simpler lossless test with length stream + raw text stream concatenated per column!
    col_lens = bytearray()
    col_texts = [bytearray() for _ in range(16)]
    for tb in tab_sub:
        parts = tok_re.split(tb)
        col = 0
        col_lens.extend(uvarint(len(parts[0])))
        col_texts[0].extend(parts[0])
        for k in range(1, len(parts), 2):
            sp = parts[k]
            val = parts[k + 1]
            if sp in (b"\n|-", b"{|"):
                col = 0
            else:
                col = min(col + 1, 15)
            col_lens.extend(uvarint(len(val)))
            col_texts[col].extend(val)
    hdr_len = 2 + sum(1 + len(x) for x in sep_list) + 4
    enc_tab_all = bytes(enc_tab[: hdr_len + len(stream_seps)]) + bytes(col_lens) + b"".join(bytes(c) for c in col_texts)
    # Verify 100% lossless decode on tab_sub
    seps_dec = enc_tab_all[hdr_len : hdr_len + len(stream_seps)]
    def read_uv(buf, p):
        v = 0; sh = 0
        while True:
            b = buf[p]; p += 1
            v |= (b & 0x7F) << sh
            if b < 0x80:
                return v, p
            sh += 7
    lp = hdr_len + len(stream_seps)
    tp_base = len(enc_tab_all) - sum(len(c) for c in col_texts)
    col_offs = []
    acc = tp_base
    for c in col_texts:
        col_offs.append(acc)
        acc += len(c)
    sp_p = 0
    for ti, tb in enumerate(tab_sub):
        out = bytearray()
        L0, lp = read_uv(enc_tab_all, lp)
        out.extend(enc_tab_all[col_offs[0] : col_offs[0] + L0]); col_offs[0] += L0
        col = 0
        while seps_dec[sp_p] != 255:
            sp = sep_list[seps_dec[sp_p]]; sp_p += 1
            out.extend(sp)
            col = 0 if sp in (b"\n|-", b"{|") else min(col + 1, 15)
            Lv, lp = read_uv(enc_tab_all, lp)
            out.extend(enc_tab_all[col_offs[col] : col_offs[col] + Lv]); col_offs[col] += Lv
        sp_p += 1
        assert bytes(out) == tb, f"Table roundtrip mismatch at {ti}"
    bench_lzma("WikiTables col-transpose", tab_sub, enc_tab_all)

    # Benchmark 2: Raw URLs -> scheme + host_dict + path
    url_sub = urls[:100_000]
    hosts = collections.Counter()
    parsed_u = []
    u_re = re.compile(rb"^(https?|ftp)://([^/]+)(.*)$")
    for u in url_sub:
        m = u_re.match(u)
        if m:
            sch, hst, rest = m.group(1), m.group(2), m.group(3)
            hosts[hst] += 1
            parsed_u.append((sch, hst, rest))
        else:
            parsed_u.append((b"", b"", u))
    top_hosts = [h for h, c in hosts.most_common(4096) if c >= 3]
    h2id = {h: i for i, h in enumerate(top_hosts)}
    u_sch = bytearray()
    u_hid = bytearray()
    u_miss_h = bytearray()
    u_rest = bytearray()
    sch_map = {b"http": 1, b"https": 2, b"ftp": 3, b"": 0}
    inv_sch = {1: b"http", 2: b"https", 3: b"ftp"}
    for sch, hst, rest in parsed_u:
        u_sch.append(sch_map[sch])
        if sch:
            if hst in h2id:
                u_hid.extend(uvarint(h2id[hst] + 1))
            else:
                u_hid.append(0)
                u_miss_h.extend(hst + b"\n")
        u_rest.extend(rest + b"\n")
    # Check roundtrip cleanly
    dict_blob = b"\n".join(top_hosts) + b"\n"
    enc_u = uvarint(len(top_hosts)) + uvarint(len(dict_blob)) + dict_blob + uvarint(len(u_sch)) + bytes(u_sch) + uvarint(len(u_hid)) + bytes(u_hid) + uvarint(len(u_miss_h)) + bytes(u_miss_h) + bytes(u_rest)
    # Verify decode
    p = 0
    nh, p = read_uv(enc_u, p)
    dl, p = read_uv(enc_u, p)
    dec_hosts = enc_u[p : p + dl].split(b"\n")[:-1]; p += dl
    ns, p = read_uv(enc_u, p); dec_sch = enc_u[p : p + ns]; p += ns
    nhid, p = read_uv(enc_u, p); hid_buf = enc_u[p : p + nhid]; p += nhid
    nmh, p = read_uv(enc_u, p); miss_buf = enc_u[p : p + nmh].split(b"\n"); p += nmh
    rest_buf = enc_u[p:].split(b"\n")
    hp = mp = 0
    for i, u in enumerate(url_sub):
        sc = dec_sch[i]
        if sc == 0:
            rec = rest_buf[i]
        else:
            hv, hp = read_uv(hid_buf, hp)
            hst = dec_hosts[hv - 1] if hv > 0 else miss_buf[mp]
            if hv == 0:
                mp += 1
            rec = inv_sch[sc] + b"://" + hst + rest_buf[i]
        assert rec == u, f"URL roundtrip mismatch at {i}"
    bench_lzma("URLs scheme+host+path", url_sub, enc_u)

    # Benchmark 3: Interwiki links -> extract all (lang, target) grouped by lang vs raw
    iw_sub = iws[:150_000]
    iw_raw_chunks = [b"[[" + a + b":" + b + b"]]" for a, b in iw_sub]
    langs = collections.Counter(a for a, _ in iw_sub)
    top_langs = [l for l, _ in langs.most_common()]
    l2id = {l: i for i, l in enumerate(top_langs)}
    iw_lang_stream = bytearray()
    by_lang_titles = [bytearray() for _ in top_langs]
    for a, b in iw_sub:
        lid = l2id[a]
        iw_lang_stream.extend(uvarint(lid))
        by_lang_titles[lid].extend(b + b"\n")
    ldict = b"\n".join(top_langs) + b"\n"
    enc_iw = uvarint(len(top_langs)) + uvarint(len(ldict)) + ldict + uvarint(len(iw_lang_stream)) + bytes(iw_lang_stream) + b"".join(bytes(x) for x in by_lang_titles)
    # Verify decode
    p = 0
    nl, p = read_uv(enc_iw, p)
    ldl, p = read_uv(enc_iw, p)
    dec_l = enc_iw[p : p + ldl].split(b"\n")[:-1]; p += ldl
    nsl, p = read_uv(enc_iw, p)
    lbuf = enc_iw[p : p + nsl]; p += nsl
    t_lists = []
    for x in by_lang_titles:
        seg = enc_iw[p : p + len(x)]; p += len(x)
        t_lists.append(seg.split(b"\n")[:-1])
    t_idx = [0] * nl
    lp = 0
    for i, raw_iw in enumerate(iw_raw_chunks):
        lid, lp = read_uv(lbuf, lp)
        tgt = t_lists[lid][t_idx[lid]]; t_idx[lid] += 1
        assert b"[[" + dec_l[lid] + b":" + tgt + b"]]" == raw_iw, f"IW mismatch at {i}"
    bench_lzma("Interwiki grouped-by-lang", iw_raw_chunks, enc_iw)

    # Benchmark 4: Top template family (>= 10 MB) -> key-value columnar split if any
    for nm, totb in tpl_by_name.most_common(5):
        samps = tpl_samples.get(nm, [])
        if totb >= 5_000_000 and len(samps) >= 200:
            # Split lines starting with '|' into key stream + value stream
            raw_t = samps[:2000]
            keys_s = bytearray()
            vals_s = bytearray()
            lcnt = bytearray()
            for r in raw_t:
                lines = r.split(b"\n")
                lcnt.extend(uvarint(len(lines)))
                for ln in lines:
                    eq = ln.find(b"=")
                    if eq >= 0 and ln.lstrip().startswith(b"|"):
                        keys_s.extend(ln[:eq + 1] + b"\x1f")
                        vals_s.extend(ln[eq + 1:] + b"\x1f")
                    else:
                        keys_s.extend(b"\x1e\x1f")
                        vals_s.extend(ln + b"\x1f")
            enc_tpl = bytes(lcnt) + b"\x00" + bytes(keys_s) + bytes(vals_s)
            # Roundtrip verify
            klist = bytes(keys_s).split(b"\x1f")[:-1]
            vlist = bytes(vals_s).split(b"\x1f")[:-1]
            p = 0; kv_i = 0
            for i, r in enumerate(raw_t):
                nln, p = read_uv(enc_tpl, p)
                out_l = []
                for _ in range(nln):
                    kk = klist[kv_i]; vv = vlist[kv_i]; kv_i += 1
                    out_l.append(vv if kk == b"\x1e" else kk + vv)
                assert b"\n".join(out_l) == r, f"Tpl mismatch at {i}"
            bench_lzma(f"Tpl {nm[:20]}", raw_t, enc_tpl)

    print(f"\nAudit complete in {time.time()-t0:.1f}s.")

if __name__ == "__main__":
    main()
