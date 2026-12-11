#!/usr/bin/env python3
"""Parse CMX_CM_TICKS=2 & CMX_VALTEL=64 log from ticks20m.log into cycle, fxcm site, and occlusion tables."""
import re
import sys

LOG_PATH = sys.argv[1] if len(sys.argv) > 1 else "/home/william_choi-kim/hutter_work/runs/prof_v7_ticks20m/ticks20m.log"

def parse_kv_tokens(rest: str):
    out = {}
    for tok in rest.strip().split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k] = v
    return out

def main():
    cmticks = {}   # region -> {sec: (cyc, cnt)}
    fxticks = {}   # region -> {site: (cyc, cnt)}
    val = {}       # region -> list of dicts
    valmix = {}    # region -> list of dicts
    region_names = {0: "reg0_meta_census", 1: "reg1_redirects", 2: "reg2_articles"}

    with open(LOG_PATH, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if line.startswith("CMXTEL cmticks stop "):
                kv = parse_kv_tokens(line[len("CMXTEL cmticks stop "):])
                r = int(kv["region"])
                d = {}
                for k, v in kv.items():
                    if "/" in v and k not in ("region", "tsc_hz", "ovh"):
                        c, n = v.split("/")
                        d[k] = (int(c), int(n))
                cmticks[r] = d
            elif line.startswith("CMXTEL fxticks stop "):
                kv = parse_kv_tokens(line[len("CMXTEL fxticks stop "):])
                r = int(kv["region"])
                d = {}
                for k, v in kv.items():
                    if "/" in v and k != "region":
                        c, n = v.split("/")
                        d[k] = (int(c), int(n))
                fxticks[r] = d
            elif line.startswith("CMXTEL val stop "):
                kv = parse_kv_tokens(line[len("CMXTEL val stop "):])
                r = int(kv["region"])
                val.setdefault(r, []).append(kv)
            elif line.startswith("CMXTEL valmix stop "):
                kv = parse_kv_tokens(line[len("CMXTEL valmix stop "):])
                r = int(kv["region"])
                valmix.setdefault(r, []).append(kv)

    # 1. Pipeline sections for region 1 and region 2 (and overall text = reg1+reg2)
    for r in (1, 2):
        if r not in cmticks:
            continue
        d = cmticks[r]
        tot_cyc = d["LOOP"][0]
        print(f"\n=== 1. CMX_CM_TICKS PIPELINE BREAKDOWN ({region_names.get(r, r)}, total LOOP={tot_cyc:,} cyc) ===")
        items = [(k, c, n) for k, (c, n) in d.items() if k not in ("LOOP", "AFTER")]
        for k, c, n in sorted(items, key=lambda x: -x[1]):
            pct = 100.0 * c / max(1, tot_cyc)
            print(f"  {k:12s}: {c:16,} cyc ({pct:5.2f}%) | calls={n:11,} | cyc/call={c/max(1,n):7.1f}")
        if "AFTER" in d:
            c, n = d["AFTER"]
            print(f"  [AFTER raw] : {c:16,} cyc ({100.0*c/tot_cyc:5.2f}%)")

    # Combine reg 1 + reg 2 for full text breakdown
    if 1 in cmticks and 2 in cmticks:
        comb = {}
        for k in set(cmticks[1]) | set(cmticks[2]):
            c1, n1 = cmticks[1].get(k, (0, 0))
            c2, n2 = cmticks[2].get(k, (0, 0))
            comb[k] = (c1 + c2, n1 + n2)
        tot_t = comb["LOOP"][0]
        print(f"\n=== 1B. COMBINED TEXT (reg1+reg2) PIPELINE BREAKDOWN (LOOP={tot_t:,} cyc) ===")
        items = [(k, c, n) for k, (c, n) in comb.items() if k not in ("LOOP", "AFTER", "VALTEL")]
        for k, c, n in sorted(items, key=lambda x: -x[1]):
            print(f"  {k:12s}: {c:16,} cyc ({100.0*c/tot_t:5.2f}%) | calls={n:11,} | cyc/call={c/max(1,n):7.1f}")

    # 2. Top 25 fxcm sites by % of total LOOP cycles in reg2 (and reg1+reg2)
    for r in (2,):
        if r not in fxticks or r not in cmticks:
            continue
        tot_cyc = cmticks[r]["LOOP"][0]
        fx_all = fxticks[r]
        print(f"\n=== 2. TOP 25 FXCM SITES BY % OF TOTAL CYCLES ({region_names.get(r, r)}) ===")
        sites = [(k, c, n) for k, (c, n) in fx_all.items() if k != "mxA_steps"]
        for k, c, n in sorted(sites, key=lambda x: -x[1])[:25]:
            print(f"  {k:14s}: {c:15,} cyc ({100.0*c/tot_cyc:5.2f}% of total, {100.0*c/max(1,cmticks[r]['FXPRED'][0]):5.2f}% of FXPRED) | cyc/bit={c/max(1,n):6.1f}")

    # 3. CMX_VALTEL=64 occlusion ranking in reg2 (articles) & reg1 (redirects)
    # Note: region=2 had n=35,171 sampled bits (every 64th bit -> ~2.25M cascade bits across ~1.07M text bytes).
    # Approximate full enwik9 scaling factor: total articles/text bytes ~ 480M / 1.07M ~= 450x (for bit stream of ~500M bytes),
    # or more cleanly: n in reg2 covers ~3.76M..4.72M bytes ~ 1.07M article bytes; 1 byte of stream ~= 8 bits / 8 = 1.0? Wait: print exact raw occl_bits & est_KB (scale = 485M / (64 * n/8) ~ 1700x -> occl_bits / 8 / 1024 * (485e6 / bytes_covered)).
    # Even simpler: total text coded bytes in reg1+reg2 (~4.72M bytes = ~37.7M bits -> 100x to 485M text bytes).
    # Print EXACT observed occl_bits + exact est_enwik9_KB (based on 485MB / 1.067MB = 454.5x for reg2, or exact bytes).
    # Note: 20M - 18.9328M = 1,067,193 B in reg2! So scale_to_480M_articles = 480,000,000 / 1,067,193 = 449.78!
    SCALE_REG2 = 480_000_000.0 / (20_000_000 - 18_932_807)
    for r in (2,):
        if r not in val:
            continue
        tot_cyc = cmticks[r]["LOOP"][0]
        fx_all = fxticks.get(r, {})
        rows = []
        for kv in val[r]:
            grp = kv["group"]
            ob = float(kv["occl_bits"])
            of = float(kv["occl_fx_bits"])
            mabs = float(kv["mabs"])
            wx = float(kv["wx"])
            # Match fx site cycles if grp starts with fx_
            sname = grp[3:] if grp.startswith("fx_") else grp
            cyc = fx_all[sname][0] if sname in fx_all else 0
            pct_cyc = 100.0 * cyc / tot_cyc
            kb_est = (ob / 8.0 / 1024.0) * SCALE_REG2
            kbfx_est = (of / 8.0 / 1024.0) * SCALE_REG2
            b_per_gcyc = (ob / (cyc / 1e9)) if cyc > 0 else float("nan")
            rows.append((grp, ob, of, kb_est, kbfx_est, mabs, wx, cyc, pct_cyc, b_per_gcyc))

        print(f"\n=== 3A. CMX_VALTEL=64 TOP 25 CONTRIBUTORS IN ARTICLES (reg2, n={val[r][0]['n']} bits over 1.07M B -> scale {SCALE_REG2:.1f}x to 480M) ===")
        for grp, ob, of, kb, kbfx, mabs, wx, cyc, pc, bpg in sorted(rows, key=lambda x: -x[2])[:25]:
            print(f"  {grp:18s} | occl={ob:+9.1f}b (fx={of:+9.1f}b) -> {kb:+7.1f}KB (fx={kbfx:+7.1f}KB) | cyc={pc:5.2f}% | wx={wx:6.2f}")

        print(f"\n=== 3B. CMX_VALTEL=64 BOTTOM / NEGATIVE / CHEAPEST GROUPS (PRUNE CANDIDATES!) IN reg2 ===")
        for grp, ob, of, kb, kbfx, mabs, wx, cyc, pc, bpg in sorted(rows, key=lambda x: x[2])[:40]:
            print(f"  {grp:18s} | occl={ob:+9.1f}b (fx={of:+9.1f}b) -> {kb:+7.1f}KB (fx={kbfx:+7.1f}KB) | cyc={pc:5.2f}% | mabs={mabs:.5f}")

        print(f"\n=== 3C. HIGHEST CYCLE-COST FXCM SITES MATCHED WITH VALTEL OCCLUSION (reg2) ===")
        fx_only = [x for x in rows if x[7] > 0]
        for grp, ob, of, kb, kbfx, mabs, wx, cyc, pc, bpg in sorted(fx_only, key=lambda x: -x[7])[:35]:
            print(f"  {grp:18s} | cyc={pc:5.2f}% ({cyc/1e9:6.1f}G) | occl={ob:+8.1f}b (fx={of:+8.1f}b) -> {kbfx:+7.1f}KB | bits/Gcyc={bpg:+8.1f}")

    if 2 in valmix:
        print(f"\n=== 3D. MIXER0 ROWS OCCLUSION (reg2) ===")
        for kv in sorted(valmix[2], key=lambda x: float(x["occl_bits"])):
            ob = float(kv["occl_bits"])
            kb = (ob / 8.0 / 1024.0) * SCALE_REG2
            print(f"  mixer={int(kv['mixer']):2d} | gamma_abs={float(kv['gamma_abs']):.5f} | occl={ob:+8.1f}b -> {kb:+7.1f} KB")

if __name__ == "__main__":
    main()
