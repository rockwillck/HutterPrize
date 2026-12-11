#!/usr/bin/env python3
"""Audit NP2 v6 container byte breakdown & lossless entropy headroom."""
import collections
import lzma
import math
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.dirname(HERE)
SRC_REPO = os.path.join(WORK, "cmix-neif-src")
TRAIN_TF = os.path.join(SRC_REPO, "training", "tf")
for p in (
    HERE,
    os.path.join(HERE, "fla_shim"),
    os.path.join(TRAIN_TF, "tree_upstream"),
    os.path.join(TRAIN_TF, "tree_overlay"),
    os.path.join(TRAIN_TF, "3_train"),
    os.path.join(TRAIN_TF, "3_train", "export"),
    os.path.join(TRAIN_TF, "3_train", "export", "np2"),
):
    if p not in sys.path:
        sys.path.insert(0, p)

import np2_v6
import np2_container as np2c
import weights_compress_v3 as wc

def main():
    c6_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        HERE, "runs", "full_e19_polish_e18_s200", "step_180", "full_e19_polish_e18_s200_s180.c6"
    )
    es = np2_v6.read_container_v6(c6_path)
    tot_file = os.path.getsize(c6_path)
    print(f"Container: {c6_path} ({tot_file:,} B), {len(es)} tensors")

    encs = np2_v6.encodings_v6(es, True)
    fam_bytes = collections.Counter()
    fam_elems = collections.Counter()
    fam_qcounts = collections.defaultdict(lambda: [0, 0, 0, 0])  # zero, q4, q3, q2
    raw_int4_all = bytearray()

    for e, enc in zip(es, encs):
        # measure solo encoded size of this tensor roughly using entropy / individual encode
        arr = e.a
        if ".mlp." in e.name:
            fam = "mlp." + ("up" if "up" in e.name else "down")
        elif ".attention." in e.name:
            fam = "attn_kda"
        elif "unembedding" in e.name:
            fam = "unembedding"
        elif "embedding" in e.name:
            fam = "embedding"
        elif "scale" in e.name or arr.dtype != np.int8:
            fam = "scales_f32_bf16"
        else:
            fam = "other"

        sc, m, t = np2_v6.new_state_v6()
        b0 = len(sc.finish())
        sc, m, t = np2_v6.new_state_v6()
        cn = np2c.code_head(sc, m, t, e, enc)
        np2_v6.code_values_v6(sc, m, e, enc, cn)
        sz = len(sc.finish()) - 1
        fam_bytes[fam] += sz
        fam_elems[fam] += int(arr.size)

        if enc == np2_v6.ENC_INT4Q or enc == wc.ENC_INT4W:
            q2 = arr.astype(np.int32).reshape(e.rows(), -1)
            raw_int4_all.extend((q2 + 8).astype(np.uint8).tobytes())
            for r in q2:
                mx = int(np.abs(r).max())
                if mx == 0:
                    fam_qcounts[fam][0] += 1
                elif mx <= 1:
                    fam_qcounts[fam][3] += 1
                elif mx <= 3:
                    fam_qcounts[fam][2] += 1
                else:
                    fam_qcounts[fam][1] += 1

    print("\n=== Family Breakdown (approx solo NP2 v6 bytes) ===")
    for fam, b in fam_bytes.most_common():
        qc = fam_qcounts[fam]
        print(f"  {fam:18s}: {b:9,d} B | elems={fam_elems[fam]:10,d} | rows(z/q4/q3/q2)={qc}")

    raw_b = bytes(raw_int4_all)
    lz = lzma.compress(raw_b, preset=6)
    print(f"\nRaw int4 bytes={len(raw_b):,d} -> lzma -6={len(lz):,d} B vs actual c6={tot_file:,d} B")

if __name__ == "__main__":
    main()
