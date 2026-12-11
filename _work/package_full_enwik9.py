#!/usr/bin/env python3
"""Package full-enwik9 dump + priors from WSL ext4 into local NVMe _work/pkg_full for ROCm QAT."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import numpy as np

WSL_HOME = r"\\wsl.localhost\Ubuntu\home\william_choi-kim\hutter_work"
WORK = os.path.dirname(os.path.abspath(__file__))
HERE = os.path.join(WORK, "cmix-neif-src", "training", "tf", "2_package")
ARME = "paket,match,z3,z3_klein,z3_quelle2,z3_wahl2,block2,syn,alias,a2,a2n,x0row,redirmerge,okb_alias,census,censwert,textanfang7,autart2,autokb3,textform7"


def run(cmd):
    print(">>", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.stdout:
        print(r.stdout.strip(), flush=True)
    if r.returncode != 0:
        print("STDERR:", r.stderr, flush=True)
        r.check_returncode()
    return r.stdout


def copy_file_chunked(src: str, dst: str, limit: int | None = None, chunk_bytes: int = 8 * 1024 * 1024):
    if os.path.exists(dst) and (limit is None or os.path.getsize(dst) == limit):
        print(f"Reusing existing {dst} ({os.path.getsize(dst):,} B)", flush=True)
        return
    print(f"Copying {os.path.basename(src)} -> {dst}...", flush=True)
    with open(src, "rb") as fi, open(dst, "wb") as fo:
        rem = limit
        while True:
            n = chunk_bytes if rem is None else min(chunk_bytes, rem)
            chunk = fi.read(n)
            if not chunk:
                break
            fo.write(chunk)
            if rem is not None:
                rem -= len(chunk)
                if rem <= 0:
                    break


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dd", default=os.path.join(WSL_HOME, "bed_full", "dump"))
    ap.add_argument("--dp", default=os.path.join(WSL_HOME, "bed_full", "priors"))
    ap.add_argument("--strom", default=os.path.join(WSL_HOME, "bed", "censpruef_strom.bin"))
    ap.add_argument("--pkg", default=os.path.join(WORK, "pkg_full"))
    ap.add_argument("--work", default=os.path.join(WORK, "pkg_full_work"))
    ap.add_argument("--stratified-every", type=int, default=1, help="1=full package; N>1 also writes stratified_docs_N{N}.json spanning 100%% of enwik9")
    ap.add_argument("--min-free-gib", type=float, default=250.0)
    args = ap.parse_args()

    free_gib = shutil.disk_usage(WORK).free / (1024 ** 3)
    print(f"Local disk free: {free_gib:.1f} GiB (required >= {args.min_free_gib:.1f} GiB)", flush=True)
    if free_gib < args.min_free_gib:
        raise RuntimeError(f"Insufficient free disk on {WORK}: {free_gib:.1f} GiB < {args.min_free_gib:.1f} GiB")

    os.makedirs(args.pkg, exist_ok=True)
    os.makedirs(args.work, exist_ok=True)
    vocab_bitmap = os.path.join(HERE, "vocab-bitmap.u8")
    os.environ["VOCAB_BITMAP"] = vocab_bitmap

    t0 = time.time()
    zm_src = os.path.join(args.dd, "zonenmaske.u8")
    nr = os.path.getsize(zm_src)
    print(f"NR = {nr:,} B", flush=True)

    local_zm = os.path.join(args.work, "zonenmaske.u8")
    local_pz = os.path.join(args.work, "paket-zeilen.bin")
    local_pq = os.path.join(args.work, "ppmd-quelle.u8")
    local_pb = os.path.join(args.work, "ppmd-bytes.uint8")
    local_kod = os.path.join(args.work, "coder_prefix.bin")

    for src, dst, limit in [
        (zm_src, local_zm, None),
        (os.path.join(args.dd, "paket-zeilen.bin"), local_pz, None),
        (os.path.join(args.dp, "ppmd-quelle.u8"), local_pq, None),
        (os.path.join(args.dp, "ppmd-bytes.uint8"), local_pb, None),
        (args.strom, local_kod, nr - 6),
    ]:
        copy_file_chunked(src, dst, limit=limit)

    cut_out = run([sys.executable, os.path.join(HERE, "zone_cut.py"), "cut", local_zm])
    ts = int(cut_out.strip().splitlines()[-1])
    ntok = nr - ts
    gate_cut = os.path.join(args.work, "gate_cut.u8")
    run([sys.executable, os.path.join(HERE, "zone_cut.py"), "gate", local_zm, str(ts), gate_cut])
    skip_out = run([sys.executable, os.path.join(HERE, "zone_cut.py"), "skip", local_pz, str(ts)])
    skip = int(skip_out.strip().splitlines()[-1])
    print(f"TS={ts:,}, NTOK={ntok:,}, SKIP={skip:,}", flush=True)

    run([
        sys.executable, os.path.join(HERE, "mk_pkgdump.py"), local_pz, args.pkg,
        "--gate", gate_cut, "--n-tokens", str(ntok), "--skip", str(skip), "--shift", str(ts),
        "--v", "208", "--nsent", "8", "--x", "2", "--x0row", "--redirmerge", "--fenster", "2048", "--arme", ARME,
    ])
    shutil.copyfile(gate_cut, os.path.join(args.pkg, "zonenmaske.u8"))
    shutil.copyfile(vocab_bitmap, os.path.join(args.pkg, "vocab-bitmap.u8"))
    run([sys.executable, os.path.join(HERE, "ppmd_bytes.py"), local_pz, str(ts), str(ntok), args.pkg, local_kod])

    trim_mask = os.path.join(args.work, "trimmaske.u8")
    pb_strom = os.path.join(args.work, "ppmd-bytes_strom.uint8")
    run([sys.executable, os.path.join(HERE, "trim_quelle.py"), local_pq, str(ts), str(nr), local_pb, local_kod, trim_mask, pb_strom])

    dst_probs = os.path.join(args.pkg, "ppmd-probs.float16")
    expected_bytes = ntok * 416
    if not os.path.exists(dst_probs) or os.path.getsize(dst_probs) != expected_bytes:
        print(f"Streaming & trimming ppmd-probs.float16 ({expected_bytes / (1024**3):.2f} GiB output) in 131,072-row chunks...", flush=True)
        mask = np.fromfile(trim_mask, dtype=np.uint8) == 0
        assert int(mask.sum()) == ntok, (int(mask.sum()), ntok)
        src_probs = os.path.join(args.dp, "ppmd-probs.float16")
        row_bytes = 416
        blk_rows = 131072
        written = 0
        last_log = time.time()
        with open(src_probs, "rb") as fi, open(dst_probs, "wb") as fo:
            for i in range(0, len(mask), blk_rows):
                m_blk = mask[i : i + blk_rows]
                buf = fi.read(len(m_blk) * row_bytes)
                arr = np.frombuffer(buf, dtype=np.uint8).reshape(len(m_blk), row_bytes)
                sel = arr[m_blk]
                if len(sel):
                    fo.write(np.ascontiguousarray(sel).tobytes())
                    written += len(sel)
                if time.time() - last_log > 60:
                    print(f"  trimmed {written:,}/{ntok:,} rows ({100.0*written/ntok:.1f}%)", flush=True)
                    last_log = time.time()
        assert written == ntok, (written, ntok)
        print(f"Wrote {dst_probs}: {written:,} rows ({written * 416:,} B)", flush=True)

    if args.stratified_every > 1:
        doc_rows = np.fromfile(os.path.join(args.pkg, "doc-rows.int64"), dtype=np.int64)
        n_docs = len(doc_rows) - 1
        val_docs = list(range(10, n_docs, 10))
        val_set = set(val_docs)
        train_docs = [a for a in range(5, n_docs, args.stratified_every) if a not in val_set]
        out_idx = os.path.join(args.pkg, f"stratified_docs_N{args.stratified_every}.json")
        json.dump({"n_docs": n_docs, "every": args.stratified_every, "train_docs": train_docs, "val_docs": val_docs}, open(out_idx, "w"))
        print(f"Wrote {out_idx}: {len(train_docs):,} stratified train docs + {len(val_docs):,} val docs", flush=True)

    print(f"Full enwik9 packaged cleanly in {time.time()-t0:.1f}s -> {args.pkg}", flush=True)


if __name__ == "__main__":
    main()
