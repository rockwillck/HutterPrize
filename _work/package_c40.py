#!/usr/bin/env python3
"""Package C40 dump + priors from WSL ext4 into local NVMe _work/pkg_c40 for zero-latency ROCm QAT."""
import os
import subprocess
import sys
import time
import numpy as np

WSL_HOME = r"\\wsl.localhost\Ubuntu\home\william_choi-kim\hutter_work"
HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cmix-neif-src", "training", "tf", "2_package")
DD = os.path.join(WSL_HOME, "bed_c40", "dump")
DP = os.path.join(WSL_HOME, "bed_c40", "priors")
STROM = os.path.join(WSL_HOME, "bed", "censpruef_strom.bin")
PKG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pkg_c40")
W = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pkg_c40_work")
os.makedirs(PKG, exist_ok=True)
os.makedirs(W, exist_ok=True)

VOCAB_BITMAP = os.path.join(HERE, "vocab-bitmap.u8")
os.environ["VOCAB_BITMAP"] = VOCAB_BITMAP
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


def main():
    t0 = time.time()
    # 1. Copy small C40 files (<400MB) onto local NVMe scratch first so random access / memmap is instant
    local_zm = os.path.join(W, "zonenmaske.u8")
    local_pz = os.path.join(W, "paket-zeilen.bin")
    local_pq = os.path.join(W, "ppmd-quelle.u8")
    local_pb = os.path.join(W, "ppmd-bytes.uint8")
    local_kod = os.path.join(W, "coder_prefix.bin")

    zm_src = os.path.join(DD, "zonenmaske.u8")
    nr = os.path.getsize(zm_src)
    print(f"NR = {nr:,} B", flush=True)
    for src, dst, limit in [
        (zm_src, local_zm, None),
        (os.path.join(DD, "paket-zeilen.bin"), local_pz, None),
        (os.path.join(DP, "ppmd-quelle.u8"), local_pq, None),
        (os.path.join(DP, "ppmd-bytes.uint8"), local_pb, None),
        (STROM, local_kod, nr - 6),
    ]:
        if not os.path.exists(dst):
            print(f"Copying {os.path.basename(dst)}...", flush=True)
            with open(src, "rb") as fi, open(dst, "wb") as fo:
                rem = limit
                while True:
                    chunk = fi.read(8 * 1024 * 1024 if rem is None else min(8 * 1024 * 1024, rem))
                    if not chunk:
                        break
                    fo.write(chunk)
                    if rem is not None:
                        rem -= len(chunk)
                        if rem <= 0:
                            break

    cut_out = run([sys.executable, os.path.join(HERE, "zone_cut.py"), "cut", local_zm])
    ts = int(cut_out.strip().splitlines()[-1])
    ntok = nr - ts
    gate_cut = os.path.join(W, "gate_cut.u8")
    run([sys.executable, os.path.join(HERE, "zone_cut.py"), "gate", local_zm, str(ts), gate_cut])
    skip_out = run([sys.executable, os.path.join(HERE, "zone_cut.py"), "skip", local_pz, str(ts)])
    skip = int(skip_out.strip().splitlines()[-1])
    print(f"TS={ts:,}, NTOK={ntok:,}, SKIP={skip:,}", flush=True)

    run([
        sys.executable, os.path.join(HERE, "mk_pkgdump.py"), local_pz, PKG,
        "--gate", gate_cut, "--n-tokens", str(ntok), "--skip", str(skip), "--shift", str(ts),
        "--v", "208", "--nsent", "8", "--x", "2", "--x0row", "--redirmerge", "--fenster", "2048", "--arme", ARME,
    ])
    import shutil
    shutil.copyfile(gate_cut, os.path.join(PKG, "zonenmaske.u8"))
    shutil.copyfile(VOCAB_BITMAP, os.path.join(PKG, "vocab-bitmap.u8"))
    run([sys.executable, os.path.join(HERE, "ppmd_bytes.py"), local_pz, str(ts), str(ntok), PKG, local_kod])

    trim_mask = os.path.join(W, "trimmaske.u8")
    pb_strom = os.path.join(W, "ppmd-bytes_strom.uint8")
    run([sys.executable, os.path.join(HERE, "trim_quelle.py"), local_pq, str(ts), str(nr), local_pb, local_kod, trim_mask, pb_strom])

    dst_probs = os.path.join(PKG, "ppmd-probs.float16")
    if not os.path.exists(dst_probs) or os.path.getsize(dst_probs) != ntok * 416:
        print("Streaming & trimming 19.4 GB ppmd-probs.float16 -> local NVMe...", flush=True)
        mask = np.fromfile(trim_mask, dtype=np.uint8) == 0
        assert int(mask.sum()) == ntok
        src_probs = os.path.join(DP, "ppmd-probs.float16")
        row_bytes = 416
        blk_rows = 131072  # 54.5 MB chunks
        written = 0
        with open(src_probs, "rb") as fi, open(dst_probs, "wb") as fo:
            for i in range(0, len(mask), blk_rows):
                m_blk = mask[i : i + blk_rows]
                buf = fi.read(len(m_blk) * row_bytes)
                arr = np.frombuffer(buf, dtype=np.uint8).reshape(len(m_blk), row_bytes)
                sel = arr[m_blk]
                if len(sel):
                    fo.write(np.ascontiguousarray(sel).tobytes())
                    written += len(sel)
        assert written == ntok, (written, ntok)
        print(f"Wrote {dst_probs}: {written:,} rows ({written * 416:,} B)", flush=True)

    print(f"C40 packaged cleanly in {time.time()-t0:.1f}s -> {PKG}", flush=True)


if __name__ == "__main__":
    main()
