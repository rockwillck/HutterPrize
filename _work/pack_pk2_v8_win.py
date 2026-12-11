"""Fast single-pass stream pack of WSL trace_v8/{kanal,spur}.bin into Windows NVMe pk2 store."""
import hashlib
import json
import os
import subprocess
import sys
import time

BITL_DIR = r"c:\Users\William Choi-Kim\Desktop\Hutter\_work\bitl_v8"
OUT_DIR = r"c:\Users\William Choi-Kim\Desktop\Hutter\_work\pk2_v8\all"
R0 = 0
R1 = 1703839042
E0 = 0
E1 = ((R1 - 1) >> 3) + 1  # 212979881
EXP_REC_BYTES = (R1 - R0) * 64  # 109045698688
EXP_HID_BYTES = (E1 - E0) * 64  # 13630712384
EXP_SPUR_BYTES = 20 + 180 * R1  # 306691027580
EXP_KANAL_BYTES = 28 + 148 * E1  # 31521022416
READ_STEP = 4 * 1024 * 1024


class FastReader:
    """Drop-in replacement for tb_cut_v8.Reader avoiding Windows BufferedReader >bufsize slowdown."""

    def __init__(self, raw_pipe):
        self.f = raw_pipe
        self.h = hashlib.sha256()
        self.n = 0

    def read(self, k: int) -> bytearray:
        buf = bytearray(k)
        mv = memoryview(buf)
        got = 0
        while got < k:
            n = self.f.readinto(mv[got : min(k, got + READ_STEP)])
            if not n:
                break
            got += n
        if got < k:
            del mv
            buf = buf[:got]
            mv = memoryview(buf)
        self.h.update(mv)
        self.n += got
        del mv
        return buf

    def drain(self) -> None:
        buf = bytearray(READ_STEP)
        mv = memoryview(buf)
        while True:
            n = self.f.readinto(mv)
            if not n:
                return
            self.h.update(mv[:n])
            self.n += n


def stream_wsl_and_pack(wsl_abs_path: str, fn, *fn_args) -> int:
    """Spawn `wsl cat` with unbuffered binary pipe + FastReader and run `fn(OUT_DIR, rd, *fn_args)`."""
    cmd = ["wsl", "-d", "Ubuntu", "--", "cat", wsl_abs_path]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
    assert proc.stdout is not None and proc.stderr is not None
    try:
        rd = FastReader(proc.stdout)
        fn(OUT_DIR, rd, *fn_args)
    finally:
        proc.stdout.close()
    err = proc.stderr.read().decode("utf-8", errors="replace").strip()
    rc = proc.wait()
    if err:
        print(f"[wsl stderr {wsl_abs_path}] {err}", flush=True)
    if rc != 0:
        raise RuntimeError(f"wsl cat {wsl_abs_path} exited with code {rc}")
    return rc


if __name__ == "__main__":
    sys.path.insert(0, BITL_DIR)
    import tb_cut_v8  # noqa: E402

    t_start = time.time()
    rec_path = os.path.join(OUT_DIR, "rec.raw")
    hid_path = os.path.join(OUT_DIR, "hid.raw")
    meta_path = os.path.join(OUT_DIR, "meta.txt")
    if (
        os.path.exists(meta_path)
        and os.path.exists(rec_path)
        and os.path.exists(hid_path)
        and os.path.getsize(rec_path) == EXP_REC_BYTES
        and os.path.getsize(hid_path) == EXP_HID_BYTES
    ):
        print(
            f"Reusing preallocated pk2 store at {OUT_DIR} "
            f"(rec.raw={EXP_REC_BYTES}, hid.raw={EXP_HID_BYTES})",
            flush=True,
        )
    else:
        print(f"Initializing pk2 store at {OUT_DIR} (R1={R1}, E1={E1})...", flush=True)
        tb_cut_v8.init(OUT_DIR, R0, R1)

    t_k = time.time()
    print("Streaming kanal.bin from WSL (FastReader 4MB unbuffered)...", flush=True)
    rc_k = stream_wsl_and_pack(
        "/home/william_choi-kim/hutter_work/trace_v8/kanal.bin", tb_cut_v8.kanal, 0, E0, E1
    )
    print(f"kanal.bin done in {time.time() - t_k:.1f}s", flush=True)

    t_s = time.time()
    print("Streaming spur.bin from WSL (FastReader 4MB unbuffered)...", flush=True)
    rc_s = stream_wsl_and_pack(
        "/home/william_choi-kim/hutter_work/trace_v8/spur.bin", tb_cut_v8.spur, 0, R0, R1
    )
    print(f"spur.bin done in {time.time() - t_s:.1f}s", flush=True)

    rec_sz = os.path.getsize(rec_path)
    hid_sz = os.path.getsize(hid_path)
    assert rec_sz == EXP_REC_BYTES, f"rec.raw size {rec_sz} != {EXP_REC_BYTES}"
    assert hid_sz == EXP_HID_BYTES, f"hid.raw size {hid_sz} != {EXP_HID_BYTES}"

    with open(os.path.join(OUT_DIR, "seg", "kanal_0.json"), "r") as f:
        kmeta = json.load(f)
    with open(os.path.join(OUT_DIR, "seg", "spur_0.json"), "r") as f:
        smeta = json.load(f)

    assert kmeta["bytes"] == EXP_KANAL_BYTES, f"kanal bytes {kmeta['bytes']} != {EXP_KANAL_BYTES}"
    assert kmeta["rows"] == E1, f"kanal rows {kmeta['rows']} != {E1}"
    assert smeta["bytes"] == EXP_SPUR_BYTES, f"spur bytes {smeta['bytes']} != {EXP_SPUR_BYTES}"
    assert smeta["rows"] == R1, f"spur rows {smeta['rows']} != {R1}"
    nbad = (
        int(smeta["bad_flags"])
        + int(smeta["bad_bpos"])
        + sum(int(x) for x in smeta["bad_bit"])
        + sum(int(x) for x in smeta["bad_tern"])
    )
    assert nbad == 0, f"bad count nonzero: {nbad}"

    print(
        f"PACK_PK2_V8_ALL_OK rc=({rc_k},{rc_s}) rec.raw={rec_sz} hid.raw={hid_sz} "
        f"bad={nbad} spur_sha={smeta['sha256']} kanal_sha={kmeta['sha256']} "
        f"elapsed={time.time() - t_start:.1f}s",
        flush=True,
    )
