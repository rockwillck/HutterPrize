"""6-worker parallel page-aligned direct packer for spur.bin onto pk2_v8/all/rec.raw."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
import sys
import time

BITL_DIR = r"c:\Users\William Choi-Kim\Desktop\Hutter\_work\bitl_v8"
OUT_DIR = r"c:\Users\William Choi-Kim\Desktop\Hutter\_work\pk2_v8\all"
SPUR_PATH = r"\\wsl.localhost\Ubuntu\home\william_choi-kim\hutter_work\trace_v8\spur.bin"
R1 = 1703839042
E1 = ((R1 - 1) >> 3) + 1  # 212979881
EXP_REC_BYTES = R1 * 64  # 109045698688
EXP_HID_BYTES = E1 * 64  # 13630712384
EXP_SPUR_BYTES = 20 + 180 * R1  # 306691027580
EXP_KANAL_BYTES = 28 + 148 * E1  # 31521022416
REC = 180
WORKERS = 6
READ_STEP = 4 * 1024 * 1024


class BoundedFileReader:
    """File slice reader with Reader interface capped at exact shard byte budget."""

    def __init__(self, f, limit_bytes: int):
        self.f = f
        self.rem = limit_bytes
        self.h = hashlib.sha256()
        self.n = 0

    def read(self, k: int) -> bytes:
        want = min(k, self.rem)
        if want <= 0:
            return b""
        chunks = []
        got = 0
        while got < want:
            b = self.f.read(min(READ_STEP, want - got))
            if not b:
                break
            chunks.append(b)
            got += len(b)
        data = b"".join(chunks) if len(chunks) != 1 else chunks[0]
        self.rem -= len(data)
        self.h.update(data)
        self.n += len(data)
        return data

    def drain(self) -> None:
        while self.rem > 0:
            b = self.f.read(min(READ_STEP, self.rem))
            if not b:
                return
            self.rem -= len(b)
            self.h.update(b)
            self.n += len(b)


def pack_shard(args: tuple[int, int, int]) -> tuple[int, int, int, float]:
    idx, ra, rb = args
    sys.path.insert(0, BITL_DIR)
    import tb_cut_v8  # noqa: E402

    A = 0 if idx == 0 else (20 + REC * ra)
    limit = (20 if idx == 0 else 0) + REC * (rb - ra)
    t0 = time.time()
    with open(SPUR_PATH, "rb", buffering=READ_STEP) as f:
        if A > 0:
            f.seek(A)
        rd = BoundedFileReader(f, limit)
        tb_cut_v8.spur(OUT_DIR, rd, A, ra, rb)
    return ra, rb, limit, time.time() - t0


if __name__ == "__main__":
    t_start = time.time()
    rec_path = os.path.join(OUT_DIR, "rec.raw")
    hid_path = os.path.join(OUT_DIR, "hid.raw")
    kjson_path = os.path.join(OUT_DIR, "seg", "kanal_0.json")

    assert os.path.getsize(rec_path) == EXP_REC_BYTES, f"rec.raw size mismatch"
    assert os.path.getsize(hid_path) == EXP_HID_BYTES, f"hid.raw size mismatch"
    with open(kjson_path, "r") as f:
        kmeta = json.load(f)
    assert kmeta["bytes"] == EXP_KANAL_BYTES and kmeta["rows"] == E1, f"kanal_0.json mismatch: {kmeta}"

    step = ((R1 // WORKERS) // 64) * 64
    shards = []
    for i in range(WORKERS):
        ra = i * step
        rb = R1 if i == WORKERS - 1 else (i + 1) * step
        shards.append((i, ra, rb))
    print(f"Launching {WORKERS} parallel spur workers over R1={R1} (step={step})...", flush=True)
    for i, ra, rb in shards:
        print(f"  shard {i}: [{ra}, {rb}) rows={rb - ra}", flush=True)

    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        results = list(ex.map(pack_shard, shards))

    for ra, rb, lim, dt in results:
        print(f"Worker finished [{ra}, {rb}) bytes={lim} in {dt:.1f}s", flush=True)

    tot_rows = 0
    tot_bytes = 0
    tot_bad = 0
    for _, ra, rb in shards:
        spath = os.path.join(OUT_DIR, "seg", f"spur_{ra}.json")
        with open(spath, "r") as f:
            sm = json.load(f)
        assert sm["ra"] == ra and sm["rb"] == rb, f"range mismatch in {spath}"
        assert sm["rows"] == rb - ra, f"rows mismatch in {spath}"
        nbad = (
            int(sm["bad_flags"])
            + int(sm["bad_bpos"])
            + sum(int(x) for x in sm["bad_bit"])
            + sum(int(x) for x in sm["bad_tern"])
        )
        assert nbad == 0, f"bad={nbad} in {spath}"
        tot_rows += int(sm["rows"])
        tot_bytes += int(sm["bytes"])
        tot_bad += nbad

    assert tot_rows == R1, f"tot_rows {tot_rows} != {R1}"
    assert tot_bytes == EXP_SPUR_BYTES, f"tot_bytes {tot_bytes} != {EXP_SPUR_BYTES}"
    rec_sz = os.path.getsize(rec_path)
    hid_sz = os.path.getsize(hid_path)
    assert rec_sz == EXP_REC_BYTES and hid_sz == EXP_HID_BYTES

    print(
        f"PACK_PK2_V8_ALL_OK shards={WORKERS} rec.raw={rec_sz} hid.raw={hid_sz} "
        f"spur_bytes={tot_bytes} rows={tot_rows} bad={tot_bad} "
        f"kanal_sha={kmeta['sha256']} elapsed={time.time() - t_start:.1f}s",
        flush=True,
    )
