#!/usr/bin/env python3
"""End-to-end CPU self-test for bitl_v8 toolkit (tb_cut_v8, tb_train_v8, weights_header_v8)."""
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tb_cut_v8 as TC
import tb_train_v8 as TT


def main():
    tmp = tempfile.mkdtemp(prefix="bitl_v8_test_")
    try:
        N = 4096
        Nh = N // 8
        rng = np.random.default_rng(42)

        spur_p = os.path.join(tmp, "spur.bin")
        kanal_p = os.path.join(tmp, "kanal.bin")

        # Build valid 43-column spur.bin
        cols = rng.normal(0.0, 0.5, (N, 43)).astype(np.float32)
        cols[:, 23] = np.arange(N, dtype=np.float32) % 8.0
        for j in range(24, 34):
            cols[:, j] = rng.integers(0, 2, size=N).astype(np.float32)
        for j in (34, 38, 42):
            cols[:, j] = rng.integers(-1, 2, size=N).astype(np.float32)
        bp = rng.integers(100, 65000, size=N, dtype=np.uint16)
        fl = (rng.integers(0, 2, size=N, dtype=np.uint8) << 1) | (rng.integers(0, 8, size=N) == 0).astype(np.uint8)
        m1 = rng.normal(0.0, 2.0, size=N).astype(np.float32)

        rec = np.zeros((N, 180), dtype=np.uint8)
        rec[:, 0:2] = bp.astype("<u2").view(np.uint8).reshape(N, 2)
        rec[:, 2] = fl
        rec[:, 4:8] = m1.astype("<f4").view(np.uint8).reshape(N, 4)
        rec[:, 8:] = cols.astype("<f4").view(np.uint8).reshape(N, 43 * 4)
        with open(spur_p, "wb") as f:
            f.write(struct.pack("<5I", 0x4C544942, 2, 43, 180, 0))
            f.write(rec.tobytes())

        # Build valid kanal.bin
        kk = np.zeros((Nh, 37), dtype=np.float32)
        kk[:, 4:36] = rng.normal(0.0, 0.25, (Nh, 32)).astype(np.float32)
        kk[:, 36] = 0.0
        with open(kanal_p, "wb") as f:
            f.write(struct.pack("<7I", 0x315A4142, 4, 32, 1, 0, 0, 1))
            f.write(kk.astype("<f4").tobytes())

        # 1. Pack pk2 store & check exact round-trip of decode_pk2
        store_dir = os.path.join(tmp, "pk2_store")
        TC.pack(store_dir, spur_p, kanal_p, 0, N)
        st = TT.StorePK2(store_dir)
        dec_cols, dec_bpos, dec_bp, dec_fl, dec_m1 = TT.decode_pk2(st.rec.to("cpu"))
        keep_idx = TT.CANON_KEEP_V8
        ref_cols = cols[:, keep_idx].astype(np.float16).astype(np.float32)
        assert np.array_equal(dec_cols.numpy(), ref_cols), "decode_pk2 cols mismatch"
        assert np.array_equal(dec_bpos.numpy(), cols[:, 23].astype(np.int64)), "decode_pk2 bpos mismatch"
        assert np.array_equal(dec_bp.numpy(), bp.astype(np.int32)), "decode_pk2 bp mismatch"
        assert np.array_equal(dec_fl.numpy(), fl.astype(np.int32)), "decode_pk2 fl mismatch"
        assert np.array_equal(dec_m1.numpy(), m1.astype(np.float16).astype(np.float32)), "decode_pk2 m1 mismatch"
        print("1. pk2 pack + decode_pk2 round-trip EXACT!")

        # 2. Train 2 epochs with seq=0, cells=48, kFeatSse on CPU
        txt_pref = os.path.join(tmp, "text1")
        subprocess.run(
            [sys.executable, os.path.join(HERE, "tb_train_v8.py"),
             store_dir, "0", str(N), txt_pref,
             "--cells", "48", "--seq", "0", "--chunk", "512",
             "--epochs", "2", "--batch", "4", "--eval-every", "1", "--device", "cpu"],
            check=True,
        )

        # 3. Train 1 QFT k=3 epoch from best blob
        qft_pref = os.path.join(tmp, "text1_qft")
        subprocess.run(
            [sys.executable, os.path.join(HERE, "tb_train_v8.py"),
             store_dir, "0", str(N), qft_pref,
             "--cells", "48", "--seq", "0", "--chunk", "512",
             "--epochs", "1", "--batch", "4", "--eval-every", "1",
             "--qft-k", "3", "--init-blob", txt_pref + "_best.nblb", "--device", "cpu"],
            check=True,
        )

        # 4. Train 24-cell meta blob with zero-hid + zero-cols and widen to 48
        meta24_pref = os.path.join(tmp, "meta24")
        subprocess.run(
            [sys.executable, os.path.join(HERE, "tb_train_v8.py"),
             store_dir, "0", str(N), meta24_pref,
             "--cells", "24", "--seq", "1024", "--zero-hid", "--zero-cols", "1,35,36",
             "--epochs", "1", "--batch", "2", "--eval-every", "1", "--device", "cpu"],
            check=True,
        )
        meta48 = os.path.join(tmp, "meta48.nblb")
        TT.widen_blob(meta24_pref + "_best.nblb", meta48, 48, ver=2, k=3)

        # 5. Generate bit_head_weights.h with weights_header_v8.py & verify exact FNV-1a-64 round trip
        hdr_p = os.path.join(tmp, "bit_head_weights.h")
        p = subprocess.run(
            [sys.executable, os.path.join(HERE, "weights_header_v8.py"),
             meta48, qft_pref + "_best.nblb", txt_pref + "_best.nblb"],
            capture_output=True, text=True, check=True,
        )
        open(hdr_p, "w", encoding="ascii").write(p.stdout)
        print("5. weights_header_v8:", p.stderr.strip())
        assert "round trip exact" in p.stderr
        assert "kBlobW" in p.stdout and "kSlotOff[3]" in p.stdout
        print("ALL_BITL_V8_TESTS_PASSED")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
