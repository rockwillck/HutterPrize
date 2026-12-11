#!/usr/bin/env python3
"""Screen built-in CMX_BITL_LR in {1e-4, 3e-4, 1e-3} with CMX_BITL_DECAY=0.9999 on 500k slice."""
import os
import re
import shutil
import subprocess

HW = os.path.expanduser("~/hutter_work")
BIN = f"{HW}/bin/cmix_p0_v17_legal_fast"
SHIPPED_C5 = f"{HW}/src/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5"
BASE_BYTES = 146871


def main():
    assert os.path.getsize(SHIPPED_C5) == 3744629
    best = None
    for lr in ("1e-4", "3e-4", "1e-3"):
        rt_dir = f"{HW}/runs/screen_v17_bitl_{lr}"
        if os.path.exists(rt_dir):
            shutil.rmtree(rt_dir)
        os.makedirs(rt_dir, exist_ok=True)
        shutil.copyfile(f"{HW}/runs/v12_g3b_c6_35m/slice500k.bin", f"{rt_dir}/slice500k.bin")
        shutil.copyfile(f"{HW}/bed/.dict", f"{rt_dir}/.dict")
        shutil.copyfile(f"{HW}/bed/censpruef_vs3.bin", f"{rt_dir}/.vs3")
        shutil.copyfile(SHIPPED_C5, f"{rt_dir}/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5")

        env = os.environ.copy()
        env.update({
            "OMP_NUM_THREADS": "1",
            "CMX_AT": "5",
            "CMX_Z3LR": "1.6",
            "CMX_ZVAR": "132",
            "CMX_WL_MIXGRAD": "0.3",
            "CMX_WL_TEXT": "1",
            "CMX_FX_LAZY": "1",
            "CMX_FXLS": "0",
            "CMX_FW_BLOCKS": "8",
            "CMX_FW_DU": "0",
            "CMX_SEMIN": "2",
            "CMX_SEMKEY2": "12",
            "CMX_SEMKEY2_USE": "3",
            "CMX_SEM_FLIP1": "7",
            "CMX_SEM_FLIP2": "4",
            "CMX_SEM_PRE1": "384",
            "CMX_SEM_PRE2": "256",
            "CMX_SEM_QP1": "970",
            "CMX_SEM_QP2": "930",
            "CMX_SEM_SP2": "950",
            "BITL_SEQ": "0",
            "CMX_BITL_LR": lr,
            "CMX_BITL_DECAY": "0.9999",
        })

        p_enc = subprocess.run(
            ["/usr/bin/time", "-v", "taskset", "-c", "0", BIN, "-n", "slice500k.bin", "out.cmx"],
            cwd=rt_dir, env=env, capture_output=True, text=True,
        )
        txt = p_enc.stdout + p_enc.stderr
        open(f"{rt_dir}/enc.log", "w").write(txt)
        assert p_enc.returncode == 0, f"500k enc failed for lr={lr} rc={p_enc.returncode}:\n{txt[-500:]}"
        assert "CMX_BITL_ONLINE enabled" in txt, f"CMX_BITL_ONLINE not found in log for lr={lr}!"

        m_ela = re.search(r"Elapsed \(wall clock\) time \([^)]+\):\s*(\S+)", txt)
        ela = m_ela.group(1) if m_ela else "?"
        sz = os.path.getsize(f"{rt_dir}/out.cmx")
        delta = sz - BASE_BYTES
        print(f"CMX_BITL_LR={lr:5s} | out.cmx={sz:,} B | delta={delta:+,} B vs {BASE_BYTES:,} | elapsed={ela}", flush=True)
        if best is None or sz < best[0]:
            best = (sz, lr, rt_dir)

    print(f"BEST: lr={best[1]} size={best[0]:,} B (delta={best[0]-BASE_BYTES:+,} B)", flush=True)


if __name__ == "__main__":
    main()
