#!/usr/bin/env bash
set -euo pipefail
SD="$HOME/hutter_work/runs/smoke_trace_v8_c6"
rm -rf "$SD" && mkdir -p "$SD"
cd "$SD"
cp -f ~/hutter_work/bed/.dict .dict
cp -f ~/hutter_work/bed/censpruef_vs3.bin .vs3
cp -f ~/hutter_work/final_weights/final_v8.c6 weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5
unset CMX_FXLS CMX_MIXSKIP_TEXT CMX_MIXSKIP_L0 CMX_MIXSKIP_L1 CMX_SEMKEYS CMX_SEM_SP2 CMX_ADEPTH_TAU CMX_ADEPTH_MODE CMX_ADEPTH_TAU_CODE || true
CMX_STOP_AT=500000 CMX_SEMKEY2=12 CMX_FW_BLOCKS=8 BITL_SEQ=0 CMX_FX_LAZY=1 \
  CMX_SEM_FLIP1=4 CMX_SEM_PRE1=256 CMX_SEM_QP1=970 \
  CMX_SEM_FLIP2=2 CMX_SEM_PRE2=160 CMX_SEM_QP2=930 \
  CMX_ZVAR=132 CMX_Z3LR=1.6 CMX_SEMIN=2 CMX_WL_MIXGRAD=0.3 CMX_WL_TEXT=1 \
  CMIX_BITL_TRACE="$SD/spur.bin" CMIX_BITL_TRACE_AUX="$SD/kanal.bin" CMIX_BITL_TRACE_AUX_PROJ=32 OMP_NUM_THREADS=1 \
  /usr/bin/time -v taskset -c 0 ~/hutter_work/bin/cmix_trace_v8 -n ~/hutter_work/bed/censpruef_strom.bin ./aus > smoke.log 2>&1
rc=$?
echo "SMOKE_TRACE_C6 exit=$rc"
grep -E "CMX |CMXCFG|CMX stop|BITL_MARK|Maximum resident|E[0-9]|error" smoke.log || true

python3 - "$SD/spur.bin" "$SD/kanal.bin" <<'PY'
import sys, struct, os, math
spur_p, kanal_p = sys.argv[1], sys.argv[2]
sb = os.path.getsize(spur_p)
kb = os.path.getsize(kanal_p)
with open(spur_p, "rb") as f:
    mg, ver, n1, rec, nw = struct.unpack("<5I", f.read(20))
    data_s = f.read(min(sb - 20, 10000 * rec))
assert mg == 0x4C544942 and ver == 2 and n1 == 43 and rec == 180 and nw == 0, (hex(mg), ver, n1, rec, nw)
assert (sb - 20) % rec == 0, (sb, rec)
nrec = (sb - 20) // rec
for i in range(0, len(data_s), rec):
    bp, fl, _ = struct.unpack_from("<HBB", data_s, i)
    assert 1 <= bp <= 65535 and (fl & ~3) == 0
    vals = struct.unpack_from("<44f", data_s, i + 4)
    assert all(math.isfinite(x) for x in vals)
with open(kanal_p, "rb") as f:
    kh = struct.unpack("<7I", f.read(28))
    data_k = f.read(min(kb - 28, 2000 * 148))
assert kh[0] == 0x315A4142 and kh[1] == 4 and kh[2] == 32 and kh[3] == 1 and kh[6] == 1, kh
assert (kb - 28) % 148 == 0
krows = (kb - 28) // 148
assert krows in (nrec // 8, (nrec + 7) // 8), (krows, nrec)
for i in range(0, len(data_k), 148):
    vals = struct.unpack_from("<37f", data_k, i)
    assert all(math.isfinite(x) for x in vals)
print(f"TRACE_C6_OK spur={sb:,} B ({nrec:,} recs, n1={n1}, rec={rec}) kanal={kb:,} B ({krows:,} rows, proj=32) finite=True")
PY
rm -rf "$SD"
