#!/usr/bin/env bash
set -euo pipefail
python3 - <<'PY'
with open('/home/william_choi-kim/hutter_work/bin/build_trace_v8.sh', 'r') as f:
    s = f.read()
assert 'cp -a ~/hutter_work/build_p0_v8 ~/hutter_work/build_trace_v8' in s
s = s.replace('cp -a ~/hutter_work/build_p0_v8 ~/hutter_work/build_trace_v8', 'cp -a ~/hutter_work/build_p0_v8g ~/hutter_work/build_trace_v8', 1)
old_smk = 'CMX_STOP_AT=500000 CMX_SEMKEY2=12 CMX_FW_BLOCKS=8 BITL_SEQ=0 CMX_FX_LAZY=1 CMX_FXLS=1 CMX_ZVAR=132 CMX_Z3LR=1.6 CMX_SEMIN=2 CMX_WL_MIXGRAD=0.3 CMX_WL_TEXT=1'
new_smk = 'CMX_STOP_AT=500000 CMX_SEMKEY2=12 CMX_FW_BLOCKS=8 BITL_SEQ=0 CMX_FX_LAZY=1 CMX_SEM_FLIP1=4 CMX_SEM_PRE1=256 CMX_SEM_QP1=970 CMX_SEM_FLIP2=2 CMX_SEM_PRE2=160 CMX_SEM_QP2=930 CMX_ZVAR=132 CMX_Z3LR=1.6 CMX_SEMIN=2 CMX_WL_MIXGRAD=0.3 CMX_WL_TEXT=1'
assert old_smk in s
s = s.replace(old_smk, new_smk, 1)
with open('/home/william_choi-kim/hutter_work/bin/build_trace_v8g.sh', 'w') as f:
    f.write(s)
print("Wrote /home/william_choi-kim/hutter_work/bin/build_trace_v8g.sh cleanly")
PY

bash ~/hutter_work/bin/build_trace_v8g.sh
tr -d '\r' < '/mnt/c/Users/William Choi-Kim/Desktop/Hutter/_work/smoke_trace_v8_c6.sh' | bash
