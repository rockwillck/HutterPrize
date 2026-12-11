#!/usr/bin/env bash
for pid in $(pgrep -f 'cmix_p0'); do
  echo "PID=$pid core=$(awk '{print $39}' /proc/$pid/stat) cmd=$(tr '\0' ' ' < /proc/$pid/cmdline | awk '{print $1}') $(grep -E 'VmHWM|VmRSS|VmSize' /proc/$pid/status | tr '\n' ' ')"
done
tail -n 6 ~/hutter_work/runs/p0_base_40m/run.log ~/hutter_work/runs/p0_knobs_40m/run.log ~/hutter_work/runs/p0_sem12_40m/run.log ~/hutter_work/runs/p0_v2_40m/run.log 2>/dev/null

