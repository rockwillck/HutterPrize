#!/usr/bin/env bash
for d in p0_base_40m p0_knobs_40m p0_sem12_40m p0_v2_40m; do
  echo "=== $d ==="
  grep -E '^CMX(MARK)? ' "$HOME/hutter_work/runs/$d/run.log" || true
  tail -n 3 "$HOME/hutter_work/runs/$d/run.log" || true
done
