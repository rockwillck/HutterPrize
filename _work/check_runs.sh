#!/usr/bin/env bash
for r in p0_v8_fast2c24_40m p0_v7_2c24_fw4_40m p0_v7_knobs_40m p0_v7_e10_40m; do
  echo "=== $r ==="
  grep -E "CMX |CMX_AT|meta_end|census_end|text_start|first_article|bytes=|FIN|Maximum resident" ~/hutter_work/runs/$r/run.log 2>/dev/null | tail -n 12 || true
done
ps -eo pid,psr,etime,rss,pcpu,args | grep -E "cmix|python" | grep -v grep || true
df -BG / ~/hutter_work/
