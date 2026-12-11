#!/usr/bin/env bash
set -euo pipefail
mkdir -p ~/hutter_work/bed_rules ~/hutter_work/src_rules
rm -rf ~/hutter_work/src_rules/*
cp -a ~/hutter_work/src/. ~/hutter_work/src_rules/
cat > ~/hutter_work/bed_rules/decode_orig.cpp <<'CPP'
#define AUX_BUILD 0
#include <stdio.h>
#include <vector>
#include "rule_stages.h"
#include "rule_stages_file.h"
int main(int argc, char** argv) {
  std::vector<uint8_t> v, d;
  rule_stages::DictSpeicher ds;
  size_t a = 0;
  if (!ip_pack::LiesDatei(argv[2], &d) || !ds.FromBytes(d.data(), d.size())) return 1;
  if (!ip_pack::LiesDatei(argv[1], &v)) return 1;
  a = rule_stages::Anfang(v);
  rule_stages::Buf o;
  if (!rule_stages::Dec(ds.D(), v.data(), v.size(), a, &o) || o.err) return 1;
  FILE* f = fopen(argv[3], "wb");
  fwrite(o.p, 1, o.n, f);
  fclose(f);
  printf("orig_strom=%zu pre_rule=%zu anfang=%zu orig_saved=%zu\n", v.size(), o.n, a, o.n - v.size());
  return 0;
}
CPP
taskset -c 12,14 clang++-18 -O3 -std=c++17 -I ~/hutter_work/src/src ~/hutter_work/bed_rules/decode_orig.cpp -o ~/hutter_work/bed_rules/decode_orig
taskset -c 12,14 ~/hutter_work/bed_rules/decode_orig ~/hutter_work/bed/censpruef_strom.bin ~/hutter_work/bed/.dict ~/hutter_work/bed_rules/pre_rule.bin

python3 '/mnt/c/Users/William Choi-Kim/Desktop/Hutter/_work/make_rule_stages.py' ~/hutter_work/src_rules/src/rule_stages.h
tr -d '\r' < '/mnt/c/Users/William Choi-Kim/Desktop/Hutter/_work/test_rules_rt.cpp' > ~/hutter_work/bed_rules/test_rules_rt.cpp
taskset -c 12,14 clang++-18 -O3 -std=c++17 -I ~/hutter_work/src_rules/src ~/hutter_work/bed_rules/test_rules_rt.cpp -o ~/hutter_work/bed_rules/test_rules_rt
taskset -c 12,14 ~/hutter_work/bed_rules/test_rules_rt ~/hutter_work/bed_rules/pre_rule.bin ~/hutter_work/bed/.dict ~/hutter_work/bed_rules/strom_r12.bin
