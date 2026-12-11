from pathlib import Path

p = Path("/home/william_choi-kim/hutter_work/build_p0_v9b/src/mixer/mixer.cpp")
s = p.read_text(encoding="utf-8")

old = """#if PORT_CMX_MEAS
  if (inputs_size_ == 26 && cmx_meas::g_semin == 2) {}   // research CMX_SEMIN=2: two more final-mixer columns
  else
  // research CMX_SEMKEYS / CMX_SEMKEY2 (mixers): the n extra caches' layer-0 inputs (563 + n) and final-mixer columns
  // (24 + n, 26 + n with SEMIN=2)
  if (cmx_meas::g_sk2_mix && (inputs_size_ == 563u + (unsigned)cmx_meas::g_nsk ||
                              inputs_size_ == 24u + (unsigned)cmx_meas::g_nsk ||
                              inputs_size_ == 26u + (unsigned)cmx_meas::g_nsk)) {}
  else
#endif
  if (inputs_size_ != 563 &&
      inputs_size_ != 24) {"""

new = """#if PORT_CMX_MEAS
  const unsigned cmx_n0 = 563u
      + (cmx_meas::g_sk2_mix ? (unsigned)cmx_meas::g_nsk : 0u)
      + (cmx_meas::g_bytepoe != 0 ? 2u : 0u);
  const unsigned cmx_n1 = 24u
      + (cmx_meas::g_semin == 2 ? 2u : 0u)
      + (cmx_meas::g_sk2_mix ? (unsigned)cmx_meas::g_nsk : 0u)
      + (cmx_meas::g_bytepoe != 0 ? 2u : 0u);
  if (inputs_size_ == cmx_n0 || inputs_size_ == cmx_n1) {}
  else
#endif
  if (inputs_size_ != 563 &&
      inputs_size_ != 24) {"""

assert s.count(old) == 1, f"Expected 1 match, got {s.count(old)}"
p.write_text(s.replace(old, new), encoding="utf-8", newline="\n")
print("Patched mixer/mixer.cpp")
