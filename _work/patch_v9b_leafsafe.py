from pathlib import Path

SRC = Path("/home/william_choi-kim/hutter_work/build_p0_v9b/src")

def replace_exact(text: str, old: str, new: str, label: str) -> str:
    cnt = text.count(old)
    if cnt != 1:
        raise RuntimeError(f"{label}: expected 1 match, found {cnt}")
    return text.replace(old, new)

# 1. predictor.h
ph = SRC / "predictor.h"
sh = ph.read_text(encoding="utf-8")
sh = replace_exact(
    sh,
    "  void BytePoePerceive(int bit);\n",
    "  void BytePoePerceive(int bit);\n  void BytePoeResetOff();\n",
    "predictor.h BytePoeResetOff",
)
ph.write_text(sh, encoding="utf-8", newline="\n")

# 2. predictor.cpp
pc = SRC / "predictor.cpp"
sc = pc.read_text(encoding="utf-8")
sc = replace_exact(
    sc,
    """__attribute__((noinline)) void Predictor::BytePoePerceive(int bit) {
  poe_slot_->Perceive(bit);
  moe_slot_->Perceive(bit);
  poe_slot_output_ = poe_slot_->Predict()[0];
  moe_slot_output_ = moe_slot_->Predict()[0];
}""",
    """__attribute__((noinline)) void Predictor::BytePoePerceive(int bit) {
  if (poe_slot_->Lx1Bot() < poe_slot_->Lx1Top()) {
    poe_slot_->Perceive(bit);
    moe_slot_->Perceive(bit);
  }
  if (poe_slot_->Lx1Bot() < poe_slot_->Lx1Top()) {
    poe_slot_output_ = poe_slot_->Predict()[0];
    moe_slot_output_ = moe_slot_->Predict()[0];
  } else {
    poe_slot_output_ = 0.5f;
    moe_slot_output_ = 0.5f;
  }
}
__attribute__((noinline)) void Predictor::BytePoeResetOff() {
  poe_slot_->SetProbsOff();
  moe_slot_->SetProbsOff();
  poe_slot_output_ = 0.5f;
  moe_slot_output_ = 0.5f;
}""",
    "predictor.cpp BytePoePerceive/ResetOff",
)

sc = replace_exact(
    sc,
    """      // no transformer: abstention row, arithmetically no slot at all.
      tf1_slot_->SetProbsOff();
      FwSetOff();
    }
    CMXK_LAP(CK_TFROW, cmx_ck)""",
    """      // no transformer: abstention row, arithmetically no slot at all.
      tf1_slot_->SetProbsOff();
      FwSetOff();
    }
#if PORT_CMX_MEAS
    if (__builtin_expect(cmx_meas::g_bytepoe != 0, 0)) BytePoeResetOff();
#endif
    CMXK_LAP(CK_TFROW, cmx_ck)""",
    "predictor.cpp byte_update reset",
)

pc.write_text(sc, encoding="utf-8", newline="\n")
print("Patched predictor.h and predictor.cpp cleanly")
