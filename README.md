# Hutter Prize (`enwik9`) Compression Research & Tooling

Lossless `enwik9` (`1,000,000,000`-byte English Wikipedia XML dump, `SHA-256: 159b85351e5f76e60cbe32e04c677847a9ecba3adc79addab6f4c6c7aa3744bc`) compression workspace spanning three major tracks:

1. **From-scratch Stage 1 XML preprocessor & 64-stream token rANS / online GQA prototypes** (`prep.cpp`, `phase3_rans.cpp`, `bpe_codec.cpp`, `p3_token_rans.cpp`, `p3_ctx.cpp`, `model_gqa.py`, `p3_neural_online.py`)
2. **`cmix-neif 2.0` fork experiments** (`_work/`: C++ cache/fast-weight/mixer builds `v1`–`v17`, ROCm stateful QAT `FULL_E1`–`E22` & `v21`–`v35`, mixed-bit `FX2TFWP6` weight codec `np2_v6.py`, and GPU 3-zone `BITLSTM` trainer `_work/bitl_v8/`)
3. **`cmix-neif-brainfreeze` pivot tooling** (`_work/build_bf_base.py`, `_work/rocm_qat/eval_bf_baseline.py`, bit-exact Python `BFSGA002` codec `_work/rocm_qat/bfsga_codec.py`, and 100M Mega-Teacher stateful KD-QAT trainer `_work/rocm_qat/train_bf_qat.py`)

See **[`FUTURE_IMPROVEMENTS.md`](FUTURE_IMPROVEMENTS.md)** for the detailed roadmap and technical lessons on targeting `-1.00%` below `cmix-neif-brainfreeze` (`S <= 91,454,110 B`), and **[`_work/experiments.md`](_work/experiments.md)** for the full experiment log.

---

## Benchmarks & Prize Rules

- **Official metric**: $S = \text{length}(\text{comp9}) + \text{length}(\text{archive9})$
- **Mandatory gates**: Peak RSS `<= 10.00 GiB`, single CPU core (`taskset -c 0`), no GPU during encode/decode, temp disk `<= 100 GB`, wall time `<= 54.18 h` (`c2d-highcpu-8`), bit-exact `enwik9` restore, embedded weights counted **2×** in `S`.
- **Previous leader (`cmix-neif 2.0`)**: `93,388,956 B` (`comp9 = 4,042,564 B` + `archive9 = 89,346,392 B`).
- **Current leader (`cmix-neif-brainfreeze`)**: **`92,377,889 B`** (`comp9 = 3,511,503 B` + `archive9 = 88,866,386 B`; `BFSGA002` weights = `3,223,848 B`; `51.84 h` wall time; `9.69 GiB` peak RSS). New `-1.00%` target: **`S <= 91,454,110 B`**.

---

## Key Verified Milestones

### 1. From-Scratch Preprocessor & rANS Foundations
- **`prep.cpp` (`HPR1`–`HPR6`)**: 100% lossless MediaWiki XML preprocessor across 6 progressive levels (XML stripping, semantic page permutation, `rev_id -> unix_ts` prediction, self-title substitution, dynamic WRT, link clustering, year compaction).
  - Full `enwik9 L3`: **`855,452,258 B`** (`-14.45%` raw, `13.30s` enc / `4.82s` dec, SHA-256 verified).
  - Full `enwik9 L6`: **`448,464,149 B`** (`-55.15%` raw, `28.97s` enc / `7.94s` dec, SHA-256 verified).
- **`phase3_rans.cpp`**: 64-bit, 64-stream interleaved rANS coder (`PROB_BITS = 16`); verified lossless on `100 MB L3` articles (`88,250,678 B -> 34,049,556 B`, `3.087 bpb`).

### 2. `cmix-neif 2.0` Fork (`_work/`)
- **Weight Codec (`_work/rocm_qat/np2_v6.py`)**: Extended NP2 (`FX2TFWP5`) with `ENC_INT4Q` (`FX2TFWP6`), saving `-49..56 KB` per copy on `qrow=3` rows with bit-exact roundtrip parity (`3,744,629 B -> 3,744,629 B` on unmodified weights).
- **ROCm Stateful QAT (`_work/rocm_qat/full_enwik9_qat_v4.py`, `v32_v31_cont_polish`)**: Compressed uncut `TF1` weights to **`3,162,421 B`** (`-582,208 B` / `-1,164,416 B @ 2×` vs shipped `3,744,629 B`), `strat_uncut = 1.47393`, `EST_S_UNCUT = -392,850 B` (prior to `BITLSTM` retrain); [`probe_v32_levers.py`](_work/rocm_qat/probe_v32_levers.py) also verified `k_f32=4` mantissa truncation (`-25,318 B @ 2×` vs `+6,315 B` stream).
- **C++ Engine (`v8i`, `_work/build_p0_v8g.sh`, `_work/run_solo_v8i_35m.sh`)**: Passed all legal `<= 9.75 GiB` RSS and solo `1.0823×` wall-time gates on `0->35M` (`5,773,818 B`, `-4,677 B` vs `p0_base`), and ran a full `enwik9` trace (`46h22m`, `9.75 GiB` peak RSS).
- **3-Zone `BITLSTM v8` (`_work/bitl_v8/tb_train_v8.py`, `_work/bitl_v8/weights_header_v8.py`)**: GPU-trained with `cudnn.enabled=False` (`0.000000 B` CPU eval parity); `(q3, q3, q3)` selected over `(q3, q4, q4)` (`-573,318.2 B` replay vs `50,335 B` LZMA = `-472,648.2 B` net after `2×` weight penalty). Projected full `S ≈ 93,189,000 B` (`~-200 KB` vs `cmix-neif 2.0`).

### 3. `cmix-neif-brainfreeze` Pivot Tooling (`_work/`)
- **`_work/build_bf_base.py`**: Automated PGO build harness (`make CC=clang++-18 prof_use -j8`) for pristine `cmix-neif-brainfreeze` with env-gated `-n` benchmark stops; `500k` `-n/-d` verified bit-exact (`146,858 B`, `cmp = 0`).
- **`_work/rocm_qat/eval_bf_baseline.py` (`bf_baseline_v4.json`)**: Verified shipped `brainfreeze_final_u8_ep4.tch` + `qat_lam58_e20_qrow.npz` (`FX2_ACT_U8` on all 16 `mlp.down` layers: `strat_uncut = 1.457054`, `26.13%` zeros) and `mega_teacher_100m_e24.pt` (`100.39M` BF16 params via `fla_shim/` + maskless SDPA at `3,572 tok/s`, `1.74 GB` VRAM).
- **`_work/rocm_qat/bfsga_codec.py`**: Pure-Python **`BFSGA002`** decoder/encoder; bit-exact roundtrip verified on shipped `3,223,848 B` container (`diff = +0 B`, `exact = True`).
- **`_work/rocm_qat/train_bf_qat.py`**: Stateful uncut-doc QAT with `FX2_ACT_U8`, `step_rate=1` `UniformRateController`, live 100M Mega-Teacher causal-gated KD, sign-preserving `guard_scales_signed_`, and `BFSGA002` export scoring.

---

## Repository Map

- **Root prototypes & setup**: [`prep.cpp`](prep.cpp), [`phase3_rans.cpp`](phase3_rans.cpp), [`bpe_codec.cpp`](bpe_codec.cpp), [`p3_token_rans.cpp`](p3_token_rans.cpp), [`p3_ctx.cpp`](p3_ctx.cpp), [`model_gqa.py`](model_gqa.py), [`p3_neural_online.py`](p3_neural_online.py), [`setup_rocm.ps1`](setup_rocm.ps1)
- **Docs & roadmaps**: [`FUTURE_IMPROVEMENTS.md`](FUTURE_IMPROVEMENTS.md), [`_work/experiments.md`](_work/experiments.md), [`_work/prepr_opportunities.md`](_work/prepr_opportunities.md)
- **ROCm QAT, Teacher & Codecs (`_work/rocm_qat/`)**: [`bfsga_codec.py`](_work/rocm_qat/bfsga_codec.py), [`np2_v6.py`](_work/rocm_qat/np2_v6.py), [`train_bf_qat.py`](_work/rocm_qat/train_bf_qat.py), [`eval_bf_baseline.py`](_work/rocm_qat/eval_bf_baseline.py), [`full_enwik9_qat_v4.py`](_work/rocm_qat/full_enwik9_qat_v4.py), [`stateful_tf1.py`](_work/rocm_qat/stateful_tf1.py), [`qrow_fisher_qat.py`](_work/rocm_qat/qrow_fisher_qat.py), [`probe_v32_levers.py`](_work/rocm_qat/probe_v32_levers.py), `fla_shim/`, `runs/*/summary.json`
- **`BITLSTM` GPU trainer (`_work/bitl_v8/`)**: [`tb_train_v8.py`](_work/bitl_v8/tb_train_v8.py), [`tb_cut_v8.py`](_work/bitl_v8/tb_cut_v8.py), [`weights_header_v8.py`](_work/bitl_v8/weights_header_v8.py), [`probe_bitl_v9_arch.py`](_work/bitl_v8/probe_bitl_v9_arch.py)
- **C++ build/patch/trace & preprocessing audits (`_work/`)**: `build_*.py`, `build_*.sh`, `patch_*.py`, `run_*.sh`, `run_*.py`, `audit_*.py`, `pack_*.py`

---

## Excluded Large Assets (`.gitignore`)

To keep the repository fast and lightweight, `.gitignore` excludes:
- `enwik9` / `enwik8` / `enwik7` datasets and `.hpr*`/`.l3`/`.raw`/`.dump`/`.float16`/`.u8` intermediate dumps
- Upstream external clones (`_work/cmix-neif-src/`, WSL `~/hutter_work/brainfreeze_src`)
- Compiled binaries, PGO profiles, logs, and ML checkpoints / packed `.c5`/`.c6` weight containers (`_work/rocm_qat/bf_ckpt/`, `_work/final_weights/`, `_work/pk2_v8/`, etc.) — while retaining compact `_work/rocm_qat/runs/*/summary.json` run records.
