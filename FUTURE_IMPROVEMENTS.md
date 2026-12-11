# Future Improvements & Roadmap to Beat `cmix-neif-brainfreeze` by ≥ 1.00%

## Target & Hard Constraints

- **Current Benchmark (`cmix-neif-brainfreeze`)**:
  - `comp9 = 3,511,503 B` + `archive9 = 88,866,386 B` = **`S = 92,377,889 B`**
  - Packed weight container (`BFSGA002`): **`3,223,848 B`** (counts **2×** in `S`)
  - Resource usage on `c2d-highcpu-8`: **`51.84 h`** / `54.18 h` limit (`+2.34 h` headroom), peak RSS **`9.69 GiB`** / `10.00 GiB` limit (`+310 MiB` headroom), temp disk `12.48 GB`
- **Target (`-1.00%` below `cmix-neif-brainfreeze`)**:
  - **`S <= 91,454,110 B`** (must shave **`>= 923,779 B`** cleanly)
- **All 6 Mandatory Hutter Prize Gates**:
  1. Peak RSS `<= 10.00 GiB` (`10,485,760 KiB`) for both encode & decode
  2. Single CPU core (`taskset -c 0`, `OMP_NUM_THREADS=1`), no GPU at encode/decode time
  3. Temp disk `<= 100 GB`
  4. Wall time `<= 54.18 h` on reference hardware (`c2d-highcpu-8`, GB5=1292)
  5. Bit-exact reconstruction of `enwik9` (`SHA-256: 159b85351e5f76e60cbe32e04c677847a9ecba3adc79addab6f4c6c7aa3744bc`)
  6. All embedded model weights count **2×** in `S` (`comp9 + archive9`)

---

## 1. Audit of What `cmix-neif-brainfreeze` Already Harvested

Avoid wasting effort re-discovering or double-counting gains already shipped in `cmix-neif-brainfreeze`:

1. **100M Mega-Teacher (`0.9722 bpt`)** + causal PPMd-gated Top-32 KD.
2. **`step_rate=1` (`d(rate)/ds`) QAT** (`lam=5.8e-9`, 20 epochs, `FastMuon` + `AdamW` `wd_scales=0.0`), collapsing `98%+` of weights onto even integers `{0, ±2, ±4, ±6}` (`26.13%` zeros) and shrinking the packed container from `3,744,629 B -> 3,223,848 B` at only `+0.00175` `strat_uncut` (`~14.4:1` savings-to-loss ratio!).
3. **`BFSGA002` lossless weight codec** (`3,223,848 B`): Stream-A `ENC_INT4W` split into role-specific magnitudes + 7-parameter Gram/peer sign predictor + `lb=5` (`ENC_F32HC` 4-bit mantissa truncation) + `lb=7` (`ENC_BF16C` 6-bit mantissa truncation).
4. **`FX2_ACT_U8`** (`[0..254]` unsigned ReLU² activations on all 16 `mlp.down` layers) + Brainfreeze frozen-q polish (`4 ep S8 + 4 ep U8`).
5. **Dual semantic caches & fast weights**: `sem1` (`kL=16, kB=18, kM=15, kFlip=3, kPre=128`) + small `sem2` (layer 12, `kFlip2=1, kPre2=48`) + `cross_rx`, `kWhLog=26` (`64 MiB`), `FWK=4` + `BankFwPriorAdd` + `0.5x kap`.
6. **Redirect & mixer upgrades**: `OnFirstArticle` redirect reset (`Seite >= 71148`), stateful 3-zone `BITLSTM` refit, adaptive 8-slot `SseGate`.
7. **Pruning & micro-architecture**: Pruned `dcsm*` + 6 legacy `cmix` models, Zen-3 AVX2 speedups (`exp_quant_pairs` zero-skip, sparse PV, `O(nnz)` `fw_ring_bj`, AVX2 `fw_update`, `POSIX_FADV_RANDOM`), and upgraded x86-CM packer (`-10.3 KB/copy`).

---

## 2. Four-Lever Roadmap to `S <= 91,454,110 B` (`>= -924 KB`)

Hitting `-924 KB` on top of `brainfreeze` requires stacking strong wins across all 4 independent levers below (estimated conservative total `~ -520 to -570 KB`; optimistic target total `~ -1,190 to -1,390 KB`).

### Lever 1: Push Neural Weights Past `3.22 MB` + `BFSGA003` Codec (`~ -300 to -550 KB` net)

`brainfreeze` stopped its `step_rate=1` QAT at `3.22 MB` (`26.1%` zeros, 7-level `{0, ±2, ±4, ±6}`) while still getting **`14.4:1`** (`-1,042 KB @ 2×` vs `+72.5 KB` stream). Driving weights down to **`2.35–2.65 MB`** (`45–55%` zeros + `q3`/`q2` rows + structured dead-MLP pruning) is the largest single lever.

- **Required fixes in [`_work/rocm_qat/train_bf_qat.py`](_work/rocm_qat/train_bf_qat.py)** (observed during early `bf_rd1_lam20e9` steps `1..10`, where `H0` drifted slightly upward from `3,411,606 -> 3,416,596 B`):
  1. **Do NOT clip `rate_ctrl` gradients**: `torch.nn.utils.clip_grad_norm_` was running *after* `rate_ctrl.add_grad(lam_eff)`, diluting `d(rate)/ds` (`brainfreeze`'s `train_qat.py` applies no grad clipping to rate grads). Either clip *before* `add_grad` or omit clipping on rate grads.
  2. **Use `FastMuon` instead of `AdamW`** for matrix weights (matching `brainfreeze`), keeping `wd_scales=0.0` and sign-preserving `guard_scales_signed_`. `AdamW`'s per-coordinate normalization blunts the rate gradient signal.
  3. **Combine stronger `step_rate` `lam` + Fisher-ranked mixed-bit `q3`/`q2` rows + structured dead-MLP pruning**, followed by multi-epoch Brainfreeze `U8` frozen-q polish.
  4. **Stronger Teacher / Capacity Reallocation**: Train a `150M–250M` Mega-Teacher or rebalance per-layer `d_mlp` capacity to absorb `bpt` degradation at `2.4–2.6 MB`.
- **Design `BFSGA003` lossless container (`~ -50 to -120 KB @ 2×` pure lossless)** building on [`_work/rocm_qat/bfsga_codec.py`](_work/rocm_qat/bfsga_codec.py) and [`_work/rocm_qat/np2_v6.py`](_work/rocm_qat/np2_v6.py):
  - **Per-row alphabet flag (`{q4, q3, q2}`)** inside `BFSGA` so `q3` (`[-3..3]`) and `q2` (`[-1..1]`) rows do not waste entropy coding unused magnitude symbols (note: `np2_v6.py`'s `ENC_INT4Q` saved `-49..56 KB` per copy on `q3` rows).
  - **Extend `BFSGA` magnitude/sign coding to Stream B** (not only Stream A).
  - **Richer context modeling** for magnitudes, signs (higher-order Gram/peer/neighbor features), and delta/predictive scale coding.

### Lever 2: C++ Engine Upgrades Within `+2.34 h` & `+310 MiB` Headroom (`~ -120 to -220 KB` net)

- Widen `sem1` (`kFlip=3 -> 5..7`, `kPre=128 -> 256..384`, `kM=15 -> 31` as RAM permits within `10.00 GiB`) and `sem2` (`kFlip2=1 -> 3..4`, `kPre2=48 -> 160..256`).
- Bump `FWK=4 -> 8` (cheap given `brainfreeze`'s `O(nnz)` AVX2 `fw_update`, and previously validated in `p0_v5_fw8_40m` / `p0_v8`).
- Reclaim additional CPU wall time via further legacy `cmix` model pruning or SIMD/branchless micro-optimizations.
- **Benchmarking rule**: Always time `30->35M` single-core runs with the **GPU idle**; concurrent GPU workloads significantly distort CPU throughput measurements.

### Lever 3: Multi-Zone Topic-Specialized `BITLSTM` + Richer Features (`~ -100 to -220 KB` net, 0% runtime CPU/RAM overhead)

- `brainfreeze` still uses only **3 zones** (`meta`, `text1`, `text2`, `24,579` params) across `1.66B` text bits and omits `sem2`, `cross_rx`, and `kFeatSse` inputs from `BITLSTM`.
- Split text into **10–16 Wikipedia topic zones** (`~10–12 KB` packed / `~20–24 KB @ 2×` per zone) and add `sem2`, `cross_rx`, and `kFeatSse` features to the trace/replay pipeline (`_work/bitl_v8/`).
- Quantize `BITLSTM` weights to **`q3`** (`[-3..3]`): [`_work/bitl_v8/weights_header_v8.py`](_work/bitl_v8/weights_header_v8.py) established that `(q3, q3, q3)` beat `(q3, q4, q4)` by `-10.6 KB` net after **2×** LZMA header overhead (`50,335 B` vs `56,294 B`). Keep hidden cells compact so 2× LZMA size doesn't erase replay savings.

### Lever 4: Structural / Preprocessing Moonshots (`~ -150 to -400 KB` net — Make-or-Break)

- **Semantic `.new_article_order` re-clustering**:
  - Audit `src/readalike_prepr/article_reorder.h` and `build_and_construct_comp.sh` in `cmix-neif-brainfreeze` to see how `.new_article_order` is stored/compressed.
  - Use 100M Mega-Teacher document embeddings to cluster topically related Wikipedia articles more tightly than legacy heuristic sorting — improves PPMd, `SEMCACHE`, and `FXCM` simultaneously with **0% runtime CPU/RAM cost** (must net more than any permutation encoding overhead in `archive9`).
- **WRT / Dictionary / `phda9` / `census_block` audit**: Look for residual structural redundancies in metadata/templates (see [`_work/prepr_opportunities.md`](_work/prepr_opportunities.md)) that compress cleanly without introducing high-entropy escape tokens.
- **Faster/better student architecture tweaks**: Evaluate per-layer MLP width reallocation, quantized `value_embeddings`, or lower-rank/shared KDA projections within the `54.18 h` wall-time cap.

---

## 3. Verified Dead Ends & Engineering Pitfalls (Do Not Repeat)

### Compression & Modeling Dead Ends
1. **Reversible post-WRT markup/link rules (`R1+R2+R3`, `rule_stages.h`)**: Cut `-1.74 MB` (`R1+R2`) / `-1.94 MB` (`R1+R2+R3`) raw and `-14.4 KB` in `lzma-6`, **but regressed `+711 B` at `25M` in live `cmix-neif`** because injected `0x01` escape bytes disrupted `TF1`/`PPMd`/`match` on predictable link text.
2. **Dense online head adaptation ([`sim_online_adapt.py`](_work/rocm_qat/sim_online_adapt.py))**: Dense `dU`/`db` updates on `xn` saved only `-0.00020 bpb` (`~-3 KB` projected) due to global interference — online adaptation needs sparse activations (`FastWeights`) or orthogonal caches (`SEMCACHE`).
3. **RoPE extrapolation beyond training window (`ATTN_WIN=2560`)**: Regressed `+3,224 B` by `19.43M` (trained at `2048`).
4. **Lower `TAU` (`7.0 -> 5.2`) or `FXLS` mixer skipping in census/text**: `TAU=5.2` regressed `+4,828 B` in census alone; `FXLS=1/2` regressed `+1.8..2.2 KB` by skipping `fxcm` updates.
5. **Aggressive `q2` (`qrow=1`) under AdamW without `FastMuon`/strong KD**: `FULL_E11` proved `q2` hurt accuracy `~4×` worse per saved byte than `q3` (`+157.5 KB` `EST_S`).
6. **Over-aggressive float mantissa cuts (`kf=3`, `ks=4`)**: [`probe_v32_levers.py`](_work/rocm_qat/probe_v32_levers.py) proved `kf=4` (`lb=5`) and `ks=6` (`lb=7`) are the exact Pareto optimum (`kf=3` cost `+33.6 KB`, `ks=4` cost `+110 KB`).
7. **Hidden-state drift without `BITLSTM` retrain**: `BF1_s160` had `24.7%` L2 hidden drift (`cos_xn=0.970`) and lost `+21.8 KB` over `5.57 MB` of articles; preserve `xn`/`h_sc` cosine similarity or always refit `BITLSTM` after final weights lock.

### Critical Engineering Gotchas
- **`BFSGA002` magnitude permutation inverse**: `v = 2*(sym&3) + (sym>>2)` is **not** self-inverse; its true inverse is `sym = ((v & 1) << 2) | (v >> 1)`.
- **Signed per-row scales**: `brainfreeze_final_u8_ep4.tch` uses **signed** per-row scales — always use sign-preserving `guard_scales_signed_`, never `clamp(min=eps)`.
- **Building `brainfreeze` PGO binary**: `make prof_use` fails with `cc: unrecognized command-line option '-ffp-model=fast'` unless overridden with `make CC=clang++-18 prof_use`.
- **ROCm `MegaTeacher` OOM fix**: `_sdpa_varlen` allocates an `[8, L, L]` dense mask (`511+ GiB` OOM on long uncut docs); patch to maskless `F.scaled_dot_product_attention(..., is_causal=True, enable_gqa=True)` and chunk at `T=2048` (`1.74 GB` VRAM, `3,572 tok/s`).
- **ROCm `BITLSTM` training**: Always set `torch.backends.cudnn.enabled = False` on ROCm/MIOpen to avoid runtime errors and match CPU `B=1` eval bit-for-bit (`0.000000 B` diff verified).
