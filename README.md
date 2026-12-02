# Hutter Prize (`enwik9`) — Fast Neural + Deterministic Compressor

Lossless `enwik9` (1,000,000,000-byte English Wikipedia XML dump) compressor targeting competitive Hutter Prize / LTCB total footprint while avoiding 50–95 hour bit-level online backprop runtimes.

## Targets & Rules

- **Official Hutter Prize metric**: $S = \text{length}(\text{comp9}) + \text{length}(\text{archive9})$, offline standalone reconstruction, **≤ 10 GB RAM**, single CPU core for official submission, exact byte-for-byte identity with `enwik9` (`SHA-256: 159b85351e5f76e60cbe32e04c677847a9ecba3adc79addab6f4c6c7aa3744bc`).
- **Staged Checkpoints**:
  1. `< 107.0 MB` — beat NNCP v3.3 (`107.3 MB`)
  2. `< 99.42 MB` — beat official Hutter Prize payout threshold (`1%` under `100.42 MB`)
  3. `<= 88,093,292 B` — `<= 99%` of `ex-girlfriend 2.0` (`88,983,124 B`, LTCB record)

## Dataset Setup (Fresh / Remote Machine)

`enwik9` is excluded via `.gitignore`. Download and extract it in the repo root:

```bash
curl -LO https://mattmahoney.net/dc/enwik9.zip
unzip enwik9.zip
sha256sum enwik9
# Expected: 159b85351e5f76e60cbe32e04c677847a9ecba3adc79addab6f4c6c7aa3744bc
```

## Current Codebase & Verified Baselines

### 1. Stage 1 Deterministic Preprocessor — `prep.cpp`
100% lossless MediaWiki XML preprocessor across 6 progressive levels (`HPR1`–`HPR6`):
- **`L1` (`HPR1`)**: Strips XML tags/indentation, unescapes `&quot;`/`&lt;`/`&gt;`/`&amp;`, delta-encodes page IDs, elides repeated `username -> contributor_id`, splits metadata streams, inlines `<title>` before `<body>`.
- **`L2` (`HPR2`)**: Clusters all 243,426 pages semantically (`#REDIRECT`, `Image:`, namespaces, rarest `[[Category:...]]`) with a 3-byte-planed permutation.
- **`L3` (`HPR3`)**: Joint `rev_id -> unix_ts` piecewise-linear predictor + Varint/byte-planed metadata, self-title substitution (`\x04`/`\x05`), and 21 wikitext token substitutions.
  - Full `enwik9` verified SHA-256 round-trip: **`855,452,258` B** (`-14.45%` raw, `13.30s` enc / `4.82s` dec).
- **`L4`–`L6` (`HPR4`–`HPR6`)**: Adds dynamic Word Replacement Transform (`WRT`), link-assisted clustering, and disjoint year compaction (`1880..2007`).
  - Full `enwik9 L6` verified SHA-256 round-trip: **`448,464,149` B** (`-55.15%` raw, `28.97s` enc / `7.94s` dec).
  - `100MB` (`enwik8` size) `L6` + per-stream `lzma` (`128 MB` dict, `art_lc=4`, `pb=0`): **`22,249,692` B** (`-10.21%` vs `24,778,388` B XML + `lzma`).

Build & run:
```bash
g++ -O3 -std=c++20 -Wall -Wextra prep.cpp -o prep
./prep encode --level 3 enwik9 enwik9.hpr3
./prep decode enwik9.hpr3 enwik9.restored
```

### 2. Phase 3 Multi-Stream rANS + Online Match-Cache Foundation — `phase3_rans.cpp`
- 64-bit, `B = 64` interleaved block-buffered rANS coder (`PROB_BITS = 16`, `M = 65536`, `RANS_L = 1ULL << 31`) sized for up to 65k BPE vocabularies.
- Built-in `StreamPredictor` (order-1 + sparse order-2/4 + longest-match hash copy predictor) verifying exact determinism.
- Verified lossless SHA-256 round-trip on `100MB L3` articles (`88,250,678` B → `34,049,556` B, `3.087 bpb`).

Build & run:
```bash
g++ -O3 -std=c++20 -march=native -Wall -Wextra phase3_rans.cpp -o phase3_rans
./phase3_rans encode input.bin output.p3
./phase3_rans decode output.p3 input.restored
```

## Phase 3 Strategy A Roadmap (Coarse-Batched Online Learning)

Strategy A stores **`0 MB` of pre-trained weights** (avoiding Hutter Prize `comp9 + archive9` double-counting): both compressor and decompressor initialize from deterministic seed `0` and train online in lockstep across `B = 64` streams.

1. **Custom `L3`-Native 16k BPE (`train_bpe.py`, `bpe_codec.cpp`)**: Byte-level `V = 16,384` BPE trained on `L3` articles (never merging across `\x01`/`\x02`), cutting ~845 MB to ~210M tokens (~32× shorter than bit-level).
2. **Token-Level 64-Stream rANS + `TokenCacheMixer` (`p3_token_rans.cpp`)**: Upgrade `phase3_rans.cpp` to `V = 16,384` with 2-level O(1) CDF lookup, rolling 2/4-token match cache, and per-article recency cache.
3. **Round-Robin Semantic Clustering + Coarse-Batched Online GQA Transformer**: Assign sorted `L3` articles round-robin (`article i -> stream i % 64`) so all 64 streams stay in the same Wikipedia topic cluster simultaneously, updating weights once every `K = 256` tokens (`16,384` tokens/step → ~12,800 steps on full `enwik9`).
4. **Standalone C++20 Single-Core Packaging**: Port batched inference (`AVX-512` / `AVX2` + optional OpenMP for dev) into self-contained `comp9` + `archive9`, verifying exact `enwik9` SHA-256 reconstruction, peak RAM (`≤ 10 GB`), and total `S`.
