#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#ifdef _WIN32
#define P3_API __declspec(dllexport)
#else
#define P3_API
#endif

namespace {

constexpr uint32_t PROB_BITS = 20;
constexpr uint32_t PROB_SUM = 1u << PROB_BITS; // 1,048,576
constexpr uint64_t RANS_L = 1ULL << 31;
constexpr uint32_t DEFAULT_STREAMS = 64;
constexpr uint32_t DEFAULT_VOCAB = 16384;
constexpr uint32_t BLOCK_LEN = 65536; // tokens per stream per rANS block
constexpr uint32_t BLK_V = 128;       // 128 * 128 = 16384

struct RansSymbol {
    uint32_t start;
    uint32_t freq_m1; // freq - 1
};

inline void write_u32(std::ofstream& out, uint32_t v) {
    out.write(reinterpret_cast<const char*>(&v), 4);
}

inline void write_u64(std::ofstream& out, uint64_t v) {
    out.write(reinterpret_cast<const char*>(&v), 8);
}

inline uint32_t read_u32(const char* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

inline uint64_t read_u64(const char* p) {
    uint64_t v;
    std::memcpy(&v, p, 8);
    return v;
}

std::string read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("Failed to open input: " + path);
    const std::streamsize sz = in.tellg();
    if (sz < 0) throw std::runtime_error("Failed to stat input: " + path);
    std::string buf(static_cast<size_t>(sz), '\0');
    in.seekg(0, std::ios::beg);
    if (sz > 0 && !in.read(buf.data(), sz)) throw std::runtime_error("Failed to read: " + path);
    return buf;
}

// ============================================================================
// Round-Robin Article Partitioner (article i -> stream i % B, delimited by tok==1)
// ============================================================================

struct PartitionedStreams {
    uint64_t total_toks = 0;
    uint64_t n_art = 0;
    uint32_t B = DEFAULT_STREAMS;
    std::vector<std::vector<uint16_t>> streams;
};

PartitionedStreams partition_round_robin(const uint16_t* toks, uint64_t n_tok, uint32_t B) {
    PartitionedStreams ps;
    ps.total_toks = n_tok;
    ps.B = B;
    ps.streams.resize(B);
    if (n_tok == 0) return ps;

    std::vector<uint64_t> art_starts;
    art_starts.reserve(n_tok / 500 + 16);
    if (toks[0] != 1) art_starts.push_back(0);
    for (uint64_t i = 0; i < n_tok; ++i) {
        if (toks[i] == 1) art_starts.push_back(i);
    }
    ps.n_art = art_starts.size();

    for (uint64_t a = 0; a < ps.n_art; ++a) {
        const uint64_t s = art_starts[a];
        const uint64_t e = (a + 1 < ps.n_art) ? art_starts[a + 1] : n_tok;
        auto& dst = ps.streams[a % B];
        dst.insert(dst.end(), toks + s, toks + e);
    }
    return ps;
}

std::vector<uint16_t> unpartition_round_robin(const std::vector<std::vector<uint16_t>>& streams,
                                              uint64_t total_toks, uint64_t n_art, uint32_t B) {
    std::vector<uint16_t> out;
    out.reserve(total_toks);
    if (total_toks == 0) return out;

    std::vector<size_t> pos(B, 0);
    for (uint64_t a = 0; a < n_art; ++a) {
        const uint32_t b = static_cast<uint32_t>(a % B);
        const auto& st = streams[b];
        size_t p = pos[b];
        if (p >= st.size()) throw std::runtime_error("Stream exhausted during unpartition");
        size_t q = p + 1;
        while (q < st.size() && st[q] != 1) ++q;
        out.insert(out.end(), st.begin() + p, st.begin() + q);
        pos[b] = q;
    }
    if (out.size() != total_toks) throw std::runtime_error("Unpartition token count mismatch");
    return out;
}

// ============================================================================
// Fast O(sqrt(V)) Online Token Cache Mixer (Bigram + Match + Article Recency)
// ============================================================================

struct BigramBucket {
    uint32_t tag = UINT32_MAX;
    uint16_t tok[4] = {0, 0, 0, 0};
    uint16_t cnt[4] = {0, 0, 0, 0};

    void update(uint16_t prev_ctx, uint16_t next_tok) {
        if (tag != prev_ctx) {
            tag = prev_ctx;
            tok[0] = next_tok; cnt[0] = 16;
            tok[1] = tok[2] = tok[3] = 0;
            cnt[1] = cnt[2] = cnt[3] = 0;
            return;
        }
        int empty_slot = -1;
        int min_slot = 0;
        for (int k = 0; k < 4; ++k) {
            if (cnt[k] > 0 && tok[k] == next_tok) {
                uint32_t nv = static_cast<uint32_t>(cnt[k]) + 16u;
                if (nv >= 16384u) {
                    for (int j = 0; j < 4; ++j) cnt[j] = static_cast<uint16_t>(cnt[j] >> 1);
                    nv = static_cast<uint32_t>(cnt[k]) + 16u;
                }
                cnt[k] = static_cast<uint16_t>(nv);
                return;
            }
            if (cnt[k] == 0 && empty_slot == -1) empty_slot = k;
            if (cnt[k] < cnt[min_slot]) min_slot = k;
        }
        const int slot = (empty_slot != -1) ? empty_slot : min_slot;
        tok[slot] = next_tok;
        cnt[slot] = 16;
    }
};

struct DeltaEntry {
    uint16_t tok;
    uint32_t val;
};

struct TokenStreamPredictor {
    static constexpr uint32_t MH_BITS = 17; // 131,072 entries per stream
    static constexpr uint32_t MH_MASK = (1u << MH_BITS) - 1;
    static constexpr uint32_t REC_SIZE = 1024;

    uint32_t V = DEFAULT_VOCAB;
    uint32_t num_blks = 0;
    std::vector<uint32_t> uni;
    std::vector<uint32_t> uni_blk;
    uint32_t uni_sum = 0;
    std::vector<BigramBucket> bg;
    std::vector<uint32_t> match_head;
    std::vector<uint16_t> history;

    struct RecEntry { uint32_t gen = 0; uint16_t tok = 0; uint16_t hits = 0; };
    std::vector<RecEntry> rec_tab;
    std::vector<uint16_t> rec_active;
    uint32_t art_gen = 1;

    uint16_t prev1 = 1;
    uint16_t prev2 = 1;
    uint32_t match_pos = 0;
    uint32_t match_len = 0;

    std::vector<DeltaEntry> deltas;
    std::vector<uint32_t> scores_scratch;
    std::vector<uint32_t> cdf_scratch;
    std::array<uint16_t, 1025> lut{};

    explicit TokenStreamPredictor(uint32_t vocab = DEFAULT_VOCAB)
        : V(vocab),
          num_blks((vocab + BLK_V - 1) / BLK_V),
          uni(vocab, 16u),
          uni_blk((vocab + BLK_V - 1) / BLK_V, 0),
          uni_sum(vocab * 16u),
          bg(vocab),
          match_head(1u << MH_BITS, UINT32_MAX),
          rec_tab(REC_SIZE) {
        for (uint32_t s = 0; s < V; ++s) uni_blk[s >> 7] += 16u;
        rec_active.reserve(REC_SIZE);
        deltas.reserve(1050);
    }

    static inline uint32_t hash2(uint16_t a, uint16_t b) {
        uint32_t v = (static_cast<uint32_t>(a) << 16) | b;
        v ^= v >> 16;
        v *= 0x7feb352du;
        v ^= v >> 15;
        v *= 0x846ca68bu;
        v ^= v >> 16;
        return v;
    }

    inline void add_recency(uint16_t t) {
        uint32_t idx = (static_cast<uint32_t>(t) * 2654435761u) & (REC_SIZE - 1);
        for (uint32_t probe = 0; probe < 8; ++probe) {
            const uint32_t slot = (idx + probe) & (REC_SIZE - 1);
            auto& e = rec_tab[slot];
            if (e.gen != art_gen) {
                e.gen = art_gen;
                e.tok = t;
                e.hits = 1;
                rec_active.push_back(static_cast<uint16_t>(slot));
                return;
            }
            if (e.tok == t) {
                if (e.hits < 64) e.hits++;
                return;
            }
        }
    }

    inline uint64_t collect_deltas() {
        deltas.clear();
        uint64_t dsum = 0;
        const auto& b = bg[prev1];
        if (b.tag == prev1) {
            for (int k = 0; k < 4; ++k) {
                if (b.cnt[k] > 0) {
                    const uint32_t v = static_cast<uint32_t>(b.cnt[k]) << 5;
                    deltas.push_back({b.tok[k], v});
                    dsum += v;
                }
            }
        }
        for (uint16_t rslot : rec_active) {
            const auto& e = rec_tab[rslot];
            const uint32_t v = static_cast<uint32_t>(e.hits) << 7;
            deltas.push_back({e.tok, v});
            dsum += v;
        }
        if (match_len >= 2 && match_pos < history.size()) {
            const uint16_t mt = history[match_pos];
            const uint32_t shift = std::min<uint32_t>(match_len - 2u, 9u);
            const uint32_t v = 4096u << shift;
            deltas.push_back({mt, v});
            dsum += v;
        }
        return dsum;
    }

    inline void encode_standalone_sym(uint16_t tok, uint32_t& out_start, uint32_t& out_freq) {
        const uint64_t total_score = static_cast<uint64_t>(uni_sum) + collect_deltas();
        const uint32_t tb = tok >> 7;
        const uint32_t t_base = tb << 7;

        uint64_t pref_before = 0;
        for (uint32_t b = 0; b < tb; ++b) pref_before += uni_blk[b];
        for (uint32_t s = t_base; s < tok; ++s) pref_before += uni[s];

        uint64_t tok_delta = 0;
        for (const auto& d : deltas) {
            if (d.tok < tok) pref_before += d.val;
            else if (d.tok == tok) tok_delta += d.val;
        }
        const uint64_t pref_after = pref_before + uni[tok] + tok_delta;

        const uint64_t rem = PROB_SUM - V;
        const uint32_t c0 = tok + static_cast<uint32_t>((pref_before * rem) / total_score);
        const uint32_t c1 = (tok + 1u) + static_cast<uint32_t>((pref_after * rem) / total_score);
        out_start = c0;
        out_freq = c1 - c0;
    }

    inline uint16_t decode_standalone_sym(uint32_t slot, uint32_t& out_start, uint32_t& out_freq) {
        const uint64_t total_score = static_cast<uint64_t>(uni_sum) + collect_deltas();
        const uint64_t rem = PROB_SUM - V;

        uint32_t blk_sc[BLK_V];
        for (uint32_t b = 0; b < num_blks; ++b) blk_sc[b] = uni_blk[b];
        for (const auto& d : deltas) blk_sc[d.tok >> 7] += d.val;

        uint64_t blk_pref[BLK_V + 1];
        uint32_t blk_cdf[BLK_V + 1];
        blk_pref[0] = 0;
        blk_cdf[0] = 0;
        for (uint32_t b = 0; b < num_blks; ++b) {
            blk_pref[b + 1] = blk_pref[b] + blk_sc[b];
            const uint32_t s_end = std::min<uint32_t>(V, (b + 1u) << 7);
            blk_cdf[b + 1] = s_end + static_cast<uint32_t>((blk_pref[b + 1] * rem) / total_score);
        }

        // Binary search block b
        uint32_t blo = 0, bhi = num_blks;
        while (blo + 1 < bhi) {
            const uint32_t mid = (blo + bhi) >> 1;
            if (blk_cdf[mid] <= slot) blo = mid;
            else bhi = mid;
        }

        const uint32_t s_base = blo << 7;
        const uint32_t s_lim = std::min<uint32_t>(BLK_V, V - s_base);
        uint32_t loc_sc[BLK_V];
        for (uint32_t k = 0; k < s_lim; ++k) loc_sc[k] = uni[s_base + k];
        for (const auto& d : deltas) {
            if ((d.tok >> 7) == blo) loc_sc[d.tok & 127u] += d.val;
        }

        uint64_t pref = blk_pref[blo];
        uint32_t c_prev = blk_cdf[blo];
        for (uint32_t k = 0; k < s_lim; ++k) {
            pref += loc_sc[k];
            const uint32_t c_next = (s_base + k + 1u) + static_cast<uint32_t>((pref * rem) / total_score);
            if (slot < c_next) {
                out_start = c_prev;
                out_freq = c_next - c_prev;
                return static_cast<uint16_t>(s_base + k);
            }
            c_prev = c_next;
        }
        throw std::runtime_error("Standalone decode_slot failed");
    }

    // Mix neural probabilities (probs[0..V-1], summing ~1.0) with online match + recency cache
    inline void predict_mixed_cdf(const float* neural_probs, float cache_weight = 0.25f) {
        if (scores_scratch.size() != V) {
            scores_scratch.assign(V, 0);
            cdf_scratch.assign(V + 1, 0);
        }
        uint32_t* sc = scores_scratch.data();
        uint64_t total = 0;
        const float nscale = static_cast<float>(PROB_SUM) * (1.0f - cache_weight);
        for (uint32_t s = 0; s < V; ++s) {
            const uint32_t v = static_cast<uint32_t>(neural_probs[s] * nscale);
            sc[s] = v;
            total += v;
        }

        const uint32_t cw = (cache_weight > 0.0f) ? static_cast<uint32_t>(static_cast<float>(PROB_SUM) * cache_weight) : 0u;
        if (cw > 0) {
            for (uint16_t rslot : rec_active) {
                const auto& e = rec_tab[rslot];
                const uint32_t add = (static_cast<uint32_t>(e.hits) * cw) >> 6;
                sc[e.tok] += add;
                total += add;
            }
            const auto& b = bg[prev1];
            if (b.tag == prev1) {
                for (int k = 0; k < 4; ++k) {
                    if (b.cnt[k] > 0) {
                        const uint32_t add = (static_cast<uint32_t>(b.cnt[k]) * cw) >> 8;
                        sc[b.tok[k]] += add;
                        total += add;
                    }
                }
            }
            if (match_len >= 2 && match_pos < history.size()) {
                const uint16_t mt = history[match_pos];
                const uint32_t shift = std::min<uint32_t>(match_len - 2u, 8u);
                const uint32_t boost = (cw >> 1) << shift;
                sc[mt] += boost;
                total += boost;
            }
        }
        if (total == 0) total = 1;

        const uint32_t rem = PROB_SUM - V;
        uint32_t used = 0;
        uint32_t best_s = 0;
        uint32_t best_sc = sc[0];
        cdf_scratch[0] = 0;
        const uint64_t mult = (static_cast<uint64_t>(rem) << 32) / total;
        for (uint32_t s = 0; s < V; ++s) {
            const uint32_t val = sc[s];
            if (val > best_sc) { best_sc = val; best_s = s; }
            const uint32_t f = 1u + static_cast<uint32_t>((static_cast<uint64_t>(val) * mult) >> 32);
            cdf_scratch[s + 1] = f;
            used += f;
        }
        cdf_scratch[best_s + 1] += (PROB_SUM - used);

        uint32_t acc = 0;
        uint32_t next_b = 0;
        lut[0] = 0;
        for (uint32_t s = 0; s < V; ++s) {
            const uint32_t f = cdf_scratch[s + 1];
            cdf_scratch[s + 1] = acc + f;
            while (next_b < 1025u && cdf_scratch[s + 1] > (next_b << 10)) {
                lut[next_b++] = static_cast<uint16_t>(s);
            }
            acc += f;
        }
        while (next_b < 1025u) lut[next_b++] = static_cast<uint16_t>(V);
    }

    inline uint16_t decode_mixed_slot(uint32_t slot) const {
        const uint32_t b = slot >> 10;
        uint32_t lo = lut[b];
        uint32_t hi = std::min<uint32_t>(V, static_cast<uint32_t>(lut[b + 1]) + 1u);
        while (lo + 1 < hi) {
            const uint32_t mid = (lo + hi) >> 1;
            if (cdf_scratch[mid] <= slot) lo = mid;
            else hi = mid;
        }
        return static_cast<uint16_t>(lo);
    }

    inline void update(uint16_t tok) {
        const size_t pos = history.size();

        uni[tok] += 16u;
        uni_blk[tok >> 7] += 16u;
        uni_sum += 16u;
        if (uni_sum >= 262144u * 4u) {
            uint32_t ns = 0;
            std::fill(uni_blk.begin(), uni_blk.end(), 0u);
            for (uint32_t s = 0; s < V; ++s) {
                const uint32_t nv = std::max<uint32_t>(1u, uni[s] >> 1);
                uni[s] = nv;
                uni_blk[s >> 7] += nv;
                ns += nv;
            }
            uni_sum = ns;
        }

        if (pos >= 1) bg[prev1].update(prev1, tok);

        if (tok == 1) {
            ++art_gen;
            rec_active.clear();
        } else {
            add_recency(tok);
        }

        if (pos >= 2) {
            const uint32_t h2 = hash2(prev2, prev1) & MH_MASK;
            const uint32_t cand = match_head[h2];
            match_head[h2] = static_cast<uint32_t>(pos);

            if (match_len > 0 && match_pos < pos) {
                if (history[match_pos] == tok) {
                    ++match_pos;
                    ++match_len;
                } else {
                    match_len = 0;
                }
            }
            if (match_len == 0 && cand != UINT32_MAX && cand >= 2 && cand < pos) {
                if (history[cand - 1] == prev1 && history[cand - 2] == prev2 && history[cand] == tok) {
                    match_pos = cand + 1;
                    match_len = 3;
                }
            }
        }

        history.push_back(tok);
        prev2 = prev1;
        prev1 = tok;
    }
};

// ============================================================================
// Standalone CLI Encode / Decode (P3T1) — Stream-Outer Cache-Friendly Loop
// ============================================================================

#ifndef P3_BUILD_DLL
void encode_tokens_file(const std::string& in_path, const std::string& out_path) {
    const std::string raw = read_file(in_path);
    if (raw.size() % 2 != 0) throw std::runtime_error("Token file size must be even");
    const uint64_t n_tok = raw.size() / 2;
    const uint16_t* toks = reinterpret_cast<const uint16_t*>(raw.data());

    const uint32_t B = (n_tok == 0) ? 1u : DEFAULT_STREAMS;
    const PartitionedStreams ps = partition_round_robin(toks, n_tok, B);

    std::ofstream out(out_path, std::ios::binary);
    if (!out) throw std::runtime_error("Failed to open output: " + out_path);
    out.write("P3T1", 4);
    write_u64(out, n_tok);
    write_u64(out, ps.n_art);
    write_u32(out, B);
    write_u32(out, DEFAULT_VOCAB);
    write_u32(out, BLOCK_LEN);
    for (uint32_t b = 0; b < B; ++b) write_u64(out, ps.streams[b].size());

    std::vector<RansSymbol> sb;
    sb.reserve(BLOCK_LEN);
    std::vector<uint32_t> words;
    words.reserve(BLOCK_LEN);

    for (uint32_t b = 0; b < B; ++b) {
        const auto& st = ps.streams[b];
        TokenStreamPredictor pred(DEFAULT_VOCAB);
        for (uint64_t t0 = 0; t0 < st.size(); t0 += BLOCK_LEN) {
            const uint64_t t1 = std::min<uint64_t>(st.size(), t0 + BLOCK_LEN);
            sb.clear();
            for (uint64_t t = t0; t < t1; ++t) {
                const uint16_t tok = st[t];
                uint32_t start = 0, freq = 0;
                pred.encode_standalone_sym(tok, start, freq);
                sb.push_back({start, freq - 1u});
                pred.update(tok);
            }
            words.clear();
            uint64_t x = RANS_L;
            for (size_t i = sb.size(); i-- > 0;) {
                const uint32_t start = sb[i].start;
                const uint32_t freq = static_cast<uint32_t>(sb[i].freq_m1) + 1u;
                const uint64_t x_max = ((RANS_L >> PROB_BITS) << 32) * freq;
                if (x >= x_max) {
                    words.push_back(static_cast<uint32_t>(x));
                    x >>= 32;
                }
                x = ((x / freq) << PROB_BITS) + (x % freq) + start;
            }
            words.push_back(static_cast<uint32_t>(x));
            words.push_back(static_cast<uint32_t>(x >> 32));
            write_u32(out, static_cast<uint32_t>(words.size()));
            out.write(reinterpret_cast<const char*>(words.data()),
                      static_cast<std::streamsize>(words.size() * sizeof(uint32_t)));
        }
    }
    if (!out) throw std::runtime_error("Write error: " + out_path);
}

void decode_tokens_file(const std::string& in_path, const std::string& out_path) {
    const std::string enc = read_file(in_path);
    if (enc.size() < 32 || std::memcmp(enc.data(), "P3T1", 4) != 0) {
        throw std::runtime_error("Invalid P3T1 header");
    }
    const uint64_t total_toks = read_u64(enc.data() + 4);
    const uint64_t n_art = read_u64(enc.data() + 12);
    const uint32_t B = read_u32(enc.data() + 20);
    const uint32_t V = read_u32(enc.data() + 24);
    const uint32_t blk_len = read_u32(enc.data() + 28);

    size_t pos = 32 + static_cast<size_t>(B) * 8;
    if (enc.size() < pos) throw std::runtime_error("Truncated P3T1 stream lens");

    std::vector<uint64_t> slen(B, 0);
    std::vector<std::vector<uint16_t>> streams(B);
    for (uint32_t b = 0; b < B; ++b) {
        slen[b] = read_u64(enc.data() + 32 + b * 8);
        streams[b].resize(slen[b]);
    }

    for (uint32_t b = 0; b < B; ++b) {
        auto& st = streams[b];
        TokenStreamPredictor pred(V);
        for (uint64_t t0 = 0; t0 < st.size(); t0 += blk_len) {
            const uint64_t t1 = std::min<uint64_t>(st.size(), t0 + blk_len);
            if (pos + 4 > enc.size()) throw std::runtime_error("Truncated block word count");
            const uint32_t nw = read_u32(enc.data() + pos);
            pos += 4;
            const size_t nbytes = static_cast<size_t>(nw) * 4;
            if (nw < 2 || pos + nbytes > enc.size()) throw std::runtime_error("Truncated block words");
            const size_t wend = pos + nbytes;
            const uint32_t hi = read_u32(enc.data() + wend - 4);
            const uint32_t lo = read_u32(enc.data() + wend - 8);
            uint64_t x = (static_cast<uint64_t>(hi) << 32) | lo;
            size_t wp = wend - 8;
            pos = wend;

            for (uint64_t t = t0; t < t1; ++t) {
                const uint32_t slot = static_cast<uint32_t>(x & (PROB_SUM - 1u));
                uint32_t start = 0, freq = 0;
                const uint16_t tok = pred.decode_standalone_sym(slot, start, freq);
                x = freq * (x >> PROB_BITS) + (slot - start);
                if (x < RANS_L) {
                    wp -= 4;
                    x = (x << 32) | read_u32(enc.data() + wp);
                }
                st[t] = tok;
                pred.update(tok);
            }
        }
    }
    if (pos != enc.size()) throw std::runtime_error("Trailing bytes in P3T1");

    const auto out_toks = unpartition_round_robin(streams, total_toks, n_art, B);
    std::ofstream fout(out_path, std::ios::binary);
    if (!fout) throw std::runtime_error("Failed to open output: " + out_path);
    if (!out_toks.empty()) {
        fout.write(reinterpret_cast<const char*>(out_toks.data()),
                   static_cast<std::streamsize>(out_toks.size() * sizeof(uint16_t)));
    }
    if (!fout) throw std::runtime_error("Write error: " + out_path);
}
#endif

// ============================================================================
// C ABI Session for PyTorch / ROCm Neural Coding (p3_rans.dll)
// ============================================================================

struct NeuralEncoderSession {
    uint64_t total_toks = 0;
    uint64_t n_art = 0;
    uint32_t B = 64;
    uint32_t V = 16384;
    uint32_t blk_len = BLOCK_LEN;
    float cache_weight = 0.20f;
    std::vector<std::vector<uint16_t>> streams;
    std::vector<TokenStreamPredictor> preds;
    std::vector<std::vector<RansSymbol>> sym_bufs;
    std::ofstream out;
};

} // namespace

extern "C" {

P3_API void* p3_enc_create(const uint16_t* tokens, uint64_t n_tok, uint32_t B, uint32_t V,
                           float cache_weight, const char* out_path,
                           uint64_t* out_slen, uint64_t* out_max_slen) {
    try {
        auto* sess = new NeuralEncoderSession();
        sess->total_toks = n_tok;
        sess->B = B;
        sess->V = V;
        sess->cache_weight = cache_weight;

        auto ps = partition_round_robin(tokens, n_tok, B);
        sess->n_art = ps.n_art;
        sess->streams = std::move(ps.streams);
        sess->preds.reserve(B);
        sess->sym_bufs.resize(B);

        uint64_t mlen = 0;
        for (uint32_t b = 0; b < B; ++b) {
            sess->preds.emplace_back(V);
            sess->sym_bufs[b].reserve(BLOCK_LEN);
            out_slen[b] = sess->streams[b].size();
            mlen = std::max<uint64_t>(mlen, out_slen[b]);
        }
        *out_max_slen = mlen;

        sess->out.open(out_path, std::ios::binary);
        if (!sess->out) { delete sess; return nullptr; }
        sess->out.write("P3N1", 4);
        write_u64(sess->out, n_tok);
        write_u64(sess->out, sess->n_art);
        write_u32(sess->out, B);
        write_u32(sess->out, V);
        write_u32(sess->out, sess->blk_len);
        for (uint32_t b = 0; b < B; ++b) write_u64(sess->out, out_slen[b]);
        return sess;
    } catch (...) {
        return nullptr;
    }
}

P3_API int p3_enc_get_step_tokens(void* handle, uint64_t t, uint16_t* out_toks_b) {
    auto* sess = static_cast<NeuralEncoderSession*>(handle);
    if (!sess) return -1;
    for (uint32_t b = 0; b < sess->B; ++b) {
        out_toks_b[b] = (t < sess->streams[b].size()) ? sess->streams[b][t] : 0;
    }
    return 0;
}

static void flush_neural_block(NeuralEncoderSession* sess) {
    std::vector<uint32_t> words;
    words.reserve(BLOCK_LEN);
    for (uint32_t b = 0; b < sess->B; ++b) {
        auto& sb = sess->sym_bufs[b];
        if (sb.empty()) continue;
        words.clear();
        uint64_t x = RANS_L;
        for (size_t i = sb.size(); i-- > 0;) {
            const uint32_t start = sb[i].start;
            const uint32_t freq = static_cast<uint32_t>(sb[i].freq_m1) + 1u;
            const uint64_t x_max = ((RANS_L >> PROB_BITS) << 32) * freq;
            if (x >= x_max) {
                words.push_back(static_cast<uint32_t>(x));
                x >>= 32;
            }
            x = ((x / freq) << PROB_BITS) + (x % freq) + start;
        }
        words.push_back(static_cast<uint32_t>(x));
        words.push_back(static_cast<uint32_t>(x >> 32));
        write_u32(sess->out, static_cast<uint32_t>(words.size()));
        sess->out.write(reinterpret_cast<const char*>(words.data()),
                        static_cast<std::streamsize>(words.size() * sizeof(uint32_t)));
        sb.clear();
    }
}

P3_API int p3_enc_push_chunk(void* handle, uint64_t t_start, uint32_t steps, const float* probs_sbv) {
    auto* sess = static_cast<NeuralEncoderSession*>(handle);
    if (!sess) return -1;
    const uint32_t B = sess->B;
    const uint32_t V = sess->V;
    for (uint32_t s = 0; s < steps; ++s) {
        const uint64_t t = t_start + s;
        for (uint32_t b = 0; b < B; ++b) {
            if (t >= sess->streams[b].size()) continue;
            const uint16_t tok = sess->streams[b][t];
            const float* pr = probs_sbv + (static_cast<size_t>(s) * B + b) * V;
            sess->preds[b].predict_mixed_cdf(pr, sess->cache_weight);
            const uint32_t start = sess->preds[b].cdf_scratch[tok];
            const uint32_t freq = sess->preds[b].cdf_scratch[tok + 1] - start;
            sess->sym_bufs[b].push_back({start, freq - 1u});
            if (sess->cache_weight > 0.0f) sess->preds[b].update(tok);
        }
        if (((t + 1) % sess->blk_len) == 0) flush_neural_block(sess);
    }
    return 0;
}

P3_API int p3_enc_get_chunk_tokens(void* handle, uint64_t t_start, uint32_t steps, uint16_t* out_toks_sb) {
    auto* sess = static_cast<NeuralEncoderSession*>(handle);
    if (!sess) return -1;
    const uint32_t B = sess->B;
    for (uint32_t s = 0; s < steps; ++s) {
        const uint64_t t = t_start + s;
        uint16_t* row = out_toks_sb + static_cast<size_t>(s) * B;
        for (uint32_t b = 0; b < B; ++b) {
            row[b] = (t < sess->streams[b].size()) ? sess->streams[b][t] : 0;
        }
    }
    return 0;
}

P3_API uint64_t p3_enc_finish(void* handle) {
    auto* sess = static_cast<NeuralEncoderSession*>(handle);
    if (!sess) return 0;
    flush_neural_block(sess);
    sess->out.flush();
    const uint64_t sz = static_cast<uint64_t>(sess->out.tellp());
    sess->out.close();
    delete sess;
    return sz;
}

struct NeuralDecoderSession {
    std::string enc;
    uint64_t total_toks = 0;
    uint64_t n_art = 0;
    uint32_t B = 64;
    uint32_t V = 16384;
    uint32_t blk_len = BLOCK_LEN;
    float cache_weight = 0.0f;
    std::vector<uint64_t> slen;
    std::vector<std::vector<uint16_t>> streams;
    std::vector<TokenStreamPredictor> preds;
    std::vector<uint64_t> rans_state;
    std::vector<size_t> word_end;
    size_t pos = 0;
};

static void load_neural_block_headers(NeuralDecoderSession* sess, uint64_t t_block_start) {
    for (uint32_t b = 0; b < sess->B; ++b) {
        if (t_block_start >= sess->slen[b]) continue;
        if (sess->pos + 4 > sess->enc.size()) throw std::runtime_error("Truncated P3N1 block len");
        const uint32_t nw = read_u32(sess->enc.data() + sess->pos);
        sess->pos += 4;
        const size_t nbytes = static_cast<size_t>(nw) * 4;
        if (nw < 2 || sess->pos + nbytes > sess->enc.size()) throw std::runtime_error("Truncated P3N1 block words");
        const size_t wend = sess->pos + nbytes;
        const uint32_t hi = read_u32(sess->enc.data() + wend - 4);
        const uint32_t lo = read_u32(sess->enc.data() + wend - 8);
        sess->rans_state[b] = (static_cast<uint64_t>(hi) << 32) | lo;
        sess->word_end[b] = wend - 8;
        sess->pos = wend;
    }
}

P3_API void* p3_dec_create(const char* in_path, float cache_weight,
                           uint32_t* out_B, uint32_t* out_V, uint64_t* out_n_tok,
                           uint64_t* out_n_art, uint64_t* out_slen, uint64_t* out_max_slen) {
    try {
        auto* sess = new NeuralDecoderSession();
        sess->enc = read_file(in_path);
        sess->cache_weight = cache_weight;
        if (sess->enc.size() < 32 || std::memcmp(sess->enc.data(), "P3N1", 4) != 0) {
            delete sess;
            return nullptr;
        }
        sess->total_toks = read_u64(sess->enc.data() + 4);
        sess->n_art = read_u64(sess->enc.data() + 12);
        sess->B = read_u32(sess->enc.data() + 20);
        sess->V = read_u32(sess->enc.data() + 24);
        sess->blk_len = read_u32(sess->enc.data() + 28);

        sess->pos = 32 + static_cast<size_t>(sess->B) * 8;
        if (sess->enc.size() < sess->pos) { delete sess; return nullptr; }

        sess->slen.resize(sess->B);
        sess->streams.resize(sess->B);
        sess->rans_state.assign(sess->B, 0);
        sess->word_end.assign(sess->B, 0);
        sess->preds.reserve(sess->B);

        uint64_t mlen = 0;
        for (uint32_t b = 0; b < sess->B; ++b) {
            sess->slen[b] = read_u64(sess->enc.data() + 32 + b * 8);
            sess->streams[b].resize(sess->slen[b]);
            sess->preds.emplace_back(sess->V);
            out_slen[b] = sess->slen[b];
            mlen = std::max<uint64_t>(mlen, sess->slen[b]);
        }
        *out_B = sess->B;
        *out_V = sess->V;
        *out_n_tok = sess->total_toks;
        *out_n_art = sess->n_art;
        *out_max_slen = mlen;

        load_neural_block_headers(sess, 0);
        return sess;
    } catch (...) {
        return nullptr;
    }
}

P3_API int p3_dec_step_probs(void* handle, uint64_t t, const float* probs_bv, uint16_t* out_toks_b) {
    auto* sess = static_cast<NeuralDecoderSession*>(handle);
    if (!sess) return -1;
    try {
        if (t > 0 && (t % sess->blk_len) == 0) {
            load_neural_block_headers(sess, t);
        }
        const uint32_t B = sess->B;
        const uint32_t V = sess->V;
        for (uint32_t b = 0; b < B; ++b) {
            if (t >= sess->slen[b]) {
                out_toks_b[b] = 0;
                continue;
            }
            const float* pr = probs_bv + static_cast<size_t>(b) * V;
            sess->preds[b].predict_mixed_cdf(pr, sess->cache_weight);
            uint64_t x = sess->rans_state[b];
            const uint32_t slot = static_cast<uint32_t>(x & (PROB_SUM - 1u));
            const uint16_t tok = sess->preds[b].decode_mixed_slot(slot);
            const uint32_t start = sess->preds[b].cdf_scratch[tok];
            const uint32_t freq = sess->preds[b].cdf_scratch[tok + 1] - start;
            x = freq * (x >> PROB_BITS) + (slot - start);
            if (x < RANS_L) {
                sess->word_end[b] -= 4;
                x = (x << 32) | read_u32(sess->enc.data() + sess->word_end[b]);
            }
            sess->rans_state[b] = x;
            sess->streams[b][t] = tok;
            out_toks_b[b] = tok;
            if (sess->cache_weight > 0.0f) sess->preds[b].update(tok);
        }
        return 0;
    } catch (...) {
        return -2;
    }
}

P3_API int p3_dec_finish(void* handle, const char* out_path) {
    auto* sess = static_cast<NeuralDecoderSession*>(handle);
    if (!sess) return -1;
    try {
        if (sess->pos != sess->enc.size()) {
            delete sess;
            return -2;
        }
        const auto out_toks = unpartition_round_robin(sess->streams, sess->total_toks, sess->n_art, sess->B);
        std::ofstream fout(out_path, std::ios::binary);
        if (!fout) { delete sess; return -3; }
        if (!out_toks.empty()) {
            fout.write(reinterpret_cast<const char*>(out_toks.data()),
                       static_cast<std::streamsize>(out_toks.size() * sizeof(uint16_t)));
        }
        const bool ok = static_cast<bool>(fout);
        delete sess;
        return ok ? 0 : -4;
    } catch (...) {
        delete sess;
        return -5;
    }
}

} // extern "C"

#ifndef P3_BUILD_DLL
int main(int argc, char** argv) {
    try {
        if (argc != 4) {
            std::cerr << "Usage:\n"
                      << "  p3_token_rans encode <tokens.u16> <out.p3t>\n"
                      << "  p3_token_rans decode <in.p3t> <out.u16>\n";
            return 1;
        }
        const std::string_view cmd = argv[1];
        if (cmd == "encode") {
            encode_tokens_file(argv[2], argv[3]);
        } else if (cmd == "decode") {
            decode_tokens_file(argv[2], argv[3]);
        } else {
            throw std::runtime_error("Unknown command");
        }
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 2;
    }
}
#endif
