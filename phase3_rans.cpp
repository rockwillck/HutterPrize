#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

constexpr uint32_t PROB_BITS = 16;
constexpr uint32_t PROB_SUM = 1u << PROB_BITS; // 65536
constexpr uint64_t RANS_L = 1ULL << 31;
constexpr uint32_t NUM_STREAMS = 64;
constexpr uint32_t BLOCK_LEN = 262144; // 256 KB per stream per block

struct RansSymbol {
    uint16_t start;
    uint16_t freq_m1; // freq - 1, so freq in [1, 65536] fits in uint16_t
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
    if (sz > 0 && !in.read(buf.data(), sz)) throw std::runtime_error("Failed to read input: " + path);
    return buf;
}

void write_file_all(const std::string& path, const char* data, size_t len) {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("Failed to open output: " + path);
    if (len > 0 && !out.write(data, static_cast<std::streamsize>(len))) {
        throw std::runtime_error("Failed to write output: " + path);
    }
}

// ============================================================================
// Pluggable Online Predictor: Order-1 + Sparse Order-2/Order-4 + Match Cache
// ============================================================================

struct SmallCtxBucket {
    uint32_t tag = 0;
    uint8_t sym[4] = {0, 0, 0, 0};
    uint16_t cnt[4] = {0, 0, 0, 0};

    void clear_for_tag(uint32_t new_tag) {
        tag = new_tag;
        sym[0] = sym[1] = sym[2] = sym[3] = 0;
        cnt[0] = cnt[1] = cnt[2] = cnt[3] = 0;
    }

    void update(uint8_t s) {
        int empty_slot = -1;
        int min_slot = 0;
        for (int k = 0; k < 4; ++k) {
            if (cnt[k] > 0 && sym[k] == s) {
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
        sym[slot] = s;
        cnt[slot] = 16;
    }
};

struct StreamPredictor {
    static constexpr uint32_t O2_BITS = 16;
    static constexpr uint32_t O2_MASK = (1u << O2_BITS) - 1;
    static constexpr uint32_t O4_BITS = 17;
    static constexpr uint32_t O4_MASK = (1u << O4_BITS) - 1;
    static constexpr uint32_t MH_BITS = 17;
    static constexpr uint32_t MH_MASK = (1u << MH_BITS) - 1;

    std::vector<uint16_t> o1;     // 256 * 256
    std::array<uint32_t, 256> o1_sum{};
    std::vector<SmallCtxBucket> o2;
    std::vector<SmallCtxBucket> o4;
    std::vector<uint32_t> match_head;
    std::vector<uint8_t> history;

    uint32_t ctx4 = 0;
    uint32_t match_pos = 0;
    uint32_t match_len = 0;

    StreamPredictor()
        : o1(256u * 256u, 0),
          o2(1u << O2_BITS),
          o4(1u << O4_BITS),
          match_head(1u << MH_BITS, UINT32_MAX) {
        history.reserve(BLOCK_LEN * 4);
    }

    static inline uint32_t hash32(uint32_t v) {
        v ^= v >> 16;
        v *= 0x7feb352du;
        v ^= v >> 15;
        v *= 0x846ca68bu;
        v ^= v >> 16;
        return v;
    }

    inline void predict_cdf(uint32_t cdf[257]) {
        const size_t pos = history.size();
        const uint8_t c1 = static_cast<uint8_t>(ctx4 & 0xFFu);
        const uint32_t c2 = ctx4 & 0xFFFFu;

        uint32_t scores[256];
        const uint16_t* row1 = &o1[static_cast<size_t>(c1) << 8];
        uint32_t total = 0;
        for (int s = 0; s < 256; ++s) {
            const uint32_t sc = 1u + (static_cast<uint32_t>(row1[s]) >> 2);
            scores[s] = sc;
            total += sc;
        }

        if (pos >= 2) {
            const uint32_t h2 = hash32(c2);
            const auto& b2 = o2[h2 & O2_MASK];
            if (b2.tag == (c2 | 0x10000u)) {
                for (int k = 0; k < 4; ++k) {
                    if (b2.cnt[k] > 0) {
                        const uint32_t add = static_cast<uint32_t>(b2.cnt[k]);
                        scores[b2.sym[k]] += add;
                        total += add;
                    }
                }
            }
        }

        if (pos >= 4) {
            const uint32_t h4 = hash32(ctx4);
            const auto& b4 = o4[h4 & O4_MASK];
            if (b4.tag == ctx4) {
                for (int k = 0; k < 4; ++k) {
                    if (b4.cnt[k] > 0) {
                        const uint32_t add = static_cast<uint32_t>(b4.cnt[k]) << 2;
                        scores[b4.sym[k]] += add;
                        total += add;
                    }
                }
            }
        }

        if (match_len >= 3 && match_pos < pos) {
            const uint8_t mbyte = history[match_pos];
            const uint32_t shift = std::min<uint32_t>(match_len - 3u, 8u);
            const uint32_t boost = 256u << shift;
            scores[mbyte] += boost;
            total += boost;
        }

        // Exact deterministic CDF over [0, 65536] with freq[s] >= 1
        static constexpr uint32_t kRem = PROB_SUM - 256u; // 65280
        const uint32_t scale = (kRem << 16) / total;
        uint32_t used = 0;
        int best_s = 0;
        uint32_t best_sc = scores[0];
        cdf[0] = 0;
        for (int s = 0; s < 256; ++s) {
            if (scores[s] > best_sc) {
                best_sc = scores[s];
                best_s = s;
            }
            const uint32_t f = 1u + static_cast<uint32_t>((static_cast<uint64_t>(scores[s]) * scale) >> 16);
            cdf[s + 1] = f; // temporarily store freq
            used += f;
        }
        cdf[best_s + 1] += (PROB_SUM - used);
        uint32_t acc = 0;
        for (int s = 0; s < 256; ++s) {
            const uint32_t f = cdf[s + 1];
            cdf[s + 1] = acc + f;
            acc += f;
        }
    }

    inline void update(uint8_t s) {
        const size_t pos = history.size();
        const uint8_t c1 = static_cast<uint8_t>(ctx4 & 0xFFu);
        const uint32_t c2 = ctx4 & 0xFFFFu;

        // Order-1 update
        uint16_t* row1 = &o1[static_cast<size_t>(c1) << 8];
        row1[s] = static_cast<uint16_t>(row1[s] + 16u);
        o1_sum[c1] += 16u;
        if (o1_sum[c1] >= 16384u) {
            uint32_t ns = 0;
            for (int k = 0; k < 256; ++k) {
                row1[k] = static_cast<uint16_t>(row1[k] >> 1);
                ns += row1[k];
            }
            o1_sum[c1] = ns;
        }

        // Order-2 update
        if (pos >= 2) {
            const uint32_t h2 = hash32(c2);
            auto& b2 = o2[h2 & O2_MASK];
            const uint32_t tag2 = c2 | 0x10000u;
            if (b2.tag != tag2) b2.clear_for_tag(tag2);
            b2.update(s);
        }

        // Order-4 & match update
        if (pos >= 4) {
            const uint32_t h4 = hash32(ctx4);
            auto& b4 = o4[h4 & O4_MASK];
            if (b4.tag != ctx4) b4.clear_for_tag(ctx4);
            b4.update(s);

            const uint32_t mh = h4 & MH_MASK;
            const uint32_t prev_cand = match_head[mh];
            match_head[mh] = static_cast<uint32_t>(pos);

            if (match_len > 0 && match_pos < pos) {
                if (history[match_pos] == s) {
                    ++match_pos;
                    ++match_len;
                } else {
                    match_len = 0;
                }
            }
            if (match_len == 0 && prev_cand != UINT32_MAX && prev_cand >= 4 && prev_cand < pos) {
                if (history[prev_cand - 1] == history[pos - 1] &&
                    history[prev_cand - 2] == history[pos - 2] &&
                    history[prev_cand - 3] == history[pos - 3] &&
                    history[prev_cand - 4] == history[pos - 4] &&
                    history[prev_cand] == s) {
                    match_pos = prev_cand + 1;
                    match_len = 5;
                }
            }
        }

        history.push_back(s);
        ctx4 = (ctx4 << 8) | s;
    }
};

// ============================================================================
// Batched 64-Stream rANS Encoder & Decoder
// ============================================================================

inline uint32_t find_symbol(const uint32_t cdf[257], uint32_t slot) {
    // Binary search over 256 symbols
    uint32_t lo = 0, hi = 256;
    while (lo + 1 < hi) {
        const uint32_t mid = (lo + hi) >> 1;
        if (cdf[mid] <= slot) lo = mid;
        else hi = mid;
    }
    return lo;
}

void encode_file(const std::string& input_path, const std::string& output_path) {
    const std::string raw = read_file(input_path);
    const uint64_t total_len = raw.size();
    const uint32_t B = (total_len == 0) ? 1u : static_cast<uint32_t>(std::min<uint64_t>(NUM_STREAMS, total_len));

    std::vector<uint64_t> slen(B, 0);
    std::vector<uint64_t> soff(B, 0);
    const uint64_t base = total_len / B;
    const uint64_t rem = total_len % B;
    uint64_t cur = 0;
    for (uint32_t b = 0; b < B; ++b) {
        slen[b] = base + (b < rem ? 1ULL : 0ULL);
        soff[b] = cur;
        cur += slen[b];
    }

    const uint64_t max_slen = (B > 0) ? slen[0] : 0;
    const uint64_t num_blocks = (max_slen + BLOCK_LEN - 1) / BLOCK_LEN;

    std::vector<StreamPredictor> preds(B);
    std::vector<std::vector<RansSymbol>> sym_bufs(B);
    for (uint32_t b = 0; b < B; ++b) sym_bufs[b].reserve(BLOCK_LEN);

    std::ofstream out(output_path, std::ios::binary);
    if (!out) throw std::runtime_error("Failed to open output: " + output_path);
    out.write("P3R1", 4);
    write_u64(out, total_len);
    write_u32(out, B);
    write_u32(out, BLOCK_LEN);

    std::vector<uint32_t> words;
    words.reserve(BLOCK_LEN);
    uint32_t cdf[257];

    for (uint64_t blk = 0; blk < num_blocks; ++blk) {
        const uint64_t t_start = blk * BLOCK_LEN;
        const uint64_t t_end = std::min<uint64_t>(max_slen, t_start + BLOCK_LEN);

        // Lockstep forward pass across all B streams for this block
        for (uint32_t b = 0; b < B; ++b) sym_bufs[b].clear();
        for (uint64_t t = t_start; t < t_end; ++t) {
            for (uint32_t b = 0; b < B; ++b) {
                if (t >= slen[b]) continue;
                const uint8_t s = static_cast<uint8_t>(raw[soff[b] + t]);
                preds[b].predict_cdf(cdf);
                const uint32_t start = cdf[s];
                const uint32_t freq = cdf[s + 1] - start;
                sym_bufs[b].push_back({static_cast<uint16_t>(start), static_cast<uint16_t>(freq - 1u)});
                preds[b].update(s);
            }
        }

        // Reverse rANS encode each stream's block independently
        for (uint32_t b = 0; b < B; ++b) {
            const auto& sb = sym_bufs[b];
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

            write_u32(out, static_cast<uint32_t>(words.size()));
            out.write(reinterpret_cast<const char*>(words.data()),
                      static_cast<std::streamsize>(words.size() * sizeof(uint32_t)));
        }
    }
    if (!out) throw std::runtime_error("Write error: " + output_path);
}

void decode_file(const std::string& input_path, const std::string& output_path) {
    const std::string enc = read_file(input_path);
    if (enc.size() < 20 || std::memcmp(enc.data(), "P3R1", 4) != 0) {
        throw std::runtime_error("Invalid P3R1 header");
    }
    const uint64_t total_len = read_u64(enc.data() + 4);
    const uint32_t B = read_u32(enc.data() + 12);
    const uint32_t blk_len = read_u32(enc.data() + 16);
    if (B == 0 || blk_len == 0) throw std::runtime_error("Invalid P3R1 params");

    std::vector<uint64_t> slen(B, 0);
    std::vector<uint64_t> soff(B, 0);
    const uint64_t base = total_len / B;
    const uint64_t rem = total_len % B;
    uint64_t cur = 0;
    for (uint32_t b = 0; b < B; ++b) {
        slen[b] = base + (b < rem ? 1ULL : 0ULL);
        soff[b] = cur;
        cur += slen[b];
    }

    const uint64_t max_slen = slen[0];
    const uint64_t num_blocks = (max_slen + blk_len - 1) / blk_len;

    std::string out(total_len, '\0');
    std::vector<StreamPredictor> preds(B);
    std::vector<uint64_t> rans_state(B, 0);
    std::vector<size_t> word_end(B, 0);
    uint32_t cdf[257];

    size_t pos = 20;
    for (uint64_t blk = 0; blk < num_blocks; ++blk) {
        const uint64_t t_start = blk * blk_len;
        const uint64_t t_end = std::min<uint64_t>(max_slen, t_start + blk_len);

        for (uint32_t b = 0; b < B; ++b) {
            if (t_start >= slen[b]) continue;
            if (pos + 4 > enc.size()) throw std::runtime_error("Truncated block len");
            const uint32_t nw = read_u32(enc.data() + pos);
            pos += 4;
            const size_t nbytes = static_cast<size_t>(nw) * 4;
            if (nw < 2 || pos + nbytes > enc.size()) throw std::runtime_error("Truncated block words");
            const size_t wend = pos + nbytes;
            const uint32_t hi = read_u32(enc.data() + wend - 4);
            const uint32_t lo = read_u32(enc.data() + wend - 8);
            rans_state[b] = (static_cast<uint64_t>(hi) << 32) | lo;
            word_end[b] = wend - 8;
            pos = wend;
        }

        for (uint64_t t = t_start; t < t_end; ++t) {
            for (uint32_t b = 0; b < B; ++b) {
                if (t >= slen[b]) continue;
                preds[b].predict_cdf(cdf);
                uint64_t x = rans_state[b];
                const uint32_t slot = static_cast<uint32_t>(x & (PROB_SUM - 1u));
                const uint32_t s = find_symbol(cdf, slot);
                const uint32_t start = cdf[s];
                const uint32_t freq = cdf[s + 1] - start;
                x = freq * (x >> PROB_BITS) + (slot - start);
                if (x < RANS_L) {
                    word_end[b] -= 4;
                    x = (x << 32) | read_u32(enc.data() + word_end[b]);
                }
                rans_state[b] = x;
                const uint8_t sb = static_cast<uint8_t>(s);
                out[soff[b] + t] = static_cast<char>(sb);
                preds[b].update(sb);
            }
        }
    }
    if (pos != enc.size()) throw std::runtime_error("Trailing bytes in P3R1");
    write_file_all(output_path, out.data(), out.size());
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 4) {
            std::cerr << "Usage:\n"
                      << "  phase3_rans encode <input_bin> <output_p3>\n"
                      << "  phase3_rans decode <input_p3> <output_bin>\n";
            return 1;
        }
        const std::string_view cmd = argv[1];
        if (cmd == "encode") {
            encode_file(argv[2], argv[3]);
        } else if (cmd == "decode") {
            decode_file(argv[2], argv[3]);
        } else {
            throw std::runtime_error("Unknown command");
        }
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 2;
    }
}
