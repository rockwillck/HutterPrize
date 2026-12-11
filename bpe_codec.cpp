#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <queue>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace {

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

inline void write_u16(std::ofstream& out, uint16_t v) {
    out.write(reinterpret_cast<const char*>(&v), 2);
}

inline void write_u32(std::ofstream& out, uint32_t v) {
    out.write(reinterpret_cast<const char*>(&v), 4);
}

inline uint16_t read_u16(const char* p) {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}

inline uint32_t read_u32(const char* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

inline bool is_ascii_alpha(unsigned char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}

inline bool is_ascii_digit(unsigned char c) {
    return c >= '0' && c <= '9';
}

// Deterministic byte-level pre-tokenizer: partitions [0..n) into non-empty contiguous slices.
// Guarantees \x01 and \x02 (and L3 control tokens) are always isolated 1-byte chunks.
inline size_t next_chunk_end(const char* p, size_t n, size_t i) {
    const unsigned char c = static_cast<unsigned char>(p[i]);
    if (c < 0x20 || c == 0x7f) {
        if (c == '\n' || c == '\t') {
            size_t j = i + 1;
            while (j < n && j - i < 4 && static_cast<unsigned char>(p[j]) == c) ++j;
            return j;
        }
        return i + 1;
    }
    if (c == ' ') {
        if (i + 1 < n && is_ascii_alpha(static_cast<unsigned char>(p[i + 1]))) {
            size_t j = i + 2;
            while (j < n && j - i < 24 && is_ascii_alpha(static_cast<unsigned char>(p[j]))) ++j;
            return j;
        }
        size_t j = i + 1;
        while (j < n && j - i < 8 && p[j] == ' ') ++j;
        return j;
    }
    if (is_ascii_alpha(c)) {
        size_t j = i + 1;
        while (j < n && j - i < 24 && is_ascii_alpha(static_cast<unsigned char>(p[j]))) ++j;
        return j;
    }
    if (is_ascii_digit(c)) {
        size_t j = i + 1;
        while (j < n && j - i < 3 && is_ascii_digit(static_cast<unsigned char>(p[j]))) ++j;
        return j;
    }
    if (c >= 0x80) {
        size_t j = i + 1;
        while (j < n && j - i < 4 && static_cast<unsigned char>(p[j]) >= 0x80) ++j;
        return j;
    }
    return i + 1;
}

inline uint32_t pack_pair(uint16_t a, uint16_t b) {
    return (static_cast<uint32_t>(a) << 16) | b;
}

struct MergePair {
    uint16_t left;
    uint16_t right;
};

struct BpeModel {
    uint32_t vocab_size = 256;
    std::vector<MergePair> merges;
    std::unordered_map<uint32_t, uint16_t> pair_to_id;
    std::vector<std::string> tok_bytes;
};

void save_bpe(const std::string& path, uint32_t vocab_size, const std::vector<MergePair>& merges) {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("Failed to open BPE output: " + path);
    out.write("BPE1", 4);
    write_u32(out, vocab_size);
    for (const auto& mp : merges) {
        write_u16(out, mp.left);
        write_u16(out, mp.right);
    }
    if (!out) throw std::runtime_error("Write error: " + path);
}

BpeModel load_bpe(const std::string& path) {
    const std::string raw = read_file(path);
    if (raw.size() < 8 || std::memcmp(raw.data(), "BPE1", 4) != 0) {
        throw std::runtime_error("Invalid BPE1 file: " + path);
    }
    BpeModel m;
    m.vocab_size = read_u32(raw.data() + 4);
    if (m.vocab_size < 256 || m.vocab_size > 65536) throw std::runtime_error("Bad vocab size");
    const size_t nmerges = m.vocab_size - 256;
    if (raw.size() != 8 + nmerges * 4) throw std::runtime_error("Truncated BPE1 file");

    m.merges.resize(nmerges);
    m.pair_to_id.reserve(nmerges * 2 + 16);
    m.tok_bytes.resize(m.vocab_size);
    for (uint32_t i = 0; i < 256; ++i) {
        m.tok_bytes[i].assign(1, static_cast<char>(i));
    }
    for (size_t k = 0; k < nmerges; ++k) {
        const uint16_t l = read_u16(raw.data() + 8 + k * 4);
        const uint16_t r = read_u16(raw.data() + 8 + k * 4 + 2);
        m.merges[k] = {l, r};
        const uint16_t id = static_cast<uint16_t>(256 + k);
        m.pair_to_id.emplace(pack_pair(l, r), id);
        m.tok_bytes[id] = m.tok_bytes[l] + m.tok_bytes[r];
    }
    return m;
}

void train_bpe(const std::string& articles_path, uint32_t vocab_size, uint64_t sample_mb, const std::string& out_path) {
    if (vocab_size < 256 || vocab_size > 65535) throw std::runtime_error("vocab_size must be in [256, 65535]");
    const std::string raw = read_file(articles_path);
    const size_t n = raw.size();
    const char* p = raw.data();

    // Find article boundaries (\x01) for stratified sampling across the whole sorted corpus
    std::vector<size_t> art_starts;
    for (size_t i = 0; i < n; ++i) {
        if (p[i] == '\x01') art_starts.push_back(i);
    }
    if (art_starts.empty()) art_starts.push_back(0);

    const uint64_t target_bytes = sample_mb * 1024ULL * 1024ULL;
    const size_t stride = (n <= target_bytes) ? 1 : std::max<size_t>(1, n / target_bytes);

    std::unordered_map<std::string, uint64_t> chunk_freq;
    chunk_freq.reserve(500000);
    uint64_t sampled_bytes = 0;

    for (size_t a = 0; a < art_starts.size(); a += stride) {
        const size_t s = art_starts[a];
        const size_t e = (a + 1 < art_starts.size()) ? art_starts[a + 1] : n;
        sampled_bytes += (e - s);
        for (size_t i = s; i < e;) {
            const size_t j = next_chunk_end(p, e, i);
            if (j - i >= 2) {
                chunk_freq[std::string(p + i, j - i)]++;
            }
            i = j;
        }
    }

    struct Word {
        std::vector<uint16_t> syms;
        int64_t count;
    };
    std::vector<Word> words;
    words.reserve(chunk_freq.size());
    for (const auto& kv : chunk_freq) {
        if (kv.second >= 2) {
            Word w;
            w.count = static_cast<int64_t>(kv.second);
            w.syms.resize(kv.first.size());
            for (size_t k = 0; k < kv.first.size(); ++k) {
                w.syms[k] = static_cast<uint8_t>(kv.first[k]);
            }
            words.push_back(std::move(w));
        }
    }
    chunk_freq.clear();

    std::unordered_map<uint32_t, int64_t> pair_counts;
    std::unordered_map<uint32_t, std::vector<uint32_t>> pair_to_words;
    pair_counts.reserve(words.size() * 2 + 16);
    pair_to_words.reserve(words.size() * 2 + 16);

    for (uint32_t wi = 0; wi < words.size(); ++wi) {
        const auto& s = words[wi].syms;
        for (size_t k = 0; k + 1 < s.size(); ++k) {
            const uint32_t pk = pack_pair(s[k], s[k + 1]);
            pair_counts[pk] += words[wi].count;
            auto& vec = pair_to_words[pk];
            if (vec.empty() || vec.back() != wi) vec.push_back(wi);
        }
    }

    struct HeapItem {
        int64_t count;
        uint32_t pk;
        bool operator<(const HeapItem& o) const {
            if (count != o.count) return count < o.count;
            return pk > o.pk;
        }
    };
    std::priority_queue<HeapItem> pq;
    for (const auto& kv : pair_counts) {
        if (kv.second > 0) pq.push({kv.second, kv.first});
    }

    const uint32_t target_merges = vocab_size - 256;
    std::vector<MergePair> merges;
    merges.reserve(target_merges);

    std::vector<uint16_t> next_syms;
    std::vector<uint32_t> touched_pairs;

    while (merges.size() < target_merges && !pq.empty()) {
        const HeapItem top = pq.top();
        pq.pop();
        auto pit = pair_counts.find(top.pk);
        if (pit == pair_counts.end() || pit->second != top.count || top.count <= 0) continue;

        const uint16_t left = static_cast<uint16_t>(top.pk >> 16);
        const uint16_t right = static_cast<uint16_t>(top.pk & 0xFFFFu);
        const uint16_t new_id = static_cast<uint16_t>(256 + merges.size());
        merges.push_back({left, right});

        touched_pairs.clear();
        const auto& wlist = pair_to_words[top.pk];
        for (uint32_t wi : wlist) {
            auto& syms = words[wi].syms;
            if (syms.size() < 2) continue;
            bool has_pair = false;
            for (size_t k = 0; k + 1 < syms.size(); ++k) {
                if (syms[k] == left && syms[k + 1] == right) { has_pair = true; break; }
            }
            if (!has_pair) continue;

            const int64_t wc = words[wi].count;
            // Remove old pair contributions
            for (size_t k = 0; k + 1 < syms.size(); ++k) {
                const uint32_t op = pack_pair(syms[k], syms[k + 1]);
                pair_counts[op] -= wc;
                touched_pairs.push_back(op);
            }

            // Merge (left, right) -> new_id
            next_syms.clear();
            for (size_t k = 0; k < syms.size();) {
                if (k + 1 < syms.size() && syms[k] == left && syms[k + 1] == right) {
                    next_syms.push_back(new_id);
                    k += 2;
                } else {
                    next_syms.push_back(syms[k++]);
                }
            }
            syms.swap(next_syms);

            // Add new pair contributions
            for (size_t k = 0; k + 1 < syms.size(); ++k) {
                const uint32_t np = pack_pair(syms[k], syms[k + 1]);
                pair_counts[np] += wc;
                auto& vec = pair_to_words[np];
                if (vec.empty() || vec.back() != wi) vec.push_back(wi);
                touched_pairs.push_back(np);
            }
        }
        pair_counts[top.pk] = 0;
        pair_to_words.erase(top.pk);

        std::sort(touched_pairs.begin(), touched_pairs.end());
        touched_pairs.erase(std::unique(touched_pairs.begin(), touched_pairs.end()), touched_pairs.end());
        for (uint32_t tp : touched_pairs) {
            const int64_t c = pair_counts[tp];
            if (c > 0) pq.push({c, tp});
        }
    }

    const uint32_t actual_vocab = 256u + static_cast<uint32_t>(merges.size());
    save_bpe(out_path, actual_vocab, merges);
    std::cout << "Trained BPE vocab=" << actual_vocab
              << " on " << (sampled_bytes / (1024.0 * 1024.0)) << " MB stratified ("
              << words.size() << " unique multi-byte chunks) -> " << out_path << "\n";
}

void encode_chunk_bpe(const BpeModel& m, const char* p, size_t len, std::vector<uint16_t>& out) {
    out.resize(len);
    for (size_t k = 0; k < len; ++k) out[k] = static_cast<uint8_t>(p[k]);
    while (out.size() >= 2) {
        uint16_t best_id = UINT16_MAX;
        size_t best_pos = 0;
        for (size_t k = 0; k + 1 < out.size(); ++k) {
            auto it = m.pair_to_id.find(pack_pair(out[k], out[k + 1]));
            if (it != m.pair_to_id.end() && it->second < best_id) {
                best_id = it->second;
                best_pos = k;
            }
        }
        if (best_id == UINT16_MAX) break;
        const uint16_t l = out[best_pos];
        const uint16_t r = out[best_pos + 1];
        size_t w = 0;
        for (size_t k = 0; k < out.size();) {
            if (k + 1 < out.size() && out[k] == l && out[k + 1] == r) {
                out[w++] = best_id;
                k += 2;
            } else {
                out[w++] = out[k++];
            }
        }
        out.resize(w);
    }
}

void encode_bpe(const std::string& bpe_path, const std::string& in_path, const std::string& out_path) {
    const BpeModel m = load_bpe(bpe_path);
    const std::string raw = read_file(in_path);
    const char* p = raw.data();
    const size_t n = raw.size();

    struct CacheSpan {
        uint32_t off;
        uint16_t len;
    };
    std::unordered_map<std::string, CacheSpan> cache;
    cache.reserve(500000);
    std::vector<uint16_t> cache_pool;
    cache_pool.reserve(2000000);

    std::vector<uint16_t> tokens;
    tokens.reserve(n / 3);
    std::vector<uint16_t> tmp;
    std::string key;

    for (size_t i = 0; i < n;) {
        const size_t j = next_chunk_end(p, n, i);
        const size_t clen = j - i;
        if (clen == 1) {
            tokens.push_back(static_cast<uint8_t>(p[i]));
        } else {
            key.assign(p + i, clen);
            auto it = cache.find(key);
            if (it != cache.end()) {
                const CacheSpan sp = it->second;
                tokens.insert(tokens.end(), cache_pool.begin() + sp.off, cache_pool.begin() + sp.off + sp.len);
            } else {
                encode_chunk_bpe(m, p + i, clen, tmp);
                if (cache.size() < 800000) {
                    const uint32_t off = static_cast<uint32_t>(cache_pool.size());
                    cache_pool.insert(cache_pool.end(), tmp.begin(), tmp.end());
                    cache.emplace(key, CacheSpan{off, static_cast<uint16_t>(tmp.size())});
                }
                tokens.insert(tokens.end(), tmp.begin(), tmp.end());
            }
        }
        i = j;
    }

    std::ofstream out(out_path, std::ios::binary);
    if (!out) throw std::runtime_error("Failed to open output: " + out_path);
    if (!tokens.empty()) {
        out.write(reinterpret_cast<const char*>(tokens.data()),
                  static_cast<std::streamsize>(tokens.size() * sizeof(uint16_t)));
    }
    if (!out) throw std::runtime_error("Write error: " + out_path);
    std::cout << "Encoded " << n << " bytes -> " << tokens.size() << " tokens ("
              << (static_cast<double>(n) / std::max<size_t>(1, tokens.size())) << " bytes/tok)\n";
}

void decode_bpe(const std::string& bpe_path, const std::string& tok_path, const std::string& out_path) {
    const BpeModel m = load_bpe(bpe_path);
    const std::string raw = read_file(tok_path);
    if (raw.size() % 2 != 0) throw std::runtime_error("Token file size must be even");
    const size_t ntok = raw.size() / 2;

    std::string out;
    out.reserve(ntok * 4);
    for (size_t i = 0; i < ntok; ++i) {
        const uint16_t tid = read_u16(raw.data() + i * 2);
        if (tid >= m.vocab_size) throw std::runtime_error("Token ID out of range");
        out.append(m.tok_bytes[tid]);
    }
    std::ofstream fout(out_path, std::ios::binary);
    if (!fout) throw std::runtime_error("Failed to open output: " + out_path);
    if (!out.empty()) fout.write(out.data(), static_cast<std::streamsize>(out.size()));
    if (!fout) throw std::runtime_error("Write error: " + out_path);
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2) {
            std::cerr << "Usage:\n"
                      << "  bpe_codec train <articles.l3> <vocab_size> <sample_mb> <bpe.bin>\n"
                      << "  bpe_codec encode <bpe.bin> <articles.l3> <tokens.u16>\n"
                      << "  bpe_codec decode <bpe.bin> <tokens.u16> <articles.l3>\n";
            return 1;
        }
        const std::string_view cmd = argv[1];
        if (cmd == "train" && argc == 6) {
            train_bpe(argv[2], static_cast<uint32_t>(std::stoul(argv[3])),
                      static_cast<uint64_t>(std::stoull(argv[4])), argv[5]);
        } else if (cmd == "encode" && argc == 5) {
            encode_bpe(argv[2], argv[3], argv[4]);
        } else if (cmd == "decode" && argc == 5) {
            decode_bpe(argv[2], argv[3], argv[4]);
        } else {
            throw std::runtime_error("Invalid arguments");
        }
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 2;
    }
}
