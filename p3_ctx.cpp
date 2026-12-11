#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#ifdef _WIN32
#define P3_API __declspec(dllexport)
#else
#define P3_API
#endif

namespace {

constexpr uint32_t GLOBAL_BITS = 24;
constexpr uint64_t GLOBAL_CAP = 1ULL << GLOBAL_BITS; // 16,777,216 tokens = 32 MB ring
constexpr uint64_t GLOBAL_MASK = GLOBAL_CAP - 1ULL;

constexpr uint32_t M4_BITS = 22; // 4M entries * 8B = 32 MB (stores pos + tag? just pos + ring check = 4M * 8B)
constexpr uint32_t M3_BITS = 22;
constexpr uint32_t M2_BITS = 21;

constexpr uint32_t O4_BITS = 20; // 1M buckets * 20B = 20 MB
constexpr uint32_t O3_BITS = 20; // 20 MB
constexpr uint32_t O2_BITS = 20; // 20 MB
constexpr uint32_t SK_BITS = 19; // 10 MB

inline uint64_t mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

#pragma pack(push, 1)
struct CtxBucket {
    uint32_t tag;
    uint16_t tok[4];
    uint16_t cnt[4];
};
#pragma pack(pop)

inline void update_bucket(CtxBucket& bk, uint32_t tag, uint16_t tok) {
    if (bk.tag != tag) {
        bk.tag = tag;
        bk.tok[0] = tok; bk.cnt[0] = 4;
        bk.tok[1] = bk.tok[2] = bk.tok[3] = 0;
        bk.cnt[1] = bk.cnt[2] = bk.cnt[3] = 0;
        return;
    }
    int empty_i = -1;
    int min_i = 0;
    for (int i = 0; i < 4; ++i) {
        if (bk.cnt[i] > 0 && bk.tok[i] == tok) {
            uint32_t nv = static_cast<uint32_t>(bk.cnt[i]) + 4u;
            if (nv >= 16384u) {
                for (int j = 0; j < 4; ++j) bk.cnt[j] = static_cast<uint16_t>((bk.cnt[j] + 1u) >> 1);
                nv = static_cast<uint32_t>(bk.cnt[i]) + 4u;
            }
            bk.cnt[i] = static_cast<uint16_t>(nv);
            return;
        }
        if (bk.cnt[i] == 0 && empty_i == -1) empty_i = i;
        if (bk.cnt[i] < bk.cnt[min_i]) min_i = i;
    }
    const int slot = (empty_i != -1) ? empty_i : min_i;
    bk.tok[slot] = tok;
    bk.cnt[slot] = 4;
}

struct O1Bucket {
    uint16_t tok[8] = {0};
    uint16_t cnt[8] = {0};

    void update(uint16_t t) {
        int empty_i = -1;
        int min_i = 0;
        for (int i = 0; i < 8; ++i) {
            if (cnt[i] > 0 && tok[i] == t) {
                uint32_t nv = static_cast<uint32_t>(cnt[i]) + 4u;
                if (nv >= 16384u) {
                    for (int j = 0; j < 8; ++j) cnt[j] = static_cast<uint16_t>((cnt[j] + 1u) >> 1);
                    nv = static_cast<uint32_t>(cnt[i]) + 4u;
                }
                cnt[i] = static_cast<uint16_t>(nv);
                return;
            }
            if (cnt[i] == 0 && empty_i == -1) empty_i = i;
            if (cnt[i] < cnt[min_i]) min_i = i;
        }
        const int slot = (empty_i != -1) ? empty_i : min_i;
        tok[slot] = t;
        cnt[slot] = 4;
    }
};

struct P3CtxState {
    uint32_t B = 64;
    uint32_t V = 16384;
    uint32_t max_cand = 8;
    uint64_t step = 0;

    std::vector<uint16_t> ring; // GLOBAL_CAP tokens
    std::vector<uint8_t> ring_valid; // GLOBAL_CAP valid flags (1 bit/byte)

    // Cross-stream match hash tables storing (pos_1based) = step * B + b + 1
    std::vector<uint64_t> m4_pos;
    std::vector<uint64_t> m3_pos;
    std::vector<uint64_t> m2_pos;

    // Multi-order PPM / Skip-1 hash tables
    std::vector<CtxBucket> o4;
    std::vector<CtxBucket> o3;
    std::vector<CtxBucket> o2;
    std::vector<CtxBucket> sk1;
    std::vector<O1Bucket> o1;

    // Per-stream state
    std::vector<uint16_t> p1, p2, p3, p4;
    std::vector<uint32_t> slen_seen;
    std::vector<uint64_t> active_pos; // 0-based ring index where next match token sits
    std::vector<uint16_t> active_len;
    std::vector<uint8_t> active_cross; // 1 if matched another stream

    // Per-stream in-article recency counts
    std::vector<uint32_t> art_id;
    std::vector<uint32_t> art_seen_gen; // B * V
    std::vector<uint16_t> art_seen_cnt; // B * V
    std::vector<uint16_t> art_top_toks; // B * 8 (last 8 content tokens repeated/recent in article)

    explicit P3CtxState(uint32_t B_, uint32_t V_, uint32_t max_cand_)
        : B(B_), V(V_), max_cand(max_cand_),
          ring(GLOBAL_CAP, 0),
          ring_valid(GLOBAL_CAP, 0),
          m4_pos(1ULL << M4_BITS, 0),
          m3_pos(1ULL << M3_BITS, 0),
          m2_pos(1ULL << M2_BITS, 0),
          o4(1ULL << O4_BITS),
          o3(1ULL << O3_BITS),
          o2(1ULL << O2_BITS),
          sk1(1ULL << SK_BITS),
          o1(V_),
          p1(B_, 1), p2(B_, 1), p3(B_, 1), p4(B_, 1),
          slen_seen(B_, 0),
          active_pos(B_, 0),
          active_len(B_, 0),
          active_cross(B_, 0),
          art_id(B_, 1),
          art_seen_gen(static_cast<size_t>(B_) * V_, 0),
          art_seen_cnt(static_cast<size_t>(B_) * V_, 0),
          art_top_toks(static_cast<size_t>(B_) * 8, 1) {
        for (auto& bk : o4) bk.tag = UINT32_MAX;
        for (auto& bk : o3) bk.tag = UINT32_MAX;
        for (auto& bk : o2) bk.tag = UINT32_MAX;
        for (auto& bk : sk1) bk.tag = UINT32_MAX;
    }

    inline uint64_t ctx4_hash(uint16_t a, uint16_t b, uint16_t c, uint16_t d) const {
        const uint64_t k = (static_cast<uint64_t>(a) << 48) |
                           (static_cast<uint64_t>(b) << 32) |
                           (static_cast<uint64_t>(c) << 16) |
                           static_cast<uint64_t>(d);
        return mix64(k ^ 0x9e3779b97f4a7c15ULL);
    }

    inline uint64_t ctx3_hash(uint16_t a, uint16_t b, uint16_t c) const {
        const uint64_t k = (static_cast<uint64_t>(a) << 32) |
                           (static_cast<uint64_t>(b) << 16) |
                           static_cast<uint64_t>(c);
        return mix64(k ^ 0x517cc1b727220a95ULL);
    }

    inline uint64_t ctx2_hash(uint16_t a, uint16_t b) const {
        const uint64_t k = (static_cast<uint64_t>(a) << 16) | static_cast<uint64_t>(b);
        return mix64(k ^ 0x243f6a8885a308d3ULL);
    }

    void predict_stream(uint32_t b,
                        int32_t* out_match_tok,
                        float* out_match_len_feat,
                        int32_t* out_cands,
                        float* out_cand_probs,
                        float* out_feats) const {
        // 1. Match prediction
        int32_t m_tok = 0;
        float m_feat = 0.0f;
        const uint16_t mlen = active_len[b];
        if (mlen >= 2) {
            const uint64_t mpos = active_pos[b];
            const uint64_t cur_end = step * static_cast<uint64_t>(B);
            if (mpos < cur_end && (cur_end - mpos) < (GLOBAL_CAP - 4ULL * B) && ring_valid[mpos & GLOBAL_MASK]) {
                m_tok = static_cast<int32_t>(ring[mpos & GLOBAL_MASK]);
                if (m_tok < static_cast<int32_t>(V)) {
                    m_feat = std::min(1.0f, static_cast<float>(mlen - 1) / 8.0f);
                } else {
                    m_tok = 0;
                }
            }
        }
        *out_match_tok = m_tok;
        *out_match_len_feat = m_feat;

        // 2. Collect PPM + Skip-1 + O1 + Match candidates
        uint16_t c_tok[32];
        float c_prob[32];
        int n_cand = 0;

        auto add_mass = [&](uint16_t tok, float w) {
            if (tok >= V || w <= 0.0f) return;
            for (int i = 0; i < n_cand; ++i) {
                if (c_tok[i] == tok) {
                    c_prob[i] += w;
                    return;
                }
            }
            if (n_cand < 32) {
                c_tok[n_cand] = tok;
                c_prob[n_cand] = w;
                ++n_cand;
            }
        };

        const uint16_t tp1 = p1[b], tp2 = p2[b], tp3 = p3[b], tp4 = p4[b];
        float o4_strength = 0.0f;

        auto add_bucket = [&](const CtxBucket& bk, uint32_t tag, float base_w, float& remain, bool record_o4) {
            if (bk.tag != tag) return;
            uint32_t tot = 0;
            for (int i = 0; i < 4; ++i) tot += bk.cnt[i];
            if (tot == 0) return;
            // PPM escape smoothing: conf = tot / (tot + 12.0)
            const float conf = static_cast<float>(tot) / (static_cast<float>(tot) + 12.0f);
            const float take = remain * base_w * conf;
            const float inv_tot = take / static_cast<float>(tot);
            for (int i = 0; i < 4; ++i) {
                if (bk.cnt[i] > 0) add_mass(bk.tok[i], static_cast<float>(bk.cnt[i]) * inv_tot);
            }
            remain -= take;
            if (record_o4) o4_strength = std::min(1.0f, static_cast<float>(tot) / 64.0f);
        };

        float remain = 1.0f;
        if (slen_seen[b] >= 4) {
            const uint64_t h4 = ctx4_hash(tp4, tp3, tp2, tp1);
            add_bucket(o4[h4 & ((1ULL << O4_BITS) - 1)], static_cast<uint32_t>(h4 >> 32), 0.72f, remain, true);
        }
        if (slen_seen[b] >= 3) {
            const uint64_t h3 = ctx3_hash(tp3, tp2, tp1);
            add_bucket(o3[h3 & ((1ULL << O3_BITS) - 1)], static_cast<uint32_t>(h3 >> 32), 0.62f, remain, false);
        }
        if (slen_seen[b] >= 2) {
            const uint64_t h2 = ctx2_hash(tp2, tp1);
            add_bucket(o2[h2 & ((1ULL << O2_BITS) - 1)], static_cast<uint32_t>(h2 >> 32), 0.55f, remain, false);
            const uint64_t hs = ctx2_hash(tp3, tp1) ^ 0xa5a5a5a5ULL;
            add_bucket(sk1[hs & ((1ULL << SK_BITS) - 1)], static_cast<uint32_t>(hs >> 32), 0.25f, remain, false);
        }
        if (slen_seen[b] >= 1 && tp1 < V) {
            const O1Bucket& bk1 = o1[tp1];
            uint32_t tot = 0;
            for (int i = 0; i < 8; ++i) tot += bk1.cnt[i];
            if (tot > 0) {
                const float conf = static_cast<float>(tot) / (static_cast<float>(tot) + 16.0f);
                const float take = remain * 0.65f * conf;
                const float inv_tot = take / static_cast<float>(tot);
                for (int i = 0; i < 8; ++i) {
                    if (bk1.cnt[i] > 0) add_mass(bk1.tok[i], static_cast<float>(bk1.cnt[i]) * inv_tot);
                }
                remain -= take;
            }
        }

        // In-article recency bonus on existing candidates + recent tokens
        const uint32_t gid = art_id[b];
        const size_t base_off = static_cast<size_t>(b) * V;
        float art_hit_any = 0.0f;
        for (int i = 0; i < n_cand; ++i) {
            const uint16_t tk = c_tok[i];
            if (art_seen_gen[base_off + tk] == gid) {
                const float boost = std::min(0.08f, 0.02f * static_cast<float>(art_seen_cnt[base_off + tk]));
                c_prob[i] += remain * boost;
                art_hit_any = 1.0f;
            }
        }

        // Sort top max_cand by c_prob descending
        int order[32];
        for (int i = 0; i < n_cand; ++i) order[i] = i;
        const int keep = std::min<int>(n_cand, static_cast<int>(max_cand));
        if (n_cand > 1) {
            std::partial_sort(order, order + keep, order + n_cand, [&](int a, int c) {
                return c_prob[a] > c_prob[c];
            });
        }

        float sum_p = 0.0f;
        float top1_p = 0.0f;
        float ent = 0.0f;
        for (int k = 0; k < static_cast<int>(max_cand); ++k) {
            if (k < keep) {
                const int idx = order[k];
                const float pr = c_prob[idx];
                out_cands[k] = static_cast<int32_t>(c_tok[idx]);
                out_cand_probs[k] = pr;
                sum_p += pr;
                if (k == 0) top1_p = pr;
                if (pr > 1e-6f) ent -= pr * std::log2(pr);
            } else {
                out_cands[k] = 0;
                out_cand_probs[k] = 0.0f;
            }
        }

        // 8 scalar features for OnlineAdaptiveMixer
        out_feats[0] = m_feat;                                                    // match len normalized [0..1]
        out_feats[1] = (m_tok > 0) ? 1.0f : 0.0f;                                 // has match
        out_feats[2] = (m_tok > 0 && active_cross[b]) ? 1.0f : 0.0f;              // match from sibling stream
        out_feats[3] = top1_p;                                                    // PPM top-1 prob
        out_feats[4] = sum_p;                                                     // PPM top-C captured mass
        out_feats[5] = std::min(1.0f, ent / 3.0f);                                // PPM candidate entropy
        out_feats[6] = o4_strength;                                               // O4 hit confidence
        out_feats[7] = art_hit_any;                                               // current article recency overlap
    }

    void update_step(const uint16_t* tok_step, const uint8_t* valid) {
        const uint64_t base_p = step * static_cast<uint64_t>(B);

        // Pass 1: write tokens to global ring FIRST so step's tokens are visible for cand < step * B -> cand + B <= step * B + b'
        for (uint32_t b = 0; b < B; ++b) {
            const uint64_t pos = base_p + b;
            const uint64_t ridx = pos & GLOBAL_MASK;
            if (!valid || valid[b]) {
                ring[ridx] = tok_step[b];
                ring_valid[ridx] = 1;
            } else {
                ring[ridx] = 0;
                ring_valid[ridx] = 0;
            }
        }

        // Pass 2: update active matches, global hash tables, PPM buckets, per-stream history
        for (uint32_t b = 0; b < B; ++b) {
            if (valid && !valid[b]) continue;

            const uint16_t tok = tok_step[b];
            const uint16_t tp1 = p1[b], tp2 = p2[b], tp3 = p3[b], tp4 = p4[b];
            const uint32_t seen = slen_seen[b];
            const uint64_t pos = base_p + b;

            // Update active match state against actual tok
            if (active_len[b] > 0) {
                const uint64_t mpos = active_pos[b];
                if (mpos < base_p && ring_valid[mpos & GLOBAL_MASK] && ring[mpos & GLOBAL_MASK] == tok) {
                    active_pos[b] = mpos + B;
                    if (active_len[b] < 65000) active_len[b]++;
                } else {
                    active_len[b] = 0;
                    active_cross[b] = 0;
                }
            }

            // Try to seed/extend match from global hash tables (strictly prior step: cand < base_p)
            auto try_seed = [&](uint64_t cand_1b, int min_len) -> bool {
                if (cand_1b == 0) return false;
                const uint64_t cand = cand_1b - 1ULL;
                if (cand >= base_p) return false;
                if ((pos - cand) >= (GLOBAL_CAP - 4ULL * B)) return false;
                if (cand < 3ULL * B) return false;
                // Verify exact tokens at cand, cand-B, cand-2B, cand-3B
                if (!ring_valid[cand & GLOBAL_MASK] || ring[cand & GLOBAL_MASK] != tok) return false;
                if (!ring_valid[(cand - B) & GLOBAL_MASK] || ring[(cand - B) & GLOBAL_MASK] != tp1) return false;
                if (min_len >= 3) {
                    if (!ring_valid[(cand - 2ULL * B) & GLOBAL_MASK] || ring[(cand - 2ULL * B) & GLOBAL_MASK] != tp2) return false;
                }
                if (min_len >= 4) {
                    if (!ring_valid[(cand - 3ULL * B) & GLOBAL_MASK] || ring[(cand - 3ULL * B) & GLOBAL_MASK] != tp3) return false;
                }
                // Next predicted token will be cand + B < base_p + B (already in ring!)
                if (!ring_valid[(cand + B) & GLOBAL_MASK]) return false;
                active_pos[b] = cand + B;
                active_len[b] = static_cast<uint16_t>(min_len);
                active_cross[b] = ((cand % B) != b) ? 1 : 0;
                return true;
            };

            const uint64_t hm4 = ctx4_hash(tp3, tp2, tp1, tok) & ((1ULL << M4_BITS) - 1);
            const uint64_t hm3 = ctx3_hash(tp2, tp1, tok) & ((1ULL << M3_BITS) - 1);
            const uint64_t hm2 = ctx2_hash(tp1, tok) & ((1ULL << M2_BITS) - 1);

            if (active_len[b] == 0) {
                bool matched = false;
                if (seen >= 3) matched = try_seed(m4_pos[hm4], 4);
                if (!matched && seen >= 2) matched = try_seed(m3_pos[hm3], 3);
                if (!matched && seen >= 1) matched = try_seed(m2_pos[hm2], 2);
            } else if (active_len[b] < 4 && seen >= 3) {
                try_seed(m4_pos[hm4], 4);
            }

            if (seen >= 3) m4_pos[hm4] = pos + 1ULL;
            if (seen >= 2) m3_pos[hm3] = pos + 1ULL;
            if (seen >= 1) m2_pos[hm2] = pos + 1ULL;

            // Update PPM tables (context -> tok)
            if (tok < V) {
                if (seen >= 4) {
                    const uint64_t h4 = ctx4_hash(tp4, tp3, tp2, tp1);
                    update_bucket(o4[h4 & ((1ULL << O4_BITS) - 1)], static_cast<uint32_t>(h4 >> 32), tok);
                }
                if (seen >= 3) {
                    const uint64_t h3 = ctx3_hash(tp3, tp2, tp1);
                    update_bucket(o3[h3 & ((1ULL << O3_BITS) - 1)], static_cast<uint32_t>(h3 >> 32), tok);
                }
                if (seen >= 2) {
                    const uint64_t h2 = ctx2_hash(tp2, tp1);
                    update_bucket(o2[h2 & ((1ULL << O2_BITS) - 1)], static_cast<uint32_t>(h2 >> 32), tok);
                    const uint64_t hs = ctx2_hash(tp3, tp1) ^ 0xa5a5a5a5ULL;
                    update_bucket(sk1[hs & ((1ULL << SK_BITS) - 1)], static_cast<uint32_t>(hs >> 32), tok);
                }
                if (seen >= 1 && tp1 < V) {
                    o1[tp1].update(tok);
                }

                // Article recency tracking (reset on tok == 1)
                if (tok == 1) {
                    art_id[b]++;
                    if (art_id[b] == 0) {
                        std::fill(art_seen_gen.begin() + static_cast<size_t>(b) * V,
                                  art_seen_gen.begin() + static_cast<size_t>(b + 1) * V, 0);
                        art_id[b] = 1;
                    }
                } else {
                    const size_t idx = static_cast<size_t>(b) * V + tok;
                    const uint32_t gid = art_id[b];
                    if (art_seen_gen[idx] != gid) {
                        art_seen_gen[idx] = gid;
                        art_seen_cnt[idx] = 1;
                    } else if (art_seen_cnt[idx] < 65000) {
                        art_seen_cnt[idx]++;
                    }
                }
            }

            p4[b] = tp3;
            p3[b] = tp2;
            p2[b] = tp1;
            p1[b] = tok;
            slen_seen[b] = seen + 1;
        }

        step++;
    }
};

} // namespace

extern "C" {

P3_API void* p3ctx_create(uint32_t B, uint32_t V, uint32_t max_cand) {
    return new P3CtxState(B, V, max_cand);
}

P3_API void p3ctx_destroy(void* handle) {
    delete static_cast<P3CtxState*>(handle);
}

P3_API void p3ctx_predict_step(
    void* handle,
    int32_t* out_match_tok,       // [B]
    float* out_match_len_feat,    // [B]
    int32_t* out_cands,           // [B, max_cand]
    float* out_cand_probs,        // [B, max_cand]
    float* out_feats              // [B, 8]
) {
    auto* st = static_cast<P3CtxState*>(handle);
    const uint32_t C = st->max_cand;
    for (uint32_t b = 0; b < st->B; ++b) {
        st->predict_stream(
            b,
            out_match_tok + b,
            out_match_len_feat + b,
            out_cands + static_cast<size_t>(b) * C,
            out_cand_probs + static_cast<size_t>(b) * C,
            out_feats + static_cast<size_t>(b) * 8
        );
    }
}

P3_API void p3ctx_update_step(void* handle, const uint16_t* tok_step, const uint8_t* valid) {
    static_cast<P3CtxState*>(handle)->update_step(tok_step, valid);
}

// Batched [B, cur_k] chunk prediction + causal update for fast encoding / evaluation
P3_API void p3ctx_step_chunk(
    void* handle,
    const uint16_t* toks_bk,      // [B, cur_k]
    const uint8_t* valid_bk,      // [B, cur_k] or nullptr
    uint32_t cur_k,
    int32_t* out_match_tok,       // [B, cur_k]
    float* out_match_len_feat,    // [B, cur_k]
    int32_t* out_cands,           // [B, cur_k, max_cand]
    float* out_cand_probs,        // [B, cur_k, max_cand]
    float* out_feats              // [B, cur_k, 8]
) {
    auto* st = static_cast<P3CtxState*>(handle);
    const uint32_t B = st->B;
    const uint32_t C = st->max_cand;
    std::vector<uint16_t> step_tok(B);
    std::vector<uint8_t> step_val(B, 1);

    for (uint32_t s = 0; s < cur_k; ++s) {
        for (uint32_t b = 0; b < B; ++b) {
            const size_t bk_idx = static_cast<size_t>(b) * cur_k + s;
            st->predict_stream(
                b,
                out_match_tok + bk_idx,
                out_match_len_feat + bk_idx,
                out_cands + bk_idx * C,
                out_cand_probs + bk_idx * C,
                out_feats + bk_idx * 8
            );
            step_tok[b] = toks_bk[bk_idx];
            if (valid_bk) step_val[b] = valid_bk[bk_idx];
        }
        st->update_step(step_tok.data(), valid_bk ? step_val.data() : nullptr);
    }
}

} // extern "C"
