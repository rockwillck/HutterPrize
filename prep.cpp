#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace {

constexpr uint8_t FLAG_USER = 1 << 0;
constexpr uint8_t FLAG_KNOWN_USER = 1 << 1;
constexpr uint8_t FLAG_MINOR = 1 << 2;
constexpr uint8_t FLAG_RESTR = 1 << 3;
constexpr uint8_t FLAG_COMMENT = 1 << 4;
constexpr uint8_t FLAG_EMPTY_TEXT = 1 << 5;
constexpr uint8_t FLAG_TRUNCATED = 1 << 6;

std::string read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("Failed to open input file: " + path);
    const std::streamsize sz = in.tellg();
    if (sz < 0) throw std::runtime_error("Failed to get size of: " + path);
    std::string buf(static_cast<size_t>(sz), '\0');
    in.seekg(0, std::ios::beg);
    if (sz > 0 && !in.read(buf.data(), sz)) {
        throw std::runtime_error("Failed to read file: " + path);
    }
    return buf;
}

void write_u64(std::ofstream& out, uint64_t v) {
    out.write(reinterpret_cast<const char*>(&v), sizeof(v));
}

uint32_t read_u32(const char* p) {
    uint32_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

uint64_t read_u64(const char* p) {
    uint64_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

void append_u32(std::string& out, uint32_t v) {
    const size_t n = out.size();
    out.resize(n + 4);
    std::memcpy(out.data() + n, &v, 4);
}

void append_unescaped(std::string& out, std::string_view sv, bool map_nl_to_02 = false) {
    const char* p = sv.data();
    const size_t n = sv.size();
    size_t i = 0;
    while (i < n) {
        if (map_nl_to_02 && p[i] == '\n') {
            out.push_back('\x02');
            ++i;
            continue;
        }
        if (p[i] == '&') {
            const size_t rem = n - i;
            if (rem >= 4 && std::memcmp(p + i, "&lt;", 4) == 0) { out.push_back('<'); i += 4; continue; }
            if (rem >= 4 && std::memcmp(p + i, "&gt;", 4) == 0) { out.push_back('>'); i += 4; continue; }
            if (rem >= 5 && std::memcmp(p + i, "&amp;", 5) == 0) { out.push_back('&'); i += 5; continue; }
            if (rem >= 6 && std::memcmp(p + i, "&quot;", 6) == 0) { out.push_back('"'); i += 6; continue; }
        }
        size_t j = i + 1;
        while (j < n && p[j] != '&' && !(map_nl_to_02 && p[j] == '\n')) ++j;
        out.append(p + i, j - i);
        i = j;
    }
}

void append_escaped(std::string& out, std::string_view sv, bool map_02_to_nl = false) {
    const char* p = sv.data();
    const size_t n = sv.size();
    size_t i = 0;
    while (i < n) {
        size_t j = i;
        while (j < n) {
            const unsigned char c = static_cast<unsigned char>(p[j]);
            if (c == '&' || c == '"' || c == '<' || c == '>') break;
            if (map_02_to_nl && c == '\x02') break;
            ++j;
        }
        if (j > i) out.append(p + i, j - i);
        if (j >= n) break;
        const char c = p[j];
        if (map_02_to_nl && c == '\x02') out.push_back('\n');
        else if (c == '&') out.append("&amp;");
        else if (c == '"') out.append("&quot;");
        else if (c == '<') out.append("&lt;");
        else if (c == '>') out.append("&gt;");
        i = j + 1;
    }
}

bool has_invalid_unescape_amp(std::string_view sv) {
    const char* p = sv.data();
    const size_t n = sv.size();
    size_t i = 0;
    while (i < n) {
        if (p[i] == '&') {
            const size_t rem = n - i;
            if (rem >= 4 && std::memcmp(p + i, "&lt;", 4) == 0) { i += 4; continue; }
            if (rem >= 4 && std::memcmp(p + i, "&gt;", 4) == 0) { i += 4; continue; }
            if (rem >= 5 && std::memcmp(p + i, "&amp;", 5) == 0) { i += 5; continue; }
            if (rem >= 6 && std::memcmp(p + i, "&quot;", 6) == 0) { i += 6; continue; }
            return true;
        }
        ++i;
    }
    return false;
}

inline void append_int64(std::string& out, int64_t v) {
    char buf[32];
    int idx = 0;
    uint64_t uv;
    if (v < 0) {
        out.push_back('-');
        uv = static_cast<uint64_t>(-v);
    } else {
        uv = static_cast<uint64_t>(v);
    }
    if (uv == 0) { out.push_back('0'); return; }
    while (uv > 0) {
        buf[idx++] = static_cast<char>('0' + (uv % 10));
        uv /= 10;
    }
    while (idx > 0) out.push_back(buf[--idx]);
}

inline int64_t parse_int64(std::string_view sv) {
    if (sv.empty()) throw std::runtime_error("Empty integer");
    size_t i = 0;
    bool neg = false;
    if (sv[0] == '-') { neg = true; i = 1; }
    uint64_t val = 0;
    for (; i < sv.size(); ++i) {
        const char c = sv[i];
        if (c < '0' || c > '9') throw std::runtime_error("Invalid digit");
        val = val * 10 + static_cast<uint64_t>(c - '0');
    }
    return neg ? -static_cast<int64_t>(val) : static_cast<int64_t>(val);
}

inline void append_varint_u64(std::string& out, uint64_t v) {
    while (v >= 0x80) {
        out.push_back(static_cast<char>((v & 0x7F) | 0x80));
        v >>= 7;
    }
    out.push_back(static_cast<char>(v));
}

inline uint64_t read_varint_u64(std::string_view sv, size_t& pos) {
    uint64_t v = 0;
    int shift = 0;
    while (true) {
        if (pos >= sv.size()) throw std::runtime_error("Truncated varint");
        const uint8_t b = static_cast<uint8_t>(sv[pos++]);
        v |= static_cast<uint64_t>(b & 0x7F) << shift;
        if ((b & 0x80) == 0) break;
        shift += 7;
        if (shift > 63) throw std::runtime_error("Overflow varint");
    }
    return v;
}

inline uint64_t zigzag_encode(int64_t v) {
    return (static_cast<uint64_t>(v) << 1) ^ static_cast<uint64_t>(v >> 63);
}

inline int64_t zigzag_decode(uint64_t v) {
    return static_cast<int64_t>((v >> 1) ^ (~(v & 1) + 1));
}

// Howard Hinnant civil date <-> days since 1970-01-01
inline int64_t days_from_civil(int64_t y, unsigned m, unsigned d) {
    y -= m <= 2;
    const int64_t era = (y >= 0 ? y : y - 399) / 400;
    const unsigned yoe = static_cast<unsigned>(y - era * 400);
    const unsigned doy = (153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + d - 1;
    const unsigned doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    return era * 146097 + static_cast<int64_t>(doe) - 719468;
}

inline void civil_from_days(int64_t z, int& y, unsigned& m, unsigned& d) {
    z += 719468;
    const int64_t era = (z >= 0 ? z : z - 146096) / 146097;
    const unsigned doe = static_cast<unsigned>(z - era * 146097);
    const unsigned yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    y = static_cast<int>(yoe) + static_cast<int>(era) * 400;
    const unsigned doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    const unsigned mp = (5 * doy + 2) / 153;
    d = doy - (153 * mp + 2) / 5 + 1;
    m = mp + (mp < 10 ? 3 : -9);
    y += (m <= 2);
}

inline uint32_t parse_iso_timestamp_u32(std::string_view ts) {
    auto d2 = [&](size_t off) -> unsigned {
        return static_cast<unsigned>((ts[off] - '0') * 10 + (ts[off + 1] - '0'));
    };
    const int y = static_cast<int>(d2(0)) * 100 + static_cast<int>(d2(2));
    const unsigned m = d2(5), d = d2(8), hh = d2(11), mm = d2(14), ss = d2(17);
    const int64_t days = days_from_civil(y, m, d);
    const int64_t sec = days * 86400 + hh * 3600 + mm * 60 + ss;
    if (sec < 0 || sec > UINT32_MAX) throw std::runtime_error("Timestamp out of uint32 range");
    return static_cast<uint32_t>(sec);
}

inline void format_iso_timestamp_u32(uint32_t sec, std::string& out) {
    const int64_t days = static_cast<int64_t>(sec) / 86400;
    const uint32_t rem = sec % 86400;
    const unsigned hh = rem / 3600;
    const unsigned mm = (rem % 3600) / 60;
    const unsigned ss = rem % 60;
    int y;
    unsigned m, d;
    civil_from_days(days, y, m, d);
    char buf[21];
    buf[0] = static_cast<char>('0' + (y / 1000) % 10);
    buf[1] = static_cast<char>('0' + (y / 100) % 10);
    buf[2] = static_cast<char>('0' + (y / 10) % 10);
    buf[3] = static_cast<char>('0' + y % 10);
    buf[4] = '-';
    buf[5] = static_cast<char>('0' + m / 10);
    buf[6] = static_cast<char>('0' + m % 10);
    buf[7] = '-';
    buf[8] = static_cast<char>('0' + d / 10);
    buf[9] = static_cast<char>('0' + d % 10);
    buf[10] = 'T';
    buf[11] = static_cast<char>('0' + hh / 10);
    buf[12] = static_cast<char>('0' + hh % 10);
    buf[13] = ':';
    buf[14] = static_cast<char>('0' + mm / 10);
    buf[15] = static_cast<char>('0' + mm % 10);
    buf[16] = ':';
    buf[17] = static_cast<char>('0' + ss / 10);
    buf[18] = static_cast<char>('0' + ss % 10);
    buf[19] = 'Z';
    out.append(buf, 20);
}

struct ParsedPage {
    std::string_view title;
    int64_t pid = 0;
    std::string_view pid_sv;
    bool has_restr = false;
    std::string_view restr;
    std::string_view revid;
    std::string_view timestamp;
    bool has_user = false;
    std::string_view username;
    std::string_view uid;
    std::string_view ip;
    bool minor = false;
    bool has_comment = false;
    std::string_view comment;
    bool empty_text = false;
    bool truncated = false;
    std::string_view body;
};

bool try_parse_page(std::string_view data, size_t& pos, ParsedPage& page) {
    const size_t start = pos;
    auto expect = [&](std::string_view lit) -> bool {
        if (pos + lit.size() > data.size()) return false;
        if (std::memcmp(data.data() + pos, lit.data(), lit.size()) != 0) return false;
        pos += lit.size();
        return true;
    };
    auto take_until = [&](std::string_view delim, std::string_view& out_sv) -> bool {
        const size_t found = data.find(delim, pos);
        if (found == std::string_view::npos) return false;
        out_sv = data.substr(pos, found - pos);
        pos = found + delim.size();
        return true;
    };

    if (!expect("  <page>\n    <title>")) { pos = start; return false; }
    if (!take_until("</title>\n", page.title)) { pos = start; return false; }

    if (!expect("    <id>")) { pos = start; return false; }
    if (!take_until("</id>\n", page.pid_sv)) { pos = start; return false; }
    page.pid = parse_int64(page.pid_sv);

    page.has_restr = false;
    if (expect("    <restrictions>")) {
        page.has_restr = true;
        if (!take_until("</restrictions>\n", page.restr)) { pos = start; return false; }
    }

    if (!expect("    <revision>\n      <id>")) { pos = start; return false; }
    if (!take_until("</id>\n", page.revid)) { pos = start; return false; }

    if (!expect("      <timestamp>")) { pos = start; return false; }
    if (pos + 20 > data.size()) { pos = start; return false; }
    page.timestamp = data.substr(pos, 20);
    if (page.timestamp[10] != 'T' || page.timestamp[19] != 'Z') { pos = start; return false; }
    pos += 20;
    if (!expect("</timestamp>\n      <contributor>\n")) { pos = start; return false; }

    if (expect("        <username>")) {
        page.has_user = true;
        if (!take_until("</username>\n        <id>", page.username)) { pos = start; return false; }
        if (!take_until("</id>\n", page.uid)) { pos = start; return false; }
    } else if (expect("        <ip>")) {
        page.has_user = false;
        if (!take_until("</ip>\n", page.ip)) { pos = start; return false; }
    } else {
        pos = start;
        return false;
    }

    if (!expect("      </contributor>\n")) { pos = start; return false; }
    page.minor = expect("      <minor />\n");

    page.has_comment = false;
    if (expect("      <comment>")) {
        page.has_comment = true;
        if (!take_until("</comment>\n", page.comment)) { pos = start; return false; }
    }

    if (!expect("      <text xml:space=\"preserve\"")) { pos = start; return false; }

    if (expect(" />\n    </revision>\n  </page>\n")) {
        page.empty_text = true;
        page.truncated = false;
        page.body = {};
        return true;
    }

    if (!expect(">")) { pos = start; return false; }
    page.empty_text = false;

    static constexpr std::string_view kPageEnd = "</text>\n    </revision>\n  </page>\n";
    const size_t body_end = data.find(kPageEnd, pos);
    if (body_end == std::string_view::npos) {
        page.truncated = true;
        page.body = data.substr(pos);
        pos = data.size();
    } else {
        page.truncated = false;
        page.body = data.substr(pos, body_end - pos);
        pos = body_end + kPageEnd.size();
    }
    return true;
}

// ============================================================================
// Level 3 Article Body Structural Transforms (Self-title + 21 Wikitext Tokens)
// ============================================================================

struct WikiTok {
    uint8_t byte;
    std::string_view lit;
};

// Strictly excludes 0x09 (\t) and 0x0A (\n), and 0x01..0x05, 0x1D..0x1F, 0x7F
constexpr WikiTok kWikiTokens[] = {
    {0x06, "#REDIRECT [["},
    {0x07, "[[Category:"},
    {0x08, "[[Image:"},
    {0x1C, "[[Wikipedia:"},
    {0x0B, "http://www."},
    {0x0C, "http://"},
    {0x0D, "'''"},
    {0x0E, "''"},
    {0x0F, "[["},
    {0x1A, "]]\n[["},
    {0x10, "]]"},
    {0x11, "{{"},
    {0x12, "}}"},
    {0x13, "==="},
    {0x14, "=="},
    {0x15, "<ref>"},
    {0x16, "</ref>"},
    {0x17, "<br />"},
    {0x18, "<br>"},
    {0x19, " | "},
    {0x1B, "\n* [["},
};

inline std::string make_lower_first(std::string_view title) {
    std::string s(title);
    if (!s.empty() && s[0] >= 'A' && s[0] <= 'Z') {
        s[0] = static_cast<char>(s[0] - 'A' + 'a');
    }
    return s;
}

void encode_body_l3(std::string_view title, std::string_view body, std::string& out) {
    // Pass 1: self-title replacement into scratch
    std::string pass1;
    std::string_view src = body;
    if (title.size() >= 4) {
        const std::string ltitle = make_lower_first(title);
        const bool has_lower = (ltitle != title);
        const char c0 = title[0];
        const char lc0 = ltitle[0];
        const size_t tlen = title.size();
        const char* p = body.data();
        const size_t n = body.size();
        pass1.reserve(n);
        size_t i = 0;
        while (i < n) {
            if (i + tlen <= n) {
                if (p[i] == c0 && std::memcmp(p + i, title.data(), tlen) == 0) {
                    pass1.push_back('\x04');
                    i += tlen;
                    continue;
                }
                if (has_lower && p[i] == lc0 && std::memcmp(p + i, ltitle.data(), tlen) == 0) {
                    pass1.push_back('\x05');
                    i += tlen;
                    continue;
                }
            }
            pass1.push_back(p[i++]);
        }
        src = pass1;
    }

    // Pass 2: 21 fixed wikitext tokens (longest-match first on overlapping prefixes)
    const char* p = src.data();
    const size_t n = src.size();
    size_t i = 0;
    while (i < n) {
        const size_t rem = n - i;
        const char c = p[i];
        if (c == '[' && rem >= 2) {
            if (p[i + 1] == '[') {
                if (rem >= 11 && std::memcmp(p + i, "[[Category:", 11) == 0) { out.push_back('\x07'); i += 11; continue; }
                if (rem >= 8 && std::memcmp(p + i, "[[Image:", 8) == 0) { out.push_back('\x08'); i += 8; continue; }
                if (rem >= 12 && std::memcmp(p + i, "[[Wikipedia:", 12) == 0) { out.push_back('\x1c'); i += 12; continue; }
                out.push_back('\x0f'); i += 2; continue;
            }
        } else if (c == ']' && rem >= 2 && p[i + 1] == ']') {
            if (rem >= 5 && std::memcmp(p + i, "]]\n[[", 5) == 0) { out.push_back('\x1a'); i += 5; continue; }
            out.push_back('\x10'); i += 2; continue;
        } else if (c == '\'' && rem >= 2 && p[i + 1] == '\'') {
            if (rem >= 3 && p[i + 2] == '\'') { out.push_back('\x0d'); i += 3; continue; }
            out.push_back('\x0e'); i += 2; continue;
        } else if (c == '{' && rem >= 2 && p[i + 1] == '{') {
            out.push_back('\x11'); i += 2; continue;
        } else if (c == '}' && rem >= 2 && p[i + 1] == '}') {
            out.push_back('\x12'); i += 2; continue;
        } else if (c == '=' && rem >= 2 && p[i + 1] == '=') {
            if (rem >= 3 && p[i + 2] == '=') { out.push_back('\x13'); i += 3; continue; }
            out.push_back('\x14'); i += 2; continue;
        } else if (c == 'h' && rem >= 7 && std::memcmp(p + i, "http://", 7) == 0) {
            if (rem >= 11 && std::memcmp(p + i + 7, "www.", 4) == 0) { out.push_back('\x0b'); i += 11; continue; }
            out.push_back('\x0c'); i += 7; continue;
        } else if (c == '<' && rem >= 4) {
            if (rem >= 5 && std::memcmp(p + i, "<ref>", 5) == 0) { out.push_back('\x15'); i += 5; continue; }
            if (rem >= 6 && std::memcmp(p + i, "</ref>", 6) == 0) { out.push_back('\x16'); i += 6; continue; }
            if (rem >= 6 && std::memcmp(p + i, "<br />", 6) == 0) { out.push_back('\x17'); i += 6; continue; }
            if (std::memcmp(p + i, "<br>", 4) == 0) { out.push_back('\x18'); i += 4; continue; }
        } else if (c == ' ' && rem >= 3 && p[i + 1] == '|' && p[i + 2] == ' ') {
            out.push_back('\x19'); i += 3; continue;
        } else if (c == '\n' && rem >= 5 && std::memcmp(p + i, "\n* [[", 5) == 0) {
            out.push_back('\x1b'); i += 5; continue;
        } else if (c == '#' && rem >= 12 && std::memcmp(p + i, "#REDIRECT [[", 12) == 0) {
            out.push_back('\x06'); i += 12; continue;
        }
        out.push_back(c);
        ++i;
    }
}

void decode_body_l3(std::string_view title, std::string_view body, std::string& out_buf) {
    // Expand wikitext tokens first, then \x04/\x05
    std::array<std::string_view, 256> tok_map{};
    for (const auto& t : kWikiTokens) tok_map[t.byte] = t.lit;
    const std::string ltitle = make_lower_first(title);

    const char* p = body.data();
    const size_t n = body.size();
    for (size_t i = 0; i < n; ++i) {
        const uint8_t b = static_cast<uint8_t>(p[i]);
        if (b == 0x04) {
            out_buf.append(title);
        } else if (b == 0x05) {
            out_buf.append(ltitle);
        } else if (!tok_map[b].empty()) {
            out_buf.append(tok_map[b]);
        } else {
            out_buf.push_back(p[i]);
        }
    }
}

// ============================================================================
// Semantic Article Reordering (Level 2+)
// ============================================================================

inline std::string to_lower_ascii(std::string_view sv) {
    std::string res;
    res.reserve(sv.size());
    for (unsigned char c : sv) {
        if (c >= 'A' && c <= 'Z') res.push_back(static_cast<char>(c - 'A' + 'a'));
        else res.push_back(static_cast<char>(c));
    }
    return res;
}

inline std::string_view trim_ascii_ws(std::string_view sv) {
    while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r')) sv.remove_prefix(1);
    while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r')) sv.remove_suffix(1);
    return sv;
}

std::string extract_first_template(std::string_view body) {
    size_t pos = 0;
    while (true) {
        const size_t p = body.find("{{", pos);
        if (p == std::string_view::npos) return {};
        if (p + 2 < body.size() && body[p + 2] == '{') { pos = p + 3; continue; } // skip {{{param}}}
        const size_t e = body.find_first_of("|}\n", p + 2);
        if (e == std::string_view::npos) return {};
        std::string_view name = trim_ascii_ws(body.substr(p + 2, e - (p + 2)));
        if (!name.empty() && name.size() <= 80) {
            return to_lower_ascii(name);
        }
        pos = p + 2;
    }
}

void extract_categories(std::string_view body, std::vector<std::string>& cats) {
    cats.clear();
    size_t pos = 0;
    while (pos + 12 <= body.size()) {
        const size_t p = body.find("[[", pos);
        if (p == std::string_view::npos) break;
        if (p + 11 <= body.size()) {
            const std::string_view prefix = body.substr(p + 2, 9);
            // Case-insensitive "category:"
            static constexpr char kCat[] = "category:";
            bool match = true;
            for (int k = 0; k < 9; ++k) {
                char c = prefix[k];
                if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
                if (c != kCat[k]) { match = false; break; }
            }
            if (match) {
                const size_t e = body.find_first_of("|]\n", p + 11);
                if (e != std::string_view::npos && e > p + 11) {
                    std::string_view cname = trim_ascii_ws(body.substr(p + 11, e - (p + 11)));
                    if (!cname.empty() && cname.size() <= 120) {
                        cats.push_back(to_lower_ascii(cname));
                    }
                }
            }
        }
        pos = p + 2;
    }
}

bool try_parse_redirect_target(std::string_view body, std::string& out_target) {
    if (body.size() < 12) return false;
    static constexpr char kRedir[] = "#redirect";
    for (int k = 0; k < 9; ++k) {
        char c = body[k];
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        if (c != kRedir[k]) return false;
    }
    const size_t br = body.find("[[", 9);
    if (br == std::string_view::npos || br > 32) return false;
    const size_t end = body.find_first_of("#|\n]", br + 2);
    if (end == std::string_view::npos) return false;
    out_target = to_lower_ascii(trim_ascii_ws(body.substr(br + 2, end - (br + 2))));
    return true;
}

void extract_links(std::string_view body, std::vector<std::string>& links, size_t max_links = 12) {
    links.clear();
    size_t pos = 0;
    while (links.size() < max_links && pos + 4 <= body.size()) {
        const size_t p = body.find("[[", pos);
        if (p == std::string_view::npos) break;
        const size_t e = body.find_first_of("#|\n]", p + 2);
        if (e != std::string_view::npos && e > p + 2) {
            std::string_view target = trim_ascii_ws(body.substr(p + 2, e - (p + 2)));
            if (target.size() >= 2 && target.size() <= 80) {
                const size_t colon = target.find(':');
                bool skip = false;
                if (colon != std::string_view::npos) {
                    if (colon == 2 || target.starts_with("Category:") || target.starts_with("category:") ||
                        target.starts_with("Image:") || target.starts_with("image:") ||
                        target.starts_with("Wikipedia:") || target.starts_with("wikipedia:")) {
                        skip = true;
                    }
                }
                if (!skip) links.push_back(to_lower_ascii(target));
            }
        }
        pos = p + 2;
    }
}

std::vector<uint32_t> compute_semantic_permutation(
    const std::vector<std::string>& titles,
    const std::vector<std::string>& bodies,
    bool use_links
) {
    const size_t N = titles.size();
    struct Key {
        uint8_t bucket;
        std::string k1;
        std::string k2;
        std::string k3;
        uint32_t orig_idx;
    };

    // Pass 1: document frequency of categories (and outgoing links if use_links) among main articles
    std::unordered_map<std::string, uint32_t> cat_df;
    cat_df.reserve(100000);
    std::unordered_map<std::string, uint32_t> link_df;
    if (use_links) link_df.reserve(250000);
    std::vector<std::string> cats;
    std::vector<std::string> links;
    std::vector<std::vector<std::string>> page_cats(N);
    std::vector<std::vector<std::string>> page_links(use_links ? N : 0);

    static constexpr std::string_view kOtherNS[] = {
        "Wikipedia:", "ISO 3166-1:", "ISO 3166-2:", "WP:", "Template:",
        "Category:", "Portal:", "Help:", "MediaWiki:"
    };

    for (size_t i = 0; i < N; ++i) {
        std::string redir;
        if (try_parse_redirect_target(bodies[i], redir)) continue;
        const std::string_view t = titles[i];
        if (t.starts_with("Image:")) continue;
        bool other_ns = false;
        for (auto ns : kOtherNS) {
            if (t.starts_with(ns)) { other_ns = true; break; }
        }
        if (other_ns) continue;
        extract_categories(bodies[i], cats);
        if (!cats.empty()) {
            std::sort(cats.begin(), cats.end());
            cats.erase(std::unique(cats.begin(), cats.end()), cats.end());
            for (const auto& c : cats) cat_df[c]++;
            page_cats[i] = cats;
        }
        if (use_links) {
            extract_links(bodies[i], links, 12);
            if (!links.empty()) {
                std::sort(links.begin(), links.end());
                links.erase(std::unique(links.begin(), links.end()), links.end());
                for (const auto& l : links) link_df[l]++;
                page_links[i] = links;
            }
        }
    }

    // Pass 2: build sort keys
    std::vector<Key> keys(N);
    for (size_t i = 0; i < N; ++i) {
        Key& k = keys[i];
        k.orig_idx = static_cast<uint32_t>(i);
        k.k3 = to_lower_ascii(titles[i]);

        std::string redir;
        if (try_parse_redirect_target(bodies[i], redir)) {
            k.bucket = 0;
            k.k1 = std::move(redir);
            continue;
        }
        const std::string_view t = titles[i];
        if (t.starts_with("Image:")) {
            k.bucket = 1;
            k.k1 = extract_first_template(bodies[i]);
            continue;
        }
        bool matched_ns = false;
        for (auto ns : kOtherNS) {
            if (t.starts_with(ns)) {
                k.bucket = 2;
                k.k1 = to_lower_ascii(ns);
                matched_ns = true;
                break;
            }
        }
        if (matched_ns) continue;

        k.bucket = 3;
        const auto& pc = page_cats[i];
        std::string best_cat;
        uint32_t best_cat_df = 0;
        if (!pc.empty()) {
            best_cat = pc[0];
            best_cat_df = cat_df[best_cat];
            bool found_ge4 = (best_cat_df >= 4);
            for (size_t c = 1; c < pc.size(); ++c) {
                const uint32_t df = cat_df[pc[c]];
                if (df >= 4) {
                    if (!found_ge4 || df < best_cat_df || (df == best_cat_df && pc[c] < best_cat)) {
                        found_ge4 = true;
                        best_cat = pc[c];
                        best_cat_df = df;
                    }
                } else if (!found_ge4) {
                    if (df > best_cat_df || (df == best_cat_df && pc[c] < best_cat)) {
                        best_cat = pc[c];
                        best_cat_df = df;
                    }
                }
            }
        }

        std::string best_lnk;
        if (use_links && !page_links[i].empty()) {
            const auto& pl = page_links[i];
            uint32_t best_ldf = UINT32_MAX;
            bool found_band = false;
            for (const auto& l : pl) {
                const uint32_t df = link_df[l];
                if (df >= 4 && df <= 400) {
                    if (!found_band || df < best_ldf || (df == best_ldf && l < best_lnk)) {
                        found_band = true;
                        best_ldf = df;
                        best_lnk = l;
                    }
                } else if (!found_band && df >= 2) {
                    if (df < best_ldf || (df == best_ldf && l < best_lnk)) {
                        best_ldf = df;
                        best_lnk = l;
                    }
                }
            }
        }

        if (!best_cat.empty() && (!use_links || best_cat_df <= 500 || best_lnk.empty())) {
            k.k1 = best_cat;
            if (use_links && best_cat_df > 50 && !best_lnk.empty()) {
                k.k2 = "~lnk:" + best_lnk;
            } else if (pc.size() >= 2) {
                k.k2 = (pc[0] == k.k1) ? pc[1] : pc[0];
            } else {
                k.k2 = extract_first_template(bodies[i]);
            }
        } else if (!best_lnk.empty()) {
            k.k1 = "~lnk:" + best_lnk;
            k.k2 = !best_cat.empty() ? best_cat : extract_first_template(bodies[i]);
        } else {
            std::string tpl = extract_first_template(bodies[i]);
            if (!tpl.empty()) k.k1 = "~tpl:" + tpl;
            else k.k1 = "~none";
        }
    }

    std::sort(keys.begin(), keys.end(), [](const Key& a, const Key& b) {
        if (a.bucket != b.bucket) return a.bucket < b.bucket;
        if (a.k1 != b.k1) return a.k1 < b.k1;
        if (a.k2 != b.k2) return a.k2 < b.k2;
        if (a.k3 != b.k3) return a.k3 < b.k3;
        return a.orig_idx < b.orig_idx;
    });

    std::vector<uint32_t> perm(N);
    for (size_t k = 0; k < N; ++k) perm[k] = keys[k].orig_idx;
    return perm;
}

// ============================================================================
// Level 4: Dynamic Word Replacement Transform (WRT)
// ============================================================================

enum class WordCase : uint8_t { Lower = 0, Title = 1, Upper = 2, Mixed = 3 };

inline bool is_ascii_alpha(unsigned char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}

inline WordCase classify_alpha_run(const char* p, size_t len, std::string& lower_out) {
    if (len < 2 || len > 24) return WordCase::Mixed;
    bool all_lower = true;
    bool all_upper = true;
    bool rest_lower = true;
    lower_out.resize(len);
    for (size_t i = 0; i < len; ++i) {
        const unsigned char c = static_cast<unsigned char>(p[i]);
        if (c >= 'a' && c <= 'z') {
            all_upper = false;
            lower_out[i] = static_cast<char>(c);
        } else {
            all_lower = false;
            if (i > 0) rest_lower = false;
            lower_out[i] = static_cast<char>(c - 'A' + 'a');
        }
    }
    if (all_lower) return WordCase::Lower;
    if (all_upper) return WordCase::Upper;
    if (rest_lower) return WordCase::Title; // len >= 2 and first char was upper
    return WordCase::Mixed;
}

inline void append_wrt_code(std::string& out, uint32_t idx, uint32_t n1, uint32_t n2) {
    if (idx < n1) {
        out.push_back(static_cast<char>(0x80 + idx));
    } else if (idx < n1 + n2) {
        const uint32_t r = idx - n1;
        out.push_back(static_cast<char>(0xC0 + (r >> 7)));
        out.push_back(static_cast<char>(0x80 + (r & 0x7F)));
    } else {
        const uint32_t r = idx - n1 - n2;
        out.push_back(static_cast<char>(0xF0 + (r >> 14)));
        out.push_back(static_cast<char>(0x80 + ((r >> 7) & 0x7F)));
        out.push_back(static_cast<char>(0x80 + (r & 0x7F)));
    }
}

void wrt_encode(std::string_view src, std::string& dict_stream, std::string& out_stream) {
    // 1. Collect candidate word frequencies
    std::unordered_map<std::string, uint64_t> freq;
    freq.reserve(300000);
    std::string scratch;
    const char* p = src.data();
    const size_t n = src.size();

    for (size_t i = 0; i < n;) {
        if (!is_ascii_alpha(static_cast<unsigned char>(p[i]))) {
            ++i;
            continue;
        }
        size_t j = i + 1;
        while (j < n && is_ascii_alpha(static_cast<unsigned char>(p[j]))) ++j;
        if (classify_alpha_run(p + i, j - i, scratch) != WordCase::Mixed) {
            freq[scratch]++;
        }
        i = j;
    }

    // 2. Score and select top words
    struct WEntry {
        std::string word;
        double score;
    };
    const uint64_t min_cnt = std::max<uint64_t>(6, n / 60000000ULL);
    std::vector<WEntry> cands;
    cands.reserve(freq.size());
    for (auto& kv : freq) {
        if (kv.second >= min_cnt) {
            const double gain = static_cast<double>(kv.second) * (static_cast<double>(kv.first.size()) - 1.5);
            if (gain > 20.0) {
                cands.push_back({kv.first, gain});
            }
        }
    }
    const size_t max_words = 64 + 6144 + 32768;
    if (cands.size() > max_words) {
        std::partial_sort(cands.begin(), cands.begin() + max_words, cands.end(),
                          [](const WEntry& a, const WEntry& b) { return a.score > b.score; });
        cands.resize(max_words);
    } else {
        std::sort(cands.begin(), cands.end(),
                  [](const WEntry& a, const WEntry& b) { return a.score > b.score; });
    }

    const uint32_t n1 = static_cast<uint32_t>(std::min<size_t>(64, cands.size()));
    const uint32_t n2 = static_cast<uint32_t>(std::min<size_t>(6144, cands.size() - n1));
    const uint32_t n3 = static_cast<uint32_t>(std::min<size_t>(32768, cands.size() - n1 - n2));

    auto sort_tier = [&](size_t off, size_t len) {
        std::sort(cands.begin() + off, cands.begin() + off + len,
                  [](const WEntry& a, const WEntry& b) { return a.word < b.word; });
    };
    sort_tier(0, n1);
    sort_tier(n1, n2);
    sort_tier(n1 + n2, n3);

    // Serialize dictionary with front-coding
    dict_stream.clear();
    append_u32(dict_stream, n1);
    append_u32(dict_stream, n2);
    append_u32(dict_stream, n3);

    std::unordered_map<std::string, uint32_t> word_to_id;
    word_to_id.reserve(cands.size() * 2 + 16);
    std::string prev_w;
    for (uint32_t idx = 0; idx < n1 + n2 + n3; ++idx) {
        if (idx == 0 || idx == n1 || idx == n1 + n2) prev_w.clear();
        const std::string& w = cands[idx].word;
        word_to_id.emplace(w, idx);
        size_t lcp = 0;
        const size_t lim = std::min<size_t>({255, prev_w.size(), w.size()});
        while (lcp < lim && prev_w[lcp] == w[lcp]) ++lcp;
        dict_stream.push_back(static_cast<char>(static_cast<uint8_t>(lcp)));
        dict_stream.append(w.data() + lcp, w.size() - lcp);
        dict_stream.push_back('\n');
        prev_w = w;
    }

    // 3. Encode stream with shared helper for current token and implicit-space lookahead
    auto lookup_token = [&](size_t start, size_t& end_out, uint32_t& id_out, WordCase& wc_out) -> bool {
        if (start >= n || !is_ascii_alpha(static_cast<unsigned char>(p[start]))) return false;
        size_t j = start + 1;
        while (j < n && is_ascii_alpha(static_cast<unsigned char>(p[j]))) ++j;
        end_out = j;
        wc_out = classify_alpha_run(p + start, j - start, scratch);
        if (wc_out == WordCase::Mixed) return false;
        auto it = word_to_id.find(scratch);
        if (it == word_to_id.end()) return false;
        id_out = it->second;
        return true;
    };

    out_stream.clear();
    out_stream.reserve(n / 2 + n / 8);

    for (size_t i = 0; i < n;) {
        const unsigned char uc = static_cast<unsigned char>(p[i]);
        if (is_ascii_alpha(uc)) {
            size_t j = 0;
            uint32_t id = 0;
            WordCase wc = WordCase::Mixed;
            if (lookup_token(i, j, id, wc)) {
                if (wc == WordCase::Title) out_stream.push_back('\x7f');
                else if (wc == WordCase::Upper) out_stream.push_back('\x03');
                append_wrt_code(out_stream, id, n1, n2);

                // Implicit space suppression if followed by ' ' + another dictionary word
                if (j + 1 < n && p[j] == ' ') {
                    size_t j2 = 0;
                    uint32_t id2 = 0;
                    WordCase wc2 = WordCase::Mixed;
                    if (lookup_token(j + 1, j2, id2, wc2)) {
                        i = j + 1;
                        continue;
                    }
                }
                i = j;
            } else {
                out_stream.append(p + i, j - i);
                i = j;
            }
        } else if (uc >= 0x80) {
            size_t run = 1;
            while (run < 3 && i + run < n && static_cast<unsigned char>(p[i + run]) >= 0x80) ++run;
            if (run == 3) out_stream.push_back('\x1f');
            else if (run == 2) out_stream.push_back('\x1d');
            else out_stream.push_back('\x1e');
            out_stream.append(p + i, run);
            i += run;
        } else {
            out_stream.push_back(p[i++]);
        }
    }
}

std::string wrt_decode(std::string_view dict_stream, std::string_view in_stream) {
    if (dict_stream.size() < 12) throw std::runtime_error("Corrupt WRT dict");
    const uint32_t n1 = read_u32(dict_stream.data());
    const uint32_t n2 = read_u32(dict_stream.data() + 4);
    const uint32_t n3 = read_u32(dict_stream.data() + 8);
    const uint32_t total = n1 + n2 + n3;

    std::vector<std::string> words;
    words.reserve(total);
    size_t dp = 12;
    std::string prev_w;
    for (uint32_t idx = 0; idx < total; ++idx) {
        if (idx == 0 || idx == n1 || idx == n1 + n2) prev_w.clear();
        if (dp >= dict_stream.size()) throw std::runtime_error("Truncated WRT dict");
        const uint8_t lcp = static_cast<uint8_t>(dict_stream[dp++]);
        const size_t nl = dict_stream.find('\n', dp);
        if (nl == std::string_view::npos || lcp > prev_w.size()) throw std::runtime_error("Corrupt WRT entry");
        std::string w = prev_w.substr(0, lcp);
        w.append(dict_stream.substr(dp, nl - dp));
        dp = nl + 1;
        prev_w = w;
        words.push_back(std::move(w));
    }

    std::string out;
    out.reserve(in_stream.size() * 2);
    const char* p = in_stream.data();
    const size_t n = in_stream.size();
    bool prev_was_wrt = false;

    for (size_t i = 0; i < n;) {
        const uint8_t b = static_cast<uint8_t>(p[i]);
        if (b == 0x1e || b == 0x1d || b == 0x1f) {
            const size_t cnt = (b == 0x1e) ? 1 : ((b == 0x1d) ? 2 : 3);
            ++i;
            if (i + cnt > n) throw std::runtime_error("Truncated WRT high-byte escape");
            out.append(p + i, cnt);
            i += cnt;
            prev_was_wrt = false;
        } else if (b == 0x7f || b == 0x03 || b >= 0x80) {
            if (prev_was_wrt) out.push_back(' ');
            WordCase wc = WordCase::Lower;
            if (b == 0x7f) { wc = WordCase::Title; ++i; }
            else if (b == 0x03) { wc = WordCase::Upper; ++i; }
            if (i >= n) throw std::runtime_error("Truncated WRT codeword");
            const uint8_t c0 = static_cast<uint8_t>(p[i++]);
            uint32_t idx = 0;
            if (c0 < 0x80) {
                throw std::runtime_error("Invalid WRT codeword byte 0");
            } else if (c0 < 0xC0) {
                idx = c0 - 0x80;
            } else if (c0 < 0xF0) {
                if (i >= n) throw std::runtime_error("Truncated 2B WRT codeword");
                const uint8_t c1 = static_cast<uint8_t>(p[i++]);
                idx = n1 + ((static_cast<uint32_t>(c0 - 0xC0) << 7) | (c1 & 0x7F));
            } else {
                if (i + 1 >= n) throw std::runtime_error("Truncated 3B WRT codeword");
                const uint8_t c1 = static_cast<uint8_t>(p[i++]);
                const uint8_t c2 = static_cast<uint8_t>(p[i++]);
                idx = n1 + n2 + ((static_cast<uint32_t>(c0 - 0xF0) << 14) |
                                 (static_cast<uint32_t>(c1 & 0x7F) << 7) |
                                 (c2 & 0x7F));
            }
            if (idx >= words.size()) throw std::runtime_error("WRT codeword out of range");
            const std::string& w = words[idx];
            if (wc == WordCase::Lower) {
                out.append(w);
            } else if (wc == WordCase::Title) {
                out.push_back(static_cast<char>(w[0] - 'a' + 'A'));
                out.append(w.data() + 1, w.size() - 1);
            } else {
                for (char ch : w) out.push_back(static_cast<char>(ch - 'a' + 'A'));
            }
            prev_was_wrt = true;
        } else {
            out.push_back(p[i++]);
            prev_was_wrt = false;
        }
    }
    return out;
}

// ============================================================================
// Level 5 & 6: 256-ary Frequency-Bucketed WRT v2 + Year Compaction + Bigrams
// ============================================================================

inline WordCase classify_alpha_anylen(const char* p, size_t len, std::string& lower_out) {
    if (len == 0) return WordCase::Mixed;
    bool all_lower = true;
    bool all_upper = true;
    bool rest_lower = true;
    lower_out.resize(len);
    for (size_t i = 0; i < len; ++i) {
        const unsigned char c = static_cast<unsigned char>(p[i]);
        if (c >= 'a' && c <= 'z') {
            all_upper = false;
            lower_out[i] = static_cast<char>(c);
        } else {
            all_lower = false;
            if (i > 0) rest_lower = false;
            lower_out[i] = static_cast<char>(c - 'A' + 'a');
        }
    }
    if (all_lower) return WordCase::Lower;
    if (all_upper) return (len >= 2) ? WordCase::Upper : WordCase::Title;
    if (rest_lower) return WordCase::Title;
    return WordCase::Mixed;
}

inline void append_wrt2_code(std::string& out, uint32_t idx, uint32_t n1, uint32_t n2) {
    if (idx < n1) {
        out.push_back(static_cast<char>(0x80 + idx));
    } else if (idx < n1 + n2) {
        const uint32_t r = idx - n1;
        out.push_back(static_cast<char>(0xD0 + (r >> 8)));
        out.push_back(static_cast<char>(r & 0xFF));
    } else {
        const uint32_t r = idx - n1 - n2;
        out.push_back(static_cast<char>(0xFC + (r >> 16)));
        out.push_back(static_cast<char>((r >> 8) & 0xFF));
        out.push_back(static_cast<char>(r & 0xFF));
    }
}

void wrt2_encode(std::string_view src, bool use_bigrams, std::string& dict_stream, std::string& out_stream) {
    const char* p = src.data();
    const size_t n = src.size();

    // 1. Count single-word frequencies (and bigram frequencies if use_bigrams)
    std::unordered_map<std::string, uint64_t> wfreq;
    wfreq.reserve(350000);
    std::unordered_map<std::string, uint64_t> bfreq;
    if (use_bigrams) bfreq.reserve(500000);

    std::string s1, s2, bg_key;
    for (size_t i = 0; i < n;) {
        if (!is_ascii_alpha(static_cast<unsigned char>(p[i]))) {
            ++i;
            continue;
        }
        size_t j = i + 1;
        while (j < n && is_ascii_alpha(static_cast<unsigned char>(p[j]))) ++j;
        const size_t len1 = j - i;
        const WordCase wc1 = classify_alpha_run(p + i, len1, s1);
        if (wc1 != WordCase::Mixed) {
            wfreq[s1]++;
        }

        if (use_bigrams && len1 <= 16 && j + 1 < n && p[j] == ' ' &&
            is_ascii_alpha(static_cast<unsigned char>(p[j + 1]))) {
            size_t j2 = j + 2;
            while (j2 < n && is_ascii_alpha(static_cast<unsigned char>(p[j2]))) ++j2;
            const size_t len2 = j2 - (j + 1);
            if (len2 <= 16) {
                WordCase c1 = classify_alpha_anylen(p + i, len1, s1);
                WordCase c2 = classify_alpha_anylen(p + j + 1, len2, s2);
                if (c2 == WordCase::Lower && (c1 == WordCase::Lower || c1 == WordCase::Title)) {
                    bg_key.clear();
                    bg_key.append(s1);
                    bg_key.push_back(' ');
                    bg_key.append(s2);
                    bfreq[bg_key]++;
                }
            }
        }
        i = j;
    }

    struct WEntry {
        std::string word;
        double score;
    };

    const uint64_t min_cnt = std::max<uint64_t>(5, n / 75000000ULL);
    std::vector<WEntry> bg_cands;
    if (use_bigrams) {
        bg_cands.reserve(4096);
        for (const auto& kv : bfreq) {
            if (kv.second >= min_cnt * 4) {
                const double gain = static_cast<double>(kv.second) * (static_cast<double>(kv.first.size()) - 2.0);
                if (gain > 100.0) bg_cands.push_back({kv.first, gain});
            }
        }
        const size_t max_bg = 16 + 256;
        if (bg_cands.size() > max_bg) {
            std::partial_sort(bg_cands.begin(), bg_cands.begin() + max_bg, bg_cands.end(),
                              [](const WEntry& a, const WEntry& b) { return a.score > b.score; });
            bg_cands.resize(max_bg);
        } else {
            std::sort(bg_cands.begin(), bg_cands.end(),
                      [](const WEntry& a, const WEntry& b) { return a.score > b.score; });
        }
    }

    std::vector<WEntry> w_cands;
    w_cands.reserve(wfreq.size());
    for (const auto& kv : wfreq) {
        if (kv.second >= min_cnt) {
            const double gain = static_cast<double>(kv.second) * (static_cast<double>(kv.first.size()) - 1.2);
            if (gain > 12.0) w_cands.push_back({kv.first, gain});
        }
    }

    const uint32_t n1_bg = use_bigrams ? static_cast<uint32_t>(std::min<size_t>(16, bg_cands.size())) : 0;
    const uint32_t n2_bg = use_bigrams ? static_cast<uint32_t>(std::min<size_t>(256, bg_cands.size() - n1_bg)) : 0;
    const uint32_t t1_word_cap = 80 - n1_bg;
    const uint32_t t2_word_cap = (use_bigrams ? 43U : 44U) * 256U;
    const uint32_t t3_word_cap = 65536U;
    const size_t max_w = t1_word_cap + t2_word_cap + t3_word_cap;

    if (w_cands.size() > max_w) {
        std::partial_sort(w_cands.begin(), w_cands.begin() + max_w, w_cands.end(),
                          [](const WEntry& a, const WEntry& b) { return a.score > b.score; });
        w_cands.resize(max_w);
    } else {
        std::sort(w_cands.begin(), w_cands.end(),
                  [](const WEntry& a, const WEntry& b) { return a.score > b.score; });
    }

    const uint32_t n1_w = static_cast<uint32_t>(std::min<size_t>(t1_word_cap, w_cands.size()));
    const uint32_t n2_w = static_cast<uint32_t>(std::min<size_t>(t2_word_cap, w_cands.size() - n1_w));
    const uint32_t n3_w = static_cast<uint32_t>(std::min<size_t>(t3_word_cap, w_cands.size() - n1_w - n2_w));

    const uint32_t n1 = n1_bg + n1_w;
    const uint32_t n2 = n2_bg + n2_w;
    const uint32_t n3 = n3_w;

    std::vector<std::string> final_words;
    final_words.reserve(n1 + n2 + n3);

    // Tier 1: top bigrams (sorted alpha), then top single words (sorted alpha)
    auto push_sorted_slice = [&](std::vector<WEntry>& vec, size_t off, size_t len) {
        std::sort(vec.begin() + off, vec.begin() + off + len,
                  [](const WEntry& a, const WEntry& b) { return a.word < b.word; });
        for (size_t k = 0; k < len; ++k) final_words.push_back(vec[off + k].word);
    };
    auto push_bucketed_alpha = [&](std::vector<WEntry>& vec, size_t off, size_t len) {
        // Keep descending frequency across 256-entry buckets, sort alpha inside each 256-entry bucket
        for (size_t b = 0; b < len; b += 256) {
            const size_t blen = std::min<size_t>(256, len - b);
            push_sorted_slice(vec, off + b, blen);
        }
    };

    if (n1_bg > 0) push_sorted_slice(bg_cands, 0, n1_bg);
    if (n1_w > 0) push_sorted_slice(w_cands, 0, n1_w);
    if (n2_bg > 0) push_sorted_slice(bg_cands, n1_bg, n2_bg);
    if (n2_w > 0) push_bucketed_alpha(w_cands, n1_w, n2_w);
    if (n3_w > 0) push_bucketed_alpha(w_cands, n1_w + n2_w, n3_w);

    // Serialize dictionary with front-coding
    dict_stream.clear();
    append_u32(dict_stream, n1);
    append_u32(dict_stream, n2);
    append_u32(dict_stream, n3);

    std::unordered_map<std::string, uint32_t> word_to_id;
    std::unordered_map<std::string, uint32_t> bigram_to_id;
    word_to_id.reserve(final_words.size() * 2 + 16);
    if (use_bigrams) bigram_to_id.reserve(1024);

    std::string prev_w;
    for (uint32_t idx = 0; idx < final_words.size(); ++idx) {
        const std::string& w = final_words[idx];
        if (w.find(' ') != std::string::npos) bigram_to_id.emplace(w, idx);
        else word_to_id.emplace(w, idx);

        size_t lcp = 0;
        const size_t lim = std::min<size_t>({255, prev_w.size(), w.size()});
        while (lcp < lim && prev_w[lcp] == w[lcp]) ++lcp;
        dict_stream.push_back(static_cast<char>(static_cast<uint8_t>(lcp)));
        dict_stream.append(w.data() + lcp, w.size() - lcp);
        dict_stream.push_back('\n');
        prev_w = w;
    }

    // 2. Encode stream
    auto lookup_token = [&](size_t start, size_t& end_out, uint32_t& id_out, WordCase& wc_out) -> bool {
        if (start >= n || !is_ascii_alpha(static_cast<unsigned char>(p[start]))) return false;
        size_t j = start + 1;
        while (j < n && is_ascii_alpha(static_cast<unsigned char>(p[j]))) ++j;
        const size_t len1 = j - start;

        if (use_bigrams && !bigram_to_id.empty() && len1 <= 16 && j + 1 < n && p[j] == ' ' &&
            is_ascii_alpha(static_cast<unsigned char>(p[j + 1]))) {
            size_t j2 = j + 2;
            while (j2 < n && is_ascii_alpha(static_cast<unsigned char>(p[j2]))) ++j2;
            const size_t len2 = j2 - (j + 1);
            if (len2 <= 16) {
                WordCase c1 = classify_alpha_anylen(p + start, len1, s1);
                WordCase c2 = classify_alpha_anylen(p + j + 1, len2, s2);
                if (c2 == WordCase::Lower && (c1 == WordCase::Lower || c1 == WordCase::Title)) {
                    bg_key.clear();
                    bg_key.append(s1);
                    bg_key.push_back(' ');
                    bg_key.append(s2);
                    auto bit = bigram_to_id.find(bg_key);
                    if (bit != bigram_to_id.end()) {
                        end_out = j2;
                        id_out = bit->second;
                        wc_out = c1; // Lower or Title (note: single-char Upper classified as Title)
                        return true;
                    }
                }
            }
        }

        end_out = j;
        wc_out = classify_alpha_run(p + start, len1, s1);
        if (wc_out == WordCase::Mixed) return false;
        auto it = word_to_id.find(s1);
        if (it == word_to_id.end()) return false;
        id_out = it->second;
        return true;
    };

    out_stream.clear();
    out_stream.reserve(n / 2 + n / 8);

    for (size_t i = 0; i < n;) {
        const unsigned char uc = static_cast<unsigned char>(p[i]);
        if (is_ascii_alpha(uc)) {
            size_t j = 0;
            uint32_t id = 0;
            WordCase wc = WordCase::Mixed;
            if (lookup_token(i, j, id, wc)) {
                if (wc == WordCase::Title) out_stream.push_back('\x7f');
                else if (wc == WordCase::Upper) out_stream.push_back('\x03');
                append_wrt2_code(out_stream, id, n1, n2);

                if (j + 1 < n && p[j] == ' ') {
                    size_t j2 = 0;
                    uint32_t id2 = 0;
                    WordCase wc2 = WordCase::Mixed;
                    if (lookup_token(j + 1, j2, id2, wc2)) {
                        i = j + 1;
                        continue;
                    }
                }
                i = j;
            } else {
                out_stream.append(p + i, j - i);
                i = j;
            }
        } else if (uc >= '0' && uc <= '9') {
            size_t j = i + 1;
            while (j < n && p[j] >= '0' && p[j] <= '9') ++j;
            if (j - i == 4) {
                const int yr = (p[i] - '0') * 1000 + (p[i + 1] - '0') * 100 +
                               (p[i + 2] - '0') * 10 + (p[i + 3] - '0');
                if (yr >= 1800 && yr <= 2055) {
                    out_stream.push_back('\x00');
                    out_stream.push_back(static_cast<char>(static_cast<uint8_t>(yr - 1800)));
                    i = j;
                    continue;
                }
            }
            out_stream.append(p + i, j - i);
            i = j;
        } else if (uc >= 0x80) {
            size_t run = 1;
            while (run < 3 && i + run < n && static_cast<unsigned char>(p[i + run]) >= 0x80) ++run;
            if (run == 3) out_stream.push_back('\x1f');
            else if (run == 2) out_stream.push_back('\x1d');
            else out_stream.push_back('\x1e');
            out_stream.append(p + i, run);
            i += run;
        } else {
            out_stream.push_back(p[i++]);
        }
    }
}

std::string wrt2_decode(std::string_view dict_stream, std::string_view in_stream) {
    if (dict_stream.size() < 12) throw std::runtime_error("Corrupt WRT2 dict");
    const uint32_t n1 = read_u32(dict_stream.data());
    const uint32_t n2 = read_u32(dict_stream.data() + 4);
    const uint32_t n3 = read_u32(dict_stream.data() + 8);
    const uint32_t total = n1 + n2 + n3;

    std::vector<std::string> words;
    words.reserve(total);
    size_t dp = 12;
    std::string prev_w;
    for (uint32_t idx = 0; idx < total; ++idx) {
        if (dp >= dict_stream.size()) throw std::runtime_error("Truncated WRT2 dict");
        const uint8_t lcp = static_cast<uint8_t>(dict_stream[dp++]);
        const size_t nl = dict_stream.find('\n', dp);
        if (nl == std::string_view::npos || lcp > prev_w.size()) throw std::runtime_error("Corrupt WRT2 entry");
        std::string w = prev_w.substr(0, lcp);
        w.append(dict_stream.substr(dp, nl - dp));
        dp = nl + 1;
        prev_w = w;
        words.push_back(std::move(w));
    }

    std::string out;
    out.reserve(in_stream.size() * 2);
    const char* p = in_stream.data();
    const size_t n = in_stream.size();
    bool prev_was_wrt = false;

    for (size_t i = 0; i < n;) {
        const uint8_t b = static_cast<uint8_t>(p[i]);
        if (b == 0x00) {
            ++i;
            if (i >= n) throw std::runtime_error("Truncated WRT2 year");
            const int yr = 1800 + static_cast<uint8_t>(p[i++]);
            char ybuf[4] = {
                static_cast<char>('0' + (yr / 1000) % 10),
                static_cast<char>('0' + (yr / 100) % 10),
                static_cast<char>('0' + (yr / 10) % 10),
                static_cast<char>('0' + yr % 10)
            };
            out.append(ybuf, 4);
            prev_was_wrt = false;
        } else if (b == 0x1e || b == 0x1d || b == 0x1f) {
            const size_t cnt = (b == 0x1e) ? 1 : ((b == 0x1d) ? 2 : 3);
            ++i;
            if (i + cnt > n) throw std::runtime_error("Truncated WRT2 high-byte escape");
            out.append(p + i, cnt);
            i += cnt;
            prev_was_wrt = false;
        } else if (b == 0x7f || b == 0x03 || b >= 0x80) {
            if (prev_was_wrt) out.push_back(' ');
            WordCase wc = WordCase::Lower;
            if (b == 0x7f) { wc = WordCase::Title; ++i; }
            else if (b == 0x03) { wc = WordCase::Upper; ++i; }
            if (i >= n) throw std::runtime_error("Truncated WRT2 codeword");
            const uint8_t c0 = static_cast<uint8_t>(p[i++]);
            uint32_t idx = 0;
            if (c0 < 0x80) {
                throw std::runtime_error("Invalid WRT2 codeword byte 0");
            } else if (c0 < 0xD0) {
                idx = c0 - 0x80;
            } else if (c0 < 0xFC) {
                if (i >= n) throw std::runtime_error("Truncated 2B WRT2 codeword");
                const uint8_t c1 = static_cast<uint8_t>(p[i++]);
                idx = n1 + ((static_cast<uint32_t>(c0 - 0xD0) << 8) | c1);
            } else {
                if (i + 1 >= n) throw std::runtime_error("Truncated 3B WRT2 codeword");
                const uint8_t c1 = static_cast<uint8_t>(p[i++]);
                const uint8_t c2 = static_cast<uint8_t>(p[i++]);
                idx = n1 + n2 + ((static_cast<uint32_t>(c0 - 0xFC) << 16) |
                                 (static_cast<uint32_t>(c1) << 8) | c2);
            }
            if (idx >= words.size()) throw std::runtime_error("WRT2 codeword out of range");
            const std::string& w = words[idx];
            if (wc == WordCase::Lower) {
                out.append(w);
            } else if (wc == WordCase::Title) {
                out.push_back(static_cast<char>(w[0] - 'a' + 'A'));
                out.append(w.data() + 1, w.size() - 1);
            } else {
                for (char ch : w) {
                    if (ch >= 'a' && ch <= 'z') out.push_back(static_cast<char>(ch - 'a' + 'A'));
                    else out.push_back(ch);
                }
            }
            prev_was_wrt = true;
        } else {
            out.push_back(p[i++]);
            prev_was_wrt = false;
        }
    }
    return out;
}

// ============================================================================
// Level 6: Disjoint 0x80..0xFF Frequency-Bucketed WRT + Disjoint Year (1880..2007)
// ============================================================================

inline void append_wrt3_code(std::string& out, uint32_t idx, uint32_t n1, uint32_t n2) {
    if (idx < n1) {
        out.push_back(static_cast<char>(0x80 + idx));
    } else if (idx < n1 + n2) {
        const uint32_t r = idx - n1;
        out.push_back(static_cast<char>(0xBC + (r >> 7)));
        out.push_back(static_cast<char>(0x80 | (r & 0x7F)));
    } else {
        const uint32_t r = idx - n1 - n2;
        out.push_back(static_cast<char>(0xFD + (r >> 14)));
        out.push_back(static_cast<char>(0x80 | ((r >> 7) & 0x7F)));
        out.push_back(static_cast<char>(0x80 | (r & 0x7F)));
    }
}

void wrt3_encode(std::string_view src, std::string& dict_stream, std::string& out_stream) {
    const char* p = src.data();
    const size_t n = src.size();

    std::unordered_map<std::string, uint64_t> freq;
    freq.reserve(350000);
    std::string scratch;
    for (size_t i = 0; i < n;) {
        if (!is_ascii_alpha(static_cast<unsigned char>(p[i]))) { ++i; continue; }
        size_t j = i + 1;
        while (j < n && is_ascii_alpha(static_cast<unsigned char>(p[j]))) ++j;
        if (classify_alpha_run(p + i, j - i, scratch) != WordCase::Mixed) freq[scratch]++;
        i = j;
    }

    struct WEntry { std::string word; double score; };
    const uint64_t min_cnt = std::max<uint64_t>(12, n / 40000000ULL);
    std::vector<WEntry> cands;
    cands.reserve(freq.size());
    for (const auto& kv : freq) {
        if (kv.second >= min_cnt) {
            const double gain = static_cast<double>(kv.second) * (static_cast<double>(kv.first.size()) - 1.5);
            if (gain > 40.0) cands.push_back({kv.first, gain});
        }
    }

    const size_t max_words = 60U + 65U * 128U + 3U * 128U * 128U;
    if (cands.size() > max_words) {
        std::partial_sort(cands.begin(), cands.begin() + max_words, cands.end(),
                          [](const WEntry& a, const WEntry& b) { return a.score > b.score; });
        cands.resize(max_words);
    } else {
        std::sort(cands.begin(), cands.end(),
                  [](const WEntry& a, const WEntry& b) { return a.score > b.score; });
    }

    const uint32_t n1 = static_cast<uint32_t>(std::min<size_t>(60, cands.size()));
    const uint32_t n2 = static_cast<uint32_t>(std::min<size_t>(65U * 128U, cands.size() - n1));
    const uint32_t n3 = static_cast<uint32_t>(std::min<size_t>(3U * 128U * 128U, cands.size() - n1 - n2));

    auto sort_slice = [&](size_t off, size_t len) {
        std::sort(cands.begin() + off, cands.begin() + off + len,
                  [](const WEntry& a, const WEntry& b) { return a.word < b.word; });
    };
    if (n1 > 0) sort_slice(0, n1);
    for (size_t b = 0; b < n2; b += 128) sort_slice(n1 + b, std::min<size_t>(128, n2 - b));
    for (size_t b = 0; b < n3; b += 128) sort_slice(n1 + n2 + b, std::min<size_t>(128, n3 - b));

    dict_stream.clear();
    append_u32(dict_stream, n1);
    append_u32(dict_stream, n2);
    append_u32(dict_stream, n3);

    std::unordered_map<std::string, uint32_t> word_to_id;
    word_to_id.reserve(cands.size() * 2 + 16);
    std::string prev_w;
    for (uint32_t idx = 0; idx < n1 + n2 + n3; ++idx) {
        const std::string& w = cands[idx].word;
        word_to_id.emplace(w, idx);
        size_t lcp = 0;
        const size_t lim = std::min<size_t>({255, prev_w.size(), w.size()});
        while (lcp < lim && prev_w[lcp] == w[lcp]) ++lcp;
        dict_stream.push_back(static_cast<char>(static_cast<uint8_t>(lcp)));
        dict_stream.append(w.data() + lcp, w.size() - lcp);
        dict_stream.push_back('\n');
        prev_w = w;
    }

    auto lookup_token = [&](size_t start, size_t& end_out, uint32_t& id_out, WordCase& wc_out) -> bool {
        if (start >= n || !is_ascii_alpha(static_cast<unsigned char>(p[start]))) return false;
        size_t j = start + 1;
        while (j < n && is_ascii_alpha(static_cast<unsigned char>(p[j]))) ++j;
        end_out = j;
        wc_out = classify_alpha_run(p + start, j - start, scratch);
        if (wc_out == WordCase::Mixed) return false;
        auto it = word_to_id.find(scratch);
        if (it == word_to_id.end()) return false;
        id_out = it->second;
        return true;
    };

    out_stream.clear();
    out_stream.reserve(n / 2 + n / 8);

    for (size_t i = 0; i < n;) {
        const unsigned char uc = static_cast<unsigned char>(p[i]);
        if (is_ascii_alpha(uc)) {
            size_t j = 0;
            uint32_t id = 0;
            WordCase wc = WordCase::Mixed;
            if (lookup_token(i, j, id, wc)) {
                if (wc == WordCase::Title) out_stream.push_back('\x7f');
                else if (wc == WordCase::Upper) out_stream.push_back('\x03');
                append_wrt3_code(out_stream, id, n1, n2);

                if (j + 1 < n && p[j] == ' ') {
                    size_t j2 = 0;
                    uint32_t id2 = 0;
                    WordCase wc2 = WordCase::Mixed;
                    if (lookup_token(j + 1, j2, id2, wc2)) {
                        i = j + 1;
                        continue;
                    }
                }
                i = j;
            } else {
                out_stream.append(p + i, j - i);
                i = j;
            }
        } else if (uc >= '0' && uc <= '9') {
            size_t j = i + 1;
            while (j < n && p[j] >= '0' && p[j] <= '9') ++j;
            if (j - i == 4) {
                const int yr = (p[i] - '0') * 1000 + (p[i + 1] - '0') * 100 +
                               (p[i + 2] - '0') * 10 + (p[i + 3] - '0');
                if (yr >= 1880 && yr <= 2007) {
                    out_stream.push_back('\x00');
                    out_stream.push_back(static_cast<char>(static_cast<uint8_t>(0x80 | (yr - 1880))));
                    i = j;
                    continue;
                }
            }
            out_stream.append(p + i, j - i);
            i = j;
        } else if (uc >= 0x80) {
            size_t run = 1;
            while (run < 3 && i + run < n && static_cast<unsigned char>(p[i + run]) >= 0x80) ++run;
            if (run == 3) out_stream.push_back('\x1f');
            else if (run == 2) out_stream.push_back('\x1d');
            else out_stream.push_back('\x1e');
            out_stream.append(p + i, run);
            i += run;
        } else {
            out_stream.push_back(p[i++]);
        }
    }
}

std::string wrt3_decode(std::string_view dict_stream, std::string_view in_stream) {
    if (dict_stream.size() < 12) throw std::runtime_error("Corrupt WRT3 dict");
    const uint32_t n1 = read_u32(dict_stream.data());
    const uint32_t n2 = read_u32(dict_stream.data() + 4);
    const uint32_t n3 = read_u32(dict_stream.data() + 8);
    const uint32_t total = n1 + n2 + n3;

    std::vector<std::string> words;
    words.reserve(total);
    size_t dp = 12;
    std::string prev_w;
    for (uint32_t idx = 0; idx < total; ++idx) {
        if (dp >= dict_stream.size()) throw std::runtime_error("Truncated WRT3 dict");
        const uint8_t lcp = static_cast<uint8_t>(dict_stream[dp++]);
        const size_t nl = dict_stream.find('\n', dp);
        if (nl == std::string_view::npos || lcp > prev_w.size()) throw std::runtime_error("Corrupt WRT3 entry");
        std::string w = prev_w.substr(0, lcp);
        w.append(dict_stream.substr(dp, nl - dp));
        dp = nl + 1;
        prev_w = w;
        words.push_back(std::move(w));
    }

    std::string out;
    out.reserve(in_stream.size() * 2);
    const char* p = in_stream.data();
    const size_t n = in_stream.size();
    bool prev_was_wrt = false;

    for (size_t i = 0; i < n;) {
        const uint8_t b = static_cast<uint8_t>(p[i]);
        if (b == 0x00) {
            ++i;
            if (i >= n) throw std::runtime_error("Truncated WRT3 year");
            const uint8_t yv = static_cast<uint8_t>(p[i++]);
            const int yr = 1880 + (yv & 0x7F);
            char ybuf[4] = {
                static_cast<char>('0' + (yr / 1000) % 10),
                static_cast<char>('0' + (yr / 100) % 10),
                static_cast<char>('0' + (yr / 10) % 10),
                static_cast<char>('0' + yr % 10)
            };
            out.append(ybuf, 4);
            prev_was_wrt = false;
        } else if (b == 0x1e || b == 0x1d || b == 0x1f) {
            const size_t cnt = (b == 0x1e) ? 1 : ((b == 0x1d) ? 2 : 3);
            ++i;
            if (i + cnt > n) throw std::runtime_error("Truncated WRT3 high-byte escape");
            out.append(p + i, cnt);
            i += cnt;
            prev_was_wrt = false;
        } else if (b == 0x7f || b == 0x03 || b >= 0x80) {
            if (prev_was_wrt) out.push_back(' ');
            WordCase wc = WordCase::Lower;
            if (b == 0x7f) { wc = WordCase::Title; ++i; }
            else if (b == 0x03) { wc = WordCase::Upper; ++i; }
            if (i >= n) throw std::runtime_error("Truncated WRT3 codeword");
            const uint8_t c0 = static_cast<uint8_t>(p[i++]);
            uint32_t idx = 0;
            if (c0 < 0x80) {
                throw std::runtime_error("Invalid WRT3 codeword byte 0");
            } else if (c0 < 0xBC) {
                idx = c0 - 0x80;
            } else if (c0 < 0xFD) {
                if (i >= n) throw std::runtime_error("Truncated 2B WRT3 codeword");
                const uint8_t c1 = static_cast<uint8_t>(p[i++]);
                idx = n1 + ((static_cast<uint32_t>(c0 - 0xBC) << 7) | (c1 & 0x7F));
            } else {
                if (i + 1 >= n) throw std::runtime_error("Truncated 3B WRT3 codeword");
                const uint8_t c1 = static_cast<uint8_t>(p[i++]);
                const uint8_t c2 = static_cast<uint8_t>(p[i++]);
                idx = n1 + n2 + ((static_cast<uint32_t>(c0 - 0xFD) << 14) |
                                 (static_cast<uint32_t>(c1 & 0x7F) << 7) |
                                 (c2 & 0x7F));
            }
            if (idx >= words.size()) throw std::runtime_error("WRT3 codeword out of range");
            const std::string& w = words[idx];
            if (wc == WordCase::Lower) {
                out.append(w);
            } else if (wc == WordCase::Title) {
                out.push_back(static_cast<char>(w[0] - 'a' + 'A'));
                out.append(w.data() + 1, w.size() - 1);
            } else {
                for (char ch : w) out.push_back(static_cast<char>(ch - 'a' + 'A'));
            }
            prev_was_wrt = true;
        } else {
            out.push_back(p[i++]);
            prev_was_wrt = false;
        }
    }
    return out;
}

// ============================================================================
// Top-level Encode & Decode (HPR1 .. HPR4)
// ============================================================================

struct Anchor {
    uint32_t rel_rev;
    uint32_t ts;
};

int64_t predict_ts_from_anchors(const std::vector<Anchor>& anchors, uint32_t rel_rev) {
    if (anchors.empty()) return 0;
    if (anchors.size() == 1 || rel_rev <= anchors.front().rel_rev) return anchors.front().ts;
    if (rel_rev >= anchors.back().rel_rev) return anchors.back().ts;
    auto it = std::upper_bound(anchors.begin(), anchors.end(), rel_rev,
                               [](uint32_t val, const Anchor& a) { return val < a.rel_rev; });
    const size_t hi = static_cast<size_t>(it - anchors.begin());
    const size_t lo = hi - 1;
    const Anchor& a0 = anchors[lo];
    const Anchor& a1 = anchors[hi];
    if (a1.rel_rev == a0.rel_rev) return a0.ts;
    const int64_t num = static_cast<int64_t>(rel_rev - a0.rel_rev) * (static_cast<int64_t>(a1.ts) - static_cast<int64_t>(a0.ts));
    return static_cast<int64_t>(a0.ts) + num / static_cast<int64_t>(a1.rel_rev - a0.rel_rev);
}

void write_container(const std::string& path, const char magic[4], uint64_t page_count,
                     uint64_t min_revid, const std::vector<std::string_view>& streams) {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("Failed to open output: " + path);
    out.write(magic, 4);
    write_u64(out, page_count);
    write_u64(out, min_revid);
    write_u64(out, streams.size());
    for (const auto& sv : streams) write_u64(out, sv.size());
    for (const auto& sv : streams) {
        if (!sv.empty()) out.write(sv.data(), static_cast<std::streamsize>(sv.size()));
    }
    if (!out) throw std::runtime_error("Write error: " + path);
}

void encode_file(const std::string& input_path, const std::string& output_path, int level) {
    const std::string raw = read_file(input_path);
    for (unsigned char c : raw) {
        if ((c < 0x20 && c != '\t' && c != '\n') || c == 0x7f) {
            throw std::runtime_error("Input contains unexpected control byte");
        }
    }

    const std::string_view data(raw);
    const size_t first_page = data.find("  <page>\n");
    if (first_page == std::string_view::npos) throw std::runtime_error("No <page> found");
    const std::string_view site_header = data.substr(0, first_page);

    std::vector<std::string> titles;
    std::vector<std::string> bodies;
    titles.reserve(250000);
    bodies.reserve(250000);

    std::string s_flags, s_pids_txt, s_pids_bin, s_rev_txt, s_ts_txt, s_contrib, s_restr, s_comments, s_tail;
    s_flags.reserve(260000);
    s_contrib.reserve(4000000);
    s_comments.reserve(12000000);

    std::vector<uint64_t> rev_u64;
    std::vector<uint32_t> ts_u32;
    if (level >= 3) {
        rev_u64.reserve(250000);
        ts_u32.reserve(250000);
    }

    std::unordered_map<std::string, std::string> user_to_id;
    user_to_id.reserve(32768);
    std::string user_scratch, title_scratch, body_scratch;
    int64_t prev_pid = 0;
    size_t pos = first_page;

    ParsedPage page;
    while (pos < data.size()) {
        const size_t page_start = pos;
        if (!try_parse_page(data, pos, page)) {
            s_tail.assign(data.substr(page_start));
            break;
        }
        if (page.truncated && has_invalid_unescape_amp(page.body)) {
            s_tail.assign(data.substr(page_start));
            break;
        }

        uint8_t fl = 0;
        if (page.has_user) fl |= FLAG_USER;
        if (page.minor) fl |= FLAG_MINOR;
        if (page.has_restr) fl |= FLAG_RESTR;
        if (page.has_comment) fl |= FLAG_COMMENT;
        if (page.empty_text) fl |= FLAG_EMPTY_TEXT;
        if (page.truncated) fl |= FLAG_TRUNCATED;

        title_scratch.clear();
        append_unescaped(title_scratch, page.title);
        titles.push_back(title_scratch);

        body_scratch.clear();
        if (!page.empty_text) append_unescaped(body_scratch, page.body);
        bodies.push_back(std::move(body_scratch));

        const int64_t pdelta = page.pid - prev_pid;
        prev_pid = page.pid;
        if (level < 3) {
            append_int64(s_pids_txt, pdelta);
            s_pids_txt.push_back('\n');
            s_rev_txt.append(page.revid);
            s_rev_txt.push_back('\n');
            s_ts_txt.append(page.timestamp.substr(0, 10));
            s_ts_txt.push_back(' ');
            s_ts_txt.append(page.timestamp.substr(11, 8));
        } else {
            append_varint_u64(s_pids_bin, zigzag_encode(pdelta));
            rev_u64.push_back(static_cast<uint64_t>(parse_int64(page.revid)));
            ts_u32.push_back(parse_iso_timestamp_u32(page.timestamp));
        }

        if (page.has_user) {
            user_scratch.clear();
            append_unescaped(user_scratch, page.username);
            auto it = user_to_id.find(user_scratch);
            if (it != user_to_id.end() && it->second == page.uid) {
                fl |= FLAG_KNOWN_USER;
            } else {
                user_to_id.emplace(user_scratch, std::string(page.uid));
                s_contrib.append(page.uid);
                s_contrib.push_back(' ');
            }
            s_contrib.append(user_scratch);
            s_contrib.push_back('\n');
        } else {
            append_unescaped(s_contrib, page.ip);
            s_contrib.push_back('\n');
        }
        s_flags.push_back(static_cast<char>(fl));

        if (page.has_restr) {
            append_unescaped(s_restr, page.restr);
            s_restr.push_back('\n');
        }
        if (page.has_comment) {
            append_unescaped(s_comments, page.comment, true);
            s_comments.push_back('\n');
        }
    }

    const uint64_t N = titles.size();

    // Level 2+: semantic reordering permutation
    std::vector<uint32_t> perm;
    std::string perm_b0, perm_b1, perm_b2, perm_b3;
    if (level >= 2) {
        perm = compute_semantic_permutation(titles, bodies, level >= 5);
        const bool need_4b = (N >= (1ULL << 24));
        perm_b0.resize(N);
        perm_b1.resize(N);
        perm_b2.resize(N);
        if (need_4b) perm_b3.resize(N);
        for (size_t k = 0; k < N; ++k) {
            const uint32_t idx = perm[k];
            perm_b0[k] = static_cast<char>(idx & 0xFF);
            perm_b1[k] = static_cast<char>((idx >> 8) & 0xFF);
            perm_b2[k] = static_cast<char>((idx >> 16) & 0xFF);
            if (need_4b) perm_b3[k] = static_cast<char>((idx >> 24) & 0xFF);
        }
    }

    // Build articles stream
    std::string s_articles;
    s_articles.reserve(raw.size());
    for (size_t k = 0; k < N; ++k) {
        const size_t idx = (level >= 2) ? perm[k] : k;
        s_articles.push_back('\x01');
        s_articles.append(titles[idx]);
        s_articles.push_back('\x02');
        if (level >= 3) {
            encode_body_l3(titles[idx], bodies[idx], s_articles);
        } else {
            s_articles.append(bodies[idx]);
        }
    }

    // Free large title/body vectors early
    { std::vector<std::string>().swap(titles); std::vector<std::string>().swap(bodies); }

    if (level == 1) {
        const char magic[4] = {'H', 'P', 'R', '1'};
        write_container(output_path, magic, N, 0, {
            site_header, s_flags, s_pids_txt, s_rev_txt, s_ts_txt,
            s_contrib, s_restr, s_comments, s_articles, s_tail
        });
        return;
    }

    if (level == 2) {
        const char magic[4] = {'H', 'P', 'R', '2'};
        write_container(output_path, magic, N, 0, {
            site_header, s_flags, s_pids_txt, s_rev_txt, s_ts_txt,
            s_contrib, s_restr, s_comments,
            perm_b0, perm_b1, perm_b2, perm_b3,
            s_articles, s_tail
        });
        return;
    }

    // Level 3 & 4: joint binary revid + timestamp prediction
    uint64_t min_rev = 0;
    if (N > 0) {
        min_rev = *std::min_element(rev_u64.begin(), rev_u64.end());
    }
    std::string rev_b0(N, '\0'), rev_b1(N, '\0'), rev_b2(N, '\0'), rev_b3(N, '\0');
    struct RevTs { uint32_t rel_rev; uint32_t ts; };
    std::vector<RevTs> sorted_rt(N);
    for (size_t i = 0; i < N; ++i) {
        const uint64_t diff = rev_u64[i] - min_rev;
        if (diff > UINT32_MAX) throw std::runtime_error("revid span > 2^32");
        const uint32_t rel = static_cast<uint32_t>(diff);
        rev_b0[i] = static_cast<char>(rel & 0xFF);
        rev_b1[i] = static_cast<char>((rel >> 8) & 0xFF);
        rev_b2[i] = static_cast<char>((rel >> 16) & 0xFF);
        rev_b3[i] = static_cast<char>((rel >> 24) & 0xFF);
        sorted_rt[i] = {rel, ts_u32[i]};
    }
    std::sort(sorted_rt.begin(), sorted_rt.end(), [](const RevTs& a, const RevTs& b) {
        return a.rel_rev < b.rel_rev;
    });

    std::vector<Anchor> anchors;
    std::string s_ts_table, s_ts_res;
    if (N > 0) {
        const size_t num_anchors = 257;
        anchors.reserve(num_anchors);
        for (size_t k = 0; k < num_anchors; ++k) {
            const size_t idx = (N == 1) ? 0 : (k * (N - 1)) / (num_anchors - 1);
            anchors.push_back({sorted_rt[idx].rel_rev, sorted_rt[idx].ts});
            append_u32(s_ts_table, sorted_rt[idx].rel_rev);
            append_u32(s_ts_table, sorted_rt[idx].ts);
        }
        s_ts_res.reserve(N * 3);
        for (size_t i = 0; i < N; ++i) {
            const uint32_t rel = static_cast<uint32_t>(rev_u64[i] - min_rev);
            const int64_t pred = predict_ts_from_anchors(anchors, rel);
            const int64_t err = static_cast<int64_t>(ts_u32[i]) - pred;
            append_varint_u64(s_ts_res, zigzag_encode(err));
        }
    }

    if (level == 3) {
        const char magic[4] = {'H', 'P', 'R', '3'};
        write_container(output_path, magic, N, min_rev, {
            site_header, s_flags, s_pids_bin,
            rev_b0, rev_b1, rev_b2, rev_b3,
            s_ts_table, s_ts_res,
            s_contrib, s_restr, s_comments,
            perm_b0, perm_b1, perm_b2, perm_b3,
            s_articles, s_tail
        });
        return;
    }

    // Level 4..6: WRT over s_articles
    std::string s_wrt_dict, s_wrt_articles;
    if (level == 4) {
        wrt_encode(s_articles, s_wrt_dict, s_wrt_articles);
    } else if (level == 5) {
        wrt2_encode(s_articles, false, s_wrt_dict, s_wrt_articles);
    } else {
        wrt3_encode(s_articles, s_wrt_dict, s_wrt_articles);
    }
    { std::string().swap(s_articles); }

    const char magic[4] = {'H', 'P', 'R', static_cast<char>('0' + level)};
    write_container(output_path, magic, N, min_rev, {
        site_header, s_flags, s_pids_bin,
        rev_b0, rev_b1, rev_b2, rev_b3,
        s_ts_table, s_ts_res,
        s_contrib, s_restr, s_comments,
        perm_b0, perm_b1, perm_b2, perm_b3,
        s_wrt_dict, s_wrt_articles, s_tail
    });
}

void decode_file(const std::string& input_path, const std::string& output_path) {
    const std::string raw = read_file(input_path);
    if (raw.size() < 28) throw std::runtime_error("Input file too short");
    const std::string_view data(raw);
    const std::string_view magic = data.substr(0, 4);
    int level = 0;
    if (magic == "HPR1") level = 1;
    else if (magic == "HPR2") level = 2;
    else if (magic == "HPR3") level = 3;
    else if (magic == "HPR4") level = 4;
    else if (magic == "HPR5") level = 5;
    else if (magic == "HPR6") level = 6;
    else throw std::runtime_error("Unknown magic");

    const uint64_t N = read_u64(data.data() + 4);
    const uint64_t min_rev = read_u64(data.data() + 12);
    const uint64_t nstreams = read_u64(data.data() + 20);
    size_t hdr_bytes = 28 + static_cast<size_t>(nstreams) * 8;
    if (data.size() < hdr_bytes) throw std::runtime_error("Truncated header");

    std::vector<std::string_view> streams(nstreams);
    size_t off = hdr_bytes;
    for (size_t i = 0; i < nstreams; ++i) {
        const uint64_t slen = read_u64(data.data() + 28 + i * 8);
        if (off + slen > data.size()) throw std::runtime_error("Truncated stream");
        streams[i] = data.substr(off, static_cast<size_t>(slen));
        off += static_cast<size_t>(slen);
    }
    if (off != data.size()) throw std::runtime_error("Trailing bytes");

    auto next_line = [](std::string_view sv, size_t& p) -> std::string_view {
        const size_t nl = sv.find('\n', p);
        if (nl == std::string_view::npos) throw std::runtime_error("Unexpected end of line stream");
        const std::string_view res = sv.substr(p, nl - p);
        p = nl + 1;
        return res;
    };

    std::string_view site_header, s_flags, s_pids, s_rev_txt, s_ts_txt, s_contrib, s_restr, s_comments, s_tail;
    std::string_view rev_b0, rev_b1, rev_b2, rev_b3, s_ts_table, s_ts_res;
    std::string_view perm_b0, perm_b1, perm_b2, perm_b3;
    std::string_view s_articles_view;
    std::string decoded_wrt_buf;

    if (level == 1) {
        if (nstreams != 10) throw std::runtime_error("Bad HPR1 stream count");
        site_header = streams[0]; s_flags = streams[1]; s_pids = streams[2];
        s_rev_txt = streams[3]; s_ts_txt = streams[4]; s_contrib = streams[5];
        s_restr = streams[6]; s_comments = streams[7]; s_articles_view = streams[8];
        s_tail = streams[9];
    } else if (level == 2) {
        if (nstreams != 14) throw std::runtime_error("Bad HPR2 stream count");
        site_header = streams[0]; s_flags = streams[1]; s_pids = streams[2];
        s_rev_txt = streams[3]; s_ts_txt = streams[4]; s_contrib = streams[5];
        s_restr = streams[6]; s_comments = streams[7];
        perm_b0 = streams[8]; perm_b1 = streams[9]; perm_b2 = streams[10]; perm_b3 = streams[11];
        s_articles_view = streams[12]; s_tail = streams[13];
    } else if (level == 3) {
        if (nstreams != 18) throw std::runtime_error("Bad HPR3 stream count");
        site_header = streams[0]; s_flags = streams[1]; s_pids = streams[2];
        rev_b0 = streams[3]; rev_b1 = streams[4]; rev_b2 = streams[5]; rev_b3 = streams[6];
        s_ts_table = streams[7]; s_ts_res = streams[8];
        s_contrib = streams[9]; s_restr = streams[10]; s_comments = streams[11];
        perm_b0 = streams[12]; perm_b1 = streams[13]; perm_b2 = streams[14]; perm_b3 = streams[15];
        s_articles_view = streams[16]; s_tail = streams[17];
    } else {
        if (nstreams != 19) throw std::runtime_error("Bad HPR4/5/6 stream count");
        site_header = streams[0]; s_flags = streams[1]; s_pids = streams[2];
        rev_b0 = streams[3]; rev_b1 = streams[4]; rev_b2 = streams[5]; rev_b3 = streams[6];
        s_ts_table = streams[7]; s_ts_res = streams[8];
        s_contrib = streams[9]; s_restr = streams[10]; s_comments = streams[11];
        perm_b0 = streams[12]; perm_b1 = streams[13]; perm_b2 = streams[14]; perm_b3 = streams[15];
        if (level == 4) decoded_wrt_buf = wrt_decode(streams[16], streams[17]);
        else if (level == 5) decoded_wrt_buf = wrt2_decode(streams[16], streams[17]);
        else decoded_wrt_buf = wrt3_decode(streams[16], streams[17]);
        s_articles_view = decoded_wrt_buf;
        s_tail = streams[18];
    }

    // Parse articles into original-order slots (or directly in order for level 1)
    std::vector<std::string_view> slot_title(N), slot_body(N);
    size_t ap = 0;
    for (uint64_t k = 0; k < N; ++k) {
        if (ap >= s_articles_view.size() || s_articles_view[ap] != '\x01') {
            throw std::runtime_error("Expected \\x01 article marker");
        }
        ++ap;
        const size_t sep = s_articles_view.find('\x02', ap);
        if (sep == std::string_view::npos) throw std::runtime_error("Expected \\x02 body marker");
        const std::string_view title = s_articles_view.substr(ap, sep - ap);
        ap = sep + 1;
        const size_t next_art = s_articles_view.find('\x01', ap);
        const std::string_view body = (next_art == std::string_view::npos)
            ? s_articles_view.substr(ap)
            : s_articles_view.substr(ap, next_art - ap);
        ap = (next_art == std::string_view::npos) ? s_articles_view.size() : next_art;

        uint64_t orig_idx = k;
        if (level >= 2) {
            orig_idx = static_cast<uint8_t>(perm_b0[k]) |
                       (static_cast<uint64_t>(static_cast<uint8_t>(perm_b1[k])) << 8) |
                       (static_cast<uint64_t>(static_cast<uint8_t>(perm_b2[k])) << 16) |
                       (perm_b3.empty() ? 0 : (static_cast<uint64_t>(static_cast<uint8_t>(perm_b3[k])) << 24));
            if (orig_idx >= N) throw std::runtime_error("Permutation index out of range");
        }
        slot_title[orig_idx] = title;
        slot_body[orig_idx] = body;
    }

    // Load anchors for level >= 3
    std::vector<Anchor> anchors;
    if (level >= 3 && !s_ts_table.empty()) {
        const size_t na = s_ts_table.size() / 8;
        anchors.resize(na);
        for (size_t i = 0; i < na; ++i) {
            anchors[i].rel_rev = read_u32(s_ts_table.data() + i * 8);
            anchors[i].ts = read_u32(s_ts_table.data() + i * 8 + 4);
        }
    }

    std::string out;
    out.reserve(s_articles_view.size() + s_articles_view.size() / 3 + 50000000);
    out.append(site_header);

    std::unordered_map<std::string, std::string> user_to_id;
    user_to_id.reserve(32768);
    int64_t prev_pid = 0;
    size_t p_pid = 0, p_rev = 0, p_contrib = 0, p_restr = 0, p_comm = 0, p_ts_res = 0;
    std::string body_l3_buf;

    for (uint64_t i = 0; i < N; ++i) {
        const uint8_t fl = static_cast<uint8_t>(s_flags[i]);
        const std::string_view title = slot_title[i];

        const int64_t pdelta = (level < 3)
            ? parse_int64(next_line(s_pids, p_pid))
            : zigzag_decode(read_varint_u64(s_pids, p_pid));
        const int64_t pid = prev_pid + pdelta;
        prev_pid = pid;

        out.append("  <page>\n    <title>");
        append_escaped(out, title);
        out.append("</title>\n    <id>");
        append_int64(out, pid);
        out.append("</id>\n");

        if (fl & FLAG_RESTR) {
            out.append("    <restrictions>");
            append_escaped(out, next_line(s_restr, p_restr));
            out.append("</restrictions>\n");
        }

        out.append("    <revision>\n      <id>");
        if (level < 3) {
            out.append(next_line(s_rev_txt, p_rev));
            out.append("</id>\n      <timestamp>");
            const std::string_view ts = s_ts_txt.substr(static_cast<size_t>(i) * 19, 19);
            out.append(ts.substr(0, 10));
            out.push_back('T');
            out.append(ts.substr(11, 8));
            out.append("Z");
        } else {
            const uint32_t rel = static_cast<uint8_t>(rev_b0[i]) |
                                 (static_cast<uint32_t>(static_cast<uint8_t>(rev_b1[i])) << 8) |
                                 (static_cast<uint32_t>(static_cast<uint8_t>(rev_b2[i])) << 16) |
                                 (static_cast<uint32_t>(static_cast<uint8_t>(rev_b3[i])) << 24);
            append_int64(out, static_cast<int64_t>(min_rev + rel));
            out.append("</id>\n      <timestamp>");
            const int64_t pred = predict_ts_from_anchors(anchors, rel);
            const int64_t err = zigzag_decode(read_varint_u64(s_ts_res, p_ts_res));
            format_iso_timestamp_u32(static_cast<uint32_t>(pred + err), out);
        }
        out.append("</timestamp>\n      <contributor>\n");

        const std::string_view contrib = next_line(s_contrib, p_contrib);
        if (fl & FLAG_USER) {
            std::string_view uid, username;
            if (fl & FLAG_KNOWN_USER) {
                username = contrib;
                auto it = user_to_id.find(std::string(username));
                if (it == user_to_id.end()) throw std::runtime_error("Unknown cached username");
                uid = it->second;
            } else {
                const size_t sp = contrib.find(' ');
                if (sp == std::string_view::npos) throw std::runtime_error("Bad contrib");
                uid = contrib.substr(0, sp);
                username = contrib.substr(sp + 1);
                user_to_id[std::string(username)] = std::string(uid);
            }
            out.append("        <username>");
            append_escaped(out, username);
            out.append("</username>\n        <id>");
            out.append(uid);
            out.append("</id>\n");
        } else {
            out.append("        <ip>");
            append_escaped(out, contrib);
            out.append("</ip>\n");
        }
        out.append("      </contributor>\n");

        if (fl & FLAG_MINOR) out.append("      <minor />\n");
        if (fl & FLAG_COMMENT) {
            out.append("      <comment>");
            append_escaped(out, next_line(s_comments, p_comm), true);
            out.append("</comment>\n");
        }

        if (fl & FLAG_EMPTY_TEXT) {
            out.append("      <text xml:space=\"preserve\" />\n    </revision>\n  </page>\n");
        } else {
            out.append("      <text xml:space=\"preserve\">");
            if (level >= 3) {
                body_l3_buf.clear();
                decode_body_l3(title, slot_body[i], body_l3_buf);
                append_escaped(out, body_l3_buf);
            } else {
                append_escaped(out, slot_body[i]);
            }
            if (!(fl & FLAG_TRUNCATED)) {
                out.append("</text>\n    </revision>\n  </page>\n");
            }
        }
    }
    out.append(s_tail);

    std::ofstream fout(output_path, std::ios::binary);
    if (!fout) throw std::runtime_error("Failed to open output: " + output_path);
    if (!out.empty() && !fout.write(out.data(), static_cast<std::streamsize>(out.size()))) {
        throw std::runtime_error("Write error: " + output_path);
    }
}

void print_usage() {
    std::cerr << "Usage:\n"
              << "  prep encode --level 1|2|3|4|5|6 <input_xml> <output_file>\n"
              << "  prep decode <input_file> <output_xml>\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 4) { print_usage(); return 1; }
        const std::string_view cmd = argv[1];
        if (cmd == "encode") {
            int level = 6;
            int argi = 2;
            if (std::string_view(argv[argi]) == "--level") {
                if (argi + 3 >= argc) { print_usage(); return 1; }
                level = std::stoi(argv[argi + 1]);
                if (level < 1 || level > 6) throw std::runtime_error("Level must be 1..6");
                argi += 2;
            }
            if (argi + 2 != argc) { print_usage(); return 1; }
            encode_file(argv[argi], argv[argi + 1], level);
            return 0;
        } else if (cmd == "decode") {
            if (argc != 4) { print_usage(); return 1; }
            decode_file(argv[2], argv[3]);
            return 0;
        } else {
            print_usage();
            return 1;
        }
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 2;
    }
}
