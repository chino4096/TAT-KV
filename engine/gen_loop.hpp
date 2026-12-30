#pragma once

// Autoregressive Generation Loop Core (`gen_loop.hpp`)
//
// Pure C++17 header-only module (depends only on C++17 STL + `text_page_index.hpp`;
// zero Windows / llama.cpp / ggml dependencies) so all sampling, UTF-8 / stop-string
// handling, `gen.tsv` / `stops.json` parsing, `TextPageIndex` online prompt-replay
// verification & LRU continuation, `gen.json` / `gen_text_pages.tsv` formatting, and
// fail-closed checks can be thoroughly unit-tested in `--self-test`.

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <istream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "text_page_index.hpp"

#if defined(_MSC_VER) && !defined(__clang__) && defined(_M_X64)
#include <immintrin.h>
#include <intrin.h>
#define X13_GEN_VECTOR 1  // vector versions of scan_logits, with the vector exp() of Visual C++
#define X13_GEN_AVX2
#define X13_GEN_AVX512
#define X13_GEN_EXP256 _mm256_exp_pd
#define X13_GEN_EXP512 _mm512_exp_pd
#elif defined(__GNUC__) && defined(__x86_64__)
#include <cpuid.h>
#include <immintrin.h>
#define X13_GEN_VECTOR 1  // the same with g++ and clang, with the exp() below
#define X13_GEN_AVX2 __attribute__((target("avx2,fma,bmi")))
#define X13_GEN_AVX512 __attribute__((target("avx512f,avx512dq,bmi")))
#define X13_GEN_EXP256 exp_avx2
#define X13_GEN_EXP512 exp_avx512
#endif

namespace x13_gen {

constexpr size_t kDefaultSinkPages = 2u;
constexpr size_t kDefaultPageTokens = 64u;
constexpr size_t kDefaultRecentPagesCap = 64u;
constexpr size_t kMaxTextSearchM = 64u;
constexpr size_t kMaxTextSearchCap = 65534u;
constexpr size_t kFastTopPMinVocab = 512u;
constexpr double kFastTopPCutoff = 1e-7;
constexpr int32_t kMaxTopK = 1000000;
constexpr double kMaxPresencePenalty = 2.0;

struct TextSearchConfig {
    bool present = false;
    std::string raw_spec;
    size_t m = 0;
    int lo = 1;
    int hi = 7;
    size_t cap = 0;
};

struct GenArmConfig {
    std::string arm_id;
    size_t max_new = 0;
    double temperature = 0.0;
    double top_p = 1.0;
    int32_t top_k = 0;              // [0, 1000000], 0 = disabled
    double min_p = 0.0;             // [0.0, 1.0), 0 = disabled
    double presence_penalty = 0.0;  // [0.0, 2.0], 0 = disabled
    uint64_t seed = 0;
    double accept_ratio = 0.0;      // greedy only; keep the drafted word when p(draft) >= ratio * p(best). 0 = off
    const std::vector<uint8_t> * strict_tok = nullptr;  // 1 = this word is only taken when it is the best one
    TextSearchConfig text_search;

    // Optional `--gen-force-dir` per-arm token sequence
    bool has_force = false;
    std::string force_file;
    std::string force_sha256;
    std::vector<int32_t> force_tokens;
};

struct GenStopsConfig {
    bool present = false;
    std::string file_path;
    std::string sha256;
    std::vector<std::string> strings;
};

struct SampleResult {
    int32_t chosen_id = -1;
    int32_t argmax_id = -1;
    double chosen_logprob = 0.0;  // pre-temperature log P(chosen_id)
    double entropy = 0.0;         // pre-temperature entropy (nat)
    double max_logit = 0.0;       // max_k logits[k] in double
    double log_z = 0.0;           // pre-temperature log(sum_k exp(l_k - max_logit))
};

struct GenArmOutput {
    bool present = false;
    std::string arm_id;
    size_t prompt_tokens = 0;
    size_t max_new = 0;
    double temperature = 0.0;
    double top_p = 1.0;
    uint64_t seed = 0;
    std::string stop_reason;  // "eog" | "stop_string" | "max_new" | "force_end"
    bool has_stop_string = false;
    std::string stop_string;

    std::vector<int32_t> token_ids;
    uint64_t loose_accepted = 0;  // words taken by `accept_ratio` although another word was better
    std::string text_utf8;
    std::vector<double> logprob;
    std::vector<int32_t> argmax_id;
    std::vector<double> entropy;
    std::vector<uint64_t> text_loaded;
    std::vector<uint64_t> attn_loaded;
    std::vector<double> visible_far_pages;
    std::vector<double> ms_per_token;

    size_t online_schedule_rows_checked = 0;
    size_t online_schedule_mismatch = 0;

    // Populated only when `--gen-force-dir` provided `<dir>\<arm_id>.i32`
    bool forced = false;
    std::string force_file;
    std::string force_sha256;
    std::vector<int32_t> sampled_token_ids;
    std::vector<double> sampled_logprob;

    // Written artifact metadata (populated by caller)
    std::string gen_json_path;
    std::string gen_json_sha256;
    std::string gen_text_pages_file;
    std::string gen_text_pages_sha256;
    double gen_seconds = 0.0;
};

namespace detail {

inline std::string trim_ascii_ws(const std::string & s) {
    const size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    const size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1u);
}

inline std::string to_lower_ascii_copy(std::string s) {
    for (char & c : s) {
        if (c >= 'A' && c <= 'Z') {
            c = static_cast<char>(c - 'A' + 'a');
        }
    }
    return s;
}

inline bool is_safe_arm_id_gen(const std::string & s) noexcept {
    if (s.empty() || s.size() > 64u) return false;
    for (const unsigned char ch : s) {
        const bool ok = (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
                        (ch >= '0' && ch <= '9') || ch == '_' || ch == '-';
        if (!ok) return false;
    }
    return true;
}

inline bool parse_u64_strict(const std::string & s, uint64_t & out) noexcept {
    if (s.empty()) return false;
    uint64_t v = 0;
    for (const unsigned char c : s) {
        if (c < '0' || c > '9') return false;
        const uint64_t d = static_cast<uint64_t>(c - '0');
        if (v > ((std::numeric_limits<uint64_t>::max)() - d) / 10ull) return false;
        v = v * 10ull + d;
    }
    out = v;
    return true;
}

inline bool parse_finite_double_strict(const std::string & s, double & out) noexcept {
    if (s.empty()) return false;
    const std::string lo = to_lower_ascii_copy(s);
    if (lo == "nan" || lo == "+nan" || lo == "-nan" ||
        lo == "inf" || lo == "+inf" || lo == "-inf" ||
        lo == "infinity" || lo == "+infinity" || lo == "-infinity") {
        return false;
    }
    char * endp = nullptr;
    const double v = std::strtod(s.c_str(), &endp);
    if (!endp || *endp != '\0' || !std::isfinite(v)) return false;
    out = v;
    return true;
}

inline bool append_utf8_codepoint(uint32_t cp, std::string & out) {
    if (cp > 0x10FFFFu || (cp >= 0xD800u && cp <= 0xDFFFu)) {
        return false;
    }
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
    return true;
}

inline int hex_digit_val(unsigned char c) noexcept {
    if (c >= '0' && c <= '9') return static_cast<int>(c - '0');
    if (c >= 'a' && c <= 'f') return static_cast<int>(c - 'a' + 10);
    if (c >= 'A' && c <= 'F') return static_cast<int>(c - 'A' + 10);
    return -1;
}

}  // namespace detail

// ---------------------------------------------------------------------------
// Strict RFC 3629 UTF-8 Validation & Sanitization (handles mid-codepoint splits)
// ---------------------------------------------------------------------------

inline bool is_valid_utf8(const std::string & s) noexcept {
    const size_t n = s.size();
    size_t i = 0;
    while (i < n) {
        const unsigned char b0 = static_cast<unsigned char>(s[i]);
        if (b0 <= 0x7Fu) {
            i += 1u;
        } else if (b0 >= 0xC2u && b0 <= 0xDFu) {
            if (i + 1u >= n) return false;
            const unsigned char b1 = static_cast<unsigned char>(s[i + 1u]);
            if ((b1 & 0xC0u) != 0x80u) return false;
            i += 2u;
        } else if (b0 >= 0xE0u && b0 <= 0xEFu) {
            if (i + 2u >= n) return false;
            const unsigned char b1 = static_cast<unsigned char>(s[i + 1u]);
            const unsigned char b2 = static_cast<unsigned char>(s[i + 2u]);
            if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u) return false;
            if (b0 == 0xE0u && b1 < 0xA0u) return false;  // overlong
            if (b0 == 0xEDu && b1 >= 0xA0u) return false; // UTF-16 surrogate
            i += 3u;
        } else if (b0 >= 0xF0u && b0 <= 0xF4u) {
            if (i + 3u >= n) return false;
            const unsigned char b1 = static_cast<unsigned char>(s[i + 1u]);
            const unsigned char b2 = static_cast<unsigned char>(s[i + 2u]);
            const unsigned char b3 = static_cast<unsigned char>(s[i + 3u]);
            if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) return false;
            if (b0 == 0xF0u && b1 < 0x90u) return false;  // overlong
            if (b0 == 0xF4u && b1 >= 0x90u) return false; // > U+10FFFF
            i += 4u;
        } else {
            return false;
        }
    }
    return true;
}

// Convert arbitrary raw byte stream to strictly valid UTF-8, replacing any invalid byte
// or truncated trailing UTF-8 sequence with U+FFFD (\xEF\xBF\xBD) per WHATWG maximal-subpart rule.
inline std::string sanitize_utf8(const std::string & raw) {
    if (is_valid_utf8(raw)) {
        return raw;
    }
    std::string out;
    out.reserve(raw.size() + 8u);
    const size_t n = raw.size();
    size_t i = 0;
    auto push_fffd = [&]() {
        out.push_back(static_cast<char>(0xEFu));
        out.push_back(static_cast<char>(0xBFu));
        out.push_back(static_cast<char>(0xBDu));
    };
    while (i < n) {
        const unsigned char b0 = static_cast<unsigned char>(raw[i]);
        if (b0 <= 0x7Fu) {
            out.push_back(raw[i]);
            i += 1u;
        } else if (b0 >= 0xC2u && b0 <= 0xDFu) {
            if (i + 1u < n && (static_cast<unsigned char>(raw[i + 1u]) & 0xC0u) == 0x80u) {
                out.append(raw, i, 2u);
                i += 2u;
            } else {
                push_fffd();
                i += 1u;
            }
        } else if (b0 >= 0xE0u && b0 <= 0xEFu) {
            const unsigned char lo1 = (b0 == 0xE0u) ? 0xA0u : 0x80u;
            const unsigned char hi1 = (b0 == 0xEDu) ? 0x9Fu : 0xBFu;
            if (i + 1u < n) {
                const unsigned char b1 = static_cast<unsigned char>(raw[i + 1u]);
                if (b1 >= lo1 && b1 <= hi1) {
                    if (i + 2u < n && (static_cast<unsigned char>(raw[i + 2u]) & 0xC0u) == 0x80u) {
                        out.append(raw, i, 3u);
                        i += 3u;
                    } else {
                        push_fffd();
                        i += 2u;
                    }
                    continue;
                }
            }
            push_fffd();
            i += 1u;
        } else if (b0 >= 0xF0u && b0 <= 0xF4u) {
            const unsigned char lo1 = (b0 == 0xF0u) ? 0x90u : 0x80u;
            const unsigned char hi1 = (b0 == 0xF4u) ? 0x8Fu : 0xBFu;
            if (i + 1u < n) {
                const unsigned char b1 = static_cast<unsigned char>(raw[i + 1u]);
                if (b1 >= lo1 && b1 <= hi1) {
                    if (i + 2u < n && (static_cast<unsigned char>(raw[i + 2u]) & 0xC0u) == 0x80u) {
                        if (i + 3u < n && (static_cast<unsigned char>(raw[i + 3u]) & 0xC0u) == 0x80u) {
                            out.append(raw, i, 4u);
                            i += 4u;
                        } else {
                            push_fffd();
                            i += 3u;
                        }
                        continue;
                    }
                    push_fffd();
                    i += 2u;
                    continue;
                }
            }
            push_fffd();
            i += 1u;
        } else {
            push_fffd();
            i += 1u;
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// JSON String / Double Formatting & Strict `stops.json` (`X13-STOPS-v1`) Parser
// ---------------------------------------------------------------------------

inline std::string json_escape_string(const std::string & value) {
    std::ostringstream out;
    out << '"';
    for (const unsigned char ch : value) {
        switch (ch) {
            case '"':  out << "\\\""; break;
            case '\\': out << "\\\\"; break;
            case '\b': out << "\\b"; break;
            case '\f': out << "\\f"; break;
            case '\n': out << "\\n"; break;
            case '\r': out << "\\r"; break;
            case '\t': out << "\\t"; break;
            default:
                if (ch < 0x20u) {
                    out << "\\u00" << std::hex << std::setw(2) << std::setfill('0')
                        << static_cast<int>(ch) << std::dec;
                } else {
                    out << static_cast<char>(ch);
                }
        }
    }
    out << '"';
    return out.str();
}

inline std::string json_format_double(double v) {
    if (!std::isfinite(v)) {
        throw std::runtime_error("x13_gen: refusing to serialize non-finite double to JSON");
    }
    std::ostringstream out;
    out << std::setprecision(17) << v;
    return out.str();
}

inline bool parse_stops_json_string(
    const std::string & json_text,
    const std::string & source_label,
    GenStopsConfig & out,
    std::string & err
) {
    out = GenStopsConfig{};
    err.clear();
    if (!is_valid_utf8(json_text)) {
        err = "stops.json is not valid UTF-8 (" + source_label + ")";
        return false;
    }

    size_t pos = 0;
    const size_t n = json_text.size();
    auto skip_ws = [&]() {
        while (pos < n) {
            const char c = json_text[pos];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                ++pos;
            } else {
                break;
            }
        }
    };
    auto parse_hex4 = [&](uint32_t & code_out) -> bool {
        if (pos + 4u > n) return false;
        uint32_t v = 0;
        for (size_t k = 0; k < 4u; ++k) {
            const int d = detail::hex_digit_val(static_cast<unsigned char>(json_text[pos + k]));
            if (d < 0) return false;
            v = (v << 4) | static_cast<uint32_t>(d);
        }
        pos += 4u;
        code_out = v;
        return true;
    };
    auto parse_json_str = [&](std::string & str_out) -> bool {
        skip_ws();
        if (pos >= n || json_text[pos] != '"') {
            err = "expected JSON string in stops.json (" + source_label + ")";
            return false;
        }
        ++pos;
        str_out.clear();
        while (pos < n) {
            const unsigned char ch = static_cast<unsigned char>(json_text[pos++]);
            if (ch == '"') {
                if (!is_valid_utf8(str_out)) {
                    err = "decoded JSON string is not valid UTF-8 in stops.json (" + source_label + ")";
                    return false;
                }
                return true;
            }
            if (ch < 0x20u) {
                err = "unescaped control character in stops.json string (" + source_label + ")";
                return false;
            }
            if (ch != '\\') {
                str_out.push_back(static_cast<char>(ch));
                continue;
            }
            if (pos >= n) {
                err = "truncated escape sequence in stops.json (" + source_label + ")";
                return false;
            }
            const char esc = json_text[pos++];
            switch (esc) {
                case '"':  str_out.push_back('"'); break;
                case '\\': str_out.push_back('\\'); break;
                case '/':  str_out.push_back('/'); break;
                case 'b':  str_out.push_back('\b'); break;
                case 'f':  str_out.push_back('\f'); break;
                case 'n':  str_out.push_back('\n'); break;
                case 'r':  str_out.push_back('\r'); break;
                case 't':  str_out.push_back('\t'); break;
                case 'u': {
                    uint32_t u1 = 0;
                    if (!parse_hex4(u1)) {
                        err = "invalid \\uXXXX escape in stops.json (" + source_label + ")";
                        return false;
                    }
                    if (u1 >= 0xD800u && u1 <= 0xDBFFu) {
                        if (pos + 2u > n || json_text[pos] != '\\' || json_text[pos + 1u] != 'u') {
                            err = "unpaired high surrogate in stops.json (" + source_label + ")";
                            return false;
                        }
                        pos += 2u;
                        uint32_t u2 = 0;
                        if (!parse_hex4(u2) || u2 < 0xDC00u || u2 > 0xDFFFu) {
                            err = "invalid low surrogate in stops.json (" + source_label + ")";
                            return false;
                        }
                        const uint32_t cp = 0x10000u + (((u1 - 0xD800u) << 10) | (u2 - 0xDC00u));
                        if (!detail::append_utf8_codepoint(cp, str_out)) {
                            err = "invalid surrogate codepoint in stops.json (" + source_label + ")";
                            return false;
                        }
                    } else if (u1 >= 0xDC00u && u1 <= 0xDFFFu) {
                        err = "unpaired low surrogate in stops.json (" + source_label + ")";
                        return false;
                    } else {
                        if (!detail::append_utf8_codepoint(u1, str_out)) {
                            err = "invalid unicode codepoint in stops.json (" + source_label + ")";
                            return false;
                        }
                    }
                    break;
                }
                default:
                    err = std::string("unknown escape \\") + esc + " in stops.json (" + source_label + ")";
                    return false;
            }
        }
        err = "unterminated JSON string in stops.json (" + source_label + ")";
        return false;
    };

    skip_ws();
    if (pos >= n || json_text[pos] != '{') {
        err = "stops.json must be a JSON object (" + source_label + ")";
        return false;
    }
    ++pos;

    bool saw_schema = false;
    bool saw_strings = false;
    std::string schema_val;
    std::vector<std::string> parsed_strings;

    skip_ws();
    if (pos < n && json_text[pos] == '}') {
        err = "stops.json object is empty (" + source_label + ")";
        return false;
    }

    while (true) {
        std::string key;
        if (!parse_json_str(key)) return false;
        skip_ws();
        if (pos >= n || json_text[pos] != ':') {
            err = "expected ':' after key '" + key + "' in stops.json (" + source_label + ")";
            return false;
        }
        ++pos;
        skip_ws();

        if (key == "schema") {
            if (saw_schema) {
                err = "duplicate 'schema' key in stops.json (" + source_label + ")";
                return false;
            }
            if (!parse_json_str(schema_val)) return false;
            saw_schema = true;
        } else if (key == "strings") {
            if (saw_strings) {
                err = "duplicate 'strings' key in stops.json (" + source_label + ")";
                return false;
            }
            if (pos >= n || json_text[pos] != '[') {
                err = "'strings' must be a JSON array in stops.json (" + source_label + ")";
                return false;
            }
            ++pos;
            skip_ws();
            if (pos < n && json_text[pos] == ']') {
                ++pos;
            } else {
                while (true) {
                    std::string item;
                    if (!parse_json_str(item)) return false;
                    if (item.empty()) {
                        err = "empty stop string forbidden in stops.json (" + source_label + ")";
                        return false;
                    }
                    parsed_strings.push_back(std::move(item));
                    skip_ws();
                    if (pos < n && json_text[pos] == ',') {
                        ++pos;
                        continue;
                    }
                    if (pos < n && json_text[pos] == ']') {
                        ++pos;
                        break;
                    }
                    err = "expected ',' or ']' in 'strings' array of stops.json (" + source_label + ")";
                    return false;
                }
            }
            saw_strings = true;
        } else {
            err = "unexpected key '" + key + "' in stops.json (" + source_label + ")";
            return false;
        }

        skip_ws();
        if (pos < n && json_text[pos] == ',') {
            ++pos;
            continue;
        }
        if (pos < n && json_text[pos] == '}') {
            ++pos;
            break;
        }
        err = "expected ',' or '}' in stops.json (" + source_label + ")";
        return false;
    }

    skip_ws();
    if (pos != n) {
        err = "trailing content after JSON object in stops.json (" + source_label + ")";
        return false;
    }
    if (!saw_schema || schema_val != "X13-STOPS-v1") {
        err = "stops.json schema must be 'X13-STOPS-v1' (got '" + schema_val + "') (" + source_label + ")";
        return false;
    }
    if (!saw_strings) {
        err = "stops.json missing required 'strings' array (" + source_label + ")";
        return false;
    }

    out.present = true;
    out.file_path = source_label;
    out.strings = std::move(parsed_strings);
    return true;
}

inline bool parse_stops_json_file(const std::string & path, GenStopsConfig & out, std::string & err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "cannot open --gen-stops file: " + path;
        return false;
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    if (!f.good() && !f.eof()) {
        err = "failed reading --gen-stops file: " + path;
        return false;
    }
    return parse_stops_json_string(ss.str(), path, out, err);
}

// ---------------------------------------------------------------------------
// Strict `gen.tsv` & `text_search` (`text:m=8,lo=1,hi=7,cap=58`) Parsers
// ---------------------------------------------------------------------------

inline bool parse_text_search_spec(
    const std::string & raw,
    const std::string & label,
    TextSearchConfig & out,
    std::string & err
) {
    out = TextSearchConfig{};
    err.clear();
    const std::string trimmed = detail::trim_ascii_ws(raw);
    const std::string lo_s = detail::to_lower_ascii_copy(trimmed);
    if (lo_s.empty() || lo_s == "-" || lo_s == "none" || lo_s == "null") {
        return true;
    }
    if (lo_s.rfind("text:", 0) != 0) {
        err = "invalid text_search spec (" + label +
              ", expected -|text:m=<M>,lo=<LO>,hi=<HI>,cap=<CAP>): " + raw;
        return false;
    }
    const std::string body = lo_s.substr(5u);
    bool got_m = false, got_lo = false, got_hi = false, got_cap = false;
    uint64_t m_v = 0, lo_v = 0, hi_v = 0, cap_v = 0;

    size_t pos = 0;
    while (pos <= body.size()) {
        const size_t comma = body.find(',', pos);
        const std::string item =
            (comma == std::string::npos) ? body.substr(pos) : body.substr(pos, comma - pos);
        const size_t eq = item.find('=');
        if (item.empty() || eq == std::string::npos || eq == 0 || eq + 1u >= item.size()) {
            err = "malformed key=value in text_search (" + label + "): " + raw;
            return false;
        }
        const std::string k = item.substr(0, eq);
        const std::string v = item.substr(eq + 1u);
        uint64_t num = 0;
        if (!detail::parse_u64_strict(v, num)) {
            err = "invalid integer for '" + k + "' in text_search (" + label + "): " + raw;
            return false;
        }
        if (k == "m") {
            if (got_m) { err = "duplicate 'm' in text_search (" + label + ")"; return false; }
            m_v = num;
            got_m = true;
        } else if (k == "lo") {
            if (got_lo) { err = "duplicate 'lo' in text_search (" + label + ")"; return false; }
            lo_v = num;
            got_lo = true;
        } else if (k == "hi") {
            if (got_hi) { err = "duplicate 'hi' in text_search (" + label + ")"; return false; }
            hi_v = num;
            got_hi = true;
        } else if (k == "cap") {
            if (got_cap) { err = "duplicate 'cap' in text_search (" + label + ")"; return false; }
            cap_v = num;
            got_cap = true;
        } else {
            err = "unknown key '" + k + "' in text_search (" + label + "): " + raw;
            return false;
        }
        if (comma == std::string::npos) break;
        pos = comma + 1u;
    }

    if (!got_m || !got_lo || !got_hi || !got_cap) {
        err = "text_search requires all of m, lo, hi, cap (" + label + "): " + raw;
        return false;
    }
    if (m_v < 1u || m_v > kMaxTextSearchM) {
        err = "text_search m=" + std::to_string(m_v) + " out of range [1, " +
              std::to_string(kMaxTextSearchM) + "] (" + label + ")";
        return false;
    }
    if (lo_v < 1u || lo_v > tat_text_index::kMaxGramLen) {
        err = "text_search lo=" + std::to_string(lo_v) + " out of range [1, 7] (" + label + ")";
        return false;
    }
    if (hi_v < lo_v || hi_v > tat_text_index::kMaxGramLen) {
        err = "text_search hi=" + std::to_string(hi_v) + " out of range [lo, 7] (" + label + ")";
        return false;
    }
    if (cap_v < m_v || cap_v > kMaxTextSearchCap) {
        err = "text_search cap=" + std::to_string(cap_v) + " out of range [m, " +
              std::to_string(kMaxTextSearchCap) + "] (" + label + ")";
        return false;
    }

    out.present = true;
    out.m = static_cast<size_t>(m_v);
    out.lo = static_cast<int>(lo_v);
    out.hi = static_cast<int>(hi_v);
    out.cap = static_cast<size_t>(cap_v);
    out.raw_spec = "text:m=" + std::to_string(m_v) + ",lo=" + std::to_string(lo_v) +
                   ",hi=" + std::to_string(hi_v) + ",cap=" + std::to_string(cap_v);
    return true;
}

inline bool parse_gen_tsv_stream(
    std::istream & in,
    const std::string & source_label,
    std::unordered_map<std::string, GenArmConfig> & out_map,
    std::string & err
) {
    out_map.clear();
    err.clear();

    std::string line;
    size_t lineno = 0;
    bool saw_header = false;

    auto split_tabs = [](const std::string & s) -> std::vector<std::string> {
        std::vector<std::string> cols;
        size_t pos = 0;
        while (pos <= s.size()) {
            const size_t tab = s.find('\t', pos);
            const std::string part = (tab == std::string::npos) ? s.substr(pos) : s.substr(pos, tab - pos);
            cols.push_back(detail::trim_ascii_ws(part));
            if (tab == std::string::npos) break;
            pos = tab + 1u;
        }
        return cols;
    };

    while (std::getline(in, line)) {
        ++lineno;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const size_t first_ns = line.find_first_not_of(" \t");
        if (first_ns == std::string::npos) continue;
        if (line[first_ns] == '#') continue;

        const std::vector<std::string> cols = split_tabs(line);
        if (cols.size() != 6u) {
            err = "gen.tsv line " + std::to_string(lineno) + " must have exactly 6 tab-separated columns "
                  "(arm_id, max_new, temperature, top_p, seed, text_search; got=" +
                  std::to_string(cols.size()) + ") (" + source_label + ")";
            return false;
        }

        if (!saw_header) {
            if (cols[0] != "arm_id" || cols[1] != "max_new" || cols[2] != "temperature" ||
                cols[3] != "top_p" || cols[4] != "seed" || cols[5] != "text_search") {
                err = "gen.tsv missing required header 'arm_id\\tmax_new\\ttemperature\\ttop_p\\tseed\\ttext_search' "
                      "at line " + std::to_string(lineno) + " (" + source_label + ")";
                return false;
            }
            saw_header = true;
            continue;
        }

        const std::string row_label = source_label + ":" + std::to_string(lineno);
        GenArmConfig cfg;
        cfg.arm_id = cols[0];
        if (!detail::is_safe_arm_id_gen(cfg.arm_id)) {
            err = "unsafe arm_id in gen.tsv (" + row_label + "): " + cfg.arm_id;
            return false;
        }
        uint64_t max_new_u64 = 0;
        if (!detail::parse_u64_strict(cols[1], max_new_u64) || max_new_u64 == 0u ||
            max_new_u64 > static_cast<uint64_t>((std::numeric_limits<size_t>::max)())) {
            err = "invalid max_new (must be integer >= 1) in gen.tsv (" + row_label + "): " + cols[1];
            return false;
        }
        cfg.max_new = static_cast<size_t>(max_new_u64);

        if (!detail::parse_finite_double_strict(cols[2], cfg.temperature) || cfg.temperature < 0.0) {
            err = "invalid temperature (must be finite >= 0) in gen.tsv (" + row_label + "): " + cols[2];
            return false;
        }
        if (!detail::parse_finite_double_strict(cols[3], cfg.top_p) ||
            cfg.top_p <= 0.0 || cfg.top_p > 1.0) {
            err = "invalid top_p (must be finite in (0, 1]) in gen.tsv (" + row_label + "): " + cols[3];
            return false;
        }
        if (!detail::parse_u64_strict(cols[4], cfg.seed)) {
            err = "invalid uint64 seed in gen.tsv (" + row_label + "): " + cols[4];
            return false;
        }
        if (!parse_text_search_spec(cols[5], row_label, cfg.text_search, err)) {
            return false;
        }
        if (!out_map.emplace(cfg.arm_id, std::move(cfg)).second) {
            err = "duplicate arm_id in gen.tsv (" + row_label + "): " + cols[0];
            return false;
        }
    }

    if (!saw_header) {
        err = "gen.tsv is empty or missing header (" + source_label + ")";
        return false;
    }
    if (out_map.empty()) {
        err = "gen.tsv contains 0 arm rows (" + source_label + ")";
        return false;
    }
    return true;
}

inline bool parse_gen_tsv_file(
    const std::string & path,
    std::unordered_map<std::string, GenArmConfig> & out_map,
    std::string & err
) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "cannot open --gen-file: " + path;
        return false;
    }
    return parse_gen_tsv_stream(f, path, out_map, err);
}

inline bool validate_gen_ctx_capacity(
    size_t probe_start,
    size_t prompt_len,
    size_t max_new,
    size_t n_ctx,
    const std::string & arm_id,
    std::string & err
) {
    if (prompt_len == 0u || max_new == 0u) {
        err = "arm=" + arm_id + " invalid prompt_len=" + std::to_string(prompt_len) +
              " or max_new=" + std::to_string(max_new);
        return false;
    }
    if (probe_start > n_ctx || prompt_len > n_ctx - probe_start ||
        max_new > n_ctx - probe_start - prompt_len) {
        err = "arm=" + arm_id + " insufficient --ctx for generation: probe_start(" +
              std::to_string(probe_start) + ") + prompt_tokens(" + std::to_string(prompt_len) +
              ") + max_new(" + std::to_string(max_new) + ") > ctx(" + std::to_string(n_ctx) + ")";
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Deterministic Token Sampling (Greedy tie->smallest ID, Temp + Top-p, 1 RNG draw/tok)
// ---------------------------------------------------------------------------

// Exact 53-bit IEEE-754 uniform double in [0.0, 1.0) consuming strictly ONE mt19937_64 draw.
inline double uniform_01_from_mt64(std::mt19937_64 & rng) noexcept {
    return static_cast<double>(rng() >> 11) * (1.0 / 9007199254740992.0);
}

// Compute pre-temperature log-probability of an arbitrary token `tid` given precomputed (max_logit, log_z).
inline bool eval_pretemp_logprob(
    const float * logits,
    int vocab,
    int32_t tid,
    double max_logit,
    double log_z,
    double & logprob_out,
    std::string & err
) {
    if (!logits || vocab <= 0 || tid < 0 || tid >= vocab) {
        err = "eval_pretemp_logprob: invalid logits or token_id=" + std::to_string(tid);
        return false;
    }
    const double l = static_cast<double>(logits[tid]);
    if (!std::isfinite(l) || !std::isfinite(max_logit) || !std::isfinite(log_z)) {
        err = "eval_pretemp_logprob: non-finite logit or normalization term";
        return false;
    }
    const double lp = l - (max_logit + log_z);
    if (!std::isfinite(lp)) {
        err = "eval_pretemp_logprob: computed logprob is non-finite";
        return false;
    }
    logprob_out = lp;
    return true;
}

// Full-sort reference helper (used both as exact fallback when high-prob mass < top_p
// and for bit-identity verification in `--self-test`).
inline bool sample_top_p_from_probs(
    const std::vector<double> & probs,
    double top_p,
    double u,
    bool allow_fast_cutoff,
    int32_t & chosen_out,
    std::string & err
) {
    const size_t n = probs.size();
    if (n == 0u || !std::isfinite(top_p) || top_p <= 0.0 || top_p > 1.0 ||
        !std::isfinite(u) || u < 0.0 || u >= 1.0) {
        err = "sample_top_p_from_probs: invalid arguments";
        return false;
    }

    struct Cand {
        double p;
        int32_t id;
    };
    auto cmp = [](const Cand & a, const Cand & b) noexcept {
        if (a.p != b.p) return a.p > b.p;
        return a.id < b.id;  // deterministic tie-break: smaller token id first
    };

    auto pick_from_sorted = [&](const std::vector<Cand> & sorted, size_t keep, double cum) -> int32_t {
        const double target = u * cum;
        double acc = 0.0;
        for (size_t i = 0; i < keep; ++i) {
            acc += sorted[i].p;
            if (target < acc) {
                return sorted[i].id;
            }
        }
        return sorted[keep - 1u].id;
    };

    // Fast path: collect all tokens with p >= kFastTopPCutoff; since every collected token
    // strictly precedes every uncollected token in descending order, if their cumulative sum
    // reaches >= top_p, the truncated nucleus and cumulative sum are 0-bit identical to full sort.
    if (allow_fast_cutoff && n >= kFastTopPMinVocab && top_p < 1.0) {
        std::vector<Cand> hi;
        hi.reserve(256u);
        for (size_t k = 0; k < n; ++k) {
            if (probs[k] >= kFastTopPCutoff) {
                hi.push_back(Cand{probs[k], static_cast<int32_t>(k)});
            }
        }
        if (!hi.empty()) {
            std::sort(hi.begin(), hi.end(), cmp);
            double cum = 0.0;
            size_t keep = 0;
            for (size_t i = 0; i < hi.size(); ++i) {
                cum += hi[i].p;
                keep = i + 1u;
                if (cum >= top_p) {
                    if (!std::isfinite(cum) || cum <= 0.0) {
                        err = "sample_top_p_from_probs: non-finite cumulative mass";
                        return false;
                    }
                    chosen_out = pick_from_sorted(hi, keep, cum);
                    return true;
                }
            }
        }
    }

    std::vector<Cand> all(n);
    for (size_t k = 0; k < n; ++k) {
        all[k] = Cand{probs[k], static_cast<int32_t>(k)};
    }
    std::sort(all.begin(), all.end(), cmp);
    double cum = 0.0;
    size_t keep = 0;
    for (size_t i = 0; i < n; ++i) {
        cum += all[i].p;
        keep = i + 1u;
        if (cum >= top_p) {
            break;
        }
    }
    if (keep == 0u || !std::isfinite(cum) || cum <= 0.0) {
        err = "sample_top_p_from_probs: empty nucleus or non-finite cumulative mass";
        return false;
    }
    chosen_out = pick_from_sorted(all, keep, cum);
    return true;
}

// largest logit (smallest id on a tie), z = sum exp(l - max), s = sum exp(l - max) * (l - max).
// This runs once per written token, over the whole vocabulary. The vector versions give the same id and maximum; z and s may
// differ from the plain loop by rounding only. The CPU decides at run time which version is used.
inline bool scan_logits_plain(const float * logits, int vocab, double & mx, int32_t & best_id, double & z, double & s, int & bad_id) {
    mx = -std::numeric_limits<double>::infinity();
    best_id = -1;
    bad_id = -1;
    z = 0.0;
    s = 0.0;
    for (int k = 0; k < vocab; ++k) {
        if (!std::isfinite(logits[k])) {
            bad_id = k;
            return false;
        }
        const double ld = static_cast<double>(logits[k]);
        if (ld > mx) {
            mx = ld;
            best_id = static_cast<int32_t>(k);
        }
    }
    for (int k = 0; k < vocab; ++k) {
        const double d = static_cast<double>(logits[k]) - mx;
        const double e = std::exp(d);
        z += e;
        s += e * d;
    }
    return true;
}

#if defined(X13_GEN_VECTOR) && !defined(_MSC_VER)
// exp(x) for x <= 0: x = n ln 2 + r, the series of exp(r) up to r^13, times 2^n. Below -708 the result is 0.
constexpr double kExpSeries[14] = {1.0, 1.0, 1.0 / 2, 1.0 / 6, 1.0 / 24, 1.0 / 120, 1.0 / 720, 1.0 / 5040, 1.0 / 40320, 1.0 / 362880,
                                   1.0 / 3628800, 1.0 / 39916800, 1.0 / 479001600, 1.0 / 6227020800.0};
constexpr double kExpLowest = -708.0, kExpLog2E = 1.4426950408889634, kExpLn2High = 6.93147180369123816490e-01, kExpLn2Low = 1.90821492927058770002e-10;

X13_GEN_AVX2 inline __m256d exp_avx2(__m256d x) {
    const __m256d lowest = _mm256_set1_pd(kExpLowest), zero = _mm256_cmp_pd(x, lowest, _CMP_LT_OQ);
    x = _mm256_max_pd(x, lowest);
    const __m256d n = _mm256_round_pd(_mm256_mul_pd(x, _mm256_set1_pd(kExpLog2E)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256d r = _mm256_fnmadd_pd(n, _mm256_set1_pd(kExpLn2Low), _mm256_fnmadd_pd(n, _mm256_set1_pd(kExpLn2High), x));
    __m256d p = _mm256_set1_pd(kExpSeries[13]);
    for (int i = 12; i >= 0; --i) {
        p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(kExpSeries[i]));
    }
    // n is added to the exponent bits: 2^52 + 2^51 puts it into the lowest bits, the shift moves it to the exponent
    const __m256i e = _mm256_slli_epi64(_mm256_castpd_si256(_mm256_add_pd(n, _mm256_set1_pd(6755399441055744.0))), 52);
    return _mm256_andnot_pd(zero, _mm256_castsi256_pd(_mm256_add_epi64(_mm256_castpd_si256(p), e)));
}

X13_GEN_AVX512 inline __m512d exp_avx512(__m512d x) {
    const __m512d lowest = _mm512_set1_pd(kExpLowest);
    const __mmask8 keep = _mm512_cmp_pd_mask(x, lowest, _CMP_GE_OQ);
    x = _mm512_max_pd(x, lowest);
    const __m512d n = _mm512_roundscale_pd(_mm512_mul_pd(x, _mm512_set1_pd(kExpLog2E)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m512d r = _mm512_fnmadd_pd(n, _mm512_set1_pd(kExpLn2Low), _mm512_fnmadd_pd(n, _mm512_set1_pd(kExpLn2High), x));
    __m512d p = _mm512_set1_pd(kExpSeries[13]);
    for (int i = 12; i >= 0; --i) {
        p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(kExpSeries[i]));
    }
    return _mm512_maskz_scalef_pd(keep, p, n);
}
#endif

#ifdef X13_GEN_VECTOR
X13_GEN_AVX512 inline bool scan_logits_avx512(const float * logits, int vocab, double & mx, int32_t & best_id, double & z, double & s, int & bad_id) {
    int k = 0;
    __m512 vm = _mm512_set1_ps(-std::numeric_limits<float>::infinity());
    __mmask16 bad = 0;
    for (; k + 16 <= vocab; k += 16) {
        const __m512 v = _mm512_loadu_ps(logits + k);
        bad = static_cast<__mmask16>(bad | _mm512_fpclass_ps_mask(v, 0x99));  // NaN, +inf, -inf
        vm = _mm512_max_ps(vm, v);
    }
    if (bad != 0) {
        return scan_logits_plain(logits, vocab, mx, best_id, z, s, bad_id);  // names the bad logit
    }
    float m = _mm512_reduce_max_ps(vm);
    for (; k < vocab; ++k) {
        if (!std::isfinite(logits[k])) {
            return scan_logits_plain(logits, vocab, mx, best_id, z, s, bad_id);
        }
        m = (std::max)(m, logits[k]);
    }
    best_id = -1;
    bad_id = -1;
    const __m512 vb = _mm512_set1_ps(m);
    for (k = 0; k + 16 <= vocab && best_id < 0; k += 16) {
        const unsigned eq = static_cast<unsigned>(_mm512_cmp_ps_mask(_mm512_loadu_ps(logits + k), vb, _CMP_EQ_OQ));
        if (eq != 0u) {
            best_id = k + static_cast<int32_t>(_tzcnt_u32(eq));
        }
    }
    for (; k < vocab && best_id < 0; ++k) {
        if (logits[k] == m) {
            best_id = k;
        }
    }
    mx = static_cast<double>(m);
    const __m512d vmx = _mm512_set1_pd(mx);
    __m512d vz = _mm512_setzero_pd(), vs = _mm512_setzero_pd();
    for (k = 0; k + 8 <= vocab; k += 8) {
        const __m512d d = _mm512_sub_pd(_mm512_cvtps_pd(_mm256_loadu_ps(logits + k)), vmx);
        const __m512d e = X13_GEN_EXP512(d);
        vz = _mm512_add_pd(vz, e);
        vs = _mm512_fmadd_pd(e, d, vs);
    }
    z = _mm512_reduce_add_pd(vz);
    s = _mm512_reduce_add_pd(vs);
    for (; k < vocab; ++k) {
        const double d = static_cast<double>(logits[k]) - mx;
        const double e = std::exp(d);
        z += e;
        s += e * d;
    }
    return true;
}

X13_GEN_AVX2 inline bool scan_logits_avx2(const float * logits, int vocab, double & mx, int32_t & best_id, double & z, double & s, int & bad_id) {
    int k = 0;
    const __m256 zero = _mm256_setzero_ps();
    __m256 vm = _mm256_set1_ps(-std::numeric_limits<float>::infinity());
    __m256 bad = zero;
    for (; k + 8 <= vocab; k += 8) {
        const __m256 v = _mm256_loadu_ps(logits + k);
        bad = _mm256_or_ps(bad, _mm256_cmp_ps(_mm256_sub_ps(v, v), zero, _CMP_NEQ_UQ));  // v - v is 0 only for finite numbers
        vm = _mm256_max_ps(vm, v);
    }
    if (_mm256_movemask_ps(bad) != 0) {
        return scan_logits_plain(logits, vocab, mx, best_id, z, s, bad_id);  // names the bad logit
    }
    alignas(32) float top[8];
    _mm256_store_ps(top, vm);
    float m = *std::max_element(top, top + 8);
    for (; k < vocab; ++k) {
        if (!std::isfinite(logits[k])) {
            return scan_logits_plain(logits, vocab, mx, best_id, z, s, bad_id);
        }
        m = (std::max)(m, logits[k]);
    }
    best_id = -1;
    bad_id = -1;
    const __m256 vb = _mm256_set1_ps(m);
    for (k = 0; k + 8 <= vocab && best_id < 0; k += 8) {
        const unsigned eq = static_cast<unsigned>(_mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(logits + k), vb, _CMP_EQ_OQ)));
        if (eq != 0u) {
            best_id = k + static_cast<int32_t>(_tzcnt_u32(eq));
        }
    }
    for (; k < vocab && best_id < 0; ++k) {
        if (logits[k] == m) {
            best_id = k;
        }
    }
    mx = static_cast<double>(m);
    const __m256d vmx = _mm256_set1_pd(mx);
    __m256d vz = _mm256_setzero_pd(), vs = _mm256_setzero_pd();
    for (k = 0; k + 4 <= vocab; k += 4) {
        const __m256d d = _mm256_sub_pd(_mm256_cvtps_pd(_mm_loadu_ps(logits + k)), vmx);
        const __m256d e = X13_GEN_EXP256(d);
        vz = _mm256_add_pd(vz, e);
        vs = _mm256_fmadd_pd(e, d, vs);
    }
    alignas(32) double az[4], as[4];
    _mm256_store_pd(az, vz);
    _mm256_store_pd(as, vs);
    z = az[0] + az[1] + az[2] + az[3];
    s = as[0] + as[1] + as[2] + as[3];
    for (; k < vocab; ++k) {
        const double d = static_cast<double>(logits[k]) - mx;
        const double e = std::exp(d);
        z += e;
        s += e * d;
    }
    return true;
}

// 2 = AVX-512 F + DQ, 1 = AVX2 + FMA, 0 = neither; the operating system must save the registers
inline int scan_level() {
    static const int level = [] {
#ifdef _MSC_VER
        int r[4];
        __cpuid(r, 0);
        const int top = r[0];
        __cpuid(r, 1);
        if (top < 7 || !(r[2] & (1 << 27)) || !(r[2] & (1 << 12)) || (_xgetbv(0) & 0x6) != 0x6) return 0;
        const bool wide = (_xgetbv(0) & 0xE6) == 0xE6;
        __cpuidex(r, 7, 0);
        if (wide && (r[1] & (1 << 16)) && (r[1] & (1 << 17))) return 2;
        return (r[1] & (1 << 5)) ? 1 : 0;
#else
        unsigned a = 0, b = 0, c = 0, d = 0, saved = 0, high = 0;
        if (!__get_cpuid(1, &a, &b, &c, &d) || !(c & (1u << 27)) || !(c & (1u << 12))) return 0;
        __asm__ __volatile__("xgetbv" : "=a"(saved), "=d"(high) : "c"(0));
        if ((saved & 0x6u) != 0x6u || !__get_cpuid_count(7, 0, &a, &b, &c, &d)) return 0;
        if ((saved & 0xE6u) == 0xE6u && (b & (1u << 16)) && (b & (1u << 17))) return 2;
        return (b & (1u << 5)) ? 1 : 0;
#endif
    }();
    return level;
}
#endif

inline bool scan_logits(const float * logits, int vocab, double & mx, int32_t & best_id, double & z, double & s, int & bad_id) {
#ifdef X13_GEN_VECTOR
    if (vocab >= 16) {
        const int level = scan_level();
        if (level == 2) return scan_logits_avx512(logits, vocab, mx, best_id, z, s, bad_id);
        if (level == 1) return scan_logits_avx2(logits, vocab, mx, best_id, z, s, bad_id);
    }
#endif
    return scan_logits_plain(logits, vocab, mx, best_id, z, s, bad_id);
}

inline bool sample_from_logits(
    const float * logits,
    int vocab,
    double temperature,
    double top_p,
    std::mt19937_64 & rng,
    SampleResult & out,
    std::string & err,
    bool allow_fast_cutoff = true
) {
    out = SampleResult{};
    err.clear();
    if (!logits || vocab <= 0) {
        err = "sample_from_logits: null logits or vocab <= 0";
        return false;
    }
    if (!std::isfinite(temperature) || temperature < 0.0) {
        err = "sample_from_logits: invalid temperature";
        return false;
    }
    if (!std::isfinite(top_p) || top_p <= 0.0 || top_p > 1.0) {
        err = "sample_from_logits: invalid top_p";
        return false;
    }

    // 1. Pre-temperature validation + exact argmax (smallest token id on tie) + entropy
    double mx = 0.0, z = 0.0, s = 0.0;
    int32_t best_id = -1;
    int bad_id = -1;
    if (!scan_logits(logits, vocab, mx, best_id, z, s, bad_id)) {
        err = "sample_from_logits: non-finite logit at vocab index " + std::to_string(bad_id);
        return false;
    }
    if (best_id < 0 || best_id >= vocab || !std::isfinite(mx)) {
        err = "sample_from_logits: failed computing argmax";
        return false;
    }

    if (!std::isfinite(z) || z <= 0.0 || !std::isfinite(s)) {
        err = "sample_from_logits: non-finite pre-temperature softmax denominator";
        return false;
    }
    const double log_z = std::log(z);
    const double entropy = log_z - s / z;
    if (!std::isfinite(log_z) || !std::isfinite(entropy)) {
        err = "sample_from_logits: non-finite log_z or entropy";
        return false;
    }

    int32_t chosen_id = best_id;
    if (temperature > 0.0) {
        const double inv_t = 1.0 / temperature;
        if (!std::isfinite(inv_t) || inv_t <= 0.0) {
            err = "sample_from_logits: temperature too small (1/T non-finite)";
            return false;
        }
        const double u = uniform_01_from_mt64(rng);  // strictly 1 RNG draw per generated token
        std::vector<double> probs(static_cast<size_t>(vocab));
        double sum_w = 0.0;
        for (int k = 0; k < vocab; ++k) {
            const double d = (static_cast<double>(logits[k]) - mx) * inv_t;
            const double w = std::exp(d);
            if (!std::isfinite(w)) {
                err = "sample_from_logits: non-finite temperature-scaled exp at vocab index " + std::to_string(k);
                return false;
            }
            probs[static_cast<size_t>(k)] = w;
            sum_w += w;
        }
        if (!std::isfinite(sum_w) || sum_w <= 0.0) {
            err = "sample_from_logits: non-finite temperature-scaled softmax sum";
            return false;
        }
        const double inv_sum = 1.0 / sum_w;
        for (int k = 0; k < vocab; ++k) {
            probs[static_cast<size_t>(k)] *= inv_sum;
        }
        if (!sample_top_p_from_probs(probs, top_p, u, allow_fast_cutoff, chosen_id, err)) {
            return false;
        }
    }

    double chosen_lp = 0.0;
    if (!eval_pretemp_logprob(logits, vocab, chosen_id, mx, log_z, chosen_lp, err)) {
        return false;
    }

    out.chosen_id = chosen_id;
    out.argmax_id = best_id;
    out.chosen_logprob = chosen_lp;
    out.entropy = entropy;
    out.max_logit = mx;
    out.log_z = log_z;
    return true;
}

// Validate extended sampling settings (top_k, min_p, presence_penalty).
inline bool validate_extra_sampling_config(
    int32_t top_k,
    double min_p,
    double presence_penalty,
    std::string & err
) {
    if (top_k < 0 || top_k > kMaxTopK) {
        err = "invalid top_k (expected integer in [0, 1000000]): " + std::to_string(top_k);
        return false;
    }
    if (!std::isfinite(min_p) || min_p < 0.0 || min_p >= 1.0) {
        err = "invalid min_p (expected finite double in [0, 1))";
        return false;
    }
    if (!std::isfinite(presence_penalty) || presence_penalty < 0.0 || presence_penalty > kMaxPresencePenalty) {
        err = "invalid presence_penalty (expected finite double in [0, 2])";
        return false;
    }
    return true;
}

// Extended Token Sampling (`top_k`, `min_p`, `presence_penalty`).
// When all 3 extended parameters are 0, delegates directly to the unchanged `sample_from_logits`
// for exact 0-bit parity in chosen token, logprob, entropy, and RNG state.
// Otherwise applies (all in double):
//   1. presence_penalty: l'(k) = l(k) - penalty * (seen[k] != 0 ? 1 : 0)
//   2. temperature == 0: argmax of l' (tie -> smallest token id), no RNG draw
//   3. temperature > 0: p = softmax(l' / temperature)
//   4. top_k > 0: keep top_k by descending p (tie -> smallest id), renormalize to sum 1
//   5. top_p: keep descending prefix until cumulative p >= top_p
//   6. min_p > 0: discard items with p < p_max * min_p (always keeping at least 1)
//   7. draw 1 uniform u in [0, 1) and select by cumulative mass < u * rem_sum
// Pre-penalty, pre-temperature `argmax_id`, `entropy`, `chosen_logprob`, `max_logit`, `log_z`
// are always computed from the raw `logits`.
inline bool sample_from_logits_ex(
    const float * logits,
    int vocab,
    double temperature,
    double top_p,
    int32_t top_k,
    double min_p,
    double presence_penalty,
    const uint8_t * seen_tokens,
    size_t seen_tokens_len,
    std::mt19937_64 & rng,
    SampleResult & out,
    std::string & err,
    bool allow_fast_cutoff = true
) {
    if (!validate_extra_sampling_config(top_k, min_p, presence_penalty, err)) {
        out = SampleResult{};
        return false;
    }
    if (top_k == 0 && min_p == 0.0 && presence_penalty == 0.0) {
        return sample_from_logits(logits, vocab, temperature, top_p, rng, out, err, allow_fast_cutoff);
    }

    out = SampleResult{};
    err.clear();
    if (!logits || vocab <= 0) {
        err = "sample_from_logits_ex: null logits or vocab <= 0";
        return false;
    }
    if (!std::isfinite(temperature) || temperature < 0.0) {
        err = "sample_from_logits_ex: invalid temperature";
        return false;
    }
    if (!std::isfinite(top_p) || top_p <= 0.0 || top_p > 1.0) {
        err = "sample_from_logits_ex: invalid top_p";
        return false;
    }
    if (presence_penalty > 0.0) {
        if (seen_tokens == nullptr) {
            if (seen_tokens_len != 0u) {
                err = "sample_from_logits_ex: null seen_tokens with non-zero length";
                return false;
            }
        } else if (seen_tokens_len != static_cast<size_t>(vocab)) {
            err = "sample_from_logits_ex: seen_tokens length mismatch";
            return false;
        }
    }

    const size_t n = static_cast<size_t>(vocab);

    // Pre-penalty, pre-temperature validation + exact argmax (tie -> smallest id) + entropy
    double mx = 0.0, z = 0.0, s = 0.0;
    int32_t best_id = -1;
    int bad_id = -1;
    if (!scan_logits(logits, vocab, mx, best_id, z, s, bad_id)) {
        err = "sample_from_logits_ex: non-finite logit at vocab index " + std::to_string(bad_id);
        return false;
    }
    if (best_id < 0 || best_id >= vocab || !std::isfinite(mx)) {
        err = "sample_from_logits_ex: failed computing argmax";
        return false;
    }

    if (!std::isfinite(z) || z <= 0.0 || !std::isfinite(s)) {
        err = "sample_from_logits_ex: non-finite pre-temperature softmax denominator";
        return false;
    }
    const double log_z = std::log(z);
    const double entropy = log_z - s / z;
    if (!std::isfinite(log_z) || !std::isfinite(entropy)) {
        err = "sample_from_logits_ex: non-finite log_z or entropy";
        return false;
    }

    // Step 1: Presence penalty on already-generated tokens (`l'(k)`)
    const bool apply_penalty = (presence_penalty > 0.0 && seen_tokens != nullptr);
    auto penalized_logit = [&](int k) noexcept -> double {
        double ld = static_cast<double>(logits[k]);
        if (apply_penalty && seen_tokens[static_cast<size_t>(k)] != 0u) {
            ld -= presence_penalty;
        }
        return ld;
    };

    double mx_p = mx;
    int32_t best_p_id = best_id;
    if (apply_penalty) {
        mx_p = -std::numeric_limits<double>::infinity();
        best_p_id = -1;
        for (int k = 0; k < vocab; ++k) {
            const double ld = penalized_logit(k);
            if (ld > mx_p) {
                mx_p = ld;
                best_p_id = static_cast<int32_t>(k);
            }
        }
        if (best_p_id < 0 || best_p_id >= vocab || !std::isfinite(mx_p)) {
            err = "sample_from_logits_ex: failed computing penalized argmax";
            return false;
        }
    }

    // Step 2: temperature == 0 -> argmax of l' (tie -> smallest id), no RNG draw
    int32_t chosen_id = best_p_id;
    if (temperature > 0.0) {
        // Step 3: p = softmax(l' / temperature), consuming strictly 1 RNG draw
        const double inv_t = 1.0 / temperature;
        if (!std::isfinite(inv_t) || inv_t <= 0.0) {
            err = "sample_from_logits_ex: temperature too small (1/T non-finite)";
            return false;
        }
        const double u = uniform_01_from_mt64(rng);
        std::vector<double> probs(n);
        double sum_w = 0.0;
        for (int k = 0; k < vocab; ++k) {
            const double d = (penalized_logit(k) - mx_p) * inv_t;
            const double w = std::exp(d);
            if (!std::isfinite(w)) {
                err = "sample_from_logits_ex: non-finite temperature-scaled exp at vocab index " +
                      std::to_string(k);
                return false;
            }
            probs[static_cast<size_t>(k)] = w;
            sum_w += w;
        }
        if (!std::isfinite(sum_w) || sum_w <= 0.0) {
            err = "sample_from_logits_ex: non-finite temperature-scaled softmax sum";
            return false;
        }
        const double inv_sum = 1.0 / sum_w;
        for (size_t k = 0; k < n; ++k) {
            probs[k] *= inv_sum;
        }

        struct Cand {
            double p;
            int32_t id;
        };
        auto cmp = [](const Cand & a, const Cand & b) noexcept {
            if (a.p != b.p) return a.p > b.p;
            return a.id < b.id;  // deterministic tie-break: smaller token id first
        };

        std::vector<Cand> cands;
        size_t keep = 0u;

        if (top_k > 0) {
            // Step 4: keep top_k candidates in descending p order (tie -> smaller id), renormalize to sum 1.
            // Because `cmp` is a strict total order on unique token ids, heap / nth_element selection
            // followed by sorting the K winners is 0-bit identical to sorting the full vocabulary.
            const size_t K = (std::min)(static_cast<size_t>(top_k), n);
            if (K < n && K <= 256u) {
                // Bounded size-K heap ordered by `cmp` (`cands.front()` is the worst among current top K).
                cands.resize(K);
                for (size_t k = 0; k < K; ++k) {
                    cands[k] = Cand{probs[k], static_cast<int32_t>(k)};
                }
                std::make_heap(cands.begin(), cands.end(), cmp);
                for (size_t k = K; k < n; ++k) {
                    const Cand cand{probs[k], static_cast<int32_t>(k)};
                    if (cmp(cand, cands.front())) {
                        std::pop_heap(cands.begin(), cands.end(), cmp);
                        cands.back() = cand;
                        std::push_heap(cands.begin(), cands.end(), cmp);
                    }
                }
                std::sort(cands.begin(), cands.end(), cmp);
            } else if (K < n) {
                cands.resize(n);
                for (size_t k = 0; k < n; ++k) {
                    cands[k] = Cand{probs[k], static_cast<int32_t>(k)};
                }
                std::nth_element(
                    cands.begin(),
                    cands.begin() + static_cast<std::ptrdiff_t>(K),
                    cands.end(),
                    cmp);
                cands.resize(K);
                std::sort(cands.begin(), cands.end(), cmp);
            } else {
                cands.resize(n);
                for (size_t k = 0; k < n; ++k) {
                    cands[k] = Cand{probs[k], static_cast<int32_t>(k)};
                }
                std::sort(cands.begin(), cands.end(), cmp);
            }

            double sum_k = 0.0;
            for (size_t i = 0; i < K; ++i) {
                sum_k += cands[i].p;
            }
            if (!std::isfinite(sum_k) || sum_k <= 0.0) {
                err = "sample_from_logits_ex: non-finite or non-positive top_k probability sum";
                return false;
            }
            for (size_t i = 0; i < K; ++i) {
                cands[i].p /= sum_k;
            }

            // Step 5: top_p on the renormalized top_k survivors
            double cum = 0.0;
            for (size_t i = 0; i < cands.size(); ++i) {
                cum += cands[i].p;
                keep = i + 1u;
                if (cum >= top_p) {
                    break;
                }
            }
            if (keep == 0u || !std::isfinite(cum) || cum <= 0.0) {
                err = "sample_from_logits_ex: empty nucleus or non-finite cumulative mass";
                return false;
            }
        } else {
            // top_k == 0 -> Step 5 (`top_p`), using exact 0-bit-identical fast cutoffs when possible
            bool ready = false;
            if (allow_fast_cutoff && n >= kFastTopPMinVocab && top_p < 1.0) {
                cands.reserve(256u);
                for (size_t k = 0; k < n; ++k) {
                    if (probs[k] >= kFastTopPCutoff) {
                        cands.push_back(Cand{probs[k], static_cast<int32_t>(k)});
                    }
                }
                if (!cands.empty()) {
                    std::sort(cands.begin(), cands.end(), cmp);
                    double cum = 0.0;
                    for (size_t i = 0; i < cands.size(); ++i) {
                        cum += cands[i].p;
                        keep = i + 1u;
                        if (cum >= top_p) {
                            if (!std::isfinite(cum) || cum <= 0.0) {
                                err = "sample_from_logits_ex: non-finite cumulative mass";
                                return false;
                            }
                            ready = true;
                            break;
                        }
                    }
                }
            }
            if (!ready && allow_fast_cutoff && min_p > 0.0) {
                // Any token with p < p_max * min_p will be discarded in Step 6; filtering down to
                // `{k : probs[k] >= p_max * min_p}` preserves the exact descending prefix of Step 5 + 6.
                const double thresh = probs[static_cast<size_t>(best_p_id)] * min_p;
                cands.clear();
                cands.reserve(256u);
                for (size_t k = 0; k < n; ++k) {
                    if (probs[k] >= thresh) {
                        cands.push_back(Cand{probs[k], static_cast<int32_t>(k)});
                    }
                }
                if (!cands.empty()) {
                    std::sort(cands.begin(), cands.end(), cmp);
                    double cum = 0.0;
                    for (size_t i = 0; i < cands.size(); ++i) {
                        cum += cands[i].p;
                        keep = i + 1u;
                        if (cum >= top_p) {
                            break;
                        }
                    }
                    if (keep == 0u || !std::isfinite(cum) || cum <= 0.0) {
                        err = "sample_from_logits_ex: empty nucleus or non-finite cumulative mass";
                        return false;
                    }
                    ready = true;
                }
            }
            if (!ready) {
                cands.resize(n);
                for (size_t k = 0; k < n; ++k) {
                    cands[k] = Cand{probs[k], static_cast<int32_t>(k)};
                }
                std::sort(cands.begin(), cands.end(), cmp);
                double cum = 0.0;
                for (size_t i = 0; i < cands.size(); ++i) {
                    cum += cands[i].p;
                    keep = i + 1u;
                    if (cum >= top_p) {
                        break;
                    }
                }
                if (keep == 0u || !std::isfinite(cum) || cum <= 0.0) {
                    err = "sample_from_logits_ex: empty nucleus or non-finite cumulative mass";
                    return false;
                }
            }
        }

        // Step 6: min_p > 0 -> discard items with p < p_max * min_p (always keeping at least 1)
        if (min_p > 0.0) {
            const double thresh = cands[0].p * min_p;
            size_t keep_minp = 1u;
            for (size_t i = 1u; i < keep; ++i) {
                if (cands[i].p < thresh) {
                    break;
                }
                keep_minp = i + 1u;
            }
            keep = keep_minp;
        }

        // Step 7: sample from remaining candidates proportional to p using u * rem_sum
        double rem_sum = 0.0;
        for (size_t i = 0; i < keep; ++i) {
            rem_sum += cands[i].p;
        }
        if (!std::isfinite(rem_sum) || rem_sum <= 0.0) {
            err = "sample_from_logits_ex: non-finite or non-positive remaining probability sum";
            return false;
        }
        const double target = u * rem_sum;
        double acc = 0.0;
        chosen_id = cands[keep - 1u].id;
        for (size_t i = 0; i < keep; ++i) {
            acc += cands[i].p;
            if (target < acc) {
                chosen_id = cands[i].id;
                break;
            }
        }
    }

    double chosen_lp = 0.0;
    if (!eval_pretemp_logprob(logits, vocab, chosen_id, mx, log_z, chosen_lp, err)) {
        return false;
    }

    out.chosen_id = chosen_id;
    out.argmax_id = best_id;
    out.chosen_logprob = chosen_lp;
    out.entropy = entropy;
    out.max_logit = mx;
    out.log_z = log_z;
    return true;
}

// ---------------------------------------------------------------------------
// Incremental Stop-String Matcher (handles cross-token and mid-UTF-8 splits)
// ---------------------------------------------------------------------------

class StopStringMatcher {
public:
    explicit StopStringMatcher(const std::vector<std::string> & stops = {}) : stops_(stops) {}

    void reset() {
        raw_bytes_.clear();
    }

    // Append raw piece bytes and return true iff any stop string now appears in `raw_bytes_`.
    // Tie-break on simultaneous matches: earliest start offset, then earliest index in `stops_`.
    bool append_and_check(const std::string & piece, std::string & matched_stop_out) {
        const size_t prev_len = raw_bytes_.size();
        raw_bytes_.append(piece);
        if (stops_.empty() || piece.empty()) {
            return false;
        }
        bool found = false;
        size_t best_pos = std::string::npos;
        size_t best_idx = 0u;
        for (size_t i = 0; i < stops_.size(); ++i) {
            const std::string & s = stops_[i];
            if (s.empty() || raw_bytes_.size() < s.size()) continue;
            const size_t start = (prev_len + 1u > s.size()) ? (prev_len + 1u - s.size()) : 0u;
            const size_t hit = raw_bytes_.find(s, start);
            if (hit != std::string::npos) {
                if (!found || hit < best_pos) {
                    found = true;
                    best_pos = hit;
                    best_idx = i;
                }
            }
        }
        if (found) {
            matched_stop_out = stops_[best_idx];
            return true;
        }
        return false;
    }

    const std::string & raw_bytes() const noexcept { return raw_bytes_; }
    std::string text_utf8() const { return sanitize_utf8(raw_bytes_); }

private:
    std::vector<std::string> stops_;
    std::string raw_bytes_;
};

// ---------------------------------------------------------------------------
// Online Text Page Search (frozen far index [2, far_hi), prompt replay check,
// and continuous LRU state from prompt into 1-token generation)
// ---------------------------------------------------------------------------

// Infer trailing recent-page window count ending at `eval_first_page - 1`, capped at 64
// so that at 131K (`eval_first_page == 1984`), even if TQ8 happens to select page 1919,
// `recent_pages` remains strictly 64 (`far = [2, 1920)` = pages 2..1919).
inline size_t infer_recent_pages_from_always(
    const std::vector<uint32_t> & always_pages,
    size_t eval_first_page
) noexcept {
    size_t tail = 0u;
    while (tail < eval_first_page) {
        const uint32_t target = static_cast<uint32_t>(eval_first_page - 1u - tail);
        if (!std::binary_search(always_pages.begin(), always_pages.end(), target)) {
            break;
        }
        ++tail;
    }
    if (tail >= kDefaultRecentPagesCap) {
        return kDefaultRecentPagesCap;
    }
    return tail;
}

class BaseTextIndexCache {
public:
    bool ensure_built(
        const int32_t * prefix_tokens,
        size_t prefix_len,
        size_t recent_pages,
        size_t sink_pages,
        size_t page_tokens,
        std::string & err
    ) {
        if (!prefix_tokens || prefix_len == 0u || page_tokens == 0u || (prefix_len % page_tokens) != 0u) {
            err = "BaseTextIndexCache: invalid prefix_tokens / page_tokens";
            return false;
        }
        const size_t np = prefix_len / page_tokens;
        if (recent_pages + sink_pages >= np) {
            err = "BaseTextIndexCache: no far pages available (np=" + std::to_string(np) +
                  " recent=" + std::to_string(recent_pages) + " sink=" + std::to_string(sink_pages) + ")";
            return false;
        }
        if (built_ &&
            built_prefix_len_ == prefix_len &&
            built_recent_pages_ == recent_pages &&
            built_sink_pages_ == sink_pages &&
            built_page_tokens_ == page_tokens) {
            return true;
        }

        idx_ = tat_text_index::TextPageIndex(recent_pages, sink_pages, page_tokens);
        idx_.reserve_tokens(prefix_len);
        idx_.append_batch(prefix_tokens, prefix_len);
        idx_.set_freeze_far(true);

        const uint32_t exp_far_lo = static_cast<uint32_t>(sink_pages);
        const uint32_t exp_far_hi = static_cast<uint32_t>(np - recent_pages);
        if (idx_.far_lo() != exp_far_lo || idx_.far_hi() != exp_far_hi || idx_.far_page_count() == 0u) {
            err = "BaseTextIndexCache: unexpected far range [" + std::to_string(idx_.far_lo()) +
                  "," + std::to_string(idx_.far_hi()) + ") expected [" +
                  std::to_string(exp_far_lo) + "," + std::to_string(exp_far_hi) + ")";
            built_ = false;
            return false;
        }
        built_ = true;
        built_prefix_len_ = prefix_len;
        built_recent_pages_ = recent_pages;
        built_sink_pages_ = sink_pages;
        built_page_tokens_ = page_tokens;
        return true;
    }

    bool is_built() const noexcept { return built_; }
    const tat_text_index::TextPageIndex & index() const noexcept { return idx_; }

    void clear() {
        idx_ = tat_text_index::TextPageIndex{};
        built_ = false;
        built_prefix_len_ = 0u;
        built_recent_pages_ = 0u;
        built_sink_pages_ = 0u;
        built_page_tokens_ = 0u;
    }

private:
    tat_text_index::TextPageIndex idx_;
    bool built_ = false;
    size_t built_prefix_len_ = 0u;
    size_t built_recent_pages_ = 0u;
    size_t built_sink_pages_ = 0u;
    size_t built_page_tokens_ = 0u;
};

inline std::string format_page_ranges_compact(const std::vector<uint32_t> & pages) {
    if (pages.empty()) return "-";
    std::string out;
    out.reserve(pages.size() * 5u);
    size_t i = 0;
    while (i < pages.size()) {
        size_t j = i;
        while (j + 1u < pages.size() && pages[j + 1u] == pages[j] + 1u) {
            ++j;
        }
        if (!out.empty()) out.push_back(',');
        out += std::to_string(pages[i]);
        if (i != j) {
            out.push_back('-');
            out += std::to_string(pages[j]);
        }
        i = j + 1u;
    }
    return out;
}

class OnlineTextSearchRunner {
public:
    bool init(
        const tat_text_index::TextPageIndex & base_idx,
        const TextSearchConfig & cfg,
        const int32_t * prefix_tokens,
        size_t prefix_len,
        const std::vector<uint32_t> & always_pages,
        const std::vector<uint32_t> * extra_banned_pages,
        const std::vector<uint32_t> * allowed_cands,
        std::string & err
    ) {
        err.clear();
        if (!cfg.present || !base_idx.far_frozen() || base_idx.far_page_count() == 0u ||
            !prefix_tokens || prefix_len == 0u) {
            err = "OnlineTextSearchRunner::init invalid config or unfrozen base index";
            return false;
        }
        base_idx_ = &base_idx;
        cfg_ = cfg;
        far_lo_ = base_idx.far_lo();
        far_hi_ = base_idx.far_hi();
        lru_ = tat_text_index::PageLruCache(cfg.cap);

        banned_.clear();
        banned_.reserve(far_hi_);
        for (uint32_t p : always_pages) {
            if (p >= far_lo_ && p < far_hi_) {
                banned_.add(p);
            }
        }
        if (extra_banned_pages != nullptr) {
            for (uint32_t p : *extra_banned_pages) {
                if (p >= far_lo_ && p < far_hi_) {
                    banned_.add(p);
                }
            }
        }
        allowed_cands_ = allowed_cands;

        // Seed suffix buffer with the last up to 7 tokens of the prefix document,
        // matching `TextPageIndex` over `prefix + prompt + generated` with `far_frozen_ == true`.
        suffix_buf_.clear();
        const size_t seed_n = (std::min)(prefix_len, tat_text_index::kMaxGramLen);
        suffix_buf_.reserve(seed_n + 1024u);
        for (size_t i = prefix_len - seed_n; i < prefix_len; ++i) {
            suffix_buf_.push_back(prefix_tokens[i]);
        }
        initialized_ = true;
        return true;
    }

    bool step_token(
        int32_t token_id,
        uint64_t & new_loads_out,
        std::vector<uint32_t> & vis_pages_out,
        std::string & err
    ) {
        new_loads_out = 0u;
        vis_pages_out.clear();
        if (!initialized_ || !base_idx_) {
            err = "OnlineTextSearchRunner::step_token called before init";
            return false;
        }
        suffix_buf_.push_back(token_id);
        const auto top = base_idx_->rank_scored_for_suffix(
            suffix_buf_.data(), suffix_buf_.size(), cfg_.m, cfg_.lo, &banned_, cfg_.hi);
        new_loads_out = static_cast<uint64_t>(lru_.update(top));
        vis_pages_out = lru_.sorted_pages();

        // Fail-closed invariant check on returned visible far pages
        for (size_t i = 0; i < vis_pages_out.size(); ++i) {
            const uint32_t q = vis_pages_out[i];
            if (q < far_lo_ || q >= far_hi_) {
                err = "OnlineTextSearchRunner returned page_id=" + std::to_string(q) +
                      " outside frozen far range [" + std::to_string(far_lo_) + "," +
                      std::to_string(far_hi_) + ")";
                return false;
            }
            if (banned_.contains(q)) {
                err = "OnlineTextSearchRunner returned banned/scaffold page_id=" + std::to_string(q);
                return false;
            }
            if (i > 0u && q <= vis_pages_out[i - 1u]) {
                err = "OnlineTextSearchRunner returned unsorted/duplicate page_id=" + std::to_string(q);
                return false;
            }
            if (allowed_cands_ != nullptr &&
                !std::binary_search(allowed_cands_->begin(), allowed_cands_->end(), q)) {
                err = "OnlineTextSearchRunner returned page_id=" + std::to_string(q) +
                      " outside allowed candidate pages";
                return false;
            }
        }
        return true;
    }

    // Replay prompt tokens [0..prompt_len-1] from scratch and verify EVERY row matches
    // `expected_row_fn(r)` exactly (0 mismatches). Warms `lru_` and `suffix_buf_` for generation.
    template <typename ExpectedRowFn>
    bool replay_and_verify_prompt(
        const int32_t * prompt_tokens,
        size_t prompt_len,
        ExpectedRowFn && expected_row_fn,
        size_t & rows_checked_out,
        uint64_t & last_row_loads_out,
        std::vector<uint32_t> & last_row_vis_out,
        std::string & err
    ) {
        rows_checked_out = 0u;
        last_row_loads_out = 0u;
        last_row_vis_out.clear();
        if (!initialized_ || !prompt_tokens || prompt_len == 0u) {
            err = "OnlineTextSearchRunner::replay_and_verify_prompt invalid state or empty prompt";
            return false;
        }
        std::vector<uint32_t> got;
        for (size_t r = 0; r < prompt_len; ++r) {
            uint64_t ld = 0u;
            if (!step_token(prompt_tokens[r], ld, got, err)) {
                err = "online text schedule replay failed at row " + std::to_string(r) + ": " + err;
                return false;
            }
            const std::vector<uint32_t> & exp = expected_row_fn(r);
            if (got != exp) {
                err = "ONLINE_SCHEDULE_MISMATCH at row=" + std::to_string(r) +
                      " expected=[" + format_page_ranges_compact(exp) + "] (n=" +
                      std::to_string(exp.size()) + ") got=[" + format_page_ranges_compact(got) +
                      "] (n=" + std::to_string(got.size()) + ")";
                return false;
            }
            rows_checked_out = r + 1u;
            last_row_loads_out = ld;
            if (r + 1u == prompt_len) {
                last_row_vis_out = got;
            }
        }
        return true;
    }

    uint32_t far_lo() const noexcept { return far_lo_; }
    uint32_t far_hi() const noexcept { return far_hi_; }
    size_t lru_size() const noexcept { return lru_.size(); }

private:
    const tat_text_index::TextPageIndex * base_idx_ = nullptr;
    TextSearchConfig cfg_;
    tat_text_index::PageMask banned_;
    tat_text_index::PageLruCache lru_;
    std::vector<int32_t> suffix_buf_;
    const std::vector<uint32_t> * allowed_cands_ = nullptr;
    uint32_t far_lo_ = 2u;
    uint32_t far_hi_ = 2u;
    bool initialized_ = false;
};

// ---------------------------------------------------------------------------
// Output Formatting: `<arm>\gen_text_pages.tsv` & `<arm>\gen.json` (`X13-GEN-v1`)
// ---------------------------------------------------------------------------

inline std::string build_gen_text_pages_tsv(
    const std::string & arm_id,
    size_t prompt_rows,
    const std::vector<uint32_t> & always_pages,
    const std::vector<std::vector<uint32_t>> & gen_rows_pages
) {
    std::ostringstream out;
    out << "# X13-GEN-TEXT-PAGES-v1\tarm_id=" << arm_id
        << "\tprompt_rows=" << prompt_rows
        << "\tgen_decoded_rows=" << gen_rows_pages.size() << "\n";
    out << "always\t" << format_page_ranges_compact(always_pages) << "\n";
    for (size_t t = 0; t < gen_rows_pages.size(); ++t) {
        out << (prompt_rows + t) << '\t' << format_page_ranges_compact(gen_rows_pages[t]) << "\n";
    }
    return out.str();
}

inline bool build_gen_json(
    const GenArmOutput & g,
    std::string & json_out,
    std::string & err
) {
    json_out.clear();
    err.clear();
    const size_t n = g.token_ids.size();
    if (g.logprob.size() != n || g.argmax_id.size() != n || g.entropy.size() != n ||
        g.text_loaded.size() != n || g.attn_loaded.size() != n ||
        g.visible_far_pages.size() != n || g.ms_per_token.size() != n) {
        err = "build_gen_json: per-token array length mismatch (n_generated=" + std::to_string(n) + ")";
        return false;
    }
    if (g.forced && (g.sampled_token_ids.size() != n || g.sampled_logprob.size() != n)) {
        err = "build_gen_json: forced sampled_* array length mismatch";
        return false;
    }
    if (!is_valid_utf8(g.text_utf8)) {
        err = "build_gen_json: text_utf8 is not valid UTF-8";
        return false;
    }
    if (g.has_stop_string && !is_valid_utf8(g.stop_string)) {
        err = "build_gen_json: stop_string is not valid UTF-8";
        return false;
    }
    if (g.online_schedule_mismatch != 0u) {
        err = "build_gen_json: refusing to emit gen.json with online_schedule_mismatch > 0";
        return false;
    }
    try {
        std::ostringstream js;
        js << "{"
           << "\"schema\":\"X13-GEN-v1\","
           << "\"arm_id\":" << json_escape_string(g.arm_id) << ","
           << "\"prompt_tokens\":" << g.prompt_tokens << ","
           << "\"max_new\":" << g.max_new << ","
           << "\"temperature\":" << json_format_double(g.temperature) << ","
           << "\"top_p\":" << json_format_double(g.top_p) << ","
           << "\"seed\":" << g.seed << ","
           << "\"n_generated\":" << n << ","
           << "\"stop_reason\":" << json_escape_string(g.stop_reason) << ","
           << "\"stop_string\":" << (g.has_stop_string ? json_escape_string(g.stop_string) : "null") << ","
           << "\"token_ids\":[";
        for (size_t i = 0; i < n; ++i) {
            if (i) js << ',';
            js << g.token_ids[i];
        }
        js << "],\"text\":" << json_escape_string(g.text_utf8) << ",\"logprob\":[";
        for (size_t i = 0; i < n; ++i) {
            if (i) js << ',';
            js << json_format_double(g.logprob[i]);
        }
        js << "],\"argmax_id\":[";
        for (size_t i = 0; i < n; ++i) {
            if (i) js << ',';
            js << g.argmax_id[i];
        }
        js << "],\"entropy\":[";
        for (size_t i = 0; i < n; ++i) {
            if (i) js << ',';
            js << json_format_double(g.entropy[i]);
        }
        js << "],\"text_loaded\":[";
        for (size_t i = 0; i < n; ++i) {
            if (i) js << ',';
            js << g.text_loaded[i];
        }
        js << "],\"attn_loaded\":[";
        for (size_t i = 0; i < n; ++i) {
            if (i) js << ',';
            js << g.attn_loaded[i];
        }
        js << "],\"visible_far_pages\":[";
        for (size_t i = 0; i < n; ++i) {
            if (i) js << ',';
            js << json_format_double(g.visible_far_pages[i]);
        }
        js << "],\"ms_per_token\":[";
        for (size_t i = 0; i < n; ++i) {
            if (i) js << ',';
            js << json_format_double(g.ms_per_token[i]);
        }
        js << "],\"online_schedule_rows_checked\":" << g.online_schedule_rows_checked
           << ",\"online_schedule_mismatch\":" << g.online_schedule_mismatch;
        if (g.forced) {
            js << ",\"forced\":true"
               << ",\"force_file\":" << json_escape_string(g.force_file)
               << ",\"force_sha256\":" << json_escape_string(g.force_sha256)
               << ",\"sampled_token_ids\":[";
            for (size_t i = 0; i < n; ++i) {
                if (i) js << ',';
                js << g.sampled_token_ids[i];
            }
            js << "],\"sampled_logprob\":[";
            for (size_t i = 0; i < n; ++i) {
                if (i) js << ',';
                js << json_format_double(g.sampled_logprob[i]);
            }
            js << "]";
        }
        js << "}\n";
        json_out = js.str();
        return true;
    } catch (const std::exception & ex) {
        err = std::string("build_gen_json failed: ") + ex.what();
        return false;
    }
}

inline std::string build_gen_summary_fragment_json(const GenArmOutput & g) {
    std::ostringstream oss;
    oss << "{"
        << "\"schema\":\"X13-GEN-v1\","
        << "\"n_generated\":" << g.token_ids.size() << ","
        << "\"max_new\":" << g.max_new << ","
        << "\"temperature\":" << json_format_double(g.temperature) << ","
        << "\"top_p\":" << json_format_double(g.top_p) << ","
        << "\"seed\":" << g.seed << ","
        << "\"stop_reason\":" << json_escape_string(g.stop_reason) << ","
        << "\"stop_string\":" << (g.has_stop_string ? json_escape_string(g.stop_string) : "null") << ","
        << "\"forced\":" << (g.forced ? "true" : "false") << ","
        << "\"online_schedule_rows_checked\":" << g.online_schedule_rows_checked << ","
        << "\"online_schedule_mismatch\":" << g.online_schedule_mismatch << ","
        << "\"gen_seconds\":" << json_format_double(g.gen_seconds) << ","
        << "\"gen_json_path\":" << json_escape_string(g.gen_json_path) << ","
        << "\"gen_json_sha256\":" << json_escape_string(g.gen_json_sha256) << ","
        << "\"gen_text_pages_file\":"
        << (g.gen_text_pages_file.empty() ? "null" : json_escape_string(g.gen_text_pages_file)) << ","
        << "\"gen_text_pages_sha256\":"
        << (g.gen_text_pages_sha256.empty() ? "null" : json_escape_string(g.gen_text_pages_sha256))
        << "}";
    return oss.str();
}

// ---------------------------------------------------------------------------
// Generic Autoregressive Generation Loop Driver (decoupled from llama/ggml)
//
// Alignment invariant (matches legacy batched scoring of `prompt + gen_tokens` 1-to-1):
//   - Before calling `run_generation_loop`, prompt rows `0 .. M-1` are already decoded,
//     producing `cur_logits` (logits of `prompt[M-1]`) and row `M-1`'s `init_text_loaded`,
//     `init_attn_loaded`, `init_visible_far_pages`.
//   - Step `t = 0`: samples `g_0` from `cur_logits`, records `g_0` together with row `M-1`'s
//     retrieval/visibility stats. If not stopped, feeds `g_0` as 1-token decode (row `M`),
//     producing `cur_logits` and row `M`'s retrieval/visibility stats for `g_1`.
//   - Step `t = G-1`: samples `g_{G-1}` from row `M + G - 2`'s logits, triggers stop
//     (`eog` / `stop_string` / `max_new` / `force_end`), and exits WITHOUT decoding `g_{G-1}`.
//   - Result: all 8 arrays in `gen.json` have exact length `G`, and `search_top.u16` /
//     `search_loaded.u16` have exact length `M + G - 1` (identical to batched `prompt + gen`).
// ---------------------------------------------------------------------------

struct SingleStepStats {
    uint64_t text_loaded = 0u;
    uint64_t attn_loaded = 0u;
    double visible_far_pages = 0.0;
    int32_t draft_tok = -1;  // the word already computed ahead for the next place (-1 = none)
};

template <typename IsEogFn, typename TokenToPieceFn, typename DecodeOneFn, typename NowSecFn>
inline bool run_generation_loop(
    const GenArmConfig & cfg,
    const GenStopsConfig & stops_cfg,
    size_t prompt_len,
    int vocab,
    std::vector<float> cur_logits,
    const SingleStepStats & prompt_last_stats,
    size_t online_rows_checked,
    OnlineTextSearchRunner * text_runner,
    IsEogFn && is_eog_fn,
    TokenToPieceFn && token_to_piece_fn,
    DecodeOneFn && decode_one_fn,
    NowSecFn && now_sec_fn,
    GenArmOutput & out,
    std::vector<std::vector<uint32_t>> & gen_text_rows_out,
    size_t & gen_decoded_rows_out,
    std::string & err
) {
    out = GenArmOutput{};
    gen_text_rows_out.clear();
    gen_decoded_rows_out = 0u;
    err.clear();

    if (vocab <= 0 || static_cast<int>(cur_logits.size()) != vocab || cfg.max_new == 0u) {
        err = "run_generation_loop: invalid vocab / cur_logits / max_new";
        return false;
    }
    if (!validate_extra_sampling_config(cfg.top_k, cfg.min_p, cfg.presence_penalty, err)) {
        err = "run_generation_loop: " + err;
        return false;
    }

    out.present = true;
    out.arm_id = cfg.arm_id;
    out.prompt_tokens = prompt_len;
    out.max_new = cfg.max_new;
    out.temperature = cfg.temperature;
    out.top_p = cfg.top_p;
    out.seed = cfg.seed;
    out.online_schedule_rows_checked = online_rows_checked;
    out.online_schedule_mismatch = 0u;
    out.forced = cfg.has_force;
    out.force_file = cfg.force_file;
    out.force_sha256 = cfg.force_sha256;

    const size_t step_limit = cfg.has_force
        ? (std::min)(cfg.max_new, cfg.force_tokens.size())
        : cfg.max_new;
    if (step_limit == 0u) {
        err = "run_generation_loop: effective step_limit is 0";
        return false;
    }

    out.token_ids.reserve(step_limit);
    out.logprob.reserve(step_limit);
    out.argmax_id.reserve(step_limit);
    out.entropy.reserve(step_limit);
    out.text_loaded.reserve(step_limit);
    out.attn_loaded.reserve(step_limit);
    out.visible_far_pages.reserve(step_limit);
    out.ms_per_token.reserve(step_limit);
    if (cfg.has_force) {
        out.sampled_token_ids.reserve(step_limit);
        out.sampled_logprob.reserve(step_limit);
    }

    std::mt19937_64 rng(cfg.seed);
    StopStringMatcher stop_matcher(stops_cfg.strings);
    std::vector<uint8_t> seen_tokens;
    if (cfg.presence_penalty > 0.0) {
        seen_tokens.assign(static_cast<size_t>(vocab), static_cast<uint8_t>(0));
    }

    SingleStepStats step_stats = prompt_last_stats;
    double step_decode_ms = 0.0;
    const double t_loop0 = now_sec_fn();

    for (size_t t = 0; t < step_limit; ++t) {
        const double t_samp0 = now_sec_fn();
        SampleResult sr;
        if (!sample_from_logits_ex(
                cur_logits.data(), vocab, cfg.temperature, cfg.top_p,
                cfg.top_k, cfg.min_p, cfg.presence_penalty,
                seen_tokens.empty() ? nullptr : seen_tokens.data(), seen_tokens.size(),
                rng, sr, err)) {
            err = "generation step=" + std::to_string(t) + " sampling failed: " + err;
            return false;
        }
        const double samp_ms = (now_sec_fn() - t_samp0) * 1000.0;
        const double total_step_ms = step_decode_ms + samp_ms;
        if (!std::isfinite(total_step_ms) || total_step_ms < 0.0 ||
            !std::isfinite(step_stats.visible_far_pages) || step_stats.visible_far_pages < 0.0) {
            err = "generation step=" + std::to_string(t) + " non-finite or negative step metric";
            return false;
        }

        int32_t tok_to_use = sr.chosen_id;
        double tok_lp = sr.chosen_logprob;
        if (cfg.accept_ratio > 0.0 && cfg.temperature == 0.0 && cfg.presence_penalty == 0.0 && !cfg.has_force &&
            step_stats.draft_tok >= 0 && step_stats.draft_tok < vocab && step_stats.draft_tok != tok_to_use &&
            (cfg.strict_tok == nullptr || (!(*cfg.strict_tok)[static_cast<size_t>(step_stats.draft_tok)] && !(*cfg.strict_tok)[static_cast<size_t>(tok_to_use)])) &&
            std::exp(static_cast<double>(cur_logits[static_cast<size_t>(step_stats.draft_tok)]) - sr.max_logit) >= cfg.accept_ratio) {
            tok_to_use = step_stats.draft_tok;
            out.loose_accepted++;
            if (!eval_pretemp_logprob(cur_logits.data(), vocab, tok_to_use, sr.max_logit, sr.log_z, tok_lp, err)) {
                err = "generation step=" + std::to_string(t) + " accepted draft logprob failed: " + err;
                return false;
            }
        }
        if (cfg.has_force) {
            tok_to_use = cfg.force_tokens[t];
            if (!eval_pretemp_logprob(
                    cur_logits.data(), vocab, tok_to_use, sr.max_logit, sr.log_z, tok_lp, err)) {
                err = "generation step=" + std::to_string(t) + " forced token logprob failed: " + err;
                return false;
            }
            out.sampled_token_ids.push_back(sr.chosen_id);
            out.sampled_logprob.push_back(sr.chosen_logprob);
        }

        out.token_ids.push_back(tok_to_use);
        if (!seen_tokens.empty() && tok_to_use >= 0 && tok_to_use < vocab) {
            seen_tokens[static_cast<size_t>(tok_to_use)] = static_cast<uint8_t>(1);
        }
        out.logprob.push_back(tok_lp);
        out.argmax_id.push_back(sr.argmax_id);
        out.entropy.push_back(sr.entropy);
        out.text_loaded.push_back(step_stats.text_loaded);
        out.attn_loaded.push_back(step_stats.attn_loaded);
        out.visible_far_pages.push_back(step_stats.visible_far_pages);
        out.ms_per_token.push_back(total_step_ms);

        const bool is_eog = is_eog_fn(tok_to_use);
        std::string piece;
        if (!is_eog) {
            if (!token_to_piece_fn(tok_to_use, piece, err)) {
                err = "generation step=" + std::to_string(t) + " token_to_piece failed: " + err;
                return false;
            }
        }
        std::string hit_stop;
        const bool hit_stop_str = (!piece.empty()) && stop_matcher.append_and_check(piece, hit_stop);

        if (!cfg.has_force) {
            if (is_eog) {
                out.stop_reason = "eog";
                out.has_stop_string = false;
                break;
            }
            if (hit_stop_str) {
                out.stop_reason = "stop_string";
                out.has_stop_string = true;
                out.stop_string = hit_stop;
                break;
            }
        }
        if (t + 1u == step_limit) {
            out.stop_reason = (cfg.has_force && cfg.force_tokens.size() < cfg.max_new)
                ? "force_end"
                : "max_new";
            out.has_stop_string = false;
            break;
        }

        // Feed `tok_to_use` as a 1-token batch to obtain logits for token `t + 1`
        const double t_dec0 = now_sec_fn();
        uint64_t next_text_loaded = 0u;
        std::vector<uint32_t> cur_text_vis;
        const std::vector<uint32_t> * text_vis_ptr = nullptr;
        if (text_runner != nullptr) {
            if (!text_runner->step_token(tok_to_use, next_text_loaded, cur_text_vis, err)) {
                err = "generation step=" + std::to_string(t) + " text search failed: " + err;
                return false;
            }
            gen_text_rows_out.push_back(cur_text_vis);
            text_vis_ptr = &cur_text_vis;
        }

        SingleStepStats next_stats;
        next_stats.text_loaded = next_text_loaded;
        if (!decode_one_fn(t, tok_to_use, text_vis_ptr, cur_logits, next_stats, err)) {
            err = "generation step=" + std::to_string(t) + " 1-token decode failed: " + err;
            return false;
        }
        if (static_cast<int>(cur_logits.size()) != vocab) {
            err = "generation step=" + std::to_string(t) + " decode returned wrong logits size";
            return false;
        }
        step_decode_ms = (now_sec_fn() - t_dec0) * 1000.0;
        step_stats = next_stats;
        gen_decoded_rows_out = t + 1u;
    }

    out.text_utf8 = stop_matcher.text_utf8();
    out.gen_seconds = now_sec_fn() - t_loop0;
    if (!std::isfinite(out.gen_seconds) || out.gen_seconds < 0.0) {
        err = "run_generation_loop: non-finite gen_seconds";
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Built-in Self-Tests (invoked by `gprep_stream.exe --self-test`)
// Covers all required cases:
//   (1) Token sampling: greedy tie->smallest id, exact top_p boundary, fast vs full
//       sort 0-bit parity, seed reproducibility (1 RNG draw/tok), pre-temp logprob,
//       non-finite fail-closed.
//   (2) Stop strings & UTF-8: cross-token stop match, mid-UTF-8 split stop match,
//       trailing incomplete UTF-8 truncation sanitization, `stops.json` raw UTF-8 +
//       `\uXXXX` parsing & fail-closed rejections.
//   (3) Online TextPageIndex replay & LRU continuation (prompt -> generated tokens),
//       frozen far range (generated tokens never indexed), scaffold exclusion,
//       and fail-closed on 1-page schedule mismatch.
//   (4) `gen.tsv` parser, `n_ctx` capacity check, forced-token loop + `gen.json` /
//       `gen_text_pages.tsv` round-check.
// ---------------------------------------------------------------------------

inline bool run_gen_self_tests(std::string & err) {
    err.clear();

    // (1) Token sampling: tie-breaking, top_p boundary, fast-path parity, seed reproducibility, NaN reject
    {
        // (1a) Greedy tie-break: smallest token id wins (id=1 vs id=3 both == 5.0f)
        const std::vector<float> tied = {1.0f, 5.0f, 3.0f, 5.0f, -2.0f};
        std::mt19937_64 rng(42u);
        SampleResult sr;
        if (!sample_from_logits(tied.data(), static_cast<int>(tied.size()), 0.0, 0.95, rng, sr, err) ||
            sr.chosen_id != 1 || sr.argmax_id != 1) {
            err = "gen selftest (1a) greedy tie-break failed: " + err;
            return false;
        }
        // Verify exact pre-temperature logprob matches manual calculation
        const double z_ref = std::exp(-4.0) + 1.0 + std::exp(-2.0) + 1.0 + std::exp(-7.0);
        const double lp_ref = -std::log(z_ref);
        if (std::fabs(sr.chosen_logprob - lp_ref) > 1e-12 || !std::isfinite(sr.entropy) || sr.entropy <= 0.0) {
            err = "gen selftest (1a) pre-temp logprob/entropy mismatch";
            return false;
        }

#ifdef X13_GEN_VECTOR
        // (1a2) The vector versions of the scan: the same answer, id, maximum and bad logit as the plain loop, sums equal up to rounding
        {
            for (const float far : {-1.0f, -50.0f, -700.0f, -707.9f, -708.1f, -745.0f, -5000.0f, -1e30f}) {  // sums of very unlikely tokens
                std::vector<float> v(33u, far);
                v[17] = 0.0f;
                double m0 = 0.0, z0 = 0.0, s0 = 0.0;
                int32_t i0 = -1;
                int b0 = -1;
                if (!scan_logits_plain(v.data(), 33, m0, i0, z0, s0, b0)) return false;
                for (int level = 1; level <= scan_level(); ++level) {
                    double m1 = 0.0, z1 = 0.0, s1 = 0.0;
                    int32_t i1 = -1;
                    int b1 = -1;
                    if (!(level == 2 ? scan_logits_avx512 : scan_logits_avx2)(v.data(), 33, m1, i1, z1, s1, b1) || i1 != 17 || m1 != 0.0 ||
                        std::fabs(z1 - z0) > 1e-14 * z0 || std::fabs(s1 - s0) > 1e-13 * std::fabs(s0) + 1e-300) {
                        err = "gen selftest (1a2) vector exp differs: version " + std::to_string(level) + ", logit " + std::to_string(far);
                        return false;
                    }
                }
            }
            using ScanFn = bool (*)(const float *, int, double &, int32_t &, double &, double &, int &);
            const ScanFn versions[3] = {scan_logits_plain, scan_logits_avx2, scan_logits_avx512};
            const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
            std::mt19937_64 r2(7u);
            for (int n = 1; n <= 1200; n += (n < 80 ? 1 : 97)) {
                for (int kind = 0; kind < 7; ++kind) {
                    std::vector<float> v(static_cast<size_t>(n));
                    for (float & x : v) {
                        x = static_cast<float>(static_cast<double>(r2() % 4000001u) * 1e-5 - 30.0);
                    }
                    const size_t i0 = static_cast<size_t>(r2() % static_cast<uint64_t>(n)), i1 = static_cast<size_t>(r2() % static_cast<uint64_t>(n));
                    if (kind == 1) { v[i0] = 12.0f; v[i1] = 12.0f; }
                    if (kind == 2) { v[i0] = inf; }
                    if (kind == 3) { v[i0] = -inf; }
                    if (kind == 4) { v[i0] = nan; }
                    if (kind == 5) { v[i0] = nan; v[i1] = -inf; }
                    if (kind == 6) { std::fill(v.begin(), v.end(), -3.5f); }
                    double mx0 = 0.0, z0 = 0.0, s0 = 0.0;
                    int32_t id0 = -1;
                    int bad0 = -1;
                    const bool ok0 = scan_logits_plain(v.data(), n, mx0, id0, z0, s0, bad0);
                    for (int level = 1; level <= scan_level(); ++level) {
                        double mx1 = 0.0, z1 = 0.0, s1 = 0.0;
                        int32_t id1 = -1;
                        int bad1 = -1;
                        const bool ok1 = versions[level](v.data(), n, mx1, id1, z1, s1, bad1);
                        if (ok1 != ok0 || bad1 != bad0 ||
                            (ok0 && (id1 != id0 || mx1 != mx0 || std::fabs(z1 - z0) > 1e-12 * z0 || std::fabs(s1 - s0) > 1e-12 * (std::fabs(s0) + 1.0)))) {
                            err = "gen selftest (1a2) vector scan differs from the plain loop: version " + std::to_string(level) + ", " +
                                  std::to_string(n) + " logits, kind " + std::to_string(kind);
                            return false;
                        }
                    }
                }
            }
        }
#endif

        // (1b) Exact top_p boundaries: probs = [0.6, 0.3, 0.1]
        //   top_p = 0.6     -> nucleus {0}
        //   top_p = 0.6001  -> nucleus {0, 1}
        //   top_p = 0.9     -> nucleus {0, 1}
        //   top_p = 0.9001  -> nucleus {0, 1, 2}
        const std::vector<double> p3 = {0.6, 0.3, 0.1};
        int32_t cid = -1;
        // With top_p=0.6, even u=0.9999 MUST pick 0
        if (!sample_top_p_from_probs(p3, 0.6, 0.9999, false, cid, err) || cid != 0) {
            err = "gen selftest (1b) top_p=0.6 failed to restrict to token 0";
            return false;
        }
        // With top_p=0.6001 (cum=0.9): u=0.99 -> target=0.891 -> picks token 1 (NEVER token 2!)
        if (!sample_top_p_from_probs(p3, 0.6001, 0.99, false, cid, err) || cid != 1) {
            err = "gen selftest (1b) top_p=0.6001 u=0.99 expected token 1";
            return false;
        }
        // With top_p=0.9 (cum=0.9): u=0.9999 -> still picks token 1 (NEVER token 2!)
        // (0.6 + 0.3 is 0.8999999999999999 in double, so the exact-boundary case uses dyadic probabilities)
        const std::vector<double> p3x = {0.5, 0.375, 0.125};
        if (!sample_top_p_from_probs(p3x, 0.875, 0.9999, false, cid, err) || cid != 1) {
            err = "gen selftest (1b) top_p=0.9 u=0.9999 expected token 1";
            return false;
        }
        // With top_p=0.9001 (cum=1.0): u=0.95 -> target=0.95 -> picks token 2!
        if (!sample_top_p_from_probs(p3, 0.9001, 0.95, false, cid, err) || cid != 2) {
            err = "gen selftest (1b) top_p=0.9001 u=0.95 expected token 2";
            return false;
        }

        // (1c) Fast-cutoff vs full-sort 0-bit parity on vocab=2048 (peaked + flat + ties)
        std::vector<float> big_logits(2048u, -30.0f);
        big_logits[7] = 10.0f;
        big_logits[13] = 10.0f;  // tie with 7
        big_logits[99] = 9.5f;
        big_logits[500] = 8.8f;
        big_logits[1234] = 8.1f;
        for (double tp : {0.5, 0.95, 1.0}) {
            std::mt19937_64 r_fast(20261226u);
            std::mt19937_64 r_full(20261226u);
            for (int iter = 0; iter < 64; ++iter) {
                SampleResult s_fast, s_full;
                if (!sample_from_logits(big_logits.data(), 2048, 0.6, tp, r_fast, s_fast, err, true) ||
                    !sample_from_logits(big_logits.data(), 2048, 0.6, tp, r_full, s_full, err, false) ||
                    s_fast.chosen_id != s_full.chosen_id ||
                    s_fast.argmax_id != s_full.argmax_id ||
                    s_fast.chosen_logprob != s_full.chosen_logprob ||
                    s_fast.entropy != s_full.entropy) {
                    err = "gen selftest (1c) fast vs full sort mismatch at tp=" + std::to_string(tp);
                    return false;
                }
            }
        }
        // Pre-temperature logprob invariance across temperatures (when same token picked or checked directly)
        {
            std::mt19937_64 r1(12345u), r2(12345u);
            SampleResult s1, s2;
            if (!sample_from_logits(big_logits.data(), 2048, 0.6, 0.95, r1, s1, err) ||
                !sample_from_logits(big_logits.data(), 2048, 0.6, 0.95, r2, s2, err) ||
                s1.chosen_id != s2.chosen_id || r1() != r2()) {
                err = "gen selftest (1c) seed reproducibility or 1-draw-per-token failed";
                return false;
            }
            // Verify pre-temp logprob at temp=0.6 equals exact pre-temp logprob from temp=0.0
            std::mt19937_64 r0(1u);
            SampleResult s0;
            double lp_check = 0.0;
            if (!sample_from_logits(big_logits.data(), 2048, 0.0, 1.0, r0, s0, err) ||
                !eval_pretemp_logprob(big_logits.data(), 2048, s1.chosen_id, s0.max_logit, s0.log_z, lp_check, err) ||
                std::fabs(lp_check - s1.chosen_logprob) > 1e-15) {
                err = "gen selftest (1c) logprob was not pre-temperature";
                return false;
            }
        }

        // (1d) Non-finite logit fail-closed
        {
            std::vector<float> bad = {1.0f, std::numeric_limits<float>::quiet_NaN(), 2.0f};
            std::mt19937_64 r(1u);
            SampleResult sbad;
            if (sample_from_logits(bad.data(), 3, 0.6, 0.95, r, sbad, err)) {
                err = "gen selftest (1d) accepted NaN logit";
                return false;
            }
            bad[1] = std::numeric_limits<float>::infinity();
            if (sample_from_logits(bad.data(), 3, 0.0, 1.0, r, sbad, err)) {
                err = "gen selftest (1d) accepted +Inf logit";
                return false;
            }
        }
    }

    // (2) Stop strings (cross-token, mid-UTF-8 split, truncated trailing UTF-8) & stops.json parser
    {
        // "（以上）" = \xEF\xBC\x88 \xE4\xBB\xA5 \xE4\xB8\x8A \xEF\xBC\x89
        // "\n問：" = \n \xE5\x95\x8F \xEF\xBC\x9A
        const std::string stop_ijou = "\xEF\xBC\x88\xE4\xBB\xA5\xE4\xB8\x8A\xEF\xBC\x89";
        const std::string stop_toi  = "\n\xE5\x95\x8F\xEF\xBC\x9A";
        const std::string stop_dash = "\n---";

        // (2a) Parse stops.json with BOTH raw UTF-8 and \uXXXX escapes
        {
            const std::string j_raw =
                "{\"schema\":\"X13-STOPS-v1\",\"strings\":[\"" + stop_ijou + "\",\"\\n\xE5\x95\x8F\xEF\xBC\x9A\",\"\\n---\",\"\\n\xE2\x97\x8B\"]}";
            const std::string j_esc =
                "{\"schema\":\"X13-STOPS-v1\",\"strings\":[\"\\uff08\\u4ee5\\u4e0a\\uff09\",\"\\n\\u554f\\uff1a\",\"\\n---\",\"\\n\\u25cb\"]}";
            GenStopsConfig c_raw, c_esc;
            if (!parse_stops_json_string(j_raw, "st_raw", c_raw, err) ||
                !parse_stops_json_string(j_esc, "st_esc", c_esc, err) ||
                c_raw.strings != c_esc.strings || c_raw.strings.size() != 4u ||
                c_raw.strings[0] != stop_ijou || c_raw.strings[1] != stop_toi) {
                err = "gen selftest (2a) stops.json raw vs \\uXXXX parse mismatch: " + err;
                return false;
            }
            // Reject wrong schema, empty stop string, bad JSON
            GenStopsConfig c_bad;
            for (const std::string & bad_j : {
                     std::string("{\"schema\":\"WRONG\",\"strings\":[\"a\"]}"),
                     std::string("{\"schema\":\"X13-STOPS-v1\",\"strings\":[\"\"]}"),
                     std::string("{\"schema\":\"X13-STOPS-v1\"}"),
                     std::string("{\"schema\":\"X13-STOPS-v1\",\"strings\":[\"a\"]} trailing"),
                 }) {
                if (parse_stops_json_string(bad_j, "st_bad", c_bad, err)) {
                    err = "gen selftest (2a) accepted invalid stops.json: " + bad_j;
                    return false;
                }
            }
        }

        // (2b) Cross-token stop match ("（" + "以上" + "）")
        {
            StopStringMatcher sm({stop_ijou, stop_toi, stop_dash});
            std::string hit;
            if (sm.append_and_check("abc", hit) ||
                sm.append_and_check("\xEF\xBC\x88", hit) ||
                sm.append_and_check("\xE4\xBB\xA5\xE4\xB8\x8A", hit) ||
                !sm.append_and_check("\xEF\xBC\x89", hit) ||
                hit != stop_ijou ||
                sm.text_utf8() != ("abc" + stop_ijou)) {
                err = "gen selftest (2b) cross-token stop string failed";
                return false;
            }
        }

        // (2c) Mid-UTF-8 byte-split across tokens ("\xEF\xBC" | "\x88\xE4" | "\xBB\xA5\xE4\xB8" | "\x8A\xEF\xBC\x89")
        {
            StopStringMatcher sm({stop_ijou, stop_toi});
            std::string hit;
            if (sm.append_and_check("X\xEF\xBC", hit) ||
                sm.append_and_check("\x88\xE4", hit) ||
                sm.append_and_check("\xBB\xA5\xE4\xB8", hit) ||
                !sm.append_and_check("\x8A\xEF\xBC\x89", hit) ||
                hit != stop_ijou ||
                !is_valid_utf8(sm.text_utf8()) ||
                sm.text_utf8() != ("X" + stop_ijou)) {
                err = "gen selftest (2c) mid-UTF-8 split stop string failed";
                return false;
            }
        }

        // (2d) Truncated trailing UTF-8 at max_new: must NOT crash/emit invalid UTF-8
        {
            StopStringMatcher sm({stop_ijou});
            std::string hit;
            if (sm.append_and_check("OK\xE4\xBB", hit)) {
                err = "gen selftest (2d) false stop match on truncated UTF-8";
                return false;
            }
            const std::string sanitized = sm.text_utf8();
            if (!is_valid_utf8(sanitized) || sanitized != "OK\xEF\xBF\xBD") {
                err = "gen selftest (2d) truncated UTF-8 sanitization mismatch";
                return false;
            }
        }
    }

    // (3) Online TextPageIndex prompt replay + LRU continuation into generation + mismatch fail-closed
    {
        const size_t PT = 64u;
        const size_t n_pages = 20u;     // sink=0..1, far=2..15, recent=16..19
        const size_t prefix_len = n_pages * PT;
        std::mt19937 rng32(987654u);
        std::vector<int32_t> prefix(prefix_len);
        for (size_t i = 0; i < prefix_len; ++i) {
            prefix[i] = static_cast<int32_t>(rng32() % 40u);
        }
        // Inject distinct signature 3-grams on far pages 4, 7, 12 and scaffold page 6
        prefix[4u * PT + 10u] = 1001; prefix[4u * PT + 11u] = 1002; prefix[4u * PT + 12u] = 1003;
        prefix[6u * PT + 10u] = 2001; prefix[6u * PT + 11u] = 2002; prefix[6u * PT + 12u] = 2003; // scaffold (banned!)
        prefix[7u * PT + 10u] = 3001; prefix[7u * PT + 11u] = 3002; prefix[7u * PT + 12u] = 3003;
        prefix[12u * PT + 10u] = 4001; prefix[12u * PT + 11u] = 4002; prefix[12u * PT + 12u] = 4003;

        const std::vector<uint32_t> always_pages = {0u, 1u, 6u, 11u, 16u, 17u, 18u, 19u}; // scaffold={6,11}, recent=16..19
        const size_t inf_recent = infer_recent_pages_from_always(always_pages, n_pages);
        if (inf_recent != 4u) {
            err = "gen selftest (3) infer_recent_pages_from_always expected 4";
            return false;
        }
        // Also verify 131K TQ8-at-1919 boundary: tail=65 MUST cap recent at 64 so far=[2, 1920)
        std::vector<uint32_t> always_131k = {0u, 1u, 18u, 1919u};
        for (uint32_t p = 1920u; p < 1984u; ++p) always_131k.push_back(p);
        if (infer_recent_pages_from_always(always_131k, 1984u) != 64u) {
            err = "gen selftest (3) 131K recent cap at 64 failed when 1919 is in always";
            return false;
        }

        const std::vector<int32_t> prompt = {1001, 1002, 2001, 2002, 5, 6, 3001, 3002};
        const std::vector<int32_t> gen_toks = {4001, 4002, 99999, 99999, 1001, 1002}; // 99999 must NEVER be indexed!

        // Build ground-truth reference via standalone TextPageIndex over prefix + prompt + gen_toks (frozen!)
        tat_text_index::TextPageIndex ref_idx(inf_recent, 2u, PT);
        ref_idx.append_batch(prefix.data(), prefix.size());
        ref_idx.set_freeze_far(true);
        tat_text_index::PageMask ref_ban;
        for (uint32_t p : always_pages) {
            if (p >= 2u && p < 16u) ref_ban.add(p);
        }
        tat_text_index::PageLruCache ref_lru(4u);
        std::vector<std::vector<uint32_t>> ref_prompt_rows(prompt.size());
        for (size_t r = 0; r < prompt.size(); ++r) {
            ref_idx.append(prompt[r]);
            ref_lru.update(ref_idx.rank(2u, 1, &ref_ban, 7));
            ref_prompt_rows[r] = ref_lru.sorted_pages();
            // Scaffold pages 6 and 11 must NEVER appear!
            for (uint32_t q : ref_prompt_rows[r]) {
                if (q == 6u || q == 11u || q < 2u || q >= 16u) {
                    err = "gen selftest (3) ref_idx leaked banned/non-far page";
                    return false;
                }
            }
        }
        std::vector<std::vector<uint32_t>> ref_gen_rows(gen_toks.size());
        for (size_t t = 0; t < gen_toks.size(); ++t) {
            ref_idx.append(gen_toks[t]);
            ref_lru.update(ref_idx.rank(2u, 1, &ref_ban, 7));
            ref_gen_rows[t] = ref_lru.sorted_pages();
        }

        // Now test BaseTextIndexCache + OnlineTextSearchRunner
        BaseTextIndexCache cache;
        if (!cache.ensure_built(prefix.data(), prefix.size(), inf_recent, 2u, PT, err)) {
            err = "gen selftest (3) BaseTextIndexCache build failed: " + err;
            return false;
        }
        TextSearchConfig tsc;
        if (!parse_text_search_spec("text:m=2,lo=1,hi=7,cap=4", "st3", tsc, err)) {
            err = "gen selftest (3) parse_text_search_spec failed: " + err;
            return false;
        }
        OnlineTextSearchRunner runner;
        if (!runner.init(cache.index(), tsc, prefix.data(), prefix.size(), always_pages, nullptr, nullptr, err)) {
            err = "gen selftest (3) runner.init failed: " + err;
            return false;
        }
        size_t checked = 0u;
        uint64_t last_ld = 0u;
        std::vector<uint32_t> last_vis;
        if (!runner.replay_and_verify_prompt(
                prompt.data(), prompt.size(),
                [&](size_t r) -> const std::vector<uint32_t> & { return ref_prompt_rows[r]; },
                checked, last_ld, last_vis, err) ||
            checked != prompt.size()) {
            err = "gen selftest (3) valid prompt replay failed: " + err;
            return false;
        }
        // Verify LRU continuation across generated tokens & that generated token 99999 is NOT indexed
        for (size_t t = 0; t < gen_toks.size(); ++t) {
            uint64_t ld = 0u;
            std::vector<uint32_t> got;
            if (!runner.step_token(gen_toks[t], ld, got, err) || got != ref_gen_rows[t]) {
                err = "gen selftest (3) gen step=" + std::to_string(t) + " mismatch: " + err;
                return false;
            }
        }
        if (cache.index().far_hi() != 16u || cache.index().token_count() != prefix_len) {
            err = "gen selftest (3) frozen base index mutated during generation";
            return false;
        }

        // Tamper 1 page in 1 prompt row -> MUST FAIL CLOSED!
        auto bad_rows = ref_prompt_rows;
        if (bad_rows[3].empty()) {
            bad_rows[3].push_back(5u);
        } else {
            bad_rows[3][0] = (bad_rows[3][0] == 5u) ? 8u : 5u;
            std::sort(bad_rows[3].begin(), bad_rows[3].end());
            bad_rows[3].erase(std::unique(bad_rows[3].begin(), bad_rows[3].end()), bad_rows[3].end());
        }
        OnlineTextSearchRunner runner_bad;
        if (!runner_bad.init(cache.index(), tsc, prefix.data(), prefix.size(), always_pages, nullptr, nullptr, err)) {
            err = "gen selftest (3) runner_bad.init failed: " + err;
            return false;
        }
        if (runner_bad.replay_and_verify_prompt(
                prompt.data(), prompt.size(),
                [&](size_t r) -> const std::vector<uint32_t> & { return bad_rows[r]; },
                checked, last_ld, last_vis, err)) {
            err = "gen selftest (3) failed to reject 1-page schedule mismatch";
            return false;
        }
    }

    // (4) gen.tsv parser, ctx capacity check, forced-token loop + gen.json & gen_text_pages.tsv
    {
        std::istringstream good_tsv(
            "# X13 gen config\n"
            "arm_id\tmax_new\ttemperature\ttop_p\tseed\ttext_search\n"
            "GEN_G01__A_dense\t340\t0\t1.0\t42\t-\n"
            "GEN_G01__W\t340\t0.6\t0.95\t42\ttext:m=8,lo=1,hi=7,cap=58\n"
            "GEN_G01__E3\t340\t0.6\t0.95\t42\t-\n");
        std::unordered_map<std::string, GenArmConfig> gmap;
        if (!parse_gen_tsv_stream(good_tsv, "st4_good", gmap, err) ||
            gmap.size() != 3u ||
            gmap["GEN_G01__A_dense"].text_search.present ||
            !gmap["GEN_G01__W"].text_search.present ||
            gmap["GEN_G01__W"].text_search.m != 8u ||
            gmap["GEN_G01__W"].text_search.lo != 1 ||
            gmap["GEN_G01__W"].text_search.hi != 7 ||
            gmap["GEN_G01__W"].text_search.cap != 58u) {
            err = "gen selftest (4) valid gen.tsv parse failed: " + err;
            return false;
        }
        for (const std::string & bad_tsv : {
                 std::string("bad_hdr\tmax_new\ttemperature\ttop_p\tseed\ttext_search\na\t10\t0\t1\t1\t-\n"),
                 std::string("arm_id\tmax_new\ttemperature\ttop_p\tseed\ttext_search\na\t0\t0\t1\t1\t-\n"),
                 std::string("arm_id\tmax_new\ttemperature\ttop_p\tseed\ttext_search\na\t10\t-0.1\t1\t1\t-\n"),
                 std::string("arm_id\tmax_new\ttemperature\ttop_p\tseed\ttext_search\na\t10\t0.6\t0.0\t1\t-\n"),
                 std::string("arm_id\tmax_new\ttemperature\ttop_p\tseed\ttext_search\na\t10\t0.6\t1.1\t1\t-\n"),
                 std::string("arm_id\tmax_new\ttemperature\ttop_p\tseed\ttext_search\na\t10\t0.6\t0.95\t1\ttext:m=8,lo=3,hi=2,cap=58\n"),
                 std::string("arm_id\tmax_new\ttemperature\ttop_p\tseed\ttext_search\na\t10\t0\t1\t1\t-\na\t10\t0\t1\t1\t-\n"),
             }) {
            std::istringstream bin(bad_tsv);
            std::unordered_map<std::string, GenArmConfig> bmap;
            if (parse_gen_tsv_stream(bin, "st4_bad", bmap, err)) {
                err = "gen selftest (4) accepted invalid gen.tsv";
                return false;
            }
        }

        // ctx capacity exact boundary check
        if (!validate_gen_ctx_capacity(126976u, 200u, 340u, 127516u, "ok_arm", err) ||
            validate_gen_ctx_capacity(126976u, 200u, 340u, 127515u, "oom_arm", err)) {
            err = "gen selftest (4) ctx capacity boundary check failed";
            return false;
        }

        // End-to-end synthetic `run_generation_loop` (stop_string, eog, and forced-token modes)
        {
            GenArmConfig lcfg;
            lcfg.arm_id = "SYN_W";
            lcfg.max_new = 5u;
            lcfg.temperature = 0.0;
            lcfg.top_p = 1.0;
            lcfg.seed = 7u;
            GenStopsConfig lstops;
            lstops.present = true;
            lstops.strings = {"AB"};
            // vocab=4: 0="A", 1="B", 2="C", 3=EOG
            const std::vector<float> init_l = {5.0f, 1.0f, 0.0f, -1.0f}; // picks 0 ("A")
            const SingleStepStats init_st{2u, 16u, 100.0};
            double fake_clock = 10.0;
            GenArmOutput gout;
            std::vector<std::vector<uint32_t>> gtext;
            size_t gdec = 99u;
            if (!run_generation_loop(
                    lcfg, lstops, 10u, 4, init_l, init_st, 10u, nullptr,
                    [](int32_t id) { return id == 3; },
                    [](int32_t id, std::string & p, std::string &) {
                        if (id == 0) p = "A";
                        else if (id == 1) p = "B";
                        else p = "C";
                        return true;
                    },
                    [](size_t step, int32_t /*tok*/, const std::vector<uint32_t> *,
                       std::vector<float> & next_l, SingleStepStats & nst, std::string &) {
                        next_l = (step == 0u) ? std::vector<float>{0.0f, 6.0f, 0.0f, -1.0f}
                                              : std::vector<float>{0.0f, 0.0f, 0.0f, 9.0f};
                        nst = SingleStepStats{1u, 8u, 105.0};
                        return true;
                    },
                    [&]() { fake_clock += 0.01; return fake_clock; },
                    gout, gtext, gdec, err) ||
                gout.stop_reason != "stop_string" || !gout.has_stop_string || gout.stop_string != "AB" ||
                gout.token_ids != (std::vector<int32_t>{0, 1}) || gout.text_utf8 != "AB" ||
                gdec != 1u) {
                err = "gen selftest (4) synthetic stop_string generation loop failed: " + err;
                return false;
            }
            std::string js_str;
            if (!build_gen_json(gout, js_str, err) ||
                js_str.find("\"schema\":\"X13-GEN-v1\"") == std::string::npos ||
                js_str.find("\"stop_reason\":\"stop_string\"") == std::string::npos ||
                js_str.find("\"stop_string\":\"AB\"") == std::string::npos) {
                err = "gen selftest (4) build_gen_json failed: " + err;
                return false;
            }
            const std::string tsv_str = build_gen_text_pages_tsv("SYN_W", 10u, {0u, 1u, 18u}, {{4u, 5u, 6u}, {}});
            if (tsv_str.find("always\t0-1,18\n10\t4-6\n11\t-\n") == std::string::npos) {
                err = "gen selftest (4) build_gen_text_pages_tsv format mismatch";
                return false;
            }

            // Forced token mode: overrides sampled tokens while recording sampled_token_ids & forced logprob
            lcfg.has_force = true;
            lcfg.force_file = "syn.i32";
            lcfg.force_sha256 = "00";
            lcfg.force_tokens = {2, 2, 1};
            lcfg.max_new = 3u;
            GenArmOutput gout_f;
            if (!run_generation_loop(
                    lcfg, lstops, 10u, 4, init_l, init_st, 10u, nullptr,
                    [](int32_t id) { return id == 3; },
                    [](int32_t id, std::string & p, std::string &) {
                        if (id == 0) p = "A";
                        else if (id == 1) p = "B";
                        else p = "C";
                        return true;
                    },
                    [](size_t, int32_t, const std::vector<uint32_t> *,
                       std::vector<float> & next_l, SingleStepStats & nst, std::string &) {
                        next_l = {5.0f, 1.0f, 0.0f, -1.0f};
                        nst = SingleStepStats{0u, 0u, 100.0};
                        return true;
                    },
                    [&]() { fake_clock += 0.01; return fake_clock; },
                    gout_f, gtext, gdec, err) ||
                !gout_f.forced || gout_f.stop_reason != "max_new" ||
                gout_f.token_ids != (std::vector<int32_t>{2, 2, 1}) ||
                gout_f.sampled_token_ids != (std::vector<int32_t>{0, 0, 0}) ||
                gout_f.argmax_id != (std::vector<int32_t>{0, 0, 0}) ||
                gdec != 2u ||
                !(gout_f.logprob[0] < gout_f.sampled_logprob[0])) {
                err = "gen selftest (4) forced-token generation loop failed: " + err;
                return false;
            }
        }
    }

    // (5) Extended sampling (`top_k`, `min_p`, `presence_penalty`): tests (a)-(f)
    {
        // (5a) All 3 settings == 0: exact 0-bit parity between `sample_from_logits_ex` and
        //      `sample_from_logits` across 1,000 random logit vectors x 3 temperatures
        //      (chosen_id, argmax_id, chosen_logprob, entropy, and RNG state).
        {
            std::mt19937_64 gen(2026122701ull);
            std::uniform_real_distribution<float> dist(-12.0f, 12.0f);
            const double temps[3] = {0.0, 0.7, 1.5};
            const double top_ps[4] = {0.5, 0.8, 0.95, 1.0};
            std::vector<float> lvec;
            std::vector<uint8_t> dummy_seen;
            for (int trial = 0; trial < 1000; ++trial) {
                const int v = (trial < 50) ? 600 : 64;
                lvec.resize(static_cast<size_t>(v));
                for (int k = 0; k < v; ++k) {
                    lvec[static_cast<size_t>(k)] = dist(gen);
                }
                if ((trial % 5) == 0 && v >= 4) {
                    lvec[3] = lvec[1];  // inject exact ties
                }
                dummy_seen.assign(static_cast<size_t>(v), static_cast<uint8_t>((trial & 1) ? 1 : 0));
                const double tp = top_ps[trial % 4];
                for (int ti = 0; ti < 3; ++ti) {
                    const uint64_t seed = 0x51A00000ull + static_cast<uint64_t>(trial) * 16ull +
                                          static_cast<uint64_t>(ti);
                    std::mt19937_64 r_old(seed);
                    std::mt19937_64 r_new(seed);
                    SampleResult s_old, s_new;
                    const uint8_t * seen_ptr = ((trial & 1) != 0) ? dummy_seen.data() : nullptr;
                    const size_t seen_len = ((trial & 1) != 0) ? dummy_seen.size() : 0u;
                    if (!sample_from_logits(lvec.data(), v, temps[ti], tp, r_old, s_old, err) ||
                        !sample_from_logits_ex(
                            lvec.data(), v, temps[ti], tp, 0, 0.0, 0.0,
                            seen_ptr, seen_len, r_new, s_new, err)) {
                        err = "gen selftest (5a) call failed at trial=" + std::to_string(trial) + ": " + err;
                        return false;
                    }
                    if (s_old.chosen_id != s_new.chosen_id ||
                        s_old.argmax_id != s_new.argmax_id ||
                        s_old.chosen_logprob != s_new.chosen_logprob ||
                        s_old.entropy != s_new.entropy ||
                        s_old.max_logit != s_new.max_logit ||
                        s_old.log_z != s_new.log_z ||
                        !(r_old == r_new) ||
                        r_old() != r_new()) {
                        err = "gen selftest (5a) 0-bit parity mismatch at trial=" + std::to_string(trial) +
                              " ti=" + std::to_string(ti);
                        return false;
                    }
                }
            }
        }

        // (5b) Independent naive full-sort oracle (Steps 1..7 directly) vs `sample_from_logits_ex`
        //      on vocab=5,000 across 2,000 randomized parameter & logit settings (including ties).
        {
            struct NaiveCand {
                double p;
                int32_t id;
            };
            auto naive_cmp = [](const NaiveCand & a, const NaiveCand & b) noexcept {
                if (a.p != b.p) return a.p > b.p;
                return a.id < b.id;
            };
            std::vector<double> naive_lp;
            std::vector<NaiveCand> naive_all;
            std::vector<NaiveCand> naive_kept;

            auto naive_sample_1_to_7 = [&](
                const float * logits,
                int vocab,
                double temperature,
                double top_p,
                int32_t top_k,
                double min_p,
                double presence_penalty,
                const uint8_t * seen,
                std::mt19937_64 & rng
            ) -> int32_t {
                const size_t n = static_cast<size_t>(vocab);
                // Step 1: presence_penalty
                naive_lp.resize(n);
                double mx_p = -std::numeric_limits<double>::infinity();
                int32_t best_p_id = 0;
                for (size_t k = 0; k < n; ++k) {
                    double v = static_cast<double>(logits[k]);
                    if (presence_penalty > 0.0 && seen != nullptr && seen[k] != 0u) {
                        v -= presence_penalty;
                    }
                    naive_lp[k] = v;
                    if (v > mx_p) {
                        mx_p = v;
                        best_p_id = static_cast<int32_t>(k);
                    }
                }
                // Step 2: temperature == 0 -> argmax of l' (tie -> smallest id), no RNG draw
                if (temperature == 0.0) {
                    return best_p_id;
                }
                // Step 3: p = softmax(l' / temperature), 1 RNG draw
                const double u = uniform_01_from_mt64(rng);
                const double inv_t = 1.0 / temperature;
                naive_all.resize(n);
                double sum_w = 0.0;
                for (size_t k = 0; k < n; ++k) {
                    const double w = std::exp((naive_lp[k] - mx_p) * inv_t);
                    naive_all[k] = NaiveCand{w, static_cast<int32_t>(k)};
                    sum_w += w;
                }
                const double inv_sum = 1.0 / sum_w;
                for (size_t k = 0; k < n; ++k) {
                    naive_all[k].p *= inv_sum;
                }
                std::sort(naive_all.begin(), naive_all.end(), naive_cmp);
                // Step 4: top_k > 0 -> keep top_k, renormalize to sum 1
                if (top_k > 0) {
                    const size_t K = (std::min)(static_cast<size_t>(top_k), n);
                    naive_all.resize(K);
                    double sum_k = 0.0;
                    for (size_t i = 0; i < K; ++i) sum_k += naive_all[i].p;
                    for (size_t i = 0; i < K; ++i) naive_all[i].p /= sum_k;
                }
                // Step 5: top_p
                double cum = 0.0;
                size_t keep = 0u;
                for (size_t i = 0; i < naive_all.size(); ++i) {
                    cum += naive_all[i].p;
                    keep = i + 1u;
                    if (cum >= top_p) break;
                }
                naive_all.resize(keep);
                // Step 6: min_p > 0 -> discard p < p_max * min_p (at least 1 remains)
                if (min_p > 0.0) {
                    const double thresh = naive_all[0].p * min_p;
                    naive_kept.clear();
                    naive_kept.push_back(naive_all[0]);
                    for (size_t i = 1u; i < naive_all.size(); ++i) {
                        if (naive_all[i].p >= thresh) {
                            naive_kept.push_back(naive_all[i]);
                        }
                    }
                    naive_all.swap(naive_kept);
                }
                // Step 7: pick at u * rem_sum
                double rem_sum = 0.0;
                for (size_t i = 0; i < naive_all.size(); ++i) rem_sum += naive_all[i].p;
                const double target = u * rem_sum;
                double acc = 0.0;
                for (size_t i = 0; i < naive_all.size(); ++i) {
                    acc += naive_all[i].p;
                    if (target < acc) return naive_all[i].id;
                }
                return naive_all.back().id;
            };

            constexpr int kV = 5000;
            std::mt19937_64 pgen(2026122702ull);
            std::uniform_real_distribution<float> u_norm(-8.0f, 8.0f);
            std::uniform_real_distribution<float> u_wide(-900.0f, 12.0f);
            const double temps[] = {0.0, 0.15, 0.4, 0.7, 1.0, 1.5, 2.0};
            const double top_ps[] = {0.05, 0.3, 0.5, 0.8, 0.95, 1.0};
            const int32_t top_ks[] = {0, 1, 2, 3, 5, 20, 64, 255, 256, 257, 500, 1500, 4999, 5000, 10000};
            const double min_ps[] = {0.0, 1e-9, 1e-4, 0.01, 0.05, 0.2, 0.5, 0.9, 0.999999};
            const double pens[] = {0.0, 0.25, 0.75, 1.5, 2.0};

            // Pre-build 25 diverse vocab=5000 logit vectors (continuous, heavy ties, underflow tail, flat, boundary ties)
            constexpr size_t kPool = 25u;
            std::vector<std::vector<float>> logit_pool(kPool, std::vector<float>(static_cast<size_t>(kV), 0.0f));
            for (size_t m = 0; m < kPool; ++m) {
                auto & lv = logit_pool[m];
                const size_t kind = m % 5u;
                if (kind == 0u) {
                    for (int k = 0; k < kV; ++k) lv[static_cast<size_t>(k)] = u_norm(pgen);
                } else if (kind == 1u) {
                    // Heavy exact ties (quantized to multiples of 0.5 in [-4, 4])
                    for (int k = 0; k < kV; ++k) {
                        lv[static_cast<size_t>(k)] = static_cast<float>(static_cast<int>(pgen() % 17ull) - 8) * 0.5f;
                    }
                } else if (kind == 2u) {
                    // Peaked with severe underflow to p == 0.0 in tail + tied peaks
                    for (int k = 0; k < kV; ++k) lv[static_cast<size_t>(k)] = u_wide(pgen);
                    for (int j = 0; j < 12; ++j) {
                        lv[static_cast<size_t>((j * 397 + static_cast<int>(m) * 13) % kV)] = 15.0f;
                    }
                } else if (kind == 3u) {
                    // Nearly flat with repeated exact ties (forces top_p fast-cutoff fallback)
                    for (int k = 0; k < kV; ++k) {
                        lv[static_cast<size_t>(k)] = static_cast<float>(pgen() % 4ull) * 0.05f;
                    }
                } else {
                    // Ties clustered right around top_k boundaries (e.g. 60 tied tokens at level 5.0f)
                    for (int k = 0; k < kV; ++k) lv[static_cast<size_t>(k)] = -5.0f + u_norm(pgen) * 0.25f;
                    for (int j = 0; j < 60; ++j) {
                        lv[static_cast<size_t>((j * 79 + static_cast<int>(m) * 7) % kV)] = 5.0f;
                    }
                    lv[static_cast<size_t>((m * 113u) % static_cast<size_t>(kV))] = 6.5f;
                    lv[static_cast<size_t>((m * 251u) % static_cast<size_t>(kV))] = 6.5f;
                }
            }

            // Pre-build 8 seen-token mask patterns (empty, sparse, half, dense, all-seen)
            constexpr size_t kMasks = 8u;
            std::vector<std::vector<uint8_t>> mask_pool(kMasks, std::vector<uint8_t>(static_cast<size_t>(kV), 0u));
            for (size_t mi = 0; mi < kMasks; ++mi) {
                auto & mk = mask_pool[mi];
                if (mi == 0u) {
                    // all zero
                } else if (mi == 1u) {
                    std::fill(mk.begin(), mk.end(), static_cast<uint8_t>(1));
                } else {
                    const uint64_t mod = (mi == 2u) ? 50ull : ((mi == 3u) ? 10ull : ((mi == 4u) ? 2ull : 3ull));
                    for (int k = 0; k < kV; ++k) {
                        mk[static_cast<size_t>(k)] = ((pgen() % mod) == 0ull) ? 1u : 0u;
                    }
                }
            }

            for (int trial = 0; trial < 2000; ++trial) {
                const auto & lv = logit_pool[static_cast<size_t>(pgen() % kPool)];
                const auto & mk = mask_pool[static_cast<size_t>(pgen() % kMasks)];
                const double temp = temps[pgen() % (sizeof(temps) / sizeof(temps[0]))];
                const double tp = top_ps[pgen() % (sizeof(top_ps) / sizeof(top_ps[0]))];
                const int32_t tk = top_ks[pgen() % (sizeof(top_ks) / sizeof(top_ks[0]))];
                const double mp = min_ps[pgen() % (sizeof(min_ps) / sizeof(min_ps[0]))];
                const double pen = pens[pgen() % (sizeof(pens) / sizeof(pens[0]))];
                const uint64_t seed = 0x51B00000ull + static_cast<uint64_t>(trial);

                std::mt19937_64 r_fast(seed);
                std::mt19937_64 r_naive(seed);
                SampleResult sr;
                if (!sample_from_logits_ex(
                        lv.data(), kV, temp, tp, tk, mp, pen,
                        mk.data(), mk.size(), r_fast, sr, err)) {
                    err = "gen selftest (5b) sample_from_logits_ex failed at trial=" +
                          std::to_string(trial) + ": " + err;
                    return false;
                }
                const int32_t ref_id = naive_sample_1_to_7(
                    lv.data(), kV, temp, tp, tk, mp, pen, mk.data(), r_naive);
                if (sr.chosen_id != ref_id || !(r_fast == r_naive)) {
                    err = "gen selftest (5b) naive oracle mismatch at trial=" + std::to_string(trial) +
                          " got=" + std::to_string(sr.chosen_id) + " expected=" + std::to_string(ref_id) +
                          " T=" + std::to_string(temp) + " top_p=" + std::to_string(tp) +
                          " top_k=" + std::to_string(tk) + " min_p=" + std::to_string(mp) +
                          " pen=" + std::to_string(pen);
                    return false;
                }
            }
        }

        // (5c) Hand-calculated small example: logits=[3, 2.9, 0], penalty=1.5, temperature=0
        //      step 0 (none seen): chooses 0
        //      step 1 (0 seen):    l'=[1.5, 2.9, 0] -> chooses 1 (argmax_id still 0, pre-penalty logprob)
        //      step 2 (0,1 seen):  l'=[1.5, 1.4, 0] -> chooses 0 (3-1.5=1.5 > 2.9-1.5=1.4)
        {
            const std::vector<float> lv = {3.0f, 2.9f, 0.0f};
            std::vector<uint8_t> seen = {0u, 0u, 0u};
            std::mt19937_64 r(777u);
            const std::mt19937_64 r_init = r;
            SampleResult s0, s1, s2;
            if (!sample_from_logits_ex(lv.data(), 3, 0.0, 1.0, 0, 0.0, 1.5, seen.data(), seen.size(), r, s0, err) ||
                s0.chosen_id != 0 || s0.argmax_id != 0) {
                err = "gen selftest (5c) step 0 mismatch: " + err;
                return false;
            }
            seen[0] = 1u;
            if (!sample_from_logits_ex(lv.data(), 3, 0.0, 1.0, 0, 0.0, 1.5, seen.data(), seen.size(), r, s1, err) ||
                s1.chosen_id != 1 || s1.argmax_id != 0) {
                err = "gen selftest (5c) step 1 mismatch: " + err;
                return false;
            }
            // Verify pre-penalty logprob of chosen token 1 and pre-penalty entropy
            double lp1_ref = 0.0;
            if (!eval_pretemp_logprob(lv.data(), 3, 1, s0.max_logit, s0.log_z, lp1_ref, err) ||
                std::fabs(s1.chosen_logprob - lp1_ref) > 1e-15 ||
                s1.entropy != s0.entropy) {
                err = "gen selftest (5c) step 1 logprob/entropy was not pre-penalty";
                return false;
            }
            seen[1] = 1u;
            if (!sample_from_logits_ex(lv.data(), 3, 0.0, 1.0, 0, 0.0, 1.5, seen.data(), seen.size(), r, s2, err) ||
                s2.chosen_id != 0 || s2.argmax_id != 0 || !(r == r_init)) {
                err = "gen selftest (5c) step 2 mismatch or RNG touched at temperature=0: " + err;
                return false;
            }
        }

        // (5d) top_k == 1 always selects the largest token regardless of temperature (tie -> smallest id),
        //      and min_p very close to 1 always keeps at least 1 token.
        {
            const std::vector<float> lv_tie = {1.0f, 2.0f, 5.0f, 5.0f, 4.9f};
            for (double temp : {0.0, 0.1, 0.7, 2.0, 100.0}) {
                std::mt19937_64 r(1234u);
                for (int it = 0; it < 32; ++it) {
                    SampleResult sr;
                    if (!sample_from_logits_ex(lv_tie.data(), 5, temp, 1.0, 1, 0.0, 0.0, nullptr, 0u, r, sr, err) ||
                        sr.chosen_id != 2) {
                        err = "gen selftest (5d) top_k=1 failed at T=" + std::to_string(temp) + ": " + err;
                        return false;
                    }
                }
            }
            const std::vector<float> lv_uniq = {1.0f, 2.5f, 2.4f, 0.0f};
            const double near_one_vals[2] = {0.999999999999, std::nextafter(1.0, 0.0)};
            for (double mp : near_one_vals) {
                std::mt19937_64 r(5678u);
                for (int it = 0; it < 32; ++it) {
                    SampleResult sr;
                    if (!sample_from_logits_ex(lv_uniq.data(), 4, 0.7, 1.0, 0, mp, 0.0, nullptr, 0u, r, sr, err) ||
                        sr.chosen_id != 1) {
                        err = "gen selftest (5d) min_p near 1 failed: " + err;
                        return false;
                    }
                }
                // Also with tied maxima, at least 1 survives and chosen is in {2, 3}
                std::mt19937_64 rt(9012u);
                SampleResult srt;
                if (!sample_from_logits_ex(lv_tie.data(), 5, 0.7, 1.0, 0, mp, 0.0, nullptr, 0u, rt, srt, err) ||
                    (srt.chosen_id != 2 && srt.chosen_id != 3)) {
                    err = "gen selftest (5d) min_p near 1 tied maxima failed: " + err;
                    return false;
                }
            }
        }

        // (5e) `run_generation_loop` presence_penalty scoping:
        //      prompt tokens are NOT penalized, generated tokens are penalized starting on the next token
        //      (only once even if emitted multiple times), and changing questions clears seen tokens.
        {
            GenArmConfig pcfg;
            pcfg.arm_id = "SYN_PEN";
            pcfg.max_new = 4u;
            pcfg.temperature = 0.0;
            pcfg.top_p = 1.0;
            pcfg.top_k = 0;
            pcfg.min_p = 0.0;
            pcfg.presence_penalty = 1.5;
            pcfg.seed = 99u;
            GenStopsConfig no_stops;
            // Constant logits [3.0, 2.9, 0.0, -10.0] where token 3 is EOG.
            // Even when prompt already contained token 0 (replayed through TextPageIndex), step 0 MUST NOT
            // penalize token 0 -> picks 0; step 1 penalizes 0 -> picks 1; step 2 penalizes {0,1} -> picks 0;
            // step 3 still penalizes 0 only ONCE -> picks 0 again.
            const std::vector<float> const_logits = {3.0f, 2.9f, 0.0f, -10.0f};
            const SingleStepStats init_st{0u, 0u, 0.0};
            double fake_clock = 1.0;

            auto run_const_q = [&](size_t max_new, GenArmOutput & gout_out) -> bool {
                GenArmConfig qcfg = pcfg;
                qcfg.max_new = max_new;
                std::vector<std::vector<uint32_t>> gtext;
                size_t gdec = 0u;
                return run_generation_loop(
                    qcfg, no_stops, /*prompt_len=*/16u, /*vocab=*/4, const_logits, init_st, 0u, nullptr,
                    [](int32_t id) { return id == 3; },
                    [](int32_t id, std::string & p, std::string &) {
                        p = std::string(1u, static_cast<char>('A' + id));
                        return true;
                    },
                    [&](size_t, int32_t, const std::vector<uint32_t> *,
                        std::vector<float> & next_l, SingleStepStats & nst, std::string &) {
                        next_l = const_logits;
                        nst = init_st;
                        return true;
                    },
                    [&]() { fake_clock += 0.01; return fake_clock; },
                    gout_out, gtext, gdec, err);
            };

            GenArmOutput q1, q2, q3;
            if (!run_const_q(4u, q1) ||
                q1.token_ids != (std::vector<int32_t>{0, 1, 0, 0}) ||
                q1.argmax_id != (std::vector<int32_t>{0, 0, 0, 0})) {
                err = "gen selftest (5e) Q1 presence_penalty trajectory mismatch: " + err;
                return false;
            }
            // Q2 stops after generating ONLY token 0; then Q3 (a new question) MUST still start at 0
            // (confirming per-question seen-token state is completely reset across questions).
            if (!run_const_q(1u, q2) || q2.token_ids != (std::vector<int32_t>{0})) {
                err = "gen selftest (5e) Q2 failed: " + err;
                return false;
            }
            if (!run_const_q(2u, q3) || q3.token_ids != (std::vector<int32_t>{0, 1})) {
                err = "gen selftest (5e) Q3 leaked seen-token state from previous question: " + err;
                return false;
            }
        }

        // (5f) Reject out-of-range / NaN / Inf values (-1, 2.1, NaN, min_p=1, top_k>1000000)
        {
            const double qnan = std::numeric_limits<double>::quiet_NaN();
            const double pinf = std::numeric_limits<double>::infinity();
            const std::vector<float> lv = {1.0f, 2.0f, 3.0f};
            std::mt19937_64 r(1u);
            SampleResult sr;
            std::string berr;

            struct BadCase {
                int32_t tk;
                double mp;
                double pen;
                const char * label;
            };
            const BadCase bad_cases[] = {
                {-1, 0.0, 0.0, "top_k=-1"},
                {1000001, 0.0, 0.0, "top_k=1000001"},
                {0, -1.0, 0.0, "min_p=-1"},
                {0, 1.0, 0.0, "min_p=1"},
                {0, 2.1, 0.0, "min_p=2.1"},
                {0, qnan, 0.0, "min_p=NaN"},
                {0, pinf, 0.0, "min_p=+Inf"},
                {0, 0.0, -1.0, "presence_penalty=-1"},
                {0, 0.0, 2.1, "presence_penalty=2.1"},
                {0, 0.0, qnan, "presence_penalty=NaN"},
                {0, 0.0, pinf, "presence_penalty=+Inf"},
            };
            for (const auto & bc : bad_cases) {
                if (validate_extra_sampling_config(bc.tk, bc.mp, bc.pen, berr) ||
                    sample_from_logits_ex(lv.data(), 3, 0.7, 0.9, bc.tk, bc.mp, bc.pen, nullptr, 0u, r, sr, berr)) {
                    err = std::string("gen selftest (5f) accepted invalid config: ") + bc.label;
                    return false;
                }
            }
            // Boundary valid values MUST succeed
            if (!validate_extra_sampling_config(0, 0.0, 0.0, berr) ||
                !validate_extra_sampling_config(1000000, 0.999999, 2.0, berr) ||
                !sample_from_logits_ex(lv.data(), 3, 0.7, 0.9, 1000000, 0.999999, 2.0, nullptr, 0u, r, sr, berr)) {
                err = "gen selftest (5f) rejected valid boundary values: " + berr;
                return false;
            }
            // Mismatched seen_tokens length when presence_penalty > 0 MUST fail closed
            const uint8_t short_seen[2] = {0u, 0u};
            if (sample_from_logits_ex(lv.data(), 3, 0.7, 0.9, 0, 0.0, 1.0, short_seen, 2u, r, sr, berr)) {
                err = "gen selftest (5f) accepted mismatched seen_tokens length";
                return false;
            }
        }
    }

    return true;
}

}  // namespace x13_gen
