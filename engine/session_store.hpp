#pragma once

// Mini-engine Stage 7 (`e7`): Post-Prefill Session Save & Resume (`session_store.hpp`)
//
//
// Architectural split:
//   1. `namespace x15_session` (PURE FILE / SERIALIZATION LAYER):
//        - ZERO llama.h / ggml.h dependency -> fully unit-tested in `--self-test` without a model!
//        - Strict `session.json` (`X15-SESSION-v1`) serializer & recursive-descent JSON parser.
//        - Model 16 MiB head + 16 MiB tail SHA-256 + file-size fingerprint.
//        - Free-space guard (`--session-min-free-gib`, default 30 GiB) via `GetDiskFreeSpaceExW`.
//        - `pages.meta` (`X15PMET1`) & 1-page streaming RAM->`pages.bin` writer (0 duplicate shelf RAM).
//        - `state.bin` (`X15STAT1`) serializer & strict deserializer (PoolPlanner, residency, flags,
//          compacted cell table, prefill last logits).
//        - `cells.bin` binary layout parser (matches `llama-kv-cache.cpp:2333-2850` &
//          `llama-memory-hybrid.cpp:173-188`) GPU window readback verification.
//        - Atomic `.partial` -> final directory commit & fail-closed `.partial` / tamper rejection.
//   2. `namespace x15_session::llama_bridge` (LLAMA / GPU LAYER, enabled when `X15_SESSION_WITH_LLAMA`
//      is defined after including `<llama.h>`, `<ggml.h>`, `"pool_stage.hpp"`):
//        - `capture_full_seq0_cells(ctx, ...)` (`llama_state_seq_get_data_ext(..., 0, 0)`).
//        - `restore_session_into_ctx(...)`: SINGLE shared restore path used by BOTH
//          `--session-load` and `--session-reload-inplace 1`.

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include "platform.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "kv_slot_tracker.hpp"
#include "pool_planner.hpp"
#include "pool_shelf.hpp"
#include "text_page_index.hpp"

namespace x15_session {

constexpr const char * kSessionSchema = "X15-SESSION-v1";
constexpr uint64_t kModelHeadTailBytes = 16ULL * 1024ULL * 1024ULL;  // 16 MiB
constexpr double   kDefaultMinFreeGib  = 30.0;                       
constexpr uint32_t kRecurrentMagic     = 0xaf143cd8u;  // `io_magic` (llama-context.cpp:3944): FIRST 4 B of every llama_state_seq_get_data_ext() buffer
constexpr size_t   kVerifyMaxPoolSlots = 64u;                        
constexpr size_t   kVerifyMaxWinCells  = 16u;                        

// ---------------------------------------------------------------------------
// Path, Time, Disk-Space, & CNG SHA-256 Helpers
// ---------------------------------------------------------------------------

namespace detail {

struct SessionCngGuard {
    BCRYPT_ALG_HANDLE alg = nullptr;
    BCRYPT_HASH_HANDLE hash = nullptr;
    ~SessionCngGuard() noexcept {
        if (hash) ::BCryptDestroyHash(hash);
        if (alg) ::BCryptCloseAlgorithmProvider(alg, 0);
    }
};

struct SessionIncrementalSha256 {
    SessionCngGuard g;
    std::vector<UCHAR> obj;
    DWORD hlen = 0;
    bool ok_init = false;

    bool init(std::string & err) {
        DWORD objn = 0, cb = 0;
        if (::BCryptOpenAlgorithmProvider(&g.alg, BCRYPT_SHA256_ALGORITHM, nullptr, 0) < 0 ||
            ::BCryptGetProperty(g.alg, BCRYPT_OBJECT_LENGTH, reinterpret_cast<PUCHAR>(&objn), sizeof(objn), &cb, 0) < 0 ||
            ::BCryptGetProperty(g.alg, BCRYPT_HASH_LENGTH, reinterpret_cast<PUCHAR>(&hlen), sizeof(hlen), &cb, 0) < 0) {
            err = "CNG SHA-256 init failed";
            return false;
        }
        obj.resize(objn);
        if (::BCryptCreateHash(g.alg, &g.hash, obj.data(), objn, nullptr, 0, 0) < 0) {
            err = "CNG hash create failed";
            return false;
        }
        ok_init = true;
        return true;
    }

    bool update(const void * data, size_t size, std::string & err) {
        if (!ok_init) {
            err = "CNG SHA-256 update before init";
            return false;
        }
        const uint8_t * ptr = static_cast<const uint8_t *>(data);
        size_t rem = size;
        constexpr size_t kChunk = static_cast<size_t>(1u) << 24;
        while (rem > 0u) {
            const ULONG n = static_cast<ULONG>((std::min)(rem, kChunk));
            if (::BCryptHashData(g.hash, const_cast<PUCHAR>(ptr), n, 0) < 0) {
                err = "CNG hash update failed";
                return false;
            }
            ptr += n;
            rem -= n;
        }
        return true;
    }

    bool finish_hex(std::string & hex_out, std::string & err) {
        if (!ok_init) {
            err = "CNG SHA-256 finish before init";
            return false;
        }
        std::vector<UCHAR> digest(hlen);
        if (::BCryptFinishHash(g.hash, digest.data(), hlen, 0) < 0) {
            err = "CNG hash finish failed";
            return false;
        }
        std::ostringstream oss;
        oss << std::hex << std::setfill('0');
        for (UCHAR b : digest) {
            oss << std::setw(2) << static_cast<unsigned>(b);
        }
        hex_out = oss.str();
        ok_init = false;
        return true;
    }
};

inline bool sha256_bytes_cng(const void * data, size_t size, std::string & hex_out, std::string & err) {
    SessionIncrementalSha256 h;
    if (!h.init(err)) return false;
    if (size > 0u && !h.update(data, size, err)) return false;
    return h.finish_hex(hex_out, err);
}

inline bool sha256_file_cng(
    const std::string & path,
    uint64_t & size_out,
    std::string & hex_out,
    std::string & err
) {
    size_out = 0ull;
    hex_out.clear();
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "cannot open file for SHA-256: " + path;
        return false;
    }
    SessionIncrementalSha256 h;
    if (!h.init(err)) return false;
    std::vector<char> buf(static_cast<size_t>(1u) << 16);
    while (f) {
        f.read(buf.data(), static_cast<std::streamsize>(buf.size()));
        const std::streamsize got = f.gcount();
        if (got > 0) {
            size_out += static_cast<uint64_t>(got);
            if (!h.update(buf.data(), static_cast<size_t>(got), err)) return false;
        }
    }
    if (f.bad()) {
        err = "read error while hashing file: " + path;
        return false;
    }
    return h.finish_hex(hex_out, err);
}

inline bool write_binary_file_strict(
    const std::string & path,
    const void * data,
    size_t size,
    std::string & err
) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (fs::exists(path, ec)) {
        err = "refusing to overwrite existing session file: " + path;
        return false;
    }
    std::ofstream f(path, std::ios::binary | std::ios::out | std::ios::trunc);
    if (!f) {
        err = "cannot create session file: " + path;
        return false;
    }
    const char * ptr = static_cast<const char *>(data);
    size_t rem = size;
    constexpr size_t kChunk = static_cast<size_t>(1u) << 24;
    while (rem > 0u) {
        const size_t n = (std::min)(rem, kChunk);
        f.write(ptr, static_cast<std::streamsize>(n));
        if (!f.good()) {
            err = "write error on session file: " + path;
            return false;
        }
        ptr += n;
        rem -= n;
    }
    f.flush();
    if (!f.good()) {
        err = "flush error on session file: " + path;
        return false;
    }
    return true;
}

inline bool read_binary_file_strict(
    const std::string & path,
    std::vector<uint8_t> & out,
    std::string & err
) {
    out.clear();
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        err = "cannot open session file for read: " + path;
        return false;
    }
    const std::streampos sz = f.tellg();
    if (sz < 0) {
        err = "failed to query file size: " + path;
        return false;
    }
    const uint64_t sz_u64 = static_cast<uint64_t>(sz);
    if (sz_u64 > static_cast<uint64_t>((std::numeric_limits<size_t>::max)())) {
        err = "file too large for address space: " + path;
        return false;
    }
    out.resize(static_cast<size_t>(sz_u64));
    f.seekg(0, std::ios::beg);
    size_t off = 0u;
    constexpr size_t kChunk = static_cast<size_t>(1u) << 24;
    while (off < out.size()) {
        const size_t n = (std::min)(out.size() - off, kChunk);
        f.read(reinterpret_cast<char *>(out.data() + off), static_cast<std::streamsize>(n));
        if (f.gcount() != static_cast<std::streamsize>(n)) {
            err = "short read on session file: " + path;
            out.clear();
            return false;
        }
        off += n;
    }
    return true;
}

inline std::string ascii_lower(std::string s) {
    for (char & c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return s;
}

inline std::string json_escape(const std::string & value) {
    std::ostringstream out;
    out << '"';
    for (const unsigned char ch : value) {
        switch (ch) {
            case '"':  out << "\\\""; break;
            case '\\': out << "\\\\"; break;
            case '\b': out << "\\b";  break;
            case '\f': out << "\\f";  break;
            case '\n': out << "\\n";  break;
            case '\r': out << "\\r";  break;
            case '\t': out << "\\t";  break;
            default:
                if (ch < 0x20) {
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

inline bool is_hex64(const std::string & s) noexcept {
    if (s.size() != 64u) return false;
    for (unsigned char ch : s) {
        const bool ok = (ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f');
        if (!ok) return false;
    }
    return true;
}

// Minimal strict RFC 8259 recursive-descent JSON value & parser (zero external deps).
struct JsonVal {
    enum class Kind { kNull, kBool, kInt, kUint, kString, kArray, kObject };
    Kind kind = Kind::kNull;
    bool b = false;
    int64_t i64 = 0;
    uint64_t u64 = 0ull;
    std::string str;
    std::vector<JsonVal> arr;
    std::vector<std::pair<std::string, JsonVal>> obj;

    const JsonVal * find(const std::string & key) const noexcept {
        if (kind != Kind::kObject) return nullptr;
        for (const auto & kv : obj) {
            if (kv.first == key) return &kv.second;
        }
        return nullptr;
    }
};

struct JsonParser {
    const char * p = nullptr;
    const char * end = nullptr;

    void skip_ws() noexcept {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) ++p;
    }

    bool parse_root(JsonVal & out, std::string & err) {
        skip_ws();
        if (!parse_value(out, 0, err)) return false;
        skip_ws();
        if (p != end) {
            err = "JSON trailing characters after root value";
            return false;
        }
        return true;
    }

    bool parse_value(JsonVal & out, int depth, std::string & err) {
        if (depth > 32) {
            err = "JSON nesting too deep";
            return false;
        }
        skip_ws();
        if (p >= end) {
            err = "JSON unexpected end of input";
            return false;
        }
        const char c = *p;
        if (c == '{') return parse_object(out, depth + 1, err);
        if (c == '[') return parse_array(out, depth + 1, err);
        if (c == '"') {
            out = JsonVal{};
            out.kind = JsonVal::Kind::kString;
            return parse_string(out.str, err);
        }
        if (c == 't') {
            if (end - p < 4 || std::memcmp(p, "true", 4) != 0) {
                err = "JSON invalid literal (expected true)";
                return false;
            }
            p += 4;
            out = JsonVal{};
            out.kind = JsonVal::Kind::kBool;
            out.b = true;
            return true;
        }
        if (c == 'f') {
            if (end - p < 5 || std::memcmp(p, "false", 5) != 0) {
                err = "JSON invalid literal (expected false)";
                return false;
            }
            p += 5;
            out = JsonVal{};
            out.kind = JsonVal::Kind::kBool;
            out.b = false;
            return true;
        }
        if (c == 'n') {
            if (end - p < 4 || std::memcmp(p, "null", 4) != 0) {
                err = "JSON invalid literal (expected null)";
                return false;
            }
            p += 4;
            out = JsonVal{};
            out.kind = JsonVal::Kind::kNull;
            return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            return parse_integer(out, err);
        }
        err = std::string("JSON unexpected token starting with '") + c + "'";
        return false;
    }

    bool parse_string(std::string & out, std::string & err) {
        out.clear();
        if (p >= end || *p != '"') {
            err = "JSON expected '\"'";
            return false;
        }
        ++p;
        while (p < end) {
            const unsigned char ch = static_cast<unsigned char>(*p++);
            if (ch == '"') return true;
            if (ch < 0x20u) {
                err = "JSON unescaped control char in string";
                return false;
            }
            if (ch != '\\') {
                out.push_back(static_cast<char>(ch));
                continue;
            }
            if (p >= end) {
                err = "JSON truncated escape sequence";
                return false;
            }
            const char esc = *p++;
            switch (esc) {
                case '"':  out.push_back('"');  break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/');  break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    if (end - p < 4) {
                        err = "JSON truncated \\uXXXX escape";
                        return false;
                    }
                    uint32_t cp = 0u;
                    for (int i = 0; i < 4; ++i) {
                        const char h = *p++;
                        uint32_t d = 0u;
                        if (h >= '0' && h <= '9') d = static_cast<uint32_t>(h - '0');
                        else if (h >= 'a' && h <= 'f') d = static_cast<uint32_t>(10 + (h - 'a'));
                        else if (h >= 'A' && h <= 'F') d = static_cast<uint32_t>(10 + (h - 'A'));
                        else {
                            err = "JSON invalid hex digit in \\uXXXX";
                            return false;
                        }
                        cp = (cp << 4) | d;
                    }
                    if (cp < 0x80u) {
                        out.push_back(static_cast<char>(cp));
                    } else if (cp < 0x800u) {
                        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
                        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                    } else {
                        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
                        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
                        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                    }
                    break;
                }
                default:
                    err = "JSON unsupported escape character";
                    return false;
            }
        }
        err = "JSON unterminated string";
        return false;
    }

    bool parse_integer(JsonVal & out, std::string & err) {
        bool neg = false;
        if (p < end && *p == '-') {
            neg = true;
            ++p;
        }
        if (p >= end || *p < '0' || *p > '9') {
            err = "JSON invalid number";
            return false;
        }
        if (*p == '0' && (p + 1 < end) && (p[1] >= '0' && p[1] <= '9')) {
            err = "JSON leading zero in number";
            return false;
        }
        uint64_t v = 0ull;
        while (p < end && *p >= '0' && *p <= '9') {
            const uint64_t d = static_cast<uint64_t>(*p - '0');
            if (v > ((std::numeric_limits<uint64_t>::max)() - d) / 10ull) {
                err = "JSON integer overflow";
                return false;
            }
            v = v * 10ull + d;
            ++p;
        }
        if (p < end && (*p == '.' || *p == 'e' || *p == 'E')) {
            err = "JSON floating-point number unexpected in session.json";
            return false;
        }
        out = JsonVal{};
        if (neg) {
            if (v > static_cast<uint64_t>((std::numeric_limits<int64_t>::max)()) + 1ull) {
                err = "JSON negative int64 underflow";
                return false;
            }
            out.kind = JsonVal::Kind::kInt;
            out.i64 = (v == static_cast<uint64_t>((std::numeric_limits<int64_t>::max)()) + 1ull)
                ? (std::numeric_limits<int64_t>::min)()
                : -static_cast<int64_t>(v);
        } else {
            out.kind = JsonVal::Kind::kUint;
            out.u64 = v;
            if (v <= static_cast<uint64_t>((std::numeric_limits<int64_t>::max)())) {
                out.i64 = static_cast<int64_t>(v);
            }
        }
        return true;
    }

    bool parse_array(JsonVal & out, int depth, std::string & err) {
        ++p;  // consume '['
        out = JsonVal{};
        out.kind = JsonVal::Kind::kArray;
        skip_ws();
        if (p < end && *p == ']') {
            ++p;
            return true;
        }
        while (true) {
            JsonVal elem;
            if (!parse_value(elem, depth, err)) return false;
            out.arr.push_back(std::move(elem));
            skip_ws();
            if (p >= end) {
                err = "JSON unterminated array";
                return false;
            }
            if (*p == ']') {
                ++p;
                return true;
            }
            if (*p != ',') {
                err = "JSON expected ',' or ']' in array";
                return false;
            }
            ++p;
        }
    }

    bool parse_object(JsonVal & out, int depth, std::string & err) {
        ++p;  // consume '{'
        out = JsonVal{};
        out.kind = JsonVal::Kind::kObject;
        skip_ws();
        if (p < end && *p == '}') {
            ++p;
            return true;
        }
        std::unordered_set<std::string> seen;
        while (true) {
            skip_ws();
            std::string key;
            if (!parse_string(key, err)) return false;
            if (!seen.insert(key).second) {
                err = "JSON duplicate object key: " + key;
                return false;
            }
            skip_ws();
            if (p >= end || *p != ':') {
                err = "JSON expected ':' after key '" + key + "'";
                return false;
            }
            ++p;
            JsonVal val;
            if (!parse_value(val, depth, err)) return false;
            out.obj.emplace_back(std::move(key), std::move(val));
            skip_ws();
            if (p >= end) {
                err = "JSON unterminated object";
                return false;
            }
            if (*p == '}') {
                ++p;
                return true;
            }
            if (*p != ',') {
                err = "JSON expected ',' or '}' in object";
                return false;
            }
            ++p;
        }
    }
};

inline bool json_get_u64(const JsonVal & obj, const char * key, uint64_t & out, std::string & err) {
    const JsonVal * v = obj.find(key);
    if (!v || v->kind != JsonVal::Kind::kUint) {
        err = std::string("session.json missing or non-uint field: ") + key;
        return false;
    }
    out = v->u64;
    return true;
}

inline bool json_get_u32(const JsonVal & obj, const char * key, uint32_t & out, std::string & err) {
    uint64_t v = 0ull;
    if (!json_get_u64(obj, key, v, err)) return false;
    if (v > static_cast<uint64_t>((std::numeric_limits<uint32_t>::max)())) {
        err = std::string("session.json uint32 overflow at field: ") + key;
        return false;
    }
    out = static_cast<uint32_t>(v);
    return true;
}

inline bool json_get_i32(const JsonVal & obj, const char * key, int32_t & out, std::string & err) {
    const JsonVal * v = obj.find(key);
    if (!v || (v->kind != JsonVal::Kind::kInt && v->kind != JsonVal::Kind::kUint)) {
        err = std::string("session.json missing or non-int field: ") + key;
        return false;
    }
    if (v->kind == JsonVal::Kind::kUint) {
        if (v->u64 > static_cast<uint64_t>((std::numeric_limits<int32_t>::max)())) {
            err = std::string("session.json int32 overflow at field: ") + key;
            return false;
        }
        out = static_cast<int32_t>(v->u64);
        return true;
    }
    if (v->i64 < static_cast<int64_t>((std::numeric_limits<int32_t>::min)()) ||
        v->i64 > static_cast<int64_t>((std::numeric_limits<int32_t>::max)())) {
        err = std::string("session.json int32 out of range at field: ") + key;
        return false;
    }
    out = static_cast<int32_t>(v->i64);
    return true;
}

inline bool json_get_bool(const JsonVal & obj, const char * key, bool & out, std::string & err) {
    const JsonVal * v = obj.find(key);
    if (!v || v->kind != JsonVal::Kind::kBool) {
        err = std::string("session.json missing or non-bool field: ") + key;
        return false;
    }
    out = v->b;
    return true;
}

inline bool json_get_str(const JsonVal & obj, const char * key, std::string & out, std::string & err) {
    const JsonVal * v = obj.find(key);
    if (!v || v->kind != JsonVal::Kind::kString) {
        err = std::string("session.json missing or non-string field: ") + key;
        return false;
    }
    out = v->str;
    return true;
}

inline bool json_get_nullable_str(
    const JsonVal & obj,
    const char * key,
    std::string & out,
    bool & is_null_out,
    std::string & err
) {
    const JsonVal * v = obj.find(key);
    if (!v) {
        err = std::string("session.json missing field: ") + key;
        return false;
    }
    if (v->kind == JsonVal::Kind::kNull) {
        out.clear();
        is_null_out = true;
        return true;
    }
    if (v->kind == JsonVal::Kind::kString) {
        out = v->str;
        is_null_out = false;
        return true;
    }
    err = std::string("session.json expected string or null at field: ") + key;
    return false;
}

}  // namespace detail

inline std::string normalize_dir_path_strip_trailing(const std::string & raw) {
    std::string s = raw;
    while (s.size() > 1u && (s.back() == TAT_SEP[0] || s.back() == '/')) {
        if (s.size() == 3u && s[1] == ':') break;  // preserve drive root "C:\"
        s.pop_back();
    }
    return s;
}

inline bool has_partial_suffix(const std::string & raw) {
    const std::string clean = normalize_dir_path_strip_trailing(raw);
    const std::string low = detail::ascii_lower(clean);
    static constexpr const char * kSuf = ".partial";
    constexpr size_t kLen = 8u;
    return low.size() >= kLen && low.compare(low.size() - kLen, kLen, kSuf) == 0;
}

inline std::string make_partial_dir_path(const std::string & final_dir) {
    return normalize_dir_path_strip_trailing(final_dir) + ".partial";
}

inline std::string normalize_path_win32_key(const std::string & p) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path ap = fs::absolute(fs::path(p), ec);
    if (ec) {
        ap = fs::path(p);
    }
    ap = ap.lexically_normal();
    std::string s = ap.string();
#ifdef _WIN32
    for (char & c : s) {
        if (c == '/') c = '\\';
    }
    s = normalize_dir_path_strip_trailing(s);
    return detail::ascii_lower(s);
#else
    return normalize_dir_path_strip_trailing(s);  // upper and lower case are different names here
#endif
}

inline bool paths_equal_win32(const std::string & a, const std::string & b) {
    return normalize_path_win32_key(a) == normalize_path_win32_key(b);
}

inline std::string utc_now_iso8601() {
    SYSTEMTIME st{};
    ::GetSystemTime(&st);
    char buf[32] = {};
    std::snprintf(
        buf, sizeof(buf), "%04u-%02u-%02uT%02u:%02u:%02uZ",
        static_cast<unsigned>(st.wYear),
        static_cast<unsigned>(st.wMonth),
        static_cast<unsigned>(st.wDay),
        static_cast<unsigned>(st.wHour),
        static_cast<unsigned>(st.wMinute),
        static_cast<unsigned>(st.wSecond));
    return std::string(buf);
}

// Compute model file fingerprint: exact byte size + SHA-256 of head 16 MiB + tail 16 MiB.
inline bool compute_model_head_tail_fingerprint(
    const std::string & model_path,
    uint64_t & file_size_out,
    std::string & head_sha256_out,
    std::string & tail_sha256_out,
    std::string & err
) {
    file_size_out = 0ull;
    head_sha256_out.clear();
    tail_sha256_out.clear();

    std::ifstream f(model_path, std::ios::binary | std::ios::ate);
    if (!f) {
        err = "cannot open model file for head/tail fingerprint: " + model_path;
        return false;
    }
    const std::streampos sz_pos = f.tellg();
    if (sz_pos < 0) {
        err = "cannot query model file size: " + model_path;
        return false;
    }
    const uint64_t fsz = static_cast<uint64_t>(sz_pos);
    const uint64_t span = (std::min)(fsz, kModelHeadTailBytes);
    std::vector<char> buf(static_cast<size_t>(1u) << 16);

    auto hash_range = [&](uint64_t start_off, uint64_t len, std::string & out_hex) -> bool {
        detail::SessionIncrementalSha256 h;
        if (!h.init(err)) return false;
        f.clear();
        f.seekg(static_cast<std::streamoff>(start_off), std::ios::beg);
        if (!f) {
            err = "seek failed while fingerprinting model file: " + model_path;
            return false;
        }
        uint64_t rem = len;
        while (rem > 0ull) {
            const size_t n = static_cast<size_t>((std::min)(rem, static_cast<uint64_t>(buf.size())));
            f.read(buf.data(), static_cast<std::streamsize>(n));
            if (f.gcount() != static_cast<std::streamsize>(n)) {
                err = "short read while fingerprinting model file: " + model_path;
                return false;
            }
            if (!h.update(buf.data(), n, err)) return false;
            rem -= static_cast<uint64_t>(n);
        }
        return h.finish_hex(out_hex, err);
    };

    if (!hash_range(0ull, span, head_sha256_out)) return false;
    if (!hash_range(fsz - span, span, tail_sha256_out)) return false;
    file_size_out = fsz;
    return true;
}

// Check that the volume hosting `target_path` has >= `est_write_bytes + min_free_bytes` available.
inline bool check_free_disk_space_for_session(
    const std::string & target_path,
    uint64_t est_write_bytes,
    uint64_t min_free_bytes,
    uint64_t & avail_out,
    std::string & err
) {
    namespace fs = std::filesystem;
    avail_out = 0ull;
    std::error_code ec;
    fs::path p = fs::absolute(fs::path(target_path), ec);
    if (ec) p = fs::path(target_path);
    p = p.lexically_normal();

    // Walk up to the nearest existing directory so GetDiskFreeSpaceExW works before `.partial` exists.
    fs::path probe = p;
    while (!probe.empty()) {
        std::error_code e2;
        if (fs::exists(probe, e2) && fs::is_directory(probe, e2)) {
            break;
        }
        const fs::path parent = probe.parent_path();
        if (parent == probe) break;
        probe = parent;
    }
    if (probe.empty()) {
        probe = fs::current_path(ec);
    }

    ULARGE_INTEGER free_avail{};
    if (!::GetDiskFreeSpaceExW(probe.wstring().c_str(), &free_avail, nullptr, nullptr)) {
        const DWORD werr = ::GetLastError();
        err = "SESSION_FREE_SPACE_CHECK_FAIL: GetDiskFreeSpaceExW failed for '" +
              probe.string() + "' (win32=" + std::to_string(werr) + ")";
        return false;
    }
    avail_out = free_avail.QuadPart;
    const bool overflow =
        (min_free_bytes > (std::numeric_limits<uint64_t>::max)() - est_write_bytes);
    if (overflow || avail_out < est_write_bytes + min_free_bytes) {
        constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(2)
            << "SESSION_INSUFFICIENT_FREE_SPACE: available=" << (static_cast<double>(avail_out) / kGiB)
            << " GiB < estimated_write(" << (static_cast<double>(est_write_bytes) / kGiB)
            << " GiB) + min_free(" << (static_cast<double>(min_free_bytes) / kGiB)
            << " GiB) on '" << probe.string() << "'";
        err = oss.str();
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Data Structures: `pages.meta`, `state.bin`, `cells.bin` layout, `session.json`
// ---------------------------------------------------------------------------

struct PagesMetaData {
    uint32_t n_layers = 0u;
    uint32_t page_tokens = 0u;
    uint32_t k_row_bytes = 0u;
    uint32_t v_row_bytes = 0u;
    uint32_t num_pages = 0u;
    uint64_t pages_bin_file_bytes = 0ull;
    std::vector<uint32_t> page_ids;
    std::vector<uint64_t> checksums64;  // [num_pages * n_layers] in L-A dense-slot-major order
};

struct SessionStatePayload {
    uint32_t n_layers = 0u;
    uint32_t pool_pages = 0u;
    uint32_t max_pages = 0u;
    uint32_t active_pool_slots = 0u;
    uint32_t cur_far = 0u;
    uint32_t vocab_size = 0u;
    uint64_t prefix_tokens = 0ull;
    uint64_t step_id = 0ull;
    uint64_t graduated_pages_count = 0ull;
    uint64_t pinned_pages_count = 0ull;
    uint64_t prefill_loads_total = 0ull;
    uint64_t pool_load_bytes = 0ull;

    std::vector<uint64_t> layer_loads_total;     // [n_layers]
    std::vector<int32_t>  residency;             // [n_layers * pool_pages]
    std::vector<uint8_t>  is_graduated;          // [max_pages]
    std::vector<uint8_t>  is_pinned;             // [max_pages]
    std::vector<uint8_t>  is_user_excluded;      // [max_pages]
    std::vector<uint8_t>  attn_exclude_mask;     // [max_pages]
    std::vector<uint8_t>  planner_blob;          // PoolPlanner::serialize()

    // Occupied `seq_id = 0` cells in strictly ascending original physical slot order
    std::vector<uint32_t> cell_orig_slots;       // [cell_count]
    std::vector<int32_t>  cell_positions;        // [cell_count]
    std::vector<float>    prefill_last_logits;   // [vocab_size]
};

struct SessionFileEntry {
    uint64_t size = 0ull;
    bool has_sha256 = false;
    std::string sha256;
};

struct SessionFileSizes {
    uint64_t cells_bin = 0ull;
    uint64_t pages_bin = 0ull;
    uint64_t pages_meta = 0ull;
    uint64_t kmean_f32 = 0ull;
    uint64_t state_bin = 0ull;
    uint64_t tokens_i32 = 0ull;
    uint64_t session_json = 0ull;
};

struct SessionMeta {
    std::string schema = kSessionSchema;
    std::string created_utc;

    // Model fingerprint
    uint64_t model_file_size = 0ull;
    std::string model_head_16mib_sha256;
    std::string model_tail_16mib_sha256;

    // DLL manifest & verified DLL hashes
    std::string dll_manifest_sha256;
    std::vector<std::pair<std::string, std::string>> dll_hashes;

    // Session geometry & configuration
    uint32_t ctx_req = 0u;
    uint32_t ctx_actual = 0u;
    uint32_t batch = 0u;
    uint32_t pool_pages = 0u;
    uint32_t window_pages = 0u;
    uint64_t prefix = 0ull;
    std::string scaffold_file_sha256;  // empty => default periodic scaffold (serialized as null)
    int32_t kv_type_k = 0;
    int32_t kv_type_v = 0;
    uint32_t k_row_bytes = 0u;
    uint32_t v_row_bytes = 0u;
    std::vector<int32_t> attn_layers;
    uint32_t expect_recurrent_layers = 0u;
    int32_t vocab_size = 0;
    int32_t n_head = 0;
    int32_t n_head_kv = 0;
    int32_t head_dim_k = 0;
    int32_t head_dim_v = 0;

    bool has_kmean = false;
    uint32_t shelf_page_count = 0u;
    std::string shelf_sha256;
    std::string recurrent_sha256;
    std::string prefill_logits_sha256;

    // File inventory
    SessionFileEntry f_cells_bin;
    SessionFileEntry f_pages_bin;
    SessionFileEntry f_pages_meta;
    SessionFileEntry f_kmean_f32;
    SessionFileEntry f_state_bin;
    SessionFileEntry f_tokens_i32;

    // emitted in session.json ONLY when prefill ran with active position squeeze (`Dmax > T2`)
    bool has_pos_squeeze_read = false;
    int64_t pos_squeeze_t1 = 0LL;
    int64_t pos_squeeze_t2 = 0LL;
    int64_t pos_squeeze_dmax = 0LL;
};

struct SessionRestoreVerifyStats {
    double restore_seconds = 0.0;
    uint64_t verified_pool_slots = 0ull;
    uint64_t verified_window_cells = 0ull;
    bool verified_recurrent_match = false;
    int64_t verified_pos_max = -1;
};

// ---------------------------------------------------------------------------
// `pages.meta` Codec & 1-Page Streaming `pages.bin` Writer
// ---------------------------------------------------------------------------

inline bool write_pages_meta_file(
    const std::string & path,
    const PagesMetaData & pm,
    uint64_t & file_size_out,
    std::string & sha256_out,
    std::string & err
) {
    if (pm.n_layers == 0u || pm.page_tokens == 0u || pm.k_row_bytes == 0u || pm.v_row_bytes == 0u) {
        err = "write_pages_meta_file: invalid zero geometry";
        return false;
    }
    if (pm.page_ids.size() != static_cast<size_t>(pm.num_pages)) {
        err = "write_pages_meta_file: page_ids count mismatch";
        return false;
    }
    const uint64_t exp_csums = static_cast<uint64_t>(pm.num_pages) * static_cast<uint64_t>(pm.n_layers);
    if (static_cast<uint64_t>(pm.checksums64.size()) != exp_csums) {
        err = "write_pages_meta_file: checksums64 count mismatch";
        return false;
    }

    std::vector<uint8_t> buf;
    buf.reserve(40u + pm.page_ids.size() * sizeof(uint32_t) + pm.checksums64.size() * sizeof(uint64_t));
    auto put = [&](const void * p, size_t n) {
        const uint8_t * b = static_cast<const uint8_t *>(p);
        buf.insert(buf.end(), b, b + n);
    };
    static constexpr char kMagic[8] = {'X','1','5','P','M','E','T','1'};
    const uint32_t ver = 1u;
    put(kMagic, 8u);
    put(&ver, sizeof(ver));
    put(&pm.n_layers, sizeof(pm.n_layers));
    put(&pm.page_tokens, sizeof(pm.page_tokens));
    put(&pm.k_row_bytes, sizeof(pm.k_row_bytes));
    put(&pm.v_row_bytes, sizeof(pm.v_row_bytes));
    put(&pm.num_pages, sizeof(pm.num_pages));
    put(&pm.pages_bin_file_bytes, sizeof(pm.pages_bin_file_bytes));
    if (!pm.page_ids.empty()) {
        put(pm.page_ids.data(), pm.page_ids.size() * sizeof(uint32_t));
    }
    if (!pm.checksums64.empty()) {
        put(pm.checksums64.data(), pm.checksums64.size() * sizeof(uint64_t));
    }

    if (!detail::write_binary_file_strict(path, buf.data(), buf.size(), err)) return false;
    file_size_out = static_cast<uint64_t>(buf.size());
    return detail::sha256_bytes_cng(buf.data(), buf.size(), sha256_out, err);
}

inline bool read_pages_meta_file(
    const std::string & path,
    PagesMetaData & out,
    std::string & err
) {
    out = PagesMetaData{};
    std::vector<uint8_t> raw;
    if (!detail::read_binary_file_strict(path, raw, err)) return false;

    size_t at = 0u;
    auto take = [&](void * dst, size_t n) -> bool {
        if (n > raw.size() - at) {
            err = "read_pages_meta_file: truncated file at byte " + std::to_string(at);
            return false;
        }
        std::memcpy(dst, raw.data() + at, n);
        at += n;
        return true;
    };
    char magic[8] = {};
    uint32_t ver = 0u;
    if (!take(magic, 8u) || !take(&ver, sizeof(ver))) return false;
    if (std::memcmp(magic, "X15PMET1", 8u) != 0 || ver != 1u) {
        err = "read_pages_meta_file: invalid magic or version=" + std::to_string(ver);
        return false;
    }
    if (!take(&out.n_layers, sizeof(out.n_layers)) ||
        !take(&out.page_tokens, sizeof(out.page_tokens)) ||
        !take(&out.k_row_bytes, sizeof(out.k_row_bytes)) ||
        !take(&out.v_row_bytes, sizeof(out.v_row_bytes)) ||
        !take(&out.num_pages, sizeof(out.num_pages)) ||
        !take(&out.pages_bin_file_bytes, sizeof(out.pages_bin_file_bytes))) {
        return false;
    }
    if (out.n_layers == 0u || out.page_tokens == 0u || out.k_row_bytes == 0u || out.v_row_bytes == 0u ||
        out.n_layers > 4096u || out.num_pages > 16777216u) {
        err = "read_pages_meta_file: out-of-range geometry";
        return false;
    }
    const uint64_t n_csums = static_cast<uint64_t>(out.num_pages) * static_cast<uint64_t>(out.n_layers);
    const uint64_t rem_expected =
        static_cast<uint64_t>(out.num_pages) * sizeof(uint32_t) + n_csums * sizeof(uint64_t);
    if (static_cast<uint64_t>(raw.size() - at) != rem_expected) {
        err = "read_pages_meta_file: file byte length mismatch (actual_rem=" +
              std::to_string(raw.size() - at) + " expected=" + std::to_string(rem_expected) + ")";
        return false;
    }

    out.page_ids.resize(static_cast<size_t>(out.num_pages));
    if (out.num_pages > 0u && !take(out.page_ids.data(), out.page_ids.size() * sizeof(uint32_t))) {
        return false;
    }
    std::unordered_set<uint32_t> seen;
    seen.reserve(out.page_ids.size());
    for (uint32_t pid : out.page_ids) {
        if (!seen.insert(pid).second) {
            err = "read_pages_meta_file: duplicate page_id=" + std::to_string(pid);
            return false;
        }
    }
    out.checksums64.resize(static_cast<size_t>(n_csums));
    if (n_csums > 0ull && !take(out.checksums64.data(), out.checksums64.size() * sizeof(uint64_t))) {
        return false;
    }
    return true;
}

// Stream all pages from a RAM-resident `PoolShelf` (1 page at a time; ZERO duplicate full-shelf
// copy in RAM!) into a new `pages.bin` in `tat_shelf::PageShelf` L-A format + write `pages.meta`.
inline bool stream_ram_shelf_to_pages_bin_and_meta(
    const x15_mini::PoolShelf & shelf,
    const std::string & pages_bin_path,
    const std::string & pages_meta_path,
    uint64_t min_free_disk_margin_bytes,
    uint64_t & pages_bin_size_out,
    uint64_t & pages_meta_size_out,
    std::string & pages_meta_sha256_out,
    std::string & err
) {
    pages_bin_size_out = 0ull;
    pages_meta_size_out = 0ull;
    pages_meta_sha256_out.clear();

    PagesMetaData pm;
    pm.n_layers = shelf.n_layers();
    pm.page_tokens = shelf.page_tokens();
    pm.k_row_bytes = shelf.k_row_bytes();
    pm.v_row_bytes = shelf.v_row_bytes();
    pm.page_ids = shelf.stored_page_ids();
    pm.num_pages = static_cast<uint32_t>(pm.page_ids.size());

    if (pm.num_pages == 0u) {
        if (!detail::write_binary_file_strict(pages_bin_path, nullptr, 0u, err)) return false;
        pm.pages_bin_file_bytes = 0ull;
        pages_bin_size_out = 0ull;
        return write_pages_meta_file(pages_meta_path, pm, pages_meta_size_out, pages_meta_sha256_out, err);
    }

    bool utf8_ok = false;
    const std::wstring wpath = tat_shelf::detail::utf8_to_wide(pages_bin_path, utf8_ok);
    if (!utf8_ok || wpath.empty()) {
        err = "stream_ram_shelf_to_pages_bin_and_meta: invalid UTF-8 pages_bin_path";
        return false;
    }

    tat_shelf::ShelfConfig pcfg;
    pcfg.file_path = wpath;
    pcfg.num_layers = pm.n_layers;
    pcfg.num_pages_per_layer = pm.num_pages;
    pcfg.first_page_id = 0u;
    pcfg.chunk_bytes = static_cast<uint32_t>(shelf.layer_kv_bytes());
    pcfg.max_inflight = 1u;
    pcfg.ram_limit_bytes = 0ull;
    pcfg.min_free_disk_margin_bytes = min_free_disk_margin_bytes;
    pcfg.use_no_buffering = true;
    pcfg.create_new_only = true;
    pcfg.delete_on_close = false;

    tat_shelf::PageShelf out_ps;
    const tat_shelf::Status ost = out_ps.open(pcfg);
    if (!ost.ok()) {
        err = "stream_ram_shelf_to_pages_bin_and_meta: PageShelf::open failed (" +
              std::string(tat_shelf::error_code_name(ost.code)) + "): " + ost.message;
        return false;
    }

    std::vector<uint8_t> one_page_scratch;
    const size_t pb = shelf.page_bytes();
    for (uint32_t dense = 0u; dense < pm.num_pages; ++dense) {
        const uint32_t pid = pm.page_ids[dense];
        const uint8_t * ptr = shelf.page_ptr(pid);
        if (!ptr) {
            one_page_scratch.resize(pb);
            if (!shelf.read_page(pid, one_page_scratch.data(), pb, err)) {
                out_ps.close();
                return false;
            }
            ptr = one_page_scratch.data();
        }
        const tat_shelf::Status wst = out_ps.write_page_all_layers(dense, ptr, pb, /*cache_in_ram=*/false);
        if (!wst.ok()) {
            out_ps.close();
            err = "stream_ram_shelf_to_pages_bin_and_meta: write_page_all_layers failed at page=" +
                  std::to_string(pid) + " (" + std::string(tat_shelf::error_code_name(wst.code)) +
                  "): " + wst.message;
            return false;
        }
    }

    const tat_shelf::Status est = out_ps.export_slot_checksums(pm.checksums64, pm.num_pages);
    if (!est.ok()) {
        out_ps.close();
        err = "stream_ram_shelf_to_pages_bin_and_meta: export_slot_checksums failed: " + est.message;
        return false;
    }
    pm.pages_bin_file_bytes = out_ps.total_file_bytes();
    pages_bin_size_out = pm.pages_bin_file_bytes;
    out_ps.close();

    return write_pages_meta_file(pages_meta_path, pm, pages_meta_size_out, pages_meta_sha256_out, err);
}

// ---------------------------------------------------------------------------
// `state.bin` Serializer & Fail-Closed Deserializer (RAM + File)
// ---------------------------------------------------------------------------

inline bool serialize_session_state(
    const SessionStatePayload & st,
    std::vector<uint8_t> & out,
    std::string & err
) {
    out.clear();
    if (st.n_layers == 0u || st.pool_pages == 0u || st.max_pages == 0u || st.vocab_size == 0u) {
        err = "serialize_session_state: invalid zero geometry";
        return false;
    }
    const size_t total_slots = static_cast<size_t>(st.n_layers) * static_cast<size_t>(st.pool_pages);
    if (st.layer_loads_total.size() != static_cast<size_t>(st.n_layers) ||
        st.residency.size() != total_slots ||
        st.is_graduated.size() != static_cast<size_t>(st.max_pages) ||
        st.is_pinned.size() != static_cast<size_t>(st.max_pages) ||
        st.is_user_excluded.size() != static_cast<size_t>(st.max_pages) ||
        st.attn_exclude_mask.size() != static_cast<size_t>(st.max_pages) ||
        st.cell_orig_slots.size() != st.cell_positions.size() ||
        st.prefill_last_logits.size() != static_cast<size_t>(st.vocab_size) ||
        st.planner_blob.empty()) {
        err = "serialize_session_state: vector length mismatch";
        return false;
    }

    auto put = [&](const void * p, size_t n) {
        const uint8_t * b = static_cast<const uint8_t *>(p);
        out.insert(out.end(), b, b + n);
    };
    static constexpr char kMagic[8] = {'X','1','5','S','T','A','T','1'};
    const uint32_t ver = 1u;
    const uint64_t planner_len = static_cast<uint64_t>(st.planner_blob.size());
    const uint32_t cell_count = static_cast<uint32_t>(st.cell_positions.size());

    put(kMagic, 8u);
    put(&ver, sizeof(ver));
    put(&st.n_layers, sizeof(st.n_layers));
    put(&st.pool_pages, sizeof(st.pool_pages));
    put(&st.max_pages, sizeof(st.max_pages));
    put(&st.active_pool_slots, sizeof(st.active_pool_slots));
    put(&st.cur_far, sizeof(st.cur_far));
    put(&st.vocab_size, sizeof(st.vocab_size));
    put(&st.prefix_tokens, sizeof(st.prefix_tokens));
    put(&st.step_id, sizeof(st.step_id));
    put(&st.graduated_pages_count, sizeof(st.graduated_pages_count));
    put(&st.pinned_pages_count, sizeof(st.pinned_pages_count));
    put(&st.prefill_loads_total, sizeof(st.prefill_loads_total));
    put(&st.pool_load_bytes, sizeof(st.pool_load_bytes));

    put(st.layer_loads_total.data(), st.layer_loads_total.size() * sizeof(uint64_t));
    put(st.residency.data(), st.residency.size() * sizeof(int32_t));
    put(st.is_graduated.data(), st.is_graduated.size());
    put(st.is_pinned.data(), st.is_pinned.size());
    put(st.is_user_excluded.data(), st.is_user_excluded.size());
    put(st.attn_exclude_mask.data(), st.attn_exclude_mask.size());
    put(&planner_len, sizeof(planner_len));
    put(st.planner_blob.data(), st.planner_blob.size());
    put(&cell_count, sizeof(cell_count));
    if (cell_count > 0u) {
        put(st.cell_orig_slots.data(), st.cell_orig_slots.size() * sizeof(uint32_t));
        put(st.cell_positions.data(), st.cell_positions.size() * sizeof(int32_t));
    }
    put(st.prefill_last_logits.data(), st.prefill_last_logits.size() * sizeof(float));
    return true;
}

inline bool deserialize_session_state(
    const uint8_t * data,
    size_t len,
    SessionStatePayload & out,
    std::string & err
) {
    out = SessionStatePayload{};
    if (!data && len > 0u) {
        err = "deserialize_session_state: null data pointer";
        return false;
    }
    size_t at = 0u;
    auto take = [&](void * dst, size_t n) -> bool {
        if (n > len - at) {
            err = "deserialize_session_state: truncated state.bin at byte " + std::to_string(at);
            return false;
        }
        std::memcpy(dst, data + at, n);
        at += n;
        return true;
    };

    char magic[8] = {};
    uint32_t ver = 0u;
    if (!take(magic, 8u) || !take(&ver, sizeof(ver))) return false;
    if (std::memcmp(magic, "X15STAT1", 8u) != 0 || ver != 1u) {
        err = "deserialize_session_state: invalid magic or version=" + std::to_string(ver);
        return false;
    }

    if (!take(&out.n_layers, sizeof(out.n_layers)) ||
        !take(&out.pool_pages, sizeof(out.pool_pages)) ||
        !take(&out.max_pages, sizeof(out.max_pages)) ||
        !take(&out.active_pool_slots, sizeof(out.active_pool_slots)) ||
        !take(&out.cur_far, sizeof(out.cur_far)) ||
        !take(&out.vocab_size, sizeof(out.vocab_size)) ||
        !take(&out.prefix_tokens, sizeof(out.prefix_tokens)) ||
        !take(&out.step_id, sizeof(out.step_id)) ||
        !take(&out.graduated_pages_count, sizeof(out.graduated_pages_count)) ||
        !take(&out.pinned_pages_count, sizeof(out.pinned_pages_count)) ||
        !take(&out.prefill_loads_total, sizeof(out.prefill_loads_total)) ||
        !take(&out.pool_load_bytes, sizeof(out.pool_load_bytes))) {
        return false;
    }
    if (out.n_layers == 0u || out.pool_pages == 0u || out.max_pages == 0u || out.vocab_size == 0u ||
        out.n_layers > 4096u || out.pool_pages > 1048576u || out.max_pages > 16777216u ||
        out.vocab_size > 16777216u || out.active_pool_slots > out.pool_pages ||
        out.cur_far > out.max_pages) {
        err = "deserialize_session_state: geometry out of bounds";
        return false;
    }

    const uint64_t total_slots_u64 =
        static_cast<uint64_t>(out.n_layers) * static_cast<uint64_t>(out.pool_pages);
    if (total_slots_u64 > (1ULL << 26)) {
        err = "deserialize_session_state: total_slots too large";
        return false;
    }
    const size_t total_slots = static_cast<size_t>(total_slots_u64);
    const size_t mp = static_cast<size_t>(out.max_pages);

    out.layer_loads_total.resize(static_cast<size_t>(out.n_layers));
    out.residency.resize(total_slots);
    out.is_graduated.resize(mp);
    out.is_pinned.resize(mp);
    out.is_user_excluded.resize(mp);
    out.attn_exclude_mask.resize(mp);

    if (!take(out.layer_loads_total.data(), out.layer_loads_total.size() * sizeof(uint64_t)) ||
        !take(out.residency.data(), out.residency.size() * sizeof(int32_t)) ||
        !take(out.is_graduated.data(), mp) ||
        !take(out.is_pinned.data(), mp) ||
        !take(out.is_user_excluded.data(), mp) ||
        !take(out.attn_exclude_mask.data(), mp)) {
        return false;
    }
    auto check_bool_bytes = [&](const std::vector<uint8_t> & v, const char * name) -> bool {
        for (size_t i = 0u; i < v.size(); ++i) {
            if (v[i] > 1u) {
                err = std::string("deserialize_session_state: non-boolean byte in ") + name +
                      " at index " + std::to_string(i);
                return false;
            }
        }
        return true;
    };
    if (!check_bool_bytes(out.is_graduated, "is_graduated") ||
        !check_bool_bytes(out.is_pinned, "is_pinned") ||
        !check_bool_bytes(out.is_user_excluded, "is_user_excluded") ||
        !check_bool_bytes(out.attn_exclude_mask, "attn_exclude_mask")) {
        return false;
    }

    uint64_t planner_len = 0ull;
    if (!take(&planner_len, sizeof(planner_len))) return false;
    if (planner_len == 0ull || planner_len > static_cast<uint64_t>(len - at)) {
        err = "deserialize_session_state: invalid planner_blob length";
        return false;
    }
    out.planner_blob.resize(static_cast<size_t>(planner_len));
    if (!take(out.planner_blob.data(), out.planner_blob.size())) return false;

    uint32_t cell_count = 0u;
    if (!take(&cell_count, sizeof(cell_count))) return false;
    if (cell_count > 16777216u) {
        err = "deserialize_session_state: cell_count out of bounds";
        return false;
    }
    out.cell_orig_slots.resize(static_cast<size_t>(cell_count));
    out.cell_positions.resize(static_cast<size_t>(cell_count));
    if (cell_count > 0u) {
        if (!take(out.cell_orig_slots.data(), out.cell_orig_slots.size() * sizeof(uint32_t)) ||
            !take(out.cell_positions.data(), out.cell_positions.size() * sizeof(int32_t))) {
            return false;
        }
        for (size_t i = 0u; i < static_cast<size_t>(cell_count); ++i) {
            if (i > 0u && out.cell_orig_slots[i] <= out.cell_orig_slots[i - 1u]) {
                err = "deserialize_session_state: cell_orig_slots not strictly ascending at " +
                      std::to_string(i);
                return false;
            }
            if (out.cell_positions[i] < 0) {
                err = "deserialize_session_state: negative cell pos at " + std::to_string(i);
                return false;
            }
        }
    }

    out.prefill_last_logits.resize(static_cast<size_t>(out.vocab_size));
    if (!take(out.prefill_last_logits.data(), out.prefill_last_logits.size() * sizeof(float))) {
        return false;
    }
    for (size_t i = 0u; i < out.prefill_last_logits.size(); ++i) {
        if (!std::isfinite(out.prefill_last_logits[i])) {
            err = "deserialize_session_state: non-finite prefill_last_logits at index " + std::to_string(i);
            return false;
        }
    }
    if (at != len) {
        err = "deserialize_session_state: trailing unparsed bytes (" +
              std::to_string(len - at) + " bytes)";
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// `cells.bin` Binary Layout Parser (`llama-kv-cache.cpp:2333-2850` parity)
// ---------------------------------------------------------------------------

struct CellsBinKvLayout {
    uint32_t cell_count = 0u;
    uint32_t n_layers = 0u;
    uint32_t k_row_bytes = 0u;
    uint32_t v_row_bytes = 0u;
    uint32_t cell_ext_bytes = 0u;
    std::vector<size_t> k_layer_data_offsets;  // byte offset inside cells.bin for layer L cell 0
    std::vector<size_t> v_layer_data_offsets;  // byte offset inside cells.bin for layer L cell 0
    size_t recurrent_offset = 0u;
    size_t recurrent_bytes = 0u;

    const uint8_t * k_row_ptr(const uint8_t * cells_buf, uint32_t layer, uint32_t compacted_slot) const noexcept {
        return cells_buf + k_layer_data_offsets[layer] +
               static_cast<size_t>(compacted_slot) * static_cast<size_t>(k_row_bytes);
    }

    const uint8_t * v_row_ptr(const uint8_t * cells_buf, uint32_t layer, uint32_t compacted_slot) const noexcept {
        return cells_buf + v_layer_data_offsets[layer] +
               static_cast<size_t>(compacted_slot) * static_cast<size_t>(v_row_bytes);
    }
};

// Parse & strictly verify `cells.bin` (mem_attn + mem_recr) against expected compacted cell positions,
// layer count, K/V types, and row sizes. Auto-detects optional `llama_kv_cell_ext` width (`0..32` B)
// ONLY when EVERY cell `(pos, n_seq_id==1, seq_id==0)`, `v_trans==0`, every K/V layer descriptor,
// AND the recurrent header match 100%. Real layout (llama-context.cpp:3959-3971, flags = 0):
//   u32 io_magic `0xaf143cd8` | i32 seq_id (0) | mem_attn: u32 n_stream (1) | u32 cell_count | cells | K/V layers
//   | mem_recr (llama-memory-recurrent.cpp state_write): u32 cell_count (1) | i32 pos (last position) |
//     u32 n_seq_id (0) | u32 s_trans (0 or 2) | u32 n_layer | R/S rows.   There is NO magic before mem_recr.
inline bool parse_cells_bin_kv_layout(
    const uint8_t * data,
    size_t len,
    const std::vector<int32_t> & expected_positions,
    uint32_t expected_n_layers,
    int32_t expected_k_type,
    int32_t expected_v_type,
    uint32_t expected_k_row_bytes,
    uint32_t expected_v_row_bytes,
    CellsBinKvLayout & out,
    std::string & err
) {
    out = CellsBinKvLayout{};
    constexpr size_t kIoHead = 8u;    // io_magic + seq_id
    constexpr size_t kRecHead = 20u;  // cell_count + pos + n_seq_id + s_trans + n_layer
    if (!data || len < kIoHead + 8u + kRecHead) {
        err = "parse_cells_bin_kv_layout: buffer null or too small (" + std::to_string(len) + " B)";
        return false;
    }
    uint32_t io_magic = 0u;
    int32_t io_seq = -1;
    std::memcpy(&io_magic, data, 4u);
    std::memcpy(&io_seq, data + 4u, 4u);
    if (io_magic != kRecurrentMagic || io_seq != 0) {
        err = "parse_cells_bin_kv_layout: bad head (io_magic=" + std::to_string(io_magic) +
              ", seq_id=" + std::to_string(io_seq) + ")";
        return false;
    }
    int32_t last_pos = -1;
    for (int32_t ep : expected_positions) last_pos = (std::max)(last_pos, ep);
    // Recurrent header at `at`: exactly 1 cell at the last position, written with n_seq_id = 0 (seq_id != -1)
    const auto rec_head_ok = [&](size_t at) -> bool {
        if (at > len || len - at <= kRecHead) return false;
        uint32_t rc = 0u, rn_seq = 1u, r_strans = 1u, r_layers = 0u;
        int32_t rpos = -1;
        std::memcpy(&rc, data + at, 4u);
        std::memcpy(&rpos, data + at + 4u, 4u);
        std::memcpy(&rn_seq, data + at + 8u, 4u);
        std::memcpy(&r_strans, data + at + 12u, 4u);
        std::memcpy(&r_layers, data + at + 16u, 4u);
        return rc == 1u && rn_seq == 0u && (r_strans == 0u || r_strans == 2u) &&
               r_layers >= expected_n_layers && r_layers <= 4096u && (last_pos < 0 || rpos == last_pos);
    };
    uint32_t n_stream = 0u, cell_count = 0u;
    std::memcpy(&n_stream, data + kIoHead, 4u);
    std::memcpy(&cell_count, data + kIoHead + 4u, 4u);
    if (n_stream != 1u) {
        err = "parse_cells_bin_kv_layout: expected n_stream=1, got=" + std::to_string(n_stream);
        return false;
    }
    if (static_cast<size_t>(cell_count) != expected_positions.size()) {
        err = "parse_cells_bin_kv_layout: cell_count mismatch (cells.bin=" +
              std::to_string(cell_count) + " state.bin=" + std::to_string(expected_positions.size()) + ")";
        return false;
    }
    if (cell_count == 0u) {
        if (!rec_head_ok(kIoHead + 8u)) {
            err = "parse_cells_bin_kv_layout: bad recurrent header after 0 cells";
            return false;
        }
        out.cell_count = 0u;
        out.n_layers = expected_n_layers;
        out.k_row_bytes = expected_k_row_bytes;
        out.v_row_bytes = expected_v_row_bytes;
        out.recurrent_offset = kIoHead + 8u;
        out.recurrent_bytes = len - (kIoHead + 8u);
        return true;
    }

    static constexpr uint32_t kExtCandidates[] = {0u, 4u, 8u, 12u, 16u, 20u, 24u, 32u};
    for (uint32_t ext_b : kExtCandidates) {
        const uint64_t entry_stride = 12ull + static_cast<uint64_t>(ext_b);
        const uint64_t meta_bytes = static_cast<uint64_t>(cell_count) * entry_stride;
        if (kIoHead + 8ull + meta_bytes + 16ull >= static_cast<uint64_t>(len)) continue;

        bool meta_ok = true;
        for (uint32_t i = 0u; i < cell_count; ++i) {
            const size_t eoff = static_cast<size_t>(kIoHead + 8ull + static_cast<uint64_t>(i) * entry_stride);
            int32_t pos = -1;
            uint32_t n_seq = 0u;
            int32_t seq_id = -1;
            std::memcpy(&pos, data + eoff, 4u);
            std::memcpy(&n_seq, data + eoff + 4u, 4u);
            std::memcpy(&seq_id, data + eoff + 8u + ext_b, 4u);
            if (pos != expected_positions[i] || n_seq != 1u || seq_id != 0) {
                meta_ok = false;
                break;
            }
        }
        if (!meta_ok) continue;

        size_t at = static_cast<size_t>(kIoHead + 8ull + meta_bytes);
        uint32_t v_trans = 0u, n_layer = 0u, n_rot_k = 0u, n_rot_v = 0u;
        std::memcpy(&v_trans, data + at, 4u);      at += 4u;
        std::memcpy(&n_layer, data + at, 4u);      at += 4u;
        std::memcpy(&n_rot_k, data + at, 4u);      at += 4u;
        std::memcpy(&n_rot_v, data + at, 4u);      at += 4u;
        (void)n_rot_k;
        (void)n_rot_v;
        if (v_trans != 0u || n_layer != expected_n_layers) continue;

        const uint64_t k_layer_bytes = static_cast<uint64_t>(cell_count) * static_cast<uint64_t>(expected_k_row_bytes);
        const uint64_t v_layer_bytes = static_cast<uint64_t>(cell_count) * static_cast<uint64_t>(expected_v_row_bytes);
        std::vector<size_t> k_offs(n_layer, 0u);
        std::vector<size_t> v_offs(n_layer, 0u);
        bool kv_ok = true;

        for (uint32_t L = 0u; L < n_layer; ++L) {
            if (12ull > static_cast<uint64_t>(len - at)) { kv_ok = false; break; }
            int32_t kt = -1;
            uint64_t ksr = 0ull;
            std::memcpy(&kt, data + at, 4u);  at += 4u;
            std::memcpy(&ksr, data + at, 8u); at += 8u;
            if (kt != expected_k_type || ksr != static_cast<uint64_t>(expected_k_row_bytes) ||
                k_layer_bytes > static_cast<uint64_t>(len - at)) {
                kv_ok = false;
                break;
            }
            k_offs[L] = at;
            at += static_cast<size_t>(k_layer_bytes);
        }
        if (!kv_ok) continue;

        for (uint32_t L = 0u; L < n_layer; ++L) {
            if (12ull > static_cast<uint64_t>(len - at)) { kv_ok = false; break; }
            int32_t vt = -1;
            uint64_t vsr = 0ull;
            std::memcpy(&vt, data + at, 4u);  at += 4u;
            std::memcpy(&vsr, data + at, 8u); at += 8u;
            if (vt != expected_v_type || vsr != static_cast<uint64_t>(expected_v_row_bytes) ||
                v_layer_bytes > static_cast<uint64_t>(len - at)) {
                kv_ok = false;
                break;
            }
            v_offs[L] = at;
            at += static_cast<size_t>(v_layer_bytes);
        }
        if (!kv_ok) continue;

        if (!rec_head_ok(at)) continue;

        out.cell_count = cell_count;
        out.n_layers = n_layer;
        out.k_row_bytes = expected_k_row_bytes;
        out.v_row_bytes = expected_v_row_bytes;
        out.cell_ext_bytes = ext_b;
        out.k_layer_data_offsets = std::move(k_offs);
        out.v_layer_data_offsets = std::move(v_offs);
        out.recurrent_offset = at;
        out.recurrent_bytes = len - at;
        return true;
    }

    err = "parse_cells_bin_kv_layout: failed to match cells.bin KV+recurrent structure "
          "(cell_count=" + std::to_string(cell_count) + ", n_layers=" +
          std::to_string(expected_n_layers) + ", bytes=" + std::to_string(len) + ")";
    return false;
}

// ---------------------------------------------------------------------------
// `session.json` Serializer, Strict Parser, & Match Validator
// ---------------------------------------------------------------------------

constexpr const char * kSelfHashKey = ",\"self_sha256\":\"";

inline std::string serialize_session_meta_json(const SessionMeta & m) {
    auto emit_file = [](const SessionFileEntry & fe) -> std::string {
        std::ostringstream o;
        o << "{\"size\":" << fe.size << ",\"sha256\":"
          << (fe.has_sha256 ? detail::json_escape(fe.sha256) : std::string("null")) << "}";
        return o.str();
    };

    std::ostringstream js;
    js << "{"
       << "\"schema\":" << detail::json_escape(m.schema) << ","
       << "\"created_utc\":" << detail::json_escape(m.created_utc) << ","
       << "\"model_file_size\":" << m.model_file_size << ","
       << "\"model_head_16mib_sha256\":" << detail::json_escape(m.model_head_16mib_sha256) << ","
       << "\"model_tail_16mib_sha256\":" << detail::json_escape(m.model_tail_16mib_sha256) << ","
       << "\"dll_manifest_sha256\":" << detail::json_escape(m.dll_manifest_sha256) << ","
       << "\"dll_hashes\":{";
    for (size_t i = 0u; i < m.dll_hashes.size(); ++i) {
        if (i) js << ',';
        js << detail::json_escape(m.dll_hashes[i].first) << ":"
           << detail::json_escape(m.dll_hashes[i].second);
    }
    js << "},"
       << "\"ctx_req\":" << m.ctx_req << ","
       << "\"ctx_actual\":" << m.ctx_actual << ","
       << "\"batch\":" << m.batch << ","
       << "\"pool_pages\":" << m.pool_pages << ","
       << "\"window_pages\":" << m.window_pages << ","
       << "\"prefix\":" << m.prefix << ","
       << "\"scaffold_file_sha256\":"
       << (m.scaffold_file_sha256.empty() ? std::string("null") : detail::json_escape(m.scaffold_file_sha256)) << ","
       << "\"kv_type_k\":" << m.kv_type_k << ","
       << "\"kv_type_v\":" << m.kv_type_v << ","
       << "\"k_row_bytes\":" << m.k_row_bytes << ","
       << "\"v_row_bytes\":" << m.v_row_bytes << ","
       << "\"attn_layers\":[";
    for (size_t i = 0u; i < m.attn_layers.size(); ++i) {
        if (i) js << ',';
        js << m.attn_layers[i];
    }
    js << "],"
       << "\"expect_recurrent_layers\":" << m.expect_recurrent_layers << ","
       << "\"vocab_size\":" << m.vocab_size << ","
       << "\"n_head\":" << m.n_head << ","
       << "\"n_head_kv\":" << m.n_head_kv << ","
       << "\"head_dim_k\":" << m.head_dim_k << ","
       << "\"head_dim_v\":" << m.head_dim_v << ","
       << "\"has_kmean\":" << (m.has_kmean ? "true" : "false") << ","
       << "\"shelf_page_count\":" << m.shelf_page_count << ","
       << "\"shelf_sha256\":" << detail::json_escape(m.shelf_sha256) << ","
       << "\"recurrent_sha256\":" << detail::json_escape(m.recurrent_sha256) << ","
       << "\"prefill_logits_sha256\":" << detail::json_escape(m.prefill_logits_sha256) << ","
       << "\"files\":{"
       << "\"cells.bin\":" << emit_file(m.f_cells_bin) << ","
       << "\"pages.bin\":" << emit_file(m.f_pages_bin) << ","
       << "\"pages.meta\":" << emit_file(m.f_pages_meta) << ",";
    if (m.has_kmean) {
        js << "\"kmean.f32\":" << emit_file(m.f_kmean_f32) << ",";
    }
    js << "\"state.bin\":" << emit_file(m.f_state_bin) << ","
       << "\"tokens.i32\":" << emit_file(m.f_tokens_i32)
       << "}";
    if (m.has_pos_squeeze_read) {
        js << ",\"pos_squeeze_read\":{"
           << "\"t1\":" << m.pos_squeeze_t1 << ","
           << "\"t2\":" << m.pos_squeeze_t2 << ","
           << "\"dmax\":" << m.pos_squeeze_dmax
           << "}";
    }
    // The description carries its own fingerprint, so that
    // a change of ANY byte (also in fields no other file can confirm, such as shelf_sha256 or created_utc) is refused.
    const std::string body = js.str();
    std::string self_hex, herr;
    if (!detail::sha256_bytes_cng(body.data(), body.size(), self_hex, herr)) {
        throw std::runtime_error("SESSION_SAVE_META_HASH_FAIL: " + herr);
    }
    return body + kSelfHashKey + self_hex + "\"}\n";
}

// The last bytes must be exactly `,"self_sha256":"<64 hex>"}\n`, and the digest must match everything before them.
inline bool check_session_self_hash(const std::string & text, std::string & err) {
    const std::string key = kSelfHashKey;
    const std::string tail = "\"}\n";
    const size_t need = key.size() + 64u + tail.size();
    if (text.size() <= need) {
        err = "session.json is too short to carry self_sha256";
        return false;
    }
    const size_t body_len = text.size() - need;
    const std::string hex = text.substr(body_len + key.size(), 64u);
    if (text.compare(body_len, key.size(), key) != 0 || !detail::is_hex64(hex) ||
        text.compare(text.size() - tail.size(), tail.size(), tail) != 0) {
        err = "session.json does not end with self_sha256";
        return false;
    }
    std::string got;
    if (!detail::sha256_bytes_cng(text.data(), body_len, got, err)) return false;
    if (got != hex) {
        err = "session.json self_sha256 mismatch (the file was changed after it was written)";
        return false;
    }
    return true;
}

inline bool parse_session_meta_json(const std::string & text, SessionMeta & out, std::string & err) {
    out = SessionMeta{};
    if (!check_session_self_hash(text, err)) return false;
    detail::JsonParser parser{text.data(), text.data() + text.size()};
    detail::JsonVal root;
    if (!parser.parse_root(root, err)) return false;
    if (root.kind != detail::JsonVal::Kind::kObject) {
        err = "session.json root must be a JSON object";
        return false;
    }

    bool scaf_null = false;
    if (!detail::json_get_str(root, "schema", out.schema, err) ||
        !detail::json_get_str(root, "created_utc", out.created_utc, err) ||
        !detail::json_get_u64(root, "model_file_size", out.model_file_size, err) ||
        !detail::json_get_str(root, "model_head_16mib_sha256", out.model_head_16mib_sha256, err) ||
        !detail::json_get_str(root, "model_tail_16mib_sha256", out.model_tail_16mib_sha256, err) ||
        !detail::json_get_str(root, "dll_manifest_sha256", out.dll_manifest_sha256, err) ||
        !detail::json_get_u32(root, "ctx_req", out.ctx_req, err) ||
        !detail::json_get_u32(root, "ctx_actual", out.ctx_actual, err) ||
        !detail::json_get_u32(root, "batch", out.batch, err) ||
        !detail::json_get_u32(root, "pool_pages", out.pool_pages, err) ||
        !detail::json_get_u32(root, "window_pages", out.window_pages, err) ||
        !detail::json_get_u64(root, "prefix", out.prefix, err) ||
        !detail::json_get_nullable_str(root, "scaffold_file_sha256", out.scaffold_file_sha256, scaf_null, err) ||
        !detail::json_get_i32(root, "kv_type_k", out.kv_type_k, err) ||
        !detail::json_get_i32(root, "kv_type_v", out.kv_type_v, err) ||
        !detail::json_get_u32(root, "k_row_bytes", out.k_row_bytes, err) ||
        !detail::json_get_u32(root, "v_row_bytes", out.v_row_bytes, err) ||
        !detail::json_get_u32(root, "expect_recurrent_layers", out.expect_recurrent_layers, err) ||
        !detail::json_get_i32(root, "vocab_size", out.vocab_size, err) ||
        !detail::json_get_i32(root, "n_head", out.n_head, err) ||
        !detail::json_get_i32(root, "n_head_kv", out.n_head_kv, err) ||
        !detail::json_get_i32(root, "head_dim_k", out.head_dim_k, err) ||
        !detail::json_get_i32(root, "head_dim_v", out.head_dim_v, err) ||
        !detail::json_get_bool(root, "has_kmean", out.has_kmean, err) ||
        !detail::json_get_u32(root, "shelf_page_count", out.shelf_page_count, err) ||
        !detail::json_get_str(root, "shelf_sha256", out.shelf_sha256, err) ||
        !detail::json_get_str(root, "recurrent_sha256", out.recurrent_sha256, err) ||
        !detail::json_get_str(root, "prefill_logits_sha256", out.prefill_logits_sha256, err)) {
        return false;
    }
    if (out.schema != kSessionSchema) {
        err = "session.json unsupported schema: " + out.schema + " (expected " + kSessionSchema + ")";
        return false;
    }
    if (!detail::is_hex64(out.model_head_16mib_sha256) ||
        !detail::is_hex64(out.model_tail_16mib_sha256) ||
        !detail::is_hex64(out.dll_manifest_sha256) ||
        !detail::is_hex64(out.shelf_sha256) ||
        !detail::is_hex64(out.recurrent_sha256) ||
        !detail::is_hex64(out.prefill_logits_sha256) ||
        (!scaf_null && !detail::is_hex64(out.scaffold_file_sha256))) {
        err = "session.json malformed SHA-256 hex digest";
        return false;
    }

    const detail::JsonVal * dlls = root.find("dll_hashes");
    if (!dlls || dlls->kind != detail::JsonVal::Kind::kObject || dlls->obj.empty()) {
        err = "session.json missing or empty dll_hashes object";
        return false;
    }
    for (const auto & kv : dlls->obj) {
        if (kv.second.kind != detail::JsonVal::Kind::kString || !detail::is_hex64(kv.second.str)) {
            err = "session.json invalid dll_hashes entry for " + kv.first;
            return false;
        }
        out.dll_hashes.emplace_back(kv.first, kv.second.str);
    }

    const detail::JsonVal * layers = root.find("attn_layers");
    if (!layers || layers->kind != detail::JsonVal::Kind::kArray || layers->arr.empty()) {
        err = "session.json missing or empty attn_layers array";
        return false;
    }
    for (const auto & el : layers->arr) {
        if (el.kind != detail::JsonVal::Kind::kUint ||
            el.u64 > static_cast<uint64_t>((std::numeric_limits<int32_t>::max)())) {
            err = "session.json invalid attn_layers element";
            return false;
        }
        out.attn_layers.push_back(static_cast<int32_t>(el.u64));
    }

    const detail::JsonVal * files = root.find("files");
    if (!files || files->kind != detail::JsonVal::Kind::kObject) {
        err = "session.json missing files object";
        return false;
    }
    auto parse_fe = [&](const char * name, bool require_sha, SessionFileEntry & fe_out) -> bool {
        const detail::JsonVal * ent = files->find(name);
        if (!ent || ent->kind != detail::JsonVal::Kind::kObject) {
            err = std::string("session.json missing files entry: ") + name;
            return false;
        }
        if (!detail::json_get_u64(*ent, "size", fe_out.size, err)) return false;
        bool is_null = false;
        if (!detail::json_get_nullable_str(*ent, "sha256", fe_out.sha256, is_null, err)) return false;
        fe_out.has_sha256 = !is_null;
        if (require_sha && !fe_out.has_sha256) {
            err = std::string("session.json missing required sha256 for file: ") + name;
            return false;
        }
        if (fe_out.has_sha256 && !detail::is_hex64(fe_out.sha256)) {
            err = std::string("session.json malformed sha256 for file: ") + name;
            return false;
        }
        return true;
    };
    if (!parse_fe("cells.bin",  true,  out.f_cells_bin) ||
        !parse_fe("pages.bin",  false, out.f_pages_bin) ||
        !parse_fe("pages.meta", true,  out.f_pages_meta) ||
        !parse_fe("state.bin",  true,  out.f_state_bin) ||
        !parse_fe("tokens.i32", true,  out.f_tokens_i32)) {
        return false;
    }
    if (out.has_kmean) {
        if (!parse_fe("kmean.f32", true, out.f_kmean_f32)) return false;
    }
    const size_t exp_file_keys = out.has_kmean ? 6u : 5u;
    if (files->obj.size() != exp_file_keys) {
        err = "session.json unexpected file entry count in 'files' object";
        return false;
    }

    // optional `pos_squeeze_read` (`t1, t2, dmax`)
    const detail::JsonVal * psr = root.find("pos_squeeze_read");
    if (psr != nullptr) {
        if (psr->kind != detail::JsonVal::Kind::kObject || psr->obj.size() != 3u) {
            err = "session.json pos_squeeze_read must be an object with exact keys t1, t2, dmax";
            return false;
        }
        uint64_t t1_u = 0ull, t2_u = 0ull, dm_u = 0ull;
        if (!detail::json_get_u64(*psr, "t1", t1_u, err) ||
            !detail::json_get_u64(*psr, "t2", t2_u, err) ||
            !detail::json_get_u64(*psr, "dmax", dm_u, err)) {
            return false;
        }
        const uint64_t kMaxI64 = static_cast<uint64_t>((std::numeric_limits<int64_t>::max)());
        if (t1_u > kMaxI64 || t2_u > kMaxI64 || dm_u > kMaxI64 ||
            (t1_u % 1024ull) != 0ull || (t2_u % 1024ull) != 0ull || (dm_u % 1024ull) != 0ull ||
            t2_u <= t1_u || dm_u <= t2_u) {
            err = "session.json invalid pos_squeeze_read values";
            return false;
        }
        out.has_pos_squeeze_read = true;
        out.pos_squeeze_t1 = static_cast<int64_t>(t1_u);
        out.pos_squeeze_t2 = static_cast<int64_t>(t2_u);
        out.pos_squeeze_dmax = static_cast<int64_t>(dm_u);
    }
    return true;
}

// Strict metadata comparison. Fails closed on ANY mismatch with exact field diagnostic.
inline bool validate_session_meta_match(
    const SessionMeta & saved,
    const SessionMeta & current,
    bool check_post_model_fields,
    std::string & err
) {
    if (saved.schema != kSessionSchema) {
        err = "SESSION_MISMATCH: schema saved='" + saved.schema + "' expected='" + kSessionSchema + "'";
        return false;
    }
    if (saved.model_file_size != current.model_file_size) {
        err = "SESSION_MISMATCH: model_file_size saved=" + std::to_string(saved.model_file_size) +
              " current=" + std::to_string(current.model_file_size);
        return false;
    }
    if (saved.model_head_16mib_sha256 != current.model_head_16mib_sha256) {
        err = "SESSION_MISMATCH: model_head_16mib_sha256 saved=" + saved.model_head_16mib_sha256 +
              " current=" + current.model_head_16mib_sha256;
        return false;
    }
    if (saved.model_tail_16mib_sha256 != current.model_tail_16mib_sha256) {
        err = "SESSION_MISMATCH: model_tail_16mib_sha256 saved=" + saved.model_tail_16mib_sha256 +
              " current=" + current.model_tail_16mib_sha256;
        return false;
    }
    if (saved.dll_manifest_sha256 != current.dll_manifest_sha256) {
        err = "SESSION_MISMATCH: dll_manifest_sha256 saved=" + saved.dll_manifest_sha256 +
              " current=" + current.dll_manifest_sha256;
        return false;
    }
    {
        std::map<std::string, std::string> ms(saved.dll_hashes.begin(), saved.dll_hashes.end());
        std::map<std::string, std::string> mc(current.dll_hashes.begin(), current.dll_hashes.end());
        if (ms != mc) {
            err = "SESSION_MISMATCH: dll_hashes differ between saved session and current runtime";
            return false;
        }
    }
    if (saved.ctx_req != current.ctx_req) {
        err = "SESSION_MISMATCH: ctx saved=" + std::to_string(saved.ctx_req) +
              " current=" + std::to_string(current.ctx_req);
        return false;
    }
    if (saved.batch != current.batch) {
        err = "SESSION_MISMATCH: batch saved=" + std::to_string(saved.batch) +
              " current=" + std::to_string(current.batch);
        return false;
    }
    if (saved.pool_pages != current.pool_pages) {
        err = "SESSION_MISMATCH: pool_pages (F) saved=" + std::to_string(saved.pool_pages) +
              " current=" + std::to_string(current.pool_pages);
        return false;
    }
    if (saved.window_pages != current.window_pages) {
        err = "SESSION_MISMATCH: window_pages (W) saved=" + std::to_string(saved.window_pages) +
              " current=" + std::to_string(current.window_pages);
        return false;
    }
    if (saved.prefix != current.prefix) {
        err = "SESSION_MISMATCH: prefix saved=" + std::to_string(saved.prefix) +
              " current=" + std::to_string(current.prefix);
        return false;
    }
    if (saved.scaffold_file_sha256 != current.scaffold_file_sha256) {
        err = "SESSION_MISMATCH: scaffold_file_sha256 saved=" +
              (saved.scaffold_file_sha256.empty() ? std::string("<default>") : saved.scaffold_file_sha256) +
              " current=" +
              (current.scaffold_file_sha256.empty() ? std::string("<default>") : current.scaffold_file_sha256);
        return false;
    }
    if (saved.attn_layers != current.attn_layers) {
        err = "SESSION_MISMATCH: attn_layers list differs";
        return false;
    }
    if (saved.expect_recurrent_layers != current.expect_recurrent_layers) {
        err = "SESSION_MISMATCH: expect_recurrent_layers saved=" +
              std::to_string(saved.expect_recurrent_layers) + " current=" +
              std::to_string(current.expect_recurrent_layers);
        return false;
    }
    // resuming an unsqueezed session with squeeze is allowed;
    // resuming a squeezed session MUST match `(t1, t2, dmax)` identically.
    if (saved.has_pos_squeeze_read) {
        if (!current.has_pos_squeeze_read ||
            saved.pos_squeeze_t1 != current.pos_squeeze_t1 ||
            saved.pos_squeeze_t2 != current.pos_squeeze_t2 ||
            saved.pos_squeeze_dmax != current.pos_squeeze_dmax) {
            err = "SESSION_MISMATCH: session was read with pos_squeeze_read(t1=" +
                  std::to_string(saved.pos_squeeze_t1) + ",t2=" +
                  std::to_string(saved.pos_squeeze_t2) + ",dmax=" +
                  std::to_string(saved.pos_squeeze_dmax) + ") which differs from current args";
            return false;
        }
    }
    if (check_post_model_fields) {
        if (saved.ctx_actual != current.ctx_actual) {
            err = "SESSION_MISMATCH: ctx_actual saved=" + std::to_string(saved.ctx_actual) +
                  " current=" + std::to_string(current.ctx_actual);
            return false;
        }
        if (saved.kv_type_k != current.kv_type_k || saved.kv_type_v != current.kv_type_v) {
            err = "SESSION_MISMATCH: kv_type saved=(" + std::to_string(saved.kv_type_k) + "," +
                  std::to_string(saved.kv_type_v) + ") current=(" + std::to_string(current.kv_type_k) +
                  "," + std::to_string(current.kv_type_v) + ")";
            return false;
        }
        if (saved.k_row_bytes != current.k_row_bytes || saved.v_row_bytes != current.v_row_bytes) {
            err = "SESSION_MISMATCH: row_bytes saved=(" + std::to_string(saved.k_row_bytes) + "," +
                  std::to_string(saved.v_row_bytes) + ") current=(" + std::to_string(current.k_row_bytes) +
                  "," + std::to_string(current.v_row_bytes) + ")";
            return false;
        }
        if (saved.vocab_size != current.vocab_size ||
            saved.n_head != current.n_head ||
            saved.n_head_kv != current.n_head_kv ||
            saved.head_dim_k != current.head_dim_k ||
            saved.head_dim_v != current.head_dim_v) {
            err = "SESSION_MISMATCH: model geometry (vocab/heads/head_dim) differs";
            return false;
        }
    }
    return true;
}

// Verify session directory path (rejects `.partial` & missing `session.json`), parse `session.json`,
// and verify EVERY file's existence, byte size, and SHA-256 (`pages.bin` verified via size here +
// header/XXH64 checksum64 via `pages.meta` on open & read).
inline bool verify_session_dir_and_files(
    const std::string & raw_dir,
    SessionMeta & meta_out,
    SessionFileSizes & sizes_out,
    std::string & err
) {
    namespace fs = std::filesystem;
    meta_out = SessionMeta{};
    sizes_out = SessionFileSizes{};

    const std::string dir = normalize_dir_path_strip_trailing(raw_dir);
    if (dir.empty()) {
        err = "SESSION_LOAD_REJECT: empty session directory";
        return false;
    }
    if (has_partial_suffix(dir)) {
        err = "SESSION_LOAD_REJECT: refusing to load incomplete '.partial' session directory: " + dir;
        return false;
    }
    std::error_code ec;
    if (!fs::exists(dir, ec) || !fs::is_directory(dir, ec)) {
        err = "SESSION_LOAD_REJECT: session directory does not exist: " + dir;
        return false;
    }

    const fs::path sj_path = fs::path(dir) / "session.json";
    if (!fs::exists(sj_path, ec) || !fs::is_regular_file(sj_path, ec)) {
        err = "SESSION_LOAD_REJECT: missing session.json in " + dir;
        return false;
    }
    std::vector<uint8_t> sj_raw;
    if (!detail::read_binary_file_strict(sj_path.string(), sj_raw, err)) return false;
    sizes_out.session_json = static_cast<uint64_t>(sj_raw.size());
    const std::string sj_str(reinterpret_cast<const char *>(sj_raw.data()), sj_raw.size());
    if (!parse_session_meta_json(sj_str, meta_out, err)) {
        err = "SESSION_LOAD_REJECT: " + err;
        return false;
    }

    auto verify_one = [&](const char * fname, const SessionFileEntry & fe, uint64_t & out_sz) -> bool {
        const fs::path fp = fs::path(dir) / fname;
        std::error_code e2;
        if (!fs::exists(fp, e2) || !fs::is_regular_file(fp, e2)) {
            err = std::string("SESSION_FILE_MISSING: ") + fp.string();
            return false;
        }
        const uint64_t disk_sz = fs::file_size(fp, e2);
        if (e2) {
            err = std::string("SESSION_FILE_SIZE_ERROR: ") + fp.string();
            return false;
        }
        if (disk_sz != fe.size) {
            err = std::string("SESSION_FILE_SIZE_MISMATCH: ") + fname +
                  " disk=" + std::to_string(disk_sz) + " expected=" + std::to_string(fe.size);
            return false;
        }
        out_sz = disk_sz;
        if (fe.has_sha256) {
            uint64_t hashed_sz = 0ull;
            std::string got_sha;
            if (!detail::sha256_file_cng(fp.string(), hashed_sz, got_sha, err)) return false;
            if (hashed_sz != fe.size || got_sha != fe.sha256) {
                err = std::string("SESSION_FILE_SHA256_MISMATCH: ") + fname +
                      " got=" + got_sha + " expected=" + fe.sha256;
                return false;
            }
        }
        return true;
    };

    if (!verify_one("cells.bin",  meta_out.f_cells_bin,  sizes_out.cells_bin) ||
        !verify_one("pages.bin",  meta_out.f_pages_bin,  sizes_out.pages_bin) ||
        !verify_one("pages.meta", meta_out.f_pages_meta, sizes_out.pages_meta) ||
        !verify_one("state.bin",  meta_out.f_state_bin,  sizes_out.state_bin) ||
        !verify_one("tokens.i32", meta_out.f_tokens_i32, sizes_out.tokens_i32)) {
        return false;
    }
    if (meta_out.has_kmean) {
        if (!verify_one("kmean.f32", meta_out.f_kmean_f32, sizes_out.kmean_f32)) return false;
    }
    return true;
}

// Verify that `tokens_prefix[0..prefix-1]` matches `tokens.i32` byte-for-byte.
inline bool verify_tokens_i32_matches_prefix(
    const std::string & tokens_i32_path,
    const int32_t * prefix_tokens,
    uint64_t prefix_count,
    std::string & err
) {
    if (!prefix_tokens && prefix_count > 0ull) {
        err = "verify_tokens_i32_matches_prefix: null prefix_tokens";
        return false;
    }
    std::vector<uint8_t> raw;
    if (!detail::read_binary_file_strict(tokens_i32_path, raw, err)) return false;
    const uint64_t exp_bytes = prefix_count * sizeof(int32_t);
    if (static_cast<uint64_t>(raw.size()) != exp_bytes) {
        err = "SESSION_TOKENS_LENGTH_MISMATCH: tokens.i32 bytes=" + std::to_string(raw.size()) +
              " expected=" + std::to_string(exp_bytes);
        return false;
    }
    if (exp_bytes > 0ull && std::memcmp(raw.data(), prefix_tokens, static_cast<size_t>(exp_bytes)) != 0) {
        err = "SESSION_TOKENS_CONTENT_MISMATCH: --tokens prefix [0," + std::to_string(prefix_count) +
              ") differs from saved tokens.i32";
        return false;
    }
    return true;
}

// Deterministic uniform-stride selection helper that always includes index 0, middle, and last
// when `n > max_keep >= 3`.
inline void pick_deterministic_verify_indices(size_t n, size_t max_keep, std::vector<size_t> & out) {
    out.clear();
    if (n == 0u || max_keep == 0u) return;
    if (n <= max_keep) {
        out.resize(n);
        for (size_t i = 0u; i < n; ++i) out[i] = i;
        return;
    }
    out.reserve(max_keep);
    std::unordered_set<size_t> seen;
    seen.reserve(max_keep * 2u);
    auto push_u = [&](size_t idx) {
        if (idx < n && out.size() < max_keep && seen.insert(idx).second) {
            out.push_back(idx);
        }
    };
    push_u(0u);
    push_u(n - 1u);
    push_u(n / 2u);
    for (size_t k = 0u; k < max_keep && out.size() < max_keep; ++k) {
        const size_t idx = (k * n) / max_keep;
        push_u(idx);
    }
    for (size_t idx = 0u; idx < n && out.size() < max_keep; ++idx) {
        push_u(idx);
    }
    std::sort(out.begin(), out.end());
}

// ---------------------------------------------------------------------------
// Synthetic Self-Tests (`run_session_store_self_tests`, zero model/DLL, <= 4 MiB)
// ---------------------------------------------------------------------------

inline bool run_session_store_self_tests(std::string & err) {
    namespace fs = std::filesystem;

    // RAII temporary root folder (always removed on return or error)
    const fs::path temp_root =
        fs::temp_directory_path() /
        ("x15_e7_selftest_" + std::to_string(::GetCurrentProcessId()) + "_" +
         std::to_string(::GetTickCount64()));
    struct TempDirGuard {
        fs::path dir;
        ~TempDirGuard() noexcept {
            std::error_code ec;
            fs::remove_all(dir, ec);
        }
    } temp_guard{temp_root};
    {
        std::error_code ec;
        fs::create_directories(temp_root, ec);
        if (ec) {
            err = "session selftest: failed creating temp root: " + temp_root.string();
            return false;
        }
    }

    // ---- Test A: PoolPlanner serialize -> deserialize behavioral identity + tamper rejection ----
    {
        pool::Config cfg{3, 4, 16};
        pool::PoolPlanner orig;
        if (!orig.init(cfg, err)) return false;
        for (int s = 0; s < 4; ++s) {
            if (!orig.set_initial(s, s, err)) return false;
        }
        if (!orig.graduate(0, true, err) || !orig.graduate(1, true, err) ||
            !orig.graduate(2, false, err) || !orig.graduate(3, false, err)) {
            return false;
        }
        std::vector<pool::Load> tmp_l;
        if (!orig.begin_step(1, err)) return false;
        const int init_all[2] = {5, 6};
        if (!orig.insert_all(init_all, 2, false, tmp_l, err)) return false;
        // Pages 5 and 6 were touched in step 1 and slots 0/1 are pinned, so page 7 needs its own step.
        if (!orig.begin_step(2, err)) return false;
        const int init_l1[1] = {7};
        if (!orig.insert_layer(1, init_l1, 1, tmp_l, err)) return false;
        if (!orig.begin_step(3, err)) return false;
        const int pin_p[1] = {8};
        if (!orig.insert_all(pin_p, 1, true, tmp_l, err)) return false;  // 3 pinned slots: 0,1,8; 1 evictable slot!

        std::vector<uint8_t> blob;
        if (!orig.serialize(blob, err)) return false;

        pool::PoolPlanner restored;
        size_t consumed = 0u;
        if (!restored.deserialize(blob.data(), blob.size(), consumed, err) || consumed != blob.size()) {
            err = "session selftest A: PoolPlanner deserialize failed: " + err;
            return false;
        }
        if (!orig.equals_exact(restored)) {
            err = "session selftest A: deserialized PoolPlanner differs from original";
            return false;
        }

        // Verify min_max_pages expansion works cleanly too
        pool::PoolPlanner expanded;
        if (!expanded.deserialize(blob.data(), blob.size(), consumed, err, /*min_max_pages=*/32) ||
            expanded.config().max_pages != 32) {
            err = "session selftest A: PoolPlanner min_max_pages expansion failed: " + err;
            return false;
        }

        // Run 40 deterministic steps with insert_all + insert_layer on both orig & restored
        for (uint64_t step = 4; step <= 43; ++step) {
            if (!orig.begin_step(step, err) || !restored.begin_step(step, err)) return false;
            const int pa = static_cast<int>(9 + (step % 7));
            const int pb = static_cast<int>(2 + ((step * 3) % 14));
            std::vector<pool::Load> la, lb;
            const bool oka = orig.insert_layer(static_cast<int>(step % 3), &pa, 1, la, err);
            std::string err_b;
            const bool okb = restored.insert_layer(static_cast<int>(step % 3), &pa, 1, lb, err_b);
            if (!oka || !okb || la.size() != lb.size()) {
                err = "session selftest A: step " + std::to_string(step) + " load parity failed";
                return false;
            }
            for (size_t i = 0u; i < la.size(); ++i) {
                if (la[i].layer != lb[i].layer || la[i].slot != lb[i].slot ||
                    la[i].page != lb[i].page || la[i].evicted_page != lb[i].evicted_page) {
                    err = "session selftest A: step " + std::to_string(step) + " load entry mismatch";
                    return false;
                }
            }
            (void)pb;
        }
        if (!orig.equals_exact(restored)) {
            err = "session selftest A: post-40-step PoolPlanner state diverged";
            return false;
        }

        // Truncated & corrupted blobs MUST fail closed
        pool::PoolPlanner bad_p;
        std::string perr;
        if (bad_p.deserialize(blob.data(), blob.size() - 1u, consumed, perr)) {
            err = "session selftest A: accepted truncated PoolPlanner blob";
            return false;
        }
        auto bad_magic = blob;
        bad_magic[0] ^= 0x01u;
        if (bad_p.deserialize(bad_magic.data(), bad_magic.size(), consumed, perr)) {
            err = "session selftest A: accepted corrupted PoolPlanner magic";
            return false;
        }
    }

    // ---- Test B: Full Synthetic Session Round-Trip + All 7 Files 1-Byte Tamper + .partial Rejection ----
    {
        // Geometry: n_layers=2, F=2, W=2, prefix=384 (6 pages), graduated=4 pages (0..3),
        // recent window=2 pages (4..5). Physical KV slots have a hole + wrap-around!
        constexpr uint32_t kL = 2u;
        constexpr uint32_t kPT = 64u;
        constexpr uint32_t kRow = 64u;  // 64 B/row => 4096 B K, 4096 B V => 8192 B/chunk (sector-aligned!)
        constexpr uint32_t kF = 2u;
        constexpr uint32_t kW = 2u;
        constexpr uint32_t kPrefix = 384u;
        constexpr uint32_t kCtx = 512u;
        constexpr uint32_t kVocab = 32u;
        constexpr uint32_t kKvTypeQ4_0 = 2u;

        // Fake model file (64 KiB) for head/tail fingerprint
        const fs::path model_fp = temp_root / "fake_model.gguf";
        std::vector<uint8_t> model_bytes(65536u);
        for (size_t i = 0u; i < model_bytes.size(); ++i) {
            model_bytes[i] = static_cast<uint8_t>((i * 37u + 13u) & 0xFFu);
        }
        if (!detail::write_binary_file_strict(model_fp.string(), model_bytes.data(), model_bytes.size(), err)) {
            return false;
        }

        // Build ShelfRam with 4 graduated pages (0..3)
        x15_mini::ShelfRam ram_shelf;
        if (!ram_shelf.init(kL, kPT, kRow, kRow, 4u, err)) return false;
        for (uint32_t p = 0u; p < 4u; ++p) {
            std::vector<uint8_t> pbuf(ram_shelf.page_bytes());
            for (size_t i = 0u; i < pbuf.size(); ++i) {
                pbuf[i] = static_cast<uint8_t>((p * 53u + i * 7u + 3u) & 0xFFu);
            }
            if (!ram_shelf.store_page(p, pbuf.data(), pbuf.size(), err)) return false;
        }
        x15_mini::PoolShelf ps_ram;
        ps_ram.bind_ram(ram_shelf);

        // Build KvSlotTracker with hole + wrap-around for recent window pages 4..5
        x15_mini::KvSlotTracker tr;
        if (!tr.init(kCtx, 0u, err)) return false;
        for (int32_t p = 0; p < 5; ++p) {
            std::vector<int32_t> pos(kPT);
            for (uint32_t i = 0u; i < kPT; ++i) pos[i] = p * static_cast<int32_t>(kPT) + static_cast<int32_t>(i);
            std::vector<int64_t> pred;
            if (!tr.predict_find_slot(kPT, pred, err) ||
                !tr.verify_and_commit_batch(0, pos, pred, pred, err)) {
                return false;
            }
        }
        // Remove pages 2 & 3 -> frees [128..255], leaving pool [0..127] and page 4 at [256..319]
        uint32_t rmc = 0u;
        if (!tr.apply_seq_rm(0, 128, 256, 319, rmc, err) || rmc != 128u) return false;
        // Decode page 5 -> wraps into [128..191]! Hole at [192..255], page 4 at [256..319]!
        {
            std::vector<int32_t> pos(kPT);
            for (uint32_t i = 0u; i < kPT; ++i) pos[i] = 320 + static_cast<int32_t>(i);
            std::vector<int64_t> pred;
            if (!tr.predict_find_slot(kPT, pred, err) || pred.front() != 128 ||
                !tr.verify_and_commit_batch(0, pos, pred, pred, err)) {
                return false;
            }
        }
        std::vector<x15_mini::CompactedCellRecord> exp_cells;
        if (!tr.export_seq0_cells_asc(exp_cells, err) || exp_cells.size() != 256u) {
            err = "session selftest B: exported cells mismatch";
            return false;
        }

        // Build synthetic `cells.bin` in the real order: io_magic + seq_id, `llama_kv_cache::state_write`, recurrent header
        std::vector<uint8_t> cells_buf;
        auto push_c = [&](const void * p, size_t n) {
            const uint8_t * b = static_cast<const uint8_t *>(p);
            cells_buf.insert(cells_buf.end(), b, b + n);
        };
        const uint32_t n_strm = 1u;
        const uint32_t cc = static_cast<uint32_t>(exp_cells.size());
        const uint32_t io_head[2] = {kRecurrentMagic, 0u};
        push_c(io_head, sizeof(io_head));
        push_c(&n_strm, 4u);
        push_c(&cc, 4u);
        for (const auto & cr : exp_cells) {
            const uint32_t nseq = 1u;
            const int32_t sid = 0;
            push_c(&cr.pos, 4u);
            push_c(&nseq, 4u);
            push_c(&sid, 4u);
        }
        const uint32_t v_tr = 0u, nl = kL, nrk = 0u, nrv = 0u;
        push_c(&v_tr, 4u); push_c(&nl, 4u); push_c(&nrk, 4u); push_c(&nrv, 4u);
        for (uint32_t L = 0u; L < kL; ++L) {
            const int32_t kt = static_cast<int32_t>(kKvTypeQ4_0);
            const uint64_t ksr = kRow;
            push_c(&kt, 4u); push_c(&ksr, 8u);
            std::vector<uint8_t> kd(cc * kRow, static_cast<uint8_t>(0xA0u + L));
            for (uint32_t c = 0u; c < cc; ++c) kd[c * kRow] = static_cast<uint8_t>((c + L) & 0xFFu);
            push_c(kd.data(), kd.size());
        }
        for (uint32_t L = 0u; L < kL; ++L) {
            const int32_t vt = static_cast<int32_t>(kKvTypeQ4_0);
            const uint64_t vsr = kRow;
            push_c(&vt, 4u); push_c(&vsr, 8u);
            std::vector<uint8_t> vd(cc * kRow, static_cast<uint8_t>(0xB0u + L));
            for (uint32_t c = 0u; c < cc; ++c) vd[c * kRow] = static_cast<uint8_t>((c * 3u + L) & 0xFFu);
            push_c(vd.data(), vd.size());
        }
        int32_t rec_last_pos = -1;
        for (const auto & cr : exp_cells) rec_last_pos = (std::max)(rec_last_pos, static_cast<int32_t>(cr.pos));
        const uint32_t rec_head[5] = {1u, static_cast<uint32_t>(rec_last_pos), 0u, 0u, kL};
        const uint32_t rec_tail_pad[4] = {0u, 1u, 0u, 0u};
        push_c(rec_head, sizeof(rec_head));
        push_c(rec_tail_pad, sizeof(rec_tail_pad));

        // Build PoolPlanner & SessionStatePayload
        pool::PoolPlanner pl;
        if (!pl.init(pool::Config{static_cast<int>(kL), static_cast<int>(kF), 6}, err)) return false;
        if (!pl.set_initial(0, 0, err) || !pl.set_initial(1, 1, err) ||
            !pl.graduate(0, true, err) || !pl.graduate(1, true, err)) {
            return false;
        }
        SessionStatePayload st;
        st.n_layers = kL;
        st.pool_pages = kF;
        st.max_pages = 6u;
        st.active_pool_slots = kF;
        st.cur_far = 4u;
        st.vocab_size = kVocab;
        st.prefix_tokens = kPrefix;
        st.step_id = 5ull;
        st.graduated_pages_count = 4ull;
        st.pinned_pages_count = 2ull;
        st.prefill_loads_total = 0ull;
        st.pool_load_bytes = 0ull;
        st.layer_loads_total.assign(kL, 0ull);
        st.residency = {0, 1, 0, 1};
        st.is_graduated = {1, 1, 1, 1, 0, 0};
        st.is_pinned = {1, 1, 0, 0, 0, 0};
        st.is_user_excluded = {0, 0, 0, 0, 0, 0};
        st.attn_exclude_mask = {1, 1, 0, 0, 1, 1};
        if (!pl.serialize(st.planner_blob, err)) return false;
        for (const auto & cr : exp_cells) {
            st.cell_orig_slots.push_back(cr.orig_slot);
            st.cell_positions.push_back(cr.pos);
        }
        st.prefill_last_logits.resize(kVocab);
        for (uint32_t i = 0u; i < kVocab; ++i) st.prefill_last_logits[i] = static_cast<float>(i) * 0.25f - 2.0f;

        // Write full session into `<sess>.partial` then atomically rename -> `<sess>`
        const fs::path final_dir = temp_root / "sess_ok";
        const fs::path partial_dir = fs::path(make_partial_dir_path(final_dir.string()));
        fs::create_directories(partial_dir);

        // Before session.json is written, `.partial` MUST be rejected!
        {
            SessionMeta dm;
            SessionFileSizes ds;
            std::string derr;
            if (verify_session_dir_and_files(partial_dir.string(), dm, ds, derr)) {
                err = "session selftest B: accepted .partial directory";
                return false;
            }
        }

        // Write cells.bin, pages.bin+pages.meta, kmean.f32, state.bin, tokens.i32
        SessionMeta meta;
        meta.created_utc = utc_now_iso8601();
        if (!compute_model_head_tail_fingerprint(
                model_fp.string(), meta.model_file_size,
                meta.model_head_16mib_sha256, meta.model_tail_16mib_sha256, err)) {
            return false;
        }
        meta.dll_manifest_sha256 = std::string(64u, 'a');
        meta.dll_hashes = {{"llama.dll", std::string(64u, 'b')}};
        meta.ctx_req = kCtx;
        meta.ctx_actual = kCtx;
        meta.batch = 64u;
        meta.pool_pages = kF;
        meta.window_pages = kW;
        meta.prefix = kPrefix;
        meta.kv_type_k = static_cast<int32_t>(kKvTypeQ4_0);
        meta.kv_type_v = static_cast<int32_t>(kKvTypeQ4_0);
        meta.k_row_bytes = kRow;
        meta.v_row_bytes = kRow;
        meta.attn_layers = {3, 7};
        meta.expect_recurrent_layers = 48u;
        meta.vocab_size = static_cast<int32_t>(kVocab);
        meta.n_head = 16;
        meta.n_head_kv = 4;
        meta.head_dim_k = 256;
        meta.head_dim_v = 256;
        meta.has_kmean = true;
        meta.shelf_page_count = 4u;
        meta.shelf_sha256 = std::string(64u, 'c');
        meta.recurrent_sha256 = std::string(64u, 'd');
        if (!detail::sha256_bytes_cng(
                st.prefill_last_logits.data(), st.prefill_last_logits.size() * sizeof(float),
                meta.prefill_logits_sha256, err)) {
            return false;
        }

        if (!detail::write_binary_file_strict((partial_dir / "cells.bin").string(), cells_buf.data(), cells_buf.size(), err)) return false;
        meta.f_cells_bin.size = static_cast<uint64_t>(cells_buf.size());
        meta.f_cells_bin.has_sha256 = true;
        if (!detail::sha256_bytes_cng(cells_buf.data(), cells_buf.size(), meta.f_cells_bin.sha256, err)) return false;

        if (!stream_ram_shelf_to_pages_bin_and_meta(
                ps_ram,
                (partial_dir / "pages.bin").string(),
                (partial_dir / "pages.meta").string(),
                /*min_free_disk_margin_bytes=*/0ull,
                meta.f_pages_bin.size,
                meta.f_pages_meta.size,
                meta.f_pages_meta.sha256,
                err)) {
            return false;
        }
        meta.f_pages_bin.has_sha256 = false;
        meta.f_pages_meta.has_sha256 = true;

        std::vector<float> kmean_vals(4u * kL * 16u, 0.5f);
        for (size_t i = 0u; i < kmean_vals.size(); ++i) kmean_vals[i] = static_cast<float>(i) * 0.125f;
        if (!detail::write_binary_file_strict(
                (partial_dir / "kmean.f32").string(), kmean_vals.data(), kmean_vals.size() * sizeof(float), err)) {
            return false;
        }
        meta.f_kmean_f32.size = static_cast<uint64_t>(kmean_vals.size() * sizeof(float));
        meta.f_kmean_f32.has_sha256 = true;
        if (!detail::sha256_bytes_cng(kmean_vals.data(), kmean_vals.size() * sizeof(float), meta.f_kmean_f32.sha256, err)) return false;

        std::vector<uint8_t> state_bytes;
        if (!serialize_session_state(st, state_bytes, err)) return false;
        if (!detail::write_binary_file_strict((partial_dir / "state.bin").string(), state_bytes.data(), state_bytes.size(), err)) return false;
        meta.f_state_bin.size = static_cast<uint64_t>(state_bytes.size());
        meta.f_state_bin.has_sha256 = true;
        if (!detail::sha256_bytes_cng(state_bytes.data(), state_bytes.size(), meta.f_state_bin.sha256, err)) return false;

        std::vector<int32_t> toks(kPrefix);
        for (uint32_t i = 0u; i < kPrefix; ++i) toks[i] = static_cast<int32_t>((i * 11u + 5u) % kVocab);
        if (!detail::write_binary_file_strict(
                (partial_dir / "tokens.i32").string(), toks.data(), toks.size() * sizeof(int32_t), err)) {
            return false;
        }
        meta.f_tokens_i32.size = static_cast<uint64_t>(toks.size() * sizeof(int32_t));
        meta.f_tokens_i32.has_sha256 = true;
        if (!detail::sha256_bytes_cng(toks.data(), toks.size() * sizeof(int32_t), meta.f_tokens_i32.sha256, err)) return false;

        // Missing session.json in non-.partial dir MUST fail closed!
        {
            const fs::path no_sj_dir = temp_root / "no_sj";
            fs::create_directories(no_sj_dir);
            SessionMeta dm;
            SessionFileSizes ds;
            std::string derr;
            if (verify_session_dir_and_files(no_sj_dir.string(), dm, ds, derr)) {
                err = "session selftest B: accepted directory missing session.json";
                return false;
            }
        }

        // Write session.json LAST and rename `.partial` -> final
        const std::string sj_text = serialize_session_meta_json(meta);
        if (!detail::write_binary_file_strict((partial_dir / "session.json").string(), sj_text.data(), sj_text.size(), err)) {
            return false;
        }
        fs::rename(partial_dir, final_dir);

        // Verify clean load & 0-bit round-trip fidelity
        SessionMeta loaded_meta;
        SessionFileSizes loaded_sizes;
        if (!verify_session_dir_and_files(final_dir.string(), loaded_meta, loaded_sizes, err)) {
            err = "session selftest B: clean verify_session_dir_and_files failed: " + err;
            return false;
        }
        if (!validate_session_meta_match(loaded_meta, meta, true, err)) {
            err = "session selftest B: clean metadata match failed: " + err;
            return false;
        }
        if (!verify_tokens_i32_matches_prefix((final_dir / "tokens.i32").string(), toks.data(), kPrefix, err)) {
            return false;
        }

        // Verify cells.bin layout parser & window row byte lookup
        CellsBinKvLayout clayout;
        if (!parse_cells_bin_kv_layout(
                cells_buf.data(), cells_buf.size(), st.cell_positions, kL,
                static_cast<int32_t>(kKvTypeQ4_0), static_cast<int32_t>(kKvTypeQ4_0), kRow, kRow,
                clayout, err)) {
            err = "session selftest B: parse_cells_bin_kv_layout failed: " + err;
            return false;
        }
        if (*clayout.k_row_ptr(cells_buf.data(), 1u, 130u) != static_cast<uint8_t>((130u + 1u) & 0xFFu) ||
            *clayout.v_row_ptr(cells_buf.data(), 0u, 200u) != static_cast<uint8_t>((200u * 3u) & 0xFFu)) {
            err = "session selftest B: cells.bin K/V row pointer offset mismatch";
            return false;
        }
        // Also verify `parse_cells_bin_kv_layout` auto-detects 12-byte `llama_kv_cell_ext` (M-RoPE / QSA)
        {
            std::vector<uint8_t> cells_ext12;
            auto push_e = [&](const void * p, size_t n) {
                const uint8_t * b = static_cast<const uint8_t *>(p);
                cells_ext12.insert(cells_ext12.end(), b, b + n);
            };
            push_e(io_head, sizeof(io_head));
            push_e(&n_strm, 4u);
            push_e(&cc, 4u);
            const int32_t dummy_ext[3] = {11, 22, 33};
            for (const auto & cr : exp_cells) {
                const uint32_t nseq = 1u;
                const int32_t sid = 0;
                push_e(&cr.pos, 4u);
                push_e(&nseq, 4u);
                push_e(dummy_ext, sizeof(dummy_ext));
                push_e(&sid, 4u);
            }
            const size_t data_tail_off = 16u + static_cast<size_t>(cc) * 12u;
            push_e(cells_buf.data() + data_tail_off, cells_buf.size() - data_tail_off);
            CellsBinKvLayout clayout12;
            if (!parse_cells_bin_kv_layout(
                    cells_ext12.data(), cells_ext12.size(), st.cell_positions, kL,
                    static_cast<int32_t>(kKvTypeQ4_0), static_cast<int32_t>(kKvTypeQ4_0), kRow, kRow,
                    clayout12, err) ||
                clayout12.cell_ext_bytes != 12u ||
                *clayout12.k_row_ptr(cells_ext12.data(), 1u, 130u) != static_cast<uint8_t>((130u + 1u) & 0xFFu)) {
                err = "session selftest B: parse_cells_bin_kv_layout ext12 failed: " + err;
                return false;
            }
        }
        // The layout must be rejected when the head is missing, or when any recurrent header field is wrong
        {
            const auto rejected = [&](const std::vector<uint8_t> & bad) -> bool {
                CellsBinKvLayout lb;
                std::string eb;
                return !parse_cells_bin_kv_layout(
                    bad.data(), bad.size(), st.cell_positions, kL,
                    static_cast<int32_t>(kKvTypeQ4_0), static_cast<int32_t>(kKvTypeQ4_0), kRow, kRow, lb, eb);
            };
            bool all_rejected = rejected(std::vector<uint8_t>(cells_buf.begin() + 8, cells_buf.end()));
            const size_t rec_at = clayout.recurrent_offset;
            for (size_t off : {size_t(0u), size_t(4u), rec_at, rec_at + 4u, rec_at + 8u, rec_at + 12u, rec_at + 16u}) {
                std::vector<uint8_t> bad = cells_buf;
                bad[off] = static_cast<uint8_t>(bad[off] + 1u);
                if (off == rec_at + 16u) bad[off] = 0u;
                all_rejected = all_rejected && rejected(bad);
            }
            if (!all_rejected) {
                err = "session selftest B: parse_cells_bin_kv_layout accepted a wrong head or recurrent header";
                return false;
            }
        }

        // Verify state.bin round-trip & compacted tracker rebuild
        std::vector<uint8_t> state_loaded_raw;
        if (!detail::read_binary_file_strict((final_dir / "state.bin").string(), state_loaded_raw, err)) return false;
        SessionStatePayload st2;
        if (!deserialize_session_state(state_loaded_raw.data(), state_loaded_raw.size(), st2, err)) return false;
        if (st2.cell_positions != st.cell_positions || st2.residency != st.residency ||
            st2.prefill_last_logits != st.prefill_last_logits || st2.cur_far != st.cur_far) {
            err = "session selftest B: state.bin round-trip field mismatch";
            return false;
        }
        x15_mini::KvSlotTracker rebuilt_tr;
        if (!rebuilt_tr.rebuild_compacted_seq0(kCtx, st2.cell_positions, st2.active_pool_slots, kPT, err) ||
            rebuilt_tr.v_head() != 0u || rebuilt_tr.used() != 256u) {
            err = "session selftest B: compacted tracker rebuild failed: " + err;
            return false;
        }

        // Verify ShelfTiered::init_readonly_existing + bit-exact page readback + read-only write reject
        PagesMetaData pm2;
        if (!read_pages_meta_file((final_dir / "pages.meta").string(), pm2, err)) return false;
        x15_mini::ShelfTiered ro_shelf;
        x15_mini::ShelfTieredConfig rcfg;
        rcfg.ssd_path = (final_dir / "pages.bin").string();
        rcfg.ram_limit_bytes = 0ull;
        rcfg.keep_ssd_file = true;
        if (!ro_shelf.init_readonly_existing(
                pm2.n_layers, pm2.page_tokens, pm2.k_row_bytes, pm2.v_row_bytes,
                pm2.page_ids, pm2.checksums64, rcfg, err)) {
            err = "session selftest B: ShelfTiered::init_readonly_existing failed: " + err;
            return false;
        }
        for (uint32_t p = 0u; p < 4u; ++p) {
            std::vector<uint8_t> got(ro_shelf.page_bytes());
            if (!ro_shelf.read_page(p, got.data(), got.size(), err)) return false;
            if (std::memcmp(got.data(), ram_shelf.page_ptr(p), got.size()) != 0) {
                err = "session selftest B: read-only pages.bin page=" + std::to_string(p) + " byte mismatch";
                return false;
            }
        }
        // Writing to read-only shelf MUST fail closed, and closing MUST NOT delete pages.bin!
        {
            std::vector<uint8_t> dummy_p(ro_shelf.page_bytes(), 0u);
            std::string werr;
            if (ro_shelf.store_page(99u, dummy_p.data(), dummy_p.size(), werr)) {
                err = "session selftest B: read-only shelf accepted store_page";
                return false;
            }
        }
        ro_shelf.close();
        if (!fs::exists(final_dir / "pages.bin")) {
            err = "session selftest B: closing read-only shelf deleted pages.bin!";
            return false;
        }

        // ---- Test C: Metadata Mismatch Rejections (F, W, ctx, batch, model, scaffold, prefix) ----
        {
            auto check_reject = [&](auto mutator, const char * label) -> bool {
                SessionMeta bad = meta;
                mutator(bad);
                std::string merr;
                if (validate_session_meta_match(loaded_meta, bad, true, merr)) {
                    err = std::string("session selftest C: accepted mismatch for ") + label;
                    return false;
                }
                return true;
            };
            if (!check_reject([](SessionMeta & m) { m.pool_pages += 1u; }, "pool_pages") ||
                !check_reject([](SessionMeta & m) { m.window_pages += 1u; }, "window_pages") ||
                !check_reject([](SessionMeta & m) { m.ctx_req += 64u; }, "ctx_req") ||
                !check_reject([](SessionMeta & m) { m.batch += 16u; }, "batch") ||
                !check_reject([](SessionMeta & m) { m.prefix += 64ull; }, "prefix") ||
                !check_reject([](SessionMeta & m) { m.model_head_16mib_sha256[0] = (m.model_head_16mib_sha256[0] == '0' ? '1' : '0'); }, "model_head") ||
                !check_reject([](SessionMeta & m) { m.scaffold_file_sha256 = std::string(64u, 'f'); }, "scaffold") ||
                !check_reject([](SessionMeta & m) { m.dll_hashes[0].second = std::string(64u, 'e'); }, "dll_hashes") ||
                !check_reject([](SessionMeta & m) { m.attn_layers[0] += 1; }, "attn_layers")) {
                return false;
            }
        }

        // ---- Test D: 1-Byte Tamper in EVERY ONE of the 7 Session Files Fails Closed ----
        auto flip_byte_in_file = [](const fs::path & fp, size_t offset) -> bool {
            std::fstream f(fp, std::ios::binary | std::ios::in | std::ios::out);
            if (!f) return false;
            f.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
            char b = 0;
            f.read(&b, 1);
            if (!f) return false;
            b = static_cast<char>(static_cast<unsigned char>(b) ^ 0x01u);
            f.seekp(static_cast<std::streamoff>(offset), std::ios::beg);
            f.write(&b, 1);
            f.flush();
            return static_cast<bool>(f);
        };

        const char * sha_checked_files[] = {
            "session.json", "cells.bin", "pages.meta", "kmean.f32", "state.bin", "tokens.i32"
        };
        for (const char * fn : sha_checked_files) {
            const fs::path tdir = temp_root / (std::string("tamper_") + fn);
            fs::create_directories(tdir);
            fs::copy(final_dir, tdir, fs::copy_options::recursive);
            if (!flip_byte_in_file(tdir / fn, 8u)) {
                err = std::string("session selftest D: failed flipping byte in ") + fn;
                return false;
            }
            SessionMeta tm;
            SessionFileSizes ts;
            std::string terr;
            if (verify_session_dir_and_files(tdir.string(), tm, ts, terr)) {
                err = std::string("session selftest D: 1-byte tamper NOT caught for ") + fn;
                return false;
            }
        }
        // Valid-JSON 1-byte tamper inside `session.json` (changes a SHA-256 hex char of state.bin)
        {
            const fs::path tdir = temp_root / "tamper_session_json_digest";
            fs::create_directories(tdir);
            fs::copy(final_dir, tdir, fs::copy_options::recursive);
            std::string sj_mod = sj_text;
            const size_t pos = sj_mod.find(meta.f_state_bin.sha256);
            if (pos == std::string::npos) {
                err = "session selftest D: could not locate state.bin sha256 in session.json";
                return false;
            }
            sj_mod[pos] = (sj_mod[pos] == '0') ? '1' : '0';
            std::ofstream f(tdir / "session.json", std::ios::binary | std::ios::trunc);
            f.write(sj_mod.data(), static_cast<std::streamsize>(sj_mod.size()));
            f.close();
            SessionMeta tm;
            SessionFileSizes ts;
            std::string terr;
            if (verify_session_dir_and_files(tdir.string(), tm, ts, terr)) {
                err = "session selftest D: valid-JSON digest tamper in session.json NOT caught";
                return false;
            }
            // Every single byte of session.json: flipping its lowest bit must be refused.
            SessionMeta okm;
            std::string okerr;
            if (!parse_session_meta_json(sj_text, okm, okerr)) {
                err = "session selftest D: the unchanged session.json was refused: " + okerr;
                return false;
            }
            for (size_t b = 0u; b < sj_text.size(); ++b) {
                std::string one = sj_text;
                one[b] = static_cast<char>(static_cast<unsigned char>(one[b]) ^ 1u);
                SessionMeta bm;
                std::string berr1;
                if (parse_session_meta_json(one, bm, berr1)) {
                    err = "session selftest D: changed byte " + std::to_string(b) + " of session.json NOT caught";
                    return false;
                }
            }
        }
        // `pages.bin` 1-byte tamper in HEADER (caught on open_existing_readonly)
        {
            const fs::path tdir = temp_root / "tamper_pages_hdr";
            fs::create_directories(tdir);
            fs::copy(final_dir, tdir, fs::copy_options::recursive);
            if (!flip_byte_in_file(tdir / "pages.bin", 16u)) {
                err = "session selftest D: failed flipping byte in pages.bin header";
                return false;
            }
            x15_mini::ShelfTiered bad_sh;
            x15_mini::ShelfTieredConfig bcfg;
            bcfg.ssd_path = (tdir / "pages.bin").string();
            bcfg.keep_ssd_file = true;
            std::string berr;
            if (bad_sh.init_readonly_existing(
                    pm2.n_layers, pm2.page_tokens, pm2.k_row_bytes, pm2.v_row_bytes,
                    pm2.page_ids, pm2.checksums64, bcfg, berr)) {
                err = "session selftest D: 1-byte tamper in pages.bin header NOT caught";
                return false;
            }
        }
        // `pages.bin` 1-byte tamper in PAYLOAD (caught by XXH64 checksum64 on read!)
        {
            const fs::path tdir = temp_root / "tamper_pages_data";
            fs::create_directories(tdir);
            fs::copy(final_dir, tdir, fs::copy_options::recursive);
            if (!flip_byte_in_file(tdir / "pages.bin", 4096u + 32u)) {
                err = "session selftest D: failed flipping byte in pages.bin payload";
                return false;
            }
            x15_mini::ShelfTiered bad_sh;
            x15_mini::ShelfTieredConfig bcfg;
            bcfg.ssd_path = (tdir / "pages.bin").string();
            bcfg.keep_ssd_file = true;
            if (!bad_sh.init_readonly_existing(
                    pm2.n_layers, pm2.page_tokens, pm2.k_row_bytes, pm2.v_row_bytes,
                    pm2.page_ids, pm2.checksums64, bcfg, err)) {
                return false;
            }
            std::vector<uint8_t> dst(bad_sh.page_bytes());
            std::string rerr;
            if (bad_sh.read_page(0u, dst.data(), dst.size(), rerr)) {
                err = "session selftest D: 1-byte tamper in pages.bin payload NOT caught by XXH64";
                return false;
            }
            bad_sh.close();
        }
    }

    return true;
}

// ---------------------------------------------------------------------------
// Llama / GPU Integration Layer (compiled only when `X15_SESSION_WITH_LLAMA` is defined)
// ---------------------------------------------------------------------------

#ifdef X15_SESSION_WITH_LLAMA
namespace llama_bridge {

inline bool capture_full_seq0_cells(
    llama_context * ctx,
    std::vector<uint8_t> & out_buf,
    std::string & err
) {
    out_buf.clear();
    const size_t sz = llama_state_seq_get_size_ext(ctx, static_cast<llama_seq_id>(0), 0u);
    if (sz == 0u) {
        err = "capture_full_seq0_cells: llama_state_seq_get_size_ext(0, 0) returned 0";
        return false;
    }
    out_buf.resize(sz);
    const size_t got = llama_state_seq_get_data_ext(
        ctx, out_buf.data(), out_buf.size(), static_cast<llama_seq_id>(0), 0u);
    if (got != sz) {
        out_buf.clear();
        err = "capture_full_seq0_cells: read length mismatch (got=" + std::to_string(got) +
              " expected=" + std::to_string(sz) + ")";
        return false;
    }
    return true;
}

// Single shared restore path used by BOTH `--session-load` AND `--session-reload-inplace 1`.
// Guarantees 0-bit parity between cross-process resume and in-place reload.
template <typename CaptureRecFn, typename NowSecFn>
inline bool restore_session_into_ctx(
    llama_context * ctx,
    llama_memory_t mem,
    bool clear_mem_seq0_first,
    const uint8_t * cells_buf,
    size_t cells_sz,
    const uint8_t * state_buf,
    size_t state_sz,
    const std::string & expected_rec_sha256,
    const std::string & expected_prefill_logits_sha256,
    const llama_token * prefix_tokens,
    uint64_t prefix_count,
    uint32_t actual_n_ctx,
    uint32_t pool_pages,
    uint32_t window_pages,
    uint32_t page_tokens,
    uint32_t min_max_pool_pages,
    int32_t expected_vocab,
    int32_t kv_type_k,
    int32_t kv_type_v,
    uint32_t k_row_bytes,
    uint32_t v_row_bytes,
    const std::vector<int> & expected_user_excluded_pages,
    bool prep_text,
    bool prep_attn,
    const std::string & kmean_file_path,          // non-empty for `--session-load` when `prep_attn`
    const std::vector<float> * inplace_kmean_f32, // non-null for `--session-reload-inplace 1` when `prep_attn`
    const fps::Config & fast_search_cfg_base,
    int32_t n_head_kv,
    int32_t head_dim_k,
    const x15_mini::KvTensorTable & tensors,
    const x15_mini::PoolShelf & pool_shelf,
    x15_mini::KvSlotTracker & tracker,
    x15_mini::PoolRuntimeState & pool_rt,
    tat_text_index::TextPageIndex & text_idx,
    fps::FastPageSearch & fast_search,
    std::vector<float> & prefill_last_logits_out,
    uint32_t & cur_far_out,
    std::vector<uint8_t> & rec_end_out,
    CaptureRecFn && capture_rec_fn,
    NowSecFn && now_sec_fn,
    SessionRestoreVerifyStats & verify_out,
    std::string & err,
    x15_mini::PosSqueeze * pos_squeeze = nullptr
) {
    const double t0 = now_sec_fn();
    verify_out = SessionRestoreVerifyStats{};

    // 1. Deserialize & validate `state.bin` payload
    SessionStatePayload st;
    if (!deserialize_session_state(state_buf, state_sz, st, err)) {
        err = "SESSION_RESTORE_STATE_FAIL: " + err;
        return false;
    }
    const uint32_t n_layers = static_cast<uint32_t>(tensors.expected_layers.size());
    if (st.n_layers != n_layers || st.pool_pages != pool_pages ||
        st.prefix_tokens != prefix_count || st.vocab_size != static_cast<uint32_t>(expected_vocab)) {
        err = "SESSION_RESTORE_STATE_MISMATCH: state.bin geometry disagrees with runtime "
              "(layers=" + std::to_string(st.n_layers) + "/" + std::to_string(n_layers) +
              ", F=" + std::to_string(st.pool_pages) + "/" + std::to_string(pool_pages) +
              ", prefix=" + std::to_string(st.prefix_tokens) + "/" + std::to_string(prefix_count) +
              ", vocab=" + std::to_string(st.vocab_size) + "/" + std::to_string(expected_vocab) + ")";
        return false;
    }
    if (st.cur_far != static_cast<uint32_t>(pool_shelf.stored_page_count())) {
        err = "SESSION_RESTORE_SHELF_COUNT_MISMATCH: state.cur_far=" + std::to_string(st.cur_far) +
              " vs shelf.stored_page_count=" + std::to_string(pool_shelf.stored_page_count());
        return false;
    }
    {
        std::string lg_sha;
        if (!detail::sha256_bytes_cng(
                st.prefill_last_logits.data(), st.prefill_last_logits.size() * sizeof(float), lg_sha, err)) {
            return false;
        }
        if (lg_sha != expected_prefill_logits_sha256) {
            err = "SESSION_RESTORE_LOGITS_SHA_MISMATCH: got=" + lg_sha +
                  " expected=" + expected_prefill_logits_sha256;
            return false;
        }
    }
    // Verify `--exclude-pages` agrees with saved `is_user_excluded`
    const uint32_t eff_max_pages = (std::max)(st.max_pages, min_max_pool_pages);
    {
        std::vector<uint8_t> cur_excl(eff_max_pages, static_cast<uint8_t>(0));
        for (int ep : expected_user_excluded_pages) {
            if (ep >= 0 && static_cast<uint32_t>(ep) < eff_max_pages) {
                cur_excl[static_cast<size_t>(ep)] = 1u;
            }
        }
        for (uint32_t p = 0u; p < st.max_pages; ++p) {
            if (cur_excl[p] != st.is_user_excluded[p]) {
                err = "SESSION_RESTORE_EXCLUDE_MISMATCH: --exclude-pages differs at page=" + std::to_string(p);
                return false;
            }
        }
        for (uint32_t p = st.max_pages; p < eff_max_pages; ++p) {
            if (cur_excl[p] != 0u) {
                err = "SESSION_RESTORE_EXCLUDE_MISMATCH: extra --exclude-pages page=" + std::to_string(p);
                return false;
            }
        }
    }

    // 2. Parse & validate `cells.bin` layout BEFORE touching llama_context
    CellsBinKvLayout cells_layout;
    if (!parse_cells_bin_kv_layout(
            cells_buf, cells_sz, st.cell_positions, n_layers,
            kv_type_k, kv_type_v, k_row_bytes, v_row_bytes, cells_layout, err)) {
        err = "SESSION_RESTORE_CELLS_PARSE_FAIL: " + err;
        return false;
    }

    // 3. Clear `seq_id = 0` when running `--session-reload-inplace 1`
    llama_synchronize(ctx);
    if (clear_mem_seq0_first) {
        if (!llama_memory_seq_rm(mem, static_cast<llama_seq_id>(0), -1, -1)) {
            err = "SESSION_RESTORE_CLEAR_FAIL: llama_memory_seq_rm(mem, 0, -1, -1) returned false";
            return false;
        }
    }

    // 4. Restore GPU KV cells + 48-GDN recurrent state via public llama C API
    const size_t set_n = llama_state_seq_set_data_ext(
        ctx, cells_buf, cells_sz, static_cast<llama_seq_id>(0), 0u);
    if (set_n != cells_sz) {
        err = "SESSION_RESTORE_SET_DATA_FAIL: llama_state_seq_set_data_ext returned " +
              std::to_string(set_n) + " expected " + std::to_string(cells_sz);
        return false;
    }

    // 5. Rebuild compacted `KvSlotTracker` (`v_head = 0`) & verify pool slots `[0, active*64)`
    if (!tracker.rebuild_compacted_seq0(
            actual_n_ctx, st.cell_positions, st.active_pool_slots, page_tokens, err)) {
        err = "SESSION_RESTORE_TRACKER_FAIL: " + err;
        return false;
    }

    // 6. Restore `PoolRuntimeState` (planner + residency + masks + counters)
    if (!pool_rt.init(n_layers, pool_pages, eff_max_pages, expected_user_excluded_pages, err)) {
        err = "SESSION_RESTORE_POOL_RT_INIT_FAIL: " + err;
        return false;
    }
    size_t planner_consumed = 0u;
    if (!pool_rt.planner.deserialize(
            st.planner_blob.data(), st.planner_blob.size(), planner_consumed, err,
            static_cast<int>(eff_max_pages)) ||
        planner_consumed != st.planner_blob.size()) {
        err = "SESSION_RESTORE_PLANNER_FAIL: " + err;
        return false;
    }
    pool_rt.active_pool_slots = st.active_pool_slots;
    pool_rt.step_id = st.step_id;
    pool_rt.graduated_pages_count = st.graduated_pages_count;
    pool_rt.pinned_pages_count = st.pinned_pages_count;
    pool_rt.prefill_loads_total = st.prefill_loads_total;
    pool_rt.pool_load_bytes = st.pool_load_bytes;
    pool_rt.layer_loads_total = st.layer_loads_total;
    pool_rt.residency = st.residency;
    for (uint32_t p = 0u; p < st.max_pages; ++p) {
        pool_rt.is_graduated[p] = st.is_graduated[p];
        pool_rt.is_pinned[p] = st.is_pinned[p];
        pool_rt.is_user_excluded[p] = st.is_user_excluded[p];
        pool_rt.attn_exclude_mask[p] = st.attn_exclude_mask[p];
    }
    pool_rt.attn_exclude_ptrs.assign(static_cast<size_t>(n_layers), pool_rt.attn_exclude_mask.data());
    pool_rt.clear_all_dirty_slots();
    if (pos_squeeze != nullptr && pos_squeeze->enabled) {
        pos_squeeze->clear_all_applied_deltas();
    }
    if (!pool_rt.planner.verify_invariants(err) || !pool_rt.verify_residency_matches_planner(err)) {
        err = "SESSION_RESTORE_POOL_INVARIANT_FAIL: " + err;
        return false;
    }

    // 7. Rebuild `TextPageIndex` from `tokens[0..prefix)`
    if (prep_text) {
        text_idx = tat_text_index::TextPageIndex(window_pages, 2u, page_tokens);
        text_idx.set_freeze_far(true);
        text_idx.append_batch(prefix_tokens, static_cast<size_t>(prefix_count));
        text_idx.advance_far_to(st.cur_far);
    }

    // 8. Rebuild `FastPageSearch` from `kmean.f32` (streaming 1 page at a time) or RAM buffer
    if (prep_attn) {
        fps::Config fcfg = fast_search_cfg_base;
        fcfg.max_pages = static_cast<int>((std::max)(eff_max_pages, 1u));
        if (!fast_search.init(fcfg, err)) {
            err = "SESSION_RESTORE_FASTSEARCH_INIT_FAIL: " + err;
            return false;
        }
        if (!x15_mini::bind_fast_search_rerank_source(
                fast_search, pool_shelf, fcfg.rerank_pages, err)) {
            err = "SESSION_RESTORE_FASTSEARCH_KSOURCE_FAIL: " + err;
            return false;
        }
        if (!x15_mini::bind_fast_search_turn_source(
                fast_search, pos_squeeze, fcfg.rerank_pages, err)) {
            err = "SESSION_RESTORE_FASTSEARCH_TURNSOURCE_FAIL: " + err;
            return false;
        }
        const bool keep_raw_kmean =
            (pos_squeeze != nullptr && pos_squeeze->enabled && pos_squeeze->track_kmean);
        if (keep_raw_kmean) {
            pos_squeeze->reset_index_tracking();
        }
        const size_t layer_floats = static_cast<size_t>(n_head_kv) * static_cast<size_t>(head_dim_k);
        const size_t page_floats = static_cast<size_t>(n_layers) * layer_floats;
        const size_t page_bytes_f32 = page_floats * sizeof(float);
        if (inplace_kmean_f32 != nullptr) {
            const size_t exp_floats = static_cast<size_t>(st.cur_far) * page_floats;
            if (inplace_kmean_f32->size() != exp_floats) {
                err = "SESSION_RESTORE_INPLACE_KMEAN_SIZE_MISMATCH: got=" +
                      std::to_string(inplace_kmean_f32->size()) + " expected=" + std::to_string(exp_floats);
                return false;
            }
            for (uint32_t p = 0u; p < st.cur_far; ++p) {
                const float * pbase = inplace_kmean_f32->data() + static_cast<size_t>(p) * page_floats;
                if (keep_raw_kmean && !pos_squeeze->store_raw_kmean(p, pbase, page_floats, err)) {
                    err = "SESSION_RESTORE_RAW_KMEAN_FAIL at page=" + std::to_string(p) + ": " + err;
                    return false;
                }
                for (uint32_t L = 0u; L < n_layers; ++L) {
                    int got_idx = -1;
                    if (!fast_search.add_page(static_cast<int>(L), pbase + static_cast<size_t>(L) * layer_floats, err, &got_idx) ||
                        got_idx != static_cast<int>(p)) {
                        err = "SESSION_RESTORE_KMEAN_ADD_FAIL at page=" + std::to_string(p) +
                              " layer=" + std::to_string(L) + ": " + err;
                        return false;
                    }
                }
            }
        } else {
            if (kmean_file_path.empty()) {
                err = "SESSION_RESTORE_KMEAN_MISSING: attention search requested but session has no kmean.f32";
                return false;
            }
            std::ifstream kf(kmean_file_path, std::ios::binary | std::ios::ate);
            if (!kf) {
                err = "SESSION_RESTORE_KMEAN_OPEN_FAIL: " + kmean_file_path;
                return false;
            }
            const std::streampos kpos = kf.tellg();
            if (kpos < 0) {
                err = "SESSION_RESTORE_KMEAN_SIZE_FAIL: " + kmean_file_path;
                return false;
            }
            const uint64_t ksz = static_cast<uint64_t>(kpos);
            const uint64_t exp_bytes = static_cast<uint64_t>(st.cur_far) * static_cast<uint64_t>(page_bytes_f32);
            if (ksz != exp_bytes) {
                err = "SESSION_RESTORE_KMEAN_BYTES_MISMATCH: file=" + std::to_string(ksz) +
                      " expected=" + std::to_string(exp_bytes);
                return false;
            }
            kf.seekg(0, std::ios::beg);
            std::vector<float> page_km(page_floats);
            for (uint32_t p = 0u; p < st.cur_far; ++p) {
                kf.read(reinterpret_cast<char *>(page_km.data()), static_cast<std::streamsize>(page_bytes_f32));
                if (kf.gcount() != static_cast<std::streamsize>(page_bytes_f32)) {
                    err = "SESSION_RESTORE_KMEAN_SHORT_READ at page=" + std::to_string(p);
                    return false;
                }
                for (size_t i = 0u; i < page_floats; ++i) {
                    if (!std::isfinite(page_km[i])) {
                        err = "SESSION_RESTORE_KMEAN_NONFINITE at page=" + std::to_string(p);
                        return false;
                    }
                }
                if (keep_raw_kmean && !pos_squeeze->store_raw_kmean(p, page_km.data(), page_floats, err)) {
                    err = "SESSION_RESTORE_RAW_KMEAN_FAIL at page=" + std::to_string(p) + ": " + err;
                    return false;
                }
                for (uint32_t L = 0u; L < n_layers; ++L) {
                    int got_idx = -1;
                    if (!fast_search.add_page(static_cast<int>(L), page_km.data() + static_cast<size_t>(L) * layer_floats, err, &got_idx) ||
                        got_idx != static_cast<int>(p)) {
                        err = "SESSION_RESTORE_KMEAN_ADD_FAIL at page=" + std::to_string(p) +
                              " layer=" + std::to_string(L) + ": " + err;
                        return false;
                    }
                }
            }
        }
    }

    // 9. Mandatory Post-Restore GPU & State Verification (all fail-closed!)
    llama_synchronize(ctx);

    // 9a. 48-GDN recurrent readback SHA-256 must match saved baseline bit-for-bit
    if (!capture_rec_fn(ctx, rec_end_out, err)) {
        err = "SESSION_VERIFY_RECURRENT_CAPTURE_FAIL: " + err;
        return false;
    }
    std::string rec_rb_sha;
    if (!detail::sha256_bytes_cng(rec_end_out.data(), rec_end_out.size(), rec_rb_sha, err)) {
        return false;
    }
    if (rec_rb_sha != expected_rec_sha256) {
        err = "SESSION_VERIFY_RECURRENT_SHA_MISMATCH: got=" + rec_rb_sha +
              " expected=" + expected_rec_sha256;
        return false;
    }
    verify_out.verified_recurrent_match = true;

    // 9b. `seq_pos_max == prefix - 1` on both llama memory and compacted tracker
    const llama_pos got_pmax = llama_memory_seq_pos_max(mem, static_cast<llama_seq_id>(0));
    const llama_pos exp_pmax = static_cast<llama_pos>(prefix_count - 1ull);
    if (got_pmax != exp_pmax || tracker.max_seq0_pos() != static_cast<int32_t>(exp_pmax)) {
        err = "SESSION_VERIFY_POS_MAX_MISMATCH: llama=" + std::to_string(got_pmax) +
              " tracker=" + std::to_string(tracker.max_seq0_pos()) +
              " expected=" + std::to_string(exp_pmax);
        return false;
    }
    verify_out.verified_pos_max = static_cast<int64_t>(got_pmax);

    // 9c. GPU pool readback: up to 64 graduated resident `(layer, slot)` pages vs `pool_shelf`
    {
        std::vector<std::pair<uint32_t, uint32_t>> pool_cands;
        pool_cands.reserve(static_cast<size_t>(n_layers) * static_cast<size_t>(pool_pages));
        for (uint32_t L = 0u; L < n_layers; ++L) {
            for (uint32_t s = 0u; s < pool_pages; ++s) {
                const int32_t pg = pool_rt.residency[static_cast<size_t>(L) * pool_pages + s];
                if (pg >= 0 && static_cast<uint32_t>(pg) < pool_rt.max_pages &&
                    pool_rt.is_graduated[static_cast<uint32_t>(pg)] != 0u) {
                    pool_cands.emplace_back(L, s);
                }
            }
        }
        std::vector<size_t> picked;
        pick_deterministic_verify_indices(pool_cands.size(), kVerifyMaxPoolSlots, picked);
        for (size_t idx : picked) {
            const auto [L, s] = pool_cands[idx];
            if (!pool_rt.verify_one_slot_against_shelf(tensors, pool_shelf, L, s, err)) {
                err = "SESSION_VERIFY_POOL_KV_FAIL: " + err;
                return false;
            }
        }
        verify_out.verified_pool_slots = static_cast<uint64_t>(picked.size());
    }

    // 9d. GPU recent-window readback: up to 16 `(layer, compacted_cell)` K & V rows vs `cells.bin`
    {
        const int32_t win_pos_min = static_cast<int32_t>(static_cast<uint64_t>(st.cur_far) * page_tokens);
        std::vector<std::pair<uint32_t, uint32_t>> win_cands;
        for (uint32_t c = 0u; c < static_cast<uint32_t>(st.cell_positions.size()); ++c) {
            if (st.cell_positions[c] >= win_pos_min) {
                for (uint32_t L = 0u; L < n_layers; ++L) {
                    win_cands.emplace_back(L, c);
                }
            }
        }
        std::vector<size_t> picked;
        pick_deterministic_verify_indices(win_cands.size(), kVerifyMaxWinCells, picked);
        std::vector<uint8_t> got_k(k_row_bytes);
        std::vector<uint8_t> got_v(v_row_bytes);
        for (size_t idx : picked) {
            const auto [L, c] = win_cands[idx];
            const size_t k_off = static_cast<size_t>(c) * static_cast<size_t>(k_row_bytes);
            const size_t v_off = static_cast<size_t>(c) * static_cast<size_t>(v_row_bytes);
            ggml_backend_tensor_get(tensors.cache_k[L], got_k.data(), k_off, k_row_bytes);
            ggml_backend_tensor_get(tensors.cache_v[L], got_v.data(), v_off, v_row_bytes);
            const uint8_t * exp_k = cells_layout.k_row_ptr(cells_buf, L, c);
            const uint8_t * exp_v = cells_layout.v_row_ptr(cells_buf, L, c);
            if (std::memcmp(got_k.data(), exp_k, k_row_bytes) != 0) {
                err = "SESSION_VERIFY_WINDOW_K_MISMATCH: layer_slot=" + std::to_string(L) +
                      " compacted_cell=" + std::to_string(c) +
                      " pos=" + std::to_string(st.cell_positions[c]);
                return false;
            }
            if (std::memcmp(got_v.data(), exp_v, v_row_bytes) != 0) {
                err = "SESSION_VERIFY_WINDOW_V_MISMATCH: layer_slot=" + std::to_string(L) +
                      " compacted_cell=" + std::to_string(c) +
                      " pos=" + std::to_string(st.cell_positions[c]);
                return false;
            }
        }
        verify_out.verified_window_cells = static_cast<uint64_t>(picked.size());
    }

    // 9e. Final invariant check
    if (!pool_rt.planner.verify_invariants(err) || !pool_rt.verify_residency_matches_planner(err)) {
        err = "SESSION_VERIFY_FINAL_INVARIANTS_FAIL: " + err;
        return false;
    }

    prefill_last_logits_out = std::move(st.prefill_last_logits);
    cur_far_out = st.cur_far;
    verify_out.restore_seconds = (std::max)(0.0, now_sec_fn() - t0);
    return true;
}

}  // namespace llama_bridge
#endif  // X15_SESSION_WITH_LLAMA

}  // namespace x15_session
