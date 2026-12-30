// Mini-engine Stage 0 + Stage 1 (`mini_engine.cpp`)
//
//
// Governance & Non-Modification Contract:
//   - Uses ONLY frozen runtime DLLs (`llama.dll`, `ggml.dll`, `ggml-base.dll`, `ggml-hip.dll`,
//     SHA-256 verified against `MANIFEST.json` before any model load) and public C APIs.
//   - Fixed bounded GPU KV cache (`--ctx`): truly evicts graduated non-sink, non-scaffold pages
//     from GPU/backend KV storage directly into a flat host RAM shelf (`ShelfRam`) via
//     `ggml_backend_tensor_get` and frees physical slots with `llama_memory_seq_rm` (`0 <= p0 < p1 <= last_pos`).
//   - Zero-split `cb_eval`: ALWAYS returns `false` (0 extra graph splits), reads real `attn_inp_k_idxs`
//     and `attn_inp_v_idxs` on EVERY batch to fail-closed verify `KvSlotTracker`, and independently
//     cross-checks `attn_inp_kq_mask` on initial, post-eviction, and probe batches.
//   - Verifies 48-GDN recurrent-state SHA-256 invariance and GPU<->Shelf readback `memcmp`
//     on the first 2 eviction events and the final eviction event, plus Q4_0 row integrity on every eviction.
//   - Exit codes: 0 = success, 2 = any error (fail-closed), 4 = `--time-limit-s` exceeded.
//

// Include standard-library-only `pool_planner.hpp` and `gen_loop.hpp` BEFORE `<windows.h>` so Win32
// macros (`far`, `near`, `small`, `IN`, `OUT`, `ERROR`, `DELETE`) can never collide with them.
#include "pool_planner.hpp"
#include "gen_loop.hpp"

#define NOMINMAX
#include "platform.hpp"  // <windows.h>, <bcrypt.h>, <psapi.h>, or the same calls on Linux

#include <llama.h>
#include <ggml.h>
#include <ggml-alloc.h>
#include <ggml-backend.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <unordered_set>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "kv_slot_tracker.hpp"
#include "shelf_ram.hpp"
#include "kv_page_mover.hpp"
#include "fetch_text_stage.hpp"
#include "pool_stage.hpp"
#include "ask_stage.hpp"
#define X15_SESSION_WITH_LLAMA
#include "session_store.hpp"
#include "session_shrink.hpp"
#include "mtp_stage.hpp"

#ifdef _MSC_VER
#pragma comment(lib, "bcrypt.lib")
#pragma comment(lib, "psapi.lib")
#endif

extern "C" bool mini_eval_callback(struct ggml_tensor * t, bool ask, void * user_data);

namespace {

constexpr int kExitOk      = 0;
constexpr int kExitError   = 2;
constexpr int kExitTimeout = 4;

constexpr const char * kDefaultDllDir =
    "";  // give --dll-dir
constexpr const char * kDefaultManifest =
    "";  // give --manifest
constexpr const char * kDefaultAttnLayersCsv =
    "3,7,11,15,19,23,27,31,35,39,43,47,51,55,59,63";
constexpr uint32_t kDefaultRecurrentLayers = 48u;
constexpr uint32_t kPageTokensStd          = 64u;
constexpr uint32_t kSinkPages              = 2u;
constexpr uint32_t kScaffoldPeriod         = 33u;
constexpr uint32_t kScaffoldPhase          = 16u;
constexpr uint32_t kDefaultBatch           = 128u;
constexpr uint32_t kDefaultChunk           = 2048u;
constexpr uint32_t kDefaultWindowPages     = 64u;
constexpr size_t   kScoreThreads           = 8u;
constexpr double   kMiB                    = 1024.0 * 1024.0;

double qpc_now_seconds() {
    static const double inv_freq = []() -> double {
        LARGE_INTEGER f{};
        if (QueryPerformanceFrequency(&f) && f.QuadPart > 0) {
            return 1.0 / static_cast<double>(f.QuadPart);
        }
        return 0.0;
    }();
    LARGE_INTEGER c{};
    QueryPerformanceCounter(&c);
    return static_cast<double>(c.QuadPart) * inv_freq;
}

struct Cursor {
    const uint8_t * p = nullptr;
    size_t n = 0u;
    size_t at = 0u;

    bool take(void * out, size_t k) {
        if (k > n - at) return false;
        std::memcpy(out, p + at, k);
        at += k;
        return true;
    }

    template <typename T>
    bool get(T & out) {
        return take(&out, sizeof(T));
    }
};

struct LayerStats {
    int layer = -1;
    int32_t rtype = 0;
    int32_t stype = 0;
    uint64_t rrow = 0;
    uint64_t srow = 0;
    uint64_t rfinite_count = 0;
    uint64_t finite_count = 0;
    double rnorm = 0.0;
    double snorm = 0.0;
    float rmax = 0.0f;
    float smax = 0.0f;
};

struct CngHashGuard {
    BCRYPT_ALG_HANDLE alg = nullptr;
    BCRYPT_HASH_HANDLE hash = nullptr;
    ~CngHashGuard() {
        if (hash) BCryptDestroyHash(hash);
        if (alg) BCryptCloseAlgorithmProvider(alg, 0);
    }
};

struct LlamaBackendGuard {
    bool active = false;
    LlamaBackendGuard() {
        llama_backend_init();
        active = true;
    }
    void reset() {
        if (active) {
            llama_backend_free();
            active = false;
        }
    }
    ~LlamaBackendGuard() { reset(); }
    LlamaBackendGuard(const LlamaBackendGuard &) = delete;
    LlamaBackendGuard & operator=(const LlamaBackendGuard &) = delete;
};

struct LlamaModelGuard {
    llama_model * ptr = nullptr;
    explicit LlamaModelGuard(llama_model * p = nullptr) : ptr(p) {}
    void reset(llama_model * p = nullptr) {
        if (ptr) llama_model_free(ptr);
        ptr = p;
    }
    ~LlamaModelGuard() { reset(); }
    LlamaModelGuard(const LlamaModelGuard &) = delete;
    LlamaModelGuard & operator=(const LlamaModelGuard &) = delete;
};

struct LlamaContextGuard {
    llama_context * ptr = nullptr;
    explicit LlamaContextGuard(llama_context * p = nullptr) : ptr(p) {}
    void reset(llama_context * p = nullptr) {
        if (ptr) llama_free(ptr);
        ptr = p;
    }
    ~LlamaContextGuard() { reset(); }
    LlamaContextGuard(const LlamaContextGuard &) = delete;
    LlamaContextGuard & operator=(const LlamaContextGuard &) = delete;
};

// Incremental Windows CNG SHA-256 built on the CNG pattern from `gprep_stream.cpp:2708-2745`
struct CngIncrementalSha256 {
    CngHashGuard g;
    std::vector<UCHAR> obj;
    DWORD hlen = 0;
    bool initialized = false;

    bool init(std::string & err) {
        DWORD objn = 0, cb = 0;
        if (BCryptOpenAlgorithmProvider(&g.alg, BCRYPT_SHA256_ALGORITHM, nullptr, 0) < 0 ||
            BCryptGetProperty(g.alg, BCRYPT_OBJECT_LENGTH, reinterpret_cast<PUCHAR>(&objn), sizeof(objn), &cb, 0) < 0 ||
            BCryptGetProperty(g.alg, BCRYPT_HASH_LENGTH, reinterpret_cast<PUCHAR>(&hlen), sizeof(hlen), &cb, 0) < 0) {
            err = "CNG SHA-256 init failed";
            return false;
        }
        obj.resize(objn);
        if (BCryptCreateHash(g.alg, &g.hash, obj.data(), objn, nullptr, 0, 0) < 0) {
            err = "CNG hash create failed";
            return false;
        }
        initialized = true;
        return true;
    }

    bool update(const void * data, size_t size, std::string & err) {
        if (!initialized) {
            err = "CNG SHA-256 update before init";
            return false;
        }
        const uint8_t * ptr = static_cast<const uint8_t *>(data);
        size_t rem = size;
        constexpr size_t kChunk = static_cast<size_t>(1u) << 24;
        while (rem > 0) {
            const ULONG n = static_cast<ULONG>((std::min)(rem, kChunk));
            if (BCryptHashData(g.hash, const_cast<PUCHAR>(ptr), n, 0) < 0) {
                err = "CNG hash update failed";
                return false;
            }
            ptr += n;
            rem -= n;
        }
        return true;
    }

    bool finish_hex(std::string & hex_out, std::string & err) {
        if (!initialized) {
            err = "CNG SHA-256 finish before init";
            return false;
        }
        std::vector<UCHAR> out(hlen);
        if (BCryptFinishHash(g.hash, out.data(), hlen, 0) < 0) {
            err = "CNG hash finish failed";
            return false;
        }
        std::ostringstream s;
        s << std::hex << std::setfill('0');
        for (auto c : out) s << std::setw(2) << static_cast<unsigned>(c);
        hex_out = s.str();
        initialized = false;
        return true;
    }
};

std::string sha256_bytes_chunked(const void * data, size_t size, size_t chunk_size) {
    if (chunk_size == 0 || chunk_size > static_cast<size_t>((std::numeric_limits<ULONG>::max)())) {
        chunk_size = static_cast<size_t>(1u) << 24;  // 16 MiB
    }
    CngHashGuard g;
    DWORD objn = 0, cb = 0, hlen = 0;
    if (BCryptOpenAlgorithmProvider(&g.alg, BCRYPT_SHA256_ALGORITHM, nullptr, 0) < 0 ||
        BCryptGetProperty(g.alg, BCRYPT_OBJECT_LENGTH, reinterpret_cast<PUCHAR>(&objn), sizeof(objn), &cb, 0) < 0 ||
        BCryptGetProperty(g.alg, BCRYPT_HASH_LENGTH, reinterpret_cast<PUCHAR>(&hlen), sizeof(hlen), &cb, 0) < 0) {
        throw std::runtime_error("CNG SHA-256 init failed");
    }
    std::vector<UCHAR> obj(objn), out(hlen);
    if (BCryptCreateHash(g.alg, &g.hash, obj.data(), objn, nullptr, 0, 0) < 0) {
        throw std::runtime_error("CNG hash create failed");
    }
    const uint8_t * ptr = static_cast<const uint8_t *>(data);
    size_t rem = size;
    while (rem > 0) {
        const ULONG n = static_cast<ULONG>((std::min)(rem, chunk_size));
        if (BCryptHashData(g.hash, const_cast<PUCHAR>(ptr), n, 0) < 0) {
            throw std::runtime_error("CNG hash update failed");
        }
        ptr += n;
        rem -= n;
    }
    if (BCryptFinishHash(g.hash, out.data(), hlen, 0) < 0) {
        throw std::runtime_error("CNG hash finish failed");
    }
    std::ostringstream s;
    s << std::hex << std::setfill('0');
    for (auto c : out) s << std::setw(2) << static_cast<unsigned>(c);
    return s.str();
}

std::string sha256_bytes(const void * data, size_t size) {
    return sha256_bytes_chunked(data, size, static_cast<size_t>(1u) << 24);
}

std::string sha256_file(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("open failed: " + path);
    CngHashGuard g;
    DWORD objn = 0, cb = 0, hlen = 0;
    if (BCryptOpenAlgorithmProvider(&g.alg, BCRYPT_SHA256_ALGORITHM, nullptr, 0) < 0 ||
        BCryptGetProperty(g.alg, BCRYPT_OBJECT_LENGTH, reinterpret_cast<PUCHAR>(&objn), sizeof(objn), &cb, 0) < 0 ||
        BCryptGetProperty(g.alg, BCRYPT_HASH_LENGTH, reinterpret_cast<PUCHAR>(&hlen), sizeof(hlen), &cb, 0) < 0) {
        throw std::runtime_error("CNG SHA-256 init failed");
    }
    std::vector<UCHAR> obj(objn), out(hlen);
    if (BCryptCreateHash(g.alg, &g.hash, obj.data(), objn, nullptr, 0, 0) < 0) {
        throw std::runtime_error("CNG hash create failed");
    }
    std::vector<char> buf(1u << 16);
    while (f) {
        f.read(buf.data(), static_cast<std::streamsize>(buf.size()));
        const auto got = static_cast<ULONG>(f.gcount());
        if (got && BCryptHashData(g.hash, reinterpret_cast<PUCHAR>(buf.data()), got, 0) < 0) {
            throw std::runtime_error("CNG hash update failed");
        }
    }
    if (BCryptFinishHash(g.hash, out.data(), hlen, 0) < 0) {
        throw std::runtime_error("CNG hash finish failed");
    }
    std::ostringstream s;
    s << std::hex << std::setfill('0');
    for (auto c : out) s << std::setw(2) << static_cast<unsigned>(c);
    return s.str();
}

// Compute single deterministic SHA-256 over shelf pages in strictly ascending `page_id` order.
template <typename ShelfT>
bool compute_shelf_ordered_sha256(const ShelfT & shelf, std::string & sha_out, std::string & err) {
    CngIncrementalSha256 h;
    if (!h.init(err)) {
        return false;
    }
    std::string cb_err;
    const bool ok = shelf.for_each_page_sorted_asc(
        [&](uint32_t /*pid*/, const uint8_t * ptr, size_t len) -> bool {
            return h.update(ptr, len, cb_err);
        },
        err);
    if (!ok) {
        if (!cb_err.empty()) err = cb_err;
        return false;
    }
    return h.finish_hex(sha_out, err);
}

std::string json_string(const std::string & value) {
    std::ostringstream out;
    out << '"';
    for (const unsigned char ch : value) {
        switch (ch) {
            case '"': out << "\\\""; break;
            case '\\': out << "\\\\"; break;
            case '\b': out << "\\b"; break;
            case '\f': out << "\\f"; break;
            case '\n': out << "\\n"; break;
            case '\r': out << "\\r"; break;
            case '\t': out << "\\t"; break;
            default:
                if (ch < 0x20) {
                    out << "\\u00" << std::hex << std::setw(2) << std::setfill('0') << static_cast<int>(ch) << std::dec;
                } else {
                    out << static_cast<char>(ch);
                }
        }
    }
    out << '"';
    return out.str();
}

std::string json_double(double v) {
    if (!std::isfinite(v)) {
        throw std::runtime_error("refusing to serialize non-finite double to JSON");
    }
    std::ostringstream out;
    out << std::setprecision(17) << v;
    return out.str();
}

double query_peak_rss_mib(uint64_t * peak_bytes_out = nullptr) {
    PROCESS_MEMORY_COUNTERS pmc{};
    pmc.cb = sizeof(pmc);
    if (!GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        if (peak_bytes_out) *peak_bytes_out = 0ull;
        return 0.0;
    }
    if (peak_bytes_out) *peak_bytes_out = static_cast<uint64_t>(pmc.PeakWorkingSetSize);
    return static_cast<double>(pmc.PeakWorkingSetSize) / kMiB;
}

void write_bytes_atomic_no_overwrite(const std::string & path_str, const void * data, size_t size) {
    namespace fs = std::filesystem;
    const fs::path dst(path_str);
    if (fs::exists(dst)) {
        throw std::runtime_error("refusing to overwrite existing file: " + path_str);
    }
    if (dst.has_parent_path()) {
        fs::create_directories(dst.parent_path());
    }
    const fs::path tmp(path_str + ".tmp." + std::to_string(GetCurrentProcessId()));
    if (fs::exists(tmp)) {
        std::error_code ec;
        fs::remove(tmp, ec);
    }
    try {
        {
            std::ofstream f(tmp, std::ios::binary | std::ios::out | std::ios::trunc);
            if (!f) throw std::runtime_error("cannot create temp file: " + tmp.string());
            const char * ptr = static_cast<const char *>(data);
            size_t rem = size;
            constexpr size_t kWriteChunk = static_cast<size_t>(1u) << 24;
            while (rem > 0) {
                const size_t n = (std::min)(rem, kWriteChunk);
                f.write(ptr, static_cast<std::streamsize>(n));
                if (!f.good()) throw std::runtime_error("failed writing temp file: " + tmp.string());
                ptr += n;
                rem -= n;
            }
            f.flush();
            if (!f.good()) throw std::runtime_error("failed flushing temp file: " + tmp.string());
        }
        if (fs::exists(dst)) {
            throw std::runtime_error("refusing to overwrite existing file (race check): " + path_str);
        }
        fs::rename(tmp, dst);
    } catch (...) {
        std::error_code ec;
        fs::remove(tmp, ec);
        throw;
    }
}

void write_file_atomic_no_overwrite(const std::string & path_str, const std::string & content) {
    write_bytes_atomic_no_overwrite(path_str, content.data(), content.size());
}

// RAII streaming atomic file writer (no-overwrite, removes `.tmp.<pid>` on failure/exception).
class AtomicStreamFileWriter {
public:
    AtomicStreamFileWriter() = default;
    ~AtomicStreamFileWriter() { cleanup_uncommitted(); }
    AtomicStreamFileWriter(const AtomicStreamFileWriter &) = delete;
    AtomicStreamFileWriter & operator=(const AtomicStreamFileWriter &) = delete;
    AtomicStreamFileWriter(AtomicStreamFileWriter &&) = delete;
    AtomicStreamFileWriter & operator=(AtomicStreamFileWriter &&) = delete;

    void open(const std::string & path_str) {
        namespace fs = std::filesystem;
        dst_ = fs::path(path_str);
        if (fs::exists(dst_)) {
            throw std::runtime_error("refusing to overwrite existing file: " + path_str);
        }
        if (dst_.has_parent_path()) {
            fs::create_directories(dst_.parent_path());
        }
        tmp_ = fs::path(path_str + ".tmp." + std::to_string(GetCurrentProcessId()));
        if (fs::exists(tmp_)) {
            std::error_code ec;
            fs::remove(tmp_, ec);
        }
        out_.open(tmp_, std::ios::binary | std::ios::out | std::ios::trunc);
        if (!out_) {
            throw std::runtime_error("cannot create streaming temp file: " + tmp_.string());
        }
        bytes_written_ = 0ull;
        opened_ = true;
        committed_ = false;
    }

    void write(const void * data, size_t nbytes) {
        if (!opened_ || committed_) {
            throw std::runtime_error("AtomicStreamFileWriter::write on closed writer");
        }
        if (nbytes == 0u) return;
        out_.write(static_cast<const char *>(data), static_cast<std::streamsize>(nbytes));
        if (!out_.good()) {
            throw std::runtime_error("failed writing streaming temp file: " + tmp_.string());
        }
        bytes_written_ += static_cast<uint64_t>(nbytes);
    }

    void commit() {
        if (!opened_ || committed_) return;
        out_.flush();
        if (!out_.good()) {
            throw std::runtime_error("failed flushing streaming temp file: " + tmp_.string());
        }
        out_.close();
        namespace fs = std::filesystem;
        if (fs::exists(dst_)) {
            throw std::runtime_error("refusing to overwrite existing file (race check): " + dst_.string());
        }
        fs::rename(tmp_, dst_);
        committed_ = true;
    }

    uint64_t bytes_written() const noexcept { return bytes_written_; }
    std::string dst_path() const { return dst_.string(); }

private:
    void cleanup_uncommitted() noexcept {
        if (opened_ && !committed_) {
            try {
                if (out_.is_open()) out_.close();
                std::error_code ec;
                std::filesystem::remove(tmp_, ec);
            } catch (...) {
            }
        }
    }

    std::filesystem::path dst_;
    std::filesystem::path tmp_;
    std::ofstream out_;
    uint64_t bytes_written_ = 0ull;
    bool opened_ = false;
    bool committed_ = false;
};

bool scan_float_payload(
    int32_t type,
    const uint8_t * data,
    size_t bytes,
    double & norm,
    float & max_abs,
    uint64_t & count,
    std::string & error,
    const std::string & where
) {
    double ss = 0.0;
    float mx = 0.0f;
    if (type == GGML_TYPE_F32) {
        if (bytes % 4 != 0) {
            error = "misaligned F32 payload at " + where;
            return false;
        }
        count = bytes / 4;
        for (size_t i = 0; i < count; i++) {
            float x = 0.0f;
            std::memcpy(&x, data + i * 4, 4);
            if (!std::isfinite(x)) {
                error = "NaN/Inf at " + where + " index " + std::to_string(i);
                return false;
            }
            ss += static_cast<double>(x) * static_cast<double>(x);
            mx = (std::max)(mx, std::fabs(x));
        }
    } else if (type == GGML_TYPE_F16) {
        if (bytes % 2 != 0) {
            error = "misaligned F16 payload at " + where;
            return false;
        }
        count = bytes / 2;
        for (size_t i = 0; i < count; i++) {
            ggml_fp16_t h = 0;
            std::memcpy(&h, data + i * 2, 2);
            const float x = ggml_fp16_to_fp32(h);
            if (!std::isfinite(x)) {
                error = "NaN/Inf at " + where + " index " + std::to_string(i);
                return false;
            }
            ss += static_cast<double>(x) * static_cast<double>(x);
            mx = (std::max)(mx, std::fabs(x));
        }
    } else {
        error = "per-layer numeric scan supports only F32/F16; unexpected type at " + where +
                " type=" + std::to_string(type);
        return false;
    }
    norm = std::sqrt(ss);
    max_abs = mx;
    return true;
}

bool analyze_recurrent(
    const std::vector<uint8_t> & b,
    uint32_t required_layers,
    std::vector<LayerStats> & stats,
    std::string & error
) {
    Cursor c{b.data(), b.size(), 0u};
    uint32_t magic = 0;
    int32_t seq_id = -1;
    if (!c.get(magic) || magic != 0xaf143cd8u) {
        error = "bad sequence-state magic";
        return false;
    }
    if (!c.get(seq_id) || seq_id != 0) {
        error = "unexpected sequence id in state header";
        return false;
    }
    uint32_t cells = 0;
    if (!c.get(cells) || cells != 1) {
        error = "expected one recurrent cell";
        return false;
    }
    int32_t pos = 0;
    uint32_t nseq = 0;
    if (!c.get(pos) || !c.get(nseq) || nseq != 0) {
        error = "invalid per-cell metadata; expected n_seq_id=0";
        return false;
    }
    uint32_t trans = 0, nlayer = 0;
    if (!c.get(trans) || !c.get(nlayer)) {
        error = "truncated recurrent header";
        return false;
    }
    if (trans != 0) {
        error = "s_trans must be 0 (rollback records unsupported)";
        return false;
    }
    const uint32_t k = required_layers;
    if (nlayer < k) {
        error = "model layer count is smaller than recurrent record count";
        return false;
    }
    std::vector<LayerStats> tmp(k);
    std::vector<uint64_t> ple_rows;
    for (uint32_t i = 0; i < k; i++) {
        int32_t type = 0;
        uint64_t row = 0;
        if (!c.get(type) || !c.get(row) || (type != GGML_TYPE_F32 && type != GGML_TYPE_F16) || row == 0) {
            error = "invalid/truncated R descriptor at record " + std::to_string(i);
            return false;
        }
        auto & z = tmp[i];
        z.layer = static_cast<int>(i);
        z.rtype = type;
        z.rrow = row;
        if (row > SIZE_MAX || row > c.n - c.at) {
            error = "truncated R payload";
            return false;
        }
        if (!scan_float_payload(type, c.p + c.at, static_cast<size_t>(row), z.rnorm, z.rmax, z.rfinite_count,
                                error, "R record " + std::to_string(i))) {
            return false;
        }
        c.at += static_cast<size_t>(row);
        if (c.at + sizeof(int32_t) <= c.n) {
            int32_t peek = 0;
            std::memcpy(&peek, c.p + c.at, sizeof(peek));
            if (peek != GGML_TYPE_F32 && peek != GGML_TYPE_F16) {
                uint64_t prow = 0;
                if (!c.get(prow) || prow < 2 || prow > c.n - c.at) {
                    error = "invalid PLE descriptor";
                    return false;
                }
                ple_rows.push_back(prow);
                c.at += static_cast<size_t>(prow);
            }
        }
    }
    for (uint32_t i = 0; i < k; i++) {
        int32_t type = 0;
        uint64_t row = 0;
        if (!c.get(type) || !c.get(row) || (type != GGML_TYPE_F32 && type != GGML_TYPE_F16) || row == 0) {
            error = "invalid/truncated S descriptor at record " + std::to_string(i);
            return false;
        }
        auto & z = tmp[i];
        z.stype = type;
        z.srow = row;
        if (row > SIZE_MAX || row > c.n - c.at) {
            error = "truncated S payload";
            return false;
        }
        if (!scan_float_payload(type, c.p + c.at, static_cast<size_t>(row), z.snorm, z.smax, z.finite_count,
                                error, "S record " + std::to_string(i))) {
            return false;
        }
        c.at += static_cast<size_t>(row);
    }
    auto same = [](const auto & v, auto f) {
        for (size_t i = 1; i < v.size(); i++) {
            if (f(v[i]) != f(v[0])) return false;
        }
        return true;
    };
    if (!same(tmp, [](const LayerStats & z) { return z.rtype; }) ||
        !same(tmp, [](const LayerStats & z) { return z.rrow; })) {
        error = "R descriptor differs across recurrent records";
        return false;
    }
    if (!same(tmp, [](const LayerStats & z) { return z.stype; }) ||
        !same(tmp, [](const LayerStats & z) { return z.srow; })) {
        error = "S descriptor differs across recurrent records";
        return false;
    }
    if (!same(ple_rows, [](uint64_t x) { return x; })) {
        error = "PLE row size differs across records";
        return false;
    }
    if (c.at != c.n) {
        error = "trailing bytes after recurrent payload";
        return false;
    }
    if (k != 48u) {
        error = "recurrent record count must be 48";
        return false;
    }
    (void)nlayer;
    (void)pos;
    stats.swap(tmp);
    return true;
}

struct VerifiedDllInfo {
    std::string manifest_sha256;
    std::vector<std::pair<std::string, std::string>> dll_sha256s;
};

// Devices whose KV cache must be in GPU memory
bool is_gpu_device(const std::string & device) {
    return device == "ROCm0" || device == "CUDA0";
}

// llama.cpp's libraries that must be the ones of the manifest. A GPU library belongs to them when the device needs it,
// when the manifest lists it, or when it is loaded.
std::vector<std::string> checked_libraries(const std::string & device, const std::string & manifest_text) {
    std::vector<std::string> names = {TAT_LIBRARY("llama"), TAT_LIBRARY("ggml"), TAT_LIBRARY("ggml-base")};
    const std::pair<const char *, const char *> gpu_libraries[] = {{TAT_LIBRARY("ggml-hip"), "ROCm0"}, {TAT_LIBRARY("ggml-cuda"), "CUDA0"}};
    for (const auto & [library, its_device] : gpu_libraries) {
        const std::string quoted = std::string("\"") + library + "\"";
        if (device == its_device || manifest_text.find(quoted) != std::string::npos || GetModuleHandleA(library)) {
            names.push_back(library);
        }
    }
    return names;
}

bool verify_runtime_dlls(
    const std::string & dir,
    const std::string & manifest,
    const std::string & device,
    const std::string & audit_path,
    VerifiedDllInfo & info_out
) {
    info_out = VerifiedDllInfo{};
    std::ifstream mf(manifest);
    if (!mf) {
        std::cerr << "ERROR cannot open DLL manifest: " << manifest << "\n";
        return false;
    }
    std::string text((std::istreambuf_iterator<char>(mf)), {});
    info_out.manifest_sha256 = sha256_file(manifest);
    std::ostringstream audit;
    audit << "manifest=" << manifest << " manifest_sha256=" << info_out.manifest_sha256 << "\n";
    for (const std::string & name : checked_libraries(device, text)) {
        std::regex re(std::string("\\\"name\\\"\\s*:\\s*\\\"") + name +
                      "\\\"[\\s\\S]{0,700}?\\\"sha256\\\"\\s*:\\s*\\\"([0-9A-Fa-f]{64})\\\"");
        std::smatch m;
        if (!std::regex_search(text, m, re)) {
            std::cerr << "ERROR manifest has no SHA-256 for " << name << "\n";
            return false;
        }
        std::string path = dir + TAT_SEP + name;
        std::string expected = m[1].str();
        std::transform(expected.begin(), expected.end(), expected.begin(),
                       [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
        try {
            const std::string actual = sha256_file(path);
            if (actual != expected) {
                std::cerr << "ERROR DLL hash mismatch " << name << " expected=" << expected
                          << " actual=" << actual << "\n";
                return false;
            }
        } catch (const std::exception & e) {
            std::cerr << "ERROR " << e.what() << "\n";
            return false;
        }
        HMODULE h = GetModuleHandleA(name.c_str());
        if (!h) {
            std::cerr << "ERROR expected DLL is not loaded before model load: " << name << "\n" << tat_why_not_loaded(path);
            return false;
        }
        char loaded[MAX_PATH] = {};
        GetModuleFileNameA(h, loaded, MAX_PATH);
        std::string loaded_hash;
        try {
            loaded_hash = sha256_file(loaded);
            if (loaded_hash != expected) {
                std::cerr << "ERROR loaded DLL hash mismatch " << name << " path=" << loaded
                          << " expected=" << expected << " actual=" << loaded_hash << "\n";
                return false;
            }
        } catch (const std::exception & e) {
            std::cerr << "ERROR " << e.what() << "\n";
            return false;
        }
        std::cout << "verified_dll=" << loaded << " sha256=" << expected << "\n";
        audit << "name=" << name << " loaded_path=" << loaded << " manifest_sha256=" << expected
              << " verified_sha256=" << loaded_hash << "\n";
        info_out.dll_sha256s.emplace_back(name, loaded_hash);
    }
    write_file_atomic_no_overwrite(audit_path, audit.str());
    return true;
}

std::vector<llama_token> read_tokens(const std::string & p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open token file: " + p);
    const auto n = f.tellg();
    if (n < 0 || (n % 4) != 0) throw std::runtime_error("token file byte size is not divisible by int32 size");
    std::vector<llama_token> v(static_cast<size_t>(n) / 4);
    f.seekg(0);
    f.read(reinterpret_cast<char *>(v.data()), n);
    if (!f) throw std::runtime_error("token file read error");
    return v;
}

struct TokenScoreVectors {
    std::vector<double> values;
    std::vector<double> entropy;
    std::vector<int> top1;
    std::vector<double> margin;
    std::vector<int> argmax_token_id;

    void clear() {
        values.clear();
        entropy.clear();
        top1.clear();
        margin.clear();
        argmax_token_id.clear();
    }
    void reserve(size_t n) {
        values.reserve(n);
        entropy.reserve(n);
        top1.reserve(n);
        margin.reserve(n);
        argmax_token_id.reserve(n);
    }
    void push_back(double v, double ent, int t1, double mrg, int argmax_id) {
        values.push_back(v);
        entropy.push_back(ent);
        top1.push_back(t1);
        margin.push_back(mrg);
        argmax_token_id.push_back(argmax_id);
    }
};

bool compute_token_nll_from_logits(
    const float * l,
    int vocab,
    llama_token id,
    double & nll_out,
    double & entropy_out,
    int & top1_out,
    double & margin_out,
    std::string & err,
    int * argmax_id_out = nullptr
) {
    if (!l) {
        err = "logits unavailable";
        return false;
    }
    if (id < 0 || id >= vocab) {
        err = "target token id outside vocabulary";
        return false;
    }
    float mx = -std::numeric_limits<float>::infinity();
    float mx2 = -std::numeric_limits<float>::infinity();
    int best_id = -1;
    for (int k = 0; k < vocab; k++) {
        if (!std::isfinite(l[k])) {
            err = "logits contain NaN/Inf at vocabulary index " + std::to_string(k);
            return false;
        }
        if (l[k] > mx) {
            mx2 = mx;
            mx = l[k];
            best_id = k;
        } else if (l[k] > mx2) {
            mx2 = l[k];
        }
    }
    if (best_id < 0 || best_id >= vocab) {
        err = "computed argmax token id outside vocabulary";
        return false;
    }
    double z = 0.0;
    double s = 0.0;
    for (int k = 0; k < vocab; k++) {
        const double d = static_cast<double>(l[k]) - static_cast<double>(mx);
        const double e = std::exp(d);
        z += e;
        s += e * d;
    }
    const double log_z = std::log(z);
    const double v = static_cast<double>(mx) + log_z - static_cast<double>(l[id]);
    const double entropy = log_z - s / z;
    const int top1 = (static_cast<int>(id) == best_id) ? 1 : 0;
    const double margin = (vocab >= 2) ? (static_cast<double>(mx) - static_cast<double>(mx2)) : 0.0;
    if (!std::isfinite(v) || !std::isfinite(entropy) || !std::isfinite(margin)) {
        err = "computed NLL/entropy/margin is NaN/Inf";
        return false;
    }
    nll_out = v;
    entropy_out = entropy;
    top1_out = top1;
    margin_out = margin;
    if (argmax_id_out) {
        *argmax_id_out = best_id;
    }
    return true;
}

bool score_rows_parallel(
    const std::vector<const float *> & rows,
    int vocab,
    const std::vector<llama_token> & ids,
    size_t max_threads,
    TokenScoreVectors & scores,
    std::string & err
) {
    struct Row {
        double nll = 0.0, entropy = 0.0, margin = 0.0;
        int top1 = 0;
        int argmax_id = -1;
        bool ok = false;
        std::string err;
    };
    const size_t n = rows.size();
    if (ids.size() != n) {
        err = "score_rows_parallel: rows/ids size mismatch";
        return false;
    }
    std::vector<Row> out(n);
    std::atomic<size_t> next{0};
    auto work = [&]() {
        for (size_t j = next.fetch_add(1); j < n; j = next.fetch_add(1)) {
            Row & r = out[j];
            r.ok = compute_token_nll_from_logits(
                rows[j], vocab, ids[j], r.nll, r.entropy, r.top1, r.margin, r.err, &r.argmax_id);
        }
    };
    std::vector<std::thread> threads;
    const size_t n_workers = (std::min)(n, max_threads);
    for (size_t i = 1; i < n_workers; i++) threads.emplace_back(work);
    work();
    for (std::thread & th : threads) th.join();
    for (const Row & r : out) {
        if (!r.ok) {
            err = r.err;
            return false;
        }
        scores.push_back(r.nll, r.entropy, r.top1, r.margin, r.argmax_id);
    }
    return true;
}

bool capture_recurrent_partial_into(
    llama_context * ctx,
    std::vector<uint8_t> & buf,
    std::string & err
) {
    const size_t n = llama_state_seq_get_size_ext(ctx, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    if (n == 0) {
        err = "partial recurrent state size is zero";
        return false;
    }
    buf.resize(n);
    const size_t w = llama_state_seq_get_data_ext(ctx, buf.data(), buf.size(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    if (w != n) {
        err = "partial recurrent state read length mismatch: got=" + std::to_string(w) +
              " expected=" + std::to_string(n);
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Streaming Method 2 parity helpers
// ---------------------------------------------------------------------------

void trim_span_ascii(const char * & a, const char * & b) noexcept {
    while (a < b && (*a == ' ' || *a == '\t' || *a == '\r' || *a == '\n')) a++;
    while (b > a && (b[-1] == ' ' || b[-1] == '\t' || b[-1] == '\r' || b[-1] == '\n')) b--;
}

bool parse_u64_span_strict(const char * a, const char * b, uint64_t & out, std::string & err, const char * label) {
    trim_span_ascii(a, b);
    if (a == b) {
        err = std::string("empty ") + label;
        return false;
    }
    uint64_t val = 0;
    for (const char * p = a; p < b; p++) {
        if (*p < '0' || *p > '9') {
            err = std::string("invalid integer in ") + label + ": '" + std::string(a, b) + "'";
            return false;
        }
        const uint64_t d = static_cast<uint64_t>(*p - '0');
        if (val > ((std::numeric_limits<uint64_t>::max)() - d) / 10ull) {
            err = std::string("integer overflow in ") + label;
            return false;
        }
        val = val * 10ull + d;
    }
    out = val;
    return true;
}

bool parse_u64_range_span(
    const char * a,
    const char * b,
    uint64_t & lo_out,
    uint64_t & hi_out,
    std::string & err,
    const char * label
) {
    trim_span_ascii(a, b);
    if (a == b) {
        err = std::string("empty item in ") + label;
        return false;
    }
    const char * dash = nullptr;
    for (const char * p = a; p < b; p++) {
        if (*p == '-') {
            if (dash != nullptr) {
                err = std::string("malformed range (multiple '-') in ") + label + ": '" + std::string(a, b) + "'";
                return false;
            }
            dash = p;
        }
    }
    if (!dash) {
        uint64_t v = 0;
        if (!parse_u64_span_strict(a, b, v, err, label)) return false;
        lo_out = v;
        hi_out = v;
        return true;
    }
    uint64_t lo = 0, hi = 0;
    if (!parse_u64_span_strict(a, dash, lo, err, label)) return false;
    if (!parse_u64_span_strict(dash + 1, b, hi, err, label)) return false;
    if (hi < lo) {
        err = std::string("reversed range ") + std::to_string(lo) + "-" + std::to_string(hi) + " in " + label;
        return false;
    }
    lo_out = lo;
    hi_out = hi;
    return true;
}

// Exact mirror of `stream_prefill.hpp:244-254`
uint32_t compute_stream_far_end_page(
    size_t cur_tok,
    uint32_t window_pages,
    uint32_t page_tokens = kPageTokensStd
) noexcept {
    if (page_tokens == 0u) return 0u;
    const size_t recent_window_tokens = static_cast<size_t>(window_pages) * static_cast<size_t>(page_tokens);
    return (cur_tok > recent_window_tokens)
        ? static_cast<uint32_t>((cur_tok - recent_window_tokens) / static_cast<size_t>(page_tokens))
        : 0u;
}

// Exact mirror of `stream_prefill.hpp:261-278`
std::vector<std::pair<uint32_t, uint32_t>> compute_stream_graduation_schedule(
    size_t total_e,
    uint32_t chunk_tokens,
    uint32_t window_pages,
    uint32_t page_tokens = kPageTokensStd
) {
    std::vector<std::pair<uint32_t, uint32_t>> steps;
    if (chunk_tokens == 0u || page_tokens == 0u) return steps;
    uint32_t cur_far = 0u;
    for (size_t chunk_begin = 0; chunk_begin < total_e; chunk_begin += static_cast<size_t>(chunk_tokens)) {
        const size_t cur_tok = (std::min)(chunk_begin + static_cast<size_t>(chunk_tokens), total_e);
        const uint32_t next_far = compute_stream_far_end_page(cur_tok, window_pages, page_tokens);
        if (next_far > cur_far) {
            steps.emplace_back(cur_far, next_far);
            cur_far = next_far;
        }
    }
    return steps;
}

// Exact mirror of `stream_prefill.hpp:286-304`
bool is_scaffold_page(
    uint32_t p,
    const std::vector<uint8_t> * custom_scaffold_mask = nullptr
) noexcept {
    if (p < kSinkPages) return false;
    if (custom_scaffold_mask != nullptr) {
        return (static_cast<size_t>(p) < custom_scaffold_mask->size()) &&
               ((*custom_scaffold_mask)[static_cast<size_t>(p)] != 0u);
    }
    return ((p - kSinkPages) % kScaffoldPeriod) == kScaffoldPhase;
}

// Exact mirror of `stream_prefill.hpp:812-940`
bool parse_stream_scaffold_stream(
    std::istream & in,
    size_t total_pages,
    const std::string & source_label,
    std::vector<uint8_t> & mask_out,
    std::vector<uint32_t> & far_pages_out,
    std::string & err
) {
    mask_out.clear();
    far_pages_out.clear();
    if (total_pages == 0u) {
        err = "scaffold_file invalid total_pages=0 (" + source_label + ")";
        return false;
    }

    struct ActiveLine {
        size_t lineno = 0;
        std::string text;
    };
    std::vector<ActiveLine> active_lines;
    std::string line;
    size_t lineno = 0;
    while (std::getline(in, line)) {
        lineno++;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        for (unsigned char c : line) {
            if (c > 0x7fu) {
                err = "scaffold_file must be ASCII (" + source_label + ":" + std::to_string(lineno) + ")";
                return false;
            }
        }
        const char * a = line.data();
        const char * b = a + line.size();
        trim_span_ascii(a, b);
        if (a == b || *a == '#') continue;
        active_lines.push_back({lineno, line});
    }

    if (active_lines.empty()) {
        err = "scaffold_file contains 0 active lines (" + source_label + "; use '-' for empty scaffold)";
        return false;
    }

    bool any_tab = false;
    for (const auto & al : active_lines) {
        if (al.text.find('\t') != std::string::npos) {
            any_tab = true;
            break;
        }
    }

    std::vector<std::pair<size_t, std::string>> page_list_chunks;
    if (any_tab) {
        if (active_lines.size() != 1u) {
            err = "scaffold_file X7-PAGE-SCHEDULE-v2 format must contain exactly 1 active 'always' line (" +
                  source_label + ")";
            return false;
        }
        const auto & al = active_lines[0];
        const size_t tab = al.text.find('\t');
        if (tab == std::string::npos || al.text.find('\t', tab + 1u) != std::string::npos) {
            err = "scaffold_file expects exactly 2 tab-separated columns (" + source_label + ":" +
                  std::to_string(al.lineno) + ")";
            return false;
        }
        const char * k0 = al.text.data();
        const char * k1 = al.text.data() + tab;
        trim_span_ascii(k0, k1);
        if (static_cast<size_t>(k1 - k0) != 6u || std::memcmp(k0, "always", 6u) != 0) {
            err = "scaffold_file only accepts 'always' row kind (" + source_label + ":" +
                  std::to_string(al.lineno) + ")";
            return false;
        }
        const char * v0 = al.text.data() + tab + 1u;
        const char * v1 = al.text.data() + al.text.size();
        trim_span_ascii(v0, v1);
        if (v0 == v1) {
            err = "scaffold_file empty 'always' value (" + source_label + ":" + std::to_string(al.lineno) + ")";
            return false;
        }
        if (static_cast<size_t>(v1 - v0) == 1u && *v0 == '-') {
            mask_out.assign(total_pages, static_cast<uint8_t>(0));
            return true;
        }
        page_list_chunks.emplace_back(al.lineno, std::string(v0, v1));
    } else {
        if (active_lines.size() == 1u) {
            const char * v0 = active_lines[0].text.data();
            const char * v1 = v0 + active_lines[0].text.size();
            trim_span_ascii(v0, v1);
            if (static_cast<size_t>(v1 - v0) == 1u && *v0 == '-') {
                mask_out.assign(total_pages, static_cast<uint8_t>(0));
                return true;
            }
        }
        for (const auto & al : active_lines) {
            const char * v0 = al.text.data();
            const char * v1 = v0 + al.text.size();
            trim_span_ascii(v0, v1);
            if (static_cast<size_t>(v1 - v0) == 1u && *v0 == '-') {
                err = "scaffold_file '-' empty marker cannot be mixed with other lines (" +
                      source_label + ":" + std::to_string(al.lineno) + ")";
                return false;
            }
            page_list_chunks.emplace_back(al.lineno, std::string(v0, v1));
        }
    }

    std::vector<uint8_t> seen(total_pages, static_cast<uint8_t>(0));
    mask_out.assign(total_pages, static_cast<uint8_t>(0));
    for (const auto & ch : page_list_chunks) {
        const size_t ln = ch.first;
        const std::string & s = ch.second;
        const char * cur = s.data();
        const char * end = s.data() + s.size();
        while (true) {
            const char * comma = cur;
            while (comma < end && *comma != ',') comma++;
            uint64_t lo = 0, hi = 0;
            std::string rerr;
            if (!parse_u64_range_span(cur, comma, lo, hi, rerr, "scaffold page_id")) {
                err = "scaffold_file " + rerr + " (" + source_label + ":" + std::to_string(ln) + ")";
                mask_out.clear();
                return false;
            }
            if (hi >= static_cast<uint64_t>(total_pages)) {
                err = "scaffold_file page_id=" + std::to_string(hi) + " >= total_pages=" +
                      std::to_string(total_pages) + " (" + source_label + ":" + std::to_string(ln) + ")";
                mask_out.clear();
                return false;
            }
            for (uint64_t p = lo; p <= hi; p++) {
                const size_t pu = static_cast<size_t>(p);
                if (seen[pu] != 0u) {
                    err = "scaffold_file duplicate page_id=" + std::to_string(p) +
                          " (" + source_label + ":" + std::to_string(ln) + ")";
                    mask_out.clear();
                    return false;
                }
                seen[pu] = 1u;
                if (p >= static_cast<uint64_t>(kSinkPages)) {
                    mask_out[pu] = 1u;
                }
            }
            if (comma == end) break;
            cur = comma + 1;
        }
    }
    for (size_t p = kSinkPages; p < total_pages; p++) {
        if (mask_out[p] != 0u) {
            far_pages_out.push_back(static_cast<uint32_t>(p));
        }
    }
    return true;
}

std::vector<int32_t> parse_layer_list_csv(const std::string & csv) {
    std::vector<int32_t> out;
    const char * cur = csv.data();
    const char * end = csv.data() + csv.size();
    while (cur < end) {
        const char * comma = cur;
        while (comma < end && *comma != ',') comma++;
        uint64_t v = 0;
        std::string err;
        if (!parse_u64_span_strict(cur, comma, v, err, "layer_id") || v > 100000ull) {
            throw std::runtime_error("invalid --expected-attn-layers: " + err);
        }
        out.push_back(static_cast<int32_t>(v));
        if (comma == end) break;
        cur = comma + 1;
    }
    if (out.empty()) {
        throw std::runtime_error("--expected-attn-layers must not be empty");
    }
    return out;
}

uint32_t parse_u32_strict(const std::string & s, const char * flag, bool allow_zero) {
    uint64_t v = 0;
    std::string err;
    if (!parse_u64_span_strict(s.data(), s.data() + s.size(), v, err, flag)) {
        throw std::runtime_error(err);
    }
    if (!allow_zero && v == 0ull) {
        throw std::runtime_error(std::string(flag) + " must be > 0");
    }
    if (v > static_cast<uint64_t>((std::numeric_limits<uint32_t>::max)())) {
        throw std::runtime_error(std::string(flag) + " overflows uint32_t");
    }
    return static_cast<uint32_t>(v);
}

int32_t parse_i32_strict(const std::string & s, const char * flag, bool allow_negative) {
    const char * a = s.data();
    const char * b = a + s.size();
    trim_span_ascii(a, b);
    if (a == b) throw std::runtime_error(std::string("empty value for ") + flag);
    bool neg = false;
    if (*a == '-') {
        if (!allow_negative) throw std::runtime_error(std::string(flag) + " must be >= 0");
        neg = true;
        a++;
    }
    uint64_t v = 0;
    std::string err;
    if (!parse_u64_span_strict(a, b, v, err, flag)) {
        throw std::runtime_error(err);
    }
    if (!neg) {
        if (v > static_cast<uint64_t>((std::numeric_limits<int32_t>::max)())) {
            throw std::runtime_error(std::string(flag) + " overflows int32_t");
        }
        return static_cast<int32_t>(v);
    }
    if (v > static_cast<uint64_t>((std::numeric_limits<int32_t>::max)()) + 1ull) {
        throw std::runtime_error(std::string(flag) + " underflows int32_t");
    }
    if (v == static_cast<uint64_t>((std::numeric_limits<int32_t>::max)()) + 1ull) {
        return (std::numeric_limits<int32_t>::min)();
    }
    return -static_cast<int32_t>(v);
}

int64_t parse_i64_strict(const std::string & s, const char * flag, bool allow_negative) {
    const char * a = s.data();
    const char * b = a + s.size();
    trim_span_ascii(a, b);
    if (a == b) throw std::runtime_error(std::string("empty value for ") + flag);
    bool neg = false;
    if (*a == '-') {
        if (!allow_negative) throw std::runtime_error(std::string(flag) + " must be >= 0");
        neg = true;
        a++;
    }
    uint64_t v = 0;
    std::string err;
    if (!parse_u64_span_strict(a, b, v, err, flag)) {
        throw std::runtime_error(err);
    }
    if (!neg) {
        if (v > static_cast<uint64_t>((std::numeric_limits<int64_t>::max)())) {
            throw std::runtime_error(std::string(flag) + " overflows int64_t");
        }
        return static_cast<int64_t>(v);
    }
    if (v > static_cast<uint64_t>((std::numeric_limits<int64_t>::max)()) + 1ull) {
        throw std::runtime_error(std::string(flag) + " underflows int64_t");
    }
    if (v == static_cast<uint64_t>((std::numeric_limits<int64_t>::max)()) + 1ull) {
        return (std::numeric_limits<int64_t>::min)();
    }
    return -static_cast<int64_t>(v);
}

uint64_t parse_gib_to_bytes_strict(
    const std::string & s,
    const char * flag,
    bool allow_zero,
    double & gib_out
) {
    double v = 0.0;
    if (!x13_gen::detail::parse_finite_double_strict(s, v)) {
        throw std::runtime_error(std::string(flag) + " must be a finite number (GiB): " + s);
    }
    if (allow_zero ? (v < 0.0) : (v <= 0.0)) {
        throw std::runtime_error(std::string(flag) + (allow_zero ? " must be >= 0" : " must be > 0"));
    }
    if (v > 1048576.0) {
        throw std::runtime_error(std::string(flag) + " exceeds maximum allowed GiB (1048576)");
    }
    gib_out = v;
    if (v == 0.0) {
        return 0ull;
    }
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    const double bytes_d = std::floor(v * kGiB + 0.5);
    if (!std::isfinite(bytes_d) || bytes_d < 1.0) {
        throw std::runtime_error(std::string(flag) + " rounds to 0 bytes (value too small): " + s);
    }
    return static_cast<uint64_t>(bytes_d);
}

bool query_model_meta_int(const llama_model * m, const std::string & key, int32_t & out) {
    char buf[128] = {};
    const int32_t n = llama_model_meta_val_str(m, key.c_str(), buf, sizeof(buf));
    if (n <= 0) return false;
    try {
        out = parse_i32_strict(std::string(buf), key.c_str(), false);
        return true;
    } catch (...) {
        return false;
    }
}

bool query_model_meta_float(const llama_model * m, const std::string & key, float & out) {
    char buf[128] = {};
    const int32_t n = llama_model_meta_val_str(m, key.c_str(), buf, sizeof(buf));
    if (n <= 0) return false;
    char * endp = nullptr;
    const double dv = std::strtod(buf, &endp);
    if (!endp || *endp != '\0' || !std::isfinite(dv) || dv <= 0.0) return false;
    const float fv = static_cast<float>(dv);
    if (!std::isfinite(fv) || fv <= 0.0f) return false;
    out = fv;
    return true;
}

bool parse_bool01_strict(const std::string & s, const char * flag) {
    if (s == "1") return true;
    if (s == "0") return false;
    throw std::runtime_error(std::string(flag) + " expects strictly 0 or 1 (got '" + s + "')");
}

// ---------------------------------------------------------------------------
// Zero-split `cb_eval` state: verifies real `attn_inp_k_idxs` & `attn_inp_v_idxs`
// on EVERY batch and cross-checks `attn_inp_kq_mask` on designated audit batches.
// ALWAYS returns `false` -> ZERO extra graph splits in `ggml_backend_sched_compute_splits`.
// ---------------------------------------------------------------------------

struct MiniEvalCallbackState {
    bool active = false;
    bool failed = false;
    std::string error_msg;

    int32_t cur_seq_id = 0;
    uint32_t cur_n_tokens = 0u;
    bool verify_mask_this_batch = false;
    const x15_mini::KvSlotTracker * tracker = nullptr;
    const std::vector<int32_t> * batch_positions = nullptr;
    const std::vector<int64_t> * predicted_idxs = nullptr;

    bool k_idxs_verified = false;
    bool v_idxs_verified = false;
    bool mask_verified = false;
    std::vector<int64_t> got_k_idxs;
    std::vector<int64_t> got_v_idxs;
    std::vector<uint16_t> mask_scratch;

    x15_mini::KvTensorTable tensors;

    uint64_t ask_calls_total = 0ull;
    uint64_t slot_batches_verified = 0ull;
    uint64_t mask_batches_verified = 0ull;

    // Stage 2 text-fetch per-batch mask rewrite state (inactive in Stage 1 / `--fetch none`)
    bool stage2_fetch_active = false;
    bool s2_do_full_mask_readback = false;
    uint32_t s2_fetch_slots = 0u;
    uint32_t s2_n_prefix_pages = 0u;
    const std::vector<std::vector<uint32_t>> * s2_row_slots = nullptr;
    const std::vector<std::vector<uint32_t>> * s2_row_pages = nullptr;
    const std::vector<int32_t> * s2_resident_slot_to_page = nullptr;
    const std::vector<int> * s2_always_pages = nullptr;
    uint8_t * s2_visible_bits_dst = nullptr;
    size_t s2_visible_row_bytes = 0u;
    bool s2_visible_extracted = false;
    void * s2_last_mask_ptr = nullptr;
    bool s2_did_modify = false;
    x15_mini::Stage2MaskProbePoint s2_first_mod;
    x15_mini::Stage2MaskProbePoint s2_last_mod;
    std::vector<uint16_t> s2_readback_buf;
    uint64_t s2_mask_rewrites_count = 0ull;
    uint64_t s2_mask_readback_checks = 0ull;
    uint64_t s2_repeat_layer_probe_hits = 0ull;
    uint64_t s2_split_reuploads_reapplied = 0ull;

    // Stage 3 unified-pool read-only mask check & optional Q-capture state (inactive in Stage 1/2)
    bool stage3_pool_active = false;
    bool s3_q_capture_active = false;
    uint32_t s3_active_pool_slots = 0u;
    void * s3_last_verified_mask_ptr = nullptr;
    x15_mini::PoolQCaptureState * s3_q_cap = nullptr;
    double s3_q_read_seconds = 0.0;
    double s3_mask_audit_seconds = 0.0;
    uint64_t s3_mask_checks_count = 0ull;
    uint64_t s3_mask_split_rechecks_count = 0ull;

    // Optional observer pointer to active `GpuBatchWriter` (checked before every `llama_decode`;
    // intentionally NOT cleared by `begin_batch` / `end_batch`).
    const x15_copy::GpuBatchWriter * copy_writer_check_ptr = nullptr;

    void begin_batch(
        int32_t seq_id,
        const std::vector<int32_t> & positions,
        const std::vector<int64_t> & pred_idxs,
        const x15_mini::KvSlotTracker & tr,
        bool check_mask
    ) {
        active = true;
        failed = false;
        error_msg.clear();
        stage2_fetch_active = false;
        stage3_pool_active = false;
        s3_q_capture_active = false;
        s3_q_cap = nullptr;
        cur_seq_id = seq_id;
        cur_n_tokens = static_cast<uint32_t>(positions.size());
        verify_mask_this_batch = check_mask;
        tracker = &tr;
        batch_positions = &positions;
        predicted_idxs = &pred_idxs;
        k_idxs_verified = false;
        v_idxs_verified = false;
        mask_verified = false;
        got_k_idxs.clear();
        got_v_idxs.clear();
    }

    void begin_stage2_batch(
        const std::vector<int32_t> & positions,
        const std::vector<int64_t> & pred_idxs,
        const x15_mini::KvSlotTracker & tr,
        uint32_t fetch_slots_n,
        uint32_t n_prefix_pages,
        const std::vector<std::vector<uint32_t>> & eff_row_slots,
        const std::vector<std::vector<uint32_t>> & eff_row_pages,
        const std::vector<int32_t> & resident_s2p,
        const std::vector<int> & always_p,
        bool do_full_rb,
        uint8_t * vis_bits_dst,
        size_t vis_rb
    ) {
        begin_batch(0, positions, pred_idxs, tr, /*check_mask=*/true);
        stage2_fetch_active = true;
        s2_do_full_mask_readback = do_full_rb;
        s2_fetch_slots = fetch_slots_n;
        s2_n_prefix_pages = n_prefix_pages;
        s2_row_slots = &eff_row_slots;
        s2_row_pages = &eff_row_pages;
        s2_resident_slot_to_page = &resident_s2p;
        s2_always_pages = &always_p;
        s2_visible_bits_dst = vis_bits_dst;
        s2_visible_row_bytes = vis_rb;
        s2_visible_extracted = false;
        s2_last_mask_ptr = nullptr;
        s2_did_modify = false;
        s2_first_mod = x15_mini::Stage2MaskProbePoint{};
        s2_last_mod = x15_mini::Stage2MaskProbePoint{};
    }

    void begin_stage3_pool_batch(
        const std::vector<int32_t> & positions,
        const std::vector<int64_t> & pred_idxs,
        const x15_mini::KvSlotTracker & tr,
        uint32_t active_pool_slots_n,
        bool check_mask,
        x15_mini::PoolQCaptureState * q_cap_ptr,
        int32_t logical_last_pos = -1
    ) {
        begin_batch(0, positions, pred_idxs, tr, check_mask);
        stage3_pool_active = true;
        s3_active_pool_slots = active_pool_slots_n;
        s3_last_verified_mask_ptr = nullptr;
        s3_q_capture_active = (q_cap_ptr != nullptr);
        s3_q_cap = q_cap_ptr;
        if (s3_q_cap != nullptr) {
            const int32_t eff_logical_last_pos =
                (logical_last_pos >= 0) ? logical_last_pos : (positions.empty() ? -1 : positions.back());
            s3_q_cap->begin_decode(cur_n_tokens, eff_logical_last_pos);
        }
    }

    void end_batch() noexcept {
        active = false;
        stage2_fetch_active = false;
        stage3_pool_active = false;
        s3_q_capture_active = false;
        s3_q_cap = nullptr;
        tracker = nullptr;
        batch_positions = nullptr;
        predicted_idxs = nullptr;
        s2_row_slots = nullptr;
        s2_row_pages = nullptr;
        s2_resident_slot_to_page = nullptr;
        s2_always_pages = nullptr;
        s2_visible_bits_dst = nullptr;
    }
};

// Decode one batch with strict per-batch real slot verification & optional mask cross-check.
bool decode_verified_batch(
    llama_context * ctx,
    int32_t seq_id,
    const std::vector<llama_token> & tokens,
    const std::vector<int32_t> & positions,
    const std::vector<int8_t> & logits_flags,
    bool verify_mask_this_batch,
    x15_mini::KvSlotTracker & tracker,
    MiniEvalCallbackState & cb_state,
    std::string & err
) {
    if (!x15_mini::check_copy_writer_flushed(cb_state.copy_writer_check_ptr, "DECODE", err)) {
        return false;
    }
    if (tokens.empty() || tokens.size() != positions.size() || tokens.size() != logits_flags.size()) {
        err = "decode_verified_batch: invalid batch vector lengths";
        return false;
    }
    const uint32_t n_u32 = static_cast<uint32_t>(tokens.size());
    const int32_t n = static_cast<int32_t>(n_u32);

    std::vector<int64_t> predicted_idxs;
    if (!tracker.predict_find_slot(n_u32, predicted_idxs, err)) {
        return false;
    }

    llama_batch b = llama_batch_init(n, 0, 1);
    b.n_tokens = n;
    for (int32_t j = 0; j < n; j++) {
        const size_t ju = static_cast<size_t>(j);
        b.token[j] = tokens[ju];
        b.pos[j] = static_cast<llama_pos>(positions[ju]);
        b.n_seq_id[j] = 1;
        b.seq_id[j][0] = static_cast<llama_seq_id>(seq_id);
        b.logits[j] = logits_flags[ju];
    }

    cb_state.begin_batch(seq_id, positions, predicted_idxs, tracker, verify_mask_this_batch);
    const int rc = llama_decode(ctx, b);
    cb_state.end_batch();
    llama_batch_free(b);

    if (cb_state.failed) {
        err = "cb_eval verification failed (seq_id=" + std::to_string(seq_id) +
              " first_pos=" + std::to_string(positions.front()) + "): " + cb_state.error_msg;
        return false;
    }
    if (rc != 0) {
        err = "llama_decode returned rc=" + std::to_string(rc) +
              " (seq_id=" + std::to_string(seq_id) + " first_pos=" + std::to_string(positions.front()) + ")";
        return false;
    }
    if (!cb_state.k_idxs_verified || !cb_state.v_idxs_verified) {
        err = "SLOT_VERIFY_MISSING: llama_decode succeeded without observing attn_inp_k_idxs/v_idxs "
              "(k_ok=" + std::to_string(cb_state.k_idxs_verified ? 1 : 0) +
              ", v_ok=" + std::to_string(cb_state.v_idxs_verified ? 1 : 0) + ")";
        return false;
    }
    if (verify_mask_this_batch && !cb_state.mask_verified) {
        err = "MASK_VERIFY_MISSING: scheduled attn_inp_kq_mask cross-check did not execute";
        return false;
    }
    if (!cb_state.tensors.is_complete()) {
        err = "KV_TENSOR_DISCOVERY_INCOMPLETE: found K=" +
              std::to_string(cb_state.tensors.discovered_k_count) + " V=" +
              std::to_string(cb_state.tensors.discovered_v_count) + " expected=" +
              std::to_string(cb_state.tensors.expected_layers.size());
        return false;
    }
    if (!tracker.verify_and_commit_batch(seq_id, positions, predicted_idxs, cb_state.got_k_idxs, err)) {
        return false;
    }
    cb_state.slot_batches_verified++;
    if (verify_mask_this_batch) {
        cb_state.mask_batches_verified++;
    }
    return true;
}

// Stage 2 probe batch decode with per-row fetch-zone mask rewrite, scheduled full readback,
// and optional direct-from-mask `visible_l*.bits` extraction (0 extra graph splits).
bool decode_stage2_fetch_batch(
    llama_context * ctx,
    const std::vector<llama_token> & tokens,
    const std::vector<int32_t> & positions,
    const std::vector<int8_t> & logits_flags,
    uint32_t fetch_slots,
    uint32_t n_prefix_pages,
    const std::vector<std::vector<uint32_t>> & eff_row_slots,
    const std::vector<std::vector<uint32_t>> & eff_row_pages,
    const std::vector<int32_t> & resident_slot_to_page,
    const std::vector<int> & always_pages,
    bool do_full_mask_readback,
    uint8_t * visible_bits_dst,
    size_t visible_row_bytes,
    x15_mini::KvSlotTracker & tracker,
    MiniEvalCallbackState & cb_state,
    std::string & err
) {
    if (!x15_mini::check_copy_writer_flushed(cb_state.copy_writer_check_ptr, "DECODE", err)) {
        return false;
    }
    if (tokens.empty() || tokens.size() != positions.size() || tokens.size() != logits_flags.size()) {
        err = "decode_stage2_fetch_batch: invalid batch vector lengths";
        return false;
    }
    const uint32_t n_u32 = static_cast<uint32_t>(tokens.size());
    const int32_t n = static_cast<int32_t>(n_u32);

    std::vector<int64_t> predicted_idxs;
    if (!tracker.predict_find_slot(n_u32, predicted_idxs, err)) {
        return false;
    }

    llama_batch b = llama_batch_init(n, 0, 1);
    b.n_tokens = n;
    for (int32_t j = 0; j < n; j++) {
        const size_t ju = static_cast<size_t>(j);
        b.token[j] = tokens[ju];
        b.pos[j] = static_cast<llama_pos>(positions[ju]);
        b.n_seq_id[j] = 1;
        b.seq_id[j][0] = static_cast<llama_seq_id>(0);
        b.logits[j] = logits_flags[ju];
    }

    cb_state.begin_stage2_batch(
        positions, predicted_idxs, tracker,
        fetch_slots, n_prefix_pages,
        eff_row_slots, eff_row_pages, resident_slot_to_page, always_pages,
        do_full_mask_readback, visible_bits_dst, visible_row_bytes);
    const int rc = llama_decode(ctx, b);
    cb_state.end_batch();
    llama_batch_free(b);

    if (cb_state.failed) {
        err = "Stage 2 cb_eval failed (first_pos=" + std::to_string(positions.front()) + "): " + cb_state.error_msg;
        return false;
    }
    if (rc != 0) {
        err = "Stage 2 llama_decode returned rc=" + std::to_string(rc) +
              " (first_pos=" + std::to_string(positions.front()) + ")";
        return false;
    }
    if (!cb_state.k_idxs_verified || !cb_state.v_idxs_verified) {
        err = "Stage 2 SLOT_VERIFY_MISSING: attn_inp_k_idxs/v_idxs not observed";
        return false;
    }
    if (!cb_state.mask_verified) {
        err = "Stage 2 MASK_REWRITE_MISSING: GGML_OP_FLASH_ATTN_EXT mask hook did not execute";
        return false;
    }
    if (visible_bits_dst != nullptr && !cb_state.s2_visible_extracted) {
        err = "Stage 2 VISIBLE_DUMP_MISSING: visible bits were not extracted from mask";
        return false;
    }
    if (!tracker.verify_and_commit_batch(0, positions, predicted_idxs, cb_state.got_k_idxs, err)) {
        return false;
    }
    cb_state.slot_batches_verified++;
    cb_state.mask_batches_verified++;
    return true;
}

// Stage 3 unified-pool batch decode: NEVER rewrites the mask (read-only audit on scheduled steps)
// and optionally captures per-layer post-RoPE/QK-Norm/Hadamard F32 Q via `cb_eval`.
bool decode_stage3_pool_batch(
    llama_context * ctx,
    const std::vector<llama_token> & tokens,
    const std::vector<int32_t> & positions,
    const std::vector<int8_t> & logits_flags,
    uint32_t active_pool_slots,
    bool verify_mask_this_batch,
    x15_mini::PoolQCaptureState * q_cap,
    x15_mini::KvSlotTracker & tracker,
    MiniEvalCallbackState & cb_state,
    std::string & err,
    int32_t logical_last_pos = -1
) {
    if (!x15_mini::check_copy_writer_flushed(cb_state.copy_writer_check_ptr, "DECODE", err)) {
        return false;
    }
    if (tokens.empty() || tokens.size() != positions.size() || tokens.size() != logits_flags.size()) {
        err = "decode_stage3_pool_batch: invalid batch vector lengths";
        return false;
    }
    const uint32_t n_u32 = static_cast<uint32_t>(tokens.size());
    const int32_t n = static_cast<int32_t>(n_u32);

    std::vector<int64_t> predicted_idxs;
    if (!tracker.predict_find_slot(n_u32, predicted_idxs, err)) {
        return false;
    }

    llama_batch b = llama_batch_init(n, 0, 1);
    b.n_tokens = n;
    for (int32_t j = 0; j < n; j++) {
        const size_t ju = static_cast<size_t>(j);
        b.token[j] = tokens[ju];
        b.pos[j] = static_cast<llama_pos>(positions[ju]);
        b.n_seq_id[j] = 1;
        b.seq_id[j][0] = static_cast<llama_seq_id>(0);
        b.logits[j] = logits_flags[ju];
    }

    cb_state.begin_stage3_pool_batch(
        positions, predicted_idxs, tracker, active_pool_slots, verify_mask_this_batch, q_cap, logical_last_pos);
    const int rc = llama_decode(ctx, b);
    cb_state.end_batch();
    llama_batch_free(b);

    if (cb_state.failed) {
        err = "Stage 3 cb_eval failed (first_pos=" + std::to_string(positions.front()) + "): " + cb_state.error_msg;
        return false;
    }
    if (rc != 0) {
        err = "Stage 3 llama_decode returned rc=" + std::to_string(rc) +
              " (first_pos=" + std::to_string(positions.front()) + ")";
        return false;
    }
    if (!cb_state.k_idxs_verified || !cb_state.v_idxs_verified) {
        err = "Stage 3 SLOT_VERIFY_MISSING: attn_inp_k_idxs/v_idxs not observed";
        return false;
    }
    if (verify_mask_this_batch && !cb_state.mask_verified) {
        err = "Stage 3 MASK_AUDIT_MISSING: scheduled read-only pool mask check did not execute";
        return false;
    }
    if (q_cap != nullptr && !q_cap->verify_all_layers_captured(err)) {
        return false;
    }
    if (!tracker.verify_and_commit_batch(0, positions, predicted_idxs, cb_state.got_k_idxs, err)) {
        return false;
    }
    cb_state.slot_batches_verified++;
    if (verify_mask_this_batch) {
        cb_state.mask_batches_verified++;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Synthetic self-test suite (`--self-test`, no model or DLL required)
// ---------------------------------------------------------------------------

bool run_self_tests() {
    std::string err;
    if (!fps::FastPageSearch::cpu_supports_avx512_vnni()) {
        std::cout << "selftest_note this CPU has no AVX-512 VNNI: the checks of the attention search are left out\n";
    }

    // 1. KvSlotTracker: fetch reservation, scattered reuse, 2-run split page, mask cross-check,
    //    48-GDN seq_rm safety guard, 1-slot mismatch fail-closed.
    if (!x15_mini::run_kv_slot_tracker_self_tests(err)) {
        std::cerr << "SELF_TEST_FAIL [1: KvSlotTracker]: " << err << "\n";
        return false;
    }
    std::cout << "selftest_pass 1/6 kv_slot_tracker\n";

    // 2. ShelfRam: flat storage, readback, 1-byte tamper fail-closed, deterministic ascending SHA-256.
    if (!x15_mini::run_shelf_ram_self_tests(err)) {
        std::cerr << "SELF_TEST_FAIL [2: ShelfRam]: " << err << "\n";
        return false;
    }
    {
        x15_mini::ShelfRam sa, sb;
        if (!sa.init(2u, 64u, 576u, 576u, 2u, err) || !sb.init(2u, 64u, 576u, 576u, 2u, err)) {
            std::cerr << "SELF_TEST_FAIL [2b: ShelfRam SHA init]: " << err << "\n";
            return false;
        }
        std::vector<uint8_t> pa(sa.page_bytes(), 0x11u), pb(sa.page_bytes(), 0x22u);
        if (!sa.store_page(9u, pb.data(), pb.size(), err) || !sa.store_page(4u, pa.data(), pa.size(), err) ||
            !sb.store_page(4u, pa.data(), pa.size(), err) || !sb.store_page(9u, pb.data(), pb.size(), err)) {
            std::cerr << "SELF_TEST_FAIL [2b: ShelfRam store]: " << err << "\n";
            return false;
        }
        std::string sha_a, sha_b;
        if (!compute_shelf_ordered_sha256(sa, sha_a, err) || !compute_shelf_ordered_sha256(sb, sha_b, err) ||
            sha_a.size() != 64u || sha_a != sha_b) {
            std::cerr << "SELF_TEST_FAIL [2b: ShelfRam ordered SHA-256 mismatch]\n";
            return false;
        }
        // Empty shelf SHA-256 must match SHA-256("")
        x15_mini::ShelfRam sempty;
        std::string sha_empty;
        if (!sempty.init(2u, 64u, 576u, 576u, 0u, err) ||
            !compute_shelf_ordered_sha256(sempty, sha_empty, err) ||
            sha_empty != "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855") {
            std::cerr << "SELF_TEST_FAIL [2b: empty shelf SHA-256 mismatch]\n";
            return false;
        }
        // PoolShelf RAM-bound ordered SHA-256 parity + GiB parser checks
        x15_mini::PoolShelf ps_ram;
        ps_ram.bind_ram(sa);
        std::string sha_ps;
        if (!compute_shelf_ordered_sha256(ps_ram, sha_ps, err) || sha_ps != sha_a) {
            std::cerr << "SELF_TEST_FAIL [2c: PoolShelf RAM SHA-256 mismatch]\n";
            return false;
        }
        double g_val = -1.0;
        if (parse_gib_to_bytes_strict("0", "--shelf-ram-limit-gib", true, g_val) != 0ull || g_val != 0.0 ||
            parse_gib_to_bytes_strict("0.5", "--shelf-ram-limit-gib", true, g_val) != 536870912ull ||
            parse_gib_to_bytes_strict("20", "--shelf-max-write-gib", false, g_val) !=
                x15_mini::ShelfTieredConfig::kDefaultMaxWriteBytes) {
            std::cerr << "SELF_TEST_FAIL [2c: parse_gib_to_bytes_strict valid mismatch]\n";
            return false;
        }
        bool threw_zero = false;
        try {
            (void)parse_gib_to_bytes_strict("0", "--shelf-max-write-gib", false, g_val);
        } catch (const std::exception &) {
            threw_zero = true;
        }
        bool threw_neg = false;
        try {
            (void)parse_gib_to_bytes_strict("-1", "--shelf-ram-limit-gib", true, g_val);
        } catch (const std::exception &) {
            threw_neg = true;
        }
        if (!threw_zero || !threw_neg) {
            std::cerr << "SELF_TEST_FAIL [2c: parse_gib_to_bytes_strict failed to reject bad input]\n";
            return false;
        }
    }
    std::cout << "selftest_pass 2/6 shelf_ram_and_sha256\n";

    // 3. Tensor name unwrapping & `cache_k_l<il>` / `cache_v_l<il>` parsing
    {
        if (x15_mini::unwrap_backend_tensor_name("ROCm0#attn_inp_k_idxs#0") != "attn_inp_k_idxs" ||
            x15_mini::unwrap_backend_tensor_name("attn_inp_k_idxs") != "attn_inp_k_idxs" ||
            x15_mini::unwrap_backend_tensor_name("CPU#cache_k_l63#1") != "cache_k_l63") {
            std::cerr << "SELF_TEST_FAIL [3: unwrap_backend_tensor_name]\n";
            return false;
        }
        bool is_k = false;
        int32_t il = -1;
        if (!x15_mini::parse_kv_cache_tensor_name("cache_k_l3", is_k, il) || !is_k || il != 3 ||
            !x15_mini::parse_kv_cache_tensor_name("cache_v_l63", is_k, il) || is_k || il != 63 ||
            x15_mini::parse_kv_cache_tensor_name("cache_x_l3", is_k, il) ||
            x15_mini::parse_kv_cache_tensor_name("cache_k_l", is_k, il) ||
            x15_mini::parse_kv_cache_tensor_name("cache_k_l3a", is_k, il)) {
            std::cerr << "SELF_TEST_FAIL [3: parse_kv_cache_tensor_name]\n";
            return false;
        }
        // Stage 3 Fix #5: reject `#` temporary backend copy KV cache tensors & verify KV backend device
        if (x15_mini::classify_kv_cache_root_name("cache_k_l3", is_k, il) != 1 || !is_k || il != 3 ||
            x15_mini::classify_kv_cache_root_name("cache_v_l63", is_k, il) != 1 || is_k || il != 63 ||
            x15_mini::classify_kv_cache_root_name("ROCm0#cache_k_l3#0", is_k, il) != -1 ||
            x15_mini::classify_kv_cache_root_name("CPU#cache_v_l63#1", is_k, il) != -1 ||
            x15_mini::classify_kv_cache_root_name("ROCm0#attn_inp_k_idxs#0", is_k, il) != 0 ||
            x15_mini::classify_kv_cache_root_name("CUDA0#cache_k_l3#0", is_k, il) != -1 ||
            x15_mini::unwrap_backend_tensor_name("CUDA0#attn_inp_k_idxs#0") != "attn_inp_k_idxs" ||
            x15_mini::classify_kv_cache_root_name("ffn_out-3", is_k, il) != 0) {
            std::cerr << "SELF_TEST_FAIL [3b: classify_kv_cache_root_name '#' rejection]\n";
            return false;
        }
        std::string derr;
        if (!x15_mini::validate_kv_buffer_device(false, "ROCm0", "ROCm0", true, derr) ||
            !x15_mini::validate_kv_buffer_device(true, "CPU", "CPU", false, derr) ||
            !x15_mini::validate_kv_buffer_device(true, nullptr, "CPU", false, derr) ||
            x15_mini::validate_kv_buffer_device(true, "ROCm0", "ROCm0", true, derr) ||
            x15_mini::validate_kv_buffer_device(false, "CPU", "ROCm0", true, derr) ||
            x15_mini::validate_kv_buffer_device(false, nullptr, "ROCm0", true, derr) ||
            x15_mini::validate_kv_buffer_device(false, "ROCm0", "CPU", false, derr) ||
            !x15_mini::validate_kv_buffer_device(false, "CUDA0", "CUDA0", true, derr) ||
            x15_mini::validate_kv_buffer_device(true, "CUDA0", "CUDA0", true, derr) ||
            x15_mini::validate_kv_buffer_device(false, "CPU", "CUDA0", true, derr)) {
            std::cerr << "SELF_TEST_FAIL [3c: validate_kv_buffer_device]\n";
            return false;
        }
    }
    std::cout << "selftest_pass 3/6 tensor_name_parsing_and_device_guard\n";

    // 4. Scaffold file parser (Format A `always\t...`, Format B plain list, `-`, invalid fail-closed)
    //    and Method 2 graduation schedule parity (`compute_stream_graduation_schedule`).
    {
        std::vector<uint8_t> mask;
        std::vector<uint32_t> far_pages;
        {
            std::istringstream in("# X7-PAGE-SCHEDULE-v2\nalways\t0-1,4,9\n");
            if (!parse_stream_scaffold_stream(in, 16u, "st_a", mask, far_pages, err) ||
                mask[0] != 0u || mask[1] != 0u || mask[4] != 1u || mask[9] != 1u || mask[5] != 0u ||
                far_pages != (std::vector<uint32_t>{4u, 9u})) {
                std::cerr << "SELF_TEST_FAIL [4: Format A scaffold]: " << err << "\n";
                return false;
            }
        }
        {
            std::istringstream in("4,9\n");
            if (!parse_stream_scaffold_stream(in, 16u, "st_b", mask, far_pages, err) ||
                far_pages != (std::vector<uint32_t>{4u, 9u})) {
                std::cerr << "SELF_TEST_FAIL [4: Format B plain scaffold]: " << err << "\n";
                return false;
            }
        }
        {
            std::istringstream in("always\t-\n");
            if (!parse_stream_scaffold_stream(in, 16u, "st_empty", mask, far_pages, err) || !far_pages.empty()) {
                std::cerr << "SELF_TEST_FAIL [4: empty scaffold]: " << err << "\n";
                return false;
            }
        }
        const char * bad_scaffolds[] = {
            "",
            "always\t0-1,4\nrow\t0\t5\n",
            "always\t0-1,16\n",
            "4,4\n",
            "9-4\n",
            "abc\n",
        };
        for (const char * bs : bad_scaffolds) {
            std::istringstream bin(bs);
            std::string berr;
            if (parse_stream_scaffold_stream(bin, 16u, "st_bad", mask, far_pages, berr)) {
                std::cerr << "SELF_TEST_FAIL [4: accepted invalid scaffold]: " << bs << "\n";
                return false;
            }
        }
        // Test 2 graduation parity: prefix=1024, chunk=256, window=4 -> steps (0,4), (4,8), (8,12)
        const auto steps = compute_stream_graduation_schedule(1024u, 256u, 4u, 64u);
        if (steps.size() != 3u ||
            steps[0] != std::make_pair(0u, 4u) ||
            steps[1] != std::make_pair(4u, 8u) ||
            steps[2] != std::make_pair(8u, 12u)) {
            std::cerr << "SELF_TEST_FAIL [4: graduation schedule mismatch]\n";
            return false;
        }
        // Default scaffold parity: pages 18, 51, 84
        if (is_scaffold_page(0u) || is_scaffold_page(1u) || is_scaffold_page(17u) ||
            !is_scaffold_page(18u) || is_scaffold_page(19u) || !is_scaffold_page(51u) || !is_scaffold_page(84u)) {
            std::cerr << "SELF_TEST_FAIL [4: default scaffold rule mismatch]\n";
            return false;
        }
    }
    std::cout << "selftest_pass 4/6 scaffold_and_graduation\n";

    // 5. NLL/entropy/top1/margin scoring (exact dyadic logits, no decimal rounding trap) + NaN fail-closed
    {
        const float logits[4] = {0.0f, 0.0f, 0.0f, 0.0f};  // uniform over 4 -> NLL = ln(4), entropy = ln(4), margin = 0
        double nll = 0.0, ent = 0.0, mrg = 0.0;
        int top1 = -1, argmax = -1;
        if (!compute_token_nll_from_logits(logits, 4, 0, nll, ent, top1, mrg, err, &argmax)) {
            std::cerr << "SELF_TEST_FAIL [5: uniform NLL]: " << err << "\n";
            return false;
        }
        const double ln4 = std::log(4.0);
        if (std::fabs(nll - ln4) > 1e-12 || std::fabs(ent - ln4) > 1e-12 || top1 != 1 || mrg != 0.0 || argmax != 0) {
            std::cerr << "SELF_TEST_FAIL [5: uniform NLL values mismatch]\n";
            return false;
        }
        const float peaked[4] = {-2.0f, 3.0f, 1.0f, -1.0f};  // mx=3.0 (id=1), mx2=1.0 -> margin=2.0 exact
        if (!compute_token_nll_from_logits(peaked, 4, 2, nll, ent, top1, mrg, err, &argmax) ||
            top1 != 0 || argmax != 1 || mrg != 2.0) {
            std::cerr << "SELF_TEST_FAIL [5: peaked NLL values mismatch]\n";
            return false;
        }
        const float bad_nan[4] = {0.0f, std::numeric_limits<float>::quiet_NaN(), 0.0f, 0.0f};
        std::string nerr;
        if (compute_token_nll_from_logits(bad_nan, 4, 0, nll, ent, top1, mrg, nerr, &argmax)) {
            std::cerr << "SELF_TEST_FAIL [5: accepted NaN logits]\n";
            return false;
        }
    }
    std::cout << "selftest_pass 5/6 nll_scoring\n";

    // 6. Multi-chunk streaming simulation (Test 2 geometry: prefix=1024, chunk=256, window=4, scaffold={4,9},
    //    F=16 fetch slots -> kv_size=2048) verifying full slot tracker + shelf eviction + seq_rm invariants!
    {
        x15_mini::KvSlotTracker tr;
        if (!tr.init(/*kv_size=*/2048u, /*reserved_fetch_slots=*/1024u, err)) {
            std::cerr << "SELF_TEST_FAIL [6: sim tracker init]: " << err << "\n";
            return false;
        }
        // Reserve 16*64 = 1024 fetch slots on seq_id = 1
        for (int32_t off = 0; off < 1024; off += 128) {
            std::vector<int32_t> pos(128);
            for (int32_t j = 0; j < 128; j++) pos[static_cast<size_t>(j)] = off + j;
            std::vector<int64_t> pred;
            if (!tr.predict_find_slot(128u, pred, err) ||
                !tr.verify_and_commit_batch(1, pos, pred, pred, err)) {
                std::cerr << "SELF_TEST_FAIL [6: sim reserve]: " << err << "\n";
                return false;
            }
        }
        std::vector<uint8_t> scaf(16u, static_cast<uint8_t>(0));
        scaf[4] = 1u;
        scaf[9] = 1u;
        uint32_t cur_far = 0u;
        std::vector<uint32_t> evicted;
        for (size_t c0 = 0; c0 < 1024u; c0 += 256u) {
            const size_t c1 = c0 + 256u;
            for (size_t off = c0; off < c1; off += 128u) {
                std::vector<int32_t> pos(128);
                for (int32_t j = 0; j < 128; j++) pos[static_cast<size_t>(j)] = static_cast<int32_t>(off) + j;
                std::vector<int64_t> pred;
                if (!tr.predict_find_slot(128u, pred, err) ||
                    !tr.verify_and_commit_batch(0, pos, pred, pred, err)) {
                    std::cerr << "SELF_TEST_FAIL [6: sim decode]: " << err << "\n";
                    return false;
                }
            }
            const uint32_t next_far = compute_stream_far_end_page(c1, 4u, 64u);
            std::vector<uint32_t> ev_now;
            for (uint32_t p = cur_far; p < next_far; p++) {
                if (p < kSinkPages || is_scaffold_page(p, &scaf)) continue;
                std::vector<x15_mini::SlotRun> runs;
                if (!tr.collect_page_slot_runs(p, 64u, runs, err)) {
                    std::cerr << "SELF_TEST_FAIL [6: sim collect runs]: " << err << "\n";
                    return false;
                }
                ev_now.push_back(p);
                evicted.push_back(p);
            }
            cur_far = next_far;
            std::vector<x15_mini::PosRange> ranges;
            if (!x15_mini::KvSlotTracker::coalesce_pages_to_pos_ranges(ev_now, 64u, ranges, err)) {
                std::cerr << "SELF_TEST_FAIL [6: sim coalesce]: " << err << "\n";
                return false;
            }
            for (const auto & r : ranges) {
                uint32_t rm_n = 0u;
                if (!tr.apply_seq_rm(0, r.p0, r.p1, static_cast<int32_t>(c1 - 1u), rm_n, err) ||
                    rm_n != static_cast<uint32_t>(r.p1 - r.p0)) {
                    std::cerr << "SELF_TEST_FAIL [6: sim seq_rm]: " << err << "\n";
                    return false;
                }
            }
        }
        // Kept pages MUST be {0,1} (sink) + {4,9} (scaffold) + {12,13,14,15} (window) = 8 pages = 512 tokens
        // Evicted pages MUST be {2,3,5,6,7,8,10,11} = 8 pages
        const std::vector<uint32_t> exp_ev = {2u, 3u, 5u, 6u, 7u, 8u, 10u, 11u};
        if (evicted != exp_ev || tr.seq0_count() != 512u || tr.used() != 1024u + 512u) {
            std::cerr << "SELF_TEST_FAIL [6: sim final state mismatch]\n";
            return false;
        }
    }
    std::cout << "selftest_pass 6/6 streaming_eviction_simulation\n";
    if (!x15_mini::run_fetch_text_stage_self_tests(err)) {
        std::cerr << "SELF_TEST_FAIL [7: FetchTextStage]: " << err << "\n";
        return false;
    }
    std::cout << "selftest_pass 7/7 fetch_text_stage\n";
    if (!x15_mini::run_pool_stage_self_tests(err)) {
        std::cerr << "SELF_TEST_FAIL [8: PoolStage]: " << err << "\n";
        return false;
    }
    std::cout << "selftest_pass 8/8 pool_stage\n";
    if (!x15_mini::run_ask_stage_self_tests(err)) {
        std::cerr << "SELF_TEST_FAIL [9: AskStage]: " << err << "\n";
        return false;
    }
    std::cout << "selftest_pass 9/9 ask_stage\n";
    if (!x13_gen::run_gen_self_tests(err)) {
        std::cerr << "SELF_TEST_FAIL [10: X13GenLoop]: " << err << "\n";
        return false;
    }
    std::cout << "selftest_pass 10/10 x13_gen_loop\n";
    if (!x15_session::run_session_store_self_tests(err)) {
        std::cerr << "SELF_TEST_FAIL [11: SessionStore]: " << err << "\n";
        return false;
    }
    std::cout << "selftest_pass 11/11 session_store\n";

    // 12. e9: 2-stage search rerank callback & re-init parity,
    //     batched GPU copy 500-round CPU tensor parity + mid-error flush guarantee, and CLI rejections.
    {
        auto fill_valid_q4_0_bytes = [](uint8_t * dst, size_t nbytes, std::mt19937_64 & rng) {
            constexpr size_t kBlockBytes = 18u;
            const size_t nblk = nbytes / kBlockBytes;
            for (size_t b = 0u; b < nblk; ++b) {
                uint8_t * p = dst + b * kBlockBytes;
                // Finite positive IEEE-754 FP16 scales in [0x2800, 0x3700] (~0.03125 .. ~0.4375)
                const uint16_t d16 = static_cast<uint16_t>(0x2800u + static_cast<uint16_t>((rng() % 16ull) << 8));
                std::memcpy(p, &d16, sizeof(d16));
                for (size_t j = 2u; j < kBlockBytes; ++j) {
                    p[j] = static_cast<uint8_t>(rng() & 0xFFull);
                }
            }
        };

        // 12A: 4-layer, 12-page random Q4_0 shelf -> engine callback returns exact shelf K address,
        //             missing shelf page stops search fail-closed, rerank_pages=8 matches after 2nd init().
        {
            constexpr uint32_t kNL = 4u;
            constexpr uint32_t kNP = 12u;
            constexpr uint32_t kPT = 64u;
            constexpr int32_t kNH = 24;
            constexpr int32_t kNKV = 4;
            constexpr int32_t kDim = 256;
            constexpr uint32_t kRB = 576u;  // 4 * 256 / 32 * 18

            x15_mini::ShelfRam sr;
            if (!sr.init(kNL, kPT, kRB, kRB, kNP, err)) {
                std::cerr << "SELF_TEST_FAIL [12A: ShelfRam::init]: " << err << "\n";
                return false;
            }
            x15_mini::PoolShelf ps;
            ps.bind_ram(sr);
            std::mt19937_64 rng(2026122712ull);
            std::vector<uint8_t> pbuf(ps.page_bytes());
            for (uint32_t p = 0u; p < kNP; ++p) {
                fill_valid_q4_0_bytes(pbuf.data(), pbuf.size(), rng);
                if (!ps.store_page(p, pbuf.data(), pbuf.size(), err)) {
                    std::cerr << "SELF_TEST_FAIL [12A: store_page]: " << err << "\n";
                    return false;
                }
            }

            // Callback returns exact address of shelf K for every (layer, page) and nullptr for invalid/missing
            for (uint32_t L = 0u; L < kNL; ++L) {
                for (uint32_t p = 0u; p < kNP; ++p) {
                    const uint8_t * got = x15_mini::pool_shelf_page_k_source(&ps, static_cast<int>(L), static_cast<int>(p));
                    const uint8_t * exp = ps.page_ptr(p) + ps.layer_k_offset_in_page(L);
                    if (got == nullptr || got != exp) {
                        std::cerr << "SELF_TEST_FAIL [12A: page_k_source address mismatch]\n";
                        return false;
                    }
                }
            }
            x15_mini::PoolShelf unbound_ps;
            if (x15_mini::pool_shelf_page_k_source(&ps, 0, static_cast<int>(kNP)) != nullptr ||
                x15_mini::pool_shelf_page_k_source(&ps, static_cast<int>(kNL), 0) != nullptr ||
                x15_mini::pool_shelf_page_k_source(&ps, -1, 0) != nullptr ||
                x15_mini::pool_shelf_page_k_source(&ps, 0, -1) != nullptr ||
                x15_mini::pool_shelf_page_k_source(nullptr, 0, 0) != nullptr ||
                x15_mini::pool_shelf_page_k_source(&unbound_ps, 0, 0) != nullptr) {
                std::cerr << "SELF_TEST_FAIL [12A: page_k_source did not return nullptr on invalid/missing]\n";
                return false;
            }

            if (fps::FastPageSearch::cpu_supports_avx512_vnni()) {
                fps::Config fcfg;
                fcfg.n_layers = static_cast<int>(kNL);
                fcfg.n_head = kNH;
                fcfg.n_kv = kNKV;
                fcfg.dim = kDim;
                fcfg.scale = 0.0625f;
                fcfg.max_pages = 16;
                fcfg.n_threads = 2;
                fcfg.rerank_pages = 8;

                fps::FastPageSearch eng;
                if (!eng.init(fcfg, err) ||
                    !x15_mini::bind_fast_search_rerank_source(eng, ps, fcfg.rerank_pages, err)) {
                    std::cerr << "SELF_TEST_FAIL [12A: FastPageSearch init/bind #1]: " << err << "\n";
                    return false;
                }
                std::vector<float> km_row, km_head, km_layer;
                for (uint32_t p = 0u; p < kNP; ++p) {
                    if (!x15_mini::add_shelf_page_kmean_to_fast_search(
                            ps, p, kNKV, kDim, eng, km_row, km_head, km_layer, err)) {
                        std::cerr << "SELF_TEST_FAIL [12A: add_shelf_page_kmean #1]: " << err << "\n";
                        return false;
                    }
                }

                std::uniform_real_distribution<float> qdist(-1.0f, 1.0f);
                std::vector<float> q_all(static_cast<size_t>(kNL) * static_cast<size_t>(kNH) * static_cast<size_t>(kDim));
                for (float & v : q_all) v = qdist(rng);

                std::vector<uint8_t> ex12(kNP, static_cast<uint8_t>(0));
                ex12[0] = 1u;
                ex12[1] = 1u;
                const uint8_t * ex_ptrs12[kNL] = {ex12.data(), ex12.data(), ex12.data(), ex12.data()};
                constexpr int kTopM = 4;
                std::vector<int> top1(static_cast<size_t>(kNL) * static_cast<size_t>(kTopM), -1);
                std::vector<int> cnt1(kNL, 0);
                if (!eng.submit_f32_ptrs(q_all.data(), kTopM, ex_ptrs12, err) ||
                    !eng.wait(top1.data(), cnt1.data(), err)) {
                    std::cerr << "SELF_TEST_FAIL [12A: rerank search #1]: " << err << "\n";
                    return false;
                }
                for (uint32_t L = 0u; L < kNL; ++L) {
                    if (cnt1[L] != kTopM) {
                        std::cerr << "SELF_TEST_FAIL [12A: unexpected result count]\n";
                        return false;
                    }
                    for (int k = 0; k < kTopM; ++k) {
                        const int pid = top1[static_cast<size_t>(L) * static_cast<size_t>(kTopM) + static_cast<size_t>(k)];
                        if (pid < 2 || pid >= static_cast<int>(kNP)) {
                            std::cerr << "SELF_TEST_FAIL [12A: returned excluded/invalid page]\n";
                            return false;
                        }
                    }
                }

                // 2nd `init()` clears prior `set_page_k_source` -> must reject submit until re-bound,
                // then after re-binding and re-adding the 12 pages, produces bit-identical top results.
                if (!eng.init(fcfg, err)) {
                    std::cerr << "SELF_TEST_FAIL [12A: FastPageSearch init #2]: " << err << "\n";
                    return false;
                }
                std::string no_src_err;
                if (eng.submit_f32_ptrs(q_all.data(), kTopM, ex_ptrs12, no_src_err)) {
                    std::cerr << "SELF_TEST_FAIL [12A: 2nd init did not clear page_k_source]\n";
                    return false;
                }
                if (!x15_mini::bind_fast_search_rerank_source(eng, ps, fcfg.rerank_pages, err)) {
                    std::cerr << "SELF_TEST_FAIL [12A: re-bind after 2nd init]: " << err << "\n";
                    return false;
                }
                for (uint32_t p = 0u; p < kNP; ++p) {
                    if (!x15_mini::add_shelf_page_kmean_to_fast_search(
                            ps, p, kNKV, kDim, eng, km_row, km_head, km_layer, err)) {
                        std::cerr << "SELF_TEST_FAIL [12A: add_shelf_page_kmean #2]: " << err << "\n";
                        return false;
                    }
                }
                std::vector<int> top2(static_cast<size_t>(kNL) * static_cast<size_t>(kTopM), -1);
                std::vector<int> cnt2(kNL, 0);
                if (!eng.submit_f32_ptrs(q_all.data(), kTopM, ex_ptrs12, err) ||
                    !eng.wait(top2.data(), cnt2.data(), err) ||
                    top2 != top1 || cnt2 != cnt1) {
                    std::cerr << "SELF_TEST_FAIL [12A: rerank results differed after 2nd init]: " << err << "\n";
                    return false;
                }

                // Missing shelf page (index 12 present in index with dominant k_mean, absent from shelf)
                // MUST stop search fail-closed (never silently fall back to Stage 1).
                for (uint32_t L = 0u; L < kNL; ++L) {
                    std::vector<float> strong_km(static_cast<size_t>(kNKV) * static_cast<size_t>(kDim), 0.0f);
                    const int gq = kNH / kNKV;
                    for (int g = 0; g < kNKV; ++g) {
                        const float * q_ref =
                            q_all.data() + (static_cast<size_t>(L) * static_cast<size_t>(kNH) +
                                            static_cast<size_t>(g * gq)) * static_cast<size_t>(kDim);
                        for (int d = 0; d < kDim; ++d) {
                            strong_km[static_cast<size_t>(g) * static_cast<size_t>(kDim) + static_cast<size_t>(d)] =
                                q_ref[d] * 50.0f;
                        }
                    }
                    int got_idx = -1;
                    if (!eng.add_page(static_cast<int>(L), strong_km.data(), err, &got_idx) ||
                        got_idx != static_cast<int>(kNP)) {
                        std::cerr << "SELF_TEST_FAIL [12A: add missing-shelf page 12]: " << err << "\n";
                        return false;
                    }
                }
                std::vector<uint8_t> ex13(kNP + 1u, static_cast<uint8_t>(0));
                ex13[0] = 1u;
                ex13[1] = 1u;
                const uint8_t * ex_ptrs13[kNL] = {ex13.data(), ex13.data(), ex13.data(), ex13.data()};
                std::string miss_err;
                const bool miss_ok =
                    eng.submit_f32_ptrs(q_all.data(), kTopM, ex_ptrs13, miss_err) &&
                    eng.wait(top2.data(), cnt2.data(), miss_err);
                if (miss_ok || miss_err.find("nullptr") == std::string::npos) {
                    std::cerr << "SELF_TEST_FAIL [12A: missing shelf page did not fail closed]\n";
                    return false;
                }
            }
        }

        // 12B: 500 identical replacement rounds on real CPU ggml tensors comparing legacy sync vs
        //             `GpuBatchWriter` (0-byte K/V/record/count parity) + mid-batch failure flush & pending guards.
        {
            LlamaBackendGuard st_be_guard;
            ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_name("CPU");
            if (!cpu_dev) {
                std::cerr << "SELF_TEST_FAIL [12B: CPU backend device not found]\n";
                return false;
            }
            ggml_backend_buffer_type_t cpu_buft = ggml_backend_dev_buffer_type(cpu_dev);
            if (!cpu_buft) {
                std::cerr << "SELF_TEST_FAIL [12B: CPU buffer type not found]\n";
                return false;
            }

            constexpr uint32_t kNL = 4u;
            constexpr uint32_t kF = 8u;
            constexpr uint32_t kNP = 24u;
            constexpr uint32_t kPT = 64u;
            constexpr uint32_t kKvSize = kF * kPT;
            constexpr int64_t kNe0 = 1024;  // 4 * 256
            constexpr uint32_t kRB = 576u;
            const std::vector<int32_t> layers = {3, 7, 11, 15};

            struct CpuKvAlloc {
                struct ggml_context * gctx = nullptr;
                ggml_backend_buffer_t buf = nullptr;
                x15_mini::KvTensorTable tbl;
                ~CpuKvAlloc() {
                    if (buf) ggml_backend_buffer_free(buf);
                    if (gctx) ggml_free(gctx);
                }
                bool create(
                    const std::vector<int32_t> & ls,
                    ggml_backend_buffer_type_t buft,
                    std::string & cerr
                ) {
                    if (!tbl.init(ls, kKvSize, kNe0, kNe0, kRB, kRB, cerr)) return false;
                    struct ggml_init_params gp{};
                    gp.mem_size = ggml_tensor_overhead() * ls.size() * 4u + 4096u;
                    gp.mem_buffer = nullptr;
                    gp.no_alloc = true;
                    gctx = ggml_init(gp);
                    if (!gctx) {
                        cerr = "ggml_init failed";
                        return false;
                    }
                    std::vector<struct ggml_tensor *> ks(ls.size(), nullptr);
                    std::vector<struct ggml_tensor *> vs(ls.size(), nullptr);
                    for (size_t i = 0u; i < ls.size(); ++i) {
                        ks[i] = ggml_new_tensor_2d(gctx, GGML_TYPE_Q4_0, kNe0, static_cast<int64_t>(kKvSize));
                        vs[i] = ggml_new_tensor_2d(gctx, GGML_TYPE_Q4_0, kNe0, static_cast<int64_t>(kKvSize));
                        if (!ks[i] || !vs[i]) {
                            cerr = "ggml_new_tensor_2d failed";
                            return false;
                        }
                        std::snprintf(ks[i]->name, sizeof(ks[i]->name), "cache_k_l%d", ls[i]);
                        std::snprintf(vs[i]->name, sizeof(vs[i]->name), "cache_v_l%d", ls[i]);
                    }
                    buf = ggml_backend_alloc_ctx_tensors_from_buft(gctx, buft);
                    if (!buf) {
                        cerr = "ggml_backend_alloc_ctx_tensors_from_buft failed";
                        return false;
                    }
                    const std::vector<uint8_t> zeros(static_cast<size_t>(kKvSize) * static_cast<size_t>(kRB), 0u);
                    for (size_t i = 0u; i < ls.size(); ++i) {
                        ggml_backend_tensor_set(ks[i], zeros.data(), 0u, zeros.size());
                        ggml_backend_tensor_set(vs[i], zeros.data(), 0u, zeros.size());
                        if (!tbl.register_or_verify_tensor(ks[i], true, ls[i], cerr) ||
                            !tbl.register_or_verify_tensor(vs[i], false, ls[i], cerr)) {
                            return false;
                        }
                    }
                    return tbl.is_complete();
                }
            };

            CpuKvAlloc kv_sync, kv_batch;
            if (!kv_sync.create(layers, cpu_buft, err) || !kv_batch.create(layers, cpu_buft, err)) {
                std::cerr << "SELF_TEST_FAIL [12B: CpuKvAlloc]: " << err << "\n";
                return false;
            }
            ggml_backend_dev_t resolved_dev = nullptr;
            if (!x15_mini::resolve_kv_tensors_device(kv_batch.tbl, resolved_dev, err) ||
                resolved_dev != cpu_dev) {
                std::cerr << "SELF_TEST_FAIL [12B: resolve_kv_tensors_device]: " << err << "\n";
                return false;
            }

            x15_mini::ShelfRam sr;
            if (!sr.init(kNL, kPT, kRB, kRB, kNP, err)) {
                std::cerr << "SELF_TEST_FAIL [12B: ShelfRam::init]: " << err << "\n";
                return false;
            }
            x15_mini::PoolShelf ps;
            ps.bind_ram(sr);
            std::mt19937_64 rng(2026122799ull);
            std::vector<uint8_t> pbuf(ps.page_bytes());
            for (uint32_t p = 0u; p < kNP; ++p) {
                fill_valid_q4_0_bytes(pbuf.data(), pbuf.size(), rng);
                if (!ps.store_page(p, pbuf.data(), pbuf.size(), err)) {
                    std::cerr << "SELF_TEST_FAIL [12B: store_page]: " << err << "\n";
                    return false;
                }
            }

            x15_mini::PoolRuntimeState rt_sync, rt_batch;
            if (!rt_sync.init(kNL, kF, kNP, {}, err) || !rt_batch.init(kNL, kF, kNP, {}, err) ||
                !rt_sync.register_initial_pages(kF, err) || !rt_batch.register_initial_pages(kF, err)) {
                std::cerr << "SELF_TEST_FAIL [12B: PoolRuntimeState::init]: " << err << "\n";
                return false;
            }
            for (uint32_t p = 0u; p < kNP; ++p) {
                const bool pin = (p < 2u);
                if (!rt_sync.mark_page_graduated(p, pin, err) ||
                    !rt_batch.mark_page_graduated(p, pin, err)) {
                    std::cerr << "SELF_TEST_FAIL [12B: mark_page_graduated]: " << err << "\n";
                    return false;
                }
            }
            for (uint32_t L = 0u; L < kNL; ++L) {
                for (uint32_t s = 0u; s < kF; ++s) {
                    const uint8_t * pb = ps.page_ptr(s);
                    const uint8_t * kp = pb + ps.layer_k_offset_in_page(L);
                    const uint8_t * vp = pb + ps.layer_v_offset_in_page(L);
                    if (!x15_mini::load_layer_kv_ptrs_to_fetch_slot(
                            kv_sync.tbl, L, kp, vp, ps.k_page_bytes(), ps.v_page_bytes(), kPT, s, kF, err) ||
                        !x15_mini::load_layer_kv_ptrs_to_fetch_slot(
                            kv_batch.tbl, L, kp, vp, ps.k_page_bytes(), ps.v_page_bytes(), kPT, s, kF, err)) {
                        std::cerr << "SELF_TEST_FAIL [12B: initial slot fill]: " << err << "\n";
                        return false;
                    }
                }
            }

            {
                // Inner scope ensures `writer` is destroyed strictly BEFORE `kv_batch`/`st_be_guard`.
                x15_copy::GpuBatchWriter writer;
                if (!writer.init(resolved_dev, 256u * 1024u, err)) {
                    std::cerr << "SELF_TEST_FAIL [12B: GpuBatchWriter::init]: " << err << "\n";
                    return false;
                }
                rt_batch.copy_writer_check_ptr = &writer;
                auto zero_now = []() -> double { return 0.0; };

                std::vector<pool::Load> la_s, lb_s, la_b, lb_b, ltmp;
                for (int step = 0; step < 500; ++step) {
                    if (!rt_sync.planner.begin_step(++rt_sync.step_id, err) ||
                        !rt_batch.planner.begin_step(++rt_batch.step_id, err)) {
                        std::cerr << "SELF_TEST_FAIL [12B: begin_step]: " << err << "\n";
                        return false;
                    }
                    la_s.clear(); lb_s.clear(); la_b.clear(); lb_b.clear();

                    const int n_txt = 1 + static_cast<int>(rng() % 2ull);
                    std::vector<int> tpages;
                    for (int i = 0; i < n_txt; ++i) {
                        tpages.push_back(2 + static_cast<int>(rng() % (kNP - 2u)));
                    }
                    if (!rt_sync.planner.insert_all(tpages.data(), n_txt, false, la_s, err) ||
                        !rt_batch.planner.insert_all(tpages.data(), n_txt, false, la_b, err)) {
                        std::cerr << "SELF_TEST_FAIL [12B: insert_all]: " << err << "\n";
                        return false;
                    }
                    for (uint32_t L = 0u; L < kNL; ++L) {
                        const int n_at = 1 + static_cast<int>(rng() % 2ull);
                        std::vector<int> apages;
                        for (int i = 0; i < n_at; ++i) {
                            apages.push_back(2 + static_cast<int>(rng() % (kNP - 2u)));
                        }
                        ltmp.clear();
                        if (!rt_sync.planner.insert_layer(static_cast<int>(L), apages.data(), n_at, ltmp, err)) {
                            std::cerr << "SELF_TEST_FAIL [12B: sync insert_layer]: " << err << "\n";
                            return false;
                        }
                        lb_s.insert(lb_s.end(), ltmp.begin(), ltmp.end());
                        ltmp.clear();
                        if (!rt_batch.planner.insert_layer(static_cast<int>(L), apages.data(), n_at, ltmp, err)) {
                            std::cerr << "SELF_TEST_FAIL [12B: batch insert_layer]: " << err << "\n";
                            return false;
                        }
                        lb_b.insert(lb_b.end(), ltmp.begin(), ltmp.end());
                    }

                    double au_s = 0.0, au_b = 0.0;
                    const int64_t cur_pos = static_cast<int64_t>(kNP) * 64 + step + 1;
                    if (!rt_sync.apply_pool_loads_combined(
                            kv_sync.tbl, ps, la_s, -1, lb_s, cur_pos - 1, false, cur_pos,
                            false, false, "", zero_now, au_s, err, nullptr, nullptr) ||
                        !rt_batch.apply_pool_loads_combined(
                            kv_batch.tbl, ps, la_b, -1, lb_b, cur_pos - 1, false, cur_pos,
                            false, false, "", zero_now, au_b, err, nullptr, &writer)) {
                        std::cerr << "SELF_TEST_FAIL [12B: apply_pool_loads_combined step="
                                  << step << "]: " << err << "\n";
                        return false;
                    }
                    if (writer.has_pending()) {
                        std::cerr << "SELF_TEST_FAIL [12B: writer still pending after step=" << step << "]\n";
                        return false;
                    }
                    if (rt_sync.residency != rt_batch.residency ||
                        rt_sync.layer_loads_total != rt_batch.layer_loads_total ||
                        rt_sync.probe_loads_total != rt_batch.probe_loads_total ||
                        rt_sync.pool_load_bytes != rt_batch.pool_load_bytes ||
                        rt_sync.last_insert_pos != rt_batch.last_insert_pos ||
                        rt_sync.last_attn_source_pos != rt_batch.last_attn_source_pos ||
                        rt_sync.dirty_slot_flags != rt_batch.dirty_slot_flags) {
                        std::cerr << "SELF_TEST_FAIL [12B: runtime state mismatch at step=" << step << "]\n";
                        return false;
                    }
                    if ((step % 50) == 49) {
                        if (!rt_sync.run_kv_spot_check_round(kv_sync.tbl, ps, static_cast<uint64_t>(step), 8u, true, err) ||
                            !rt_batch.run_kv_spot_check_round(kv_batch.tbl, ps, static_cast<uint64_t>(step), 8u, true, err)) {
                            std::cerr << "SELF_TEST_FAIL [12B: spot check failed at step=" << step << "]: " << err << "\n";
                            return false;
                        }
                    }
                }

                // Full byte-for-byte readback across all 4 K + 4 V tensors
                const size_t t_bytes = static_cast<size_t>(kKvSize) * static_cast<size_t>(kRB);
                std::vector<uint8_t> rb_s(t_bytes), rb_b(t_bytes);
                for (uint32_t L = 0u; L < kNL; ++L) {
                    ggml_backend_tensor_get(kv_sync.tbl.cache_k[L], rb_s.data(), 0u, t_bytes);
                    ggml_backend_tensor_get(kv_batch.tbl.cache_k[L], rb_b.data(), 0u, t_bytes);
                    if (std::memcmp(rb_s.data(), rb_b.data(), t_bytes) != 0) {
                        std::cerr << "SELF_TEST_FAIL [12B: K tensor byte mismatch at layer=" << L << "]\n";
                        return false;
                    }
                    ggml_backend_tensor_get(kv_sync.tbl.cache_v[L], rb_s.data(), 0u, t_bytes);
                    ggml_backend_tensor_get(kv_batch.tbl.cache_v[L], rb_b.data(), 0u, t_bytes);
                    if (std::memcmp(rb_s.data(), rb_b.data(), t_bytes) != 0) {
                        std::cerr << "SELF_TEST_FAIL [12B: V tensor byte mismatch at layer=" << L << "]\n";
                        return false;
                    }
                }
                const auto wstats = writer.stats();
                if (rt_batch.probe_loads_total == 0ull ||
                    wstats.puts != 2ull * rt_batch.probe_loads_total ||
                    wstats.bytes != rt_batch.pool_load_bytes ||
                    wstats.flushes == 0ull) {
                    std::cerr << "SELF_TEST_FAIL [12B: GpuBatchWriter stats mismatch]\n";
                    return false;
                }

                // Rejected batch (1): duplicate destination `(layer, slot)` -> false & !has_pending()
                {
                    const int32_t cur_p = rt_batch.residency[2];
                    const std::vector<pool::Load> dup_a = {pool::Load{0, 2, cur_p}};
                    const std::vector<pool::Load> dup_b = {pool::Load{0, 2, cur_p}};
                    double au_d = 0.0;
                    std::string derr;
                    if (rt_batch.apply_pool_loads_combined(
                            kv_batch.tbl, ps, dup_a, -1, dup_b, 100, false, 200,
                            false, false, "", zero_now, au_d, derr, nullptr, &writer) ||
                        writer.has_pending() ||
                        derr.find("duplicate destination slot") == std::string::npos) {
                        std::cerr << "SELF_TEST_FAIL [12B: duplicate slot rejection/has_pending failed]\n";
                        return false;
                    }
                }

                // Rejected batch (2): mid-Phase-2 Q4_0 failure AFTER a prior transfer already called `put()`
                // MUST flush before returning false (`!has_pending()` and `flushes` increments).
                {
                    x15_mini::ShelfRam sr_bad;
                    if (!sr_bad.init(kNL, kPT, kRB, kRB, 12u, err)) {
                        std::cerr << "SELF_TEST_FAIL [12B: sr_bad init]: " << err << "\n";
                        return false;
                    }
                    x15_mini::PoolShelf ps_bad;
                    ps_bad.bind_ram(sr_bad);
                    for (uint32_t p = 0u; p < 10u; ++p) {
                        fill_valid_q4_0_bytes(pbuf.data(), pbuf.size(), rng);
                        if (p == 9u) {
                            // Inject FP16 NaN scale (`0x7E00`) into layer 0 K block 0
                            const uint16_t nan16 = 0x7E00u;
                            std::memcpy(pbuf.data() + ps_bad.layer_k_offset_in_page(0u), &nan16, 2u);
                        }
                        if (!ps_bad.store_page(p, pbuf.data(), pbuf.size(), err)) {
                            std::cerr << "SELF_TEST_FAIL [12B: sr_bad store]: " << err << "\n";
                            return false;
                        }
                    }
                    x15_mini::PoolRuntimeState rt_err;
                    if (!rt_err.init(kNL, kF, 12u, {}, err) ||
                        !rt_err.register_initial_pages(kF, err)) {
                        std::cerr << "SELF_TEST_FAIL [12B: rt_err init]: " << err << "\n";
                        return false;
                    }
                    for (uint32_t p = 0u; p < 10u; ++p) {
                        if (!rt_err.mark_page_graduated(p, p < 2u, err)) {
                            std::cerr << "SELF_TEST_FAIL [12B: rt_err mark_page_graduated]: " << err << "\n";
                            return false;
                        }
                    }
                    std::vector<pool::Load> err_loads;
                    const int two_p[2] = {9, 8};  // insert_layer processes index 1 (page 8, valid) then 0 (page 9, NaN)
                    if (!rt_err.planner.begin_step(++rt_err.step_id, err) ||
                        !rt_err.planner.insert_layer(0, two_p, 2, err_loads, err) ||
                        err_loads.size() != 2u || err_loads[0].page != 8 || err_loads[1].page != 9) {
                        std::cerr << "SELF_TEST_FAIL [12B: rt_err planner setup failed]: " << err << "\n";
                        return false;
                    }
                    const auto res_before = rt_err.residency;
                    const uint64_t fl_before = writer.stats().flushes;
                    double au_e = 0.0;
                    std::string eerr;
                    if (rt_err.apply_pool_loads(
                            kv_batch.tbl, ps_bad, err_loads, false, 1000, 999,
                            false, false, "", zero_now, au_e, eerr, nullptr, &writer) ||
                        writer.has_pending() ||
                        writer.stats().flushes <= fl_before ||
                        rt_err.residency != res_before) {
                        std::cerr << "SELF_TEST_FAIL [12B: mid-Phase-2 failure did not flush or mutated residency]\n";
                        return false;
                    }
                }

                // Pending guard: unflushed `put()` MUST block both spot-check GPU readback and decode guard
                {
                    const uint8_t * k0 = ps.page_ptr(0u) + ps.layer_k_offset_in_page(0u);
                    if (!writer.put(kv_batch.tbl.cache_k[0], 0u, k0, ps.k_page_bytes(), err) ||
                        !writer.has_pending()) {
                        std::cerr << "SELF_TEST_FAIL [12B: manual pending put failed]: " << err << "\n";
                        return false;
                    }
                    std::string perr;
                    if (rt_batch.verify_one_slot_against_shelf(kv_batch.tbl, ps, 0u, 0u, perr) ||
                        rt_batch.run_kv_spot_check_round(kv_batch.tbl, ps, 999ull, 4u, false, perr) ||
                        x15_mini::check_copy_writer_flushed(&writer, "DECODE", perr)) {
                        std::cerr << "SELF_TEST_FAIL [12B: pending writer was not blocked before readback/decode]\n";
                        return false;
                    }
                    if (!writer.flush(err) || writer.has_pending() ||
                        !rt_batch.verify_one_slot_against_shelf(kv_batch.tbl, ps, 0u, 0u, err)) {
                        std::cerr << "SELF_TEST_FAIL [12B: post-flush verification failed]: " << err << "\n";
                        return false;
                    }
                }
                rt_batch.copy_writer_check_ptr = nullptr;
            }
        }

        // 12C: Exhaustive CLI argument rejection & boundary acceptance checks
        {
            std::string cerr;
            // Valid baseline & boundary cases
            if (!x15_mini::validate_e9_cli_args("none", 0, false, 8, false, false, false, false, false, 64, false, cerr) ||
                !x15_mini::validate_e9_cli_args("text", 0, false, 8, false, false, false, false, false, 64, false, cerr) ||
                !x15_mini::validate_e9_cli_args("pool", 0, true, 8, false, true, true, false, true, 64, false, cerr) ||
                !x15_mini::validate_e9_cli_args("pool", 8, true, 8, true, false, false, false, false, 64, false, cerr) ||
                !x15_mini::validate_e9_cli_args("pool", 256, true, 8, true, false, false, true, true, 16, true, cerr) ||
                !x15_mini::validate_e9_cli_args("pool", 64, true, 16, true, false, false, true, true, 1024, true, cerr)) {
                std::cerr << "SELF_TEST_FAIL [12C: valid e9 args rejected]: " << cerr << "\n";
                return false;
            }
            // Reject: rerank out-of-range (-1, 1, 7, 257)
            for (int32_t bad_rp : {-1, 1, 7, 257}) {
                if (x15_mini::validate_e9_cli_args("pool", bad_rp, true, 8, true, false, false, false, false, 64, false, cerr)) {
                    std::cerr << "SELF_TEST_FAIL [12C: accepted bad rerank_pages=" << bad_rp << "]\n";
                    return false;
                }
            }
            // Reject: rerank > 0 when attention search unused anywhere
            if (x15_mini::validate_e9_cli_args("pool", 64, true, 8, false, false, false, false, false, 64, false, cerr)) {
                std::cerr << "SELF_TEST_FAIL [12C: accepted rerank_pages without attention search]\n";
                return false;
            }
            // Reject: rerank > 0 when rerank_pages < attn_m
            if (x15_mini::validate_e9_cli_args("pool", 8, true, 16, true, false, false, false, false, 64, false, cerr)) {
                std::cerr << "SELF_TEST_FAIL [12C: accepted rerank_pages < attn_m]\n";
                return false;
            }
            // Reject: rerank > 0 when shelf not all-in-RAM (--shelf-ssd-path or --shelf-ram-limit-gib)
            if (x15_mini::validate_e9_cli_args("pool", 64, true, 8, true, true, false, false, false, 64, false, cerr) ||
                x15_mini::validate_e9_cli_args("pool", 64, true, 8, true, false, true, false, false, 64, false, cerr)) {
                std::cerr << "SELF_TEST_FAIL [12C: accepted rerank_pages with SSD/ram-limit]\n";
                return false;
            }
            // Reject: --attn-rerank-pages / --copy-batch / --copy-batch-mib without --fetch pool
            for (const std::string fm : {std::string("none"), std::string("text")}) {
                if (x15_mini::validate_e9_cli_args(fm, 0, true, 8, false, false, false, false, false, 64, false, cerr) ||
                    x15_mini::validate_e9_cli_args(fm, 64, true, 8, true, false, false, false, false, 64, false, cerr) ||
                    x15_mini::validate_e9_cli_args(fm, 0, false, 8, false, false, false, false, true, 64, false, cerr) ||
                    x15_mini::validate_e9_cli_args(fm, 0, false, 8, false, false, false, true, true, 64, false, cerr) ||
                    x15_mini::validate_e9_cli_args(fm, 0, false, 8, false, false, false, true, true, 64, true, cerr)) {
                    std::cerr << "SELF_TEST_FAIL [12C: accepted e9 flag with --fetch " << fm << "]\n";
                    return false;
                }
            }
            // Reject: --copy-batch-mib without --copy-batch 1, or out of [16, 1024]
            if (x15_mini::validate_e9_cli_args("pool", 0, false, 8, false, false, false, false, false, 64, true, cerr) ||
                x15_mini::validate_e9_cli_args("pool", 0, false, 8, false, false, false, false, true, 64, true, cerr) ||
                x15_mini::validate_e9_cli_args("pool", 0, false, 8, false, false, false, true, true, 15, true, cerr) ||
                x15_mini::validate_e9_cli_args("pool", 0, false, 8, false, false, false, true, true, 1025, true, cerr)) {
                std::cerr << "SELF_TEST_FAIL [12C: accepted invalid copy-batch-mib]\n";
                return false;
            }
        }
    }
    std::cout << "selftest_pass 12/12 e9_rerank_and_copy_batch\n";

    // 13. e8:
    //     Squeeze formula, k_for_write, 2000-round refresh + question restore invariance,
    //     8-thread vs 1-thread 1000-round parity, spot-check fault catches, CLI & 11-col TSV,
    //     Delta=0 session save & resume parity, and 300-round GpuBatchWriter refresh parity.
    {
        auto fill_q4_0_e8 = [](uint8_t * dst, size_t nbytes, std::mt19937_64 & rng) {
            constexpr size_t kBlk = 18u;
            const size_t nb = nbytes / kBlk;
            for (size_t b = 0u; b < nb; ++b) {
                uint8_t * p = dst + b * kBlk;
                const uint16_t d16 = static_cast<uint16_t>(0x2800u + static_cast<uint16_t>((rng() % 16ull) << 8));
                std::memcpy(p, &d16, sizeof(d16));
                for (size_t j = 2u; j < kBlk; ++j) {
                    p[j] = static_cast<uint8_t>(rng() & 0xFFull);
                }
            }
        };

        // 13A: Formula invariants
        {
            x15_krot::Squeeze sq;
            sq.t1 = 131072LL;
            sq.t2 = 245760LL;
            sq.dmax = 528384LL;
            if (!sq.on() || sq.delta(sq.t1, 0LL) != 0LL) {
                std::cerr << "SELF_TEST_FAIL [13A: D=T1 must give delta=0]\n";
                return false;
            }
            const int64_t d_at_max = sq.delta(sq.dmax, 0LL);
            const int64_t app_max = sq.dmax - d_at_max;
            if (std::llabs(app_max - sq.t2) > 1LL) {
                std::cerr << "SELF_TEST_FAIL [13A: D=Dmax apparent distance mismatch]\n";
                return false;
            }
            int64_t prev_app = -1LL;
            for (int64_t d = 0LL; d <= sq.dmax; d += 64LL) {
                const int64_t del = sq.delta(d, 0LL);
                const int64_t app = d - del;
                if (app < prev_app) {
                    std::cerr << "SELF_TEST_FAIL [13A: apparent distance decreased at D=" << d << "]\n";
                    return false;
                }
                prev_app = app;
            }
            for (int64_t dm_off : {0LL, 131072LL, 245760LL}) {
                x15_krot::Squeeze sq_off{131072LL, 245760LL, dm_off};
                if (sq_off.on() || sq_off.s() != 1.0 ||
                    sq_off.delta(245760LL, 0LL) != 0LL || sq_off.delta(528384LL, 0LL) != 0LL) {
                    std::cerr << "SELF_TEST_FAIL [13A: Dmax<=T2 must produce delta=0]\n";
                    return false;
                }
            }
        }

        // 13B: `k_for_write` exact pointer on delta=0 & exact bytes on delta!=0
        {
            x15_mini::PosSqueeze ps;
            if (!ps.init(1024LL, 2048LL, 16384LL, 2u, 4u, 32u, 4u, 256u, 64u, 576u, false, 1, err)) {
                std::cerr << "SELF_TEST_FAIL [13B: PosSqueeze::init]: " << err << "\n";
                return false;
            }
            std::mt19937_64 rng(2026122701ull);
            std::vector<uint8_t> src(64u * 576u), scratch, ref(64u * 576u);
            fill_q4_0_e8(src.data(), src.size(), rng);

            ps.cur_pq = 1024LL;
            ps.active = true;
            int64_t d0 = -1LL;
            const uint8_t * p0 = ps.k_for_write(0u, 0u, 0u, src.data(), scratch, d0, err);
            if (p0 != src.data() || d0 != 0LL) {
                std::cerr << "SELF_TEST_FAIL [13B: delta=0 did not return original pointer]\n";
                return false;
            }

            ps.cur_pq = 8192LL;
            int64_t d1 = 0LL;
            const uint8_t * p1 = ps.k_for_write(0u, 0u, 0u, src.data(), scratch, d1, err);
            if (!p1 || p1 == src.data() || d1 <= 0LL) {
                std::cerr << "SELF_TEST_FAIL [13B: delta!=0 failed]\n";
                return false;
            }
            x15_krot::rotate_rows(src.data(), ref.data(), 64u, x15_krot::Turn(d1));
            if (std::memcmp(p1, ref.data(), ref.size()) != 0) {
                std::cerr << "SELF_TEST_FAIL [13B: rotated bytes differ from rotate_rows]\n";
                return false;
            }
        }

        // Lightweight mock FastPageSearch implementing `replace_page` for 13C & 13H
        struct FakeFastSearch {
            uint32_t nl = 0u;
            size_t lfloats = 0u;
            std::vector<std::vector<std::vector<float>>> pages;
            void init_mock(uint32_t n_layers_in, uint32_t n_pages_in, size_t layer_floats_in) {
                nl = n_layers_in;
                lfloats = layer_floats_in;
                pages.assign(nl, std::vector<std::vector<float>>(n_pages_in, std::vector<float>(lfloats, 0.0f)));
            }
            bool replace_page(int layer, int page_index, const float * k_mean, std::string & rerr) {
                if (layer < 0 || static_cast<uint32_t>(layer) >= nl ||
                    page_index < 0 || static_cast<size_t>(page_index) >= pages[static_cast<size_t>(layer)].size() ||
                    !k_mean) {
                    rerr = "FakeFastSearch::replace_page invalid args";
                    return false;
                }
                auto & dst = pages[static_cast<size_t>(layer)][static_cast<size_t>(page_index)];
                std::memcpy(dst.data(), k_mean, lfloats * sizeof(float));
                return true;
            }
        };

        // 13C: 2,000 randomized rounds on fake GPU + fake shelf (advancing Pq, replacements,
        //                question on/off toggle & restore invariance of GPU K, applied_delta, and index)
        {
            constexpr uint32_t kNL = 4u;
            constexpr uint32_t kF = 6u;
            constexpr uint32_t kNP = 24u;
            constexpr uint32_t kPT = 64u;
            constexpr uint32_t kRB = 576u;
            constexpr size_t kPB = static_cast<size_t>(kPT) * static_cast<size_t>(kRB);
            constexpr size_t kLF = 4u * 256u;

            x15_mini::ShelfRam sr;
            if (!sr.init(kNL, kPT, kRB, kRB, kNP, err)) {
                std::cerr << "SELF_TEST_FAIL [13C: ShelfRam::init]: " << err << "\n";
                return false;
            }
            x15_mini::PoolShelf shelf_c;
            shelf_c.bind_ram(sr);
            std::mt19937_64 rng(2026122703ull);
            std::vector<uint8_t> pbuf(shelf_c.page_bytes());
            for (uint32_t p = 0u; p < kNP; ++p) {
                fill_q4_0_e8(pbuf.data(), pbuf.size(), rng);
                if (!shelf_c.store_page(p, pbuf.data(), pbuf.size(), err)) {
                    std::cerr << "SELF_TEST_FAIL [13C: store_page]: " << err << "\n";
                    return false;
                }
            }

            x15_mini::PosSqueeze ps;
            if (!ps.init(1024LL, 2048LL, 16384LL, kNL, kF, kNP, 4u, 256u, kPT, kRB, true, 4, err)) {
                std::cerr << "SELF_TEST_FAIL [13C: PosSqueeze::init]: " << err << "\n";
                return false;
            }
            FakeFastSearch ffs;
            ffs.init_mock(kNL, kNP, kLF);
            std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
            std::vector<float> page_km(static_cast<size_t>(kNL) * kLF);
            for (uint32_t p = 0u; p < kNP; ++p) {
                for (float & v : page_km) v = fdist(rng);
                if (!ps.store_raw_kmean(p, page_km.data(), page_km.size(), err)) {
                    std::cerr << "SELF_TEST_FAIL [13C: store_raw_kmean]: " << err << "\n";
                    return false;
                }
                for (uint32_t L = 0u; L < kNL; ++L) {
                    if (!ffs.replace_page(static_cast<int>(L), static_cast<int>(p),
                                          page_km.data() + static_cast<size_t>(L) * kLF, err)) {
                        return false;
                    }
                }
            }

            std::vector<int32_t> residency(static_cast<size_t>(kNL) * kF, -1);
            std::vector<uint8_t> is_grad(kNP, static_cast<uint8_t>(1));
            std::vector<uint8_t> fake_gpu_k(static_cast<size_t>(kNL) * kF * kPB, 0u);
            for (uint32_t L = 0u; L < kNL; ++L) {
                for (uint32_t s = 0u; s < kF; ++s) {
                    residency[static_cast<size_t>(L) * kF + s] = static_cast<int32_t>(s);
                    const uint8_t * sk = shelf_c.page_ptr(s) + shelf_c.layer_k_offset_in_page(L);
                    std::memcpy(fake_gpu_k.data() + (static_cast<size_t>(L) * kF + s) * kPB, sk, kPB);
                }
            }

            auto zero_now = []() -> double { return 0.0; };
            auto noop_sync = []() {};
            auto noop_flush = [](std::string &) -> bool { return true; };
            auto noop_dirty = [](size_t) {};
            auto write_fake_k = [&](uint32_t L, uint32_t s, const uint8_t * kp, size_t nb, std::string &) -> bool {
                std::memcpy(fake_gpu_k.data() + (static_cast<size_t>(L) * kF + s) * kPB, kp, nb);
                return true;
            };
            auto verify_all_slots = [&](int64_t exp_pq, bool exp_act) -> bool {
                std::vector<uint8_t> exp_rot;
                for (uint32_t L = 0u; L < kNL; ++L) {
                    for (uint32_t s = 0u; s < kF; ++s) {
                        const size_t fidx = static_cast<size_t>(L) * kF + s;
                        const uint32_t p = static_cast<uint32_t>(residency[fidx]);
                        int64_t exp_d = 0LL;
                        if (!ps.compute_delta_checked(exp_pq, exp_act, p, exp_d, err)) return false;
                        if (ps.get_applied_delta(L, s) != exp_d) return false;
                        const uint8_t * sk = shelf_c.page_ptr(p) + shelf_c.layer_k_offset_in_page(L);
                        const uint8_t * ek = ps.rotate_k_for_expected(sk, exp_d, exp_rot);
                        if (std::memcmp(fake_gpu_k.data() + fidx * kPB, ek, kPB) != 0) return false;
                    }
                }
                return true;
            };

            std::vector<uint8_t> wr_scratch;
            int64_t cur_pq = 2048LL;
            if (!ps.refresh_impl(cur_pq, true, shelf_c, residency, is_grad,
                                 noop_sync, write_fake_k, noop_flush, noop_dirty, zero_now, err) ||
                !ps.sync_index_and_turns(ffs, kNP, zero_now, err) ||
                !verify_all_slots(cur_pq, true)) {
                std::cerr << "SELF_TEST_FAIL [13C: initial refresh]: " << err << "\n";
                return false;
            }

            for (int iter = 0; iter < 2000; ++iter) {
                const uint64_t act_kind = rng() % 3ull;
                if (act_kind == 0ull) {
                    // Advance / change Pq in [2048, 16384]
                    cur_pq = static_cast<int64_t>(2ull + (rng() % 15ull)) * 1024LL;
                    if (!ps.refresh_impl(cur_pq, true, shelf_c, residency, is_grad,
                                         noop_sync, write_fake_k, noop_flush, noop_dirty, zero_now, err) ||
                        !verify_all_slots(cur_pq, true)) {
                        std::cerr << "SELF_TEST_FAIL [13C: refresh iter=" << iter << "]: " << err << "\n";
                        return false;
                    }
                } else if (act_kind == 1ull) {
                    // Replace a pool slot using `k_for_write`
                    const uint32_t L = static_cast<uint32_t>(rng() % kNL);
                    const uint32_t s = static_cast<uint32_t>(rng() % kF);
                    const uint32_t p = static_cast<uint32_t>(rng() % kNP);
                    const uint8_t * sk = shelf_c.page_ptr(p) + shelf_c.layer_k_offset_in_page(L);
                    int64_t d = 0LL;
                    const uint8_t * wk = ps.k_for_write(L, s, p, sk, wr_scratch, d, err);
                    if (!wk) {
                        std::cerr << "SELF_TEST_FAIL [13C: k_for_write]: " << err << "\n";
                        return false;
                    }
                    const size_t fidx = static_cast<size_t>(L) * kF + s;
                    std::memcpy(fake_gpu_k.data() + fidx * kPB, wk, kPB);
                    residency[fidx] = static_cast<int32_t>(p);
                    ps.record_applied_delta(L, s, d);
                    if (!verify_all_slots(cur_pq, true)) {
                        std::cerr << "SELF_TEST_FAIL [13C: post-replace mismatch iter=" << iter << "]\n";
                        return false;
                    }
                } else {
                    // Question cycle (toggle off or on, mutate slots, then restore baseline)
                    if (!ps.sync_index_and_turns(ffs, kNP, zero_now, err)) {
                        std::cerr << "SELF_TEST_FAIL [13C: pre-q index sync]: " << err << "\n";
                        return false;
                    }
                    const auto gpu_before = fake_gpu_k;
                    const auto res_before = residency;
                    const auto del_before = ps.applied_delta;
                    const auto idx_before = ffs.pages;
                    const bool q_on = ((rng() & 1ull) != 0ull);
                    const int64_t q_pq = (std::min)(16384LL, cur_pq + static_cast<int64_t>(rng() % 2ull) * 1024LL);

                    if (!ps.refresh_impl(q_pq, q_on, shelf_c, residency, is_grad,
                                         noop_sync, write_fake_k, noop_flush, noop_dirty, zero_now, err) ||
                        !ps.sync_index_and_turns(ffs, kNP, zero_now, err) ||
                        !verify_all_slots(q_pq, q_on)) {
                        std::cerr << "SELF_TEST_FAIL [13C: question refresh iter=" << iter << "]: " << err << "\n";
                        return false;
                    }
                    // Mutate 2 slots during question
                    for (int m = 0; m < 2; ++m) {
                        const uint32_t L = static_cast<uint32_t>(rng() % kNL);
                        const uint32_t s = static_cast<uint32_t>(rng() % kF);
                        const uint32_t p = static_cast<uint32_t>(rng() % kNP);
                        const uint8_t * sk = shelf_c.page_ptr(p) + shelf_c.layer_k_offset_in_page(L);
                        int64_t d = 0LL;
                        const uint8_t * wk = ps.k_for_write(L, s, p, sk, wr_scratch, d, err);
                        if (!wk) return false;
                        const size_t fidx = static_cast<size_t>(L) * kF + s;
                        std::memcpy(fake_gpu_k.data() + fidx * kPB, wk, kPB);
                        residency[fidx] = static_cast<int32_t>(p);
                        ps.record_applied_delta(L, s, d);
                    }
                    // Restore changed slots at `(cur_pq, true)`, then `refresh_impl(cur_pq, true)` + index sync
                    for (uint32_t L = 0u; L < kNL; ++L) {
                        for (uint32_t s = 0u; s < kF; ++s) {
                            const size_t fidx = static_cast<size_t>(L) * kF + s;
                            if (residency[fidx] != res_before[fidx]) {
                                const uint32_t bp = static_cast<uint32_t>(res_before[fidx]);
                                const uint8_t * sk = shelf_c.page_ptr(bp) + shelf_c.layer_k_offset_in_page(L);
                                int64_t d = 0LL;
                                const uint8_t * wk = ps.k_for_write_at(cur_pq, true, L, s, bp, sk, wr_scratch, d, err);
                                if (!wk) return false;
                                std::memcpy(fake_gpu_k.data() + fidx * kPB, wk, kPB);
                                residency[fidx] = res_before[fidx];
                                ps.record_applied_delta(L, s, d);
                            }
                        }
                    }
                    if (!ps.refresh_impl(cur_pq, true, shelf_c, residency, is_grad,
                                         noop_sync, write_fake_k, noop_flush, noop_dirty, zero_now, err) ||
                        !ps.sync_index_and_turns(ffs, kNP, zero_now, err)) {
                        std::cerr << "SELF_TEST_FAIL [13C: post-q restore]: " << err << "\n";
                        return false;
                    }
                    if (fake_gpu_k != gpu_before || ps.applied_delta != del_before || ffs.pages != idx_before) {
                        std::cerr << "SELF_TEST_FAIL [13C: pre/post question state differed at iter=" << iter << "]\n";
                        return false;
                    }
                }
            }
        }

        // 13D: Parallel (8 threads) vs single-thread parity over 1,000 rounds
        {
            constexpr uint32_t kNL = 4u, kF = 6u, kNP = 12u, kPT = 64u, kRB = 576u;
            constexpr size_t kPB = static_cast<size_t>(kPT) * static_cast<size_t>(kRB);
            x15_mini::ShelfRam sr;
            if (!sr.init(kNL, kPT, kRB, kRB, kNP, err)) return false;
            x15_mini::PoolShelf sh;
            sh.bind_ram(sr);
            std::mt19937_64 rng(2026122704ull);
            std::vector<uint8_t> pbuf(sh.page_bytes());
            for (uint32_t p = 0u; p < kNP; ++p) {
                fill_q4_0_e8(pbuf.data(), pbuf.size(), rng);
                if (!sh.store_page(p, pbuf.data(), pbuf.size(), err)) return false;
            }
            x15_mini::PosSqueeze ps1, ps8;
            if (!ps1.init(1024LL, 2048LL, 16384LL, kNL, kF, kNP, 4u, 256u, kPT, kRB, false, 1, err) ||
                !ps8.init(1024LL, 2048LL, 16384LL, kNL, kF, kNP, 4u, 256u, kPT, kRB, false, 8, err)) {
                std::cerr << "SELF_TEST_FAIL [13D: init]: " << err << "\n";
                return false;
            }
            std::vector<int32_t> res(static_cast<size_t>(kNL) * kF);
            for (uint32_t L = 0u; L < kNL; ++L) {
                for (uint32_t s = 0u; s < kF; ++s) {
                    res[static_cast<size_t>(L) * kF + s] = static_cast<int32_t>(s);
                }
            }
            std::vector<uint8_t> is_grad(kNP, static_cast<uint8_t>(1));
            std::vector<uint8_t> g1(static_cast<size_t>(kNL) * kF * kPB, 0u);
            std::vector<uint8_t> g8(static_cast<size_t>(kNL) * kF * kPB, 0u);
            auto zero_now = []() -> double { return 0.0; };
            auto noop_sync = []() {};
            auto noop_flush = [](std::string &) -> bool { return true; };
            auto noop_dirty = [](size_t) {};
            auto w1 = [&](uint32_t L, uint32_t s, const uint8_t * kp, size_t nb, std::string &) -> bool {
                std::memcpy(g1.data() + (static_cast<size_t>(L) * kF + s) * kPB, kp, nb);
                return true;
            };
            auto w8 = [&](uint32_t L, uint32_t s, const uint8_t * kp, size_t nb, std::string &) -> bool {
                std::memcpy(g8.data() + (static_cast<size_t>(L) * kF + s) * kPB, kp, nb);
                return true;
            };
            for (int r = 0; r < 1000; ++r) {
                const int64_t pq = static_cast<int64_t>(2 + (r % 15)) * 1024LL;
                if (!ps1.refresh_impl(pq, true, sh, res, is_grad, noop_sync, w1, noop_flush, noop_dirty, zero_now, err) ||
                    !ps8.refresh_impl(pq, true, sh, res, is_grad, noop_sync, w8, noop_flush, noop_dirty, zero_now, err) ||
                    g1 != g8 || ps1.applied_delta != ps8.applied_delta) {
                    std::cerr << "SELF_TEST_FAIL [13D: 8-thread vs 1-thread mismatch at round=" << r << "]\n";
                    return false;
                }
            }
        }

        // 13E + 13I: Real CPU ggml tensors -> spot-check fault catches +
        //                                 300-round `refresh_gpu` sync vs `GpuBatchWriter` parity (K only, V untouched)
        {
            LlamaBackendGuard be_g;
            ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_name("CPU");
            if (!cpu_dev) {
                std::cerr << "SELF_TEST_FAIL [13E/I: CPU device not found]\n";
                return false;
            }
            ggml_backend_buffer_type_t cpu_buft = ggml_backend_dev_buffer_type(cpu_dev);
            if (!cpu_buft) return false;

            constexpr uint32_t kNL = 4u, kF = 8u, kNP = 16u, kPT = 64u, kRB = 576u;
            constexpr uint32_t kKvSz = kF * kPT;
            constexpr int64_t kNe0 = 1024;
            const std::vector<int32_t> layers = {3, 7, 11, 15};

            struct CpuKvPair {
                struct ggml_context * gctx = nullptr;
                ggml_backend_buffer_t buf = nullptr;
                x15_mini::KvTensorTable tbl;
                ~CpuKvPair() {
                    if (buf) ggml_backend_buffer_free(buf);
                    if (gctx) ggml_free(gctx);
                }
                bool create(const std::vector<int32_t> & ls, ggml_backend_buffer_type_t buft, std::string & cerr) {
                    if (!tbl.init(ls, kKvSz, kNe0, kNe0, kRB, kRB, cerr)) return false;
                    struct ggml_init_params gp{};
                    gp.mem_size = ggml_tensor_overhead() * ls.size() * 4u + 4096u;
                    gp.no_alloc = true;
                    gctx = ggml_init(gp);
                    if (!gctx) return false;
                    std::vector<struct ggml_tensor *> ks(ls.size()), vs(ls.size());
                    for (size_t i = 0u; i < ls.size(); ++i) {
                        ks[i] = ggml_new_tensor_2d(gctx, GGML_TYPE_Q4_0, kNe0, static_cast<int64_t>(kKvSz));
                        vs[i] = ggml_new_tensor_2d(gctx, GGML_TYPE_Q4_0, kNe0, static_cast<int64_t>(kKvSz));
                        if (!ks[i] || !vs[i]) return false;
                        std::snprintf(ks[i]->name, sizeof(ks[i]->name), "cache_k_l%d", ls[i]);
                        std::snprintf(vs[i]->name, sizeof(vs[i]->name), "cache_v_l%d", ls[i]);
                    }
                    buf = ggml_backend_alloc_ctx_tensors_from_buft(gctx, buft);
                    if (!buf) return false;
                    for (size_t i = 0u; i < ls.size(); ++i) {
                        if (!tbl.register_or_verify_tensor(ks[i], true, ls[i], cerr) ||
                            !tbl.register_or_verify_tensor(vs[i], false, ls[i], cerr)) return false;
                    }
                    return tbl.is_complete();
                }
            };

            CpuKvPair kv_s, kv_b;
            if (!kv_s.create(layers, cpu_buft, err) || !kv_b.create(layers, cpu_buft, err)) {
                std::cerr << "SELF_TEST_FAIL [13E/I: CpuKvPair]: " << err << "\n";
                return false;
            }
            x15_mini::ShelfRam sr;
            if (!sr.init(kNL, kPT, kRB, kRB, kNP, err)) return false;
            x15_mini::PoolShelf sh;
            sh.bind_ram(sr);
            std::mt19937_64 rng(2026122705ull);
            std::vector<uint8_t> pbuf(sh.page_bytes());
            for (uint32_t p = 0u; p < kNP; ++p) {
                fill_q4_0_e8(pbuf.data(), pbuf.size(), rng);
                if (!sh.store_page(p, pbuf.data(), pbuf.size(), err)) return false;
            }

            x15_mini::PoolRuntimeState rt_s, rt_b;
            if (!rt_s.init(kNL, kF, kNP, {}, err) || !rt_b.init(kNL, kF, kNP, {}, err) ||
                !rt_s.register_initial_pages(kF, err) || !rt_b.register_initial_pages(kF, err)) return false;
            for (uint32_t p = 0u; p < kNP; ++p) {
                if (!rt_s.mark_page_graduated(p, p < 2u, err) ||
                    !rt_b.mark_page_graduated(p, p < 2u, err)) return false;
            }
            for (uint32_t L = 0u; L < kNL; ++L) {
                for (uint32_t s = 0u; s < kF; ++s) {
                    const uint8_t * pb = sh.page_ptr(s);
                    const uint8_t * kp = pb + sh.layer_k_offset_in_page(L);
                    const uint8_t * vp = pb + sh.layer_v_offset_in_page(L);
                    if (!x15_mini::load_layer_kv_ptrs_to_fetch_slot(
                            kv_s.tbl, L, kp, vp, sh.k_page_bytes(), sh.v_page_bytes(), kPT, s, kF, err) ||
                        !x15_mini::load_layer_kv_ptrs_to_fetch_slot(
                            kv_b.tbl, L, kp, vp, sh.k_page_bytes(), sh.v_page_bytes(), kPT, s, kF, err)) return false;
                }
            }
            const size_t t_bytes = static_cast<size_t>(kKvSz) * static_cast<size_t>(kRB);
            std::vector<std::vector<uint8_t>> v_init(kNL, std::vector<uint8_t>(t_bytes));
            for (uint32_t L = 0u; L < kNL; ++L) {
                ggml_backend_tensor_get(kv_b.tbl.cache_v[L], v_init[L].data(), 0u, t_bytes);
            }

            x15_mini::PosSqueeze ps_s, ps_b;
            if (!ps_s.init(1024LL, 2048LL, 16384LL, kNL, kF, kNP, 4u, 256u, kPT, kRB, false, 4, err) ||
                !ps_b.init(1024LL, 2048LL, 16384LL, kNL, kF, kNP, 4u, 256u, kPT, kRB, false, 4, err)) return false;
            rt_s.pos_squeeze_check_ptr = &ps_s;
            rt_b.pos_squeeze_check_ptr = &ps_b;

            auto zero_now = []() -> double { return 0.0; };
            auto noop_sync = []() {};

            // 13E: Fault injection against `verify_one_slot_against_shelf`
            if (!ps_s.refresh_gpu(8192LL, true, kv_s.tbl, sh, rt_s.residency, rt_s.is_graduated,
                                  noop_sync, [&](size_t f) { rt_s.mark_slot_dirty(f); }, zero_now, err)) {
                std::cerr << "SELF_TEST_FAIL [13E: refresh_gpu]: " << err << "\n";
                return false;
            }
            if (ps_s.get_applied_delta(0u, 0u) == 0LL ||
                !rt_s.verify_one_slot_against_shelf(kv_s.tbl, sh, 0u, 0u, err)) {
                std::cerr << "SELF_TEST_FAIL [13E: clean squeezed spot check failed]: " << err << "\n";
                return false;
            }
            // Fault 1: shift recorded applied_delta by +1024 -> MUST fail closed
            const int64_t orig_d00 = ps_s.get_applied_delta(0u, 0u);
            ps_s.record_applied_delta(0u, 0u, orig_d00 + 1024LL);
            std::string ferr;
            if (rt_s.verify_one_slot_against_shelf(kv_s.tbl, sh, 0u, 0u, ferr)) {
                std::cerr << "SELF_TEST_FAIL [13E: shifted applied_delta not caught]\n";
                return false;
            }
            ps_s.record_applied_delta(0u, 0u, orig_d00);
            // Fault 2: write unrotated shelf K into slot (0,0) while applied_delta != 0 -> MUST fail closed
            const uint8_t * raw_k00 = sh.page_ptr(0u) + sh.layer_k_offset_in_page(0u);
            ggml_backend_tensor_set(kv_s.tbl.cache_k[0], raw_k00, 0u, sh.k_page_bytes());
            if (rt_s.verify_one_slot_against_shelf(kv_s.tbl, sh, 0u, 0u, ferr)) {
                std::cerr << "SELF_TEST_FAIL [13E: unrotated K write not caught]\n";
                return false;
            }
            // Fault 3: K and its record agree, but the position moved on without a refresh -> MUST fail closed
            ps_s.record_applied_delta(0u, 0u, 0LL);  // slot (0,0) holds unrotated K since fault 2
            if (!ps_s.refresh_gpu(8192LL, true, kv_s.tbl, sh, rt_s.residency, rt_s.is_graduated,
                                  noop_sync, [&](size_t f) { rt_s.mark_slot_dirty(f); }, zero_now, err) ||
                !rt_s.verify_one_slot_against_shelf(kv_s.tbl, sh, 0u, 0u, err) ||
                !rt_s.check_all_applied_deltas(err)) {
                std::cerr << "SELF_TEST_FAIL [13E: state before the forgotten refresh]: " << err << "\n";
                return false;
            }
            ps_s.cur_pq = 12288LL;
            ferr.clear();
            const bool stale_one = rt_s.verify_one_slot_against_shelf(kv_s.tbl, sh, 0u, 0u, ferr);
            std::string ferr_all;
            const bool stale_all = rt_s.check_all_applied_deltas(ferr_all);
            ps_s.cur_pq = 8192LL;
            if (stale_one || stale_all || ferr.find("delta mismatch") == std::string::npos ||
                ferr_all.find("delta mismatch") == std::string::npos) {
                std::cerr << "SELF_TEST_FAIL [13E: forgotten refresh not caught]: " << ferr << "\n";
                return false;
            }
            // Fault 4: a slot that went back to empty must not keep a recorded delta
            {
                auto res_e = rt_s.residency;
                rt_s.residency[0] = -1;
                const bool kept = rt_s.verify_one_slot_against_shelf(kv_s.tbl, sh, 0u, 0u, ferr);
                const bool ref_kept = ps_s.refresh_gpu(
                    8192LL, true, kv_s.tbl, sh, rt_s.residency, rt_s.is_graduated,
                    noop_sync, [&](size_t f) { rt_s.mark_slot_dirty(f); }, zero_now, ferr);
                ps_s.clear_empty_slot_deltas(rt_s.residency);
                const bool cleared = rt_s.verify_one_slot_against_shelf(kv_s.tbl, sh, 0u, 0u, err) &&
                    ps_s.refresh_gpu(
                        8192LL, true, kv_s.tbl, sh, rt_s.residency, rt_s.is_graduated,
                        noop_sync, [&](size_t f) { rt_s.mark_slot_dirty(f); }, zero_now, err);
                rt_s.residency = res_e;
                if (kept || ref_kept || !cleared || ps_s.get_applied_delta(0u, 0u) != 0LL ||
                    ps_s.get_applied_delta(0u, 1u) == 0LL) {
                    std::cerr << "SELF_TEST_FAIL [13E: empty slot delta]: " << err << "\n";
                    return false;
                }
                // The record says 0 again, so K must be unrotated too before the slot is used below
                ggml_backend_tensor_set(kv_s.tbl.cache_k[0], raw_k00, 0u, sh.k_page_bytes());
            }
            // Fault 5: a failed write or flush must not move the records, and everything after it must refuse
            for (int mode = 0; mode < 2; ++mode) {
                x15_mini::PosSqueeze ps_f;
                if (!ps_f.init(1024LL, 2048LL, 16384LL, kNL, kF, kNP, 4u, 256u, kPT, kRB, false, 4, err)) return false;
                const auto del0 = ps_f.applied_delta;
                int puts = 0, marked = 0;
                auto bad_write = [&](uint32_t, uint32_t, const uint8_t *, size_t, std::string & we) -> bool {
                    ++puts;
                    if (mode == 0 && puts == 3) {
                        we = "simulated write failure";
                        return false;
                    }
                    return true;
                };
                auto bad_flush = [&](std::string & fe) -> bool {
                    if (mode == 1) {
                        fe = "simulated flush failure";
                        return false;
                    }
                    return true;
                };
                auto count_dirty = [&](size_t) { ++marked; };
                std::string e1, e2, e3;
                const bool r1 = ps_f.refresh_impl(8192LL, true, sh, rt_s.residency, rt_s.is_graduated,
                                                  noop_sync, bad_write, bad_flush, count_dirty, zero_now, e1);
                const bool r2 = ps_f.refresh_impl(8192LL, true, sh, rt_s.residency, rt_s.is_graduated,
                                                  noop_sync, bad_write, bad_flush, count_dirty, zero_now, e2);
                int64_t df = 0LL;
                const bool r3 = ps_f.compute_current_delta_checked(0u, df, e3);
                if (r1 || r2 || r3 || puts == 0 || marked != 0 || ps_f.applied_delta != del0 || ps_f.cur_pq != 0LL ||
                    ps_f.slots_rewritten != 0ull || e1.find("simulated") == std::string::npos ||
                    e2.find("POS_SQUEEZE_POISONED") == std::string::npos ||
                    e3.find("POS_SQUEEZE_POISONED") == std::string::npos) {
                    std::cerr << "SELF_TEST_FAIL [13E: failed refresh mode=" << mode << "]: " << e1 << " / " << e2 << "\n";
                    return false;
                }
            }
            // Restore clean state for 13I
            if (!ps_s.refresh_gpu(0LL, false, kv_s.tbl, sh, rt_s.residency, rt_s.is_graduated,
                                  noop_sync, [&](size_t f) { rt_s.mark_slot_dirty(f); }, zero_now, err)) return false;

            // 13I: 300 rounds of `refresh_gpu` sync vs `GpuBatchWriter`
            {
                x15_copy::GpuBatchWriter writer;
                if (!writer.init(cpu_dev, 256u * 1024u, err)) {
                    std::cerr << "SELF_TEST_FAIL [13I: GpuBatchWriter::init]: " << err << "\n";
                    return false;
                }
                rt_b.copy_writer_check_ptr = &writer;
                // 13E above already rewrote slots through ps_s, so compare only what these 300 rounds add.
                const uint64_t slots_before = ps_s.slots_rewritten;
                const uint64_t bytes_before = ps_s.k_bytes_written;
                for (int r = 0; r < 300; ++r) {
                    const int64_t pq = static_cast<int64_t>(2ull + (rng() % 15ull)) * 1024LL;
                    const bool act = ((rng() % 5ull) != 0ull);
                    if (!ps_s.refresh_gpu(pq, act, kv_s.tbl, sh, rt_s.residency, rt_s.is_graduated,
                                          noop_sync, [&](size_t f) { rt_s.mark_slot_dirty(f); }, zero_now, err, nullptr) ||
                        !ps_b.refresh_gpu(pq, act, kv_b.tbl, sh, rt_b.residency, rt_b.is_graduated,
                                          noop_sync, [&](size_t f) { rt_b.mark_slot_dirty(f); }, zero_now, err, &writer)) {
                        std::cerr << "SELF_TEST_FAIL [13I: refresh_gpu round=" << r << "]: " << err << "\n";
                        return false;
                    }
                    if (writer.has_pending()) {
                        std::cerr << "SELF_TEST_FAIL [13I: writer pending after refresh round=" << r << "]\n";
                        return false;
                    }
                }
                std::vector<uint8_t> rb1(t_bytes), rb2(t_bytes);
                for (uint32_t L = 0u; L < kNL; ++L) {
                    ggml_backend_tensor_get(kv_s.tbl.cache_k[L], rb1.data(), 0u, t_bytes);
                    ggml_backend_tensor_get(kv_b.tbl.cache_k[L], rb2.data(), 0u, t_bytes);
                    if (rb1 != rb2) {
                        std::cerr << "SELF_TEST_FAIL [13I: K mismatch between sync and copy_batch at L=" << L << "]\n";
                        return false;
                    }
                    ggml_backend_tensor_get(kv_b.tbl.cache_v[L], rb2.data(), 0u, t_bytes);
                    if (rb2 != v_init[L]) {
                        std::cerr << "SELF_TEST_FAIL [13I: refresh_gpu unexpectedly modified V at L=" << L << "]\n";
                        return false;
                    }
                }
                if (writer.stats().puts == 0ull || writer.stats().flushes == 0ull ||
                    ps_s.slots_rewritten - slots_before != ps_b.slots_rewritten ||
                    ps_s.k_bytes_written - bytes_before != ps_b.k_bytes_written) {
                    std::cerr << "SELF_TEST_FAIL [13I: stats mismatch]\n";
                    return false;
                }
                rt_b.copy_writer_check_ptr = nullptr;
            }
        }

        // 13F: Exhaustive CLI rejections & 8..11 column TSV parser
        {
            std::string cerr;
            // Valid cases (off, Dmax<=T2 no-op without col 11, active with col 11)
            if (!x15_mini::validate_e8_cli_args("none", 0, false, 131072, false, 245760, false, 64, 2048, 4096, 4096, 0, false, false, cerr) ||
                !x15_mini::validate_e8_cli_args("pool", 0, false, 131072, false, 245760, false, 64, 2048, 4096, 4096, 0, false, false, cerr) ||
                !x15_mini::validate_e8_cli_args("pool", 245760, true, 131072, false, 245760, false, 64, 2048, 4096, 4096, 1024, false, false, cerr) ||
                !x15_mini::validate_e8_cli_args("pool", 528384, true, 131072, true, 245760, true, 64, 2048, 524288, 524288, 1024, false, true, cerr)) {
                std::cerr << "SELF_TEST_FAIL [13F: valid e8 args rejected]: " << cerr << "\n";
                return false;
            }
            // Reject: non-pool, non-1024 multiples, T1 too small, T2<=T1, T2>258048, Dmax<doc+ask, pos_gap>0, col11 when inactive
            if (x15_mini::validate_e8_cli_args("none", 528384, true, 131072, false, 245760, false, 64, 2048, 4096, 4096, 0, false, false, cerr) ||
                x15_mini::validate_e8_cli_args("text", 0, false, 131072, true, 245760, false, 64, 2048, 4096, 4096, 0, false, false, cerr) ||
                x15_mini::validate_e8_cli_args("pool", 528385, true, 131072, false, 245760, false, 64, 2048, 4096, 4096, 0, false, false, cerr) ||
                x15_mini::validate_e8_cli_args("pool", 528384, true, 131073, true, 245760, false, 64, 2048, 4096, 4096, 0, false, false, cerr) ||
                x15_mini::validate_e8_cli_args("pool", 528384, true, 131072, false, 245761, true, 64, 2048, 4096, 4096, 0, false, false, cerr) ||
                x15_mini::validate_e8_cli_args("pool", 528384, true, 6144, true, 245760, false, 64, 2048, 4096, 4096, 0, false, false, cerr) ||
                x15_mini::validate_e8_cli_args("pool", 528384, true, 131072, true, 131072, true, 64, 2048, 4096, 4096, 0, false, false, cerr) ||
                x15_mini::validate_e8_cli_args("pool", 528384, true, 131072, true, 259072, true, 64, 2048, 4096, 4096, 0, false, false, cerr) ||
                x15_mini::validate_e8_cli_args("pool", 528384, true, 131072, false, 245760, false, 64, 2048, 528384, 528384, 1, false, false, cerr) ||
                x15_mini::validate_e8_cli_args("pool", 528384, true, 131072, false, 245760, false, 64, 2048, 4096, 4096, 0, true, false, cerr) ||
                x15_mini::validate_e8_cli_args("pool", 0, false, 131072, false, 245760, false, 64, 2048, 4096, 4096, 0, false, true, cerr) ||
                x15_mini::validate_e8_cli_args("pool", 245760, true, 131072, false, 245760, false, 64, 2048, 4096, 4096, 0, false, true, cerr)) {
                std::cerr << "SELF_TEST_FAIL [13F: accepted invalid e8 CLI combination]\n";
                return false;
            }
            // 11-column ask TSV tests
            std::istringstream good11(
                "id\tprompt_tokens\tanswer_tokens\tpages\tmax_new\tseed\ttemperature\ttop_p\tsearch\tpos_gap\tpos_squeeze\n"
                "Q_ON\t1,2,3\t4\t-\t0\t0\t0\t1\tnone\t0\t1\n"
                "Q_OFF\t1,2,3\t-\t-\t8\t0\t0\t1\tattn\t0\t0\n");
            std::vector<x15_mini::AskQuestionSpec> qs11;
            if (!x15_mini::parse_ask_tsv_stream(good11, 16u, x15_mini::PoolSearchMode::kNone, "st13f_11", qs11, err) ||
                qs11.size() != 2u || !qs11[0].has_pos_squeeze_col || !qs11[0].pos_squeeze ||
                !qs11[1].has_pos_squeeze_col || qs11[1].pos_squeeze) {
                std::cerr << "SELF_TEST_FAIL [13F: valid 11-col TSV failed]: " << err << "\n";
                return false;
            }
            for (const char * bad_v : {"2", "-1", "true", "false", "yes", ""}) {
                std::istringstream bad11(
                    std::string("Q1\t1,2\t3\t-\t0\t0\t0\t1\tnone\t0\t") + bad_v + "\n");
                std::vector<x15_mini::AskQuestionSpec> bq;
                std::string berr;
                if (x15_mini::parse_ask_tsv_stream(bad11, 16u, x15_mini::PoolSearchMode::kNone, "st13f_bad", bq, berr)) {
                    std::cerr << "SELF_TEST_FAIL [13F: accepted invalid col-11 value '" << bad_v << "']\n";
                    return false;
                }
            }
        }

        // 13G + 13H: Save Δ=0 parity + GPU invariance + mid-save error resqueeze +
        //                                 session.json `pos_squeeze_read` + resume unsqueezed save with squeeze
        {
            constexpr uint32_t kNL = 4u, kF = 6u, kNP = 16u, kPT = 64u, kRB = 576u;
            constexpr size_t kPB = static_cast<size_t>(kPT) * static_cast<size_t>(kRB);
            constexpr size_t kLF = 4u * 256u;

            x15_mini::ShelfRam sr;
            if (!sr.init(kNL, kPT, kRB, kRB, kNP, err)) return false;
            x15_mini::PoolShelf sh;
            sh.bind_ram(sr);
            std::mt19937_64 rng(2026122709ull);
            std::vector<uint8_t> pbuf(sh.page_bytes());
            for (uint32_t p = 0u; p < kNP; ++p) {
                fill_q4_0_e8(pbuf.data(), pbuf.size(), rng);
                if (!sh.store_page(p, pbuf.data(), pbuf.size(), err)) return false;
            }

            std::vector<int32_t> res(static_cast<size_t>(kNL) * kF);
            std::vector<uint8_t> is_grad(kNP, static_cast<uint8_t>(1));
            std::vector<uint8_t> gpu_nosq(static_cast<size_t>(kNL) * kF * kPB, 0u);
            for (uint32_t L = 0u; L < kNL; ++L) {
                for (uint32_t s = 0u; s < kF; ++s) {
                    const uint32_t p = (L + s) % kNP;
                    res[static_cast<size_t>(L) * kF + s] = static_cast<int32_t>(p);
                    const uint8_t * sk = sh.page_ptr(p) + sh.layer_k_offset_in_page(L);
                    std::memcpy(gpu_nosq.data() + (static_cast<size_t>(L) * kF + s) * kPB, sk, kPB);
                }
            }
            auto gpu_sq = gpu_nosq;

            x15_mini::PosSqueeze ps_save, ps_resume;
            if (!ps_save.init(1024LL, 2048LL, 16384LL, kNL, kF, kNP, 4u, 256u, kPT, kRB, true, 4, err) ||
                !ps_resume.init(1024LL, 2048LL, 16384LL, kNL, kF, kNP, 4u, 256u, kPT, kRB, true, 4, err)) return false;

            FakeFastSearch idx_save, idx_resume;
            idx_save.init_mock(kNL, kNP, kLF);
            idx_resume.init_mock(kNL, kNP, kLF);
            std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
            std::vector<float> km(static_cast<size_t>(kNL) * kLF);
            for (uint32_t p = 0u; p < kNP; ++p) {
                for (float & v : km) v = fdist(rng);
                if (!ps_save.store_raw_kmean(p, km.data(), km.size(), err) ||
                    !ps_resume.store_raw_kmean(p, km.data(), km.size(), err)) return false;
                for (uint32_t L = 0u; L < kNL; ++L) {
                    if (!idx_save.replace_page(static_cast<int>(L), static_cast<int>(p), km.data() + static_cast<size_t>(L) * kLF, err) ||
                        !idx_resume.replace_page(static_cast<int>(L), static_cast<int>(p), km.data() + static_cast<size_t>(L) * kLF, err)) return false;
                }
            }

            auto zero_now = []() -> double { return 0.0; };
            auto noop_sync = []() {};
            auto noop_flush = [](std::string &) -> bool { return true; };
            auto noop_dirty = [](size_t) {};
            auto make_writer = [&](std::vector<uint8_t> & target) {
                return [&](uint32_t L, uint32_t s, const uint8_t * kp, size_t nb, std::string &) -> bool {
                    std::memcpy(target.data() + (static_cast<size_t>(L) * kF + s) * kPB, kp, nb);
                    return true;
                };
            };

            // 13G: Squeeze to Pq=8192 -> unsqueeze for save -> captured K == gpu_nosq -> resqueeze -> GPU K == before save
            if (!ps_save.refresh_impl(8192LL, true, sh, res, is_grad, noop_sync, make_writer(gpu_sq), noop_flush, noop_dirty, zero_now, err) ||
                !ps_save.sync_index_and_turns(idx_save, kNP, zero_now, err)) return false;
            const auto gpu_before_save = gpu_sq;
            const auto del_before_save = ps_save.applied_delta;
            if (gpu_before_save == gpu_nosq) {
                std::cerr << "SELF_TEST_FAIL [13G: expected squeezed GPU K to differ from Δ=0]\n";
                return false;
            }
            if (!ps_save.refresh_impl(0LL, false, sh, res, is_grad, noop_sync, make_writer(gpu_sq), noop_flush, noop_dirty, zero_now, err)) return false;
            const auto captured_k = gpu_sq;  // simulated cells.bin K
            if (captured_k != gpu_nosq) {
                std::cerr << "SELF_TEST_FAIL [13G: saved K from squeezed state differs from unsqueezed save]\n";
                return false;
            }
            if (!ps_save.refresh_impl(8192LL, true, sh, res, is_grad, noop_sync, make_writer(gpu_sq), noop_flush, noop_dirty, zero_now, err) ||
                gpu_sq != gpu_before_save || ps_save.applied_delta != del_before_save) {
                std::cerr << "SELF_TEST_FAIL [13G: GPU K after save differs from before save]\n";
                return false;
            }
            // Mid-save failure RAII resqueeze check
            {
                bool guard_armed = false;
                bool caught_err = false;
                try {
                    struct TestResqueezeGuard {
                        x15_mini::PosSqueeze & ps;
                        bool & armed;
                        const x15_mini::PoolShelf & sh_ref;
                        const std::vector<int32_t> & res_ref;
                        const std::vector<uint8_t> & grad_ref;
                        std::vector<uint8_t> & gpu_ref;
                        uint32_t kf;
                        size_t kpb;
                        ~TestResqueezeGuard() {
                            if (armed) {
                                std::string ig;
                                (void)ps.refresh_impl(
                                    8192LL, true, sh_ref, res_ref, grad_ref,
                                    []() {},
                                    [&](uint32_t L, uint32_t s, const uint8_t * kp, size_t nb, std::string &) -> bool {
                                        std::memcpy(gpu_ref.data() + (static_cast<size_t>(L) * kf + s) * kpb, kp, nb);
                                        return true;
                                    },
                                    [](std::string &) -> bool { return true; },
                                    [](size_t) {}, []() -> double { return 0.0; }, ig);
                                armed = false;
                            }
                        }
                    } trg{ps_save, guard_armed, sh, res, is_grad, gpu_sq, kF, kPB};
                    guard_armed = true;
                    if (!ps_save.refresh_impl(0LL, false, sh, res, is_grad, noop_sync, make_writer(gpu_sq), noop_flush, noop_dirty, zero_now, err)) {
                        return false;
                    }
                    throw std::runtime_error("simulated mid-save write failure");
                } catch (const std::runtime_error &) {
                    caught_err = true;
                }
                if (!caught_err || gpu_sq != gpu_before_save || ps_save.applied_delta != del_before_save) {
                    std::cerr << "SELF_TEST_FAIL [13G: mid-save failure did not resqueeze GPU K back to pre-save]\n";
                    return false;
                }
            }

            // 13H: Resume unsqueezed `gpu_nosq` with squeeze at Pq=8192 -> matches `ps_save` 0-byte!
            auto gpu_resumed = gpu_nosq;
            if (!ps_resume.refresh_impl(8192LL, true, sh, res, is_grad, noop_sync, make_writer(gpu_resumed), noop_flush, noop_dirty, zero_now, err) ||
                !ps_resume.sync_index_and_turns(idx_resume, kNP, zero_now, err)) {
                std::cerr << "SELF_TEST_FAIL [13H: resume refresh/index sync]: " << err << "\n";
                return false;
            }
            if (gpu_resumed != gpu_before_save ||
                ps_resume.applied_delta != del_before_save ||
                idx_resume.pages != idx_save.pages) {
                std::cerr << "SELF_TEST_FAIL [13H: resumed squeezed state disagrees with read-with-squeeze state]\n";
                return false;
            }
            // Verify Stage-2 `page_turn_source` matches non-null/null pattern & increments `turned_query_pages`
            uint64_t expected_turned = 0ull;
            for (uint32_t p = 0u; p < kNP; ++p) {
                const x15_krot::Turn * tp = x15_mini::PosSqueeze::page_turn_source(&ps_resume, 0, static_cast<int>(p));
                int64_t exp_d = 0LL;
                if (!ps_resume.compute_delta_checked(8192LL, true, p, exp_d, err)) return false;
                if ((exp_d == 0LL) != (tp == nullptr)) {
                    std::cerr << "SELF_TEST_FAIL [13H: page_turn_source null/non-null mismatch at page=" << p << "]\n";
                    return false;
                }
                if (tp != nullptr) {
                    const x15_krot::Turn ref_neg(-exp_d);
                    if (std::memcmp(tp->c, ref_neg.c, sizeof(ref_neg.c)) != 0 ||
                        std::memcmp(tp->s, ref_neg.s, sizeof(ref_neg.s)) != 0) {
                        std::cerr << "SELF_TEST_FAIL [13H: page_turn_source angle != -delta]\n";
                        return false;
                    }
                    expected_turned++;
                }
            }
            if (expected_turned == 0ull ||
                ps_resume.turned_query_pages.load(std::memory_order_relaxed) != expected_turned) {
                std::cerr << "SELF_TEST_FAIL [13H: turned_query_pages count mismatch]\n";
                return false;
            }
            // Live end-to-end `fps::FastPageSearch` integration (replace_page + set_page_turn_source + rerank)
            if (fps::FastPageSearch::cpu_supports_avx512_vnni()) {
                fps::Config fcfg;
                fcfg.n_layers = static_cast<int>(kNL);
                fcfg.n_head = 8;
                fcfg.n_kv = 4;
                fcfg.dim = 256;
                fcfg.scale = 1.0f / 16.0f;
                fcfg.max_pages = static_cast<int>(kNP);
                fcfg.n_threads = 4;
                fcfg.rerank_pages = 8;

                fps::FastPageSearch fps_replaced, fps_fresh;
                if (!fps_replaced.init(fcfg, err) || !fps_fresh.init(fcfg, err) ||
                    !x15_mini::bind_fast_search_rerank_source(fps_replaced, sh, fcfg.rerank_pages, err) ||
                    !x15_mini::bind_fast_search_rerank_source(fps_fresh, sh, fcfg.rerank_pages, err) ||
                    !x15_mini::bind_fast_search_turn_source(fps_replaced, &ps_resume, fcfg.rerank_pages, err) ||
                    !x15_mini::bind_fast_search_turn_source(fps_fresh, &ps_resume, fcfg.rerank_pages, err)) {
                    std::cerr << "SELF_TEST_FAIL [13H: live FastPageSearch init/bind]: " << err << "\n";
                    return false;
                }
                for (uint32_t p = 0u; p < kNP; ++p) {
                    int64_t pd = 0LL;
                    if (!ps_resume.compute_delta_checked(8192LL, true, p, pd, err)) return false;
                    const x15_krot::Turn tr(pd);
                    std::vector<float> rot_km(kLF);
                    for (uint32_t L = 0u; L < kNL; ++L) {
                        const float * raw_l = ps_resume.raw_kmean_layer_ptr(p, L);
                        const float * fresh_l = raw_l;
                        if (pd != 0LL) {
                            x15_krot::rotate_mean(raw_l, rot_km.data(), 4u, tr);
                            fresh_l = rot_km.data();
                        }
                        if (!fps_replaced.add_page(static_cast<int>(L), raw_l, err) ||
                            !fps_fresh.add_page(static_cast<int>(L), fresh_l, err)) {
                            std::cerr << "SELF_TEST_FAIL [13H: live FastPageSearch add_page]: " << err << "\n";
                            return false;
                        }
                    }
                }
                // Force `ps_resume` to replace all changed pages into `fps_replaced`
                std::fill(ps_resume.index_page_deltas.begin(), ps_resume.index_page_deltas.end(), 0LL);
                ps_resume.index_synced_pq = -1LL;
                if (!ps_resume.sync_index_and_turns(fps_replaced, kNP, zero_now, err)) {
                    std::cerr << "SELF_TEST_FAIL [13H: live sync_index_and_turns]: " << err << "\n";
                    return false;
                }
                std::vector<float> q_vec(static_cast<size_t>(kNL) * 8u * 256u);
                for (float & v : q_vec) v = fdist(rng);
                std::vector<int> top_rep(static_cast<size_t>(kNL) * 4u, -1);
                std::vector<int> top_fr(static_cast<size_t>(kNL) * 4u, -1);
                std::vector<int> cnt_rep(kNL, 0), cnt_fr(kNL, 0);
                const uint64_t turns_before = ps_resume.turned_query_pages.load(std::memory_order_relaxed);
                if (!fps_replaced.search_f32(q_vec.data(), 4, nullptr, 0, top_rep.data(), cnt_rep.data(), err) ||
                    !fps_fresh.search_f32(q_vec.data(), 4, nullptr, 0, top_fr.data(), cnt_fr.data(), err)) {
                    std::cerr << "SELF_TEST_FAIL [13H: live FastPageSearch search_f32]: " << err << "\n";
                    return false;
                }
                const uint64_t turns_after = ps_resume.turned_query_pages.load(std::memory_order_relaxed);
                if (top_rep != top_fr || cnt_rep != cnt_fr || turns_after <= turns_before) {
                    std::cerr << "SELF_TEST_FAIL [13H: live FastPageSearch replaced vs fresh mismatch or 0 turned pages]\n";
                    return false;
                }
            }

            // session.json `pos_squeeze_read` serialization, parsing & match/mismatch checks
            x15_session::SessionMeta m_no;
            m_no.created_utc = "2026-12-27T00:00:00Z";
            m_no.model_file_size = 1024ull;
            const std::string hx(64u, 'a');
            m_no.model_head_16mib_sha256 = hx;
            m_no.model_tail_16mib_sha256 = hx;
            m_no.dll_manifest_sha256 = hx;
            m_no.dll_hashes = {{"llama.dll", hx}};
            m_no.ctx_req = 4096u; m_no.ctx_actual = 4096u; m_no.batch = 128u;
            m_no.pool_pages = 8u; m_no.window_pages = 4u; m_no.prefix = 2048ull;
            m_no.k_row_bytes = 576u; m_no.v_row_bytes = 576u;
            m_no.attn_layers = {3, 7}; m_no.expect_recurrent_layers = 48u;
            m_no.vocab_size = 1000; m_no.n_head = 24; m_no.n_head_kv = 4;
            m_no.head_dim_k = 256; m_no.head_dim_v = 256;
            m_no.shelf_sha256 = hx; m_no.recurrent_sha256 = hx; m_no.prefill_logits_sha256 = hx;
            m_no.f_cells_bin  = {100ull, true, hx};
            m_no.f_pages_bin  = {0ull, true, hx};
            m_no.f_pages_meta = {40ull, true, hx};
            m_no.f_state_bin  = {80ull, true, hx};
            m_no.f_tokens_i32 = {8192ull, true, hx};

            const std::string j_no = x15_session::serialize_session_meta_json(m_no);
            if (j_no.find("pos_squeeze_read") != std::string::npos) {
                std::cerr << "SELF_TEST_FAIL [13G: unsqueezed session.json unexpectedly emitted pos_squeeze_read]\n";
                return false;
            }
            x15_session::SessionMeta p_no;
            if (!x15_session::parse_session_meta_json(j_no, p_no, err) || p_no.has_pos_squeeze_read) {
                std::cerr << "SELF_TEST_FAIL [13G: parse unsqueezed session.json]: " << err << "\n";
                return false;
            }
            x15_session::SessionMeta m_sq = m_no;
            m_sq.has_pos_squeeze_read = true;
            m_sq.pos_squeeze_t1 = 131072LL;
            m_sq.pos_squeeze_t2 = 245760LL;
            m_sq.pos_squeeze_dmax = 528384LL;
            // Resuming unsqueezed save WITH squeeze MUST pass
            if (!x15_session::validate_session_meta_match(p_no, m_sq, true, err)) {
                std::cerr << "SELF_TEST_FAIL [13G: unsqueezed save + squeezed resume wrongly rejected]: " << err << "\n";
                return false;
            }
            // Squeezed save round-trip + exact match pass + mismatch reject
            const std::string j_sq = x15_session::serialize_session_meta_json(m_sq);
            x15_session::SessionMeta p_sq;
            if (!x15_session::parse_session_meta_json(j_sq, p_sq, err) ||
                !p_sq.has_pos_squeeze_read ||
                p_sq.pos_squeeze_t1 != 131072LL ||
                p_sq.pos_squeeze_t2 != 245760LL ||
                p_sq.pos_squeeze_dmax != 528384LL ||
                !x15_session::validate_session_meta_match(p_sq, m_sq, true, err)) {
                std::cerr << "SELF_TEST_FAIL [13G: squeezed session.json round-trip failed]: " << err << "\n";
                return false;
            }
            std::string merr;
            if (x15_session::validate_session_meta_match(p_sq, m_no, true, merr)) {
                std::cerr << "SELF_TEST_FAIL [13G: squeezed save + unsqueezed resume was not rejected]\n";
                return false;
            }
            auto m_diff = m_sq;
            m_diff.pos_squeeze_dmax = 529408LL;
            if (x15_session::validate_session_meta_match(p_sq, m_diff, true, merr)) {
                std::cerr << "SELF_TEST_FAIL [13G: squeezed save + mismatched Dmax was not rejected]\n";
                return false;
            }
        }
    }
    std::cout << "selftest_pass 13/13 e8_position_squeeze\n";

    // 14. draft length planning and the store of rows computed ahead
    if (!x15_mtp::run_self_tests(err)) {
        std::cerr << "SELF_TEST_FAIL [14: mtp_stage]: " << err << "\n";
        return false;
    }
    std::cout << "selftest_pass 14/14 mtp_stage\n";

    // 15. reopening a saved session with a smaller pool
    if (!x15_session::run_session_shrink_self_tests(err)) {
        std::cerr << "SELF_TEST_FAIL [15: session_shrink]: " << err << "\n";
        return false;
    }
    std::cout << "selftest_pass 15/15 session_shrink\n";
    std::cout << "ALL_SELF_TESTS_PASSED (15/15)\n";
    return true;
}

void print_usage() {
    std::cerr
        << "Usage:\n"
        << "  mini_engine --self-test\n"
        << "  mini_engine --model <gguf> --tokens <i32> --prefix <tok> [--probe-end <tok>]\n"
        << "              --ctx <slots> [--batch 128] [--chunk 2048] [--window-pages 64]\n"
        << "              [--scaffold-file <path>] [--fetch-slots 0]\n"
        << "              --device <CPU|ROCm0|CUDA0> --ngl <N> [--threads <N>] --out <new-dir>\n"
        << "              [--probe-tokens <i32>] [--pos-test <pos>] [--time-limit-s <sec>]\n"
        << "              [--fetch none|text|pool] [--text-m 8] [--text-lo 1] [--text-cap 58]\n"
        << "              [--exclude-pages <list_or_file>] [--dump-visible <path>] [--probe-batch <N>]\n"
        << "              [--pool-pages <F>] [--pool-insert-recent 1|0] [--search none|text|attn|text+attn]\n"
        << "              [--attn-m 8] [--attn-rerank-pages <0|8..256>] [--freeze-window 1|0] [--dump-residency 1|0] [--dump-q 1|0]\n"
        << "              [--copy-batch 0|1] [--copy-batch-mib <16..1024>]\n"
        << "              [--pos-squeeze-max <0|Dmax>] [--pos-squeeze-t1 <131072>] [--pos-squeeze-t2 <245760>]\n"
        << "              [--audit full|light]\n"
        << "              [--read-fetch none|text] [--read-text-m 8] [--read-text-lo 1]\n"
        << "              [--shelf-ssd-path <file>] [--shelf-ram-limit-gib 0] [--shelf-max-write-gib 20] [--shelf-keep 0|1]\n"
        << "              [--session-save <new-dir>] [--session-load <dir>] [--session-reload-inplace 0|1] [--session-min-free-gib 30]\n"
        << "              [--session-shrink-pool 0|1]\n"
        << "              [--ask-file <tsv>] [--ask-stops <json>] [--ask-limit-s 120] [--ask-batch-nosearch 0|1]\n"
        << "              [--ask-stdin 1 --ask-max-cells <N>]  (questions from stdin, one TSV row per line)\n"
        << "              [--ask-top-k <0..1000000>] [--ask-min-p <0..1)] [--ask-presence-penalty <0..2>]\n"
        << "              [--mtp-draft <0..8>]\n"
        << "              [--fault evict-wrong-page|fetch-hide-one|fetch-wrong-bytes|pool-wrong-page|pool-wrong-record|pool-future-q|shelf-ssd-corrupt|ask-skip-slot|ask-skip-recurrent|mtp-skip-undo]\n"
        << "              [--dll-dir <dir>] [--manifest <MANIFEST.json>]\n"
        << "              [--expected-attn-layers 3,7,...,63] [--expect-recurrent-layers 48]\n";
}

struct MiniArgs {
    bool self_test = false;
    std::string model_path;
    std::string tokens_path;
    std::string probe_tokens_path;
    std::string scaffold_file;
    std::string device = "CPU";
    std::string out_dir;
    std::string fault;
    std::string dll_dir = kDefaultDllDir;
    std::string manifest = kDefaultManifest;
    std::string expected_attn_layers_csv = kDefaultAttnLayersCsv;

    uint64_t prefix = 0;
    bool has_prefix = false;
    uint64_t probe_end = 0;
    bool has_probe_end = false;
    uint32_t ctx_req = 0;
    bool has_ctx = false;
    uint32_t batch = kDefaultBatch;
    uint32_t chunk = kDefaultChunk;
    uint32_t window_pages = kDefaultWindowPages;
    uint32_t fetch_slots = 0u;
    int32_t ngl = 0;
    bool has_ngl = false;
    int32_t threads = 0;
    bool has_threads = false;
    int32_t pos_test = -1;
    bool has_pos_test = false;
    double time_limit_s = 0.0;
    bool has_time_limit = false;
    uint32_t expect_recurrent_layers = kDefaultRecurrentLayers;

    // Stage 2 text-fetch options (default `--fetch none` = exact Stage 1 path)
    std::string fetch_mode = "none";
    int32_t text_m = 8;
    int32_t text_lo = 1;
    int32_t text_cap = 58;
    std::string exclude_pages_spec;
    std::string dump_visible_path;
    uint32_t probe_batch = 0u;
    bool has_probe_batch = false;

    // Stage 3 unified-pool options (`--fetch pool`)
    uint32_t pool_pages = 0u;
    bool has_pool_pages = false;
    bool pool_insert_recent = true;
    bool has_pool_insert_recent = false;
    std::string search_mode_str = "none";
    bool has_search_mode = false;
    x15_mini::PoolSearchMode pool_search_mode = x15_mini::PoolSearchMode::kNone;
    int32_t attn_m = 8;
    bool has_attn_m = false;
    int32_t attn_rerank_pages = 0;
    bool has_attn_rerank_pages = false;
    bool copy_batch = false;
    bool has_copy_batch = false;
    int32_t copy_batch_mib = 64;
    bool has_copy_batch_mib = false;
    // e8 position squeeze options (active iff `pos_squeeze_max > pos_squeeze_t2`)
    int64_t pos_squeeze_max = 0LL;
    bool has_pos_squeeze_max = false;
    int64_t pos_squeeze_t1 = x15_mini::kPosSqueezeDefaultT1;
    bool has_pos_squeeze_t1 = false;
    int64_t pos_squeeze_t2 = x15_mini::kPosSqueezeDefaultT2;
    bool has_pos_squeeze_t2 = false;
    bool pos_squeeze_enabled() const noexcept {
        return pos_squeeze_max > pos_squeeze_t2;
    }
    bool freeze_window = true;
    bool has_freeze_window = false;
    bool dump_residency = false;
    bool has_dump_residency = false;
    bool dump_q = false;
    bool has_dump_q = false;
    x15_mini::PoolAuditMode audit_mode = x15_mini::PoolAuditMode::kFull;
    bool has_audit_mode = false;

    // Stage 3.5 prefill-time text retrieval options (`--fetch pool --read-fetch none|text`)
    x15_mini::PoolReadFetchMode read_fetch_mode = x15_mini::PoolReadFetchMode::kNone;
    bool has_read_fetch_mode = false;
    int32_t read_text_m = 8;
    bool has_read_text_m = false;
    int32_t read_text_lo = 1;
    bool has_read_text_lo = false;

    // Stage 4 multi-question options (`--fetch pool --ask-file <tsv>`)
    std::string ask_file;
    std::string ask_stops_path;
    // `--ask-stdin 1`: questions arrive one per line on stdin (same columns as `--ask-file`).
    bool ask_stdin = false;
    bool has_ask_stdin = false;
    uint64_t ask_max_cells = 0ull;  // room reserved for one question and its answer
    bool has_ask_max_cells = false;
    bool uses_ask() const noexcept { return ask_stdin || !ask_file.empty(); }
    double ask_limit_s = x15_mini::kDefaultAskLimitSeconds;
    bool has_ask_limit_s = false;
    bool ask_batch_nosearch = false;
    bool has_ask_batch_nosearch = false;
    int32_t ask_top_k = 0;
    bool has_ask_top_k = false;
    double ask_min_p = 0.0;
    bool has_ask_min_p = false;
    double ask_presence_penalty = 0.0;
    bool has_ask_presence_penalty = false;
    int32_t mtp_draft = 0;              // words drafted ahead by the NextN head (0 = off)
    bool has_mtp_draft = false;
    double mtp_accept_ratio = 0.0;      // greedy only; accept a draft when p(draft) >= ratio * p(best). 0 = exact match only
    bool mtp_trace = false;             // write ask\\<id>.mtp.tsv (drafts and their probability ratios)
    bool mtp_probe = false;             // measure only; draft at every place and use none of the drafts
    bool mtp_chain = false;             // all drafts of a round in one computation (needs a library with chained drafts)
    std::string mtp_vocab_file;         // int32 token ids (strictly increasing) the head may draft; empty = all
    uint32_t mtp_lookup_min = 0u;       // copy drafts from the text when at least this many words repeat (0 = off)

    bool has_nonzero_ask_sampling() const noexcept {
        return ask_top_k != 0 || ask_min_p != 0.0 || ask_presence_penalty != 0.0;
    }

    // Stage 3/4 2-tier RAM+SSD shelf options (empty `--shelf-ssd-path` keeps exact ShelfRam path)
    std::string shelf_ssd_path;
    double shelf_ram_limit_gib = 0.0;
    uint64_t shelf_ram_limit_bytes = 0ull;
    bool has_shelf_ram_limit = false;
    double shelf_max_write_gib = 20.0;
    uint64_t shelf_max_write_bytes = x15_mini::ShelfTieredConfig::kDefaultMaxWriteBytes;
    bool has_shelf_max_write = false;
    bool shelf_keep = false;
    bool has_shelf_keep = false;

    // Stage 7 post-prefill session save/resume options (all inactive => 0-bit identical to e6c)
    std::string session_save_dir;
    std::string session_load_dir;
    bool session_reload_inplace = false;
    bool has_session_reload_inplace = false;
    bool session_other_dll = false;     // the session may come from another build of the GPU library (recorded in mini.json)
    bool session_shrink_pool = false;   // reopen a session with a pool smaller than the one it was saved with
    double session_min_free_gib = x15_session::kDefaultMinFreeGib;
    uint64_t session_min_free_bytes = 30ULL * 1024ULL * 1024ULL * 1024ULL;
    bool has_session_min_free_gib = false;

    bool has_any_session_flag() const noexcept {
        return !session_save_dir.empty() || !session_load_dir.empty() ||
               has_session_reload_inplace || has_session_min_free_gib;
    }
};

struct RunReport {
    std::string status = "failed";
    std::string error;
    uint32_t ctx_actual = 0u;
    int32_t threads_actual = 0;
    int32_t threads_batch_actual = 0;
    std::string model_sha256;
    std::string tokens_sha256;
    std::string probe_tokens_sha256;
    std::string scaffold_file_sha256;
    VerifiedDllInfo dll_info;

    double read_seconds = 0.0;
    double read_net_seconds = 0.0;
    double prefill_decode_seconds = 0.0;
    double probe_score_seconds = 0.0;
    double evict_seconds = 0.0;
    double total_seconds = 0.0;
    double words_per_second = 0.0;
    bool words_per_second_is_null = false;

    uint64_t evicted_pages = 0ull;
    uint64_t eviction_events = 0ull;
    uint64_t evict_bytes = 0ull;
    uint64_t kv_bytes = 0ull;
    uint64_t shelf_bytes = 0ull;
    uint64_t rss_peak_bytes = 0ull;
    double rss_peak_mib = 0.0;

    std::string recurrent_sha256;
    uint64_t recurrent_state_bytes = 0ull;
    std::string shelf_sha256;

    uint64_t slot_batches_verified = 0ull;
    uint64_t mask_batches_verified = 0ull;
    uint64_t kv_tensors_verified = 0ull;
    uint64_t recurrent_invariance_checks = 0ull;
    uint64_t shelf_readback_checks = 0ull;
    uint64_t seq_rm_calls = 0ull;
    uint64_t fetch_slots_reserved_tokens = 0ull;

    std::string probe_nll_file;
    uint64_t probe_target_count = 0ull;
    double probe_mean_nll = 0.0;
    std::string probe_nll_values_sha256;
    bool has_probe_result = false;

    bool fault_injected = false;
    int64_t fault_evicted_page = -1;

    bool pos_test_ran = false;
    bool pos_test_ok = false;
    int32_t pos_test_rc = -1;
    int32_t pos_test_vocab = 0;
    uint64_t pos_test_nonfinite = 0ull;
    std::string pos_test_logits_sha256;
    double pos_test_seconds = 0.0;

    // Stage 2 text-fetch report fields (populated only when `--fetch text`)
    bool stage2_ran = false;
    size_t s2_exclude_pages_count = 0u;
    size_t s2_shelf_candidates_count = 0u;
    size_t s2_always_pages_count = 0u;
    uint32_t s2_probe_batch_limit = 0u;
    uint64_t s2_decode_rows = 0ull;
    uint64_t s2_batches_count = 0ull;
    uint64_t s2_load_events = 0ull;
    x15_mini::Stage2LoadStats s2_all_loads;
    x15_mini::Stage2LoadStats s2_steady_loads;
    uint64_t s2_fetch_bytes = 0ull;
    double s2_fetch_copy_seconds = 0.0;
    double s2_search_seconds = 0.0;
    double s2_probe_decode_seconds = 0.0;
    uint64_t s2_mask_rewrites_count = 0ull;
    uint64_t s2_mask_readback_checks = 0ull;
    uint64_t s2_kv_readback_checks = 0ull;
    uint64_t s2_repeat_layer_probe_hits = 0ull;
    uint64_t s2_split_reuploads_reapplied = 0ull;
    std::string s2_fetch_loads_file;
    std::string s2_fetch_loads_sha256;
    std::string s2_dump_visible_file;
    std::string s2_dump_visible_sha256;
    size_t s2_dump_visible_row_bytes = 0u;
    x15_mini::Stage2FaultState s2_fault_state;

    // Stage 3 unified-pool report fields (populated only when `--fetch pool`)
    bool stage3_ran = false;
    uint64_t s3_graduated_pages = 0ull;
    uint64_t s3_pinned_pages = 0ull;
    uint64_t s3_decode_rows = 0ull;
    uint64_t s3_prefill_loads_total = 0ull;
    x15_mini::Stage2LoadStats s3_all_loads;
    x15_mini::Stage2LoadStats s3_steady_loads;
    std::vector<uint64_t> s3_layer_loads_total;
    uint64_t s3_pool_load_bytes = 0ull;
    double s3_copy_seconds = 0.0;
    double s3_search_seconds = 0.0;
    double s3_kmean_seconds = 0.0;
    double s3_q_read_seconds = 0.0;
    double s3_probe_decode_seconds = 0.0;
    double s3_audit_seconds = 0.0;
    uint64_t s3_mask_checks_count = 0ull;
    uint64_t s3_mask_split_rechecks_count = 0ull;
    uint64_t s3_kv_spot_check_rounds = 0ull;
    uint64_t s3_kv_spot_checks_count = 0ull;
    uint64_t s3_causality_checks_count = 0ull;
    uint64_t s3_future_leak_count = 0ull;
    std::string s3_fetch_loads_file;
    std::string s3_fetch_loads_sha256;
    std::string s3_fetch_ms_file;
    std::string s3_fetch_ms_sha256;
    uint64_t s3_fetch_ms_rows = 0ull;
    std::string s3_residency_file;
    std::string s3_residency_sha256;
    std::string s3_search_top_file;
    std::string s3_search_top_sha256;
    std::vector<x15_mini::PoolQDumpFileEntry> s3_q_dump_files;
    x15_mini::PoolFaultState s3_fault_state;

    // Stage 3.5 prefill-time text retrieval report fields (populated only when `--read-fetch text`)
    bool s3_read_fetch_ran = false;
    uint64_t s3_rf_batches_count = 0ull;
    double s3_rf_merged_mean = 0.0;
    uint64_t s3_rf_merged_max = 0ull;
    uint64_t s3_rf_dropped_total = 0ull;
    uint64_t s3_rf_loads_total = 0ull;
    uint64_t s3_rf_layer_pages_loaded_total = 0ull;
    double s3_rf_search_seconds = 0.0;
    double s3_rf_copy_seconds = 0.0;
    std::string s3_read_loads_file;
    std::string s3_read_loads_sha256;
    std::string s3_read_residency_file;
    std::string s3_read_residency_sha256;

    // Stage 4 multi-question report fields (populated only when `--ask-file` is provided)
    bool stage4_ran = false;
    std::string s4_ask_file_sha256;
    std::string s4_ask_stops_sha256;
    std::string s4_ask_json_file;
    std::string s4_ask_json_sha256;
    size_t s4_total_questions = 0u;
    size_t s4_completed_questions = 0u;
    bool s4_timed_out = false;
    uint64_t s4_restores_total = 0ull;
    uint64_t s4_restores_checked = 0ull;
    double s4_ask_seconds = 0.0;
    x15_mini::AskFaultState s4_fault_state;

    // Stage 3/4 2-tier RAM+SSD shelf telemetry (populated when `stage3_ran`)
    bool s3_shelf_ssd_used = false;
    uint64_t s3_shelf_ram_limit_bytes = 0ull;
    x15_mini::ShelfTieredStats s3_shelf_stats;
    x15_mini::StepWaitSummary s3_shelf_step_wait;
    std::vector<std::string> s3_shelf_warnings;

    // Stage 7 post-prefill session save/load/inplace report fields (omitted when inactive)
    bool session_ran = false;
    std::string session_mode;  // "save" | "load" | "inplace"
    std::string session_dir;
    x15_session::SessionFileSizes session_file_sizes;
    double session_save_seconds = 0.0;
    double session_load_seconds = 0.0;
    uint64_t session_pages_in_ram = 0ull;        // e9b: pages copied from pages.bin into the RAM shelf on resume
    double session_pages_in_ram_seconds = 0.0;
    x15_session::SessionRestoreVerifyStats session_verify;
    x15_session::ShrinkReport session_shrink;    // pool_to stays 0 unless `--session-shrink-pool 1`
    bool session_preserve_prefill_shelf_stats = false;
    bool session_prefill_ssd_active = false;
    uint64_t session_prefill_stored_bytes = 0ull;
    uint64_t session_prefill_ram_limit_bytes = 0ull;
    x15_mini::ShelfTieredStats session_prefill_shelf_stats;

    // e9 batched GPU copy telemetry (emitted in mini.json ONLY when `--copy-batch 1`)
    bool copy_batch_active = false;
    int32_t copy_batch_staging_mib = 0;
    bool copy_batch_pinned = false;
    x15_copy::GpuBatchWriter::Stats copy_batch_stats;

    // e8 position squeeze telemetry (emitted in mini.json ONLY when `Dmax > T2`)
    bool pos_squeeze_active = false;
    x15_mini::PosSqueezeStats pos_squeeze_stats;
};

std::string build_mini_json(
    const MiniArgs & args,
    uint64_t effective_probe_end,
    const std::vector<int32_t> & attn_layers,
    const RunReport & rep
) {
    std::ostringstream js;
    js << "{"
       << "\"schema\":\"X15-MINI-v1\","
       << "\"status\":" << json_string(rep.status) << ","
       << "\"error\":" << (rep.error.empty() ? "null" : json_string(rep.error)) << ","
       << "\"args\":{"
       << "\"model\":" << json_string(args.model_path) << ","
       << "\"tokens\":" << json_string(args.tokens_path) << ","
       << "\"probe_tokens\":" << (args.probe_tokens_path.empty() ? "null" : json_string(args.probe_tokens_path)) << ","
       << "\"prefix\":" << args.prefix << ","
       << "\"probe_end\":" << effective_probe_end << ","
       << "\"ctx\":" << args.ctx_req << ","
       << "\"ctx_actual\":" << rep.ctx_actual << ","
       << "\"batch\":" << args.batch << ","
       << "\"chunk\":" << args.chunk << ","
       << "\"window_pages\":" << args.window_pages << ","
       << "\"scaffold_file\":" << (args.scaffold_file.empty() ? "null" : json_string(args.scaffold_file)) << ","
       << "\"fetch_slots\":" << args.fetch_slots << ","
       << "\"device\":" << json_string(args.device) << ","
       << "\"ngl\":" << args.ngl << ","
       << "\"threads\":" << (args.has_threads ? std::to_string(args.threads) : "null") << ","
       << "\"threads_actual\":" << rep.threads_actual << ","
       << "\"threads_batch_actual\":" << rep.threads_batch_actual << ","
       << "\"out\":" << json_string(args.out_dir) << ","
       << "\"pos_test\":" << (args.has_pos_test ? std::to_string(args.pos_test) : "null") << ","
       << "\"time_limit_s\":" << (args.has_time_limit ? json_double(args.time_limit_s) : "null") << ","
       << "\"fault\":" << (args.fault.empty() ? "null" : json_string(args.fault)) << ","
       << "\"fetch\":" << json_string(args.fetch_mode) << ",";
    if (args.fetch_mode == "text") {
        js << "\"text_m\":" << args.text_m << ","
           << "\"text_lo\":" << args.text_lo << ","
           << "\"text_cap\":" << args.text_cap << ","
           << "\"exclude_pages\":" << (args.exclude_pages_spec.empty() ? "null" : json_string(args.exclude_pages_spec)) << ","
           << "\"dump_visible\":" << (args.dump_visible_path.empty() ? "null" : json_string(args.dump_visible_path)) << ","
           << "\"probe_batch\":" << (args.has_probe_batch ? std::to_string(args.probe_batch) : "null") << ",";
    } else if (args.fetch_mode == "pool") {
        js << "\"pool_pages\":" << args.pool_pages << ","
           << "\"pool_insert_recent\":" << (args.pool_insert_recent ? "true" : "false") << ","
           << "\"search\":" << json_string(x15_mini::pool_search_mode_name(args.pool_search_mode)) << ","
           << "\"attn_m\":" << args.attn_m << ","
           << "\"text_m\":" << args.text_m << ","
           << "\"text_lo\":" << args.text_lo << ","
           << "\"freeze_window\":" << (args.freeze_window ? "true" : "false") << ","
           << "\"dump_residency\":" << (args.dump_residency ? "true" : "false") << ","
           << "\"dump_q\":" << (args.dump_q ? "true" : "false") << ","
           << "\"audit\":" << json_string(x15_mini::pool_audit_mode_name(args.audit_mode)) << ","
           << "\"read_fetch\":" << json_string(x15_mini::pool_read_fetch_mode_name(args.read_fetch_mode)) << ","
           << "\"read_text_m\":" << args.read_text_m << ","
           << "\"read_text_lo\":" << args.read_text_lo << ","
           << "\"shelf_ssd_path\":" << (args.shelf_ssd_path.empty() ? "null" : json_string(args.shelf_ssd_path)) << ","
           << "\"shelf_ram_limit_gib\":" << json_double(args.shelf_ram_limit_gib) << ","
           << "\"shelf_max_write_gib\":" << json_double(args.shelf_max_write_gib) << ","
           << "\"shelf_keep\":" << (args.shelf_keep ? "true" : "false") << ","
           << "\"exclude_pages\":" << (args.exclude_pages_spec.empty() ? "null" : json_string(args.exclude_pages_spec)) << ","
           << "\"probe_batch\":" << (args.has_probe_batch ? std::to_string(args.probe_batch) : "null") << ",";
        if (args.ask_stdin) {
            js << "\"ask_stdin\":true,\"ask_max_cells\":" << args.ask_max_cells << ",";
        }
        if (args.uses_ask()) {
            js << "\"ask_file\":" << json_string(args.ask_stdin ? std::string("(stdin)") : args.ask_file) << ","
               << "\"ask_stops\":" << (args.ask_stops_path.empty() ? "null" : json_string(args.ask_stops_path)) << ","
               << "\"ask_limit_s\":" << json_double(args.ask_limit_s) << ","
               << "\"ask_batch_nosearch\":" << (args.ask_batch_nosearch ? "true" : "false") << ",";
            if (args.has_nonzero_ask_sampling()) {
                js << "\"ask_top_k\":" << args.ask_top_k << ","
                   << "\"ask_min_p\":" << json_double(args.ask_min_p) << ","
                   << "\"ask_presence_penalty\":" << json_double(args.ask_presence_penalty) << ",";
            }
            if (args.mtp_draft > 0) {
                js << "\"mtp_draft\":" << args.mtp_draft << ",";
                if (args.mtp_accept_ratio > 0.0) {
                    js << "\"mtp_accept_ratio\":" << json_double(args.mtp_accept_ratio) << ",";
                }
                if (args.mtp_chain) {
                    js << "\"mtp_chain\":true,";
                }
                if (!args.mtp_vocab_file.empty()) {
                    js << "\"mtp_vocab_file\":" << json_string(args.mtp_vocab_file) << ",\"mtp_vocab_sha256\":"
                       << json_string(sha256_file(args.mtp_vocab_file)) << ",";
                }
                if (args.mtp_lookup_min > 0u) {
                    js << "\"mtp_lookup_min\":" << args.mtp_lookup_min << ",";
                }
                if (args.mtp_probe) {
                    js << "\"mtp_probe\":true,";
                }
            }
        }
        if (args.has_any_session_flag()) {
            js << "\"session_save\":" << (args.session_save_dir.empty() ? "null" : json_string(args.session_save_dir)) << ","
               << "\"session_load\":" << (args.session_load_dir.empty() ? "null" : json_string(args.session_load_dir)) << ","
               << "\"session_reload_inplace\":" << (args.session_reload_inplace ? "true" : "false") << ","
               << "\"session_min_free_gib\":" << json_double(args.session_min_free_gib) << ",";
            if (args.session_shrink_pool) {
                js << "\"session_shrink_pool\":true,";
            }
            if (args.session_other_dll) {
                js << "\"session_other_dll\":true,";
            }
        }
        if (args.attn_rerank_pages > 0) {
            js << "\"attn_rerank_pages\":" << args.attn_rerank_pages << ",";
        }
        if (args.copy_batch) {
            js << "\"copy_batch\":true,"
               << "\"copy_batch_mib\":" << args.copy_batch_mib << ",";
        }
        if (args.pos_squeeze_enabled()) {
            js << "\"pos_squeeze_max\":" << args.pos_squeeze_max << ","
               << "\"pos_squeeze_t1\":" << args.pos_squeeze_t1 << ","
               << "\"pos_squeeze_t2\":" << args.pos_squeeze_t2 << ",";
        }
    }
    js << "\"dll_dir\":" << json_string(args.dll_dir) << ","
       << "\"manifest\":" << json_string(args.manifest) << ","
       << "\"expected_attn_layers\":[";
    for (size_t i = 0; i < attn_layers.size(); i++) {
        if (i) js << ',';
        js << attn_layers[i];
    }
    js << "],\"expect_recurrent_layers\":" << args.expect_recurrent_layers << "},"
       << "\"model_sha256\":" << (rep.model_sha256.empty() ? "null" : json_string(rep.model_sha256)) << ","
       << "\"tokens_sha256\":" << (rep.tokens_sha256.empty() ? "null" : json_string(rep.tokens_sha256)) << ","
       << "\"probe_tokens_sha256\":" << (rep.probe_tokens_sha256.empty() ? "null" : json_string(rep.probe_tokens_sha256)) << ","
       << "\"scaffold_file_sha256\":" << (rep.scaffold_file_sha256.empty() ? "null" : json_string(rep.scaffold_file_sha256)) << ","
       << "\"dll_manifest_sha256\":" << (rep.dll_info.manifest_sha256.empty() ? "null" : json_string(rep.dll_info.manifest_sha256)) << ","
       << "\"dll_hashes\":{";
    for (size_t i = 0; i < rep.dll_info.dll_sha256s.size(); i++) {
        if (i) js << ',';
        js << json_string(rep.dll_info.dll_sha256s[i].first) << ":" << json_string(rep.dll_info.dll_sha256s[i].second);
    }
    js << "},"
       << "\"read_seconds\":" << json_double(rep.read_seconds) << ","
       << "\"read_net_seconds\":" << json_double(rep.read_net_seconds) << ","
       << "\"prefill_decode_seconds\":" << json_double(rep.prefill_decode_seconds) << ","
       << "\"probe_score_seconds\":" << json_double(rep.probe_score_seconds) << ","
       << "\"total_seconds\":" << json_double(rep.total_seconds) << ","
       << "\"words_per_second\":"
       << (rep.words_per_second_is_null ? std::string("null") : json_double(rep.words_per_second)) << ","
       << "\"evicted_pages\":" << rep.evicted_pages << ","
       << "\"eviction_events\":" << rep.eviction_events << ","
       << "\"evict_seconds\":" << json_double(rep.evict_seconds) << ","
       << "\"evict_bytes\":" << rep.evict_bytes << ","
       << "\"kv_bytes\":" << rep.kv_bytes << ","
       << "\"shelf_bytes\":" << rep.shelf_bytes << ","
       << "\"rss_peak\":" << json_double(rep.rss_peak_mib) << ","
       << "\"rss_peak_bytes\":" << rep.rss_peak_bytes << ","
       << "\"recurrent_sha256\":" << (rep.recurrent_sha256.empty() ? "null" : json_string(rep.recurrent_sha256)) << ","
       << "\"recurrent_state_bytes\":" << rep.recurrent_state_bytes << ","
       << "\"shelf_sha256\":" << (rep.shelf_sha256.empty() ? "null" : json_string(rep.shelf_sha256)) << ","
       << "\"checks\":{"
       << "\"slot_batches_verified\":" << rep.slot_batches_verified << ","
       << "\"mask_batches_verified\":" << rep.mask_batches_verified << ","
       << "\"kv_tensors_verified\":" << rep.kv_tensors_verified << ","
       << "\"recurrent_invariance_checks\":" << rep.recurrent_invariance_checks << ","
       << "\"shelf_readback_checks\":" << rep.shelf_readback_checks << ","
       << "\"seq_rm_calls\":" << rep.seq_rm_calls << ","
       << "\"fetch_slots_reserved_tokens\":" << rep.fetch_slots_reserved_tokens
       << "},"
       << "\"fault_injected\":" << (rep.fault_injected ? "true" : "false") << ","
       << "\"fault_evicted_page\":" << (rep.fault_injected ? std::to_string(rep.fault_evicted_page) : "null") << ","
       << "\"probe_nll_file\":" << (rep.has_probe_result ? json_string(rep.probe_nll_file) : "null") << ","
       << "\"probe_target_count\":" << rep.probe_target_count << ","
       << "\"probe_mean_nll\":" << (rep.has_probe_result ? json_double(rep.probe_mean_nll) : "null") << ","
       << "\"probe_nll_values_sha256\":" << (rep.has_probe_result ? json_string(rep.probe_nll_values_sha256) : "null") << ","
       << "\"pos_test\":";
    if (!rep.pos_test_ran) {
        js << "null";
    } else {
        js << "{"
           << "\"requested_pos\":" << args.pos_test << ","
           << "\"ok\":" << (rep.pos_test_ok ? "true" : "false") << ","
           << "\"decode_rc\":" << rep.pos_test_rc << ","
           << "\"vocab_size\":" << rep.pos_test_vocab << ","
           << "\"nonfinite_count\":" << rep.pos_test_nonfinite << ","
           << "\"logits_sha256\":" << (rep.pos_test_logits_sha256.empty() ? "null" : json_string(rep.pos_test_logits_sha256)) << ","
           << "\"seconds\":" << json_double(rep.pos_test_seconds)
           << "}";
    }
    if (rep.stage2_ran) {
        js << ",\"stage2_fetch\":{"
           << "\"mode\":\"text\","
           << "\"text_m\":" << args.text_m << ","
           << "\"text_lo\":" << args.text_lo << ","
           << "\"text_hi\":7,"
           << "\"text_cap\":" << args.text_cap << ","
           << "\"fetch_slots\":" << args.fetch_slots << ","
           << "\"probe_batch_limit\":" << rep.s2_probe_batch_limit << ","
           << "\"exclude_pages_count\":" << rep.s2_exclude_pages_count << ","
           << "\"shelf_candidate_pages_count\":" << rep.s2_shelf_candidates_count << ","
           << "\"always_pages_count\":" << rep.s2_always_pages_count << ","
           << "\"decode_rows\":" << rep.s2_decode_rows << ","
           << "\"batches_count\":" << rep.s2_batches_count << ","
           << "\"load_events\":" << rep.s2_load_events << ","
           << "\"layer_pages_loaded_total\":" << rep.s2_all_loads.total << ","
           << "\"layer_pages_per_token_mean\":" << json_double(rep.s2_all_loads.mean) << ","
           << "\"layer_pages_per_token_p50\":" << json_double(rep.s2_all_loads.p50) << ","
           << "\"layer_pages_per_token_p95\":" << json_double(rep.s2_all_loads.p95) << ","
           << "\"layer_pages_per_token_p99\":" << json_double(rep.s2_all_loads.p99) << ","
           << "\"layer_pages_per_token_max\":" << rep.s2_all_loads.max_val << ","
           << "\"steady_start_row\":257,"
           << "\"steady_rows_count\":" << rep.s2_steady_loads.count << ","
           << "\"steady_layer_pages_loaded_total\":" << rep.s2_steady_loads.total << ","
           << "\"steady_layer_pages_per_token_mean\":" << json_double(rep.s2_steady_loads.mean) << ","
           << "\"steady_layer_pages_per_token_p50\":" << json_double(rep.s2_steady_loads.p50) << ","
           << "\"steady_layer_pages_per_token_p95\":" << json_double(rep.s2_steady_loads.p95) << ","
           << "\"steady_layer_pages_per_token_p99\":" << json_double(rep.s2_steady_loads.p99) << ","
           << "\"steady_layer_pages_per_token_max\":" << rep.s2_steady_loads.max_val << ","
           << "\"fetch_bytes\":" << rep.s2_fetch_bytes << ","
           << "\"fetch_copy_seconds\":" << json_double(rep.s2_fetch_copy_seconds) << ","
           << "\"search_seconds\":" << json_double(rep.s2_search_seconds) << ","
           << "\"probe_decode_seconds\":" << json_double(rep.s2_probe_decode_seconds) << ","
           << "\"mask_rewrites_count\":" << rep.s2_mask_rewrites_count << ","
           << "\"mask_readback_checks\":" << rep.s2_mask_readback_checks << ","
           << "\"kv_readback_checks\":" << rep.s2_kv_readback_checks << ","
           << "\"repeat_layer_probe_hits\":" << rep.s2_repeat_layer_probe_hits << ","
           << "\"split_reuploads_reapplied\":" << rep.s2_split_reuploads_reapplied << ","
           << "\"fetch_loads_file\":" << (rep.s2_fetch_loads_file.empty() ? "null" : json_string(rep.s2_fetch_loads_file)) << ","
           << "\"fetch_loads_sha256\":" << (rep.s2_fetch_loads_sha256.empty() ? "null" : json_string(rep.s2_fetch_loads_sha256)) << ","
           << "\"dump_visible_file\":" << (rep.s2_dump_visible_file.empty() ? "null" : json_string(rep.s2_dump_visible_file)) << ","
           << "\"dump_visible_sha256\":" << (rep.s2_dump_visible_sha256.empty() ? "null" : json_string(rep.s2_dump_visible_sha256)) << ","
           << "\"dump_visible_row_bytes\":" << rep.s2_dump_visible_row_bytes << ","
           << "\"fault_injected\":" << (rep.s2_fault_state.injected ? "true" : "false") << ","
           << "\"fault_target_page\":" << (rep.s2_fault_state.injected ? std::to_string(rep.s2_fault_state.target_page) : "null") << ","
           << "\"fault_swapped_with_page\":" << ((rep.s2_fault_state.injected && rep.s2_fault_state.swapped_with_page >= 0) ? std::to_string(rep.s2_fault_state.swapped_with_page) : "null")
           << "}";
    }
    if (rep.stage3_ran) {
        js << ",\"pool\":{"
           << "\"pool_pages\":" << args.pool_pages << ","
           << "\"pool_insert_recent\":" << (args.pool_insert_recent ? "true" : "false") << ","
           << "\"search\":" << json_string(x15_mini::pool_search_mode_name(args.pool_search_mode)) << ","
           << "\"attn_m\":" << args.attn_m << ","
           << "\"text_m\":" << args.text_m << ","
           << "\"text_lo\":" << args.text_lo << ","
           << "\"text_hi\":7,"
           << "\"freeze_window\":" << (args.freeze_window ? "true" : "false") << ","
           << "\"dump_residency\":" << (args.dump_residency ? "true" : "false") << ","
           << "\"dump_q\":" << (args.dump_q ? "true" : "false") << ","
           << "\"audit\":" << json_string(x15_mini::pool_audit_mode_name(args.audit_mode)) << ","
           << "\"graduated_pages\":" << rep.s3_graduated_pages << ","
           << "\"pinned_pages_count\":" << rep.s3_pinned_pages << ","
           << "\"decode_rows\":" << rep.s3_decode_rows << ","
           << "\"prefill_layer_pages_loaded_total\":" << rep.s3_prefill_loads_total << ","
           << "\"layer_pages_loaded_total\":" << rep.s3_all_loads.total << ","
           << "\"total_layer_pages_loaded_incl_prefill\":" << (rep.s3_prefill_loads_total + rep.s3_all_loads.total) << ","
           << "\"layer_pages_per_token_mean\":" << json_double(rep.s3_all_loads.mean) << ","
           << "\"layer_pages_per_token_p50\":" << json_double(rep.s3_all_loads.p50) << ","
           << "\"layer_pages_per_token_p95\":" << json_double(rep.s3_all_loads.p95) << ","
           << "\"layer_pages_per_token_p99\":" << json_double(rep.s3_all_loads.p99) << ","
           << "\"layer_pages_per_token_max\":" << rep.s3_all_loads.max_val << ","
           << "\"steady_start_row\":256,"
           << "\"steady_rows_count\":" << rep.s3_steady_loads.count << ","
           << "\"steady_layer_pages_loaded_total\":" << rep.s3_steady_loads.total << ","
           << "\"steady_layer_pages_per_token_mean\":" << json_double(rep.s3_steady_loads.mean) << ","
           << "\"steady_layer_pages_per_token_p50\":" << json_double(rep.s3_steady_loads.p50) << ","
           << "\"steady_layer_pages_per_token_p95\":" << json_double(rep.s3_steady_loads.p95) << ","
           << "\"steady_layer_pages_per_token_p99\":" << json_double(rep.s3_steady_loads.p99) << ","
           << "\"steady_layer_pages_per_token_max\":" << rep.s3_steady_loads.max_val << ","
           << "\"layer_loads_total\":[";
        for (size_t i = 0; i < rep.s3_layer_loads_total.size(); i++) {
            if (i) js << ',';
            js << rep.s3_layer_loads_total[i];
        }
        js << "],\"pool_load_bytes\":" << rep.s3_pool_load_bytes << ","
           << "\"copy_seconds\":" << json_double(rep.s3_copy_seconds) << ","
           << "\"search_seconds\":" << json_double(rep.s3_search_seconds) << ","
           << "\"kmean_seconds\":" << json_double(rep.s3_kmean_seconds) << ","
           << "\"q_read_seconds\":" << json_double(rep.s3_q_read_seconds) << ","
           << "\"probe_decode_seconds\":" << json_double(rep.s3_probe_decode_seconds) << ","
           << "\"audit_seconds\":" << json_double(rep.s3_audit_seconds) << ","
           << "\"mask_writes_count\":0,"
           << "\"mask_checks_count\":" << rep.s3_mask_checks_count << ","
           << "\"mask_split_rechecks_count\":" << rep.s3_mask_split_rechecks_count << ","
           << "\"kv_spot_check_rounds\":" << rep.s3_kv_spot_check_rounds << ","
           << "\"kv_spot_checks_count\":" << rep.s3_kv_spot_checks_count << ","
           << "\"causality_checks_count\":" << rep.s3_causality_checks_count << ","
           << "\"future_leak_count\":" << rep.s3_future_leak_count << ","
           << "\"fetch_loads_file\":" << (rep.s3_fetch_loads_file.empty() ? "null" : json_string(rep.s3_fetch_loads_file)) << ","
           << "\"fetch_loads_sha256\":" << (rep.s3_fetch_loads_sha256.empty() ? "null" : json_string(rep.s3_fetch_loads_sha256)) << ","
           << "\"fetch_ms_file\":" << (rep.s3_fetch_ms_file.empty() ? "null" : json_string(rep.s3_fetch_ms_file)) << ","
           << "\"fetch_ms_sha256\":" << (rep.s3_fetch_ms_sha256.empty() ? "null" : json_string(rep.s3_fetch_ms_sha256)) << ","
           << "\"fetch_ms_shape\":[" << rep.s3_fetch_ms_rows << ",5],"
           << "\"residency_file\":" << (rep.s3_residency_file.empty() ? "null" : json_string(rep.s3_residency_file)) << ","
           << "\"residency_sha256\":" << (rep.s3_residency_sha256.empty() ? "null" : json_string(rep.s3_residency_sha256)) << ","
           << "\"residency_shape\":[" << rep.s3_decode_rows << "," << attn_layers.size() << "," << args.pool_pages << "],"
           << "\"search_top_file\":" << (rep.s3_search_top_file.empty() ? "null" : json_string(rep.s3_search_top_file)) << ","
           << "\"search_top_sha256\":" << (rep.s3_search_top_sha256.empty() ? "null" : json_string(rep.s3_search_top_sha256)) << ","
           << "\"search_top_shape\":[" << attn_layers.size() << "," << rep.s3_decode_rows << "," << args.attn_m << "],"
           << "\"q_dump_files\":[";
        for (size_t i = 0; i < rep.s3_q_dump_files.size(); i++) {
            if (i) js << ',';
            js << "{\"layer\":" << rep.s3_q_dump_files[i].layer
               << ",\"file\":" << json_string(rep.s3_q_dump_files[i].file)
               << ",\"bytes\":" << rep.s3_q_dump_files[i].bytes
               << ",\"sha256\":" << json_string(rep.s3_q_dump_files[i].sha256) << "}";
        }
        js << "],\"fault_injected\":" << (rep.s3_fault_state.injected ? "true" : "false") << ","
           << "\"fault_layer\":" << (rep.s3_fault_state.injected ? std::to_string(rep.s3_fault_state.layer) : "null") << ","
           << "\"fault_slot\":" << (rep.s3_fault_state.injected ? std::to_string(rep.s3_fault_state.slot) : "null") << ","
           << "\"fault_page\":" << (rep.s3_fault_state.injected ? std::to_string(rep.s3_fault_state.page) : "null") << ","
           << "\"fault_alt_page\":" << (rep.s3_fault_state.injected ? std::to_string(rep.s3_fault_state.alt_page) : "null")
           << "}"
           << ",\"shelf\":{"
           << "\"ssd_used\":" << (rep.s3_shelf_ssd_used ? "true" : "false") << ","
           << "\"ssd_path\":" << (args.shelf_ssd_path.empty() ? "null" : json_string(args.shelf_ssd_path)) << ","
           << "\"ram_limit_bytes\":" << rep.s3_shelf_ram_limit_bytes << ","
           << "\"max_write_bytes\":" << args.shelf_max_write_bytes << ","
           << "\"keep_ssd_file\":" << (args.shelf_keep ? "true" : "false") << ","
           << "\"ssd_bytes_written\":" << rep.s3_shelf_stats.ssd_physical_bytes_written << ","
           << "\"ssd_bytes_read\":" << rep.s3_shelf_stats.ssd_physical_bytes_read << ","
           << "\"ssd_logical_bytes_written\":" << rep.s3_shelf_stats.ssd_logical_bytes_written << ","
           << "\"ssd_logical_bytes_read\":" << rep.s3_shelf_stats.ssd_logical_bytes_read << ","
           << "\"ram_hit_rate\":" << json_double(rep.s3_shelf_stats.ram_hit_rate()) << ","
           << "\"fetch_calls\":" << rep.s3_shelf_stats.fetch_calls << ","
           << "\"fetch_requests\":" << rep.s3_shelf_stats.fetch_requests << ","
           << "\"ram_hits\":" << rep.s3_shelf_stats.ram_hits << ","
           << "\"ssd_reads\":" << rep.s3_shelf_stats.ssd_reads << ","
           << "\"ram_evictions\":" << rep.s3_shelf_stats.ram_evictions << ","
           << "\"checksum_verified\":" << rep.s3_shelf_stats.checksum_verified << ","
           << "\"checksum_retries\":" << rep.s3_shelf_stats.checksum_retries << ","
           << "\"checksum_failures\":" << rep.s3_shelf_stats.checksum_failures << ","
           << "\"fetch_seconds\":" << json_double(rep.s3_shelf_stats.fetch_seconds) << ","
           << "\"ssd_read_seconds\":" << json_double(rep.s3_shelf_stats.ssd_read_seconds) << ","
           << "\"step_wait_count\":" << rep.s3_shelf_step_wait.count << ","
           << "\"step_wait_ms_mean\":" << json_double(rep.s3_shelf_step_wait.mean_ms) << ","
           << "\"step_wait_ms_p95\":" << json_double(rep.s3_shelf_step_wait.p95_ms) << ","
           << "\"step_wait_ms_max\":" << json_double(rep.s3_shelf_step_wait.max_ms) << ","
           << "\"nonzero_step_wait_count\":" << rep.s3_shelf_step_wait.nonzero_count << ","
           << "\"nonzero_step_wait_ms_mean\":" << json_double(rep.s3_shelf_step_wait.nonzero_mean_ms) << ","
           << "\"nonzero_step_wait_ms_p95\":" << json_double(rep.s3_shelf_step_wait.nonzero_p95_ms) << ","
           << "\"nonzero_step_wait_ms_max\":" << json_double(rep.s3_shelf_step_wait.nonzero_max_ms) << ","
           << "\"warnings\":[";
        for (size_t i = 0; i < rep.s3_shelf_warnings.size(); i++) {
            if (i) js << ',';
            js << json_string(rep.s3_shelf_warnings[i]);
        }
        js << "]}";
    }
    if (rep.s3_read_fetch_ran) {
        js << ",\"read_fetch\":{"
           << "\"mode\":\"text\","
           << "\"read_text_m\":" << args.read_text_m << ","
           << "\"read_text_lo\":" << args.read_text_lo << ","
           << "\"read_text_hi\":7,"
           << "\"batches_count\":" << rep.s3_rf_batches_count << ","
           << "\"merged_pages_mean\":" << json_double(rep.s3_rf_merged_mean) << ","
           << "\"merged_pages_max\":" << rep.s3_rf_merged_max << ","
           << "\"dropped_pages_total\":" << rep.s3_rf_dropped_total << ","
           << "\"loads_total\":" << rep.s3_rf_loads_total << ","
           << "\"layer_pages_loaded_total\":" << rep.s3_rf_layer_pages_loaded_total << ","
           << "\"search_seconds\":" << json_double(rep.s3_rf_search_seconds) << ","
           << "\"copy_seconds\":" << json_double(rep.s3_rf_copy_seconds) << ","
           << "\"read_loads_file\":" << (rep.s3_read_loads_file.empty() ? "null" : json_string(rep.s3_read_loads_file)) << ","
           << "\"read_loads_sha256\":" << (rep.s3_read_loads_sha256.empty() ? "null" : json_string(rep.s3_read_loads_sha256)) << ","
           << "\"read_residency_file\":" << (rep.s3_read_residency_file.empty() ? "null" : json_string(rep.s3_read_residency_file)) << ","
           << "\"read_residency_sha256\":" << (rep.s3_read_residency_sha256.empty() ? "null" : json_string(rep.s3_read_residency_sha256)) << ","
           << "\"read_residency_shape\":";
        if (rep.s3_read_residency_file.empty()) {
            js << "null";
        } else {
            js << "[" << rep.s3_rf_batches_count << "," << args.pool_pages << "]";
        }
        js << "}";
    }
    if (rep.stage4_ran) {
        js << ",\"ask\":{"
           << "\"schema\":\"X15-ASK-v1\","
           << "\"ask_file\":" << json_string(args.ask_stdin ? std::string("(stdin)") : args.ask_file) << ","
           << "\"ask_file_sha256\":" << (rep.s4_ask_file_sha256.empty() ? "null" : json_string(rep.s4_ask_file_sha256)) << ","
           << "\"ask_stops_file\":" << (args.ask_stops_path.empty() ? "null" : json_string(args.ask_stops_path)) << ","
           << "\"ask_stops_sha256\":" << (rep.s4_ask_stops_sha256.empty() ? "null" : json_string(rep.s4_ask_stops_sha256)) << ","
           << "\"ask_limit_s\":" << json_double(args.ask_limit_s) << ","
           << "\"ask_batch_nosearch\":" << (args.ask_batch_nosearch ? "true" : "false") << ",";
        if (args.has_nonzero_ask_sampling()) {
            js << "\"ask_top_k\":" << args.ask_top_k << ","
               << "\"ask_min_p\":" << json_double(args.ask_min_p) << ","
               << "\"ask_presence_penalty\":" << json_double(args.ask_presence_penalty) << ",";
        }
        if (args.mtp_draft > 0) {
            js << "\"mtp_draft\":" << args.mtp_draft << ",";
        }
        js << "\"ask_json_file\":" << (rep.s4_ask_json_file.empty() ? "null" : json_string(rep.s4_ask_json_file)) << ","
           << "\"ask_json_sha256\":" << (rep.s4_ask_json_sha256.empty() ? "null" : json_string(rep.s4_ask_json_sha256)) << ","
           << "\"total_questions\":" << rep.s4_total_questions << ","
           << "\"completed_questions\":" << rep.s4_completed_questions << ","
           << "\"timed_out\":" << (rep.s4_timed_out ? "true" : "false") << ","
           << "\"restores_total\":" << rep.s4_restores_total << ","
           << "\"restores_checked\":" << rep.s4_restores_checked << ","
           << "\"ask_seconds\":" << json_double(rep.s4_ask_seconds) << ","
           << "\"fault_injected\":" << (rep.s4_fault_state.injected ? "true" : "false") << ","
           << "\"fault_kind\":" << (rep.s4_fault_state.injected ? json_string(rep.s4_fault_state.kind) : "null") << ","
           << "\"fault_layer\":" << ((rep.s4_fault_state.injected && rep.s4_fault_state.layer >= 0) ? std::to_string(rep.s4_fault_state.layer) : "null") << ","
           << "\"fault_slot\":" << ((rep.s4_fault_state.injected && rep.s4_fault_state.slot >= 0) ? std::to_string(rep.s4_fault_state.slot) : "null")
           << "}";
    }
    if (rep.session_ran) {
        js << ",\"session\":{"
           << "\"schema\":" << json_string(x15_session::kSessionSchema) << ","
           << "\"mode\":" << json_string(rep.session_mode) << ","
           << "\"dir\":" << (rep.session_dir.empty() ? std::string("null") : json_string(rep.session_dir)) << ","
           << "\"file_sizes\":{"
           << "\"cells_bin\":" << rep.session_file_sizes.cells_bin << ","
           << "\"pages_bin\":" << rep.session_file_sizes.pages_bin << ","
           << "\"pages_meta\":" << rep.session_file_sizes.pages_meta << ","
           << "\"kmean_f32\":" << rep.session_file_sizes.kmean_f32 << ","
           << "\"state_bin\":" << rep.session_file_sizes.state_bin << ","
           << "\"tokens_i32\":" << rep.session_file_sizes.tokens_i32 << ","
           << "\"session_json\":" << rep.session_file_sizes.session_json
           << "},"
           << "\"save_seconds\":" << json_double(rep.session_save_seconds) << ","
           << "\"load_seconds\":" << json_double(rep.session_load_seconds) << ","
           << "\"pages_in_ram\":" << rep.session_pages_in_ram << ","
           << "\"pages_in_ram_seconds\":" << json_double(rep.session_pages_in_ram_seconds) << ","
           << "\"restore_seconds\":" << json_double(rep.session_verify.restore_seconds) << ","
           << "\"verified_pool_slots\":" << rep.session_verify.verified_pool_slots << ","
           << "\"verified_window_cells\":" << rep.session_verify.verified_window_cells << ","
           << "\"verified_recurrent_match\":" << (rep.session_verify.verified_recurrent_match ? "true" : "false") << ","
           << "\"verified_pos_max\":" << rep.session_verify.verified_pos_max;
        if (rep.session_shrink.pool_to > 0u) {
            js << ",\"shrink_pool\":{"
               << "\"from\":" << rep.session_shrink.pool_from << ","
               << "\"to\":" << rep.session_shrink.pool_to << ","
               << "\"pinned\":" << rep.session_shrink.pinned << ","
               << "\"kept_newest\":" << rep.session_shrink.kept_newest << ","
               << "\"dropped\":" << rep.session_shrink.dropped << ","
               << "\"window_cells\":" << rep.session_shrink.window_cells << ","
               << "\"ctx_from\":" << rep.session_shrink.ctx_from << ","
               << "\"ctx_to\":" << rep.session_shrink.ctx_to << "}";
        }
        js << "}";
    }
    if (rep.copy_batch_active) {
        js << ",\"copy_batch\":{"
           << "\"staging_mib\":" << rep.copy_batch_staging_mib << ","
           << "\"pinned\":" << (rep.copy_batch_pinned ? "true" : "false") << ","
           << "\"puts\":" << rep.copy_batch_stats.puts << ","
           << "\"flushes\":" << rep.copy_batch_stats.flushes << ","
           << "\"bytes\":" << rep.copy_batch_stats.bytes << ","
           << "\"put_seconds\":" << json_double(rep.copy_batch_stats.put_seconds) << ","
           << "\"flush_seconds\":" << json_double(rep.copy_batch_stats.flush_seconds)
           << "}";
    }
    if (rep.pos_squeeze_active) {
        js << ",\"pos_squeeze\":{"
           << "\"t1\":" << rep.pos_squeeze_stats.t1 << ","
           << "\"t2\":" << rep.pos_squeeze_stats.t2 << ","
           << "\"dmax\":" << rep.pos_squeeze_stats.dmax << ","
           << "\"s\":" << json_double(rep.pos_squeeze_stats.s) << ","
           << "\"refreshes\":" << rep.pos_squeeze_stats.refreshes << ","
           << "\"slots_rewritten\":" << rep.pos_squeeze_stats.slots_rewritten << ","
           << "\"k_bytes_written\":" << rep.pos_squeeze_stats.k_bytes_written << ","
           << "\"rotate_seconds\":" << json_double(rep.pos_squeeze_stats.rotate_seconds) << ","
           << "\"write_seconds\":" << json_double(rep.pos_squeeze_stats.write_seconds) << ","
           << "\"index_rebuilds\":" << rep.pos_squeeze_stats.index_rebuilds << ","
           << "\"index_pages_replaced\":" << rep.pos_squeeze_stats.index_pages_replaced << ","
           << "\"index_seconds\":" << json_double(rep.pos_squeeze_stats.index_seconds) << ","
           << "\"turned_query_pages\":" << rep.pos_squeeze_stats.turned_query_pages << ","
           << "\"save_unsqueeze_seconds\":" << json_double(rep.pos_squeeze_stats.save_unsqueeze_seconds)
           << "}";
    }
    js << "}\n";
    return js.str();
}

}  // namespace

// LLAMA_ATTN_FOLD: the mask given to the attention node is a repeated copy (computed later in the graph): audit the input it is made from
static struct ggml_tensor * attn_mask_root(struct ggml_tensor * m) {
    while (m && (m->op == GGML_OP_REPEAT || m->op == GGML_OP_RESHAPE) && m->src[0]) m = m->src[0];
    return m;
}
extern "C" bool mini_eval_callback(struct ggml_tensor * t, bool ask, void * user_data) {
    if (!t || !user_data) {
        return false;
    }
    auto * st = static_cast<MiniEvalCallbackState *>(user_data);
    if (!ask) {
        // Only reached when Stage 3 Q-capture returned `true` on a target Q node.
        if (!st->active || st->failed || !st->stage3_pool_active || !st->s3_q_capture_active || !st->s3_q_cap) {
            return false;
        }
        try {
            const double t_q0 = qpc_now_seconds();
            std::string qerr;
            const bool ok = st->s3_q_cap->handle_eval(t, qerr);
            st->s3_q_read_seconds += (qpc_now_seconds() - t_q0);
            if (!ok) {
                st->failed = true;
                st->error_msg = qerr.empty() ? "POOL_Q_EVAL_FAIL" : qerr;
                return false;
            }
            return true;
        } catch (const std::exception & ex) {
            st->failed = true;
            st->error_msg = std::string("POOL_Q_EVAL_EXCEPTION: ") + ex.what();
            return false;
        } catch (...) {
            st->failed = true;
            st->error_msg = "POOL_Q_EVAL_UNKNOWN_EXCEPTION";
            return false;
        }
    }
    if (!st->active || st->failed) {
        return false;
    }
    st->ask_calls_total++;

    if (t->op == GGML_OP_SET_ROWS) {
        struct ggml_tensor * root_cache = nullptr;
        bool is_k = false;
        int32_t il = -1;
        struct ggml_tensor * idxs_tensor = nullptr;
        std::string idxs_name;
        std::string set_rows_err;
        const bool matched = x15_mini::inspect_set_rows_node(
            t, root_cache, is_k, il, idxs_tensor, idxs_name, set_rows_err);
        if (!set_rows_err.empty()) {
            st->failed = true;
            st->error_msg = set_rows_err;
            return false;
        }
        if (matched) {
            std::string err;
            if (root_cache != nullptr) {
                if (!st->tensors.register_or_verify_tensor(root_cache, is_k, il, err)) {
                    st->failed = true;
                    st->error_msg = err;
                    return false;
                }
            }
            if (idxs_tensor != nullptr && (idxs_name == "attn_inp_k_idxs" || idxs_name == "attn_inp_v_idxs")) {
                const bool is_k_idxs = (idxs_name == "attn_inp_k_idxs");
                bool & already = is_k_idxs ? st->k_idxs_verified : st->v_idxs_verified;
                if (!already) {
                    if (idxs_tensor->type != GGML_TYPE_I64 ||
                        idxs_tensor->ne[0] != static_cast<int64_t>(st->cur_n_tokens) ||
                        idxs_tensor->ne[1] != 1 || idxs_tensor->ne[2] != 1 || idxs_tensor->ne[3] != 1 ||
                        !ggml_is_contiguous(idxs_tensor)) {
                        st->failed = true;
                        st->error_msg = "SLOT_IDXS_SHAPE_MISMATCH: " + idxs_name +
                                        " type=" + std::to_string(static_cast<int>(idxs_tensor->type)) +
                                        " ne0=" + std::to_string(idxs_tensor->ne[0]) +
                                        " expected_n_tokens=" + std::to_string(st->cur_n_tokens);
                        return false;
                    }
                    auto & dst_vec = is_k_idxs ? st->got_k_idxs : st->got_v_idxs;
                    dst_vec.resize(static_cast<size_t>(st->cur_n_tokens));
                    ggml_backend_tensor_get(
                        idxs_tensor, dst_vec.data(), 0u, dst_vec.size() * sizeof(int64_t));
                    if (!st->predicted_idxs || st->predicted_idxs->size() != dst_vec.size()) {
                        st->failed = true;
                        st->error_msg = "SLOT_IDXS_INTERNAL: predicted_idxs unavailable";
                        return false;
                    }
                    for (size_t i = 0; i < dst_vec.size(); i++) {
                        if (dst_vec[i] != (*st->predicted_idxs)[i]) {
                            st->failed = true;
                            st->error_msg = "SLOT_IDXS_LIVE_MISMATCH (" + idxs_name + "): item=" +
                                            std::to_string(i) + " predicted=" +
                                            std::to_string((*st->predicted_idxs)[i]) + " actual=" +
                                            std::to_string(dst_vec[i]);
                            return false;
                        }
                    }
                    already = true;
                }
            }
        }
        return false;
    }

    if (t->op == GGML_OP_FLASH_ATTN_EXT) {
        // Cross-check K and V cache root pointers seen by Flash Attention against `SET_ROWS`
        // (rejecting `#` scheduler temporary copy tensors fail-closed per Stage 3 Fix #5).
        for (int sidx = 1; sidx <= 2; sidx++) {
            struct ggml_tensor * src = t->src[sidx];
            if (!src) continue;
            struct ggml_tensor * root = x15_mini::resolve_storage_root(src);
            if (!root) continue;
            bool is_k = false;
            int32_t il = -1;
            const int cls = x15_mini::classify_kv_cache_root_name(root->name, is_k, il);
            if (cls < 0) {
                st->failed = true;
                st->error_msg = "FLASH_ATTN_EXT KV_TEMP_COPY_FORBIDDEN: temporary backend copy '" +
                                std::string(root->name) + "'";
                return false;
            }
            if (cls > 0) {
                std::string err;
                if (!st->tensors.register_or_verify_tensor(root, is_k, il, err)) {
                    st->failed = true;
                    st->error_msg = "FLASH_ATTN_EXT root mismatch: " + err;
                    return false;
                }
            }
        }

        if (st->stage3_pool_active) {
            // Stage 3 (`--fetch pool`): NEVER modifies mask; read-only verification on scheduled decodes.
            // Stage 3 Fix #4: check `mask->data` pointer on EVERY attention layer; if a later split
            // uses a different mask buffer pointer, re-run full read-only mask verification!
            if (st->verify_mask_this_batch) {
                struct ggml_tensor * mask = attn_mask_root(t->src[3]);
                if (!mask || !mask->data || !mask->buffer) {
                    st->failed = true;
                    st->error_msg = "POOL_MASK_SHAPE_FAIL: null mask tensor/data/buffer";
                    return false;
                }
                if (x15_mini::pool_mask_ptr_needs_full_verify(
                        st->mask_verified, st->s3_last_verified_mask_ptr, mask->data)) {
                    const double t_ma0 = qpc_now_seconds();
                    if (mask->type != GGML_TYPE_F16 || !ggml_is_contiguous(mask) ||
                        mask->ne[0] <= 0 || mask->ne[1] < static_cast<int64_t>(st->cur_n_tokens) ||
                        mask->ne[2] != 1 || mask->ne[3] != 1) {
                        st->failed = true;
                        st->error_msg = "POOL_MASK_SHAPE_FAIL: unexpected attn_inp_kq_mask geometry/type";
                        return false;
                    }
                    const size_t n_kv = static_cast<size_t>(mask->ne[0]);
                    const size_t n_rows = static_cast<size_t>(st->cur_n_tokens);
                    const size_t rows_elems = n_kv * n_rows;
                    const size_t rows_bytes = rows_elems * sizeof(uint16_t);
                    if (mask->nb[0] != sizeof(uint16_t) || mask->nb[1] != n_kv * sizeof(uint16_t) ||
                        ggml_nbytes(mask) < rows_bytes) {
                        st->failed = true;
                        st->error_msg = "POOL_MASK_STRIDE_FAIL: unexpected attn_inp_kq_mask strides";
                        return false;
                    }
                    st->mask_scratch.resize(rows_elems);
                    ggml_backend_tensor_get(mask, st->mask_scratch.data(), 0u, rows_bytes);
                    std::string err;
                    if (!st->tracker || !st->batch_positions || !st->predicted_idxs ||
                        !x15_mini::verify_pool_mask_readonly(
                            st->mask_scratch.data(), n_kv, n_rows,
                            st->s3_active_pool_slots, kPageTokensStd,
                            *st->tracker, *st->batch_positions, *st->predicted_idxs, err)) {
                        st->failed = true;
                        st->error_msg = err.empty() ? "POOL_MASK_AUDIT_FAIL" : err;
                        return false;
                    }
                    if (st->mask_verified) {
                        st->s3_mask_split_rechecks_count++;
                    }
                    st->mask_verified = true;
                    st->s3_last_verified_mask_ptr = mask->data;
                    st->s3_mask_checks_count++;
                    st->s3_mask_audit_seconds += (qpc_now_seconds() - t_ma0);
                }
            }
            return false;
        }

        if (st->stage2_fetch_active) {
            struct ggml_tensor * mask = attn_mask_root(t->src[3]);
            if (!mask || !mask->data || !mask->buffer ||
                mask->type != GGML_TYPE_F16 || !ggml_is_contiguous(mask) ||
                mask->ne[0] <= 0 || mask->ne[1] < static_cast<int64_t>(st->cur_n_tokens) ||
                mask->ne[2] != 1 || mask->ne[3] != 1) {
                st->failed = true;
                st->error_msg = "STAGE2_MASK_SHAPE_FAIL: unexpected attn_inp_kq_mask geometry/type";
                return false;
            }
            const size_t n_kv = static_cast<size_t>(mask->ne[0]);
            const size_t n_rows = static_cast<size_t>(st->cur_n_tokens);
            const size_t rows_elems = n_kv * n_rows;
            const size_t rows_bytes = rows_elems * sizeof(uint16_t);
            if (mask->nb[0] != sizeof(uint16_t) || mask->nb[1] != n_kv * sizeof(uint16_t) ||
                ggml_nbytes(mask) < rows_bytes) {
                st->failed = true;
                st->error_msg = "STAGE2_MASK_STRIDE_FAIL: unexpected attn_inp_kq_mask strides";
                return false;
            }

            // 16 attention layers share one `attn_inp_kq_mask` buffer per split: rewrite ONCE per decode,
            // probing first/last unmasked fetch cell on repeat layers (re-applying cleanly if a later
            // scheduler split re-uploads clean host -inf).
            if (st->s2_last_mask_ptr == mask->data) {
                if (!st->s2_did_modify || !st->s2_first_mod.found) {
                    return false;
                }
                const size_t off1 = (st->s2_first_mod.row * n_kv + st->s2_first_mod.col) * sizeof(uint16_t);
                uint16_t v1 = x15_mini::kMaskFp16NegInf;
                ggml_backend_tensor_get(mask, &v1, off1, sizeof(v1));
                bool p2_distinct = st->s2_last_mod.found &&
                    (st->s2_last_mod.row != st->s2_first_mod.row || st->s2_last_mod.col != st->s2_first_mod.col);
                uint16_t v2 = x15_mini::kMaskFp16NegInf;
                if (p2_distinct) {
                    const size_t off2 = (st->s2_last_mod.row * n_kv + st->s2_last_mod.col) * sizeof(uint16_t);
                    ggml_backend_tensor_get(mask, &v2, off2, sizeof(v2));
                }
                const bool ok1 = (v1 == st->s2_first_mod.expected_f16);
                const bool ok2 = (!p2_distinct || v2 == st->s2_last_mod.expected_f16);
                if (ok1 && ok2) {
                    st->s2_repeat_layer_probe_hits++;
                    return false;
                }
                const bool clean1 = (v1 == x15_mini::kMaskFp16NegInf);
                const bool clean2 = (!p2_distinct || v2 == x15_mini::kMaskFp16NegInf);
                if (clean1 && clean2) {
                    st->s2_split_reuploads_reapplied++;
                } else {
                    st->failed = true;
                    st->error_msg = "STAGE2_MASK_REPEAT_PROBE_CORRUPT: unexpected partial mask state";
                    return false;
                }
            }

            // PASS 1: Download active rows and verify clean pre-write mask against KvSlotTracker
            st->mask_scratch.resize(rows_elems);
            ggml_backend_tensor_get(mask, st->mask_scratch.data(), 0u, rows_bytes);
            std::string err;
            if (!st->tracker || !st->batch_positions || !st->predicted_idxs || !st->s2_row_slots ||
                !st->tracker->verify_against_kq_mask_pre_commit(
                    st->mask_scratch.data(), n_kv, 0,
                    *st->batch_positions, *st->predicted_idxs, err)) {
                st->failed = true;
                st->error_msg = "STAGE2_MASK_PASS1_FAIL: " + err;
                return false;
            }

            // PASS 2: Rewrite ONLY `[0, F*64)` per row (leaving `seq_id = 0` columns untouched)
            bool did_mod = false;
            x15_mini::Stage2MaskProbePoint pfirst, plast;
            if (!x15_mini::apply_stage2_fetch_mask_rows(
                    st->mask_scratch.data(), n_kv, n_rows, st->s2_fetch_slots, kPageTokensStd,
                    *st->s2_row_slots, did_mod, pfirst, plast, err)) {
                st->failed = true;
                st->error_msg = "STAGE2_MASK_PASS2_FAIL: " + err;
                return false;
            }
            if (did_mod) {
                ggml_backend_tensor_set(mask, st->mask_scratch.data(), 0u, rows_bytes);
                st->s2_mask_rewrites_count++;
            }

            // PASS 3: Full post-write mask readback verification on scheduled batches (0, 1, last, every 16)
            if (st->s2_do_full_mask_readback) {
                st->s2_readback_buf.resize(rows_elems);
                ggml_backend_tensor_get(mask, st->s2_readback_buf.data(), 0u, rows_bytes);
                if (!x15_mini::verify_stage2_post_write_mask(
                        st->s2_readback_buf.data(), st->mask_scratch.data(), n_kv, n_rows,
                        st->s2_fetch_slots, kPageTokensStd, *st->tracker,
                        *st->batch_positions, *st->predicted_idxs, *st->s2_row_slots, err)) {
                    st->failed = true;
                    st->error_msg = err;
                    return false;
                }
                st->s2_mask_readback_checks++;
            }

            // Optional direct-from-mask `visible_l*.bits` extraction (`--dump-visible`)
            if (st->s2_visible_bits_dst != nullptr && !st->s2_visible_extracted) {
                const uint16_t * vis_src = st->s2_do_full_mask_readback
                    ? st->s2_readback_buf.data()
                    : st->mask_scratch.data();
                if (!st->s2_resident_slot_to_page || !st->s2_always_pages || !st->s2_row_pages ||
                    !x15_mini::extract_stage2_visible_bits_from_mask(
                        vis_src, n_kv, n_rows, st->s2_n_prefix_pages,
                        st->s2_fetch_slots, kPageTokensStd, *st->tracker,
                        *st->s2_resident_slot_to_page, *st->s2_always_pages, *st->s2_row_pages,
                        st->s2_visible_bits_dst, st->s2_visible_row_bytes, err)) {
                    st->failed = true;
                    st->error_msg = err;
                    return false;
                }
                st->s2_visible_extracted = true;
            }

            st->s2_last_mask_ptr = mask->data;
            st->s2_did_modify = did_mod;
            st->s2_first_mod = pfirst;
            st->s2_last_mod = plast;
            st->mask_verified = true;
            return false;
        }

        if (st->verify_mask_this_batch && !st->mask_verified) {
            struct ggml_tensor * mask = attn_mask_root(t->src[3]);
            if (!mask || mask->type != GGML_TYPE_F16 || !ggml_is_contiguous(mask) ||
                mask->ne[0] <= 0 || mask->ne[1] < static_cast<int64_t>(st->cur_n_tokens) ||
                mask->ne[2] != 1 || mask->ne[3] != 1) {
                st->failed = true;
                st->error_msg = "MASK_CROSSCHECK_SHAPE_FAIL: unexpected attn_inp_kq_mask geometry";
                return false;
            }
            const size_t n_kv = static_cast<size_t>(mask->ne[0]);
            const size_t rows_needed = static_cast<size_t>(st->cur_n_tokens);
            st->mask_scratch.resize(n_kv * rows_needed);
            ggml_backend_tensor_get(
                mask, st->mask_scratch.data(), 0u, st->mask_scratch.size() * sizeof(uint16_t));
            std::string err;
            if (!st->tracker || !st->batch_positions || !st->predicted_idxs ||
                !st->tracker->verify_against_kq_mask_pre_commit(
                    st->mask_scratch.data(), n_kv, st->cur_seq_id,
                    *st->batch_positions, *st->predicted_idxs, err)) {
                st->failed = true;
                st->error_msg = err.empty() ? "MASK_CROSSCHECK_FAIL" : err;
                return false;
            }
            st->mask_verified = true;
        }
        return false;
    }

    if (st->stage3_pool_active && st->s3_q_capture_active && st->s3_q_cap != nullptr) {
        try {
            std::string qerr;
            const bool matched = st->s3_q_cap->classify_ask(t, qerr);
            if (!qerr.empty()) {
                st->failed = true;
                st->error_msg = qerr;
                return false;
            }
            if (matched) {
                return true;
            }
        } catch (const std::exception & ex) {
            st->failed = true;
            st->error_msg = std::string("POOL_Q_ASK_EXCEPTION: ") + ex.what();
            return false;
        } catch (...) {
            st->failed = true;
            st->error_msg = "POOL_Q_ASK_UNKNOWN_EXCEPTION";
            return false;
        }
    }

    return false;
}

int main(int argc, char ** argv) {
    const double t_prog0 = qpc_now_seconds();
    MiniArgs args;
    bool out_dir_created = false;
    uint64_t effective_probe_end = 0;
    std::vector<int32_t> attn_layers;
    RunReport report;
    MiniEvalCallbackState cb_state;
    x15_mini::ShelfRam shelf;
    x15_mini::ShelfTiered tiered_shelf;
    x15_mini::PoolShelf pool_shelf;
    std::vector<double> s3_step_wait_ms;
    x15_mini::PoolRuntimeState pool_rt;
    const x15_mini::PoolRuntimeState * active_pool_rt_ptr = nullptr;
    const x15_mini::PoolShelf * active_pool_shelf_ptr = nullptr;
    const std::vector<double> * active_step_wait_ms_ptr = nullptr;
    const x15_copy::GpuBatchWriter * active_copy_writer_ptr = nullptr;
    int32_t active_copy_writer_mib = 0;
    const x15_mini::PosSqueeze * active_pos_squeeze_ptr = nullptr;

    // Shelf numbers for mini.json. After `--session-save` with an SSD shelf the pages.bin handle was closed for the
    // folder rename, so what was written during the reading is added back from the copy taken before that.
    // (one function for both callers; the normal end used to overwrite the saved numbers.)
    auto fill_shelf_report = [&](const x15_mini::PoolShelf & ps) {
        if (report.session_preserve_prefill_shelf_stats && ps.stored_page_count() == 0u) {
            report.shelf_bytes = report.session_prefill_stored_bytes;
            report.s3_shelf_ssd_used = report.session_prefill_ssd_active;
            report.s3_shelf_ram_limit_bytes = report.session_prefill_ram_limit_bytes;
            report.s3_shelf_stats = report.session_prefill_shelf_stats;
            return;
        }
        report.shelf_bytes = ps.stored_bytes();
        report.s3_shelf_ssd_used = ps.ssd_active();
        report.s3_shelf_ram_limit_bytes = ps.ram_limit_bytes();
        report.s3_shelf_stats = ps.stats();
        if (report.session_preserve_prefill_shelf_stats) {
            const auto & pre = report.session_prefill_shelf_stats;
            auto & dst = report.s3_shelf_stats;
            dst.fetch_calls += pre.fetch_calls;
            dst.fetch_requests += pre.fetch_requests;
            dst.ram_hits += pre.ram_hits;
            dst.coalesced_hits += pre.coalesced_hits;
            dst.ssd_reads += pre.ssd_reads;
            dst.ssd_chunks_written += pre.ssd_chunks_written;
            dst.ssd_logical_bytes_written += pre.ssd_logical_bytes_written;
            dst.ssd_physical_bytes_written += pre.ssd_physical_bytes_written;
            dst.ssd_logical_bytes_read += pre.ssd_logical_bytes_read;
            dst.ssd_physical_bytes_read += pre.ssd_physical_bytes_read;
            dst.ram_logical_bytes_read += pre.ram_logical_bytes_read;
            dst.ram_evictions += pre.ram_evictions;
            dst.checksum_verified += pre.checksum_verified;
            dst.checksum_retries += pre.checksum_retries;
            dst.checksum_failures += pre.checksum_failures;
            dst.fetch_seconds += pre.fetch_seconds;
            dst.ssd_read_seconds += pre.ssd_read_seconds;
        }
    };

    auto write_final_mini_json_if_created = [&]() {
        if (!out_dir_created || args.out_dir.empty()) return;
        try {
            report.slot_batches_verified = cb_state.slot_batches_verified;
            report.mask_batches_verified = cb_state.mask_batches_verified;
            if (active_pool_shelf_ptr != nullptr) {
                fill_shelf_report(*active_pool_shelf_ptr);
            } else if (!report.stage3_ran) {
                report.shelf_bytes = shelf.stored_bytes();
            }
            if (active_step_wait_ms_ptr != nullptr) {
                report.s3_shelf_step_wait = x15_mini::summarize_step_wait_ms(*active_step_wait_ms_ptr);
            }
            if (active_copy_writer_ptr != nullptr) {
                report.copy_batch_active = true;
                report.copy_batch_staging_mib = active_copy_writer_mib;
                report.copy_batch_pinned = active_copy_writer_ptr->staging_is_pinned();
                report.copy_batch_stats = active_copy_writer_ptr->stats();
            }
            if (active_pos_squeeze_ptr != nullptr && active_pos_squeeze_ptr->enabled) {
                report.pos_squeeze_active = true;
                report.pos_squeeze_stats = active_pos_squeeze_ptr->snapshot_stats();
            }
            report.s2_mask_rewrites_count = cb_state.s2_mask_rewrites_count;
            report.s2_mask_readback_checks = cb_state.s2_mask_readback_checks;
            report.s2_repeat_layer_probe_hits = cb_state.s2_repeat_layer_probe_hits;
            report.s2_split_reuploads_reapplied = cb_state.s2_split_reuploads_reapplied;
            report.s3_q_read_seconds = cb_state.s3_q_read_seconds;
            report.s3_mask_checks_count = cb_state.s3_mask_checks_count;
            report.s3_mask_split_rechecks_count = cb_state.s3_mask_split_rechecks_count;
            if (active_pool_rt_ptr != nullptr) {
                report.s3_graduated_pages = active_pool_rt_ptr->graduated_pages_count;
                report.s3_pinned_pages = active_pool_rt_ptr->pinned_pages_count;
                report.s3_prefill_loads_total = active_pool_rt_ptr->prefill_loads_total;
                report.s3_layer_loads_total = active_pool_rt_ptr->layer_loads_total;
                report.s3_pool_load_bytes = active_pool_rt_ptr->pool_load_bytes;
                report.s3_kv_spot_check_rounds = active_pool_rt_ptr->kv_spot_check_rounds;
                report.s3_kv_spot_checks_count = active_pool_rt_ptr->kv_spot_checks_count;
                report.s3_causality_checks_count = active_pool_rt_ptr->causality_checks_count;
                report.s3_future_leak_count = active_pool_rt_ptr->future_leak_count;
                report.s3_fault_state = active_pool_rt_ptr->fault_state;
            }
            report.total_seconds = qpc_now_seconds() - t_prog0;
            report.rss_peak_mib = query_peak_rss_mib(&report.rss_peak_bytes);
            const std::string path = args.out_dir + TAT_SEP "mini.json";
            if (!std::filesystem::exists(path)) {
                write_file_atomic_no_overwrite(path, build_mini_json(args, effective_probe_end, attn_layers, report));
            }
        } catch (const std::exception & e) {
            std::cerr << "WARNING could not write mini.json: " << e.what() << "\n";
        }
    };

    try {
        if (argc < 2) {
            print_usage();
            return kExitError;
        }
        for (int i = 1; i < argc; i++) {
            const std::string a = argv[i];
            auto need_val = [&]() -> std::string {
                if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
                return std::string(argv[++i]);
            };
            if (a == "--self-test") {
                args.self_test = true;
            } else if (a == "--model") {
                args.model_path = need_val();
            } else if (a == "--tokens") {
                args.tokens_path = need_val();
            } else if (a == "--probe-tokens") {
                args.probe_tokens_path = need_val();
            } else if (a == "--prefix") {
                args.prefix = static_cast<uint64_t>(parse_u32_strict(need_val(), "--prefix", true));
                args.has_prefix = true;
            } else if (a == "--probe-end") {
                args.probe_end = static_cast<uint64_t>(parse_u32_strict(need_val(), "--probe-end", false));
                args.has_probe_end = true;
            } else if (a == "--ctx") {
                args.ctx_req = parse_u32_strict(need_val(), "--ctx", false);
                args.has_ctx = true;
            } else if (a == "--batch") {
                args.batch = parse_u32_strict(need_val(), "--batch", false);
            } else if (a == "--chunk") {
                args.chunk = parse_u32_strict(need_val(), "--chunk", false);
            } else if (a == "--window-pages") {
                args.window_pages = parse_u32_strict(need_val(), "--window-pages", false);
            } else if (a == "--scaffold-file") {
                args.scaffold_file = need_val();
            } else if (a == "--fetch-slots") {
                args.fetch_slots = parse_u32_strict(need_val(), "--fetch-slots", true);
            } else if (a == "--device") {
                args.device = need_val();
            } else if (a == "--ngl") {
                args.ngl = parse_i32_strict(need_val(), "--ngl", true);
                if (args.ngl < -1) throw std::runtime_error("--ngl must be >= -1");
                args.has_ngl = true;
            } else if (a == "--threads") {
                args.threads = parse_i32_strict(need_val(), "--threads", false);
                if (args.threads <= 0) throw std::runtime_error("--threads must be > 0");
                args.has_threads = true;
            } else if (a == "--out") {
                args.out_dir = need_val();
            } else if (a == "--pos-test") {
                args.pos_test = parse_i32_strict(need_val(), "--pos-test", false);
                args.has_pos_test = true;
            } else if (a == "--time-limit-s") {
                const std::string vs = need_val();
                args.time_limit_s = std::stod(vs);
                if (!std::isfinite(args.time_limit_s) || args.time_limit_s <= 0.0) {
                    throw std::runtime_error("--time-limit-s must be finite and > 0");
                }
                args.has_time_limit = true;
            } else if (a == "--fault") {
                args.fault = need_val();
                if (args.fault != "evict-wrong-page" &&
                    args.fault != "fetch-hide-one" &&
                    args.fault != "fetch-wrong-bytes" &&
                    args.fault != "pool-wrong-page" &&
                    args.fault != "pool-wrong-record" &&
                    args.fault != "pool-future-q" &&
                    args.fault != "shelf-ssd-corrupt" &&
                    args.fault != "ask-skip-slot" &&
                    args.fault != "ask-skip-recurrent" &&
                    args.fault != "mtp-skip-undo") {
                    throw std::runtime_error(
                        "unknown --fault value (expected evict-wrong-page|fetch-hide-one|fetch-wrong-bytes|pool-wrong-page|pool-wrong-record|pool-future-q|shelf-ssd-corrupt|ask-skip-slot|ask-skip-recurrent|mtp-skip-undo): " +
                        args.fault);
                }
            } else if (a == "--fetch") {
                args.fetch_mode = need_val();
                if (args.fetch_mode != "none" && args.fetch_mode != "text" && args.fetch_mode != "pool") {
                    throw std::runtime_error("invalid --fetch value (expected none|text|pool): " + args.fetch_mode);
                }
            } else if (a == "--text-m") {
                args.text_m = parse_i32_strict(need_val(), "--text-m", false);
                if (args.text_m <= 0) throw std::runtime_error("--text-m must be > 0");
            } else if (a == "--text-lo") {
                args.text_lo = parse_i32_strict(need_val(), "--text-lo", false);
                if (args.text_lo < 1 || args.text_lo > 7) throw std::runtime_error("--text-lo must be in [1, 7]");
            } else if (a == "--text-cap") {
                args.text_cap = parse_i32_strict(need_val(), "--text-cap", false);
                if (args.text_cap <= 0) throw std::runtime_error("--text-cap must be > 0");
            } else if (a == "--exclude-pages") {
                args.exclude_pages_spec = need_val();
            } else if (a == "--dump-visible") {
                args.dump_visible_path = need_val();
            } else if (a == "--probe-batch") {
                args.probe_batch = parse_u32_strict(need_val(), "--probe-batch", false);
                args.has_probe_batch = true;
            } else if (a == "--pool-pages") {
                args.pool_pages = parse_u32_strict(need_val(), "--pool-pages", false);
                args.has_pool_pages = true;
            } else if (a == "--pool-insert-recent") {
                args.pool_insert_recent = parse_bool01_strict(need_val(), "--pool-insert-recent");
                args.has_pool_insert_recent = true;
            } else if (a == "--search") {
                args.search_mode_str = need_val();
                if (!x15_mini::parse_pool_search_mode(args.search_mode_str, args.pool_search_mode)) {
                    throw std::runtime_error("invalid --search value (expected none|text|attn|text+attn): " +
                                             args.search_mode_str);
                }
                args.has_search_mode = true;
            } else if (a == "--attn-m") {
                args.attn_m = parse_i32_strict(need_val(), "--attn-m", false);
                if (args.attn_m <= 0) throw std::runtime_error("--attn-m must be > 0");
                args.has_attn_m = true;
            } else if (a == "--attn-rerank-pages") {
                if (args.has_attn_rerank_pages) {
                    throw std::runtime_error("duplicate argument: --attn-rerank-pages");
                }
                const int32_t v = parse_i32_strict(need_val(), "--attn-rerank-pages", false);
                if (v != 0 && (v < 8 || v > 256)) {
                    throw std::runtime_error("--attn-rerank-pages must be 0 or an integer in [8, 256]");
                }
                args.attn_rerank_pages = v;
                args.has_attn_rerank_pages = true;
            } else if (a == "--copy-batch") {
                if (args.has_copy_batch) {
                    throw std::runtime_error("duplicate argument: --copy-batch");
                }
                args.copy_batch = parse_bool01_strict(need_val(), "--copy-batch");
                args.has_copy_batch = true;
            } else if (a == "--copy-batch-mib") {
                if (args.has_copy_batch_mib) {
                    throw std::runtime_error("duplicate argument: --copy-batch-mib");
                }
                const int32_t v = parse_i32_strict(need_val(), "--copy-batch-mib", false);
                if (v < 16 || v > 1024) {
                    throw std::runtime_error("--copy-batch-mib must be an integer in [16, 1024]");
                }
                args.copy_batch_mib = v;
                args.has_copy_batch_mib = true;
            } else if (a == "--pos-squeeze-max") {
                if (args.has_pos_squeeze_max) {
                    throw std::runtime_error("duplicate argument: --pos-squeeze-max");
                }
                args.pos_squeeze_max = parse_i64_strict(need_val(), "--pos-squeeze-max", false);
                args.has_pos_squeeze_max = true;
            } else if (a == "--pos-squeeze-t1") {
                if (args.has_pos_squeeze_t1) {
                    throw std::runtime_error("duplicate argument: --pos-squeeze-t1");
                }
                args.pos_squeeze_t1 = parse_i64_strict(need_val(), "--pos-squeeze-t1", false);
                args.has_pos_squeeze_t1 = true;
            } else if (a == "--pos-squeeze-t2") {
                if (args.has_pos_squeeze_t2) {
                    throw std::runtime_error("duplicate argument: --pos-squeeze-t2");
                }
                args.pos_squeeze_t2 = parse_i64_strict(need_val(), "--pos-squeeze-t2", false);
                args.has_pos_squeeze_t2 = true;
            } else if (a == "--freeze-window") {
                args.freeze_window = parse_bool01_strict(need_val(), "--freeze-window");
                args.has_freeze_window = true;
            } else if (a == "--dump-residency") {
                args.dump_residency = parse_bool01_strict(need_val(), "--dump-residency");
                args.has_dump_residency = true;
            } else if (a == "--dump-q") {
                args.dump_q = parse_bool01_strict(need_val(), "--dump-q");
                args.has_dump_q = true;
            } else if (a == "--audit") {
                const std::string vs = need_val();
                if (!x15_mini::parse_pool_audit_mode(vs, args.audit_mode)) {
                    throw std::runtime_error("invalid --audit value (expected full|light): " + vs);
                }
                args.has_audit_mode = true;
            } else if (a == "--read-fetch") {
                const std::string vs = need_val();
                if (!x15_mini::parse_pool_read_fetch_mode(vs, args.read_fetch_mode)) {
                    throw std::runtime_error("invalid --read-fetch value (expected none|text): " + vs);
                }
                args.has_read_fetch_mode = true;
            } else if (a == "--read-text-m") {
                args.read_text_m = parse_i32_strict(need_val(), "--read-text-m", false);
                if (args.read_text_m <= 0) throw std::runtime_error("--read-text-m must be > 0");
                args.has_read_text_m = true;
            } else if (a == "--read-text-lo") {
                args.read_text_lo = parse_i32_strict(need_val(), "--read-text-lo", false);
                if (args.read_text_lo < 1 || args.read_text_lo > 7) {
                    throw std::runtime_error("--read-text-lo must be in [1, 7]");
                }
                args.has_read_text_lo = true;
            } else if (a == "--ask-file") {
                args.ask_file = need_val();
            } else if (a == "--ask-stdin") {
                if (args.has_ask_stdin) throw std::runtime_error("duplicate argument: --ask-stdin");
                args.has_ask_stdin = true;
                args.ask_stdin = parse_bool01_strict(need_val(), "--ask-stdin");
            } else if (a == "--ask-max-cells") {
                if (args.has_ask_max_cells) throw std::runtime_error("duplicate argument: --ask-max-cells");
                args.ask_max_cells = static_cast<uint64_t>(parse_i32_strict(need_val(), "--ask-max-cells", false));
                args.has_ask_max_cells = true;
            } else if (a == "--ask-stops") {
                args.ask_stops_path = need_val();
            } else if (a == "--ask-limit-s") {
                const std::string vs = need_val();
                double v = 0.0;
                if (!x13_gen::detail::parse_finite_double_strict(vs, v) || v <= 0.0) {
                    throw std::runtime_error("--ask-limit-s must be finite and > 0");
                }
                args.ask_limit_s = v;
                args.has_ask_limit_s = true;
            } else if (a == "--ask-batch-nosearch") {
                args.ask_batch_nosearch = parse_bool01_strict(need_val(), "--ask-batch-nosearch");
                args.has_ask_batch_nosearch = true;
            } else if (a == "--mtp-draft") {
                if (args.has_mtp_draft) {
                    throw std::runtime_error("duplicate argument: --mtp-draft");
                }
                args.mtp_draft = parse_i32_strict(need_val(), "--mtp-draft", false);
                if (args.mtp_draft < 0 || args.mtp_draft > x15_mtp::kMaxDraft) {
                    throw std::runtime_error("--mtp-draft must be an integer in [0, 8]");
                }
                args.has_mtp_draft = true;
            } else if (a == "--mtp-accept-ratio") {
                const std::string vs = need_val();
                double v = 0.0;
                if (!x13_gen::detail::parse_finite_double_strict(vs, v) || v < 0.0 || v > 1.0) {
                    throw std::runtime_error("--mtp-accept-ratio must be in [0, 1]");
                }
                args.mtp_accept_ratio = v;
            } else if (a == "--mtp-trace") {
                args.mtp_trace = parse_bool01_strict(need_val(), "--mtp-trace");
            } else if (a == "--mtp-chain") {
            args.mtp_chain = parse_bool01_strict(need_val(), "--mtp-chain");
        } else if (a == "--mtp-vocab-file") {
            args.mtp_vocab_file = need_val();
        } else if (a == "--mtp-lookup-min") {
            const int32_t v = parse_i32_strict(need_val(), "--mtp-lookup-min", false);
            if (v != 0 && (v < 2 || v > 12)) {
                throw std::runtime_error("--mtp-lookup-min must be 0 or 2..12");
            }
            args.mtp_lookup_min = static_cast<uint32_t>(v);
        } else if (a == "--mtp-probe") {
                args.mtp_probe = parse_bool01_strict(need_val(), "--mtp-probe");
            } else if (a == "--ask-top-k") {
                if (args.has_ask_top_k) {
                    throw std::runtime_error("duplicate argument: --ask-top-k");
                }
                const int32_t v = parse_i32_strict(need_val(), "--ask-top-k", false);
                if (v < 0 || v > x13_gen::kMaxTopK) {
                    throw std::runtime_error("--ask-top-k must be an integer in [0, 1000000]");
                }
                args.ask_top_k = v;
                args.has_ask_top_k = true;
            } else if (a == "--ask-min-p") {
                if (args.has_ask_min_p) {
                    throw std::runtime_error("duplicate argument: --ask-min-p");
                }
                const std::string vs = need_val();
                double v = 0.0;
                if (!x13_gen::detail::parse_finite_double_strict(vs, v) || v < 0.0 || v >= 1.0) {
                    throw std::runtime_error("--ask-min-p must be finite and in [0, 1)");
                }
                if (v == 0.0) v = 0.0;
                args.ask_min_p = v;
                args.has_ask_min_p = true;
            } else if (a == "--ask-presence-penalty") {
                if (args.has_ask_presence_penalty) {
                    throw std::runtime_error("duplicate argument: --ask-presence-penalty");
                }
                const std::string vs = need_val();
                double v = 0.0;
                if (!x13_gen::detail::parse_finite_double_strict(vs, v) ||
                    v < 0.0 || v > x13_gen::kMaxPresencePenalty) {
                    throw std::runtime_error("--ask-presence-penalty must be finite and in [0, 2]");
                }
                if (v == 0.0) v = 0.0;
                args.ask_presence_penalty = v;
                args.has_ask_presence_penalty = true;
            } else if (a == "--shelf-ssd-path") {
                args.shelf_ssd_path = need_val();
                if (args.shelf_ssd_path.empty()) {
                    throw std::runtime_error("--shelf-ssd-path must not be empty");
                }
            } else if (a == "--shelf-ram-limit-gib") {
                args.shelf_ram_limit_bytes = parse_gib_to_bytes_strict(
                    need_val(), "--shelf-ram-limit-gib", /*allow_zero=*/true, args.shelf_ram_limit_gib);
                args.has_shelf_ram_limit = true;
            } else if (a == "--shelf-max-write-gib") {
                args.shelf_max_write_bytes = parse_gib_to_bytes_strict(
                    need_val(), "--shelf-max-write-gib", /*allow_zero=*/false, args.shelf_max_write_gib);
                args.has_shelf_max_write = true;
            } else if (a == "--shelf-keep") {
                args.shelf_keep = parse_bool01_strict(need_val(), "--shelf-keep");
                args.has_shelf_keep = true;
            } else if (a == "--session-save") {
                args.session_save_dir = need_val();
                if (args.session_save_dir.empty()) {
                    throw std::runtime_error("--session-save must not be empty");
                }
            } else if (a == "--session-load") {
                args.session_load_dir = need_val();
                if (args.session_load_dir.empty()) {
                    throw std::runtime_error("--session-load must not be empty");
                }
            } else if (a == "--session-reload-inplace") {
                args.session_reload_inplace = parse_bool01_strict(need_val(), "--session-reload-inplace");
                args.has_session_reload_inplace = true;
            } else if (a == "--session-shrink-pool") {
                args.session_shrink_pool = parse_bool01_strict(need_val(), "--session-shrink-pool");
            } else if (a == "--session-other-dll") {
                args.session_other_dll = parse_bool01_strict(need_val(), "--session-other-dll");
            } else if (a == "--session-min-free-gib") {
                args.session_min_free_bytes = parse_gib_to_bytes_strict(
                    need_val(), "--session-min-free-gib", /*allow_zero=*/true, args.session_min_free_gib);
                args.has_session_min_free_gib = true;
            } else if (a == "--dll-dir") {
                args.dll_dir = need_val();
            } else if (a == "--manifest") {
                args.manifest = need_val();
            } else if (a == "--expected-attn-layers") {
                args.expected_attn_layers_csv = need_val();
            } else if (a == "--expect-recurrent-layers") {
                args.expect_recurrent_layers = parse_u32_strict(need_val(), "--expect-recurrent-layers", false);
            } else {
                throw std::runtime_error("unknown argument: " + a);
            }
        }

        if (args.self_test) {
            if (argc != 2) {
                throw std::runtime_error("--self-test must be invoked alone");
            }
            return run_self_tests() ? kExitOk : kExitError;
        }

        // Strict pre-flight CLI validation BEFORE touching DLLs, GPU, or creating `--out`
        if (args.session_shrink_pool && args.session_load_dir.empty()) {
            throw std::runtime_error("--session-shrink-pool 1 requires --session-load");
        }
        if (args.model_path.empty() || args.tokens_path.empty() || args.out_dir.empty() || !args.has_ctx) {
            throw std::runtime_error("required flags: --model, --tokens, --ctx, --out (plus --prefix/--probe-end or --pos-test)");
        }
        if (args.device != "CPU" && !is_gpu_device(args.device)) {
            throw std::runtime_error("--device must be strictly 'CPU', 'ROCm0' or 'CUDA0', got: " + args.device);
        }
        if (!args.has_ngl) {
            args.ngl = is_gpu_device(args.device) ? 99 : 0;
        }
        if (args.device == "CPU" && args.ngl != 0) {
            throw std::runtime_error("--device CPU requires --ngl 0 (got --ngl " + std::to_string(args.ngl) + ")");
        }
        if ((args.chunk % kPageTokensStd) != 0u) {
            throw std::runtime_error("--chunk must be a positive multiple of 64");
        }
        if (args.window_pages == 0u) {
            throw std::runtime_error("--window-pages must be >= 1 (protects 48-GDN recurrent tail cell)");
        }
        if (!args.has_prefix && !args.has_pos_test) {
            throw std::runtime_error("must specify --prefix (with --probe-end/--probe-tokens) or --pos-test");
        }
        if (args.prefix > 0u && (args.prefix % kPageTokensStd) != 0u) {
            throw std::runtime_error("--prefix must be a multiple of 64 (page size)");
        }
        if (args.prefix == 0u && !args.has_pos_test) {
            throw std::runtime_error("--prefix 0 is only permitted together with --pos-test");
        }
        const bool is_ask_fault = (args.fault == "ask-skip-slot" || args.fault == "ask-skip-recurrent");
        if (args.ask_stdin) {
            if (!args.ask_file.empty()) {
                throw std::runtime_error("--ask-stdin 1 and --ask-file cannot be used together");
            }
            if (args.fetch_mode != "pool") {
                throw std::runtime_error("--ask-stdin 1 requires --fetch pool");
            }
            if (!args.has_ask_max_cells || args.ask_max_cells < 64ull || args.ask_max_cells >= static_cast<uint64_t>(args.ctx_req)) {
                throw std::runtime_error("--ask-stdin 1 requires --ask-max-cells in [64, --ctx)");
            }
            if (!args.fault.empty()) {
                throw std::runtime_error("--ask-stdin 1 does not accept --fault");
            }
        } else if (args.has_ask_max_cells) {
            throw std::runtime_error("--ask-max-cells requires --ask-stdin 1");
        }
        if (!args.uses_ask()) {
            if (!args.ask_stops_path.empty()) {
                throw std::runtime_error("--ask-stops requires --ask-file");
            }
            if (args.has_ask_limit_s) {
                throw std::runtime_error("--ask-limit-s requires --ask-file");
            }
            if (args.has_ask_batch_nosearch) {
                throw std::runtime_error("--ask-batch-nosearch requires --ask-file");
            }
            if (args.has_mtp_draft) {
                throw std::runtime_error("--mtp-draft requires --ask-file");
            }
            if (args.has_ask_top_k) {
                throw std::runtime_error("--ask-top-k requires --ask-file");
            }
            if (args.has_ask_min_p) {
                throw std::runtime_error("--ask-min-p requires --ask-file");
            }
            if (args.has_ask_presence_penalty) {
                throw std::runtime_error("--ask-presence-penalty requires --ask-file");
            }
            if (is_ask_fault) {
                throw std::runtime_error("--fault " + args.fault + " requires --fetch pool and --ask-file");
            }
        }
        if (args.mtp_draft > 0) {
            if (args.fetch_mode != "pool" || !args.ask_batch_nosearch) {
                throw std::runtime_error("--mtp-draft > 0 requires --fetch pool and --ask-batch-nosearch 1");
            }
            if (args.dump_residency || !args.session_save_dir.empty()) {
                throw std::runtime_error("--mtp-draft > 0 cannot be combined with --dump-residency 1 or --session-save");
            }
            if (args.batch <= static_cast<uint32_t>(args.mtp_draft)) {  // one computation takes 1 + N words
                throw std::runtime_error("--mtp-draft " + std::to_string(args.mtp_draft) + " requires --batch of at least " +
                                         std::to_string(args.mtp_draft + 1));
            }
        } else if (args.fault == "mtp-skip-undo") {
            throw std::runtime_error("--fault mtp-skip-undo requires --mtp-draft > 0");
        }
        if (args.mtp_draft == 0 && (args.mtp_accept_ratio > 0.0 || args.mtp_trace || args.mtp_probe || args.mtp_chain ||
                                !args.mtp_vocab_file.empty() || args.mtp_lookup_min > 0u)) {
            throw std::runtime_error("--mtp-accept-ratio, --mtp-trace and --mtp-probe require --mtp-draft > 0");
        }
        if (args.mtp_probe && args.mtp_accept_ratio > 0.0) {
            throw std::runtime_error("--mtp-probe 1 cannot be combined with --mtp-accept-ratio");
        }
        if (args.session_other_dll && args.session_load_dir.empty()) {
            throw std::runtime_error("--session-other-dll 1 requires --session-load");
        }
        if (args.fetch_mode == "none") {
            if (!args.ask_file.empty()) {
                throw std::runtime_error("--ask-file requires --fetch pool");
            }
            if (args.fault == "fetch-hide-one" || args.fault == "fetch-wrong-bytes") {
                throw std::runtime_error("--fault " + args.fault + " requires --fetch text");
            }
            if (args.fault == "pool-wrong-page" || args.fault == "pool-wrong-record" ||
                args.fault == "pool-future-q" || args.fault == "shelf-ssd-corrupt") {
                throw std::runtime_error("--fault " + args.fault + " requires --fetch pool");
            }
            if (!args.shelf_ssd_path.empty() || args.has_shelf_ram_limit ||
                args.has_shelf_max_write || args.has_shelf_keep) {
                throw std::runtime_error("2-tier shelf flags (--shelf-*) require --fetch pool");
            }
            if (!args.exclude_pages_spec.empty()) {
                throw std::runtime_error("--exclude-pages requires --fetch text or --fetch pool");
            }
            if (!args.dump_visible_path.empty()) {
                throw std::runtime_error("--dump-visible requires --fetch text");
            }
            if (args.has_probe_batch) {
                throw std::runtime_error("--probe-batch requires --fetch text or --fetch pool");
            }
            if (args.has_pool_pages || args.has_pool_insert_recent || args.has_search_mode ||
                args.has_attn_m || args.has_attn_rerank_pages || args.has_copy_batch ||
                args.has_copy_batch_mib || args.has_pos_squeeze_max || args.has_pos_squeeze_t1 ||
                args.has_pos_squeeze_t2 || args.has_freeze_window || args.has_dump_residency ||
                args.has_dump_q || args.has_audit_mode || args.has_read_fetch_mode ||
                args.has_read_text_m || args.has_read_text_lo || args.has_ask_batch_nosearch ||
                args.has_any_session_flag()) {
                throw std::runtime_error("Stage 3/7 pool and session flags require --fetch pool");
            }
        } else if (args.fetch_mode == "text") {
            // `--fetch text` (Stage 2)
            if (!args.ask_file.empty()) {
                throw std::runtime_error("--ask-file requires --fetch pool");
            }
            if (args.fault == "pool-wrong-page" || args.fault == "pool-wrong-record" ||
                args.fault == "pool-future-q" || args.fault == "shelf-ssd-corrupt") {
                throw std::runtime_error("--fault " + args.fault + " requires --fetch pool");
            }
            if (!args.shelf_ssd_path.empty() || args.has_shelf_ram_limit ||
                args.has_shelf_max_write || args.has_shelf_keep) {
                throw std::runtime_error("2-tier shelf flags (--shelf-*) require --fetch pool");
            }
            if (args.has_pool_pages || args.has_pool_insert_recent || args.has_search_mode ||
                args.has_attn_m || args.has_attn_rerank_pages || args.has_copy_batch ||
                args.has_copy_batch_mib || args.has_pos_squeeze_max || args.has_pos_squeeze_t1 ||
                args.has_pos_squeeze_t2 || args.has_freeze_window || args.has_dump_residency ||
                args.has_dump_q || args.has_audit_mode || args.has_read_fetch_mode ||
                args.has_read_text_m || args.has_read_text_lo || args.has_ask_batch_nosearch ||
                args.has_any_session_flag()) {
                throw std::runtime_error("Stage 3/7 pool and session flags require --fetch pool");
            }
            if (args.prefix == 0u) {
                throw std::runtime_error("--fetch text requires --prefix > 0");
            }
            if (!args.has_probe_end && args.probe_tokens_path.empty()) {
                throw std::runtime_error("--fetch text requires --probe-end or --probe-tokens");
            }
            if (args.fetch_slots == 0u) {
                throw std::runtime_error("--fetch text requires --fetch-slots > 0");
            }
            if (args.text_cap < args.text_m) {
                throw std::runtime_error("--text-cap (" + std::to_string(args.text_cap) +
                                         ") must be >= --text-m (" + std::to_string(args.text_m) + ")");
            }
            if (!args.dump_visible_path.empty() && std::filesystem::exists(args.dump_visible_path)) {
                throw std::runtime_error("--dump-visible target already exists; refusing to overwrite: " +
                                         args.dump_visible_path);
            }
        } else {
            // `--fetch pool` (Stage 3 / Stage 4 / Stage 7)
            if (args.prefix == 0u) {
                throw std::runtime_error("--fetch pool requires --prefix > 0");
            }
            if (!args.has_probe_end && args.probe_tokens_path.empty() && !args.uses_ask() &&
                args.session_save_dir.empty() && args.session_load_dir.empty()) {
                throw std::runtime_error(
                    "--fetch pool requires --probe-end, --probe-tokens, --ask-file, --session-save, or --session-load");
            }
            // Stage 7 mutual-exclusion & directory hygiene checks
            {
                const int active_smodes =
                    (!args.session_save_dir.empty() ? 1 : 0) +
                    (!args.session_load_dir.empty() ? 1 : 0) +
                    (args.session_reload_inplace ? 1 : 0);
                if (active_smodes > 1) {
                    throw std::runtime_error(
                        "--session-save, --session-load, and --session-reload-inplace 1 are mutually exclusive");
                }
                if (args.has_session_min_free_gib && args.session_save_dir.empty()) {
                    throw std::runtime_error("--session-min-free-gib requires --session-save");
                }
                if (!args.session_save_dir.empty()) {
                    args.session_save_dir = x15_session::normalize_dir_path_strip_trailing(args.session_save_dir);
                    if (args.session_save_dir.empty()) {
                        throw std::runtime_error("--session-save path is empty after normalization");
                    }
                    if (x15_session::has_partial_suffix(args.session_save_dir)) {
                        throw std::runtime_error(
                            "--session-save directory must not end with '.partial': " + args.session_save_dir);
                    }
                    if (std::filesystem::exists(args.session_save_dir)) {
                        throw std::runtime_error(
                            "--session-save target already exists; refusing to overwrite: " + args.session_save_dir);
                    }
                    const std::string pdir = x15_session::make_partial_dir_path(args.session_save_dir);
                    if (std::filesystem::exists(pdir)) {
                        throw std::runtime_error(
                            "--session-save partial directory already exists; refusing to overwrite: " + pdir);
                    }
                    if (!args.shelf_ssd_path.empty()) {
                        if (!args.shelf_keep) {
                            throw std::runtime_error(
                                "--session-save with --shelf-ssd-path requires --shelf-keep 1 (§14-2)");
                        }
                        const std::string exp_pages_bin =
                            (std::filesystem::path(args.session_save_dir) / "pages.bin").string();
                        if (!x15_session::paths_equal_win32(args.shelf_ssd_path, exp_pages_bin)) {
                            throw std::runtime_error(
                                "--session-save with --shelf-ssd-path requires --shelf-ssd-path to be '" +
                                exp_pages_bin + "' (got '" + args.shelf_ssd_path + "')");
                        }
                    }
                    uint64_t avail_pre = 0ull;
                    std::string fserr;
                    if (!x15_session::check_free_disk_space_for_session(
                            args.session_save_dir, 0ull, args.session_min_free_bytes, avail_pre, fserr)) {
                        throw std::runtime_error(fserr);
                    }
                }
                if (!args.session_load_dir.empty()) {
                    args.session_load_dir = x15_session::normalize_dir_path_strip_trailing(args.session_load_dir);
                    if (args.session_load_dir.empty()) {
                        throw std::runtime_error("--session-load path is empty");
                    }
                    if (x15_session::has_partial_suffix(args.session_load_dir)) {
                        throw std::runtime_error(
                            "SESSION_LOAD_REJECT: refusing to load '.partial' directory: " + args.session_load_dir);
                    }
                    if (!args.shelf_ssd_path.empty() || args.has_shelf_keep || args.has_shelf_max_write) {
                        throw std::runtime_error(
                            "--session-load opens <dir>" TAT_SEP "pages.bin read-only; do not pass --shelf-ssd-path/--shelf-keep/--shelf-max-write-gib");
                    }
                    if (args.read_fetch_mode != x15_mini::PoolReadFetchMode::kNone) {
                        throw std::runtime_error("--session-load skips prefill and cannot be combined with --read-fetch text");
                    }
                }
            }
            if (args.uses_ask() && !args.freeze_window) {
                throw std::runtime_error("--ask-file (Stage 4) requires --freeze-window 1");
            }
            if (!args.has_pool_pages || args.pool_pages == 0u) {
                throw std::runtime_error("--fetch pool requires --pool-pages F (> 0)");
            }
            if (args.fetch_slots > 0u) {
                throw std::runtime_error("--fetch pool uses --pool-pages (do not pass --fetch-slots > 0)");
            }
            if (!args.dump_visible_path.empty()) {
                throw std::runtime_error("--dump-visible is Stage 2 only; use --dump-residency 1 with --fetch pool");
            }
            if (args.fault == "evict-wrong-page" || args.fault == "fetch-hide-one" || args.fault == "fetch-wrong-bytes") {
                throw std::runtime_error("--fault " + args.fault + " is not valid with --fetch pool (use pool-wrong-page|pool-wrong-record|pool-future-q|shelf-ssd-corrupt|ask-skip-slot|ask-skip-recurrent)");
            }
            if (args.shelf_ssd_path.empty()) {
                if (args.fault == "shelf-ssd-corrupt" && args.session_load_dir.empty()) {
                    throw std::runtime_error("--fault shelf-ssd-corrupt requires --shelf-ssd-path (or --session-load)");
                }
                if (args.fault == "shelf-ssd-corrupt" && !args.session_load_dir.empty() && !args.has_shelf_ram_limit) {
                    throw std::runtime_error(
                        "--fault shelf-ssd-corrupt with --session-load needs --shelf-ram-limit-gib <X> (without it every page is copied to RAM)");
                }
                if (args.shelf_ram_limit_bytes > 0ull && args.session_load_dir.empty()) {
                    throw std::runtime_error("--shelf-ram-limit-gib > 0 requires --shelf-ssd-path or --session-load");
                }
                if (args.has_shelf_max_write) {
                    throw std::runtime_error("--shelf-max-write-gib requires --shelf-ssd-path");
                }
                if (args.shelf_keep) {
                    throw std::runtime_error("--shelf-keep 1 requires --shelf-ssd-path");
                }
            } else {
                if (std::filesystem::exists(args.shelf_ssd_path)) {
                    throw std::runtime_error(
                        "--shelf-ssd-path target already exists; refusing to overwrite: " + args.shelf_ssd_path);
                }
            }
            if (args.pool_search_mode != x15_mini::PoolSearchMode::kNone &&
                args.has_probe_batch && args.probe_batch != 1u) {
                throw std::runtime_error("--fetch pool with --search text|attn|text+attn requires 1-token steps (--probe-batch 1)");
            }
        }

        attn_layers = parse_layer_list_csv(args.expected_attn_layers_csv);

        const std::vector<llama_token> tok = read_tokens(args.tokens_path);
        if (tok.empty()) {
            throw std::runtime_error("token file is empty: " + args.tokens_path);
        }
        std::vector<llama_token> probe_tok;
        const bool has_replaced_probe = !args.probe_tokens_path.empty();
        if (has_replaced_probe) {
            if (args.prefix == 0u) {
                throw std::runtime_error("--probe-tokens requires --prefix > 0");
            }
            probe_tok = read_tokens(args.probe_tokens_path);
            if (probe_tok.empty()) {
                throw std::runtime_error("--probe-tokens file is empty: " + args.probe_tokens_path);
            }
            effective_probe_end = args.prefix + static_cast<uint64_t>(probe_tok.size());
            if (args.has_probe_end && args.probe_end != effective_probe_end) {
                throw std::runtime_error(
                    "--probe-end (" + std::to_string(args.probe_end) + ") disagrees with --prefix + len(--probe-tokens) (" +
                    std::to_string(effective_probe_end) + ")");
            }
            if (args.prefix > tok.size()) {
                throw std::runtime_error("token file too short for --prefix");
            }
        } else if (args.prefix > 0u) {
            if (!args.has_probe_end) {
                if (!args.has_pos_test && !args.uses_ask() &&
                    args.session_save_dir.empty() && args.session_load_dir.empty()) {
                    throw std::runtime_error(
                        "--prefix > 0 requires --probe-end, --probe-tokens, --ask-file, --session-save, or --session-load");
                }
                effective_probe_end = args.prefix;
                if (args.prefix > tok.size()) {
                    throw std::runtime_error("token file too short for --prefix");
                }
            } else {
                if (args.probe_end <= args.prefix) {
                    throw std::runtime_error("--probe-end must be > --prefix");
                }
                effective_probe_end = args.probe_end;
                if (effective_probe_end > tok.size()) {
                    throw std::runtime_error(
                        "token file too short for --probe-end (tokens=" + std::to_string(tok.size()) +
                        ", probe_end=" + std::to_string(effective_probe_end) + ")");
                }
            }
        }

        // a session reopened with a smaller pool answers questions only (scoring compares load counters of the saved pool)
        if (args.session_shrink_pool && effective_probe_end != args.prefix) {
            throw std::runtime_error("--session-shrink-pool 1 cannot be combined with --probe-end or --probe-tokens");
        }

        // Parse optional `--scaffold-file` before loading model
        std::vector<uint8_t> custom_scaffold_mask;
        std::vector<uint32_t> custom_scaffold_far_pages;
        const std::vector<uint8_t> * scaffold_mask_ptr = nullptr;
        if (!args.scaffold_file.empty()) {
            if (args.prefix == 0u) {
                throw std::runtime_error("--scaffold-file requires --prefix > 0");
            }
            const size_t total_pages = static_cast<size_t>(args.prefix / kPageTokensStd);
            std::ifstream sf(args.scaffold_file, std::ios::binary);
            if (!sf) {
                throw std::runtime_error("cannot open --scaffold-file: " + args.scaffold_file);
            }
            std::string serr;
            if (!parse_stream_scaffold_stream(sf, total_pages, args.scaffold_file, custom_scaffold_mask, custom_scaffold_far_pages, serr)) {
                throw std::runtime_error(serr);
            }
            scaffold_mask_ptr = &custom_scaffold_mask;
            report.scaffold_file_sha256 = sha256_file(args.scaffold_file);
        }

        // Parse optional Stage 2/3 `--exclude-pages` before loading model
        std::vector<int> user_excluded_pages;
        if (!args.exclude_pages_spec.empty()) {
            const size_t total_pages = (args.fetch_mode == "pool" && !args.freeze_window)
                ? static_cast<size_t>((effective_probe_end + kPageTokensStd - 1u) / kPageTokensStd)
                : static_cast<size_t>(args.prefix / kPageTokensStd);
            bool ex_from_file = false;
            std::string ex_err;
            if (!x15_mini::parse_exclude_pages_spec(
                    args.exclude_pages_spec, total_pages, user_excluded_pages, ex_from_file, ex_err)) {
                throw std::runtime_error(ex_err);
            }
        }

        // Parse optional Stage 4 `--ask-file` and `--ask-stops` before loading model
        std::vector<x15_mini::AskQuestionSpec> ask_questions;
        x13_gen::GenStopsConfig ask_stops_cfg;
        bool ask_any_text = false;
        bool ask_any_attn = false;
        if (!args.ask_file.empty()) {
            const size_t total_prefix_pages = static_cast<size_t>(args.prefix / kPageTokensStd);
            std::string aerr;
            if (!x15_mini::parse_ask_tsv_file(
                    args.ask_file, total_prefix_pages, args.pool_search_mode, ask_questions, aerr)) {
                throw std::runtime_error(aerr);
            }
            report.s4_ask_file_sha256 = sha256_file(args.ask_file);
            for (const auto & q : ask_questions) {
                if (x15_mini::pool_search_uses_text(q.effective_search)) ask_any_text = true;
                if (x15_mini::pool_search_uses_attn(q.effective_search)) ask_any_attn = true;
                if (!x15_mini::validate_ask_pos_gap_bound(
                        args.prefix, q.pos_gap, q.max_decode_tokens(), q.id, aerr)) {
                    throw std::runtime_error(aerr);
                }
                if (args.mtp_draft > 0 && q.is_generation() &&
                    q.effective_search != x15_mini::PoolSearchMode::kNone) {
                    throw std::runtime_error("--mtp-draft > 0: question '" + q.id + "' must use search=none");
                }
                if (q.max_decode_tokens() >= static_cast<size_t>(args.ctx_req)) {
                    throw std::runtime_error(
                        "Stage 4 question '" + q.id + "' max_decode_tokens=" +
                        std::to_string(q.max_decode_tokens()) + " >= --ctx=" + std::to_string(args.ctx_req));
                }
            }
            if (is_ask_fault && ask_questions.size() < 2u && effective_probe_end <= args.prefix) {
                throw std::runtime_error(
                    "--fault " + args.fault +
                    " requires at least 2 questions in --ask-file (or --probe-end > --prefix) so a restore occurs");
            }
            if (!args.ask_stops_path.empty()) {
                std::string serr;
                if (!x13_gen::parse_stops_json_file(args.ask_stops_path, ask_stops_cfg, serr)) {
                    throw std::runtime_error(serr);
                }
                ask_stops_cfg.sha256 = sha256_file(args.ask_stops_path);
                report.s4_ask_stops_sha256 = ask_stops_cfg.sha256;
            }
        }

        if (args.ask_stdin && !args.ask_stops_path.empty()) {
            std::string serr;
            if (!x13_gen::parse_stops_json_file(args.ask_stops_path, ask_stops_cfg, serr)) {
                throw std::runtime_error(serr);
            }
            ask_stops_cfg.sha256 = sha256_file(args.ask_stops_path);
            report.s4_ask_stops_sha256 = ask_stops_cfg.sha256;
        }

        // Stage 3 Fix #1: pre-flight e9/e8 & `--ctx` capacity check BEFORE loading DLLs or model!
        {
            const bool uses_attn_anywhere =
                x15_mini::pool_search_uses_attn(args.pool_search_mode) || ask_any_attn;
            std::string e9_err;
            if (!x15_mini::validate_e9_cli_args(
                    args.fetch_mode,
                    args.attn_rerank_pages, args.has_attn_rerank_pages,
                    args.attn_m, uses_attn_anywhere,
                    !args.shelf_ssd_path.empty(), args.has_shelf_ram_limit,
                    args.copy_batch, args.has_copy_batch,
                    args.copy_batch_mib, args.has_copy_batch_mib,
                    e9_err)) {
                throw std::runtime_error(e9_err);
            }
            uint64_t max_ask_total_tokens = args.ask_stdin ? args.ask_max_cells : 0ull;
            bool ask_has_pos_gap_gt0 = false;
            bool ask_has_squeeze_col = false;
            for (const auto & q : ask_questions) {
                max_ask_total_tokens = (std::max)(
                    max_ask_total_tokens, static_cast<uint64_t>(q.total_question_answer_tokens()));
                if (q.pos_gap > 0ull) ask_has_pos_gap_gt0 = true;
                if (q.has_pos_squeeze_col) ask_has_squeeze_col = true;
            }
            std::string e8_err;
            if (!x15_mini::validate_e8_cli_args(
                    args.fetch_mode,
                    args.pos_squeeze_max, args.has_pos_squeeze_max,
                    args.pos_squeeze_t1, args.has_pos_squeeze_t1,
                    args.pos_squeeze_t2, args.has_pos_squeeze_t2,
                    args.window_pages, args.chunk,
                    args.prefix, effective_probe_end, max_ask_total_tokens,
                    ask_has_pos_gap_gt0, ask_has_squeeze_col, e8_err)) {
                throw std::runtime_error(e8_err);
            }
        }
        uint64_t pool_probe_cont_need = 0ull;
        uint64_t pool_max_ask_need = args.ask_stdin ? args.ask_max_cells : 0ull;
        if (args.fetch_mode == "pool") {
            if (!args.freeze_window && effective_probe_end > args.prefix) {
                if (!args.session_load_dir.empty()) {
                    throw std::runtime_error(
                        "--session-load opens pages.bin read-only and requires --freeze-window 1 when probing beyond --prefix");
                }
                if (!args.session_save_dir.empty() && !args.shelf_ssd_path.empty()) {
                    throw std::runtime_error(
                        "--session-save with --shelf-ssd-path requires --freeze-window 1 when probing beyond --prefix "
                        "(committed session pages.bin is immutable)");
                }
            }
            if (effective_probe_end > args.prefix) {
                pool_probe_cont_need = args.freeze_window
                    ? (effective_probe_end - args.prefix)
                    : static_cast<uint64_t>(args.has_probe_batch ? args.probe_batch : args.batch);
            }
            for (const auto & q : ask_questions) {
                pool_max_ask_need = (std::max)(pool_max_ask_need, static_cast<uint64_t>(q.max_decode_tokens()));
            }
            uint64_t req_cells = 0ull;
            std::string cap_err;
            if (!x15_mini::validate_pool_ctx_capacity(
                    args.pool_pages, args.window_pages, kPageTokensStd, args.chunk,
                    pool_probe_cont_need, pool_max_ask_need, args.ctx_req, req_cells, cap_err)) {
                throw std::runtime_error(cap_err);
            }
        }

        if (std::filesystem::exists(args.out_dir)) {
            throw std::runtime_error("output directory already exists; refusing to overwrite: " + args.out_dir);
        }

        // Stage 7 (`e7`): Model 16 MiB head/tail fingerprint + Phase 1 fast-fail check on `--session-load`
        // BEFORE creating `--out` or loading the model!
        const bool is_session_save = !args.session_save_dir.empty();
        const bool is_session_load = !args.session_load_dir.empty();
        uint64_t session_model_file_size = 0ull;
        std::string session_model_head_sha;
        std::string session_model_tail_sha;
        x15_session::SessionMeta loaded_session_meta;
        x15_session::SessionFileSizes loaded_session_file_sizes;
        double t_session_load0 = 0.0;
        // with `--session-shrink-pool 1` the saved pool is larger on purpose, and the saved context may be larger too:
        // the fewer cells fit into a smaller `--ctx` (checked by validate_pool_ctx_capacity). Every other field must still match
        const auto session_pool_pages_to_match = [&]() -> uint32_t {
            return args.session_shrink_pool ? loaded_session_meta.pool_pages : args.pool_pages;
        };
        const auto session_ctx_to_match = [&](uint32_t mine, uint32_t saved) -> uint32_t {
            return args.session_shrink_pool && mine < saved ? saved : mine;
        };

        if (is_session_save || is_session_load) {
            std::string fperr;
            if (!x15_session::compute_model_head_tail_fingerprint(
                    args.model_path, session_model_file_size,
                    session_model_head_sha, session_model_tail_sha, fperr)) {
                throw std::runtime_error(fperr);
            }
        }
        if (is_session_load) {
            t_session_load0 = qpc_now_seconds();
            std::string serr;
            if (!x15_session::verify_session_dir_and_files(
                    args.session_load_dir, loaded_session_meta, loaded_session_file_sizes, serr)) {
                throw std::runtime_error(serr);
            }
            if (loaded_session_meta.prefix != args.prefix) {
                throw std::runtime_error(
                    "SESSION_MISMATCH: prefix saved=" + std::to_string(loaded_session_meta.prefix) +
                    " current=" + std::to_string(args.prefix));
            }
            if (!x15_session::verify_tokens_i32_matches_prefix(
                    (std::filesystem::path(args.session_load_dir) / "tokens.i32").string(),
                    tok.data(), args.prefix, serr)) {
                throw std::runtime_error(serr);
            }
            const bool prep_attn_early =
                x15_mini::pool_search_uses_attn(args.pool_search_mode) || ask_any_attn;
            if (prep_attn_early && !loaded_session_meta.has_kmean) {
                throw std::runtime_error(
                    "SESSION_KMEAN_MISSING: attention search requested but saved session has no kmean.f32 "
                    "(save with --search attn or --search text+attn to include kmean.f32)");
            }
            if (args.session_shrink_pool && args.pool_pages >= loaded_session_meta.pool_pages) {
                throw std::runtime_error(
                    "SESSION_SHRINK_FAIL: --pool-pages " + std::to_string(args.pool_pages) +
                    " must be smaller than the saved pool (" + std::to_string(loaded_session_meta.pool_pages) + ")");
            }
            // Fast pre-DLL/pre-model metadata check (model head/tail, ctx, batch, F, W, prefix, scaffold, layers)
            x15_session::SessionMeta pre_meta;
            pre_meta.model_file_size = session_model_file_size;
            pre_meta.model_head_16mib_sha256 = session_model_head_sha;
            pre_meta.model_tail_16mib_sha256 = session_model_tail_sha;
            pre_meta.dll_manifest_sha256 = loaded_session_meta.dll_manifest_sha256;
            pre_meta.dll_hashes = loaded_session_meta.dll_hashes;
            pre_meta.ctx_req = session_ctx_to_match(args.ctx_req, loaded_session_meta.ctx_req);
            pre_meta.batch = args.batch;
            pre_meta.pool_pages = session_pool_pages_to_match();
            pre_meta.window_pages = args.window_pages;
            pre_meta.prefix = args.prefix;
            pre_meta.scaffold_file_sha256 = report.scaffold_file_sha256;
            pre_meta.attn_layers = attn_layers;
            pre_meta.expect_recurrent_layers = args.expect_recurrent_layers;
            pre_meta.has_pos_squeeze_read = args.pos_squeeze_enabled();
            pre_meta.pos_squeeze_t1 = args.pos_squeeze_t1;
            pre_meta.pos_squeeze_t2 = args.pos_squeeze_t2;
            pre_meta.pos_squeeze_dmax = args.pos_squeeze_max;
            if (!x15_session::validate_session_meta_match(
                    loaded_session_meta, pre_meta, /*check_post_model_fields=*/false, serr)) {
                throw std::runtime_error(serr);
            }
        }

        report.tokens_sha256 = sha256_file(args.tokens_path);
        report.model_sha256 = sha256_file(args.model_path);
        if (has_replaced_probe) {
            report.probe_tokens_sha256 = sha256_file(args.probe_tokens_path);
        }

        auto check_timeout = [&](const std::string & where) -> bool {
            if (!args.has_time_limit) return false;
            const double elapsed = qpc_now_seconds() - t_prog0;
            if (elapsed >= args.time_limit_s) {
                report.status = "timeout";
                report.error = "time limit exceeded at " + where + " (" +
                               std::to_string(elapsed) + "s >= " + std::to_string(args.time_limit_s) + "s)";
                return true;
            }
            return false;
        };

        std::filesystem::create_directories(args.out_dir);
        out_dir_created = true;

        LlamaBackendGuard backend_guard;
        if (!verify_runtime_dlls(args.dll_dir, args.manifest, args.device, args.out_dir + TAT_SEP "dll-hashes.txt", report.dll_info)) {
            throw std::runtime_error("runtime DLL verification failed; model load skipped");
        }
        if (is_session_load) {
            x15_session::SessionMeta dll_meta;
            dll_meta.model_file_size = session_model_file_size;
            dll_meta.model_head_16mib_sha256 = session_model_head_sha;
            dll_meta.model_tail_16mib_sha256 = session_model_tail_sha;
            dll_meta.dll_manifest_sha256 = args.session_other_dll ? loaded_session_meta.dll_manifest_sha256 : report.dll_info.manifest_sha256;
            dll_meta.dll_hashes = args.session_other_dll ? loaded_session_meta.dll_hashes : report.dll_info.dll_sha256s;
            dll_meta.ctx_req = session_ctx_to_match(args.ctx_req, loaded_session_meta.ctx_req);
            dll_meta.batch = args.batch;
            dll_meta.pool_pages = session_pool_pages_to_match();
            dll_meta.window_pages = args.window_pages;
            dll_meta.prefix = args.prefix;
            dll_meta.scaffold_file_sha256 = report.scaffold_file_sha256;
            dll_meta.attn_layers = attn_layers;
            dll_meta.expect_recurrent_layers = args.expect_recurrent_layers;
            dll_meta.has_pos_squeeze_read = args.pos_squeeze_enabled();
            dll_meta.pos_squeeze_t1 = args.pos_squeeze_t1;
            dll_meta.pos_squeeze_t2 = args.pos_squeeze_t2;
            dll_meta.pos_squeeze_dmax = args.pos_squeeze_max;
            std::string serr;
            if (!x15_session::validate_session_meta_match(
                    loaded_session_meta, dll_meta, /*check_post_model_fields=*/false, serr)) {
                throw std::runtime_error(serr);
            }
        }

        ggml_backend_dev_t dev = ggml_backend_dev_by_name(args.device.c_str());
        if (!dev) {
            throw std::runtime_error("requested backend device not found: " + args.device);
        }
        ggml_backend_dev_t devices[] = {dev, nullptr};
        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers = args.ngl;
        mp.devices = devices;
        mp.load_mtp = (args.mtp_draft > 0);

        LlamaModelGuard model_guard(llama_model_load_from_file(args.model_path.c_str(), mp));
        if (!model_guard.ptr) {
            throw std::runtime_error("llama_model_load_from_file failed: " + args.model_path);
        }
        llama_model * model = model_guard.ptr;

        const int32_t vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
        const int32_t n_head_kv = llama_model_n_head_kv(model);
        const int32_t n_head = llama_model_n_head(model);
        const int32_t n_layer = llama_model_n_layer(model);
        if (vocab <= 0 || n_head_kv <= 0 || n_head <= 0 || n_layer <= 0) {
            throw std::runtime_error("invalid model geometry (vocab/heads/layers)");
        }
        for (int32_t il : attn_layers) {
            if (il < 0 || il >= n_layer) {
                throw std::runtime_error("expected attention layer out of range: " + std::to_string(il));
            }
        }
        char arch_buf[128] = {};
        const int32_t arch_len = llama_model_meta_val_str(model, "general.architecture", arch_buf, sizeof(arch_buf));
        const std::string arch_name = (arch_len > 0) ? std::string(arch_buf) : std::string("qwen35");
        int32_t head_dim_k = 0;
        if (!query_model_meta_int(model, arch_name + ".attention.key_length", head_dim_k)) {
            const int32_t n_embd = llama_model_n_embd(model);
            if ((n_embd % n_head) != 0) throw std::runtime_error("cannot infer attention.key_length");
            head_dim_k = n_embd / n_head;
        }
        int32_t head_dim_v = head_dim_k;
        (void)query_model_meta_int(model, arch_name + ".attention.value_length", head_dim_v);
        const int64_t n_embd_k_gqa = static_cast<int64_t>(n_head_kv) * static_cast<int64_t>(head_dim_k);
        const int64_t n_embd_v_gqa = static_cast<int64_t>(n_head_kv) * static_cast<int64_t>(head_dim_v);
        const uint32_t k_row_bytes = static_cast<uint32_t>(ggml_row_size(GGML_TYPE_Q4_0, n_embd_k_gqa));
        const uint32_t v_row_bytes = static_cast<uint32_t>(ggml_row_size(GGML_TYPE_Q4_0, n_embd_v_gqa));
        if (k_row_bytes == 0u || v_row_bytes == 0u) {
            throw std::runtime_error("computed Q4_0 K/V row bytes is zero");
        }

        // Validate token IDs against loaded vocab
        const size_t check_tok_n = (args.prefix > 0u)
            ? (has_replaced_probe ? static_cast<size_t>(args.prefix) : static_cast<size_t>(effective_probe_end))
            : 1u;
        for (size_t i = 0; i < check_tok_n; i++) {
            if (tok[i] < 0 || tok[i] >= vocab) {
                throw std::runtime_error("input token out of vocab at index " + std::to_string(i));
            }
        }
        for (size_t i = 0; i < probe_tok.size(); i++) {
            if (probe_tok[i] < 0 || probe_tok[i] >= vocab) {
                throw std::runtime_error("probe token out of vocab at index " + std::to_string(i));
            }
        }
        for (const auto & q : ask_questions) {
            for (size_t i = 0; i < q.prompt_tokens.size(); i++) {
                if (q.prompt_tokens[i] < 0 || q.prompt_tokens[i] >= vocab) {
                    throw std::runtime_error(
                        "ask question '" + q.id + "' prompt token out of vocab at index " + std::to_string(i));
                }
            }
            for (size_t i = 0; i < q.answer_tokens.size(); i++) {
                if (q.answer_tokens[i] < 0 || q.answer_tokens[i] >= vocab) {
                    throw std::runtime_error(
                        "ask question '" + q.id + "' answer token out of vocab at index " + std::to_string(i));
                }
            }
        }

        // Configure context (exact parity with `gprep_stream.cpp:18805-18820`, plus `F > 0` fetch-slot mode)
        const bool is_pool_mode = (args.fetch_mode == "pool");
        const uint32_t effective_ctx_batch =
            ((args.fetch_mode == "text" ||
              (is_pool_mode && args.pool_search_mode == x15_mini::PoolSearchMode::kNone)) &&
             args.has_probe_batch)
                ? (std::max)(args.batch, args.probe_batch)
                : args.batch;
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = args.ctx_req;
        cp.n_batch = effective_ctx_batch;
        cp.n_ubatch = effective_ctx_batch;
        cp.n_seq_max = (!is_pool_mode && args.fetch_slots > 0u) ? 2u : 1u;
        cp.n_rs_seq = static_cast<uint32_t>(args.mtp_draft);  // recurrent snapshots to undo wrong drafts
        cp.type_k = GGML_TYPE_Q4_0;
        cp.type_v = GGML_TYPE_Q4_0;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.kv_unified = (!is_pool_mode && args.fetch_slots > 0u);
        cp.offload_kqv = true;
        if (args.has_threads) {
            cp.n_threads = args.threads;
            cp.n_threads_batch = args.threads;
        }
        cp.cb_eval = &mini_eval_callback;
        cp.cb_eval_user_data = &cb_state;

        LlamaContextGuard ctx_guard(llama_init_from_model(model, cp));
        if (!ctx_guard.ptr) {
            throw std::runtime_error("llama_init_from_model failed");
        }
        llama_context * ctx = ctx_guard.ptr;
        llama_memory_t mem = llama_get_memory(ctx);
        if (!mem) {
            throw std::runtime_error("llama_get_memory returned null");
        }

        // the NextN head is created before the document is read, so that missing memory shows up at once
        x15_mtp::Head mtp_head;
        std::vector<uint8_t> mtp_strict_tok;  // words with a number (never taken loosely)
        if (args.mtp_draft > 0) {
            size_t mtp_max_rows = args.ask_stdin ? static_cast<size_t>(args.ask_max_cells) : 1u;  // stdin: no question is known yet
            for (const auto & q : ask_questions) {
                if (q.is_generation()) {
                    mtp_max_rows = (std::max)(mtp_max_rows, q.max_decode_tokens() + 1u);
                }
            }
            std::string merr;
            std::vector<int32_t> mtp_vocab;
            if (!args.mtp_vocab_file.empty()) {
                const std::vector<llama_token> v = read_tokens(args.mtp_vocab_file);
                mtp_vocab.assign(v.begin(), v.end());
                if (mtp_vocab.empty()) {
                    throw std::runtime_error("--mtp-vocab-file is empty");
                }
            }
            if (!mtp_head.init(
                    model, ctx, mtp_max_rows, effective_ctx_batch, args.mtp_draft,
                    args.has_threads ? static_cast<int32_t>(args.threads) : 0, mtp_vocab, args.mtp_chain, merr)) {
                throw std::runtime_error(merr);
            }
            std::cout << "mtp_head_options chain=" << (args.mtp_chain ? 1 : 0) << " vocab=" << mtp_vocab.size()
                      << " lookup_min=" << args.mtp_lookup_min << "\n";
            std::cout << "mtp_head_ready draft=" << args.mtp_draft << " head_ctx=" << mtp_head.n_ctx()
                      << " snapshots=" << llama_n_rs_seq(ctx) << "\n";
        }

        const uint32_t actual_n_ctx = llama_n_ctx(ctx);
        const uint32_t actual_n_ubatch = llama_n_ubatch(ctx);
        report.ctx_actual = actual_n_ctx;
        report.threads_actual = llama_n_threads(ctx);
        report.threads_batch_actual = llama_n_threads_batch(ctx);
        if (is_session_load) {
            x15_session::SessionMeta post_meta;
            post_meta.model_file_size = session_model_file_size;
            post_meta.model_head_16mib_sha256 = session_model_head_sha;
            post_meta.model_tail_16mib_sha256 = session_model_tail_sha;
            post_meta.dll_manifest_sha256 = args.session_other_dll ? loaded_session_meta.dll_manifest_sha256 : report.dll_info.manifest_sha256;
            post_meta.dll_hashes = args.session_other_dll ? loaded_session_meta.dll_hashes : report.dll_info.dll_sha256s;
            post_meta.ctx_req = session_ctx_to_match(args.ctx_req, loaded_session_meta.ctx_req);
            post_meta.ctx_actual = session_ctx_to_match(actual_n_ctx, loaded_session_meta.ctx_actual);
            post_meta.batch = args.batch;
            post_meta.pool_pages = session_pool_pages_to_match();
            post_meta.window_pages = args.window_pages;
            post_meta.prefix = args.prefix;
            post_meta.scaffold_file_sha256 = report.scaffold_file_sha256;
            post_meta.kv_type_k = static_cast<int32_t>(GGML_TYPE_Q4_0);
            post_meta.kv_type_v = static_cast<int32_t>(GGML_TYPE_Q4_0);
            post_meta.k_row_bytes = k_row_bytes;
            post_meta.v_row_bytes = v_row_bytes;
            post_meta.attn_layers = attn_layers;
            post_meta.expect_recurrent_layers = args.expect_recurrent_layers;
            post_meta.vocab_size = vocab;
            post_meta.n_head = n_head;
            post_meta.n_head_kv = n_head_kv;
            post_meta.head_dim_k = head_dim_k;
            post_meta.head_dim_v = head_dim_v;
            post_meta.has_pos_squeeze_read = args.pos_squeeze_enabled();
            post_meta.pos_squeeze_t1 = args.pos_squeeze_t1;
            post_meta.pos_squeeze_t2 = args.pos_squeeze_t2;
            post_meta.pos_squeeze_dmax = args.pos_squeeze_max;
            std::string serr;
            if (!x15_session::validate_session_meta_match(
                    loaded_session_meta, post_meta, /*check_post_model_fields=*/true, serr)) {
                throw std::runtime_error(serr);
            }
        }
        if (effective_ctx_batch > actual_n_ubatch || effective_ctx_batch > actual_n_ctx) {
            throw std::runtime_error(
                "effective ubatch/ctx smaller than required batch (batch=" + std::to_string(effective_ctx_batch) +
                ", ubatch=" + std::to_string(actual_n_ubatch) + ", ctx_actual=" + std::to_string(actual_n_ctx) + ")");
        }

        const uint64_t fetch_tokens_u64 = static_cast<uint64_t>(args.fetch_slots) * static_cast<uint64_t>(kPageTokensStd);
        if (fetch_tokens_u64 >= static_cast<uint64_t>(actual_n_ctx)) {
            throw std::runtime_error(
                "--fetch-slots * 64 (" + std::to_string(fetch_tokens_u64) +
                ") must be strictly < ctx_actual (" + std::to_string(actual_n_ctx) + ")");
        }
        const uint32_t fetch_tokens = static_cast<uint32_t>(fetch_tokens_u64);

        std::string err;
        if (!cb_state.tensors.init(attn_layers, actual_n_ctx, n_embd_k_gqa, n_embd_v_gqa, k_row_bytes, v_row_bytes, err)) {
            throw std::runtime_error(err);
        }
        // Stage 3 Fix #5: verify discovered persistent KV buffers reside on the requested backend device
        if (is_gpu_device(args.device) && (args.ngl >= n_layer || args.ngl < 0)) {
            cb_state.tensors.set_expected_device(args.device, /*require_non_host=*/true);
        } else if (args.device == "CPU") {
            cb_state.tensors.set_expected_device("CPU", /*require_non_host=*/false);
        }

        x15_mini::KvSlotTracker tracker;
        if (!tracker.init(actual_n_ctx, fetch_tokens, err)) {
            throw std::runtime_error(err);
        }

        if (is_pool_mode) {
            // =========================================================================
            // Stage 3 (`--fetch pool`): Unified GPU Pool
            //   - Zero mask rewriting (`mask_writes_count == 0`).
            //   - Pool slots [0, F*64) live naturally in seq_id=0 and are NEVER seq_rm'd.
            //   - Doc <= F+W pages => 0 seq_rm, 0 evictions, 0 GPU pool overwrites =>
            //     0-bit identical to Path A (dense).
            // =========================================================================
            report.stage3_ran = true;
            const uint32_t n_layers_u32 = static_cast<uint32_t>(attn_layers.size());
            const uint64_t pool_tokens_u64 =
                static_cast<uint64_t>(args.pool_pages) * static_cast<uint64_t>(kPageTokensStd);
            if (pool_tokens_u64 > static_cast<uint64_t>(actual_n_ctx)) {
                throw std::runtime_error(
                    "--pool-pages * 64 (" + std::to_string(pool_tokens_u64) +
                    ") exceeds ctx_actual (" + std::to_string(actual_n_ctx) + ")");
            }
            {
                uint64_t req_cells = 0ull;
                if (!x15_mini::validate_pool_ctx_capacity(
                        args.pool_pages, args.window_pages, kPageTokensStd, args.chunk,
                        pool_probe_cont_need, pool_max_ask_need, actual_n_ctx, req_cells, err)) {
                    throw std::runtime_error(err);
                }
            }

            const bool has_ask = args.ask_stdin || !ask_questions.empty();
            const bool read_fetch_text = (args.read_fetch_mode == x15_mini::PoolReadFetchMode::kText);
            const bool probe_use_text = x15_mini::pool_search_uses_text(args.pool_search_mode);
            const bool probe_use_attn = x15_mini::pool_search_uses_attn(args.pool_search_mode);
            // prepare single shared TextPageIndex whenever prefill read-fetch,
            // continuation probe, or any question in `--ask-file` uses text search.
            const bool prep_text = probe_use_text || ask_any_text || read_fetch_text;
            const bool prep_attn = probe_use_attn || ask_any_attn;
            const bool prep_q_cap = prep_attn || args.dump_q;
            if (prep_attn && (head_dim_k != 256 || (n_head % n_head_kv) != 0)) {
                throw std::runtime_error(
                    "--fetch pool with attention search requires head_dim_k==256 and n_head%n_head_kv==0");
            }
            if ((args.fault == "pool-wrong-page" || args.fault == "pool-wrong-record" || args.fault == "pool-future-q") &&
                effective_probe_end <= args.prefix + 1u && !has_ask) {
                throw std::runtime_error("--fault " + args.fault + " requires at least 1 probe or ask decode row");
            }

            const uint32_t total_prefix_pages = static_cast<uint32_t>(args.prefix / kPageTokensStd);
            const uint32_t total_end_pages = static_cast<uint32_t>(
                (effective_probe_end + kPageTokensStd - 1u) / kPageTokensStd);
            const uint32_t max_pool_pages =
                (std::max)(total_prefix_pages, (std::max)(total_end_pages, args.pool_pages));
            const uint32_t max_grad_pages = args.freeze_window
                ? ((total_prefix_pages > args.window_pages) ? (total_prefix_pages - args.window_pages) : 0u)
                : ((total_end_pages > args.window_pages) ? (total_end_pages - args.window_pages) : 0u);

            // Stage 7: post-geometry free-space check & `.partial` creation BEFORE prefill / SSD alloc
            std::string session_save_partial_dir;
            if (is_session_save) {
                const uint64_t layer_kv_b =
                    static_cast<uint64_t>(kPageTokensStd) * static_cast<uint64_t>(k_row_bytes + v_row_bytes);
                const uint32_t aligned_slot_b = tat_shelf::detail::align_up_u32(
                    static_cast<uint32_t>(layer_kv_b), tat_shelf::kSectorAlignBytes);
                const uint64_t est_cells_b =
                    (static_cast<uint64_t>(args.pool_pages) + static_cast<uint64_t>(args.window_pages)) *
                    static_cast<uint64_t>(kPageTokensStd) * static_cast<uint64_t>(n_layers_u32) *
                    static_cast<uint64_t>(k_row_bytes + v_row_bytes) + (64ULL << 20);
                const uint64_t est_pages_b = (max_grad_pages > 0u)
                    ? (4096ULL + static_cast<uint64_t>(max_grad_pages) * static_cast<uint64_t>(n_layers_u32) *
                                 static_cast<uint64_t>(aligned_slot_b))
                    : 0ULL;
                const uint64_t est_pmeta_b =
                    64ULL + static_cast<uint64_t>(max_grad_pages) *
                    (4ULL + static_cast<uint64_t>(n_layers_u32) * 8ULL);
                const uint64_t est_kmean_b = prep_attn
                    ? (static_cast<uint64_t>(max_grad_pages) * static_cast<uint64_t>(n_layers_u32) *
                       static_cast<uint64_t>(n_head_kv) * static_cast<uint64_t>(head_dim_k) * sizeof(float))
                    : 0ULL;
                const uint64_t est_state_b =
                    (16ULL << 20) + static_cast<uint64_t>(vocab) * sizeof(float);
                const uint64_t est_toks_b = args.prefix * sizeof(llama_token);
                const uint64_t est_total_write_b =
                    est_cells_b + est_pages_b + est_pmeta_b + est_kmean_b + est_state_b + est_toks_b + (1ULL << 20);
                uint64_t avail_post = 0ull;
                if (!x15_session::check_free_disk_space_for_session(
                        args.session_save_dir, est_total_write_b, args.session_min_free_bytes, avail_post, err)) {
                    throw std::runtime_error(err);
                }
                session_save_partial_dir = x15_session::make_partial_dir_path(args.session_save_dir);
                std::filesystem::create_directories(session_save_partial_dir);
            }

            if (!is_session_load) {
                if (args.shelf_ssd_path.empty()) {
                    // Default RAM-only path: stays on existing `ShelfRam` (0-bit identical to snap-e5)
                    if (!shelf.init(n_layers_u32, kPageTokensStd, k_row_bytes, v_row_bytes, max_grad_pages, err)) {
                        throw std::runtime_error(err);
                    }
                    pool_shelf.bind_ram(shelf);
                } else {
                    // 2-tier RAM+SSD path (`ShelfTiered` -> `PageShelf` OVERLAPPED IOCP + XXH64)
                    const uint64_t est_total_bytes =
                        static_cast<uint64_t>(max_grad_pages) * static_cast<uint64_t>(n_layers_u32) *
                        static_cast<uint64_t>(kPageTokensStd) *
                        static_cast<uint64_t>(k_row_bytes + v_row_bytes);

                    // Startup host RAM headroom guard (warning only; recorded in mini.json `shelf.warnings`)
                    if (args.shelf_ram_limit_bytes > 0ull) {
                        MEMORYSTATUSEX ms{};
                        ms.dwLength = sizeof(ms);
                        if (::GlobalMemoryStatusEx(&ms)) {
                            constexpr uint64_t kHostSafetyHeadroom = 6ULL * 1024ULL * 1024ULL * 1024ULL;
                            if (ms.ullAvailPhys <= kHostSafetyHeadroom ||
                                args.shelf_ram_limit_bytes > ms.ullAvailPhys - kHostSafetyHeadroom) {
                                std::ostringstream woss;
                                woss << "--shelf-ram-limit-gib=" << std::fixed << std::setprecision(3)
                                     << args.shelf_ram_limit_gib
                                     << " leaves <6 GiB headroom vs avail_phys="
                                     << (static_cast<double>(ms.ullAvailPhys) / (1024.0 * 1024.0 * 1024.0))
                                     << " GiB (non-shelf RAM + 4 GiB floor may be tight)";
                                const std::string wmsg = woss.str();
                                std::cerr << "WARNING: " << wmsg << "\n";
                                report.s3_shelf_warnings.push_back(wmsg);
                            }
                        }
                    } else if (est_total_bytes > 1ULL * 1024ULL * 1024ULL * 1024ULL) {
                        std::ostringstream woss;
                        woss << "--shelf-ram-limit-gib=0 disables the RAM LRU cache for estimated "
                             << std::fixed << std::setprecision(2)
                             << (static_cast<double>(est_total_bytes) / (1024.0 * 1024.0 * 1024.0))
                             << " GiB shelf (100% SSD reads)";
                        const std::string wmsg = woss.str();
                        std::cerr << "WARNING: " << wmsg << "\n";
                        report.s3_shelf_warnings.push_back(wmsg);
                    }

                    x15_mini::ShelfTieredConfig scfg;
                    scfg.ram_limit_bytes = args.shelf_ram_limit_bytes;
                    // On `--session-save`, write SSD shelf directly into `<save_dir>.partial\pages.bin`
                    // (0 extra copy, atomic commit via `.partial` -> final rename!).
                    scfg.ssd_path = is_session_save
                        ? (std::filesystem::path(session_save_partial_dir) / "pages.bin").string()
                        : args.shelf_ssd_path;
                    scfg.keep_ssd_file = is_session_save ? true : args.shelf_keep;
                    scfg.max_write_bytes = args.shelf_max_write_bytes;
                    if (is_session_save) {
                        scfg.min_free_disk_margin_bytes = args.session_min_free_bytes;
                    }
                    scfg.ssd_capacity_pages = (std::max)(static_cast<size_t>(max_grad_pages), static_cast<size_t>(1u));
                    scfg.eager_open_ssd = (max_grad_pages > 0u) && (est_total_bytes > args.shelf_ram_limit_bytes);
                    if (!tiered_shelf.init(
                            n_layers_u32, kPageTokensStd, k_row_bytes, v_row_bytes,
                            static_cast<size_t>(max_grad_pages), scfg, err)) {
                        throw std::runtime_error(err);
                    }
                    pool_shelf.bind_tiered(tiered_shelf, scfg.ssd_path);
                }
                active_pool_shelf_ptr = &pool_shelf;
                active_step_wait_ms_ptr = &s3_step_wait_ms;
            }

            // Incremental prefill shelf SHA-256 over strictly ascending graduated page IDs
            // (avoids full SSD readback on 1M-token runs while remaining 0-bit identical to
            //  `compute_shelf_ordered_sha256`!).
            CngIncrementalSha256 prefill_shelf_sha;
            bool prefill_shelf_sha_ok = false;
            int64_t prefill_shelf_sha_last_pid = -1;
            size_t prefill_shelf_sha_pages = 0u;
            if (!is_session_load && !args.shelf_ssd_path.empty()) {
                std::string sha_init_err;
                if (!prefill_shelf_sha.init(sha_init_err)) {
                    throw std::runtime_error("Stage 3 incremental shelf SHA-256 init failed: " + sha_init_err);
                }
                prefill_shelf_sha_ok = true;
            }

            const uint32_t init_pool_pages = (std::min)(args.pool_pages, total_prefix_pages);
            if (!is_session_load) {
                if (!pool_rt.init(n_layers_u32, args.pool_pages, max_pool_pages, user_excluded_pages, err)) {
                    throw std::runtime_error(err);
                }
                active_pool_rt_ptr = &pool_rt;
                if (!pool_rt.register_initial_pages(init_pool_pages, err)) {
                    throw std::runtime_error(err);
                }
            }

            // Optional batched GPU H2D copy writer (`--copy-batch 1`).
            // Declared inside `if (is_pool_mode)` (strictly AFTER `ctx_guard`/`model_guard`/`backend_guard`)
            // so C++ RAII always destroys `GpuBatchWriter` BEFORE `llama_free`/`llama_model_free`.
            struct CopyWriterScopeGuard {
                std::unique_ptr<x15_copy::GpuBatchWriter> writer;
                RunReport & rep;
                const x15_copy::GpuBatchWriter * & obs_ptr;
                int32_t & obs_mib;
                x15_mini::PoolRuntimeState & prt;
                MiniEvalCallbackState & cbs;
                int32_t mib = 0;

                void snapshot() noexcept {
                    if (writer) {
                        rep.copy_batch_active = true;
                        rep.copy_batch_staging_mib = mib;
                        rep.copy_batch_pinned = writer->staging_is_pinned();
                        rep.copy_batch_stats = writer->stats();
                    }
                }
                ~CopyWriterScopeGuard() {
                    snapshot();
                    obs_ptr = nullptr;
                    obs_mib = 0;
                    prt.copy_writer_check_ptr = nullptr;
                    cbs.copy_writer_check_ptr = nullptr;
                    writer.reset();
                }
            } copy_writer_guard{
                nullptr, report, active_copy_writer_ptr, active_copy_writer_mib,
                pool_rt, cb_state, args.copy_batch_mib
            };

            auto ensure_copy_writer_init = [&]() {
                if (!args.copy_batch || copy_writer_guard.writer != nullptr) {
                    return;
                }
                ggml_backend_dev_t kv_dev = nullptr;
                if (!x15_mini::resolve_kv_tensors_device(cb_state.tensors, kv_dev, err)) {
                    throw std::runtime_error("Stage 3 copy-batch device resolution failed: " + err);
                }
                auto w = std::make_unique<x15_copy::GpuBatchWriter>();
                const size_t staging_bytes =
                    static_cast<size_t>(args.copy_batch_mib) * 1024u * 1024u;
                if (!w->init(kv_dev, staging_bytes, err)) {
                    throw std::runtime_error("Stage 3 GpuBatchWriter::init failed: " + err);
                }
                active_copy_writer_ptr = w.get();
                active_copy_writer_mib = args.copy_batch_mib;
                pool_rt.copy_writer_check_ptr = w.get();
                cb_state.copy_writer_check_ptr = w.get();
                copy_writer_guard.writer = std::move(w);
                copy_writer_guard.snapshot();
            };

            // Optional position squeeze state & RAII guard.
            // Declared AFTER `copy_writer_guard` so worker threads shut down and stats snapshot
            // strictly BEFORE `GpuBatchWriter`, `ctx_guard`, `model_guard`, and `backend_guard`.
            x15_mini::PosSqueeze pos_squeeze;
            if (args.pos_squeeze_enabled()) {
                // The K turn assumes that llama.cpp mixes each stored K row (its default for quantized KV)
                char mix_env[64] = {};
                const DWORD mix_env_len = GetEnvironmentVariableA(
                    "LLAMA_ATTN_ROT_DISABLE", mix_env, sizeof(mix_env));
                if (mix_env_len >= sizeof(mix_env) || (mix_env_len > 0 && std::atoi(mix_env) != 0)) {
                    throw std::runtime_error(
                        "POS_SQUEEZE_NEEDS_MIXED_K: --pos-squeeze-max cannot be used with LLAMA_ATTN_ROT_DISABLE");
                }
                const int sq_threads = (std::min)(
                    x15_mini::kPosSqueezeMaxWorkers, (std::max)(1, report.threads_actual));
                if (!pos_squeeze.init(
                        args.pos_squeeze_t1, args.pos_squeeze_t2, args.pos_squeeze_max,
                        n_layers_u32, args.pool_pages, max_pool_pages,
                        static_cast<uint32_t>(n_head_kv), static_cast<uint32_t>(head_dim_k),
                        kPageTokensStd, k_row_bytes, /*track_kmean=*/prep_attn, sq_threads, err)) {
                    throw std::runtime_error("Stage 3 PosSqueeze::init failed: " + err);
                }
                active_pos_squeeze_ptr = &pos_squeeze;
                pool_rt.pos_squeeze_check_ptr = &pos_squeeze;
            }
            struct PosSqueezeScopeGuard {
                x15_mini::PosSqueeze & ps;
                RunReport & rep;
                const x15_mini::PosSqueeze * & obs_ptr;
                x15_mini::PoolRuntimeState & prt;
                void snapshot() noexcept {
                    if (ps.enabled) {
                        rep.pos_squeeze_active = true;
                        rep.pos_squeeze_stats = ps.snapshot_stats();
                    }
                }
                ~PosSqueezeScopeGuard() {
                    snapshot();
                    obs_ptr = nullptr;
                    prt.pos_squeeze_check_ptr = nullptr;
                    ps.shutdown();
                }
            } pos_squeeze_guard{pos_squeeze, report, active_pos_squeeze_ptr, pool_rt};
            x15_mini::PosSqueeze * const pos_squeeze_ptr = pos_squeeze.enabled ? &pos_squeeze : nullptr;

            // Initialize optional FastPageSearch (AVX-512 VNNI, fail-closed)
            fps::Config fast_search_cfg;
            fps::FastPageSearch fast_search;
            if (prep_attn) {
                (void)ggml_fp16_to_fp32(x15_mini::kMaskFp16PosZero);
                float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim_k));
                (void)query_model_meta_float(model, arch_name + ".attention.scale", attn_scale);
                fast_search_cfg.n_layers = static_cast<int>(n_layers_u32);
                fast_search_cfg.n_head = n_head;
                fast_search_cfg.n_kv = n_head_kv;
                fast_search_cfg.dim = head_dim_k;
                fast_search_cfg.scale = attn_scale;
                fast_search_cfg.max_pages = static_cast<int>((std::max)(max_pool_pages, 1u));
                fast_search_cfg.n_threads = (std::min)(8, (std::max)(1, report.threads_actual));
                fast_search_cfg.rerank_pages = args.attn_rerank_pages;
                if (!is_session_load) {
                    if (!fast_search.init(fast_search_cfg, err)) {
                        throw std::runtime_error("Stage 3 FastPageSearch::init failed: " + err);
                    }
                    if (!x15_mini::bind_fast_search_rerank_source(
                            fast_search, pool_shelf, fast_search_cfg.rerank_pages, err)) {
                        throw std::runtime_error("Stage 3 FastPageSearch::set_page_k_source failed: " + err);
                    }
                    if (!x15_mini::bind_fast_search_turn_source(
                            fast_search, pos_squeeze_ptr, fast_search_cfg.rerank_pages, err)) {
                        throw std::runtime_error("Stage 3 FastPageSearch::set_page_turn_source failed: " + err);
                    }
                }
            }

            // Initialize optional Q capture (matching `gprep_stream.cpp:18855-18862`)
            x15_mini::PoolQCaptureState pool_q_cap;
            if (prep_q_cap) {
                char env_rot_buf[64] = {};
                const DWORD env_rot_len = GetEnvironmentVariableA(
                    "LLAMA_ATTN_ROT_DISABLE", env_rot_buf, sizeof(env_rot_buf));
                const bool rot_disabled =
                    (env_rot_len > 0 && env_rot_len < sizeof(env_rot_buf) && std::atoi(env_rot_buf) != 0);
                const bool expect_k_rot =
                    !rot_disabled && ggml_is_quantized(GGML_TYPE_Q4_0) && ((head_dim_k % 64) == 0);
                if (!pool_q_cap.configure(n_head, head_dim_k, expect_k_rot, attn_layers, err)) {
                    throw std::runtime_error(err);
                }
            }

            // Initialize optional TextPageIndex (graduated non-pinned non-excluded pages only)
            tat_text_index::TextPageIndex text_idx(args.window_pages, kSinkPages, kPageTokensStd);
            tat_text_index::PageMask text_banned;
            auto rebuild_text_banned = [&](uint32_t limit_pages) {
                text_banned.clear();
                text_banned.reserve(limit_pages);
                for (uint32_t p = 0u; p < kSinkPages && p < limit_pages; p++) {
                    text_banned.add(p);
                }
                for (uint32_t p = kSinkPages; p < limit_pages; p++) {
                    if (is_scaffold_page(p, scaffold_mask_ptr)) {
                        text_banned.add(p);
                    }
                }
                for (int ep : user_excluded_pages) {
                    if (ep >= 0 && static_cast<uint32_t>(ep) < limit_pages) {
                        text_banned.add(static_cast<uint32_t>(ep));
                    }
                }
            };
            if (prep_text) {
                text_idx.set_freeze_far(true);
                rebuild_text_banned(max_pool_pages);
            }

            auto is_pin_page = [&](uint32_t p) -> bool {
                return (p < kSinkPages) || is_scaffold_page(p, scaffold_mask_ptr);
            };

            // Pre-compute planned prefill graduation & eviction event counts (for events 0, 1, last audit)
            const auto grad_steps_s3 = compute_stream_graduation_schedule(
                static_cast<size_t>(args.prefix), args.chunk, args.window_pages, kPageTokensStd);
            uint64_t planned_s3_evict_events = 0ull;
            uint64_t planned_s3_grad_events = 0ull;
            for (const auto & st : grad_steps_s3) {
                if (st.second > st.first) {
                    planned_s3_grad_events++;
                    if (st.second > args.pool_pages) {
                        planned_s3_evict_events++;
                    }
                }
            }

            std::vector<float> prefill_last_logits;
            std::string prefill_logits_sha256;
            std::vector<uint8_t> rec_end;
            std::vector<uint8_t> rec_buf_before;
            std::vector<uint8_t> rec_buf_after;
            std::vector<uint8_t> scratch_copy;
            std::vector<uint8_t> scratch_verify;
            std::vector<float> km_row_scratch;
            std::vector<float> km_head_scratch;
            std::vector<float> km_layer_scratch;
            std::vector<pool::Load> loads_tmp;

            // Stage 7 (`e7`): optional streaming `kmean.f32` (save) or RAM buffer (reload-inplace)
            std::ofstream s7_kmean_stream;
            std::string s7_kmean_partial_path;
            uint64_t s7_kmean_pages_written = 0ull;
            std::vector<float> s7_page_kmean_buf;
            std::vector<float> s7_inplace_kmean_f32;

            uint64_t s3_grad_event_idx = 0ull;
            uint64_t s3_evict_event_idx = 0ull;
            uint64_t s3_live_evict_event_idx = 0ull;
            uint32_t cur_far = 0u;
            bool check_mask_next_batch = true;

            // Reusable graduation helper for BOTH prefill and live continuation (`--freeze-window 0`).
            // Also ready for future prefill-time search hooks (`#1835` item C).
            auto graduate_range_s3 = [&](
                uint32_t from_p,
                uint32_t to_p,
                int32_t last_decoded_pos,
                bool is_prefill_phase,
                int64_t cur_row_idx,
                bool is_final_live_event,
                uint32_t * step_loads_acc,
                double * step_wait_s_acc = nullptr
            ) {
                if (to_p <= from_p) return;
                const bool verify_grad_rb = is_prefill_phase
                    ? ((s3_grad_event_idx < 2ull) || (s3_grad_event_idx + 1ull == planned_s3_grad_events))
                    : (s3_grad_event_idx < 2ull);
                std::vector<uint32_t> evict_ge_f;
                for (uint32_t p = from_p; p < to_p; p++) {
                    if (p >= args.pool_pages) evict_ge_f.push_back(p);
                }
                const bool has_ge_f = !evict_ge_f.empty();
                const uint64_t cur_ev_idx = is_prefill_phase ? s3_evict_event_idx : s3_live_evict_event_idx;
                const bool verify_ev_inv = has_ge_f && x15_mini::should_audit_recurrent_invariance(
                    args.audit_mode, is_prefill_phase, cur_ev_idx, planned_s3_evict_events, is_final_live_event);

                const double t_ev0 = qpc_now_seconds();
                llama_synchronize(ctx);

                std::string rec_sha_before;
                if (verify_ev_inv) {
                    const double t_ra0 = qpc_now_seconds();
                    if (!capture_recurrent_partial_into(ctx, rec_buf_before, err)) {
                        throw std::runtime_error("Stage 3 pre-seq_rm recurrent capture failed: " + err);
                    }
                    std::vector<LayerStats> rstats;
                    if (!analyze_recurrent(rec_buf_before, args.expect_recurrent_layers, rstats, err)) {
                        throw std::runtime_error("Stage 3 pre-seq_rm 48-GDN analysis failed: " + err);
                    }
                    rec_sha_before = sha256_bytes(rec_buf_before.data(), rec_buf_before.size());
                    report.s3_audit_seconds += (qpc_now_seconds() - t_ra0);
                }

                // 1. Archive ALL newly graduated pages [from_p, to_p) into ShelfRam & optional FastPageSearch
                for (uint32_t p = from_p; p < to_p; p++) {
                    if (!is_prefill_phase && p < args.pool_pages && p >= pool_rt.active_pool_slots) {
                        // Defensive fallback if short-doc page wasn't already registered on first cell
                        if (!pool_rt.register_live_initial_page_if_needed(
                                static_cast<int32_t>(p * kPageTokensStd), kPageTokensStd, err)) {
                            throw std::runtime_error("Stage 3 live set_initial failed: " + err);
                        }
                    }
                    if (p < args.pool_pages) {
                        std::vector<x15_mini::SlotRun> runs;
                        if (!tracker.collect_page_slot_runs(p, kPageTokensStd, runs, err) ||
                            runs.size() != 1u || runs[0].slot_start != p * kPageTokensStd ||
                            runs[0].count != kPageTokensStd) {
                            throw std::runtime_error(
                                "Stage 3 initial pool page=" + std::to_string(p) +
                                " physical slots drifted from [" + std::to_string(p * kPageTokensStd) + ",+64)");
                        }
                    } else {
                        std::vector<x15_mini::SlotRun> runs;
                        if (!tracker.collect_page_slot_runs(p, kPageTokensStd, runs, err)) {
                            throw std::runtime_error(err);
                        }
                        for (const auto & r : runs) {
                            if (static_cast<uint64_t>(r.slot_start) < pool_tokens_u64) {
                                throw std::runtime_error(
                                    "Stage 3 POOL_SLOT_PROTECTION_BREACH: page=" + std::to_string(p) +
                                    " (>= F) occupied reserved pool cell=" + std::to_string(r.slot_start));
                            }
                        }
                    }

                    uint64_t copied_b = 0ull;
                    if (!x15_mini::evict_page_to_shelf(
                            tracker, cb_state.tensors, pool_shelf, p,
                            verify_grad_rb, scratch_copy, scratch_verify, copied_b, err)) {
                        throw std::runtime_error(err);
                    }
                    if (is_prefill_phase && prefill_shelf_sha_ok) {
                        if (static_cast<int64_t>(p) <= prefill_shelf_sha_last_pid) {
                            prefill_shelf_sha_ok = false;
                        } else {
                            std::string sha_upd_err;
                            if (!prefill_shelf_sha.update(
                                    scratch_copy.data(), scratch_copy.size(), sha_upd_err)) {
                                throw std::runtime_error(
                                    "Stage 3 incremental shelf SHA-256 update failed: " + sha_upd_err);
                            }
                            prefill_shelf_sha_last_pid = static_cast<int64_t>(p);
                            prefill_shelf_sha_pages++;
                        }
                    }
                    if (verify_grad_rb) {
                        report.shelf_readback_checks++;
                    }
                    if (p >= args.pool_pages) {
                        report.evict_bytes += copied_b;
                    }
                    if (prep_attn) {
                        const double t_km0 = qpc_now_seconds();
                        const bool want_s7_kmean =
                            is_prefill_phase && (is_session_save || args.session_reload_inplace);
                        if (!x15_mini::add_shelf_page_kmean_to_fast_search(
                                pool_shelf, p, n_head_kv, head_dim_k, fast_search,
                                km_row_scratch, km_head_scratch, km_layer_scratch, err,
                                scratch_copy.data(),
                                want_s7_kmean ? &s7_page_kmean_buf : nullptr,
                                pos_squeeze_ptr)) {
                            throw std::runtime_error(err);
                        }
                        if (want_s7_kmean) {
                            if (static_cast<uint64_t>(p) != s7_kmean_pages_written) {
                                throw std::runtime_error(
                                    "SESSION_KMEAN_ORDER_DRIFT: graduated page=" + std::to_string(p) +
                                    " expected=" + std::to_string(s7_kmean_pages_written));
                            }
                            if (is_session_save) {
                                s7_kmean_stream.write(
                                    reinterpret_cast<const char *>(s7_page_kmean_buf.data()),
                                    static_cast<std::streamsize>(s7_page_kmean_buf.size() * sizeof(float)));
                                if (!s7_kmean_stream.good()) {
                                    throw std::runtime_error(
                                        "SESSION_KMEAN_WRITE_FAIL at page=" + std::to_string(p));
                                }
                            } else {
                                s7_inplace_kmean_f32.insert(
                                    s7_inplace_kmean_f32.end(),
                                    s7_page_kmean_buf.begin(), s7_page_kmean_buf.end());
                            }
                            s7_kmean_pages_written++;
                        }
                        report.s3_kmean_seconds += (qpc_now_seconds() - t_km0);
                    }
                    if (!pool_rt.mark_page_graduated(p, is_pin_page(p), err)) {
                        throw std::runtime_error(err);
                    }
                }

                // 2. For pages `>= F` only: guarded `seq_rm` from recent ring + optional insert into pool
                if (has_ge_f) {
                    std::vector<x15_mini::PosRange> rm_ranges;
                    if (!x15_mini::KvSlotTracker::coalesce_pages_to_pos_ranges(
                            evict_ge_f, kPageTokensStd, rm_ranges, err)) {
                        throw std::runtime_error(err);
                    }
                    for (const auto & r : rm_ranges) {
                        if (!x15_mini::KvSlotTracker::validate_seq_rm_bounds(
                                r.p0, r.p1, last_decoded_pos, err)) {
                            throw std::runtime_error(err);
                        }
                        const bool rm_ok = llama_memory_seq_rm(
                            mem, static_cast<llama_seq_id>(0),
                            static_cast<llama_pos>(r.p0), static_cast<llama_pos>(r.p1));
                        if (!rm_ok) {
                            throw std::runtime_error(
                                "Stage 3 llama_memory_seq_rm returned false for range=[" +
                                std::to_string(r.p0) + "," + std::to_string(r.p1) + ")");
                        }
                        uint32_t rm_cnt = 0u;
                        if (!tracker.apply_seq_rm(0, r.p0, r.p1, last_decoded_pos, rm_cnt, err) ||
                            rm_cnt != static_cast<uint32_t>(r.p1 - r.p0)) {
                            throw std::runtime_error("Stage 3 tracker seq_rm failed: " + err);
                        }
                        report.seq_rm_calls++;
                    }
                    report.evicted_pages += static_cast<uint64_t>(evict_ge_f.size());
                    report.eviction_events++;

                    if (verify_ev_inv) {
                        const double t_ra1 = qpc_now_seconds();
                        if (!capture_recurrent_partial_into(ctx, rec_buf_after, err)) {
                            throw std::runtime_error("Stage 3 post-seq_rm recurrent capture failed: " + err);
                        }
                        const std::string rec_sha_after = sha256_bytes(rec_buf_after.data(), rec_buf_after.size());
                        if (rec_buf_after.size() != rec_buf_before.size() || rec_sha_after != rec_sha_before) {
                            throw std::runtime_error(
                                "Stage 3 RECURRENT_INVARIANCE_BREACH across seq_rm: before=" +
                                rec_sha_before + " after=" + rec_sha_after);
                        }
                        report.recurrent_invariance_checks++;
                        report.s3_audit_seconds += (qpc_now_seconds() - t_ra1);
                    }

                    // Insert graduated `p >= F` pages into pool (`pin` always; non-pin iff `--pool-insert-recent 1`)
                    const bool verify_dirty_grad = (args.audit_mode == x15_mini::PoolAuditMode::kFull);
                    for (uint32_t p : evict_ge_f) {
                        const bool pin_p = is_pin_page(p);
                        if (!pin_p && !args.pool_insert_recent) continue;
                        if (!pool_rt.planner.begin_step(++pool_rt.step_id, err)) {
                            throw std::runtime_error("Stage 3 graduation begin_step failed: " + err);
                        }
                        const int pi = static_cast<int>(p);
                        loads_tmp.clear();
                        if (!pool_rt.planner.insert_all(&pi, 1, pin_p, loads_tmp, err)) {
                            throw std::runtime_error("Stage 3 graduation insert_all(p=" + std::to_string(p) +
                                                     ") failed: " + err);
                        }
                        if (!loads_tmp.empty()) {
                            ensure_copy_writer_init();
                            const double t_cp0 = qpc_now_seconds();
                            double dirty_au_s = 0.0;
                            double grad_wait_s = 0.0;
                            if (!pool_rt.apply_pool_loads(
                                    cb_state.tensors, pool_shelf, loads_tmp, is_prefill_phase,
                                    is_prefill_phase ? -1 : static_cast<int64_t>(last_decoded_pos),
                                    /*attn_src_pos=*/-1, verify_dirty_grad, /*allow_fault=*/false, "",
                                    []() -> double { return qpc_now_seconds(); }, dirty_au_s, err,
                                    &grad_wait_s, copy_writer_guard.writer.get(), pos_squeeze_ptr)) {
                                throw std::runtime_error(err);
                            }
                            const double cp_wall = (std::max)(0.0, qpc_now_seconds() - t_cp0);
                            report.s3_audit_seconds += dirty_au_s;
                            report.s3_copy_seconds += (std::max)(0.0, cp_wall - dirty_au_s);
                            if (step_loads_acc != nullptr) {
                                *step_loads_acc += static_cast<uint32_t>(loads_tmp.size());
                            }
                            if (step_wait_s_acc != nullptr) {
                                *step_wait_s_acc += grad_wait_s;
                            }
                        }
                    }
                    if (is_prefill_phase) {
                        if (x15_mini::should_audit_prefill_evict_mask(
                                args.audit_mode, s3_evict_event_idx, planned_s3_evict_events)) {
                            check_mask_next_batch = true;
                        }
                        s3_evict_event_idx++;
                    } else {
                        if (args.audit_mode == x15_mini::PoolAuditMode::kFull ||
                            s3_live_evict_event_idx < 2ull || is_final_live_event ||
                            ((s3_live_evict_event_idx % 16ull) == 0ull)) {
                            check_mask_next_batch = true;
                        }
                        s3_live_evict_event_idx++;
                    }
                }

                if ((read_fetch_text || !is_prefill_phase) && prep_text) {
                    text_idx.advance_far_to(to_p);
                }
                report.evict_seconds += (qpc_now_seconds() - t_ev0);
                s3_grad_event_idx++;
            };

            // =========================================================================
            // Stage 7 (`--session-load`) Skip-Prefill Branch OR Normal Stage 3/3.5 Prefill
            // =========================================================================
            if (is_session_load) {
                namespace fs = std::filesystem;
                // 1. Discover & verify all 16 persistent KV backend tensor pointers on empty ctx
                //    (1-token probe, immediately wiped cleanly via `llama_memory_clear(mem, true)`).
                {
                    const uint64_t saved_slot_batches = cb_state.slot_batches_verified;
                    x15_mini::KvSlotTracker disc_tr;
                    if (!disc_tr.init(actual_n_ctx, 0u, err)) {
                        throw std::runtime_error("SESSION_LOAD_DISC_INIT_FAIL: " + err);
                    }
                    const std::vector<llama_token> dtok = {tok[0]};
                    const std::vector<int32_t> dpos = {0};
                    const std::vector<int8_t> dlog = {0};
                    if (!decode_verified_batch(
                            ctx, 0, dtok, dpos, dlog, /*verify_mask=*/false, disc_tr, cb_state, err)) {
                        throw std::runtime_error("SESSION_LOAD_TENSOR_DISCOVERY_FAIL: " + err);
                    }
                    cb_state.slot_batches_verified = saved_slot_batches;
                    llama_synchronize(ctx);
                    llama_memory_clear(mem, true);  // e7b: also zeroes the buffers and moves every write position back to 0
                    ensure_copy_writer_init();
                }

                // 2. Read `pages.meta` & open `<dir>\pages.bin` strictly read-only via ShelfTiered
                const fs::path load_dir_p(args.session_load_dir);
                x15_session::PagesMetaData pm;
                if (!x15_session::read_pages_meta_file((load_dir_p / "pages.meta").string(), pm, err)) {
                    throw std::runtime_error("SESSION_LOAD_PAGES_META_FAIL: " + err);
                }
                if (pm.n_layers != n_layers_u32 || pm.page_tokens != kPageTokensStd ||
                    pm.k_row_bytes != k_row_bytes || pm.v_row_bytes != v_row_bytes ||
                    pm.num_pages != loaded_session_meta.shelf_page_count ||
                    pm.pages_bin_file_bytes != loaded_session_meta.f_pages_bin.size) {
                    throw std::runtime_error(
                        "SESSION_LOAD_PAGES_META_MISMATCH: pages.meta disagrees with session.json/model geometry");
                }
                const std::string ro_pages_bin = (load_dir_p / "pages.bin").string();
                x15_mini::ShelfTieredConfig rcfg;
                rcfg.ram_limit_bytes = args.shelf_ram_limit_bytes;
                rcfg.ssd_path = ro_pages_bin;
                rcfg.keep_ssd_file = true;
                if (!tiered_shelf.init_readonly_existing(
                        pm.n_layers, pm.page_tokens, pm.k_row_bytes, pm.v_row_bytes,
                        pm.page_ids, pm.checksums64, rcfg, err)) {
                    throw std::runtime_error("SESSION_LOAD_SHELF_OPEN_FAIL: " + err);
                }
                pool_shelf.bind_tiered(tiered_shelf, ro_pages_bin);
                active_pool_shelf_ptr = &pool_shelf;  // before the copy below, so a checksum failure is counted in mini.json
                if (!args.has_shelf_ram_limit) {
                    // Without `--shelf-ram-limit-gib`, copy every saved page into the plain RAM
                    // shelf (`ShelfTiered::read_page` checks the checksum64 of each (layer, page) chunk), then close pages.bin.
                    // Questions never touch the SSD, and `--attn-rerank-pages` can read K through `page_ptr()`.
                    // With `--shelf-ram-limit-gib <X>` (0 included) the 2-tier read-only shelf stays exactly as before.
                    constexpr uint64_t kResumeRamHeadroom = 2ULL * 1024ULL * 1024ULL * 1024ULL;
                    const double t_ram0 = qpc_now_seconds();
                    const uint64_t need_b = tiered_shelf.stored_bytes();
                    MEMORYSTATUSEX ms{};
                    ms.dwLength = sizeof(ms);
                    if (need_b > 0ull && (!::GlobalMemoryStatusEx(&ms) || ms.ullAvailPhys < need_b + kResumeRamHeadroom)) {
                        throw std::runtime_error(
                            "SESSION_LOAD_RAM_TOO_SMALL: saved pages need " + std::to_string(need_b) +
                            " B (+2 GiB headroom) but only " + std::to_string(static_cast<uint64_t>(ms.ullAvailPhys)) +
                            " B is free; pass --shelf-ram-limit-gib <X> to read them from the SSD instead");
                    }
                    if (!shelf.init(pm.n_layers, pm.page_tokens, pm.k_row_bytes, pm.v_row_bytes, pm.page_ids.size(), err)) {
                        throw std::runtime_error("SESSION_LOAD_RAM_SHELF_FAIL: " + err);
                    }
                    std::vector<uint8_t> page_buf(shelf.page_bytes());
                    for (uint32_t pid : pm.page_ids) {
                        if (!tiered_shelf.read_page(pid, page_buf.data(), page_buf.size(), err) ||
                            !shelf.store_page(pid, page_buf.data(), page_buf.size(), err)) {
                            throw std::runtime_error("SESSION_LOAD_RAM_SHELF_FAIL: page=" + std::to_string(pid) + ": " + err);
                        }
                    }
                    pool_shelf.bind_ram(shelf);
                    tiered_shelf.close();
                    report.session_pages_in_ram = static_cast<uint64_t>(shelf.stored_page_count());
                    report.session_pages_in_ram_seconds = (std::max)(0.0, qpc_now_seconds() - t_ram0);
                }
                active_pool_shelf_ptr = &pool_shelf;
                active_step_wait_ms_ptr = &s3_step_wait_ms;

                // 3. Load `cells.bin` and `state.bin` from disk
                std::vector<uint8_t> loaded_cells_buf;
                std::vector<uint8_t> loaded_state_buf;
                if (!x15_session::detail::read_binary_file_strict(
                        (load_dir_p / "cells.bin").string(), loaded_cells_buf, err) ||
                    !x15_session::detail::read_binary_file_strict(
                        (load_dir_p / "state.bin").string(), loaded_state_buf, err)) {
                    throw std::runtime_error("SESSION_LOAD_READ_FAIL: " + err);
                }
                if (args.session_shrink_pool) {
                    std::vector<uint8_t> small_cells, small_state;
                    if (!x15_session::shrink_session_pool(
                            loaded_cells_buf, loaded_state_buf, args.pool_pages, kPageTokensStd,
                            static_cast<int32_t>(GGML_TYPE_Q4_0), static_cast<int32_t>(GGML_TYPE_Q4_0),
                            k_row_bytes, v_row_bytes, small_cells, small_state, report.session_shrink, err)) {
                        throw std::runtime_error(err);
                    }
                    loaded_cells_buf.swap(small_cells);
                    loaded_state_buf.swap(small_state);
                    report.session_shrink.ctx_from = loaded_session_meta.ctx_req;
                    report.session_shrink.ctx_to = args.ctx_req;
                }
                report.session_load_seconds = (std::max)(0.0, qpc_now_seconds() - t_session_load0);

                // 4. Shared restore into ctx + tracker + pool_rt + TextPageIndex + FastPageSearch + GPU verify
                const std::string kmean_fp = prep_attn ? (load_dir_p / "kmean.f32").string() : std::string();
                if (!x15_session::llama_bridge::restore_session_into_ctx(
                        ctx, mem, /*clear_mem_seq0_first=*/false,
                        loaded_cells_buf.data(), loaded_cells_buf.size(),
                        loaded_state_buf.data(), loaded_state_buf.size(),
                        loaded_session_meta.recurrent_sha256,
                        loaded_session_meta.prefill_logits_sha256,
                        tok.data(), args.prefix,
                        actual_n_ctx, args.pool_pages, args.window_pages, kPageTokensStd,
                        max_pool_pages, vocab,
                        static_cast<int32_t>(GGML_TYPE_Q4_0), static_cast<int32_t>(GGML_TYPE_Q4_0),
                        k_row_bytes, v_row_bytes, user_excluded_pages,
                        prep_text, prep_attn, kmean_fp, /*inplace_kmean_f32=*/nullptr,
                        fast_search_cfg, n_head_kv, head_dim_k,
                        cb_state.tensors, pool_shelf, tracker, pool_rt, text_idx, fast_search,
                        prefill_last_logits, cur_far, rec_end,
                        [](llama_context * c, std::vector<uint8_t> & b, std::string & e) {
                            return capture_recurrent_partial_into(c, b, e);
                        },
                        []() -> double { return qpc_now_seconds(); },
                        report.session_verify, err, pos_squeeze_ptr)) {
                    throw std::runtime_error(err);
                }
                loaded_cells_buf.clear();
                loaded_cells_buf.shrink_to_fit();
                loaded_state_buf.clear();
                loaded_state_buf.shrink_to_fit();

                active_pool_rt_ptr = &pool_rt;
                if (prep_text && pool_rt.max_pages > max_pool_pages) {
                    rebuild_text_banned(pool_rt.max_pages);
                }
                if (args.fault == "shelf-ssd-corrupt" && !pool_shelf.ssd_active()) {
                    throw std::runtime_error(
                        "SHELF_SSD_CORRUPT_NOT_INJECTED: --fault shelf-ssd-corrupt requested, but SSD tier is not active after session load");
                }

                // after all Δ=0 post-restore checks succeed, apply `refresh(Pq)` and index/turn rebuild
                if (pos_squeeze.enabled) {
                    const int64_t resume_pq = x15_mini::PosSqueeze::quantize_pos(static_cast<int64_t>(args.prefix));
                    if (!pos_squeeze.refresh_gpu(
                            resume_pq, /*new_active=*/true,
                            cb_state.tensors, pool_shelf, pool_rt.residency, pool_rt.is_graduated,
                            [&]() { llama_synchronize(ctx); },
                            [&](size_t fidx) { pool_rt.mark_slot_dirty(fidx); },
                            []() -> double { return qpc_now_seconds(); },
                            err, copy_writer_guard.writer.get())) {
                        throw std::runtime_error("SESSION_LOAD_POS_SQUEEZE_REFRESH_FAIL: " + err);
                    }
                    if (prep_attn) {
                        if (!pos_squeeze.sync_index_and_turns(
                                fast_search, cur_far,
                                []() -> double { return qpc_now_seconds(); }, err)) {
                            throw std::runtime_error("SESSION_LOAD_POS_SQUEEZE_INDEX_FAIL: " + err);
                        }
                    }
                }

                // zero prefill metrics & `words_per_second: null` on `--session-load`
                report.read_seconds = 0.0;
                report.read_net_seconds = 0.0;
                report.prefill_decode_seconds = 0.0;
                report.words_per_second = 0.0;
                report.words_per_second_is_null = true;
                report.kv_bytes = cb_state.tensors.total_kv_bytes();
                report.kv_tensors_verified = static_cast<uint64_t>(cb_state.tensors.discovered_k_count);
                report.shelf_bytes = pool_shelf.stored_bytes();
                report.shelf_sha256 = loaded_session_meta.shelf_sha256;
                report.recurrent_state_bytes = static_cast<uint64_t>(rec_end.size());
                report.recurrent_sha256 = loaded_session_meta.recurrent_sha256;
                prefill_logits_sha256 = loaded_session_meta.prefill_logits_sha256;
                report.session_ran = true;
                report.session_mode = "load";
                report.session_dir = args.session_load_dir;
                report.session_file_sizes = loaded_session_file_sizes;
                check_mask_next_batch = true;

                std::cout << "session_load_done dir=" << args.session_load_dir
                          << " prefix=" << args.prefix
                          << " load_s=" << report.session_load_seconds
                          << " restore_s=" << report.session_verify.restore_seconds
                          << " verified_pool=" << report.session_verify.verified_pool_slots
                          << " verified_win=" << report.session_verify.verified_window_cells
                          << " shelf_pages=" << pool_shelf.stored_page_count()
                          << " recurrent_sha256=" << report.recurrent_sha256 << "\n";
            } else {
            if (is_session_save && prep_attn) {
                s7_kmean_partial_path =
                    (std::filesystem::path(session_save_partial_dir) / "kmean.f32").string();
                s7_kmean_stream.open(s7_kmean_partial_path, std::ios::binary | std::ios::out | std::ios::trunc);
                if (!s7_kmean_stream) {
                    throw std::runtime_error("SESSION_SAVE_FAIL: cannot create " + s7_kmean_partial_path);
                }
            }
            // Stage 3.5 (`--read-fetch text`) prefill-time text retrieval buffers & artifacts
            std::vector<std::vector<uint32_t>> rf_per_tok_ranked;
            std::vector<uint8_t> rf_seen_scratch;
            std::vector<int> rf_best_first;
            std::vector<pool::Load> rf_loads_tmp;
            std::vector<uint16_t> s3_read_loads_u16;
            std::vector<uint16_t> rf_res_row_buf;
            AtomicStreamFileWriter rf_res_writer;
            const std::string rf_res_filename = "read_residency.u16";
            uint64_t rf_merged_sum = 0ull;
            uint64_t rf_merged_max = 0ull;
            uint64_t rf_dropped_total = 0ull;
            uint64_t rf_loads_total = 0ull;
            uint64_t rf_layer_loads_total = 0ull;
            double rf_search_s = 0.0;
            double rf_copy_s = 0.0;
            if (read_fetch_text) {
                rf_seen_scratch.assign(static_cast<size_t>(max_pool_pages), static_cast<uint8_t>(0));
                s3_read_loads_u16.reserve(static_cast<size_t>((args.prefix + args.batch - 1u) / args.batch));
                if (args.dump_residency) {
                    rf_res_writer.open(args.out_dir + TAT_SEP + rf_res_filename);
                }
            }

            // Stage 3 / 3.5 Prefill `[0, prefix)`
            const double t_read0 = qpc_now_seconds();
            for (size_t chunk_begin = 0; chunk_begin < static_cast<size_t>(args.prefix);
                 chunk_begin += static_cast<size_t>(args.chunk)) {
                const size_t chunk_end =
                    (std::min)(chunk_begin + static_cast<size_t>(args.chunk), static_cast<size_t>(args.prefix));
                const bool is_final_chunk = (chunk_end == static_cast<size_t>(args.prefix));

                // refresh pool K once per prefill chunk before computing this chunk
                if (pos_squeeze.enabled) {
                    const int64_t chunk_pq = x15_mini::PosSqueeze::quantize_pos(static_cast<int64_t>(chunk_begin));
                    if (!pos_squeeze.refresh_gpu(
                            chunk_pq, /*new_active=*/true,
                            cb_state.tensors, pool_shelf, pool_rt.residency, pool_rt.is_graduated,
                            [&]() { llama_synchronize(ctx); },
                            [&](size_t fidx) { pool_rt.mark_slot_dirty(fidx); },
                            []() -> double { return qpc_now_seconds(); },
                            err, copy_writer_guard.writer.get())) {
                        throw std::runtime_error(
                            "Stage 3 prefill pos_squeeze refresh failed at chunk_begin=" +
                            std::to_string(chunk_begin) + ": " + err);
                    }
                }

                for (size_t off = chunk_begin; off < chunk_end; off += static_cast<size_t>(args.batch)) {
                    if (check_timeout("pool_prefill_batch_" + std::to_string(off))) {
                        write_final_mini_json_if_created();
                        return kExitTimeout;
                    }
                    const size_t n = (std::min)(static_cast<size_t>(args.batch), chunk_end - off);
                    const uint32_t filled_pool_now =
                        (std::min)(init_pool_pages, static_cast<uint32_t>(off / kPageTokensStd));

                    if (read_fetch_text) {
                        // append batch tokens to single shared TextPageIndex,
                        // rank per token on graduated non-pinned/non-excluded pages, merge & cap.
                        const double t_rfs0 = qpc_now_seconds();
                        rf_per_tok_ranked.resize(n);
                        for (size_t j = 0; j < n; j++) {
                            text_idx.append(static_cast<int32_t>(tok[off + j]));
                            rf_per_tok_ranked[j] = text_idx.rank(
                                static_cast<size_t>(args.read_text_m), args.read_text_lo, &text_banned, 7);
                        }
                        const size_t rf_cap = x15_mini::compute_read_fetch_batch_cap(
                            args.pool_pages, pool_rt.pinned_pages_count);
                        uint64_t rf_unique = 0ull;
                        uint64_t rf_dropped = 0ull;
                        x15_mini::merge_read_fetch_batch_pages(
                            rf_per_tok_ranked, static_cast<size_t>(max_pool_pages), rf_cap,
                            rf_seen_scratch, rf_best_first, rf_unique, rf_dropped);
                        const double rfs_dt = (std::max)(0.0, qpc_now_seconds() - t_rfs0);
                        rf_search_s += rfs_dt;
                        report.s3_search_seconds += rfs_dt;
                        const uint64_t kept_u64 = static_cast<uint64_t>(rf_best_first.size());
                        rf_merged_sum += kept_u64;
                        if (kept_u64 > rf_merged_max) rf_merged_max = kept_u64;
                        rf_dropped_total += rf_dropped;

                        // insert oldest-worst first (best-first input to `insert_all`)
                        // and copy ShelfRam -> GPU pool before decoding the batch.
                        uint32_t batch_loads_per_layer = 0u;
                        if (!rf_best_first.empty()) {
                            if (!pool_rt.planner.begin_step(++pool_rt.step_id, err)) {
                                throw std::runtime_error(
                                    "Stage 3.5 read-fetch begin_step failed at off=" +
                                    std::to_string(off) + ": " + err);
                            }
                            rf_loads_tmp.clear();
                            if (!pool_rt.planner.insert_all(
                                    rf_best_first.data(), static_cast<int>(rf_best_first.size()),
                                    /*pin=*/false, rf_loads_tmp, err)) {
                                throw std::runtime_error(
                                    "Stage 3.5 read-fetch insert_all failed at off=" +
                                    std::to_string(off) + ": " + err);
                            }
                            if ((rf_loads_tmp.size() % static_cast<size_t>(n_layers_u32)) != 0u) {
                                throw std::runtime_error(
                                    "Stage 3.5 read-fetch loads (" + std::to_string(rf_loads_tmp.size()) +
                                    ") not a multiple of n_layers (" + std::to_string(n_layers_u32) + ")");
                            }
                            if (!rf_loads_tmp.empty()) {
                                ensure_copy_writer_init();
                                const double t_rfc0 = qpc_now_seconds();
                                llama_synchronize(ctx);
                                double dirty_au_s = 0.0;
                                const bool verify_dirty_rf =
                                    (args.audit_mode == x15_mini::PoolAuditMode::kFull);
                                if (!pool_rt.apply_pool_loads(
                                        cb_state.tensors, pool_shelf, rf_loads_tmp, /*is_prefill=*/true,
                                        /*cur_pos=*/-1, /*attn_src_pos=*/-1, verify_dirty_rf,
                                        /*allow_fault=*/false, "",
                                        []() -> double { return qpc_now_seconds(); }, dirty_au_s, err,
                                        nullptr, copy_writer_guard.writer.get(), pos_squeeze_ptr)) {
                                    throw std::runtime_error(
                                        "Stage 3.5 read-fetch apply_pool_loads failed at off=" +
                                        std::to_string(off) + ": " + err);
                                }
                                const double rfc_wall = (std::max)(0.0, qpc_now_seconds() - t_rfc0);
                                const double rfc_net = (std::max)(0.0, rfc_wall - dirty_au_s);
                                rf_copy_s += rfc_net;
                                report.s3_copy_seconds += rfc_net;
                                report.s3_audit_seconds += dirty_au_s;
                                batch_loads_per_layer =
                                    static_cast<uint32_t>(rf_loads_tmp.size() / static_cast<size_t>(n_layers_u32));
                                rf_loads_total += static_cast<uint64_t>(batch_loads_per_layer);
                                rf_layer_loads_total += static_cast<uint64_t>(rf_loads_tmp.size());
                            }
                        }
                        if (batch_loads_per_layer >
                            static_cast<uint32_t>((std::numeric_limits<uint16_t>::max)())) {
                            throw std::runtime_error(
                                "Stage 3.5 read_loads overflows uint16_t at off=" + std::to_string(off));
                        }
                        s3_read_loads_u16.push_back(static_cast<uint16_t>(batch_loads_per_layer));

                        if (args.dump_residency) {
                            const double t_rd0 = qpc_now_seconds();
                            if (!pool_rt.pack_prefill_layer0_residency_u16(
                                    filled_pool_now, rf_res_row_buf, err)) {
                                throw std::runtime_error(
                                    "Stage 3.5 read_residency pack failed at off=" +
                                    std::to_string(off) + ": " + err);
                            }
                            rf_res_writer.write(
                                rf_res_row_buf.data(), rf_res_row_buf.size() * sizeof(uint16_t));
                            report.s3_audit_seconds += (qpc_now_seconds() - t_rd0);
                        }
                    }

                    std::vector<llama_token> btok(n);
                    std::vector<int32_t> bpos(n);
                    std::vector<int8_t> blog(n, 0);
                    for (size_t j = 0; j < n; j++) {
                        const size_t ix = off + j;
                        btok[j] = tok[ix];
                        bpos[j] = static_cast<int32_t>(ix);
                        if (is_final_chunk && ix + 1u == static_cast<size_t>(args.prefix)) {
                            blog[j] = 1;
                        }
                    }
                    const double ma_before = cb_state.s3_mask_audit_seconds;
                    const double t_dec0 = qpc_now_seconds();
                    if (!decode_stage3_pool_batch(
                            ctx, btok, bpos, blog, filled_pool_now, check_mask_next_batch,
                            /*q_cap=*/nullptr, tracker, cb_state, err)) {
                        throw std::runtime_error("Stage 3 prefill decode failed at off=" +
                                                 std::to_string(off) + ": " + err);
                    }
                    const double dec_wall = (std::max)(0.0, qpc_now_seconds() - t_dec0);
                    const double ma_delta = (std::max)(0.0, cb_state.s3_mask_audit_seconds - ma_before);
                    report.s3_audit_seconds += ma_delta;
                    report.prefill_decode_seconds += (std::max)(0.0, dec_wall - ma_delta);
                    check_mask_next_batch = false;
                    ensure_copy_writer_init();
                }

                if (is_final_chunk) {
                    const float * l0 = llama_get_logits_ith(ctx, -1);
                    if (!l0) {
                        throw std::runtime_error("Stage 3 prefill last-token logits unavailable");
                    }
                    prefill_last_logits.assign(l0, l0 + vocab);
                    for (int32_t k = 0; k < vocab; k++) {
                        if (!std::isfinite(prefill_last_logits[static_cast<size_t>(k)])) {
                            throw std::runtime_error("Stage 3 prefill logits NaN/Inf at vocab " + std::to_string(k));
                        }
                    }
                    prefill_logits_sha256 = sha256_bytes(
                        prefill_last_logits.data(), prefill_last_logits.size() * sizeof(float));
                }

                const uint32_t next_far = compute_stream_far_end_page(chunk_end, args.window_pages, kPageTokensStd);
                if (next_far > cur_far) {
                    if (check_timeout("pool_graduation_" + std::to_string(next_far))) {
                        write_final_mini_json_if_created();
                        return kExitTimeout;
                    }
                    graduate_range_s3(
                        cur_far, next_far, static_cast<int32_t>(chunk_end - 1u),
                        /*is_prefill=*/true, /*cur_row=*/-1, /*is_final_live=*/false, nullptr);
                    cur_far = next_far;
                }
            }

            if (read_fetch_text) {
                const uint32_t exp_far_hi = (std::max)(cur_far, kSinkPages);
                if (text_idx.token_count() != static_cast<size_t>(args.prefix) ||
                    text_idx.far_hi() != exp_far_hi) {
                    throw std::runtime_error(
                        "Stage 3.5 READ_FETCH_INDEX_DRIFT: token_count=" +
                        std::to_string(text_idx.token_count()) + " (expected " + std::to_string(args.prefix) +
                        "), far_hi=" + std::to_string(text_idx.far_hi()) +
                        " (expected " + std::to_string(exp_far_hi) + ")");
                }
                if (args.audit_mode == x15_mini::PoolAuditMode::kFull && pool_rt.has_dirty_slots()) {
                    const double t_au0 = qpc_now_seconds();
                    llama_synchronize(ctx);
                    if (!pool_rt.run_kv_spot_check_round(
                            cb_state.tensors, pool_shelf, static_cast<uint64_t>(s3_read_loads_u16.size()),
                            32u, /*drain_dirty=*/true, err)) {
                        throw std::runtime_error("Stage 3.5 post-prefill K/V spot check failed: " + err);
                    }
                    report.s3_audit_seconds += (qpc_now_seconds() - t_au0);
                }
                const std::string rl_name = "read_loads.u16";
                write_bytes_atomic_no_overwrite(
                    args.out_dir + TAT_SEP + rl_name,
                    s3_read_loads_u16.empty() ? nullptr : s3_read_loads_u16.data(),
                    s3_read_loads_u16.size() * sizeof(uint16_t));
                report.s3_read_fetch_ran = true;
                report.s3_rf_batches_count = static_cast<uint64_t>(s3_read_loads_u16.size());
                report.s3_rf_merged_mean = s3_read_loads_u16.empty()
                    ? 0.0
                    : (static_cast<double>(rf_merged_sum) / static_cast<double>(s3_read_loads_u16.size()));
                report.s3_rf_merged_max = rf_merged_max;
                report.s3_rf_dropped_total = rf_dropped_total;
                report.s3_rf_loads_total = rf_loads_total;
                report.s3_rf_layer_pages_loaded_total = rf_layer_loads_total;
                report.s3_rf_search_seconds = rf_search_s;
                report.s3_rf_copy_seconds = rf_copy_s;
                report.s3_read_loads_file = rl_name;
                report.s3_read_loads_sha256 = sha256_bytes(
                    s3_read_loads_u16.empty() ? nullptr : s3_read_loads_u16.data(),
                    s3_read_loads_u16.size() * sizeof(uint16_t));
                if (args.dump_residency) {
                    rf_res_writer.commit();
                    report.s3_read_residency_file = rf_res_filename;
                    report.s3_read_residency_sha256 = sha256_file(rf_res_writer.dst_path());
                }
            } else if (prep_text) {
                const double t_sr0 = qpc_now_seconds();
                text_idx.append_batch(tok.data(), static_cast<size_t>(args.prefix));
                text_idx.advance_far_to(cur_far);
                report.s3_search_seconds += (qpc_now_seconds() - t_sr0);
            }

            // e5 Fix #1: in `--audit light`, run one final 32-spot prefill K/V check and clear
            // `dirty_slot_list` so prefill loads never trigger a step-0 readback storm.
            if (args.audit_mode == x15_mini::PoolAuditMode::kLight && pool_rt.has_dirty_slots()) {
                const double t_au0 = qpc_now_seconds();
                llama_synchronize(ctx);
                if (!pool_rt.run_kv_spot_check_round(
                        cb_state.tensors, pool_shelf, static_cast<uint64_t>(s3_read_loads_u16.size()),
                        32u, /*drain_dirty=*/false, err, /*max_total_checks=*/32u)) {
                    throw std::runtime_error("Stage 3 light post-prefill K/V spot check failed: " + err);
                }
                pool_rt.clear_all_dirty_slots();
                report.s3_audit_seconds += (qpc_now_seconds() - t_au0);
            }

            report.read_seconds = qpc_now_seconds() - t_read0;
            report.read_net_seconds = (std::max)(0.0, report.read_seconds - report.s3_audit_seconds);
            report.words_per_second = (report.read_seconds > 0.0)
                ? (static_cast<double>(args.prefix) / report.read_seconds)
                : 0.0;
            report.kv_bytes = cb_state.tensors.total_kv_bytes();
            report.kv_tensors_verified = static_cast<uint64_t>(cb_state.tensors.discovered_k_count);
            report.shelf_bytes = pool_shelf.stored_bytes();

            {
                if (!capture_recurrent_partial_into(ctx, rec_end, err)) {
                    throw std::runtime_error("Stage 3 end-of-prefill recurrent capture failed: " + err);
                }
                std::vector<LayerStats> rstats;
                if (!analyze_recurrent(rec_end, args.expect_recurrent_layers, rstats, err)) {
                    throw std::runtime_error("Stage 3 end-of-prefill 48-GDN analysis failed: " + err);
                }
                report.recurrent_state_bytes = static_cast<uint64_t>(rec_end.size());
                report.recurrent_sha256 = sha256_bytes(rec_end.data(), rec_end.size());
            }
            if (args.shelf_ssd_path.empty()) {
                if (!compute_shelf_ordered_sha256(shelf, report.shelf_sha256, err)) {
                    throw std::runtime_error("Stage 3 compute_shelf_ordered_sha256 failed: " + err);
                }
            } else if (prefill_shelf_sha_ok && prefill_shelf_sha_pages == pool_shelf.stored_page_count()) {
                if (!prefill_shelf_sha.finish_hex(report.shelf_sha256, err)) {
                    throw std::runtime_error("Stage 3 incremental shelf SHA-256 finish failed: " + err);
                }
            } else {
                if (!compute_shelf_ordered_sha256(pool_shelf, report.shelf_sha256, err)) {
                    throw std::runtime_error("Stage 3 compute_shelf_ordered_sha256 (tiered) failed: " + err);
                }
            }
            if (args.fault == "shelf-ssd-corrupt" && !pool_shelf.ssd_active()) {
                throw std::runtime_error(
                    "SHELF_SSD_CORRUPT_NOT_INJECTED: --fault shelf-ssd-corrupt requested, but SSD tier is not active after prefill");
            }

            std::cout << "pool_prefill_done prefix=" << args.prefix
                      << " read_seconds=" << report.read_seconds
                      << " graduated_pages=" << pool_rt.graduated_pages_count
                      << " evicted_pages=" << report.evicted_pages
                      << " prefill_pool_loads=" << pool_rt.prefill_loads_total
                      << " shelf_sha256=" << report.shelf_sha256
                      << " recurrent_sha256=" << report.recurrent_sha256 << "\n";

            // Helper to build `state.bin` payload (shared by `--session-save` and `--session-reload-inplace 1`)
            auto build_current_state_bin = [&](std::vector<uint8_t> & state_bytes_out) {
                std::vector<x15_mini::CompactedCellRecord> exp_cells;
                if (!tracker.export_seq0_cells_asc(exp_cells, err)) {
                    throw std::runtime_error("SESSION_STATE_EXPORT_CELLS_FAIL: " + err);
                }
                x15_session::SessionStatePayload st;
                st.n_layers = n_layers_u32;
                st.pool_pages = args.pool_pages;
                st.max_pages = pool_rt.max_pages;
                st.active_pool_slots = pool_rt.active_pool_slots;
                st.cur_far = cur_far;
                st.vocab_size = static_cast<uint32_t>(vocab);
                st.prefix_tokens = args.prefix;
                st.step_id = pool_rt.step_id;
                st.graduated_pages_count = pool_rt.graduated_pages_count;
                st.pinned_pages_count = pool_rt.pinned_pages_count;
                st.prefill_loads_total = pool_rt.prefill_loads_total;
                st.pool_load_bytes = pool_rt.pool_load_bytes;
                st.layer_loads_total = pool_rt.layer_loads_total;
                st.residency = pool_rt.residency;
                st.is_graduated = pool_rt.is_graduated;
                st.is_pinned = pool_rt.is_pinned;
                st.is_user_excluded = pool_rt.is_user_excluded;
                st.attn_exclude_mask = pool_rt.attn_exclude_mask;
                if (!pool_rt.planner.serialize(st.planner_blob, err)) {
                    throw std::runtime_error("SESSION_STATE_SERIALIZE_PLANNER_FAIL: " + err);
                }
                st.cell_orig_slots.reserve(exp_cells.size());
                st.cell_positions.reserve(exp_cells.size());
                for (const auto & cr : exp_cells) {
                    st.cell_orig_slots.push_back(cr.orig_slot);
                    st.cell_positions.push_back(cr.pos);
                }
                st.prefill_last_logits = prefill_last_logits;
                if (!x15_session::serialize_session_state(st, state_bytes_out, err)) {
                    throw std::runtime_error("SESSION_STATE_SERIALIZE_FAIL: " + err);
                }
            };

            if (is_session_save) {
                // Stage 7: Atomic post-prefill session save into `<dir>.partial` -> `<dir>`
                namespace fs = std::filesystem;
                const double t_save0 = qpc_now_seconds();
                const fs::path pdir(session_save_partial_dir);
                const fs::path fdir(args.session_save_dir);
                llama_synchronize(ctx);

                x15_session::SessionMeta smeta;
                smeta.created_utc = x15_session::utc_now_iso8601();
                smeta.model_file_size = session_model_file_size;
                smeta.model_head_16mib_sha256 = session_model_head_sha;
                smeta.model_tail_16mib_sha256 = session_model_tail_sha;
                smeta.dll_manifest_sha256 = report.dll_info.manifest_sha256;
                smeta.dll_hashes = report.dll_info.dll_sha256s;
                smeta.ctx_req = args.ctx_req;
                smeta.ctx_actual = actual_n_ctx;
                smeta.batch = args.batch;
                smeta.pool_pages = args.pool_pages;
                smeta.window_pages = args.window_pages;
                smeta.prefix = args.prefix;
                smeta.scaffold_file_sha256 = report.scaffold_file_sha256;
                smeta.kv_type_k = static_cast<int32_t>(GGML_TYPE_Q4_0);
                smeta.kv_type_v = static_cast<int32_t>(GGML_TYPE_Q4_0);
                smeta.k_row_bytes = k_row_bytes;
                smeta.v_row_bytes = v_row_bytes;
                smeta.attn_layers = attn_layers;
                smeta.expect_recurrent_layers = args.expect_recurrent_layers;
                smeta.vocab_size = vocab;
                smeta.n_head = n_head;
                smeta.n_head_kv = n_head_kv;
                smeta.head_dim_k = head_dim_k;
                smeta.head_dim_v = head_dim_v;
                smeta.has_kmean = prep_attn;
                smeta.shelf_page_count = static_cast<uint32_t>(pool_shelf.stored_page_count());
                smeta.shelf_sha256 = report.shelf_sha256;
                smeta.recurrent_sha256 = report.recurrent_sha256;
                smeta.prefill_logits_sha256 = prefill_logits_sha256;
                if (pos_squeeze.enabled) {
                    smeta.has_pos_squeeze_read = true;
                    smeta.pos_squeeze_t1 = args.pos_squeeze_t1;
                    smeta.pos_squeeze_t2 = args.pos_squeeze_t2;
                    smeta.pos_squeeze_dmax = args.pos_squeeze_max;
                }

                x15_session::SessionFileSizes fsizes;

                // 1. `cells.bin` (`llama_state_seq_get_data_ext(ctx, ..., 0, 0)`)
                //    Always save Δ=0 K into `cells.bin`, then restore `Pq` (even on error!).
                {
                    const int64_t saved_pq = pos_squeeze.cur_pq;
                    const bool saved_act = pos_squeeze.active;
                    bool need_resqueeze = false;
                    struct SaveResqueezeGuard {
                        x15_mini::PosSqueeze & ps;
                        bool & active_flag;
                        int64_t pq;
                        bool act;
                        llama_context * c;
                        x15_mini::KvTensorTable & tbl;
                        const x15_mini::PoolShelf & sh;
                        x15_mini::PoolRuntimeState & prt;
                        x15_copy::GpuBatchWriter * cw;
                        ~SaveResqueezeGuard() {
                            if (active_flag && ps.enabled) {
                                const double t0 = qpc_now_seconds();
                                std::string ignored;
                                (void)ps.refresh_gpu(
                                    pq, act, tbl, sh, prt.residency, prt.is_graduated,
                                    [&]() { llama_synchronize(c); },
                                    [&](size_t fidx) { prt.mark_slot_dirty(fidx); },
                                    []() -> double { return qpc_now_seconds(); },
                                    ignored, cw);
                                ps.save_unsqueeze_seconds += (std::max)(0.0, qpc_now_seconds() - t0);
                                active_flag = false;
                            }
                        }
                    } save_resqueeze_guard{
                        pos_squeeze, need_resqueeze, saved_pq, saved_act,
                        ctx, cb_state.tensors, pool_shelf, pool_rt, copy_writer_guard.writer.get()
                    };

                    if (pos_squeeze.enabled) {
                        need_resqueeze = true;  // arm BEFORE unsqueeze so even partial failure re-squeezes
                        const double t_u0 = qpc_now_seconds();
                        if (!pos_squeeze.refresh_gpu(
                                0LL, /*new_active=*/false,
                                cb_state.tensors, pool_shelf, pool_rt.residency, pool_rt.is_graduated,
                                [&]() { llama_synchronize(ctx); },
                                [&](size_t fidx) { pool_rt.mark_slot_dirty(fidx); },
                                []() -> double { return qpc_now_seconds(); },
                                err, copy_writer_guard.writer.get())) {
                            throw std::runtime_error("SESSION_SAVE_UNSQUEEZE_FAIL: " + err);
                        }
                        pos_squeeze.save_unsqueeze_seconds += (std::max)(0.0, qpc_now_seconds() - t_u0);
                        llama_synchronize(ctx);
                    }

                    std::vector<uint8_t> cells_buf;
                    if (!x15_session::llama_bridge::capture_full_seq0_cells(ctx, cells_buf, err)) {
                        throw std::runtime_error("SESSION_SAVE_CELLS_FAIL: " + err);
                    }
                    if (!x15_session::detail::write_binary_file_strict(
                            (pdir / "cells.bin").string(), cells_buf.data(), cells_buf.size(), err)) {
                        throw std::runtime_error("SESSION_SAVE_CELLS_WRITE_FAIL: " + err);
                    }
                    smeta.f_cells_bin.size = static_cast<uint64_t>(cells_buf.size());
                    smeta.f_cells_bin.has_sha256 = true;
                    smeta.f_cells_bin.sha256 = sha256_bytes(cells_buf.data(), cells_buf.size());
                    fsizes.cells_bin = smeta.f_cells_bin.size;

                    // Re-squeeze immediately while `pool_shelf` is guaranteed open (before Step 3 rename-close)
                    if (need_resqueeze) {
                        need_resqueeze = false;
                        const double t_r0 = qpc_now_seconds();
                        if (!pos_squeeze.refresh_gpu(
                                saved_pq, saved_act,
                                cb_state.tensors, pool_shelf, pool_rt.residency, pool_rt.is_graduated,
                                [&]() { llama_synchronize(ctx); },
                                [&](size_t fidx) { pool_rt.mark_slot_dirty(fidx); },
                                []() -> double { return qpc_now_seconds(); },
                                err, copy_writer_guard.writer.get())) {
                            throw std::runtime_error("SESSION_SAVE_RESQUEEZE_FAIL: " + err);
                        }
                        pos_squeeze.save_unsqueeze_seconds += (std::max)(0.0, qpc_now_seconds() - t_r0);
                    }
                }

                // 2. `kmean.f32` (already streamed page-by-page during prefill when `prep_attn`)
                if (prep_attn) {
                    s7_kmean_stream.flush();
                    if (!s7_kmean_stream.good()) {
                        throw std::runtime_error("SESSION_SAVE_KMEAN_FLUSH_FAIL");
                    }
                    s7_kmean_stream.close();
                    if (s7_kmean_pages_written != static_cast<uint64_t>(cur_far)) {
                        throw std::runtime_error(
                            "SESSION_SAVE_KMEAN_COUNT_MISMATCH: written=" +
                            std::to_string(s7_kmean_pages_written) + " expected=" + std::to_string(cur_far));
                    }
                    if (!x15_session::detail::sha256_file_cng(
                            s7_kmean_partial_path, smeta.f_kmean_f32.size, smeta.f_kmean_f32.sha256, err)) {
                        throw std::runtime_error("SESSION_SAVE_KMEAN_HASH_FAIL: " + err);
                    }
                    smeta.f_kmean_f32.has_sha256 = true;
                    fsizes.kmean_f32 = smeta.f_kmean_f32.size;
                }

                // 3. `pages.bin` + `pages.meta`
                //    - SSD active: reuse `<dir>.partial\pages.bin` in-place (0 copy!), close handle before rename.
                //    - RAM-only (or SSD never spilled): stream 1 page at a time into `<dir>.partial\pages.bin`.
                bool closed_tiered_for_rename = false;
                std::vector<uint32_t> saved_ssd_page_ids;
                std::vector<uint64_t> saved_ssd_csums;
                if (pool_shelf.ssd_active()) {
                    uint64_t ssd_file_bytes = 0ull;
                    if (!pool_shelf.export_ssd_checksums(saved_ssd_page_ids, saved_ssd_csums, ssd_file_bytes, err)) {
                        throw std::runtime_error("SESSION_SAVE_EXPORT_CSUMS_FAIL: " + err);
                    }
                    x15_session::PagesMetaData pm;
                    pm.n_layers = n_layers_u32;
                    pm.page_tokens = kPageTokensStd;
                    pm.k_row_bytes = k_row_bytes;
                    pm.v_row_bytes = v_row_bytes;
                    pm.num_pages = static_cast<uint32_t>(saved_ssd_page_ids.size());
                    pm.pages_bin_file_bytes = ssd_file_bytes;
                    pm.page_ids = saved_ssd_page_ids;
                    pm.checksums64 = saved_ssd_csums;
                    if (!x15_session::write_pages_meta_file(
                            (pdir / "pages.meta").string(), pm,
                            smeta.f_pages_meta.size, smeta.f_pages_meta.sha256, err)) {
                        throw std::runtime_error("SESSION_SAVE_PAGES_META_FAIL: " + err);
                    }
                    smeta.f_pages_meta.has_sha256 = true;
                    smeta.f_pages_bin.size = ssd_file_bytes;
                    smeta.f_pages_bin.has_sha256 = false;
                    fsizes.pages_bin = ssd_file_bytes;
                    fsizes.pages_meta = smeta.f_pages_meta.size;

                    // Preserve prefill SSD stats & close Win32 handles so directory rename succeeds on Windows
                    report.session_preserve_prefill_shelf_stats = true;
                    report.session_prefill_ssd_active = true;
                    report.session_prefill_stored_bytes = pool_shelf.stored_bytes();
                    report.session_prefill_ram_limit_bytes = pool_shelf.ram_limit_bytes();
                    report.session_prefill_shelf_stats = pool_shelf.stats();
                    pool_shelf.close_tiered();
                    closed_tiered_for_rename = true;
                } else {
                    if (!x15_session::stream_ram_shelf_to_pages_bin_and_meta(
                            pool_shelf,
                            (pdir / "pages.bin").string(),
                            (pdir / "pages.meta").string(),
                            args.session_min_free_bytes,
                            smeta.f_pages_bin.size,
                            smeta.f_pages_meta.size,
                            smeta.f_pages_meta.sha256,
                            err)) {
                        throw std::runtime_error("SESSION_SAVE_PAGES_STREAM_FAIL: " + err);
                    }
                    smeta.f_pages_meta.has_sha256 = true;
                    if (smeta.f_pages_bin.size == 0ull) {
                        smeta.f_pages_bin.has_sha256 = true;
                        smeta.f_pages_bin.sha256 = sha256_bytes(nullptr, 0u);
                    } else {
                        smeta.f_pages_bin.has_sha256 = false;
                    }
                    fsizes.pages_bin = smeta.f_pages_bin.size;
                    fsizes.pages_meta = smeta.f_pages_meta.size;
                }

                // 4. `state.bin`
                {
                    std::vector<uint8_t> state_bytes;
                    build_current_state_bin(state_bytes);
                    if (!x15_session::detail::write_binary_file_strict(
                            (pdir / "state.bin").string(), state_bytes.data(), state_bytes.size(), err)) {
                        throw std::runtime_error("SESSION_SAVE_STATE_WRITE_FAIL: " + err);
                    }
                    smeta.f_state_bin.size = static_cast<uint64_t>(state_bytes.size());
                    smeta.f_state_bin.has_sha256 = true;
                    smeta.f_state_bin.sha256 = sha256_bytes(state_bytes.data(), state_bytes.size());
                    fsizes.state_bin = smeta.f_state_bin.size;
                }

                // 5. `tokens.i32` (`[0, prefix)`)
                {
                    const size_t tok_bytes = static_cast<size_t>(args.prefix) * sizeof(llama_token);
                    if (!x15_session::detail::write_binary_file_strict(
                            (pdir / "tokens.i32").string(), tok.data(), tok_bytes, err)) {
                        throw std::runtime_error("SESSION_SAVE_TOKENS_WRITE_FAIL: " + err);
                    }
                    smeta.f_tokens_i32.size = static_cast<uint64_t>(tok_bytes);
                    smeta.f_tokens_i32.has_sha256 = true;
                    smeta.f_tokens_i32.sha256 = sha256_bytes(tok.data(), tok_bytes);
                    fsizes.tokens_i32 = smeta.f_tokens_i32.size;
                }

                // 6. `session.json` written LAST, then atomic rename `<dir>.partial` -> `<dir>`
                {
                    const std::string sj_text = x15_session::serialize_session_meta_json(smeta);
                    if (!x15_session::detail::write_binary_file_strict(
                            (pdir / "session.json").string(), sj_text.data(), sj_text.size(), err)) {
                        throw std::runtime_error("SESSION_SAVE_META_WRITE_FAIL: " + err);
                    }
                    fsizes.session_json = static_cast<uint64_t>(sj_text.size());
                }
                fs::rename(pdir, fdir);

                // If probe or ask continues after save and SSD shelf was closed for rename, re-open read-only!
                if (closed_tiered_for_rename && (effective_probe_end > args.prefix || has_ask)) {
                    const std::string final_pages_bin = (fdir / "pages.bin").string();
                    x15_mini::ShelfTieredConfig rcfg;
                    rcfg.ram_limit_bytes = args.shelf_ram_limit_bytes;
                    rcfg.ssd_path = final_pages_bin;
                    rcfg.keep_ssd_file = true;
                    if (!tiered_shelf.init_readonly_existing(
                            n_layers_u32, kPageTokensStd, k_row_bytes, v_row_bytes,
                            saved_ssd_page_ids, saved_ssd_csums, rcfg, err)) {
                        throw std::runtime_error("SESSION_SAVE_POST_RENAME_REOPEN_FAIL: " + err);
                    }
                    pool_shelf.bind_tiered(tiered_shelf, final_pages_bin);
                }

                report.session_ran = true;
                report.session_mode = "save";
                report.session_dir = args.session_save_dir;
                report.session_file_sizes = fsizes;
                report.session_save_seconds = (std::max)(0.0, qpc_now_seconds() - t_save0);
                report.session_verify.verified_pos_max = static_cast<int64_t>(args.prefix - 1u);

                std::cout << "session_save_done dir=" << args.session_save_dir
                          << " save_s=" << report.session_save_seconds
                          << " cells_b=" << fsizes.cells_bin
                          << " pages_b=" << fsizes.pages_bin
                          << " state_b=" << fsizes.state_bin
                          << " kmean_b=" << fsizes.kmean_f32 << "\n";
            } else if (args.session_reload_inplace) {
                // Stage 7: In-place RAM reload via EXACT same restore function!
                // unsqueeze pool K to Δ=0 before capture so reload verifies Δ=0 identically to `--session-load`.
                if (pos_squeeze.enabled) {
                    const double t_u0 = qpc_now_seconds();
                    if (!pos_squeeze.refresh_gpu(
                            0LL, /*new_active=*/false,
                            cb_state.tensors, pool_shelf, pool_rt.residency, pool_rt.is_graduated,
                            [&]() { llama_synchronize(ctx); },
                            [&](size_t fidx) { pool_rt.mark_slot_dirty(fidx); },
                            []() -> double { return qpc_now_seconds(); },
                            err, copy_writer_guard.writer.get())) {
                        throw std::runtime_error("SESSION_INPLACE_UNSQUEEZE_FAIL: " + err);
                    }
                    pos_squeeze.save_unsqueeze_seconds += (std::max)(0.0, qpc_now_seconds() - t_u0);
                }
                llama_synchronize(ctx);
                std::vector<uint8_t> cells_buf;
                if (!x15_session::llama_bridge::capture_full_seq0_cells(ctx, cells_buf, err)) {
                    throw std::runtime_error("SESSION_INPLACE_CAPTURE_CELLS_FAIL: " + err);
                }
                std::vector<uint8_t> state_bytes;
                build_current_state_bin(state_bytes);

                x15_session::SessionFileSizes fsizes;
                fsizes.cells_bin = static_cast<uint64_t>(cells_buf.size());
                fsizes.state_bin = static_cast<uint64_t>(state_bytes.size());
                fsizes.kmean_f32 = static_cast<uint64_t>(s7_inplace_kmean_f32.size() * sizeof(float));
                fsizes.tokens_i32 = args.prefix * sizeof(llama_token);

                if (!x15_session::llama_bridge::restore_session_into_ctx(
                        ctx, mem, /*clear_mem_seq0_first=*/true,
                        cells_buf.data(), cells_buf.size(),
                        state_bytes.data(), state_bytes.size(),
                        report.recurrent_sha256,
                        prefill_logits_sha256,
                        tok.data(), args.prefix,
                        actual_n_ctx, args.pool_pages, args.window_pages, kPageTokensStd,
                        max_pool_pages, vocab,
                        static_cast<int32_t>(GGML_TYPE_Q4_0), static_cast<int32_t>(GGML_TYPE_Q4_0),
                        k_row_bytes, v_row_bytes, user_excluded_pages,
                        prep_text, prep_attn, /*kmean_file_path=*/"",
                        prep_attn ? &s7_inplace_kmean_f32 : nullptr,
                        fast_search_cfg, n_head_kv, head_dim_k,
                        cb_state.tensors, pool_shelf, tracker, pool_rt, text_idx, fast_search,
                        prefill_last_logits, cur_far, rec_end,
                        [](llama_context * c, std::vector<uint8_t> & b, std::string & e) {
                            return capture_recurrent_partial_into(c, b, e);
                        },
                        []() -> double { return qpc_now_seconds(); },
                        report.session_verify, err, pos_squeeze_ptr)) {
                    throw std::runtime_error(err);
                }
                cells_buf.clear();
                cells_buf.shrink_to_fit();
                state_bytes.clear();
                state_bytes.shrink_to_fit();
                s7_inplace_kmean_f32.clear();
                s7_inplace_kmean_f32.shrink_to_fit();

                if (pos_squeeze.enabled) {
                    const int64_t resume_pq = x15_mini::PosSqueeze::quantize_pos(static_cast<int64_t>(args.prefix));
                    if (!pos_squeeze.refresh_gpu(
                            resume_pq, /*new_active=*/true,
                            cb_state.tensors, pool_shelf, pool_rt.residency, pool_rt.is_graduated,
                            [&]() { llama_synchronize(ctx); },
                            [&](size_t fidx) { pool_rt.mark_slot_dirty(fidx); },
                            []() -> double { return qpc_now_seconds(); },
                            err, copy_writer_guard.writer.get())) {
                        throw std::runtime_error("SESSION_INPLACE_POS_SQUEEZE_REFRESH_FAIL: " + err);
                    }
                    if (prep_attn) {
                        if (!pos_squeeze.sync_index_and_turns(
                                fast_search, cur_far,
                                []() -> double { return qpc_now_seconds(); }, err)) {
                            throw std::runtime_error("SESSION_INPLACE_POS_SQUEEZE_INDEX_FAIL: " + err);
                        }
                    }
                }

                report.session_ran = true;
                report.session_mode = "inplace";
                report.session_dir.clear();
                report.session_file_sizes = fsizes;
                check_mask_next_batch = true;

                std::cout << "session_inplace_reload_done prefix=" << args.prefix
                          << " restore_s=" << report.session_verify.restore_seconds
                          << " verified_pool=" << report.session_verify.verified_pool_slots
                          << " verified_win=" << report.session_verify.verified_window_cells
                          << " recurrent_sha256=" << report.recurrent_sha256 << "\n";
            }
            }  // end if (is_session_load) / else

            // Capture Stage 4 post-prefill baseline ONCE before any probe or question runs
            x15_mini::AskBaselineState ask_baseline;
            if (has_ask) {
                const llama_pos base_pmax = llama_memory_seq_pos_max(mem, static_cast<llama_seq_id>(0));
                if (base_pmax != static_cast<llama_pos>(args.prefix - 1u)) {
                    throw std::runtime_error(
                        "Stage 4 baseline seq_pos_max=" + std::to_string(base_pmax) +
                        " != prefix-1 (" + std::to_string(args.prefix - 1u) + ")");
                }
                if (pos_squeeze.enabled) {
                    const int64_t base_pq = x15_mini::PosSqueeze::quantize_pos(static_cast<int64_t>(args.prefix));
                    if (!pos_squeeze.refresh_gpu(
                            base_pq, /*new_active=*/true,
                            cb_state.tensors, pool_shelf, pool_rt.residency, pool_rt.is_graduated,
                            [&]() { llama_synchronize(ctx); },
                            [&](size_t fidx) { pool_rt.mark_slot_dirty(fidx); },
                            []() -> double { return qpc_now_seconds(); },
                            err, copy_writer_guard.writer.get())) {
                        throw std::runtime_error("Stage 4 baseline pos_squeeze refresh failed: " + err);
                    }
                }
                if (!x15_mini::capture_ask_baseline(
                        args.prefix, cur_far, pool_rt,
                        prep_text ? &text_idx : nullptr,
                        rec_end, report.recurrent_sha256, report.shelf_sha256,
                        prefill_logits_sha256, ask_baseline, err)) {
                    throw std::runtime_error(err);
                }
                if (pos_squeeze.enabled) {
                    ask_baseline.base_pq = pos_squeeze.cur_pq;
                    ask_baseline.base_squeeze_active = pos_squeeze.active;
                }
                if (args.ask_stdin && args.ask_max_cells > static_cast<uint64_t>(tracker.free_slots())) {
                    throw std::runtime_error(
                        "--ask-max-cells " + std::to_string(args.ask_max_cells) + " does not fit: free_slots=" +
                        std::to_string(tracker.free_slots()) + ", ctx_actual=" + std::to_string(actual_n_ctx));
                }
                for (const auto & q : ask_questions) {
                    const size_t need_slots = q.max_decode_tokens();
                    if (need_slots > static_cast<size_t>(tracker.free_slots())) {
                        throw std::runtime_error(
                            "Stage 4 insufficient --ctx for question '" + q.id + "': need_decode_tokens=" +
                            std::to_string(need_slots) + " > free_slots=" + std::to_string(tracker.free_slots()) +
                            " (used=" + std::to_string(tracker.used()) + ", ctx_actual=" +
                            std::to_string(actual_n_ctx) + ")");
                    }
                }
            }

            const bool is_pool_fault =
                (args.fault == "pool-wrong-page" ||
                 args.fault == "pool-wrong-record" ||
                 args.fault == "pool-future-q" ||
                 args.fault == "shelf-ssd-corrupt");

            // Shared 1-token decode callback used by both Stage 3 and Stage 4
            auto decode_one_pool_token = [&](
                llama_token tid,
                int32_t model_pos,
                int32_t logical_pos,
                uint32_t active_slots,
                bool do_mask_audit,
                x15_mini::PoolQCaptureState * q_cap_ptr,
                std::string & derr
            ) -> bool {
                const std::vector<llama_token> btok = {tid};
                const std::vector<int32_t> bpos = {model_pos};
                const std::vector<int8_t> blog = {1};
                return decode_stage3_pool_batch(
                    ctx, btok, bpos, blog, active_slots, do_mask_audit,
                    q_cap_ptr, tracker, cb_state, derr, logical_pos);
            };

            // Stage 3 Continuation (`probe`): runs when `effective_probe_end > args.prefix`
            // (0-bit identical to Stage 3 `snap-e3` when `--ask-file` is omitted).
            const bool did_probe_before_ask = (effective_probe_end > args.prefix);
            if (did_probe_before_ask) {
                const double t_pr0 = qpc_now_seconds();
                const size_t n_targets = static_cast<size_t>(effective_probe_end - args.prefix);
                const size_t n_decode_rows = (n_targets > 1u) ? (n_targets - 1u) : 0u;
                report.s3_decode_rows = static_cast<uint64_t>(n_decode_rows);
                const llama_token * target_ptr = has_replaced_probe
                    ? probe_tok.data()
                    : (tok.data() + static_cast<size_t>(args.prefix));

                TokenScoreVectors scores;
                scores.reserve(n_targets);
                double v0 = 0.0, ent0 = 0.0, mrg0 = 0.0;
                int t1_0 = 0, argmax0 = -1;
                if (!compute_token_nll_from_logits(
                        prefill_last_logits.data(), vocab, target_ptr[0],
                        v0, ent0, t1_0, mrg0, err, &argmax0)) {
                    throw std::runtime_error("Stage 3 probe target 0 scoring failed: " + err);
                }
                scores.push_back(v0, ent0, t1_0, mrg0, argmax0);

                // Prepare atomic streaming writers (`residency.u16`, `q_l<il>.f32`)
                AtomicStreamFileWriter res_writer;
                const std::string res_filename = "residency.u16";
                if (args.dump_residency) {
                    res_writer.open(args.out_dir + TAT_SEP + res_filename);
                }
                std::vector<std::unique_ptr<AtomicStreamFileWriter>> q_writers;
                std::vector<std::string> q_filenames;
                if (args.dump_q) {
                    q_writers.reserve(n_layers_u32);
                    q_filenames.resize(n_layers_u32);
                    for (uint32_t L = 0u; L < n_layers_u32; L++) {
                        q_filenames[L] = "q_l" + std::to_string(attn_layers[L]) + ".f32";
                        auto w = std::make_unique<AtomicStreamFileWriter>();
                        w->open(args.out_dir + TAT_SEP + q_filenames[L]);
                        q_writers.push_back(std::move(w));
                    }
                }

                std::vector<uint16_t> s3_fetch_loads_u16(n_decode_rows, static_cast<uint16_t>(0));
                std::vector<float> s3_fetch_ms_f32;
                std::vector<uint16_t> s3_search_top_u16;
                if (probe_use_attn) {
                    s3_search_top_u16.assign(
                        static_cast<size_t>(n_layers_u32) * n_decode_rows * static_cast<size_t>(args.attn_m),
                        static_cast<uint16_t>(0xFFFFu));
                }
                std::vector<uint16_t> res_row_buf;

                if (args.pool_search_mode == x15_mini::PoolSearchMode::kNone) {
                    // `--search none`: batched decode (0-bit identical to Path A when total pages <= F + W!)
                    const uint32_t probe_batch_lim = args.has_probe_batch ? args.probe_batch : args.batch;
                    uint64_t bidx = 0ull;
                    for (size_t rel = 0u; rel < n_decode_rows; ) {
                        if (check_timeout("pool_probe_none_" + std::to_string(rel))) {
                            write_final_mini_json_if_created();
                            return kExitTimeout;
                        }
                        size_t n = (std::min)(static_cast<size_t>(probe_batch_lim), n_decode_rows - rel);
                        const size_t pos0 = static_cast<size_t>(args.prefix) + rel;
                        if (!args.freeze_window) {
                            const size_t max_end = pos0 + n;
                            const size_t first_ge_f =
                                (std::max)(static_cast<size_t>(cur_far), static_cast<size_t>(args.pool_pages));
                            const size_t grad_tok_end =
                                (first_ge_f + static_cast<size_t>(args.window_pages) + 1u) * kPageTokensStd;
                            if (grad_tok_end > pos0 && grad_tok_end < max_end) {
                                n = grad_tok_end - pos0;
                            }
                        }
                        const bool is_last_batch = (rel + n == n_decode_rows);

                        // refresh pool K when `Pq` changes before batched probe decode
                        if (pos_squeeze.enabled) {
                            const int64_t b_pq = x15_mini::PosSqueeze::quantize_pos(static_cast<int64_t>(pos0));
                            if (b_pq != pos_squeeze.cur_pq || !pos_squeeze.active) {
                                const double t_rf0 = qpc_now_seconds();
                                if (!pos_squeeze.refresh_gpu(
                                        b_pq, /*new_active=*/true,
                                        cb_state.tensors, pool_shelf, pool_rt.residency, pool_rt.is_graduated,
                                        [&]() { llama_synchronize(ctx); },
                                        [&](size_t fidx) { pool_rt.mark_slot_dirty(fidx); },
                                        []() -> double { return qpc_now_seconds(); },
                                        err, copy_writer_guard.writer.get())) {
                                    throw std::runtime_error("Stage 3 probe pos_squeeze refresh failed: " + err);
                                }
                                report.s3_copy_seconds += (std::max)(0.0, qpc_now_seconds() - t_rf0);
                            }
                        }
                        // After the refresh, so that the refresh cannot repair the injected fault
                        if (bidx == 0ull && is_pool_fault) {
                            llama_synchronize(ctx);
                            if (!pool_rt.inject_fallback_fault_if_needed(
                                    cb_state.tensors, pool_shelf, args.fault, static_cast<int64_t>(pos0), err, pos_squeeze_ptr)) {
                                throw std::runtime_error(err);
                            }
                        }

                        // Stage 3 Fix #3: register short-doc (`prefix < F * 64`) live initial pages `< F`
                        const uint32_t mask_full_slots = x15_mini::compute_mask_full_pool_slots(
                            pool_rt.active_pool_slots, static_cast<int32_t>(pos0), kPageTokensStd);
                        {
                            const double t_au0 = qpc_now_seconds();
                            if (args.dump_residency) {
                                for (size_t r = 0u; r < n; r++) {
                                    if (!pool_rt.register_live_initial_page_if_needed(
                                            static_cast<int32_t>(pos0 + r), kPageTokensStd, err)) {
                                        throw std::runtime_error(err);
                                    }
                                    if (!pool_rt.pack_residency_row_u16(res_row_buf, err)) {
                                        throw std::runtime_error(err);
                                    }
                                    res_writer.write(res_row_buf.data(), res_row_buf.size() * sizeof(uint16_t));
                                }
                            } else {
                                for (size_t r = 0u; r < n; r++) {
                                    if (!pool_rt.register_live_initial_page_if_needed(
                                            static_cast<int32_t>(pos0 + r), kPageTokensStd, err)) {
                                        throw std::runtime_error(err);
                                    }
                                }
                            }
                            if (!pool_rt.verify_step_causality(
                                    static_cast<int64_t>(pos0), args.window_pages, kPageTokensStd,
                                    nullptr, 0u, err)) {
                                throw std::runtime_error(err);
                            }

                            bool do_spot_check = false;
                            bool drain_dirty = false;
                            x15_mini::compute_step_kv_spot_audit(
                                args.audit_mode, static_cast<uint64_t>(rel), bidx, is_last_batch,
                                pool_rt.fault_state.injected, do_spot_check, drain_dirty);
                            if (do_spot_check) {
                                llama_synchronize(ctx);
                                if (!pool_rt.run_kv_spot_check_round(
                                        cb_state.tensors, pool_shelf, bidx, 32u, drain_dirty, err)) {
                                    throw std::runtime_error(err);
                                }
                            }
                            report.s3_audit_seconds += (qpc_now_seconds() - t_au0);
                        }

                        const bool do_mask_audit = x15_mini::should_audit_step_mask(
                            args.audit_mode, bidx, is_last_batch, check_mask_next_batch);
                        std::vector<llama_token> btok(n);
                        std::vector<int32_t> bpos(n);
                        std::vector<int8_t> blog(n, 1);
                        for (size_t j = 0; j < n; j++) {
                            btok[j] = target_ptr[rel + j];
                            bpos[j] = static_cast<int32_t>(pos0 + j);
                        }

                        const double ma_before = cb_state.s3_mask_audit_seconds;
                        const double t_dec0 = qpc_now_seconds();
                        if (!decode_stage3_pool_batch(
                                ctx, btok, bpos, blog, mask_full_slots, do_mask_audit,
                                args.dump_q ? &pool_q_cap : nullptr, tracker, cb_state, err)) {
                            throw std::runtime_error("Stage 3 probe decode failed at rel=" +
                                                     std::to_string(rel) + ": " + err);
                        }
                        const double dec_wall = qpc_now_seconds() - t_dec0;
                        const double ma_delta = (std::max)(0.0, cb_state.s3_mask_audit_seconds - ma_before);
                        report.s3_audit_seconds += ma_delta;
                        report.s3_probe_decode_seconds += (std::max)(0.0, dec_wall - ma_delta);
                        check_mask_next_batch = false;

                        if (args.dump_q) {
                            const double t_qd0 = qpc_now_seconds();
                            const size_t q_bytes = n * pool_q_cap.row_bytes_f32;
                            for (uint32_t L = 0u; L < n_layers_u32; L++) {
                                q_writers[L]->write(pool_q_cap.layer_q_ptr(L), q_bytes);
                            }
                            report.s3_audit_seconds += (qpc_now_seconds() - t_qd0);
                        }

                        std::vector<const float *> rows(n);
                        std::vector<llama_token> ids(n);
                        for (size_t j = 0; j < n; j++) {
                            rows[j] = llama_get_logits_ith(ctx, static_cast<int32_t>(j));
                            ids[j] = target_ptr[rel + j + 1u];
                        }
                        if (!score_rows_parallel(rows, vocab, ids, kScoreThreads, scores, err)) {
                            throw std::runtime_error("Stage 3 probe scoring failed at rel=" +
                                                     std::to_string(rel) + ": " + err);
                        }

                        double live_wait_s = 0.0;
                        if (!args.freeze_window) {
                            const size_t total_dec_now = pos0 + n;
                            const uint32_t next_far =
                                compute_stream_far_end_page(total_dec_now, args.window_pages, kPageTokensStd);
                            if (next_far > cur_far) {
                                uint32_t live_ld = 0u;
                                graduate_range_s3(
                                    cur_far, next_far, static_cast<int32_t>(total_dec_now - 1u),
                                    /*is_prefill=*/false, static_cast<int64_t>(rel + n - 1u),
                                    is_last_batch, &live_ld, &live_wait_s);
                                cur_far = next_far;
                                if (live_ld > static_cast<uint32_t>((std::numeric_limits<uint16_t>::max)())) {
                                    throw std::runtime_error("Stage 3 live graduation loads overflow uint16_t");
                                }
                                s3_fetch_loads_u16[rel + n - 1u] = static_cast<uint16_t>(live_ld);
                            }
                        }

                        s3_step_wait_ms.insert(s3_step_wait_ms.end(), n, 0.0);
                        if (live_wait_s > 0.0 && !s3_step_wait_ms.empty()) {
                            s3_step_wait_ms.back() += live_wait_s * 1000.0;
                        }
                        rel += n;
                        bidx++;
                    }
                    // Stage 3 Fix #9-5 & e5 Fix #1: full final dirty drain ONLY for `--audit full` or fault
                    if (!args.freeze_window && pool_rt.has_dirty_slots()) {
                        if (args.audit_mode == x15_mini::PoolAuditMode::kFull || pool_rt.fault_state.injected) {
                            const double t_au0 = qpc_now_seconds();
                            llama_synchronize(ctx);
                            if (!pool_rt.run_kv_spot_check_round(
                                    cb_state.tensors, pool_shelf, bidx, 32u, /*drain_dirty=*/true, err)) {
                                throw std::runtime_error("Stage 3 final live-graduation dirty check failed: " + err);
                            }
                            report.s3_audit_seconds += (qpc_now_seconds() - t_au0);
                        } else {
                            pool_rt.clear_all_dirty_slots();
                        }
                    }
                } else {
                    // `--search text|attn|text+attn`: strict 1-token steps via shared helper
                    // + per-token 5-column float32 timing table (`fetch_ms.f32`)
                    x15_mini::PoolStepScratch s3_scratch;
                    s3_scratch.reset(n_layers_u32, args.attn_m);
                    s3_fetch_ms_f32.reserve(n_decode_rows * 5u);
                    const bool probe_need_q_cap = probe_use_attn || args.dump_q;

                    for (size_t r = 0u; r < n_decode_rows; r++) {
                        if (check_timeout("pool_probe_step_" + std::to_string(r))) {
                            write_final_mini_json_if_created();
                            return kExitTimeout;
                        }
                        const bool is_last_row = (r + 1u == n_decode_rows);
                        x15_mini::PoolSingleStepResult step_res;
                        if (!x15_mini::execute_pool_single_token_step(
                                r, static_cast<int32_t>(args.prefix + r),
                                static_cast<int32_t>(args.prefix + r), target_ptr[r], is_last_row,
                                args.window_pages, args.audit_mode,
                                probe_use_text, probe_use_attn, probe_need_q_cap,
                                args.text_m, args.text_lo, args.attn_m,
                                is_pool_fault, args.fault,
                                args.dump_residency, args.dump_q,
                                check_mask_next_batch,
                                pool_rt, cb_state.tensors, pool_shelf,
                                probe_use_text ? &text_idx : nullptr,
                                probe_use_text ? &text_banned : nullptr,
                                probe_use_attn ? &fast_search : nullptr,
                                probe_need_q_cap ? &pool_q_cap : nullptr,
                                s3_scratch,
                                [&]() { llama_synchronize(ctx); },
                                []() -> double { return qpc_now_seconds(); },
                                [&]() -> double { return cb_state.s3_q_read_seconds; },
                                [&]() -> double { return cb_state.s3_mask_audit_seconds; },
                                decode_one_pool_token,
                                [&](const std::vector<uint16_t> & row_u16) {
                                    res_writer.write(row_u16.data(), row_u16.size() * sizeof(uint16_t));
                                },
                                [&](const x15_mini::PoolQCaptureState & qcap) {
                                    for (uint32_t L = 0u; L < n_layers_u32; L++) {
                                        q_writers[L]->write(qcap.layer_q_ptr(L), qcap.row_bytes_f32);
                                    }
                                },
                                step_res, err, /*run_per_step_kv_spot=*/true,
                                copy_writer_guard.writer.get(), pos_squeeze_ptr, /*step_squeeze_active=*/true)) {
                            throw std::runtime_error("Stage 3 probe step failed: " + err);
                        }

                        if (probe_use_attn) {
                            for (uint32_t L = 0u; L < n_layers_u32; L++) {
                                const size_t dst_base =
                                    (static_cast<size_t>(L) * n_decode_rows + r) * static_cast<size_t>(args.attn_m);
                                const size_t src_base = static_cast<size_t>(L) * static_cast<size_t>(args.attn_m);
                                for (int32_t k = 0; k < args.attn_m; k++) {
                                    const int p = s3_scratch.prev_attn_top[src_base + static_cast<size_t>(k)];
                                    if (p < 0) {
                                        s3_search_top_u16[dst_base + static_cast<size_t>(k)] = static_cast<uint16_t>(0xFFFFu);
                                    } else if (p >= 65535) {
                                        throw std::runtime_error("Stage 3 search_top page_id overflows uint16_t");
                                    } else {
                                        s3_search_top_u16[dst_base + static_cast<size_t>(k)] = static_cast<uint16_t>(p);
                                    }
                                }
                            }
                        }

                        // Score logits of row `r` against `target_ptr[r + 1]` (included in compute & total ms)
                        const double t_lg0 = qpc_now_seconds();
                        double vr = 0.0, entr = 0.0, mrgr = 0.0;
                        int t1_r = 0, argmax_r = -1;
                        if (!compute_token_nll_from_logits(
                                llama_get_logits_ith(ctx, 0), vocab, target_ptr[r + 1u],
                                vr, entr, t1_r, mrgr, err, &argmax_r)) {
                            throw std::runtime_error("Stage 3 probe scoring failed at r=" +
                                                     std::to_string(r) + ": " + err);
                        }
                        const double logits_s = (std::max)(0.0, qpc_now_seconds() - t_lg0);
                        scores.push_back(vr, entr, t1_r, mrgr, argmax_r);
                        step_res.compute_seconds += logits_s;
                        step_res.total_seconds += logits_s;

                        report.s3_search_seconds += step_res.search_seconds;
                        report.s3_copy_seconds += step_res.copy_seconds;
                        report.s3_probe_decode_seconds +=
                            (std::max)(0.0, step_res.decode_wall_seconds - step_res.mask_audit_seconds);
                        report.s3_audit_seconds += step_res.audit_seconds;

                        float ms_row[5] = {};
                        step_res.pack_ms_row_f32(ms_row);
                        s3_fetch_ms_f32.insert(s3_fetch_ms_f32.end(), ms_row, ms_row + 5);
                        s3_step_wait_ms.push_back(step_res.shelf_fetch_wait_seconds * 1000.0);

                        uint32_t step_loads_count = step_res.total_loads_count;
                        double live_wait_s = 0.0;
                        // Optional live window graduation (`--freeze-window 0`), strictly AFTER `FastPageSearch(Q[r])`
                        if (!args.freeze_window) {
                            const size_t total_dec_now = static_cast<size_t>(args.prefix) + r + 1u;
                            const uint32_t next_far =
                                compute_stream_far_end_page(total_dec_now, args.window_pages, kPageTokensStd);
                            if (next_far > cur_far) {
                                graduate_range_s3(
                                    cur_far, next_far, static_cast<int32_t>(total_dec_now - 1u),
                                    /*is_prefill=*/false, static_cast<int64_t>(r), is_last_row,
                                    &step_loads_count, &live_wait_s);
                                cur_far = next_far;
                                if (live_wait_s > 0.0 && !s3_step_wait_ms.empty()) {
                                    s3_step_wait_ms.back() += live_wait_s * 1000.0;
                                }
                            }
                        }

                        if (step_loads_count > static_cast<uint32_t>((std::numeric_limits<uint16_t>::max)())) {
                            throw std::runtime_error("Stage 3 step_loads_count overflows uint16_t at r=" +
                                                     std::to_string(r));
                        }
                        s3_fetch_loads_u16[r] = static_cast<uint16_t>(step_loads_count);
                    }
                    // Stage 3 Fix #9-5 & e5 Fix #1: full final dirty drain ONLY for `--audit full` or fault
                    if (!args.freeze_window && pool_rt.has_dirty_slots()) {
                        if (args.audit_mode == x15_mini::PoolAuditMode::kFull || pool_rt.fault_state.injected) {
                            const double t_au0 = qpc_now_seconds();
                            llama_synchronize(ctx);
                            if (!pool_rt.run_kv_spot_check_round(
                                    cb_state.tensors, pool_shelf, static_cast<uint64_t>(n_decode_rows),
                                    32u, /*drain_dirty=*/true, err)) {
                                throw std::runtime_error("Stage 3 final live-graduation dirty check failed: " + err);
                            }
                            report.s3_audit_seconds += (qpc_now_seconds() - t_au0);
                        } else {
                            pool_rt.clear_all_dirty_slots();
                        }
                    }
                }

                if (args.fault == "shelf-ssd-corrupt" && !pool_rt.fault_state.injected) {
                    llama_synchronize(ctx);
                    if (!pool_rt.inject_fallback_fault_if_needed(
                            cb_state.tensors, pool_shelf, args.fault, -1, err)) {
                        throw std::runtime_error(err);
                    }
                }
                if (is_pool_fault) {
                    throw std::runtime_error(
                        "POOL_FAULT_NOT_CAUGHT: --fault " + args.fault + " was not caught by verification!");
                }
                if (!pool_rt.planner.verify_invariants(err)) {
                    throw std::runtime_error("Stage 3 PoolPlanner::verify_invariants failed: " + err);
                }
                if (pool_rt.planner.total_loads() != pool_rt.prefill_loads_total + pool_rt.probe_loads_total) {
                    throw std::runtime_error(
                        "Stage 3 PoolPlanner total_loads (" + std::to_string(pool_rt.planner.total_loads()) +
                        ") != engine applied loads (" +
                        std::to_string(pool_rt.prefill_loads_total + pool_rt.probe_loads_total) + ")");
                }

                report.probe_score_seconds = qpc_now_seconds() - t_pr0;

                // Commit atomic artifacts (`fetch_loads.u16`, `fetch_ms.f32`, `residency.u16`, `search_top.u16`, `q_l*.f32`)
                {
                    const std::string fl_name = "fetch_loads.u16";
                    write_bytes_atomic_no_overwrite(
                        args.out_dir + TAT_SEP + fl_name,
                        s3_fetch_loads_u16.empty() ? nullptr : s3_fetch_loads_u16.data(),
                        s3_fetch_loads_u16.size() * sizeof(uint16_t));
                    report.s3_fetch_loads_file = fl_name;
                    report.s3_fetch_loads_sha256 = sha256_bytes(
                        s3_fetch_loads_u16.empty() ? nullptr : s3_fetch_loads_u16.data(),
                        s3_fetch_loads_u16.size() * sizeof(uint16_t));
                }
                if (args.pool_search_mode != x15_mini::PoolSearchMode::kNone) {
                    if (s3_fetch_ms_f32.size() != n_decode_rows * 5u) {
                        throw std::runtime_error("Stage 3 fetch_ms.f32 row count mismatch");
                    }
                    const std::string ms_name = "fetch_ms.f32";
                    write_bytes_atomic_no_overwrite(
                        args.out_dir + TAT_SEP + ms_name,
                        s3_fetch_ms_f32.empty() ? nullptr : s3_fetch_ms_f32.data(),
                        s3_fetch_ms_f32.size() * sizeof(float));
                    report.s3_fetch_ms_file = ms_name;
                    report.s3_fetch_ms_sha256 = sha256_bytes(
                        s3_fetch_ms_f32.empty() ? nullptr : s3_fetch_ms_f32.data(),
                        s3_fetch_ms_f32.size() * sizeof(float));
                    report.s3_fetch_ms_rows = static_cast<uint64_t>(n_decode_rows);
                }
                if (args.dump_residency) {
                    res_writer.commit();
                    report.s3_residency_file = res_filename;
                    report.s3_residency_sha256 = sha256_file(res_writer.dst_path());
                }
                if (probe_use_attn) {
                    const std::string st_name = "search_top.u16";
                    write_bytes_atomic_no_overwrite(
                        args.out_dir + TAT_SEP + st_name,
                        s3_search_top_u16.empty() ? nullptr : s3_search_top_u16.data(),
                        s3_search_top_u16.size() * sizeof(uint16_t));
                    report.s3_search_top_file = st_name;
                    report.s3_search_top_sha256 = sha256_bytes(
                        s3_search_top_u16.empty() ? nullptr : s3_search_top_u16.data(),
                        s3_search_top_u16.size() * sizeof(uint16_t));
                }
                if (args.dump_q) {
                    report.s3_q_dump_files.clear();
                    report.s3_q_dump_files.reserve(n_layers_u32);
                    for (uint32_t L = 0u; L < n_layers_u32; L++) {
                        q_writers[L]->commit();
                        x15_mini::PoolQDumpFileEntry ent;
                        ent.layer = attn_layers[L];
                        ent.file = q_filenames[L];
                        ent.bytes = q_writers[L]->bytes_written();
                        ent.sha256 = sha256_file(q_writers[L]->dst_path());
                        report.s3_q_dump_files.push_back(std::move(ent));
                    }
                }

                report.s3_all_loads = x15_mini::summarize_stage2_loads(s3_fetch_loads_u16, 0u);
                report.s3_steady_loads = x15_mini::summarize_stage2_loads(s3_fetch_loads_u16, 256u);

                // Emit `keep-<probe_end>.nll.json` (identical schema to Stage 1/2)
                if (scores.values.size() != n_targets) {
                    throw std::runtime_error("Stage 3 probe NLL count mismatch");
                }
                const double mean_nll =
                    std::accumulate(scores.values.begin(), scores.values.end(), 0.0) / static_cast<double>(n_targets);
                const std::string nll_sha =
                    sha256_bytes(scores.values.data(), scores.values.size() * sizeof(double));
                const std::string target_tok_sha =
                    sha256_bytes(target_ptr, n_targets * sizeof(llama_token));
                const std::string nll_filename = "keep-" + std::to_string(effective_probe_end) + ".nll.json";
                const std::string nll_path = args.out_dir + TAT_SEP + nll_filename;

                std::ostringstream njs;
                njs << "{"
                    << "\"schema\":\"GPREP-MULTI-KEEP-NLL-v1\","
                    << "\"arm_id\":\"x15_mini_stage3_pool\","
                    << "\"probe_start\":" << args.prefix << ","
                    << "\"probe_end\":" << effective_probe_end << ","
                    << "\"target_start\":" << args.prefix << ","
                    << "\"target_end_exclusive\":" << effective_probe_end << ","
                    << "\"target_count\":" << n_targets << ","
                    << "\"nonfinite_count\":0,"
                    << "\"mean_nll\":" << json_double(mean_nll) << ","
                    << "\"nll_values_sha256\":" << json_string(nll_sha) << ","
                    << "\"token_sha256\":" << json_string(target_tok_sha) << ","
                    << "\"input_tokens_sha256\":" << json_string(report.tokens_sha256) << ","
                    << "\"probe_tokens_replaced\":" << (has_replaced_probe ? "true" : "false") << ","
                    << "\"probe_tokens_file\":" << (has_replaced_probe ? json_string(args.probe_tokens_path) : "null") << ","
                    << "\"probe_tokens_sha256\":" << (has_replaced_probe ? json_string(report.probe_tokens_sha256) : "null") << ","
                    << "\"probe_tokens_len\":" << (has_replaced_probe ? std::to_string(probe_tok.size()) : "null") << ","
                    << "\"prefill_last_logits_sha256\":" << json_string(prefill_logits_sha256) << ","
                    << "\"recurrent_sha256_end_prefill\":" << json_string(report.recurrent_sha256) << ","
                    << "\"nll_values\":[";
                for (size_t i = 0; i < scores.values.size(); i++) {
                    if (i) njs << ',';
                    njs << json_double(scores.values[i]);
                }
                njs << "],\"nll_by_target_position\":[";
                for (size_t i = 0; i < scores.values.size(); i++) {
                    if (i) njs << ',';
                    njs << json_double(scores.values[i]);
                }
                njs << "],\"entropy\":[";
                for (size_t i = 0; i < scores.entropy.size(); i++) {
                    if (i) njs << ',';
                    njs << json_double(scores.entropy[i]);
                }
                njs << "],\"top1\":[";
                for (size_t i = 0; i < scores.top1.size(); i++) {
                    if (i) njs << ',';
                    njs << scores.top1[i];
                }
                njs << "],\"margin\":[";
                for (size_t i = 0; i < scores.margin.size(); i++) {
                    if (i) njs << ',';
                    njs << json_double(scores.margin[i]);
                }
                njs << "],\"argmax_token_id\":[";
                for (size_t i = 0; i < scores.argmax_token_id.size(); i++) {
                    if (i) njs << ',';
                    njs << scores.argmax_token_id[i];
                }
                njs << "]}\n";
                write_file_atomic_no_overwrite(nll_path, njs.str());

                report.has_probe_result = true;
                report.probe_nll_file = nll_filename;
                report.probe_target_count = static_cast<uint64_t>(n_targets);
                report.probe_mean_nll = mean_nll;
                report.probe_nll_values_sha256 = nll_sha;

                std::cout << "stage3_pool_done search=" << x15_mini::pool_search_mode_name(args.pool_search_mode)
                          << " probe_loads=" << report.s3_all_loads.total
                          << " mean=" << report.s3_all_loads.mean
                          << " p95=" << report.s3_all_loads.p95
                          << " copy_s=" << report.s3_copy_seconds
                          << " search_s=" << report.s3_search_seconds
                          << " q_read_s=" << cb_state.s3_q_read_seconds
                          << " decode_s=" << report.s3_probe_decode_seconds
                          << " mask_checks=" << cb_state.s3_mask_checks_count
                          << " kv_spot_checks=" << pool_rt.kv_spot_checks_count
                          << " mean_nll=" << mean_nll << "\n";
            }

            // =========================================================================
            // Stage 4 (`--ask-file`): Single Prefill, Multi-Question Ask Loop
            // =========================================================================
            if (has_ask) {
                const double t_ask0 = qpc_now_seconds();
                report.stage4_ran = true;
                report.s4_total_questions = ask_questions.size();

                const std::string ask_subdir = args.out_dir + TAT_SEP "ask";
                std::filesystem::create_directories(ask_subdir);

                x15_mini::AskSessionReport ask_rep;
                ask_rep.pool_pages = args.pool_pages;
                ask_rep.window_pages = args.window_pages;
                ask_rep.default_search = x15_mini::pool_search_mode_name(args.pool_search_mode);
                ask_rep.prefix_tokens = args.prefix;
                ask_rep.n_layers = n_layers_u32;
                ask_rep.ask_file = args.ask_file;
                ask_rep.ask_file_sha256 = report.s4_ask_file_sha256;
                ask_rep.ask_stops_file = args.ask_stops_path;
                ask_rep.ask_stops_sha256 = report.s4_ask_stops_sha256;
                ask_rep.ask_limit_s = args.ask_limit_s;
                ask_rep.ask_batch_nosearch = args.ask_batch_nosearch;
                ask_rep.ask_top_k = args.ask_top_k;
                ask_rep.ask_min_p = args.ask_min_p;
                ask_rep.ask_presence_penalty = args.ask_presence_penalty;
                ask_rep.emit_pos_squeeze = pos_squeeze.enabled;
                ask_rep.baseline_recurrent_sha256 = ask_baseline.rec_sha256;
                ask_rep.baseline_shelf_sha256 = ask_baseline.shelf_sha256;
                ask_rep.baseline_prefill_logits_sha256 = ask_baseline.prefill_logits_sha256;
                ask_rep.total_questions = ask_questions.size();
                ask_rep.questions.reserve(ask_questions.size());
                ask_rep.mtp_draft = args.mtp_draft;
                if (args.mtp_draft > 0) {
                    // The document was read without this output; the next computation plans its graph again
                    llama_set_embeddings_nextn(ctx, true, /*masked=*/false);
                }

                x15_mini::PoolStepScratch q_scratch;
                const struct llama_vocab * vocab_ptr = llama_model_get_vocab(model);
                std::vector<char> piece_buf(64u);
                uint64_t restore_ordinal = 0ull;

                std::string stdin_rows;  // accepted stdin rows, for the record's fingerprint
                auto finalize_ask_json = [&]() {
                    if (args.ask_stdin) {
                        report.s4_total_questions = ask_questions.size();
                        ask_rep.total_questions = ask_questions.size();
                        report.s4_ask_file_sha256 = sha256_bytes(stdin_rows.data(), stdin_rows.size());
                        ask_rep.ask_file = "(stdin)";
                        ask_rep.ask_file_sha256 = report.s4_ask_file_sha256;
                    }
                    ask_rep.ask_seconds = qpc_now_seconds() - t_ask0;
                    std::string ask_js;
                    std::string jerr;
                    if (!x15_mini::build_ask_json(ask_rep, ask_js, jerr)) {
                        throw std::runtime_error(jerr);
                    }
                    const std::string ask_json_name = "ask.json";
                    write_file_atomic_no_overwrite(args.out_dir + TAT_SEP + ask_json_name, ask_js);
                    report.s4_ask_json_file = ask_json_name;
                    report.s4_ask_json_sha256 = sha256_bytes(ask_js.data(), ask_js.size());
                    report.s4_completed_questions = ask_rep.questions.size();
                    report.s4_timed_out = ask_rep.timed_out;
                    report.s4_restores_total = ask_rep.restores_total;
                    report.s4_restores_checked = ask_rep.restores_checked;
                    report.s4_ask_seconds = ask_rep.ask_seconds;
                };

                // `--time-limit-s` is over: writes the records and says so. `before` names the question that was not started.
                auto global_time_over = [&](const std::string & before) -> bool {
                    if (args.has_time_limit) {
                        const double g_el = qpc_now_seconds() - t_prog0;
                        if (g_el >= args.time_limit_s) {
                            ask_rep.status = "timeout";
                            ask_rep.timed_out = true;
                            ask_rep.timeout_reason =
                                "global --time-limit-s exceeded before question '" + before + "' (" +
                                std::to_string(g_el) + "s >= " + std::to_string(args.time_limit_s) + "s)";
                            report.status = "timeout";
                            report.error = ask_rep.timeout_reason;
                            finalize_ask_json();
                            write_final_mini_json_if_created();
                            return true;
                        }
                    }
                    return false;
                };

                auto restore_to_baseline = [&](size_t qi, const std::string & qid, bool is_final_restore,
                                               x15_mini::AskRestoreOutcome & res_out) {
                    restore_ordinal++;
                    const bool do_verify = args.ask_stdin ||  // stdin: every question may be the last one
                        (restore_ordinal <= 2ull) || (qi == 1u) || (qi == 2u) || is_final_restore;
                    if (!x15_mini::restore_ask_baseline(
                            ctx, mem, ask_baseline, cb_state.tensors, pool_shelf,
                            pool_rt, tracker, prep_text ? &text_idx : nullptr,
                            do_verify, is_final_restore, restore_ordinal,
                            args.fault, report.s4_fault_state,
                            [](llama_context * c, std::vector<uint8_t> & b, std::string & e) {
                                return capture_recurrent_partial_into(c, b, e);
                            },
                            [](const void * d, size_t sz) { return sha256_bytes(d, sz); },
                            []() -> double { return qpc_now_seconds(); },
                            res_out, err, copy_writer_guard.writer.get(), pos_squeeze_ptr)) {
                        report.s4_ask_seconds = qpc_now_seconds() - t_ask0;
                        throw std::runtime_error(
                            "Stage 4 restore before question '" + qid + "' failed: " + err);
                    }
                    ask_rep.restores_total++;
                    report.s4_restores_total = ask_rep.restores_total;
                    if (res_out.restore_checked) {
                        ask_rep.restores_checked++;
                        report.s4_restores_checked = ask_rep.restores_checked;
                    }
                    check_mask_next_batch = true;
                };

                x15_mini::AskStdinLimits stdin_lim;
                stdin_lim.total_prefix_pages = static_cast<size_t>(args.prefix / kPageTokensStd);
                stdin_lim.default_search = args.pool_search_mode;
                stdin_lim.prefix_tokens = args.prefix;
                stdin_lim.max_cells = args.ask_max_cells;
                stdin_lim.n_vocab = static_cast<int32_t>(vocab);
                stdin_lim.text_ready = prep_text;
                stdin_lim.attn_ready = prep_attn;
                stdin_lim.squeeze_on = pos_squeeze.enabled;
                stdin_lim.pool_pages = pool_rt.pool_pages;
                stdin_lim.cur_far = ask_baseline.cur_far;
                stdin_lim.base_pinned = &ask_baseline.is_pinned;
                stdin_lim.text_m = static_cast<uint32_t>(args.text_m);
                stdin_lim.attn_m = static_cast<uint32_t>(args.attn_m);
                stdin_lim.mtp_draft = args.mtp_draft;
                std::unordered_set<std::string> stdin_seen;
                uint64_t stdin_line_no = 0ull;
                // Says "@@READY", then reads stdin until one good question arrives. `false` = end of input or "quit".
                auto read_stdin_question = [&]() -> bool {
                    std::cout << "@@READY {\"answered\":" << ask_rep.questions.size() << ",\"prefix\":" << args.prefix
                              << ",\"max_cells\":" << args.ask_max_cells << "}\n" << std::flush;
                    std::string line;
                    bool too_long = false;
                    while (x15_mini::read_line_limited(std::cin, x15_mini::kAskStdinMaxLine, line, too_long)) {
                        stdin_line_no++;
                        if (too_long) {
                            std::cout << "@@ERR {\"line\":" << stdin_line_no << ",\"error\":\"the line is too long\"}\n" << std::flush;
                            continue;
                        }
                        if (!line.empty() && line.back() == '\r') line.pop_back();
                        if (line.find_first_not_of(" \t") == std::string::npos) continue;
                        if (line == "quit") return false;
                        if (line.rfind("tok\t", 0u) == 0u) {  // text -> token ids, so that the front end needs no tokenizer of its own
                            std::string text;
                            std::string terr;
                            if (!x15_mini::decode_hex_utf8(line.substr(4u), text, terr)) {
                                std::cout << "@@ERR {\"line\":" << stdin_line_no << ",\"error\":" << json_string(terr) << "}\n" << std::flush;
                                continue;
                            }
                            std::vector<llama_token> ids(text.size() + 16u);
                            int32_t n_ids = llama_tokenize(vocab_ptr, text.data(), static_cast<int32_t>(text.size()), ids.data(),
                                                           static_cast<int32_t>(ids.size()), /*add_special=*/false, /*parse_special=*/true);
                            if (n_ids < 0) {
                                std::cout << "@@ERR {\"line\":" << stdin_line_no << ",\"error\":\"tok: tokenizer failed\"}\n" << std::flush;
                                continue;
                            }
                            std::cout << "@@IDS [";
                            for (int32_t i = 0; i < n_ids; i++) {
                                if (i) std::cout << ',';
                                std::cout << ids[static_cast<size_t>(i)];
                            }
                            std::cout << "]\n" << std::flush;
                            continue;
                        }
                        x15_mini::AskQuestionSpec spec;
                        std::string lerr;
                        if (x15_mini::accept_ask_stdin_line(line, stdin_lim, stdin_seen, spec, lerr)) {
                            stdin_rows += line;
                            stdin_rows += '\n';
                            ask_questions.push_back(std::move(spec));
                            return true;
                        }
                        std::cout << "@@ERR {\"line\":" << stdin_line_no << ",\"error\":" << json_string(lerr) << "}\n" << std::flush;
                    }
                    return false;
                };

                for (size_t qi = 0u; args.ask_stdin || qi < ask_questions.size(); qi++) {
                    // State goes back to the post-prefill baseline (for question 2+, or before question 0 if probe ran)
                    x15_mini::AskRestoreOutcome res_out;
                    const bool need_restore = (qi > 0u) || did_probe_before_ask;
                    if (args.ask_stdin) {
                        // Before the next question is read, so that the person who asks never waits for it.
                        if (need_restore) restore_to_baseline(qi, "number " + std::to_string(qi + 1u), false, res_out);
                        if (global_time_over("(not asked yet)")) return kExitTimeout;
                        if (!read_stdin_question()) break;  // the last answer has been cleaned up and checked already
                    }
                    const auto & q = ask_questions[qi];
                    if (global_time_over(q.id)) return kExitTimeout;

                    if (need_restore && !args.ask_stdin) {
                        restore_to_baseline(qi, q.id, qi + 1u == ask_questions.size(), res_out);
                    }

                    const double t_q0 = qpc_now_seconds();
                    x15_mini::AskQuestionResult qr;
                    qr.id = q.id;
                    qr.mode = q.is_generation() ? "gen" : "score";
                    qr.search = x15_mini::pool_search_mode_name(q.effective_search);
                    qr.search_spec = q.search_spec;
                    qr.n_prompt = q.prompt_tokens.size();
                    qr.n_answer = q.answer_tokens.size();
                    qr.max_new = q.max_new;
                    qr.seed = q.seed;
                    qr.temperature = q.temperature;
                    qr.top_p = q.top_p;
                    qr.pos_gap = q.pos_gap;
                    qr.pos_squeeze = q.pos_squeeze;
                    qr.preload_pages_requested = static_cast<uint64_t>(q.preload_pages.size());
                    qr.restored_slots = res_out.restored_slots;
                    qr.restore_seconds = res_out.restore_seconds;
                    qr.restore_checked = res_out.restore_checked;
                    qr.residency_layers = n_layers_u32;
                    qr.residency_slots = args.pool_pages;

                    const bool q_is_light = (args.audit_mode == x15_mini::PoolAuditMode::kLight);
                    const bool q_use_text = x15_mini::pool_search_uses_text(q.effective_search);
                    const bool q_use_attn = x15_mini::pool_search_uses_attn(q.effective_search);
                    q_scratch.reset(n_layers_u32, args.attn_m);
                    tat_text_index::PageMask q_text_banned;
                    const tat_text_index::PageMask * q_text_banned_ptr = &text_banned;

                    std::vector<uint16_t> q_loads_u16;
                    q_loads_u16.reserve(q.max_decode_tokens());
                    std::vector<float> q_ms_f32;
                    q_ms_f32.reserve(q.max_decode_tokens() * 5u);
                    AtomicStreamFileWriter q_res_writer;
                    const std::string q_res_rel = "ask" TAT_SEP + q.id + ".residency.u16";
                    if (args.dump_residency) {
                        q_res_writer.open(args.out_dir + TAT_SEP + q_res_rel);
                    }

                    // Step 0b: For `pos_squeeze = 0` questions, reset pool & index to Δ=0 BEFORE preload;
                    // for `pos_squeeze = 1` questions, ensure pool & index match `Pq(prefix)` before preload/search.
                    if (pos_squeeze.enabled) {
                        const int64_t q_pq0 = x15_mini::PosSqueeze::quantize_pos(static_cast<int64_t>(args.prefix));
                        if (pos_squeeze.cur_pq != q_pq0 || pos_squeeze.active != q.pos_squeeze) {
                            const double t_rf0 = qpc_now_seconds();
                            if (!pos_squeeze.refresh_gpu(
                                    q_pq0, q.pos_squeeze,
                                    cb_state.tensors, pool_shelf, pool_rt.residency, pool_rt.is_graduated,
                                    [&]() { llama_synchronize(ctx); },
                                    [&](size_t fidx) { pool_rt.mark_slot_dirty(fidx); },
                                    []() -> double { return qpc_now_seconds(); },
                                    err, copy_writer_guard.writer.get())) {
                                throw std::runtime_error(
                                    "Stage 4 question '" + q.id + "' pre-preload pos_squeeze refresh failed: " + err);
                            }
                            qr.copy_seconds += (std::max)(0.0, qpc_now_seconds() - t_rf0);
                        }
                        if (q_use_attn) {
                            const double t_is0 = qpc_now_seconds();
                            if (!pos_squeeze.sync_index_and_turns(
                                    fast_search, cur_far,
                                    []() -> double { return qpc_now_seconds(); }, err)) {
                                throw std::runtime_error(
                                    "Stage 4 question '" + q.id + "' pre-preload index sync failed: " + err);
                            }
                            qr.search_seconds += (std::max)(0.0, qpc_now_seconds() - t_is0);
                        }
                    }

                    // Step 1: Preload `pages` (pinned for this question; skip recent-window pages)
                    if (!q.preload_pages.empty()) {
                        const double t_pl0 = qpc_now_seconds();
                        double pl_audit_s = 0.0;
                        std::vector<int> far_preload;
                        far_preload.reserve(q.preload_pages.size());
                        for (uint32_t pid : q.preload_pages) {
                            if (pid >= cur_far) {
                                qr.preload_recent_skipped++;
                            } else {
                                far_preload.push_back(static_cast<int>(pid));
                            }
                        }
                        if (!far_preload.empty()) {
                            if (!pool_rt.planner.begin_step(++pool_rt.step_id, err)) {
                                throw std::runtime_error(
                                    "Stage 4 question '" + q.id + "' preload begin_step failed: " + err);
                            }
                            std::vector<pool::Load> pl_loads;
                            if (!pool_rt.planner.insert_all(
                                    far_preload.data(), static_cast<int>(far_preload.size()),
                                    /*pin=*/true, pl_loads, err)) {
                                throw std::runtime_error(
                                    "Stage 4 question '" + q.id + "' preload insert_all failed: " + err);
                            }
                            if (!pl_loads.empty()) {
                                ensure_copy_writer_init();
                                const double t_cp0 = qpc_now_seconds();
                                llama_synchronize(ctx);
                                const bool verify_dirty_pl =
                                    (args.audit_mode == x15_mini::PoolAuditMode::kFull);
                                if (!pool_rt.apply_pool_loads(
                                        cb_state.tensors, pool_shelf, pl_loads, /*is_prefill=*/false,
                                        /*cur_pos=*/-1, /*attn_src_pos=*/-1, verify_dirty_pl,
                                        /*allow_fault=*/false, "",
                                        []() -> double { return qpc_now_seconds(); }, pl_audit_s, err,
                                        nullptr, copy_writer_guard.writer.get(), pos_squeeze_ptr)) {
                                    throw std::runtime_error(
                                        "Stage 4 question '" + q.id + "' preload copy failed: " + err);
                                }
                                const double cp_wall = (std::max)(0.0, qpc_now_seconds() - t_cp0);
                                qr.audit_seconds += pl_audit_s;
                                qr.copy_seconds += (std::max)(0.0, cp_wall - pl_audit_s);
                                qr.preload_loads = static_cast<uint64_t>(pl_loads.size());
                            }
                            // protect preloaded pages in independent victim guard AND
                            // exclude them from BOTH attention search and question-local text search
                            // (cleanly restored to baseline after this question).
                            x15_mini::apply_ask_preload_search_exclusions(
                                far_preload, pool_rt, prep_text ? &text_banned : nullptr, q_text_banned);
                            if (prep_text) {
                                q_text_banned_ptr = &q_text_banned;
                            }
                        }
                        qr.preload_seconds = (std::max)(0.0, (qpc_now_seconds() - t_pl0) - pl_audit_s);
                    }

                    bool q_timed_out = false;
                    std::string q_timeout_reason;

                    auto run_one_q_step = [&](
                        size_t row_idx,
                        llama_token tid,
                        bool is_last_known,
                        x15_mini::PoolSingleStepResult & sres_out,
                        std::vector<float> * logits_copy_out,
                        std::string & serr
                    ) -> bool {
                        if (x15_mini::check_ask_timeout(
                                qpc_now_seconds(), t_q0, args.ask_limit_s,
                                args.has_time_limit, t_prog0, args.time_limit_s,
                                "question '" + q.id + "' row=" + std::to_string(row_idx),
                                q_timeout_reason)) {
                            q_timed_out = true;
                            serr = q_timeout_reason;
                            return false;
                        }
                        if (!x15_mini::execute_pool_single_token_step(
                                row_idx, static_cast<int32_t>(args.prefix + row_idx),
                                static_cast<int32_t>(args.prefix + q.pos_gap + row_idx), tid, is_last_known,
                                args.window_pages, args.audit_mode,
                                q_use_text, q_use_attn, q_use_attn,
                                args.text_m, args.text_lo, args.attn_m,
                                is_pool_fault, args.fault,
                                args.dump_residency, /*do_q_dump=*/false,
                                check_mask_next_batch,
                                pool_rt, cb_state.tensors, pool_shelf,
                                q_use_text ? &text_idx : nullptr,
                                q_use_text ? q_text_banned_ptr : nullptr,
                                q_use_attn ? &fast_search : nullptr,
                                q_use_attn ? &pool_q_cap : nullptr,
                                q_scratch,
                                [&]() { llama_synchronize(ctx); },
                                []() -> double { return qpc_now_seconds(); },
                                [&]() -> double { return cb_state.s3_q_read_seconds; },
                                [&]() -> double { return cb_state.s3_mask_audit_seconds; },
                                decode_one_pool_token,
                                [&](const std::vector<uint16_t> & row_u16) {
                                    q_res_writer.write(row_u16.data(), row_u16.size() * sizeof(uint16_t));
                                },
                                [](const x15_mini::PoolQCaptureState &) {},
                                sres_out, serr, /*run_per_step_kv_spot=*/!q_is_light,
                                copy_writer_guard.writer.get(), pos_squeeze_ptr, q.pos_squeeze)) {
                            return false;
                        }

                        if (logits_copy_out != nullptr) {
                            const double t_lg0 = qpc_now_seconds();
                            const float * lp = llama_get_logits_ith(ctx, 0);
                            if (!lp) {
                                serr = "Stage 4 logits unavailable at row=" + std::to_string(row_idx);
                                return false;
                            }
                            logits_copy_out->assign(lp, lp + vocab);
                            const double lg_s = (std::max)(0.0, qpc_now_seconds() - t_lg0);
                            sres_out.compute_seconds += lg_s;
                            sres_out.total_seconds += lg_s;
                        }

                        qr.search_seconds += sres_out.search_seconds;
                        qr.copy_seconds += sres_out.copy_seconds;
                        qr.compute_seconds += sres_out.compute_seconds;
                        qr.q_read_seconds += sres_out.q_read_seconds;
                        qr.audit_seconds += sres_out.audit_seconds;
                        if (sres_out.total_loads_count >
                            static_cast<uint32_t>((std::numeric_limits<uint16_t>::max)())) {
                            serr = "Stage 4 loads count overflows uint16_t";
                            return false;
                        }
                        q_loads_u16.push_back(static_cast<uint16_t>(sres_out.total_loads_count));
                        float ms_row[5] = {};
                        sres_out.pack_ms_row_f32(ms_row);
                        q_ms_f32.insert(q_ms_f32.end(), ms_row, ms_row + 5);
                        s3_step_wait_ms.push_back(sres_out.shelf_fetch_wait_seconds * 1000.0);
                        return true;
                    };

                    // Step 2 & 3:
                    //   - When `--ask-batch-nosearch 1` and effective search is `none`, batch prompt
                    //     (and `answer_tokens[0..A-2]` in scoring mode) in `--batch` slices.
                    //   - Otherwise (including `--ask-batch-nosearch 0`), run exact 1-token steps.
                    const size_t M = q.prompt_tokens.size();
                    const bool use_batch_nosearch =
                        x15_mini::should_batch_ask_question(args.ask_batch_nosearch, q.effective_search);
                    std::vector<float> cur_logits;
                    x15_mini::PoolSingleStepResult last_prompt_res;
                    std::vector<uint16_t> q_res_row_buf;
                    const bool q_use_mtp = (args.mtp_draft > 0) && q.is_generation();
                    if (q_use_mtp) {
                        qr.has_mtp = true;
                        if (!mtp_head.begin_question(err)) {
                            throw std::runtime_error("Stage 4 question '" + q.id + "' " + err);
                        }
                    }

                    if (use_batch_nosearch && !q.is_generation()) {
                        // batched scoring mode (`search=none`)
                        const size_t A = q.answer_tokens.size();
                        const size_t N_dec = M + A - 1u;
                        std::vector<llama_token> score_toks;
                        score_toks.reserve(N_dec);
                        for (int32_t t : q.prompt_tokens) score_toks.push_back(static_cast<llama_token>(t));
                        for (size_t a = 0u; a + 1u < A; a++) {
                            score_toks.push_back(static_cast<llama_token>(q.answer_tokens[a]));
                        }
                        std::vector<x15_mini::AskBatchSlice> slices;
                        if (!x15_mini::plan_ask_nosearch_batches(
                                N_dec, static_cast<size_t>(args.batch), M - 1u, slices, err)) {
                            throw std::runtime_error(
                                "Stage 4 question '" + q.id + "' batch plan failed: " + err);
                        }

                        qr.has_answer_scores = true;
                        qr.all_rank1 = true;
                        qr.answer_nll.reserve(A);
                        qr.answer_top1.reserve(A);

                        for (size_t si = 0u; si < slices.size(); si++) {
                            const auto & sl = slices[si];
                            if (x15_mini::check_ask_timeout(
                                    qpc_now_seconds(), t_q0, args.ask_limit_s,
                                    args.has_time_limit, t_prog0, args.time_limit_s,
                                    "question '" + q.id + "' batch_off=" + std::to_string(sl.offset),
                                    q_timeout_reason)) {
                                q_timed_out = true;
                                break;
                            }
                            const size_t n = sl.count;
                            const uint64_t pos0_logical = args.prefix + static_cast<uint64_t>(sl.offset);
                            const uint64_t pos0_model = args.prefix + q.pos_gap + static_cast<uint64_t>(sl.offset);

                            if (pos_squeeze.enabled) {
                                const int64_t sl_pq = x15_mini::PosSqueeze::quantize_pos(static_cast<int64_t>(pos0_logical));
                                if (sl_pq != pos_squeeze.cur_pq || pos_squeeze.active != q.pos_squeeze) {
                                    const double t_rf0 = qpc_now_seconds();
                                    if (!pos_squeeze.refresh_gpu(
                                            sl_pq, q.pos_squeeze,
                                            cb_state.tensors, pool_shelf, pool_rt.residency, pool_rt.is_graduated,
                                            [&]() { llama_synchronize(ctx); },
                                            [&](size_t fidx) { pool_rt.mark_slot_dirty(fidx); },
                                            []() -> double { return qpc_now_seconds(); },
                                            err, copy_writer_guard.writer.get())) {
                                        throw std::runtime_error(
                                            "Stage 4 question '" + q.id + "' batched score pos_squeeze refresh failed: " + err);
                                    }
                                    qr.copy_seconds += (std::max)(0.0, qpc_now_seconds() - t_rf0);
                                }
                            }
                            // After the refresh, so that the refresh cannot repair the injected fault
                            if (si == 0u && is_pool_fault) {
                                llama_synchronize(ctx);
                                if (!pool_rt.inject_fallback_fault_if_needed(
                                        cb_state.tensors, pool_shelf, args.fault,
                                        static_cast<int64_t>(pos0_logical), err, pos_squeeze_ptr)) {
                                    throw std::runtime_error(err);
                                }
                            }

                            const uint32_t mask_full_slots = x15_mini::compute_mask_full_pool_slots(
                                pool_rt.active_pool_slots, static_cast<int32_t>(pos0_logical), kPageTokensStd);
                            {
                                const double t_au0 = qpc_now_seconds();
                                for (size_t r = 0u; r < n; r++) {
                                    if (!pool_rt.register_live_initial_page_if_needed(
                                            static_cast<int32_t>(pos0_logical + r), kPageTokensStd, err)) {
                                        throw std::runtime_error(err);
                                    }
                                    if (args.dump_residency) {
                                        if (!pool_rt.pack_residency_row_u16(q_res_row_buf, err)) {
                                            throw std::runtime_error(err);
                                        }
                                        q_res_writer.write(
                                            q_res_row_buf.data(), q_res_row_buf.size() * sizeof(uint16_t));
                                    }
                                }
                                if (!pool_rt.verify_step_causality(
                                        static_cast<int64_t>(pos0_logical), args.window_pages, kPageTokensStd,
                                        nullptr, 0u, err)) {
                                    throw std::runtime_error(err);
                                }
                                if (!q_is_light) {
                                    bool do_spot_check = false;
                                    bool drain_dirty = false;
                                    x15_mini::compute_step_kv_spot_audit(
                                        args.audit_mode, static_cast<uint64_t>(sl.offset), static_cast<uint64_t>(si),
                                        sl.is_last, pool_rt.fault_state.injected, do_spot_check, drain_dirty);
                                    if (do_spot_check) {
                                        llama_synchronize(ctx);
                                        if (!pool_rt.run_kv_spot_check_round(
                                                cb_state.tensors, pool_shelf, static_cast<uint64_t>(si),
                                                32u, drain_dirty, err)) {
                                            throw std::runtime_error(err);
                                        }
                                    }
                                }
                                qr.audit_seconds += (qpc_now_seconds() - t_au0);
                            }

                            const bool do_mask_audit = x15_mini::should_audit_ask_batch_mask(
                                args.audit_mode, qi, ask_questions.size(), si, sl.is_last, check_mask_next_batch);
                            std::vector<llama_token> btok(n);
                            std::vector<int32_t> bpos(n);
                            std::vector<int8_t> blog(n, 0);
                            for (size_t j = 0u; j < n; j++) {
                                btok[j] = score_toks[sl.offset + j];
                                bpos[j] = static_cast<int32_t>(pos0_model + j);
                                if (j >= sl.logits_start_in_slice) {
                                    blog[j] = 1;
                                }
                            }
                            const double ma_before = cb_state.s3_mask_audit_seconds;
                            const double t_dec0 = qpc_now_seconds();
                            if (!decode_stage3_pool_batch(
                                    ctx, btok, bpos, blog, mask_full_slots, do_mask_audit,
                                    /*q_cap=*/nullptr, tracker, cb_state, err,
                                    static_cast<int32_t>(pos0_logical + n - 1u))) {
                                throw std::runtime_error(
                                    "Stage 4 question '" + q.id + "' batched score decode failed: " + err);
                            }
                            const double dec_wall = (std::max)(0.0, qpc_now_seconds() - t_dec0);
                            const double ma_delta = (std::max)(0.0, cb_state.s3_mask_audit_seconds - ma_before);
                            const double slice_compute_s = (std::max)(0.0, dec_wall - ma_delta);
                            qr.audit_seconds += ma_delta;
                            qr.compute_seconds += slice_compute_s;
                            check_mask_next_batch = false;

                            const float per_tok_ms =
                                static_cast<float>((slice_compute_s * 1000.0) / static_cast<double>(n));
                            const float ms_row[5] = {per_tok_ms, 0.0f, 0.0f, per_tok_ms, 0.0f};
                            for (size_t j = 0u; j < n; j++) {
                                q_loads_u16.push_back(static_cast<uint16_t>(0));
                                q_ms_f32.insert(q_ms_f32.end(), ms_row, ms_row + 5);
                            }
                            s3_step_wait_ms.insert(s3_step_wait_ms.end(), n, 0.0);

                            for (size_t j = sl.logits_start_in_slice; j < n; j++) {
                                const size_t a = (sl.offset + j) - (M - 1u);
                                const double t_sc0 = qpc_now_seconds();
                                const float * lp = llama_get_logits_ith(ctx, static_cast<int32_t>(j));
                                if (!lp) {
                                    throw std::runtime_error(
                                        "Stage 4 question '" + q.id + "' batched logits unavailable at a=" +
                                        std::to_string(a));
                                }
                                double nll_a = 0.0, ent_a = 0.0, mrg_a = 0.0;
                                int t1_a = 0, argmax_a = -1;
                                if (!compute_token_nll_from_logits(
                                        lp, vocab, static_cast<llama_token>(q.answer_tokens[a]),
                                        nll_a, ent_a, t1_a, mrg_a, err, &argmax_a)) {
                                    throw std::runtime_error(
                                        "Stage 4 question '" + q.id + "' batched answer scoring failed at a=" +
                                        std::to_string(a) + ": " + err);
                                }
                                const double t_sc1 = qpc_now_seconds();
                                qr.sample_seconds += (t_sc1 - t_sc0);
                                if (a == 0u) {
                                    qr.first_word_seconds = (std::max)(0.0, (t_sc1 - t_q0) - qr.audit_seconds);
                                }
                                qr.answer_nll.push_back(nll_a);
                                qr.answer_top1.push_back(t1_a);
                                if (t1_a != 1) qr.all_rank1 = false;
                            }
                        }
                        if (q_timed_out) {
                            ask_rep.status = "timeout";
                            ask_rep.timed_out = true;
                            ask_rep.timeout_reason = q_timeout_reason;
                            report.status = "timeout";
                            report.error = q_timeout_reason;
                            finalize_ask_json();
                            write_final_mini_json_if_created();
                            return kExitTimeout;
                        }
                        if (qr.answer_nll.size() != A) {
                            throw std::runtime_error(
                                "Stage 4 question '" + q.id + "' batched answer_nll count mismatch");
                        }
                        qr.answer_mean_nll =
                            std::accumulate(qr.answer_nll.begin(), qr.answer_nll.end(), 0.0) /
                            static_cast<double>(A);
                        qr.answer_nll_sha256 =
                            sha256_bytes(qr.answer_nll.data(), qr.answer_nll.size() * sizeof(double));
                        qr.total_seconds = (std::max)(0.0, (qpc_now_seconds() - t_q0) - qr.audit_seconds);
                        qr.words_per_second = (qr.total_seconds > 0.0)
                            ? (static_cast<double>(M + A) / qr.total_seconds)
                            : 0.0;
                    } else {
                        if (use_batch_nosearch) {
                            // batched prompt for generation mode (`search=none`),
                            // followed by standard 1-token autoregressive generation below.
                            std::vector<x15_mini::AskBatchSlice> slices;
                            if (!x15_mini::plan_ask_nosearch_batches(
                                    M, static_cast<size_t>(args.batch), M - 1u, slices, err)) {
                                throw std::runtime_error(
                                    "Stage 4 question '" + q.id + "' gen prompt batch plan failed: " + err);
                            }
                            for (size_t si = 0u; si < slices.size(); si++) {
                                const auto & sl = slices[si];
                                if (x15_mini::check_ask_timeout(
                                        qpc_now_seconds(), t_q0, args.ask_limit_s,
                                        args.has_time_limit, t_prog0, args.time_limit_s,
                                        "question '" + q.id + "' prompt_batch_off=" + std::to_string(sl.offset),
                                        q_timeout_reason)) {
                                    q_timed_out = true;
                                    break;
                                }
                                const size_t n = sl.count;
                                const uint64_t pos0_logical = args.prefix + static_cast<uint64_t>(sl.offset);
                                const uint64_t pos0_model = args.prefix + q.pos_gap + static_cast<uint64_t>(sl.offset);

                                if (pos_squeeze.enabled) {
                                    const int64_t sl_pq = x15_mini::PosSqueeze::quantize_pos(static_cast<int64_t>(pos0_logical));
                                    if (sl_pq != pos_squeeze.cur_pq || pos_squeeze.active != q.pos_squeeze) {
                                        const double t_rf0 = qpc_now_seconds();
                                        if (!pos_squeeze.refresh_gpu(
                                                sl_pq, q.pos_squeeze,
                                                cb_state.tensors, pool_shelf, pool_rt.residency, pool_rt.is_graduated,
                                                [&]() { llama_synchronize(ctx); },
                                                [&](size_t fidx) { pool_rt.mark_slot_dirty(fidx); },
                                                []() -> double { return qpc_now_seconds(); },
                                                err, copy_writer_guard.writer.get())) {
                                            throw std::runtime_error(
                                                "Stage 4 question '" + q.id + "' batched prompt pos_squeeze refresh failed: " + err);
                                        }
                                        qr.copy_seconds += (std::max)(0.0, qpc_now_seconds() - t_rf0);
                                    }
                                }
                                // After the refresh, so that the refresh cannot repair the injected fault
                                if (si == 0u && is_pool_fault) {
                                    llama_synchronize(ctx);
                                    if (!pool_rt.inject_fallback_fault_if_needed(
                                            cb_state.tensors, pool_shelf, args.fault,
                                            static_cast<int64_t>(pos0_logical), err, pos_squeeze_ptr)) {
                                        throw std::runtime_error(err);
                                    }
                                }

                                const uint32_t mask_full_slots = x15_mini::compute_mask_full_pool_slots(
                                    pool_rt.active_pool_slots, static_cast<int32_t>(pos0_logical), kPageTokensStd);
                                {
                                    const double t_au0 = qpc_now_seconds();
                                    for (size_t r = 0u; r < n; r++) {
                                        if (!pool_rt.register_live_initial_page_if_needed(
                                                static_cast<int32_t>(pos0_logical + r), kPageTokensStd, err)) {
                                            throw std::runtime_error(err);
                                        }
                                        if (args.dump_residency) {
                                            if (!pool_rt.pack_residency_row_u16(q_res_row_buf, err)) {
                                                throw std::runtime_error(err);
                                            }
                                            q_res_writer.write(
                                                q_res_row_buf.data(), q_res_row_buf.size() * sizeof(uint16_t));
                                        }
                                    }
                                    if (!pool_rt.verify_step_causality(
                                            static_cast<int64_t>(pos0_logical), args.window_pages, kPageTokensStd,
                                            nullptr, 0u, err)) {
                                        throw std::runtime_error(err);
                                    }
                                    if (!q_is_light) {
                                        bool do_spot_check = false;
                                        bool drain_dirty = false;
                                        x15_mini::compute_step_kv_spot_audit(
                                            args.audit_mode, static_cast<uint64_t>(sl.offset), static_cast<uint64_t>(si),
                                            false, pool_rt.fault_state.injected, do_spot_check, drain_dirty);
                                        if (do_spot_check) {
                                            llama_synchronize(ctx);
                                            if (!pool_rt.run_kv_spot_check_round(
                                                    cb_state.tensors, pool_shelf, static_cast<uint64_t>(si),
                                                    32u, drain_dirty, err)) {
                                                throw std::runtime_error(err);
                                            }
                                        }
                                    }
                                    qr.audit_seconds += (qpc_now_seconds() - t_au0);
                                }

                                const bool do_mask_audit = x15_mini::should_audit_ask_batch_mask(
                                    args.audit_mode, qi, ask_questions.size(), si, false, check_mask_next_batch);
                                std::vector<llama_token> btok(n);
                                std::vector<int32_t> bpos(n);
                                std::vector<int8_t> blog(n, 0);
                                for (size_t j = 0u; j < n; j++) {
                                    btok[j] = static_cast<llama_token>(q.prompt_tokens[sl.offset + j]);
                                    bpos[j] = static_cast<int32_t>(pos0_model + j);
                                    if (j >= sl.logits_start_in_slice) {
                                        blog[j] = 1;
                                    }
                                }
                                const double ma_before = cb_state.s3_mask_audit_seconds;
                                const double t_dec0 = qpc_now_seconds();
                                if (!decode_stage3_pool_batch(
                                        ctx, btok, bpos, blog, mask_full_slots, do_mask_audit,
                                        /*q_cap=*/nullptr, tracker, cb_state, err,
                                        static_cast<int32_t>(pos0_logical + n - 1u))) {
                                    throw std::runtime_error(
                                        "Stage 4 question '" + q.id + "' batched prompt decode failed: " + err);
                                }
                                const double dec_wall = (std::max)(0.0, qpc_now_seconds() - t_dec0);
                                const double ma_delta = (std::max)(0.0, cb_state.s3_mask_audit_seconds - ma_before);
                                double slice_compute_s = (std::max)(0.0, dec_wall - ma_delta);
                                qr.audit_seconds += ma_delta;
                                check_mask_next_batch = false;
                                if (q_use_mtp) {
                                    const double t_mh0 = qpc_now_seconds();
                                    if (!mtp_head.observe_prompt(btok.data(), n, err)) {
                                        throw std::runtime_error("Stage 4 question '" + q.id + "' " + err);
                                    }
                                    const double mh_s = (std::max)(0.0, qpc_now_seconds() - t_mh0);
                                    qr.mtp_head_seconds += mh_s;
                                    slice_compute_s += mh_s;
                                }

                                if (sl.is_last) {
                                    const double t_lg0 = qpc_now_seconds();
                                    const float * lp = llama_get_logits_ith(ctx, static_cast<int32_t>(n - 1u));
                                    if (!lp) {
                                        throw std::runtime_error(
                                            "Stage 4 question '" + q.id + "' batched prompt last logits unavailable");
                                    }
                                    cur_logits.assign(lp, lp + vocab);
                                    slice_compute_s += (std::max)(0.0, qpc_now_seconds() - t_lg0);
                                    const double t_rfm0 = qpc_now_seconds();
                                    last_prompt_res = x15_mini::PoolSingleStepResult{};
                                    last_prompt_res.resident_far_pages_mean =
                                        x15_mini::compute_resident_far_pages_mean(pool_rt, kSinkPages);
                                    qr.audit_seconds += (std::max)(0.0, qpc_now_seconds() - t_rfm0);
                                }

                                qr.compute_seconds += slice_compute_s;
                                const float per_tok_ms =
                                    static_cast<float>((slice_compute_s * 1000.0) / static_cast<double>(n));
                                const float ms_row[5] = {per_tok_ms, 0.0f, 0.0f, per_tok_ms, 0.0f};
                                for (size_t j = 0u; j < n; j++) {
                                    q_loads_u16.push_back(static_cast<uint16_t>(0));
                                    q_ms_f32.insert(q_ms_f32.end(), ms_row, ms_row + 5);
                                }
                                s3_step_wait_ms.insert(s3_step_wait_ms.end(), n, 0.0);
                            }
                        } else {
                            // Step 2: Decode `prompt_tokens` 1 token at a time
                            for (size_t m = 0u; m < M; m++) {
                                const bool want_logits = (m + 1u == M);
                                const bool is_last_known =
                                    (!q.is_generation() && q.answer_tokens.size() == 1u && m + 1u == M);
                                if (!run_one_q_step(
                                        m, static_cast<llama_token>(q.prompt_tokens[m]), is_last_known,
                                        last_prompt_res, want_logits ? &cur_logits : nullptr, err)) {
                                    if (q_timed_out) break;
                                    throw std::runtime_error(
                                        "Stage 4 question '" + q.id + "' prompt failed: " + err);
                                }
                            }
                        }
                        if (q_timed_out) {
                            ask_rep.status = "timeout";
                            ask_rep.timed_out = true;
                            ask_rep.timeout_reason = q_timeout_reason;
                            report.status = "timeout";
                            report.error = q_timeout_reason;
                            finalize_ask_json();
                            write_final_mini_json_if_created();
                            return kExitTimeout;
                        }

                        // Step 3: Score `answer_tokens` OR autoregressively generate via `gen_loop.hpp`
                        if (!q.is_generation()) {
                            const size_t A = q.answer_tokens.size();
                            qr.has_answer_scores = true;
                            qr.all_rank1 = true;
                            qr.answer_nll.reserve(A);
                            qr.answer_top1.reserve(A);

                            for (size_t a = 0u; a < A; a++) {
                                const double t_sc0 = qpc_now_seconds();
                                double nll_a = 0.0, ent_a = 0.0, mrg_a = 0.0;
                                int t1_a = 0, argmax_a = -1;
                                if (!compute_token_nll_from_logits(
                                        cur_logits.data(), vocab, static_cast<llama_token>(q.answer_tokens[a]),
                                        nll_a, ent_a, t1_a, mrg_a, err, &argmax_a)) {
                                    throw std::runtime_error(
                                        "Stage 4 question '" + q.id + "' answer scoring failed at a=" +
                                        std::to_string(a) + ": " + err);
                                }
                                const double t_sc1 = qpc_now_seconds();
                                qr.sample_seconds += (t_sc1 - t_sc0);
                                if (a == 0u) {
                                    qr.first_word_seconds = (std::max)(0.0, (t_sc1 - t_q0) - qr.audit_seconds);
                                }
                                qr.answer_nll.push_back(nll_a);
                                qr.answer_top1.push_back(t1_a);
                                if (t1_a != 1) qr.all_rank1 = false;

                                if (a + 1u < A) {
                                    const size_t row_idx = M + a;
                                    const bool is_last_known = (a + 2u == A);
                                    x15_mini::PoolSingleStepResult ans_res;
                                    if (!run_one_q_step(
                                            row_idx, static_cast<llama_token>(q.answer_tokens[a]),
                                            is_last_known, ans_res, &cur_logits, err)) {
                                        if (q_timed_out) break;
                                        throw std::runtime_error(
                                            "Stage 4 question '" + q.id + "' answer decode failed: " + err);
                                    }
                                }
                            }
                            if (q_timed_out) {
                                ask_rep.status = "timeout";
                                ask_rep.timed_out = true;
                                ask_rep.timeout_reason = q_timeout_reason;
                                report.status = "timeout";
                                report.error = q_timeout_reason;
                                finalize_ask_json();
                                write_final_mini_json_if_created();
                                return kExitTimeout;
                            }
                            qr.answer_mean_nll =
                                std::accumulate(qr.answer_nll.begin(), qr.answer_nll.end(), 0.0) /
                                static_cast<double>(A);
                            qr.answer_nll_sha256 =
                                sha256_bytes(qr.answer_nll.data(), qr.answer_nll.size() * sizeof(double));
                            qr.total_seconds = (std::max)(0.0, (qpc_now_seconds() - t_q0) - qr.audit_seconds);
                            qr.words_per_second = (qr.total_seconds > 0.0)
                                ? (static_cast<double>(M + A) / qr.total_seconds)
                                : 0.0;
                        } else {
                            x13_gen::GenArmConfig gcfg;
                            gcfg.arm_id = q.id;
                            gcfg.max_new = q.max_new;
                            gcfg.temperature = q.temperature;
                            gcfg.top_p = q.top_p;
                            gcfg.top_k = args.ask_top_k;
                            gcfg.min_p = args.ask_min_p;
                            gcfg.presence_penalty = args.ask_presence_penalty;
                                            gcfg.seed = q.seed;
                            gcfg.accept_ratio = q_use_mtp ? args.mtp_accept_ratio : 0.0;
                            if (gcfg.accept_ratio > 0.0) {
                                if (mtp_strict_tok.empty()) {
                                    mtp_strict_tok.assign(static_cast<size_t>(vocab), 0u);
                                    for (int32_t t = 0; t < static_cast<int32_t>(vocab); t++) {
                                        char buf[256];
                                        const int32_t nb = llama_token_to_piece(vocab_ptr, t, buf, static_cast<int32_t>(sizeof(buf)), 0, true);
                                        mtp_strict_tok[static_cast<size_t>(t)] =
                                            (nb < 0 || x15_mtp::has_number(std::string(buf, static_cast<size_t>(nb))) || llama_vocab_is_eog(vocab_ptr, t)) ? 1u : 0u;
                                    }
                                }
                                gcfg.strict_tok = &mtp_strict_tok;
                            }
                            x15_mtp::TextLookup mtp_text;
                            std::vector<int32_t> mtp_hist;
                            if (q_use_mtp && args.mtp_lookup_min > 0u) {
                                std::vector<std::vector<int32_t>> src;
                                int64_t prev_page = -2;
                                for (const uint32_t pg : q.preload_pages) {
                                    if (static_cast<int64_t>(pg) != prev_page + 1) {
                                        src.emplace_back();
                                    }
                                    prev_page = static_cast<int64_t>(pg);
                                    const size_t b0 = static_cast<size_t>(pg) * kPageTokensStd;
                                    if (b0 + kPageTokensStd <= tok.size()) {
                                        src.back().insert(src.back().end(), tok.begin() + static_cast<std::ptrdiff_t>(b0),
                                                          tok.begin() + static_cast<std::ptrdiff_t>(b0 + kPageTokensStd));
                                    }
                                }
                                mtp_text.begin(std::move(src));
                                mtp_hist.assign(q.prompt_tokens.begin(), q.prompt_tokens.end());
                            }
                            uint64_t mtp_text_rounds = 0u, mtp_text_drafted = 0u, mtp_text_accepted = 0u;
                            size_t mtp_text_open = 0u;
                            std::ofstream mtp_trace;
                            double mtp_clock[6] = {};
                            if (q_use_mtp && args.mtp_trace) {
                                std::filesystem::create_directories(args.out_dir + TAT_SEP "ask");
                                mtp_trace.open(args.out_dir + TAT_SEP "ask" TAT_SEP + q.id + ".mtp.tsv", std::ios::binary);
                                if (!mtp_trace) {
                                    throw std::runtime_error("cannot create the draft trace of question '" + q.id + "'");
                                }
                            }

                            x13_gen::SingleStepStats prompt_last_stats;
                            prompt_last_stats.text_loaded = last_prompt_res.text_loads_count;
                            prompt_last_stats.attn_loaded = last_prompt_res.attn_loads_count;
                            prompt_last_stats.visible_far_pages = last_prompt_res.resident_far_pages_mean;

                            const double prompt_audit_s = qr.audit_seconds;
                            bool saw_first_word = false;
                            double first_word_s = 0.0;
                            double decode_cb_wall_acc = 0.0;
                            std::vector<double> gen_step_audit_s;
                            gen_step_audit_s.reserve(q.max_new);
                            x13_gen::GenArmOutput gout;
                            std::vector<std::vector<uint32_t>> unused_gtext;
                            size_t gen_decoded_rows = 0u;

                            x15_mini::Utf8Stream q_text_stream;
                            // `--mtp-draft N`: one computation holds [fed token, drafted words...]. Rows of
                            // drafts wait in `mtp_rows`; those the loop does not feed are undone before the next one.
                            x15_mtp::RowStore mtp_rows;
                            double mtp_far_pages = last_prompt_res.resident_far_pages_mean;
                            auto mtp_close_round = [&](std::string & merr) -> bool {
                                if (!mtp_rows.is_open()) {
                                    return true;
                                }
                                const size_t n_drop = mtp_rows.waiting();
                                if (n_drop > 0u) {
                                    const llama_pos p0 =
                                        static_cast<llama_pos>(args.prefix + q.pos_gap + q_loads_u16.size());
                                    uint32_t removed = 0u;
                                    if (args.fault != "mtp-skip-undo" && !llama_memory_seq_rm(mem, 0, p0, -1)) {
                                        merr = "MTP_UNDO_FAIL: llama_memory_seq_rm refused p0=" + std::to_string(p0);
                                        return false;
                                    }
                                    if (!tracker.apply_seq_rm_tail_after_recurrent_restore(0, p0, removed, merr)) {
                                        return false;
                                    }
                                    const llama_pos pmax = llama_memory_seq_pos_max(mem, 0);
                                    if (static_cast<size_t>(removed) != n_drop || pmax != p0 - 1) {
                                        merr = "MTP_UNDO_FAIL: removed=" + std::to_string(removed) + " of " +
                                               std::to_string(n_drop) + ", last position " + std::to_string(pmax) +
                                               " != " + std::to_string(p0 - 1);
                                        return false;
                                    }
                                }
                                qr.mtp_accepted += static_cast<uint64_t>(mtp_rows.accepted());
                                if (mtp_text_open > 0u) {
                                    mtp_text_accepted += static_cast<uint64_t>(mtp_rows.accepted());
                                    mtp_text_open = 0u;
                                }
                                const bool ok_acc = mtp_head.accept(mtp_rows.accepted(), merr);
                                mtp_rows.close();
                                return ok_acc;
                            };
                            auto mtp_step = [&](
                                size_t step, llama_token fed, std::vector<float> & next_logits,
                                x13_gen::SingleStepStats & next_stats, std::string & derr
                            ) -> bool {
                                float ms_row[5] = {};
                                double audit_s = 0.0;
                                if (args.mtp_lookup_min > 0u) {
                                    mtp_hist.push_back(static_cast<int32_t>(fed));
                                }
                                if (args.mtp_probe || !mtp_rows.take(static_cast<int32_t>(fed), next_logits)) {
                                    const double t_r0 = qpc_now_seconds();
                                    const size_t row0 = M + step;
                                    if (x15_mini::check_ask_timeout(
                                            t_r0, t_q0, args.ask_limit_s, args.has_time_limit, t_prog0, args.time_limit_s,
                                            "question '" + q.id + "' row=" + std::to_string(row0), q_timeout_reason)) {
                                        q_timed_out = true;
                                        derr = q_timeout_reason;
                                        return false;
                                    }
                                    if (row0 != q_loads_u16.size()) {
                                        derr = "MTP_FAIL: row " + std::to_string(row0) + " but " +
                                               std::to_string(q_loads_u16.size()) + " rows are confirmed";
                                        return false;
                                    }
                                    if (!mtp_close_round(derr)) {
                                        return false;
                                    }
                                    const uint64_t pos0_logical = args.prefix + static_cast<uint64_t>(row0);
                                    const uint64_t pos0_model = pos0_logical + q.pos_gap;
                                    std::vector<int32_t> drafts;
                                    const double t_h0 = qpc_now_seconds();
                                    const size_t n_plan = x15_mtp::plan_draft_len(args.mtp_draft, q.max_new - 2u - step, pos0_logical);
                                    if (args.mtp_lookup_min > 0u && n_plan > 0u && mtp_text.find(mtp_hist, args.mtp_lookup_min, n_plan, drafts) > 0u) {
                                        mtp_text_open = drafts.size();
                                        mtp_text_rounds++;
                                        mtp_text_drafted += static_cast<uint64_t>(drafts.size());
                                    } else if (!mtp_head.draft(fed, n_plan, drafts, derr)) {
                                        return false;
                                    }
                                    qr.mtp_head_seconds += (std::max)(0.0, qpc_now_seconds() - t_h0);
                                    const size_t n = 1u + drafts.size();
                                    const double t_k1 = qpc_now_seconds();

                                    double copy_s = 0.0;
                                    if (pos_squeeze.enabled) {
                                        const int64_t pq =
                                            x15_mini::PosSqueeze::quantize_pos(static_cast<int64_t>(pos0_logical));
                                        if (pq != pos_squeeze.cur_pq || pos_squeeze.active != q.pos_squeeze) {
                                            const double t_rf0 = qpc_now_seconds();
                                            if (!pos_squeeze.refresh_gpu(
                                                    pq, q.pos_squeeze,
                                                    cb_state.tensors, pool_shelf, pool_rt.residency, pool_rt.is_graduated,
                                                    [&]() { llama_synchronize(ctx); },
                                                    [&](size_t fidx) { pool_rt.mark_slot_dirty(fidx); },
                                                    []() -> double { return qpc_now_seconds(); },
                                                    derr, copy_writer_guard.writer.get())) {
                                                derr = "pos_squeeze refresh failed: " + derr;
                                                return false;
                                            }
                                            copy_s = (std::max)(0.0, qpc_now_seconds() - t_rf0);
                                        }
                                    }
                                    {
                                        const double t_au0 = qpc_now_seconds();
                                        for (size_t r = 0u; r < n; r++) {
                                            if (!pool_rt.register_live_initial_page_if_needed(
                                                    static_cast<int32_t>(pos0_logical + r), kPageTokensStd, derr)) {
                                                return false;
                                            }
                                        }
                                        if (!pool_rt.verify_step_causality(
                                                static_cast<int64_t>(pos0_logical), args.window_pages, kPageTokensStd,
                                                nullptr, 0u, derr)) {
                                            return false;
                                        }
                                        if (!q_is_light) {
                                            bool do_spot_check = false;
                                            bool drain_dirty = false;
                                            x15_mini::compute_step_kv_spot_audit(
                                                args.audit_mode, static_cast<uint64_t>(row0), qr.mtp_rounds, false,
                                                pool_rt.fault_state.injected, do_spot_check, drain_dirty);
                                            if (do_spot_check) {
                                                llama_synchronize(ctx);
                                                if (!pool_rt.run_kv_spot_check_round(
                                                        cb_state.tensors, pool_shelf, static_cast<uint64_t>(row0),
                                                        32u, drain_dirty, derr)) {
                                                    return false;
                                                }
                                            }
                                        }
                                        audit_s += (std::max)(0.0, qpc_now_seconds() - t_au0);
                                    }

                                    std::vector<llama_token> btok(1u, fed);
                                    btok.insert(btok.end(), drafts.begin(), drafts.end());
                                    std::vector<int32_t> bpos(n);
                                    for (size_t r = 0u; r < n; r++) {
                                        bpos[r] = static_cast<int32_t>(pos0_model + r);
                                    }
                                    const std::vector<int8_t> blog(n, 1);
                                    const double ma_before = cb_state.s3_mask_audit_seconds;
                                    const double t_k2 = qpc_now_seconds();
                                    if (!decode_stage3_pool_batch(
                                            ctx, btok, bpos, blog,
                                            x15_mini::compute_mask_full_pool_slots(
                                                pool_rt.active_pool_slots, static_cast<int32_t>(pos0_logical), kPageTokensStd),
                                            x15_mini::should_audit_ask_batch_mask(
                                                args.audit_mode, qi, ask_questions.size(),
                                                static_cast<size_t>(qr.mtp_rounds), false, check_mask_next_batch),
                                            /*q_cap=*/nullptr, tracker, cb_state, derr,
                                            static_cast<int32_t>(pos0_logical + n - 1u))) {
                                        derr = "decode failed at row=" + std::to_string(row0) + ": " + derr;
                                        return false;
                                    }
                                    check_mask_next_batch = false;
                                    audit_s += (std::max)(0.0, cb_state.s3_mask_audit_seconds - ma_before);

                                    const double t_k3 = qpc_now_seconds();
                                    llama_synchronize(ctx);
                                    const double t_k4 = qpc_now_seconds();
                                    mtp_rows.open(drafts);
                                    for (size_t r = 0u; r < n; r++) {
                                        const float * lp = llama_get_logits_ith(ctx, static_cast<int32_t>(r));
                                        if (!lp) {
                                            derr = "Stage 4 logits unavailable at row=" + std::to_string(row0 + r);
                                            return false;
                                        }
                                        (r == 0u ? next_logits : mtp_rows.row(r - 1u)).assign(lp, lp + vocab);
                                    }
                                    const double t_k5 = qpc_now_seconds();
                                    if (mtp_trace.is_open()) {
                                        // step, fed word, then for each draft: draft / main model's best word / p(draft) / p(best)
                                        mtp_trace << step << "\t" << fed;
                                        for (size_t r = 0u; r < n; r++) {
                                            const std::vector<float> & row = r == 0u ? next_logits : mtp_rows.row(r - 1u);
                                            double mx = 0.0, z = 0.0, s = 0.0;
                                            int32_t best = -1;
                                            int bad = -1;
                                            if (!x13_gen::scan_logits(row.data(), vocab, mx, best, z, s, bad)) {
                                                derr = "MTP_TRACE_FAIL: non-finite logit";
                                                return false;
                                            }
                                            const int32_t d = r < drafts.size() ? drafts[r] : -1;
                                            const double pd = d < 0 ? 0.0 : std::exp(static_cast<double>(row[static_cast<size_t>(d)]) - mx) / z;
                                            mtp_trace << "\t" << d << "/" << best << "/" << pd << "/" << 1.0 / z;
                                        }
                                        mtp_trace << "\n";
                                    }
                                    const double t_h1 = qpc_now_seconds();
                                    if (!mtp_head.after_verify(btok.data(), n, derr)) {
                                        return false;
                                    }
                                    qr.mtp_head_seconds += (std::max)(0.0, qpc_now_seconds() - t_h1);
                                    if (mtp_trace.is_open()) {
                                        const double t_k6 = qpc_now_seconds();
                                        const double dt[6] = {t_k1 - t_h0, t_k2 - t_k1, t_k3 - t_k2, t_k4 - t_k3, t_k5 - t_k4, t_k6 - t_h1};
                                        for (int z = 0; z < 6; z++) {
                                            mtp_clock[z] += dt[z];
                                        }
                                    }
                                    qr.mtp_rounds++;
                                    qr.mtp_drafted += static_cast<uint64_t>(drafts.size());
                                    {
                                        const double t_rfm0 = qpc_now_seconds();
                                        mtp_far_pages = x15_mini::compute_resident_far_pages_mean(pool_rt);
                                        audit_s += (std::max)(0.0, qpc_now_seconds() - t_rfm0);
                                    }
                                    const double round_s = (std::max)(0.0, (qpc_now_seconds() - t_r0) - audit_s);
                                    qr.copy_seconds += copy_s;
                                    qr.compute_seconds += (std::max)(0.0, round_s - copy_s);
                                    qr.audit_seconds += audit_s;
                                    ms_row[0] = static_cast<float>(round_s * 1000.0);
                                    ms_row[2] = static_cast<float>(copy_s * 1000.0);
                                    ms_row[3] = static_cast<float>((std::max)(0.0, round_s - copy_s) * 1000.0);
                                }
                                // The row of `fed` is now confirmed (a row computed ahead costs nothing here)
                                q_loads_u16.push_back(static_cast<uint16_t>(0));
                                q_ms_f32.insert(q_ms_f32.end(), ms_row, ms_row + 5);
                                s3_step_wait_ms.push_back(0.0);
                                gen_step_audit_s.push_back(audit_s);
                                next_stats.visible_far_pages = mtp_far_pages;
                                next_stats.draft_tok = (args.mtp_probe || mtp_text_open > 0u) ? -1 : mtp_rows.next_draft();  // copied words: exact match only
                                return true;
                            };

                            const bool gen_ok = x13_gen::run_generation_loop(
                                gcfg, ask_stops_cfg, M, vocab, std::move(cur_logits),
                                prompt_last_stats, /*online_rows_checked=*/0u, /*text_runner=*/nullptr,
                                [&](int32_t tid) -> bool {
                                    if (!saw_first_word) {
                                        first_word_s = (std::max)(0.0, (qpc_now_seconds() - t_q0) - qr.audit_seconds);
                                        saw_first_word = true;
                                    }
                                    return llama_vocab_is_eog(vocab_ptr, static_cast<llama_token>(tid));
                                },
                                [&](int32_t tid, std::string & piece_out, std::string & perr) -> bool {
                                    piece_out.clear();
                                    int32_t pn = llama_token_to_piece(
                                        vocab_ptr, static_cast<llama_token>(tid), piece_buf.data(),
                                        static_cast<int32_t>(piece_buf.size()), 0, false);
                                    if (pn == (std::numeric_limits<int32_t>::min)()) {
                                        perr = "llama_token_to_piece overflowed for token_id=" + std::to_string(tid);
                                        return false;
                                    }
                                    if (pn < 0) {
                                        const size_t need = static_cast<size_t>(-pn);
                                        piece_buf.resize(need);
                                        pn = llama_token_to_piece(
                                            vocab_ptr, static_cast<llama_token>(tid), piece_buf.data(),
                                            static_cast<int32_t>(piece_buf.size()), 0, false);
                                        if (pn < 0 || static_cast<size_t>(pn) > piece_buf.size()) {
                                            perr = "llama_token_to_piece retry failed for token_id=" + std::to_string(tid);
                                            return false;
                                        }
                                    }
                                    piece_out.assign(piece_buf.data(), static_cast<size_t>(pn));
                                    if (args.ask_stdin) {
                                        const std::string ready = q_text_stream.push(piece_out);
                                        if (!ready.empty()) {
                                            std::cout << "@@TOK {\"id\":" << json_string(q.id) << ",\"t\":"
                                                      << x13_gen::json_escape_string(ready) << "}\n" << std::flush;
                                        }
                                    }
                                    return true;
                                },
                                [&](size_t step, int32_t fed_tok, const std::vector<uint32_t> *,
                                    std::vector<float> & next_logits, x13_gen::SingleStepStats & next_stats,
                                    std::string & derr) -> bool {
                                    const double t_cb0 = qpc_now_seconds();
                                    if (q_use_mtp) {
                                        const bool ok_m = mtp_step(
                                            step, static_cast<llama_token>(fed_tok), next_logits, next_stats, derr);
                                        decode_cb_wall_acc += (qpc_now_seconds() - t_cb0);
                                        return ok_m;
                                    }
                                    const size_t row_idx = M + step;
                                    const bool is_last_known = (step + 2u == q.max_new);
                                    x15_mini::PoolSingleStepResult sres;
                                    const bool ok_s = run_one_q_step(
                                        row_idx, static_cast<llama_token>(fed_tok), is_last_known,
                                        sres, &next_logits, derr);
                                    decode_cb_wall_acc += (qpc_now_seconds() - t_cb0);
                                    if (!ok_s) return false;
                                    gen_step_audit_s.push_back(sres.audit_seconds);
                                    next_stats.text_loaded = sres.text_loads_count;
                                    next_stats.attn_loaded = sres.attn_loads_count;
                                    next_stats.visible_far_pages = sres.resident_far_pages_mean;
                                    return true;
                                },
                                []() -> double { return qpc_now_seconds(); },
                                gout, unused_gtext, gen_decoded_rows, err);

                            if (args.ask_stdin && gen_ok) {  // the answer can end in the middle of a character
                                const std::string rest = q_text_stream.flush();
                                if (!rest.empty()) {
                                    std::cout << "@@TOK {\"id\":" << json_string(q.id) << ",\"t\":"
                                              << x13_gen::json_escape_string(rest) << "}\n" << std::flush;
                                }
                            }

                            if (q_timed_out) {
                                ask_rep.status = "timeout";
                                ask_rep.timed_out = true;
                                ask_rep.timeout_reason = q_timeout_reason;
                                report.status = "timeout";
                                report.error = q_timeout_reason;
                                finalize_ask_json();
                                write_final_mini_json_if_created();
                                return kExitTimeout;
                            }
                            if (mtp_trace.is_open()) {
                                mtp_trace << "# ms per computation: draft, prepare, submit, wait, copy, after";
                                for (int z = 0; z < 6; z++) {
                                    mtp_trace << "\t" << 1000.0 * mtp_clock[z] / (std::max)(1.0, static_cast<double>(qr.mtp_rounds));
                                }
                                mtp_trace << "\n";
                                mtp_trace.close();
                            }
                            if (!gen_ok) {
                                throw std::runtime_error(
                                    "Stage 4 question '" + q.id + "' generation failed: " + err);
                            }
                            if (q_use_mtp && !mtp_close_round(err)) {
                                throw std::runtime_error("Stage 4 question '" + q.id + "' " + err);
                            }

                            const double gen_only_audit_s = (std::max)(0.0, qr.audit_seconds - prompt_audit_s);

                            // Final K/V spot check in case generation stopped early via EOG/stop_string
                            // (`--audit full` unchanged; `--audit light` handled per-question below)
                            if (!q_is_light) {
                                const double t_au0 = qpc_now_seconds();
                                llama_synchronize(ctx);
                                const bool drain_dirty_fin =
                                    (args.audit_mode == x15_mini::PoolAuditMode::kFull) ||
                                    pool_rt.fault_state.injected;
                                if (!pool_rt.run_kv_spot_check_round(
                                        cb_state.tensors, pool_shelf, static_cast<uint64_t>(q_loads_u16.size()),
                                        32u, drain_dirty_fin, err)) {
                                    throw std::runtime_error(
                                        "Stage 4 question '" + q.id + "' final K/V spot check failed: " + err);
                                }
                                qr.audit_seconds += (qpc_now_seconds() - t_au0);
                            }

                            // e5 Fix #3: strip audit time from `ask\<id>.gen.json` `ms_per_token` & `gen_seconds`
                            const double raw_gen_seconds = gout.gen_seconds;
                            x15_mini::subtract_audit_from_gen_output(gout, gen_step_audit_s, gen_only_audit_s);

                            std::string gen_json_str;
                            if (!x13_gen::build_gen_json(gout, gen_json_str, err)) {
                                throw std::runtime_error(
                                    "Stage 4 question '" + q.id + "' build_gen_json failed: " + err);
                            }
                            const std::string gen_json_rel = "ask" TAT_SEP + q.id + ".gen.json";
                            write_file_atomic_no_overwrite(args.out_dir + TAT_SEP + gen_json_rel, gen_json_str);

                            qr.has_gen_output = true;
                            qr.n_generated = gout.token_ids.size();
                            qr.gen_tokens = std::move(gout.token_ids);
                            qr.mtp_text_rounds = mtp_text_rounds;
                            qr.mtp_text_drafted = mtp_text_drafted;
                            qr.mtp_text_accepted = mtp_text_accepted;
                            qr.mtp_loose = gout.loose_accepted;
                            qr.gen_text = std::move(gout.text_utf8);
                            qr.stop_reason = std::move(gout.stop_reason);
                            qr.has_stop_string = gout.has_stop_string;
                            qr.stop_string = std::move(gout.stop_string);
                            qr.gen_json_file = gen_json_rel;
                            qr.gen_json_sha256 = sha256_bytes(gen_json_str.data(), gen_json_str.size());
                            qr.sample_seconds = (std::max)(0.0, raw_gen_seconds - decode_cb_wall_acc);
                            qr.first_word_seconds = saw_first_word
                                ? first_word_s
                                : (std::max)(0.0, (qpc_now_seconds() - t_q0) - qr.audit_seconds);
                            qr.total_seconds = (std::max)(0.0, (qpc_now_seconds() - t_q0) - qr.audit_seconds);
                            const double gen_net_s = gout.gen_seconds;
                            qr.words_per_second = (gen_net_s > 0.0)
                                ? (static_cast<double>(qr.n_generated) / gen_net_s)
                                : 0.0;
                        }
                    }

                    // e5 Fix #1: Stage 4 `--audit light` K/V check decided by question ordinal `qi`
                    // (qi < 2 / last: <= 512 uniform-stride dirty checks; qi % 16 == 0: 32 random;
                    //  fault: full dirty drain; all other questions: 0 K/V readbacks).
                    if (q_is_light) {
                        const auto q_kv_plan = x15_mini::compute_ask_light_kv_audit_plan(
                            qi, ask_questions.size(), pool_rt.fault_state.injected);
                        if (q_kv_plan.run_end_check) {
                            const double t_au0 = qpc_now_seconds();
                            llama_synchronize(ctx);
                            if (!pool_rt.run_kv_spot_check_round(
                                    cb_state.tensors, pool_shelf, static_cast<uint64_t>(qi),
                                    q_kv_plan.random_spots, q_kv_plan.drain_dirty, err,
                                    q_kv_plan.max_total_checks)) {
                                throw std::runtime_error(
                                    "Stage 4 question '" + q.id + "' light K/V audit failed: " + err);
                            }
                            qr.audit_seconds += (qpc_now_seconds() - t_au0);
                        }
                        pool_rt.clear_all_dirty_slots();
                    }

                    // e5 Fix #2: always restore attention candidate exclusions after each question
                    pool_rt.attn_exclude_mask = ask_baseline.attn_exclude_mask;
                    pool_rt.attn_exclude_ptrs.assign(
                        static_cast<size_t>(n_layers_u32), pool_rt.attn_exclude_mask.data());

                    // if the final question ran with `pos_squeeze = 0`, restore pool & index back to baseline
                    if (pos_squeeze.enabled && !q.pos_squeeze && (qi + 1u == ask_questions.size())) {
                        if (!pos_squeeze.refresh_gpu(
                                ask_baseline.base_pq, ask_baseline.base_squeeze_active,
                                cb_state.tensors, pool_shelf, pool_rt.residency, pool_rt.is_graduated,
                                [&]() { llama_synchronize(ctx); },
                                [&](size_t fidx) { pool_rt.mark_slot_dirty(fidx); },
                                []() -> double { return qpc_now_seconds(); },
                                err, copy_writer_guard.writer.get())) {
                            throw std::runtime_error(
                                "Stage 4 post-question pos_squeeze restore failed: " + err);
                        }
                        if (prep_attn) {
                            if (!pos_squeeze.sync_index_and_turns(
                                    fast_search, cur_far,
                                    []() -> double { return qpc_now_seconds(); }, err)) {
                                throw std::runtime_error(
                                    "Stage 4 post-question pos_squeeze index restore failed: " + err);
                            }
                        }
                    }

                    // verify & record real post-question `llama_memory_seq_pos_max(mem, 0)`
                    {
                        const double t_au0 = qpc_now_seconds();
                        const llama_pos pmax_after =
                            llama_memory_seq_pos_max(mem, static_cast<llama_seq_id>(0));
                        qr.pos_max_after = static_cast<int64_t>(pmax_after);
                        qr.has_pos_max_after = true;
                        if (pmax_after != static_cast<llama_pos>(tracker.max_seq0_pos())) {
                            throw std::runtime_error(
                                "Stage 4 question '" + q.id + "' pos_max_after=" +
                                std::to_string(qr.pos_max_after) + " != tracker.max_seq0_pos=" +
                                std::to_string(tracker.max_seq0_pos()));
                        }
                        if (!q_loads_u16.empty()) {
                            const int64_t exp_pmax = static_cast<int64_t>(
                                args.prefix + q.pos_gap + static_cast<uint64_t>(q_loads_u16.size()) - 1ull);
                            if (qr.pos_max_after != exp_pmax) {
                                throw std::runtime_error(
                                    "Stage 4 question '" + q.id + "' pos_max_after=" +
                                    std::to_string(qr.pos_max_after) + " != expected(" +
                                    std::to_string(exp_pmax) + ")");
                            }
                        }
                        if (!pool_rt.planner.verify_invariants(err)) {
                            throw std::runtime_error(
                                "Stage 4 question '" + q.id + "' PoolPlanner::verify_invariants failed: " + err);
                        }
                        qr.audit_seconds += (qpc_now_seconds() - t_au0);
                    }

                    // Commit per-question `ask\<id>.loads.u16`, `ask\<id>.ms.f32`,
                    // and optional `ask\<id>.residency.u16`
                    qr.n_decoded_rows = q_loads_u16.size();
                    if (q_ms_f32.size() != qr.n_decoded_rows * 5u) {
                        throw std::runtime_error("Stage 4 question '" + q.id + "' ms.f32 row count mismatch");
                    }
                    uint64_t q_loads_sum = 0ull;
                    for (uint16_t v : q_loads_u16) q_loads_sum += static_cast<uint64_t>(v);
                    qr.loads_total = q_loads_sum;
                    qr.loads_mean = q_loads_u16.empty()
                        ? 0.0
                        : (static_cast<double>(q_loads_sum) / static_cast<double>(q_loads_u16.size()));
                    const std::string q_loads_rel = "ask" TAT_SEP + q.id + ".loads.u16";
                    write_bytes_atomic_no_overwrite(
                        args.out_dir + TAT_SEP + q_loads_rel,
                        q_loads_u16.empty() ? nullptr : q_loads_u16.data(),
                        q_loads_u16.size() * sizeof(uint16_t));
                    qr.loads_file = q_loads_rel;
                    qr.loads_sha256 = sha256_bytes(
                        q_loads_u16.empty() ? nullptr : q_loads_u16.data(),
                        q_loads_u16.size() * sizeof(uint16_t));

                    const std::string q_ms_rel = "ask" TAT_SEP + q.id + ".ms.f32";
                    write_bytes_atomic_no_overwrite(
                        args.out_dir + TAT_SEP + q_ms_rel,
                        q_ms_f32.empty() ? nullptr : q_ms_f32.data(),
                        q_ms_f32.size() * sizeof(float));
                    qr.ms_file = q_ms_rel;
                    qr.ms_sha256 = sha256_bytes(
                        q_ms_f32.empty() ? nullptr : q_ms_f32.data(),
                        q_ms_f32.size() * sizeof(float));

                    if (args.dump_residency) {
                        q_res_writer.commit();
                        qr.residency_file = q_res_rel;
                        qr.residency_sha256 = sha256_file(q_res_writer.dst_path());
                        qr.residency_rows = static_cast<uint64_t>(q_loads_u16.size());
                    }

                    std::cout << "stage4_question_done idx=" << qi << "/" << ask_questions.size()
                              << " id=" << qr.id
                              << " mode=" << qr.mode
                              << " search=" << qr.search
                              << " preload_loads=" << qr.preload_loads
                              << " loads_total=" << qr.loads_total
                              << " total_s=" << qr.total_seconds
                              << " restored_slots=" << qr.restored_slots
                              << " restore_checked=" << (qr.restore_checked ? 1 : 0) << "\n";

                    ask_rep.questions.push_back(std::move(qr));
                    if (args.ask_stdin) {
                        std::ostringstream one_js;
                        if (!x15_mini::append_ask_question_json(
                                one_js, ask_rep.questions.back(), ask_rep.emit_pos_squeeze, ask_rep.mtp_draft, err)) {
                            throw std::runtime_error(err);
                        }
                        std::cout << "@@ANS " << one_js.str() << "\n" << std::flush;
                    }
                    report.s4_completed_questions = ask_rep.questions.size();
                    report.s4_ask_seconds = qpc_now_seconds() - t_ask0;
                }

                if (args.fault == "shelf-ssd-corrupt" && !pool_rt.fault_state.injected) {
                    llama_synchronize(ctx);
                    if (!pool_rt.inject_fallback_fault_if_needed(
                            cb_state.tensors, pool_shelf, args.fault, -1, err)) {
                        throw std::runtime_error(err);
                    }
                }
                if (!args.fault.empty()) {
                    throw std::runtime_error(
                        "ASK_FAULT_NOT_CAUGHT: --fault " + args.fault + " was not caught by verification!");
                }

                finalize_ask_json();
                std::cout << "stage4_ask_done questions=" << ask_rep.questions.size()
                          << " restores=" << ask_rep.restores_total
                          << " restores_checked=" << ask_rep.restores_checked
                          << " ask_seconds=" << ask_rep.ask_seconds << "\n";
            }

            fill_shelf_report(pool_shelf);
            report.s3_shelf_step_wait = x15_mini::summarize_step_wait_ms(s3_step_wait_ms);
            report.s3_graduated_pages = pool_rt.graduated_pages_count;
            report.s3_pinned_pages = pool_rt.pinned_pages_count;
            report.s3_prefill_loads_total = pool_rt.prefill_loads_total;
            report.s3_layer_loads_total = pool_rt.layer_loads_total;
            report.s3_pool_load_bytes = pool_rt.pool_load_bytes;
            report.s3_kv_spot_check_rounds = pool_rt.kv_spot_check_rounds;
            report.s3_kv_spot_checks_count = pool_rt.kv_spot_checks_count;
            report.s3_causality_checks_count = pool_rt.causality_checks_count;
            report.s3_future_leak_count = pool_rt.future_leak_count;
            report.s3_fault_state = pool_rt.fault_state;
            report.s3_q_read_seconds = cb_state.s3_q_read_seconds;
            report.s3_mask_checks_count = cb_state.s3_mask_checks_count;
            report.s3_mask_split_rechecks_count = cb_state.s3_mask_split_rechecks_count;
            active_pool_rt_ptr = nullptr;
            active_pool_shelf_ptr = nullptr;
            active_step_wait_ms_ptr = nullptr;
        } else {
        // Pre-compute exact graduation & eviction plan so we know the exact ordinal of the last eviction event.
        const auto grad_steps = (args.prefix > 0u)
            ? compute_stream_graduation_schedule(static_cast<size_t>(args.prefix), args.chunk, args.window_pages, kPageTokensStd)
            : std::vector<std::pair<uint32_t, uint32_t>>{};
        uint64_t planned_eviction_events = 0ull;
        size_t planned_evicted_pages = 0u;
        for (const auto & st : grad_steps) {
            size_t ev_in_step = 0u;
            for (uint32_t p = st.first; p < st.second; p++) {
                if (p < kSinkPages || is_scaffold_page(p, scaffold_mask_ptr)) continue;
                ev_in_step++;
            }
            if (ev_in_step > 0u) {
                planned_eviction_events++;
                planned_evicted_pages += ev_in_step;
            }
        }

        if (!shelf.init(
                static_cast<uint32_t>(attn_layers.size()), kPageTokensStd,
                k_row_bytes, v_row_bytes, planned_evicted_pages, err)) {
            throw std::runtime_error(err);
        }

        // Stage 0: Reserve `[0, F * 64)` fetch slots using `seq_id = 1` dummy tokens (when `F > 0`)
        if (args.prefix > 0u && fetch_tokens > 0u) {
            const llama_token dummy_tok = 0;
            for (uint32_t off = 0u; off < fetch_tokens; off += args.batch) {
                if (check_timeout("fetch_slot_reserve")) {
                    write_final_mini_json_if_created();
                    return kExitTimeout;
                }
                const uint32_t n = (std::min)(args.batch, fetch_tokens - off);
                std::vector<llama_token> btok(n, dummy_tok);
                std::vector<int32_t> bpos(n);
                std::vector<int8_t> blog(n, 0);
                for (uint32_t j = 0; j < n; j++) bpos[j] = static_cast<int32_t>(off + j);
                if (!decode_verified_batch(ctx, 1, btok, bpos, blog, /*verify_mask=*/(off == 0u), tracker, cb_state, err)) {
                    throw std::runtime_error("Stage 0 fetch-slot reservation failed: " + err);
                }
            }
            if (tracker.v_head() != fetch_tokens || tracker.used() != fetch_tokens) {
                throw std::runtime_error("Stage 0 fetch-slot reservation did not occupy exact [0, F*64)");
            }
            report.fetch_slots_reserved_tokens = static_cast<uint64_t>(fetch_tokens);
            std::cout << "fetch_slots_reserved pages=" << args.fetch_slots << " tokens=" << fetch_tokens << "\n";
        }

        // Stage 1: Streaming chunked prefill `[0, prefix)` with true GPU->RAM eviction & `seq_rm`
        std::vector<float> prefill_last_logits;
        std::string prefill_logits_sha256;
        std::vector<uint8_t> rec_buf_before;
        std::vector<uint8_t> rec_buf_after;
        std::vector<uint8_t> scratch_copy;
        std::vector<uint8_t> scratch_verify;

        if (args.prefix > 0u) {
            const double t_read0 = qpc_now_seconds();
            uint32_t cur_far = 0u;
            uint64_t ev_event_idx = 0ull;
            bool check_mask_next_batch = true;  // verify batch 0 (proves fetch slots are -inf) + first post-eviction batch

            for (size_t chunk_begin = 0; chunk_begin < static_cast<size_t>(args.prefix); chunk_begin += static_cast<size_t>(args.chunk)) {
                const size_t chunk_end = (std::min)(chunk_begin + static_cast<size_t>(args.chunk), static_cast<size_t>(args.prefix));
                const bool is_final_chunk = (chunk_end == static_cast<size_t>(args.prefix));

                // Decode chunk in `--batch` steps (default 128, matching `gprep_stream` Method 2)
                const double t_dec0 = qpc_now_seconds();
                for (size_t off = chunk_begin; off < chunk_end; off += static_cast<size_t>(args.batch)) {
                    if (check_timeout("prefill_batch_" + std::to_string(off))) {
                        write_final_mini_json_if_created();
                        return kExitTimeout;
                    }
                    const size_t n = (std::min)(static_cast<size_t>(args.batch), chunk_end - off);
                    std::vector<llama_token> btok(n);
                    std::vector<int32_t> bpos(n);
                    std::vector<int8_t> blog(n, 0);
                    for (size_t j = 0; j < n; j++) {
                        const size_t ix = off + j;
                        btok[j] = tok[ix];
                        bpos[j] = static_cast<int32_t>(ix);
                        if (is_final_chunk && ix + 1u == static_cast<size_t>(args.prefix)) {
                            blog[j] = 1;
                        }
                    }
                    if (!decode_verified_batch(ctx, 0, btok, bpos, blog, check_mask_next_batch, tracker, cb_state, err)) {
                        throw std::runtime_error("prefill decode failed at off=" + std::to_string(off) + ": " + err);
                    }
                    check_mask_next_batch = false;
                }
                report.prefill_decode_seconds += (qpc_now_seconds() - t_dec0);

                // Capture `tok[prefix - 1]` logits IMMEDIATELY after final chunk decode, BEFORE final graduation eviction
                // (1-to-1 parity with `gprep_stream.cpp:10505-10524`!).
                if (is_final_chunk) {
                    const float * l0 = llama_get_logits_ith(ctx, -1);
                    if (!l0) {
                        throw std::runtime_error("prefill last-token logits unavailable");
                    }
                    prefill_last_logits.assign(l0, l0 + vocab);
                    for (int32_t k = 0; k < vocab; k++) {
                        if (!std::isfinite(prefill_last_logits[static_cast<size_t>(k)])) {
                            throw std::runtime_error("prefill last-token logits contain NaN/Inf at vocab " + std::to_string(k));
                        }
                    }
                    prefill_logits_sha256 = sha256_bytes(
                        prefill_last_logits.data(), prefill_last_logits.size() * sizeof(float));
                }

                // Chunk-boundary graduation & true eviction
                const uint32_t next_far = compute_stream_far_end_page(chunk_end, args.window_pages, kPageTokensStd);
                if (next_far > cur_far) {
                    std::vector<uint32_t> evict_pages;
                    for (uint32_t p = cur_far; p < next_far; p++) {
                        if (p < kSinkPages || is_scaffold_page(p, scaffold_mask_ptr)) {
                            continue;
                        }
                        evict_pages.push_back(p);
                    }
                    cur_far = next_far;

                    if (!evict_pages.empty()) {
                        if (check_timeout("eviction_event_" + std::to_string(ev_event_idx))) {
                            write_final_mini_json_if_created();
                            return kExitTimeout;
                        }
                        // Intentional fault injection (`--fault evict-wrong-page` Test 4):
                        // replace the first evictable page with sink page 0 (never supposed to be evicted).
                        if (args.fault == "evict-wrong-page" && !report.fault_injected) {
                            evict_pages[0] = 0u;
                            std::sort(evict_pages.begin(), evict_pages.end());
                            report.fault_injected = true;
                            report.fault_evicted_page = 0;
                        }

                        const bool verify_this_eviction =
                            (ev_event_idx < 2ull) || (ev_event_idx + 1ull == planned_eviction_events);
                        const int32_t last_decoded_pos = static_cast<int32_t>(chunk_end - 1u);

                        const double t_ev0 = qpc_now_seconds();
                        llama_synchronize(ctx);

                        std::string rec_sha_before;
                        if (verify_this_eviction) {
                            if (!capture_recurrent_partial_into(ctx, rec_buf_before, err)) {
                                throw std::runtime_error("pre-seq_rm recurrent capture failed: " + err);
                            }
                            std::vector<LayerStats> rstats;
                            if (!analyze_recurrent(rec_buf_before, args.expect_recurrent_layers, rstats, err)) {
                                throw std::runtime_error("pre-seq_rm 48-GDN analysis failed: " + err);
                            }
                            rec_sha_before = sha256_bytes(rec_buf_before.data(), rec_buf_before.size());
                        }

                        // Copy each evicted page directly from backend KV storage to flat RAM shelf
                        for (uint32_t pid : evict_pages) {
                            uint64_t copied_b = 0ull;
                            if (!x15_mini::evict_page_to_shelf(
                                    tracker, cb_state.tensors, shelf, pid,
                                    verify_this_eviction, scratch_copy, scratch_verify, copied_b, err)) {
                                throw std::runtime_error(err);
                            }
                            report.evicted_pages++;
                            report.evict_bytes += copied_b;
                            if (verify_this_eviction) {
                                report.shelf_readback_checks++;
                            }
                        }

                        // Coalesce contiguous evicted pages into `[p0, p1)` ranges & call `llama_memory_seq_rm`
                        // strictly guarded by `0 <= p0 < p1 <= last_decoded_pos`.
                        std::vector<x15_mini::PosRange> rm_ranges;
                        if (!x15_mini::KvSlotTracker::coalesce_pages_to_pos_ranges(evict_pages, kPageTokensStd, rm_ranges, err)) {
                            throw std::runtime_error(err);
                        }
                        for (const auto & r : rm_ranges) {
                            if (!x15_mini::KvSlotTracker::validate_seq_rm_bounds(r.p0, r.p1, last_decoded_pos, err)) {
                                throw std::runtime_error(err);
                            }
                            const bool rm_ok = llama_memory_seq_rm(
                                mem, static_cast<llama_seq_id>(0),
                                static_cast<llama_pos>(r.p0), static_cast<llama_pos>(r.p1));
                            if (!rm_ok) {
                                throw std::runtime_error(
                                    "llama_memory_seq_rm returned false for seq=0 range=[" +
                                    std::to_string(r.p0) + "," + std::to_string(r.p1) + ")");
                            }
                            uint32_t rm_cnt = 0u;
                            if (!tracker.apply_seq_rm(0, r.p0, r.p1, last_decoded_pos, rm_cnt, err)) {
                                throw std::runtime_error(err);
                            }
                            if (rm_cnt != static_cast<uint32_t>(r.p1 - r.p0)) {
                                throw std::runtime_error(
                                    "tracker seq_rm removed count mismatch: got=" + std::to_string(rm_cnt) +
                                    " expected=" + std::to_string(r.p1 - r.p0));
                            }
                            report.seq_rm_calls++;
                        }

                        if (verify_this_eviction) {
                            if (!capture_recurrent_partial_into(ctx, rec_buf_after, err)) {
                                throw std::runtime_error("post-seq_rm recurrent capture failed: " + err);
                            }
                            const std::string rec_sha_after = sha256_bytes(rec_buf_after.data(), rec_buf_after.size());
                            if (rec_buf_after.size() != rec_buf_before.size() || rec_sha_after != rec_sha_before) {
                                throw std::runtime_error(
                                    "RECURRENT_INVARIANCE_BREACH: 48-GDN state changed across seq_rm at event=" +
                                    std::to_string(ev_event_idx) + " before=" + rec_sha_before +
                                    " after=" + rec_sha_after);
                            }
                            report.recurrent_invariance_checks++;
                        }

                        report.evict_seconds += (qpc_now_seconds() - t_ev0);
                        report.eviction_events++;
                        ev_event_idx++;
                        check_mask_next_batch = true;  // audit mask on next decode batch after eviction!
                    }
                }
            }

            if (args.fault == "evict-wrong-page" && !report.fault_injected) {
                throw std::runtime_error("--fault evict-wrong-page requested but 0 eviction events occurred");
            }

            report.read_seconds = qpc_now_seconds() - t_read0;
            report.read_net_seconds = report.read_seconds;
            report.words_per_second = (report.read_seconds > 0.0)
                ? (static_cast<double>(args.prefix) / report.read_seconds)
                : 0.0;
            report.kv_bytes = cb_state.tensors.total_kv_bytes();
            report.kv_tensors_verified = static_cast<uint64_t>(cb_state.tensors.discovered_k_count);
            report.shelf_bytes = shelf.stored_bytes();

            // End-of-prefill 48-GDN recurrent fingerprint & ordered shelf SHA-256
            {
                std::vector<uint8_t> rec_end;
                if (!capture_recurrent_partial_into(ctx, rec_end, err)) {
                    throw std::runtime_error("end-of-prefill recurrent capture failed: " + err);
                }
                std::vector<LayerStats> rstats;
                if (!analyze_recurrent(rec_end, args.expect_recurrent_layers, rstats, err)) {
                    throw std::runtime_error("end-of-prefill 48-GDN analysis failed: " + err);
                }
                report.recurrent_state_bytes = static_cast<uint64_t>(rec_end.size());
                report.recurrent_sha256 = sha256_bytes(rec_end.data(), rec_end.size());
            }
            if (!compute_shelf_ordered_sha256(shelf, report.shelf_sha256, err)) {
                throw std::runtime_error("compute_shelf_ordered_sha256 failed: " + err);
            }

            std::cout << "prefill_done prefix=" << args.prefix
                      << " read_seconds=" << report.read_seconds
                      << " wps=" << report.words_per_second
                      << " evicted_pages=" << report.evicted_pages
                      << " evict_seconds=" << report.evict_seconds
                      << " shelf_sha256=" << report.shelf_sha256
                      << " recurrent_sha256=" << report.recurrent_sha256 << "\n";

            // Probe scoring (`[prefix, effective_probe_end)` or replaced `--probe-tokens`)
            if (effective_probe_end > args.prefix) {
                const double t_pr0 = qpc_now_seconds();
                const size_t n_targets = static_cast<size_t>(effective_probe_end - args.prefix);
                const llama_token * target_ptr = has_replaced_probe
                    ? probe_tok.data()
                    : (tok.data() + static_cast<size_t>(args.prefix));

                TokenScoreVectors scores;
                scores.reserve(n_targets);
                double v0 = 0.0, ent0 = 0.0, mrg0 = 0.0;
                int t1_0 = 0, argmax0 = -1;
                if (!compute_token_nll_from_logits(
                        prefill_last_logits.data(), vocab, target_ptr[0],
                        v0, ent0, t1_0, mrg0, err, &argmax0)) {
                    throw std::runtime_error("probe target 0 scoring failed: " + err);
                }
                scores.push_back(v0, ent0, t1_0, mrg0, argmax0);

                if (args.fetch_mode == "none") {
                    bool probe_first_batch = true;
                    for (size_t rel = 0; rel + 1u < n_targets; rel += static_cast<size_t>(args.batch)) {
                        if (check_timeout("probe_batch_" + std::to_string(rel))) {
                            write_final_mini_json_if_created();
                            return kExitTimeout;
                        }
                        const size_t n = (std::min)(static_cast<size_t>(args.batch), (n_targets - 1u) - rel);
                        std::vector<llama_token> btok(n);
                        std::vector<int32_t> bpos(n);
                        std::vector<int8_t> blog(n, 1);
                        for (size_t j = 0; j < n; j++) {
                            btok[j] = target_ptr[rel + j];
                            bpos[j] = static_cast<int32_t>(args.prefix + rel + j);
                        }
                        if (!decode_verified_batch(ctx, 0, btok, bpos, blog, probe_first_batch, tracker, cb_state, err)) {
                            throw std::runtime_error("probe decode failed at rel=" + std::to_string(rel) + ": " + err);
                        }
                        probe_first_batch = false;

                        std::vector<const float *> rows(n);
                        std::vector<llama_token> ids(n);
                        for (size_t j = 0; j < n; j++) {
                            rows[j] = llama_get_logits_ith(ctx, static_cast<int32_t>(j));
                            ids[j] = target_ptr[rel + j + 1u];
                        }
                        if (!score_rows_parallel(rows, vocab, ids, kScoreThreads, scores, err)) {
                            throw std::runtime_error("probe scoring failed at rel=" + std::to_string(rel) + ": " + err);
                        }
                    }
                } else {
                    // Stage 2 (`--fetch text`): text-search planner + true Shelf->GPU load + per-row mask rewrite
                    report.stage2_ran = true;
                    const size_t n_decode_rows = (n_targets > 1u) ? (n_targets - 1u) : 0u;
                    const uint32_t n_prefix_pages = static_cast<uint32_t>(args.prefix / kPageTokensStd);
                    const uint32_t s2_probe_batch_lim = args.has_probe_batch ? args.probe_batch : args.batch;
                    report.s2_probe_batch_limit = s2_probe_batch_lim;
                    report.s2_decode_rows = static_cast<uint64_t>(n_decode_rows);

                    x15_mini::Stage2TextConfig s2cfg;
                    s2cfg.text_m = args.text_m;
                    s2cfg.text_lo = args.text_lo;
                    s2cfg.text_hi = 7;
                    s2cfg.text_cap = args.text_cap;
                    s2cfg.fetch_slots = args.fetch_slots;
                    s2cfg.probe_batch_limit = s2_probe_batch_lim;
                    s2cfg.fault = args.fault;

                    std::vector<int> s2_always_pages;
                    std::vector<int> s2_eff_excluded;
                    std::vector<x15_mini::Stage2PlannedBatch> s2_batches;
                    std::vector<uint16_t> s2_fetch_loads_u16;

                    const double t_srch0 = qpc_now_seconds();
                    if (!x15_mini::build_stage2_text_probe_plan(
                            s2cfg, static_cast<uint32_t>(attn_layers.size()), args.window_pages,
                            tok.data(), static_cast<size_t>(args.prefix), cur_far,
                            scaffold_mask_ptr, user_excluded_pages, shelf,
                            target_ptr, n_decode_rows,
                            s2_always_pages, s2_eff_excluded, report.s2_shelf_candidates_count,
                            s2_batches, s2_fetch_loads_u16, err)) {
                        throw std::runtime_error(err);
                    }
                    report.s2_search_seconds = qpc_now_seconds() - t_srch0;
                    report.s2_always_pages_count = s2_always_pages.size();
                    report.s2_exclude_pages_count = s2_eff_excluded.size();
                    report.s2_batches_count = static_cast<uint64_t>(s2_batches.size());

                    uint64_t total_load_events = 0ull;
                    for (const auto & pb : s2_batches) {
                        if (!pb.loads.empty()) total_load_events++;
                    }
                    report.s2_load_events = total_load_events;

                    const size_t vis_row_bytes = (static_cast<size_t>(n_prefix_pages) + 7u) / 8u;
                    const bool want_dump_vis = !args.dump_visible_path.empty();
                    std::vector<uint8_t> vis_bits_all;
                    if (want_dump_vis) {
                        vis_bits_all.assign(n_decode_rows * vis_row_bytes, static_cast<uint8_t>(0));
                        report.s2_dump_visible_row_bytes = vis_row_bytes;
                    }

                    std::vector<int32_t> resident_slot_to_page(static_cast<size_t>(args.fetch_slots), -1);
                    std::vector<uint8_t> rb_k_scratch;
                    std::vector<uint8_t> rb_v_scratch;
                    uint64_t load_event_idx = 0ull;

                    for (size_t bidx = 0; bidx < s2_batches.size(); bidx++) {
                        const auto & pb = s2_batches[bidx];
                        if (check_timeout("stage2_probe_batch_" + std::to_string(bidx))) {
                            write_final_mini_json_if_created();
                            return kExitTimeout;
                        }

                        // Step 3: `llama_synchronize` then copy shelf -> GPU fetch slots [0, F*64),
                        // readback-verifying K & V on the first 2 load events and the final load event.
                        if (!pb.loads.empty()) {
                            const bool verify_kv_rb =
                                (load_event_idx < 2ull) || (load_event_idx + 1ull == total_load_events);
                            const double t_cp0 = qpc_now_seconds();
                            llama_synchronize(ctx);
                            uint64_t copied_b = 0ull;
                            uint64_t kv_checks = 0ull;
                            if (!x15_mini::execute_stage2_batch_loads(
                                    cb_state.tensors, shelf, pb.loads, args.fetch_slots,
                                    args.fault, verify_kv_rb, report.s2_fault_state,
                                    resident_slot_to_page, rb_k_scratch, rb_v_scratch,
                                    copied_b, kv_checks, err)) {
                                throw std::runtime_error("Stage 2 batch " + std::to_string(bidx) + " load failed: " + err);
                            }
                            report.s2_fetch_copy_seconds += (qpc_now_seconds() - t_cp0);
                            report.s2_fetch_bytes += copied_b;
                            report.s2_kv_readback_checks += kv_checks;
                            load_event_idx++;
                        }

                        // Apply `--fault fetch-hide-one` to effective per-row visibility if active
                        std::vector<std::vector<uint32_t>> eff_slots_storage;
                        std::vector<std::vector<uint32_t>> eff_pages_storage;
                        const std::vector<std::vector<uint32_t>> * eff_slots_ptr = &pb.row_slots;
                        const std::vector<std::vector<uint32_t>> * eff_pages_ptr = &pb.row_pages;
                        if (args.fault == "fetch-hide-one" && report.s2_fault_state.injected) {
                            eff_slots_storage.resize(pb.batch_size);
                            eff_pages_storage.resize(pb.batch_size);
                            for (size_t r = 0; r < pb.batch_size; r++) {
                                for (size_t i = 0; i < pb.row_pages[r].size(); i++) {
                                    if (static_cast<int32_t>(pb.row_pages[r][i]) == report.s2_fault_state.target_page) {
                                        continue;
                                    }
                                    eff_pages_storage[r].push_back(pb.row_pages[r][i]);
                                    eff_slots_storage[r].push_back(pb.row_slots[r][i]);
                                }
                            }
                            eff_slots_ptr = &eff_slots_storage;
                            eff_pages_ptr = &eff_pages_storage;
                        }

                        // Step 4 & 5: decode with 0-split per-row mask rewrite + scheduled full mask readback
                        // (batches 0, 1, last, and every 16th batch)
                        const bool do_full_mask_rb =
                            (bidx < 2u) || (bidx + 1u == s2_batches.size()) || ((bidx % 16u) == 0u);
                        std::vector<llama_token> btok(pb.batch_size);
                        std::vector<int32_t> bpos(pb.batch_size);
                        std::vector<int8_t> blog(pb.batch_size, 1);
                        for (size_t j = 0; j < pb.batch_size; j++) {
                            btok[j] = target_ptr[pb.rel_start + j];
                            bpos[j] = static_cast<int32_t>(args.prefix + pb.rel_start + j);
                        }
                        uint8_t * vis_dst = want_dump_vis
                            ? (vis_bits_all.data() + pb.rel_start * vis_row_bytes)
                            : nullptr;

                        const double t_dec0 = qpc_now_seconds();
                        if (!decode_stage2_fetch_batch(
                                ctx, btok, bpos, blog,
                                args.fetch_slots, n_prefix_pages,
                                *eff_slots_ptr, *eff_pages_ptr, resident_slot_to_page, s2_always_pages,
                                do_full_mask_rb, vis_dst, want_dump_vis ? vis_row_bytes : 0u,
                                tracker, cb_state, err)) {
                            throw std::runtime_error("Stage 2 probe decode failed at batch=" + std::to_string(bidx) +
                                                     " rel=" + std::to_string(pb.rel_start) + ": " + err);
                        }
                        report.s2_probe_decode_seconds += (qpc_now_seconds() - t_dec0);

                        std::vector<const float *> rows(pb.batch_size);
                        std::vector<llama_token> ids(pb.batch_size);
                        for (size_t j = 0; j < pb.batch_size; j++) {
                            rows[j] = llama_get_logits_ith(ctx, static_cast<int32_t>(j));
                            ids[j] = target_ptr[pb.rel_start + j + 1u];
                        }
                        if (!score_rows_parallel(rows, vocab, ids, kScoreThreads, scores, err)) {
                            throw std::runtime_error("Stage 2 probe scoring failed at batch=" + std::to_string(bidx) + ": " + err);
                        }
                    }

                    if ((args.fault == "fetch-hide-one" || args.fault == "fetch-wrong-bytes") &&
                        !report.s2_fault_state.injected) {
                        throw std::runtime_error("--fault " + args.fault +
                                                 " requested but 0 shelf->GPU page fetches occurred");
                    }

                    // Write `<out>\fetch_loads.u16` and optional `--dump-visible` atomically
                    const std::string loads_filename = "fetch_loads.u16";
                    const std::string loads_path = args.out_dir + TAT_SEP + loads_filename;
                    write_bytes_atomic_no_overwrite(
                        loads_path,
                        s2_fetch_loads_u16.empty() ? nullptr : s2_fetch_loads_u16.data(),
                        s2_fetch_loads_u16.size() * sizeof(uint16_t));
                    report.s2_fetch_loads_file = loads_filename;
                    report.s2_fetch_loads_sha256 = sha256_bytes(
                        s2_fetch_loads_u16.empty() ? nullptr : s2_fetch_loads_u16.data(),
                        s2_fetch_loads_u16.size() * sizeof(uint16_t));

                    if (want_dump_vis) {
                        write_bytes_atomic_no_overwrite(
                            args.dump_visible_path,
                            vis_bits_all.empty() ? nullptr : vis_bits_all.data(),
                            vis_bits_all.size());
                        report.s2_dump_visible_file = args.dump_visible_path;
                        report.s2_dump_visible_sha256 = sha256_bytes(
                            vis_bits_all.empty() ? nullptr : vis_bits_all.data(),
                            vis_bits_all.size());
                    }

                    report.s2_all_loads = x15_mini::summarize_stage2_loads(s2_fetch_loads_u16, 0u);
                    report.s2_steady_loads = x15_mini::summarize_stage2_loads(s2_fetch_loads_u16, 257u);
                    report.s2_mask_rewrites_count = cb_state.s2_mask_rewrites_count;
                    report.s2_mask_readback_checks = cb_state.s2_mask_readback_checks;
                    report.s2_repeat_layer_probe_hits = cb_state.s2_repeat_layer_probe_hits;
                    report.s2_split_reuploads_reapplied = cb_state.s2_split_reuploads_reapplied;
                    std::cout << "stage2_fetch_done batches=" << report.s2_batches_count
                              << " layer_pages=" << report.s2_all_loads.total
                              << " mean=" << report.s2_all_loads.mean
                              << " p95=" << report.s2_all_loads.p95
                              << " fetch_bytes=" << report.s2_fetch_bytes
                              << " copy_s=" << report.s2_fetch_copy_seconds
                              << " search_s=" << report.s2_search_seconds
                              << " decode_s=" << report.s2_probe_decode_seconds
                              << " mask_rewrites=" << report.s2_mask_rewrites_count
                              << " mask_rb_checks=" << report.s2_mask_readback_checks
                              << " kv_rb_checks=" << report.s2_kv_readback_checks << "\n";
                }
                report.probe_score_seconds = qpc_now_seconds() - t_pr0;

                if (scores.values.size() != n_targets) {
                    throw std::runtime_error("probe NLL count mismatch");
                }
                const double mean_nll =
                    std::accumulate(scores.values.begin(), scores.values.end(), 0.0) / static_cast<double>(n_targets);
                const std::string nll_sha =
                    sha256_bytes(scores.values.data(), scores.values.size() * sizeof(double));
                const std::string target_tok_sha =
                    sha256_bytes(target_ptr, n_targets * sizeof(llama_token));

                const std::string nll_filename = "keep-" + std::to_string(effective_probe_end) + ".nll.json";
                const std::string nll_path = args.out_dir + TAT_SEP + nll_filename;

                // Emit all fields plus the `nll_values` alias
                std::ostringstream njs;
                njs << "{"
                    << "\"schema\":\"GPREP-MULTI-KEEP-NLL-v1\","
                    << "\"arm_id\":" << json_string(args.fetch_mode == "text" ? "x15_mini_stage2_text" : "x15_mini_stage1") << ","
                    << "\"probe_start\":" << args.prefix << ","
                    << "\"probe_end\":" << effective_probe_end << ","
                    << "\"target_start\":" << args.prefix << ","
                    << "\"target_end_exclusive\":" << effective_probe_end << ","
                    << "\"target_count\":" << n_targets << ","
                    << "\"nonfinite_count\":0,"
                    << "\"mean_nll\":" << json_double(mean_nll) << ","
                    << "\"nll_values_sha256\":" << json_string(nll_sha) << ","
                    << "\"token_sha256\":" << json_string(target_tok_sha) << ","
                    << "\"input_tokens_sha256\":" << json_string(report.tokens_sha256) << ","
                    << "\"probe_tokens_replaced\":" << (has_replaced_probe ? "true" : "false") << ","
                    << "\"probe_tokens_file\":" << (has_replaced_probe ? json_string(args.probe_tokens_path) : "null") << ","
                    << "\"probe_tokens_sha256\":" << (has_replaced_probe ? json_string(report.probe_tokens_sha256) : "null") << ","
                    << "\"probe_tokens_len\":" << (has_replaced_probe ? std::to_string(probe_tok.size()) : "null") << ","
                    << "\"prefill_last_logits_sha256\":" << json_string(prefill_logits_sha256) << ","
                    << "\"recurrent_sha256_end_prefill\":" << json_string(report.recurrent_sha256) << ","
                    << "\"nll_values\":[";
                for (size_t i = 0; i < scores.values.size(); i++) {
                    if (i) njs << ',';
                    njs << json_double(scores.values[i]);
                }
                njs << "],\"nll_by_target_position\":[";
                for (size_t i = 0; i < scores.values.size(); i++) {
                    if (i) njs << ',';
                    njs << json_double(scores.values[i]);
                }
                njs << "],\"entropy\":[";
                for (size_t i = 0; i < scores.entropy.size(); i++) {
                    if (i) njs << ',';
                    njs << json_double(scores.entropy[i]);
                }
                njs << "],\"top1\":[";
                for (size_t i = 0; i < scores.top1.size(); i++) {
                    if (i) njs << ',';
                    njs << scores.top1[i];
                }
                njs << "],\"margin\":[";
                for (size_t i = 0; i < scores.margin.size(); i++) {
                    if (i) njs << ',';
                    njs << json_double(scores.margin[i]);
                }
                njs << "],\"argmax_token_id\":[";
                for (size_t i = 0; i < scores.argmax_token_id.size(); i++) {
                    if (i) njs << ',';
                    njs << scores.argmax_token_id[i];
                }
                njs << "]}\n";
                write_file_atomic_no_overwrite(nll_path, njs.str());

                report.has_probe_result = true;
                report.probe_nll_file = nll_filename;
                report.probe_target_count = static_cast<uint64_t>(n_targets);
                report.probe_mean_nll = mean_nll;
                report.probe_nll_values_sha256 = nll_sha;
                std::cout << "probe_done file=" << nll_filename << " targets=" << n_targets
                          << " mean_nll=" << mean_nll << " sha256=" << nll_sha << "\n";
            }
        }
        }  // end Stage 1/2 (`!is_pool_mode`)

        // Optional `--pos-test <P>` (e.g. `1000000`, Test 5):
        // Clears memory and decodes 1 token at `pos = P` on `seq_id = 0`, checking `rc == 0`
        // and that ALL `vocab` logits are finite.
        if (args.has_pos_test) {
            if (check_timeout("pos_test")) {
                write_final_mini_json_if_created();
                return kExitTimeout;
            }
            const double t_pt0 = qpc_now_seconds();
            report.pos_test_ran = true;
            report.pos_test_vocab = vocab;

            llama_memory_clear(mem, true);
            if (!tracker.init(actual_n_ctx, /*reserved_fetch_slots=*/0u, err)) {
                throw std::runtime_error("pos_test tracker re-init failed: " + err);
            }
            const std::vector<llama_token> pt_tok = {tok[0]};
            const std::vector<int32_t> pt_pos = {args.pos_test};
            const std::vector<int8_t> pt_log = {1};
            if (!decode_verified_batch(ctx, 0, pt_tok, pt_pos, pt_log, /*verify_mask=*/true, tracker, cb_state, err)) {
                report.pos_test_ok = false;
                throw std::runtime_error("pos_test decode at pos=" + std::to_string(args.pos_test) + " failed: " + err);
            }
            report.pos_test_rc = 0;

            const float * lp = llama_get_logits_ith(ctx, 0);
            if (!lp) {
                throw std::runtime_error("pos_test logits unavailable");
            }
            uint64_t nonfinite = 0ull;
            for (int32_t k = 0; k < vocab; k++) {
                if (!std::isfinite(lp[k])) nonfinite++;
            }
            report.pos_test_nonfinite = nonfinite;
            report.pos_test_seconds = qpc_now_seconds() - t_pt0;
            if (nonfinite > 0ull) {
                report.pos_test_ok = false;
                throw std::runtime_error(
                    "pos_test produced " + std::to_string(nonfinite) +
                    " non-finite logits at pos=" + std::to_string(args.pos_test));
            }
            report.pos_test_logits_sha256 = sha256_bytes(lp, static_cast<size_t>(vocab) * sizeof(float));
            report.pos_test_ok = true;
            if (report.kv_bytes == 0ull) {
                report.kv_bytes = cb_state.tensors.total_kv_bytes();
                report.kv_tensors_verified = static_cast<uint64_t>(cb_state.tensors.discovered_k_count);
            }
            if (report.shelf_sha256.empty()) {
                if (!compute_shelf_ordered_sha256(shelf, report.shelf_sha256, err)) {
                    throw std::runtime_error(err);
                }
            }
            std::cout << "pos_test_done pos=" << args.pos_test << " rc=0 nonfinite=0 vocab=" << vocab
                      << " logits_sha256=" << report.pos_test_logits_sha256
                      << " seconds=" << report.pos_test_seconds << "\n";
        }

        report.slot_batches_verified = cb_state.slot_batches_verified;
        report.mask_batches_verified = cb_state.mask_batches_verified;
        report.status = "completed";
        write_final_mini_json_if_created();
        std::cout << "mini_engine_done status=completed out=" << args.out_dir << "\n";
        return kExitOk;
    } catch (const std::exception & e) {
        report.status = "failed";
        report.error = e.what();
        std::cerr << "ERROR: " << report.error << "\n";
        write_final_mini_json_if_created();
        return kExitError;
    }
}
