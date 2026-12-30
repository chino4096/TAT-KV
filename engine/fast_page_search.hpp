#pragma once

// Fast CPU AVX-512 VNNI Attention-Based Page Search (X14 / Mini-Engine, R4 with e8 replace_page + PageTurnFn).
// Header-only C++17 (MSVC cl /O2 /EHsc /std:c++17 /utf-8 /MD /W3 /arch:AVX512).
// Dependencies: C++17 standard library + <immintrin.h> (+ <intrin.h> on MSVC) + "k_rotate.hpp" ONLY.
//
// Design highlights:
//   - Pre-allocates all 64-byte-aligned K/scale/sum/scratch buffers once in init() (zero realloc).
//   - Per-layer incremental add_page() and cross-layer thread-safe replace_page() quantize mean K [n_kv][256]
//     per-page per-KV-head to int8 [-127, 127].
//   - Async submit_{f32,f16}[_ptrs]() / wait() across all layers on a fixed worker pool
//     (short spin followed by condition_variable sleep -> near-zero wake latency, 0% idle CPU).
//   - Candidate-only softmax summed across n_head heads, exact tie-breaking (larger page ID first)
//     matching attn_page_search.hpp.
//   - Optional Stage-2 rerank (Config::rerank_pages in [8, 256]):
//       * rerank_pages == 0: takes the exact unmodified Stage-1 path (bit-for-bit identical, zero extra alloc).
//       * rerank_pages > 0: Stage 1 selects top rerank_pages candidates; Stage 2 scores every token (64/page)
//         against true Q4_0 K blocks via AVX-512 VNNI dpbusd, estimates remaining candidates' denominator from
//         Stage-1 head max/sum subtraction (clamped >= 0), and picks top_m (tie-breaking by Stage-1 rank).
//       * Optional PageTurnFn (set_page_turn_source): returns precomputed Turn(-delta) per page (or nullptr
//         for no turn); for turned pages, computes Q' = hadamard(turn(hadamard(Q), *tr)) -> quantize_q_row_f32_256
//         -> prepare_q_rerank_256. Unregistered or nullptr takes the exact unmodified cand-e9c path.
//   - Fail-closed: rejects CPUs without AVX-512F + AVX-512 VNNI (no silent fallback), non-finite
//     values (NaN/Inf in FP32, FP16 Q, Q4_0 K block scales, or Turn c/s), capacity overflow, missing/null PageKFn,
//     and submit/wait/set_page_k_source/set_page_turn_source/replace_page ordering errors (never silently falls back).

#include <immintrin.h>
#ifdef _MSC_VER
#include <intrin.h>
#elif defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

#include "k_rotate.hpp"

#ifndef FPS_NAMESPACE
#define FPS_NAMESPACE fps
#endif

// GCC compiles only the marked functions for AVX-512; MSVC needs no such mark. They run only after init() accepted the CPU.
#ifdef _MSC_VER
#define FPS_AVX512
#else
#define FPS_AVX512 __attribute__((target("avx512f,avx512dq,avx512vnni")))
#endif

namespace FPS_NAMESPACE {

struct Config {
    int n_layers = 16;
    int n_head = 24;
    int n_kv = 4;
    int dim = 256;
    float scale = 0.0625f;
    int max_pages = 16384;
    int n_threads = 8;
    int spin_iters = 2000;
    int rerank_pages = 0;  // 0 = disabled (exact Stage-1 path); 8..256 = Stage-2 Q4_0 rerank
};

namespace detail {

template <typename T>
class AlignedBuf {
public:
    AlignedBuf() noexcept = default;
    ~AlignedBuf() noexcept { reset(); }

    AlignedBuf(const AlignedBuf&) = delete;
    AlignedBuf& operator=(const AlignedBuf&) = delete;

    AlignedBuf(AlignedBuf&& o) noexcept : ptr_(o.ptr_), count_(o.count_) {
        o.ptr_ = nullptr;
        o.count_ = 0;
    }

    AlignedBuf& operator=(AlignedBuf&& o) noexcept {
        if (this != &o) {
            reset();
            ptr_ = o.ptr_;
            count_ = o.count_;
            o.ptr_ = nullptr;
            o.count_ = 0;
        }
        return *this;
    }

    bool allocate(std::size_t count, bool zero_fill = false) noexcept {
        reset();
        if (count == 0) {
            return true;
        }
        if (count > ((std::numeric_limits<std::size_t>::max)() / sizeof(T))) {
            return false;
        }
        const std::size_t nbytes = count * sizeof(T);
        void* p = _mm_malloc(nbytes, 64);
        if (!p) {
            return false;
        }
        if (zero_fill) {
            std::memset(p, 0, nbytes);
        }
        ptr_ = static_cast<T*>(p);
        count_ = count;
        return true;
    }

    void reset() noexcept {
        if (ptr_) {
            _mm_free(ptr_);
            ptr_ = nullptr;
            count_ = 0;
        }
    }

    T* data() noexcept { return ptr_; }
    const T* data() const noexcept { return ptr_; }
    std::size_t size() const noexcept { return count_; }
    std::size_t bytes() const noexcept { return count_ * sizeof(T); }

private:
    T* ptr_ = nullptr;
    std::size_t count_ = 0;
};

// Pure AVX-512F + AVX/SSE2 horizontal max across 16 FP32 lanes.
FPS_AVX512 inline float hmax512_ps(__m512 v) noexcept {
    const __m256 lo = _mm512_castps512_ps256(v);
    const __m256 hi = _mm512_extractf32x8_ps(v, 1);
    const __m256 m256 = _mm256_max_ps(lo, hi);
    const __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(m256), _mm256_extractf128_ps(m256, 1));
    const __m128 shuf = _mm_movehdup_ps(m128);
    const __m128 m2 = _mm_max_ps(m128, shuf);
    const __m128 hi2 = _mm_movehl_ps(shuf, m2);
    return _mm_cvtss_f32(_mm_max_ss(m2, hi2));
}

// Fast AVX-512F exp(x) for x <= 0 (matching int8_search_bench.cpp, max rel err ~2e-7).
FPS_AVX512 inline __m512 exp512(__m512 x) noexcept {
    x = _mm512_max_ps(x, _mm512_set1_ps(-87.0f));
    const __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504f)), 8);
    __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693359375f), x);
    r = _mm512_fnmadd_ps(n, _mm512_set1_ps(-2.12194440e-4f), r);
    __m512 y = _mm512_set1_ps(1.9875691500e-4f);
    y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(1.3981999507e-3f));
    y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(8.3334519073e-3f));
    y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(4.1665795894e-2f));
    y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(1.6666665459e-1f));
    y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(5.0000001201e-1f));
    y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(1.0f));
    y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(1.0f));
    return _mm512_scalef_ps(y, n);
}

// Quantize one 256-dim FP32 K vector -> signed int8 [-127, 127], exact int32 sum, FP32 scale.
// Returns false iff any input element is NaN/Inf. `dst_i8` must be 64-byte aligned.
FPS_AVX512 inline bool quantize_k_row_256(
    const float* src,
    int8_t* dst_i8,
    int32_t& k_sum_out,
    float& k_scale_out) noexcept {
    const __m512i exp_mask = _mm512_set1_epi32(0x7F800000);
    const __m512i abs_mask = _mm512_set1_epi32(0x7FFFFFFF);
    __m512 vmax = _mm512_setzero_ps();
    __mmask16 bad_any = 0;

    for (int d = 0; d < 256; d += 16) {
        const __m512 v = _mm512_loadu_ps(src + d);
        const __m512i vi = _mm512_castps_si512(v);
        bad_any = static_cast<__mmask16>(
            bad_any | _mm512_cmpeq_epi32_mask(_mm512_and_si512(vi, exp_mask), exp_mask));
        const __m512 av = _mm512_castsi512_ps(_mm512_and_si512(vi, abs_mask));
        vmax = _mm512_max_ps(vmax, av);
    }
    if (bad_any != 0) {
        return false;
    }

    const float amax = hmax512_ps(vmax);
    if (amax == 0.0f) {
        std::memset(dst_i8, 0, 256);
        k_sum_out = 0;
        k_scale_out = 0.0f;
        return true;
    }

    k_scale_out = amax / 127.0f;
    const float inv = 127.0f / amax;
    if (std::isfinite(inv)) {
        const __m512 vinv = _mm512_set1_ps(inv);
        const __m512i v127 = _mm512_set1_epi32(127);
        const __m512i vm127 = _mm512_set1_epi32(-127);
        __m512i vsum = _mm512_setzero_si512();
        for (int d = 0; d < 256; d += 16) {
            const __m512 x = _mm512_mul_ps(_mm512_loadu_ps(src + d), vinv);
            __m512i qi = _mm512_cvtps_epi32(x);
            qi = _mm512_max_epi32(vm127, _mm512_min_epi32(v127, qi));
            vsum = _mm512_add_epi32(vsum, qi);
            const __m128i qb = _mm512_cvtepi32_epi8(qi);
            _mm_store_si128(reinterpret_cast<__m128i*>(dst_i8 + d), qb);
        }
        k_sum_out = _mm512_reduce_add_epi32(vsum);
    } else {
        const double inv_d = 127.0 / static_cast<double>(amax);
        int32_t sum = 0;
        for (int d = 0; d < 256; ++d) {
            long q = std::lrint(static_cast<double>(src[d]) * inv_d);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            dst_i8[d] = static_cast<int8_t>(q);
            sum += static_cast<int32_t>(q);
        }
        k_sum_out = sum;
    }
    return true;
}

// Quantize one 256-dim FP32 Q vector -> unsigned uint8 (signed [-127, 127] + 128) and scaled q_scale.
// Returns false iff any input element is NaN/Inf or (amax / 127.0f) * attn_scale overflows.
FPS_AVX512 inline bool quantize_q_row_f32_256(
    const float* src,
    float attn_scale,
    uint8_t* dst_u8,
    float& q_scale_out) noexcept {
    const __m512i exp_mask = _mm512_set1_epi32(0x7F800000);
    const __m512i abs_mask = _mm512_set1_epi32(0x7FFFFFFF);
    __m512 vmax = _mm512_setzero_ps();
    __mmask16 bad_any = 0;

    for (int d = 0; d < 256; d += 16) {
        const __m512 v = _mm512_loadu_ps(src + d);
        const __m512i vi = _mm512_castps_si512(v);
        bad_any = static_cast<__mmask16>(
            bad_any | _mm512_cmpeq_epi32_mask(_mm512_and_si512(vi, exp_mask), exp_mask));
        const __m512 av = _mm512_castsi512_ps(_mm512_and_si512(vi, abs_mask));
        vmax = _mm512_max_ps(vmax, av);
    }
    if (bad_any != 0) {
        return false;
    }

    const float amax = hmax512_ps(vmax);
    if (amax == 0.0f) {
        std::memset(dst_u8, 128, 256);
        q_scale_out = 0.0f;
        return true;
    }

    const float qs = (amax / 127.0f) * attn_scale;
    if (!std::isfinite(qs)) {
        return false;
    }
    q_scale_out = qs;

    const float inv = 127.0f / amax;
    if (std::isfinite(inv)) {
        const __m512 vinv = _mm512_set1_ps(inv);
        const __m512i v127 = _mm512_set1_epi32(127);
        const __m512i vm127 = _mm512_set1_epi32(-127);
        const __m512i v128 = _mm512_set1_epi32(128);
        for (int d = 0; d < 256; d += 16) {
            const __m512 x = _mm512_mul_ps(_mm512_loadu_ps(src + d), vinv);
            __m512i qi = _mm512_cvtps_epi32(x);
            qi = _mm512_max_epi32(vm127, _mm512_min_epi32(v127, qi));
            qi = _mm512_add_epi32(qi, v128);
            const __m128i qb = _mm512_cvtepi32_epi8(qi);
            _mm_store_si128(reinterpret_cast<__m128i*>(dst_u8 + d), qb);
        }
    } else {
        const double inv_d = 127.0 / static_cast<double>(amax);
        for (int d = 0; d < 256; ++d) {
            long q = std::lrint(static_cast<double>(src[d]) * inv_d);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            dst_u8[d] = static_cast<uint8_t>(q + 128);
        }
    }
    return true;
}

// Quantize one 256-dim IEEE-754 binary16 (FP16) Q vector -> uint8 (+128) and scaled q_scale.
// If `dst_f32_opt` is non-null (64-byte aligned), also stores the decoded FP32 Q vector there.
FPS_AVX512 inline bool quantize_q_row_f16_256(
    const uint16_t* src_h,
    float attn_scale,
    uint8_t* dst_u8,
    float& q_scale_out,
    float* dst_f32_opt = nullptr) noexcept {
    alignas(64) float fbuf_local[256];
    float* fbuf = (dst_f32_opt != nullptr) ? dst_f32_opt : fbuf_local;
    const __m512i exp_mask = _mm512_set1_epi32(0x7F800000);
    const __m512i abs_mask = _mm512_set1_epi32(0x7FFFFFFF);
    __m512 vmax = _mm512_setzero_ps();
    __mmask16 bad_any = 0;

    for (int d = 0; d < 256; d += 16) {
        const __m256i h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_h + d));
        const __m512 v = _mm512_cvtph_ps(h);
        _mm512_store_ps(fbuf + d, v);
        const __m512i vi = _mm512_castps_si512(v);
        bad_any = static_cast<__mmask16>(
            bad_any | _mm512_cmpeq_epi32_mask(_mm512_and_si512(vi, exp_mask), exp_mask));
        const __m512 av = _mm512_castsi512_ps(_mm512_and_si512(vi, abs_mask));
        vmax = _mm512_max_ps(vmax, av);
    }
    if (bad_any != 0) {
        return false;
    }

    const float amax = hmax512_ps(vmax);
    if (amax == 0.0f) {
        std::memset(dst_u8, 128, 256);
        q_scale_out = 0.0f;
        return true;
    }

    const float qs = (amax / 127.0f) * attn_scale;
    if (!std::isfinite(qs)) {
        return false;
    }
    q_scale_out = qs;

    const float inv = 127.0f / amax;
    const __m512 vinv = _mm512_set1_ps(inv);
    const __m512i v127 = _mm512_set1_epi32(127);
    const __m512i vm127 = _mm512_set1_epi32(-127);
    const __m512i v128 = _mm512_set1_epi32(128);
    for (int d = 0; d < 256; d += 16) {
        const __m512 x = _mm512_mul_ps(_mm512_load_ps(fbuf + d), vinv);
        __m512i qi = _mm512_cvtps_epi32(x);
        qi = _mm512_max_epi32(vm127, _mm512_min_epi32(v127, qi));
        qi = _mm512_add_epi32(qi, v128);
        const __m128i qb = _mm512_cvtepi32_epi8(qi);
        _mm_store_si128(reinterpret_cast<__m128i*>(dst_u8 + d), qb);
    }
    return true;
}

// Reorder one 256-dim uint8 Q (signed int8 + 128) into Stage-2 Q4_0 dpbusd layout:
//   dst_reord[0..63]    = lo0123: Q4_0 blocks 0..3 elements [0..15]  (4 x 16B)
//   dst_reord[64..127]  = hi0123: Q4_0 blocks 0..3 elements [16..31] (4 x 16B)
//   dst_reord[128..191] = lo4567: Q4_0 blocks 4..7 elements [0..15]  (4 x 16B)
//   dst_reord[192..255] = hi4567: Q4_0 blocks 4..7 elements [16..31] (4 x 16B)
//   dst_lane_off[0..15]  = 8 * sum of the 8 signed int8 Q values landing in lane i of acc0123
//   dst_lane_off[16..31] = 8 * sum of the 8 signed int8 Q values landing in lane i of acc4567
inline void prepare_q_rerank_256(
    const uint8_t* q_u8,
    int8_t* dst_reord,
    int32_t* dst_lane_off) noexcept {
    int8_t* lo0123 = dst_reord;
    int8_t* hi0123 = dst_reord + 64;
    int8_t* lo4567 = dst_reord + 128;
    int8_t* hi4567 = dst_reord + 192;

    for (int b = 0; b < 4; ++b) {
        const uint8_t* src0 = q_u8 + static_cast<std::size_t>(b) * 32u;
        int8_t* dlo0 = lo0123 + static_cast<std::size_t>(b) * 16u;
        int8_t* dhi0 = hi0123 + static_cast<std::size_t>(b) * 16u;
        for (int j = 0; j < 16; ++j) {
            dlo0[j] = static_cast<int8_t>(static_cast<int>(src0[j]) - 128);
            dhi0[j] = static_cast<int8_t>(static_cast<int>(src0[j + 16]) - 128);
        }
        for (int qg = 0; qg < 4; ++qg) {
            int32_t s = 0;
            for (int m = 0; m < 4; ++m) {
                s += static_cast<int32_t>(dlo0[qg * 4 + m]);
                s += static_cast<int32_t>(dhi0[qg * 4 + m]);
            }
            dst_lane_off[b * 4 + qg] = s * 8;
        }

        const uint8_t* src1 = q_u8 + static_cast<std::size_t>(b + 4) * 32u;
        int8_t* dlo1 = lo4567 + static_cast<std::size_t>(b) * 16u;
        int8_t* dhi1 = hi4567 + static_cast<std::size_t>(b) * 16u;
        for (int j = 0; j < 16; ++j) {
            dlo1[j] = static_cast<int8_t>(static_cast<int>(src1[j]) - 128);
            dhi1[j] = static_cast<int8_t>(static_cast<int>(src1[j + 16]) - 128);
        }
        for (int qg = 0; qg < 4; ++qg) {
            int32_t s = 0;
            for (int m = 0; m < 4; ++m) {
                s += static_cast<int32_t>(dlo1[qg * 4 + m]);
                s += static_cast<int32_t>(dhi1[qg * 4 + m]);
            }
            dst_lane_off[16 + b * 4 + qg] = s * 8;
        }
    }
}

// Validate that all 32 cos/sin entries in an x15_krot::Turn are finite (no NaN/Inf).
FPS_AVX512 inline bool is_turn_finite(const x15_krot::Turn& tr) noexcept {
    const __m512i exp_mask = _mm512_set1_epi32(0x7F800000);
    __mmask16 bad = 0;
    for (int k = 0; k < 2; ++k) {
        const __m512i vc = _mm512_castps_si512(_mm512_load_ps(tr.c + 16 * k));
        const __m512i vs = _mm512_castps_si512(_mm512_load_ps(tr.s + 16 * k));
        bad = static_cast<__mmask16>(
            bad | _mm512_cmpeq_epi32_mask(_mm512_and_si512(vc, exp_mask), exp_mask));
        bad = static_cast<__mmask16>(
            bad | _mm512_cmpeq_epi32_mask(_mm512_and_si512(vs, exp_mask), exp_mask));
    }
    return bad == 0;
}

}  // namespace detail

class FastPageSearch {
public:
    using CpuCheckFn = bool (*)();
    using PageKFn = const uint8_t* (*)(void* ctx, int layer, int page_index);
    using PageTurnFn = const x15_krot::Turn* (*)(void* ctx, int layer, int page_index);

    FastPageSearch() = default;

    ~FastPageSearch() {
        shutdown();
    }

    FastPageSearch(const FastPageSearch&) = delete;
    FastPageSearch& operator=(const FastPageSearch&) = delete;

    // Runtime check for AVX-512F + AVX-512 VNNI + OS ZMM state support.
    static bool cpu_supports_avx512_vnni() noexcept {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
        int regs[4] = {0, 0, 0, 0};
        __cpuid(regs, 0);
        if (regs[0] < 7) {
            return false;
        }
        __cpuid(regs, 1);
        const uint32_t ecx1 = static_cast<uint32_t>(regs[2]);
        const bool has_osxsave = (ecx1 & (1u << 27)) != 0u;
        const bool has_avx     = (ecx1 & (1u << 28)) != 0u;
        const bool has_fma     = (ecx1 & (1u << 12)) != 0u;
        if (!has_osxsave || !has_avx || !has_fma) {
            return false;
        }
        const uint64_t xcr0 = static_cast<uint64_t>(_xgetbv(0));
        // OS must save/restore XMM(1), YMM(2), opmask(5), ZMM_Hi256(6), Hi16_ZMM(7) -> 0xE6.
        if ((xcr0 & 0xE6ULL) != 0xE6ULL) {
            return false;
        }
        __cpuidex(regs, 7, 0);
        const uint32_t ebx7 = static_cast<uint32_t>(regs[1]);
        const uint32_t ecx7 = static_cast<uint32_t>(regs[2]);
        const bool has_avx512f    = (ebx7 & (1u << 16)) != 0u;
        const bool has_avx512vnni = (ecx7 & (1u << 11)) != 0u;
        return has_avx512f && has_avx512vnni;
#elif defined(__x86_64__) || defined(__i386__)
        unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
        if (__get_cpuid_max(0, nullptr) < 7) {
            return false;
        }
        if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
            return false;
        }
        if ((ecx & (1u << 27)) == 0u || (ecx & (1u << 28)) == 0u || (ecx & (1u << 12)) == 0u) {
            return false;
        }
        unsigned int xlo = 0, xhi = 0;
        __asm__ __volatile__("xgetbv" : "=a"(xlo), "=d"(xhi) : "c"(0));
        if ((xlo & 0xE6u) != 0xE6u) {
            return false;
        }
        if (!__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) {
            return false;
        }
        return ((ebx & (1u << 16)) != 0u) && ((ecx & (1u << 11)) != 0u);
#else
        return false;
#endif
    }

    // Register (or clear with fn == nullptr) the per-page raw Q4_0 K source for Stage-2 rerank.
    // Rejected while a search is in flight.
    bool set_page_k_source(PageKFn fn, void* ctx, std::string& err) {
        err.clear();
        if (in_flight_) {
            err = "cannot call set_page_k_source() while a search is in flight";
            return false;
        }
        page_k_fn_ = fn;
        page_k_ctx_ = (fn != nullptr) ? ctx : nullptr;
        return true;
    }

    // Register (or clear with fn == nullptr) the per-page inverse Turn(-delta) source for Stage-2 rerank.
    // Returning nullptr for a page means no turn (exact Stage-2 R2 path).
    // Lifecycle matches set_page_k_source(): cleared by re-init() and shutdown(), rejected in flight.
    bool set_page_turn_source(PageTurnFn fn, void* ctx, std::string& err) {
        err.clear();
        if (in_flight_) {
            err = "cannot call set_page_turn_source() while a search is in flight";
            return false;
        }
        page_turn_fn_ = fn;
        page_turn_ctx_ = (fn != nullptr) ? ctx : nullptr;
        return true;
    }

    // Initialize, pre-allocate all 64-byte-aligned buffers, and launch worker threads.
    // Fails closed if CPU lacks AVX-512 VNNI or config is invalid.
    bool init(const Config& cfg, std::string& err, CpuCheckFn cpu_check_fn = nullptr) {
        err.clear();
        if (in_flight_) {
            err = "cannot call init() while a search is in flight";
            return false;
        }
        shutdown_impl(/*clear_k_source=*/initialized_);

        const CpuCheckFn check_fn = (cpu_check_fn != nullptr) ? cpu_check_fn : &cpu_supports_avx512_vnni;
        if (!check_fn()) {
            err = "CPU does not support required AVX-512 VNNI (AVX512F + AVX512_VNNI + OS ZMM state); no scalar fallback";
            return false;
        }

        if (cfg.n_layers <= 0) {
            err = "invalid config: n_layers must be > 0";
            return false;
        }
        if (cfg.n_head <= 0 || cfg.n_kv <= 0 || (cfg.n_head % cfg.n_kv) != 0) {
            err = "invalid config: n_head and n_kv must be > 0 with n_head % n_kv == 0";
            return false;
        }
        if (cfg.dim != 256) {
            err = "invalid config: dim must be 256 (got " + std::to_string(cfg.dim) + ")";
            return false;
        }
        if (!std::isfinite(cfg.scale)) {
            err = "invalid config: scale is non-finite";
            return false;
        }
        if (cfg.max_pages <= 0) {
            err = "invalid config: max_pages must be > 0";
            return false;
        }
        if (cfg.n_layers > 4096 || cfg.n_threads > 1024) {
            err = "invalid config: n_layers must be <= 4096 and n_threads <= 1024";
            return false;
        }
        if (cfg.n_threads <= 0) {
            err = "invalid config: n_threads must be > 0";
            return false;
        }
        if (cfg.spin_iters < 0) {
            err = "invalid config: spin_iters must be >= 0";
            return false;
        }
        if (cfg.rerank_pages != 0 && (cfg.rerank_pages < 8 || cfg.rerank_pages > 256)) {
            err = "invalid config: rerank_pages must be 0 or in [8, 256] (got " +
                  std::to_string(cfg.rerank_pages) + ")";
            return false;
        }

        const std::size_t nl = static_cast<std::size_t>(cfg.n_layers);
        const std::size_t nkv = static_cast<std::size_t>(cfg.n_kv);
        const std::size_t nh = static_cast<std::size_t>(cfg.n_head);
        const std::size_t dim = static_cast<std::size_t>(cfg.dim);
        const std::size_t mp = static_cast<std::size_t>(cfg.max_pages);
        const std::size_t mp_pad = (mp + 15u) & ~static_cast<std::size_t>(15u);
        const int eff_threads = (std::min)(cfg.n_threads, cfg.n_layers);

        // Overflow guard before allocating
        constexpr std::size_t kMaxSizeT = (std::numeric_limits<std::size_t>::max)();
        if (nl > kMaxSizeT / nkv || (nl * nkv) > kMaxSizeT / mp_pad ||
            (nl * nkv * mp) > kMaxSizeT / dim || nl > kMaxSizeT / nh ||
            (nl * nh) > kMaxSizeT / dim) {
            err = "invalid config: buffer size overflow";
            return false;
        }
        if (cfg.rerank_pages > 0) {
            const std::size_t rp = static_cast<std::size_t>(cfg.rerank_pages);
            if (nh > kMaxSizeT / (rp * 64u) || nh > kMaxSizeT / 256u) {
                err = "invalid config: rerank buffer size overflow";
                return false;
            }
        }

        cfg_ = cfg;
        eff_threads_ = eff_threads;
        stride_pages_ = mp_pad;
        max_pages_pad_ = mp_pad;
        gq_ = cfg.n_head / cfg.n_kv;

        // Pre-allocate all persistent storage (64-byte aligned, never reallocated)
        const std::size_t k_elems = nl * nkv * mp * dim;
        const std::size_t meta_elems = nl * nkv * mp_pad;
        const std::size_t q_elems = nl * nh * dim;

        if (!k_int8_.allocate(k_elems, /*zero_fill=*/false) ||
            !k_sum_.allocate(meta_elems, /*zero_fill=*/true) ||
            !k_scale_.allocate(meta_elems, /*zero_fill=*/true) ||
            !q_u8_.allocate(q_elems, /*zero_fill=*/false)) {
            shutdown_impl(/*clear_k_source=*/false);
            err = "allocation failed for 64-byte-aligned K/Q buffers";
            return false;
        }
        if (cfg.rerank_pages > 0) {
            if (!q_f32_.allocate(q_elems, /*zero_fill=*/false)) {
                shutdown_impl(/*clear_k_source=*/false);
                err = "allocation failed for 64-byte-aligned FP32 Q buffer";
                return false;
            }
        }

        q_scale_.assign(nl * nh, 0.0f);
        n_pages_.assign(nl, 0);
        add_tmp_sums_.assign(nkv, 0);
        add_tmp_scales_.assign(nkv, 0.0f);
        exclude_copy_.assign(nl * mp, static_cast<uint8_t>(0));
        cur_has_exclude_.assign(nl, static_cast<uint8_t>(0));
        internal_top_.assign(nl * mp, -1);
        internal_counts_.assign(nl, 0);

        // Pre-allocate per-worker scratch buffers (64-byte aligned, zero alloc during search)
        worker_work_.clear();
        worker_work_.resize(static_cast<std::size_t>(eff_threads_));
        const int head_block = (std::min)(gq_, 6);
        const std::size_t rp = static_cast<std::size_t>(cfg.rerank_pages);
        const std::size_t rp_pad = (rp + 15u) & ~static_cast<std::size_t>(15u);
        for (int t = 0; t < eff_threads_; ++t) {
            Work& w = worker_work_[static_cast<std::size_t>(t)];
            if (!w.a.allocate(static_cast<std::size_t>(head_block) * mp_pad, /*zero_fill=*/true) ||
                !w.s.allocate(mp_pad, /*zero_fill=*/true)) {
                shutdown_impl(/*clear_k_source=*/false);
                err = "allocation failed for worker scratch buffers";
                return false;
            }
            w.cand_idx.resize(mp);
            w.rank_idx.resize(mp);

            if (cfg.rerank_pages > 0) {
                if (!w.q_reord.allocate(nh * 256u, /*zero_fill=*/false) ||
                    !w.q_lane_off.allocate(nh * 32u, /*zero_fill=*/false) ||
                    !w.q_unhad.allocate(nh * 256u, /*zero_fill=*/false) ||
                    !w.q_rot_reord.allocate(static_cast<std::size_t>(head_block) * 256u, /*zero_fill=*/false) ||
                    !w.q_rot_off.allocate(static_cast<std::size_t>(head_block) * 32u, /*zero_fill=*/false) ||
                    !w.x_buf.allocate(nh * rp * 64u, /*zero_fill=*/false) ||
                    !w.m_tmp.allocate(static_cast<std::size_t>(head_block) * rp_pad, /*zero_fill=*/true)) {
                    shutdown_impl(/*clear_k_source=*/false);
                    err = "allocation failed for worker rerank scratch buffers";
                    return false;
                }
                w.stage1_mx.assign(nh, 0.0f);
                w.stage1_sum.assign(nh, 0.0f);
                w.top_pages.assign(rp, -1);
                w.page_k_ptrs.assign(rp, nullptr);
                w.page_turns.assign(rp, nullptr);
                w.pc_tmp.assign(rp, 0.0);
                w.rerank_score.assign(rp, 0.0);
                w.rerank_order.assign(rp, 0);
            }
        }

        // Launch fixed worker thread pool
        stopping_ = false;
        stop_atomic_.store(false, std::memory_order_relaxed);
        job_gen_ = 0;
        done_gen_ = 0;
        job_gen_atomic_.store(0, std::memory_order_relaxed);
        done_gen_atomic_.store(0, std::memory_order_relaxed);
        ticket_.store(static_cast<uint64_t>(cfg_.n_layers), std::memory_order_relaxed);  // generation 0, nothing left to claim
        done_layers_.store(0, std::memory_order_relaxed);
        worker_err_flag_.store(0, std::memory_order_relaxed);
        in_flight_ = false;
        cur_top_m_ = 0;

        try {
            workers_.reserve(static_cast<std::size_t>(eff_threads_));
            for (int t = 0; t < eff_threads_; ++t) {
                workers_.emplace_back(&FastPageSearch::worker_loop, this, t);
            }
        } catch (const std::exception& ex) {
            shutdown_impl(/*clear_k_source=*/false);
            err = std::string("failed to launch worker threads: ") + ex.what();
            return false;
        }

        initialized_ = true;
        return true;
    }

    void shutdown() noexcept {
        shutdown_impl(/*clear_k_source=*/true);
    }

    // Append one page's mean K (`float[n_kv * 256]`, head-major) to `layer`.
    bool add_page(int layer, const float* k_mean, std::string& err, int* out_page_idx = nullptr) {
        err.clear();
        if (!initialized_) {
            err = "FastPageSearch is not initialized";
            return false;
        }
        if (in_flight_) {
            err = "cannot call add_page() while a search is in flight";
            return false;
        }
        if (layer < 0 || layer >= cfg_.n_layers) {
            err = "add_page: layer out of range (" + std::to_string(layer) + ")";
            return false;
        }
        if (k_mean == nullptr) {
            err = "add_page: k_mean pointer is null";
            return false;
        }
        const int p = n_pages_[static_cast<std::size_t>(layer)];
        if (p >= cfg_.max_pages) {
            err = "add_page: page capacity overflow at layer " + std::to_string(layer) +
                  " (max_pages=" + std::to_string(cfg_.max_pages) + ")";
            return false;
        }

        // Quantize into aligned staging first so a non-finite head never leaves partial writes.
        alignas(64) int8_t tmp_q[256];
        const std::size_t nl_off = static_cast<std::size_t>(layer) * static_cast<std::size_t>(cfg_.n_kv);
        const std::size_t mp = static_cast<std::size_t>(cfg_.max_pages);
        const std::size_t pu = static_cast<std::size_t>(p);

        // Validate & quantize all KV heads into pre-allocated staging before updating n_pages_.
        for (int g = 0; g < cfg_.n_kv; ++g) {
            const float* src = k_mean + static_cast<std::size_t>(g) * 256u;
            if (!detail::quantize_k_row_256(src, tmp_q, add_tmp_sums_[static_cast<std::size_t>(g)],
                                            add_tmp_scales_[static_cast<std::size_t>(g)])) {
                err = "add_page: k_mean contains non-finite value (NaN/Inf) at layer=" +
                      std::to_string(layer) + " kv_head=" + std::to_string(g);
                return false;
            }
            int8_t* dst = k_int8_.data() + ((nl_off + static_cast<std::size_t>(g)) * mp + pu) * 256u;
            std::memcpy(dst, tmp_q, 256u);
        }
        for (int g = 0; g < cfg_.n_kv; ++g) {
            const std::size_t m_idx = (nl_off + static_cast<std::size_t>(g)) * stride_pages_ + pu;
            k_sum_.data()[m_idx] = add_tmp_sums_[static_cast<std::size_t>(g)];
            k_scale_.data()[m_idx] = add_tmp_scales_[static_cast<std::size_t>(g)];
        }
        n_pages_[static_cast<std::size_t>(layer)] = p + 1;
        if (out_page_idx != nullptr) {
            *out_page_idx = p;
        }
        return true;
    }

    // Replace an existing page's mean K (`float[n_kv * 256]`, head-major) in `layer`.
    // Thread-safe for concurrent calls on DIFFERENT layers (while no search/add/reset/init/shutdown is active).
    // Fail-closed and atomic: modifies nothing on error (range, in-flight, null, or NaN/Inf). Never throws.
    bool replace_page(int layer, int page, const float* k_mean, std::string& err) {
        err.clear();
        if (!initialized_) {
            err = "FastPageSearch is not initialized";
            return false;
        }
        if (in_flight_) {
            err = "cannot call replace_page() while a search is in flight";
            return false;
        }
        if (layer < 0 || layer >= cfg_.n_layers) {
            err = "replace_page: layer out of range (" + std::to_string(layer) + ")";
            return false;
        }
        const int cur_n = n_pages_[static_cast<std::size_t>(layer)];
        if (page < 0 || page >= cur_n) {
            err = "replace_page: page out of range (" + std::to_string(page) +
                  ", page_count=" + std::to_string(cur_n) + ")";
            return false;
        }
        if (k_mean == nullptr) {
            err = "replace_page: k_mean pointer is null";
            return false;
        }

        // Stage ALL KV heads locally before writing so a non-finite head leaves prior heads intact
        // and concurrent calls on distinct layers touch zero shared mutable state.
        const int nkv = cfg_.n_kv;
        alignas(64) int8_t stack_q[16 * 256];
        int32_t stack_sums[16];
        float stack_scales[16];
        detail::AlignedBuf<int8_t> heap_q;
        detail::AlignedBuf<int32_t> heap_sums;
        detail::AlignedBuf<float> heap_scales;

        int8_t* tmp_q = stack_q;
        int32_t* tmp_sums = stack_sums;
        float* tmp_scales = stack_scales;
        if (nkv > 16) {
            if (!heap_q.allocate(static_cast<std::size_t>(nkv) * 256u, /*zero_fill=*/false) ||
                !heap_sums.allocate(static_cast<std::size_t>(nkv), /*zero_fill=*/false) ||
                !heap_scales.allocate(static_cast<std::size_t>(nkv), /*zero_fill=*/false)) {
                err = "replace_page: temporary buffer allocation failed";
                return false;
            }
            tmp_q = heap_q.data();
            tmp_sums = heap_sums.data();
            tmp_scales = heap_scales.data();
        }

        for (int g = 0; g < nkv; ++g) {
            const float* src = k_mean + static_cast<std::size_t>(g) * 256u;
            int8_t* dst_tmp = tmp_q + static_cast<std::size_t>(g) * 256u;
            if (!detail::quantize_k_row_256(src, dst_tmp, tmp_sums[g], tmp_scales[g])) {
                err = "replace_page: k_mean contains non-finite value (NaN/Inf) at layer=" +
                      std::to_string(layer) + " kv_head=" + std::to_string(g);
                return false;
            }
        }

        const std::size_t nl_off = static_cast<std::size_t>(layer) * static_cast<std::size_t>(nkv);
        const std::size_t mp = static_cast<std::size_t>(cfg_.max_pages);
        const std::size_t pu = static_cast<std::size_t>(page);
        for (int g = 0; g < nkv; ++g) {
            int8_t* dst = k_int8_.data() + ((nl_off + static_cast<std::size_t>(g)) * mp + pu) * 256u;
            std::memcpy(dst, tmp_q + static_cast<std::size_t>(g) * 256u, 256u);
            const std::size_t m_idx = (nl_off + static_cast<std::size_t>(g)) * stride_pages_ + pu;
            k_sum_.data()[m_idx] = tmp_sums[g];
            k_scale_.data()[m_idx] = tmp_scales[g];
        }
        return true;
    }

    bool reset_pages(std::string& err) {
        err.clear();
        if (!initialized_) {
            err = "FastPageSearch is not initialized";
            return false;
        }
        if (in_flight_) {
            err = "cannot call reset_pages() while a search is in flight";
            return false;
        }
        std::fill(n_pages_.begin(), n_pages_.end(), 0);
        return true;
    }

    bool submit_f32(
        const float* q_all_layers,
        int top_m,
        const uint8_t* exclude_mask,
        int exclude_stride,
        std::string& err) {
        return submit_impl(q_all_layers, nullptr, top_m, exclude_mask, exclude_stride, nullptr, err);
    }

    bool submit_f16(
        const uint16_t* q_all_layers,
        int top_m,
        const uint8_t* exclude_mask,
        int exclude_stride,
        std::string& err) {
        return submit_impl(nullptr, q_all_layers, top_m, exclude_mask, exclude_stride, nullptr, err);
    }

    bool submit_f32_ptrs(
        const float* q_all_layers,
        int top_m,
        const uint8_t* const* exclude_per_layer,
        std::string& err) {
        return submit_impl(q_all_layers, nullptr, top_m, nullptr, 0, exclude_per_layer, err);
    }

    bool submit_f16_ptrs(
        const uint16_t* q_all_layers,
        int top_m,
        const uint8_t* const* exclude_per_layer,
        std::string& err) {
        return submit_impl(nullptr, q_all_layers, top_m, nullptr, 0, exclude_per_layer, err);
    }

    bool is_ready() const noexcept {
        return initialized_ && in_flight_ &&
               done_gen_atomic_.load(std::memory_order_acquire) >= job_gen_;
    }

    // Receive results of the active search.
    // `out_top`: `int[n_layers * top_m]` (rank-ordered; unfilled slots set to -1).
    // `out_counts`: optional `int[n_layers]` (returned count <= top_m per layer).
    bool wait(int* out_top, int* out_counts, std::string& err) {
        err.clear();
        if (!initialized_) {
            err = "FastPageSearch is not initialized";
            return false;
        }
        if (!in_flight_) {
            err = "wait() called without a matching submit()";
            return false;
        }
        if (out_top == nullptr) {
            err = "wait: out_top pointer is null";
            return false;
        }

        const uint64_t target = job_gen_;
        if (done_gen_atomic_.load(std::memory_order_acquire) < target) {
            for (int s = 0; s < cfg_.spin_iters; ++s) {
                _mm_pause();
                if (done_gen_atomic_.load(std::memory_order_acquire) >= target) {
                    break;
                }
            }
        }
        if (done_gen_atomic_.load(std::memory_order_acquire) < target) {
            std::unique_lock<std::mutex> lk(mtx_);
            cv_done_.wait(lk, [&]() { return done_gen_ >= target; });
        }

        in_flight_ = false;
        const int werr = worker_err_flag_.load(std::memory_order_acquire);
        if (werr != 0) {
            if (werr == kErrNullPageK) {
                err = "runtime error during rerank: page_k_source returned nullptr";
            } else if (werr == kErrNonFiniteKScale) {
                err = "runtime error during rerank: Q4_0 K block scale is non-finite (NaN/Inf)";
            } else if (werr == kErrNonFiniteTurn) {
                err = "runtime error during rerank: page_turn_source returned Turn with non-finite c/s";
            } else {
                err = "runtime error during search: non-finite attention logit or softmax denominator";
            }
            return false;
        }

        const std::size_t mp = static_cast<std::size_t>(cfg_.max_pages);
        const std::size_t tm = static_cast<std::size_t>(cur_top_m_);
        for (int L = 0; L < cfg_.n_layers; ++L) {
            const std::size_t lu = static_cast<std::size_t>(L);
            const int cnt = internal_counts_[lu];
            int* dst = out_top + lu * tm;
            const int* src = internal_top_.data() + lu * mp;
            for (int k = 0; k < cnt; ++k) {
                dst[k] = src[k];
            }
            for (int k = cnt; k < cur_top_m_; ++k) {
                dst[k] = -1;
            }
            if (out_counts != nullptr) {
                out_counts[lu] = cnt;
            }
        }
        return true;
    }

    bool search_f32(
        const float* q_all_layers,
        int top_m,
        const uint8_t* exclude_mask,
        int exclude_stride,
        int* out_top,
        int* out_counts,
        std::string& err) {
        if (!submit_f32(q_all_layers, top_m, exclude_mask, exclude_stride, err)) {
            return false;
        }
        return wait(out_top, out_counts, err);
    }

    bool search_f16(
        const uint16_t* q_all_layers,
        int top_m,
        const uint8_t* exclude_mask,
        int exclude_stride,
        int* out_top,
        int* out_counts,
        std::string& err) {
        if (!submit_f16(q_all_layers, top_m, exclude_mask, exclude_stride, err)) {
            return false;
        }
        return wait(out_top, out_counts, err);
    }

    bool is_initialized() const noexcept { return initialized_; }
    bool is_in_flight() const noexcept { return in_flight_; }
    const Config& config() const noexcept { return cfg_; }
    int max_pages() const noexcept { return initialized_ ? cfg_.max_pages : 0; }
    int effective_threads() const noexcept { return initialized_ ? eff_threads_ : 0; }

    int page_count(int layer) const noexcept {
        if (!initialized_ || layer < 0 || layer >= cfg_.n_layers) {
            return 0;
        }
        return n_pages_[static_cast<std::size_t>(layer)];
    }

    std::size_t total_allocated_bytes() const noexcept {
        if (!initialized_) {
            return 0;
        }
        std::size_t total = k_int8_.bytes() + k_sum_.bytes() + k_scale_.bytes() + q_u8_.bytes();
        if (cfg_.rerank_pages > 0) {
            total += q_f32_.bytes();
        }
        total += q_scale_.size() * sizeof(float);
        total += exclude_copy_.size() * sizeof(uint8_t);
        total += internal_top_.size() * sizeof(int);
        for (const auto& w : worker_work_) {
            total += w.a.bytes() + w.s.bytes() +
                     w.cand_idx.size() * sizeof(int) + w.rank_idx.size() * sizeof(int);
            if (cfg_.rerank_pages > 0) {
                total += w.q_reord.bytes() + w.q_lane_off.bytes() +
                         w.q_unhad.bytes() + w.q_rot_reord.bytes() + w.q_rot_off.bytes() +
                         w.x_buf.bytes() + w.m_tmp.bytes() +
                         w.stage1_mx.size() * sizeof(float) + w.stage1_sum.size() * sizeof(float) +
                         w.top_pages.size() * sizeof(int) + w.page_k_ptrs.size() * sizeof(const uint8_t*) +
                         w.page_turns.size() * sizeof(const x15_krot::Turn*) +
                         w.pc_tmp.size() * sizeof(double) + w.rerank_score.size() * sizeof(double) +
                         w.rerank_order.size() * sizeof(int);
            }
        }
        return total;
    }

    const int8_t* layer_k_int8(int layer, int kv_head) const noexcept {
        if (!initialized_ || layer < 0 || layer >= cfg_.n_layers || kv_head < 0 || kv_head >= cfg_.n_kv) {
            return nullptr;
        }
        const std::size_t idx =
            (static_cast<std::size_t>(layer) * static_cast<std::size_t>(cfg_.n_kv) +
             static_cast<std::size_t>(kv_head)) *
            static_cast<std::size_t>(cfg_.max_pages) * 256u;
        return k_int8_.data() + idx;
    }

    const int32_t* layer_k_sum(int layer, int kv_head) const noexcept {
        if (!initialized_ || layer < 0 || layer >= cfg_.n_layers || kv_head < 0 || kv_head >= cfg_.n_kv) {
            return nullptr;
        }
        const std::size_t idx =
            (static_cast<std::size_t>(layer) * static_cast<std::size_t>(cfg_.n_kv) +
             static_cast<std::size_t>(kv_head)) * stride_pages_;
        return k_sum_.data() + idx;
    }

    const float* layer_k_scale(int layer, int kv_head) const noexcept {
        if (!initialized_ || layer < 0 || layer >= cfg_.n_layers || kv_head < 0 || kv_head >= cfg_.n_kv) {
            return nullptr;
        }
        const std::size_t idx =
            (static_cast<std::size_t>(layer) * static_cast<std::size_t>(cfg_.n_kv) +
             static_cast<std::size_t>(kv_head)) * stride_pages_;
        return k_scale_.data() + idx;
    }

private:
    static constexpr int kErrNonFinite = 1;
    static constexpr int kErrNullPageK = 2;
    static constexpr int kErrNonFiniteKScale = 3;
    static constexpr int kErrNonFiniteTurn = 4;

    struct Work {
        // Stage-1 scratch
        detail::AlignedBuf<float> a;
        detail::AlignedBuf<float> s;
        std::vector<int> cand_idx;
        std::vector<int> rank_idx;

        // Stage-2 rerank + PageTurn scratch (allocated only when cfg_.rerank_pages > 0)
        std::vector<float> stage1_mx;
        std::vector<float> stage1_sum;
        std::vector<int> top_pages;
        std::vector<const uint8_t*> page_k_ptrs;
        std::vector<const x15_krot::Turn*> page_turns;
        detail::AlignedBuf<int8_t> q_reord;
        detail::AlignedBuf<int32_t> q_lane_off;
        detail::AlignedBuf<float> q_unhad;
        detail::AlignedBuf<int8_t> q_rot_reord;
        detail::AlignedBuf<int32_t> q_rot_off;
        detail::AlignedBuf<float> x_buf;
        detail::AlignedBuf<float> m_tmp;
        std::vector<double> pc_tmp;
        std::vector<double> rerank_score;
        std::vector<int> rerank_order;
    };

    void record_worker_error(int code) noexcept {
        int expected = 0;
        worker_err_flag_.compare_exchange_strong(expected, code, std::memory_order_relaxed);
    }

    void shutdown_impl(bool clear_k_source) noexcept {
        if (in_flight_) {
            // Wait for active workers to finish cleanly before tearing down buffers.
            const uint64_t target = job_gen_;
            std::unique_lock<std::mutex> lk(mtx_);
            cv_done_.wait(lk, [&]() { return done_gen_ >= target; });
            in_flight_ = false;
        }
        if (!workers_.empty()) {
            {
                std::lock_guard<std::mutex> lk(mtx_);
                stopping_ = true;
                stop_atomic_.store(true, std::memory_order_release);
            }
            cv_work_.notify_all();
            for (auto& th : workers_) {
                if (th.joinable()) {
                    th.join();
                }
            }
            workers_.clear();
        }
        initialized_ = false;
        if (clear_k_source) {
            page_k_fn_ = nullptr;
            page_k_ctx_ = nullptr;
            page_turn_fn_ = nullptr;
            page_turn_ctx_ = nullptr;
        }
        k_int8_.reset();
        k_sum_.reset();
        k_scale_.reset();
        q_u8_.reset();
        q_f32_.reset();
        q_scale_.clear();
        n_pages_.clear();
        add_tmp_sums_.clear();
        add_tmp_scales_.clear();
        exclude_copy_.clear();
        cur_has_exclude_.clear();
        internal_top_.clear();
        internal_counts_.clear();
        worker_work_.clear();
    }

    bool submit_impl(
        const float* q_f32,
        const uint16_t* q_f16,
        int top_m,
        const uint8_t* exclude_flat,
        int exclude_stride,
        const uint8_t* const* exclude_ptrs,
        std::string& err) {
        err.clear();
        if (!initialized_) {
            err = "FastPageSearch is not initialized";
            return false;
        }
        if (in_flight_) {
            err = "double submit: a previous search is still in flight (call wait() first)";
            return false;
        }
        if (q_f32 == nullptr && q_f16 == nullptr) {
            err = "submit: query pointer Q is null";
            return false;
        }
        if (top_m <= 0) {
            err = "submit: top_m must be > 0 (got " + std::to_string(top_m) + ")";
            return false;
        }
        if (cfg_.rerank_pages > 0) {
            if (page_k_fn_ == nullptr) {
                err = "submit: rerank_pages > 0 requires set_page_k_source() to be set";
                return false;
            }
            if (top_m > cfg_.rerank_pages) {
                err = "submit: top_m (" + std::to_string(top_m) +
                      ") exceeds rerank_pages (" + std::to_string(cfg_.rerank_pages) + ")";
                return false;
            }
        }
        if (exclude_flat != nullptr) {
            if (exclude_stride < 0) {
                err = "submit: exclude_stride must be >= 0";
                return false;
            }
            for (int L = 0; L < cfg_.n_layers; ++L) {
                const int n_p = n_pages_[static_cast<std::size_t>(L)];
                if (n_p > exclude_stride) {
                    err = "submit: exclude_stride (" + std::to_string(exclude_stride) +
                          ") < page_count(" + std::to_string(L) + ")=" + std::to_string(n_p);
                    return false;
                }
            }
        }

        // Validate & quantize Q synchronously so caller buffers are immediately free and
        // non-finite queries fail closed before waking workers.
        const std::size_t total_heads =
            static_cast<std::size_t>(cfg_.n_layers) * static_cast<std::size_t>(cfg_.n_head);
        const bool save_q_f32 = (cfg_.rerank_pages > 0 && page_turn_fn_ != nullptr);
        for (std::size_t h_abs = 0; h_abs < total_heads; ++h_abs) {
            uint8_t* dst_u8 = q_u8_.data() + h_abs * 256u;
            float* dst_f32 = save_q_f32 ? (q_f32_.data() + h_abs * 256u) : nullptr;
            float& dst_qs = q_scale_[h_abs];
            bool ok_q = false;
            if (q_f32 != nullptr) {
                const float* src_q = q_f32 + h_abs * 256u;
                ok_q = detail::quantize_q_row_f32_256(src_q, cfg_.scale, dst_u8, dst_qs);
                if (ok_q && dst_f32 != nullptr) {
                    std::memcpy(dst_f32, src_q, 256u * sizeof(float));
                }
            } else {
                ok_q = detail::quantize_q_row_f16_256(q_f16 + h_abs * 256u, cfg_.scale, dst_u8, dst_qs, dst_f32);
            }
            if (!ok_q) {
                const int err_l = static_cast<int>(h_abs / static_cast<std::size_t>(cfg_.n_head));
                const int err_h = static_cast<int>(h_abs % static_cast<std::size_t>(cfg_.n_head));
                err = "submit: query Q contains non-finite value (NaN/Inf) or scale overflow at layer=" +
                      std::to_string(err_l) + " head=" + std::to_string(err_h);
                return false;
            }
        }

        // Copy exclusion masks into pre-allocated internal buffer (decouples caller memory lifetime).
        const std::size_t mp = static_cast<std::size_t>(cfg_.max_pages);
        for (int L = 0; L < cfg_.n_layers; ++L) {
            const std::size_t lu = static_cast<std::size_t>(L);
            const int n_p = n_pages_[lu];
            const uint8_t* src_ex = nullptr;
            if (exclude_flat != nullptr) {
                src_ex = exclude_flat + lu * static_cast<std::size_t>(exclude_stride);
            } else if (exclude_ptrs != nullptr) {
                src_ex = exclude_ptrs[lu];
            }
            if (src_ex != nullptr && n_p > 0) {
                std::memcpy(exclude_copy_.data() + lu * mp, src_ex, static_cast<std::size_t>(n_p));
                cur_has_exclude_[lu] = 1u;
            } else {
                cur_has_exclude_[lu] = 0u;
            }
        }

        cur_top_m_ = top_m;
        done_layers_.store(0, std::memory_order_relaxed);
        worker_err_flag_.store(0, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(mtx_);
            ++job_gen_;
            // The generation and the next layer travel in ONE atomic word. A worker that is late leaving the previous
            // search may claim layer 0 of this one; it must then report THIS generation as done, not the one it woke for.
            ticket_.store(job_gen_ << kTicketLayerBits, std::memory_order_release);
            job_gen_atomic_.store(job_gen_, std::memory_order_release);
        }
        cv_work_.notify_all();
        in_flight_ = true;
        return true;
    }

    void worker_loop(int tid) noexcept {
        uint64_t seen_gen = 0;
        Work& w = worker_work_[static_cast<std::size_t>(tid)];

        for (;;) {
            uint64_t cur = job_gen_atomic_.load(std::memory_order_acquire);
            if (cur == seen_gen && !stop_atomic_.load(std::memory_order_acquire)) {
                for (int s = 0; s < cfg_.spin_iters; ++s) {
                    _mm_pause();
                    cur = job_gen_atomic_.load(std::memory_order_acquire);
                    if (cur != seen_gen || stop_atomic_.load(std::memory_order_acquire)) {
                        break;
                    }
                }
            }
            if (cur == seen_gen && !stop_atomic_.load(std::memory_order_acquire)) {
                std::unique_lock<std::mutex> lk(mtx_);
                cv_work_.wait(lk, [&]() { return job_gen_ != seen_gen || stopping_; });
                if (stopping_) {
                    return;
                }
                cur = job_gen_;
            } else if (stop_atomic_.load(std::memory_order_acquire)) {
                return;
            }

            seen_gen = cur;

            for (;;) {
                const uint64_t ticket = ticket_.fetch_add(1, std::memory_order_acq_rel);
                const int L = static_cast<int>(ticket & kTicketLayerMask);
                if (L >= cfg_.n_layers) {
                    break;
                }
                const uint64_t claimed_gen = ticket >> kTicketLayerBits;  // can be newer than `seen_gen`
                run_layer(L, w);
                const int finished = done_layers_.fetch_add(1, std::memory_order_acq_rel) + 1;
                if (finished == cfg_.n_layers) {
                    std::lock_guard<std::mutex> lk(mtx_);
                    if (claimed_gen > done_gen_) {
                        done_gen_ = claimed_gen;
                    }
                    done_gen_atomic_.store(done_gen_, std::memory_order_release);
                    cv_done_.notify_one();
                }
            }
        }
    }

    // Softmax over [0, n_cand) stored in `w.a` (stride `n_cand_pad`) for `hb` heads,
    // accumulating into `w.s`. Uses exact AVX-512 tail masking and non-finite check.
    // When SaveStats == true, records per-head Stage-1 max and sum for Stage-2 rest[h].
    template <bool SaveStats>
    FPS_AVX512 bool accumulate_softmax_block(
        Work& w,
        const float* mx,
        int hb,
        int n_cand,
        int n_cand_pad,
        int h_loc_base) noexcept {
        const int n_full = n_cand & ~15;
        const int rem = n_cand & 15;
        const __mmask16 tail_mask =
            (rem > 0) ? static_cast<__mmask16>((1u << rem) - 1u) : static_cast<__mmask16>(0xFFFFu);
        const __m512i exp_mask = _mm512_set1_epi32(0x7F800000);
        float* s_ptr = w.s.data();

        for (int h = 0; h < hb; ++h) {
            if (!std::isfinite(mx[h])) {
                return false;
            }
            float* a = w.a.data() + static_cast<std::size_t>(h) * static_cast<std::size_t>(n_cand_pad);
            const __m512 mm = _mm512_set1_ps(mx[h]);
            __m512 sum = _mm512_setzero_ps();
            __mmask16 bad_any = 0;

            for (int ci = 0; ci < n_full; ci += 16) {
                const __m512 av = _mm512_load_ps(a + ci);
                const __m512i ai = _mm512_castps_si512(av);
                bad_any = static_cast<__mmask16>(
                    bad_any | _mm512_cmpeq_epi32_mask(_mm512_and_si512(ai, exp_mask), exp_mask));
                const __m512 e = detail::exp512(_mm512_sub_ps(av, mm));
                _mm512_store_ps(a + ci, e);
                sum = _mm512_add_ps(sum, e);
            }
            if (n_full < n_cand) {
                const __m512 av = _mm512_load_ps(a + n_full);
                const __m512i ai = _mm512_castps_si512(av);
                bad_any = static_cast<__mmask16>(
                    bad_any |
                    (_mm512_cmpeq_epi32_mask(_mm512_and_si512(ai, exp_mask), exp_mask) & tail_mask));
                const __m512 diff = _mm512_maskz_sub_ps(tail_mask, av, mm);
                const __m512 e = _mm512_maskz_mov_ps(tail_mask, detail::exp512(diff));
                _mm512_store_ps(a + n_full, e);
                sum = _mm512_add_ps(sum, e);
            }
            if (bad_any != 0) {
                return false;
            }
            const float sum_scalar = _mm512_reduce_add_ps(sum);
            if (!std::isfinite(sum_scalar) || sum_scalar <= 0.0f) {
                return false;
            }
            if constexpr (SaveStats) {
                const std::size_t h_idx = static_cast<std::size_t>(h_loc_base + h);
                w.stage1_mx[h_idx] = mx[h];
                w.stage1_sum[h_idx] = sum_scalar;
            }
            const __m512 inv = _mm512_set1_ps(1.0f / sum_scalar);
            for (int ci = 0; ci < n_cand_pad; ci += 16) {
                _mm512_store_ps(
                    s_ptr + ci,
                    _mm512_fmadd_ps(_mm512_load_ps(a + ci), inv, _mm512_load_ps(s_ptr + ci)));
            }
        }
        return true;
    }

    // Stage-2 rerank over `K_cand` Stage-1-ranked pages stored in `w.top_pages[0..K_cand-1]`.
    FPS_AVX512 void run_layer_rerank(int L, Work& w, int n_cand, int K_cand) noexcept {
        const std::size_t lu = static_cast<std::size_t>(L);
        const std::size_t mp = static_cast<std::size_t>(cfg_.max_pages);
        const std::size_t nl_kv = lu * static_cast<std::size_t>(cfg_.n_kv);
        const std::size_t nl_h = lu * static_cast<std::size_t>(cfg_.n_head);
        const std::size_t row_bytes = static_cast<std::size_t>(cfg_.n_kv) * 144u;
        const std::size_t ku = static_cast<std::size_t>(K_cand);

        // 1. Fetch all K_cand raw Q4_0 page pointers (fail closed on nullptr) and optional Turn(-delta) pointers.
        bool any_no_turn = false;
        bool any_turn = false;
        for (int r = 0; r < K_cand; ++r) {
            const int pid = w.top_pages[static_cast<std::size_t>(r)];
            const uint8_t* pk = page_k_fn_(page_k_ctx_, L, pid);
            if (pk == nullptr) {
                record_worker_error(kErrNullPageK);
                return;
            }
            w.page_k_ptrs[static_cast<std::size_t>(r)] = pk;

            const x15_krot::Turn* tr = nullptr;
            if (page_turn_fn_ != nullptr) {
                tr = page_turn_fn_(page_turn_ctx_, L, pid);
                if (tr != nullptr && !detail::is_turn_finite(*tr)) {
                    record_worker_error(kErrNonFiniteTurn);
                    return;
                }
            }
            w.page_turns[static_cast<std::size_t>(r)] = tr;
            if (tr == nullptr) {
                any_no_turn = true;
            } else {
                any_turn = true;
            }
        }

        // 2. Prepare unrotated Stage-2 Q (when any page has tr == nullptr) and un-Hadamardized Q (when any tr != nullptr).
        if (any_no_turn) {
            for (int h_loc = 0; h_loc < cfg_.n_head; ++h_loc) {
                const std::size_t hu = static_cast<std::size_t>(h_loc);
                detail::prepare_q_rerank_256(
                    q_u8_.data() + (nl_h + hu) * 256u,
                    w.q_reord.data() + hu * 256u,
                    w.q_lane_off.data() + hu * 32u);
            }
        }
        if (any_turn) {
            for (int h_loc = 0; h_loc < cfg_.n_head; ++h_loc) {
                const std::size_t hu = static_cast<std::size_t>(h_loc);
                const float* qsrc = q_f32_.data() + (nl_h + hu) * 256u;
                float* qdst = w.q_unhad.data() + hu * 256u;
                __m512 v[16];
                for (int k = 0; k < 16; ++k) {
                    v[k] = _mm512_load_ps(qsrc + 16 * k);
                }
                x15_krot::avx512::hadamard(v);
                for (int k = 0; k < 16; ++k) {
                    _mm512_store_ps(qdst + 16 * k, v[k]);
                }
            }
        }

        // 3. Compute exact-token Q4_0 dot products x[h][r][tok] for all K_cand pages x 64 tokens x n_head.
        //    Page-outer loop keeps each 36 KiB page L1/L2 resident so each page is streamed from RAM once.
        const __m512i mask0f = _mm512_set1_epi32(0x0F0F0F0F);
        const __m128i exp16_mask = _mm_set1_epi16(static_cast<short>(0x7C00));
        const __m512i idx0123_4x = _mm512_setr_epi32(
            0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
        const __m512i idx4567_4x = _mm512_setr_epi32(
            4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7);

        for (int r = 0; r < K_cand; ++r) {
            const uint8_t* page_k = w.page_k_ptrs[static_cast<std::size_t>(r)];
            const x15_krot::Turn* tr = w.page_turns[static_cast<std::size_t>(r)];
            for (int g = 0; g < cfg_.n_kv; ++g) {
                const std::size_t g_off = static_cast<std::size_t>(g) * 144u;
                for (int h0 = 0; h0 < gq_; h0 += 6) {
                    const int hb = (std::min)(6, gq_ - h0);
                    const int h_loc_base = g * gq_ + h0;

                    __m512i q_lo0[6], q_hi0[6], q_lo1[6], q_hi1[6];
                    const int32_t* qoff0[6];
                    const int32_t* qoff1[6];
                    float qs[6];
                    float* x_dst[6];

                    if (tr == nullptr) {
                        for (int h = 0; h < hb; ++h) {
                            const std::size_t hl = static_cast<std::size_t>(h_loc_base + h);
                            const int8_t* qr = w.q_reord.data() + hl * 256u;
                            q_lo0[h] = _mm512_load_si512(qr);
                            q_hi0[h] = _mm512_load_si512(qr + 64);
                            q_lo1[h] = _mm512_load_si512(qr + 128);
                            q_hi1[h] = _mm512_load_si512(qr + 192);
                            const int32_t* qo = w.q_lane_off.data() + hl * 32u;
                            qoff0[h] = qo;
                            qoff1[h] = qo + 16;
                            qs[h] = q_scale_[nl_h + hl];
                            x_dst[h] = w.x_buf.data() + (hl * ku + static_cast<std::size_t>(r)) * 64u;
                        }
                    } else {
                        alignas(64) float q_rot_f32[256];
                        alignas(64) uint8_t q_rot_u8[256];
                        for (int h = 0; h < hb; ++h) {
                            const std::size_t hl = static_cast<std::size_t>(h_loc_base + h);
                            const float* qu = w.q_unhad.data() + hl * 256u;
                            __m512 v[16];
                            for (int k = 0; k < 16; ++k) {
                                v[k] = _mm512_load_ps(qu + 16 * k);
                            }
                            x15_krot::avx512::turn(v, *tr);
                            x15_krot::avx512::hadamard(v);
                            for (int k = 0; k < 16; ++k) {
                                _mm512_store_ps(q_rot_f32 + 16 * k, v[k]);
                            }
                            if (!detail::quantize_q_row_f32_256(q_rot_f32, cfg_.scale, q_rot_u8, qs[h])) {
                                record_worker_error(kErrNonFinite);
                                return;
                            }
                            int8_t* qr = w.q_rot_reord.data() + static_cast<std::size_t>(h) * 256u;
                            int32_t* qo = w.q_rot_off.data() + static_cast<std::size_t>(h) * 32u;
                            detail::prepare_q_rerank_256(q_rot_u8, qr, qo);
                            q_lo0[h] = _mm512_load_si512(qr);
                            q_hi0[h] = _mm512_load_si512(qr + 64);
                            q_lo1[h] = _mm512_load_si512(qr + 128);
                            q_hi1[h] = _mm512_load_si512(qr + 192);
                            qoff0[h] = qo;
                            qoff1[h] = qo + 16;
                            x_dst[h] = w.x_buf.data() + (hl * ku + static_cast<std::size_t>(r)) * 64u;
                        }
                    }

                    if (hb == 6) {
                        for (int tok = 0; tok < 64; ++tok) {
                            const uint8_t* kh = page_k + static_cast<std::size_t>(tok) * row_bytes + g_off;
                            if (tok + 2 < 64) {
                                const uint8_t* kp = kh + 2u * row_bytes;
                                _mm_prefetch(reinterpret_cast<const char*>(kp), _MM_HINT_T0);
                                _mm_prefetch(reinterpret_cast<const char*>(kp + 64), _MM_HINT_T0);
                                _mm_prefetch(reinterpret_cast<const char*>(kp + 128), _MM_HINT_T0);
                            }

                            alignas(16) uint16_t d16[8];
                            std::memcpy(&d16[0], kh + 0 * 18, 2);
                            std::memcpy(&d16[1], kh + 1 * 18, 2);
                            std::memcpy(&d16[2], kh + 2 * 18, 2);
                            std::memcpy(&d16[3], kh + 3 * 18, 2);
                            std::memcpy(&d16[4], kh + 4 * 18, 2);
                            std::memcpy(&d16[5], kh + 5 * 18, 2);
                            std::memcpy(&d16[6], kh + 6 * 18, 2);
                            std::memcpy(&d16[7], kh + 7 * 18, 2);
                            const __m128i d_h = _mm_load_si128(reinterpret_cast<const __m128i*>(d16));
                            if (_mm_movemask_epi8(_mm_cmpeq_epi16(_mm_and_si128(d_h, exp16_mask), exp16_mask)) != 0) {
                                record_worker_error(kErrNonFiniteKScale);
                                return;
                            }
                            const __m512 d_all = _mm512_castps256_ps512(_mm256_cvtph_ps(d_h));
                            const __m512 d0123_4x = _mm512_permutexvar_ps(idx0123_4x, d_all);
                            const __m512 d4567_4x = _mm512_permutexvar_ps(idx4567_4x, d_all);

                            const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kh + 0 * 18 + 2));
                            const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kh + 1 * 18 + 2));
                            const __m128i b2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kh + 2 * 18 + 2));
                            const __m128i b3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kh + 3 * 18 + 2));
                            const __m256i b01 = _mm256_inserti128_si256(_mm256_castsi128_si256(b0), b1, 1);
                            const __m256i b23 = _mm256_inserti128_si256(_mm256_castsi128_si256(b2), b3, 1);
                            const __m512i raw0123 = _mm512_inserti64x4(_mm512_castsi256_si512(b01), b23, 1);

                            const __m128i b4 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kh + 4 * 18 + 2));
                            const __m128i b5 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kh + 5 * 18 + 2));
                            const __m128i b6 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kh + 6 * 18 + 2));
                            const __m128i b7 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kh + 7 * 18 + 2));
                            const __m256i b45 = _mm256_inserti128_si256(_mm256_castsi128_si256(b4), b5, 1);
                            const __m256i b67 = _mm256_inserti128_si256(_mm256_castsi128_si256(b6), b7, 1);
                            const __m512i raw4567 = _mm512_inserti64x4(_mm512_castsi256_si512(b45), b67, 1);

                            const __m512i lo0123 = _mm512_and_si512(raw0123, mask0f);
                            const __m512i hi0123 = _mm512_and_si512(_mm512_srli_epi32(raw0123, 4), mask0f);
                            const __m512i lo4567 = _mm512_and_si512(raw4567, mask0f);
                            const __m512i hi4567 = _mm512_and_si512(_mm512_srli_epi32(raw4567, 4), mask0f);

                            const __m512i z0 = _mm512_setzero_si512();
                            for (int h = 0; h < 6; ++h) {
                                __m512i a0 = _mm512_dpbusd_epi32(z0, lo0123, q_lo0[h]);
                                a0 = _mm512_dpbusd_epi32(a0, hi0123, q_hi0[h]);
                                a0 = _mm512_sub_epi32(a0, _mm512_load_si512(qoff0[h]));
                                __m512 f = _mm512_mul_ps(_mm512_cvtepi32_ps(a0), d0123_4x);

                                __m512i a1 = _mm512_dpbusd_epi32(z0, lo4567, q_lo1[h]);
                                a1 = _mm512_dpbusd_epi32(a1, hi4567, q_hi1[h]);
                                a1 = _mm512_sub_epi32(a1, _mm512_load_si512(qoff1[h]));
                                f = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a1), d4567_4x, f);

                                x_dst[h][tok] = _mm512_reduce_add_ps(f) * qs[h];
                            }
                        }
                    } else {
                        for (int tok = 0; tok < 64; ++tok) {
                            const uint8_t* kh = page_k + static_cast<std::size_t>(tok) * row_bytes + g_off;
                            alignas(16) uint16_t d16[8];
                            for (int b = 0; b < 8; ++b) {
                                std::memcpy(&d16[b], kh + static_cast<std::size_t>(b) * 18u, 2);
                            }
                            const __m128i d_h = _mm_load_si128(reinterpret_cast<const __m128i*>(d16));
                            if (_mm_movemask_epi8(_mm_cmpeq_epi16(_mm_and_si128(d_h, exp16_mask), exp16_mask)) != 0) {
                                record_worker_error(kErrNonFiniteKScale);
                                return;
                            }
                            const __m512 d_all = _mm512_castps256_ps512(_mm256_cvtph_ps(d_h));
                            const __m512 d0123_4x = _mm512_permutexvar_ps(idx0123_4x, d_all);
                            const __m512 d4567_4x = _mm512_permutexvar_ps(idx4567_4x, d_all);

                            const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kh + 0 * 18 + 2));
                            const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kh + 1 * 18 + 2));
                            const __m128i b2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kh + 2 * 18 + 2));
                            const __m128i b3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kh + 3 * 18 + 2));
                            const __m256i b01 = _mm256_inserti128_si256(_mm256_castsi128_si256(b0), b1, 1);
                            const __m256i b23 = _mm256_inserti128_si256(_mm256_castsi128_si256(b2), b3, 1);
                            const __m512i raw0123 = _mm512_inserti64x4(_mm512_castsi256_si512(b01), b23, 1);

                            const __m128i b4 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kh + 4 * 18 + 2));
                            const __m128i b5 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kh + 5 * 18 + 2));
                            const __m128i b6 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kh + 6 * 18 + 2));
                            const __m128i b7 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kh + 7 * 18 + 2));
                            const __m256i b45 = _mm256_inserti128_si256(_mm256_castsi128_si256(b4), b5, 1);
                            const __m256i b67 = _mm256_inserti128_si256(_mm256_castsi128_si256(b6), b7, 1);
                            const __m512i raw4567 = _mm512_inserti64x4(_mm512_castsi256_si512(b45), b67, 1);

                            const __m512i lo0123 = _mm512_and_si512(raw0123, mask0f);
                            const __m512i hi0123 = _mm512_and_si512(_mm512_srli_epi32(raw0123, 4), mask0f);
                            const __m512i lo4567 = _mm512_and_si512(raw4567, mask0f);
                            const __m512i hi4567 = _mm512_and_si512(_mm512_srli_epi32(raw4567, 4), mask0f);

                            const __m512i z0 = _mm512_setzero_si512();
                            for (int h = 0; h < hb; ++h) {
                                __m512i a0 = _mm512_dpbusd_epi32(z0, lo0123, q_lo0[h]);
                                a0 = _mm512_dpbusd_epi32(a0, hi0123, q_hi0[h]);
                                a0 = _mm512_sub_epi32(a0, _mm512_load_si512(qoff0[h]));
                                __m512 f = _mm512_mul_ps(_mm512_cvtepi32_ps(a0), d0123_4x);

                                __m512i a1 = _mm512_dpbusd_epi32(z0, lo4567, q_lo1[h]);
                                a1 = _mm512_dpbusd_epi32(a1, hi4567, q_hi1[h]);
                                a1 = _mm512_sub_epi32(a1, _mm512_load_si512(qoff1[h]));
                                f = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a1), d4567_4x, f);

                                x_dst[h][tok] = _mm512_reduce_add_ps(f) * qs[h];
                            }
                        }
                    }
                }
            }
        }

        // 4. Per-head pc[r, h], rest[h] (from Stage-1 max/sum minus top K_cand), and S[r] accumulation.
        std::fill_n(w.rerank_score.data(), ku, 0.0);

        const bool has_rest = (n_cand > K_cand);
        const int K_cand_pad = (K_cand + 15) & ~15;
        const int k_full = K_cand & ~15;
        const int k_rem = K_cand & 15;
        const __mmask16 k_tail_mask =
            (k_rem > 0) ? static_cast<__mmask16>((1u << k_rem) - 1u) : static_cast<__mmask16>(0xFFFFu);
        const __m512i exp_mask = _mm512_set1_epi32(0x7F800000);

        for (int g = 0; g < cfg_.n_kv; ++g) {
            const std::size_t lg = nl_kv + static_cast<std::size_t>(g);
            const int8_t* kg = k_int8_.data() + lg * mp * 256u;
            const int32_t* ks = k_sum_.data() + lg * stride_pages_;
            const float* kc = k_scale_.data() + lg * stride_pages_;
            const std::size_t q_h_base = nl_h + static_cast<std::size_t>(g * gq_);

            for (int h0 = 0; h0 < gq_; h0 += 6) {
                const int hb = (std::min)(6, gq_ - h0);
                const int h_loc_base = g * gq_ + h0;

                // Recompute Stage-1 mean logits m[p, h] only for the K_cand pages when rest[h] is non-empty.
                if (has_rest) {
                    __m512i q0[6], q1[6], q2[6], q3[6];
                    float qs[6];
                    for (int h = 0; h < hb; ++h) {
                        const uint8_t* qh = q_u8_.data() + (q_h_base + static_cast<std::size_t>(h0 + h)) * 256u;
                        q0[h] = _mm512_load_si512(qh);
                        q1[h] = _mm512_load_si512(qh + 64);
                        q2[h] = _mm512_load_si512(qh + 128);
                        q3[h] = _mm512_load_si512(qh + 192);
                        qs[h] = q_scale_[q_h_base + static_cast<std::size_t>(h0 + h)];
                    }
                    const __m512i z0 = _mm512_setzero_si512();
                    float* m_base = w.m_tmp.data();
                    const std::size_t kp_u = static_cast<std::size_t>(K_cand_pad);
                    for (int r = 0; r < K_cand; ++r) {
                        const int p = w.top_pages[static_cast<std::size_t>(r)];
                        const int8_t* k = kg + static_cast<std::size_t>(p) * 256u;
                        const __m512i k0 = _mm512_load_si512(k);
                        const __m512i k1 = _mm512_load_si512(k + 64);
                        const __m512i k2 = _mm512_load_si512(k + 128);
                        const __m512i k3 = _mm512_load_si512(k + 192);
                        const int32_t off = 128 * ks[p];
                        const float ksc = kc[p];
                        for (int h = 0; h < hb; ++h) {
                            __m512i acc = _mm512_dpbusd_epi32(z0, q0[h], k0);
                            acc = _mm512_dpbusd_epi32(acc, q1[h], k1);
                            acc = _mm512_dpbusd_epi32(acc, q2[h], k2);
                            acc = _mm512_dpbusd_epi32(acc, q3[h], k3);
                            const float v = static_cast<float>(_mm512_reduce_add_epi32(acc) - off) * ksc * qs[h];
                            m_base[static_cast<std::size_t>(h) * kp_u + static_cast<std::size_t>(r)] = v;
                        }
                    }
                }

                for (int h = 0; h < hb; ++h) {
                    const std::size_t hl = static_cast<std::size_t>(h_loc_base + h);
                    const float* x_h = w.x_buf.data() + hl * ku * 64u;
                    const int n_x = K_cand * 64;

                    // 4a. ref[h] = max x[p, tok, h] over K_cand pages + non-finite check.
                    __m512 vmax = _mm512_set1_ps(-std::numeric_limits<float>::infinity());
                    __mmask16 bad_any = 0;
                    for (int i = 0; i < n_x; i += 16) {
                        const __m512 xv = _mm512_load_ps(x_h + i);
                        const __m512i xi = _mm512_castps_si512(xv);
                        bad_any = static_cast<__mmask16>(
                            bad_any | _mm512_cmpeq_epi32_mask(_mm512_and_si512(xi, exp_mask), exp_mask));
                        vmax = _mm512_max_ps(vmax, xv);
                    }
                    if (bad_any != 0) {
                        record_worker_error(kErrNonFinite);
                        return;
                    }
                    const float ref_h = detail::hmax512_ps(vmax);
                    if (!std::isfinite(ref_h)) {
                        record_worker_error(kErrNonFinite);
                        return;
                    }

                    // 4b. pc[r, h] = sum_{tok=0..63} exp512(x[r, tok, h] - ref[h]).
                    const __m512 vref = _mm512_set1_ps(ref_h);
                    double pc_sum = 0.0;
                    for (int r = 0; r < K_cand; ++r) {
                        const float* xp = x_h + static_cast<std::size_t>(r) * 64u;
                        __m512 e = detail::exp512(_mm512_sub_ps(_mm512_load_ps(xp), vref));
                        e = _mm512_add_ps(e, detail::exp512(_mm512_sub_ps(_mm512_load_ps(xp + 16), vref)));
                        e = _mm512_add_ps(e, detail::exp512(_mm512_sub_ps(_mm512_load_ps(xp + 32), vref)));
                        e = _mm512_add_ps(e, detail::exp512(_mm512_sub_ps(_mm512_load_ps(xp + 48), vref)));
                        const double pc_r = static_cast<double>(_mm512_reduce_add_ps(e));
                        w.pc_tmp[static_cast<std::size_t>(r)] = pc_r;
                        pc_sum += pc_r;
                    }
                    if (!std::isfinite(pc_sum) || pc_sum <= 0.0) {
                        record_worker_error(kErrNonFinite);
                        return;
                    }

                    // 4c. rest[h] from Stage-1 head max/sum minus top K_cand, clamped >= 0.
                    double rem_1 = 0.0;
                    if (has_rest) {
                        const float mx1 = w.stage1_mx[hl];
                        const __m512 mm = _mm512_set1_ps(mx1);
                        const float* mp_row =
                            w.m_tmp.data() + static_cast<std::size_t>(h) * static_cast<std::size_t>(K_cand_pad);
                        __m512 sum_v = _mm512_setzero_ps();
                        for (int ci = 0; ci < k_full; ci += 16) {
                            const __m512 e = detail::exp512(_mm512_sub_ps(_mm512_load_ps(mp_row + ci), mm));
                            sum_v = _mm512_add_ps(sum_v, e);
                        }
                        if (k_full < K_cand) {
                            const __m512 diff = _mm512_maskz_sub_ps(k_tail_mask, _mm512_load_ps(mp_row + k_full), mm);
                            const __m512 e = _mm512_maskz_mov_ps(k_tail_mask, detail::exp512(diff));
                            sum_v = _mm512_add_ps(sum_v, e);
                        }
                        const double sum_in_top = static_cast<double>(_mm512_reduce_add_ps(sum_v));
                        rem_1 = static_cast<double>(w.stage1_sum[hl]) - sum_in_top;
                        if (rem_1 < 0.0) {
                            rem_1 = 0.0;
                        }
                    }

                    // 4d. S[r] += pc[r, h] / (pc_sum + rest[h]), overflow-safe for large (stage1_mx - ref_h).
                    if (rem_1 == 0.0) {
                        const double inv_denom = 1.0 / pc_sum;
                        for (int r = 0; r < K_cand; ++r) {
                            w.rerank_score[static_cast<std::size_t>(r)] +=
                                w.pc_tmp[static_cast<std::size_t>(r)] * inv_denom;
                        }
                    } else {
                        const double delta = static_cast<double>(w.stage1_mx[hl]) - static_cast<double>(ref_h);
                        if (delta <= 0.0) {
                            const double rest_h = 64.0 * rem_1 * std::exp(delta);
                            const double denom = pc_sum + rest_h;
                            if (!std::isfinite(denom) || denom <= 0.0) {
                                record_worker_error(kErrNonFinite);
                                return;
                            }
                            const double inv_denom = 1.0 / denom;
                            for (int r = 0; r < K_cand; ++r) {
                                w.rerank_score[static_cast<std::size_t>(r)] +=
                                    w.pc_tmp[static_cast<std::size_t>(r)] * inv_denom;
                            }
                        } else {
                            // Multiply numerator and denominator by exp(-delta) in (0, 1) to avoid exp(+delta) overflow.
                            const double s_down = std::exp(-delta);
                            const double denom_scaled = pc_sum * s_down + 64.0 * rem_1;
                            if (!std::isfinite(denom_scaled) || denom_scaled <= 0.0) {
                                record_worker_error(kErrNonFinite);
                                return;
                            }
                            const double factor = s_down / denom_scaled;
                            for (int r = 0; r < K_cand; ++r) {
                                w.rerank_score[static_cast<std::size_t>(r)] +=
                                    w.pc_tmp[static_cast<std::size_t>(r)] * factor;
                            }
                        }
                    }
                }
            }
        }

        // 5. Final top_m selection: descending S[r], tie-break by higher Stage-1 rank (smaller r).
        for (int r = 0; r < K_cand; ++r) {
            if (!std::isfinite(w.rerank_score[static_cast<std::size_t>(r)])) {
                record_worker_error(kErrNonFinite);
                return;
            }
            w.rerank_order[static_cast<std::size_t>(r)] = r;
        }
        const int m_eff = (std::min)(cur_top_m_, K_cand);
        const double* rs = w.rerank_score.data();
        auto cmp2 = [rs](int i, int j) noexcept {
            const double si = rs[i];
            const double sj = rs[j];
            if (si != sj) {
                return si > sj;
            }
            return i < j;
        };
        int* r2 = w.rerank_order.data();
        std::partial_sort(r2, r2 + m_eff, r2 + K_cand, cmp2);

        int* dst = internal_top_.data() + lu * mp;
        for (int k = 0; k < m_eff; ++k) {
            dst[k] = w.top_pages[static_cast<std::size_t>(r2[k])];
        }
        internal_counts_[lu] = m_eff;
    }

    template <bool DoRerank>
    FPS_AVX512 void run_layer_impl(int L, Work& w) noexcept {
        const std::size_t lu = static_cast<std::size_t>(L);
        const int N = n_pages_[lu];
        if (N <= 0) {
            internal_counts_[lu] = 0;
            return;
        }

        const std::size_t mp = static_cast<std::size_t>(cfg_.max_pages);
        int n_cand = N;
        if (cur_has_exclude_[lu] != 0u) {
            const uint8_t* ex = exclude_copy_.data() + lu * mp;
            int cnt = 0;
            int* cids = w.cand_idx.data();
            for (int p = 0; p < N; ++p) {
                if (ex[p] == 0u) {
                    cids[cnt++] = p;
                }
            }
            n_cand = cnt;
            if (n_cand == 0) {
                internal_counts_[lu] = 0;
                return;
            }
        }

        const int n_cand_pad = (n_cand + 15) & ~15;
        std::memset(w.s.data(), 0, static_cast<std::size_t>(n_cand_pad) * sizeof(float));

        const bool contiguous = (n_cand == N);
        const int* cids = w.cand_idx.data();
        const std::size_t nl_kv = lu * static_cast<std::size_t>(cfg_.n_kv);
        const std::size_t nl_h = lu * static_cast<std::size_t>(cfg_.n_head);

        for (int g = 0; g < cfg_.n_kv; ++g) {
            const std::size_t lg = nl_kv + static_cast<std::size_t>(g);
            const int8_t* kg = k_int8_.data() + lg * mp * 256u;
            const int32_t* ks = k_sum_.data() + lg * stride_pages_;
            const float* kc = k_scale_.data() + lg * stride_pages_;
            const std::size_t q_h_base = nl_h + static_cast<std::size_t>(g * gq_);

            for (int h0 = 0; h0 < gq_; h0 += 6) {
                const int hb = (std::min)(6, gq_ - h0);
                const int h_loc_base = g * gq_ + h0;
                if (hb == 6) {
                    // Register-blocked fast path: 6 query heads x 4 ZMM = 24 ZMM (zero register spills).
                    __m512i q0[6], q1[6], q2[6], q3[6];
                    float qs[6];
                    float mx[6];
                    for (int h = 0; h < 6; ++h) {
                        const uint8_t* qh = q_u8_.data() + (q_h_base + static_cast<std::size_t>(h0 + h)) * 256u;
                        q0[h] = _mm512_load_si512(qh);
                        q1[h] = _mm512_load_si512(qh + 64);
                        q2[h] = _mm512_load_si512(qh + 128);
                        q3[h] = _mm512_load_si512(qh + 192);
                        qs[h] = q_scale_[q_h_base + static_cast<std::size_t>(h0 + h)];
                        mx[h] = -std::numeric_limits<float>::infinity();
                    }
                    const __m512i z0 = _mm512_setzero_si512();
                    float* a_base = w.a.data();
                    const std::size_t np_u = static_cast<std::size_t>(n_cand_pad);

                    if (contiguous) {
                        for (int p = 0; p < N; ++p) {
                            const int8_t* k = kg + static_cast<std::size_t>(p) * 256u;
                            if (p + 4 < N) {
                                _mm_prefetch(reinterpret_cast<const char*>(k + 4 * 256), _MM_HINT_T0);
                                _mm_prefetch(reinterpret_cast<const char*>(k + 4 * 256 + 128), _MM_HINT_T0);
                            }
                            const __m512i k0 = _mm512_load_si512(k);
                            const __m512i k1 = _mm512_load_si512(k + 64);
                            const __m512i k2 = _mm512_load_si512(k + 128);
                            const __m512i k3 = _mm512_load_si512(k + 192);
                            const int32_t off = 128 * ks[p];
                            const float ksc = kc[p];
                            for (int h = 0; h < 6; ++h) {
                                __m512i acc = _mm512_dpbusd_epi32(z0, q0[h], k0);
                                acc = _mm512_dpbusd_epi32(acc, q1[h], k1);
                                acc = _mm512_dpbusd_epi32(acc, q2[h], k2);
                                acc = _mm512_dpbusd_epi32(acc, q3[h], k3);
                                const float v = static_cast<float>(_mm512_reduce_add_epi32(acc) - off) * ksc * qs[h];
                                a_base[static_cast<std::size_t>(h) * np_u + static_cast<std::size_t>(p)] = v;
                                if (v > mx[h]) {
                                    mx[h] = v;
                                }
                            }
                        }
                    } else {
                        for (int ci = 0; ci < n_cand; ++ci) {
                            const int p = cids[ci];
                            const int8_t* k = kg + static_cast<std::size_t>(p) * 256u;
                            if (ci + 4 < n_cand) {
                                const int8_t* kp = kg + static_cast<std::size_t>(cids[ci + 4]) * 256u;
                                _mm_prefetch(reinterpret_cast<const char*>(kp), _MM_HINT_T0);
                                _mm_prefetch(reinterpret_cast<const char*>(kp + 128), _MM_HINT_T0);
                            }
                            const __m512i k0 = _mm512_load_si512(k);
                            const __m512i k1 = _mm512_load_si512(k + 64);
                            const __m512i k2 = _mm512_load_si512(k + 128);
                            const __m512i k3 = _mm512_load_si512(k + 192);
                            const int32_t off = 128 * ks[p];
                            const float ksc = kc[p];
                            for (int h = 0; h < 6; ++h) {
                                __m512i acc = _mm512_dpbusd_epi32(z0, q0[h], k0);
                                acc = _mm512_dpbusd_epi32(acc, q1[h], k1);
                                acc = _mm512_dpbusd_epi32(acc, q2[h], k2);
                                acc = _mm512_dpbusd_epi32(acc, q3[h], k3);
                                const float v = static_cast<float>(_mm512_reduce_add_epi32(acc) - off) * ksc * qs[h];
                                a_base[static_cast<std::size_t>(h) * np_u + static_cast<std::size_t>(ci)] = v;
                                if (v > mx[h]) {
                                    mx[h] = v;
                                }
                            }
                        }
                    }

                    if (!accumulate_softmax_block<DoRerank>(w, mx, 6, n_cand, n_cand_pad, h_loc_base)) {
                        record_worker_error(kErrNonFinite);
                        return;
                    }
                } else {
                    // Generic path for arbitrary n_head / n_kv where (gq % 6) != 0.
                    __m512i q0[6], q1[6], q2[6], q3[6];
                    float qs[6];
                    float mx[6];
                    for (int h = 0; h < hb; ++h) {
                        const uint8_t* qh = q_u8_.data() + (q_h_base + static_cast<std::size_t>(h0 + h)) * 256u;
                        q0[h] = _mm512_load_si512(qh);
                        q1[h] = _mm512_load_si512(qh + 64);
                        q2[h] = _mm512_load_si512(qh + 128);
                        q3[h] = _mm512_load_si512(qh + 192);
                        qs[h] = q_scale_[q_h_base + static_cast<std::size_t>(h0 + h)];
                        mx[h] = -std::numeric_limits<float>::infinity();
                    }
                    const __m512i z0 = _mm512_setzero_si512();
                    float* a_base = w.a.data();
                    const std::size_t np_u = static_cast<std::size_t>(n_cand_pad);

                    for (int ci = 0; ci < n_cand; ++ci) {
                        const int p = contiguous ? ci : cids[ci];
                        const int8_t* k = kg + static_cast<std::size_t>(p) * 256u;
                        const __m512i k0 = _mm512_load_si512(k);
                        const __m512i k1 = _mm512_load_si512(k + 64);
                        const __m512i k2 = _mm512_load_si512(k + 128);
                        const __m512i k3 = _mm512_load_si512(k + 192);
                        const int32_t off = 128 * ks[p];
                        const float ksc = kc[p];
                        for (int h = 0; h < hb; ++h) {
                            __m512i acc = _mm512_dpbusd_epi32(z0, q0[h], k0);
                            acc = _mm512_dpbusd_epi32(acc, q1[h], k1);
                            acc = _mm512_dpbusd_epi32(acc, q2[h], k2);
                            acc = _mm512_dpbusd_epi32(acc, q3[h], k3);
                            const float v = static_cast<float>(_mm512_reduce_add_epi32(acc) - off) * ksc * qs[h];
                            a_base[static_cast<std::size_t>(h) * np_u + static_cast<std::size_t>(ci)] = v;
                            if (v > mx[h]) {
                                mx[h] = v;
                            }
                        }
                    }

                    if (!accumulate_softmax_block<DoRerank>(w, mx, hb, n_cand, n_cand_pad, h_loc_base)) {
                        record_worker_error(kErrNonFinite);
                        return;
                    }
                }
            }
        }

        // Top-k Stage-1 ranking: descending score, tie-break LARGER page ID first (matching attn_page_search.hpp).
        int* ridx = w.rank_idx.data();
        for (int ci = 0; ci < n_cand; ++ci) {
            ridx[ci] = ci;
        }
        const float* sc = w.s.data();
        auto cmp = [sc, contiguous, cids](int i, int j) noexcept {
            const float si = sc[i];
            const float sj = sc[j];
            if (si != sj) {
                return si > sj;
            }
            const int pi = contiguous ? i : cids[i];
            const int pj = contiguous ? j : cids[j];
            return pi > pj;
        };

        if constexpr (!DoRerank) {
            const int m_eff = (std::min)(cur_top_m_, n_cand);
            std::partial_sort(ridx, ridx + m_eff, ridx + n_cand, cmp);

            int* dst = internal_top_.data() + lu * mp;
            for (int k = 0; k < m_eff; ++k) {
                const int ci = ridx[k];
                dst[k] = contiguous ? ci : cids[ci];
            }
            internal_counts_[lu] = m_eff;
        } else {
            const int K_cand = (std::min)(cfg_.rerank_pages, n_cand);
            std::partial_sort(ridx, ridx + K_cand, ridx + n_cand, cmp);

            for (int r = 0; r < K_cand; ++r) {
                const int ci = ridx[r];
                w.top_pages[static_cast<std::size_t>(r)] = contiguous ? ci : cids[ci];
            }
            run_layer_rerank(L, w, n_cand, K_cand);
        }
    }

    void run_layer(int L, Work& w) noexcept {
        if (cfg_.rerank_pages == 0) {
            run_layer_impl<false>(L, w);
        } else {
            run_layer_impl<true>(L, w);
        }
    }

    Config cfg_;
    bool initialized_ = false;
    bool in_flight_ = false;
    int eff_threads_ = 0;
    int gq_ = 0;
    std::size_t stride_pages_ = 0;
    std::size_t max_pages_pad_ = 0;
    PageKFn page_k_fn_ = nullptr;
    void* page_k_ctx_ = nullptr;
    PageTurnFn page_turn_fn_ = nullptr;
    void* page_turn_ctx_ = nullptr;

    // Pre-allocated 64-byte-aligned K/Q buffers
    detail::AlignedBuf<int8_t> k_int8_;    // [n_layers][n_kv][max_pages][256]
    detail::AlignedBuf<int32_t> k_sum_;    // [n_layers][n_kv][stride_pages]
    detail::AlignedBuf<float> k_scale_;    // [n_layers][n_kv][stride_pages]
    detail::AlignedBuf<uint8_t> q_u8_;     // [n_layers][n_head][256]
    detail::AlignedBuf<float> q_f32_;      // [n_layers][n_head][256] (allocated only when rerank_pages > 0)
    std::vector<float> q_scale_;           // [n_layers][n_head]

    // Per-layer state & job buffers (pre-allocated)
    std::vector<int> n_pages_;
    std::vector<int32_t> add_tmp_sums_;
    std::vector<float> add_tmp_scales_;
    std::vector<uint8_t> exclude_copy_;    // [n_layers][max_pages]
    std::vector<uint8_t> cur_has_exclude_; // [n_layers]
    std::vector<int> internal_top_;        // [n_layers][max_pages]
    std::vector<int> internal_counts_;     // [n_layers]
    int cur_top_m_ = 0;

    // Worker pool & hybrid spin-then-sleep synchronization
    std::vector<Work> worker_work_;
    std::vector<std::thread> workers_;
    std::mutex mtx_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    bool stopping_ = false;
    uint64_t job_gen_ = 0;
    uint64_t done_gen_ = 0;
    std::atomic<bool> stop_atomic_{false};
    std::atomic<uint64_t> job_gen_atomic_{0};
    std::atomic<uint64_t> done_gen_atomic_{0};
    // (generation << kTicketLayerBits) | next layer to claim. Workers overshoot by a few claims per search at most.
    static constexpr int kTicketLayerBits = 16;
    static constexpr uint64_t kTicketLayerMask = (1ull << kTicketLayerBits) - 1ull;
    std::atomic<uint64_t> ticket_{0};
    std::atomic<int> done_layers_{0};
    std::atomic<int> worker_err_flag_{0};
};

}  // namespace FPS_NAMESPACE
