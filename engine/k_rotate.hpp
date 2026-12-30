// k_rotate.hpp: turns saved keys to another distance.
//
// A row of keys is 4 heads x 256 numbers in Q4_0 (576 bytes), stored after an orthonormal 256-point Hadamard transform.
// Only the first 64 numbers of a head carry the rotary position: pairs (i, i + 32), 10^(-7 i / 32) radians per token.
//
//   unpack Q4_0 -> Hadamard (its own inverse) -> turn -> Hadamard -> pack to Q4_0 (the rule of ggml's quantize_row_q4_0_ref)
//
// The angle is always counted from the bytes in the shelf; a turned row is never turned again.
// For delta = 0 the caller uses the saved bytes as they are.
//
// There is one version for AVX-512 and one for AVX2 + FMA. Every float operation is the same one, on the same number,
// in the same order, so both produce identical bytes (tests/test_k_rotate.cpp). The CPU decides at run time.
#pragma once
#include <immintrin.h>
#ifdef _MSC_VER
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace x15_krot {

constexpr int kDim = 256, kPairs = 32, kHeads = 4;
constexpr size_t kHeadBytes = 144, kRowBytes = 576;

struct Turn {
    alignas(64) float c[kPairs];
    alignas(64) float s[kPairs];
    explicit Turn(int64_t delta) {
        for (int i = 0; i < kPairs; i++) {
            const double a = static_cast<double>(delta) * std::pow(10.0, -7.0 * i / 32.0);
            c[i] = static_cast<float>(std::cos(a));
            s[i] = static_cast<float>(std::sin(a));
        }
    }
};

// ---------------------------------------------------------------- AVX-512
// GCC compiles these functions for AVX-512 only here; MSVC needs no such mark.
#ifndef _MSC_VER
#pragma GCC push_options
#pragma GCC target("avx512f")
#endif
namespace avx512 {

inline void unpack(const uint8_t * p, __m512 * v) {            // 8 blocks x (half-float scale + 32 four-bit codes)
    const __m128i low = _mm_set1_epi8(0x0F);
    const __m512 eight = _mm512_set1_ps(8.0f);
    for (int b = 0; b < 8; b++) {
        const uint8_t * q = p + b * 18;
        const uint16_t h = static_cast<uint16_t>(q[0] | (q[1] << 8));
        const __m512 d = _mm512_set1_ps(_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h))));
        const __m128i x = _mm_loadu_si128(reinterpret_cast<const __m128i *>(q + 2));
        auto part = [&](__m128i codes) { return _mm512_mul_ps(_mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(codes)), eight), d); };
        v[2 * b] = part(_mm_and_si128(x, low));
        v[2 * b + 1] = part(_mm_and_si128(_mm_srli_epi16(x, 4), low));
    }
}

inline void hadamard(__m512 * v) {                             // Sylvester order, scaled by 1/16
    for (int k = 0; k < 16; k++) {
        __m512 x = v[k], t = _mm512_permute_ps(x, 0xB1);
        x = _mm512_mask_sub_ps(_mm512_add_ps(x, t), 0xAAAA, t, x);
        t = _mm512_permute_ps(x, 0x4E);
        x = _mm512_mask_sub_ps(_mm512_add_ps(x, t), 0xCCCC, t, x);
        t = _mm512_shuffle_f32x4(x, x, 0xB1);
        x = _mm512_mask_sub_ps(_mm512_add_ps(x, t), 0xF0F0, t, x);
        t = _mm512_shuffle_f32x4(x, x, 0x4E);
        v[k] = _mm512_mask_sub_ps(_mm512_add_ps(x, t), 0xFF00, t, x);
    }
    for (int s = 1; s < 16; s *= 2) {
        for (int i = 0; i < 16; i += 2 * s) {
            for (int j = i; j < i + s; j++) {
                const __m512 a = v[j], b = v[j + s];
                v[j] = _mm512_add_ps(a, b);
                v[j + s] = _mm512_sub_ps(a, b);
            }
        }
    }
    const __m512 k = _mm512_set1_ps(0.0625f);
    for (int i = 0; i < 16; i++) v[i] = _mm512_mul_ps(v[i], k);
}

inline void turn(__m512 * v, const Turn & r) {
    for (int k = 0; k < 2; k++) {
        const __m512 c = _mm512_load_ps(r.c + 16 * k), s = _mm512_load_ps(r.s + 16 * k), a = v[k], b = v[k + 2];
        v[k] = _mm512_fmsub_ps(a, c, _mm512_mul_ps(b, s));
        v[k + 2] = _mm512_fmadd_ps(a, s, _mm512_mul_ps(b, c));
    }
}

inline void pack(const __m512 * v, uint8_t * p) {
    const __m512 half = _mm512_set1_ps(8.5f);
    const __m512i top = _mm512_set1_epi32(15);
    for (int b = 0; b < 8; b++) {
        const __m512 x = v[2 * b], y = v[2 * b + 1], ax = _mm512_abs_ps(x), ay = _mm512_abs_ps(y);
        const float mx = _mm512_reduce_max_ps(_mm512_max_ps(ax, ay));
        float m = 0.0f;
        if (mx > 0.0f) {                                       // among equals the first one, as ggml does
            const __m512 q = _mm512_set1_ps(mx);
            const uint32_t hit = static_cast<uint32_t>(_mm512_cmpeq_ps_mask(ax, q)) | (static_cast<uint32_t>(_mm512_cmpeq_ps_mask(ay, q)) << 16);
            alignas(64) float t[32];
            _mm512_store_ps(t, x);
            _mm512_store_ps(t + 16, y);
            m = t[_tzcnt_u32(hit)];
        }
        const float d = m / -8.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
        const uint16_t h = static_cast<uint16_t>(_mm_extract_epi16(_mm_cvtps_ph(_mm_set_ss(d), 0), 0));
        uint8_t * q = p + b * 18;
        q[0] = static_cast<uint8_t>(h & 255);
        q[1] = static_cast<uint8_t>(h >> 8);
        const __m512 k = _mm512_set1_ps(id);
        auto code = [&](__m512 z) { return _mm512_cvtepi32_epi8(_mm512_min_epi32(_mm512_cvttps_epi32(_mm512_add_ps(_mm512_mul_ps(z, k), half)), top)); };
        _mm_storeu_si128(reinterpret_cast<__m128i *>(q + 2), _mm_or_si128(code(x), _mm_slli_epi16(code(y), 4)));
    }
}

inline void rotate_rows(const uint8_t * src, uint8_t * dst, size_t n_rows, const Turn & r) {
    for (size_t i = 0; i < n_rows * kHeads; i++) {
        __m512 v[16];
        unpack(src + i * kHeadBytes, v);
        hadamard(v);
        turn(v, r);
        hadamard(v);
        pack(v, dst + i * kHeadBytes);
    }
}

inline void rotate_mean(const float * src, float * dst, size_t n_heads, const Turn & r) {
    for (size_t h = 0; h < n_heads; h++) {
        __m512 v[16];
        for (int k = 0; k < 16; k++) v[k] = _mm512_loadu_ps(src + h * kDim + 16 * k);
        hadamard(v);
        turn(v, r);
        hadamard(v);
        for (int k = 0; k < 16; k++) _mm512_storeu_ps(dst + h * kDim + 16 * k, v[k]);
    }
}

}  // namespace avx512
#ifndef _MSC_VER
#pragma GCC pop_options
#endif

// ---------------------------------------------------------------- AVX2 + FMA: one 16-float vector is a pair of 8-float vectors
namespace avx2 {
struct V { __m256 a, b; };

inline void unpack(const uint8_t * p, V * v) {                 // 8 blocks x (half-float scale + 32 four-bit codes)
    const __m128i low = _mm_set1_epi8(0x0F);
    const __m256 eight = _mm256_set1_ps(8.0f);
    for (int b = 0; b < 8; b++) {
        const uint8_t * q = p + b * 18;
        const uint16_t h = static_cast<uint16_t>(q[0] | (q[1] << 8));
        const __m256 d = _mm256_set1_ps(_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h))));
        const __m128i x = _mm_loadu_si128(reinterpret_cast<const __m128i *>(q + 2));
        auto part = [&](__m128i codes) { return _mm256_mul_ps(_mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(codes)), eight), d); };
        auto wide = [&](__m128i codes) { return V{ part(codes), part(_mm_srli_si128(codes, 8)) }; };
        v[2 * b] = wide(_mm_and_si128(x, low));
        v[2 * b + 1] = wide(_mm_and_si128(_mm_srli_epi16(x, 4), low));
    }
}

inline __m256 hadamard8(__m256 x) {
    __m256 t = _mm256_permute_ps(x, 0xB1);
    x = _mm256_blend_ps(_mm256_add_ps(x, t), _mm256_sub_ps(t, x), 0xAA);
    t = _mm256_permute_ps(x, 0x4E);
    x = _mm256_blend_ps(_mm256_add_ps(x, t), _mm256_sub_ps(t, x), 0xCC);
    t = _mm256_permute2f128_ps(x, x, 0x01);
    return _mm256_blend_ps(_mm256_add_ps(x, t), _mm256_sub_ps(t, x), 0xF0);
}

inline void hadamard(V * v) {                                  // Sylvester order, scaled by 1/16
    for (int k = 0; k < 16; k++) {
        const __m256 a = hadamard8(v[k].a), b = hadamard8(v[k].b);
        v[k] = V{ _mm256_add_ps(a, b), _mm256_sub_ps(a, b) };
    }
    for (int s = 1; s < 16; s *= 2) {
        for (int i = 0; i < 16; i += 2 * s) {
            for (int j = i; j < i + s; j++) {
                const V a = v[j], b = v[j + s];
                v[j] = V{ _mm256_add_ps(a.a, b.a), _mm256_add_ps(a.b, b.b) };
                v[j + s] = V{ _mm256_sub_ps(a.a, b.a), _mm256_sub_ps(a.b, b.b) };
            }
        }
    }
    const __m256 k = _mm256_set1_ps(0.0625f);
    for (int i = 0; i < 16; i++) v[i] = V{ _mm256_mul_ps(v[i].a, k), _mm256_mul_ps(v[i].b, k) };
}

inline void turn(V * v, const Turn & r) {
    for (int k = 0; k < 2; k++) {
        const V a = v[k], b = v[k + 2];
        const __m256 c0 = _mm256_load_ps(r.c + 16 * k), c1 = _mm256_load_ps(r.c + 16 * k + 8);
        const __m256 s0 = _mm256_load_ps(r.s + 16 * k), s1 = _mm256_load_ps(r.s + 16 * k + 8);
        v[k] = V{ _mm256_fmsub_ps(a.a, c0, _mm256_mul_ps(b.a, s0)), _mm256_fmsub_ps(a.b, c1, _mm256_mul_ps(b.b, s1)) };
        v[k + 2] = V{ _mm256_fmadd_ps(a.a, s0, _mm256_mul_ps(b.a, c0)), _mm256_fmadd_ps(a.b, s1, _mm256_mul_ps(b.b, c1)) };
    }
}

inline void pack(const V * v, uint8_t * p) {
    const __m256 half = _mm256_set1_ps(8.5f), sign = _mm256_set1_ps(-0.0f);
    const __m256i top = _mm256_set1_epi32(15);
    for (int b = 0; b < 8; b++) {
        const __m256 x[4] = { v[2 * b].a, v[2 * b].b, v[2 * b + 1].a, v[2 * b + 1].b };
        __m256 ax[4];
        for (int i = 0; i < 4; i++) ax[i] = _mm256_andnot_ps(sign, x[i]);
        const __m256 m8 = _mm256_max_ps(_mm256_max_ps(ax[0], ax[1]), _mm256_max_ps(ax[2], ax[3]));
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(m8), _mm256_extractf128_ps(m8, 1));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
        const float mx = _mm_cvtss_f32(m4);
        float m = 0.0f;
        if (mx > 0.0f) {                                       // among equals the first one, as ggml does
            const __m256 q = _mm256_set1_ps(mx);
            uint32_t hit = 0;
            alignas(32) float t[32];
            for (int i = 0; i < 4; i++) {
                hit |= static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(ax[i], q, _CMP_EQ_OQ))) << (8 * i);
                _mm256_store_ps(t + 8 * i, x[i]);
            }
#ifdef _MSC_VER
            unsigned long first = 0;
            _BitScanForward(&first, hit);
#else
            const int first = hit != 0u ? __builtin_ctz(hit) : 0;  // 0: only if a value is not a number
#endif
            m = t[first];
        }
        const float d = m / -8.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
        const uint16_t h = static_cast<uint16_t>(_mm_extract_epi16(_mm_cvtps_ph(_mm_set_ss(d), 0), 0));
        uint8_t * q = p + b * 18;
        q[0] = static_cast<uint8_t>(h & 255);
        q[1] = static_cast<uint8_t>(h >> 8);
        const __m256 k = _mm256_set1_ps(id);
        auto code = [&](__m256 z) { return _mm256_min_epi32(_mm256_cvttps_epi32(_mm256_add_ps(_mm256_mul_ps(z, k), half)), top); };
        auto bytes = [&](__m256 lo, __m256 hi) {
            const __m256i w = _mm256_permute4x64_epi64(_mm256_packs_epi32(code(lo), code(hi)), 0xD8);
            return _mm_packus_epi16(_mm256_castsi256_si128(w), _mm256_extracti128_si256(w, 1));
        };
        _mm_storeu_si128(reinterpret_cast<__m128i *>(q + 2), _mm_or_si128(bytes(x[0], x[1]), _mm_slli_epi16(bytes(x[2], x[3]), 4)));
    }
}

inline void rotate_rows(const uint8_t * src, uint8_t * dst, size_t n_rows, const Turn & r) {
    for (size_t i = 0; i < n_rows * kHeads; i++) {
        V v[16];
        unpack(src + i * kHeadBytes, v);
        hadamard(v);
        turn(v, r);
        hadamard(v);
        pack(v, dst + i * kHeadBytes);
    }
}

inline void rotate_mean(const float * src, float * dst, size_t n_heads, const Turn & r) {
    for (size_t h = 0; h < n_heads; h++) {
        V v[16];
        const float * s = src + h * kDim;
        float * o = dst + h * kDim;
        for (int k = 0; k < 16; k++) v[k] = V{ _mm256_loadu_ps(s + 16 * k), _mm256_loadu_ps(s + 16 * k + 8) };
        hadamard(v);
        turn(v, r);
        hadamard(v);
        for (int k = 0; k < 16; k++) {
            _mm256_storeu_ps(o + 16 * k, v[k].a);
            _mm256_storeu_ps(o + 16 * k + 8, v[k].b);
        }
    }
}
}  // namespace avx2

// ---------------------------------------------------------------- the CPU decides

// AVX-512F, and an operating system that saves its registers
inline bool cpu_has_avx512f() {
    static const bool yes = [] {
#ifdef _MSC_VER
        int r[4];
        __cpuid(r, 0);
        if (r[0] < 7) return false;
        __cpuid(r, 1);
        if (!(r[2] & (1 << 27)) || (_xgetbv(0) & 0xE6) != 0xE6) return false;
        __cpuidex(r, 7, 0);
        return (r[1] & (1 << 16)) != 0;
#else
        unsigned a = 0, b = 0, c = 0, d = 0, saved = 0, high = 0;
        if (!__get_cpuid(1, &a, &b, &c, &d) || !(c & (1u << 27))) return false;
        __asm__ __volatile__("xgetbv" : "=a"(saved), "=d"(high) : "c"(0));
        return (saved & 0xE6u) == 0xE6u && __get_cpuid_count(7, 0, &a, &b, &c, &d) != 0 && (b & (1u << 16)) != 0;
#endif
    }();
    return yes;
}

// n_rows rows of keys (576 bytes each). `src` and `dst` must not overlap.
inline void rotate_rows(const uint8_t * src, uint8_t * dst, size_t n_rows, const Turn & r) {
    if (cpu_has_avx512f()) avx512::rotate_rows(src, dst, n_rows, r); else avx2::rotate_rows(src, dst, n_rows, r);
}

// Page means for the attention search (n_heads x 256 floats, still Hadamard-transformed)
inline void rotate_mean(const float * src, float * dst, size_t n_heads, const Turn & r) {
    if (cpu_has_avx512f()) avx512::rotate_mean(src, dst, n_heads, r); else avx2::rotate_mean(src, dst, n_heads, r);
}

// How far a page is turned: distances up to t1 stay as they are, dmax becomes t2, linear in between.
struct Squeeze {
    int64_t t1 = 131072, t2 = 245760, dmax = 0;
    bool on() const { return dmax > t2; }
    double s() const { return on() ? static_cast<double>(t2 - t1) / static_cast<double>(dmax - t1) : 1.0; }
    int64_t delta(int64_t pos_q, int64_t page_start) const {
        const int64_t d = pos_q - page_start;
        return !on() || d <= t1 ? 0 : static_cast<int64_t>(std::llround(static_cast<double>(d - t1) * (1.0 - s())));
    }
};

}  // namespace x15_krot