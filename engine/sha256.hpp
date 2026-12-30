#pragma once

// sha256.hpp: SHA-256 for the Linux build (Windows uses its own BCrypt).
//
// Two versions with the same result: plain C++, and one with the SHA instructions of the CPU. The CPU decides at run time.
// `self_check()` compares both with published test vectors; platform.hpp calls it once before the first use.

#include <cpuid.h>
#include <immintrin.h>

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace tat_sha256 {

alignas(16) constexpr uint32_t kRound[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};

inline uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

inline void round_step(uint32_t a, uint32_t b, uint32_t c, uint32_t & d, uint32_t e, uint32_t f, uint32_t g, uint32_t & h, uint32_t kw) {
    const uint32_t t = h + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & (f ^ g)) ^ g) + kw;
    d += t;
    h = t + (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) | (c & (a | b)));
}

inline void compress_plain(uint32_t * state, const uint8_t * p, size_t blocks) {
    for (; blocks > 0; blocks--, p += 64) {
        uint32_t w[64];
        for (int i = 0; i < 16; i++) {
            uint32_t x = 0;
            std::memcpy(&x, p + 4 * i, 4);
            w[i] = __builtin_bswap32(x);
        }
        for (int i = 16; i < 64; i++) {
            const uint32_t x = w[i - 15], y = w[i - 2];
            w[i] = w[i - 16] + (rotr(x, 7) ^ rotr(x, 18) ^ (x >> 3)) + w[i - 7] + (rotr(y, 17) ^ rotr(y, 19) ^ (y >> 10));
        }
        uint32_t a = state[0], b = state[1], c = state[2], d = state[3], e = state[4], f = state[5], g = state[6], h = state[7];
        for (int i = 0; i < 64; i += 8) {
            round_step(a, b, c, d, e, f, g, h, kRound[i] + w[i]);
            round_step(h, a, b, c, d, e, f, g, kRound[i + 1] + w[i + 1]);
            round_step(g, h, a, b, c, d, e, f, kRound[i + 2] + w[i + 2]);
            round_step(f, g, h, a, b, c, d, e, kRound[i + 3] + w[i + 3]);
            round_step(e, f, g, h, a, b, c, d, kRound[i + 4] + w[i + 4]);
            round_step(d, e, f, g, h, a, b, c, kRound[i + 5] + w[i + 5]);
            round_step(c, d, e, f, g, h, a, b, kRound[i + 6] + w[i + 6]);
            round_step(b, c, d, e, f, g, h, a, kRound[i + 7] + w[i + 7]);
        }
        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += h;
    }
}

__attribute__((target("sha,sse4.1,ssse3")))
inline void compress_sha_ni(uint32_t * state, const uint8_t * p, size_t blocks) {
    const __m128i swap = _mm_set_epi64x(0x0c0d0e0f08090a0bLL, 0x0405060700010203LL);
    __m128i t = _mm_shuffle_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(state)), 0xB1);
    __m128i cdgh = _mm_shuffle_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(state + 4)), 0x1B);
    __m128i abef = _mm_alignr_epi8(t, cdgh, 8);
    cdgh = _mm_blend_epi16(cdgh, t, 0xF0);
    for (; blocks > 0; blocks--, p += 64) {
        const __m128i abef0 = abef, cdgh0 = cdgh;
        __m128i w[4];
        for (int i = 0; i < 4; i++) {
            w[i] = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p + 16 * i)), swap);
        }
#pragma GCC unroll 16
        for (int r = 0; r < 16; r++) {                             // four rounds at a time
            if (r >= 4) {
                const __m128i w1 = w[(r + 1) & 3], w2 = w[(r + 2) & 3], w3 = w[(r + 3) & 3];
                w[r & 3] = _mm_sha256msg2_epu32(_mm_add_epi32(_mm_sha256msg1_epu32(w[r & 3], w1), _mm_alignr_epi8(w3, w2, 4)), w3);
            }
            const __m128i kw = _mm_add_epi32(w[r & 3], _mm_load_si128(reinterpret_cast<const __m128i *>(kRound + 4 * r)));
            cdgh = _mm_sha256rnds2_epu32(cdgh, abef, kw);
            abef = _mm_sha256rnds2_epu32(abef, cdgh, _mm_shuffle_epi32(kw, 0x0E));
        }
        abef = _mm_add_epi32(abef, abef0);
        cdgh = _mm_add_epi32(cdgh, cdgh0);
    }
    t = _mm_shuffle_epi32(abef, 0x1B);
    cdgh = _mm_shuffle_epi32(cdgh, 0xB1);
    _mm_storeu_si128(reinterpret_cast<__m128i *>(state), _mm_blend_epi16(t, cdgh, 0xF0));
    _mm_storeu_si128(reinterpret_cast<__m128i *>(state + 4), _mm_alignr_epi8(cdgh, t, 8));
}

inline bool cpu_has_sha_ni() {
    static const bool yes = [] {
        unsigned a = 0, b = 0, c = 0, d = 0;
        if (!__get_cpuid(1, &a, &b, &c, &d) || !(c & (1u << 9)) || !(c & (1u << 19))) return false;    // SSSE3, SSE4.1
        return __get_cpuid_count(7, 0, &a, &b, &c, &d) != 0 && (b & (1u << 29)) != 0;
    }();
    return yes;
}

class Hash {
public:
    explicit Hash(bool sha_ni = cpu_has_sha_ni()) : sha_ni_(sha_ni) {}

    void update(const void * data, size_t n) {
        const uint8_t * p = static_cast<const uint8_t *>(data);
        total_ += n;
        if (used_ > 0) {
            const size_t k = n < 64 - used_ ? n : 64 - used_;
            std::memcpy(block_ + used_, p, k);
            used_ += k;
            p += k;
            n -= k;
            if (used_ < 64) return;
            compress(block_, 1);
            used_ = 0;
        }
        if (n >= 64) {
            compress(p, n / 64);
            p += n / 64 * 64;
            n %= 64;
        }
        if (n > 0) std::memcpy(block_, p, n);
        used_ = n;
    }

    void finish(uint8_t out[32]) {
        const uint64_t bits = __builtin_bswap64(total_ * 8);
        const uint8_t one = 0x80, zero[64] = {};
        update(&one, 1);
        update(zero, used_ <= 56 ? 56 - used_ : 120 - used_);
        update(&bits, 8);
        for (int i = 0; i < 8; i++) {
            const uint32_t x = __builtin_bswap32(state_[i]);
            std::memcpy(out + 4 * i, &x, 4);
        }
    }

private:
    void compress(const uint8_t * p, size_t blocks) {
        if (sha_ni_) compress_sha_ni(state_, p, blocks); else compress_plain(state_, p, blocks);
    }

    uint32_t state_[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    uint8_t block_[64] = {};
    size_t used_ = 0;
    uint64_t total_ = 0;
    bool sha_ni_ = false;
};

// Test vectors of FIPS 180-4: "abc", and the 56-byte message that needs a second block for its length
inline bool self_check() {
    static const uint8_t want[2][32] = {
        {0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40, 0xde, 0x5d, 0xae, 0x22, 0x23,
         0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c, 0xb4, 0x10, 0xff, 0x61, 0xf2, 0x00, 0x15, 0xad},
        {0x24, 0x8d, 0x6a, 0x61, 0xd2, 0x06, 0x38, 0xb8, 0xe5, 0xc0, 0x26, 0x93, 0x0c, 0x3e, 0x60, 0x39,
         0xa3, 0x3c, 0xe4, 0x59, 0x64, 0xff, 0x21, 0x67, 0xf6, 0xec, 0xed, 0xd4, 0x19, 0xdb, 0x06, 0xc1}};
    const char * const text[2] = {"abc", "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"};
    for (int version = 0; version < (cpu_has_sha_ni() ? 2 : 1); version++) {
        for (int i = 0; i < 2; i++) {
            Hash h(version == 1);
            uint8_t got[32];
            h.update(text[i], std::strlen(text[i]));
            h.finish(got);
            if (std::memcmp(got, want[i], 32) != 0) return false;
        }
    }
    return true;
}

}  // namespace tat_sha256
