#pragma once

// Attention-based automatic page search.
// Header-only C++17 (MSVC cl /O2 /EHsc /std:c++17 /utf-8 /MD /W3).
// Dependencies: C++17 standard library + <immintrin.h> ONLY (no llama / ggml / windows.h).

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <immintrin.h>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace aps {

struct Config {
    int n_head = 24;
    int n_kv = 4;
    int dim = 256;
    float scale = 0.0625f;
    int top_m = 8;
    int cap = 58;
    int n_threads = 8;
    int lag = 0;
};

struct LayerStore {
    // Ordered oldest (front) -> newest (back).
    std::vector<int> lru_;

    void reset() {
        lru_.clear();
    }

    std::size_t size() const noexcept {
        return lru_.size();
    }

    const std::vector<int>& lru_order() const noexcept {
        return lru_;
    }

    // Touch or insert `page_id` as most-recently-used; returns true iff newly inserted.
    bool touch_or_insert(int page_id) {
        const auto it = std::find(lru_.begin(), lru_.end(), page_id);
        if (it != lru_.end()) {
            std::rotate(it, it + 1, lru_.end());
            return false;
        }
        lru_.push_back(page_id);
        return true;
    }

    // Evict oldest pages until size <= cap.
    void evict_to_cap(int cap) {
        const std::size_t cap_u = static_cast<std::size_t>(cap);
        if (lru_.size() > cap_u) {
            const std::size_t excess = lru_.size() - cap_u;
            lru_.erase(lru_.begin(), lru_.begin() + static_cast<std::ptrdiff_t>(excess));
        }
    }
};

namespace detail {

#if (defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))) || (defined(__AVX2__) && defined(__FMA__))
#define APS_USE_AVX2_FMA 1
#else
#define APS_USE_AVX2_FMA 0
#endif

#if APS_USE_AVX2_FMA

inline bool all_finite_f32(const float* ptr, std::size_t count) noexcept {
    const __m256i exp_mask = _mm256_set1_epi32(0x7F800000);
    __m256i any_bad = _mm256_setzero_si256();
    std::size_t i = 0;
    for (; i + 8u <= count; i += 8u) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr + i));
        const __m256i m = _mm256_and_si256(v, exp_mask);
        const __m256i bad = _mm256_cmpeq_epi32(m, exp_mask);
        any_bad = _mm256_or_si256(any_bad, bad);
    }
    if (!_mm256_testz_si256(any_bad, any_bad)) {
        return false;
    }
    for (; i < count; ++i) {
        if (!std::isfinite(ptr[i])) {
            return false;
        }
    }
    return true;
}

inline float hsum256_ps(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    const __m128 s = _mm_add_ps(lo, hi);
    const __m128 shuf = _mm_movehdup_ps(s);
    const __m128 sums = _mm_add_ps(s, shuf);
    const __m128 hi2 = _mm_movehl_ps(shuf, sums);
    return _mm_cvtss_f32(_mm_add_ss(sums, hi2));
}

// 2 query heads x 4 candidate columns simultaneously (8 independent FMA chains, 8 floats/vec).
inline void dot_2q_4k(
    const float* q0,
    const float* q1,
    const float* k0,
    const float* k1,
    const float* k2,
    const float* k3,
    int dim,
    float scale,
    float* out0,
    float* out1) noexcept {
    __m256 a00 = _mm256_setzero_ps();
    __m256 a01 = _mm256_setzero_ps();
    __m256 a02 = _mm256_setzero_ps();
    __m256 a03 = _mm256_setzero_ps();
    __m256 a10 = _mm256_setzero_ps();
    __m256 a11 = _mm256_setzero_ps();
    __m256 a12 = _mm256_setzero_ps();
    __m256 a13 = _mm256_setzero_ps();

    int d = 0;
    for (; d + 8 <= dim; d += 8) {
        const __m256 qv0 = _mm256_loadu_ps(q0 + d);
        const __m256 qv1 = _mm256_loadu_ps(q1 + d);

        const __m256 kv0 = _mm256_loadu_ps(k0 + d);
        a00 = _mm256_fmadd_ps(qv0, kv0, a00);
        a10 = _mm256_fmadd_ps(qv1, kv0, a10);

        const __m256 kv1 = _mm256_loadu_ps(k1 + d);
        a01 = _mm256_fmadd_ps(qv0, kv1, a01);
        a11 = _mm256_fmadd_ps(qv1, kv1, a11);

        const __m256 kv2 = _mm256_loadu_ps(k2 + d);
        a02 = _mm256_fmadd_ps(qv0, kv2, a02);
        a12 = _mm256_fmadd_ps(qv1, kv2, a12);

        const __m256 kv3 = _mm256_loadu_ps(k3 + d);
        a03 = _mm256_fmadd_ps(qv0, kv3, a03);
        a13 = _mm256_fmadd_ps(qv1, kv3, a13);
    }

    float s00 = hsum256_ps(a00);
    float s01 = hsum256_ps(a01);
    float s02 = hsum256_ps(a02);
    float s03 = hsum256_ps(a03);
    float s10 = hsum256_ps(a10);
    float s11 = hsum256_ps(a11);
    float s12 = hsum256_ps(a12);
    float s13 = hsum256_ps(a13);

    for (; d < dim; ++d) {
        const float x0 = q0[d];
        const float x1 = q1[d];
        s00 += x0 * k0[d];
        s10 += x1 * k0[d];
        s01 += x0 * k1[d];
        s11 += x1 * k1[d];
        s02 += x0 * k2[d];
        s12 += x1 * k2[d];
        s03 += x0 * k3[d];
        s13 += x1 * k3[d];
    }

    out0[0] = scale * s00;
    out0[1] = scale * s01;
    out0[2] = scale * s02;
    out0[3] = scale * s03;
    out1[0] = scale * s10;
    out1[1] = scale * s11;
    out1[2] = scale * s12;
    out1[3] = scale * s13;
}

// 2 query heads x 1 candidate column (tail when n_cand % 4 != 0).
inline void dot_2q_1k(
    const float* q0,
    const float* q1,
    const float* k0,
    int dim,
    float scale,
    float* out0,
    float* out1) noexcept {
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    int d = 0;
    for (; d + 8 <= dim; d += 8) {
        const __m256 kv = _mm256_loadu_ps(k0 + d);
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + d), kv, a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + d), kv, a1);
    }
    float s0 = hsum256_ps(a0);
    float s1 = hsum256_ps(a1);
    for (; d < dim; ++d) {
        const float y = k0[d];
        s0 += q0[d] * y;
        s1 += q1[d] * y;
    }
    *out0 = scale * s0;
    *out1 = scale * s1;
}

// 1 query head x 4 candidate columns (for odd heads_per_kv).
inline void dot_1q_4k(
    const float* q0,
    const float* k0,
    const float* k1,
    const float* k2,
    const float* k3,
    int dim,
    float scale,
    float* out0) noexcept {
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps();
    int d = 0;
    for (; d + 8 <= dim; d += 8) {
        const __m256 qv = _mm256_loadu_ps(q0 + d);
        a0 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(k0 + d), a0);
        a1 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(k1 + d), a1);
        a2 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(k2 + d), a2);
        a3 = _mm256_fmadd_ps(qv, _mm256_loadu_ps(k3 + d), a3);
    }
    float s0 = hsum256_ps(a0);
    float s1 = hsum256_ps(a1);
    float s2 = hsum256_ps(a2);
    float s3 = hsum256_ps(a3);
    for (; d < dim; ++d) {
        const float x = q0[d];
        s0 += x * k0[d];
        s1 += x * k1[d];
        s2 += x * k2[d];
        s3 += x * k3[d];
    }
    out0[0] = scale * s0;
    out0[1] = scale * s1;
    out0[2] = scale * s2;
    out0[3] = scale * s3;
}

inline void dot_1q_1k(
    const float* q0,
    const float* k0,
    int dim,
    float scale,
    float* out0) noexcept {
    __m256 a0 = _mm256_setzero_ps();
    int d = 0;
    for (; d + 8 <= dim; d += 8) {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + d), _mm256_loadu_ps(k0 + d), a0);
    }
    float s0 = hsum256_ps(a0);
    for (; d < dim; ++d) {
        s0 += q0[d] * k0[d];
    }
    *out0 = scale * s0;
}

#else

inline bool all_finite_f32(const float* ptr, std::size_t count) noexcept {
    for (std::size_t i = 0; i < count; ++i) {
        if (!std::isfinite(ptr[i])) {
            return false;
        }
    }
    return true;
}

inline void dot_2q_4k(
    const float* q0,
    const float* q1,
    const float* k0,
    const float* k1,
    const float* k2,
    const float* k3,
    int dim,
    float scale,
    float* out0,
    float* out1) noexcept {
    float s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f;
    float s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f;
    for (int d = 0; d < dim; ++d) {
        const float x0 = q0[d];
        const float x1 = q1[d];
        s00 += x0 * k0[d];
        s10 += x1 * k0[d];
        s01 += x0 * k1[d];
        s11 += x1 * k1[d];
        s02 += x0 * k2[d];
        s12 += x1 * k2[d];
        s03 += x0 * k3[d];
        s13 += x1 * k3[d];
    }
    out0[0] = scale * s00;
    out0[1] = scale * s01;
    out0[2] = scale * s02;
    out0[3] = scale * s03;
    out1[0] = scale * s10;
    out1[1] = scale * s11;
    out1[2] = scale * s12;
    out1[3] = scale * s13;
}

inline void dot_2q_1k(
    const float* q0,
    const float* q1,
    const float* k0,
    int dim,
    float scale,
    float* out0,
    float* out1) noexcept {
    float s0 = 0.0f;
    float s1 = 0.0f;
    for (int d = 0; d < dim; ++d) {
        const float y = k0[d];
        s0 += q0[d] * y;
        s1 += q1[d] * y;
    }
    *out0 = scale * s0;
    *out1 = scale * s1;
}

inline void dot_1q_4k(
    const float* q0,
    const float* k0,
    const float* k1,
    const float* k2,
    const float* k3,
    int dim,
    float scale,
    float* out0) noexcept {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int d = 0; d < dim; ++d) {
        const float x = q0[d];
        s0 += x * k0[d];
        s1 += x * k1[d];
        s2 += x * k2[d];
        s3 += x * k3[d];
    }
    out0[0] = scale * s0;
    out0[1] = scale * s1;
    out0[2] = scale * s2;
    out0[3] = scale * s3;
}

inline void dot_1q_1k(
    const float* q0,
    const float* k0,
    int dim,
    float scale,
    float* out0) noexcept {
    float s0 = 0.0f;
    for (int d = 0; d < dim; ++d) {
        s0 += q0[d] * k0[d];
    }
    *out0 = scale * s0;
}

#endif  // APS_USE_AVX2_FMA

inline bool search_rows_impl(
    const Config& cfg,
    const float* q,
    int n_rows,
    const float* kmean,
    const std::vector<int>& cand,
    LayerStore& store,
    std::vector<std::vector<int>>& visible,
    std::vector<int>& top,
    std::vector<int>& loaded,
    std::vector<double>* out_scores,
    std::string& err) {
    err.clear();

    // 1. Fail-closed parameter & input validation (store is untouched on failure).
    if (cfg.n_head <= 0 || cfg.n_kv <= 0 || (cfg.n_head % cfg.n_kv) != 0) {
        err = "invalid head config: n_head and n_kv must be > 0 with n_head % n_kv == 0";
        return false;
    }
    if (cfg.dim <= 0) {
        err = "invalid config: dim must be > 0";
        return false;
    }
    if (!std::isfinite(cfg.scale)) {
        err = "invalid config: scale is NaN or inf";
        return false;
    }
    if (cfg.top_m <= 0) {
        err = "invalid config: top_m must be > 0";
        return false;
    }
    if (cfg.cap < cfg.top_m) {
        err = "invalid config: cap < top_m";
        return false;
    }
    if (cfg.n_threads <= 0) {
        err = "invalid config: n_threads must be > 0";
        return false;
    }
    if (cfg.lag != 0 && cfg.lag != 1) {
        err = "invalid config: lag must be 0 or 1";
        return false;
    }
    if (n_rows <= 0) {
        err = "invalid input: n_rows <= 0";
        return false;
    }
    if (cand.empty()) {
        err = "invalid input: cand is empty";
        return false;
    }
    if (q == nullptr || kmean == nullptr) {
        err = "invalid input: null pointer for q or kmean";
        return false;
    }

    const int n_cand = static_cast<int>(cand.size());
    for (int i = 0; i < n_cand; ++i) {
        if (cand[static_cast<std::size_t>(i)] < 0) {
            err = "invalid input: cand contains negative page id";
            return false;
        }
        if (i > 0 && cand[static_cast<std::size_t>(i)] <= cand[static_cast<std::size_t>(i - 1)]) {
            err = "invalid input: cand is not strictly ascending";
            return false;
        }
    }

    const std::size_t q_count =
        static_cast<std::size_t>(n_rows) * static_cast<std::size_t>(cfg.n_head) *
        static_cast<std::size_t>(cfg.dim);
    const std::size_t k_count =
        static_cast<std::size_t>(cfg.n_kv) * static_cast<std::size_t>(n_cand) *
        static_cast<std::size_t>(cfg.dim);

    if (!all_finite_f32(q, q_count)) {
        err = "invalid input: q contains NaN or inf";
        return false;
    }
    if (!all_finite_f32(kmean, k_count)) {
        err = "invalid input: kmean contains NaN or inf";
        return false;
    }

    // 2. Parallel row scoring (bit-identical regardless of cfg.n_threads).
    const int heads_per_kv = cfg.n_head / cfg.n_kv;
    const int m_eff = (std::min)(cfg.top_m, n_cand);
    const std::size_t dim_u = static_cast<std::size_t>(cfg.dim);
    const std::size_t n_cand_u = static_cast<std::size_t>(n_cand);
    const std::size_t n_head_u = static_cast<std::size_t>(cfg.n_head);
    const std::size_t top_m_u = static_cast<std::size_t>(cfg.top_m);

    std::vector<int> top_tmp(static_cast<std::size_t>(n_rows) * top_m_u, -1);
    std::vector<double> scores_tmp;
    if (out_scores != nullptr) {
        scores_tmp.assign(static_cast<std::size_t>(n_rows) * n_cand_u, 0.0);
    }

    std::atomic<int> runtime_bad(0);

    auto worker = [&](int r_begin, int r_end) {
        constexpr int kRowBlock = 16;
        constexpr int kCandBlock = 64;

        const int max_rb = (std::min)(kRowBlock, r_end - r_begin);
        std::vector<float> a_tile(
            static_cast<std::size_t>(max_rb) * static_cast<std::size_t>(heads_per_kv) * n_cand_u);
        std::vector<double> score_blk(static_cast<std::size_t>(max_rb) * n_cand_u);
        std::vector<double> exp_buf(n_cand_u);
        std::vector<int> idx_buf(n_cand_u);

        for (int r0 = r_begin; r0 < r_end; r0 += kRowBlock) {
            if (runtime_bad.load(std::memory_order_relaxed) != 0) {
                return;
            }
            const int rb = (std::min)(kRowBlock, r_end - r0);
            std::fill(
                score_blk.begin(),
                score_blk.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(rb) * n_cand_u),
                0.0);

            // Process KV groups g = 0 .. n_kv - 1 -> exact head order h = 0 .. n_head - 1.
            for (int g = 0; g < cfg.n_kv; ++g) {
                const float* k_g = kmean + static_cast<std::size_t>(g) * n_cand_u * dim_u;
                const int h_base = g * heads_per_kv;

                // Cache-blocked dot products: 64 candidates (64 KiB for dim=256) stay L2-resident
                // across all `rb * heads_per_kv` query vectors.
                for (int c0 = 0; c0 < n_cand; c0 += kCandBlock) {
                    const int c1 = (std::min)(c0 + kCandBlock, n_cand);
                    for (int dr = 0; dr < rb; ++dr) {
                        const int r = r0 + dr;
                        const float* q_row_g =
                            q + (static_cast<std::size_t>(r) * n_head_u + static_cast<std::size_t>(h_base)) * dim_u;
                        float* a_dr =
                            a_tile.data() +
                            static_cast<std::size_t>(dr) * static_cast<std::size_t>(heads_per_kv) * n_cand_u;

                        int hh = 0;
                        for (; hh + 2 <= heads_per_kv; hh += 2) {
                            const float* q0 = q_row_g + static_cast<std::size_t>(hh) * dim_u;
                            const float* q1 = q0 + dim_u;
                            float* out0 = a_dr + static_cast<std::size_t>(hh) * n_cand_u;
                            float* out1 = out0 + n_cand_u;

                            int c = c0;
                            for (; c + 4 <= c1; c += 4) {
                                const float* k0 = k_g + static_cast<std::size_t>(c) * dim_u;
                                dot_2q_4k(
                                    q0, q1,
                                    k0, k0 + dim_u, k0 + 2u * dim_u, k0 + 3u * dim_u,
                                    cfg.dim, cfg.scale,
                                    out0 + c, out1 + c);
                            }
                            for (; c < c1; ++c) {
                                const float* k0 = k_g + static_cast<std::size_t>(c) * dim_u;
                                dot_2q_1k(q0, q1, k0, cfg.dim, cfg.scale, out0 + c, out1 + c);
                            }
                        }
                        if (hh < heads_per_kv) {
                            const float* q0 = q_row_g + static_cast<std::size_t>(hh) * dim_u;
                            float* out0 = a_dr + static_cast<std::size_t>(hh) * n_cand_u;
                            int c = c0;
                            for (; c + 4 <= c1; c += 4) {
                                const float* k0 = k_g + static_cast<std::size_t>(c) * dim_u;
                                dot_1q_4k(
                                    q0,
                                    k0, k0 + dim_u, k0 + 2u * dim_u, k0 + 3u * dim_u,
                                    cfg.dim, cfg.scale,
                                    out0 + c);
                            }
                            for (; c < c1; ++c) {
                                const float* k0 = k_g + static_cast<std::size_t>(c) * dim_u;
                                dot_1q_1k(q0, k0, cfg.dim, cfg.scale, out0 + c);
                            }
                        }
                    }
                }

                // Exact double softmax & accumulation in ascending h = h_base + 0 .. heads_per_kv - 1.
                for (int dr = 0; dr < rb; ++dr) {
                    const float* a_dr =
                        a_tile.data() +
                        static_cast<std::size_t>(dr) * static_cast<std::size_t>(heads_per_kv) * n_cand_u;
                    double* sc_dr = score_blk.data() + static_cast<std::size_t>(dr) * n_cand_u;

                    for (int hh = 0; hh < heads_per_kv; ++hh) {
                        const float* a_h = a_dr + static_cast<std::size_t>(hh) * n_cand_u;
                        if (!all_finite_f32(a_h, n_cand_u)) {
                            runtime_bad.store(1, std::memory_order_relaxed);
                            return;
                        }
                        double max_a = static_cast<double>(a_h[0]);
                        for (int c = 1; c < n_cand; ++c) {
                            const double v = static_cast<double>(a_h[c]);
                            if (v > max_a) {
                                max_a = v;
                            }
                        }
                        double sum_e = 0.0;
                        for (int c = 0; c < n_cand; ++c) {
                            const double e = std::exp(static_cast<double>(a_h[c]) - max_a);
                            exp_buf[static_cast<std::size_t>(c)] = e;
                            sum_e += e;
                        }
                        if (!std::isfinite(sum_e) || sum_e <= 0.0) {
                            runtime_bad.store(1, std::memory_order_relaxed);
                            return;
                        }
                        for (int c = 0; c < n_cand; ++c) {
                            sc_dr[c] += exp_buf[static_cast<std::size_t>(c)] / sum_e;
                        }
                    }
                }
            }

            // Rank candidates per row: descending score, tie-break LARGER page id first.
            for (int dr = 0; dr < rb; ++dr) {
                const int r = r0 + dr;
                const double* sc_dr = score_blk.data() + static_cast<std::size_t>(dr) * n_cand_u;
                if (out_scores != nullptr) {
                    std::copy(
                        sc_dr,
                        sc_dr + n_cand_u,
                        scores_tmp.data() + static_cast<std::size_t>(r) * n_cand_u);
                }
                for (int c = 0; c < n_cand; ++c) {
                    idx_buf[static_cast<std::size_t>(c)] = c;
                }
                auto cmp = [&](int i, int j) noexcept {
                    const double si = sc_dr[i];
                    const double sj = sc_dr[j];
                    if (si != sj) {
                        return si > sj;
                    }
                    return cand[static_cast<std::size_t>(i)] > cand[static_cast<std::size_t>(j)];
                };
                std::partial_sort(
                    idx_buf.begin(),
                    idx_buf.begin() + static_cast<std::ptrdiff_t>(m_eff),
                    idx_buf.end(),
                    cmp);

                int* top_r = top_tmp.data() + static_cast<std::size_t>(r) * top_m_u;
                for (int k = 0; k < m_eff; ++k) {
                    top_r[k] = cand[static_cast<std::size_t>(idx_buf[static_cast<std::size_t>(k)])];
                }
                for (int k = m_eff; k < cfg.top_m; ++k) {
                    top_r[k] = -1;
                }
            }
        }
    };

    const int eff_threads = (std::min)(cfg.n_threads, n_rows);
    if (eff_threads <= 1) {
        worker(0, n_rows);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(static_cast<std::size_t>(eff_threads - 1));
        for (int t = 1; t < eff_threads; ++t) {
            const int rb = static_cast<int>((static_cast<std::int64_t>(n_rows) * t) / eff_threads);
            const int re = static_cast<int>((static_cast<std::int64_t>(n_rows) * (t + 1)) / eff_threads);
            threads.emplace_back(worker, rb, re);
        }
        worker(0, static_cast<int>(static_cast<std::int64_t>(n_rows) / eff_threads));
        for (auto& th : threads) {
            th.join();
        }
    }

    if (runtime_bad.load(std::memory_order_relaxed) != 0) {
        err = "runtime error: non-finite attention logit or softmax denominator";
        return false;
    }

    // 3. Sequential LRU store update in row order r = 0 .. n_rows - 1.
    visible.clear();
    visible.resize(static_cast<std::size_t>(n_rows));
    loaded.assign(static_cast<std::size_t>(n_rows), 0);

    for (int r = 0; r < n_rows; ++r) {
        auto& vis_r = visible[static_cast<std::size_t>(r)];
        if (cfg.lag == 1) {
            vis_r = store.lru_;
            std::sort(vis_r.begin(), vis_r.end());
        }

        const int* top_r = top_tmp.data() + static_cast<std::size_t>(r) * top_m_u;
        int newly_loaded = 0;
        // Insert from lowest rank to highest rank so rank 0 becomes newest.
        for (int k = m_eff - 1; k >= 0; --k) {
            if (store.touch_or_insert(top_r[k])) {
                ++newly_loaded;
            }
        }
        // Evict oldest items exceeding cap AFTER all m_eff insertions.
        store.evict_to_cap(cfg.cap);

        loaded[static_cast<std::size_t>(r)] = newly_loaded;
        if (cfg.lag == 0) {
            vis_r = store.lru_;
            std::sort(vis_r.begin(), vis_r.end());
        }
    }

    top = std::move(top_tmp);
    if (out_scores != nullptr) {
        *out_scores = std::move(scores_tmp);
    }
    return true;
}

}  // namespace detail

// Compute 64-row page means (accumulated in double, cast to float).
// k_rows: float [n_pages * 64][256], out: float [n_pages][256].
inline void page_means(const float* k_rows, int n_pages, float* out) {
    if (k_rows == nullptr || out == nullptr || n_pages <= 0) {
        return;
    }
    constexpr int kPageTokens = 64;
    constexpr int kDim = 256;
    constexpr double kInvPageTokens = 1.0 / 64.0;

    double acc[kDim];
    for (int p = 0; p < n_pages; ++p) {
        for (int d = 0; d < kDim; ++d) {
            acc[d] = 0.0;
        }
        const float* page_base =
            k_rows + static_cast<std::size_t>(p) * static_cast<std::size_t>(kPageTokens) *
                         static_cast<std::size_t>(kDim);
        for (int t = 0; t < kPageTokens; ++t) {
            const float* row = page_base + static_cast<std::size_t>(t) * static_cast<std::size_t>(kDim);
            for (int d = 0; d < kDim; ++d) {
                acc[d] += static_cast<double>(row[d]);
            }
        }
        float* dst = out + static_cast<std::size_t>(p) * static_cast<std::size_t>(kDim);
        for (int d = 0; d < kDim; ++d) {
            dst[d] = static_cast<float>(acc[d] * kInvPageTokens);
        }
    }
}

// Primary API: score rows in parallel, update per-layer LRU store sequentially.
// `visible[r]` holds the post-eviction visible page IDs for row `r` (sorted ascending).
inline bool search_rows(
    const Config& cfg,
    const float* q,
    int n_rows,
    const float* kmean,
    const std::vector<int>& cand,
    LayerStore& store,
    std::vector<std::vector<int>>& visible,
    std::vector<int>& top,
    std::vector<int>& loaded,
    std::string& err) {
    return detail::search_rows_impl(
        cfg, q, n_rows, kmean, cand, store, visible, top, loaded, nullptr, err);
}

// Extended API (identical computation, also returns row x cand double scores for verification).
inline bool search_rows_with_scores(
    const Config& cfg,
    const float* q,
    int n_rows,
    const float* kmean,
    const std::vector<int>& cand,
    LayerStore& store,
    std::vector<std::vector<int>>& visible,
    std::vector<int>& top,
    std::vector<int>& loaded,
    std::vector<double>& out_scores,
    std::string& err) {
    return detail::search_rows_impl(
        cfg, q, n_rows, kmean, cand, store, visible, top, loaded, &out_scores, err);
}

}  // namespace aps

#undef APS_USE_AVX2_FMA
