#pragma once

// Calibrated summary-row builder for evicted KV pages.
// Header-only C++17 (MSVC cl /O2 /EHsc /std:c++17 /utf-8 /MD /W3).
// External dependency: <ggml.h> ONLY (+ C++17 stdlib and <immintrin.h>/<intrin.h>).
// Public functions never throw exceptions (all errors return false with reason in `err`).

#include <ggml.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <immintrin.h>
#include <intrin.h>
#define SCAL_HAVE_AVX2_INTRINSICS 1
#elif defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define SCAL_HAVE_AVX2_INTRINSICS 1
#else
#define SCAL_HAVE_AVX2_INTRINSICS 0
#endif

namespace scal {

struct Config {
    int n_head = 24;
    int n_kv = 4;
    int dim = 256;
    float scale = 0.0625f;
    int calib_rows = 64;
    double clip = 3.0;
    double ridge = 1e-2;
};

struct LayerCalib {
    size_t n_tokens = 0;
    std::vector<double> amount;  /* [n_kv][n_tokens] = a_i */
    std::vector<double> mx, z;   /* [n_kv][R] */
    std::vector<float> q;        /* [n_kv][R][dim] queries in use */
    std::vector<float> d;        /* [n_kv][dim] */
};

struct RowInfo {
    double mass[4], est[4], beta[4];
    bool clipped[4];
};

namespace detail {

inline bool all_finite_f32(const float* p, size_t n) noexcept {
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(p[i])) {
            return false;
        }
    }
    return true;
}

inline bool all_finite_f64(const double* p, size_t n) noexcept {
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(p[i])) {
            return false;
        }
    }
    return true;
}

inline bool detect_avx2_fma() noexcept {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    int info[4] = {0, 0, 0, 0};
    __cpuidex(info, 0, 0);
    if (info[0] < 7) {
        return false;
    }
    __cpuidex(info, 1, 0);
    const bool has_osxsave = (info[2] & (1 << 27)) != 0;
    const bool has_avx     = (info[2] & (1 << 28)) != 0;
    const bool has_fma     = (info[2] & (1 << 12)) != 0;
    if (!has_osxsave || !has_avx || !has_fma) {
        return false;
    }
    const unsigned long long xcr0 = _xgetbv(0);
    if ((xcr0 & 6ull) != 6ull) {
        return false;
    }
    __cpuidex(info, 7, 0);
    const bool has_avx2 = (info[1] & (1 << 5)) != 0;
    return has_avx2;
#elif defined(__AVX2__) && defined(__FMA__)
    return true;
#else
    return false;
#endif
}

inline bool has_avx2_fma() noexcept {
    static const bool supported = detect_avx2_fma();
    return supported;
}

// Scalar reference block GEMM: out_z[i * R + r] = scale * dot(K[i], Q[r]), updates mx[r].
inline void gemm_block_scalar(
    const float* K,
    size_t n_tok,
    const float* Q,
    size_t R,
    int dim,
    float scale,
    float* out_z,
    double* mx) noexcept {
    const size_t dim_u = static_cast<size_t>(dim);
    for (size_t i = 0; i < n_tok; ++i) {
        const float* ki = K + i * dim_u;
        float* zi = out_z + i * R;
        for (size_t r = 0; r < R; ++r) {
            const float* qr = Q + r * dim_u;
            float acc = 0.0f;
            for (int d = 0; d < dim; ++d) {
                acc += ki[d] * qr[d];
            }
            const float v = scale * acc;
            zi[r] = v;
            const double vd = static_cast<double>(v);
            if (vd > mx[r]) {
                mx[r] = vd;
            }
        }
    }
}

// ALL AVX2 + FMA instructions in this header are confined strictly to this single function.
#if SCAL_HAVE_AVX2_INTRINSICS
#if defined(_MSC_VER)
__declspec(noinline)
#endif
inline void gemm_block_avx2_fma(
    const float* K,
    size_t n_tok,
    const float* Q,
    size_t R,
    int dim,
    float scale,
    float* out_z,
    double* mx) noexcept {
#define SCAL_HSUM8(vec_, dst_)                                        \
    do {                                                              \
        const __m128 lo_ = _mm256_castps256_ps128((vec_));            \
        const __m128 hi_ = _mm256_extractf128_ps((vec_), 1);          \
        const __m128 s_ = _mm_add_ps(lo_, hi_);                       \
        const __m128 shuf_ = _mm_movehdup_ps(s_);                     \
        const __m128 sums_ = _mm_add_ps(s_, shuf_);                   \
        const __m128 hi2_ = _mm_movehl_ps(shuf_, sums_);              \
        (dst_) = _mm_cvtss_f32(_mm_add_ss(sums_, hi2_));              \
    } while (0)

    const size_t dim_u = static_cast<size_t>(dim);
    constexpr size_t kQTile = 32u;

    for (size_t r0 = 0; r0 < R; r0 += kQTile) {
        const size_t r1 = (std::min)(r0 + kQTile, R);
        size_t i = 0;

        // 2 token rows x 4 query columns = 8 independent FMA chains (11 YMM live, zero spill).
        for (; i + 2u <= n_tok; i += 2u) {
            const float* k0 = K + i * dim_u;
            const float* k1 = k0 + dim_u;
            float* z0 = out_z + i * R;
            float* z1 = z0 + R;

            size_t r = r0;
            for (; r + 4u <= r1; r += 4u) {
                const float* q0 = Q + r * dim_u;
                const float* q1 = q0 + dim_u;
                const float* q2 = q0 + 2u * dim_u;
                const float* q3 = q0 + 3u * dim_u;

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
                    const __m256 kv0 = _mm256_loadu_ps(k0 + d);
                    const __m256 kv1 = _mm256_loadu_ps(k1 + d);

                    const __m256 qv0 = _mm256_loadu_ps(q0 + d);
                    a00 = _mm256_fmadd_ps(kv0, qv0, a00);
                    a10 = _mm256_fmadd_ps(kv1, qv0, a10);

                    const __m256 qv1 = _mm256_loadu_ps(q1 + d);
                    a01 = _mm256_fmadd_ps(kv0, qv1, a01);
                    a11 = _mm256_fmadd_ps(kv1, qv1, a11);

                    const __m256 qv2 = _mm256_loadu_ps(q2 + d);
                    a02 = _mm256_fmadd_ps(kv0, qv2, a02);
                    a12 = _mm256_fmadd_ps(kv1, qv2, a12);

                    const __m256 qv3 = _mm256_loadu_ps(q3 + d);
                    a03 = _mm256_fmadd_ps(kv0, qv3, a03);
                    a13 = _mm256_fmadd_ps(kv1, qv3, a13);
                }

                float s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f;
                float s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f;
                SCAL_HSUM8(a00, s00);
                SCAL_HSUM8(a01, s01);
                SCAL_HSUM8(a02, s02);
                SCAL_HSUM8(a03, s03);
                SCAL_HSUM8(a10, s10);
                SCAL_HSUM8(a11, s11);
                SCAL_HSUM8(a12, s12);
                SCAL_HSUM8(a13, s13);
                for (; d < dim; ++d) {
                    const float x0 = k0[d], x1 = k1[d];
                    s00 += x0 * q0[d]; s10 += x1 * q0[d];
                    s01 += x0 * q1[d]; s11 += x1 * q1[d];
                    s02 += x0 * q2[d]; s12 += x1 * q2[d];
                    s03 += x0 * q3[d]; s13 += x1 * q3[d];
                }

                const float v0[4] = {scale * s00, scale * s01, scale * s02, scale * s03};
                const float v1[4] = {scale * s10, scale * s11, scale * s12, scale * s13};
                for (size_t u = 0; u < 4u; ++u) {
                    z0[r + u] = v0[u];
                    z1[r + u] = v1[u];
                    const double m2 = (std::max)(static_cast<double>(v0[u]), static_cast<double>(v1[u]));
                    if (m2 > mx[r + u]) {
                        mx[r + u] = m2;
                    }
                }
            }

            // Remaining Q cols (< 4) for 2 token rows.
            for (; r < r1; ++r) {
                const float* qr = Q + r * dim_u;
                __m256 a0 = _mm256_setzero_ps();
                __m256 a1 = _mm256_setzero_ps();
                int d = 0;
                for (; d + 8 <= dim; d += 8) {
                    const __m256 qv = _mm256_loadu_ps(qr + d);
                    a0 = _mm256_fmadd_ps(_mm256_loadu_ps(k0 + d), qv, a0);
                    a1 = _mm256_fmadd_ps(_mm256_loadu_ps(k1 + d), qv, a1);
                }
                float s0 = 0.0f, s1 = 0.0f;
                SCAL_HSUM8(a0, s0);
                SCAL_HSUM8(a1, s1);
                for (; d < dim; ++d) {
                    const float y = qr[d];
                    s0 += k0[d] * y;
                    s1 += k1[d] * y;
                }
                const float v0 = scale * s0;
                const float v1 = scale * s1;
                z0[r] = v0;
                z1[r] = v1;
                const double m2 = (std::max)(static_cast<double>(v0), static_cast<double>(v1));
                if (m2 > mx[r]) {
                    mx[r] = m2;
                }
            }
        }

        // Remaining odd token row (if n_tok % 2 == 1).
        if (i < n_tok) {
            const float* k0 = K + i * dim_u;
            float* z0 = out_z + i * R;
            size_t r = r0;
            for (; r + 4u <= r1; r += 4u) {
                const float* q0 = Q + r * dim_u;
                const float* q1 = q0 + dim_u;
                const float* q2 = q0 + 2u * dim_u;
                const float* q3 = q0 + 3u * dim_u;
                __m256 a0 = _mm256_setzero_ps();
                __m256 a1 = _mm256_setzero_ps();
                __m256 a2 = _mm256_setzero_ps();
                __m256 a3 = _mm256_setzero_ps();
                int d = 0;
                for (; d + 8 <= dim; d += 8) {
                    const __m256 kv = _mm256_loadu_ps(k0 + d);
                    a0 = _mm256_fmadd_ps(kv, _mm256_loadu_ps(q0 + d), a0);
                    a1 = _mm256_fmadd_ps(kv, _mm256_loadu_ps(q1 + d), a1);
                    a2 = _mm256_fmadd_ps(kv, _mm256_loadu_ps(q2 + d), a2);
                    a3 = _mm256_fmadd_ps(kv, _mm256_loadu_ps(q3 + d), a3);
                }
                float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                SCAL_HSUM8(a0, s[0]);
                SCAL_HSUM8(a1, s[1]);
                SCAL_HSUM8(a2, s[2]);
                SCAL_HSUM8(a3, s[3]);
                for (; d < dim; ++d) {
                    const float x = k0[d];
                    s[0] += x * q0[d];
                    s[1] += x * q1[d];
                    s[2] += x * q2[d];
                    s[3] += x * q3[d];
                }
                for (size_t u = 0; u < 4u; ++u) {
                    const float v = scale * s[u];
                    z0[r + u] = v;
                    const double vd = static_cast<double>(v);
                    if (vd > mx[r + u]) {
                        mx[r + u] = vd;
                    }
                }
            }
            for (; r < r1; ++r) {
                const float* qr = Q + r * dim_u;
                __m256 a0 = _mm256_setzero_ps();
                int d = 0;
                for (; d + 8 <= dim; d += 8) {
                    a0 = _mm256_fmadd_ps(_mm256_loadu_ps(k0 + d), _mm256_loadu_ps(qr + d), a0);
                }
                float s0 = 0.0f;
                SCAL_HSUM8(a0, s0);
                for (; d < dim; ++d) {
                    s0 += k0[d] * qr[d];
                }
                const float v = scale * s0;
                z0[r] = v;
                const double vd = static_cast<double>(v);
                if (vd > mx[r]) {
                    mx[r] = vd;
                }
            }
        }
    }

    _mm256_zeroupper();
#undef SCAL_HSUM8
}
#endif  // SCAL_HAVE_AVX2_INTRINSICS

inline void gemm_block_dispatch(
    const float* K,
    size_t n_tok,
    const float* Q,
    size_t R,
    int dim,
    float scale,
    float* out_z,
    double* mx,
    bool use_avx2) noexcept {
#if SCAL_HAVE_AVX2_INTRINSICS
    if (use_avx2 && has_avx2_fma()) {
        gemm_block_avx2_fma(K, n_tok, Q, R, dim, scale, out_z, mx);
        return;
    }
#else
    (void)use_avx2;
#endif
    gemm_block_scalar(K, n_tok, Q, R, dim, scale, out_z, mx);
}

// Double-precision Cholesky solver for SPD matrix M (n x n, row-major): M * x = b.
inline bool cholesky_solve(
    const std::vector<double>& M,
    const std::vector<double>& b,
    int n,
    std::vector<double>& x) {
    const size_t nu = static_cast<size_t>(n);
    std::vector<double> L(nu * nu, 0.0);

    for (size_t i = 0; i < nu; ++i) {
        for (size_t j = 0; j <= i; ++j) {
            double sum = M[i * nu + j];
            for (size_t k = 0; k < j; ++k) {
                sum -= L[i * nu + k] * L[j * nu + k];
            }
            if (i == j) {
                if (!(sum > 0.0) || !std::isfinite(sum)) {
                    return false;
                }
                L[i * nu + j] = std::sqrt(sum);
            } else {
                L[i * nu + j] = sum / L[j * nu + j];
            }
        }
    }

    std::vector<double> y(nu, 0.0);
    for (size_t i = 0; i < nu; ++i) {
        double sum = b[i];
        for (size_t k = 0; k < i; ++k) {
            sum -= L[i * nu + k] * y[k];
        }
        y[i] = sum / L[i * nu + i];
    }

    x.assign(nu, 0.0);
    for (size_t ii = nu; ii > 0; --ii) {
        const size_t i = ii - 1u;
        double sum = y[i];
        for (size_t k = i + 1u; k < nu; ++k) {
            sum -= L[k * nu + i] * x[k];
        }
        x[i] = sum / L[i * nu + i];
        if (!std::isfinite(x[i])) {
            return false;
        }
    }
    return true;
}

inline bool validate_config_and_traits(
    const Config& cfg,
    const ggml_type_traits*& traits_out,
    size_t& expected_row_bytes,
    size_t& head_bytes,
    std::string& err) {
    if (cfg.n_head <= 0 || cfg.n_kv <= 0 || cfg.n_kv > 4 || (cfg.n_head % cfg.n_kv) != 0) {
        err = "invalid config: n_head>0, 1<=n_kv<=4, and n_head % n_kv == 0 required";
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
    if (cfg.calib_rows <= 0) {
        err = "invalid config: calib_rows must be > 0";
        return false;
    }
    if (!std::isfinite(cfg.clip) || cfg.clip < 0.0) {
        err = "invalid config: clip must be finite and >= 0";
        return false;
    }
    if (!std::isfinite(cfg.ridge) || cfg.ridge <= 0.0) {
        err = "invalid config: ridge must be finite and > 0";
        return false;
    }

    traits_out = ggml_get_type_traits(GGML_TYPE_Q4_0);
    if (traits_out == nullptr || traits_out->to_float == nullptr || traits_out->from_float_ref == nullptr) {
        err = "ggml Q4_0 type traits unavailable";
        return false;
    }
    if (traits_out->blck_size <= 0 || (static_cast<int64_t>(cfg.dim) % traits_out->blck_size) != 0) {
        err = "invalid config: dim must be a multiple of Q4_0 block size";
        return false;
    }
    head_bytes = ggml_row_size(GGML_TYPE_Q4_0, static_cast<int64_t>(cfg.dim));
    expected_row_bytes =
        ggml_row_size(GGML_TYPE_Q4_0, static_cast<int64_t>(cfg.n_kv) * static_cast<int64_t>(cfg.dim));
    if (head_bytes * static_cast<size_t>(cfg.n_kv) != expected_row_bytes) {
        err = "internal Q4_0 row_size mismatch";
        return false;
    }
    return true;
}

inline bool calibrate_layer_impl(
    const Config& cfg,
    const uint8_t* k_rows,
    size_t n_tokens,
    size_t row_bytes,
    const float* q_all,
    size_t n_rows,
    LayerCalib& out,
    std::string& err,
    bool use_avx2) {
    err.clear();

    const ggml_type_traits* traits = nullptr;
    size_t expected_row_bytes = 0;
    size_t head_bytes = 0;
    if (!validate_config_and_traits(cfg, traits, expected_row_bytes, head_bytes, err)) {
        return false;
    }
    if (k_rows == nullptr || q_all == nullptr) {
        err = "invalid input: null pointer for k_rows or q_all";
        return false;
    }
    if (n_tokens == 0) {
        err = "invalid input: n_tokens == 0";
        return false;
    }
    if (row_bytes != expected_row_bytes) {
        err = "invalid input: row_bytes does not match Q4_0 row size for n_kv * dim";
        return false;
    }
    const size_t N = static_cast<size_t>(cfg.calib_rows);
    if (n_rows == 0 || N > n_rows) {
        err = "invalid input: n_rows == 0 or calib_rows > n_rows";
        return false;
    }

    const size_t n_kv_u = static_cast<size_t>(cfg.n_kv);
    const size_t n_head_u = static_cast<size_t>(cfg.n_head);
    const size_t dim_u = static_cast<size_t>(cfg.dim);
    const size_t hpg_u = n_head_u / n_kv_u;
    const size_t R = hpg_u * N;

    // Validate all input Q floats are finite.
    if (!all_finite_f32(q_all, n_rows * n_head_u * dim_u)) {
        err = "invalid input: q_all contains NaN or inf";
        return false;
    }

    LayerCalib cal;
    cal.n_tokens = n_tokens;
    cal.amount.assign(n_kv_u * n_tokens, 1e-9);
    cal.mx.assign(n_kv_u * R, -std::numeric_limits<double>::infinity());
    cal.z.assign(n_kv_u * R, 0.0);
    cal.q.assign(n_kv_u * R * dim_u, 0.0f);
    cal.d.assign(n_kv_u * dim_u, 0.0f);

    // Extract calibration Q rows at step = n_rows / N (rows 0, step, 2*step, ...).
    const size_t step = n_rows / N;
    for (size_t g = 0; g < n_kv_u; ++g) {
        float* q_g = cal.q.data() + g * R * dim_u;
        const size_t h_base = g * hpg_u;
        for (size_t j = 0; j < N; ++j) {
            const size_t row = j * step;
            const float* src = q_all + (row * n_head_u + h_base) * dim_u;
            float* dst = q_g + (j * hpg_u) * dim_u;
            std::memcpy(dst, src, hpg_u * dim_u * sizeof(float));
        }
    }

    // Memory cap <= 300 MB per layer: cap temporary z_buf at <= 200 MB by tiling R if needed.
    // For n_tokens = 122,752 and R = 384, n_tokens * R * 4 B = 188.5 MB -> single R tile!
    constexpr size_t kMaxZBufBytes = size_t{200u} * 1024u * 1024u;
    const size_t max_r_tile = (std::max)(size_t{1u}, kMaxZBufBytes / (n_tokens * sizeof(float)));
    const size_t R_tile_cap = (std::min)(R, max_r_tile);

    constexpr size_t kTokChunk = 256u;
    std::vector<float> k_chunk(kTokChunk * dim_u);
    std::vector<float> z_buf(n_tokens * R_tile_cap);
    std::vector<double> inv_z(R_tile_cap, 0.0);

    std::vector<double> G(dim_u * dim_u, 0.0);
    std::vector<double> rhs(dim_u, 0.0);
    std::vector<double> d_sol(dim_u, 0.0);

    for (size_t g = 0; g < n_kv_u; ++g) {
        const float* q_g = cal.q.data() + g * R * dim_u;
        double* amount_g = cal.amount.data() + g * n_tokens;
        double* mx_g = cal.mx.data() + g * R;
        double* z_g = cal.z.data() + g * R;

        // Steps 1 & 2: z_ir = s * (k_i . q_r), mx_r, W_ir = exp(z_ir - mx_r), Z_r, a_i.
        for (size_t rt0 = 0; rt0 < R; rt0 += R_tile_cap) {
            const size_t r_len = (std::min)(R_tile_cap, R - rt0);
            const float* q_tile = q_g + rt0 * dim_u;
            double* mx_tile = mx_g + rt0;
            double* z_tile = z_g + rt0;

            // Pass 1: chunked Q4_0 dequant + AVX2/scalar GEMM -> z_buf[n_tokens][r_len] + mx_tile.
            for (size_t i0 = 0; i0 < n_tokens; i0 += kTokChunk) {
                const size_t cnt = (std::min)(kTokChunk, n_tokens - i0);
                for (size_t b = 0; b < cnt; ++b) {
                    const uint8_t* src = k_rows + (i0 + b) * row_bytes + g * head_bytes;
                    traits->to_float(src, k_chunk.data() + b * dim_u, static_cast<int64_t>(cfg.dim));
                }
                if (!all_finite_f32(k_chunk.data(), cnt * dim_u)) {
                    err = "invalid input: dequantized k_rows contains NaN or inf";
                    return false;
                }
                gemm_block_dispatch(
                    k_chunk.data(), cnt, q_tile, r_len, cfg.dim, cfg.scale,
                    z_buf.data() + i0 * r_len, mx_tile, use_avx2);
            }

            if (!all_finite_f64(mx_tile, r_len)) {
                err = "runtime error: non-finite attention logit max";
                return false;
            }

            // Pass 2a: exact double std::exp(z_ir - mx_r), accumulate Z_r in double,
            // overwrite z_buf in-place with float(W_ir) (<= 6e-8 rel err, zero extra memory).
            for (size_t i = 0; i < n_tokens; ++i) {
                float* z_row = z_buf.data() + i * r_len;
                for (size_t r = 0; r < r_len; ++r) {
                    const float zf = z_row[r];
                    if (!std::isfinite(zf)) {
                        err = "runtime error: non-finite attention logit";
                        return false;
                    }
                    const double w = std::exp(static_cast<double>(zf) - mx_tile[r]);
                    z_tile[r] += w;
                    z_row[r] = static_cast<float>(w);
                }
            }

            for (size_t r = 0; r < r_len; ++r) {
                if (!std::isfinite(z_tile[r]) || !(z_tile[r] > 0.0)) {
                    err = "runtime error: invalid softmax normalizer Z_r";
                    return false;
                }
                inv_z[r] = 1.0 / z_tile[r];
            }

            // Pass 2b: accumulate a_i += sum_r W_ir / Z_r (amount_g was initialized to 1e-9).
            for (size_t i = 0; i < n_tokens; ++i) {
                const float* w_row = z_buf.data() + i * r_len;
                double acc_a = 0.0;
                for (size_t r = 0; r < r_len; ++r) {
                    acc_a += static_cast<double>(w_row[r]) * inv_z[r];
                }
                amount_g[i] += acc_a;
            }
        }

        // Step 6: A = [s * q_r] (R x dim), G = A^T A, lam = ridge * trace(G) / dim,
        //         d = (G + lam * I)^{-1} (A^T 1) via double Cholesky.
        std::fill(G.begin(), G.end(), 0.0);
        std::fill(rhs.begin(), rhs.end(), 0.0);
        const double sc_d = static_cast<double>(cfg.scale);

        for (size_t r = 0; r < R; ++r) {
            const float* qr = q_g + r * dim_u;
            for (size_t a = 0; a < dim_u; ++a) {
                const double aa = sc_d * static_cast<double>(qr[a]);
                rhs[a] += aa;
                double* G_a = G.data() + a * dim_u;
                for (size_t b = 0; b <= a; ++b) {
                    G_a[b] += aa * (sc_d * static_cast<double>(qr[b]));
                }
            }
        }
        for (size_t a = 0; a < dim_u; ++a) {
            for (size_t b = a + 1u; b < dim_u; ++b) {
                G[a * dim_u + b] = G[b * dim_u + a];
            }
        }

        double trace_g = 0.0;
        for (size_t a = 0; a < dim_u; ++a) {
            trace_g += G[a * dim_u + a];
        }

        float* d_g = cal.d.data() + g * dim_u;
        if (trace_g == 0.0) {
            std::fill(d_g, d_g + dim_u, 0.0f);
        } else {
            const double lam = cfg.ridge * (trace_g / static_cast<double>(cfg.dim));
            if (!(lam > 0.0) || !std::isfinite(lam)) {
                err = "runtime error: invalid ridge lambda";
                return false;
            }
            for (size_t a = 0; a < dim_u; ++a) {
                G[a * dim_u + a] += lam;
            }
            if (!cholesky_solve(G, rhs, cfg.dim, d_sol)) {
                err = "runtime error: Cholesky factorization failed";
                return false;
            }
            for (size_t a = 0; a < dim_u; ++a) {
                const float df = static_cast<float>(d_sol[a]);
                if (!std::isfinite(df)) {
                    err = "runtime error: non-finite d vector";
                    return false;
                }
                d_g[a] = df;
            }
        }
    }

    out = std::move(cal);
    return true;
}

}  // namespace detail

inline bool calibrate_layer(
    const Config& cfg,
    const uint8_t* k_rows,
    size_t n_tokens,
    size_t row_bytes,
    const float* q_all,
    size_t n_rows,
    LayerCalib& out,
    std::string& err) {
    try {
        return detail::calibrate_layer_impl(
            cfg, k_rows, n_tokens, row_bytes, q_all, n_rows, out, err, true);
    } catch (const std::exception& ex) {
        err = std::string("exception in calibrate_layer: ") + ex.what();
        return false;
    } catch (...) {
        err = "unknown exception in calibrate_layer";
        return false;
    }
}

inline bool make_row(
    const Config& cfg,
    const LayerCalib& cal,
    const uint8_t* k_rows,
    const uint8_t* v_rows,
    size_t row_bytes,
    size_t t0,
    size_t len,
    uint8_t* k_out,
    uint8_t* v_out,
    RowInfo* info,
    std::string& err) {
    try {
        err.clear();

        const ggml_type_traits* traits = nullptr;
        size_t expected_row_bytes = 0;
        size_t head_bytes = 0;
        if (!detail::validate_config_and_traits(cfg, traits, expected_row_bytes, head_bytes, err)) {
            return false;
        }
        if (k_rows == nullptr || v_rows == nullptr || k_out == nullptr || v_out == nullptr) {
            err = "invalid input: null pointer in make_row";
            return false;
        }
        if (row_bytes != expected_row_bytes) {
            err = "invalid input: row_bytes mismatch in make_row";
            return false;
        }
        if (cal.n_tokens == 0) {
            err = "invalid input: LayerCalib is empty (n_tokens == 0)";
            return false;
        }
        if (len == 0) {
            err = "invalid input: len == 0";
            return false;
        }
        if (t0 > cal.n_tokens || len > cal.n_tokens - t0) {
            err = "invalid input: [t0, t0 + len) out of calibration range";
            return false;
        }

        const size_t n_kv_u = static_cast<size_t>(cfg.n_kv);
        const size_t n_head_u = static_cast<size_t>(cfg.n_head);
        const size_t dim_u = static_cast<size_t>(cfg.dim);
        const size_t R = (n_head_u / n_kv_u) * static_cast<size_t>(cfg.calib_rows);

        if (cal.amount.size() != n_kv_u * cal.n_tokens ||
            cal.mx.size() != n_kv_u * R ||
            cal.z.size() != n_kv_u * R ||
            cal.q.size() != n_kv_u * R * dim_u ||
            cal.d.size() != n_kv_u * dim_u) {
            err = "invalid input: LayerCalib buffer sizes do not match Config";
            return false;
        }

        std::vector<float> k_tmp(dim_u);
        std::vector<float> v_tmp(dim_u);
        std::vector<double> kbar(dim_u);
        std::vector<double> vbar(dim_u);
        std::vector<float> k_row_f32(n_kv_u * dim_u, 0.0f);
        std::vector<float> v_row_f32(n_kv_u * dim_u, 0.0f);

        RowInfo local_info{};
        for (int g = 0; g < 4; ++g) {
            local_info.mass[g] = 0.0;
            local_info.est[g] = 0.0;
            local_info.beta[g] = 0.0;
            local_info.clipped[g] = false;
        }

        const double sc_d = static_cast<double>(cfg.scale);
        const double len_d = static_cast<double>(len);

        for (size_t g = 0; g < n_kv_u; ++g) {
            const double* amount_g = cal.amount.data() + g * cal.n_tokens;
            const double* mx_g = cal.mx.data() + g * R;
            const double* z_g = cal.z.data() + g * R;
            const float* q_g = cal.q.data() + g * R * dim_u;
            const float* d_g = cal.d.data() + g * dim_u;

            if (!detail::all_finite_f64(mx_g, R) || !detail::all_finite_f64(z_g, R) ||
                !detail::all_finite_f32(q_g, R * dim_u) || !detail::all_finite_f32(d_g, dim_u)) {
                err = "invalid input: LayerCalib contains NaN or inf";
                return false;
            }

            // Step 3: M = sum_{i in S} a_i, w_i = a_i / M, kbar = sum w_i k_i, vbar = sum w_i v_i.
            double M = 0.0;
            for (size_t u = 0; u < len; ++u) {
                const double ai = amount_g[t0 + u];
                if (!std::isfinite(ai) || !(ai > 0.0)) {
                    err = "invalid input: non-positive or non-finite amount in LayerCalib";
                    return false;
                }
                M += ai;
            }
            if (!std::isfinite(M) || !(M > 0.0)) {
                err = "runtime error: invalid mass M";
                return false;
            }

            std::fill(kbar.begin(), kbar.end(), 0.0);
            std::fill(vbar.begin(), vbar.end(), 0.0);

            for (size_t u = 0; u < len; ++u) {
                const size_t tok = t0 + u;
                traits->to_float(
                    k_rows + tok * row_bytes + g * head_bytes,
                    k_tmp.data(),
                    static_cast<int64_t>(cfg.dim));
                traits->to_float(
                    v_rows + tok * row_bytes + g * head_bytes,
                    v_tmp.data(),
                    static_cast<int64_t>(cfg.dim));
                if (!detail::all_finite_f32(k_tmp.data(), dim_u) ||
                    !detail::all_finite_f32(v_tmp.data(), dim_u)) {
                    err = "invalid input: dequantized k_rows or v_rows contains NaN or inf";
                    return false;
                }
                const double w = amount_g[tok] / M;
                for (size_t j = 0; j < dim_u; ++j) {
                    kbar[j] += w * static_cast<double>(k_tmp[j]);
                    vbar[j] += w * static_cast<double>(v_tmp[j]);
                }
            }

            // Step 4: e = sum_r len * exp(s * (kbar . q_r) - mx_r) / Z_r (double).
            double e = 0.0;
            for (size_t r = 0; r < R; ++r) {
                if (!(z_g[r] > 0.0)) {
                    err = "invalid input: non-positive Z_r in LayerCalib";
                    return false;
                }
                const float* qr = q_g + r * dim_u;
                double dot = 0.0;
                for (size_t j = 0; j < dim_u; ++j) {
                    dot += kbar[j] * static_cast<double>(qr[j]);
                }
                const double zr = sc_d * dot;
                e += len_d * std::exp(zr - mx_g[r]) / z_g[r];
            }
            if (!std::isfinite(e) || e < 0.0) {
                err = "runtime error: non-finite estimated mass e";
                return false;
            }

            // Step 5: beta = clip(ln((M + 1e-7) / (e + 1e-7)), -clip, +clip).
            double beta = std::log((M + 1e-7) / (e + 1e-7));
            if (!std::isfinite(beta)) {
                err = "runtime error: non-finite beta";
                return false;
            }
            bool clipped = false;
            if (beta > cfg.clip) {
                beta = cfg.clip;
                clipped = true;
            } else if (beta < -cfg.clip) {
                beta = -cfg.clip;
                clipped = true;
            }

            // Step 7: placed key = kbar + beta * d, placed value = vbar.
            float* k_dst = k_row_f32.data() + g * dim_u;
            float* v_dst = v_row_f32.data() + g * dim_u;
            for (size_t j = 0; j < dim_u; ++j) {
                const float kf = static_cast<float>(kbar[j] + beta * static_cast<double>(d_g[j]));
                const float vf = static_cast<float>(vbar[j]);
                if (!std::isfinite(kf) || !std::isfinite(vf)) {
                    err = "runtime error: non-finite output key or value";
                    return false;
                }
                k_dst[j] = kf;
                v_dst[j] = vf;
            }

            local_info.mass[g] = M;
            local_info.est[g] = e;
            local_info.beta[g] = beta;
            local_info.clipped[g] = clipped;
        }

        // Quantize all n_kv heads as one contiguous Q4_0 row using ggml's from_float_ref.
        const int64_t total_elems = static_cast<int64_t>(cfg.n_kv) * static_cast<int64_t>(cfg.dim);
        traits->from_float_ref(k_row_f32.data(), k_out, total_elems);
        traits->from_float_ref(v_row_f32.data(), v_out, total_elems);

        if (info != nullptr) {
            *info = local_info;
        }
        return true;
    } catch (const std::exception& ex) {
        err = std::string("exception in make_row: ") + ex.what();
        return false;
    } catch (...) {
        err = "unknown exception in make_row";
        return false;
    }
}

}  // namespace scal

#undef SCAL_HAVE_AVX2_INTRINSICS
