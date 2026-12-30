#pragma once

// Mini-engine Stage 3: Unified GPU Pool Stage (`pool_stage.hpp`)
//
//
// Design summary (`--fetch pool`):
//   - No mask rewriting EVER (`mask_writes_count == 0`): pool pages [0, F) live in physical
//     `seq_id = 0` cells `[0, F*64)` created naturally by reading tokens `[0, F*64)` with
//     `n_seq_max = 1, kv_unified = false`. Their logical positions are always old (`< prefix`),
//     so llama.cpp's native causal mask makes every pool slot visible across all 16 layers with
//     0 extra mask writes. Per-layer differentiation happens solely by placing layer-specific
//     shelf pages into each layer's `cache_k_l<il>` / `cache_v_l<il>` pool slots `[s*64, s*64+64)`.
//   - Document length <= F + W pages => 0 `seq_rm`, 0 evictions, 0 GPU pool overwrites =>
//     0-bit identical to Path A (dense).
//   - Graduation: when a page exits the W-page recent window, its 16-layer Q4_0 K/V is copied
//     to `ShelfRam`, its FP32 per-KV-head mean K (`aps::page_means`, bit-identical to
//     `gprep_stream.cpp:5855-5875`) is added to `fps::FastPageSearch` (if attn search active),
//     and:
//       * `p < F`: stays in pool slot `p`; `pool::PoolPlanner::graduate(p, pin)` (no `seq_rm`).
//       * `p >= F`: freed from recent ring via guarded `seq_rm` (`slot >= F*64`, `p1 <= last_pos`);
//         inserted into pool via `PoolPlanner::insert_all` if `pin || pool_insert_recent`.
//   - Continuation search (`none | text | attn | text+attn`):
//       * `text`: `tat_text_index::TextPageIndex` (1..7-gram, top `--text-m`, `--text-lo`,
//         graduated non-pinned non-excluded pages) -> `PoolPlanner::insert_all`.
//       * `attn`: 1-token lag `fps::FastPageSearch` on post-RoPE/QK-Norm/Hadamard F32 Q
//         captured in `cb_eval` (`Qcur-<il>` / Hadamard `MUL_MAT`) -> `PoolPlanner::insert_layer`.
//   - Verification (all fail-closed, exit code 2):
//       * Read-only mask audit (first, last, every 16th decode): confirms all pool cells `[0, active_F*64)`
//         and recent/causal cells are `0x0000` and all other cells are `0xFC00`.
//       * Random 32-spot GPU-vs-Shelf full K/V `memcmp` every 8th decode (+ first/second/final & before
//         overwriting any unchecked slot).
//       * Per-step causality audit (`last_insert_row <= r` and `attn_source_row < r`).
//       * Intentional faults (`pool-wrong-page`, `pool-wrong-record`) guaranteed caught by verification.
//
// Only invokes the exact `pool::PoolPlanner` public API.

#include <ggml.h>
#include <ggml-backend.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pool_planner.hpp"
#include "kv_slot_tracker.hpp"
#include "shelf_ram.hpp"
#include "kv_page_mover.hpp"
#include "fetch_text_stage.hpp"
#include "pool_shelf.hpp"
#include "k_rotate.hpp"
#include "pos_squeeze.hpp"

#if defined(__has_include)
#  if __has_include("fast_page_search.hpp")
#    include "fast_page_search.hpp"
#  else
#    include "../../x14-fastsearch/fast_page_search.hpp"
#  endif
#else
#  include "../../x14-fastsearch/fast_page_search.hpp"
#endif

namespace x15_mini {

enum class PoolSearchMode {
    kNone = 0,
    kText = 1,
    kAttn = 2,
    kTextAttn = 3,
};

enum class PoolAuditMode {
    kFull = 0,
    kLight = 1,
};

enum class PoolReadFetchMode {
    kNone = 0,
    kText = 1,
};

inline bool parse_pool_read_fetch_mode(const std::string & s, PoolReadFetchMode & out) noexcept {
    if (s == "none") {
        out = PoolReadFetchMode::kNone;
        return true;
    }
    if (s == "text") {
        out = PoolReadFetchMode::kText;
        return true;
    }
    return false;
}

inline const char * pool_read_fetch_mode_name(PoolReadFetchMode m) noexcept {
    return (m == PoolReadFetchMode::kText) ? "text" : "none";
}

// per-batch merged page cap during prefill text retrieval: `(F - pinned) / 2`.
inline size_t compute_read_fetch_batch_cap(uint32_t pool_pages, uint64_t pinned_pages_count) noexcept {
    if (static_cast<uint64_t>(pool_pages) <= pinned_pages_count) {
        return 0u;
    }
    return static_cast<size_t>((static_cast<uint64_t>(pool_pages) - pinned_pages_count) / 2ull);
}

// merge per-token `text_idx.rank(...)` lists across a prefill batch (`--batch` tokens).
// Conceptual forward order: concatenate each token's ranked pages worst-to-best in token order,
// deduplicate keeping ONLY each page's LAST occurrence, and keep ONLY the last `cap` unique pages
// (dropping older tokens' pages from the front, counted in `dropped_out`).
// Outputs `pages_best_first_out` in newest/best-first order so passing directly to
// `PoolPlanner::insert_all` (which processes `i = n-1 down to 0`) inserts oldest-worst first and
// leaves the last token's top-1 page as the most-recently-used slot!
inline void merge_read_fetch_batch_pages(
    const std::vector<std::vector<uint32_t>> & per_tok_ranked,
    size_t max_pages,
    size_t cap,
    std::vector<uint8_t> & seen_scratch,
    std::vector<int> & pages_best_first_out,
    uint64_t & unique_total_out,
    uint64_t & dropped_out
) {
    pages_best_first_out.clear();
    unique_total_out = 0ull;
    dropped_out = 0ull;
    if (max_pages == 0u || per_tok_ranked.empty()) {
        return;
    }
    if (seen_scratch.size() < max_pages) {
        seen_scratch.assign(max_pages, static_cast<uint8_t>(0));
    }
    std::vector<uint32_t> touched;
    touched.reserve(cap + 64u);
    for (size_t ti = per_tok_ranked.size(); ti > 0u; --ti) {
        const auto & ranked = per_tok_ranked[ti - 1u];
        for (size_t ri = 0u; ri < ranked.size(); ++ri) {
            const uint32_t p = ranked[ri];
            if (p >= max_pages) continue;
            if (seen_scratch[p] != 0u) continue;
            seen_scratch[p] = 1u;
            touched.push_back(p);
            unique_total_out++;
            if (pages_best_first_out.size() < cap) {
                pages_best_first_out.push_back(static_cast<int>(p));
            } else {
                dropped_out++;
            }
        }
    }
    for (uint32_t p : touched) {
        seen_scratch[p] = 0u;
    }
}

inline bool parse_pool_audit_mode(const std::string & s, PoolAuditMode & out) noexcept {
    if (s == "full") {
        out = PoolAuditMode::kFull;
        return true;
    }
    if (s == "light") {
        out = PoolAuditMode::kLight;
        return true;
    }
    return false;
}

inline const char * pool_audit_mode_name(PoolAuditMode m) noexcept {
    return (m == PoolAuditMode::kLight) ? "light" : "full";
}

// pre-flight capacity check:
//   required_cells = (F + W) * 64 + max(chunk, probe_cont_tokens, max_ask_decode_tokens) <= ctx_slots
inline bool validate_pool_ctx_capacity(
    uint32_t pool_pages,
    uint32_t window_pages,
    uint32_t page_tokens,
    uint32_t chunk,
    uint64_t probe_cont_tokens,
    uint64_t max_ask_decode_tokens,
    uint32_t ctx_slots,
    uint64_t & required_cells_out,
    std::string & err
) {
    const uint64_t base_cells =
        (static_cast<uint64_t>(pool_pages) + static_cast<uint64_t>(window_pages)) *
        static_cast<uint64_t>(page_tokens);
    const uint64_t margin_cells = (std::max)(
        static_cast<uint64_t>(chunk),
        (std::max)(probe_cont_tokens, max_ask_decode_tokens));
    required_cells_out = base_cells + margin_cells;
    if (required_cells_out > static_cast<uint64_t>(ctx_slots)) {
        err = "POOL_CTX_TOO_SMALL: required cells=(F+W)*" + std::to_string(page_tokens) +
              "+max(chunk,cont,ask)=" + std::to_string(base_cells) + "+" +
              std::to_string(margin_cells) + "=" + std::to_string(required_cells_out) +
              " > ctx=" + std::to_string(ctx_slots) +
              " (F=" + std::to_string(pool_pages) + ", W=" + std::to_string(window_pages) +
              ", chunk=" + std::to_string(chunk) +
              ", probe_need=" + std::to_string(probe_cont_tokens) +
              ", ask_need=" + std::to_string(max_ask_decode_tokens) + ")";
        return false;
    }
    return true;
}

// Scheduled audit cadence helpers (`full` vs `light`, Stage 3 Fix #6):
//   - `light` prefill mask & recurrent checks: first 2, last, every 16th event
//   - `light` probe/ask K/V spot checks: first 256 rows (thorough + dirty drain), last row,
//     and every 16th row >= 256 (32 random spots ONLY, no dirty drain)
inline bool should_audit_prefill_evict_mask(
    PoolAuditMode mode,
    uint64_t evict_event_idx,
    uint64_t planned_evict_events
) noexcept {
    if (mode == PoolAuditMode::kFull) return true;
    return (evict_event_idx < 2ull) ||
           (planned_evict_events > 0ull && evict_event_idx + 1ull == planned_evict_events) ||
           ((evict_event_idx % 16ull) == 0ull);
}

inline bool should_audit_recurrent_invariance(
    PoolAuditMode mode,
    bool is_prefill_phase,
    uint64_t evict_event_idx,
    uint64_t planned_prefill_evict_events,
    bool is_final_live_event
) noexcept {
    if (mode == PoolAuditMode::kFull) {
        if (is_prefill_phase) {
            return (evict_event_idx < 2ull) ||
                   (planned_prefill_evict_events > 0ull &&
                    evict_event_idx + 1ull == planned_prefill_evict_events);
        }
        return true;
    }
    if (is_prefill_phase) {
        return (evict_event_idx < 2ull) ||
               (planned_prefill_evict_events > 0ull &&
                evict_event_idx + 1ull == planned_prefill_evict_events) ||
               ((evict_event_idx % 16ull) == 0ull);
    }
    return (evict_event_idx < 2ull) || is_final_live_event || ((evict_event_idx % 16ull) == 0ull);
}

inline bool should_audit_step_mask(
    PoolAuditMode mode,
    uint64_t step_idx,
    bool is_last,
    bool force_next_batch
) noexcept {
    if (force_next_batch || is_last || ((step_idx % 16ull) == 0ull)) return true;
    return (mode == PoolAuditMode::kLight) ? (step_idx < 2ull) : (step_idx == 0ull);
}

inline void compute_step_kv_spot_audit(
    PoolAuditMode mode,
    uint64_t row_or_tok_idx,
    uint64_t step_ordinal,
    bool is_last,
    bool fault_injected,
    bool & run_spot_out,
    bool & drain_dirty_out
) noexcept {
    (void)row_or_tok_idx;
    if (mode == PoolAuditMode::kFull) {
        run_spot_out = (step_ordinal < 2ull) || ((step_ordinal % 8ull) == 0ull) || is_last;
        drain_dirty_out = true;
        return;
    }
    // `--audit light`: first 2 steps + every 16th step (32 random spots only; no `< 256` full dirty drain).
    // Full dirty drain at end runs ONLY for `--audit full` or when an intentional fault was injected.
    run_spot_out = (step_ordinal < 2ull) || ((step_ordinal % 16ull) == 0ull) || (is_last && fault_injected);
    drain_dirty_out = (is_last && fault_injected);
}

constexpr size_t kAskLightMaxDirtyChecksPerQuestion = 512u;

struct AskLightKvAuditPlan {
    bool run_end_check = false;
    bool drain_dirty = false;
    size_t max_total_checks = 0u;   // 0 = unlimited (fault mode)
    size_t random_spots = 32u;
};

// Stage 4 `--audit light` per-question K/V audit policy based on session question ordinal `qi`:
//   - Fault injected: full dirty drain (unlimited) to guarantee catching faults.
//   - First 2 questions (`qi < 2`) or final question: check loaded dirty slots (uniform stride cap <= 512).
//   - Every 16th question (`qi % 16 == 0`): 32 random spots only (no dirty drain).
//   - All other questions: 0 K/V readbacks.
inline AskLightKvAuditPlan compute_ask_light_kv_audit_plan(
    size_t qi,
    size_t total_questions,
    bool fault_injected
) noexcept {
    if (fault_injected) {
        return AskLightKvAuditPlan{true, true, 0u, 32u};
    }
    const bool is_first2 = (qi < 2u);
    const bool is_last_q = (total_questions > 0u && qi + 1u == total_questions);
    if (is_first2 || is_last_q) {
        return AskLightKvAuditPlan{true, true, kAskLightMaxDirtyChecksPerQuestion, 32u};
    }
    if ((qi % 16u) == 0u) {
        return AskLightKvAuditPlan{true, false, 32u, 32u};
    }
    return AskLightKvAuditPlan{false, false, 0u, 0u};
}

// Stage 4 batched-question (`--ask-batch-nosearch 1`) full mask readback cadence:
//   - `--audit full`: unchanged `should_audit_step_mask(kFull, ...)`.
//   - `--audit light`: ONLY first 2 questions (`qi < 2`), final question, and every 16th question.
inline bool should_audit_ask_batch_mask(
    PoolAuditMode mode,
    size_t qi,
    size_t total_questions,
    size_t slice_idx,
    bool is_last_slice,
    bool force_next_batch
) noexcept {
    if (mode == PoolAuditMode::kFull) {
        return should_audit_step_mask(mode, static_cast<uint64_t>(slice_idx), is_last_slice, force_next_batch);
    }
    const bool q_selected =
        (qi < 2u) || (total_questions > 0u && qi + 1u == total_questions) || ((qi % 16u) == 0u);
    if (!q_selected) {
        return false;
    }
    return should_audit_step_mask(mode, static_cast<uint64_t>(slice_idx), is_last_slice, force_next_batch);
}

// Deterministically pick up to `max_keep` elements from `src` at uniform stride `(i * N) / K`.
inline void select_uniform_stride_indices(
    const std::vector<size_t> & src,
    size_t max_keep,
    std::vector<size_t> & out
) {
    out.clear();
    const size_t n = src.size();
    if (n == 0u) {
        return;
    }
    if (max_keep == 0u || n <= max_keep) {
        out = src;
        return;
    }
    out.reserve(max_keep);
    for (size_t i = 0u; i < max_keep; i++) {
        out.push_back(src[(i * n) / max_keep]);
    }
}

// Stage 3 Fix #4 helper: determine whether a subsequent `FLASH_ATTN_EXT` layer in the same decode
// must re-run full read-only mask audit (true if first layer OR mask buffer pointer changed across splits).
inline bool pool_mask_ptr_needs_full_verify(
    bool already_verified,
    const void * last_verified_mask_ptr,
    const void * cur_mask_ptr
) noexcept {
    return !already_verified || (cur_mask_ptr != last_verified_mask_ptr);
}

// Stage 3 Fix #3 helper: compute how many leading pool slots `[0, count)` have ALL 64 cells
// already committed BEFORE decoding a batch starting at `batch_first_pos`.
inline uint32_t compute_mask_full_pool_slots(
    uint32_t active_pool_slots,
    int32_t batch_first_pos,
    uint32_t page_tokens
) noexcept {
    if (batch_first_pos <= 0 || page_tokens == 0u) return 0u;
    const uint32_t full_pages_before = static_cast<uint32_t>(batch_first_pos) / page_tokens;
    return (std::min)(active_pool_slots, full_pages_before);
}

inline bool parse_pool_search_mode(const std::string & s, PoolSearchMode & out) noexcept {
    if (s == "none") {
        out = PoolSearchMode::kNone;
        return true;
    }
    if (s == "text") {
        out = PoolSearchMode::kText;
        return true;
    }
    if (s == "attn") {
        out = PoolSearchMode::kAttn;
        return true;
    }
    if (s == "text+attn") {
        out = PoolSearchMode::kTextAttn;
        return true;
    }
    return false;
}

inline const char * pool_search_mode_name(PoolSearchMode m) noexcept {
    switch (m) {
        case PoolSearchMode::kNone:     return "none";
        case PoolSearchMode::kText:     return "text";
        case PoolSearchMode::kAttn:     return "attn";
        case PoolSearchMode::kTextAttn: return "text+attn";
    }
    return "none";
}

inline bool pool_search_uses_text(PoolSearchMode m) noexcept {
    return m == PoolSearchMode::kText || m == PoolSearchMode::kTextAttn;
}

inline bool pool_search_uses_attn(PoolSearchMode m) noexcept {
    return m == PoolSearchMode::kAttn || m == PoolSearchMode::kTextAttn;
}

struct PoolStageConfig {
    uint32_t pool_pages = 0u;           // F
    bool pool_insert_recent = true;     // --pool-insert-recent 1|0
    PoolSearchMode search_mode = PoolSearchMode::kNone;
    int32_t attn_m = 8;
    int32_t text_m = 8;
    int32_t text_lo = 1;
    int32_t text_hi = 7;
    bool freeze_window = true;          // --freeze-window 1|0
    bool dump_residency = false;        // --dump-residency 1|0
    bool dump_q = false;                // --dump-q 1|0
    std::string fault;                  // "", "pool-wrong-page", or "pool-wrong-record"
};

struct PoolFaultState {
    bool injected = false;
    int32_t layer = -1;
    int32_t slot = -1;
    int32_t page = -1;
    int32_t alt_page = -1;
};

struct PoolQDumpFileEntry {
    int32_t layer = -1;
    std::string file;
    uint64_t bytes = 0ull;
    std::string sha256;
};

namespace pool_detail {

// Deterministic SplitMix64 PRNG for unbiased, reproducible random spot-check sampling.
inline uint64_t splitmix64_next(uint64_t & state) noexcept {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// Sample up to `k` distinct elements from `candidates` using partial Fisher-Yates (deterministic).
inline void sample_distinct_indices(
    std::vector<size_t> & candidates,
    size_t k,
    uint64_t seed,
    std::vector<size_t> & out
) {
    out.clear();
    const size_t n = candidates.size();
    if (n == 0u || k == 0u) {
        return;
    }
    const size_t take = (std::min)(n, k);
    out.reserve(take);
    uint64_t st = seed;
    for (size_t i = 0; i < take; i++) {
        const size_t rem = n - i;
        const size_t j = i + static_cast<size_t>(splitmix64_next(st) % static_cast<uint64_t>(rem));
        std::swap(candidates[i], candidates[j]);
        out.push_back(candidates[i]);
    }
}

struct NameSpan {
    const char * data = nullptr;
    size_t len = 0u;
};

// Zero-allocation unwrap of `<backend>#<orig_name>#<copy_idx>` or `<backend>#<orig_name>`.
inline NameSpan unwrap_name_span(const char * raw) noexcept {
    if (!raw || raw[0] == '\0') return NameSpan{nullptr, 0u};
    const char * h1 = std::strchr(raw, '#');
    if (!h1) {
        return NameSpan{raw, std::strlen(raw)};
    }
    const char * start = h1 + 1;
    const char * h2 = std::strchr(start, '#');
    if (h2 && h2 > start) {
        return NameSpan{start, static_cast<size_t>(h2 - start)};
    }
    return NameSpan{start, std::strlen(start)};
}

inline bool parse_exact_prefix_layer_id_span(
    NameSpan s,
    const char * prefix,
    size_t plen,
    int32_t & il_out
) noexcept {
    if (!s.data || s.len <= plen || std::memcmp(s.data, prefix, plen) != 0) return false;
    uint64_t v = 0ull;
    for (size_t i = plen; i < s.len; i++) {
        const unsigned char ch = static_cast<unsigned char>(s.data[i]);
        if (ch < '0' || ch > '9') return false;
        v = v * 10ull + static_cast<uint64_t>(ch - '0');
        if (v > 1000000ull) return false;
    }
    il_out = static_cast<int32_t>(v);
    return true;
}

inline bool parse_qcur_derived_span(NameSpan s, int32_t & il_out) noexcept {
    if (!s.data || s.len <= 12u || s.data[0] != 'Q') return false;
    static constexpr const char kSuf1[] = " (reshaped)";
    static constexpr size_t kLen1 = 11u;
    static constexpr const char kSuf2[] = " (cont)";
    static constexpr size_t kLen2 = 7u;
    if (s.len > kLen1 && std::memcmp(s.data + (s.len - kLen1), kSuf1, kLen1) == 0) {
        return parse_exact_prefix_layer_id_span(NameSpan{s.data, s.len - kLen1}, "Qcur-", 5u, il_out);
    }
    if (s.len > kLen2 && std::memcmp(s.data + (s.len - kLen2), kSuf2, kLen2) == 0) {
        return parse_exact_prefix_layer_id_span(NameSpan{s.data, s.len - kLen2}, "Qcur-", 5u, il_out);
    }
    return false;
}

inline bool is_k_rot_tensor_name_fast(const char * raw_name) noexcept {
    const NameSpan u = unwrap_name_span(raw_name);
    if (!u.data || u.len < 14u || u.data[0] != 'a') return false;
    if (u.len == 14u && std::memcmp(u.data, "attn_inp_k_rot", 14u) == 0) return true;
    if (u.len > 13u && std::memcmp(u.data, "attn_rot_dev_", 13u) == 0) {
        for (size_t i = 13u; i < u.len; i++) {
            const unsigned char ch = static_cast<unsigned char>(u.data[i]);
            if (ch < '0' || ch > '9') return false;
        }
        return true;
    }
    return false;
}

inline bool parse_exact_prefix_layer_id(const std::string & name, const char * prefix, int32_t & il_out) {
    return parse_exact_prefix_layer_id_span(
        NameSpan{name.data(), name.size()}, prefix, std::strlen(prefix), il_out);
}

inline bool parse_qcur_derived_name(const std::string & name, int32_t & il_out) {
    return parse_qcur_derived_span(NameSpan{name.data(), name.size()}, il_out);
}

inline bool is_k_rot_tensor_name(const char * raw_name) {
    return is_k_rot_tensor_name_fast(raw_name);
}

}  // namespace pool_detail

// Compute one layer's FP32 page mean K (`float[n_head_kv * 256]`, KV-head-major) directly from
// 64 Q4_0 rows of one page (`k_page_q4_0`), bit-identical to `gprep_stream.cpp:5855-5875`.
inline bool compute_page_kmean_from_q4_0_layer(
    const uint8_t * k_page_q4_0,
    size_t k_page_bytes,
    uint32_t page_tokens,
    int32_t n_head_kv,
    int32_t head_dim_k,
    uint32_t k_row_bytes,
    std::vector<float> & row_f32_scratch,
    std::vector<float> & head_page_scratch,
    float * kmean_out,
    std::string & err
) {
    if (!k_page_q4_0 || !kmean_out) {
        err = "compute_page_kmean_from_q4_0_layer: null pointer";
        return false;
    }
    if (page_tokens != 64u || head_dim_k != 256 || n_head_kv <= 0) {
        err = "compute_page_kmean_from_q4_0_layer: requires page_tokens==64, head_dim_k==256, n_head_kv>0";
        return false;
    }
    const struct ggml_type_traits * traits = ggml_get_type_traits(GGML_TYPE_Q4_0);
    if (!traits || !traits->to_float || traits->blck_size != 32 || traits->type_size != 18) {
        err = "compute_page_kmean_from_q4_0_layer: GGML_TYPE_Q4_0 traits unavailable";
        return false;
    }
    const size_t n_kv_u = static_cast<size_t>(n_head_kv);
    const size_t dim_u = static_cast<size_t>(head_dim_k);
    const size_t pt_u = static_cast<size_t>(page_tokens);
    const size_t n_row_floats = n_kv_u * dim_u;
    const size_t exp_rb = (n_row_floats / static_cast<size_t>(traits->blck_size)) * traits->type_size;
    if (static_cast<size_t>(k_row_bytes) != exp_rb || k_page_bytes != pt_u * exp_rb) {
        err = "compute_page_kmean_from_q4_0_layer: Q4_0 row/page byte size mismatch";
        return false;
    }

    row_f32_scratch.resize(n_row_floats);
    head_page_scratch.resize(n_kv_u * pt_u * dim_u);

    for (size_t t = 0; t < pt_u; t++) {
        const uint8_t * row_ptr = k_page_q4_0 + t * exp_rb;
        if (!ggml_validate_row_data(GGML_TYPE_Q4_0, row_ptr, exp_rb)) {
            err = "compute_page_kmean_from_q4_0_layer: Q4_0 row failed validation at tok=" + std::to_string(t);
            return false;
        }
        traits->to_float(row_ptr, row_f32_scratch.data(), static_cast<int64_t>(n_row_floats));
        for (size_t i = 0; i < n_row_floats; i++) {
            if (!std::isfinite(row_f32_scratch[i])) {
                err = "compute_page_kmean_from_q4_0_layer: non-finite dequantized K at tok=" + std::to_string(t);
                return false;
            }
        }
        for (size_t h = 0; h < n_kv_u; h++) {
            std::memcpy(
                head_page_scratch.data() + (h * pt_u + t) * dim_u,
                row_f32_scratch.data() + h * dim_u,
                dim_u * sizeof(float));
        }
    }

    for (size_t h = 0; h < n_kv_u; h++) {
        float * dst_h = kmean_out + h * dim_u;
        aps::page_means(head_page_scratch.data() + h * pt_u * dim_u, 1, dst_h);
        for (size_t d = 0; d < dim_u; d++) {
            if (!std::isfinite(dst_h[d])) {
                err = "compute_page_kmean_from_q4_0_layer: non-finite k_mean output at kv_head=" + std::to_string(h);
                return false;
            }
        }
    }
    return true;
}

// Stage 3/5 single-chunk GPU load helper supporting both RAM-only (`page_ptr != nullptr`)
// and SSD-tiered (`page_ptr == nullptr` -> `PoolShelf::fetch`) shelves, with optional e8 `PosSqueeze`.
inline bool load_layer_page_to_fetch_slot_pool(
    KvTensorTable & tensors,
    const PoolShelf & shelf,
    uint32_t layer_slot,
    uint32_t page_id,
    uint32_t fetch_slot_id,
    uint32_t reserved_fetch_pages,
    std::string & err,
    PosSqueeze * pos_squeeze = nullptr,
    bool record_applied_delta = true
) {
    const size_t k_pb = shelf.k_page_bytes();
    const size_t v_pb = shelf.v_page_bytes();
    const uint32_t pt = shelf.page_tokens();
    std::vector<uint8_t> rot_k_scratch;

    auto write_one = [&](const uint8_t * k_ptr, const uint8_t * v_ptr, std::string & werr) -> bool {
        const uint8_t * eff_k = k_ptr;
        int64_t used_delta = 0LL;
        if (pos_squeeze != nullptr && pos_squeeze->enabled) {
            eff_k = pos_squeeze->k_for_write(
                layer_slot, fetch_slot_id, page_id, k_ptr, rot_k_scratch, used_delta, werr);
            if (!eff_k) {
                return false;
            }
        }
        if (!load_layer_kv_ptrs_to_fetch_slot(
                tensors, layer_slot, eff_k, v_ptr, k_pb, v_pb, pt,
                fetch_slot_id, reserved_fetch_pages, werr)) {
            return false;
        }
        if (pos_squeeze != nullptr && pos_squeeze->enabled && record_applied_delta) {
            pos_squeeze->record_applied_delta(layer_slot, fetch_slot_id, used_delta);
        }
        return true;
    };

    const uint8_t * ram_page = shelf.page_ptr(page_id);
    if (ram_page != nullptr) {
        const uint8_t * k_src = ram_page + shelf.layer_k_offset_in_page(layer_slot);
        const uint8_t * v_src = ram_page + shelf.layer_v_offset_in_page(layer_slot);
        return write_one(k_src, v_src, err);
    }
    if (!shelf.has_page(page_id)) {
        err = "load_layer_page_to_fetch_slot_pool: page_id=" + std::to_string(page_id) + " not in shelf";
        return false;
    }
    const FetchReq req{layer_slot, page_id, 0ull};
    size_t delivered = 0u;
    std::string sink_err;
    const bool ok = shelf.fetch_uncounted(
        &req, 1,
        [&](uint64_t /*tag*/, const uint8_t * k_ptr, const uint8_t * v_ptr) -> bool {
            if (!write_one(k_ptr, v_ptr, sink_err)) {
                return false;
            }
            delivered++;
            return true;
        },
        err,
        /*cache_in_ram=*/false);
    if (!ok) {
        if (!sink_err.empty()) err = sink_err;
        return false;
    }
    if (delivered != 1u) {
        err = "load_layer_page_to_fetch_slot_pool: incomplete fetch delivery";
        return false;
    }
    return true;
}

// Thread-safe, strictly noexcept `fps::FastPageSearch::PageKFn` adapter for `PoolShelf`.
// Returns raw Q4_0 K bytes (`64 * n_kv * 144` B) for `(layer, page_index)` from RAM-resident
// shelf pages without mutating counters, LRU order, or triggering I/O.
// Returns `nullptr` if `ctx` is null, indices are out of range, or the page is missing / not in RAM
// (causing `FastPageSearch` to fail closed without falling back to Stage 1).
inline const uint8_t * pool_shelf_page_k_source(
    void * ctx,
    int layer,
    int page_index
) noexcept {
    if (ctx == nullptr || layer < 0 || page_index < 0) {
        return nullptr;
    }
    const auto * shelf = static_cast<const PoolShelf *>(ctx);
    const uint32_t layer_u = static_cast<uint32_t>(layer);
    if (layer_u >= shelf->n_layers()) {
        return nullptr;
    }
    const uint8_t * page_base = shelf->page_ptr(static_cast<uint32_t>(page_index));
    if (page_base == nullptr) {
        return nullptr;
    }
    return page_base + shelf->layer_k_offset_in_page(layer_u);
}

// Register `pool_shelf_page_k_source` after `FastPageSearch::init()` when `rerank_pages > 0`.
// Must be called AFTER every `init()` because a second `init()` clears prior registrations.
inline bool bind_fast_search_rerank_source(
    fps::FastPageSearch & fast_search,
    const PoolShelf & pool_shelf,
    int32_t rerank_pages,
    std::string & err
) {
    if (rerank_pages <= 0) {
        return true;
    }
    return fast_search.set_page_k_source(
        &pool_shelf_page_k_source,
        const_cast<void *>(static_cast<const void *>(&pool_shelf)),
        err);
}

// CLI validation for `--attn-rerank-pages`, `--copy-batch`, `--copy-batch-mib`.
// Shared between `mini_engine.cpp` pre-flight validation and `--self-test`.
inline bool validate_e9_cli_args(
    const std::string & fetch_mode,
    int32_t attn_rerank_pages,
    bool has_attn_rerank_pages,
    int32_t attn_m,
    bool uses_attn_anywhere,
    bool has_shelf_ssd_path,
    bool has_shelf_ram_limit,
    bool copy_batch,
    bool has_copy_batch,
    int32_t copy_batch_mib,
    bool has_copy_batch_mib,
    std::string & err
) {
    err.clear();
    if (attn_rerank_pages != 0 && (attn_rerank_pages < 8 || attn_rerank_pages > 256)) {
        err = "--attn-rerank-pages must be 0 or in [8, 256] (got " +
              std::to_string(attn_rerank_pages) + ")";
        return false;
    }
    if (copy_batch_mib < 16 || copy_batch_mib > 1024) {
        err = "--copy-batch-mib must be in [16, 1024] (got " +
              std::to_string(copy_batch_mib) + ")";
        return false;
    }
    if (fetch_mode != "pool") {
        if (has_attn_rerank_pages || attn_rerank_pages != 0) {
            err = "--attn-rerank-pages requires --fetch pool";
            return false;
        }
        if (has_copy_batch || copy_batch) {
            err = "--copy-batch requires --fetch pool";
            return false;
        }
        if (has_copy_batch_mib) {
            err = "--copy-batch-mib requires --fetch pool and --copy-batch 1";
            return false;
        }
        return true;
    }
    if (has_copy_batch_mib && !copy_batch) {
        err = "--copy-batch-mib requires --copy-batch 1";
        return false;
    }
    if (attn_rerank_pages > 0) {
        if (!uses_attn_anywhere) {
            err = "--attn-rerank-pages > 0 requires attention search (--search attn|text+attn or an --ask-file question using attn)";
            return false;
        }
        if (attn_rerank_pages < attn_m) {
            err = "--attn-rerank-pages (" + std::to_string(attn_rerank_pages) +
                  ") must be >= --attn-m (" + std::to_string(attn_m) + ")";
            return false;
        }
        if (has_shelf_ssd_path || has_shelf_ram_limit) {
            err = "--attn-rerank-pages > 0 requires an all-in-RAM shelf (cannot combine with --shelf-ssd-path or --shelf-ram-limit-gib)";
            return false;
        }
    }
    return true;
}

// Compute `k_mean` for all attention layers of graduated `page_id` from `shelf` (or directly
// from `cached_page_bytes` when provided to avoid redundant SSD reads) and append to
// `fps::FastPageSearch`, verifying 1-to-1 page-index alignment (`got_idx == page_id`).
template <typename ShelfT>
inline bool add_shelf_page_kmean_to_fast_search(
    const ShelfT & shelf,
    uint32_t page_id,
    int32_t n_head_kv,
    int32_t head_dim_k,
    fps::FastPageSearch & fast_search,
    std::vector<float> & row_f32_scratch,
    std::vector<float> & head_page_scratch,
    std::vector<float> & kmean_layer_scratch,
    std::string & err,
    const uint8_t * cached_page_bytes = nullptr,
    std::vector<float> * page_kmean_all_layers_out = nullptr,
    PosSqueeze * pos_squeeze = nullptr
) {
    std::vector<uint8_t> tmp_page_buf;
    const uint8_t * page_ptr = cached_page_bytes;
    if (!page_ptr) {
        page_ptr = shelf.page_ptr(page_id);
    }
    if (!page_ptr) {
        if (!shelf.has_page(page_id)) {
            err = "add_shelf_page_kmean_to_fast_search: page_id=" + std::to_string(page_id) + " not in shelf";
            return false;
        }
        tmp_page_buf.resize(shelf.page_bytes());
        if (!shelf.read_page(page_id, tmp_page_buf.data(), tmp_page_buf.size(), err)) {
            err = "add_shelf_page_kmean_to_fast_search read_page(page=" + std::to_string(page_id) + "): " + err;
            return false;
        }
        page_ptr = tmp_page_buf.data();
    }
    const uint32_t n_layers = shelf.n_layers();
    const size_t layer_floats = static_cast<size_t>(n_head_kv) * static_cast<size_t>(head_dim_k);
    const size_t total_floats = static_cast<size_t>(n_layers) * layer_floats;
    kmean_layer_scratch.resize(layer_floats);
    const bool squeeze_on = (pos_squeeze != nullptr && pos_squeeze->enabled && pos_squeeze->track_kmean);
    std::vector<float> local_all_raw;
    if (page_kmean_all_layers_out != nullptr) {
        page_kmean_all_layers_out->resize(total_floats);
    } else if (squeeze_on) {
        local_all_raw.resize(total_floats);
    }
    float * all_raw_dst = (page_kmean_all_layers_out != nullptr)
        ? page_kmean_all_layers_out->data()
        : (squeeze_on ? local_all_raw.data() : nullptr);

    int64_t add_delta = 0LL;
    if (squeeze_on) {
        if (!pos_squeeze->compute_current_delta_checked(page_id, add_delta, err)) {
            return false;
        }
    }
    std::vector<float> rot_layer_scratch;
    if (add_delta != 0LL) {
        rot_layer_scratch.resize(layer_floats);
    }
    const x15_krot::Turn add_turn(add_delta);

    for (uint32_t L = 0u; L < n_layers; L++) {
        const uint8_t * k_ptr = page_ptr + shelf.layer_k_offset_in_page(L);
        if (!compute_page_kmean_from_q4_0_layer(
                k_ptr, shelf.k_page_bytes(), shelf.page_tokens(),
                n_head_kv, head_dim_k, shelf.k_row_bytes(),
                row_f32_scratch, head_page_scratch, kmean_layer_scratch.data(), err)) {
            err = "page=" + std::to_string(page_id) + " layer_slot=" + std::to_string(L) + ": " + err;
            return false;
        }
        if (all_raw_dst != nullptr) {
            std::memcpy(
                all_raw_dst + static_cast<size_t>(L) * layer_floats,
                kmean_layer_scratch.data(),
                layer_floats * sizeof(float));
        }
        const float * feed_ptr = kmean_layer_scratch.data();
        if (add_delta != 0LL) {
            x15_krot::rotate_mean(
                kmean_layer_scratch.data(), rot_layer_scratch.data(),
                static_cast<size_t>(n_head_kv), add_turn);
            feed_ptr = rot_layer_scratch.data();
        }
        int got_idx = -1;
        if (!fast_search.add_page(static_cast<int>(L), feed_ptr, err, &got_idx)) {
            err = "FastPageSearch::add_page failed at page=" + std::to_string(page_id) +
                  " layer_slot=" + std::to_string(L) + ": " + err;
            return false;
        }
        if (got_idx != static_cast<int>(page_id)) {
            err = "FastPageSearch page index drift at layer_slot=" + std::to_string(L) +
                  ": got=" + std::to_string(got_idx) + " expected=" + std::to_string(page_id);
            return false;
        }
    }
    if (squeeze_on) {
        if (!pos_squeeze->store_raw_kmean(page_id, all_raw_dst, total_floats, err)) {
            return false;
        }
        pos_squeeze->record_index_page_delta(page_id, add_delta);
    }
    return true;
}

// Post-RoPE, post-QK-Norm, post-Hadamard F32 Q capture state for Stage 3 (`cb_eval`).
// Exact tensor-name & shape matching from `gprep_stream.cpp:6896-7012`.
struct PoolQCaptureState {
    bool configured = false;
    int32_t n_head = 0;
    int32_t head_dim_k = 0;
    bool expect_k_rot = true;
    uint32_t observed_rot_dim = 0u;
    std::vector<int32_t> attn_layers;
    std::unordered_map<int32_t, size_t> layer_to_slot;

    size_t row_floats = 0u;
    size_t row_bytes_f32 = 0u;

    // Per-decode active state
    uint32_t cur_n_tokens = 0u;
    int32_t cur_batch_last_pos = -1;
    int32_t last_captured_pos = -1;
    size_t expected_batch_f32_bytes = 0u;
    std::unordered_map<const struct ggml_tensor *, int32_t> qcur_chain_to_layer;
    std::unordered_map<const struct ggml_tensor *, int32_t> capture_node_to_layer;
    std::vector<uint8_t> captured_layer;

    // Flat `[n_layers][cur_n_tokens * n_head * head_dim_k]` F32 buffer (for `cur_n_tokens == 1`,
    // this is ALREADY contiguous `[n_layers][n_head][head_dim_k]` ready for `FastPageSearch::submit_f32_ptrs`!).
    std::vector<float> batch_q_f32;

    bool saw_tier_q = false;
    bool saw_unrotated_qcur = false;
    bool saw_hadamard_mm = false;
    uint64_t q_downloads_total = 0ull;

    bool configure(
        int32_t n_head_in,
        int32_t head_dim_in,
        bool expect_k_rot_in,
        const std::vector<int32_t> & attn_layers_in,
        std::string & err
    ) {
        if (n_head_in <= 0 || head_dim_in <= 0 || attn_layers_in.empty()) {
            err = "PoolQCaptureState::configure: invalid geometry";
            return false;
        }
        n_head = n_head_in;
        head_dim_k = head_dim_in;
        expect_k_rot = expect_k_rot_in;
        observed_rot_dim = 0u;
        attn_layers = attn_layers_in;
        layer_to_slot.clear();
        for (size_t i = 0; i < attn_layers.size(); i++) {
            if (!layer_to_slot.emplace(attn_layers[i], i).second) {
                err = "PoolQCaptureState::configure: duplicate layer " + std::to_string(attn_layers[i]);
                return false;
            }
        }
        row_floats = static_cast<size_t>(n_head) * static_cast<size_t>(head_dim_k);
        row_bytes_f32 = row_floats * sizeof(float);
        captured_layer.assign(attn_layers.size(), static_cast<uint8_t>(0));
        qcur_chain_to_layer.reserve(64u);
        capture_node_to_layer.reserve(32u);
        cur_batch_last_pos = -1;
        last_captured_pos = -1;
        configured = true;
        return true;
    }

    void begin_decode(uint32_t n_tokens, int32_t batch_last_pos) {
        cur_n_tokens = n_tokens;
        cur_batch_last_pos = batch_last_pos;
        last_captured_pos = -1;
        expected_batch_f32_bytes = static_cast<size_t>(n_tokens) * row_bytes_f32;
        qcur_chain_to_layer.clear();
        capture_node_to_layer.clear();
        captured_layer.assign(attn_layers.size(), static_cast<uint8_t>(0));
        batch_q_f32.resize(attn_layers.size() * static_cast<size_t>(n_tokens) * row_floats);
    }

    const float * layer_q_ptr(size_t layer_slot) const noexcept {
        return batch_q_f32.data() + layer_slot * static_cast<size_t>(cur_n_tokens) * row_floats;
    }

    float * layer_q_mut_ptr(size_t layer_slot) noexcept {
        return batch_q_f32.data() + layer_slot * static_cast<size_t>(cur_n_tokens) * row_floats;
    }

    // Called on `ask == true` inside `cb_eval`. Returns `true` ONLY for the 16 target Q nodes.
    // Zero `std::string` heap allocations on all non-error paths (Stage 3 Fix #8).
    // On structural error sets `err` (non-empty) and returns `false`.
    bool classify_ask(const struct ggml_tensor * t, std::string & err) {
        err.clear();
        if (!configured || !t) {
            return false;
        }
        const pool_detail::NameSpan uname = pool_detail::unwrap_name_span(t->name);
        int32_t il = -1;

        // 1. Direct `tier_q-<il>`
        if (uname.len > 7u && uname.data[0] == 't' &&
            pool_detail::parse_exact_prefix_layer_id_span(uname, "tier_q-", 7u, il)) {
            if (layer_to_slot.find(il) == layer_to_slot.end()) return false;
            if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) ||
                t->ne[0] != head_dim_k || t->ne[1] != n_head ||
                t->ne[2] != static_cast<int64_t>(cur_n_tokens) || t->ne[3] != 1 ||
                ggml_nbytes(t) != expected_batch_f32_bytes || t->nb[2] != row_bytes_f32) {
                err = "POOL_Q_SHAPE_FAIL: tier_q-" + std::to_string(il) + " shape/type mismatch";
                return false;
            }
            capture_node_to_layer[t] = il;
            saw_tier_q = true;
            return true;
        }

        // 2. Exact `Qcur-<il>` (`[head_dim_k, n_head, cur_n_tokens, 1]`)
        if (uname.len > 5u && uname.data[0] == 'Q' &&
            pool_detail::parse_exact_prefix_layer_id_span(uname, "Qcur-", 5u, il)) {
            if (layer_to_slot.find(il) == layer_to_slot.end()) {
                err = "POOL_Q_LAYER_FAIL: unexpected Qcur layer=" + std::to_string(il);
                return false;
            }
            if (t->type != GGML_TYPE_F32 ||
                t->ne[0] != head_dim_k || t->ne[1] != n_head ||
                t->ne[2] != static_cast<int64_t>(cur_n_tokens) || t->ne[3] != 1) {
                err = "POOL_Q_SHAPE_FAIL: Qcur-" + std::to_string(il) + " shape/type mismatch";
                return false;
            }
            qcur_chain_to_layer[t] = il;
            if (!expect_k_rot) {
                if (!ggml_is_contiguous(t) || ggml_nbytes(t) != expected_batch_f32_bytes ||
                    t->nb[0] != sizeof(float) || t->nb[2] != row_bytes_f32) {
                    err = "POOL_Q_LAYOUT_FAIL: unrotated Qcur-" + std::to_string(il) + " layout mismatch";
                    return false;
                }
                capture_node_to_layer[t] = il;
                saw_unrotated_qcur = true;
                return true;
            }
            return false;
        }

        if (!expect_k_rot) {
            return false;
        }

        // 3. Propagate `Qcur-<il>` through reshape/cont/view/cpy/dup inside `llama_mul_mat_hadamard`
        if (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_CONT || t->op == GGML_OP_VIEW ||
            t->op == GGML_OP_CPY || t->op == GGML_OP_DUP) {
            if (!qcur_chain_to_layer.empty() && t->src[0] != nullptr) {
                const auto it = qcur_chain_to_layer.find(t->src[0]);
                if (it != qcur_chain_to_layer.end()) {
                    qcur_chain_to_layer[t] = it->second;
                    return false;
                }
            }
            if (uname.len > 12u && uname.data[0] == 'Q') {
                int32_t derived_il = -1;
                if (pool_detail::parse_qcur_derived_span(uname, derived_il) &&
                    layer_to_slot.find(derived_il) != layer_to_slot.end()) {
                    qcur_chain_to_layer[t] = derived_il;
                }
            }
            return false;
        }

        // 4. Match Hadamard rotation `MUL_MAT(rot, reshaped(Qcur-<il>))`
        //    Check `src[0]` (`attn_inp_k_rot` / `attn_rot_dev_*`) FIRST to reject >99.9% of MUL_MATs in O(1)!
        if (t->op == GGML_OP_MUL_MAT && t->src[0] != nullptr && t->src[1] != nullptr) {
            if (!pool_detail::is_k_rot_tensor_name_fast(t->src[0]->name)) {
                return false;
            }
            int32_t layer_id = -1;
            bool matched_qcur_src = false;
            const auto it = qcur_chain_to_layer.find(t->src[1]);
            if (it != qcur_chain_to_layer.end()) {
                layer_id = it->second;
                matched_qcur_src = true;
            } else {
                const pool_detail::NameSpan src1_u = pool_detail::unwrap_name_span(t->src[1]->name);
                int32_t fb_il = -1;
                if (src1_u.len > 5u && src1_u.data[0] == 'Q' &&
                    (pool_detail::parse_qcur_derived_span(src1_u, fb_il) ||
                     pool_detail::parse_exact_prefix_layer_id_span(src1_u, "Qcur-", 5u, fb_il)) &&
                    layer_to_slot.find(fb_il) != layer_to_slot.end()) {
                    layer_id = fb_il;
                    matched_qcur_src = true;
                }
            }
            if (matched_qcur_src) {
                if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) {
                    err = "POOL_Q_HADAMARD_TYPE_FAIL at layer=" + std::to_string(layer_id);
                    return false;
                }
                const int64_t rot_n = t->src[0]->ne[0];
                if (rot_n <= 0 || t->src[0]->ne[1] != rot_n || (head_dim_k % rot_n) != 0) {
                    err = "POOL_Q_HADAMARD_ROT_FAIL at layer=" + std::to_string(layer_id);
                    return false;
                }
                const int64_t exp_ne1 = head_dim_k / rot_n;
                if (t->ne[0] != rot_n || t->ne[1] != exp_ne1 ||
                    t->ne[2] != n_head || t->ne[3] != static_cast<int64_t>(cur_n_tokens) ||
                    ggml_nbytes(t) != expected_batch_f32_bytes ||
                    t->nb[0] != sizeof(float) || t->nb[3] != row_bytes_f32) {
                    err = "POOL_Q_HADAMARD_SHAPE_FAIL at layer=" + std::to_string(layer_id);
                    return false;
                }
                if (observed_rot_dim == 0u) {
                    observed_rot_dim = static_cast<uint32_t>(rot_n);
                } else if (observed_rot_dim != static_cast<uint32_t>(rot_n)) {
                    err = "POOL_Q_HADAMARD_ROT_DRIFT at layer=" + std::to_string(layer_id);
                    return false;
                }
                capture_node_to_layer[t] = layer_id;
                saw_hadamard_mm = true;
                return true;
            }
        }
        return false;
    }

    // Helper for duplicate-layer capture guard (Stage 3 Fix #9-7), unit-testable independently.
    bool mark_layer_captured_checked(size_t slot, int32_t il, std::string & err) {
        if (slot >= captured_layer.size()) {
            err = "POOL_Q_SLOT_OOB at layer=" + std::to_string(il);
            return false;
        }
        if (captured_layer[slot] != 0u) {
            err = "POOL_Q_DUP_LAYER: duplicate Q capture for layer=" + std::to_string(il) +
                  " within the same decode";
            return false;
        }
        captured_layer[slot] = 1u;
        last_captured_pos = cur_batch_last_pos;
        q_downloads_total++;
        return true;
    }

    // Called on `ask == false` for a matched Q node. Returns `true` to continue graph execution.
    bool handle_eval(const struct ggml_tensor * t, std::string & err) {
        err.clear();
        const auto it = capture_node_to_layer.find(t);
        if (it == capture_node_to_layer.end()) {
            return true;
        }
        const int32_t il = it->second;
        const auto sit = layer_to_slot.find(il);
        if (sit == layer_to_slot.end()) {
            err = "POOL_Q_EVAL_LAYER_MISSING: layer=" + std::to_string(il);
            return false;
        }
        const size_t slot = sit->second;
        if (captured_layer[slot] != 0u) {
            err = "POOL_Q_DUP_LAYER: duplicate Q capture for layer=" + std::to_string(il) +
                  " within the same decode";
            return false;
        }
        if (ggml_nbytes(t) != expected_batch_f32_bytes) {
            err = "POOL_Q_EVAL_BYTES_MISMATCH at layer=" + std::to_string(il);
            return false;
        }
        float * dst = layer_q_mut_ptr(slot);
        ggml_backend_tensor_get(t, dst, 0u, expected_batch_f32_bytes);
        const size_t n_floats = static_cast<size_t>(cur_n_tokens) * row_floats;
        for (size_t i = 0; i < n_floats; i++) {
            if (!std::isfinite(dst[i])) {
                err = "POOL_Q_NONFINITE at layer=" + std::to_string(il) + " idx=" + std::to_string(i);
                return false;
            }
        }
        return mark_layer_captured_checked(slot, il, err);
    }

    bool verify_all_layers_captured(std::string & err) const {
        for (size_t i = 0; i < attn_layers.size(); i++) {
            if (captured_layer[i] == 0u) {
                err = "POOL_Q_CAPTURE_MISSING: layer=" + std::to_string(attn_layers[i]) +
                      " was not observed during decode";
                return false;
            }
        }
        if (last_captured_pos < 0 || last_captured_pos != cur_batch_last_pos) {
            err = "POOL_Q_POS_MISSING: captured pos=" + std::to_string(last_captured_pos) +
                  " expected=" + std::to_string(cur_batch_last_pos);
            return false;
        }
        return true;
    }
};

// Read-only mask verification for Stage 3 (`--fetch pool`):
//   1. Runs full `KvSlotTracker::verify_against_kq_mask_pre_commit` across all rows & all `[0, n_kv)` cells
//      (proving every occupied `seq_id = 0` cell with `pos <= q_pos` is `0x0000` and all others are `0xFC00`).
//   2. Explicitly confirms that every active pool cell in `[0, active_pool_slots * page_tokens)` is
//      occupied on `seq_id = 0` and strictly `0x0000` on EVERY row of the batch.
inline bool verify_pool_mask_readonly(
    const uint16_t * mask_f16,
    size_t n_kv,
    size_t n_rows,
    uint32_t active_pool_slots,
    uint32_t page_tokens,
    const KvSlotTracker & tracker,
    const std::vector<int32_t> & batch_positions,
    const std::vector<int64_t> & predicted_idxs,
    std::string & err
) {
    if (!mask_f16 || n_kv == 0u || n_rows == 0u || page_tokens == 0u) {
        err = "verify_pool_mask_readonly: invalid mask buffer/dims";
        return false;
    }
    if (!tracker.verify_against_kq_mask_pre_commit(
            mask_f16, n_kv, /*seq_id=*/0, batch_positions, predicted_idxs, err)) {
        err = "POOL_MASK_AUDIT_FAIL: " + err;
        return false;
    }

    const size_t pool_cols = static_cast<size_t>(active_pool_slots) * static_cast<size_t>(page_tokens);
    if (pool_cols > n_kv) {
        err = "POOL_MASK_AUDIT_FAIL: active pool_cols=" + std::to_string(pool_cols) +
              " exceeds mask n_kv=" + std::to_string(n_kv);
        return false;
    }
    const auto & cells = tracker.cells();
    for (size_t c = 0; c < pool_cols; c++) {
        if (!cells[c].occupied || cells[c].seq_id != 0) {
            err = "POOL_MASK_AUDIT_FAIL: pool cell=" + std::to_string(c) +
                  " is not occupied by seq_id=0 (pool slots must never be seq_rm'd)";
            return false;
        }
    }
    for (size_t r = 0; r < n_rows; r++) {
        const uint16_t * row = mask_f16 + r * n_kv;
        for (size_t c = 0; c < pool_cols; c++) {
            if (row[c] != kMaskFp16PosZero) {
                err = "POOL_MASK_AUDIT_FAIL: pool cell=" + std::to_string(c) +
                      " at row=" + std::to_string(r) + " is not 0x0000 (got=" + std::to_string(row[c]) + ")";
                return false;
            }
        }
    }
    return true;
}

// Runtime state of stage 3 (`--fetch pool`): owns `pool::PoolPlanner`, residency mirror,
// causality timestamps, dirty-slot tracking, GPU pool transfers, and random 32-spot K/V checks.
struct PoolRuntimeState {
    pool::PoolPlanner planner;
    uint32_t n_layers = 0u;
    uint32_t pool_pages = 0u;           // F
    uint32_t max_pages = 0u;
    uint32_t active_pool_slots = 0u;    // initial slots filled (`<= F`)
    uint64_t step_id = 0ull;

    // Flat `[n_layers * pool_pages]` residency mirror (-1 = empty) & causality / dirty metadata
    std::vector<int32_t> residency;
    std::vector<int64_t> last_insert_pos;       // -1 = initial/prefill; >= 0 = logical token pos when loaded
    std::vector<int64_t> last_attn_source_pos;  // -1 = non-attn; >= 0 = real captured Q logical token pos
    std::vector<uint8_t> dirty_slot_flags;
    std::vector<size_t> dirty_slot_list;        // O(|dirty|) list of dirty flat slot indices

    // Per-page status `[max_pages]`
    std::vector<uint8_t> is_graduated;
    std::vector<uint8_t> is_pinned;
    std::vector<uint8_t> is_user_excluded;
    std::vector<uint8_t> attn_exclude_mask;     // 1 = excluded, 0 = active candidate (graduated - pinned - user_excl)
    std::vector<const uint8_t *> attn_exclude_ptrs;

    // Cumulative transfer & verification metrics
    std::vector<uint64_t> layer_loads_total;
    uint64_t prefill_loads_total = 0ull;
    uint64_t probe_loads_total = 0ull;
    uint64_t pool_load_bytes = 0ull;
    uint64_t graduated_pages_count = 0ull;
    uint64_t pinned_pages_count = 0ull;
    uint64_t kv_spot_check_rounds = 0ull;
    uint64_t kv_spot_checks_count = 0ull;
    uint64_t causality_checks_count = 0ull;
    uint64_t future_leak_count = 0ull;
    PoolFaultState fault_state;

    // Optional observer pointer to active `GpuBatchWriter` (checked before every GPU spot-check readback;
    // intentionally NOT cleared by `init()` so `--session-reload-inplace 1` retains the active guard).
    const x15_copy::GpuBatchWriter * copy_writer_check_ptr = nullptr;

    // Optional observer pointer to active `PosSqueeze` (spot-check rotates expected shelf K by
    // `applied_delta[L, s]`; intentionally NOT cleared by `init()` so session restore keeps it bound).
    const PosSqueeze * pos_squeeze_check_ptr = nullptr;

    // Reusable readback, spot-check, & batched-fetch scratch buffers (allocated once)
    struct PlannedPoolTransfer {
        uint32_t layer_slot = 0u;
        uint32_t pool_slot = 0u;
        uint32_t page_id = 0u;
        uint32_t gpu_src_page = 0u;
        int32_t rec_page = -1;
        int64_t stamped_attn_pos = -1;
        size_t flat_idx = 0u;
        bool delivered = false;
        int64_t gpu_delta = 0LL;
        int64_t rec_delta = 0LL;
        size_t pre_rot_idx = static_cast<size_t>(-1);
    };
    struct SpotCheckMeta {
        uint32_t layer_slot = 0u;
        uint32_t pool_slot = 0u;
        uint32_t page_id = 0u;
        size_t flat_idx = 0u;
        bool checked = false;
    };

    std::vector<uint8_t> rb_k_scratch;
    std::vector<uint8_t> rb_k_rot_scratch;
    std::vector<uint8_t> rb_v_scratch;
    std::vector<size_t> spot_eligible_scratch;
    std::vector<uint8_t> spot_selected_scratch;
    std::vector<size_t> spot_dirty_valid_scratch;
    std::vector<size_t> spot_dirty_picked_scratch;
    std::vector<size_t> spot_to_check_scratch;
    std::vector<size_t> spot_sampled_scratch;
    std::vector<FetchReq> fetch_reqs_scratch;
    std::vector<PlannedPoolTransfer> planned_transfers_scratch;
    std::vector<uint8_t> batch_slot_seen_scratch;
    std::vector<FetchReq> spot_fetch_reqs_scratch;
    std::vector<SpotCheckMeta> spot_fetch_meta_scratch;

    void mark_slot_dirty(size_t flat_idx) {
        if (dirty_slot_flags[flat_idx] == 0u) {
            dirty_slot_flags[flat_idx] = 1u;
            dirty_slot_list.push_back(flat_idx);
        }
    }

    void clear_all_dirty_slots() {
        std::fill(dirty_slot_flags.begin(), dirty_slot_flags.end(), static_cast<uint8_t>(0));
        dirty_slot_list.clear();
    }

    bool has_dirty_slots() const noexcept {
        for (size_t idx : dirty_slot_list) {
            if (idx < dirty_slot_flags.size() && dirty_slot_flags[idx] != 0u) {
                return true;
            }
        }
        return false;
    }

    void compact_dirty_slot_list() {
        size_t w = 0u;
        for (size_t i = 0u; i < dirty_slot_list.size(); i++) {
            const size_t idx = dirty_slot_list[i];
            if (idx < dirty_slot_flags.size() && dirty_slot_flags[idx] != 0u) {
                dirty_slot_list[w++] = idx;
            }
        }
        dirty_slot_list.resize(w);
    }

    bool init(
        uint32_t n_layers_in,
        uint32_t pool_pages_in,
        uint32_t max_pages_in,
        const std::vector<int> & user_excluded_pages,
        std::string & err
    ) {
        if (n_layers_in == 0u || pool_pages_in == 0u || max_pages_in == 0u) {
            err = "PoolRuntimeState::init: n_layers, pool_pages, and max_pages must be > 0";
            return false;
        }
        pool::Config pcfg;
        pcfg.n_layers = static_cast<int>(n_layers_in);
        pcfg.slots = static_cast<int>(pool_pages_in);
        pcfg.max_pages = static_cast<int>(max_pages_in);
        if (!planner.init(pcfg, err)) {
            err = "PoolPlanner::init failed: " + err;
            return false;
        }
        n_layers = n_layers_in;
        pool_pages = pool_pages_in;
        max_pages = max_pages_in;
        active_pool_slots = 0u;
        step_id = 0ull;

        const size_t total_slots = static_cast<size_t>(n_layers) * static_cast<size_t>(pool_pages);
        residency.assign(total_slots, -1);
        last_insert_pos.assign(total_slots, -1);
        last_attn_source_pos.assign(total_slots, -1);
        dirty_slot_flags.assign(total_slots, static_cast<uint8_t>(0));
        dirty_slot_list.clear();
        dirty_slot_list.reserve((std::min)(total_slots, static_cast<size_t>(4096u)));

        spot_eligible_scratch.reserve(total_slots);
        spot_selected_scratch.assign(total_slots, static_cast<uint8_t>(0));
        batch_slot_seen_scratch.assign(total_slots, static_cast<uint8_t>(0));
        spot_to_check_scratch.reserve((std::min)(total_slots, static_cast<size_t>(1024u)));
        spot_sampled_scratch.reserve(64u);

        is_graduated.assign(static_cast<size_t>(max_pages), static_cast<uint8_t>(0));
        is_pinned.assign(static_cast<size_t>(max_pages), static_cast<uint8_t>(0));
        is_user_excluded.assign(static_cast<size_t>(max_pages), static_cast<uint8_t>(0));
        attn_exclude_mask.assign(static_cast<size_t>(max_pages), static_cast<uint8_t>(1));
        attn_exclude_ptrs.assign(static_cast<size_t>(n_layers), attn_exclude_mask.data());

        for (int p : user_excluded_pages) {
            if (p < 0 || static_cast<uint32_t>(p) >= max_pages) {
                err = "PoolRuntimeState::init: excluded page out of range: " + std::to_string(p);
                return false;
            }
            is_user_excluded[static_cast<size_t>(p)] = 1u;
        }

        layer_loads_total.assign(static_cast<size_t>(n_layers), 0ull);
        prefill_loads_total = 0ull;
        probe_loads_total = 0ull;
        pool_load_bytes = 0ull;
        graduated_pages_count = 0ull;
        pinned_pages_count = 0ull;
        kv_spot_check_rounds = 0ull;
        kv_spot_checks_count = 0ull;
        causality_checks_count = 0ull;
        future_leak_count = 0ull;
        fault_state = PoolFaultState{};
        return true;
    }

    // Register initial prefix pages `0 .. init_count - 1` (`init_count = min(F, prefix_pages)`).
    bool register_initial_pages(uint32_t init_count, std::string & err) {
        if (init_count > pool_pages || init_count > max_pages) {
            err = "PoolRuntimeState::register_initial_pages: count out of range";
            return false;
        }
        for (uint32_t s = 0u; s < init_count; s++) {
            if (!planner.set_initial(static_cast<int>(s), static_cast<int>(s), err)) {
                err = "PoolPlanner::set_initial(" + std::to_string(s) + ") failed: " + err;
                return false;
            }
            for (uint32_t L = 0u; L < n_layers; L++) {
                residency[static_cast<size_t>(L) * static_cast<size_t>(pool_pages) + static_cast<size_t>(s)] =
                    static_cast<int32_t>(s);
            }
        }
        active_pool_slots = init_count;
        return true;
    }

    // Stage 3 Fix #3: when document prefix < F * 64, as soon as continuation/ask writes
    // the first cell of page `p < F`, immediately register page `p` in pool slot `p` (ungraduated,
    // so never overwritten and never counted as empty in `PoolPlanner` or `residency.u16`).
    bool register_live_initial_page_if_needed(int32_t abs_pos, uint32_t page_tokens, std::string & err) {
        if (abs_pos < 0 || page_tokens == 0u) {
            err = "register_live_initial_page_if_needed: invalid abs_pos/page_tokens";
            return false;
        }
        const uint32_t page_p = static_cast<uint32_t>(abs_pos) / page_tokens;
        if (page_p >= pool_pages || page_p < active_pool_slots) {
            return true;
        }
        if (page_p != active_pool_slots || page_p >= max_pages) {
            err = "register_live_initial_page_if_needed: non-contiguous live pool page=" +
                  std::to_string(page_p) + " expected=" + std::to_string(active_pool_slots);
            return false;
        }
        if (!planner.set_initial(static_cast<int>(page_p), static_cast<int>(page_p), err)) {
            err = "PoolPlanner::set_initial(live page=" + std::to_string(page_p) + ") failed: " + err;
            return false;
        }
        for (uint32_t L = 0u; L < n_layers; L++) {
            residency[static_cast<size_t>(L) * static_cast<size_t>(pool_pages) + static_cast<size_t>(page_p)] =
                static_cast<int32_t>(page_p);
        }
        active_pool_slots = page_p + 1u;
        return true;
    }

    // Independent victim protection check (Stage 3 Fix #9-2): refuse overwriting any slot holding
    // an ungraduated or pinned page regardless of what `PoolPlanner` emitted.
    bool check_victim_slot_unprotected(uint32_t layer_slot, uint32_t pool_slot, std::string & err) const {
        const size_t flat_idx =
            static_cast<size_t>(layer_slot) * static_cast<size_t>(pool_pages) + static_cast<size_t>(pool_slot);
        const int32_t old_p = residency[flat_idx];
        if (old_p < 0) {
            return true;
        }
        const uint32_t old_pu = static_cast<uint32_t>(old_p);
        if (old_pu >= max_pages || is_graduated[old_pu] == 0u || is_pinned[old_pu] != 0u) {
            err = "POOL_VICTIM_PROTECTION_BREACH: refused overwrite of protected slot (layer=" +
                  std::to_string(layer_slot) + ", slot=" + std::to_string(pool_slot) +
                  ", old_page=" + std::to_string(old_p) +
                  ", graduated=" + std::to_string(old_pu < max_pages ? is_graduated[old_pu] : 0u) +
                  ", pinned=" + std::to_string(old_pu < max_pages ? is_pinned[old_pu] : 0u) + ")";
            return false;
        }
        return true;
    }

    // Verify `residency[L, s] == planner.page_at(L, s)` across all `(L, s)` (Stage 3 Fix #9-2).
    bool verify_residency_matches_planner(std::string & err) const {
        for (uint32_t L = 0u; L < n_layers; L++) {
            for (uint32_t s = 0u; s < pool_pages; s++) {
                const size_t idx =
                    static_cast<size_t>(L) * static_cast<size_t>(pool_pages) + static_cast<size_t>(s);
                const int pp = planner.page_at(static_cast<int>(L), static_cast<int>(s));
                if (residency[idx] != pp) {
                    err = "POOL_RESIDENCY_PLANNER_MISMATCH: layer_slot=" + std::to_string(L) +
                          " slot=" + std::to_string(s) +
                          " residency=" + std::to_string(residency[idx]) +
                          " planner=" + std::to_string(pp);
                    return false;
                }
            }
        }
        return true;
    }

    bool mark_page_graduated(uint32_t page_id, bool pin, std::string & err) {
        if (page_id >= max_pages) {
            err = "PoolRuntimeState::mark_page_graduated: page_id out of range";
            return false;
        }
        if (is_graduated[page_id] != 0u) {
            err = "PoolRuntimeState::mark_page_graduated: duplicate graduation of page_id=" + std::to_string(page_id);
            return false;
        }
        is_graduated[page_id] = 1u;
        is_pinned[page_id] = pin ? 1u : 0u;
        attn_exclude_mask[page_id] = (pin || is_user_excluded[page_id] != 0u) ? 1u : 0u;
        graduated_pages_count++;
        if (pin) {
            pinned_pages_count++;
        }

        if (page_id < active_pool_slots) {
            if (!planner.graduate(static_cast<int>(page_id), pin, err)) {
                err = "PoolPlanner::graduate(" + std::to_string(page_id) + ") failed: " + err;
                return false;
            }
            for (uint32_t L = 0u; L < n_layers; L++) {
                if (planner.page_at(static_cast<int>(L), static_cast<int>(page_id)) != static_cast<int>(page_id)) {
                    err = "PoolRuntimeState: initial graduated page=" + std::to_string(page_id) +
                          " not at expected pool slot at layer=" + std::to_string(L);
                    return false;
                }
            }
        }
        return true;
    }

    // e8: the delta recorded for a GPU slot must be the delta that the current position asks for (0 for empty and
    // un-graduated slots). Comparing K alone cannot see a forgotten refresh, because K and its record then agree.
    bool check_slot_applied_delta(size_t flat_idx, std::string & err) const {
        if (pos_squeeze_check_ptr == nullptr || !pos_squeeze_check_ptr->enabled) {
            return true;
        }
        const uint32_t L = static_cast<uint32_t>(flat_idx / static_cast<size_t>(pool_pages));
        const uint32_t s = static_cast<uint32_t>(flat_idx % static_cast<size_t>(pool_pages));
        const int32_t rp = residency[flat_idx];
        int64_t want = 0LL;
        if (rp >= 0) {
            const uint32_t pu = static_cast<uint32_t>(rp);
            if (pu < max_pages && is_graduated[pu] != 0u &&
                !pos_squeeze_check_ptr->compute_current_delta_checked(pu, want, err)) {
                return false;
            }
        }
        const int64_t got = pos_squeeze_check_ptr->get_applied_delta(L, s);
        if (got != want) {
            err = "POOL_KV_SPOT_CHECK_MISMATCH: pos_squeeze delta mismatch at layer_slot=" + std::to_string(L) +
                  " slot=" + std::to_string(s) + " recorded_page=" + std::to_string(rp) +
                  " applied_delta=" + std::to_string(got) + " expected=" + std::to_string(want);
            return false;
        }
        return true;
    }

    // Same check for every slot (records only, no GPU read).
    bool check_all_applied_deltas(std::string & err) const {
        if (pos_squeeze_check_ptr == nullptr || !pos_squeeze_check_ptr->enabled) {
            return true;
        }
        const size_t total_slots = static_cast<size_t>(n_layers) * static_cast<size_t>(pool_pages);
        for (size_t idx = 0u; idx < total_slots; ++idx) {
            if (!check_slot_applied_delta(idx, err)) {
                return false;
            }
        }
        return true;
    }

    // Verify one `(layer, slot)` GPU K/V page matches `shelf[residency[L, slot]]` byte-for-byte.
    // Uses `page_ptr` directly when in RAM and `shelf.fetch` when `page_ptr == nullptr` (SSD-tiered).
    // Caller MUST have synchronized the context (`llama_synchronize(ctx)`) before calling!
    bool verify_one_slot_against_shelf(
        const KvTensorTable & tensors,
        const PoolShelf & shelf,
        uint32_t layer_slot,
        uint32_t pool_slot,
        std::string & err
    ) {
        if (!check_copy_writer_flushed(copy_writer_check_ptr, "SPOT_CHECK", err)) {
            return false;
        }
        if (layer_slot >= n_layers || pool_slot >= pool_pages) {
            err = "verify_one_slot_against_shelf: index out of bounds";
            return false;
        }
        const size_t flat_idx =
            static_cast<size_t>(layer_slot) * static_cast<size_t>(pool_pages) + static_cast<size_t>(pool_slot);
        if (!check_slot_applied_delta(flat_idx, err)) {
            return false;
        }
        const int32_t rec_page = residency[flat_idx];
        if (rec_page < 0) {
            return true;  // empty slot
        }
        const uint32_t pu = static_cast<uint32_t>(rec_page);
        if (pu >= max_pages || is_graduated[pu] == 0u) {
            return true;  // un-graduated initial page (not yet archived in shelf)
        }

        const size_t k_pbytes = shelf.k_page_bytes();
        const size_t v_pbytes = shelf.v_page_bytes();
        rb_k_scratch.resize(k_pbytes);
        rb_v_scratch.resize(v_pbytes);

        const size_t tok0 = static_cast<size_t>(pool_slot) * static_cast<size_t>(shelf.page_tokens());
        const size_t k_off = tok0 * static_cast<size_t>(tensors.k_row_bytes);
        const size_t v_off = tok0 * static_cast<size_t>(tensors.v_row_bytes);
        ggml_backend_tensor_get(tensors.cache_k[layer_slot], rb_k_scratch.data(), k_off, k_pbytes);
        ggml_backend_tensor_get(tensors.cache_v[layer_slot], rb_v_scratch.data(), v_off, v_pbytes);

        auto compare_kv = [&](const uint8_t * exp_k, const uint8_t * exp_v, std::string & cerr) -> bool {
            const uint8_t * cmp_k = exp_k;
            int64_t app_delta = 0LL;
            if (pos_squeeze_check_ptr != nullptr && pos_squeeze_check_ptr->enabled) {
                app_delta = pos_squeeze_check_ptr->get_applied_delta(layer_slot, pool_slot);
                if (app_delta != 0LL) {
                    cmp_k = pos_squeeze_check_ptr->rotate_k_for_expected(exp_k, app_delta, rb_k_rot_scratch);
                }
            }
            if (std::memcmp(rb_k_scratch.data(), cmp_k, k_pbytes) != 0) {
                cerr = "POOL_KV_SPOT_CHECK_MISMATCH: K mismatch at layer=" +
                       std::to_string(tensors.expected_layers[layer_slot]) +
                       " slot=" + std::to_string(pool_slot) +
                       " recorded_page=" + std::to_string(pu) +
                       (app_delta != 0LL ? (" applied_delta=" + std::to_string(app_delta)) : std::string());
                return false;
            }
            if (std::memcmp(rb_v_scratch.data(), exp_v, v_pbytes) != 0) {
                cerr = "POOL_KV_SPOT_CHECK_MISMATCH: V mismatch at layer=" +
                       std::to_string(tensors.expected_layers[layer_slot]) +
                       " slot=" + std::to_string(pool_slot) +
                       " recorded_page=" + std::to_string(pu);
                return false;
            }
            return true;
        };

        const uint8_t * exp_page = shelf.page_ptr(pu);
        if (exp_page != nullptr) {
            const uint8_t * exp_k = exp_page + shelf.layer_k_offset_in_page(layer_slot);
            const uint8_t * exp_v = exp_page + shelf.layer_v_offset_in_page(layer_slot);
            if (!compare_kv(exp_k, exp_v, err)) {
                return false;
            }
        } else {
            if (!shelf.has_page(pu)) {
                err = "POOL_KV_SPOT_CHECK_FAIL: graduated resident page=" + std::to_string(pu) +
                      " missing from shelf at layer=" + std::to_string(tensors.expected_layers[layer_slot]) +
                      " slot=" + std::to_string(pool_slot);
                return false;
            }
            const FetchReq req{layer_slot, pu, 0ull};
            size_t delivered = 0u;
            std::string sink_err;
            const bool ok = shelf.fetch_uncounted(
                &req, 1,
                [&](uint64_t /*tag*/, const uint8_t * exp_k, const uint8_t * exp_v) -> bool {
                    if (!compare_kv(exp_k, exp_v, sink_err)) {
                        return false;
                    }
                    delivered++;
                    return true;
                },
                err,
                /*cache_in_ram=*/false);
            if (!ok) {
                if (!sink_err.empty()) err = sink_err;
                return false;
            }
            if (delivered != 1u) {
                err = "POOL_KV_SPOT_CHECK_FAIL: incomplete shelf fetch for page=" + std::to_string(pu);
                return false;
            }
        }

        dirty_slot_flags[flat_idx] = 0u;
        kv_spot_checks_count++;
        return true;
    }

    // Core combined batched-fetch implementation for 1 or 2 load groups (`loads_a` with
    // `attn_source_pos_a`, followed by `loads_b` with `attn_source_pos_b` — e.g. `text_loads` +
    // `attn_loads` merged into ONE `shelf.fetch(...)` call in `--search text+attn`).
    // Fail-closed guarantees:
    //   - Validates every load, victim protection, and slot uniqueness across BOTH groups BEFORE
    //     touching GPU. A same-step `(layer, slot)` collision fails closed (never silently split).
    //   - For `--fault shelf-ssd-corrupt`, ONLY selects a chunk NOT currently in RAM LRU and ONLY
    //     records `fault_state.injected = true` when `checksum_failures` actually increments.
    //   - Subtracts `sink` GPU-copy time so `shelf_fetch_wait_seconds_out` reports pure shelf wait.
    //   - Commits residency / causality timestamps / dirty flags / counters in exact canonical order
    //     (`loads_a` then `loads_b`) so completion-order permutations NEVER change records.
    template <typename WriteGpuSlotFn, typename VerifyDirtyFn, typename NowSecFn>
    bool apply_pool_loads_combined_impl(
        const PoolShelf & shelf,
        const std::vector<pool::Load> & loads_a,
        int64_t attn_source_pos_a,
        const std::vector<pool::Load> & loads_b,
        int64_t attn_source_pos_b,
        bool is_prefill,
        int64_t current_pos,
        bool verify_dirty_before_overwrite,
        bool allow_fault_inject,
        const std::string & fault_mode,
        WriteGpuSlotFn && write_gpu_slot_fn,
        VerifyDirtyFn && verify_dirty_fn,
        NowSecFn && now_sec_fn,
        double & dirty_audit_seconds_out,
        std::string & err,
        double * shelf_fetch_wait_seconds_out = nullptr,
        x15_copy::GpuBatchWriter * copy_writer = nullptr,
        PosSqueeze * pos_squeeze = nullptr
    ) {
        dirty_audit_seconds_out = 0.0;
        if (shelf_fetch_wait_seconds_out) {
            *shelf_fetch_wait_seconds_out = 0.0;
        }
        const size_t total_loads = loads_a.size() + loads_b.size();
        if (total_loads == 0u) {
            return true;
        }
        const size_t k_pbytes = shelf.k_page_bytes();
        const size_t v_pbytes = shelf.v_page_bytes();
        const size_t total_slots = static_cast<size_t>(n_layers) * static_cast<size_t>(pool_pages);
        if (batch_slot_seen_scratch.size() != total_slots) {
            batch_slot_seen_scratch.assign(total_slots, static_cast<uint8_t>(0));
        }

        planned_transfers_scratch.clear();
        fetch_reqs_scratch.clear();
        planned_transfers_scratch.reserve(total_loads);
        fetch_reqs_scratch.reserve(total_loads);

        auto clear_seen = [&]() {
            for (const auto & tr : planned_transfers_scratch) {
                batch_slot_seen_scratch[tr.flat_idx] = 0u;
            }
        };

        // Hold planned non-SSD fault metadata locally during Phase 1 so `fault_state.injected`
        // is committed ONLY after GPU writes actually succeed in Phase 2 (matching `snap-e5`).
        PoolFaultState pending_fault;

        auto validate_group = [&](const std::vector<pool::Load> & grp, int64_t grp_attn_pos) -> bool {
            for (size_t i = 0u; i < grp.size(); i++) {
                const auto & ld = grp[i];
                if (ld.layer < 0 || static_cast<uint32_t>(ld.layer) >= n_layers ||
                    ld.slot < 0 || static_cast<uint32_t>(ld.slot) >= pool_pages ||
                    ld.page < 0 || static_cast<uint32_t>(ld.page) >= max_pages) {
                    err = "apply_pool_loads: out-of-range Load(layer=" + std::to_string(ld.layer) +
                          ", slot=" + std::to_string(ld.slot) + ", page=" + std::to_string(ld.page) + ")";
                    return false;
                }
                const uint32_t L = static_cast<uint32_t>(ld.layer);
                const uint32_t s = static_cast<uint32_t>(ld.slot);
                const uint32_t p = static_cast<uint32_t>(ld.page);
                if (is_graduated[p] == 0u || !shelf.has_page(p)) {
                    err = "apply_pool_loads: planner requested non-graduated/non-shelf page=" + std::to_string(p);
                    return false;
                }
                if (planner.page_at(ld.layer, ld.slot) != ld.page ||
                    planner.slot_of(ld.layer, ld.page) != ld.slot) {
                    err = "apply_pool_loads: PoolPlanner state disagrees with emitted Load at layer=" +
                          std::to_string(L) + " slot=" + std::to_string(s) + " page=" + std::to_string(p);
                    return false;
                }
                if (!check_victim_slot_unprotected(L, s, err)) {
                    return false;
                }

                const size_t flat_idx =
                    static_cast<size_t>(L) * static_cast<size_t>(pool_pages) + static_cast<size_t>(s);
                if (batch_slot_seen_scratch[flat_idx] != 0u) {
                    err = "apply_pool_loads: duplicate destination slot in same step batch (layer=" +
                          std::to_string(L) + ", slot=" + std::to_string(s) + ")";
                    return false;
                }

                if (verify_dirty_before_overwrite && dirty_slot_flags[flat_idx] != 0u) {
                    const double t_da0 = now_sec_fn();
                    if (!verify_dirty_fn(L, s, err)) {
                        return false;
                    }
                    dirty_audit_seconds_out += (now_sec_fn() - t_da0);
                }

                uint32_t gpu_src_page = p;
                int32_t rec_page = static_cast<int32_t>(p);
                int64_t stamped_attn_pos = grp_attn_pos;
                if (allow_fault_inject && !fault_state.injected && !pending_fault.injected) {
                    if (fault_mode == "pool-wrong-page" || fault_mode == "pool-wrong-record") {
                        uint32_t alt_p = 0u;
                        if (!choose_fault_neighbor_shelf_page(shelf, p, alt_p, err)) {
                            return false;
                        }
                        pending_fault.injected = true;
                        pending_fault.layer = static_cast<int32_t>(L);
                        pending_fault.slot = static_cast<int32_t>(s);
                        pending_fault.page = static_cast<int32_t>(p);
                        pending_fault.alt_page = static_cast<int32_t>(alt_p);
                        if (fault_mode == "pool-wrong-page") {
                            gpu_src_page = alt_p;  // GPU gets neighbor bytes; record stays `p`
                        } else {
                            rec_page = static_cast<int32_t>(alt_p);  // GPU gets right bytes; record shifted to neighbor
                        }
                    } else if (fault_mode == "pool-future-q" && grp_attn_pos >= 0 && current_pos >= 0) {
                        // Intentional lag=0 / future Q breach: stamp `cur_pos` instead of past Q pos
                        pending_fault.injected = true;
                        pending_fault.layer = static_cast<int32_t>(L);
                        pending_fault.slot = static_cast<int32_t>(s);
                        pending_fault.page = static_cast<int32_t>(p);
                        pending_fault.alt_page = static_cast<int32_t>(current_pos);
                        stamped_attn_pos = current_pos;
                    }
                }

                batch_slot_seen_scratch[flat_idx] = 1u;
                const uint64_t tag = static_cast<uint64_t>(planned_transfers_scratch.size());
                planned_transfers_scratch.push_back(PlannedPoolTransfer{
                    L, s, p, gpu_src_page, rec_page, stamped_attn_pos, flat_idx, /*delivered=*/false});
                fetch_reqs_scratch.push_back(FetchReq{L, gpu_src_page, tag});
            }
            return true;
        };

        // Phase 1: Validate both groups and detect any same-step `(layer, slot)` collision upfront.
        if (!validate_group(loads_a, attn_source_pos_a) ||
            !validate_group(loads_b, attn_source_pos_b)) {
            clear_seen();
            return false;
        }
        clear_seen();

        // When position squeeze is active, compute target deltas for every planned transfer and
        // pre-rotate all RAM-resident `delta != 0` K pages in parallel BEFORE `shelf.fetch(...)`.
        // SSD-delivered chunks are rotated in the fetch sink as they arrive.
        const bool squeeze_on = (pos_squeeze != nullptr && pos_squeeze->enabled);
        std::vector<uint8_t> pre_rot_buf;
        std::vector<x15_krot::Turn> squeeze_turns;
        std::unordered_map<int64_t, size_t> squeeze_turn_map;
        auto get_sq_turn_idx = [&](int64_t d) -> size_t {
            const auto it = squeeze_turn_map.find(d);
            if (it != squeeze_turn_map.end()) return it->second;
            const size_t idx = squeeze_turns.size();
            squeeze_turns.emplace_back(d);
            squeeze_turn_map.emplace(d, idx);
            return idx;
        };
        if (squeeze_on) {
            std::vector<size_t> ram_rot_indices;
            std::vector<size_t> ram_rot_turn_idx;
            std::vector<const uint8_t *> ram_rot_srcs;
            ram_rot_indices.reserve(planned_transfers_scratch.size());
            ram_rot_turn_idx.reserve(planned_transfers_scratch.size());
            ram_rot_srcs.reserve(planned_transfers_scratch.size());

            for (size_t i = 0u; i < planned_transfers_scratch.size(); ++i) {
                auto & tr = planned_transfers_scratch[i];
                if (!pos_squeeze->compute_current_delta_checked(tr.gpu_src_page, tr.gpu_delta, err) ||
                    !pos_squeeze->compute_current_delta_checked(tr.page_id, tr.rec_delta, err)) {
                    return false;
                }
                if (tr.gpu_delta != 0LL) {
                    const size_t tidx = get_sq_turn_idx(tr.gpu_delta);
                    const uint8_t * ram_pb = shelf.page_ptr(tr.gpu_src_page);
                    if (ram_pb != nullptr) {
                        tr.pre_rot_idx = ram_rot_indices.size();
                        ram_rot_indices.push_back(i);
                        ram_rot_turn_idx.push_back(tidx);
                        ram_rot_srcs.push_back(ram_pb + shelf.layer_k_offset_in_page(tr.layer_slot));
                    }
                }
            }
            if (!ram_rot_indices.empty()) {
                pre_rot_buf.resize(ram_rot_indices.size() * k_pbytes);
                const size_t pt_rows = static_cast<size_t>(shelf.page_tokens());
                const double t_rot0 = now_sec_fn();
                pos_squeeze->workers.parallel_for(ram_rot_indices.size(), [&](size_t wi) {
                    uint8_t * dst = pre_rot_buf.data() + wi * k_pbytes;
                    x15_krot::rotate_rows(ram_rot_srcs[wi], dst, pt_rows, squeeze_turns[ram_rot_turn_idx[wi]]);
                });
                pos_squeeze->rotate_seconds += (std::max)(0.0, now_sec_fn() - t_rot0);
            }
        }

        // Optional intentional SSD tamper (`--fault shelf-ssd-corrupt`): ONLY tamper a chunk
        // that is NOT currently in the RAM LRU cache (if all chunks in this step are RAM-cached,
        // skip tampering here and let a later step or fallback inject on an SSD-only chunk).
        bool fault_corrupt_attempted = false;
        const uint64_t csum_fail_before = shelf.stats().checksum_failures;
        size_t fault_corrupt_idx = 0u;
        if (allow_fault_inject && !fault_state.injected &&
            fault_mode == "shelf-ssd-corrupt" && shelf.ssd_active() &&
            !planned_transfers_scratch.empty()) {
            for (size_t i = 0u; i < planned_transfers_scratch.size(); i++) {
                const auto & tr = planned_transfers_scratch[i];
                if (!shelf.is_chunk_in_ram_cache(tr.layer_slot, tr.gpu_src_page)) {
                    if (!shelf.corrupt_ssd_chunk_for_fault(tr.layer_slot, tr.gpu_src_page, err)) {
                        return false;
                    }
                    fault_corrupt_attempted = true;
                    fault_corrupt_idx = i;
                    break;
                }
            }
        }

        // Phase 2: Single batched `shelf.fetch(...)` streaming completed chunks straight to GPU slots.
        // Subtract `sink` GPU-copy time so `shelf_fetch_wait_seconds_out` measures pure shelf wait.
        // RAII guard ensures `copy_writer->flush()` always runs even on exception unwind.
        struct BatchCopyFlushGuard {
            x15_copy::GpuBatchWriter * w = nullptr;
            ~BatchCopyFlushGuard() {
                if (w != nullptr && w->has_pending()) {
                    std::string ignored;
                    (void)w->flush(ignored);
                }
            }
        } copy_flush_guard{copy_writer};

        size_t delivered_count = 0u;
        std::string sink_err;
        double sink_copy_dt = 0.0;
        std::vector<uint8_t> ssd_rot_k_scratch;
        const size_t shelf_pt_rows = static_cast<size_t>(shelf.page_tokens());
        const double t_f0 = now_sec_fn();
        const bool fetch_ok = shelf.fetch(
            fetch_reqs_scratch.data(),
            static_cast<int>(fetch_reqs_scratch.size()),
            [&](uint64_t tag, const uint8_t * k_ptr, const uint8_t * v_ptr) -> bool {
                const double t_s0 = now_sec_fn();
                if (tag >= planned_transfers_scratch.size()) {
                    sink_err = "apply_pool_loads: shelf.fetch returned out-of-range tag=" + std::to_string(tag);
                    sink_copy_dt += (std::max)(0.0, now_sec_fn() - t_s0);
                    return false;
                }
                auto & tr = planned_transfers_scratch[static_cast<size_t>(tag)];
                if (tr.delivered) {
                    sink_err = "apply_pool_loads: duplicate shelf.fetch delivery for tag=" + std::to_string(tag);
                    sink_copy_dt += (std::max)(0.0, now_sec_fn() - t_s0);
                    return false;
                }
                const uint8_t * eff_k = k_ptr;
                if (tr.pre_rot_idx != static_cast<size_t>(-1)) {
                    eff_k = pre_rot_buf.data() + tr.pre_rot_idx * k_pbytes;
                } else if (squeeze_on && tr.gpu_delta != 0LL) {
                    ssd_rot_k_scratch.resize(k_pbytes);
                    const double t_r0 = now_sec_fn();
                    x15_krot::rotate_rows(
                        k_ptr, ssd_rot_k_scratch.data(), shelf_pt_rows,
                        squeeze_turns[squeeze_turn_map.at(tr.gpu_delta)]);
                    pos_squeeze->rotate_seconds += (std::max)(0.0, now_sec_fn() - t_r0);
                    eff_k = ssd_rot_k_scratch.data();
                }
                if (!write_gpu_slot_fn(tr.layer_slot, tr.pool_slot, eff_k, v_ptr, sink_err)) {
                    sink_copy_dt += (std::max)(0.0, now_sec_fn() - t_s0);
                    return false;
                }
                sink_copy_dt += (std::max)(0.0, now_sec_fn() - t_s0);
                tr.delivered = true;
                delivered_count++;
                return true;
            },
            err,
            /*count_in_stats=*/true,
            /*cache_in_ram=*/true);
        const double fetch_dt = (std::max)(0.0, (now_sec_fn() - t_f0) - sink_copy_dt);
        if (shelf_fetch_wait_seconds_out) {
            *shelf_fetch_wait_seconds_out = fetch_dt;
        }

        // ALWAYS flush `copy_writer` before returning (both normal and error paths) and
        // strictly BEFORE Phase 3 commits residency/dirty flags.
        bool flush_ok = true;
        std::string flush_err;
        if (copy_writer != nullptr) {
            flush_ok = copy_writer->flush(flush_err);
        }

        if (!fetch_ok) {
            if (!sink_err.empty()) {
                err = sink_err;
            } else if (fault_corrupt_attempted &&
                       shelf.stats().checksum_failures > csum_fail_before) {
                const auto & tf = planned_transfers_scratch[fault_corrupt_idx];
                fault_state.injected = true;
                fault_state.layer = static_cast<int32_t>(tf.layer_slot);
                fault_state.slot = static_cast<int32_t>(tf.pool_slot);
                fault_state.page = static_cast<int32_t>(tf.gpu_src_page);
            }
            if (!flush_ok && !flush_err.empty()) {
                err += " (copy_writer flush also failed: " + flush_err + ")";
            }
            return false;
        }
        if (!flush_ok) {
            err = "apply_pool_loads: copy_writer flush failed: " + flush_err;
            return false;
        }
        if (fault_corrupt_attempted) {
            err = "SHELF_SSD_CORRUPT_NOT_CAUGHT: corrupted SSD-only chunk returned ok";
            return false;
        }
        if (delivered_count != planned_transfers_scratch.size()) {
            err = "apply_pool_loads: incomplete shelf.fetch delivery (" +
                  std::to_string(delivered_count) + " != " +
                  std::to_string(planned_transfers_scratch.size()) + ")";
            return false;
        }
        for (const auto & tr : planned_transfers_scratch) {
            if (!tr.delivered) {
                err = "apply_pool_loads: undelivered transfer at layer=" + std::to_string(tr.layer_slot) +
                      " slot=" + std::to_string(tr.pool_slot) + " page=" + std::to_string(tr.page_id);
                return false;
            }
        }

        // Phase 3: Commit fault flag (after GPU write succeeded), residency, causality timestamps,
        // dirty flags, and counters in canonical order (`loads_a` then `loads_b`) so completion-order
        // permutations NEVER change records.
        if (pending_fault.injected) {
            fault_state = pending_fault;
        }
        for (const auto & tr : planned_transfers_scratch) {
            residency[tr.flat_idx] = tr.rec_page;
            last_insert_pos[tr.flat_idx] = current_pos;
            last_attn_source_pos[tr.flat_idx] = tr.stamped_attn_pos;
            if (squeeze_on) {
                pos_squeeze->record_applied_delta(tr.layer_slot, tr.pool_slot, tr.rec_delta);
            }
            mark_slot_dirty(tr.flat_idx);

            layer_loads_total[tr.layer_slot]++;
            if (is_prefill) {
                prefill_loads_total++;
            } else {
                probe_loads_total++;
            }
            pool_load_bytes += static_cast<uint64_t>(k_pbytes + v_pbytes);
        }
        return true;
    }

    // Production combined `PoolShelf -> GPU pool` load for two groups (e.g. `text_loads` + `attn_loads`).
    // Caller MUST call `llama_synchronize(ctx)` BEFORE invoking when `!loads_a.empty() || !loads_b.empty()`.
    template <typename NowSecFn>
    bool apply_pool_loads_combined(
        KvTensorTable & tensors,
        const PoolShelf & shelf,
        const std::vector<pool::Load> & loads_a,
        int64_t attn_source_pos_a,
        const std::vector<pool::Load> & loads_b,
        int64_t attn_source_pos_b,
        bool is_prefill,
        int64_t current_pos,
        bool verify_dirty_before_overwrite,
        bool allow_fault_inject,
        const std::string & fault_mode,
        NowSecFn && now_sec_fn,
        double & dirty_audit_seconds_out,
        std::string & err,
        double * shelf_fetch_wait_seconds_out = nullptr,
        x15_copy::GpuBatchWriter * copy_writer = nullptr,
        PosSqueeze * pos_squeeze = nullptr
    ) {
        if (loads_a.empty() && loads_b.empty()) {
            dirty_audit_seconds_out = 0.0;
            if (shelf_fetch_wait_seconds_out) {
                *shelf_fetch_wait_seconds_out = 0.0;
            }
            return true;
        }
        if (!tensors.is_complete()) {
            err = "apply_pool_loads: KvTensorTable incomplete";
            return false;
        }
        const size_t k_pbytes = shelf.k_page_bytes();
        const size_t v_pbytes = shelf.v_page_bytes();
        const uint32_t page_toks = shelf.page_tokens();
        return apply_pool_loads_combined_impl(
            shelf, loads_a, attn_source_pos_a, loads_b, attn_source_pos_b,
            is_prefill, current_pos, verify_dirty_before_overwrite, allow_fault_inject, fault_mode,
            [&](uint32_t L, uint32_t s, const uint8_t * kp, const uint8_t * vp, std::string & werr) -> bool {
                return load_layer_kv_ptrs_to_fetch_slot(
                    tensors, L, kp, vp, k_pbytes, v_pbytes, page_toks, s, pool_pages, werr, copy_writer);
            },
            [&](uint32_t L, uint32_t s, std::string & verr) -> bool {
                return verify_one_slot_against_shelf(tensors, shelf, L, s, verr);
            },
            std::forward<NowSecFn>(now_sec_fn),
            dirty_audit_seconds_out, err, shelf_fetch_wait_seconds_out, copy_writer, pos_squeeze);
    }

    // Single-group convenience wrapper over `apply_pool_loads_combined`.
    template <typename NowSecFn>
    bool apply_pool_loads(
        KvTensorTable & tensors,
        const PoolShelf & shelf,
        const std::vector<pool::Load> & loads,
        bool is_prefill,
        int64_t current_pos,
        int64_t attn_source_pos,
        bool verify_dirty_before_overwrite,
        bool allow_fault_inject,
        const std::string & fault_mode,
        NowSecFn && now_sec_fn,
        double & dirty_audit_seconds_out,
        std::string & err,
        double * shelf_fetch_wait_seconds_out = nullptr,
        x15_copy::GpuBatchWriter * copy_writer = nullptr,
        PosSqueeze * pos_squeeze = nullptr
    ) {
        static const std::vector<pool::Load> kEmptyLoads;
        return apply_pool_loads_combined(
            tensors, shelf, loads, attn_source_pos, kEmptyLoads, /*attn_source_pos_b=*/-1,
            is_prefill, current_pos, verify_dirty_before_overwrite, allow_fault_inject, fault_mode,
            std::forward<NowSecFn>(now_sec_fn), dirty_audit_seconds_out, err,
            shelf_fetch_wait_seconds_out, copy_writer, pos_squeeze);
    }

    // Fallback fault injection if `--fault pool-wrong-page|pool-wrong-record|pool-future-q|shelf-ssd-corrupt`
    // was requested on a run where no matching live load occurred before the check point.
    // Caller MUST call `llama_synchronize(ctx)` before invoking.
    bool inject_fallback_fault_if_needed(
        KvTensorTable & tensors,
        const PoolShelf & shelf,
        const std::string & fault_mode,
        int64_t cur_pos,
        std::string & err,
        PosSqueeze * pos_squeeze = nullptr
    ) {
        if (fault_state.injected) {
            return true;
        }
        if (fault_mode == "shelf-ssd-corrupt") {
            if (!shelf.ssd_active() || shelf.stored_page_ids().empty()) {
                err = "--fault shelf-ssd-corrupt requested, but SSD tier is not active (no pages spilled to SSD)";
                return false;
            }
            // Select ONE SSD-only chunk (NOT currently in RAM LRU), tamper ONLY that chunk on disk,
            // and verify that `shelf.fetch` fails specifically with a checksum failure.
            for (uint32_t pid : shelf.stored_page_ids()) {
                for (uint32_t L = 0u; L < n_layers; L++) {
                    if (shelf.is_chunk_in_ram_cache(L, pid)) {
                        continue;
                    }
                    const uint64_t csum_before = shelf.stats().checksum_failures;
                    if (!shelf.corrupt_ssd_chunk_for_fault(L, pid, err)) {
                        return false;
                    }
                    const FetchReq req{L, pid, 0ull};
                    std::string ferr;
                    const bool ok = shelf.fetch(
                        &req, 1,
                        [](uint64_t, const uint8_t *, const uint8_t *) -> bool { return true; },
                        ferr,
                        /*count_in_stats=*/true,
                        /*cache_in_ram=*/false);
                    if (!ok) {
                        if (shelf.stats().checksum_failures > csum_before) {
                            fault_state.injected = true;
                            fault_state.layer = static_cast<int32_t>(L);
                            fault_state.slot = -1;
                            fault_state.page = static_cast<int32_t>(pid);
                            err = "SHELF_SSD_CORRUPT_CAUGHT: " + ferr;
                        } else {
                            err = "SHELF_SSD_CORRUPT_NON_CHECKSUM_FAIL: " + ferr;
                        }
                        return false;
                    }
                    err = "SHELF_SSD_CORRUPT_NOT_CAUGHT: corrupted SSD-only chunk (layer=" +
                          std::to_string(L) + ", page=" + std::to_string(pid) + ") returned ok";
                    return false;
                }
            }
            err = "SHELF_SSD_CORRUPT_NO_SSD_ONLY_CHUNK: all stored chunks are currently resident in RAM cache";
            return false;
        }
        if (fault_mode == "pool-future-q") {
            if (residency.empty() || cur_pos < 0) {
                err = "--fault pool-future-q requested but no pool slot / valid cur_pos is available";
                return false;
            }
            fault_state.injected = true;
            fault_state.layer = 0;
            fault_state.slot = 0;
            fault_state.page = residency[0];
            fault_state.alt_page = static_cast<int32_t>(cur_pos);
            last_attn_source_pos[0] = cur_pos;  // lag=0 future Q breach caught by verify_step_causality!
            return true;
        }
        if (fault_mode != "pool-wrong-page" && fault_mode != "pool-wrong-record") {
            return true;
        }
        for (uint32_t L = 0u; L < n_layers; L++) {
            for (uint32_t s = 0u; s < pool_pages; s++) {
                const size_t flat_idx =
                    static_cast<size_t>(L) * static_cast<size_t>(pool_pages) + static_cast<size_t>(s);
                const int32_t rp = residency[flat_idx];
                if (rp < 0) continue;
                const uint32_t pu = static_cast<uint32_t>(rp);
                if (pu >= max_pages || is_graduated[pu] == 0u || !shelf.has_page(pu)) continue;
                uint32_t alt_p = 0u;
                if (!choose_fault_neighbor_shelf_page(shelf, pu, alt_p, err)) {
                    return false;
                }
                fault_state.injected = true;
                fault_state.layer = static_cast<int32_t>(L);
                fault_state.slot = static_cast<int32_t>(s);
                fault_state.page = static_cast<int32_t>(pu);
                fault_state.alt_page = static_cast<int32_t>(alt_p);
                if (fault_mode == "pool-wrong-page") {
                    if (!load_layer_page_to_fetch_slot_pool(
                            tensors, shelf, L, alt_p, s, pool_pages, err,
                            pos_squeeze, /*record_applied_delta=*/false)) {
                        return false;
                    }
                } else {
                    residency[flat_idx] = static_cast<int32_t>(alt_p);
                }
                mark_slot_dirty(flat_idx);
                return true;
            }
        }
        err = "--fault " + fault_mode + " requested but no graduated resident pool slot is available";
        return false;
    }

    // Build deterministic slot list for one K/V spot-check round (`max_total_checks == 0` -> unlimited,
    // 0-bit identical to `--audit full`; `max_total_checks > 0` caps total checked slots using
    // uniform-stride dirty selection plus up to `random_spots` remaining slots).
    void plan_kv_spot_check_indices(
        uint64_t decode_idx,
        size_t random_spots,
        bool drain_dirty,
        size_t max_total_checks,
        std::vector<size_t> & out
    ) {
        const size_t total_slots = static_cast<size_t>(n_layers) * static_cast<size_t>(pool_pages);
        spot_eligible_scratch.clear();
        spot_dirty_valid_scratch.clear();
        spot_dirty_picked_scratch.clear();
        spot_sampled_scratch.clear();
        out.clear();
        if (spot_selected_scratch.size() != total_slots) {
            spot_selected_scratch.assign(total_slots, static_cast<uint8_t>(0));
        } else {
            std::fill(spot_selected_scratch.begin(), spot_selected_scratch.end(), static_cast<uint8_t>(0));
        }

        for (size_t idx = 0u; idx < total_slots; idx++) {
            const int32_t rp = residency[idx];
            if (rp < 0) continue;
            const uint32_t pu = static_cast<uint32_t>(rp);
            if (pu >= max_pages || is_graduated[pu] == 0u) continue;
            spot_eligible_scratch.push_back(idx);
        }

        if (drain_dirty) {
            for (size_t idx : dirty_slot_list) {
                if (idx >= total_slots || dirty_slot_flags[idx] == 0u || spot_selected_scratch[idx] != 0u) {
                    continue;
                }
                const int32_t rp = residency[idx];
                if (rp < 0) continue;
                const uint32_t pu = static_cast<uint32_t>(rp);
                if (pu >= max_pages || is_graduated[pu] == 0u) continue;
                spot_selected_scratch[idx] = 1u;
                spot_dirty_valid_scratch.push_back(idx);
            }
            if (max_total_checks > 0u && spot_dirty_valid_scratch.size() > max_total_checks) {
                select_uniform_stride_indices(
                    spot_dirty_valid_scratch, max_total_checks, spot_dirty_picked_scratch);
                for (size_t idx : spot_dirty_valid_scratch) {
                    spot_selected_scratch[idx] = 0u;
                }
                for (size_t idx : spot_dirty_picked_scratch) {
                    spot_selected_scratch[idx] = 1u;
                    out.push_back(idx);
                }
            } else {
                for (size_t idx : spot_dirty_valid_scratch) {
                    out.push_back(idx);
                }
            }
        }

        const bool want_random =
            (random_spots > 0u) && (max_total_checks == 0u || out.size() < max_total_checks);
        if (want_random) {
            const uint64_t seed = 0x583135504F4F4C33ULL ^ (decode_idx * 0x9E3779B97F4A7C15ULL);
            pool_detail::sample_distinct_indices(
                spot_eligible_scratch, random_spots, seed, spot_sampled_scratch);
            for (size_t idx : spot_sampled_scratch) {
                if (max_total_checks > 0u && out.size() >= max_total_checks) {
                    break;
                }
                if (spot_selected_scratch[idx] == 0u) {
                    spot_selected_scratch[idx] = 1u;
                    out.push_back(idx);
                }
            }
        }
    }

    // Random `random_spots` GPU-vs-Shelf full K/V check + optional dirty-slot drain (`drain_dirty`),
    // reusing member scratch buffers (zero per-round heap allocations) and verifying
    // `residency == planner.page_at` across all slots (Stage 3 Fix #6 & #9-2, Stage 5 batched fetch).
    // Caller MUST call `llama_synchronize(ctx)` BEFORE invoking!
    bool run_kv_spot_check_round(
        const KvTensorTable & tensors,
        const PoolShelf & shelf,
        uint64_t decode_idx,
        size_t random_spots,
        bool drain_dirty,
        std::string & err,
        size_t max_total_checks = 0u
    ) {
        if (!check_copy_writer_flushed(copy_writer_check_ptr, "SPOT_CHECK", err)) {
            return false;
        }
        if (!check_all_applied_deltas(err)) {
            return false;
        }
        plan_kv_spot_check_indices(
            decode_idx, random_spots, drain_dirty, max_total_checks, spot_to_check_scratch);

        if (!shelf.ssd_active()) {
            for (size_t idx : spot_to_check_scratch) {
                const uint32_t L = static_cast<uint32_t>(idx / static_cast<size_t>(pool_pages));
                const uint32_t s = static_cast<uint32_t>(idx % static_cast<size_t>(pool_pages));
                if (!verify_one_slot_against_shelf(tensors, shelf, L, s, err)) {
                    return false;
                }
            }
        } else {
            // SSD-tiered path: batch all spot-check slots into ONE `shelf.fetch(...)` call
            spot_fetch_reqs_scratch.clear();
            spot_fetch_meta_scratch.clear();
            spot_fetch_reqs_scratch.reserve(spot_to_check_scratch.size());
            spot_fetch_meta_scratch.reserve(spot_to_check_scratch.size());
            for (size_t idx : spot_to_check_scratch) {
                const uint32_t L = static_cast<uint32_t>(idx / static_cast<size_t>(pool_pages));
                const uint32_t s = static_cast<uint32_t>(idx % static_cast<size_t>(pool_pages));
                const int32_t rp = residency[idx];
                if (rp < 0) continue;
                const uint32_t pu = static_cast<uint32_t>(rp);
                if (pu >= max_pages || is_graduated[pu] == 0u) continue;
                if (!shelf.has_page(pu)) {
                    err = "POOL_KV_SPOT_CHECK_FAIL: graduated resident page=" + std::to_string(pu) +
                          " missing from shelf at layer=" + std::to_string(tensors.expected_layers[L]) +
                          " slot=" + std::to_string(s);
                    return false;
                }
                const size_t tag = spot_fetch_meta_scratch.size();
                spot_fetch_meta_scratch.push_back(SpotCheckMeta{L, s, pu, idx, /*checked=*/false});
                spot_fetch_reqs_scratch.push_back(FetchReq{L, pu, static_cast<uint64_t>(tag)});
            }

            if (!spot_fetch_reqs_scratch.empty()) {
                const size_t k_pbytes = shelf.k_page_bytes();
                const size_t v_pbytes = shelf.v_page_bytes();
                const size_t pt = static_cast<size_t>(shelf.page_tokens());
                rb_k_scratch.resize(k_pbytes);
                rb_v_scratch.resize(v_pbytes);
                size_t delivered = 0u;
                std::string sink_err;
                const bool ok = shelf.fetch_uncounted(
                    spot_fetch_reqs_scratch.data(),
                    static_cast<int>(spot_fetch_reqs_scratch.size()),
                    [&](uint64_t tag, const uint8_t * exp_k, const uint8_t * exp_v) -> bool {
                        if (tag >= spot_fetch_meta_scratch.size()) {
                            sink_err = "POOL_KV_SPOT_CHECK_FAIL: out-of-range fetch tag";
                            return false;
                        }
                        auto & m = spot_fetch_meta_scratch[static_cast<size_t>(tag)];
                        if (m.checked) {
                            sink_err = "POOL_KV_SPOT_CHECK_FAIL: duplicate fetch delivery";
                            return false;
                        }
                        const size_t tok0 = static_cast<size_t>(m.pool_slot) * pt;
                        const size_t k_off = tok0 * static_cast<size_t>(tensors.k_row_bytes);
                        const size_t v_off = tok0 * static_cast<size_t>(tensors.v_row_bytes);
                        ggml_backend_tensor_get(tensors.cache_k[m.layer_slot], rb_k_scratch.data(), k_off, k_pbytes);
                        ggml_backend_tensor_get(tensors.cache_v[m.layer_slot], rb_v_scratch.data(), v_off, v_pbytes);
                        const uint8_t * cmp_k = exp_k;
                        int64_t app_delta = 0LL;
                        if (pos_squeeze_check_ptr != nullptr && pos_squeeze_check_ptr->enabled) {
                            app_delta = pos_squeeze_check_ptr->get_applied_delta(m.layer_slot, m.pool_slot);
                            if (app_delta != 0LL) {
                                cmp_k = pos_squeeze_check_ptr->rotate_k_for_expected(exp_k, app_delta, rb_k_rot_scratch);
                            }
                        }
                        if (std::memcmp(rb_k_scratch.data(), cmp_k, k_pbytes) != 0) {
                            sink_err = "POOL_KV_SPOT_CHECK_MISMATCH: K mismatch at layer=" +
                                       std::to_string(tensors.expected_layers[m.layer_slot]) +
                                       " slot=" + std::to_string(m.pool_slot) +
                                       " recorded_page=" + std::to_string(m.page_id) +
                                       (app_delta != 0LL ? (" applied_delta=" + std::to_string(app_delta)) : std::string());
                            return false;
                        }
                        if (std::memcmp(rb_v_scratch.data(), exp_v, v_pbytes) != 0) {
                            sink_err = "POOL_KV_SPOT_CHECK_MISMATCH: V mismatch at layer=" +
                                       std::to_string(tensors.expected_layers[m.layer_slot]) +
                                       " slot=" + std::to_string(m.pool_slot) +
                                       " recorded_page=" + std::to_string(m.page_id);
                            return false;
                        }
                        m.checked = true;
                        dirty_slot_flags[m.flat_idx] = 0u;
                        kv_spot_checks_count++;
                        delivered++;
                        return true;
                    },
                    err,
                    /*cache_in_ram=*/false);
                if (!ok) {
                    if (!sink_err.empty()) err = sink_err;
                    return false;
                }
                if (delivered != spot_fetch_meta_scratch.size()) {
                    err = "POOL_KV_SPOT_CHECK_FAIL: incomplete batched shelf fetch (" +
                          std::to_string(delivered) + " != " +
                          std::to_string(spot_fetch_meta_scratch.size()) + ")";
                    return false;
                }
            }
        }
        compact_dirty_slot_list();

        if (!verify_residency_matches_planner(err)) {
            return false;
        }
        kv_spot_check_rounds++;
        return true;
    }

    // Verify real-timestamp causality invariants before decoding token at `cur_pos`:
    //   (a) No resident slot was inserted at a future position (`last_insert_pos <= cur_pos`),
    //       and no attention-sourced load used Q from `>= cur_pos` (`last_attn_source_pos < cur_pos`).
    //   (b) Every graduated resident far page `p` satisfies `(p + 1) * page_tokens <= cur_pos - W * page_tokens`.
    //   (c) When `text_idx != nullptr`, `text_idx->token_count() == expected_text_tokens`.
    // Increments `future_leak_count` before failing closed on any breach.
    bool verify_step_causality(
        int64_t cur_pos,
        uint32_t window_pages,
        uint32_t page_tokens,
        const tat_text_index::TextPageIndex * text_idx,
        size_t expected_text_tokens,
        std::string & err
    ) {
        const size_t total_slots = static_cast<size_t>(n_layers) * static_cast<size_t>(pool_pages);
        const int64_t max_far_tok =
            cur_pos - static_cast<int64_t>(window_pages) * static_cast<int64_t>(page_tokens);
        for (size_t idx = 0u; idx < total_slots; idx++) {
            if (last_insert_pos[idx] > cur_pos) {
                future_leak_count++;
                err = "POOL_CAUSALITY_BREACH: slot idx=" + std::to_string(idx) +
                      " inserted at future pos=" + std::to_string(last_insert_pos[idx]) +
                      " before decoding cur_pos=" + std::to_string(cur_pos);
                return false;
            }
            if (last_attn_source_pos[idx] >= cur_pos) {
                future_leak_count++;
                err = "POOL_CAUSALITY_BREACH: slot idx=" + std::to_string(idx) +
                      " used attention Q from pos=" + std::to_string(last_attn_source_pos[idx]) +
                      " >= cur_pos=" + std::to_string(cur_pos);
                return false;
            }
            const int32_t rp = residency[idx];
            if (rp >= 0) {
                const uint32_t pu = static_cast<uint32_t>(rp);
                if (pu < max_pages && is_graduated[pu] != 0u) {
                    const int64_t page_end_tok =
                        static_cast<int64_t>(pu + 1u) * static_cast<int64_t>(page_tokens);
                    if (page_end_tok > max_far_tok) {
                        future_leak_count++;
                        err = "POOL_CAUSALITY_BREACH: graduated page=" + std::to_string(pu) +
                              " (end_tok=" + std::to_string(page_end_tok) + ") exceeds cur_pos-W*64=" +
                              std::to_string(max_far_tok) + " (cur_pos=" + std::to_string(cur_pos) + ")";
                        return false;
                    }
                }
            }
        }
        if (text_idx != nullptr && text_idx->token_count() != expected_text_tokens) {
            future_leak_count++;
            err = "POOL_CAUSALITY_BREACH: text_idx token_count=" +
                  std::to_string(text_idx->token_count()) + " != expected_text_tokens=" +
                  std::to_string(expected_text_tokens) + " at cur_pos=" + std::to_string(cur_pos);
            return false;
        }
        causality_checks_count++;
        return true;
    }

    // Pack current `[n_layers][F]` residency into `uint16_t` row (empty -> `0xFFFF`).
    bool pack_residency_row_u16(std::vector<uint16_t> & row_out, std::string & err) const {
        const size_t total_slots = static_cast<size_t>(n_layers) * static_cast<size_t>(pool_pages);
        row_out.resize(total_slots);
        for (size_t i = 0; i < total_slots; i++) {
            const int32_t p = residency[i];
            if (p < 0) {
                row_out[i] = static_cast<uint16_t>(0xFFFFu);
            } else if (p >= 65535) {
                err = "pack_residency_row_u16: page_id=" + std::to_string(p) + " overflows uint16_t (<65535)";
                return false;
            } else {
                row_out[i] = static_cast<uint16_t>(p);
            }
        }
        return true;
    }

    // pack prefill single-layer `[F]` residency row (`read_residency.u16`) right before a
    // prefill batch, masking not-yet-written slots `>= filled_pool_slots` to `0xFFFF` and
    // verifying all layers are identical during prefill.
    bool pack_prefill_layer0_residency_u16(
        uint32_t filled_pool_slots,
        std::vector<uint16_t> & row_out,
        std::string & err
    ) const {
        row_out.resize(static_cast<size_t>(pool_pages));
        for (uint32_t s = 0u; s < pool_pages; s++) {
            const int32_t p0 = residency[static_cast<size_t>(s)];
            for (uint32_t L = 1u; L < n_layers; L++) {
                const int32_t pL = residency[static_cast<size_t>(L) * static_cast<size_t>(pool_pages) + static_cast<size_t>(s)];
                if (pL != p0) {
                    err = "pack_prefill_layer0_residency_u16: prefill residency diverged at layer=" +
                          std::to_string(L) + " slot=" + std::to_string(s);
                    return false;
                }
            }
            if (s >= filled_pool_slots || p0 < 0) {
                row_out[static_cast<size_t>(s)] = static_cast<uint16_t>(0xFFFFu);
            } else if (p0 >= 65535) {
                err = "pack_prefill_layer0_residency_u16: page_id=" + std::to_string(p0) + " overflows uint16_t";
                return false;
            } else {
                row_out[static_cast<size_t>(s)] = static_cast<uint16_t>(p0);
            }
        }
        return true;
    }
};

// Pure synthetic unit tests for Stage 3 (`pool_stage.hpp` + `pool_planner.hpp` + `fast_page_search.hpp`),
// invoked as Test 8/8 by `mini_engine --self-test`.
inline bool run_pool_stage_self_tests(std::string & err) {
    // 8A: CLI search mode parser & distinct random sampling
    {
        PoolSearchMode m = PoolSearchMode::kNone;
        if (!parse_pool_search_mode("none", m) || m != PoolSearchMode::kNone ||
            !parse_pool_search_mode("text", m) || m != PoolSearchMode::kText ||
            !parse_pool_search_mode("attn", m) || m != PoolSearchMode::kAttn ||
            !parse_pool_search_mode("text+attn", m) || m != PoolSearchMode::kTextAttn ||
            parse_pool_search_mode("bogus", m)) {
            err = "stage3 selftest 8A: parse_pool_search_mode failed";
            return false;
        }
        std::vector<size_t> cand(100u);
        for (size_t i = 0; i < 100u; i++) cand[i] = i;
        std::vector<size_t> s1, s2;
        pool_detail::sample_distinct_indices(cand, 32u, 0x12345ULL, s1);
        for (size_t i = 0; i < 100u; i++) cand[i] = i;
        pool_detail::sample_distinct_indices(cand, 32u, 0x12345ULL, s2);
        if (s1.size() != 32u || s1 != s2) {
            err = "stage3 selftest 8A: deterministic sampling mismatch";
            return false;
        }
        std::vector<uint8_t> seen(100u, 0u);
        for (size_t x : s1) {
            if (x >= 100u || seen[x] != 0u) {
                err = "stage3 selftest 8A: duplicate/out-of-range sample";
                return false;
            }
            seen[x] = 1u;
        }
    }

    // 8B: PoolPlanner (API) + PoolRuntimeState lifecycle:
    //     (i) P <= F+W => 0 loads; (ii) P > F+W with pinned {0,1,4,9}, per-layer divergence,
    //     and same-step eviction guard (fail-closed when all unpinned slots touched in same step).
    {
        // (i) Short doc: F=12, W=4, P=16 (<= F+W)
        PoolRuntimeState st_short;
        if (!st_short.init(4u, 12u, 16u, {}, err) ||
            !st_short.register_initial_pages(12u, err)) {
            err = "stage3 selftest 8B(i) init: " + err;
            return false;
        }
        for (uint32_t p = 0u; p < 12u; p++) {
            const bool pin = (p < 2u || p == 4u || p == 9u);
            if (!st_short.mark_page_graduated(p, pin, err)) {
                err = "stage3 selftest 8B(i) grad: " + err;
                return false;
            }
        }
        if (!st_short.planner.begin_step(1ull, err)) {
            err = "stage3 selftest 8B(i) begin_step: " + err;
            return false;
        }
        const int query_all[2] = {5, 3};
        std::vector<pool::Load> loads;
        if (!st_short.planner.insert_all(query_all, 2, false, loads, err) || !loads.empty()) {
            err = "stage3 selftest 8B(i): expected 0 loads when P <= F+W";
            return false;
        }

        // (ii) Evicting doc: F=6, W=4, P=16, pinned={0,1,4,9}, 2 unpinned slots
        PoolRuntimeState st;
        if (!st.init(4u, 6u, 16u, {}, err) ||
            !st.register_initial_pages(6u, err)) {
            err = "stage3 selftest 8B(ii) init: " + err;
            return false;
        }
        for (uint32_t p = 0u; p < 6u; p++) {
            if (!st.mark_page_graduated(p, p < 2u || p == 4u, err)) {
                err = "stage3 selftest 8B(ii) grad<F: " + err;
                return false;
            }
        }
        // Graduate pages 6..11 (pinning scaffold page 9)
        for (uint32_t p = 6u; p < 12u; p++) {
            const bool pin = (p == 9u);
            if (!st.mark_page_graduated(p, pin, err)) {
                err = "stage3 selftest 8B(ii) grad>=F: " + err;
                return false;
            }
            if (!st.planner.begin_step(++st.step_id, err)) {
                err = "stage3 selftest 8B(ii) begin_step: " + err;
                return false;
            }
            const int pi = static_cast<int>(p);
            loads.clear();
            if (!st.planner.insert_all(&pi, 1, pin, loads, err) || loads.size() != 4u) {
                err = "stage3 selftest 8B(ii) insert_all p=" + std::to_string(p) + ": " + err;
                return false;
            }
        }
        // Verify pinned pages {0,1,4,9} are STILL resident across ALL 4 layers!
        const int pinned_check[4] = {0, 1, 4, 9};
        for (int L = 0; L < 4; L++) {
            for (int pp : pinned_check) {
                if (st.planner.slot_of(L, pp) < 0) {
                    err = "stage3 selftest 8B(ii): pinned page=" + std::to_string(pp) +
                          " evicted at layer=" + std::to_string(L);
                    return false;
                }
            }
        }
        // Per-layer divergence: layer 0 loads {2, 3}, layer 1 loads {5, 6} (both fit in 2 unpinned slots)
        if (!st.planner.begin_step(++st.step_id, err)) {
            err = "stage3 selftest 8B(ii) begin_step diverge: " + err;
            return false;
        }
        const int l0_p[2] = {2, 3};
        const int l1_p[2] = {5, 6};
        loads.clear();
        if (!st.planner.insert_layer(0, l0_p, 2, loads, err)) {
            err = "stage3 selftest 8B(ii) insert_layer 0: " + err;
            return false;
        }
        loads.clear();
        if (!st.planner.insert_layer(1, l1_p, 2, loads, err)) {
            err = "stage3 selftest 8B(ii) insert_layer 1: " + err;
            return false;
        }
        if (st.planner.slot_of(0, 2) < 0 || st.planner.slot_of(0, 3) < 0 ||
            st.planner.slot_of(1, 5) < 0 || st.planner.slot_of(1, 6) < 0 ||
            st.planner.slot_of(0, 5) >= 0 || st.planner.slot_of(1, 2) >= 0) {
            err = "stage3 selftest 8B(ii): per-layer residency divergence check failed";
            return false;
        }
        // Same-step protection: all 2 unpinned slots on layer 0 were touched in this step;
        // inserting a 3rd page (7) in the SAME step MUST fail closed!
        const int l0_overflow = 7;
        std::string ov_err;
        loads.clear();
        if (st.planner.insert_layer(0, &l0_overflow, 1, loads, ov_err)) {
            err = "stage3 selftest 8B(ii): expected same-step overflow to fail closed";
            return false;
        }
        if (!st.planner.verify_invariants(err)) {
            err = "stage3 selftest 8B(ii) verify_invariants: " + err;
            return false;
        }
        // Causality check: pos 1024 OK (cur_far=12, W=4 -> max_far_tok=768), breach on lag=0 Q
        if (!st.verify_step_causality(1024, 4u, 64u, nullptr, 0u, err)) {
            err = "stage3 selftest 8B(ii) causality ok: " + err;
            return false;
        }
        st.last_attn_source_pos[0] = 1024;
        std::string cerr;
        if (st.verify_step_causality(1024, 4u, 64u, nullptr, 0u, cerr) || st.future_leak_count != 1ull) {
            err = "stage3 selftest 8B(ii): missed attn lag=0 causality breach or future_leak_count";
            return false;
        }
    }

    // 8C: Read-only pool mask verification (clean passes, 1-cell pool tamper & seq0 tamper fail closed)
    {
        KvSlotTracker tr;
        if (!tr.init(/*kv_size=*/1024u, /*reserved_fetch_slots=*/0u, err)) return false;
        // Fill 6 pool pages (0..383) + 4 recent pages (384..639) = 640 tokens
        for (int32_t off = 0; off < 640; off += 64) {
            std::vector<int32_t> pos(64);
            for (int32_t j = 0; j < 64; j++) pos[static_cast<size_t>(j)] = off + j;
            std::vector<int64_t> pred;
            if (!tr.predict_find_slot(64u, pred, err) ||
                !tr.verify_and_commit_batch(0, pos, pred, pred, err)) return false;
        }
        // Simulate 1-token continuation decode at pos = 640
        const std::vector<int32_t> bpos = {640};
        std::vector<int64_t> bpred;
        if (!tr.predict_find_slot(1u, bpred, err)) return false;

        const size_t n_kv = 768u;
        std::vector<uint16_t> mask(n_kv, kMaskFp16NegInf);
        for (size_t j = 0; j < 640u; j++) mask[j] = kMaskFp16PosZero;
        mask[static_cast<size_t>(bpred[0])] = kMaskFp16PosZero;

        if (!verify_pool_mask_readonly(mask.data(), n_kv, 1u, 6u, 64u, tr, bpos, bpred, err)) {
            err = "stage3 selftest 8C: clean mask failed: " + err;
            return false;
        }
        // Tamper 1 cell inside pool [0, 384) -> must fail closed!
        mask[128] = kMaskFp16NegInf;
        std::string terr;
        if (verify_pool_mask_readonly(mask.data(), n_kv, 1u, 6u, 64u, tr, bpos, bpred, terr)) {
            err = "stage3 selftest 8C: missed 1-cell tamper in pool zone";
            return false;
        }
        mask[128] = kMaskFp16PosZero;
        // Tamper 1 cell outside occupied cells -> must fail closed!
        mask[700] = kMaskFp16PosZero;
        if (verify_pool_mask_readonly(mask.data(), n_kv, 1u, 6u, 64u, tr, bpos, bpred, terr)) {
            err = "stage3 selftest 8C: missed 1-cell tamper in unoccupied zone";
            return false;
        }
    }

    // 8D: FastPageSearch integration (2 layers, 8 pages, pinned exclude mask, exact ranking & tie-break)
    {
        if (fps::FastPageSearch::cpu_supports_avx512_vnni()) {
            fps::Config fcfg;
            fcfg.n_layers = 2;
            fcfg.n_head = 24;
            fcfg.n_kv = 4;
            fcfg.dim = 256;
            fcfg.scale = 0.0625f;
            fcfg.max_pages = 16;
            fcfg.n_threads = 2;
            fps::FastPageSearch eng;
            if (!eng.init(fcfg, err)) {
                err = "stage3 selftest 8D FastPageSearch::init: " + err;
                return false;
            }
            // Add 8 pages: page 0,1 pinned (excluded); page 5 aligns strongly with Q on layer 0,
            // page 6 aligns strongly with Q on layer 1; pages 3 & 7 tied -> larger ID 7 wins!
            for (int p = 0; p < 8; p++) {
                std::vector<float> km0(4u * 256u, 0.0f);
                std::vector<float> km1(4u * 256u, 0.0f);
                const float val0 = (p == 5) ? 4.0f : ((p == 3 || p == 7) ? 2.0f : 0.0f);
                const float val1 = (p == 6) ? 4.0f : ((p == 2) ? 2.0f : 0.0f);
                for (int g = 0; g < 4; g++) {
                    km0[static_cast<size_t>(g) * 256u] = val0;
                    km1[static_cast<size_t>(g) * 256u] = val1;
                }
                int idx0 = -1, idx1 = -1;
                if (!eng.add_page(0, km0.data(), err, &idx0) || idx0 != p ||
                    !eng.add_page(1, km1.data(), err, &idx1) || idx1 != p) {
                    err = "stage3 selftest 8D add_page: " + err;
                    return false;
                }
            }
            std::vector<float> q_all(2u * 24u * 256u, 0.0f);
            for (int L = 0; L < 2; L++) {
                for (int h = 0; h < 24; h++) {
                    q_all[(static_cast<size_t>(L) * 24u + static_cast<size_t>(h)) * 256u] = 2.0f;
                }
            }
            const std::vector<uint8_t> ex = {1, 1, 0, 0, 0, 0, 0, 0};
            const uint8_t * ex_ptrs[2] = {ex.data(), ex.data()};
            int out_top[4] = {-1, -1, -1, -1};
            int out_cnt[2] = {0, 0};
            if (!eng.submit_f32_ptrs(q_all.data(), 2, ex_ptrs, err) ||
                !eng.wait(out_top, out_cnt, err)) {
                err = "stage3 selftest 8D search: " + err;
                return false;
            }
            if (out_cnt[0] != 2 || out_top[0] != 5 || out_top[1] != 7 ||
                out_cnt[1] != 2 || out_top[2] != 6 || out_top[3] != 2) {
                err = "stage3 selftest 8D top-2 ranking/tie-break mismatch";
                return false;
            }
        }
    }

    // 8E (Stage 3 Fix #8): Zero-allocation Q-capture span parsers & `classify_ask` fast-path
    {
        int32_t il = -1;
        if (!pool_detail::parse_exact_prefix_layer_id("Qcur-63", "Qcur-", il) || il != 63 ||
            !pool_detail::parse_qcur_derived_name("Qcur-3 (reshaped)", il) || il != 3 ||
            !pool_detail::parse_qcur_derived_name("Qcur-11 (cont)", il) || il != 11 ||
            !pool_detail::is_k_rot_tensor_name("ROCm0#attn_inp_k_rot#0") ||
            !pool_detail::is_k_rot_tensor_name("attn_rot_dev_0") ||
            pool_detail::is_k_rot_tensor_name("attn_inp_k_idxs")) {
            err = "stage3 selftest 8E: Q-capture tensor name parser mismatch";
            return false;
        }
        // Synthetic ggml_tensor structs verifying `classify_ask` fast-reject and Hadamard match
        PoolQCaptureState qc;
        if (!qc.configure(/*n_head=*/24, /*head_dim=*/256, /*expect_k_rot=*/true, {3, 7}, err)) {
            err = "stage3 selftest 8E qc.configure: " + err;
            return false;
        }
        qc.begin_decode(1u, /*batch_last_pos=*/1024);

        struct ggml_tensor t_other{};
        t_other.op = GGML_OP_ADD;
        std::memcpy(t_other.name, "ffn_out-3", sizeof("ffn_out-3"));
        std::string qerr;
        if (qc.classify_ask(&t_other, qerr) || !qerr.empty()) {
            err = "stage3 selftest 8E: non-Q node unexpectedly matched/errored";
            return false;
        }

        struct ggml_tensor t_qcur{};
        t_qcur.op = GGML_OP_ROPE;
        t_qcur.type = GGML_TYPE_F32;
        t_qcur.ne[0] = 256; t_qcur.ne[1] = 24; t_qcur.ne[2] = 1; t_qcur.ne[3] = 1;
        t_qcur.nb[0] = sizeof(float); t_qcur.nb[1] = 256u * sizeof(float);
        t_qcur.nb[2] = 24u * 256u * sizeof(float); t_qcur.nb[3] = t_qcur.nb[2];
        std::memcpy(t_qcur.name, "Qcur-3", sizeof("Qcur-3"));
        if (qc.classify_ask(&t_qcur, qerr) || !qerr.empty()) {
            err = "stage3 selftest 8E: rotated Qcur-3 should propagate without early capture";
            return false;
        }

        struct ggml_tensor t_rsh{};
        t_rsh.op = GGML_OP_RESHAPE;
        t_rsh.src[0] = &t_qcur;
        std::memcpy(t_rsh.name, "Qcur-3 (reshaped)", sizeof("Qcur-3 (reshaped)"));
        if (qc.classify_ask(&t_rsh, qerr) || !qerr.empty()) {
            err = "stage3 selftest 8E: Qcur-3 reshape propagation failed";
            return false;
        }

        struct ggml_tensor t_rot{};
        t_rot.type = GGML_TYPE_F32;
        t_rot.ne[0] = 256; t_rot.ne[1] = 256; t_rot.ne[2] = 1; t_rot.ne[3] = 1;
        std::memcpy(t_rot.name, "ROCm0#attn_inp_k_rot#0", sizeof("ROCm0#attn_inp_k_rot#0"));

        struct ggml_tensor t_mm{};
        t_mm.op = GGML_OP_MUL_MAT;
        t_mm.type = GGML_TYPE_F32;
        t_mm.src[0] = &t_rot;
        t_mm.src[1] = &t_rsh;
        t_mm.ne[0] = 256; t_mm.ne[1] = 1; t_mm.ne[2] = 24; t_mm.ne[3] = 1;
        t_mm.nb[0] = sizeof(float);
        t_mm.nb[1] = 256u * sizeof(float);
        t_mm.nb[2] = 256u * sizeof(float);
        t_mm.nb[3] = 24u * 256u * sizeof(float);
        std::memcpy(t_mm.name, "mul_mat_hadamard", sizeof("mul_mat_hadamard"));
        if (!qc.classify_ask(&t_mm, qerr) || !qerr.empty() || !qc.saw_hadamard_mm || qc.observed_rot_dim != 256u) {
            err = "stage3 selftest 8E: Hadamard MUL_MAT match failed: " + qerr;
            return false;
        }
    }

    // 8F (Stage 3 Fix #1): Pre-flight `--ctx` capacity formula `(F+W)*64 + max(chunk, cont, ask) <= ctx`
    {
        uint64_t req = 0ull;
        std::string cerr;
        // Failing CPU small case: F=6, W=4, chunk=256, ctx=768 -> 896 > 768
        if (validate_pool_ctx_capacity(6u, 4u, 64u, 256u, 256u, 0u, 768u, req, cerr) || req != 896ull) {
            err = "stage3 selftest 8F: failed to reject insufficient CPU ctx=768";
            return false;
        }
        // Exact passing CPU case: ctx=896
        if (!validate_pool_ctx_capacity(6u, 4u, 64u, 256u, 256u, 0u, 896u, req, err) || req != 896ull) {
            err = "stage3 selftest 8F: falsely rejected exact CPU ctx=896: " + err;
            return false;
        }
        // Failing 520K GPU case: F=1980, W=64, chunk=2048, probe=4096, ctx=131072
        if (validate_pool_ctx_capacity(1980u, 64u, 64u, 2048u, 4096u, 0u, 131072u, req, cerr) || req != 134912ull) {
            err = "stage3 selftest 8F: failed to reject overflowing 520K GPU F=1980";
            return false;
        }
        // Passing 520K GPU case: F=1920, W=64, chunk=2048, probe=4096, ctx=131072
        if (!validate_pool_ctx_capacity(1920u, 64u, 64u, 2048u, 4096u, 512u, 131072u, req, err) || req != 131072ull) {
            err = "stage3 selftest 8F: falsely rejected 520K GPU F=1920: " + err;
            return false;
        }
    }

    // 8G (Stage 3 Fix #2): Real timestamp causality audit (captured Q pos, graduated window bound,
    //    text_idx token count, and `--fault pool-future-q` caught with future_leak_count > 0)
    {
        PoolRuntimeState st;
        if (!st.init(2u, 6u, 16u, {}, err) || !st.register_initial_pages(6u, err)) {
            err = "stage3 selftest 8G init: " + err;
            return false;
        }
        // Graduate pages 0..11 (prefix=1024, W=4 -> cur_far=12)
        for (uint32_t p = 0u; p < 12u; p++) {
            if (!st.mark_page_graduated(p, p < 2u, err)) return false;
        }
        tat_text_index::TextPageIndex tidx(4u, 2u, 64u);
        tidx.set_freeze_far(true);
        std::vector<int32_t> pref(1024u, 7);
        tidx.append_batch(pref.data(), pref.size());
        tidx.advance_far_to(12u);
        tidx.append(42);  // row 0 at cur_pos=1024 -> token_count = 1025

        // Clean check at cur_pos=1024 with Q from pos 1023 (lag=1)
        st.last_insert_pos[0] = 1024;
        st.last_attn_source_pos[0] = 1023;
        if (!st.verify_step_causality(1024, 4u, 64u, &tidx, 1025u, err) || st.future_leak_count != 0ull) {
            err = "stage3 selftest 8G clean causality failed: " + err;
            return false;
        }
        // Text index 1-token-ahead leak MUST fail closed & increment future_leak_count
        tidx.append(99);  // token_count = 1026 != 1025
        std::string cerr;
        if (st.verify_step_causality(1024, 4u, 64u, &tidx, 1025u, cerr) || st.future_leak_count != 1ull) {
            err = "stage3 selftest 8G: missed text_idx 1-token-ahead leak";
            return false;
        }
        if (!tidx.truncate_tokens(1025u)) return false;
        // Graduated page inside recent window (page 12 has end_tok=832 > 1024-256=768) MUST fail closed
        st.is_graduated[12] = 1u;
        st.residency[0] = 12;
        if (st.verify_step_causality(1024, 4u, 64u, &tidx, 1025u, cerr) || st.future_leak_count != 2ull) {
            err = "stage3 selftest 8G: missed graduated page violating (p+1)*64 <= cur_pos-W*64";
            return false;
        }
        st.residency[0] = 0;
        st.is_graduated[12] = 0u;
        // Simulated `--fault pool-future-q` fallback MUST be caught & increment future_leak_count
        KvTensorTable dummy_tensors;
        const PoolShelf dummy_shelf;
        if (!st.inject_fallback_fault_if_needed(dummy_tensors, dummy_shelf, "pool-future-q", 1024, err) ||
            !st.fault_state.injected) {
            err = "stage3 selftest 8G: pool-future-q fallback inject failed: " + err;
            return false;
        }
        if (st.verify_step_causality(1024, 4u, 64u, &tidx, 1025u, cerr) || st.future_leak_count != 3ull) {
            err = "stage3 selftest 8G: pool-future-q was not caught by verify_step_causality";
            return false;
        }
    }

    // 8H (Stage 3 Fix #3): Short document (`prefix < F * 64`) live initial pool slot registration
    {
        // F=8, W=4, prefix=384 (6 pages) -> initial active_pool_slots=6, slots 6..7 empty
        PoolRuntimeState st;
        if (!st.init(2u, 8u, 16u, {}, err) || !st.register_initial_pages(6u, err)) {
            err = "stage3 selftest 8H init: " + err;
            return false;
        }
        if (st.active_pool_slots != 6u || st.residency[6] != -1 || st.planner.page_at(0, 6) != -1) {
            err = "stage3 selftest 8H: unexpected initial short-doc state";
            return false;
        }
        // Writing first cell of page 6 (`abs_pos = 384`) immediately registers slot 6 = page 6 (ungraduated)
        if (!st.register_live_initial_page_if_needed(384, 64u, err) ||
            st.active_pool_slots != 7u || st.residency[6] != 6 || st.residency[8u + 6u] != 6 ||
            st.planner.page_at(0, 6) != 6 || st.planner.page_at(1, 6) != 6 || st.is_graduated[6] != 0u) {
            err = "stage3 selftest 8H: live registration of page 6 failed: " + err;
            return false;
        }
        // Mid-page token (`abs_pos = 385`) is idempotent & mask_full_pool_slots stays 6 until pos=448
        if (!st.register_live_initial_page_if_needed(385, 64u, err) || st.active_pool_slots != 7u ||
            compute_mask_full_pool_slots(st.active_pool_slots, 385, 64u) != 6u ||
            compute_mask_full_pool_slots(st.active_pool_slots, 448, 64u) != 7u) {
            err = "stage3 selftest 8H: mid-page mask_full_pool_slots or idempotence mismatch";
            return false;
        }
        // Verify ungraduated slot 6 is protected by independent victim guard
        std::string verr;
        if (st.check_victim_slot_unprotected(0u, 6u, verr)) {
            err = "stage3 selftest 8H: ungraduated live slot 6 was not protected";
            return false;
        }
    }

    // 8I (Stage 3 Fix #4): Multi-layer mask pointer split re-check trigger
    {
        const int a = 1, b = 2;
        if (!pool_mask_ptr_needs_full_verify(false, nullptr, &a) ||
            pool_mask_ptr_needs_full_verify(true, &a, &a) ||
            !pool_mask_ptr_needs_full_verify(true, &a, &b)) {
            err = "stage3 selftest 8I: pool_mask_ptr_needs_full_verify logic mismatch";
            return false;
        }
    }

    // 8J (Stage 3 Fix #6): `--audit full|light` parser & cadence helpers
    {
        PoolAuditMode am = PoolAuditMode::kFull;
        if (!parse_pool_audit_mode("full", am) || am != PoolAuditMode::kFull ||
            !parse_pool_audit_mode("light", am) || am != PoolAuditMode::kLight ||
            parse_pool_audit_mode("fast", am)) {
            err = "stage3 selftest 8J: parse_pool_audit_mode failed";
            return false;
        }
        // Prefill light cadence: events 0, 1, 16, last=35 -> true; event 5 -> false
        if (!should_audit_prefill_evict_mask(PoolAuditMode::kLight, 0ull, 36ull) ||
            !should_audit_prefill_evict_mask(PoolAuditMode::kLight, 1ull, 36ull) ||
            should_audit_prefill_evict_mask(PoolAuditMode::kLight, 5ull, 36ull) ||
            !should_audit_prefill_evict_mask(PoolAuditMode::kLight, 16ull, 36ull) ||
            !should_audit_prefill_evict_mask(PoolAuditMode::kLight, 35ull, 36ull)) {
            err = "stage3 selftest 8J: light prefill mask cadence mismatch";
            return false;
        }
        // Live recurrent invariance light cadence
        if (!should_audit_recurrent_invariance(PoolAuditMode::kLight, false, 0ull, 0ull, false) ||
            should_audit_recurrent_invariance(PoolAuditMode::kLight, false, 3ull, 0ull, false) ||
            !should_audit_recurrent_invariance(PoolAuditMode::kLight, false, 16ull, 0ull, false) ||
            !should_audit_recurrent_invariance(PoolAuditMode::kLight, false, 19ull, 0ull, true)) {
            err = "stage3 selftest 8J: light live recurrent cadence mismatch";
            return false;
        }
        // Step K/V spot check light cadence (e5 fix): first 2 steps + every 16th step (32 random spots,
        // NO `< 256` full dirty drain); final full drain ONLY for `full` or `fault_injected`.
        bool run = false, drain = false;
        compute_step_kv_spot_audit(PoolAuditMode::kLight, 0ull, 0ull, false, false, run, drain);
        if (!run || drain) { err = "stage3 selftest 8J: light step 0 mismatch"; return false; }
        compute_step_kv_spot_audit(PoolAuditMode::kLight, 1ull, 1ull, false, false, run, drain);
        if (!run || drain) { err = "stage3 selftest 8J: light step 1 mismatch"; return false; }
        compute_step_kv_spot_audit(PoolAuditMode::kLight, 8ull, 8ull, false, false, run, drain);
        if (run || drain) { err = "stage3 selftest 8J: light step 8 must skip"; return false; }
        compute_step_kv_spot_audit(PoolAuditMode::kLight, 16ull, 16ull, false, false, run, drain);
        if (!run || drain) { err = "stage3 selftest 8J: light step 16 must sample 32 without dirty drain"; return false; }
        compute_step_kv_spot_audit(PoolAuditMode::kLight, 264ull, 264ull, false, false, run, drain);
        if (run) { err = "stage3 selftest 8J: light step 264 should skip"; return false; }
        compute_step_kv_spot_audit(PoolAuditMode::kLight, 272ull, 272ull, false, false, run, drain);
        if (!run || drain) { err = "stage3 selftest 8J: light step 272 must sample 32 without dirty drain"; return false; }
        compute_step_kv_spot_audit(PoolAuditMode::kLight, 300ull, 300ull, true, false, run, drain);
        if (run || drain) { err = "stage3 selftest 8J: light non-fault final row must not full-drain"; return false; }
        compute_step_kv_spot_audit(PoolAuditMode::kLight, 300ull, 300ull, true, true, run, drain);
        if (!run || !drain) { err = "stage3 selftest 8J: light final fault row must drain dirty"; return false; }
        // Full mode must remain 100% unchanged: steps 0, 1, %8==0, is_last all run with drain=true
        for (uint64_t s = 0ull; s <= 300ull; s++) {
            const bool is_last = (s == 300ull);
            compute_step_kv_spot_audit(PoolAuditMode::kFull, s, s, is_last, false, run, drain);
            const bool exp_run = (s < 2ull) || ((s % 8ull) == 0ull) || is_last;
            if (run != exp_run || !drain) {
                err = "stage3 selftest 8J: full mode cadence drifted at step=" + std::to_string(s);
                return false;
            }
        }
    }

    // 8K (Stage 3 Fix #9-2): Independent victim guard & planner/residency cross-check
    {
        PoolRuntimeState st;
        if (!st.init(2u, 4u, 8u, {}, err) || !st.register_initial_pages(4u, err)) return false;
        if (!st.mark_page_graduated(0u, /*pin=*/true, err) ||
            !st.mark_page_graduated(2u, /*pin=*/false, err)) return false;
        std::string verr;
        // Slot 0 (pinned) & slot 3 (ungraduated) MUST be rejected; slot 2 (graduated unpinned) allowed
        if (st.check_victim_slot_unprotected(0u, 0u, verr) ||
            st.check_victim_slot_unprotected(0u, 3u, verr) ||
            !st.check_victim_slot_unprotected(0u, 2u, err)) {
            err = "stage3 selftest 8K: independent victim protection check failed";
            return false;
        }
        if (!st.verify_residency_matches_planner(err)) {
            err = "stage3 selftest 8K: clean residency/planner check failed: " + err;
            return false;
        }
        st.residency[2] = 7;  // inject drift
        if (st.verify_residency_matches_planner(verr)) {
            err = "stage3 selftest 8K: missed residency vs PoolPlanner mismatch";
            return false;
        }
    }

    // 8L (Stage 3 Fix #9-3): `steady_start_row = 256` summary boundary
    {
        std::vector<uint16_t> loads(300u, static_cast<uint16_t>(10u));
        for (size_t i = 256u; i < 300u; i++) loads[i] = static_cast<uint16_t>(2u);
        const auto s256 = summarize_stage2_loads(loads, 256u);
        if (s256.count != 44u || s256.total != 88ull || s256.max_val != 2u) {
            err = "stage3 selftest 8L: steady_start_row=256 boundary mismatch";
            return false;
        }
    }

    // 8M (Stage 3 Fix #9-5): Remaining dirty-slot detection & compaction
    {
        PoolRuntimeState st;
        if (!st.init(2u, 4u, 8u, {}, err)) return false;
        if (st.has_dirty_slots()) {
            err = "stage3 selftest 8M: fresh state should have 0 dirty slots";
            return false;
        }
        st.mark_slot_dirty(5u);
        if (!st.has_dirty_slots()) {
            err = "stage3 selftest 8M: missed marked dirty slot";
            return false;
        }
        st.dirty_slot_flags[5u] = 0u;
        st.compact_dirty_slot_list();
        if (st.has_dirty_slots() || !st.dirty_slot_list.empty()) {
            err = "stage3 selftest 8M: dirty_slot_list did not compact to empty";
            return false;
        }
    }

    // 8N (Stage 3 Fix #9-7): Duplicate layer Q capture rejection within single decode
    {
        PoolQCaptureState qc;
        if (!qc.configure(24, 256, true, {3, 7}, err)) return false;
        qc.begin_decode(1u, /*batch_last_pos=*/1024);
        if (!qc.mark_layer_captured_checked(0u, 3, err) || qc.last_captured_pos != 1024) {
            err = "stage3 selftest 8N: first capture failed: " + err;
            return false;
        }
        std::string derr;
        if (qc.mark_layer_captured_checked(0u, 3, derr) ||
            derr.find("POOL_Q_DUP_LAYER") == std::string::npos) {
            err = "stage3 selftest 8N: accepted duplicate layer Q capture";
            return false;
        }
        if (!qc.mark_layer_captured_checked(1u, 7, err) || !qc.verify_all_layers_captured(err)) {
            err = "stage3 selftest 8N: valid 2-layer capture verification failed: " + err;
            return false;
        }
    }

    // 8O (Stage 3.5 `--read-fetch none|text`):
    //    (i) `none` mode parser & 0-bit identical untouched state;
    //    (ii) streaming batch-by-batch `TextPageIndex` with `advance_far_to` on graduation ==
    //         post-prefill bulk `TextPageIndex` (and 0 ungraduated pages ever returned during prefill);
    //    (iii) merge/dedup order + cap overflow drops oldest tokens' pages & last token's #1 is MRU;
    //    (iv) pinned pages are NEVER evicted during prefill text fetch.
    {
        // (i) Parser & `none` parity
        PoolReadFetchMode rfm = PoolReadFetchMode::kText;
        if (!parse_pool_read_fetch_mode("none", rfm) || rfm != PoolReadFetchMode::kNone ||
            !parse_pool_read_fetch_mode("text", rfm) || rfm != PoolReadFetchMode::kText ||
            parse_pool_read_fetch_mode("attn", rfm)) {
            err = "stage3 selftest 8O(i): parse_pool_read_fetch_mode failed";
            return false;
        }
        PoolRuntimeState st_none_a, st_none_b;
        if (!st_none_a.init(2u, 6u, 16u, {}, err) || !st_none_a.register_initial_pages(6u, err) ||
            !st_none_b.init(2u, 6u, 16u, {}, err) || !st_none_b.register_initial_pages(6u, err)) {
            return false;
        }
        std::vector<uint8_t> seen_tmp;
        std::vector<int> merged_empty;
        uint64_t uniq_e = 0ull, drop_e = 0ull;
        merge_read_fetch_batch_pages({}, 16u, 2u, seen_tmp, merged_empty, uniq_e, drop_e);
        if (!merged_empty.empty() || uniq_e != 0ull || drop_e != 0ull ||
            st_none_a.residency != st_none_b.residency || st_none_a.planner.total_loads() != 0ull) {
            err = "stage3 selftest 8O(i): none-mode parity mismatch";
            return false;
        }

        // (ii) Streaming prefill index vs post-prefill bulk index (prefix=1024, chunk=256, batch=128, W=4)
        const size_t PT = 64u;
        const size_t P0 = 1024u;
        std::vector<int32_t> doc(P0);
        for (size_t i = 0u; i < P0; i++) {
            doc[i] = static_cast<int32_t>((i * 1103515245u + 12345u) % 61u);
        }
        // Plant distinct markers on pages 2, 5, 8 and repeat them in later chunks
        doc[2u * PT + 5u] = 5001; doc[2u * PT + 6u] = 5002;
        doc[5u * PT + 5u] = 6001; doc[5u * PT + 6u] = 6002;
        doc[8u * PT + 5u] = 7001; doc[8u * PT + 6u] = 7002;
        doc[10u * PT + 3u] = 5001; doc[10u * PT + 4u] = 5002;
        doc[14u * PT + 3u] = 6001; doc[14u * PT + 4u] = 6002;

        tat_text_index::TextPageIndex idx_stream(4u, 2u, PT);
        idx_stream.set_freeze_far(true);
        tat_text_index::PageMask banned;
        banned.reserve(16u);
        banned.add(0u);
        banned.add(1u);
        banned.add(4u);

        uint32_t cur_far = 0u;
        for (size_t c0 = 0u; c0 < P0; c0 += 256u) {
            const size_t c1 = (std::min)(c0 + 256u, P0);
            for (size_t off = c0; off < c1; off += 128u) {
                const size_t n = (std::min)(static_cast<size_t>(128u), c1 - off);
                for (size_t j = 0u; j < n; j++) {
                    idx_stream.append(doc[off + j]);
                    const auto rk = idx_stream.rank(8u, 1, &banned, 7);
                    // Candidate pages MUST be strictly `< cur_far` (never ungraduated!) and not banned
                    for (uint32_t p : rk) {
                        if (p >= cur_far || p < 2u || p == 4u) {
                            err = "stage3 selftest 8O(ii): rank returned ungraduated or banned page=" +
                                  std::to_string(p) + " while cur_far=" + std::to_string(cur_far);
                            return false;
                        }
                    }
                }
            }
            const uint32_t next_far = (c1 > 4u * PT) ? static_cast<uint32_t>((c1 - 4u * PT) / PT) : 0u;
            if (next_far > cur_far) {
                idx_stream.advance_far_to(next_far);
                cur_far = next_far;
            }
        }
        tat_text_index::TextPageIndex idx_bulk(4u, 2u, PT);
        idx_bulk.set_freeze_far(true);
        idx_bulk.append_batch(doc.data(), doc.size());
        idx_bulk.advance_far_to(cur_far);
        if (idx_stream.token_count() != idx_bulk.token_count() ||
            idx_stream.far_hi() != idx_bulk.far_hi()) {
            err = "stage3 selftest 8O(ii): streaming vs bulk index size/far_hi mismatch";
            return false;
        }
        const std::vector<int32_t> follow_q = {5001, 5002, 6001, 6002, 7001, 7002};
        for (int32_t t : follow_q) {
            idx_stream.append(t);
            idx_bulk.append(t);
            const auto rs = idx_stream.rank_scored(8u, 1, &banned, 7);
            const auto rb = idx_bulk.rank_scored(8u, 1, &banned, 7);
            if (rs.size() != rb.size()) {
                err = "stage3 selftest 8O(ii): streaming vs bulk rank_scored size mismatch";
                return false;
            }
            for (size_t k = 0u; k < rs.size(); k++) {
                if (rs[k].page != rb[k].page || rs[k].score != rb[k].score || rs[k].match_len != rb[k].match_len) {
                    err = "stage3 selftest 8O(ii): streaming vs bulk rank_scored value mismatch";
                    return false;
                }
            }
        }

        // (iii) Merge dedup + cap overflow drops oldest tokens' pages & last token's #1 becomes MRU
        // tok0=[5, 2, 11], tok1=[7, 5], tok2=[9, 3]
        // forward worst-to-best: [11, 2, 5, 5, 7, 3, 9] -> dedup last: [11, 2, 5, 7, 3, 9]
        // cap=3 keeps last 3: [7, 3, 9] (drops oldest 3: 11, 2, 5) -> best-first for insert_all: [9, 3, 7]!
        const std::vector<std::vector<uint32_t>> per_tok = {
            {5u, 2u, 11u},
            {7u, 5u},
            {9u, 3u},
        };
        std::vector<int> best_first;
        uint64_t uniq_n = 0ull, drop_n = 0ull;
        merge_read_fetch_batch_pages(per_tok, 16u, /*cap=*/3u, seen_tmp, best_first, uniq_n, drop_n);
        if (uniq_n != 6ull || drop_n != 3ull || best_first != (std::vector<int>{9, 3, 7})) {
            err = "stage3 selftest 8O(iii): merge/dedup/drop order mismatch";
            return false;
        }
        // Verify MRU order in PoolPlanner: F=5, pinned={0,1} (3 unpinned slots); insert [9, 3, 7],
        // then next step insert 2 new pages {10, 12} -> 7 and 3 must evict first while 9 (last tok #1) survives!
        PoolRuntimeState st_mru;
        if (!st_mru.init(2u, 5u, 16u, {}, err) || !st_mru.register_initial_pages(5u, err)) return false;
        for (uint32_t p = 0u; p < 14u; p++) {
            if (!st_mru.mark_page_graduated(p, p < 2u, err)) return false;
        }
        std::vector<pool::Load> lds;
        if (!st_mru.planner.begin_step(++st_mru.step_id, err) ||
            !st_mru.planner.insert_all(best_first.data(), static_cast<int>(best_first.size()), false, lds, err)) {
            err = "stage3 selftest 8O(iii): insert_all merged batch failed: " + err;
            return false;
        }
        const int next2[2] = {12, 10};
        lds.clear();
        if (!st_mru.planner.begin_step(++st_mru.step_id, err) ||
            !st_mru.planner.insert_all(next2, 2, false, lds, err)) {
            err = "stage3 selftest 8O(iii): follow-up insert_all failed: " + err;
            return false;
        }
        if (st_mru.planner.slot_of(0, 9) < 0 ||
            st_mru.planner.slot_of(0, 7) >= 0 ||
            st_mru.planner.slot_of(0, 3) >= 0) {
            err = "stage3 selftest 8O(iii): last token top-1 page (9) was not MRU";
            return false;
        }

        // (iv) Pinned pages NEVER evicted when cap = (F - pinned) / 2
        // F=6, pinned={0,1,4,9} -> cap = (6-4)/2 = 1
        PoolRuntimeState st_pin;
        if (!st_pin.init(2u, 6u, 16u, {}, err) || !st_pin.register_initial_pages(6u, err)) return false;
        for (uint32_t p = 0u; p < 6u; p++) {
            if (!st_pin.mark_page_graduated(p, p < 2u || p == 4u, err)) return false;
        }
        for (uint32_t p = 6u; p < 12u; p++) {
            const bool pin = (p == 9u);
            if (!st_pin.mark_page_graduated(p, pin, err)) return false;
            lds.clear();
            const int pi = static_cast<int>(p);
            if (!st_pin.planner.begin_step(++st_pin.step_id, err) ||
                !st_pin.planner.insert_all(&pi, 1, pin, lds, err)) return false;
            for (const auto & ld : lds) {
                st_pin.residency[static_cast<size_t>(ld.layer) * 6u + static_cast<size_t>(ld.slot)] = ld.page;
            }
        }
        const size_t pin_cap = compute_read_fetch_batch_cap(6u, st_pin.pinned_pages_count);
        if (pin_cap != 1u) {
            err = "stage3 selftest 8O(iv): cap=(6-4)/2 != 1";
            return false;
        }
        const std::vector<std::vector<uint32_t>> cand_batches[2] = {
            {{2u, 3u}, {5u, 6u}},
            {{7u, 8u}, {10u, 11u}},
        };
        for (int b = 0; b < 2; b++) {
            merge_read_fetch_batch_pages(cand_batches[b], 16u, pin_cap, seen_tmp, best_first, uniq_n, drop_n);
            if (best_first.size() != 1u || drop_n != 3ull) {
                err = "stage3 selftest 8O(iv): cap=1 truncation mismatch";
                return false;
            }
            lds.clear();
            if (!st_pin.planner.begin_step(++st_pin.step_id, err) ||
                !st_pin.planner.insert_all(best_first.data(), static_cast<int>(best_first.size()), false, lds, err)) {
                err = "stage3 selftest 8O(iv): prefill read-fetch insert failed: " + err;
                return false;
            }
            for (const auto & ld : lds) {
                if (!st_pin.check_victim_slot_unprotected(
                        static_cast<uint32_t>(ld.layer), static_cast<uint32_t>(ld.slot), err)) {
                    err = "stage3 selftest 8O(iv): victim guard tripped: " + err;
                    return false;
                }
                st_pin.residency[static_cast<size_t>(ld.layer) * 6u + static_cast<size_t>(ld.slot)] = ld.page;
            }
        }
        const int pinned_ids[4] = {0, 1, 4, 9};
        for (int L = 0; L < 2; L++) {
            for (int pp : pinned_ids) {
                if (st_pin.planner.slot_of(L, pp) < 0) {
                    err = "stage3 selftest 8O(iv): pinned page=" + std::to_string(pp) + " was evicted!";
                    return false;
                }
            }
        }
        if (!st_pin.planner.verify_invariants(err) || !st_pin.verify_residency_matches_planner(err)) {
            err = "stage3 selftest 8O(iv): invariant check failed: " + err;
            return false;
        }
        // Also verify single-layer prefill residency packing masks unwritten slots to 0xFFFF
        std::vector<uint16_t> rrow;
        if (!st_pin.pack_prefill_layer0_residency_u16(/*filled=*/4u, rrow, err) ||
            rrow.size() != 6u || rrow[4] != 0xFFFFu || rrow[5] != 0xFFFFu) {
            err = "stage3 selftest 8O(iv): pack_prefill_layer0_residency_u16 failed: " + err;
            return false;
        }
    }

    // 8P (e5 `#1912` self-tests (i) & (iii)):
    //    (i) `--audit light` bounded readback counts:
    //        * post-prefill 32-spot check + clear_all_dirty_slots leaves 0 dirty;
    //        * probe: <= 32 readbacks ONLY on steps 0, 1, %16==0 (0 on others, no `<256` drain);
    //        * Stage 4 ask: first 2 & last question <= 512 (uniform stride when dirty > 512),
    //          every 16th question <= 32 random only, all other questions == 0;
    //        * batched-question mask audit in `light` ONLY on qi < 2, last, qi % 16 == 0.
    //    (iii) `--audit full` unlimited dirty drain + exact cadence 0-bit unchanged.
    {
        PoolRuntimeState st;
        // 16 layers x 100 pool slots = 1,600 slots (> 512 cap!)
        if (!st.init(16u, 100u, 200u, {}, err) || !st.register_initial_pages(100u, err)) return false;
        for (uint32_t p = 0u; p < 100u; p++) {
            if (!st.mark_page_graduated(p, p < 2u, err)) return false;
        }
        // Mark 1,280 slots dirty (simulating 80 preloaded/prefilled pages across 16 layers)
        auto mark_1280_dirty = [&]() {
            st.clear_all_dirty_slots();
            for (uint32_t L = 0u; L < 16u; L++) {
                for (uint32_t s = 10u; s < 90u; s++) {
                    st.mark_slot_dirty(static_cast<size_t>(L) * 100u + static_cast<size_t>(s));
                }
            }
        };

        // Prefill end (`light`): 32 random spots only, then clear dirty list to empty
        mark_1280_dirty();
        std::vector<size_t> picked;
        st.plan_kv_spot_check_indices(0ull, 32u, /*drain_dirty=*/false, /*max_total=*/32u, picked);
        if (picked.size() != 32u) {
            err = "stage3 selftest 8P: prefill light end check count != 32";
            return false;
        }
        st.clear_all_dirty_slots();
        if (st.has_dirty_slots() || !st.dirty_slot_list.empty()) {
            err = "stage3 selftest 8P: prefill light clear_all_dirty_slots failed";
            return false;
        }

        // Probe (`light`, 400 tokens, dirty slots present): every token <= 32, only steps 0, 1, %16==0 check
        mark_1280_dirty();
        for (uint64_t r = 0ull; r < 400ull; r++) {
            bool run_s = false, drain_s = false;
            compute_step_kv_spot_audit(PoolAuditMode::kLight, r, r, (r == 399ull), false, run_s, drain_s);
            size_t checked = 0u;
            if (run_s) {
                st.plan_kv_spot_check_indices(r, 32u, drain_s, 0u, picked);
                checked = picked.size();
            }
            const bool exp_check = (r < 2ull) || ((r % 16ull) == 0ull);
            if (run_s != exp_check || drain_s || checked > 32u || (exp_check && checked != 32u)) {
                err = "stage3 selftest 8P: probe light readback bound violated at row=" + std::to_string(r) +
                      " checked=" + std::to_string(checked);
                return false;
            }
        }

        // Stage 4 ask (`light`, 40 questions, each with 1,280 dirty slots)
        const size_t total_q = 40u;
        for (size_t qi = 0u; qi < total_q; qi++) {
            mark_1280_dirty();
            const auto plan = compute_ask_light_kv_audit_plan(qi, total_q, /*fault_injected=*/false);
            size_t checked = 0u;
            if (plan.run_end_check) {
                st.plan_kv_spot_check_indices(
                    static_cast<uint64_t>(qi), plan.random_spots, plan.drain_dirty,
                    plan.max_total_checks, picked);
                checked = picked.size();
            }
            if (qi < 2u || qi + 1u == total_q) {
                if (checked != kAskLightMaxDirtyChecksPerQuestion ||
                    picked.front() != st.dirty_slot_list.front() ||
                    picked.back() <= picked.front()) {
                    err = "stage3 selftest 8P: ask light first2/last cap=512 uniform stride failed at qi=" +
                          std::to_string(qi) + " checked=" + std::to_string(checked);
                    return false;
                }
            } else if ((qi % 16u) == 0u) {
                if (plan.drain_dirty || checked != 32u) {
                    err = "stage3 selftest 8P: ask light every-16th question check mismatch at qi=" +
                          std::to_string(qi);
                    return false;
                }
            } else {
                if (plan.run_end_check || checked != 0u) {
                    err = "stage3 selftest 8P: ask light intermediate question must have 0 K/V readbacks at qi=" +
                          std::to_string(qi);
                    return false;
                }
            }
            // Batched mask audit in `light` ONLY on qi < 2, last, qi % 16 == 0
            const bool mask_run = should_audit_ask_batch_mask(
                PoolAuditMode::kLight, qi, total_q, 0u, true, true);
            const bool exp_mask = (qi < 2u) || (qi + 1u == total_q) || ((qi % 16u) == 0u);
            if (mask_run != exp_mask) {
                err = "stage3 selftest 8P: ask light batch mask cadence mismatch at qi=" + std::to_string(qi);
                return false;
            }
            // Full mode batched mask audit unchanged (`true` for every question slice 0)
            if (!should_audit_ask_batch_mask(PoolAuditMode::kFull, qi, total_q, 0u, true, true)) {
                err = "stage3 selftest 8P: ask full batch mask must remain unchanged";
                return false;
            }
        }

        // Fault injected in `light` -> unlimited dirty drain covers ALL 1,280 dirty slots
        mark_1280_dirty();
        const auto fplan = compute_ask_light_kv_audit_plan(7u, total_q, /*fault_injected=*/true);
        st.plan_kv_spot_check_indices(7ull, fplan.random_spots, fplan.drain_dirty, fplan.max_total_checks, picked);
        if (!fplan.run_end_check || !fplan.drain_dirty || fplan.max_total_checks != 0u || picked.size() < 1280u) {
            err = "stage3 selftest 8P: fault mode must perform full dirty drain";
            return false;
        }

        // (iii) Full mode unlimited dirty drain + deterministic 32 random spots unchanged
        mark_1280_dirty();
        std::vector<size_t> full_a, full_b;
        st.plan_kv_spot_check_indices(5ull, 32u, /*drain_dirty=*/true, /*max_total=*/0u, full_a);
        st.plan_kv_spot_check_indices(5ull, 32u, /*drain_dirty=*/true, /*max_total=*/0u, full_b);
        if (full_a != full_b || full_a.size() < 1280u || full_a.size() > 1312u) {
            err = "stage3 selftest 8P(iii): full mode unlimited dirty+random check drifted";
            return false;
        }
    }

    // 8Q (Stage 5 / 2-tier RAM+SSD shelf integration self-tests; <= 64 MiB in temp dir,
    //     cleaned up unconditionally on exit):
    //    (i)  RAM-only `PoolShelf(ShelfRam)` vs SSD-tiered `PoolShelf(ShelfTiered)` 0-byte parity,
    //         `page_ptr == nullptr` once SSD active, out-of-order fetch completion invariance for
    //         simulated GPU pool slots + residency, and fail-closed on missing page;
    //    (ii) Ascending incremental shelf hash stream == `for_each_page_sorted_asc` (RAM & SSD);
    //    (iii)`--fault shelf-ssd-corrupt` on real SSD sector MUST fail XXH64 checksum;
    //    (iv) `summarize_step_wait_ms` (mean/p95/max) & SSD file removed after `close()`.
    {
        wchar_t tmp_root[MAX_PATH] = {};
        const DWORD tmp_len = ::GetTempPathW(MAX_PATH, tmp_root);
        if (tmp_len == 0u || tmp_len >= MAX_PATH) {
            err = "stage3 selftest 8Q: GetTempPathW failed";
            return false;
        }
        const std::wstring dir_w =
            std::wstring(tmp_root) + L"x15_e6_st_" +
            std::to_wstring(::GetCurrentProcessId()) + L"_" +
            std::to_wstring(::GetTickCount64());
        if (!::CreateDirectoryW(dir_w.c_str(), nullptr)) {
            err = "stage3 selftest 8Q: CreateDirectoryW failed";
            return false;
        }
        const std::wstring ssd_w = dir_w + TAT_WSEP L"test.shelf";
        const std::string ssd_utf8 = tat_shelf::detail::wide_to_utf8(ssd_w);
        struct TempDirGuard {
            std::wstring dir;
            std::wstring file;
            ~TempDirGuard() noexcept {
                ::DeleteFileW(file.c_str());
                ::RemoveDirectoryW(dir.c_str());
            }
        } tmp_guard{dir_w, ssd_w};

        // Tiny geometry: 4 layers x 64 tok x (36 + 36) B = 18,432 B/page; 20 pages = ~360 KiB << 64 MiB
        const uint32_t kNL = 4u, kPT = 64u, kKRB = 36u, kVRB = 36u;
        const size_t kNPages = 20u;
        ShelfRam s_ram;
        ShelfTiered s_ssd;
        if (!s_ram.init(kNL, kPT, kKRB, kVRB, kNPages, err)) {
            err = "stage3 selftest 8Q: ShelfRam::init failed: " + err;
            return false;
        }
        ShelfTieredConfig scfg;
        scfg.ram_limit_bytes = 4ull * static_cast<uint64_t>(s_ram.page_bytes());
        scfg.ssd_path = ssd_utf8;
        scfg.keep_ssd_file = false;
        scfg.max_write_bytes = 8ULL * 1024ULL * 1024ULL;
        scfg.ssd_capacity_pages = kNPages;
        if (!s_ssd.init(kNL, kPT, kKRB, kVRB, kNPages, scfg, err)) {
            err = "stage3 selftest 8Q: ShelfTiered::init failed: " + err;
            return false;
        }

        PoolShelf ps_ram, ps_ssd;
        ps_ram.bind_ram(s_ram);
        ps_ssd.bind_tiered(s_ssd, ssd_utf8);

        const size_t pbytes = ps_ram.page_bytes();
        const size_t kpb = ps_ram.k_page_bytes();
        const size_t vpb = ps_ram.v_page_bytes();
        std::vector<uint8_t> inc_stream;
        inc_stream.reserve(kNPages * pbytes);

        for (uint32_t pid = 0u; pid < static_cast<uint32_t>(kNPages); pid++) {
            std::vector<uint8_t> pg(pbytes);
            for (size_t i = 0u; i < pbytes; i++) {
                pg[i] = static_cast<uint8_t>((pid * 53u + i * 17u + 11u) & 0xFFu);
            }
            if (!ps_ram.store_page(pid, pg.data(), pg.size(), err) ||
                !ps_ssd.store_page(pid, pg.data(), pg.size(), err)) {
                err = "stage3 selftest 8Q: store_page(" + std::to_string(pid) + ") failed: " + err;
                return false;
            }
            inc_stream.insert(inc_stream.end(), pg.begin(), pg.end());
        }

        // (i) SSD active -> page_ptr == nullptr, verify_page_bytes & out-of-order fetch match RAM 0-bit
        if (!ps_ssd.ssd_active() || ps_ram.ssd_active() ||
            ps_ssd.page_ptr(0u) != nullptr || ps_ram.page_ptr(0u) == nullptr) {
            err = "stage3 selftest 8Q(i): ssd_active / page_ptr contract mismatch";
            return false;
        }
        // Check verify_page_bytes when page_ptr == nullptr
        {
            const uint8_t * gold0 = ps_ram.page_ptr(0u);
            if (!ps_ssd.verify_page_bytes(0u, gold0, pbytes, err)) {
                err = "stage3 selftest 8Q(i): SSD verify_page_bytes failed: " + err;
                return false;
            }
            std::vector<uint8_t> bad0(gold0, gold0 + pbytes);
            bad0[kpb + 5u] ^= 0x01u;
            std::string verr;
            if (ps_ssd.verify_page_bytes(0u, bad0.data(), bad0.size(), verr)) {
                err = "stage3 selftest 8Q(i): SSD verify_page_bytes missed 1-byte tamper";
                return false;
            }
        }
        // Simulate GPU pool buffer writes via `fetch` in RAM vs SSD (reversed/mixed order) -> 0-byte diff!
        const uint32_t kSimSlots = 8u;
        std::vector<uint8_t> gpu_ram(static_cast<size_t>(kNL) * kSimSlots * (kpb + vpb), 0u);
        std::vector<uint8_t> gpu_ssd(static_cast<size_t>(kNL) * kSimSlots * (kpb + vpb), 0u);
        std::vector<int32_t> res_ram(static_cast<size_t>(kNL) * kSimSlots, -1);
        std::vector<int32_t> res_ssd(static_cast<size_t>(kNL) * kSimSlots, -1);
        struct SimReq { uint32_t L; uint32_t s; uint32_t p; };
        const std::vector<SimReq> sim_plan = {
            {0u, 0u, 0u}, {1u, 0u, 0u}, {2u, 0u, 19u}, {3u, 0u, 19u},
            {0u, 1u, 1u}, {1u, 1u, 18u}, {2u, 1u, 2u}, {3u, 1u, 17u},
            {0u, 2u, 15u}, {1u, 2u, 3u}, {2u, 2u, 14u}, {3u, 2u, 4u},
        };
        std::vector<FetchReq> f_reqs;
        f_reqs.reserve(sim_plan.size());
        for (size_t i = 0u; i < sim_plan.size(); i++) {
            f_reqs.push_back(FetchReq{sim_plan[i].L, sim_plan[i].p, static_cast<uint64_t>(i)});
        }
        size_t deliv_ram = 0u, deliv_ssd = 0u;
        if (!ps_ram.fetch(f_reqs.data(), static_cast<int>(f_reqs.size()),
                [&](uint64_t tag, const uint8_t * k, const uint8_t * v) -> bool {
                    const auto & m = sim_plan[static_cast<size_t>(tag)];
                    const size_t off = (static_cast<size_t>(m.L) * kSimSlots + m.s) * (kpb + vpb);
                    std::memcpy(gpu_ram.data() + off, k, kpb);
                    std::memcpy(gpu_ram.data() + off + kpb, v, vpb);
                    deliv_ram++;
                    return true;
                }, err) ||
            !ps_ssd.fetch(f_reqs.data(), static_cast<int>(f_reqs.size()),
                [&](uint64_t tag, const uint8_t * k, const uint8_t * v) -> bool {
                    const auto & m = sim_plan[static_cast<size_t>(tag)];
                    const size_t off = (static_cast<size_t>(m.L) * kSimSlots + m.s) * (kpb + vpb);
                    std::memcpy(gpu_ssd.data() + off, k, kpb);
                    std::memcpy(gpu_ssd.data() + off + kpb, v, vpb);
                    deliv_ssd++;
                    return true;
                }, err)) {
            err = "stage3 selftest 8Q(i): fetch failed: " + err;
            return false;
        }
        if (deliv_ram != sim_plan.size() || deliv_ssd != sim_plan.size() || gpu_ram != gpu_ssd) {
            err = "stage3 selftest 8Q(i): RAM vs SSD fetched GPU buffer mismatch";
            return false;
        }
        // Commit residency in canonical plan order
        for (const auto & m : sim_plan) {
            res_ram[static_cast<size_t>(m.L) * kSimSlots + m.s] = static_cast<int32_t>(m.p);
            res_ssd[static_cast<size_t>(m.L) * kSimSlots + m.s] = static_cast<int32_t>(m.p);
        }
        if (res_ram != res_ssd || ps_ssd.stats().ssd_reads == 0ull || ps_ssd.stats().ssd_physical_bytes_written == 0ull) {
            err = "stage3 selftest 8Q(i): residency or SSD transfer stats mismatch";
            return false;
        }
        // Missing page in batch MUST fail closed without committing
        {
            const FetchReq bad_reqs[2] = {{0u, 0u, 0ull}, {0u, 999u, 1ull}};
            std::string berr;
            size_t bad_deliv = 0u;
            if (ps_ssd.fetch(bad_reqs, 2,
                    [&](uint64_t, const uint8_t *, const uint8_t *) -> bool { bad_deliv++; return true; },
                    berr) || bad_deliv != 0u) {
                err = "stage3 selftest 8Q(i): missing page fetch did not fail closed upfront";
                return false;
            }
        }

        // (ii) Ascending incremental stream == `for_each_page_sorted_asc` (RAM & SSD)
        std::vector<uint8_t> ram_sorted, ssd_sorted;
        ram_sorted.reserve(inc_stream.size());
        ssd_sorted.reserve(inc_stream.size());
        if (!ps_ram.for_each_page_sorted_asc(
                [&](uint32_t, const uint8_t * ptr, size_t len) -> bool {
                    ram_sorted.insert(ram_sorted.end(), ptr, ptr + len);
                    return true;
                }, err) ||
            !ps_ssd.for_each_page_sorted_asc(
                [&](uint32_t, const uint8_t * ptr, size_t len) -> bool {
                    ssd_sorted.insert(ssd_sorted.end(), ptr, ptr + len);
                    return true;
                }, err) ||
            ram_sorted != inc_stream || ssd_sorted != inc_stream) {
            err = "stage3 selftest 8Q(ii): incremental vs sorted-asc shelf stream mismatch";
            return false;
        }

        // (iii) `--fault shelf-ssd-corrupt` on SSD-only chunk MUST be caught by XXH64 checksum!
        // Page 1, layer 3 was evicted from the 4-page RAM cache during later stores & sorted reads.
        // Evict page 0/layer 0 explicitly by reading high pages 15..19 first so (0, 0) is SSD-only.
        {
            std::vector<FetchReq> ev_reqs;
            for (uint32_t p = 15u; p < 20u; p++) {
                for (uint32_t L = 0u; L < kNL; L++) {
                    ev_reqs.push_back(FetchReq{L, p, 0ull});
                }
            }
            if (!ps_ssd.fetch(ev_reqs.data(), static_cast<int>(ev_reqs.size()),
                    [](uint64_t, const uint8_t *, const uint8_t *) -> bool { return true; }, err)) {
                err = "stage3 selftest 8Q(iii): warm-evict fetch failed: " + err;
                return false;
            }
            if (!ps_ssd.corrupt_ssd_chunk_for_fault(0u, 0u, err)) {
                err = "stage3 selftest 8Q(iii): corrupt_ssd_chunk_for_fault failed: " + err;
                return false;
            }
            const FetchReq corrupt_req{0u, 0u, 0ull};
            std::string cerr;
            if (ps_ssd.fetch(&corrupt_req, 1,
                    [](uint64_t, const uint8_t *, const uint8_t *) -> bool { return true; }, cerr) ||
                ps_ssd.stats().checksum_failures == 0ull) {
                err = "stage3 selftest 8Q(iii): corrupted SSD chunk was NOT caught by checksum";
                return false;
            }
        }

        // (iv) `summarize_step_wait_ms` (both all-step and nonzero-only stats) & delete-on-close
        const auto ws = summarize_step_wait_ms({0.0, 0.0, 1.0, 2.0, 4.0});
        if (ws.count != 5u || std::fabs(ws.mean_ms - 1.4) > 1e-12 ||
            std::fabs(ws.p95_ms - 3.6) > 1e-12 || std::fabs(ws.max_ms - 4.0) > 1e-12 ||
            ws.nonzero_count != 3u || std::fabs(ws.nonzero_mean_ms - (7.0 / 3.0)) > 1e-12 ||
            std::fabs(ws.nonzero_p95_ms - 3.8) > 1e-12 || std::fabs(ws.nonzero_max_ms - 4.0) > 1e-12) {
            err = "stage3 selftest 8Q(iv): summarize_step_wait_ms all/nonzero mismatch";
            return false;
        }
        const auto ws_zero = summarize_step_wait_ms({0.0, 0.0});
        if (ws_zero.count != 2u || ws_zero.nonzero_count != 0u ||
            ws_zero.nonzero_mean_ms != 0.0 || ws_zero.nonzero_p95_ms != 0.0 || ws_zero.nonzero_max_ms != 0.0) {
            err = "stage3 selftest 8Q(iv): summarize_step_wait_ms all-zero mismatch";
            return false;
        }
        s_ssd.close();
        if (::GetFileAttributesW(ssd_w.c_str()) != INVALID_FILE_ATTRIBUTES) {
            err = "stage3 selftest 8Q(iv): SSD file remained on disk after close() with keep=0";
            return false;
        }
    }

    // 8R (self-tests (a)..(f); temp files << 64 MiB, auto-cleaned on exit):
    //    (a) keep=0 (`FILE_FLAG_DELETE_ON_CLOSE` + `FILE_SHARE_DELETE`) deletes file on close;
    //    (b) keep=1 preserves file on close with exact size;
    //    (c) audit reads (`verify_page_bytes`, `read_page`, `fetch_uncounted(..., cache_in_ram=false)`)
    //        leave RAM LRU contents/order AND all 17 `ShelfTieredStats` fields 100% unchanged;
    //    (d) 16-layer `write_page_all_layers` vs 1-layer `write_page` 0-bit parity (aligned + padded,
    //        readback + raw disk bytes) and `eager_open_ssd` vs lazy spill parity;
    //    (e) merged 1-call `apply_pool_loads_combined_impl(text+attn)` == 2-call 0-bit parity
    //        (GPU bytes, residency, timestamps, dirty list, counters) + fail-closed collision check;
    //    (f) `--fault shelf-ssd-corrupt` skips RAM-cached chunks, corrupts only SSD-only chunk,
    //        and never miscounts a non-checksum failure as `fault_state.injected`.
    {
        wchar_t tmp_root[MAX_PATH] = {};
        const DWORD tmp_len = ::GetTempPathW(MAX_PATH, tmp_root);
        if (tmp_len == 0u || tmp_len >= MAX_PATH) {
            err = "stage3 selftest 8R: GetTempPathW failed";
            return false;
        }
        const std::wstring dir_w =
            std::wstring(tmp_root) + L"x15_e6b_st_" +
            std::to_wstring(::GetCurrentProcessId()) + L"_" +
            std::to_wstring(::GetTickCount64());
        if (!::CreateDirectoryW(dir_w.c_str(), nullptr)) {
            err = "stage3 selftest 8R: CreateDirectoryW failed";
            return false;
        }
        struct MultiTempGuard {
            std::wstring dir;
            std::vector<std::wstring> files;
            void track(const std::wstring & f) { files.push_back(f); }
            ~MultiTempGuard() noexcept {
                for (const auto & f : files) {
                    ::DeleteFileW(f.c_str());
                }
                ::RemoveDirectoryW(dir.c_str());
            }
        } guard{dir_w, {}};

        auto read_raw_file_win32 = [](const std::wstring & path_w, std::vector<uint8_t> & out, std::string & rerr) -> bool {
            HANDLE fh = ::CreateFileW(
                path_w.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
            if (fh == INVALID_HANDLE_VALUE) {
                rerr = "CreateFileW failed for raw file compare, win32=" + std::to_string(::GetLastError());
                return false;
            }
            LARGE_INTEGER sz{};
            if (!::GetFileSizeEx(fh, &sz) || sz.QuadPart < 0) {
                ::CloseHandle(fh);
                rerr = "GetFileSizeEx failed";
                return false;
            }
            out.resize(static_cast<size_t>(sz.QuadPart));
            size_t off = 0u;
            while (off < out.size()) {
                const DWORD chunk = static_cast<DWORD>((std::min)(out.size() - off, static_cast<size_t>(1u << 20)));
                DWORD got = 0u;
                if (!::ReadFile(fh, out.data() + off, chunk, &got, nullptr) || got == 0u) {
                    ::CloseHandle(fh);
                    rerr = "ReadFile failed during raw file compare";
                    return false;
                }
                off += static_cast<size_t>(got);
            }
            ::CloseHandle(fh);
            return true;
        };

        auto stats_equal = [](const ShelfTieredStats & a, const ShelfTieredStats & b) -> bool {
            return a.fetch_calls == b.fetch_calls &&
                   a.fetch_requests == b.fetch_requests &&
                   a.ram_hits == b.ram_hits &&
                   a.coalesced_hits == b.coalesced_hits &&
                   a.ssd_reads == b.ssd_reads &&
                   a.ssd_chunks_written == b.ssd_chunks_written &&
                   a.ssd_logical_bytes_written == b.ssd_logical_bytes_written &&
                   a.ssd_physical_bytes_written == b.ssd_physical_bytes_written &&
                   a.ssd_logical_bytes_read == b.ssd_logical_bytes_read &&
                   a.ssd_physical_bytes_read == b.ssd_physical_bytes_read &&
                   a.ram_logical_bytes_read == b.ram_logical_bytes_read &&
                   a.ram_evictions == b.ram_evictions &&
                   a.checksum_verified == b.checksum_verified &&
                   a.checksum_retries == b.checksum_retries &&
                   a.checksum_failures == b.checksum_failures &&
                   a.fetch_seconds == b.fetch_seconds &&
                   a.ssd_read_seconds == b.ssd_read_seconds;
        };

        // 8R(a) & 8R(b): delete-on-close (`keep=0`, `FILE_SHARE_DELETE`) vs preserve (`keep=1`)
        {
            const std::wstring f_del = dir_w + TAT_WSEP L"del_on_close.shelf";
            const std::wstring f_keep = dir_w + TAT_WSEP L"keep_on_close.shelf";
            guard.track(f_del);
            guard.track(f_keep);

            const uint32_t kNL = 4u, kPT = 64u, kKRB = 36u, kVRB = 36u;
            const size_t kNPages = 4u;
            ShelfTiered st_del;
            ShelfTieredConfig cfg_del;
            cfg_del.ram_limit_bytes = 0ull;
            cfg_del.ssd_path = tat_shelf::detail::wide_to_utf8(f_del);
            cfg_del.keep_ssd_file = false;
            cfg_del.max_write_bytes = 4ULL * 1024ULL * 1024ULL;
            cfg_del.ssd_capacity_pages = kNPages;
            cfg_del.eager_open_ssd = true;
            if (!st_del.init(kNL, kPT, kKRB, kVRB, kNPages, cfg_del, err) || !st_del.ssd_active()) {
                err = "stage3 selftest 8R(a): eager init failed: " + err;
                return false;
            }
            if (::GetFileAttributesW(f_del.c_str()) == INVALID_FILE_ATTRIBUTES) {
                err = "stage3 selftest 8R(a): SSD file not created while open";
                return false;
            }
            // Verify concurrent shared open with FILE_SHARE_DELETE succeeds while open
            HANDLE probe_h = ::CreateFileW(
                f_del.c_str(), GENERIC_READ,
                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
            if (probe_h == INVALID_HANDLE_VALUE) {
                err = "stage3 selftest 8R(a): concurrent open with FILE_SHARE_DELETE failed, win32=" +
                      std::to_string(::GetLastError());
                return false;
            }
            ::CloseHandle(probe_h);
            st_del.close();
            if (::GetFileAttributesW(f_del.c_str()) != INVALID_FILE_ATTRIBUTES) {
                err = "stage3 selftest 8R(a): SSD file was NOT deleted on close() with keep=0";
                return false;
            }

            // (b) keep=1 preserves file on disk after close()
            ShelfTiered st_keep;
            ShelfTieredConfig cfg_keep = cfg_del;
            cfg_keep.ssd_path = tat_shelf::detail::wide_to_utf8(f_keep);
            cfg_keep.keep_ssd_file = true;
            if (!st_keep.init(kNL, kPT, kKRB, kVRB, kNPages, cfg_keep, err)) {
                err = "stage3 selftest 8R(b): keep=1 init failed: " + err;
                return false;
            }
            std::vector<uint8_t> pg(st_keep.page_bytes(), static_cast<uint8_t>(0x5Au));
            if (!st_keep.store_page(0u, pg.data(), pg.size(), err)) {
                err = "stage3 selftest 8R(b): store_page failed: " + err;
                return false;
            }
            const uint64_t exp_file_sz =
                static_cast<uint64_t>(tat_shelf::kHeaderBytes) +
                static_cast<uint64_t>(kNPages) * st_keep.physical_page_bytes();
            st_keep.close();
            if (::GetFileAttributesW(f_keep.c_str()) == INVALID_FILE_ATTRIBUTES) {
                err = "stage3 selftest 8R(b): SSD file was deleted despite keep=1";
                return false;
            }
            std::vector<uint8_t> raw_keep;
            if (!read_raw_file_win32(f_keep, raw_keep, err) || raw_keep.size() != static_cast<size_t>(exp_file_sz)) {
                err = "stage3 selftest 8R(b): kept SSD file size mismatch: " + err;
                return false;
            }
        }

        // 8R(c): Audit invariance — RAM LRU contents/order AND all 17 stats identical before & after audit
        {
            const std::wstring f_aud = dir_w + TAT_WSEP L"audit_inv.shelf";
            guard.track(f_aud);
            const std::string f_aud_u8 = tat_shelf::detail::wide_to_utf8(f_aud);
            const uint32_t kNL = 4u, kPT = 64u, kKRB = 36u, kVRB = 36u;
            const size_t kNPages = 20u;

            ShelfTiered st_aud;
            ShelfTieredConfig cfg_aud;
            cfg_aud.ram_limit_bytes = 4ull * static_cast<uint64_t>(kNL) * static_cast<uint64_t>(kPT) * (kKRB + kVRB);
            cfg_aud.ssd_path = f_aud_u8;
            cfg_aud.keep_ssd_file = false;
            cfg_aud.max_write_bytes = 8ULL * 1024ULL * 1024ULL;
            cfg_aud.ssd_capacity_pages = kNPages;
            cfg_aud.eager_open_ssd = true;
            if (!st_aud.init(kNL, kPT, kKRB, kVRB, kNPages, cfg_aud, err)) {
                err = "stage3 selftest 8R(c): init failed: " + err;
                return false;
            }
            PoolShelf ps_aud;
            ps_aud.bind_tiered(st_aud, f_aud_u8);

            const size_t pb = ps_aud.page_bytes();
            std::vector<std::vector<uint8_t>> gold_pages(kNPages, std::vector<uint8_t>(pb));
            for (uint32_t pid = 0u; pid < static_cast<uint32_t>(kNPages); pid++) {
                for (size_t i = 0u; i < pb; i++) {
                    gold_pages[pid][i] = static_cast<uint8_t>((pid * 71u + i * 13u + 5u) & 0xFFu);
                }
                if (!ps_aud.store_page(pid, gold_pages[pid].data(), pb, err)) {
                    err = "stage3 selftest 8R(c): store_page failed: " + err;
                    return false;
                }
            }
            // One public fetch on mixed pages to establish known non-zero stats & MRU order
            const FetchReq warm_reqs[4] = {
                {0u, 19u, 0ull}, {1u, 18u, 1ull}, {2u, 3u, 2ull}, {3u, 17u, 3ull}
            };
            if (!ps_aud.fetch(warm_reqs, 4,
                    [](uint64_t, const uint8_t *, const uint8_t *) -> bool { return true; }, err)) {
                err = "stage3 selftest 8R(c): warm fetch failed: " + err;
                return false;
            }

            const auto keys_before = ps_aud.ram_cache_keys_mru();
            const ShelfTieredStats stats_before = ps_aud.stats();
            if (keys_before.size() != 16u || stats_before.fetch_calls != 1ull || stats_before.ssd_reads == 0ull) {
                err = "stage3 selftest 8R(c): unexpected baseline RAM cache or stats";
                return false;
            }
            // Verify page 0 is SSD-only and (0, 19) is RAM-cached
            if (ps_aud.is_chunk_in_ram_cache(0u, 0u) || !ps_aud.is_chunk_in_ram_cache(0u, 19u)) {
                err = "stage3 selftest 8R(c): unexpected RAM cache membership before audit";
                return false;
            }

            // Run audit reads across BOTH SSD-only (0, 1) and RAM-cached (19, 17) chunks
            if (!ps_aud.verify_page_bytes(0u, gold_pages[0].data(), pb, err) ||
                !ps_aud.verify_page_bytes(19u, gold_pages[19].data(), pb, err)) {
                err = "stage3 selftest 8R(c): verify_page_bytes failed: " + err;
                return false;
            }
            std::vector<uint8_t> rb_tmp(pb);
            if (!ps_aud.read_page(1u, rb_tmp.data(), pb, err) || rb_tmp != gold_pages[1]) {
                err = "stage3 selftest 8R(c): read_page failed or bytes mismatch: " + err;
                return false;
            }
            const FetchReq audit_reqs[4] = {
                {0u, 0u, 0ull}, {1u, 1u, 1ull}, {3u, 17u, 2ull}, {0u, 19u, 3ull}
            };
            size_t aud_deliv = 0u;
            if (!ps_aud.fetch_uncounted(audit_reqs, 4,
                    [&](uint64_t, const uint8_t *, const uint8_t *) -> bool { aud_deliv++; return true; },
                    err, /*cache_in_ram=*/false) || aud_deliv != 4u) {
                err = "stage3 selftest 8R(c): fetch_uncounted failed: " + err;
                return false;
            }

            const auto keys_after = ps_aud.ram_cache_keys_mru();
            const ShelfTieredStats stats_after = ps_aud.stats();
            if (keys_after != keys_before) {
                err = "stage3 selftest 8R(c): audit mutated RAM LRU cache contents or MRU->LRU order";
                return false;
            }
            if (!stats_equal(stats_before, stats_after)) {
                err = "stage3 selftest 8R(c): audit mutated ShelfTieredStats";
                return false;
            }
        }

        // 8R(d): 16-layer `write_page_all_layers` vs 1-layer `write_page` 0-bit parity
        //        (both aligned 4096 B and padded 4608 B chunks) + `eager_open_ssd` vs lazy parity
        {
            const uint32_t chunk_cases[2] = {4096u, 4608u};
            const uint32_t page_counts[2] = {6u, 3u};
            for (int ci = 0; ci < 2; ci++) {
                const uint32_t kL16 = 16u;
                const uint32_t cbytes = chunk_cases[ci];
                const uint32_t np = page_counts[ci];
                const std::wstring f_all = dir_w + TAT_WSEP L"w16_all_" + std::to_wstring(ci) + L".shelf";
                const std::wstring f_one = dir_w + TAT_WSEP L"w16_one_" + std::to_wstring(ci) + L".shelf";
                guard.track(f_all);
                guard.track(f_one);

                tat_shelf::ShelfConfig sc_all;
                sc_all.file_path = f_all;
                sc_all.num_layers = kL16;
                sc_all.num_pages_per_layer = np;
                sc_all.chunk_bytes = cbytes;
                sc_all.max_inflight = 4u;
                sc_all.ram_limit_bytes = 0ull;  // force SSD read + XXH64 on every chunk
                sc_all.delete_on_close = false;
                tat_shelf::ShelfConfig sc_one = sc_all;
                sc_one.file_path = f_one;

                tat_shelf::PageShelf sh_all, sh_one;
                if (!sh_all.open(sc_all).ok() || !sh_one.open(sc_one).ok()) {
                    err = "stage3 selftest 8R(d): PageShelf::open failed for case " + std::to_string(ci);
                    return false;
                }

                const size_t full_pbytes = static_cast<size_t>(kL16) * static_cast<size_t>(cbytes);
                std::vector<tat_shelf::PageKey> all_keys;
                all_keys.reserve(static_cast<size_t>(np) * kL16);
                for (uint32_t pid = 0u; pid < np; pid++) {
                    std::vector<uint8_t> pg(full_pbytes);
                    for (size_t i = 0u; i < full_pbytes; i++) {
                        pg[i] = static_cast<uint8_t>((pid * 97u + i * 29u + static_cast<size_t>(ci) * 7u + 3u) & 0xFFu);
                    }
                    if (!sh_all.write_page_all_layers(pid, pg.data(), pg.size(), false).ok()) {
                        err = "stage3 selftest 8R(d): write_page_all_layers failed";
                        return false;
                    }
                    for (uint32_t L = 0u; L < kL16; L++) {
                        if (!sh_one.write_page(L, pid, pg.data() + static_cast<size_t>(L) * cbytes, cbytes, false).ok()) {
                            err = "stage3 selftest 8R(d): write_page failed";
                            return false;
                        }
                        all_keys.push_back(tat_shelf::PageKey{L, pid});
                    }
                }

                std::vector<tat_shelf::ReadItem> items_all, items_one;
                if (!sh_all.read_batch_wait(all_keys, items_all).ok() ||
                    !sh_one.read_batch_wait(all_keys, items_one).ok() ||
                    items_all.size() != all_keys.size() || items_one.size() != all_keys.size()) {
                    err = "stage3 selftest 8R(d): read_batch_wait failed for case " + std::to_string(ci);
                    return false;
                }
                for (size_t k = 0u; k < all_keys.size(); k++) {
                    if (!items_all[k].data || !items_one[k].data || *items_all[k].data != *items_one[k].data) {
                        err = "stage3 selftest 8R(d): 16-layer write_all vs 1-layer readback mismatch at idx=" +
                              std::to_string(k);
                        return false;
                    }
                }
                const auto sa = sh_all.stats();
                const auto so = sh_one.stats();
                if (sa.writes != so.writes || sa.logical_bytes_written != so.logical_bytes_written ||
                    sa.physical_bytes_written != so.physical_bytes_written ||
                    sa.checksum_verified != so.checksum_verified) {
                    err = "stage3 selftest 8R(d): write_all vs write_page stats mismatch";
                    return false;
                }
                sh_all.close();
                sh_one.close();

                // Raw on-disk file bytes MUST also be 0-bit identical
                std::vector<uint8_t> raw_all, raw_one;
                if (!read_raw_file_win32(f_all, raw_all, err) ||
                    !read_raw_file_win32(f_one, raw_one, err) ||
                    raw_all != raw_one) {
                    err = "stage3 selftest 8R(d): raw on-disk file bytes differ between write_all and write_page";
                    return false;
                }
            }

            // Also verify `ShelfTiered` with `eager_open_ssd=true` vs `eager_open_ssd=false`
            const std::wstring f_eag = dir_w + TAT_WSEP L"eager.shelf";
            const std::wstring f_laz = dir_w + TAT_WSEP L"lazy.shelf";
            guard.track(f_eag);
            guard.track(f_laz);
            const uint32_t kNL = 4u, kPT = 64u, kKRB = 36u, kVRB = 36u;
            const size_t kNPages = 8u;
            const uint64_t lim2 = 2ull * static_cast<uint64_t>(kNL) * kPT * (kKRB + kVRB);
            ShelfTiered st_eag, st_laz;
            ShelfTieredConfig ceag;
            ceag.ram_limit_bytes = lim2;
            ceag.ssd_path = tat_shelf::detail::wide_to_utf8(f_eag);
            ceag.keep_ssd_file = false;
            ceag.max_write_bytes = 4ULL * 1024ULL * 1024ULL;
            ceag.ssd_capacity_pages = kNPages;
            ceag.eager_open_ssd = true;
            ShelfTieredConfig claz = ceag;
            claz.ssd_path = tat_shelf::detail::wide_to_utf8(f_laz);
            claz.eager_open_ssd = false;
            if (!st_eag.init(kNL, kPT, kKRB, kVRB, kNPages, ceag, err) || !st_eag.ssd_active() ||
                !st_laz.init(kNL, kPT, kKRB, kVRB, kNPages, claz, err) || st_laz.ssd_active()) {
                err = "stage3 selftest 8R(d): eager/lazy init state mismatch: " + err;
                return false;
            }
            for (uint32_t pid = 0u; pid < static_cast<uint32_t>(kNPages); pid++) {
                std::vector<uint8_t> pg(st_eag.page_bytes());
                for (size_t i = 0u; i < pg.size(); i++) pg[i] = static_cast<uint8_t>((pid * 41u + i * 7u) & 0xFFu);
                if (!st_eag.store_page(pid, pg.data(), pg.size(), err) ||
                    !st_laz.store_page(pid, pg.data(), pg.size(), err)) {
                    err = "stage3 selftest 8R(d): eager/lazy store_page failed: " + err;
                    return false;
                }
            }
            if (!st_laz.ssd_active() || st_eag.stored_bytes() != st_laz.stored_bytes()) {
                err = "stage3 selftest 8R(d): eager/lazy post-store state mismatch";
                return false;
            }
            for (uint32_t pid = 0u; pid < static_cast<uint32_t>(kNPages); pid++) {
                std::vector<uint8_t> a(st_eag.page_bytes()), b(st_laz.page_bytes());
                if (!st_eag.read_page(pid, a.data(), a.size(), err) ||
                    !st_laz.read_page(pid, b.data(), b.size(), err) || a != b) {
                    err = "stage3 selftest 8R(d): eager vs lazy readback mismatch at page=" + std::to_string(pid);
                    return false;
                }
            }
        }

        // 8R(e): Merged 1-call `text+attn` fetch == 2-call 0-bit parity + fail-closed collision check
        {
            const std::wstring f_cmb = dir_w + TAT_WSEP L"combined.shelf";
            guard.track(f_cmb);
            const std::string f_cmb_u8 = tat_shelf::detail::wide_to_utf8(f_cmb);
            const uint32_t kNL = 4u, kF = 10u, kPT = 64u, kKRB = 36u, kVRB = 36u;
            const size_t kNPages = 20u;

            ShelfTiered st_cmb;
            ShelfTieredConfig ccmb;
            ccmb.ram_limit_bytes = 4ull * static_cast<uint64_t>(kNL) * kPT * (kKRB + kVRB);
            ccmb.ssd_path = f_cmb_u8;
            ccmb.keep_ssd_file = false;
            ccmb.max_write_bytes = 8ULL * 1024ULL * 1024ULL;
            ccmb.ssd_capacity_pages = kNPages;
            ccmb.eager_open_ssd = true;
            if (!st_cmb.init(kNL, kPT, kKRB, kVRB, kNPages, ccmb, err)) {
                err = "stage3 selftest 8R(e): shelf init failed: " + err;
                return false;
            }
            PoolShelf ps_cmb;
            ps_cmb.bind_tiered(st_cmb, f_cmb_u8);
            const size_t pb = ps_cmb.page_bytes();
            const size_t kpb = ps_cmb.k_page_bytes();
            const size_t vpb = ps_cmb.v_page_bytes();
            for (uint32_t pid = 0u; pid < static_cast<uint32_t>(kNPages); pid++) {
                std::vector<uint8_t> pg(pb);
                for (size_t i = 0u; i < pb; i++) pg[i] = static_cast<uint8_t>((pid * 31u + i * 19u + 9u) & 0xFFu);
                if (!ps_cmb.store_page(pid, pg.data(), pb, err)) {
                    err = "stage3 selftest 8R(e): store_page failed: " + err;
                    return false;
                }
            }

            PoolRuntimeState rt1, rt2;
            if (!rt1.init(kNL, kF, static_cast<uint32_t>(kNPages), {}, err) ||
                !rt2.init(kNL, kF, static_cast<uint32_t>(kNPages), {}, err) ||
                !rt1.register_initial_pages(kF, err) || !rt2.register_initial_pages(kF, err)) {
                err = "stage3 selftest 8R(e): PoolRuntimeState init failed: " + err;
                return false;
            }
            for (uint32_t p = 0u; p < static_cast<uint32_t>(kNPages); p++) {
                const bool pin = (p < 2u);
                if (!rt1.mark_page_graduated(p, pin, err) || !rt2.mark_page_graduated(p, pin, err)) {
                    err = "stage3 selftest 8R(e): mark_page_graduated failed: " + err;
                    return false;
                }
            }

            // Produce non-empty text_loads + attn_loads in the same step
            std::vector<pool::Load> t1, a1, t2, a2, tmp;
            const int text_ids[2] = {12, 13};
            if (!rt1.planner.begin_step(++rt1.step_id, err) || !rt2.planner.begin_step(++rt2.step_id, err) ||
                !rt1.planner.insert_all(text_ids, 2, false, t1, err) ||
                !rt2.planner.insert_all(text_ids, 2, false, t2, err)) {
                err = "stage3 selftest 8R(e): text insert_all failed: " + err;
                return false;
            }
            for (uint32_t L = 0u; L < kNL; L++) {
                const int ap = static_cast<int>(14u + L);
                tmp.clear();
                if (!rt1.planner.insert_layer(static_cast<int>(L), &ap, 1, tmp, err)) {
                    err = "stage3 selftest 8R(e): rt1 attn insert_layer failed: " + err;
                    return false;
                }
                a1.insert(a1.end(), tmp.begin(), tmp.end());
                tmp.clear();
                if (!rt2.planner.insert_layer(static_cast<int>(L), &ap, 1, tmp, err)) {
                    err = "stage3 selftest 8R(e): rt2 attn insert_layer failed: " + err;
                    return false;
                }
                a2.insert(a2.end(), tmp.begin(), tmp.end());
            }
            if (t1.empty() || a1.empty() || t1.size() != t2.size() || a1.size() != a2.size()) {
                err = "stage3 selftest 8R(e): expected non-empty matching text_loads & attn_loads";
                return false;
            }

            std::vector<uint8_t> gpu1(static_cast<size_t>(kNL) * kF * (kpb + vpb), 0u);
            std::vector<uint8_t> gpu2(static_cast<size_t>(kNL) * kF * (kpb + vpb), 0u);
            auto noop_dirty = [](uint32_t, uint32_t, std::string &) -> bool { return true; };
            auto zero_now = []() -> double { return 0.0; };
            double dau = 0.0, w1 = 0.0, w2a = 0.0, w2b = 0.0;

            const uint64_t fc_before_1 = ps_cmb.stats().fetch_calls;
            if (!rt1.apply_pool_loads_combined_impl(
                    ps_cmb, t1, -1, a1, 777, /*is_prefill=*/false, /*cur_pos=*/800,
                    /*verify_dirty=*/false, /*allow_fault=*/false, "",
                    [&](uint32_t L, uint32_t s, const uint8_t * kp, const uint8_t * vp, std::string &) -> bool {
                        const size_t off = (static_cast<size_t>(L) * kF + s) * (kpb + vpb);
                        std::memcpy(gpu1.data() + off, kp, kpb);
                        std::memcpy(gpu1.data() + off + kpb, vp, vpb);
                        return true;
                    },
                    noop_dirty, zero_now, dau, err, &w1)) {
                err = "stage3 selftest 8R(e): 1-call combined apply failed: " + err;
                return false;
            }
            const uint64_t fc_after_1 = ps_cmb.stats().fetch_calls;

            static const std::vector<pool::Load> kNoLoads;
            if (!rt2.apply_pool_loads_combined_impl(
                    ps_cmb, t2, -1, kNoLoads, -1, /*is_prefill=*/false, /*cur_pos=*/800,
                    /*verify_dirty=*/false, /*allow_fault=*/false, "",
                    [&](uint32_t L, uint32_t s, const uint8_t * kp, const uint8_t * vp, std::string &) -> bool {
                        const size_t off = (static_cast<size_t>(L) * kF + s) * (kpb + vpb);
                        std::memcpy(gpu2.data() + off, kp, kpb);
                        std::memcpy(gpu2.data() + off + kpb, vp, vpb);
                        return true;
                    },
                    noop_dirty, zero_now, dau, err, &w2a) ||
                !rt2.apply_pool_loads_combined_impl(
                    ps_cmb, a2, 777, kNoLoads, -1, /*is_prefill=*/false, /*cur_pos=*/800,
                    /*verify_dirty=*/false, /*allow_fault=*/false, "",
                    [&](uint32_t L, uint32_t s, const uint8_t * kp, const uint8_t * vp, std::string &) -> bool {
                        const size_t off = (static_cast<size_t>(L) * kF + s) * (kpb + vpb);
                        std::memcpy(gpu2.data() + off, kp, kpb);
                        std::memcpy(gpu2.data() + off + kpb, vp, vpb);
                        return true;
                    },
                    noop_dirty, zero_now, dau, err, &w2b)) {
                err = "stage3 selftest 8R(e): 2-call apply failed: " + err;
                return false;
            }
            const uint64_t fc_after_2 = ps_cmb.stats().fetch_calls;

            if (fc_after_1 - fc_before_1 != 1ull || fc_after_2 - fc_after_1 != 2ull) {
                err = "stage3 selftest 8R(e): expected 1 fetch_call for merged vs 2 for split";
                return false;
            }
            if (gpu1 != gpu2 || rt1.residency != rt2.residency ||
                rt1.last_insert_pos != rt2.last_insert_pos ||
                rt1.last_attn_source_pos != rt2.last_attn_source_pos ||
                rt1.dirty_slot_flags != rt2.dirty_slot_flags ||
                rt1.dirty_slot_list != rt2.dirty_slot_list ||
                rt1.layer_loads_total != rt2.layer_loads_total ||
                rt1.probe_loads_total != rt2.probe_loads_total ||
                rt1.pool_load_bytes != rt2.pool_load_bytes) {
                err = "stage3 selftest 8R(e): merged 1-call state differs from 2-call state";
                return false;
            }

            // Same-step `(layer, slot)` collision MUST fail closed (never silently split!)
            const std::vector<pool::Load> coll_a = {t1[0]};
            const std::vector<pool::Load> coll_b = {t1[0]};
            const auto res_snap = rt1.residency;
            size_t gpu_writes_on_coll = 0u;
            std::string coll_err;
            const bool coll_ok = rt1.apply_pool_loads_combined_impl(
                ps_cmb, coll_a, -1, coll_b, 777, /*is_prefill=*/false, /*cur_pos=*/801,
                /*verify_dirty=*/false, /*allow_fault=*/false, "",
                [&](uint32_t, uint32_t, const uint8_t *, const uint8_t *, std::string &) -> bool {
                    gpu_writes_on_coll++;
                    return true;
                },
                noop_dirty, zero_now, dau, coll_err);
            if (coll_ok || gpu_writes_on_coll != 0u || rt1.residency != res_snap ||
                coll_err.find("duplicate destination slot") == std::string::npos) {
                err = "stage3 selftest 8R(e): same-step (layer,slot) collision did not fail closed";
                return false;
            }
        }

        // 8R(f): `--fault shelf-ssd-corrupt` skips RAM-cached chunks, corrupts ONLY SSD-only chunk,
        //        and never miscounts a non-checksum failure as `fault_state.injected`.
        {
            const std::wstring f_flt = dir_w + TAT_WSEP L"fault_ssd.shelf";
            guard.track(f_flt);
            const std::string f_flt_u8 = tat_shelf::detail::wide_to_utf8(f_flt);
            const uint32_t kNL = 4u, kF = 10u, kPT = 64u, kKRB = 36u, kVRB = 36u;
            const size_t kNPages = 20u;

            ShelfTiered st_flt;
            ShelfTieredConfig cflt;
            cflt.ram_limit_bytes = 4ull * static_cast<uint64_t>(kNL) * kPT * (kKRB + kVRB);
            cflt.ssd_path = f_flt_u8;
            cflt.keep_ssd_file = false;
            cflt.max_write_bytes = 8ULL * 1024ULL * 1024ULL;
            cflt.ssd_capacity_pages = kNPages;
            cflt.eager_open_ssd = true;
            if (!st_flt.init(kNL, kPT, kKRB, kVRB, kNPages, cflt, err)) {
                err = "stage3 selftest 8R(f): shelf init failed: " + err;
                return false;
            }
            PoolShelf ps_flt;
            ps_flt.bind_tiered(st_flt, f_flt_u8);
            const size_t pb = ps_flt.page_bytes();
            for (uint32_t pid = 0u; pid < static_cast<uint32_t>(kNPages); pid++) {
                std::vector<uint8_t> pg(pb);
                for (size_t i = 0u; i < pb; i++) pg[i] = static_cast<uint8_t>((pid * 59u + i * 23u + 1u) & 0xFFu);
                if (!ps_flt.store_page(pid, pg.data(), pb, err)) {
                    err = "stage3 selftest 8R(f): store_page failed: " + err;
                    return false;
                }
            }
            // Pages 16..19 are in RAM LRU; pages 0..15 are SSD-only.
            if (!ps_flt.is_chunk_in_ram_cache(0u, 19u) ||
                ps_flt.is_chunk_in_ram_cache(1u, 10u) ||
                ps_flt.is_chunk_in_ram_cache(2u, 11u)) {
                err = "stage3 selftest 8R(f): unexpected initial RAM LRU residency";
                return false;
            }

            auto make_rt = [&](PoolRuntimeState & rt) -> bool {
                if (!rt.init(kNL, kF, static_cast<uint32_t>(kNPages), {}, err) ||
                    !rt.register_initial_pages(kF, err)) return false;
                for (uint32_t p = 0u; p < static_cast<uint32_t>(kNPages); p++) {
                    if (!rt.mark_page_graduated(p, p < 2u, err)) return false;
                }
                return true;
            };
            auto noop_gpu = [](uint32_t, uint32_t, const uint8_t *, const uint8_t *, std::string &) -> bool { return true; };
            auto noop_dirty = [](uint32_t, uint32_t, std::string &) -> bool { return true; };
            auto zero_now = []() -> double { return 0.0; };
            static const std::vector<pool::Load> kEmptyL;
            double dau = 0.0;

            // (f1) RAM-only batch: MUST NOT tamper disk and MUST leave `fault_state.injected == false`
            {
                PoolRuntimeState rt_f1;
                if (!make_rt(rt_f1)) return false;
                std::vector<pool::Load> lds;
                const int p19 = 19;
                if (!rt_f1.planner.begin_step(++rt_f1.step_id, err) ||
                    !rt_f1.planner.insert_layer(0, &p19, 1, lds, err) || lds.size() != 1u) {
                    err = "stage3 selftest 8R(f1): planner setup failed: " + err;
                    return false;
                }
                if (!rt_f1.apply_pool_loads_combined_impl(
                        ps_flt, lds, -1, kEmptyL, -1, false, 100, false,
                        /*allow_fault=*/true, "shelf-ssd-corrupt",
                        noop_gpu, noop_dirty, zero_now, dau, err) ||
                    rt_f1.fault_state.injected || ps_flt.stats().checksum_failures != 0ull) {
                    err = "stage3 selftest 8R(f1): RAM-only batch unexpectedly corrupted or tripped fault";
                    return false;
                }
            }

            // (f2) Mixed [RAM (0,19), SSD-only (1,10)]: MUST skip (0,19), corrupt ONLY (1,10),
            //      catch XXH64 checksum failure, and set `fault_state.injected == true` with page=10!
            {
                PoolRuntimeState rt_f2;
                if (!make_rt(rt_f2)) return false;
                std::vector<pool::Load> lds_a, lds_b;
                const int p19 = 19, p10 = 10;
                if (!rt_f2.planner.begin_step(++rt_f2.step_id, err) ||
                    !rt_f2.planner.insert_layer(0, &p19, 1, lds_a, err) ||
                    !rt_f2.planner.insert_layer(1, &p10, 1, lds_b, err)) {
                    err = "stage3 selftest 8R(f2): planner setup failed: " + err;
                    return false;
                }
                const uint64_t cf_before = ps_flt.stats().checksum_failures;
                std::string f2_err;
                const bool f2_ok = rt_f2.apply_pool_loads_combined_impl(
                    ps_flt, lds_a, -1, lds_b, 99, false, 100, false,
                    /*allow_fault=*/true, "shelf-ssd-corrupt",
                    noop_gpu, noop_dirty, zero_now, dau, f2_err);
                if (f2_ok || !rt_f2.fault_state.injected ||
                    rt_f2.fault_state.layer != 1 || rt_f2.fault_state.page != 10 ||
                    ps_flt.stats().checksum_failures != cf_before + 1ull) {
                    err = "stage3 selftest 8R(f2): failed to skip RAM chunk or catch SSD-only corruption";
                    return false;
                }
            }

            // (f3) Non-checksum failure (sink returns false with empty werr on RAM hit BEFORE SSD completes):
            //      `checksum_failures` does NOT increment -> MUST fail closed with `fault_state.injected == false`!
            {
                PoolRuntimeState rt_f3;
                if (!make_rt(rt_f3)) return false;
                std::vector<pool::Load> lds_a, lds_b;
                const int p19 = 19, p11 = 11;
                if (!rt_f3.planner.begin_step(++rt_f3.step_id, err) ||
                    !rt_f3.planner.insert_layer(0, &p19, 1, lds_a, err) ||
                    !rt_f3.planner.insert_layer(2, &p11, 1, lds_b, err)) {
                    err = "stage3 selftest 8R(f3): planner setup failed: " + err;
                    return false;
                }
                const uint64_t cf_before = ps_flt.stats().checksum_failures;
                std::string f3_err;
                const bool f3_ok = rt_f3.apply_pool_loads_combined_impl(
                    ps_flt, lds_a, -1, lds_b, 99, false, 100, false,
                    /*allow_fault=*/true, "shelf-ssd-corrupt",
                    [](uint32_t, uint32_t, const uint8_t *, const uint8_t *, std::string &) -> bool {
                        return false;  // non-checksum abort with empty sink_err
                    },
                    noop_dirty, zero_now, dau, f3_err);
                if (f3_ok || rt_f3.fault_state.injected || ps_flt.stats().checksum_failures != cf_before) {
                    err = "stage3 selftest 8R(f3): non-checksum failure was wrongly counted as fault_state.injected";
                    return false;
                }
            }

            // Confirm (0, 19) on disk was NEVER corrupted by (f1)/(f2)/(f3):
            // evict page 19 from RAM LRU by fetching pages 12..15, then read (0, 19) from SSD!
            {
                std::vector<FetchReq> ev;
                for (uint32_t p = 12u; p < 16u; p++) {
                    for (uint32_t L = 0u; L < kNL; L++) {
                        ev.push_back(FetchReq{L, p, 0ull});
                    }
                }
                if (!ps_flt.fetch(ev.data(), static_cast<int>(ev.size()),
                        [](uint64_t, const uint8_t *, const uint8_t *) -> bool { return true; }, err)) {
                    err = "stage3 selftest 8R(f): eviction fetch failed: " + err;
                    return false;
                }
                if (ps_flt.is_chunk_in_ram_cache(0u, 19u)) {
                    err = "stage3 selftest 8R(f): expected (0,19) evicted from RAM LRU";
                    return false;
                }
                const FetchReq chk19{0u, 19u, 0ull};
                if (!ps_flt.fetch_uncounted(&chk19, 1,
                        [](uint64_t, const uint8_t *, const uint8_t *) -> bool { return true; },
                        err, /*cache_in_ram=*/false)) {
                    err = "stage3 selftest 8R(f): RAM-cached page (0,19) was wrongly corrupted on disk: " + err;
                    return false;
                }
            }
        }

        // 8R(g) (e6c `#1942`): If `sink` throws a C++ exception mid-batch, `BatchCancelGuard`
        //        cancels the active IOCP batch immediately so the SAME shelf can immediately serve
        //        a subsequent `fetch(...)` with 0-bit exact payload bytes (and `create_new_only`
        //        open failure on a pre-existing `keep=1` file never deletes that file).
        {
            const std::wstring f_exc = dir_w + TAT_WSEP L"sink_exc.shelf";
            guard.track(f_exc);
            const std::string f_exc_u8 = tat_shelf::detail::wide_to_utf8(f_exc);
            const uint32_t kNL = 4u, kPT = 64u, kKRB = 36u, kVRB = 36u;
            const size_t kNPages = 12u;

            ShelfTiered st_exc;
            ShelfTieredConfig cexc;
            cexc.ram_limit_bytes = 2ull * static_cast<uint64_t>(kNL) * kPT * (kKRB + kVRB);  // 8 chunks in RAM
            cexc.ssd_path = f_exc_u8;
            cexc.keep_ssd_file = false;
            cexc.max_write_bytes = 4ULL * 1024ULL * 1024ULL;
            cexc.ssd_capacity_pages = kNPages;
            cexc.eager_open_ssd = true;
            if (!st_exc.init(kNL, kPT, kKRB, kVRB, kNPages, cexc, err)) {
                err = "stage3 selftest 8R(g): shelf init failed: " + err;
                return false;
            }
            PoolShelf ps_exc;
            ps_exc.bind_tiered(st_exc, f_exc_u8);
            const size_t pb = ps_exc.page_bytes();
            const size_t kpb = ps_exc.k_page_bytes();
            const size_t vpb = ps_exc.v_page_bytes();
            std::vector<std::vector<uint8_t>> gold(kNPages, std::vector<uint8_t>(pb));
            for (uint32_t pid = 0u; pid < static_cast<uint32_t>(kNPages); pid++) {
                for (size_t i = 0u; i < pb; i++) {
                    gold[pid][i] = static_cast<uint8_t>((pid * 83u + i * 11u + 7u) & 0xFFu);
                }
                if (!ps_exc.store_page(pid, gold[pid].data(), pb, err)) {
                    err = "stage3 selftest 8R(g): store_page failed: " + err;
                    return false;
                }
            }

            // (g1) Mixed RAM + SSD (> max_inflight) batch where `sink` throws on item #2
            const std::vector<FetchReq> reqs_mix = {
                {0u, 11u, 0ull}, {0u, 0u, 1ull}, {1u, 1u, 2ull}, {2u, 2u, 3ull},
                {3u, 3u, 4ull},  {0u, 4u, 5ull}, {1u, 5u, 6ull}, {2u, 6u, 7ull},
            };
            bool threw_mix = false;
            size_t seen_before_throw = 0u;
            try {
                (void)ps_exc.fetch(
                    reqs_mix.data(), static_cast<int>(reqs_mix.size()),
                    [&](uint64_t, const uint8_t *, const uint8_t *) -> bool {
                        seen_before_throw++;
                        if (seen_before_throw == 2u) {
                            throw std::runtime_error("selftest_8Rg_mix_sink_throw");
                        }
                        return true;
                    },
                    err);
            } catch (const std::runtime_error &) {
                threw_mix = true;
            }
            if (!threw_mix) {
                err = "stage3 selftest 8R(g1): expected sink exception was not propagated";
                return false;
            }

            // Immediately re-read the full batch on the SAME shelf and verify 0-bit exact bytes
            std::vector<uint8_t> got_flags(reqs_mix.size(), static_cast<uint8_t>(0));
            bool bytes_ok = true;
            if (!ps_exc.fetch(
                    reqs_mix.data(), static_cast<int>(reqs_mix.size()),
                    [&](uint64_t tag, const uint8_t * kp, const uint8_t * vp) -> bool {
                        if (tag >= reqs_mix.size()) { bytes_ok = false; return false; }
                        const auto & r = reqs_mix[static_cast<size_t>(tag)];
                        const uint8_t * exp_k = gold[r.page_id].data() + ps_exc.layer_k_offset_in_page(r.layer_slot);
                        const uint8_t * exp_v = gold[r.page_id].data() + ps_exc.layer_v_offset_in_page(r.layer_slot);
                        if (std::memcmp(kp, exp_k, kpb) != 0 || std::memcmp(vp, exp_v, vpb) != 0) {
                            bytes_ok = false;
                            return false;
                        }
                        got_flags[static_cast<size_t>(tag)] = 1u;
                        return true;
                    },
                    err)) {
                err = "stage3 selftest 8R(g1): post-exception fetch on same shelf failed: " + err;
                return false;
            }
            for (size_t i = 0u; i < got_flags.size(); i++) {
                if (got_flags[i] != 1u || !bytes_ok) {
                    err = "stage3 selftest 8R(g1): post-exception fetch incomplete or byte mismatch";
                    return false;
                }
            }

            // (g2) Pure SSD-only (> max_inflight) batch where `sink` throws on 1st IOCP completion
            const std::vector<FetchReq> reqs_ssd = {
                {0u, 7u, 0ull}, {1u, 7u, 1ull}, {2u, 7u, 2ull}, {3u, 7u, 3ull},
                {0u, 8u, 4ull}, {1u, 8u, 5ull}, {2u, 8u, 6ull}, {3u, 8u, 7ull},
            };
            bool threw_ssd = false;
            try {
                (void)ps_exc.fetch(
                    reqs_ssd.data(), static_cast<int>(reqs_ssd.size()),
                    [](uint64_t, const uint8_t *, const uint8_t *) -> bool {
                        throw std::runtime_error("selftest_8Rg_ssd_sink_throw");
                    },
                    err);
            } catch (const std::runtime_error &) {
                threw_ssd = true;
            }
            if (!threw_ssd) {
                err = "stage3 selftest 8R(g2): expected SSD sink exception was not propagated";
                return false;
            }
            std::vector<uint8_t> got_ssd(reqs_ssd.size(), static_cast<uint8_t>(0));
            if (!ps_exc.fetch(
                    reqs_ssd.data(), static_cast<int>(reqs_ssd.size()),
                    [&](uint64_t tag, const uint8_t * kp, const uint8_t * vp) -> bool {
                        if (tag >= reqs_ssd.size()) return false;
                        const auto & r = reqs_ssd[static_cast<size_t>(tag)];
                        const uint8_t * exp_k = gold[r.page_id].data() + ps_exc.layer_k_offset_in_page(r.layer_slot);
                        const uint8_t * exp_v = gold[r.page_id].data() + ps_exc.layer_v_offset_in_page(r.layer_slot);
                        if (std::memcmp(kp, exp_k, kpb) != 0 || std::memcmp(vp, exp_v, vpb) != 0) return false;
                        got_ssd[static_cast<size_t>(tag)] = 1u;
                        return true;
                    },
                    err)) {
                err = "stage3 selftest 8R(g2): post-SSD-exception fetch failed: " + err;
                return false;
            }
            for (uint8_t fl : got_ssd) {
                if (fl != 1u) {
                    err = "stage3 selftest 8R(g2): post-SSD-exception fetch missed item";
                    return false;
                }
            }

            // (g3) `OpenHandlesGuard`: failed `create_new_only` open on an existing `keep=1` file
            //      MUST fail with `FileExists` and MUST NOT delete the pre-existing file!
            const std::wstring f_exist = dir_w + TAT_WSEP L"preexisting_keep.shelf";
            guard.track(f_exist);
            {
                tat_shelf::ShelfConfig sc1;
                sc1.file_path = f_exist;
                sc1.num_layers = 2u;
                sc1.num_pages_per_layer = 2u;
                sc1.chunk_bytes = 4096u;
                sc1.max_inflight = 2u;
                sc1.create_new_only = true;
                sc1.delete_on_close = false;
                tat_shelf::PageShelf sh1;
                if (!sh1.open(sc1).ok()) {
                    err = "stage3 selftest 8R(g3): initial keep=1 open failed";
                    return false;
                }
                sh1.close();
                if (::GetFileAttributesW(f_exist.c_str()) == INVALID_FILE_ATTRIBUTES) {
                    err = "stage3 selftest 8R(g3): initial keep=1 file missing after close";
                    return false;
                }
                tat_shelf::PageShelf sh2;
                const tat_shelf::Status st2 = sh2.open(sc1);
                if (st2.ok() || st2.code != tat_shelf::ErrorCode::FileExists ||
                    ::GetFileAttributesW(f_exist.c_str()) == INVALID_FILE_ATTRIBUTES) {
                    err = "stage3 selftest 8R(g3): failed create_new_only open deleted or accepted existing file";
                    return false;
                }
            }
        }
    }

    return true;
}

}  // namespace x15_mini
