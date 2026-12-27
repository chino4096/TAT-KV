#pragma once

// Mini-engine Stage 2: Text-Search True Fetch Component (`fetch_text_stage.hpp`)
//
//
// Responsibilities (Stage 2: text-search fetch during continuation/probe, identical across all 16 layers):
//   1. Parse `--exclude-pages <list_or_file>` (inline comma/range list, `-`, or ASCII file in
//      Format A `always\t...` or Format B plain list).
//   2. Configure `planner::FetchPlanner` with `enable_text = true, enable_attn = false, freeze_far = true`
//      after prefix ingestion, passing ONLY truly evicted shelf pages as active FAR candidates
//      (`always_pages = sink U scaffold U recent`, `excluded_pages = --exclude-pages`).
//   3. Pack continuation tokens into contiguous batches via `FetchPlanner::plan_batch(...)` bounded by
//      `--probe-batch` and fetch-slot capacity `F`, verifying all layers agree identically.
//   4. Copy shelf pages to reserved GPU/backend fetch slots `[0, F*64)` (`cache_k_l<il>`, `cache_v_l<il>`)
//      after `llama_synchronize` and before `llama_decode`, with full K/V readback `memcmp` on the
//      first 2 load events and the final load event (and optional `--fault fetch-wrong-bytes`).
//   5. Per-row F16 mask rewriting ONLY in `[0, F*64)` (leaving `seq_id = 0` columns `[F*64, n_kv)`
//      untouched, 0 extra graph splits, 1 write per `llama_decode`), full post-write mask readback
//      verification on batches 0, 1, last, and every 16th batch, and direct-from-mask `visible_l*.bits`
//      extraction (`--dump-visible`) verified 0-bit against planner.
//   6. Transfer statistics (total, mean, p50, p95, p99, max for all steps and steady-state `[257..)`),
//      `fetch_loads.u16` payload builder, and pure synthetic self-tests (`run_fetch_text_stage_self_tests`).

#include <ggml.h>
#include <ggml-backend.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "fetch_planner.hpp"
#include "kv_page_mover.hpp"
#include "kv_slot_tracker.hpp"
#include "shelf_ram.hpp"

namespace x15_mini {

struct Stage2TextConfig {
    int text_m = 8;
    int text_lo = 1;
    int text_hi = 7;
    int text_cap = 58;
    uint32_t fetch_slots = 0u;
    uint32_t probe_batch_limit = 32u;
    std::string fault;  // "", "fetch-hide-one", or "fetch-wrong-bytes"
};

struct Stage2PageSlotLoad {
    uint32_t page = 0u;
    uint32_t slot = 0u;
    int32_t evicted_page = -1;
};

struct Stage2PlannedBatch {
    size_t rel_start = 0u;
    size_t batch_size = 0u;
    // Per-row visible fetched pages & parallel GPU fetch slot indices [0, F) (identical across all layers)
    std::vector<std::vector<uint32_t>> row_pages;
    std::vector<std::vector<uint32_t>> row_slots;
    // Unique (page, slot) transfers required for every attention layer before decoding this batch
    std::vector<Stage2PageSlotLoad> loads;
    // Total `layer * page` loads for this batch (== n_layers * loads.size())
    uint32_t layer_page_loads = 0u;
};

struct Stage2MaskProbePoint {
    bool found = false;
    size_t row = 0u;
    size_t col = 0u;
    uint16_t expected_f16 = kMaskFp16PosZero;
};

struct Stage2LoadStats {
    size_t count = 0u;
    uint64_t total = 0ull;
    double mean = 0.0;
    double p50 = 0.0;
    double p95 = 0.0;
    double p99 = 0.0;
    uint32_t max_val = 0u;
};

struct Stage2FaultState {
    bool injected = false;
    int32_t target_page = -1;
    int32_t swapped_with_page = -1;
    int32_t target_slot = -1;
};

// Linear-interpolated percentile matching `test_fetch_planner.cpp:54-65` and `numpy.percentile`.
inline double stage2_percentile_linear(std::vector<uint32_t> vals, double q_pct) {
    if (vals.empty()) {
        return 0.0;
    }
    std::sort(vals.begin(), vals.end());
    if (vals.size() == 1u) {
        return static_cast<double>(vals[0]);
    }
    const double pos = (q_pct / 100.0) * static_cast<double>(vals.size() - 1u);
    const size_t lo = static_cast<size_t>(std::floor(pos));
    const size_t hi = static_cast<size_t>(std::ceil(pos));
    const double frac = pos - static_cast<double>(lo);
    return static_cast<double>(vals[lo]) * (1.0 - frac) + static_cast<double>(vals[hi]) * frac;
}

inline Stage2LoadStats summarize_stage2_loads(const std::vector<uint16_t> & per_token_loads, size_t start_idx = 0u) {
    Stage2LoadStats s;
    if (start_idx >= per_token_loads.size()) {
        return s;
    }
    const size_t n = per_token_loads.size() - start_idx;
    std::vector<uint32_t> slice;
    slice.reserve(n);
    uint64_t sum = 0ull;
    uint32_t mx = 0u;
    for (size_t i = start_idx; i < per_token_loads.size(); i++) {
        const uint32_t v = static_cast<uint32_t>(per_token_loads[i]);
        slice.push_back(v);
        sum += static_cast<uint64_t>(v);
        if (v > mx) mx = v;
    }
    s.count = n;
    s.total = sum;
    s.mean = static_cast<double>(sum) / static_cast<double>(n);
    s.p50 = stage2_percentile_linear(slice, 50.0);
    s.p95 = stage2_percentile_linear(slice, 95.0);
    s.p99 = stage2_percentile_linear(slice, 99.0);
    s.max_val = mx;
    return s;
}

namespace stage2_detail {

inline void trim_ascii(const char * & a, const char * & b) noexcept {
    while (a < b && (*a == ' ' || *a == '\t' || *a == '\r' || *a == '\n')) a++;
    while (b > a && (b[-1] == ' ' || b[-1] == '\t' || b[-1] == '\r' || b[-1] == '\n')) b--;
}

inline bool parse_u64_strict(const char * a, const char * b, uint64_t & out, std::string & err) {
    trim_ascii(a, b);
    if (a == b) {
        err = "empty integer token";
        return false;
    }
    uint64_t v = 0ull;
    for (const char * p = a; p < b; p++) {
        if (*p < '0' || *p > '9') {
            err = "invalid integer token '" + std::string(a, b) + "'";
            return false;
        }
        const uint64_t d = static_cast<uint64_t>(*p - '0');
        if (v > ((std::numeric_limits<uint64_t>::max)() - d) / 10ull) {
            err = "integer overflow";
            return false;
        }
        v = v * 10ull + d;
    }
    out = v;
    return true;
}

inline bool parse_range_chunk_into(
    const std::string & chunk,
    size_t total_pages,
    std::vector<uint8_t> & seen,
    std::string & err
) {
    const char * cur = chunk.data();
    const char * end = chunk.data() + chunk.size();
    while (true) {
        const char * comma = cur;
        while (comma < end && *comma != ',') comma++;
        const char * a = cur;
        const char * b = comma;
        trim_ascii(a, b);
        if (a == b) {
            err = "empty item in page list";
            return false;
        }
        const char * dash = nullptr;
        for (const char * p = a; p < b; p++) {
            if (*p == '-') {
                if (dash != nullptr) {
                    err = "malformed range '" + std::string(a, b) + "'";
                    return false;
                }
                dash = p;
            }
        }
        uint64_t lo = 0ull;
        uint64_t hi = 0ull;
        if (!dash) {
            if (!parse_u64_strict(a, b, lo, err)) return false;
            hi = lo;
        } else {
            if (!parse_u64_strict(a, dash, lo, err)) return false;
            if (!parse_u64_strict(dash + 1, b, hi, err)) return false;
            if (hi < lo) {
                err = "reversed range " + std::to_string(lo) + "-" + std::to_string(hi);
                return false;
            }
        }
        if (hi >= static_cast<uint64_t>(total_pages)) {
            err = "page_id=" + std::to_string(hi) + " >= total_pages=" + std::to_string(total_pages);
            return false;
        }
        for (uint64_t p = lo; p <= hi; p++) {
            const size_t pu = static_cast<size_t>(p);
            if (seen[pu] != 0u) {
                err = "duplicate page_id=" + std::to_string(p);
                return false;
            }
            seen[pu] = 1u;
        }
        if (comma == end) break;
        cur = comma + 1;
    }
    return true;
}

}  // namespace stage2_detail

// Parse `--exclude-pages` from a stream (ASCII `#` comments & blank lines allowed; accepts
// Format A `always\t<ranges_or_->` or Format B 1+ lines of comma-separated `p` / `a-b` ranges or `-`).
inline bool parse_exclude_pages_stream(
    std::istream & in,
    size_t total_pages,
    const std::string & source_label,
    std::vector<int> & pages_out,
    std::string & err
) {
    pages_out.clear();
    if (total_pages == 0u) {
        err = "exclude_pages: total_pages == 0 (" + source_label + ")";
        return false;
    }

    struct Line {
        size_t no = 0u;
        std::string text;
    };
    std::vector<Line> active;
    std::string line;
    size_t lineno = 0u;
    while (std::getline(in, line)) {
        lineno++;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        for (unsigned char c : line) {
            if (c > 0x7fu) {
                err = "exclude_pages must be ASCII (" + source_label + ":" + std::to_string(lineno) + ")";
                return false;
            }
        }
        const char * a = line.data();
        const char * b = a + line.size();
        stage2_detail::trim_ascii(a, b);
        if (a == b || *a == '#') continue;
        active.push_back(Line{lineno, line});
    }
    if (active.empty()) {
        err = "exclude_pages contains 0 active lines (" + source_label + "; use '-' for empty)";
        return false;
    }

    bool any_tab = false;
    for (const auto & al : active) {
        if (al.text.find('\t') != std::string::npos) {
            any_tab = true;
            break;
        }
    }

    std::vector<std::pair<size_t, std::string>> chunks;
    if (any_tab) {
        if (active.size() != 1u) {
            err = "exclude_pages tabbed format must contain 1 active line (" + source_label + ")";
            return false;
        }
        const size_t tab = active[0].text.find('\t');
        if (tab == std::string::npos || active[0].text.find('\t', tab + 1u) != std::string::npos) {
            err = "exclude_pages expects 2 tab columns (" + source_label + ":" + std::to_string(active[0].no) + ")";
            return false;
        }
        const char * v0 = active[0].text.data() + tab + 1u;
        const char * v1 = active[0].text.data() + active[0].text.size();
        stage2_detail::trim_ascii(v0, v1);
        if (v0 == v1) {
            err = "exclude_pages empty value (" + source_label + ":" + std::to_string(active[0].no) + ")";
            return false;
        }
        if (static_cast<size_t>(v1 - v0) == 1u && *v0 == '-') {
            return true;
        }
        chunks.emplace_back(active[0].no, std::string(v0, v1));
    } else {
        if (active.size() == 1u) {
            const char * v0 = active[0].text.data();
            const char * v1 = v0 + active[0].text.size();
            stage2_detail::trim_ascii(v0, v1);
            if (static_cast<size_t>(v1 - v0) == 1u && *v0 == '-') {
                return true;
            }
        }
        for (const auto & al : active) {
            const char * v0 = al.text.data();
            const char * v1 = v0 + al.text.size();
            stage2_detail::trim_ascii(v0, v1);
            if (static_cast<size_t>(v1 - v0) == 1u && *v0 == '-') {
                err = "exclude_pages '-' cannot be mixed with other lines (" + source_label + ":" +
                      std::to_string(al.no) + ")";
                return false;
            }
            chunks.emplace_back(al.no, std::string(v0, v1));
        }
    }

    std::vector<uint8_t> seen(total_pages, static_cast<uint8_t>(0));
    for (const auto & ch : chunks) {
        std::string rerr;
        if (!stage2_detail::parse_range_chunk_into(ch.second, total_pages, seen, rerr)) {
            err = "exclude_pages " + rerr + " (" + source_label + ":" + std::to_string(ch.first) + ")";
            return false;
        }
    }
    for (size_t p = 0; p < total_pages; p++) {
        if (seen[p] != 0u) {
            pages_out.push_back(static_cast<int>(p));
        }
    }
    return true;
}

// Accept either an existing file path OR an inline comma/range string (e.g. `2,5,10-12` or `-`).
inline bool parse_exclude_pages_spec(
    const std::string & spec,
    size_t total_pages,
    std::vector<int> & pages_out,
    bool & loaded_from_file_out,
    std::string & err
) {
    pages_out.clear();
    loaded_from_file_out = false;
    std::error_code ec;
    const std::filesystem::path fp(spec);
    if (std::filesystem::exists(fp, ec) && std::filesystem::is_regular_file(fp, ec)) {
        std::ifstream ifs(fp, std::ios::binary);
        if (!ifs) {
            err = "cannot open --exclude-pages file: " + spec;
            return false;
        }
        loaded_from_file_out = true;
        return parse_exclude_pages_stream(ifs, total_pages, spec, pages_out, err);
    }
    std::istringstream iss(spec);
    return parse_exclude_pages_stream(iss, total_pages, "--exclude-pages", pages_out, err);
}

// Initialize `FetchPlanner` for Stage 2 text-only fetch and pre-plan all continuation batches
// for `probe_decode_tokens[0 .. n_decode_rows - 1]` (with `freeze_far = true`).
// Verifies:
//   - Only truly evicted shelf pages can be active FAR candidates (sink/scaffold/recent are `always`,
//     user exclusions are `excluded`, and any candidate missing from `shelf` fails closed).
//   - All `n_layers` layers receive identical visible pages, slots, and transfers in Stage 2.
//   - `fetch_loads_u16_out` contains exact per-step `layer * page` transfer counts (`<= 65535`).
inline bool build_stage2_text_probe_plan(
    const Stage2TextConfig & cfg,
    uint32_t n_layers,
    uint32_t window_pages,
    const int32_t * prefix_tokens,
    size_t prefix_len,
    uint32_t end_prefill_far_end_page,
    const std::vector<uint8_t> * custom_scaffold_mask,
    const std::vector<int> & user_excluded_pages,
    const ShelfRam & shelf,
    const int32_t * probe_decode_tokens,
    size_t n_decode_rows,
    std::vector<int> & always_pages_out,
    std::vector<int> & effective_excluded_out,
    size_t & shelf_candidates_count_out,
    std::vector<Stage2PlannedBatch> & planned_batches_out,
    std::vector<uint16_t> & fetch_loads_u16_out,
    std::string & err
) {
    always_pages_out.clear();
    effective_excluded_out.clear();
    shelf_candidates_count_out = 0u;
    planned_batches_out.clear();
    fetch_loads_u16_out.clear();

    constexpr uint32_t kPageTok = 64u;
    constexpr uint32_t kSink = 2u;
    constexpr uint32_t kScafPeriod = 33u;
    constexpr uint32_t kScafPhase = 16u;

    if (n_layers == 0u || prefix_len == 0u || (prefix_len % kPageTok) != 0u || !prefix_tokens) {
        err = "build_stage2_text_probe_plan: invalid prefix/layers";
        return false;
    }
    if (cfg.fetch_slots == 0u) {
        err = "build_stage2_text_probe_plan: --fetch text requires --fetch-slots > 0";
        return false;
    }
    if (cfg.probe_batch_limit == 0u) {
        err = "build_stage2_text_probe_plan: --probe-batch must be > 0";
        return false;
    }
    if (n_decode_rows > 0u && !probe_decode_tokens) {
        err = "build_stage2_text_probe_plan: null probe_decode_tokens";
        return false;
    }

    const uint32_t total_prefix_pages = static_cast<uint32_t>(prefix_len / kPageTok);
    const uint32_t exp_far_hi = (total_prefix_pages > window_pages) ? (total_prefix_pages - window_pages) : 0u;
    if (end_prefill_far_end_page != exp_far_hi) {
        err = "build_stage2_text_probe_plan: end_prefill_far_end_page=" + std::to_string(end_prefill_far_end_page) +
              " != expected=" + std::to_string(exp_far_hi);
        return false;
    }

    auto is_scaf = [&](uint32_t p) -> bool {
        if (p < kSink) return false;
        if (custom_scaffold_mask != nullptr) {
            return (static_cast<size_t>(p) < custom_scaffold_mask->size()) &&
                   ((*custom_scaffold_mask)[static_cast<size_t>(p)] != 0u);
        }
        return ((p - kSink) % kScafPeriod) == kScafPhase;
    };

    // Build `always_pages` = sink {0,1} U scaffold [2, far_hi) U recent window [far_hi, total_prefix_pages)
    std::vector<uint8_t> is_always_vec(total_prefix_pages, static_cast<uint8_t>(0));
    for (uint32_t p = 0u; p < total_prefix_pages; p++) {
        if (p < kSink || p >= exp_far_hi || is_scaf(p)) {
            is_always_vec[p] = 1u;
            always_pages_out.push_back(static_cast<int>(p));
        }
    }

    // Build `effective_excluded` = user_excluded_pages \ always_pages
    std::vector<uint8_t> is_excl_vec(total_prefix_pages, static_cast<uint8_t>(0));
    for (int p : user_excluded_pages) {
        if (p < 0 || static_cast<uint32_t>(p) >= total_prefix_pages) {
            err = "build_stage2_text_probe_plan: excluded page out of prefix range: " + std::to_string(p);
            return false;
        }
        const uint32_t pu = static_cast<uint32_t>(p);
        if (is_always_vec[pu] == 0u && is_excl_vec[pu] == 0u) {
            is_excl_vec[pu] = 1u;
            effective_excluded_out.push_back(p);
        }
    }
    std::sort(effective_excluded_out.begin(), effective_excluded_out.end());

    // Strict check: EVERY non-always, non-excluded FAR page in [2, far_hi) MUST be truly in `shelf`,
    // and NO sink/scaffold/recent page is passed as a searchable candidate.
    // (Note: if a Stage-1 fault such as evict-wrong-page left a far page out of shelf, exclude it or fail closed.)
    for (uint32_t p = kSink; p < exp_far_hi; p++) {
        if (is_always_vec[p] != 0u || is_excl_vec[p] != 0u) {
            continue;
        }
        if (!shelf.has_page(p)) {
            err = "STAGE2_SHELF_CANDIDATE_MISSING: FAR candidate page=" + std::to_string(p) +
                  " is not stored in ShelfRam";
            return false;
        }
        shelf_candidates_count_out++;
    }

    // Configure & initialize `planner::FetchPlanner` (exact Stage 2 text-only config)
    planner::Config pcfg;
    pcfg.n_layers = static_cast<int>(n_layers);
    pcfg.fetch_slots = static_cast<int>(cfg.fetch_slots);
    pcfg.page_tokens = static_cast<int>(kPageTok);
    pcfg.sink_pages = static_cast<int>(kSink);
    pcfg.recent_pages = static_cast<int>(window_pages);
    pcfg.enable_text = true;
    pcfg.text_top_m = cfg.text_m;
    pcfg.text_lo = cfg.text_lo;
    pcfg.text_hi = cfg.text_hi;
    pcfg.text_cap = cfg.text_cap;
    pcfg.enable_attn = false;
    pcfg.freeze_far = false;

    planner::FetchPlanner pl;
    if (!pl.init(pcfg, err) ||
        !pl.set_always_pages(always_pages_out, err) ||
        !pl.set_excluded_pages(effective_excluded_out, err) ||
        !pl.ingest_prefix_tokens(prefix_tokens, prefix_len, err)) {
        err = "Stage 2 FetchPlanner setup failed: " + err;
        return false;
    }
    pl.set_freeze_far(true);

    const uint32_t expected_planner_far_hi = (std::max)(kSink, exp_far_hi);
    if (pl.far_hi() != expected_planner_far_hi) {
        err = "Stage 2 FetchPlanner far_hi=" + std::to_string(pl.far_hi()) +
              " != expected=" + std::to_string(expected_planner_far_hi);
        return false;
    }

    // Pack all continuation decode rows via `pl.plan_batch(...)`
    size_t rel = 0u;
    while (rel < n_decode_rows) {
        const int rem = static_cast<int>((std::min)(
            n_decode_rows - rel,
            static_cast<size_t>((std::numeric_limits<int>::max)())));
        planner::BatchPlan bplan;
        if (!pl.plan_batch(
                probe_decode_tokens + rel, rem,
                nullptr, 0,
                static_cast<int>(cfg.probe_batch_limit),
                bplan, err)) {
            err = "Stage 2 plan_batch failed at rel=" + std::to_string(rel) + ": " + err;
            return false;
        }
        if (!pl.verify_batch_invariants(bplan, err)) {
            err = "Stage 2 planner batch invariant check failed at rel=" + std::to_string(rel) + ": " + err;
            return false;
        }
        if (bplan.batch_size <= 0 || static_cast<size_t>(bplan.batch_size) > n_decode_rows - rel) {
            err = "Stage 2 plan_batch returned invalid batch_size=" + std::to_string(bplan.batch_size);
            return false;
        }

        // Verify all `n_layers` layers produced IDENTICAL visible pages, slots, and transfers
        const size_t B = static_cast<size_t>(bplan.batch_size);
        for (size_t r = 0; r < B; r++) {
            const auto & vp0 = bplan.step_visible[r][0];
            const auto & vs0 = bplan.step_slots[r][0];
            for (size_t L = 1u; L < static_cast<size_t>(n_layers); L++) {
                if (bplan.step_visible[r][L] != vp0 || bplan.step_slots[r][L] != vs0) {
                    err = "Stage 2 layer divergence detected at rel=" + std::to_string(rel + r) +
                          " layer=" + std::to_string(L);
                    return false;
                }
            }
        }

        // Collect layer-0 transfers and verify layers 1..n_layers-1 match identically
        std::vector<Stage2PageSlotLoad> l0_loads;
        for (const auto & tr : bplan.transfers) {
            if (tr.layer == 0) {
                if (tr.page < 0 || tr.slot < 0 || static_cast<uint32_t>(tr.slot) >= cfg.fetch_slots) {
                    err = "Stage 2 invalid SlotTransfer page/slot";
                    return false;
                }
                const uint32_t pid = static_cast<uint32_t>(tr.page);
                if (pid >= total_prefix_pages || !shelf.has_page(pid)) {
                    err = "Stage 2 planner requested non-shelf/out-of-range page=" + std::to_string(pid);
                    return false;
                }
                if (is_always_vec[pid] != 0u || is_excl_vec[pid] != 0u) {
                    err = "Stage 2 planner requested banned/always page=" + std::to_string(pid);
                    return false;
                }
                l0_loads.push_back(Stage2PageSlotLoad{pid, static_cast<uint32_t>(tr.slot), tr.evicted_page});
            }
        }
        if (bplan.transfers.size() != l0_loads.size() * static_cast<size_t>(n_layers) ||
            static_cast<size_t>(bplan.total_transfers) != bplan.transfers.size()) {
            err = "Stage 2 transfer count mismatch across layers at rel=" + std::to_string(rel);
            return false;
        }
        for (size_t L = 1u; L < static_cast<size_t>(n_layers); L++) {
            size_t idx = 0u;
            for (const auto & tr : bplan.transfers) {
                if (static_cast<size_t>(tr.layer) != L) continue;
                if (idx >= l0_loads.size() ||
                    static_cast<uint32_t>(tr.page) != l0_loads[idx].page ||
                    static_cast<uint32_t>(tr.slot) != l0_loads[idx].slot) {
                    err = "Stage 2 transfer sequence diverged at layer=" + std::to_string(L);
                    return false;
                }
                idx++;
            }
            if (idx != l0_loads.size()) {
                err = "Stage 2 transfer count diverged at layer=" + std::to_string(L);
                return false;
            }
        }

        Stage2PlannedBatch pb;
        pb.rel_start = rel;
        pb.batch_size = B;
        pb.row_pages.resize(B);
        pb.row_slots.resize(B);
        for (size_t r = 0; r < B; r++) {
            const auto & vp0 = bplan.step_visible[r][0];
            const auto & vs0 = bplan.step_slots[r][0];
            pb.row_pages[r].reserve(vp0.size());
            pb.row_slots[r].reserve(vs0.size());
            for (size_t i = 0; i < vp0.size(); i++) {
                if (vp0[i] < 0 || vs0[i] < 0 || static_cast<uint32_t>(vs0[i]) >= cfg.fetch_slots) {
                    err = "Stage 2 invalid step page/slot at rel=" + std::to_string(rel + r);
                    return false;
                }
                const uint32_t pid = static_cast<uint32_t>(vp0[i]);
                if (pid >= total_prefix_pages || !shelf.has_page(pid)) {
                    err = "Stage 2 visible page=" + std::to_string(pid) + " missing from shelf or out of range";
                    return false;
                }
                pb.row_pages[r].push_back(pid);
                pb.row_slots[r].push_back(static_cast<uint32_t>(vs0[i]));
            }
        }
        pb.loads = std::move(l0_loads);
        pb.layer_page_loads = static_cast<uint32_t>(bplan.total_transfers);
        planned_batches_out.push_back(std::move(pb));
        rel += B;
    }

    // Export exact per-step `layer * page` transfer counts to `uint16_t` (checked for overflow)
    const auto & tok_tr = pl.stats().token_transfers;
    if (tok_tr.size() != n_decode_rows) {
        err = "Stage 2 planner token_transfers size=" + std::to_string(tok_tr.size()) +
              " != n_decode_rows=" + std::to_string(n_decode_rows);
        return false;
    }
    fetch_loads_u16_out.resize(n_decode_rows);
    for (size_t i = 0; i < n_decode_rows; i++) {
        if (tok_tr[i] < 0 || tok_tr[i] > static_cast<int>((std::numeric_limits<uint16_t>::max)())) {
            err = "Stage 2 token_transfers[" + std::to_string(i) + "]=" + std::to_string(tok_tr[i]) +
                  " overflows uint16_t";
            return false;
        }
        fetch_loads_u16_out[i] = static_cast<uint16_t>(tok_tr[i]);
    }
    return true;
}

// Pick a deterministic neighbor page in `shelf` distinct from `target_page` for `--fault fetch-wrong-bytes`.
template <typename ShelfT>
inline bool choose_fault_neighbor_shelf_page(
    const ShelfT & shelf,
    uint32_t target_page,
    uint32_t & alt_page_out,
    std::string & err
) {
    alt_page_out = 0u;
    if (shelf.has_page(target_page + 1u)) {
        alt_page_out = target_page + 1u;
        return true;
    }
    if (target_page > 0u && shelf.has_page(target_page - 1u)) {
        alt_page_out = target_page - 1u;
        return true;
    }
    uint32_t best = 0u;
    uint64_t best_dist = (std::numeric_limits<uint64_t>::max)();
    bool found = false;
    for (uint32_t pid : shelf.stored_page_ids()) {
        if (pid == target_page) continue;
        const uint64_t dist = (pid > target_page)
            ? static_cast<uint64_t>(pid - target_page)
            : static_cast<uint64_t>(target_page - pid);
        if (!found || dist < best_dist || (dist == best_dist && pid < best)) {
            best = pid;
            best_dist = dist;
            found = true;
        }
    }
    if (!found) {
        err = "--fault fetch-wrong-bytes requires at least 2 pages in ShelfRam (only target_page=" +
              std::to_string(target_page) + " present)";
        return false;
    }
    alt_page_out = best;
    return true;
}

// Copy all `(page, slot)` loads for one Stage 2 batch from `ShelfRam` into backend `cache_k_l<il>` &
// `cache_v_l<il>` across all attention layers.
// Caller MUST call `llama_synchronize(ctx)` BEFORE invoking this function!
// When `verify_readback == true` (first 2 load events + final load event), reads back every written
// K & V page from GPU/backend and verifies 0-byte `memcmp` match.
inline bool execute_stage2_batch_loads(
    KvTensorTable & tensors,
    const ShelfRam & shelf,
    const std::vector<Stage2PageSlotLoad> & loads,
    uint32_t reserved_fetch_pages,
    const std::string & fault_mode,
    bool verify_readback,
    Stage2FaultState & fault_state,
    std::vector<int32_t> & resident_slot_to_page,
    std::vector<uint8_t> & rb_k_scratch,
    std::vector<uint8_t> & rb_v_scratch,
    uint64_t & bytes_copied_out,
    uint64_t & kv_readback_checks_out,
    std::string & err
) {
    bytes_copied_out = 0ull;
    kv_readback_checks_out = 0ull;
    if (!tensors.is_complete()) {
        err = "execute_stage2_batch_loads: KvTensorTable incomplete";
        return false;
    }
    if (resident_slot_to_page.size() != static_cast<size_t>(reserved_fetch_pages)) {
        err = "execute_stage2_batch_loads: resident_slot_to_page size mismatch";
        return false;
    }
    const uint32_t n_layers = static_cast<uint32_t>(tensors.expected_layers.size());
    const size_t k_pbytes = shelf.k_page_bytes();
    const size_t v_pbytes = shelf.v_page_bytes();
    const size_t pt = static_cast<size_t>(shelf.page_tokens());
    const size_t k_rb = static_cast<size_t>(tensors.k_row_bytes);
    const size_t v_rb = static_cast<size_t>(tensors.v_row_bytes);
    if (verify_readback) {
        rb_k_scratch.resize(k_pbytes);
        rb_v_scratch.resize(v_pbytes);
    }

    for (const auto & ld : loads) {
        if (ld.slot >= reserved_fetch_pages) {
            err = "execute_stage2_batch_loads: slot=" + std::to_string(ld.slot) +
                  " >= fetch_slots=" + std::to_string(reserved_fetch_pages);
            return false;
        }
        uint32_t src_page = ld.page;
        if (fault_mode == "fetch-wrong-bytes") {
            if (!fault_state.injected) {
                uint32_t alt_p = 0u;
                if (!choose_fault_neighbor_shelf_page(shelf, ld.page, alt_p, err)) {
                    return false;
                }
                fault_state.injected = true;
                fault_state.target_page = static_cast<int32_t>(ld.page);
                fault_state.swapped_with_page = static_cast<int32_t>(alt_p);
                fault_state.target_slot = static_cast<int32_t>(ld.slot);
                src_page = alt_p;
            } else if (static_cast<int32_t>(ld.page) == fault_state.target_page) {
                src_page = static_cast<uint32_t>(fault_state.swapped_with_page);
            }
        } else if (fault_mode == "fetch-hide-one" && !fault_state.injected) {
            fault_state.injected = true;
            fault_state.target_page = static_cast<int32_t>(ld.page);
            fault_state.target_slot = static_cast<int32_t>(ld.slot);
        }

        const uint8_t * page_bytes_ptr = shelf.page_ptr(src_page);
        if (!page_bytes_ptr) {
            err = "execute_stage2_batch_loads: src_page=" + std::to_string(src_page) + " missing in shelf";
            return false;
        }

        const size_t slot_tok0 = static_cast<size_t>(ld.slot) * pt;
        const size_t k_off = slot_tok0 * k_rb;
        const size_t v_off = slot_tok0 * v_rb;

        for (uint32_t ls = 0u; ls < n_layers; ls++) {
            if (!load_layer_page_to_fetch_slot(tensors, shelf, ls, src_page, ld.slot, reserved_fetch_pages, err)) {
                return false;
            }
            bytes_copied_out += static_cast<uint64_t>(k_pbytes + v_pbytes);

            if (verify_readback) {
                ggml_backend_tensor_get(tensors.cache_k[ls], rb_k_scratch.data(), k_off, k_pbytes);
                ggml_backend_tensor_get(tensors.cache_v[ls], rb_v_scratch.data(), v_off, v_pbytes);
                const uint8_t * exp_k = page_bytes_ptr + shelf.layer_k_offset_in_page(ls);
                const uint8_t * exp_v = page_bytes_ptr + shelf.layer_v_offset_in_page(ls);
                if (std::memcmp(rb_k_scratch.data(), exp_k, k_pbytes) != 0) {
                    err = "FETCH_KV_READBACK_MISMATCH: K mismatch page=" + std::to_string(src_page) +
                          " slot=" + std::to_string(ld.slot) + " layer=" +
                          std::to_string(tensors.expected_layers[ls]);
                    return false;
                }
                if (std::memcmp(rb_v_scratch.data(), exp_v, v_pbytes) != 0) {
                    err = "FETCH_KV_READBACK_MISMATCH: V mismatch page=" + std::to_string(src_page) +
                          " slot=" + std::to_string(ld.slot) + " layer=" +
                          std::to_string(tensors.expected_layers[ls]);
                    return false;
                }
                kv_readback_checks_out++;
            }
        }
        resident_slot_to_page[static_cast<size_t>(ld.slot)] = static_cast<int32_t>(ld.page);
    }
    return true;
}

// Pure host-side Stage 2 per-row mask rewrite:
//   Input `mask_f16` MUST already have passed PASS 1 (`verify_against_kq_mask_pre_commit`),
//   so EVERY column in `[0, fetch_slots * page_tokens)` is `0xFC00` (`-inf`) and `[fetch_slots * page_tokens, n_kv)`
//   holds the exact untouched `seq_id = 0` causal mask.
//   Writes `0x0000` ONLY to `[slot * page_tokens .. (slot + 1) * page_tokens)` for each slot in
//   `effective_row_slots[r]`. NEVER touches columns `>= fetch_slots * page_tokens`.
inline bool apply_stage2_fetch_mask_rows(
    uint16_t * mask_f16,
    size_t n_kv,
    size_t n_rows,
    uint32_t fetch_slots,
    uint32_t page_tokens,
    const std::vector<std::vector<uint32_t>> & effective_row_slots,
    bool & did_modify_out,
    Stage2MaskProbePoint & first_mod_out,
    Stage2MaskProbePoint & last_mod_out,
    std::string & err
) {
    did_modify_out = false;
    first_mod_out = Stage2MaskProbePoint{};
    last_mod_out = Stage2MaskProbePoint{};

    if (!mask_f16 || n_kv == 0u || n_rows == 0u || page_tokens == 0u) {
        err = "apply_stage2_fetch_mask_rows: invalid buffer/dims";
        return false;
    }
    const size_t fetch_cols = static_cast<size_t>(fetch_slots) * static_cast<size_t>(page_tokens);
    if (fetch_cols > n_kv) {
        err = "apply_stage2_fetch_mask_rows: fetch_cols=" + std::to_string(fetch_cols) +
              " exceeds mask n_kv=" + std::to_string(n_kv);
        return false;
    }
    if (effective_row_slots.size() != n_rows) {
        err = "apply_stage2_fetch_mask_rows: row_slots size mismatch";
        return false;
    }

    for (size_t r = 0; r < n_rows; r++) {
        uint16_t * row = mask_f16 + r * n_kv;
        for (uint32_t s : effective_row_slots[r]) {
            if (s >= fetch_slots) {
                err = "apply_stage2_fetch_mask_rows: slot=" + std::to_string(s) +
                      " >= fetch_slots=" + std::to_string(fetch_slots) + " at row=" + std::to_string(r);
                return false;
            }
            const size_t c0 = static_cast<size_t>(s) * static_cast<size_t>(page_tokens);
            const size_t c1 = c0 + static_cast<size_t>(page_tokens);
            for (size_t c = c0; c < c1; c++) {
                if (row[c] != kMaskFp16NegInf) {
                    err = "apply_stage2_fetch_mask_rows: duplicate slot or dirty fetch cell at row=" +
                          std::to_string(r) + " col=" + std::to_string(c);
                    return false;
                }
                row[c] = kMaskFp16PosZero;
            }
            if (!first_mod_out.found) {
                first_mod_out = Stage2MaskProbePoint{true, r, c0, kMaskFp16PosZero};
            }
            last_mod_out = Stage2MaskProbePoint{true, r, c1 - 1u, kMaskFp16PosZero};
            did_modify_out = true;
        }
    }
    return true;
}

// Independent post-write full mask verification against BOTH planner's `effective_row_slots`
// (for `[0, F*64)`) AND `KvSlotTracker` (for `[F*64, n_kv)`).
// Fails closed on ANY 1-cell mismatch across all `n_rows * n_kv` cells!
inline bool verify_stage2_post_write_mask(
    const uint16_t * readback_f16,
    const uint16_t * written_f16,
    size_t n_kv,
    size_t n_rows,
    uint32_t fetch_slots,
    uint32_t page_tokens,
    const KvSlotTracker & tracker,
    const std::vector<int32_t> & batch_positions,
    const std::vector<int64_t> & batch_idxs,
    const std::vector<std::vector<uint32_t>> & effective_row_slots,
    std::string & err
) {
    if (!readback_f16 || !written_f16 || n_kv == 0u || n_rows == 0u || page_tokens == 0u) {
        err = "verify_stage2_post_write_mask: invalid pointers/dims";
        return false;
    }
    const size_t total_elems = n_rows * n_kv;
    if (std::memcmp(readback_f16, written_f16, total_elems * sizeof(uint16_t)) != 0) {
        size_t bad = 0u;
        while (bad < total_elems && readback_f16[bad] == written_f16[bad]) bad++;
        err = "STAGE2_MASK_READBACK_MEMCMP_FAIL: row=" + std::to_string(bad / n_kv) +
              " col=" + std::to_string(bad % n_kv) +
              " got=" + std::to_string(readback_f16[bad]) +
              " expected=" + std::to_string(written_f16[bad]);
        return false;
    }
    const size_t fetch_cols = static_cast<size_t>(fetch_slots) * static_cast<size_t>(page_tokens);
    if (fetch_cols > n_kv || n_kv > static_cast<size_t>(tracker.kv_size()) ||
        batch_positions.size() != n_rows || batch_idxs.size() != n_rows ||
        effective_row_slots.size() != n_rows) {
        err = "verify_stage2_post_write_mask: shape/size mismatch";
        return false;
    }

    // Independently build post-batch `seq_id = 0` occupancy on `[fetch_cols, n_kv)`
    std::vector<uint8_t> seq0_occ(n_kv, static_cast<uint8_t>(0));
    std::vector<int32_t> seq0_pos(n_kv, -1);
    const auto & cells = tracker.cells();
    for (size_t j = n_kv; j < static_cast<size_t>(tracker.kv_size()); j++) {
        if (cells[j].occupied && cells[j].seq_id == 0) {
            err = "verify_stage2_post_write_mask: seq0 cell at slot=" + std::to_string(j) + " >= n_kv";
            return false;
        }
    }
    for (size_t j = fetch_cols; j < n_kv; j++) {
        if (cells[j].occupied && cells[j].seq_id == 0) {
            seq0_occ[j] = 1u;
            seq0_pos[j] = cells[j].pos;
        }
    }
    for (size_t i = 0; i < batch_idxs.size(); i++) {
        if (batch_idxs[i] < static_cast<int64_t>(fetch_cols) || static_cast<size_t>(batch_idxs[i]) >= n_kv) {
            err = "verify_stage2_post_write_mask: batch slot=" + std::to_string(batch_idxs[i]) +
                  " outside [fetch_cols, n_kv)";
            return false;
        }
        const size_t slot = static_cast<size_t>(batch_idxs[i]);
        seq0_occ[slot] = 1u;
        seq0_pos[slot] = batch_positions[i];
    }

    std::vector<uint8_t> slot_vis(fetch_slots, static_cast<uint8_t>(0));
    for (size_t r = 0; r < n_rows; r++) {
        std::fill(slot_vis.begin(), slot_vis.end(), static_cast<uint8_t>(0));
        for (uint32_t s : effective_row_slots[r]) {
            if (s >= fetch_slots) {
                err = "verify_stage2_post_write_mask: slot out of range";
                return false;
            }
            slot_vis[s] = 1u;
        }
        const uint16_t * row = readback_f16 + r * n_kv;
        // Check fetch zone [0, fetch_cols)
        for (size_t s = 0; s < static_cast<size_t>(fetch_slots); s++) {
            const uint16_t exp = (slot_vis[s] != 0u) ? kMaskFp16PosZero : kMaskFp16NegInf;
            const size_t c0 = s * static_cast<size_t>(page_tokens);
            const size_t c1 = c0 + static_cast<size_t>(page_tokens);
            for (size_t c = c0; c < c1; c++) {
                if (row[c] != exp) {
                    err = "STAGE2_MASK_VERIFY_FETCH_FAIL: row=" + std::to_string(r) +
                          " slot=" + std::to_string(s) + " col=" + std::to_string(c) +
                          " got=" + std::to_string(row[c]) + " expected=" + std::to_string(exp);
                    return false;
                }
            }
        }
        // Check untouched seq_id = 0 zone [fetch_cols, n_kv)
        const int32_t q_pos = batch_positions[r];
        for (size_t j = fetch_cols; j < n_kv; j++) {
            const bool vis = (seq0_occ[j] != 0u) && (seq0_pos[j] <= q_pos);
            const uint16_t exp = vis ? kMaskFp16PosZero : kMaskFp16NegInf;
            if (row[j] != exp) {
                err = "STAGE2_MASK_VERIFY_SEQ0_FAIL: row=" + std::to_string(r) +
                      " col=" + std::to_string(j) +
                      " got=" + std::to_string(row[j]) + " expected=" + std::to_string(exp);
                return false;
            }
        }
    }
    return true;
}

// Extract exact `visible_l*.bits` rows (`(n_prefix_pages + 7) / 8` bytes per row, LSB-first page bit)
// DIRECTLY from the post-write mask buffer + `(tracker, resident_slot_to_page)`, and cross-check
// 0-bit match against `always_pages U effective_row_pages[r]`.
inline bool extract_stage2_visible_bits_from_mask(
    const uint16_t * mask_f16,
    size_t n_kv,
    size_t n_rows,
    uint32_t n_prefix_pages,
    uint32_t fetch_slots,
    uint32_t page_tokens,
    const KvSlotTracker & tracker,
    const std::vector<int32_t> & resident_slot_to_page,
    const std::vector<int> & always_pages,
    const std::vector<std::vector<uint32_t>> & effective_row_pages,
    uint8_t * visible_bits_dst,
    size_t visible_row_bytes,
    std::string & err
) {
    const size_t exp_rb = (static_cast<size_t>(n_prefix_pages) + 7u) / 8u;
    if (!mask_f16 || !visible_bits_dst || visible_row_bytes != exp_rb ||
        n_rows == 0u || effective_row_pages.size() != n_rows ||
        resident_slot_to_page.size() != static_cast<size_t>(fetch_slots)) {
        err = "extract_stage2_visible_bits_from_mask: invalid arguments";
        return false;
    }

    // Build expected always bit-mask
    std::vector<uint8_t> exp_always_bits(exp_rb, static_cast<uint8_t>(0));
    for (int p : always_pages) {
        if (p >= 0 && static_cast<uint32_t>(p) < n_prefix_pages) {
            const size_t pu = static_cast<size_t>(p);
            exp_always_bits[pu >> 3u] |= static_cast<uint8_t>(1u << (pu & 7u));
        }
    }

    // Precompute physical slot runs for each prefix page that lives in `seq_id = 0`
    std::vector<uint8_t> page_in_seq0(n_prefix_pages, static_cast<uint8_t>(0));
    std::vector<std::vector<SlotRun>> seq0_page_runs(n_prefix_pages);
    for (uint32_t p = 0u; p < n_prefix_pages; p++) {
        uint32_t s0 = 0u;
        if (tracker.lookup_seq0_slot(static_cast<int32_t>(p * page_tokens), s0)) {
            if (!tracker.collect_page_slot_runs(p, page_tokens, seq0_page_runs[p], err)) {
                err = "extract_stage2_visible_bits_from_mask: incomplete seq0 page=" + std::to_string(p) + ": " + err;
                return false;
            }
            page_in_seq0[p] = 1u;
        }
    }

    std::vector<uint8_t> exp_row_bits(exp_rb, static_cast<uint8_t>(0));
    for (size_t r = 0; r < n_rows; r++) {
        const uint16_t * row = mask_f16 + r * n_kv;
        uint8_t * dst = visible_bits_dst + r * visible_row_bytes;
        std::memset(dst, 0, visible_row_bytes);

        // 1. Pages resident in `seq_id = 0`
        for (uint32_t p = 0u; p < n_prefix_pages; p++) {
            if (page_in_seq0[p] == 0u) continue;
            bool any_zero = false;
            bool any_neginf = false;
            for (const auto & run : seq0_page_runs[p]) {
                for (uint32_t k = 0u; k < run.count; k++) {
                    const size_t col = static_cast<size_t>(run.slot_start + k);
                    if (col >= n_kv) {
                        err = "extract_stage2_visible_bits_from_mask: seq0 slot >= n_kv";
                        return false;
                    }
                    const uint16_t v = row[col];
                    if (v == kMaskFp16PosZero) any_zero = true;
                    else if (v == kMaskFp16NegInf) any_neginf = true;
                    else {
                        err = "extract_stage2_visible_bits_from_mask: unexpected F16 value in seq0 page=" + std::to_string(p);
                        return false;
                    }
                }
            }
            if (any_zero && any_neginf) {
                err = "extract_stage2_visible_bits_from_mask: mixed 0/-inf in seq0 page=" + std::to_string(p);
                return false;
            }
            if (any_zero) {
                dst[p >> 3u] |= static_cast<uint8_t>(1u << (p & 7u));
            }
        }

        // 2. Pages resident in fetch slots `[0, fetch_slots)`
        for (uint32_t s = 0u; s < fetch_slots; s++) {
            const size_t c0 = static_cast<size_t>(s) * static_cast<size_t>(page_tokens);
            const size_t c1 = c0 + static_cast<size_t>(page_tokens);
            bool any_zero = false;
            bool any_neginf = false;
            for (size_t c = c0; c < c1; c++) {
                const uint16_t v = row[c];
                if (v == kMaskFp16PosZero) any_zero = true;
                else if (v == kMaskFp16NegInf) any_neginf = true;
                else {
                    err = "extract_stage2_visible_bits_from_mask: unexpected F16 value in fetch slot=" + std::to_string(s);
                    return false;
                }
            }
            if (any_zero && any_neginf) {
                err = "extract_stage2_visible_bits_from_mask: mixed 0/-inf in fetch slot=" + std::to_string(s);
                return false;
            }
            if (any_zero) {
                const int32_t pid = resident_slot_to_page[s];
                if (pid < 0 || static_cast<uint32_t>(pid) >= n_prefix_pages) {
                    err = "extract_stage2_visible_bits_from_mask: unmasked empty/invalid fetch slot=" + std::to_string(s);
                    return false;
                }
                const uint32_t pu = static_cast<uint32_t>(pid);
                dst[pu >> 3u] |= static_cast<uint8_t>(1u << (pu & 7u));
            }
        }

        // 3. Cross-check extracted mask bits == always_pages U effective_row_pages[r] (0-bit diff!)
        std::memcpy(exp_row_bits.data(), exp_always_bits.data(), exp_rb);
        for (uint32_t p : effective_row_pages[r]) {
            if (p >= n_prefix_pages) {
                err = "extract_stage2_visible_bits_from_mask: effective page out of range";
                return false;
            }
            exp_row_bits[p >> 3u] |= static_cast<uint8_t>(1u << (p & 7u));
        }
        if (std::memcmp(dst, exp_row_bits.data(), exp_rb) != 0) {
            err = "STAGE2_VISIBLE_DUMP_PLANNER_MISMATCH at batch row=" + std::to_string(r);
            return false;
        }
    }
    return true;
}

// Pure synthetic unit tests for Stage 2 (`fetch_text_stage.hpp`), invoked by `mini_engine --self-test`.
inline bool run_fetch_text_stage_self_tests(std::string & err) {
    // Test A: `--exclude-pages` parser (inline, `-`, Format A, Format B, invalid fail-closed)
    {
        std::vector<int> ex;
        bool from_file = false;
        if (!parse_exclude_pages_spec("2,5,10-12", 16u, ex, from_file, err) || from_file ||
            ex != (std::vector<int>{2, 5, 10, 11, 12})) {
            err = "stage2 selftest A: inline exclude-pages failed: " + err;
            return false;
        }
        if (!parse_exclude_pages_spec("-", 16u, ex, from_file, err) || !ex.empty()) {
            err = "stage2 selftest A: '-' exclude-pages failed: " + err;
            return false;
        }
        std::istringstream fa("# comment\nalways\t3,7-8\n");
        if (!parse_exclude_pages_stream(fa, 16u, "fa", ex, err) || ex != (std::vector<int>{3, 7, 8})) {
            err = "stage2 selftest A: Format A exclude-pages failed: " + err;
            return false;
        }
        std::string berr;
        if (parse_exclude_pages_spec("2,2", 16u, ex, from_file, berr) ||
            parse_exclude_pages_spec("16", 16u, ex, from_file, berr) ||
            parse_exclude_pages_spec("9-4", 16u, ex, from_file, berr)) {
            err = "stage2 selftest A: accepted invalid exclude-pages";
            return false;
        }
    }

    // Test B: Full Stage 2 planner + batch parity (`probe_batch = 1` vs `32`) +
    //         shelf-only candidate enforcement + per-row mask rewrite + post-write verify +
    //         direct-from-mask `visible.bits` extraction + fault injection!
    {
        constexpr uint32_t kPrefix = 1024u;     // 16 pages
        constexpr uint32_t kWindow = 4u;        // recent = {12, 13, 14, 15}, far = [2, 12)
        constexpr uint32_t kFetchSlots = 6u;    // 6 * 64 = 384 reserved fetch cells
        constexpr uint32_t kLayers = 4u;        // synthetic 4 layers

        // Construct deterministic tokens where each page p has a unique signature trigram `(9000+p, 8000+p, 7000+p)`
        std::vector<int32_t> prefix_tok(kPrefix);
        for (uint32_t p = 0u; p < 16u; p++) {
            for (uint32_t t = 0u; t < 64u; t++) {
                prefix_tok[static_cast<size_t>(p * 64u + t)] = static_cast<int32_t>(100u + p * 64u + t);
            }
            prefix_tok[static_cast<size_t>(p * 64u + 10u)] = static_cast<int32_t>(9000u + p);
            prefix_tok[static_cast<size_t>(p * 64u + 11u)] = static_cast<int32_t>(8000u + p);
            prefix_tok[static_cast<size_t>(p * 64u + 12u)] = static_cast<int32_t>(7000u + p);
        }

        // Scaffold = {4, 9}; evicted shelf = {2, 3, 5, 6, 7, 8, 10, 11}; exclude page 6
        std::vector<uint8_t> scaf(16u, static_cast<uint8_t>(0));
        scaf[4] = 1u;
        scaf[9] = 1u;
        const std::vector<uint32_t> evicted = {2u, 3u, 5u, 6u, 7u, 8u, 10u, 11u};
        const std::vector<int> user_excl = {6};

        ShelfRam shelf;
        if (!shelf.init(kLayers, 64u, 576u, 576u, evicted.size(), err)) return false;
        for (uint32_t pid : evicted) {
            std::vector<uint8_t> pbuf(shelf.page_bytes(), static_cast<uint8_t>(pid));
            if (!shelf.store_page(pid, pbuf.data(), pbuf.size(), err)) return false;
        }

        // Continuation tokens trigger hits on pages 2, 5, 6(excluded!), 4(scaffold!), 7, 8, 10, 11, 3
        const std::vector<int32_t> probe_tok = {
            9002, 8002, 7002,
            9005, 8005, 7005,
            9006, 8006, 7006,  // excluded -> MUST NEVER be fetched!
            9004, 8004, 7004,  // scaffold -> MUST NEVER be fetched!
            9007, 8007, 7007,
            9008, 8008, 7008,
            9010, 8010, 7010,
            9011, 8011, 7011,
            9003, 8003, 7003,
            9002, 8002, 7002
        };

        Stage2TextConfig cfg1;
        cfg1.text_m = 2;
        cfg1.text_lo = 1;
        cfg1.text_hi = 7;
        cfg1.text_cap = 4;
        cfg1.fetch_slots = kFetchSlots;
        cfg1.probe_batch_limit = 1u;

        Stage2TextConfig cfg32 = cfg1;
        cfg32.probe_batch_limit = 32u;

        std::vector<int> always1, excl1, always32, excl32;
        size_t cand1 = 0u, cand32 = 0u;
        std::vector<Stage2PlannedBatch> plans1, plans32;
        std::vector<uint16_t> loads1, loads32;

        if (!build_stage2_text_probe_plan(
                cfg1, kLayers, kWindow, prefix_tok.data(), prefix_tok.size(), 12u,
                &scaf, user_excl, shelf, probe_tok.data(), probe_tok.size(),
                always1, excl1, cand1, plans1, loads1, err) ||
            !build_stage2_text_probe_plan(
                cfg32, kLayers, kWindow, prefix_tok.data(), prefix_tok.size(), 12u,
                &scaf, user_excl, shelf, probe_tok.data(), probe_tok.size(),
                always32, excl32, cand32, plans32, loads32, err)) {
            err = "stage2 selftest B: build_stage2_text_probe_plan failed: " + err;
            return false;
        }
        if (cand1 != 7u || cand32 != 7u || plans1.size() != probe_tok.size() || plans32.size() >= plans1.size()) {
            err = "stage2 selftest B: candidate/batch counts mismatch";
            return false;
        }

        // Flatten per-row visible pages from both `probe_batch=1` and `probe_batch=32` -> MUST be 0-page diff!
        std::vector<std::vector<uint32_t>> flat1, flat32;
        for (const auto & b : plans1) {
            for (const auto & rp : b.row_pages) flat1.push_back(rp);
        }
        for (const auto & b : plans32) {
            for (const auto & rp : b.row_pages) flat32.push_back(rp);
        }
        if (flat1 != flat32) {
            err = "stage2 selftest B: probe_batch=1 vs probe_batch=32 visible pages diverged!";
            return false;
        }
        // Verify page 6 (excluded) and page 4 (scaffold) NEVER appeared, while page 2 & 5 DID appear
        bool saw_p2 = false, saw_p5 = false;
        for (const auto & rp : flat32) {
            for (uint32_t p : rp) {
                if (p == 6u || p == 4u || p == 0u || p == 1u || p >= 12u) {
                    err = "stage2 selftest B: banned/always page=" + std::to_string(p) + " leaked into fetch plan!";
                    return false;
                }
                if (p == 2u) saw_p2 = true;
                if (p == 5u) saw_p5 = true;
            }
        }
        if (!saw_p2 || !saw_p5) {
            err = "stage2 selftest B: expected hits on shelf pages 2 and 5 did not occur";
            return false;
        }

        // Verify per-row mask rewrite + post-write verify + `visible.bits` extraction on `plans32[0]`
        KvSlotTracker tr;
        const uint32_t kv_sz = 1280u;
        const uint32_t fetch_toks = kFetchSlots * 64u;  // 384
        if (!tr.init(kv_sz, fetch_toks, err)) return false;
        // Reserve [0, 384) on seq_id = 1
        {
            std::vector<int32_t> pos(fetch_toks);
            for (uint32_t i = 0; i < fetch_toks; i++) pos[i] = static_cast<int32_t>(i);
            std::vector<int64_t> pred;
            if (!tr.predict_find_slot(fetch_toks, pred, err) ||
                !tr.verify_and_commit_batch(1, pos, pred, pred, err)) return false;
        }
        // Place always pages {0,1,4,9,12,13,14,15} (512 tokens) into seq_id = 0
        for (int ap : always32) {
            std::vector<int32_t> pos(64);
            for (int32_t t = 0; t < 64; t++) pos[static_cast<size_t>(t)] = ap * 64 + t;
            std::vector<int64_t> pred;
            if (!tr.predict_find_slot(64u, pred, err) ||
                !tr.verify_and_commit_batch(0, pos, pred, pred, err)) return false;
        }
        // Simulate batch 0 of `plans32`
        const auto & b0 = plans32[0];
        std::vector<int32_t> bpos(b0.batch_size);
        for (size_t r = 0; r < b0.batch_size; r++) bpos[r] = static_cast<int32_t>(kPrefix + r);
        std::vector<int64_t> bpred;
        if (!tr.predict_find_slot(static_cast<uint32_t>(b0.batch_size), bpred, err)) return false;

        std::vector<int32_t> resident(kFetchSlots, -1);
        for (const auto & ld : b0.loads) resident[ld.slot] = static_cast<int32_t>(ld.page);

        // Build clean pre-write mask [b0.batch_size, kv_sz]
        std::vector<uint16_t> mask(b0.batch_size * kv_sz, kMaskFp16NegInf);
        for (size_t r = 0; r < b0.batch_size; r++) {
            for (size_t j = fetch_toks; j < kv_sz; j++) {
                if (tr.cells()[j].occupied && tr.cells()[j].seq_id == 0) {
                    mask[r * kv_sz + j] = kMaskFp16PosZero;
                }
            }
            for (size_t k = 0; k <= r; k++) {
                mask[r * kv_sz + static_cast<size_t>(bpred[k])] = kMaskFp16PosZero;
            }
        }
        const auto orig_seq0_snapshot = mask;

        if (!tr.verify_against_kq_mask_pre_commit(mask.data(), kv_sz, 0, bpos, bpred, err)) {
            err = "stage2 selftest B: pre-write clean mask failed: " + err;
            return false;
        }

        bool did_mod = false;
        Stage2MaskProbePoint pfirst, plast;
        if (!apply_stage2_fetch_mask_rows(
                mask.data(), kv_sz, b0.batch_size, kFetchSlots, 64u,
                b0.row_slots, did_mod, pfirst, plast, err) ||
            !did_mod) {
            err = "stage2 selftest B: apply_stage2_fetch_mask_rows failed: " + err;
            return false;
        }
        // Verify seq_id = 0 columns [fetch_toks, kv_sz) are 100% untouched!
        for (size_t r = 0; r < b0.batch_size; r++) {
            if (std::memcmp(
                    mask.data() + r * kv_sz + fetch_toks,
                    orig_seq0_snapshot.data() + r * kv_sz + fetch_toks,
                    (kv_sz - fetch_toks) * sizeof(uint16_t)) != 0) {
                err = "stage2 selftest B: seq_id=0 region was modified!";
                return false;
            }
        }
        if (!verify_stage2_post_write_mask(
                mask.data(), mask.data(), kv_sz, b0.batch_size, kFetchSlots, 64u,
                tr, bpos, bpred, b0.row_slots, err)) {
            err = "stage2 selftest B: verify_stage2_post_write_mask failed: " + err;
            return false;
        }
        // 1-cell tamper in fetch zone AND 1-cell tamper in seq0 zone MUST both fail closed!
        {
            auto bad_m = mask;
            bad_m[pfirst.row * kv_sz + pfirst.col] = kMaskFp16NegInf;
            std::string terr;
            if (verify_stage2_post_write_mask(
                    bad_m.data(), bad_m.data(), kv_sz, b0.batch_size, kFetchSlots, 64u,
                    tr, bpos, bpred, b0.row_slots, terr)) {
                err = "stage2 selftest B: missed fetch-zone 1-cell tamper";
                return false;
            }
            auto bad_s0 = mask;
            bad_s0[0u * kv_sz + fetch_toks] = kMaskFp16NegInf;
            if (verify_stage2_post_write_mask(
                    bad_s0.data(), bad_s0.data(), kv_sz, b0.batch_size, kFetchSlots, 64u,
                    tr, bpos, bpred, b0.row_slots, terr)) {
                err = "stage2 selftest B: missed seq0-zone 1-cell tamper";
                return false;
            }
        }
        // Extract visible.bits directly from rewritten mask and check 0-bit match + neighbor fault selection
        std::vector<uint8_t> vis_bits(b0.batch_size * 2u, 0u);  // (16+7)/8 = 2 bytes/row
        if (!extract_stage2_visible_bits_from_mask(
                mask.data(), kv_sz, b0.batch_size, 16u, kFetchSlots, 64u,
                tr, resident, always32, b0.row_pages, vis_bits.data(), 2u, err)) {
            err = "stage2 selftest B: extract_stage2_visible_bits_from_mask failed: " + err;
            return false;
        }
        uint32_t alt_p = 0u;
        if (!choose_fault_neighbor_shelf_page(shelf, 2u, alt_p, err) || alt_p != 3u) {
            err = "stage2 selftest B: fault neighbor selection mismatch";
            return false;
        }
    }

    // Test C: Load statistics (exact dyadic numbers: {0, 16, 32, 48, 64} -> mean=32, p50=32, p95=60.8?
    // Use exact integer/dyadic 5-point {0, 16, 32, 48, 80} -> pos(50%)=2 -> 32.0, pos(75%)=3 -> 48.0,
    // and 21-element {0, 1, ..., 20} -> pos(95%) = 0.95 * 20 = 19.0 exact -> 19.0!)
    {
        std::vector<uint16_t> loads21(21u);
        for (size_t i = 0; i < 21u; i++) loads21[i] = static_cast<uint16_t>(i * 16u);
        const auto st = summarize_stage2_loads(loads21, 0u);
        if (st.count != 21u || st.total != 210ull * 16ull ||
            st.mean != 160.0 || st.p50 != 160.0 || st.p95 != 304.0 || st.max_val != 320u) {
            err = "stage2 selftest C: summarize_stage2_loads exact value mismatch";
            return false;
        }
        const auto st_empty = summarize_stage2_loads(loads21, 257u);
        if (st_empty.count != 0u || st_empty.total != 0ull) {
            err = "stage2 selftest C: steady-state empty slice mismatch";
            return false;
        }
    }

    return true;
}

}  // namespace x15_mini
