#pragma once

// Mini-engine Stage 4: Single Prefill, Multi-Question Ask Stage (`ask_stage.hpp`)
//
//
// Responsibilities:
//   1. Strict `--ask-file` parser (8-column, 9-column, or 10-column TSV;
//      `#` comments skipped; optional header line supported; fail-closed on malformed rows,
//      duplicate IDs, out-of-range pages, invalid max_new/temperature/top_p/search/pos_gap).
//   2. Shared Stage 3 & Stage 4 1-token pool step helper (`execute_pool_single_token_step`),
//      ensuring 0-bit parity for Stage 3 when `--ask-file` is omitted and identical per-token
//      retrieval / causality / K/V spot-check / mask-audit semantics across both stages.
//   3. Exact post-prefill baseline capture & diff-based GPU pool + 48-GDN recurrent + KV tail +
//      TextPageIndex restoration (`capture_ask_baseline` / `restore_ask_baseline`), enforcing the
//      mandatory order:
//        (a) `llama_synchronize(ctx)`
//        (b) Diff-copy changed `(layer, slot)` pages from `ShelfRam` -> GPU & restore `PoolPlanner`
//        (c) `llama_state_seq_set_data_ext(..., 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)` FIRST
//        (d) `llama_memory_seq_rm(mem, 0, P0, -1)` + `KvSlotTracker` tail trim SECOND
//        (e) `TextPageIndex::truncate_tokens(P0)`
//        (f) Scheduled restore verification (restores #1, #2, and final): recurrent SHA-256,
//            up to 64 restored GPU K/V slots vs `ShelfRam`, `seq_pos_max == P0 - 1`, planner invariants.
//   4. Intentional fault hooks (`--fault ask-skip-slot`, `--fault ask-skip-recurrent`) guaranteed
//      caught by restore verification -> exit 2.
//   5. Per-question (`--ask-limit-s`, default 120s) and global (`--time-limit-s`) timeout checks
//      writing all completed questions to `ask.json` and exiting 4.
//   6. JSON serializer (`build_ask_json`, schema `X15-ASK-v1`) and pure synthetic Stage 4 self-tests.

#include <llama.h>
#include <ggml.h>
#include <ggml-backend.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <istream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "gen_loop.hpp"
#include "pool_stage.hpp"

namespace x15_mini {

constexpr double kDefaultAskLimitSeconds = 120.0;
constexpr size_t kAskRestoreMaxVerifySlots = 64u;

struct AskQuestionSpec {
    std::string id;
    std::vector<int32_t> prompt_tokens;
    std::vector<int32_t> answer_tokens;     // empty iff generation mode (`-` in TSV)
    std::vector<uint32_t> preload_pages;    // sorted unique pages in `[0, prefix_pages)`
    size_t max_new = 0u;                    // 0 in scoring mode; >= 1 in generation mode
    uint64_t seed = 0ull;
    double temperature = 0.0;
    double top_p = 1.0;
    std::string search_spec = "default";    // "default"|"none"|"text"|"attn"|"text+attn"
    PoolSearchMode effective_search = PoolSearchMode::kNone;
    uint64_t pos_gap = 0ull;                // optional 10th column (default 0)
    bool pos_squeeze = true;                // optional 11th column (1=on default, 0=off)
    bool has_pos_squeeze_col = false;       // true iff TSV had 11 columns

    bool is_generation() const noexcept { return answer_tokens.empty(); }

    size_t max_decode_tokens() const noexcept {
        const size_t tail = is_generation()
            ? ((max_new > 0u) ? (max_new - 1u) : 0u)
            : ((answer_tokens.size() > 0u) ? (answer_tokens.size() - 1u) : 0u);
        return prompt_tokens.size() + tail;
    }

    // lower bound term: prompt + answer (score) or prompt + max_new (gen).
    size_t total_question_answer_tokens() const noexcept {
        return prompt_tokens.size() + (is_generation() ? max_new : answer_tokens.size());
    }
};

struct AskPoolDiffSlot {
    uint32_t layer = 0u;
    uint32_t slot = 0u;
    int32_t base_page = -1;
    int32_t cur_page = -1;
};

struct AskFaultState {
    bool injected = false;
    std::string kind;
    int32_t layer = -1;
    int32_t slot = -1;
    int32_t base_page = -1;
    int32_t alt_page = -1;
};

struct AskBaselineState {
    bool captured = false;
    uint64_t prefix_tokens = 0ull;
    uint32_t cur_far = 0u;
    uint32_t active_pool_slots = 0u;
    uint64_t step_id = 0ull;
    size_t text_token_count = 0u;
    bool has_text_index = false;
    std::vector<uint8_t> rec_buf;
    std::string rec_sha256;
    std::string shelf_sha256;
    std::string prefill_logits_sha256;
    pool::PoolPlanner planner;
    std::vector<int32_t> residency;
    std::vector<uint8_t> is_pinned;
    std::vector<uint8_t> attn_exclude_mask;
    // pre-question Pq and on/off switch restored before & at end of `restore_ask_baseline`.
    int64_t base_pq = 0LL;
    bool base_squeeze_active = false;
};

struct AskRestoreOutcome {
    uint64_t restored_slots = 0ull;
    double restore_seconds = 0.0;
    bool restore_checked = false;
    uint64_t verified_slots_count = 0ull;
};

struct AskQuestionResult {
    std::string id;
    std::string mode;               // "score" | "gen"
    std::string search;             // resolved effective mode: "none"|"text"|"attn"|"text+attn"
    std::string search_spec;        // raw column 9: "default"|"none"|"text"|"attn"|"text+attn"
    size_t n_prompt = 0u;
    size_t n_answer = 0u;           // answer_tokens.size() in score mode; 0 in gen mode
    size_t n_generated = 0u;        // 0 in score mode; gen_tokens.size() in gen mode
    size_t n_decoded_rows = 0u;     // length of `ask\<id>.loads.u16` & rows of `ask\<id>.residency.u16`
    size_t max_new = 0u;
    uint64_t seed = 0ull;
    double temperature = 0.0;
    double top_p = 1.0;
    uint64_t pos_gap = 0ull;        // position gap applied to this question
    bool pos_squeeze = true;        // emitted in ask.json ONLY when squeeze is enabled
    int64_t pos_max_after = -1;     // `llama_memory_seq_pos_max(mem, 0)` after final decoded token
    bool has_pos_max_after = false;

    // Scoring mode results
    bool has_answer_scores = false;
    bool all_rank1 = false;
    std::vector<double> answer_nll;
    double answer_mean_nll = 0.0;
    std::string answer_nll_sha256;
    std::vector<int> answer_top1;

    // Generation mode results
    bool has_gen_output = false;
    std::vector<int32_t> gen_tokens;
    std::string gen_text;
    std::string stop_reason;
    bool has_stop_string = false;
    std::string stop_string;
    std::string gen_json_file;
    std::string gen_json_sha256;

    // Preload & transfer stats
    uint64_t preload_pages_requested = 0ull;
    uint64_t preload_recent_skipped = 0ull;
    uint64_t preload_loads = 0ull;
    uint64_t loads_total = 0ull;
    double loads_mean = 0.0;
    std::string loads_file;
    std::string loads_sha256;

    // Optional residency dump
    std::string residency_file;
    std::string residency_sha256;
    uint64_t residency_rows = 0ull;
    uint32_t residency_layers = 0u;
    uint32_t residency_slots = 0u;

    // Per-token timing table (`ask\<id>.ms.f32`, [n_decoded_rows, 5], float32 ms)
    std::string ms_file;
    std::string ms_sha256;

    // Per-question timing breakdown (audit time reported separately)
    double total_seconds = 0.0;
    double preload_seconds = 0.0;
    double search_seconds = 0.0;
    double copy_seconds = 0.0;
    double compute_seconds = 0.0;
    double q_read_seconds = 0.0;
    double sample_seconds = 0.0;
    double audit_seconds = 0.0;
    double first_word_seconds = 0.0;
    double words_per_second = 0.0;

    // `--mtp-draft N`: drafting by the NextN head in generation mode
    bool has_mtp = false;
    uint64_t mtp_rounds = 0ull;         // computations of the main model after the prompt
    uint64_t mtp_drafted = 0ull;        // drafted words
    uint64_t mtp_accepted = 0ull;       // drafted words that were really written
    double mtp_head_seconds = 0.0;      // time of the head (inside compute_seconds)
    uint64_t mtp_text_rounds = 0ull;    // rounds whose drafts were copied from the text
    uint64_t mtp_text_drafted = 0ull;
    uint64_t mtp_text_accepted = 0ull;
    uint64_t mtp_loose = 0ull;          // words taken although another word was better

    // Pre-question restore stats
    uint64_t restored_slots = 0ull;
    double restore_seconds = 0.0;
    bool restore_checked = false;
};

struct AskSessionReport {
    std::string status = "completed";   // "completed" | "timeout"
    bool timed_out = false;
    std::string timeout_reason;

    uint32_t pool_pages = 0u;
    uint32_t window_pages = 0u;
    std::string default_search;
    uint64_t prefix_tokens = 0ull;
    uint32_t n_layers = 0u;

    std::string ask_file;
    std::string ask_file_sha256;
    std::string ask_stops_file;
    std::string ask_stops_sha256;
    double ask_limit_s = kDefaultAskLimitSeconds;
    bool ask_batch_nosearch = false;    // `--ask-batch-nosearch 0|1`
    int32_t ask_top_k = 0;              // `--ask-top-k` (0 = disabled)
    double ask_min_p = 0.0;             // `--ask-min-p` (0 = disabled)
    double ask_presence_penalty = 0.0;  // `--ask-presence-penalty` (0 = disabled)
    bool emit_pos_squeeze = false;      // emit per-question `pos_squeeze` ONLY when active
    int32_t mtp_draft = 0;              // `--mtp-draft` (emitted ONLY when > 0)

    std::string baseline_recurrent_sha256;
    std::string baseline_shelf_sha256;
    std::string baseline_prefill_logits_sha256;

    size_t total_questions = 0u;
    uint64_t restores_total = 0ull;
    uint64_t restores_checked = 0ull;
    double ask_seconds = 0.0;

    std::vector<AskQuestionResult> questions;
};

namespace ask_detail {

inline bool is_safe_ask_id(const std::string & s) noexcept {
    if (s.empty() || s.size() > 64u) return false;
    for (const unsigned char ch : s) {
        const bool ok = (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
                        (ch >= '0' && ch <= '9') || ch == '_' || ch == '-';
        if (!ok) return false;
    }
    return true;
}

inline std::string to_lower_ascii(std::string s) {
    for (char & c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return s;
}

inline bool parse_comma_i32_tokens(
    const std::string & raw,
    const std::string & label,
    std::vector<int32_t> & out,
    std::string & err
) {
    out.clear();
    const std::string s = x13_gen::detail::trim_ascii_ws(raw);
    if (s.empty() || s == "-") {
        err = "empty token list in " + label;
        return false;
    }
    size_t pos = 0u;
    while (pos <= s.size()) {
        const size_t comma = s.find(',', pos);
        const std::string item = x13_gen::detail::trim_ascii_ws(
            (comma == std::string::npos) ? s.substr(pos) : s.substr(pos, comma - pos));
        uint64_t val = 0ull;
        if (!x13_gen::detail::parse_u64_strict(item, val) ||
            val > static_cast<uint64_t>((std::numeric_limits<int32_t>::max)())) {
            err = "invalid non-negative int32 token '" + item + "' in " + label;
            out.clear();
            return false;
        }
        out.push_back(static_cast<int32_t>(val));
        if (comma == std::string::npos) break;
        pos = comma + 1u;
    }
    if (out.empty()) {
        err = "empty token list in " + label;
        return false;
    }
    return true;
}

inline bool parse_ask_pages_field(
    const std::string & raw,
    size_t total_prefix_pages,
    const std::string & label,
    std::vector<uint32_t> & out,
    std::string & err
) {
    out.clear();
    const std::string s = x13_gen::detail::trim_ascii_ws(raw);
    if (s.empty()) {
        err = "empty pages field (use '-' for none) in " + label;
        return false;
    }
    if (s == "-") {
        return true;
    }
    if (total_prefix_pages == 0u) {
        err = "non-empty pages field with prefix_pages=0 in " + label;
        return false;
    }

    std::vector<uint8_t> seen(total_prefix_pages, static_cast<uint8_t>(0));
    size_t pos = 0u;
    while (pos <= s.size()) {
        const size_t comma = s.find(',', pos);
        const std::string item = x13_gen::detail::trim_ascii_ws(
            (comma == std::string::npos) ? s.substr(pos) : s.substr(pos, comma - pos));
        if (item.empty()) {
            err = "empty page entry in " + label;
            out.clear();
            return false;
        }
        const size_t dash = item.find('-');
        uint64_t lo = 0ull, hi = 0ull;
        if (dash == std::string::npos) {
            if (!x13_gen::detail::parse_u64_strict(item, lo)) {
                err = "invalid page_id '" + item + "' in " + label;
                out.clear();
                return false;
            }
            hi = lo;
        } else {
            if (item.find('-', dash + 1u) != std::string::npos) {
                err = "malformed page range '" + item + "' in " + label;
                out.clear();
                return false;
            }
            const std::string a = x13_gen::detail::trim_ascii_ws(item.substr(0, dash));
            const std::string b = x13_gen::detail::trim_ascii_ws(item.substr(dash + 1u));
            if (!x13_gen::detail::parse_u64_strict(a, lo) ||
                !x13_gen::detail::parse_u64_strict(b, hi) ||
                hi < lo) {
                err = "invalid/reversed page range '" + item + "' in " + label;
                out.clear();
                return false;
            }
        }
        if (hi >= static_cast<uint64_t>(total_prefix_pages)) {
            err = "page_id=" + std::to_string(hi) + " >= prefix_pages=" +
                  std::to_string(total_prefix_pages) + " in " + label;
            out.clear();
            return false;
        }
        for (uint64_t p = lo; p <= hi; p++) {
            const size_t pu = static_cast<size_t>(p);
            if (seen[pu] != 0u) {
                err = "duplicate/overlapping page_id=" + std::to_string(p) + " in " + label;
                out.clear();
                return false;
            }
            seen[pu] = 1u;
        }
        if (comma == std::string::npos) break;
        pos = comma + 1u;
    }

    for (size_t p = 0u; p < total_prefix_pages; p++) {
        if (seen[p] != 0u) {
            out.push_back(static_cast<uint32_t>(p));
        }
    }
    return true;
}

inline std::vector<std::string> split_tabs_trimmed(const std::string & line) {
    std::vector<std::string> cols;
    size_t pos = 0u;
    while (pos <= line.size()) {
        const size_t tab = line.find('\t', pos);
        const std::string part = (tab == std::string::npos) ? line.substr(pos) : line.substr(pos, tab - pos);
        cols.push_back(x13_gen::detail::trim_ascii_ws(part));
        if (tab == std::string::npos) break;
        pos = tab + 1u;
    }
    return cols;
}

}  // namespace ask_detail

// ---------------------------------------------------------------------------
// Helper: Batching Decision & Slice Planner for `search=none` Questions
// ---------------------------------------------------------------------------

inline bool should_batch_ask_question(bool ask_batch_nosearch, PoolSearchMode effective_search) noexcept {
    return ask_batch_nosearch && (effective_search == PoolSearchMode::kNone);
}

struct AskBatchSlice {
    size_t offset = 0u;
    size_t count = 0u;
    bool is_last = false;
    // First index `j` inside `[0, count)` that needs `logits = 1` (`count` if no logits needed in slice).
    size_t logits_start_in_slice = 0u;
};

// Partition `total_decode_tokens` into contiguous slices of size `<= batch_size`, marking
// `logits = 1` for every global row `>= logits_from_row`.
inline bool plan_ask_nosearch_batches(
    size_t total_decode_tokens,
    size_t batch_size,
    size_t logits_from_row,
    std::vector<AskBatchSlice> & out,
    std::string & err
) {
    out.clear();
    err.clear();
    if (batch_size == 0u) {
        err = "plan_ask_nosearch_batches: batch_size must be > 0";
        return false;
    }
    for (size_t off = 0u; off < total_decode_tokens; off += batch_size) {
        const size_t n = (std::min)(batch_size, total_decode_tokens - off);
        AskBatchSlice sl;
        sl.offset = off;
        sl.count = n;
        sl.is_last = (off + n == total_decode_tokens);
        if (logits_from_row <= off) {
            sl.logits_start_in_slice = 0u;
        } else if (logits_from_row >= off + n) {
            sl.logits_start_in_slice = n;
        } else {
            sl.logits_start_in_slice = logits_from_row - off;
        }
        out.push_back(sl);
    }
    return true;
}

// Validate position bound: `prefix + pos_gap + max_decode_tokens <= INT32_MAX` (no int32 overflow).
inline bool validate_ask_pos_gap_bound(
    uint64_t prefix_tokens,
    uint64_t pos_gap,
    size_t max_decode_tokens,
    const std::string & q_id,
    std::string & err
) {
    const uint64_t kMaxPos = static_cast<uint64_t>((std::numeric_limits<int32_t>::max)());
    if (prefix_tokens > kMaxPos || pos_gap > kMaxPos ||
        static_cast<uint64_t>(max_decode_tokens) > kMaxPos ||
        pos_gap > kMaxPos - prefix_tokens ||
        static_cast<uint64_t>(max_decode_tokens) > kMaxPos - prefix_tokens - pos_gap) {
        err = "ASK_POS_GAP_OVERFLOW: question '" + q_id + "' prefix(" + std::to_string(prefix_tokens) +
              ") + pos_gap(" + std::to_string(pos_gap) + ") + len(" + std::to_string(max_decode_tokens) +
              ") exceeds INT32_MAX";
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Strict `--ask-file` Parser (supports 8-col, 9-col, 10-col TSV)
// ---------------------------------------------------------------------------

inline bool parse_ask_tsv_stream(
    std::istream & in,
    size_t total_prefix_pages,
    PoolSearchMode default_search_mode,
    const std::string & source_label,
    std::vector<AskQuestionSpec> & out,
    std::string & err
) {
    out.clear();
    err.clear();

    std::unordered_set<std::string> seen_ids_lower;
    std::string line;
    size_t lineno = 0u;
    size_t expected_cols = 0u;
    bool checked_header = false;

    while (std::getline(in, line)) {
        lineno++;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        for (unsigned char ch : line) {
            if (ch > 0x7fu) {
                err = "ask_file must be ASCII (" + source_label + ":" + std::to_string(lineno) + ")";
                out.clear();
                return false;
            }
        }
        const size_t first_ns = line.find_first_not_of(" \t");
        if (first_ns == std::string::npos) continue;
        if (line[first_ns] == '#') continue;

        const std::vector<std::string> cols = ask_detail::split_tabs_trimmed(line);
        const std::string row_label = source_label + ":" + std::to_string(lineno);
        if (cols.size() != 8u && cols.size() != 9u && cols.size() != 10u && cols.size() != 11u) {
            err = "ask_file expects 8, 9, 10, or 11 tab-separated columns (got=" +
                  std::to_string(cols.size()) + ") (" + row_label + ")";
            out.clear();
            return false;
        }
        if (expected_cols == 0u) {
            expected_cols = cols.size();
        } else if (cols.size() != expected_cols) {
            err = "ask_file inconsistent column count (got=" + std::to_string(cols.size()) +
                  ", expected=" + std::to_string(expected_cols) + ") (" + row_label + ")";
            out.clear();
            return false;
        }

        // Optional header row on first active line
        if (!checked_header) {
            checked_header = true;
            if (cols[0] == "id" && cols[1] == "prompt_tokens") {
                const bool hdr_ok =
                    (cols[2] == "answer_tokens") &&
                    (cols[3] == "pages") &&
                    (cols[4] == "max_new") &&
                    (cols[5] == "seed") &&
                    (cols[6] == "temperature") &&
                    (cols[7] == "top_p") &&
                    (cols.size() < 9u || cols[8] == "search") &&
                    (cols.size() < 10u || cols[9] == "pos_gap") &&
                    (cols.size() < 11u || cols[10] == "pos_squeeze");
                if (!hdr_ok) {
                    err = "ask_file malformed header row (" + row_label + ")";
                    out.clear();
                    return false;
                }
                continue;
            }
        }

        AskQuestionSpec q;
        q.id = cols[0];
        if (!ask_detail::is_safe_ask_id(q.id)) {
            err = "ask_file unsafe/invalid question id '" + q.id + "' (" + row_label + ")";
            out.clear();
            return false;
        }
        const std::string id_lo = ask_detail::to_lower_ascii(q.id);
        if (!seen_ids_lower.insert(id_lo).second) {
            err = "ask_file duplicate question id (case-insensitive) '" + q.id + "' (" + row_label + ")";
            out.clear();
            return false;
        }

        if (!ask_detail::parse_comma_i32_tokens(cols[1], "prompt_tokens (" + row_label + ")", q.prompt_tokens, err)) {
            out.clear();
            return false;
        }

        if (cols[2] != "-") {
            if (!ask_detail::parse_comma_i32_tokens(cols[2], "answer_tokens (" + row_label + ")", q.answer_tokens, err)) {
                out.clear();
                return false;
            }
        }

        if (!ask_detail::parse_ask_pages_field(
                cols[3], total_prefix_pages, "pages (" + row_label + ")", q.preload_pages, err)) {
            out.clear();
            return false;
        }

        uint64_t max_new_u64 = 0ull;
        if (!x13_gen::detail::parse_u64_strict(cols[4], max_new_u64) ||
            max_new_u64 > static_cast<uint64_t>((std::numeric_limits<size_t>::max)())) {
            err = "ask_file invalid max_new '" + cols[4] + "' (" + row_label + ")";
            out.clear();
            return false;
        }
        q.max_new = static_cast<size_t>(max_new_u64);
        if (q.is_generation()) {
            if (q.max_new == 0u) {
                err = "ask_file generation question (answer_tokens='-') requires max_new >= 1 (" + row_label + ")";
                out.clear();
                return false;
            }
        } else {
            if (q.max_new != 0u) {
                err = "ask_file scoring question (answer_tokens present) requires max_new == 0 (got=" +
                      std::to_string(q.max_new) + ") (" + row_label + ")";
                out.clear();
                return false;
            }
        }

        if (!x13_gen::detail::parse_u64_strict(cols[5], q.seed)) {
            err = "ask_file invalid uint64 seed '" + cols[5] + "' (" + row_label + ")";
            out.clear();
            return false;
        }
        if (!x13_gen::detail::parse_finite_double_strict(cols[6], q.temperature) || q.temperature < 0.0) {
            err = "ask_file invalid temperature (must be finite >= 0) '" + cols[6] + "' (" + row_label + ")";
            out.clear();
            return false;
        }
        if (!x13_gen::detail::parse_finite_double_strict(cols[7], q.top_p) ||
            q.top_p <= 0.0 || q.top_p > 1.0) {
            err = "ask_file invalid top_p (must be finite in (0, 1]) '" + cols[7] + "' (" + row_label + ")";
            out.clear();
            return false;
        }

        if (cols.size() == 8u || cols[8] == "default") {
            q.search_spec = "default";
            q.effective_search = default_search_mode;
        } else {
            PoolSearchMode parsed_m = PoolSearchMode::kNone;
            if (!parse_pool_search_mode(cols[8], parsed_m)) {
                err = "ask_file invalid search column '" + cols[8] +
                      "' (expected default|none|text|attn|text+attn) (" + row_label + ")";
                out.clear();
                return false;
            }
            q.search_spec = cols[8];
            q.effective_search = parsed_m;
        }

        if (cols.size() >= 10u) {
            uint64_t gap_u64 = 0ull;
            if (!x13_gen::detail::parse_u64_strict(cols[9], gap_u64) ||
                gap_u64 > static_cast<uint64_t>((std::numeric_limits<int32_t>::max)())) {
                err = "ask_file invalid pos_gap (must be non-negative int32) '" + cols[9] +
                      "' (" + row_label + ")";
                out.clear();
                return false;
            }
            q.pos_gap = gap_u64;
        } else {
            q.pos_gap = 0ull;
        }

        if (cols.size() == 11u) {
            if (cols[10] != "0" && cols[10] != "1") {
                err = "ask_file invalid pos_squeeze column (expected 0 or 1) '" + cols[10] +
                      "' (" + row_label + ")";
                out.clear();
                return false;
            }
            q.pos_squeeze = (cols[10] == "1");
            q.has_pos_squeeze_col = true;
        } else {
            q.pos_squeeze = true;
            q.has_pos_squeeze_col = false;
        }

        out.push_back(std::move(q));
    }

    if (out.empty()) {
        err = "ask_file contains 0 question rows (" + source_label + ")";
        return false;
    }
    return true;
}

inline bool parse_ask_tsv_file(
    const std::string & path,
    size_t total_prefix_pages,
    PoolSearchMode default_search_mode,
    std::vector<AskQuestionSpec> & out,
    std::string & err
) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "cannot open --ask-file: " + path;
        return false;
    }
    return parse_ask_tsv_stream(f, total_prefix_pages, default_search_mode, path, out, err);
}

// ---------------------------------------------------------------------------
// `--ask-stdin 1`: one question per stdin line, with the same columns as `--ask-file`
// ---------------------------------------------------------------------------

struct AskStdinLimits {
    size_t total_prefix_pages = 0u;
    PoolSearchMode default_search = PoolSearchMode::kNone;
    uint64_t prefix_tokens = 0ull;
    uint64_t max_cells = 0ull;     // `--ask-max-cells`: room reserved for one question and its answer
    int32_t n_vocab = 0;
    bool text_ready = false;       // the text index was prepared at start
    bool attn_ready = false;       // the attention index was prepared at start
    bool squeeze_on = false;       // `--pos-squeeze-max` is active
    // Room for `pages` (they stay pinned while one question runs, so they must fit beside the scaffold)
    uint32_t pool_pages = 0u;      // page slots per layer
    uint32_t cur_far = 0u;         // pages from here on belong to the recent window and are never preloaded
    const std::vector<uint8_t> * base_pinned = nullptr;  // 1 = pinned for the whole run (scaffold)
    uint32_t text_m = 0u;          // pages that one word step can bring in by text search
    uint32_t attn_m = 0u;          // pages that one word step can bring in by attention search
    int32_t mtp_draft = 0;         // `--mtp-draft`: written answers must use search=none when > 0
};

// Names that Windows keeps for devices: a file `NUL.gen.json` cannot be created.
inline bool is_windows_device_name(const std::string & lower) noexcept {
    if (lower == "con" || lower == "prn" || lower == "aux" || lower == "nul") return true;
    return lower.size() == 4u && (lower.compare(0u, 3u, "com") == 0 || lower.compare(0u, 3u, "lpt") == 0) &&
           lower[3] >= '0' && lower[3] <= '9';
}

// Reads one line of at most `max_len` characters. The rest of a longer line is skipped and `too_long` is set.
// `false` = end of input with nothing read.
constexpr size_t kAskStdinMaxLine = 4u * 1024u * 1024u;
inline bool read_line_limited(std::istream & in, size_t max_len, std::string & out, bool & too_long) {
    out.clear();
    too_long = false;
    std::streambuf * sb = in.rdbuf();
    bool any = false;
    for (;;) {
        const int c = sb->sbumpc();
        if (c == std::char_traits<char>::eof()) {
            in.setstate(any ? std::ios::eofbit : (std::ios::eofbit | std::ios::failbit));
            return any;
        }
        any = true;
        if (c == '\n') return true;
        if (out.size() < max_len) {
            out.push_back(static_cast<char>(c));
        } else {
            too_long = true;
        }
    }
}

// Checks one stdin line. On `false` the line is refused, `err` says why, and nothing was changed.
inline bool accept_ask_stdin_line(
    const std::string & line,
    const AskStdinLimits & lim,
    std::unordered_set<std::string> & seen_ids_lower,
    AskQuestionSpec & out,
    std::string & err
) {
    std::istringstream one(line);
    std::vector<AskQuestionSpec> rows;
    if (!parse_ask_tsv_stream(one, lim.total_prefix_pages, lim.default_search, "stdin", rows, err)) {
        return false;
    }
    if (rows.size() != 1u) {
        err = "one stdin line must hold exactly one question";
        return false;
    }
    AskQuestionSpec & q = rows[0];
    const std::string id_lo = ask_detail::to_lower_ascii(q.id);
    if (is_windows_device_name(id_lo)) {
        err = "question id '" + q.id + "' is a Windows device name";
        return false;
    }
    if (seen_ids_lower.count(id_lo) != 0u) {
        err = "question id '" + q.id + "' was already used in this run";
        return false;
    }
    if (q.max_new > static_cast<size_t>((std::numeric_limits<int32_t>::max)())) {
        err = "question '" + q.id + "': max_new " + std::to_string(q.max_new) + " is too large";
        return false;
    }
    const uint64_t need = static_cast<uint64_t>(q.prompt_tokens.size()) +
        static_cast<uint64_t>(q.is_generation() ? q.max_new : q.answer_tokens.size());
    if (need > lim.max_cells) {
        err = "question '" + q.id + "' needs " + std::to_string(need) +
              " tokens (question + answer) but --ask-max-cells is " + std::to_string(lim.max_cells);
        return false;
    }
    for (const std::vector<int32_t> * v : {&q.prompt_tokens, &q.answer_tokens}) {
        for (int32_t tid : *v) {
            if (tid < 0 || tid >= lim.n_vocab) {
                err = "question '" + q.id + "' has a token outside the vocabulary: " + std::to_string(tid);
                return false;
            }
        }
    }
    if (pool_search_uses_text(q.effective_search) && !lim.text_ready) {
        err = "question '" + q.id + "' asks for text search, which was not prepared (see --search)";
        return false;
    }
    if (pool_search_uses_attn(q.effective_search) && !lim.attn_ready) {
        err = "question '" + q.id + "' asks for attention search, which was not prepared (see --search)";
        return false;
    }
    if (lim.mtp_draft > 0 && q.is_generation() && q.effective_search != PoolSearchMode::kNone) {
        err = "--mtp-draft > 0: question '" + q.id + "' must use search=none";
        return false;
    }
    {
        uint64_t pinned = 0ull;
        if (lim.base_pinned != nullptr) {
            for (size_t p = 0u; p < lim.base_pinned->size() && p < lim.cur_far; p++) {
                if ((*lim.base_pinned)[p] != 0u) pinned++;
            }
        }
        uint64_t fresh = 0ull;  // `preload_pages` is sorted and unique
        for (uint32_t pid : q.preload_pages) {
            if (pid >= lim.cur_far) continue;
            if (lim.base_pinned != nullptr && pid < lim.base_pinned->size() && (*lim.base_pinned)[pid] != 0u) continue;
            fresh++;
        }
        const uint64_t per_step = (pool_search_uses_text(q.effective_search) ? lim.text_m : 0u) +
                                  (pool_search_uses_attn(q.effective_search) ? lim.attn_m : 0u);
        if (pinned + fresh + per_step > static_cast<uint64_t>(lim.pool_pages)) {
            err = "question '" + q.id + "' does not fit into the " + std::to_string(lim.pool_pages) +
                  " page slots: scaffold " + std::to_string(pinned) + " + pages " + std::to_string(fresh) +
                  " + search " + std::to_string(per_step);
            return false;
        }
    }
    if (lim.squeeze_on && q.pos_gap > 0ull) {
        err = "question '" + q.id + "': pos_gap > 0 cannot be combined with --pos-squeeze-max";
        return false;
    }
    if (!lim.squeeze_on && q.has_pos_squeeze_col) {
        err = "question '" + q.id + "': the pos_squeeze column needs --pos-squeeze-max";
        return false;
    }
    if (!validate_ask_pos_gap_bound(lim.prefix_tokens, q.pos_gap, q.max_decode_tokens(), q.id, err)) {
        return false;
    }
    seen_ids_lower.insert(id_lo);
    out = std::move(q);
    return true;
}

// Text for `tok` lines arrives as hexadecimal UTF-8 bytes, so that every stdin line stays plain ASCII.
inline bool decode_hex_utf8(const std::string & hex, std::string & out, std::string & err) {
    out.clear();
    if (hex.empty() || (hex.size() % 2u) != 0u) {
        err = "tok: expected an even number of hexadecimal digits";
        return false;
    }
    auto val = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    out.reserve(hex.size() / 2u);
    for (size_t i = 0u; i < hex.size(); i += 2u) {
        const int hi = val(hex[i]);
        const int lo = val(hex[i + 1u]);
        if (hi < 0 || lo < 0) {
            err = "tok: not a hexadecimal digit at position " + std::to_string(i);
            out.clear();
            return false;
        }
        out.push_back(static_cast<char>((hi << 4) | lo));
    }
    if (!x13_gen::is_valid_utf8(out)) {
        err = "tok: the bytes are not valid UTF-8";
        out.clear();
        return false;
    }
    return true;
}

// Collects the bytes of the answer and hands out only whole UTF-8 characters (a token can end in the middle of one).
struct Utf8Stream {
    std::string pending;

    std::string push(const std::string & bytes) {
        pending += bytes;
        const size_t n = pending.size();
        size_t hold = 0u;
        for (size_t back = 1u; back <= 4u && back <= n; back++) {
            const unsigned char c = static_cast<unsigned char>(pending[n - back]);
            if (c < 0x80u) break;                       // plain ASCII: nothing is unfinished
            if ((c & 0xC0u) == 0x80u) continue;         // a continuation byte: look further back
            if (c < 0xC2u || c > 0xF4u) break;          // never starts a character: do not wait for more
            const size_t need = (c >= 0xF0u) ? 4u : ((c >= 0xE0u) ? 3u : 2u);
            if (back < need) hold = back;               // the last character still waits for bytes
            break;
        }
        const std::string ready = x13_gen::sanitize_utf8(pending.substr(0u, n - hold));
        pending.erase(0u, n - hold);
        return ready;
    }

    // End of the answer: an unfinished character becomes U+FFFD, exactly as in `gen_text`.
    std::string flush() {
        const std::string rest = x13_gen::sanitize_utf8(pending);
        pending.clear();
        return rest;
    }
};

// ---------------------------------------------------------------------------
// Timeout Check Helper (per-question `--ask-limit-s` + global `--time-limit-s`)
// ---------------------------------------------------------------------------

inline bool check_ask_timeout(
    double now_s,
    double question_start_s,
    double ask_limit_s,
    bool has_global_limit,
    double prog_start_s,
    double global_limit_s,
    const std::string & where,
    std::string & reason_out
) {
    if (ask_limit_s > 0.0) {
        const double q_el = now_s - question_start_s;
        if (q_el >= ask_limit_s) {
            reason_out = "per-question --ask-limit-s exceeded at " + where +
                         " (" + std::to_string(q_el) + "s >= " + std::to_string(ask_limit_s) + "s)";
            return true;
        }
    }
    if (has_global_limit && global_limit_s > 0.0) {
        const double g_el = now_s - prog_start_s;
        if (g_el >= global_limit_s) {
            reason_out = "global --time-limit-s exceeded at " + where +
                         " (" + std::to_string(g_el) + "s >= " + std::to_string(global_limit_s) + "s)";
            return true;
        }
    }
    return false;
}

// ---------------------------------------------------------------------------
// Pool Residency Diff & Baseline Capture / Restore
// ---------------------------------------------------------------------------

inline bool compute_pool_residency_diff(
    const std::vector<int32_t> & cur_residency,
    const std::vector<int32_t> & base_residency,
    uint32_t n_layers,
    uint32_t pool_pages,
    uint32_t base_active_pool_slots,
    std::vector<AskPoolDiffSlot> & diff_out,
    std::string & err
) {
    diff_out.clear();
    const size_t expected = static_cast<size_t>(n_layers) * static_cast<size_t>(pool_pages);
    if (cur_residency.size() != expected || base_residency.size() != expected) {
        err = "compute_pool_residency_diff: residency vector size mismatch";
        return false;
    }
    for (uint32_t L = 0u; L < n_layers; L++) {
        for (uint32_t s = 0u; s < pool_pages; s++) {
            const size_t idx = static_cast<size_t>(L) * static_cast<size_t>(pool_pages) + static_cast<size_t>(s);
            if (cur_residency[idx] != base_residency[idx]) {
                if (base_residency[idx] < 0) {
                    if (s >= base_active_pool_slots) {
                        // Short-doc (`prefix < F * 64`) live initial slot written during question:
                        // freed directly by `llama_memory_seq_rm(mem, 0, P0, -1)` without shelf copy.
                        continue;
                    }
                    err = "compute_pool_residency_diff: modified slot has empty baseline page at layer=" +
                          std::to_string(L) + " slot=" + std::to_string(s);
                    diff_out.clear();
                    return false;
                }
                diff_out.push_back(AskPoolDiffSlot{L, s, base_residency[idx], cur_residency[idx]});
            }
        }
    }
    return true;
}

inline bool capture_ask_baseline(
    uint64_t prefix_tokens,
    uint32_t cur_far,
    const PoolRuntimeState & pool_rt,
    const tat_text_index::TextPageIndex * text_idx,
    const std::vector<uint8_t> & rec_buf,
    const std::string & rec_sha256,
    const std::string & shelf_sha256,
    const std::string & prefill_logits_sha256,
    AskBaselineState & out,
    std::string & err
) {
    out = AskBaselineState{};
    if (prefix_tokens == 0ull || rec_buf.empty() || rec_sha256.size() != 64u) {
        err = "capture_ask_baseline: invalid prefix_tokens or recurrent state";
        return false;
    }
    if (!pool_rt.planner.verify_invariants(err)) {
        err = "capture_ask_baseline: PoolPlanner invariants failed: " + err;
        return false;
    }
    for (uint32_t L = 0u; L < pool_rt.n_layers; L++) {
        for (uint32_t s = 0u; s < pool_rt.pool_pages; s++) {
            const size_t idx =
                static_cast<size_t>(L) * static_cast<size_t>(pool_rt.pool_pages) + static_cast<size_t>(s);
            if (pool_rt.residency[idx] != pool_rt.planner.page_at(static_cast<int>(L), static_cast<int>(s))) {
                err = "capture_ask_baseline: residency mirror disagrees with PoolPlanner at layer=" +
                      std::to_string(L) + " slot=" + std::to_string(s);
                return false;
            }
        }
    }

    out.captured = true;
    out.prefix_tokens = prefix_tokens;
    out.cur_far = cur_far;
    out.active_pool_slots = pool_rt.active_pool_slots;
    out.step_id = pool_rt.step_id;
    out.has_text_index = (text_idx != nullptr);
    out.text_token_count = (text_idx != nullptr) ? text_idx->token_count() : 0u;
    if (out.has_text_index && out.text_token_count != static_cast<size_t>(prefix_tokens)) {
        err = "capture_ask_baseline: text_idx token_count (" + std::to_string(out.text_token_count) +
              ") != prefix_tokens (" + std::to_string(prefix_tokens) + ")";
        out.captured = false;
        return false;
    }
    out.rec_buf = rec_buf;
    out.rec_sha256 = rec_sha256;
    out.shelf_sha256 = shelf_sha256;
    out.prefill_logits_sha256 = prefill_logits_sha256;
    out.planner = pool_rt.planner;
    out.residency = pool_rt.residency;
    out.is_pinned = pool_rt.is_pinned;
    out.attn_exclude_mask = pool_rt.attn_exclude_mask;
    return true;
}

// exclude question-preloaded (pinned) far pages from BOTH attention search
// (`pool_rt.attn_exclude_mask`) and text search (`q_text_banned_out`, local copy so baseline
// `text_banned` is never mutated and cannot leak to subsequent questions).
inline void apply_ask_preload_search_exclusions(
    const std::vector<int> & far_preload,
    PoolRuntimeState & pool_rt,
    const tat_text_index::PageMask * base_text_banned,
    tat_text_index::PageMask & q_text_banned_out
) {
    if (base_text_banned != nullptr) {
        q_text_banned_out = *base_text_banned;
    } else {
        q_text_banned_out.clear();
    }
    for (int pid : far_preload) {
        if (pid >= 0 && static_cast<uint32_t>(pid) < pool_rt.max_pages) {
            pool_rt.is_pinned[static_cast<size_t>(pid)] = 1u;
            pool_rt.attn_exclude_mask[static_cast<size_t>(pid)] = 1u;
            if (base_text_banned != nullptr) {
                q_text_banned_out.add(static_cast<uint32_t>(pid));
            }
        }
    }
    pool_rt.attn_exclude_ptrs.assign(
        static_cast<size_t>(pool_rt.n_layers), pool_rt.attn_exclude_mask.data());
}

// e5 Fix #3: strip per-step and total audit time from `x13_gen::GenArmOutput` before
// serializing `ask\<id>.gen.json`, without modifying `gen_loop.hpp`.
inline void subtract_audit_from_gen_output(
    x13_gen::GenArmOutput & gout,
    const std::vector<double> & step_audit_seconds,
    double gen_only_audit_seconds
) noexcept {
    for (size_t i = 0u; i < step_audit_seconds.size(); i++) {
        const size_t tok_idx = i + 1u;
        if (tok_idx < gout.ms_per_token.size()) {
            gout.ms_per_token[tok_idx] =
                (std::max)(0.0, gout.ms_per_token[tok_idx] - step_audit_seconds[i] * 1000.0);
        }
    }
    gout.gen_seconds = (std::max)(0.0, gout.gen_seconds - gen_only_audit_seconds);
}

// Exact restoration back to post-prefill baseline:
//   1. `llama_synchronize(ctx)`
//   2. Diff-copy changed `(layer, slot)` from `ShelfRam` -> GPU & restore `PoolPlanner` + `residency`
//   3. `llama_state_seq_set_data_ext(..., 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)` FIRST
//   4. `llama_memory_seq_rm(mem, 0, P0, -1)` + `KvSlotTracker::apply_seq_rm_tail_after_recurrent_restore` SECOND
//   5. `TextPageIndex::truncate_tokens(P0)`
//   6. Verification (when `do_verify` or fault injected): recurrent SHA-256, `seq_pos_max == P0 - 1`,
//      up to 64 restored GPU K/V slots vs `ShelfRam`, and `PoolPlanner::verify_invariants`.
template <typename CaptureRecFn, typename Sha256BytesFn, typename NowSecFn>
inline bool restore_ask_baseline(
    llama_context * ctx,
    llama_memory_t mem,
    const AskBaselineState & base,
    KvTensorTable & tensors,
    const PoolShelf & shelf,
    PoolRuntimeState & pool_rt,
    KvSlotTracker & tracker,
    tat_text_index::TextPageIndex * text_idx,
    bool do_verify,
    bool is_final_restore,
    uint64_t restore_ordinal,
    const std::string & fault_mode,
    AskFaultState & fault_state,
    CaptureRecFn && capture_rec_fn,
    Sha256BytesFn && sha256_bytes_fn,
    NowSecFn && now_sec_fn,
    AskRestoreOutcome & out,
    std::string & err,
    x15_copy::GpuBatchWriter * copy_writer = nullptr,
    PosSqueeze * pos_squeeze = nullptr
) {
    out = AskRestoreOutcome{};
    err.clear();
    if (!base.captured || !ctx || !mem) {
        err = "ASK_RESTORE_FAIL: baseline not captured or null llama context/memory";
        return false;
    }

    const double t0 = now_sec_fn();

    // 1. Synchronize pending GPU work before touching KV pool tensors or state
    llama_synchronize(ctx);

    // 2. Compute diff against baseline residency & restore ONLY changed `(L, s)` from ShelfRam
    std::vector<AskPoolDiffSlot> diff_slots;
    if (!compute_pool_residency_diff(
            pool_rt.residency, base.residency, pool_rt.n_layers, pool_rt.pool_pages,
            base.active_pool_slots, diff_slots, err)) {
        err = "ASK_RESTORE_FAIL: " + err;
        return false;
    }

    bool fault_just_injected = false;
    size_t skip_diff_index = static_cast<size_t>(-1);
    if (fault_mode == "ask-skip-slot" && !fault_state.injected) {
        if (!diff_slots.empty()) {
            skip_diff_index = 0u;
            fault_state.injected = true;
            fault_state.kind = "ask-skip-slot";
            fault_state.layer = static_cast<int32_t>(diff_slots[0].layer);
            fault_state.slot = static_cast<int32_t>(diff_slots[0].slot);
            fault_state.base_page = diff_slots[0].base_page;
            fault_state.alt_page = diff_slots[0].cur_page;
            fault_just_injected = true;
        } else if (is_final_restore) {
            // Fallback when 0 slots differed across questions: corrupt 1 graduated baseline slot on GPU
            // and record it in `diff_slots` so readback verification MUST catch it.
            bool found_fallback = false;
            for (uint32_t L = 0u; L < pool_rt.n_layers && !found_fallback; L++) {
                for (uint32_t s = 0u; s < pool_rt.pool_pages && !found_fallback; s++) {
                    const size_t idx =
                        static_cast<size_t>(L) * static_cast<size_t>(pool_rt.pool_pages) + static_cast<size_t>(s);
                    const int32_t bp = base.residency[idx];
                    if (bp < 0) continue;
                    const uint32_t bpu = static_cast<uint32_t>(bp);
                    if (bpu >= pool_rt.max_pages || pool_rt.is_graduated[bpu] == 0u || !shelf.has_page(bpu)) {
                        continue;
                    }
                    uint32_t alt_p = 0u;
                    if (!choose_fault_neighbor_shelf_page(shelf, bpu, alt_p, err)) {
                        err = "ASK_RESTORE_FAIL: ask-skip-slot fallback neighbor failed: " + err;
                        return false;
                    }
                    if (!load_layer_page_to_fetch_slot_pool(
                            tensors, shelf, L, alt_p, s, pool_rt.pool_pages, err,
                            pos_squeeze, /*record_applied_delta=*/false)) {
                        err = "ASK_RESTORE_FAIL: ask-skip-slot fallback load failed: " + err;
                        return false;
                    }
                    diff_slots.push_back(AskPoolDiffSlot{L, s, bp, static_cast<int32_t>(alt_p)});
                    skip_diff_index = 0u;
                    fault_state.injected = true;
                    fault_state.kind = "ask-skip-slot";
                    fault_state.layer = static_cast<int32_t>(L);
                    fault_state.slot = static_cast<int32_t>(s);
                    fault_state.base_page = bp;
                    fault_state.alt_page = static_cast<int32_t>(alt_p);
                    fault_just_injected = true;
                    found_fallback = true;
                }
            }
            if (!found_fallback) {
                err = "ASK_RESTORE_FAIL: --fault ask-skip-slot requested but no graduated resident pool slot exists";
                return false;
            }
        }
    }

    // Batched `shelf.fetch(...)` restore for all changed `(layer, slot)` pairs (supports RAM & SSD)
    std::vector<FetchReq> restore_reqs;
    std::vector<size_t> restore_diff_indices;
    restore_reqs.reserve(diff_slots.size());
    restore_diff_indices.reserve(diff_slots.size());
    for (size_t i = 0u; i < diff_slots.size(); i++) {
        if (i == skip_diff_index) {
            continue;  // intentional `--fault ask-skip-slot`
        }
        const auto & d = diff_slots[i];
        const uint32_t bp = static_cast<uint32_t>(d.base_page);
        if (!shelf.has_page(bp)) {
            err = "ASK_RESTORE_FAIL: baseline page=" + std::to_string(bp) +
                  " not in shelf (layer=" + std::to_string(d.layer) +
                  " slot=" + std::to_string(d.slot) + ")";
            return false;
        }
        const uint64_t tag = static_cast<uint64_t>(restore_diff_indices.size());
        restore_diff_indices.push_back(i);
        restore_reqs.push_back(FetchReq{d.layer, bp, tag});
    }
    const bool squeeze_on = (pos_squeeze != nullptr && pos_squeeze->enabled);
    if (!restore_reqs.empty()) {
        struct RestoreFlushGuard {
            x15_copy::GpuBatchWriter * w = nullptr;
            ~RestoreFlushGuard() {
                if (w != nullptr && w->has_pending()) {
                    std::string ignored;
                    (void)w->flush(ignored);
                }
            }
        } restore_flush_guard{copy_writer};

        const size_t k_pbytes = shelf.k_page_bytes();
        const size_t v_pbytes = shelf.v_page_bytes();
        const uint32_t page_toks = shelf.page_tokens();

        // restore changed slots using pre-question `(base_pq, base_squeeze_active)`.
        // Pre-rotate RAM-resident `delta != 0` chunks in parallel; rotate SSD chunks in the sink.
        std::vector<int64_t> restore_deltas(restore_reqs.size(), 0LL);
        std::vector<size_t> restore_pre_rot_idx(restore_reqs.size(), static_cast<size_t>(-1));
        std::vector<uint8_t> restore_pre_rot_buf;
        std::vector<x15_krot::Turn> restore_turns;
        std::unordered_map<int64_t, size_t> restore_turn_map;
        auto get_rt_turn_idx = [&](int64_t d) -> size_t {
            const auto it = restore_turn_map.find(d);
            if (it != restore_turn_map.end()) return it->second;
            const size_t idx = restore_turns.size();
            restore_turns.emplace_back(d);
            restore_turn_map.emplace(d, idx);
            return idx;
        };
        if (squeeze_on) {
            std::vector<size_t> ram_turn_idx;
            std::vector<const uint8_t *> ram_srcs;
            ram_turn_idx.reserve(restore_reqs.size());
            ram_srcs.reserve(restore_reqs.size());
            for (size_t ri = 0u; ri < restore_reqs.size(); ++ri) {
                const auto & d = diff_slots[restore_diff_indices[ri]];
                const uint32_t bp = static_cast<uint32_t>(d.base_page);
                if (!pos_squeeze->compute_delta_checked(
                        base.base_pq, base.base_squeeze_active, bp, restore_deltas[ri], err)) {
                    err = "ASK_RESTORE_FAIL: " + err;
                    return false;
                }
                if (restore_deltas[ri] != 0LL) {
                    const size_t tidx = get_rt_turn_idx(restore_deltas[ri]);
                    const uint8_t * ram_pb = shelf.page_ptr(bp);
                    if (ram_pb != nullptr) {
                        restore_pre_rot_idx[ri] = ram_srcs.size();
                        ram_turn_idx.push_back(tidx);
                        ram_srcs.push_back(ram_pb + shelf.layer_k_offset_in_page(d.layer));
                    }
                }
            }
            if (!ram_srcs.empty()) {
                restore_pre_rot_buf.resize(ram_srcs.size() * k_pbytes);
                const double t_rot0 = now_sec_fn();
                pos_squeeze->workers.parallel_for(ram_srcs.size(), [&](size_t wi) {
                    uint8_t * dst = restore_pre_rot_buf.data() + wi * k_pbytes;
                    x15_krot::rotate_rows(
                        ram_srcs[wi], dst, static_cast<size_t>(page_toks),
                        restore_turns[ram_turn_idx[wi]]);
                });
                pos_squeeze->rotate_seconds += (std::max)(0.0, now_sec_fn() - t_rot0);
            }
        }

        std::vector<uint8_t> delivered_flags(restore_reqs.size(), static_cast<uint8_t>(0));
        std::vector<uint8_t> ssd_rot_k_scratch;
        size_t delivered = 0u;
        std::string sink_err;
        const bool ok = shelf.fetch_uncounted(
            restore_reqs.data(),
            static_cast<int>(restore_reqs.size()),
            [&](uint64_t tag, const uint8_t * k_ptr, const uint8_t * v_ptr) -> bool {
                if (tag >= restore_diff_indices.size()) {
                    sink_err = "ASK_RESTORE_FAIL: out-of-range fetch tag";
                    return false;
                }
                const size_t t_idx = static_cast<size_t>(tag);
                if (delivered_flags[t_idx] != 0u) {
                    sink_err = "ASK_RESTORE_FAIL: duplicate fetch delivery";
                    return false;
                }
                const auto & d = diff_slots[restore_diff_indices[t_idx]];
                const uint8_t * eff_k = k_ptr;
                if (restore_pre_rot_idx[t_idx] != static_cast<size_t>(-1)) {
                    eff_k = restore_pre_rot_buf.data() + restore_pre_rot_idx[t_idx] * k_pbytes;
                } else if (squeeze_on && restore_deltas[t_idx] != 0LL) {
                    ssd_rot_k_scratch.resize(k_pbytes);
                    const double t_r0 = now_sec_fn();
                    x15_krot::rotate_rows(
                        k_ptr, ssd_rot_k_scratch.data(), static_cast<size_t>(page_toks),
                        restore_turns[restore_turn_map.at(restore_deltas[t_idx])]);
                    pos_squeeze->rotate_seconds += (std::max)(0.0, now_sec_fn() - t_r0);
                    eff_k = ssd_rot_k_scratch.data();
                }
                if (!load_layer_kv_ptrs_to_fetch_slot(
                        tensors, d.layer, eff_k, v_ptr, k_pbytes, v_pbytes, page_toks,
                        d.slot, pool_rt.pool_pages, sink_err, copy_writer)) {
                    return false;
                }
                delivered_flags[t_idx] = 1u;
                delivered++;
                return true;
            },
            err,
            /*cache_in_ram=*/false);
        bool fl_ok = true;
        std::string ferr;
        if (copy_writer != nullptr) {
            fl_ok = copy_writer->flush(ferr);
        }
        if (!ok) {
            if (!sink_err.empty()) err = sink_err;
            err = "ASK_RESTORE_FAIL: shelf->GPU restore failed: " + err;
            if (!fl_ok && !ferr.empty()) {
                err += " (copy_writer flush also failed: " + ferr + ")";
            }
            return false;
        }
        if (!fl_ok) {
            err = "ASK_RESTORE_FAIL: copy_writer flush failed: " + ferr;
            return false;
        }
        if (delivered != restore_reqs.size()) {
            err = "ASK_RESTORE_FAIL: incomplete shelf->GPU restore (" +
                  std::to_string(delivered) + " != " + std::to_string(restore_reqs.size()) + ")";
            return false;
        }
        if (squeeze_on) {
            for (size_t ri = 0u; ri < restore_reqs.size(); ++ri) {
                const auto & d = diff_slots[restore_diff_indices[ri]];
                pos_squeeze->record_applied_delta(d.layer, d.slot, restore_deltas[ri]);
            }
        }
    }

    // If `--fault ask-skip-slot` skipped one diff slot, set its `applied_delta` to the target
    // baseline delta so the end-of-restore `refresh_gpu` does NOT accidentally repair the skipped slot!
    if (squeeze_on && skip_diff_index != static_cast<size_t>(-1)) {
        const auto & sd = diff_slots[skip_diff_index];
        int64_t skip_target_delta = 0LL;
        if (!pos_squeeze->compute_delta_checked(
                base.base_pq, base.base_squeeze_active,
                static_cast<uint32_t>(sd.base_page), skip_target_delta, err)) {
            err = "ASK_RESTORE_FAIL: " + err;
            return false;
        }
        pos_squeeze->record_applied_delta(sd.layer, sd.slot, skip_target_delta);
    }

    pool_rt.planner = base.planner;
    pool_rt.residency = base.residency;
    if (squeeze_on) {
        pos_squeeze->clear_empty_slot_deltas(base.residency);
    }
    pool_rt.is_pinned = base.is_pinned;
    pool_rt.attn_exclude_mask = base.attn_exclude_mask;
    pool_rt.attn_exclude_ptrs.assign(
        static_cast<size_t>(pool_rt.n_layers), pool_rt.attn_exclude_mask.data());
    pool_rt.active_pool_slots = base.active_pool_slots;
    pool_rt.step_id = base.step_id;
    const size_t total_slots = static_cast<size_t>(pool_rt.n_layers) * static_cast<size_t>(pool_rt.pool_pages);
    pool_rt.last_insert_pos.assign(total_slots, -1);
    pool_rt.last_attn_source_pos.assign(total_slots, -1);
    pool_rt.clear_all_dirty_slots();

    // 3. CRITICAL ORDER: Restore 48-GDN recurrent partial state FIRST!
    bool skip_rec_restore = false;
    if (fault_mode == "ask-skip-recurrent" && !fault_state.injected) {
        skip_rec_restore = true;
        fault_state.injected = true;
        fault_state.kind = "ask-skip-recurrent";
        fault_just_injected = true;
    }
    if (!skip_rec_restore) {
        const size_t set_n = llama_state_seq_set_data_ext(
            ctx, base.rec_buf.data(), base.rec_buf.size(),
            static_cast<llama_seq_id>(0), LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        if (set_n != base.rec_buf.size()) {
            err = "ASK_RESTORE_FAIL: llama_state_seq_set_data_ext returned " +
                  std::to_string(set_n) + " expected " + std::to_string(base.rec_buf.size());
            return false;
        }
    }

    // 4. STRICTLY AFTER recurrent restore: remove question KV cells `[P0, inf)` and mirror on `KvSlotTracker`
    const bool rm_ok = llama_memory_seq_rm(
        mem, static_cast<llama_seq_id>(0),
        static_cast<llama_pos>(base.prefix_tokens), static_cast<llama_pos>(-1));
    if (!rm_ok) {
        err = "ASK_RESTORE_FAIL: llama_memory_seq_rm(mem, 0, " +
              std::to_string(base.prefix_tokens) + ", -1) returned false";
        return false;
    }
    uint32_t rm_cnt = 0u;
    if (!tracker.apply_seq_rm_tail_after_recurrent_restore(
            0, static_cast<int32_t>(base.prefix_tokens), rm_cnt, err)) {
        err = "ASK_RESTORE_FAIL: tracker tail seq_rm failed: " + err;
        return false;
    }

    // 5. Truncate TextPageIndex back to baseline prefix length (frozen far tables untouched)
    if (base.has_text_index && text_idx != nullptr) {
        if (!text_idx->truncate_tokens(base.text_token_count)) {
            err = "ASK_RESTORE_FAIL: TextPageIndex::truncate_tokens(" +
                  std::to_string(base.text_token_count) + ") failed";
            return false;
        }
    }

    // 5b. refresh all remaining pool slots back to pre-question `(base_pq, base_squeeze_active)`
    if (squeeze_on) {
        if (!pos_squeeze->refresh_gpu(
                base.base_pq, base.base_squeeze_active,
                tensors, shelf, pool_rt.residency, pool_rt.is_graduated,
                [&]() { llama_synchronize(ctx); },
                [&](size_t fidx) { pool_rt.mark_slot_dirty(fidx); },
                now_sec_fn, err, copy_writer)) {
            err = "ASK_RESTORE_FAIL: " + err;
            return false;
        }
    }

    // 6. Verification on restores #1, #2, final (and whenever a fault was just injected)
    const bool run_check = do_verify || fault_just_injected;
    uint64_t checked_slots = 0ull;
    if (run_check) {
        llama_synchronize(ctx);

        // 6a. Recurrent state SHA-256 must match baseline bit-for-bit
        std::vector<uint8_t> rec_rb;
        if (!capture_rec_fn(ctx, rec_rb, err)) {
            err = "ASK_RESTORE_VERIFY_FAIL: recurrent readback failed: " + err;
            return false;
        }
        const std::string rec_rb_sha = sha256_bytes_fn(rec_rb.data(), rec_rb.size());
        if (rec_rb.size() != base.rec_buf.size() || rec_rb_sha != base.rec_sha256) {
            err = "ASK_RESTORE_VERIFY_FAIL: recurrent SHA-256 mismatch (got=" + rec_rb_sha +
                  ", expected=" + base.rec_sha256 + ")";
            return false;
        }

        // 6b. `seq_pos_max == P0 - 1` on both llama memory and KvSlotTracker
        const llama_pos got_pos_max = llama_memory_seq_pos_max(mem, static_cast<llama_seq_id>(0));
        const llama_pos exp_pos_max = static_cast<llama_pos>(base.prefix_tokens - 1ull);
        if (got_pos_max != exp_pos_max) {
            err = "ASK_RESTORE_VERIFY_FAIL: llama_memory_seq_pos_max=" + std::to_string(got_pos_max) +
                  " expected=" + std::to_string(exp_pos_max);
            return false;
        }
        if (tracker.max_seq0_pos() != static_cast<int32_t>(base.prefix_tokens - 1ull)) {
            err = "ASK_RESTORE_VERIFY_FAIL: tracker.max_seq0_pos=" + std::to_string(tracker.max_seq0_pos()) +
                  " expected=" + std::to_string(base.prefix_tokens - 1ull);
            return false;
        }

        // 6c. Readback-verify up to 64 restored `(layer, slot)` GPU pages against ShelfRam
        std::vector<size_t> verify_indices;
        if (diff_slots.size() <= kAskRestoreMaxVerifySlots) {
            verify_indices.resize(diff_slots.size());
            for (size_t i = 0u; i < diff_slots.size(); i++) verify_indices[i] = i;
        } else {
            std::vector<size_t> cands(diff_slots.size());
            for (size_t i = 0u; i < diff_slots.size(); i++) cands[i] = i;
            const uint64_t seed = 0x58313541534B5234ULL ^ (restore_ordinal * 0x9E3779B97F4A7C15ULL);
            pool_detail::sample_distinct_indices(cands, kAskRestoreMaxVerifySlots, seed, verify_indices);
            if (skip_diff_index != static_cast<size_t>(-1)) {
                if (std::find(verify_indices.begin(), verify_indices.end(), skip_diff_index) == verify_indices.end()) {
                    verify_indices[0] = skip_diff_index;
                }
            }
        }
        for (size_t vi : verify_indices) {
            const auto & d = diff_slots[vi];
            if (!pool_rt.verify_one_slot_against_shelf(tensors, shelf, d.layer, d.slot, err)) {
                err = "ASK_RESTORE_VERIFY_FAIL: " + err;
                return false;
            }
            checked_slots++;
        }

        // 6c-2. e8: step 5b may rewrite slots outside `diff_slots`; check every record and read back up to 32 of them
        if (squeeze_on) {
            if (!pool_rt.check_all_applied_deltas(err)) {
                err = "ASK_RESTORE_VERIFY_FAIL: " + err;
                return false;
            }
            std::vector<size_t> rewritten;
            for (size_t idx : pool_rt.dirty_slot_list) {
                if (idx < total_slots && pool_rt.dirty_slot_flags[idx] != 0u) {
                    rewritten.push_back(idx);
                }
            }
            constexpr size_t kMaxRewrittenChecks = 32u;
            std::vector<size_t> picked;
            if (rewritten.size() <= kMaxRewrittenChecks) {
                picked = rewritten;
            } else {
                const uint64_t seed = 0x583135535152424BULL ^ (restore_ordinal * 0x9E3779B97F4A7C15ULL);
                pool_detail::sample_distinct_indices(rewritten, kMaxRewrittenChecks, seed, picked);
            }
            for (size_t idx : picked) {
                if (!pool_rt.verify_one_slot_against_shelf(
                        tensors, shelf,
                        static_cast<uint32_t>(idx / static_cast<size_t>(pool_rt.pool_pages)),
                        static_cast<uint32_t>(idx % static_cast<size_t>(pool_rt.pool_pages)), err)) {
                    err = "ASK_RESTORE_VERIFY_FAIL: " + err;
                    return false;
                }
                checked_slots++;
            }
        }

        // 6d. PoolPlanner structural invariants
        if (!pool_rt.planner.verify_invariants(err)) {
            err = "ASK_RESTORE_VERIFY_FAIL: PoolPlanner invariants failed: " + err;
            return false;
        }
    }

    out.restored_slots = static_cast<uint64_t>(diff_slots.size());
    out.restore_seconds = now_sec_fn() - t0;
    out.restore_checked = run_check;
    out.verified_slots_count = checked_slots;
    return true;
}

// ---------------------------------------------------------------------------
// Shared Stage 3 & Stage 4 1-Token Pool Step Helper
// (Guarantees 0-bit identical Stage 3 behavior when `--ask-file` is omitted)
// ---------------------------------------------------------------------------

struct PoolStepScratch {
    std::vector<int> text_top_i;
    std::vector<int> prev_attn_top;
    std::vector<int> prev_attn_cnt;
    int64_t prev_attn_q_pos = -1;
    std::vector<pool::Load> text_loads;
    std::vector<pool::Load> attn_loads;
    std::vector<pool::Load> loads_tmp;
    std::vector<uint16_t> res_row_buf;

    void reset(uint32_t n_layers, int32_t attn_m) {
        text_top_i.clear();
        const size_t am = (attn_m > 0) ? static_cast<size_t>(attn_m) : 0u;
        prev_attn_top.assign(static_cast<size_t>(n_layers) * am, -1);
        prev_attn_cnt.assign(static_cast<size_t>(n_layers), 0);
        prev_attn_q_pos = -1;
        text_loads.clear();
        attn_loads.clear();
        loads_tmp.clear();
        res_row_buf.clear();
    }
};

struct PoolSingleStepResult {
    uint32_t text_loads_count = 0u;
    uint32_t attn_loads_count = 0u;
    uint32_t total_loads_count = 0u;
    double total_seconds = 0.0;        // excludes audit_seconds
    double search_seconds = 0.0;
    double copy_seconds = 0.0;
    double shelf_fetch_wait_seconds = 0.0;  // pure shelf.fetch() wait (subset of copy_seconds)
    double decode_wall_seconds = 0.0;
    double q_read_seconds = 0.0;
    double compute_seconds = 0.0;      // decode + logits, excluding q_read and mask_audit
    double mask_audit_seconds = 0.0;
    double audit_seconds = 0.0;        // spot check + causality + mask audit + dump writes
    double resident_far_pages_mean = 0.0;

    // Pack 5 float32 columns in milliseconds:
    //   [total_ms, search_ms, copy_ms, compute_ms, q_read_ms] (audit strictly excluded)
    void pack_ms_row_f32(float out[5]) const noexcept {
        out[0] = static_cast<float>(total_seconds * 1000.0);
        out[1] = static_cast<float>(search_seconds * 1000.0);
        out[2] = static_cast<float>(copy_seconds * 1000.0);
        out[3] = static_cast<float>(compute_seconds * 1000.0);
        out[4] = static_cast<float>(q_read_seconds * 1000.0);
    }
};

// Compute mean across all attention layers of resident graduated non-sink far pages (`p >= 2`).
inline double compute_resident_far_pages_mean(const PoolRuntimeState & pool_rt, uint32_t sink_pages = 2u) noexcept {
    if (pool_rt.n_layers == 0u) return 0.0;
    uint64_t total_far = 0ull;
    for (uint32_t L = 0u; L < pool_rt.n_layers; L++) {
        for (uint32_t s = 0u; s < pool_rt.pool_pages; s++) {
            const size_t idx =
                static_cast<size_t>(L) * static_cast<size_t>(pool_rt.pool_pages) + static_cast<size_t>(s);
            const int32_t p = pool_rt.residency[idx];
            if (p >= static_cast<int32_t>(sink_pages) &&
                static_cast<uint32_t>(p) < pool_rt.max_pages &&
                pool_rt.is_graduated[static_cast<uint32_t>(p)] != 0u) {
                total_far++;
            }
        }
    }
    return static_cast<double>(total_far) / static_cast<double>(pool_rt.n_layers);
}

template <
    typename SyncFn,
    typename NowSecFn,
    typename QReadSecFn,
    typename MaskAuditSecFn,
    typename DecodeOneBatchFn,
    typename WriteResidencyFn,
    typename WriteQFn
>
inline bool execute_pool_single_token_step(
    size_t row_idx,
    int32_t abs_pos,
    int32_t model_pos,
    llama_token token_id,
    bool is_last_row,
    uint32_t window_pages,
    PoolAuditMode audit_mode,
    bool step_use_text,
    bool step_use_attn,
    bool need_q_cap_step,
    int32_t text_m,
    int32_t text_lo,
    int32_t attn_m,
    bool allow_fault,
    const std::string & fault_mode,
    bool do_residency_dump,
    bool do_q_dump,
    bool & check_mask_next_batch,
    PoolRuntimeState & pool_rt,
    KvTensorTable & tensors,
    const PoolShelf & shelf,
    tat_text_index::TextPageIndex * text_idx,
    const tat_text_index::PageMask * text_banned,
    fps::FastPageSearch * fast_search,
    PoolQCaptureState * pool_q_cap,
    PoolStepScratch & scratch,
    SyncFn && sync_fn,
    NowSecFn && now_sec_fn,
    QReadSecFn && q_read_sec_fn,
    MaskAuditSecFn && mask_audit_sec_fn,
    DecodeOneBatchFn && decode_one_batch_fn,
    WriteResidencyFn && write_residency_fn,
    WriteQFn && write_q_fn,
    PoolSingleStepResult & res_out,
    std::string & err,
    bool run_per_step_kv_spot = true,
    x15_copy::GpuBatchWriter * copy_writer = nullptr,
    PosSqueeze * pos_squeeze = nullptr,
    bool step_squeeze_active = true
) {
    res_out = PoolSingleStepResult{};
    err.clear();

    const double t_step0 = now_sec_fn();
    double step_audit_s = 0.0;

    // 0. Short-doc (`prefix < F * 64`) live initial pool slot registration:
    //    register page `p < F` on its first cell BEFORE search/planner/residency dump
    //    so it is never treated as empty or overwritten.
    if (!pool_rt.register_live_initial_page_if_needed(abs_pos, 64u, err)) {
        err = "step " + std::to_string(row_idx) + " live initial pool registration failed: " + err;
        return false;
    }

    // 0b. refresh pool K only when `Pq` or squeeze on/off changes
    if (pos_squeeze != nullptr && pos_squeeze->enabled) {
        const int64_t pq = PosSqueeze::quantize_pos(static_cast<int64_t>(abs_pos));
        if (pq != pos_squeeze->cur_pq || pos_squeeze->active != step_squeeze_active) {
            const double t_rf0 = now_sec_fn();
            if (!pos_squeeze->refresh_gpu(
                    pq, step_squeeze_active,
                    tensors, shelf, pool_rt.residency, pool_rt.is_graduated,
                    sync_fn,
                    [&](size_t fidx) { pool_rt.mark_slot_dirty(fidx); },
                    now_sec_fn, err, copy_writer)) {
                err = "step " + std::to_string(row_idx) + " pos_squeeze refresh failed: " + err;
                return false;
            }
            res_out.copy_seconds += (std::max)(0.0, now_sec_fn() - t_rf0);
        }
    }

    if (!pool_rt.planner.begin_step(++pool_rt.step_id, err)) {
        err = "step " + std::to_string(row_idx) + " begin_step failed: " + err;
        return false;
    }

    scratch.text_loads.clear();
    scratch.attn_loads.clear();

    // 1. Text search on `tok[0 .. abs_pos]` (all layers identical)
    if (step_use_text) {
        if (!text_idx || !text_banned) {
            err = "step " + std::to_string(row_idx) + " text search enabled but text_idx/text_banned is null";
            return false;
        }
        const double t_sr0 = now_sec_fn();
        text_idx->append(static_cast<int32_t>(token_id));
        const auto ranked = text_idx->rank(
            static_cast<size_t>(text_m), text_lo, text_banned, 7);
        res_out.search_seconds += (now_sec_fn() - t_sr0);
        if (!ranked.empty()) {
            scratch.text_top_i.resize(ranked.size());
            for (size_t k = 0u; k < ranked.size(); k++) {
                scratch.text_top_i[k] = static_cast<int>(ranked[k]);
            }
            if (!pool_rt.planner.insert_all(
                    scratch.text_top_i.data(), static_cast<int>(scratch.text_top_i.size()),
                    /*pin=*/false, scratch.text_loads, err)) {
                err = "step " + std::to_string(row_idx) + " text insert_all failed: " + err;
                return false;
            }
        }
    }

    // 2. Attention search results from previous row `Q[prev_attn_q_pos]` (1-token lag, per-layer)
    if (step_use_attn && row_idx > 0u) {
        for (uint32_t L = 0u; L < pool_rt.n_layers; L++) {
            const int cnt = scratch.prev_attn_cnt[L];
            if (cnt <= 0) continue;
            scratch.loads_tmp.clear();
            if (!pool_rt.planner.insert_layer(
                    static_cast<int>(L),
                    scratch.prev_attn_top.data() + static_cast<size_t>(L) * static_cast<size_t>(attn_m),
                    cnt, scratch.loads_tmp, err)) {
                err = "step " + std::to_string(row_idx) + " attn insert_layer(L=" +
                      std::to_string(L) + ") failed: " + err;
                return false;
            }
            scratch.attn_loads.insert(
                scratch.attn_loads.end(), scratch.loads_tmp.begin(), scratch.loads_tmp.end());
        }
    }

    // 3. Synchronize & copy PoolShelf -> GPU pool slots in ONE combined batched `shelf.fetch(...)`
    //    call across `text_loads` + `attn_loads` (fails closed on any same-step `(layer, slot)` collision).
    if (!scratch.text_loads.empty() || !scratch.attn_loads.empty()) {
        if (!scratch.attn_loads.empty() && scratch.prev_attn_q_pos < 0) {
            err = "step " + std::to_string(row_idx) + " attn loads requested without real captured Q pos";
            return false;
        }
        const bool verify_dirty_pre_ov = (audit_mode == PoolAuditMode::kFull);
        const double t_cp0 = now_sec_fn();
        sync_fn();
        double dirty_au_combined = 0.0;
        double fetch_wait_combined = 0.0;
        if (!pool_rt.apply_pool_loads_combined(
                tensors, shelf,
                scratch.text_loads, /*attn_source_pos_a=*/-1,
                scratch.attn_loads, scratch.prev_attn_q_pos,
                /*is_prefill=*/false,
                static_cast<int64_t>(abs_pos),
                verify_dirty_pre_ov, allow_fault, fault_mode, now_sec_fn,
                dirty_au_combined, err, &fetch_wait_combined, copy_writer, pos_squeeze)) {
            const char * kind_lbl =
                (!scratch.text_loads.empty() && scratch.attn_loads.empty()) ? "text" :
                (scratch.text_loads.empty() && !scratch.attn_loads.empty()) ? "attn" : "pool";
            err = "step " + std::to_string(row_idx) + " " + kind_lbl + " load failed: " + err;
            return false;
        }
        const double cp_wall = (std::max)(0.0, now_sec_fn() - t_cp0);
        step_audit_s += dirty_au_combined;
        res_out.copy_seconds += (std::max)(0.0, cp_wall - dirty_au_combined);
        res_out.shelf_fetch_wait_seconds = fetch_wait_combined;
        res_out.text_loads_count = static_cast<uint32_t>(scratch.text_loads.size());
        res_out.attn_loads_count = static_cast<uint32_t>(scratch.attn_loads.size());
        res_out.total_loads_count = res_out.text_loads_count + res_out.attn_loads_count;
    }

    // Fallback Stage 3 fault injection on final row if 0 matching loads happened
    if (is_last_row && allow_fault && !fault_mode.empty() && !pool_rt.fault_state.injected) {
        sync_fn();
        if (!pool_rt.inject_fallback_fault_if_needed(
                tensors, shelf, fault_mode, static_cast<int64_t>(abs_pos), err, pos_squeeze)) {
            return false;
        }
    }

    // 4. Audit phase (excluded from step total_seconds & reported in audit_seconds):
    //    real-position causality audit + residency dump + scheduled K/V spot check
    {
        const double t_au0 = now_sec_fn();
        const size_t exp_text_toks = (abs_pos >= 0) ? (static_cast<size_t>(abs_pos) + 1u) : 0u;
        if (!pool_rt.verify_step_causality(
                static_cast<int64_t>(abs_pos), window_pages, 64u,
                step_use_text ? text_idx : nullptr, exp_text_toks, err)) {
            return false;
        }
        if (do_residency_dump) {
            if (!pool_rt.pack_residency_row_u16(scratch.res_row_buf, err)) {
                return false;
            }
            write_residency_fn(scratch.res_row_buf);
        }

        if (run_per_step_kv_spot) {
            bool do_spot_check = false;
            bool drain_dirty = false;
            compute_step_kv_spot_audit(
                audit_mode, static_cast<uint64_t>(row_idx), static_cast<uint64_t>(row_idx),
                is_last_row, pool_rt.fault_state.injected, do_spot_check, drain_dirty);
            if (do_spot_check) {
                sync_fn();
                if (!pool_rt.run_kv_spot_check_round(
                        tensors, shelf, static_cast<uint64_t>(row_idx), 32u, drain_dirty, err)) {
                    return false;
                }
            }
        }
        step_audit_s += (std::max)(0.0, now_sec_fn() - t_au0);
    }

    // 5. Decode 1 token (read-only mask audit per audit_mode; optional Q capture)
    const bool do_mask_audit = should_audit_step_mask(
        audit_mode, static_cast<uint64_t>(row_idx), is_last_row, check_mask_next_batch);
    const uint32_t mask_full_pool_slots =
        compute_mask_full_pool_slots(pool_rt.active_pool_slots, abs_pos, 64u);
    const double q_read_before = q_read_sec_fn();
    const double mask_audit_before = mask_audit_sec_fn();
    const double t_dec0 = now_sec_fn();
    if (!decode_one_batch_fn(
            token_id, model_pos, abs_pos, mask_full_pool_slots, do_mask_audit,
            need_q_cap_step ? pool_q_cap : nullptr, err)) {
        err = "decode failed at row=" + std::to_string(row_idx) + ": " + err;
        return false;
    }
    res_out.decode_wall_seconds = (std::max)(0.0, now_sec_fn() - t_dec0);
    res_out.q_read_seconds = (std::max)(0.0, q_read_sec_fn() - q_read_before);
    res_out.mask_audit_seconds = (std::max)(0.0, mask_audit_sec_fn() - mask_audit_before);
    step_audit_s += res_out.mask_audit_seconds;
    res_out.compute_seconds =
        (std::max)(0.0, res_out.decode_wall_seconds - res_out.q_read_seconds - res_out.mask_audit_seconds);
    check_mask_next_batch = false;

    // 6. Optional Q dump (excluded from step total_seconds -> audit_seconds)
    if (do_q_dump && pool_q_cap != nullptr) {
        const double t_qd0 = now_sec_fn();
        write_q_fn(*pool_q_cap);
        step_audit_s += (std::max)(0.0, now_sec_fn() - t_qd0);
    }

    // 7. Run FastPageSearch on `Q[row_idx]` (for next row `row_idx + 1`), stamping REAL captured Q pos!
    if (step_use_attn) {
        if (!fast_search || !pool_q_cap) {
            err = "step " + std::to_string(row_idx) + " attn search enabled but fast_search/pool_q_cap is null";
            return false;
        }
        if (pool_q_cap->last_captured_pos < 0) {
            err = "step " + std::to_string(row_idx) + " PoolQCaptureState did not record last_captured_pos";
            return false;
        }
        const double t_sr0 = now_sec_fn();
        if (pos_squeeze != nullptr && pos_squeeze->enabled) {
            if (!pos_squeeze->sync_index_and_turns(
                    *fast_search, pos_squeeze->indexed_pages_count, now_sec_fn, err)) {
                err = "PosSqueeze index sync failed at row=" + std::to_string(row_idx) + ": " + err;
                return false;
            }
        }
        if (!fast_search->submit_f32_ptrs(
                pool_q_cap->batch_q_f32.data(), attn_m,
                pool_rt.attn_exclude_ptrs.data(), err) ||
            !fast_search->wait(scratch.prev_attn_top.data(), scratch.prev_attn_cnt.data(), err)) {
            err = "FastPageSearch failed at row=" + std::to_string(row_idx) + ": " + err;
            return false;
        }
        res_out.search_seconds += (now_sec_fn() - t_sr0);
        scratch.prev_attn_q_pos = static_cast<int64_t>(pool_q_cap->last_captured_pos);
    }

    // e5 Fix #6: count `compute_resident_far_pages_mean` inside `audit_seconds` (never speed)
    {
        const double t_rfm0 = now_sec_fn();
        res_out.resident_far_pages_mean = compute_resident_far_pages_mean(pool_rt);
        step_audit_s += (std::max)(0.0, now_sec_fn() - t_rfm0);
    }

    const double raw_step_wall = (std::max)(0.0, now_sec_fn() - t_step0);
    res_out.audit_seconds = step_audit_s;
    res_out.total_seconds = (std::max)(0.0, raw_step_wall - step_audit_s);
    return true;
}

// ---------------------------------------------------------------------------
// Output Formatting: `ask.json` (`X15-ASK-v1`)
// ---------------------------------------------------------------------------

// One finished question as a JSON object (shared by `ask.json` and the `@@ANS` lines of `--ask-stdin 1`).
inline bool append_ask_question_json(
    std::ostringstream & js,
    const AskQuestionResult & q,
    bool emit_pos_squeeze,
    int32_t mtp_draft,
    std::string & err
) {
    auto jstr = [](const std::string & s) -> std::string {
        return x13_gen::json_escape_string(s);
    };
    auto jdbl = [](double v) -> std::string {
        return x13_gen::json_format_double(v);
    };
    auto jopt_str = [&](const std::string & s) -> std::string {
        return s.empty() ? std::string("null") : jstr(s);
    };
    if (q.has_gen_output && !x13_gen::is_valid_utf8(q.gen_text)) {
        err = "build_ask_json: non-UTF8 gen_text in question " + q.id;
        return false;
    }
    if (q.has_stop_string && !x13_gen::is_valid_utf8(q.stop_string)) {
        err = "build_ask_json: non-UTF8 stop_string in question " + q.id;
        return false;
    }
    js << "{"
       << "\"id\":" << jstr(q.id) << ","
       << "\"mode\":" << jstr(q.mode) << ","
       << "\"search\":" << jstr(q.search) << ","
       << "\"search_spec\":" << jstr(q.search_spec) << ","
       << "\"n_prompt\":" << q.n_prompt << ","
       << "\"n_answer\":" << q.n_answer << ","
       << "\"n_generated\":" << q.n_generated << ","
       << "\"n_decoded_rows\":" << q.n_decoded_rows << ","
       << "\"max_new\":" << q.max_new << ","
       << "\"seed\":" << q.seed << ","
       << "\"temperature\":" << jdbl(q.temperature) << ","
       << "\"top_p\":" << jdbl(q.top_p) << ","
       << "\"pos_gap\":" << q.pos_gap << ",";
    if (emit_pos_squeeze) {
        js << "\"pos_squeeze\":" << (q.pos_squeeze ? "true" : "false") << ",";
    }
    js << "\"pos_max_after\":" << (q.has_pos_max_after ? std::to_string(q.pos_max_after) : std::string("null")) << ",";

    if (q.has_answer_scores) {
        js << "\"all_rank1\":" << (q.all_rank1 ? "true" : "false") << ","
           << "\"answer_mean_nll\":" << jdbl(q.answer_mean_nll) << ","
           << "\"answer_nll_sha256\":" << jopt_str(q.answer_nll_sha256) << ","
           << "\"answer_nll\":[";
        for (size_t i = 0u; i < q.answer_nll.size(); i++) {
            if (i) js << ',';
            js << jdbl(q.answer_nll[i]);
        }
        js << "],\"answer_top1\":[";
        for (size_t i = 0u; i < q.answer_top1.size(); i++) {
            if (i) js << ',';
            js << q.answer_top1[i];
        }
        js << "],";
    } else {
        js << "\"all_rank1\":null,"
           << "\"answer_mean_nll\":null,"
           << "\"answer_nll_sha256\":null,"
           << "\"answer_nll\":null,"
           << "\"answer_top1\":null,";
    }

    if (q.has_gen_output) {
        js << "\"gen_tokens\":[";
        for (size_t i = 0u; i < q.gen_tokens.size(); i++) {
            if (i) js << ',';
            js << q.gen_tokens[i];
        }
        js << "],\"gen_text\":" << jstr(q.gen_text) << ","
           << "\"stop_reason\":" << jstr(q.stop_reason) << ","
           << "\"stop_string\":" << (q.has_stop_string ? jstr(q.stop_string) : "null") << ","
           << "\"gen_json_file\":" << jopt_str(q.gen_json_file) << ","
           << "\"gen_json_sha256\":" << jopt_str(q.gen_json_sha256) << ",";
    } else {
        js << "\"gen_tokens\":null,"
           << "\"gen_text\":null,"
           << "\"stop_reason\":null,"
           << "\"stop_string\":null,"
           << "\"gen_json_file\":null,"
           << "\"gen_json_sha256\":null,";
    }

    js << "\"preload_pages_requested\":" << q.preload_pages_requested << ","
       << "\"preload_recent_skipped\":" << q.preload_recent_skipped << ","
       << "\"preload_loads\":" << q.preload_loads << ","
       << "\"loads_total\":" << q.loads_total << ","
       << "\"loads_mean\":" << jdbl(q.loads_mean) << ","
       << "\"loads_file\":" << jopt_str(q.loads_file) << ","
       << "\"loads_sha256\":" << jopt_str(q.loads_sha256) << ","
       << "\"ms_file\":" << jopt_str(q.ms_file) << ","
       << "\"ms_sha256\":" << jopt_str(q.ms_sha256) << ","
       << "\"ms_shape\":[" << q.n_decoded_rows << ",5],"
       << "\"residency_file\":" << jopt_str(q.residency_file) << ","
       << "\"residency_sha256\":" << jopt_str(q.residency_sha256) << ","
       << "\"residency_shape\":[" << q.residency_rows << "," << q.residency_layers
       << "," << q.residency_slots << "],"
       << "\"seconds\":{"
       << "\"total\":" << jdbl(q.total_seconds) << ","
       << "\"preload\":" << jdbl(q.preload_seconds) << ","
       << "\"search\":" << jdbl(q.search_seconds) << ","
       << "\"copy\":" << jdbl(q.copy_seconds) << ","
       << "\"compute\":" << jdbl(q.compute_seconds) << ","
       << "\"q_read\":" << jdbl(q.q_read_seconds) << ","
       << "\"sample\":" << jdbl(q.sample_seconds) << ","
       << "\"audit\":" << jdbl(q.audit_seconds)
       << "},"
       << "\"first_word_seconds\":" << jdbl(q.first_word_seconds) << ","
       << "\"words_per_second\":" << jdbl(q.words_per_second) << ",";
    if (mtp_draft > 0) {
        if (q.has_mtp) {
            js << "\"mtp\":{\"rounds\":" << q.mtp_rounds << ",\"drafted\":" << q.mtp_drafted
               << ",\"accepted\":" << q.mtp_accepted << ",\"head_seconds\":" << jdbl(q.mtp_head_seconds)
                       << ",\"text_rounds\":" << q.mtp_text_rounds << ",\"text_drafted\":" << q.mtp_text_drafted
                       << ",\"text_accepted\":" << q.mtp_text_accepted << ",\"loose\":" << q.mtp_loose << "},";
        } else {
            js << "\"mtp\":null,";
        }
    }
    js << "\"restored_slots\":" << q.restored_slots << ","
       << "\"restore_seconds\":" << jdbl(q.restore_seconds) << ","
       << "\"restore_checked\":" << (q.restore_checked ? "true" : "false")
       << "}";
    return true;
}

inline bool build_ask_json(
    const AskSessionReport & rep,
    std::string & json_out,
    std::string & err
) {
    json_out.clear();
    err.clear();
    try {
        auto jstr = [](const std::string & s) -> std::string {
            return x13_gen::json_escape_string(s);
        };
        auto jdbl = [](double v) -> std::string {
            return x13_gen::json_format_double(v);
        };
        auto jopt_str = [&](const std::string & s) -> std::string {
            return s.empty() ? std::string("null") : jstr(s);
        };

        std::ostringstream js;
        js << "{"
           << "\"schema\":\"X15-ASK-v1\","
           << "\"status\":" << jstr(rep.status) << ","
           << "\"timed_out\":" << (rep.timed_out ? "true" : "false") << ","
           << "\"timeout_reason\":" << jopt_str(rep.timeout_reason) << ","
           << "\"pool_pages\":" << rep.pool_pages << ","
           << "\"window_pages\":" << rep.window_pages << ","
           << "\"search\":" << jstr(rep.default_search) << ","
           << "\"prefix\":" << rep.prefix_tokens << ","
           << "\"n_layers\":" << rep.n_layers << ","
           << "\"ask_file\":" << jstr(rep.ask_file) << ","
           << "\"ask_file_sha256\":" << jopt_str(rep.ask_file_sha256) << ","
           << "\"ask_stops_file\":" << jopt_str(rep.ask_stops_file) << ","
           << "\"ask_stops_sha256\":" << jopt_str(rep.ask_stops_sha256) << ","
           << "\"ask_limit_s\":" << jdbl(rep.ask_limit_s) << ","
           << "\"ask_batch_nosearch\":" << (rep.ask_batch_nosearch ? "true" : "false") << ",";
        if (rep.mtp_draft > 0) {
            js << "\"mtp_draft\":" << rep.mtp_draft << ",";
        }
        if (rep.ask_top_k != 0 || rep.ask_min_p != 0.0 || rep.ask_presence_penalty != 0.0) {
            js << "\"ask_top_k\":" << rep.ask_top_k << ","
               << "\"ask_min_p\":" << jdbl(rep.ask_min_p) << ","
               << "\"ask_presence_penalty\":" << jdbl(rep.ask_presence_penalty) << ",";
        }
        js << "\"baseline_recurrent_sha256\":" << jopt_str(rep.baseline_recurrent_sha256) << ","
           << "\"baseline_shelf_sha256\":" << jopt_str(rep.baseline_shelf_sha256) << ","
           << "\"baseline_prefill_logits_sha256\":" << jopt_str(rep.baseline_prefill_logits_sha256) << ","
           << "\"total_questions\":" << rep.total_questions << ","
           << "\"completed_questions\":" << rep.questions.size() << ","
           << "\"restores_total\":" << rep.restores_total << ","
           << "\"restores_checked\":" << rep.restores_checked << ","
           << "\"ask_seconds\":" << jdbl(rep.ask_seconds) << ","
           << "\"questions\":[";

        for (size_t qi = 0u; qi < rep.questions.size(); qi++) {
            if (qi) js << ',';
            if (!append_ask_question_json(js, rep.questions[qi], rep.emit_pos_squeeze, rep.mtp_draft, err)) {
                return false;
            }
        }

        js << "]}\n";
        json_out = js.str();
        return true;
    } catch (const std::exception & ex) {
        err = std::string("build_ask_json failed: ") + ex.what();
        return false;
    }
}

// ---------------------------------------------------------------------------
// Synthetic Self-Tests for Stage 4 (`ask_stage.hpp` + `truncate_tokens` + tracker tail rm)
// Invoked as Test 9 in `mini_engine --self-test` (no model or DLL required).
// ---------------------------------------------------------------------------

inline bool run_ask_stage_self_tests(std::string & err) {
    err.clear();

    // 9A: `TextPageIndex::truncate_tokens(n)` — valid restore matches fresh index 0-bit;
    //     unfrozen, `< cur_far * 64`, and `> token_count()` fail closed.
    {
        const size_t PT = 64u;
        const size_t n_pages = 16u;  // sink=0..1, far=2..11 (cur_far=12), recent=12..15
        const size_t P0 = n_pages * PT;
        std::vector<int32_t> prefix(P0);
        for (size_t i = 0u; i < P0; i++) {
            prefix[i] = static_cast<int32_t>((i * 2654435761u) % 53u);
        }
        // Plant distinct 3-grams on far pages 3, 7, 10
        prefix[3u * PT + 10u] = 7001; prefix[3u * PT + 11u] = 7002; prefix[3u * PT + 12u] = 7003;
        prefix[7u * PT + 10u] = 8001; prefix[7u * PT + 11u] = 8002; prefix[7u * PT + 12u] = 8003;
        prefix[10u * PT + 10u] = 9001; prefix[10u * PT + 11u] = 9002; prefix[10u * PT + 12u] = 9003;

        // Unfrozen index MUST reject `truncate_tokens`
        tat_text_index::TextPageIndex idx_unfrozen(4u, 2u, PT);
        idx_unfrozen.append_batch(prefix.data(), prefix.size());
        if (idx_unfrozen.truncate_tokens(P0)) {
            err = "stage4 selftest 9A: unfrozen TextPageIndex accepted truncate_tokens";
            return false;
        }

        // Frozen index matching Stage 3/4 post-prefill state (`cur_far = 12`)
        tat_text_index::TextPageIndex idx(4u, 2u, PT);
        idx.set_freeze_far(true);
        idx.append_batch(prefix.data(), prefix.size());
        idx.advance_far_to(12u);

        // Append question 0 tokens
        const std::vector<int32_t> q0 = {7001, 7002, 42, 43, 8001, 8002, 99999, 99998};
        for (int32_t t : q0) idx.append(t);
        if (idx.token_count() != P0 + q0.size() || idx.far_hi() != 12u) {
            err = "stage4 selftest 9A: post-append state mismatch";
            return false;
        }

        // Out-of-bounds fail-closed: `< cur_far * 64` and `> token_count()`
        if (idx.truncate_tokens(12u * PT - 1u)) {
            err = "stage4 selftest 9A: accepted truncate_tokens < cur_far * 64";
            return false;
        }
        if (idx.truncate_tokens(P0 + q0.size() + 1u)) {
            err = "stage4 selftest 9A: accepted truncate_tokens > token_count";
            return false;
        }

        // Valid truncation back to `P0`
        if (!idx.truncate_tokens(P0) || idx.token_count() != P0 || idx.far_hi() != 12u) {
            err = "stage4 selftest 9A: valid truncate_tokens(P0) failed";
            return false;
        }

        // Build fresh reference index over exact `prefix`
        tat_text_index::TextPageIndex fresh(4u, 2u, PT);
        fresh.set_freeze_far(true);
        fresh.append_batch(prefix.data(), prefix.size());
        fresh.advance_far_to(12u);

        // Verify 0-bit identical `rank_scored` immediately at `P0` AND across a subsequent question `q1`
        auto check_rank_eq = [&](const char * phase) -> bool {
            const auto r1 = idx.rank_scored(4u, 1, nullptr, 7);
            const auto r2 = fresh.rank_scored(4u, 1, nullptr, 7);
            if (r1.size() != r2.size()) {
                err = std::string("stage4 selftest 9A rank size mismatch at ") + phase;
                return false;
            }
            for (size_t i = 0u; i < r1.size(); i++) {
                if (r1[i].page != r2[i].page || r1[i].score != r2[i].score || r1[i].match_len != r2[i].match_len) {
                    err = std::string("stage4 selftest 9A rank value mismatch at ") + phase;
                    return false;
                }
            }
            return true;
        };
        if (!check_rank_eq("P0")) return false;
        const std::vector<int32_t> q1 = {9001, 9002, 7001, 7002, 11, 12};
        for (int32_t t : q1) {
            idx.append(t);
            fresh.append(t);
            if (!check_rank_eq("q1_step")) return false;
        }
    }

    // 9B: `--ask-file` parser (9-col, 8-col, optional header, comments, and fail-closed rejections)
    {
        // Valid 9-column file with header, `#` comments, scoring + generation + per-question search
        std::istringstream good9(
            "# Stage 4 ask file\n"
            "id\tprompt_tokens\tanswer_tokens\tpages\tmax_new\tseed\ttemperature\ttop_p\tsearch\n"
            "F02__TA\t10,20,30\t40,50\t2,5-7\t0\t42\t0.0\t1.0\ttext+attn\n"
            "F02__N\t10,20,30\t-\t-\t64\t42\t0.6\t0.95\tnone\n"
            "F02__DEF\t10,20\t-\t3\t16\t7\t0\t1\tdefault\n");
        std::vector<AskQuestionSpec> qs;
        if (!parse_ask_tsv_stream(good9, 16u, PoolSearchMode::kText, "st9b_good9", qs, err) ||
            qs.size() != 3u ||
            qs[0].id != "F02__TA" || qs[0].is_generation() ||
            qs[0].prompt_tokens != (std::vector<int32_t>{10, 20, 30}) ||
            qs[0].answer_tokens != (std::vector<int32_t>{40, 50}) ||
            qs[0].preload_pages != (std::vector<uint32_t>{2u, 5u, 6u, 7u}) ||
            qs[0].effective_search != PoolSearchMode::kTextAttn ||
            !qs[1].is_generation() || qs[1].max_new != 64u ||
            qs[1].effective_search != PoolSearchMode::kNone ||
            qs[2].search_spec != "default" || qs[2].effective_search != PoolSearchMode::kText) {
            err = "stage4 selftest 9B: valid 9-col ask.tsv failed: " + err;
            return false;
        }

        // Valid headerless 8-column file (defaults search to CLI default)
        std::istringstream good8(
            "# 8-column legacy format\n"
            "Q1\t1,2,3\t4,5\t-\t0\t0\t0\t1\n"
            "Q2\t1,2\t-\t4-5\t32\t99\t0.6\t0.95\n");
        if (!parse_ask_tsv_stream(good8, 16u, PoolSearchMode::kAttn, "st9b_good8", qs, err) ||
            qs.size() != 2u ||
            qs[0].effective_search != PoolSearchMode::kAttn ||
            qs[1].preload_pages != (std::vector<uint32_t>{4u, 5u})) {
            err = "stage4 selftest 9B: valid 8-col ask.tsv failed: " + err;
            return false;
        }

        // Fail-closed invalid inputs
        const char * bad_cases[] = {
            "",                                                             // empty
            "Q1\t1,2\t3\t-\t0\t0\t0\n",                                     // 7 cols (<8)
            "Q1\t1,2\t3\t-\t0\t0\t0\t1\tnone\textra\n",                     // 10 cols (>9)
            "Q1\t1,2\t3\t-\t0\t0\t0\t1\tnone\nQ2\t1,2\t3\t-\t0\t0\t0\t1\n", // mixed 9 & 8 cols
            "../evil\t1,2\t3\t-\t0\t0\t0\t1\tnone\n",                       // unsafe id
            "Q1\t1,2\t3\t-\t0\t0\t0\t1\tnone\nq1\t1,2\t3\t-\t0\t0\t0\t1\tnone\n", // case-insensitive dup id
            "Q1\t-\t3\t-\t0\t0\t0\t1\tnone\n",                              // empty prompt '-'
            "Q1\t1,2\t3\t-\t5\t0\t0\t1\tnone\n",                            // scoring mode with max_new > 0
            "Q1\t1,2\t-\t-\t0\t0\t0\t1\tnone\n",                            // gen mode with max_new == 0
            "Q1\t1,2\t3\t16\t0\t0\t0\t1\tnone\n",                           // page >= prefix_pages (16)
            "Q1\t1,2\t3\t2-5,4\t0\t0\t0\t1\tnone\n",                        // overlapping pages
            "Q1\t1,2\t3\t6-3\t0\t0\t0\t1\tnone\n",                          // reversed page range
            "Q1\t1,2\t3\t-\t0\t0\t-0.1\t1\tnone\n",                         // negative temperature
            "Q1\t1,2\t3\t-\t0\t0\t0.6\t0.0\tnone\n",                        // top_p == 0
            "Q1\t1,2\t3\t-\t0\t0\t0.6\t1.1\tnone\n",                        // top_p > 1
            "Q1\t1,2\t3\t-\t0\t0\t0\t1\tbogus\n",                           // invalid search mode
        };
        for (const char * bc : bad_cases) {
            std::istringstream bin(bc);
            std::string berr;
            if (parse_ask_tsv_stream(bin, 16u, PoolSearchMode::kTextAttn, "st9b_bad", qs, berr)) {
                err = std::string("stage4 selftest 9B: accepted invalid ask_file: ") + bc;
                return false;
            }
        }
    }

    // 9C: PoolPlanner + PoolRuntimeState snapshot, diff-restore, repeat-question 0-bit parity,
    //     and simulated `--fault ask-skip-slot` caught by readback check.
    {
        // F=6, 2 layers, 16 pages, pinned={0,1,4,9} -> 2 unpinned slots
        PoolRuntimeState rt;
        if (!rt.init(2u, 6u, 16u, {}, err) || !rt.register_initial_pages(6u, err)) {
            err = "stage4 selftest 9C init: " + err;
            return false;
        }
        for (uint32_t p = 0u; p < 6u; p++) {
            if (!rt.mark_page_graduated(p, p < 2u || p == 4u, err)) return false;
        }
        std::vector<pool::Load> ltmp;
        for (uint32_t p = 6u; p < 12u; p++) {
            const bool pin = (p == 9u);
            if (!rt.mark_page_graduated(p, pin, err)) return false;
            if (!rt.planner.begin_step(++rt.step_id, err)) return false;
            const int pi = static_cast<int>(p);
            ltmp.clear();
            if (!rt.planner.insert_all(&pi, 1, pin, ltmp, err)) return false;
            for (const auto & ld : ltmp) {
                rt.residency[static_cast<size_t>(ld.layer) * 6u + static_cast<size_t>(ld.slot)] = ld.page;
            }
        }

        // Capture baseline
        AskBaselineState base;
        std::vector<uint8_t> fake_rec = {1, 2, 3, 4};
        const std::string fake_sha(64u, 'a');
        if (!capture_ask_baseline(1024ull, 12u, rt, nullptr, fake_rec, fake_sha, fake_sha, fake_sha, base, err)) {
            err = "stage4 selftest 9C capture_ask_baseline: " + err;
            return false;
        }

        // Simulate backing GPU pool memory: each `(L, s)` stores the page_id byte that was last written
        std::vector<int32_t> fake_gpu = base.residency;

        auto run_question_pattern = [&](const std::vector<int> & preload, const std::vector<int> & l0_attn,
                                        std::vector<pool::Load> & loads_out) -> bool {
            loads_out.clear();
            if (!preload.empty()) {
                if (!rt.planner.begin_step(++rt.step_id, err)) return false;
                if (!rt.planner.insert_all(preload.data(), static_cast<int>(preload.size()), true, loads_out, err)) {
                    return false;
                }
            }
            if (!l0_attn.empty()) {
                if (!rt.planner.begin_step(++rt.step_id, err)) return false;
                if (!rt.planner.insert_layer(0, l0_attn.data(), static_cast<int>(l0_attn.size()), loads_out, err)) {
                    return false;
                }
            }
            for (const auto & ld : loads_out) {
                const size_t idx = static_cast<size_t>(ld.layer) * 6u + static_cast<size_t>(ld.slot);
                rt.residency[idx] = ld.page;
                fake_gpu[idx] = ld.page;
            }
            return true;
        };

        // Question 0: preload page 2 (pinned!), attn layer 0 loads page 5
        std::vector<pool::Load> loads_q0;
        if (!run_question_pattern({2}, {5}, loads_q0) || loads_q0.empty()) {
            err = "stage4 selftest 9C Q0 failed";
            return false;
        }
        const std::vector<int32_t> res_q0 = rt.residency;

        // Compute diff vs baseline
        std::vector<AskPoolDiffSlot> diff;
        if (!compute_pool_residency_diff(rt.residency, base.residency, 2u, 6u, base.active_pool_slots, diff, err) || diff.empty()) {
            err = "stage4 selftest 9C diff expected non-empty: " + err;
            return false;
        }

        // Simulated `--fault ask-skip-slot`: skip writing diff[0] back to `fake_gpu` -> MUST mismatch!
        std::vector<int32_t> fake_gpu_fault = fake_gpu;
        for (size_t i = 1u; i < diff.size(); i++) {
            fake_gpu_fault[static_cast<size_t>(diff[i].layer) * 6u + static_cast<size_t>(diff[i].slot)] =
                diff[i].base_page;
        }
        const size_t fidx = static_cast<size_t>(diff[0].layer) * 6u + static_cast<size_t>(diff[0].slot);
        if (fake_gpu_fault[fidx] == base.residency[fidx]) {
            err = "stage4 selftest 9C ask-skip-slot failed to produce detectable mismatch";
            return false;
        }

        // Full clean restore -> Question 1 (different pages) -> restore -> Question 2 (repeat of Q0!)
        for (const auto & d : diff) {
            fake_gpu[static_cast<size_t>(d.layer) * 6u + static_cast<size_t>(d.slot)] = d.base_page;
        }
        rt.planner = base.planner;
        rt.residency = base.residency;
        rt.is_pinned = base.is_pinned;
        rt.step_id = base.step_id;

        std::vector<pool::Load> loads_q1;
        if (!run_question_pattern({3}, {6}, loads_q1)) {
            err = "stage4 selftest 9C Q1 failed";
            return false;
        }
        if (!compute_pool_residency_diff(rt.residency, base.residency, 2u, 6u, base.active_pool_slots, diff, err)) return false;
        for (const auto & d : diff) {
            fake_gpu[static_cast<size_t>(d.layer) * 6u + static_cast<size_t>(d.slot)] = d.base_page;
        }
        rt.planner = base.planner;
        rt.residency = base.residency;
        rt.is_pinned = base.is_pinned;
        rt.step_id = base.step_id;

        // Repeat Q0 -> MUST emit 0-bit identical loads and residency!
        std::vector<pool::Load> loads_q2;
        if (!run_question_pattern({2}, {5}, loads_q2) ||
            loads_q2.size() != loads_q0.size() || rt.residency != res_q0 || fake_gpu != res_q0) {
            err = "stage4 selftest 9C repeat-question parity mismatch";
            return false;
        }
        for (size_t i = 0u; i < loads_q0.size(); i++) {
            if (loads_q0[i].layer != loads_q2[i].layer ||
                loads_q0[i].slot != loads_q2[i].slot ||
                loads_q0[i].page != loads_q2[i].page ||
                loads_q0[i].evicted_page != loads_q2[i].evicted_page) {
                err = "stage4 selftest 9C repeat-question Load sequence mismatch";
                return false;
            }
        }
    }

    // 9D: `KvSlotTracker::apply_seq_rm_tail_after_recurrent_restore` + `max_seq0_pos`
    {
        KvSlotTracker tr;
        if (!tr.init(/*kv_size=*/1024u, /*reserved_fetch_slots=*/0u, err)) return false;
        // Prefill 10 pages (pos 0..639)
        for (int32_t p = 0; p < 10; p++) {
            std::vector<int32_t> pos(64);
            for (int32_t j = 0; j < 64; j++) pos[static_cast<size_t>(j)] = p * 64 + j;
            std::vector<int64_t> pred;
            if (!tr.predict_find_slot(64u, pred, err) ||
                !tr.verify_and_commit_batch(0, pos, pred, pred, err)) return false;
        }
        // Evict pages 4..5 (pos 256..383 -> frees slots 256..383)
        uint32_t rm_ev = 0u;
        if (!tr.apply_seq_rm(0, 256, 384, 639, rm_ev, err) || rm_ev != 128u) return false;
        const size_t base_seq0 = tr.seq0_count();
        const uint32_t base_used = tr.used();
        if (tr.max_seq0_pos() != 639) {
            err = "stage4 selftest 9D baseline max_seq0_pos != 639";
            return false;
        }

        // Decode Question 0: 160 tokens (1 token at a time, scattering into [256..383] + [640..671])
        for (int32_t step = 0; step < 160; step++) {
            const std::vector<int32_t> pos = {640 + step};
            std::vector<int64_t> pred;
            if (!tr.predict_find_slot(1u, pred, err) ||
                !tr.verify_and_commit_batch(0, pos, pred, pred, err)) return false;
        }
        if (tr.max_seq0_pos() != 799) {
            err = "stage4 selftest 9D post-Q0 max_seq0_pos != 799";
            return false;
        }

        // Restore tail `[640, inf)`
        uint32_t rm_tail = 0u;
        if (!tr.apply_seq_rm_tail_after_recurrent_restore(0, 640, rm_tail, err) ||
            rm_tail != 160u || tr.seq0_count() != base_seq0 || tr.used() != base_used ||
            tr.max_seq0_pos() != 639 || tr.v_head() != 256u) {
            err = "stage4 selftest 9D tail restore state mismatch: " + err;
            return false;
        }
        // Reject negative p0 or seq_id
        std::string berr;
        if (tr.apply_seq_rm_tail_after_recurrent_restore(0, -1, rm_tail, berr) ||
            tr.apply_seq_rm_tail_after_recurrent_restore(-1, 640, rm_tail, berr)) {
            err = "stage4 selftest 9D accepted negative seq_id/p0";
            return false;
        }
    }

    // 9E: Timeout check helper & `build_ask_json` formatting + non-finite rejection
    {
        std::string trea;
        if (check_ask_timeout(150.0, 40.0, 120.0, true, 0.0, 300.0, "ok", trea)) {
            err = "stage4 selftest 9E false-positive timeout";
            return false;
        }
        if (!check_ask_timeout(160.0, 40.0, 120.0, true, 0.0, 300.0, "q_lim", trea) ||
            trea.find("--ask-limit-s") == std::string::npos) {
            err = "stage4 selftest 9E missed per-question --ask-limit-s";
            return false;
        }
        if (!check_ask_timeout(305.0, 290.0, 120.0, true, 0.0, 300.0, "g_lim", trea) ||
            trea.find("--time-limit-s") == std::string::npos) {
            err = "stage4 selftest 9E missed global --time-limit-s";
            return false;
        }

        AskSessionReport rep;
        rep.status = "timeout";
        rep.timed_out = true;
        rep.timeout_reason = trea;
        rep.pool_pages = 8u;
        rep.window_pages = 4u;
        rep.default_search = "text+attn";
        rep.prefix_tokens = 1024ull;
        rep.n_layers = 16u;
        rep.ask_file = "ask.tsv";
        rep.ask_file_sha256 = std::string(64u, '1');
        rep.baseline_recurrent_sha256 = std::string(64u, '2');
        rep.baseline_shelf_sha256 = std::string(64u, '3');
        rep.baseline_prefill_logits_sha256 = std::string(64u, '4');
        rep.total_questions = 2u;
        rep.restores_total = 1u;
        rep.restores_checked = 1u;
        rep.ask_seconds = 1.25;

        AskQuestionResult qr;
        qr.id = "F02__TA";
        qr.mode = "score";
        qr.search = "text+attn";
        qr.search_spec = "text+attn";
        qr.n_prompt = 5u;
        qr.n_answer = 2u;
        qr.n_decoded_rows = 6u;
        qr.has_answer_scores = true;
        qr.all_rank1 = true;
        qr.answer_nll = {0.25, 0.5};
        qr.answer_mean_nll = 0.375;
        qr.answer_nll_sha256 = std::string(64u, '5');
        qr.answer_top1 = {1, 1};
        qr.loads_total = 12u;
        qr.loads_mean = 2.0;
        qr.loads_file = "ask" TAT_SEP "F02__TA.loads.u16";
        qr.loads_sha256 = std::string(64u, '6');
        qr.residency_layers = 16u;
        qr.residency_slots = 8u;
        qr.total_seconds = 0.5;
        qr.first_word_seconds = 0.3;
        qr.words_per_second = 14.0;
        qr.restored_slots = 3u;
        qr.restore_seconds = 0.02;
        qr.restore_checked = true;
        rep.questions.push_back(qr);

        std::string js;
        if (!build_ask_json(rep, js, err) ||
            js.find("\"schema\":\"X15-ASK-v1\"") == std::string::npos ||
            js.find("\"timed_out\":true") == std::string::npos ||
            js.find("\"all_rank1\":true") == std::string::npos ||
            js.find("\"restore_checked\":true") == std::string::npos) {
            err = "stage4 selftest 9E build_ask_json failed: " + err;
            return false;
        }
        // Non-finite double MUST fail closed
        rep.questions[0].first_word_seconds = std::numeric_limits<double>::quiet_NaN();
        std::string bad_js, berr;
        if (build_ask_json(rep, bad_js, berr)) {
            err = "stage4 selftest 9E build_ask_json accepted NaN";
            return false;
        }
    }

    // 9F: `search=none` with non-empty `pages` (`__Q`) parses, preloads pinned pages,
    //    performs 0 per-token search loads, protects pinned preload slots, and restores cleanly
    //    (including short-doc `base_residency < 0` live initial slot restore).
    {
        std::istringstream q_tsv(
            "id\tprompt_tokens\tanswer_tokens\tpages\tmax_new\tseed\ttemperature\ttop_p\tsearch\n"
            "F02__TA\t10,20\t30\t2,5\t0\t1\t0.0\t1.0\ttext+attn\n"
            "F02__Q\t10,20\t30\t2,5\t0\t1\t0.0\t1.0\tnone\n"
            "F02__N\t10,20\t30\t-\t0\t1\t0.0\t1.0\tnone\n");
        std::vector<AskQuestionSpec> qs;
        if (!parse_ask_tsv_stream(q_tsv, 16u, PoolSearchMode::kTextAttn, "st9f_q", qs, err) ||
            qs.size() != 3u ||
            qs[1].id != "F02__Q" ||
            qs[1].effective_search != PoolSearchMode::kNone ||
            qs[1].preload_pages != (std::vector<uint32_t>{2u, 5u}) ||
            pool_search_uses_text(qs[1].effective_search) ||
            pool_search_uses_attn(qs[1].effective_search)) {
            err = "stage4 selftest 9F: __Q (search=none + pages) parse mismatch: " + err;
            return false;
        }

        // Simulate preload on F=6 (pinned={0,1,4,9}, 2 unpinned slots): preload {2, 5} pinned,
        // confirm 0 search loads during question and clean diff restore back to baseline.
        PoolRuntimeState rt;
        if (!rt.init(2u, 6u, 16u, {}, err) || !rt.register_initial_pages(6u, err)) return false;
        for (uint32_t p = 0u; p < 6u; p++) {
            if (!rt.mark_page_graduated(p, p < 2u || p == 4u, err)) return false;
        }
        std::vector<pool::Load> ltmp;
        for (uint32_t p = 6u; p < 12u; p++) {
            const bool pin = (p == 9u);
            if (!rt.mark_page_graduated(p, pin, err)) return false;
            if (!rt.planner.begin_step(++rt.step_id, err)) return false;
            const int pi = static_cast<int>(p);
            ltmp.clear();
            if (!rt.planner.insert_all(&pi, 1, pin, ltmp, err)) return false;
            for (const auto & ld : ltmp) {
                rt.residency[static_cast<size_t>(ld.layer) * 6u + static_cast<size_t>(ld.slot)] = ld.page;
            }
        }
        AskBaselineState base;
        std::vector<uint8_t> fake_rec = {1, 2, 3, 4};
        const std::string fake_sha(64u, 'b');
        if (!capture_ask_baseline(1024ull, 12u, rt, nullptr, fake_rec, fake_sha, fake_sha, fake_sha, base, err)) {
            return false;
        }
        const int preload_ids[2] = {2, 5};
        std::vector<pool::Load> pl_loads;
        if (!rt.planner.begin_step(++rt.step_id, err) ||
            !rt.planner.insert_all(preload_ids, 2, /*pin=*/true, pl_loads, err) ||
            pl_loads.size() != 4u) {
            err = "stage4 selftest 9F: __Q pinned preload failed: " + err;
            return false;
        }
        for (const auto & ld : pl_loads) {
            rt.residency[static_cast<size_t>(ld.layer) * 6u + static_cast<size_t>(ld.slot)] = ld.page;
        }
        rt.is_pinned[2] = 1u;
        rt.is_pinned[5] = 1u;
        // Preloaded slots must be protected by independent victim guard
        std::string verr;
        const int s2 = rt.planner.slot_of(0, 2);
        if (s2 < 0 || rt.check_victim_slot_unprotected(0u, static_cast<uint32_t>(s2), verr)) {
            err = "stage4 selftest 9F: preloaded __Q slot not protected";
            return false;
        }
        std::vector<AskPoolDiffSlot> diff;
        if (!compute_pool_residency_diff(rt.residency, base.residency, 2u, 6u, base.active_pool_slots, diff, err) ||
            diff.size() != 4u) {
            err = "stage4 selftest 9F: __Q diff restore count mismatch: " + err;
            return false;
        }

        // Also check short-doc diff skips live initial slots `s >= base.active_pool_slots`
        std::vector<int32_t> short_base(2u * 8u, -1);
        std::vector<int32_t> short_cur(2u * 8u, -1);
        for (uint32_t L = 0u; L < 2u; L++) {
            for (uint32_t s = 0u; s < 6u; s++) {
                short_base[L * 8u + s] = static_cast<int32_t>(s);
                short_cur[L * 8u + s] = static_cast<int32_t>(s);
            }
            short_cur[L * 8u + 6u] = 6;  // live initial page written during question
        }
        diff.clear();
        if (!compute_pool_residency_diff(short_cur, short_base, 2u, 8u, /*base_active=*/6u, diff, err) ||
            !diff.empty()) {
            err = "stage4 selftest 9F: short-doc live slot should not require shelf restore: " + err;
            return false;
        }
    }

    // 9G: Per-token 5-column float32 ms packing & `audit_seconds` separation in `ask.json`
    {
        PoolSingleStepResult sres;
        sres.search_seconds = 0.00125;       // 1.25 ms
        sres.copy_seconds = 0.0025;          // 2.50 ms
        sres.compute_seconds = 0.010;        // 10.00 ms (already excludes q_read & mask_audit)
        sres.q_read_seconds = 0.0005;        // 0.50 ms
        sres.mask_audit_seconds = 0.003;     // 3.00 ms
        sres.audit_seconds = 0.025;          // 25.00 ms (excluded from total_seconds!)
        sres.total_seconds = 0.0145;         // 14.50 ms (excludes 25.00 ms audit!)
        float row[5] = {};
        sres.pack_ms_row_f32(row);
        if (std::fabs(row[0] - 14.5f) > 1e-4f ||
            std::fabs(row[1] - 1.25f) > 1e-4f ||
            std::fabs(row[2] - 2.5f) > 1e-4f ||
            std::fabs(row[3] - 10.0f) > 1e-4f ||
            std::fabs(row[4] - 0.5f) > 1e-4f) {
            err = "stage4 selftest 9G: pack_ms_row_f32 5-column ms values mismatch";
            return false;
        }

        AskSessionReport rep;
        rep.pool_pages = 8u;
        rep.window_pages = 4u;
        rep.default_search = "text+attn";
        rep.prefix_tokens = 1024ull;
        rep.n_layers = 16u;
        rep.ask_file = "ask.tsv";
        rep.ask_file_sha256 = std::string(64u, '1');
        rep.baseline_recurrent_sha256 = std::string(64u, '2');
        rep.baseline_shelf_sha256 = std::string(64u, '3');
        rep.baseline_prefill_logits_sha256 = std::string(64u, '4');
        rep.total_questions = 1u;
        AskQuestionResult qr;
        qr.id = "F02__Q";
        qr.mode = "score";
        qr.search = "none";
        qr.search_spec = "none";
        qr.n_prompt = 4u;
        qr.n_answer = 2u;
        qr.n_decoded_rows = 5u;
        qr.has_answer_scores = true;
        qr.all_rank1 = true;
        qr.answer_nll = {0.1, 0.2};
        qr.answer_mean_nll = 0.15;
        qr.answer_nll_sha256 = std::string(64u, '5');
        qr.answer_top1 = {1, 1};
        qr.loads_file = "ask" TAT_SEP "F02__Q.loads.u16";
        qr.loads_sha256 = std::string(64u, '6');
        qr.ms_file = "ask" TAT_SEP "F02__Q.ms.f32";
        qr.ms_sha256 = std::string(64u, '7');
        qr.residency_layers = 16u;
        qr.residency_slots = 8u;
        qr.total_seconds = 0.12;
        qr.audit_seconds = 0.04;
        rep.questions.push_back(qr);

        std::string js;
        if (!build_ask_json(rep, js, err) ||
            js.find("\"ms_file\":\"ask" TAT_JSON_SEP "F02__Q.ms.f32\"") == std::string::npos ||
            js.find("\"ms_shape\":[5,5]") == std::string::npos ||
            js.find("\"audit\":") == std::string::npos) {
            err = "stage4 selftest 9G: build_ask_json missing ms_file/ms_shape/seconds.audit: " + err;
            return false;
        }
    }

    // 9H: 8/9/10-column `pos_gap` parsing, negative/non-numeric/overflow fail-closed,
    //    `KvSlotTracker` gap decode & exact baseline restore, and `ask.json` `pos_gap`/`pos_max_after`.
    {
        // Valid 10-column file with header & mixed gap values (0, 397312, 873024)
        std::istringstream good10(
            "# 10-column pos_gap format\n"
            "id\tprompt_tokens\tanswer_tokens\tpages\tmax_new\tseed\ttemperature\ttop_p\tsearch\tpos_gap\n"
            "F02__Q\t10,20,30\t40,50\t2,5\t0\t1\t0.0\t1.0\tnone\t0\n"
            "F02__Q_g397312\t10,20,30\t40,50\t2,5\t0\t1\t0.0\t1.0\tnone\t397312\n"
            "F02__Q_g873024\t10,20\t-\t2,5\t16\t1\t0.0\t1.0\tnone\t873024\n");
        std::vector<AskQuestionSpec> qs10;
        if (!parse_ask_tsv_stream(good10, 16u, PoolSearchMode::kTextAttn, "st9h_10", qs10, err) ||
            qs10.size() != 3u ||
            qs10[0].pos_gap != 0ull ||
            qs10[1].pos_gap != 397312ull ||
            qs10[2].pos_gap != 873024ull) {
            err = "stage4 selftest 9H: valid 10-col ask.tsv failed: " + err;
            return false;
        }
        // Headerless 8-col and 9-col files both default `pos_gap == 0`
        std::istringstream g8("Q8\t1,2\t3\t-\t0\t0\t0\t1\n");
        std::istringstream g9("Q9\t1,2\t3\t-\t0\t0\t0\t1\tnone\n");
        std::vector<AskQuestionSpec> qs8, qs9;
        if (!parse_ask_tsv_stream(g8, 16u, PoolSearchMode::kNone, "st9h_8", qs8, err) ||
            !parse_ask_tsv_stream(g9, 16u, PoolSearchMode::kNone, "st9h_9", qs9, err) ||
            qs8[0].pos_gap != 0ull || qs9[0].pos_gap != 0ull) {
            err = "stage4 selftest 9H: 8/9-col default pos_gap==0 failed";
            return false;
        }
        // Fail-closed invalid `pos_gap`: negative, text, float, empty, 11 cols, mixed 9/10 cols
        const char * bad_gap_cases[] = {
            "Q1\t1,2\t3\t-\t0\t0\t0\t1\tnone\t-1\n",
            "Q1\t1,2\t3\t-\t0\t0\t0\t1\tnone\tabc\n",
            "Q1\t1,2\t3\t-\t0\t0\t0\t1\tnone\t1.5\n",
            "Q1\t1,2\t3\t-\t0\t0\t0\t1\tnone\t\n",
            "Q1\t1,2\t3\t-\t0\t0\t0\t1\tnone\t3000000000\n",
            "Q1\t1,2\t3\t-\t0\t0\t0\t1\tnone\t0\textra\n",
            "Q1\t1,2\t3\t-\t0\t0\t0\t1\tnone\t0\nQ2\t1,2\t3\t-\t0\t0\t0\t1\tnone\n",
        };
        for (const char * bc : bad_gap_cases) {
            std::istringstream bin(bc);
            std::vector<AskQuestionSpec> bqs;
            std::string berr;
            if (parse_ask_tsv_stream(bin, 16u, PoolSearchMode::kNone, "st9h_bad", bqs, berr)) {
                err = std::string("stage4 selftest 9H: accepted invalid pos_gap row: ") + bc;
                return false;
            }
        }
        // Position overflow bound check (`prefix + pos_gap + len > INT32_MAX`)
        std::string oerr;
        if (!validate_ask_pos_gap_bound(131072ull, 873024ull, 512u, "ok", err) ||
            validate_ask_pos_gap_bound(131072ull, 2147400000ull, 512u, "ovf", oerr)) {
            err = "stage4 selftest 9H: validate_ask_pos_gap_bound mismatch";
            return false;
        }
        // State restore after a question with `pos_gap = 400000` on KvSlotTracker
        KvSlotTracker tr;
        if (!tr.init(/*kv_size=*/1024u, /*reserved_fetch_slots=*/0u, err)) return false;
        for (int32_t p = 0; p < 10; p++) {
            std::vector<int32_t> pos(64);
            for (int32_t j = 0; j < 64; j++) pos[static_cast<size_t>(j)] = p * 64 + j;
            std::vector<int64_t> pred;
            if (!tr.predict_find_slot(64u, pred, err) ||
                !tr.verify_and_commit_batch(0, pos, pred, pred, err)) return false;
        }
        uint32_t rm_ev = 0u;
        if (!tr.apply_seq_rm(0, 256, 384, 639, rm_ev, err)) return false;
        const size_t base_seq0 = tr.seq0_count();
        const uint32_t base_used = tr.used();
        const uint32_t base_vhead = tr.v_head();
        // Decode 80 question tokens at `pos = 640 + 400000 + i`
        const int32_t gap = 400000;
        for (int32_t i = 0; i < 80; i++) {
            const std::vector<int32_t> pos = {640 + gap + i};
            std::vector<int64_t> pred;
            if (!tr.predict_find_slot(1u, pred, err) ||
                !tr.verify_and_commit_batch(0, pos, pred, pred, err)) return false;
        }
        if (tr.max_seq0_pos() != 640 + gap + 79) {
            err = "stage4 selftest 9H: post-gap max_seq0_pos mismatch";
            return false;
        }
        uint32_t rm_tail = 0u;
        if (!tr.apply_seq_rm_tail_after_recurrent_restore(0, 640, rm_tail, err) ||
            rm_tail != 80u || tr.max_seq0_pos() != 639 ||
            tr.seq0_count() != base_seq0 || tr.used() != base_used || tr.v_head() != base_vhead) {
            err = "stage4 selftest 9H: post-gap restore mismatch: " + err;
            return false;
        }
        // `ask.json` includes `pos_gap` and `pos_max_after`
        AskSessionReport rep;
        rep.pool_pages = 8u; rep.window_pages = 4u; rep.default_search = "none";
        rep.prefix_tokens = 640ull; rep.n_layers = 16u; rep.ask_file = "ask.tsv";
        rep.ask_file_sha256 = std::string(64u, '1');
        rep.baseline_recurrent_sha256 = std::string(64u, '2');
        rep.baseline_shelf_sha256 = std::string(64u, '3');
        rep.baseline_prefill_logits_sha256 = std::string(64u, '4');
        rep.total_questions = 1u;
        AskQuestionResult qr;
        qr.id = "F02__Q_g400000"; qr.mode = "score"; qr.search = "none"; qr.search_spec = "none";
        qr.pos_gap = 400000ull; qr.pos_max_after = 400719; qr.has_pos_max_after = true;
        qr.n_prompt = 80u; qr.n_answer = 1u; qr.n_decoded_rows = 80u;
        qr.has_answer_scores = true; qr.all_rank1 = true; qr.answer_nll = {0.2};
        qr.answer_mean_nll = 0.2; qr.answer_nll_sha256 = std::string(64u, '5'); qr.answer_top1 = {1};
        qr.residency_layers = 16u; qr.residency_slots = 8u;
        rep.questions.push_back(qr);
        std::string js;
        if (!build_ask_json(rep, js, err) ||
            js.find("\"pos_gap\":400000") == std::string::npos ||
            js.find("\"pos_max_after\":400719") == std::string::npos) {
            err = "stage4 selftest 9H: ask.json missing pos_gap/pos_max_after: " + err;
            return false;
        }
    }

    // 9I: `--ask-batch-nosearch 0|1` dispatch parity (0 -> exact 1-token path for all modes)
    //    and exact `--batch` boundary slicing (128 tokens = 1 slice, 129 tokens = 2 slices, logit spans).
    {
        // When `ask_batch_nosearch == false` (0), ALL modes take the unchanged 1-token path!
        if (should_batch_ask_question(false, PoolSearchMode::kNone) ||
            should_batch_ask_question(false, PoolSearchMode::kText) ||
            should_batch_ask_question(false, PoolSearchMode::kAttn) ||
            should_batch_ask_question(false, PoolSearchMode::kTextAttn)) {
            err = "stage4 selftest 9I: ask_batch_nosearch=0 must never batch";
            return false;
        }
        // When `ask_batch_nosearch == true` (1), ONLY `search=none` batches; searching questions stay 1-token!
        if (!should_batch_ask_question(true, PoolSearchMode::kNone) ||
            should_batch_ask_question(true, PoolSearchMode::kText) ||
            should_batch_ask_question(true, PoolSearchMode::kAttn) ||
            should_batch_ask_question(true, PoolSearchMode::kTextAttn)) {
            err = "stage4 selftest 9I: ask_batch_nosearch=1 mode filter mismatch";
            return false;
        }
        // Boundary 1: exactly 128 tokens with batch=128 -> 1 slice `[0, 128)`, `is_last=true`
        std::vector<AskBatchSlice> s128;
        if (!plan_ask_nosearch_batches(128u, 128u, 127u, s128, err) ||
            s128.size() != 1u || s128[0].offset != 0u || s128[0].count != 128u ||
            !s128[0].is_last || s128[0].logits_start_in_slice != 127u) {
            err = "stage4 selftest 9I: 128-token boundary mismatch: " + err;
            return false;
        }
        // Boundary 2: 129 tokens with batch=128 -> 2 slices `[0, 128)` + `[128, 1)`
        std::vector<AskBatchSlice> s129;
        if (!plan_ask_nosearch_batches(129u, 128u, 128u, s129, err) ||
            s129.size() != 2u ||
            s129[0].offset != 0u || s129[0].count != 128u || s129[0].is_last ||
            s129[0].logits_start_in_slice != 128u ||
            s129[1].offset != 128u || s129[1].count != 1u || !s129[1].is_last ||
            s129[1].logits_start_in_slice != 0u) {
            err = "stage4 selftest 9I: 129-token boundary mismatch: " + err;
            return false;
        }
        // Cross-boundary multi-token answer: M=128, A=3 -> total=130, logits_from=127
        std::vector<AskBatchSlice> s130;
        if (!plan_ask_nosearch_batches(130u, 128u, 127u, s130, err) ||
            s130.size() != 2u ||
            s130[0].logits_start_in_slice != 127u ||  // j=127 scores answer[0]
            s130[1].offset != 128u || s130[1].count != 2u ||
            s130[1].logits_start_in_slice != 0u) {    // j=0,1 score answer[1], answer[2]
            err = "stage4 selftest 9I: cross-boundary answer logit span mismatch";
            return false;
        }
        // Zero batch size fails closed
        std::string zerr;
        if (plan_ask_nosearch_batches(10u, 0u, 9u, s128, zerr)) {
            err = "stage4 selftest 9I: accepted batch_size==0";
            return false;
        }
    }

    // 9J (e5 `#1912` self-test (ii) + Fix #3):
    //    (a) Preloaded question pages are excluded from BOTH text search (`q_text_banned`) and
    //        attention search (`attn_exclude_mask` / `attn_exclude_ptrs`), and restored as active
    //        candidates on the next question (zero leakage).
    //    (b) `subtract_audit_from_gen_output` removes step & total audit time from `gen.json` metrics.
    {
        PoolRuntimeState rt;
        if (!rt.init(2u, 6u, 16u, {}, err) || !rt.register_initial_pages(6u, err)) return false;
        for (uint32_t p = 0u; p < 12u; p++) {
            if (!rt.mark_page_graduated(p, /*pin=*/(p < 2u), err)) return false;
        }
        // Build real TextPageIndex with distinctive markers on pages 3, 5, 7
        const size_t PT = 64u;
        std::vector<int32_t> doc(16u * PT, 1);
        doc[3u * PT + 4u] = 9101; doc[3u * PT + 5u] = 9102;
        doc[5u * PT + 4u] = 9101; doc[5u * PT + 5u] = 9102;
        doc[7u * PT + 4u] = 9101; doc[7u * PT + 5u] = 9102;
        tat_text_index::TextPageIndex tidx(4u, 2u, PT);
        tidx.set_freeze_far(true);
        tidx.append_batch(doc.data(), doc.size());
        tidx.advance_far_to(12u);

        tat_text_index::PageMask base_banned;
        base_banned.reserve(16u);
        base_banned.add(0u);
        base_banned.add(1u);

        // Build real FastPageSearch with aligned K-means on pages 3, 5, 7 (only where the CPU can run it)
        const bool with_attn = fps::FastPageSearch::cpu_supports_avx512_vnni();
        fps::FastPageSearch fsearch;
        fps::Config fcfg;
        fcfg.n_layers = 2;
        fcfg.n_head = 4;
        fcfg.n_kv = 2;
        fcfg.dim = 256;
        fcfg.scale = 1.0f / 16.0f;
        fcfg.max_pages = 16;
        fcfg.n_threads = 1;
        if (with_attn && !fsearch.init(fcfg, err)) {
            err = "stage4 selftest 9J: FastPageSearch::init failed: " + err;
            return false;
        }
        std::vector<float> km(static_cast<size_t>(2 * 256), 0.0f);
        for (uint32_t p = 0u; with_attn && p < 12u; p++) {
            const float val = (p == 3u) ? 4.0f : ((p == 5u) ? 3.0f : ((p == 7u) ? 2.0f : 0.1f));
            std::fill(km.begin(), km.end(), 0.0f);
            for (int kv = 0; kv < 2; kv++) {
                km[static_cast<size_t>(kv) * 256u + 0u] = val;
            }
            for (int L = 0; L < 2; L++) {
                int got_idx = -1;
                if (!fsearch.add_page(L, km.data(), err, &got_idx) || got_idx != static_cast<int>(p)) {
                    err = "stage4 selftest 9J: FastPageSearch::add_page failed: " + err;
                    return false;
                }
            }
        }
        std::vector<float> q_vec(static_cast<size_t>(2 * 4 * 256), 0.0f);
        for (int L = 0; L < 2; L++) {
            for (int h = 0; h < 4; h++) {
                q_vec[(static_cast<size_t>(L) * 4u + static_cast<size_t>(h)) * 256u + 0u] = 1.0f;
            }
        }

        AskBaselineState base;
        std::vector<uint8_t> fake_rec = {1, 2, 3, 4};
        const std::string fake_sha(64u, 'c');
        if (!capture_ask_baseline(1024ull, 12u, rt, &tidx, fake_rec, fake_sha, fake_sha, fake_sha, base, err)) {
            return false;
        }

        // Question 1: preload {3, 5} -> MUST be excluded from BOTH text and attn search!
        tat_text_index::PageMask q1_banned;
        apply_ask_preload_search_exclusions({3, 5}, rt, &base_banned, q1_banned);
        tidx.append(9101);
        tidx.append(9102);
        const auto rk_q1_text = tidx.rank(8u, 1, &q1_banned, 7);
        bool saw7_q1 = false;
        for (uint32_t p : rk_q1_text) {
            if (p == 3u || p == 5u) {
                err = "stage4 selftest 9J: preloaded page leaked into Q1 text search: " + std::to_string(p);
                return false;
            }
            if (p == 7u) saw7_q1 = true;
        }
        if (!saw7_q1) {
            err = "stage4 selftest 9J: Q1 text search missed non-preloaded candidate page 7";
            return false;
        }

        std::vector<int> top_q1(2u * 4u, -1);
        std::vector<int> cnt_q1(2u, 0);
        if (with_attn && (!fsearch.submit_f32_ptrs(q_vec.data(), 4, rt.attn_exclude_ptrs.data(), err) ||
            !fsearch.wait(top_q1.data(), cnt_q1.data(), err))) {
            err = "stage4 selftest 9J: Q1 FastPageSearch failed: " + err;
            return false;
        }
        for (int L = 0; with_attn && L < 2; L++) {
            bool saw7_attn = false;
            for (int k = 0; k < cnt_q1[static_cast<size_t>(L)]; k++) {
                const int p = top_q1[static_cast<size_t>(L) * 4u + static_cast<size_t>(k)];
                if (p == 3 || p == 5) {
                    err = "stage4 selftest 9J: preloaded page leaked into Q1 attn search: " + std::to_string(p);
                    return false;
                }
                if (p == 7) saw7_attn = true;
            }
            if (!saw7_attn) {
                err = "stage4 selftest 9J: Q1 attn search missed non-preloaded candidate page 7";
                return false;
            }
        }

        // Restore baseline for Question 2 (no preload) -> {3, 5} MUST return to BOTH searches!
        rt.is_pinned = base.is_pinned;
        rt.attn_exclude_mask = base.attn_exclude_mask;
        rt.attn_exclude_ptrs.assign(2u, rt.attn_exclude_mask.data());
        if (!tidx.truncate_tokens(base.text_token_count)) {
            err = "stage4 selftest 9J: truncate_tokens failed";
            return false;
        }
        tidx.append(9101);
        tidx.append(9102);
        const auto rk_q2_text = tidx.rank(8u, 1, &base_banned, 7);
        bool saw3_t = false, saw5_t = false;
        for (uint32_t p : rk_q2_text) {
            if (p == 3u) saw3_t = true;
            if (p == 5u) saw5_t = true;
        }
        if (!saw3_t || !saw5_t) {
            err = "stage4 selftest 9J: preloaded pages {3,5} did not return to Q2 text search";
            return false;
        }
        std::vector<int> top_q2(2u * 4u, -1);
        std::vector<int> cnt_q2(2u, 0);
        if (with_attn && (!fsearch.submit_f32_ptrs(q_vec.data(), 4, rt.attn_exclude_ptrs.data(), err) ||
            !fsearch.wait(top_q2.data(), cnt_q2.data(), err))) {
            err = "stage4 selftest 9J: Q2 FastPageSearch failed: " + err;
            return false;
        }
        for (int L = 0; with_attn && L < 2; L++) {
            bool saw3_a = false, saw5_a = false;
            for (int k = 0; k < cnt_q2[static_cast<size_t>(L)]; k++) {
                const int p = top_q2[static_cast<size_t>(L) * 4u + static_cast<size_t>(k)];
                if (p == 3) saw3_a = true;
                if (p == 5) saw5_a = true;
            }
            if (!saw3_a || !saw5_a) {
                err = "stage4 selftest 9J: preloaded pages {3,5} did not return to Q2 attn search";
                return false;
            }
        }

        // Fix #3 check: `subtract_audit_from_gen_output`
        x13_gen::GenArmOutput gout;
        gout.ms_per_token = {1.0, 25.0, 12.0};
        gout.gen_seconds = 0.038;
        subtract_audit_from_gen_output(gout, {0.020, 0.002}, 0.022);
        if (std::fabs(gout.ms_per_token[0] - 1.0) > 1e-9 ||
            std::fabs(gout.ms_per_token[1] - 5.0) > 1e-9 ||
            std::fabs(gout.ms_per_token[2] - 10.0) > 1e-9 ||
            std::fabs(gout.gen_seconds - 0.016) > 1e-9) {
            err = "stage4 selftest 9J: subtract_audit_from_gen_output values mismatch";
            return false;
        }
        subtract_audit_from_gen_output(gout, {1.0, 1.0}, 1.0);
        if (gout.ms_per_token[1] != 0.0 || gout.ms_per_token[2] != 0.0 || gout.gen_seconds != 0.0) {
            err = "stage4 selftest 9J: subtract_audit_from_gen_output failed to clamp at 0";
            return false;
        }
    }

    // 9S: `--ask-stdin` line checks (accept once; refuse bad lines without changing the seen ids)
    {
        AskStdinLimits lim;
        lim.total_prefix_pages = 16u;
        lim.default_search = PoolSearchMode::kNone;
        lim.prefix_tokens = 1024ull;
        lim.max_cells = 12ull;
        lim.n_vocab = 100;
        lim.squeeze_on = true;
        lim.pool_pages = 8u;                                       // 3 scaffold pages below `cur_far` leave 5 slots
        lim.cur_far = 12u;
        const std::vector<uint8_t> pins = {1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0};
        lim.base_pinned = &pins;
        lim.text_m = 2u;
        lim.attn_m = 3u;
        std::unordered_set<std::string> seen;
        AskQuestionSpec q;
        const std::string ok1 = "Q1\t1,2,3\t-\t0,5\t9\t7\t0\t1\tnone\t0\t1";
        if (!accept_ask_stdin_line(ok1, lim, seen, q, err) || q.id != "Q1" || q.prompt_tokens.size() != 3u ||
            q.preload_pages.size() != 2u || q.max_new != 9u || q.seed != 7ull || seen.size() != 1u) {
            err = "stage4 selftest 9S good line failed: " + err;
            return false;
        }
        const std::vector<std::pair<std::string, std::string>> bad = {
            {"q1\t1,2,3\t-\t0,5\t9\t7\t0\t1\tnone\t0\t1", "already used"},          // same id, other case
            {"Q2\t1,2,3\t-\t0,5\t10\t7\t0\t1\tnone\t0\t1", "--ask-max-cells"},      // one token too many
            {"Q3\t1,2,100\t-\t0\t2\t7\t0\t1\tnone\t0\t1", "vocabulary"},
            {"Q4\t1,2\t3,100\t0\t0\t0\t0\t1\tnone\t0\t1", "vocabulary"},
            {"Q5\t1,2\t-\t0\t2\t7\t0\t1\ttext\t0\t1", "text search"},
            {"Q6\t1,2\t-\t0\t2\t7\t0\t1\tattn\t0\t1", "attention search"},
            {"Q7\t1,2\t-\t0\t2\t7\t0\t1\tnone\t64\t1", "pos_gap"},
            {"Q8\t1,2\t-\t16\t2\t7\t0\t1\tnone\t0\t1", ""},                         // page out of range
            {"Q9\t1,2\t-", ""},                                                     // too few columns
            {"R1\t1,2\t-\t2,3,4,5,6,8\t2\t7\t0\t1\tnone\t0\t1", "page slots"},      // 6 new pages, 5 slots
            {"R2\t1,2\t-\t0-15\t2\t7\t0\t1\tnone\t0\t1", "page slots"},
            {"NUL\t1,2\t-\t0\t2\t7\t0\t1\tnone\t0\t1", "device name"},
            {"com1\t1,2\t-\t0\t2\t7\t0\t1\tnone\t0\t1", "device name"},
            {"R3\t1,2\t-\t0\t18446744073709551615\t7\t0\t1\tnone\t0\t1", ""},   // never a wrapped number
            {"", ""},
        };
        for (const auto & b : bad) {
            std::string berr;
            AskQuestionSpec bq;
            if (accept_ask_stdin_line(b.first, lim, seen, bq, berr) || berr.empty() ||
                berr.find(b.second) == std::string::npos || seen.size() != 1u) {
                err = "stage4 selftest 9S bad line accepted or wrong reason: '" + b.first + "' -> '" + berr + "'";
                return false;
            }
        }
        // exactly full: 5 new pages + 2 scaffold pages + 1 page of the recent window
        std::string ferr;
        AskQuestionSpec fq;
        if (!accept_ask_stdin_line("F1\t1,2\t-\t0,2,3,4,5,6,7,13\t2\t7\t0\t1\tnone\t0\t1", lim, seen, fq, ferr) || seen.size() != 2u) {
            err = "stage4 selftest 9S full pool refused: " + ferr;
            return false;
        }
        lim.text_ready = true;
        lim.attn_ready = true;
        // with a search the same pool holds fewer pages: 2 (text) + 3 (attention) slots stay free
        if (accept_ask_stdin_line("F2\t1,2\t-\t2\t2\t7\t0\t1\ttext+attn\t0\t1", lim, seen, fq, ferr) ||
            ferr.find("page slots") == std::string::npos ||
            !accept_ask_stdin_line("F3\t1,2\t-\t0,1,7\t2\t7\t0\t1\ttext+attn\t0\t1", lim, seen, fq, ferr) ||
            !accept_ask_stdin_line("F4\t1,2\t-\t2,3\t2\t7\t0\t1\tattn\t0\t1", lim, seen, fq, ferr) ||
            accept_ask_stdin_line("F5\t1,2\t-\t2,3,4\t2\t7\t0\t1\tattn\t0\t1", lim, seen, fq, ferr) || seen.size() != 4u) {
            err = "stage4 selftest 9S room for the search is wrong: " + ferr;
            return false;
        }
        lim.text_ready = false;
        lim.attn_ready = false;
        lim.squeeze_on = false;
        std::string berr;
        AskQuestionSpec bq;
        if (accept_ask_stdin_line("QA\t1,2\t-\t0\t2\t7\t0\t1\tnone\t0\t1", lim, seen, bq, berr) ||
            berr.find("pos_squeeze column") == std::string::npos) {
            err = "stage4 selftest 9S squeeze column accepted without a squeeze: " + berr;
            return false;
        }
        lim.text_ready = true;
        if (!accept_ask_stdin_line("QB\t1,2\t3,4\t0\t0\t0\t0\t1\ttext\t0", lim, seen, bq, berr) || bq.is_generation()) {
            err = "stage4 selftest 9S scoring line refused: " + berr;
            return false;
        }
        // with drafts a written answer must use search=none (also when the search comes from the default); scoring may search
        lim.mtp_draft = 2;
        lim.default_search = PoolSearchMode::kText;
        const size_t n_seen = seen.size();
        for (const char * bad_line : {"M1\t1,2\t-\t0\t2\t7\t0\t1\ttext\t0", "M1\t1,2\t-\t0\t2\t7\t0\t1\tdefault\t0"}) {
            if (accept_ask_stdin_line(bad_line, lim, seen, bq, berr) ||
                berr.find("search=none") == std::string::npos || seen.size() != n_seen) {
                err = "stage4 selftest 9S drafts: a line with a search was accepted: " + berr;
                return false;
            }
        }
        if (!accept_ask_stdin_line("M1\t1,2\t-\t0\t2\t7\t0\t1\tnone\t0", lim, seen, bq, berr) || !bq.is_generation() ||
            !accept_ask_stdin_line("M2\t1,2\t3,4\t0\t0\t0\t0\t1\ttext\t0", lim, seen, bq, berr) || bq.is_generation()) {
            err = "stage4 selftest 9S drafts: a good line was refused: " + berr;
            return false;
        }
    }

    // 9W: the draft counts of a question are the same in `ask.json` and in the `@@ANS` line, and appear only with `--mtp-draft > 0`
    {
        AskQuestionResult qr;
        qr.id = "M1"; qr.mode = "gen"; qr.search = "none"; qr.search_spec = "none";
        qr.has_mtp = true; qr.mtp_rounds = 3ull; qr.mtp_drafted = 6ull; qr.mtp_accepted = 4ull; qr.mtp_head_seconds = 0.5;
        const std::string want = "\"mtp\":{\"rounds\":3,\"drafted\":6,\"accepted\":4,\"head_seconds\":" + x13_gen::json_format_double(0.5) + ",\"text_rounds\":0,\"text_drafted\":0,\"text_accepted\":0,\"loose\":0},";
        AskSessionReport rep;
        rep.questions.push_back(qr);
        for (const int32_t n : {0, 2}) {
            for (const bool drafted : {false, true}) {
                rep.mtp_draft = n;
                rep.questions[0].has_mtp = drafted;
                std::ostringstream one;
                std::string all;
                if (!append_ask_question_json(one, rep.questions[0], false, n, err) || !build_ask_json(rep, all, err)) {
                    err = "stage4 selftest 9W: " + err;
                    return false;
                }
                const std::string part = n == 0 ? "" : (drafted ? want : "\"mtp\":null,");
                const bool named = one.str().find("\"mtp\"") != std::string::npos;
                if (named != (n > 0) || one.str().find(part) == std::string::npos || all.find(one.str()) == std::string::npos ||
                    (all.find("\"mtp_draft\":2,") != std::string::npos) != (n > 0)) {
                    err = "stage4 selftest 9W: wrong draft counts: " + one.str();
                    return false;
                }
            }
        }
    }

    // 9U: hexadecimal text of `tok` lines
    {
        std::string out;
        std::string herr;
        if (!decode_hex_utf8("e4bc9A41", out, herr) || out != "\xE4\xBC\x9A" "A") {
            err = "stage4 selftest 9U good text failed: " + herr;
            return false;
        }
        for (const char * b : {"", "e4b", "zz", "e4bc", "ff"}) {
            herr.clear();
            if (decode_hex_utf8(b, out, herr) || herr.empty() || !out.empty()) {
                err = std::string("stage4 selftest 9U bad text accepted: ") + b;
                return false;
            }
        }
    }

    // 9T: `Utf8Stream` never splits a character and keeps every byte
    {
        const std::string whole = "a\xE4\xBC\x9A\xE8\xAD\xB0 \xF0\x9F\x99\x82" "b";
        for (size_t step = 1u; step <= whole.size(); step++) {
            Utf8Stream us;
            std::string got;
            for (size_t i = 0u; i < whole.size(); i += step) {
                const std::string part = us.push(whole.substr(i, step));
                if (!x13_gen::is_valid_utf8(part)) {
                    err = "stage4 selftest 9T: a split character was handed out";
                    return false;
                }
                got += part;
            }
            if (got != whole || !us.pending.empty()) {
                err = "stage4 selftest 9T: bytes were lost at step=" + std::to_string(step);
                return false;
            }
        }
        // the answer stops in the middle of a character: nothing may be lost, and the text equals `gen_text`
        for (const char * w : {"a\xE4\xBC", "\xF0\x9F\x99", "ab\xC0", "\xF5", "x\xE4\xBC\x9A", "\xFFz\xE8"}) {
            const std::string raw = w;
            for (size_t step = 1u; step <= raw.size(); step++) {
                Utf8Stream cut;
                std::string got;
                for (size_t i = 0u; i < raw.size(); i += step) got += cut.push(raw.substr(i, step));
                got += cut.flush();
                if (got != x13_gen::sanitize_utf8(raw) || !cut.pending.empty() || !cut.flush().empty()) {
                    err = "stage4 selftest 9T: the end of a cut answer differs from gen_text";
                    return false;
                }
            }
        }
        Utf8Stream lead;
        if (lead.push("a\xC1") != "a\xEF\xBF\xBD" || !lead.pending.empty()) {
            err = "stage4 selftest 9T: a byte that starts no character was kept waiting";
            return false;
        }
        Utf8Stream bad;
        const std::string r = bad.push("x\x80\x80\x80\x80\x80y");
        if (!x13_gen::is_valid_utf8(r) || r.front() != 'x' || r.back() != 'y') {
            err = "stage4 selftest 9T: broken bytes were not replaced";
            return false;
        }
    }

    // 9V: `read_line_limited` skips the rest of a line that is too long and goes on with the next one
    {
        std::istringstream in("abc\nabcd\nabcde\n\nlast");
        std::string got;
        std::string ln;
        bool longer = false;
        while (read_line_limited(in, 4u, ln, longer)) got += ln + (longer ? "!|" : "|");
        if (got != "abc|abcd|abcd!||last|" || read_line_limited(in, 4u, ln, longer)) {
            err = "stage4 selftest 9V: wrong lines: " + got;
            return false;
        }
    }

    return true;
}

}  // namespace x15_mini
