#pragma once

// Drafting with the model's own NextN (MTP) head during generation (`--mtp-draft N`)
//
//   - `gen_loop.hpp` is unchanged and still feeds one token at a time. Rows computed ahead wait in `RowStore`
//     and are handed out only when the loop really feeds the drafted token, so every written token is chosen
//     from the main model's own logits.
//   - The order of work and the pairing of tokens with hidden rows follow llama.cpp `common/speculative.cpp`
//     (`common_speculative_impl_draft_mtp`, commit 41c86f7): one head, own memory, no chained drafts, p_min = 0.
//   - The head sees the question and the text written so far, not the document (its rows were never computed).
//   - Every failure is an error. There is no silent fallback to word-by-word generation.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "platform.hpp"

#include "llama-ext.h"
#include "llama.h"

namespace x15_mtp {

// llama_mtp_set_draft_vocab is not in the released llama.dll, only in a patched build. A direct call would keep this program from starting there, so it is looked up by name.
// Without it, only `--mtp-vocab-file` is refused.
constexpr int32_t kNoDraftVocabFunction = -100;
inline int32_t set_draft_vocab_if_there(llama_context * ctx, const int32_t * ids, int32_t n_ids) {
    using fn_t = int32_t (*)(llama_context *, const int32_t *, int32_t);
#ifdef _WIN32
    const char * const name = "?llama_mtp_set_draft_vocab@@YAHPEAUllama_context@@PEBHH@Z";
#else
    const char * const name = "_Z25llama_mtp_set_draft_vocabP13llama_contextPKii";
#endif
    const HMODULE h = GetModuleHandleA(TAT_LIBRARY("llama"));
    const FARPROC f = h == nullptr ? nullptr : GetProcAddress(h, name);
    return f == nullptr ? kNoDraftVocabFunction : reinterpret_cast<fn_t>(reinterpret_cast<void *>(f))(ctx, ids, n_ids);
}

constexpr int32_t kMaxDraft = 8;
constexpr uint64_t kPosBlock = 1024u;  // equals `kPosSqueezeStep`: one batch must stay inside one position block

// How many words may be drafted when the row at `logical_pos` is computed.
// `feeds_left`: how many tokens the generation loop can still feed after this one.
inline size_t plan_draft_len(int32_t n_draft, size_t feeds_left, uint64_t logical_pos) noexcept {
    if (n_draft <= 0) {
        return 0u;
    }
    const uint64_t rest = kPosBlock - 1u - (logical_pos % kPosBlock);
    return (std::min)({static_cast<size_t>(n_draft), feeds_left, static_cast<size_t>(rest)});
}

// Logits of the drafted rows of the last batch, waiting until the loop feeds exactly those tokens.
class RowStore {
public:
    void open(const std::vector<int32_t> & drafts) {
        drafts_ = drafts;
        next_ = 0u;
        open_ = true;
        if (rows_.size() < drafts_.size()) {
            rows_.resize(drafts_.size());
        }
    }
    void close() noexcept {
        drafts_.clear();
        next_ = 0u;
        open_ = false;
    }
    std::vector<float> & row(size_t i) { return rows_.at(i); }

    // True when `fed` is the next drafted token: its logits move to `out`.
    bool take(int32_t fed, std::vector<float> & out) {
        if (!open_ || next_ >= drafts_.size() || drafts_[next_] != fed) {
            return false;
        }
        out.swap(rows_[next_]);
        next_++;
        return true;
    }
    bool is_open() const noexcept { return open_; }
    size_t drafted() const noexcept { return drafts_.size(); }
    size_t accepted() const noexcept { return next_; }
    size_t waiting() const noexcept { return drafts_.size() - next_; }
    int32_t next_draft() const noexcept { return open_ && next_ < drafts_.size() ? drafts_[next_] : -1; }

private:
    std::vector<int32_t> drafts_;
    std::vector<std::vector<float>> rows_;
    size_t next_ = 0u;
    bool open_ = false;
};

class Head {
public:
    Head() = default;
    Head(const Head &) = delete;
    Head & operator=(const Head &) = delete;
    ~Head() { release(); }

    void release() noexcept {
        if (batch_ != nullptr) {
            llama_batch_ext_free(batch_);
            batch_ = nullptr;
        }
        if (ctx_ != nullptr) {
            llama_free(ctx_);
            ctx_ = nullptr;
        }
        tgt_ = nullptr;
    }
    bool ready() const noexcept { return ctx_ != nullptr; }
    uint32_t n_ctx() const noexcept { return ctx_ ? llama_n_ctx(ctx_) : 0u; }

    // `max_rows`: most rows (question + written text) that one question can have.
    bool init(
        llama_model * model,
        llama_context * ctx_tgt,
        size_t max_rows,
        uint32_t n_batch,
        int32_t n_draft,
        int32_t n_threads,
        const std::vector<int32_t> & draft_vocab,  // empty = the whole vocabulary
        bool chain,                                 // all drafts of a round in one computation
        std::string & err
    ) {
        release();
        if (n_draft < 1 || n_draft > kMaxDraft) {
            err = "MTP_INIT_FAIL: draft length out of range";
            return false;
        }
        if (llama_model_n_layer_nextn(model) != 1) {
            err = "MTP_INIT_FAIL: this model file has " + std::to_string(llama_model_n_layer_nextn(model)) +
                  " NextN layers (exactly 1 is supported)";
            return false;
        }
        if (llama_n_rs_seq(ctx_tgt) < static_cast<uint32_t>(n_draft)) {
            err = "MTP_INIT_FAIL: the main context keeps only " + std::to_string(llama_n_rs_seq(ctx_tgt)) +
                  " recurrent snapshots, " + std::to_string(n_draft) + " needed";
            return false;
        }
        llama_context_params cp = llama_context_default_params();
        cp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
        cp.ctx_other = ctx_tgt;
        cp.n_ctx = static_cast<uint32_t>(((max_rows + static_cast<size_t>(n_draft) + 8u + 255u) / 256u) * 256u);
        cp.n_batch = (std::max)(n_batch, static_cast<uint32_t>(2 * kMaxDraft + 4));
        cp.n_ubatch = cp.n_batch;
        cp.n_seq_max = 1u;
        cp.n_rs_seq = static_cast<uint32_t>(n_draft);
        cp.type_k = GGML_TYPE_F16;
        cp.type_v = GGML_TYPE_F16;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.offload_kqv = true;
        if (n_threads > 0) {
            cp.n_threads = n_threads;
            cp.n_threads_batch = n_threads;
        }
        ctx_ = llama_init_from_model(model, cp);
        if (ctx_ == nullptr) {
            err = "MTP_INIT_FAIL: llama_init_from_model returned null for the NextN head";
            return false;
        }
        batch_ = llama_batch_ext_init(ctx_);
        if (batch_ == nullptr) {
            err = "MTP_INIT_FAIL: llama_batch_ext_init returned null";
            release();
            return false;
        }
        tgt_ = ctx_tgt;
        n_batch_ = llama_n_batch(ctx_);
        n_embd_ = static_cast<size_t>(llama_model_n_embd_out(model));
        n_vocab_ = llama_vocab_n_tokens(llama_model_get_vocab(model));
        if (n_embd_ == 0u || n_vocab_ <= 0 || llama_n_ctx(ctx_) < cp.n_ctx) {
            err = "MTP_INIT_FAIL: unexpected head geometry";
            release();
            return false;
        }
        llama_set_embeddings_nextn(ctx_, true, /*masked=*/true);
        if (!draft_vocab.empty()) {
            const int32_t rc = set_draft_vocab_if_there(ctx_, draft_vocab.data(), static_cast<int32_t>(draft_vocab.size()));
            if (rc != 0) {
                err = rc == kNoDraftVocabFunction ? std::string("MTP_INIT_FAIL: this " TAT_LIBRARY("llama") " has no llama_mtp_set_draft_vocab; run without --mtp-vocab-file")
                                                  : "MTP_INIT_FAIL: llama_mtp_set_draft_vocab returned " + std::to_string(rc);
                release();
                return false;
            }
        }
        chain_ = chain;
        if (chain_ && (llama_mtp_chain_support(ctx_) & 1) == 0) {
            err = "MTP_INIT_FAIL: this library cannot chain drafts here";
            release();
            return false;
        }
        return begin_question(err);
    }

    // Forget everything: the next row is the first row of a question.
    bool begin_question(std::string & err) {
        if (!ready()) {
            err = "MTP_FAIL: head is not initialised";
            return false;
        }
        llama_memory_clear(llama_get_memory(ctx_), /*data=*/false);
        end_ = 0u;
        held_tok_.clear();
        held_h_.clear();
        base_ = 0u;
        verify_h_.clear();
        prev_h_.assign(n_embd_, 0.0f);
        return true;
    }

    // Call after the main context has computed `n` prompt rows in one batch (its NextN rows must be on, unmasked).
    bool observe_prompt(const llama_token * toks, size_t n, std::string & err) {
        if (!flush_held(err)) {
            return false;
        }
        const float * h = tgt_rows(n, err);
        if (h == nullptr) {
            return false;
        }
        for (size_t off = 0u; off < n; off += n_batch_) {
            const size_t m = (std::min)(static_cast<size_t>(n_batch_), n - off);
            llama_batch_ext_clear(batch_);
            for (size_t j = 0u; j < m; j++) {
                const size_t k = off + j;
                if (!add_row(toks[k], end_ + j, k == 0u ? prev_h_.data() : h + (k - 1u) * n_embd_, false, nullptr, err)) {
                    return false;
                }
            }
            if (!run("prompt", err)) {
                return false;
            }
            end_ += m;
        }
        std::memcpy(prev_h_.data(), h + (n - 1u) * n_embd_, n_embd_ * sizeof(float));
        return true;
    }

    // Draft `k` words that may follow `last` (the token the main model is about to compute). k = 0 is allowed.
    bool draft(llama_token last, size_t k, std::vector<int32_t> & out, std::string & err) {
        out.clear();
        if (!drop_draft_rows(err)) {
            return false;
        }
        if (k == 0u) {
            return true;
        }
        if (held_tok_.size() + 1u > n_batch_) {
            if (!flush_held(err)) {
                return false;
            }
        }
        const size_t held = held_tok_.size();
        llama_batch_ext_clear(batch_);
        for (size_t j = 0u; j < held; j++) {
            if (!add_row(held_tok_[j], end_ + j, held_h_.data() + j * n_embd_, false, nullptr, err)) {
                return false;
            }
        }
        int32_t idx = -1;
        if (chain_) {
            // [held rows, `last`, one placeholder row per later draft]: the library fills the placeholders itself
            if (held + k > n_batch_) {
                err = "MTP_DRAFT_FAIL: chained batch is too large";
                return false;
            }
            for (size_t j = 0u; j < k; j++) {
                if (!add_row(last, end_ + held + j, prev_h_.data(), j == 0u, nullptr, err)) {
                    return false;
                }
            }
            llama_set_mtp_chain(ctx_, static_cast<int32_t>(k));
            const bool ok = run("chained draft", err);
            llama_set_mtp_chain(ctx_, 0);
            const llama_token * ids = ok ? llama_get_mtp_chain_ids(ctx_) : nullptr;
            if (ids == nullptr) {
                if (err.empty()) {
                    err = "MTP_DRAFT_FAIL: chained drafts returned nothing";
                }
                return false;
            }
            for (size_t j = 0u; j < k; j++) {
                if (ids[j] < 0 || ids[j] >= n_vocab_) {
                    err = "MTP_DRAFT_FAIL: chained draft outside the vocabulary";
                    return false;
                }
                out.push_back(static_cast<int32_t>(ids[j]));
            }
            end_ += held;
            held_tok_.clear();
            held_h_.clear();
            return true;
        }
        if (!add_row(last, end_ + held, prev_h_.data(), true, &idx, err) || !run("draft", err)) {
            return false;
        }
        end_ += held;
        held_tok_.clear();
        held_h_.clear();

        for (size_t j = 0u; j < k; j++) {
            const float * lg = llama_get_logits_ith(ctx_, idx);
            if (lg == nullptr) {
                err = "MTP_DRAFT_FAIL: no logits from the head";
                return false;
            }
            const llama_token id = static_cast<llama_token>(std::max_element(lg, lg + n_vocab_) - lg);
            out.push_back(static_cast<int32_t>(id));
            if (j + 1u == k) {
                break;
            }
            const float * h = llama_get_embeddings_nextn_ith(ctx_, idx);
            if (h == nullptr) {
                err = "MTP_DRAFT_FAIL: no hidden row from the head";
                return false;
            }
            llama_batch_ext_clear(batch_);
            if (!add_row(id, end_ + 1u + j, h, true, &idx, err) || !run("draft", err)) {
                return false;
            }
        }
        return true;
    }

    // Call after the main context has computed the batch [last, drafts...] (`n` rows).
    bool after_verify(const llama_token * toks, size_t n, std::string & err) {
        // rows of rounds that did not ask the head (drafts copied from the text) wait here with the new ones
        if (held_tok_.size() + n + static_cast<size_t>(kMaxDraft) + 1u > n_batch_ && (!drop_draft_rows(err) || !flush_held(err))) {
            return false;
        }
        const float * h = tgt_rows(n, err);
        if (h == nullptr) {
            return false;
        }
        verify_h_.assign(h, h + n * n_embd_);
        const size_t base = held_tok_.size();
        base_ = base;
        held_tok_.insert(held_tok_.end(), toks, toks + n);
        held_h_.resize((base + n) * n_embd_);
        std::memcpy(held_h_.data() + base * n_embd_, prev_h_.data(), n_embd_ * sizeof(float));
        if (n > 1u) {
            std::memcpy(held_h_.data() + (base + 1u) * n_embd_, h, (n - 1u) * n_embd_ * sizeof(float));
        }
        std::memcpy(prev_h_.data(), h + (n - 1u) * n_embd_, n_embd_ * sizeof(float));
        return true;
    }

    // Keep the fed token and the first `n_accepted` drafts of the last batch.
    bool accept(size_t n_accepted, std::string & err) {
        const size_t rows = n_embd_ ? verify_h_.size() / n_embd_ : 0u;
        if (rows == 0u || n_accepted + 1u > rows || held_tok_.size() != base_ + rows) {
            err = "MTP_ACCEPT_FAIL: accepted=" + std::to_string(n_accepted) + " rows=" + std::to_string(rows) +
                  " held=" + std::to_string(held_tok_.size());
            return false;
        }
        std::memcpy(prev_h_.data(), verify_h_.data() + n_accepted * n_embd_, n_embd_ * sizeof(float));
        held_tok_.resize(base_ + n_accepted + 1u);
        held_h_.resize((base_ + n_accepted + 1u) * n_embd_);
        verify_h_.clear();
        return true;
    }

private:
    const float * tgt_rows(size_t n, std::string & err) {
        const float * h = n > 0u ? llama_get_embeddings_nextn_ith(tgt_, 0) : nullptr;
        if (h == nullptr || llama_get_embeddings_nextn_ith(tgt_, static_cast<int32_t>(n - 1u)) != h + (n - 1u) * n_embd_) {
            err = "MTP_FAIL: hidden rows of the main model are not available";
            return nullptr;
        }
        return h;
    }

    bool add_row(llama_token tok, size_t pos, const float * h, bool output, int32_t * idx_out, std::string & err) {
        if (pos >= static_cast<size_t>(llama_n_ctx(ctx_))) {
            err = "MTP_FAIL: head memory is full (row " + std::to_string(pos) + ")";
            return false;
        }
        const int32_t i = llama_batch_ext_add_token(batch_, 0, tok);
        const llama_pos p = static_cast<llama_pos>(pos);
        if (i < 0 || !llama_batch_ext_set_pos(batch_, i, &p) ||
            !llama_batch_ext_set_embd_state(batch_, i, llama_embd{h, 1u, n_embd_}) ||
            (output && !llama_batch_ext_set_output_logits(batch_, i, true))) {
            err = "MTP_FAIL: cannot add row " + std::to_string(pos) + " to the head batch";
            return false;
        }
        if (idx_out != nullptr) {
            *idx_out = i;
        }
        return true;
    }

    bool run(const char * what, std::string & err) {
        const int32_t rc = llama_process(ctx_, LLAMA_PROCESS_TYPE_DECODE, batch_);
        if (rc != 0) {
            err = std::string("MTP_FAIL: head ") + what + " returned rc=" + std::to_string(rc);
            return false;
        }
        return true;
    }

    // Rows at positions >= end_ came from drafting (the head's own hidden rows): replace them by the real ones.
    bool drop_draft_rows(std::string & err) {
        if (!llama_memory_seq_rm(llama_get_memory(ctx_), 0, static_cast<llama_pos>(end_), -1)) {
            err = "MTP_FAIL: cannot drop drafted rows from the head memory";
            return false;
        }
        return true;
    }

    bool flush_held(std::string & err) {
        if (held_tok_.empty()) {
            return true;
        }
        if (!drop_draft_rows(err)) {
            return false;
        }
        llama_batch_ext_clear(batch_);
        for (size_t j = 0u; j < held_tok_.size(); j++) {
            if (!add_row(held_tok_[j], end_ + j, held_h_.data() + j * n_embd_, false, nullptr, err)) {
                return false;
            }
        }
        if (!run("catch-up", err)) {
            return false;
        }
        end_ += held_tok_.size();
        held_tok_.clear();
        held_h_.clear();
        return true;
    }

    llama_context * ctx_ = nullptr;
    llama_context * tgt_ = nullptr;
    llama_batch_ext * batch_ = nullptr;
    uint32_t n_batch_ = 0u;
    size_t n_embd_ = 0u;
    int32_t n_vocab_ = 0;
    size_t end_ = 0u;                   // rows [0, end_) of the head memory are real
    size_t base_ = 0u;                  // held rows of earlier rounds
    bool chain_ = false;
    std::vector<llama_token> held_tok_; // real rows not yet in the head memory
    std::vector<float> held_h_;
    std::vector<float> verify_h_;       // hidden rows of the last verify batch
    std::vector<float> prev_h_;         // hidden row that belongs to the next token
};

// Drafts copied from the text the answer is written from: the words that followed the longest earlier copy of the last
// words. Sources are the question's pages, the question itself and the words written so far.
class TextLookup {
public:
    void begin(std::vector<std::vector<int32_t>> sources) {
        src_ = std::move(sources);
        at_.clear();
        for (size_t s = 0u; s < src_.size(); s++) {
            for (size_t p = 1u; p + 1u < src_[s].size(); p++) {
                at_[key(src_[s][p - 1u], src_[s][p])].push_back((static_cast<uint64_t>(s) << 32) | p);
            }
        }
    }
    // `hist`: question + written words, the last one is the word being computed. Needs at least `min_match` (>= 2) equal words.
    size_t find(const std::vector<int32_t> & hist, size_t min_match, size_t n_max, std::vector<int32_t> & out) const {
        out.clear();
        if (hist.size() < 2u || n_max == 0u) {
            return 0u;
        }
        constexpr size_t cap = 12u;
        const size_t last = hist.size() - 1u;
        size_t best = 0u;
        const int32_t * from = nullptr;
        size_t left = 0u;
        const auto it = at_.find(key(hist[last - 1u], hist[last]));
        if (it != at_.end()) {
            for (const uint64_t v : it->second) {
                const std::vector<int32_t> & s = src_[static_cast<size_t>(v >> 32)];
                const size_t p = static_cast<size_t>(v & 0xffffffffu);
                const size_t k = run_length(s, p, hist, cap);
                if (k > best) {
                    best = k;
                    from = s.data() + p + 1u;
                    left = s.size() - p - 1u;
                }
            }
        }
        for (size_t p = last; p-- > 1u;) {  // the nearest earlier place in the written text
            if (hist[p] == hist[last] && hist[p - 1u] == hist[last - 1u]) {
                const size_t k = run_length(hist, p, hist, cap);
                if (k > best) {
                    best = k;
                    from = hist.data() + p + 1u;
                    left = last - p;
                }
            }
        }
        if (best < (std::max)(min_match, static_cast<size_t>(2u)) || from == nullptr) {
            return 0u;
        }
        out.assign(from, from + (std::min)(left, n_max));
        return best;
    }

private:
    static uint64_t key(int32_t a, int32_t b) noexcept {
        return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) | static_cast<uint32_t>(b);
    }
    static size_t run_length(const std::vector<int32_t> & s, size_t p, const std::vector<int32_t> & hist, size_t cap) noexcept {
        const size_t last = hist.size() - 1u;
        size_t k = 0u;
        while (k < cap && k <= p && k <= last && s[p - k] == hist[last - k]) {
            k++;
        }
        return k;
    }
    std::vector<std::vector<int32_t>> src_;
    std::unordered_map<uint64_t, std::vector<uint64_t>> at_;
};

// Words that carry a number are never taken loosely (`--mtp-accept-ratio`): digits, kanji numerals and percent signs.
inline bool has_number(const std::string & piece) {
    static const char * const kNum[] = {
        "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "%",
        u8"０", u8"１", u8"２", u8"３", u8"４", u8"５", u8"６", u8"７", u8"８", u8"９", u8"％",
        u8"〇", u8"一", u8"二", u8"三", u8"四", u8"五", u8"六", u8"七", u8"八", u8"九", u8"十", u8"百", u8"千", u8"万", u8"億", u8"兆",
    };
    for (const char * s : kNum) {
        if (piece.find(s) != std::string::npos) {
            return true;
        }
    }
    return false;
}

inline bool run_self_tests(std::string & err) {
    {
        TextLookup lk;
        std::vector<int32_t> out;
        lk.begin({{1, 2, 3, 4, 5}, {9, 2, 3, 7, 8, 6}});
        if (lk.find({9, 2, 3}, 3u, 2u, out) != 3u || out != std::vector<int32_t>({7, 8})) {
            err = "TextLookup: the longest copy must win";
            return false;
        }
        if (lk.find({5, 2, 3}, 2u, 9u, out) != 2u || out != std::vector<int32_t>({4, 5})) {
            err = "TextLookup: the first of equal copies must win";
            return false;
        }
        if (lk.find({5, 2, 3}, 3u, 9u, out) != 0u || !out.empty() || lk.find({3}, 2u, 9u, out) != 0u ||
            lk.find({4, 5}, 2u, 9u, out) != 0u) {
            err = "TextLookup: too short a copy, or nothing after it";
            return false;
        }
        if (lk.find({20, 21, 22, 23, 20, 21}, 2u, 9u, out) != 2u || out != std::vector<int32_t>({22, 23, 20, 21})) {
            err = "TextLookup: written text";
            return false;
        }
        if (!has_number("2020") || !has_number(u8"３") || !has_number(u8"第百") || has_number(u8"政府") || has_number("abc")) {
            err = "has_number";
            return false;
        }
    }
    struct C { int32_t n; size_t left; uint64_t pos; size_t want; };
    const C cs[] = {
        {0, 9u, 0u, 0u}, {2, 9u, 0u, 2u}, {2, 1u, 0u, 1u}, {2, 0u, 0u, 0u}, {3, 9u, 1020u, 3u}, {3, 9u, 1021u, 2u},
        {3, 9u, 1022u, 1u}, {3, 9u, 1023u, 0u}, {3, 9u, 1024u, 3u}, {8, 100u, 1048576u + 1019u, 4u},
    };
    for (const auto & c : cs) {
        if (plan_draft_len(c.n, c.left, c.pos) != c.want) {
            err = "plan_draft_len(" + std::to_string(c.n) + "," + std::to_string(c.left) + "," + std::to_string(c.pos) + ")";
            return false;
        }
    }
    RowStore rs;
    std::vector<float> out(1, -1.0f);
    if (rs.is_open() || rs.take(5, out)) {
        err = "RowStore: closed store handed out a row";
        return false;
    }
    rs.open({5, 6, 7});
    for (size_t i = 0u; i < 3u; i++) {
        rs.row(i).assign(1, static_cast<float>(i));
    }
    if (rs.take(6, out) || !rs.take(5, out) || out[0] != 0.0f || rs.accepted() != 1u || rs.waiting() != 2u ||
        rs.take(5, out) || !rs.take(6, out) || out[0] != 1.0f || rs.waiting() != 1u || rs.take(8, out)) {
        err = "RowStore: wrong order of rows";
        return false;
    }
    rs.close();
    if (rs.is_open() || rs.waiting() != 0u || rs.take(7, out)) {
        err = "RowStore: a closed round still hands out rows";
        return false;
    }
    rs.open({});
    if (!rs.is_open() || rs.drafted() != 0u || rs.take(7, out)) {
        err = "RowStore: a round without drafts";
        return false;
    }
    return true;
}

}  // namespace x15_mtp
