#pragma once

// text_page_index.hpp — C++17 header-only streaming token n-gram (1..7) page index & LRU cache.
// Exact scoring / tie-breaking / cross-page boundary semantics match:
//   - x7_lists.py       : TokenIndex.ranked  (NF, per-ngram distinct far-page count k, (-score, -page))
//   - x7b_make_lists.py : ranked(m, lo, banned) and trows(cap) LRU eviction order
// Zero external dependencies (C++17 standard library only).
//

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <unordered_set>
#include <utility>
#include <vector>

namespace tat_text_index {

static constexpr size_t kMaxGramLen = 7;
static constexpr size_t kPostingBlockCap = 8;

struct RankedPage {
    uint32_t page;
    double score;
    uint8_t match_len;
};

struct MemoryStats {
    size_t tokens_bytes = 0;
    size_t tables_bytes = 0;
    size_t postings_bytes = 0;
    size_t total_bytes = 0;
    size_t unique_ngrams = 0;
    size_t total_postings = 0;
    size_t posting_blocks = 0;
    uint32_t indexed_far_pages = 0;
};

// O(1) dense page-exclusion mask (e.g. scaffold E3 | hosts HC).
class PageMask {
public:
    PageMask() = default;

    explicit PageMask(const std::vector<uint32_t>& pages) {
        assign(pages);
    }

    void clear() noexcept {
        bits_.clear();
        count_ = 0;
    }

    void reserve(uint32_t max_page_exclusive) {
        if (bits_.size() < max_page_exclusive) {
            bits_.resize(max_page_exclusive, 0);
        }
    }

    void add(uint32_t page) {
        if (page >= bits_.size()) {
            bits_.resize(static_cast<size_t>(page) + 1, 0);
        }
        if (bits_[page] == 0) {
            bits_[page] = 1;
            ++count_;
        }
    }

    void remove(uint32_t page) noexcept {
        if (page < bits_.size() && bits_[page] != 0) {
            bits_[page] = 0;
            --count_;
        }
    }

    void assign(const std::vector<uint32_t>& pages) {
        clear();
        uint32_t max_p = 0;
        for (uint32_t p : pages) {
            if (p > max_p) max_p = p;
        }
        if (!pages.empty()) {
            bits_.assign(static_cast<size_t>(max_p) + 1, 0);
            for (uint32_t p : pages) {
                if (bits_[p] == 0) {
                    bits_[p] = 1;
                    ++count_;
                }
            }
        }
    }

    inline bool contains(uint32_t page) const noexcept {
        return page < bits_.size() && bits_[page] != 0;
    }

    size_t size() const noexcept { return count_; }
    bool empty() const noexcept { return count_ == 0; }

    size_t memory_bytes() const noexcept {
        return sizeof(*this) + bits_.capacity() * sizeof(uint8_t);
    }

private:
    std::vector<uint8_t> bits_;
    size_t count_ = 0;
};

// Exact LRU cache matching x7b_make_lists.py::trows / x7_lists.py::token_schedule.
// O(1) update via intrusive doubly-linked list + dense page->node index table.
class PageLruCache {
public:
    explicit PageLruCache(size_t cap = 58) : cap_(cap) {
        nodes_.reserve(cap + 16);
        free_ids_.reserve(cap + 16);
    }

    void clear() noexcept {
        nodes_.clear();
        free_ids_.clear();
        std::fill(pos_.begin(), pos_.end(), -1);
        head_ = -1;
        tail_ = -1;
        size_ = 0;
    }

    void set_cap(size_t new_cap) {
        cap_ = new_cap;
        while (size_ > cap_) {
            pop_head_();
        }
    }

    size_t cap() const noexcept { return cap_; }
    size_t size() const noexcept { return size_; }

    inline bool contains(uint32_t page) const noexcept {
        return page < pos_.size() && pos_[page] != -1;
    }

    // top is ordered best-first (output of rank()).
    // Inserts reversed(top) so top[0] ends up at the MRU tail; evicts LRU head down to cap_.
    // Returns number of newly loaded pages (not previously in cache).
    size_t update(const std::vector<uint32_t>& top) {
        size_t new_loads = 0;
        for (size_t idx = top.size(); idx > 0; --idx) {
            const uint32_t q = top[idx - 1];
            if (q < pos_.size() && pos_[q] != -1) {
                move_to_tail_(pos_[q]);
            } else {
                push_tail_(q);
                ++new_loads;
            }
        }
        while (size_ > cap_) {
            pop_head_();
        }
        return new_loads;
    }

    size_t update(const std::vector<RankedPage>& top) {
        size_t new_loads = 0;
        for (size_t idx = top.size(); idx > 0; --idx) {
            const uint32_t q = top[idx - 1].page;
            if (q < pos_.size() && pos_[q] != -1) {
                move_to_tail_(pos_[q]);
            } else {
                push_tail_(q);
                ++new_loads;
            }
        }
        while (size_ > cap_) {
            pop_head_();
        }
        return new_loads;
    }

    // Active pages in ascending page-ID order (matches tuple(sorted(lru))).
    std::vector<uint32_t> sorted_pages() const {
        std::vector<uint32_t> out;
        out.reserve(size_);
        for (int32_t id = head_; id != -1; id = nodes_[static_cast<size_t>(id)].next) {
            out.push_back(nodes_[static_cast<size_t>(id)].page);
        }
        std::sort(out.begin(), out.end());
        return out;
    }

    // Active pages from LRU (oldest) to MRU (newest).
    std::vector<uint32_t> lru_order() const {
        std::vector<uint32_t> out;
        out.reserve(size_);
        for (int32_t id = head_; id != -1; id = nodes_[static_cast<size_t>(id)].next) {
            out.push_back(nodes_[static_cast<size_t>(id)].page);
        }
        return out;
    }

    size_t memory_bytes() const noexcept {
        return sizeof(*this)
             + nodes_.capacity() * sizeof(Node)
             + free_ids_.capacity() * sizeof(int32_t)
             + pos_.capacity() * sizeof(int32_t);
    }

private:
    struct Node {
        uint32_t page;
        int32_t prev;
        int32_t next;
    };

    void move_to_tail_(int32_t id) noexcept {
        if (id == tail_) return;
        Node& n = nodes_[static_cast<size_t>(id)];
        if (n.prev != -1) {
            nodes_[static_cast<size_t>(n.prev)].next = n.next;
        } else {
            head_ = n.next;
        }
        if (n.next != -1) {
            nodes_[static_cast<size_t>(n.next)].prev = n.prev;
        }
        n.prev = tail_;
        n.next = -1;
        if (tail_ != -1) {
            nodes_[static_cast<size_t>(tail_)].next = id;
        } else {
            head_ = id;
        }
        tail_ = id;
    }

    void push_tail_(uint32_t page) {
        if (page >= pos_.size()) {
            size_t new_sz = std::max<size_t>(static_cast<size_t>(page) + 1, pos_.size() * 2 + 64);
            pos_.resize(new_sz, -1);
        }
        int32_t id;
        if (!free_ids_.empty()) {
            id = free_ids_.back();
            free_ids_.pop_back();
            nodes_[static_cast<size_t>(id)] = Node{page, tail_, -1};
        } else {
            id = static_cast<int32_t>(nodes_.size());
            nodes_.push_back(Node{page, tail_, -1});
        }
        if (tail_ != -1) {
            nodes_[static_cast<size_t>(tail_)].next = id;
        } else {
            head_ = id;
        }
        tail_ = id;
        pos_[page] = id;
        ++size_;
    }

    void pop_head_() {
        if (head_ == -1) return;
        const int32_t id = head_;
        const Node& n = nodes_[static_cast<size_t>(id)];
        pos_[n.page] = -1;
        head_ = n.next;
        if (head_ != -1) {
            nodes_[static_cast<size_t>(head_)].prev = -1;
        } else {
            tail_ = -1;
        }
        free_ids_.push_back(id);
        --size_;
    }

    size_t cap_ = 58;
    std::vector<Node> nodes_;
    std::vector<int32_t> free_ids_;
    std::vector<int32_t> pos_;
    int32_t head_ = -1;
    int32_t tail_ = -1;
    size_t size_ = 0;
};

// Streaming 1..7 token n-gram inverted index over far pages.
// Key algebraic property:
//   Every occurrence of suffix length L' > L ending at token position i maps to the exact same
//   target page (i + 1) / page_tokens as length L, so P_{L'} is a subset of P_L for all L' > L.
//   Since every IDF weight w_L > 0, score S(q) = sum_{j=lo..l(q)} w_j is strictly monotonic in
//   longest matched length l(q), and all pages with the same l(q) share identical IEEE-754 double
//   score and tie-break by descending page ID.
//   Scanning each posting list from tail (newest page) to head for L = L_max down to lo therefore
//   yields the exact top-m pages in O(m + |banned_hits|) time even for stopwords appearing on all pages.
class TextPageIndex {
public:
    struct PostingBlock {
        uint32_t prev;
        uint32_t used;
        uint32_t pages[kPostingBlockCap];
    };

    struct Entry {
        uint64_t hash;       // 0 = empty slot
        uint32_t end_pos;    // index i in tokens_ where n-gram ends
        uint32_t count;      // number of distinct far pages k
        uint32_t last_page;  // newest far page ID (sole page when count == 1)
        uint32_t tail_block; // when count==2: older page ID; when count>=3: 1-based block index
    };

    explicit TextPageIndex(size_t recent_pages = 64, size_t sink_pages = 2, size_t page_tokens = 64)
        : recent_pages_(recent_pages),
          sink_pages_(sink_pages),
          page_tokens_(page_tokens == 0 ? 64 : page_tokens),
          indexed_hi_(static_cast<uint32_t>(sink_pages)) {}

    void reserve_tokens(size_t expected_tokens) {
        tokens_.reserve(expected_tokens);
    }

    // Append one read or generated token. Whenever a complete page exits the recent window
    // (unless far_frozen_ is true), its 1..7-grams (including boundary-crossing n-grams whose
    // next token falls inside that page) are indexed immediately.
    inline void append(int32_t token_id) {
        tokens_.push_back(token_id);
        if (!far_frozen_ && (tokens_.size() % page_tokens_) == 0) {
            sync_far_pages_();
        }
    }

    void append_batch(const int32_t* data, size_t count) {
        if (count == 0) return;
        tokens_.reserve(tokens_.size() + count);
        tokens_.insert(tokens_.end(), data, data + count);
        sync_far_pages_();
    }

    // Change the recent-window size (in pages).
    // Shrinking recent_pages immediately indexes all newly-outside pages (if not frozen).
    // Expanding recent_pages pauses further promotion until new pages pass the wider window.
    void set_recent_pages(size_t new_recent_pages) {
        recent_pages_ = new_recent_pages;
        sync_far_pages_();
    }

    // Freeze / unfreeze far-page promotion.
    // Freeze after prefill to reproduce fixed-context offline schedules (e.g. x7b_make_lists.py);
    // keep unfrozen (default) for live streaming / 1M-token generation.
    void set_freeze_far(bool freeze) {
        far_frozen_ = freeze;
        if (!far_frozen_) {
            sync_far_pages_();
        }
    }

    // Explicitly advance the indexed far-page upper bound to target_hi (works even while far_frozen_ == true).
    // Indexes pages q in [indexed_hi_, min(target_hi, complete_pages)). Returns count of newly indexed pages.
    uint32_t advance_far_to(uint32_t target_hi) {
        uint32_t added = 0;
        const size_t complete_pages = tokens_.size() / page_tokens_;
        const uint32_t safe_hi = static_cast<uint32_t>(std::min<size_t>(target_hi, complete_pages));
        while (indexed_hi_ < safe_hi) {
            index_page_(indexed_hi_);
            ++indexed_hi_;
            ++added;
        }
        return added;
    }

    // Stage 4: discard tokens appended beyond `n` while preserving the frozen far index.
    // Fails closed unless `far_frozen_` is true and `min_indexed_tokens <= n <= tokens_.size()`,
    // where `min_indexed_tokens` is `indexed_hi_ * page_tokens_` whenever far pages are indexed
    // (or `0` when no far pages have been indexed yet).
    bool truncate_tokens(size_t n) noexcept {
        if (!far_frozen_) {
            return false;
        }
        const size_t min_n = (indexed_hi_ > static_cast<uint32_t>(sink_pages_))
            ? (static_cast<size_t>(indexed_hi_) * page_tokens_)
            : 0u;
        if (n < min_n || n > tokens_.size()) {
            return false;
        }
        tokens_.resize(n);
        return true;
    }

    size_t token_count() const noexcept { return tokens_.size(); }
    size_t recent_pages() const noexcept { return recent_pages_; }
    size_t sink_pages() const noexcept { return sink_pages_; }
    size_t page_tokens() const noexcept { return page_tokens_; }
    bool far_frozen() const noexcept { return far_frozen_; }

    uint32_t far_lo() const noexcept { return static_cast<uint32_t>(sink_pages_); }
    uint32_t far_hi() const noexcept { return indexed_hi_; }
    uint32_t far_page_count() const noexcept {
        return indexed_hi_ > static_cast<uint32_t>(sink_pages_)
             ? (indexed_hi_ - static_cast<uint32_t>(sink_pages_))
             : 0u;
    }

    const std::vector<int32_t>& tokens() const noexcept { return tokens_; }

    // Exact top-m far pages with exact IEEE-754 double scores and longest match length.
    // Uses the suffix ending at the most recently appended token.
    std::vector<RankedPage> rank_scored(
        size_t m, int lo = 1, const PageMask* banned = nullptr, int hi = static_cast<int>(kMaxGramLen)) const {
        if (tokens_.empty()) return {};
        return rank_scored_for_suffix(tokens_.data(), tokens_.size(), m, lo, banned, hi);
    }

    // Exact top-m far pages for an arbitrary token sequence seq[0..len-1] (querying its suffix).
    std::vector<RankedPage> rank_scored_for_suffix(
        const int32_t* seq, size_t len, size_t m, int lo = 1,
        const PageMask* banned = nullptr, int hi = static_cast<int>(kMaxGramLen)) const {
        std::vector<RankedPage> out;
        const uint32_t nf = far_page_count();
        if (hi > static_cast<int>(kMaxGramLen)) hi = static_cast<int>(kMaxGramLen);
        if (lo < 1) lo = 1;
        if (m == 0 || seq == nullptr || len == 0 || nf == 0 || hi < lo) {
            return out;
        }

        const size_t i = len - 1;
        const size_t max_L = std::min<size_t>(static_cast<size_t>(hi), len);
        const Entry* matched[kMaxGramLen] = {};
        int l_max = 0;

        uint64_t h = 0;
        for (size_t L = 1; L <= max_L; ++L) {
            const uint64_t tok = static_cast<uint64_t>(static_cast<uint32_t>(seq[i - L + 1]));
            h = (L == 1) ? mix64_(tok) : mix64_(h ^ (tok * 0x9e3779b97f4a7c15ULL));
            if (h == 0) h = 1;
            const Entry* e = tables_[L - 1].find(tokens_, h, &seq[i - L + 1], static_cast<uint32_t>(L));
            if (!e) break;
            matched[L - 1] = e;
            l_max = static_cast<int>(L);
        }

        if (l_max < lo) return out;

        double prefix_w[kMaxGramLen + 1] = {};
        const double n_d = static_cast<double>(nf);
        for (int L = 1; L <= l_max; ++L) {
            if (L < lo) {
                prefix_w[L] = prefix_w[L - 1];
            } else {
                const double k_d = static_cast<double>(matched[L - 1]->count);
                const double w = static_cast<double>(L) * std::log(1.0 + (n_d - k_d + 0.5) / (k_d + 0.5));
                prefix_w[L] = prefix_w[L - 1] + w;
            }
        }

        out.reserve(m);
        const bool use_hash_dedup = (m > 32);
        std::unordered_set<uint32_t> seen_large;
        if (use_hash_dedup) seen_large.reserve(m * 2);

        auto emit_page = [&](uint32_t q, double sc, uint8_t mlen) -> bool {
            if (banned && banned->contains(q)) return false;
            if (use_hash_dedup) {
                if (!seen_large.insert(q).second) return false;
            } else {
                for (const auto& item : out) {
                    if (item.page == q) return false;
                }
            }
            out.push_back(RankedPage{q, sc, mlen});
            return out.size() >= m;
        };

        for (int L = l_max; L >= lo && out.size() < m; --L) {
            const Entry& e = *matched[L - 1];
            const double sc = prefix_w[L];
            const uint8_t mlen = static_cast<uint8_t>(L);
            if (e.count == 1) {
                if (emit_page(e.last_page, sc, mlen)) break;
            } else if (e.count == 2) {
                if (emit_page(e.last_page, sc, mlen)) break;
                if (emit_page(e.tail_block, sc, mlen)) break;
            } else {
                uint32_t bi = e.tail_block;
                bool done = false;
                while (bi != 0 && !done) {
                    const PostingBlock& blk = blocks_[bi - 1];
                    for (int k = static_cast<int>(blk.used) - 1; k >= 0; --k) {
                        if (emit_page(blk.pages[k], sc, mlen)) {
                            done = true;
                            break;
                        }
                    }
                    bi = blk.prev;
                }
            }
        }
        return out;
    }

    // Convenience: top-m page IDs using prebuilt O(1) PageMask.
    std::vector<uint32_t> rank(
        size_t m, int lo = 1, const PageMask* banned = nullptr, int hi = static_cast<int>(kMaxGramLen)) const {
        auto scored = rank_scored(m, lo, banned, hi);
        std::vector<uint32_t> pages;
        pages.reserve(scored.size());
        for (const auto& item : scored) {
            pages.push_back(item.page);
        }
        return pages;
    }

    // Convenience: top-m page IDs accepting a plain vector of banned page IDs.
    std::vector<uint32_t> rank(
        size_t m, int lo, const std::vector<uint32_t>& banned_pages, int hi = static_cast<int>(kMaxGramLen)) const {
        if (banned_pages.empty()) {
            return rank(m, lo, static_cast<const PageMask*>(nullptr), hi);
        }
        PageMask mask(banned_pages);
        return rank(m, lo, &mask, hi);
    }

    // Diagnostic helper: find the unigram (L=1) with the largest document frequency (pages count).
    std::pair<int32_t, uint32_t> most_frequent_unigram() const noexcept {
        int32_t best_tok = 0;
        uint32_t best_df = 0;
        for (const Entry& e : tables_[0].entries()) {
            if (e.hash != 0 && e.count > best_df) {
                best_df = e.count;
                best_tok = tokens_[e.end_pos];
            }
        }
        return {best_tok, best_df};
    }

    // Diagnostic helper: return posting list (ascending page IDs) for a specific n-gram.
    std::vector<uint32_t> lookup_pages(const int32_t* gram, size_t L) const {
        std::vector<uint32_t> out;
        if (L < 1 || L > kMaxGramLen || gram == nullptr) return out;
        uint64_t h = 0;
        for (size_t k = 1; k <= L; ++k) {
            const uint64_t tok = static_cast<uint64_t>(static_cast<uint32_t>(gram[L - k]));
            h = (k == 1) ? mix64_(tok) : mix64_(h ^ (tok * 0x9e3779b97f4a7c15ULL));
            if (h == 0) h = 1;
        }
        const Entry* e = tables_[L - 1].find(tokens_, h, gram, static_cast<uint32_t>(L));
        if (!e) return out;
        out.reserve(e->count);
        if (e->count == 1) {
            out.push_back(e->last_page);
        } else if (e->count == 2) {
            out.push_back(e->tail_block);
            out.push_back(e->last_page);
        } else {
            uint32_t bi = e->tail_block;
            while (bi != 0) {
                const PostingBlock& blk = blocks_[bi - 1];
                for (int k = static_cast<int>(blk.used) - 1; k >= 0; --k) {
                    out.push_back(blk.pages[k]);
                }
                bi = blk.prev;
            }
            std::reverse(out.begin(), out.end());
        }
        return out;
    }

    MemoryStats memory_stats() const noexcept {
        MemoryStats st;
        st.tokens_bytes = tokens_.capacity() * sizeof(int32_t);
        for (size_t k = 0; k < kMaxGramLen; ++k) {
            st.tables_bytes += tables_[k].memory_bytes();
            st.unique_ngrams += tables_[k].size();
            st.total_postings += tables_[k].total_postings();
        }
        st.postings_bytes = blocks_.capacity() * sizeof(PostingBlock);
        st.posting_blocks = blocks_.size();
        st.indexed_far_pages = far_page_count();
        st.total_bytes = sizeof(*this) + st.tokens_bytes + st.tables_bytes + st.postings_bytes;
        return st;
    }

    size_t memory_bytes() const noexcept {
        return memory_stats().total_bytes;
    }

private:
    class FlatNgramTable {
    public:
        void insert_page(
            const std::vector<int32_t>& tokens,
            uint64_t h,
            uint32_t end_pos,
            uint32_t L,
            uint32_t page,
            std::vector<PostingBlock>& blocks) {
            if (entries_.empty()) {
                entries_.assign(1024, Entry{0, 0, 0, 0, 0});
            } else if ((size_ + 1) * 10 >= entries_.size() * 6) {
                rehash_(entries_.size() * 2);
            }
            const size_t mask = entries_.size() - 1;
            size_t slot = static_cast<size_t>(h) & mask;
            const int32_t* key_ptr = &tokens[static_cast<size_t>(end_pos) - L + 1];
            const size_t key_bytes = static_cast<size_t>(L) * sizeof(int32_t);
            while (true) {
                Entry& e = entries_[slot];
                if (e.hash == 0) {
                    e.hash = h;
                    e.end_pos = end_pos;
                    e.count = 1;
                    e.last_page = page;
                    e.tail_block = 0;
                    ++size_;
                    ++total_postings_;
                    return;
                }
                if (e.hash == h &&
                    std::memcmp(&tokens[static_cast<size_t>(e.end_pos) - L + 1], key_ptr, key_bytes) == 0) {
                    if (e.last_page == page) {
                        return;
                    }
                    if (e.count == 1) {
                        e.tail_block = e.last_page;
                        e.last_page = page;
                        e.count = 2;
                    } else if (e.count == 2) {
                        PostingBlock blk{};
                        blk.prev = 0;
                        blk.used = 3;
                        blk.pages[0] = e.tail_block;
                        blk.pages[1] = e.last_page;
                        blk.pages[2] = page;
                        blocks.push_back(blk);
                        e.tail_block = static_cast<uint32_t>(blocks.size());
                        e.last_page = page;
                        e.count = 3;
                    } else {
                        PostingBlock& cur = blocks[e.tail_block - 1];
                        if (cur.used < kPostingBlockCap) {
                            cur.pages[cur.used++] = page;
                        } else {
                            PostingBlock blk{};
                            blk.prev = e.tail_block;
                            blk.used = 1;
                            blk.pages[0] = page;
                            blocks.push_back(blk);
                            e.tail_block = static_cast<uint32_t>(blocks.size());
                        }
                        e.last_page = page;
                        ++e.count;
                    }
                    ++total_postings_;
                    return;
                }
                slot = (slot + 1) & mask;
            }
        }

        const Entry* find(
            const std::vector<int32_t>& tokens,
            uint64_t h,
            const int32_t* query_ptr,
            uint32_t L) const noexcept {
            if (entries_.empty()) return nullptr;
            const size_t mask = entries_.size() - 1;
            size_t slot = static_cast<size_t>(h) & mask;
            const size_t key_bytes = static_cast<size_t>(L) * sizeof(int32_t);
            while (true) {
                const Entry& e = entries_[slot];
                if (e.hash == 0) return nullptr;
                if (e.hash == h &&
                    std::memcmp(&tokens[static_cast<size_t>(e.end_pos) - L + 1], query_ptr, key_bytes) == 0) {
                    return &e;
                }
                slot = (slot + 1) & mask;
            }
        }

        size_t size() const noexcept { return size_; }
        size_t total_postings() const noexcept { return total_postings_; }
        const std::vector<Entry>& entries() const noexcept { return entries_; }

        size_t memory_bytes() const noexcept {
            return entries_.capacity() * sizeof(Entry);
        }

    private:
        void rehash_(size_t new_cap) {
            std::vector<Entry> next(new_cap, Entry{0, 0, 0, 0, 0});
            const size_t mask = new_cap - 1;
            for (const Entry& e : entries_) {
                if (e.hash == 0) continue;
                size_t slot = static_cast<size_t>(e.hash) & mask;
                while (next[slot].hash != 0) {
                    slot = (slot + 1) & mask;
                }
                next[slot] = e;
            }
            entries_.swap(next);
        }

        std::vector<Entry> entries_;
        size_t size_ = 0;
        size_t total_postings_ = 0;
    };

    static inline uint64_t mix64_(uint64_t x) noexcept {
        x += 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    }

    void sync_far_pages_() {
        if (far_frozen_) return;
        const size_t complete_pages = tokens_.size() / page_tokens_;
        if (complete_pages <= recent_pages_) return;
        const uint32_t target_hi = static_cast<uint32_t>(complete_pages - recent_pages_);
        while (indexed_hi_ < target_hi) {
            index_page_(indexed_hi_);
            ++indexed_hi_;
        }
    }

    // Exact match to x7_lists.py:
    //   for L in 1..7:
    //     for i in range(max(L - 1, LO * PT - 1), HI * PT - 1):
    //       occ[L][tokens[i - L + 1 : i + 1]].add((i + 1) // PT)
    // All i with (i + 1) // PT == q are i in [max(0, q * PT - 1), q * PT + PT - 2].
    void index_page_(uint32_t q) {
        const size_t start_i = (q == 0) ? 0 : (static_cast<size_t>(q) * page_tokens_ - 1);
        const size_t end_i_excl = static_cast<size_t>(q) * page_tokens_ + page_tokens_ - 1;
        for (size_t i = start_i; i < end_i_excl; ++i) {
            uint64_t h = 0;
            const size_t max_L = std::min<size_t>(kMaxGramLen, i + 1);
            for (size_t L = 1; L <= max_L; ++L) {
                const uint64_t tok = static_cast<uint64_t>(static_cast<uint32_t>(tokens_[i - L + 1]));
                h = (L == 1) ? mix64_(tok) : mix64_(h ^ (tok * 0x9e3779b97f4a7c15ULL));
                if (h == 0) h = 1;
                tables_[L - 1].insert_page(
                    tokens_, h, static_cast<uint32_t>(i), static_cast<uint32_t>(L), q, blocks_);
            }
        }
    }

    size_t recent_pages_ = 64;
    size_t sink_pages_ = 2;
    size_t page_tokens_ = 64;
    uint32_t indexed_hi_ = 2;
    bool far_frozen_ = false;
    std::vector<int32_t> tokens_;
    std::array<FlatNgramTable, kMaxGramLen> tables_;
    std::vector<PostingBlock> blocks_;
};

} // namespace tat_text_index
