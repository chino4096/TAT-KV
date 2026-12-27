#pragma once

// Mini-engine Fetch & GPU Slot Planner.
// Header-only C++17 (MSVC cl /O2 /EHsc /std:c++17 /utf-8 /MD /W3).
// Dependencies: C++17 standard library + text_page_index.hpp + attn_page_search.hpp ONLY
// (no llama.cpp / ggml / model dependency; single-threaded sequential caller).
//
// Responsibilities:
//   - Maintain exact X7b/X8 visible page selection:
//       * Text index + LRU: top_m=8, n-gram 1..7, cap=58, lowest-rank-first insertion,
//         oldest evicted (tat_text_index::TextPageIndex + PageLruCache).
//       * Attention LRU: top_m=8, cap=58, 1-token lag, lowest-rank-first insertion,
//         oldest evicted (aps::LayerStore per attention layer).
//       * Always-visible (sink, scaffold E3, recent window, fixed question pages) and
//         excluded (closed/host) pages are banned from search candidates and never enter
//         dedicated GPU fetch slots [0, F).
//   - Manage per-layer GPU fetch slot table of fixed capacity F:
//       * Every visible fetch page for the current token/batch is guaranteed resident in [0, F).
//       * Non-visible pages stay cached to reduce transfers (exact gpu_slots.py LRU semantics).
//       * When full, evicts only the least-recently-used page NOT needed in the current step/batch.
//       * Fails closed (returns false, leaves state uncorrupted) if |need[L]| > F.
//   - Track cumulative and per-token / per-layer transfer and eviction counts.
//   - Provide maximal contiguous batch chunking (|union_{r<B} need[L][r]| <= F for every layer L)
//     whose per-token visible page sets match 1-token-at-a-time execution bit-for-bit.
//   - Provide full snapshot/restore for post-prefill branching.
//   - Provide window-graduation hooks that advance TextPageIndex and optionally append k_mean
//     to fps::FastPageSearch (via template hook; no compile-time AVX-512 requirement here).

#include "text_page_index.hpp"
#include "attn_page_search.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace planner {

static constexpr int kDefaultNumLayers = 16;
static constexpr int kDefaultPageTokens = 64;
static constexpr uint16_t kAttnSentinelU16 = 0xFFFFu;

// Default 16 attention layers of Qwen3.5 (layers 3, 7, ..., 63).
static constexpr std::array<int, 16> kDefaultAttnLayers = {
    3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 59, 63
};

struct Config {
    int n_layers = kDefaultNumLayers;    // Number of attention layers (default 16)
    int fetch_slots = 1024;              // F: dedicated GPU fetch slots per layer (>= 0)
    int page_tokens = kDefaultPageTokens;// Tokens per page (default 64)
    int sink_pages = 2;                  // Sink pages [0, sink_pages) always in seq_id=0
    int recent_pages = 64;               // Recent sliding window pages in seq_id=0

    // Text index + LRU parameters
    bool enable_text = true;
    int text_top_m = 8;
    int text_lo = 1;
    int text_hi = 7;
    int text_cap = 58;

    // Attention LayerStore parameters (matching X7b/X8/attn_page_search.hpp)
    bool enable_attn = true;
    int attn_top_m = 8;
    int attn_cap = 58;
    int attn_lag = 1;                    // 1 = 1-token lag (default), 0 = same-step

    // If true, FAR boundary does not auto-advance on append(); advance explicitly via graduate_page().
    bool freeze_far = false;
};

struct SlotTransfer {
    int layer = 0;         // Logical attention layer index [0, n_layers)
    int page = -1;         // Page ID to load from RAM/SSD shelf
    int slot = -1;         // Destination GPU fetch slot index [0, F) -> cells [slot*64, (slot+1)*64)
    int evicted_page = -1; // Evicted page previously occupying `slot` (-1 if slot was empty)
};

struct StepPlan {
    int32_t token_id = 0;
    std::vector<int> text_visible;               // Sorted ascending text LRU fetch pages (excl. always/excluded)
    std::vector<std::vector<int>> attn_visible;  // [n_layers] sorted ascending attention LRU pages
    std::vector<std::vector<int>> visible_pages; // [n_layers] sorted ascending need[L] = (text U attn) \ banned
    std::vector<std::vector<int>> visible_slots; // [n_layers] GPU slot [0, F) parallel to visible_pages[L]
    std::vector<SlotTransfer> transfers;         // Transfers required before executing this token
    std::vector<int> layer_transfer_counts;      // [n_layers] transfer count for this step
    int total_transfers = 0;
    int total_evictions = 0;
};

struct BatchPlan {
    int batch_size = 0;                                      // B: tokens accepted into this batch
    std::vector<std::vector<std::vector<int>>> step_visible; // [B][n_layers] sorted ascending fetch pages
    std::vector<std::vector<std::vector<int>>> step_slots;   // [B][n_layers] GPU slot [0, F) parallel to step_visible
    std::vector<std::vector<int>> union_visible;             // [n_layers] sorted ascending union over [0, B)
    std::vector<SlotTransfer> transfers;                     // Transfers required before executing the batch
    std::vector<int> layer_transfer_counts;                  // [n_layers] transfer count for this batch
    int total_transfers = 0;
    int total_evictions = 0;
};

struct Stats {
    uint64_t steps = 0;
    uint64_t total_transfers = 0;
    uint64_t total_evictions = 0;
    std::vector<uint64_t> layer_transfers; // [n_layers] cumulative
    std::vector<uint64_t> layer_evictions; // [n_layers] cumulative
    std::vector<int> token_transfers;      // Per-step total transfers across all layers
};

// Per-layer GPU fetch slot table with fixed capacity F and exact gpu_slots.py LRU policy.
// Pure value-semantic (fully copyable for snapshot/restore).
class GpuSlotTable {
public:
    GpuSlotTable() = default;

    explicit GpuSlotTable(int capacity) {
        reset(capacity);
    }

    void reset(int capacity) {
        capacity_ = (capacity < 0) ? 0 : capacity;
        slot_to_page_.assign(static_cast<std::size_t>(capacity_), -1);
        page_to_slot_.clear();
        page_to_node_.clear();
        nodes_.clear();
        free_nodes_.clear();
        free_slots_.clear();
        free_slots_.reserve(static_cast<std::size_t>(capacity_));
        // Push in descending order so pop_back() hands out slots 0, 1, ..., F-1 deterministically.
        for (int s = capacity_ - 1; s >= 0; --s) {
            free_slots_.push_back(s);
        }
        head_ = -1;
        tail_ = -1;
        size_ = 0;
    }

    int capacity() const noexcept { return capacity_; }
    int resident_count() const noexcept { return size_; }
    int free_count() const noexcept { return static_cast<int>(free_slots_.size()); }

    bool contains(int page) const noexcept {
        return page >= 0 &&
               static_cast<std::size_t>(page) < page_to_slot_.size() &&
               page_to_slot_[static_cast<std::size_t>(page)] != -1;
    }

    int slot_of(int page) const noexcept {
        if (page < 0 || static_cast<std::size_t>(page) >= page_to_slot_.size()) {
            return -1;
        }
        return page_to_slot_[static_cast<std::size_t>(page)];
    }

    int page_at_slot(int slot) const noexcept {
        if (slot < 0 || slot >= capacity_) {
            return -1;
        }
        return slot_to_page_[static_cast<std::size_t>(slot)];
    }

    const std::vector<int>& slot_to_page() const noexcept {
        return slot_to_page_;
    }

    // Resident page IDs ordered from LRU (oldest) to MRU (newest).
    std::vector<int> lru_order() const {
        std::vector<int> out;
        out.reserve(static_cast<std::size_t>(size_));
        for (int id = head_; id != -1; id = nodes_[static_cast<std::size_t>(id)].next) {
            out.push_back(nodes_[static_cast<std::size_t>(id)].page);
        }
        return out;
    }

    // Remove a resident page (e.g. if promoted to always/excluded). Returns true if it was resident.
    bool remove_page(int page) {
        if (page < 0 || static_cast<std::size_t>(page) >= page_to_node_.size()) {
            return false;
        }
        const int id = page_to_node_[static_cast<std::size_t>(page)];
        if (id == -1) {
            return false;
        }
        const Node n = nodes_[static_cast<std::size_t>(id)];
        unlink_(id);
        free_nodes_.push_back(id);
        page_to_node_[static_cast<std::size_t>(page)] = -1;
        page_to_slot_[static_cast<std::size_t>(page)] = -1;
        if (n.slot >= 0) {
            slot_to_page_[static_cast<std::size_t>(n.slot)] = -1;
            free_slots_.push_back(n.slot);
        }
        --size_;
        return true;
    }

    // Ensure every page in strictly ascending `need_sorted` is resident in [0, capacity_).
    // Exact LRU ordering of the slots:
    //   for p in need_sorted: hit -> move to MRU, miss -> append to MRU; then evict LRU head down to capacity_.
    // Fails closed without mutating state if `need_sorted` is invalid or `|need_sorted| > capacity_`.
    bool apply_need(
        int layer_idx,
        const std::vector<int>& need_sorted,
        std::vector<SlotTransfer>& out_transfers,
        int& out_layer_transfers,
        int& out_layer_evictions,
        std::string& err) {
        err.clear();
        out_layer_transfers = 0;
        out_layer_evictions = 0;

        for (std::size_t i = 0; i < need_sorted.size(); ++i) {
            if (need_sorted[i] < 0) {
                err = "GpuSlotTable::apply_need: negative page id at layer " + std::to_string(layer_idx);
                return false;
            }
            if (i > 0 && need_sorted[i] <= need_sorted[i - 1]) {
                err = "GpuSlotTable::apply_need: need_sorted is not strictly ascending at layer " +
                      std::to_string(layer_idx);
                return false;
            }
        }
        if (static_cast<int>(need_sorted.size()) > capacity_) {
            err = "fetch slot overflow at layer " + std::to_string(layer_idx) +
                  ": visible fetch pages (" + std::to_string(need_sorted.size()) +
                  ") > fetch_slots F (" + std::to_string(capacity_) + ")";
            return false;
        }
        if (need_sorted.empty()) {
            return true;
        }

        ensure_page_capacity_(need_sorted.back());

        struct MissEntry {
            int page;
            int node_id;
        };
        std::vector<MissEntry> misses;
        misses.reserve(need_sorted.size());

        // Pass 1 (exact gpu_slots.py order): touch hits and append misses to MRU tail.
        for (int p : need_sorted) {
            const int id = page_to_node_[static_cast<std::size_t>(p)];
            if (id != -1) {
                move_to_tail_(id);
            } else {
                const int new_id = push_tail_(p, -1);
                misses.push_back(MissEntry{p, new_id});
            }
        }

        if (misses.empty()) {
            return true;
        }

        // Pass 2: pop excess oldest pages from LRU head (guaranteed NOT in need_sorted since |need| <= F).
        const int n_evict = (size_ > capacity_) ? (size_ - capacity_) : 0;
        struct Victim {
            int page;
            int slot;
        };
        std::vector<Victim> victims;
        victims.reserve(static_cast<std::size_t>(n_evict));
        for (int e = 0; e < n_evict; ++e) {
            const int vid = head_;
            const int vpage = nodes_[static_cast<std::size_t>(vid)].page;
            const int vslot = nodes_[static_cast<std::size_t>(vid)].slot;
            pop_head_();
            victims.push_back(Victim{vpage, vslot});
        }

        // Pass 3: assign free slots first, then evicted victim slots, in ascending miss order.
        std::size_t v_idx = 0;
        for (const MissEntry& m : misses) {
            int slot = -1;
            int evicted_page = -1;
            if (!free_slots_.empty()) {
                slot = free_slots_.back();
                free_slots_.pop_back();
            } else {
                slot = victims[v_idx].slot;
                evicted_page = victims[v_idx].page;
                ++v_idx;
                ++out_layer_evictions;
            }
            nodes_[static_cast<std::size_t>(m.node_id)].slot = slot;
            slot_to_page_[static_cast<std::size_t>(slot)] = m.page;
            page_to_slot_[static_cast<std::size_t>(m.page)] = slot;
            out_transfers.push_back(SlotTransfer{layer_idx, m.page, slot, evicted_page});
            ++out_layer_transfers;
        }
        return true;
    }

    // Touch already-resident pages to refresh LRU recency (zero transfers, zero slot changes).
    bool touch_resident_pages(const std::vector<int>& pages_sorted, std::string& err) {
        err.clear();
        for (int p : pages_sorted) {
            if (p < 0 || static_cast<std::size_t>(p) >= page_to_node_.size()) {
                err = "touch_resident_pages: page " + std::to_string(p) + " is not resident";
                return false;
            }
            const int id = page_to_node_[static_cast<std::size_t>(p)];
            if (id == -1) {
                err = "touch_resident_pages: page " + std::to_string(p) + " is not resident";
                return false;
            }
            move_to_tail_(id);
        }
        return true;
    }

    // Strict structural + visibility invariant checker for testing & fail-closed auditing.
    bool verify_invariants(
        const std::vector<int>& need_sorted,
        const tat_text_index::PageMask* forbidden,
        std::string& err) const {
        err.clear();
        if (static_cast<int>(slot_to_page_.size()) != capacity_) {
            err = "slot_to_page_ size mismatch";
            return false;
        }
        if (size_ < 0 || size_ > capacity_) {
            err = "resident count out of [0, F]";
            return false;
        }
        if (size_ + static_cast<int>(free_slots_.size()) != capacity_) {
            err = "size_ + free_slots_ != capacity_";
            return false;
        }

        // Verify free slots are unique and empty.
        std::vector<uint8_t> slot_seen(static_cast<std::size_t>(capacity_), 0u);
        for (int s : free_slots_) {
            if (s < 0 || s >= capacity_) {
                err = "free_slots_ contains out-of-range slot";
                return false;
            }
            if (slot_seen[static_cast<std::size_t>(s)] != 0u) {
                err = "duplicate slot in free_slots_";
                return false;
            }
            if (slot_to_page_[static_cast<std::size_t>(s)] != -1) {
                err = "free slot marked occupied in slot_to_page_";
                return false;
            }
            slot_seen[static_cast<std::size_t>(s)] = 1u;
        }

        // Walk LRU list and verify exact bijection with slot_to_page_ / page_to_slot_ / page_to_node_.
        int walked = 0;
        int prev_id = -1;
        for (int id = head_; id != -1; id = nodes_[static_cast<std::size_t>(id)].next) {
            if (walked > capacity_) {
                err = "cycle detected in LRU list";
                return false;
            }
            const Node& n = nodes_[static_cast<std::size_t>(id)];
            if (n.prev != prev_id) {
                err = "broken prev link in LRU list";
                return false;
            }
            if (n.page < 0 || n.slot < 0 || n.slot >= capacity_) {
                err = "invalid page or slot in LRU node";
                return false;
            }
            if (slot_seen[static_cast<std::size_t>(n.slot)] != 0u) {
                err = "slot referenced twice (occupied + free or duplicate occupied)";
                return false;
            }
            slot_seen[static_cast<std::size_t>(n.slot)] = 1u;
            if (slot_to_page_[static_cast<std::size_t>(n.slot)] != n.page) {
                err = "slot_to_page_ disagrees with LRU node";
                return false;
            }
            if (static_cast<std::size_t>(n.page) >= page_to_slot_.size() ||
                page_to_slot_[static_cast<std::size_t>(n.page)] != n.slot ||
                page_to_node_[static_cast<std::size_t>(n.page)] != id) {
                err = "page_to_slot_/page_to_node_ disagrees with LRU node";
                return false;
            }
            if (forbidden != nullptr && forbidden->contains(static_cast<uint32_t>(n.page))) {
                err = "forbidden (always/excluded) page " + std::to_string(n.page) + " found in fetch slot";
                return false;
            }
            prev_id = id;
            ++walked;
        }
        if (walked != size_ || prev_id != tail_) {
            err = "LRU walk count or tail mismatch";
            return false;
        }

        // Verify every needed page is resident.
        for (int p : need_sorted) {
            if (!contains(p)) {
                err = "needed visible page " + std::to_string(p) + " missing from GPU fetch slots";
                return false;
            }
        }
        return true;
    }

private:
    struct Node {
        int page = -1;
        int slot = -1;
        int prev = -1;
        int next = -1;
    };

    void ensure_page_capacity_(int max_page) {
        const std::size_t need_sz = static_cast<std::size_t>(max_page) + 1u;
        if (need_sz > page_to_slot_.size()) {
            const std::size_t new_sz = (std::max)(need_sz, page_to_slot_.size() * 2u + 64u);
            page_to_slot_.resize(new_sz, -1);
            page_to_node_.resize(new_sz, -1);
        }
    }

    void unlink_(int id) noexcept {
        Node& n = nodes_[static_cast<std::size_t>(id)];
        if (n.prev != -1) {
            nodes_[static_cast<std::size_t>(n.prev)].next = n.next;
        } else {
            head_ = n.next;
        }
        if (n.next != -1) {
            nodes_[static_cast<std::size_t>(n.next)].prev = n.prev;
        } else {
            tail_ = n.prev;
        }
        n.prev = -1;
        n.next = -1;
    }

    void move_to_tail_(int id) noexcept {
        if (id == tail_) {
            return;
        }
        unlink_(id);
        Node& n = nodes_[static_cast<std::size_t>(id)];
        n.prev = tail_;
        n.next = -1;
        if (tail_ != -1) {
            nodes_[static_cast<std::size_t>(tail_)].next = id;
        } else {
            head_ = id;
        }
        tail_ = id;
    }

    int push_tail_(int page, int slot) {
        int id = -1;
        if (!free_nodes_.empty()) {
            id = free_nodes_.back();
            free_nodes_.pop_back();
            nodes_[static_cast<std::size_t>(id)] = Node{page, slot, tail_, -1};
        } else {
            id = static_cast<int>(nodes_.size());
            nodes_.push_back(Node{page, slot, tail_, -1});
        }
        if (tail_ != -1) {
            nodes_[static_cast<std::size_t>(tail_)].next = id;
        } else {
            head_ = id;
        }
        tail_ = id;
        page_to_node_[static_cast<std::size_t>(page)] = id;
        if (slot >= 0) {
            page_to_slot_[static_cast<std::size_t>(page)] = slot;
            slot_to_page_[static_cast<std::size_t>(slot)] = page;
        }
        ++size_;
        return id;
    }

    void pop_head_() noexcept {
        if (head_ == -1) {
            return;
        }
        const int id = head_;
        const Node n = nodes_[static_cast<std::size_t>(id)];
        unlink_(id);
        free_nodes_.push_back(id);
        page_to_node_[static_cast<std::size_t>(n.page)] = -1;
        page_to_slot_[static_cast<std::size_t>(n.page)] = -1;
        if (n.slot >= 0) {
            slot_to_page_[static_cast<std::size_t>(n.slot)] = -1;
        }
        --size_;
    }

    int capacity_ = 0;
    std::vector<int> slot_to_page_;
    std::vector<int> page_to_slot_;
    std::vector<int> page_to_node_;
    std::vector<Node> nodes_;
    std::vector<int> free_nodes_;
    std::vector<int> free_slots_;
    int head_ = -1;
    int tail_ = -1;
    int size_ = 0;
};

class FetchPlanner {
public:
    struct Snapshot {
        Config cfg;
        bool initialized = false;
        tat_text_index::TextPageIndex text_index;
        tat_text_index::PageLruCache text_lru;
        tat_text_index::PageMask always_mask;
        std::vector<int> always_pages;
        tat_text_index::PageMask excluded_mask;
        std::vector<int> excluded_pages;
        tat_text_index::PageMask banned_mask;
        std::vector<aps::LayerStore> attn_stores;
        std::vector<GpuSlotTable> gpu_slots;
        Stats stats;
    };

    FetchPlanner() = default;

    bool init(const Config& cfg, std::string& err) {
        err.clear();
        if (cfg.n_layers <= 0) {
            err = "FetchPlanner::init: n_layers must be > 0";
            return false;
        }
        if (cfg.fetch_slots < 0) {
            err = "FetchPlanner::init: fetch_slots must be >= 0";
            return false;
        }
        if (cfg.page_tokens <= 0) {
            err = "FetchPlanner::init: page_tokens must be > 0";
            return false;
        }
        if (cfg.sink_pages < 0 || cfg.recent_pages < 0) {
            err = "FetchPlanner::init: sink_pages and recent_pages must be >= 0";
            return false;
        }
        if (cfg.enable_text) {
            if (cfg.text_top_m <= 0 || cfg.text_cap < cfg.text_top_m) {
                err = "FetchPlanner::init: invalid text_top_m/text_cap";
                return false;
            }
            if (cfg.text_lo < 1 || cfg.text_hi < cfg.text_lo ||
                cfg.text_hi > static_cast<int>(tat_text_index::kMaxGramLen)) {
                err = "FetchPlanner::init: invalid text_lo/text_hi (must satisfy 1 <= lo <= hi <= 7)";
                return false;
            }
        }
        if (cfg.enable_attn) {
            if (cfg.attn_top_m <= 0 || cfg.attn_cap < cfg.attn_top_m) {
                err = "FetchPlanner::init: invalid attn_top_m/attn_cap";
                return false;
            }
            if (cfg.attn_lag != 0 && cfg.attn_lag != 1) {
                err = "FetchPlanner::init: attn_lag must be 0 or 1";
                return false;
            }
        }

        cfg_ = cfg;
        text_index_ = tat_text_index::TextPageIndex(
            static_cast<std::size_t>(cfg.recent_pages),
            static_cast<std::size_t>(cfg.sink_pages),
            static_cast<std::size_t>(cfg.page_tokens));
        text_index_.set_freeze_far(cfg.freeze_far);
        text_lru_ = tat_text_index::PageLruCache(static_cast<std::size_t>((std::max)(cfg.text_cap, 0)));

        always_mask_.clear();
        always_pages_.clear();
        excluded_mask_.clear();
        excluded_pages_.clear();
        banned_mask_.clear();

        // Sink pages [0, sink_pages) are always visible in seq_id=0.
        for (int p = 0; p < cfg.sink_pages; ++p) {
            always_mask_.add(static_cast<uint32_t>(p));
            banned_mask_.add(static_cast<uint32_t>(p));
            always_pages_.push_back(p);
        }

        attn_stores_.assign(static_cast<std::size_t>(cfg.n_layers), aps::LayerStore{});
        gpu_slots_.clear();
        gpu_slots_.reserve(static_cast<std::size_t>(cfg.n_layers));
        for (int L = 0; L < cfg.n_layers; ++L) {
            gpu_slots_.emplace_back(cfg.fetch_slots);
        }

        stats_ = Stats{};
        stats_.layer_transfers.assign(static_cast<std::size_t>(cfg.n_layers), 0ULL);
        stats_.layer_evictions.assign(static_cast<std::size_t>(cfg.n_layers), 0ULL);

        fast_search_exclude_.clear();
        fast_search_exclude_ptrs_.assign(static_cast<std::size_t>(cfg.n_layers), nullptr);
        exclude_dirty_ = true;
        last_exclude_far_hi_ = 0u;
        initialized_ = true;
        return true;
    }

    bool is_initialized() const noexcept { return initialized_; }
    const Config& config() const noexcept { return cfg_; }
    const Stats& stats() const noexcept { return stats_; }

    void reset_stats() {
        stats_.steps = 0;
        stats_.total_transfers = 0;
        stats_.total_evictions = 0;
        stats_.layer_transfers.assign(static_cast<std::size_t>(cfg_.n_layers), 0ULL);
        stats_.layer_evictions.assign(static_cast<std::size_t>(cfg_.n_layers), 0ULL);
        stats_.token_transfers.clear();
    }

    // Replace the always-visible page set (sink pages [0, sink_pages) are always retained).
    bool set_always_pages(const std::vector<int>& pages, std::string& err) {
        err.clear();
        if (!initialized_) {
            err = "FetchPlanner is not initialized";
            return false;
        }
        for (int p : pages) {
            if (p < 0) {
                err = "set_always_pages: negative page id " + std::to_string(p);
                return false;
            }
        }
        always_mask_.clear();
        always_pages_.clear();
        always_pages_.reserve(pages.size() + static_cast<std::size_t>(cfg_.sink_pages));
        for (int p = 0; p < cfg_.sink_pages; ++p) {
            always_pages_.push_back(p);
        }
        for (int p : pages) {
            always_pages_.push_back(p);
        }
        std::sort(always_pages_.begin(), always_pages_.end());
        always_pages_.erase(std::unique(always_pages_.begin(), always_pages_.end()), always_pages_.end());
        for (int p : always_pages_) {
            always_mask_.add(static_cast<uint32_t>(p));
            for (auto& st : gpu_slots_) {
                st.remove_page(p);
            }
        }
        rebuild_banned_mask_();
        return true;
    }

    bool add_always_page(int page, std::string& err) {
        err.clear();
        if (!initialized_) {
            err = "FetchPlanner is not initialized";
            return false;
        }
        if (page < 0) {
            err = "add_always_page: negative page id " + std::to_string(page);
            return false;
        }
        const uint32_t pu = static_cast<uint32_t>(page);
        if (!always_mask_.contains(pu)) {
            always_mask_.add(pu);
            banned_mask_.add(pu);
            const auto it = std::lower_bound(always_pages_.begin(), always_pages_.end(), page);
            always_pages_.insert(it, page);
            for (auto& st : gpu_slots_) {
                st.remove_page(page);
            }
            exclude_dirty_ = true;
        }
        return true;
    }

    bool add_always_pages(const std::vector<int>& pages, std::string& err) {
        err.clear();
        if (!initialized_) {
            err = "FetchPlanner is not initialized";
            return false;
        }
        for (int p : pages) {
            if (p < 0) {
                err = "add_always_pages: negative page id " + std::to_string(p);
                return false;
            }
        }
        for (int p : pages) {
            if (!add_always_page(p, err)) {
                return false;
            }
        }
        return true;
    }

    // Closed / non-visible excluded pages (e.g. X7b summary host pages): banned from search, not visible.
    bool set_excluded_pages(const std::vector<int>& pages, std::string& err) {
        err.clear();
        if (!initialized_) {
            err = "FetchPlanner is not initialized";
            return false;
        }
        for (int p : pages) {
            if (p < 0) {
                err = "set_excluded_pages: negative page id " + std::to_string(p);
                return false;
            }
        }
        excluded_mask_.clear();
        excluded_pages_ = pages;
        std::sort(excluded_pages_.begin(), excluded_pages_.end());
        excluded_pages_.erase(std::unique(excluded_pages_.begin(), excluded_pages_.end()), excluded_pages_.end());
        for (int p : excluded_pages_) {
            excluded_mask_.add(static_cast<uint32_t>(p));
            for (auto& st : gpu_slots_) {
                st.remove_page(p);
            }
        }
        rebuild_banned_mask_();
        return true;
    }

    bool add_excluded_page(int page, std::string& err) {
        err.clear();
        if (!initialized_) {
            err = "FetchPlanner is not initialized";
            return false;
        }
        if (page < 0) {
            err = "add_excluded_page: negative page id " + std::to_string(page);
            return false;
        }
        const uint32_t pu = static_cast<uint32_t>(page);
        if (!excluded_mask_.contains(pu)) {
            excluded_mask_.add(pu);
            banned_mask_.add(pu);
            const auto it = std::lower_bound(excluded_pages_.begin(), excluded_pages_.end(), page);
            excluded_pages_.insert(it, page);
            for (auto& st : gpu_slots_) {
                st.remove_page(page);
            }
            exclude_dirty_ = true;
        }
        return true;
    }

    bool is_always_page(int page) const noexcept {
        return page >= 0 && always_mask_.contains(static_cast<uint32_t>(page));
    }

    bool is_excluded_page(int page) const noexcept {
        return page >= 0 && excluded_mask_.contains(static_cast<uint32_t>(page));
    }

    bool is_banned_candidate(int page) const noexcept {
        return page >= 0 && banned_mask_.contains(static_cast<uint32_t>(page));
    }

    const std::vector<int>& always_pages() const noexcept { return always_pages_; }
    const std::vector<int>& excluded_pages() const noexcept { return excluded_pages_; }

    // Bulk-ingest prefix tokens without ranking or GPU slot updates.
    bool ingest_prefix_tokens(const int32_t* tokens, std::size_t count, std::string& err) {
        err.clear();
        if (!initialized_) {
            err = "FetchPlanner is not initialized";
            return false;
        }
        if (count > 0 && tokens == nullptr) {
            err = "ingest_prefix_tokens: null token pointer with count > 0";
            return false;
        }
        if (count > 0) {
            text_index_.append_batch(tokens, count);
            exclude_dirty_ = true;
        }
        return true;
    }

    void set_freeze_far(bool freeze) {
        cfg_.freeze_far = freeze;
        text_index_.set_freeze_far(freeze);
        exclude_dirty_ = true;
    }

    // Explicit window graduation (without FastPageSearch): advances FAR index by page `page_id`
    // and marks it always-visible if `is_scaffold` is true.
    bool graduate_page(int page_id, bool is_scaffold, std::string& err) {
        err.clear();
        if (!initialized_) {
            err = "FetchPlanner is not initialized";
            return false;
        }
        if (!validate_graduation_target_(page_id, err)) {
            return false;
        }
        text_index_.advance_far_to(static_cast<uint32_t>(page_id + 1));
        if (is_scaffold) {
            if (!add_always_page(page_id, err)) {
                return false;
            }
        }
        exclude_dirty_ = true;
        return true;
    }

    // Explicit window graduation WITH optional fps::FastPageSearch integration.
    // `k_mean_all_layers`: float[n_layers * n_kv * dim] (layer-major, KV-head-major) for `page_id`.
    // Pads any earlier un-added indices (e.g. sink pages [0, sink_pages)) with zeros (excluded by mask)
    // so FastPageSearch internal page indices match global page IDs 1-to-1.
    // Fails closed atomically on invalid page order, capacity overflow, or non-finite k_mean.
    template <typename FastSearchT>
    bool graduate_page_with_search(
        int page_id,
        bool is_scaffold,
        const float* k_mean_all_layers,
        FastSearchT* fast_search,
        std::string& err) {
        err.clear();
        if (!initialized_) {
            err = "FetchPlanner is not initialized";
            return false;
        }
        if (!validate_graduation_target_(page_id, err)) {
            return false;
        }

        if (fast_search != nullptr) {
            if (!fast_search->is_initialized()) {
                err = "graduate_page_with_search: FastPageSearch is not initialized";
                return false;
            }
            if (k_mean_all_layers == nullptr) {
                err = "graduate_page_with_search: k_mean_all_layers is null";
                return false;
            }
            const auto& fcfg = fast_search->config();
            if (fcfg.n_layers != cfg_.n_layers) {
                err = "graduate_page_with_search: FastPageSearch n_layers mismatch";
                return false;
            }
            if (page_id >= fast_search->max_pages()) {
                err = "graduate_page_with_search: page_id (" + std::to_string(page_id) +
                      ") >= FastPageSearch max_pages (" + std::to_string(fast_search->max_pages()) + ")";
                return false;
            }
            for (int L = 0; L < cfg_.n_layers; ++L) {
                if (fast_search->page_count(L) > page_id) {
                    err = "graduate_page_with_search: FastPageSearch already has page_id " +
                          std::to_string(page_id) + " at layer " + std::to_string(L);
                    return false;
                }
            }
            const std::size_t per_layer_floats =
                static_cast<std::size_t>(fcfg.n_kv) * static_cast<std::size_t>(fcfg.dim);
            const std::size_t total_floats =
                static_cast<std::size_t>(cfg_.n_layers) * per_layer_floats;
            for (std::size_t i = 0; i < total_floats; ++i) {
                if (!std::isfinite(k_mean_all_layers[i])) {
                    err = "graduate_page_with_search: non-finite k_mean value at index " + std::to_string(i);
                    return false;
                }
            }

            std::vector<float> zero_k(per_layer_floats, 0.0f);
            for (int L = 0; L < cfg_.n_layers; ++L) {
                while (fast_search->page_count(L) < page_id) {
                    if (!fast_search->add_page(L, zero_k.data(), err)) {
                        return false;
                    }
                }
                const float* layer_k = k_mean_all_layers + static_cast<std::size_t>(L) * per_layer_floats;
                if (!fast_search->add_page(L, layer_k, err)) {
                    return false;
                }
            }
        }

        text_index_.advance_far_to(static_cast<uint32_t>(page_id + 1));
        if (is_scaffold) {
            if (!add_always_page(page_id, err)) {
                return false;
            }
        }
        exclude_dirty_ = true;
        return true;
    }

    // Exclusion mask [0, max(min_pages, far_hi)) for FastPageSearch (1 = exclude, 0 = active FAR candidate).
    const std::vector<uint8_t>& fast_search_exclude_mask(int min_pages = 0) {
        sync_exclude_mask_(min_pages);
        return fast_search_exclude_;
    }

    // Convenience [n_layers] pointer array pointing to fast_search_exclude_mask(),
    // directly passable to fps::FastPageSearch::submit_f32_ptrs / submit_f16_ptrs.
    const uint8_t* const* fast_search_exclude_ptrs(int min_pages = 0) {
        sync_exclude_mask_(min_pages);
        return fast_search_exclude_ptrs_.data();
    }

    // Apply attention top-m to a single layer's LayerStore immediately (for post-decode lag=1 updates).
    // Negative page IDs are ignored as sentinels.
    bool update_attn_top_layer(int layer, const int* top_pages, int count, std::string& err) {
        err.clear();
        if (!initialized_) {
            err = "FetchPlanner is not initialized";
            return false;
        }
        if (layer < 0 || layer >= cfg_.n_layers) {
            err = "update_attn_top_layer: layer out of range";
            return false;
        }
        if (count < 0 || (count > 0 && top_pages == nullptr)) {
            err = "update_attn_top_layer: invalid top_pages/count";
            return false;
        }
        if (!cfg_.enable_attn || count == 0) {
            return true;
        }
        apply_attn_top_int_(attn_stores_[static_cast<std::size_t>(layer)], top_pages, count, cfg_.attn_top_m, cfg_.attn_cap);
        return true;
    }

    // Apply attention top-m across all layers (`top_flat`: int[n_layers * stride], -1 = sentinel).
    bool update_attn_top_all(const int* top_flat, int stride, std::string& err) {
        err.clear();
        if (!initialized_) {
            err = "FetchPlanner is not initialized";
            return false;
        }
        if (stride < 0 || (stride > 0 && top_flat == nullptr)) {
            err = "update_attn_top_all: invalid top_flat/stride";
            return false;
        }
        if (!cfg_.enable_attn || stride == 0 || top_flat == nullptr) {
            return true;
        }
        for (int L = 0; L < cfg_.n_layers; ++L) {
            const int* row = top_flat + static_cast<std::size_t>(L) * static_cast<std::size_t>(stride);
            apply_attn_top_int_(attn_stores_[static_cast<std::size_t>(L)], row, stride, cfg_.attn_top_m, cfg_.attn_cap);
        }
        return true;
    }

    // Apply attention top-m across all layers (`top_flat`: uint16_t[n_layers * stride], 0xFFFF = sentinel).
    bool update_attn_top_all_u16(const uint16_t* top_flat, int stride, std::string& err) {
        err.clear();
        if (!initialized_) {
            err = "FetchPlanner is not initialized";
            return false;
        }
        if (stride < 0 || (stride > 0 && top_flat == nullptr)) {
            err = "update_attn_top_all_u16: invalid top_flat/stride";
            return false;
        }
        if (!cfg_.enable_attn || stride == 0 || top_flat == nullptr) {
            return true;
        }
        for (int L = 0; L < cfg_.n_layers; ++L) {
            const uint16_t* row = top_flat + static_cast<std::size_t>(L) * static_cast<std::size_t>(stride);
            apply_attn_top_u16_(attn_stores_[static_cast<std::size_t>(L)], row, stride, cfg_.attn_top_m, cfg_.attn_cap);
        }
        return true;
    }

    // Advance by 1 token (`int` attention top-m from previous token for lag=1; pass nullptr if none).
    // Atomically fails closed without corrupting caches or GPU slots if any layer exceeds F.
    bool step(
        int32_t token_id,
        const int* prev_attn_top_flat,
        int prev_attn_stride,
        StepPlan& out,
        std::string& err) {
        return step_impl_(token_id, prev_attn_top_flat, nullptr, prev_attn_stride, out, err);
    }

    // Advance by 1 token (`uint16_t` attention top-m from previous token, 0xFFFF = sentinel).
    bool step_u16(
        int32_t token_id,
        const uint16_t* prev_attn_top_flat,
        int prev_attn_stride,
        StepPlan& out,
        std::string& err) {
        return step_impl_(token_id, nullptr, prev_attn_top_flat, prev_attn_stride, out, err);
    }

    // Convenience wrapper when no attention top-m arrives on this step (Stage 2 or row 0 of lag=1).
    bool step_text_only(int32_t token_id, StepPlan& out, std::string& err) {
        return step_impl_(token_id, nullptr, nullptr, 0, out, err);
    }

    // Worst-case mathematically safe live batch size B so |union_{r<B} need[L][r]| <= F never overflows
    // (B <= 1 + floor((F - cap) / m)).
    int max_safe_live_batch_size() const noexcept {
        if (!initialized_) {
            return 0;
        }
        const int base_cap =
            (cfg_.enable_text ? cfg_.text_cap : 0) + (cfg_.enable_attn ? cfg_.attn_cap : 0);
        const int per_step_new =
            (cfg_.enable_text ? cfg_.text_top_m : 0) + (cfg_.enable_attn ? cfg_.attn_top_m : 0);
        if (cfg_.fetch_slots < base_cap) {
            return 0;
        }
        if (per_step_new <= 0) {
            return (std::numeric_limits<int>::max)();
        }
        return 1 + (cfg_.fetch_slots - base_cap) / per_step_new;
    }

    // Pack the maximal contiguous prefix B of `tokens[0..n_tokens-1]` (1 <= B <= min(n_tokens, max_batch))
    // such that for EVERY layer L, |union_{r<B} need[L][r]| <= F.
    // `prev_attn_top_flat` (if non-null): int[n_tokens][n_layers][prev_attn_stride], -1 = sentinel.
    // Per-token visible sets match 1-token-at-a-time step() bit-for-bit.
    bool plan_batch(
        const int32_t* tokens,
        int n_tokens,
        const int* prev_attn_top_flat,
        int prev_attn_stride,
        int max_batch_tokens,
        BatchPlan& out,
        std::string& err) {
        return plan_batch_impl_(
            tokens, n_tokens, prev_attn_top_flat, nullptr, prev_attn_stride, max_batch_tokens, out, err);
    }

    // Same as plan_batch(), with uint16_t attention top-m (0xFFFF = sentinel).
    bool plan_batch_u16(
        const int32_t* tokens,
        int n_tokens,
        const uint16_t* prev_attn_top_flat,
        int prev_attn_stride,
        int max_batch_tokens,
        BatchPlan& out,
        std::string& err) {
        return plan_batch_impl_(
            tokens, n_tokens, nullptr, prev_attn_top_flat, prev_attn_stride, max_batch_tokens, out, err);
    }

    // Save a complete, independent snapshot of planner state (post-prefill fork point).
    Snapshot save_snapshot() const {
        Snapshot s;
        s.cfg = cfg_;
        s.initialized = initialized_;
        s.text_index = text_index_;
        s.text_lru = text_lru_;
        s.always_mask = always_mask_;
        s.always_pages = always_pages_;
        s.excluded_mask = excluded_mask_;
        s.excluded_pages = excluded_pages_;
        s.banned_mask = banned_mask_;
        s.attn_stores = attn_stores_;
        s.gpu_slots = gpu_slots_;
        s.stats = stats_;
        return s;
    }

    // Restore planner state from a previously saved Snapshot.
    bool restore_snapshot(const Snapshot& snap, std::string& err) {
        err.clear();
        if (!snap.initialized) {
            err = "restore_snapshot: snapshot is uninitialized";
            return false;
        }
        cfg_ = snap.cfg;
        initialized_ = snap.initialized;
        text_index_ = snap.text_index;
        text_lru_ = snap.text_lru;
        always_mask_ = snap.always_mask;
        always_pages_ = snap.always_pages;
        excluded_mask_ = snap.excluded_mask;
        excluded_pages_ = snap.excluded_pages;
        banned_mask_ = snap.banned_mask;
        attn_stores_ = snap.attn_stores;
        gpu_slots_ = snap.gpu_slots;
        stats_ = snap.stats;

        fast_search_exclude_.clear();
        fast_search_exclude_ptrs_.assign(static_cast<std::size_t>(cfg_.n_layers), nullptr);
        exclude_dirty_ = true;
        last_exclude_far_hi_ = 0u;
        return true;
    }

    const GpuSlotTable& slot_table(int layer) const {
        return gpu_slots_[static_cast<std::size_t>(layer)];
    }

    const aps::LayerStore& attn_store(int layer) const {
        return attn_stores_[static_cast<std::size_t>(layer)];
    }

    const tat_text_index::TextPageIndex& text_index() const noexcept { return text_index_; }
    const tat_text_index::PageLruCache& text_lru() const noexcept { return text_lru_; }
    uint32_t far_lo() const noexcept { return text_index_.far_lo(); }
    uint32_t far_hi() const noexcept { return text_index_.far_hi(); }
    std::size_t token_count() const noexcept { return text_index_.token_count(); }

    // Verify slot-table invariants and slot-to-visible alignment after step().
    bool verify_slot_invariants(const StepPlan& plan, std::string& err) const {
        err.clear();
        if (!initialized_) {
            err = "FetchPlanner is not initialized";
            return false;
        }
        if (static_cast<int>(plan.visible_pages.size()) != cfg_.n_layers ||
            static_cast<int>(plan.visible_slots.size()) != cfg_.n_layers) {
            err = "verify_slot_invariants: StepPlan layer count mismatch";
            return false;
        }
        for (int L = 0; L < cfg_.n_layers; ++L) {
            const auto& vp = plan.visible_pages[static_cast<std::size_t>(L)];
            const auto& vs = plan.visible_slots[static_cast<std::size_t>(L)];
            if (vp.size() != vs.size()) {
                err = "verify_slot_invariants: visible_pages/visible_slots size mismatch at layer " +
                      std::to_string(L);
                return false;
            }
            if (!gpu_slots_[static_cast<std::size_t>(L)].verify_invariants(vp, &banned_mask_, err)) {
                err = "layer " + std::to_string(L) + ": " + err;
                return false;
            }
            for (std::size_t i = 0; i < vp.size(); ++i) {
                if (gpu_slots_[static_cast<std::size_t>(L)].page_at_slot(vs[i]) != vp[i]) {
                    err = "verify_slot_invariants: slot mismatch at layer " + std::to_string(L) +
                          " page " + std::to_string(vp[i]) + " slot " + std::to_string(vs[i]);
                    return false;
                }
            }
        }
        return true;
    }

    // Verify slot-table invariants and slot-to-visible alignment after plan_batch().
    bool verify_batch_invariants(const BatchPlan& plan, std::string& err) const {
        err.clear();
        if (!initialized_) {
            err = "FetchPlanner is not initialized";
            return false;
        }
        if (plan.batch_size <= 0 ||
            static_cast<int>(plan.step_visible.size()) != plan.batch_size ||
            static_cast<int>(plan.step_slots.size()) != plan.batch_size ||
            static_cast<int>(plan.union_visible.size()) != cfg_.n_layers) {
            err = "verify_batch_invariants: BatchPlan shape mismatch";
            return false;
        }
        for (int L = 0; L < cfg_.n_layers; ++L) {
            const auto& uv = plan.union_visible[static_cast<std::size_t>(L)];
            if (static_cast<int>(uv.size()) > cfg_.fetch_slots) {
                err = "verify_batch_invariants: union exceeds F at layer " + std::to_string(L);
                return false;
            }
            if (!gpu_slots_[static_cast<std::size_t>(L)].verify_invariants(uv, &banned_mask_, err)) {
                err = "layer " + std::to_string(L) + ": " + err;
                return false;
            }
            for (int r = 0; r < plan.batch_size; ++r) {
                const auto& vp = plan.step_visible[static_cast<std::size_t>(r)][static_cast<std::size_t>(L)];
                const auto& vs = plan.step_slots[static_cast<std::size_t>(r)][static_cast<std::size_t>(L)];
                if (vp.size() != vs.size()) {
                    err = "verify_batch_invariants: step_visible/step_slots size mismatch";
                    return false;
                }
                for (std::size_t i = 0; i < vp.size(); ++i) {
                    if (gpu_slots_[static_cast<std::size_t>(L)].page_at_slot(vs[i]) != vp[i]) {
                        err = "verify_batch_invariants: slot mismatch at step " + std::to_string(r) +
                              " layer " + std::to_string(L) + " page " + std::to_string(vp[i]);
                        return false;
                    }
                }
            }
        }
        return true;
    }

private:
    bool validate_graduation_target_(int page_id, std::string& err) const {
        if (page_id < cfg_.sink_pages) {
            err = "graduate_page: page_id (" + std::to_string(page_id) +
                  ") < sink_pages (" + std::to_string(cfg_.sink_pages) + ")";
            return false;
        }
        const int expected = static_cast<int>(text_index_.far_hi());
        if (page_id != expected) {
            err = "graduate_page: out-of-order page_id (" + std::to_string(page_id) +
                  "), expected " + std::to_string(expected);
            return false;
        }
        const std::size_t need_tokens =
            static_cast<std::size_t>(page_id + 1) * static_cast<std::size_t>(cfg_.page_tokens);
        if (text_index_.token_count() < need_tokens) {
            err = "graduate_page: page_id " + std::to_string(page_id) +
                  " is not complete yet (token_count=" + std::to_string(text_index_.token_count()) +
                  " < " + std::to_string(need_tokens) + ")";
            return false;
        }
        return true;
    }

    void rebuild_banned_mask_() {
        banned_mask_.clear();
        for (int p : always_pages_) {
            banned_mask_.add(static_cast<uint32_t>(p));
        }
        for (int p : excluded_pages_) {
            banned_mask_.add(static_cast<uint32_t>(p));
        }
        exclude_dirty_ = true;
    }

    void sync_exclude_mask_(int min_pages) {
        const uint32_t f_lo = text_index_.far_lo();
        const uint32_t f_hi = text_index_.far_hi();
        const std::size_t target = (std::max)(
            static_cast<std::size_t>((std::max)(min_pages, 0)),
            static_cast<std::size_t>(f_hi));
        if (!exclude_dirty_ && fast_search_exclude_.size() >= target && last_exclude_far_hi_ == f_hi) {
            return;
        }
        fast_search_exclude_.assign(target, static_cast<uint8_t>(0u));
        for (std::size_t p = 0; p < target; ++p) {
            const uint32_t pu = static_cast<uint32_t>(p);
            if (pu < f_lo || pu >= f_hi || banned_mask_.contains(pu)) {
                fast_search_exclude_[p] = static_cast<uint8_t>(1u);
            }
        }
        const uint8_t* ptr = fast_search_exclude_.empty() ? nullptr : fast_search_exclude_.data();
        fast_search_exclude_ptrs_.assign(static_cast<std::size_t>(cfg_.n_layers), ptr);
        exclude_dirty_ = false;
        last_exclude_far_hi_ = f_hi;
    }

    static void apply_attn_top_int_(
        aps::LayerStore& store,
        const int* top_pages,
        int count,
        int top_m,
        int cap) {
        const int limit = (std::min)(count, top_m);
        int valid_buf[64];
        int n_valid = 0;
        std::vector<int> valid_dyn;
        if (limit <= 64) {
            for (int k = 0; k < limit; ++k) {
                if (top_pages[k] >= 0) {
                    valid_buf[n_valid++] = top_pages[k];
                }
            }
            // Insert lowest rank -> highest rank so rank 0 becomes newest (MRU).
            for (int i = n_valid - 1; i >= 0; --i) {
                store.touch_or_insert(valid_buf[i]);
            }
        } else {
            valid_dyn.reserve(static_cast<std::size_t>(limit));
            for (int k = 0; k < limit; ++k) {
                if (top_pages[k] >= 0) {
                    valid_dyn.push_back(top_pages[k]);
                }
            }
            for (std::size_t i = valid_dyn.size(); i > 0; --i) {
                store.touch_or_insert(valid_dyn[i - 1]);
            }
        }
        store.evict_to_cap(cap);
    }

    static void apply_attn_top_u16_(
        aps::LayerStore& store,
        const uint16_t* top_pages,
        int count,
        int top_m,
        int cap) {
        const int limit = (std::min)(count, top_m);
        int valid_buf[64];
        int n_valid = 0;
        std::vector<int> valid_dyn;
        if (limit <= 64) {
            for (int k = 0; k < limit; ++k) {
                if (top_pages[k] != kAttnSentinelU16) {
                    valid_buf[n_valid++] = static_cast<int>(top_pages[k]);
                }
            }
            for (int i = n_valid - 1; i >= 0; --i) {
                store.touch_or_insert(valid_buf[i]);
            }
        } else {
            valid_dyn.reserve(static_cast<std::size_t>(limit));
            for (int k = 0; k < limit; ++k) {
                if (top_pages[k] != kAttnSentinelU16) {
                    valid_dyn.push_back(static_cast<int>(top_pages[k]));
                }
            }
            for (std::size_t i = valid_dyn.size(); i > 0; --i) {
                store.touch_or_insert(valid_dyn[i - 1]);
            }
        }
        store.evict_to_cap(cap);
    }

    bool would_auto_advance_far_(std::size_t current_token_count) const noexcept {
        if (text_index_.far_frozen()) {
            return false;
        }
        const std::size_t next_toks = current_token_count + 1u;
        const std::size_t pt = text_index_.page_tokens();
        if ((next_toks % pt) != 0u) {
            return false;
        }
        const std::size_t complete_pages = next_toks / pt;
        if (complete_pages <= text_index_.recent_pages()) {
            return false;
        }
        const uint32_t target_hi = static_cast<uint32_t>(complete_pages - text_index_.recent_pages());
        return target_hi > text_index_.far_hi();
    }

    void build_filtered_text_pages_(const tat_text_index::PageLruCache& lru, std::vector<int>& out) const {
        out.clear();
        if (!cfg_.enable_text) {
            return;
        }
        const auto pages = lru.sorted_pages();
        out.reserve(pages.size());
        for (uint32_t p : pages) {
            if (!banned_mask_.contains(p)) {
                out.push_back(static_cast<int>(p));
            }
        }
    }

    void build_filtered_attn_pages_(const aps::LayerStore& store, std::vector<int>& out) const {
        out.clear();
        if (!cfg_.enable_attn) {
            return;
        }
        out.reserve(store.size());
        for (int p : store.lru_order()) {
            if (p >= 0 && !banned_mask_.contains(static_cast<uint32_t>(p))) {
                out.push_back(p);
            }
        }
        std::sort(out.begin(), out.end());
        out.erase(std::unique(out.begin(), out.end()), out.end());
    }

    static void merge_sorted_unique_(
        const std::vector<int>& a,
        const std::vector<int>& b,
        std::vector<int>& out) {
        out.clear();
        out.reserve(a.size() + b.size());
        std::size_t i = 0;
        std::size_t j = 0;
        while (i < a.size() && j < b.size()) {
            if (a[i] < b[j]) {
                out.push_back(a[i++]);
            } else if (b[j] < a[i]) {
                out.push_back(b[j++]);
            } else {
                out.push_back(a[i]);
                ++i;
                ++j;
            }
        }
        while (i < a.size()) out.push_back(a[i++]);
        while (j < b.size()) out.push_back(b[j++]);
    }

    bool step_impl_(
        int32_t token_id,
        const int* prev_attn_i32,
        const uint16_t* prev_attn_u16,
        int prev_attn_stride,
        StepPlan& out,
        std::string& err) {
        err.clear();
        if (!initialized_) {
            err = "FetchPlanner is not initialized";
            return false;
        }
        const bool has_prev_attn = (prev_attn_i32 != nullptr || prev_attn_u16 != nullptr);
        if (has_prev_attn && prev_attn_stride <= 0) {
            err = "FetchPlanner::step: prev_attn_stride must be > 0 when prev_attn_top is non-null";
            return false;
        }

        // 1. Prepare tentative attention stores (do not commit until capacity check passes).
        std::vector<aps::LayerStore> next_attn = attn_stores_;
        if (cfg_.enable_attn && has_prev_attn) {
            for (int L = 0; L < cfg_.n_layers; ++L) {
                const std::size_t off = static_cast<std::size_t>(L) * static_cast<std::size_t>(prev_attn_stride);
                if (prev_attn_i32 != nullptr) {
                    apply_attn_top_int_(
                        next_attn[static_cast<std::size_t>(L)],
                        prev_attn_i32 + off,
                        prev_attn_stride,
                        cfg_.attn_top_m,
                        cfg_.attn_cap);
                } else {
                    apply_attn_top_u16_(
                        next_attn[static_cast<std::size_t>(L)],
                        prev_attn_u16 + off,
                        prev_attn_stride,
                        cfg_.attn_top_m,
                        cfg_.attn_cap);
                }
            }
        }

        // 2. Prepare tentative text LRU.
        // If auto-graduation will NOT trigger, peek using 7-token suffix so TextPageIndex is untouched on failure.
        const bool will_advance_far = would_auto_advance_far_(text_index_.token_count());
        tat_text_index::PageLruCache next_text_lru = text_lru_;
        bool text_committed = false;

        if (will_advance_far) {
            // Auto-graduation happens on a 64-token boundary when !freeze_far.
            // To preserve fail-closed atomicity even on this rare boundary, keep a lightweight check:
            // we only have to advance text_index_ to rank against the newly graduated page.
            // If we need full rollback on capacity overflow at a graduation boundary, copy text_index_?
            // No: instead, check if the worst-case bound can even fail; only save a backup if F < text_cap + attn_cap!
            const bool may_overflow =
                cfg_.fetch_slots < ((cfg_.enable_text ? cfg_.text_cap : 0) + (cfg_.enable_attn ? cfg_.attn_cap : 0));
            tat_text_index::TextPageIndex backup_idx;
            if (may_overflow) {
                backup_idx = text_index_;
            }
            text_index_.append(token_id);
            text_committed = true;
            if (cfg_.enable_text) {
                const auto top = text_index_.rank(
                    static_cast<std::size_t>(cfg_.text_top_m), cfg_.text_lo, &banned_mask_, cfg_.text_hi);
                next_text_lru.update(top);
            }
            // Pre-check capacity across all layers before committing!
            std::vector<int> tmp_text;
            build_filtered_text_pages_(next_text_lru, tmp_text);
            std::vector<int> tmp_attn;
            std::vector<int> tmp_need;
            for (int L = 0; L < cfg_.n_layers; ++L) {
                build_filtered_attn_pages_(next_attn[static_cast<std::size_t>(L)], tmp_attn);
                merge_sorted_unique_(tmp_text, tmp_attn, tmp_need);
                if (static_cast<int>(tmp_need.size()) > cfg_.fetch_slots) {
                    if (may_overflow) {
                        text_index_ = std::move(backup_idx);
                    }
                    err = "fetch slot overflow at layer " + std::to_string(L) +
                          ": visible fetch pages (" + std::to_string(tmp_need.size()) +
                          ") > fetch_slots F (" + std::to_string(cfg_.fetch_slots) + ")";
                    return false;
                }
            }
        } else if (cfg_.enable_text) {
            int32_t suffix_buf[tat_text_index::kMaxGramLen];
            const auto& toks = text_index_.tokens();
            const std::size_t prev_keep = (std::min)(toks.size(), tat_text_index::kMaxGramLen - 1u);
            const std::size_t base = toks.size() - prev_keep;
            for (std::size_t i = 0; i < prev_keep; ++i) {
                suffix_buf[i] = toks[base + i];
            }
            suffix_buf[prev_keep] = token_id;
            const auto ranked = text_index_.rank_scored_for_suffix(
                suffix_buf, prev_keep + 1u,
                static_cast<std::size_t>(cfg_.text_top_m), cfg_.text_lo, &banned_mask_, cfg_.text_hi);
            next_text_lru.update(ranked);
        }

        // 3. Build per-layer visible sets and validate |need[L]| <= F across ALL layers before mutating slots.
        std::vector<int> text_vis;
        build_filtered_text_pages_(next_text_lru, text_vis);

        std::vector<std::vector<int>> attn_vis(static_cast<std::size_t>(cfg_.n_layers));
        std::vector<std::vector<int>> need_all(static_cast<std::size_t>(cfg_.n_layers));
        for (int L = 0; L < cfg_.n_layers; ++L) {
            const std::size_t lu = static_cast<std::size_t>(L);
            build_filtered_attn_pages_(next_attn[lu], attn_vis[lu]);
            merge_sorted_unique_(text_vis, attn_vis[lu], need_all[lu]);
            if (static_cast<int>(need_all[lu].size()) > cfg_.fetch_slots) {
                err = "fetch slot overflow at layer " + std::to_string(L) +
                      ": visible fetch pages (" + std::to_string(need_all[lu].size()) +
                      ") > fetch_slots F (" + std::to_string(cfg_.fetch_slots) + ")";
                return false;
            }
        }

        // 4. Commit all state atomically (guaranteed to succeed).
        if (!text_committed) {
            text_index_.append(token_id);
        }
        if (will_advance_far) {
            exclude_dirty_ = true;
        }
        text_lru_ = std::move(next_text_lru);
        attn_stores_ = std::move(next_attn);

        out.token_id = token_id;
        out.text_visible = std::move(text_vis);
        out.attn_visible = std::move(attn_vis);
        out.visible_pages = std::move(need_all);
        out.visible_slots.assign(static_cast<std::size_t>(cfg_.n_layers), {});
        out.transfers.clear();
        out.layer_transfer_counts.assign(static_cast<std::size_t>(cfg_.n_layers), 0);
        out.total_transfers = 0;
        out.total_evictions = 0;

        for (int L = 0; L < cfg_.n_layers; ++L) {
            const std::size_t lu = static_cast<std::size_t>(L);
            int l_tr = 0;
            int l_ev = 0;
            if (!gpu_slots_[lu].apply_need(L, out.visible_pages[lu], out.transfers, l_tr, l_ev, err)) {
                return false;
            }
            out.layer_transfer_counts[lu] = l_tr;
            out.total_transfers += l_tr;
            out.total_evictions += l_ev;
            stats_.layer_transfers[lu] += static_cast<uint64_t>(l_tr);
            stats_.layer_evictions[lu] += static_cast<uint64_t>(l_ev);

            auto& slots_l = out.visible_slots[lu];
            slots_l.reserve(out.visible_pages[lu].size());
            for (int p : out.visible_pages[lu]) {
                slots_l.push_back(gpu_slots_[lu].slot_of(p));
            }
        }

        ++stats_.steps;
        stats_.total_transfers += static_cast<uint64_t>(out.total_transfers);
        stats_.total_evictions += static_cast<uint64_t>(out.total_evictions);
        stats_.token_transfers.push_back(out.total_transfers);
        return true;
    }

    bool plan_batch_impl_(
        const int32_t* tokens,
        int n_tokens,
        const int* prev_attn_i32,
        const uint16_t* prev_attn_u16,
        int prev_attn_stride,
        int max_batch_tokens,
        BatchPlan& out,
        std::string& err) {
        err.clear();
        if (!initialized_) {
            err = "FetchPlanner is not initialized";
            return false;
        }
        if (n_tokens <= 0 || tokens == nullptr) {
            err = "plan_batch: tokens must be non-null with n_tokens > 0";
            return false;
        }
        const bool has_prev_attn = (prev_attn_i32 != nullptr || prev_attn_u16 != nullptr);
        if (has_prev_attn && prev_attn_stride <= 0) {
            err = "plan_batch: prev_attn_stride must be > 0 when prev_attn_top is non-null";
            return false;
        }

        const int limit = (max_batch_tokens > 0) ? (std::min)(n_tokens, max_batch_tokens) : n_tokens;

        // Build rolling suffix window (last <= 6 tokens of text_index_ + accepted tokens in this batch).
        std::vector<int32_t> suffix_window;
        {
            const auto& toks = text_index_.tokens();
            const std::size_t prev_keep = (std::min)(toks.size(), tat_text_index::kMaxGramLen - 1u);
            suffix_window.reserve(prev_keep + static_cast<std::size_t>(limit));
            const std::size_t base = toks.size() - prev_keep;
            for (std::size_t i = 0; i < prev_keep; ++i) {
                suffix_window.push_back(toks[base + i]);
            }
        }

        tat_text_index::PageLruCache next_text_lru = text_lru_;
        std::vector<aps::LayerStore> next_attn = attn_stores_;
        std::vector<std::vector<int>> union_vis(static_cast<std::size_t>(cfg_.n_layers));
        std::vector<std::vector<std::vector<int>>> step_vis;
        step_vis.reserve(static_cast<std::size_t>(limit));

        const std::size_t row_attn_stride =
            static_cast<std::size_t>(cfg_.n_layers) * static_cast<std::size_t>(prev_attn_stride);

        bool committed_r0 = false;
        tat_text_index::TextPageIndex r0_backup;
        bool has_r0_backup = false;

        std::vector<int> cand_text_vis;
        std::vector<int> cand_attn_vis;
        std::vector<std::vector<int>> cand_step_need(static_cast<std::size_t>(cfg_.n_layers));
        std::vector<std::vector<int>> cand_union(static_cast<std::size_t>(cfg_.n_layers));

        int accepted = 0;
        for (int r = 0; r < limit; ++r) {
            const std::size_t cur_tok_count =
                text_index_.token_count() + static_cast<std::size_t>(r - (committed_r0 ? 1 : 0));
            const bool will_adv = would_auto_advance_far_(cur_tok_count);

            // End batch cleanly before an auto-graduation boundary so text_index_ stays exact without rollback.
            if (will_adv && r > 0) {
                break;
            }

            // Prepare tentative caches for token r.
            tat_text_index::PageLruCache cand_lru = next_text_lru;
            std::vector<aps::LayerStore> cand_attn = next_attn;

            if (cfg_.enable_attn && has_prev_attn) {
                const std::size_t row_base = static_cast<std::size_t>(r) * row_attn_stride;
                for (int L = 0; L < cfg_.n_layers; ++L) {
                    const std::size_t off = row_base + static_cast<std::size_t>(L) * static_cast<std::size_t>(prev_attn_stride);
                    if (prev_attn_i32 != nullptr) {
                        apply_attn_top_int_(
                            cand_attn[static_cast<std::size_t>(L)],
                            prev_attn_i32 + off,
                            prev_attn_stride,
                            cfg_.attn_top_m,
                            cfg_.attn_cap);
                    } else {
                        apply_attn_top_u16_(
                            cand_attn[static_cast<std::size_t>(L)],
                            prev_attn_u16 + off,
                            prev_attn_stride,
                            cfg_.attn_top_m,
                            cfg_.attn_cap);
                    }
                }
            }

            if (will_adv) {
                // r == 0 only: commit tok[0] to advance FAR before ranking.
                const bool may_overflow =
                    cfg_.fetch_slots < ((cfg_.enable_text ? cfg_.text_cap : 0) + (cfg_.enable_attn ? cfg_.attn_cap : 0));
                if (may_overflow) {
                    r0_backup = text_index_;
                    has_r0_backup = true;
                }
                text_index_.append(tokens[0]);
                committed_r0 = true;
                if (cfg_.enable_text) {
                    const auto top = text_index_.rank(
                        static_cast<std::size_t>(cfg_.text_top_m), cfg_.text_lo, &banned_mask_, cfg_.text_hi);
                    cand_lru.update(top);
                }
            } else if (cfg_.enable_text) {
                suffix_window.push_back(tokens[r]);
                const std::size_t slen = (std::min)(suffix_window.size(), tat_text_index::kMaxGramLen);
                const int32_t* sptr = suffix_window.data() + (suffix_window.size() - slen);
                const auto ranked = text_index_.rank_scored_for_suffix(
                    sptr, slen,
                    static_cast<std::size_t>(cfg_.text_top_m), cfg_.text_lo, &banned_mask_, cfg_.text_hi);
                cand_lru.update(ranked);
                suffix_window.pop_back();
            }

            build_filtered_text_pages_(cand_lru, cand_text_vis);

            bool fits = true;
            int overflow_layer = -1;
            int overflow_size = 0;
            for (int L = 0; L < cfg_.n_layers; ++L) {
                const std::size_t lu = static_cast<std::size_t>(L);
                build_filtered_attn_pages_(cand_attn[lu], cand_attn_vis);
                merge_sorted_unique_(cand_text_vis, cand_attn_vis, cand_step_need[lu]);
                merge_sorted_unique_(union_vis[lu], cand_step_need[lu], cand_union[lu]);
                if (static_cast<int>(cand_union[lu].size()) > cfg_.fetch_slots) {
                    fits = false;
                    overflow_layer = L;
                    overflow_size = static_cast<int>(cand_union[lu].size());
                    break;
                }
            }

            if (!fits) {
                if (r == 0) {
                    if (committed_r0 && has_r0_backup) {
                        text_index_ = std::move(r0_backup);
                    }
                    err = "plan_batch: single token 0 overflows fetch_slots F (" +
                          std::to_string(cfg_.fetch_slots) + ") at layer " +
                          std::to_string(overflow_layer) + " (need=" + std::to_string(overflow_size) + ")";
                    return false;
                }
                break;
            }

            // Accept token r into the batch.
            next_text_lru = std::move(cand_lru);
            next_attn = std::move(cand_attn);
            for (int L = 0; L < cfg_.n_layers; ++L) {
                union_vis[static_cast<std::size_t>(L)] = std::move(cand_union[static_cast<std::size_t>(L)]);
            }
            step_vis.push_back(cand_step_need);
            suffix_window.push_back(tokens[r]);
            ++accepted;
        }

        // Commit accepted tokens to TextPageIndex and update caches + GPU slots.
        for (int i = (committed_r0 ? 1 : 0); i < accepted; ++i) {
            text_index_.append(tokens[i]);
        }
        if (committed_r0) {
            exclude_dirty_ = true;
        }
        text_lru_ = std::move(next_text_lru);
        attn_stores_ = std::move(next_attn);

        out.batch_size = accepted;
        out.step_visible = std::move(step_vis);
        out.step_slots.assign(
            static_cast<std::size_t>(accepted),
            std::vector<std::vector<int>>(static_cast<std::size_t>(cfg_.n_layers)));
        out.union_visible = std::move(union_vis);
        out.transfers.clear();
        out.layer_transfer_counts.assign(static_cast<std::size_t>(cfg_.n_layers), 0);
        out.total_transfers = 0;
        out.total_evictions = 0;

        for (int L = 0; L < cfg_.n_layers; ++L) {
            const std::size_t lu = static_cast<std::size_t>(L);
            int l_tr = 0;
            int l_ev = 0;
            if (!gpu_slots_[lu].apply_need(L, out.union_visible[lu], out.transfers, l_tr, l_ev, err)) {
                return false;
            }
            out.layer_transfer_counts[lu] = l_tr;
            out.total_transfers += l_tr;
            out.total_evictions += l_ev;
            stats_.layer_transfers[lu] += static_cast<uint64_t>(l_tr);
            stats_.layer_evictions[lu] += static_cast<uint64_t>(l_ev);

            // Map every step's visible pages to their resident physical slots and refresh chronological LRU order.
            for (int r = 0; r < accepted; ++r) {
                const auto& vp = out.step_visible[static_cast<std::size_t>(r)][lu];
                auto& vs = out.step_slots[static_cast<std::size_t>(r)][lu];
                vs.reserve(vp.size());
                for (int p : vp) {
                    vs.push_back(gpu_slots_[lu].slot_of(p));
                }
                if (!gpu_slots_[lu].touch_resident_pages(vp, err)) {
                    return false;
                }
            }
        }

        stats_.steps += static_cast<uint64_t>(accepted);
        stats_.total_transfers += static_cast<uint64_t>(out.total_transfers);
        stats_.total_evictions += static_cast<uint64_t>(out.total_evictions);
        // Record batch transfer count on step 0 of the batch and 0 on remaining steps so sum == total_transfers.
        stats_.token_transfers.push_back(out.total_transfers);
        for (int r = 1; r < accepted; ++r) {
            stats_.token_transfers.push_back(0);
        }
        return true;
    }

    Config cfg_{};
    bool initialized_ = false;
    tat_text_index::TextPageIndex text_index_;
    tat_text_index::PageLruCache text_lru_;
    tat_text_index::PageMask always_mask_;
    std::vector<int> always_pages_;
    tat_text_index::PageMask excluded_mask_;
    std::vector<int> excluded_pages_;
    tat_text_index::PageMask banned_mask_;
    std::vector<aps::LayerStore> attn_stores_;
    std::vector<GpuSlotTable> gpu_slots_;
    Stats stats_{};

    std::vector<uint8_t> fast_search_exclude_;
    std::vector<const uint8_t*> fast_search_exclude_ptrs_;
    bool exclude_dirty_ = true;
    uint32_t last_exclude_far_hi_ = 0u;
};

}  // namespace planner
