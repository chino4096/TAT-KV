#pragma once

// Mini-engine Pool Planner.
// Header-only C++17 (MSVC cl /O2 /EHsc /std:c++17 /utf-8 /MD /W3).
// Dependencies: C++17 standard library ONLY (no GPU / llama / ggml / model dependency).
//
// Model:
//   - Each attention layer L in [0, n_layers) owns `slots` (= F) GPU pool slots [0, F),
//     where slot s maps to KV cache cells [64*s, 64*s + 64). Everything resident in the
//     pool is kept visible to attention (no per-layer mask rewriting).
//   - Initial pages 0..F-1 are placed via set_initial(slot, page) across all layers and
//     cannot be evicted until graduate(page, pin) is called.
//   - Eviction victim selection within a layer:
//       1. If any empty slot (page == -1) exists: smallest slot index.
//       2. Otherwise: least-recently-used slot that is NOT pinned, IS graduated (or
//          inserted via insert_all / insert_layer), and was NOT touched/inserted during
//          the current step (begin_step). Ties in recency break by smallest slot index.
//   - insert_all / insert_layer process `pages[0..n-1]` (best-first) in reverse order
//     (worst-to-best) so `pages[0]` becomes most-recently-used. Already-resident pages
//     are refreshed in place without emitting a Load.
//   - Loads are appended to `out`. If any layer lacks an evictable slot, the entire call
//     fails closed: returns false with `err` and rolls back ALL planner state and `out`.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace pool {

struct Load {
    int layer = 0;
    int slot = -1;
    int page = -1;
    int evicted_page = -1; // -1 if the slot was previously empty
};

struct Config {
    int n_layers = 16;
    int slots = 0;         // F
    int max_pages = 16384;
};

class PoolPlanner {
public:
    PoolPlanner() = default;

    bool init(const Config& cfg, std::string& err) {
        err.clear();
        if (cfg.n_layers <= 0) {
            err = "PoolPlanner::init: n_layers must be > 0";
            return false;
        }
        if (cfg.slots < 0) {
            err = "PoolPlanner::init: slots (F) must be >= 0";
            return false;
        }
        if (cfg.max_pages <= 0) {
            err = "PoolPlanner::init: max_pages must be > 0";
            return false;
        }

        cfg_ = cfg;
        layers_.clear();
        layers_.resize(static_cast<std::size_t>(cfg.n_layers));
        for (int L = 0; L < cfg.n_layers; ++L) {
            LayerState& ls = layers_[static_cast<std::size_t>(L)];
            ls.slots.assign(static_cast<std::size_t>(cfg.slots), SlotInfo{});
            ls.page_to_slot.assign(static_cast<std::size_t>(cfg.max_pages), -1);
            ls.touch_seq = 0ULL;
            ls.empty_count = cfg.slots;
        }

        step_active_ = false;
        current_step_ = 0ULL;
        step_epoch_ = 0ULL;
        total_loads_ = 0ULL;
        layer_loads_.assign(static_cast<std::size_t>(cfg.n_layers), 0ULL);
        step_loads_.clear();
        initialized_ = true;
        return true;
    }

    // Place an initially prefilled page into `slot` across ALL layers.
    // Cannot be evicted until graduate(page, pin) is called. Does not count as a Load.
    bool set_initial(int slot, int page, std::string& err) {
        err.clear();
        if (!initialized_) {
            err = "PoolPlanner::set_initial: not initialized";
            return false;
        }
        if (slot < 0 || slot >= cfg_.slots) {
            err = "PoolPlanner::set_initial: slot out of range (" + std::to_string(slot) + ")";
            return false;
        }
        if (page < 0 || page >= cfg_.max_pages) {
            err = "PoolPlanner::set_initial: page out of range (" + std::to_string(page) + ")";
            return false;
        }

        const std::size_t su = static_cast<std::size_t>(slot);
        const std::size_t pu = static_cast<std::size_t>(page);
        for (int L = 0; L < cfg_.n_layers; ++L) {
            const LayerState& ls = layers_[static_cast<std::size_t>(L)];
            if (ls.slots[su].page != -1) {
                err = "PoolPlanner::set_initial: slot " + std::to_string(slot) +
                      " already occupied at layer " + std::to_string(L);
                return false;
            }
            if (ls.page_to_slot[pu] != -1) {
                err = "PoolPlanner::set_initial: page " + std::to_string(page) +
                      " already resident at layer " + std::to_string(L);
                return false;
            }
        }

        for (int L = 0; L < cfg_.n_layers; ++L) {
            LayerState& ls = layers_[static_cast<std::size_t>(L)];
            SlotInfo& info = ls.slots[su];
            info.last_touch = 0ULL;
            info.touched_epoch = 0ULL;
            info.page = page;
            info.pinned = 0u;
            info.graduated = 0u;
            ls.page_to_slot[pu] = slot;
            --ls.empty_count;
        }
        return true;
    }

    // Mark an initially resident page as graduated across ALL layers (and pin if `pin == true`).
    bool graduate(int page, bool pin, std::string& err) {
        err.clear();
        if (!initialized_) {
            err = "PoolPlanner::graduate: not initialized";
            return false;
        }
        if (page < 0 || page >= cfg_.max_pages) {
            err = "PoolPlanner::graduate: page out of range (" + std::to_string(page) + ")";
            return false;
        }

        const std::size_t pu = static_cast<std::size_t>(page);
        for (int L = 0; L < cfg_.n_layers; ++L) {
            const LayerState& ls = layers_[static_cast<std::size_t>(L)];
            const int s = ls.page_to_slot[pu];
            if (s == -1) {
                err = "PoolPlanner::graduate: page " + std::to_string(page) +
                      " is not resident at layer " + std::to_string(L);
                return false;
            }
            if (ls.slots[static_cast<std::size_t>(s)].graduated != 0u) {
                err = "PoolPlanner::graduate: page " + std::to_string(page) +
                      " already graduated at layer " + std::to_string(L);
                return false;
            }
        }

        for (int L = 0; L < cfg_.n_layers; ++L) {
            LayerState& ls = layers_[static_cast<std::size_t>(L)];
            const int s = ls.page_to_slot[pu];
            SlotInfo& info = ls.slots[static_cast<std::size_t>(s)];
            info.graduated = 1u;
            if (pin) {
                info.pinned = 1u;
            }
        }
        return true;
    }

    // Begin a new decode step. Any slot inserted or touched during this step cannot be evicted
    // within the same step. `step` must be strictly increasing across calls.
    bool begin_step(uint64_t step, std::string& err) {
        err.clear();
        if (!initialized_) {
            err = "PoolPlanner::begin_step: not initialized";
            return false;
        }
        if (step_active_ && step <= current_step_) {
            err = "PoolPlanner::begin_step: step (" + std::to_string(step) +
                  ") must be strictly greater than previous step (" + std::to_string(current_step_) + ")";
            return false;
        }
        step_active_ = true;
        current_step_ = step;
        ++step_epoch_;
        step_loads_.push_back(0ULL);
        return true;
    }

    // Insert/touch `pages[0..n-1]` (best-first, processed worst-to-best) into ALL layers.
    // Appends emitted Loads to `out`. Atomically rolls back all layers and `out` on failure.
    bool insert_all(const int* pages, int n, bool pin, std::vector<Load>& out, std::string& err) {
        err.clear();
        if (!initialized_) {
            err = "PoolPlanner::insert_all: not initialized";
            return false;
        }
        if (n < 0 || (n > 0 && pages == nullptr)) {
            err = "PoolPlanner::insert_all: invalid pages/n";
            return false;
        }
        if (n == 0) {
            return true;
        }
        for (int i = 0; i < n; ++i) {
            if (pages[i] < 0 || pages[i] >= cfg_.max_pages) {
                err = "PoolPlanner::insert_all: page out of range (" + std::to_string(pages[i]) + ")";
                return false;
            }
        }

        const std::size_t saved_out = out.size();
        const uint64_t saved_total = total_loads_;
        const uint64_t saved_step = step_active_ ? step_loads_.back() : 0ULL;
        std::vector<UndoEntry> undo;
        undo.reserve(static_cast<std::size_t>(cfg_.n_layers) * static_cast<std::size_t>(n));

        for (int L = 0; L < cfg_.n_layers; ++L) {
            if (!insert_layer_core_(L, pages, n, pin, out, undo, err)) {
                rollback_(undo, out, saved_out, saved_total, saved_step);
                return false;
            }
        }
        return true;
    }

    // Insert/touch `pages[0..n-1]` (best-first, processed worst-to-best) into a single `layer`.
    // Appends emitted Loads to `out`. Atomically rolls back layer state and `out` on failure.
    bool insert_layer(int layer, const int* pages, int n, std::vector<Load>& out, std::string& err) {
        err.clear();
        if (!initialized_) {
            err = "PoolPlanner::insert_layer: not initialized";
            return false;
        }
        if (layer < 0 || layer >= cfg_.n_layers) {
            err = "PoolPlanner::insert_layer: layer out of range (" + std::to_string(layer) + ")";
            return false;
        }
        if (n < 0 || (n > 0 && pages == nullptr)) {
            err = "PoolPlanner::insert_layer: invalid pages/n";
            return false;
        }
        if (n == 0) {
            return true;
        }
        for (int i = 0; i < n; ++i) {
            if (pages[i] < 0 || pages[i] >= cfg_.max_pages) {
                err = "PoolPlanner::insert_layer: page out of range (" + std::to_string(pages[i]) + ")";
                return false;
            }
        }

        const std::size_t saved_out = out.size();
        const uint64_t saved_total = total_loads_;
        const uint64_t saved_step = step_active_ ? step_loads_.back() : 0ULL;
        std::vector<UndoEntry> undo;
        undo.reserve(static_cast<std::size_t>(n));

        if (!insert_layer_core_(layer, pages, n, /*pin=*/false, out, undo, err)) {
            rollback_(undo, out, saved_out, saved_total, saved_step);
            return false;
        }
        return true;
    }

    int slot_of(int layer, int page) const noexcept {
        if (!initialized_ || layer < 0 || layer >= cfg_.n_layers || page < 0 || page >= cfg_.max_pages) {
            return -1;
        }
        return layers_[static_cast<std::size_t>(layer)].page_to_slot[static_cast<std::size_t>(page)];
    }

    int page_at(int layer, int slot) const noexcept {
        if (!initialized_ || layer < 0 || layer >= cfg_.n_layers || slot < 0 || slot >= cfg_.slots) {
            return -1;
        }
        return layers_[static_cast<std::size_t>(layer)].slots[static_cast<std::size_t>(slot)].page;
    }

    // Transfer counters: total, per-layer, per-step.
    uint64_t total_loads() const noexcept { return total_loads_; }

    uint64_t layer_loads(int layer) const noexcept {
        if (!initialized_ || layer < 0 || layer >= cfg_.n_layers) {
            return 0ULL;
        }
        return layer_loads_[static_cast<std::size_t>(layer)];
    }

    const std::vector<uint64_t>& layer_loads() const noexcept { return layer_loads_; }
    const std::vector<uint64_t>& step_loads() const noexcept { return step_loads_; }

    uint64_t current_step_loads() const noexcept {
        return step_loads_.empty() ? 0ULL : step_loads_.back();
    }

    uint64_t step_count() const noexcept { return static_cast<uint64_t>(step_loads_.size()); }
    bool is_initialized() const noexcept { return initialized_; }
    const Config& config() const noexcept { return cfg_; }

    bool is_slot_pinned(int layer, int slot) const noexcept {
        if (!initialized_ || layer < 0 || layer >= cfg_.n_layers || slot < 0 || slot >= cfg_.slots) {
            return false;
        }
        return layers_[static_cast<std::size_t>(layer)].slots[static_cast<std::size_t>(slot)].pinned != 0u;
    }

    bool is_slot_graduated(int layer, int slot) const noexcept {
        if (!initialized_ || layer < 0 || layer >= cfg_.n_layers || slot < 0 || slot >= cfg_.slots) {
            return false;
        }
        return layers_[static_cast<std::size_t>(layer)].slots[static_cast<std::size_t>(slot)].graduated != 0u;
    }

    // Strict structural invariant check across all layers (bijection, uniqueness, empty_count).
    bool verify_invariants(std::string& err) const {
        err.clear();
        if (!initialized_) {
            err = "PoolPlanner::verify_invariants: not initialized";
            return false;
        }
        uint64_t sum_layers = 0ULL;
        for (int L = 0; L < cfg_.n_layers; ++L) {
            const LayerState& ls = layers_[static_cast<std::size_t>(L)];
            sum_layers += layer_loads_[static_cast<std::size_t>(L)];
            if (static_cast<int>(ls.slots.size()) != cfg_.slots ||
                static_cast<int>(ls.page_to_slot.size()) != cfg_.max_pages) {
                err = "layer " + std::to_string(L) + ": internal vector size mismatch";
                return false;
            }
            int empty_seen = 0;
            int occ_seen = 0;
            std::vector<uint8_t> page_seen(static_cast<std::size_t>(cfg_.max_pages), 0u);
            for (int s = 0; s < cfg_.slots; ++s) {
                const int p = ls.slots[static_cast<std::size_t>(s)].page;
                if (p == -1) {
                    ++empty_seen;
                } else {
                    if (p < 0 || p >= cfg_.max_pages) {
                        err = "layer " + std::to_string(L) + ": slot " + std::to_string(s) + " has out-of-range page";
                        return false;
                    }
                    if (page_seen[static_cast<std::size_t>(p)] != 0u) {
                        err = "layer " + std::to_string(L) + ": duplicate page " + std::to_string(p) + " in two slots";
                        return false;
                    }
                    page_seen[static_cast<std::size_t>(p)] = 1u;
                    if (ls.page_to_slot[static_cast<std::size_t>(p)] != s) {
                        err = "layer " + std::to_string(L) + ": page_to_slot bijection broken for page " + std::to_string(p);
                        return false;
                    }
                    ++occ_seen;
                }
            }
            if (empty_seen != ls.empty_count) {
                err = "layer " + std::to_string(L) + ": empty_count mismatch";
                return false;
            }
            int mapped_count = 0;
            for (int p = 0; p < cfg_.max_pages; ++p) {
                const int s = ls.page_to_slot[static_cast<std::size_t>(p)];
                if (s != -1) {
                    if (s < 0 || s >= cfg_.slots || ls.slots[static_cast<std::size_t>(s)].page != p) {
                        err = "layer " + std::to_string(L) + ": stray page_to_slot entry for page " + std::to_string(p);
                        return false;
                    }
                    ++mapped_count;
                }
            }
            if (mapped_count != occ_seen) {
                err = "layer " + std::to_string(L) + ": mapped page count != occupied slot count";
                return false;
            }
        }
        if (sum_layers != total_loads_) {
            err = "sum(layer_loads) != total_loads";
            return false;
        }
        return true;
    }

    // Stage 7: Lossless binary serialization of full planner state.
    bool serialize(std::vector<uint8_t>& out, std::string& err) const {
        if (!initialized_) {
            err = "PoolPlanner::serialize: planner not initialized";
            return false;
        }
        if (!verify_invariants(err)) {
            err = "PoolPlanner::serialize: invariant failure before save: " + err;
            return false;
        }
        out.clear();
        auto append_raw = [&](const void* p, std::size_t n) {
            const uint8_t* b = static_cast<const uint8_t*>(p);
            out.insert(out.end(), b, b + n);
        };
        auto append_u8  = [&](uint8_t v)  { out.push_back(v); };
        auto append_u32 = [&](uint32_t v) { append_raw(&v, sizeof(v)); };
        auto append_i32 = [&](int32_t v)  { append_raw(&v, sizeof(v)); };
        auto append_u64 = [&](uint64_t v) { append_raw(&v, sizeof(v)); };

        static constexpr char kMagic[8] = {'P','L','P','L','N','R','0','1'};
        static constexpr uint32_t kVersion = 1u;
        append_raw(kMagic, 8u);
        append_u32(kVersion);
        append_i32(static_cast<int32_t>(cfg_.n_layers));
        append_i32(static_cast<int32_t>(cfg_.slots));
        append_i32(static_cast<int32_t>(cfg_.max_pages));
        append_u8(step_active_ ? 1u : 0u);
        append_u64(current_step_);
        append_u64(step_epoch_);
        append_u64(total_loads_);
        for (int L = 0; L < cfg_.n_layers; ++L) {
            append_u64(layer_loads_[static_cast<std::size_t>(L)]);
        }
        append_u64(static_cast<uint64_t>(step_loads_.size()));
        for (uint64_t sl : step_loads_) {
            append_u64(sl);
        }
        for (int L = 0; L < cfg_.n_layers; ++L) {
            const LayerState& ls = layers_[static_cast<std::size_t>(L)];
            append_u64(ls.touch_seq);
            append_i32(static_cast<int32_t>(ls.empty_count));
            for (int s = 0; s < cfg_.slots; ++s) {
                const SlotInfo& info = ls.slots[static_cast<std::size_t>(s)];
                append_u64(info.last_touch);
                append_u64(info.touched_epoch);
                append_i32(static_cast<int32_t>(info.page));
                append_u8(info.pinned);
                append_u8(info.graduated);
            }
        }
        return true;
    }

    // Stage 7: Strict fail-closed binary deserialization with full
    // structural + invariant verification. Strong error guarantee (`*this` untouched on failure).
    // `min_max_pages`: optional floor to expand `cfg_.max_pages` (e.g. when loading a session
    // with a longer continuation probe than when saved; extra `page_to_slot` entries are `-1`).
    bool deserialize(
        const uint8_t* data,
        std::size_t len,
        std::size_t& consumed_out,
        std::string& err,
        int min_max_pages = 0) {
        consumed_out = 0u;
        if (data == nullptr && len > 0u) {
            err = "PoolPlanner::deserialize: null data pointer";
            return false;
        }
        std::size_t at = 0u;
        auto take = [&](void* dst, std::size_t n) -> bool {
            if (n > len - at) {
                err = "PoolPlanner::deserialize: truncated input at byte " + std::to_string(at);
                return false;
            }
            std::memcpy(dst, data + at, n);
            at += n;
            return true;
        };
        auto read_u8  = [&](uint8_t& v)  -> bool { return take(&v, sizeof(v)); };
        auto read_u32 = [&](uint32_t& v) -> bool { return take(&v, sizeof(v)); };
        auto read_i32 = [&](int32_t& v)  -> bool { return take(&v, sizeof(v)); };
        auto read_u64 = [&](uint64_t& v) -> bool { return take(&v, sizeof(v)); };

        char magic[8] = {};
        uint32_t ver = 0u;
        if (!take(magic, 8u) || !read_u32(ver)) {
            return false;
        }
        if (std::memcmp(magic, "PLPLNR01", 8u) != 0 || ver != 1u) {
            err = "PoolPlanner::deserialize: invalid magic or unsupported version=" + std::to_string(ver);
            return false;
        }

        int32_t n_layers = 0, slots = 0, saved_max_pages = 0;
        uint8_t step_active_b = 0u;
        uint64_t cur_step = 0ULL, step_ep = 0ULL, tot_loads = 0ULL;
        if (!read_i32(n_layers) || !read_i32(slots) || !read_i32(saved_max_pages) ||
            !read_u8(step_active_b) || !read_u64(cur_step) || !read_u64(step_ep) || !read_u64(tot_loads)) {
            return false;
        }
        if (n_layers <= 0 || slots <= 0 || saved_max_pages <= 0 ||
            n_layers > 4096 || slots > 1048576 || saved_max_pages > 16777216) {
            err = "PoolPlanner::deserialize: out-of-range geometry (n_layers=" + std::to_string(n_layers) +
                  ", slots=" + std::to_string(slots) + ", max_pages=" + std::to_string(saved_max_pages) + ")";
            return false;
        }
        if (step_active_b > 1u) {
            err = "PoolPlanner::deserialize: invalid step_active flag=" + std::to_string(step_active_b);
            return false;
        }
        const int eff_max_pages = (min_max_pages > saved_max_pages) ? min_max_pages : saved_max_pages;

        PoolPlanner tmp;
        Config c;
        c.n_layers = n_layers;
        c.slots = slots;
        c.max_pages = eff_max_pages;
        if (!tmp.init(c, err)) {
            return false;
        }
        tmp.step_active_ = (step_active_b != 0u);
        tmp.current_step_ = cur_step;
        tmp.step_epoch_ = step_ep;
        tmp.total_loads_ = tot_loads;

        for (int L = 0; L < n_layers; ++L) {
            uint64_t ll = 0ULL;
            if (!read_u64(ll)) return false;
            tmp.layer_loads_[static_cast<std::size_t>(L)] = ll;
        }

        uint64_t step_loads_n = 0ULL;
        if (!read_u64(step_loads_n)) return false;
        if (step_loads_n > (1ULL << 24)) {
            err = "PoolPlanner::deserialize: step_loads count too large: " + std::to_string(step_loads_n);
            return false;
        }
        if (tmp.step_active_ && step_loads_n == 0ULL) {
            err = "PoolPlanner::deserialize: step_active=1 with empty step_loads";
            return false;
        }
        tmp.step_loads_.resize(static_cast<std::size_t>(step_loads_n));
        for (uint64_t i = 0ULL; i < step_loads_n; ++i) {
            if (!read_u64(tmp.step_loads_[static_cast<std::size_t>(i)])) return false;
        }

        for (int L = 0; L < n_layers; ++L) {
            LayerState& ls = tmp.layers_[static_cast<std::size_t>(L)];
            int32_t emp = 0;
            if (!read_u64(ls.touch_seq) || !read_i32(emp)) return false;
            if (emp < 0 || emp > slots) {
                err = "PoolPlanner::deserialize: invalid empty_count=" + std::to_string(emp) +
                      " at layer=" + std::to_string(L);
                return false;
            }
            ls.empty_count = emp;
            ls.page_to_slot.assign(static_cast<std::size_t>(eff_max_pages), -1);
            for (int s = 0; s < slots; ++s) {
                SlotInfo info{};
                int32_t pg = -1;
                if (!read_u64(info.last_touch) || !read_u64(info.touched_epoch) ||
                    !read_i32(pg) || !read_u8(info.pinned) || !read_u8(info.graduated)) {
                    return false;
                }
                if (info.pinned > 1u || info.graduated > 1u) {
                    err = "PoolPlanner::deserialize: invalid pinned/graduated byte at layer=" +
                          std::to_string(L) + " slot=" + std::to_string(s);
                    return false;
                }
                if (pg != -1 && (pg < 0 || pg >= saved_max_pages)) {
                    err = "PoolPlanner::deserialize: page=" + std::to_string(pg) +
                          " out of range [0," + std::to_string(saved_max_pages) + ") at layer=" +
                          std::to_string(L) + " slot=" + std::to_string(s);
                    return false;
                }
                if (info.last_touch > ls.touch_seq) {
                    err = "PoolPlanner::deserialize: slot last_touch > touch_seq at layer=" +
                          std::to_string(L) + " slot=" + std::to_string(s);
                    return false;
                }
                if (info.touched_epoch > tmp.step_epoch_) {
                    err = "PoolPlanner::deserialize: slot touched_epoch > step_epoch at layer=" +
                          std::to_string(L) + " slot=" + std::to_string(s);
                    return false;
                }
                info.page = static_cast<int>(pg);
                ls.slots[static_cast<std::size_t>(s)] = info;
                if (pg != -1) {
                    int& mapped = ls.page_to_slot[static_cast<std::size_t>(pg)];
                    if (mapped != -1) {
                        err = "PoolPlanner::deserialize: duplicate resident page=" + std::to_string(pg) +
                              " in layer=" + std::to_string(L);
                        return false;
                    }
                    mapped = s;
                }
            }
        }

        if (!tmp.verify_invariants(err)) {
            err = "PoolPlanner::deserialize: invariant failure: " + err;
            return false;
        }
        *this = std::move(tmp);
        consumed_out = at;
        return true;
    }

    bool equals_exact(const PoolPlanner& o) const noexcept {
        if (initialized_ != o.initialized_ ||
            cfg_.n_layers != o.cfg_.n_layers ||
            cfg_.slots != o.cfg_.slots ||
            cfg_.max_pages != o.cfg_.max_pages ||
            step_active_ != o.step_active_ ||
            current_step_ != o.current_step_ ||
            step_epoch_ != o.step_epoch_ ||
            total_loads_ != o.total_loads_ ||
            layer_loads_ != o.layer_loads_ ||
            step_loads_ != o.step_loads_ ||
            layers_.size() != o.layers_.size()) {
            return false;
        }
        for (std::size_t L = 0u; L < layers_.size(); ++L) {
            const LayerState& a = layers_[L];
            const LayerState& b = o.layers_[L];
            if (a.touch_seq != b.touch_seq ||
                a.empty_count != b.empty_count ||
                a.page_to_slot != b.page_to_slot ||
                a.slots.size() != b.slots.size()) {
                return false;
            }
            for (std::size_t s = 0u; s < a.slots.size(); ++s) {
                const SlotInfo& sa = a.slots[s];
                const SlotInfo& sb = b.slots[s];
                if (sa.last_touch != sb.last_touch ||
                    sa.touched_epoch != sb.touched_epoch ||
                    sa.page != sb.page ||
                    sa.pinned != sb.pinned ||
                    sa.graduated != sb.graduated) {
                    return false;
                }
            }
        }
        return true;
    }

private:
    struct SlotInfo {
        uint64_t last_touch = 0ULL;    // 0 = never touched; monotonic per-layer sequence
        uint64_t touched_epoch = 0ULL; // step_epoch_ when last touched/inserted (0 = none)
        int page = -1;                 // -1 = empty
        uint8_t pinned = 0u;           // 1 = pinned (never evicted)
        uint8_t graduated = 0u;        // 1 = graduated or inserted post-init (0 = pre-graduated initial)
    };

    struct LayerState {
        std::vector<SlotInfo> slots;
        std::vector<int> page_to_slot;
        uint64_t touch_seq = 0ULL;
        int empty_count = 0;
    };

    struct UndoEntry {
        int layer = 0;
        int slot = -1;
        SlotInfo old_info;
        int new_page = -1;
        uint64_t old_touch_seq = 0ULL;
        uint64_t old_layer_loads = 0ULL;
    };

    int find_victim_(const LayerState& ls) const noexcept {
        const int F = cfg_.slots;
        if (ls.empty_count > 0) {
            for (int s = 0; s < F; ++s) {
                if (ls.slots[static_cast<std::size_t>(s)].page == -1) {
                    return s;
                }
            }
        }
        int best_s = -1;
        uint64_t best_touch = (std::numeric_limits<uint64_t>::max)();
        const uint64_t cur_ep = step_active_ ? step_epoch_ : 0ULL;
        for (int s = 0; s < F; ++s) {
            const SlotInfo& info = ls.slots[static_cast<std::size_t>(s)];
            if (info.pinned != 0u || info.graduated == 0u) {
                continue;
            }
            if (cur_ep != 0ULL && info.touched_epoch == cur_ep) {
                continue;
            }
            if (best_s == -1 || info.last_touch < best_touch) {
                best_s = s;
                best_touch = info.last_touch;
            }
        }
        return best_s;
    }

    bool insert_layer_core_(
        int layer,
        const int* pages,
        int n,
        bool pin,
        std::vector<Load>& out,
        std::vector<UndoEntry>& undo,
        std::string& err) {
        LayerState& ls = layers_[static_cast<std::size_t>(layer)];
        const uint64_t cur_ep = step_active_ ? step_epoch_ : 0ULL;

        // Process worst-to-best so pages[0] (best) becomes most-recently-used.
        for (int i = n - 1; i >= 0; --i) {
            const int p = pages[i];
            const std::size_t pu = static_cast<std::size_t>(p);
            const int existing = ls.page_to_slot[pu];
            if (existing != -1) {
                SlotInfo& info = ls.slots[static_cast<std::size_t>(existing)];
                undo.push_back(UndoEntry{
                    layer,
                    existing,
                    info,
                    p,
                    ls.touch_seq,
                    layer_loads_[static_cast<std::size_t>(layer)]
                });
                info.last_touch = ++ls.touch_seq;
                if (cur_ep != 0ULL) {
                    info.touched_epoch = cur_ep;
                }
                if (pin) {
                    info.pinned = 1u;
                }
                continue;
            }

            const int victim = find_victim_(ls);
            if (victim == -1) {
                err = "PoolPlanner: no evictable slot at layer " + std::to_string(layer) +
                      " for page " + std::to_string(p) +
                      " (all " + std::to_string(cfg_.slots) +
                      " slots are pinned, ungraduated, or touched in current step)";
                return false;
            }

            SlotInfo& info = ls.slots[static_cast<std::size_t>(victim)];
            const int evicted = info.page;
            undo.push_back(UndoEntry{
                layer,
                victim,
                info,
                p,
                ls.touch_seq,
                layer_loads_[static_cast<std::size_t>(layer)]
            });

            if (evicted != -1) {
                ls.page_to_slot[static_cast<std::size_t>(evicted)] = -1;
            } else {
                --ls.empty_count;
            }
            info.page = p;
            info.pinned = pin ? 1u : 0u;
            info.graduated = 1u;
            info.last_touch = ++ls.touch_seq;
            info.touched_epoch = cur_ep;
            ls.page_to_slot[pu] = victim;

            out.push_back(Load{layer, victim, p, evicted});
            ++layer_loads_[static_cast<std::size_t>(layer)];
            ++total_loads_;
            if (step_active_) {
                ++step_loads_.back();
            }
        }
        return true;
    }

    void rollback_(
        const std::vector<UndoEntry>& undo,
        std::vector<Load>& out,
        std::size_t saved_out,
        uint64_t saved_total,
        uint64_t saved_step) noexcept {
        for (std::size_t idx = undo.size(); idx > 0; --idx) {
            const UndoEntry& u = undo[idx - 1u];
            LayerState& ls = layers_[static_cast<std::size_t>(u.layer)];
            if (u.new_page != u.old_info.page) {
                ls.page_to_slot[static_cast<std::size_t>(u.new_page)] = -1;
                if (u.old_info.page != -1) {
                    ls.page_to_slot[static_cast<std::size_t>(u.old_info.page)] = u.slot;
                } else {
                    ++ls.empty_count;
                }
            }
            ls.slots[static_cast<std::size_t>(u.slot)] = u.old_info;
            ls.touch_seq = u.old_touch_seq;
            layer_loads_[static_cast<std::size_t>(u.layer)] = u.old_layer_loads;
        }
        out.resize(saved_out);
        total_loads_ = saved_total;
        if (step_active_ && !step_loads_.empty()) {
            step_loads_.back() = saved_step;
        }
    }

    Config cfg_{};
    bool initialized_ = false;
    std::vector<LayerState> layers_;
    bool step_active_ = false;
    uint64_t current_step_ = 0ULL;
    uint64_t step_epoch_ = 0ULL;
    uint64_t total_loads_ = 0ULL;
    std::vector<uint64_t> layer_loads_;
    std::vector<uint64_t> step_loads_;
};

}  // namespace pool
