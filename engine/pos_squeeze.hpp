#pragma once

// Mini-engine e8: Position Squeeze (`pos_squeeze.hpp`)
//
//
// Core invariants:
//   - Always rotates K from the UNROTATED shelf original (NEVER re-rotates an already rotated K).
//   - `delta == 0`: returns shelf K pointer directly without re-quantizing (0-bit identical to e9c).
//   - Recent-window & ungraduated pages NEVER rotate (`delta` MUST be 0; fail-closed if non-zero).
//   - Cell `pos` tags, attention masks, and V tensors are NEVER modified.
//   - Session save (`--session-save`) always writes delta=0 K into `cells.bin` and restores `Pq`
//     even on error paths; `--session-load` / `--session-reload-inplace` restore delta=0, pass all
//     existing e7/e9c checks, then `refresh(Pq)` + index/turn rebuild.
//   - Batched GPU copy (`GpuBatchWriter`): `refresh` writes K only via `put()` when active and
//     ALWAYS calls `flush()` before returning (both normal and error paths).

#include <ggml.h>
#include <ggml-backend.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "k_rotate.hpp"
#include "kv_page_mover.hpp"
#include "pool_shelf.hpp"

namespace x15_mini {

constexpr int64_t kPosSqueezeStep          = 1024LL;
constexpr int64_t kPosSqueezeDefaultT1     = 131072LL;
constexpr int64_t kPosSqueezeDefaultT2     = 245760LL;
constexpr int64_t kPosSqueezeMaxT2         = 262144LL - 4096LL;  // 258048
constexpr int     kPosSqueezeMaxWorkers    = 8;
constexpr size_t  kPosSqueezeParallelMin   = 8u;

// Telemetry snapshot for `mini.json` top-level `pos_squeeze` object.
// Emitted ONLY when position squeeze is enabled (`dmax > t2`).
struct PosSqueezeStats {
    int64_t  t1                     = kPosSqueezeDefaultT1;
    int64_t  t2                     = kPosSqueezeDefaultT2;
    int64_t  dmax                   = 0LL;
    double   s                      = 1.0;
    uint64_t refreshes              = 0ull;
    uint64_t slots_rewritten        = 0ull;
    uint64_t k_bytes_written        = 0ull;
    double   rotate_seconds         = 0.0;
    double   write_seconds          = 0.0;
    uint64_t index_rebuilds         = 0ull;
    uint64_t index_pages_replaced   = 0ull;
    double   index_seconds          = 0.0;
    uint64_t turned_query_pages     = 0ull;
    double   save_unsqueeze_seconds = 0.0;
};

// Note: lifts R1's prohibition on combining `--pos-squeeze-*` with `--session-*`.
inline bool validate_e8_cli_args(
    const std::string & fetch_mode,
    int64_t dmax,
    bool has_dmax,
    int64_t t1,
    bool has_t1,
    int64_t t2,
    bool has_t2,
    uint32_t window_pages,
    uint32_t chunk_tokens,
    uint64_t prefix_tokens,
    uint64_t effective_probe_end,
    uint64_t max_ask_total_tokens,
    bool ask_has_pos_gap_gt0,
    bool ask_has_squeeze_col,
    std::string & err
) {
    err.clear();
    if (fetch_mode != "pool") {
        if (has_dmax || has_t1 || has_t2 || dmax != 0LL) {
            err = "--pos-squeeze-* flags require --fetch pool";
            return false;
        }
        if (ask_has_squeeze_col) {
            err = "--ask-file column 11 (pos_squeeze) requires --fetch pool and active position squeeze";
            return false;
        }
        return true;
    }
    if (dmax < 0LL || (dmax % kPosSqueezeStep) != 0LL) {
        err = "--pos-squeeze-max must be a non-negative multiple of 1024 (got " +
              std::to_string(dmax) + ")";
        return false;
    }
    if (t1 < 0LL || (t1 % kPosSqueezeStep) != 0LL) {
        err = "--pos-squeeze-t1 must be a non-negative multiple of 1024 (got " +
              std::to_string(t1) + ")";
        return false;
    }
    if (t2 < 0LL || (t2 % kPosSqueezeStep) != 0LL) {
        err = "--pos-squeeze-t2 must be a non-negative multiple of 1024 (got " +
              std::to_string(t2) + ")";
        return false;
    }

    if (dmax > 0LL) {
        const int64_t min_t1 =
            static_cast<int64_t>(window_pages) * 64LL +
            static_cast<int64_t>(chunk_tokens) +
            kPosSqueezeStep;
        if (t1 < min_t1) {
            err = "--pos-squeeze-t1 (" + std::to_string(t1) +
                  ") must be >= window_pages*64 + chunk + 1024 (" + std::to_string(min_t1) + ")";
            return false;
        }
        if (t2 <= t1) {
            err = "--pos-squeeze-t2 (" + std::to_string(t2) +
                  ") must be > --pos-squeeze-t1 (" + std::to_string(t1) + ")";
            return false;
        }
        if (t2 > kPosSqueezeMaxT2) {
            err = "--pos-squeeze-t2 (" + std::to_string(t2) +
                  ") must be <= " + std::to_string(kPosSqueezeMaxT2) + " (262144 - 4096)";
            return false;
        }
        const uint64_t doc_len = (prefix_tokens >= effective_probe_end) ? prefix_tokens : effective_probe_end;
        if (max_ask_total_tokens > (std::numeric_limits<uint64_t>::max)() - doc_len) {
            err = "--pos-squeeze-max lower bound overflow";
            return false;
        }
        const uint64_t min_dmax = doc_len + max_ask_total_tokens;
        if (static_cast<uint64_t>(dmax) < min_dmax) {
            err = "--pos-squeeze-max (" + std::to_string(dmax) +
                  ") must be >= max(prefix, probe_end) + max_ask_len (" + std::to_string(min_dmax) + ")";
            return false;
        }
        if (ask_has_pos_gap_gt0) {
            err = "--pos-squeeze-max > 0 cannot be combined with --ask-file pos_gap > 0";
            return false;
        }
    }

    const bool feature_active = (dmax > t2);
    if (ask_has_squeeze_col && !feature_active) {
        err = "--ask-file column 11 (pos_squeeze) is forbidden when position squeeze is inactive (Dmax <= T2)";
        return false;
    }
    return true;
}

// Small persistent worker pool (<= 8 threads, mutex + cv + single 64-bit `(gen << 32) | idx` ticket).
// Guarantees:
//   - `< 8` items run directly on caller thread with zero wake overhead.
//   - Every worker exits the generation's claim loop and reports completion before `parallel_for`
//     returns, so no late worker from generation `g` can ever touch generation `g + 1` or a dead lambda.
//   - Calls to `parallel_for` must be serialized by a single caller thread.
class SmallWorkerPool {
public:
    SmallWorkerPool() = default;
    ~SmallWorkerPool() { shutdown(); }

    SmallWorkerPool(const SmallWorkerPool &) = delete;
    SmallWorkerPool & operator=(const SmallWorkerPool &) = delete;

    void init(int requested_threads) {
        shutdown();
        const int n = (std::min)(kPosSqueezeMaxWorkers, (std::max)(1, requested_threads));
        if (n <= 1) {
            return;  // 1 thread => execute synchronously on caller thread
        }
        stopping_ = false;
        job_gen_ = 0ull;
        finished_workers_ = 0u;
        cur_fn_ = nullptr;
        cur_ctx_ = nullptr;
        cur_count_ = 0u;
        ticket_.store(0ull, std::memory_order_relaxed);
        workers_.reserve(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            workers_.emplace_back(&SmallWorkerPool::worker_loop, this);
        }
    }

    void shutdown() noexcept {
        if (workers_.empty()) {
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stopping_ = true;
        }
        cv_work_.notify_all();
        for (auto & th : workers_) {
            if (th.joinable()) {
                th.join();
            }
        }
        workers_.clear();
        stopping_ = false;
        cur_fn_ = nullptr;
        cur_ctx_ = nullptr;
        cur_count_ = 0u;
    }

    size_t thread_count() const noexcept {
        return workers_.empty() ? 1u : workers_.size();
    }

    template <typename Fn>
    void parallel_for(size_t count, Fn && fn) {
        if (count == 0u) {
            return;
        }
        if (count < kPosSqueezeParallelMin || workers_.empty()) {
            for (size_t i = 0u; i < count; ++i) {
                fn(i);
            }
            return;
        }
        using FnT = typename std::remove_reference<Fn>::type;
        auto trampoline = [](void * ctx, size_t idx) noexcept {
            (*static_cast<FnT *>(ctx))(idx);
        };
        {
            std::lock_guard<std::mutex> lk(mtx_);
            cur_fn_ = trampoline;
            cur_ctx_ = static_cast<void *>(&fn);
            cur_count_ = count;
            ++job_gen_;
            finished_workers_ = 0u;
            ticket_.store(job_gen_ << 32, std::memory_order_release);
        }
        cv_work_.notify_all();
        {
            std::unique_lock<std::mutex> lk(mtx_);
            cv_done_.wait(lk, [&]() { return finished_workers_ == workers_.size(); });
            cur_fn_ = nullptr;
            cur_ctx_ = nullptr;
            cur_count_ = 0u;
        }
    }

private:
    using TrampolineFn = void (*)(void *, size_t) noexcept;

    void worker_loop() noexcept {
        uint64_t seen_gen = 0ull;
        for (;;) {
            uint64_t my_gen = 0ull;
            size_t my_count = 0u;
            TrampolineFn my_fn = nullptr;
            void * my_ctx = nullptr;
            {
                std::unique_lock<std::mutex> lk(mtx_);
                cv_work_.wait(lk, [&]() { return job_gen_ != seen_gen || stopping_; });
                if (stopping_) {
                    return;
                }
                my_gen = job_gen_;
                my_count = cur_count_;
                my_fn = cur_fn_;
                my_ctx = cur_ctx_;
            }
            seen_gen = my_gen;

            for (;;) {
                const uint64_t tk = ticket_.fetch_add(1ull, std::memory_order_acq_rel);
                const uint64_t tk_gen = tk >> 32;
                const size_t idx = static_cast<size_t>(tk & 0xFFFFFFFFull);
                if (tk_gen != my_gen || idx >= my_count) {
                    break;
                }
                my_fn(my_ctx, idx);
            }

            {
                std::lock_guard<std::mutex> lk(mtx_);
                ++finished_workers_;
                if (finished_workers_ == workers_.size()) {
                    cv_done_.notify_one();
                }
            }
        }
    }

    std::vector<std::thread> workers_;
    std::mutex mtx_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    bool stopping_ = false;
    uint64_t job_gen_ = 0ull;
    size_t finished_workers_ = 0u;
    TrampolineFn cur_fn_ = nullptr;
    void * cur_ctx_ = nullptr;
    size_t cur_count_ = 0u;
    std::atomic<uint64_t> ticket_{0ull};
};

// Core position-squeeze runtime state.
struct PosSqueeze {
    x15_krot::Squeeze squeeze{};
    bool     enabled            = false;  // true iff `squeeze.on()` (`dmax > t2`)
    bool     active             = false;  // current on/off switch (toggled for col-11=0 or save)
    int64_t  cur_pq             = 0LL;    // current quantized position `(P / 1024) * 1024`

    uint32_t n_layers           = 0u;
    uint32_t pool_pages         = 0u;
    uint32_t max_pages          = 0u;
    uint32_t n_head_kv          = 0u;
    uint32_t head_dim_k         = 0u;
    uint32_t page_tokens        = 64u;
    uint32_t k_row_bytes        = 0u;
    size_t   k_page_bytes       = 0u;
    bool     track_kmean        = false;

    // Set before the first K write of a refresh and cleared only after every page has reached the GPU and the
    // records are updated. While it is set the GPU copy of K is unknown, so every later use refuses.
    bool     poisoned           = false;

    // `[n_layers * pool_pages]`: applied delta currently residing in GPU K slot `(L, s)`.
    // Empty and ungraduated slots are strictly 0.
    std::vector<int64_t> applied_delta;

    // Optional unrotated mean K `[max_pages][n_layers][n_head_kv][head_dim_k]` (only when `enabled && track_kmean`).
    std::vector<float>   raw_kmean;
    std::vector<uint8_t> has_raw_kmean;
    std::vector<int64_t> index_page_deltas;  // `[max_pages]`: delta currently stored in FastPageSearch
    uint32_t             indexed_pages_count = 0u;
    int64_t              index_synced_pq     = -1LL;
    bool                 index_synced_active = false;
    uint32_t             index_synced_pages  = 0u;

    // Stage-2 reverse-turn table (`-delta`) per page, updated only when delta changes.
    // Pre-sized once to `max_pages` in `init()` and NEVER reallocated, so worker threads can read
    // `page_turn_deltas[p]` and `&page_neg_turns[p]` lock-free during `submit..wait`.
    std::vector<int64_t>         page_turn_deltas;
    std::vector<x15_krot::Turn>  page_neg_turns;

    // Telemetry counters & timers
    uint64_t refreshes              = 0ull;
    uint64_t slots_rewritten        = 0ull;
    uint64_t k_bytes_written        = 0ull;
    double   rotate_seconds         = 0.0;
    double   write_seconds          = 0.0;
    uint64_t index_rebuilds         = 0ull;
    uint64_t index_pages_replaced   = 0ull;
    double   index_seconds          = 0.0;
    std::atomic<uint64_t> turned_query_pages{0ull};
    double   save_unsqueeze_seconds = 0.0;

    SmallWorkerPool workers;

    PosSqueeze() = default;
    ~PosSqueeze() { shutdown(); }

    PosSqueeze(const PosSqueeze &) = delete;
    PosSqueeze & operator=(const PosSqueeze &) = delete;

    void shutdown() noexcept {
        workers.shutdown();
    }

    static int64_t quantize_pos(int64_t pos) noexcept {
        if (pos <= 0LL) return 0LL;
        return (pos / kPosSqueezeStep) * kPosSqueezeStep;
    }

    bool init(
        int64_t t1_in,
        int64_t t2_in,
        int64_t dmax_in,
        uint32_t n_layers_in,
        uint32_t pool_pages_in,
        uint32_t max_pages_in,
        uint32_t n_head_kv_in,
        uint32_t head_dim_k_in,
        uint32_t page_tokens_in,
        uint32_t k_row_bytes_in,
        bool track_kmean_in,
        int max_threads,
        std::string & err
    ) {
        err.clear();
        shutdown();

        squeeze.t1   = t1_in;
        squeeze.t2   = t2_in;
        squeeze.dmax = dmax_in;
        enabled      = squeeze.on();
        active       = enabled;
        cur_pq       = 0LL;
        poisoned     = false;

        n_layers     = n_layers_in;
        pool_pages   = pool_pages_in;
        max_pages    = max_pages_in;
        n_head_kv    = n_head_kv_in;
        head_dim_k   = head_dim_k_in;
        page_tokens  = page_tokens_in;
        k_row_bytes  = k_row_bytes_in;
        k_page_bytes = static_cast<size_t>(page_tokens_in) * static_cast<size_t>(k_row_bytes_in);
        track_kmean  = track_kmean_in && enabled;

        applied_delta.clear();
        raw_kmean.clear();
        has_raw_kmean.clear();
        index_page_deltas.clear();
        indexed_pages_count = 0u;
        index_synced_pq     = -1LL;
        index_synced_active = false;
        index_synced_pages  = 0u;
        page_turn_deltas.clear();
        page_neg_turns.clear();

        refreshes              = 0ull;
        slots_rewritten        = 0ull;
        k_bytes_written        = 0ull;
        rotate_seconds         = 0.0;
        write_seconds          = 0.0;
        index_rebuilds         = 0ull;
        index_pages_replaced   = 0ull;
        index_seconds          = 0.0;
        turned_query_pages.store(0ull, std::memory_order_relaxed);
        save_unsqueeze_seconds = 0.0;

        if (!enabled) {
            return true;
        }

        if (n_layers == 0u || pool_pages == 0u || max_pages == 0u) {
            err = "PosSqueeze::init: n_layers, pool_pages, and max_pages must be > 0";
            enabled = false;
            active = false;
            return false;
        }
        if (page_tokens != 64u ||
            n_head_kv != static_cast<uint32_t>(x15_krot::kHeads) ||
            head_dim_k != static_cast<uint32_t>(x15_krot::kDim) ||
            k_row_bytes != static_cast<uint32_t>(x15_krot::kRowBytes)) {
            err = "PosSqueeze::init: k_rotate.hpp requires page_tokens=64, n_head_kv=4, head_dim_k=256, k_row_bytes=576 "
                  "(got page_tokens=" + std::to_string(page_tokens) +
                  ", n_head_kv=" + std::to_string(n_head_kv) +
                  ", head_dim_k=" + std::to_string(head_dim_k) +
                  ", k_row_bytes=" + std::to_string(k_row_bytes) + ")";
            enabled = false;
            active = false;
            return false;
        }
        if (squeeze.t1 < 0LL || squeeze.t2 <= squeeze.t1 || squeeze.dmax <= squeeze.t2) {
            err = "PosSqueeze::init: invalid (t1, t2, dmax)";
            enabled = false;
            active = false;
            return false;
        }

        const size_t total_slots = static_cast<size_t>(n_layers) * static_cast<size_t>(pool_pages);
        applied_delta.assign(total_slots, 0LL);

        if (track_kmean) {
            const size_t per_page_floats =
                static_cast<size_t>(n_layers) * static_cast<size_t>(n_head_kv) * static_cast<size_t>(head_dim_k);
            if (static_cast<size_t>(max_pages) > (std::numeric_limits<size_t>::max)() / per_page_floats) {
                err = "PosSqueeze::init: raw_kmean size overflow";
                enabled = false;
                active = false;
                return false;
            }
            raw_kmean.assign(static_cast<size_t>(max_pages) * per_page_floats, 0.0f);
            has_raw_kmean.assign(static_cast<size_t>(max_pages), static_cast<uint8_t>(0));
            index_page_deltas.assign(static_cast<size_t>(max_pages), 0LL);
            page_turn_deltas.assign(static_cast<size_t>(max_pages), 0LL);
            page_neg_turns.assign(static_cast<size_t>(max_pages), x15_krot::Turn(0LL));
        }

        workers.init(max_threads);
        return true;
    }

    PosSqueezeStats snapshot_stats() const noexcept {
        PosSqueezeStats st;
        st.t1                     = squeeze.t1;
        st.t2                     = squeeze.t2;
        st.dmax                   = squeeze.dmax;
        st.s                      = squeeze.s();
        st.refreshes              = refreshes;
        st.slots_rewritten        = slots_rewritten;
        st.k_bytes_written        = k_bytes_written;
        st.rotate_seconds         = rotate_seconds;
        st.write_seconds          = write_seconds;
        st.index_rebuilds         = index_rebuilds;
        st.index_pages_replaced   = index_pages_replaced;
        st.index_seconds          = index_seconds;
        st.turned_query_pages     = turned_query_pages.load(std::memory_order_relaxed);
        st.save_unsqueeze_seconds = save_unsqueeze_seconds;
        return st;
    }

    static const char * poisoned_message() noexcept {
        return "POS_SQUEEZE_POISONED: an earlier refresh or index update failed, so the GPU copy of K is unknown";
    }

    bool compute_delta_checked(
        int64_t pq,
        bool is_active,
        uint32_t page_id,
        int64_t & delta_out,
        std::string & err
    ) const {
        delta_out = 0LL;
        if (!enabled) {
            return true;
        }
        if (poisoned) {
            err = poisoned_message();
            return false;
        }
        if (pq < 0LL || (pq % kPosSqueezeStep) != 0LL) {
            err = "POS_SQUEEZE_INVALID_PQ: pq=" + std::to_string(pq) +
                  " must be a non-negative multiple of 1024";
            return false;
        }
        if (pq > squeeze.dmax) {
            err = "POS_SQUEEZE_PQ_EXCEEDS_DMAX: pq=" + std::to_string(pq) +
                  " > dmax=" + std::to_string(squeeze.dmax);
            return false;
        }
        if (!is_active) {
            delta_out = 0LL;
            return true;
        }
        const int64_t page_start = static_cast<int64_t>(page_id) * static_cast<int64_t>(page_tokens);
        delta_out = squeeze.delta(pq, page_start);
        return true;
    }

    bool compute_current_delta_checked(
        uint32_t page_id,
        int64_t & delta_out,
        std::string & err
    ) const {
        return compute_delta_checked(cur_pq, active, page_id, delta_out, err);
    }

    // Produce K pointer for writing `(layer, slot, page_id)` at `(pq, is_active)`.
    // Returns `shelf_k` directly when `delta == 0`; otherwise rotates into `scratch` and returns `scratch.data()`.
    // Caller records `record_applied_delta(layer, slot, delta_out)` ONLY after the GPU write succeeds.
    const uint8_t * k_for_write_at(
        int64_t pq,
        bool is_active,
        uint32_t /*layer*/,
        uint32_t /*slot*/,
        uint32_t page_id,
        const uint8_t * shelf_k,
        std::vector<uint8_t> & scratch,
        int64_t & delta_out,
        std::string & err
    ) {
        delta_out = 0LL;
        if (!shelf_k) {
            err = "PosSqueeze::k_for_write: null shelf_k pointer";
            return nullptr;
        }
        if (!enabled) {
            return shelf_k;
        }
        if (!compute_delta_checked(pq, is_active, page_id, delta_out, err)) {
            return nullptr;
        }
        if (delta_out == 0LL) {
            return shelf_k;
        }
        scratch.resize(k_page_bytes);
        const x15_krot::Turn tr(delta_out);
        x15_krot::rotate_rows(shelf_k, scratch.data(), static_cast<size_t>(page_tokens), tr);
        return scratch.data();
    }

    const uint8_t * k_for_write(
        uint32_t layer,
        uint32_t slot,
        uint32_t page_id,
        const uint8_t * shelf_k,
        std::vector<uint8_t> & scratch,
        int64_t & delta_out,
        std::string & err
    ) {
        return k_for_write_at(cur_pq, active, layer, slot, page_id, shelf_k, scratch, delta_out, err);
    }

    // Rotate shelf K by an explicit `delta` (used by spot-check verification).
    // Returns `shelf_k` directly when `delta == 0`.
    const uint8_t * rotate_k_for_expected(
        const uint8_t * shelf_k,
        int64_t delta,
        std::vector<uint8_t> & scratch
    ) const {
        if (!enabled || delta == 0LL || !shelf_k) {
            return shelf_k;
        }
        scratch.resize(k_page_bytes);
        const x15_krot::Turn tr(delta);
        x15_krot::rotate_rows(shelf_k, scratch.data(), static_cast<size_t>(page_tokens), tr);
        return scratch.data();
    }

    int64_t get_applied_delta(uint32_t layer, uint32_t slot) const noexcept {
        if (!enabled || layer >= n_layers || slot >= pool_pages) {
            return 0LL;
        }
        return applied_delta[static_cast<size_t>(layer) * static_cast<size_t>(pool_pages) + static_cast<size_t>(slot)];
    }

    void record_applied_delta(uint32_t layer, uint32_t slot, int64_t delta) noexcept {
        if (!enabled || layer >= n_layers || slot >= pool_pages) {
            return;
        }
        applied_delta[static_cast<size_t>(layer) * static_cast<size_t>(pool_pages) + static_cast<size_t>(slot)] = delta;
    }

    void clear_all_applied_deltas() noexcept {
        std::fill(applied_delta.begin(), applied_delta.end(), 0LL);
    }

    // Slots that go back to empty hold no page, so their recorded delta goes back to 0.
    void clear_empty_slot_deltas(const std::vector<int32_t> & residency) noexcept {
        const size_t n = (std::min)(applied_delta.size(), residency.size());
        for (size_t i = 0u; i < n; ++i) {
            if (residency[i] < 0) {
                applied_delta[i] = 0LL;
            }
        }
    }

    // Reset FastPageSearch tracking (called before `restore_session_into_ctx` re-adds all unrotated kmean pages).
    void reset_index_tracking() noexcept {
        std::fill(has_raw_kmean.begin(), has_raw_kmean.end(), static_cast<uint8_t>(0));
        std::fill(index_page_deltas.begin(), index_page_deltas.end(), 0LL);
        std::fill(page_turn_deltas.begin(), page_turn_deltas.end(), 0LL);
        indexed_pages_count = 0u;
        index_synced_pq     = -1LL;
        index_synced_active = false;
        index_synced_pages  = 0u;
    }

    // Store unrotated all-layer k_mean for `page_id` (`float[n_layers * n_head_kv * head_dim_k]`).
    bool store_raw_kmean(
        uint32_t page_id,
        const float * all_layers_kmean,
        size_t num_floats,
        std::string & err
    ) {
        if (!enabled || !track_kmean) {
            return true;
        }
        const size_t per_page_floats =
            static_cast<size_t>(n_layers) * static_cast<size_t>(n_head_kv) * static_cast<size_t>(head_dim_k);
        if (page_id >= max_pages || !all_layers_kmean || num_floats != per_page_floats) {
            err = "PosSqueeze::store_raw_kmean: page_id or float count out of range (page=" +
                  std::to_string(page_id) + ")";
            return false;
        }
        std::memcpy(
            raw_kmean.data() + static_cast<size_t>(page_id) * per_page_floats,
            all_layers_kmean,
            per_page_floats * sizeof(float));
        has_raw_kmean[page_id] = 1u;
        index_page_deltas[page_id] = 0LL;
        if (page_id + 1u > indexed_pages_count) {
            indexed_pages_count = page_id + 1u;
        }
        return true;
    }

    void record_index_page_delta(uint32_t page_id, int64_t delta) noexcept {
        if (!enabled || !track_kmean || page_id >= index_page_deltas.size()) {
            return;
        }
        index_page_deltas[page_id] = delta;
        if (page_id + 1u > indexed_pages_count) {
            indexed_pages_count = page_id + 1u;
        }
        // Invalidate sync cache so next attention search ensures `page_neg_turns` matches `cur_pq/active`.
        index_synced_pq = -1LL;
    }

    const float * raw_kmean_layer_ptr(uint32_t page_id, uint32_t layer) const noexcept {
        const size_t layer_floats = static_cast<size_t>(n_head_kv) * static_cast<size_t>(head_dim_k);
        const size_t page_floats = static_cast<size_t>(n_layers) * layer_floats;
        return raw_kmean.data() + static_cast<size_t>(page_id) * page_floats +
               static_cast<size_t>(layer) * layer_floats;
    }

    // Core `refresh` implementation with injected GPU/sync/dirty callbacks so `--self-test`
    // can exhaustively verify it against fake GPU arrays AND real CPU ggml tensors without a model!
    //
    // Guarantees:
    //   - Fails closed if `new_pq > dmax` or if any ungraduated resident page has `delta != 0`.
    //   - Rewrites ONLY graduated resident slots whose `new_delta != applied_delta[L, s]` from shelf K.
    //   - Rotates all RAM-resident items with `new_delta != 0` in parallel before calling `sync_fn()`.
    //   - Calls `sync_fn()` once before the first GPU write (and 0 times if 0 slots need rewriting).
    //   - Updates `applied_delta[flat_idx]` and calls `mark_dirty_fn(flat_idx)` only after ALL writes and the
    //     flush succeeded. A failure on the way leaves the records untouched and sets `poisoned`.
    //   - When `flush_fn` is provided (e.g. `GpuBatchWriter::flush`), ALWAYS invokes it before
    //     returning on BOTH normal and error paths!
    template <typename SyncFn, typename WriteKFn, typename FlushFn, typename MarkDirtyFn, typename NowSecFn>
    bool refresh_impl(
        int64_t new_pq,
        bool new_active,
        const PoolShelf & shelf,
        const std::vector<int32_t> & residency,
        const std::vector<uint8_t> & is_graduated,
        SyncFn && sync_fn,
        WriteKFn && write_k_fn,
        FlushFn && flush_fn,
        MarkDirtyFn && mark_dirty_fn,
        NowSecFn && now_sec_fn,
        std::string & err
    ) {
        err.clear();
        if (!enabled) {
            return true;
        }
        if (poisoned) {
            err = poisoned_message();
            return false;
        }
        if (new_pq < 0LL || (new_pq % kPosSqueezeStep) != 0LL) {
            err = "PosSqueeze::refresh: invalid pq=" + std::to_string(new_pq);
            return false;
        }
        if (new_pq > squeeze.dmax) {
            err = "POS_SQUEEZE_PQ_EXCEEDS_DMAX: refresh pq=" + std::to_string(new_pq) +
                  " > dmax=" + std::to_string(squeeze.dmax);
            return false;
        }
        const size_t total_slots = static_cast<size_t>(n_layers) * static_cast<size_t>(pool_pages);
        if (residency.size() != total_slots || applied_delta.size() != total_slots) {
            err = "PosSqueeze::refresh: residency/applied_delta size mismatch";
            return false;
        }

        struct RefreshItem {
            uint32_t layer = 0u;
            uint32_t slot = 0u;
            uint32_t page_id = 0u;
            size_t flat_idx = 0u;
            int64_t new_delta = 0LL;
            const uint8_t * ram_k_ptr = nullptr;
            size_t rot_buf_idx = static_cast<size_t>(-1);
            size_t turn_idx = static_cast<size_t>(-1);
            bool delivered = false;
        };

        std::vector<RefreshItem> ram_items;
        std::vector<RefreshItem> ssd_items;
        std::vector<x15_krot::Turn> unique_turns;
        std::unordered_map<int64_t, size_t> delta_to_turn;

        auto get_turn_idx = [&](int64_t d) -> size_t {
            const auto it = delta_to_turn.find(d);
            if (it != delta_to_turn.end()) {
                return it->second;
            }
            const size_t idx = unique_turns.size();
            unique_turns.emplace_back(d);
            delta_to_turn.emplace(d, idx);
            return idx;
        };

        size_t ram_rot_count = 0u;
        for (uint32_t L = 0u; L < n_layers; ++L) {
            for (uint32_t s = 0u; s < pool_pages; ++s) {
                const size_t flat_idx =
                    static_cast<size_t>(L) * static_cast<size_t>(pool_pages) + static_cast<size_t>(s);
                const int32_t rp = residency[flat_idx];
                if (rp < 0) {
                    if (applied_delta[flat_idx] != 0LL) {
                        err = "PosSqueeze::refresh: empty slot has non-zero applied_delta at layer=" +
                              std::to_string(L) + " slot=" + std::to_string(s);
                        return false;
                    }
                    continue;
                }
                const uint32_t pu = static_cast<uint32_t>(rp);
                int64_t nd = 0LL;
                if (!compute_delta_checked(new_pq, new_active, pu, nd, err)) {
                    return false;
                }
                const bool grad = (pu < is_graduated.size() && is_graduated[pu] != 0u);
                if (!grad) {
                    if (nd != 0LL || applied_delta[flat_idx] != 0LL) {
                        err = "POS_SQUEEZE_UNGRADUATED_ROTATE_FORBIDDEN: ungraduated page=" +
                              std::to_string(pu) + " has non-zero delta=" + std::to_string(nd) +
                              " (applied=" + std::to_string(applied_delta[flat_idx]) +
                              ") at pq=" + std::to_string(new_pq);
                        return false;
                    }
                    continue;
                }
                if (nd == applied_delta[flat_idx]) {
                    continue;
                }
                if (!shelf.has_page(pu)) {
                    err = "PosSqueeze::refresh: graduated resident page=" + std::to_string(pu) +
                          " missing from shelf at layer=" + std::to_string(L) +
                          " slot=" + std::to_string(s);
                    return false;
                }
                RefreshItem it;
                it.layer = L;
                it.slot = s;
                it.page_id = pu;
                it.flat_idx = flat_idx;
                it.new_delta = nd;
                if (nd != 0LL) {
                    it.turn_idx = get_turn_idx(nd);
                }
                const uint8_t * pb = shelf.page_ptr(pu);
                if (pb != nullptr) {
                    it.ram_k_ptr = pb + shelf.layer_k_offset_in_page(L);
                    if (nd != 0LL) {
                        it.rot_buf_idx = ram_rot_count++;
                    }
                    ram_items.push_back(it);
                } else {
                    ssd_items.push_back(it);
                }
            }
        }

        const size_t total_rewrite = ram_items.size() + ssd_items.size();
        if (total_rewrite == 0u) {
            cur_pq = new_pq;
            active = new_active;
            return true;
        }

        // Parallel K rotation for all RAM-resident items with `new_delta != 0`
        std::vector<uint8_t> ram_rot_buf;
        if (ram_rot_count > 0u) {
            std::vector<size_t> rot_item_indices;
            rot_item_indices.reserve(ram_rot_count);
            for (size_t i = 0u; i < ram_items.size(); ++i) {
                if (ram_items[i].rot_buf_idx != static_cast<size_t>(-1)) {
                    rot_item_indices.push_back(i);
                }
            }
            ram_rot_buf.resize(ram_rot_count * k_page_bytes);
            const double t_rot0 = now_sec_fn();
            workers.parallel_for(rot_item_indices.size(), [&](size_t wi) {
                const RefreshItem & item = ram_items[rot_item_indices[wi]];
                uint8_t * dst = ram_rot_buf.data() + item.rot_buf_idx * k_page_bytes;
                x15_krot::rotate_rows(
                    item.ram_k_ptr, dst, static_cast<size_t>(page_tokens), unique_turns[item.turn_idx]);
            });
            rotate_seconds += (std::max)(0.0, now_sec_fn() - t_rot0);
        }

        // Records to commit once everything has reached the GPU (reserved up front: no allocation while writing)
        std::vector<std::pair<size_t, int64_t>> written;
        written.reserve(total_rewrite);

        // Synchronize GPU compute before overwriting KV pool slots
        sync_fn();
        poisoned = true;  // cleared only after the commit below

        // Ensure `flush_fn` ALWAYS runs before leaving even if a write or exception aborts mid-way
        struct RefreshFlushGuard {
            FlushFn & fl;
            bool flushed = false;
            ~RefreshFlushGuard() {
                if (!flushed) {
                    std::string ignored;
                    (void)fl(ignored);
                }
            }
        } flush_guard{flush_fn, false};

        bool write_ok = true;
        std::string write_err;
        double local_write_s = 0.0;

        // 1. Write all RAM-resident K pages (K only; V untouched)
        if (!ram_items.empty()) {
            const double t_w0 = now_sec_fn();
            for (const RefreshItem & item : ram_items) {
                const uint8_t * src_k = (item.rot_buf_idx != static_cast<size_t>(-1))
                    ? (ram_rot_buf.data() + item.rot_buf_idx * k_page_bytes)
                    : item.ram_k_ptr;
                if (!write_k_fn(item.layer, item.slot, src_k, k_page_bytes, write_err)) {
                    write_ok = false;
                    break;
                }
                written.emplace_back(item.flat_idx, item.new_delta);
            }
            local_write_s += (std::max)(0.0, now_sec_fn() - t_w0);
        }

        // 2. Fetch, rotate (if `new_delta != 0`), and write any SSD-tiered K pages
        if (write_ok && !ssd_items.empty()) {
            std::vector<FetchReq> reqs;
            reqs.reserve(ssd_items.size());
            for (size_t i = 0u; i < ssd_items.size(); ++i) {
                reqs.push_back(FetchReq{ssd_items[i].layer, ssd_items[i].page_id, static_cast<uint64_t>(i)});
            }
            std::vector<uint8_t> ssd_rot_scratch;
            size_t delivered = 0u;
            std::string sink_err;
            const bool f_ok = shelf.fetch_uncounted(
                reqs.data(),
                static_cast<int>(reqs.size()),
                [&](uint64_t tag, const uint8_t * k_ptr, const uint8_t * /*v_ptr*/) -> bool {
                    if (tag >= ssd_items.size()) {
                        sink_err = "PosSqueeze::refresh: out-of-range SSD fetch tag";
                        return false;
                    }
                    RefreshItem & item = ssd_items[static_cast<size_t>(tag)];
                    if (item.delivered) {
                        sink_err = "PosSqueeze::refresh: duplicate SSD fetch delivery";
                        return false;
                    }
                    const uint8_t * src_k = k_ptr;
                    if (item.new_delta != 0LL) {
                        ssd_rot_scratch.resize(k_page_bytes);
                        const double t_r0 = now_sec_fn();
                        x15_krot::rotate_rows(
                            k_ptr, ssd_rot_scratch.data(), static_cast<size_t>(page_tokens),
                            unique_turns[item.turn_idx]);
                        rotate_seconds += (std::max)(0.0, now_sec_fn() - t_r0);
                        src_k = ssd_rot_scratch.data();
                    }
                    const double t_w0 = now_sec_fn();
                    const bool ok_w = write_k_fn(item.layer, item.slot, src_k, k_page_bytes, sink_err);
                    local_write_s += (std::max)(0.0, now_sec_fn() - t_w0);
                    if (!ok_w) {
                        return false;
                    }
                    item.delivered = true;
                    written.emplace_back(item.flat_idx, item.new_delta);
                    delivered++;
                    return true;
                },
                write_err,
                /*cache_in_ram=*/false);
            if (!f_ok) {
                write_ok = false;
                if (!sink_err.empty()) {
                    write_err = sink_err;
                }
            } else if (delivered != ssd_items.size()) {
                write_ok = false;
                write_err = "PosSqueeze::refresh: incomplete SSD fetch (" +
                            std::to_string(delivered) + " != " + std::to_string(ssd_items.size()) + ")";
            }
        }

        // Always flush before returning (both normal and error paths)
        std::string fl_err;
        const double t_fl0 = now_sec_fn();
        const bool fl_ok = flush_fn(fl_err);
        local_write_s += (std::max)(0.0, now_sec_fn() - t_fl0);
        flush_guard.flushed = true;

        write_seconds += local_write_s;

        if (!write_ok) {
            err = "PosSqueeze::refresh failed: " + write_err;
            if (!fl_ok && !fl_err.empty()) {
                err += " (copy_writer flush also failed: " + fl_err + ")";
            }
            return false;
        }
        if (!fl_ok) {
            err = "PosSqueeze::refresh flush failed: " + fl_err;
            return false;
        }

        // Commit: every rewritten page is on the GPU now
        for (const auto & w : written) {
            applied_delta[w.first] = w.second;
            mark_dirty_fn(w.first);
        }
        slots_rewritten += static_cast<uint64_t>(written.size());
        k_bytes_written += static_cast<uint64_t>(written.size()) * static_cast<uint64_t>(k_page_bytes);
        refreshes       += 1ull;
        cur_pq = new_pq;
        active = new_active;
        poisoned = false;
        return true;
    }

    // Production GPU `refresh` wrapper (writes K only via `copy_writer->put` or `ggml_backend_tensor_set`,
    // validates Q4_0 rows, flushes `copy_writer` before return, and marks rewritten slots dirty).
    template <typename SyncFn, typename MarkDirtyFn, typename NowSecFn>
    bool refresh_gpu(
        int64_t new_pq,
        bool new_active,
        KvTensorTable & tensors,
        const PoolShelf & shelf,
        const std::vector<int32_t> & residency,
        const std::vector<uint8_t> & is_graduated,
        SyncFn && sync_fn,
        MarkDirtyFn && mark_dirty_fn,
        NowSecFn && now_sec_fn,
        std::string & err,
        x15_copy::GpuBatchWriter * copy_writer = nullptr
    ) {
        if (!enabled) {
            return true;
        }
        auto write_k_fn = [&](uint32_t L, uint32_t s, const uint8_t * k_src, size_t nbytes, std::string & werr) -> bool {
            if (!tensors.is_complete()) {
                werr = "PosSqueeze::refresh_gpu: KvTensorTable incomplete";
                return false;
            }
            if (L >= n_layers || s >= pool_pages || !k_src || nbytes != k_page_bytes) {
                werr = "PosSqueeze::refresh_gpu: invalid layer/slot/K bytes";
                return false;
            }
            if (!ggml_validate_row_data(GGML_TYPE_Q4_0, k_src, nbytes)) {
                werr = "PosSqueeze::refresh_gpu: rotated K failed Q4_0 validation at layer=" +
                       std::to_string(L) + " slot=" + std::to_string(s);
                return false;
            }
            const size_t dst_off =
                static_cast<size_t>(s) * static_cast<size_t>(page_tokens) * static_cast<size_t>(k_row_bytes);
            if (copy_writer != nullptr) {
                if (!copy_writer->put(tensors.cache_k[L], dst_off, k_src, nbytes, werr)) {
                    werr = "PosSqueeze::refresh_gpu(K put): " + werr;
                    return false;
                }
                return true;
            }
            ggml_backend_tensor_set(tensors.cache_k[L], k_src, dst_off, nbytes);
            return true;
        };
        auto flush_fn = [&](std::string & ferr) -> bool {
            if (copy_writer != nullptr) {
                return copy_writer->flush(ferr);
            }
            return true;
        };
        return refresh_impl(
            new_pq, new_active, shelf, residency, is_graduated,
            std::forward<SyncFn>(sync_fn),
            write_k_fn,
            flush_fn,
            std::forward<MarkDirtyFn>(mark_dirty_fn),
            std::forward<NowSecFn>(now_sec_fn),
            err);
    }

    // Thread-safe `FastPageSearch::PageTurnFn` callback for Stage-2 Q4_0 rerank.
    // Returns pointer to pre-built `Turn(-delta)` when `active && delta != 0`, else `nullptr`.
    static const x15_krot::Turn * page_turn_source(
        void * ctx,
        int /*layer*/,
        int page_index
    ) noexcept {
        if (ctx == nullptr || page_index < 0) {
            return nullptr;
        }
        auto * self = static_cast<PosSqueeze *>(ctx);
        if (!self->enabled || !self->active) {
            return nullptr;
        }
        const size_t pu = static_cast<size_t>(page_index);
        if (pu >= self->page_turn_deltas.size() || self->page_turn_deltas[pu] == 0LL) {
            return nullptr;
        }
        self->turned_query_pages.fetch_add(1ull, std::memory_order_relaxed);
        return &self->page_neg_turns[pu];
    }

    // Synchronize Stage-1 `FastPageSearch` index (`replace_page` for changed deltas, parallel by layer)
    // AND Stage-2 `page_neg_turns` (`Turn(-delta)`) right before an attention search.
    template <typename FastSearchT, typename NowSecFn>
    bool sync_index_and_turns(
        FastSearchT & fast_search,
        uint32_t n_indexed_pages,
        NowSecFn && now_sec_fn,
        std::string & err
    ) {
        err.clear();
        if (!enabled || !track_kmean) {
            return true;
        }
        if (poisoned) {
            err = poisoned_message();
            return false;
        }
        if (n_indexed_pages > max_pages) {
            err = "PosSqueeze::sync_index_and_turns: n_indexed_pages exceeds max_pages";
            return false;
        }
        if (cur_pq < 0LL || cur_pq > squeeze.dmax) {
            err = "POS_SQUEEZE_PQ_EXCEEDS_DMAX: sync_index_and_turns pq=" + std::to_string(cur_pq) +
                  " > dmax=" + std::to_string(squeeze.dmax);
            return false;
        }
        if (index_synced_pq == cur_pq &&
            index_synced_active == active &&
            index_synced_pages == n_indexed_pages) {
            return true;
        }
        if (n_indexed_pages == 0u) {
            index_synced_pq     = cur_pq;
            index_synced_active = active;
            index_synced_pages  = 0u;
            return true;
        }

        const double t0 = now_sec_fn();

        struct ChangedPage {
            uint32_t page_id = 0u;
            int64_t new_delta = 0LL;
            size_t turn_idx = static_cast<size_t>(-1);
        };
        std::vector<ChangedPage> changed;
        std::vector<x15_krot::Turn> unique_turns;
        std::unordered_map<int64_t, size_t> delta_to_turn;

        auto get_turn_idx = [&](int64_t d) -> size_t {
            const auto it = delta_to_turn.find(d);
            if (it != delta_to_turn.end()) {
                return it->second;
            }
            const size_t idx = unique_turns.size();
            unique_turns.emplace_back(d);
            delta_to_turn.emplace(d, idx);
            return idx;
        };

        for (uint32_t p = 0u; p < n_indexed_pages; ++p) {
            int64_t nd = 0LL;
            if (!compute_delta_checked(cur_pq, active, p, nd, err)) {
                return false;
            }
            // Update Stage-2 `-delta` turn cache only when page `p`'s delta changes
            if (page_turn_deltas[p] != nd) {
                if (nd != 0LL) {
                    page_neg_turns[p] = x15_krot::Turn(-nd);
                }
                page_turn_deltas[p] = nd;
            }
            if (index_page_deltas[p] != nd) {
                if (has_raw_kmean[p] == 0u) {
                    err = "PosSqueeze::sync_index_and_turns: missing raw_kmean for page=" +
                          std::to_string(p);
                    poisoned = true;  // the turn table is half updated
                    return false;
                }
                ChangedPage cp;
                cp.page_id = p;
                cp.new_delta = nd;
                if (nd != 0LL) {
                    cp.turn_idx = get_turn_idx(nd);
                }
                changed.push_back(cp);
            }
        }

        if (!changed.empty()) {
            const size_t layer_floats = static_cast<size_t>(n_head_kv) * static_cast<size_t>(head_dim_k);
            std::vector<std::string> layer_errs(static_cast<size_t>(n_layers));
            std::vector<uint8_t> layer_failed(static_cast<size_t>(n_layers), static_cast<uint8_t>(0));
            // Allocated here, not inside the `noexcept` worker call: each layer uses its own part
            std::vector<float> rot_km_all(static_cast<size_t>(n_layers) * layer_floats);

            // Parallel across layers: distinct layers may call `replace_page(L, p, ...)` concurrently.
            workers.parallel_for(static_cast<size_t>(n_layers), [&](size_t lu) {
                const uint32_t L = static_cast<uint32_t>(lu);
                float * rot_km = rot_km_all.data() + lu * layer_floats;
                std::string lerr;
                for (const ChangedPage & cp : changed) {
                    const float * raw_ptr = raw_kmean_layer_ptr(cp.page_id, L);
                    const float * feed_ptr = raw_ptr;
                    if (cp.new_delta != 0LL) {
                        x15_krot::rotate_mean(
                            raw_ptr, rot_km, static_cast<size_t>(n_head_kv),
                            unique_turns[cp.turn_idx]);
                        feed_ptr = rot_km;
                    }
                    if (!fast_search.replace_page(static_cast<int>(L), static_cast<int>(cp.page_id), feed_ptr, lerr)) {
                        layer_errs[lu] = "layer=" + std::to_string(L) + " page=" +
                                         std::to_string(cp.page_id) + ": " + lerr;
                        layer_failed[lu] = 1u;
                        return;
                    }
                }
            });

            for (size_t lu = 0u; lu < static_cast<size_t>(n_layers); ++lu) {
                if (layer_failed[lu] != 0u) {
                    err = "PosSqueeze::sync_index_and_turns replace_page failed (" + layer_errs[lu] + ")";
                    poisoned = true;  // the index is half updated
                    return false;
                }
            }
            for (const ChangedPage & cp : changed) {
                index_page_deltas[cp.page_id] = cp.new_delta;
            }
            index_rebuilds       += 1ull;
            index_pages_replaced += static_cast<uint64_t>(changed.size());
        }

        index_seconds      += (std::max)(0.0, now_sec_fn() - t0);
        index_synced_pq     = cur_pq;
        index_synced_active = active;
        index_synced_pages  = n_indexed_pages;
        return true;
    }
};

// Register `PosSqueeze::page_turn_source` after `FastPageSearch::init()` when BOTH squeeze and
// Stage-2 rerank are enabled. Must be called AFTER every `init()` (2nd `init()` clears it).
template <typename FastSearchT>
inline bool bind_fast_search_turn_source(
    FastSearchT & fast_search,
    PosSqueeze * pos_squeeze,
    int32_t rerank_pages,
    std::string & err
) {
    if (pos_squeeze == nullptr || !pos_squeeze->enabled || rerank_pages <= 0) {
        return true;
    }
    return fast_search.set_page_turn_source(
        &PosSqueeze::page_turn_source,
        static_cast<void *>(pos_squeeze),
        err);
}

}  // namespace x15_mini
