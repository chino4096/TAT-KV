#pragma once

// Mini-engine Stage 5: Unified Pool Shelf Facade (`pool_shelf.hpp`)
//
//
// Purpose:
//   - Keeps `shelf_ram.hpp` (Stage 1/2/3 RAM-only) and `shelf_tiered.hpp` (Stage 5 RAM+SSD)
//     100% unmodified while giving Stage 3/4/5 (`pool_stage.hpp`, `ask_stage.hpp`, `mini_engine.cpp`)
//     a single uniform interface supporting BOTH:
//       (a) `--shelf-ssd-path` omitted -> exact `ShelfRam` backing store (`snap-e5` 0-bit parity!)
//       (b) `--shelf-ssd-path` set     -> `ShelfTiered` (2-tier RAM LRU + Win32 IOCP SSD shelf)
//   - Provides:
//       * `PoolShelf::fetch(req, n, sink, err)` (RAM-only fast-path or `ShelfTiered::fetch`)
//       * `StepWaitSummary` + `summarize_step_wait_ms(...)` (mean / p95 / max in ms)
//       * `tamper_ssd_sector_byte_unbuffered(...)` + `corrupt_ssd_chunk_for_fault(...)`
//         for `--fault shelf-ssd-corrupt` and synthetic `--self-test` verification.

#include "shelf_ram.hpp"
#include "shelf_tiered.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace x15_mini {

struct StepWaitSummary {
    size_t count = 0u;
    double mean_ms = 0.0;
    double p95_ms = 0.0;
    double max_ms = 0.0;
    size_t nonzero_count = 0u;
    double nonzero_mean_ms = 0.0;
    double nonzero_p95_ms = 0.0;
    double nonzero_max_ms = 0.0;
};

namespace pool_shelf_detail {

inline void summarize_sorted_ms(
    const std::vector<double> & sorted,
    size_t & count_out,
    double & mean_out,
    double & p95_out,
    double & max_out
) {
    if (sorted.empty()) {
        count_out = 0u;
        mean_out = 0.0;
        p95_out = 0.0;
        max_out = 0.0;
        return;
    }
    double sum = 0.0;
    for (double v : sorted) {
        sum += v;
    }
    count_out = sorted.size();
    mean_out = sum / static_cast<double>(sorted.size());
    max_out = sorted.back();
    if (sorted.size() == 1u) {
        p95_out = sorted[0];
    } else {
        const double pos = 0.95 * static_cast<double>(sorted.size() - 1u);
        const size_t lo = static_cast<size_t>(std::floor(pos));
        const size_t hi = static_cast<size_t>(std::ceil(pos));
        const double frac = pos - static_cast<double>(lo);
        p95_out = sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
    }
}

}  // namespace pool_shelf_detail

// Linear-interpolated percentile matching `stage2_percentile_linear` and `numpy.percentile`.
// Reports both all decoded steps (`count / mean_ms / p95_ms / max_ms`, existing contract)
// and nonzero-wait steps (`v > 0.0`, `nonzero_*` fields).
inline StepWaitSummary summarize_step_wait_ms(const std::vector<double> & vals_ms) {
    StepWaitSummary s;
    if (vals_ms.empty()) {
        return s;
    }
    std::vector<double> sorted = vals_ms;
    std::sort(sorted.begin(), sorted.end());
    pool_shelf_detail::summarize_sorted_ms(sorted, s.count, s.mean_ms, s.p95_ms, s.max_ms);

    std::vector<double> nz;
    nz.reserve(sorted.size());
    for (double v : sorted) {
        if (v > 0.0) {
            nz.push_back(v);
        }
    }
    pool_shelf_detail::summarize_sorted_ms(
        nz, s.nonzero_count, s.nonzero_mean_ms, s.nonzero_p95_ms, s.nonzero_max_ms);
    return s;
}

// Deterministic 1-byte SSD sector tamper using sector-aligned
// `FILE_FLAG_NO_BUFFERING | FILE_FLAG_WRITE_THROUGH` (exact match to `test_shelf_tiered.cpp`).
inline bool tamper_ssd_sector_byte_unbuffered(
    const std::string & path_utf8,
    uint64_t sector_offset,
    size_t byte_in_sector,
    std::string & err
) {
    if ((sector_offset % tat_shelf::kSectorAlignBytes) != 0ull ||
        byte_in_sector >= tat_shelf::kSectorAlignBytes) {
        err = "tamper_ssd_sector_byte_unbuffered: misaligned offset or byte index";
        return false;
    }
    bool ok = false;
    const std::wstring w = tat_shelf::detail::utf8_to_wide(path_utf8, ok);
    if (!ok || w.empty()) {
        err = "tamper_ssd_sector_byte_unbuffered: invalid UTF-8 ssd path";
        return false;
    }
    HANDLE h = ::CreateFileW(
        w.c_str(),
        GENERIC_READ | GENERIC_WRITE,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        nullptr,
        OPEN_EXISTING,
        FILE_FLAG_NO_BUFFERING | FILE_FLAG_WRITE_THROUGH,
        nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        err = "tamper_ssd_sector_byte_unbuffered: CreateFileW failed, win32=" +
              std::to_string(::GetLastError());
        return false;
    }
    tat_shelf::detail::AlignedBuffer sec;
    if (!sec.allocate(tat_shelf::kSectorAlignBytes)) {
        ::CloseHandle(h);
        err = "tamper_ssd_sector_byte_unbuffered: VirtualAlloc failed";
        return false;
    }

    LARGE_INTEGER li{};
    li.QuadPart = static_cast<LONGLONG>(sector_offset);
    DWORD rd = 0;
    if (!::SetFilePointerEx(h, li, nullptr, FILE_BEGIN) ||
        !::ReadFile(h, sec.data(), tat_shelf::kSectorAlignBytes, &rd, nullptr) ||
        rd != tat_shelf::kSectorAlignBytes) {
        const DWORD werr = ::GetLastError();
        ::CloseHandle(h);
        err = "tamper_ssd_sector_byte_unbuffered: ReadFile failed, win32=" + std::to_string(werr);
        return false;
    }

    sec.data()[byte_in_sector] ^= static_cast<uint8_t>(0x01u);

    DWORD wr = 0;
    if (!::SetFilePointerEx(h, li, nullptr, FILE_BEGIN) ||
        !::WriteFile(h, sec.data(), tat_shelf::kSectorAlignBytes, &wr, nullptr) ||
        wr != tat_shelf::kSectorAlignBytes) {
        const DWORD werr = ::GetLastError();
        ::CloseHandle(h);
        err = "tamper_ssd_sector_byte_unbuffered: WriteFile failed, win32=" + std::to_string(werr);
        return false;
    }
    ::FlushFileBuffers(h);
    ::CloseHandle(h);
    return true;
}

class PoolShelf {
public:
    PoolShelf() = default;

    void bind_ram(ShelfRam & ram) noexcept {
        ram_ = &ram;
        tiered_ = nullptr;
        ssd_path_.clear();
        ram_stats_ = ShelfTieredStats{};
    }

    void bind_tiered(ShelfTiered & tiered, const std::string & ssd_path) {
        ram_ = nullptr;
        tiered_ = &tiered;
        ssd_path_ = ssd_path;
        ram_stats_ = ShelfTieredStats{};
    }

    bool is_bound() const noexcept { return ram_ != nullptr || tiered_ != nullptr; }
    bool is_tiered_backend() const noexcept { return tiered_ != nullptr; }
    bool ssd_active() const noexcept { return tiered_ != nullptr && tiered_->ssd_active(); }
    bool ssd_file_created() const noexcept { return tiered_ != nullptr && tiered_->ssd_file_created(); }
    bool is_read_only() const noexcept { return tiered_ != nullptr && tiered_->is_read_only(); }
    uint64_t ram_limit_bytes() const noexcept { return tiered_ != nullptr ? tiered_->ram_limit_bytes() : 0ull; }
    const std::string & ssd_path() const noexcept { return ssd_path_; }

    bool export_ssd_checksums(
        std::vector<uint32_t> & out_page_ids,
        std::vector<uint64_t> & out_checksums,
        uint64_t & out_file_bytes,
        std::string & err
    ) const {
        if (!tiered_) {
            err = "PoolShelf::export_ssd_checksums: not backed by ShelfTiered";
            return false;
        }
        return tiered_->export_ssd_checksums(out_page_ids, out_checksums, out_file_bytes, err);
    }

    void close_tiered() noexcept {
        if (tiered_ != nullptr) {
            tiered_->close();
        }
    }

    const ShelfTieredStats & stats() const noexcept {
        return (tiered_ != nullptr) ? tiered_->stats() : ram_stats_;
    }

    // Read-only RAM cache inspection (zero mutation to LRU order or stats).
    bool is_chunk_in_ram_cache(uint32_t layer_slot, uint32_t page_id) const noexcept {
        if (tiered_) return tiered_->is_chunk_in_ram_cache(layer_slot, page_id);
        return ram_ != nullptr && layer_slot < ram_->n_layers() && ram_->has_page(page_id);
    }

    std::vector<std::pair<uint32_t, uint32_t>> ram_cache_keys_mru() const {
        if (tiered_) return tiered_->ram_cache_keys_mru();
        return {};
    }

    // ---- ShelfRam / ShelfTiered geometry & query parity ----
    uint32_t n_layers() const noexcept { return tiered_ ? tiered_->n_layers() : (ram_ ? ram_->n_layers() : 0u); }
    uint32_t page_tokens() const noexcept { return tiered_ ? tiered_->page_tokens() : (ram_ ? ram_->page_tokens() : 0u); }
    uint32_t k_row_bytes() const noexcept { return tiered_ ? tiered_->k_row_bytes() : (ram_ ? ram_->k_row_bytes() : 0u); }
    uint32_t v_row_bytes() const noexcept { return tiered_ ? tiered_->v_row_bytes() : (ram_ ? ram_->v_row_bytes() : 0u); }
    size_t k_page_bytes() const noexcept { return tiered_ ? tiered_->k_page_bytes() : (ram_ ? ram_->k_page_bytes() : 0u); }
    size_t v_page_bytes() const noexcept { return tiered_ ? tiered_->v_page_bytes() : (ram_ ? ram_->v_page_bytes() : 0u); }
    size_t layer_kv_bytes() const noexcept { return tiered_ ? tiered_->layer_kv_bytes() : (ram_ ? ram_->layer_kv_bytes() : 0u); }
    size_t page_bytes() const noexcept { return tiered_ ? tiered_->page_bytes() : (ram_ ? ram_->page_bytes() : 0u); }

    size_t stored_page_count() const noexcept {
        return tiered_ ? tiered_->stored_page_count() : (ram_ ? ram_->stored_page_count() : 0u);
    }
    uint64_t stored_bytes() const noexcept {
        return tiered_ ? tiered_->stored_bytes() : (ram_ ? ram_->stored_bytes() : 0ull);
    }
    const std::vector<uint32_t> & stored_page_ids() const noexcept {
        static const std::vector<uint32_t> kEmpty;
        return tiered_ ? tiered_->stored_page_ids() : (ram_ ? ram_->stored_page_ids() : kEmpty);
    }
    bool has_page(uint32_t page_id) const noexcept {
        return tiered_ ? tiered_->has_page(page_id) : (ram_ != nullptr && ram_->has_page(page_id));
    }
    size_t layer_k_offset_in_page(uint32_t layer_slot) const noexcept {
        return tiered_ ? tiered_->layer_k_offset_in_page(layer_slot)
                       : (ram_ ? ram_->layer_k_offset_in_page(layer_slot) : 0u);
    }
    size_t layer_v_offset_in_page(uint32_t layer_slot) const noexcept {
        return tiered_ ? tiered_->layer_v_offset_in_page(layer_slot)
                       : (ram_ ? ram_->layer_v_offset_in_page(layer_slot) : 0u);
    }
    const uint8_t * page_ptr(uint32_t page_id) const noexcept {
        return tiered_ ? tiered_->page_ptr(page_id) : (ram_ ? ram_->page_ptr(page_id) : nullptr);
    }

    bool store_page(uint32_t page_id, const uint8_t * page_data, size_t len, std::string & err) {
        if (tiered_) return tiered_->store_page(page_id, page_data, len, err);
        if (ram_) return ram_->store_page(page_id, page_data, len, err);
        err = "PoolShelf::store_page: unbound shelf";
        return false;
    }

    bool read_page(uint32_t page_id, uint8_t * dst, size_t len, std::string & err) const {
        if (tiered_) return tiered_->read_page(page_id, dst, len, err);
        if (ram_) return ram_->read_page(page_id, dst, len, err);
        err = "PoolShelf::read_page: unbound shelf";
        return false;
    }

    bool verify_page_bytes(
        uint32_t page_id,
        const uint8_t * expected_data,
        size_t len,
        std::string & err
    ) const {
        if (tiered_) return tiered_->verify_page_bytes(page_id, expected_data, len, err);
        if (ram_) return ram_->verify_page_bytes(page_id, expected_data, len, err);
        err = "PoolShelf::verify_page_bytes: unbound shelf";
        return false;
    }

    template <typename UpdateFn>
    bool for_each_page_sorted_asc(UpdateFn && update_fn, std::string & err) const {
        if (tiered_) return tiered_->for_each_page_sorted_asc(std::forward<UpdateFn>(update_fn), err);
        if (ram_) return ram_->for_each_page_sorted_asc(std::forward<UpdateFn>(update_fn), err);
        err = "PoolShelf::for_each_page_sorted_asc: unbound shelf";
        return false;
    }

    // Batched fetch:
    //   - Tiered backend: delegates directly to `ShelfTiered::fetch` (RAM hits first, SSD IOCP stream).
    //   - RAM-only backend: validates all requests upfront (fail-closed) and invokes `sink` directly
    //     from `ShelfRam::page_ptr` with zero extra allocations (excluding `sink` time from `fetch_seconds`).
    //   - Pass `count_in_stats = false, cache_in_ram = false` for audits and inter-question restores
    //     so neither public stats nor RAM LRU contents/order are perturbed.
    template <typename Sink>
    bool fetch(
        const FetchReq * req,
        int n,
        Sink && sink,
        std::string & err,
        bool count_in_stats = true,
        bool cache_in_ram = true
    ) const {
        if (tiered_) {
            return tiered_->fetch(req, n, std::forward<Sink>(sink), err, count_in_stats, cache_in_ram);
        }
        if (!ram_) {
            err = "PoolShelf::fetch: unbound shelf";
            return false;
        }
        if (n < 0 || (n > 0 && req == nullptr)) {
            err = "PoolShelf::fetch: invalid req/n (" + std::to_string(n) + ")";
            return false;
        }
        if (n == 0) {
            if (count_in_stats) {
                ++ram_stats_.fetch_calls;
            }
            return true;
        }

        const auto t0 = std::chrono::steady_clock::now();
        const uint32_t nl = ram_->n_layers();
        for (int i = 0; i < n; ++i) {
            if (req[i].layer_slot >= nl) {
                err = "PoolShelf::fetch: layer_slot out of range: " +
                      std::to_string(req[i].layer_slot) + " >= " + std::to_string(nl);
                return false;
            }
            if (!ram_->page_ptr(req[i].page_id)) {
                err = "PoolShelf::fetch: missing page_id=" + std::to_string(req[i].page_id);
                return false;
            }
        }
        double sink_sec = 0.0;
        for (int i = 0; i < n; ++i) {
            const uint8_t * page_base = ram_->page_ptr(req[i].page_id);
            const uint8_t * k_ptr = page_base + ram_->layer_k_offset_in_page(req[i].layer_slot);
            const uint8_t * v_ptr = page_base + ram_->layer_v_offset_in_page(req[i].layer_slot);
            const auto t_s0 = std::chrono::steady_clock::now();
            const bool sk_ok = invoke_sink(sink, req[i].tag, k_ptr, v_ptr, err);
            sink_sec += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_s0).count();
            if (!sk_ok) {
                return false;
            }
        }
        if (count_in_stats) {
            const double dt = (std::max)(
                0.0, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() - sink_sec);
            ++ram_stats_.fetch_calls;
            ram_stats_.fetch_requests += static_cast<uint64_t>(n);
            ram_stats_.ram_hits += static_cast<uint64_t>(n);
            ram_stats_.ram_logical_bytes_read +=
                static_cast<uint64_t>(n) * static_cast<uint64_t>(ram_->layer_kv_bytes());
            ram_stats_.fetch_seconds += dt;
        }
        return true;
    }

    // Convenience uncounted read for audits and baseline restores (default `cache_in_ram = false`).
    template <typename Sink>
    bool fetch_uncounted(
        const FetchReq * req,
        int n,
        Sink && sink,
        std::string & err,
        bool cache_in_ram = false
    ) const {
        return fetch(req, n, std::forward<Sink>(sink), err, /*count_in_stats=*/false, cache_in_ram);
    }

    bool ssd_file_offset_for(
        uint32_t layer_slot,
        uint32_t page_id,
        uint64_t & out_offset,
        std::string & err
    ) const {
        if (!tiered_) {
            err = "PoolShelf::ssd_file_offset_for: not backed by ShelfTiered";
            return false;
        }
        return tiered_->ssd_file_offset_for(layer_slot, page_id, out_offset, err);
    }

    // Intentional fault helper (`--fault shelf-ssd-corrupt`): flip 1 byte directly on the
    // on-disk SSD chunk sector so `PageShelf`'s XXH64 checksum verification MUST catch it.
    bool corrupt_ssd_chunk_for_fault(uint32_t layer_slot, uint32_t page_id, std::string & err) const {
        if (!tiered_ || !tiered_->ssd_active()) {
            err = "corrupt_ssd_chunk_for_fault: SSD tier is not active";
            return false;
        }
        if (ssd_path_.empty()) {
            err = "corrupt_ssd_chunk_for_fault: ssd_path is empty";
            return false;
        }
        uint64_t offset = 0ull;
        if (!tiered_->ssd_file_offset_for(layer_slot, page_id, offset, err)) {
            return false;
        }
        const size_t byte_in_sec = (tiered_->layer_kv_bytes() > 16u) ? 16u : 0u;
        return tamper_ssd_sector_byte_unbuffered(ssd_path_, offset, byte_in_sec, err);
    }

private:
    template <typename Sink>
    static bool invoke_sink(
        Sink && sink,
        uint64_t tag,
        const uint8_t * k_ptr,
        const uint8_t * v_ptr,
        std::string & err
    ) {
        using RetT = decltype(sink(tag, k_ptr, v_ptr));
        if constexpr (std::is_same_v<RetT, void>) {
            (void)err;
            sink(tag, k_ptr, v_ptr);
            return true;
        } else {
            if (!sink(tag, k_ptr, v_ptr)) {
                err = "PoolShelf::fetch: sink callback returned false at tag=" + std::to_string(tag);
                return false;
            }
            return true;
        }
    }

    ShelfRam * ram_ = nullptr;
    ShelfTiered * tiered_ = nullptr;
    std::string ssd_path_;
    mutable ShelfTieredStats ram_stats_{};
};

}  // namespace x15_mini
