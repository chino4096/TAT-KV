#pragma once

// Mini-engine Stage 5: Tiered Host RAM + SSD Page Shelf (`shelf_tiered.hpp`)
//
// C++17 standard library + Win32 only (no llama.h / ggml.h dependency).
// Uses local `page_shelf.hpp` (`tat_shelf::PageShelf`
// with `FILE_FLAG_DELETE_ON_CLOSE` / `FILE_SHARE_DELETE`, `write_page_all_layers`,
// read-only RAM cache inspection, and audit `cache_in_ram=false` / `update_stats=false`).
//
// Design:
// - Drop-in method parity with `x15_mini::ShelfRam` (`snap-e3/shelf_ram.hpp`),
//   plus `ram_limit_bytes` & `ssd_path` in `init(...)` and batched `fetch(...)`.
// - RAM-only regime (`ssd_path` empty, or total stored bytes <= `ram_limit_bytes`):
//   Allocates whole-page storage in fixed 256-page blocks (zero reallocation copies,
//   stable `page_ptr(page_id)` pointers), never creates or touches an SSD file.
// - Tiered RAM+SSD regime (once stored bytes exceed `ram_limit_bytes` with non-empty `ssd_path`):
//   Flushes all pages to SSD once via `tat_shelf::PageShelf` (with per-chunk XXH64 checksum,
//   4096-byte aligned `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED` + IOCP), releases whole-page
//   blocks (streaming block-by-block so spill peak overhead stays <= 1 block), and keeps a
//   per-(layer_slot, page_id) LRU cache in RAM bounded by `ram_limit_bytes`.
//   In tiered mode `page_ptr(page_id)` returns `nullptr`; callers use `fetch(...)` (or `read_page`).
// - `fetch(req, n, sink, err)`: delivers RAM hits first, then SSD reads in IOCP completion
//   order (coalescing duplicate misses, verifying XXH64 with 1 retry), invoking
//   `sink(tag, k_ptr, v_ptr)` exactly once per request. Fails closed if any item cannot be delivered.
// - Hard caps & hygiene: refuses pre-existing `ssd_path`, enforces `max_write_bytes` (default 20 GiB),
//   sets `FILE_FLAG_DELETE_ON_CLOSE` when `keep_ssd_file == false` (OS deletes even on kill/crash),
//   and keeps the SSD file when `keep_ssd_file == true`.

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include "platform.hpp"

#include "page_shelf.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace x15_mini {

struct FetchReq {
    uint32_t layer_slot = 0u;
    uint32_t page_id    = 0u;
    uint64_t tag        = 0ull;
};

struct ShelfTieredConfig {
    static constexpr uint64_t kDefaultMaxWriteBytes = 20ULL * 1024ULL * 1024ULL * 1024ULL;  // 20 GiB
    static constexpr uint32_t kDefaultMaxInflight   = 4u;

    uint64_t ram_limit_bytes            = 0ull;                   // 0 + empty ssd_path => unlimited RAM
    std::string ssd_path;                                         // UTF-8 path; empty => RAM-only
    bool keep_ssd_file                  = false;                  // false (--shelf-keep 0) => remove on close()
    uint64_t max_write_bytes            = kDefaultMaxWriteBytes;  // hard cap on SSD physical bytes written
    uint32_t max_inflight               = kDefaultMaxInflight;    // OVERLAPPED QD for SSD reads
    size_t ssd_capacity_pages           = 0u;                     // 0 => use reserve_pages
    uint64_t min_free_disk_margin_bytes = 64ULL * 1024ULL * 1024ULL;
    uint32_t io_timeout_ms              = 30000u;
    bool use_no_buffering               = true;
    bool eager_open_ssd                 = false;                  // open SSD at init when est_total > ram_limit
};

struct ShelfTieredStats {
    uint64_t fetch_calls                = 0ull;
    uint64_t fetch_requests             = 0ull;
    uint64_t ram_hits                   = 0ull;
    uint64_t coalesced_hits             = 0ull;
    uint64_t ssd_reads                  = 0ull;
    uint64_t ssd_chunks_written         = 0ull;
    uint64_t ssd_logical_bytes_written  = 0ull;
    uint64_t ssd_physical_bytes_written = 0ull;
    uint64_t ssd_logical_bytes_read     = 0ull;
    uint64_t ssd_physical_bytes_read    = 0ull;
    uint64_t ram_logical_bytes_read     = 0ull;
    uint64_t ram_evictions              = 0ull;
    uint64_t checksum_verified          = 0ull;
    uint64_t checksum_retries           = 0ull;
    uint64_t checksum_failures          = 0ull;
    double   fetch_seconds              = 0.0;
    double   ssd_read_seconds           = 0.0;

    double ram_hit_rate() const noexcept {
        return (fetch_requests == 0ull)
            ? 0.0
            : static_cast<double>(ram_hits) / static_cast<double>(fetch_requests);
    }
};

class ShelfTiered {
public:
    static constexpr size_t   kRamBlockPages        = 256u;
    static constexpr uint64_t kDefaultMaxWriteBytes = ShelfTieredConfig::kDefaultMaxWriteBytes;
    static constexpr uint32_t kDefaultMaxInflight   = ShelfTieredConfig::kDefaultMaxInflight;

    ShelfTiered() = default;
    ~ShelfTiered() noexcept { close(); }

    ShelfTiered(const ShelfTiered &) = delete;
    ShelfTiered & operator=(const ShelfTiered &) = delete;

    // 1. Exact ShelfRam-compatible 6-argument init (RAM-only, unlimited, 256-page blocks).
    bool init(
        uint32_t n_layers,
        uint32_t page_tokens,
        uint32_t k_row_bytes,
        uint32_t v_row_bytes,
        size_t reserve_pages,
        std::string & err
    ) {
        ShelfTieredConfig cfg;
        return init(n_layers, page_tokens, k_row_bytes, v_row_bytes, reserve_pages, cfg, err);
    }

    // 2. Direct extended init matching (`ram_limit_bytes` + `ssd_path` + optional controls).
    bool init(
        uint32_t n_layers,
        uint32_t page_tokens,
        uint32_t k_row_bytes,
        uint32_t v_row_bytes,
        size_t reserve_pages,
        uint64_t ram_limit_bytes,
        const std::string & ssd_path,
        std::string & err,
        bool keep_ssd_file = false,
        uint64_t max_write_bytes = kDefaultMaxWriteBytes,
        uint32_t max_inflight = kDefaultMaxInflight,
        size_t ssd_capacity_pages = 0u
    ) {
        ShelfTieredConfig cfg;
        cfg.ram_limit_bytes    = ram_limit_bytes;
        cfg.ssd_path           = ssd_path;
        cfg.keep_ssd_file      = keep_ssd_file;
        cfg.max_write_bytes    = max_write_bytes;
        cfg.max_inflight       = max_inflight;
        cfg.ssd_capacity_pages = ssd_capacity_pages;
        return init(n_layers, page_tokens, k_row_bytes, v_row_bytes, reserve_pages, cfg, err);
    }

    // 3. Config-struct init.
    bool init(
        uint32_t n_layers,
        uint32_t page_tokens,
        uint32_t k_row_bytes,
        uint32_t v_row_bytes,
        size_t reserve_pages,
        const ShelfTieredConfig & cfg,
        std::string & err
    ) {
        close();

        if (n_layers == 0u || page_tokens == 0u || k_row_bytes == 0u || v_row_bytes == 0u) {
            err = "ShelfTiered::init: geometry dimensions must all be > 0";
            return false;
        }
        const uint64_t k_page_u64 = static_cast<uint64_t>(page_tokens) * static_cast<uint64_t>(k_row_bytes);
        const uint64_t v_page_u64 = static_cast<uint64_t>(page_tokens) * static_cast<uint64_t>(v_row_bytes);
        const uint64_t layer_u64  = k_page_u64 + v_page_u64;
        const uint64_t page_u64   = static_cast<uint64_t>(n_layers) * layer_u64;
        if (layer_u64 == 0ull ||
            layer_u64 > static_cast<uint64_t>((std::numeric_limits<uint32_t>::max)()) ||
            page_u64 == 0ull ||
            page_u64 > static_cast<uint64_t>((std::numeric_limits<size_t>::max)())) {
            err = "ShelfTiered::init: layer/page byte size overflow";
            return false;
        }

        const uint32_t aligned_slot = tat_shelf::detail::align_up_u32(
            static_cast<uint32_t>(layer_u64), tat_shelf::kSectorAlignBytes);
        if (aligned_slot == 0u) {
            err = "ShelfTiered::init: sector alignment overflow for layer_kv_bytes";
            return false;
        }
        const uint64_t phys_page_u64 = static_cast<uint64_t>(n_layers) * static_cast<uint64_t>(aligned_slot);

        std::wstring wide_path;
        if (!cfg.ssd_path.empty()) {
            if (cfg.max_inflight == 0u) {
                err = "ShelfTiered::init: max_inflight must be > 0 when ssd_path is set";
                return false;
            }
            bool utf8_ok = false;
            wide_path = tat_shelf::detail::utf8_to_wide(cfg.ssd_path, utf8_ok);
            if (!utf8_ok || wide_path.empty()) {
                err = "ShelfTiered::init: invalid UTF-8 ssd_path";
                return false;
            }
            // Fail closed immediately if target SSD file already exists (never overwrite).
            const DWORD attrs = ::GetFileAttributesW(wide_path.c_str());
            if (attrs != INVALID_FILE_ATTRIBUTES) {
                err = "ShelfTiered::init: target ssd_path already exists: " + cfg.ssd_path;
                return false;
            }
            // Verify parent directory exists.
            const std::wstring parent = tat_shelf::detail::parent_directory_or_dot(wide_path);
            const DWORD p_attrs = ::GetFileAttributesW(parent.c_str());
            if (p_attrs == INVALID_FILE_ATTRIBUTES || (p_attrs & FILE_ATTRIBUTE_DIRECTORY) == 0u) {
                err = "ShelfTiered::init: parent directory does not exist for ssd_path: " + cfg.ssd_path;
                return false;
            }
        }

        n_layers_             = n_layers;
        page_tokens_          = page_tokens;
        k_row_bytes_          = k_row_bytes;
        v_row_bytes_          = v_row_bytes;
        k_page_bytes_         = static_cast<size_t>(k_page_u64);
        v_page_bytes_         = static_cast<size_t>(v_page_u64);
        layer_kv_bytes_       = static_cast<size_t>(layer_u64);
        page_bytes_           = static_cast<size_t>(page_u64);
        ssd_slot_bytes_       = aligned_slot;
        physical_page_bytes_  = phys_page_u64;
        reserve_pages_        = reserve_pages;
        cfg_                  = cfg;
        ssd_path_wide_        = std::move(wide_path);

        stored_page_ids_.clear();
        page_to_dense_.clear();
        ram_blocks_.clear();
        dense_to_ram_loc_.clear();
        ram_slots_used_  = 0u;
        ram_slots_cap_   = 0u;
        ram_block_bytes_ = 0ull;
        ssd_cap_pages_   = 0u;
        ssd_active_      = false;
        ssd_file_created_ = false;
        read_only_       = false;
        failed_          = false;
        stats_           = ShelfTieredStats{};

        if (reserve_pages > 0u) {
            stored_page_ids_.reserve(reserve_pages);
            page_to_dense_.reserve(reserve_pages);
            dense_to_ram_loc_.reserve(reserve_pages);
        }

        initialized_ = true;
        if (cfg_.eager_open_ssd && !cfg_.ssd_path.empty() &&
            (cfg_.ssd_capacity_pages > 0u || reserve_pages_ > 0u)) {
            if (!activate_ssd_and_spill_existing(err)) {
                initialized_ = false;
                return false;
            }
        }
        return true;
    }

    // Stage 7: Open an existing `pages.bin` strictly read-only with external
    // `(stored_page_ids, external_checksums)` loaded from `pages.meta`. Never modifies or deletes
    // the file; rejects `store_page` fail-closed.
    bool init_readonly_existing(
        uint32_t n_layers,
        uint32_t page_tokens,
        uint32_t k_row_bytes,
        uint32_t v_row_bytes,
        const std::vector<uint32_t> & stored_page_ids,
        const std::vector<uint64_t> & external_checksums,
        const ShelfTieredConfig & cfg,
        std::string & err
    ) {
        close();

        if (n_layers == 0u || page_tokens == 0u || k_row_bytes == 0u || v_row_bytes == 0u) {
            err = "ShelfTiered::init_readonly_existing: geometry dimensions must all be > 0";
            return false;
        }
        const uint64_t k_page_u64 = static_cast<uint64_t>(page_tokens) * static_cast<uint64_t>(k_row_bytes);
        const uint64_t v_page_u64 = static_cast<uint64_t>(page_tokens) * static_cast<uint64_t>(v_row_bytes);
        const uint64_t layer_u64  = k_page_u64 + v_page_u64;
        const uint64_t page_u64   = static_cast<uint64_t>(n_layers) * layer_u64;
        if (layer_u64 == 0ull ||
            layer_u64 > static_cast<uint64_t>((std::numeric_limits<uint32_t>::max)()) ||
            page_u64 == 0ull ||
            page_u64 > static_cast<uint64_t>((std::numeric_limits<size_t>::max)())) {
            err = "ShelfTiered::init_readonly_existing: layer/page byte size overflow";
            return false;
        }
        const uint32_t aligned_slot = tat_shelf::detail::align_up_u32(
            static_cast<uint32_t>(layer_u64), tat_shelf::kSectorAlignBytes);
        if (aligned_slot == 0u) {
            err = "ShelfTiered::init_readonly_existing: sector alignment overflow";
            return false;
        }
        const uint64_t expected_csums =
            static_cast<uint64_t>(stored_page_ids.size()) * static_cast<uint64_t>(n_layers);
        if (static_cast<uint64_t>(external_checksums.size()) != expected_csums) {
            err = "ShelfTiered::init_readonly_existing: checksums size mismatch (got=" +
                  std::to_string(external_checksums.size()) + " expected=" +
                  std::to_string(expected_csums) + ")";
            return false;
        }

        std::unordered_map<uint32_t, size_t> pmap;
        pmap.reserve(stored_page_ids.size());
        for (size_t i = 0u; i < stored_page_ids.size(); ++i) {
            if (!pmap.emplace(stored_page_ids[i], i).second) {
                err = "ShelfTiered::init_readonly_existing: duplicate page_id=" +
                      std::to_string(stored_page_ids[i]);
                return false;
            }
        }

        std::wstring wide_path;
        if (!stored_page_ids.empty()) {
            if (cfg.ssd_path.empty() || cfg.max_inflight == 0u) {
                err = "ShelfTiered::init_readonly_existing: ssd_path and max_inflight must be valid";
                return false;
            }
            bool utf8_ok = false;
            wide_path = tat_shelf::detail::utf8_to_wide(cfg.ssd_path, utf8_ok);
            if (!utf8_ok || wide_path.empty()) {
                err = "ShelfTiered::init_readonly_existing: invalid UTF-8 ssd_path";
                return false;
            }
            tat_shelf::ShelfConfig pcfg;
            pcfg.file_path = wide_path;
            pcfg.num_layers = n_layers;
            pcfg.num_pages_per_layer = static_cast<uint32_t>(stored_page_ids.size());
            pcfg.first_page_id = 0u;
            pcfg.chunk_bytes = static_cast<uint32_t>(layer_u64);
            pcfg.max_inflight = cfg.max_inflight;
            pcfg.ram_limit_bytes = cfg.ram_limit_bytes;
            pcfg.io_timeout_ms = cfg.io_timeout_ms;
            pcfg.use_no_buffering = cfg.use_no_buffering;
            pcfg.create_new_only = false;
            pcfg.delete_on_close = false;
            const tat_shelf::Status st = ssd_shelf_.open_existing_readonly(pcfg, external_checksums);
            if (!st.ok()) {
                err = "ShelfTiered::init_readonly_existing: PageShelf open_existing_readonly failed (" +
                      std::string(tat_shelf::error_code_name(st.code)) + "): " + st.message;
                return false;
            }
        }

        n_layers_             = n_layers;
        page_tokens_          = page_tokens;
        k_row_bytes_          = k_row_bytes;
        v_row_bytes_          = v_row_bytes;
        k_page_bytes_         = static_cast<size_t>(k_page_u64);
        v_page_bytes_         = static_cast<size_t>(v_page_u64);
        layer_kv_bytes_       = static_cast<size_t>(layer_u64);
        page_bytes_           = static_cast<size_t>(page_u64);
        ssd_slot_bytes_       = aligned_slot;
        physical_page_bytes_  = static_cast<uint64_t>(n_layers) * static_cast<uint64_t>(aligned_slot);
        reserve_pages_        = stored_page_ids.size();
        cfg_                  = cfg;
        cfg_.keep_ssd_file    = true;
        ssd_path_wide_        = std::move(wide_path);
        stored_page_ids_      = stored_page_ids;
        page_to_dense_        = std::move(pmap);
        ram_blocks_.clear();
        dense_to_ram_loc_.clear();
        ram_slots_used_       = 0u;
        ram_slots_cap_        = 0u;
        ram_block_bytes_      = 0ull;
        ssd_cap_pages_        = stored_page_ids.size();
        ssd_active_           = !stored_page_ids.empty();
        ssd_file_created_     = false;
        read_only_            = true;
        failed_               = false;
        stats_                = ShelfTieredStats{};
        initialized_          = true;
        return true;
    }

    // Export stored page_ids + per-(layer, dense_slot) XXH64 checksum64 table for `pages.meta`.
    bool export_ssd_checksums(
        std::vector<uint32_t> & out_page_ids,
        std::vector<uint64_t> & out_checksums,
        uint64_t & out_file_bytes,
        std::string & err
    ) const {
        out_page_ids.clear();
        out_checksums.clear();
        out_file_bytes = 0ull;
        if (!initialized_ || failed_ || !ssd_active_) {
            err = "ShelfTiered::export_ssd_checksums: SSD tier is not active";
            return false;
        }
        const tat_shelf::Status st = ssd_shelf_.export_slot_checksums(
            out_checksums, static_cast<uint32_t>(stored_page_ids_.size()));
        if (!st.ok()) {
            err = "ShelfTiered::export_ssd_checksums: " + st.message;
            return false;
        }
        out_page_ids = stored_page_ids_;
        out_file_bytes = ssd_shelf_.total_file_bytes();
        return true;
    }

    void close() noexcept {
        ssd_shelf_.close();
        if (ssd_file_created_ && !cfg_.keep_ssd_file && !ssd_path_wide_.empty()) {
            ::DeleteFileW(ssd_path_wide_.c_str());
        }
        ssd_file_created_ = false;
        ssd_active_       = false;
        ssd_cap_pages_    = 0u;

        ram_blocks_.clear();
        dense_to_ram_loc_.clear();
        stored_page_ids_.clear();
        page_to_dense_.clear();
        ram_slots_used_  = 0u;
        ram_slots_cap_   = 0u;
        ram_block_bytes_ = 0ull;
        read_only_       = false;
        initialized_     = false;
        failed_          = false;
    }

    // ---- ShelfRam-compatible geometry & inspection getters ----
    uint32_t n_layers() const noexcept { return n_layers_; }
    uint32_t page_tokens() const noexcept { return page_tokens_; }
    uint32_t k_row_bytes() const noexcept { return k_row_bytes_; }
    uint32_t v_row_bytes() const noexcept { return v_row_bytes_; }
    size_t   k_page_bytes() const noexcept { return k_page_bytes_; }
    size_t   v_page_bytes() const noexcept { return v_page_bytes_; }
    size_t   layer_kv_bytes() const noexcept { return layer_kv_bytes_; }
    size_t   page_bytes() const noexcept { return page_bytes_; }

    size_t   stored_page_count() const noexcept { return stored_page_ids_.size(); }
    uint64_t stored_bytes() const noexcept {
        return static_cast<uint64_t>(stored_page_ids_.size()) * static_cast<uint64_t>(page_bytes_);
    }
    const std::vector<uint32_t> & stored_page_ids() const noexcept { return stored_page_ids_; }

    bool has_page(uint32_t page_id) const noexcept {
        return page_to_dense_.find(page_id) != page_to_dense_.end();
    }

    size_t layer_k_offset_in_page(uint32_t layer_slot) const noexcept {
        return static_cast<size_t>(layer_slot) * layer_kv_bytes_;
    }

    size_t layer_v_offset_in_page(uint32_t layer_slot) const noexcept {
        return static_cast<size_t>(layer_slot) * layer_kv_bytes_ + k_page_bytes_;
    }

    // ---- Tiered-specific getters & stats ----
    bool     ssd_active() const noexcept { return ssd_active_; }
    bool     ssd_file_created() const noexcept { return ssd_file_created_; }
    bool     is_read_only() const noexcept { return read_only_; }
    uint32_t ssd_slot_bytes() const noexcept { return ssd_slot_bytes_; }
    uint64_t physical_page_bytes() const noexcept { return physical_page_bytes_; }
    uint64_t ram_limit_bytes() const noexcept { return cfg_.ram_limit_bytes; }
    size_t   ram_block_count() const noexcept { return ram_blocks_.size(); }
    uint64_t ram_used_bytes() const noexcept {
        return ssd_active_ ? ssd_shelf_.ram_used_bytes() : ram_block_bytes_;
    }
    const ShelfTieredStats & stats() const noexcept { return stats_; }
    void reset_stats() noexcept { stats_ = ShelfTieredStats{}; }

    // Read-only RAM cache membership check (zero mutation to LRU order or stats).
    bool is_chunk_in_ram_cache(uint32_t layer_slot, uint32_t page_id) const noexcept {
        if (!initialized_ || failed_ || layer_slot >= n_layers_) {
            return false;
        }
        const auto it = page_to_dense_.find(page_id);
        if (it == page_to_dense_.end()) {
            return false;
        }
        if (!ssd_active_) {
            return true;
        }
        return ssd_shelf_.is_in_ram_cache(
            tat_shelf::PageKey{layer_slot, static_cast<uint32_t>(it->second)});
    }

    // Read-only snapshot of RAM-cached (layer_slot, page_id) pairs in MRU -> LRU order.
    std::vector<std::pair<uint32_t, uint32_t>> ram_cache_keys_mru() const {
        std::vector<std::pair<uint32_t, uint32_t>> out;
        if (!initialized_ || failed_ || !ssd_active_) {
            return out;
        }
        const auto raw = ssd_shelf_.ram_cache_keys_mru();
        out.reserve(raw.size());
        for (const auto & k : raw) {
            if (k.page_id < stored_page_ids_.size()) {
                out.emplace_back(k.layer, stored_page_ids_[k.page_id]);
            }
        }
        return out;
    }

    // Diagnostic helper: exact sector-aligned SSD file offset for (layer_slot, page_id).
    bool ssd_file_offset_for(
        uint32_t layer_slot,
        uint32_t page_id,
        uint64_t & out_offset,
        std::string & err
    ) const {
        if (!ssd_active_) {
            err = "ShelfTiered::ssd_file_offset_for: SSD tier is not active";
            return false;
        }
        const auto it = page_to_dense_.find(page_id);
        if (it == page_to_dense_.end()) {
            err = "ShelfTiered::ssd_file_offset_for: page_id=" + std::to_string(page_id) + " not in shelf";
            return false;
        }
        const tat_shelf::Status st = ssd_shelf_.slot_file_offset(
            tat_shelf::PageKey{layer_slot, static_cast<uint32_t>(it->second)}, out_offset);
        if (!st.ok()) {
            err = "ShelfTiered::ssd_file_offset_for: " + st.message;
            return false;
        }
        return true;
    }

    // Returns contiguous whole-page RAM pointer ONLY when the page resides in whole-page RAM blocks
    // (i.e., before spilling to SSD). Returns nullptr once tiered SSD mode is active or if missing.
    const uint8_t * page_ptr(uint32_t page_id) const noexcept {
        if (ssd_active_ || failed_) {
            return nullptr;
        }
        const auto it = page_to_dense_.find(page_id);
        if (it == page_to_dense_.end()) {
            return nullptr;
        }
        return ram_block_page_ptr_by_dense(it->second);
    }

    // Store one complete page buffer (`len == page_bytes()`). Rejects duplicate `page_id` fail-closed.
    bool store_page(uint32_t page_id, const uint8_t * page_data, size_t len, std::string & err) {
        if (!initialized_ || page_bytes_ == 0u) {
            err = "ShelfTiered::store_page: shelf not initialized";
            return false;
        }
        if (read_only_) {
            err = "ShelfTiered::store_page: shelf is opened read-only";
            return false;
        }
        if (failed_) {
            err = "ShelfTiered::store_page: shelf is in a failed state";
            return false;
        }
        if (!page_data || len != page_bytes_) {
            err = "ShelfTiered::store_page: invalid length=" + std::to_string(len) +
                  " expected=" + std::to_string(page_bytes_);
            return false;
        }
        if (page_to_dense_.find(page_id) != page_to_dense_.end()) {
            err = "ShelfTiered::store_page: duplicate eviction of page_id=" + std::to_string(page_id);
            return false;
        }

        const size_t dense_slot = stored_page_ids_.size();
        const uint64_t next_total_bytes =
            static_cast<uint64_t>(dense_slot + 1u) * static_cast<uint64_t>(page_bytes_);

        if (!ssd_active_) {
            const bool ram_unlimited = (cfg_.ram_limit_bytes == 0ull && cfg_.ssd_path.empty());
            const bool fits_in_ram   = ram_unlimited || (next_total_bytes <= cfg_.ram_limit_bytes);

            if (fits_in_ram) {
                return store_page_into_ram_block(page_id, dense_slot, page_data, err);
            }

            if (cfg_.ssd_path.empty()) {
                err = "ShelfTiered::store_page: ram_limit_bytes (" +
                      std::to_string(cfg_.ram_limit_bytes) + ") exceeded and ssd_path is empty";
                return false;
            }

            // Transition to tiered SSD + per-(layer, page) RAM LRU mode.
            if (!activate_ssd_and_spill_existing(err)) {
                return false;
            }
        }

        // SSD-active path: enforce max_write_bytes and capacity BEFORE writing any layer.
        const uint64_t written_so_far = ssd_shelf_.stats().physical_bytes_written;
        if (physical_page_bytes_ > cfg_.max_write_bytes ||
            written_so_far > cfg_.max_write_bytes - physical_page_bytes_) {
            err = "ShelfTiered::store_page: max_write_bytes (" +
                  std::to_string(cfg_.max_write_bytes) + ") exceeded at page_id=" +
                  std::to_string(page_id) + " (written=" + std::to_string(written_so_far) +
                  ", page_physical=" + std::to_string(physical_page_bytes_) + ")";
            return false;
        }
        if (dense_slot >= ssd_cap_pages_) {
            err = "ShelfTiered::store_page: SSD capacity (" + std::to_string(ssd_cap_pages_) +
                  " pages) reached at page_id=" + std::to_string(page_id);
            return false;
        }

        const bool cache_in_ram = (cfg_.ram_limit_bytes >= static_cast<uint64_t>(layer_kv_bytes_));
        const tat_shelf::ShelfStats before = ssd_shelf_.stats();
        const tat_shelf::Status st = ssd_shelf_.write_page_all_layers(
            static_cast<uint32_t>(dense_slot), page_data, page_bytes_, cache_in_ram);
        if (!st.ok()) {
            sync_ssd_write_stats(before);
            failed_ = true;
            err = "ShelfTiered::store_page: SSD write_page_all_layers failed at page_id=" +
                  std::to_string(page_id) + " (" +
                  std::string(tat_shelf::error_code_name(st.code)) + "): " + st.message;
            return false;
        }
        sync_ssd_write_stats(before);

        stored_page_ids_.push_back(page_id);
        page_to_dense_.emplace(page_id, dense_slot);
        return true;
    }

    // Batched fetch:
    // Calls `sink(tag, k_ptr, v_ptr)` exactly once per request.
    // Delivers RAM hits first, then SSD reads in completion order. Fails closed if any item fails.
    template <typename Sink>
    bool fetch(
        const FetchReq * req,
        int n,
        Sink && sink,
        std::string & err,
        bool count_in_stats = true,
        bool cache_in_ram = true
    ) const {
        return fetch_internal(req, n, std::forward<Sink>(sink), count_in_stats, cache_in_ram, err);
    }

    // Uncounted audit/restore fetch: does not inflate public read stats and defaults to
    // `cache_in_ram = false` (zero mutation to RAM LRU contents or order).
    template <typename Sink>
    bool fetch_internal_uncounted(
        const FetchReq * req,
        int n,
        Sink && sink,
        std::string & err,
        bool cache_in_ram = false
    ) const {
        return fetch_internal(req, n, std::forward<Sink>(sink), /*count_as_public_fetch=*/false, cache_in_ram, err);
    }

    // ShelfRam-compatible full-page read (works in both RAM-only and SSD-tiered modes).
    bool read_page(uint32_t page_id, uint8_t * dst, size_t len, std::string & err) const {
        if (!initialized_ || failed_) {
            err = "ShelfTiered::read_page: shelf not initialized or failed";
            return false;
        }
        if (!dst || len != page_bytes_) {
            err = "ShelfTiered::read_page: invalid destination buffer len=" + std::to_string(len) +
                  " expected=" + std::to_string(page_bytes_);
            return false;
        }
        if (!ssd_active_) {
            const uint8_t * src = page_ptr(page_id);
            if (!src) {
                err = "ShelfTiered::read_page: page_id=" + std::to_string(page_id) + " not in shelf";
                return false;
            }
            std::memcpy(dst, src, page_bytes_);
            return true;
        }

        if (!has_page(page_id)) {
            err = "ShelfTiered::read_page: page_id=" + std::to_string(page_id) + " not in shelf";
            return false;
        }
        std::vector<FetchReq> reqs(n_layers_);
        for (uint32_t ls = 0u; ls < n_layers_; ++ls) {
            reqs[ls] = FetchReq{ls, page_id, static_cast<uint64_t>(ls)};
        }
        return fetch_internal(
            reqs.data(),
            static_cast<int>(n_layers_),
            [&](uint64_t ls_tag, const uint8_t * k_ptr, const uint8_t * v_ptr) {
                const uint32_t ls = static_cast<uint32_t>(ls_tag);
                uint8_t * out_base = dst + static_cast<size_t>(ls) * layer_kv_bytes_;
                std::memcpy(out_base, k_ptr, k_page_bytes_);
                std::memcpy(out_base + k_page_bytes_, v_ptr, v_page_bytes_);
            },
            /*count_as_public_fetch=*/false,
            /*cache_in_ram=*/false,
            err
        );
    }

    // ShelfRam-compatible readback verifier (works in both RAM-only and SSD-tiered modes).
    bool verify_page_bytes(
        uint32_t page_id,
        const uint8_t * expected_data,
        size_t len,
        std::string & err
    ) const {
        if (!expected_data || len != page_bytes_) {
            err = "ShelfTiered::verify_page_bytes: invalid length=" + std::to_string(len) +
                  " expected=" + std::to_string(page_bytes_);
            return false;
        }
        const uint8_t * stored = page_ptr(page_id);
        std::vector<uint8_t> tmp;
        if (!stored) {
            tmp.resize(page_bytes_);
            if (!read_page(page_id, tmp.data(), tmp.size(), err)) {
                return false;
            }
            stored = tmp.data();
        }
        if (std::memcmp(stored, expected_data, page_bytes_) != 0) {
            size_t first_diff = 0u;
            while (first_diff < page_bytes_ && stored[first_diff] == expected_data[first_diff]) {
                first_diff++;
            }
            const size_t layer_slot = (layer_kv_bytes_ > 0u) ? (first_diff / layer_kv_bytes_) : 0u;
            const size_t rem        = (layer_kv_bytes_ > 0u) ? (first_diff % layer_kv_bytes_) : 0u;
            const bool is_v         = (rem >= k_page_bytes_);
            err = "SHELF_READBACK_MISMATCH: page_id=" + std::to_string(page_id) +
                  " byte_offset=" + std::to_string(first_diff) +
                  " layer_slot=" + std::to_string(layer_slot) +
                  (is_v ? " tensor=V" : " tensor=K") +
                  " shelf_byte=" + std::to_string(static_cast<unsigned>(stored[first_diff])) +
                  " gpu_byte=" + std::to_string(static_cast<unsigned>(expected_data[first_diff]));
            return false;
        }
        return true;
    }

    // ShelfRam-compatible insertion-order-independent ascending page-ID fingerprint traversal.
    template <typename UpdateFn>
    bool for_each_page_sorted_asc(UpdateFn && update_fn, std::string & err) const {
        if (!initialized_ || failed_) {
            err = "ShelfTiered::for_each_page_sorted_asc: shelf not initialized or failed";
            return false;
        }
        std::vector<uint32_t> sorted_ids = stored_page_ids_;
        std::sort(sorted_ids.begin(), sorted_ids.end());

        std::vector<uint8_t> scratch;
        if (ssd_active_ && !sorted_ids.empty()) {
            scratch.resize(page_bytes_);
        }
        for (uint32_t pid : sorted_ids) {
            const uint8_t * ptr = nullptr;
            if (!ssd_active_) {
                ptr = page_ptr(pid);
                if (!ptr) {
                    err = "ShelfTiered::for_each_page_sorted_asc: internal missing page_id=" +
                          std::to_string(pid);
                    return false;
                }
            } else {
                if (!read_page(pid, scratch.data(), scratch.size(), err)) {
                    return false;
                }
                ptr = scratch.data();
            }
            if (!update_fn(pid, ptr, page_bytes_)) {
                err = "ShelfTiered::for_each_page_sorted_asc: hash callback failed at page_id=" +
                      std::to_string(pid);
                return false;
            }
        }
        return true;
    }

private:
    struct RamBlock {
        std::unique_ptr<uint8_t[]> data;
        size_t cap_pages = 0u;
    };

    struct RamLoc {
        size_t block_idx = 0u;
        size_t offset    = 0u;
    };

    const uint8_t * ram_block_page_ptr_by_dense(size_t dense_slot) const noexcept {
        if (dense_slot >= dense_to_ram_loc_.size()) {
            return nullptr;
        }
        const RamLoc & loc = dense_to_ram_loc_[dense_slot];
        if (loc.block_idx >= ram_blocks_.size() || !ram_blocks_[loc.block_idx].data) {
            return nullptr;
        }
        return ram_blocks_[loc.block_idx].data.get() + loc.offset;
    }

    bool store_page_into_ram_block(
        uint32_t page_id,
        size_t dense_slot,
        const uint8_t * page_data,
        std::string & err
    ) {
        if (ram_slots_used_ == ram_slots_cap_) {
            size_t block_pages = kRamBlockPages;
            if (cfg_.ram_limit_bytes > 0ull) {
                const uint64_t max_whole = cfg_.ram_limit_bytes / static_cast<uint64_t>(page_bytes_);
                const uint64_t rem = (max_whole > ram_slots_cap_) ? (max_whole - ram_slots_cap_) : 0ull;
                if (rem == 0ull) {
                    err = "ShelfTiered::store_page: internal RAM block budget exhausted";
                    return false;
                }
                block_pages = static_cast<size_t>((std::min)(static_cast<uint64_t>(kRamBlockPages), rem));
            }
            const uint64_t alloc_bytes_u64 =
                static_cast<uint64_t>(block_pages) * static_cast<uint64_t>(page_bytes_);
            if (alloc_bytes_u64 > static_cast<uint64_t>((std::numeric_limits<size_t>::max)())) {
                err = "ShelfTiered::store_page: RAM block size overflow";
                return false;
            }
            std::unique_ptr<uint8_t[]> mem(new (std::nothrow) uint8_t[static_cast<size_t>(alloc_bytes_u64)]);
            if (!mem) {
                err = "ShelfTiered::store_page: out of memory allocating RAM block (" +
                      std::to_string(alloc_bytes_u64) + " bytes)";
                return false;
            }
            ram_blocks_.push_back(RamBlock{std::move(mem), block_pages});
            ram_slots_cap_   += block_pages;
            ram_block_bytes_ += alloc_bytes_u64;
        }

        const size_t block_idx = ram_blocks_.size() - 1u;
        const size_t used_before_last = ram_slots_cap_ - ram_blocks_[block_idx].cap_pages;
        const size_t idx_in_block = ram_slots_used_ - used_before_last;
        const size_t byte_offset  = idx_in_block * page_bytes_;

        std::memcpy(ram_blocks_[block_idx].data.get() + byte_offset, page_data, page_bytes_);
        ++ram_slots_used_;
        dense_to_ram_loc_.push_back(RamLoc{block_idx, byte_offset});
        stored_page_ids_.push_back(page_id);
        page_to_dense_.emplace(page_id, dense_slot);
        return true;
    }

    bool activate_ssd_and_spill_existing(std::string & err) {
        const size_t existing_pages = stored_page_ids_.size();
        const uint64_t needed_pages = static_cast<uint64_t>(existing_pages) + 1ull;

        if (physical_page_bytes_ == 0ull ||
            needed_pages > cfg_.max_write_bytes / physical_page_bytes_) {
            err = "ShelfTiered::store_page: max_write_bytes (" +
                  std::to_string(cfg_.max_write_bytes) + ") exceeded on SSD spill (need " +
                  std::to_string(needed_pages) + " pages * " +
                  std::to_string(physical_page_bytes_) + " B)";
            return false;
        }

        const size_t desired_cap = (cfg_.ssd_capacity_pages > 0u) ? cfg_.ssd_capacity_pages : reserve_pages_;
        if (desired_cap == 0u) {
            err = "ShelfTiered::store_page: ssd_path requires reserve_pages > 0 or ssd_capacity_pages > 0";
            return false;
        }
        if (needed_pages > static_cast<uint64_t>(desired_cap)) {
            err = "ShelfTiered::store_page: page count (" + std::to_string(needed_pages) +
                  ") exceeds configured SSD capacity (" + std::to_string(desired_cap) + " pages)";
            return false;
        }

        const uint64_t max_pages_by_cap = cfg_.max_write_bytes / physical_page_bytes_;
        const uint64_t chosen_cap_u64 = (std::min)(static_cast<uint64_t>(desired_cap), max_pages_by_cap);
        if (chosen_cap_u64 == 0ull ||
            chosen_cap_u64 > static_cast<uint64_t>((std::numeric_limits<uint32_t>::max)())) {
            err = "ShelfTiered::store_page: invalid SSD page capacity";
            return false;
        }

        tat_shelf::ShelfConfig scfg;
        scfg.file_path                  = ssd_path_wide_;
        scfg.num_layers                 = n_layers_;
        scfg.num_pages_per_layer        = static_cast<uint32_t>(chosen_cap_u64);
        scfg.first_page_id              = 0u;  // dense 0-based shelf slots
        scfg.chunk_bytes                = static_cast<uint32_t>(layer_kv_bytes_);
        scfg.max_inflight               = cfg_.max_inflight;
        scfg.ram_limit_bytes            = cfg_.ram_limit_bytes;
        scfg.min_free_disk_margin_bytes = cfg_.min_free_disk_margin_bytes;
        scfg.io_timeout_ms              = cfg_.io_timeout_ms;
        scfg.use_no_buffering           = cfg_.use_no_buffering;
        scfg.create_new_only            = true;
        scfg.delete_on_close            = !cfg_.keep_ssd_file;

        const tat_shelf::Status ost = ssd_shelf_.open(scfg);
        if (!ost.ok()) {
            err = "ShelfTiered::store_page: PageShelf::open failed (" +
                  std::string(tat_shelf::error_code_name(ost.code)) + "): " + ost.message;
            return false;
        }
        ssd_file_created_ = true;
        ssd_cap_pages_    = static_cast<size_t>(chosen_cap_u64);

        // Flush existing whole-page RAM blocks to SSD once (1 contiguous WriteFile per page),
        // freeing each block immediately after flushing so spill RAM overhead stays <= 1 block.
        const uint64_t max_lru_chunks = (layer_kv_bytes_ > 0u)
            ? (cfg_.ram_limit_bytes / static_cast<uint64_t>(layer_kv_bytes_))
            : 0ull;
        const uint64_t total_chunks_after = needed_pages * static_cast<uint64_t>(n_layers_);
        const uint64_t cache_start_chunk =
            (total_chunks_after > max_lru_chunks) ? (total_chunks_after - max_lru_chunks) : 0ull;

        const tat_shelf::ShelfStats before = ssd_shelf_.stats();
        size_t dense = 0u;
        for (size_t b = 0u; b < ram_blocks_.size() && dense < existing_pages; ++b) {
            const size_t count_in_block = (std::min)(ram_blocks_[b].cap_pages, existing_pages - dense);
            const uint8_t * block_base = ram_blocks_[b].data.get();
            for (size_t i = 0u; i < count_in_block; ++i, ++dense) {
                const uint8_t * p_base = block_base + i * page_bytes_;
                const uint64_t page_first_seq = static_cast<uint64_t>(dense) * static_cast<uint64_t>(n_layers_);
                const uint64_t page_end_seq   = page_first_seq + static_cast<uint64_t>(n_layers_);
                const bool page_cache_any = (max_lru_chunks > 0ull && page_end_seq > cache_start_chunk);
                const uint32_t cache_start_layer =
                    (page_cache_any && cache_start_chunk > page_first_seq)
                        ? static_cast<uint32_t>(cache_start_chunk - page_first_seq)
                        : 0u;
                const tat_shelf::Status wst = ssd_shelf_.write_page_all_layers(
                    static_cast<uint32_t>(dense), p_base, page_bytes_, page_cache_any, cache_start_layer);
                if (!wst.ok()) {
                    sync_ssd_write_stats(before);
                    ssd_shelf_.close();
                    if (!cfg_.keep_ssd_file && !ssd_path_wide_.empty()) {
                        ::DeleteFileW(ssd_path_wide_.c_str());
                        ssd_file_created_ = false;
                    }
                    failed_ = true;
                    err = "ShelfTiered::store_page: SSD spill write_page_all_layers failed at dense=" +
                          std::to_string(dense) + " (" +
                          std::string(tat_shelf::error_code_name(wst.code)) + "): " + wst.message;
                    return false;
                }
            }
            ram_blocks_[b].data.reset();
        }
        sync_ssd_write_stats(before);

        ram_blocks_.clear();
        dense_to_ram_loc_.clear();
        ram_slots_used_  = 0u;
        ram_slots_cap_   = 0u;
        ram_block_bytes_ = 0ull;
        ssd_active_      = true;
        return true;
    }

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
                err = "ShelfTiered::fetch: sink callback returned false at tag=" + std::to_string(tag);
                return false;
            }
            return true;
        }
    }

    void sync_ssd_write_stats(const tat_shelf::ShelfStats & before) const noexcept {
        const tat_shelf::ShelfStats & after = ssd_shelf_.stats();
        stats_.ssd_chunks_written         += (after.writes - before.writes);
        stats_.ssd_logical_bytes_written  += (after.logical_bytes_written - before.logical_bytes_written);
        stats_.ssd_physical_bytes_written += (after.physical_bytes_written - before.physical_bytes_written);
        stats_.ram_evictions              += (after.ram_evictions - before.ram_evictions);
    }

    void sync_ssd_read_stats(
        const tat_shelf::ShelfStats & before,
        bool count_as_public_fetch,
        int n_req,
        double pure_fetch_sec,
        double ssd_wait_sec
    ) const noexcept {
        const tat_shelf::ShelfStats & after = ssd_shelf_.stats();
        // Always record real checksum failures (0 on healthy audit/restore reads).
        stats_.checksum_failures       += (after.checksum_failures - before.checksum_failures);

        if (count_as_public_fetch) {
            ++stats_.fetch_calls;
            stats_.fetch_requests         += static_cast<uint64_t>(n_req);
            stats_.ram_hits               += (after.ram_hits - before.ram_hits);
            stats_.coalesced_hits         += (after.coalesced_hits - before.coalesced_hits);
            stats_.ssd_reads              += (after.ssd_reads - before.ssd_reads);
            stats_.ssd_physical_bytes_read += (after.physical_ssd_bytes_read - before.physical_ssd_bytes_read);
            stats_.ram_logical_bytes_read += (after.logical_bytes_served_ram - before.logical_bytes_served_ram);
            stats_.ssd_logical_bytes_read += (after.logical_bytes_served_ssd - before.logical_bytes_served_ssd);
            stats_.ram_evictions          += (after.ram_evictions - before.ram_evictions);
            stats_.checksum_verified      += (after.checksum_verified - before.checksum_verified);
            stats_.checksum_retries       += (after.checksum_retries - before.checksum_retries);
            stats_.fetch_seconds          += pure_fetch_sec;
            stats_.ssd_read_seconds       += ssd_wait_sec;
        }
    }

    template <typename Sink>
    bool fetch_internal(
        const FetchReq * req,
        int n,
        Sink && sink,
        bool count_as_public_fetch,
        bool cache_in_ram,
        std::string & err
    ) const {
        if (!initialized_ || failed_) {
            err = "ShelfTiered::fetch: shelf not initialized or in failed state";
            return false;
        }
        if (n < 0 || (n > 0 && req == nullptr)) {
            err = "ShelfTiered::fetch: invalid req/n (" + std::to_string(n) + ")";
            return false;
        }
        if (n == 0) {
            if (count_as_public_fetch) {
                ++stats_.fetch_calls;
            }
            return true;
        }

        const auto t_start = std::chrono::steady_clock::now();

        // Fail closed upfront if ANY request names an invalid layer_slot or unstored page_id.
        std::vector<uint32_t> dense_slots(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            if (req[i].layer_slot >= n_layers_) {
                err = "ShelfTiered::fetch: layer_slot out of range: " +
                      std::to_string(req[i].layer_slot) + " >= " + std::to_string(n_layers_);
                return false;
            }
            const auto it = page_to_dense_.find(req[i].page_id);
            if (it == page_to_dense_.end()) {
                err = "ShelfTiered::fetch: missing page_id=" + std::to_string(req[i].page_id);
                return false;
            }
            dense_slots[static_cast<size_t>(i)] = static_cast<uint32_t>(it->second);
        }

        if (!ssd_active_) {
            double sink_sec = 0.0;
            for (int i = 0; i < n; ++i) {
                const uint8_t * page_base = ram_block_page_ptr_by_dense(dense_slots[static_cast<size_t>(i)]);
                if (!page_base) {
                    err = "ShelfTiered::fetch: internal null RAM block pointer";
                    return false;
                }
                const uint8_t * base  = page_base + static_cast<size_t>(req[i].layer_slot) * layer_kv_bytes_;
                const uint8_t * k_ptr = base;
                const uint8_t * v_ptr = base + k_page_bytes_;
                const auto t_sk0 = std::chrono::steady_clock::now();
                const bool sk_ok = invoke_sink(sink, req[i].tag, k_ptr, v_ptr, err);
                sink_sec += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_sk0).count();
                if (!sk_ok) {
                    return false;
                }
            }
            if (count_as_public_fetch) {
                const double dt = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - t_start).count();
                const double pure_dt = (std::max)(0.0, dt - sink_sec);
                ++stats_.fetch_calls;
                stats_.fetch_requests         += static_cast<uint64_t>(n);
                stats_.ram_hits               += static_cast<uint64_t>(n);
                stats_.ram_logical_bytes_read +=
                    static_cast<uint64_t>(n) * static_cast<uint64_t>(layer_kv_bytes_);
                stats_.fetch_seconds          += pure_dt;
            }
            return true;
        }

        // SSD-tiered path via tat_shelf::PageShelf: RAM hits queued first, SSD reads streamed on IOCP.
        std::vector<tat_shelf::PageKey> keys;
        keys.reserve(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            keys.push_back(tat_shelf::PageKey{req[i].layer_slot, dense_slots[static_cast<size_t>(i)]});
        }

        const tat_shelf::ShelfStats before = ssd_shelf_.stats();
        const tat_shelf::Status bst = ssd_shelf_.begin_read_batch(keys, cache_in_ram, count_as_public_fetch);
        if (!bst.ok()) {
            const double dt = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - t_start).count();
            sync_ssd_read_stats(before, count_as_public_fetch, n, dt, 0.0);
            err = "ShelfTiered::fetch: begin_read_batch failed (" +
                  std::string(tat_shelf::error_code_name(bst.code)) + "): " + bst.message;
            return false;
        }

        // Guarantees immediate `cancel_read_batch()` if `sink` throws a C++ exception,
        // while ensuring 0 calls on normal completion and strictly 1 call on error paths.
        struct BatchCancelGuard {
            tat_shelf::PageShelf & sh;
            bool armed = true;
            void cancel_now() noexcept {
                if (armed) {
                    armed = false;
                    sh.cancel_read_batch();
                }
            }
            void disarm() noexcept {
                armed = false;
            }
            ~BatchCancelGuard() noexcept {
                cancel_now();
            }
        } batch_guard{ssd_shelf_, true};

        int delivered = 0;
        double ssd_wait_sec = 0.0;
        double sink_sec = 0.0;
        for (;;) {
            tat_shelf::ReadItem item;
            bool has_item = false;
            const auto t_step0 = std::chrono::steady_clock::now();
            const tat_shelf::Status nst = ssd_shelf_.next_completed(item, has_item);
            const auto t_step1 = std::chrono::steady_clock::now();
            if (!nst.ok()) {
                batch_guard.cancel_now();
                const double dt = (std::max)(0.0, std::chrono::duration<double>(t_step1 - t_start).count() - sink_sec);
                sync_ssd_read_stats(before, count_as_public_fetch, n, dt, ssd_wait_sec);
                err = "ShelfTiered::fetch: next_completed failed (" +
                      std::string(tat_shelf::error_code_name(nst.code)) + "): " + nst.message;
                return false;
            }
            if (!has_item) {
                batch_guard.disarm();
                break;
            }
            if (!item.from_ram && !item.coalesced) {
                ssd_wait_sec += std::chrono::duration<double>(t_step1 - t_step0).count();
            }
            if (!item.status.ok()) {
                batch_guard.cancel_now();
                const double dt = (std::max)(0.0, std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - t_start).count() - sink_sec);
                sync_ssd_read_stats(before, count_as_public_fetch, n, dt, ssd_wait_sec);
                const uint32_t orig_pid = (item.request_index < static_cast<size_t>(n))
                    ? req[item.request_index].page_id : 0u;
                err = "ShelfTiered::fetch: chunk read failed at layer=" +
                      std::to_string(item.key.layer) + " page_id=" + std::to_string(orig_pid) +
                      " (" + std::string(tat_shelf::error_code_name(item.status.code)) + "): " +
                      item.status.message;
                return false;
            }
            if (item.request_index >= static_cast<size_t>(n) ||
                !item.data || item.data->size() != layer_kv_bytes_) {
                batch_guard.cancel_now();
                const double dt = (std::max)(0.0, std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - t_start).count() - sink_sec);
                sync_ssd_read_stats(before, count_as_public_fetch, n, dt, ssd_wait_sec);
                err = "ShelfTiered::fetch: internal invalid ReadItem payload";
                return false;
            }

            const uint8_t * base  = item.data->data();
            const uint8_t * k_ptr = base;
            const uint8_t * v_ptr = base + k_page_bytes_;
            const auto t_sk0 = std::chrono::steady_clock::now();
            const bool sk_ok = invoke_sink(sink, req[item.request_index].tag, k_ptr, v_ptr, err);
            sink_sec += std::chrono::duration<double>(std::chrono::steady_clock::now() - t_sk0).count();
            if (!sk_ok) {
                batch_guard.cancel_now();
                const double dt = (std::max)(0.0, std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - t_start).count() - sink_sec);
                sync_ssd_read_stats(before, count_as_public_fetch, n, dt, ssd_wait_sec);
                return false;
            }
            ++delivered;
        }

        const double dt = (std::max)(0.0, std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t_start).count() - sink_sec);
        sync_ssd_read_stats(before, count_as_public_fetch, n, dt, ssd_wait_sec);
        if (delivered != n) {
            err = "ShelfTiered::fetch: incomplete delivery: delivered=" +
                  std::to_string(delivered) + " expected=" + std::to_string(n);
            return false;
        }
        return true;
    }

    uint32_t n_layers_            = 0u;
    uint32_t page_tokens_         = 0u;
    uint32_t k_row_bytes_         = 0u;
    uint32_t v_row_bytes_         = 0u;
    size_t   k_page_bytes_        = 0u;
    size_t   v_page_bytes_        = 0u;
    size_t   layer_kv_bytes_      = 0u;
    size_t   page_bytes_          = 0u;
    uint32_t ssd_slot_bytes_      = 0u;
    uint64_t physical_page_bytes_ = 0ull;
    size_t   reserve_pages_       = 0u;

    ShelfTieredConfig cfg_{};
    std::wstring      ssd_path_wide_;

    std::vector<uint32_t>                  stored_page_ids_;
    std::unordered_map<uint32_t, size_t>   page_to_dense_;
    std::vector<RamBlock>                  ram_blocks_;
    std::vector<RamLoc>                    dense_to_ram_loc_;
    size_t                                 ram_slots_used_  = 0u;
    size_t                                 ram_slots_cap_   = 0u;
    uint64_t                               ram_block_bytes_ = 0ull;

    mutable tat_shelf::PageShelf           ssd_shelf_;
    size_t                                 ssd_cap_pages_    = 0u;
    bool                                   ssd_active_       = false;
    bool                                   ssd_file_created_ = false;
    bool                                   read_only_        = false;
    bool                                   initialized_      = false;
    bool                                   failed_           = false;

    mutable ShelfTieredStats               stats_{};
};

}  // namespace x15_mini
