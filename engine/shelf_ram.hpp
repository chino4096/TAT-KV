#pragma once

// Mini-engine Stage 1: Flat Host RAM Page Shelf (`shelf_ram.hpp`)
//
// Pure C++17 (no llama.h / ggml.h / Win32 dependency) so it can be unit-tested
// independently in `--self-test`.
//
// Physical memory layout:
//   Chunked host RAM storage growing lazily in fixed 256-page chunks (`kChunkPages = 256`):
//     slot_idx = page_to_slot_[page_id]
//     chunk_idx = slot_idx / kChunkPages, in_chunk = slot_idx % kChunkPages
//     ptr = chunks_[chunk_idx].data() + in_chunk * page_bytes
//   No upfront multi-GiB reservation at `init()` — chunks are allocated strictly on demand
//   so 520K-token runs never spike RSS before graduation, and `page_ptr(page_id)` stays stable
//   forever across growth (zero reallocation memcpy).
//   Inside each page (`page_bytes = n_layers * layer_kv_bytes`):
//     For layer slot `ls in [0, n_layers)` (ordered by ascending attention layer ID, e.g. 3,7,...,63):
//       K rows: `page_tokens * k_row_bytes` (e.g. 64 * 576 = 36,864 B, logical token order 0..63)
//       V rows: `page_tokens * v_row_bytes` (e.g. 64 * 576 = 36,864 B, logical token order 0..63)
//   Total for Qwen3.5 (16 attn layers, 64 tok/page, Q4_0 576 B/tok):
//     1 layer = 73,728 B, 1 page = 1,179,648 B (~1.125 MiB), 1 chunk (256 pages) = ~288 MiB.
//
// Deterministic shelf fingerprint (`compute_ordered_hash`):
//   Feeds stored page payloads in strictly ascending `page_id` order into a caller-provided
//   incremental hash callback (`update(const uint8_t * ptr, size_t len)`), producing one
//   insertion-order-independent SHA-256 across the entire shelf.

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

namespace x15_mini {

class ShelfRam {
public:
    static constexpr size_t kChunkPages = 256u;

    ShelfRam() = default;

    bool init(
        uint32_t n_layers,
        uint32_t page_tokens,
        uint32_t k_row_bytes,
        uint32_t v_row_bytes,
        size_t reserve_pages,
        std::string & err
    ) {
        if (n_layers == 0u || page_tokens == 0u || k_row_bytes == 0u || v_row_bytes == 0u) {
            err = "ShelfRam::init: geometry dimensions must all be > 0";
            return false;
        }
        const uint64_t k_page_u64 = static_cast<uint64_t>(page_tokens) * static_cast<uint64_t>(k_row_bytes);
        const uint64_t v_page_u64 = static_cast<uint64_t>(page_tokens) * static_cast<uint64_t>(v_row_bytes);
        const uint64_t layer_u64 = k_page_u64 + v_page_u64;
        const uint64_t page_u64 = static_cast<uint64_t>(n_layers) * layer_u64;
        if (page_u64 == 0ull || page_u64 > static_cast<uint64_t>((std::numeric_limits<size_t>::max)())) {
            err = "ShelfRam::init: page_bytes overflow";
            return false;
        }
        const uint64_t chunk_u64 = static_cast<uint64_t>(kChunkPages) * page_u64;
        if (chunk_u64 == 0ull || chunk_u64 > static_cast<uint64_t>((std::numeric_limits<size_t>::max)())) {
            err = "ShelfRam::init: chunk_bytes overflow";
            return false;
        }

        n_layers_ = n_layers;
        page_tokens_ = page_tokens;
        k_row_bytes_ = k_row_bytes;
        v_row_bytes_ = v_row_bytes;
        k_page_bytes_ = static_cast<size_t>(k_page_u64);
        v_page_bytes_ = static_cast<size_t>(v_page_u64);
        layer_kv_bytes_ = static_cast<size_t>(layer_u64);
        page_bytes_ = static_cast<size_t>(page_u64);
        chunk_bytes_ = static_cast<size_t>(chunk_u64);

        chunks_.clear();
        stored_page_ids_.clear();
        page_to_slot_.clear();

        // Reserve ONLY lightweight index metadata (never pre-allocate page payload chunks!).
        if (reserve_pages > 0u) {
            const size_t est_chunks = (reserve_pages + kChunkPages - 1u) / kChunkPages;
            chunks_.reserve(est_chunks);
            stored_page_ids_.reserve(reserve_pages);
            page_to_slot_.reserve(reserve_pages);
        }
        return true;
    }

    uint32_t n_layers() const noexcept { return n_layers_; }
    uint32_t page_tokens() const noexcept { return page_tokens_; }
    uint32_t k_row_bytes() const noexcept { return k_row_bytes_; }
    uint32_t v_row_bytes() const noexcept { return v_row_bytes_; }
    size_t k_page_bytes() const noexcept { return k_page_bytes_; }
    size_t v_page_bytes() const noexcept { return v_page_bytes_; }
    size_t layer_kv_bytes() const noexcept { return layer_kv_bytes_; }
    size_t page_bytes() const noexcept { return page_bytes_; }
    size_t chunk_count() const noexcept { return chunks_.size(); }
    uint64_t allocated_bytes() const noexcept {
        return static_cast<uint64_t>(chunks_.size()) * static_cast<uint64_t>(chunk_bytes_);
    }

    size_t stored_page_count() const noexcept { return stored_page_ids_.size(); }
    uint64_t stored_bytes() const noexcept {
        return static_cast<uint64_t>(stored_page_ids_.size()) * static_cast<uint64_t>(page_bytes_);
    }
    const std::vector<uint32_t> & stored_page_ids() const noexcept { return stored_page_ids_; }

    bool has_page(uint32_t page_id) const noexcept {
        return page_to_slot_.find(page_id) != page_to_slot_.end();
    }

    // Byte offset of layer `layer_slot` K/V inside a single page buffer of size `page_bytes()`.
    size_t layer_k_offset_in_page(uint32_t layer_slot) const noexcept {
        return static_cast<size_t>(layer_slot) * layer_kv_bytes_;
    }

    size_t layer_v_offset_in_page(uint32_t layer_slot) const noexcept {
        return static_cast<size_t>(layer_slot) * layer_kv_bytes_ + k_page_bytes_;
    }

    // Store one complete page buffer (`len == page_bytes()`). Rejects duplicate `page_id` fail-closed.
    bool store_page(uint32_t page_id, const uint8_t * page_data, size_t len, std::string & err) {
        if (page_bytes_ == 0u) {
            err = "ShelfRam::store_page: shelf not initialized";
            return false;
        }
        if (!page_data || len != page_bytes_) {
            err = "ShelfRam::store_page: invalid length=" + std::to_string(len) +
                  " expected=" + std::to_string(page_bytes_);
            return false;
        }
        if (page_to_slot_.find(page_id) != page_to_slot_.end()) {
            err = "ShelfRam::store_page: duplicate eviction of page_id=" + std::to_string(page_id);
            return false;
        }
        const size_t slot_idx = stored_page_ids_.size();
        const size_t chunk_idx = slot_idx / kChunkPages;
        const size_t in_chunk = slot_idx % kChunkPages;
        if (chunk_idx >= chunks_.size()) {
            chunks_.emplace_back(chunk_bytes_);
        }
        std::memcpy(chunks_[chunk_idx].data() + in_chunk * page_bytes_, page_data, page_bytes_);
        stored_page_ids_.push_back(page_id);
        page_to_slot_.emplace(page_id, slot_idx);
        return true;
    }

    const uint8_t * page_ptr(uint32_t page_id) const noexcept {
        const auto it = page_to_slot_.find(page_id);
        if (it == page_to_slot_.end()) {
            return nullptr;
        }
        const size_t slot_idx = it->second;
        const size_t chunk_idx = slot_idx / kChunkPages;
        const size_t in_chunk = slot_idx % kChunkPages;
        return chunks_[chunk_idx].data() + in_chunk * page_bytes_;
    }

    bool read_page(uint32_t page_id, uint8_t * dst, size_t len, std::string & err) const {
        if (!dst || len != page_bytes_) {
            err = "ShelfRam::read_page: invalid destination buffer len=" + std::to_string(len) +
                  " expected=" + std::to_string(page_bytes_);
            return false;
        }
        const uint8_t * src = page_ptr(page_id);
        if (!src) {
            err = "ShelfRam::read_page: page_id=" + std::to_string(page_id) + " not in shelf";
            return false;
        }
        std::memcpy(dst, src, page_bytes_);
        return true;
    }

    bool verify_page_bytes(
        uint32_t page_id,
        const uint8_t * expected_data,
        size_t len,
        std::string & err
    ) const {
        if (!expected_data || len != page_bytes_) {
            err = "ShelfRam::verify_page_bytes: invalid length=" + std::to_string(len) +
                  " expected=" + std::to_string(page_bytes_);
            return false;
        }
        const uint8_t * stored = page_ptr(page_id);
        if (!stored) {
            err = "ShelfRam::verify_page_bytes: page_id=" + std::to_string(page_id) + " not in shelf";
            return false;
        }
        if (std::memcmp(stored, expected_data, page_bytes_) != 0) {
            // Find exact first mismatch offset for clear diagnostics.
            size_t first_diff = 0u;
            while (first_diff < page_bytes_ && stored[first_diff] == expected_data[first_diff]) {
                first_diff++;
            }
            const size_t layer_slot = (layer_kv_bytes_ > 0u) ? (first_diff / layer_kv_bytes_) : 0u;
            const size_t rem = (layer_kv_bytes_ > 0u) ? (first_diff % layer_kv_bytes_) : 0u;
            const bool is_v = (rem >= k_page_bytes_);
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

    // Feed all stored pages in strictly ascending `page_id` order to `update_fn(ptr, len)`.
    template <typename UpdateFn>
    bool for_each_page_sorted_asc(UpdateFn && update_fn, std::string & err) const {
        std::vector<uint32_t> sorted_ids = stored_page_ids_;
        std::sort(sorted_ids.begin(), sorted_ids.end());
        for (uint32_t pid : sorted_ids) {
            const uint8_t * ptr = page_ptr(pid);
            if (!ptr) {
                err = "ShelfRam::for_each_page_sorted_asc: internal missing page_id=" + std::to_string(pid);
                return false;
            }
            if (!update_fn(pid, ptr, page_bytes_)) {
                err = "ShelfRam::for_each_page_sorted_asc: hash callback failed at page_id=" + std::to_string(pid);
                return false;
            }
        }
        return true;
    }

private:
    uint32_t n_layers_ = 0u;
    uint32_t page_tokens_ = 0u;
    uint32_t k_row_bytes_ = 0u;
    uint32_t v_row_bytes_ = 0u;
    size_t k_page_bytes_ = 0u;
    size_t v_page_bytes_ = 0u;
    size_t layer_kv_bytes_ = 0u;
    size_t page_bytes_ = 0u;
    size_t chunk_bytes_ = 0u;

    std::vector<std::vector<uint8_t>> chunks_;
    std::vector<uint32_t> stored_page_ids_;
    std::unordered_map<uint32_t, size_t> page_to_slot_;
};

// Pure synthetic unit tests for `ShelfRam` (invoked by `mini_engine --self-test`).
inline bool run_shelf_ram_self_tests(std::string & err) {
    // Test 1: Flat array store, readback, 1-byte tamper detection, duplicate fail-closed,
    // and insertion-order-independent ascending page-order fingerprint.
    ShelfRam s1;
    ShelfRam s2;
    if (!s1.init(/*n_layers=*/4u, /*page_tokens=*/64u, /*k_rb=*/576u, /*v_rb=*/576u, 4u, err) ||
        !s2.init(/*n_layers=*/4u, /*page_tokens=*/64u, /*k_rb=*/576u, /*v_rb=*/576u, 4u, err)) {
        return false;
    }
    const size_t pbytes = s1.page_bytes();
    if (pbytes != 4u * 64u * (576u + 576u)) {
        err = "shelf selftest: page_bytes formula mismatch";
        return false;
    }
    auto make_page = [&](uint32_t pid) {
        std::vector<uint8_t> buf(pbytes);
        for (size_t i = 0; i < pbytes; i++) {
            buf[i] = static_cast<uint8_t>((pid * 37u + i * 13u + 7u) & 0xFFu);
        }
        return buf;
    };
    const auto p3 = make_page(3u);
    const auto p7 = make_page(7u);
    const auto p2 = make_page(2u);

    // Insert in opposite orders into s1 and s2
    if (!s1.store_page(7u, p7.data(), p7.size(), err) ||
        !s1.store_page(2u, p2.data(), p2.size(), err) ||
        !s1.store_page(3u, p3.data(), p3.size(), err)) {
        return false;
    }
    if (!s2.store_page(2u, p2.data(), p2.size(), err) ||
        !s2.store_page(3u, p3.data(), p3.size(), err) ||
        !s2.store_page(7u, p7.data(), p7.size(), err)) {
        return false;
    }

    // Duplicate store MUST fail closed
    std::string tmp_err;
    if (s1.store_page(3u, p3.data(), p3.size(), tmp_err)) {
        err = "shelf selftest: accepted duplicate page_id store";
        return false;
    }

    // Exact readback & verify
    std::vector<uint8_t> rb(pbytes);
    if (!s1.read_page(3u, rb.data(), rb.size(), err) || rb != p3) {
        err = "shelf selftest: read_page mismatch";
        return false;
    }
    if (!s1.verify_page_bytes(3u, p3.data(), p3.size(), err)) {
        return false;
    }
    // 1-byte tamper MUST fail closed
    auto p3_bad = p3;
    p3_bad[s1.layer_v_offset_in_page(2u) + 17u] ^= 0x01u;
    if (s1.verify_page_bytes(3u, p3_bad.data(), p3_bad.size(), tmp_err)) {
        err = "shelf selftest: missed 1-byte tamper";
        return false;
    }

    // Sorted ascending stream MUST produce identical byte sequence regardless of insertion order
    std::vector<uint8_t> stream1;
    std::vector<uint8_t> stream2;
    std::vector<uint32_t> order1;
    auto collect = [](std::vector<uint8_t> & dst, std::vector<uint32_t> * ids) {
        return [&dst, ids](uint32_t pid, const uint8_t * ptr, size_t len) -> bool {
            if (ids) ids->push_back(pid);
            dst.insert(dst.end(), ptr, ptr + len);
            return true;
        };
    };
    if (!s1.for_each_page_sorted_asc(collect(stream1, &order1), err) ||
        !s2.for_each_page_sorted_asc(collect(stream2, nullptr), err)) {
        return false;
    }
    if (order1 != (std::vector<uint32_t>{2u, 3u, 7u}) || stream1 != stream2) {
        err = "shelf selftest: sorted ascending fingerprint stream mismatch";
        return false;
    }

    // Test 2 (Stage 3 Fix #7): Lazy 256-page chunked growth — 0 bytes allocated at init()
    // even with large `reserve_pages`, stable `page_ptr` across chunk boundary (>256 pages),
    // and exact readback across chunks.
    {
        ShelfRam chunked;
        if (!chunked.init(/*n_layers=*/2u, /*page_tokens=*/4u, /*k_rb=*/18u, /*v_rb=*/18u,
                          /*reserve_pages=*/1000u, err)) {
            err = "shelf selftest chunked init: " + err;
            return false;
        }
        if (chunked.chunk_count() != 0u || chunked.allocated_bytes() != 0ull || chunked.stored_bytes() != 0ull) {
            err = "shelf selftest chunked: init() must not pre-allocate page payload chunks";
            return false;
        }
        const size_t c_pbytes = chunked.page_bytes();
        auto mk_small = [&](uint32_t pid) {
            std::vector<uint8_t> b(c_pbytes);
            for (size_t i = 0; i < c_pbytes; i++) {
                b[i] = static_cast<uint8_t>((pid * 19u + i * 7u + 3u) & 0xFFu);
            }
            return b;
        };
        const auto sp0 = mk_small(0u);
        if (!chunked.store_page(0u, sp0.data(), sp0.size(), err)) {
            err = "shelf selftest chunked store 0: " + err;
            return false;
        }
        const uint8_t * p0_ptr_before = chunked.page_ptr(0u);
        if (!p0_ptr_before || chunked.chunk_count() != 1u) {
            err = "shelf selftest chunked: expected 1 chunk after first page";
            return false;
        }
        for (uint32_t pid = 1u; pid < 300u; pid++) {
            const auto sp = mk_small(pid);
            if (!chunked.store_page(pid, sp.data(), sp.size(), err)) {
                err = "shelf selftest chunked store " + std::to_string(pid) + ": " + err;
                return false;
            }
        }
        if (chunked.chunk_count() != 2u || chunked.stored_page_count() != 300u ||
            chunked.stored_bytes() != 300ull * static_cast<uint64_t>(c_pbytes) ||
            chunked.allocated_bytes() != 2ull * static_cast<uint64_t>(ShelfRam::kChunkPages) * static_cast<uint64_t>(c_pbytes)) {
            err = "shelf selftest chunked: chunk count or byte accounting mismatch across 256-page boundary";
            return false;
        }
        if (chunked.page_ptr(0u) != p0_ptr_before) {
            err = "shelf selftest chunked: page_ptr(0) invalidated across chunk growth";
            return false;
        }
        const uint32_t check_pids[] = {0u, 255u, 256u, 299u};
        for (uint32_t pid : check_pids) {
            const auto sp = mk_small(pid);
            if (!chunked.verify_page_bytes(pid, sp.data(), sp.size(), err)) {
                err = "shelf selftest chunked verify pid=" + std::to_string(pid) + ": " + err;
                return false;
            }
        }
    }
    return true;
}

}  // namespace x15_mini
