#pragma once

// Batched GPU H2D Transfer Writer (`gpu_batch_writer.hpp`, namespace `x15_copy`)
//
//
// Thread-safety:
//   NOT thread-safe. All methods (`init`, `put`, `reserve`, `commit`, `flush`,
//   `has_pending`, `staging_is_pinned`, `stats`, and destruction) MUST be called
//   from a single thread.
//
// Stream ordering note for callers:
//   `GpuBatchWriter` owns a dedicated `ggml_backend_t` created via
//   `ggml_backend_dev_init(dev, nullptr)`. On GPU backends (e.g. ROCm0/HIP),
//   this backend uses its own async stream separate from compute backends.
//   Therefore:
//     1. Before `put()`/`commit()` overwrites GPU tensor regions recently read
//        by a compute backend, the caller must ensure compute has synchronized.
//     2. Before launching compute that reads the written tensor regions, the
//        caller MUST call `flush()` and verify `!has_pending()`.
//
// Public ggml APIs used:
//   `ggml_backend_dev_init`, `ggml_backend_dev_buffer_type`,
//   `ggml_backend_dev_host_buffer_type`, `ggml_backend_buft_is_host`,
//   `ggml_backend_buft_get_device`, `ggml_backend_buft_alloc_buffer`,
//   `ggml_backend_buffer_get_base`, `ggml_backend_buffer_get_size`,
//   `ggml_backend_buffer_get_type`, `ggml_backend_buffer_is_host`,
//   `ggml_backend_buffer_free`, `ggml_backend_tensor_set_async`,
//   `ggml_backend_synchronize`, `ggml_backend_free`, `ggml_nbytes`.

#include <ggml.h>
#include <ggml-backend.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <string>
#include <vector>

namespace x15_copy {

class GpuBatchWriter {
public:
    struct Stats {
        uint64_t puts = 0;
        uint64_t flushes = 0;
        uint64_t bytes = 0;
        double put_seconds = 0.0;
        double flush_seconds = 0.0;
    };

    GpuBatchWriter() = default;
    GpuBatchWriter(const GpuBatchWriter &) = delete;
    GpuBatchWriter & operator=(const GpuBatchWriter &) = delete;
    GpuBatchWriter(GpuBatchWriter &&) = delete;
    GpuBatchWriter & operator=(GpuBatchWriter &&) = delete;

    // Initialize a dedicated backend on `dev` and allocate a staging buffer of
    // `staging_bytes` bytes. Attempts device-pinned host memory first via
    // `ggml_backend_dev_host_buffer_type(dev)`; falls back to ordinary host RAM
    // if unavailable (in which case `staging_is_pinned()` returns false).
    // Calling `init` more than once fails without disturbing the active state.
    bool init(ggml_backend_dev_t dev, size_t staging_bytes, std::string & err) {
        err.clear();
        if (initialized_) {
            err = "GpuBatchWriter::init: already initialized";
            return false;
        }
        if (dev == nullptr) {
            err = "GpuBatchWriter::init: device is null";
            return false;
        }
        if (staging_bytes == 0u) {
            err = "GpuBatchWriter::init: staging_bytes must be > 0";
            return false;
        }

        ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
        if (be == nullptr) {
            err = "GpuBatchWriter::init: ggml_backend_dev_init failed";
            return false;
        }

        ggml_backend_buffer_type_t dev_buft = ggml_backend_dev_buffer_type(dev);
        const bool dev_is_host = (dev_buft != nullptr) && ggml_backend_buft_is_host(dev_buft);

        ggml_backend_buffer_t hbuf = nullptr;
        uint8_t * base = nullptr;
        bool pinned = false;

        // Try device-specific pinned host buffer type (e.g. ROCm_Host).
        // Skip if `host_buft` is null, equals the device's own buffer type, or is not host-accessible.
        ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(dev);
        if (host_buft != nullptr && host_buft != dev_buft && ggml_backend_buft_is_host(host_buft)) {
            ggml_backend_buffer_t cand = ggml_backend_buft_alloc_buffer(host_buft, staging_bytes);
            if (cand != nullptr) {
                void * cand_base = ggml_backend_buffer_get_base(cand);
                const size_t cand_size = ggml_backend_buffer_get_size(cand);
                if (cand_base != nullptr && cand_size >= staging_bytes && ggml_backend_buffer_is_host(cand)) {
                    hbuf = cand;
                    base = static_cast<uint8_t *>(cand_base);
                    pinned = true;
                } else {
                    ggml_backend_buffer_free(cand);
                }
            }
        }

        // Fallback to ordinary host RAM if pinned host buffer could not be obtained.
        std::vector<uint8_t> fallback;
        if (base == nullptr) {
            try {
                fallback.resize(staging_bytes);
            } catch (const std::bad_alloc &) {
                ggml_backend_free(be);
                err = "GpuBatchWriter::init: out of host memory allocating fallback staging buffer";
                return false;
            }
            base = fallback.data();
            pinned = false;
        }

        dev_ = dev;
        dev_is_host_ = dev_is_host;
        backend_ = be;
        staging_buf_ = hbuf;
        staging_fallback_ = std::move(fallback);
        if (!pinned) {
            base = staging_fallback_.data();
        }
        staging_base_ = base;
        staging_bytes_ = staging_bytes;
        staging_pinned_ = pinned;
        inflight_.clear();
        reserved_.clear();
        stats_ = Stats{};
        initialized_ = true;
        return true;
    }

    // Copy `n` bytes from `src` into the staging buffer and enqueue an async H2D
    // transfer into `t` at byte offset `dst_off`. After returning true, the caller
    // may immediately overwrite `src`. Automatically flushes prior in-flight copies
    // if staging space is insufficient; active uncommitted reservations are preserved.
    bool put(ggml_tensor * t, size_t dst_off, const void * src, size_t n, std::string & err) {
        err.clear();
        if (!initialized_) {
            err = "GpuBatchWriter::put: not initialized";
            return false;
        }
        if (src == nullptr) {
            err = "GpuBatchWriter::put: src is null";
            return false;
        }
        if (!validate_target_and_size(t, dst_off, n, "put", err)) {
            return false;
        }

        size_t off = 0u;
        if (!acquire_staging_offset(n, "put", off, err)) {
            return false;
        }

        const auto t0 = std::chrono::steady_clock::now();
        uint8_t * dst_stage = staging_base_ + off;
        std::memcpy(dst_stage, src, n);
        ggml_backend_tensor_set_async(backend_, t, dst_stage, dst_off, n);
        const auto t1 = std::chrono::steady_clock::now();

        insert_inflight_coalesced(off, n);
        stats_.puts += 1u;
        stats_.bytes += static_cast<uint64_t>(n);
        stats_.put_seconds += std::chrono::duration<double>(t1 - t0).count();
        return true;
    }

    // Reserve `n` contiguous bytes in the staging buffer so the caller can write
    // directly into staging memory before calling `commit()`. Reserved ranges are
    // NOT reclaimed by `flush()` until committed. Automatically flushes in-flight
    // transfers if needed to make room. Returns nullptr on error with `err` set.
    uint8_t * reserve(size_t n, std::string & err) {
        err.clear();
        if (!initialized_) {
            err = "GpuBatchWriter::reserve: not initialized";
            return nullptr;
        }
        if (n == 0u) {
            err = "GpuBatchWriter::reserve: size n must be > 0";
            return nullptr;
        }
        if (n > staging_bytes_) {
            err = "GpuBatchWriter::reserve: size n (" + std::to_string(n) +
                  ") exceeds staging_bytes (" + std::to_string(staging_bytes_) + ")";
            return nullptr;
        }

        size_t off = 0u;
        if (!acquire_staging_offset(n, "reserve", off, err)) {
            return nullptr;
        }

        insert_reserved_sorted(off, n);
        return staging_base_ + off;
    }

    // Submit a previously reserved staging slice `[reserved, reserved + n)` to
    // tensor `t` at `dst_off` via async H2D transfer. Requires an exact match with
    // an active `reserve(n)` allocation. On validation error, the reservation is
    // left intact so the caller is not left with a dangling pointer.
    bool commit(ggml_tensor * t, size_t dst_off, const uint8_t * reserved, size_t n, std::string & err) {
        err.clear();
        if (!initialized_) {
            err = "GpuBatchWriter::commit: not initialized";
            return false;
        }
        if (reserved == nullptr) {
            err = "GpuBatchWriter::commit: reserved pointer is null";
            return false;
        }
        if (!validate_target_and_size(t, dst_off, n, "commit", err)) {
            return false;
        }

        // Check pointer lies within [staging_base_, staging_base_ + staging_bytes_) without UB.
        const uintptr_t base_addr = reinterpret_cast<uintptr_t>(staging_base_);
        const uintptr_t ptr_addr = reinterpret_cast<uintptr_t>(reserved);
        if (ptr_addr < base_addr || (ptr_addr - base_addr) >= staging_bytes_) {
            err = "GpuBatchWriter::commit: pointer is outside staging buffer";
            return false;
        }
        const size_t off = static_cast<size_t>(ptr_addr - base_addr);

        size_t res_idx = reserved_.size();
        for (size_t i = 0; i < reserved_.size(); ++i) {
            if (reserved_[i].off == off) {
                if (reserved_[i].len != n) {
                    err = "GpuBatchWriter::commit: size mismatch for reservation (got " +
                          std::to_string(n) + ", reserved " + std::to_string(reserved_[i].len) + ")";
                    return false;
                }
                res_idx = i;
                break;
            }
        }
        if (res_idx == reserved_.size()) {
            err = "GpuBatchWriter::commit: pointer does not match an active reservation";
            return false;
        }

        const auto t0 = std::chrono::steady_clock::now();
        ggml_backend_tensor_set_async(backend_, t, reserved, dst_off, n);
        const auto t1 = std::chrono::steady_clock::now();

        reserved_.erase(reserved_.begin() + static_cast<std::ptrdiff_t>(res_idx));
        insert_inflight_coalesced(off, n);
        stats_.puts += 1u;
        stats_.bytes += static_cast<uint64_t>(n);
        stats_.put_seconds += std::chrono::duration<double>(t1 - t0).count();
        return true;
    }

    // Wait until all submitted async transfers reach the device and release their
    // staging space. Uncommitted `reserve()` slices remain untouched.
    bool flush(std::string & err) {
        err.clear();
        if (!initialized_) {
            err = "GpuBatchWriter::flush: not initialized";
            return false;
        }
        if (inflight_.empty()) {
            return true;
        }
        const auto t0 = std::chrono::steady_clock::now();
        ggml_backend_synchronize(backend_);
        const auto t1 = std::chrono::steady_clock::now();

        inflight_.clear();
        stats_.flushes += 1u;
        stats_.flush_seconds += std::chrono::duration<double>(t1 - t0).count();
        return true;
    }

    // True iff any async transfer submitted by `put()` or `commit()` has not yet
    // been synchronized by `flush()`. Callers must abort before compute if true.
    bool has_pending() const {
        return !inflight_.empty();
    }

    bool staging_is_pinned() const {
        return staging_pinned_;
    }

    const Stats & stats() const {
        return stats_;
    }

    ~GpuBatchWriter() {
        if (backend_ != nullptr && !inflight_.empty()) {
            ggml_backend_synchronize(backend_);
            inflight_.clear();
        }
        if (staging_buf_ != nullptr) {
            ggml_backend_buffer_free(staging_buf_);
            staging_buf_ = nullptr;
        }
        staging_fallback_.clear();
        staging_base_ = nullptr;
        staging_bytes_ = 0u;
        staging_pinned_ = false;
        reserved_.clear();
        if (backend_ != nullptr) {
            ggml_backend_free(backend_);
            backend_ = nullptr;
        }
        dev_ = nullptr;
        initialized_ = false;
    }

private:
    static constexpr size_t kStagingAlign = 64u;

    struct Range {
        size_t off = 0u;
        size_t len = 0u;
        size_t end() const { return off + len; }
    };

    static size_t align_up(size_t v, size_t align) {
        const size_t rem = v % align;
        if (rem == 0u) return v;
        const size_t add = align - rem;
        if (add > (static_cast<size_t>(-1) - v)) return static_cast<size_t>(-1);
        return v + add;
    }

    bool validate_target_and_size(
        ggml_tensor * t,
        size_t dst_off,
        size_t n,
        const char * fn_name,
        std::string & err
    ) const {
        if (t == nullptr) {
            err = std::string("GpuBatchWriter::") + fn_name + ": tensor is null";
            return false;
        }
        if (t->buffer == nullptr) {
            err = std::string("GpuBatchWriter::") + fn_name + ": tensor has null backend buffer";
            return false;
        }
        ggml_backend_buffer_type_t t_buft = ggml_backend_buffer_get_type(t->buffer);
        ggml_backend_dev_t t_dev = (t_buft != nullptr) ? ggml_backend_buft_get_device(t_buft) : nullptr;
        if (t_dev != nullptr && t_dev != dev_) {
            err = std::string("GpuBatchWriter::") + fn_name + ": tensor device mismatch";
            return false;
        }
        if (t_dev == nullptr && !dev_is_host_) {
            err = std::string("GpuBatchWriter::") + fn_name +
                  ": host-only tensor cannot be written by non-host device writer";
            return false;
        }
        if (n == 0u) {
            err = std::string("GpuBatchWriter::") + fn_name + ": size n must be > 0";
            return false;
        }
        if (n > staging_bytes_) {
            err = std::string("GpuBatchWriter::") + fn_name + ": size n (" + std::to_string(n) +
                  ") exceeds staging_bytes (" + std::to_string(staging_bytes_) + ")";
            return false;
        }
        const size_t t_bytes = ggml_nbytes(t);
        if (dst_off > t_bytes || n > (t_bytes - dst_off)) {
            err = std::string("GpuBatchWriter::") + fn_name + ": destination range [" +
                  std::to_string(dst_off) + ", +" + std::to_string(n) +
                  ") exceeds tensor nbytes (" + std::to_string(t_bytes) + ")";
            return false;
        }
        return true;
    }

    // Find a free offset in `[0, staging_bytes_)` disjoint from both `inflight_` and `reserved_`.
    // Prefers 64-byte alignment; only falls back to unaligned placement when `allow_unaligned` is true.
    bool find_free_offset(size_t n, bool allow_unaligned, size_t & out_off) const {
        // Fast path: no active reservations (99%+ of calls).
        if (reserved_.empty()) {
            if (inflight_.empty()) {
                out_off = 0u;
                return true;
            }
            // Fast path: allocate past the highest in-flight offset.
            const size_t tail = inflight_.back().end();
            const size_t aligned = align_up(tail, kStagingAlign);
            if (aligned <= staging_bytes_ && n <= (staging_bytes_ - aligned)) {
                out_off = aligned;
                return true;
            }
            if (allow_unaligned && tail <= staging_bytes_ && n <= (staging_bytes_ - tail)) {
                out_off = tail;
                return true;
            }
            return false;
        }

        // General path: merge `reserved_` and `inflight_` intervals and scan free gaps.
        std::vector<Range> occ;
        occ.reserve(reserved_.size() + inflight_.size());
        occ.insert(occ.end(), reserved_.begin(), reserved_.end());
        occ.insert(occ.end(), inflight_.begin(), inflight_.end());
        std::sort(occ.begin(), occ.end(), [](const Range & a, const Range & b) {
            return (a.off != b.off) ? (a.off < b.off) : (a.len < b.len);
        });

        auto scan_gaps = [&](bool aligned_only) -> bool {
            size_t cursor = 0u;
            for (const Range & r : occ) {
                if (r.off > cursor) {
                    const size_t cand = aligned_only ? align_up(cursor, kStagingAlign) : cursor;
                    if (cand <= r.off && n <= (r.off - cand)) {
                        out_off = cand;
                        return true;
                    }
                }
                if (r.end() > cursor) {
                    cursor = r.end();
                }
            }
            if (cursor <= staging_bytes_) {
                const size_t cand = aligned_only ? align_up(cursor, kStagingAlign) : cursor;
                if (cand <= staging_bytes_ && n <= (staging_bytes_ - cand)) {
                    out_off = cand;
                    return true;
                }
            }
            return false;
        };

        if (scan_gaps(/*aligned_only=*/true)) {
            return true;
        }
        if (allow_unaligned && scan_gaps(/*aligned_only=*/false)) {
            return true;
        }
        return false;
    }

    bool acquire_staging_offset(size_t n, const char * fn_name, size_t & out_off, std::string & err) {
        if (find_free_offset(n, /*allow_unaligned=*/false, out_off)) {
            return true;
        }
        if (!inflight_.empty()) {
            if (!flush(err)) {
                return false;
            }
            if (find_free_offset(n, /*allow_unaligned=*/false, out_off)) {
                return true;
            }
        }
        if (find_free_offset(n, /*allow_unaligned=*/true, out_off)) {
            return true;
        }
        size_t res_bytes = 0u;
        for (const Range & r : reserved_) {
            res_bytes += r.len;
        }
        err = std::string("GpuBatchWriter::") + fn_name +
              ": no contiguous free staging range of size " + std::to_string(n) +
              " (staging_bytes=" + std::to_string(staging_bytes_) +
              ", uncommitted_reserved_bytes=" + std::to_string(res_bytes) + ")";
        return false;
    }

    void insert_inflight_coalesced(size_t off, size_t len) {
        Range nr{off, len};
        auto it = std::lower_bound(
            inflight_.begin(),
            inflight_.end(),
            nr,
            [](const Range & a, const Range & b) { return a.off < b.off; }
        );
        it = inflight_.insert(it, nr);

        // Coalesce with preceding range if directly adjacent (or separated only by
        // alignment padding when no reservation sits in between).
        if (it != inflight_.begin()) {
            auto prev = it - 1;
            if (prev->end() == it->off) {
                prev->len += it->len;
                it = inflight_.erase(it) - 1;
            }
        }
        auto next = it + 1;
        if (next != inflight_.end() && it->end() == next->off) {
            it->len += next->len;
            inflight_.erase(next);
        }
    }

    void insert_reserved_sorted(size_t off, size_t len) {
        Range nr{off, len};
        auto it = std::lower_bound(
            reserved_.begin(),
            reserved_.end(),
            nr,
            [](const Range & a, const Range & b) { return a.off < b.off; }
        );
        reserved_.insert(it, nr);
    }

    ggml_backend_dev_t dev_ = nullptr;
    bool dev_is_host_ = false;
    ggml_backend_t backend_ = nullptr;
    ggml_backend_buffer_t staging_buf_ = nullptr;
    std::vector<uint8_t> staging_fallback_;
    uint8_t * staging_base_ = nullptr;
    size_t staging_bytes_ = 0u;
    bool staging_pinned_ = false;
    bool initialized_ = false;
    std::vector<Range> inflight_;
    std::vector<Range> reserved_;
    Stats stats_;
};

}  // namespace x15_copy
