#pragma once

// page_shelf.hpp
// Single-header C++17 Windows RAM (LRU) + SSD (FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED + IOCP)
// page shelf.
//
// Build target: cl /O2 /EHsc /std:c++17 /utf-8 /MD /W3 (zero warnings, kernel32 only)
// Error policy: No exceptions escape public APIs; every failure returns Status with ErrorCode + reason.
//
// Extras:
//   - ShelfConfig::delete_on_close (FILE_FLAG_DELETE_ON_CLOSE on write handle + FILE_SHARE_DELETE on all handles)
//   - PageShelf::is_in_ram_cache(PageKey) & ram_cache_keys_mru() (const read-only RAM LRU inspection)
//   - PageShelf::write_page_all_layers(...) (single contiguous WriteFile for all layers of 1 page)
//   - PageShelf::begin_read_batch(keys, cache_in_ram = true, update_stats = true)
//     (audit/restore reads can avoid mutating RAM LRU order/contents and public read stats)

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include "platform.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <iomanip>
#include <limits>
#include <list>
#include <memory>
#include <new>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tat_shelf {

constexpr uint32_t kSectorAlignBytes = 4096U;
constexpr uint32_t kHeaderBytes      = 4096U;
constexpr uint32_t kHeaderVersion    = 1U;
constexpr uint32_t kLayoutPageMajor  = 0U; // L-A: offset = 4096 + ((page_id - first_page_id) * num_layers + layer) * slot_bytes

enum class ErrorCode : int {
    Ok = 0,
    InvalidArgument,
    AlreadyOpen,
    NotOpen,
    FileExists,
    OpenFailed,
    InsufficientDiskSpace,
    PreallocFailed,
    WriteFailed,
    ShortWrite,
    ReadLaunchFailed,
    ReadFailed,
    ShortRead,
    Timeout,
    NotWritten,
    ChecksumMismatch,
    HeaderInvalid,
    OutOfMemory,
    BatchBusy,
    InternalError
};

inline const char* error_code_name(ErrorCode c) noexcept {
    switch (c) {
        case ErrorCode::Ok:                    return "Ok";
        case ErrorCode::InvalidArgument:       return "InvalidArgument";
        case ErrorCode::AlreadyOpen:           return "AlreadyOpen";
        case ErrorCode::NotOpen:               return "NotOpen";
        case ErrorCode::FileExists:            return "FileExists";
        case ErrorCode::OpenFailed:            return "OpenFailed";
        case ErrorCode::InsufficientDiskSpace: return "InsufficientDiskSpace";
        case ErrorCode::PreallocFailed:        return "PreallocFailed";
        case ErrorCode::WriteFailed:           return "WriteFailed";
        case ErrorCode::ShortWrite:            return "ShortWrite";
        case ErrorCode::ReadLaunchFailed:      return "ReadLaunchFailed";
        case ErrorCode::ReadFailed:            return "ReadFailed";
        case ErrorCode::ShortRead:             return "ShortRead";
        case ErrorCode::Timeout:               return "Timeout";
        case ErrorCode::NotWritten:            return "NotWritten";
        case ErrorCode::ChecksumMismatch:      return "ChecksumMismatch";
        case ErrorCode::HeaderInvalid:         return "HeaderInvalid";
        case ErrorCode::OutOfMemory:           return "OutOfMemory";
        case ErrorCode::BatchBusy:             return "BatchBusy";
        case ErrorCode::InternalError:         return "InternalError";
    }
    return "Unknown";
}

struct Status {
    ErrorCode code = ErrorCode::Ok;
    uint32_t win32_error = 0;
    std::string message;

    bool ok() const noexcept { return code == ErrorCode::Ok; }
    explicit operator bool() const noexcept { return ok(); }

    static Status make_ok() noexcept { return Status{}; }

    static Status make_oom() noexcept {
        Status s;
        s.code = ErrorCode::OutOfMemory;
        s.win32_error = 0;
        // 13 bytes: fits MSVC small-string optimization (no heap allocation).
        s.message = "out of memory";
        return s;
    }

    static Status make_err(ErrorCode c, const std::string& msg, uint32_t werr = 0) {
        Status s;
        s.code = c;
        s.win32_error = werr;
        s.message = msg;
        return s;
    }
};

struct PageKey {
    uint32_t layer = 0;
    uint32_t page_id = 0;
};

struct ShelfConfig {
    std::wstring file_path;
    uint32_t num_layers = 16;
    uint32_t num_pages_per_layer = 0;
    uint32_t first_page_id = 0;          // 0 for generic/bench, 2 for R1 far-page IDs q >= 2
    uint32_t chunk_bytes = 73728;        // Logical payload bytes (e.g., 73728 / 36864 / 18432)
    uint32_t max_inflight = 4;           // Simultaneous OVERLAPPED SSD reads (QD)
    uint64_t ram_limit_bytes = 0;        // LRU RAM cache upper bound in bytes (0 = disabled)
    uint64_t min_free_disk_margin_bytes = 64ULL * 1024ULL * 1024ULL;
    uint32_t io_timeout_ms = 30000;      // Per-completion IOCP wait timeout
    bool use_no_buffering = true;        // FILE_FLAG_NO_BUFFERING
    bool create_new_only = true;         // Fail with FileExists rather than overwriting existing file
    bool delete_on_close = false;        // FILE_FLAG_DELETE_ON_CLOSE (OS auto-deletes even on TerminateProcess)
};

struct ReadItem {
    size_t request_index = 0;
    PageKey key{};
    Status status{};
    bool from_ram = false;
    bool coalesced = false;
    uint32_t retries = 0;
    std::shared_ptr<const std::vector<uint8_t>> data;
};

struct ShelfStats {
    uint64_t writes = 0;
    uint64_t logical_bytes_written = 0;
    uint64_t physical_bytes_written = 0;

    uint64_t read_requests = 0;
    uint64_t ram_hits = 0;
    uint64_t coalesced_hits = 0;
    uint64_t ssd_reads = 0;
    uint64_t physical_ssd_bytes_read = 0;
    uint64_t logical_bytes_served_ram = 0;
    uint64_t logical_bytes_served_ssd = 0;

    uint64_t ram_evictions = 0;
    uint64_t checksum_verified = 0;
    uint64_t checksum_retries = 0;
    uint64_t checksum_failures = 0;
    uint64_t io_errors = 0;
};

namespace detail {

inline uint32_t align_up_u32(uint32_t value, uint32_t alignment) noexcept {
    if (alignment == 0U) {
        return value;
    }
    const uint64_t rem = static_cast<uint64_t>(value) % static_cast<uint64_t>(alignment);
    if (rem == 0ULL) {
        return value;
    }
    const uint64_t aligned = static_cast<uint64_t>(value) + (static_cast<uint64_t>(alignment) - rem);
    if (aligned > static_cast<uint64_t>((std::numeric_limits<uint32_t>::max)())) {
        return 0U; // Overflow sentinel
    }
    return static_cast<uint32_t>(aligned);
}

inline std::wstring utf8_to_wide(const std::string& utf8, bool& ok_out) {
    ok_out = true;
    if (utf8.empty()) {
        return std::wstring();
    }
    const int needed = ::MultiByteToWideChar(
        CP_UTF8, MB_ERR_INVALID_CHARS,
        utf8.data(), static_cast<int>(utf8.size()),
        nullptr, 0);
    if (needed <= 0) {
        ok_out = false;
        return std::wstring();
    }
    std::wstring wide(static_cast<size_t>(needed), L'\0');
    const int written = ::MultiByteToWideChar(
        CP_UTF8, MB_ERR_INVALID_CHARS,
        utf8.data(), static_cast<int>(utf8.size()),
        &wide[0], needed);
    if (written != needed) {
        ok_out = false;
        return std::wstring();
    }
    return wide;
}

inline std::string wide_to_utf8(const std::wstring& wide) {
    if (wide.empty()) {
        return std::string();
    }
    const int needed = ::WideCharToMultiByte(
        CP_UTF8, 0,
        wide.data(), static_cast<int>(wide.size()),
        nullptr, 0, nullptr, nullptr);
    if (needed <= 0) {
        return std::string();
    }
    std::string out(static_cast<size_t>(needed), '\0');
    ::WideCharToMultiByte(
        CP_UTF8, 0,
        wide.data(), static_cast<int>(wide.size()),
        &out[0], needed, nullptr, nullptr);
    return out;
}

inline std::wstring parent_directory_or_dot(const std::wstring& path) {
    const size_t pos = path.find_last_of(TAT_WSEP L"/");
    if (pos == std::wstring::npos) {
        return L".";
    }
    if (pos == 0U) {
        return path.substr(0U, 1U);
    }
    // Preserve root drive like "C:\"
    if (pos == 2U && path.size() >= 3U && path[1] == L':') {
        return path.substr(0U, 3U);
    }
    return path.substr(0U, pos);
}

inline std::string hex64(uint64_t v) {
    std::ostringstream oss;
    oss << "0x" << std::hex << std::setw(16) << std::setfill('0') << v;
    return oss.str();
}

// Canonical XXH64 (pure C++17, memcpy loads, zero UB)
inline uint64_t rotl64(uint64_t x, int r) noexcept {
    return (x << r) | (x >> (64 - r));
}

inline uint64_t read_le64(const uint8_t* p) noexcept {
    uint64_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline uint32_t read_le32(const uint8_t* p) noexcept {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline uint64_t xxh64(const uint8_t* data, size_t len, uint64_t seed) noexcept {
    static constexpr uint64_t kP1 = 11400714785074694791ULL;
    static constexpr uint64_t kP2 = 14029467366897019727ULL;
    static constexpr uint64_t kP3 =  1609587929392839161ULL;
    static constexpr uint64_t kP4 =  9650029242287828579ULL;
    static constexpr uint64_t kP5 =  2870177450012600261ULL;

    auto round = [](uint64_t acc, uint64_t input) noexcept -> uint64_t {
        acc += input * kP2;
        acc = rotl64(acc, 31);
        acc *= kP1;
        return acc;
    };
    auto merge_round = [&](uint64_t acc, uint64_t val) noexcept -> uint64_t {
        val = round(0ULL, val);
        acc ^= val;
        acc = acc * kP1 + kP4;
        return acc;
    };

    const uint8_t* p = data;
    const uint8_t* const end = data + len;
    uint64_t h64 = 0;

    if (len >= 32U) {
        const uint8_t* const limit = end - 32U;
        uint64_t v1 = seed + kP1 + kP2;
        uint64_t v2 = seed + kP2;
        uint64_t v3 = seed;
        uint64_t v4 = seed - kP1;

        do {
            v1 = round(v1, read_le64(p));      p += 8;
            v2 = round(v2, read_le64(p));      p += 8;
            v3 = round(v3, read_le64(p));      p += 8;
            v4 = round(v4, read_le64(p));      p += 8;
        } while (p <= limit);

        h64 = rotl64(v1, 1) + rotl64(v2, 7) + rotl64(v3, 12) + rotl64(v4, 18);
        h64 = merge_round(h64, v1);
        h64 = merge_round(h64, v2);
        h64 = merge_round(h64, v3);
        h64 = merge_round(h64, v4);
    } else {
        h64 = seed + kP5;
    }

    h64 += static_cast<uint64_t>(len);

    while (p + 8U <= end) {
        const uint64_t k1 = round(0ULL, read_le64(p));
        h64 ^= k1;
        h64 = rotl64(h64, 27) * kP1 + kP4;
        p += 8;
    }

    if (p + 4U <= end) {
        h64 ^= static_cast<uint64_t>(read_le32(p)) * kP1;
        h64 = rotl64(h64, 23) * kP2 + kP3;
        p += 4;
    }

    while (p < end) {
        h64 ^= static_cast<uint64_t>(*p) * kP5;
        h64 = rotl64(h64, 11) * kP1;
        ++p;
    }

    h64 ^= h64 >> 33;
    h64 *= kP2;
    h64 ^= h64 >> 29;
    h64 *= kP3;
    h64 ^= h64 >> 32;
    return h64;
}

inline uint64_t chunk_checksum64(uint32_t layer, uint32_t page_id, const uint8_t* data, size_t len) noexcept {
    const uint64_t seed = (static_cast<uint64_t>(layer) << 32) ^ static_cast<uint64_t>(page_id) ^ 0x9E3779B97F4A7C15ULL;
    return xxh64(data, len, seed);
}

// Page-aligned (VirtualAlloc) buffer for FILE_FLAG_NO_BUFFERING I/O
class AlignedBuffer {
public:
    AlignedBuffer() noexcept = default;
    ~AlignedBuffer() noexcept { reset(); }

    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;

    AlignedBuffer(AlignedBuffer&& other) noexcept
        : ptr_(other.ptr_), size_(other.size_) {
        other.ptr_ = nullptr;
        other.size_ = 0;
    }

    AlignedBuffer& operator=(AlignedBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            ptr_ = other.ptr_;
            size_ = other.size_;
            other.ptr_ = nullptr;
            other.size_ = 0;
        }
        return *this;
    }

    bool allocate(size_t bytes) noexcept {
        reset();
        if (bytes == 0U) {
            return false;
        }
        void* p = ::VirtualAlloc(nullptr, bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if (p == nullptr) {
            return false;
        }
        ptr_ = static_cast<uint8_t*>(p);
        size_ = bytes;
        return true;
    }

    void reset() noexcept {
        if (ptr_ != nullptr) {
            ::VirtualFree(ptr_, 0, MEM_RELEASE);
            ptr_ = nullptr;
            size_ = 0;
        }
    }

    uint8_t* data() noexcept { return ptr_; }
    const uint8_t* data() const noexcept { return ptr_; }
    size_t size() const noexcept { return size_; }

private:
    uint8_t* ptr_ = nullptr;
    size_t size_ = 0;
};

struct ShelfFileHeader {
    char magic[8];
    uint32_t version;
    uint32_t layout_id;
    uint32_t header_bytes;
    uint32_t num_layers;
    uint32_t num_pages_per_layer;
    uint32_t first_page_id;
    uint32_t chunk_bytes;
    uint32_t slot_bytes;
    uint64_t total_slots;
    uint64_t total_file_bytes;
    uint64_t header_checksum64;
};

static_assert(sizeof(ShelfFileHeader) <= kHeaderBytes, "ShelfFileHeader must fit inside 4096-byte header");

} // namespace detail

class PageShelf {
public:
    PageShelf() noexcept = default;
    ~PageShelf() noexcept { close(); }

    PageShelf(const PageShelf&) = delete;
    PageShelf& operator=(const PageShelf&) = delete;

    Status open(const ShelfConfig& cfg) noexcept {
        try {
            if (is_open_) {
                return Status::make_err(ErrorCode::AlreadyOpen, "PageShelf is already open");
            }
            if (cfg.file_path.empty()) {
                return Status::make_err(ErrorCode::InvalidArgument, "file_path is empty");
            }
            if (cfg.num_layers == 0U || cfg.num_pages_per_layer == 0U) {
                return Status::make_err(ErrorCode::InvalidArgument, "num_layers and num_pages_per_layer must be > 0");
            }
            if (cfg.chunk_bytes == 0U) {
                return Status::make_err(ErrorCode::InvalidArgument, "chunk_bytes must be > 0");
            }
            if (cfg.max_inflight == 0U) {
                return Status::make_err(ErrorCode::InvalidArgument, "max_inflight must be > 0");
            }

            const uint32_t aligned_slot = detail::align_up_u32(cfg.chunk_bytes, kSectorAlignBytes);
            if (aligned_slot == 0U) {
                return Status::make_err(ErrorCode::InvalidArgument, "chunk_bytes alignment overflow");
            }

            const uint64_t total_slots = static_cast<uint64_t>(cfg.num_layers) * static_cast<uint64_t>(cfg.num_pages_per_layer);
            const uint64_t max_file_bytes = static_cast<uint64_t>((std::numeric_limits<LONGLONG>::max)());
            if (total_slots == 0ULL || total_slots > (max_file_bytes - kHeaderBytes) / aligned_slot) {
                return Status::make_err(ErrorCode::InvalidArgument, "total shelf file size overflow");
            }
            const uint64_t total_file_bytes = static_cast<uint64_t>(kHeaderBytes) + total_slots * static_cast<uint64_t>(aligned_slot);

            // Check free disk space BEFORE creating/allocating the file
            const std::wstring dir = detail::parent_directory_or_dot(cfg.file_path);
            ULARGE_INTEGER free_avail{};
            if (!::GetDiskFreeSpaceExW(dir.c_str(), &free_avail, nullptr, nullptr)) {
                const DWORD werr = ::GetLastError();
                return Status::make_err(
                    ErrorCode::OpenFailed,
                    "GetDiskFreeSpaceExW failed for directory: " + detail::wide_to_utf8(dir),
                    static_cast<uint32_t>(werr));
            }
            const uint64_t margin = cfg.min_free_disk_margin_bytes;
            const bool need_overflow = (margin > (std::numeric_limits<uint64_t>::max)() - total_file_bytes);
            if (need_overflow || free_avail.QuadPart < total_file_bytes + margin) {
                std::ostringstream oss;
                oss << "insufficient free disk space: available=" << free_avail.QuadPart
                    << " B, required=" << total_file_bytes << " B + margin=" << margin << " B";
                return Status::make_err(ErrorCode::InsufficientDiskSpace, oss.str());
            }

            // Refuse to clobber existing file when create_new_only is true
            if (cfg.create_new_only) {
                const DWORD attr = ::GetFileAttributesW(cfg.file_path.c_str());
                if (attr != INVALID_FILE_ATTRIBUTES) {
                    return Status::make_err(
                        ErrorCode::FileExists,
                        "target shelf file already exists: " + detail::wide_to_utf8(cfg.file_path));
                }
            }

            const DWORD creation = cfg.create_new_only ? CREATE_NEW : CREATE_ALWAYS;
            const DWORD base_flags =
                (cfg.use_no_buffering ? FILE_FLAG_NO_BUFFERING : FILE_ATTRIBUTE_NORMAL) |
                (cfg.delete_on_close ? FILE_FLAG_DELETE_ON_CLOSE : 0U);
            const DWORD share_flags = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;

            // Dedicated synchronous handle for writes / pre-allocation (never pollutes IOCP)
            HANDLE wh = ::CreateFileW(
                cfg.file_path.c_str(),
                GENERIC_READ | GENERIC_WRITE,
                share_flags,
                nullptr,
                creation,
                base_flags,
                nullptr);
            if (wh == INVALID_HANDLE_VALUE) {
                const DWORD werr = ::GetLastError();
                const ErrorCode ec = (werr == ERROR_FILE_EXISTS) ? ErrorCode::FileExists : ErrorCode::OpenFailed;
                return Status::make_err(
                    ec,
                    "CreateFileW (write handle) failed for: " + detail::wide_to_utf8(cfg.file_path),
                    static_cast<uint32_t>(werr));
            }

            HANDLE rh = INVALID_HANDLE_VALUE;
            HANDLE iocp = nullptr;
            // Sole owner of handle cleanup on every error return AND exception (e.g. bad_alloc)
            // after `wh` has been opened/created. Never constructed if `CreateFileW(wh)` fails
            // (so a pre-existing file rejected by `create_new_only` is NEVER touched or deleted).
            struct OpenHandlesGuard {
                HANDLE& wh;
                HANDLE& rh;
                HANDLE& iocp;
                const std::wstring& path;
                bool delete_on_close = false;
                bool committed = false;
                ~OpenHandlesGuard() noexcept {
                    if (committed) {
                        return;
                    }
                    if (iocp != nullptr) {
                        ::CloseHandle(iocp);
                        iocp = nullptr;
                    }
                    if (rh != INVALID_HANDLE_VALUE) {
                        ::CloseHandle(rh);
                        rh = INVALID_HANDLE_VALUE;
                    }
                    if (wh != INVALID_HANDLE_VALUE) {
                        ::CloseHandle(wh);
                        wh = INVALID_HANDLE_VALUE;
                    }
                    if (!delete_on_close) {
                        ::DeleteFileW(path.c_str());
                    }
                }
            } open_guard{wh, rh, iocp, cfg.file_path, cfg.delete_on_close, false};

            // Pre-allocate exact sector-aligned file length
            LARGE_INTEGER li_eof{};
            li_eof.QuadPart = static_cast<LONGLONG>(total_file_bytes);
            if (!::SetFilePointerEx(wh, li_eof, nullptr, FILE_BEGIN) || !::SetEndOfFile(wh)) {
                const DWORD werr = ::GetLastError();
                const ErrorCode ec = (werr == ERROR_DISK_FULL) ? ErrorCode::InsufficientDiskSpace : ErrorCode::PreallocFailed;
                return Status::make_err(ec, "failed to pre-allocate shelf file", static_cast<uint32_t>(werr));
            }

            // Write 4096-byte aligned header at offset 0
            detail::AlignedBuffer hdr_buf;
            if (!hdr_buf.allocate(kHeaderBytes)) {
                return Status::make_err(ErrorCode::OutOfMemory, "VirtualAlloc failed for header buffer");
            }
            std::memset(hdr_buf.data(), 0, kHeaderBytes);
            detail::ShelfFileHeader hdr{};
            std::memcpy(hdr.magic, "TATSHLF1", 8);
            hdr.version = kHeaderVersion;
            hdr.layout_id = kLayoutPageMajor;
            hdr.header_bytes = kHeaderBytes;
            hdr.num_layers = cfg.num_layers;
            hdr.num_pages_per_layer = cfg.num_pages_per_layer;
            hdr.first_page_id = cfg.first_page_id;
            hdr.chunk_bytes = cfg.chunk_bytes;
            hdr.slot_bytes = aligned_slot;
            hdr.total_slots = total_slots;
            hdr.total_file_bytes = total_file_bytes;
            hdr.header_checksum64 = 0ULL;
            hdr.header_checksum64 = detail::xxh64(
                reinterpret_cast<const uint8_t*>(&hdr),
                offsetof(detail::ShelfFileHeader, header_checksum64),
                0x54415453484C4631ULL);
            std::memcpy(hdr_buf.data(), &hdr, sizeof(hdr));

            LARGE_INTEGER li_zero{};
            li_zero.QuadPart = 0;
            DWORD hdr_written = 0;
            if (!::SetFilePointerEx(wh, li_zero, nullptr, FILE_BEGIN) ||
                !::WriteFile(wh, hdr_buf.data(), kHeaderBytes, &hdr_written, nullptr)) {
                const DWORD werr = ::GetLastError();
                return Status::make_err(ErrorCode::WriteFailed, "failed to write shelf header", static_cast<uint32_t>(werr));
            }
            if (hdr_written != kHeaderBytes) {
                return Status::make_err(ErrorCode::ShortWrite, "short write while writing shelf header");
            }

            // Dedicated OVERLAPPED handle for concurrent async reads (bound to IOCP)
            const DWORD read_flags = (cfg.use_no_buffering ? FILE_FLAG_NO_BUFFERING : 0U) | FILE_FLAG_OVERLAPPED;
            rh = ::CreateFileW(
                cfg.file_path.c_str(),
                GENERIC_READ,
                share_flags,
                nullptr,
                OPEN_EXISTING,
                read_flags,
                nullptr);
            if (rh == INVALID_HANDLE_VALUE) {
                const DWORD werr = ::GetLastError();
                return Status::make_err(ErrorCode::OpenFailed, "CreateFileW (async read handle) failed", static_cast<uint32_t>(werr));
            }

            iocp = ::CreateIoCompletionPort(rh, nullptr, kCompletionKey, 1);
            if (iocp == nullptr) {
                const DWORD werr = ::GetLastError();
                return Status::make_err(ErrorCode::OpenFailed, "CreateIoCompletionPort failed", static_cast<uint32_t>(werr));
            }

            // Allocate write staging buffer + per-inflight OVERLAPPED I/O slots + metadata table
            detail::AlignedBuffer wbuf;
            if (!wbuf.allocate(aligned_slot)) {
                return Status::make_err(ErrorCode::OutOfMemory, "VirtualAlloc failed for write buffer");
            }

            std::vector<std::unique_ptr<IoSlot>> io_slots;
            io_slots.reserve(cfg.max_inflight);
            for (uint32_t i = 0; i < cfg.max_inflight; ++i) {
                auto slot = std::make_unique<IoSlot>();
                if (!slot->buf.allocate(aligned_slot)) {
                    return Status::make_err(ErrorCode::OutOfMemory, "VirtualAlloc failed for async read slot buffer");
                }
                io_slots.push_back(std::move(slot));
            }

            std::vector<SlotMeta> meta(static_cast<size_t>(total_slots));

            // Commit state atomically (disarm guard immediately once handles transfer to members)
            cfg_ = cfg;
            slot_bytes_ = aligned_slot;
            total_slots_ = total_slots;
            total_file_bytes_ = total_file_bytes;
            write_handle_ = wh;
            read_handle_ = rh;
            iocp_ = iocp;
            open_guard.committed = true;
            write_buf_ = std::move(wbuf);
            write_all_buf_.reset();
            io_slots_ = std::move(io_slots);
            meta_ = std::move(meta);
            lru_list_.clear();
            lru_map_.clear();
            ram_used_bytes_ = 0;
            stats_ = ShelfStats{};
            batch_active_ = false;
            batch_cache_in_ram_ = true;
            batch_update_stats_ = true;
            inflight_count_ = 0;
            read_only_ = false;
            is_open_ = true;
            return Status::make_ok();
        } catch (const std::bad_alloc&) {
            return Status::make_oom();
        } catch (...) {
            return Status::make_err(ErrorCode::InternalError, "open error");
        }
    }

    // Stage 7: Open an existing `pages.bin` strictly read-only (`GENERIC_READ`,
    // `OPEN_EXISTING`, NO write handle, NEVER modifies or deletes the file), verifying header
    // magic/version/geometry/checksum64/zero-padding and exact file size, and binding external
    // per-(layer, page) `checksum64`s from `pages.meta` for XXH64 verification on every read.
    Status open_existing_readonly(
        const ShelfConfig& cfg,
        const std::vector<uint64_t>& external_checksums
    ) noexcept {
        try {
            if (is_open_) {
                return Status::make_err(ErrorCode::AlreadyOpen, "PageShelf is already open");
            }
            if (cfg.file_path.empty()) {
                return Status::make_err(ErrorCode::InvalidArgument, "file_path is empty");
            }
            if (cfg.delete_on_close) {
                return Status::make_err(
                    ErrorCode::InvalidArgument,
                    "open_existing_readonly forbids delete_on_close=true");
            }
            if (cfg.num_layers == 0U || cfg.num_pages_per_layer == 0U) {
                return Status::make_err(
                    ErrorCode::InvalidArgument,
                    "num_layers and num_pages_per_layer must be > 0");
            }
            if (cfg.chunk_bytes == 0U || cfg.max_inflight == 0U) {
                return Status::make_err(
                    ErrorCode::InvalidArgument,
                    "chunk_bytes and max_inflight must be > 0");
            }

            const uint32_t aligned_slot = detail::align_up_u32(cfg.chunk_bytes, kSectorAlignBytes);
            if (aligned_slot == 0U) {
                return Status::make_err(ErrorCode::InvalidArgument, "chunk_bytes alignment overflow");
            }
            const uint64_t active_slots =
                static_cast<uint64_t>(cfg.num_layers) * static_cast<uint64_t>(cfg.num_pages_per_layer);
            if (static_cast<uint64_t>(external_checksums.size()) != active_slots) {
                return Status::make_err(
                    ErrorCode::InvalidArgument,
                    "external_checksums size mismatch: got=" +
                    std::to_string(external_checksums.size()) + " expected=" +
                    std::to_string(active_slots));
            }

            const DWORD share_flags = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;

            // 1. Synchronous read-only handle solely to inspect file size and validate 4096-byte header.
            HANDLE hdr_h = ::CreateFileW(
                cfg.file_path.c_str(),
                GENERIC_READ,
                share_flags,
                nullptr,
                OPEN_EXISTING,
                FILE_ATTRIBUTE_NORMAL,
                nullptr);
            if (hdr_h == INVALID_HANDLE_VALUE) {
                const DWORD werr = ::GetLastError();
                return Status::make_err(
                    ErrorCode::OpenFailed,
                    "open_existing_readonly CreateFileW (header) failed for: " +
                    detail::wide_to_utf8(cfg.file_path),
                    static_cast<uint32_t>(werr));
            }
            struct SyncHandleGuard {
                HANDLE h = INVALID_HANDLE_VALUE;
                ~SyncHandleGuard() noexcept {
                    if (h != INVALID_HANDLE_VALUE) ::CloseHandle(h);
                }
            } hdr_guard{hdr_h};

            LARGE_INTEGER actual_file_size{};
            if (!::GetFileSizeEx(hdr_h, &actual_file_size) || actual_file_size.QuadPart < static_cast<LONGLONG>(kHeaderBytes)) {
                const DWORD werr = ::GetLastError();
                return Status::make_err(
                    ErrorCode::HeaderInvalid,
                    "pages.bin missing or smaller than 4096-byte header",
                    static_cast<uint32_t>(werr));
            }

            std::vector<uint8_t> hdr_raw(kHeaderBytes, 0U);
            DWORD hdr_read = 0;
            if (!::ReadFile(hdr_h, hdr_raw.data(), kHeaderBytes, &hdr_read, nullptr) || hdr_read != kHeaderBytes) {
                const DWORD werr = ::GetLastError();
                return Status::make_err(
                    ErrorCode::HeaderInvalid,
                    "failed reading 4096-byte shelf header",
                    static_cast<uint32_t>(werr));
            }
            ::CloseHandle(hdr_guard.h);
            hdr_guard.h = INVALID_HANDLE_VALUE;

            detail::ShelfFileHeader hdr{};
            std::memcpy(&hdr, hdr_raw.data(), sizeof(hdr));
            if (std::memcmp(hdr.magic, "TATSHLF1", 8) != 0) {
                return Status::make_err(ErrorCode::HeaderInvalid, "pages.bin invalid magic");
            }
            if (hdr.version != kHeaderVersion || hdr.layout_id != kLayoutPageMajor ||
                hdr.header_bytes != kHeaderBytes) {
                return Status::make_err(ErrorCode::HeaderInvalid, "pages.bin unsupported header version/layout/bytes");
            }
            const uint64_t expected_hdr_csum = detail::xxh64(
                reinterpret_cast<const uint8_t*>(&hdr),
                offsetof(detail::ShelfFileHeader, header_checksum64),
                0x54415453484C4631ULL);
            if (hdr.header_checksum64 != expected_hdr_csum) {
                return Status::make_err(
                    ErrorCode::HeaderInvalid,
                    "pages.bin header checksum64 mismatch: got=" + detail::hex64(hdr.header_checksum64) +
                    " expected=" + detail::hex64(expected_hdr_csum));
            }
            // Verify zero-padding bytes [sizeof(ShelfFileHeader), kHeaderBytes) so any 1-byte header tamper fails closed.
            for (size_t i = sizeof(detail::ShelfFileHeader); i < static_cast<size_t>(kHeaderBytes); ++i) {
                if (hdr_raw[i] != 0U) {
                    return Status::make_err(
                        ErrorCode::HeaderInvalid,
                        "pages.bin non-zero header padding byte at offset " + std::to_string(i));
                }
            }
            if (hdr.num_layers != cfg.num_layers ||
                hdr.first_page_id != cfg.first_page_id ||
                hdr.chunk_bytes != cfg.chunk_bytes ||
                hdr.slot_bytes != aligned_slot ||
                hdr.num_pages_per_layer < cfg.num_pages_per_layer) {
                return Status::make_err(
                    ErrorCode::HeaderInvalid,
                    "pages.bin header geometry disagrees with session metadata");
            }
            const uint64_t hdr_total_slots =
                static_cast<uint64_t>(hdr.num_layers) * static_cast<uint64_t>(hdr.num_pages_per_layer);
            const uint64_t max_file_bytes = static_cast<uint64_t>((std::numeric_limits<LONGLONG>::max)());
            if (hdr_total_slots != hdr.total_slots || hdr_total_slots == 0ULL ||
                hdr_total_slots > (max_file_bytes - kHeaderBytes) / aligned_slot) {
                return Status::make_err(ErrorCode::HeaderInvalid, "pages.bin total_slots mismatch/overflow");
            }
            const uint64_t expected_file_bytes =
                static_cast<uint64_t>(kHeaderBytes) + hdr_total_slots * static_cast<uint64_t>(aligned_slot);
            if (hdr.total_file_bytes != expected_file_bytes ||
                static_cast<uint64_t>(actual_file_size.QuadPart) != expected_file_bytes) {
                return Status::make_err(
                    ErrorCode::HeaderInvalid,
                    "pages.bin file size mismatch: disk=" + std::to_string(actual_file_size.QuadPart) +
                    " header=" + std::to_string(hdr.total_file_bytes) +
                    " expected=" + std::to_string(expected_file_bytes));
            }

            // 2. Open OVERLAPPED read handle (NO write handle, NO DeleteFileW on cleanup!)
            const DWORD read_flags = (cfg.use_no_buffering ? FILE_FLAG_NO_BUFFERING : 0U) | FILE_FLAG_OVERLAPPED;
            HANDLE rh = ::CreateFileW(
                cfg.file_path.c_str(),
                GENERIC_READ,
                share_flags,
                nullptr,
                OPEN_EXISTING,
                read_flags,
                nullptr);
            if (rh == INVALID_HANDLE_VALUE) {
                const DWORD werr = ::GetLastError();
                return Status::make_err(
                    ErrorCode::OpenFailed,
                    "open_existing_readonly CreateFileW (async read handle) failed",
                    static_cast<uint32_t>(werr));
            }

            HANDLE iocp = nullptr;
            struct ReadOnlyHandlesGuard {
                HANDLE& rh;
                HANDLE& iocp;
                bool committed = false;
                ~ReadOnlyHandlesGuard() noexcept {
                    if (committed) return;
                    if (iocp != nullptr) { ::CloseHandle(iocp); iocp = nullptr; }
                    if (rh != INVALID_HANDLE_VALUE) { ::CloseHandle(rh); rh = INVALID_HANDLE_VALUE; }
                }
            } ro_guard{rh, iocp, false};

            iocp = ::CreateIoCompletionPort(rh, nullptr, kCompletionKey, 1);
            if (iocp == nullptr) {
                const DWORD werr = ::GetLastError();
                return Status::make_err(
                    ErrorCode::OpenFailed,
                    "open_existing_readonly CreateIoCompletionPort failed",
                    static_cast<uint32_t>(werr));
            }

            std::vector<std::unique_ptr<IoSlot>> io_slots;
            io_slots.reserve(cfg.max_inflight);
            for (uint32_t i = 0; i < cfg.max_inflight; ++i) {
                auto slot = std::make_unique<IoSlot>();
                if (!slot->buf.allocate(aligned_slot)) {
                    return Status::make_err(ErrorCode::OutOfMemory, "VirtualAlloc failed for async read slot buffer");
                }
                io_slots.push_back(std::move(slot));
            }

            std::vector<SlotMeta> meta(static_cast<size_t>(hdr_total_slots));
            for (uint32_t rel_p = 0U; rel_p < cfg.num_pages_per_layer; ++rel_p) {
                for (uint32_t ls = 0U; ls < cfg.num_layers; ++ls) {
                    const uint64_t slot_idx =
                        static_cast<uint64_t>(rel_p) * static_cast<uint64_t>(cfg.num_layers) +
                        static_cast<uint64_t>(ls);
                    SlotMeta& m = meta[static_cast<size_t>(slot_idx)];
                    m.layer = ls;
                    m.page_id = cfg.first_page_id + rel_p;
                    m.checksum64 = external_checksums[static_cast<size_t>(slot_idx)];
                    m.written = 1U;
                }
            }

            cfg_ = cfg;
            cfg_.create_new_only = false;
            cfg_.delete_on_close = false;
            slot_bytes_ = aligned_slot;
            total_slots_ = hdr_total_slots;
            total_file_bytes_ = expected_file_bytes;
            write_handle_ = INVALID_HANDLE_VALUE;
            read_handle_ = rh;
            iocp_ = iocp;
            ro_guard.committed = true;
            write_buf_.reset();
            write_all_buf_.reset();
            io_slots_ = std::move(io_slots);
            meta_ = std::move(meta);
            lru_list_.clear();
            lru_map_.clear();
            ram_used_bytes_ = 0;
            stats_ = ShelfStats{};
            batch_active_ = false;
            batch_cache_in_ram_ = true;
            batch_update_stats_ = true;
            inflight_count_ = 0;
            read_only_ = true;
            is_open_ = true;
            return Status::make_ok();
        } catch (const std::bad_alloc&) {
            return Status::make_oom();
        } catch (...) {
            return Status::make_err(ErrorCode::InternalError, "open_existing_readonly error");
        }
    }

    // Export per-(layer, rel_page) XXH64 checksum64 values in exact L-A slot order for `pages.meta`.
    Status export_slot_checksums(std::vector<uint64_t>& out_checksums, uint32_t num_pages_to_export) const noexcept {
        try {
            out_checksums.clear();
            if (!is_open_) {
                return Status::make_err(ErrorCode::NotOpen, "PageShelf is not open");
            }
            if (num_pages_to_export > cfg_.num_pages_per_layer) {
                return Status::make_err(
                    ErrorCode::InvalidArgument,
                    "export_slot_checksums: num_pages_to_export exceeds capacity");
            }
            const uint64_t count =
                static_cast<uint64_t>(num_pages_to_export) * static_cast<uint64_t>(cfg_.num_layers);
            out_checksums.resize(static_cast<size_t>(count));
            for (uint64_t i = 0ULL; i < count; ++i) {
                const SlotMeta& m = meta_[static_cast<size_t>(i)];
                if (m.written == 0U) {
                    out_checksums.clear();
                    return Status::make_err(
                        ErrorCode::NotWritten,
                        "export_slot_checksums: unwritten slot_idx=" + std::to_string(i));
                }
                out_checksums[static_cast<size_t>(i)] = m.checksum64;
            }
            return Status::make_ok();
        } catch (const std::bad_alloc&) {
            out_checksums.clear();
            return Status::make_oom();
        } catch (...) {
            out_checksums.clear();
            return Status::make_err(ErrorCode::InternalError, "export_slot_checksums error");
        }
    }

    void close() noexcept {
        if (!is_open_) {
            return;
        }
        cancel_and_drain_inflight();
        if (read_handle_ != INVALID_HANDLE_VALUE) {
            ::CloseHandle(read_handle_);
            read_handle_ = INVALID_HANDLE_VALUE;
        }
        if (inflight_count_ > 0U) {
            // Last-chance drain after closing read_handle_
            cancel_and_drain_inflight();
        }
        if (iocp_ != nullptr) {
            ::CloseHandle(iocp_);
            iocp_ = nullptr;
        }
        if (write_handle_ != INVALID_HANDLE_VALUE) {
            ::CloseHandle(write_handle_);
            write_handle_ = INVALID_HANDLE_VALUE;
        }
        if (inflight_count_ > 0U) {
            // Never free OVERLAPPED / AlignedBuffer memory still owned by a wedged kernel IRP.
            for (auto& s : io_slots_) {
                if (s && s->in_use) {
                    (void)s.release();
                }
            }
        }
        io_slots_.clear();
        write_buf_.reset();
        write_all_buf_.reset();
        meta_.clear();
        lru_list_.clear();
        lru_map_.clear();
        ready_queue_.clear();
        pending_misses_.clear();
        pending_waiters_.clear();
        ram_used_bytes_ = 0;
        batch_active_ = false;
        batch_cache_in_ram_ = true;
        batch_update_stats_ = true;
        inflight_count_ = 0;
        read_only_ = false;
        is_open_ = false;
    }

    bool is_open() const noexcept { return is_open_; }
    bool is_read_only() const noexcept { return read_only_; }
    uint32_t chunk_bytes() const noexcept { return cfg_.chunk_bytes; }
    uint32_t slot_bytes() const noexcept { return slot_bytes_; }
    uint32_t num_layers() const noexcept { return cfg_.num_layers; }
    uint32_t num_pages_per_layer() const noexcept { return cfg_.num_pages_per_layer; }
    uint32_t first_page_id() const noexcept { return cfg_.first_page_id; }
    uint32_t max_inflight() const noexcept { return cfg_.max_inflight; }
    uint64_t total_slots() const noexcept { return total_slots_; }
    uint64_t total_file_bytes() const noexcept { return total_file_bytes_; }
    uint64_t ram_limit_bytes() const noexcept { return cfg_.ram_limit_bytes; }
    uint64_t ram_used_bytes() const noexcept { return ram_used_bytes_; }
    size_t   ram_cached_chunks() const noexcept { return lru_map_.size(); }
    const ShelfStats& stats() const noexcept { return stats_; }

    void reset_stats() noexcept { stats_ = ShelfStats{}; }

    void clear_ram_cache() noexcept {
        lru_list_.clear();
        lru_map_.clear();
        ram_used_bytes_ = 0;
    }

    // Read-only RAM LRU cache membership check (zero mutation to LRU order or stats).
    bool is_in_ram_cache(PageKey key) const noexcept {
        uint64_t slot_idx = 0;
        if (!slot_index_for(key, slot_idx).ok()) {
            return false;
        }
        return lru_map_.find(slot_idx) != lru_map_.end();
    }

    // Read-only snapshot of RAM-cached keys in MRU -> LRU order (for audit invariance testing).
    std::vector<PageKey> ram_cache_keys_mru() const {
        std::vector<PageKey> out;
        out.reserve(lru_list_.size());
        for (const auto& e : lru_list_) {
            out.push_back(e.key);
        }
        return out;
    }

    Status slot_index_for(PageKey key, uint64_t& out_slot_idx) const noexcept {
        try {
            if (!is_open_) {
                return Status::make_err(ErrorCode::NotOpen, "PageShelf is not open");
            }
            if (key.layer >= cfg_.num_layers) {
                return Status::make_err(
                    ErrorCode::InvalidArgument,
                    "layer out of range: " + std::to_string(key.layer) + " >= " + std::to_string(cfg_.num_layers));
            }
            if (key.page_id < cfg_.first_page_id) {
                return Status::make_err(
                    ErrorCode::InvalidArgument,
                    "page_id below first_page_id: " + std::to_string(key.page_id) + " < " + std::to_string(cfg_.first_page_id));
            }
            const uint32_t rel_page = key.page_id - cfg_.first_page_id;
            if (rel_page >= cfg_.num_pages_per_layer) {
                return Status::make_err(
                    ErrorCode::InvalidArgument,
                    "page_id out of range: " + std::to_string(key.page_id) +
                    " (rel " + std::to_string(rel_page) + " >= " + std::to_string(cfg_.num_pages_per_layer) + ")");
            }
            out_slot_idx = static_cast<uint64_t>(rel_page) * static_cast<uint64_t>(cfg_.num_layers) + static_cast<uint64_t>(key.layer);
            return Status::make_ok();
        } catch (const std::bad_alloc&) {
            return Status::make_oom();
        } catch (...) {
            return Status::make_err(ErrorCode::InternalError, "index error");
        }
    }

    Status slot_file_offset(PageKey key, uint64_t& out_offset) const noexcept {
        uint64_t idx = 0;
        const Status st = slot_index_for(key, idx);
        if (!st.ok()) {
            return st;
        }
        out_offset = static_cast<uint64_t>(kHeaderBytes) + idx * static_cast<uint64_t>(slot_bytes_);
        return Status::make_ok();
    }

    // Write one chunk at its deterministic sector-aligned offset.
    // If cache_in_ram is false, any existing RAM entry for this slot is invalidated so stale bytes are never served.
    Status write_page(uint32_t layer, uint32_t page_id, const uint8_t* data, size_t size, bool cache_in_ram = false) noexcept {
        try {
            if (!is_open_) {
                return Status::make_err(ErrorCode::NotOpen, "PageShelf is not open");
            }
            if (read_only_) {
                return Status::make_err(ErrorCode::InvalidArgument, "PageShelf is opened read-only");
            }
            if (batch_active_) {
                return Status::make_err(ErrorCode::BatchBusy, "cannot write_page while a streaming read batch is active");
            }
            if (data == nullptr || size != static_cast<size_t>(cfg_.chunk_bytes)) {
                return Status::make_err(
                    ErrorCode::InvalidArgument,
                    "write_page data is null or size != chunk_bytes (" + std::to_string(size) + " vs " + std::to_string(cfg_.chunk_bytes) + ")");
            }

            uint64_t slot_idx = 0;
            const Status st = slot_index_for(PageKey{layer, page_id}, slot_idx);
            if (!st.ok()) {
                return st;
            }

            const uint64_t file_offset = static_cast<uint64_t>(kHeaderBytes) + slot_idx * static_cast<uint64_t>(slot_bytes_);
            std::memcpy(write_buf_.data(), data, cfg_.chunk_bytes);
            if (slot_bytes_ > cfg_.chunk_bytes) {
                std::memset(write_buf_.data() + cfg_.chunk_bytes, 0, slot_bytes_ - cfg_.chunk_bytes);
            }

            LARGE_INTEGER li{};
            li.QuadPart = static_cast<LONGLONG>(file_offset);
            DWORD written = 0;
            if (!::SetFilePointerEx(write_handle_, li, nullptr, FILE_BEGIN) ||
                !::WriteFile(write_handle_, write_buf_.data(), slot_bytes_, &written, nullptr)) {
                const DWORD werr = ::GetLastError();
                ++stats_.io_errors;
                const ErrorCode ec = (werr == ERROR_DISK_FULL) ? ErrorCode::InsufficientDiskSpace : ErrorCode::WriteFailed;
                return Status::make_err(
                    ec,
                    "WriteFile failed at layer=" + std::to_string(layer) + " page=" + std::to_string(page_id),
                    static_cast<uint32_t>(werr));
            }
            if (written != slot_bytes_) {
                ++stats_.io_errors;
                return Status::make_err(
                    ErrorCode::ShortWrite,
                    "short WriteFile: expected=" + std::to_string(slot_bytes_) + " got=" + std::to_string(written));
            }

            const uint64_t csum = detail::chunk_checksum64(layer, page_id, data, cfg_.chunk_bytes);
            SlotMeta& m = meta_[static_cast<size_t>(slot_idx)];
            m.layer = layer;
            m.page_id = page_id;
            m.checksum64 = csum;
            m.written = 1U;

            ++stats_.writes;
            stats_.logical_bytes_written += cfg_.chunk_bytes;
            stats_.physical_bytes_written += slot_bytes_;

            if (cache_in_ram && cfg_.ram_limit_bytes >= cfg_.chunk_bytes) {
                auto payload = std::make_shared<std::vector<uint8_t>>(data, data + cfg_.chunk_bytes);
                lru_insert_or_update(slot_idx, PageKey{layer, page_id}, std::move(payload));
            } else {
                lru_erase(slot_idx);
            }
            return Status::make_ok();
        } catch (const std::bad_alloc&) {
            return Status::make_oom();
        } catch (...) {
            return Status::make_err(ErrorCode::InternalError, "write error");
        }
    }

    // Write ALL layers of one logical page in a SINGLE contiguous sector-aligned WriteFile
    // (16x fewer syscalls in L-A page-major layout; bit-identical on disk and in metadata/stats
    // to calling `write_page` for `layer = 0 .. num_layers - 1`).
    Status write_page_all_layers(
        uint32_t page_id,
        const uint8_t* page_data,
        size_t page_bytes,
        bool cache_in_ram = false,
        uint32_t cache_start_layer = 0U
    ) noexcept {
        try {
            if (!is_open_) {
                return Status::make_err(ErrorCode::NotOpen, "PageShelf is not open");
            }
            if (read_only_) {
                return Status::make_err(ErrorCode::InvalidArgument, "PageShelf is opened read-only");
            }
            if (batch_active_) {
                return Status::make_err(ErrorCode::BatchBusy, "cannot write_page_all_layers while a streaming read batch is active");
            }
            const uint64_t expected_logical =
                static_cast<uint64_t>(cfg_.num_layers) * static_cast<uint64_t>(cfg_.chunk_bytes);
            if (page_data == nullptr || static_cast<uint64_t>(page_bytes) != expected_logical) {
                return Status::make_err(
                    ErrorCode::InvalidArgument,
                    "write_page_all_layers data is null or page_bytes mismatch (" +
                    std::to_string(page_bytes) + " vs " + std::to_string(expected_logical) + ")");
            }

            uint64_t base_slot_idx = 0;
            const Status st = slot_index_for(PageKey{0U, page_id}, base_slot_idx);
            if (!st.ok()) {
                return st;
            }

            const uint64_t all_phys_u64 =
                static_cast<uint64_t>(cfg_.num_layers) * static_cast<uint64_t>(slot_bytes_);
            if (all_phys_u64 == 0ULL ||
                all_phys_u64 > static_cast<uint64_t>((std::numeric_limits<DWORD>::max)()) ||
                all_phys_u64 > static_cast<uint64_t>((std::numeric_limits<size_t>::max)())) {
                return Status::make_err(ErrorCode::InvalidArgument, "write_page_all_layers physical size overflow");
            }
            const size_t all_phys_bytes = static_cast<size_t>(all_phys_u64);
            if (write_all_buf_.size() != all_phys_bytes) {
                if (!write_all_buf_.allocate(all_phys_bytes)) {
                    return Status::make_err(ErrorCode::OutOfMemory, "VirtualAlloc failed for write_all_buf");
                }
            }

            if (slot_bytes_ == cfg_.chunk_bytes) {
                std::memcpy(write_all_buf_.data(), page_data, all_phys_bytes);
            } else {
                const size_t pad_bytes = static_cast<size_t>(slot_bytes_ - cfg_.chunk_bytes);
                for (uint32_t ls = 0U; ls < cfg_.num_layers; ++ls) {
                    const uint8_t* src = page_data + static_cast<size_t>(ls) * static_cast<size_t>(cfg_.chunk_bytes);
                    uint8_t* dst = write_all_buf_.data() + static_cast<size_t>(ls) * static_cast<size_t>(slot_bytes_);
                    std::memcpy(dst, src, cfg_.chunk_bytes);
                    std::memset(dst + cfg_.chunk_bytes, 0, pad_bytes);
                }
            }

            const uint64_t file_offset =
                static_cast<uint64_t>(kHeaderBytes) + base_slot_idx * static_cast<uint64_t>(slot_bytes_);
            LARGE_INTEGER li{};
            li.QuadPart = static_cast<LONGLONG>(file_offset);
            DWORD written = 0;
            if (!::SetFilePointerEx(write_handle_, li, nullptr, FILE_BEGIN) ||
                !::WriteFile(write_handle_, write_all_buf_.data(), static_cast<DWORD>(all_phys_bytes), &written, nullptr)) {
                const DWORD werr = ::GetLastError();
                ++stats_.io_errors;
                const ErrorCode ec = (werr == ERROR_DISK_FULL) ? ErrorCode::InsufficientDiskSpace : ErrorCode::WriteFailed;
                return Status::make_err(
                    ec,
                    "WriteFile (all layers) failed at page=" + std::to_string(page_id),
                    static_cast<uint32_t>(werr));
            }
            if (written != static_cast<DWORD>(all_phys_bytes)) {
                ++stats_.io_errors;
                return Status::make_err(
                    ErrorCode::ShortWrite,
                    "short WriteFile (all layers): expected=" + std::to_string(all_phys_bytes) +
                    " got=" + std::to_string(written));
            }

            // Pass 1 (noexcept): commit all 16-layer metadata and stats first so on-disk state
            // and SlotMeta stay 100% consistent even if Pass 2 LRU allocation throws std::bad_alloc.
            for (uint32_t ls = 0U; ls < cfg_.num_layers; ++ls) {
                const uint8_t* src = page_data + static_cast<size_t>(ls) * static_cast<size_t>(cfg_.chunk_bytes);
                const uint64_t slot_idx = base_slot_idx + static_cast<uint64_t>(ls);
                SlotMeta& m = meta_[static_cast<size_t>(slot_idx)];
                m.layer = ls;
                m.page_id = page_id;
                m.checksum64 = detail::chunk_checksum64(ls, page_id, src, cfg_.chunk_bytes);
                m.written = 1U;

                ++stats_.writes;
                stats_.logical_bytes_written += cfg_.chunk_bytes;
                stats_.physical_bytes_written += slot_bytes_;
            }
            // Pass 2: populate or invalidate per-layer RAM LRU entries.
            for (uint32_t ls = 0U; ls < cfg_.num_layers; ++ls) {
                const uint8_t* src = page_data + static_cast<size_t>(ls) * static_cast<size_t>(cfg_.chunk_bytes);
                const uint64_t slot_idx = base_slot_idx + static_cast<uint64_t>(ls);
                if (cache_in_ram && ls >= cache_start_layer && cfg_.ram_limit_bytes >= cfg_.chunk_bytes) {
                    auto payload = std::make_shared<std::vector<uint8_t>>(src, src + cfg_.chunk_bytes);
                    lru_insert_or_update(slot_idx, PageKey{ls, page_id}, std::move(payload));
                } else {
                    lru_erase(slot_idx);
                }
            }
            return Status::make_ok();
        } catch (const std::bad_alloc&) {
            return Status::make_oom();
        } catch (...) {
            return Status::make_err(ErrorCode::InternalError, "write_all error");
        }
    }

    // Begin an asynchronous read batch (streaming mode: pull finished items via next_completed()).
    // Up to max_inflight (N) OVERLAPPED SSD reads run concurrently; duplicate keys are coalesced.
    // When `cache_in_ram == false`, RAM hits use non-mutating lookup and SSD misses are NOT inserted
    // into RAM LRU (keeps LRU contents & order 100% invariant across audits/restores).
    // When `update_stats == false`, healthy read counters are not incremented (errors/checksum failures still count).
    Status begin_read_batch(
        const std::vector<PageKey>& keys,
        bool cache_in_ram = true,
        bool update_stats = true
    ) noexcept {
        try {
            if (!is_open_) {
                return Status::make_err(ErrorCode::NotOpen, "PageShelf is not open");
            }
            if (batch_active_) {
                return Status::make_err(ErrorCode::BatchBusy, "a read batch is already active");
            }
            if (inflight_count_ > 0U) {
                return Status::make_err(ErrorCode::BatchBusy, "cannot start read batch while wedged in-flight I/Os remain");
            }

            batch_cache_in_ram_ = cache_in_ram;
            batch_update_stats_ = update_stats;

            ready_queue_.clear();
            pending_misses_.clear();
            pending_waiters_.clear();
            for (auto& s : io_slots_) {
                s->in_use = false;
            }
            inflight_count_ = 0;

            for (size_t i = 0; i < keys.size(); ++i) {
                if (batch_update_stats_) {
                    ++stats_.read_requests;
                }
                const PageKey key = keys[i];

                uint64_t slot_idx = 0;
                const Status vst = slot_index_for(key, slot_idx);
                if (!vst.ok()) {
                    ReadItem item;
                    item.request_index = i;
                    item.key = key;
                    item.status = vst;
                    ready_queue_.push_back(std::move(item));
                    continue;
                }

                // 1. Check RAM LRU cache first (non-mutating peek when `!batch_cache_in_ram_`)
                auto cached = batch_cache_in_ram_ ? lru_lookup(slot_idx) : lru_peek(slot_idx);
                if (cached) {
                    if (batch_update_stats_) {
                        ++stats_.ram_hits;
                        stats_.logical_bytes_served_ram += cfg_.chunk_bytes;
                    }
                    ReadItem item;
                    item.request_index = i;
                    item.key = key;
                    item.status = Status::make_ok();
                    item.from_ram = true;
                    item.data = std::move(cached);
                    ready_queue_.push_back(std::move(item));
                    continue;
                }

                // 2. Verify slot was written before launching SSD I/O
                const SlotMeta& m = meta_[static_cast<size_t>(slot_idx)];
                if (m.written == 0U) {
                    ReadItem item;
                    item.request_index = i;
                    item.key = key;
                    item.status = Status::make_err(
                        ErrorCode::NotWritten,
                        "requested slot was never written: layer=" + std::to_string(key.layer) +
                        " page=" + std::to_string(key.page_id));
                    ready_queue_.push_back(std::move(item));
                    continue;
                }

                // 3. Coalesce duplicate SSD misses within the same batch
                auto wit = pending_waiters_.find(slot_idx);
                if (wit != pending_waiters_.end()) {
                    wit->second.push_back(i);
                    continue;
                }

                pending_waiters_.emplace(slot_idx, std::vector<size_t>{i});
                pending_misses_.push_back(PendingMiss{slot_idx, key});
            }

            batch_active_ = (!ready_queue_.empty() || !pending_misses_.empty());
            if (batch_active_) {
                refill_inflight();
            }
            return Status::make_ok();
        } catch (const std::bad_alloc&) {
            cancel_and_drain_inflight();
            ready_queue_.clear();
            pending_misses_.clear();
            pending_waiters_.clear();
            batch_active_ = false;
            return Status::make_oom();
        } catch (...) {
            cancel_and_drain_inflight();
            ready_queue_.clear();
            pending_misses_.clear();
            pending_waiters_.clear();
            batch_active_ = false;
            return Status::make_err(ErrorCode::InternalError, "batch error");
        }
    }

    // Retrieve the next completed item (in completion order, not submission order).
    // Returns Status::Ok with has_item=true when an item is returned, or has_item=false when batch is finished.
    // Note: Per-item read/checksum errors are reported inside out_item.status; this function itself returns
    // non-Ok only on fatal IOCP/timeout/state failures.
    Status next_completed(ReadItem& out_item, bool& has_item) noexcept {
        try {
            has_item = false;
            out_item = ReadItem{};

            if (!is_open_) {
                return Status::make_err(ErrorCode::NotOpen, "PageShelf is not open");
            }
            if (!batch_active_) {
                return Status::make_ok();
            }

            for (;;) {
                if (!ready_queue_.empty()) {
                    out_item = std::move(ready_queue_.front());
                    ready_queue_.pop_front();
                    has_item = true;
                    if (ready_queue_.empty() && inflight_count_ == 0U && pending_misses_.empty()) {
                        batch_active_ = false;
                    }
                    return Status::make_ok();
                }

                if (inflight_count_ == 0U) {
                    refill_inflight();
                    if (!ready_queue_.empty()) {
                        continue;
                    }
                    if (inflight_count_ == 0U) {
                        batch_active_ = false;
                        return Status::make_ok();
                    }
                }

                // Wait for any 1 in-flight OVERLAPPED read to finish
                DWORD bytes_transferred = 0;
                ULONG_PTR comp_key = 0;
                LPOVERLAPPED ov_ptr = nullptr;
                const BOOL gq_ok = ::GetQueuedCompletionStatus(
                    iocp_, &bytes_transferred, &comp_key, &ov_ptr, cfg_.io_timeout_ms);

                if (ov_ptr == nullptr) {
                    const DWORD werr = ::GetLastError();
                    ++stats_.io_errors;
                    cancel_and_drain_inflight();
                    ready_queue_.clear();
                    pending_misses_.clear();
                    pending_waiters_.clear();
                    batch_active_ = false;
                    const ErrorCode ec = (werr == WAIT_TIMEOUT) ? ErrorCode::Timeout : ErrorCode::ReadFailed;
                    return Status::make_err(ec, "GetQueuedCompletionStatus failed or timed out", static_cast<uint32_t>(werr));
                }

                IoSlot* slot = find_slot_by_overlapped(ov_ptr);
                if (slot == nullptr || !slot->in_use) {
                    ++stats_.io_errors;
                    cancel_and_drain_inflight();
                    ready_queue_.clear();
                    pending_misses_.clear();
                    pending_waiters_.clear();
                    batch_active_ = false;
                    return Status::make_err(ErrorCode::InternalError, "unknown OVERLAPPED pointer returned from IOCP");
                }

                const DWORD io_err = gq_ok ? ERROR_SUCCESS : ::GetLastError();
                --inflight_count_;

                // Check OS error / short read
                if (!gq_ok) {
                    ++stats_.io_errors;
                    const ErrorCode ec = (io_err == ERROR_HANDLE_EOF) ? ErrorCode::ShortRead : ErrorCode::ReadFailed;
                    std::ostringstream oss;
                    oss << "async ReadFile failed at layer=" << slot->key.layer
                        << " page=" << slot->key.page_id
                        << " win32_err=" << io_err;
                    finish_miss_failure(slot, Status::make_err(ec, oss.str(), static_cast<uint32_t>(io_err)));
                    refill_inflight();
                    continue;
                }

                if (bytes_transferred != slot_bytes_) {
                    ++stats_.io_errors;
                    std::ostringstream oss;
                    oss << "short ReadFile at layer=" << slot->key.layer
                        << " page=" << slot->key.page_id
                        << ": expected=" << slot_bytes_ << " got=" << bytes_transferred;
                    finish_miss_failure(slot, Status::make_err(ErrorCode::ShortRead, oss.str()));
                    refill_inflight();
                    continue;
                }

                if (batch_update_stats_) {
                    stats_.physical_ssd_bytes_read += bytes_transferred;
                }

                // Integrity check: verify stored (layer, page_id) and 64-bit checksum
                const SlotMeta& m = meta_[static_cast<size_t>(slot->slot_idx)];
                const uint64_t actual_csum = detail::chunk_checksum64(
                    slot->key.layer, slot->key.page_id, slot->buf.data(), cfg_.chunk_bytes);

                const bool id_match = (m.written != 0U && m.layer == slot->key.layer && m.page_id == slot->key.page_id);
                const bool hash_match = (actual_csum == m.checksum64);

                if (!id_match || !hash_match) {
                    if (slot->retries == 0U) {
                        // Retry ONCE on mismatch before failing
                        slot->retries = 1U;
                        if (batch_update_stats_) {
                            ++stats_.checksum_retries;
                        }
                        const Status rst = launch_slot_read(slot);
                        if (!rst.ok()) {
                            ++stats_.io_errors;
                            finish_miss_failure(slot, rst);
                            refill_inflight();
                        }
                        continue;
                    }

                    // Still corrupted after 1 retry -> fail explicitly, never cache, never continue silently
                    ++stats_.checksum_failures;
                    std::ostringstream oss;
                    oss << "checksum/id mismatch after 1 retry at layer=" << slot->key.layer
                        << " page=" << slot->key.page_id
                        << " expected=" << detail::hex64(m.checksum64)
                        << " actual=" << detail::hex64(actual_csum);
                    finish_miss_failure(slot, Status::make_err(ErrorCode::ChecksumMismatch, oss.str()));
                    refill_inflight();
                    continue;
                }

                // Verified! Copy payload into immutable shared buffer, optionally update RAM LRU, wake all waiters
                if (batch_update_stats_) {
                    ++stats_.checksum_verified;
                }
                auto payload = std::make_shared<std::vector<uint8_t>>(cfg_.chunk_bytes);
                std::memcpy(payload->data(), slot->buf.data(), cfg_.chunk_bytes);

                if (batch_cache_in_ram_ && cfg_.ram_limit_bytes >= cfg_.chunk_bytes) {
                    lru_insert_or_update(slot->slot_idx, slot->key, payload);
                }

                finish_miss_success(slot, std::move(payload));
                refill_inflight();
            }
        } catch (const std::bad_alloc&) {
            cancel_and_drain_inflight();
            ready_queue_.clear();
            pending_misses_.clear();
            pending_waiters_.clear();
            batch_active_ = false;
            return Status::make_oom();
        } catch (...) {
            cancel_and_drain_inflight();
            ready_queue_.clear();
            pending_misses_.clear();
            pending_waiters_.clear();
            batch_active_ = false;
            return Status::make_err(ErrorCode::InternalError, "read error");
        }
    }

    void cancel_read_batch() noexcept {
        if (!is_open_ || !batch_active_) {
            return;
        }
        cancel_and_drain_inflight();
        ready_queue_.clear();
        pending_misses_.clear();
        pending_waiters_.clear();
        batch_active_ = false;
    }

    // Convenience streaming helper: invokes callback(ReadItem&&) as each page finishes.
    // Returns first error encountered (after draining all in-flight I/Os safely).
    template <typename Callback>
    Status read_batch_each(
        const std::vector<PageKey>& keys,
        Callback&& on_item,
        bool cache_in_ram = true,
        bool update_stats = true
    ) noexcept {
        Status st = begin_read_batch(keys, cache_in_ram, update_stats);
        if (!st.ok()) {
            return st;
        }
        Status first_item_err = Status::make_ok();
        for (;;) {
            ReadItem item;
            bool has_item = false;
            st = next_completed(item, has_item);
            if (!st.ok()) {
                return st;
            }
            if (!has_item) {
                break;
            }
            if (!item.status.ok() && first_item_err.ok()) {
                first_item_err = item.status;
            }
            try {
                on_item(std::move(item));
            } catch (const std::bad_alloc&) {
                cancel_read_batch();
                return Status::make_oom();
            } catch (...) {
                cancel_read_batch();
                return Status::make_err(ErrorCode::InternalError, "cb error");
            }
        }
        return first_item_err;
    }

    // Blocking batch read: waits for all requested pages and fills out_items in exact request order.
    // Returns Status::Ok only if EVERY requested page succeeded; otherwise returns the first failure Status.
    Status read_batch_wait(
        const std::vector<PageKey>& keys,
        std::vector<ReadItem>& out_items,
        bool cache_in_ram = true,
        bool update_stats = true
    ) noexcept {
        try {
            out_items.clear();
            out_items.resize(keys.size());
        } catch (const std::bad_alloc&) {
            return Status::make_oom();
        }

        Status st = begin_read_batch(keys, cache_in_ram, update_stats);
        if (!st.ok()) {
            return st;
        }

        Status first_err = Status::make_ok();
        for (;;) {
            ReadItem item;
            bool has_item = false;
            st = next_completed(item, has_item);
            if (!st.ok()) {
                return st;
            }
            if (!has_item) {
                break;
            }
            if (!item.status.ok() && first_err.ok()) {
                first_err = item.status;
            }
            if (item.request_index < out_items.size()) {
                out_items[item.request_index] = std::move(item);
            }
        }
        return first_err;
    }

private:
    static constexpr ULONG_PTR kCompletionKey = 0x54415453ULL;

    struct SlotMeta {
        uint32_t layer = 0;
        uint32_t page_id = 0;
        uint64_t checksum64 = 0;
        uint8_t  written = 0;
    };

    struct LruEntry {
        uint64_t slot_idx = 0;
        PageKey  key{};
        std::shared_ptr<const std::vector<uint8_t>> data;
    };

    struct PendingMiss {
        uint64_t slot_idx = 0;
        PageKey  key{};
    };

    struct IoSlot {
        OVERLAPPED ov{};
        detail::AlignedBuffer buf;
        uint64_t slot_idx = 0;
        PageKey  key{};
        uint32_t retries = 0;
        bool     in_use = false;
    };

    IoSlot* find_free_slot() noexcept {
        for (auto& s : io_slots_) {
            if (!s->in_use) {
                return s.get();
            }
        }
        return nullptr;
    }

    IoSlot* find_slot_by_overlapped(LPOVERLAPPED ov_ptr) noexcept {
        for (auto& s : io_slots_) {
            if (&s->ov == ov_ptr) {
                return s.get();
            }
        }
        return nullptr;
    }

    Status launch_slot_read(IoSlot* slot) {
        const uint64_t file_offset = static_cast<uint64_t>(kHeaderBytes) + slot->slot_idx * static_cast<uint64_t>(slot_bytes_);
        std::memset(&slot->ov, 0, sizeof(slot->ov));
        slot->ov.Offset     = static_cast<DWORD>(file_offset & 0xFFFFFFFFULL);
        slot->ov.OffsetHigh = static_cast<DWORD>((file_offset >> 32) & 0xFFFFFFFFULL);

        // Pass nullptr for lpNumberOfBytesRead as recommended for OVERLAPPED + IOCP.
        // Both TRUE and ERROR_IO_PENDING post exactly one completion packet to iocp_.
        const BOOL ok = ::ReadFile(read_handle_, slot->buf.data(), slot_bytes_, nullptr, &slot->ov);
        if (!ok) {
            const DWORD werr = ::GetLastError();
            if (werr != ERROR_IO_PENDING) {
                const ErrorCode ec = (werr == ERROR_HANDLE_EOF) ? ErrorCode::ShortRead : ErrorCode::ReadLaunchFailed;
                std::ostringstream oss;
                oss << "ReadFile launch failed at layer=" << slot->key.layer
                    << " page=" << slot->key.page_id << " win32_err=" << werr;
                return Status::make_err(ec, oss.str(), static_cast<uint32_t>(werr));
            }
        }
        ++inflight_count_;
        if (batch_update_stats_) {
            ++stats_.ssd_reads;
        }
        return Status::make_ok();
    }

    void refill_inflight() {
        while (inflight_count_ < cfg_.max_inflight && !pending_misses_.empty()) {
            IoSlot* slot = find_free_slot();
            if (slot == nullptr) {
                break;
            }
            const PendingMiss pm = pending_misses_.front();
            pending_misses_.pop_front();

            slot->slot_idx = pm.slot_idx;
            slot->key = pm.key;
            slot->retries = 0U;
            slot->in_use = true;

            const Status st = launch_slot_read(slot);
            if (!st.ok()) {
                ++stats_.io_errors;
                finish_miss_failure(slot, st);
            }
        }
    }

    void finish_miss_success(IoSlot* slot, std::shared_ptr<const std::vector<uint8_t>> payload) {
        const uint64_t sidx = slot->slot_idx;
        const PageKey key = slot->key;
        const uint32_t retries = slot->retries;
        slot->in_use = false;

        auto wit = pending_waiters_.find(sidx);
        if (wit != pending_waiters_.end()) {
            const std::vector<size_t>& indices = wit->second;
            for (size_t k = 0; k < indices.size(); ++k) {
                ReadItem item;
                item.request_index = indices[k];
                item.key = key;
                item.status = Status::make_ok();
                item.from_ram = false;
                item.coalesced = (k > 0U);
                item.retries = retries;
                item.data = payload;
                if (batch_update_stats_) {
                    if (k == 0U) {
                        stats_.logical_bytes_served_ssd += cfg_.chunk_bytes;
                    } else {
                        ++stats_.coalesced_hits;
                        stats_.logical_bytes_served_ram += cfg_.chunk_bytes;
                    }
                }
                ready_queue_.push_back(std::move(item));
            }
            pending_waiters_.erase(wit);
        }
    }

    void finish_miss_failure(IoSlot* slot, const Status& err) {
        const uint64_t sidx = slot->slot_idx;
        const PageKey key = slot->key;
        const uint32_t retries = slot->retries;
        slot->in_use = false;

        auto wit = pending_waiters_.find(sidx);
        if (wit != pending_waiters_.end()) {
            const std::vector<size_t>& indices = wit->second;
            for (size_t k = 0; k < indices.size(); ++k) {
                ReadItem item;
                item.request_index = indices[k];
                item.key = key;
                item.status = err;
                item.from_ram = false;
                item.coalesced = (k > 0U);
                item.retries = retries;
                ready_queue_.push_back(std::move(item));
            }
            pending_waiters_.erase(wit);
        }
    }

    void cancel_and_drain_inflight() noexcept {
        if (inflight_count_ == 0U) {
            return;
        }
        if (read_handle_ != INVALID_HANDLE_VALUE) {
            ::CancelIoEx(read_handle_, nullptr);
        }
        while (inflight_count_ > 0U && iocp_ != nullptr) {
            DWORD bytes_transferred = 0;
            ULONG_PTR comp_key = 0;
            LPOVERLAPPED ov_ptr = nullptr;
            ::GetQueuedCompletionStatus(iocp_, &bytes_transferred, &comp_key, &ov_ptr, 5000U);
            if (ov_ptr == nullptr) {
                break;
            }
            IoSlot* slot = find_slot_by_overlapped(ov_ptr);
            if (slot != nullptr) {
                slot->in_use = false;
            }
            --inflight_count_;
        }
    }

    std::shared_ptr<const std::vector<uint8_t>> lru_peek(uint64_t slot_idx) const noexcept {
        auto it = lru_map_.find(slot_idx);
        if (it == lru_map_.end()) {
            return nullptr;
        }
        return it->second->data;
    }

    std::shared_ptr<const std::vector<uint8_t>> lru_lookup(uint64_t slot_idx) noexcept {
        auto it = lru_map_.find(slot_idx);
        if (it == lru_map_.end()) {
            return nullptr;
        }
        lru_list_.splice(lru_list_.begin(), lru_list_, it->second);
        return it->second->data;
    }

    void lru_erase(uint64_t slot_idx) noexcept {
        auto it = lru_map_.find(slot_idx);
        if (it == lru_map_.end()) {
            return;
        }
        lru_list_.erase(it->second);
        lru_map_.erase(it);
        if (ram_used_bytes_ >= cfg_.chunk_bytes) {
            ram_used_bytes_ -= cfg_.chunk_bytes;
        } else {
            ram_used_bytes_ = 0;
        }
    }

    void lru_insert_or_update(uint64_t slot_idx, PageKey key, std::shared_ptr<const std::vector<uint8_t>> payload) {
        if (cfg_.ram_limit_bytes < cfg_.chunk_bytes) {
            return;
        }
        auto it = lru_map_.find(slot_idx);
        if (it != lru_map_.end()) {
            it->second->data = std::move(payload);
            lru_list_.splice(lru_list_.begin(), lru_list_, it->second);
            return;
        }
        while (ram_used_bytes_ + cfg_.chunk_bytes > cfg_.ram_limit_bytes && !lru_list_.empty()) {
            const uint64_t victim_idx = lru_list_.back().slot_idx;
            lru_list_.pop_back();
            lru_map_.erase(victim_idx);
            if (ram_used_bytes_ >= cfg_.chunk_bytes) {
                ram_used_bytes_ -= cfg_.chunk_bytes;
            } else {
                ram_used_bytes_ = 0;
            }
            ++stats_.ram_evictions;
        }
        if (ram_used_bytes_ + cfg_.chunk_bytes <= cfg_.ram_limit_bytes) {
            lru_list_.push_front(LruEntry{slot_idx, key, std::move(payload)});
            lru_map_.emplace(slot_idx, lru_list_.begin());
            ram_used_bytes_ += cfg_.chunk_bytes;
        }
    }

    ShelfConfig cfg_{};
    uint32_t slot_bytes_ = 0;
    uint64_t total_slots_ = 0;
    uint64_t total_file_bytes_ = 0;

    HANDLE write_handle_ = INVALID_HANDLE_VALUE;
    HANDLE read_handle_ = INVALID_HANDLE_VALUE;
    HANDLE iocp_ = nullptr;

    detail::AlignedBuffer write_buf_;
    detail::AlignedBuffer write_all_buf_;
    std::vector<std::unique_ptr<IoSlot>> io_slots_;
    std::vector<SlotMeta> meta_;

    std::list<LruEntry> lru_list_;
    std::unordered_map<uint64_t, std::list<LruEntry>::iterator> lru_map_;
    uint64_t ram_used_bytes_ = 0;

    std::deque<ReadItem> ready_queue_;
    std::deque<PendingMiss> pending_misses_;
    std::unordered_map<uint64_t, std::vector<size_t>> pending_waiters_;
    uint32_t inflight_count_ = 0;
    bool batch_active_ = false;
    bool batch_cache_in_ram_ = true;
    bool batch_update_stats_ = true;
    bool read_only_ = false;
    bool is_open_ = false;

    ShelfStats stats_{};
};

} // namespace tat_shelf
