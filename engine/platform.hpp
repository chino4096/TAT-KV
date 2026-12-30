#pragma once

// platform.hpp: the one place that knows the operating system.
//
// Windows: includes <windows.h>, <bcrypt.h> and <psapi.h>, and nothing more.
// Linux:   offers the few Win32 names that this engine uses, made from POSIX calls. They do what the engine needs from
//          them, not all that Windows can do. So the rest of the source is the same on both systems, and the self-tests
//          that check the file code on Windows check it here as well.
//
// How the file calls work on Linux:
//   - GetLastError() returns errno values. (Messages of the engine still say "win32=" in front of the number.)
//   - FILE_FLAG_NO_BUFFERING is O_DIRECT. The page file is much larger than the memory; read through the page cache it
//     would push out the model, and the second try after a checksum error would read the same bad copy from memory instead
//     of the disk. A file system without O_DIRECT is refused with a message; there is no silent change to normal reads.
//   - SetEndOfFile reserves the space with fallocate, so that a full disk shows up before the long read and not during it.
//   - WriteFile writes everything or fails. FlushFileBuffers is fdatasync.
//   - Overlapped reads are done by a few threads with pread, and their results wait in a queue (the completion port).
//   - FILE_FLAG_DELETE_ON_CLOSE removes the file when the handle closes. Windows also does it when the program is killed;
//     Linux does not: then the file stays, and the next start refuses to use that name again.
//   - Paths are UTF-8.

#ifdef _WIN32

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <bcrypt.h>
#include <psapi.h>

#include <string>

// Between the parts of a path, also inside string literals: dir + TAT_SEP "mini.json"
#define TAT_SEP "\\"
#define TAT_WSEP L"\\"
#define TAT_JSON_SEP "\\\\"
// The file name of a llama.cpp library: TAT_LIBRARY("ggml-base")
#define TAT_LIBRARY(name) name ".dll"

#else  // Linux

#include <dlfcn.h>
#include <fcntl.h>
#include <link.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <time.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cwchar>
#include <deque>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "sha256.hpp"

#define TAT_SEP "/"
#define TAT_WSEP L"/"
#define TAT_JSON_SEP "/"
#define TAT_LIBRARY(name) "lib" name ".so"

// ---------------------------------------------------------------- types and constants

typedef int BOOL;
typedef uint16_t WORD;
typedef uint32_t DWORD;
typedef uint32_t ULONG;
typedef int32_t NTSTATUS;
typedef long long LONGLONG;
typedef unsigned long long ULONGLONG;
typedef uintptr_t ULONG_PTR;
typedef unsigned char UCHAR;
typedef unsigned char * PUCHAR;
typedef void * HANDLE;
typedef void * HMODULE;
typedef void (*FARPROC)();
typedef void * BCRYPT_ALG_HANDLE;
typedef void * BCRYPT_HASH_HANDLE;

struct LARGE_INTEGER { LONGLONG QuadPart; };
struct ULARGE_INTEGER { ULONGLONG QuadPart; };
struct OVERLAPPED { DWORD Offset, OffsetHigh; };
typedef OVERLAPPED * LPOVERLAPPED;
struct SYSTEMTIME { WORD wYear, wMonth, wDay, wHour, wMinute, wSecond, wMilliseconds; };
struct MEMORYSTATUSEX { DWORD dwLength; ULONGLONG ullTotalPhys, ullAvailPhys; };
struct PROCESS_MEMORY_COUNTERS { DWORD cb; size_t PeakWorkingSetSize; };

#define INVALID_HANDLE_VALUE (reinterpret_cast<HANDLE>(static_cast<intptr_t>(-1)))

constexpr DWORD MAX_PATH = 4096u;
constexpr DWORD GENERIC_READ = 1u, GENERIC_WRITE = 2u;
constexpr DWORD FILE_SHARE_READ = 1u, FILE_SHARE_WRITE = 2u, FILE_SHARE_DELETE = 4u;      // Linux never locks: no effect
constexpr DWORD CREATE_NEW = 1u, CREATE_ALWAYS = 2u, OPEN_EXISTING = 3u;
constexpr DWORD FILE_ATTRIBUTE_DIRECTORY = 0x10u, FILE_ATTRIBUTE_NORMAL = 0x80u, INVALID_FILE_ATTRIBUTES = 0xFFFFFFFFu;
constexpr DWORD FILE_FLAG_WRITE_THROUGH = 0x80000000u, FILE_FLAG_OVERLAPPED = 0x40000000u, FILE_FLAG_NO_BUFFERING = 0x20000000u,
                FILE_FLAG_DELETE_ON_CLOSE = 0x04000000u;
constexpr DWORD FILE_BEGIN = 0u;
constexpr DWORD MEM_COMMIT = 0x1000u, MEM_RESERVE = 0x2000u, MEM_RELEASE = 0x8000u, PAGE_READWRITE = 4u;
constexpr unsigned CP_UTF8 = 65001u;
constexpr DWORD MB_ERR_INVALID_CHARS = 8u;
constexpr DWORD ERROR_SUCCESS = 0u, ERROR_FILE_EXISTS = EEXIST, ERROR_DISK_FULL = ENOSPC, ERROR_IO_PENDING = EINPROGRESS,
                ERROR_HANDLE_EOF = ENODATA, WAIT_TIMEOUT = ETIMEDOUT;
#define BCRYPT_SHA256_ALGORITHM L"SHA256"
#define BCRYPT_OBJECT_LENGTH L"ObjectLength"
#define BCRYPT_HASH_LENGTH L"HashDigestLength"

namespace tat_posix {

// ---------------------------------------------------------------- errors and text

inline DWORD & last_error() noexcept {
    static thread_local DWORD e = 0u;
    return e;
}

inline BOOL fail(int error) noexcept {
    last_error() = static_cast<DWORD>(error);
    return 0;
}

// One character of UTF-8, or -1 for bytes that are not UTF-8
inline int64_t next_char(const char * s, size_t n, size_t & at) noexcept {
    const auto byte = [&](size_t i) { return static_cast<uint32_t>(static_cast<unsigned char>(s[i])); };
    const uint32_t c = byte(at);
    if (c < 0x80u) {
        at += 1u;
        return c;
    }
    const size_t len = (c >> 5) == 0x6u ? 2u : (c >> 4) == 0xEu ? 3u : (c >> 3) == 0x1Eu ? 4u : 0u;
    if (len == 0u || n - at < len) {
        return -1;
    }
    uint32_t v = c & (0x7Fu >> len);
    for (size_t i = 1u; i < len; i++) {
        if ((byte(at + i) >> 6) != 2u) {
            return -1;
        }
        v = (v << 6) | (byte(at + i) & 0x3Fu);
    }
    const uint32_t smallest[5] = {0u, 0u, 0x80u, 0x800u, 0x10000u};
    if (v < smallest[len] || v > 0x10FFFFu || (v >= 0xD800u && v <= 0xDFFFu)) {
        return -1;
    }
    at += len;
    return v;
}

inline void append_utf8(uint32_t v, std::string & out) {
    if (v > 0x10FFFFu || (v >= 0xD800u && v <= 0xDFFFu)) {
        v = 0xFFFDu;
    }
    if (v < 0x80u) {
        out.push_back(static_cast<char>(v));
        return;
    }
    const int more = v < 0x800u ? 1 : v < 0x10000u ? 2 : 3;
    out.push_back(static_cast<char>((0xF00u >> (more + 1)) | (v >> (6 * more))));
    for (int i = more - 1; i >= 0; i--) {
        out.push_back(static_cast<char>(0x80u | ((v >> (6 * i)) & 0x3Fu)));
    }
}

inline std::string utf8(const wchar_t * w) {
    std::string out;
    for (; *w != L'\0'; w++) {
        append_utf8(static_cast<uint32_t>(*w), out);
    }
    return out;
}

// ---------------------------------------------------------------- files, reader threads, completion queue

struct Packet {
    DWORD bytes;
    DWORD error;
    ULONG_PTR key;
    OVERLAPPED * overlapped;
};

struct Port {
    std::mutex m;
    std::condition_variable cv;
    std::deque<Packet> packets;

    void post(const Packet & p) noexcept {
        try {
            const std::lock_guard<std::mutex> lock(m);
            packets.push_back(p);
        } catch (...) {
            return;                                                // no memory for the packet: the wait ends with a timeout
        }
        cv.notify_one();
    }
};

struct Job {
    uint64_t offset;
    void * data;
    DWORD bytes;
    OVERLAPPED * overlapped;
};

// Reads up to `n` bytes. Returns 0 or an errno value. Fewer bytes than asked for: the file ends there.
inline int read_at(int fd, void * data, size_t n, uint64_t offset, size_t & got) noexcept {
    got = 0u;
    while (got < n) {
        const ssize_t r = ::pread(fd, static_cast<char *>(data) + got, n - got, static_cast<off_t>(offset + got));
        if (r < 0) {
            if (errno == EINTR) continue;
            return errno;
        }
        got += static_cast<size_t>(r);
        if (r == 0 || (static_cast<size_t>(r) & 511u) != 0u) {     // the end; O_DIRECT could not go on from an odd offset
            break;
        }
    }
    return 0;
}

inline int write_at(int fd, const void * data, size_t n, uint64_t offset, size_t & done) noexcept {
    done = 0u;
    while (done < n) {
        const ssize_t r = ::pwrite(fd, static_cast<const char *>(data) + done, n - done, static_cast<off_t>(offset + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return errno;
        }
        if (r == 0) {
            return EIO;
        }
        done += static_cast<size_t>(r);
    }
    return 0;
}

struct File {
    int fd = -1;
    uint64_t position = 0u;                                        // of the calls without OVERLAPPED
    bool overlapped = false;
    std::string delete_path;                                       // removed when the handle closes

    std::shared_ptr<Port> port;
    ULONG_PTR key = 0u;
    std::mutex m;
    std::condition_variable cv;
    std::deque<Job> jobs;
    std::vector<std::thread> readers;
    size_t idle = 0u, running = 0u;
    bool stop = false;

    ~File() {
        if (fd >= 0) ::close(fd);
    }
};

inline void reader_loop(const std::shared_ptr<File> f) noexcept {
    std::unique_lock<std::mutex> lock(f->m);
    for (;;) {
        f->idle++;
        f->cv.wait(lock, [&] { return f->stop || !f->jobs.empty(); });
        f->idle--;
        if (f->jobs.empty()) {
            return;
        }
        const Job job = f->jobs.front();
        f->jobs.pop_front();
        f->running++;
        lock.unlock();
        size_t got = 0u;
        int error = read_at(f->fd, job.data, job.bytes, job.offset, got);
        if (error == 0 && got == 0u && job.bytes > 0u) {
            error = ENODATA;
        }
        lock.lock();
        f->running--;
        if (f->stop) f->cv.notify_all();                           // close_file waits for this
        lock.unlock();
        f->port->post(Packet{static_cast<DWORD>(got), static_cast<DWORD>(error), f->key, job.overlapped});
        lock.lock();
    }
}

inline BOOL start_read(const std::shared_ptr<File> & f, const Job & job) {
    constexpr size_t kMaxReaders = 64u;
    {
        const std::lock_guard<std::mutex> lock(f->m);
        if (f->stop || !f->port) {
            return fail(EINVAL);
        }
        if (f->idle <= f->jobs.size() && f->readers.size() < kMaxReaders) {      // nobody is free for this read
            try {
                f->readers.emplace_back(reader_loop, f);
            } catch (...) {
                if (f->readers.empty()) return fail(EAGAIN);
            }
        }
        f->jobs.push_back(job);
    }
    f->cv.notify_one();
    return fail(EINPROGRESS);
}

inline void cancel_waiting(File & f) {
    std::deque<Job> waiting;
    {
        const std::lock_guard<std::mutex> lock(f.m);
        waiting.swap(f.jobs);
    }
    for (const Job & job : waiting) {
        f.port->post(Packet{0u, ECANCELED, f.key, job.overlapped});
    }
}

// True after a read did not end although its file was closed. It may still write into the memory of the caller, so from
// then on VirtualFree gives nothing back.
inline std::atomic<bool> & read_left_behind() noexcept {
    static std::atomic<bool> value{false};
    return value;
}

// Waits for the reads that run already. Afterwards nobody writes into the memory of the caller any more.
inline void close_file(const std::shared_ptr<File> & f) {
    std::vector<std::thread> readers;
    bool ended = true;
    {
        const std::lock_guard<std::mutex> lock(f->m);
        f->stop = true;
    }
    cancel_waiting(*f);
    f->cv.notify_all();
    {
        std::unique_lock<std::mutex> lock(f->m);
        ended = f->cv.wait_for(lock, std::chrono::seconds(10), [&] { return f->running == 0u; });
        readers.swap(f->readers);
    }
    if (!ended) read_left_behind() = true;
    for (std::thread & t : readers) {
        // A read that hangs in the disk cannot be stopped. Its thread keeps the file open and ends by itself.
        if (ended) t.join(); else t.detach();
    }
    if (!f->delete_path.empty()) {
        ::unlink(f->delete_path.c_str());
    }
}

struct Object {
    std::shared_ptr<File> file;                                    // exactly one of the two is set
    std::shared_ptr<Port> port;
};

inline Object * object_of(HANDLE h) noexcept {
    return h == nullptr || h == INVALID_HANDLE_VALUE ? nullptr : static_cast<Object *>(h);
}

inline File * file_of(HANDLE h) noexcept {
    Object * o = object_of(h);
    return o == nullptr ? nullptr : o->file.get();
}

// ---------------------------------------------------------------- loaded libraries

struct FindLibrary {
    const char * name;
    std::string path;
};

// Accepts "libggml.so" also for "libggml.so.0"
inline int find_library(dl_phdr_info * info, size_t, void * data) {
    FindLibrary & f = *static_cast<FindLibrary *>(data);
    const char * slash = std::strrchr(info->dlpi_name, '/');
    const char * base = slash == nullptr ? info->dlpi_name : slash + 1;
    const size_t n = std::strlen(f.name);
    if (std::strncmp(base, f.name, n) == 0 && (base[n] == '\0' || (base[n] == '.' && std::strspn(base + n, ".0123456789") == std::strlen(base + n)))) {
        f.path = info->dlpi_name;
        return 1;
    }
    return 0;
}

// The number behind `name` in a file like /proc/meminfo, in bytes. 0: not found
inline uint64_t proc_kib(const char * file, const char * name) {
    std::FILE * f = std::fopen(file, "r");
    if (f == nullptr) {
        return 0u;
    }
    char line[256];
    unsigned long long kib = 0u;
    while (std::fgets(line, sizeof(line), f) != nullptr) {
        if (std::strncmp(line, name, std::strlen(name)) == 0) {
            kib = std::strtoull(line + std::strlen(name), nullptr, 10);
            break;
        }
    }
    std::fclose(f);
    return kib * 1024u;
}

}  // namespace tat_posix

// ---------------------------------------------------------------- files

inline DWORD GetLastError() noexcept { return tat_posix::last_error(); }

inline HANDLE CreateFileW(const wchar_t * path, DWORD access, DWORD, void *, DWORD creation, DWORD flags, HANDLE) noexcept {
    try {
        const std::string p = tat_posix::utf8(path);
        int how = O_CLOEXEC | ((access & GENERIC_WRITE) == 0u ? O_RDONLY : (access & GENERIC_READ) == 0u ? O_WRONLY : O_RDWR);
        if (creation == CREATE_NEW) how |= O_CREAT | O_EXCL;
        if (creation == CREATE_ALWAYS) how |= O_CREAT | O_TRUNC;
        if ((flags & FILE_FLAG_NO_BUFFERING) != 0u) how |= O_DIRECT;
        if ((flags & FILE_FLAG_WRITE_THROUGH) != 0u) how |= O_DSYNC;
        auto f = std::make_shared<tat_posix::File>();
        std::unique_ptr<tat_posix::Object> object(new tat_posix::Object{f, nullptr});
        do {
            f->fd = ::open(p.c_str(), how, 0666);
        } while (f->fd < 0 && errno == EINTR);
        if (f->fd < 0) {
            const int error = errno;
            if (error == EINVAL && (how & O_DIRECT) != 0) {
                if (creation == CREATE_NEW) ::unlink(p.c_str());   // open() may leave the new, empty file behind
                std::fprintf(stderr, "ERROR this file system does not allow unbuffered access (O_DIRECT): %s\n"
                                     "      Use a folder on a local disk (for example ext4 or xfs).\n", p.c_str());
            }
            tat_posix::fail(error);
            return INVALID_HANDLE_VALUE;
        }
        f->overlapped = (flags & FILE_FLAG_OVERLAPPED) != 0u;
        if ((flags & FILE_FLAG_DELETE_ON_CLOSE) != 0u) f->delete_path = p;
        return object.release();
    } catch (...) {
        tat_posix::fail(ENOMEM);
        return INVALID_HANDLE_VALUE;
    }
}

inline BOOL CloseHandle(HANDLE h) noexcept {
    tat_posix::Object * o = tat_posix::object_of(h);
    if (o == nullptr) {
        return tat_posix::fail(EBADF);
    }
    if (o->file) tat_posix::close_file(o->file);
    delete o;
    return 1;
}

inline BOOL ReadFile(HANDLE h, void * data, DWORD bytes, DWORD * got, OVERLAPPED * overlapped) noexcept {
    tat_posix::File * f = tat_posix::file_of(h);
    if (f == nullptr || f->overlapped != (overlapped != nullptr)) {
        return tat_posix::fail(EINVAL);
    }
    if (overlapped != nullptr) {
        try {
            const uint64_t offset = (static_cast<uint64_t>(overlapped->OffsetHigh) << 32) | overlapped->Offset;
            return tat_posix::start_read(tat_posix::object_of(h)->file, tat_posix::Job{offset, data, bytes, overlapped});
        } catch (...) {
            return tat_posix::fail(ENOMEM);
        }
    }
    size_t n = 0u;
    const int error = tat_posix::read_at(f->fd, data, bytes, f->position, n);
    f->position += n;
    if (got != nullptr) *got = static_cast<DWORD>(n);
    return error != 0 ? tat_posix::fail(error) : 1;
}

inline BOOL WriteFile(HANDLE h, const void * data, DWORD bytes, DWORD * written, OVERLAPPED * overlapped) noexcept {
    tat_posix::File * f = tat_posix::file_of(h);
    if (f == nullptr || f->overlapped || overlapped != nullptr) {
        return tat_posix::fail(EINVAL);
    }
    size_t n = 0u;
    const int error = tat_posix::write_at(f->fd, data, bytes, f->position, n);
    f->position += n;
    if (written != nullptr) *written = static_cast<DWORD>(n);
    return error != 0 ? tat_posix::fail(error) : 1;
}

inline BOOL SetFilePointerEx(HANDLE h, LARGE_INTEGER to, LARGE_INTEGER * now, DWORD from) noexcept {
    tat_posix::File * f = tat_posix::file_of(h);
    if (f == nullptr || from != FILE_BEGIN || to.QuadPart < 0) {
        return tat_posix::fail(EINVAL);
    }
    f->position = static_cast<uint64_t>(to.QuadPart);
    if (now != nullptr) *now = to;
    return 1;
}

inline BOOL SetEndOfFile(HANDLE h) noexcept {
    tat_posix::File * f = tat_posix::file_of(h);
    struct stat s;
    if (f == nullptr || ::fstat(f->fd, &s) != 0) {
        return tat_posix::fail(f == nullptr ? EINVAL : errno);
    }
    const off_t end = static_cast<off_t>(f->position);
    int r = 0;
    if (s.st_size > end) {
        r = ::ftruncate(f->fd, end);
    } else if (s.st_size < end) {
        do {
            r = ::fallocate(f->fd, 0, 0, end);
        } while (r != 0 && errno == EINTR);
    }
    return r != 0 ? tat_posix::fail(errno) : 1;
}

inline BOOL FlushFileBuffers(HANDLE h) noexcept {
    tat_posix::File * f = tat_posix::file_of(h);
    if (f == nullptr) {
        return tat_posix::fail(EINVAL);
    }
    return ::fdatasync(f->fd) != 0 ? tat_posix::fail(errno) : 1;
}

inline BOOL GetFileSizeEx(HANDLE h, LARGE_INTEGER * size) noexcept {
    tat_posix::File * f = tat_posix::file_of(h);
    struct stat s;
    if (f == nullptr || ::fstat(f->fd, &s) != 0) {
        return tat_posix::fail(f == nullptr ? EINVAL : errno);
    }
    size->QuadPart = static_cast<LONGLONG>(s.st_size);
    return 1;
}

inline BOOL DeleteFileW(const wchar_t * path) {
    return ::unlink(tat_posix::utf8(path).c_str()) != 0 ? tat_posix::fail(errno) : 1;
}

inline BOOL CreateDirectoryW(const wchar_t * path, void *) {
    return ::mkdir(tat_posix::utf8(path).c_str(), 0777) != 0 ? tat_posix::fail(errno) : 1;
}

inline BOOL RemoveDirectoryW(const wchar_t * path) {
    return ::rmdir(tat_posix::utf8(path).c_str()) != 0 ? tat_posix::fail(errno) : 1;
}

inline DWORD GetFileAttributesW(const wchar_t * path) {
    struct stat s;
    if (::stat(tat_posix::utf8(path).c_str(), &s) != 0) {
        tat_posix::fail(errno);
        return INVALID_FILE_ATTRIBUTES;
    }
    return S_ISDIR(s.st_mode) ? FILE_ATTRIBUTE_DIRECTORY : FILE_ATTRIBUTE_NORMAL;
}

inline BOOL GetDiskFreeSpaceExW(const wchar_t * dir, ULARGE_INTEGER * available, ULARGE_INTEGER * total, ULARGE_INTEGER * free_all) {
    struct statvfs s;
    if (::statvfs(tat_posix::utf8(dir).c_str(), &s) != 0) {
        return tat_posix::fail(errno);
    }
    if (available != nullptr) available->QuadPart = static_cast<ULONGLONG>(s.f_bavail) * s.f_frsize;
    if (total != nullptr) total->QuadPart = static_cast<ULONGLONG>(s.f_blocks) * s.f_frsize;
    if (free_all != nullptr) free_all->QuadPart = static_cast<ULONGLONG>(s.f_bfree) * s.f_frsize;
    return 1;
}

// ---------------------------------------------------------------- overlapped reads

inline HANDLE CreateIoCompletionPort(HANDLE file, HANDLE existing, ULONG_PTR key, DWORD) noexcept {
    tat_posix::File * f = tat_posix::file_of(file);
    if (f == nullptr || !f->overlapped || f->port || existing != nullptr) {
        tat_posix::fail(EINVAL);
        return nullptr;
    }
    try {
        auto port = std::make_shared<tat_posix::Port>();
        HANDLE h = new tat_posix::Object{nullptr, port};
        f->port = port;
        f->key = key;
        return h;
    } catch (...) {
        tat_posix::fail(ENOMEM);
        return nullptr;
    }
}

// As on Windows: 0 and *overlapped == nullptr means that nothing came; 0 with a pointer means that this read failed.
inline BOOL GetQueuedCompletionStatus(HANDLE h, DWORD * bytes, ULONG_PTR * key, OVERLAPPED ** overlapped, DWORD milliseconds) noexcept {
    *overlapped = nullptr;
    tat_posix::Object * o = tat_posix::object_of(h);
    if (o == nullptr || !o->port) {
        return tat_posix::fail(EINVAL);
    }
    tat_posix::Port & port = *o->port;
    std::unique_lock<std::mutex> lock(port.m);
    if (!port.cv.wait_for(lock, std::chrono::milliseconds(milliseconds), [&] { return !port.packets.empty(); })) {
        return tat_posix::fail(ETIMEDOUT);
    }
    const tat_posix::Packet p = port.packets.front();
    port.packets.pop_front();
    *bytes = p.bytes;
    *key = p.key;
    *overlapped = p.overlapped;
    return p.error != 0u ? tat_posix::fail(static_cast<int>(p.error)) : 1;
}

// Reads that have not started come back as cancelled. Reads that run already end normally.
inline BOOL CancelIoEx(HANDLE h, OVERLAPPED * one) noexcept {
    tat_posix::File * f = tat_posix::file_of(h);
    if (f == nullptr || !f->port || one != nullptr) {
        return tat_posix::fail(EINVAL);
    }
    tat_posix::cancel_waiting(*f);
    return 1;
}

// ---------------------------------------------------------------- memory

inline void * VirtualAlloc(void *, size_t bytes, DWORD, DWORD) noexcept {
    void * p = nullptr;
    const int error = ::posix_memalign(&p, 4096u, bytes);
    if (error != 0) {
        tat_posix::fail(error);
        return nullptr;
    }
    std::memset(p, 0, bytes);
    return p;
}

inline BOOL VirtualFree(void * p, size_t, DWORD) noexcept {
    if (!tat_posix::read_left_behind()) std::free(p);
    return 1;
}

// MemAvailable of the whole machine. A smaller limit of a container is not seen here.
inline BOOL GlobalMemoryStatusEx(MEMORYSTATUSEX * m) {
    m->ullTotalPhys = tat_posix::proc_kib("/proc/meminfo", "MemTotal:");
    m->ullAvailPhys = tat_posix::proc_kib("/proc/meminfo", "MemAvailable:");
    return m->ullTotalPhys == 0u || m->ullAvailPhys == 0u ? tat_posix::fail(ENOENT) : 1;
}

inline HANDLE GetCurrentProcess() noexcept { return nullptr; }

inline BOOL GetProcessMemoryInfo(HANDLE, PROCESS_MEMORY_COUNTERS * m, DWORD) {
    m->PeakWorkingSetSize = static_cast<size_t>(tat_posix::proc_kib("/proc/self/status", "VmHWM:"));
    return m->PeakWorkingSetSize == 0u ? tat_posix::fail(ENOENT) : 1;
}

// ---------------------------------------------------------------- text, time, process

inline int MultiByteToWideChar(unsigned, DWORD, const char * s, int n, wchar_t * out, int room) noexcept {
    int count = 0;
    for (size_t at = 0u; at < static_cast<size_t>(n); count++) {
        const int64_t c = tat_posix::next_char(s, static_cast<size_t>(n), at);
        if (c < 0 || (out != nullptr && count >= room)) {
            return tat_posix::fail(c < 0 ? EILSEQ : ERANGE);
        }
        if (out != nullptr) out[count] = static_cast<wchar_t>(c);
    }
    return count;
}

inline int WideCharToMultiByte(unsigned, DWORD, const wchar_t * w, int n, char * out, int room, const char *, BOOL *) {
    std::string s;
    for (int i = 0; i < n; i++) {
        tat_posix::append_utf8(static_cast<uint32_t>(w[i]), s);
    }
    if (out != nullptr) {
        if (s.size() > static_cast<size_t>(room)) {
            return tat_posix::fail(ERANGE);
        }
        std::memcpy(out, s.data(), s.size());
    }
    return static_cast<int>(s.size());
}

// $TMPDIR or /tmp, with a separator at the end
inline DWORD GetTempPathW(DWORD room, wchar_t * out) {
    const char * env = std::getenv("TMPDIR");
    std::string dir = env != nullptr && env[0] != '\0' ? env : "/tmp";
    if (dir.back() != '/') dir += '/';
    const int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, dir.data(), static_cast<int>(dir.size()), out, static_cast<int>(room) - 1);
    out[n] = L'\0';
    return static_cast<DWORD>(n);
}

inline ULONGLONG tat_posix_nanoseconds() noexcept {
    timespec t;
    ::clock_gettime(CLOCK_MONOTONIC, &t);
    return static_cast<ULONGLONG>(t.tv_sec) * 1000000000ull + static_cast<ULONGLONG>(t.tv_nsec);
}

inline BOOL QueryPerformanceFrequency(LARGE_INTEGER * f) noexcept {
    f->QuadPart = 1000000000ll;
    return 1;
}

inline BOOL QueryPerformanceCounter(LARGE_INTEGER * c) noexcept {
    c->QuadPart = static_cast<LONGLONG>(tat_posix_nanoseconds());
    return 1;
}

inline ULONGLONG GetTickCount64() noexcept { return tat_posix_nanoseconds() / 1000000ull; }

inline void GetSystemTime(SYSTEMTIME * s) noexcept {
    timespec t;
    ::clock_gettime(CLOCK_REALTIME, &t);
    tm u;
    ::gmtime_r(&t.tv_sec, &u);
    s->wYear = static_cast<WORD>(u.tm_year + 1900);
    s->wMonth = static_cast<WORD>(u.tm_mon + 1);
    s->wDay = static_cast<WORD>(u.tm_mday);
    s->wHour = static_cast<WORD>(u.tm_hour);
    s->wMinute = static_cast<WORD>(u.tm_min);
    s->wSecond = static_cast<WORD>(u.tm_sec);
    s->wMilliseconds = static_cast<WORD>(t.tv_nsec / 1000000);
}

inline DWORD GetCurrentProcessId() noexcept { return static_cast<DWORD>(::getpid()); }

// 0: not set. More than `room`: the size that would be needed
inline DWORD GetEnvironmentVariableA(const char * name, char * out, DWORD room) noexcept {
    const char * v = std::getenv(name);
    if (v == nullptr) {
        tat_posix::fail(ENOENT);
        return 0u;
    }
    const size_t n = std::strlen(v);
    if (n + 1u > room) {
        return static_cast<DWORD>(n + 1u);
    }
    std::memcpy(out, v, n + 1u);
    return static_cast<DWORD>(n);
}

// ---------------------------------------------------------------- loaded libraries

// Only finds a library that is already loaded; it loads nothing.
inline HMODULE GetModuleHandleA(const char * name) {
    tat_posix::FindLibrary f{name, {}};
    ::dl_iterate_phdr(tat_posix::find_library, &f);
    if (f.path.empty()) {
        tat_posix::fail(ENOENT);
        return nullptr;
    }
    void * h = ::dlopen(f.path.c_str(), RTLD_NOLOAD | RTLD_LAZY);
    if (h != nullptr) ::dlclose(h);                                // gives back the extra count; the library stays loaded
    return h;
}

inline DWORD GetModuleFileNameA(HMODULE h, char * out, DWORD room) noexcept {
    link_map * m = nullptr;
    if (h == nullptr || ::dlinfo(h, RTLD_DI_LINKMAP, &m) != 0 || m == nullptr || std::strlen(m->l_name) + 1u > room) {
        tat_posix::fail(ENOENT);
        return 0u;
    }
    std::strcpy(out, m->l_name);
    return static_cast<DWORD>(std::strlen(out));
}

inline FARPROC GetProcAddress(HMODULE h, const char * name) noexcept {
    return reinterpret_cast<FARPROC>(::dlsym(h, name));
}

// ---------------------------------------------------------------- SHA-256

inline NTSTATUS BCryptOpenAlgorithmProvider(BCRYPT_ALG_HANDLE * alg, const wchar_t *, const wchar_t *, ULONG) noexcept {
    static const bool ok = tat_sha256::self_check();
    static char only_one;
    *alg = &only_one;
    return ok ? 0 : -1;
}

inline NTSTATUS BCryptCloseAlgorithmProvider(BCRYPT_ALG_HANDLE, ULONG) noexcept { return 0; }

inline NTSTATUS BCryptGetProperty(BCRYPT_ALG_HANDLE, const wchar_t * name, PUCHAR out, ULONG bytes, ULONG * got, ULONG) noexcept {
    const ULONG value = std::wcscmp(name, BCRYPT_HASH_LENGTH) == 0 ? 32u : 1u;     // the object memory of the caller is not used
    if (bytes != sizeof(value)) {
        return -1;
    }
    std::memcpy(out, &value, sizeof(value));
    *got = sizeof(value);
    return 0;
}

inline NTSTATUS BCryptCreateHash(BCRYPT_ALG_HANDLE, BCRYPT_HASH_HANDLE * hash, PUCHAR, ULONG, PUCHAR, ULONG, ULONG) noexcept {
    *hash = new (std::nothrow) tat_sha256::Hash();
    return *hash == nullptr ? -1 : 0;
}

inline NTSTATUS BCryptHashData(BCRYPT_HASH_HANDLE hash, PUCHAR data, ULONG bytes, ULONG) noexcept {
    static_cast<tat_sha256::Hash *>(hash)->update(data, bytes);
    return 0;
}

inline NTSTATUS BCryptFinishHash(BCRYPT_HASH_HANDLE hash, PUCHAR out, ULONG bytes, ULONG) noexcept {
    if (bytes != 32u) {
        return -1;
    }
    static_cast<tat_sha256::Hash *>(hash)->finish(out);
    return 0;
}

inline NTSTATUS BCryptDestroyHash(BCRYPT_HASH_HANDLE hash) noexcept {
    delete static_cast<tat_sha256::Hash *>(hash);
    return 0;
}

#endif

// ---------------------------------------------------------------- both systems

// Linux: what the loader says about a library that should be loaded and is not, for example that libcudart.so.13 is
// missing. llama.cpp itself skips such a library without a word.
inline std::string tat_why_not_loaded(const std::string & path) {
#ifdef _WIN32
    (void) path;
    return std::string();
#else
    void * h = ::dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (h != nullptr) {
        ::dlclose(h);
        return "ERROR the library itself can be loaded. llama.cpp looks for it in the folder of the program and in the current folder.\n";
    }
    const char * reason = ::dlerror();
    return std::string("ERROR ") + (reason == nullptr ? "unknown reason" : reason) + "\n";
#endif
}
