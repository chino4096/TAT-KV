// Checks engine/platform.hpp. The Windows build uses the real system calls, the Linux build uses the same names made from
// POSIX calls. Both must print the same lines; one check about closing a file is only for Linux.
//   cl /nologo /O2 /EHsc /std:c++17 /utf-8 /I..\engine test_platform.cpp bcrypt.lib
//   g++ -std=c++17 -O2 -pthread -I../engine test_platform.cpp -o test_platform -ldl
//   test_platform <empty folder on a local disk>
#include "platform.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

static int checks = 0, failed = 0;

static void check(const char * what, bool ok) {
    checks++;
    failed += ok ? 0 : 1;
    std::printf("%s %s\n", ok ? "ok    " : "FAILED", what);
}

static std::wstring wide(const std::string & s) {
    const int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), static_cast<int>(s.size()), nullptr, 0);
    std::wstring w(static_cast<size_t>(std::max(n, 0)), L'\0');
    if (n > 0) MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), static_cast<int>(s.size()), &w[0], n);
    return w;
}

static std::string narrow(const std::wstring & w) {
    const int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), nullptr, 0, nullptr, nullptr);
    std::string s(static_cast<size_t>(std::max(n, 0)), '\0');
    if (n > 0) WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()), &s[0], n, nullptr, nullptr);
    return s;
}

static std::string hex(const void * data, size_t n) {
    std::string out;
    char two[3];
    for (size_t i = 0; i < n; i++) {
        std::snprintf(two, sizeof(two), "%02x", static_cast<const unsigned char *>(data)[i]);
        out += two;
    }
    return out;
}

static std::string sha256(const std::vector<uint8_t> & data, size_t step) {
    BCRYPT_ALG_HANDLE alg = nullptr;
    BCRYPT_HASH_HANDLE hash = nullptr;
    ULONG object_bytes = 0, got = 0;
    uint8_t digest[32] = {};
    if (BCryptOpenAlgorithmProvider(&alg, BCRYPT_SHA256_ALGORITHM, nullptr, 0) != 0) return "no provider";
    BCryptGetProperty(alg, BCRYPT_OBJECT_LENGTH, reinterpret_cast<PUCHAR>(&object_bytes), sizeof(object_bytes), &got, 0);
    std::vector<uint8_t> object(object_bytes);
    bool ok = BCryptCreateHash(alg, &hash, object.data(), object_bytes, nullptr, 0, 0) == 0;
    for (size_t at = 0; ok && at < data.size(); at += step) {
        ok = BCryptHashData(hash, const_cast<PUCHAR>(data.data() + at), static_cast<ULONG>(std::min(step, data.size() - at)), 0) == 0;
    }
    ok = ok && BCryptFinishHash(hash, digest, sizeof(digest), 0) == 0;
    BCryptDestroyHash(hash);
    BCryptCloseAlgorithmProvider(alg, 0);
    return ok ? hex(digest, sizeof(digest)) : "failed";
}

static LONGLONG size_of(HANDLE h) {
    LARGE_INTEGER n;
    n.QuadPart = -1;
    return GetFileSizeEx(h, &n) ? n.QuadPart : -1;
}

static bool resize(HANDLE h, LONGLONG n) {
    LARGE_INTEGER to;
    to.QuadPart = n;
    return SetFilePointerEx(h, to, nullptr, FILE_BEGIN) && SetEndOfFile(h);
}

int main(int argc, char ** argv) {
    if (argc != 2) {
        std::printf("test_platform <empty folder on a local disk>\n");
        return 2;
    }
    // ---- text
    const std::string names[4] = {"plain", "caf\xc3\xa9", "\xe6\x97\xa5\xe6\x9c\xac\xe8\xaa\x9e", "\xf0\xa0\xae\xb7"};
    for (const std::string & s : names) {
        check("UTF-8 comes back unchanged", narrow(wide(s)) == s && !wide(s).empty());
    }
    const std::string bad[6] = {"\xff", "a\xc3", "\xc0\xaf", "\xed\xa0\x80", "\xf4\x90\x80\x80", "\xe6\x97z"};
    for (const std::string & s : bad) {
        check("bytes that are not UTF-8 are refused", MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), static_cast<int>(s.size()), nullptr, 0) == 0);
    }

    // ---- SHA-256 around the block border, and in pieces of odd size
    for (size_t n : {size_t(0), size_t(1), size_t(55), size_t(56), size_t(63), size_t(64), size_t(65), size_t(119), size_t(120), size_t(1000003)}) {
        std::vector<uint8_t> data(n);
        for (size_t i = 0; i < n; i++) data[i] = static_cast<uint8_t>((i * 131u + (i >> 8)) & 255u);
        const std::string whole = sha256(data, 1u << 20);
        std::printf("sha256 of %zu bytes: %s\n", n, whole.c_str());
        check("the same in pieces", sha256(data, 77) == whole);
    }

    // ---- files and folders
    const std::wstring root = wide(argv[1]);
    const std::wstring dir = root + TAT_WSEP L"" + wide(names[2]);
    check("a new folder", CreateDirectoryW(dir.c_str(), nullptr) != 0);
    check("the same folder again is refused", CreateDirectoryW(dir.c_str(), nullptr) == 0);
    const std::wstring file = dir + TAT_WSEP L"" + wide(names[1] + names[3]) + L".bin";
    check("a missing file has no attributes", GetFileAttributesW(file.c_str()) == INVALID_FILE_ATTRIBUTES);
    check("a missing file cannot be opened", CreateFileW(file.c_str(), GENERIC_READ, 0, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr) == INVALID_HANDLE_VALUE);

    HANDLE h = CreateFileW(file.c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
    check("a new file", h != INVALID_HANDLE_VALUE);
    HANDLE again = CreateFileW(file.c_str(), GENERIC_WRITE, FILE_SHARE_READ, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
    check("the same new file again is refused", again == INVALID_HANDLE_VALUE && GetLastError() == ERROR_FILE_EXISTS);
    for (const auto & e : std::filesystem::recursive_directory_iterator(std::filesystem::path(root))) {
        const std::string name = e.path().filename().u8string();
        std::printf("name on disk: %s\n", hex(name.data(), name.size()).c_str());
    }
    std::vector<uint8_t> text(300000);
    for (size_t i = 0; i < text.size(); i++) text[i] = static_cast<uint8_t>(i * 7u);
    DWORD n = 0;
    check("write", WriteFile(h, text.data(), 100000, &n, nullptr) && n == 100000);
    check("write goes on where it stopped", WriteFile(h, text.data() + 100000, 200000, &n, nullptr) && n == 200000);
    check("flush", FlushFileBuffers(h) != 0);
    check("size after the writes", size_of(h) == 300000);
    std::vector<uint8_t> back(400000, 0xEEu);
    LARGE_INTEGER to;
    to.QuadPart = 0;
    check("back to the start", SetFilePointerEx(h, to, nullptr, FILE_BEGIN) != 0);
    check("a read ends at the end of the file", ReadFile(h, back.data(), 400000, &n, nullptr) && n == 300000 && !std::memcmp(back.data(), text.data(), 300000));
    check("a read at the end gives 0 bytes", ReadFile(h, back.data(), 10, &n, nullptr) && n == 0);
    check("make the file larger", resize(h, 10485760) && size_of(h) == 10485760);
    to.QuadPart = 5000000;
    check("the new part is zero", SetFilePointerEx(h, to, nullptr, FILE_BEGIN) && ReadFile(h, back.data(), 100000, &n, nullptr) && n == 100000 &&
                                  std::count(back.begin(), back.begin() + 100000, uint8_t(0)) == 100000);
    check("make it smaller", resize(h, 1000) && size_of(h) == 1000);
    check("close", CloseHandle(h) != 0);
    h = CreateFileW(file.c_str(), GENERIC_WRITE, FILE_SHARE_READ, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    check("CREATE_ALWAYS empties the file", h != INVALID_HANDLE_VALUE && size_of(h) == 0);
    CloseHandle(h);
    check("a file is no folder", (GetFileAttributesW(file.c_str()) & FILE_ATTRIBUTE_DIRECTORY) == 0);
    check("a folder is a folder", (GetFileAttributesW(dir.c_str()) & FILE_ATTRIBUTE_DIRECTORY) != 0);
    check("a folder with a file in it stays", RemoveDirectoryW(dir.c_str()) == 0);

    // ---- unbuffered reads through the completion port
    constexpr size_t kBlock = 65536, kCount = 40;
    const std::wstring pages = dir + TAT_WSEP L"pages.bin";
    uint8_t * memory = static_cast<uint8_t *>(VirtualAlloc(nullptr, kBlock * kCount, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
    check("memory starts at a page border and is zero", memory != nullptr && (reinterpret_cast<uintptr_t>(memory) & 4095u) == 0 &&
                                                        std::count(memory, memory + kBlock * kCount, uint8_t(0)) == static_cast<ptrdiff_t>(kBlock * kCount));
    const auto value = [](size_t i) { return static_cast<uint8_t>((i * 31u) ^ (i >> 16)); };
    for (size_t i = 0; i < kBlock * kCount; i++) memory[i] = value(i);
    h = CreateFileW(pages.c_str(), GENERIC_WRITE, FILE_SHARE_READ, nullptr, CREATE_NEW, FILE_FLAG_NO_BUFFERING, nullptr);
    check("unbuffered write", h != INVALID_HANDLE_VALUE && WriteFile(h, memory, static_cast<DWORD>(kBlock * kCount), &n, nullptr) && n == kBlock * kCount && FlushFileBuffers(h));
    CloseHandle(h);
    h = CreateFileW(pages.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
    HANDLE port = CreateIoCompletionPort(h, nullptr, 7, 1);
    check("completion port", h != INVALID_HANDLE_VALUE && port != nullptr);
    std::vector<OVERLAPPED> slots(kCount);
    const auto start = [&](size_t slot, uint64_t offset, DWORD bytes) {
        slots[slot] = OVERLAPPED{};
        slots[slot].Offset = static_cast<DWORD>(offset);
        slots[slot].OffsetHigh = static_cast<DWORD>(offset >> 32);
        return ReadFile(h, memory + slot * kBlock, bytes, nullptr, &slots[slot]) || GetLastError() == ERROR_IO_PENDING;
    };
    DWORD bytes = 0;
    ULONG_PTR key = 0;
    OVERLAPPED * which = nullptr;
    std::memset(memory, 0, kBlock * kCount);
    bool ok = true;
    for (size_t i = 0; i < kCount; i++) ok = start(i, (kCount - 1 - i) * kBlock, kBlock) && ok;
    check("40 reads are taken", ok);
    std::vector<int> seen(kCount, 0);
    for (size_t i = 0; i < kCount; i++) {
        ok = GetQueuedCompletionStatus(port, &bytes, &key, &which, 10000) && bytes == kBlock && key == 7 && which != nullptr && ok;
        if (which != nullptr) seen[static_cast<size_t>(which - slots.data())]++;
    }
    check("40 reads come back, each once", ok && std::count(seen.begin(), seen.end(), 1) == static_cast<ptrdiff_t>(kCount));
    for (size_t i = 0; i < kBlock * kCount; i++) {
        ok = ok && memory[i] == value((kCount - 1 - i / kBlock) * kBlock + i % kBlock);
    }
    check("with the right bytes", ok);
    check("nothing more comes", !GetQueuedCompletionStatus(port, &bytes, &key, &which, 30) && which == nullptr && GetLastError() == WAIT_TIMEOUT);
    ok = start(0, kBlock * kCount - 4096, 8192) && GetQueuedCompletionStatus(port, &bytes, &key, &which, 10000);
    check("a read over the end gives the part that exists", ok && bytes == 4096);
    ok = start(0, kBlock * kCount, 4096) ? !GetQueuedCompletionStatus(port, &bytes, &key, &which, 10000) && which == &slots[0] : true;
    check("a read behind the end fails with end of file", ok && GetLastError() == ERROR_HANDLE_EOF);
    ok = true;
    for (size_t i = 0; i < kCount; i++) ok = start(i, i * kBlock, kBlock) && ok;
    CancelIoEx(h, nullptr);
    size_t came = 0;
    for (size_t i = 0; i < kCount; i++) {
        GetQueuedCompletionStatus(port, &bytes, &key, &which, 10000);
        came += which != nullptr ? 1u : 0u;
    }
    check("after a cancel every read still comes back", ok && came == kCount);
    check("the file can be used after a cancel", start(3, 0, kBlock) && GetQueuedCompletionStatus(port, &bytes, &key, &which, 10000) && which == &slots[3] && bytes == kBlock);
    CloseHandle(h);
    CloseHandle(port);
    VirtualFree(memory, 0, MEM_RELEASE);

#ifndef _WIN32
    // ---- closing while reads run: afterwards nobody may write into the memory
    constexpr size_t kWhole = kBlock * kCount;
    uint8_t * large = static_cast<uint8_t *>(VirtualAlloc(nullptr, kWhole * kCount, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
    int changed = 0;
    ok = large != nullptr;
    for (int round = 0; ok && round < 5; round++) {
        h = CreateFileW(pages.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
        port = CreateIoCompletionPort(h, nullptr, 7, 1);
        for (size_t i = 0; i < kCount; i++) {
            slots[i] = OVERLAPPED{};
            ok = (ReadFile(h, large + i * kWhole, static_cast<DWORD>(kWhole), nullptr, &slots[i]) || GetLastError() == ERROR_IO_PENDING) && ok;
        }
        CloseHandle(h);
        std::memset(large, 0xEE, kWhole * kCount);
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        changed += std::count(large, large + kWhole * kCount, uint8_t(0xEE)) == static_cast<ptrdiff_t>(kWhole * kCount) ? 0 : 1;
        CloseHandle(port);
    }
    check("after a close no read writes into the memory", ok && changed == 0);
    VirtualFree(large, 0, MEM_RELEASE);
#endif

    // ---- a file that removes itself, a rename over a file, cleaning up
    const std::wstring own = dir + TAT_WSEP L"own.bin";
    h = CreateFileW(own.c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr, CREATE_NEW, FILE_FLAG_DELETE_ON_CLOSE, nullptr);
    check("delete on close: the file is there while it is open", h != INVALID_HANDLE_VALUE && GetFileAttributesW(own.c_str()) != INVALID_FILE_ATTRIBUTES);
    CloseHandle(h);
    check("delete on close: the file is gone", GetFileAttributesW(own.c_str()) == INVALID_FILE_ATTRIBUTES);
    std::error_code ec;
    std::filesystem::rename(std::filesystem::path(pages), std::filesystem::path(file), ec);
    check("a rename replaces the old file", !ec && GetFileAttributesW(pages.c_str()) == INVALID_FILE_ATTRIBUTES &&
                                            std::filesystem::file_size(std::filesystem::path(file), ec) == kBlock * kCount);
    check("delete", DeleteFileW(file.c_str()) != 0 && DeleteFileW(file.c_str()) == 0);
    check("remove the empty folder", RemoveDirectoryW(dir.c_str()) != 0 && GetFileAttributesW(dir.c_str()) == INVALID_FILE_ATTRIBUTES);

    // ---- machine
    ULARGE_INTEGER available, total, all;
    check("disk space", GetDiskFreeSpaceExW(root.c_str(), &available, &total, &all) && available.QuadPart > 0 && available.QuadPart <= total.QuadPart);
    MEMORYSTATUSEX m;
    m.dwLength = sizeof(m);
    check("memory", GlobalMemoryStatusEx(&m) && m.ullAvailPhys > 0 && m.ullAvailPhys <= m.ullTotalPhys);
    LARGE_INTEGER f, t0, t1;
    check("clock", QueryPerformanceFrequency(&f) && f.QuadPart > 0 && QueryPerformanceCounter(&t0) && QueryPerformanceCounter(&t1) && t1.QuadPart >= t0.QuadPart && GetTickCount64() > 0);
    SYSTEMTIME s;
    GetSystemTime(&s);
    check("date", s.wYear >= 2026 && s.wMonth >= 1 && s.wMonth <= 12 && s.wDay >= 1 && s.wDay <= 31 && s.wHour < 24 && s.wMinute < 60 && s.wMilliseconds < 1000);
    char env[8];
    check("a variable that is not set", GetEnvironmentVariableA("TATKV_TEST_NOT_SET", env, sizeof(env)) == 0);
    wchar_t temp[MAX_PATH];
    const DWORD len = GetTempPathW(MAX_PATH, temp);
    check("temporary folder", len > 0 && temp[len - 1] == TAT_WSEP[0] && (GetFileAttributesW(temp) & FILE_ATTRIBUTE_DIRECTORY) != 0);
#ifdef _WIN32
    const char * const library = "kernel32.dll", * const function = "GetTickCount64";
#else
    const char * const library = "libc.so", * const function = "malloc";
#endif
    char path[MAX_PATH];
    HMODULE module = GetModuleHandleA(library);
    check("a loaded library", module != nullptr && GetModuleFileNameA(module, path, MAX_PATH) > 0 && std::filesystem::exists(path));
    check("a function in it", GetProcAddress(module, function) != nullptr && GetProcAddress(module, "no_such_function") == nullptr);
    check("a library that is not loaded", GetModuleHandleA(TAT_LIBRARY("not-loaded")) == nullptr);

    std::printf("%s: %d of %d checks failed\n", failed ? "FAILED" : "OK", failed, checks);
    return failed ? 1 : 0;
}
