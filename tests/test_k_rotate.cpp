// Checks that the AVX2 and the AVX-512 version of engine/k_rotate.hpp give identical bytes. Needs a CPU with AVX-512.
//   cl /nologo /O2 /EHsc /std:c++17 /utf-8 /arch:AVX2 /I..\engine test_k_rotate.cpp
//   test_k_rotate.exe [pages.bin of a saved text]
#include "k_rotate.hpp"
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <vector>
using namespace x15_krot;

int main(int argc, char ** argv) {
    if (!cpu_has_avx512f()) { std::printf("this CPU has no AVX-512: nothing to compare\n"); return 0; }
    std::mt19937_64 g(20261227);
    const size_t rows = 4096;
    std::vector<uint8_t> src(rows * kRowBytes), a(src.size()), b(src.size());
    size_t bad = 0, cases = 0;
    auto check = [&](const char * name) {
        for (int64_t delta : {int64_t(1), int64_t(63), int64_t(1000), int64_t(65537), int64_t(400001), int64_t(933888), int64_t(-5000)}) {
            const Turn r(delta);
            avx512::rotate_rows(src.data(), a.data(), rows, r);
            avx2::rotate_rows(src.data(), b.data(), rows, r);
            cases += rows;
            for (size_t i = 0; i < rows; i++) {
                if (!std::memcmp(&a[i * kRowBytes], &b[i * kRowBytes], kRowBytes)) continue;
                if (!bad) std::printf("different: %s, distance %lld, row %zu\n", name, static_cast<long long>(delta), i);
                bad++;
            }
        }
    };
    for (int round = 0; round < 6; round++) {
        for (auto & x : src) x = static_cast<uint8_t>(g());
        for (size_t i = 0; i < src.size() / 18; i++) {          // scales that are finite numbers; one round is all zero, one round very small
            uint16_t h = static_cast<uint16_t>(g());
            h = static_cast<uint16_t>((h & 0x83FF) | ((round == 5 ? 0 : 5 + g() % 18) << 10));
            if (round == 4) h = 0;
            src[i * 18] = static_cast<uint8_t>(h & 255);
            src[i * 18 + 1] = static_cast<uint8_t>(h >> 8);
        }
        check("random");
    }
    if (argc > 1) {                                             // real pages: a header of 4,096 bytes, then 36,864 bytes of keys and 36,864 of values each
        std::ifstream f(argv[1], std::ios::binary);
        size_t got = 0;
        for (uint64_t p = 1000; got < rows; p += 4999) {
            f.seekg(4096 + static_cast<std::streamoff>(p % 60000) * 73728);
            f.read(reinterpret_cast<char *>(&src[got * kRowBytes]), 64 * kRowBytes);
            if (!f) { std::printf("cannot read %s\n", argv[1]); return 2; }
            got += 64;
        }
        check("saved pages");
    }
    std::normal_distribution<float> n;
    std::vector<float> m(256 * 512), x(m.size()), y(m.size());
    for (auto & v : m) v = n(g);
    for (int64_t delta : {int64_t(7), int64_t(70000), int64_t(467000)}) {
        const Turn r(delta);
        avx512::rotate_mean(m.data(), x.data(), 512, r);
        avx2::rotate_mean(m.data(), y.data(), 512, r);
        cases += 512;
        if (std::memcmp(x.data(), y.data(), x.size() * 4)) { std::printf("different: page means\n"); bad++; }
    }
    std::printf("%s: %zu of %zu rows differ\n", bad ? "FAILED" : "OK", bad, cases);
    return bad ? 1 : 0;
}
