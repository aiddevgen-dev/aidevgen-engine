// aidevgenengine: standalone test for common/aidev-rotation.{h,cpp} (ID N1 -- library utility with a test;
// nothing in the model path calls it yet). Checks:
//   1. aidev_make_hadamard produces an orthonormal matrix (max |H * H^T - I| < 1e-5) for every power of two from
//      16 to 4096, and for every Paley-based size (m * 2^j, m in {12, 20, 68}) up to 4096.
//   2. aidev_fwht_inplace applied twice recovers the input scaled by n: fwht(fwht(x)) / n == x.
//   3. aidev_hadamard_base matches the documented m-search order on a few representative sizes.
//
// Also compiled and run standalone (single-file, against only common/aidev-rotation.cpp) with the clang in
// D:\newmodeltesting\runtime\buildtools\llvm\... during development -- see
// D:\newmodeltesting\engine\wt-logs\rotation_notes.md for the exact command and its output. That direct run is
// a library-utility unit test, not a model run, so it is allowed under BRIEF.md rule 6.
//
// MIT License, Copyright (c) 2023-2026 The ggml authors (see LICENSE in the repo root).

#include "aidev-rotation.h"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

static bool check_orthogonal(int64_t n, const char * label) {
    std::vector<float> H;
    if (!aidev_make_hadamard(n, H)) {
        std::fprintf(stderr, "[FAIL] %s n=%lld: aidev_make_hadamard returned false\n", label, (long long) n);
        return false;
    }
    if ((int64_t) H.size() != n * n) {
        std::fprintf(stderr, "[FAIL] %s n=%lld: wrong matrix size %zu\n", label, (long long) n, H.size());
        return false;
    }

    double max_err = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const float * ri = H.data() + i * n;
        for (int64_t j = 0; j < n; ++j) {
            const float * rj = H.data() + j * n;
            double        dot = 0.0;
            for (int64_t k = 0; k < n; ++k) {
                dot += (double) ri[k] * (double) rj[k];
            }
            const double want = (i == j) ? 1.0 : 0.0;
            const double err  = std::fabs(dot - want);
            if (err > max_err) {
                max_err = err;
            }
        }
    }

    const bool ok = max_err < 1e-5;
    std::printf("[%s] orthogonal  %-8s n=%-5lld  max|H H^T - I| = %.3e\n", ok ? "PASS" : "FAIL", label,
                (long long) n, max_err);
    return ok;
}

static bool check_fwht_involution(int64_t n) {
    std::mt19937                          rng(12345u + (unsigned) n);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float>                    x(n), orig(n);
    for (int64_t i = 0; i < n; ++i) {
        x[i]    = dist(rng);
        orig[i] = x[i];
    }

    aidev_fwht_inplace(x.data(), n);
    aidev_fwht_inplace(x.data(), n);

    double max_err = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const double err = std::fabs((double) x[i] / (double) n - (double) orig[i]);
        if (err > max_err) {
            max_err = err;
        }
    }

    const bool ok = max_err < 1e-4;
    std::printf("[%s] fwht-invol           n=%-5lld  max|fwht(fwht(x))/n - x| = %.3e\n", ok ? "PASS" : "FAIL",
                (long long) n, max_err);
    return ok;
}

static bool check_hadamard_base_sanity() {
    struct case_t {
        int64_t n;
        int     want;
    };
    const case_t cases[] = {
        { 1, 1 }, { 2, 1 }, { 16, 1 }, { 4096, 1 }, { 12, 12 }, { 24, 12 }, { 3072, 12 },
        { 20, 20 }, { 40, 20 }, { 68, 68 }, { 136, 68 }, { 13, 0 }, { 3, 0 }, { 0, 0 }, { -5, 0 },
    };
    bool ok = true;
    for (const auto & c : cases) {
        const int got = aidev_hadamard_base(c.n);
        if (got != c.want) {
            std::fprintf(stderr, "[FAIL] aidev_hadamard_base(%lld) = %d, want %d\n", (long long) c.n, got, c.want);
            ok = false;
        }
    }
    std::printf("[%s] aidev_hadamard_base sanity\n", ok ? "PASS" : "FAIL");
    return ok;
}

static bool check_rotate_rows_roundtrip(int64_t n) {
    std::vector<float> H;
    if (!aidev_make_hadamard(n, H)) {
        std::fprintf(stderr, "[FAIL] rotate-rows n=%lld: aidev_make_hadamard returned false\n", (long long) n);
        return false;
    }
    // H is orthonormal, so applying it twice (with the second application against H^T, i.e. rotating by the
    // transpose) must recover the original rows: aidev_rotate_rows(H * row) then aidev_rotate_rows(H^T * .) == row.
    std::vector<float> Ht((size_t) n * n);
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j < n; ++j) {
            Ht[(size_t) i * n + j] = H[(size_t) j * n + i];
        }
    }

    const int64_t       n_rows = 3;
    std::mt19937         rng(999u + (unsigned) n);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::vector<float> in((size_t) n_rows * n), rotated((size_t) n_rows * n), back((size_t) n_rows * n);
    for (auto & v : in) {
        v = dist(rng);
    }

    aidev_rotate_rows(in.data(), rotated.data(), n_rows, n, H);
    aidev_rotate_rows(rotated.data(), back.data(), n_rows, n, Ht);

    double max_err = 0.0;
    for (size_t i = 0; i < in.size(); ++i) {
        const double err = std::fabs((double) back[i] - (double) in[i]);
        if (err > max_err) {
            max_err = err;
        }
    }
    const bool ok = max_err < 1e-3;
    std::printf("[%s] rotate-rows roundtrip n=%-5lld  max|H^T(H x) - x| = %.3e\n", ok ? "PASS" : "FAIL",
                (long long) n, max_err);
    return ok;
}

int main() {
    bool all_ok = true;

    for (int64_t n = 16; n <= 4096; n *= 2) {
        all_ok &= check_orthogonal(n, "pow2");
        all_ok &= check_fwht_involution(n);
    }

    for (const int m : { 12, 20, 68 }) {
        for (int64_t n = m; n <= 4096; n *= 2) {
            char label[16];
            std::snprintf(label, sizeof(label), "paley%d", m);
            all_ok &= check_orthogonal(n, label);
        }
    }

    all_ok &= check_hadamard_base_sanity();

    all_ok &= check_rotate_rows_roundtrip(64);
    all_ok &= check_rotate_rows_roundtrip(24);   // m=12 Paley-Kronecker size
    all_ok &= check_rotate_rows_roundtrip(68);   // pure Paley size

    std::printf(all_ok ? "\nALL TESTS PASSED\n" : "\nSOME TESTS FAILED\n");
    return all_ok ? 0 : 1;
}
