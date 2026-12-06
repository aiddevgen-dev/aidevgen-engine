// aidevgenengine: ported from nari-llama.cpp ggml/src/ggml-trellis.cpp:14-75,161-177 (MIT), changed: see
// aidev-rotation.h for the full note. Summary of the mapping from the original (anonymous-namespace names there,
// `trl_*`) to this file:
//   trl_chi            -> aidev_chi (unchanged logic, kept file-local)
//   trl_make_paley      -> aidev_make_paley (was a compile-time constexpr table for exactly m in {12,20,68} built
//                          into fixed 68x68-backed structs; here a plain runtime builder, since this engine needs
//                          the matrix built once per rotation size rather than baked in at compile time)
//   trl_pow2            -> aidev_is_pow2
//   trl_fwht            -> aidev_fwht_inplace (dropped the trailing `* c` normalization pass)
//   ggml_trellis_hadfull_m -> aidev_hadamard_base (identical m-search order: 1, 12, 20, 68)
// aidev_make_hadamard and aidev_rotate_rows are new: the original file never materializes a dense H matrix or
// applies a transform to a batch of row vectors, it only ever runs the butterfly/cross transforms in place on one
// vector at a time (trl_fwht, trl_cross) as part of decoding a NariQ-coded tensor.
//
// MIT License, Copyright (c) 2023-2026 The ggml authors (see LICENSE in the repo root).

#include "aidev-rotation.h"

#include <algorithm>
#include <cassert>
#include <cmath>

bool aidev_is_pow2(int64_t n) {
    return n > 0 && (n & (n - 1)) == 0;
}

void aidev_fwht_inplace(float * x, int64_t n) {
    assert(aidev_is_pow2(n));
    for (int64_t h = 1; h < n; h *= 2) {
        for (int64_t i = 0; i < n; i += 2 * h) {
            for (int64_t j = i; j < i + h; ++j) {
                const float a = x[j], b = x[j + h];
                x[j]     = a + b;
                x[j + h] = a - b;
            }
        }
    }
}

int aidev_hadamard_base(int64_t n) {
    for (const int m : { 1, 12, 20, 68 }) {
        if (n >= m && n % m == 0 && aidev_is_pow2(n / m)) {
            return m;
        }
    }
    return 0;
}

namespace {

// Quadratic character chi(d) mod q, as in nari-llama.cpp's trl_chi.
int aidev_chi(int d, int q) {
    d = ((d % q) + q) % q;
    if (d == 0) {
        return 0;
    }
    for (int i = 1; i < q; ++i) {
        if ((i * i) % q == d) {
            return 1;
        }
    }
    return -1;
}

// Fills H (n x n, row-major) with the unnormalized recursive Sylvester-Hadamard matrix (entries +-1), n a power
// of two. Row a of this matrix is exactly aidev_fwht_inplace applied to the a-th standard basis vector, which is
// how it is built here: this keeps it mechanically consistent with aidev_fwht_inplace (same butterfly network),
// rather than re-deriving the closed form independently.
void aidev_sylvester(int64_t n, std::vector<float> & H) {
    H.assign((size_t) n * (size_t) n, 0.0f);
    std::vector<float> e((size_t) n);
    for (int64_t a = 0; a < n; ++a) {
        std::fill(e.begin(), e.end(), 0.0f);
        e[a] = 1.0f;
        aidev_fwht_inplace(e.data(), n);
        std::copy(e.begin(), e.end(), H.begin() + a * n);
    }
}

} // namespace

bool aidev_make_paley(int m, std::vector<float> & H) {
    if (m != 12 && m != 20 && m != 68) {
        return false;
    }
    const int q = m - 1;
    H.assign((size_t) m * (size_t) m, 0.0f);
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < m; ++j) {
            const int s = i == 0 ? (j > 0 ? 1 : 0) : (j == 0 ? -1 : aidev_chi(j - i, q));
            H[(size_t) i * m + j] = (float) (s + (i == j ? 1 : 0));
        }
    }
    return true;
}

bool aidev_make_hadamard(int64_t n, std::vector<float> & H) {
    const int m = aidev_hadamard_base(n);
    if (m == 0) {
        return false;
    }
    if (m == 1) {
        aidev_sylvester(n, H);
        const float c = (float) std::pow((double) n, -0.5);
        for (float & v : H) {
            v *= c;
        }
        return true;
    }
    std::vector<float> hm;
    if (!aidev_make_paley(m, hm)) {
        return false;
    }
    const int64_t run = n / m;
    std::vector<float> hrun;
    aidev_sylvester(run, hrun);
    const float c_m   = (float) std::pow((double) m, -0.5);
    const float c_run = (float) std::pow((double) run, -0.5);
    // Kronecker product H = H_m (x) H_run: block (a, b) of H (size run x run) is H_m[a][b] * H_run, each factor
    // normalized so that H * H^T == (H_m H_m^T / m) (x) (H_run H_run^T / run) == I_m (x) I_run == I_n.
    H.assign((size_t) n * (size_t) n, 0.0f);
    for (int a = 0; a < m; ++a) {
        for (int b = 0; b < m; ++b) {
            const float s = hm[(size_t) a * m + b] * c_m;
            for (int64_t i = 0; i < run; ++i) {
                float *       out_row = H.data() + (size_t) (a * run + i) * n + b * run;
                const float * in_row  = hrun.data() + (size_t) i * run;
                for (int64_t j = 0; j < run; ++j) {
                    out_row[j] = s * in_row[j] * c_run;
                }
            }
        }
    }
    return true;
}

void aidev_rotate_rows(const float * in, float * out, int64_t n_rows, int64_t n, const std::vector<float> & H) {
    assert((int64_t) H.size() == n * n);
    std::vector<float> tmp((size_t) n);
    for (int64_t r = 0; r < n_rows; ++r) {
        const float * row = in + r * n;
        for (int64_t a = 0; a < n; ++a) {
            const float * hrow = H.data() + a * n;
            float         sum  = 0.0f;
            for (int64_t b = 0; b < n; ++b) {
                sum += hrow[b] * row[b];
            }
            tmp[a] = sum;
        }
        std::copy(tmp.begin(), tmp.end(), out + r * n);
    }
}
