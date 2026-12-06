// aidevgenengine: ported from nari-llama.cpp ggml/src/ggml-trellis.cpp:14-75,161-177 (MIT), changed: extracted
// the Sylvester/Paley Hadamard-rotation builders out of nari's trellis-decode file into a standalone, GGML-free
// host utility; renamed trl_* -> aidev_*; dropped the per-call scale factor from trl_fwht (aidev_fwht_inplace is
// now the unnormalized butterfly network only, so calling it twice scales by n -- callers that want the
// orthonormal matrix itself should use aidev_make_hadamard, which is new: the original file never materializes a
// dense H, it only ever applies the transform in place via trl_fwht / trl_cross). aidev_make_paley is a runtime
// function covering the same three sizes (12, 20, 68) that trl_make_paley built as compile-time constexpr tables.
// aidev_rotate_rows is new.
//
// Purpose: reusable building block for a later "rotated low-bit experts" experiment (not wired into any model
// path yet -- ID N1, no runtime env var, library utility with its own test). The idea: before quantizing a weight
// matrix W to a low-bit type, rotate it with an orthogonal matrix H (W' = H * W, or applied per-row/per-column via
// aidev_rotate_rows) so that outlier magnitude is spread across each row instead of concentrated in a few
// channels; this is known to reduce quantization error for low-bit formats. At inference time the inverse
// rotation H^T is re-applied as a plain MUL_MAT against an F32/F16 matrix (H is orthonormal, so H^T H = I and the
// net math is unchanged: y = W x = (H^T H W) x = H^T (H W) x = H^T W' x). See nari-llama.cpp's nariq/FORMAT.md for
// how nari's own NariQ coded-weight format assembles the full thing (per-part shards, gathers, fp16 scales); this
// header only provides the rotation-matrix pieces (FWHT, Paley construction, dense H, row-wise apply), not a
// quantization format or a GGML op.
//
// MIT License, Copyright (c) 2023-2026 The ggml authors (see LICENSE in the repo root).

#pragma once

#include <cstdint>
#include <vector>

// Returns true if n is a power of two (n >= 1).
bool aidev_is_pow2(int64_t n);

// In-place Sylvester fast Walsh-Hadamard transform of x[0..n), n a power of two (n >= 1). This is the
// bit-identical butterfly network from nari-llama.cpp's trl_fwht, minus the final per-call scale multiply:
// unnormalized, so applying it twice multiplies every value by exactly n (divide by n to invert). Callers that
// want an orthonormal transform should use aidev_make_hadamard instead, which folds the 1/sqrt(n) normalization
// into the explicit matrix.
void aidev_fwht_inplace(float * x, int64_t n);

// If n is of a size this header supports (n = m * 2^j for m in {1, 12, 20, 68}, j >= 0), returns the base m
// (1 means n is itself a pure power of two); returns 0 if n is not of a supported size. Same search order as
// nari-llama.cpp's ggml_trellis_hadfull_m (checks 1, then 12, 20, 68, in that order).
int aidev_hadamard_base(int64_t n);

// Builds the m x m Paley-construction Hadamard matrix (entries +-1, row-major) for m in {12, 20, 68}; returns
// false for any other m. Ported from nari-llama.cpp's trl_make_paley / trl_chi (quadratic character construction:
// H = I + S with S[0][j] = 1, S[j][0] = -1 for j > 0, S[i][j] = chi(j - i) mod (m - 1) otherwise).
bool aidev_make_paley(int m, std::vector<float> & H);

// Builds the n x n orthonormal rotation matrix H (row-major) for any n supported by aidev_hadamard_base: a
// recursive Sylvester construction when n is a power of two, otherwise the Kronecker product of the m x m
// normalized Paley matrix with the (n/m) x (n/m) normalized Sylvester matrix. Normalized so that H * H^T == I to
// float32 rounding (max abs error well under 1e-5 for n up to a few thousand). Returns false if n is not
// supported.
bool aidev_make_hadamard(int64_t n, std::vector<float> & H);

// Applies H (n x n row-major, as returned by aidev_make_hadamard) to each of n_rows row vectors of length n:
// out[r] = H * in[r], treating each row as a column vector. in and out may be the same pointer (row-by-row
// aliasing is handled internally via a temporary); out must be preallocated to n_rows * n floats. Host-side
// building block for rotating a weight matrix's rows (or a batch of activation vectors) before quantizing / after
// loading; does not touch any GGML tensor type so it can be unit-tested standalone and reused from either a
// converter-side tool or a later graph-building op.
void aidev_rotate_rows(const float * in, float * out, int64_t n_rows, int64_t n, const std::vector<float> & H);
