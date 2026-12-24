#pragma once

// A copy of an output head with 1 bit per weight. It finds the rows that can have one of the best scores, only those are read from the head.
//
// Each row minus the mean row is rotated (random signs and Hadamard transforms), then only the signs are kept. The rotation spreads the values evenly,
// so the signs and two numbers per row give an estimate of the score and the size of its error, see "RaBitQ" (arXiv 2405.12497).
//
// The copy is an I8 tensor [block_size, 2 + n_blocks]: the mean row, the random signs, then blocks of 32 rows.
// A block has the 32 factors, the 32 error sizes and the signs, 32 rows side by side for table lookups of 4 bits.

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

struct ggml_head_screen {
    static constexpr int64_t block_rows = 32;
    static constexpr int64_t block_head = 2*block_rows*sizeof(float);

    static bool    supports  (int64_t n)      { return n >= 64 && n % 16 == 0; }
    static int64_t block_size(int64_t n)      { return block_head + block_rows*(n/8); }
    static int64_t n_blocks  (int64_t n_rows) { return (n_rows + block_rows - 1)/block_rows; }

    // the byte of row r in a group of 32 bytes: the order in which the AVX2 kernel gets the sums
    static int lane(int r) {
        const int g = r/8; // 0: even bytes, 2: odd bytes, 1 and 3: the high halves
        const int i = r%8;
        return (i/4)*16 + (g%2)*8 + (i%4)*2 + g/2;
    }

    static int64_t pow2(int64_t n) {
        int64_t p = 1;
        while (2*p <= n) {
            p *= 2;
        }
        return p;
    }

    // a length that is not a power of two gets a fourth round, the windows of the rounds overlap
    static int n_rounds(int64_t n) { return pow2(n) == n ? 3 : 4; }

    static void make_signs(uint8_t * signs, int64_t n) {
        uint64_t s = 0x9e3779b97f4a7c15ull;
        for (int64_t i = 0; i < n_rounds(n)*(n/8); ++i) {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            signs[i] = (uint8_t) (s >> 32);
        }
    }

    static void rotate(float * x, int64_t n, const uint8_t * signs) {
        const int64_t p     = pow2(n);
        const float   scale = 1.0f/std::sqrt((float) p);
        for (int r = 0; r < n_rounds(n); ++r) {
            const uint8_t * s = signs + r*(n/8);
            for (int64_t i = 0; i < n; ++i) {
                x[i] = (s[i/8] >> (i%8)) & 1 ? -x[i] : x[i];
            }
            float * y = r % 2 ? x + (n - p) : x;
            for (int64_t h = 1; h < p; h *= 2) {
                for (int64_t i = 0; i < p; i += 2*h) {
                    for (int64_t j = i; j < i + h; ++j) {
                        const float a = y[j];
                        const float b = y[j + h];
                        y[j]     = a + b;
                        y[j + h] = a - b;
                    }
                }
            }
            for (int64_t i = 0; i < p; ++i) {
                y[i] *= scale;
            }
        }
    }

    // rows: [n, n_rows <= 32], changed by the call
    static void encode_block(uint8_t * block, float * rows, int64_t n, int64_t n_rows, const float * mean, const uint8_t * signs) {
        float   * factor = (float *) block;
        float   * error  = factor + block_rows;
        uint8_t * code   = block + block_head;

        memset(code, 0, block_rows*(n/8));
        for (int64_t r = 0; r < block_rows; ++r) {
            factor[r] = 0.0f;
            error[r]  = -INFINITY; // no row: its limit is never reached
        }
        for (int64_t r = 0; r < n_rows; ++r) {
            float * x = rows + r*n;
            double sq = 0.0;
            for (int64_t i = 0; i < n; ++i) {
                x[i] -= mean[i];
                sq += (double) x[i]*x[i];
            }
            rotate(x, n, signs);
            double ab = 0.0;
            for (int64_t i = 0; i < n; ++i) {
                ab += std::fabs(x[i]);
                if (x[i] >= 0.0f) {
                    code[(i/8)*block_rows + lane((int) r)] |= (uint8_t) (1 << (i%8));
                }
            }
            error[r] = 0.0f;
            if (ab > 0.0) {
                // the score is factor*(signs*x), cs is the cosine between the row and its signs
                const double cs2 = ab*ab/(sq*n);
                factor[r] = (float) (sq/ab);
                error[r]  = (float) std::sqrt(sq*(cs2 < 1.0 ? 1.0 - cs2 : 0.0)/cs2/(n - 1));
            }
        }
    }
};
