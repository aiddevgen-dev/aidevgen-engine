#include "idx-scan.h"

#include "ggml-cpu-impl.h"
#include "ggml-impl.h"
#include "ggml-quants.h"
#include "ops.h"
#include "simd-mappings.h"
#include "vec.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>

// ggml_vec_dot_f32() adds up in this way only where it uses 8 floats per register, so the kernel for 4 keys at once is for those
// processors alone. All others take ggml_vec_dot_f32() itself: the scores have to be the same bit for bit
#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__) && !defined(__AVX512F__)
#define IDX_SCAN_AVX2
#endif

//
// scores
//

// blocks whose keys are turned into F32 at once. All tokens of the step are scored on them while they are in the first cache
static constexpr int64_t SCAN_PIECE = 32;

// most blocks a thread takes at once, fewer in a short chat: every thread gets some
static constexpr int64_t SCAN_CHUNK = 1024;

size_t ggml_idx_scan_work_size(const ggml_tensor * node, int n_tasks) {
    return n_tasks*GGML_PAD(SCAN_PIECE*node->src[1]->ne[0]*sizeof(float), CACHE_LINE_SIZE) + CACHE_LINE_SIZE;
}

bool ggml_idx_scan_supported(const ggml_tensor * node) {
    const ggml_type type = node->src[1]->type;
    return type == GGML_TYPE_F32 || ggml_get_type_traits(type)->to_float != nullptr;
}

#if defined(IDX_SCAN_AVX2)
// one block of 32 values. An integer times the scale, as in dequantize_row_q4_0() and dequantize_row_q8_0()
static inline void values_x32(__m256i x, float scale, float * dst) {
    const __m256  d  = _mm256_set1_ps(scale);
    const __m128i x0 = _mm256_castsi256_si128(x);
    const __m128i x1 = _mm256_extracti128_si256(x, 1);
    _mm256_storeu_ps(dst +  0, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(x0)), d));
    _mm256_storeu_ps(dst +  8, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_unpackhi_epi64(x0, x0))), d));
    _mm256_storeu_ps(dst + 16, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(x1)), d));
    _mm256_storeu_ps(dst + 24, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_unpackhi_epi64(x1, x1))), d));
}
#endif

// a stored key as F32, the same values as ggml_get_rows() gives
static void key_to_f32(ggml_type type, const void * src, float * dst, int64_t n) {
#if defined(IDX_SCAN_AVX2)
    if (n % 32 == 0) {
        switch (type) {
            case GGML_TYPE_Q4_0: {
                const block_q4_0 * b = (const block_q4_0 *) src;
                for (int64_t i = 0; i < n; i += 32, ++b) {
                    const __m128i x  = _mm_loadu_si128((const __m128i *) b->qs);
                    const __m256i lh = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(x, 4), x), _mm256_set1_epi8(15));
                    values_x32(_mm256_sub_epi8(lh, _mm256_set1_epi8(8)), GGML_CPU_FP16_TO_FP32(b->d), dst + i);
                }
                return;
            }
            case GGML_TYPE_Q8_0: {
                const block_q8_0 * b = (const block_q8_0 *) src;
                for (int64_t i = 0; i < n; i += 32, ++b) {
                    values_x32(_mm256_loadu_si256((const __m256i *) b->qs), GGML_CPU_FP16_TO_FP32(b->d), dst + i);
                }
                return;
            }
            case GGML_TYPE_F16: {
                for (int64_t i = 0; i < n; i += 8) {
                    _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) ((const ggml_fp16_t *) src + i))));
                }
                return;
            }
            default:
                break;
        }
    }
#endif
    if (type == GGML_TYPE_F32) {
        memcpy(dst, src, n*sizeof(float));
    } else {
        ggml_get_type_traits(type)->to_float(src, dst, n);
    }
}

// the products of a question vector with 4 keys that lie one after the other
static inline void dot_x4(int64_t n, const float * q, const float * k, float * res) {
#if defined(IDX_SCAN_AVX2)
    if (n % 32 == 0) {
        // the same sums in the same order as in ggml_vec_dot_f32(): 4 registers of 8, then 2, 1, and the 8 floats of that one
        __m256 s[4][4];
        for (int j = 0; j < 4; ++j) {
            __m256 s0 = _mm256_setzero_ps();
            __m256 s1 = s0;
            __m256 s2 = s0;
            __m256 s3 = s0;
            for (int64_t i = 8*j; i < n; i += 32) {
                const __m256 x = _mm256_loadu_ps(q + i);
                s0 = _mm256_fmadd_ps(x, _mm256_loadu_ps(k + 0*n + i), s0);
                s1 = _mm256_fmadd_ps(x, _mm256_loadu_ps(k + 1*n + i), s1);
                s2 = _mm256_fmadd_ps(x, _mm256_loadu_ps(k + 2*n + i), s2);
                s3 = _mm256_fmadd_ps(x, _mm256_loadu_ps(k + 3*n + i), s3);
            }
            s[0][j] = s0;
            s[1][j] = s1;
            s[2][j] = s2;
            s[3][j] = s3;
        }
        __m128 t[4];
        for (int r = 0; r < 4; ++r) {
            const __m256 x = _mm256_add_ps(_mm256_add_ps(s[r][0], s[r][2]), _mm256_add_ps(s[r][1], s[r][3]));
            t[r] = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
        }
        _mm_storeu_ps(res, _mm_hadd_ps(_mm_hadd_ps(t[0], t[1]), _mm_hadd_ps(t[2], t[3])));
        return;
    }
#endif
    for (int r = 0; r < 4; ++r) {
        ggml_vec_dot_f32((int) n, res + r, 0, q, 0, k + r*n, 0, 1);
    }
}

// src: q F32 [n_embd, n_head, n_tokens], the stored keys [n_embd, n_rows], the row of each block I32 [n_blocks],
//      weights F32 [n_head, n_tokens], mask F16 [n_blocks, n_tokens]
// dst: F32 [n_blocks, n_tokens], what ggml_lightning_indexer(q, ggml_get_rows(keys, rows), weights, mask) gives
void ggml_compute_forward_idx_scan(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * q    = dst->src[0];
    const ggml_tensor * k    = dst->src[1];
    const ggml_tensor * rows = dst->src[2];
    const ggml_tensor * w    = dst->src[3];
    const ggml_tensor * m    = dst->src[4];

    const int64_t n_embd   = q->ne[0];
    const int64_t n_head   = q->ne[1];
    const int64_t n_tokens = q->ne[2];
    const int64_t n_blocks = rows->ne[0];
    const int64_t n_rows   = k->ne[1];

    GGML_ASSERT(dst->type == GGML_TYPE_F32 && q->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32);
    GGML_ASSERT(m->type == GGML_TYPE_F16 && rows->type == GGML_TYPE_I32);
    GGML_ASSERT(dst->ne[0] == n_blocks && dst->ne[1] == n_tokens && ggml_nrows(dst) == n_tokens);
    GGML_ASSERT(k->ne[0] == n_embd && k->ne[2] == 1 && k->ne[3] == 1 && q->ne[3] == 1);
    GGML_ASSERT(w->ne[0] == n_head && w->ne[1] == n_tokens && m->ne[0] == n_blocks && m->ne[1] == n_tokens);
    GGML_ASSERT(q->nb[0] == sizeof(float) && w->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float));
    GGML_ASSERT(m->nb[0] == sizeof(ggml_fp16_t) && rows->nb[0] == sizeof(int32_t) && k->nb[0] == ggml_type_size(k->type));

    const int32_t * row_of = (const int32_t *) rows->data;

    char  * work = (char *) GGML_PAD((uintptr_t) params->wdata, CACHE_LINE_SIZE);
    float * keys = (float *) (work + params->ith*GGML_PAD(SCAN_PIECE*n_embd*sizeof(float), CACHE_LINE_SIZE));

    const ggml_fp16_t hidden = GGML_CPU_FP32_TO_FP16(-INFINITY);

    if (params->ith == 0) {
        ggml_threadpool_chunk_set(params->threadpool, params->nth);
    }
    ggml_barrier(params->threadpool);

    const int64_t n_chunk  = std::min(SCAN_CHUNK, GGML_PAD(std::max<int64_t>(n_blocks/(4*params->nth), 1), SCAN_PIECE));
    const int64_t n_chunks = (n_blocks + n_chunk - 1)/n_chunk;

    for (int64_t ic = params->ith; ic < n_chunks; ic = ggml_threadpool_chunk_add(params->threadpool, 1)) {
        const int64_t c1 = std::min((ic + 1)*n_chunk, n_blocks);
        for (int64_t b0 = ic*n_chunk; b0 < c1; b0 += SCAN_PIECE) {
            const int64_t nb = std::min(SCAN_PIECE, c1 - b0);

            bool have_keys = false;

            for (int64_t t = 0; t < n_tokens; ++t) {
                const float       * w_row   = (const float       *) ((const char *) w->data + t*w->nb[1]);
                const ggml_fp16_t * m_row   = (const ggml_fp16_t *) ((const char *) m->data + t*m->nb[1]) + b0;
                float             * dst_row = (float *) ((char *) dst->data + t*dst->nb[1]) + b0;

                // a score is finite, so a hidden block gets -inf whatever its key is
                bool any = false;
                for (int64_t i = 0; i < nb; ++i) {
                    any |= m_row[i] != hidden;
                }
                if (!any) {
                    std::fill(dst_row, dst_row + nb, -INFINITY);
                    continue;
                }

                if (!have_keys) {
                    for (int64_t i = 0; i < nb; ++i) {
                        const int64_t r = row_of[b0 + i];
                        GGML_ASSERT(r >= 0 && r < n_rows);
                        key_to_f32(k->type, (const char *) k->data + r*k->nb[1], keys + i*n_embd, n_embd);
                    }
                    have_keys = true;
                }

                const char * q_tok = (const char *) q->data + t*q->nb[2];

                // the scores are added up by the same expression as in ggml_compute_forward_lightning_indexer(), so the compiler
                // rounds both alike
                float score[SCAN_PIECE] = { 0.0f };
                for (int64_t h = 0; h < n_head; ++h) {
                    const float * q_row = (const float *) (q_tok + h*q->nb[1]);
                    float qk[SCAN_PIECE];
                    int64_t i = 0;
                    for (; i + 4 <= nb; i += 4) {
                        dot_x4(n_embd, q_row, keys + i*n_embd, qk + i);
                    }
                    for (; i < nb; ++i) {
                        ggml_vec_dot_f32((int) n_embd, qk + i, 0, q_row, 0, keys + i*n_embd, 0, 1);
                    }
                    for (i = 0; i < nb; ++i) {
                        score[i] += MAX(qk[i], 0.0f) * w_row[h];
                    }
                }
                for (int64_t i = 0; i < nb; ++i) {
                    dst_row[i] = score[i] + GGML_CPU_FP16_TO_FP32(m_row[i]);
                }
            }
        }
    }
}

//
// best blocks
//

// The k highest of n scores, in the order in which ggml_compute_forward_top_k() lists them. That is one std::partial_sort over all
// scores, by one thread per row. Here a sample of the scores gives a limit that a few more than k scores reach, every thread looks for
// those in its part of the row, and only they are sorted. The sorted list is the same if no two of its scores are equal, whatever the
// way to it. If there are equal scores, or the limit was no good, the row is done again as ggml_compute_forward_top_k() does it: the
// order of equal scores is an accident of that sort, and it can also decide which of them is the last one in.

static constexpr int64_t TOP_MIN    = 8192; // shorter rows are sorted as before
static constexpr int64_t TOP_STRIDE = 64;   // every 64th score is in the sample
static constexpr int64_t TOP_SPLIT  = 8;    // up to so many rows are split between the threads, more rows get a thread each

struct idx_top_item {
    float   s;
    int32_t i;
};

static bool idx_top_better(const idx_top_item & a, const idx_top_item & b) {
    return a.s > b.s;
}

struct idx_top_work {
    int64_t n;
    int64_t n_rows;
    int64_t k;
    int64_t n_cand;   // most candidates of a row
    int64_t n_sample;

    size_t size_limit;
    size_t size_count;
    size_t size_cand;  // of a thread and row, the places in the row
    size_t size_index; // of a thread: the full sort
    size_t size_sort;  // of a thread: the sample, or all candidates of a row with their scores
    size_t size;

    bool plain; // nothing but the full sort
    bool split;

    char * base = nullptr;

    idx_top_work(const ggml_tensor * dst, int nth) {
        const ggml_tensor * src = dst->src[0];
        n        = src->ne[0];
        n_rows   = ggml_nrows(src);
        k        = dst->ne[0];
        plain    = n < TOP_MIN || n < 8*k;
        split    = !plain && n_rows <= TOP_SPLIT && nth > 1;
        n_cand   = 8*k;
        n_sample = (n + TOP_STRIDE - 1)/TOP_STRIDE;

        size_limit = GGML_PAD(n_rows*sizeof(float),       CACHE_LINE_SIZE);
        size_count = GGML_PAD(n_rows*sizeof(int64_t),     CACHE_LINE_SIZE);
        size_cand  = GGML_PAD(n_cand*sizeof(int32_t),     CACHE_LINE_SIZE);
        size_index = GGML_PAD(n*sizeof(int32_t),          CACHE_LINE_SIZE);
        size_sort  = std::max(GGML_PAD(n_sample*sizeof(float), CACHE_LINE_SIZE), GGML_PAD(n_cand*sizeof(idx_top_item), CACHE_LINE_SIZE));

        size = CACHE_LINE_SIZE + nth*size_index;
        if (!plain) {
            size += size_limit + nth*(size_count + size_sort + (split ? n_rows : 1)*size_cand);
        }
    }

    int32_t * index(int t)            const { return (int32_t *) (base + t*size_index); }
    float   * limit()                 const { return (float   *) (base + nth()*size_index); }
    int64_t * count(int t)            const { return (int64_t *) ((char *) limit() + size_limit + t*size_count); }
    void    * sort (int t)            const { return (char *) count(nth()) + t*size_sort; }
    int32_t * cand (int t, int64_t r) const { return (int32_t *) ((char *) sort(nth()) + (t*(split ? n_rows : 1) + (split ? r : 0))*size_cand); }

    int  n_thread = 1;
    int  nth() const { return n_thread; }
};

size_t ggml_idx_top_work_size(const ggml_tensor * node, int n_tasks) {
    return idx_top_work(node, n_tasks).size;
}

// as ggml_compute_forward_top_k_f32()
static void idx_top_plain(const float * s, int64_t n, int64_t k, int32_t * tmp, int32_t * out) {
    for (int64_t j = 0; j < n; ++j) {
        tmp[j] = (int32_t) j;
    }
    std::partial_sort(tmp, tmp + k, tmp + n, [s](int32_t a, int32_t b) { return s[a] > s[b]; });
    std::copy(tmp, tmp + k, out);
    if (k > 1) {
        std::swap(out[0], out[1]);
    }
}

// a limit that about 2 to 4 times k scores reach
static float idx_top_limit(const float * s, int64_t n, int64_t k, float * sample) {
    int64_t m = 0;
    for (int64_t i = 0; i < n; i += TOP_STRIDE) {
        sample[m] = s[i];
        m += !std::isnan(s[i]);
    }
    if (m == 0) {
        return -INFINITY;
    }
    // of the k highest about k/64 are in the sample. 6 standard deviations more, so that too few reach the limit in rare cases only
    const double  e = (double) k/TOP_STRIDE;
    const int64_t r = std::min<int64_t>(m - 1, (int64_t) (e + 6.0*std::sqrt(e) + 4.0));
    std::nth_element(sample, sample + r, sample + m, [](float a, float b) { return a > b; });
    return sample[r];
}

// the scores in [i0, i1) that are not below the limit, returns their number or -1 if there are more than n_max
static int64_t idx_top_find(const float * s, int64_t i0, int64_t i1, float limit, int32_t * out, int64_t n_max) {
    int64_t m = 0;
    int64_t i = i0;
#if defined(__AVX2__)
    const __m256 l = _mm256_set1_ps(limit);
    for (; i + 16 <= i1; i += 16) {
        // not less than: a score that is not a number is found, too
        const uint32_t b0 = (uint32_t) _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(s + i),     l, _CMP_NLT_UQ));
        const uint32_t b1 = (uint32_t) _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(s + i + 8), l, _CMP_NLT_UQ));
        uint32_t b = b0 | (b1 << 8);
        if (b == 0) {
            continue;
        }
        if (m + 16 > n_max) {
            return -1;
        }
        for (int j = 0; b != 0; ++j, b >>= 1) {
            out[m] = (int32_t) (i + j);
            m += b & 1;
        }
    }
#endif
    for (; i < i1; ++i) {
        if (!(s[i] < limit)) {
            if (m >= n_max) {
                return -1;
            }
            out[m++] = (int32_t) i;
        }
    }
    return m;
}

// sorts the candidates, false if they do not settle the list
static bool idx_top_settle(idx_top_item * items, int64_t m, int64_t k, int32_t * out) {
    if (m < k) {
        return false;
    }
    for (int64_t i = 0; i < m; ++i) {
        if (std::isnan(items[i].s)) {
            return false;
        }
    }
    const int64_t k1 = std::min(k + 1, m); // the first one that is out must be lower than the last one in
    std::partial_sort(items, items + k1, items + m, idx_top_better);
    for (int64_t i = 1; i < k1; ++i) {
        if (!(items[i - 1].s > items[i].s)) {
            return false;
        }
    }
    for (int64_t i = 0; i < k; ++i) {
        out[i] = items[i].i;
    }
    if (k > 1) {
        std::swap(out[0], out[1]);
    }
    return true;
}

// src: scores F32 [n, n_rows], dst: I32 [k, n_rows], what ggml_top_k(scores, k) gives
void ggml_compute_forward_idx_top(const ggml_compute_params * params, ggml_tensor * dst) {
    const ggml_tensor * src = dst->src[0];

    const int ith = params->ith;
    const int nth = params->nth;

    idx_top_work work(dst, nth);
    work.n_thread = nth;
    work.base     = (char *) GGML_PAD((uintptr_t) params->wdata, CACHE_LINE_SIZE);
    GGML_ASSERT(params->wsize >= work.size);

    const int64_t n      = work.n;
    const int64_t n_rows = work.n_rows;
    const int64_t k      = work.k;

    GGML_ASSERT(src->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_I32);
    GGML_ASSERT(src->nb[0] == sizeof(float) && src->ne[2] == 1 && src->ne[3] == 1);
    GGML_ASSERT(k >= 1 && k <= n && dst->ne[1] == n_rows && n <= std::numeric_limits<int32_t>::max());

    auto s   = [&](int64_t r) { return (const float *) ((const char *) src->data + r*src->nb[1]); };
    auto out = [&](int64_t r) { return (int32_t     *) ((char       *) dst->data + r*dst->nb[1]); };

    if (work.split) {
        for (int64_t r = ith; r < n_rows; r += nth) {
            work.limit()[r] = idx_top_limit(s(r), n, k, (float *) work.sort(ith));
        }
        ggml_barrier(params->threadpool);
        for (int64_t r = 0; r < n_rows; ++r) {
            work.count(ith)[r] = idx_top_find(s(r), n*ith/nth, n*(ith + 1)/nth, work.limit()[r], work.cand(ith, r), work.n_cand);
        }
        ggml_barrier(params->threadpool);
    }

    for (int64_t r = ith; r < n_rows; r += nth) {
        bool done = false;
        if (!work.plain) {
            idx_top_item * items = (idx_top_item *) work.sort(ith);
            if (!work.split) {
                const float limit = idx_top_limit(s(r), n, k, (float *) work.sort(ith));
                work.count(ith)[0] = idx_top_find(s(r), 0, n, limit, work.cand(ith, r), work.n_cand);
            }
            int64_t m = 0;
            for (int t = 0; t < (work.split ? nth : 1); ++t) {
                const int       from = work.split ? t : ith;
                const int64_t   c    = work.count(from)[work.split ? r : 0];
                const int32_t * cand = work.cand(from, r);
                if (c < 0 || m + c > work.n_cand) {
                    m = -1;
                    break;
                }
                for (int64_t i = 0; i < c; ++i) {
                    items[m++] = { s(r)[cand[i]], cand[i] };
                }
            }
            done = m >= 0 && idx_top_settle(items, m, k, out(r));
        }
        if (!done) {
            idx_top_plain(s(r), n, k, work.index(ith), out(r));
        }
    }
}
