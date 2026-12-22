#pragma once

// aidevgenengine: PTQ1_S helpers shared by dequantize.cuh and vecdotq.cuh
#include "common.cuh"

// PTQ1_S (Ternberry / Pack of Pups experts) trit e of a block, in the PTQ1_0 trit layout PTQ1_S shares
// (ported from PrismML's ptq1_0_trit, llama.cpp prism 751851b): a 16-byte chunk of qs (5 trits per byte),
// an 8-byte chunk of qs, then qh at 4 trits per byte; digits by the base-3 remainder recurrence.
static __device__ __forceinline__ int ptq1_s_trit(const block_ptq1_s * x, const int e) {
    uint8_t b;
    int n;
    if (e < 80) {
        b = x->qs[e & 15];              n = e >> 4;
    } else if (e < 120) {
        const int t = e - 80;
        b = x->qs[16 + (t & 7)];        n = t >> 3;
    } else {
        const int t = e - 120;
        b = x->qh[t & 1];               n = t >> 1;
    }
    uint32_t v = b;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < n) {
            v = (v * 3) & 0xFF;
        }
    }
    return (int) ((v * 3) >> 8) - 1;
}

// PTQ1_S step multipliers M[5*code + used], see ggml-common.h
static const __device__ float ptq1_s_step_table[20] = { GGML_PTQ1_S_STEP_TABLE };
