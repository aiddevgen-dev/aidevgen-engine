// aidevgenengine (K1): standalone self-check for the fused AVX2 Gated DeltaNet kernel
// (AIDEV_FUSED_GDN=1), runnable without building the engine or loading a model -- a standalone library-utility check, not a model run.
//
// It runs two independent implementations of one (head, token) step of the single-scalar-gate
// Gated DeltaNet recurrence on random inputs and reports the max absolute difference:
//   - scalar_token_update(): a plain, serially-summed re-statement of the existing scalar code in
//     ggml_compute_forward_gated_delta_net_one_chunk() (ggml/src/ggml-cpu/ops.cpp, the "else" branch
//     of "if (kda)"): scale the whole state by decay, dot each row with k to get delta, outer-update
//     the state with k*delta, dot each (now updated) row with q for the attention output. This is
//     the semantics of ggml_vec_scale_f32 / ggml_vec_dot_f32 / ggml_vec_mad_f32 written as ordinary
//     loops; ggml's own SIMD accumulation order inside those functions differs in rounding from a
//     plain serial sum, same as the fast path differs from it (see below): a different
//     summation order changes floating-point rounding without being a correctness bug.
//   - fast_token_update(): a byte-for-byte copy of aidev_hsum256_ps() and
//     ggml_compute_forward_gated_delta_net_fast_token() from ggml/src/ggml-cpu/ops.cpp (the new
//     AIDEV_FUSED_GDN=1 path), pasted here so this file tests the exact code that ships, not a
//     re-derivation of it. If you change the kernel in ops.cpp, copy the change here too.
//
// Build (no CMake, no ggml, just the clang in runtime/buildtools):
//   <path-to-clang++ (pinned LLVM 22.1.8 or compatible)> ^
//       -O2 -mavx2 -mfma -std=c++17 gdn_fast_path_check.cpp -o gdn_fast_path_check.exe
//   ./gdn_fast_path_check.exe
//
// Exit code 0 = all head sizes passed within tolerance; nonzero = a diff exceeded tolerance (see
// kTol below) and the offending case is printed.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#if !defined(__AVX2__) || !defined(__FMA__)
#error "build with -mavx2 -mfma (see the clang++ command in the header comment)"
#endif
#include <immintrin.h>

// ---- verbatim copy of the fused path from ggml/src/ggml-cpu/ops.cpp (K1) -------------------------

static inline float aidev_hsum256_ps(__m256 v) {
    __m128 lo   = _mm256_castps256_ps128(v);
    __m128 hi   = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(lo);
    __m128 sums = _mm_add_ps(lo, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}

static void ggml_compute_forward_gated_delta_net_fast_token(
        float * s_out, const float * k_d, const float * q_d, const float * v_d,
        float decay, float beta_val, float scale, int64_t S_v,
        float * delta, float * attn_data) {

    __m256 acc_kq = _mm256_setzero_ps();
    for (int64_t i = 0; i < S_v; i += 8) {
        acc_kq = _mm256_fmadd_ps(_mm256_loadu_ps(k_d + i), _mm256_loadu_ps(q_d + i), acc_kq);
    }
    const float attn_score = aidev_hsum256_ps(acc_kq) * scale;

    for (int64_t j = 0; j < S_v; ++j) {
        const float * row = s_out + j * S_v;
        __m256 acc_k = _mm256_setzero_ps();
        __m256 acc_q = _mm256_setzero_ps();
        for (int64_t i = 0; i < S_v; i += 8) {
            __m256 s = _mm256_loadu_ps(row + i);
            acc_k = _mm256_fmadd_ps(s, _mm256_loadu_ps(k_d + i), acc_k);
            acc_q = _mm256_fmadd_ps(s, _mm256_loadu_ps(q_d + i), acc_q);
        }
        const float kdot_old = aidev_hsum256_ps(acc_k);
        const float qdot_old = aidev_hsum256_ps(acc_q);

        delta[j]      = (v_d[j] - decay * kdot_old) * beta_val;
        attn_data[j]  = decay * qdot_old * scale + delta[j] * attn_score;
    }

    const __m256 vdecay = _mm256_set1_ps(decay);
    for (int64_t j = 0; j < S_v; ++j) {
        float * row = s_out + j * S_v;
        const __m256 vdelta = _mm256_set1_ps(delta[j]);
        for (int64_t i = 0; i < S_v; i += 8) {
            __m256 s = _mm256_loadu_ps(row + i);
            s = _mm256_fmadd_ps(vdelta, _mm256_loadu_ps(k_d + i), _mm256_mul_ps(s, vdecay));
            _mm256_storeu_ps(row + i, s);
        }
    }
}

// ---- plain-loop restatement of the existing scalar path (ops.cpp, "else" branch of "if (kda)") --

static void scalar_token_update(
        float * s_out, const float * k_d, const float * q_d, const float * v_d,
        float decay, float beta_val, float scale, int64_t S_v,
        float * delta, float * attn_data) {

    // ggml_vec_scale_f32(S_v * S_v, s_out, decay);
    for (int64_t n = 0; n < S_v * S_v; ++n) {
        s_out[n] *= decay;
    }

    // for j: delta[j] = (v[j] - dot(row j, k)) * beta
    for (int64_t j = 0; j < S_v; ++j) {
        float sum = 0.0f;
        for (int64_t i = 0; i < S_v; ++i) {
            sum += s_out[j * S_v + i] * k_d[i];
        }
        delta[j] = (v_d[j] - sum) * beta_val;
    }

    // for j: row j += delta[j] * k
    for (int64_t j = 0; j < S_v; ++j) {
        for (int64_t i = 0; i < S_v; ++i) {
            s_out[j * S_v + i] += delta[j] * k_d[i];
        }
    }

    // for j: attn[j] = dot(row j, q) * scale
    for (int64_t j = 0; j < S_v; ++j) {
        float sum = 0.0f;
        for (int64_t i = 0; i < S_v; ++i) {
            sum += s_out[j * S_v + i] * q_d[i];
        }
        attn_data[j] = sum * scale;
    }
}

// ---- driver -----------------------------------------------------------------------------------

struct CaseResult {
    float max_abs_diff_state;
    float max_abs_diff_delta;
    float max_abs_diff_attn;
};

static CaseResult run_case(int64_t S_v, std::mt19937 & rng) {
    std::uniform_real_distribution<float> state_dist(-0.5f, 0.5f);
    std::uniform_real_distribution<float> kq_dist(-1.0f, 1.0f);
    std::uniform_real_distribution<float> v_dist(-2.0f, 2.0f);
    std::uniform_real_distribution<float> g_dist(-4.0f, 0.0f);   // gate: softplus(.) * (-A_log).exp() <= 0
    std::uniform_real_distribution<float> beta_raw_dist(-4.0f, 4.0f);

    std::vector<float> state0(S_v * S_v), state_fast, state_scalar;
    for (auto & x : state0) x = state_dist(rng);
    state_fast   = state0;
    state_scalar = state0;

    std::vector<float> k(S_v), q(S_v), v(S_v);
    for (auto & x : k) x = kq_dist(rng);
    for (auto & x : q) x = kq_dist(rng);
    for (auto & x : v) x = v_dist(rng);

    const float g_val      = g_dist(rng);
    const float beta_raw   = beta_raw_dist(rng);
    const float beta_val   = 1.0f / (1.0f + std::exp(-beta_raw)); // ggml_sigmoid, applied upstream of the op
    const float decay      = std::exp(g_val);                     // expf(g_d[0]), no clamp (matches ops.cpp)
    const float scale      = 1.0f / std::sqrt((float) S_v);

    std::vector<float> delta_fast(S_v), delta_scalar(S_v);
    std::vector<float> attn_fast(S_v), attn_scalar(S_v);

    ggml_compute_forward_gated_delta_net_fast_token(
        state_fast.data(), k.data(), q.data(), v.data(), decay, beta_val, scale, S_v,
        delta_fast.data(), attn_fast.data());

    scalar_token_update(
        state_scalar.data(), k.data(), q.data(), v.data(), decay, beta_val, scale, S_v,
        delta_scalar.data(), attn_scalar.data());

    CaseResult r{0.0f, 0.0f, 0.0f};
    for (int64_t n = 0; n < S_v * S_v; ++n) {
        r.max_abs_diff_state = std::max(r.max_abs_diff_state, std::fabs(state_fast[n] - state_scalar[n]));
    }
    for (int64_t j = 0; j < S_v; ++j) {
        r.max_abs_diff_delta = std::max(r.max_abs_diff_delta, std::fabs(delta_fast[j] - delta_scalar[j]));
        r.max_abs_diff_attn  = std::max(r.max_abs_diff_attn,  std::fabs(attn_fast[j]  - attn_scalar[j]));
    }
    return r;
}

int main() {
    const float kTol = 1e-3f; // generous float-tolerance bound (rule 2: summation order differs)
    const int64_t head_sizes[] = {8, 32, 64, 96, 128};
    const int trials_per_size  = 200;

    std::mt19937 rng(12345);
    bool ok = true;
    float worst = 0.0f;

    for (int64_t S_v : head_sizes) {
        float worst_this_size = 0.0f;
        for (int t = 0; t < trials_per_size; ++t) {
            CaseResult r = run_case(S_v, rng);
            float m = std::max({r.max_abs_diff_state, r.max_abs_diff_delta, r.max_abs_diff_attn});
            worst_this_size = std::max(worst_this_size, m);
            if (m > kTol) {
                ok = false;
                std::printf("FAIL S_v=%lld trial=%d max_abs_diff=%.6g (state=%.6g delta=%.6g attn=%.6g)\n",
                    (long long) S_v, t, m, r.max_abs_diff_state, r.max_abs_diff_delta, r.max_abs_diff_attn);
            }
        }
        worst = std::max(worst, worst_this_size);
        std::printf("S_v=%-4lld trials=%-4d worst max_abs_diff=%.6g %s\n",
            (long long) S_v, trials_per_size, worst_this_size, worst_this_size <= kTol ? "OK" : "FAIL");
    }

    std::printf("%s overall worst max_abs_diff=%.6g (tolerance=%.6g)\n", ok ? "PASS" : "FAIL", worst, kTol);
    return ok ? 0 : 1;
}
