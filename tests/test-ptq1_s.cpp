// PTQ1_S (Pack of Pups / Ternberry experts) CPU checks:
//   test-ptq1_s <blocks.bin> <out.f32>   dequantize the blocks of a file (numpy reference compares the result)
//   and, always, AVX2 vec_dot vs generic vec_dot vs a float dot of the dequantized rows.
// Ported from the community reference patch (pack-of-pups-ptq1s-prism.patch).
#include "ggml.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

extern "C" {
void dequantize_row_ptq1_s(const void * x, float * y, int64_t k);
void ggml_vec_dot_ptq1_s_q8_0_generic(int n, float * s, size_t bs, const void * vx, size_t bx, const void * vy, size_t by, int nrc);
size_t quantize_ptq1_s(const float * src, void * dst, int64_t nrows, int64_t n_per_row, const float * imatrix);
}

int main(int argc, char ** argv) {
    ggml_cpu_init();
    if (argc == 3) {
        FILE * f = fopen(argv[1], "rb");
        if (!f) { perror("open"); return 1; }
        fseek(f, 0, SEEK_END);
        const long sz = ftell(f);
        fseek(f, 0, SEEK_SET);
        std::vector<uint8_t> in(sz);
        if (fread(in.data(), 1, sz, f) != (size_t) sz) { return 1; }
        fclose(f);
        const int64_t nb = sz / 36;
        std::vector<float> out(nb * 128);
        dequantize_row_ptq1_s(in.data(), out.data(), nb * 128);
        f = fopen(argv[2], "wb");
        fwrite(out.data(), sizeof(float), out.size(), f);
        fclose(f);
        printf("dequantized %lld blocks\n", (long long) nb);
    }

    const auto * tr_s  = ggml_get_type_traits_cpu(GGML_TYPE_PTQ1_S);
    const auto * tr_q8 = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    double max_rel_simd = 0.0, max_rel_float = 0.0;
    int    n_bad = 0;
    for (int it = 0; it < 2000; ++it) {
        const int n = 128 * (1 + it % 16);
        std::vector<float> w(n), a(n);
        for (auto & v : w) { v = nd(rng); }
        for (auto & v : a) { v = nd(rng) * 3.0f; }
        std::vector<uint8_t> wq(n / 128 * 36), aq(n / 32 * 34);
        quantize_ptq1_s(w.data(), wq.data(), 1, n, nullptr);
        tr_q8->from_float(a.data(), aq.data(), n);

        float s_simd = 0.0f, s_gen = 0.0f;
        tr_s->vec_dot(n, &s_simd, 0, wq.data(), 0, aq.data(), 0, 1);
        ggml_vec_dot_ptq1_s_q8_0_generic(n, &s_gen, 0, wq.data(), 0, aq.data(), 0, 1);

        std::vector<float> wd(n), ad(n);
        dequantize_row_ptq1_s(wq.data(), wd.data(), n);
        ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(aq.data(), ad.data(), n);
        double s_f = 0.0, s_abs = 0.0;
        for (int i = 0; i < n; ++i) { s_f += (double) wd[i] * ad[i]; s_abs += fabs((double) wd[i] * ad[i]); }

        const double r1 = fabs((double) s_simd - s_gen) / (s_abs + 1e-30);
        const double r2 = fabs((double) s_gen - s_f) / (s_abs + 1e-30);
        max_rel_simd  = fmax(max_rel_simd, r1);
        max_rel_float = fmax(max_rel_float, r2);
        if (r1 > 1e-5 || r2 > 1e-5) { n_bad++; }
    }
    printf("vec_dot: simd vs generic max rel %.3g, generic vs float dot max rel %.3g, bad %d\n", max_rel_simd, max_rel_float, n_bad);
    return n_bad == 0 ? 0 : 1;
}
