// test-aidev-smallfolds.cpp -- standalone ggml-API tests for AIDEV_SMALLFOLDS (piece folds, round 9
// item 4.4, part 2):
//   (a) RMS_NORM + SCALE fusion: build_gdn_l2_norm's trailing ggml_scale folded into the existing
//       RMS_NORM(+MUL) fusion template as a new FUSE_OP_SCALE case (ggml-cpu/ops.cpp), matched by
//       ggml_cpu_try_fuse_ops() (ggml-cpu.c) when AIDEV_SMALLFOLDS is on.
//   (b) GDN beta sigmoid computed inline in the GATED_DELTA_NET kernel via a new op_params[4] flag
//       (ggml_gated_delta_net_ext_raw_beta(), ggml.c/ggml.h), unconditional on the op's own
//       configuration -- no env var gates it at the kernel, only whoever constructs the tensor.
//
// Modelled on tests/test-aidev-gdncpy-pos.cpp: nonzero node index, bit-exact dump compare, thread
// sweep {1, 8}, shapes matching the real model (S_v = 128, H = 32 heads, n_tokens in {1, 2, 7}).
//
// Add to tests/CMakeLists.txt next to test-aidev-gdncpy-pos (same block, same LINK):
//     llama_build_and_test(test-aidev-smallfolds.cpp  LABEL "main behavior backend"  LINK ggml)
//
// Part (a) is a runtime CPU-dispatch decision (the graph itself -- a separate RMS_NORM node then a
// separate SCALE node -- is identical either way), so it is read from the environment once per
// process, exactly like every other AIDEV_* flag in this codebase: run the binary twice,
//     AIDEV_SMALLFOLDS=1 test-aidev-smallfolds   and   AIDEV_SMALLFOLDS=0 test-aidev-smallfolds
// Both must print "l2norm RESULT: PASS". Look for "aidev: AIDEV_SMALLFOLDS path ran (l2norm_scale)"
// on stderr in the flag=1 run only.
//
// Part (b) is a construction-time choice (which constructor built the GDN node), not an env flag,
// so it is exercised unconditionally by this binary regardless of AIDEV_SMALLFOLDS -- both runs
// above print "beta_sigmoid RESULT: PASS", and the "aidev: AIDEV_SMALLFOLDS path ran (beta_sigmoid)"
// line appears on stderr in both runs (it is driven by op_params[4], not by the environment).

#include "ggml.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static uint64_t g_rng = 0x9e3779b97f4a7c15ULL;
static float frand() {
    g_rng = g_rng * 6364136223846793005ULL + 1442695040888963407ULL;
    return (float) ((g_rng >> 33) & 0xffffff) / (float) 0x800000 * 2.0f - 1.0f;
}

static bool env_is_set(const char * name) {
    const char * e = getenv(name);
    return e && atoi(e);
}

static ggml_tensor * prefix_chain(ggml_context * ctx, ggml_tensor * t, int n) {
    for (int i = 0; i < n; i++) {
        t = ggml_scale(ctx, t, 1.0f); // a real (non-empty) node; identical in both graphs anyway
    }
    return t;
}

static bool same_bytes(const void * a, const void * b, size_t n, const char * what, int step) {
    if (n == 0 || memcmp(a, b, n) == 0) {
        return true;
    }
    const float * fa = (const float *) a;
    const float * fb = (const float *) b;
    size_t ndiff = 0, first = (size_t) -1;
    for (size_t i = 0; i < n / sizeof(float); i++) {
        if (memcmp(&fa[i], &fb[i], sizeof(float)) != 0) {
            if (first == (size_t) -1) { first = i; }
            ndiff++;
        }
    }
    printf("    step %d: %s differs in %zu of %zu floats (first at %zu: got %g, ref %g)\n",
            step, what, ndiff, n / sizeof(float), first, fa[first], fb[first]);
    return false;
}

static void fill_vec(std::vector<float> & x, size_t n, float scale, float bias) {
    x.resize(n);
    for (size_t i = 0; i < n; i++) {
        x[i] = frand() * scale + bias;
    }
}

static void put(ggml_tensor * t, const std::vector<float> & x) {
    GGML_ASSERT(ggml_nbytes(t) == x.size() * sizeof(float));
    memcpy(t->data, x.data(), ggml_nbytes(t));
}

// ---------------------------------------------------------------------------------------------
// Part (a): RMS_NORM + SCALE fusion
// ---------------------------------------------------------------------------------------------
// "fusable": RMS_NORM(x, eps) -> SCALE(., s) directly adjacent -- eligible for the new fusion when
//            AIDEV_SMALLFOLDS is on.
// "forced-unfused" reference: the SAME RMS_NORM also feeds a second, otherwise-unused consumer, so
//            ggml_can_fuse()'s single-use requirement rejects fusion unconditionally, regardless of
//            the flag -- a structural guarantee, the same technique test-aidev-gdncpy-pos.cpp uses
//            (there: destination aliasing) to force one code path or the other independent of env.
// If the fusion is bit-exact, "fusable" must match "forced-unfused" byte for byte in EITHER flag
// state (when the flag is off, "fusable" also takes the unfused path and trivially matches; when
// the flag is on, "fusable" takes the fused path and must still match).

static bool run_l2norm_case(int64_t S_v, int64_t H, int64_t n_tokens, int n_prefix, int n_threads) {
    const float eps        = 1e-6f;
    const float post_scale = 1.0f / sqrtf((float) S_v);

    ggml_init_params ip = { (size_t) 32 << 20, nullptr, false };
    ggml_context * ctx_a = ggml_init(ip);
    ggml_context * ctx_b = ggml_init(ip);

    ggml_tensor * xa_leaf = ggml_new_tensor_3d(ctx_a, GGML_TYPE_F32, S_v, H, n_tokens);
    ggml_tensor * xb_leaf = ggml_new_tensor_3d(ctx_b, GGML_TYPE_F32, S_v, H, n_tokens);

    std::vector<float> xdata;
    fill_vec(xdata, (size_t) (S_v * H * n_tokens), 0.3f, 0.05f);
    put(xa_leaf, xdata);
    put(xb_leaf, xdata);

    ggml_tensor * xa = prefix_chain(ctx_a, xa_leaf, n_prefix);
    ggml_tensor * xb = prefix_chain(ctx_b, xb_leaf, n_prefix);

    ggml_tensor * rn_a = ggml_rms_norm(ctx_a, xa, eps);
    ggml_tensor * sc_a = ggml_scale(ctx_a, rn_a, post_scale);

    ggml_tensor * rn_b = ggml_rms_norm(ctx_b, xb, eps);
    ggml_tensor * sc_b = ggml_scale(ctx_b, rn_b, post_scale);
    ggml_tensor * extra_b = ggml_scale(ctx_b, rn_b, 1.0f); // forces rn_b's use count to 2 -> unfused

    ggml_cgraph * gf_a = ggml_new_graph(ctx_a);
    ggml_build_forward_expand(gf_a, sc_a);

    ggml_cgraph * gf_b = ggml_new_graph(ctx_b);
    ggml_build_forward_expand(gf_b, sc_b);
    ggml_build_forward_expand(gf_b, extra_b);

    int idx_rms_a = -1, idx_scale_a = -1;
    for (int i = 0; i < ggml_graph_n_nodes(gf_a); i++) {
        ggml_tensor * n = ggml_graph_node(gf_a, i);
        if (n == rn_a) { idx_rms_a   = i; }
        if (n == sc_a) { idx_scale_a = i; }
    }

    bool ok = true;
    if (!(idx_rms_a > 0 && idx_scale_a > 0)) {
        printf("    node index check FAILED: rms_norm=%d scale=%d (both must be > 0)\n", idx_rms_a, idx_scale_a);
        ok = false;
    }

    ggml_graph_compute_with_ctx(ctx_a, gf_a, n_threads);
    ggml_graph_compute_with_ctx(ctx_b, gf_b, n_threads);

    ok = same_bytes(sc_a->data, sc_b->data, ggml_nbytes(sc_a), "l2norm fusable-vs-forced-unfused", 0) && ok;

    printf("%s  l2norm prefix=%d S_v=%lld H=%lld n_tokens=%lld threads=%d (rms@%d scale@%d)\n",
            ok ? "PASS" : "FAIL", n_prefix, (long long) S_v, (long long) H, (long long) n_tokens,
            n_threads, idx_rms_a, idx_scale_a);

    ggml_free(ctx_a);
    ggml_free(ctx_b);
    return ok;
}

// ---------------------------------------------------------------------------------------------
// Part (b): GDN beta sigmoid via op_params[4]
// ---------------------------------------------------------------------------------------------
// "pos": ggml_gated_delta_net_ext_raw_beta() fed the PRE-sigmoid beta directly (op_params[4] = 1).
// "ref": ggml_gated_delta_net_ext() fed an explicit ggml_sigmoid(beta_raw) node (today's path,
//        op_params[4] = 0) -- the same beta_raw values, sigmoided the "old" way.
// Both must produce byte-identical attention output AND new-state output.

struct gdn_case {
    ggml_tensor * q = nullptr, * k = nullptr, * v = nullptr, * g = nullptr, * beta_raw = nullptr;
    ggml_tensor * state = nullptr, * result = nullptr;
};

static bool run_gdn_case(int64_t S_v, int64_t H, int64_t n_tokens, int n_prefix, int n_threads) {
    ggml_init_params ip = { (size_t) 64 << 20, nullptr, false };
    ggml_context * ctx_pos = ggml_init(ip);
    ggml_context * ctx_ref = ggml_init(ip);

    auto mk = [&](ggml_context * ctx, bool raw) {
        gdn_case r;
        r.q        = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_v, H, n_tokens, 1);
        r.k        = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_v, H, n_tokens, 1);
        r.v        = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_v, H, n_tokens, 1);
        r.g        = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1,   H, n_tokens, 1);
        r.beta_raw = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1,   H, n_tokens, 1);
        r.state    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_v, S_v, H, 1);

        int per[5] = { 0, 0, 0, 0, 0 };
        for (int i = 0; i < n_prefix; i++) {
            per[i % 5]++;
        }
        ggml_tensor * q = prefix_chain(ctx, r.q, per[0]);
        ggml_tensor * k = prefix_chain(ctx, r.k, per[1]);
        ggml_tensor * v = prefix_chain(ctx, r.v, per[2]);
        ggml_tensor * g = prefix_chain(ctx, r.g, per[3]);
        ggml_tensor * b = prefix_chain(ctx, r.beta_raw, per[4]);

        if (raw) {
            r.result = ggml_gated_delta_net_ext_raw_beta(ctx, q, k, v, g, b, r.state,
                    nullptr, nullptr, nullptr, nullptr, false);
        } else {
            ggml_tensor * beta_sig = ggml_sigmoid(ctx, b);
            r.result = ggml_gated_delta_net_ext(ctx, q, k, v, g, beta_sig, r.state,
                    nullptr, nullptr, nullptr, nullptr, false);
        }
        return r;
    };

    gdn_case pos = mk(ctx_pos, /*raw=*/true);
    gdn_case ref = mk(ctx_ref, /*raw=*/false);

    std::vector<float> q, k, v, g, b, s0;
    fill_vec(q,  (size_t) (S_v * H * n_tokens), 0.1f,  0.0f);
    fill_vec(k,  (size_t) (S_v * H * n_tokens), 0.1f,  0.0f);
    fill_vec(v,  (size_t) (S_v * H * n_tokens), 0.1f,  0.0f);
    fill_vec(g,  (size_t) (H * n_tokens),       0.05f, -0.02f);
    fill_vec(b,  (size_t) (H * n_tokens),       1.5f,  -0.3f); // pre-sigmoid: wider range than a
                                                                 // probability, on purpose
    fill_vec(s0, (size_t) (S_v * S_v * H),      0.1f,  0.0f);

    for (gdn_case * c : { &pos, &ref }) {
        put(c->q, q); put(c->k, k); put(c->v, v); put(c->g, g); put(c->beta_raw, b); put(c->state, s0);
    }

    ggml_cgraph * gf_pos = ggml_new_graph(ctx_pos);
    ggml_build_forward_expand(gf_pos, pos.result);
    ggml_cgraph * gf_ref = ggml_new_graph(ctx_ref);
    ggml_build_forward_expand(gf_ref, ref.result);

    int idx_pos = -1;
    for (int i = 0; i < ggml_graph_n_nodes(gf_pos); i++) {
        if (ggml_graph_node(gf_pos, i) == pos.result) { idx_pos = i; }
    }

    bool ok = true;
    if (idx_pos <= 0) {
        printf("    node index check FAILED: gdn=%d (must be > 0)\n", idx_pos);
        ok = false;
    }

    ggml_graph_compute_with_ctx(ctx_pos, gf_pos, n_threads);
    ggml_graph_compute_with_ctx(ctx_ref, gf_ref, n_threads);

    ok = same_bytes(pos.result->data, ref.result->data, ggml_nbytes(pos.result),
            "beta_sigmoid raw-ctor-vs-explicit-sigmoid-node", 0) && ok;

    printf("%s  beta_sigmoid prefix=%d S_v=%lld H=%lld n_tokens=%lld threads=%d (gdn@%d)\n",
            ok ? "PASS" : "FAIL", n_prefix, (long long) S_v, (long long) H, (long long) n_tokens,
            n_threads, idx_pos);

    ggml_free(ctx_pos);
    ggml_free(ctx_ref);
    return ok;
}

// Negative control: proves same_bytes() -- what every PASS/FAIL verdict above rests on -- actually
// detects a real difference, by feeding it two GDN runs that use genuinely DIFFERENT beta data (not
// the raw-vs-sigmoided comparison above, which must match; this one must NOT match).
static bool negative_control() {
    const int64_t S_v = 128, H = 32, n_tokens = 2;
    ggml_init_params ip = { (size_t) 64 << 20, nullptr, false };
    ggml_context * ctx_a = ggml_init(ip);
    ggml_context * ctx_b = ggml_init(ip);

    auto mk = [&](ggml_context * ctx, float beta_bias) {
        gdn_case r;
        r.q        = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_v, H, n_tokens, 1);
        r.k        = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_v, H, n_tokens, 1);
        r.v        = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_v, H, n_tokens, 1);
        r.g        = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1,   H, n_tokens, 1);
        r.beta_raw = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1,   H, n_tokens, 1);
        r.state    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_v, S_v, H, 1);

        std::vector<float> q, k, v, g, b, s0;
        fill_vec(q,  (size_t) (S_v * H * n_tokens), 0.1f, 0.0f);
        fill_vec(k,  (size_t) (S_v * H * n_tokens), 0.1f, 0.0f);
        fill_vec(v,  (size_t) (S_v * H * n_tokens), 0.1f, 0.0f);
        fill_vec(g,  (size_t) (H * n_tokens),       0.05f, -0.02f);
        fill_vec(b,  (size_t) (H * n_tokens),       1.0f, beta_bias); // the deliberate difference
        fill_vec(s0, (size_t) (S_v * S_v * H),      0.1f, 0.0f);
        put(r.q, q); put(r.k, k); put(r.v, v); put(r.g, g); put(r.beta_raw, b); put(r.state, s0);

        r.result = ggml_gated_delta_net_ext_raw_beta(ctx, r.q, r.k, r.v, r.g, r.beta_raw, r.state,
                nullptr, nullptr, nullptr, nullptr, false);
        return r;
    };

    gdn_case a = mk(ctx_a, 0.0f);
    gdn_case b = mk(ctx_b, 5.0f); // a different beta distribution -> a genuinely different result

    ggml_cgraph * gf_a = ggml_new_graph(ctx_a);
    ggml_build_forward_expand(gf_a, a.result);
    ggml_cgraph * gf_b = ggml_new_graph(ctx_b);
    ggml_build_forward_expand(gf_b, b.result);

    ggml_graph_compute_with_ctx(ctx_a, gf_a, 8);
    ggml_graph_compute_with_ctx(ctx_b, gf_b, 8);

    const bool detected_mismatch = !same_bytes(a.result->data, b.result->data, ggml_nbytes(a.result),
            "negative control (expect a difference)", 0);
    printf("%s  negative control (comparator must report a difference on genuinely different beta)\n",
            detected_mismatch ? "PASS" : "FAIL");

    ggml_free(ctx_a);
    ggml_free(ctx_b);
    return detected_mismatch;
}

int main() {
    const bool smallfolds_flag = env_is_set("AIDEV_SMALLFOLDS");
    int fails = 0, total = 0;

    total++; fails += negative_control() ? 0 : 1;

    for (int n_prefix : { 1, 3, 8 }) {
        for (int nt : { 1, 8 }) {
            for (int64_t n_tokens : { 1, 2, 7 }) {
                total++; fails += run_l2norm_case(128, 32, n_tokens, n_prefix, nt) ? 0 : 1;
                total++; fails += run_gdn_case(128, 32, n_tokens, n_prefix, nt)    ? 0 : 1;
            }
        }
    }

    printf("RESULT: %s (%d of %d checks failed, AIDEV_SMALLFOLDS=%d)\n",
            fails ? "FAIL" : "PASS", fails, total, smallfolds_flag ? 1 : 0);
    return fails ? 1 : 0;
}
