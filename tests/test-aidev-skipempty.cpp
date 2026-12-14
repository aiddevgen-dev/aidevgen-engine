// test-aidev-skipempty.cpp -- standalone ggml-API test for AIDEV_SKIP_EMPTY (piece folds, round 9
// item 4.4, part 1).
//
// Builds a graph containing three zero-element REAL ops -- FILL, GET_ROWS, CPY -- the exact op
// family llm_graph_context::build_rs() emits under rs_replay for its 0-row cache bookkeeping --
// a zero-sized FILL, a zero-row GET_ROWS, and a zero-row CPY, each still dispatched as a real op
// rather than skipped. Each is
// placed after several real "prefix" nodes so it sits at a nonzero graph index -- the real GDN
// dispatcher bug this project already hit (test-aidev-gdncpy-pos.cpp) hid at index 0 and nowhere
// else, so every bit-exactness check in this project places the pattern under test away from index
// 0 on purpose. A zero-row GET_ROWS output is concatenated with a real tensor (mirroring
// delta-net-base.cpp's `ggml_concat(rows, x, 1)`) to prove the skip doesn't corrupt a downstream op
// that legitimately combines zero rows with real data.
//
// The expected result is computed independently in plain C++ (no ggml at all): the only operations
// that touch nonzero data here are "multiply by 1.0f" (prefix chain), "concat with 0 rows" (an
// identity), and "multiply by 2.0f" (the trailing real op) -- all exact in float32 regardless of
// rounding mode, so the hand reference is unambiguous. Comparing an AIDEV_SKIP_EMPTY=1 run and an
// AIDEV_SKIP_EMPTY=0 run against this SAME external reference proves them bit-identical to each
// other without needing to toggle the flag inside one process -- ggml_aidev_skip_empty_enabled()
// caches the env var once per process, like every other AIDEV_* flag in this codebase, so (as in
// test-aidev-gdncpy-pos.cpp) the flag value is read once in main() and the binary is meant to be run
// twice, once per value.
//
// Add to tests/CMakeLists.txt next to test-aidev-gdncpy-pos (same block, same LINK):
//     llama_build_and_test(test-aidev-skipempty.cpp  LABEL "main behavior backend"  LINK ggml)
// Run:  AIDEV_SKIP_EMPTY=1 test-aidev-skipempty   and   AIDEV_SKIP_EMPTY=0 test-aidev-skipempty
// Both must print RESULT: PASS. Look for "aidev: AIDEV_SKIP_EMPTY path ran (skipped=N)" on stderr
// in the flag=1 run only (N > 0, one line per process by design -- see ggml-cpu.c).

#include "ggml.h"
#include "ggml-cpu.h"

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
        t = ggml_scale(ctx, t, 1.0f); // a real (non-empty) node; exact (x*1.0f == x for finite x)
    }
    return t;
}

static bool same_bytes(const void * a, const void * b, size_t n, const char * what) {
    if (n == 0 || memcmp(a, b, n) == 0) {
        return true;
    }
    printf("    %s differs (%zu bytes compared)\n", what, n);
    return false;
}

struct cfg {
    int64_t S_v, H, n_tokens;
    int     n_prefix;
    int     n_threads;
};

static bool run_case(const cfg & c) {
    ggml_init_params ip = { (size_t) 32 << 20, nullptr, false };
    ggml_context * ctx = ggml_init(ip);

    const int64_t M = c.H * c.n_tokens; // "columns" of the real 2D tensor, like a q/k/v slice

    ggml_tensor * real_leaf = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.S_v, M);
    std::vector<float> real_data((size_t) (c.S_v * M));
    for (auto & x : real_data) {
        x = frand();
    }
    memcpy(real_leaf->data, real_data.data(), real_data.size() * sizeof(float));

    ggml_tensor * cur = prefix_chain(ctx, real_leaf, c.n_prefix); // pushes everything below to index > 0

    // zero-row GET_ROWS: gather 0 rows out of a small "history" buffer, S_v columns -- the shape
    // family of build_conv_state_replay's hist-gather (delta-net-base.cpp, compiled_schedule.md
    // node 13), generalized to the 0-row case (build_rs's node 9/11/12 family).
    ggml_tensor * hist_src = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.S_v, 4);
    memset(hist_src->data, 0, ggml_nbytes(hist_src));
    ggml_tensor * hist_idx   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 0); // 0 elements -> 0-row gather
    ggml_tensor * zero_rows  = ggml_get_rows(ctx, hist_src, hist_idx);    // [S_v, 0, 1, 1]
    if (ggml_nelements(zero_rows) != 0) {
        printf("    setup error: zero_rows is not actually empty\n");
        ggml_free(ctx);
        return false;
    }

    // concat 0 rows onto the real tensor -- mirrors delta-net-base.cpp's `ggml_concat(rows, x, 1)`;
    // the result must be byte-identical to `cur` alone, flag on or off.
    ggml_tensor * concat_result = ggml_concat(ctx, zero_rows, cur, 1);

    // a standalone zero-row FILL and a standalone zero-row CPY, same op family, not feeding anything
    // else -- included as their own graph outputs below so they are real graph NODES (not dead code).
    ggml_tensor * zero_fill     = ggml_fill(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.S_v, 0), 0.5f);
    ggml_tensor * zero_cpy_src  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.S_v, 0);
    ggml_tensor * zero_cpy_dst  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.S_v, 0);
    ggml_tensor * zero_cpy      = ggml_cpy(ctx, zero_cpy_src, zero_cpy_dst);

    // a real trailing op after the zero-element nodes, to prove threads continue correctly past them
    ggml_tensor * final_result = ggml_scale(ctx, concat_result, 2.0f);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    // Expand `cur` FIRST: ggml_build_forward_expand() visits (and appends) a node's sources in
    // order before the node itself (DFS postorder), and ggml_concat()'s src[0] is zero_rows -- so
    // without this explicit pre-expansion, zero_rows (and, transitively, zero_fill/zero_cpy below,
    // which share no ancestry with `cur` at all) would be visited and appended at index 0, before
    // any of the real prefix-chain nodes get a chance to be added. Pre-expanding `cur` forces the
    // whole real prefix chain to occupy indices 0..n_prefix-1 first; everything expanded afterward
    // either is brand new (zero_fill, zero_cpy: appended after) or finds `cur` already visited
    // (concat_result's src[1]) and does not re-add it, so every zero-element node below lands at
    // index >= n_prefix >= 1, i.e. always > 0.
    ggml_build_forward_expand(gf, cur);
    ggml_build_forward_expand(gf, zero_fill);
    ggml_build_forward_expand(gf, zero_cpy);
    ggml_build_forward_expand(gf, final_result);

    int idx_get_rows = -1, idx_fill = -1, idx_cpy = -1;
    for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
        ggml_tensor * n = ggml_graph_node(gf, i);
        if (n == zero_rows) { idx_get_rows = i; }
        if (n == zero_fill) { idx_fill     = i; }
        if (n == zero_cpy)  { idx_cpy      = i; }
    }

    bool ok = true;
    if (!(idx_get_rows > 0 && idx_fill > 0 && idx_cpy > 0)) {
        printf("    node index check FAILED: get_rows=%d fill=%d cpy=%d (all must be > 0)\n",
                idx_get_rows, idx_fill, idx_cpy);
        ok = false;
    }

    ggml_graph_compute_with_ctx(ctx, gf, c.n_threads);

    // independent (ggml-free) reference: concat with 0 rows is an identity, then *2.0f is exact.
    std::vector<float> ref_final(real_data.size());
    for (size_t i = 0; i < ref_final.size(); i++) {
        ref_final[i] = real_data[i] * 2.0f;
    }

    ok = same_bytes(final_result->data, ref_final.data(), ref_final.size() * sizeof(float), "final_result") && ok;
    ok = same_bytes(concat_result->data, real_data.data(), real_data.size() * sizeof(float), "concat_result") && ok;
    if (ggml_nbytes(zero_fill) != 0 || ggml_nbytes(zero_cpy_dst) != 0) {
        printf("    zero-sized tensor unexpectedly reports nonzero bytes\n");
        ok = false;
    }

    printf("%s  prefix=%d S_v=%lld H=%lld n_tokens=%lld threads=%d (get_rows@%d fill@%d cpy@%d)\n",
            ok ? "PASS" : "FAIL", c.n_prefix,
            (long long) c.S_v, (long long) c.H, (long long) c.n_tokens, c.n_threads,
            idx_get_rows, idx_fill, idx_cpy);

    ggml_free(ctx);
    return ok;
}

// Negative control: proves same_bytes() -- the comparator every PASS/FAIL verdict above rests on --
// actually detects a real difference, rather than vacuously reporting PASS no matter what.
static bool negative_control() {
    float a[4] = { 1.0f, 2.0f, 3.0f, 4.0f };
    float b[4] = { 1.0f, 2.0f, 3.0f, 4.5f }; // deliberately different in the last element
    const bool detected_mismatch = !same_bytes(a, b, sizeof(a), "negative control (expect a difference)");
    printf("%s  negative control (comparator must report a difference on deliberately different data)\n",
            detected_mismatch ? "PASS" : "FAIL");
    return detected_mismatch;
}

int main() {
    const bool flag_on = env_is_set("AIDEV_SKIP_EMPTY");
    int fails = 0, total = 0;

    total++; fails += negative_control() ? 0 : 1;

    for (int n_prefix : { 1, 3, 8 }) { // always > 0: every zero-element node must land at index > 0
        for (int nt : { 1, 8 }) {
            for (int64_t n_tokens : { 1, 2, 7 }) {
                cfg c = { 128, 32, n_tokens, n_prefix, nt };
                total++; fails += run_case(c) ? 0 : 1;
            }
        }
    }

    printf("RESULT: %s (%d of %d checks failed, AIDEV_SKIP_EMPTY=%d)\n",
            fails ? "FAIL" : "PASS", fails, total, flag_on ? 1 : 0);
    return fails ? 1 : 0;
}
