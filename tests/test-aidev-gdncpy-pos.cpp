// test-aidev-gdncpy-pos.cpp -- repro for the AIDEV_GDN_STATE_DIRECT skip-count bug (sd_bug_notes.md).
//
// Bug: ggml_cpu_try_fuse_ops() (ggml/src/ggml-cpu/ggml-cpu.c ~4372-4377) returns
//     j - node_n
// where j is ALREADY the distance to the cpy (ggml_aidev_gdn_find_state_cpy returns j - node_idx,
// ~4329). That is only correct when the GATED_DELTA_NET node is cgraph->nodes[0], which is exactly
// (and only) what tests/test-aidev-gdncpy.cpp builds: all its inputs are leaves. In a real model the
// GDN sits at node index >> 3, so the return value is <= 0, the caller treats it as "not fused",
// and runs the GDN a SECOND time (unfused) on the state the fused pass already advanced in place,
// then runs the cpy too -- with no barrier between the two passes (chunk-counter race).
//
// This test puts the GDN behind `n_prefix` real nodes (ggml_scale by 1.0f on its inputs) and
// compares the fused graph in-process, bit for bit, against an unfused reference graph (same
// inputs, an unrelated cpy destination so the matcher never fires, state carried by hand) over
// several steps. It also keeps the existing sentinel check (the GDN's own state tail must stay
// untouched iff the fused path ran).
//
// Expected with the bug (AIDEV_GDN_STATE_DIRECT=1): every n_prefix=0 row PASS, every n_prefix>0 row FAIL.
// Expected after the one-line fix: every row PASS, with the flag on and with it off.
//
// Add to tests/CMakeLists.txt next to test-aidev-gdncpy (line ~412, same block, same LINK):
//     llama_build_and_test(test-aidev-gdncpy-pos.cpp  LABEL "main behavior backend"  LINK ggml)
// Run:  AIDEV_GDN_STATE_DIRECT=1 test-aidev-gdncpy-pos   and   AIDEV_GDN_STATE_DIRECT=0 test-aidev-gdncpy-pos
// (optionally also with AIDEV_FUSED_GDN=1). Exit code 0 = all PASS.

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

struct cfg {
    int64_t S_v;
    int64_t H;
    int64_t n_tokens;
    int64_t n_seqs;
    int     n_prefix;  // real nodes placed before the GDN node (0 == the old test's shape)
    bool    replay;
    bool    keep;
    int32_t n_rep;     // pending tokens replayed per seq (replay only)
    int     n_threads;
};

static const int64_t N_PEND = 2;

struct g_inst {
    ggml_context * ctx    = nullptr;
    ggml_tensor  * q      = nullptr; // leaves (filled per step)
    ggml_tensor  * k      = nullptr;
    ggml_tensor  * v      = nullptr;
    ggml_tensor  * g      = nullptr;
    ggml_tensor  * b      = nullptr;
    ggml_tensor  * pk     = nullptr;
    ggml_tensor  * pv     = nullptr;
    ggml_tensor  * pgb    = nullptr;
    ggml_tensor  * nrep   = nullptr;
    ggml_tensor  * state  = nullptr; // the "cache cell" (leaf)
    ggml_tensor  * result = nullptr; // the GDN node
    ggml_tensor  * dest   = nullptr; // cpy destination
    ggml_cgraph  * gf     = nullptr;
    int            gdn_idx = -1;
    int            cpy_idx = -1;
};

static ggml_tensor * prefix_chain(ggml_context * ctx, ggml_tensor * t, int n) {
    for (int i = 0; i < n; i++) {
        t = ggml_scale(ctx, t, 1.0f); // a real (non-empty) node; identical in both graphs anyway
    }
    return t;
}

// aliased == true: the production pattern (cpy destination is the state input's own memory).
// aliased == false: the unfused reference (unrelated destination: the matcher must reject it).
static g_inst build(const cfg & c, bool aliased) {
    g_inst r;
    ggml_init_params ip = { (size_t) 96 << 20, nullptr, false };
    r.ctx = ggml_init(ip);
    ggml_context * ctx = r.ctx;

    r.q     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.S_v, c.H, c.n_tokens, c.n_seqs);
    r.k     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.S_v, c.H, c.n_tokens, c.n_seqs);
    r.v     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.S_v, c.H, c.n_tokens, c.n_seqs);
    r.g     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1,     c.H, c.n_tokens, c.n_seqs);
    r.b     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1,     c.H, c.n_tokens, c.n_seqs);
    r.state = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.S_v, c.S_v, c.H, c.n_seqs);
    if (c.replay) {
        r.pk   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.S_v, c.H, N_PEND,     c.n_seqs);
        r.pv   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.S_v, c.H, N_PEND,     c.n_seqs);
        r.pgb  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1,     c.H, 2 * N_PEND, c.n_seqs);
        r.nrep = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, c.n_seqs);
    }

    // spread the prefix nodes over the five inputs, like a real layer's q/k/v/gate/beta producers
    int per[5] = { 0, 0, 0, 0, 0 };
    for (int i = 0; i < c.n_prefix; i++) {
        per[i % 5]++;
    }
    ggml_tensor * q = prefix_chain(ctx, r.q, per[0]);
    ggml_tensor * k = prefix_chain(ctx, r.k, per[1]);
    ggml_tensor * v = prefix_chain(ctx, r.v, per[2]);
    ggml_tensor * g = prefix_chain(ctx, r.g, per[3]);
    ggml_tensor * b = prefix_chain(ctx, r.b, per[4]);

    r.result = ggml_gated_delta_net_ext(ctx, q, k, v, g, b, r.state, r.pk, r.pv, r.pgb, r.nrep, c.keep);

    const int64_t tail_off_elems = c.S_v * c.H * c.n_tokens * c.n_seqs;
    ggml_tensor * new_state = ggml_view_4d(ctx, r.result, c.S_v, c.S_v, c.H, c.n_seqs,
            ggml_row_size(r.result->type, c.S_v),
            ggml_row_size(r.result->type, c.S_v * c.S_v),
            ggml_row_size(r.result->type, c.S_v * c.S_v * c.H),
            ggml_row_size(r.result->type, tail_off_elems));

    if (aliased) {
        r.dest = ggml_view_4d(ctx, r.state, c.S_v, c.S_v, c.H, c.n_seqs, r.state->nb[1], r.state->nb[2], r.state->nb[3], 0);
    } else {
        r.dest = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.S_v, c.S_v, c.H, c.n_seqs);
    }
    ggml_tensor * cpy = ggml_cpy(ctx, new_state, r.dest);

    r.gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(r.gf, cpy);

    for (int i = 0; i < ggml_graph_n_nodes(r.gf); i++) {
        ggml_tensor * n = ggml_graph_node(r.gf, i);
        if (n == r.result) { r.gdn_idx = i; }
        if (n == cpy)      { r.cpy_idx = i; }
    }
    return r;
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

static bool same_bytes(const void * a, const void * b, size_t n, const char * what, int step) {
    if (memcmp(a, b, n) == 0) {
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

static bool run(const cfg & c, bool flag_on, int n_steps) {
    g_inst pos = build(c, true);
    g_inst ref = build(c, false);

    const int64_t tail_off_elems = c.S_v * c.H * c.n_tokens * c.n_seqs;
    const int64_t state_elems    = c.S_v * c.S_v * c.H * c.n_seqs;
    const size_t  tail_bytes     = state_elems * sizeof(float);
    unsigned char * pos_tail = (unsigned char *) pos.result->data + tail_off_elems * sizeof(float);

    // same initial "cache cell" in both
    std::vector<float> s0;
    fill_vec(s0, state_elems, 0.1f, 0.0f);
    put(pos.state, s0);
    put(ref.state, s0);

    bool ok = true;
    for (int step = 0; step < n_steps && ok; step++) {
        std::vector<float> q, k, v, g, b, pk, pv, pgb;
        fill_vec(q, ggml_nelements(pos.q), 0.1f, 0.0f);
        fill_vec(k, ggml_nelements(pos.k), 0.1f, 0.0f);
        fill_vec(v, ggml_nelements(pos.v), 0.1f, 0.0f);
        fill_vec(g, ggml_nelements(pos.g), 0.05f, -0.02f);
        fill_vec(b, ggml_nelements(pos.b), 0.25f, 0.25f);
        for (g_inst * gi : { &pos, &ref }) {
            put(gi->q, q); put(gi->k, k); put(gi->v, v); put(gi->g, g); put(gi->b, b);
        }
        if (c.replay) {
            fill_vec(pk,  ggml_nelements(pos.pk),  0.1f, 0.0f);
            fill_vec(pv,  ggml_nelements(pos.pv),  0.1f, 0.0f);
            fill_vec(pgb, ggml_nelements(pos.pgb), 0.05f, 0.0f);
            for (g_inst * gi : { &pos, &ref }) {
                put(gi->pk, pk); put(gi->pv, pv); put(gi->pgb, pgb);
                for (int64_t s = 0; s < c.n_seqs; s++) {
                    ((int32_t *) gi->nrep->data)[s] = c.n_rep;
                }
            }
        }

        memset(pos_tail, 0xCD, tail_bytes); // sentinel: only the unfused kernel writes here

        ggml_graph_compute_with_ctx(pos.ctx, pos.gf, c.n_threads);
        ggml_graph_compute_with_ctx(ref.ctx, ref.gf, c.n_threads);

        bool survived = true;
        for (size_t i = 0; i < tail_bytes; i++) {
            if (pos_tail[i] != 0xCD) { survived = false; break; }
        }
        if (survived != flag_on) {
            printf("    step %d: sentinel %s (fused path %s, expected %s)\n", step,
                    survived ? "survived" : "overwritten", survived ? "only" : "NOT only",
                    flag_on ? "fused only" : "unfused");
            ok = false;
        }

        // pos.state now holds the new committed state (fused write or cpy); ref.dest holds the reference
        ok = same_bytes(pos.state->data, ref.dest->data, tail_bytes, "committed state", step) && ok;
        ok = same_bytes(pos.result->data, ref.result->data, tail_off_elems * sizeof(float), "attn output", step) && ok;

        // carry the reference state like the cache would
        memcpy(ref.state->data, ref.dest->data, tail_bytes);
    }

    printf("%s  prefix=%d (gdn node %d, cpy node %d) S_v=%lld H=%lld n_tokens=%lld n_seqs=%lld replay=%d keep=%d n_rep=%d threads=%d flag=%d\n",
            ok ? "PASS" : "FAIL", c.n_prefix, pos.gdn_idx, pos.cpy_idx,
            (long long) c.S_v, (long long) c.H, (long long) c.n_tokens, (long long) c.n_seqs,
            c.replay ? 1 : 0, c.keep ? 1 : 0, (int) c.n_rep, c.n_threads, flag_on ? 1 : 0);

    ggml_free(pos.ctx);
    ggml_free(ref.ctx);
    return ok;
}

int main() {
    const bool flag_on = env_is_set("AIDEV_GDN_STATE_DIRECT");
    const int  n_steps = 4;

    int fails = 0, total = 0;
    for (int n_prefix : { 0, 1, 3, 8 }) {
        for (int nt : { 1, 8 }) {
            for (int64_t n_tokens : { 1, 2, 7 }) {
                for (int64_t n_seqs : { 1, 2 }) {
                    // non-replay (no drafter)
                    {
                        cfg c = { 128, 32, n_tokens, n_seqs, n_prefix, false, false, 0, nt };
                        total++; fails += run(c, flag_on, n_steps) ? 0 : 1;
                    }
                    // rs_replay (MTP): keep only exists for 2 <= n_tokens <= n_rs_seq+1, but the op
                    // accepts any combination, so test both keep values everywhere
                    for (bool keep : { false, true }) {
                        for (int32_t n_rep : { 0, 1 }) {
                            cfg c = { 128, 32, n_tokens, n_seqs, n_prefix, true, keep, n_rep, nt };
                            total++; fails += run(c, flag_on, n_steps) ? 0 : 1;
                        }
                    }
                }
            }
        }
    }

    printf("RESULT: %s (%d of %d configurations failed, AIDEV_GDN_STATE_DIRECT=%d)\n",
            fails ? "FAIL" : "PASS", fails, total, flag_on ? 1 : 0);
    return fails ? 1 : 0;
}
