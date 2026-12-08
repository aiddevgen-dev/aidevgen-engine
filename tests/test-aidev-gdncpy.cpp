// test-aidev-gdncpy.cpp: verify AIDEV_GDN_STATE_DIRECT (piece/gdncpy) writes the GATED_DELTA_NET
// final state straight into the cache cell it reads from, and does so only when that is provably
// safe -- including under rs_replay (MTP decode), both keep sub-cases.
//
// Builds small graphs that mirror llm_build_delta_net_base::build_recurrent_attn() and
// build_recurrent_attn_replay() (src/models/delta-net-base.cpp): one GATED_DELTA_NET node followed
// by exactly one ggml_cpy of its state tail, with or without real pend_k/pend_v/pend_gb/n_rep
// inputs (src[6..9]) and an explicit keep.
//
//   - "positive" case: the cpy's destination is a view of the SAME tensor the op's state input (s)
//     came from, at the same offset -- exactly the shape every real qwen4exp caller produces (see
//     src/llama-graph.cpp build_rs()'s from_cache branch, and the long comment on
//     ggml_aidev_gdn_find_state_cpy() in ggml/src/ggml-cpu/ggml-cpu.c). This is the case that must
//     fuse once AIDEV_GDN_STATE_DIRECT=1.
//   - "negative" case: the cpy's destination is a fresh, unrelated tensor. This must never fuse,
//     with the flag on or off; it exists to prove the matcher's dst-aliasing check actually rejects
//     a destination that merely happens to be the right size and shape.
//
// Why replay matters: under MTP drafting, common/common.h need_n_rs_seq() makes cparams.n_rs_seq >
// 0, which turns on cparams.rs_replay for the whole context (src/llama-context.cpp), so every
// main-model GDN call becomes a replay call (src[6] != NULL), often with n_rep == 0 pending tokens
// (see the gdncpy commit notes for why a plain "non-replay only" matcher fused nothing there).
//
// Two things get checked without needing to flip the env var mid-process (the flag is cached once
// per process by design, matching BRIEF.md rule 1, so it cannot be toggled mid-run):
//   1. "which path actually ran", via a sentinel: the op's own output tensor has its state-tail
//      region poisoned (0xCD) before the graph runs. The old (unfused) path always overwrites that
//      region (copy-in, compute, and for K=1/!keep write straight there) before the separate cpy
//      drains it; the fused path never touches it at all (it writes directly to the cpy's
//      destination instead). So "sentinel still 0xCD after compute" <=> "the fused path ran".
//   2. the actual numeric result (the cpy's destination bytes, and the op's attention-score output
//      bytes), dumped to a file given on the command line.
//
// Usage (run twice, with and without AIDEV_GDN_STATE_DIRECT=1, diff the two dump files externally
// -- see wt-logs/gdncpy_notes.md for the exact invocation):
//   test-aidev-gdncpy [dump_file]        correctness matrix (S_v=128,H=32, n_tokens in {1,2},
//                                        n_threads in {1,8}), self-checked sentinel/negative
//                                        control, optional byte dump of the positive case's
//                                        results to dump_file for an external memcmp across runs.
//   test-aidev-gdncpy --bench            decode-size (n_tokens=1) microbenchmark, 8 threads,
//                                        prints average ns/iter for whatever AIDEV_GDN_STATE_DIRECT
//                                        is set to in this process's environment.
//
// aidevgenengine (k1exact, round 7 follow-up): this file doubles as the AIDEV_FUSED_GDN (K1)
// exactness check -- the non-replay cases[] loop and the rs_replay matrix below both already cover
// exactly the shapes k1fix_notes.md asks for (S_v=128, H=32, n_tokens in {1,2}, with and without
// replay inputs, keep in {false,true}), and the dump_path mechanism above already dumps both pos.
// dest and pos.attn_out for every one of them -- IMPORTANT that this includes the non-replay
// cases[] loop too: round 7's real-model measurement found the approximate kernel wrong even
// OUTSIDE replay (the no-drafter check differed from base 6/8 times), so this is not just a replay
// check. To check K1 bit-exactness (see ggml_compute_forward_gated_delta_net_exact_token,
// ggml/src/ggml-cpu/ops.cpp): run this binary four times with AIDEV_FUSED_GDN unset/0, =1, =2, and
// =3 (same AIDEV_GDN_STATE_DIRECT setting each time -- it is orthogonal), each to its own dump
// file, then `cmp` the scalar (0) dump against the =1/=2/=3 dumps.
//   - =1 and =2 (aliases) route every case where S_v % GGML_F32_STEP == 0 (true for S_v=128, every
//     case in this file) through ggml_compute_forward_gated_delta_net_exact_token, replay or not --
//     dump0 vs dump1 and dump0 vs dump2 must come out IDENTICAL on EVERY case, not just the replay
//     ones, or the exactness claim is not confirmed.
//   - =3 is the validation-only level that forces the OLD approximate kernel everywhere (replay or
//     not) -- it exists so this comparison has a NEGATIVE CONTROL: dump0 vs dump3 is expected to
//     DIFFER on at least one case (ideally both a non-replay and a replay one, matching round 7's
//     finding that the approximate kernel is wrong in both), proving this dump-and-cmp methodology
//     actually detects a real difference when one exists, rather than e.g. some case silently not
//     exercising the fast path at all (which would make every level look "identical" for the wrong
//     reason). If dump0 and dump3 come out identical too, that is a red flag: say so, do not treat
//     it as a second exactness win.
// The stderr lines from aidev_fused_gdn_log_once ("aidev: AIDEV_FUSED_GDN path ran
// (replay_inputs_present=..., kernel=...)") are each guarded by their OWN process-wide atomic, one
// per replay_inputs_present value (round 7 fix #3 -- an earlier single-guard version could only
// ever report the first call site hit across the whole process, which could never actually prove a
// REPLAY call reached the fast path, since the non-replay cases[] loop always runs first in
// main()). So a single run can now print up to two lines, and they are a precise per-level check,
// not just "did it engage at all": level 0 -> neither line; level 1 or 2 -> both lines, every one
// with kernel=exact; level 3 -> both lines, every one with kernel=approx. Any other combination
// (e.g. a level-1 run missing the replay_inputs_present=yes line, or showing kernel=approx) means
// this proof-of-execution check itself failed and the cmp results below should not be trusted
// without investigating why first.

#include "ggml.h"
#include "ggml-cpu.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <fstream>
#include <string>
#include <vector>

static uint64_t g_rng = 0x9e3779b97f4a7c15ULL;
static float frand() {
    g_rng = g_rng * 6364136223846793005ULL + 1442695040888963407ULL;
    return (float) ((g_rng >> 33) & 0xffffff) / (float) 0x800000 * 2.0f - 1.0f;
}

struct gdn_case {
    int64_t S_v;
    int64_t H;
    int64_t n_tokens;
    int64_t n_seqs;
};

struct run_result {
    std::vector<float> dest;              // final bytes at the cpy destination
    std::vector<float> attn_out;          // attn-score part of gdn's own output
    bool                tail_sentinel_survived; // true => the kernel never wrote gdn's own tail
};

// one run of the small graph. aliased_dest=true builds the real (fusable) pattern; false builds
// the negative control (an unrelated destination, which must never fuse).
static run_result run_case(const gdn_case & c, bool aliased_dest, int n_threads) {
    const size_t mem = (size_t) 64 << 20;
    struct ggml_init_params params = { mem, NULL, false };
    struct ggml_context *   ctx    = ggml_init(params);

    struct ggml_tensor * q     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.S_v, c.H, c.n_tokens, c.n_seqs);
    struct ggml_tensor * k     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.S_v, c.H, c.n_tokens, c.n_seqs);
    struct ggml_tensor * v     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.S_v, c.H, c.n_tokens, c.n_seqs);
    struct ggml_tensor * g     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1,    c.H, c.n_tokens, c.n_seqs);
    struct ggml_tensor * beta  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1,    c.H, c.n_tokens, c.n_seqs);
    struct ggml_tensor * state = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.S_v, c.S_v, c.H, c.n_seqs);

    for (struct ggml_tensor * t : { q, k, v, state }) {
        for (int64_t i = 0; i < ggml_nelements(t); i++) {
            ((float *) t->data)[i] = frand() * 0.1f;
        }
    }
    // gate/beta kept small so exp(g) and sigmoid(beta) stay well-conditioned
    for (int64_t i = 0; i < ggml_nelements(g); i++)    { ((float *) g->data)[i]    = frand() * 0.05f - 0.02f; }
    for (int64_t i = 0; i < ggml_nelements(beta); i++) { ((float *) beta->data)[i] = frand() * 0.5f; }

    struct ggml_tensor * result = ggml_gated_delta_net_ext(ctx, q, k, v, g, beta, state,
            nullptr, nullptr, nullptr, nullptr, false);

    const int64_t tail_off_elems = c.S_v * c.H * c.n_tokens * c.n_seqs;
    const int64_t state_elems    = c.S_v * c.S_v * c.H * c.n_seqs;

    // poison the op's own tail region before computing (see the file comment, point 1)
    memset((char *) result->data + tail_off_elems * sizeof(float), 0xCD, state_elems * sizeof(float));

    struct ggml_tensor * new_state = ggml_view_4d(ctx, result, c.S_v, c.S_v, c.H, c.n_seqs,
            ggml_row_size(result->type, c.S_v),
            ggml_row_size(result->type, c.S_v * c.S_v),
            ggml_row_size(result->type, c.S_v * c.S_v * c.H),
            ggml_row_size(result->type, tail_off_elems));

    struct ggml_tensor * dest;
    if (aliased_dest) {
        // the real pattern: a view of the SAME tensor the state input came from, offset 0, same
        // strides -- byte-identical in memory to `state` itself (see build_rs()'s from_cache
        // branch, src/llama-graph.cpp:4349-4363, and build_recurrent_attn(), src/models/
        // delta-net-base.cpp:287-319).
        dest = ggml_view_4d(ctx, state, c.S_v, c.S_v, c.H, c.n_seqs, state->nb[1], state->nb[2], state->nb[3], 0);
    } else {
        // negative control: an unrelated tensor of the same shape -- must never be fused
        dest = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.S_v, c.S_v, c.H, c.n_seqs);
        memset(dest->data, 0, ggml_nbytes(dest));
    }

    struct ggml_tensor * cpy = ggml_cpy(ctx, new_state, dest);

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, cpy); // result/gdn is a dependency, already in the graph

    ggml_graph_compute_with_ctx(ctx, gf, n_threads);

    run_result r;
    r.dest.assign((const float *) dest->data, (const float *) dest->data + state_elems);
    // the attn-score part of result's own buffer is contiguous [S_v,H,n_tokens,n_seqs] (see
    // build_delta_net()'s `output` view, src/models/delta-net-base.cpp:37-41) -- read it directly
    r.attn_out.assign((const float *) result->data, (const float *) result->data + tail_off_elems);

    const unsigned char * tail_bytes = (const unsigned char *) result->data + tail_off_elems * sizeof(float);
    r.tail_sentinel_survived = true;
    for (int64_t i = 0; i < state_elems * (int64_t) sizeof(float); i++) {
        if (tail_bytes[i] != 0xCD) {
            r.tail_sentinel_survived = false;
            break;
        }
    }

    ggml_free(ctx);
    return r;
}

// one run of the rs_replay graph shape: GATED_DELTA_NET with real pend_k/pend_v/pend_gb/n_rep
// inputs (src[6..9]) and an explicit `keep`, followed by exactly one ggml_cpy of its state tail --
// mirrors llm_build_delta_net_base::build_recurrent_attn_replay() (src/models/delta-net-base.cpp
// ~200-285). n_rep_val is the same value for every sequence (n_seqs is always 1 in these cases, so
// "every sequence" is just the one). aliased_dest / the sentinel trick are the same as run_case().
static run_result run_case_replay(const gdn_case & c, bool aliased_dest, int n_threads,
        int64_t n_pend, int32_t n_rep_val, bool keep) {
    const size_t mem = (size_t) 64 << 20;
    struct ggml_init_params params = { mem, NULL, false };
    struct ggml_context *   ctx    = ggml_init(params);

    struct ggml_tensor * q     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.S_v, c.H, c.n_tokens, c.n_seqs);
    struct ggml_tensor * k     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.S_v, c.H, c.n_tokens, c.n_seqs);
    struct ggml_tensor * v     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.S_v, c.H, c.n_tokens, c.n_seqs);
    struct ggml_tensor * g     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1,    c.H, c.n_tokens, c.n_seqs);
    struct ggml_tensor * beta  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1,    c.H, c.n_tokens, c.n_seqs);
    struct ggml_tensor * state = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.S_v, c.S_v, c.H, c.n_seqs);

    // rs_replay pending inputs: pend_k [S_v,H,n_pend,n_seqs], pend_v [S_v,H,n_pend,n_seqs],
    // pend_gb [1,H,2*n_pend,n_seqs] (gates then betas), n_rep I32 [n_seqs] -- shapes per
    // ggml_gated_delta_net_impl's asserts (ggml.c ~6600-6621)
    struct ggml_tensor * pend_k  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.S_v, c.H, n_pend, c.n_seqs);
    struct ggml_tensor * pend_v  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.S_v, c.H, n_pend, c.n_seqs);
    struct ggml_tensor * pend_gb = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1,    c.H, 2 * n_pend, c.n_seqs);
    struct ggml_tensor * n_rep   = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, c.n_seqs);

    for (struct ggml_tensor * t : { q, k, v, state, pend_k, pend_v }) {
        for (int64_t i = 0; i < ggml_nelements(t); i++) {
            ((float *) t->data)[i] = frand() * 0.1f;
        }
    }
    for (int64_t i = 0; i < ggml_nelements(g); i++)    { ((float *) g->data)[i]    = frand() * 0.05f - 0.02f; }
    for (int64_t i = 0; i < ggml_nelements(beta); i++) { ((float *) beta->data)[i] = frand() * 0.5f; }
    // pend_gb: first n_pend slices are gates (small, like g above), next n_pend are betas
    for (int64_t t = 0; t < n_pend; t++) {
        for (int64_t h = 0; h < c.H; h++) {
            float * gate = (float *) ((char *) pend_gb->data + t * pend_gb->nb[2] + h * pend_gb->nb[1]);
            float * bval = (float *) ((char *) pend_gb->data + (n_pend + t) * pend_gb->nb[2] + h * pend_gb->nb[1]);
            *gate = frand() * 0.05f - 0.02f;
            *bval = frand() * 0.5f;
        }
    }
    for (int64_t i = 0; i < c.n_seqs; i++) {
        ((int32_t *) n_rep->data)[i] = n_rep_val;
    }

    struct ggml_tensor * result = ggml_gated_delta_net_ext(ctx, q, k, v, g, beta, state,
            pend_k, pend_v, pend_gb, n_rep, keep);

    const int64_t tail_off_elems = c.S_v * c.H * c.n_tokens * c.n_seqs;
    const int64_t state_elems    = c.S_v * c.S_v * c.H * c.n_seqs;

    memset((char *) result->data + tail_off_elems * sizeof(float), 0xCD, state_elems * sizeof(float));

    struct ggml_tensor * new_state = ggml_view_4d(ctx, result, c.S_v, c.S_v, c.H, c.n_seqs,
            ggml_row_size(result->type, c.S_v),
            ggml_row_size(result->type, c.S_v * c.S_v),
            ggml_row_size(result->type, c.S_v * c.S_v * c.H),
            ggml_row_size(result->type, tail_off_elems));

    struct ggml_tensor * dest;
    if (aliased_dest) {
        dest = ggml_view_4d(ctx, state, c.S_v, c.S_v, c.H, c.n_seqs, state->nb[1], state->nb[2], state->nb[3], 0);
    } else {
        dest = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.S_v, c.S_v, c.H, c.n_seqs);
        memset(dest->data, 0, ggml_nbytes(dest));
    }

    struct ggml_tensor * cpy = ggml_cpy(ctx, new_state, dest);

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, cpy);

    ggml_graph_compute_with_ctx(ctx, gf, n_threads);

    run_result r;
    r.dest.assign((const float *) dest->data, (const float *) dest->data + state_elems);
    r.attn_out.assign((const float *) result->data, (const float *) result->data + tail_off_elems);

    const unsigned char * tail_bytes = (const unsigned char *) result->data + tail_off_elems * sizeof(float);
    r.tail_sentinel_survived = true;
    for (int64_t i = 0; i < state_elems * (int64_t) sizeof(float); i++) {
        if (tail_bytes[i] != 0xCD) {
            r.tail_sentinel_survived = false;
            break;
        }
    }

    ggml_free(ctx);
    return r;
}

static bool env_is_set(const char * name) {
    const char * e = getenv(name);
    return e && atoi(e);
}

// aidevgenengine (k1exact): AIDEV_FUSED_GDN is now a level (0/1/2, see ops.cpp's aidev_fused_gdn_
// enabled()), not just on/off -- report the real value so a dump's filename/log line can be tied
// unambiguously back to which level produced it.
static int env_level(const char * name) {
    const char * e = getenv(name);
    return e ? atoi(e) : 0;
}

static void dump_floats(std::ofstream & out, const std::vector<float> & v) {
    out.write((const char *) v.data(), (std::streamsize) (v.size() * sizeof(float)));
}

static double bench_one(const gdn_case & c, int n_threads, int iters) {
    using clock = std::chrono::steady_clock;

    const size_t mem = (size_t) 64 << 20;
    struct ggml_init_params params = { mem, NULL, false };
    struct ggml_context *   ctx    = ggml_init(params);

    struct ggml_tensor * q     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.S_v, c.H, c.n_tokens, c.n_seqs);
    struct ggml_tensor * k     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.S_v, c.H, c.n_tokens, c.n_seqs);
    struct ggml_tensor * v     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.S_v, c.H, c.n_tokens, c.n_seqs);
    struct ggml_tensor * g     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1,    c.H, c.n_tokens, c.n_seqs);
    struct ggml_tensor * beta  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1,    c.H, c.n_tokens, c.n_seqs);
    struct ggml_tensor * state = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.S_v, c.S_v, c.H, c.n_seqs);

    for (struct ggml_tensor * t : { q, k, v, state }) {
        for (int64_t i = 0; i < ggml_nelements(t); i++) {
            ((float *) t->data)[i] = frand() * 0.1f;
        }
    }
    for (int64_t i = 0; i < ggml_nelements(g); i++)    { ((float *) g->data)[i]    = frand() * 0.05f - 0.02f; }
    for (int64_t i = 0; i < ggml_nelements(beta); i++) { ((float *) beta->data)[i] = frand() * 0.5f; }

    struct ggml_tensor * result = ggml_gated_delta_net_ext(ctx, q, k, v, g, beta, state,
            nullptr, nullptr, nullptr, nullptr, false);

    const int64_t tail_off_elems = c.S_v * c.H * c.n_tokens * c.n_seqs;

    struct ggml_tensor * new_state = ggml_view_4d(ctx, result, c.S_v, c.S_v, c.H, c.n_seqs,
            ggml_row_size(result->type, c.S_v),
            ggml_row_size(result->type, c.S_v * c.S_v),
            ggml_row_size(result->type, c.S_v * c.S_v * c.H),
            ggml_row_size(result->type, tail_off_elems));
    struct ggml_tensor * dest = ggml_view_4d(ctx, state, c.S_v, c.S_v, c.H, c.n_seqs,
            state->nb[1], state->nb[2], state->nb[3], 0);
    struct ggml_tensor * cpy = ggml_cpy(ctx, new_state, dest);

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, cpy); // result/gdn is a dependency, already in the graph

    // warm-up
    for (int i = 0; i < 20; i++) {
        ggml_graph_compute_with_ctx(ctx, gf, n_threads);
    }

    const auto t0 = clock::now();
    for (int i = 0; i < iters; i++) {
        ggml_graph_compute_with_ctx(ctx, gf, n_threads);
    }
    const auto t1 = clock::now();

    ggml_free(ctx);
    return std::chrono::duration<double, std::nano>(t1 - t0).count() / iters;
}

int main(int argc, char ** argv) {
    bool bench_mode = false;
    std::string dump_path;
    for (int i = 1; i < argc; i++) {
        if (std::string(argv[i]) == "--bench") {
            bench_mode = true;
        } else {
            dump_path = argv[i];
        }
    }

    const bool flag_on   = env_is_set("AIDEV_GDN_STATE_DIRECT");
    const int  gdn_level = env_level("AIDEV_FUSED_GDN"); // 0/1/2, see the k1exact comment above

    if (bench_mode) {
        const gdn_case decode_case = { 128, 32, 1, 1 }; // decode size: single new token
        const double ns = bench_one(decode_case, 8, 2000);
        printf("bench: AIDEV_GDN_STATE_DIRECT=%d AIDEV_FUSED_GDN=%d S_v=128 H=32 n_tokens=1 n_seqs=1 "
               "threads=8: %.1f ns/iter (op+cpy)\n", flag_on ? 1 : 0, gdn_level, ns);
        return 0;
    }

    int fails = 0;
    std::ofstream dump;
    if (!dump_path.empty()) {
        dump.open(dump_path, std::ios::binary | std::ios::trunc);
        if (!dump) {
            fprintf(stderr, "cannot open dump file '%s'\n", dump_path.c_str());
            return 1;
        }
    }

    const gdn_case cases[] = {
        { 128, 32, 1, 1 },
        { 128, 32, 2, 1 },
    };
    const int thread_counts[] = { 1, 8 };

    for (const gdn_case & c : cases) {
        for (int nt : thread_counts) {
            // positive case: aliased destination
            run_result pos = run_case(c, /*aliased_dest=*/true, nt);

            // "sentinel still 0xCD" <=> fused path ran. With the flag off this matcher is never
            // even invoked, so the old (unfused) path must always run: sentinel must NOT survive.
            // With the flag on and an aliased destination, the matcher must fire: sentinel MUST
            // survive.
            const bool expect_fused  = flag_on; // aliased destination + flag on => always matches
            const bool sentinel_ok   = pos.tail_sentinel_survived == expect_fused;

            printf("case S_v=%lld H=%lld n_tokens=%lld threads=%d flag=%d: fused=%d (expected %d) %s\n",
                    (long long) c.S_v, (long long) c.H, (long long) c.n_tokens, nt, flag_on ? 1 : 0,
                    pos.tail_sentinel_survived ? 1 : 0, expect_fused ? 1 : 0,
                    sentinel_ok ? "OK" : "FAIL");
            if (!sentinel_ok) {
                fails++;
            }

            if (dump.is_open()) {
                dump_floats(dump, pos.dest);
                dump_floats(dump, pos.attn_out);
            }

            // negative control: an unrelated destination must never fuse, flag on or off
            run_result neg = run_case(c, /*aliased_dest=*/false, nt);
            const bool neg_ok = !neg.tail_sentinel_survived; // unfused path must have run
            printf("  negative control (unrelated destination): fused=%d (expected 0) %s\n",
                    neg.tail_sentinel_survived ? 1 : 0, neg_ok ? "OK" : "FAIL");
            if (!neg_ok) {
                fails++;
            }
        }
    }

    // rs_replay matrix: both keep sub-cases, with and without actual pending tokens to replay
    // (production hits src[6] != NULL on every call once MTP is on, often with n_rep == 0 -- see
    // the gdncpy commit notes). n_pend=2 fixed; n_rep_val in {0,1} (no replay / one replayed token).
    for (const gdn_case & c : cases) {
        for (int nt : thread_counts) {
            for (int32_t n_rep_val : { 0, 1 }) {
                for (bool keep : { false, true }) {
                    run_result pos = run_case_replay(c, /*aliased_dest=*/true, nt, 2, n_rep_val, keep);

                    // fused iff the flag is on: the matcher now matches rs_replay regardless of
                    // keep (ggml-cpu.c ggml_aidev_gdn_find_state_cpy -- see the function comment).
                    const bool expect_fused = flag_on;
                    const bool sentinel_ok  = pos.tail_sentinel_survived == expect_fused;

                    printf("replay S_v=%lld H=%lld n_tokens=%lld threads=%d n_rep=%d keep=%d flag=%d: "
                            "fused=%d (expected %d) %s\n",
                            (long long) c.S_v, (long long) c.H, (long long) c.n_tokens, nt,
                            n_rep_val, keep ? 1 : 0, flag_on ? 1 : 0,
                            pos.tail_sentinel_survived ? 1 : 0, expect_fused ? 1 : 0,
                            sentinel_ok ? "OK" : "FAIL");
                    if (!sentinel_ok) {
                        fails++;
                    }

                    if (dump.is_open()) {
                        dump_floats(dump, pos.dest);
                        dump_floats(dump, pos.attn_out);
                    }

                    run_result neg = run_case_replay(c, /*aliased_dest=*/false, nt, 2, n_rep_val, keep);
                    const bool neg_ok = !neg.tail_sentinel_survived;
                    printf("  negative control (unrelated destination): fused=%d (expected 0) %s\n",
                            neg.tail_sentinel_survived ? 1 : 0, neg_ok ? "OK" : "FAIL");
                    if (!neg_ok) {
                        fails++;
                    }
                }
            }
        }
    }

    if (fails == 0) {
        printf("all gdncpy checks passed (AIDEV_GDN_STATE_DIRECT=%d AIDEV_FUSED_GDN=%d)\n",
                flag_on ? 1 : 0, gdn_level);
    } else {
        printf("%d gdncpy checks FAILED (AIDEV_GDN_STATE_DIRECT=%d AIDEV_FUSED_GDN=%d)\n",
                fails, flag_on ? 1 : 0, gdn_level);
    }
    return fails == 0 ? 0 : 1;
}
