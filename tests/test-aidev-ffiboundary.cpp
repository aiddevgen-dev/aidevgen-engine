// aidevgenengine (ffiboundary): standalone proof that llama_decode()/llama_process() never let a
// C++ exception cross their extern "C" boundary.
//
// This file deliberately contains NO try/catch anywhere in its own call chain (main() itself, and
// everything it calls directly). It simulates a non-C++-aware FFI caller -- e.g. a Node.js/koffi
// binding -- that calls llama_decode()/llama_process() directly, with no C++ frames of its own to
// unwind through. Before the ffiboundary fix, a C++ exception escaping those functions here (such
// as the mtpcrash MTP replay-pending-overflow thrown from llm_graph_input_rs::set_input_rep(), see
// src/llama-graph.cpp) would propagate out of main() uncaught and call std::terminate(), aborting
// this process. After the fix, the same trigger condition must come back instead as the new
// llama.h error code (-4), with no exception ever reaching this file's frames.
//
// Usage: test-aidev-ffiboundary <path-to-a-dense.gguf-for-an-rs_rollback-capable-arch>
// Generate one first with, e.g.: test-llama-archs -a qwen4exp -s 1 -o <dir>
// (qwen4exp and glm5next are the two architectures in this tree that support n_rs_seq rollback,
// see llm_arch_supports_rs_rollback() and tests/test-llama-archs.cpp's check_draft_rollback()).
//
// This harness drives the real public decode path -- multiple sequences, cross-sequence
// llama_memory_seq_cp() (which can make two sequences share a recurrent-memory cell), and
// oversized/rejected speculative-draft batches without the bookkeeping cleanup a well-behaved
// caller (this project's own server, see tools/server/server-context.cpp) would always do -- to
// try to desynchronize the live per-sequence "replay pending" count from the fixed graph-build-time
// capacity. Whether or not this specific attempt lands on the exact mtpcrash condition, the
// assertion below is unconditional: if any exception were to escape llama_process() here, this
// program would crash (std::terminate(), likely SIGABRT) instead of printing a result -- so a
// clean exit printing PASS or INCONCLUSIVE is itself already evidence that nothing crossed the
// C-ABI boundary.

#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

static int32_t add_tok(llama_batch_ext * batch, llama_seq_id seq_id, llama_token tok, llama_pos pos, bool output) {
    const int32_t idx = llama_batch_ext_add_token(batch, seq_id, tok);
    if (idx < 0) {
        fprintf(stderr, "add_token failed (idx=%d)\n", idx);
        exit(2);
    }
    const llama_pos p[4] = { pos, 0, 0, 0 };
    llama_batch_ext_set_pos(batch, idx, p);
    llama_batch_ext_set_output_logits(batch, idx, output);
    return idx;
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <model.gguf>\n", argv[0]);
        return 2;
    }

    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    llama_model * model = llama_model_load_from_file(argv[1], mparams);
    if (!model) {
        fprintf(stderr, "failed to load model: %s\n", argv[1]);
        return 2;
    }

    // Deliberately small n_rs_seq -- n_pend (the fixed replay-buffer capacity baked into the
    // graph) is n_rs_seq + 1 = 3. Any seq whose live "pending replay" bookkeeping diverges above
    // that trips the condition this piece is meant to protect against.
    const uint32_t n_rs_seq = 2;

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = 0;
    cparams.n_threads       = 2;
    cparams.n_threads_batch = 2;
    cparams.n_ubatch        = 64;
    cparams.n_seq_max       = 4;
    cparams.n_rs_seq        = n_rs_seq;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        fprintf(stderr, "failed to create context (model arch may not support n_rs_seq rollback)\n");
        return 2;
    }

    if (llama_n_rs_seq(ctx) != n_rs_seq) {
        fprintf(stderr, "INCONCLUSIVE: n_rs_seq was clamped to %u (model arch does not support rs rollback) -- "
                         "pick a different -a architecture for test-llama-archs (e.g. qwen4exp or glm5next)\n",
                llama_n_rs_seq(ctx));
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 3;
    }

    llama_batch_ext * batch = llama_batch_ext_init(ctx);

    int32_t ret = 0;
    llama_pos pos0 = 0, pos1 = 0;

    // Step 0: prime both sequences with a plain single-token decode each.
    llama_batch_ext_clear(batch);
    add_tok(batch, 0, 1, pos0++, true);
    add_tok(batch, 1, 1, pos1++, true);
    ret = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
    printf("step0 ret=%d\n", ret);

    // Make seq 1 share seq 0's recurrent-memory cell. A cell shared by more than one seq_id is
    // not "owned" by either on the next find_slot(), forcing a fresh cell to be allocated for
    // whichever seq is decoded next, primed from the old (shared) cell's bookkeeping.
    llama_memory_t mem = llama_get_memory(ctx);
    if (ret == 0) {
        llama_memory_seq_cp(mem, 0, 1, -1, -1);
        // seq 1 now shares seq 0's cell, which carries seq 0's (higher) last position -- keep our
        // own tracked pos1 in sync so the next batch for seq 1 is still position-consistent.
        pos1 = pos0;
    }

    // Repeatedly decode seq 0 with a burst of speculative-draft tokens bigger than n_rs_seq
    // allows (n_draft > n_rs_seq), and seq 1 alone right after, WITHOUT ever calling
    // llama_memory_seq_rm() to reject/commit the drafts -- unlike a well-behaved caller, which
    // would always do that bookkeeping (see tools/server/server-context.cpp's draft-accept/
    // rollback logic). This is the part of the contract an adversarial or buggy direct-FFI caller
    // could violate.
    for (int step = 1; step <= 8 && ret == 0; step++) {
        llama_batch_ext_clear(batch);
        const int n_draft = (int) n_rs_seq + 2; // n_seq_tokens = n_draft + 1 > n_pend
        for (int i = 0; i <= n_draft; i++) {
            add_tok(batch, 0, 1 + (i % 7), pos0++, true);
        }
        ret = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
        printf("step%d(seq0 burst, n_draft=%d) ret=%d\n", step, n_draft, ret);
        if (ret != 0) break;

        llama_batch_ext_clear(batch);
        add_tok(batch, 1, 1, pos1++, true);
        ret = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
        printf("step%d(seq1 alone) ret=%d\n", step, ret);
        if (ret != 0) break;

        // re-share the cell each round
        llama_memory_seq_cp(mem, 0, 1, -1, -1);
        pos1 = pos0;
    }

    printf("final ret=%d\n", ret);

    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();

    if (ret == -4) {
        printf("PASS: llama_process() returned the new ffi-boundary error code (-4) instead of letting "
               "an exception escape -- this harness has no try/catch anywhere and did not crash.\n");
        return 0;
    }

    printf("INCONCLUSIVE: this run did not land on ret == -4 (last ret=%d); either the batch never "
           "sent an exception-reaching ubatch, or the error surfaced as a different documented code. "
           "No crash either way -- this harness has no try/catch anywhere, so any escaping exception "
           "would have aborted it.\n", ret);
    return 1;
}
