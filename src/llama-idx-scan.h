#pragma once

#include "ggml.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

// A faster scan of the block index for very long chats, on the processor (AIDEV_IDX_SCAN4).
//
// For every token a sparse layer scores all blocks of the chat and takes the best ones. The plain graph first copies the keys of all
// blocks to F32 (512 bytes per block, 128 MiB for a chat of 1m tokens, in every sparse layer), then goes through that copy once per
// token of the step, and then one thread per token looks for the best blocks. Here the stored keys are read as they are, a small piece
// at a time, and all tokens of the step are scored on a piece while it is in the first cache; all threads look for the best blocks.
// The scores and the best blocks are the same bit for bit, see ggml/src/ggml-cpu/idx-scan.cpp and tests/test-idx-scan.cpp. It takes no
// memory of its own that grows with the chat. The engine still reserves as much as before: the reserve is sized for pooling all blocks
// at once (llama_memory_hybrid_idx_context's n_new), which takes more than the copy.

// on or off when AIDEV_IDX_SCAN4 is not set
static constexpr bool IDX_SCAN4_DEFAULT = false;

// chat memory of a place in tokens from which on it is used, when AIDEV_IDX_SCAN4_MIN is not set. A first value:
// measurements of both scans on long chats set it
static constexpr int64_t IDX_SCAN4_MIN = 524288;

// the rule, from the values of the two switches (null: not set)
static inline bool llama_idx_scan4_rule(const char * on, const char * n_min, int64_t n_ctx_seq) {
    return (on && *on ? atoi(on) != 0 : IDX_SCAN4_DEFAULT) && n_ctx_seq >= (n_min && *n_min ? (int64_t) atoll(n_min) : IDX_SCAN4_MIN);
}

// n_ctx_seq: the chat memory of a place. It does not change while a context lives, so all graphs of a context are of one kind
static inline bool llama_idx_scan4(int64_t n_ctx_seq) {
    static const char * on    = getenv("AIDEV_IDX_SCAN4");
    static const char * n_min = getenv("AIDEV_IDX_SCAN4_MIN");
    return llama_idx_scan4_rule(on, n_min, n_ctx_seq);
}

// one line that says that a graph with it was built, as for the other AIDEV_* switches
static inline void llama_idx_scan4_log_once() {
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        fprintf(stderr, "aidev: AIDEV_IDX_SCAN4 path ran (the block index is scanned on the stored keys)\n");
    }
}

// ggml_lightning_indexer(q, ggml_get_rows(keys, rows), weights, mask) without the rows
// q: F32 [n_embd, n_head, n_tokens], keys: [n_embd, n_rows] of any type, rows: I32 [n_blocks], weights: F32 [n_head, n_tokens],
// mask: F16 [n_blocks, n_tokens]. Result: F32 [n_blocks, n_tokens]
static inline ggml_tensor * llama_idx_scan4_score(ggml_context * ctx, ggml_tensor * q, ggml_tensor * keys, ggml_tensor * rows,
        ggml_tensor * weights, ggml_tensor * mask) {
    ggml_tensor * args[] = { q, keys, rows, weights, mask };
    return ggml_custom_4d(ctx, GGML_TYPE_F32, rows->ne[0], q->ne[2], 1, 1, args, 5,
            nullptr, GGML_N_TASKS_MAX, const_cast<char *>("ggml_internal_idx_scan"));
}

// ggml_top_k(score, k), the same list in the same order
static inline ggml_tensor * llama_idx_scan4_top_k(ggml_context * ctx, ggml_tensor * score, int64_t k) {
    ggml_tensor * args[] = { score };
    return ggml_custom_4d(ctx, GGML_TYPE_I32, k, score->ne[1], 1, 1, args, 1,
            nullptr, GGML_N_TASKS_MAX, const_cast<char *>("ggml_internal_idx_top"));
}
