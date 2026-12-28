#pragma once

#include "ggml.h"

#include <cstddef>

// The scan of the block index of a sparse layer (qwen4exp) for very long chats, and the choice of its best blocks.
// Both give what the plain graph gives, bit for bit: the graph asks for them with llama_idx_scan4_*() in src/llama-idx-scan.h.

struct ggml_compute_params;

// internal op "ggml_internal_idx_scan": ggml_lightning_indexer on the stored keys, without a copy of all of them in F32
void ggml_compute_forward_idx_scan(const ggml_compute_params * params, ggml_tensor * dst);

// internal op "ggml_internal_idx_top": ggml_top_k, with several threads for one row
void ggml_compute_forward_idx_top (const ggml_compute_params * params, ggml_tensor * dst);

size_t ggml_idx_scan_work_size(const ggml_tensor * node, int n_tasks);
size_t ggml_idx_top_work_size (const ggml_tensor * node, int n_tasks);

bool ggml_idx_scan_supported(const ggml_tensor * node);
