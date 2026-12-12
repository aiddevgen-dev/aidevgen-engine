#pragma once

// aidevgenengine: RAM tier for MoE experts (piece "ramtier", IDs C1 + C2).
//
// Goal (see D:\newmodeltesting\engine\BRIEF.md and the aidevgenengine report/plan, section 4.3
// C1/C2): run Qwen4 (256 experts/layer, top-8) on PCs with too little RAM to hold every expert,
// without losing speed when RAM is enough. Experts stay memory-mapped (today's code path,
// unchanged bytes on disk and in the file-backed mapping); this module only manages which pages
// of that mapping are kept resident, which get prefetched ahead of use, and which get released
// under RAM pressure. Nothing here changes a single output token: it only changes *when* bytes
// are paged in, which thread does the paging, and whether a cold page gets released early.
//
// Controlled by two env vars, both read once and cached (rule 1 in BRIEF.md):
//   AIDEV_RAM_TIER=<GiB>|auto   unset/"0"/unparsable = disabled, today's plain mmap behaviour.
//                               "auto"  -> budget = min(resident RSS + 0.88 x system-wide free
//                                          RAM, this process's own Windows Job-Object
//                                          working-set cap if one is in effect -- see
//                                          llama_process_working_set_cap_bytes() in
//                                          llama-mmap.h/.cpp, added Round 10 Session 4 "ramfixes"
//                                          to fix "auto" being blind to a per-process cap that
//                                          GlobalMemoryStatusEx's system-wide free-RAM reading
//                                          cannot see), recomputed once at first use.
//                               a positive integer -> budget = that many GiB, fixed.
//   AIDEV_EXPERT_PREFETCH=1    only consulted when AIDEV_RAM_TIER is active; turns on the
//                               ledger-driven next-layer prefetch (C2). Off (default): C1's
//                               residency/eviction still runs, just without the extra prefetch.
//
// Policy: colibri's demand-frequency score (qcp_score/qcp_admit, aidev-ramtier-policy.h) decides
// which (layer, expert) to keep resident under the budget. Prediction: colibri's expert ledger
// (aidev-ramtier-ledger.h, EL_REPEAT source only in this first version -- see that file's header
// comment) decides what to prefetch ahead of a layer. Both are ported from colibri (Apache-2.0),
// see licenses/LICENSE-colibri and licenses/NOTICE-colibri.
#include <cstddef>
#include <cstdint>

struct ggml_tensor;

namespace aidev_ramtier {

// True if AIDEV_RAM_TIER names a budget (>0 GiB or "auto"). Checked once, cached.
bool enabled();

// True if AIDEV_RAM_TIER is set AND AIDEV_EXPERT_PREFETCH=1. Checked once, cached.
bool prefetch_enabled();

// llama-model-loader.cpp: whether this loader must keep expert tensors (and, in this first
// version, every other tensor -- see the ramtier commit message) memory-mapped even if the
// caller asked for LLAMA_LOAD_MODE_NONE. Our residency control fundamentally needs an mmap to
// page in/out of; a model loaded fully into anonymous RAM gives us nothing to release.
bool force_mmap();

// llama-model.cpp load_tensors(), right after ml.done_getting_tensors() (every tensor this load
// created now has its final name and final ggml_nbytes, even though data has not been read yet --
// see the call site for why it must be this early and not later, e.g. near this function's
// `return true`): three calls that size this model's "floor" -- the bytes of every tensor
// register_layer() below
// never sees (dense/attention/token-embedding/MTP/output-head weights; everything except the
// routed-expert tensors, the only kind register_layer() hands this tracker) -- so
// compute_budget_bytes() can subtract it from the naive RSS+free-RAM budget. Without this, that
// budget is compared against resident_bytes_ (expert-only, aidev-ramtier-residency.h) while
// itself measuring the whole process's allowance, silently assuming the floor is free to spend on
// experts too.
//   begin_model_floor()                    resets the accumulator (call first, once per load).
//   note_model_tensor_for_floor(name, n)   call once per tensor this load created; classifies by
//                                           the same name-pattern rule as engine/tools/
//                                           bytes_by_group.py's classify()/RE_EXPERTS and adds n
//                                           to the running total unless the name is a routed-
//                                           expert tensor.
//   commit_model_floor()                   commits the running total as this model's floor (call
//                                           last, once per load). A later model's three calls
//                                           replace the previous floor, not add to it, and always
//                                           finish (load_tensors() runs to completion) before that
//                                           model's first register_layer() call, so there is no
//                                           window where a stale floor from a different model is
//                                           in effect.
// All three are no-ops when disabled.
void begin_model_floor();
void note_model_tensor_for_floor(const char * name, size_t n_bytes);
void commit_model_floor();

// llama-graph.cpp build_moe_ffn, near build_lookup: registers layer il's expert weight tensors
// (any pointer may be null if that layout is not used for this model) so later prefetch/eviction
// can compute per-expert byte ranges from tensor->data and tensor->nb[2]. n_expert is the pool
// size for this layer (256 for Qwen4); n_expert_used_max/n_layer_total size the shared ledger on
// first use. Cheap and idempotent: safe to call on every graph build for every MoE layer.
void register_layer(int il, int64_t n_expert, int n_expert_used_max, int n_layer_total,
                     ggml_tensor * up_exps, ggml_tensor * gate_exps,
                     ggml_tensor * down_exps, ggml_tensor * gate_up_exps);

// llama-graph.cpp build_moe_ffn, right after cb(selected_experts, "ffn_moe_topk", il): records
// selected_experts for harvest() to read once the whole graph has computed, and -- when
// prefetch_enabled() -- immediately (at graph-BUILD time, before the expensive expert matmuls
// for any layer are even built, let alone computed) issues background prefetch for the experts
// this layer is predicted to use, from the ledger's EL_REPEAT source (what the previous token
// chose here). The prefetch runs on its own small thread pool and overlaps the rest of graph
// build plus the compute of earlier layers.
void note_layer_build(int il, ggml_tensor * selected_experts, int n_expert_used);

// llama-context.cpp process_ubatch: clears the per-build capture list. Call only on the branch
// that actually calls model.build_graph(...); never on the graph-reuse branch (the previous
// build's registrations are still valid there -- same tensors, same pointers).
void begin_build();

// llama-context.cpp process_ubatch: call once, right after graph_compute() returns
// GGML_STATUS_SUCCESS for this ubatch, so every tensor captured by note_layer_build() this build
// has final host-visible data. Reads back each layer's resolved expert ids, updates the LFRU
// policy's heat and the ledger's prediction precision, and evicts cold experts (VirtualUnlock /
// MADV_DONTNEED) to stay within budget. No-op when disabled.
void harvest();

// llama-moe-cache.cpp impl::copy, before ggml_backend_tensor_set_async reads an expert's bytes
// from host memory for upload to the GPU cache: best-effort page-in of [ptr, ptr+len). No-op
// when disabled (today's behaviour: whatever the OS already has resident from the mmap).
void ensure_resident(const void * ptr, size_t len);

// Joins the background prefetch threads. Call from model/context teardown if present; safe to
// skip (the threads are daemon-like and only touch madvise/PrefetchVirtualMemory, never model
// state), but joining is cleaner for tests and for repeated load/unload in one process.
void shutdown();

} // namespace aidev_ramtier
