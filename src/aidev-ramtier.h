#pragma once

// aidevgenengine: RAM tier for MoE experts (piece "ramtier", IDs C1 + C2).
//
// Goal: run Qwen4 (256 experts/layer, top-8) on PCs with too little RAM to hold every expert,
// without losing speed when RAM is enough. Experts stay memory-mapped (today's code path,
// unchanged bytes on disk and in the file-backed mapping); this module only manages which pages
// of that mapping are kept resident, which get prefetched ahead of use, and which get released
// under RAM pressure. Nothing here changes a single output token: it only changes *when* bytes
// are paged in, which thread does the paging, and whether a cold page gets released early.
//
// Controlled by two env vars, both read once and cached:
//   AIDEV_RAM_TIER=<GiB>|auto   unset/"0"/unparsable = disabled, today's plain mmap behaviour.
//                               "auto"  -> budget = min(total RAM - max(4 GiB, 20% of total),
//                                          resident RSS + 0.88 x system-wide free RAM, this
//                                          process's own Windows Job-Object working-set cap if
//                                          one is in effect -- see
//                                          llama_process_working_set_cap_bytes() in
//                                          llama-mmap.h/.cpp, added Round 10 Session 4 "ramfixes"
//                                          to fix "auto" being blind to a per-process cap that
//                                          GlobalMemoryStatusEx's system-wide free-RAM reading
//                                          cannot see) minus this model's always-resident floor,
//                                          never below 256 MiB left for experts (see
//                                          auto_budget_bytes() below).
//                                          Any one of the three min() terms is skipped when its
//                                          input is unreadable (0); if all three are unreadable
//                                          the budget is unbounded (today's unmanaged-mmap
//                                          behaviour). Recomputed once at first use.
//                               a positive integer -> budget = that many GiB, fixed.
//   AIDEV_EXPERT_PREFETCH=1    only consulted when AIDEV_RAM_TIER is active; turns on the
//                               ledger-driven next-layer prefetch (C2). Off (default): C1's
//                               residency/eviction still runs, just without the extra prefetch.
//
// v1.2.4 (SSD side), all off by default and only read when AIDEV_RAM_TIER is active:
//   AIDEV_RAM_TIER_IDS=1        keeps each layer's expert ids until harvest() has read them. Without it the
//                               graph allocator gives their memory to later nodes of the same graph, and
//                               harvest() reads whatever those nodes wrote: the tier then counts, keeps and
//                               evicts the wrong experts, and the read-ahead asks for addresses that do not
//                               exist (PrefetchVirtualMemory: error 87). Also keeps the ids per context, so
//                               the drafting context's graph does not replace the main one's, and does not
//                               mark an expert resident whose request was refused.
//   AIDEV_EXPERT_PREFETCH_REUSE=1  the read-ahead of AIDEV_EXPERT_PREFETCH=1 (needed) also when a kept graph
//                               is used again, not only when one is built. Turns AIDEV_RAM_TIER_IDS on.
//   AIDEV_EXPERT_PREFETCH_LIST=1  one request per layer, at most 24 pieces per call to the system: after the
//                               layer's router, for exactly the chosen experts that are not in RAM (layers
//                               whose experts the CPU computes, no MoE cache). Works without
//                               AIDEV_EXPERT_PREFETCH; with it, the guessed experts of a layer also go out
//                               as one request. Turns AIDEV_RAM_TIER_IDS on.
//   AIDEV_EXPERT_PREFETCH_STATS=1  logs the read-ahead counters ("read-ahead totals", see log_stats() in
//                               aidev-ramtier.cpp) after steps 1, 2, 4, ... 256, then every 256 steps, and when
//                               a model is freed. Changes nothing else. On whenever one of the three above is.
//
// v1.2.6, Windows only, on by default, read once:
//   AIDEV_WS_KEEP_MAX=0         the working-set calls as before. Without it (or with 1) the working-set maximum is
//                               kept at the total RAM or more and never lowered: a maximum below the real working
//                               set makes each of these calls throw all unlocked pages out of memory.
//
// Policy: colibri's demand-frequency score (qcp_score/qcp_admit, aidev-ramtier-policy.h) decides
// which (layer, expert) to keep resident under the budget. Prediction: colibri's expert ledger
// (aidev-ramtier-ledger.h, EL_REPEAT source only in this first version -- see that file's header
// comment) decides what to prefetch ahead of a layer. Both are ported from colibri (Apache-2.0),
// see licenses/LICENSE-colibri and licenses/NOTICE-colibri.
#include <cstddef>
#include <cstdint>
#include <string>

struct ggml_cgraph;
struct ggml_context;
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

// ---------------------------------------------------------------------------------------------
// The new low-memory mode's engine-side pieces -- pure,
// side-effect-free helpers factored out specifically so tests/test-aidev-ramtier.cpp can exercise
// the actual decision logic with plain numbers, with no env var, model, ggml, or mmap required.
// None of these check enabled()/AIDEV_RAM_TIER themselves. Most call sites are behind an
// enabled() check of their own (llama-model.cpp's prefetch gate and floor lock; aidev-ramtier.cpp's
// ensure_capacity()/current_budget_bytes()); the floor-sizing loop in llama-model.cpp calls
// floor_counts_tensor() unguarded, but only to decide whether to call the already-gated
// note_model_tensor_for_floor(). So calling one of these when the RAM tier is off is harmless (it
// just computes a value nobody uses), never a behaviour change.
// ---------------------------------------------------------------------------------------------

// The "auto" budget formula (see the AIDEV_RAM_TIER=auto comment above): bytes left for expert
// residency = min(total_ram - max(4 GiB, total_ram/5), rss + avail*0.88, ws_cap) - floor, never
// below 256 MiB (MIN_EXPERT_BUDGET_BYTES, aidev-ramtier.cpp) so a floor that would otherwise
// consume the whole budget cannot starve experts down to zero. Any of total_ram/avail/ws_cap
// passed as 0 means "unknown" and that term is left out of the min() entirely (not treated as
// zero, which would wrongly clamp the budget to nothing); if all three are 0 the result is
// SIZE_MAX (fail open to today's unmanaged-mmap behaviour) regardless of floor.
size_t auto_budget_bytes(size_t total_ram, size_t rss, size_t avail, size_t ws_cap, size_t floor);

// In a container the system's RAM reading is the host's. host_total, or the cgroup memory limit of the folder
// `cgroup_dir` (version 2, else version 1) when that is smaller; the Linux total RAM reading goes through this.
size_t limited_total_ram(size_t host_total, const std::string & cgroup_dir);

// llama-model.cpp's two floor call sites (sizing, and the floor lock): true if the named tensor is
// part of the model's always-read floor -- the tensors every token reads in full, which the
// floor-sizing pass subtracts from the expert budget and lock_floor_ranges() pins. False for:
//   - a routed-expert tensor (register_layer() tracks those separately, under the expert budget);
//   - a row-lookup table, read with ggml_get_rows() indexed by token id, so each token reads only
//     a few of its rows, never the whole table. Pinning or budgeting the whole table buys nothing
//     and, for the 11.5 GB per-layer table, starves the PC. This holds whatever
//     the lazy mode: with --lazy-mode off the table is mmap'd, not read in full.
//       per_layer_token_embd.weight  always a row lookup.
//       token_embd.weight            a row lookup only when the model has its own output head;
//                                    with a tied output (output == token_embd) the output matmul
//                                    reads the whole table every token, so it stays floor. The
//                                    caller says which via token_embd_is_lookup_only.
// True otherwise (an ordinary dense/attention/output/norm tensor).
bool floor_counts_tensor(const char * name, bool token_embd_is_lookup_only);

// The most this process may pin for its floor tensors (lock_floor_ranges()'s limit_bytes): the
// "auto" budget's pre-floor term -- min(total_ram - max(4 GiB, total_ram/5), rss + avail*0.88,
// ws_cap), the same three terms as auto_budget_bytes() with the same "0 = unknown, skip that term"
// rule -- minus 256 MiB (the minimum the expert budget always keeps). So floor locking plus the
// smallest expert budget never exceed what the auto budget lets this process hold, and the
// max(4 GiB, 20%) reserve for the rest of the PC is never pinned. 0 (lock nothing) when all three
// inputs are unknown or the pre-floor term is 256 MiB or less: without a RAM reading there is no
// way to show a lock is safe.
size_t floor_lock_limit_bytes(size_t total_ram, size_t rss, size_t avail, size_t ws_cap);

// floor_lock_limit_bytes() from this process's live readings (total RAM, RSS, available RAM, the
// Job-Object working-set cap), further capped at fixed GiB - 256 MiB in AIDEV_RAM_TIER=<GiB> mode.
// 0 when the RAM tier is off.
size_t current_floor_lock_limit_bytes();

// llama-model.cpp, right before the ml.init_mappings(...) call that used to pass prefetch=true
// unconditionally: whether the load-time whole-file prefetch is worth
// issuing. model_bytes is the total bytes that prefetch would actually walk -- every tensor in
// this load except whatever the lazy loader itself already excludes as a lazy-read range (NOT
// the same exclusion as floor_counts_tensor()'s routed-expert case above: a routed expert tensor
// still counts toward model_bytes, since the whole-file prefetch pages it in too). True (today's
// behaviour, unconditionally) whenever budget_bytes is SIZE_MAX (unbounded/unknown) or the model
// fits; false only when the model is strictly bigger than a known, finite budget -- prefetching
// pages this process's own accounting plans to evict again almost immediately is wasted I/O, and
// can outright fail under a tight per-process working-set cap (see llama_prefetch()'s own
// Job-Object short-circuit, llama-mmap.cpp).
bool should_prefetch_whole_file(size_t model_bytes, size_t budget_bytes);

// Test seam for lock_range_best_effort()'s Windows VirtualLock-grow-and-retry path: production
// always uses the real Win32 calls (VirtualLock / GetProcessWorkingSetSize /
// SetProcessWorkingSetSize); a real OS call cannot be made to fail to order, so a test may inject
// fakes here to drive the retry logic deterministically. Any null field falls back to the real
// call for that one operation; a default-constructed lock_ops{} (every field null) restores
// production behaviour for all three. Kept deliberately minimal (plain function pointers, no
// captures, no virtual dispatch) per the brief: this exists only to make a Windows-only retry
// loop testable on the same CPU-only build everything else here already uses.
struct lock_ops {
    bool (*lock)(void * ptr, size_t len)                      = nullptr;
    bool (*get_working_set)(size_t * min_bytes, size_t * max_bytes) = nullptr;
    bool (*set_working_set)(size_t min_bytes, size_t max_bytes)     = nullptr;
    size_t (*total_ram)()                                           = nullptr; // bytes, 0 = unknown
};
void set_lock_ops_for_testing(const lock_ops & ops);

// Overrides AIDEV_WS_KEEP_MAX: 0 = off, 1 = on, -1 = as the environment says (production).
void set_ws_keep_max_for_testing(int keep);

// Best-effort VirtualLock on Windows (false, no-op on POSIX -- "POSIX release has no paired lock
// step", per this file's original header comment; RLIMIT_MEMLOCK's 8 MiB default makes a paired
// mlock-style retry loop there a near-certain failure anyway, so it is out of scope here). On a
// first failure, mirrors --mlock's own grow-working-set-and-retry (src/llama-mmap.cpp's
// llama_mlock::impl::raw_lock, lines ~1038-1062): reads this process's current working-set quota,
// grows the min by len + 1 MiB and the max by at least that (see AIDEV_WS_KEEP_MAX above), and
// retries VirtualLock exactly once more. Returns
// true the moment any attempt succeeds; false (logging "expert pinning limit reached, running
// unpinned" once per process, not once per call) if the retry also fails, or if the working-set
// quota could not be read/grown at all. Every OS call goes through the lock_ops seam above, so
// this is deterministically testable without the real Win32 APIs.
bool lock_range_best_effort(const void * ptr, size_t len);

// Fix round 1 (review): lock_range_best_effort()'s Windows working-set growth is now bounded
// (never more than floor bytes + the current expert budget + 64 MiB of *total* outstanding
// growth -- see aidev-ramtier.cpp's ws_growth_cap_bytes()) and symmetric (release_range(), the
// internal function release_range_for_testing() below calls, shrinks a range's growth back out
// the moment that range is released, and a model's own teardown restores the pre-growth baseline
// outright -- see release_model()). Three small test seams for this, since the real cap/baseline
// are derived from the same enabled()-gated model state as everything else on this page (not
// reachable from a test process, which never sets AIDEV_RAM_TIER -- see aidev-ramtier.cpp's
// get_env_config()):
//   set_ws_growth_cap_for_testing(cap)   overrides ws_growth_cap_bytes()'s result outright;
//                                         SIZE_MAX (the default) means "compute it for real".
//   reset_ws_growth_state_for_testing()  clears the baseline/total-growth/grown-ranges
//                                         bookkeeping to "nothing has grown yet", without
//                                         touching the OS (unlike production's
//                                         restore_ws_baseline(), which also tries to set the
//                                         real working-set quota back to baseline).
//   release_range_for_testing(ptr, len)  calls the same internal release_range() that eviction
//                                         uses (VirtualUnlock/MADV_DONTNEED plus the symmetric
//                                         shrink), so a test can exercise the shrink-on-release
//                                         path without a real ram_tier/model.
void set_ws_growth_cap_for_testing(size_t cap_bytes);
void reset_ws_growth_state_for_testing();
void release_range_for_testing(const void * ptr, size_t len);

// llama-model.cpp load_tensors(), once per load, right after load_all_data() (and any later
// weight-mutating pass such as load_tensors_hadamard()) -- the earliest point every tensor this
// load created has its final host-visible data pointer, which the earlier floor-sizing pass
// (begin_model_floor()/note_model_tensor_for_floor()/commit_model_floor() above) deliberately
// runs before and so cannot use (see that pass's own comment for why it must run that early).
// Call once per floor tensor (same floor_counts_tensor() classification as the sizing pass) to
// record its range for lock_floor_ranges() below. No-op for a null pointer or zero length.
void register_floor_tensor_range(const void * ptr, size_t n_bytes);

// Tries lock_range_best_effort() on the ranges register_floor_tensor_range() recorded since the
// last call (draining the list either way, so a later model's registrations never pile onto a
// previous one's). Independent of the expert-residency budget (these tensors are read every
// token), but never locks more than limit_bytes in total: a range that would
// take the total past limit_bytes is skipped and the next, smaller ones are still tried. The call
// site passes current_floor_lock_limit_bytes(). Returns the total bytes actually locked, for a
// one-time log line at the call site.
//
// owner identifies the model doing the locking (llama-model.cpp passes its llama_model). When at
// least one range was registered, that model becomes the owner of this process's working-set
// growth, so only its own release_model() call restores the pre-growth baseline.
// nullptr leaves the owner unchanged.
size_t lock_floor_ranges(size_t limit_bytes, const void * owner);

// The current RAM-tier expert-residency budget (SIZE_MAX if AIDEV_RAM_TIER=auto and nothing
// constrains it, or if AIDEV_RAM_TIER is unset -- callers needing the "unset" case to mean
// something else must check enabled() themselves first, same as every other function on this
// page). Exposed publicly only so llama-model.cpp's should_prefetch_whole_file() call site can
// read the same number ensure_capacity() will separately (and a little later) compute and cache
// into the residency tracker; not itself cached.
size_t current_budget_bytes();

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

// llama-graph.cpp build_moe_ffn, the tensor to hand to note_layer_build(): selected_experts itself, or with
// AIDEV_RAM_TIER_IDS a copy of it that stays valid until the graph is done. With AIDEV_EXPERT_PREFETCH_LIST and
// experts_on_cpu it also adds the node that asks for the layer's missing experts. Both nodes only read.
ggml_tensor * keep_ids(ggml_context * ctx, ggml_cgraph * gf, int il, ggml_tensor * selected_experts,
                       ggml_tensor * down_exps, bool experts_on_cpu);

// Graph nodes keep_ids() adds per layer (0 with the switches off), for llama_context::graph_max_nodes().
int extra_nodes_per_layer();

// llama-context.cpp process_ubatch: clears the per-build capture list. Call only on the branch
// that actually calls model.build_graph(...); never on the graph-reuse branch (the previous
// build's registrations are still valid there -- same tensors, same pointers). ctx: the llama_context,
// only used with AIDEV_RAM_TIER_IDS (one capture list per context). end_build(): the build is over.
void begin_build(const void * ctx);
void end_build();

// llama-context.cpp process_ubatch, the graph-reuse branch, before the graph runs: AIDEV_EXPERT_PREFETCH_REUSE.
void note_reuse(const void * ctx);

// llama-context.cpp process_ubatch: call once, right after graph_compute() returns
// GGML_STATUS_SUCCESS for this ubatch, so every tensor captured by note_layer_build() this build
// has final host-visible data. Reads back each layer's resolved expert ids, updates the LFRU
// policy's heat and the ledger's prediction precision, and evicts cold experts (VirtualUnlock /
// MADV_DONTNEED) to stay within budget. No-op when disabled.
void harvest(const void * ctx);

// llama-moe-cache.cpp impl::copy, before ggml_backend_tensor_set_async reads an expert's bytes
// from host memory for upload to the GPU cache: best-effort page-in of [ptr, ptr+len). No-op
// when disabled (today's behaviour: whatever the OS already has resident from the mmap).
void ensure_resident(const void * ptr, size_t len);

// Joins the background prefetch threads and restores the Windows working-set quota to its
// pre-growth baseline, unconditionally (process-exit semantics). No-op when disabled. Model
// teardown uses release_model() below instead.
void shutdown();

// llama_model::~llama_model(): joins the background prefetch threads (a queued job may still point
// into this model's mmap, which is about to be unmapped), then restores the working-set baseline
// only if this model owns the growth (it was the last to lock floor tensors via
// lock_floor_ranges(), or no owner was recorded). llama-server's startup memory
// check loads and frees a no_alloc probe of the same model; that probe must never undo the real
// model's floor-lock growth, and a model swap's reset (register_layer() seeing new tensor
// pointers) no longer restores the baseline at all, because by then the new model's floor lock
// has already run. No-op when disabled.
void release_model(const void * model);

// Test seams that drive the real ram_tier singleton without AIDEV_RAM_TIER, which
// a test process cannot turn on after the fact (env is read once and cached). Each calls exactly
// the code its production counterpart calls, minus the enabled() check. Never called in
// production.
//   register_layer_for_testing(...)    = register_layer(...)
//   release_model_for_testing(model)   = release_model(model)
//   prefetch_done_for_testing(il, e)   = what a prefetch worker does after reading (il, e)
//   harvest_for_testing()              = harvest(nullptr)
//   keep_ids_for_testing(...)          = keep_ids(...) with AIDEV_EXPERT_PREFETCH_LIST=1
//   read_ahead_counts_for_testing(...) = the router requests, calls and refused calls so far
void register_layer_for_testing(int il, int64_t n_expert, int n_expert_used_max, int n_layer_total,
                                ggml_tensor * up_exps, ggml_tensor * gate_exps,
                                ggml_tensor * down_exps, ggml_tensor * gate_up_exps);
void release_model_for_testing(const void * model);
void prefetch_done_for_testing(int il, int e);
void harvest_for_testing();
ggml_tensor * keep_ids_for_testing(ggml_context * ctx, ggml_cgraph * gf, int il, ggml_tensor * selected_experts,
                                   ggml_tensor * down_exps);
void read_ahead_counts_for_testing(uint64_t * requests, uint64_t * calls, uint64_t * refused);

} // namespace aidev_ramtier
