// aidevgenengine: RAM tier for MoE experts (piece "ramtier", IDs C1 + C2). See aidev-ramtier.h
// for the design summary and D:\newmodeltesting\engine\BRIEF.md for the brief this implements.
//
// Ported pieces: aidev-ramtier-policy.h (colibri c/tier.h + c/qwen36_cache_policy.h) and
// aidev-ramtier-ledger.h (colibri c/expert_ledger.h), both Apache-2.0 -- see their own headers
// for the per-file attribution comment this file's own code does not repeat.
//
// Everything in this file is new (not ported): the budget probe, the residency bookkeeping that
// ties the ported policy/ledger to real tensors, and the prefetch thread pool. The two platform
// primitives it needs are reused rather than reinvented where the engine already has them:
//   - prefetch:  llama_prefetch() (src/llama-mmap.{h,cpp}) -- PrefetchVirtualMemory / madvise.
//   - eviction:  not available upstream (llama_mmap::unmap_fragment munmaps permanently, wrong
//                for a page we expect to re-fault later), so release_range() below implements it
//                directly, exactly as the brief specifies: VirtualUnlock on Windows (paired with
//                a best-effort VirtualLock when a cold expert is promoted back to hot, since
//                VirtualUnlock on a range this process never locked is a documented no-op) and
//                MADV_DONTNEED on POSIX (no paired lock needed there).
//
// Both release primitives are correct for a *file-backed, read-only* mapping specifically: a page
// released this way (VirtualUnlock, or MADV_DONTNEED on a shared/file mapping per Linux's madvise
// manpage) is only unmapped from the process's resident set, not from the file association, so a
// later access re-faults and re-reads the unchanged bytes from the backing file -- never stale
// (nothing here ever writes through this mapping) and never zero-filled (that would be
// MADV_FREE/DiscardVirtualMemory's anonymous-memory semantics, not file-backed-mmap semantics;
// neither is used here).
//
// Review-fix note (fix round, see the "ramtier" piece's commit log for the full report): two
// bugs from the first version are fixed in this revision.
//   1. resident_bytes_ accounting never matched hot_'s assumed-resident default, so eviction and
//      C2 prefetch were both dead code whenever AIDEV_RAM_TIER was on. Fixed by moving all
//      residency accounting into aidev-ramtier-residency.h's residency_tracker, which starts
//      every key cold (hot_ = 0, resident_bytes_ = 0) and only promotes (and grows
//      resident_bytes_) on an actual touch or completed prefetch -- see that header's own
//      comment for the full before/after. Factoring the accounting out also makes it unit-
//      testable without ggml/mmap (tests/test-aidev-ramtier.cpp).
//   2. Minor risk: ram_tier is a process-wide singleton sized once ("first call wins"), with no
//      model-identity check -- a process that reloads a different model into the same context
//      (e.g. the server swapping models) would keep the old model's stale tensor pointers and a
//      still-queued prefetch job could later touch memory that model's mmap no longer owns.
//      Fixed two ways: (a) register_layer() now notices when an already-registered layer's
//      tensor base pointer changes (cheap: 4 pointer comparisons) and resets every tracked
//      pointer and the residency_tracker before trusting the new registration; (b)
//      llama_model::~llama_model() (src/llama-model.cpp) now calls aidev_ramtier::shutdown()
//      before its mmap-owning pimpl is torn down, draining any still-queued prefetch job to
//      completion (the mmap is still valid at that point) and joining both worker threads, so
//      none can run after the unmap. (a) alone cannot close the gap because by the time a new
//      model's tensors are registered, a prefetch job queued against the *old* model's freed
//      mmap could already have run; (b) is the actual safety fix, (a) keeps the accounting
//      correct across a swap that does go through a clean teardown.

#include "aidev-ramtier.h"
#include "aidev-ramtier-ledger.h"
#include "aidev-ramtier-policy.h"
#include "aidev-ramtier-residency.h"

#include "llama-impl.h"
#include "llama-mmap.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>

#if defined(_WIN32)
#   ifndef NOMINMAX
#       define NOMINMAX
#   endif
#   ifndef WIN32_LEAN_AND_MEAN
#       define WIN32_LEAN_AND_MEAN
#   endif
#   include <windows.h>
#   include <psapi.h>
#else
#   include <sys/mman.h>
#   include <sys/resource.h>
#   include <unistd.h>
#   if defined(__linux__)
#       include <sys/sysinfo.h>
#   endif
#endif

namespace aidev_ramtier {
namespace {

// ---------------------------------------------------------------------------------------------
// env parsing (rule 1 in BRIEF.md: read once, cached)
// ---------------------------------------------------------------------------------------------

enum class mode_t { off, autosize, fixed_gib };

struct env_config {
    mode_t mode = mode_t::off;
    double fixed_gib = 0.0;
    bool   prefetch = false;
};

const env_config & get_env_config() {
    static const env_config cfg = [] {
        env_config c;
        const char * e = getenv("AIDEV_RAM_TIER");
        if (e && *e && strcmp(e, "0") != 0) {
            if (!strcmp(e, "auto") || !strcmp(e, "AUTO") || !strcmp(e, "Auto")) {
                c.mode = mode_t::autosize;
            } else {
                char * end = nullptr;
                const double gib = strtod(e, &end);
                if (end != e && gib > 0.0) {
                    c.mode = mode_t::fixed_gib;
                    c.fixed_gib = gib;
                }
            }
        }
        if (c.mode != mode_t::off) {
            const char * p = getenv("AIDEV_EXPERT_PREFETCH");
            c.prefetch = p != nullptr && atoi(p) != 0;
        }
        return c;
    }();
    return cfg;
}

// ---------------------------------------------------------------------------------------------
// RAM budget: colibri qwen36_cap_for_ram's shape (c/qwen36.c:5352-5366), not a verbatim port --
// that function also sizes a fixed-slot malloc'd cache for colibri's own engine; ours only needs
// the budget-in-bytes half of it, since residency itself is tracked per (layer, expert) below.
// ---------------------------------------------------------------------------------------------

size_t process_rss_bytes() {
#if defined(_WIN32)
    PROCESS_MEMORY_COUNTERS pmc;
    if (K32GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        return (size_t) pmc.WorkingSetSize;
    }
    return 0;
#elif defined(__linux__)
    long size_pages = 0, rss_pages = 0;
    FILE * f = fopen("/proc/self/statm", "r");
    if (f) {
        if (fscanf(f, "%ld %ld", &size_pages, &rss_pages) != 2) {
            rss_pages = 0;
        }
        fclose(f);
    }
    const long page_size = sysconf(_SC_PAGESIZE);
    return rss_pages > 0 && page_size > 0 ? (size_t) rss_pages * (size_t) page_size : 0;
#else
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) == 0 && ru.ru_maxrss > 0) {
        return (size_t) ru.ru_maxrss * 1024; // ru_maxrss is KB on the platforms that reach this branch
    }
    return 0;
#endif
}

// 0 means "unknown". Callers must fail open (treat as unlimited budget), not as zero free RAM --
// the latter would evict every expert on a platform whose free-RAM probe does not exist.
size_t free_ram_bytes() {
#if defined(_WIN32)
    MEMORYSTATUSEX ms;
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        return (size_t) ms.ullAvailPhys;
    }
    return 0;
#elif defined(__linux__)
    struct sysinfo si;
    if (sysinfo(&si) == 0) {
        return (size_t) si.freeram * (size_t) si.mem_unit;
    }
    return 0;
#else
    const long pages = sysconf(_SC_AVPHYS_PAGES);
    const long page_size = sysconf(_SC_PAGESIZE);
    return pages > 0 && page_size > 0 ? (size_t) pages * (size_t) page_size : 0;
#endif
}

// ---------------------------------------------------------------------------------------------
// model floor: bytes of the loaded GGUF's own tensors that register_layer() never sees (so this
// tracker can neither account for nor evict them), sized once per model load and subtracted from
// compute_budget_bytes()'s result below. See aidev-ramtier.h's comment on begin_model_floor() /
// note_model_tensor_for_floor() / commit_model_floor() for the call sequence and why; llama-
// model.cpp's load_tensors() is the call site.
//
// g_floor_pending accumulates while llama-model.cpp loops over this load's tensors; g_floor_bytes
// is the last committed total compute_budget_bytes() actually reads. Both are only ever written
// by the model-loading thread, and strictly before that same model's first register_layer() call
// (load_tensors() must return before the graph that calls register_layer() can be built), so a
// relaxed store/load is enough -- no concurrent writer, and the one reader that matters
// (compute_budget_bytes(), called from ensure_capacity()/harvest() under ram_tier's own mutex)
// only runs after commit_model_floor() has already happened-before it on the same thread of
// execution that drove the load.
// ---------------------------------------------------------------------------------------------

std::atomic<size_t> g_floor_pending{0};
std::atomic<size_t> g_floor_bytes{0};

bool name_ends_with(const char * s, const char * suffix) {
    const size_t ls = strlen(s);
    const size_t lf = strlen(suffix);
    return ls >= lf && strcmp(s + (ls - lf), suffix) == 0;
}

// Port of engine/tools/bytes_by_group.py's RE_EXPERTS / classify(): the ONLY tensors
// register_layer() ever hands this tracker are a layer's routed-expert weight tensors (see that
// function above and aidev-ramtier-residency.h's own header comment) -- every other tensor
// (what the Python script buckets as dense / mtp_layer / output_head / other) is floor, and the
// floor only needs their combined total, not the per-bucket breakdown, so this collapses straight
// to the one predicate that matters.
bool is_routed_expert_tensor(const char * name) {
    return name_ends_with(name, ".ffn_gate_exps.weight")   ||
           name_ends_with(name, ".ffn_up_exps.weight")     ||
           name_ends_with(name, ".ffn_down_exps.weight")   ||
           name_ends_with(name, ".ffn_gate_up_exps.weight");
}

// Never lets the floor alone (or noise/rounding around it) starve expert residency down to
// nothing: if the floor would consume the whole naive budget (e.g. AIDEV_RAM_TIER=<small GiB> on
// a box too small for this model), leave this much room for experts rather than clamping to 0,
// which evict_if_over_budget() would otherwise treat as "evict everything, forever."
constexpr size_t MIN_EXPERT_BUDGET_BYTES = 256ull << 20; // 256 MiB

size_t subtract_model_floor(size_t budget) {
    if (budget == SIZE_MAX) {
        return budget; // unbounded (fail-open) budget stays unbounded
    }
    const size_t floor = g_floor_bytes.load(std::memory_order_relaxed);
    if (floor == 0) {
        return budget; // not committed yet (or genuinely zero) -- unchanged, same as before this patch
    }
    return budget > floor + MIN_EXPERT_BUDGET_BYTES ? budget - floor : MIN_EXPERT_BUDGET_BYTES;
}

// Recomputed once per process (not per token): RAM tiering targets the steady-state working
// set, not a number that should jitter as the OS reclaims/returns pages mid-conversation.
//
// Bug 2 fix (Round 10 Session 4, "ramfixes" piece; see docs/round10_status.md's "16GB RAM
// mystery"): free_ram_bytes() (GlobalMemoryStatusEx / sysinfo) only ever sees *system-wide* free
// RAM. A per-process hard cap -- a Windows Job Object with JOB_OBJECT_LIMIT_WORKINGSET, e.g. a
// small-RAM-machine simulation via tools/ramcap, or a real deployment sharing the box with
// something else that uses Job Objects -- does not reduce that system-wide number at all on a box
// that otherwise has plenty of total RAM, so "auto" mode never reacted to it (confirmed: Session
// 2's 16 GiB-capped retest showed no change in the computed budget). Fixed by also reading this
// process's own job-object working-set ceiling (llama_process_working_set_cap_bytes(), 0 when none
// is in effect -- the normal case) and using whichever constraint is tighter. The cap is a hard
// ceiling on this process's *entire* resident set (floor + hot experts), exactly like the
// fixed_gib and free-ram-derived budgets above, so it is comparable without its own scaling
// factor (unlike free_ram, which gets a 0.88 safety margin because it is only an estimate of
// future availability, not an OS-enforced number) -- and subtract_model_floor() below turns all
// three into the same expert-only-budget shape before any of them reach tracker_.
size_t compute_budget_bytes() {
    const env_config & cfg = get_env_config();
    if (cfg.mode == mode_t::fixed_gib) {
        const double bytes = cfg.fixed_gib * (double) (1ull << 30);
        const size_t budget = bytes >= (double) SIZE_MAX ? SIZE_MAX : (size_t) bytes;
        return subtract_model_floor(budget);
    }
    const size_t rss = process_rss_bytes();
    const size_t free_ram = free_ram_bytes();
    const size_t ws_cap = llama_process_working_set_cap_bytes(); // 0 = no per-process cap (normal case)
    if (free_ram == 0 && ws_cap == 0) {
        return SIZE_MAX; // unknown and uncapped: fail open to today's unmanaged-mmap behaviour
    }
    size_t budget = SIZE_MAX;
    if (free_ram != 0) {
        const double raw = (double) rss + (double) free_ram * 0.88;
        budget = raw >= (double) SIZE_MAX ? SIZE_MAX : (size_t) raw;
    }
    if (ws_cap != 0) {
        budget = std::min(budget, ws_cap);
    }
    // rss above already includes the floor (this model's always-resident tensors are loaded
    // long before compute_budget_bytes() is first called -- see the call site comment), but
    // resident_bytes_ in aidev-ramtier-residency.h, what this budget is actually compared
    // against, counts only hot *expert* bytes. Subtracting the floor here cancels its
    // contribution back out of rss (and out of ws_cap, which also covers the floor), leaving
    // what is genuinely left over for expert residency.
    return subtract_model_floor(budget);
}

// ---------------------------------------------------------------------------------------------
// page-range primitives
// ---------------------------------------------------------------------------------------------

void prefetch_range(const void * ptr, size_t len) {
    if (!ptr || !len) {
        return;
    }
    llama_prefetch({ { ptr, len } });
}

void release_range(const void * ptr, size_t len) {
    if (!ptr || !len) {
        return;
    }
#if defined(_WIN32)
    VirtualUnlock(const_cast<void *>(ptr), len);
#else
    madvise(const_cast<void *>(ptr), len, MADV_DONTNEED);
#endif
}

void lock_range_best_effort(const void * ptr, size_t len) {
    if (!ptr || !len) {
        return;
    }
#if defined(_WIN32)
    VirtualLock(const_cast<void *>(ptr), len);
#else
    (void) ptr; (void) len; // POSIX release has no paired lock step (brief: MADV_DONTNEED only)
#endif
}

// ---------------------------------------------------------------------------------------------
// per-layer expert tensor ranges
// ---------------------------------------------------------------------------------------------

struct expert_range {
    void * base = nullptr;
    size_t stride = 0; // bytes per expert (tensor->nb[2])
};

struct layer_experts {
    bool    registered = false;
    int64_t n_expert = 0;
    expert_range up, gate, down, gate_up;
};

struct captured_layer {
    int il = -1;
    ggml_tensor * selected_experts = nullptr;
    int n_expert_used = 0;
};

// ---------------------------------------------------------------------------------------------
// RamTier: ties the ported LFRU policy + expert ledger (via residency_tracker) to real tensors
// and real pages.
// ---------------------------------------------------------------------------------------------

class ram_tier {
public:
    static ram_tier & instance() {
        static ram_tier rt;
        return rt;
    }

    void register_layer(int il, int64_t n_expert, int n_expert_used_max, int n_layer_total,
                         ggml_tensor * up, ggml_tensor * gate, ggml_tensor * down, ggml_tensor * gate_up) {
        const expert_range new_up      = tensor_range(up);
        const expert_range new_gate    = tensor_range(gate);
        const expert_range new_down    = tensor_range(down);
        const expert_range new_gate_up = tensor_range(gate_up);

        // Review-fix: model-identity guard. Detect a different model landing on an
        // already-registered layer (new base pointers) before trusting it -- see this file's
        // header comment and reset_for_new_model() below.
        bool need_reset = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (tracker_.initialized() && il >= 0 && (size_t) il < layers_.size() && layers_[il].registered) {
                const layer_experts & l = layers_[il];
                need_reset = l.up.base != new_up.base || l.gate.base != new_gate.base ||
                             l.down.base != new_down.base || l.gate_up.base != new_gate_up.base;
            }
        }
        if (need_reset) {
            // Must run with mu_ NOT held: it joins the prefetch pool, and worker_loop() itself
            // takes mu_ twice per job, so holding it here would deadlock the join.
            reset_for_new_model();
        }

        std::lock_guard<std::mutex> lk(mu_);
        if (!tracker_.initialized()) {
            ensure_capacity(n_layer_total, n_expert, n_expert_used_max);
        }
        if (il < 0 || (size_t) il >= layers_.size()) {
            return;
        }
        if (n_expert > n_expert_) {
            n_expert = n_expert_; // defensive clamp; Qwen4 is uniformly 256 experts/layer
        }
        layer_experts & l = layers_[il];
        l.n_expert = n_expert;
        l.up      = new_up;
        l.gate    = new_gate;
        l.down    = new_down;
        l.gate_up = new_gate_up;
        l.registered = true;
        tracker_.register_layer(il, l.up.stride + l.gate.stride + l.down.stride + l.gate_up.stride);
    }

    void note_layer_build(int il, ggml_tensor * selected_experts, int n_expert_used) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            captured_.push_back({ il, selected_experts, n_expert_used });
        }
        if (prefetch_enabled()) {
            plan_and_prefetch(il);
        }
    }

    void begin_build() {
        std::lock_guard<std::mutex> lk(mu_);
        captured_.clear();
    }

    void harvest() {
        std::vector<captured_layer> batch;
        {
            std::lock_guard<std::mutex> lk(mu_);
            batch = captured_;
        }
        if (batch.empty()) {
            return;
        }

        // Review-fix: lock-scope only, see this piece's commit message for the full report.
        // mu_ must stay held for every tracker_ mutation below (touch/resolve/
        // evict_if_over_budget), exactly as before -- but NOT for the OS syscalls that act on
        // the outcome (VirtualLock/VirtualUnlock on Windows, madvise on POSIX), because
        // worker_loop() (the prefetch pool, see below) needs mu_ twice per job and must not be
        // blocked for however long those syscalls take. So: snapshot the tensor ranges for every
        // promoted/evicted (il, e) pair while still locked, release the lock, then run the
        // syscalls unlocked off the snapshot. This changes only *when* the syscalls run, never
        // *what* tracker_ decided -- lock_newly_promoted()/release_tensor_ranges() are pure
        // syscall wrappers with no feedback into tracker_'s state.
        std::vector<std::pair<layer_experts, int>> to_lock;
        std::vector<std::pair<layer_experts, int>> to_release;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (tracker_.budget_bytes() == 0) {
                tracker_.set_budget_bytes(compute_budget_bytes());
            }
            int ids[EL_RANKS];
            for (const auto & c : batch) {
                if (!c.selected_experts || c.il < 0 || (size_t) c.il >= layers_.size()) {
                    continue;
                }
                const int k = clamp_k(c.n_expert_used);
                const int64_t n_tokens = c.selected_experts->ne[1];
                for (int64_t t = 0; t < n_tokens; ++t) {
                    read_row(c.selected_experts, t, k, ids);
                    const std::vector<int> promoted = tracker_.touch(c.il, ids, k);
                    for (int e : promoted) {
                        to_lock.emplace_back(layers_[c.il], e);
                    }
                    if (t == n_tokens - 1) {
                        tracker_.resolve(c.il, ids, k);
                    }
                }
            }
            const std::vector<evicted_key> evicted = tracker_.evict_if_over_budget();
            for (const auto & ev : evicted) {
                if (ev.il < 0 || (size_t) ev.il >= layers_.size()) {
                    continue; // matches release_tensor_ranges()'s own prior bounds check
                }
                to_release.emplace_back(layers_[ev.il], ev.e);
            }
        }
        // Unlocked from here: the snapshots above are local copies, so no access to
        // layers_/tracker_ below -- safe to run with mu_ released.
        for (const auto & p : to_lock) {
            lock_newly_promoted(p.first, p.second);
        }
        for (const auto & r : to_release) {
            release_tensor_ranges(r.first, r.second);
        }
    }

    void ensure_resident_raw(const void * ptr, size_t len) {
        prefetch_range(ptr, len);
    }

    void shutdown() {
        {
            std::lock_guard<std::mutex> lk(pool_mu_);
            stop_pool_ = true;
        }
        pool_cv_.notify_all();
        for (auto & t : pool_) {
            if (t.joinable()) {
                t.join();
            }
        }
        pool_.clear();
    }

private:
    struct job {
        int il;
        int e;
    };

    ram_tier() = default;
    ~ram_tier() {
        shutdown();
    }
    ram_tier(const ram_tier &) = delete;
    ram_tier & operator=(const ram_tier &) = delete;

    static int clamp_k(int n_expert_used) {
        if (n_expert_used < 1) return 1;
        if (n_expert_used > EL_RANKS) return EL_RANKS;
        return n_expert_used;
    }

    static expert_range tensor_range(ggml_tensor * t) {
        expert_range r;
        if (t) {
            r.base   = t->data;
            r.stride = (size_t) t->nb[2];
        }
        return r;
    }

    // n_layer_total/n_expert/n_expert_used_max never change while a model stays loaded (first
    // call after init/reset wins). Called with mu_ already held.
    void ensure_capacity(int n_layer_total, int64_t n_expert, int n_expert_used_max) {
        if (n_layer_total < 1) n_layer_total = 1;
        if (n_expert < 1) n_expert = 1;

        n_layer_  = n_layer_total;
        n_expert_ = n_expert;
        layers_.assign((size_t) n_layer_, layer_experts{});

        tracker_.init(n_layer_total, n_expert, n_expert_used_max);
        // compute_budget_bytes() now subtracts the always-resident floor (dense/attention/
        // output-head/MTP weights -- everything except the routed-expert tensors registered
        // above) before returning, via g_floor_bytes, committed once per model load by
        // llama-model.cpp's load_tensors() through begin_model_floor()/
        // note_model_tensor_for_floor()/commit_model_floor() (see aidev-ramtier.h). That call
        // always completes before this ensure_capacity() call (register_layer() -> here only
        // runs from graph build, which starts after the model has fully loaded), so the floor
        // is already committed by the time this line reads it.
        const size_t budget = compute_budget_bytes();
        tracker_.set_budget_bytes(budget);
        // Round 10 Session 4 "ramfixes": one-time visibility into the auto/fixed-GiB budget this
        // run actually landed on -- previously nothing logged this at all, making Bug 2 (auto mode
        // blind to a per-process working-set cap) silently unverifiable from a server log alone.
        // Uses LLAMA_LOG_WARN, not _INFO (this build's default server verbosity filters _INFO/
        // _DEBUG -- see docs/round10_status.md's "Known gotchas" #3). Logged once per model load,
        // not per token, same as compute_budget_bytes() itself.
        const size_t ws_cap = llama_process_working_set_cap_bytes();
        if (budget == SIZE_MAX) {
            LLAMA_LOG_WARN("aidev_ramtier: expert-residency budget = unbounded (fail-open; no cap, "
                    "no free-RAM reading)\n");
        } else if (ws_cap != 0) {
            LLAMA_LOG_WARN("aidev_ramtier: expert-residency budget = %.2f GiB (process working-set "
                    "cap is %.2f GiB; budget is whichever of that and the system-wide free-RAM "
                    "reading was tighter)\n",
                    (double) budget / (double) (1ull << 30), (double) ws_cap / (double) (1ull << 30));
        } else {
            LLAMA_LOG_WARN("aidev_ramtier: expert-residency budget = %.2f GiB (no process working-set "
                    "cap detected; system-wide free RAM / fixed GiB was the only constraint)\n",
                    (double) budget / (double) (1ull << 30));
        }
        start_pool();
    }

    // Review-fix: a different model's tensors landed on an already-registered layer. Join the
    // prefetch pool (draining any job still queued against the *old* tensors) before dropping
    // every tracked pointer and resetting the tracker, so the next ensure_capacity() call starts
    // completely clean for the new model. Must be called with mu_ NOT held (see register_layer).
    void reset_for_new_model() {
        shutdown(); // stops the pool, drains the queue to completion, joins both workers

        std::lock_guard<std::mutex> lk(mu_);
        layers_.clear();
        n_layer_ = 0;
        n_expert_ = 0;
        tracker_.reset();
    }

    void read_row(ggml_tensor * t, int64_t token, int k, int * out) const {
        const bool host = t->buffer == nullptr || ggml_backend_buffer_is_host(t->buffer);
        if (host) {
            const uint8_t * base = (const uint8_t *) t->data + (size_t) token * t->nb[1];
            for (int i = 0; i < k; ++i) {
                out[i] = *(const int32_t *) (base + (size_t) i * t->nb[0]);
            }
        } else {
            // Device-resident router output (a GPU build may route on-device): one small
            // synchronous readback. The graph already finished (harvest() runs only after
            // graph_compute() returns success), so this adds no mid-compute sync point.
            std::vector<int32_t> tmp((size_t) k);
            ggml_backend_tensor_get(t, tmp.data(), (size_t) token * t->nb[1], (size_t) k * sizeof(int32_t));
            for (int i = 0; i < k; ++i) {
                out[i] = tmp[(size_t) i];
            }
        }
    }

    static void * expert_ptr(const expert_range & r, int e) {
        return r.base ? (void *) ((uint8_t *) r.base + (size_t) e * r.stride) : nullptr;
    }

    // Called (NOT under mu_, from harvest()) for every expert residency_tracker::touch()
    // reported as a fresh cold -> hot transition this harvest. Takes the layer's tensor-range
    // snapshot by value (copied under mu_ by the caller) instead of (il, e) + a layers_ lookup,
    // so this never touches layers_ and is safe to call unlocked -- see harvest()'s comment.
    void lock_newly_promoted(const layer_experts & l, int e) {
        lock_range_best_effort(expert_ptr(l.up, e), l.up.stride);
        lock_range_best_effort(expert_ptr(l.gate, e), l.gate.stride);
        lock_range_best_effort(expert_ptr(l.down, e), l.down.stride);
        lock_range_best_effort(expert_ptr(l.gate_up, e), l.gate_up.stride);
    }

    // Called (NOT under mu_, from harvest()) for every (layer, expert) residency_tracker::
    // evict_if_over_budget() decided to demote this harvest. Same snapshot-by-value shape as
    // lock_newly_promoted() above, for the same reason.
    void release_tensor_ranges(const layer_experts & l, int e) {
        release_range(expert_ptr(l.up, e), l.up.stride);
        release_range(expert_ptr(l.gate, e), l.gate.stride);
        release_range(expert_ptr(l.down, e), l.down.stride);
        release_range(expert_ptr(l.gate_up, e), l.gate_up.stride);
    }

    // C2: EL_REPEAT-only prefetch for layer il (see aidev-ramtier-ledger.h's header comment for
    // why EL_ROUTER is not fed here yet). Runs at graph-BUILD time, before the expert matmuls
    // for any layer are even built, so the background reads below overlap the rest of graph
    // build plus the compute of earlier layers.
    void plan_and_prefetch(int il) {
        int out[EL_CAND];
        int n = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (il < 0 || (size_t) il >= layers_.size() || !layers_[il].registered) {
                return;
            }
            n = tracker_.plan_prefetch(il, out, EL_CAND);
        }
        if (n > 0) {
            enqueue_prefetch(il, out, n);
        }
    }

    void enqueue_prefetch(int il, const int * eids, int n) {
        std::lock_guard<std::mutex> lk(pool_mu_);
        if (pool_.empty() || stop_pool_) {
            return;
        }
        for (int i = 0; i < n; ++i) {
            queue_.push({ il, eids[i] });
        }
        pool_cv_.notify_one();
    }

    void start_pool() {
        std::lock_guard<std::mutex> lk(pool_mu_);
        if (!pool_.empty()) {
            return;
        }
        stop_pool_ = false;
        constexpr unsigned n_threads = 2; // small reader pool (brief: "a small reader thread pool")
        for (unsigned i = 0; i < n_threads; ++i) {
            pool_.emplace_back([this] { worker_loop(); });
        }
    }

    void worker_loop() {
        for (;;) {
            job j{ -1, -1 };
            {
                std::unique_lock<std::mutex> lk(pool_mu_);
                pool_cv_.wait(lk, [this] { return stop_pool_ || !queue_.empty(); });
                if (stop_pool_ && queue_.empty()) {
                    return;
                }
                if (queue_.empty()) {
                    continue;
                }
                j = queue_.front();
                queue_.pop();
            }
            expert_range up, gate, down, gate_up;
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (j.il < 0 || (size_t) j.il >= layers_.size()) {
                    continue;
                }
                const layer_experts & l = layers_[j.il];
                up = l.up; gate = l.gate; down = l.down; gate_up = l.gate_up;
            }
            prefetch_range(expert_ptr(up, j.e), up.stride);
            prefetch_range(expert_ptr(gate, j.e), gate.stride);
            prefetch_range(expert_ptr(down, j.e), down.stride);
            prefetch_range(expert_ptr(gate_up, j.e), gate_up.stride);
            {
                std::lock_guard<std::mutex> lk(mu_);
                tracker_.mark_prefetched(j.il, j.e);
            }
        }
    }

    std::mutex mu_;
    int     n_layer_  = 0;
    int64_t n_expert_ = 0;
    std::vector<layer_experts> layers_;
    residency_tracker tracker_;
    std::vector<captured_layer> captured_;

    std::mutex pool_mu_;
    std::condition_variable pool_cv_;
    std::vector<std::thread> pool_;
    std::queue<job> queue_;
    bool stop_pool_ = true;
};

} // namespace

bool enabled() {
    return get_env_config().mode != mode_t::off;
}

bool prefetch_enabled() {
    return enabled() && get_env_config().prefetch;
}

bool force_mmap() {
    return enabled();
}

void begin_model_floor() {
    if (!enabled()) {
        return;
    }
    g_floor_pending.store(0, std::memory_order_relaxed);
}

void note_model_tensor_for_floor(const char * name, size_t n_bytes) {
    if (!enabled() || !name) {
        return;
    }
    if (!is_routed_expert_tensor(name)) {
        g_floor_pending.fetch_add(n_bytes, std::memory_order_relaxed);
    }
}

void commit_model_floor() {
    if (!enabled()) {
        return;
    }
    g_floor_bytes.store(g_floor_pending.load(std::memory_order_relaxed), std::memory_order_relaxed);
}

void register_layer(int il, int64_t n_expert, int n_expert_used_max, int n_layer_total,
                     ggml_tensor * up_exps, ggml_tensor * gate_exps,
                     ggml_tensor * down_exps, ggml_tensor * gate_up_exps) {
    if (!enabled()) {
        return;
    }
    ram_tier::instance().register_layer(il, n_expert, n_expert_used_max, n_layer_total,
                                         up_exps, gate_exps, down_exps, gate_up_exps);
}

void note_layer_build(int il, ggml_tensor * selected_experts, int n_expert_used) {
    if (!enabled()) {
        return;
    }
    ram_tier::instance().note_layer_build(il, selected_experts, n_expert_used);
}

void begin_build() {
    if (!enabled()) {
        return;
    }
    ram_tier::instance().begin_build();
}

void harvest() {
    if (!enabled()) {
        return;
    }
    ram_tier::instance().harvest();
}

void ensure_resident(const void * ptr, size_t len) {
    if (!enabled()) {
        return;
    }
    ram_tier::instance().ensure_resident_raw(ptr, len);
}

void shutdown() {
    if (!enabled()) {
        return;
    }
    ram_tier::instance().shutdown();
}

} // namespace aidev_ramtier
