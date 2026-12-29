// aidevgenengine: RAM tier for MoE experts (piece "ramtier", IDs C1 + C2). See aidev-ramtier.h
// for the design summary this implements.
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
//      llama_model::~llama_model() (src/llama-model.cpp) now calls aidev_ramtier::release_model(this),
//      which also joins the pool,
//      before its mmap-owning pimpl is torn down, draining any still-queued prefetch job to
//      completion (the mmap is still valid at that point) and joining both worker threads, so
//      none can run after the unmap. (a) alone cannot close the gap because by the time a new
//      model's tensors are registered, a prefetch job queued against the *old* model's freed
//      mmap could already have run; (b) is the actual safety fix, (a) keeps the accounting
//      correct across a swap that does go through a clean teardown.

#include "aidev-ramtier.h"
#include "aidev-ramtier-ledger.h"
#include "aidev-ramtier-policy.h"
#include "aidev-ramtier-request.h"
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
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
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

// The working-set maximum (Windows). Every SetProcessWorkingSetSize call with a maximum below the process's real
// working set throws all pages that are not locked out of memory (measured 26 December 2026: about 390,000 page
// faults a token and 4 times slower; 4,000 to 9,000 with the maximum above). Windows does not enforce the maximum,
// the call only uses it to trim: so it is kept at the total RAM or more and never lowered.
// AIDEV_WS_KEEP_MAX=0: the three calls as they were before.
constexpr bool WS_KEEP_MAX_DEFAULT = true;

// ---------------------------------------------------------------------------------------------
// env parsing (read once, cached, like the other AIDEV_* env flags)
// ---------------------------------------------------------------------------------------------

enum class mode_t { off, autosize, fixed_gib };

struct env_config {
    mode_t mode = mode_t::off;
    double fixed_gib = 0.0;
    bool   prefetch = false;
    // v1.2.4 (SSD side), see aidev-ramtier.h
    bool   keep_ids = false;
    bool   reuse    = false;
    bool   list     = false;
    bool   stats    = false;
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
            auto on = [](const char * name) {
                const char * v = getenv(name);
                return v != nullptr && atoi(v) != 0;
            };
            c.reuse    = c.prefetch && on("AIDEV_EXPERT_PREFETCH_REUSE");
            c.list     = on("AIDEV_EXPERT_PREFETCH_LIST");
            c.keep_ids = c.reuse || c.list || on("AIDEV_RAM_TIER_IDS"); // the other two need valid ids
            c.stats    = c.keep_ids || on("AIDEV_EXPERT_PREFETCH_STATS");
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
//
// Linux now prefers /proc/meminfo's MemAvailable (accounts for reclaimable page
// cache/buffers the kernel would hand back under pressure) over sysinfo()'s raw freeram, which
// is a more pessimistic number than MemAvailable would give on a box with warm page cache --
// i.e. the old reading could make auto mode evict experts sooner
// than the box's real headroom warrants. Falls back to sysinfo() (today's behaviour) if
// /proc/meminfo is unreadable or (pre-3.14 kernel) has no MemAvailable line.
size_t free_ram_bytes() {
#if defined(_WIN32)
    MEMORYSTATUSEX ms;
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        return (size_t) ms.ullAvailPhys;
    }
    return 0;
#elif defined(__linux__)
    FILE * mi = fopen("/proc/meminfo", "r");
    if (mi) {
        char line[256];
        while (fgets(line, sizeof(line), mi)) {
            unsigned long long kb = 0;
            if (sscanf(line, "MemAvailable: %llu kB", &kb) == 1) {
                fclose(mi);
                return (size_t) kb * 1024;
            }
        }
        fclose(mi);
    }
    struct sysinfo si;
    if (sysinfo(&si) == 0) {
        return (size_t) si.freeram * (size_t) si.mem_unit;
    }
    return 0;
#elif defined(_SC_AVPHYS_PAGES)
    const long pages = sysconf(_SC_AVPHYS_PAGES);
    const long page_size = sysconf(_SC_PAGESIZE);
    return pages > 0 && page_size > 0 ? (size_t) pages * (size_t) page_size : 0;
#else
    // aidevgen v1.2.7: a system without that number (macOS, iOS): 0 = not known, which every caller allows
    return 0;
#endif
}

// 0 means "unknown" (same fail-open contract as free_ram_bytes() above). New here because
// auto_budget_bytes()'s total_ram term needs this; nothing else in this file did before.
size_t total_ram_bytes() {
#if defined(_WIN32)
    MEMORYSTATUSEX ms;
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        return (size_t) ms.ullTotalPhys;
    }
    return 0;
#elif defined(__linux__)
    struct sysinfo si;
    if (sysinfo(&si) == 0) {
        // in a container sysinfo() shows the host's RAM
        return limited_total_ram((size_t) si.totalram * (size_t) si.mem_unit, "/sys/fs/cgroup");
    }
    return 0;
#else
    const long pages = sysconf(_SC_PHYS_PAGES);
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
// "auto" mode now also delegates to auto_budget_bytes() (the public, pure
// function below the anonymous namespace -- see its own header-comment for the formula and
// aidev-ramtier.h's AIDEV_RAM_TIER=auto comment), which folds in a total_ram-derived ceiling the
// old formula never had (min(total_ram - max(4 GiB, total_ram/5), ...)) and does its own floor
// subtraction/256-MiB clamp -- so this branch no longer calls subtract_model_floor() itself
// (fixed_gib mode below still does, unchanged).
size_t compute_budget_bytes() {
    const env_config & cfg = get_env_config();
    if (cfg.mode == mode_t::fixed_gib) {
        const double bytes = cfg.fixed_gib * (double) (1ull << 30);
        const size_t budget = bytes >= (double) SIZE_MAX ? SIZE_MAX : (size_t) bytes;
        return subtract_model_floor(budget);
    }
    const size_t total = total_ram_bytes();
    const size_t rss   = process_rss_bytes();
    const size_t avail = free_ram_bytes();
    const size_t ws_cap = llama_process_working_set_cap_bytes(); // 0 = no per-process cap (normal case)
    const size_t floor  = g_floor_bytes.load(std::memory_order_relaxed);
    return auto_budget_bytes(total, rss, avail, ws_cap, floor);
}

// ---------------------------------------------------------------------------------------------
// page-range primitives
// ---------------------------------------------------------------------------------------------

// v1.2.4: read-ahead counters, only logged with AIDEV_EXPERT_PREFETCH_STATS=1 or one of the switches that
// turn it on. A request is one layer asking for its missing experts (by a guess when the graph
// is built, by a guess when a kept graph is used again, or by the router's own choice); a call is one call
// to the system; pieces and bytes are those of the calls the system took.
enum ask_source { ASK_BUILD, ASK_REUSE, ASK_ROUTER, ASK_COUNT };

struct read_ahead_stats {
    std::atomic<uint64_t> steps{0}, reused{0}, ids{0}, bad_ids{0}, requests[ASK_COUNT]{}, calls{0}, refused{0}, not_asked{0},
            pieces{0}, bytes{0}, us{0};
    std::atomic<int> first_error{0};
};
read_ahead_stats g_stats;

void log_stats() {
    const read_ahead_stats & s = g_stats;
    LLAMA_LOG_WARN("aidev_ramtier: read-ahead totals: steps=%llu reused=%llu ids=%llu bad_ids=%llu requests_build=%llu requests_reuse=%llu "
            "requests_router=%llu calls=%llu refused=%llu first_error=%d not_asked=%llu pieces=%llu bytes=%llu call_ms=%.1f\n",
            (unsigned long long) s.steps, (unsigned long long) s.reused, (unsigned long long) s.ids, (unsigned long long) s.bad_ids,
            (unsigned long long) s.requests[ASK_BUILD], (unsigned long long) s.requests[ASK_REUSE],
            (unsigned long long) s.requests[ASK_ROUTER], (unsigned long long) s.calls, (unsigned long long) s.refused,
            s.first_error.load(), (unsigned long long) s.not_asked, (unsigned long long) s.pieces, (unsigned long long) s.bytes,
            (double) s.us / 1000.0);
}

// One call to the system. False if it was refused or not asked.
bool prefetch_ranges(const llama_memory_ranges & ranges, bool counted) {
    const int64_t t0  = ggml_time_us();
    const int     err = llama_prefetch(ranges, counted);
    g_stats.us += (uint64_t) (ggml_time_us() - t0);
    if (err < 0) {
        ++g_stats.not_asked;
        return false;
    }
    ++g_stats.calls;
    if (err > 0) {
        ++g_stats.refused;
        int none = 0;
        g_stats.first_error.compare_exchange_strong(none, err);
        return false;
    }
    g_stats.pieces += ranges.size();
    for (const auto & r : ranges) {
        g_stats.bytes += r.size;
    }
    return true;
}

void prefetch_range(const void * ptr, size_t len) {
    if (!ptr || !len) {
        return;
    }
    prefetch_ranges({ { ptr, len } }, /*counted=*/false);
}

size_t os_page_size() {
#if defined(_WIN32)
    static const size_t page = [] {
        SYSTEM_INFO info;
        GetSystemInfo(&info);
        return (size_t) info.dwPageSize;
    }();
#else
    static const size_t page = (size_t) sysconf(_SC_PAGESIZE);
#endif
    return page;
}

// release_range() itself is defined further down (after the lock_ops test seam / working-set
// growth-tracking state it now needs for the fix-round-1 symmetric shrink -- see that state
// block's own comment for why the ordering matters).

// ---------------------------------------------------------------------------------------------
// lock_ops test seam. lock_range_best_effort() itself (public, pure-ish, defined
// below the anonymous namespace) is the only caller of these three; production always resolves to
// the real Win32 call (or, on POSIX, a no-op since there is no paired lock step there), unless
// a test has injected a replacement via set_lock_ops_for_testing(). Each operation falls back
// independently, so a test only needs to override the field(s) it cares about.
// ---------------------------------------------------------------------------------------------

lock_ops   g_test_lock_ops{};
std::atomic<bool> g_using_test_lock_ops{false};

bool do_lock(void * ptr, size_t len) {
    if (g_using_test_lock_ops.load(std::memory_order_relaxed) && g_test_lock_ops.lock) {
        return g_test_lock_ops.lock(ptr, len);
    }
#if defined(_WIN32)
    return VirtualLock(ptr, len) != 0;
#else
    (void) ptr; (void) len; // POSIX release has no paired lock step (brief: MADV_DONTNEED only)
    return false;
#endif
}

bool do_get_working_set(size_t * min_bytes, size_t * max_bytes) {
    if (g_using_test_lock_ops.load(std::memory_order_relaxed) && g_test_lock_ops.get_working_set) {
        return g_test_lock_ops.get_working_set(min_bytes, max_bytes);
    }
#if defined(_WIN32)
    SIZE_T mn = 0, mx = 0;
    if (!GetProcessWorkingSetSize(GetCurrentProcess(), &mn, &mx)) {
        return false;
    }
    *min_bytes = (size_t) mn;
    *max_bytes = (size_t) mx;
    return true;
#else
    (void) min_bytes; (void) max_bytes;
    return false; // no equivalent concept to grow on POSIX -- see lock_range_best_effort()
#endif
}

bool do_set_working_set(size_t min_bytes, size_t max_bytes) {
    if (g_using_test_lock_ops.load(std::memory_order_relaxed) && g_test_lock_ops.set_working_set) {
        return g_test_lock_ops.set_working_set(min_bytes, max_bytes);
    }
#if defined(_WIN32)
    return SetProcessWorkingSetSize(GetCurrentProcess(), (SIZE_T) min_bytes, (SIZE_T) max_bytes) != 0;
#else
    (void) min_bytes; (void) max_bytes;
    return false;
#endif
}

size_t do_total_ram() {
    if (g_using_test_lock_ops.load(std::memory_order_relaxed) && g_test_lock_ops.total_ram) {
        return g_test_lock_ops.total_ram();
    }
    return total_ram_bytes(); // 0 = unknown
}

std::atomic<int> g_ws_keep_max_override{-1}; // -1 = as AIDEV_WS_KEEP_MAX says (test seam)

bool ws_keep_max() {
    const int override_value = g_ws_keep_max_override.load(std::memory_order_relaxed);
    if (override_value >= 0) {
        return override_value != 0;
    }
    static const bool from_env = [] {
        const char * v = getenv("AIDEV_WS_KEEP_MAX");
        if (v != nullptr && strcmp(v, "0") == 0) {
            return false;
        }
        if (v != nullptr && strcmp(v, "1") == 0) {
            return true;
        }
        return WS_KEEP_MAX_DEFAULT;
    }();
    return from_env;
}

// lock_range_best_effort()'s growth by increment. With ws_keep_max() the maximum is at least the total RAM; the
// two values as before when the total is unknown or not larger, and when Windows refuses the large maximum.
bool grow_working_set(size_t min_ws, size_t max_ws, size_t increment) {
    if (ws_keep_max()) {
        const size_t total = do_total_ram();
        if (total > max_ws + increment && do_set_working_set(min_ws + increment, total)) {
            return true;
        }
    }
    return do_set_working_set(min_ws + increment, max_ws + increment);
}

void log_pinning_limit_once() {
    static std::atomic<bool> logged{false}; // "once per process", not once per call/range
    if (!logged.exchange(true)) {
        LLAMA_LOG_WARN("aidev_ramtier: expert pinning limit reached, running unpinned\n");
    }
}

// ---------------------------------------------------------------------------------------------
// Fix round 1 (review): bounded, symmetric working-set growth. Before this, every first-try
// VirtualLock failure grew the process's working-set quota by len + 1 MiB and nothing ever
// shrank it back -- not release_range(), not eviction, not reset_for_new_model(), not
// shutdown() -- so a long-running low-RAM session's allowed working set drifted upward without
// bound as experts cycled in and out of residency. Fixed by tracking, process-wide:
//   g_ws_baseline_{min,max}  this process's working-set quota the first time any growth is
//                            attempted (captured once, never overwritten after).
//   g_ws_grown_bytes         total growth currently outstanding (not yet shrunk back).
//   g_ws_grown_ranges        exactly which tensor ranges are currently locked *because* of a
//                            growth, so release_range() below can shrink by the same len + 1 MiB
//                            for that specific range when it is released, and only that much.
// All four are guarded by g_ws_mu, a mutex private to this subsystem (never nested with
// ram_tier's own mu_ -- these functions never call back into ram_tier).
// Since v1.2.6 only the minimum goes back down (WS_KEEP_MAX_DEFAULT at the top of this file): the growth
// that is tracked, capped and undone is that of the minimum, the maximum stays where it is.
// ---------------------------------------------------------------------------------------------

std::mutex            g_ws_mu;
bool                  g_ws_baseline_captured = false;
size_t                g_ws_baseline_min = 0;
size_t                g_ws_baseline_max = 0;
size_t                g_ws_grown_bytes  = 0;
std::unordered_set<const void *> g_ws_grown_ranges;
std::atomic<size_t>   g_ws_growth_cap_override{SIZE_MAX}; // SIZE_MAX = "not overridden" (test seam)
// The model that owns the growth above (the last model whose load registered
// floor ranges for lock_floor_ranges()). Only that model's release_model() restores the baseline;
// nullptr = no owner recorded, so any model's teardown restores it (the pre-fix behaviour).
const void *          g_ws_owner = nullptr;

// How much *total* outstanding growth lock_range_best_effort() may have at once: floor bytes
// (this model's always-resident tensors) + the current expert-residency budget + 64 MiB slack,
// matching the rule "never grow beyond floor bytes + current expert budget + 64 MiB" --
// past that point a low-RAM box has no more real headroom to give the OS anyway, so
// refusing further growth (and leaving the expert hot-unlocked, same as any other lock failure)
// is strictly better than inflating the process's resident-set ceiling for no real benefit.
// g_ws_growth_cap_override lets a test pin this to a known value: the real inputs
// (g_floor_bytes, current_budget_bytes()) are gated behind AIDEV_RAM_TIER, which a test process
// can never turn on after the fact (env is read once and cached -- see get_env_config()), so
// there is no other way to drive this deterministically from tests/test-aidev-ramtier.cpp.
size_t ws_growth_cap_bytes() {
    const size_t override_cap = g_ws_growth_cap_override.load(std::memory_order_relaxed);
    if (override_cap != SIZE_MAX) {
        return override_cap;
    }
    const size_t floor  = g_floor_bytes.load(std::memory_order_relaxed);
    const size_t budget = current_budget_bytes(); // SIZE_MAX when disabled or unbounded
    constexpr size_t extra = 64ull << 20;
    if (budget == SIZE_MAX || floor > SIZE_MAX - budget) {
        return SIZE_MAX;
    }
    const size_t sum = floor + budget;
    if (sum > SIZE_MAX - extra) {
        return SIZE_MAX;
    }
    return sum + extra;
}

// Pure state reset (no OS call): shared by reset_ws_growth_state_for_testing() and
// restore_ws_baseline() below.
void clear_ws_growth_state() {
    std::lock_guard<std::mutex> lk(g_ws_mu);
    g_ws_baseline_captured = false;
    g_ws_baseline_min = 0;
    g_ws_baseline_max = 0;
    g_ws_grown_bytes  = 0;
    g_ws_grown_ranges.clear();
    g_ws_owner = nullptr;
}

// Called from ram_tier::shutdown() (process exit) and, through restore_ws_baseline_if_owner(),
// from release_model() (a model's teardown): best-effort restore of the real working-set quota to
// the pre-growth baseline, then clears this subsystem's bookkeeping, so neither model teardown nor
// process exit leaves the quota permanently inflated regardless of whether every individual range
// was cleanly released first. NOT called from reset_for_new_model() any more --
// that reset runs at the new model's first graph build, after the new model's floor lock has
// already grown the quota, so restoring there undid the new model's own growth.
void restore_ws_baseline() {
    bool captured = false;
    size_t base_min = 0, base_max = 0;
    {
        std::lock_guard<std::mutex> lk(g_ws_mu);
        captured = g_ws_baseline_captured;
        base_min = g_ws_baseline_min;
        base_max = g_ws_baseline_max;
    }
    if (captured) {
        if (!ws_keep_max()) {
            do_set_working_set(base_min, base_max); // best-effort; nothing more to do on failure
        } else {
            // the baseline maximum is far below the real working set: keep the current one, and make no
            // call at all when it cannot be read
            size_t min_ws = 0, max_ws = 0;
            if (do_get_working_set(&min_ws, &max_ws)) {
                do_set_working_set(base_min, max_ws);
            }
        }
    }
    clear_ws_growth_state();
}

// release_model()'s restore. Leaves the growth alone when another model owns it
// (e.g. llama-server's no_alloc memory-check probe being freed is never the owner: a no_alloc load
// has no tensor data, so it registers no floor ranges).
void restore_ws_baseline_if_owner(const void * model) {
    {
        std::lock_guard<std::mutex> lk(g_ws_mu);
        if (g_ws_owner != nullptr && g_ws_owner != model) {
            return;
        }
    }
    restore_ws_baseline();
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
    // Fix round 1 (review): symmetric shrink. If locking this exact range earlier needed a
    // working-set growth (lock_range_best_effort() below only inserts into g_ws_grown_ranges on
    // that path), undo exactly that growth now -- same len + 1 MiB, never below the captured
    // baseline -- so releasing an expert's pages actually gives the growth back instead of
    // leaving the process's working-set quota permanently inflated. A range this process never
    // had to grow for (the common case once the box has settled into a steady working set) is a
    // no-op past the set lookup: no OS call, nothing to shrink.
    bool was_grown = false;
    {
        std::lock_guard<std::mutex> lk(g_ws_mu);
        was_grown = g_ws_grown_ranges.erase(ptr) > 0;
    }
    if (!was_grown) {
        return;
    }
    size_t min_ws = 0, max_ws = 0;
    if (!do_get_working_set(&min_ws, &max_ws)) {
        return; // best-effort; leave the quota as-is rather than guess at it
    }
    size_t baseline_min = 0, baseline_max = 0;
    {
        std::lock_guard<std::mutex> lk(g_ws_mu);
        baseline_min = g_ws_baseline_min;
        baseline_max = g_ws_baseline_max;
    }
    const size_t increment = len + (1ull << 20); // same constant lock_range_best_effort() grew by
    const size_t new_min = min_ws >= baseline_min + increment ? min_ws - increment : baseline_min;
    size_t new_max = max_ws; // never lowered (ws_keep_max())
    if (!ws_keep_max()) {
        new_max = max_ws >= baseline_max + increment ? max_ws - increment : baseline_max;
    }
    if (do_set_working_set(new_min, new_max)) {
        std::lock_guard<std::mutex> lk(g_ws_mu);
        g_ws_grown_bytes -= std::min(g_ws_grown_bytes, increment);
    }
}

// register_floor_tensor_range()/lock_floor_ranges() (public, defined below): the list of
// always-read tensor ranges recorded since the last drain. Guarded by its own mutex, separate
// from ram_tier's mu_ -- this list has nothing to do with the expert-residency tracker and must
// stay lockable/drainable even on a build where AIDEV_RAM_TIER never reaches a single MoE layer
// (e.g. a non-MoE model) to avoid any possible nesting with ram_tier's own mutex.
std::mutex g_floor_ranges_mu;
std::vector<std::pair<const void *, size_t>> g_floor_ranges;

// ---------------------------------------------------------------------------------------------
// per-layer expert tensor ranges
// ---------------------------------------------------------------------------------------------

struct expert_range {
    void * base = nullptr;
    size_t stride = 0; // bytes per expert (tensor->nb[2])
    int64_t n = 0;     // experts in this tensor (tensor->ne[2])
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
        const bool per_ctx = get_env_config().keep_ids;
        if (per_ctx && build_ctx() == nullptr) {
            return; // a graph that is only measured (llama_context::graph_reserve), it never runs
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            (per_ctx ? ctx_captured_[build_ctx()] : captured_).push_back({ il, selected_experts, n_expert_used });
        }
        if (prefetch_enabled()) {
            plan_and_prefetch(il, ASK_BUILD);
        }
    }

    void begin_build(const void * ctx) {
        std::lock_guard<std::mutex> lk(mu_);
        captured_.clear();
        if (get_env_config().keep_ids) {
            build_ctx() = ctx;
            ctx_captured_[ctx].clear();
        }
    }

    void end_build() {
        build_ctx() = nullptr;
    }

    // A kept graph is about to run again: read ahead for its layers, as note_layer_build() does for a new one.
    void note_reuse(const void * ctx) {
        ++g_stats.reused;
        if (!get_env_config().reuse) {
            return;
        }
        std::vector<captured_layer> batch;
        {
            std::lock_guard<std::mutex> lk(mu_);
            batch = ctx_captured_[ctx];
        }
        for (const auto & c : batch) {
            plan_and_prefetch(c.il, ASK_REUSE);
        }
    }

    void harvest(const void * ctx) {
        if (get_env_config().stats) {
            const uint64_t n = ++g_stats.steps;
            if ((n & (n - 1)) == 0 || n % 256 == 0) {
                log_stats(); // a server is often stopped without a clean exit, so not only at the end
            }
        }
        std::vector<captured_layer> batch;
        bool have_prefetch_locks = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            batch = get_env_config().keep_ids ? ctx_captured_[ctx] : captured_;
            have_prefetch_locks = tracker_.has_pending_locks();
        }
        if (batch.empty() && !have_prefetch_locks) {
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
        // *what* tracker_ decided; the one feedback path is lock_newly_promoted() reporting each
        // lock's outcome back through note_lock_result() (it re-takes mu_ briefly for that).
        std::vector<std::tuple<int, layer_experts, int>> to_lock; // (il, tensor-range snapshot, e)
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
                    if (get_env_config().stats) {
                        g_stats.ids += (uint64_t) k;
                        g_stats.bad_ids += (uint64_t) std::count_if(ids, ids + k,
                                [this](int e) { return e < 0 || (int64_t) e >= n_expert_; });
                    }
                    const std::vector<int> promoted = tracker_.touch(c.il, ids, k);
                    for (int e : promoted) {
                        to_lock.emplace_back(c.il, layers_[c.il], e);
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
            // Experts the prefetch workers brought in since the last harvest
            // (mark_prefetched() counted them and queued them, but made no lock attempt: the
            // workers never lock). Lock them here, in this one thread, through the same
            // lock_newly_promoted() pass as demand promotions, so a correctly predicted expert is
            // pinned like any other. Drained after the eviction above, so an expert that was just
            // evicted is dropped (take_pending_locks() keeps only keys still hot).
            for (const expert_key & k : tracker_.take_pending_locks()) {
                if (k.il < 0 || (size_t) k.il >= layers_.size()) {
                    continue;
                }
                to_lock.emplace_back(k.il, layers_[k.il], k.e);
            }
        }
        // Unlocked from here: the snapshots above are local copies, so no access to
        // layers_ below -- safe to run with mu_ released. lock_newly_promoted() re-takes mu_
        // itself, briefly, only to report each lock's outcome back into tracker_ (see its own
        // comment) -- see this piece's commit message for the full "run OS syscalls unlocked"
        // report.
        for (const auto & p : to_lock) {
            lock_newly_promoted(std::get<0>(p), std::get<1>(p), std::get<2>(p));
        }
        for (const auto & r : to_release) {
            release_tensor_ranges(r.first, r.second);
        }
    }

    void ensure_resident_raw(const void * ptr, size_t len) {
        prefetch_range(ptr, len);
    }

    // Stops the prefetch pool: drains the queue to completion and joins both workers.
    void stop_pool() {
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

    // Process exit (this singleton's destructor, and the public shutdown()): stop the pool, then
    // restore the Windows working-set quota to its pre-growth baseline unconditionally.
    void shutdown() {
        stop_pool();
        restore_ws_baseline();
    }

    // A model's teardown: stop the pool (a queued job may still point into this
    // model's mmap), then restore the baseline only if this model owns the growth.
    void release_model(const void * model) {
        stop_pool();
        if (get_env_config().stats && g_stats.steps > 0) {
            log_stats();
        }
        restore_ws_baseline_if_owner(model);
    }

    // What a prefetch worker does once its reads for (il, e) are issued: mark the expert
    // resident. The tracker counts it and queues it for harvest()'s lock pass;
    // no lock is attempted here, so the prefetch threads never lock.
    void on_prefetch_done(int il, int e) {
        std::lock_guard<std::mutex> lk(mu_);
        tracker_.mark_prefetched(il, e);
    }

    // Layer il's router has named its experts and the expert matmuls have not started: ask for those that are
    // not in RAM. Runs in a compute thread. `down` is the graph's own tensor: if the tracked layer is another
    // model's (two models loaded), nothing is asked for.
    void request_routed(int il, const ggml_tensor * ids, const ggml_tensor * down) {
        std::vector<int>          experts = distinct_experts((const int32_t *) ids->data, (size_t) ggml_nelements(ids), down->ne[2]);
        std::vector<piece_source> sources;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (il < 0 || (size_t) il >= layers_.size() || !layers_[il].registered || layers_[il].down.base != down->data) {
                return;
            }
            experts.erase(std::remove_if(experts.begin(), experts.end(), [&](int e) { return tracker_.is_hot(il, e); }),
                    experts.end());
            sources = layer_sources(layers_[il]);
        }
        ask(sources, experts, MAX_REQUEST_PIECES, ASK_ROUTER);
    }

private:
    struct job {
        int il;
        std::vector<int> e; // one expert, or with AIDEV_EXPERT_PREFETCH_LIST all of the layer's
        ask_source from;
    };

    // The context whose graph this thread is building, only used with AIDEV_RAM_TIER_IDS.
    static const void * & build_ctx() {
        static thread_local const void * ctx = nullptr;
        return ctx;
    }

    static std::vector<piece_source> layer_sources(const layer_experts & l) {
        std::vector<piece_source> out;
        for (const expert_range & r : { l.gate_up, l.gate, l.up, l.down }) {
            out.push_back({ (uintptr_t) r.base, r.stride, r.n });
        }
        return out;
    }

    // One layer's request, in calls of at most max_pieces pieces. True if the system took all of them.
    static bool ask(const std::vector<piece_source> & sources, const std::vector<int> & experts, size_t max_pieces, ask_source from) {
        const std::vector<piece_request> calls = group_requests(sources, experts, os_page_size(), max_pieces);
        if (calls.empty()) {
            return false;
        }
        ++g_stats.requests[from];
        bool ok = true;
        for (const piece_request & c : calls) {
            llama_memory_ranges ranges;
            ranges.reserve(c.size());
            for (const piece_range & p : c) {
                ranges.push_back({ (const void *) p.addr, p.size });
            }
            ok = prefetch_ranges(ranges, /*counted=*/true) && ok;
        }
        return ok;
    }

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
#if !defined(_WIN32)
        // v1.2.4: release_range()'s MADV_DONTNEED keeps the bytes of a file mapping, but zeroes allocated memory.
        // Weights are in a plain CPU buffer when --mtp-override moved them out of the mapping (see
        // llama_model::move_out_of_mappings()): leave those alone, a null range is skipped everywhere.
        if (t && t->buffer && ggml_backend_buffer_get_type(t->buffer) == ggml_backend_cpu_buffer_type()) {
            return r;
        }
#endif
        if (t) {
            r.base   = t->data;
            r.stride = (size_t) t->nb[2];
            r.n      = t->ne[2];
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
        // note_model_tensor_for_floor()/commit_model_floor() (see aidev-ramtier.h). For a given
        // model that call completes before its own graph builds reach register_layer() -> here.
        // Note that llama-server's startup memory check builds a graph for a no_alloc probe of
        // the model first (null tensor data), so this can run once for the probe; the real
        // model's first graph build then sees new tensor pointers and goes through
        // reset_for_new_model() and here again.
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
                    "cap is %.2f GiB; budget is the tightest of that, total RAM minus the reserve "
                    "and the free-RAM reading, minus the always-read floor)\n",
                    (double) budget / (double) (1ull << 30), (double) ws_cap / (double) (1ull << 30));
        } else {
            LLAMA_LOG_WARN("aidev_ramtier: expert-residency budget = %.2f GiB (no process working-set "
                    "cap detected; budget is the tighter of total RAM minus the reserve and the "
                    "free-RAM reading, or the fixed GiB, minus the always-read floor)\n",
                    (double) budget / (double) (1ull << 30));
        }
        start_pool();
    }

    // Review-fix: a different model's tensors landed on an already-registered layer. Join the
    // prefetch pool (draining any job still queued against the *old* tensors) before dropping
    // every tracked pointer and resetting the tracker, so the next ensure_capacity() call starts
    // completely clean for the new model. Must be called with mu_ NOT held (see register_layer).
    //
    // This deliberately does NOT restore the working-set baseline. It runs at
    // the new model's first graph build, after that model's floor lock (end of load_tensors())
    // has already grown the quota; restoring here undid the new model's own growth while its
    // floor stayed locked (seen with llama-server's no_alloc memory-check probe, whose null
    // tensor pointers always differ from the real model's). An old model that was destroyed has
    // already restored its own growth in release_model(); one that is still alive keeps its
    // locks, so its growth must stay too.
    void reset_for_new_model() {
        stop_pool(); // drains the queue to completion, joins both workers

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
    //
    // touch() (aidev-ramtier-residency.h) -- or, for a prefetched expert drained
    // from take_pending_locks(), mark_prefetched() -- already counted this expert's bytes into
    // resident_bytes_ optimistically -- the common case is that every lock below succeeds, so
    // nothing more is needed. If any of them fails (lock_range_best_effort() now reports success/
    // failure instead of firing and forgetting), report that back into tracker_ via
    // note_lock_result(): the expert stays hot (future touches do not keep retrying a doomed
    // VirtualLock), but its bytes are rolled back out of resident_bytes_ -- "hot-unlocked", never
    // counted toward the locked-bytes budget. A range that is not registered for this
    // layer/layout (null base pointer, e.g. a model that does not use the merged gate_up layout)
    // is skipped, not counted as a failure.
    void lock_newly_promoted(int il, const layer_experts & l, int e) {
        bool any = false;
        bool ok  = true;
        auto try_range = [&](const expert_range & r) {
            void * p = expert_ptr(r, e);
            if (!p || !r.stride) {
                return; // this layout is not used for this layer/model -- nothing to lock
            }
            any = true;
            ok  = lock_range_best_effort(p, r.stride) && ok;
        };
        try_range(l.up);
        try_range(l.gate);
        try_range(l.down);
        try_range(l.gate_up);
        if (!any) {
            return;
        }
        std::lock_guard<std::mutex> lk(mu_);
        tracker_.note_lock_result(il, e, ok);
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
    void plan_and_prefetch(int il, ask_source from) {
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
            enqueue_prefetch(il, out, n, from);
        }
    }

    void enqueue_prefetch(int il, const int * eids, int n, ask_source from) {
        std::lock_guard<std::mutex> lk(pool_mu_);
        if (pool_.empty() || stop_pool_) {
            return;
        }
        if (get_env_config().list) {
            queue_.push({ il, std::vector<int>(eids, eids + n), from });
        } else {
            for (int i = 0; i < n; ++i) {
                queue_.push({ il, { eids[i] }, from });
            }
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
            job j{ -1, {}, ASK_BUILD };
            {
                std::unique_lock<std::mutex> lk(pool_mu_);
                pool_cv_.wait(lk, [this] { return stop_pool_ || !queue_.empty(); });
                if (stop_pool_ && queue_.empty()) {
                    return;
                }
                if (queue_.empty()) {
                    continue;
                }
                j = std::move(queue_.front());
                queue_.pop();
            }
            if (get_env_config().keep_ids) {
                std::vector<piece_source> sources;
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    if (j.il < 0 || (size_t) j.il >= layers_.size()) {
                        continue;
                    }
                    sources = layer_sources(layers_[j.il]);
                }
                // an expert whose request was refused is not in RAM, so it is not marked
                if (ask(sources, j.e, get_env_config().list ? MAX_REQUEST_PIECES : 1, j.from)) {
                    for (int e : j.e) {
                        on_prefetch_done(j.il, e);
                    }
                }
                continue;
            }
            const int e = j.e[0];
            ++g_stats.requests[j.from];
            expert_range up, gate, down, gate_up;
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (j.il < 0 || (size_t) j.il >= layers_.size()) {
                    continue;
                }
                const layer_experts & l = layers_[j.il];
                up = l.up; gate = l.gate; down = l.down; gate_up = l.gate_up;
            }
            prefetch_range(expert_ptr(up, e), up.stride);
            prefetch_range(expert_ptr(gate, e), gate.stride);
            prefetch_range(expert_ptr(down, e), down.stride);
            prefetch_range(expert_ptr(gate_up, e), gate_up.stride);
            on_prefetch_done(j.il, e);
        }
    }

    std::mutex mu_;
    int     n_layer_  = 0;
    int64_t n_expert_ = 0;
    std::vector<layer_experts> layers_;
    residency_tracker tracker_;
    std::vector<captured_layer> captured_;
    std::unordered_map<const void *, std::vector<captured_layer>> ctx_captured_; // instead of captured_ with AIDEV_RAM_TIER_IDS

    std::mutex pool_mu_;
    std::condition_variable pool_cv_;
    std::vector<std::thread> pool_;
    std::queue<job> queue_;
    bool stop_pool_ = true;
};

// The graph node of AIDEV_EXPERT_PREFETCH_LIST: src[0] = the layer's router ids, src[1] = its down_exps,
// userdata = the layer. Reads the ids, writes nothing that is used.
void request_routed_op(ggml_tensor * dst, int ith, int /*nth*/, void * userdata) {
    if (ith == 0) {
        *(int32_t *) dst->data = 0;
        ram_tier::instance().request_routed((int) (intptr_t) userdata, dst->src[0], dst->src[1]);
    }
}

ggml_tensor * add_id_nodes(ggml_context * ctx, ggml_cgraph * gf, int il, ggml_tensor * selected_experts, ggml_tensor * down_exps,
        bool list) {
    ggml_tensor * ids = ggml_cont(ctx, selected_experts);
    ggml_format_name(ids, "ffn_moe_topk_kept-%d", il);
    ggml_set_output(ids); // the allocator never gives this memory to a later node
    ggml_build_forward_expand(gf, ids);
    if (list && down_exps && down_exps->buffer && ggml_backend_buffer_is_host(down_exps->buffer)) {
        ggml_tensor * args[] = { ids, down_exps };
        ggml_tensor * req = ggml_custom_4d(ctx, GGML_TYPE_I32, 1, 1, 1, 1, args, 2, request_routed_op, 1, (void *) (intptr_t) il);
        ggml_format_name(req, "ffn_moe_read_ahead-%d", il);
        ggml_build_forward_expand(gf, req);
    }
    return ids;
}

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

int extra_nodes_per_layer() {
    return (get_env_config().keep_ids ? 1 : 0) + (get_env_config().list ? 1 : 0);
}

ggml_tensor * keep_ids(ggml_context * ctx, ggml_cgraph * gf, int il, ggml_tensor * selected_experts, ggml_tensor * down_exps,
        bool experts_on_cpu) {
    if (!get_env_config().keep_ids) {
        return selected_experts;
    }
    return add_id_nodes(ctx, gf, il, selected_experts, down_exps, get_env_config().list && experts_on_cpu);
}

void begin_model_floor() {
    if (!enabled()) {
        return;
    }
    g_floor_pending.store(0, std::memory_order_relaxed);
    // Also drop any floor tensor ranges a previous model load registered but never
    // got to lock_floor_ranges() for (e.g. a load that failed partway through) -- those pointers
    // are into that model's mmap/buffers, which this new load does not own.
    std::lock_guard<std::mutex> lk(g_floor_ranges_mu);
    g_floor_ranges.clear();
}

// The floor-vs-routed-expert classification this used to do inline now lives in
// floor_counts_tensor() (public, pure, testable) below the anonymous namespace; the call site
// (llama-model.cpp's floor loop) checks that before ever calling this, so this just adds -- it no
// longer needs its own copy of the classification rule.
void note_model_tensor_for_floor(const char * name, size_t n_bytes) {
    if (!enabled() || !name) {
        return;
    }
    g_floor_pending.fetch_add(n_bytes, std::memory_order_relaxed);
}

void commit_model_floor() {
    if (!enabled()) {
        return;
    }
    g_floor_bytes.store(g_floor_pending.load(std::memory_order_relaxed), std::memory_order_relaxed);
}

// --- RAM-tier fixes -----------------------------------------------------------------------------

bool floor_counts_tensor(const char * name, bool token_embd_is_lookup_only) {
    if (!name) {
        return false;
    }
    if (is_routed_expert_tensor(name)) {
        return false; // register_layer() tracks these under the expert budget, not the floor
    }
    // Row-lookup tables (ggml_get_rows indexed by token id) are never floor,
    // whatever the lazy mode -- each token reads only a few rows. See aidev-ramtier.h.
    if (name_ends_with(name, "per_layer_token_embd.weight")) {
        return false;
    }
    if (token_embd_is_lookup_only && strcmp(name, "token_embd.weight") == 0) {
        return false;
    }
    return true;
}

// The auto budget's pre-floor term, min(total_ram - max(4 GiB, total_ram/5), rss + avail*0.88,
// ws_cap), skipping any term whose input is 0 (unknown). have_term is false when all three are
// unknown. Shared by auto_budget_bytes() and floor_lock_limit_bytes().
static double pre_floor_budget(size_t total_ram, size_t rss, size_t avail, size_t ws_cap, bool & have_term) {
    have_term = false;
    double budget_d  = 0.0;
    const double GiB = (double) (1ull << 30);

    if (total_ram != 0) {
        const double term = (double) total_ram - std::max(4.0 * GiB, (double) total_ram / 5.0);
        budget_d  = term;
        have_term = true;
    }
    if (avail != 0) {
        const double term = (double) rss + (double) avail * 0.88;
        budget_d  = have_term ? std::min(budget_d, term) : term;
        have_term = true;
    }
    if (ws_cap != 0) {
        const double term = (double) ws_cap;
        budget_d  = have_term ? std::min(budget_d, term) : term;
        have_term = true;
    }
    return budget_d;
}

size_t floor_lock_limit_bytes(size_t total_ram, size_t rss, size_t avail, size_t ws_cap) {
    bool have_term = false;
    const double pre = pre_floor_budget(total_ram, rss, avail, ws_cap, have_term);
    const double min_expert = (double) MIN_EXPERT_BUDGET_BYTES;
    if (!have_term || pre <= min_expert) {
        return 0; // nothing known, or no room beyond the expert minimum: lock nothing
    }
    const double limit = pre - min_expert;
    return limit >= (double) SIZE_MAX ? SIZE_MAX : (size_t) limit;
}

size_t current_floor_lock_limit_bytes() {
    if (!enabled()) {
        return 0;
    }
    size_t limit = floor_lock_limit_bytes(total_ram_bytes(), process_rss_bytes(), free_ram_bytes(),
                                          llama_process_working_set_cap_bytes());
    const env_config & cfg = get_env_config();
    if (cfg.mode == mode_t::fixed_gib) {
        const double bytes = cfg.fixed_gib * (double) (1ull << 30);
        const size_t fixed = bytes >= (double) SIZE_MAX ? SIZE_MAX : (size_t) bytes;
        const size_t fixed_limit = fixed > MIN_EXPERT_BUDGET_BYTES ? fixed - MIN_EXPERT_BUDGET_BYTES : 0;
        limit = std::min(limit, fixed_limit);
    }
    return limit;
}

size_t auto_budget_bytes(size_t total_ram, size_t rss, size_t avail, size_t ws_cap, size_t floor) {
    bool   have_term = false;
    double budget_d  = pre_floor_budget(total_ram, rss, avail, ws_cap, have_term);
    if (!have_term) {
        return SIZE_MAX; // total_ram, avail and ws_cap all unknown: fail open, same as before
    }
    if (budget_d < 0.0) {
        budget_d = 0.0;
    }
    const size_t budget = budget_d >= (double) SIZE_MAX ? SIZE_MAX : (size_t) budget_d;
    // Same "never below 256 MiB left for experts" clamp as subtract_model_floor() (fixed_gib
    // mode) -- see MIN_EXPERT_BUDGET_BYTES's own comment above.
    return budget > floor + MIN_EXPERT_BUDGET_BYTES ? budget - floor : MIN_EXPERT_BUDGET_BYTES;
}

size_t limited_total_ram(size_t host_total, const std::string & cgroup_dir) {
    for (const char * name : { "/memory.max", "/memory/memory.limit_in_bytes" }) {
        if (FILE * f = fopen((cgroup_dir + name).c_str(), "r")) {
            unsigned long long limit  = 0;
            const bool         number = fscanf(f, "%llu", &limit) == 1;
            fclose(f);
            // "max" is not a number; version 1 writes a huge one for no limit
            return number && limit > 0 && limit < host_total ? (size_t) limit : host_total;
        }
    }
    return host_total;
}

bool should_prefetch_whole_file(size_t model_bytes, size_t budget_bytes) {
    return budget_bytes == SIZE_MAX || model_bytes <= budget_bytes;
}

void set_lock_ops_for_testing(const lock_ops & ops) {
    g_test_lock_ops      = ops;
    g_using_test_lock_ops.store(ops.lock != nullptr || ops.get_working_set != nullptr ||
                                 ops.set_working_set != nullptr || ops.total_ram != nullptr,
                                 std::memory_order_relaxed);
}

void set_ws_keep_max_for_testing(int keep) {
    g_ws_keep_max_override.store(keep, std::memory_order_relaxed);
}

bool lock_range_best_effort(const void * ptr, size_t len) {
    if (!ptr || !len) {
        return false;
    }
    void * p = const_cast<void *>(ptr);
    for (int tries = 1; ; ++tries) {
        if (do_lock(p, len)) {
            if (tries > 1) {
                // Fix round 1: this lock only succeeded after growing the working-set quota --
                // remember so release_range() can shrink symmetrically once this range is
                // released (see that function's own comment).
                std::lock_guard<std::mutex> lk(g_ws_mu);
                g_ws_grown_ranges.insert(ptr);
            }
            return true;
        }
        if (tries >= 2) {
            log_pinning_limit_once();
            return false;
        }
        // First failure: mirror --mlock's grow-working-set-and-retry (src/llama-mmap.cpp's
        // llama_mlock::impl::raw_lock, lines ~1038-1062) and retry exactly once -- but, fix
        // round 1 (review), bounded: never grow the process's *total outstanding* working-set
        // growth past ws_growth_cap_bytes() (floor bytes + the current expert budget + 64 MiB),
        // so a long low-RAM session's allowed working set cannot drift upward without bound as
        // experts cycle in and out of residency. Hitting the cap is treated exactly like any
        // other lock failure: the expert stays hot-unlocked, nothing more happens here.
        size_t min_ws = 0, max_ws = 0;
        if (!do_get_working_set(&min_ws, &max_ws)) {
            log_pinning_limit_once();
            return false;
        }
        {
            std::lock_guard<std::mutex> lk(g_ws_mu);
            if (!g_ws_baseline_captured) {
                g_ws_baseline_min = min_ws;
                g_ws_baseline_max = max_ws;
                g_ws_baseline_captured = true;
            }
        }
        const size_t increment = len + (1ull << 20); // + 1 MiB, same constant as raw_lock()
        {
            std::lock_guard<std::mutex> lk(g_ws_mu);
            const size_t cap = ws_growth_cap_bytes();
            if (cap != SIZE_MAX && (g_ws_grown_bytes > cap || increment > cap - g_ws_grown_bytes)) {
                log_pinning_limit_once();
                return false;
            }
        }
        if (!grow_working_set(min_ws, max_ws, increment)) {
            log_pinning_limit_once();
            return false;
        }
        {
            std::lock_guard<std::mutex> lk(g_ws_mu);
            g_ws_grown_bytes += increment;
        }
    }
}

void set_ws_growth_cap_for_testing(size_t cap_bytes) {
    g_ws_growth_cap_override.store(cap_bytes, std::memory_order_relaxed);
}

void reset_ws_growth_state_for_testing() {
    clear_ws_growth_state();
}

void release_range_for_testing(const void * ptr, size_t len) {
    release_range(ptr, len);
}

void register_floor_tensor_range(const void * ptr, size_t n_bytes) {
    if (!ptr || !n_bytes) {
        return;
    }
    std::lock_guard<std::mutex> lk(g_floor_ranges_mu);
    g_floor_ranges.emplace_back(ptr, n_bytes);
}

size_t lock_floor_ranges(size_t limit_bytes, const void * owner) {
    std::vector<std::pair<const void *, size_t>> ranges;
    {
        std::lock_guard<std::mutex> lk(g_floor_ranges_mu);
        ranges.swap(g_floor_ranges);
    }
    if (!ranges.empty() && owner != nullptr) {
        // This model now owns the working-set growth (see release_model()).
        std::lock_guard<std::mutex> lk(g_ws_mu);
        g_ws_owner = owner;
    }
    size_t locked = 0;
    for (const auto & r : ranges) {
        // Never lock more than limit_bytes in total. locked <= limit_bytes
        // always holds here, so the subtraction cannot wrap.
        if (r.second > limit_bytes - locked) {
            continue; // would cross the limit: skip it, a later (smaller) range may still fit
        }
        if (lock_range_best_effort(r.first, r.second)) {
            locked += r.second;
        }
    }
    return locked;
}

size_t current_budget_bytes() {
    if (!enabled()) {
        return SIZE_MAX;
    }
    return compute_budget_bytes();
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

void begin_build(const void * ctx) {
    if (!enabled()) {
        return;
    }
    ram_tier::instance().begin_build(ctx);
}

void end_build() {
    if (!get_env_config().keep_ids) {
        return;
    }
    ram_tier::instance().end_build();
}

void note_reuse(const void * ctx) {
    if (!get_env_config().stats) {
        return;
    }
    ram_tier::instance().note_reuse(ctx);
}

void harvest(const void * ctx) {
    if (!enabled()) {
        return;
    }
    ram_tier::instance().harvest(ctx);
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

void release_model(const void * model) {
    if (!enabled()) {
        return;
    }
    ram_tier::instance().release_model(model);
}

void register_layer_for_testing(int il, int64_t n_expert, int n_expert_used_max, int n_layer_total,
                                ggml_tensor * up_exps, ggml_tensor * gate_exps,
                                ggml_tensor * down_exps, ggml_tensor * gate_up_exps) {
    ram_tier::instance().register_layer(il, n_expert, n_expert_used_max, n_layer_total,
                                         up_exps, gate_exps, down_exps, gate_up_exps);
}

void release_model_for_testing(const void * model) {
    ram_tier::instance().release_model(model);
}

void prefetch_done_for_testing(int il, int e) {
    ram_tier::instance().on_prefetch_done(il, e);
}

void harvest_for_testing() {
    ram_tier::instance().harvest(nullptr);
}

ggml_tensor * keep_ids_for_testing(ggml_context * ctx, ggml_cgraph * gf, int il, ggml_tensor * selected_experts,
                                   ggml_tensor * down_exps) {
    return add_id_nodes(ctx, gf, il, selected_experts, down_exps, /*list=*/true);
}

void read_ahead_counts_for_testing(uint64_t * requests, uint64_t * calls, uint64_t * refused) {
    *requests = g_stats.requests[ASK_ROUTER];
    *calls    = g_stats.calls;
    *refused  = g_stats.refused;
}

} // namespace aidev_ramtier
