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

#include "aidev-ramtier.h"
#include "aidev-ramtier-ledger.h"
#include "aidev-ramtier-policy.h"

#include "llama-mmap.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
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

// Recomputed once per process (not per token): RAM tiering targets the steady-state working
// set, not a number that should jitter as the OS reclaims/returns pages mid-conversation.
size_t compute_budget_bytes() {
    const env_config & cfg = get_env_config();
    if (cfg.mode == mode_t::fixed_gib) {
        const double bytes = cfg.fixed_gib * (double) (1ull << 30);
        return bytes >= (double) SIZE_MAX ? SIZE_MAX : (size_t) bytes;
    }
    const size_t rss = process_rss_bytes();
    const size_t free_ram = free_ram_bytes();
    if (free_ram == 0) {
        return SIZE_MAX; // unknown: fail open to today's unmanaged-mmap behaviour
    }
    const double budget = (double) rss + (double) free_ram * 0.88;
    return budget >= (double) SIZE_MAX ? SIZE_MAX : (size_t) budget;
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
// RamTier: ties the ported LFRU policy + expert ledger to real tensors and real pages.
// ---------------------------------------------------------------------------------------------

class ram_tier {
public:
    static ram_tier & instance() {
        static ram_tier rt;
        return rt;
    }

    void register_layer(int il, int64_t n_expert, int n_expert_used_max, int n_layer_total,
                         ggml_tensor * up, ggml_tensor * gate, ggml_tensor * down, ggml_tensor * gate_up) {
        std::lock_guard<std::mutex> lk(mu_);
        ensure_capacity(n_layer_total, n_expert, n_expert_used_max);
        if (il < 0 || (size_t) il >= layers_.size()) {
            return;
        }
        if (n_expert > n_expert_) {
            n_expert = n_expert_; // defensive clamp; Qwen4 is uniformly 256 experts/layer
        }
        layer_experts & l = layers_[il];
        l.n_expert = n_expert;
        l.up      = tensor_range(up);
        l.gate    = tensor_range(gate);
        l.down    = tensor_range(down);
        l.gate_up = tensor_range(gate_up);
        l.registered = true;
        layer_bytes_per_expert_[il] = l.up.stride + l.gate.stride + l.down.stride + l.gate_up.stride;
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
        std::lock_guard<std::mutex> lk(mu_);
        if (budget_bytes_ == 0) {
            budget_bytes_ = compute_budget_bytes();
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
                touch(c.il, ids, k);
                if (t == n_tokens - 1) {
                    el_resolve(&ledger_, c.il, ids, k);
                }
            }
        }
        evict_if_over_budget();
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
        if (ledger_.on) {
            el_free(&ledger_);
        }
        aidev_qcp_free(&policy_);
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

    // First call wins: the model's shape (layers, experts/layer, max top-k) never changes while
    // a context runs. n_expert_used_max sizes the ledger's "last" table (el_init's topk).
    void ensure_capacity(int n_layer_total, int64_t n_expert, int n_expert_used_max) {
        if (n_layer_ > 0) {
            return;
        }
        if (n_layer_total < 1) n_layer_total = 1;
        if (n_expert < 1) n_expert = 1;
        if (n_expert_used_max < 1) n_expert_used_max = 1;

        n_layer_  = n_layer_total;
        n_expert_ = n_expert;

        layers_.assign(n_layer_, layer_experts{});
        layer_bytes_per_expert_.assign((size_t) n_layer_, 0);

        const size_t n_keys = (size_t) n_layer_ * (size_t) n_expert_;
        hot_.assign(n_keys, 1); // assume resident until proven otherwise (today's plain-mmap state)
        last_used_.assign(n_keys, 0);

        aidev_qcp_init(&policy_, n_keys, /*age_interval=*/64);
        el_init(&ledger_, n_layer_, n_expert_used_max, /*window=*/64, /*floor=*/0.15f);

        budget_bytes_ = compute_budget_bytes();
        start_pool();
    }

    size_t key(int il, int e) const {
        return (size_t) il * (size_t) n_expert_ + (size_t) e;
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

    void touch(int il, const int * ids, int k) {
        for (int i = 0; i < k; ++i) {
            const int e = ids[i];
            if (e < 0 || e >= layers_[il].n_expert) {
                continue;
            }
            const size_t ky = key(il, e);
            aidev_qcp_touch(&policy_, ky, 1);
            ++clock_;
            last_used_[ky] = clock_;
            if (!hot_[ky]) {
                promote(il, e);
            }
        }
    }

    static void * expert_ptr(const expert_range & r, int e) {
        return r.base ? (void *) ((uint8_t *) r.base + (size_t) e * r.stride) : nullptr;
    }

    void promote(int il, int e) {
        hot_[key(il, e)] = 1;
        const layer_experts & l = layers_[il];
        resident_bytes_ += layer_bytes_per_expert_[il];
        lock_range_best_effort(expert_ptr(l.up, e), l.up.stride);
        lock_range_best_effort(expert_ptr(l.gate, e), l.gate.stride);
        lock_range_best_effort(expert_ptr(l.down, e), l.down.stride);
        lock_range_best_effort(expert_ptr(l.gate_up, e), l.gate_up.stride);
    }

    void demote(int il, int e) {
        hot_[key(il, e)] = 0;
        const layer_experts & l = layers_[il];
        resident_bytes_ -= std::min(resident_bytes_, layer_bytes_per_expert_[il]);
        release_range(expert_ptr(l.up, e), l.up.stride);
        release_range(expert_ptr(l.gate, e), l.gate.stride);
        release_range(expert_ptr(l.down, e), l.down.stride);
        release_range(expert_ptr(l.gate_up, e), l.gate_up.stride);
    }

    // LFRU + hysteresis eviction (qcp_score/qcp_admit), like colibri's qll_victim_locked /
    // qgc_retained_slot: repeatedly evict the globally coldest hot key not touched this
    // harvest, until back under budget or nothing eligible remains. mu_ is held by the caller.
    void evict_if_over_budget() {
        if (budget_bytes_ == SIZE_MAX) {
            return;
        }
        int guard = 0;
        while (resident_bytes_ > budget_bytes_ && guard++ < (1 << 16)) {
            int victim_il = -1, victim_e = -1;
            uint32_t victim_score = 0;
            uint64_t victim_used = 0;
            bool have = false;
            for (int il = 0; il < n_layer_; ++il) {
                if (!layers_[il].registered) {
                    continue;
                }
                for (int64_t e = 0; e < layers_[il].n_expert; ++e) {
                    const size_t ky = key(il, (int) e);
                    if (!hot_[ky] || last_used_[ky] == clock_) {
                        continue; // not resident, or just used this harvest: never the victim
                    }
                    const uint32_t score = aidev_qcp_score(&policy_, ky);
                    const uint64_t used = last_used_[ky];
                    if (!have || score < victim_score || (score == victim_score && used < victim_used)) {
                        have = true;
                        victim_il = il; victim_e = (int) e; victim_score = score; victim_used = used;
                    }
                }
            }
            if (!have) {
                break;
            }
            demote(victim_il, victim_e);
        }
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
            struct resident_ctx {
                ram_tier * rt;
                int il;
            } ctx{ this, il };
            auto resident_cb = [](void * c, int eid) -> int {
                auto * cc = (resident_ctx *) c;
                return cc->rt->hot_[cc->rt->key(cc->il, eid)] ? 1 : 0;
            };
            n = el_plan(&ledger_, il, nullptr, 0, resident_cb, &ctx, out, EL_CAND);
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
                if (j.il >= 0 && (size_t) j.il < layers_.size() && j.e >= 0 && j.e < layers_[j.il].n_expert) {
                    const size_t ky = key(j.il, j.e);
                    if (!hot_[ky]) {
                        hot_[ky] = 1;
                        resident_bytes_ += layer_bytes_per_expert_[j.il];
                    }
                }
            }
        }
    }

    std::mutex mu_;
    int     n_layer_  = 0;
    int64_t n_expert_ = 0;
    std::vector<layer_experts> layers_;
    std::vector<size_t>   layer_bytes_per_expert_;
    std::vector<uint8_t>  hot_;
    std::vector<uint64_t> last_used_;
    uint64_t clock_ = 0;
    AidevQcpPolicy policy_{};
    ExpertLedger   ledger_{};
    size_t budget_bytes_   = 0;
    size_t resident_bytes_ = 0;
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
