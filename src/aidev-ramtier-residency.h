#pragma once

// aidevgenengine: residency/eviction accounting for the "ramtier" piece (C1 + C2), factored out
// of aidev-ramtier.cpp so this bookkeeping can be unit-tested without ggml, llama-mmap, or any
// platform header (tests/test-aidev-ramtier.cpp includes this directly, the same way it already
// includes aidev-ramtier-ledger.h / aidev-ramtier-policy.h).
//
// Everything here is new (not ported, see those two headers for the colibri-ported pieces this
// uses). This class owns only (layer, expert) -> {hot bit, last-touch clock, byte accounting}
// state and the decisions over it (promote on demand, evict under budget, plan a prefetch); it
// never touches a tensor pointer or an OS paging API. src/aidev-ramtier.cpp's ram_tier class is
// the adapter: it keeps the real tensor byte ranges per (layer, expert), calls into this tracker
// for every decision, and turns the (layer, expert) keys this tracker hands back into actual
// VirtualLock/VirtualUnlock/madvise/prefetch calls on those ranges.
//
// Review-fix note (see aidev-ramtier.cpp's own comment at the call site for the full report):
// init() seeds every key *cold* (hot_ = 0), matching resident_bytes_ starting at 0. The previous
// version seeded hot_ = 1 ("assume resident") without seeding resident_bytes_ to match, so
// resident_bytes_ > budget_bytes_ was always false, demote() never ran, and plan_prefetch()'s
// residency callback always reported every expert resident -- eviction and prefetch were both
// permanently dead code with AIDEV_RAM_TIER on. Starting cold means touch() promotes (and grows
// resident_bytes_) the first time an expert is actually used, so the two states agree from the
// first call.
#include "aidev-ramtier-ledger.h"
#include "aidev-ramtier-policy.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace aidev_ramtier {

struct evicted_key {
    int il;
    int e;
};

// Not thread-safe by itself: every method here is called by aidev-ramtier.cpp's ram_tier while
// its own mutex is held (matching the original, pre-refactor code, which protected these same
// fields the same way) -- see that file for the locking discipline.
class residency_tracker {
public:
    ~residency_tracker() {
        reset();
    }

    // First call wins: the model's shape (layers, experts/layer, max top-k) never changes while
    // one model stays loaded. Returns false without changing anything if already initialized;
    // call reset() first to re-initialize for a different model.
    bool init(int n_layer_total, int64_t n_expert, int n_expert_used_max) {
        if (n_layer_ > 0) {
            return false;
        }
        if (n_layer_total < 1) n_layer_total = 1;
        if (n_expert < 1) n_expert = 1;
        if (n_expert_used_max < 1) n_expert_used_max = 1;

        n_layer_  = n_layer_total;
        n_expert_ = n_expert;

        layer_bytes_per_expert_.assign((size_t) n_layer_, 0);
        layer_registered_.assign((size_t) n_layer_, 0);

        const size_t n_keys = (size_t) n_layer_ * (size_t) n_expert_;
        // Review fix: cold by default (see header comment above) -- resident_bytes_ (0 below)
        // must agree with hot_ from the start.
        hot_.assign(n_keys, 0);
        last_used_.assign(n_keys, 0);
        resident_bytes_ = 0;

        aidev_qcp_init(&policy_, n_keys, /*age_interval=*/64);
        el_init(&ledger_, n_layer_, n_expert_used_max, /*window=*/64, /*floor=*/0.15f);
        return true;
    }

    bool initialized() const { return n_layer_ > 0; }

    // Drops every tracked key and frees the ported policy/ledger allocations, so init() can run
    // again for a different model. Caller (ram_tier::reset_for_new_model()) is responsible for
    // making sure no other thread is touching this tracker when reset() runs (join the prefetch
    // pool first) and for clearing its own tensor-pointer tables alongside this call.
    void reset() {
        if (ledger_.on) {
            el_free(&ledger_);
        }
        aidev_qcp_free(&policy_);
        n_layer_ = 0;
        n_expert_ = 0;
        layer_bytes_per_expert_.clear();
        layer_registered_.clear();
        hot_.clear();
        last_used_.clear();
        clock_ = 0;
        budget_bytes_ = 0;
        resident_bytes_ = 0;
    }

    // Records this layer's per-expert byte cost (sum of the up/gate/down/gate_up strides).
    // Idempotent: safe to call again with the same value on every graph build.
    void register_layer(int il, size_t bytes_per_expert) {
        if (il < 0 || (size_t) il >= layer_bytes_per_expert_.size()) {
            return;
        }
        layer_bytes_per_expert_[il] = bytes_per_expert;
        layer_registered_[il] = 1;
    }

    void     set_budget_bytes(size_t budget) { budget_bytes_ = budget; }
    size_t   budget_bytes()   const { return budget_bytes_; }
    size_t   resident_bytes() const { return resident_bytes_; }
    int      layer_count()    const { return n_layer_; }
    int64_t  expert_count()   const { return n_expert_; }

    bool is_hot(int il, int e) const {
        if (il < 0 || il >= n_layer_ || e < 0 || (int64_t) e >= n_expert_) {
            return false;
        }
        return hot_[key(il, e)] != 0;
    }

    // Demand-touches k experts at layer il (what this token actually routed to): feeds the LFRU
    // policy and the recency clock, and promotes any expert that was cold. Returns the subset of
    // ids[0..k) that transitioned cold -> hot this call, so the caller can lock_range on exactly
    // those (and only those) tensor ranges.
    std::vector<int> touch(int il, const int * ids, int k) {
        std::vector<int> promoted;
        if (il < 0 || il >= n_layer_) {
            return promoted;
        }
        for (int i = 0; i < k; ++i) {
            const int e = ids[i];
            if (e < 0 || (int64_t) e >= n_expert_) {
                continue;
            }
            const size_t ky = key(il, e);
            aidev_qcp_touch(&policy_, ky, 1);
            ++clock_;
            last_used_[ky] = clock_;
            if (!hot_[ky]) {
                hot_[ky] = 1;
                resident_bytes_ += layer_bytes_per_expert_[il];
                promoted.push_back(e);
            }
        }
        return promoted;
    }

    // Marks (il, e) resident because a background prefetch (not a demand touch) completed.
    // Unlike touch(), this does not feed the LFRU policy or the recency clock -- aidev_qcp_touch's
    // own comment: "Prefetch (demand==0) changes neither frequency nor the demand-reference
    // clock." Returns true on a cold -> hot transition (the only case the caller needs to act on
    // with its own lock_range step).
    bool mark_prefetched(int il, int e) {
        if (il < 0 || il >= n_layer_ || e < 0 || (int64_t) e >= n_expert_) {
            return false;
        }
        const size_t ky = key(il, e);
        if (hot_[ky]) {
            return false;
        }
        hot_[ky] = 1;
        resident_bytes_ += layer_bytes_per_expert_[il];
        return true;
    }

    void resolve(int il, const int * ids, int k) {
        el_resolve(&ledger_, il, ids, k);
    }

    // LFRU + hysteresis eviction (qcp_score), like colibri's qll_victim_locked/qgc_retained_slot:
    // repeatedly evicts the globally coldest hot key not touched since the clock's current value
    // (i.e. not touched in this harvest pass), until back under budget or nothing eligible
    // remains. Returns every (layer, expert) evicted, for the caller's release_range step.
    std::vector<evicted_key> evict_if_over_budget() {
        std::vector<evicted_key> evicted;
        if (budget_bytes_ == SIZE_MAX) {
            return evicted;
        }
        int guard = 0;
        while (resident_bytes_ > budget_bytes_ && guard++ < (1 << 16)) {
            int victim_il = -1, victim_e = -1;
            uint32_t victim_score = 0;
            uint64_t victim_used = 0;
            bool have = false;
            for (int il = 0; il < n_layer_; ++il) {
                if (!layer_registered_[il]) {
                    continue;
                }
                for (int64_t e = 0; e < n_expert_; ++e) {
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
                // Observability only -- do NOT force an eviction here: everything still hot at
                // this point was touched in the current harvest, so evicting it anyway could
                // drop an expert this very step still needs (a correctness risk), not just a
                // performance one. We only make the otherwise-silent overrun visible once; see
                // this file's header comment / the AIDEV_* one-time proof-line convention used
                // elsewhere in this codebase (e.g. ggml-cpu.c's ggml_aidev_rangekern_log_once()).
                // Not per-call: resident_bytes_ stays over budget_bytes_ on every later call too
                // (same root cause), and a line per harvest would just be log spam.
                static bool warned_cannot_evict = false;
                if (!warned_cannot_evict) {
                    fprintf(stderr,
                            "aidev: AIDEV_RAM_TIER WARNING: resident bytes (%zu) exceed budget "
                            "(%zu) and nothing in the current harvest can be evicted -- budget is "
                            "not being enforced\n",
                            resident_bytes_, budget_bytes_);
                    warned_cannot_evict = true;
                }
                break;
            }
            const size_t ky = key(victim_il, victim_e);
            hot_[ky] = 0;
            resident_bytes_ -= std::min(resident_bytes_, layer_bytes_per_expert_[victim_il]);
            evicted.push_back({ victim_il, victim_e });
        }
        return evicted;
    }

    // C2: fills out[0..return) with this layer's prefetch candidates (EL_REPEAT source only,
    // see aidev-ramtier-ledger.h's header comment) that are not already hot, highest-probability
    // first.
    int plan_prefetch(int il, int * out, int max) {
        struct ctx_t {
            residency_tracker * self;
            int il;
        } ctx{ this, il };
        auto resident_cb = [](void * c, int eid) -> int {
            auto * cc = (ctx_t *) c;
            return cc->self->is_hot(cc->il, eid) ? 1 : 0;
        };
        return el_plan(&ledger_, il, nullptr, 0, resident_cb, &ctx, out, max);
    }

private:
    size_t key(int il, int e) const { return (size_t) il * (size_t) n_expert_ + (size_t) e; }

    int     n_layer_  = 0;
    int64_t n_expert_ = 0;
    std::vector<size_t>   layer_bytes_per_expert_;
    std::vector<uint8_t>  layer_registered_;
    std::vector<uint8_t>  hot_;
    std::vector<uint64_t> last_used_;
    uint64_t clock_ = 0;
    AidevQcpPolicy policy_{};
    ExpertLedger   ledger_{};
    size_t budget_bytes_   = 0;
    size_t resident_bytes_ = 0;
};

} // namespace aidev_ramtier
