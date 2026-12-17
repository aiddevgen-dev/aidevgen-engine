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

// A (layer, expert) pair waiting for the single-threaded lock pass in ram_tier::harvest() --
// experts a prefetch worker brought in, see mark_prefetched().
struct expert_key {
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
        // hot_keys_/hot_pos_: see evict_if_over_budget()'s header comment -- these keep an
        // O(|hot set|) index over the currently-resident keys so eviction never has to rescan
        // every registered (layer, expert) pair.
        hot_pos_.assign(n_keys, 0);
        hot_keys_.clear();
        hot_keys_.reserve(n_keys);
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
        hot_pos_.clear();
        hot_keys_.clear();
        pending_lock_.clear();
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
    //
    // Review ruling (fix round 1): this promotes to hot *before* the caller's real OS lock
    // attempt runs (note_lock_result() below reports back afterward) -- "hot" means "in use /
    // not a fresh pick for touch() to keep re-selecting", not "successfully pinned". Only
    // resident_bytes_ (grown here optimistically, rolled back by note_lock_result() on a lock
    // failure) tracks the locked-bytes budget this tracker enforces against budget_bytes_; is_hot()
    // can be true for an expert whose bytes are not counted in resident_bytes_ at all ("hot-
    // unlocked", see note_lock_result()'s own comment).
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
                resident_bytes_ += layer_bytes_per_expert_[il];
                promoted.push_back(e);
                promote_hot(ky);
            }
        }
        return promoted;
    }

    // Marks (il, e) resident because a background prefetch (not a demand touch) completed.
    // Unlike touch(), this does not feed the LFRU policy or the recency clock -- aidev_qcp_touch's
    // own comment: "Prefetch (demand==0) changes neither frequency nor the demand-reference
    // clock." Returns true on a cold -> hot transition.
    //
    // Like touch(), this counts the bytes optimistically; unlike touch(), its
    // caller (a prefetch worker thread) never locks. So every cold -> hot transition here is also
    // queued in pending_lock_, and ram_tier::harvest() drains the queue (take_pending_locks())
    // into its one single-threaded lock pass, reporting each outcome through note_lock_result()
    // exactly as for a demand promotion. Without this, a correctly predicted expert was hot and
    // counted but never pinned: the later demand touch() saw it already hot and did nothing.
    bool mark_prefetched(int il, int e) {
        if (il < 0 || il >= n_layer_ || e < 0 || (int64_t) e >= n_expert_) {
            return false;
        }
        const size_t ky = key(il, e);
        if (hot_[ky]) {
            return false;
        }
        resident_bytes_ += layer_bytes_per_expert_[il];
        promote_hot(ky);
        pending_lock_.push_back({ il, e });
        return true;
    }

    bool has_pending_locks() const { return !pending_lock_.empty(); }

    // Hands back (and clears) every expert mark_prefetched() queued since the last call, keeping
    // only those still hot (one evicted in between needs no lock). A key is queued at most once
    // between two calls: it can only go cold again through evict_if_over_budget(), which
    // ram_tier::harvest() runs in the same critical section, just before this.
    std::vector<expert_key> take_pending_locks() {
        std::vector<expert_key> out;
        out.reserve(pending_lock_.size());
        for (const expert_key & k : pending_lock_) {
            if (is_hot(k.il, k.e)) {
                out.push_back(k);
            }
        }
        pending_lock_.clear();
        return out;
    }

    void resolve(int il, const int * ids, int k) {
        el_resolve(&ledger_, il, ids, k);
    }

    // touch() above already grew resident_bytes_ for (il, e)
    // optimistically the moment it transitioned cold -> hot (the common case: the caller's real
    // OS lock attempt, run afterward and outside any lock this tracker needs, then succeeds, so
    // `locked=true` here is a no-op). Call this once per key touch() returned as newly promoted,
    // after that real lock attempt (src/aidev-ramtier.cpp's lock_range_best_effort(), via
    // ram_tier::lock_newly_promoted()) is known to have succeeded or failed.
    //
    // `locked=false` means the OS never actually pinned this expert's pages: the optimistic byte
    // count was wrong, so it is rolled back out of resident_bytes_ here -- but the key is left
    // hot (hot_keys_ keeps it, is_hot() stays true) so touch() does not keep re-selecting it as a
    // fresh "promoted" candidate on every later token, which would just retry the same doomed
    // lock call forever. This is the "hot-unlocked" state: tracked as in-use, never counted
    // toward the locked-bytes budget this tracker enforces against budget_bytes_.
    void note_lock_result(int il, int e, bool locked) {
        if (locked || il < 0 || il >= n_layer_ || e < 0 || (int64_t) e >= n_expert_) {
            return;
        }
        const size_t ky = key(il, e);
        if (!hot_[ky]) {
            return; // evicted (or never promoted) before this lock result came back
        }
        resident_bytes_ -= std::min(resident_bytes_, layer_bytes_per_expert_[il]);
    }

    // LFRU + hysteresis eviction (qcp_score), like colibri's qll_victim_locked/qgc_retained_slot:
    // repeatedly evicts the globally coldest hot key not touched since the clock's current value
    // (i.e. not touched in this harvest pass), until back under budget or nothing eligible
    // remains. Returns every (layer, expert) evicted, for the caller's release_range step.
    //
    // Complexity note: the candidate search below scans only hot_keys_ (the currently-resident
    // keys), not every registered (layer, expert) pair. On a RAM-constrained tier the resident
    // set is a small fraction of the full key space (that is the point of eviction), so this is
    // O(|hot set|) per victim instead of O(n_layer * n_expert); promote_hot()/demote_hot() keep
    // hot_keys_/hot_pos_ in sync with hot_ on every cold<->hot transition (touch(),
    // mark_prefetched(), and the eviction below).
    //
    // This does not change which victim gets picked: the tie-break below is a strict
    // lexicographic order on (score, last_used), and last_used_ values handed out by touch() are
    // globally unique (clock_ strictly increases and each tick is written to exactly one key), so
    // no two distinct hot keys can tie on both fields. The minimum under a total order is the
    // same regardless of scan order, so iterating hot_keys_ (insertion order) instead of the
    // original (layer, expert) nested loop cannot change the result.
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
            for (size_t idx = 0; idx < hot_keys_.size(); ++idx) {
                const size_t ky = hot_keys_[idx];
                if (last_used_[ky] == clock_) {
                    continue; // just used this harvest: never the victim
                }
                const int il = (int) (ky / (size_t) n_expert_);
                if (!layer_registered_[il]) {
                    continue; // matches the original scan: unregistered layers are never victims
                }
                const int e = (int) (ky % (size_t) n_expert_);
                const uint32_t score = aidev_qcp_score(&policy_, ky);
                const uint64_t used = last_used_[ky];
                if (!have || score < victim_score || (score == victim_score && used < victim_used)) {
                    have = true;
                    victim_il = il; victim_e = e; victim_score = score; victim_used = used;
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
            demote_hot(ky);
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

    // Marks ky hot and appends it to hot_keys_ (O(1)); pairs with demote_hot(). Every cold -> hot
    // transition (touch(), mark_prefetched()) must go through this so hot_keys_/hot_pos_ stay in
    // sync with hot_ -- see evict_if_over_budget()'s header comment for why that sync is what
    // makes the eviction scan O(|hot set|) instead of O(n_layer * n_expert).
    void promote_hot(size_t ky) {
        hot_[ky] = 1;
        hot_pos_[ky] = hot_keys_.size();
        hot_keys_.push_back(ky);
    }

    // Marks ky cold and removes it from hot_keys_ via swap-with-last (O(1)); pairs with
    // promote_hot(). Only called on a key currently in hot_keys_ (every evict_if_over_budget()
    // victim comes from that list).
    void demote_hot(size_t ky) {
        hot_[ky] = 0;
        const size_t pos     = hot_pos_[ky];
        const size_t last_ky = hot_keys_.back();
        hot_keys_[pos]    = last_ky;
        hot_pos_[last_ky] = pos;
        hot_keys_.pop_back();
    }

    int     n_layer_  = 0;
    int64_t n_expert_ = 0;
    std::vector<size_t>   layer_bytes_per_expert_;
    std::vector<uint8_t>  layer_registered_;
    std::vector<uint8_t>  hot_;
    std::vector<uint64_t> last_used_;
    // hot_keys_: currently-hot keys in insertion order (not iteration-order-sensitive -- see
    // evict_if_over_budget()). hot_pos_[ky]: ky's index into hot_keys_, valid only while
    // hot_[ky] is set; kept the same size as hot_/last_used_ (one entry per (layer, expert) key).
    std::vector<size_t> hot_keys_;
    std::vector<size_t> hot_pos_;
    std::vector<expert_key> pending_lock_; // mark_prefetched() promotions not yet lock-attempted
    uint64_t clock_ = 0;
    AidevQcpPolicy policy_{};
    ExpertLedger   ledger_{};
    size_t budget_bytes_   = 0;
    size_t resident_bytes_ = 0;
};

} // namespace aidev_ramtier
