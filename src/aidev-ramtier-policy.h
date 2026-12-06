#pragma once

// aidevgenengine: ported from colibri c/tier.h:1-70 and c/qwen36_cache_policy.h:1-90 (Apache-2.0),
// changed: merged the two headers into one, renamed the include guard, renamed qcp_* -> aidev_qcp_*
// and tier_* -> aidev_tier_* only where needed to avoid clashing with a second vendored copy of
// colibri elsewhere in this tree; scoring/admission math is otherwise unchanged. See
// licenses/LICENSE-colibri and licenses/NOTICE-colibri.
//
// aidevgenengine: used by src/aidev-ramtier.cpp as the LFRU + hysteresis admission policy for
// (layer, expert) residency decisions (RAM tier C1) -- qcp_score/qcp_admit as the brief specifies,
// with tier_lfru_score available as a cheaper recency+frequency alternative for future tuning.
#ifndef AIDEV_RAMTIER_POLICY_H
#define AIDEV_RAMTIER_POLICY_H

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

// ---- ported from colibri c/tier.h (Apache-2.0) ----
//
// Shared admission contract for every adaptive resident tier.  Widen before
// adding the margin: a saturated uint32 heat counter must become sticky, not
// wrap the threshold and admit a colder expert.
static inline int aidev_tier_should_promote(uint32_t hot, uint32_t cold) {
    uint64_t threshold = (uint64_t)cold + ((uint64_t)cold >> 2) + 4u;
    return (uint64_t)hot > threshold;
}

static inline uint32_t aidev_tier_decay_value(uint32_t heat) { return heat >> 1; }

// LFRU: frequency is the primary signal; recency breaks close calls. A recent
// access contributes at most 255 points while one frequency count is worth
// 256, so a merely recent expert cannot displace a genuinely hotter one.
static inline uint64_t aidev_tier_lfru_score(uint32_t heat, uint32_t last, uint32_t clock) {
    uint32_t age = clock - last, recent = age < 255 ? 255 - age : 0;
    return ((uint64_t)heat << 8) | recent;
}

static inline void aidev_tier_decay(uint32_t *heat, int nexpert) {
    for (int e = 0; e < nexpert; e++) heat[e] = aidev_tier_decay_value(heat[e]);
}

// ---- ported from colibri c/qwen36_cache_policy.h (Apache-2.0) ----
//
// Demand-frequency admission with history independent of resident slots.
// The cache manager serializes calls and chooses an eligible victim; this
// policy neither owns weights nor changes borrow/eviction lifetimes.
typedef struct {
    uint64_t epoch;
    uint32_t frequency, pending;
} AidevQcpHistory;

typedef struct {
    AidevQcpHistory *history;
    size_t key_count;
    uint64_t age_interval, references, epoch;
} AidevQcpPolicy;

// Initialize once, then free before reinitializing. The single allocation is
// fixed by the model's key count; requests and misses cannot grow it.
static inline int aidev_qcp_init(AidevQcpPolicy *p, size_t key_count, uint64_t age_interval) {
    if (!p) return 0;
    memset(p, 0, sizeof(*p));
    if (!key_count || !age_interval || key_count > SIZE_MAX / sizeof(*p->history)) return 0;
    p->history = (AidevQcpHistory *)calloc(key_count, sizeof(*p->history));
    if (!p->history) return 0;
    p->key_count = key_count; p->age_interval = age_interval; return 1;
}
static inline void aidev_qcp_free(AidevQcpPolicy *p) {
    if (p) { free(p->history); memset(p, 0, sizeof(*p)); }
}
// Exact allocated history bytes, excluding the embedded policy descriptor.
static inline size_t aidev_qcp_payload_bytes(const AidevQcpPolicy *p) {
    return p && p->history ? p->key_count * sizeof(*p->history) : 0;
}
static inline uint32_t aidev_qcp_score(const AidevQcpPolicy *p, size_t key) {
    if (!p || !p->history || key >= p->key_count) return 0;
    const AidevQcpHistory *h = &p->history[key];
    uint64_t age = p->epoch - h->epoch;
    if (!age) return h->frequency;
    // Only completed epochs inform admission. Counting the current reference
    // here gives the latest scan miss a rounding advantage at aging boundaries
    // and can rotate an otherwise equally frequent retained set.
    uint64_t completed = (uint64_t)(h->frequency >> 1) + h->pending;
    uint32_t score = completed > UINT32_MAX ? UINT32_MAX : (uint32_t)completed;
    return age > 32 ? 0 : score >> (unsigned)(age - 1);
}
static inline void aidev_qcp_advance(AidevQcpPolicy *p) {
    if (p->references < p->age_interval - 1) { p->references++; return; }
    p->references = 0;
    if (p->epoch == UINT64_MAX) {
        // Rare wrap: materialize scores before rebasing. This preserves the
        // pending one-epoch decay without a wrapping subtraction or lost age.
        for (size_t i = 0; i < p->key_count; i++) {
            uint32_t score = aidev_qcp_score(p, i);
            if (p->history[i].epoch != p->epoch) p->history[i].pending = 0;
            p->history[i].frequency = score;
            p->history[i].epoch = 0;
        }
        p->epoch = 0;
    }
    p->epoch++;
}
// Call exactly once for each requested key, whether hit, admitted or bypassed.
// Prefetch (demand==0) changes neither frequency nor the demand-reference clock.
// Return the completed-epoch retention score, not the current pending count.
// At epoch completion, old evidence halves and that epoch's demands are added.
// In the initial epoch all scores are zero: empty slots can fill, ties bypass.
static inline uint32_t aidev_qcp_touch(AidevQcpPolicy *p, size_t key, int demand) {
    if (!p || !p->history || key >= p->key_count) return 0;
    if (!demand) return aidev_qcp_score(p, key);
    AidevQcpHistory *h = &p->history[key];
    if (h->epoch != p->epoch) {
        h->frequency = aidev_qcp_score(p, key); h->pending = 0; h->epoch = p->epoch;
    }
    if (h->pending != UINT32_MAX) h->pending++;
    aidev_qcp_advance(p);
    return aidev_qcp_score(p, key);
}
// Fill empty retained slots in the manager. Replacement is strictly greater:
// equally frequent scan entries bypass retention instead of cycling the cache.
static inline int aidev_qcp_admit(const AidevQcpPolicy *p, size_t candidate, size_t victim) {
    return p && p->history && candidate < p->key_count && victim < p->key_count &&
           aidev_qcp_score(p, candidate) > aidev_qcp_score(p, victim);
}

#endif // AIDEV_RAMTIER_POLICY_H
