// aidevgenengine: standalone test for common/aidev-topology.{h,cpp} ("topopin" piece). All
// cases here are SIMULATED (fabricated aidev_topology_info fixtures, fed through
// aidev_topology_plan_from_info() with a chosen requested_threads) -- nothing in this file
// touches real hardware, a model, or GGML. This drives aidev_topology_plan_from_info() directly
// (see aidev-topology.h's "Layer 2" note) so the planning logic can be exercised for shapes this
// dev box is not, without needing a second physical machine.
//
// IMPORTANT: this function is PLACEMENT ONLY -- it takes a thread count already in effect
// (requested_threads) and must never change it, only decide where those threads run. An earlier
// version of this file tested "use every physical core" (scaling n_threads up); that generalized
// the wrong historical arm (T7/T8: more threads, real exactness risk purely from the count
// change) instead of the one that was actually exactness-clean (T2: same count, better
// placement). The tests below specifically check the corrected contract, including the case that
// mirrors this exact dev machine's real shape and T2's own mask.
//
// Real-hardware verification of aidev_topology_detect() itself (the Windows
// GetLogicalProcessorInformationEx layer) was done separately against this dev machine's actual
// topology and is reported in this piece's commit message / final report, not here.
//
// MIT License, Copyright (c) 2023-2026 The ggml authors (see LICENSE in the repo root).

#include "aidev-topology.h"

#include <algorithm>
#include <cstdio>

static aidev_topology_info make_info(int32_t n_physical, int32_t n_logical,
                                      const std::vector<std::vector<int32_t>> & group_ids,
                                      const char * source) {
    aidev_topology_info info;
    info.detected         = true;
    info.n_physical_cores = n_physical;
    info.n_logical_cores  = n_logical;
    info.smt_detected     = n_logical > n_physical;
    info.source           = source;
    for (const auto & ids : group_ids) {
        aidev_topology_group g;
        g.physical_cpu_ids = ids;
        info.groups.push_back(g);
    }
    return info;
}

static bool ids_equal_as_set(std::vector<int32_t> ids, size_t want_n) {
    std::sort(ids.begin(), ids.end());
    bool ok = ids.size() == want_n;
    for (size_t i = 1; i < ids.size(); ++i) {
        if (ids[i] == ids[i - 1]) {
            ok = false; // duplicate
        }
    }
    return ok;
}

// SIMULATED: 4 physical cores, no SMT, a single real memory-link group (e.g. a small 4-core
// box with no multi-CCD/multi-socket layout at all), requested_threads == 4 (the whole pool).
// Expected: no mask at all -- nothing to spread across, per aidev-topology.h's single-group
// fallback rule. requested_threads is left untouched by this function either way.
static bool check_sim_single_group_small() {
    const aidev_topology_info info = make_info(4, 4, {{0, 1, 2, 3}}, "single-group-fallback");
    const aidev_topology_plan plan = aidev_topology_plan_from_info(info, /*requested_threads=*/4);

    bool ok = true;
    if (plan.use_mask) {
        std::fprintf(stderr, "[FAIL] sim-single-group-small: use_mask=true, want false (single group -> no "
                              "mask, nothing to spread across)\n");
        ok = false;
    }
    std::printf("[%s] SIMULATED 4-core/1-group/no-SMT, requested=4 -> no mask (reason: %s)\n",
                ok ? "PASS" : "FAIL", plan.reason.c_str());
    return ok;
}

// SIMULATED: 16 physical cores, no SMT, 2 real memory-link groups of 8 each, requested_threads
// == 16 (the whole pool -- the degenerate case where the request happens to equal every
// physical core). Expected: an 8+8 split, exactly like using every core, since round-robin
// naturally exhausts both equal-sized groups at the same time.
static bool check_sim_two_groups_16_full() {
    std::vector<int32_t> group_a, group_b;
    for (int32_t i = 0; i < 8; ++i) { group_a.push_back(i); }
    for (int32_t i = 8; i < 16; ++i) { group_b.push_back(i); }
    const aidev_topology_info info = make_info(16, 16, {group_a, group_b}, "numa");
    const aidev_topology_plan plan = aidev_topology_plan_from_info(info, /*requested_threads=*/16);

    bool ok = true;
    if (!plan.use_mask || !plan.strict || plan.n_threads != 16) {
        std::fprintf(stderr, "[FAIL] sim-two-groups-16-full: use_mask=%d strict=%d n_threads=%d, want "
                              "true/true/16\n", (int) plan.use_mask, (int) plan.strict, plan.n_threads);
        ok = false;
    }
    if (!ids_equal_as_set(plan.cpu_ids, 16)) {
        std::fprintf(stderr, "[FAIL] sim-two-groups-16-full: cpu_ids is not 16 distinct ids\n");
        ok = false;
    }
    int in_a = 0, in_b = 0;
    for (int32_t id : plan.cpu_ids) { if (id < 8) ++in_a; else ++in_b; }
    if (in_a != 8 || in_b != 8) {
        std::fprintf(stderr, "[FAIL] sim-two-groups-16-full: split is %d+%d, want 8+8\n", in_a, in_b);
        ok = false;
    }
    std::printf("[%s] SIMULATED 16-core/2-groups-of-8, requested=16 -> %d+%d split (reason: %s)\n",
                ok ? "PASS" : "FAIL", in_a, in_b, plan.reason.c_str());
    return ok;
}

// SIMULATED -- the case the coordinator specifically asked to see re-checked: 12 physical cores
// (24 logical, SMT present), 2 real memory-link groups of 6 physical cores each (mirrors this
// exact dev machine's own measured shape), but requested_threads == 8, NOT 12 -- i.e. the
// caller's thread count is this project's own historical baseline (8), already decided before
// this function is ever called. Expected: a 4+4 split (8 total ids, 4 from each group), NOT a
// 6+6 split using every core. This is precisely T2's own mask shape, reproduced generally: on
// the real machine, these exact group contents (even-numbered representative ids 0,2,4,6,8,10
// and 12,14,16,18,20,22) make this test's output equal T2's actual historical mask bit-for-bit.
static bool check_sim_two_groups_12_request_8() {
    std::vector<int32_t> group_a = { 0, 2, 4, 6, 8, 10 };
    std::vector<int32_t> group_b = { 12, 14, 16, 18, 20, 22 };
    const aidev_topology_info info = make_info(12, 24, {group_a, group_b}, "cache-domain");
    const aidev_topology_plan plan = aidev_topology_plan_from_info(info, /*requested_threads=*/8);

    bool ok = true;
    if (!plan.use_mask || !plan.strict || plan.n_threads != 8) {
        std::fprintf(stderr, "[FAIL] sim-two-groups-12-request-8: use_mask=%d strict=%d n_threads=%d, want "
                              "true/true/8\n", (int) plan.use_mask, (int) plan.strict, plan.n_threads);
        ok = false;
    }
    if (!ids_equal_as_set(plan.cpu_ids, 8)) {
        std::fprintf(stderr, "[FAIL] sim-two-groups-12-request-8: cpu_ids is not 8 distinct ids (got %zu)\n",
                     plan.cpu_ids.size());
        ok = false;
    }
    int in_a = 0, in_b = 0;
    for (int32_t id : plan.cpu_ids) {
        if (id % 2 != 0) {
            std::fprintf(stderr, "[FAIL] sim-two-groups-12-request-8: cpu_ids contains an odd (SMT-sibling) "
                                  "id %d\n", id);
            ok = false;
        }
        if (id <= 10) { ++in_a; } else { ++in_b; }
    }
    if (in_a != 4 || in_b != 4) {
        std::fprintf(stderr, "[FAIL] sim-two-groups-12-request-8: split is %d+%d, want 4+4 (NOT 6+6 -- "
                              "must not scale up to every physical core)\n", in_a, in_b);
        ok = false;
    }
    // Bit-for-bit check against T2's real historical mask (0x55055 = {0,2,4,6,12,14,16,18}).
    std::vector<int32_t> sorted_ids = plan.cpu_ids;
    std::sort(sorted_ids.begin(), sorted_ids.end());
    const std::vector<int32_t> t2_mask_ids = { 0, 2, 4, 6, 12, 14, 16, 18 };
    if (sorted_ids != t2_mask_ids) {
        std::fprintf(stderr, "[FAIL] sim-two-groups-12-request-8: does not match T2's real historical mask\n");
        ok = false;
    }
    std::printf("[%s] SIMULATED 12-phys/24-logical-SMT/2-groups-of-6, requested=8 (NOT 12) -> %d+%d split, "
                "matches T2's real mask bit-for-bit (reason: %s)\n",
                ok ? "PASS" : "FAIL", in_a, in_b, plan.reason.c_str());
    return ok;
}

// SIMULATED: same 2-groups-of-6 shape, but requested_threads == 12 (the full pool) this time --
// confirms the function still degrades correctly to "use every core" when the caller's thread
// count happens to equal the physical core count (e.g. no AIDEV_THREAD_PROBE and no explicit -t
// on a non-hybrid box, where today's existing default already resolves to the physical core
// count). Expected: 6+6, same as the OLD version of this file always produced -- but now that is
// a consequence of requested_threads, not something this function decided on its own.
static bool check_sim_two_groups_12_request_12() {
    std::vector<int32_t> group_a = { 0, 2, 4, 6, 8, 10 };
    std::vector<int32_t> group_b = { 12, 14, 16, 18, 20, 22 };
    const aidev_topology_info info = make_info(12, 24, {group_a, group_b}, "cache-domain");
    const aidev_topology_plan plan = aidev_topology_plan_from_info(info, /*requested_threads=*/12);

    bool ok = plan.use_mask && plan.n_threads == 12 && ids_equal_as_set(plan.cpu_ids, 12);
    if (!ok) {
        std::fprintf(stderr, "[FAIL] sim-two-groups-12-request-12: use_mask=%d n_threads=%d cpu_ids.size=%zu\n",
                     (int) plan.use_mask, plan.n_threads, plan.cpu_ids.size());
    }
    std::printf("[%s] SIMULATED 12-phys/2-groups-of-6, requested=12 (== full pool) -> 6+6, all cores used "
                "(reason: %s)\n",
                ok ? "PASS" : "FAIL", plan.reason.c_str());
    return ok;
}

// SIMULATED: requested_threads EXCEEDS the detected physical core pool (e.g. relying on SMT, or
// a config this mechanism isn't built to reason about). Expected: no mask at all -- never guess
// which logical ids to double up on.
static bool check_sim_requested_exceeds_pool() {
    std::vector<int32_t> group_a = { 0, 2, 4, 6, 8, 10 };
    std::vector<int32_t> group_b = { 12, 14, 16, 18, 20, 22 };
    const aidev_topology_info info = make_info(12, 24, {group_a, group_b}, "cache-domain");
    const aidev_topology_plan plan = aidev_topology_plan_from_info(info, /*requested_threads=*/24);

    const bool ok = !plan.use_mask;
    if (!ok) {
        std::fprintf(stderr, "[FAIL] sim-requested-exceeds-pool: use_mask=true, want false\n");
    }
    std::printf("[%s] SIMULATED requested=24 > 12 physical cores -> no mask (reason: %s)\n",
                ok ? "PASS" : "FAIL", plan.reason.c_str());
    return ok;
}

// SIMULATED safety check: `groups` is present and claims 2 groups, but the data is internally
// inconsistent (an id repeated across groups, so it does NOT cleanly partition n_physical_cores
// distinct ids). Expected: the planner must NOT trust this and must leave placement unchanged --
// exercising aidev_topology_plan_from_info()'s own re-validation of its input, per this piece's
// "never trust an ambiguous grouping" rule (aidev-topology.h).
static bool check_sim_inconsistent_groups_falls_back() {
    // id 3 appears in both groups: not a valid partition of 6 physical cores
    const aidev_topology_info info = make_info(6, 6, {{0, 1, 2, 3}, {3, 4, 5}}, "fabricated-bad-data");
    const aidev_topology_plan plan = aidev_topology_plan_from_info(info, /*requested_threads=*/6);

    const bool ok = !plan.use_mask;
    if (!ok) {
        std::fprintf(stderr, "[FAIL] sim-inconsistent-groups: use_mask=true, want false (inconsistent "
                              "partition must never be trusted into a mask)\n");
    }
    std::printf("[%s] SIMULATED inconsistent/overlapping group data -> no mask (reason: %s)\n",
                ok ? "PASS" : "FAIL", plan.reason.c_str());
    return ok;
}

// SIMULATED: detection itself failed (e.g. an unsupported platform, or every Windows API call
// came back unusable) -- plan.n_threads must be the 0 sentinel and use_mask false, so callers
// never act on it (the caller's own already-resolved thread count and placement are untouched).
static bool check_sim_not_detected() {
    aidev_topology_info info; // detected=false by default
    const aidev_topology_plan plan = aidev_topology_plan_from_info(info, /*requested_threads=*/8);

    const bool ok = plan.n_threads == 0 && !plan.use_mask;
    if (!ok) {
        std::fprintf(stderr, "[FAIL] sim-not-detected: n_threads=%d use_mask=%d, want 0/false\n",
                     plan.n_threads, (int) plan.use_mask);
    }
    std::printf("[%s] SIMULATED detection-failed -> n_threads=0 sentinel, placement left unchanged "
                "(reason: %s)\n",
                ok ? "PASS" : "FAIL", plan.reason.c_str());
    return ok;
}

int main() {
    bool all_ok = true;
    all_ok &= check_sim_single_group_small();
    all_ok &= check_sim_two_groups_16_full();
    all_ok &= check_sim_two_groups_12_request_8();
    all_ok &= check_sim_two_groups_12_request_12();
    all_ok &= check_sim_requested_exceeds_pool();
    all_ok &= check_sim_inconsistent_groups_falls_back();
    all_ok &= check_sim_not_detected();

    std::printf("\n%s: all SIMULATED aidev-topology planner checks %s\n", all_ok ? "PASS" : "FAIL",
                all_ok ? "passed" : "FAILED");
    return all_ok ? 0 : 1;
}
