// aidevgenengine: standalone test for common/aidev-topology.{h,cpp} ("topopin" piece). All
// cases here are SIMULATED (fabricated aidev_topology_info fixtures) -- nothing in this file
// touches real hardware, a model, or GGML. This drives aidev_topology_plan_from_info() directly
// (see aidev-topology.h's "Layer 2" note) so the planning logic can be exercised for machines
// this dev box is not, without needing a second physical machine.
//
// Real-hardware verification of aidev_topology_detect() itself (the Windows
// GetLogicalProcessorInformationEx layer) was done separately against this dev machine's actual
// topology and is reported in this piece's commit message / final report, not here.
//
// MIT License, Copyright (c) 2023-2026 The ggml authors (see LICENSE in the repo root).

#include "aidev-topology.h"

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

// SIMULATED: 4 physical cores, no SMT, a single real memory-link group (e.g. a small 4-core
// box with no multi-CCD/multi-socket layout at all). Expected: plain "-t 4", no mask -- nothing
// to spread across, per aidev-topology.h's single-group fallback rule.
static bool check_sim_single_group_small() {
    const aidev_topology_info info = make_info(4, 4, {{0, 1, 2, 3}}, "single-group-fallback");
    const aidev_topology_plan plan = aidev_topology_plan_from_info(info);

    bool ok = true;
    if (plan.n_threads != 4) {
        std::fprintf(stderr, "[FAIL] sim-single-group-small: n_threads=%d, want 4\n", plan.n_threads);
        ok = false;
    }
    if (plan.use_mask) {
        std::fprintf(stderr, "[FAIL] sim-single-group-small: use_mask=true, want false (single group -> no "
                              "mask, nothing to spread across)\n");
        ok = false;
    }
    std::printf("[%s] SIMULATED 4-core/1-group/no-SMT -> plain -t %d, use_mask=%d  (reason: %s)\n",
                ok ? "PASS" : "FAIL", plan.n_threads, (int) plan.use_mask, plan.reason.c_str());
    return ok;
}

// SIMULATED: 16 physical cores, no SMT, 2 real memory-link groups of 8 each (e.g. a dual-CCD or
// dual-socket box with equal halves). Expected: an 8+8 split -- all 16 physical cores used,
// mask covers both groups, strict placement on.
static bool check_sim_two_groups_16() {
    std::vector<int32_t> group_a, group_b;
    for (int32_t i = 0; i < 8; ++i) { group_a.push_back(i); }
    for (int32_t i = 8; i < 16; ++i) { group_b.push_back(i); }
    const aidev_topology_info info = make_info(16, 16, {group_a, group_b}, "numa");
    const aidev_topology_plan plan = aidev_topology_plan_from_info(info);

    bool ok = true;
    if (plan.n_threads != 16) {
        std::fprintf(stderr, "[FAIL] sim-two-groups-16: n_threads=%d, want 16\n", plan.n_threads);
        ok = false;
    }
    if (!plan.use_mask || !plan.strict) {
        std::fprintf(stderr, "[FAIL] sim-two-groups-16: use_mask=%d strict=%d, want both true\n",
                     (int) plan.use_mask, (int) plan.strict);
        ok = false;
    }
    if (plan.cpu_ids.size() != 16) {
        std::fprintf(stderr, "[FAIL] sim-two-groups-16: cpu_ids has %zu entries, want 16\n", plan.cpu_ids.size());
        ok = false;
    }
    // every id 0..15 must appear exactly once (an 8+8 spread across both groups, not confined
    // to one of them)
    bool seen[16] = { false };
    for (int32_t id : plan.cpu_ids) {
        if (id < 0 || id >= 16 || seen[id]) {
            std::fprintf(stderr, "[FAIL] sim-two-groups-16: cpu_ids has a bad/duplicate id %d\n", id);
            ok = false;
        } else {
            seen[id] = true;
        }
    }
    for (int i = 0; i < 16; ++i) {
        if (!seen[i]) {
            std::fprintf(stderr, "[FAIL] sim-two-groups-16: cpu id %d from group was never included\n", i);
            ok = false;
        }
    }
    std::printf("[%s] SIMULATED 16-core/2-groups-of-8/no-SMT -> -t %d, mask covers %zu ids, strict=%d "
                "(reason: %s)\n",
                ok ? "PASS" : "FAIL", plan.n_threads, plan.cpu_ids.size(), (int) plan.strict, plan.reason.c_str());
    return ok;
}

// SIMULATED: 12 physical cores, 24 logical (SMT present, one sibling pair per core), 2 real
// memory-link groups of 6 physical cores each -- deliberately mirrors the shape this piece's
// own real-hardware verification found on the one dev machine it was checked against (AMD
// Ryzen 9 5900X: 12 physical cores, 24 logical with SMT, two last-level-cache domains of 6
// physical cores each). Expected: a 6+6 split, all 12 physical-core representative ids used,
// SMT siblings never appearing in cpu_ids (the representatives passed in are already deduped,
// same as what aidev_topology_detect() itself produces).
static bool check_sim_two_groups_12_with_smt() {
    // representative ids chosen the same way aidev_topology_detect() would (lowest sibling id
    // per core): even ids only, 0..22
    std::vector<int32_t> group_a = { 0, 2, 4, 6, 8, 10 };
    std::vector<int32_t> group_b = { 12, 14, 16, 18, 20, 22 };
    const aidev_topology_info info = make_info(12, 24, {group_a, group_b}, "cache-domain");
    const aidev_topology_plan plan = aidev_topology_plan_from_info(info);

    bool ok = true;
    if (plan.n_threads != 12) {
        std::fprintf(stderr, "[FAIL] sim-two-groups-12-smt: n_threads=%d, want 12\n", plan.n_threads);
        ok = false;
    }
    if (!plan.use_mask || !plan.strict) {
        std::fprintf(stderr, "[FAIL] sim-two-groups-12-smt: use_mask=%d strict=%d, want both true\n",
                     (int) plan.use_mask, (int) plan.strict);
        ok = false;
    }
    if (plan.cpu_ids.size() != 12) {
        std::fprintf(stderr, "[FAIL] sim-two-groups-12-smt: cpu_ids has %zu entries, want 12\n",
                     plan.cpu_ids.size());
        ok = false;
    }
    for (int32_t id : plan.cpu_ids) {
        if (id % 2 != 0) {
            std::fprintf(stderr, "[FAIL] sim-two-groups-12-smt: cpu_ids contains an odd (SMT-sibling) id %d\n",
                         id);
            ok = false;
        }
    }
    std::printf("[%s] SIMULATED 12-phys/24-logical-SMT/2-groups-of-6 -> -t %d, mask covers %zu ids "
                "(reason: %s)\n",
                ok ? "PASS" : "FAIL", plan.n_threads, plan.cpu_ids.size(), plan.reason.c_str());
    return ok;
}

// SIMULATED safety check: `groups` is present and claims 2 groups, but the data is internally
// inconsistent (an id repeated across groups, so it does NOT cleanly partition n_physical_cores
// distinct ids). Expected: the planner must NOT trust this and must fall back to a plain thread
// count -- exercising aidev_topology_plan_from_info()'s own re-validation of its input, per this
// piece's "never trust an ambiguous grouping" rule (aidev-topology.h).
static bool check_sim_inconsistent_groups_falls_back() {
    // id 3 appears in both groups: not a valid partition of 6 physical cores
    const aidev_topology_info info = make_info(6, 6, {{0, 1, 2, 3}, {3, 4, 5}}, "fabricated-bad-data");
    const aidev_topology_plan plan = aidev_topology_plan_from_info(info);

    bool ok = true;
    if (plan.n_threads != 6) {
        std::fprintf(stderr, "[FAIL] sim-inconsistent-groups: n_threads=%d, want 6 (physical core count "
                              "should still be honoured even when the grouping is rejected)\n", plan.n_threads);
        ok = false;
    }
    if (plan.use_mask) {
        std::fprintf(stderr, "[FAIL] sim-inconsistent-groups: use_mask=true, want false (inconsistent "
                              "partition must never be trusted into a mask)\n");
        ok = false;
    }
    std::printf("[%s] SIMULATED inconsistent/overlapping group data -> safe fallback, -t %d, use_mask=%d "
                "(reason: %s)\n",
                ok ? "PASS" : "FAIL", plan.n_threads, (int) plan.use_mask, plan.reason.c_str());
    return ok;
}

// SIMULATED: detection itself failed (e.g. an unsupported platform, or every Windows API call
// came back unusable) -- plan.n_threads must be the 0 sentinel so callers never act on it.
static bool check_sim_not_detected() {
    aidev_topology_info info; // detected=false by default
    const aidev_topology_plan plan = aidev_topology_plan_from_info(info);

    const bool ok = plan.n_threads == 0 && !plan.use_mask;
    if (!ok) {
        std::fprintf(stderr, "[FAIL] sim-not-detected: n_threads=%d use_mask=%d, want 0/false\n",
                     plan.n_threads, (int) plan.use_mask);
    }
    std::printf("[%s] SIMULATED detection-failed -> n_threads=0 sentinel, caller keeps its own default "
                "(reason: %s)\n",
                ok ? "PASS" : "FAIL", plan.reason.c_str());
    return ok;
}

int main() {
    bool all_ok = true;
    all_ok &= check_sim_single_group_small();
    all_ok &= check_sim_two_groups_16();
    all_ok &= check_sim_two_groups_12_with_smt();
    all_ok &= check_sim_inconsistent_groups_falls_back();
    all_ok &= check_sim_not_detected();

    std::printf("\n%s: all SIMULATED aidev-topology planner checks %s\n", all_ok ? "PASS" : "FAIL",
                all_ok ? "passed" : "FAILED");
    return all_ok ? 0 : 1;
}
