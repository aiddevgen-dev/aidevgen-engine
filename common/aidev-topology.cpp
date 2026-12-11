// aidevgenengine: new piece ("topopin"). See aidev-topology.h for the full design rationale and
// the real-hardware findings this implementation is grounded in.

#include "aidev-topology.h"

#include <algorithm>
#include <sstream>
#include <unordered_set>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#   define NOMINMAX
#endif
#include <windows.h>
#endif

// ---------------------------------------------------------------------------------------------
// Layer 2: pure planning logic. No hardware access, no platform #ifdef -- this is what
// tests/test-aidev-topology.cpp exercises directly with fabricated topologies.
// ---------------------------------------------------------------------------------------------

aidev_topology_plan aidev_topology_plan_from_info(const aidev_topology_info & info, int32_t requested_threads) {
    aidev_topology_plan plan;

    if (!info.detected || info.n_physical_cores <= 0 || requested_threads <= 0) {
        plan.reason = !info.detected || info.n_physical_cores <= 0
            ? "topology not detected -- caller's thread count and placement are left unchanged"
            : "no valid requested thread count given -- left unchanged";
        return plan;
    }

    // Never trust `groups` blindly, even when detected==true: re-check it is an exact partition
    // of info.n_physical_cores distinct ids (no empty group, no id repeated, total matches).
    // A real aidev_topology_detect() result always satisfies this by construction; a fabricated
    // test fixture, or any future caller, might not -- treat anything that doesn't check out as
    // "ambiguous" and fall back, per this file's own fallback-first rule.
    std::unordered_set<int32_t> seen;
    bool consistent = !info.groups.empty();
    int64_t total = 0;
    if (consistent) {
        for (const auto & g : info.groups) {
            if (g.physical_cpu_ids.empty()) {
                consistent = false;
                break;
            }
            for (int32_t id : g.physical_cpu_ids) {
                if (id < 0 || !seen.insert(id).second) {
                    consistent = false;
                    break;
                }
                ++total;
            }
            if (!consistent) {
                break;
            }
        }
    }
    if (!consistent || total != info.n_physical_cores || (int64_t) seen.size() != info.n_physical_cores) {
        plan.reason = "group data does not cleanly partition the physical cores -- leaving "
                      "placement unchanged (never trust an ambiguous grouping)";
        return plan;
    }

    if (info.groups.size() <= 1) {
        plan.reason = "only one real memory-link/NUMA/cache group detected -- leaving placement "
                      "unchanged (nothing to spread across)";
        return plan;
    }

    if (requested_threads > info.n_physical_cores) {
        // Nothing sane to spread: the caller wants more threads than there are physical cores
        // to place them on (e.g. relying on SMT, or just a config this file wasn't built to
        // reason about). Never guess which logical ids to double up on -- leave placement alone.
        std::ostringstream oss;
        oss << "requested thread count (" << requested_threads << ") exceeds detected physical "
               "cores (" << info.n_physical_cores << ") -- leaving placement unchanged";
        plan.reason = oss.str();
        return plan;
    }

    // >1 real, self-consistent groups, and requested_threads fits within the detected physical
    // cores: pick exactly `requested_threads` ids, round-robin across every group in proportion
    // to each group's real size -- the general shape of "T2" (same thread count as baseline,
    // better placement), not "T7/T8" (more threads than baseline, which this project's own
    // round-9 data shows at real risk of failing the judged-exactness gate purely from the
    // thread-count change itself, independent of placement -- see this file's header note).
    // Round-robin (one id per still-open group per pass) naturally spreads proportionally
    // without forcing an artificial even split when group sizes differ, and degrades gracefully
    // to "use every core in every group" when requested_threads == info.n_physical_cores (the
    // same result the previous version of this file always produced).
    std::vector<size_t> next_idx(info.groups.size(), 0);
    std::vector<int32_t> picked;
    picked.reserve((size_t) requested_threads);
    bool made_progress = true;
    while ((int32_t) picked.size() < requested_threads && made_progress) {
        made_progress = false;
        for (size_t g = 0; g < info.groups.size() && (int32_t) picked.size() < requested_threads; ++g) {
            const auto & ids = info.groups[g].physical_cpu_ids;
            if (next_idx[g] < ids.size()) {
                picked.push_back(ids[next_idx[g]]);
                ++next_idx[g];
                made_progress = true;
            }
        }
    }
    // picked.size() == requested_threads is guaranteed here: requested_threads <=
    // info.n_physical_cores (checked above) == the sum of every group's size, so the round-robin
    // loop can never run out of cores to pick before reaching requested_threads.

    plan.n_threads = requested_threads;
    plan.use_mask  = true;
    plan.strict    = true;
    plan.cpu_ids   = std::move(picked);
    std::ostringstream oss;
    oss << info.groups.size() << " real memory-link groups detected (source: "
        << (info.source.empty() ? "unspecified" : info.source) << "; sizes:";
    for (size_t i = 0; i < info.groups.size(); ++i) {
        oss << (i ? "," : " ") << info.groups[i].physical_cpu_ids.size();
    }
    oss << "), placing the existing " << requested_threads << "-thread count across all of them"
           " round-robin" << (info.smt_detected ? " (SMT siblings excluded)" : "");
    plan.reason = oss.str();
    return plan;
}

// ---------------------------------------------------------------------------------------------
// Layer 1: real hardware query. Windows only (the task this was written for is Windows-
// specific); every other platform gets detected=false below.
// ---------------------------------------------------------------------------------------------

#if defined(_WIN32)

namespace {

// Walks one GetLogicalProcessorInformationEx(rel, ...) result buffer, calling fn(record) for
// each SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX entry. Returns false if the API itself is
// unavailable/fails in any way -- including the very first call returning something other than
// "ok=false, err=ERROR_INSUFFICIENT_BUFFER, size>0" (on this exact AMD 5900X dev machine,
// RelationProcessorDie's first call returns ERROR_GEN_FAILURE instead -- confirmed by direct
// probing while writing this file -- which must NOT be treated as "zero records", it must be
// treated as "this relation is not supported here at all").
template <typename Fn>
bool for_each_logical_processor_info(LOGICAL_PROCESSOR_RELATIONSHIP rel, Fn && fn) {
    DWORD size = 0;
    if (GetLogicalProcessorInformationEx(rel, nullptr, &size) || GetLastError() != ERROR_INSUFFICIENT_BUFFER
            || size == 0) {
        return false;
    }
    std::vector<char> buf(size);
    if (!GetLogicalProcessorInformationEx(rel, reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()),
                                           &size)) {
        return false;
    }
    DWORD remaining = size;
    auto * info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data());
    while (remaining > 0 && info->Size > 0 && info->Size <= remaining) {
        fn(*info);
        remaining -= info->Size;
        info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(reinterpret_cast<char *>(info)
                                                                           + info->Size);
    }
    return true;
}

// Extracts the bit positions of a GROUP_AFFINITY, but ONLY for Windows processor Group 0.
// Group > 0 means >64 logical CPUs on this machine -- beyond what the existing cpu-mask
// application (ggml_thread_apply_affinity's Windows branch, a single SetThreadAffinityMask
// call) can express at all (it warns and refuses above 64 CPUs). Rather than silently dropping
// those CPUs from consideration (which would look like a smaller, wrong machine), treat it as
// "can't trust this record" and let the caller fall back.
bool collect_group0_bits(const GROUP_AFFINITY & ga, std::vector<int32_t> & out) {
    if (ga.Group != 0) {
        return false;
    }
    for (int b = 0; b < 64; ++b) {
        if (ga.Mask & (static_cast<KAFFINITY>(1) << b)) {
            out.push_back(b);
        }
    }
    return true;
}

// Step 1: physical cores, one representative logical id each (lowest id among SMT siblings).
// Returns false (and leaves outputs untouched) if anything about this query is not clean enough
// to trust: the API call itself failing, any core whose siblings cross a Windows processor
// group boundary (see collect_group0_bits), or finding no cores at all.
bool detect_physical_cores(std::vector<int32_t> & phys_ids, int32_t & n_logical) {
    bool ok     = true;
    n_logical   = 0;
    bool api_ok = for_each_logical_processor_info(RelationProcessorCore,
        [&](const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX & rec) {
            if (rec.Relationship != RelationProcessorCore) {
                return;
            }
            const PROCESSOR_RELATIONSHIP & pr = rec.Processor;
            if (pr.GroupCount != 1) {
                ok = false;
                return;
            }
            std::vector<int32_t> bits;
            if (!collect_group0_bits(pr.GroupMask[0], bits) || bits.empty()) {
                ok = false;
                return;
            }
            n_logical += (int32_t) bits.size();
            phys_ids.push_back(*std::min_element(bits.begin(), bits.end()));
        });
    if (!api_ok || !ok || phys_ids.empty()) {
        return false;
    }
    return true;
}

// Builds candidate memory-link groups from RelationCache: intersects each raw hardware-reported
// cache-sharing mask with our own deduped `phys_set` (so SMT siblings are never double counted
// and every id used is confirmed to be one of our physical-core representatives), keeping only
// the records at the HIGHEST cache Level seen (the true last-level cache -- typically L3, but
// this does not assume L3 specifically exists, in case some CPU's LLC is L2). Returns the groups
// found (possibly empty, possibly a single group, possibly inconsistent -- the caller validates).
std::vector<std::vector<int32_t>> candidate_groups_from_cache(const std::unordered_set<int32_t> & phys_set) {
    std::vector<std::pair<int, std::vector<int32_t>>> levelled; // (Level, ids)
    bool api_ok = for_each_logical_processor_info(RelationCache,
        [&](const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX & rec) {
            if (rec.Relationship != RelationCache) {
                return;
            }
            const CACHE_RELATIONSHIP & c = rec.Cache;
            std::vector<int32_t> bits;
            bool clean;
            if (c.GroupCount <= 1) {
                clean = collect_group0_bits(c.GroupMask, bits);
            } else {
                clean = true;
                for (WORD g = 0; g < c.GroupCount && clean; ++g) {
                    clean = collect_group0_bits(c.GroupMasks[g], bits);
                }
            }
            if (!clean || bits.empty()) {
                return;
            }
            std::vector<int32_t> ids;
            for (int32_t id : bits) {
                if (phys_set.count(id)) {
                    ids.push_back(id);
                }
            }
            if (!ids.empty()) {
                levelled.emplace_back((int) c.Level, std::move(ids));
            }
        });
    if (!api_ok || levelled.empty()) {
        return {};
    }
    int max_level = 0;
    for (const auto & kv : levelled) {
        max_level = std::max(max_level, kv.first);
    }
    std::vector<std::vector<int32_t>> groups;
    for (auto & kv : levelled) {
        if (kv.first == max_level) {
            groups.push_back(std::move(kv.second));
        }
    }
    return groups;
}

std::vector<std::vector<int32_t>> candidate_groups_from_numa(const std::unordered_set<int32_t> & phys_set) {
    std::vector<std::vector<int32_t>> groups;
    bool api_ok = for_each_logical_processor_info(RelationNumaNode,
        [&](const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX & rec) {
            if (rec.Relationship != RelationNumaNode) {
                return;
            }
            const NUMA_NODE_RELATIONSHIP & numa = rec.NumaNode;
            std::vector<int32_t> bits;
            bool clean;
            if (numa.GroupCount <= 1) {
                clean = collect_group0_bits(numa.GroupMask, bits);
            } else {
                clean = true;
                for (WORD g = 0; g < numa.GroupCount && clean; ++g) {
                    clean = collect_group0_bits(numa.GroupMasks[g], bits);
                }
            }
            if (!clean || bits.empty()) {
                return;
            }
            std::vector<int32_t> ids;
            for (int32_t id : bits) {
                if (phys_set.count(id)) {
                    ids.push_back(id);
                }
            }
            if (!ids.empty()) {
                groups.push_back(std::move(ids));
            }
        });
    if (!api_ok) {
        return {};
    }
    return groups;
}

// True if `groups` is an exact partition of `phys_ids` (every id appears in exactly one group,
// every group non-empty, nothing extra). Mirrors the check aidev_topology_plan_from_info() does
// again on its own input -- duplicated intentionally (defense in depth: detect() must not hand
// the planner something that only LOOKS consistent because the planner happens not to check a
// particular corner case).
bool is_exact_partition(const std::vector<std::vector<int32_t>> & groups, const std::vector<int32_t> & phys_ids) {
    if (groups.size() <= 1) {
        return false; // not "invalid", just not a multi-group partition worth using
    }
    std::unordered_set<int32_t> seen;
    size_t total     = 0;
    size_t max_group = 0;
    for (const auto & g : groups) {
        if (g.empty()) {
            return false;
        }
        max_group = std::max(max_group, g.size());
        for (int32_t id : g) {
            if (!seen.insert(id).second) {
                return false;
            }
            ++total;
        }
    }
    if (max_group <= 1) {
        // Every "group" is a single core -- e.g. a degenerate machine whose highest reported
        // cache level is still private per-core. That is not a real memory-link/LLC domain
        // grouping worth pinning around; let the caller treat this the same as "no multi-group
        // signal found" rather than spreading via N singleton groups.
        return false;
    }
    return total == phys_ids.size() && seen.size() == phys_ids.size();
}

} // namespace

aidev_topology_info aidev_topology_detect() {
    aidev_topology_info out;

    std::vector<int32_t> phys_ids;
    int32_t n_logical = 0;
    if (!detect_physical_cores(phys_ids, n_logical)) {
        return out; // detected=false: physical-core query itself was not clean enough to trust
    }

    out.n_physical_cores = (int32_t) phys_ids.size();
    out.n_logical_cores  = n_logical;
    out.smt_detected     = out.n_logical_cores > out.n_physical_cores;

    const std::unordered_set<int32_t> phys_set(phys_ids.begin(), phys_ids.end());

    // Prefer RelationNumaNode when it cleanly partitions the physical cores into >1 group: the
    // most authoritative "separate memory controller" signal on a true multi-socket/NUMA box.
    const std::vector<std::vector<int32_t>> numa_groups = candidate_groups_from_numa(phys_set);
    std::vector<std::vector<int32_t>> chosen;
    std::string source;
    if (is_exact_partition(numa_groups, phys_ids)) {
        chosen = numa_groups;
        source = "numa";
    } else {
        // Fall back to the highest-level RelationCache (last-level-cache) sharing domains: the
        // signal that actually distinguishes AMD CCDs/CCXs when the BIOS/Windows config does
        // not expose them as separate NUMA nodes (measured true on the one dev machine this was
        // verified against -- see aidev-topology.h's header note).
        const std::vector<std::vector<int32_t>> cache_groups = candidate_groups_from_cache(phys_set);
        if (is_exact_partition(cache_groups, phys_ids)) {
            chosen = cache_groups;
            source = "cache-domain";
        }
    }

    if (chosen.empty()) {
        // Neither signal gave a clean multi-group partition -- report ONE group with every
        // physical core. Still detected=true (the physical-core COUNT is trustworthy); the
        // planner's own single-group rule is what actually produces the safe plain-thread-count
        // fallback here, not a special case in this function.
        aidev_topology_group grp;
        grp.physical_cpu_ids = phys_ids;
        out.groups = { grp };
        out.source = "single-group-fallback (no clean multi-group signal from NUMA or cache)";
    } else {
        for (auto & g : chosen) {
            aidev_topology_group grp;
            grp.physical_cpu_ids = std::move(g);
            out.groups.push_back(std::move(grp));
        }
        out.source = source;
    }
    out.detected = true;
    return out;
}

#else // !_WIN32

aidev_topology_info aidev_topology_detect() {
    // Not implemented on this platform -- the task this file was written for is Windows-
    // specific. detected=false means every caller falls back to its own existing default; never
    // guess on a platform this file has not actually verified anything on.
    return aidev_topology_info{};
}

#endif
