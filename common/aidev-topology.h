// aidevgenengine: new piece ("topopin"). Generalizes the machine-specific thread-mask setting
// ("T2": `-t 8 --cpu-mask 0x55055 --cpu-strict 1`) proven +3.25% on the round-9/10 dev machine
// (engine/wt-logs/round10_prep/threads_and_pages.md) into a topology-AWARE auto-pinning
// mechanism instead of a hardcoded mask. T2's literal mask is specific to one CPU's layout; the
// underlying PRINCIPLE this file implements is general:
//   - spread worker threads across the machine's real memory-link / last-level-cache / NUMA
//     domains instead of confining them to one (T1, "one CCD only", measured WORSE than the
//     unpinned baseline: -0.71% mean -- see the same doc, section 1);
//   - count physical cores, never logical/SMT-doubled, when deciding which logical ids are even
//     eligible to be picked;
//   - PLACEMENT ONLY -- this file never changes how many threads run, only where they run. The
//     thread COUNT is always whatever the caller already decided (an explicit -t, or this
//     project's own existing default-count logic) and is passed in as `requested_threads`; this
//     file picks `requested_threads` logical-cpu ids spread across the detected groups and
//     nothing else. This is deliberate, and corrects an earlier version of this file that instead
//     scaled n_threads UP to "every physical core": this project's own round-9 screening already
//     measured that shape (T7: -t 12, all cores, +4.94% mean -- better raw number than T2) and
//     also already measured that it FAILS the judged-exactness gate vs the project's 8-thread
//     baseline (same_r9t_T7_vs_T0.json: "differs", 3/8 prompts) -- not because the placement was
//     wrong, but because going from 8 to 12 threads inherently reorders floating-point summation.
//     T2 is the one that stayed exactness-clean, and the one thing T2 did differently from T7/T8
//     is keep the SAME thread count as its baseline and change ONLY placement. This file
//     generalizes T2's actual shape (same count, better placement), not T7/T8's (more threads,
//     better placement, but real exactness risk any time the count itself changes -- on this
//     machine or any other, since more threads always means a different reduction order);
//   - when topology can't be read cleanly, or only one domain exists, or the requested thread
//     count doesn't fit the detected physical-core pool, or anything about the detection is
//     uncertain, fall back to NO mask at all (the caller's thread count is left exactly as it
//     was) -- a wrong guess that pins badly is worse than leaving placement alone. Same "never
//     guess" discipline this file's neighbour (aidev_thread_probe_* in common.cpp, piece C3)
//     already applies to thread COUNT; this file applies the identical discipline to PLACEMENT.
//
// Two layers, split deliberately so the planning logic is unit-testable without touching real
// hardware or GGML:
//   1. aidev_topology_detect() -- queries REAL hardware. Windows only for now (the task this was
//      written for is Windows-specific); any other platform, or any Windows API call that fails,
//      returns something inconsistent, or can't be expressed by the existing single-Windows-
//      -processor-group cpu-mask mechanism (ggml_thread_apply_affinity's own documented 64-CPU
//      cap -- see ggml/src/ggml-cpu/ggml-cpu.c), yields detected=false. NEVER guesses.
//   2. aidev_topology_plan_from_info() -- pure function, no hardware access: turns an
//      aidev_topology_info (real OR a hand-built/mocked one from a unit test) PLUS the thread
//      count already in effect into an optional mask + strict flag for exactly that many
//      threads. tests/test-aidev-topology.cpp drives this directly with SIMULATED topologies and
//      SIMULATED requested-thread counts, for shapes this dev box is not.
//
// Real-hardware finding worth recording here (see this piece's commit message / final report
// for the full probe output): on the one AMD Ryzen 9 5900X dev machine this was verified on,
// RelationProcessorDie is NOT supported by the running Windows build (GetLogicalProcessorInfo-
// -rmationEx returns ERROR_GEN_FAILURE, not ERROR_INSUFFICIENT_BUFFER, on the very first call),
// and RelationNumaNode reports exactly ONE node covering all 24 logical CPUs (this BIOS/Windows
// config does not expose per-CCD NUMA domains). The two real CCDs/memory-link groups only show
// up through RelationCache: two separate Level-3 (last-level-cache) sharing domains of 12
// logical CPUs (6 physical cores) each -- the hardware fact that the CCDs' L3 slices are private,
// not shared across the Infinity Fabric link. So this file tries, in order, whichever relation
// actually yields a clean multi-group partition on the running machine: RelationNumaNode first
// (the most authoritative signal on a true multi-socket/NUMA box), then the highest-level
// RelationCache domain (the signal that actually works for this single-socket, multi-CCD AMD
// box, and generalizes to any CPU whose last-level cache is split into private slices). Fed 8 as
// the requested thread count (this project's own historical baseline on this machine) against
// those two real 6-core groups, the round-robin placement below computes logical ids
// {0,2,4,6,12,14,16,18} -- bit-for-bit T2's own mask (0x55055), via genuine computation, not
// hardcoding.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

// One real memory-link / NUMA / last-level-cache domain: the logical-CPU ids of its physical
// cores, ONE id per physical core (SMT siblings already excluded by whoever built this --
// aidev_topology_detect() picks the lowest sibling id per core). Order is whatever the source
// reported; callers must not assume it is sorted.
struct aidev_topology_group {
    std::vector<int32_t> physical_cpu_ids;
};

// Raw topology facts: either real (aidev_topology_detect()) or fabricated for a unit test.
struct aidev_topology_info {
    bool    detected         = false; // false: caller must not act on the rest of this struct
    int32_t n_logical_cores  = 0;     // total logical processors the OS reports
    int32_t n_physical_cores = 0;     // total physical cores == sum of every group's size
    bool    smt_detected     = false; // n_logical_cores > n_physical_cores
    // Memory-link/NUMA/last-level-cache domains. size==1 means only one such domain was found
    // (or the machine genuinely has only one) -- aidev_topology_plan_from_info() treats that the
    // same as "no grouping worth acting on". A real aidev_topology_detect() result always
    // partitions the physical cores exactly (every id in exactly one group); a hand-built test
    // fixture that does NOT partition cleanly is treated as inconsistent, not trusted.
    std::vector<aidev_topology_group> groups;
    std::string source; // human-readable note on where `groups` came from (e.g. "numa",
                         // "cache-domain(level=3)", "single-group-fallback"); informational only.
};

// Optional CPU affinity mask + strict flag, computed FROM an aidev_topology_info (real or
// simulated) for a FIXED, already-decided thread count (`requested_threads`, passed into
// aidev_topology_plan_from_info() -- see that function). This struct never changes a thread
// count; it only ever says where to put the threads the caller already has.
// use_mask=false means: change nothing, no mask, no strict placement -- the safe choice whenever
// grouping is ambiguous, absent, internally inconsistent, or `requested_threads` does not fit
// what was detected.
struct aidev_topology_plan {
    int32_t              n_threads = 0;     // echoes `requested_threads` back when use_mask is
                                             // true, purely for logging/tests -- this file never
                                             // computes or changes this value itself. 0 means
                                             // "nothing usable" (topology not detected, or
                                             // requested_threads was itself <= 0): caller must
                                             // not act on cpu_ids/strict below.
    bool                 use_mask  = false;
    std::vector<int32_t> cpu_ids;           // exactly `requested_threads` logical CPU ids to pin
                                             // to, spread across the detected groups; meaningful
                                             // only if use_mask.
    bool                 strict    = false; // meaningful only if use_mask
    std::string          reason;            // short human-readable explanation, for one log line
};

// Queries REAL hardware topology. Windows: GetLogicalProcessorInformationEx. Any other
// platform, or any Windows API failure / inconsistency / anything this file cannot express
// through the existing single-Windows-processor-group cpu-mask mechanism: returns
// detected=false (never guesses; see file header).
aidev_topology_info aidev_topology_detect();

// Pure planning step -- see file header. Never touches hardware; safe to call from a unit test
// with a hand-built aidev_topology_info. Also re-validates `info.groups` itself (a partition of
// exactly `info.n_physical_cores` distinct ids, no overlaps, no empty group) before trusting it
// -- a caller-supplied info is not assumed correct just because detected==true.
//
// `requested_threads` is the thread count ALREADY in effect (an explicit -t the user passed, or
// whatever this project's own existing default/probe logic already picked) -- this function
// never invents or changes it. It picks that many logical-cpu ids, round-robin across every
// detected group in proportion to each group's real size (so a 2-group machine with groups of
// 6 and 6, asked for 8 threads, gets 4 from each -- not all 12, and not an artificial forced
// 50/50 when group sizes are uneven). Falls back to use_mask=false (no change at all) if:
// topology wasn't detected, there's only one group, the groups don't cleanly partition the
// physical cores, or requested_threads is <= 0 or bigger than the total physical cores detected
// (nothing sane to spread in that case -- never guess).
aidev_topology_plan aidev_topology_plan_from_info(const aidev_topology_info & info, int32_t requested_threads);
