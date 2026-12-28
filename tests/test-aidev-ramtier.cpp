// aidevgenengine: standalone unit test for the "ramtier" piece's policy + ledger logic (no
// model, no ggml, no mmap, so the policy/ledger/residency logic is exercised directly).
// The policy/ledger headers under test are pure, dependency-free C ported from colibri
// (Apache-2.0); aidev-ramtier-residency.h is new (not ported) but was deliberately factored out
// of src/aidev-ramtier.cpp's tensor/thread wiring so its (layer, expert) byte accounting and
// eviction/prefetch-planning decisions -- the exact logic the review-fix round's bug was in --
// are exercised here too, for real, without needing ggml/mmap/platform headers.
#include "testing.h"

#include "../src/aidev-ramtier-ledger.h"
#include "../src/aidev-ramtier-policy.h"
#include "../src/aidev-ramtier-request.h"
#include "../src/aidev-ramtier-residency.h"
#include "../src/aidev-ramtier.h"
#include "../src/llama-mmap.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

static void test_tier_promote_hysteresis(testing & t) {
    // threshold = cold + cold/4 + 4 (aidev-ramtier-policy.h, ported from colibri c/tier.h)
    t.assert_true("clearly hotter promotes",      aidev_tier_should_promote(100, 10));
    t.assert_true("just over threshold promotes", aidev_tier_should_promote(17, 10)); // 10+2+4=16 < 17
    t.assert_true("within margin does not promote", !aidev_tier_should_promote(16, 10)); // 16 == threshold, not '>'
    t.assert_true("equal heat does not promote",  !aidev_tier_should_promote(10, 10));
}

static void test_tier_lfru_score(testing & t) {
    // age 0 -> recent = 255; heat packed in the high bits, recency in the low byte
    const uint64_t s_fresh = aidev_tier_lfru_score(/*heat=*/5, /*last=*/100, /*clock=*/100);
    const uint64_t expect_fresh = (5ull << 8) | 255ull;
    t.assert_equal("fresh touch scores heat<<8 | 255", expect_fresh, s_fresh);

    // far enough in the past -> recent saturates to 0, score is just heat<<8
    const uint64_t s_stale = aidev_tier_lfru_score(/*heat=*/5, /*last=*/0, /*clock=*/1000);
    const uint64_t expect_stale = 5ull << 8;
    t.assert_equal("stale touch scores heat<<8", expect_stale, s_stale);

    const uint32_t expect_decay = 5u;
    t.assert_equal("decay halves heat", expect_decay, aidev_tier_decay_value(10));
}

static void test_qcp_frequency_and_admission(testing & t) {
    AidevQcpPolicy p;
    t.assert_true("qcp_init succeeds", aidev_qcp_init(&p, /*key_count=*/8, /*age_interval=*/4) != 0);

    // key 0 touched far more often than key 1 across the same epochs
    for (int i = 0; i < 40; ++i) { aidev_qcp_touch(&p, 0, 1); if (i % 5 == 0) { aidev_qcp_touch(&p, 1, 1); } }

    const uint32_t s0 = aidev_qcp_score(&p, 0);
    const uint32_t s1 = aidev_qcp_score(&p, 1);
    t.assert_true("hotter key scores higher", s0 > s1);
    t.assert_true("hotter key admits over colder", aidev_qcp_admit(&p, 0, 1) != 0);
    t.assert_true("colder key does not admit over hotter", aidev_qcp_admit(&p, 1, 0) == 0);
    t.assert_true("a key does not admit over itself (strictly greater required)", aidev_qcp_admit(&p, 0, 0) == 0);

    // out-of-range keys are refused, not undefined behaviour
    const uint32_t expect_oor = 0u;
    t.assert_equal("score of an out-of-range key is 0", expect_oor, aidev_qcp_score(&p, 999));
    t.assert_true("admit refuses an out-of-range candidate", aidev_qcp_admit(&p, 999, 1) == 0);

    aidev_qcp_free(&p);
    t.assert_true("free clears the history pointer", p.history == nullptr);
}

static void test_ledger_lifecycle(testing & t) {
    ExpertLedger el;
    t.assert_true("el_init succeeds", el_init(&el, /*layers=*/4, /*topk=*/4, /*window=*/8, /*floor=*/0.10f) != 0);
    t.assert_true("el_init turns the ledger on", el.on != 0);

    int out[EL_CAND];
    // no history yet (last[] is all -1): nothing to repeat, el_plan proposes nothing
    const int n0 = el_plan(&el, /*layer=*/0, nullptr, 0, nullptr, nullptr, out, EL_CAND);
    t.assert_equal("no candidates before any resolve", 0, n0);

    el_free(&el);
    t.assert_true("free turns the ledger off", el.on == 0);
}

// a layer's experts were {3, 7} last token; with no router prediction (EL_ROUTER unused in this
// first version -- see aidev-ramtier-ledger.h's header comment) el_plan must offer them again.
static void test_ledger_repeat_prediction(testing & t) {
    ExpertLedger el;
    el_init(&el, /*layers=*/2, /*topk=*/4, /*window=*/8, /*floor=*/0.10f);

    const int chosen[] = { 3, 7 };
    el_resolve(&el, /*layer=*/1, chosen, 2); // no pending plan yet: only updates last[1]

    int out[EL_CAND];
    const int n = el_plan(&el, /*layer=*/1, nullptr, 0, nullptr, nullptr, out, EL_CAND);
    t.assert_equal("repeat source proposes both previously-chosen experts", 2, n);

    bool has3 = false, has7 = false;
    for (int i = 0; i < n; ++i) {
        has3 |= out[i] == 3;
        has7 |= out[i] == 7;
    }
    t.assert_true("proposes expert 3", has3);
    t.assert_true("proposes expert 7", has7);

    // a different layer has no history of its own
    const int n_other = el_plan(&el, /*layer=*/0, nullptr, 0, nullptr, nullptr, out, EL_CAND);
    t.assert_equal("an unrelated layer has nothing to repeat", 0, n_other);

    el_free(&el);
}

static void test_ledger_resident_filter(testing & t) {
    ExpertLedger el;
    el_init(&el, /*layers=*/1, /*topk=*/4, /*window=*/8, /*floor=*/0.10f);

    const int chosen[] = { 3, 7 };
    el_resolve(&el, 0, chosen, 2);

    // pretend expert 7 is already resident: el_plan must skip it and keep offering 3
    auto resident_cb = [](void * ctx, int eid) -> int {
        (void) ctx;
        return eid == 7 ? 1 : 0;
    };

    int out[EL_CAND];
    const int n = el_plan(&el, 0, nullptr, 0, resident_cb, nullptr, out, EL_CAND);
    t.assert_equal("resident expert filtered out, only the miss remains", 1, n);
    t.assert_equal("the remaining candidate is the non-resident expert", 3, out[0]);

    el_free(&el);
}

// plan -> resolve, repeated: when the repeat prediction keeps being right, its tracked
// precision (hit/seen) should climb well above the window's starting prior of 0.5.
static void test_ledger_precision_converges(testing & t) {
    ExpertLedger el;
    el_init(&el, /*layers=*/1, /*topk=*/4, /*window=*/8, /*floor=*/0.10f);

    const int chosen[] = { 3, 7 };
    int out[EL_CAND];

    for (int round = 0; round < 25; ++round) {
        el_plan(&el, 0, nullptr, 0, nullptr, nullptr, out, EL_CAND); // may be 0 on round 0
        el_resolve(&el, 0, chosen, 2);
    }

    const float p_rank0 = el_p(&el, EL_REPEAT, 0);
    t.assert_true("repeat precision at rank 0 converges above the 0.5 prior", p_rank0 > 0.85f);
    t.assert_true("repeat precision is a probability", p_rank0 <= 1.0f);

    // a floor above the converged precision should starve el_plan even with strong history
    ExpertLedger el_strict;
    el_init(&el_strict, /*layers=*/1, /*topk=*/4, /*window=*/8, /*floor=*/0.99f);
    for (int round = 0; round < 25; ++round) {
        el_plan(&el_strict, 0, nullptr, 0, nullptr, nullptr, out, EL_CAND);
        el_resolve(&el_strict, 0, chosen, 2);
    }
    const int n_strict = el_plan(&el_strict, 0, nullptr, 0, nullptr, nullptr, out, EL_CAND);
    t.assert_equal("an unreachable floor keeps el_plan from proposing anything", 0, n_strict);
    el_free(&el_strict);

    el_free(&el);
}

static void test_ledger_rejects_bad_init(testing & t) {
    ExpertLedger el;
    t.assert_true("zero layers is refused", el_init(&el, 0, 4, 8, 0.1f) == 0);

    ExpertLedger el2;
    t.assert_true("zero topk is refused", el_init(&el2, 4, 0, 8, 0.1f) == 0);
}

// ---------------------------------------------------------------------------------------------
// residency_tracker (aidev-ramtier-residency.h): review-fix regression coverage. Before the fix,
// every key started "hot" without resident_bytes_ seeded to match, so evict_if_over_budget()'s
// resident_bytes_ > budget_bytes_ guard was always false (eviction never ran) and plan_prefetch's
// residency callback always reported every expert resident (C2 prefetch always planned nothing).
// Starting cold (this file's init()) keeps the two in sync from the first touch, so both of
// these now fire for real -- the three cases below are exactly what a reviewer asked this suite
// to cover.
// ---------------------------------------------------------------------------------------------

static void test_residency_fresh_layer_starts_cold(testing & t) {
    aidev_ramtier::residency_tracker rt;
    t.assert_true("init succeeds", rt.init(/*n_layer=*/1, /*n_expert=*/4, /*topk=*/2));
    rt.register_layer(0, /*bytes_per_expert=*/1000);

    t.assert_true("a never-touched expert is not hot", !rt.is_hot(0, 0));
    const size_t expect_zero = 0;
    t.assert_equal("resident bytes start at zero, matching the cold default", expect_zero, rt.resident_bytes());

    const int ids[] = { 0 };
    const auto promoted = rt.touch(0, ids, 1);
    t.assert_equal("the first touch of an expert promotes it", (size_t) 1, promoted.size());
    t.assert_true("a touched expert becomes hot", rt.is_hot(0, 0));
    const size_t expect_bytes = 1000;
    t.assert_equal("promoting one expert grows resident bytes by its byte cost", expect_bytes, rt.resident_bytes());
}

static void test_residency_budget_smaller_than_total_evicts(testing & t) {
    aidev_ramtier::residency_tracker rt;
    t.assert_true("init succeeds", rt.init(/*n_layer=*/2, /*n_expert=*/4, /*topk=*/2));

    const size_t bytes_per_expert = 1000;
    rt.register_layer(0, bytes_per_expert);
    rt.register_layer(1, bytes_per_expert);

    // A budget well under "every expert at both layers resident" (2 * 4 * 1000 = 8000 bytes).
    rt.set_budget_bytes(2500);

    const int ids_l0a[] = { 0, 1 };
    const int ids_l1a[] = { 2, 3 };
    const int ids_l0b[] = { 2, 3 };
    rt.touch(0, ids_l0a, 2);
    rt.touch(1, ids_l1a, 2);
    rt.touch(0, ids_l0b, 2); // now 6 distinct (layer, expert) keys are hot = 6000 bytes

    t.assert_true("resident bytes exceed the budget before eviction runs",
                  rt.resident_bytes() > rt.budget_bytes());

    const auto evicted = rt.evict_if_over_budget();
    t.assert_true("a budget smaller than the total causes evictions", !evicted.empty());
    t.assert_true("resident bytes fall back to at most budget + one expert",
                  rt.resident_bytes() <= rt.budget_bytes() + bytes_per_expert);
    for (const auto & ev : evicted) {
        t.assert_true("an evicted key is no longer reported hot", !rt.is_hot(ev.il, ev.e));
    }
}

static void test_residency_resident_bytes_bounded_over_many_rounds(testing & t) {
    aidev_ramtier::residency_tracker rt;
    const int64_t n_expert = 16;
    t.assert_true("init succeeds", rt.init(/*n_layer=*/1, n_expert, /*topk=*/4));

    const size_t bytes_per_expert = 500;
    rt.register_layer(0, bytes_per_expert);
    rt.set_budget_bytes(2000); // room for about 4 experts at once

    for (int round = 0; round < 50; ++round) {
        const int e0 = round % (int) n_expert;
        const int e1 = (round * 7 + 3) % (int) n_expert;
        const int ids[] = { e0, e1 };
        rt.touch(0, ids, 2);
        rt.evict_if_over_budget();
        t.assert_true("resident bytes never exceed budget + one expert, any round",
                       rt.resident_bytes() <= rt.budget_bytes() + bytes_per_expert);
    }
}

static void test_residency_prefetch_plan_nonempty_when_cold(testing & t) {
    aidev_ramtier::residency_tracker rt;
    t.assert_true("init succeeds", rt.init(/*n_layer=*/2, /*n_expert=*/8, /*topk=*/4));
    rt.register_layer(0, 1000);
    rt.register_layer(1, 1000);

    // Layer 1 "chose" experts {2, 5} last token; nothing has actually been touched/prefetched
    // yet, so both are still cold -- matches a freshly loaded model under the review fix.
    const int chosen[] = { 2, 5 };
    rt.resolve(1, chosen, 2);

    int out[EL_CAND];
    const int n = rt.plan_prefetch(1, out, EL_CAND);
    t.assert_true("prefetch plan is non-empty when the predicted experts are cold", n > 0);

    bool has2 = false, has5 = false;
    for (int i = 0; i < n; ++i) { has2 |= out[i] == 2; has5 |= out[i] == 5; }
    t.assert_true("plan includes the cold predicted expert 2", has2);
    t.assert_true("plan includes the cold predicted expert 5", has5);

    // Mark one candidate resident (as if a prior prefetch/touch already brought it in): the plan
    // must narrow to only the expert still actually cold.
    rt.mark_prefetched(1, 2);
    const int n2 = rt.plan_prefetch(1, out, EL_CAND);
    t.assert_equal("once one candidate is hot, only the still-cold one remains", 1, n2);
    t.assert_equal("the remaining candidate is the still-cold expert", 5, out[0]);
}

static void test_residency_reset_allows_reinit_for_new_model(testing & t) {
    aidev_ramtier::residency_tracker rt;
    t.assert_true("first init succeeds", rt.init(2, 4, 2));
    t.assert_true("a second init without reset is refused (first call wins)", !rt.init(2, 4, 2));

    rt.register_layer(0, 1000);
    const int ids[] = { 0, 1 };
    rt.touch(0, ids, 2);
    t.assert_true("some bytes are resident before reset", rt.resident_bytes() > 0);

    rt.reset();
    t.assert_true("reset drops initialization", !rt.initialized());
    const size_t expect_zero = 0;
    t.assert_equal("reset clears resident bytes", expect_zero, rt.resident_bytes());

    // Simulates the model-identity guard in aidev-ramtier.cpp: after a detected model swap, the
    // tracker must be able to start completely clean for the new model's shape.
    t.assert_true("init succeeds again after reset, as for a newly loaded model", rt.init(3, 8, 2));
    t.assert_true("a freshly re-initialized layer starts cold", !rt.is_hot(0, 0));
}

// ---------------------------------------------------------------------------------------------
// The new low-memory mode's engine-side pieces. auto_budget_
// bytes()/floor_counts_tensor()/should_prefetch_whole_file() are pure functions (plain numbers
// in, plain numbers/bools out) tested directly with no env var, model, ggml, or mmap required --
// same spirit as the residency_tracker tests above. lock_range_best_effort()/lock_floor_ranges()
// exercise real aidev-ramtier.cpp code too, but through the lock_ops test seam (plain function
// pointers, no captures -- coordination with the fakes below happens through file-scope statics,
// not lambda captures) instead of the real Win32 APIs, which cannot be made to fail to order.
// ---------------------------------------------------------------------------------------------

namespace {

size_t gib(double g) {
    return (size_t) (g * (double) (1ull << 30));
}

bool within_1mib(size_t actual, double expected_gib) {
    const double expected_bytes = expected_gib * (double) (1ull << 30);
    const double diff = std::fabs((double) actual - expected_bytes);
    return diff <= (double) (1ull << 20);
}

// Scratch state for the lock_ops fakes below: aidev_ramtier::lock_ops is plain function
// pointers (no captures allowed), so the fakes coordinate through these file-scope statics.
int    g_lock_calls     = 0;
int    g_lock_fail_until = 0; // fail the first N calls, succeed from call N+1 onward
const void * g_last_lock_ptr = nullptr; // the range the last fake "VirtualLock" call was given
size_t g_last_lock_len  = 0;
size_t g_ws_min = 100, g_ws_max = 200; // baseline starting working-set numbers
size_t g_ws_set_min = 0, g_ws_set_max = 0; // last values the fake "SetProcessWorkingSetSize" saw
// Fix round 1: fake_get_working_set() now returns this simulated *current* state (updated by
// fake_set_working_set() on a simulated-success call) instead of always echoing the g_ws_min/
// g_ws_max baseline -- needed so release_range_for_testing()'s symmetric-shrink path (which reads
// "current", subtracts, and writes back) round-trips correctly in a test, the same way it would
// against the real Win32 calls.
size_t g_ws_current_min = 100, g_ws_current_max = 200;
int    g_get_ws_calls = 0;
int    g_set_ws_calls = 0;
bool   g_get_ws_result = true;
bool   g_set_ws_result = true;
size_t g_total_ram = 0;                     // what the fake total RAM call reports, 0 = unknown
size_t g_ws_refuse_max_above = (size_t) -1; // fake_set_working_set() refuses a larger maximum

void reset_fake_lock_state() {
    g_lock_calls = 0;
    g_lock_fail_until = 0;
    g_last_lock_ptr = nullptr;
    g_last_lock_len = 0;
    g_ws_min = 100; g_ws_max = 200;
    g_ws_current_min = g_ws_min; g_ws_current_max = g_ws_max;
    g_ws_set_min = 0; g_ws_set_max = 0;
    g_get_ws_calls = 0;
    g_set_ws_calls = 0;
    g_get_ws_result = true;
    g_set_ws_result = true;
    g_total_ram = gib(16);
    g_ws_refuse_max_above = (size_t) -1;
}

size_t fake_total_ram() {
    return g_total_ram;
}

bool fake_lock(void * ptr, size_t len) {
    ++g_lock_calls;
    g_last_lock_ptr = ptr;
    g_last_lock_len = len;
    return g_lock_calls > g_lock_fail_until;
}

bool fake_get_working_set(size_t * mn, size_t * mx) {
    ++g_get_ws_calls;
    if (!g_get_ws_result) {
        return false;
    }
    *mn = g_ws_current_min;
    *mx = g_ws_current_max;
    return true;
}

bool fake_set_working_set(size_t mn, size_t mx) {
    ++g_set_ws_calls;
    g_ws_set_min = mn;
    g_ws_set_max = mx;
    const bool ok = g_set_ws_result && mx <= g_ws_refuse_max_above;
    if (ok) {
        g_ws_current_min = mn;
        g_ws_current_max = mx;
    }
    return ok;
}

} // namespace

static void test_auto_budget_tester_16gb(testing & t) {
    const size_t budget = aidev_ramtier::auto_budget_bytes(gib(16), gib(10.7), gib(0.3), 0, gib(1.7));
    t.assert_true("16 GiB box, tight on available RAM, lands within 1 MiB of the hand-worked value",
                  within_1mib(budget, 9.264));
}

static void test_auto_budget_64gb_idle(testing & t) {
    const size_t budget = aidev_ramtier::auto_budget_bytes(gib(64), gib(2), gib(58), 0, gib(1.7));
    t.assert_true("64 GiB idle box lands within 1 MiB of the hand-worked value",
                  within_1mib(budget, 49.5));
}

static void test_auto_budget_job_cap(testing & t) {
    const size_t budget = aidev_ramtier::auto_budget_bytes(gib(64), gib(2), gib(58), gib(16), gib(1.7));
    t.assert_true("a tight job-object working-set cap wins the min() over total/avail",
                  within_1mib(budget, 14.3));
}

static void test_auto_budget_other_apps_open(testing & t) {
    const size_t budget = aidev_ramtier::auto_budget_bytes(gib(16), gib(2), gib(6), 0, gib(1.7));
    t.assert_true("16 GiB box with other apps open lands within 1 MiB of the hand-worked value",
                  within_1mib(budget, 5.58));
}

static void test_auto_budget_avail_unknown(testing & t) {
    const size_t budget = aidev_ramtier::auto_budget_bytes(gib(16), gib(2), 0, 0, gib(1.7));
    t.assert_true("avail=0 (unknown) drops the rss+avail*0.88 term entirely, not just its avail half",
                  within_1mib(budget, 10.3));
}

static void test_auto_budget_floor_too_big(testing & t) {
    const size_t budget = aidev_ramtier::auto_budget_bytes(gib(8), gib(1), gib(1), 0, gib(6));
    const size_t expect_min_expert_budget = 256ull << 20; // MIN_EXPERT_BUDGET_BYTES, aidev-ramtier.cpp
    t.assert_equal("a floor bigger than the naive budget clamps to the 256 MiB expert-budget floor",
                   expect_min_expert_budget, budget);
}

static void test_auto_budget_unknown(testing & t) {
    const size_t budget = aidev_ramtier::auto_budget_bytes(0, gib(2), 0, 0, gib(1.7));
    t.assert_equal("total_ram, avail and ws_cap all unknown fails open to SIZE_MAX",
                   (size_t) SIZE_MAX, budget);
}

// In a container sysinfo() shows the host's RAM: the cgroup memory limit bounds it (made-up cgroup folders).
static void test_container_memory_limit(testing & t) {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() /
        ("aidev-ramtier-cgroup-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    // the folder with this one file (none: nullptr), asked about a host with 64 GiB
    auto limited = [&](const char * file, const char * text) {
        fs::remove_all(dir);
        fs::create_directories(dir / "memory");
        if (file != nullptr) {
            std::ofstream(dir / file) << text;
        }
        return aidev_ramtier::limited_total_ram(gib(64), dir.string());
    };
    t.assert_equal("no files: the host's RAM", gib(64), limited(nullptr, ""));
    t.assert_equal("memory.max max", gib(64), limited("memory.max", "max\n"));
    t.assert_equal("memory.max 16 GiB", gib(16), limited("memory.max", "17179869184\n"));
    t.assert_equal("version 1: 16 GiB", gib(16), limited("memory/memory.limit_in_bytes", "17179869184\n"));
    t.assert_equal("version 1: no limit is a huge number", gib(64),
                   limited("memory/memory.limit_in_bytes", "9223372036854771712\n"));
    t.assert_equal("garbage", gib(64), limited("memory.max", "banana\n"));
    t.assert_equal("zero", gib(64), limited("memory.max", "0\n"));
    t.assert_equal("more than the host has", gib(64), limited("memory.max", "137438953472\n"));
    t.assert_equal("host unknown stays unknown", (size_t) 0, aidev_ramtier::limited_total_ram(0, dir.string()));
    fs::remove_all(dir);
}

// Row-lookup tables are never floor, whatever the lazy mode (this test was
// floor_skips_lazy_tensors, when the per-layer table only left the floor with lazy mode on).
static void test_floor_skips_row_lookup_tables(testing & t) {
    t.assert_true("per_layer_token_embd.weight is never floor (model with its own output head)",
                  !aidev_ramtier::floor_counts_tensor("per_layer_token_embd.weight", /*token_embd_is_lookup_only=*/true));
    t.assert_true("per_layer_token_embd.weight is never floor (tied output too)",
                  !aidev_ramtier::floor_counts_tensor("per_layer_token_embd.weight", /*token_embd_is_lookup_only=*/false));
    t.assert_true("token_embd.weight is not floor when the model has its own output head",
                  !aidev_ramtier::floor_counts_tensor("token_embd.weight", /*token_embd_is_lookup_only=*/true));
    t.assert_true("token_embd.weight stays floor with a tied output (the output matmul reads all of it)",
                  aidev_ramtier::floor_counts_tensor("token_embd.weight", /*token_embd_is_lookup_only=*/false));
    t.assert_true("an ordinary tensor counts toward the floor",
                  aidev_ramtier::floor_counts_tensor("blk.0.attn_q.weight", /*token_embd_is_lookup_only=*/true));
    t.assert_true("an ordinary tensor counts toward the floor with a tied output too",
                  aidev_ramtier::floor_counts_tensor("blk.0.attn_q.weight", /*token_embd_is_lookup_only=*/false));
    t.assert_true("the output head counts toward the floor",
                  aidev_ramtier::floor_counts_tensor("output.weight", /*token_embd_is_lookup_only=*/true));
    t.assert_true("a routed-expert tensor is never floor",
                  !aidev_ramtier::floor_counts_tensor("blk.0.ffn_up_exps.weight", /*token_embd_is_lookup_only=*/true));
}

static void test_floor_lock_limit_rule(testing & t) {
    t.assert_true("16 GiB box, rss 2, avail 9: min(16 - 4, 2 + 9 x 0.88) - 0.25 = 9.67 GiB",
                  within_1mib(aidev_ramtier::floor_lock_limit_bytes(gib(16), gib(2), gib(9), 0), 9.67));
    t.assert_true("a job-object cap wins the min(): 3 GiB cap on a 64 GiB box -> 2.75 GiB",
                  within_1mib(aidev_ramtier::floor_lock_limit_bytes(gib(64), gib(2), gib(58), gib(3)), 2.75));
    const size_t expect_zero = 0;
    t.assert_equal("total, avail and cap all unknown: lock nothing",
                   expect_zero, aidev_ramtier::floor_lock_limit_bytes(0, gib(2), 0, 0));
    t.assert_equal("a 4 GiB box has nothing beyond the 4 GiB reserve: lock nothing",
                   expect_zero, aidev_ramtier::floor_lock_limit_bytes(gib(4), gib(1), 0, 0));
    t.assert_equal("room for only the 256 MiB expert minimum: lock nothing",
                   expect_zero, aidev_ramtier::floor_lock_limit_bytes(0, 0, 0, 256ull << 20));
}

static void test_prefetch_only_when_it_fits(testing & t) {
    t.assert_true("a model bigger than a known, finite budget skips the whole-file prefetch",
                  !aidev_ramtier::should_prefetch_whole_file(gib(20), gib(9)));
    t.assert_true("a model that fits the budget keeps the whole-file prefetch",
                  aidev_ramtier::should_prefetch_whole_file(gib(20), gib(30)));
    t.assert_true("an unbounded (SIZE_MAX) budget always prefetches the whole file",
                  aidev_ramtier::should_prefetch_whole_file(gib(20), (size_t) SIZE_MAX));
}

static void test_lock_range_retries_working_set_before_failing(testing & t) {
    const aidev_ramtier::lock_ops ops{ fake_lock, fake_get_working_set, fake_set_working_set };
    char dummy[16];

    // Case 1: first lock attempt fails, second succeeds -> overall success, working set grown
    // by len + 1 MiB.
    reset_fake_lock_state();
    g_lock_fail_until = 1;
    aidev_ramtier::set_lock_ops_for_testing(ops);
    const bool ok = aidev_ramtier::lock_range_best_effort(dummy, sizeof(dummy));
    t.assert_true("a lock that fails once then succeeds returns true overall", ok);
    t.assert_equal("the lock was attempted exactly twice", 2, g_lock_calls);
    t.assert_equal("the working set was read exactly once", 1, g_get_ws_calls);
    t.assert_equal("the working set was grown exactly once", 1, g_set_ws_calls);
    const size_t expect_min = g_ws_min + sizeof(dummy) + (1ull << 20);
    const size_t expect_max = g_ws_max + sizeof(dummy) + (1ull << 20);
    t.assert_equal("working-set min grown by len + 1 MiB", expect_min, g_ws_set_min);
    t.assert_equal("working-set max grown by len + 1 MiB", expect_max, g_ws_set_max);

    // Case 2: both attempts fail -> overall failure, still only one retry (two lock calls total).
    reset_fake_lock_state();
    g_lock_fail_until = 99; // always fail
    aidev_ramtier::set_lock_ops_for_testing(ops);
    const bool ok2 = aidev_ramtier::lock_range_best_effort(dummy, sizeof(dummy));
    t.assert_true("a lock that fails both times returns false", !ok2);
    t.assert_equal("still only one retry (two lock calls total)", 2, g_lock_calls);

    aidev_ramtier::set_lock_ops_for_testing(aidev_ramtier::lock_ops{}); // restore production ops
}

static void test_hot_only_when_lock_succeeds(testing & t) {
    aidev_ramtier::residency_tracker rt;
    t.assert_true("init succeeds", rt.init(/*n_layer=*/1, /*n_expert=*/4, /*topk=*/2));
    rt.register_layer(0, /*bytes_per_expert=*/1000);

    const int ids[] = { 0 };
    const auto promoted = rt.touch(0, ids, 1);
    t.assert_equal("the first touch promotes the expert optimistically", (size_t) 1, promoted.size());
    const size_t expect_1000 = 1000;
    t.assert_equal("the optimistic promotion counts the byte cost", expect_1000, rt.resident_bytes());

    // Simulate a failed VirtualLock for this expert: aidev-ramtier.cpp's lock_newly_promoted()
    // calls note_lock_result(il, e, false) when every range's lock_range_best_effort() call
    // failed for this expert.
    rt.note_lock_result(0, 0, /*locked=*/false);

    t.assert_true("a lock failure does not demote the expert -- it stays hot (hot-unlocked)",
                  rt.is_hot(0, 0));
    const size_t expect_zero = 0;
    t.assert_equal("a lock failure rolls its byte cost back out of resident_bytes_",
                   expect_zero, rt.resident_bytes());

    // A later touch of the same expert must not re-promote it (already hot) or re-add its bytes.
    const auto promoted_again = rt.touch(0, ids, 1);
    t.assert_true("an already-hot (even if unlocked) expert is not reported as newly promoted again",
                  promoted_again.empty());
    t.assert_equal("resident bytes stay at zero -- the hot-unlocked expert is still not counted",
                   expect_zero, rt.resident_bytes());
}

// Was floor_tensors_locked_unconditionally. The floor lock now has a RAM limit
// (see floor_lock_stays_within_limit below), but it still never consults the expert budget.
static void test_floor_lock_ignores_expert_budget(testing & t) {
    const aidev_ramtier::lock_ops ops{ fake_lock, fake_get_working_set, fake_set_working_set };
    reset_fake_lock_state(); // every lock attempt succeeds immediately (g_lock_fail_until = 0)
    aidev_ramtier::set_lock_ops_for_testing(ops);

    char buf_a[500];
    char buf_b[700];
    aidev_ramtier::register_floor_tensor_range(buf_a, sizeof(buf_a));
    aidev_ramtier::register_floor_tensor_range(buf_b, sizeof(buf_b));

    // lock_floor_ranges() takes no expert-budget input at all (unlike residency_tracker's
    // budget_bytes_/resident_bytes_, exercised by the hot_only_when_lock_succeeds test above) --
    // there is nothing here to set to "256 MiB, no room for experts": a floor that fits the RAM
    // limit is locked whatever the expert budget.
    const size_t locked = aidev_ramtier::lock_floor_ranges(gib(1), /*owner=*/nullptr);
    const size_t expect = sizeof(buf_a) + sizeof(buf_b);
    t.assert_equal("every registered floor range is locked and its bytes counted", expect, locked);
    t.assert_true("a real lock attempt was made for both ranges", g_lock_calls >= 2);

    // The list drains on each call: a second call with nothing newly registered locks nothing.
    const size_t locked_again = aidev_ramtier::lock_floor_ranges(gib(1), /*owner=*/nullptr);
    const size_t expect_zero = 0;
    t.assert_equal("the registered range list is drained after being processed",
                   expect_zero, locked_again);

    aidev_ramtier::set_lock_ops_for_testing(aidev_ramtier::lock_ops{}); // restore production ops
}

static void test_floor_lock_stays_within_limit(testing & t) {
    const aidev_ramtier::lock_ops ops{ fake_lock, fake_get_working_set, fake_set_working_set };
    reset_fake_lock_state();
    aidev_ramtier::set_lock_ops_for_testing(ops);

    char buf_a[500];
    char buf_b[700];
    char buf_c[300];
    aidev_ramtier::register_floor_tensor_range(buf_a, sizeof(buf_a));
    aidev_ramtier::register_floor_tensor_range(buf_b, sizeof(buf_b));
    aidev_ramtier::register_floor_tensor_range(buf_c, sizeof(buf_c));

    // limit 900: a (500) fits; b would make 1200, so it is skipped without a lock attempt; c
    // (300) still fits, for 800 in total
    const size_t locked = aidev_ramtier::lock_floor_ranges(900, /*owner=*/nullptr);
    const size_t expect = sizeof(buf_a) + sizeof(buf_c);
    t.assert_equal("ranges that would cross the limit are skipped, smaller later ones still locked",
                   expect, locked);
    t.assert_equal("no lock attempt for the skipped range", 2, g_lock_calls);

    reset_fake_lock_state();
    aidev_ramtier::register_floor_tensor_range(buf_a, sizeof(buf_a));
    const size_t expect_zero = 0;
    t.assert_equal("a limit of 0 locks nothing", expect_zero, aidev_ramtier::lock_floor_ranges(0, nullptr));
    t.assert_equal("a limit of 0 makes no lock attempt", 0, g_lock_calls);

    aidev_ramtier::set_lock_ops_for_testing(aidev_ramtier::lock_ops{});
}

// A Kiwi-shaped load on a 16 GiB PC in low-memory mode (--lazy-mode off). Before
// the fix the 11.5 GB per-layer table counted as floor: the expert budget collapsed to 256 MiB and
// the floor lock tried to pin ~13 GB.
static void test_kiwi_16gb_floor_and_lock(testing & t) {
    struct tensor_size {
        std::string name;
        size_t      bytes;
    };
    std::vector<tensor_size> tensors;
    tensors.push_back({ "per_layer_token_embd.weight", 11520000000ull }); // the shared second file
    tensors.push_back({ "token_embd.weight", gib(0.4) });
    tensors.push_back({ "output.weight",     gib(0.4) }); // its own output head: token_embd is a lookup
    for (int il = 0; il < 40; ++il) {
        const std::string blk = "blk." + std::to_string(il) + ".";
        tensors.push_back({ blk + "attn_qkv.weight",       gib(1.3 / 40) }); // dense/attention: 1.3 GiB
        tensors.push_back({ blk + "ffn_gate_exps.weight",  gib(0.06) });
        tensors.push_back({ blk + "ffn_up_exps.weight",    gib(0.06) });
        tensors.push_back({ blk + "ffn_down_exps.weight",  gib(0.06) });
    }

    // the floor-sizing pass in llama-model.cpp
    size_t floor = 0;
    for (const auto & ts : tensors) {
        if (aidev_ramtier::floor_counts_tensor(ts.name.c_str(), /*token_embd_is_lookup_only=*/true)) {
            floor += ts.bytes;
        }
    }
    t.assert_true("the floor is the ~1.7 GiB of dense/attention/output, not the 11.5 GB table",
                  within_1mib(floor, 1.7));

    // 16 GiB PC with a browser open: rss 2 GiB, 9 GiB available
    const size_t budget = aidev_ramtier::auto_budget_bytes(gib(16), gib(2), gib(9), 0, floor);
    t.assert_true("expert budget = min(12, 2 + 9 x 0.88) - 1.7 = 8.22 GiB", within_1mib(budget, 8.22));
    t.assert_true("the expert budget is well above the 256 MiB minimum", budget >= gib(4));
    const size_t old_floor = floor + 11520000000ull + gib(0.4); // the pre-fix floor with lazy mode off
    const size_t expect_min_expert_budget = 256ull << 20;
    t.assert_equal("(before the fix: the table counted and the budget collapsed to 256 MiB)",
                   expect_min_expert_budget,
                   aidev_ramtier::auto_budget_bytes(gib(16), gib(2), gib(9), 0, old_floor));

    // the floor lock: register what llama-model.cpp registers, lock under the RAM limit. The fake
    // lock never dereferences a pointer, so fake addresses stand in for the 11.5 GB mapping.
    const aidev_ramtier::lock_ops ops{ fake_lock, fake_get_working_set, fake_set_working_set };
    reset_fake_lock_state();
    aidev_ramtier::set_lock_ops_for_testing(ops);
    auto fake_ptr = [](size_t i) { return (const void *) (uintptr_t) ((i + 1) * 0x100000u); };

    const size_t limit = aidev_ramtier::floor_lock_limit_bytes(gib(16), gib(2), gib(9), 0);
    for (size_t i = 0; i < tensors.size(); ++i) {
        if (aidev_ramtier::floor_counts_tensor(tensors[i].name.c_str(), true)) {
            aidev_ramtier::register_floor_tensor_range(fake_ptr(i), tensors[i].bytes);
        }
    }
    const size_t locked = aidev_ramtier::lock_floor_ranges(limit, /*owner=*/nullptr);
    t.assert_equal("the whole ~1.7 GiB floor is locked", floor, locked);
    t.assert_true("the floor lock stays within the RAM limit", locked <= limit);

    // Safety net: even if the table were registered (and token_embd with it), a tighter PC
    // (6 GiB available -> limit min(12, 2 + 5.28) - 0.25 = 7.03 GiB) never locks past the limit:
    // the table is skipped and the rest is still locked.
    reset_fake_lock_state();
    const size_t tight_limit = aidev_ramtier::floor_lock_limit_bytes(gib(16), gib(2), gib(6), 0);
    t.assert_true("tight 16 GiB PC: limit 7.03 GiB", within_1mib(tight_limit, 7.03));
    size_t non_expert = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
        if (aidev_ramtier::floor_counts_tensor(tensors[i].name.c_str(), true) ||
            tensors[i].name == "per_layer_token_embd.weight" || tensors[i].name == "token_embd.weight") {
            aidev_ramtier::register_floor_tensor_range(fake_ptr(i), tensors[i].bytes);
            non_expert += tensors[i].bytes;
        }
    }
    const size_t locked_tight = aidev_ramtier::lock_floor_ranges(tight_limit, nullptr);
    t.assert_true("the lock never passes the limit", locked_tight <= tight_limit);
    t.assert_equal("only the 11.5 GB table is left unlocked", non_expert - 11520000000ull, locked_tight);

    aidev_ramtier::set_lock_ops_for_testing(aidev_ramtier::lock_ops{});
}

// ---------------------------------------------------------------------------------------------
// Fix round 1 (review): bounded, symmetric Windows working-set growth. set_ws_growth_cap_for_
// testing()/reset_ws_growth_state_for_testing()/release_range_for_testing() exist specifically so
// these two tests can drive lock_range_best_effort()'s growth bookkeeping deterministically --
// the real cap (floor bytes + the current expert budget + 64 MiB) is derived from state gated
// behind AIDEV_RAM_TIER, which this test process never sets (env is read once and cached), so it
// can never be reached from here any other way.
// ---------------------------------------------------------------------------------------------

static void test_working_set_growth_is_capped(testing & t) {
    reset_fake_lock_state();
    aidev_ramtier::reset_ws_growth_state_for_testing();
    g_lock_fail_until = 1000000; // the lock itself never succeeds -- isolates the cap logic
    const aidev_ramtier::lock_ops ops{ fake_lock, fake_get_working_set, fake_set_working_set };
    aidev_ramtier::set_lock_ops_for_testing(ops);

    const size_t one_mib = 1ull << 20;
    // Exactly one growth's worth (len + 1 MiB, for a 1 MiB range) is allowed; the second attempt
    // must be refused before ever calling "SetProcessWorkingSetSize" again.
    aidev_ramtier::set_ws_growth_cap_for_testing(2 * one_mib);

    char dummy = 0; // only its address is used below -- never dereferenced for its value
    const bool ok1 = aidev_ramtier::lock_range_best_effort(&dummy, one_mib);
    t.assert_true("the lock still fails (fake lock never succeeds)", !ok1);
    const int set_calls_after_first = g_set_ws_calls;
    t.assert_equal("the first growth attempt is allowed -- it fits exactly under the cap",
                   1, set_calls_after_first);

    const bool ok2 = aidev_ramtier::lock_range_best_effort(&dummy, one_mib);
    t.assert_true("the lock still fails on the second attempt too", !ok2);
    t.assert_equal("the second growth attempt is refused once the cap is reached -- no further "
                   "SetProcessWorkingSetSize calls", 1, g_set_ws_calls);

    aidev_ramtier::set_ws_growth_cap_for_testing((size_t) SIZE_MAX); // restore production calc
    aidev_ramtier::reset_ws_growth_state_for_testing();
    aidev_ramtier::set_lock_ops_for_testing(aidev_ramtier::lock_ops{});
}

static void test_working_set_shrinks_on_release(testing & t) {
    reset_fake_lock_state();
    aidev_ramtier::reset_ws_growth_state_for_testing();
    g_lock_fail_until = 1; // first attempt fails, second (after growing) succeeds
    aidev_ramtier::set_ws_growth_cap_for_testing((size_t) SIZE_MAX); // not what this test checks
    const aidev_ramtier::lock_ops ops{ fake_lock, fake_get_working_set, fake_set_working_set };
    aidev_ramtier::set_lock_ops_for_testing(ops);

    char dummy = 0; // only its address is used below -- never dereferenced for its value
    const size_t len = 4096;
    const size_t increment = len + (1ull << 20);

    const bool ok = aidev_ramtier::lock_range_best_effort(&dummy, len);
    t.assert_true("the lock succeeds after growing", ok);
    const size_t expect_grown_min = g_ws_min + increment;
    const size_t expect_grown_max = g_ws_max + increment;
    t.assert_equal("the working set grew by len + 1 MiB", expect_grown_min, g_ws_current_min);
    t.assert_equal("the working set grew by len + 1 MiB (max too)", expect_grown_max, g_ws_current_max);

    aidev_ramtier::release_range_for_testing(&dummy, len);
    t.assert_equal("releasing the range shrinks the working set back to baseline (min)",
                   g_ws_min, g_ws_current_min);
    t.assert_equal("releasing the range shrinks the working set back to baseline (max)",
                   g_ws_max, g_ws_current_max);

    aidev_ramtier::reset_ws_growth_state_for_testing();
    aidev_ramtier::set_lock_ops_for_testing(aidev_ramtier::lock_ops{});
}

// ---------------------------------------------------------------------------------------------
// llama-server's startup memory check (common/fit.cpp) loads a no_alloc probe of
// the model, builds a graph for it (register_layer() sees null tensor data), and frees it before
// the real load. The real model then locks its floor, and its first graph build sees new tensor
// pointers, so register_layer() resets the tracker. Before the fix that reset restored the
// working-set baseline and undid the real model's floor-lock growth while the floor stayed locked.
// Drives the real ram_tier singleton through the *_for_testing seams (see aidev-ramtier.h).
// ---------------------------------------------------------------------------------------------

static void test_fit_probe_reset_keeps_floor_lock_growth(testing & t) {
    reset_fake_lock_state();
    aidev_ramtier::reset_ws_growth_state_for_testing();
    aidev_ramtier::set_ws_growth_cap_for_testing((size_t) SIZE_MAX);
    g_lock_fail_until = 1; // the floor lock's first try fails; the retry after growing succeeds
    const aidev_ramtier::lock_ops ops{ fake_lock, fake_get_working_set, fake_set_working_set };
    aidev_ramtier::set_lock_ops_for_testing(ops);

    static char probe_model_id, real_model_id, other_model_id; // only their addresses are used
    static char real_experts[4 * 64];
    static char real_floor[4096];
    const size_t increment = sizeof(real_floor) + (1ull << 20);

    // 1. the memory check's no_alloc probe builds a graph: null tensor data
    ggml_tensor probe_up = {};
    probe_up.data  = nullptr;
    probe_up.nb[2] = 64;
    aidev_ramtier::register_layer_for_testing(0, 4, 2, 1, &probe_up, nullptr, nullptr, nullptr);
    // 2. the probe is freed before the real load (~llama_model -> release_model)
    aidev_ramtier::release_model_for_testing(&probe_model_id);

    // 3. the real model loads and locks its floor, growing the working set once
    aidev_ramtier::register_floor_tensor_range(real_floor, sizeof(real_floor));
    const size_t locked = aidev_ramtier::lock_floor_ranges((size_t) SIZE_MAX, &real_model_id);
    t.assert_equal("the real model's floor is locked", sizeof(real_floor), locked);
    t.assert_equal("the floor lock grew the working set by len + 1 MiB",
                   g_ws_min + increment, g_ws_current_min);

    // 4. the real model's first graph build: new tensor pointers -> reset_for_new_model()
    ggml_tensor real_up = {};
    real_up.data  = real_experts;
    real_up.nb[2] = 64;
    aidev_ramtier::register_layer_for_testing(0, 4, 2, 1, &real_up, nullptr, nullptr, nullptr);
    t.assert_equal("the reset keeps the real model's floor-lock growth (min)",
                   g_ws_min + increment, g_ws_current_min);
    t.assert_equal("the reset keeps the real model's floor-lock growth (max)",
                   g_ws_max + increment, g_ws_current_max);

    // 5. tearing down a model that does not own the growth leaves it alone
    aidev_ramtier::release_model_for_testing(&other_model_id);
    t.assert_equal("another model's teardown keeps the growth",
                   g_ws_min + increment, g_ws_current_min);

    // 6. the real model's own teardown restores the baseline
    aidev_ramtier::release_model_for_testing(&real_model_id);
    t.assert_equal("the owner's teardown restores the baseline (min)", g_ws_min, g_ws_current_min);
    t.assert_equal("the owner's teardown restores the baseline (max)", g_ws_max, g_ws_current_max);

    aidev_ramtier::reset_ws_growth_state_for_testing();
    aidev_ramtier::set_lock_ops_for_testing(aidev_ramtier::lock_ops{});
}

// ---------------------------------------------------------------------------------------------
// With AIDEV_EXPERT_PREFETCH=1, a prefetched expert was marked hot and counted
// but never locked, so a correctly predicted expert was never pinned. Now mark_prefetched()
// queues it and harvest() locks it in its single-threaded lock pass; prefetch threads never lock.
// ---------------------------------------------------------------------------------------------

static void test_prefetched_experts_queue_for_lock(testing & t) {
    aidev_ramtier::residency_tracker rt;
    t.assert_true("init succeeds", rt.init(/*n_layer=*/2, /*n_expert=*/8, /*topk=*/2));
    rt.register_layer(0, 1000);
    rt.register_layer(1, 1000);
    rt.set_budget_bytes(1500);

    t.assert_true("nothing is queued at start", !rt.has_pending_locks());
    t.assert_true("a prefetch promotes a cold expert", rt.mark_prefetched(1, 2));
    t.assert_true("... and queues it for the lock pass", rt.has_pending_locks());
    t.assert_true("prefetching an expert that is already hot queues nothing new", !rt.mark_prefetched(1, 2));
    rt.mark_prefetched(0, 5);
    const size_t expect_2000 = 2000;
    t.assert_equal("both prefetched experts are counted", expect_2000, rt.resident_bytes());

    // the demand touch of a correctly predicted expert finds it hot and does not promote it, so
    // the queue is the only way it gets locked
    const int ids[] = { 2 };
    t.assert_true("a demand touch of the prefetched expert does not promote it again",
                  rt.touch(1, ids, 1).empty());

    // over budget: the untouched prefetch (0, 5) is evicted before the lock pass
    const auto evicted = rt.evict_if_over_budget();
    t.assert_true("the untouched prefetched expert is evicted",
                  evicted.size() == 1 && evicted[0].il == 0 && evicted[0].e == 5);

    const auto pending = rt.take_pending_locks();
    t.assert_true("only the still-hot prefetched expert is handed to the lock pass",
                  pending.size() == 1 && pending[0].il == 1 && pending[0].e == 2);
    t.assert_true("the queue is drained", !rt.has_pending_locks() && rt.take_pending_locks().empty());

    // a failed lock rolls the bytes back exactly as for a demand promotion (hot-unlocked)
    rt.note_lock_result(1, 2, /*locked=*/false);
    const size_t expect_zero = 0;
    t.assert_equal("a failed lock rolls the prefetched expert's bytes back", expect_zero, rt.resident_bytes());
    t.assert_true("... and leaves it hot", rt.is_hot(1, 2));

    rt.mark_prefetched(1, 3);
    rt.reset();
    t.assert_true("reset drops the queue", !rt.has_pending_locks());
}

static void test_harvest_locks_prefetched_experts(testing & t) {
    reset_fake_lock_state(); // every lock attempt succeeds at once
    aidev_ramtier::reset_ws_growth_state_for_testing();
    const aidev_ramtier::lock_ops ops{ fake_lock, fake_get_working_set, fake_set_working_set };
    aidev_ramtier::set_lock_ops_for_testing(ops);

    static char experts[4 * 64];
    ggml_tensor up = {};
    up.data  = experts;
    up.nb[2] = 64;
    aidev_ramtier::register_layer_for_testing(0, 4, 2, 1, &up, nullptr, nullptr, nullptr);

    // a prefetch worker finished reading expert 2: marked resident, no lock from that thread
    aidev_ramtier::prefetch_done_for_testing(0, 2);
    t.assert_equal("the prefetch step itself makes no lock attempt", 0, g_lock_calls);

    // the next harvest (one thread, after the graph ran) locks it
    aidev_ramtier::harvest_for_testing();
    t.assert_equal("harvest locks the prefetched expert", 1, g_lock_calls);
    t.assert_true("... at that expert's own byte range",
                  g_last_lock_ptr == (const void *) (experts + 2 * 64) && g_last_lock_len == 64);

    aidev_ramtier::harvest_for_testing();
    t.assert_equal("a later harvest does not lock it again", 1, g_lock_calls);

    aidev_ramtier::release_model_for_testing(nullptr); // stop the singleton's prefetch pool
    aidev_ramtier::reset_ws_growth_state_for_testing();
    aidev_ramtier::set_lock_ops_for_testing(aidev_ramtier::lock_ops{});
}

// --- v1.2.4, SSD side: read-ahead requests -----------------------------------------------------

static void test_distinct_experts_drops_bad_ids(testing & t) {
    // 0x3f800000 is the float 1.0, what a later node of the graph may have written over an id
    const int32_t ids[] = { 7, 3, 7, -1, 256, 0x3f800000, 0, 3 };
    const std::vector<int> got = aidev_ramtier::distinct_experts(ids, 8, 256);
    t.assert_true("different valid ids, ascending", got == std::vector<int>({ 0, 3, 7 }));
    t.assert_true("no ids, no experts", aidev_ramtier::distinct_experts(ids, 0, 256).empty());
}

static void test_requests_hold_at_most_24_pieces(testing & t) {
    const size_t page = 4096, stride = 430080;
    const std::vector<aidev_ramtier::piece_source> three = {
        { 0x10000000, stride, 256 }, {}, { 0x20000000, stride, 256 }, { 0x30000000, stride, 256 } }; // {} = a tensor this layout does not have
    auto first_n = [](int n) { std::vector<int> e; for (int i = 0; i < n; ++i) { e.push_back(i * 3); } return e; };

    t.assert_true("nothing missing, no request", aidev_ramtier::group_requests(three, {}, page).empty());

    const auto one = aidev_ramtier::group_requests(three, first_n(8), page);
    t.assert_equal("8 experts in 3 tensors are 1 request", (size_t) 1, one.size());
    t.assert_equal("... of 24 pieces", (size_t) 24, one[0].size());

    const auto two = aidev_ramtier::group_requests(three, first_n(9), page);
    t.assert_equal("the 9th expert starts a second request", (size_t) 2, two.size());
    t.assert_equal("... with its 3 pieces", (size_t) 3, two[1].size());

    size_t pieces = 0, biggest = 0;
    for (const auto & r : aidev_ramtier::group_requests(three, first_n(85), page)) {
        pieces += r.size();
        biggest = std::max(biggest, r.size());
    }
    t.assert_equal("85 experts: every piece is asked for once", (size_t) 85 * 3, pieces);
    t.assert_equal("... never more than 24 in one request", (size_t) 24, biggest);

    t.assert_true("an expert the tensors do not have gives no request",
                  aidev_ramtier::group_requests(three, { -1, 256, 0x3f800000 }, page).empty());
}

static void test_request_ranges_aligned_and_inside_mapping(testing & t) {
    const size_t page = 4096, stride = 5000; // neither the tensor nor its experts start on a page
    const uintptr_t map = 0x7f0000000000ull;
    const size_t map_size = 13 * 4096 + 100; // the file ends inside its last page
    const int64_t n = 8;
    const uintptr_t base = map + map_size - (size_t) n * stride; // the tensor is the last thing in the file
    const uintptr_t map_end = map + (map_size + page - 1) / page * page;

    bool aligned = true, inside = true, covers = true;
    int e = 0;
    for (const auto & r : aidev_ramtier::group_requests({ { base, stride, n } }, { 0, 1, 2, 3, 4, 5, 6, 7 }, page)) {
        for (const auto & p : r) {
            aligned = aligned && p.addr % page == 0 && p.size % page == 0 && p.size > 0;
            inside  = inside && p.addr >= map && p.addr + p.size <= map_end;
            covers  = covers && p.addr <= base + (size_t) e * stride && p.addr + p.size >= base + (size_t) (e + 1) * stride;
            ++e;
        }
    }
    t.assert_equal("one range per expert", (int) n, e);
    t.assert_true("ranges start and end on a page", aligned);
    t.assert_true("ranges stay inside the mapping", inside);
    t.assert_true("ranges cover the whole expert", covers);
}

// The cause of the refused read-ahead calls, and its repair, on a real graph over a real file mapping: the ids
// tensor of a layer is given to later nodes, the copy keep_ids() makes is not, and the request for the layer's
// missing experts goes to the system without a refusal and without changing a result.
static void test_kept_ids_survive_the_graph(testing & t) {
    const int64_t n_expert = 64, n_used = 8, n_tok = 2, n_embd = 32, n_ff = 32;
    const size_t tensor_bytes = (size_t) (n_embd * n_ff * n_expert) * sizeof(float);

    FILE * fp = std::tmpfile();
    t.assert_true("temp file", fp != nullptr);
    if (!fp) {
        return;
    }
    std::vector<float> weights(tensor_bytes / sizeof(float) * 3);
    for (size_t i = 0; i < weights.size(); ++i) {
        weights[i] = (float) (i % 251) * 0.01f - 1.0f;
    }
    fwrite(weights.data(), sizeof(float), weights.size(), fp);
    fflush(fp);

    ggml_backend_load_all();
    ggml_backend_t backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    t.assert_true("CPU backend", backend != nullptr);
    if (!backend) {
        fclose(fp);
        return;
    }
    {
        llama_file file(fp);
        llama_mmap map(&file, /*prefetch=*/0);
        ggml_backend_buffer_t wbuf = ggml_backend_cpu_buffer_from_ptr(map.addr(), map.size());

        ggml_init_params ip = { ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, /*no_alloc=*/true };
        std::vector<float> result[2];
        std::vector<int32_t> expect;
        for (int with = 0; with < 2; ++with) { // without and with the two nodes
            ggml_context * ctx = ggml_init(ip);
            ggml_tensor * w[3];
            for (int i = 0; i < 3; ++i) {
                w[i] = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, n_ff, n_expert);
                ggml_backend_tensor_alloc(wbuf, w[i], (char *) map.addr() + (size_t) i * tensor_bytes);
            }
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_tensor * logits = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_expert, n_tok);
            ggml_tensor * x      = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, 1, n_tok);
            ggml_set_input(logits);
            ggml_set_input(x);
            ggml_tensor * sel  = ggml_argsort_top_k(ctx, ggml_soft_max(ctx, logits), (int) n_used);
            ggml_build_forward_expand(gf, sel);
            ggml_tensor * kept = sel;
            if (with) {
                aidev_ramtier::register_layer_for_testing(0, n_expert, (int) n_used, 1, w[0], w[1], w[2], nullptr);
                kept = aidev_ramtier::keep_ids_for_testing(ctx, gf, 0, sel, w[2]);
            }
            ggml_tensor * out = nullptr;
            for (int i = 0; i < 3; ++i) {
                ggml_tensor * y = ggml_mul_mat_id(ctx, w[i], x, sel);
                out = out ? ggml_add(ctx, out, y) : y;
            }
            ggml_set_output(out);
            ggml_build_forward_expand(gf, out);
            // later nodes, all alive until the end: they get the memory of what is no longer needed
            for (int i = 0; i < 12; ++i) {
                ggml_tensor * late = ggml_scale(ctx, logits, 0.5f + (float) i);
                ggml_set_output(late);
                ggml_build_forward_expand(gf, late);
            }

            ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
            t.assert_true("graph allocates", ggml_gallocr_alloc_graph(galloc, gf));
            std::vector<float> lv((size_t) (n_expert * n_tok)), xv((size_t) (n_embd * n_tok));
            expect.clear();
            for (int64_t tok = 0; tok < n_tok; ++tok) {
                for (int64_t e = 0; e < n_expert; ++e) {
                    lv[(size_t) (tok * n_expert + e)] = (float) ((e * 37 + tok * 11) % n_expert); // a different value for each expert
                }
                for (int64_t r = 0; r < n_used; ++r) {
                    for (int64_t e = 0; e < n_expert; ++e) {
                        if (lv[(size_t) (tok * n_expert + e)] == (float) (n_expert - 1 - r)) {
                            expect.push_back((int32_t) e);
                        }
                    }
                }
            }
            for (size_t i = 0; i < xv.size(); ++i) {
                xv[i] = (float) (i % 7) - 3.0f;
            }
            ggml_backend_tensor_set(logits, lv.data(), 0, ggml_nbytes(logits));
            ggml_backend_tensor_set(x, xv.data(), 0, ggml_nbytes(x));

            uint64_t req0, calls0, refused0, req1, calls1, refused1;
            aidev_ramtier::read_ahead_counts_for_testing(&req0, &calls0, &refused0);
            t.assert_true("graph runs", ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
            aidev_ramtier::read_ahead_counts_for_testing(&req1, &calls1, &refused1);

            std::vector<int32_t> raw;
            for (int64_t tok = 0; tok < n_tok; ++tok) {
                const int32_t * row = (const int32_t *) ((const char *) sel->data + (size_t) tok * sel->nb[1]);
                raw.insert(raw.end(), row, row + n_used);
            }
            result[with].resize((size_t) ggml_nelements(out));
            ggml_backend_tensor_get(out, result[with].data(), 0, ggml_nbytes(out));

            if (!with) {
                t.assert_true("without the copy, a later node has overwritten the ids", raw != expect);
            } else {
                const int32_t * k = (const int32_t *) kept->data;
                t.assert_true("the kept copy still holds the router's ids", std::vector<int32_t>(k, k + n_used * n_tok) == expect);
                const size_t n_distinct = aidev_ramtier::distinct_experts(expect.data(), expect.size(), n_expert).size();
                t.assert_equal("one request for the layer", (uint64_t) 1, req1 - req0);
                t.assert_equal("... in calls of at most 24 pieces", (uint64_t) ((n_distinct * 3 + 23) / 24), calls1 - calls0);
                t.assert_equal("... none refused", (uint64_t) 0, refused1 - refused0);

                for (int32_t e : expect) {
                    aidev_ramtier::prefetch_done_for_testing(0, e); // all of them are in RAM now
                }
                ggml_backend_tensor_set(logits, lv.data(), 0, ggml_nbytes(logits));
                ggml_backend_tensor_set(x, xv.data(), 0, ggml_nbytes(x));
                ggml_backend_graph_compute(backend, gf);
                aidev_ramtier::read_ahead_counts_for_testing(&req0, &calls0, &refused0);
                t.assert_equal("nothing is asked for when all experts are in RAM", req1, req0);
            }
            ggml_gallocr_free(galloc);
            ggml_free(ctx);
        }
        t.assert_true("same result with and without the nodes", result[0] == result[1]);
        t.assert_true("the mapped bytes are those of the file", memcmp(map.addr(), weights.data(), 3 * tensor_bytes) == 0);
        aidev_ramtier::release_model_for_testing(nullptr);
        ggml_backend_buffer_free(wbuf);
    }
    ggml_backend_free(backend);
    fclose(fp);
}

// ---------------------------------------------------------------------------------------------
// v1.2.6: AIDEV_WS_KEEP_MAX. A working-set maximum below the real working set makes Windows throw all unlocked
// pages out on every call, so with the switch on (the default) the maximum is the total RAM or more and is never
// lowered. The minimum moves as before. The tests above run with the switch off: the calls as before.
// The ranges below start at an odd address: release_range() does a real madvise() on POSIX, which refuses that.
// ---------------------------------------------------------------------------------------------

static const aidev_ramtier::lock_ops g_keep_max_ops{ fake_lock, fake_get_working_set, fake_set_working_set,
                                                     fake_total_ram };

static char g_keep_max_mem[3 * 64 + 1];

static void begin_keep_max_case() {
    reset_fake_lock_state();
    aidev_ramtier::reset_ws_growth_state_for_testing();
    aidev_ramtier::set_ws_growth_cap_for_testing((size_t) SIZE_MAX);
    g_lock_fail_until = 1; // the first try fails, the one after growing succeeds
    aidev_ramtier::set_lock_ops_for_testing(g_keep_max_ops);
}

static void end_keep_max_case() {
    aidev_ramtier::set_ws_growth_cap_for_testing((size_t) SIZE_MAX);
    aidev_ramtier::reset_ws_growth_state_for_testing();
    aidev_ramtier::set_lock_ops_for_testing(aidev_ramtier::lock_ops{});
}

static void test_keep_max_grow_uses_total_ram(testing & t) {
    const size_t len = 16;
    const size_t increment = len + (1ull << 20);

    begin_keep_max_case();
    t.assert_true("locks after growing", aidev_ramtier::lock_range_best_effort(g_keep_max_mem + 1, len));
    t.assert_equal("one call to grow", 1, g_set_ws_calls);
    t.assert_equal("the minimum grows as before", g_ws_min + increment, g_ws_set_min);
    t.assert_equal("the maximum is the total RAM", gib(16), g_ws_set_max);

    begin_keep_max_case();
    g_total_ram = 1000; // smaller than the old maximum plus the growth: the larger of the two
    t.assert_true("locks after growing (small total)", aidev_ramtier::lock_range_best_effort(g_keep_max_mem + 1, len));
    t.assert_equal("one call to grow (small total)", 1, g_set_ws_calls);
    t.assert_equal("the maximum is the old one plus the growth", g_ws_max + increment, g_ws_set_max);
    end_keep_max_case();
}

static void test_keep_max_refused_falls_back(testing & t) {
    const size_t len = 16;
    const size_t increment = len + (1ull << 20);

    begin_keep_max_case();
    g_ws_refuse_max_above = gib(1); // the total RAM is refused, the old value is not
    t.assert_true("locks after the second call", aidev_ramtier::lock_range_best_effort(g_keep_max_mem + 1, len));
    t.assert_equal("two calls: the large maximum, then the values as before", 2, g_set_ws_calls);
    t.assert_equal("the minimum as before", g_ws_min + increment, g_ws_set_min);
    t.assert_equal("the maximum as before", g_ws_max + increment, g_ws_set_max);

    begin_keep_max_case();
    g_set_ws_result = false;
    g_lock_fail_until = 99;
    t.assert_true("both calls refused: not locked", !aidev_ramtier::lock_range_best_effort(g_keep_max_mem + 1, len));
    t.assert_equal("two calls, no third", 2, g_set_ws_calls);
    t.assert_equal("no second lock try without growth", 1, g_lock_calls);
    end_keep_max_case();
}

static void test_keep_max_total_unknown(testing & t) {
    const size_t len = 16;
    const size_t increment = len + (1ull << 20);

    begin_keep_max_case();
    g_total_ram = 0;
    t.assert_true("locks after growing", aidev_ramtier::lock_range_best_effort(g_keep_max_mem + 1, len));
    t.assert_equal("one call", 1, g_set_ws_calls);
    t.assert_equal("the minimum as before", g_ws_min + increment, g_ws_set_min);
    t.assert_equal("the maximum as before", g_ws_max + increment, g_ws_set_max);
    end_keep_max_case();
}

static void test_keep_max_release_never_lowers(testing & t) {
    const size_t len = 16;
    const size_t increment = len + (1ull << 20);

    begin_keep_max_case();
    t.assert_true("locks after growing", aidev_ramtier::lock_range_best_effort(g_keep_max_mem + 1, len));
    aidev_ramtier::release_range_for_testing(g_keep_max_mem + 1, len);
    t.assert_equal("the release makes one call", 2, g_set_ws_calls);
    t.assert_equal("the minimum is back at the baseline", g_ws_min, g_ws_current_min);
    t.assert_equal("the maximum is not lowered", gib(16), g_ws_current_max);

    // a second round, starting from the high maximum: it only goes up
    g_lock_calls = 0;
    t.assert_true("locks after growing again", aidev_ramtier::lock_range_best_effort(g_keep_max_mem + 65, len));
    t.assert_equal("the minimum grows as before", g_ws_min + increment, g_ws_current_min);
    t.assert_equal("the maximum is the old one plus the growth", gib(16) + increment, g_ws_current_max);
    aidev_ramtier::release_range_for_testing(g_keep_max_mem + 65, len);
    t.assert_equal("the minimum is back again", g_ws_min, g_ws_current_min);
    t.assert_equal("the maximum stays", gib(16) + increment, g_ws_current_max);
    end_keep_max_case();
}

static void test_keep_max_restore_never_lowers(testing & t) {
    static char owner_id; // only its address is used
    const size_t len = 16;
    const size_t increment = len + (1ull << 20);

    begin_keep_max_case();
    aidev_ramtier::register_floor_tensor_range(g_keep_max_mem + 1, len);
    t.assert_equal("floor locked", len, aidev_ramtier::lock_floor_ranges((size_t) SIZE_MAX, &owner_id));
    t.assert_equal("grown", g_ws_min + increment, g_ws_current_min);
    aidev_ramtier::release_model_for_testing(&owner_id);
    t.assert_equal("the restore makes one call", 2, g_set_ws_calls);
    t.assert_equal("the minimum is back at the baseline", g_ws_min, g_ws_current_min);
    t.assert_equal("the maximum is not lowered", gib(16), g_ws_current_max);

    // the limits cannot be read at the restore: no call at all
    begin_keep_max_case();
    aidev_ramtier::register_floor_tensor_range(g_keep_max_mem + 1, len);
    t.assert_equal("floor locked again", len, aidev_ramtier::lock_floor_ranges((size_t) SIZE_MAX, &owner_id));
    g_get_ws_result = false;
    aidev_ramtier::release_model_for_testing(&owner_id);
    t.assert_equal("no call to restore", 1, g_set_ws_calls);
    end_keep_max_case();
}

// The growth cap and the bookkeeping (grown bytes, grown ranges) are the same with the switch off and on.
static void test_keep_max_bookkeeping_in_both_states(testing & t) {
    const size_t len = 16;
    char * a = g_keep_max_mem + 1;
    char * b = g_keep_max_mem + 65;
    char * c = g_keep_max_mem + 129;

    for (int keep = 0; keep <= 1; ++keep) {
        aidev_ramtier::set_ws_keep_max_for_testing(keep);
        begin_keep_max_case();
        aidev_ramtier::set_ws_growth_cap_for_testing(len + (1ull << 20)); // room for one growth
        t.assert_true("the first range locks after growing", aidev_ramtier::lock_range_best_effort(a, len));
        g_lock_calls = 0;
        t.assert_true("no room under the cap for a second", !aidev_ramtier::lock_range_best_effort(b, len));
        t.assert_equal("the refused growth makes no call", 1, g_set_ws_calls);

        const int gets = g_get_ws_calls;
        aidev_ramtier::release_range_for_testing(c, len);
        t.assert_equal("releasing a range that never grew reads nothing", gets, g_get_ws_calls);
        t.assert_equal("... and sets nothing", 1, g_set_ws_calls);

        aidev_ramtier::release_range_for_testing(a, len);
        t.assert_equal("the release gives the growth back", 2, g_set_ws_calls);
        t.assert_equal("minimum at the baseline", g_ws_min, g_ws_current_min);
        aidev_ramtier::release_range_for_testing(a, len);
        t.assert_equal("a second release of the same range does nothing", 2, g_set_ws_calls);

        g_lock_calls = 0;
        t.assert_true("the room under the cap is free again", aidev_ramtier::lock_range_best_effort(b, len));
        aidev_ramtier::release_range_for_testing(b, len);
        t.assert_equal("minimum at the baseline again", g_ws_min, g_ws_current_min);
        end_keep_max_case();
    }
    aidev_ramtier::set_ws_keep_max_for_testing(1);
}

// Run the program with AIDEV_WS_KEEP_MAX unset, 1 and 0 to see all three (the switch is read once).
static void test_keep_max_follows_the_switch(testing & t) {
    const char * v = getenv("AIDEV_WS_KEEP_MAX");
    const bool keep = !(v != nullptr && strcmp(v, "0") == 0);

    begin_keep_max_case();
    t.assert_true("locks after growing", aidev_ramtier::lock_range_best_effort(g_keep_max_mem + 1, 16));
    t.assert_equal("the maximum is that of the state the environment names",
                   keep ? gib(16) : g_ws_max + 16 + (1ull << 20), g_ws_set_max);
    end_keep_max_case();
}

int main(int argc, char ** argv) {
    testing t;

    const char * verbose = getenv("LLAMA_TEST_VERBOSE");
    if (verbose) {
        t.verbose = std::string(verbose) == "1";
    }
    if (argc > 1) {
        t.set_filter(argv[1]);
    }

    // up to the v1.2.6 tests: as AIDEV_WS_KEEP_MAX=0, the working-set calls as they were
    aidev_ramtier::set_ws_keep_max_for_testing(0);

    t.test("tier_promote_hysteresis",      test_tier_promote_hysteresis);
    t.test("tier_lfru_score",              test_tier_lfru_score);
    t.test("qcp_frequency_and_admission",  test_qcp_frequency_and_admission);
    t.test("ledger_lifecycle",             test_ledger_lifecycle);
    t.test("ledger_repeat_prediction",     test_ledger_repeat_prediction);
    t.test("ledger_resident_filter",       test_ledger_resident_filter);
    t.test("ledger_precision_converges",   test_ledger_precision_converges);
    t.test("ledger_rejects_bad_init",      test_ledger_rejects_bad_init);

    t.test("residency_fresh_layer_starts_cold",            test_residency_fresh_layer_starts_cold);
    t.test("residency_budget_smaller_than_total_evicts",   test_residency_budget_smaller_than_total_evicts);
    t.test("residency_resident_bytes_bounded_over_rounds", test_residency_resident_bytes_bounded_over_many_rounds);
    t.test("residency_prefetch_plan_nonempty_when_cold",   test_residency_prefetch_plan_nonempty_when_cold);
    t.test("residency_reset_allows_reinit_for_new_model",  test_residency_reset_allows_reinit_for_new_model);

    t.test("auto_budget_tester_16gb",       test_auto_budget_tester_16gb);
    t.test("auto_budget_64gb_idle",         test_auto_budget_64gb_idle);
    t.test("auto_budget_job_cap",           test_auto_budget_job_cap);
    t.test("auto_budget_other_apps_open",   test_auto_budget_other_apps_open);
    t.test("auto_budget_avail_unknown",     test_auto_budget_avail_unknown);
    t.test("auto_budget_floor_too_big",     test_auto_budget_floor_too_big);
    t.test("auto_budget_unknown",           test_auto_budget_unknown);
    t.test("floor_skips_row_lookup_tables", test_floor_skips_row_lookup_tables);
    t.test("floor_lock_limit_rule",         test_floor_lock_limit_rule);
    t.test("prefetch_only_when_it_fits",    test_prefetch_only_when_it_fits);
    t.test("lock_range_retries_working_set_before_failing", test_lock_range_retries_working_set_before_failing);
    t.test("hot_only_when_lock_succeeds",   test_hot_only_when_lock_succeeds);
    t.test("floor_lock_ignores_expert_budget", test_floor_lock_ignores_expert_budget);
    t.test("floor_lock_stays_within_limit", test_floor_lock_stays_within_limit);
    t.test("kiwi_16gb_floor_and_lock",      test_kiwi_16gb_floor_and_lock);
    t.test("working_set_growth_is_capped",  test_working_set_growth_is_capped);
    t.test("working_set_shrinks_on_release", test_working_set_shrinks_on_release);
    t.test("fit_probe_reset_keeps_floor_lock_growth", test_fit_probe_reset_keeps_floor_lock_growth);
    t.test("prefetched_experts_queue_for_lock", test_prefetched_experts_queue_for_lock);
    t.test("harvest_locks_prefetched_experts", test_harvest_locks_prefetched_experts);

    t.test("distinct_experts_drops_bad_ids",      test_distinct_experts_drops_bad_ids);
    t.test("requests_hold_at_most_24_pieces",     test_requests_hold_at_most_24_pieces);
    t.test("request_ranges_aligned_and_inside_mapping", test_request_ranges_aligned_and_inside_mapping);
    t.test("kept_ids_survive_the_graph",          test_kept_ids_survive_the_graph);

    aidev_ramtier::set_ws_keep_max_for_testing(1);
    t.test("container_memory_limit",              test_container_memory_limit);
    t.test("ws_keep_max_grow_uses_total_ram",      test_keep_max_grow_uses_total_ram);
    t.test("ws_keep_max_refused_falls_back",       test_keep_max_refused_falls_back);
    t.test("ws_keep_max_total_unknown",            test_keep_max_total_unknown);
    t.test("ws_keep_max_release_never_lowers",     test_keep_max_release_never_lowers);
    t.test("ws_keep_max_restore_never_lowers",     test_keep_max_restore_never_lowers);
    t.test("ws_keep_max_bookkeeping_both_states",  test_keep_max_bookkeeping_in_both_states);
    // the older working-set tests that do not look at the maximum, again with the switch on
    t.test("working_set_growth_is_capped_keep_max", test_working_set_growth_is_capped);
    t.test("harvest_locks_prefetched_keep_max",     test_harvest_locks_prefetched_experts);

    aidev_ramtier::set_ws_keep_max_for_testing(-1); // from the environment
    t.test("ws_keep_max_follows_the_switch",       test_keep_max_follows_the_switch);

    return t.summary();
}
