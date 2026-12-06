// aidevgenengine: standalone unit test for the "ramtier" piece's policy + ledger logic (no
// model, no ggml, no mmap -- see BRIEF.md's "write a standalone unit test ... if feasible").
// Both headers under test are pure, dependency-free C ported from colibri (Apache-2.0); this
// test only exercises their math, not any of src/aidev-ramtier.cpp's tensor/thread wiring.
#include "testing.h"

#include "../src/aidev-ramtier-ledger.h"
#include "../src/aidev-ramtier-policy.h"

#include <cstdint>
#include <cstdlib>
#include <string>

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

int main(int argc, char ** argv) {
    testing t;

    const char * verbose = getenv("LLAMA_TEST_VERBOSE");
    if (verbose) {
        t.verbose = std::string(verbose) == "1";
    }
    if (argc > 1) {
        t.set_filter(argv[1]);
    }

    t.test("tier_promote_hysteresis",      test_tier_promote_hysteresis);
    t.test("tier_lfru_score",              test_tier_lfru_score);
    t.test("qcp_frequency_and_admission",  test_qcp_frequency_and_admission);
    t.test("ledger_lifecycle",             test_ledger_lifecycle);
    t.test("ledger_repeat_prediction",     test_ledger_repeat_prediction);
    t.test("ledger_resident_filter",       test_ledger_resident_filter);
    t.test("ledger_precision_converges",   test_ledger_precision_converges);
    t.test("ledger_rejects_bad_init",      test_ledger_rejects_bad_init);

    return t.summary();
}
