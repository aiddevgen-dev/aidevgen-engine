// aidevgenengine: standalone test for common/aidev-defaults.{h,cpp}.
// Exercises the pure, model-free entry point (aidev_apply_qwen4exp_env_defaults) and the pure
// architecture-string check (aidev_arch_is_qwen4exp) directly -- no GGUF/model loading needed,
// per aidev-defaults.h's own design (see its comment on why the model-aware wrapper is a thin
// 6-line adapter kept out of the testable core). Each test case runs in its own child-process-like
// isolation is NOT needed here since every case explicitly clears the exact env vars it touches
// before and after, so cases can run in one process without leaking state into each other.
//
// MIT License, Copyright (c) 2023-2026 The ggml authors (see LICENSE in the repo root).

#include "aidev-defaults.h"
#include "common.h"
#include "dld-profiles.h"

#include <cstdio>
#include <cstdlib>
#include <vector>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
static void unsetenv_compat(const char * name) { _putenv_s(name, ""); }
#else
static void unsetenv_compat(const char * name) { unsetenv(name); }
#endif

static int g_fail = 0;

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        g_fail++; \
    } \
} while (0)

// The flags this feature defaults on, kept in sync with aidev-defaults.cpp's own lists for the
// purpose of this test (there is no shared header constant -- the production lists are intentionally
// private to the .cpp file; this test's own independent copy is what proves the public contract,
// not an internal implementation detail).
// 16 for every qwen4exp model where AIDEV_KV_LAZY is on by default (Windows), 15 elsewhere:
static const std::vector<const char *> BASE_FLAGS = [] {
    std::vector<const char *> v = {
        "AIDEV_RANGEKERN", "AIDEV_HC_FAST", "AIDEV_FUSED_GATE", "AIDEV_GDN_STATE_DIRECT",
        "AIDEV_SKIP_EMPTY", "AIDEV_SMALLFOLDS", "AIDEV_QSAHOIST", "AIDEV_MASK_SKIP",
        "AIDEV_AUTO_TOPOLOGY", "AIDEV_SPEC_GATE", "AIDEV_EXPERT_CHUNK", "AIDEV_FUSED_GDN",
        "AIDEV_ROWSPLIT", "AIDEV_GRAPH_PLANS", "AIDEV_IDXCACHE_TRIM",
    };
    if (KV_LAZY_DEFAULT) {
        v.push_back("AIDEV_KV_LAZY");
    }
    return v;
}();
// and 7 more only with params.dld_cpu_step: the CPU speed-up and the first saved state
static const std::vector<const char *> NOT_EXACT_FLAGS = {
    "AIDEV_DRAFT_STORE_ONLY", "AIDEV_SAMPLER_COPY_LAZY", "AIDEV_PARTIAL_SORT",
    "AIDEV_QSA_SHARE_ALL", "AIDEV_HEAD_TOP", "AIDEV_HEAD_SCREEN", "AIDEV_CKPT_KEEP_FIRST",
};
static const std::vector<const char *> ALL_FLAGS = [] {
    std::vector<const char *> v = BASE_FLAGS;
    v.insert(v.end(), NOT_EXACT_FLAGS.begin(), NOT_EXACT_FLAGS.end());
    return v;
}();

static const int N_BASE = KV_LAZY_DEFAULT ? 16 : 15;
static const int N_ALL  = N_BASE + 7;

static void clear_all() {
    for (const char * name : ALL_FLAGS) {
        unsetenv_compat(name);
    }
    unsetenv_compat("AIDEV_KV_LAZY"); // not in the list where it is off by default
    unsetenv_compat("AIDEV_SPEC_PMIN_NEXT");
}

static void set_env_to(const char * name, const char * value) {
#if defined(_WIN32)
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

static int count_on(const std::vector<const char *> & names) {
    int n = 0;
    for (const char * name : names) {
        const char * v = getenv(name);
        n += v != nullptr && std::string(v) == "1";
    }
    return n;
}

static bool env_is(const char * name, const char * want) {
    const char * v = getenv(name);
    return v != nullptr && std::string(v) == want;
}

static void test_arch_check() {
    CHECK(aidev_arch_is_qwen4exp("qwen4exp"));
    CHECK(!aidev_arch_is_qwen4exp("llama"));
    CHECK(!aidev_arch_is_qwen4exp("qwen2"));
    CHECK(!aidev_arch_is_qwen4exp(""));
    CHECK(!aidev_arch_is_qwen4exp(nullptr));
}

// The numbers themselves, so that a switch dropped from both lists by mistake is noticed, and the default of
// AIDEV_KV_LAZY per system: on for Windows, V126_LAZY_ON_LINUX for Linux (false = as before v1.2.6), off elsewhere.
static void test_counts() {
#if defined(_WIN32)
    CHECK(KV_LAZY_DEFAULT);
    CHECK(BASE_FLAGS.size() == 16 && ALL_FLAGS.size() == 23);
#elif defined(__linux__)
    CHECK(KV_LAZY_DEFAULT == V126_LAZY_ON_LINUX);
    CHECK((int) BASE_FLAGS.size() == (V126_LAZY_ON_LINUX ? 16 : 15));
    CHECK((int) ALL_FLAGS.size() == (V126_LAZY_ON_LINUX ? 23 : 22));
#else
    CHECK(!KV_LAZY_DEFAULT);
    CHECK(BASE_FLAGS.size() == 15 && ALL_FLAGS.size() == 22);
#endif
    CHECK((int) BASE_FLAGS.size() == N_BASE);
    CHECK((int) ALL_FLAGS.size() == N_ALL);
}

// qwen4exp model, nothing pre-set, no --dld-profile -> the base flags get defaulted to "1", those of the other
// profiles stay off, PMIN_NEXT untouched. With dld_cpu_step all of them get defaulted.
static void test_qwen4exp_no_prior_env() {
    clear_all();

    common_params params;
    params.cpuparams.n_threads = 8;
    CHECK(!params.dld_cpu_step);

    aidev_apply_qwen4exp_env_defaults(params, /*is_qwen4exp=*/true);

    for (const char * name : BASE_FLAGS) {
        CHECK(env_is(name, "1"));
    }
    for (const char * name : NOT_EXACT_FLAGS) {
        CHECK(getenv(name) == nullptr);
    }
    CHECK((getenv("AIDEV_KV_LAZY") != nullptr) == KV_LAZY_DEFAULT);
    CHECK(getenv("AIDEV_SPEC_PMIN_NEXT") == nullptr); // never touched by this feature

    clear_all();
    params.dld_cpu_step = true;

    aidev_apply_qwen4exp_env_defaults(params, /*is_qwen4exp=*/true);

    for (const char * name : ALL_FLAGS) {
        CHECK(env_is(name, "1"));
    }
    CHECK(getenv("AIDEV_SPEC_PMIN_NEXT") == nullptr);

    clear_all();
}

// The profile decides: the base flags (16) for exact and without --dld-profile, 7 more (23) for every other profile.
static void test_profile_decides_cpu_step() {
    const struct { const char * profile; int n_flags; } cases[] = {
        { nullptr, N_BASE }, { "exact", N_BASE }, { "exact_fast", N_ALL }, { "high", N_ALL }, { "balanced", N_ALL },
        { "fast", N_ALL }, { "faster", N_ALL }, { "turbo", N_ALL }, { "turbo_plus", N_ALL }, { "extra_fast", N_ALL },
    };

    for (const auto & c : cases) {
        clear_all();

        common_params params;
        params.cpuparams.n_threads = 8;
        if (c.profile != nullptr) {
            std::string warning_or_error;
            CHECK(aidev_dld_apply_profile(c.profile, params, warning_or_error));
        }

        aidev_apply_qwen4exp_env_defaults(params, /*is_qwen4exp=*/true);

        if (count_on(ALL_FLAGS) != c.n_flags) {
            fprintf(stderr, "FAIL profile %s: %d flag(s) set, want %d\n",
                    c.profile ? c.profile : "(none)", count_on(ALL_FLAGS), c.n_flags);
            g_fail++;
        }
        CHECK(count_on(BASE_FLAGS) == N_BASE);
        CHECK((getenv("AIDEV_CKPT_KEEP_FIRST") != nullptr) == (c.n_flags == N_ALL));
    }

    clear_all();
    unsetenv_compat("AIDEV_DLD_SKIP_LAYERS");
    unsetenv_compat("AIDEV_DLD_HEAD_SHORTLIST");
}

// A switch of the second list that the user set by hand wins in both directions: "0" stays off
// where the profile turns it on, "1" stays on where it does not.
static void test_hand_set_cpu_step_switch_wins() {
    for (const char * hand : NOT_EXACT_FLAGS) {
        for (const bool cpu_step : { true, false }) {
            clear_all();
            set_env_to(hand, cpu_step ? "0" : "1");

            common_params params;
            params.cpuparams.n_threads = 8;
            params.dld_cpu_step = cpu_step;

            aidev_apply_qwen4exp_env_defaults(params, /*is_qwen4exp=*/true);

            CHECK(env_is(hand, cpu_step ? "0" : "1"));
            CHECK(count_on(NOT_EXACT_FLAGS) == (cpu_step ? 6 : 1));
            CHECK(count_on(BASE_FLAGS) == N_BASE);
        }
    }

    clear_all();
}

// AIDEV_KV_LAZY and AIDEV_IDXCACHE_TRIM set by hand win too, with and without the speed-up. AIDEV_KV_LAZY=1 also
// stays on where it is off by default, and any value counts as set by hand.
static void test_hand_set_memory_switch_wins() {
    for (const char * hand : { "AIDEV_KV_LAZY", "AIDEV_IDXCACHE_TRIM" }) {
        for (const char * value : { "0", "1", "2" }) {
            for (const bool cpu_step : { true, false }) {
                clear_all();
                set_env_to(hand, value);

                common_params params;
                params.cpuparams.n_threads = 8;
                params.dld_cpu_step = cpu_step;

                aidev_apply_qwen4exp_env_defaults(params, /*is_qwen4exp=*/true);

                CHECK(env_is(hand, value));
            }
        }
    }

    clear_all();
}

// qwen4exp model, user already set AIDEV_ROWSPLIT=0 explicitly -> stays "0", all the others still
// get defaulted. Explicit user intent (including an explicit "off") always wins.
static void test_explicit_override_wins() {
    clear_all();
    set_env_to("AIDEV_ROWSPLIT", "0");

    common_params params;
    params.cpuparams.n_threads = 8;
    params.dld_cpu_step = true;

    aidev_apply_qwen4exp_env_defaults(params, /*is_qwen4exp=*/true);

    CHECK(env_is("AIDEV_ROWSPLIT", "0")); // untouched, user's explicit "off" preserved
    for (const char * name : ALL_FLAGS) {
        if (std::string(name) == "AIDEV_ROWSPLIT") {
            continue;
        }
        CHECK(env_is(name, "1"));
    }

    clear_all();
}

// non-qwen4exp model -> zero env vars touched, regardless of prior state.
static void test_non_qwen4exp_untouched() {
    clear_all();

    common_params params;
    params.cpuparams.n_threads = 8;
    params.dld_cpu_step = true;

    aidev_apply_qwen4exp_env_defaults(params, /*is_qwen4exp=*/false);

    for (const char * name : ALL_FLAGS) {
        CHECK(getenv(name) == nullptr);
    }
}

// AIDEV_AUTO_TOPOLOGY is special-cased to also mutate cpuparams directly (not just the env var),
// since postprocess_cpu_params() already ran, at CLI-parse time, before this function exists to
// set the env var. Confirm the mask-application path actually runs when nothing else has claimed
// placement, and that it's skipped when the user already gave an explicit --cpu-mask (mask_valid).
static void test_auto_topology_direct_mask() {
    clear_all();

    common_params params;
    params.cpuparams.n_threads = 8;
    params.cpuparams.mask_valid = false;

    aidev_apply_qwen4exp_env_defaults(params, /*is_qwen4exp=*/true);

    CHECK(env_is("AIDEV_AUTO_TOPOLOGY", "1"));
    // Whether mask_valid actually flips to true depends on real hardware topology detection
    // succeeding on the machine running this test (see aidev-topology.h: never guesses, safe
    // no-op fallback if topology can't be read cleanly) -- so this is not asserted either way.
    // What IS asserted: if a mask was NOT applied, cpuparams must be left exactly as it was
    // (still not mask_valid, still the same n_threads) -- no partial/inconsistent state.
    if (!params.cpuparams.mask_valid) {
        CHECK(params.cpuparams.n_threads == 8);
    }

    clear_all();

    // Second run: user already claimed placement explicitly -> the direct-mask path must not run
    // even though AUTO_TOPOLOGY is being defaulted on for the env var itself.
    common_params params2;
    params2.cpuparams.n_threads = 8;
    params2.cpuparams.mask_valid = true;
    params2.cpuparams.strict_cpu = false;

    aidev_apply_qwen4exp_env_defaults(params2, /*is_qwen4exp=*/true);

    CHECK(env_is("AIDEV_AUTO_TOPOLOGY", "1")); // env still defaulted (generic flags loop)
    CHECK(params2.cpuparams.strict_cpu == false); // but direct-mask path did not touch cpuparams

    clear_all();
}

int main() {
    test_arch_check();
    test_counts();
    test_qwen4exp_no_prior_env();
    test_profile_decides_cpu_step();
    test_hand_set_cpu_step_switch_wins();
    test_hand_set_memory_switch_wins();
    test_explicit_override_wins();
    test_non_qwen4exp_untouched();
    test_auto_topology_direct_mask();

    if (g_fail == 0) {
        printf("test-aidev-defaults: all checks passed\n");
        return 0;
    }
    fprintf(stderr, "test-aidev-defaults: %d check(s) FAILED\n", g_fail);
    return 1;
}
