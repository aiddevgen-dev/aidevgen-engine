// aidevgenengine "dldprofile" piece: standalone test for common/dld-profiles.{h,cpp} and the --dld-profile
// flag it backs in common/arg.cpp. Exercises aidev_dld_apply_profile() directly against a fresh common_params
// for every table entry (no model, no GGML), plus the real CLI parser (common_params_parse, already part of
// llama-common) for the one case that needs it: a later --moe-experts-per-layer on the same command line
// overriding the profile's own setting (Review Focus #1 -- last one wins, no new precedence code).
//
// Deliberately NOT covered here: the dld_profiles.json "all 40 layers skipped" hard-failure boundary
// (src/models/qwen4exp.cpp's aidev_dld_skip_layers(), Review Focus #2 -- GGML_ASSERT(buffer) when a tiny
// graph is actually built). None of this table's skip lists come close to it (extra_fast, the widest, skips
// 18 of 40), and reaching it needs a loadable qwen4exp model graph, which this standalone common/ test does
// not build; left to the model-level verification pass.

#include "dld-profiles.h"

#include "arg.h"
#include "common.h"
#include "llama.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

struct aidev_dld_profile_case {
    const char * name;
    const char * moe_expected;
    const char * skip_expected;
    const char * head_shortlist_expected;
    bool         cpu_step_expected;
    bool         warning_expected_empty;
    bool         warning_expected_broken;
};

// Values copied verbatim from runs/v4/qwen4/opt/abliterated/prune_L19/dld_profiles.json's "profiles" object,
// except the CPU speed-up column (off only for exact) and exact_fast (exact with the CPU speed-up).
static const aidev_dld_profile_case k_cases[] = {
    { "exact",      "0-39:8,40:4", "",                                                   "0", false, true,  false },
    { "exact_fast", "0-39:8,40:4", "",                                                   "0", true,  true,  false },
    { "high",       "0-39:6,40:4", "",                                                   "0", true,  true,  false },
    { "balanced",   "0-39:5,40:4", "",                                                   "0", true,  true,  false },
    { "fast",       "0-39:4,40:4", "",                                                   "0", true,  false, false },
    { "faster",     "0-39:3,40:4", "",                                                   "1", true,  false, false },
    { "turbo",      "0-39:2,40:4", "9,12",                                               "1", true,  false, false },
    { "turbo_plus", "0-39:2,40:4", "7,9,12,34",                                          "1", true,  false, false },
    { "extra_fast", "0-39:2,40:2", "4,7,9,10,12,13,16,19,20,21,22,23,27,28,30,32,34,38", "1", true,  false, true  },
};

static bool check_profile_case(const aidev_dld_profile_case & c) {
    bool ok = true;

    common_params params; // fresh params on every call, per the brief
    std::string warning_or_error;
    const bool applied = aidev_dld_apply_profile(c.name, params, warning_or_error);

    if (!applied) {
        std::fprintf(stderr, "[FAIL] %s: aidev_dld_apply_profile returned false, want true\n", c.name);
        return false;
    }

    if (params.moe_experts_per_layer != c.moe_expected) {
        std::fprintf(stderr, "[FAIL] %s: moe_experts_per_layer = '%s', want '%s'\n",
                      c.name, params.moe_experts_per_layer.c_str(), c.moe_expected);
        ok = false;
    }

    if (params.kv_overrides.size() != 1) {
        std::fprintf(stderr, "[FAIL] %s: kv_overrides has %zu entries, want 1\n",
                      c.name, params.kv_overrides.size());
        ok = false;
    } else {
        const llama_model_kv_override & kv = params.kv_overrides[0];
        if (std::strcmp(kv.key, "qwen4exp.expert_weights_norm_topk") != 0 ||
            kv.tag != LLAMA_KV_OVERRIDE_TYPE_INT || kv.val_i64 != 8) {
            std::fprintf(stderr, "[FAIL] %s: kv_overrides[0] = {key='%s', tag=%d, val_i64=%lld}, want "
                          "{'qwen4exp.expert_weights_norm_topk', INT, 8}\n",
                          c.name, kv.key, (int) kv.tag, (long long) kv.val_i64);
            ok = false;
        }
    }

    const std::string skip = common_get_env("AIDEV_DLD_SKIP_LAYERS");
    if (skip != c.skip_expected) {
        std::fprintf(stderr, "[FAIL] %s: AIDEV_DLD_SKIP_LAYERS = '%s', want '%s'\n",
                      c.name, skip.c_str(), c.skip_expected);
        ok = false;
    }

    const std::string shortlist = common_get_env("AIDEV_DLD_HEAD_SHORTLIST");
    if (shortlist != c.head_shortlist_expected) {
        std::fprintf(stderr, "[FAIL] %s: AIDEV_DLD_HEAD_SHORTLIST = '%s', want '%s'\n",
                      c.name, shortlist.c_str(), c.head_shortlist_expected);
        ok = false;
    }

    if (params.dld_cpu_step != c.cpu_step_expected) {
        std::fprintf(stderr, "[FAIL] %s: dld_cpu_step = %d, want %d\n",
                      c.name, (int) params.dld_cpu_step, (int) c.cpu_step_expected);
        ok = false;
    }

    if (c.warning_expected_empty && !warning_or_error.empty()) {
        std::fprintf(stderr, "[FAIL] %s: warning_or_error = '%s', want empty\n", c.name, warning_or_error.c_str());
        ok = false;
    }
    if (!c.warning_expected_empty && warning_or_error.empty()) {
        std::fprintf(stderr, "[FAIL] %s: warning_or_error is empty, want a caution message\n", c.name);
        ok = false;
    }
    if (c.warning_expected_broken && warning_or_error.find("BROKEN") == std::string::npos) {
        std::fprintf(stderr, "[FAIL] %s: warning_or_error = '%s', want it to contain 'BROKEN'\n",
                      c.name, warning_or_error.c_str());
        ok = false;
    }

    std::printf("[%s] profile '%s'\n", ok ? "PASS" : "FAIL", c.name);
    return ok;
}

static bool check_unknown_name() {
    common_params params;
    std::string warning_or_error;
    const bool applied = aidev_dld_apply_profile("bogus", params, warning_or_error);

    bool ok = true;
    if (applied) {
        std::fprintf(stderr, "[FAIL] unknown-name: aidev_dld_apply_profile returned true, want false\n");
        ok = false;
    }
    if (warning_or_error.empty()) {
        std::fprintf(stderr, "[FAIL] unknown-name: warning_or_error is empty, want an error message\n");
        ok = false;
    }
    for (const auto & c : k_cases) {
        // with the separator in front and behind, so that "exact" is not found inside "exact_fast"
        const std::string list = ", " + warning_or_error.substr(warning_or_error.find(": ") + 2);
        if (list.find(std::string(", ") + c.name + ",") == std::string::npos &&
            list.find(std::string(", ") + c.name + ")") == std::string::npos) {
            std::fprintf(stderr, "[FAIL] unknown-name: the error text does not list '%s': '%s'\n",
                          c.name, warning_or_error.c_str());
            ok = false;
        }
    }
    if (params.dld_cpu_step) {
        std::fprintf(stderr, "[FAIL] unknown-name: dld_cpu_step is set, want off (no partial state)\n");
        ok = false;
    }
    if (!params.moe_experts_per_layer.empty()) {
        std::fprintf(stderr, "[FAIL] unknown-name: moe_experts_per_layer = '%s', want empty (no partial state)\n",
                      params.moe_experts_per_layer.c_str());
        ok = false;
    }
    if (!params.kv_overrides.empty()) {
        std::fprintf(stderr, "[FAIL] unknown-name: kv_overrides has %zu entries, want 0 (no partial state)\n",
                      params.kv_overrides.size());
        ok = false;
    }

    std::printf("[%s] unknown profile name rejected cleanly, no partial state\n", ok ? "PASS" : "FAIL");
    return ok;
}

// CLI-level precedence check (Review Focus #1): --dld-profile sets moe_experts_per_layer, but a later
// --moe-experts-per-layer on the same command line must win -- the same last-one-wins rule as two instances
// of any other flag today, no precedence logic needed in aidev_dld_apply_profile itself.
static bool check_cli_precedence() {
    common_params params;
    std::vector<std::string> args = {
        "test-dld-profiles", "--dld-profile", "exact", "--moe-experts-per-layer", "10-19:3",
    };
    std::vector<char *> argv;
    for (auto & a : args) {
        argv.push_back(a.data());
    }

    // LLAMA_EXAMPLE_SERVER skips the "--model or -hf is required" check (it resolves the model later);
    // --dld-profile and --moe-experts-per-layer are both registered under LLAMA_EXAMPLE_COMMON, which every
    // example inherits, so this still exercises the real flag definitions in common/arg.cpp.
    const bool parsed = common_params_parse((int) argv.size(), argv.data(), params, LLAMA_EXAMPLE_SERVER);

    bool ok = true;
    if (!parsed) {
        std::fprintf(stderr, "[FAIL] cli-precedence: common_params_parse returned false\n");
        ok = false;
    }
    if (params.moe_experts_per_layer != "10-19:3") {
        std::fprintf(stderr, "[FAIL] cli-precedence: moe_experts_per_layer = '%s', want '10-19:3' (the later "
                      "--moe-experts-per-layer should win over --dld-profile's own setting)\n",
                      params.moe_experts_per_layer.c_str());
        ok = false;
    }

    std::printf("[%s] a later --moe-experts-per-layer overrides --dld-profile on the same command line\n",
                ok ? "PASS" : "FAIL");
    return ok;
}

// Without --dld-profile the CPU speed-up is off. With two of them the last one decides it, in both directions.
static bool check_cli_cpu_step() {
    const struct { std::vector<std::string> args; bool cpu_step; } cases[] = {
        { {}, false },
        { { "--dld-profile", "exact_fast" }, true },
        { { "--dld-profile", "balanced", "--dld-profile", "exact" }, false },
        { { "--dld-profile", "exact", "--dld-profile", "balanced" }, true },
    };

    bool ok = true;
    for (const auto & c : cases) {
        common_params params;
        std::vector<std::string> args = { "test-dld-profiles" };
        args.insert(args.end(), c.args.begin(), c.args.end());
        std::vector<char *> argv;
        for (auto & a : args) {
            argv.push_back(a.data());
        }

        if (!common_params_parse((int) argv.size(), argv.data(), params, LLAMA_EXAMPLE_SERVER) ||
            params.dld_cpu_step != c.cpu_step) {
            std::fprintf(stderr, "[FAIL] cli-cpu-step: '%s': dld_cpu_step = %d, want %d\n",
                          c.args.empty() ? "(no --dld-profile)" : c.args.back().c_str(),
                          (int) params.dld_cpu_step, (int) c.cpu_step);
            ok = false;
        }
    }

    std::printf("[%s] the CPU speed-up follows the last --dld-profile, off without one\n", ok ? "PASS" : "FAIL");
    return ok;
}

// The launcher's own list of profiles (common/aidev-profiles.inc: what the help, the screen and --dothemath show,
// and what the plan computes with) must describe the engine's table: same names in the same order, the same
// number of experts per word, the same CPU speed-up column. A profile added to one and not the other fails here.
struct aidev_launcher_profile_row {
    const char * name;
    int          experts;
    bool         cpu_step;
};

static const aidev_launcher_profile_row k_launcher_rows[] = {
#define AIDEV_PROFILE(name_, experts_, cpu_step_, offered_, warn_, shown_as_) { name_, experts_, cpu_step_ },
#include "aidev-profiles.inc"
#undef AIDEV_PROFILE
};

static bool check_launcher_rows() {
    bool ok = true;
    const size_t n_engine   = sizeof(k_cases) / sizeof(k_cases[0]);
    const size_t n_launcher = sizeof(k_launcher_rows) / sizeof(k_launcher_rows[0]);
    if (n_engine != n_launcher) {
        std::fprintf(stderr, "[FAIL] launcher list has %zu profiles, engine table has %zu\n", n_launcher, n_engine);
        ok = false;
    }
    for (size_t i = 0; i < n_launcher; i++) {
        const aidev_launcher_profile_row & r = k_launcher_rows[i];
        if (i < n_engine && std::strcmp(r.name, k_cases[i].name) != 0) {
            std::fprintf(stderr, "[FAIL] profile %zu: launcher list says '%s', engine table says '%s'\n", i, r.name, k_cases[i].name);
            ok = false;
        }
        common_params params;
        std::string   message;
        if (!aidev_dld_apply_profile(r.name, params, message)) {
            std::fprintf(stderr, "[FAIL] launcher profile '%s' is not known to the engine\n", r.name);
            ok = false;
            continue;
        }
        const std::string want = "0-39:" + std::to_string(r.experts) + ",";
        if (params.moe_experts_per_layer.compare(0, want.size(), want) != 0) {
            std::fprintf(stderr, "[FAIL] launcher profile '%s' says %d experts, engine sets '%s'\n", r.name, r.experts, params.moe_experts_per_layer.c_str());
            ok = false;
        }
        if (params.dld_cpu_step != r.cpu_step) {
            std::fprintf(stderr, "[FAIL] launcher profile '%s' says CPU speed-up %d, engine sets %d\n", r.name, (int) r.cpu_step, (int) params.dld_cpu_step);
            ok = false;
        }
    }
    std::printf("[%s] the launcher's profile list equals the engine's table\n", ok ? "PASS" : "FAIL");
    return ok;
}

int main() {
    bool all_ok = true;
    for (const auto & c : k_cases) {
        all_ok &= check_profile_case(c);
    }
    all_ok &= check_launcher_rows();
    all_ok &= check_unknown_name();
    all_ok &= check_cli_precedence();
    all_ok &= check_cli_cpu_step();

    std::printf("\n%s: all --dld-profile checks %s\n", all_ok ? "PASS" : "FAIL", all_ok ? "passed" : "FAILED");
    return all_ok ? 0 : 1;
}
