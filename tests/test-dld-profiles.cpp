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
// number of experts per word, the same CPU speed-up column, the same precision of the chat memory. A profile added to
// one and not the other fails here.
struct aidev_launcher_profile_row {
    const char * name;
    int          experts;
    bool         cpu_step;
    int          chat_bits;
};

static const aidev_launcher_profile_row k_launcher_rows[] = {
#define AIDEV_PROFILE(name_, experts_, cpu_step_, offered_, warn_, shown_as_, chat_bits_) { name_, experts_, cpu_step_, chat_bits_ },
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
        if (params.dld_chat_bits != r.chat_bits) {
            std::fprintf(stderr, "[FAIL] launcher profile '%s' says %d bit chat memory, engine sets %d\n", r.name, r.chat_bits, params.dld_chat_bits);
            ok = false;
        }
        if (params.cache_type_k != GGML_TYPE_F16 || params.cache_type_v != GGML_TYPE_F16) {
            std::fprintf(stderr, "[FAIL] profile '%s' changes the precision before all options are read\n", r.name);
            ok = false;
        }
    }
    std::printf("[%s] the launcher's profile list equals the engine's table\n", ok ? "PASS" : "FAIL");
    return ok;
}

// The precision of the chat memory: what the profile sets, and everything that keeps it as it is. Each case runs with
// the profile first and last on the command line, both must give the same.
struct aidev_chat_bits_case {
    const char *             profile;    // nullptr = no --dld-profile
    std::vector<std::string> others;     // the other options
    bool                     other_card; // a card that is not NVIDIA takes part
    bool                     heads_fit;
    ggml_type                want_k;
    ggml_type                want_v;
    const char *             want_line;
};

static bool check_chat_bits() {
    const ggml_type f16 = GGML_TYPE_F16;
    const ggml_type q8  = GGML_TYPE_Q8_0;
    const ggml_type q4  = GGML_TYPE_Q4_0;

    const std::string given  = "aidev: chat memory as given with -ctk / -ctv, not the 4 bit of --dld-profile balanced ";
    const std::string kept   = "aidev: chat memory stays at 16 bit, not the 4 bit of --dld-profile balanced: ";
    const std::string set_4  = "aidev: chat memory at 4 bit, set by --dld-profile balanced (keys q4_0, values q4_0)";
    const std::string set_16 = "aidev: chat memory at 16 bit, set by --dld-profile exact (keys f16, values f16)";

    const std::string given_f16   = given + "(keys f16, values f16)";
    const std::string given_q8    = given + "(keys q8_0, values q8_0)";
    const std::string given_q8_k  = given + "(keys q8_0, values f16)";
    const std::string given_q8_v  = given + "(keys f16, values q8_0)";
    const std::string given_exact = "aidev: chat memory as given with -ctk / -ctv, not the 16 bit of --dld-profile exact (keys q4_0, values q4_0)";
    const std::string fa_off      = kept + "-fa off was given (keys f16, values f16)";
    const std::string other_card  = kept + "the graphics card is not an NVIDIA card (keys f16, values f16)";
    const std::string no_fit      = kept + "this model cannot store it smaller (keys f16, values f16)";

    const std::vector<aidev_chat_bits_case> cases = {
        // the profile alone
        { "balanced", {},                                    false, true,  q4,  q4,  set_4.c_str()       },
        { "exact",    {},                                    false, true,  f16, f16, set_16.c_str()      },
        { "balanced", { "-fa", "on" },                       false, true,  q4,  q4,  set_4.c_str()       },
        { "balanced", { "-fa", "auto" },                     false, true,  q4,  q4,  set_4.c_str()       },
        { "balanced", { "-dev", "none", "-ngl", "0" },       false, true,  q4,  q4,  set_4.c_str()       },
        // given: both stay as they are, f16 counts, and one of the two is enough
        { "balanced", { "-ctk", "f16" },                     false, true,  f16, f16, given_f16.c_str()   },
        { "balanced", { "-ctv", "f16" },                     false, true,  f16, f16, given_f16.c_str()   },
        { "balanced", { "-ctk", "f16", "-ctv", "f16" },      false, true,  f16, f16, given_f16.c_str()   },
        { "balanced", { "-ctk", "q8_0", "-ctv", "q8_0" },    false, true,  q8,  q8,  given_q8.c_str()    },
        { "balanced", { "-ctk", "q8_0" },                    false, true,  q8,  f16, given_q8_k.c_str()  },
        { "balanced", { "-ctv", "q8_0" },                    false, true,  f16, q8,  given_q8_v.c_str()  },
        { "exact",    { "-ctk", "q4_0", "-ctv", "q4_0" },    false, true,  q4,  q4,  given_exact.c_str() },
        // given wins on a card that is not NVIDIA too
        { "balanced", { "-ctk", "q8_0", "-ctv", "q8_0" },    true,  true,  q8,  q8,  given_q8.c_str()    },
        // flash attention off, another card, a model it does not fit
        { "balanced", { "-fa", "off" },                      false, true,  f16, f16, fa_off.c_str()      },
        { "balanced", {},                                    true,  true,  f16, f16, other_card.c_str()  },
        { "balanced", {},                                    false, false, f16, f16, no_fit.c_str()      },
        { "exact",    { "-fa", "off" },                      true,  false, f16, f16, set_16.c_str()      },
        // without a profile nothing happens and nothing is said
        { nullptr,    {},                                    false, true,  f16, f16, ""                  },
        { nullptr,    { "-ctk", "q8_0" },                    false, true,  q8,  f16, ""                  },
        // the drafting context has options of its own, they do not count as given
        { "balanced", { "-ctkd", "q8_0", "-ctvd", "q8_0" },  false, true,  q4,  q4,  set_4.c_str()       },
    };

    bool ok = true;
    for (const auto & c : cases) {
        for (const bool profile_first : { true, false }) {
            std::vector<std::string> args = { "test-dld-profiles" };
            if (!profile_first) {
                args.insert(args.end(), c.others.begin(), c.others.end());
            }
            if (c.profile != nullptr) {
                args.push_back("--dld-profile");
                args.push_back(c.profile);
            }
            if (profile_first) {
                args.insert(args.end(), c.others.begin(), c.others.end());
            }
            std::string shown;
            std::vector<char *> argv;
            for (auto & a : args) {
                argv.push_back(a.data());
                shown += (shown.empty() ? "" : " ") + a;
            }

            common_params params;
            const bool parsed = common_params_parse((int) argv.size(), argv.data(), params, LLAMA_EXAMPLE_SERVER);
            const bool drafts = c.others.size() > 0 && c.others[0] == "-ctkd";
            const ggml_type want_d = drafts ? q8 : f16;

            // twice: a server that slept loads the model again with the same params
            for (int round = 0; round < 2; ++round) {
                const std::string line = aidev_dld_apply_chat_bits(params, c.other_card, c.heads_fit);
                if (!parsed || params.cache_type_k != c.want_k || params.cache_type_v != c.want_v || line != c.want_line ||
                        params.speculative.draft.cache_type_k != want_d || params.speculative.draft.cache_type_v != want_d) {
                    std::fprintf(stderr, "[FAIL] chat-bits: '%s' (other card %d, heads fit %d, round %d): keys %s, values %s, line '%s', "
                                 "want keys %s, values %s, line '%s'\n", shown.c_str(), (int) c.other_card, (int) c.heads_fit, round,
                                 ggml_type_name(params.cache_type_k), ggml_type_name(params.cache_type_v), line.c_str(),
                                 ggml_type_name(c.want_k), ggml_type_name(c.want_v), c.want_line);
                    ok = false;
                }
            }
        }
    }

    // of two profiles the last one decides, in both directions
    for (const bool exact_last : { true, false }) {
        std::vector<std::string> args = {
            "test-dld-profiles", "--dld-profile", exact_last ? "balanced" : "exact", "--dld-profile", exact_last ? "exact" : "balanced",
        };
        std::vector<char *> argv;
        for (auto & a : args) {
            argv.push_back(a.data());
        }
        common_params params;
        const bool        parsed = common_params_parse((int) argv.size(), argv.data(), params, LLAMA_EXAMPLE_SERVER);
        const std::string line   = aidev_dld_apply_chat_bits(params, false, true);
        if (!parsed || params.cache_type_k != (exact_last ? f16 : q4) || line != (exact_last ? set_16 : set_4)) {
            std::fprintf(stderr, "[FAIL] chat-bits: two profiles, the last is %s: line '%s'\n", args.back().c_str(), line.c_str());
            ok = false;
        }
    }

    std::printf("[%s] the profile sets the precision of the chat memory, in any order of the options\n", ok ? "PASS" : "FAIL");
    return ok;
}

// Which cards the engine uses, and whether one of them is not NVIDIA.
static bool check_other_card() {
    const aidev_dld_card cuda   = { "CUDA",   "0000:01:00.0", false };
    const aidev_dld_card cuda_v = { "Vulkan", "0000:01:00.0", false }; // the same card, seen by the Vulkan backend
    const aidev_dld_card amd    = { "Vulkan", "0000:03:00.0", false };
    const aidev_dld_card igpu   = { "Vulkan", "0000:00:02.0", true  };
    const aidev_dld_card no_id  = { "Vulkan", "",             false };
    const aidev_dld_card remote = { "RPC",    "",             false };
    const aidev_dld_card jetson = { "CUDA",   "0000:00:01.0", true  };

    const struct { const char * what; std::vector<aidev_dld_card> cards; bool named; bool want; } cases[] = {
        { "no card",                             {},                       false, false },
        { "-dev none",                           {},                       true,  false },
        { "NVIDIA",                              { cuda },                 false, false },
        { "NVIDIA seen twice, integrated card",  { cuda, cuda_v, igpu },   false, false },
        { "NVIDIA and AMD",                      { cuda, cuda_v, amd },    false, true  },
        { "NVIDIA and a card without an id",     { cuda, no_id },          false, true  },
        { "NVIDIA and another PC",               { remote, cuda },         false, true  },
        { "AMD",                                 { amd },                  false, true  },
        { "only an integrated card",             { igpu },                 false, true  },
        { "only an integrated NVIDIA card",      { jetson, igpu },         false, false },
        { "-dev CUDA0",                          { cuda },                 true,  false },
        { "-dev Vulkan0, which is the NVIDIA",   { cuda_v },               true,  true  },
        { "-dev CUDA0,Vulkan1",                  { cuda, amd },            true,  true  },
        { "-dev with an integrated card",        { cuda, igpu },           true,  true  },
    };

    bool ok = true;
    for (const auto & c : cases) {
        if (aidev_dld_other_card(c.cards, c.named) != c.want) {
            std::fprintf(stderr, "[FAIL] other-card: %s: got %d, want %d\n", c.what, (int) !c.want, (int) c.want);
            ok = false;
        }
    }

    // the cards of this PC do not matter with -dev none
    common_params params;
    params.devices = { nullptr };
    if (aidev_dld_uses_other_card(params)) {
        std::fprintf(stderr, "[FAIL] other-card: -dev none uses a card\n");
        ok = false;
    }

    std::printf("[%s] a card that is not NVIDIA is recognized\n", ok ? "PASS" : "FAIL");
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
    all_ok &= check_chat_bits();
    all_ok &= check_other_card();

    std::printf("\n%s: all --dld-profile checks %s\n", all_ok ? "PASS" : "FAIL", all_ok ? "passed" : "FAILED");
    return all_ok ? 0 : 1;
}
