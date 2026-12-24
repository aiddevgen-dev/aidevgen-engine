// aidevgenengine "dldprofile" piece. See dld-profiles.h for the purpose; this file only holds the table of
// known profiles and the function that applies one of them.

#include "dld-profiles.h"

#include "common.h"

namespace {

struct aidev_dld_profile {
    const char * name;
    int          experts;         // routed experts per token, trunk layers 0-39
    int          mtp_experts;     // routed experts per token, MTP layer 40 (4 for every profile but extra_fast)
    const char * skip_layers;     // AIDEV_DLD_SKIP_LAYERS value
    bool         head_shortlist;  // AIDEV_DLD_HEAD_SHORTLIST value
    bool         cpu_step;        // CPU speed-up (common_params::dld_cpu_step): off only for exact, the reference
    const char * warning;         // empty for the quality-gated profiles
};

// Values copied verbatim from runs/v4/qwen4/opt/abliterated/prune_L19/dld_profiles.json's "profiles" object
// (fields "moe" expanded back to its {experts},{mtp_experts}, "skip", "head_shortlist"), speed order.
// Not from that file: the cpu_step column, and exact_fast, which is exact with the CPU speed-up.
const aidev_dld_profile k_dld_profiles[] = {
    { "exact",      8, 4, "", false, false, "" },
    { "exact_fast", 8, 4, "", false, true,  "" },
    { "high",       6, 4, "", false, true,  "" },
    { "balanced",   5, 4, "", false, true,  "" },
    { "fast",       4, 4, "", false, true,
      "fast has not cleared a measured quality gate (KL 0.341, above the balanced gate; accuracy run "
      "incomplete) -- use only within the accepted loss budget" },
    { "faster",     3, 4, "", true,  true,
      "faster only clears a smoke-test gate (9/12 prompts, no loops; KL 0.445), not a measured quality gate" },
    { "turbo",      2, 4, "9,12", true, true,
      "turbo only clears a smoke-test gate (10/12 prompts, no loops; KL 0.725), not a measured quality gate" },
    { "turbo_plus", 2, 4, "7,9,12,34", true, true,
      "turbo_plus is only mostly usable (9/12 prompts, no loops; KL 0.867) -- expect some degraded replies" },
    { "extra_fast", 2, 2, "4,7,9,10,12,13,16,19,20,21,22,23,27,28,30,32,34,38", true, true,
      "KNOWN BROKEN: output fails the smoke test entirely (0/12, loops; KL 2.4) -- speed ceiling reference "
      "only, do not use for real output" },
};

} // namespace

bool aidev_dld_apply_profile(const std::string & name, common_params & params, std::string & warning_or_error) {
    const aidev_dld_profile * entry = nullptr;
    for (const auto & p : k_dld_profiles) {
        if (name == p.name) {
            entry = &p;
            break;
        }
    }
    if (entry == nullptr) {
        warning_or_error = "unknown --dld-profile '" + name +
            "' (expected one of: exact, exact_fast, high, balanced, fast, faster, turbo, turbo_plus, extra_fast)";
        return false;
    }

    params.moe_experts_per_layer =
        "0-39:" + std::to_string(entry->experts) + ",40:" + std::to_string(entry->mtp_experts);
    string_parse_kv_override("qwen4exp.expert_weights_norm_topk=int:8", params.kv_overrides);
    common_set_env("AIDEV_DLD_SKIP_LAYERS", entry->skip_layers);
    common_set_env("AIDEV_DLD_HEAD_SHORTLIST", entry->head_shortlist ? "1" : "0");
    // not an env var here: a switch the user set by hand has to stay, see aidev-defaults.cpp
    params.dld_cpu_step = entry->cpu_step;

    warning_or_error = entry->warning;
    return true;
}
