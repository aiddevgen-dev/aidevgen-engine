// aidevgenengine "dldprofile" piece. See dld-profiles.h for the purpose; this file only holds the table of
// known profiles and the function that applies one of them.

#include "dld-profiles.h"

#include "common.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>

namespace {

struct aidev_dld_profile {
    const char * name;
    int          experts;         // routed experts per token, trunk layers 0-39
    int          mtp_experts;     // routed experts per token, MTP layer 40 (4 for every profile but extra_fast)
    const char * skip_layers;     // AIDEV_DLD_SKIP_LAYERS value
    bool         head_shortlist;  // AIDEV_DLD_HEAD_SHORTLIST value
    bool         cpu_step;        // CPU speed-up (common_params::dld_cpu_step): off only for exact, the reference
    int          chat_bits;       // precision of the chat memory (common_params::dld_chat_bits): 16 only for exact, else 4
    const char * warning;         // empty for the quality-gated profiles
};

// Values copied verbatim from runs/v4/qwen4/opt/abliterated/prune_L19/dld_profiles.json's "profiles" object
// (fields "moe" expanded back to its {experts},{mtp_experts}, "skip", "head_shortlist"), speed order.
// Not from that file: the cpu_step and chat_bits columns, and exact_fast, which is exact with the CPU speed-up and the
// small chat memory. The launcher's table (aidev-profiles.inc) has the same two columns, the test compares them.
const aidev_dld_profile k_dld_profiles[] = {
    { "exact",      8, 4, "", false, false, 16, "" },
    { "exact_fast", 8, 4, "", false, true,   4, "" },
    { "high",       6, 4, "", false, true,   4, "" },
    { "balanced",   5, 4, "", false, true,   4, "" },
    { "fast",       4, 4, "", false, true,   4,
      "fast has not cleared a measured quality gate (KL 0.341, above the balanced gate; accuracy run "
      "incomplete) -- use only within the accepted loss budget" },
    { "faster",     3, 4, "", true,  true,   4,
      "faster only clears a smoke-test gate (9/12 prompts, no loops; KL 0.445), not a measured quality gate" },
    { "turbo",      2, 4, "9,12", true, true, 4,
      "turbo only clears a smoke-test gate (10/12 prompts, no loops; KL 0.725), not a measured quality gate" },
    { "turbo_plus", 2, 4, "7,9,12,34", true, true, 4,
      "turbo_plus is only mostly usable (9/12 prompts, no loops; KL 0.867) -- expect some degraded replies" },
    { "extra_fast", 2, 2, "4,7,9,10,12,13,16,19,20,21,22,23,27,28,30,32,34,38", true, true, 4,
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
    // only noted here: -ctk, -ctv and -fa may still follow on the command line, see aidev_dld_apply_chat_bits
    params.dld_profile   = entry->name;
    params.dld_chat_bits = entry->chat_bits;

    warning_or_error = entry->warning;
    return true;
}

std::string aidev_dld_apply_chat_bits(common_params & params, bool other_card, bool heads_fit) {
    const int bits = params.dld_chat_bits;
    if (bits == 0) {
        return "";
    }

    const std::string wanted = std::to_string(bits) + " bit";
    const std::string kept   = "chat memory stays at 16 bit, not the " + wanted + " of --dld-profile " + params.dld_profile + ": ";

    std::string line;
    if (params.cache_type_given) {
        line = "chat memory as given with -ctk / -ctv, not the " + wanted + " of --dld-profile " + params.dld_profile;
    } else if (bits == 16) {
        line = "chat memory at 16 bit, set by --dld-profile " + params.dld_profile;
    } else if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_DISABLED) {
        line = kept + "-fa off was given";
    } else if (other_card) {
        line = kept + "the graphics card is not an NVIDIA card";
    } else if (!heads_fit) {
        line = kept + "this model cannot store it smaller";
    } else {
        // flash attention is needed for it and needs no option: left at auto, the context turns it on
        params.cache_type_k = GGML_TYPE_Q4_0;
        params.cache_type_v = GGML_TYPE_Q4_0;
        line = "chat memory at " + wanted + ", set by --dld-profile " + params.dld_profile;
    }

    return "aidev: " + line + " (keys " + ggml_type_name(params.cache_type_k) + ", values " + ggml_type_name(params.cache_type_v) + ")";
}

bool aidev_dld_other_card(const std::vector<aidev_dld_card> & cards, bool named) {
    std::vector<aidev_dld_card> used;
    for (const auto & card : cards) {
        const bool listed = std::any_of(used.begin(), used.end(), [&](const aidev_dld_card & u) { return !card.id.empty() && u.id == card.id; });
        if (named || (!card.integrated && !listed)) {
            used.push_back(card);
        }
    }
    if (used.empty()) {
        // only integrated ones, or none: those of the first backend that has one
        for (const auto & card : cards) {
            if (card.backend == cards.front().backend) {
                used.push_back(card);
            }
        }
    }
    return std::any_of(used.begin(), used.end(), [](const aidev_dld_card & card) { return card.backend != "CUDA"; });
}

bool aidev_dld_uses_other_card(const common_params & params) {
    const bool named = !params.devices.empty(); // "-dev none" is a list with nothing in it

    std::vector<ggml_backend_dev_t> devs = params.devices;
    if (!named) {
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            devs.push_back(ggml_backend_dev_get(i));
        }
    }

    std::vector<aidev_dld_card> cards;
    for (ggml_backend_dev_t dev : devs) {
        if (dev == nullptr) {
            continue; // the end mark of params.devices
        }
        const auto type = ggml_backend_dev_type(dev);
        if (type == GGML_BACKEND_DEVICE_TYPE_CPU || type == GGML_BACKEND_DEVICE_TYPE_ACCEL) {
            continue;
        }
        ggml_backend_dev_props props;
        ggml_backend_dev_get_props(dev, &props);

        aidev_dld_card card;
        card.backend    = ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev));
        card.id         = props.device_id != nullptr ? props.device_id : "";
        card.integrated = type == GGML_BACKEND_DEVICE_TYPE_IGPU;
        cards.push_back(card);
    }
    return aidev_dld_other_card(cards, named);
}
