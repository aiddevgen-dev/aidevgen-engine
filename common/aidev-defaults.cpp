#include "aidev-defaults.h"

#include "aidev-topology.h"
#include "common.h"
#include "gguf.h"
#include "llama.h"
#include "log.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#endif

namespace {

// The 14 flags proven safe/beneficial for this project's own qwen4exp models. Deliberately does
// NOT include AIDEV_SPEC_PMIN_NEXT (measured to help Durian on GPU but hurt Mango/Kiwi/Cherry
// there -- model-dependent, not a safe architecture-wide default) or any debug/diagnostic-only
// AIDEV_* flag (AIDEV_REPACK_IQ/_UNSAFE, AIDEV_OP_TIME/_EVERY_N, AIDEV_LEDGER, AIDEV_THREAD_PROBE,
// AIDEV_TOOL_CHECKPOINTS, AIDEV_ADAPTIVE_PMIN). AIDEV_AUTO_TOPOLOGY is included here too (so it
// still gets the generic "set to 1 if unset" treatment below for anything that reads it as a
// plain getenv), but it ALSO gets special handling further down to apply the mask directly -- see
// the comment by apply_auto_topology_direct().
const char * const AIDEV_QWEN4EXP_BOOL_FLAGS[] = {
    "AIDEV_RANGEKERN",
    "AIDEV_HC_FAST",
    "AIDEV_FUSED_GATE",
    "AIDEV_GDN_STATE_DIRECT",
    "AIDEV_SKIP_EMPTY",
    "AIDEV_SMALLFOLDS",
    "AIDEV_QSAHOIST",
    "AIDEV_MASK_SKIP",
    "AIDEV_AUTO_TOPOLOGY",
    "AIDEV_SPEC_GATE",
    "AIDEV_EXPERT_CHUNK",
    "AIDEV_FUSED_GDN",
    "AIDEV_ROWSPLIT",
    "AIDEV_GRAPH_PLANS",
};
constexpr size_t AIDEV_QWEN4EXP_BOOL_FLAGS_COUNT =
    sizeof(AIDEV_QWEN4EXP_BOOL_FLAGS) / sizeof(AIDEV_QWEN4EXP_BOOL_FLAGS[0]);

// The CPU speed-up, only when the --dld-profile has it (params.dld_cpu_step): every profile but
// exact. Off for exact and without --dld-profile, so that the reference runs the code it always ran.
const char * const AIDEV_QWEN4EXP_CPU_STEP_FLAGS[] = {
    "AIDEV_DRAFT_STORE_ONLY",
    "AIDEV_SAMPLER_COPY_LAZY",
    "AIDEV_PARTIAL_SORT",
    "AIDEV_QSA_SHARE_ALL",
    "AIDEV_HEAD_TOP",
    "AIDEV_HEAD_SCREEN",
};

// Sets env var `name` to "1" unless the user already set it (to anything, including "0" --
// explicit user intent always wins). Returns true if it actually set the var.
bool set_env_if_unset(const char * name) {
    if (getenv(name) != nullptr) {
        return false;
    }
#if defined(_WIN32)
    _putenv_s(name, "1");
#else
    setenv(name, "1", 0);
#endif
    return true;
}

// AIDEV_AUTO_TOPOLOGY is read once, early, inside postprocess_cpu_params() (common.cpp), cached
// in a function-static variable, well before this function runs (this function runs after the
// model is loaded, so it can see -hf-resolved models too -- postprocess_cpu_params() cannot,
// since it runs at CLI-parse time, before -hf download/cache resolution). Setting the env var
// above is not enough to make AUTO_TOPOLOGY take effect for THIS process if that earlier call
// already ran and decided not to apply a mask (because the var wasn't set yet at that point) --
// so when we're the ones turning it on by default, we also apply the mask directly here,
// mirroring postprocess_cpu_params()'s own AUTO_TOPOLOGY block exactly (same functions, same
// "placement only, never changes n_threads" rule, same safe no-op fallback). If the user already
// had AIDEV_AUTO_TOPOLOGY set (checked by the caller before calling this), or already gave an
// explicit --cpu-mask/--cpu-range (mask_valid), this is never called.
void apply_auto_topology_direct(common_cpu_params & cpuparams) {
    if (cpuparams.mask_valid || cpuparams.n_threads <= 0) {
        return;
    }
    const aidev_topology_info info = aidev_topology_detect();
    const aidev_topology_plan plan = aidev_topology_plan_from_info(info, cpuparams.n_threads);
    if (!plan.use_mask) {
        return;
    }
    for (int32_t id : plan.cpu_ids) {
        if (id >= 0 && id < GGML_MAX_N_THREADS) {
            cpuparams.cpumask[id] = true;
        }
    }
    cpuparams.mask_valid  = true;
    cpuparams.strict_cpu  = plan.strict;
    COM_INF("aidev: qwen4exp default AIDEV_AUTO_TOPOLOGY: %s\n", plan.reason.c_str());
}

} // namespace

bool aidev_arch_is_qwen4exp(const char * architecture) {
    return architecture != nullptr && std::string(architecture) == "qwen4exp";
}

void aidev_apply_qwen4exp_env_defaults(common_params & params, bool is_qwen4exp) {
    if (!is_qwen4exp) {
        return;
    }

    const bool auto_topology_was_unset = getenv("AIDEV_AUTO_TOPOLOGY") == nullptr;

    size_t n_set = 0;
    size_t n_already_set = 0;
    for (size_t i = 0; i < AIDEV_QWEN4EXP_BOOL_FLAGS_COUNT; ++i) {
        if (set_env_if_unset(AIDEV_QWEN4EXP_BOOL_FLAGS[i])) {
            ++n_set;
        } else {
            ++n_already_set;
        }
    }
    if (params.dld_cpu_step) {
        for (const char * name : AIDEV_QWEN4EXP_CPU_STEP_FLAGS) {
            if (set_env_if_unset(name)) {
                ++n_set;
            } else {
                ++n_already_set;
            }
        }
    }

    // apply_auto_topology_direct() only acts when the user left the placement fully unclaimed --
    // if they'd already set AIDEV_AUTO_TOPOLOGY themselves (checked before we touched it above),
    // the existing postprocess_cpu_params() call at CLI-parse time already handled (or correctly
    // declined to handle, for -hf where the path wasn't known yet) their explicit request; we only
    // step in for the default-on case.
    if (auto_topology_was_unset) {
        apply_auto_topology_direct(params.cpuparams);
    }

    if (n_set > 0) {
        COM_INF("aidev: qwen4exp model detected, AIDEV_* speed defaults applied automatically "
                "(%zu flag(s) set, %zu already set by user)\n", n_set, n_already_set);
    }
}

void aidev_apply_qwen4exp_defaults(common_params & params) {
    const auto paths = params.model.get_paths();
    if (paths.empty()) {
        return;
    }
    // the architecture is read from the file header, the model is not loaded yet
    struct gguf_init_params gguf_params = {
        /* .no_alloc = */ true,
        /* .ctx      = */ nullptr,
    };
    struct gguf_context * meta = gguf_init_from_file(paths[0].c_str(), gguf_params);
    if (meta == nullptr) {
        return; // the model load reports the error
    }
    const int64_t id = gguf_find_key(meta, "general.architecture");
    const bool is_qwen4exp = id >= 0 && gguf_get_kv_type(meta, id) == GGUF_TYPE_STRING &&
        aidev_arch_is_qwen4exp(gguf_get_val_str(meta, id));
    gguf_free(meta);
    aidev_apply_qwen4exp_env_defaults(params, is_qwen4exp);
}
