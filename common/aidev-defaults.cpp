#include "aidev-defaults.h"

#include "aidev-topology.h"
#include "common.h"
#include "dld-profiles.h"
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

// The 16 flags proven safe/beneficial for this project's own qwen4exp models. Deliberately does
// NOT include AIDEV_SPEC_PMIN_NEXT (measured to help Durian on GPU but hurt Mango/Kiwi/Cherry
// there -- model-dependent, not a safe architecture-wide default) or any debug/diagnostic-only
// AIDEV_* flag (AIDEV_REPACK_IQ/_UNSAFE, AIDEV_OP_TIME/_EVERY_N, AIDEV_LEDGER, AIDEV_THREAD_PROBE,
// AIDEV_TOOL_CHECKPOINTS, AIDEV_ADAPTIVE_PMIN). AIDEV_AUTO_TOPOLOGY is included here too (so it
// still gets the generic "set to 1 if unset" treatment below for anything that reads it as a
// plain getenv), but it ALSO gets special handling further down to apply the mask directly -- see
// the comment by apply_auto_topology_direct().
// The last two came with v1.2.5 and only save memory, the replies stay the same bit for bit:
// AIDEV_KV_LAZY takes the chat memory from the RAM as the chat grows (only where KV_LAZY_DEFAULT says so, see
// aidev-defaults.h), AIDEV_IDXCACHE_TRIM keeps a smaller index of the chat.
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
    "AIDEV_KV_LAZY",
    "AIDEV_IDXCACHE_TRIM",
};
constexpr size_t AIDEV_QWEN4EXP_BOOL_FLAGS_COUNT =
    sizeof(AIDEV_QWEN4EXP_BOOL_FLAGS) / sizeof(AIDEV_QWEN4EXP_BOOL_FLAGS[0]);

// The CPU speed-up, only when the --dld-profile has it (params.dld_cpu_step): every profile but
// exact. Off for exact and without --dld-profile, so that the reference runs the code it always ran.
// AIDEV_CKPT_KEEP_FIRST is no speed-up of the CPU, it acts in the server wherever the model computes: the saved
// state after the system prompt stays. It is here because it is for the same profiles: a reply that starts from
// that state can differ in wording from one that starts after reading the whole chat again.
const char * const AIDEV_QWEN4EXP_CPU_STEP_FLAGS[] = {
    "AIDEV_DRAFT_STORE_ONLY",
    "AIDEV_SAMPLER_COPY_LAZY",
    "AIDEV_PARTIAL_SORT",
    "AIDEV_QSA_SHARE_ALL",
    "AIDEV_HEAD_TOP",
    "AIDEV_HEAD_SCREEN",
    "AIDEV_CKPT_KEEP_FIRST",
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

// Whether keys and values of this model can be stored at 4 bit: the engine refuses to start if the width of a head is
// not a multiple of the storage block. Not known counts as no.
bool heads_fit_4_bit(const struct gguf_context * meta) {
    for (const char * key : { "qwen4exp.attention.key_length", "qwen4exp.attention.value_length" }) {
        const int64_t id = gguf_find_key(meta, key);
        if (id < 0 || gguf_get_kv_type(meta, id) != GGUF_TYPE_UINT32 ||
                gguf_get_val_u32(meta, id) % (uint32_t) ggml_blck_size(GGML_TYPE_Q4_0) != 0) {
            return false;
        }
    }
    return true;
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
        if (!KV_LAZY_DEFAULT && strcmp(AIDEV_QWEN4EXP_BOOL_FLAGS[i], "AIDEV_KV_LAZY") == 0) {
            continue; // off by default on this system, a hand-set one is left as it is
        }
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
    const bool heads_fit = heads_fit_4_bit(meta);
    gguf_free(meta);
    aidev_apply_qwen4exp_env_defaults(params, is_qwen4exp);

    // the precision of the chat memory, before the fits and the first context count with it
    if (is_qwen4exp) {
        const std::string line = aidev_dld_apply_chat_bits(params, aidev_dld_uses_other_card(params), heads_fit);
        if (!line.empty()) {
            COM_INF("%s\n", line.c_str());
        }
    }
}
