// aidevgenengine "dldprofile" piece: names the DLD v5 load-time recipes (exact..extra_fast) already proven in
// runs/v4/qwen4/opt/abliterated/prune_L19/dld_profiles.json as a single CLI flag, so a command line can say
// --dld-profile <name> instead of hand-typing --moe-experts-per-layer, the qwen4exp.expert_weights_norm_topk
// override, and the AIDEV_DLD_SKIP_LAYERS / AIDEV_DLD_HEAD_SHORTLIST env vars every time. Every switch this
// file sets already exists and is already proven (DLD v5, src/models/qwen4exp.cpp); this is pure CLI
// convenience.
//
// A profile also says if the CPU speed-up is used (params.dld_cpu_step, see aidev-defaults.h): every profile
// but exact uses it, and exact_fast is exact with it. Without --dld-profile it stays off.
//
// And it says how precisely the chat memory is stored (params.dld_chat_bits, v1.2.5): 16 bit for exact, 4 bit for
// every other profile. The option only notes it, aidev_dld_apply_chat_bits() below decides after all options are read.

#pragma once

#include <string>
#include <vector>

struct common_params;

// Applies the named profile to params and to the process environment (AIDEV_DLD_SKIP_LAYERS,
// AIDEV_DLD_HEAD_SHORTLIST -- read once at model load by src/models/qwen4exp.cpp). A later
// --moe-experts-per-layer or --override-kv on the same command line overwrites what this call sets, same as
// any two instances of those flags today (last one wins; this function adds no precedence logic of its own).
//
// Unknown name: returns false, warning_or_error gets an error message, params and the environment are left
// untouched. Known name: returns true; warning_or_error is empty for the quality-gated profiles (exact,
// exact_fast, high, balanced), a caution message for the rest, and contains the literal substring "BROKEN" for
// extra_fast (speed-ceiling reference only -- its output fails the smoke test).
bool aidev_dld_apply_profile(const std::string & name, common_params & params, std::string & warning_or_error);

// Sets the precision of the chat memory (params.cache_type_k / cache_type_v) to what the --dld-profile wants. Called
// once all options are read and the model file and the cards are known (aidev-defaults.cpp), before the first context,
// so the order of the options does not matter. Nothing is changed (16 bit, or what was given) if
//   - there is no --dld-profile, or it wants 16 bit (exact)
//   - -ctk or -ctv was given, also as f16
//   - -fa off was given: 4 bit values need flash attention, the start would fail
//   - other_card: a card that is not NVIDIA takes part, 4 bit was never run there
//   - !heads_fit: a head of this model is not a multiple of the storage block (32 values), the start would fail
// The drafting context has its own precision (-ctkd / -ctvd) and is never touched.
// Returns the line for the log: the precision and why. Empty without a --dld-profile.
std::string aidev_dld_apply_chat_bits(common_params & params, bool other_card, bool heads_fit);

struct aidev_dld_card {
    std::string backend;            // "CUDA", "Vulkan", ...
    std::string id;                 // the same for one card in two backends, empty if not known
    bool        integrated = false;
};

// Whether the engine uses a card that is not NVIDIA. named: the cards were given with -dev, all of them are used.
// Otherwise all cards of the PC in the engine's order, and it uses what llama_prepare_model_devices (src/llama.cpp)
// picks: each card once, by the first backend that has it, and integrated ones, of one backend, only if there is no other.
bool aidev_dld_other_card(const std::vector<aidev_dld_card> & cards, bool named);

// The same for the cards of this PC and the -dev of params.
bool aidev_dld_uses_other_card(const common_params & params);
