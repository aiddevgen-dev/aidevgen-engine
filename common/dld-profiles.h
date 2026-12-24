// aidevgenengine "dldprofile" piece: names the DLD v5 load-time recipes (exact..extra_fast) already proven in
// runs/v4/qwen4/opt/abliterated/prune_L19/dld_profiles.json as a single CLI flag, so a command line can say
// --dld-profile <name> instead of hand-typing --moe-experts-per-layer, the qwen4exp.expert_weights_norm_topk
// override, and the AIDEV_DLD_SKIP_LAYERS / AIDEV_DLD_HEAD_SHORTLIST env vars every time. Every switch this
// file sets already exists and is already proven (DLD v5, src/models/qwen4exp.cpp); this is pure CLI
// convenience.
//
// A profile also says if the CPU speed-up is used (params.dld_cpu_step, see aidev-defaults.h): every profile
// but exact uses it, and exact_fast is exact with it. Without --dld-profile it stays off.

#pragma once

#include <string>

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
