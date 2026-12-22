#pragma once

struct common_params;
struct llama_model;

// Pure string check, no model/IO -- exposed for direct unit testing of the one fact this whole
// feature gates on. "qwen4exp" is this project's own architecture name for its Mango/Cherry/Kiwi/
// Durian/Ternberry models (not an upstream llama.cpp architecture).
bool aidev_arch_is_qwen4exp(const char * architecture);

// The real defaulting logic, taking the already-decided "is this a qwen4exp model" boolean
// instead of a model object, so it's unit-testable without loading a real GGUF: sets each of the
// 13 proven-safe AIDEV_* flags to "1" unless the user already set it (0 or 1 -- explicit always
// wins), and applies AIDEV_AUTO_TOPOLOGY's CPU mask directly to `params.cpuparams` when the user
// left placement unclaimed (see aidev-defaults.cpp for why a plain env-var set isn't enough for
// this one flag). No-op when `is_qwen4exp` is false.
void aidev_apply_qwen4exp_env_defaults(common_params & params, bool is_qwen4exp);

// Thin model-aware wrapper: reads `model`'s general.architecture and calls
// aidev_apply_qwen4exp_env_defaults() with the result. This is what common_init_result's
// constructor actually calls -- see common.cpp.
void aidev_apply_qwen4exp_defaults(common_params & params, const llama_model * model);

// aidevgenengine: when the loaded model's "general.architecture" GGUF key is
// "qwen4exp" (this project's own Mango/Cherry/Kiwi/Durian/Ternberry models), apply this project's
// 13 proven-safe AIDEV_* speed flags automatically, with zero required user action. An AIDEV_* var
// the user already set (0 or 1) is never overwritten. Any non-qwen4exp model is completely
// unaffected -- this function is a no-op for it. Deliberately excludes AIDEV_SPEC_PMIN_NEXT (helps
// Durian on GPU but measurably hurts Mango/Kiwi/Cherry there -- model-dependent, not a safe
// architecture-wide default) and every debug/diagnostic-only AIDEV_* flag.
//
// Called once per process, right after the model is loaded but before the context/threadpool is
// created (see common_init_result::common_init_result in common.cpp) -- this is the one point
// every binary (llama-server, llama-cli, llama-bench, llama-perplexity) passes through regardless
// of whether the model came from -m or -hf, so there is no need to peek the raw GGUF file or to
// special-case either code path.
void aidev_apply_qwen4exp_defaults(common_params & params, const llama_model * model);
