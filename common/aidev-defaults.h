#pragma once

struct common_params;

// Whether AIDEV_KV_LAZY (the chat memory is taken from the RAM as the chat grows, src/llama-memory-lazy.h) is on by
// default. v1.2.6: on Linux too, after a run under a memory limit. When the memory runs out there, the system itself
// ends the process with signal 9, without the engine's line and exit code: the launcher says what happened.
// V126_LAZY_ON_LINUX = false is Linux as before v1.2.6. Elsewhere (Mac) it never ran. AIDEV_KV_LAZY=0 set by hand
// turns it off, AIDEV_KV_LAZY=1 on, everywhere.
constexpr bool V126_LAZY_ON_LINUX = true;
#if defined(_WIN32)
constexpr bool KV_LAZY_DEFAULT = true;
#elif defined(__linux__)
constexpr bool KV_LAZY_DEFAULT = V126_LAZY_ON_LINUX;
#else
constexpr bool KV_LAZY_DEFAULT = false;
#endif

// Pure string check, no model/IO -- exposed for direct unit testing of the one fact this whole
// feature gates on. "qwen4exp" is this project's own architecture name for its Mango/Cherry/Kiwi/
// Durian/Ternberry models (not an upstream llama.cpp architecture).
bool aidev_arch_is_qwen4exp(const char * architecture);

// The real defaulting logic, taking the already-decided "is this a qwen4exp model" boolean
// instead of a model object, so it's unit-testable without loading a real GGUF: sets each of the
// 16 proven-safe AIDEV_* flags (15 where KV_LAZY_DEFAULT is off), and with `params.dld_cpu_step` the 7 that
// every profile but exact has (the CPU speed-up and the first saved state), to "1"
// unless the user already set it (0 or 1 -- explicit always wins), and applies AIDEV_AUTO_TOPOLOGY's
// CPU mask directly to `params.cpuparams` when the user left placement unclaimed (see
// aidev-defaults.cpp for why a plain env-var set isn't enough for this one flag). No-op when
// `is_qwen4exp` is false.
void aidev_apply_qwen4exp_env_defaults(common_params & params, bool is_qwen4exp);

// aidevgenengine: when the model file's "general.architecture" GGUF key is
// "qwen4exp" (this project's own Mango/Cherry/Kiwi/Durian/Ternberry models), apply this project's
// AIDEV_* speed flags automatically, with zero required user action. An AIDEV_* var the user
// already set (0 or 1) is never overwritten. Any non-qwen4exp model is completely unaffected.
// Deliberately excludes AIDEV_SPEC_PMIN_NEXT (helps Durian on GPU but measurably hurts
// Mango/Kiwi/Cherry there) and every debug/diagnostic-only AIDEV_* flag.
//
// Called by common_init_result before the memory fit and the model load (see common.cpp), so that
// every graph, including the fit's, sees the flags. It reads only the header of params.model.
// It also sets the precision of the chat memory that the --dld-profile wants (aidev_dld_apply_chat_bits).
void aidev_apply_qwen4exp_defaults(common_params & params);
