#pragma once

// AIDEV_ISA_CHECK (C4): fail-closed ISA guard. Called early from llama_backend_init()
// (src/llama.cpp): if the CPU this process is running on lacks an instruction set extension
// this build's CPU backend was compiled assuming (AVX2, FMA, F16C, AVX512F, BMI2), print a
// clear message on stderr and exit(1) instead of letting the first such instruction raise
// SIGILL (0xC000001D on Windows) with no useful diagnostic.
//
// Gated by the AIDEV_ISA_CHECK env var, read once and cached; unset or 0 (default): this
// function returns immediately, today's behaviour (crash-on-illegal-instruction on too old a
// CPU) is unchanged.
//
// Implemented in aidev-isa-check.cpp, a translation unit of its own on purpose: src/
// (the `llama` CMake target) is never given the elevated architecture flags
// (-march=native / /arch:AVX2 / ...) that ggml/src/ggml-cpu/CMakeLists.txt applies only to
// the ggml-cpu backend target (see that file, ~line 719,
// `target_compile_options(${GGML_CPU_NAME} PRIVATE ${ARCH_FLAGS})`), so this file already
// builds at the compiler's baseline ISA without any extra CMake flag. If this file is ever
// moved to a target that DOES receive elevated flags, it must be excluded from them (the
// same way ggml_add_cpu_backend_features()'s per-arch `*-feats` object library is in that
// CMakeLists, lines 1-17) or compiled with an explicit low-ISA override for this file only.
void aidev_isa_check();
