#pragma once

// AIDEV_ISA_CHECK (C4): fail-closed ISA guard. Called from llama_backend_init() (src/llama.cpp),
// after ggml_backend_load_all() (moved there for the portable/GGML_BACKEND_DL build -- see
// aidev-isa-check.cpp's header comment): if the loaded CPU backend needs an instruction set
// extension (AVX, AVX2, FMA, F16C, AVX512F, BMI2) this process's actual CPU lacks, or that the
// operating system has not switched on (XCR0), print a clear
// message on stderr and exit(1) instead of letting the first such instruction raise SIGILL
// (0xC000001D on Windows) with no useful diagnostic. Also logs which SIMD features the loaded
// CPU backend reports, so a GGML_BACKEND_DL + GGML_CPU_ALL_VARIANTS build's startup log shows
// which of the ggml-cpu-<tag>.dll variants next to the executable actually got picked.
//
// In a native (GGML_BACKEND_DL=OFF) build this is the same check it always was: the one
// statically-linked CPU backend's own assumed feature set vs. this machine's real CPU. In a
// portable (GGML_BACKEND_DL=ON + GGML_CPU_ALL_VARIANTS=ON) build, ggml's own variant loader
// already only loads a ggml-cpu-<tag>.dll whose required features the running CPU actually has
// (a baseline "x64" variant with no requirements always loads on any x86-64 CPU, so some CPU
// backend is always available) -- so this check's comparison is structurally always satisfied
// there and only fails closed for a genuinely unusable case: no CPU backend could be loaded at
// all (e.g. missing ggml-cpu-*.dll files next to the executable).
//
// Gated by the AIDEV_ISA_CHECK env var, read once and cached; unset now defaults to
// enabled (flipped 2026-12-09 -- off-by-default meant this guard protected nobody in an
// unmodified distribution); AIDEV_ISA_CHECK=0 still explicitly disables it.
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
