#pragma once

// AIDEV_GPU_CC_CHECK: fail-closed GPU compute-capability guard, the GPU analog of
// aidev-isa-check.h/.cpp's CPU ISA guard (read that file's comment block first -- this one
// mirrors its structure and reasoning as closely as the two problems allow).
//
// ggml/src/ggml-cuda/CMakeLists.txt sets CMAKE_CUDA_ARCHITECTURES to "native" when not
// explicitly overridden (see that file, ~lines 21-113): nvcc then bakes device code into the
// binary only for the *build* machine's own GPU (e.g. this dev machine's RTX 3060 is compute
// capability 8.6 / sm_86). Running that binary on a GPU of a different compute capability
// makes every CUDA kernel launch fail with cudaErrorNoKernelImageForDevice -- not at startup,
// so it can look like an unrelated driver or install problem unless it is caught and
// explained up front. This is the exact same risk class as the CPU -march=native problem
// aidev_isa_check() already guards against, just one layer down (GPU ISA instead of CPU ISA).
//
// Gated by the AIDEV_GPU_CC_CHECK env var, read once and cached; unset defaults to enabled,
// deliberately matching AIDEV_ISA_CHECK's current (2026-12-09-flipped) default so the two
// fail-closed guards have the same on/off posture -- AIDEV_GPU_CC_CHECK=0 explicitly disables
// this one, same as AIDEV_ISA_CHECK=0 does for the CPU check.
//
// Called from llama_backend_init() (src/llama.cpp), like aidev_isa_check() -- but, unlike that
// call, AFTER ggml_backend_load_all() rather than literally adjacent to aidev_isa_check()
// itself. Backends (including the CUDA one, if this build has it) are not registered until
// ggml_backend_load_all() runs, so there is no device to query before that point; see the
// call site in llama.cpp for the comment explaining this ordering. It is still, in every other
// respect, that same guard's GPU counterpart, added to the same function for the same reason.
//
// Only runs when a CUDA device is actually enumerated by the already-loaded CUDA backend:
// - On a CPU-only build (no CUDA backend compiled in at all), ggml_backend_reg_by_name("CUDA")
//   always returns null, so this check is a no-op after a single pointer comparison -- zero
//   added CUDA dependency for this file (it includes only ggml-backend.h) and zero behavior
//   change for CPU-only builds.
// - On a CUDA-capable build run without a CUDA device present (e.g. no NVIDIA GPU, or driver
//   absent), the CUDA backend's own device enumeration finds zero physical devices, so the
//   per-device probe this check calls into has nothing to iterate either.
// - HIP (ROCm) and MUSA builds report a different backend name ("ROCm" / "MUSA", see
//   ggml/include/ggml-cuda.h's GGML_CUDA_NAME), so ggml_backend_reg_by_name("CUDA") does not
//   match them either; they have their own, unrelated architecture-flag story (gfx target IDs,
//   not sm_XX) and are out of scope for this check.
//
// Implemented in aidev-gpu-cc-check.cpp, a translation unit of its own like aidev-isa-check.cpp,
// and for an analogous reason: it stays plain C++ with no CUDA headers and no nvcc, reaching
// the CUDA backend only through ggml-backend.h's generic registry (ggml_backend_reg_by_name()
// + ggml_backend_reg_get_proc_address()) -- the same arm's-length mechanism src/llama.cpp's
// llama_numa_init() already uses to call into the CPU backend's ggml_backend_cpu_numa_init
// without linking it directly. The real per-device probe (launching a trivial kernel and
// checking for cudaErrorNoKernelImageForDevice) cannot live in this TU at all -- only a
// nvcc-compiled translation unit can launch a kernel -- so it lives in
// ggml/src/ggml-cuda/ggml-cuda.cu instead, exposed from there as
// "ggml_backend_cuda_check_compute_capability" through that same get_proc_address mechanism.
void aidev_gpu_cc_check();
