// See aidev-gpu-cc-check.h for the full rationale (GPU analog of aidev-isa-check.cpp) and why
// this stays a plain C++ translation unit with no CUDA headers: it reaches the CUDA backend
// only through ggml-backend.h's generic registry, the same arm's-length mechanism
// src/llama.cpp's llama_numa_init() already uses for the CPU backend's
// ggml_backend_cpu_numa_init. The real per-device probe lives in
// ggml/src/ggml-cuda/ggml-cuda.cu (aidev_gpu_cc_check_one_device(), exposed as
// "ggml_backend_cuda_check_compute_capability"), because only a nvcc-compiled translation
// unit can launch a kernel to test it.
#include "aidev-gpu-cc-check.h"

#include "ggml-backend.h"

#include <cstdio>
#include <cstdlib>

namespace {

// Signature of ggml-cuda.cu's ggml_backend_cuda_check_compute_capability(): fills *message
// (always NUL-terminated, truncated if necessary) with a human-readable report and returns
// true if every physical CUDA device actually present is covered by this build, false if at
// least one is not. There is no pre-existing declaration of this function in any header to
// decltype() from (unlike llama_numa_init's ggml_backend_cpu_numa_init), so this typedef is
// declared locally here rather than added to ggml-backend.h's cross-backend
// "ggml_backend_*_t" list: it is CUDA-specific, not a concept every backend implements.
using aidev_gpu_cc_check_fn = bool (*)(char * message, size_t message_size);

} // namespace

void aidev_gpu_cc_check() {
    static int enabled = -1;
    if (enabled < 0) {
        const char * e = getenv("AIDEV_GPU_CC_CHECK");
        // Same default posture as AIDEV_ISA_CHECK (see aidev-isa-check.cpp): unset means
        // enabled, AIDEV_GPU_CC_CHECK=0 still explicitly disables it, matching that guard's
        // on/off default so the two checks behave consistently out of the box.
        enabled = e ? (atoi(e) ? 1 : 0) : 1;
    }
    if (!enabled) {
        return;
    }

    // No CUDA backend loaded at all: a CPU-only build never has this reg name, a HIP/MUSA
    // build reports "ROCm"/"MUSA" instead (see ggml/include/ggml-cuda.h's GGML_CUDA_NAME),
    // and this must run after ggml_backend_load_all() (see the call site in llama.cpp) for
    // the lookup to find anything even on a real CUDA build.
    ggml_backend_reg_t reg = ggml_backend_reg_by_name("CUDA");
    if (!reg) {
        return;
    }

    auto * check_fn = (aidev_gpu_cc_check_fn) ggml_backend_reg_get_proc_address(
        reg, "ggml_backend_cuda_check_compute_capability");
    if (!check_fn) {
        // Older or mismatched build of the CUDA backend without this export: fail open
        // rather than block every CUDA run over a missing optional diagnostic -- the raw
        // cudaErrorNoKernelImageForDevice a real mismatch would hit later is still an error,
        // just without this guard's friendlier message in front of it.
        return;
    }

    char message[512] = "";
    if (check_fn(message, sizeof(message))) {
        return; // every CUDA device actually present is covered by this build
    }

    fprintf(stderr, "%s", message);
    fflush(stderr);
    exit(1);
}
