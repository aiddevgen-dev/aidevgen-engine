// aidevgenengine: ported from colibri c/cpu_check.h (Apache-2.0, license text in
// licenses/LICENSE-colibri; colibri file marked changed per its license, see
// licenses/NOTICE-colibri), changed:
//  - colibri's check is a GCC-only `__attribute__((constructor))` using
//    __builtin_cpu_supports/__builtin_cpu_init, *included* into the engine's single main
//    translation unit; it learns what that build "was compiled for" from its own file's
//    __AVX2__/__FMA__/... macros, which is safe only because the whole TU (constructor and
//    all) is compiled with the engine's real, elevated command-line flags, and colibri marks
//    the constructor's own functions `__attribute__((target("arch=x86-64")))` so their
//    *codegen* stays baseline despite that. MSVC has no equivalent attribute, so this port
//    instead puts the whole check in its own translation unit (aidev-isa-check.cpp) that the
//    CMake build never gives elevated architecture flags at all (see aidev-isa-check.h); it
//    does not need colibri's per-function target attribute trick.
//  - because this TU is baseline, it cannot see __AVX2__/__FMA__/__F16C__/__AVX512F__ as
//    defined by the *rest* of the binary's build (those flags are scoped to the ggml-cpu
//    backend target only). Instead it asks the already-built CPU backend itself, through
//    ggml-cpu.h's ggml_cpu_has_avx2()/has_fma()/has_f16c()/has_avx512()/has_bmi2(): plain
//    function calls, safe from baseline code, whose *bodies* are compiled inside
//    ggml-cpu.c under its real architecture flags (ggml/src/ggml-cpu/ggml-cpu.c, each is a
//    one-line `#ifdef __AVX2__` / `__FMA__` / `__F16C__` / `__AVX512F__` / `__BMI2__`), so
//    they report exactly what that backend's actual build assumed -- this is the same
//    primitive ggml-cpu.cpp's own get_backend_features() already uses to describe the CPU
//    backend's capabilities for `-lv` device listing (ggml/src/ggml-cpu/ggml-cpu.cpp:630+).
//  - CPU feature bits are read with __cpuid/__cpuidex (MSVC, clang-cl, and plain clang on
//    the windows-msvc triple all define _MSC_VER and provide these; this mirrors
//    ggml/src/ggml-cpu/arch/x86/cpu-feats.cpp's own `#ifdef _MSC_VER` branch) instead of
//    colibri's GCC-only __builtin_cpu_supports/__builtin_cpu_init (kept for GCC/clang on
//    Linux, in the #else branch below). AVX's OS-enabled state is read with xgetbv (the
//    task's explicit instruction) -- cpu-feats.cpp's own score function does not check this
//    ("FIXME: this does not check for OS support", line 264) and colibri's
//    __builtin_cpu_supports already folds OS state into its answer on GCC/clang, so this is
//    the one piece with no existing in-repo precedent to mirror.
//  - the LOAD_FAIL / SERVE server-mode message (cpu_check.h:139-148) was not ported: left for
//    a follow-up if the coordinator wants this build's server tool to report it the same way.
#include "aidev-isa-check.h"

#include "ggml-cpu.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(__x86_64__) || defined(__i386__) || defined(_M_IX86) || defined(_M_X64)
#define AIDEV_ISA_CHECK_X86 1
#endif

#ifdef AIDEV_ISA_CHECK_X86

#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif

namespace {

struct aidev_isa_cpu_features {
    bool fma     = false;
    bool f16c    = false;
    bool avx2    = false;
    bool avx512f = false;
    bool bmi2    = false;
};

#if defined(_MSC_VER)
// MSVC, clang-cl, and plain clang targeting x86_64-pc-windows-msvc (the LLVM distribution
// this engine's cpu-clang tree uses) all define _MSC_VER and provide __cpuid/__cpuidex/
// _xgetbv as plain intrinsics: they just emit the CPUID/XGETBV opcodes, available on any
// x86-64 CPU regardless of /arch: or -march, the same way cpu-feats.cpp already relies on
// __cpuid/__cpuidex working unconditionally (ggml/src/ggml-cpu/arch/x86/cpu-feats.cpp:90-96).
static void aidev_isa_cpuid(int leaf, int subleaf, int regs[4]) {
    __cpuidex(regs, leaf, subleaf);
}
static unsigned long long aidev_isa_xgetbv(unsigned index) {
    return _xgetbv(index);
}
#else
// GCC/clang on Linux (and, as a safety net, clang on Windows in a configuration that for some
// reason does not define _MSC_VER): <cpuid.h>'s __cpuid_count expands to a plain "cpuid" asm
// block, no target attribute required. xgetbv has no portable builtin on this path, so it is
// emitted directly as GNU inline asm, which clang supports identically to GCC on every
// target, Windows included.
static void aidev_isa_cpuid(int leaf, int subleaf, int regs[4]) {
    unsigned a, b, c, d;
    __cpuid_count(leaf, subleaf, a, b, c, d);
    regs[0] = (int) a; regs[1] = (int) b; regs[2] = (int) c; regs[3] = (int) d;
}
static unsigned long long aidev_isa_xgetbv(unsigned index) {
    unsigned eax, edx;
    __asm__ __volatile__("xgetbv" : "=a"(eax), "=d"(edx) : "c"(index));
    return ((unsigned long long) edx << 32) | eax;
}
#endif

aidev_isa_cpu_features aidev_isa_read_cpu_features() {
    aidev_isa_cpu_features f;
    int regs[4] = {0, 0, 0, 0};
    aidev_isa_cpuid(0, 0, regs);
    const int max_leaf = regs[0];
    if (max_leaf < 1) {
        return f; // no CPUID leaf 1 at all: nothing below applies (not a realistic x86-64 CPU)
    }
    aidev_isa_cpuid(1, 0, regs);
    const unsigned ecx1 = (unsigned) regs[2];
    f.fma  = (ecx1 & (1u << 12)) != 0;
    f.f16c = (ecx1 & (1u << 29)) != 0;
    const bool osxsave = (ecx1 & (1u << 27)) != 0;

    unsigned long long xcr0 = 0;
    if (osxsave) {
        xcr0 = aidev_isa_xgetbv(0);
    }
    // XCR0: bit1 SSE, bit2 AVX(YMM); AVX2/FMA/F16C all need the OS to save YMM state.
    const bool os_avx = (xcr0 & 0x6) == 0x6;
    // + bit5 opmask, bit6 ZMM_Hi256, bit7 Hi16_ZMM: AVX-512 needs those saved too.
    const bool os_avx512 = os_avx && (xcr0 & 0xE0) == 0xE0;

    if (max_leaf >= 7) {
        aidev_isa_cpuid(7, 0, regs);
        const unsigned ebx7 = (unsigned) regs[1];
        f.avx2    = os_avx    && (ebx7 & (1u << 5))  != 0;
        f.avx512f = os_avx512 && (ebx7 & (1u << 16)) != 0;
        f.bmi2    = (ebx7 & (1u << 8)) != 0; // BMI2 has no XSAVE component
    }
    return f;
}

} // namespace

#endif // AIDEV_ISA_CHECK_X86

void aidev_isa_check() {
    static int enabled = -1;
    if (enabled < 0) {
        const char * e = getenv("AIDEV_ISA_CHECK");
        // AIDEV_ISA_CHECK (hardening, 2026-12-09): default flipped from off to on --
        // unset used to mean disabled, so this guard protected nobody in an unmodified
        // distribution (engine/wt-logs/hardening_prep/ggml_native_portability.md, "Gap
        // 1"); unset now means enabled, AIDEV_ISA_CHECK=0 still explicitly disables it,
        // and any other explicitly-set value keeps its prior on/off meaning unchanged.
        enabled = e ? (atoi(e) ? 1 : 0) : 1;
    }
    if (!enabled) {
        return;
    }
#ifdef AIDEV_ISA_CHECK_X86
    const aidev_isa_cpu_features have = aidev_isa_read_cpu_features();
    struct need_t { bool build; bool cpu; const char * name; };
    const need_t needs[] = {
        { ggml_cpu_has_fma()    != 0, have.fma,     "fma"     },
        { ggml_cpu_has_f16c()   != 0, have.f16c,    "f16c"    },
        { ggml_cpu_has_avx2()   != 0, have.avx2,    "avx2"    },
        { ggml_cpu_has_avx512() != 0, have.avx512f, "avx512f" },
        { ggml_cpu_has_bmi2()   != 0, have.bmi2,    "bmi2"    },
    };
    char missing[128] = "";
    for (const auto & n : needs) {
        if (n.build && !n.cpu) {
            if (missing[0]) {
                strncat(missing, " ", sizeof(missing) - strlen(missing) - 1);
            }
            strncat(missing, n.name, sizeof(missing) - strlen(missing) - 1);
        }
    }
    if (missing[0] == 0) {
        return; // every instruction set this build's CPU backend needs is present
    }
    fprintf(stderr,
            "aidevgenengine: this processor has no %s, which this build's CPU backend was "
            "compiled assuming (likely built with -march=native / /arch:AVX2 or similar on a "
            "newer machine); running it here would crash with an illegal instruction instead "
            "of a useful error. Rebuild for this CPU with a lower target instruction set, or "
            "set AIDEV_ISA_CHECK=0 to skip this check.\n",
            missing);
    fflush(stderr);
    exit(1);
#endif
}
