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
//    backend target only). Instead it asks the already-loaded CPU backend itself, through
//    ggml-backend.h's generic registry (ggml_backend_reg_by_name("CPU") +
//    ggml_backend_reg_get_proc_address(reg, "ggml_backend_get_features")) -- the exact
//    mechanism ggml-cpu.cpp's own comment says is "intended to replace the ggml_cpu_has_*
//    functions when loading the CPU backend dynamically" (ggml/src/ggml-cpu/ggml-cpu.cpp,
//    ggml_backend_cpu_get_features(), ~line 635). This matters for portable
//    (GGML_BACKEND_DL=ON + GGML_CPU_ALL_VARIANTS=ON) builds two ways:
//     1. link safety: with BACKEND_DL, ggml-cpu's ggml_cpu_has_avx2() etc. live in a DLL that
//        this file's target (the `llama` CMake target, see aidev-isa-check.h) does not and must
//        not link against directly -- only the dynamically-loaded variant DLL has them, so a
//        direct call is an unresolved symbol at link time (confirmed empirically: lld-link
//        reports "undefined symbol: ggml_cpu_has_fma" etc. building this exact file with
//        GGML_BACKEND_DL=ON). Going through the registry instead reaches whichever variant
//        actually got loaded, in both build modes, with no direct link dependency either way.
//     2. correctness: ggml's variant loader (ggml_backend_load_best("cpu", ...), called from
//        ggml_backend_load_all()) already tries every ggml-cpu-<tag>.dll next to the binary and
//        keeps only the highest-scoring one whose required features the *running* CPU actually
//        has (ggml_backend_cpu_x86_score(), ggml/src/ggml-cpu/arch/x86/cpu-feats.cpp) -- a
//        baseline "x64" variant with no feature requirements always scores >=1 on any x86-64
//        CPU, so some CPU backend is always loaded. So in DL mode "what the loaded CPU backend
//        needs" is never "what the generic main binary was compiled for" (the main binary has
//        no SIMD requirements of its own) -- it is exactly what the one, already-ISA-matched,
//        variant DLL needs, which by construction the running CPU already has. The comparison
//        below is kept anyway as a defense-in-depth sanity check (the loader's own score() logic
//        could be wrong), but it now runs after ggml_backend_load_all() (moved in src/llama.cpp)
//        and can only fail closed for a genuinely unusable case: no CPU backend loaded at all
//        (missing ggml-cpu-*.dll files next to the executable -- a packaging bug, not a
//        hardware mismatch) or a loaded backend reporting a feature it does not actually have.
//        Native (GGML_BACKEND_DL=OFF) builds: ggml_backend_reg_by_name("CPU") resolves to the
//        one statically-registered ggml_backend_cpu_reg(), so this is the exact same comparison
//        as before, with the exact same pass/fail outcome (byte-identical decision).
//  - CPU feature bits are read with __cpuid/__cpuidex (MSVC, clang-cl, and plain clang on
//    the windows-msvc triple all define _MSC_VER and provide these; this mirrors
//    ggml/src/ggml-cpu/arch/x86/cpu-feats.cpp's own `#ifdef _MSC_VER` branch) instead of
//    colibri's GCC-only __builtin_cpu_supports/__builtin_cpu_init (kept for GCC/clang on
//    Linux, in the #else branch below). AVX's OS-enabled state is read with xgetbv (the
//    task's explicit instruction), and AVX, FMA, F16C and AVX2 count only when it is on, the same
//    rule cpu-feats.cpp's own score function uses to choose the library. (colibri's
//    __builtin_cpu_supports already folds OS state into its answer on GCC/clang.)
//  - the LOAD_FAIL / SERVE server-mode message (cpu_check.h:139-148) was not ported: left for
//    a follow-up if the coordinator wants this build's server tool to report it the same way.
#include "aidev-isa-check.h"

#include "aidevgen-version.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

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
    bool avx     = false;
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

// decides only by the given bits (CPUID leaf 1 ECX, leaf 7 EBX) and XCR0 (tests/test-aidev-cpu-score.cpp)
aidev_isa_cpu_features aidev_isa_features_from_bits(unsigned ecx1, unsigned ebx7, unsigned long long xcr0) {
    aidev_isa_cpu_features f;
    // XCR0: bit1 SSE, bit2 AVX(YMM); AVX/AVX2/FMA/F16C all need the OS to save YMM state.
    // Without OSXSAVE (leaf 1 ECX bit 27) XCR0 cannot be read and nothing counts as switched on.
    const bool osxsave = (ecx1 & (1u << 27)) != 0;
    const bool os_avx = osxsave && (xcr0 & 0x6) == 0x6;
    // + bit5 opmask, bit6 ZMM_Hi256, bit7 Hi16_ZMM: AVX-512 needs those saved too.
    const bool os_avx512 = os_avx && (xcr0 & 0xE0) == 0xE0;

    f.avx     = os_avx    && (ecx1 & (1u << 28)) != 0;
    f.fma     = os_avx    && (ecx1 & (1u << 12)) != 0;
    f.f16c    = os_avx    && (ecx1 & (1u << 29)) != 0;
    f.avx2    = os_avx    && (ebx7 & (1u << 5))  != 0;
    f.avx512f = os_avx512 && (ebx7 & (1u << 16)) != 0;
    f.bmi2    = (ebx7 & (1u << 8)) != 0; // BMI2 has no XSAVE component
    return f;
}

aidev_isa_cpu_features aidev_isa_read_cpu_features() {
    int regs[4] = {0, 0, 0, 0};
    aidev_isa_cpuid(0, 0, regs);
    const int max_leaf = regs[0];
    if (max_leaf < 1) {
        return {}; // no CPUID leaf 1 at all: nothing below applies (not a realistic x86-64 CPU)
    }
    aidev_isa_cpuid(1, 0, regs);
    const unsigned ecx1 = (unsigned) regs[2];

    unsigned long long xcr0 = 0;
    if ((ecx1 & (1u << 27)) != 0) { // OSXSAVE: without it xgetbv itself faults
        xcr0 = aidev_isa_xgetbv(0);
    }

    unsigned ebx7 = 0;
    if (max_leaf >= 7) {
        aidev_isa_cpuid(7, 0, regs);
        ebx7 = (unsigned) regs[1];
    }
    return aidev_isa_features_from_bits(ecx1, ebx7, xcr0);
}

// aidevgenengine: look up one named feature in the NULL-terminated array
// ggml_backend_get_features() returns (ggml-backend.h's ggml_backend_feature: {name, value}
// pairs, e.g. {"AVX2", "1"}). Returns false if not present, or if features is NULL (older/
// mismatched backend build with no feature list -- treated the same as "does not have it").
bool aidev_isa_backend_has_feature(const ggml_backend_feature * features, const char * name) {
    if (!features) {
        return false;
    }
    for (const ggml_backend_feature * f = features; f->name != nullptr; ++f) {
        if (strcmp(f->name, name) == 0) {
            return true;
        }
    }
    return false;
}

// the instruction sets the loaded CPU backend needs and `have` lacks, separated by spaces
std::string aidev_isa_missing(const ggml_backend_feature * features, const aidev_isa_cpu_features & have) {
    struct need_t { bool build; bool cpu; const char * name; };
    const need_t needs[] = {
        { aidev_isa_backend_has_feature(features, "AVX"),     have.avx,     "avx"     },
        { aidev_isa_backend_has_feature(features, "FMA"),     have.fma,     "fma"     },
        { aidev_isa_backend_has_feature(features, "F16C"),    have.f16c,    "f16c"    },
        { aidev_isa_backend_has_feature(features, "AVX2"),    have.avx2,    "avx2"    },
        { aidev_isa_backend_has_feature(features, "AVX512"),  have.avx512f, "avx512f" },
        { aidev_isa_backend_has_feature(features, "BMI2"),    have.bmi2,    "bmi2"    },
    };
    std::string missing;
    for (const auto & n : needs) {
        if (n.build && !n.cpu) {
            missing += (missing.empty() ? "" : " ") + std::string(n.name);
        }
    }
    return missing;
}

} // namespace

#endif // AIDEV_ISA_CHECK_X86

void aidev_isa_check() {
    static int enabled = -1;
    if (enabled < 0) {
        const char * e = getenv("AIDEV_ISA_CHECK");
        // AIDEV_ISA_CHECK (hardening, 2026-12-09): default flipped from off to on --
        // unset used to mean disabled, so this guard protected nobody in an unmodified
        // distribution; unset now means enabled, AIDEV_ISA_CHECK=0 still explicitly disables it,
        // and any other explicitly-set value keeps its prior on/off meaning unchanged.
        enabled = e ? (atoi(e) ? 1 : 0) : 1;
    }
    if (!enabled) {
        return;
    }
#ifdef AIDEV_ISA_CHECK_X86
    // Must run after ggml_backend_load_all() (see the call site in src/llama.cpp) -- in
    // GGML_BACKEND_DL=ON builds no backend, including the baseline "CPU" one, is registered
    // before that call, so ggml_backend_reg_by_name("CPU") would find nothing yet.
    ggml_backend_reg_t reg = ggml_backend_reg_by_name("CPU");
    if (!reg) {
        // Genuinely unusable: not "this CPU is too old" (ggml's own "x64" baseline CPU variant
        // has no feature requirements at all and scores >=1 on any x86-64 CPU, native or DL), but
        // no CPU backend could be loaded/linked at all -- e.g. ggml-cpu-*.dll missing next to the
        // executable in a GGML_BACKEND_DL build, or a broken native build. Fail closed with a
        // message that points at the actual cause instead of a confusing later crash.
        fprintf(stderr,
                "aidevgenengine: no CPU backend could be loaded at all (ggml_backend_reg_by_name"
                "(\"CPU\") found nothing after ggml_backend_load_all()); if this is a "
                "GGML_BACKEND_DL build, check that the ggml-cpu-*.dll files are present next to "
                "the executable. Set AIDEV_ISA_CHECK=0 to skip this check.\n");
        fflush(stderr);
        exit(1);
    }

    auto * get_features = (ggml_backend_get_features_t) ggml_backend_reg_get_proc_address(
        reg, "ggml_backend_get_features");
    if (!get_features) {
        // Older/mismatched CPU backend build without this export: fail open rather than block
        // every CPU run over a missing optional diagnostic, same posture aidev-gpu-cc-check.cpp
        // takes for its own analogous lookup.
        return;
    }
    const ggml_backend_feature * features = get_features(reg);

    // Log which CPU backend actually loaded, in terms of the SIMD features it reports -- in a
    // GGML_BACKEND_DL build this identifies which of the (possibly many) ggml-cpu-<tag>.dll
    // variants next to the executable ggml's loader picked for this machine (the registry's own
    // reg->get_name() always just returns the literal string "CPU", for every variant, so the
    // feature list is the only variant-identifying signal available through this API).
    {
        char have_buf[256] = "";
        for (const ggml_backend_feature * f = features; f && f->name; ++f) {
            if (have_buf[0]) {
                strncat(have_buf, " ", sizeof(have_buf) - strlen(have_buf) - 1);
            }
            strncat(have_buf, f->name, sizeof(have_buf) - strlen(have_buf) - 1);
        }
        fprintf(stderr, "aidevgenengine: CPU backend loaded, features: %s\n",
                have_buf[0] ? have_buf : "(none)");
        // the aidevgen release tag, distinct from llama.cpp's own internal build-number scheme
        // printed elsewhere (llama_print_build_info) -- real outside testers have confused the two.
        fprintf(stderr, "aidevgenengine: release %s\n", AIDEVGEN_VERSION);
    }

    const std::string missing = aidev_isa_missing(features, aidev_isa_read_cpu_features());
    if (missing.empty()) {
        return; // every instruction set the loaded CPU backend needs is present
    }
    // In a GGML_BACKEND_DL build this should be unreachable (the loader already would not have
    // picked a variant the running CPU does not support -- see the file header comment); reaching
    // it anyway means the loader's own feature detection disagrees with this file's independent
    // cpuid read, which is exactly the "genuinely unusable" case worth failing closed for.
    fprintf(stderr,
            "aidevgenengine: this processor has no %s (or the operating system has not switched "
            "it on), which the loaded CPU backend was built assuming (likely a native "
            "-march=native / /arch:AVX2-or-similar build run on a different, older machine than "
            "it was built on); running it here would crash with an "
            "illegal instruction instead of a useful error. Rebuild for this CPU with a lower "
            "target instruction set, or set AIDEV_ISA_CHECK=0 to skip this check.\n",
            missing.c_str());
    fflush(stderr);
    exit(1);
#endif
}
