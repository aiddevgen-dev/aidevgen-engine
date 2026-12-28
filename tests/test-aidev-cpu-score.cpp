// Which processor library is chosen, and what the start-up guard says: decided by the processor's feature bits AND by
// the registers the operating system has switched on (XCR0). On made-up processors, no backend library is loaded.
//   ggml/src/ggml-cpu/arch/x86/cpu-feats.cpp   the score of a library, compiled here once per library
//   src/aidev-isa-check.cpp                    the guard in llama_backend_init()
#include "ggml-backend-impl.h"

#include <cstdio>

#if defined(__x86_64__) || (defined(_MSC_VER) && defined(_M_AMD64))

// everything the two files include: they are included inside namespaces below
#ifdef _MSC_VER
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#include <array>
#include <bitset>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// the exported entry point is not needed here, and there would be fourteen of it
#undef  GGML_BACKEND_DL_SCORE_IMPL
#define GGML_BACKEND_DL_SCORE_IMPL(score_fn)

// the libraries with the same features as in ggml/src/CMakeLists.txt, ordered so that each one adds to the one before
#define SCORE_SOURCE "../ggml/src/ggml-cpu/arch/x86/cpu-feats.cpp"
namespace x64 {
#include SCORE_SOURCE
}
#define GGML_SSE42
namespace sse42 {
#include SCORE_SOURCE
}
#define GGML_AVX
namespace sandybridge {
#include SCORE_SOURCE
}
#define GGML_F16C
namespace ivybridge {
#include SCORE_SOURCE
}
#define GGML_FMA
namespace piledriver {
#include SCORE_SOURCE
}
#define GGML_AVX2
#define GGML_BMI2
namespace haswell {
#include SCORE_SOURCE
}
#define GGML_AVX_VNNI
namespace alderlake {
#include SCORE_SOURCE
}
#undef GGML_AVX_VNNI
#define GGML_AVX512
namespace skylakex {
#include SCORE_SOURCE
}
#define GGML_AVX512_VBMI
namespace cannonlake {
#include SCORE_SOURCE
}
#define GGML_AVX512_VNNI
namespace icelake {
#include SCORE_SOURCE
}
#define GGML_AVX512_BF16
namespace zen4 {
#include SCORE_SOURCE
}
#define GGML_AMX_TILE
#define GGML_AMX_INT8
namespace sapphirerapids {
#include SCORE_SOURCE
}
#undef GGML_AMX_TILE
#undef GGML_AMX_INT8
#undef GGML_AVX512_VBMI
namespace cooperlake {
#include SCORE_SOURCE
}
#undef GGML_AVX512_BF16
namespace cascadelake {
#include SCORE_SOURCE
}

// the guard asks the loaded library through the registry; only its pure parts are used here, so nothing has to be linked
#define ggml_backend_reg_by_name(name)               ((ggml_backend_reg_t) nullptr)
#define ggml_backend_reg_get_proc_address(reg, name) ((void) (reg), (void *) nullptr)
#include "../src/aidev-isa-check.cpp"

static int g_checks = 0;
static int g_fail   = 0;

static void check(bool ok, const std::string & what) {
    g_checks++;
    if (!ok) {
        g_fail++;
        printf("FAILED: %s\n", what.c_str());
    }
}

struct processor {
    const char * name;
    uint32_t ecx1, ebx7, ecx7, edx7, eax71; // CPUID leaf 1, leaf 7, leaf 7 subleaf 1
};

struct library {
    const char * name;
    int (*score)(const processor & p, uint64_t xcr0);
    int full; // the score where every instruction is present and switched on
};

template <typename T> static T bits_of(const processor & p, uint64_t xcr0) {
    T is;
    is.f_1_ecx   = p.ecx1;
    is.f_7_ebx   = p.ebx7;
    is.f_7_ecx   = p.ecx7;
    is.f_7_edx   = p.edx7;
    is.f_7_1_eax = p.eax71;
    is.xcr0      = xcr0;
    return is;
}

#define LIBRARY(lib, full) { #lib, [](const processor & p, uint64_t xcr0) { \
    auto is = bits_of<lib::cpuid_x86>(p, xcr0); \
    return lib::ggml_backend_cpu_x86_score(is); }, full }

static const library LIBS[] = {
    LIBRARY(x64,               1),
    LIBRARY(sse42,             5),
    LIBRARY(sandybridge,      21),
    LIBRARY(ivybridge,        23),
    LIBRARY(piledriver,       24),
    LIBRARY(haswell,          64),
    LIBRARY(alderlake,       128),
    LIBRARY(skylakex,        192),
    LIBRARY(cannonlake,      448),
    LIBRARY(cascadelake,    1216),
    LIBRARY(icelake,        1472),
    LIBRARY(cooperlake,     1728),
    LIBRARY(zen4,           1984),
    LIBRARY(sapphirerapids, 4032),
};
static const int N_LIBS = sizeof(LIBS) / sizeof(LIBS[0]);

static const uint32_t OSXSAVE_BIT = 1u << 27;

static const uint64_t XCR0_SSE    = 0x3;     // x87 and SSE only
static const uint64_t XCR0_AVX    = 0x7;     // + the 256-bit registers
static const uint64_t XCR0_AVX512 = 0xe7;    // + opmask and the 512-bit registers
static const uint64_t XCR0_AMX    = 0x600e7; // + AMX tiles

static const processor ALL_BITS = { "all bits", 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff };

// exactly the first n_on libraries of the list may be chosen, each with its full score
static void check_all_bits(const processor & p, uint64_t xcr0, int n_on, const char * when) {
    for (int i = 0; i < N_LIBS; ++i) {
        const int got  = LIBS[i].score(p, xcr0);
        const int want = i < n_on ? LIBS[i].full : 0;
        char msg[160];
        snprintf(msg, sizeof(msg), "%s, XCR0 0x%llx: %s scores %d, expected %d",
                when, (unsigned long long) xcr0, LIBS[i].name, got, want);
        check(got == want, msg);
    }
}

static std::string best(const processor & p, uint64_t xcr0) {
    std::string name = "none";
    int best_score = 0;
    for (const auto & lib : LIBS) {
        const int s = lib.score(p, xcr0);
        if (s > best_score) {
            best_score = s;
            name = lib.name;
        }
    }
    return name;
}

static void check_best(const processor & p, uint64_t xcr0, const char * want) {
    const std::string got = best(p, xcr0);
    char msg[160];
    snprintf(msg, sizeof(msg), "%s, XCR0 0x%llx: chooses %s, expected %s", p.name, (unsigned long long) xcr0, got.c_str(), want);
    check(got == want, msg);
}

static void test_scores() {
    // how many of the list need no more than: SSE, AVX, AVX-512, everything
    const int n_sse = 2, n_avx = 7, n_avx512 = 13, n_amx = 14;

    check_all_bits(ALL_BITS, XCR0_SSE,    n_sse,    "every feature bit set");
    check_all_bits(ALL_BITS, XCR0_AVX,    n_avx,    "every feature bit set");
    check_all_bits(ALL_BITS, XCR0_AVX512, n_avx512, "every feature bit set");
    check_all_bits(ALL_BITS, XCR0_AMX,    n_amx,    "every feature bit set");

    // a part of a register set is as good as nothing
    check_all_bits(ALL_BITS, 0x1,     n_sse,    "SSE and AVX state off");
    check_all_bits(ALL_BITS, 0x5,     n_sse,    "AVX without SSE state");
    check_all_bits(ALL_BITS, 0xe3,    n_sse,    "AVX-512 without AVX state");
    check_all_bits(ALL_BITS, 0x27,    n_avx,    "opmask state only");
    check_all_bits(ALL_BITS, 0x67,    n_avx,    "upper 16 registers off");
    check_all_bits(ALL_BITS, 0xc7,    n_avx,    "opmask state off");
    check_all_bits(ALL_BITS, 0x200e7, n_avx512, "AMX configuration without data");
    check_all_bits(ALL_BITS, 0x400e7, n_avx512, "AMX data without configuration");
    check_all_bits(ALL_BITS, 0x60007, n_avx,    "AMX without AVX-512 state");

    // without OSXSAVE nothing is known to be switched on, whatever stands in the XCR0 value
    processor no_osxsave = ALL_BITS;
    no_osxsave.ecx1 &= ~OSXSAVE_BIT;
    for (uint64_t xcr0 : { (uint64_t) 0, XCR0_SSE, XCR0_AVX, XCR0_AVX512, XCR0_AMX }) {
        check_all_bits(no_osxsave, xcr0, n_sse, "OSXSAVE clear");
    }
}

static void test_processors() {
    //                             leaf 1 ecx  leaf 7 ebx  leaf 7 ecx  leaf 7 edx  leaf 7.1 eax
    const processor nehalem    = { "Nehalem",         0x0098e3bd, 0x00000000, 0x00000000, 0x00000000, 0x00000000 };
    const processor sandy      = { "Sandy Bridge",    0x1fbae3ff, 0x00000000, 0x00000000, 0x00000000, 0x00000000 };
    const processor zen3       = { "Zen 3",           0xfed83203, 0x219c93a9, 0x00400684, 0x00000010, 0x00000000 };
    const processor alder      = { "Alder Lake",      0x7ffafbbf, 0x239ca7eb, 0x984007ac, 0xfc18c410, 0x00400810 };
    const processor skylake_x  = { "Skylake-X",       0x7ffefbff, 0xd39ffffb, 0x00000000, 0xbc000400, 0x00000000 };
    const processor zen4_cpu   = { "Zen 4",           0x7ef8320b, 0xf1bf97a9, 0x00405fce, 0x10000010, 0x00000020 };
    const processor sapphire   = { "Sapphire Rapids", 0x7ffefbff, 0xf3bfbfeb, 0xfb417ffe, 0xffdd4432, 0x00001c30 };

    // with everything switched on: the choice the engine has always made
    check_best(nehalem,   0,           "sse42");
    check_best(sandy,     XCR0_AVX,    "sandybridge");
    check_best(zen3,      XCR0_AVX,    "haswell");
    check_best(alder,     XCR0_AVX,    "alderlake");
    check_best(skylake_x, XCR0_AVX512, "skylakex");
    check_best(zen4_cpu,  XCR0_AVX512, "zen4");
    check_best(sapphire,  XCR0_AMX,    "sapphirerapids");

    // with a part switched off: the best one that can run
    check_best(sapphire,  XCR0_AVX512, "zen4");
    check_best(sapphire,  XCR0_AVX,    "alderlake");
    check_best(zen4_cpu,  XCR0_AVX,    "haswell");
    check_best(skylake_x, XCR0_AVX,    "haswell");
    for (const processor & p : { sandy, zen3, alder, skylake_x, zen4_cpu, sapphire }) {
        check_best(p, XCR0_SSE, "sse42");
    }
}

static void test_guard() {
    const ggml_backend_feature x64_lib[]     = { { "SSE3", "1" }, { nullptr, nullptr } };
    const ggml_backend_feature sandy_lib[]   = { { "SSE3", "1" }, { "AVX", "1" }, { nullptr, nullptr } };
    const ggml_backend_feature haswell_lib[] = { { "AVX", "1" }, { "AVX2", "1" }, { "F16C", "1" }, { "FMA", "1" }, { "BMI2", "1" }, { nullptr, nullptr } };
    const ggml_backend_feature skx_lib[]     = { { "AVX", "1" }, { "AVX2", "1" }, { "F16C", "1" }, { "FMA", "1" }, { "BMI2", "1" }, { "AVX512", "1" }, { nullptr, nullptr } };

    const auto missing = [](const ggml_backend_feature * lib, uint32_t ecx1, uint32_t ebx7, uint64_t xcr0) {
        return aidev_isa_missing(lib, aidev_isa_features_from_bits(ecx1, ebx7, xcr0));
    };
    const uint32_t all = 0xffffffff;

    check(missing(x64_lib,     all, all, XCR0_SSE)    == "",                       "guard: x64 needs no wide registers");
    check(missing(sandy_lib,   all, all, XCR0_SSE)    == "avx",                    "guard: sandybridge with AVX switched off");
    check(missing(haswell_lib, all, all, XCR0_SSE)    == "avx fma f16c avx2",      "guard: haswell with AVX switched off");
    check(missing(skx_lib,     all, all, XCR0_SSE)    == "avx fma f16c avx2 avx512f", "guard: skylakex with AVX switched off");
    check(missing(haswell_lib, all, all, XCR0_AVX)    == "",                       "guard: haswell with AVX on");
    check(missing(skx_lib,     all, all, XCR0_AVX)    == "avx512f",                "guard: skylakex with AVX-512 switched off");
    check(missing(skx_lib,     all, all, XCR0_AVX512) == "",                       "guard: skylakex with AVX-512 on");
    check(missing(haswell_lib, all & ~OSXSAVE_BIT, all, XCR0_AVX) == "avx fma f16c avx2", "guard: OSXSAVE clear");
    check(missing(haswell_lib, 0x1fbae3ff, 0, XCR0_AVX) == "fma f16c avx2 bmi2",   "guard: haswell on Sandy Bridge");
    check(missing(nullptr,     0, 0, 0)               == "",                       "guard: a library without a feature list");
}

// the made-up processors above bring their own XCR0, so this is the only place that sees whether the real one is read:
// without it every PC would fall back to the sse42 library. The guard reads the processor by itself, it is the second opinion.
static void test_this_pc() {
    const haswell::cpuid_x86 host;
    const bool osxsave = host.f_1_ecx[27];
    check(!osxsave || (host.xcr0 & 1), "this PC: OSXSAVE is set, but XCR0 was not read (bit 0 is always 1)");

    const aidev_isa_cpu_features have = aidev_isa_read_cpu_features();
    const int score_avx  = sandybridge::ggml_backend_cpu_x86_score();
    const int score_avx2 = haswell::ggml_backend_cpu_x86_score();
    if (have.avx) {
        check(score_avx > 0, "this PC: AVX is there and switched on, but the sandybridge library scores 0");
    }
    if (have.avx && have.avx2 && have.fma && have.f16c && have.bmi2) {
        check(score_avx2 > 0, "this PC: AVX2 is there and switched on, but the haswell library scores 0");
    }
    printf("this PC: XCR0 0x%llx, sandybridge scores %d, haswell scores %d\n",
            (unsigned long long) host.xcr0, score_avx, score_avx2);
}

static void print_table() {
    printf("%-16s", "XCR0");
    for (uint64_t xcr0 : { XCR0_SSE, XCR0_AVX, XCR0_AVX512, XCR0_AMX }) {
        printf(" %8llx", (unsigned long long) xcr0);
    }
    printf("\n");
    for (const auto & lib : LIBS) {
        printf("%-16s", lib.name);
        for (uint64_t xcr0 : { XCR0_SSE, XCR0_AVX, XCR0_AVX512, XCR0_AMX }) {
            printf(" %8d", lib.score(ALL_BITS, xcr0));
        }
        printf("\n");
    }
}

int main() {
    test_scores();
    test_processors();
    test_guard();
    test_this_pc();
    print_table();
    printf("test-aidev-cpu-score: %d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}

#else

int main() {
    printf("test-aidev-cpu-score: skipped, not an x86-64 processor\n");
    return 0;
}

#endif
