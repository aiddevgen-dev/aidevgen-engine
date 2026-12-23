// tests for the pure part of the aidevgen launcher (tools/aidevgen-launcher/launcher-core.cpp,
// tools/aidevgen-launcher/launcher-memory.cpp)
//
// standalone build, no CMake tree needed:
//   clang++ -std=c++17 -I tools/aidevgen-launcher tests/test-aidevgen-launcher.cpp tools/aidevgen-launcher/launcher-core.cpp tools/aidevgen-launcher/launcher-memory.cpp -o test-launcher

#include "launcher-core.h"
#include "launcher-memory.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

#ifdef _WIN32
// only for the round trip through the real Windows parser (test_win_cmdline_roundtrip)
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#    include <shellapi.h>
#    pragma comment(lib, "shell32.lib")
#endif

static int g_checks = 0;
static int g_failed = 0;

#define CHECK(cond) do {                                                     \
        ++g_checks;                                                          \
        if (!(cond)) {                                                       \
            ++g_failed;                                                      \
            fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
        }                                                                    \
    } while (0)

static const uint64_t MiB = 1024ull * 1024;
static const uint64_t GiB = 1024ull * 1024 * 1024;

static bool contains(const std::string & s, const std::string & sub) {
    return s.find(sub) != std::string::npos;
}

static bool has_token(const std::vector<std::string> & args, const std::string & tok) {
    for (const auto & a : args) {
        if (a == tok) {
            return true;
        }
    }
    return false;
}

// true if `key` is immediately followed by `value` somewhere in args
static bool has_pair(const std::vector<std::string> & args, const std::string & key, const std::string & value) {
    for (size_t i = 0; i + 1 < args.size(); ++i) {
        if (args[i] == key && args[i + 1] == value) {
            return true;
        }
    }
    return false;
}

static hw_info make_hw(uint64_t ram, int logical, bool smt, std::vector<hw_info::gpu> gpus) {
    hw_info hw;
    hw.ram_bytes     = ram;
    hw.logical_cores = logical;
    hw.smt           = smt;
    hw.gpus          = std::move(gpus);
    return hw;
}

// with a measured physical core count (make_hw leaves it 0 = unknown, which falls back to logical/2 with SMT)
static hw_info make_hw_phys(uint64_t ram, int logical, int physical, bool smt) {
    hw_info hw = make_hw(ram, logical, smt, {});
    hw.physical_cores = physical;
    return hw;
}

// also carries the hybrid-CPU P-core fields (as detect_perf_cores() would have filled them)
static hw_info make_hw_hybrid(uint64_t ram, int logical, int physical, bool smt, int perf_cores,
                               const std::string & perf_core_mask) {
    hw_info hw          = make_hw_phys(ram, logical, physical, smt);
    hw.perf_cores       = perf_cores;
    hw.perf_core_mask   = perf_core_mask;
    return hw;
}

// one physical core's (EfficiencyClass, logical CPU ids) pair, for detect_perf_cores()
static cpu_core_class core(int efficiency_class, std::vector<int> logical_cpus) {
    cpu_core_class c;
    c.efficiency_class = efficiency_class;
    c.logical_cpus     = std::move(logical_cpus);
    return c;
}

static hw_info::gpu make_gpu(const std::string & backend, const std::string & dev, uint64_t free_b, uint64_t total_b) {
    hw_info::gpu g;
    g.backend     = backend;
    g.dev_name    = dev;
    g.vram_free   = free_b;
    g.vram_total  = total_b;
    g.description = "NVIDIA GeForce RTX 3060";
    return g;
}

static void test_choose_cuda_12gb_64gb() {
    auto p = choose(make_hw(64 * GiB, 24, true, { make_gpu("CUDA", "CUDA0", 11 * GiB, 12 * GiB) }));
    CHECK(p.model == model_kind::cherry);
    CHECK(p.backend == "CUDA");
    CHECK(p.device == "CUDA0");
    CHECK(p.moe_cache_mib == 7056); // 11264 - 4000 is over the cap
    CHECK(p.threads == 1);
    CHECK(p.threads_batch == 8);
    CHECK(!p.reason.empty());
}

static void test_choose_cuda_cap() {
    auto p = choose(make_hw(64 * GiB, 24, true, { make_gpu("CUDA", "CUDA0", 20 * GiB, 24 * GiB) }));
    CHECK(p.model == model_kind::cherry);
    CHECK(p.moe_cache_mib == 7056);
}

static void test_choose_cache_floor() {
    // CUDA: 8000.5 MiB - 4000 -> 4000. Vulkan: 0.6 * 8000.5 MiB = 4800.3 -> 4800
    auto p = choose(make_hw(64 * GiB, 8, false, { make_gpu("CUDA", "CUDA0", 8000 * MiB + MiB / 2, 12 * GiB) }));
    CHECK(p.moe_cache_mib == 4000);
    auto vk = choose(make_hw(64 * GiB, 8, false, { make_gpu("Vulkan", "Vulkan0", 8000 * MiB + MiB / 2, 12 * GiB) }));
    CHECK(vk.moe_cache_mib == 4800);
}

static void test_choose_cuda_little_free_vram() {
    // other programs hold most of the card: the smallest cache, and the CPU computes a share of the experts
    auto p = choose(make_hw(64 * GiB, 24, true, { make_gpu("CUDA", "CUDA0", 4000 * MiB, 12 * GiB) }));
    CHECK(p.moe_cache_mib == 1000);
    CHECK(p.threads == 6);
    CHECK(p.threads_batch == 6);
    auto args = build_args(p, 8080, "D:/x");
    CHECK(has_pair(args, "--moe-cache-cpu-share", "0.25"));
    CHECK(has_pair(args, "-t", "6"));
    CHECK(has_pair(args, "-tb", "6"));
}

static void test_choose_vulkan_when_no_cuda() {
    auto p = choose(make_hw(32 * GiB, 16, true, { make_gpu("Vulkan", "Vulkan0", 11 * GiB, 12 * GiB) }));
    CHECK(p.model == model_kind::cherry);
    CHECK(p.backend == "Vulkan");
    CHECK(p.device == "Vulkan0");
    CHECK(p.moe_cache_mib == 6758);
}

static void test_choose_prefers_cuda_over_vulkan() {
    // the same card is usually reported by both backends; Vulkan listed first on purpose
    auto p = choose(make_hw(64 * GiB, 24, true, {
        make_gpu("Vulkan", "Vulkan0", 11 * GiB, 12 * GiB),
        make_gpu("CUDA",   "CUDA0",   11 * GiB, 12 * GiB),
    }));
    CHECK(p.model == model_kind::cherry);
    CHECK(p.backend == "CUDA");
    CHECK(p.device == "CUDA0");
}

static void test_choose_picks_biggest_cuda_card() {
    auto p = choose(make_hw(64 * GiB, 24, true, {
        make_gpu("CUDA", "CUDA0", 7 * GiB,  8 * GiB),
        make_gpu("CUDA", "CUDA1", 15 * GiB, 16 * GiB),
    }));
    CHECK(p.model == model_kind::cherry);
    CHECK(p.device == "CUDA1");
}

static void test_choose_gpu_too_small_falls_to_cpu() {
    auto p = choose(make_hw(48 * GiB, 24, true, { make_gpu("CUDA", "CUDA0", 5 * GiB, 6 * GiB) }));
    CHECK(p.model == model_kind::mango);
    CHECK(p.backend == "CPU");
    CHECK(p.device == "none");
    CHECK(p.moe_cache_mib == 0);
}

static void test_choose_gpu_ok_but_ram_low() {
    // RAM too low for Cherry even with a usable GPU, but inside the low-memory band (15 GiB <= RAM < the
    // Kiwi cutoff): Kiwi on the CPU, low_ram true - not a refusal, and no GPU-specific sentence any more
    auto p = choose(make_hw(16 * GiB, 24, true, { make_gpu("CUDA", "CUDA0", 11 * GiB, 12 * GiB) }));
    CHECK(p.model == model_kind::kiwi);
    CHECK(p.low_ram);
    CHECK(p.backend == "CPU");
    CHECK(p.device == "none");
    CHECK(!contains(p.reason, "24 GB"));
    CHECK(!contains(p.reason, "graphics card"));
}

static void test_choose_vram_8gb_class() {
    // an "8 GB" card reports a little under 8 GiB total; the cutoff is 7.5 GiB (7680 MiB) of TOTAL VRAM
    auto p8 = choose(make_hw(32 * GiB, 8, false, { make_gpu("CUDA", "CUDA0", 7 * GiB, 8191 * MiB) }));
    CHECK(p8.model == model_kind::cherry);
    CHECK(p8.device == "CUDA0");
    CHECK(p8.moe_cache_mib == 3168); // the cache still follows FREE VRAM: 7168 - 4000

    auto vk8 = choose(make_hw(32 * GiB, 8, false, { make_gpu("Vulkan", "Vulkan0", 7 * GiB, 8191 * MiB) }));
    CHECK(vk8.model == model_kind::cherry);
    CHECK(vk8.backend == "Vulkan");

    // a 7 GiB report is not an 8 GB class card: CPU rules
    CHECK(choose(make_hw(48 * GiB, 8, false, { make_gpu("CUDA", "CUDA0", 6 * GiB, 7 * GiB) })).model == model_kind::mango);
    CHECK(choose(make_hw(30 * GiB, 8, false, { make_gpu("CUDA", "CUDA0", 6 * GiB, 7 * GiB) })).model == model_kind::kiwi);

    // the boundary itself, both sides
    CHECK(choose(make_hw(64 * GiB, 8, false, { make_gpu("CUDA", "CUDA0", 7 * GiB, 7680 * MiB) })).model == model_kind::cherry);
    CHECK(choose(make_hw(64 * GiB, 8, false, { make_gpu("CUDA", "CUDA0", 7 * GiB, 7680 * MiB - 1) })).model == model_kind::mango);

    // the summary shows such a card as "8 GB"
    auto hw = make_hw(32 * GiB, 8, false, { make_gpu("CUDA", "CUDA0", 7 * GiB, 8191 * MiB) });
    CHECK(contains(summary_line(hw, choose(hw)), "RTX 3060 8 GB"));
}

static void test_choose_thresholds_exact() {
    // "24/26/40 GB" PCs report a little less than that many GiB of total physical RAM, so the cutoffs carry a
    // tolerance (like the 7.5 GiB VRAM one): Cherry >= 23.5 GiB, Kiwi (normal) >= 25.5 GiB, Mango >= 39 GiB;
    // low-memory Kiwi is the row below that, down to exactly 15 GiB ("16 GB", no fractional tolerance); each
    // threshold inclusive
    const auto gpu8 = make_gpu("CUDA", "CUDA0", 7 * GiB, 8 * GiB);
    CHECK(choose(make_hw(23 * GiB + 512 * MiB, 8, false, { gpu8 })).model == model_kind::cherry);
    // just below the Cherry cutoff, but still well inside the low-memory band: Kiwi on the CPU, not a
    // refusal (this is the case the old "with its graphics card it needs at least 24 GB" sentence covered)
    {
        const auto p = choose(make_hw(23 * GiB + 512 * MiB - 1, 8, false, { gpu8 }));
        CHECK(p.model == model_kind::kiwi && p.low_ram);
    }
    CHECK(choose(make_hw(39 * GiB, 8, false, {})).model == model_kind::mango);
    CHECK(choose(make_hw(39 * GiB - 1, 8, false, {})).model == model_kind::kiwi);
    CHECK(choose(make_hw(25 * GiB + 512 * MiB, 8, false, {})).model == model_kind::kiwi);
    CHECK(!choose(make_hw(25 * GiB + 512 * MiB, 8, false, {})).low_ram);
    // just below the normal-Kiwi cutoff: low-memory Kiwi, not a refusal
    {
        const auto p = choose(make_hw(25 * GiB + 512 * MiB - 1, 8, false, {}));
        CHECK(p.model == model_kind::kiwi && p.low_ram);
    }

    // the low-memory cutoff itself (15 GiB, "16 GB"), both sides
    CHECK(choose(make_hw(15 * GiB, 8, false, {})).model == model_kind::kiwi);
    CHECK(choose(make_hw(15 * GiB, 8, false, {})).low_ram);
    CHECK(choose(make_hw(15 * GiB - 1, 8, false, {})).model == model_kind::none);

    // real reports of "24 / 32 / 40 / 64 GB" PCs (total physical RAM slightly under the nominal size)
    CHECK(choose(make_hw(23 * GiB + 800 * MiB, 8, false, { gpu8 })).model == model_kind::cherry); // "24 GB"
    CHECK(choose(make_hw(31 * GiB + 800 * MiB, 8, false, {})).model == model_kind::kiwi);           // "32 GB"
    CHECK(choose(make_hw(39 * GiB + 800 * MiB, 8, false, {})).model == model_kind::mango);          // "40 GB"
    CHECK(choose(make_hw(63 * GiB + 800 * MiB, 8, false, {})).model == model_kind::mango);          // "64 GB"

    // below the Cherry cutoff but inside the low-memory band, even with a usable graphics card present:
    // the old GPU-specific sentence is gone - this is the plain low-memory reason, naming the smaller
    // model, not a refusal
    const auto low_gpu = choose(make_hw(23 * GiB, 8, false, { gpu8 }));
    CHECK(low_gpu.model == model_kind::kiwi && low_gpu.low_ram);
    CHECK(contains(low_gpu.reason, "This PC has 23 GB")); // sentence-initial now (it names no GPU any more)
    CHECK(!contains(low_gpu.reason, "graphics card") && !contains(low_gpu.reason, "24 GB"));

    // below the normal-Kiwi cutoff but inside the low-memory band, with no GPU either: likewise no refusal
    const auto low_cpu = choose(make_hw(25 * GiB, 8, false, {}));
    CHECK(low_cpu.model == model_kind::kiwi && low_cpu.low_ram);
    CHECK(contains(low_cpu.reason, "This PC has 25 GB"));

    // truly below the low-memory band: the new refusal names the nominal 16 GB, not 26 GB
    const auto refused = choose(make_hw(14 * GiB, 8, false, {}));
    CHECK(refused.model == model_kind::none);
    CHECK(contains(refused.reason, "at least 16 GB") && contains(refused.reason, "this PC has 14 GB"));
}

static void test_choose_no_gpu_backend() {
    auto p48 = choose(make_hw(48 * GiB, 24, true, {}));
    CHECK(p48.model == model_kind::mango);
    CHECK(p48.backend == "CPU");
    CHECK(p48.device == "none");

    auto p30 = choose(make_hw(30 * GiB, 24, true, {}));
    CHECK(p30.model == model_kind::kiwi);
    CHECK(!p30.low_ram);
    CHECK(p30.backend == "CPU");
    CHECK(p30.device == "none");

    // the low-memory band (15 GiB <= RAM < the Kiwi cutoff, "16-26 GB"): still Kiwi, flagged low_ram
    auto p20 = choose(make_hw(20 * GiB, 24, true, {}));
    CHECK(p20.model == model_kind::kiwi);
    CHECK(p20.low_ram);
    CHECK(p20.backend == "CPU");
    CHECK(p20.device == "none");
    CHECK(contains(p20.reason, "low-memory mode"));
    CHECK(contains(p20.reason, "Replies will be slow."));

    // below that: the new refusal text names 16 GB, not 26 GB
    auto p12 = choose(make_hw(12 * GiB, 24, true, {}));
    CHECK(p12.model == model_kind::none);
    CHECK(contains(p12.reason, "16 GB"));
    CHECK(contains(p12.reason, "12 GB"));
    CHECK(contains(p12.reason, "doesn't have enough memory"));
}

static void test_choose_ram_display_never_contradicts() {
    // just under the low-memory cutoff (14.5 GiB): shown as "14.5 GB", never as "15 GB" next to "needs at
    // least 16 GB" - ram_below()'s one-decimal escape, since round-half-up would otherwise show 15 (the
    // internal cutoff value this PC failed to reach)
    auto p = choose(make_hw(14 * GiB + 512 * MiB, 8, false, {}));
    CHECK(p.model == model_kind::none);
    CHECK(contains(p.reason, "this PC has 14.5 GB"));
    CHECK(!contains(p.reason, "has 15 GB"));
}

// a GPU plan whose server dies before it listens is retried once on the processor, with the CPU row the
// decision table gives for this PC's RAM
static void test_cpu_fallback() {
    const auto gpu = make_gpu("CUDA", "CUDA0", 11 * GiB, 12 * GiB);
    const auto big = cpu_fallback_plan(make_hw(64 * GiB, 24, true, { gpu }));
    CHECK(big.model == model_kind::mango && big.backend == "CPU" && big.device == "none" && big.threads == 12);
    CHECK(cpu_fallback_plan(make_hw(32 * GiB, 24, true, { gpu })).model == model_kind::kiwi);
    // enough RAM for Cherry (>= 23.5 GiB), but this is the CPU-only fallback path: 24 GiB is inside the
    // low-memory band, so it still runs (Kiwi, flagged low_ram) rather than refusing
    const auto small = cpu_fallback_plan(make_hw(24 * GiB, 8, false, { gpu }));
    CHECK(small.model == model_kind::kiwi);
    CHECK(small.low_ram);
    // truly not enough RAM, even for the CPU fallback: the new 16 GB refusal
    const auto tiny = cpu_fallback_plan(make_hw(12 * GiB, 8, false, { gpu }));
    CHECK(tiny.model == model_kind::none);
    CHECK(contains(tiny.reason, "at least 16 GB"));

    CHECK(contains(gpu_fallback_text(model_kind::mango), "The graphics card couldn't run the AI model"));
    CHECK(contains(gpu_fallback_text(model_kind::mango), "switching to the processor"));
    // names the model cpu_fallback_plan(hw) actually picked, and its download size from the one helper
    CHECK(contains(gpu_fallback_text(model_kind::mango), "the Mango model"));
    CHECK(contains(gpu_fallback_text(model_kind::mango), "a separate download of " + model_download_size(model_kind::mango)));
    CHECK(contains(gpu_fallback_text(model_kind::kiwi), "the Kiwi model"));
    CHECK(contains(gpu_fallback_text(model_kind::kiwi), "a separate download of " + model_download_size(model_kind::kiwi)));
    // model none: just the base sentence, no second sentence naming a model that doesn't exist
    CHECK(gpu_fallback_text(model_kind::none) ==
          "The graphics card couldn't run the AI model, so aidevgen is switching to the processor.");

    // which failures are the graphics card's (retry on CPU) and which would fail on the CPU too (don't)
    const std::string cuda_oom = "1.0.0.0 E ggml_backend_cuda_buffer_type_alloc_buffer: allocating 7000.00 MiB on device 0: cudaMalloc failed: out of memory";
    CHECK(should_retry_on_cpu(1, { cuda_oom }));
    CHECK(should_retry_on_cpu(1, { "1.0.0.0 E ggml_vulkan: vk::Device::createComputePipeline: ErrorUnknown" }));
    CHECK(should_retry_on_cpu(0xC0000005ll, {})); // a crash in the GPU driver (GetExitCodeProcess's DWORD)
    CHECK(should_retry_on_cpu(139, {}));          // Linux: 128 + SIGSEGV
    CHECK(!should_retry_on_cpu(0, {}));
    CHECK(!should_retry_on_cpu(1, { "1.0.0.0 E srv  server_run: failed to fetch model metadata: HTTPLIB failed: x" }));
    CHECK(!should_retry_on_cpu(1, { "1.0.0.0 E common_pull_file: error writing to file: x" }));
    CHECK(!should_retry_on_cpu(1, { "1.0.0.0 E srv          init: couldn't bind HTTP server socket, hostname: 127.0.0.1, port: 8080" }));
    CHECK(!should_retry_on_cpu(0xC0000135ll, {}));
}

static void test_threads() {
    CHECK(choose(make_hw(48 * GiB, 24, true,  {})).threads == 12);
    CHECK(choose(make_hw(48 * GiB, 4,  false, {})).threads == 4);
    CHECK(choose(make_hw(48 * GiB, 2,  false, {})).threads == 4);
    CHECK(choose(make_hw(48 * GiB, 2,  true,  {})).threads == 4);
    CHECK(choose(make_hw(48 * GiB, 12, false, {})).threads == 12);
    // the GPU plan uses the same thread rule
    CHECK(choose(make_hw(64 * GiB, 24, true, { make_gpu("CUDA", "CUDA0", 11 * GiB, 12 * GiB) })).threads == 1);
}

static void test_threads_physical_cores() {
    // hybrid i7-12700H style: 6 P-cores with SMT + 8 E-cores = 14 cores, 20 threads (logical/2 would say 10)
    auto hybrid = make_hw_phys(48 * GiB, 20, 14, true);
    CHECK(choose(hybrid).threads == 14);
    CHECK(contains(summary_line(hybrid, choose(hybrid)), "14 cores"));
    // i9-13900K style: 8P (SMT) + 16E = 24 cores, 32 threads
    CHECK(choose(make_hw_phys(48 * GiB, 32, 24, true)).threads == 24);
    CHECK(choose(make_hw_phys(48 * GiB, 24, 12, true)).threads == 12);
    CHECK(choose(make_hw_phys(48 * GiB, 4, 4, false)).threads == 4);
    CHECK(choose(make_hw_phys(48 * GiB, 2, 2, false)).threads == 4);
    CHECK(force_plan("cpu-kiwi", hybrid).threads == 14);
}

// detect_perf_cores(): the pure topology parser, fed a synthetic (EfficiencyClass, logical-CPU ids) list
// instead of the real Win32/sysfs call (which stays in launcher-main.cpp)
static void test_detect_perf_cores() {
    int         perf_cores;
    std::string mask;

    // 8 cores, no E-cores: every core the same class -> no hybrid split
    {
        std::vector<cpu_core_class> cores;
        for (int i = 0; i < 8; ++i) {
            cores.push_back(core(0, { i }));
        }
        detect_perf_cores(cores, perf_cores, mask);
        CHECK(perf_cores == 0);
        CHECK(mask.empty());
    }

    // 16 cores, 2 L3/cache groups (AMD-CCD style), still no E-cores: a cache-domain split must not be
    // mistaken for a P/E split - only EfficiencyClass matters, and this struct carries no cache info at all
    {
        std::vector<cpu_core_class> cores;
        for (int i = 0; i < 16; ++i) {
            cores.push_back(core(0, { i }));
        }
        detect_perf_cores(cores, perf_cores, mask);
        CHECK(perf_cores == 0);
        CHECK(mask.empty());
    }

    // hybrid_mask_applies_to_batch_only: 6 P-cores (HT, logical ids 0-11) + 8 E-cores (ids 12-19)
    {
        std::vector<cpu_core_class> cores;
        for (int i = 0; i < 6; ++i) {
            cores.push_back(core(1, { 2 * i, 2 * i + 1 })); // P-core, both HT siblings
        }
        for (int i = 0; i < 8; ++i) {
            cores.push_back(core(0, { 12 + i }));
        }
        detect_perf_cores(cores, perf_cores, mask);
        CHECK(perf_cores == 6);
        CHECK(mask == "0xfff"); // bits 0-11
    }

    // two_p_cores_keeps_today: 2 P-cores + 8 E-cores - a valid, nonzero mask, but perf_cores stays below
    // the >= 4 gate pick_threads() applies (checked in test_threads_hybrid_batch below)
    {
        std::vector<cpu_core_class> cores = {
            core(1, { 0, 1 }), core(1, { 2, 3 }),
        };
        for (int i = 0; i < 8; ++i) {
            cores.push_back(core(0, { 4 + i }));
        }
        detect_perf_cores(cores, perf_cores, mask);
        CHECK(perf_cores == 2);
        CHECK(mask == "0xf");
    }

    // topology_unknown_keeps_today: no records at all
    {
        detect_perf_cores({}, perf_cores, mask);
        CHECK(perf_cores == 0);
        CHECK(mask.empty());
    }

    // perf_core_mask_empty_above_64_logical_cpus: 40 P-cores (ids 0-39) + 30 E-cores (ids 40-69, past 63)
    {
        std::vector<cpu_core_class> cores;
        for (int i = 0; i < 40; ++i) {
            cores.push_back(core(1, { i }));
        }
        for (int i = 0; i < 30; ++i) {
            cores.push_back(core(0, { 40 + i }));
        }
        detect_perf_cores(cores, perf_cores, mask);
        CHECK(perf_cores == 40); // the count is still known...
        CHECK(mask.empty());     // ...but no single 64-bit mask can be trusted for the whole machine
    }
}

// group_linux_cpus(): fix round 1 - an HT sibling must collapse into its physical core's one record,
// never count as a second core (the bug the reviewer caught: 6 P-cores x 2 threads previously produced
// perf_cores 12, not 6)
static void test_group_linux_cpus() {
    std::vector<linux_cpu_info> cpus;
    // 6 P-cores, 2 threads each: logical ids 0-11, core_id 0-5, one package, capacity 1024
    for (int c = 0; c < 6; ++c) {
        for (int t = 0; t < 2; ++t) {
            linux_cpu_info info;
            info.cpu        = c * 2 + t;
            info.core_id    = c;
            info.package_id = 0;
            info.capacity   = 1024;
            cpus.push_back(info);
        }
    }
    // 8 E-cores, 1 thread each: logical ids 12-19, core_id 6-13, same package, capacity 512
    for (int c = 0; c < 8; ++c) {
        linux_cpu_info info;
        info.cpu        = 12 + c;
        info.core_id    = 6 + c;
        info.package_id = 0;
        info.capacity   = 512;
        cpus.push_back(info);
    }
    CHECK(cpus.size() == 20); // 12 P logical ids + 8 E logical ids

    auto records = group_linux_cpus(cpus);
    CHECK(records.size() == 14); // 6 P-core records + 8 E-core records, siblings merged

    int         perf_cores;
    std::string mask;
    detect_perf_cores(records, perf_cores, mask);
    CHECK(perf_cores == 6);
    CHECK(mask == "0xfff"); // every P-core sibling id, 0-11, both threads of all 6 P-cores

    // no cpus at all (a missing /sys file upstream never calls this with any data): empty in, empty out,
    // which detect_perf_cores() already reports as "unknown"
    CHECK(group_linux_cpus({}).empty());
}

// pick_threads()'s batch-thread side effect, end to end through choose()/cpu_fallback_plan()/force_plan()
// and build_args()
static void test_threads_hybrid_batch() {
    // 6P(HT)+8E, P-core mask 0xfff: threads unchanged (14, reply threads use the P+E physical count),
    // threads_batch/cpu_mask_batch filled in because perf_cores (6) >= 4
    auto hybrid = make_hw_hybrid(48 * GiB, 20, 14, true, 6, "0xfff");
    auto p      = choose(hybrid);
    CHECK(p.threads == 14);
    CHECK(p.threads_batch == 6);
    CHECK(p.cpu_mask_batch == "0xfff");

    auto args = build_args(p, 8080, "D:/x");
    CHECK(has_pair(args, "-tb", "6"));
    CHECK(has_pair(args, "-Cb", "0xfff"));
    CHECK(!has_token(args, "--cpu-strict-batch")); // non-strict default
    CHECK(!has_token(args, "-C"));                 // no mask on the decode/reply thread pool
    CHECK(!has_token(args, "--cpu-strict"));

    CHECK(force_plan("cpu-kiwi", hybrid).threads_batch == 6);

    // two_p_cores_keeps_today: perf_cores (2) is below the >= 4 gate - no mask on either pool, even
    // though perf_core_mask itself is a valid, nonzero value
    auto two_p = make_hw_hybrid(48 * GiB, 10, 10, false, 2, "0xf");
    auto p2    = choose(two_p);
    CHECK(p2.threads == 10);
    CHECK(p2.threads_batch == 0);
    CHECK(p2.cpu_mask_batch.empty());
    CHECK(!has_token(build_args(p2, 8080, "D:/x"), "-tb"));

    // topology_unknown_keeps_today: defaults (perf_cores 0, mask "") - today's count, no batch mask
    auto unknown = make_hw(48 * GiB, 8, false, {});
    auto p3      = choose(unknown);
    CHECK(p3.threads == 8);
    CHECK(p3.threads_batch == 0);
    CHECK(p3.cpu_mask_batch.empty());

    // perf_core_mask_empty_above_64_logical_cpus: perf_cores known (40, so threads_batch gets set) but
    // the mask stays empty - build_args must not emit a bare -tb without the -Cb that makes it safe
    auto over64 = make_hw_hybrid(48 * GiB, 70, 70, false, 40, "");
    auto p4     = choose(over64);
    CHECK(p4.threads_batch == 40);
    CHECK(p4.cpu_mask_batch.empty());
    CHECK(!has_token(build_args(p4, 8080, "D:/x"), "-tb"));
    CHECK(!has_token(build_args(p4, 8080, "D:/x"), "-Cb"));
}

static void test_threads_override() {
    launch_plan p;
    p.threads        = 14;
    p.threads_batch  = 6;
    p.cpu_mask_batch = "0xfff";

    for (const std::string & bad : { std::string("0"), std::string("abc"), std::string("9999"),
                                      std::string("C:\\x.gguf") }) {
        std::string error;
        CHECK(!apply_threads_override(p, bad, error));
        CHECK(error == "--threads needs a whole number from 1 to 256.");
        CHECK(!contains(error, bad)); // the value is never echoed
        // a rejected value leaves the plan untouched
        CHECK(p.threads == 14);
        CHECK(p.threads_batch == 6);
        CHECK(p.cpu_mask_batch == "0xfff");
    }

    std::string ok_error;
    CHECK(apply_threads_override(p, "10", ok_error));
    CHECK(p.threads == 10);
    CHECK(p.threads_batch == 0);
    CHECK(p.cpu_mask_batch.empty());
}

static void test_physical_cores_from_cpuinfo() {
    // hybrid: P-cores (core id 0,4,..,20) appear twice (SMT), E-cores (core id 24..31) once -> 14
    std::string hybrid;
    int proc = 0;
    for (int c = 0; c < 6; ++c) {
        for (int t = 0; t < 2; ++t) {
            hybrid += "processor\t: " + std::to_string(proc++) + "\nphysical id\t: 0\nsiblings\t: 20\ncore id\t\t: " +
                      std::to_string(c * 4) + "\ncpu cores\t: 14\n\n";
        }
    }
    for (int c = 0; c < 8; ++c) {
        hybrid += "processor\t: " + std::to_string(proc++) + "\nphysical id\t: 0\nsiblings\t: 20\ncore id\t\t: " +
                  std::to_string(24 + c) + "\ncpu cores\t: 14\n\n";
    }
    CHECK(physical_cores_from_cpuinfo(hybrid, 20) == 14);

    // two sockets with the same core ids: pairs, not core ids alone
    std::string two_sockets;
    for (int s = 0; s < 2; ++s) {
        for (int c = 0; c < 2; ++c) {
            two_sockets += "physical id\t: " + std::to_string(s) + "\ncore id\t\t: " + std::to_string(c) + "\n\n";
        }
    }
    CHECK(physical_cores_from_cpuinfo(two_sockets, 4) == 4);

    // no core ids (some VMs): logical scaled by cpu cores / siblings
    CHECK(physical_cores_from_cpuinfo("processor\t: 0\nsiblings\t: 24\ncpu cores\t: 12\n", 24) == 12);
    // nothing usable: unknown
    CHECK(physical_cores_from_cpuinfo("", 8) == 0);
}

static void test_hf_repo() {
    CHECK(hf_repo(model_kind::mango)  == "aidevgen/Mango-Qwen4-35B-A3B-GGUF");
    CHECK(hf_repo(model_kind::cherry) == "aidevgen/Cherry-Qwen4-35B-A3B-GPU-GGUF");
    CHECK(hf_repo(model_kind::kiwi)   == "aidevgen/Kiwi-Qwen4-35B-A3B-1bit-GGUF");
    CHECK(hf_repo(model_kind::none).empty());
    CHECK(hf_model_file(model_kind::kiwi)   == "Kiwi-Qwen4-35B-A3B-00001-of-00002.gguf");
    CHECK(hf_model_file(model_kind::durian) == "Durian-Qwen4-35B-A3B-00001-of-00002.gguf");
    CHECK(hf_model_file(model_kind::none).empty());
}

static void test_mtp_companion_file() {
    // "mtphead-", not "mtp-": must stay clear of llama.cpp's own sidecar auto-discovery prefixes
    // (common/download.cpp's "mtp-"/"dflash-"/"dspark-"/"eagle3-" scan), which tries to load a
    // matching file as a standalone draft model -- this file only carries one block's tensors and
    // segfaults if loaded that way (confirmed 2026-12-21). Mango/Cherry share the Q5_K band, Kiwi
    // (and Durian, not launcher-picked) the Q4_K band, matching each model's own block-40 layout.
    CHECK(mtp_companion_file(model_kind::mango)  == "mtphead-Qwen4-35B-A3B-Q5_K.gguf");
    CHECK(mtp_companion_file(model_kind::cherry) == "mtphead-Qwen4-35B-A3B-Q5_K.gguf");
    CHECK(mtp_companion_file(model_kind::kiwi)   == "mtphead-Qwen4-35B-A3B_Q4_K.gguf");
    CHECK(mtp_companion_file(model_kind::none).empty());
    for (const char * bad : {"mtp-", "dflash-", "dspark-", "eagle3-"}) {
        CHECK(mtp_companion_file(model_kind::mango).find(bad) == std::string::npos);
        CHECK(mtp_companion_file(model_kind::kiwi).find(bad)  == std::string::npos);
    }
}

static void test_join_path() {
    CHECK(join_path("D:/x/aidevgen", "aidevgen.exe") == "D:/x/aidevgen/aidevgen.exe");
    CHECK(join_path("D:/x/aidevgen/", "aidevgen.exe") == "D:/x/aidevgen/aidevgen.exe");
    CHECK(join_path("D:\\x\\aidevgen\\", "aidevgen.exe") == "D:\\x\\aidevgen\\aidevgen.exe");
    CHECK(join_path("", "aidevgen.exe") == "aidevgen.exe");
}

// user decision 2026-12-21: no silent auto-pick -- the model-choice menu
static void test_all_models() {
    const auto models = all_models();
    CHECK(models.size() == 5);
    // none is never a menu entry
    CHECK(std::find(models.begin(), models.end(), model_kind::none) == models.end());
    for (model_kind m : { model_kind::mango, model_kind::cherry, model_kind::kiwi, model_kind::durian, model_kind::ternberry }) {
        CHECK(std::find(models.begin(), models.end(), m) != models.end());
    }
}

static void test_model_fits() {
    // none never fits
    CHECK(!model_fits(model_kind::none, make_hw(128 * GiB, 24, true, {})));
    // mango needs the "40 GB" tier
    CHECK(model_fits(model_kind::mango, make_hw(48 * GiB, 24, true, {})));
    CHECK(!model_fits(model_kind::mango, make_hw(32 * GiB, 24, true, {})));
    // kiwi fits from the low-memory tier (15 GiB) up
    CHECK(model_fits(model_kind::kiwi, make_hw(16 * GiB, 8, true, {})));
    CHECK(!model_fits(model_kind::kiwi, make_hw(8 * GiB, 8, true, {})));
    // durian needs its own (estimated) tier
    CHECK(model_fits(model_kind::durian, make_hw(48 * GiB, 24, true, {})));
    CHECK(!model_fits(model_kind::durian, make_hw(16 * GiB, 8, true, {})));
    // ternberry fits from 24 GiB up (measured peak ~13.6 GB working set, anonymous not mmap-backed,
    // plus Windows' own ~3-4 GB baseline -- 16 GiB measured too tight, raised to a comfortable bar)
    CHECK(model_fits(model_kind::ternberry, make_hw(24 * GiB, 8, true, {})));
    CHECK(!model_fits(model_kind::ternberry, make_hw(16 * GiB, 8, true, {})));
    // cherry needs a real GPU of its class, RAM alone never fits it
    CHECK(!model_fits(model_kind::cherry, make_hw(64 * GiB, 24, true, {})));
    CHECK(model_fits(model_kind::cherry, make_hw(64 * GiB, 24, true, { make_gpu("CUDA", "CUDA0", 11 * GiB, 12 * GiB) })));
}

static void test_model_speed_and_quality_text_never_empty_for_real_models() {
    for (model_kind m : all_models()) {
        CHECK(!model_speed_text(m).empty());
        CHECK(!model_quality_text(m).empty());
        // never claims this PC's own (unmeasured) speed -- always says "our" hardware
        CHECK(contains(model_speed_text(m), "our "));
    }
    CHECK(model_speed_text(model_kind::none).empty());
    CHECK(model_quality_text(model_kind::none).empty());
}

static void test_parse_menu_choice() {
    int chosen = -1;
    // empty input (just Enter) -> the recommended index
    CHECK(parse_menu_choice("", 5, 3, chosen) && chosen == 3);
    CHECK(parse_menu_choice("   ", 5, 2, chosen) && chosen == 2); // whitespace-only counts as empty
    // a valid number
    CHECK(parse_menu_choice("1", 5, 3, chosen) && chosen == 1);
    CHECK(parse_menu_choice("5", 5, 3, chosen) && chosen == 5);
    // out of range, garbage, or a dragged-in path: all rejected, caller re-prompts
    CHECK(!parse_menu_choice("0", 5, 3, chosen));
    CHECK(!parse_menu_choice("6", 5, 3, chosen));
    CHECK(!parse_menu_choice("-1", 5, 3, chosen));
    CHECK(!parse_menu_choice("abc", 5, 3, chosen));
    CHECK(!parse_menu_choice("3.5", 5, 3, chosen));
    CHECK(!parse_menu_choice("C:\\some\\path.txt", 5, 3, chosen));
}

static void test_model_menu_text() {
    const hw_info hw = make_hw(48 * GiB, 24, true, {});
    const std::string menu = model_menu_text(hw, model_kind::mango);
    // every model is listed, in all_models() order, 1-based
    CHECK(contains(menu, "1. Mango [recommended]"));
    CHECK(contains(menu, "2. Cherry"));
    CHECK(contains(menu, "3. Kiwi"));
    CHECK(contains(menu, "4. Durian"));
    CHECK(contains(menu, "5. Ternberry"));
    // cherry doesn't fit this no-GPU hw: shown, marked, not hidden
    CHECK(contains(menu, "Won't fit this PC"));
    CHECK(contains(menu, "Mango"));
    // only the recommended model gets the marker
    CHECK(!contains(menu, "Cherry [recommended]"));
}

static void test_plan_for_model() {
    const hw_info hw_big = make_hw(64 * GiB, 24, true, {});
    CHECK(plan_for_model(model_kind::mango, hw_big).model == model_kind::mango);
    CHECK(plan_for_model(model_kind::durian, hw_big).model == model_kind::durian);
    CHECK(plan_for_model(model_kind::ternberry, hw_big).model == model_kind::ternberry);
    // kiwi switches to low-memory mode below its own tier, same as cpu_rows()
    CHECK(!plan_for_model(model_kind::kiwi, hw_big).low_ram);
    CHECK(plan_for_model(model_kind::kiwi, make_hw(16 * GiB, 8, true, {})).low_ram);
    // cherry with no GPU present: a clean refusal, not a broken launch
    const launch_plan no_gpu = plan_for_model(model_kind::cherry, hw_big);
    CHECK(no_gpu.model == model_kind::none);
    CHECK(!no_gpu.reason.empty());
    // cherry with a real GPU: picks it up, same shape as choose()'s own gpu_plan()
    const hw_info hw_gpu = make_hw(64 * GiB, 24, true, { make_gpu("CUDA", "CUDA0", 11 * GiB, 12 * GiB) });
    const launch_plan with_gpu = plan_for_model(model_kind::cherry, hw_gpu);
    CHECK(with_gpu.model == model_kind::cherry);
    CHECK(with_gpu.backend == "CUDA");
}

static void test_build_args_mtp_override() {
    // the non-low-RAM, path-resolved case: --mtp-override appears with exactly the resolved path
    auto p = choose(make_hw(48 * GiB, 24, true, {}));
    CHECK(!p.low_ram);
    p.mtp_override_path = "D:/x/aidevgen/mtphead-Qwen4-35B-A3B-Q5_K.gguf";
    auto args = build_args(p, 8080, "D:/x/aidevgen");
    CHECK(has_pair(args, "--mtp-override", "D:/x/aidevgen/mtphead-Qwen4-35B-A3B-Q5_K.gguf"));
    // still has the regular draft-mtp flags; --mtp-override is additive, not a replacement
    CHECK(has_pair(args, "--spec-type", "draft-mtp"));
}

static void test_build_args_cpu_mango() {
    const std::string bindir = "D:/x/aidevgen";
    auto p    = choose(make_hw(48 * GiB, 24, true, {}));
    auto args = build_args(p, 8080, bindir);
    CHECK(!args.empty());
    CHECK(args[0] == bindir + "/" + server_exe_name());
    CHECK(has_pair(args, "-hf", "aidevgen/Mango-Qwen4-35B-A3B-GGUF"));
    CHECK(has_pair(args, "--hf-file", "Mango-Qwen4-35B-A3B-00001-of-00002.gguf"));
    CHECK(has_pair(args, "-dev", "none"));
    CHECK(has_pair(args, "-ngl", "0"));
    CHECK(has_pair(args, "-ot", "per_layer_token_embd.weight=CPU"));
    CHECK(has_pair(args, "-lm", "none"));
    CHECK(has_pair(args, "--lazy-mode", "off"));
    CHECK(has_token(args, "-nr"));
    CHECK(has_pair(args, "-c", "8192"));
    CHECK(has_pair(args, "-np", "1"));
    CHECK(has_token(args, "--jinja"));
    CHECK(has_pair(args, "-t", "12"));
    CHECK(has_pair(args, "--spec-type", "draft-mtp"));
    CHECK(has_pair(args, "--spec-draft-n-min", "0"));
    CHECK(has_pair(args, "--spec-draft-n-max", "3")); // matches the HF cards' own measured command
    CHECK(has_pair(args, "--spec-draft-p-min", "0"));
    // relative: llama-server runs in bindir and opens it with a narrow ifstream (non-ASCII folder names)
    CHECK(has_pair(args, "--spec-draft-vocab", "draft_vocab_65536.txt"));
    CHECK(has_pair(args, "--port", "8080"));
    CHECK(has_pair(args, "--host", "127.0.0.1"));
    CHECK(has_pair(args, "--cors-origins", "localhost")); // other websites can't call the local server
    // GPU-only flags must not leak into the CPU plan
    CHECK(!has_token(args, "-cmoe"));
    CHECK(!has_token(args, "-fa"));
    CHECK(!has_token(args, "--moe-cache-mib"));
    // choose() never sets mtp_override_path itself (only the caller's own resolution step does)
    CHECK(!has_token(args, "--mtp-override"));
    // balanced is the default profile; --exact swaps it for the lossless one and changes nothing else
    CHECK(has_pair(args, "--dld-profile", "balanced"));
    p.exact_mode = true;
    const auto exact_args = build_args(p, 8080, bindir);
    CHECK(has_pair(exact_args, "--dld-profile", "exact"));
    CHECK(exact_args.size() == args.size());
    // the prompt cache is always set explicitly; 48 GiB RAM - Mango's file - 8 GiB headroom, capped at 8192
    CHECK(has_pair(args, "--cache-ram", "8192"));
#ifdef _WIN32
    CHECK(args.size() == 45); // exe + 34 CPU tokens + --dld-profile balanced + --cache-ram N + --cors-origins localhost + --prio 1 (Windows only)
#else
    CHECK(args.size() == 43); // exe + 34 tokens of the verified CPU config + --dld-profile balanced + --cache-ram N + --cors-origins localhost
#endif
}

static void test_build_args_cpu_kiwi() {
    auto p    = choose(make_hw(30 * GiB, 8, false, {}));
    auto args = build_args(p, 8083, "/opt/aidevgen");
    CHECK(has_pair(args, "-hf", "aidevgen/Kiwi-Qwen4-35B-A3B-1bit-GGUF"));
    CHECK(has_pair(args, "-dev", "none"));
    CHECK(has_pair(args, "-t", "8"));
    CHECK(has_pair(args, "--port", "8083"));
    CHECK(has_pair(args, "--spec-draft-vocab", "draft_vocab_65536.txt"));
    CHECK(has_pair(args, "--cache-ram", "2357")); // cache_ram_mib(kiwi, 30 GiB, false)
}

static void test_build_args_cuda_cherry() {
    auto p    = choose(make_hw(64 * GiB, 24, true, { make_gpu("CUDA", "CUDA0", 11 * GiB, 12 * GiB) }));
    auto args = build_args(p, 8081, "D:/x");
    CHECK(has_pair(args, "-hf", "aidevgen/Cherry-Qwen4-35B-A3B-GPU-GGUF"));
    CHECK(has_pair(args, "-dev", "CUDA0"));
    CHECK(has_pair(args, "-ngl", "99"));
    CHECK(has_pair(args, "-ot", "per_layer_token_embd.weight=CPU"));
    CHECK(has_pair(args, "-lm", "none"));
    CHECK(has_pair(args, "--lazy-mode", "off"));
    CHECK(has_token(args, "-nr"));
    CHECK(has_pair(args, "-c", "8192"));
    CHECK(has_pair(args, "-np", "1"));
    CHECK(has_token(args, "--jinja"));
    CHECK(has_pair(args, "-t", "1"));
    CHECK(has_pair(args, "-tb", "8"));
    CHECK(has_pair(args, "--poll", "0"));
    CHECK(has_pair(args, "-ot", "blk\\.40\\.ffn_.*_exps=CUDA0"));
    CHECK(std::find(args.begin(), args.end(), "blk\\.40\\.ffn_.*_exps=CUDA0") < std::find(args.begin(), args.end(), "-cmoe"));
    CHECK(has_pair(args, "-fa", "on"));
    CHECK(has_pair(args, "-ub", "1024"));
    CHECK(has_token(args, "-cmoe"));
    CHECK(has_pair(args, "--moe-cache-mib", "7056"));
    CHECK(has_pair(args, "--moe-cache-cpu-share", "0"));
    CHECK(has_pair(args, "--spec-type", "draft-mtp,ngram-mod"));
    CHECK(has_pair(args, "--spec-draft-n-max", "2"));
    CHECK(has_pair(args, "--spec-draft-p-min", "0"));
    CHECK(has_pair(args, "--spec-draft-n-ubatch", "32"));
    CHECK(has_pair(args, "--port", "8081"));
    CHECK(has_pair(args, "--host", "127.0.0.1"));
    CHECK(has_pair(args, "--cors-origins", "localhost"));
    // CPU-only drafter flags must not leak into the GPU plan
    CHECK(!has_token(args, "--spec-draft-vocab"));
    CHECK(!has_token(args, "--spec-draft-n-min"));
    CHECK(has_pair(args, "--dld-profile", "exact"));
    // 64 GiB RAM - Cherry's file - 8 GiB headroom is well past the cap
    CHECK(has_pair(args, "--cache-ram", "8192"));
#ifdef _WIN32
    CHECK(args.size() == 58); // exe + 47 GPU tokens + --dld-profile exact + --cache-ram N + --cors-origins localhost + --prio 1 (Windows only)
#else
    CHECK(args.size() == 56); // exe + 47 tokens of the verified GPU config + --dld-profile exact + --cache-ram N + --cors-origins localhost
#endif
}

static void test_build_args_vulkan_cherry() {
    auto p    = choose(make_hw(32 * GiB, 16, true, { make_gpu("Vulkan", "Vulkan0", 11 * GiB, 12 * GiB) }));
    auto args = build_args(p, 8080, "D:/x");
    CHECK(has_pair(args, "-dev", "Vulkan0"));
    CHECK(has_pair(args, "-t", "8"));
    CHECK(has_pair(args, "--moe-cache-mib", "6758"));
    // 32 GiB RAM is barely enough for Cherry's own eligibility; nothing is left over for the prompt cache
    CHECK(has_pair(args, "--cache-ram", "0"));
}

static void test_build_args_none_is_empty() {
    auto p = choose(make_hw(8 * GiB, 4, false, {}));
    CHECK(p.model == model_kind::none);
    CHECK(build_args(p, 8080, "D:/x").empty());
}

static void test_build_args_quotes_paths() {
    const std::string bindir = "C:\\Users\\Jo O'Neil\\aidevgen (1)";
    auto args = build_args(choose(make_hw(48 * GiB, 24, true, {})), 8080, bindir);
    CHECK(!args.empty());
    CHECK(args[0].rfind(bindir, 0) == 0);                 // argv[0] starts with the unchanged dir
    CHECK(args[0] == bindir + "/" + server_exe_name());   // one element, not split on spaces
    // the vocab is relative (the child runs in bindir), so no other argument carries the folder
    CHECK(has_pair(args, "--spec-draft-vocab", "draft_vocab_65536.txt"));
    for (size_t i = 1; i < args.size(); ++i) {
        CHECK(!contains(args[i], bindir));
    }
}

// the engine itself sets ABOVE_NORMAL_PRIORITY_CLASS for --prio 1 (common.cpp:488-506); only meaningful
// on Windows, where the launcher also turns off power throttling for the child (see launcher-main.cpp)
static void test_build_args_has_prio_on_windows_only() {
    auto cpu_args = build_args(choose(make_hw(48 * GiB, 24, true, {})), 8080, "D:/x");
    auto gpu_args = build_args(choose(make_hw(64 * GiB, 24, true, { make_gpu("CUDA", "CUDA0", 11 * GiB, 12 * GiB) })),
                                8080, "D:/x");
#ifdef _WIN32
    CHECK(has_pair(cpu_args, "--prio", "1"));
    CHECK(has_pair(gpu_args, "--prio", "1"));
#else
    CHECK(!has_token(cpu_args, "--prio"));
    CHECK(!has_token(gpu_args, "--prio"));
#endif
}

static void test_win_cmdline() {
    // the path from the review focus: spaces, apostrophe, parentheses
    const std::string exe = "C:\\Users\\Jo O'Neil\\aidevgen (1)\\llama-server.exe";
    CHECK(win_cmdline({ exe }) == "\"C:\\Users\\Jo O'Neil\\aidevgen (1)\\llama-server.exe\"");
    CHECK(win_cmdline({ exe, "-hf", "aidevgen/Mango-Qwen4-35B-A3B-GGUF" }) ==
          "\"C:\\Users\\Jo O'Neil\\aidevgen (1)\\llama-server.exe\" -hf aidevgen/Mango-Qwen4-35B-A3B-GGUF");
    // plain args stay bare, backslashes not followed by a quote are literal
    CHECK(win_cmdline({ "a", "C:\\x\\y" }) == "a C:\\x\\y");
    // empty argument
    CHECK(win_cmdline({ "a", "" }) == "a \"\"");
    // embedded quote
    CHECK(win_cmdline({ "a\"b" }) == "\"a\\\"b\"");
    // trailing backslash inside quotes is doubled so it does not escape the closing quote
    CHECK(win_cmdline({ "C:\\a b\\" }) == "\"C:\\a b\\\\\"");
    // backslashes before an embedded quote: 2n+1
    CHECK(win_cmdline({ "a\\\"b" }) == "\"a\\\\\\\"b\"");
    // tab forces quoting
    CHECK(win_cmdline({ "a\tb" }) == "\"a\tb\"");
}

#ifdef _WIN32
static std::wstring widen(const std::string & s) {
    if (s.empty()) {
        return {};
    }
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int) s.size(), nullptr, 0);
    std::wstring w((size_t) n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), (int) s.size(), &w[0], n);
    return w;
}

// win_cmdline -> CommandLineToArgvW (the parser CreateProcessW's child uses) must give back the same argv
static void test_win_cmdline_roundtrip() {
    const std::vector<std::vector<std::string>> cases = {
        { "C:\\Users\\Jo O'Neil\\aidevgen (1)\\llama-server.exe", "-hf", "aidevgen/Mango-Qwen4-35B-A3B-GGUF",
          "--spec-draft-vocab", "draft_vocab_65536.txt" },
        { "C:\\x\\llama-server.exe", "C:\\a b\\", "", "end" },          // trailing backslash, empty argument
        { "C:\\x\\llama-server.exe", "a\"b", "a\\\"b", "x\\\\y", "\t" }, // quotes, backslashes before a quote, tab
        { "C:\\Users\\Jo O'Neil\\aidevgen (1)\\llama-server.exe", "C:\\Users\\Jo O'Neil\\aidevgen (1)\\" },
    };
    for (const auto & argv : cases) {
        const std::wstring cmd = widen(win_cmdline(argv));
        int n = 0;
        LPWSTR * parsed = CommandLineToArgvW(cmd.c_str(), &n);
        CHECK(parsed != nullptr);
        if (parsed == nullptr) {
            continue;
        }
        CHECK(n == (int) argv.size());
        for (int i = 0; i < n && i < (int) argv.size(); ++i) {
            CHECK(std::wstring(parsed[i]) == widen(argv[i]));
        }
        LocalFree(parsed);
    }
}
#endif

static void test_build_env_cpu_has_10_flags() {
    auto env = build_env(choose(make_hw(48 * GiB, 24, true, {})));
    CHECK(env.size() == 10);
    const char * want[] = {
        "AIDEV_RANGEKERN", "AIDEV_HC_FAST", "AIDEV_FUSED_GATE", "AIDEV_GDN_STATE_DIRECT", "AIDEV_SKIP_EMPTY",
        "AIDEV_SMALLFOLDS", "AIDEV_QSAHOIST", "AIDEV_MASK_SKIP", "AIDEV_AUTO_TOPOLOGY", "AIDEV_SPEC_GATE",
    };
    for (const char * name : want) {
        bool found = false;
        for (const auto & kv : env) {
            if (kv.first == name && kv.second == "1") {
                found = true;
            }
        }
        CHECK(found);
    }
    // kiwi gets the same stack
    CHECK(build_env(choose(make_hw(30 * GiB, 8, false, {}))).size() == 10);
}

static void test_build_env_gpu_empty() {
    auto env = build_env(choose(make_hw(64 * GiB, 24, true, { make_gpu("CUDA", "CUDA0", 11 * GiB, 12 * GiB) })));
    CHECK(env.empty());
    CHECK(build_env(choose(make_hw(8 * GiB, 4, false, {}))).empty()); // model none
}

static void test_pick_port_skips_busy() {
    CHECK(pick_port([](int port) { return port != 8080 && port != 8081; }) == 8082);
    CHECK(pick_port([](int)      { return true;  }) == 8080);
    CHECK(pick_port([](int)      { return false; }) == -1);
    CHECK(pick_port([](int port) { return port == 8089; }) == 8089);
    // never goes past 8089
    int highest = 0;
    pick_port([&highest](int port) { if (port > highest) { highest = port; } return false; });
    CHECK(highest == 8089);
}

static void test_classify_line() {
    CHECK(classify_line("main: server is listening on http://127.0.0.1:8080") == line_class::listening);
    // the real server line (timestamp, level, truncated function name)
    CHECK(classify_line("0.32.572.949 I srv  server_on_li: listening on http://127.0.0.1:8112") == line_class::listening);

    CHECK(classify_line("0.49.405.440 I slot print_timing: id  0 | task 5 |        eval time =   12210.41 ms /   256 tokens (   47.88 ms per token,    20.88 tokens per second)") == line_class::tokens_per_second);
    // the prompt speed is not the reply speed
    CHECK(classify_line("0.49.405.434 I slot print_timing: id  0 | task 5 | prompt eval time =     866.14 ms /    55 tokens (   15.75 ms per token,    63.50 tokens per second)") == line_class::noise);

    CHECK(classify_line(" 42%|#####     | 8.1G/19.3G [01:02<01:20, 140MB/s]") == line_class::progress);
    CHECK(classify_line("downloaded 120 MB at 35.2 MB/s") == line_class::progress);

    CHECK(classify_line("error: invalid argument: --bogus") == line_class::error);
    CHECK(classify_line("failed to load model") == line_class::error);
    CHECK(classify_line("1.02.000.000 E srv    load_model: failed to load model 'x.gguf'") == line_class::error);
    CHECK(classify_line("0.00.111.913 E srv  server_run: failed to fetch model metadata: HTTPLIB failed: Could not establish connection") == line_class::error);
    // a warning that happens to say "failed" is not shown to the user (this one is printed on every GPU start)
    CHECK(classify_line("0.00.090.978 W srv  server_setup: something failed, falling back") == line_class::noise);
    CHECK(classify_line("0.35.027.447 W common_fit_params: could not shrink the settings to fit free memory (n_gpu_layers already set by user to 99, abort); continuing with the settings as given") == line_class::noise);

    CHECK(classify_line("0.36.087.237 I slot print_timing: id  0 | task 0 |       total time =    1574.66 ms /    32 tokens") == line_class::noise);
    CHECK(classify_line("0.30.828.465 I srv  load_model: initializing, n_slots = 1, n_ctx_slot = 8192") == line_class::noise);
    // the server starts loading the model (tools/server/server-context.cpp: SRV_INF "loading model '%s'"),
    // after the download, or straight away from the cache
    CHECK(classify_line("0.14.578.175 I srv    load_model: loading model 'aidevgen/Mango-Qwen4-35B-A3B-GGUF'") == line_class::loading);
    CHECK(classify_line("0.00.111.913 I srv    load_model: loading model 'C:\\models\\x.gguf'") == line_class::loading);
    CHECK(classify_line("0.30.828.465 I slot prompt processing, n_tokens = 30, progress = 1.00, t = 1.36 s / 22.05 tokens per second") == line_class::noise);
    CHECK(classify_line("") == line_class::noise);
}

static std::string eval_line(const std::string & n_tokens, const std::string & tps) {
    return "0.49.405.440 I slot print_timing: id  0 | task 5 |        eval time =   12210.41 ms /   " + n_tokens +
           " tokens (   47.88 ms per token,    " + tps + " tokens per second)";
}

static void test_speed_text() {
    auto s = speed_text(eval_line("256", "20.88"));
    CHECK(s == "Reply speed: 20.88 tokens per second");
    CHECK(speed_text(eval_line("8", "19.50")) == "Reply speed: 19.50 tokens per second");
    // replies under 8 tokens say nothing useful about speed
    CHECK(speed_text(eval_line("7", "4.67")).empty());
    CHECK(speed_text(eval_line("2", "4.67")).empty());
    // inf/nan (a 0 ms reply) and unparsable lines: print nothing, never the raw line
    CHECK(speed_text(eval_line("256", "inf")).empty());
    CHECK(speed_text(eval_line("256", "nan")).empty());
    CHECK(speed_text(eval_line("256", "-nan")).empty());
    CHECK(speed_text("eval time tokens per second").empty());
    CHECK(speed_text("").empty());
}

static void test_runtime_notice() {
    const std::string full = "This conversation is too long for the AI's memory. Start a new chat.";
    CHECK(runtime_notice("1.02.000.000 E srv    send_error: task id = 7, error: request (9001 tokens) exceeds the available context size (8192 tokens), try increasing it") == full);
    CHECK(runtime_notice("1.02.000.000 E slot   send_error: input (9001 tokens) is larger than the max context size (8192 tokens). skipping") == full);
    // an offline start with a cached model logs this and then works: no notice
    CHECK(runtime_notice("0.00.500.000 E get_repo_commit: error: HTTPLIB failed: Could not establish connection").empty());
    CHECK(runtime_notice("1.0.0.0 E srv    load_model: failed to load model").empty());
    CHECK(runtime_notice("").empty());
}

static void test_download_progress() {
    uint64_t done = 0, total = 0;
    const std::string ev =
        "data: {\"model\":\"aidevgen/Mango-Qwen4-35B-A3B-GGUF\",\"event\":\"download_progress\",\"data\":{\"progress\":{"
        "\"https://huggingface.co/a/b/resolve/main/m-00001-of-00002.gguf\":{\"done\":1073741824,\"total\":10737418240},"
        "\"https://huggingface.co/a/b/resolve/main/m-00002-of-00002.gguf\":{\"done\":536870912,\"total\":5368709120}}}}";
    CHECK(parse_download_progress(ev, done, total));
    CHECK(done  == 1610612736ull);
    CHECK(total == 16106127360ull);

    // other events are not progress
    CHECK(!parse_download_progress("data: {\"model\":\"m\",\"event\":\"status_change\",\"data\":{\"status\":\"loading\"}}", done, total));
    CHECK(!parse_download_progress("", done, total));
    CHECK(!parse_download_progress("1a3", done, total)); // a chunk-size line

    // decimal GB, like the sizes Hugging Face shows and the "about N GB" the launcher states
    auto text = download_text(1610612736ull, 16106127360ull);
    CHECK(contains(text, "1.6 of 16.1 GB"));
    CHECK(contains(text, "10%"));
    CHECK(contains(download_text(34100000000ull, 34100000000ull), "34.1 of 34.1 GB (100%)"));

    // the download phase is over once the server reports a status change or the end of the download
    CHECK(sse_download_over("data: {\"data\":{\"progress\":{},\"status\":\"loading\"},\"event\":\"status_change\",\"model\":\"m\"}"));
    CHECK(sse_download_over("data: {\"event\":\"download_finished\",\"model\":\"m\"}"));
    CHECK(!sse_download_over(ev));
    CHECK(!sse_download_over(""));
    CHECK(!sse_download_over("1a3"));

    // the 15 s notice is true whether the model is downloading or already cached, and names the chosen
    // model's real download size: Kiwi 21.2, Cherry 31.1, Mango 34.1 GB (Hugging Face, two files each),
    // Durian 27.4, Ternberry 17.3 GB (plain 2-part gguf, no separate shared file)
    CHECK(getting_ready_text(model_kind::kiwi) == "Getting the AI model ready. The first start downloads it (about 21 GB) and can take a long time; later starts take a minute or two.");
    CHECK(contains(getting_ready_text(model_kind::cherry), "(about 31 GB)"));
    CHECK(contains(getting_ready_text(model_kind::mango), "(about 34 GB)"));
    CHECK(contains(getting_ready_text(model_kind::none), "(about 17-34 GB)"));
    CHECK(loading_text() == "Loading the AI model into memory... (this can take a minute or two)");
    CHECK(model_download_size(model_kind::kiwi) == "about 21 GB");
    CHECK(model_download_size(model_kind::cherry) == "about 31 GB");
    CHECK(model_download_size(model_kind::mango) == "about 34 GB");
    CHECK(model_download_size(model_kind::durian) == "about 27 GB");
    CHECK(model_download_size(model_kind::ternberry) == "about 17 GB");
}

// what the console says while the model gets ready (the cached-start bug: a second start, model already
// downloaded, used to say "Downloading..." at 15 s while the server was still in its pre-load steps)
static void test_startup_notices() {
    // cached start: the loading line comes; the 15 s notice must never print after it
    startup_notices cached;
    cached.model = model_kind::mango;
    CHECK(cached.tick(5000).empty());
    CHECK(cached.loading_line() == loading_text());
    CHECK(cached.loading_line().empty()); // once
    CHECK(cached.tick(15000).empty());
    CHECK(cached.tick(120000).empty());

    // the bug's exact order: the loading line arrives just before the 15 s tick
    startup_notices race;
    race.model = model_kind::mango;
    CHECK(race.tick(14500).empty());
    CHECK(!race.loading_line().empty());
    CHECK(race.tick(15100).empty());

    // first start with a slow beginning: the neutral notice once at 15 s; download progress still prints
    // after it, and the load is still announced after the download
    startup_notices first;
    first.model = model_kind::kiwi;
    CHECK(first.tick(14999).empty());
    CHECK(first.tick(15000) == getting_ready_text(model_kind::kiwi));
    CHECK(first.tick(30000).empty()); // once
    CHECK(first.progress(1000000000ull, 21200000000ull) == download_text(1000000000ull, 21200000000ull));
    CHECK(first.progress(21200000000ull, 21200000000ull) == download_text(21200000000ull, 21200000000ull));
    CHECK(first.loading_line() == loading_text());

    // progress before 15 s: no notice at all (the progress lines say it)
    startup_notices quick;
    quick.model = model_kind::cherry;
    CHECK(!quick.progress(5, 10).empty());
    CHECK(quick.tick(20000).empty());

    // the server said the download phase is over (status change / download finished): no notice either
    startup_notices over;
    over.download_over();
    CHECK(over.tick(20000).empty());

    // listening ends the start-up phase
    startup_notices up;
    up.listening();
    CHECK(up.tick(20000).empty());
}

// the GPU list now comes from `llama-server --list-devices` (common/arg.cpp common_print_available_devices):
// "Available devices:" then "  <name>: <description> (<total> MiB, <free> MiB free)" per non-CPU device
static void test_parse_list_devices() {
    const std::vector<std::string> out = {
        "load_backend: loaded CUDA backend from C:\\x\\ggml-cuda.dll",
        "ggml_vulkan: Found 2 Vulkan devices:",
        "ggml_vulkan: 0 = NVIDIA GeForce RTX 3060 (NVIDIA) | uma: 0 | fp16: 1 | bf16: 0 | warp size: 32 | shared memory: 49152 | int dot: 1 | matrix cores: NV_coopmat2",
        "ggml_vulkan: 1 = Intel(R) UHD Graphics 770 (Intel Corporation) | uma: 1 | fp16: 1 | bf16: 0 | warp size: 32",
        "Available devices:",
        "  CUDA0: NVIDIA GeForce RTX 3060 (12287 MiB, 11247 MiB free)",
        "  Vulkan0: NVIDIA GeForce RTX 3060 (12329 MiB, 11560 MiB free)",
        "  Vulkan1: Intel(R) UHD Graphics 770 (16273 MiB, 16000 MiB free)",
        "  BLAS: OpenBLAS (0 MiB, 0 MiB free)",
    };
    const auto gpus = parse_list_devices(out);
    CHECK(gpus.size() == 2); // the integrated GPU (uma: 1) and non-GPU devices are left out
    if (gpus.size() == 2) {
        CHECK(gpus[0].backend == "CUDA" && gpus[0].dev_name == "CUDA0");
        CHECK(gpus[0].description == "NVIDIA GeForce RTX 3060");
        CHECK(gpus[0].vram_total == 12287 * MiB && gpus[0].vram_free == 11247 * MiB);
        CHECK(gpus[1].backend == "Vulkan" && gpus[1].dev_name == "Vulkan0" && gpus[1].vram_total == 12329 * MiB);
    }
    // the plan from this list is the same as from the old in-process probe
    const auto p = choose(make_hw(64 * GiB, 24, true, gpus));
    CHECK(p.model == model_kind::cherry && p.device == "CUDA0" && p.moe_cache_mib == 7056);

    // a description with parentheses keeps them; the memory is the last "(... MiB, ... MiB free)"
    const auto odd = parse_list_devices({ "Available devices:", "  Vulkan0: AMD Radeon RX 7800 XT (RADV NAVI32) (16368 MiB, 15000 MiB free)" });
    CHECK(odd.size() == 1 && odd[0].description == "AMD Radeon RX 7800 XT (RADV NAVI32)" && odd[0].vram_free == 15000 * MiB);

    // the fork's --list-devices marks integrated GPUs (ggml type IGPU) with " [integrated]" at the end of the
    // line (common/arg.cpp); the Vulkan "uma: 1" line is only a fallback (ggml-vulkan logs it at DEBUG level,
    // which llama-server filters out by default)
    const std::string discrete   = "  Vulkan0: NVIDIA GeForce RTX 3060 (12329 MiB, 11560 MiB free)";
    const std::string integrated = "  Vulkan1: Intel(R) UHD Graphics 770 (16273 MiB, 16000 MiB free) [integrated]";
    const auto one = parse_list_devices({ "Available devices:", discrete });
    CHECK(one.size() == 1 && one[0].dev_name == "Vulkan0" && one[0].vram_total == 12329 * MiB);
    CHECK(integrated_devices({ "Available devices:", discrete }).empty());

    CHECK(parse_list_devices({ "Available devices:", integrated }).empty());
    CHECK((integrated_devices({ "Available devices:", integrated }) == std::vector<std::string>{ "Vulkan1" }));

    const std::vector<std::string> mixed = {
        "Available devices:",
        "  CUDA0: NVIDIA GeForce RTX 4060 Laptop GPU (8188 MiB, 7300 MiB free)",
        "  Vulkan0: NVIDIA GeForce RTX 4060 Laptop GPU (8188 MiB, 7500 MiB free)",
        "  Vulkan1: AMD Radeon(TM) 780M (24576 MiB, 24000 MiB free) [integrated]",
        "  CUDA1: NVIDIA Orin (30000 MiB, 28000 MiB free) [integrated]",
    };
    const auto mixed_gpus = parse_list_devices(mixed);
    CHECK(mixed_gpus.size() == 2);
    if (mixed_gpus.size() == 2) {
        CHECK(mixed_gpus[0].dev_name == "CUDA0" && mixed_gpus[1].dev_name == "Vulkan0");
    }
    CHECK((integrated_devices(mixed) == std::vector<std::string>{ "Vulkan1", "CUDA1" }));
    // with the 24 GB iGPU left out, a laptop with a 4060 (8 GB class) and 32 GB RAM gets Cherry on CUDA0
    const auto laptop = choose(make_hw(32 * GiB, 16, true, mixed_gpus));
    CHECK(laptop.model == model_kind::cherry && laptop.device == "CUDA0");
    // ... and an iGPU-only PC never gets a GPU plan, however much shared memory it reports
    const auto apu = choose(make_hw(32 * GiB, 16, true, parse_list_devices({ "Available devices:", integrated })));
    CHECK(apu.model == model_kind::kiwi && apu.device == "none");

    // the uma fallback is reported too (an unpatched llama-server, run with debug logging)
    CHECK((integrated_devices(out) == std::vector<std::string>{ "Vulkan1" }));

    // nothing usable
    CHECK(parse_list_devices({ "Available devices:", "  (none)" }).empty());
    CHECK(parse_list_devices({}).empty());
    // device lines only count after the header (other output can look similar)
    CHECK(parse_list_devices({ "  CUDA0: NVIDIA GeForce RTX 3060 (12287 MiB, 11247 MiB free)" }).empty());
    // malformed memory
    CHECK(parse_list_devices({ "Available devices:", "  CUDA0: X (lots MiB, 1 MiB free)" }).empty());
}

// N10: whether the probe's output so far could be a finished --list-devices result (the caller only
// trusts "true" once it has also seen no new output for a short idle grace period)
static void test_list_devices_complete() {
    const std::string cuda0 = "  CUDA0: NVIDIA GeForce RTX 3060 (12287 MiB, 11247 MiB free)";
    // header + devices (+ idle, checked by the caller): complete
    CHECK(list_devices_complete({ "Available devices:", cuda0 }, ""));
    CHECK(list_devices_complete({ "Available devices:", cuda0, "  Vulkan0: AMD Radeon RX 7800 XT (16368 MiB, 15000 MiB free)" }, ""));
    CHECK(list_devices_complete({ "Available devices:", "  (none)" }, "")); // no GPU is still a finished list
    // header only: not complete (the device rows, or "(none)", haven't arrived yet)
    CHECK(!list_devices_complete({ "Available devices:" }, ""));
    // no output at all: not complete
    CHECK(!list_devices_complete({}, ""));
    CHECK(!list_devices_complete({ "load_backend: loaded CUDA backend from C:\\x\\ggml-cuda.dll" }, ""));
    // a partial line (no trailing newline yet): not complete, whether or not the header/a row is already in
    CHECK(!list_devices_complete({ "Available devices:" }, "  CUDA0: NVI"));
    CHECK(!list_devices_complete({ "Available devices:", cuda0 }, "  Vulkan0: AMD"));

    // round 1, point 4: a stray line containing ": " that isn't shaped like a real device row (no trailing
    // "(... MiB, ... MiB free)") must never be mistaken for one, even once inside the list - it would
    // otherwise shorten the N10 wait before the real rows (or "(none)") have actually arrived
    CHECK(!list_devices_complete({ "Available devices:", "note: this is not a device row" }, ""));
    CHECK(list_devices_complete(
        { "Available devices:", "note: this is not a device row", cuda0 }, "")); // a real row still completes it

    // round 1, point 2: the known limit this heuristic can't see past - header + exactly one device row,
    // then idle, already reads as a complete list (the caller's grace period having elapsed), even on a
    // PC with a second GPU whose enumeration happens to stall mid-list: there is no way to tell "one GPU,
    // done" from "one GPU printed, a second one is still coming" from the output alone
    CHECK(list_devices_complete({ "Available devices:", cuda0 }, ""));
}

static void test_summary_line() {
    auto hw = make_hw(64 * GiB, 24, true, { make_gpu("CUDA", "CUDA0", 11 * GiB, 12 * GiB) });
    auto s  = summary_line(hw, choose(hw));
    CHECK(contains(s, "Found: "));
    CHECK(contains(s, "RTX 3060 12 GB"));
    CHECK(contains(s, "64 GB RAM"));
    CHECK(contains(s, "12 cores"));
    CHECK(contains(s, "Cherry on CUDA"));

    auto hw_cpu = make_hw(48 * GiB, 16, false, {});
    auto s_cpu  = summary_line(hw_cpu, choose(hw_cpu));
    CHECK(contains(s_cpu, "48 GB RAM"));
    CHECK(contains(s_cpu, "16 cores"));
    CHECK(contains(s_cpu, "Mango on CPU"));

    // below the low-memory cutoff too: still no model chosen
    auto hw_low = make_hw(8 * GiB, 8, true, {});
    auto s_low  = summary_line(hw_low, choose(hw_low));
    CHECK(contains(s_low, "8 GB RAM"));
    CHECK(!contains(s_low, " on "));
}

static void test_force_override() {
    // RAM too low for the automatic choice (below the low-memory band too): --force still runs the named plan
    auto hw = make_hw(12 * GiB, 24, true, {
        make_gpu("CUDA",   "CUDA0",   11 * GiB, 12 * GiB),
        make_gpu("Vulkan", "Vulkan0", 10 * GiB, 12 * GiB),
    });
    CHECK(choose(hw).model == model_kind::none);

    auto kiwi = force_plan("cpu-kiwi", hw);
    CHECK(kiwi.model == model_kind::kiwi);
    CHECK(kiwi.backend == "CPU");
    CHECK(kiwi.device == "none");
    CHECK(kiwi.threads == 12);
    CHECK(kiwi.moe_cache_mib == 0);

    auto mango = force_plan("cpu-mango", hw);
    CHECK(mango.model == model_kind::mango);
    CHECK(mango.device == "none");

    auto cuda = force_plan("cuda-cherry", hw);
    CHECK(cuda.model == model_kind::cherry);
    CHECK(cuda.backend == "CUDA");
    CHECK(cuda.device == "CUDA0");
    CHECK(cuda.moe_cache_mib == 7056);
    CHECK(cuda.threads == 1);

    auto vk = force_plan("vulkan-cherry", hw);
    CHECK(vk.model == model_kind::cherry);
    CHECK(vk.backend == "Vulkan");
    CHECK(vk.device == "Vulkan0");
    CHECK(vk.moe_cache_mib == 6144); // floor(0.6 * 10240)

    // the forced plan builds the same argv shape as the automatic one
    CHECK(has_pair(build_args(vk, 8080, "D:/x"), "-dev", "Vulkan0"));
    CHECK(build_env(kiwi).size() == 10);

    // a forced GPU plan without that GPU is refused with a reason
    auto no_cuda = force_plan("cuda-cherry", make_hw(64 * GiB, 8, false, {}));
    CHECK(no_cuda.model == model_kind::none);
    CHECK(contains(no_cuda.reason, "CUDA"));

    auto bogus = force_plan("gpu-banana", hw);
    CHECK(bogus.model == model_kind::none);
    CHECK(contains(bogus.reason, "--force"));
    CHECK(!is_force_name("gpu-banana"));
    CHECK(is_force_name("cpu-kiwi") && is_force_name("cpu-mango") && is_force_name("cpu-lowram") &&
          is_force_name("cuda-cherry") && is_force_name("vulkan-cherry"));

    // --force cpu-lowram: always low-RAM Kiwi, even on a PC with plenty of RAM
    auto lowram = force_plan("cpu-lowram", make_hw(64 * GiB, 24, true, {}));
    CHECK(lowram.model == model_kind::kiwi);
    CHECK(lowram.low_ram);
    CHECK(lowram.backend == "CPU");
    CHECK(lowram.device == "none");
    CHECK(lowram.threads == 12);
    CHECK(lowram.prompt_cache_mib == 0);
    CHECK(has_pair(build_args(lowram, 8080, "D:/x"), "--cache-ram", "0"));
}

// Low-memory mode for 16-26 GB PCs (15 GiB <= RAM < the Kiwi cutoff, with no usable GPU plan)
static void test_low_ram_mode() {
    // 16/20/24 GiB, no GPU: low-memory Kiwi
    for (uint64_t ram : { 16 * GiB, 20 * GiB, 24 * GiB }) {
        auto p = choose(make_hw(ram, 8, false, {}));
        CHECK(p.model == model_kind::kiwi);
        CHECK(p.low_ram);
        CHECK(p.backend == "CPU");
        CHECK(p.device == "none");
        CHECK(contains(p.reason, "low-memory mode"));
        CHECK(contains(p.reason, "Replies will be slow."));
    }

    // the tester PC's real measured RAM (a little under 16 GiB)
    auto tester = choose(make_hw((uint64_t) (15.88 * (double) GiB), 8, false, {}));
    CHECK(tester.model == model_kind::kiwi);
    CHECK(tester.low_ram);

    // below the band: the new 16 GB refusal, with or without a usable graphics card
    auto refuse = choose(make_hw(12 * GiB, 8, false, {}));
    CHECK(refuse.model == model_kind::none);
    CHECK(contains(refuse.reason, "It needs at least 16 GB of RAM"));

    auto refuse_gpu = choose(make_hw(12 * GiB, 8, false, { make_gpu("CUDA", "CUDA0", 11 * GiB, 12 * GiB) }));
    CHECK(refuse_gpu.model == model_kind::none);
    CHECK(contains(refuse_gpu.reason, "It needs at least 16 GB of RAM"));
    CHECK(!contains(refuse_gpu.reason, "graphics card"));
    CHECK(!contains(refuse_gpu.reason, "24 GB"));

    // a usable GPU (8 GB class), but not enough RAM for Cherry alongside it: low-memory Kiwi on the CPU
    auto gpu_low_ram = choose(make_hw(20 * GiB, 8, false, { make_gpu("CUDA", "CUDA0", 7 * GiB, 8 * GiB) }));
    CHECK(gpu_low_ram.model == model_kind::kiwi);
    CHECK(gpu_low_ram.low_ram);
    CHECK(gpu_low_ram.backend == "CPU");
    CHECK(gpu_low_ram.device == "none");

    // 26 GiB: normal Kiwi, unchanged
    auto normal = choose(make_hw(26 * GiB, 8, false, {}));
    CHECK(normal.model == model_kind::kiwi);
    CHECK(!normal.low_ram);
}

static void test_cache_ram_mib() {
    CHECK(model_file_bytes(model_kind::kiwi)   == 21150000000ull);
    CHECK(model_file_bytes(model_kind::mango)  == 34100000000ull);
    CHECK(model_file_bytes(model_kind::cherry) == 31140000000ull);
    CHECK(model_file_bytes(model_kind::none)   == 0);

    // cache_ram_rule: sized from free RAM, floor((ram - model_file_bytes - 8 GiB) / MiB), below 1024 -> 0,
    // above 8192 -> 8192 (so a big-RAM PC keeps today's behaviour: the engine's own 8 GiB default)
    CHECK(cache_ram_mib(model_kind::mango, 64 * GiB, false) == 8192);
    CHECK(cache_ram_mib(model_kind::mango, 40 * GiB, false) == 0);
    CHECK(cache_ram_mib(model_kind::kiwi,  26 * GiB, false) == 0);
    CHECK(cache_ram_mib(model_kind::kiwi,  32 * GiB, false) == 4405);
    CHECK(cache_ram_mib(model_kind::cherry, 24 * GiB, false) == 0);
    CHECK(cache_ram_mib(model_kind::cherry, 64 * GiB, false) == 8192);

    // any plan in low-RAM mode: always 0, whatever the model or the RAM
    CHECK(cache_ram_mib(model_kind::kiwi,   64 * GiB, true) == 0);
    CHECK(cache_ram_mib(model_kind::mango,  64 * GiB, true) == 0);
    CHECK(cache_ram_mib(model_kind::cherry, 64 * GiB, true) == 0);
}

// build_args_always_sets_cache_ram: every plan's args contain --cache-ram <cache_ram_mib(...)>
static void test_build_args_always_sets_cache_ram() {
    auto p_mango = choose(make_hw(48 * GiB, 24, true, {}));
    CHECK(has_pair(build_args(p_mango, 8080, "D:/x"), "--cache-ram", std::to_string(p_mango.prompt_cache_mib)));

    auto p_kiwi = choose(make_hw(30 * GiB, 8, false, {}));
    CHECK(has_pair(build_args(p_kiwi, 8080, "D:/x"), "--cache-ram", std::to_string(p_kiwi.prompt_cache_mib)));

    auto p_low = choose(make_hw(20 * GiB, 8, false, {}));
    CHECK(p_low.low_ram);
    CHECK(has_pair(build_args(p_low, 8080, "D:/x"), "--cache-ram", "0"));

    auto p_cherry = choose(make_hw(64 * GiB, 24, true, { make_gpu("CUDA", "CUDA0", 11 * GiB, 12 * GiB) }));
    CHECK(has_pair(build_args(p_cherry, 8080, "D:/x"), "--cache-ram", std::to_string(p_cherry.prompt_cache_mib)));

    auto p_forced = force_plan("cpu-lowram", make_hw(64 * GiB, 24, true, {}));
    CHECK(has_pair(build_args(p_forced, 8080, "D:/x"), "--cache-ram", "0"));

    // model none never gets any args, so no --cache-ram token to check either
    CHECK(build_args(choose(make_hw(8 * GiB, 4, false, {})), 8080, "D:/x").empty());
}

// low_ram_args: as the CPU plan but -lm mmap --lazy-mode off -nr --ctx-checkpoints 1 --cache-ram 0, no --spec-*
static void test_build_args_low_ram() {
    auto p = choose(make_hw(20 * GiB, 8, false, {}));
    CHECK(p.model == model_kind::kiwi);
    CHECK(p.low_ram);
    // even if something had resolved an override path, low_ram must still drop it -- there are no
    // --spec-* flags for it to apply to there at all
    p.mtp_override_path = "/opt/aidevgen/mtphead-Qwen4-35B-A3B-Q4_K.gguf";
    auto args = build_args(p, 8080, "D:/x");
    CHECK(has_pair(args, "-lm", "mmap"));
    CHECK(has_pair(args, "--lazy-mode", "off"));
    CHECK(has_token(args, "-nr")); // repacked tensors are not mmap-backed
    CHECK(has_pair(args, "--ctx-checkpoints", "1"));
    CHECK(has_pair(args, "--cache-ram", "0"));
    // no --spec-* flags at all (MTP with CPU-resident experts lost 27-50%, upstream #34485)
    CHECK(!has_token(args, "--spec-type"));
    CHECK(!has_token(args, "--spec-draft-n-min"));
    CHECK(!has_token(args, "--spec-draft-n-max"));
    CHECK(!has_token(args, "--spec-draft-p-min"));
    CHECK(!has_token(args, "--spec-draft-vocab"));
    CHECK(!has_token(args, "--spec-draft-n-ubatch"));
    CHECK(!has_token(args, "--mtp-override"));
    // GPU-only flags still never leak in
    CHECK(!has_token(args, "-cmoe"));
    CHECK(!has_token(args, "-fa"));
    // the rest of the CPU plan is unchanged
    CHECK(has_pair(args, "-hf", "aidevgen/Kiwi-Qwen4-35B-A3B-1bit-GGUF"));
    CHECK(has_pair(args, "-ngl", "0"));
    CHECK(has_pair(args, "-ot", "per_layer_token_embd.weight=CPU"));
    CHECK(has_pair(args, "-c", "8192"));
    CHECK(has_pair(args, "-np", "1"));
    CHECK(has_token(args, "--jinja"));

    // env: the 10 CPU flags plus the two low-RAM-only ones
    auto env = build_env(p);
    CHECK(env.size() == 12);
    bool tier = false, prefetch = false;
    for (const auto & kv : env) {
        if (kv.first == "AIDEV_RAM_TIER" && kv.second == "auto") {
            tier = true;
        }
        if (kv.first == "AIDEV_EXPERT_PREFETCH" && kv.second == "1") {
            prefetch = true;
        }
    }
    CHECK(tier && prefetch);

    // a non-low-RAM CPU plan never gets the two extra vars
    CHECK(build_env(choose(make_hw(30 * GiB, 8, false, {}))).size() == 10);
}

static void test_help_text() {
    auto h = help_text();
    CHECK(contains(h, "--help"));
    CHECK(contains(h, "--force"));
    CHECK(contains(h, "--threads"));
    CHECK(contains(h, "--benchmark"));
    CHECK(contains(h, "cpu-lowram"));
    CHECK(contains(h, "cpu-kiwi") && contains(h, "cpu-mango") && contains(h, "cpu-lowram") &&
          contains(h, "cuda-cherry") && contains(h, "vulkan-cherry"));
    CHECK(contains(h, "Cherry") && contains(h, "Mango") && contains(h, "Kiwi"));
    CHECK(contains(h, "8 GB") && contains(h, "24 GB") && contains(h, "40 GB") && contains(h, "26 GB") && contains(h, "16 GB"));
    CHECK(contains(h, "low-memory mode"));
    CHECK(contains(h, hf_repo(model_kind::mango)) && contains(h, hf_repo(model_kind::kiwi)) && contains(h, hf_repo(model_kind::cherry)));
    CHECK(contains(h, "aidevgen-log.txt"));
    // the download size of each model, and no stale size
    CHECK(contains(h, "about 21 GB") && contains(h, "about 31 GB") && contains(h, "about 34 GB"));
    CHECK(!contains(h, "12-25") && !contains(h, "30 GB"));
    // the VRAM need reads "8 GB" (the 7.5 GiB cutoff is an implementation detail)
    CHECK(!contains(h, "7.5"));
    // the test hook is documented
    CHECK(contains(h, "AIDEVGEN_NO_BROWSER=1"));
}

static void test_status_messages() {
    auto running = already_running_message();
    CHECK(contains(running, "already running in another window"));
    CHECK(contains(running, "close it first"));

    auto checking = checking_text();
    CHECK(contains(checking, "Checking this PC's hardware"));
    CHECK(contains(checking, "a minute or two")); // matches the probe timeout

    auto unknown = unknown_option_message();
    CHECK(contains(unknown, "--help"));
    CHECK(contains(unknown, "double-click"));
}

static void test_exit_message() {
    auto net = exit_message(1, { "0.00.111.913 E srv  server_run: failed to fetch model metadata: HTTPLIB failed: Could not establish connection" }, true);
    CHECK(contains(net, "internet"));
    CHECK(contains(net, "open aidevgen again"));

    auto dl = exit_message(1, { "1.0.0.0 E srv  server_run_i: failed to download model: download failed after 3 attempts" }, true);
    CHECK(contains(dl, "internet"));

    // the router's download worker reports its failure this way
    CHECK(contains(exit_message(1, { "1.0.0.0 E srv  server_run_d: download failed for model name=m: x" }, true), "internet"));

    // a full drive (or one that can't be written) also makes the download fail afterwards: the drive
    // sentence wins, and it names only the drive the model is saved on
    model_drive c_drive;
    c_drive.letter = "C:";
    const std::string disk_c = "The drive where the AI model is saved (C:) is full or can't be written to. "
                               "Free up at least 40 GB there and open aidevgen again.";
    CHECK(exit_message(1, { "1.0.0.0 E common_pull_file: error writing to file: C:\\Users\\Jo\\.cache\\huggingface\\hub\\m.gguf.downloadInProgress",
                            "1.0.0.0 E common_download_file_single_online: download failed after 3 attempts" }, true, c_drive) == disk_c);
    CHECK(exit_message(1, { "1.0.0.0 E llama_model_saver: write failed: No space left on device" }, true, c_drive) == disk_c);
    CHECK(exit_message(1, { "1.0.0.0 E something: There is not enough space on the disk." }, true, c_drive) == disk_c);

    // a harmless line from an offline start with a cached model must not decide the message of a later,
    // different failure (it used to turn an out-of-memory exit into "check the internet")
    const std::string offline = "0.00.500.000 E get_repo_commit: error: HTTPLIB failed: Could not establish connection";
    const std::string oom_line = "1.0.0.0 E ggml_backend_cuda_buffer_type_alloc_buffer: allocating 7000 MiB on device 0: cudaMalloc failed: out of memory";
    CHECK(contains(exit_message(1, { offline, oom_line }, true), "didn't fit in this PC's free memory"));
    CHECK(!contains(exit_message(3, { offline, "1.0.0.0 E srv    load_model: failed to load model" }, true), "internet"));
    // one failed attempt that the retry then got through is not a download failure either
    CHECK(!contains(exit_message(3, { "1.0.0.0 E common_pull_file: download failed: Connection (status: 0)",
                                      "1.0.0.0 E srv    load_model: failed to load model" }, true), "internet"));

    auto dll = exit_message(0xC0000135ll, {}, true);
    CHECK(contains(dll, "zip"));

    auto oom = exit_message(1, { "1.0.0.0 E ggml_backend_cuda_buffer_type_alloc_buffer: allocating 7000 MiB on device 0: cudaMalloc failed: out of memory" }, true);
    CHECK(contains(oom, "memory"));

    // the generic sentence names the log by file name only, and says where it is
    auto other = exit_message(3, { "1.0.0.0 E srv  load_model: failed to load model" }, true);
    CHECK(contains(other, "aidevgen-log.txt in the aidevgen folder"));
    auto other_tmp = exit_message(3, {}, false);
    CHECK(contains(other_tmp, "aidevgen-log.txt in your temp folder"));

    // the folder is often under "Downloads": a path in an error line must not read as a download failure
    auto path = exit_message(1, { "1.0.0.0 E llama_model_load: failed to open 'C:\\Users\\Jo\\Downloads\\aidevgen (1)\\draft_vocab_65536.txt'" }, true);
    CHECK(!contains(path, "internet"));

    auto bind = exit_message(1, { "1.0.0.0 E srv          init: couldn't bind HTTP server socket, hostname: 127.0.0.1, port: 8080" }, true);
    CHECK(contains(bind, "port"));

    CHECK(contains(port_busy_message(), "8080"));
    CHECK(contains(port_busy_message(), "8089"));
    // run from inside Explorer's zip view, aidevgen.exe is extracted alone: say to extract the zip first
    CHECK(missing_server_message(true) == "This folder is incomplete. Right-click the downloaded zip -> Extract All, "
                                          "then open aidevgen in the extracted folder.");
    CHECK(missing_server_message(false) == "This folder is incomplete. Extract the whole downloaded archive, "
                                           "then open aidevgen in the extracted folder.");
    CHECK(contains(start_failed_message(), server_exe_name()));
    CHECK(contains(start_failed_message(), "open aidevgen again"));
}

static std::function<std::string(const char *)> env_of(std::vector<std::pair<std::string, std::string>> vars) {
    return [vars](const char * name) -> std::string {
        for (const auto & kv : vars) {
            if (kv.first == name) {
                return kv.second;
            }
        }
        return "";
    };
}

// the drive llama-server's -hf cache is on, in common/hf-cache.cpp's order: LLAMA_CACHE, HF_HUB_CACHE,
// HUGGINGFACE_HUB_CACHE, HF_HOME, XDG_CACHE_HOME, then the home folder (USERPROFILE on Windows, HOME)
static void test_model_drive() {
    CHECK(locate_model_drive(env_of({ { "USERPROFILE", "C:\\Users\\Jo O'Neil" }, { "HOME", "/c/Users/Jo" } })).letter == "C:");
    CHECK(locate_model_drive(env_of({ { "LLAMA_CACHE", "e:\\models" }, { "USERPROFILE", "C:\\Users\\Jo" } })).letter == "E:");
    CHECK(locate_model_drive(env_of({ { "HF_HUB_CACHE", "F:\\hub" }, { "HF_HOME", "D:/hf" } })).letter == "F:");
    CHECK(locate_model_drive(env_of({ { "HF_HOME", "D:/hf" }, { "USERPROFILE", "C:\\Users\\Jo" } })).letter == "D:");
    CHECK(locate_model_drive(env_of({ { "XDG_CACHE_HOME", "G:\\cache" }, { "USERPROFILE", "C:\\Users\\Jo" } })).letter == "G:");

    const auto home = locate_model_drive(env_of({ { "HOME", "/home/jo" } }));
    CHECK(home.letter.empty() && home.home);
    const auto elsewhere = locate_model_drive(env_of({ { "LLAMA_CACHE", "/mnt/big/cache" }, { "HOME", "/home/jo" } }));
    CHECK(elsewhere.letter.empty() && !elsewhere.home);
    const auto unc = locate_model_drive(env_of({ { "LLAMA_CACHE", "\\\\server\\share" } }));
    CHECK(unc.letter.empty() && !unc.home);
    const auto nothing = locate_model_drive(env_of({}));
    CHECK(nothing.letter.empty() && nothing.home); // llama-server then falls back to the home folder

    CHECK(disk_full_message(locate_model_drive(env_of({ { "LLAMA_CACHE", "e:\\models" } }))) ==
          "The drive where the AI model is saved (E:) is full or can't be written to. Free up at least 40 GB there and open aidevgen again.");
    CHECK(disk_full_message(home) ==
          "Your home folder's drive, where the AI model is saved, is full or can't be written to. Free up at least 40 GB there and open aidevgen again.");
    CHECK(disk_full_message(elsewhere) ==
          "The drive where the AI model is saved is full or can't be written to. Free up at least 40 GB there and open aidevgen again.");
}

// Linux, started from a file manager (no terminal): re-launch inside a terminal emulator, never run unseen
static void test_terminal_relaunch() {
    const auto desktop = env_of({ { "DISPLAY", ":0" } });
    // double-clicked: neither stdin nor stdout is a terminal, a desktop session is there
    CHECK(should_relaunch_in_terminal(false, false, desktop));
    CHECK(should_relaunch_in_terminal(false, false, env_of({ { "WAYLAND_DISPLAY", "wayland-0" } })));
    // already in a terminal, or a terminal user redirecting output (stdin is still the terminal)
    CHECK(!should_relaunch_in_terminal(true, true, desktop));
    CHECK(!should_relaunch_in_terminal(true, false, desktop));
    // no desktop (ssh, a container, CI): nothing to open a window on
    CHECK(!should_relaunch_in_terminal(false, false, env_of({})));
    // the loop guard: the copy started inside the terminal never re-launches again
    CHECK(!should_relaunch_in_terminal(false, false, env_of({ { "DISPLAY", ":0" }, { "AIDEVGEN_IN_TERMINAL", "1" } })));

    // the argv-safe emulators first (each execs the remainder as separate argv elements, so a path with
    // spaces stays one element, never split), x-terminal-emulator last (see below)
    const auto cmds = terminal_commands("/opt/ai dev/aidevgen", { "--force", "cpu-kiwi" });
    CHECK(cmds.size() == 5);
    if (cmds.size() == 5) {
        CHECK((cmds[0] == std::vector<std::string>{ "gnome-terminal", "--", "/opt/ai dev/aidevgen", "--force", "cpu-kiwi" }));
        CHECK((cmds[1] == std::vector<std::string>{ "konsole", "-e", "/opt/ai dev/aidevgen", "--force", "cpu-kiwi" }));
        CHECK((cmds[2] == std::vector<std::string>{ "xfce4-terminal", "-x", "/opt/ai dev/aidevgen", "--force", "cpu-kiwi" }));
        CHECK((cmds[3] == std::vector<std::string>{ "xterm", "-e", "/opt/ai dev/aidevgen", "--force", "cpu-kiwi" }));
        CHECK((cmds[4] == std::vector<std::string>{ "x-terminal-emulator", "-e", "'/opt/ai dev/aidevgen' '--force' 'cpu-kiwi'" }));
    }
    CHECK(terminal_guard_var() == std::string("AIDEVGEN_IN_TERMINAL"));

    // no emulator: tell the user how, through whatever can show a message
    CHECK(no_terminal_message() == "aidevgen needs a terminal window to show its progress. Open a terminal in this folder and run ./aidevgen");
    const auto notes = notify_commands(no_terminal_message());
    CHECK(notes.size() == 2);
    if (notes.size() == 2) {
        CHECK((notes[0] == std::vector<std::string>{ "notify-send", "aidevgen", no_terminal_message() }));
        CHECK((notes[1] == std::vector<std::string>{ "zenity", "--error", "--title=aidevgen", "--text=" + no_terminal_message() }));
    }
}

// N7: POSIX shell single-quoting, read back by any POSIX shell as the original string, one word
static void test_shell_quote() {
    CHECK(shell_quote("") == "''");
    CHECK(shell_quote("aidevgen") == "'aidevgen'");
    CHECK(shell_quote("/opt/ai dev/aidevgen") == "'/opt/ai dev/aidevgen'");
    CHECK(shell_quote("$HOME/aidevgen") == "'$HOME/aidevgen'");           // $ not special inside '...'
    CHECK(shell_quote("`whoami`/aidevgen") == "'`whoami`/aidevgen'");     // backticks not special inside '...'
    CHECK(shell_quote("aidevgen (1)") == "'aidevgen (1)'");               // parentheses not special inside '...'
    // the embedded single quote: close the quoting, an escaped literal ', reopen the quoting
    CHECK(shell_quote("Jo O'Neil") == "'Jo O'\\''Neil'");
    // the report's own example path: spaces, ', "(1)", all at once
    CHECK(shell_quote("/home/jo/Jo O'Neil/aidevgen (1)/aidevgen") ==
          "'/home/jo/Jo O'\\''Neil/aidevgen (1)/aidevgen'");
    // round 1, point 3: ", \, an embedded newline and non-ASCII (UTF-8) bytes are all plain, unremarkable
    // bytes inside '...' - none of them is special, only ' itself is
    CHECK(shell_quote("say \"hi\"") == "'say \"hi\"'");
    CHECK(shell_quote("a\\b") == "'a\\b'");
    CHECK(shell_quote("line1\nline2") == "'line1\nline2'");
    CHECK(shell_quote("caf\xc3\xa9") == "'caf\xc3\xa9'"); // "café", UTF-8
}

// N7: a folder path with spaces must reach every emulator intact - the argv-safe ones (not re-parsed by a
// shell) get it as one argv element; x-terminal-emulator gets one shell-quoted string that stays one word
// even if whatever is behind that name joins-then-re-splits it (the reported Debian/Ubuntu wrapper bug)
static void test_terminal_relaunch_spaces_and_quotes() {
    const std::string self_exe = "/home/jo/Jo O'Neil/aidevgen (1)/aidevgen";
    const auto cmds = terminal_commands(self_exe, { "--title", "$HOME`s (1) chat" });
    CHECK(cmds.size() == 5);
    if (cmds.size() == 5) {
        // argv-safe forms: the path is untouched, still one argv element, wherever it sits
        for (size_t i = 0; i < 4; ++i) {
            CHECK(has_token(cmds[i], self_exe));
            CHECK(cmds[i].back() == "$HOME`s (1) chat");
        }
        // x-terminal-emulator: one shell-quoted string, each original argv element its own quoted word
        CHECK((cmds[4] == std::vector<std::string>{
                  "x-terminal-emulator", "-e",
                  shell_quote(self_exe) + " " + shell_quote("--title") + " " + shell_quote("$HOME`s (1) chat") }));
        // never a naive, unquoted re-join: that is exactly the bug (spaces/'/(/$ split the path apart)
        CHECK(!contains(cmds[4].back(), self_exe)); // the quoted form, not the raw path, must appear
        CHECK(contains(cmds[4].back(), "Jo O'\\''Neil"));
    }
}

// round 1, point 1 (N7 redesign): the relaunch script's own text - every real path/argument is
// shell_quote()'d, so a real `sh` always reconstructs them exactly, whatever the emulator did to get here
static void test_relaunch_script_text() {
    CHECK(relaunch_script_text("aidevgen", {}) == "#!/bin/sh\nrm -f -- \"$0\"\nexec 'aidevgen'\n");
    CHECK(relaunch_script_text("/opt/ai dev/aidevgen", { "--force", "cpu-kiwi" }) ==
          "#!/bin/sh\nrm -f -- \"$0\"\nexec '/opt/ai dev/aidevgen' '--force' 'cpu-kiwi'\n");
    // the report's own example path, plus an argument with $, ` and parentheses
    const std::string text =
        relaunch_script_text("/home/jo/Jo O'Neil/aidevgen (1)/aidevgen", { "--title", "$HOME`s (1) chat" });
    CHECK(text == "#!/bin/sh\n"
                  "rm -f -- \"$0\"\n"
                  "exec '/home/jo/Jo O'\\''Neil/aidevgen (1)/aidevgen' '--title' '$HOME`s (1) chat'\n");
    // every line of a script is well-formed sh, and the script deletes itself before (or whether or not)
    // the real program starts
    CHECK(contains(text, "#!/bin/sh\n"));
    CHECK(contains(text, "rm -f -- \"$0\"\n"));
    CHECK(contains(text, "exec "));
}

// the script's own path must never need quoting itself - it's the one token that still reaches the
// emulator directly, as the literal word after "sh"
static void test_is_safe_relaunch_path() {
    CHECK(is_safe_relaunch_path("/tmp/aidevgen-relaunch-1234.sh"));
    CHECK(is_safe_relaunch_path("/run/user/1000/aidevgen-relaunch-1234.sh"));
    CHECK(is_safe_relaunch_path("/home/jo/aidevgen-relaunch-1234.sh"));
    CHECK(!is_safe_relaunch_path(""));
    CHECK(!is_safe_relaunch_path("/home/Jo O'Neil/aidevgen-relaunch-1234.sh")); // space and '
    CHECK(!is_safe_relaunch_path("/tmp/$HOME.sh"));                            // $
    CHECK(!is_safe_relaunch_path("/tmp/aidevgen (1).sh"));                     // space and parentheses
    CHECK(!is_safe_relaunch_path("/home/caf\xc3\xa9/aidevgen-relaunch-1234.sh")); // non-ASCII (UTF-8)
}

static void test_relaunch_script_dirs() {
    CHECK((relaunch_script_dirs(env_of({})) == std::vector<std::string>{ "/tmp" }));
    CHECK((relaunch_script_dirs(env_of({ { "XDG_RUNTIME_DIR", "/run/user/1000" } })) ==
           std::vector<std::string>{ "/tmp", "/run/user/1000" }));
    CHECK((relaunch_script_dirs(env_of({ { "HOME", "/home/jo" } })) == std::vector<std::string>{ "/tmp", "/home/jo" }));
    CHECK((relaunch_script_dirs(env_of({ { "XDG_RUNTIME_DIR", "/run/user/1000" }, { "HOME", "/home/jo" } })) ==
           std::vector<std::string>{ "/tmp", "/run/user/1000", "/home/jo" }));

    CHECK(relaunch_script_name(1234) == "aidevgen-relaunch-1234.sh");
    CHECK(relaunch_script_name(1) == "aidevgen-relaunch-1.sh");
}

// every emulator gets the exact same two tokens after its flag now - no quoting decision left to make,
// and so no difference between the argv-safe ones and x-terminal-emulator any more
static void test_terminal_script_commands() {
    const auto cmds = terminal_script_commands("/tmp/aidevgen-relaunch-1234.sh");
    CHECK(cmds.size() == 5);
    if (cmds.size() == 5) {
        CHECK((cmds[0] == std::vector<std::string>{ "x-terminal-emulator", "-e", "sh", "/tmp/aidevgen-relaunch-1234.sh" }));
        CHECK((cmds[1] == std::vector<std::string>{ "gnome-terminal", "--", "sh", "/tmp/aidevgen-relaunch-1234.sh" }));
        CHECK((cmds[2] == std::vector<std::string>{ "konsole", "-e", "sh", "/tmp/aidevgen-relaunch-1234.sh" }));
        CHECK((cmds[3] == std::vector<std::string>{ "xfce4-terminal", "-x", "sh", "/tmp/aidevgen-relaunch-1234.sh" }));
        CHECK((cmds[4] == std::vector<std::string>{ "xterm", "-e", "sh", "/tmp/aidevgen-relaunch-1234.sh" }));
    }
}

// a second double-click opens the chat of the copy that is already running
static void test_second_launch() {
    CHECK(parse_port_file("8081\n") == 8081);
    CHECK(parse_port_file(" 8089 ") == 8089);
    CHECK(parse_port_file("8080") == 8080);
    CHECK(parse_port_file("8090") == -1); // outside the launcher's ports
    CHECK(parse_port_file("80") == -1);
    CHECK(parse_port_file("") == -1);
    CHECK(parse_port_file("abc") == -1);
    CHECK(parse_port_file("8081x") == -1);

    CHECK(parse_http_status("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n") == 200);
    CHECK(parse_http_status("HTTP/1.0 503 Service Unavailable\r\n") == 503);
    CHECK(parse_http_status("garbage") == -1);
    CHECK(parse_http_status("") == -1);

    CHECK(already_running_opening_text() == "aidevgen is already running - opening the chat again.");
}

// the build identity's third line: the engine DLL/so next to llama-server, same naming contract as
// server_exe_name() (N8: llama-server.exe on Windows is a small stub, the engine code is in this library)
static void test_server_impl_lib_name() {
#ifdef _WIN32
    CHECK(server_impl_lib_name() == "llama-server-impl.dll");
#else
    CHECK(server_impl_lib_name() == "libllama-server-impl.so");
#endif
}

// the build identity line: sha256 of the launcher and of llama-server, computed at run time
static void test_sha256() {
    CHECK(sha256_hex("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(sha256_hex("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(sha256_hex("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") ==
          "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    // streamed in uneven pieces across block boundaries gives the same digest as one piece
    const std::string million(1000000, 'a');
    CHECK(sha256_hex(million) == "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
    sha256_stream s;
    for (size_t off = 0; off < million.size();) {
        const size_t n = std::min<size_t>(million.size() - off, 1 + off % 997);
        s.update(million.data() + off, n);
        off += n;
    }
    CHECK(s.hex() == "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
}

// nothing printed to the console may carry a local path (they contain the user name)
static void test_no_paths_in_console_text() {
    const std::vector<std::string> bindirs = { "C:\\Users\\Jo O'Neil\\aidevgen (1)", "/home/jo/aidevgen" };
    for (const auto & bindir : bindirs) {
        const std::vector<std::string> errs = {
            "1.0.0.0 E common_pull_file: error opening local file for writing: " + bindir + "/x.gguf",
            "1.0.0.0 E llama_model_load: failed to open '" + bindir + "/draft_vocab_65536.txt'",
            "1.0.0.0 E srv  send_error: task id = 1, error: request (9001 tokens) exceeds the available context size (8192 tokens) in " + bindir,
        };
        const auto hw_gpu = make_hw(64 * GiB, 24, true, { make_gpu("CUDA", "CUDA0", 11 * GiB, 12 * GiB) });
        const auto hw_low = make_hw(8 * GiB, 4, false, {});
        std::vector<std::string> out = {
            missing_server_message(true), missing_server_message(false), start_failed_message(), port_busy_message(),
            already_running_message(), already_running_opening_text(), gpu_fallback_text(model_kind::mango), no_terminal_message(),
            checking_text(), still_checking_gpu_text(), getting_ready_text(model_kind::mango), getting_ready_text(model_kind::none), loading_text(),
            unknown_option_message(), help_text(),
            download_text(1, 2), speed_text(eval_line("256", "20.88")),
            summary_line(hw_gpu, choose(hw_gpu)), choose(hw_gpu).reason, choose(hw_low).reason,
            force_plan("cuda-cherry", hw_low).reason, force_plan(bindir, hw_low).reason,
        };
        for (long long code : { 1ll, 3ll, 0xC0000135ll }) {
            out.push_back(exit_message(code, errs, true));
            out.push_back(exit_message(code, errs, false));
        }
        // the drive sentence, with the cache under the user's folder
        const auto drive = locate_model_drive(env_of({ { "USERPROFILE", bindir }, { "HOME", bindir } }));
        out.push_back(exit_message(1, { "1.0.0.0 E common_pull_file: error writing to file: " + bindir + "/m.gguf" }, true, drive));
        out.push_back(disk_full_message(drive));
        for (const auto & e : errs) {
            out.push_back(runtime_notice(e));
        }
        for (const auto & s : out) {
            CHECK(!contains(s, ":\\"));
            CHECK(!contains(s, "/home/"));
            CHECK(!contains(s, bindir));
            CHECK(!contains(s, "Jo O'Neil"));
        }
    }
}

//
// SMBIOS byte fixtures (hand-built type 1 + type 17 structures, plus the end marker) for launcher-memory.cpp
//

static void put_u16(std::vector<uint8_t> & body, size_t off, uint16_t v) {
    body[off] = (uint8_t) (v & 0xFF);
    body[off + 1] = (uint8_t) (v >> 8);
}

// one SMBIOS structure: 4-byte header (type, length, handle) + `body` + the string-set (NUL-terminated
// strings, 1-indexed, followed by one extra NUL; no strings at all is just the double-NUL)
static void append_structure(std::vector<uint8_t> & raw, uint8_t type, const std::vector<uint8_t> & body,
                              const std::vector<std::string> & strings) {
    raw.push_back(type);
    raw.push_back((uint8_t) (body.size() + 4));
    raw.push_back(0);
    raw.push_back(0); // handle, unused by our parser
    raw.insert(raw.end(), body.begin(), body.end());
    for (const auto & s : strings) {
        raw.insert(raw.end(), s.begin(), s.end());
        raw.push_back(0);
    }
    raw.push_back(0); // the extra terminator (the only byte when `strings` is empty)
}

static void append_end_marker(std::vector<uint8_t> & raw) {
    append_structure(raw, 127, {}, {});
}

// SMBIOS type 1 (System Information): Manufacturer (offset 0x04) and Product Name (offset 0x05), the two
// fields smbios_is_virtual_machine looks at
static std::vector<uint8_t> make_type1(const std::string & manufacturer, const std::string & product) {
    std::vector<uint8_t> raw;
    append_structure(raw, 1, { 1, 2, 0, 0 }, { manufacturer, product });
    return raw;
}

// SMBIOS type 17 (Memory Device), SMBIOS 2.3+ layout through Configured Memory Speed (offset 0x20,
// structure length 0x22): Size at 0x0C (0 = no module installed, counted in `slots` only), Speed at 0x15,
// Configured Memory Speed at 0x20. `size_nonzero` only ever needs to be zero or non-zero - memory_info
// never reports a module's actual capacity
static std::vector<uint8_t> make_type17(int size_nonzero, int speed_mts, int configured_mts) {
    std::vector<uint8_t> body(0x1E, 0); // body offsets correspond to structure offsets 0x04..0x21
    put_u16(body, 0x0C - 4, (uint16_t) size_nonzero);
    put_u16(body, 0x15 - 4, (uint16_t) speed_mts);
    put_u16(body, 0x20 - 4, (uint16_t) configured_mts);
    std::vector<uint8_t> raw;
    append_structure(raw, 17, body, {});
    return raw;
}

static std::vector<uint8_t> make_table(const std::vector<uint8_t> & type1,
                                        const std::vector<std::vector<uint8_t>> & type17s) {
    std::vector<uint8_t> raw = type1;
    for (const auto & t : type17s) {
        raw.insert(raw.end(), t.begin(), t.end());
    }
    append_end_marker(raw);
    return raw;
}

static const std::vector<uint8_t> NORMAL_PC = make_type1("ASUSTeK COMPUTER INC.", "ROG STRIX B550-F GAMING");

static void test_smbios_is_virtual_machine() {
    CHECK(smbios_is_virtual_machine(make_table(make_type1("VMware, Inc.", "VMware Virtual Platform"), {})));
    CHECK(smbios_is_virtual_machine(make_table(make_type1("innotek GmbH", "VirtualBox"), {})));
    CHECK(smbios_is_virtual_machine(make_table(make_type1("QEMU", "Standard PC (i440FX + PIIX, 1996)"), {})));
    CHECK(smbios_is_virtual_machine(make_table(make_type1("Xen", "HVM domU"), {})));
    CHECK(smbios_is_virtual_machine(make_table(make_type1("Parallels Software International Inc.", "Parallels Virtual Platform"), {})));
    CHECK(smbios_is_virtual_machine(make_table(make_type1("Microsoft Corporation", "Virtual Machine"), {}))); // Hyper-V
    // manufacturer "Microsoft Corporation" alone is a Surface laptop, not a VM
    CHECK(!smbios_is_virtual_machine(make_table(make_type1("Microsoft Corporation", "Surface Laptop 5"), {})));
    CHECK(!smbios_is_virtual_machine(make_table(NORMAL_PC, {})));
    CHECK(!smbios_is_virtual_machine({})); // empty table: no type 1 structure found
}

// "our PC" from the research plan: 2 x 32 GB, 3200/3200, 4 slots (2 populated, 2 empty)
static void test_smbios_our_pc_known_no_advice() {
    const auto raw = make_table(NORMAL_PC, {
        make_type17(0x8000, 3200, 3200),
        make_type17(0x8000, 3200, 3200),
        make_type17(0, 0, 0),
        make_type17(0, 0, 0),
    });
    const memory_info m = parse_smbios_memory(raw);
    CHECK(m.known);
    CHECK(m.dimms_populated == 2);
    CHECK(m.slots == 4);
    CHECK(m.rated_mts == 3200);
    CHECK(m.running_mts == 3200);
    CHECK(memory_advice(m).empty());
}

// 2 sticks rated 3200, running 2133 (XMP/EXPO off, or at least a platform ceiling below 3200)
static void test_smbios_slow_speed_advice() {
    const auto raw = make_table(NORMAL_PC, { make_type17(0x8000, 3200, 2133), make_type17(0x8000, 3200, 2133) });
    const memory_info m      = parse_smbios_memory(raw);
    const std::string advice = memory_advice(m);
    CHECK(m.known);
    CHECK(contains(advice, "XMP"));
    CHECK(contains(advice, "EXPO"));
    CHECK(contains(advice, "If your CPU and motherboard"));
    CHECK(!contains(advice, "second stick")); // both slots populated: no single-stick advice too
}

// 1 of 2 slots populated, running at its own rated speed (no slowdown to report)
static void test_smbios_single_stick_advice() {
    const auto raw = make_table(NORMAL_PC, { make_type17(0x8000, 3200, 3200), make_type17(0, 0, 0) });
    const memory_info m      = parse_smbios_memory(raw);
    const std::string advice = memory_advice(m);
    CHECK(m.known);
    CHECK(m.dimms_populated == 1);
    CHECK(m.slots == 2);
    CHECK(contains(advice, "second stick"));
    CHECK(!contains(advice, "XMP"));
}

static void test_smbios_unknown_cases() {
    // empty table
    CHECK(!parse_smbios_memory({}).known);
    CHECK(memory_advice(parse_smbios_memory({})).empty());

    // truncated table: a type 17 header claims a length (0x22) longer than the bytes actually present
    std::vector<uint8_t> truncated = { 17, 0x22, 0, 0, 0, 0, 0, 0 }; // header + a few body bytes, then nothing
    CHECK(!parse_smbios_memory(truncated).known);
    CHECK(memory_advice(parse_smbios_memory(truncated)).empty());

    // all speeds 0 (SMBIOS's own "unknown" sentinel, not a real 0 MT/s)
    const auto raw = make_table(NORMAL_PC, { make_type17(0x8000, 0, 0), make_type17(0x8000, 0, 0) });
    const memory_info m = parse_smbios_memory(raw);
    CHECK(!m.known);
    CHECK(memory_advice(m).empty());
}

static void test_smbios_rejects_implausible_speed() {
    const auto low  = make_table(NORMAL_PC, { make_type17(0x8000, 266, 266) });
    const auto high = make_table(NORMAL_PC, { make_type17(0x8000, 50000, 50000) });
    CHECK(!parse_smbios_memory(low).known);
    CHECK(!parse_smbios_memory(high).known);
    CHECK(memory_advice(parse_smbios_memory(low)).empty());
    CHECK(memory_advice(parse_smbios_memory(high)).empty());
}

static void test_smbios_vm_skips_advice() {
    // a VM fixture built with the same "slow + single stick" numbers that trigger both sentences on real
    // hardware: inside a VM, advice must still come back empty
    const auto vmware = make_table(make_type1("VMware, Inc.", "VMware Virtual Platform"),
                                    { make_type17(0x8000, 3200, 2133), make_type17(0, 0, 0) });
    const auto hyperv  = make_table(make_type1("Microsoft Corporation", "Virtual Machine"),
                                    { make_type17(0x8000, 3200, 2133), make_type17(0, 0, 0) });
    CHECK(!parse_smbios_memory(vmware).known);
    CHECK(memory_advice(parse_smbios_memory(vmware)).empty());
    CHECK(!parse_smbios_memory(hyperv).known);
    CHECK(memory_advice(parse_smbios_memory(hyperv)).empty());

    // a real Surface laptop (manufacturer "Microsoft Corporation", not a VM): advice is still computed
    const auto surface = make_table(make_type1("Microsoft Corporation", "Surface Laptop 5"),
                                     { make_type17(0x8000, 3200, 3200), make_type17(0, 0, 0) });
    const memory_info sm = parse_smbios_memory(surface);
    CHECK(sm.known);
    CHECK(contains(memory_advice(sm), "second stick"));
}

static void test_memory_summary() {
    const memory_info known_m{ /*dimms_populated=*/2, /*slots=*/4, /*rated_mts=*/3200, /*running_mts=*/3200, /*known=*/true };
    CHECK(memory_summary(known_m) == "rated 3200 MT/s, running 3200 MT/s, 2 of 4 slots used");
    const memory_info unknown_m;
    CHECK(memory_summary(unknown_m) == "unknown");
}

// the hint is shown in the window only once per hardware change: the same fingerprint twice must not
// show it again, but a changed, missing or corrupt cache must
static void test_memory_advice_shown_only_on_hardware_change() {
    const auto raw = make_table(NORMAL_PC, { make_type17(0x8000, 3200, 3200), make_type17(0, 0, 0) });
    const memory_info m  = parse_smbios_memory(raw);
    const hw_info      hw = make_hw(48 * GiB, 24, true, {});
    const std::string  now    = hardware_fingerprint(hw, m);
    const std::string  advice = memory_advice(m);
    CHECK(!advice.empty()); // single-stick: there is something to show in the first place

    auto would_show = [&](const std::string & cached) { return !advice.empty() && fingerprint_changed(cached, now); };

    CHECK(!would_show(now));  // same fingerprint twice: not shown again
    CHECK(would_show(""));   // missing cache: shown
    CHECK(would_show("not a real fingerprint")); // corrupt cache: shown

    // a genuine hardware change (a GPU added) changes the fingerprint too, so the old cache no longer
    // matches and the hint is shown again on the next start
    const hw_info      hw2  = make_hw(48 * GiB, 24, true, { make_gpu("CUDA", "CUDA0", 11 * GiB, 12 * GiB) });
    const std::string  now2 = hardware_fingerprint(hw2, m);
    CHECK(now2 != now);
    CHECK(fingerprint_changed(now /* stale cache from before the GPU was added */, now2));
}

//
// --benchmark report, plain-ASCII text
//

static void test_benchmark_report_has_all_fields() {
    hw_info hw = make_hw(32 * GiB, 16, true, { make_gpu("CUDA", "CUDA0", 11 * GiB, 12 * GiB) });
    hw.physical_cores = 8;
    hw.perf_cores      = 6;

    launch_plan p;
    p.model            = model_kind::kiwi;
    p.backend          = "CPU";
    p.device           = "none";
    p.threads          = 8;
    p.threads_batch    = 8;
    p.moe_cache_mib    = 0;
    p.prompt_cache_mib = 4405;
    p.low_ram          = true;

    const auto report = benchmark_report_text(
        hw, p, { 18.5, 19.0, 17.75 }, "rated 3200 MT/s, running 3200 MT/s, 2 of 4 slots used");

    CHECK(contains(report, "Cores: 8 physical, 6 P-cores"));
    CHECK(contains(report, "RAM: 32 GB"));
    CHECK(contains(report, "GPU: NVIDIA GeForce RTX 3060"));
    CHECK(contains(report, "Model: Kiwi"));
    CHECK(contains(report, "Backend: CPU"));
    CHECK(contains(report, "Threads: 8"));
    CHECK(contains(report, "Batch threads: 8"));
    CHECK(contains(report, "Cache: 0 MiB"));
    CHECK(contains(report, "Prompt cache: 4405 MiB"));
    CHECK(contains(report, "Low-RAM mode: yes"));
    CHECK(contains(report, "Memory: rated 3200 MT/s, running 3200 MT/s, 2 of 4 slots used"));
    CHECK(contains(report, "Run 1: 18.50 tokens per second"));
    CHECK(contains(report, "Run 2: 19.00 tokens per second"));
    CHECK(contains(report, "Run 3: 17.75 tokens per second"));
    CHECK(contains(report, "Median: 18.50 tokens per second"));

    // no GPU found ("none"), and an empty memory line prints as "unknown"
    const hw_info hw_cpu = make_hw(48 * GiB, 12, true, {});
    launch_plan    p_cpu;
    p_cpu.model   = model_kind::mango;
    p_cpu.backend = "CPU";
    const auto report2 = benchmark_report_text(hw_cpu, p_cpu, {}, "");
    CHECK(contains(report2, "GPU: none"));
    CHECK(contains(report2, "Memory: unknown"));
    CHECK(contains(report2, "Low-RAM mode: no"));
}

static void test_benchmark_report_marks_failed_runs() {
    const hw_info   hw = make_hw(32 * GiB, 8, false, {});
    launch_plan     p;
    p.model   = model_kind::kiwi;
    p.backend = "CPU";
    const auto report = benchmark_report_text(hw, p, { 21.0, -1, 20.0 }, "");
    CHECK(contains(report, "Run 1: 21.00 tokens per second"));
    CHECK(contains(report, "Run 2: failed"));
    CHECK(contains(report, "Run 3: 20.00 tokens per second"));
    CHECK(contains(report, "Median: 20.50 tokens per second")); // median of the 2 good runs
}

static bool is_ascii_text(const std::string & s) {
    for (unsigned char c : s) {
        if (c == 0x09 || c == 0x0A) {
            continue;
        }
        if (c < 0x20 || c > 0x7E) {
            return false;
        }
    }
    return true;
}

static void test_all_user_text_is_ascii() {
    std::vector<std::string> texts = {
        checking_text(),
        loading_text(),
        getting_ready_text(model_kind::mango),
        getting_ready_text(model_kind::kiwi),
        getting_ready_text(model_kind::cherry),
        getting_ready_text(model_kind::none),
        still_checking_gpu_text(),
        help_text(),
        download_text(1, 2),
        gpu_fallback_text(model_kind::mango),
        gpu_fallback_text(model_kind::kiwi),
        gpu_fallback_text(model_kind::cherry),
        gpu_fallback_text(model_kind::none),
    };

    // every row of the decision table, plus both refusal branches (no GPU, and a GPU without enough RAM)
    const std::vector<hw_info> rows = {
        make_hw(64 * GiB, 24, true, { make_gpu("CUDA", "CUDA0", 11 * GiB, 12 * GiB) }), // cherry
        make_hw(48 * GiB, 24, true, {}),                                               // mango
        make_hw(30 * GiB, 24, true, {}),                                               // kiwi
        make_hw(20 * GiB, 24, true, {}),                                               // none (no GPU)
        make_hw(16 * GiB, 24, true, { make_gpu("CUDA", "CUDA0", 11 * GiB, 12 * GiB) }), // none (GPU, low RAM)
    };
    for (const auto & hw : rows) {
        const auto plan = choose(hw);
        texts.push_back(plan.reason);
        texts.push_back(summary_line(hw, plan));
    }

    for (const auto & t : texts) {
        CHECK(is_ascii_text(t));
    }
}

//
// Installed-RAM and disk-type checks
//

static void test_refuse_message_names_igpu_gap() {
    const uint64_t visible   = (uint64_t) (13.9 * (double) GiB);
    const uint64_t installed = 16 * GiB;
    CHECK(refusal_text(visible, installed) ==
          "This PC shows 14 GB of memory to Windows, but 16 GB is installed. Some of it may be reserved "
          "for the built-in graphics. If your BIOS has a setting for shared graphics memory (UMA Frame "
          "Buffer, DVMT or Shared Memory), lowering it leaves more for the AI.");
}

static void test_refuse_message_plain() {
    const uint64_t    visible  = (uint64_t) (13.9 * (double) GiB);
    const std::string expected = "This PC doesn't have enough memory to run this AI model. It needs at "
                                  "least 16 GB of RAM; this PC has 14 GB.";
    CHECK(refusal_text(visible, 8 * GiB) == expected); // installed also below 16 GB
    CHECK(refusal_text(visible, 0) == expected);       // installed unknown
}

static void test_disk_type_hdd_changes_message() {
    const std::string expected = "This PC keeps the AI model on a hard disk or USB drive, not a "
                                  "solid-state drive, so each reply could take several minutes.";
    CHECK(disk_warning_sentence(disk_kind::hdd) == expected);
    CHECK(disk_warning_sentence(disk_kind::removable) == expected);
}

static void test_disk_type_ssd_keeps_default_message() {
    CHECK(disk_warning_sentence(disk_kind::ssd).empty());
}

static void test_disk_type_unknown_keeps_default_message() {
    // fail open: an unidentified disk never changes the message, let alone refuses
    CHECK(disk_warning_sentence(disk_kind::unknown).empty());
}

//
// Cross-feature wiring checks (refusal_text()/disk_warning_sentence() wired into cpu_rows()/choose())
//

static void test_refusal_uses_igpu_text_when_installed_16gb() {
    // below LOWRAM_MIN_RAM (15 GiB) visible RAM, but 16 GiB actually installed: choose() must pass
    // hw.installed_ram_bytes through to refusal_text() so the iGPU-gap wording appears here too, not
    // just when refusal_text() is called directly (see test_refuse_message_names_igpu_gap above)
    hw_info hw              = make_hw(12 * GiB, 8, false, {});
    hw.installed_ram_bytes  = 16 * GiB;
    auto refused = choose(hw);
    CHECK(refused.model == model_kind::none);
    CHECK(contains(refused.reason, "is installed"));
    CHECK(contains(refused.reason, "BIOS"));
    CHECK(!contains(refused.reason, "It needs at least 16 GB of RAM"));
}

static void test_low_ram_reason_on_hdd() {
    // low-memory band (15 GiB <= RAM < the Kiwi cutoff) with the model on a spinning/USB disk: cpu_rows()
    // must swap in disk_warning_sentence()'s text instead of the generic "Replies will be slow."
    hw_info hw    = make_hw(20 * GiB, 8, false, {});
    hw.model_disk = disk_kind::hdd;
    auto p = choose(hw);
    CHECK(p.model == model_kind::kiwi);
    CHECK(p.low_ram);
    CHECK(contains(p.reason, "low-memory mode"));
    CHECK(contains(p.reason, "hard disk or USB drive"));
    CHECK(!contains(p.reason, "Replies will be slow."));
}

static void test_low_ram_reason_on_ssd() {
    // same band, but an SSD (or unknown, the default): the "Replies will be slow." sentence is unchanged
    hw_info hw    = make_hw(20 * GiB, 8, false, {});
    hw.model_disk = disk_kind::ssd;
    auto p = choose(hw);
    CHECK(p.model == model_kind::kiwi);
    CHECK(p.low_ram);
    CHECK(contains(p.reason, "low-memory mode"));
    CHECK(contains(p.reason, "Replies will be slow."));
    CHECK(!contains(p.reason, "hard disk"));
}

// fix round 1: the pure half of detect_model_disk()'s Linux branch (launcher-main.cpp), which reads
// /sys/.../queue/rotational and /sys/.../removable for the resolved whole-disk device
static void test_disk_kind_from_sysfs() {
    // rotational "1": hdd, regardless of removable or the path (a spinning disk is slow over USB too)
    CHECK(disk_kind_from_sysfs("1", "0", "/sys/devices/pci0000:00/0000:00:1f.2/ata1/host0/target0:0:0/"
                                          "0:0:0:0/block/sda") == disk_kind::hdd);
    CHECK(disk_kind_from_sysfs("1\n", "1\n", "/sys/devices/pci0000:00/0000:00:14.0/usb1/1-1/.../block/sdb") ==
          disk_kind::hdd);

    // not rotational, not removable, no "/usb" in the path: ssd
    CHECK(disk_kind_from_sysfs("0", "0", "/sys/devices/pci0000:00/0000:00:1d.0/.../nvme/nvme0/nvme0n1") ==
          disk_kind::ssd);

    // not rotational, removable "1": a USB flash/SSD drive that reports itself as removable
    CHECK(disk_kind_from_sysfs("0", "1", "/sys/devices/pci0000:00/0000:00:14.0/usb1/1-1/.../block/sdc") ==
          disk_kind::removable);

    // not rotational, removable "0", but the resolved sysfs path itself goes through "/usb": still
    // removable (some USB-attached drives don't set the removable flag)
    CHECK(disk_kind_from_sysfs("0", "0", "/sys/devices/pci0000:00/0000:00:14.0/usb1/1-1/.../block/sdd") ==
          disk_kind::removable);

    // missing/unreadable/garbage: fail open to unknown, never guess
    CHECK(disk_kind_from_sysfs("", "", "") == disk_kind::unknown);
    CHECK(disk_kind_from_sysfs("x", "y", "/sys/block/sda") == disk_kind::unknown);
    // rotational "0" (not hdd), but removable is garbage and the path has no "/usb" hint either
    CHECK(disk_kind_from_sysfs("0", "garbage", "/sys/devices/pci0000:00/.../nvme0n1") == disk_kind::unknown);
}

int main() {
    test_choose_cuda_12gb_64gb();
    test_choose_cuda_cap();
    test_choose_cache_floor();
    test_choose_cuda_little_free_vram();
    test_choose_vulkan_when_no_cuda();
    test_choose_prefers_cuda_over_vulkan();
    test_choose_picks_biggest_cuda_card();
    test_choose_gpu_too_small_falls_to_cpu();
    test_choose_gpu_ok_but_ram_low();
    test_choose_vram_8gb_class();
    test_choose_thresholds_exact();
    test_choose_no_gpu_backend();
    test_choose_ram_display_never_contradicts();
    test_cpu_fallback();
    test_threads();
    test_threads_physical_cores();
    test_detect_perf_cores();
    test_group_linux_cpus();
    test_threads_hybrid_batch();
    test_threads_override();
    test_physical_cores_from_cpuinfo();
    test_hf_repo();
    test_mtp_companion_file();
    test_join_path();
    test_all_models();
    test_model_fits();
    test_model_speed_and_quality_text_never_empty_for_real_models();
    test_parse_menu_choice();
    test_model_menu_text();
    test_plan_for_model();
    test_build_args_cpu_mango();
    test_build_args_cpu_kiwi();
    test_build_args_cuda_cherry();
    test_build_args_vulkan_cherry();
    test_build_args_mtp_override();
    test_build_args_none_is_empty();
    test_build_args_quotes_paths();
    test_build_args_has_prio_on_windows_only();
    test_win_cmdline();
#ifdef _WIN32
    test_win_cmdline_roundtrip();
#endif
    test_build_env_cpu_has_10_flags();
    test_build_env_gpu_empty();
    test_pick_port_skips_busy();
    test_classify_line();
    test_speed_text();
    test_runtime_notice();
    test_download_progress();
    test_parse_list_devices();
    test_list_devices_complete();
    test_startup_notices();
    test_summary_line();
    test_force_override();
    test_low_ram_mode();
    test_cache_ram_mib();
    test_build_args_always_sets_cache_ram();
    test_build_args_low_ram();
    test_help_text();
    test_status_messages();
    test_exit_message();
    test_model_drive();
    test_terminal_relaunch();
    test_shell_quote();
    test_terminal_relaunch_spaces_and_quotes();
    test_relaunch_script_text();
    test_is_safe_relaunch_path();
    test_relaunch_script_dirs();
    test_terminal_script_commands();
    test_second_launch();
    test_server_impl_lib_name();
    test_sha256();
    test_no_paths_in_console_text();
    test_smbios_is_virtual_machine();
    test_smbios_our_pc_known_no_advice();
    test_smbios_slow_speed_advice();
    test_smbios_single_stick_advice();
    test_smbios_unknown_cases();
    test_smbios_rejects_implausible_speed();
    test_smbios_vm_skips_advice();
    test_memory_summary();
    test_memory_advice_shown_only_on_hardware_change();
    test_benchmark_report_has_all_fields();
    test_benchmark_report_marks_failed_runs();
    test_all_user_text_is_ascii();
    test_refuse_message_names_igpu_gap();
    test_refuse_message_plain();
    test_disk_type_hdd_changes_message();
    test_disk_type_ssd_keeps_default_message();
    test_disk_type_unknown_keeps_default_message();
    test_refusal_uses_igpu_text_when_installed_16gb();
    test_low_ram_reason_on_hdd();
    test_low_ram_reason_on_ssd();
    test_disk_kind_from_sysfs();

    if (g_failed != 0) {
        fprintf(stderr, "test-aidevgen-launcher: %d of %d checks FAILED\n", g_failed, g_checks);
        return 1;
    }
    printf("test-aidevgen-launcher: %d/%d checks pass\n", g_checks, g_checks);
    return 0;
}
