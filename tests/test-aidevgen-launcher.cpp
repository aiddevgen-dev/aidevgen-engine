// tests for the pure part of the aidevgen launcher (tools/aidevgen-launcher/launcher-core.cpp,
// tools/aidevgen-launcher/launcher-memory.cpp) and for the --json events (launcher-json.h): the --force plans,
// the output filter, the messages, the exit codes.
// what is chosen for a PC is tested with the plan (tests/test-aidev-plan-*.cpp), the options in
// tests/test-aidevgen-launcher-options.cpp
//
// standalone build, no CMake tree needed: this file, common/aidev-plan-*.cpp and every launcher-*.cpp of
// tools/aidevgen-launcher except launcher-main.cpp, with -std=c++17 -I tools/aidevgen-launcher -I common

#include "aidev-plan.h"
#include "launcher-core.h"
#include "launcher-json.h"
#include "launcher-memory.h"
#include "launcher-options.h"
#include "launcher-ui.h"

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

// the --force plans: a PC like our test PC with one card
static launch_plan force_card(const std::string & backend, uint64_t vram_free, uint64_t vram_total, uint64_t ram = 64 * GiB,
                              int logical = 24) {
    return force_plan(backend == "CUDA" ? "cuda-cherry" : "vulkan-cherry",
                      make_hw(ram, logical, true, { make_gpu(backend, backend + "0", vram_free, vram_total) }));
}

static launch_plan force_mango(uint64_t ram = 48 * GiB, int logical = 24) {
    return force_plan("cpu-mango", make_hw(ram, logical, true, {}));
}

static void test_force_cuda_card() {
    auto p = force_card("CUDA", 11 * GiB, 12 * GiB);
    CHECK(p.model == model_kind::cherry);
    CHECK(p.backend == "CUDA");
    CHECK(p.device == "CUDA0");
    CHECK(p.moe_cache_mib == 7056); // 11264 - 4000 is over the cap
    CHECK(p.threads == 1);
    CHECK(p.threads_batch == 8);
    CHECK(!p.reason.empty());

    CHECK(force_card("CUDA", 20 * GiB, 24 * GiB).moe_cache_mib == 7056);   // the cap
    CHECK(force_card("CUDA", 7 * GiB, 8191 * MiB).moe_cache_mib == 3168);  // follows FREE VRAM: 7168 - 4000
}

static void test_force_cache_rounds_down() {
    // CUDA: 8000.5 MiB - 4000 -> 4000. Vulkan: 0.6 * 8000.5 MiB = 4800.3 -> 4800
    CHECK(force_card("CUDA", 8000 * MiB + MiB / 2, 12 * GiB).moe_cache_mib == 4000);
    CHECK(force_card("Vulkan", 8000 * MiB + MiB / 2, 12 * GiB).moe_cache_mib == 4800);
}

static void test_force_cuda_little_free_vram() {
    // other programs hold most of the card: the smallest cache, and the CPU computes a share of the experts
    auto p = force_card("CUDA", 4000 * MiB, 12 * GiB);
    CHECK(p.moe_cache_mib == 1000);
    CHECK(p.threads == 6);
    CHECK(p.threads_batch == 6);
    auto args = build_args(p, 8080, "D:/x");
    CHECK(has_pair(args, "--moe-cache-cpu-share", "0.25"));
    CHECK(has_pair(args, "-t", "6"));
    CHECK(has_pair(args, "-tb", "6"));
}

static void test_force_picks_biggest_card() {
    auto p = force_plan("cuda-cherry", make_hw(64 * GiB, 24, true, {
        make_gpu("Vulkan", "Vulkan0", 15 * GiB, 16 * GiB),
        make_gpu("CUDA", "CUDA0", 7 * GiB,  8 * GiB),
        make_gpu("CUDA", "CUDA1", 15 * GiB, 16 * GiB),
    }));
    CHECK(p.model == model_kind::cherry);
    CHECK(p.device == "CUDA1");
}

static void test_should_retry_on_cpu() {
    // which failures are this setup's own (try a lower one) and which every setup would share (don't)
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
    CHECK(force_mango().threads == 12);
    CHECK(force_plan("cpu-mango", make_hw(48 * GiB, 4,  false, {})).threads == 4);
    CHECK(force_plan("cpu-mango", make_hw(48 * GiB, 2,  false, {})).threads == 4);
    CHECK(force_plan("cpu-mango", make_hw(48 * GiB, 2,  true,  {})).threads == 4);
    CHECK(force_plan("cpu-mango", make_hw(48 * GiB, 12, false, {})).threads == 12);
    // Vulkan uses the same rule; on CUDA the card does the work, so one thread
    CHECK(force_card("Vulkan", 11 * GiB, 12 * GiB).threads == 12);
    CHECK(force_card("CUDA", 11 * GiB, 12 * GiB).threads == 1);
}

static void test_threads_physical_cores() {
    // hybrid i7-12700H style: 6 P-cores with SMT + 8 E-cores = 14 cores, 20 threads (logical/2 would say 10)
    auto hybrid = make_hw_phys(48 * GiB, 20, 14, true);
    CHECK(force_plan("cpu-mango", hybrid).threads == 14);
    CHECK(contains(summary_line(hybrid, force_plan("cpu-mango", hybrid)), "14 cores"));
    // i9-13900K style: 8P (SMT) + 16E = 24 cores, 32 threads
    CHECK(force_plan("cpu-mango", make_hw_phys(48 * GiB, 32, 24, true)).threads == 24);
    CHECK(force_plan("cpu-mango", make_hw_phys(48 * GiB, 24, 12, true)).threads == 12);
    CHECK(force_plan("cpu-mango", make_hw_phys(48 * GiB, 4, 4, false)).threads == 4);
    CHECK(force_plan("cpu-mango", make_hw_phys(48 * GiB, 2, 2, false)).threads == 4);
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

// pick_threads()'s batch-thread side effect, end to end through force_plan() and build_args()
static void test_threads_hybrid_batch() {
    // 6P(HT)+8E, P-core mask 0xfff: threads unchanged (14, reply threads use the P+E physical count),
    // threads_batch/cpu_mask_batch filled in because perf_cores (6) >= 4
    auto hybrid = make_hw_hybrid(48 * GiB, 20, 14, true, 6, "0xfff");
    auto p      = force_plan("cpu-mango", hybrid);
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
    auto p2    = force_plan("cpu-mango", two_p);
    CHECK(p2.threads == 10);
    CHECK(p2.threads_batch == 0);
    CHECK(p2.cpu_mask_batch.empty());
    CHECK(!has_token(build_args(p2, 8080, "D:/x"), "-tb"));

    // topology_unknown_keeps_today: defaults (perf_cores 0, mask "") - today's count, no batch mask
    auto unknown = make_hw(48 * GiB, 8, false, {});
    auto p3      = force_plan("cpu-mango", unknown);
    CHECK(p3.threads == 8);
    CHECK(p3.threads_batch == 0);
    CHECK(p3.cpu_mask_batch.empty());

    // perf_core_mask_empty_above_64_logical_cpus: perf_cores known (40, so threads_batch gets set) but
    // the mask stays empty - build_args must not emit a bare -tb without the -Cb that makes it safe
    auto over64 = make_hw_hybrid(48 * GiB, 70, 70, false, 40, "");
    auto p4     = force_plan("cpu-mango", over64);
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
    CHECK(mtp_companion_file(model_kind::ternberry).empty()); // built into the model file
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

static void test_all_models() {
    const auto models = all_models();
    CHECK(models.size() == aidev_plan::models().size());
    // none is never in the list
    CHECK(std::find(models.begin(), models.end(), model_kind::none) == models.end());
    for (model_kind m : { model_kind::mango, model_kind::cherry, model_kind::kiwi, model_kind::durian, model_kind::ternberry }) {
        CHECK(std::find(models.begin(), models.end(), m) != models.end());
    }
    // every fact of a model is its row of the one table
    for (size_t i = 0; i < models.size() && i < aidev_plan::models().size(); ++i) {
        const auto & row = aidev_plan::models()[i];
        CHECK(model_row_of(models[i]) == &row);
        CHECK(model_kind_of(row.id) == models[i]);
        CHECK(model_name(models[i]) == row.name);
        CHECK(hf_repo(models[i]) == row.hf_repo);
        CHECK(hf_model_file(models[i]) == row.hf_file);
        CHECK(mtp_companion_file(models[i]) == row.helper_file);
        CHECK(model_file_bytes(models[i]) == row.file_bytes);
    }
    CHECK(model_row_of(model_kind::none) == nullptr);
    CHECK(model_kind_of("banana") == model_kind::none && model_kind_of("") == model_kind::none);
    CHECK(model_kind_of("kiwi") == model_kind::kiwi && model_kind_of("ternberry") == model_kind::ternberry);
}

static void test_build_args_mtp_override() {
    // the non-low-RAM, path-resolved case: --mtp-override appears with exactly the resolved path
    auto p = force_mango();
    CHECK(!p.low_ram);
    p.mtp_override_path = "D:/x/aidevgen/mtphead-Qwen4-35B-A3B-Q5_K.gguf";
    auto args = build_args(p, 8080, "D:/x/aidevgen");
    CHECK(has_pair(args, "--mtp-override", "D:/x/aidevgen/mtphead-Qwen4-35B-A3B-Q5_K.gguf"));
    // still has the regular draft-mtp flags; --mtp-override is additive, not a replacement
    CHECK(has_pair(args, "--spec-type", "draft-mtp"));
}

static void test_build_args_cpu_mango() {
    const std::string bindir = "D:/x/aidevgen";
    auto p    = force_mango();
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
    // force_plan() never sets mtp_override_path itself (only the caller's own resolution step does)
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
    auto p    = force_plan("cpu-kiwi", make_hw(30 * GiB, 8, false, {}));
    auto args = build_args(p, 8083, "/opt/aidevgen");
    CHECK(has_pair(args, "-hf", "aidevgen/Kiwi-Qwen4-35B-A3B-1bit-GGUF"));
    CHECK(has_pair(args, "-dev", "none"));
    CHECK(has_pair(args, "-t", "8"));
    CHECK(has_pair(args, "--port", "8083"));
    CHECK(has_pair(args, "--spec-draft-vocab", "draft_vocab_65536.txt"));
    CHECK(has_pair(args, "--cache-ram", "2352")); // cache_ram_mib(kiwi, 30 GiB, false)
}

static void test_build_args_cuda_cherry() {
    auto p    = force_card("CUDA", 11 * GiB, 12 * GiB);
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
    auto p    = force_card("Vulkan", 11 * GiB, 12 * GiB, 32 * GiB, 16);
    auto args = build_args(p, 8080, "D:/x");
    CHECK(has_pair(args, "-dev", "Vulkan0"));
    CHECK(has_pair(args, "-t", "8"));
    CHECK(has_pair(args, "--moe-cache-mib", "6758"));
    // 32 GiB RAM is barely enough for Cherry's own eligibility; nothing is left over for the prompt cache
    CHECK(has_pair(args, "--cache-ram", "0"));
}

static void test_build_args_none_is_empty() {
    launch_plan p; // nothing chosen
    CHECK(p.model == model_kind::none);
    CHECK(build_args(p, 8080, "D:/x").empty());
}

static void test_build_args_quotes_paths() {
    const std::string bindir = "C:\\Users\\Jo O'Neil\\aidevgen (1)";
    auto args = build_args(force_mango(), 8080, bindir);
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
    auto cpu_args = build_args(force_mango(), 8080, "D:/x");
    auto gpu_args = build_args(force_card("CUDA", 11 * GiB, 12 * GiB), 8080, "D:/x");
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
    auto env = build_env(force_mango());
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
    CHECK(build_env(force_plan("cpu-kiwi", make_hw(30 * GiB, 8, false, {}))).size() == 10);
}

static void test_build_env_gpu_empty() {
    auto env = build_env(force_card("CUDA", 11 * GiB, 12 * GiB));
    CHECK(env.empty());
    CHECK(build_env(launch_plan()).empty()); // model none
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

    // --port N: that port, and no other one is even looked at
    std::vector<int> asked;
    CHECK(pick_port([&asked](int port) { asked.push_back(port); return true; }, 9123) == 9123);
    CHECK(pick_port([&asked](int port) { asked.push_back(port); return false; }, 9123) == -1);
    CHECK(asked == std::vector<int>({ 9123, 9123 }));

    CHECK(benchmark_median({ 30.0, 10.0, 20.0 }) == 20.0);
    CHECK(benchmark_median({ -1, 10.0, 20.0 }) == 15.0); // a failed run does not count
    CHECK(benchmark_median({ -1, -1 }) < 0);
    CHECK(benchmark_median({}) < 0);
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

    // the same as a number, for the "speed" event
    CHECK(reply_speed(eval_line("256", "20.88")) > 20.87 && reply_speed(eval_line("256", "20.88")) < 20.89);
    for (const auto & l : { eval_line("7", "4.67"), eval_line("256", "inf"), eval_line("256", "nan"), std::string("eval time tokens per second"), std::string() }) {
        CHECK(reply_speed(l) == 0);
    }
}

static void test_runtime_notice() {
    // the sentence is the one of the screens, with the chat length of the running setup
    const std::string request = "1.02.000.000 E srv    send_error: task id = 7, error: request (9001 tokens) exceeds the available context size (8192 tokens), try increasing it";
    CHECK(runtime_notice(request, 8192) == chat_full_text(8192));
    CHECK(runtime_notice(request, 65536) == chat_full_text(65536));
    CHECK(!runtime_notice(request, 8192).empty());
    CHECK(runtime_notice("1.02.000.000 E slot   send_error: input (9001 tokens) is larger than the max context size (8192 tokens). skipping", 8192) ==
          chat_full_text(8192));
    // an offline start with a cached model logs this and then works: no notice
    CHECK(runtime_notice("0.00.500.000 E get_repo_commit: error: HTTPLIB failed: Could not establish connection", 8192).empty());
    CHECK(runtime_notice("1.0.0.0 E srv    load_model: failed to load model", 8192).empty());
    CHECK(runtime_notice("", 8192).empty());
}

static std::string release_line(const std::string & slot, const std::string & n_tokens) {
    return "1.02.000.000 I slot      release: id " + slot + " | task 26 | stop processing: n_tokens = " + n_tokens + ", truncated = 0";
}

static void test_chat_tokens_in_line() {
    int slot = -1;
    CHECK(chat_tokens_in_line(release_line(" 0", "108"), &slot) == 108);
    CHECK(slot == 0);
    CHECK(chat_tokens_in_line(release_line(" 3", "7100"), &slot) == 7100);
    CHECK(slot == 3);
    CHECK(chat_tokens_in_line(release_line("12", "0"), &slot) == 0);
    CHECK(slot == 12);
    CHECK(chat_tokens_in_line(release_line(" 1", "1048575")) == 1048575); // the slot is only given when asked for
    CHECK(chat_tokens_in_line("slot      release: id  0 | task 26 | stop processing: n_tokens = 108") == 108);
    CHECK(chat_tokens_in_line("stop processing: n_tokens = 55, truncated = 1", &slot) == 55);
    CHECK(slot == 0); // no number to read: one chat is the usual case

    // a reply that the server ended because the chat had no room left
    bool cut = true;
    CHECK(chat_tokens_in_line(release_line(" 0", "108"), &slot, &cut) == 108);
    CHECK(!cut);
    CHECK(chat_tokens_in_line("1.02.000.000 I slot      release: id  2 | task 26 | stop processing: n_tokens = 8191, truncated = 1", &slot, &cut) == 8191);
    CHECK(cut);
    CHECK(slot == 2);
    cut = true;
    CHECK(chat_tokens_in_line("slot      release: id  0 | task 26 | stop processing: n_tokens = 108", &slot, &cut) == 108);
    CHECK(!cut); // nothing said about it
    cut = true;
    CHECK(chat_tokens_in_line("truncated = 1 | print_timing: 32 tokens", &slot, &cut) == -1);

    // the other lines with a token count, and broken ones
    CHECK(chat_tokens_in_line("0.30.828.465 I slot prompt processing, n_tokens = 30, progress = 1.00, t = 1.36 s / 22.05 tokens per second") == -1);
    CHECK(chat_tokens_in_line("0.36.087.237 I slot print_timing: id  0 | task 0 |       total time =    1574.66 ms /    32 tokens") == -1);
    CHECK(chat_tokens_in_line("stop processing: n_tokens = ") == -1);
    CHECK(chat_tokens_in_line("stop processing: n_tokens = -5, truncated = 0") == -1);
    CHECK(chat_tokens_in_line("stop processing: n_tokens = 12x") == -1);
    CHECK(chat_tokens_in_line("stop processing: n_tokens = 99999999999999999999, truncated = 0") == -1);
    CHECK(chat_tokens_in_line("") == -1);
}

static void test_chat_fill_watch() {
    chat_fill_watch w;
    CHECK(!w.nearly_full(0, 108, 8192));
    CHECK(!w.nearly_full(0, 6963, 8192)); // 84.997%
    CHECK(w.nearly_full(0, 6964, 8192));  // 85.01%
    CHECK(!w.nearly_full(0, 7100, 8192)); // said already
    CHECK(!w.nearly_full(0, 8191, 8192));
    CHECK(w.nearly_full(1, 8000, 8192));  // another chat
    CHECK(!w.nearly_full(0, 200, 8192));  // a new chat took the slot ...
    CHECK(w.nearly_full(0, 7100, 8192));  // ... and became long too
    CHECK(!w.nearly_full(1, 8100, 8192));

    chat_fill_watch exact;
    CHECK(exact.nearly_full(0, 85, 100)); // 85% itself counts
    chat_fill_watch longest;
    CHECK(!longest.nearly_full(0, 8000, 1048576));
    CHECK(longest.nearly_full(0, 1000000, 1048576)); // no overflow at the largest chat
    CHECK(!longest.nearly_full(1, 100, 0));
}

// the numbers are a promise to apps: a change here is a change of the promise
static void test_exit_codes() {
    CHECK((int) launcher_exit::fine == 0);
    CHECK((int) launcher_exit::other == 1);
    CHECK((int) launcher_exit::bad_option == 2);
    CHECK((int) launcher_exit::cannot_run == 3);
    CHECK((int) launcher_exit::download_failed == 4);
    CHECK((int) launcher_exit::did_not_start == 5);
    CHECK((int) launcher_exit::port_taken == 6);

    CHECK(std::string(error_code_name(launcher_exit::fine)).empty());
    CHECK(std::string(error_code_name(launcher_exit::other)) == "other");
    CHECK(std::string(error_code_name(launcher_exit::bad_option)) == "bad_option");
    CHECK(std::string(error_code_name(launcher_exit::cannot_run)) == "cannot_run");
    CHECK(std::string(error_code_name(launcher_exit::download_failed)) == "download_failed");
    CHECK(std::string(error_code_name(launcher_exit::did_not_start)) == "did_not_start");
    CHECK(std::string(error_code_name(launcher_exit::port_taken)) == "port_taken");

    const std::string oom      = "1.0.0.0 E ggml_backend_cuda_buffer_type_alloc_buffer: allocating 7000 MiB on device 0: cudaMalloc failed: out of memory";
    const std::string download = "1.0.0.0 E srv  server_run_i: failed to download model: download failed after 3 attempts";
    const std::string full     = "1.0.0.0 E common_pull_file: error writing to file: x";
    const std::string bind     = "1.0.0.0 E srv          init: couldn't bind HTTP server socket, hostname: 127.0.0.1, port: 8080";
    // before the chat was up
    CHECK(exit_of_engine(1, { oom }, false, false) == launcher_exit::did_not_start);
    CHECK(exit_of_engine(3, {}, false, false) == launcher_exit::did_not_start);
    CHECK(exit_of_engine(0xC0000135ll, {}, false, false) == launcher_exit::did_not_start);
    CHECK(exit_of_engine(0, {}, false, false) == launcher_exit::did_not_start); // it ended, but there never was a chat
    CHECK(exit_of_engine(1, { download }, false, false) == launcher_exit::download_failed);
    CHECK(exit_of_engine(1, { full, download }, false, false) == launcher_exit::cannot_run); // no room on the drive
    CHECK(exit_of_engine(1, { bind }, false, true) == launcher_exit::port_taken);
    CHECK(exit_of_engine(1, { bind }, false, false) == launcher_exit::did_not_start); // 6 is only for --port
    // after it was up
    CHECK(exit_of_engine(0, {}, true, false) == launcher_exit::fine);
    CHECK(exit_of_engine(1, {}, true, false) == launcher_exit::other);
    CHECK(exit_of_engine(1, { download }, true, true) == launcher_exit::other);
}

// the lines of a run that the launcher keeps to explain a stop: its own filter, as run_server() applies it
static std::vector<std::string> kept_error_lines(const std::vector<std::string> & lines) {
    std::vector<std::string> kept;
    for (const auto & l : lines) {
        if (classify_line(l) == line_class::error) {
            kept.push_back(l);
        }
    }
    return kept;
}

// a first start with no model on the drive that cannot reach it: the engine says so only as a warning, then fails to
// load a model with an empty name. that is a failed download (4), and no lower setup can help
static void test_download_never_started() {
    // as the engine printed them on a PC without a network (Windows and Linux) and on a Linux without certificates
    const char * fetch_errors[] = {
        "0.00.021.252 E get_repo_commit: error: HTTPLIB failed: Could not establish connection",
        "0.00.021.252 E get_repo_commit: error: HTTPLIB failed: SSL server verification failed",
        "0.00.021.252 E get_repo_commit: error: GET failed (503): Service Unavailable",
    };
    for (const char * fetch : fetch_errors) {
        const std::vector<std::string> run = {
            fetch,
            "0.00.021.270 W get_repo_files: failed to resolve commit for aidevgen/Ternberry-Qwen4-35B-A3B-Ternary-GGUF",
            "0.00.025.912 E common_fit_params: encountered an error while trying to fit params to free device memory: failed to load model",
            "0.00.025.917 E cmn  common_init_: failed to load model ''",
            "0.00.025.919 E srv    load_model: failed to load model, ''",
            "0.00.025.950 E srv  llama_server: exiting due to model loading error",
        };
        const std::vector<std::string> errors = kept_error_lines(run);
        const launcher_exit end = exit_of_engine(1, errors, false, false);
        CHECK(end == launcher_exit::download_failed);
        CHECK((int) end == 4);
        CHECK(std::string(error_code_name(end)) == "download_failed");
        CHECK(exit_of_engine(1, errors, false, true) == launcher_exit::download_failed); // with --port too
        CHECK(!should_retry_on_cpu(1, errors));
        CHECK(exit_message(1, errors, true) == "The AI model couldn't be downloaded. Check that this PC is connected to the "
                                               "internet, then close this window and open aidevgen again.");
    }

    // either of the two lines with the empty name is enough: the kept lines are only the last ones of a run
    CHECK(exit_of_engine(1, { "0.00.025.917 E cmn  common_init_: failed to load model ''" }, false, false) ==
          launcher_exit::download_failed);
    CHECK(exit_of_engine(1, { "0.00.025.919 E srv    load_model: failed to load model, ''" }, false, false) ==
          launcher_exit::download_failed);

    // a full drive still wins: it is what to fix
    CHECK(exit_of_engine(1, { "1.0.0.0 E get_repo_commit: error: filesystem error: No space left on device",
                              "1.0.0.0 E srv    load_model: failed to load model, ''" }, false, false) ==
          launcher_exit::cannot_run);

    // a model folder that cannot be written (another user's, a read-only or absent drive), on a first start with a
    // working connection: the engine cannot note the version it found, so it gets no file either. that is the drive
    const std::vector<std::string> locked = kept_error_lines({
        "0.00.300.000 E get_repo_commit: error: failed to write file: /home/jo/.cache/huggingface/hub/x/refs/main",
        "0.00.300.100 W get_repo_files: failed to resolve commit for aidevgen/Kiwi-Qwen4-35B-A3B-1bit-GGUF",
        "0.00.310.000 E cmn  common_init_: failed to load model ''",
        "0.00.310.100 E srv    load_model: failed to load model, ''",
    });
    model_drive home;
    home.home = true;
    CHECK(exit_of_engine(1, locked, false, false) == launcher_exit::cannot_run);
    CHECK((int) exit_of_engine(1, locked, false, false) == 3);
    CHECK(std::string(error_code_name(exit_of_engine(1, locked, false, false))) == "cannot_run");
    CHECK(!should_retry_on_cpu(1, locked));
    CHECK(exit_message(1, locked, true, home) == disk_full_message(home));

    // with the model on a drive that cannot be written the same line is harmless: what stopped the load decides
    const std::vector<std::string> locked_there = kept_error_lines({
        "0.00.300.000 E get_repo_commit: error: failed to write file: /mnt/models/x/refs/main",
        "0.00.900.000 E ggml_backend_cuda_buffer_type_alloc_buffer: allocating 7000 MiB on device 0: cudaMalloc failed: out of memory",
        "0.00.900.100 E srv    load_model: failed to load model, '/mnt/models/x/m-00001-of-00002.gguf'",
    });
    CHECK(exit_of_engine(1, locked_there, false, false) == launcher_exit::did_not_start);
    CHECK(should_retry_on_cpu(1, locked_there));
    CHECK(contains(exit_message(1, locked_there, true, home), "memory"));

    // the connection lost after some bytes: the engine's own download lines, as before
    const std::vector<std::string> half = kept_error_lines({
        "0.00.900.000 E common_pull_file: download failed: Failed to read connection (status: -1)",
        "0.00.900.100 W common_download_file_single_online: retrying after 2 seconds...",
        "0.02.900.000 E common_download_file_single_online: download failed after 3 attempts",
        "0.02.900.100 E srv  server_run_i: failed to download model: Download 'http://x/m.gguf' failed with status code: -1",
    });
    CHECK(exit_of_engine(1, half, false, false) == launcher_exit::download_failed);
    CHECK(!should_retry_on_cpu(1, half));

    // a model that is there and does not load has its file's name in the line: still "did_not_start", with the lower
    // setup tried, also when the look for a newer file failed first (an offline start with the model on the drive)
    for (const char * path : { "C:\\Users\\Jo\\.cache\\huggingface\\hub\\m-00001-of-00002.gguf",
                               "/home/o'neil/.cache/huggingface/hub/m-00001-of-00002.gguf" }) {
        const std::vector<std::string> there = kept_error_lines({
            "0.00.021.252 E get_repo_commit: error: HTTPLIB failed: Could not establish connection",
            "0.00.900.000 E cmn  common_init_: failed to load model '" + std::string(path) + "'",
            "0.00.900.100 E srv    load_model: failed to load model, '" + std::string(path) + "'",
        });
        CHECK(exit_of_engine(1, there, false, false) == launcher_exit::did_not_start);
        CHECK(should_retry_on_cpu(1, there));
        CHECK(!contains(exit_message(1, there, true), "internet"));
    }
}

// v1.2.5: the engine ends by itself when the PC has no RAM left for a chat that grew (exit code 12 and one line on
// stderr). a person is told in one sentence what to type next, an app gets the error it knows ("other", exit code 1)
static void test_chat_memory_stop() {
    CHECK(CHAT_MEMORY_STOP_CODE == 12);
    CHECK(std::string(CHAT_MEMORY_STOP_LINE) == "aidev: out of memory: the chat memory could not grow");
    CHECK(is_chat_memory_stop_line("aidev: out of memory: the chat memory could not grow"));
    CHECK(is_chat_memory_stop_line("0.12.000.000 E aidev: out of memory: the chat memory could not grow\r"));
    CHECK(!is_chat_memory_stop_line("ggml: out of memory"));
    CHECK(!is_chat_memory_stop_line(""));

    aidev_plan::setup s;
    s.model     = "kiwi";
    s.profile   = "balanced";
    s.context   = 65536;
    s.chat_bits = 16;
    const std::string start = "The PC ran out of memory in the middle of the chat, so the AI engine stopped; ";
    const std::string both  = start + "open aidevgen again with --context 32k for a shorter chat, or with --chat-bits 4 "
                                      "for a smaller chat memory.";
    CHECK(chat_memory_stop_text(12, true, s, false) == both);
    CHECK(chat_memory_stop_text(12, false, s, false) == both); // the line got lost: the code says it
    CHECK(chat_memory_stop_text(1, true, s, false) == both);   // the line says it
    CHECK(chat_memory_stop_text(0xC0000005ll, true, s, false) == both);
    // any other end of the engine is not this one
    CHECK(chat_memory_stop_text(0, false, s, false).empty());
    CHECK(chat_memory_stop_text(0, true, s, false).empty()); // it ended as asked
    CHECK(chat_memory_stop_text(1, false, s, false).empty());
    CHECK(chat_memory_stop_text(3, false, s, false).empty());
    CHECK(chat_memory_stop_text(139, false, s, false).empty());

    s.chat_bits = 8;
    CHECK(chat_memory_stop_text(12, true, s, false) == both);
    s.chat_bits = 4; // nothing smaller to offer
    CHECK(chat_memory_stop_text(12, true, s, false) == start + "open aidevgen again with --context 32k for a shorter chat.");

    // half the chat, never below the shortest, in whole "k"
    const std::pair<int, const char *> halves[] = { { 1048576, "512k" }, { 8192, "4k" }, { 10000, "4k" }, { 4096, "2k" }, { 3000, "2k" } };
    for (const auto & h : halves) {
        s.context = h.first;
        CHECK(contains(chat_memory_stop_text(12, true, s, false), std::string("--context ") + h.second + " "));
    }
    s.context = 2048; // the shortest chat there is
    CHECK(chat_memory_stop_text(12, true, s, false) == start + "close other programs, then open aidevgen again.");
    s.chat_bits = 16;
    CHECK(chat_memory_stop_text(12, true, s, false) == start + "open aidevgen again with --chat-bits 4 for a smaller chat memory.");

    // a --force start takes neither option
    s.context = 8192;
    CHECK(chat_memory_stop_text(12, true, s, true) == start + "close other programs, then open aidevgen again.");

    // a card that is not NVIDIA: 4 bit is not used there, so it is not suggested
    s.where   = aidev_plan::place::hybrid;
    s.backend = "Vulkan";
    s.context = 65536;
    CHECK(chat_memory_stop_text(12, true, s, false) == start + "open aidevgen again with --context 32k for a shorter chat.");
    s.context = 2048;
    CHECK(chat_memory_stop_text(12, true, s, false) == start + "close other programs, then open aidevgen again.");
    s.backend = "CUDA"; // an NVIDIA card: it is
    CHECK(chat_memory_stop_text(12, true, s, false) == start + "open aidevgen again with --chat-bits 4 for a smaller chat memory.");

    // what it says to type is taken
    const cli_request r = parse_cli({ "--context", "32k", "--chat-bits", "4" });
    CHECK(!r.bad && r.choice.context == 32768 && r.choice.chat_bits == 4);

    for (const std::string & text : { both, start + "close other programs, then open aidevgen again." }) {
        CHECK(!contains(text, "\n") && !contains(text, ":\\"));
        for (unsigned char c : text) {
            CHECK(c >= 0x20 && c <= 0x7E);
        }
    }
    // for an app: the error it knows, then the last line with exit code 1
    CHECK(json_error(error_code_name(launcher_exit::other), both) ==
          "{\"event\":\"error\",\"code\":\"other\",\"message\":\"" + both + "\"}");
    CHECK(json_stopped((int) launcher_exit::other) == "{\"event\":\"stopped\",\"exit_code\":1}");
}

// v1.2.6: Linux. the system ends the engine with signal 9 when the memory runs out, and the engine cannot print its
// line. the same exit code and error code as on Windows, one new sentence
static void test_system_memory_stop() {
    // signal 9 that aidevgen did not send. with the switch off nothing is taken for it: as before this addition
    CHECK(engine_ended_for_memory(9, false) == V126_SYSTEM_MEMORY_STOP);
    // aidevgen's own stop, Ctrl+C or a stop of aidevgen
    CHECK(!engine_ended_for_memory(9, true));
    // it ended by itself (0, which is also what Windows always gives), or another signal
    for (const int sig : { 0, 1, 2, 6, 11, 15, 137 }) {
        CHECK(!engine_ended_for_memory(sig, false));
        CHECK(!engine_ended_for_memory(sig, true));
    }

    const std::string text = "The system ended the engine because this PC ran out of memory. Start again with a shorter "
                             "--context or fewer --chats. Run aidevgen --dothemath to see what fits.";
    CHECK(system_memory_stop_text() == text);
    for (unsigned char c : text) {
        CHECK(c >= 0x20 && c <= 0x7E);
    }
    // what it says to type is taken
    const cli_request r = parse_cli({ "--context", "32k", "--chats", "1" });
    CHECK(!r.bad && r.choice.context == 32768 && r.choice.chats == 1);
    CHECK(!parse_cli({ "--dothemath" }).bad);

    // the wait call gives 128 + 9 for it. as on Windows: 1 "other" once the chat was up, 5 "did_not_start" before
    CHECK(exit_of_engine(137, {}, true, false) == launcher_exit::other);
    CHECK(exit_of_engine(137, {}, false, false) == launcher_exit::did_not_start);
    CHECK(exit_of_engine(137, {}, false, true) == launcher_exit::did_not_start);
    CHECK(exit_of_engine(CHAT_MEMORY_STOP_CODE, {}, false, false) == launcher_exit::did_not_start);
    CHECK(json_error(error_code_name(launcher_exit::other), text) ==
          "{\"event\":\"error\",\"code\":\"other\",\"message\":\"" + text + "\"}");
    // before the chat was up a lower setup is tried first, as before this addition
    CHECK(should_retry_on_cpu(137, {}));
}

static void test_app_messages() {
    CHECK(port_taken_message(8090) == "Port 8090 is in use by another program, so aidevgen did not start. "
                                      "Close that program or give another number with --port.");
    const std::string pages = "\nThe help pages are: model, where, profile, context, chats, threads, benchmark, dothemath, json.\n";
    CHECK(no_help_page_text("model") == "aidevgen has no help page for that. Did you mean --help model?" + pages);
    CHECK(no_help_page_text("") == "aidevgen has no help page for that." + pages);
}

//
// --json: the exact lines, because apps read them
//

static void test_json_values() {
    CHECK(json_string("") == "\"\"");
    CHECK(json_string("NVIDIA GeForce RTX 3060") == "\"NVIDIA GeForce RTX 3060\"");
    CHECK(json_string("a \"b\" \\ c") == "\"a \\\"b\\\" \\\\ c\"");
    CHECK(json_string("1\n2\r3\t4") == "\"1\\n2\\r3\\t4\"");
    CHECK(json_string(std::string("\x01\x1b\x7f\0", 4)) == "\"\\u0001\\u001b\\u007f\\u0000\"");
    CHECK(json_string("caf\xC3\xA9") == "\"caf\\u00e9\"");               // 2 bytes
    CHECK(json_string("\xE2\x82\xAC 5") == "\"\\u20ac 5\"");             // 3 bytes
    CHECK(json_string("\xF0\x9F\x98\x80") == "\"\\ud83d\\ude00\"");      // 4 bytes: a pair
    CHECK(json_string("a\xE9" "b") == "\"a\\ufffdb\"");                  // Latin-1, no UTF-8
    CHECK(json_string("a\xE2\x82") == "\"a\\ufffd\\ufffd\"");            // cut off
    CHECK(json_string("\xC0\xAF") == "\"\\ufffd\\ufffd\"");              // a long way to write "/"
    CHECK(json_string("\xED\xA0\x80") == "\"\\ufffd\\ufffd\\ufffd\"");   // half a pair
    CHECK(json_string("\xF5\x80\x80\x80") == "\"\\ufffd\\ufffd\\ufffd\\ufffd\"");

    CHECK(json_number(31.25) == "31.2" || json_number(31.25) == "31.3");
    CHECK(json_number(12) == "12.0");
    CHECK(json_number(0) == "0.0");
    CHECK(json_number(-1) == "0.0");
    CHECK(json_number(std::strtod("inf", nullptr)) == "0.0");
    CHECK(json_number(std::strtod("nan", nullptr)) == "0.0");
}

static aidev_plan::pc_facts json_test_pc() {
    aidev_plan::pc_facts pc;
    pc.ram_total   = 64 * GiB - 80 * MiB; // as a 64 GB PC reports it
    pc.cores       = 12;
    pc.model_drive = aidev_plan::drive_kind::ssd;
    aidev_plan::card_fact card;
    card.backend     = "CUDA";
    card.dev_name    = "CUDA0";
    card.description = "NVIDIA GeForce RTX 3060";
    card.mem_total   = 12287 * MiB;
    card.mem_free    = 11162 * MiB;
    pc.cards         = { card };
    return pc;
}

static aidev_plan::setup json_test_setup() {
    aidev_plan::setup s;
    s.model       = "kiwi";
    s.where       = aidev_plan::place::cpu;
    s.profile     = "balanced";
    s.est_tok_s   = 31.32;
    s.to_download = 0;
    return s;
}

static const std::string JSON_PC =
    "{\"ram_gb\":64,\"cores\":12,\"drive\":\"ssd\",\"cards\":[{\"name\":\"NVIDIA GeForce RTX 3060\",\"memory_gb\":12.0,"
    "\"free_gb\":10.9,\"backend\":\"CUDA\",\"usable\":true}]}";

// the command is that of launcher-options.cpp, which has its own test
static std::string json_kiwi(const aidev_plan::setup & s) {
    return "\"model\":\"kiwi\",\"where\":\"cpu\",\"profile\":\"balanced\",\"context\":8192,\"chats\":1,\"quality\":\"good\","
           "\"answer\":\"full_speed\",\"speed_estimate\":31.3,\"downloaded\":true,\"command\":\"" + setup_command(s) + "\"";
}

// v1.2.5: what follows at the end of SETUP, for a setup the plan said nothing new about
static const std::string JSON_ADDED =
    ",\"chat_bits\":16,\"longest_chat\":0,\"speed_estimate_full_chat\":0.0,\"reading_speed_estimate\":0.0,\"gave_up\":[],"
    "\"may_not_start\":false,\"low_page_file\":false,\"speed_source\":\"estimate\"";

static void test_json_pc_and_setup() {
    aidev_plan::pc_facts pc = json_test_pc();
    CHECK(json_pc(pc) == JSON_PC);

    // a second card that this build cannot use, with no name and no free memory known
    aidev_plan::card_fact old;
    old.backend   = "Vulkan";
    old.dev_name  = "Vulkan1";
    old.mem_total = 4 * GiB;
    old.usable    = false;
    pc.cards.push_back(old);
    CHECK(contains(json_pc(pc), "\"usable\":true},{\"name\":\"Vulkan1\",\"memory_gb\":4.0,\"free_gb\":0.0,\"backend\":\"Vulkan\",\"usable\":false}]}"));

    pc.cards.clear();
    const std::pair<aidev_plan::drive_kind, const char *> drives[] = {
        { aidev_plan::drive_kind::ssd, "ssd" }, { aidev_plan::drive_kind::hdd, "hdd" },
        { aidev_plan::drive_kind::removable, "removable" }, { aidev_plan::drive_kind::unknown, "unknown" },
    };
    for (const auto & d : drives) {
        pc.model_drive = d.first;
        CHECK(json_pc(pc) == std::string("{\"ram_gb\":64,\"cores\":12,\"drive\":\"") + d.second + "\",\"cards\":[]}");
    }

    aidev_plan::setup s = json_test_setup();
    CHECK(json_setup(s) == "{" + json_kiwi(s) + JSON_ADDED + "}");
    const std::pair<aidev_plan::answer, const char *> answers[] = {
        { aidev_plan::answer::full_speed, "full_speed" }, { aidev_plan::answer::slower, "slower" },
        { aidev_plan::answer::very_slow, "very_slow" }, { aidev_plan::answer::cannot_run, "cannot_run" },
    };
    for (const auto & a : answers) {
        s.ans = a.first;
        CHECK(contains(json_setup(s), std::string("\"answer\":\"") + a.second + "\","));
    }
    s.where       = aidev_plan::place::hybrid;
    s.context     = 65536;
    s.chats       = 2;
    s.est_tok_s   = 0;  // no estimate
    s.to_download = 21155090688;
    CHECK(contains(json_setup(s), "\"where\":\"hybrid\",\"profile\":\"balanced\",\"context\":65536,\"chats\":2,"));
    CHECK(contains(json_setup(s), "\"speed_estimate\":0.0,\"downloaded\":false,"));
    s.to_download = -1; // the download folder could not be checked
    CHECK(contains(json_setup(s), "\"downloaded\":false,"));
    s.where = aidev_plan::place::gpu;
    CHECK(contains(json_setup(s), "\"where\":\"gpu\","));

    CHECK(json_force_setup(json_test_setup(), "cpu-kiwi") ==
          "{\"model\":\"kiwi\",\"where\":\"cpu\",\"profile\":\"balanced\",\"context\":8192,\"chats\":1,\"command\":\"aidevgen --force cpu-kiwi\"}");
}

static void test_json_events() {
    const aidev_plan::pc_facts pc = json_test_pc();
    const aidev_plan::setup    s  = json_test_setup();
    const std::string          kiwi = json_kiwi(s);

    std::vector<std::string> events;
    const auto same = [&events](const std::string & event, const std::string & expected) {
        events.push_back(event);
        return event == expected;
    };
    CHECK(same(json_plan(pc, s), "{\"event\":\"plan\",\"pc\":" + JSON_PC + ",\"setup\":{" + kiwi + JSON_ADDED + "}}"));
    CHECK(same(json_download("kiwi", 21155090688), "{\"event\":\"download\",\"model\":\"kiwi\",\"bytes_left\":21155090688}"));
    CHECK(same(json_starting("kiwi", 8080), "{\"event\":\"starting\",\"model\":\"kiwi\",\"port\":8080}"));
    CHECK(same(json_retry(s), "{\"event\":\"retry\",\"reason\":\"did_not_start\",\"setup\":{" + kiwi + JSON_ADDED + "}}"));
    CHECK(same(json_ready(s, 8080), "{\"event\":\"ready\",\"url\":\"http://127.0.0.1:8080\",\"api\":\"http://127.0.0.1:8080/v1\",\"model\":\"kiwi\","
                                    "\"where\":\"cpu\",\"profile\":\"balanced\",\"context\":8192,\"chats\":1,\"chat_bits\":16,"
                                    "\"chat_store\":\"\",\"chat_store_limit_gb\":0.0}"));
    CHECK(same(json_speed(31.2), "{\"event\":\"speed\",\"tokens_per_second\":31.2}"));
    CHECK(same(json_chat_nearly_full(7100, 8192), "{\"event\":\"warning\",\"code\":\"chat_nearly_full\",\"used\":7100,\"limit\":8192}"));
    CHECK(same(json_error("chat_full", "This chat is full."), "{\"event\":\"error\",\"code\":\"chat_full\",\"message\":\"This chat is full.\"}"));
    CHECK(same(json_benchmark(35.21, json_setup(s)), "{\"event\":\"benchmark\",\"tokens_per_second\":35.2,\"setup\":{" + kiwi + JSON_ADDED + "}}"));
    CHECK(same(json_stopped(0), "{\"event\":\"stopped\",\"exit_code\":0}"));
    CHECK(same(json_stopped(6), "{\"event\":\"stopped\",\"exit_code\":6}"));

    // --dothemath: the rows of the table people see, numbered from 1 as there (order = row -> setup of the plan)
    aidev_plan::plan_result plan;
    CHECK(same(json_choices(pc, plan, {}), "{\"event\":\"choices\",\"pc\":" + JSON_PC + ",\"setups\":[]}"));
    plan.setups      = { s, s };
    plan.recommended = 1;
    CHECK(same(json_choices(pc, plan, { 0, 1 }), "{\"event\":\"choices\",\"pc\":" + JSON_PC + ",\"setups\":[{" + kiwi + ",\"n\":1,\"recommended\":false" + JSON_ADDED + "},{" +
                                                 kiwi + ",\"n\":2,\"recommended\":true" + JSON_ADDED + "}]}"));
    // the table puts the recommended setup first and leaves a row out: the numbers follow the table, not the plan
    CHECK(same(json_choices(pc, plan, { 1 }), "{\"event\":\"choices\",\"pc\":" + JSON_PC + ",\"setups\":[{" + kiwi + ",\"n\":1,\"recommended\":true" + JSON_ADDED + "}]}"));
    CHECK(same(json_choices(pc, plan, { 1, 0, 7, -1 }), "{\"event\":\"choices\",\"pc\":" + JSON_PC + ",\"setups\":[{" + kiwi + ",\"n\":1,\"recommended\":true" + JSON_ADDED + "},{" +
                                                        kiwi + ",\"n\":2,\"recommended\":false" + JSON_ADDED + "}]}"));

    // a sentence of several lines is one line for an app
    CHECK(same(json_error("cannot_run", "Mango cannot run:\n   no room  on the drive.\n"),
               "{\"event\":\"error\",\"code\":\"cannot_run\",\"message\":\"Mango cannot run: no room on the drive.\"}"));

    // one line each, plain ASCII
    for (const auto & e : events) {
        CHECK(std::all_of(e.begin(), e.end(), [](unsigned char c) { return c >= 0x20 && c < 0x7F; }));
        CHECK(e.front() == '{' && e.back() == '}');
    }
}

// v1.2.5: a low page file (setup::low_page_file) is one line on the screen and nothing else for an app, which reads
// the setup's field. no event and no code is new: "chat_nearly_full" stays the only warning there is
static void test_low_page_file() {
    aidev_plan::setup s = json_test_setup();
    CHECK(low_page_file_text(s).empty());
    s.low_page_file = true;
    CHECK(low_page_file_text(s) == "Warning: Windows may refuse the memory this needs, because its page file is small.");

    const aidev_plan::pc_facts pc = json_test_pc();
    aidev_plan::plan_result    plan;
    plan.setups      = { s };
    plan.recommended = 0;
    const std::string events[] = {
        json_plan(pc, s), json_download("kiwi", 1), json_starting("kiwi", 8080), json_retry(s), json_ready(s, 8080),
        json_speed(1), json_benchmark(1, json_setup(s)), json_choices(pc, plan, { 0 }), json_stopped(0),
    };
    for (const auto & e : events) {
        CHECK(!contains(e, "\"warning\""));
    }
    CHECK(contains(json_chat_nearly_full(1, 2), "{\"event\":\"warning\",\"code\":\"chat_nearly_full\","));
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

    // the helper file alone is not "the AI model": its address starts with "mtphead-"
    bool helper = true;
    CHECK(parse_download_progress(ev, done, total, &helper) && !helper);
    const std::string one =
        "data: {\"model\":\"aidevgen/Kiwi-Qwen4-35B-A3B-1bit-GGUF\",\"event\":\"download_progress\",\"data\":{\"progress\":{"
        "\"https://huggingface.co/a/b/resolve/main/mtphead-x_Q4_K.gguf\":{\"done\":240000000,\"total\":480000000}}}}";
    CHECK(parse_download_progress(one, done, total, &helper) && helper && done == 240000000ull && total == 480000000ull);
    const std::string mixed =
        "data: {\"model\":\"m\",\"event\":\"download_progress\",\"data\":{\"progress\":{"
        "\"https://huggingface.co/a/b/resolve/main/mtphead-x_Q4_K.gguf\":{\"done\":480000000,\"total\":480000000},"
        "\"https://huggingface.co/a/b/resolve/main/m-00001-of-00002.gguf\":{\"done\":1,\"total\":10737418240}}}}";
    CHECK(parse_download_progress(mixed, done, total, &helper) && !helper);
    CHECK(download_text(240000000ull, 480000000ull, true) == "Downloading a small helper file: 240 of 480 MB (50%)");
    startup_notices fetching;
    CHECK(fetching.progress(240000000ull, 480000000ull, true) == download_text(240000000ull, 480000000ull, true));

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
    const auto p = force_plan("cuda-cherry", make_hw(64 * GiB, 24, true, gpus));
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
    // with the 24 GB iGPU left out, the Vulkan plan takes the 8 GB 4060, not the larger shared memory
    const auto laptop = force_plan("vulkan-cherry", make_hw(32 * GiB, 16, true, mixed_gpus));
    CHECK(laptop.model == model_kind::cherry && laptop.device == "Vulkan0");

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
    auto s  = summary_line(hw, force_plan("cuda-cherry", hw));
    CHECK(contains(s, "Found: "));
    CHECK(contains(s, "RTX 3060 12 GB"));
    CHECK(contains(s, "64 GB RAM"));
    CHECK(contains(s, "12 cores"));
    CHECK(contains(s, "Cherry on CUDA"));

    auto hw_cpu = make_hw(48 * GiB, 16, false, {});
    auto s_cpu  = summary_line(hw_cpu, force_plan("cpu-mango", hw_cpu));
    CHECK(contains(s_cpu, "48 GB RAM"));
    CHECK(contains(s_cpu, "16 cores"));
    CHECK(contains(s_cpu, "Mango on CPU"));

    // no model chosen: only what was found
    auto s_none = summary_line(make_hw(8 * GiB, 8, true, {}), launch_plan());
    CHECK(contains(s_none, "8 GB RAM"));
    CHECK(!contains(s_none, " on "));

    // the card in use is found by its name for every model, not only for Cherry
    auto two = make_hw(64 * GiB, 24, true, { make_gpu("CUDA", "CUDA0", 22 * GiB, 24 * GiB), make_gpu("CUDA", "CUDA1", 11 * GiB, 12 * GiB) });
    launch_plan kiwi;
    kiwi.model   = model_kind::kiwi;
    kiwi.backend = "CUDA";
    kiwi.device  = "CUDA1";
    CHECK(contains(summary_line(two, kiwi), "RTX 3060 12 GB") && contains(summary_line(two, kiwi), "Kiwi on CUDA"));
}

static void test_force_override() {
    // --force runs the named plan whatever the RAM is
    auto hw = make_hw(12 * GiB, 24, true, {
        make_gpu("CUDA",   "CUDA0",   11 * GiB, 12 * GiB),
        make_gpu("Vulkan", "Vulkan0", 10 * GiB, 12 * GiB),
    });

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

static void test_cache_ram_mib() {
    CHECK(model_file_bytes(model_kind::none) == 0);

    // cache_ram_rule: sized from free RAM, floor((ram - model_file_bytes - 8 GiB) / MiB), below 1024 -> 0,
    // above 8192 -> 8192 (so a big-RAM PC keeps today's behaviour: the engine's own 8 GiB default)
    CHECK(cache_ram_mib(model_kind::mango, 64 * GiB, false) == 8192);
    CHECK(cache_ram_mib(model_kind::mango, 40 * GiB, false) == 0);
    CHECK(cache_ram_mib(model_kind::kiwi,  26 * GiB, false) == 0);
    CHECK(cache_ram_mib(model_kind::kiwi,  32 * GiB, false) == 4400);
    CHECK(cache_ram_mib(model_kind::cherry, 24 * GiB, false) == 0);
    CHECK(cache_ram_mib(model_kind::cherry, 64 * GiB, false) == 8192);

    // any plan in low-RAM mode: always 0, whatever the model or the RAM
    CHECK(cache_ram_mib(model_kind::kiwi,   64 * GiB, true) == 0);
    CHECK(cache_ram_mib(model_kind::mango,  64 * GiB, true) == 0);
    CHECK(cache_ram_mib(model_kind::cherry, 64 * GiB, true) == 0);
}

// build_args_always_sets_cache_ram: every plan's args contain --cache-ram <cache_ram_mib(...)>
static void test_build_args_always_sets_cache_ram() {
    auto p_mango = force_mango();
    CHECK(has_pair(build_args(p_mango, 8080, "D:/x"), "--cache-ram", std::to_string(p_mango.prompt_cache_mib)));

    auto p_kiwi = force_plan("cpu-kiwi", make_hw(30 * GiB, 8, false, {}));
    CHECK(has_pair(build_args(p_kiwi, 8080, "D:/x"), "--cache-ram", std::to_string(p_kiwi.prompt_cache_mib)));

    auto p_cherry = force_card("CUDA", 11 * GiB, 12 * GiB);
    CHECK(has_pair(build_args(p_cherry, 8080, "D:/x"), "--cache-ram", std::to_string(p_cherry.prompt_cache_mib)));

    auto p_forced = force_plan("cpu-lowram", make_hw(64 * GiB, 24, true, {}));
    CHECK(has_pair(build_args(p_forced, 8080, "D:/x"), "--cache-ram", "0"));

    // model none never gets any args, so no --cache-ram token to check either
    CHECK(build_args(launch_plan(), 8080, "D:/x").empty());
}

// low_ram_args: as the CPU plan but -lm mmap --lazy-mode off -nr --ctx-checkpoints 1 --cache-ram 0, no --spec-*
static void test_build_args_low_ram() {
    auto p = force_plan("cpu-lowram", make_hw(20 * GiB, 8, false, {}));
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
    CHECK(build_env(force_plan("cpu-kiwi", make_hw(30 * GiB, 8, false, {}))).size() == 10);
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
    CHECK(contains(exit_message(1, { offline, oom_line }, true), "ran out of free memory while it was starting"));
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
    CHECK(parse_port_file("8090") == 8090);   // given with --port
    CHECK(parse_port_file("1024") == 1024);
    CHECK(parse_port_file("65535") == 65535);
    CHECK(parse_port_file("1023") == -1);     // outside what --port takes
    CHECK(parse_port_file("65536") == -1);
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
            already_running_message(), already_running_opening_text(), no_terminal_message(),
            checking_text(), still_checking_gpu_text(), getting_ready_text(model_kind::mango), getting_ready_text(model_kind::none), loading_text(),
            unknown_option_message(),
            download_text(1, 2), speed_text(eval_line("256", "20.88")),
            summary_line(hw_gpu, force_plan("cuda-cherry", hw_gpu)), force_plan("cuda-cherry", hw_gpu).reason,
            force_plan("cuda-cherry", hw_low).reason, force_plan(bindir, hw_low).reason, benchmark_speed_text({ 20.0 }),
            system_memory_stop_text(),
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
            out.push_back(runtime_notice(e, 8192));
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
    CHECK(!contains(report, "Setup:")); // a --force plan has no command of its own

    // a setup of the plan: the report names the command that starts it
    CHECK(contains(benchmark_report_text(hw, p, { 21.0 }, "", "aidevgen --kiwi --cpu --profile balanced"),
                   "Setup: aidevgen --kiwi --cpu --profile balanced\nModel: Kiwi\n"));

    // the one line in the window
    CHECK(benchmark_speed_text({ 21.0, -1, 20.0 }) == "Measured speed: 20.50 tokens per second.");
    CHECK(benchmark_speed_text({ -1, -1, -1 }) == "The speed test did not work with this setup.");
    CHECK(benchmark_speed_text({}) == "The speed test did not work with this setup.");
    // with several chats the line says that one was measured
    CHECK(benchmark_speed_text({ 20.0 }, 1) == "Measured speed: 20.00 tokens per second.");
    CHECK(benchmark_speed_text({ 20.0 }, 4) == "Measured speed with one chat: 20.00 tokens per second.");
    CHECK(benchmark_speed_text({ -1 }, 4) == "The speed test did not work with this setup.");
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
        download_text(1, 2),
        benchmark_speed_text({ 20.0, -1 }),
        benchmark_speed_text({}),
        disk_full_message(model_drive()),
        port_taken_message(8090),
        no_help_page_text("model"),
        no_help_page_text(""),
        system_memory_stop_text(),
    };

    // every --force plan, and the refusals (no such card, no such name)
    const hw_info with_cards = make_hw(64 * GiB, 24, true, { make_gpu("CUDA", "CUDA0", 11 * GiB, 12 * GiB),
                                                             make_gpu("Vulkan", "Vulkan0", 11 * GiB, 12 * GiB) });
    const hw_info no_cards   = make_hw(16 * GiB, 8, true, {});
    for (const hw_info & hw : { with_cards, no_cards }) {
        for (const auto & name : force_names()) {
            const auto plan = force_plan(name, hw);
            texts.push_back(plan.reason);
            texts.push_back(summary_line(hw, plan));
        }
    }
    texts.push_back(force_plan("banana", no_cards).reason);

    for (const auto & t : texts) {
        CHECK(is_ascii_text(t));
    }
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
    // v1.2.6: the checks here are those with every default that our tests decide off (V126_* in aidev-plan.h), so
    // they keep their meaning when one is turned on. the other states: test-aidevgen-launcher-options and the plan's tests
    aidev_plan::later_defaults & later = aidev_plan::defaults_in_use();
    later.draft_kv_4bit_cpu = later.draft_kv_4bit_card = later.draft_kv_4bit_hybrid = false;
    later.guess_by_price = later.fast_blocks_256 = later.vulkan_4bit = later.ssd_repairs = false;

    test_force_cuda_card();
    test_force_cache_rounds_down();
    test_force_cuda_little_free_vram();
    test_force_picks_biggest_card();
    test_should_retry_on_cpu();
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
    test_chat_tokens_in_line();
    test_chat_fill_watch();
    test_exit_codes();
    test_download_never_started();
    test_chat_memory_stop();
    test_system_memory_stop();
    test_low_page_file();
    test_app_messages();
    test_json_values();
    test_json_pc_and_setup();
    test_json_events();
    test_download_progress();
    test_parse_list_devices();
    test_list_devices_complete();
    test_startup_notices();
    test_summary_line();
    test_force_override();
    test_cache_ram_mib();
    test_build_args_always_sets_cache_ram();
    test_build_args_low_ram();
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
    test_disk_kind_from_sysfs();

    if (g_failed != 0) {
        fprintf(stderr, "test-aidevgen-launcher: %d of %d checks FAILED\n", g_failed, g_checks);
        return 1;
    }
    printf("test-aidevgen-launcher: %d/%d checks pass\n", g_checks, g_checks);
    return 0;
}
