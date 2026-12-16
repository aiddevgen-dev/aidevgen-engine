// tests for the pure part of the aidevgen launcher (tools/aidevgen-launcher/launcher-core.cpp)
//
// standalone build, no CMake tree needed:
//   clang++ -std=c++17 -I tools/aidevgen-launcher tests/test-aidevgen-launcher.cpp tools/aidevgen-launcher/launcher-core.cpp -o test-launcher

#include "launcher-core.h"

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
    CHECK(p.moe_cache_mib == 6758); // floor(0.6 * 11264)
    CHECK(!p.reason.empty());
}

static void test_choose_cuda_cap_7488() {
    auto p = choose(make_hw(64 * GiB, 24, true, { make_gpu("CUDA", "CUDA0", 20 * GiB, 24 * GiB) }));
    CHECK(p.model == model_kind::cherry);
    CHECK(p.moe_cache_mib == 7488);
}

static void test_choose_cache_floor() {
    // 0.6 * 8000.5 MiB = 4800.3 -> 4800
    auto p = choose(make_hw(64 * GiB, 8, false, { make_gpu("CUDA", "CUDA0", 8000 * MiB + MiB / 2, 12 * GiB) }));
    CHECK(p.moe_cache_mib == 4800);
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
    auto p = choose(make_hw(16 * GiB, 24, true, { make_gpu("CUDA", "CUDA0", 11 * GiB, 12 * GiB) }));
    CHECK(p.model == model_kind::none);
    CHECK(contains(p.reason, "24 GB"));
    CHECK(contains(p.reason, "16 GB"));
}

static void test_choose_vram_8gb_class() {
    // an "8 GB" card reports a little under 8 GiB total; the cutoff is 7.5 GiB (7680 MiB) of TOTAL VRAM
    auto p8 = choose(make_hw(32 * GiB, 8, false, { make_gpu("CUDA", "CUDA0", 7 * GiB, 8191 * MiB) }));
    CHECK(p8.model == model_kind::cherry);
    CHECK(p8.device == "CUDA0");
    CHECK(p8.moe_cache_mib == 4300); // the cache still follows FREE VRAM: floor(0.6 * 7168)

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
    // tolerance (like the 7.5 GiB VRAM one): Cherry >= 23.5 GiB, Kiwi >= 25.5 GiB, Mango >= 39 GiB; each inclusive
    const auto gpu8 = make_gpu("CUDA", "CUDA0", 7 * GiB, 8 * GiB);
    CHECK(choose(make_hw(23 * GiB + 512 * MiB, 8, false, { gpu8 })).model == model_kind::cherry);
    CHECK(choose(make_hw(23 * GiB + 512 * MiB - 1, 8, false, { gpu8 })).model == model_kind::none);
    CHECK(choose(make_hw(39 * GiB, 8, false, {})).model == model_kind::mango);
    CHECK(choose(make_hw(39 * GiB - 1, 8, false, {})).model == model_kind::kiwi);
    CHECK(choose(make_hw(25 * GiB + 512 * MiB, 8, false, {})).model == model_kind::kiwi);
    CHECK(choose(make_hw(25 * GiB + 512 * MiB - 1, 8, false, {})).model == model_kind::none);

    // real reports of "24 / 32 / 40 / 64 GB" PCs (total physical RAM slightly under the nominal size)
    CHECK(choose(make_hw(23 * GiB + 800 * MiB, 8, false, { gpu8 })).model == model_kind::cherry); // "24 GB"
    CHECK(choose(make_hw(31 * GiB + 800 * MiB, 8, false, {})).model == model_kind::kiwi);           // "32 GB"
    CHECK(choose(make_hw(39 * GiB + 800 * MiB, 8, false, {})).model == model_kind::mango);          // "40 GB"
    CHECK(choose(make_hw(63 * GiB + 800 * MiB, 8, false, {})).model == model_kind::mango);          // "64 GB"

    // the sentences still name the nominal sizes
    const auto low_gpu = choose(make_hw(23 * GiB, 8, false, { gpu8 }));
    CHECK(contains(low_gpu.reason, "at least 24 GB") && contains(low_gpu.reason, "this PC has 23 GB"));
    const auto low_cpu = choose(make_hw(25 * GiB, 8, false, {}));
    CHECK(contains(low_cpu.reason, "at least 26 GB") && contains(low_cpu.reason, "this PC has 25 GB"));
}

static void test_choose_no_gpu_backend() {
    auto p48 = choose(make_hw(48 * GiB, 24, true, {}));
    CHECK(p48.model == model_kind::mango);
    CHECK(p48.backend == "CPU");
    CHECK(p48.device == "none");

    auto p30 = choose(make_hw(30 * GiB, 24, true, {}));
    CHECK(p30.model == model_kind::kiwi);
    CHECK(p30.backend == "CPU");
    CHECK(p30.device == "none");

    auto p20 = choose(make_hw(20 * GiB, 24, true, {}));
    CHECK(p20.model == model_kind::none);
    CHECK(contains(p20.reason, "26 GB"));
    CHECK(contains(p20.reason, "20 GB"));
    CHECK(contains(p20.reason, "doesn't have enough memory"));
}

static void test_choose_ram_display_never_contradicts() {
    // just under the Kiwi cutoff (25.49 GiB): shown as "25 GB", never as "26 GB" next to "needs at least 26 GB"
    auto p = choose(make_hw(25 * GiB + 500 * MiB, 8, false, {}));
    CHECK(p.model == model_kind::none);
    CHECK(contains(p.reason, "this PC has 25 GB"));
    CHECK(!contains(p.reason, "has 26 GB"));
}

// a GPU plan whose server dies before it listens is retried once on the processor, with the CPU row the
// decision table gives for this PC's RAM
static void test_cpu_fallback() {
    const auto gpu = make_gpu("CUDA", "CUDA0", 11 * GiB, 12 * GiB);
    const auto big = cpu_fallback_plan(make_hw(64 * GiB, 24, true, { gpu }));
    CHECK(big.model == model_kind::mango && big.backend == "CPU" && big.device == "none" && big.threads == 12);
    CHECK(cpu_fallback_plan(make_hw(32 * GiB, 24, true, { gpu })).model == model_kind::kiwi);
    // enough RAM for Cherry (>= 23.5 GiB) but not for a CPU model: the not-enough-memory sentence (26 GB)
    const auto small = cpu_fallback_plan(make_hw(24 * GiB, 8, false, { gpu }));
    CHECK(small.model == model_kind::none);
    CHECK(contains(small.reason, "at least 26 GB"));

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
    CHECK(choose(make_hw(64 * GiB, 24, true, { make_gpu("CUDA", "CUDA0", 11 * GiB, 12 * GiB) })).threads == 12);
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
}

static void test_build_args_cpu_mango() {
    const std::string bindir = "D:/x/aidevgen";
    auto p    = choose(make_hw(48 * GiB, 24, true, {}));
    auto args = build_args(p, 8080, bindir);
    CHECK(!args.empty());
    CHECK(args[0] == bindir + "/" + server_exe_name());
    CHECK(has_pair(args, "-hf", "aidevgen/Mango-Qwen4-35B-A3B-GGUF"));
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
    CHECK(has_pair(args, "--spec-draft-n-max", "1"));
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
    CHECK(args.size() == 37); // exe + 34 tokens of the verified CPU config + --cors-origins localhost
}

static void test_build_args_cpu_kiwi() {
    auto p    = choose(make_hw(30 * GiB, 8, false, {}));
    auto args = build_args(p, 8083, "/opt/aidevgen");
    CHECK(has_pair(args, "-hf", "aidevgen/Kiwi-Qwen4-35B-A3B-1bit-GGUF"));
    CHECK(has_pair(args, "-dev", "none"));
    CHECK(has_pair(args, "-t", "8"));
    CHECK(has_pair(args, "--port", "8083"));
    CHECK(has_pair(args, "--spec-draft-vocab", "draft_vocab_65536.txt"));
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
    CHECK(has_pair(args, "-t", "12"));
    CHECK(has_pair(args, "-fa", "on"));
    CHECK(has_pair(args, "-ub", "1024"));
    CHECK(has_token(args, "-cmoe"));
    CHECK(has_pair(args, "--moe-cache-mib", "6758"));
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
    CHECK(args.size() == 44); // exe + 41 tokens of the verified GPU config + --cors-origins localhost
}

static void test_build_args_vulkan_cherry() {
    auto p    = choose(make_hw(32 * GiB, 16, true, { make_gpu("Vulkan", "Vulkan0", 11 * GiB, 12 * GiB) }));
    auto args = build_args(p, 8080, "D:/x");
    CHECK(has_pair(args, "-dev", "Vulkan0"));
    CHECK(has_pair(args, "-t", "8"));
    CHECK(has_pair(args, "--moe-cache-mib", "6758"));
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
    CHECK(classify_line("0.35.027.447 W common_fit_params: failed to fit params to free device memory: n_gpu_layers already set by user to 99, abort") == line_class::noise);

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
    // model's real download size (Hugging Face, two files each): Kiwi 21.2, Cherry 31.1, Mango 34.1 GB
    CHECK(getting_ready_text(model_kind::kiwi) == "Getting the AI model ready. The first start downloads it (about 21 GB) and can take a long time; later starts take a minute or two.");
    CHECK(contains(getting_ready_text(model_kind::cherry), "(about 31 GB)"));
    CHECK(contains(getting_ready_text(model_kind::mango), "(about 34 GB)"));
    CHECK(contains(getting_ready_text(model_kind::none), "(about 21-34 GB)"));
    CHECK(loading_text() == "Loading the AI model into memory\xe2\x80\xa6 (this can take a minute or two)");
    CHECK(model_download_size(model_kind::kiwi) == "about 21 GB");
    CHECK(model_download_size(model_kind::cherry) == "about 31 GB");
    CHECK(model_download_size(model_kind::mango) == "about 34 GB");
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
    CHECK(p.model == model_kind::cherry && p.device == "CUDA0" && p.moe_cache_mib == 6748);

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

    auto hw_low = make_hw(16 * GiB, 8, true, {});
    auto s_low  = summary_line(hw_low, choose(hw_low));
    CHECK(contains(s_low, "16 GB RAM"));
    CHECK(!contains(s_low, " on "));
}

static void test_force_override() {
    // RAM too low for the automatic choice: --force still runs the named plan
    auto hw = make_hw(16 * GiB, 24, true, {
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
    CHECK(cuda.moe_cache_mib == 6758);
    CHECK(cuda.threads == 12);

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
    CHECK(is_force_name("cpu-kiwi") && is_force_name("cpu-mango") && is_force_name("cuda-cherry") && is_force_name("vulkan-cherry"));
}

static void test_help_text() {
    auto h = help_text();
    CHECK(contains(h, "--help"));
    CHECK(contains(h, "--force"));
    CHECK(contains(h, "cpu-kiwi") && contains(h, "cpu-mango") && contains(h, "cuda-cherry") && contains(h, "vulkan-cherry"));
    CHECK(contains(h, "Cherry") && contains(h, "Mango") && contains(h, "Kiwi"));
    CHECK(contains(h, "8 GB") && contains(h, "24 GB") && contains(h, "40 GB") && contains(h, "26 GB"));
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
    CHECK(missing_server_message(true) == "This folder is incomplete. Right-click the downloaded zip \xe2\x86\x92 Extract All, "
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

    CHECK(already_running_opening_text() == "aidevgen is already running \xe2\x80\x94 opening the chat again.");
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

int main() {
    test_choose_cuda_12gb_64gb();
    test_choose_cuda_cap_7488();
    test_choose_cache_floor();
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
    test_physical_cores_from_cpuinfo();
    test_hf_repo();
    test_build_args_cpu_mango();
    test_build_args_cpu_kiwi();
    test_build_args_cuda_cherry();
    test_build_args_vulkan_cherry();
    test_build_args_none_is_empty();
    test_build_args_quotes_paths();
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

    if (g_failed != 0) {
        fprintf(stderr, "test-aidevgen-launcher: %d of %d checks FAILED\n", g_failed, g_checks);
        return 1;
    }
    printf("test-aidevgen-launcher: %d/%d checks pass\n", g_checks, g_checks);
    return 0;
}
