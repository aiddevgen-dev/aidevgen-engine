// v1.2.4 tests: the facts of the PC, from recorded outputs (tools/aidevgen-launcher/launcher-detect.cpp)
// standalone build (no CMake tree needed), from the repository root:
//   compile this file together with the plan's .cpp files (common/aidev-plan-*.cpp) and the launcher's pure
//   .cpp files (tools/aidevgen-launcher/launcher-*.cpp except launcher-main.cpp), with -I common -I tests

#include "aidev-plan.h"
#include "launcher-detect.h"
#include "launcher-measured.h"
#include "launcher-memory.h"
#include "aidev-plan-test.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <map>
#include <thread>

using aidev_plan::MiB;
using aidev_plan::probe_state;

typedef std::vector<std::string> lines_t;

// the output of `llama-server --list-devices` on the test PC (aidevgen-log.txt, v1.2.3)
static const lines_t ONE_CARD = {
    "Available devices:",
    "  CUDA0: NVIDIA GeForce RTX 3060 (12287 MiB, 11247 MiB free)",
    "  Vulkan0: NVIDIA GeForce RTX 3060 (12329 MiB, 11458 MiB free)",
};

// what the engine logs when the driver is older than its CUDA runtime (ggml_cuda_init; the second half is the
// CUDA runtime's own text), with the server's log prefix
static const std::string OLD_DRIVER_LINE =
    "0.00.094.812 E ggml_cuda_init: failed to initialize CUDA: CUDA driver version is insufficient for CUDA runtime version";
static const std::string NO_CUDA_DEVICE_LINE =
    "0.00.094.812 E ggml_cuda_init: failed to initialize CUDA: no CUDA-capable device is detected";

static probe_context context(int nvidia_card, bool cuda_part) {
    probe_context c;
    c.nvidia_card = nvidia_card;
    c.cuda_part   = cuda_part;
    return c;
}

static aidev_plan::pc_facts facts_of(const card_probe & probe) {
    return make_pc_facts(hw_info(), probe, 0, 0, 0, true);
}

static bool plain_ascii(const std::string & s) {
    for (unsigned char c : s) {
        if (c < 32 || c > 126) {
            return false;
        }
    }
    return true;
}

static void test_series_and_vendor() {
    const struct {
        const char * name;
        int          series;
    } cards[] = {
        { "NVIDIA GeForce RTX 3060", 30 },
        { "GeForce GTX 1050 Ti", 10 },
        { "GTX 1660 SUPER", 16 },
        { "RTX 2080 Ti", 20 },
        { "RTX 4070 SUPER", 40 },
        { "RTX 5090", 50 },
        { "NVIDIA GeForce RTX 3050 Ti Laptop GPU", 30 },
        { "NVIDIA GeForce GTX 1080 Ti", 10 },
        { "NVIDIA GeForce GT 1030", 10 },
        { "NVIDIA GeForce RTX 4060 Laptop GPU", 40 },
        { "NVIDIA GeForce RTX 5070 Ti", 50 },
        { "NVIDIA GeForce GTX 1650 Ti with Max-Q Design", 16 },
        { "NVIDIA GeForce GTX 1060 6GB", 10 },
        { "NVIDIA RTX A4000", 0 },
        { "Quadro P2000", 0 },
        { "Tesla T4", 0 },
        { "Quadro RTX 5000", 0 },
        { "NVIDIA RTX 4000 SFF Ada Generation", 0 },
        { "NVIDIA RTX 2000 Ada Generation", 0 },
        { "NVIDIA RTX PRO 6000 Blackwell Workstation Edition", 0 },
        { "NVIDIA GeForce GTX 980 Ti", 0 },
        { "NVIDIA GeForce GT 730", 0 },
        { "NVIDIA TITAN RTX", 0 },
        { "NVIDIA GeForce MX350", 0 },
        { "AMD Radeon RX 6600", 0 },
        { "Intel(R) Arc(TM) A770 Graphics", 0 },
        { "", 0 },
    };
    for (const auto & c : cards) {
        const int got = nvidia_series_from_name(c.name);
        if (got != c.series) {
            fprintf(stderr, "%s -> %d\n", c.name, got);
        }
        CHECK(got == c.series);
    }

    CHECK_EQ_STR(card_vendor_from_name("NVIDIA GeForce RTX 3060"), "nvidia");
    CHECK_EQ_STR(card_vendor_from_name("GeForce GTX 1050 Ti"), "nvidia");
    CHECK_EQ_STR(card_vendor_from_name("Tesla T4"), "nvidia");
    CHECK_EQ_STR(card_vendor_from_name("AMD Radeon RX 7800 XT (RADV NAVI32)"), "amd");
    CHECK_EQ_STR(card_vendor_from_name("Radeon RX 580 Series"), "amd");
    CHECK_EQ_STR(card_vendor_from_name("Intel(R) Arc(TM) A750 Graphics (DG2)"), "intel");
    CHECK_EQ_STR(card_vendor_from_name("llvmpipe (LLVM 15.0.7, 256 bits)"), "");
}

static void test_one_card() {
    const auto p = classify_card_probe(ONE_CARD, false, 0, context(1, true));
    CHECK(p.state == probe_state::ok);
    CHECK_EQ_STR(p.message, "");
    CHECK(p.gpus.size() == 2); // the list as printed

    const auto f = facts_of(p); // ... and one card for the plan
    CHECK(f.card_probe == probe_state::ok);
    CHECK(f.cards.size() == 1);
    if (f.cards.size() == 1) {
        const auto & c = f.cards[0];
        CHECK_EQ_STR(c.backend, "CUDA");
        CHECK_EQ_STR(c.dev_name, "CUDA0");
        CHECK_EQ_STR(c.description, "NVIDIA GeForce RTX 3060");
        CHECK(c.mem_total == 12287 * MiB && c.mem_free == 11247 * MiB);
        CHECK_EQ_STR(c.vendor, "nvidia");
        CHECK(c.nvidia_series == 30);
        CHECK(c.usable);
        CHECK_EQ_STR(c.why_not, "");
    }
}

static void test_two_cards() {
    // two CUDA cards, each listed again as Vulkan: two cards, the one with more memory first
    const auto two = facts_of(classify_card_probe({
        "Available devices:",
        "  CUDA0: NVIDIA GeForce RTX 3060 (12287 MiB, 11247 MiB free)",
        "  CUDA1: NVIDIA GeForce RTX 4090 (24564 MiB, 23000 MiB free)",
        "  Vulkan0: NVIDIA GeForce RTX 3060 (12329 MiB, 11458 MiB free)",
        "  Vulkan1: NVIDIA GeForce RTX 4090 (24600 MiB, 23100 MiB free)",
    }, false, 0));
    CHECK(two.cards.size() == 2);
    if (two.cards.size() == 2) {
        CHECK_EQ_STR(two.cards[0].dev_name, "CUDA1");
        CHECK_EQ_STR(two.cards[1].dev_name, "CUDA0");
        CHECK(two.cards[0].nvidia_series == 40 && two.cards[1].nvidia_series == 30);
    }

    // two equal cards stay two, in list order
    const auto twins = facts_of(classify_card_probe({
        "Available devices:",
        "  CUDA0: NVIDIA GeForce RTX 3090 (24576 MiB, 23000 MiB free)",
        "  CUDA1: NVIDIA GeForce RTX 3090 (24576 MiB, 23000 MiB free)",
        "  Vulkan0: NVIDIA GeForce RTX 3090 (24576 MiB, 23000 MiB free)",
        "  Vulkan1: NVIDIA GeForce RTX 3090 (24576 MiB, 23000 MiB free)",
    }, false, 0));
    CHECK(twins.cards.size() == 2);
    if (twins.cards.size() == 2) {
        CHECK_EQ_STR(twins.cards[0].dev_name, "CUDA0");
        CHECK_EQ_STR(twins.cards[1].dev_name, "CUDA1");
    }

    // one CUDA and one card that only Vulkan drives: CUDA first, though the other has more memory
    const auto mixed = facts_of(classify_card_probe({
        "Available devices:",
        "  CUDA0: NVIDIA GeForce RTX 3050 (8192 MiB, 7000 MiB free)",
        "  Vulkan0: NVIDIA GeForce RTX 3050 (8192 MiB, 7100 MiB free)",
        "  Vulkan1: AMD Radeon RX 7800 XT (16368 MiB, 15000 MiB free)",
    }, false, 0));
    CHECK(mixed.cards.size() == 2);
    if (mixed.cards.size() == 2) {
        CHECK_EQ_STR(mixed.cards[0].dev_name, "CUDA0");
        CHECK_EQ_STR(mixed.cards[1].dev_name, "Vulkan1");
        CHECK_EQ_STR(mixed.cards[1].backend, "Vulkan");
        CHECK_EQ_STR(mixed.cards[1].vendor, "amd");
        CHECK(mixed.cards[1].nvidia_series == 0 && mixed.cards[1].usable);
    }
}

static void test_old_series() {
    const auto ten = facts_of(classify_card_probe({
        "Available devices:",
        "  CUDA0: NVIDIA GeForce GTX 1080 Ti (11264 MiB, 10000 MiB free)",
        "  Vulkan0: NVIDIA GeForce GTX 1080 Ti (11264 MiB, 10100 MiB free)",
    }, false, 0, context(1, true)));
    CHECK(ten.cards.size() == 1 && ten.cards[0].nvidia_series == 10 && ten.cards[0].usable);

    // older than both builds were made for, listed as Vulkan only and nothing said about CUDA: stays usable
    const auto old = facts_of(classify_card_probe({
        "Available devices:",
        "  Vulkan0: NVIDIA GeForce GTX 780 (3072 MiB, 2800 MiB free)",
    }, false, 0));
    CHECK(old.cards.size() == 1 && old.cards[0].backend == "Vulkan" && old.cards[0].usable);
    CHECK(old.cards.size() == 1 && old.cards[0].nvidia_series == 0);
}

static void test_not_built_for() {
    // the engine's own refusal (ggml-cuda.cu, aidev_gpu_cc_check_one_device)
    const auto p = classify_card_probe({
        "CUDA error: GPU 1 (NVIDIA GeForce GTX 680, compute capability 3.0) is not covered by this build, which only "
        "has device code for architecture(s): 500,600.",
        "Available devices:",
        "  CUDA0: NVIDIA GeForce RTX 3060 (12287 MiB, 11247 MiB free)",
        "  CUDA1: NVIDIA GeForce GTX 680 (4096 MiB, 3900 MiB free)",
    }, false, 0);
    CHECK(p.unusable_devices == lines_t{ "CUDA1" });
    const auto f = facts_of(p);
    CHECK(f.cards.size() == 2);
    if (f.cards.size() == 2) {
        CHECK(f.cards[0].usable && f.cards[0].dev_name == "CUDA0");
        CHECK(!f.cards[1].usable);
        CHECK(!f.cards[1].why_not.empty() && plain_ascii(f.cards[1].why_not));
    }
}

// a card older than the CUDA builds cover: not used through CUDA, still used through Vulkan
static void test_older_than_the_build() {
    const auto f = facts_of(classify_card_probe({
        "Available devices:",
        "  CUDA0: NVIDIA GeForce GTX 970 (4096 MiB, 3900 MiB free)",
        "  Vulkan0: NVIDIA GeForce GTX 970 (4096 MiB, 3950 MiB free)",
    }, false, 0, context(1, true)));
    CHECK(f.cards.size() == 2);
    if (f.cards.size() == 2) { // usable cards first
        CHECK_EQ_STR(f.cards[0].dev_name, "Vulkan0");
        CHECK(f.cards[0].usable && f.cards[0].why_not.empty());
        CHECK_EQ_STR(f.cards[1].dev_name, "CUDA0");
        CHECK(!f.cards[1].usable);
        CHECK_EQ_STR(f.cards[1].why_not, "This version of aidevgen was not built for this graphics card.");
    }

    const auto one = [](const std::string & name) {
        return facts_of(classify_card_probe({ "Available devices:", "  CUDA0: " + name + " (4096 MiB, 3900 MiB free)" }, false, 0));
    };
    for (const char * name : { "NVIDIA GeForce GTX 980 Ti", "NVIDIA GeForce GTX 750 Ti", "NVIDIA GeForce GT 730",
                               "NVIDIA GeForce GTX 880M", "NVIDIA GeForce 940MX" }) {
        const auto old = one(name);
        CHECK(old.cards.size() == 1 && !old.cards[0].usable);
    }
    // the 1000 series and newer, and a name that gives no series: usable
    for (const char * name : { "NVIDIA GeForce GTX 1060 6GB", "NVIDIA GeForce GT 1030", "NVIDIA GeForce MX350",
                               "NVIDIA GeForce RTX 3060", "NVIDIA TITAN RTX", "Tesla T4", "Quadro P2000", "a card" }) {
        const auto ok = one(name);
        CHECK(ok.cards.size() == 1 && ok.cards[0].usable && ok.cards[0].why_not.empty());
    }

    // a card of each kind: the older one keeps its Vulkan entry, the newer one is one card as before
    const auto two = facts_of(classify_card_probe({
        "Available devices:",
        "  CUDA0: NVIDIA GeForce RTX 3060 (12287 MiB, 11247 MiB free)",
        "  CUDA1: NVIDIA GeForce GTX 970 (4096 MiB, 3900 MiB free)",
        "  Vulkan0: NVIDIA GeForce RTX 3060 (12329 MiB, 11458 MiB free)",
        "  Vulkan1: NVIDIA GeForce GTX 970 (4096 MiB, 3950 MiB free)",
    }, false, 0));
    CHECK(two.cards.size() == 3);
    if (two.cards.size() == 3) {
        CHECK_EQ_STR(two.cards[0].dev_name, "CUDA0");
        CHECK_EQ_STR(two.cards[1].dev_name, "Vulkan1");
        CHECK(two.cards[0].usable && two.cards[1].usable && !two.cards[2].usable);
    }
}

static void test_no_card() {
    const auto none = classify_card_probe({ "Available devices:", "  (none)" }, false, 0, context(0, true));
    CHECK(none.state == probe_state::ok && none.gpus.empty());
    CHECK_EQ_STR(none.message, "");
    CHECK(facts_of(none).cards.empty());

    // a PC without any NVIDIA card can print the CUDA runtime's "old driver" line too
    const auto amd_pc = classify_card_probe({
        OLD_DRIVER_LINE,
        "Available devices:",
        "  Vulkan0: AMD Radeon RX 6600 (8192 MiB, 7800 MiB free)",
    }, false, 0, context(0, true));
    CHECK(amd_pc.state == probe_state::ok);
    CHECK_EQ_STR(amd_pc.message, "");
    const auto nothing = classify_card_probe({ OLD_DRIVER_LINE, "Available devices:", "  (none)" }, false, 0,
                                             context(0, true));
    CHECK(nothing.state == probe_state::ok);
    CHECK_EQ_STR(nothing.message, "");
    // ... and when the system cannot tell, an AMD card in the list is not told to update
    const auto unknown = classify_card_probe({
        OLD_DRIVER_LINE,
        "Available devices:",
        "  Vulkan0: AMD Radeon RX 6600 (8192 MiB, 7800 MiB free)",
    }, false, 0);
    CHECK_EQ_STR(unknown.message, "");

    // an integrated card only: no card for the plans of v1.2.6, one of an untested type for the plan (v1.2.7)
    const auto igpu = classify_card_probe({
        "Available devices:",
        "  Vulkan0: Intel(R) UHD Graphics 770 (16273 MiB, 16000 MiB free) [integrated]",
    }, false, 0, context(0, true));
    CHECK(igpu.state == probe_state::ok && igpu.gpus.empty());
    CHECK_EQ_STR(igpu.message, "");
    const auto f = facts_of(igpu);
    CHECK(f.cards.size() == 1 && f.cards[0].shared_memory && !aidev_plan::card_tested(f.cards[0]));
}

static void test_failed_and_hung() {
    const auto crash = classify_card_probe({}, false, 0xC0000005ll);
    CHECK(crash.state == probe_state::failed && crash.gpus.empty());
    CHECK(has(crash.message, "Could not check the graphics card. "));
    CHECK(has(crash.message, "--where cpu"));
    CHECK(!has(crash.message, "driver"));

    // no list at all, even with exit code 0
    CHECK(classify_card_probe({ "something else" }, false, 0).state == probe_state::failed);
    // an error and an empty list
    CHECK(classify_card_probe({ "Available devices:", "  (none)" }, false, 1).state == probe_state::failed);
    // an error after a list with a card (a crash while the driver unloads): the list counts
    const auto late = classify_card_probe(ONE_CARD, false, 0xC0000005ll);
    CHECK(late.state == probe_state::ok && late.gpus.size() == 2);

    // hung: nothing is trusted, not even what was listed
    const auto hung = classify_card_probe(ONE_CARD, true, -1, context(1, true));
    CHECK(hung.state == probe_state::timed_out && hung.gpus.empty());
    CHECK(has(hung.message, "Could not check the graphics card. "));
    CHECK(has(hung.message, "--where cpu"));
    const auto f = facts_of(hung);
    CHECK(f.card_probe == probe_state::timed_out && f.cards.empty());
    CHECK_EQ_STR(f.card_message, hung.message);

    CHECK(plain_ascii(crash.message) && plain_ascii(hung.message));
}

static void test_old_driver() {
    // the typical case: the NVIDIA card is there only as a Vulkan device and the CUDA part said why
    const lines_t vulkan_only = {
        OLD_DRIVER_LINE,
        "Available devices:",
        "  Vulkan0: NVIDIA GeForce RTX 3060 (12329 MiB, 11458 MiB free)",
    };
    for (int nvidia : { -1, 1 }) {
        const auto p = classify_card_probe(vulkan_only, false, 0, context(nvidia, true));
        CHECK(p.state == probe_state::ok && p.gpus.size() == 1);
        CHECK(has(p.message, "Update the graphics driver"));
        CHECK(has(p.message, "fully"));
        CHECK(plain_ascii(p.message));
        const auto f = facts_of(p);
        CHECK(f.cards.size() == 1 && f.cards[0].backend == "Vulkan" && f.cards[0].usable);
        CHECK_EQ_STR(f.card_message, p.message);
    }
    CHECK(has(classify_card_probe(vulkan_only, false, 0).message, "Update the graphics driver"));

    // a build that is not silent says when the CUDA library itself does not load
    const auto load = classify_card_probe({
        "ggml_backend_load_best: failed to load C:\\a\\ggml-cuda.dll: The specified procedure could not be found.",
        "Available devices:",
        "  Vulkan0: NVIDIA GeForce RTX 3060 (12329 MiB, 11458 MiB free)",
    }, false, 0);
    CHECK(has(load.message, "Update the graphics driver"));

    // the release build is silent then: the CUDA part is there, but gave no device
    const lines_t silent = { "Available devices:", "  Vulkan0: NVIDIA GeForce RTX 3060 (12329 MiB, 11458 MiB free)" };
    const auto maybe = classify_card_probe(silent, false, 0, context(1, true));
    CHECK(maybe.state == probe_state::ok);
    CHECK(has(maybe.message, "graphics driver may help"));
    CHECK(plain_ascii(maybe.message));
    // a download without a CUDA part has nothing to complain about
    CHECK_EQ_STR(classify_card_probe(silent, false, 0, context(1, false)).message, "");

    // the CUDA part says there is no card for it (hidden by hand, or too old): an update would not help
    CHECK_EQ_STR(classify_card_probe({ NO_CUDA_DEVICE_LINE, silent[0], silent[1] }, false, 0, context(1, true)).message, "");

    // the NVIDIA card is not listed at all: never "no card found"
    for (const lines_t & out : { lines_t{ OLD_DRIVER_LINE, "Available devices:", "  (none)" },
                                 lines_t{ "Available devices:", "  (none)" } }) {
        const auto p = classify_card_probe(out, false, 0, context(1, true));
        CHECK(p.state == probe_state::failed);
        CHECK(has(p.message, "Update the graphics driver"));
        CHECK(has(p.message, "--where cpu"));
        CHECK(plain_ascii(p.message));
    }
    // the system cannot tell, the old-driver line is there and nothing is listed
    const auto unknown = classify_card_probe({ OLD_DRIVER_LINE, "Available devices:", "  (none)" }, false, 0);
    CHECK(unknown.state == probe_state::failed && has(unknown.message, "Update the graphics driver"));
    // the check ended with an error and the line was there
    const auto error = classify_card_probe({ OLD_DRIVER_LINE }, false, 1);
    CHECK(error.state == probe_state::failed && has(error.message, "Update the graphics driver"));

    // another card is listed, the NVIDIA one is not
    const auto other = classify_card_probe({
        OLD_DRIVER_LINE,
        "Available devices:",
        "  Vulkan0: AMD Radeon RX 6600 (8192 MiB, 7800 MiB free)",
    }, false, 0, context(1, true));
    CHECK(other.state == probe_state::ok && other.gpus.size() == 1);
    CHECK(has(other.message, "Update the graphics driver"));
    CHECK(plain_ascii(other.message));
}

static void test_make_pc_facts() {
    hw_info hw;
    hw.ram_bytes      = 68624592896ull;
    hw.logical_cores  = 24;
    hw.smt            = true;
    hw.physical_cores = 12;
    hw.perf_cores     = 8;
    hw.perf_core_mask = "0xffff";
    hw.model_disk     = disk_kind::hdd;
    card_probe probe;
    probe.state   = probe_state::ok;
    probe.message = "a message";
    probe.gpus    = parse_list_devices(ONE_CARD);

    const auto f = make_pc_facts(hw, probe, 1234, 567.5, 8901, false);
    CHECK(f.ram_total == 68624592896ull);
    CHECK(f.ram_free == 1234);
    CHECK(f.cores == 12);
    CHECK(f.logical == 24);
    CHECK(f.perf_cores == 8);
    CHECK_EQ_STR(f.perf_core_mask, "0xffff");
    CHECK(f.model_drive == aidev_plan::drive_kind::hdd);
    CHECK(f.drive_read_mib_s == 567.5);
    CHECK(f.drive_free == 8901);
    CHECK(!f.downloads_known && f.downloaded.empty()); // filled by the caller, after find_downloads()
    CHECK(f.card_probe == probe_state::ok);
    CHECK_EQ_STR(f.card_message, "a message");
    CHECK(f.cards.size() == 1);
    CHECK(!f.windows);

    hw.model_disk = disk_kind::ssd;
    CHECK(make_pc_facts(hw, probe, 0, 0, 0, true).model_drive == aidev_plan::drive_kind::ssd);
    hw.model_disk = disk_kind::removable;
    CHECK(make_pc_facts(hw, probe, 0, 0, 0, true).model_drive == aidev_plan::drive_kind::removable);
    hw.model_disk = disk_kind::unknown;
    CHECK(make_pc_facts(hw, probe, 0, 0, 0, true).model_drive == aidev_plan::drive_kind::unknown);

    // cores not measured: two threads a core when the CPU does that
    hw.physical_cores = 0;
    CHECK(make_pc_facts(hw, probe, 0, 0, 0, true).cores == 12);

    // a skipped check
    const auto skipped = make_pc_facts(hw, card_probe(), 0, 0, 0, true);
    CHECK(skipped.card_probe == probe_state::not_run && skipped.cards.empty() && skipped.card_message.empty());
    CHECK(skipped.windows);
}

static void test_linux_text() {
    const std::string meminfo =
        "MemTotal:       65776444 kB\n"
        "MemFree:         1203344 kB\n"
        "MemAvailable:   60123456 kB\n"
        "SwapTotal:       2097148 kB\n"
        "HugePages_Total:       0\n";
    uint64_t v = 0;
    CHECK(meminfo_bytes(meminfo, "MemTotal", v) && v == 65776444ull * 1024);
    CHECK(meminfo_bytes(meminfo, "MemAvailable", v) && v == 60123456ull * 1024);
    CHECK(meminfo_bytes("MemTotal: 8 kB", "MemTotal", v) && v == 8192); // no newline at the end
    CHECK(!meminfo_bytes(meminfo, "MemNothing", v));
    CHECK(!meminfo_bytes(meminfo, "Mem", v));
    CHECK(!meminfo_bytes(meminfo, "HugePages_Total", v)); // not a size
    CHECK(!meminfo_bytes("MemTotal:   lots kB\n", "MemTotal", v));
    CHECK(!meminfo_bytes("", "MemTotal", v));

    std::vector<int> cpus;
    CHECK(parse_cpu_list("0-3,8,10-11\n", cpus) && (cpus == std::vector<int>{ 0, 1, 2, 3, 8, 10, 11 }));
    CHECK(parse_cpu_list("0\n", cpus) && cpus == std::vector<int>{ 0 });
    for (const char * bad : { "", "\n", "3-1", "a", "0-3,", "0-", "0;1", "0-99999999" }) {
        CHECK(!parse_cpu_list(bad, cpus) && cpus.empty());
    }

    // an Intel CPU with one fast core of two threads and two small cores, no cpu_capacity
    std::vector<linux_cpu_info> topology;
    const int core_ids[] = { 0, 0, 8, 9 };
    for (int cpu = 0; cpu < 4; ++cpu) {
        linux_cpu_info info;
        info.cpu     = cpu;
        info.core_id = core_ids[cpu];
        topology.push_back(info);
    }
    CHECK(!apply_intel_hybrid(topology, "", ""));      // not such a CPU
    CHECK(!apply_intel_hybrid(topology, "0-1", "2"));  // cpu 3 in neither list
    CHECK(topology[0].capacity == 0 && topology[3].capacity == 0);
    CHECK(apply_intel_hybrid(topology, "0-1\n", "2-3\n"));
    int         perf = 0;
    std::string mask;
    detect_perf_cores(group_linux_cpus(topology), perf, mask);
    CHECK(group_linux_cpus(topology).size() == 3);
    CHECK(perf == 1);
    CHECK_EQ_STR(mask, "0x3");
}

static void test_downloads() {
    std::map<std::string, std::string> env;
    const auto getenv_fn = [&env](const char * name) { return env.count(name) ? env[name] : std::string(); };
    CHECK_EQ_STR(model_cache_dir(getenv_fn, true), "");
    env["HOME"] = "/home/a";
    CHECK_EQ_STR(model_cache_dir(getenv_fn, false), "/home/a/.cache/huggingface/hub");
    env["USERPROFILE"] = "C:\\Users\\a";
    CHECK_EQ_STR(model_cache_dir(getenv_fn, true), "C:\\Users\\a/.cache/huggingface/hub");
    env["XDG_CACHE_HOME"] = "/x";
    CHECK_EQ_STR(model_cache_dir(getenv_fn, false), "/x/huggingface/hub");
    env["HF_HOME"] = "/h";
    CHECK_EQ_STR(model_cache_dir(getenv_fn, false), "/h/hub");
    env["HF_HUB_CACHE"] = "/hubcache";
    CHECK_EQ_STR(model_cache_dir(getenv_fn, false), "/hubcache");
    env["LLAMA_CACHE"] = "D:\\models";
    CHECK_EQ_STR(model_cache_dir(getenv_fn, true), "D:\\models");

    CHECK_EQ_STR(hf_repo_folder("aidevgen/Mango-Qwen4-35B-A3B-GGUF"), "models--aidevgen--Mango-Qwen4-35B-A3B-GGUF");
    CHECK((model_part_names("M-00001-of-00002.gguf") == lines_t{ "M-00001-of-00002.gguf", "M-00002-of-00002.gguf" }));
    CHECK((model_part_names("M.gguf") == lines_t{ "M.gguf" }));
    CHECK((model_part_names("M-00001-of-0x002.gguf") == lines_t{ "M-00001-of-0x002.gguf" }));

    // a made-up table: "full" is there, "half" misses a part, "old" has another size, "gone" has no folder
    std::vector<aidev_plan::model_row> rows(4);
    const char * ids[] = { "full", "half", "old", "gone" };
    for (int i = 0; i < 4; ++i) {
        rows[i].id         = ids[i];
        rows[i].hf_repo    = std::string("x/") + ids[i];
        rows[i].hf_file    = "m-00001-of-00002.gguf";
        rows[i].file_bytes = 300 * MiB;
    }
    std::map<std::string, lines_t>  folders;
    std::map<std::string, uint64_t> files;
    for (const char * id : { "full", "half", "old" }) {
        folders[std::string("c/models--x--") + id + "/snapshots"] = { std::string("s/") + id };
    }
    files["s/full/m-00001-of-00002.gguf"] = 10 * MiB; // too small for the read test
    files["s/full/m-00002-of-00002.gguf"] = 290 * MiB;
    files["s/half/m-00001-of-00002.gguf"] = 300 * MiB;
    files["s/old/m-00001-of-00002.gguf"]  = 200 * MiB;
    files["s/old/m-00002-of-00002.gguf"]  = 90 * MiB;

    const auto list = [&folders](const std::string & d) { return folders[d]; };
    const auto size = [&files](const std::string & f) { return files.count(f) ? files[f] : 0; };
    const auto found = find_downloads("c", rows, list, size);
    CHECK(found.ids == lines_t{ "full" });
    CHECK_EQ_STR(found.test_file, "s/full/m-00002-of-00002.gguf");

    CHECK(find_downloads("", rows, list, size).ids.empty());
    const auto none = find_downloads("nowhere", rows, list, size);
    CHECK(none.ids.empty() && none.test_file.empty());
}

// the line the engine's own test of the cards prints for a card it was not built for (ggml-cuda.cu)
static std::string refused_line(int gpu, const std::string & name, const std::string & cc) {
    return "CUDA error: GPU " + std::to_string(gpu) + " (" + name + ", compute capability " + cc +
           ") is not covered by this build, which only has device code for architecture(s): 610,700,750,860,890,900,1000,"
           "1200. The CUDA driver has no kernel image to load for this device (cudaErrorNoKernelImageForDevice), so every "
           "GPU operation would fail here. Set AIDEV_GPU_CC_CHECK=0 to skip this check.";
}

// the card check: a second run only when the engine's own test names a card it was not built for
static void test_check_cards() {
    CHECK((refused_card_names({ "x", refused_line(1, "NVIDIA GeForce GTX 980 (Max-Q)", "5.2") }) ==
           lines_t{ "NVIDIA GeForce GTX 980 (Max-Q)" }));
    CHECK(refused_card_names(ONE_CARD).empty());
    CHECK(refused_card_names({ "something is not covered by this build" }).empty());

    std::vector<bool> runs; // engine_test of every run
    const auto recorded = [&runs](const probe_run & with_test, const probe_run & without_test) {
        runs.clear();
        return [&runs, with_test, without_test](bool engine_test) {
            runs.push_back(engine_test);
            return engine_test ? with_test : without_test;
        };
    };
    const auto ran = [](const lines_t & lines, int exit_code) {
        probe_run r;
        r.lines     = lines;
        r.exit_code = exit_code;
        return r;
    };

    // a covered card only: one run, with the test on
    card_probe p = check_cards(recorded(ran(ONE_CARD, 0), probe_run()), false, context(1, true));
    CHECK(runs == std::vector<bool>{ true });
    CHECK(p.state == probe_state::ok && p.unusable_devices.empty() && p.gpus.size() == 2);

    // an uncovered card alone. its name says nothing about its age: only the engine knows
    const std::string titan = "NVIDIA GeForce GTX TITAN X";
    const lines_t     alone = {
        "Available devices:",
        "  CUDA0: " + titan + " (12288 MiB, 11800 MiB free)",
        "  Vulkan0: " + titan + " (12320 MiB, 11900 MiB free)",
    };
    p = check_cards(recorded(ran({ refused_line(0, titan, "5.2") }, 1), ran(alone, 0)), false, context(1, true));
    CHECK((runs == std::vector<bool>{ true, false }));
    CHECK(p.state == probe_state::ok && p.gpus.size() == 2);
    CHECK((p.unusable_devices == lines_t{ "CUDA0" }));
    auto f = facts_of(p);
    CHECK(f.cards.size() == 2); // the card stays usable through Vulkan
    if (f.cards.size() == 2) {
        CHECK(f.cards[0].backend == "Vulkan" && f.cards[0].usable);
        CHECK(f.cards[1].backend == "CUDA" && !f.cards[1].usable && !f.cards[1].why_not.empty());
    }
    // a fixed plan never picks it, and says so as when there is none
    hw_info hw;
    hw.ram_bytes     = 64ull << 30;
    hw.logical_cores = 16;
    hw.gpus          = usable_gpus(p.gpus, f.cards);
    CHECK(hw.gpus.size() == 1 && hw.gpus[0].backend == "Vulkan");
    CHECK(force_plan("cuda-cherry", hw).model == model_kind::none);
    CHECK(force_plan("vulkan-cherry", hw).model != model_kind::none);
    CHECK((unusable_cuda_devices(f.cards) == lines_t{ "CUDA0" }));

    // an uncovered card beside a covered one, with more memory than the covered one
    const std::string old  = "Tesla K80";
    const lines_t     both = {
        "Available devices:",
        "  CUDA0: NVIDIA GeForce RTX 3060 (12287 MiB, 11247 MiB free)",
        "  CUDA1: " + old + " (24000 MiB, 23800 MiB free)",
    };
    p = check_cards(recorded(ran({ refused_line(1, old, "3.7") }, 1), ran(both, 0)), false, context(1, true));
    CHECK((runs == std::vector<bool>{ true, false }));
    CHECK((p.unusable_devices == lines_t{ "CUDA1" }));
    f       = facts_of(p);
    hw.gpus = usable_gpus(p.gpus, f.cards);
    CHECK(hw.gpus.size() == 1 && hw.gpus[0].dev_name == "CUDA0");
    CHECK(force_plan("cuda-cherry", hw).device == "CUDA0");

    // the switch set by hand stays as it is: no second run
    p = check_cards(recorded(ran({ refused_line(0, titan, "5.2") }, 1), ran(alone, 0)), true, context(1, true));
    CHECK(runs == std::vector<bool>{ true });
    CHECK(p.state == probe_state::failed);
    // a check that hung is not run again
    probe_run hung = ran({ refused_line(0, titan, "5.2") }, -1);
    hung.timed_out = true;
    p = check_cards(recorded(hung, ran(alone, 0)), false, context(1, true));
    CHECK(runs == std::vector<bool>{ true });
    CHECK(p.state == probe_state::timed_out);
}

// what of a model is in the download folder already, with links (the usual way) and without them
static void test_bytes_present() {
    aidev_plan::model_row row;
    row.id         = "m";
    row.hf_repo    = "x/m";
    row.hf_file    = "m-00001-of-00002.gguf";
    row.file_bytes = 300 * MiB;
    const std::string blobs = "c/models--x--m/blobs";
    const std::string snaps = "c/models--x--m/snapshots";

    std::map<std::string, lines_t>                 folders;
    std::map<std::string, std::vector<cache_file>> content;
    const auto list  = [&folders](const std::string & d) { return folders[d]; };
    const auto files = [&content](const std::string & d) { return content[d]; };
    const auto file  = [](const char * name, uint64_t mib, bool link = false) {
        cache_file f;
        f.name = name;
        f.size = mib * MiB;
        f.link = link;
        return f;
    };

    CHECK(bytes_present("c", row, list, files) == 0);
    CHECK(bytes_present("", row, list, files) == 0);

    // part 1 done and linked, part 2 half way; the helper file is there too and is not part of the model
    folders[snaps]  = { "s/new" };
    content[blobs]  = { file("aaaa", 100), file("bbbb.downloadInProgress", 50), file("bbbb.downloadInProgress.etag", 1),
                        file("cccc", 10) };
    content["s/new"] = { file("m-00001-of-00002.gguf", 100, true), file("mtphead-m.gguf", 10, true) };
    CHECK(bytes_present("c", row, list, files) == 150 * MiB);

    // without links the done part is moved out of blobs
    content[blobs]   = { file("bbbb.downloadInProgress", 50) };
    content["s/new"] = { file("m-00001-of-00002.gguf", 100), file("mtphead-m.gguf", 10) };
    CHECK(bytes_present("c", row, list, files) == 150 * MiB);

    // an older version of the model beside it (every part, another size) is downloaded again, so it does not count
    folders[snaps]   = { "s/old", "s/new" };
    content[blobs]   = { file("o1", 200), file("o2", 90), file("bbbb.downloadInProgress", 50) };
    content["s/old"] = { file("m-00001-of-00002.gguf", 200, true), file("m-00002-of-00002.gguf", 90, true) };
    content["s/new"] = {};
    CHECK(bytes_present("c", row, list, files) == 50 * MiB);
    content[blobs]   = { file("bbbb.downloadInProgress", 50) };
    content["s/old"] = { file("m-00001-of-00002.gguf", 200), file("m-00002-of-00002.gguf", 90) };
    CHECK(bytes_present("c", row, list, files) == 50 * MiB);

    // never more than the model itself
    content[blobs] = { file("huge", 999) };
    CHECK(bytes_present("c", row, list, files) == row.file_bytes);
}

static void test_read_offsets() {
    const uint64_t piece = READ_TEST_PIECE_BYTES;
    const uint64_t size  = 7ull * 1024 * 1024 * 1024 + 12345;
    auto           at    = read_test_offsets(size, piece, READ_TEST_PIECES);
    CHECK((int) at.size() == READ_TEST_PIECES);
    for (uint64_t o : at) {
        CHECK(o % piece == 0 && o + piece <= size);
    }
    CHECK(!std::is_sorted(at.begin(), at.end()));
    std::sort(at.begin(), at.end());
    CHECK(std::adjacent_find(at.begin(), at.end()) == at.end());
    CHECK(at.back() > size / 2); // spread over the file

    CHECK(read_test_offsets(3 * piece, piece, 64).size() == 3);
    CHECK(read_test_offsets(37 * piece, piece, 64).size() == 37);
    CHECK(read_test_offsets(piece - 1, piece, 64).empty());
    CHECK(read_test_offsets(size, 0, 64).empty());
}

//
// v1.2.5: card memory that other programs hold, and how much memory the system can still promise
//

static const uint64_t LUID_A = 0xCF8Cull;
static const uint64_t LUID_B = 0x10A2Bull;

// the names the counter "GPU Adapter Memory \ Dedicated Usage" gives its rows
static const char * ROW_A = "luid_0x00000000_0x0000CF8C_phys_0";
static const char * ROW_B = "luid_0x00000000_0x00010A2B_phys_0";

static windows_adapter adapter(uint64_t luid, const char * name, uint64_t mib) {
    windows_adapter a;
    a.luid            = luid;
    a.description     = name;
    a.dedicated_bytes = mib * MiB;
    return a;
}

static card_counter_row row(const char * instance, int64_t mib) {
    card_counter_row r;
    r.instance = instance;
    r.bytes    = mib * (int64_t) MiB;
    return r;
}

// this PC: one RTX 3060, `used_mib` held by all programs together
static system_memory one_card_reading(int64_t used_mib) {
    system_memory m;
    m.cards.adapters = { adapter(LUID_A, "NVIDIA GeForce RTX 3060", 12129) };
    m.cards.rows     = { row(ROW_A, used_mib) };
    return m;
}

static aidev_plan::pc_facts windows_facts(const lines_t & out) {
    return facts_of(classify_card_probe(out, false, 0));
}

// the free memory of every card, in MiB, in the order of the facts
static std::vector<uint64_t> free_mib(const aidev_plan::pc_facts & f) {
    std::vector<uint64_t> out;
    for (const auto & c : f.cards) {
        out.push_back(c.mem_free / MiB);
    }
    return out;
}
typedef std::vector<uint64_t> mib_t;

static void test_counter_instance() {
    uint64_t luid = 0;
    int      part = -1;
    CHECK(parse_card_counter_instance(ROW_A, luid, part) && luid == LUID_A && part == 0);
    CHECK(parse_card_counter_instance("luid_0x00000001_0x0000000A_phys_1", luid, part) && luid == 0x10000000Aull && part == 1);
    CHECK(parse_card_counter_instance("luid_0x00000000_0x0000cf8c_phys_0", luid, part) && luid == LUID_A);
    // anything else is not a row of a card: the last two are rows of other counters of the same family
    for (const char * bad : { "", "luid_", "luid_0x00000000_0x0000CF8C", "luid_0x00000000_0x0000CF8C_phys_",
                              "luid_0xZZ_0x0000CF8C_phys_0", "luid_0x_0x1_phys_0", "luid_0x00000000_0x0000CF8C_phys_0x",
                              "luid_0x100000000_0x0000CF8C_phys_0", "pid_4_luid_0x00000000_0x0000CF8C_phys_0",
                              "luid_0x00000000_0x0000CF8C_phys_0_eng_0_engtype_3d" }) {
        CHECK(!parse_card_counter_instance(bad, luid, part));
    }
}

// the counter is readable: free = the smaller of the engine's number and (card total - what all programs hold)
static void test_card_memory_one_card() {
    // nothing else running: the engine's number (11247) is the smaller one and stays
    auto f = windows_facts(ONE_CARD);
    auto log = apply_system_memory(f, one_card_reading(1037));
    CHECK(free_mib(f) == mib_t{ 11247 });
    CHECK(log.size() == 1 && has(log[0], "CUDA0") && has(log[0], "1037 MiB") && plain_ascii(log[0]));

    // another program holds 6 GB: the engine still said 11247, the counter knows better
    f = windows_facts(ONE_CARD);
    apply_system_memory(f, one_card_reading(7181));
    CHECK(free_mib(f) == mib_t{ 12287 - 7181 });
    // nothing else of the card changes
    const auto before = windows_facts(ONE_CARD);
    CHECK(f.cards[0].mem_total == before.cards[0].mem_total && f.cards[0].usable);
    CHECK_EQ_STR(f.cards[0].backend, "CUDA");
    CHECK_EQ_STR(f.cards[0].dev_name, "CUDA0");
    CHECK_EQ_STR(f.cards[0].description, "NVIDIA GeForce RTX 3060");
    CHECK(f.card_probe == probe_state::ok && f.card_message.empty());

    // a card that is full, or more than full (the counter and the engine do not count the total alike): known,
    // nothing free. never 0, which would read as "not known" (and the plan would then count the whole card)
    for (int64_t used : { 12287, 12288, 20000 }) {
        for (const bool engine_knows : { true, false }) {
            f = windows_facts(ONE_CARD);
            if (!engine_knows) {
                f.cards[0].mem_free = 0;
            }
            const auto full = apply_system_memory(f, one_card_reading(used));
            CHECK(f.cards[0].mem_free == MiB);
            CHECK(full.size() == 1 && has(full[0], "free 1 MiB") && !has(full[0], "not known"));
        }
    }

    // the engine gave no free number: the counter's answer is the only one
    f = windows_facts(ONE_CARD);
    f.cards[0].mem_free = 0;
    apply_system_memory(f, one_card_reading(2000));
    CHECK(free_mib(f) == mib_t{ 12287 - 2000 });
}

// recorded on the test PC (2026-12-25, AIDEV_TEST_LIVE=1; the card's own tool said 599 MiB in use at the same
// moment). the first row belongs to an adapter that is no graphics card
static void test_card_memory_recorded() {
    system_memory m;
    m.cards.adapters = { adapter(0xF3AC, "NVIDIA GeForce RTX 3060", 12115) };
    m.cards.rows     = { row("luid_0x00000000_0x000104AE_phys_0", 0), row("luid_0x00000000_0x0000F3AC_phys_0", 604) };
    auto       f     = windows_facts(ONE_CARD);
    const auto log   = apply_system_memory(f, m);
    CHECK(free_mib(f) == mib_t{ 11247 });
    CHECK(log.size() == 1 && has(log[0], "604 MiB in use"));
}

// not readable, or an answer that makes no sense: the number stays as it was
static void test_card_memory_kept() {
    const auto kept = [](const system_memory & m) {
        auto       f   = windows_facts(ONE_CARD);
        const auto log = apply_system_memory(f, m);
        CHECK(free_mib(f) == mib_t{ 11247 });
        CHECK(log.size() == 1 && plain_ascii(log[0]));
    };
    kept(system_memory()); // nothing read: no counter, or no answer in time

    system_memory m = one_card_reading(7181);
    m.cards.rows.clear(); // the counter has no rows
    kept(m);
    m = one_card_reading(7181);
    m.cards.adapters.clear(); // the cards could not be listed
    kept(m);

    kept(one_card_reading(-1)); // less than nothing in use

    m = one_card_reading(7181);
    m.cards.rows = { row(ROW_B, 7181) }; // no row for this card
    kept(m);
    m = one_card_reading(7181);
    m.cards.rows.push_back(row("luid_0x00000000_0x0000CF8C_phys_1", 100)); // a card in several parts
    kept(m);
    m = one_card_reading(7181);
    m.cards.rows.push_back(row(ROW_A, 100)); // the same card twice
    kept(m);

    // Windows lists the card twice (a virtual screen driver does that): which row is it?
    m = one_card_reading(7181);
    m.cards.adapters.push_back(adapter(LUID_B, "NVIDIA GeForce RTX 3060", 12129));
    m.cards.rows.push_back(row(ROW_B, 0));
    kept(m);

    // another name, or another size: not the same card
    m = one_card_reading(7181);
    m.cards.adapters = { adapter(LUID_A, "NVIDIA GeForce RTX 4090", 24000) };
    kept(m);
    m = one_card_reading(7181);
    m.cards.adapters = { adapter(LUID_A, "NVIDIA GeForce RTX 3060", 8000) };
    kept(m);
}

static void test_card_memory_two_cards() {
    // two different cards, each gets its own row (the facts hold the larger one first)
    const lines_t two = {
        "Available devices:",
        "  CUDA0: NVIDIA GeForce RTX 3060 (12287 MiB, 11247 MiB free)",
        "  CUDA1: NVIDIA GeForce RTX 4090 (24564 MiB, 23000 MiB free)",
        "  Vulkan0: NVIDIA GeForce RTX 3060 (12329 MiB, 11458 MiB free)",
        "  Vulkan1: NVIDIA GeForce RTX 4090 (24600 MiB, 23100 MiB free)",
    };
    system_memory m;
    m.cards.adapters = { adapter(LUID_A, "NVIDIA GeForce RTX 3060", 12129), adapter(LUID_B, "NVIDIA GeForce RTX 4090", 24142) };
    m.cards.rows     = { row(ROW_B, 10000), row(ROW_A, 2000) };
    auto f = windows_facts(two);
    CHECK(apply_system_memory(f, m).size() == 2);
    CHECK((free_mib(f) == mib_t{ 14564, 10287 }));

    // one of them has no row: it alone keeps its number
    m.cards.rows = { row(ROW_A, 2000) };
    f = windows_facts(two);
    apply_system_memory(f, m);
    CHECK((free_mib(f) == mib_t{ 23000, 10287 }));

    // two equal cards: nothing says which row belongs to which, both keep their numbers
    const lines_t twins = {
        "Available devices:",
        "  CUDA0: NVIDIA GeForce RTX 3090 (24576 MiB, 23000 MiB free)",
        "  CUDA1: NVIDIA GeForce RTX 3090 (24576 MiB, 22000 MiB free)",
    };
    m.cards.adapters = { adapter(LUID_A, "NVIDIA GeForce RTX 3090", 24300), adapter(LUID_B, "NVIDIA GeForce RTX 3090", 24300) };
    m.cards.rows     = { row(ROW_A, 20000), row(ROW_B, 100) };
    f = windows_facts(twins);
    apply_system_memory(f, m);
    CHECK((free_mib(f) == mib_t{ 23000, 22000 }));
    // ... also when Windows lists only one of them
    m.cards.adapters.pop_back();
    f = windows_facts(twins);
    apply_system_memory(f, m);
    CHECK((free_mib(f) == mib_t{ 23000, 22000 }));

    // one name, two sizes: the size tells them apart
    const lines_t sizes = {
        "Available devices:",
        "  CUDA0: NVIDIA GeForce RTX 3060 (8192 MiB, 7200 MiB free)",
        "  CUDA1: NVIDIA GeForce RTX 3060 (12287 MiB, 11247 MiB free)",
    };
    m.cards.adapters = { adapter(LUID_A, "NVIDIA GeForce RTX 3060", 12129), adapter(LUID_B, "NVIDIA GeForce RTX 3060", 8031) };
    m.cards.rows     = { row(ROW_A, 3000), row(ROW_B, 5000) };
    f = windows_facts(sizes);
    apply_system_memory(f, m);
    CHECK((free_mib(f) == mib_t{ 9287, 3192 }));
}

static void test_card_memory_other_makers() {
    // an AMD card (Vulkan only, its total counts a second small memory area) beside an NVIDIA card
    const lines_t mixed = {
        "Available devices:",
        "  CUDA0: NVIDIA GeForce RTX 3050 (8192 MiB, 7000 MiB free)",
        "  Vulkan0: NVIDIA GeForce RTX 3050 (8192 MiB, 7100 MiB free)",
        "  Vulkan1: AMD Radeon RX 7800 XT (16624 MiB, 15000 MiB free)",
    };
    system_memory m;
    m.cards.adapters = { adapter(LUID_A, "AMD Radeon RX 7800 XT", 16338), adapter(LUID_B, "NVIDIA GeForce RTX 3050", 8053) };
    m.cards.rows     = { row(ROW_A, 9000), row(ROW_B, 500) };
    auto f = windows_facts(mixed);
    apply_system_memory(f, m);
    CHECK((free_mib(f) == mib_t{ 7000, 16624 - 9000 }));

    const lines_t intel = { "Available devices:", "  Vulkan0: Intel(R) Arc(TM) A770 Graphics (16288 MiB, 15000 MiB free)" };
    m.cards.adapters = { adapter(LUID_A, "Intel(R) Arc(TM) A770 Graphics", 16256) };
    m.cards.rows     = { row(ROW_A, 8000) };
    f = windows_facts(intel);
    apply_system_memory(f, m);
    CHECK((free_mib(f) == mib_t{ 8288 }));

    // a card older than the CUDA builds is in the facts twice (not usable as CUDA, usable as Vulkan): one card
    const lines_t old = {
        "Available devices:",
        "  CUDA0: NVIDIA GeForce GTX 970 (4096 MiB, 3900 MiB free)",
        "  Vulkan0: NVIDIA GeForce GTX 970 (4096 MiB, 3950 MiB free)",
    };
    m.cards.adapters = { adapter(LUID_A, "NVIDIA GeForce GTX 970", 4008) };
    m.cards.rows     = { row(ROW_A, 1000) };
    f = windows_facts(old);
    apply_system_memory(f, m);
    CHECK((free_mib(f) == mib_t{ 3096, 3096 }));
}

static void test_system_memory_facts() {
    system_memory m;
    m.commit_limit = 80ull << 30;
    m.commit_used  = 30ull << 30;
    auto f = windows_facts({ "Available devices:", "  (none)" });
    CHECK(apply_system_memory(f, m).empty()); // no card: nothing to say
    CHECK(f.commit_limit == m.commit_limit && f.commit_used == m.commit_used);

    // nonsense stays "not known"
    f = windows_facts({ "Available devices:", "  (none)" });
    m.commit_used = m.commit_limit + 1;
    apply_system_memory(f, m);
    CHECK(f.commit_limit == 0 && f.commit_used == 0);

    // not Windows: nothing is read, nothing changes, nothing is written to the log
    f = make_pc_facts(hw_info(), classify_card_probe(ONE_CARD, false, 0), 0, 0, 0, false);
    CHECK(apply_system_memory(f, system_memory()).empty());
    CHECK((free_mib(f) == mib_t{ 11247 }) && f.commit_limit == 0 && f.commit_used == 0);
}

// the time limit of the card memory read
static void test_read_in_time() {
    card_memory_reading out;
    CHECK(read_in_time([]() {
        card_memory_reading r;
        r.rows = { row(ROW_A, 5) };
        return r;
    }, 5000, out));
    CHECK(out.rows.size() == 1 && out.rows[0].instance == ROW_A);

    // an answer that comes too late is not taken, and it is not waited for
    card_memory_reading late;
    const auto          from = std::chrono::steady_clock::now();
    CHECK(!read_in_time([]() {
        std::this_thread::sleep_for(std::chrono::milliseconds(3000));
        card_memory_reading r;
        r.rows = { row(ROW_A, 5) };
        return r;
    }, 50, late));
    CHECK(late.rows.empty() && late.adapters.empty());
    CHECK(std::chrono::steady_clock::now() - from < std::chrono::milliseconds(2000));
}

// the real calls, without the graphics card part: nothing here depends on the card of this PC. AIDEV_TEST_LIVE=1
// also reads the cards and prints what was found and how long it took
static void test_read_system_memory() {
    const system_memory m = read_system_memory(false);
    CHECK(m.cards.adapters.empty() && m.cards.rows.empty());
#ifdef _WIN32
    CHECK(m.commit_limit > 0 && m.commit_used > 0 && m.commit_used <= m.commit_limit);
#else
    CHECK(m.commit_limit == 0 && m.commit_used == 0);
#endif
    if (getenv("AIDEV_TEST_LIVE") == nullptr) {
        return;
    }
    const system_memory live = read_system_memory(true);
    printf("live: commit %llu of %llu MiB, card memory read in %d ms\n", (unsigned long long) (live.commit_used / MiB),
           (unsigned long long) (live.commit_limit / MiB), live.card_read_ms);
    for (const auto & a : live.cards.adapters) {
        printf("live: adapter luid 0x%llx, %llu MiB, %s\n", (unsigned long long) a.luid,
               (unsigned long long) (a.dedicated_bytes / MiB), a.description.c_str());
    }
    for (const auto & r : live.cards.rows) {
        printf("live: counter %s = %lld MiB\n", r.instance.c_str(), (long long) (r.bytes / (int64_t) MiB));
    }
}

//
// v1.2.7: the cards of the other libraries, and memory that is the PC's RAM
//

static hw_info pc_of(const card_probe & probe) {
    hw_info hw;
    hw.ram_bytes      = 64ull << 30;
    hw.logical_cores  = 24;
    hw.physical_cores = 12;
    hw.gpus           = usable_gpus(probe.gpus, facts_of(probe).cards); // as the launcher does it
    hw.other_gpus     = probe.other_gpus;
    return hw;
}

static std::string text_of(const std::vector<hw_info::gpu> & gpus) {
    std::string s;
    for (const auto & g : gpus) {
        s += g.backend + "|" + g.dev_name + "|" + g.description + "|" + std::to_string(g.vram_free) + "|" +
             std::to_string(g.vram_total) + "|" + (g.shared_memory ? "shared" : "") + "|" + g.chip + "|" + g.engine_setting +
             "|" + g.why_not + "\n";
    }
    return s;
}

static std::string text_of(const aidev_plan::card_fact & c) {
    return c.backend + "|" + c.dev_name + "|" + c.description + "|" + std::to_string(c.mem_total) + "|" +
           std::to_string(c.mem_free) + "|" + c.vendor + "|" + std::to_string(c.nvidia_series) + "|" +
           (c.usable ? "usable" : "not usable") + "|" + c.why_not + "|" + (c.shared_memory ? "shared" : "") + "|" + c.chip +
           "|" + c.engine_setting + "\n";
}

// `all` is a recorded list, `known` the same one without the lines that v1.2.6 did not know. everything v1.2.6 made out
// of the list has to come out the same: the cards of --force, the summary line, the PC's key and the cards of the plan.
// returns the facts of `all`
static aidev_plan::pc_facts check_as_before(const lines_t & all, const lines_t & known, int nvidia_card = 0) {
    const auto    now  = classify_card_probe(all, false, 0, context(nvidia_card, false));
    const auto    then = classify_card_probe(known, false, 0, context(nvidia_card, false));
    const hw_info a = pc_of(now), b = pc_of(then);
    CHECK(now.state == probe_state::ok && then.state == probe_state::ok);
    CHECK(then.other_gpus.empty()); // `known` holds only what v1.2.6 knew
    CHECK_EQ_STR(now.message, then.message);
    CHECK_EQ_STR(text_of(now.gpus), text_of(then.gpus));
    CHECK_EQ_STR(text_of(a.gpus), text_of(b.gpus));
    for (const char * plan : { "cpu-kiwi", "cpu-mango", "cpu-lowram", "cuda-cherry", "vulkan-cherry" }) {
        const launch_plan p = force_plan(plan, a), q = force_plan(plan, b);
        CHECK(p.model == q.model && p.threads == q.threads);
        CHECK_EQ_STR(p.device, q.device);
        CHECK_EQ_STR(summary_line(a, p), summary_line(b, q));
    }
    CHECK_EQ_STR(hardware_fingerprint(a, memory_info()), hardware_fingerprint(b, memory_info()));
    for (const bool cards_known : { true, false }) {
        const auto p = aidevgen_measured::make_pc_print(a, memory_info(), cards_known);
        const auto q = aidevgen_measured::make_pc_print(b, memory_info(), cards_known);
        CHECK_EQ_STR(p.pc, q.pc);
        CHECK_EQ_STR(p.cards, q.cards);
    }
    const auto  f = facts_of(now), g = facts_of(then);
    std::string tested, before;
    for (const auto & c : f.cards) {
        tested += aidev_plan::card_tested(c) ? text_of(c) : "";
    }
    for (const auto & c : g.cards) {
        before += text_of(c);
        CHECK(aidev_plan::card_tested(c));
    }
    CHECK_EQ_STR(tested, before);
    return f;
}

static aidev_plan::pc_facts as_before(const std::vector<std::string> & cards, const lines_t & known_cards = {}) {
    lines_t all = { "Available devices:" }, known = all;
    all.insert(all.end(), cards.begin(), cards.end());
    known.insert(known.end(), known_cards.begin(), known_cards.end());
    if (known_cards.empty()) {
        known.push_back("  (none)");
    }
    return check_as_before(all, known);
}

// what the plan has to know of one card
static void check_card(const aidev_plan::card_fact & c, const char * library, const char * dev, const char * name,
                       bool shared, const char * chip = "", const char * setting = "") {
    CHECK_EQ_STR(c.backend, library);
    CHECK_EQ_STR(c.dev_name, dev);
    CHECK_EQ_STR(c.description, name);
    CHECK(c.shared_memory == shared);
    CHECK_EQ_STR(c.chip, chip);
    CHECK_EQ_STR(c.engine_setting, setting);
    const auto & names = aidev_plan::libraries();
    CHECK(std::find(names.begin(), names.end(), c.backend) != names.end());
}

static void test_metal() {
    const auto f = as_before({ "  MTL0: Apple M4 Pro (49152 MiB, 49151 MiB free)" });
    CHECK(f.cards.size() == 1);
    if (f.cards.size() == 1) {
        const auto & c = f.cards[0];
        check_card(c, "Metal", "MTL0", "Apple M4 Pro", true); // the line has no mark, the chip shares the RAM all the same
        CHECK(c.mem_total == 49152 * MiB && c.mem_free == 49151 * MiB);
        CHECK(c.usable && c.why_not.empty() && !aidev_plan::card_tested(c));
        CHECK_EQ_STR(c.vendor, "");
    }
    for (const char * name : { "Apple M1", "Apple M2 Ultra", "Apple M5 Max", "Apple M10", "Apple A18 Pro" }) {
        const auto g = as_before({ std::string("  MTL0: ") + name + " (12000 MiB, 11999 MiB free)" });
        CHECK(g.cards.size() == 1 && g.cards[0].usable && g.cards[0].shared_memory);
    }
    // a Mac with an Intel processor: the card is listed with the reason, and the plan has the processor only
    for (const char * name : { "AMD Radeon Pro 5500M", "Intel(R) UHD Graphics 630", "Intel Iris Pro Graphics" }) {
        const auto g = as_before({ std::string("  MTL0: ") + name + " (8176 MiB, 8175 MiB free)" });
        CHECK(g.cards.size() == 1);
        if (g.cards.size() == 1) {
            CHECK(!g.cards[0].usable);
            CHECK_EQ_STR(g.cards[0].why_not, "On a Mac with an Intel processor aidevgen runs on the processor.");
        }
    }
    // a Mac inside a virtual machine has no real chip to offer
    const auto vm = as_before({ "  MTL0: Apple Paravirtual device (5461 MiB, 5460 MiB free)" });
    CHECK(vm.cards.size() == 1 && !vm.cards[0].usable && !has(vm.cards[0].why_not, "Intel"));
}

static void test_opencl() {
    const struct {
        const char * name;
        const char * chip;
    } chips[] = {
        { "QUALCOMM Adreno(TM) 830", "adreno-a8x" },
        { "QUALCOMM Adreno(TM) 840", "adreno-a8x" },
        { "QUALCOMM Adreno(TM) X1-85", "adreno-x" },
        { "Qualcomm(R) Adreno(TM) X1-85 GPU", "adreno-x" },
        { "Qualcomm(R) Adreno(TM) X2-90 GPU", "adreno-x" },
        { "QUALCOMM Adreno(TM) 740", "adreno-old" },
        { "QUALCOMM Adreno(TM) 660", "adreno-old" },
        // the engine adds the version text where the name has no number
        { "QUALCOMM Adreno(TM), OpenCL 3.0 Adreno(TM) 830", "adreno-a8x" },
        { "QUALCOMM Adreno(TM), OpenCL 3.0 Adreno(TM) 740", "adreno-old" },
        { "QUALCOMM Adreno(TM)", "adreno-old" }, // not known to be a new one
        { "Intel(R) Iris(R) Xe Graphics", "other" },
        { "Intel(R) UHD Graphics 830", "other" }, // the number of another maker says nothing
    };
    for (const auto & c : chips) {
        const auto f = as_before({ std::string("  GPUOpenCL: ") + c.name + " (15258 MiB, 14234 MiB free)" });
        CHECK(f.cards.size() == 1);
        if (f.cards.size() == 1) {
            check_card(f.cards[0], "OpenCL", "GPUOpenCL", c.name, true, c.chip);
            CHECK(f.cards[0].usable && !aidev_plan::card_tested(f.cards[0]));
            CHECK(f.cards[0].mem_total == 15258 * MiB && f.cards[0].mem_free == 14234 * MiB);
        }
    }
    // the library gives every device the same name, and "-dev" takes the first one
    const auto two = as_before({
        "  GPUOpenCL: QUALCOMM Adreno(TM) 830 (15258 MiB, 14234 MiB free)",
        "  GPUOpenCL: QUALCOMM Adreno(TM) 740 (7000 MiB, 6900 MiB free)",
    });
    CHECK(two.cards.size() == 1 && two.cards[0].chip == "adreno-a8x");
}

static void test_rocm_and_sycl() {
    // one AMD card, listed by two libraries: two entries, because only one of them was ever run. that one comes first
    const auto amd = as_before({
        "  ROCm0: AMD Radeon RX 7900 XTX (24560 MiB, 24000 MiB free)",
        "  Vulkan0: AMD Radeon RX 7900 XTX (24560 MiB, 24100 MiB free)",
    }, { "  Vulkan0: AMD Radeon RX 7900 XTX (24560 MiB, 24100 MiB free)" });
    CHECK(amd.cards.size() == 2);
    if (amd.cards.size() == 2) {
        check_card(amd.cards[0], "Vulkan", "Vulkan0", "AMD Radeon RX 7900 XTX", false);
        check_card(amd.cards[1], "ROCm", "ROCm0", "AMD Radeon RX 7900 XTX", false);
        CHECK(aidev_plan::card_tested(amd.cards[0]) && !aidev_plan::card_tested(amd.cards[1]));
        CHECK(amd.cards[0].vendor == "amd" && amd.cards[1].vendor == "amd");
        CHECK(amd.cards[1].usable && amd.cards[1].mem_free == 24000 * MiB);
    }

    const auto arc = as_before({ "  SYCL0: Intel(R) Arc(TM) A770 Graphics (16256 MiB, 15800 MiB free)" });
    CHECK(arc.cards.size() == 1);
    if (arc.cards.size() == 1) {
        check_card(arc.cards[0], "SYCL", "SYCL0", "Intel(R) Arc(TM) A770 Graphics", false);
        CHECK(arc.cards[0].usable && !aidev_plan::card_tested(arc.cards[0]));
        CHECK_EQ_STR(arc.cards[0].vendor, "intel");
    }
    // built-in ones have the mark. a separate card comes first, also when it has less memory
    const auto both = as_before({
        "  SYCL0: Intel(R) Iris(R) Xe Graphics (29000 MiB, 28000 MiB free) [integrated]",
        "  SYCL1: Intel(R) Arc(TM) A770 Graphics (16256 MiB, 15800 MiB free)",
    });
    CHECK(both.cards.size() == 2);
    if (both.cards.size() == 2) {
        check_card(both.cards[0], "SYCL", "SYCL1", "Intel(R) Arc(TM) A770 Graphics", false);
        check_card(both.cards[1], "SYCL", "SYCL0", "Intel(R) Iris(R) Xe Graphics", true);
    }
}

static void test_openvino() {
    // one entry for each device it knows: the processor is no card
    const std::string cpu = "  OPENVINO0: GGML_OPENVINO_DEVICE=CPU (selected) - AMD EPYC 7763 64-Core Processor (16378 MiB, 13619 MiB free)";
    CHECK(as_before({ cpu }).cards.empty());

    const auto one = as_before({
        "  OPENVINO0: GGML_OPENVINO_DEVICE=CPU (selected) - Intel(R) Core(TM) Ultra 7 258V (32000 MiB, 20000 MiB free)",
        "  OPENVINO1: GGML_OPENVINO_DEVICE=GPU - Intel(R) Arc(TM) 140V GPU (16GB) (14500 MiB, 14500 MiB free) [integrated]",
        "  OPENVINO2: GGML_OPENVINO_DEVICE=NPU - Intel(R) AI Boost (16000 MiB, 16000 MiB free) [integrated]",
    });
    CHECK(one.cards.size() == 1);
    if (one.cards.size() == 1) {
        check_card(one.cards[0], "OpenVINO", "OPENVINO1", "Intel(R) Arc(TM) 140V GPU (16GB)", true, "", "GPU");
        CHECK(one.cards[0].mem_total == 14500 * MiB && one.cards[0].usable && !aidev_plan::card_tested(one.cards[0]));
        CHECK_EQ_STR(one.cards[0].vendor, "intel");
    }
    // two cards, one of them selected by hand
    const auto two = as_before({
        "  OPENVINO0: GGML_OPENVINO_DEVICE=CPU - Intel(R) Core(TM) i7-13700K (32000 MiB, 20000 MiB free) [integrated]",
        "  OPENVINO1: GGML_OPENVINO_DEVICE=GPU.0 - Intel(R) UHD Graphics 770 (iGPU) (14000 MiB, 14000 MiB free) [integrated]",
        "  OPENVINO2: GGML_OPENVINO_DEVICE=GPU.1 (selected) - Intel(R) Arc(TM) A770 Graphics (dGPU) (15900 MiB, 15900 MiB free)",
    });
    CHECK(two.cards.size() == 2);
    if (two.cards.size() == 2) {
        check_card(two.cards[0], "OpenVINO", "OPENVINO2", "Intel(R) Arc(TM) A770 Graphics (dGPU)", true, "", "GPU.1");
        check_card(two.cards[1], "OpenVINO", "OPENVINO1", "Intel(R) UHD Graphics 770 (iGPU)", true, "", "GPU.0");
    }
    // a line that does not say which setting selects the device cannot be used
    CHECK(as_before({ "  OPENVINO0: something else (14000 MiB, 14000 MiB free)" }).cards.empty());
}

static void test_built_in_graphics() {
    const std::string cuda  = "  CUDA0: NVIDIA GeForce RTX 3060 (12288 MiB, 11000 MiB free)";
    const std::string intel = "  Vulkan1: Intel(R) UHD Graphics 770 (32000 MiB, 30000 MiB free) [integrated]";
    const auto f = as_before({ cuda, intel }, { cuda });
    CHECK(f.cards.size() == 2);
    if (f.cards.size() == 2) {
        check_card(f.cards[0], "CUDA", "CUDA0", "NVIDIA GeForce RTX 3060", false);
        check_card(f.cards[1], "Vulkan", "Vulkan1", "Intel(R) UHD Graphics 770", true);
        CHECK(aidev_plan::card_tested(f.cards[0]) && !aidev_plan::card_tested(f.cards[1]));
        CHECK(f.cards[1].usable && f.cards[1].mem_total == 32000 * MiB);
    }
    // the same whatever the order of the list, and the NVIDIA card is still one card when it is listed twice
    const std::string twin = "  Vulkan0: NVIDIA GeForce RTX 3060 (12500 MiB, 11400 MiB free)";
    const auto g = as_before({ intel, twin, cuda }, { twin, cuda });
    CHECK(g.cards.size() == 2 && g.cards[0].dev_name == "CUDA0" && g.cards[1].dev_name == "Vulkan1");
    // a card of an untested library never takes the place of the NVIDIA card's second entry
    const std::string sycl = "  SYCL0: NVIDIA GeForce RTX 3060 (12288 MiB, 11000 MiB free)";
    const auto h = as_before({ sycl, cuda, twin }, { cuda, twin });
    CHECK(h.cards.size() == 2 && h.cards[0].dev_name == "CUDA0" && h.cards[1].dev_name == "SYCL0");

    // a card with its own memory that this build cannot use comes after everything that works
    auto odd = classify_card_probe({ "Available devices:", cuda, intel }, false, 0);
    odd.unusable_devices = { "CUDA0" };
    const auto o = facts_of(odd);
    CHECK(o.cards.size() == 2 && o.cards[0].dev_name == "Vulkan1" && o.cards[1].dev_name == "CUDA0" && !o.cards[1].usable);

    // an NVIDIA chip that shares the RAM is no card of v1.2.6 either
    const auto chip = as_before({ "  CUDA0: NVIDIA RTX 2000 Ada Generation (60000 MiB, 58000 MiB free) [integrated]" });
    CHECK(chip.cards.size() == 1 && chip.cards[0].backend == "CUDA" && chip.cards[0].shared_memory && !aidev_plan::card_tested(chip.cards[0]));

    // the line without "[integrated]" that a talkative engine explains with "uma: 1"
    const auto uma = classify_card_probe({
        "ggml_vulkan: 0 = AMD Radeon(TM) 780M Graphics (AMD proprietary driver) | uma: 1 | fp16: 1 | warp size: 64",
        "Available devices:",
        "  Vulkan0: AMD Radeon(TM) 780M Graphics (24576 MiB, 24000 MiB free)",
    }, false, 0);
    CHECK(uma.gpus.empty() && uma.other_gpus.size() == 1 && uma.other_gpus[0].shared_memory);

    // nothing but names of card libraries counts
    CHECK(parse_other_devices({ "Available devices:", "  CPU: a processor (1 MiB, 1 MiB free)", "  RPC0: x (1 MiB, 1 MiB free)",
                                "  ROCm: no number (1 MiB, 1 MiB free)", "  MTL0: no memory", "  xSYCL0: x (1 MiB, 1 MiB free)" }).empty());
    CHECK(parse_other_devices({ "  MTL0: Apple M4 (1 MiB, 1 MiB free)" }).empty()); // before the header it is a log line
}

// an NVIDIA card is in the PC and the list does not have it
static void test_nvidia_with_other_libraries() {
    const lines_t rocm = { "Available devices:", "  ROCm0: AMD Radeon RX 7900 XTX (24560 MiB, 24000 MiB free)" };
    // a download without a CUDA part: nothing is wrong, and no driver update would change anything
    const auto p = classify_card_probe(rocm, false, 0, context(1, false));
    CHECK(p.state == probe_state::ok && p.gpus.empty() && p.other_gpus.size() == 1);
    CHECK_EQ_STR(p.message, "");
    // with a CUDA part the driver may be the reason, and the other card can be used all the same
    const auto q = classify_card_probe(rocm, false, 0, context(1, true));
    CHECK(q.state == probe_state::ok && q.other_gpus.size() == 1);
    CHECK(has(q.message, "Update the graphics driver"));
    // built-in graphics alone: the answer of v1.2.6 for the PCs it knew
    const auto igpu = classify_card_probe({ "Available devices:",
                                            "  Vulkan0: Intel(R) UHD Graphics 770 (16273 MiB, 16000 MiB free) [integrated]" },
                                          false, 0, context(1, true));
    CHECK(igpu.state == probe_state::failed && igpu.gpus.empty() && igpu.other_gpus.empty());
    CHECK(has(igpu.message, "Update the graphics driver"));
    CHECK(facts_of(igpu).cards.empty());
}

// a library that ends the program while it looks for its card, or that prints nothing: "could not check", with the
// processor as the only place. never "no card found", and never a card out of half a list
static void test_card_check_that_dies() {
    const auto ran = [](const lines_t & lines, int exit_code, bool timed_out) {
        return [=](bool) {
            probe_run r;
            r.lines     = lines;
            r.exit_code = exit_code;
            r.timed_out = timed_out;
            return r;
        };
    };
    const lines_t mac = { "Available devices:", "  MTL0: Apple M4 Pro (49152 MiB, 49151 MiB free)" };
    const struct {
        lines_t lines;
        int     exit_code;
        bool    timed_out;
    } runs[] = {
        { {}, 1, false },                    // no output and exit code 1: a card library ended the program while it loaded
        { {}, 0, false },                    // no output, and it says all is well
        { {}, 134, false },                  // the program ended itself (Linux, Mac)
        { {}, (int) 0xC0000005u, false },    // the same in Windows
        { {}, (int) 0xC0000135u, false },    // a library file is missing (Windows)
        { { "ggml_metal_init: picking default device", "libc++abi: terminating" }, 134, false },
        { { "Available devices:" }, 134, false }, // it died before the first card
        { mac, -1, true },                   // it hung: also what it listed is not trusted
    };
    for (const auto & r : runs) {
        const card_probe p = check_cards(ran(r.lines, r.exit_code, r.timed_out), false, context(-1, false));
        CHECK(p.state == (r.timed_out ? probe_state::timed_out : probe_state::failed));
        CHECK(p.gpus.empty() && p.other_gpus.empty());
        CHECK(has(p.message, "Could not check the graphics card. ") && has(p.message, "--where cpu") && plain_ascii(p.message));

        auto f = facts_of(p);
        CHECK(f.card_probe == p.state && f.cards.empty() && f.card_message == p.message);
        f.ram_total = 64ull << 30;
        f.ram_free  = 60ull << 30;
        f.cores     = 12;
        f.logical   = 24;
        const auto places = aidev_plan::possible_places(f);
        CHECK(places.size() == 1 && places[0] == aidev_plan::place::cpu);
    }
    // it died after the whole list was out: the cards count, as for the cards of v1.2.6
    const card_probe late = check_cards(ran(mac, 134, false), false, context(-1, false));
    CHECK(late.state == probe_state::ok && late.other_gpus.size() == 1);
}

// what other programs hold of a card is counted for memory of a card's own. built-in graphics use the RAM
static void test_shared_memory_and_the_counter() {
    const std::string cuda  = "  CUDA0: NVIDIA GeForce RTX 3060 (12287 MiB, 11247 MiB free)";
    const std::string intel = "  Vulkan1: Intel(R) UHD Graphics 770 (32000 MiB, 30000 MiB free) [integrated]";
    auto       f   = windows_facts({ "Available devices:", cuda, intel });
    auto       old = windows_facts({ "Available devices:", cuda });
    const auto m   = one_card_reading(7000);
    CHECK(has_card_memory(f) && has_card_memory(old));
    const auto log = apply_system_memory(f, m), old_log = apply_system_memory(old, m);
    CHECK(log == old_log); // the same lines, and none about the built-in graphics
    CHECK(f.cards.size() == 2 && old.cards.size() == 1);
    if (f.cards.size() == 2 && old.cards.size() == 1) {
        CHECK(f.cards[0].mem_free == old.cards[0].mem_free && f.cards[0].mem_free < 11247 * MiB);
        CHECK(f.cards[1].mem_free == 30000 * MiB);
    }
    // built-in graphics alone: nothing to ask the counter for, as when there was no card
    auto alone = windows_facts({ "Available devices:", intel });
    CHECK(alone.cards.size() == 1 && !has_card_memory(alone));
    CHECK(!has_card_memory(windows_facts({ "Available devices:", "  (none)" })));
    apply_system_memory(alone, m);
    CHECK(alone.cards[0].mem_free == 30000 * MiB);
}

int main() {
    test_counter_instance();
    test_card_memory_one_card();
    test_card_memory_recorded();
    test_card_memory_kept();
    test_card_memory_two_cards();
    test_card_memory_other_makers();
    test_system_memory_facts();
    test_read_in_time();
    test_read_system_memory();
    test_series_and_vendor();
    test_one_card();
    test_two_cards();
    test_old_series();
    test_not_built_for();
    test_older_than_the_build();
    test_no_card();
    test_failed_and_hung();
    test_old_driver();
    test_make_pc_facts();
    test_linux_text();
    test_downloads();
    test_check_cards();
    test_bytes_present();
    test_read_offsets();
    test_metal();
    test_opencl();
    test_rocm_and_sycl();
    test_openvino();
    test_built_in_graphics();
    test_nvidia_with_other_libraries();
    test_card_check_that_dies();
    test_shared_memory_and_the_counter();
    return test_summary("test-aidevgen-launcher-detect");
}
