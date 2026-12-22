// Tests for common/aidev-numa.{h,cpp}: the node reading and the decision, on made-up /sys trees.
// No real NUMA machine is needed.
#include "aidev-numa.h"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

static int g_fail = 0;

#define CHECK(cond) do { \
    if (!(cond)) { printf("%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); g_fail++; } \
} while (0)

namespace fs = std::filesystem;

static std::string make_nodes(const std::string & name, const std::vector<std::string> & cpulists) {
    const fs::path root = fs::temp_directory_path() / ("aidev-numa-test-" + name);
    fs::remove_all(root);
    for (size_t i = 0; i < cpulists.size(); ++i) {
        const fs::path node = root / ("node" + std::to_string(i));
        fs::create_directories(node);
        std::ofstream(node / "cpulist") << cpulists[i] << "\n";
    }
    fs::create_directories(root);
    return root.string();
}

static std::vector<int> range(int first, int last) {
    std::vector<int> cpus;
    for (int c = first; c <= last; ++c) {
        cpus.push_back(c);
    }
    return cpus;
}

static std::string reason(const aidev_numa_facts & facts) {
    return aidev_numa_skip_reason(facts, false, false, nullptr);
}

int main() {
    // the reporter's shape: 2 x 14 cores with hyper-threading, the lists interleaved as Linux prints them
    const std::string dual = make_nodes("dual", { "0-13,28-41", "14-27,42-55" });
    aidev_numa_facts facts = aidev_numa_read(dual, range(0, 55), false);
    CHECK(facts.cpu_nodes == 2 && facts.bare_nodes == 0 && !facts.restricted && !facts.policy_set);
    CHECK(reason(facts).empty());

    // the user's own choices always win
    CHECK(aidev_numa_skip_reason(facts, true,  false, nullptr) == "--numa was given");
    CHECK(aidev_numa_skip_reason(facts, false, true,  nullptr) == "a CPU mask or range was given");
    CHECK(aidev_numa_skip_reason(facts, false, false, "0")     == "AIDEV_AUTO_NUMA=0");
    CHECK(aidev_numa_skip_reason(facts, false, false, "1").empty());

    // taskset / numactl --cpunodebind / a container limited to one socket
    CHECK(reason(aidev_numa_read(dual, range(0, 13), false)) == "this process is limited to some of the CPUs");
    // the very last CPU missing still counts
    CHECK(aidev_numa_read(dual, range(0, 54), false).restricted);
    // numactl --interleave=all / --membind
    CHECK(reason(aidev_numa_read(dual, range(0, 55), true)) == "a memory policy is already set");

    // an ordinary desktop
    CHECK(reason(aidev_numa_read(make_nodes("one", { "0-23" }), range(0, 23), false)) == "one CPU memory node");
    // no /sys node tree at all
    CHECK(reason(aidev_numa_read(make_nodes("none", {}), range(0, 7), false)) == "one CPU memory node");
    // a CXL or accelerator memory node with no CPUs
    facts = aidev_numa_read(make_nodes("bare", { "0-7", "8-15", "" }), range(0, 15), false);
    CHECK(facts.cpu_nodes == 2 && facts.bare_nodes == 1);
    CHECK(reason(facts) == "a memory node without CPUs");
    // single-CPU entries and four nodes (EPYC in NPS4)
    facts = aidev_numa_read(make_nodes("nps4", { "0,4", "1,5", "2,6", "3,7" }), range(0, 7), false);
    CHECK(facts.cpu_nodes == 4 && !facts.restricted);
    CHECK(reason(facts).empty());

    printf(g_fail ? "test-aidev-numa: %d checks FAILED\n" : "test-aidev-numa: all checks passed\n", g_fail);
    return g_fail ? 1 : 0;
}
