// v1.2.6 tests: the launcher inside a container. /proc/meminfo and /proc/cpuinfo show the host there, so the cgroup
// limits are read too (tools/aidevgen-launcher/launcher-detect.cpp). made-up cgroup folders: no container needed.
// standalone build, from the repository root: compile this file together with the plan's .cpp files
// (common/aidev-plan-*.cpp) and the launcher's pure .cpp files (tools/aidevgen-launcher/launcher-*.cpp except
// launcher-main.cpp), with -I common -I tools/aidevgen-launcher -I tests

#include "aidev-plan.h"
#include "launcher-detect.h"
#include "launcher-json.h"
#include "aidev-plan-test.h"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace fs = std::filesystem;

using aidev_plan::GiB;

typedef std::map<std::string, std::string> files_t; // path under the cgroup folder -> text

// a made-up cgroup folder, removed again at the end
struct cgroup_dir {
    fs::path path;
    explicit cgroup_dir(const files_t & files) {
        static int n = 0;
        path = fs::temp_directory_path() /
               ("aidev-cgroup-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) +
                "-" + std::to_string(++n));
        fs::create_directories(path);
        for (const auto & f : files) {
            const fs::path p = path / f.first;
            fs::create_directories(p.parent_path());
            std::ofstream(p, std::ios::binary) << f.second;
        }
    }
    ~cgroup_dir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

static container_limits limits_of(const files_t & files) {
    const cgroup_dir dir(files);
    return read_container_limits(dir.path.string());
}

static bool no_limit(const container_limits & l) {
    return l.mem_bytes == 0 && l.quota_cpus == 0 && l.cpus.empty();
}

static void test_read_version_2() {
    CHECK(limits_of({ { "memory.max", "max\n" } }).mem_bytes == 0);

    const container_limits l = limits_of({ { "memory.max", "24224202752\n" } });
    CHECK(l.mem_bytes == 24224202752ull);
    char text[32];
    snprintf(text, sizeof(text), "%.1f", (double) l.mem_bytes / (double) GiB);
    CHECK_EQ_STR(text, "22.6");

    CHECK(limits_of({ { "cpu.max", "768000 100000\n" } }).quota_cpus == 7);
    CHECK(limits_of({ { "cpu.max", "max 100000\n" } }).quota_cpus == 0);
    CHECK(limits_of({ { "cpu.max", "400000 100000\n" } }).quota_cpus == 4);
    // less than one processor: 1, never 0 (0 means no limit)
    CHECK(limits_of({ { "cpu.max", "50000 100000\n" } }).quota_cpus == 1);

    const container_limits set = limits_of({ { "cpuset.cpus.effective", "0-3,8-11\n" } });
    CHECK(set.cpus.size() == 8);
    CHECK((set.cpus == std::vector<int>{ 0, 1, 2, 3, 8, 9, 10, 11 }));
}

static void test_read_version_1() {
    CHECK(limits_of({ { "memory/memory.limit_in_bytes", "17179869184\n" } }).mem_bytes == 16 * GiB);

    CHECK(limits_of({ { "cpu/cpu.cfs_quota_us", "-1\n" }, { "cpu/cpu.cfs_period_us", "100000\n" } }).quota_cpus == 0);
    CHECK(limits_of({ { "cpu/cpu.cfs_quota_us", "960000\n" }, { "cpu/cpu.cfs_period_us", "100000\n" } }).quota_cpus == 9);
    CHECK(limits_of({ { "cpu/cpu.cfs_quota_us", "400000\n" }, { "cpu/cpu.cfs_period_us", "100000\n" } }).quota_cpus == 4);
    CHECK(limits_of({ { "cpu/cpu.cfs_quota_us", "1000\n" }, { "cpu/cpu.cfs_period_us", "100000\n" } }).quota_cpus == 1);

    // docker --cpuset-cpus with the older layout
    CHECK(limits_of({ { "cpuset/cpuset.effective_cpus", "0-3\n" } }).cpus.size() == 4);
    CHECK(limits_of({ { "cpuset/cpuset.cpus", "0-1\n" } }).cpus.size() == 2);
    CHECK(limits_of({ { "cpuset/cpuset.effective_cpus", "0-3\n" }, { "cpuset/cpuset.cpus", "0-7\n" } }).cpus.size() == 4);

    // the newer files win where both are there
    CHECK(limits_of({ { "memory.max", "max\n" }, { "memory/memory.limit_in_bytes", "8589934592\n" } }).mem_bytes == 0);
    CHECK(limits_of({ { "cpu.max", "max 100000\n" }, { "cpu/cpu.cfs_quota_us", "400000\n" },
                      { "cpu/cpu.cfs_period_us", "100000\n" } }).quota_cpus == 0);
}

static void test_read_missing_and_garbage() {
    CHECK(no_limit(limits_of({})));
    CHECK(no_limit(read_container_limits((fs::temp_directory_path() / "aidev-no-such-folder" / "x").string())));

    CHECK(no_limit(limits_of({ { "memory.max", "banana\n" }, { "cpu.max", "x y\n" }, { "cpuset.cpus.effective", "3-1,,\n" } })));
    CHECK(no_limit(limits_of({ { "memory.max", "" }, { "cpu.max", "" }, { "cpuset.cpus.effective", "\n" } })));
    CHECK(no_limit(limits_of({ { "memory/memory.limit_in_bytes", "12abc\n" }, { "cpu/cpu.cfs_quota_us", "abc\n" },
                               { "cpu/cpu.cfs_period_us", "100000\n" }, { "cpuset/cpuset.cpus", "none\n" } })));
    CHECK(limits_of({ { "memory.max", "999999999999999999999999999999\n" } }).mem_bytes == 0);
    CHECK(limits_of({ { "cpu.max", "100000 0\n" } }).quota_cpus == 0);
    CHECK(limits_of({ { "cpu.max", "100000\n" } }).quota_cpus == 0);
    CHECK(limits_of({ { "cpu/cpu.cfs_quota_us", "400000\n" } }).quota_cpus == 0); // no period
}

// a host with 64 GiB and 12 cores of two logical processors each (0 and 1 are one core, 2 and 3 the next, ...)
static hw_info host_pc() {
    hw_info hw;
    hw.ram_bytes      = 64 * GiB;
    hw.physical_cores = 12;
    hw.logical_cores  = 24;
    hw.smt            = true;
    return hw;
}

static std::vector<int> first_cpus(int n) {
    std::vector<int> out;
    for (int i = 0; i < n; ++i) {
        out.push_back(i);
    }
    return out;
}

static std::vector<linux_cpu_info> host_topology() {
    std::vector<linux_cpu_info> out;
    for (int i = 0; i < 24; ++i) {
        linux_cpu_info c;
        c.cpu     = i;
        c.core_id = i / 2;
        out.push_back(c);
    }
    return out;
}

static hw_info applied(const container_limits & l, const std::vector<linux_cpu_info> & topology = host_topology(),
                       hw_info hw = host_pc()) {
    apply_container_limits(hw, l, first_cpus(24), topology);
    return hw;
}

static container_limits mem_limit(uint64_t bytes) {
    container_limits l;
    l.mem_bytes = bytes;
    return l;
}

static container_limits cpu_limit(int quota, const std::vector<int> & cpus = {}) {
    container_limits l;
    l.quota_cpus = quota;
    l.cpus       = cpus;
    return l;
}

static bool unchanged(const hw_info & hw) {
    return hw.ram_bytes == 64 * GiB && hw.physical_cores == 12 && hw.logical_cores == 24 && hw.smt &&
           hw.ram_host_bytes == 0 && hw.cores_host == 0;
}

static void test_apply_memory() {
    CHECK(unchanged(applied(container_limits())));

    hw_info hw = applied(mem_limit(16 * GiB));
    CHECK(hw.ram_bytes == 16 * GiB && hw.ram_host_bytes == 64 * GiB);
    CHECK(hw.physical_cores == 12 && hw.cores_host == 12 && hw.logical_cores == 24);

    // a limit at or above the host's RAM says nothing: the older layout writes a huge number for "no limit"
    CHECK(unchanged(applied(mem_limit(128 * GiB))));
    CHECK(unchanged(applied(mem_limit(64 * GiB))));
    CHECK(unchanged(applied(mem_limit(9223372036854771712ull))));
}

static void test_apply_cpus() {
    // CPU time only: the threads may run on any core, so up to that many cores
    hw_info hw = applied(cpu_limit(4));
    CHECK(hw.physical_cores == 4 && hw.logical_cores == 4 && !hw.smt);
    CHECK(hw.cores_host == 12 && hw.ram_host_bytes == 64 * GiB && hw.ram_bytes == 64 * GiB);

    // more than the cores: the cores stay
    hw = applied(cpu_limit(16));
    CHECK(hw.physical_cores == 12 && hw.logical_cores == 16 && hw.smt);
    CHECK(hw.cores_host == 0 && hw.ram_host_bytes == 0);
    CHECK(unchanged(applied(cpu_limit(64))));

    // an allowed set counts the cores it covers: 0-3 are two cores, 0,2,4,6 are four
    hw = applied(cpu_limit(0, { 0, 1, 2, 3 }));
    CHECK(hw.physical_cores == 2 && hw.logical_cores == 4 && hw.smt && hw.cores_host == 12);
    hw = applied(cpu_limit(0, { 0, 2, 4, 6 }));
    CHECK(hw.physical_cores == 4 && hw.logical_cores == 4 && !hw.smt);
    CHECK(applied(cpu_limit(0, { 0, 1, 2, 3, 8, 9, 10, 11 })).physical_cores == 4);
    CHECK(unchanged(applied(cpu_limit(0, first_cpus(24)))));
    CHECK(unchanged(applied(cpu_limit(0, first_cpus(64))))); // a set wider than what is online

    // topology not known: the allowed logical processors, never more than the cores
    CHECK(applied(cpu_limit(0, { 0, 1, 2, 3, 8, 9, 10, 11 }), {}).physical_cores == 8);
    CHECK(applied(cpu_limit(0, first_cpus(16)), {}).physical_cores == 12);
    // a topology that does not add up to the host's cores (some virtual machines) is not used
    std::vector<linux_cpu_info> broken = host_topology();
    for (auto & c : broken) {
        c.core_id = 0;
    }
    CHECK(applied(cpu_limit(0, { 0, 1, 2, 3, 8, 9, 10, 11 }), broken).physical_cores == 8);

    // both: the smaller one
    CHECK(applied(cpu_limit(6, first_cpus(8))).physical_cores == 4);
    CHECK(applied(cpu_limit(6, first_cpus(8))).logical_cores == 6);
    CHECK(applied(cpu_limit(3, first_cpus(8))).physical_cores == 3);

    // cores not measured: logical / 2 with two threads per core, as the launcher counts them elsewhere
    hw_info unknown        = host_pc();
    unknown.physical_cores = 0;
    CHECK(applied(cpu_limit(4), {}, unknown).physical_cores == 4);
    hw = applied(cpu_limit(20), {}, unknown);
    CHECK(hw.physical_cores == 12 && hw.cores_host == 0 && hw.logical_cores == 20); // still 12, not 20 / 2
}

// LXC with lxcfs --enable-cfs shows the processors 0..n-1 as online while the allowed set still holds the host's
// numbers. a set that names a processor which is not online says nothing about the cores here
static void test_apply_other_numbering() {
    hw_info small        = host_pc();
    small.physical_cores = 4;
    small.logical_cores  = 4;
    small.smt            = false;
    const auto in_lxc = [&](const container_limits & l) {
        hw_info out = small;
        apply_container_limits(out, l, first_cpus(4), {});
        return out;
    };
    const auto kept = [](const hw_info & hw) {
        return hw.physical_cores == 4 && hw.logical_cores == 4 && !hw.smt && hw.cores_host == 0 && hw.ram_host_bytes == 0;
    };

    CHECK(kept(in_lxc(cpu_limit(0, { 3, 7, 11, 19 })))); // one number is online by chance
    CHECK(kept(in_lxc(cpu_limit(0, { 8, 9 }))));         // none is

    // the CPU time still counts
    const hw_info hw = in_lxc(cpu_limit(2, { 3, 7, 11, 19 }));
    CHECK(hw.physical_cores == 2 && hw.logical_cores == 2 && hw.cores_host == 4);

    // half of the numbers match: 8-23 where 0-15 are online
    hw_info wide        = host_pc();
    wide.physical_cores = 8;
    wide.logical_cores  = 16;
    std::vector<int> set;
    for (int i = 8; i < 24; ++i) {
        set.push_back(i);
    }
    apply_container_limits(wide, cpu_limit(0, set), first_cpus(16), host_topology());
    CHECK(wide.physical_cores == 8 && wide.logical_cores == 16 && wide.cores_host == 0);
}

// 8 fast cores of two logical processors (0-15) and 8 small ones (16-23)
static std::vector<linux_cpu_info> hybrid_topology() {
    std::vector<linux_cpu_info> out;
    for (int i = 0; i < 24; ++i) {
        linux_cpu_info c;
        c.cpu      = i;
        c.core_id  = i < 16 ? i / 2 : i - 8;
        c.capacity = i < 16 ? 2 : 1;
        out.push_back(c);
    }
    return out;
}

static hw_info hybrid_pc() {
    hw_info hw        = host_pc();
    hw.physical_cores = 16;
    hw.perf_cores     = 8;
    hw.perf_core_mask = "0xffff";
    return hw;
}

static void test_apply_hybrid() {
    // no more fast cores than cores
    hw_info hw = applied(cpu_limit(4), hybrid_topology(), hybrid_pc());
    CHECK(hw.physical_cores == 4 && hw.perf_cores == 4);
    CHECK_EQ_STR(hw.perf_core_mask, "0xffff");

    // the mask may only name allowed processors
    std::vector<int> half = first_cpus(8);
    for (int i = 16; i < 24; ++i) {
        half.push_back(i);
    }
    hw = applied(cpu_limit(0, half), hybrid_topology(), hybrid_pc());
    CHECK(hw.physical_cores == 12 && hw.perf_cores == 4);
    CHECK_EQ_STR(hw.perf_core_mask, "0xff");

    hw = applied(cpu_limit(0, { 16, 17, 18, 19 }), hybrid_topology(), hybrid_pc());
    CHECK(hw.physical_cores == 4 && hw.perf_cores == 0);
    CHECK_EQ_STR(hw.perf_core_mask, "");

    // a memory limit alone leaves the split alone
    hw = applied(mem_limit(16 * GiB), hybrid_topology(), hybrid_pc());
    CHECK(hw.perf_cores == 8);
    CHECK_EQ_STR(hw.perf_core_mask, "0xffff");
}

static void test_facts_and_json() {
    const aidev_plan::pc_facts plain = make_pc_facts(host_pc(), card_probe(), 0, 0, 0, false);
    CHECK(plain.ram_host == 0 && plain.cores_host == 0);
    // an ordinary PC: the same bytes as before
    CHECK_EQ_STR(json_pc(plain), "{\"ram_gb\":64,\"cores\":12,\"drive\":\"unknown\",\"cards\":[]}");

    container_limits l = mem_limit(16 * GiB);
    l.quota_cpus       = 4;
    const aidev_plan::pc_facts f = make_pc_facts(applied(l), card_probe(), 0, 0, 0, false);
    CHECK(f.ram_total == 16 * GiB && f.cores == 4 && f.logical == 4);
    CHECK(f.ram_host == 64 * GiB && f.cores_host == 12);
    CHECK_EQ_STR(json_pc(f), "{\"ram_gb\":16,\"cores\":4,\"drive\":\"unknown\",\"cards\":[],"
                             "\"ram_host_gb\":64,\"cores_host\":12}");
}

int main() {
    test_read_version_2();
    test_read_version_1();
    test_read_missing_and_garbage();
    test_apply_memory();
    test_apply_cpus();
    test_apply_other_numbering();
    test_apply_hybrid();
    test_facts_and_json();
    return test_summary("test-aidev-container-limits");
}
