#include "aidev-numa.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>

#if defined(__gnu_linux__)
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

// "0-13,28-41" -> the CPU numbers
static std::vector<int> parse_cpu_list(const std::string & text) {
    std::vector<int> cpus;
    const char * p = text.c_str();
    while (*p >= '0' && *p <= '9') {
        char * end = nullptr;
        const long first = strtol(p, &end, 10);
        long last = first;
        if (*end == '-') {
            last = strtol(end + 1, &end, 10);
        }
        for (long c = first; c <= last; ++c) {
            cpus.push_back((int) c);
        }
        p = *end == ',' ? end + 1 : end;
    }
    return cpus;
}

aidev_numa_facts aidev_numa_read(const std::string & node_dir, const std::vector<int> & allowed_cpus, bool policy_set) {
    aidev_numa_facts facts;
    facts.policy_set = policy_set;

    const std::set<int> allowed(allowed_cpus.begin(), allowed_cpus.end());
    for (int node = 0; node < 1024; ++node) {
        std::ifstream file(node_dir + "/node" + std::to_string(node) + "/cpulist");
        if (!file) {
            break;
        }
        std::string line;
        std::getline(file, line);
        const std::vector<int> cpus = parse_cpu_list(line);
        if (cpus.empty()) {
            facts.bare_nodes++;
            continue;
        }
        facts.cpu_nodes++;
        for (int cpu : cpus) {
            if (!allowed.count(cpu)) {
                facts.restricted = true;
            }
        }
    }
    return facts;
}

std::string aidev_numa_skip_reason(const aidev_numa_facts & facts, bool user_chose_numa, bool user_chose_cpus, const char * env) {
    if (env && strcmp(env, "0") == 0) {
        return "AIDEV_AUTO_NUMA=0";
    }
    if (user_chose_numa) {
        return "--numa was given";
    }
    if (user_chose_cpus) {
        return "a CPU mask or range was given";
    }
    if (facts.cpu_nodes < 2) {
        return "one CPU memory node";
    }
    if (facts.bare_nodes > 0) {
        // distribute assigns threads to every node in turn, and these have no CPU to run them on
        return "a memory node without CPUs";
    }
    if (facts.restricted) {
        return "this process is limited to some of the CPUs";
    }
    if (facts.policy_set) {
        return "a memory policy is already set";
    }
    return "";
}

// the same condition as ggml_numa_init(): elsewhere distribute does nothing
#if defined(__gnu_linux__)

// values from <linux/mempolicy.h>, used through syscall() so that libnuma is not needed
static constexpr int AIDEV_MPOL_DEFAULT    = 0;
static constexpr int AIDEV_MPOL_INTERLEAVE = 3;

static int aidev_interleave_nodes = 0; // set once by aidev_numa_auto(), read by aidev_numa_load_scope

void aidev_numa_auto(ggml_numa_strategy & numa, bool user_chose_cpus) {
    std::vector<int> allowed;
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) != 0) {
        return; // cannot tell what the user allows: leave everything as it is
    }
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (CPU_ISSET(cpu, &set)) {
            allowed.push_back(cpu);
        }
    }

    int mode = AIDEV_MPOL_DEFAULT;
    // containers may refuse this call; then nothing is known to be set
    const bool policy_set = syscall(SYS_get_mempolicy, &mode, nullptr, 0, nullptr, 0) == 0 && mode != AIDEV_MPOL_DEFAULT;

    const aidev_numa_facts facts = aidev_numa_read("/sys/devices/system/node", allowed, policy_set);
    const std::string skip = aidev_numa_skip_reason(facts, numa != GGML_NUMA_STRATEGY_DISABLED, user_chose_cpus,
                                                    getenv("AIDEV_AUTO_NUMA"));
    if (!skip.empty()) {
        return;
    }

    numa = GGML_NUMA_STRATEGY_DISTRIBUTE;
    aidev_interleave_nodes = facts.cpu_nodes;
    fprintf(stderr, "aidev: %d CPU memory nodes: using --numa distribute. AIDEV_AUTO_NUMA=0 turns this off.\n",
            facts.cpu_nodes);
}

aidev_numa_load_scope::aidev_numa_load_scope() {
    if (aidev_interleave_nodes < 2) {
        return;
    }
    unsigned long nodes[16] = {};
    const int bits = 8 * sizeof(unsigned long);
    for (int node = 0; node < aidev_interleave_nodes && node < 16 * bits; ++node) {
        nodes[node / bits] |= 1UL << (node % bits);
    }
    active = syscall(SYS_set_mempolicy, AIDEV_MPOL_INTERLEAVE, nodes, sizeof(nodes) * 8) == 0;
    if (!active) {
        fprintf(stderr, "aidev: NUMA: memory could not be spread across the nodes "
                        "(in a container, run it under numactl --interleave=all or allow SYS_NICE).\n");
    }
}

aidev_numa_load_scope::~aidev_numa_load_scope() {
    if (active) {
        syscall(SYS_set_mempolicy, AIDEV_MPOL_DEFAULT, nullptr, 0);
    }
}

#else

void aidev_numa_auto(ggml_numa_strategy &, bool) {}

aidev_numa_load_scope::aidev_numa_load_scope() = default;

aidev_numa_load_scope::~aidev_numa_load_scope() = default;

#endif

void aidev_numa_auto(common_params & params) {
    aidev_numa_auto(params.numa, params.cpuparams.mask_valid || params.cpuparams_batch.mask_valid);
}
