// aidevgenengine: use --numa distribute by itself on Linux machines with several CPU memory nodes
// (dual-socket servers and the like), when the user has not chosen a placement of their own.
// AIDEV_AUTO_NUMA=0 turns it off.
#pragma once

#include "common.h"

#include <string>
#include <vector>

struct aidev_numa_facts {
    int  cpu_nodes  = 0;     // memory nodes that have at least one CPU
    int  bare_nodes = 0;     // memory nodes without a CPU (CXL memory, some accelerators)
    bool restricted = false; // this process may not use every CPU of those nodes (taskset, numactl, container)
    bool policy_set = false; // a memory policy is already in force (numactl)
};

// Reads <node_dir>/node0, node1, ... in the same contiguous numbering ggml_numa_init() walks.
aidev_numa_facts aidev_numa_read(const std::string & node_dir, const std::vector<int> & allowed_cpus, bool policy_set);

// Empty when automatic NUMA placement should be used, otherwise the reason it should not.
std::string aidev_numa_skip_reason(const aidev_numa_facts & facts, bool user_chose_numa, bool user_chose_cpus, const char * env);

// Sets `numa` to distribute when the machine qualifies, and arms aidev_numa_load_scope.
// Call it once, before llama_numa_init(). Linux only, a no-op elsewhere.
void aidev_numa_auto(ggml_numa_strategy & numa, bool user_chose_cpus);
void aidev_numa_auto(common_params & params);

// Hold one while loading a model. After aidev_numa_auto() chose distribute, memory allocated by this thread is
// interleaved across the CPU nodes, so that weights which are copied or repacked do not all land on one node.
// The previous (default) policy comes back at the end: later buffers stay local to the thread that uses them,
// and nothing is inherited by processes started afterwards (server router mode).
struct aidev_numa_load_scope {
    aidev_numa_load_scope();
    ~aidev_numa_load_scope();

    aidev_numa_load_scope(const aidev_numa_load_scope &) = delete;
    aidev_numa_load_scope & operator=(const aidev_numa_load_scope &) = delete;

private:
    bool active = false;
};
