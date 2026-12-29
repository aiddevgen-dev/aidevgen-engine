#pragma once

// aidevgen launcher v1.2.4: the facts of the PC for the plan (common/aidev-plan.h), the pure part.
// the OS calls stay in launcher-main.cpp; everything here is testable with recorded outputs
// (tests/test-aidevgen-launcher-detect.cpp).

#include "aidev-plan.h"
#include "launcher-core.h"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

// the graphics card check is stopped after this long. the first check after unzipping took 26 s on the test PC
// (RTX 3060, about 1 GB of CUDA libraries read and scanned once), later ones 0.4 s
constexpr int CARD_CHECK_LIMIT_MS = 90000;

// the short read test of the drive: pieces about the size of one expert, spread over a model file. measured on
// the test PC: 64 spread pieces (36 ms) gave the speed of the long run within 10%
constexpr uint64_t READ_TEST_PIECE_BYTES = 1024 * 1024;
constexpr int      READ_TEST_PIECES      = 64;
constexpr int      READ_TEST_LIMIT_MS    = 1000;

// "NVIDIA GeForce RTX 3060" -> 30, "GeForce GTX 1050 Ti" -> 10, "GTX 1660 SUPER" -> 16, "RTX 5090" -> 50,
// "RTX A4000" / "Quadro ..." / anything else -> 0
int         nvidia_series_from_name(const std::string & description);
// "nvidia" | "amd" | "intel" | ""
std::string card_vendor_from_name(const std::string & description);

// what one run of `llama-server --list-devices` told us
struct card_probe {
    aidev_plan::probe_state   state = aidev_plan::probe_state::not_run;
    std::vector<hw_info::gpu> gpus;     // as parse_list_devices() gives them (integrated cards left out)
    std::vector<hw_info::gpu> other_gpus; // v1.2.7: the rest of the list, as parse_other_devices() gives it
    std::string               message;  // one plain sentence for the user; "" = nothing to say
    std::vector<std::string>  unusable_devices; // "-dev" names the output says this build cannot use
};

// what the launcher knows about the PC and the download besides the probe's own lines
struct probe_context {
    int  nvidia_card = -1;    // 1: the system itself reports an NVIDIA graphics card, 0: none, -1: not known
    bool cuda_part   = false; // the CUDA part (ggml-cuda) is there next to llama-server
};

// lines = the probe's whole output (stdout and stderr merged). timed_out = it hung and was stopped.
// exit_code = the process exit code (ignored when timed_out). a driver that is too old gives
// state failed and a message that says to update the graphics driver, never "no card found".
card_probe classify_card_probe(const std::vector<std::string> & lines, bool timed_out, long long exit_code);
// the same, with what else is known. the release build of the engine says nothing when its CUDA part cannot
// load at all, so the output alone can miss an old driver
card_probe classify_card_probe(const std::vector<std::string> & lines, bool timed_out, long long exit_code,
                               const probe_context & context);

// one run of the card check, as it ended
struct probe_run {
    std::vector<std::string> lines;
    bool                     timed_out = false;
    long long                exit_code = 0;
};
// the names of the cards that the engine's own test refuses, from the line it prints for them
std::vector<std::string> refused_card_names(const std::vector<std::string> & lines);
// the whole card check: run(true) leaves the engine's own test of the cards on, as older versions did. only when
// that run names a refused card, and the person did not set the test switch, run(false) switches the test off to
// get the complete list. the refused cards are in unusable_devices of the answer
card_probe check_cards(const std::function<probe_run(bool engine_test)> & run, bool switch_set_by_hand,
                       const probe_context & context);

// the CUDA "-dev" names that the card check marked unusable
std::vector<std::string> unusable_cuda_devices(const std::vector<aidev_plan::card_fact> & cards);
// what a fixed plan (--force) may choose from: every listed device but the unusable CUDA ones
std::vector<hw_info::gpu> usable_gpus(const std::vector<hw_info::gpu> & gpus,
                                      const std::vector<aidev_plan::card_fact> & cards);

// everything the plan needs, from what the launcher detected. ram_free / drive_read_mib_s / drive_free
// are 0 when not known. downloads_known / downloaded are left unset: see find_downloads().
// v1.2.7: cards holds probe.other_gpus too. without them it is, in this order, the list of v1.2.6
aidev_plan::pc_facts make_pc_facts(const hw_info & hw, const card_probe & probe, uint64_t ram_free,
                                   double drive_read_mib_s, uint64_t drive_free, bool windows);

// v1.2.5: what only Windows itself knows about memory. on Windows the free number of the card check leaves out what
// other programs hold (it said 11.2 GB free while another program held 6 GB); the counter "GPU Adapter Memory \
// Dedicated Usage" counts every program. on other systems nothing is read and nothing changes

// reading the card memory is given up after this long, and the numbers of the card check stay. measured on the
// test PC: the read took 243 ms (2026-12-25). the limit itself is an estimate: far more than that, short enough
// that a stuck counter service does not look like a hang
constexpr int CARD_MEMORY_LIMIT_MS = 2000;

// a card of the engine's list and an adapter of Windows count as the same size when they differ by at most this
// part of the card (1/8). measured on the test PC: the engine said 12287 MiB, Windows 12115 MiB. the part is an
// estimate: two cards of one name that are sold in two sizes differ by a third or more
constexpr uint64_t CARD_SIZE_MATCH_PART = 8;

// a graphics card as Windows lists it (DXGI)
struct windows_adapter {
    uint64_t    luid = 0;            // the number the counter names it by
    std::string description;         // "NVIDIA GeForce RTX 3060"
    uint64_t    dedicated_bytes = 0; // its own memory
};
// one row of the counter: what all programs together hold on one card
struct card_counter_row {
    std::string instance;  // "luid_0x00000000_0x0000CF8C_phys_0"
    int64_t     bytes = 0;
};
struct card_memory_reading {
    std::vector<windows_adapter>  adapters;
    std::vector<card_counter_row> rows;
};
struct system_memory {
    uint64_t            commit_limit = 0; // bytes the system can promise to all programs; 0 = not read
    uint64_t            commit_used  = 0; // bytes it has promised
    card_memory_reading cards;            // empty: not read
    int                 card_read_ms = 0; // how long reading the cards took, for the log
};

// the card (luid) and the part of it that the name of a counter row stands for; false for any other text
bool parse_card_counter_instance(const std::string & instance, uint64_t & luid, int & part);

// puts it into the facts: commit_limit / commit_used, and in every card that can be matched with certainty
// mem_free = the smaller of the card check's number and (card total - what all programs hold), 1 MiB for a card
// that is full. a card that cannot be matched, or with an answer that makes no sense, keeps its number. returns
// the lines for the log. v1.2.7: a card that shares the RAM is left out: the counter knows only memory of a card's own
std::vector<std::string> apply_system_memory(aidev_plan::pc_facts & facts, const system_memory & m);
// v1.2.7: true when a card in the facts has its own memory, so that the counter has something to say about it
bool has_card_memory(const aidev_plan::pc_facts & facts);

// runs `read` on its own thread and waits at most limit_ms. false: no answer in time, `out` is untouched and
// the thread is left to end by itself
bool read_in_time(const std::function<card_memory_reading()> & read, int limit_ms, card_memory_reading & out);

// the system calls (empty on systems other than Windows). cards: also read the card memory
system_memory read_system_memory(bool cards);

// MemTotal / MemAvailable from /proc/meminfo text, in bytes; false when the field is not there
bool meminfo_bytes(const std::string & meminfo, const std::string & field, uint64_t & bytes);

// a Linux cpu list, "0-3,8,10-11"; false for empty or broken text
bool parse_cpu_list(const std::string & text, std::vector<int> & cpus);
// Intel CPUs with fast and small cores list them in /sys/devices/cpu_core/cpus and cpu_atom/cpus: gives the
// fast ones the higher `capacity`. false (and `cpus` untouched) unless every cpu is in exactly one list
bool apply_intel_hybrid(std::vector<linux_cpu_info> & cpus, const std::string & core_list, const std::string & atom_list);

// v1.2.6: what the container (cgroup) that runs the launcher may use. in a container /proc/meminfo, /proc/cpuinfo
// and /sys show the host
struct container_limits {
    uint64_t         mem_bytes  = 0; // 0 = no limit
    int              quota_cpus = 0; // whole logical processors of the CPU-time limit, at least 1; 0 = no limit
    std::vector<int> cpus;           // the logical processors it may run on; empty = not known
};
// reads the limits in the cgroup folder: the files of cgroup version 2, else those of version 1. a missing or
// broken file is no limit
container_limits read_container_limits(const std::string & dir = "/sys/fs/cgroup");

// lowers hw's RAM and core counts to the limits, never raises one. online = the online logical processors,
// topology = which core each of them is (empty when that could not be read). sets hw.ram_host_bytes and
// hw.cores_host when the RAM or the cores were lowered
void apply_container_limits(hw_info & hw, const container_limits & limits, const std::vector<int> & online,
                            const std::vector<linux_cpu_info> & topology);

// the folder llama-server saves models in (common/hf-cache.cpp get_cache_directory()); "" when not known
std::string model_cache_dir(const std::function<std::string(const char *)> & getenv, bool windows);
// "owner/name" -> "models--owner--name"
std::string hf_repo_folder(const std::string & repo);
// every part of a split model, from the name of the first one
std::vector<std::string> model_part_names(const std::string & first_part);

struct downloads_found {
    std::vector<std::string> ids;       // models with every part there, at the size the table says
    std::string              test_file; // one model file for the read test; "" = none
};
// subfolders: full paths of the folders inside a folder (none when it is missing).
// file_size: size in bytes, links followed; 0 when the file is missing
downloads_found find_downloads(const std::string & cache_dir, const std::vector<aidev_plan::model_row> & rows,
                               const std::function<std::vector<std::string>(const std::string &)> & subfolders,
                               const std::function<uint64_t(const std::string &)> & file_size);

// one file in a folder of the download folder
struct cache_file {
    std::string name;
    uint64_t    size = 0;     // links followed
    bool        link = false; // a link to another file (the download folder links its snapshots to its blobs)
};
// bytes of a model's file that are already in its download folder, whole parts and partly downloaded ones: a
// start downloads only the rest. files: the files (not folders) directly inside a folder
uint64_t bytes_present(const std::string & cache_dir, const aidev_plan::model_row & row,
                       const std::function<std::vector<std::string>(const std::string &)> & subfolders,
                       const std::function<std::vector<cache_file>(const std::string &)> & files);

// where the read test reads: up to `count` whole pieces spread over the file, in a mixed-up order
std::vector<uint64_t> read_test_offsets(uint64_t file_size, uint64_t piece, int count);
