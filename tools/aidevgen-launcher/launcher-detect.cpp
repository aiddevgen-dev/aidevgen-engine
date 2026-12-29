// aidevgen launcher v1.2.4: the facts of the PC, pure part (text parsing and decisions; the OS calls are in
// launcher-main.cpp). v1.2.5 adds, at the end of the file, the two facts that only Windows can give and the calls
// that read them

#include "launcher-detect.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <system_error>
#include <thread>

#ifdef _WIN32
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#    include <dxgi.h> // types only, also of the next three: every library is loaded at run time
#    include <pdh.h>
#    include <pdhmsg.h>
#    include <psapi.h>
#endif

// card check messages. plain words; the launcher shows them as they are
static const char * MSG_NO_ANSWER =
    "Could not check the graphics card. It did not answer in time. "
    "Start aidevgen again, or add --where cpu to start without the check.";
static const char * MSG_FAILED =
    "Could not check the graphics card. Start aidevgen again, or add --where cpu to start without the check.";
static const char * MSG_FAILED_DRIVER =
    "Could not check the graphics card. Update the graphics driver and start aidevgen again, "
    "or add --where cpu to start without the check.";
static const char * MSG_DRIVER =
    "Update the graphics driver so that aidevgen can use the NVIDIA card fully.";
static const char * MSG_DRIVER_MAYBE =
    "aidevgen cannot use the NVIDIA card fully. Updating the graphics driver may help.";
static const char * MSG_DRIVER_NOT_LISTED =
    "Update the graphics driver so that aidevgen can use the NVIDIA card.";
static const char * WHY_NOT_BUILT_FOR =
    "This version of aidevgen was not built for this graphics card.";

// a model file smaller than this is too small for the read test (the test reads this much)
static const uint64_t READ_TEST_MIN_FILE = READ_TEST_PIECE_BYTES * READ_TEST_PIECES;

static std::string lower_case(std::string s) {
    for (char & c : s) {
        c = (char) std::tolower((unsigned char) c);
    }
    return s;
}

static bool contains_text(const std::string & s, const char * what) {
    return s.find(what) != std::string::npos;
}

static std::string trimmed(const std::string & s) {
    const size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) {
        return "";
    }
    return s.substr(a, s.find_last_not_of(" \t\r\n") - a + 1);
}

std::string card_vendor_from_name(const std::string & description) {
    const std::string s = lower_case(description);
    if (contains_text(s, "radeon") || contains_text(s, "amd") || s.rfind("ati ", 0) == 0) {
        return "amd";
    }
    if (contains_text(s, "intel")) {
        return "intel";
    }
    for (const char * word : { "nvidia", "geforce", "quadro", "tesla", "titan", "rtx ", "gtx " }) {
        if (contains_text(s, word)) {
            return "nvidia";
        }
    }
    return "";
}

int nvidia_series_from_name(const std::string & description) {
    const std::string vendor = card_vendor_from_name(description);
    if (vendor == "amd" || vendor == "intel") {
        return 0;
    }
    const std::string s = " " + lower_case(description) + " ";
    // workstation and data-centre cards carry numbers that are not a GeForce series
    for (const char * word : { "quadro", "tesla", " rtx a", " ada ", "generation", " pro ", "blackwell" }) {
        if (contains_text(s, word)) {
            return 0;
        }
    }
    // the model number follows "RTX", "GTX" or "GT"
    for (const char * prefix : { " rtx ", " gtx ", " gt " }) {
        const size_t at = s.find(prefix);
        if (at == std::string::npos) {
            continue;
        }
        size_t i      = at + std::string(prefix).size();
        int    number = 0;
        int    digits = 0;
        for (; i < s.size() && std::isdigit((unsigned char) s[i]) && digits < 5; ++i, ++digits) {
            number = number * 10 + (s[i] - '0');
        }
        // GeForce numbers have four digits and never end in "00" (workstation names do: "RTX 4000")
        if (digits != 4 || number % 100 == 0) {
            continue;
        }
        const int series = number / 100;
        for (int known : { 10, 16, 20, 30, 40, 50 }) {
            if (series == known) {
                return series;
            }
        }
    }
    return 0;
}

// GeForce cards older than the 1000 series have a three digit number in their name ("GTX 970", "GT 730",
// "GeForce 940MX"). nvidia_series_from_name() gives 0 for them, as for every name it does not know
static bool geforce_older_than_1000(const std::string & description) {
    const std::string s = " " + lower_case(description) + " ";
    for (const std::string prefix : { " gtx ", " gt ", " geforce " }) {
        const size_t at = s.find(prefix);
        if (at == std::string::npos) {
            continue;
        }
        size_t digits = 0;
        while (at + prefix.size() + digits < s.size() && std::isdigit((unsigned char) s[at + prefix.size() + digits])) {
            ++digits;
        }
        if (digits == 3) {
            return true;
        }
    }
    return false;
}

// the engine's own test of the cards (ggml-cuda.cu, aidev_gpu_cc_check_one_device) names a card it was not
// built for like this:
// "CUDA error: GPU 0 (<name>, compute capability 5.2) is not covered by this build, ..."
std::vector<std::string> refused_card_names(const std::vector<std::string> & lines) {
    std::vector<std::string> out;
    for (const auto & line : lines) {
        const size_t said = line.find("is not covered by this build");
        const size_t gpu  = line.find("GPU ");
        if (said == std::string::npos || gpu == std::string::npos) {
            continue;
        }
        const size_t open = line.find(" (", gpu);
        const size_t cc   = line.rfind(", compute capability ", said);
        if (open == std::string::npos || cc == std::string::npos || cc <= open + 2) {
            continue;
        }
        const std::string name = line.substr(open + 2, cc - open - 2);
        if (std::find(out.begin(), out.end(), name) == out.end()) {
            out.push_back(name);
        }
    }
    return out;
}

// marks the listed CUDA devices of these names as ones this build cannot use
static void mark_refused(const std::vector<std::string> & names, const std::vector<hw_info::gpu> & gpus,
                         std::vector<std::string> & unusable) {
    for (const auto & g : gpus) {
        if (g.backend == "CUDA" && std::find(names.begin(), names.end(), g.description) != names.end() &&
            std::find(unusable.begin(), unusable.end(), g.dev_name) == unusable.end()) {
            unusable.push_back(g.dev_name);
        }
    }
}

card_probe check_cards(const std::function<probe_run(bool engine_test)> & run, bool switch_set_by_hand,
                       const probe_context & context) {
    probe_run last = run(true);
    // the engine stops at the first card it refuses, so its list is not complete then
    const std::vector<std::string> refused = last.timed_out ? std::vector<std::string>() : refused_card_names(last.lines);
    if (!refused.empty() && !switch_set_by_hand) {
        last = run(false);
    }
    card_probe p = classify_card_probe(last.lines, last.timed_out, last.exit_code, context);
    mark_refused(refused, p.gpus, p.unusable_devices);
    mark_refused(refused, p.other_gpus, p.unusable_devices);
    return p;
}

std::vector<std::string> unusable_cuda_devices(const std::vector<aidev_plan::card_fact> & cards) {
    std::vector<std::string> out;
    for (const auto & c : cards) {
        if (c.backend == "CUDA" && !c.usable) {
            out.push_back(c.dev_name);
        }
    }
    return out;
}

std::vector<hw_info::gpu> usable_gpus(const std::vector<hw_info::gpu> & gpus,
                                      const std::vector<aidev_plan::card_fact> & cards) {
    const std::vector<std::string> bad = unusable_cuda_devices(cards);
    std::vector<hw_info::gpu> out;
    for (const auto & g : gpus) {
        if (g.backend != "CUDA" || std::find(bad.begin(), bad.end(), g.dev_name) == bad.end()) {
            out.push_back(g);
        }
    }
    return out;
}

card_probe classify_card_probe(const std::vector<std::string> & lines, bool timed_out, long long exit_code) {
    return classify_card_probe(lines, timed_out, exit_code, probe_context());
}

card_probe classify_card_probe(const std::vector<std::string> & lines, bool timed_out, long long exit_code,
                               const probe_context & context) {
    card_probe p;
    if (timed_out) {
        // a driver that hangs is not trusted, even for the cards it listed before hanging
        p.state   = aidev_plan::probe_state::timed_out;
        p.message = MSG_NO_ANSWER;
        return p;
    }

    // what the engine said about its CUDA part
    bool list_seen      = false;
    bool old_driver     = false; // the CUDA runtime's own words for a driver that is too old or broken
    bool no_cuda_device = false; // no card for it: older than it supports, hidden by the user, or no NVIDIA card
    bool other_failure  = false;
    for (const auto & line : lines) {
        if (trimmed(line) == "Available devices:") {
            list_seen = true;
        } else if (contains_text(line, "failed to initialize CUDA:")) { // ggml-cuda.cu, ggml_cuda_init
            if (contains_text(line, "no CUDA-capable device")) {
                no_cuda_device = true;
            } else if (contains_text(line, "driver version is insufficient") ||
                       contains_text(line, "unsupported display driver")) {
                old_driver = true;
            } else {
                other_failure = true;
            }
        } else if (contains_text(line, "failed to load") && contains_text(lower_case(line), "ggml-cuda")) {
            other_failure = true; // ggml-backend-reg.cpp, only printed by builds that are not silent
        }
    }

    p.gpus       = parse_list_devices(lines);
    p.other_gpus = parse_other_devices(lines);
    const bool listed_any = !p.gpus.empty() || !p.other_gpus.empty() || !integrated_devices(lines).empty();

    // no list, or an error and an empty list: the check itself failed
    if (!list_seen || (exit_code != 0 && !listed_any)) {
        p.state   = aidev_plan::probe_state::failed;
        p.message = old_driver && context.nvidia_card != 0 ? MSG_FAILED_DRIVER : MSG_FAILED;
        p.gpus.clear();
        p.other_gpus.clear();
        return p;
    }

    p.state = aidev_plan::probe_state::ok;
    mark_refused(refused_card_names(lines), p.gpus, p.unusable_devices);
    mark_refused(refused_card_names(lines), p.other_gpus, p.unusable_devices);

    bool has_cuda      = false;
    bool nvidia_listed = false;
    for (const auto & g : p.gpus) {
        has_cuda      = has_cuda || g.backend == "CUDA";
        nvidia_listed = nvidia_listed || card_vendor_from_name(g.description) == "nvidia";
    }
    if (has_cuda || no_cuda_device) {
        return p; // used fully, or a driver update would not change what the CUDA part says
    }
    if (nvidia_listed) {
        // only as a Vulkan device
        if (old_driver || other_failure) {
            p.message = MSG_DRIVER;
        } else if (context.cuda_part) {
            p.message = MSG_DRIVER_MAYBE; // the CUDA part is there and gave no device, without saying why
        }
        return p;
    }
    // no NVIDIA card in the list. the line about an old driver is also printed on PCs without any NVIDIA
    // card, so it counts only when the system reports one (or cannot tell, and nothing at all was listed)
    if (context.nvidia_card == 1) {
        // v1.2.7: a card of one of the other libraries is an answer too: the check did not fail. a download with such a
        // library usually has nothing for an NVIDIA card, and then no driver update helps
        const bool other_library = std::any_of(p.other_gpus.begin(), p.other_gpus.end(), [](const hw_info::gpu & g) {
            return g.backend != "CUDA" && g.backend != "Vulkan";
        });
        if (p.gpus.empty() && !other_library) {
            p.state   = aidev_plan::probe_state::failed;
            p.message = MSG_FAILED_DRIVER;
            p.other_gpus.clear(); // built-in graphics alone: the answer of v1.2.6
        } else if (!p.gpus.empty() || context.cuda_part) {
            p.message = MSG_DRIVER_NOT_LISTED;
        }
    } else if (context.nvidia_card < 0 && old_driver && !listed_any) {
        p.state   = aidev_plan::probe_state::failed;
        p.message = MSG_FAILED_DRIVER;
    }
    return p;
}

// "NVIDIA GeForce GTX 1050 Ti" and "GeForce GTX 1050 Ti" are one name
static std::string card_name_key(const std::string & description) {
    const std::string s = trimmed(lower_case(description));
    return s.rfind("nvidia ", 0) == 0 ? s.substr(7) : s;
}

// every card once: a card listed as CUDA and as Vulkan is kept as CUDA. best first.
// list = probe.gpus, or probe.other_gpus. each list is paired in itself, so nothing in the second one can take a card
// out of the first, which gives the cards of v1.2.6
static std::vector<aidev_plan::card_fact> cards_from_list(const std::vector<hw_info::gpu> & list, const card_probe & probe) {
    std::vector<aidev_plan::card_fact> cards;
    for (const bool cuda_pass : { true, false }) {
        const size_t      cuda_cards = cuda_pass ? 0 : cards.size();
        std::vector<bool> paired(cuda_cards, false);
        for (const auto & g : list) {
            if ((g.backend == "CUDA") != cuda_pass) {
                continue;
            }
            aidev_plan::card_fact c;
            c.backend     = g.backend;
            c.dev_name    = g.dev_name;
            c.description = g.description;
            c.mem_total   = g.vram_total;
            c.mem_free    = g.vram_free;
            c.vendor      = cuda_pass ? std::string("nvidia") : card_vendor_from_name(g.description);
            if (c.vendor == "nvidia") {
                c.nvidia_series = nvidia_series_from_name(g.description);
            }
            c.shared_memory  = g.shared_memory;
            c.chip           = g.chip;
            c.engine_setting = g.engine_setting;
            c.usable         = g.why_not.empty();
            c.why_not        = g.why_not;
            // the CUDA builds start at the 1000 series (engine/tools/build_portable.sh). the engine's own test
            // (unusable_devices) says it first; the name is the second line, for a check that did not run that
            // test. this could not be tried on a real card of that kind
            const bool too_old = cuda_pass && geforce_older_than_1000(g.description);
            if (too_old || std::find(probe.unusable_devices.begin(), probe.unusable_devices.end(), g.dev_name) !=
                               probe.unusable_devices.end()) {
                c.usable  = false;
                c.why_not = WHY_NOT_BUILT_FOR;
            }
            bool twin = false;
            for (size_t i = 0; i < cuda_cards && !twin; ++i) {
                // one CUDA entry takes one Vulkan entry, so two equal cards stay two. a card that the CUDA part
                // cannot use keeps its Vulkan entry: that way it still works
                if (!paired[i] && cards[i].usable && c.vendor == "nvidia" && c.backend == "Vulkan" &&
                    card_name_key(cards[i].description) == card_name_key(c.description)) {
                    paired[i] = twin = true;
                }
            }
            if (!twin) {
                cards.push_back(c);
            }
        }
    }
    return cards;
}

static std::vector<aidev_plan::card_fact> cards_from_probe(const card_probe & probe) {
    std::vector<aidev_plan::card_fact> cards = cards_from_list(probe.gpus, probe);
    for (const auto & c : cards_from_list(probe.other_gpus, probe)) {
        cards.push_back(c);
    }
    std::stable_sort(cards.begin(), cards.end(),
                     [](const aidev_plan::card_fact & a, const aidev_plan::card_fact & b) {
                         if (a.usable != b.usable) {
                             return a.usable;
                         }
                         // v1.2.7: the cards of v1.2.6 first, then the untested ones, a separate card before built-in
                         // graphics. the first two lines say nothing between two cards of v1.2.6
                         if (aidev_plan::card_tested(a) != aidev_plan::card_tested(b)) {
                             return aidev_plan::card_tested(a);
                         }
                         if (a.shared_memory != b.shared_memory) {
                             return b.shared_memory;
                         }
                         if ((a.backend == "CUDA") != (b.backend == "CUDA")) {
                             return a.backend == "CUDA";
                         }
                         return a.mem_total > b.mem_total;
                     });
    return cards;
}

static aidev_plan::drive_kind drive_kind_of(disk_kind d) {
    switch (d) {
        case disk_kind::ssd:       return aidev_plan::drive_kind::ssd;
        case disk_kind::hdd:       return aidev_plan::drive_kind::hdd;
        case disk_kind::removable: return aidev_plan::drive_kind::removable;
        case disk_kind::unknown:   break;
    }
    return aidev_plan::drive_kind::unknown;
}

aidev_plan::pc_facts make_pc_facts(const hw_info & hw, const card_probe & probe, uint64_t ram_free,
                                   double drive_read_mib_s, uint64_t drive_free, bool windows) {
    aidev_plan::pc_facts f;
    f.ram_total        = hw.ram_bytes;
    f.ram_free         = ram_free;
    f.cores            = hw.physical_cores > 0 ? hw.physical_cores : (hw.smt ? hw.logical_cores / 2 : hw.logical_cores);
    f.logical          = hw.logical_cores;
    f.perf_cores       = hw.perf_cores;
    f.perf_core_mask   = hw.perf_core_mask;
    f.model_drive      = drive_kind_of(hw.model_disk);
    f.drive_read_mib_s = drive_read_mib_s;
    f.drive_free       = drive_free;
    f.card_probe       = probe.state;
    f.card_message     = probe.message;
    f.cards            = cards_from_probe(probe);
    f.windows          = windows;
    f.ram_host         = hw.ram_host_bytes;
    f.cores_host       = hw.cores_host;
    return f;
}

bool meminfo_bytes(const std::string & meminfo, const std::string & field, uint64_t & bytes) {
    const std::string key = field + ":";
    for (size_t start = 0; start < meminfo.size();) {
        size_t end = meminfo.find('\n', start);
        if (end == std::string::npos) {
            end = meminfo.size();
        }
        const std::string line = meminfo.substr(start, end - start);
        start                  = end + 1;
        if (line.rfind(key, 0) != 0) {
            continue;
        }
        const std::string value  = trimmed(line.substr(key.size()));
        uint64_t          number = 0;
        size_t            i      = 0;
        for (; i < value.size() && i < 18 && std::isdigit((unsigned char) value[i]); ++i) {
            number = number * 10 + (uint64_t) (value[i] - '0');
        }
        if (i == 0 || trimmed(value.substr(i)) != "kB") {
            return false;
        }
        bytes = number * 1024;
        return true;
    }
    return false;
}

bool parse_cpu_list(const std::string & text, std::vector<int> & cpus) {
    static const int  MAX_CPU = 8192; // more than Linux supports: a guard against broken text
    const std::string s       = trimmed(text);
    cpus.clear();
    size_t i = 0;
    auto   number = [&](int & out) {
        const size_t from = i;
        out               = 0;
        while (i < s.size() && std::isdigit((unsigned char) s[i]) && out <= MAX_CPU) {
            out = out * 10 + (s[i++] - '0');
        }
        return i > from && out <= MAX_CPU;
    };
    while (i < s.size()) {
        int first = 0;
        int last  = 0;
        if (!number(first)) {
            break;
        }
        last = first;
        if (i < s.size() && s[i] == '-') {
            ++i;
            if (!number(last) || last < first) {
                break;
            }
        }
        for (int cpu = first; cpu <= last; ++cpu) {
            cpus.push_back(cpu);
        }
        if (i == s.size()) {
            return true;
        }
        if (s[i++] != ',' || i == s.size()) {
            break;
        }
    }
    cpus.clear();
    return false;
}

bool apply_intel_hybrid(std::vector<linux_cpu_info> & cpus, const std::string & core_list, const std::string & atom_list) {
    std::vector<int> core;
    std::vector<int> atom;
    if (cpus.empty() || !parse_cpu_list(core_list, core) || !parse_cpu_list(atom_list, atom)) {
        return false;
    }
    std::vector<int> capacity;
    for (const auto & c : cpus) {
        const bool in_core = std::find(core.begin(), core.end(), c.cpu) != core.end();
        const bool in_atom = std::find(atom.begin(), atom.end(), c.cpu) != atom.end();
        if (in_core == in_atom) {
            return false;
        }
        capacity.push_back(in_core ? 2 : 1);
    }
    for (size_t i = 0; i < cpus.size(); ++i) {
        cpus[i].capacity = capacity[i];
    }
    return true;
}

// one file of the cgroup folder, without the end of the line; "" when it is not there
static std::string cgroup_file(const std::string & dir, const char * name) {
    std::ifstream     f(dir + "/" + name);
    std::stringstream text;
    text << f.rdbuf();
    return trimmed(text.str());
}

// a whole number of at most 19 digits; false for "max", "-1", "" and any other text
static bool cgroup_number(const std::string & s, uint64_t & out) {
    if (s.empty() || s.size() > 19 || s.find_first_not_of("0123456789") != std::string::npos) {
        return false;
    }
    out = 0;
    for (char c : s) {
        out = out * 10 + (uint64_t) (c - '0');
    }
    return true;
}

container_limits read_container_limits(const std::string & dir) {
    container_limits l;

    std::string memory = cgroup_file(dir, "memory.max");
    if (memory.empty()) {
        memory = cgroup_file(dir, "memory/memory.limit_in_bytes");
    }
    uint64_t bytes = 0;
    if (cgroup_number(memory, bytes)) {
        l.mem_bytes = bytes;
    }

    // CPU time: "<quota or max> <period>" in one file, or (version 1) one file for each, quota -1 = no limit
    std::string       quota_text;
    std::string       period_text;
    const std::string both = cgroup_file(dir, "cpu.max");
    if (both.empty()) {
        quota_text  = cgroup_file(dir, "cpu/cpu.cfs_quota_us");
        period_text = cgroup_file(dir, "cpu/cpu.cfs_period_us");
    } else if (both.find(' ') != std::string::npos) {
        quota_text  = both.substr(0, both.find(' '));
        period_text = trimmed(both.substr(both.find(' ')));
    }
    uint64_t quota  = 0;
    uint64_t period = 0;
    if (cgroup_number(quota_text, quota) && cgroup_number(period_text, period) && quota > 0 && period > 0) {
        l.quota_cpus = (int) std::max<uint64_t>(1, std::min<uint64_t>(quota / period, 8192));
    }

    for (const char * name : { "cpuset.cpus.effective", "cpuset/cpuset.effective_cpus", "cpuset/cpuset.cpus" }) {
        const std::string set = cgroup_file(dir, name);
        if (!set.empty()) {
            parse_cpu_list(set, l.cpus); // empty when the text is broken
            break;
        }
    }
    return l;
}

// the rule for the cores. CPU time (quota) lets the threads run on any core: at most that many. an allowed set
// (cpuset) counts the cores it covers, from the topology; without a topology that adds up to the host's cores,
// its logical processors. never more than the host's cores, and never raised
void apply_container_limits(hw_info & hw, const container_limits & limits, const std::vector<int> & online,
                            const std::vector<linux_cpu_info> & topology) {
    const uint64_t host_ram = hw.ram_bytes;
    if (limits.mem_bytes > 0 && limits.mem_bytes < hw.ram_bytes) {
        hw.ram_bytes = limits.mem_bytes;
    }

    // the cores as make_pc_facts() counts them
    const int host_cores = hw.physical_cores > 0 ? hw.physical_cores : (hw.smt ? hw.logical_cores / 2 : hw.logical_cores);
    int       cores      = host_cores;
    int       logical    = hw.logical_cores;

    std::vector<int> allowed; // the online processors of the set
    for (int cpu : online) {
        if (std::find(limits.cpus.begin(), limits.cpus.end(), cpu) != limits.cpus.end()) {
            allowed.push_back(cpu);
        }
    }
    // a set that names a processor which is not online holds another numbering (lxcfs --enable-cfs shows 0..n-1 as
    // online, the set keeps the host's numbers): it is not used
    if (!allowed.empty() && allowed.size() == limits.cpus.size() && allowed.size() < online.size()) {
        std::vector<linux_cpu_info> inside; // the topology of the allowed processors; empty when not known
        if ((int) group_linux_cpus(topology).size() == host_cores) {
            for (const auto & c : topology) {
                if (std::find(allowed.begin(), allowed.end(), c.cpu) != allowed.end()) {
                    inside.push_back(c);
                }
            }
        }
        cores   = std::min(cores, inside.empty() ? (int) allowed.size() : (int) group_linux_cpus(inside).size());
        logical = std::min(logical, (int) allowed.size());
        // the fast cores and their mask may only name allowed processors
        if (hw.perf_cores > 0) {
            detect_perf_cores(group_linux_cpus(inside), hw.perf_cores, hw.perf_core_mask);
        }
    }
    if (limits.quota_cpus > 0) {
        cores   = std::min(cores, limits.quota_cpus);
        logical = std::min(logical, limits.quota_cpus);
    }

    if (cores < host_cores) {
        hw.perf_cores = std::min(hw.perf_cores, cores);
    }
    if (cores < host_cores || logical < hw.logical_cores) {
        hw.physical_cores = cores;
        hw.logical_cores  = logical;
        hw.smt            = logical > cores;
    }
    if (hw.ram_bytes < host_ram || cores < host_cores) {
        hw.ram_host_bytes = host_ram;
        hw.cores_host     = host_cores;
    }
}

std::string model_cache_dir(const std::function<std::string(const char *)> & getenv, bool windows) {
    // the same variables in the same order as common/hf-cache.cpp
    const struct {
        const char * var;
        const char * below;
    } entries[] = {
        { "LLAMA_CACHE",                      "" },
        { "HF_HUB_CACHE",                     "" },
        { "HUGGINGFACE_HUB_CACHE",            "" },
        { "HF_HOME",                          "hub" },
        { "XDG_CACHE_HOME",                   "huggingface/hub" },
        { windows ? "USERPROFILE" : "HOME",   ".cache/huggingface/hub" },
    };
    for (const auto & e : entries) {
        const std::string base = getenv(e.var);
        if (!base.empty()) {
            return *e.below ? join_path(base, e.below) : base;
        }
    }
    return "";
}

std::string hf_repo_folder(const std::string & repo) {
    std::string out = "models--";
    for (char c : repo) {
        if (c == '/') {
            out += "--";
        } else {
            out += c;
        }
    }
    return out;
}

std::vector<std::string> model_part_names(const std::string & first_part) {
    static const std::string marker = "-00001-of-";
    const size_t             at     = first_part.rfind(marker);
    if (at == std::string::npos || first_part.size() < at + marker.size() + 5) {
        return { first_part };
    }
    const std::string total = first_part.substr(at + marker.size(), 5);
    int               parts = 0;
    for (char c : total) {
        if (!std::isdigit((unsigned char) c)) {
            return { first_part };
        }
        parts = parts * 10 + (c - '0');
    }
    std::vector<std::string> out;
    for (int i = 1; i <= parts && i <= 1000; ++i) {
        std::string number = std::to_string(i);
        number.insert(0, 5 - number.size(), '0');
        out.push_back(first_part.substr(0, at) + "-" + number + "-of-" + total +
                      first_part.substr(at + marker.size() + 5));
    }
    return out;
}

downloads_found find_downloads(const std::string & cache_dir, const std::vector<aidev_plan::model_row> & rows,
                               const std::function<std::vector<std::string>(const std::string &)> & subfolders,
                               const std::function<uint64_t(const std::string &)> & file_size) {
    downloads_found found;
    if (cache_dir.empty()) {
        return found;
    }
    for (const auto & row : rows) {
        const std::string snapshots = join_path(join_path(cache_dir, hf_repo_folder(row.hf_repo)), "snapshots");
        bool              complete  = false;
        for (const auto & folder : subfolders(snapshots)) {
            uint64_t total   = 0;
            bool     all_there = true;
            for (const auto & part : model_part_names(row.hf_file)) {
                const std::string path = join_path(folder, part);
                const uint64_t    size = file_size(path);
                all_there              = all_there && size > 0;
                total += size;
                if (found.test_file.empty() && size >= READ_TEST_MIN_FILE) {
                    found.test_file = path;
                }
            }
            // another size is an older or newer file: it would be downloaded again
            complete = complete || (all_there && total == row.file_bytes);
        }
        if (complete) {
            found.ids.push_back(row.id);
        }
    }
    return found;
}

uint64_t bytes_present(const std::string & cache_dir, const aidev_plan::model_row & row,
                       const std::function<std::vector<std::string>(const std::string &)> & subfolders,
                       const std::function<std::vector<cache_file>(const std::string &)> & files) {
    if (cache_dir.empty()) {
        return 0;
    }
    const std::string              repo  = join_path(cache_dir, hf_repo_folder(row.hf_repo));
    const std::vector<std::string> parts = model_part_names(row.hf_file);

    // every file is downloaded into blobs/, a partly downloaded one too (common/download.cpp)
    uint64_t blobs = 0;
    for (const auto & f : files(join_path(repo, "blobs"))) {
        const size_t dot = f.name.rfind('.');
        const std::string ending = dot == std::string::npos ? "" : f.name.substr(dot);
        if (ending != ".etag" && ending != ".lock") {
            blobs += f.size;
        }
    }

    // then a snapshot links to it or, where links cannot be made, takes it over (common/hf-cache.cpp). a linked
    // file is counted in blobs already; one that is not this model (the helper file) comes off again
    std::map<std::string, uint64_t> moved; // this model's parts that are no longer in blobs
    std::map<std::string, uint64_t> other; // counted in blobs, but of no use for this model
    for (const auto & folder : subfolders(join_path(repo, "snapshots"))) {
        const std::vector<cache_file> list = files(folder);
        size_t   there = 0;
        uint64_t total = 0;
        for (const auto & f : list) {
            if (std::find(parts.begin(), parts.end(), f.name) != parts.end()) {
                ++there;
                total += f.size;
            }
        }
        // every part at another size in total is an older or newer version of the model: downloaded again
        const bool old = there == parts.size() && total != row.file_bytes;
        for (const auto & f : list) {
            const bool part = !old && std::find(parts.begin(), parts.end(), f.name) != parts.end();
            if (part && !f.link) {
                moved[f.name] = std::max(moved[f.name], f.size);
            } else if (!part && f.link) {
                const std::string key = old ? join_path(folder, f.name) : f.name;
                other[key] = std::max(other[key], f.size);
            }
        }
    }
    uint64_t there = blobs;
    for (const auto & o : other) {
        there -= std::min(there, o.second);
    }
    for (const auto & p : moved) {
        there += p.second;
    }
    return std::min(there, row.file_bytes);
}

std::vector<uint64_t> read_test_offsets(uint64_t file_size, uint64_t piece, int count) {
    std::vector<uint64_t> out;
    if (piece == 0 || count <= 0 || file_size < piece) {
        return out;
    }
    const uint64_t pieces = file_size / piece;
    const uint64_t n      = std::min<uint64_t>(pieces, (uint64_t) count);
    // a step with no common divisor with n visits every place once, far from the one before
    uint64_t step = 37;
    for (;; ++step) {
        uint64_t a = step;
        uint64_t b = n;
        while (b != 0) {
            const uint64_t r = a % b;
            a                = b;
            b                = r;
        }
        if (a == 1) {
            break;
        }
    }
    for (uint64_t i = 0; i < n; ++i) {
        out.push_back((i * step % n) * (pieces / n) * piece);
    }
    return out;
}

//
// v1.2.5: card memory that other programs hold, and how much memory the system can still promise
//

// "0x" and 1 to 8 hex digits at `at`, which moves past them
static bool hex_word(const std::string & s, size_t & at, uint32_t & out) {
    if (s.compare(at, 2, "0x") != 0) {
        return false;
    }
    at += 2;
    size_t digits = 0;
    out           = 0;
    for (; at < s.size() && std::isxdigit((unsigned char) s[at]) && digits < 9; ++at, ++digits) {
        const int c = std::tolower((unsigned char) s[at]);
        out         = out * 16 + (uint32_t) (c <= '9' ? c - '0' : c - 'a' + 10);
    }
    return digits >= 1 && digits <= 8;
}

bool parse_card_counter_instance(const std::string & instance, uint64_t & luid, int & part) {
    size_t     at   = 0;
    const auto skip = [&](const char * text) {
        const size_t n = std::strlen(text);
        if (instance.compare(at, n, text) != 0) {
            return false;
        }
        at += n;
        return true;
    };
    uint32_t high = 0;
    uint32_t low  = 0;
    if (!skip("luid_") || !hex_word(instance, at, high) || !skip("_") || !hex_word(instance, at, low) || !skip("_phys_")) {
        return false;
    }
    int    number = 0;
    size_t digits = 0;
    for (; at < instance.size() && std::isdigit((unsigned char) instance[at]) && digits < 4; ++at, ++digits) {
        number = number * 10 + (instance[at] - '0');
    }
    if (digits == 0 || at != instance.size()) {
        return false;
    }
    luid = ((uint64_t) high << 32) | low;
    part = number;
    return true;
}

static bool same_card_size(uint64_t card_bytes, uint64_t other_bytes) {
    const uint64_t off = card_bytes > other_bytes ? card_bytes - other_bytes : other_bytes - card_bytes;
    return off <= card_bytes / CARD_SIZE_MATCH_PART;
}

// the counter row of one card, only when the match is certain: one card of this name and size among those of its
// backend, one adapter of Windows like it, one row for that adapter. nullptr otherwise: the rows carry no name,
// the engine's list carries no number, and two equal cards cannot be told apart
static const card_counter_row * counter_row_of(const aidev_plan::card_fact &              card,
                                               const std::vector<aidev_plan::card_fact> & cards,
                                               const card_memory_reading &                reading) {
    const std::string name    = card_name_key(card.description);
    int               in_list = 0;
    for (const auto & other : cards) {
        in_list += other.backend == card.backend && !other.shared_memory && card_name_key(other.description) == name &&
                   same_card_size(card.mem_total, other.mem_total);
    }
    const windows_adapter * adapter  = nullptr;
    int                     adapters = 0;
    for (const auto & a : reading.adapters) {
        if (card_name_key(a.description) == name && same_card_size(card.mem_total, a.dedicated_bytes)) {
            adapter = &a;
            ++adapters;
        }
    }
    if (card.mem_total == 0 || in_list != 1 || adapters != 1) {
        return nullptr;
    }
    const card_counter_row * row  = nullptr;
    int                      rows = 0; // more than one: a card in several parts, or an answer we do not understand
    for (const auto & r : reading.rows) {
        uint64_t luid = 0;
        int      part = 0;
        if (parse_card_counter_instance(r.instance, luid, part) && luid == adapter->luid) {
            row = &r;
            ++rows;
        }
    }
    return rows == 1 ? row : nullptr;
}

std::vector<std::string> apply_system_memory(aidev_plan::pc_facts & facts, const system_memory & m) {
    if (m.commit_limit > 0 && m.commit_used <= m.commit_limit) {
        facts.commit_limit = m.commit_limit;
        facts.commit_used  = m.commit_used;
    }
    std::vector<std::string> log;
    if (!facts.windows) {
        return log; // elsewhere the card check's number counts other programs already
    }
    for (auto & c : facts.cards) {
        if (c.shared_memory) {
            continue; // the counter only counts memory of a card's own
        }
        const card_counter_row * row   = counter_row_of(c, facts.cards, m.cards);
        const bool               sense = row != nullptr && row->bytes >= 0;
        if (sense) {
            // a card with as much in use as it has, or more, is full: 1 MiB free, never 0, which means "not known"
            const uint64_t used = (uint64_t) row->bytes;
            const uint64_t left = used < c.mem_total ? c.mem_total - used : 0;
            const uint64_t real = std::max(left, aidev_plan::MiB);
            // never more than the card check said: the driver keeps some back that no program is counted for
            c.mem_free = c.mem_free > 0 ? std::min(c.mem_free, real) : real;
        }
        log.push_back("card memory of " + c.dev_name + ": " +
                      (sense ? std::to_string((uint64_t) row->bytes / aidev_plan::MiB) + " MiB in use by all programs" :
                               std::string("use by all programs not known")) +
                      ", free " + std::to_string(c.mem_free / aidev_plan::MiB) + " MiB (read in " +
                      std::to_string(m.card_read_ms) + " ms)");
    }
    return log;
}

bool has_card_memory(const aidev_plan::pc_facts & facts) {
    return std::any_of(facts.cards.begin(), facts.cards.end(), [](const aidev_plan::card_fact & c) { return !c.shared_memory; });
}

bool read_in_time(const std::function<card_memory_reading()> & read, int limit_ms, card_memory_reading & out) {
    struct waiting {
        std::mutex              mutex;
        std::condition_variable cv;
        bool                    done = false;
        card_memory_reading     reading;
    };
    const auto w = std::make_shared<waiting>(); // the thread may live longer than this call
    try {
        std::thread([w, read]() {
            card_memory_reading r = read();
            std::lock_guard<std::mutex> lk(w->mutex);
            w->reading = std::move(r);
            w->done    = true;
            w->cv.notify_all();
        }).detach();
    } catch (const std::system_error &) {
        return false;
    }
    std::unique_lock<std::mutex> lk(w->mutex);
    if (!w->cv.wait_for(lk, std::chrono::milliseconds(limit_ms), [&w]() { return w->done; })) {
        return false;
    }
    out = w->reading;
    return true;
}

#ifdef _WIN32
// a function of a Windows library, loaded at run time as nvidia_card_present() does it: the launcher links no
// library for these reads, and imports only what it imported before
static void * system_function(HMODULE lib, const char * name) {
    return lib == nullptr ? nullptr : reinterpret_cast<void *>(GetProcAddress(lib, name));
}

static std::string utf8_of(const wchar_t * text) {
    const int n = WideCharToMultiByte(CP_UTF8, 0, text, -1, nullptr, 0, nullptr, nullptr); // with the ending zero
    if (n <= 1) {
        return "";
    }
    std::string s((size_t) n, '\0');
    WideCharToMultiByte(CP_UTF8, 0, text, -1, &s[0], n, nullptr, nullptr);
    s.resize((size_t) n - 1);
    return s;
}

// the graphics cards as Windows lists them, each with the number the counter knows it by
static std::vector<windows_adapter> list_windows_adapters() {
    std::vector<windows_adapter> out;
    const HMODULE   lib     = LoadLibraryExW(L"dxgi.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    const auto      create  = reinterpret_cast<decltype(&CreateDXGIFactory1)>(system_function(lib, "CreateDXGIFactory1"));
    IDXGIFactory1 * factory = nullptr;
    if (create == nullptr || FAILED(create(__uuidof(IDXGIFactory1), reinterpret_cast<void **>(&factory)))) {
        return out;
    }
    IDXGIAdapter1 * adapter = nullptr;
    for (UINT i = 0; i < 64 && factory->EnumAdapters1(i, &adapter) == S_OK; ++i) {
        DXGI_ADAPTER_DESC1 desc = {};
        if (SUCCEEDED(adapter->GetDesc1(&desc)) && (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) == 0) {
            windows_adapter a;
            a.luid            = ((uint64_t) (uint32_t) desc.AdapterLuid.HighPart << 32) | (uint32_t) desc.AdapterLuid.LowPart;
            a.description     = utf8_of(desc.Description);
            a.dedicated_bytes = desc.DedicatedVideoMemory;
            out.push_back(a);
        }
        adapter->Release();
    }
    factory->Release();
    return out;
}

// the counter "GPU Adapter Memory \ Dedicated Usage": a row for each card, what all programs hold there. asked by
// its English name, so it is found on Windows in any language. no other program is started for it
static std::vector<card_counter_row> read_card_counter() {
    std::vector<card_counter_row> out;
    const HMODULE lib         = LoadLibraryExW(L"pdh.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    const auto    open_query  = reinterpret_cast<decltype(&PdhOpenQueryW)>(system_function(lib, "PdhOpenQueryW"));
    const auto    add_counter = reinterpret_cast<decltype(&PdhAddEnglishCounterW)>(system_function(lib, "PdhAddEnglishCounterW"));
    const auto    collect     = reinterpret_cast<decltype(&PdhCollectQueryData)>(system_function(lib, "PdhCollectQueryData"));
    const auto    values      = reinterpret_cast<decltype(&PdhGetFormattedCounterArrayW)>(system_function(lib, "PdhGetFormattedCounterArrayW"));
    const auto    close_query = reinterpret_cast<decltype(&PdhCloseQuery)>(system_function(lib, "PdhCloseQuery"));
    if (open_query == nullptr || add_counter == nullptr || collect == nullptr || values == nullptr || close_query == nullptr) {
        return out;
    }
    PDH_HQUERY query = nullptr;
    if (open_query(nullptr, 0, &query) != ERROR_SUCCESS) {
        return out;
    }
    PDH_HCOUNTER counter = nullptr;
    if (add_counter(query, L"\\GPU Adapter Memory(*)\\Dedicated Usage", 0, &counter) == ERROR_SUCCESS &&
        collect(query) == ERROR_SUCCESS) {
        DWORD bytes = 0;
        DWORD count = 0;
        if (values(counter, PDH_FMT_LARGE, &bytes, &count, nullptr) == (PDH_STATUS) PDH_MORE_DATA && bytes > 0) {
            // the names lie in the same block, behind the items
            std::vector<PDH_FMT_COUNTERVALUE_ITEM_W> items(bytes / sizeof(PDH_FMT_COUNTERVALUE_ITEM_W) + 1);
            if (values(counter, PDH_FMT_LARGE, &bytes, &count, items.data()) == ERROR_SUCCESS) {
                for (DWORD i = 0; i < count; ++i) {
                    const DWORD state = items[i].FmtValue.CStatus;
                    if (state != PDH_CSTATUS_VALID_DATA && state != PDH_CSTATUS_NEW_DATA) {
                        continue;
                    }
                    card_counter_row row;
                    row.instance = utf8_of(items[i].szName);
                    row.bytes    = items[i].FmtValue.largeValue;
                    out.push_back(row);
                }
            }
        }
    }
    close_query(query);
    return out; // the libraries stay loaded: a counter provider can leave work behind
}

// what the system can promise to all programs together (RAM + page file), and what it has promised
static void read_commit(uint64_t & limit, uint64_t & used) {
    typedef BOOL (WINAPI * performance_fn)(PPERFORMANCE_INFORMATION, DWORD);
    const auto read = reinterpret_cast<performance_fn>(
        system_function(GetModuleHandleW(L"kernel32.dll"), "K32GetPerformanceInfo"));
    PERFORMANCE_INFORMATION info = {};
    info.cb = sizeof(info);
    if (read != nullptr && read(&info, sizeof(info))) {
        limit = (uint64_t) info.CommitLimit * info.PageSize;
        used  = (uint64_t) info.CommitTotal * info.PageSize;
    }
}
#endif

system_memory read_system_memory(bool cards) {
    system_memory m;
#ifdef _WIN32
    read_commit(m.commit_limit, m.commit_used);
    if (cards) {
        // the counter service of a PC can be slow or stuck: asked on its own thread, given up after the limit
        const auto from = std::chrono::steady_clock::now();
        read_in_time([]() {
            card_memory_reading r;
            r.adapters = list_windows_adapters();
            if (!r.adapters.empty()) {
                r.rows = read_card_counter();
            }
            return r;
        }, CARD_MEMORY_LIMIT_MS, m.cards);
        m.card_read_ms = (int) std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now() - from).count();
    }
#else
    (void) cards;
#endif
    return m;
}
