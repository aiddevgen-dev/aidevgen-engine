// aidevgen launcher v1.2.4: the facts of the PC, pure part (text parsing and decisions; the OS calls are in
// launcher-main.cpp)

#include "launcher-detect.h"

#include <algorithm>
#include <cctype>
#include <map>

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

    p.gpus = parse_list_devices(lines);
    const bool listed_any = !p.gpus.empty() || !integrated_devices(lines).empty();

    // no list, or an error and an empty list: the check itself failed
    if (!list_seen || (exit_code != 0 && !listed_any)) {
        p.state   = aidev_plan::probe_state::failed;
        p.message = old_driver && context.nvidia_card != 0 ? MSG_FAILED_DRIVER : MSG_FAILED;
        p.gpus.clear();
        return p;
    }

    p.state = aidev_plan::probe_state::ok;
    mark_refused(refused_card_names(lines), p.gpus, p.unusable_devices);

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
        if (p.gpus.empty()) {
            p.state   = aidev_plan::probe_state::failed;
            p.message = MSG_FAILED_DRIVER;
        } else {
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

// every card once: a card listed as CUDA and as Vulkan is kept as CUDA. best first
static std::vector<aidev_plan::card_fact> cards_from_probe(const card_probe & probe) {
    std::vector<aidev_plan::card_fact> cards;
    for (const bool cuda_pass : { true, false }) {
        const size_t      cuda_cards = cuda_pass ? 0 : cards.size();
        std::vector<bool> paired(cuda_cards, false);
        for (const auto & g : probe.gpus) {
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
                if (!paired[i] && cards[i].usable && c.vendor == "nvidia" &&
                    card_name_key(cards[i].description) == card_name_key(c.description)) {
                    paired[i] = twin = true;
                }
            }
            if (!twin) {
                cards.push_back(c);
            }
        }
    }
    std::stable_sort(cards.begin(), cards.end(),
                     [](const aidev_plan::card_fact & a, const aidev_plan::card_fact & b) {
                         if (a.usable != b.usable) {
                             return a.usable;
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
