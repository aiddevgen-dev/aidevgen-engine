#include "launcher-core.h"

#include "aidev-plan.h"
#include "launcher-ui.h" // chat_full_text

#include <algorithm>
#include <cctype>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <map>
#include <set>

// pure logic only: no OS calls in this file, so the unit test builds without an engine

static const uint64_t MiB = 1024ull * 1024;
static const uint64_t GiB = 1024ull * 1024 * 1024;

// the card cache of the --force plans; a planned setup brings its own size (common/aidev-plan-place.cpp)
static const int      MOE_CACHE_CAP   = 7488; // MiB
// CUDA: the cache gets the free video memory that the rest of the model does not need
static const int      CUDA_CACHE_CAP     = 7056; // MiB, the largest size measured
static const int      CUDA_CACHE_RESERVE = 4000; // MiB for the other weights, the buffers and the drafter
static const int      CUDA_CACHE_FLOOR   = 1000; // MiB, the smallest size measured
static const int      CUDA_CACHE_SMALL   = 1500; // MiB, below this the CPU computes a share of the experts
// the engine keeps up to 8 GiB of old prompts in RAM by default (common.h:669); --cache-ram sizes that
// down from free RAM instead, so a tight PC isn't left thrashing on a model that barely fits (upstream
// issue #33970: 30 GB RAM, mmap'd experts, 3s -> 364s per request until --cache-ram 0)
static const int      CACHE_RAM_FLOOR_MIB = 1024;
static const int      CACHE_RAM_CAP_MIB   = 8192;
static const int      MIN_THREADS     = 4;
static const int      PORT_FIRST      = 8080;
static const int      PORT_LAST       = 8089;
static const int      PORT_HAND_FIRST = 1024;  // what --port takes (launcher-options.cpp)
static const int      PORT_HAND_LAST  = 65535;
static const int      SYSTEM_MEMORY_SIGNAL = 9; // SIGKILL, what Linux ends a process with when the memory runs out

// plain ASCII only in user-facing text (constraints.md): these used to be U+2192/U+2026/U+2014
static const char * ARROW    = "->";
static const char * ELLIPSIS = "...";
static const char * EM_DASH  = "-";

//
// helpers
//

static std::string to_lower(std::string s) {
    for (auto & c : s) {
        c = (char) std::tolower((unsigned char) c);
    }
    return s;
}

static bool contains(const std::string & s, const char * sub) {
    return s.find(sub) != std::string::npos;
}

static std::string trim(const std::string & s) {
    size_t b = 0;
    size_t e = s.size();
    while (b < e && std::isspace((unsigned char) s[b])) {
        ++b;
    }
    while (e > b && std::isspace((unsigned char) s[e - 1])) {
        --e;
    }
    return s.substr(b, e - b);
}

// whole GB, rounded: a "16 GB" PC reports a little under 16 GiB and should read as 16
static std::string gb_rounded(uint64_t bytes) {
    return std::to_string((bytes + GiB / 2) / GiB) + " GB";
}

static int physical_cores(const hw_info & hw) {
    if (hw.physical_cores > 0) {
        return hw.physical_cores; // measured: right for hybrid CPUs where only the P-cores have SMT
    }
    return hw.smt ? hw.logical_cores / 2 : hw.logical_cores;
}

// reply threads: unchanged (today's rule, P+E physical core count, floored at MIN_THREADS). prompt-
// reading (batch) threads: the P-core-only mask, only once there are at least 4 of them - the research
// round found a hard P-core mask a loss for replies on newer hybrid chips (decode stays on every core),
// but still a win for prompt reading (intel_hybrid_threads.md verdict for decision 1)
static void pick_threads(launch_plan & p, const hw_info & hw) {
    p.threads = std::max(MIN_THREADS, physical_cores(hw));
    if (hw.perf_cores >= 4) {
        p.threads_batch  = hw.perf_cores;
        p.cpu_mask_batch = hw.perf_core_mask;
    }
}

// min(7488, floor(0.6 * free VRAM in MiB)), exact in integers: floor(free * 3 / 5 / MiB)
static int moe_cache_mib(uint64_t vram_free) {
    const uint64_t mib = (vram_free / 5 * 3 + (vram_free % 5) * 3 / 5) / MiB;
    return (int) std::min<uint64_t>((uint64_t) MOE_CACHE_CAP, mib);
}

static int cuda_moe_cache_mib(uint64_t vram_free) {
    const int64_t left = (int64_t) (vram_free / MiB) - CUDA_CACHE_RESERVE;
    return (int) std::max<int64_t>(CUDA_CACHE_FLOOR, std::min<int64_t>(CUDA_CACHE_CAP, left));
}

// the GPU of one backend with the most VRAM; nullptr if none
static const hw_info::gpu * best_gpu(const hw_info & hw, const std::string & backend) {
    const hw_info::gpu * best = nullptr;
    for (const auto & g : hw.gpus) {
        if (g.backend != backend) {
            continue;
        }
        if (best == nullptr || g.vram_total > best->vram_total) {
            best = &g;
        }
    }
    return best;
}

static launch_plan cpu_plan(model_kind m, const hw_info & hw, bool low_ram = false) {
    launch_plan p;
    p.model            = m;
    p.backend          = "CPU";
    p.device           = "none";
    pick_threads(p, hw);
    p.low_ram          = low_ram;
    p.prompt_cache_mib = cache_ram_mib(m, hw.ram_bytes, low_ram);
    return p;
}

static launch_plan gpu_plan(const hw_info::gpu & g, const hw_info & hw) {
    launch_plan p;
    p.model            = model_kind::cherry;
    p.backend          = g.backend;
    p.device           = g.dev_name;
    pick_threads(p, hw);
    p.moe_cache_mib    = moe_cache_mib(g.vram_free);
    if (g.backend == "CUDA") {
        p.moe_cache_mib = cuda_moe_cache_mib(g.vram_free);
        // the card does the work: more reply threads only wait for it
        const bool small = p.moe_cache_mib < CUDA_CACHE_SMALL;
        const int  cores = p.threads_batch > 0 ? p.threads_batch : p.threads;
        p.threads       = small ? std::min(6, cores) : 1;
        p.threads_batch = std::min(small ? 6 : 8, cores);
    }
    p.prompt_cache_mib = cache_ram_mib(model_kind::cherry, hw.ram_bytes, false); // never low-RAM
    return p;
}

//
// the models: every fact comes from the one table (common/aidev-models.inc)
//

const aidev_plan::model_row * model_row_of(model_kind m) {
    // the enum is made from the same rows in the same order, after none
    const size_t i = (size_t) m;
    return i >= 1 && i <= aidev_plan::models().size() ? &aidev_plan::models()[i - 1] : nullptr;
}

model_kind model_kind_of(const std::string & id) {
    for (model_kind m : all_models()) {
        if (model_row_of(m)->id == id) {
            return m;
        }
    }
    return model_kind::none;
}

std::vector<model_kind> all_models() {
    std::vector<model_kind> v;
    for (size_t i = 1; i <= aidev_plan::models().size(); ++i) {
        v.push_back((model_kind) i);
    }
    return v;
}

std::string hf_repo(model_kind m) {
    const auto * row = model_row_of(m);
    return row != nullptr ? row->hf_repo : "";
}

std::string hf_model_file(model_kind m) {
    const auto * row = model_row_of(m);
    return row != nullptr ? row->hf_file : "";
}

std::string mtp_companion_file(model_kind m) {
    // the file must fit the model's own guessing layer, so it is a column of the table, not "any newer head".
    // named "mtphead-", never "mtp-": llama.cpp loads every "mtp-*" file of a repo as a separate draft model
    // (common/download.cpp), and this file only holds the tensors --mtp-override puts into the model itself
    const auto * row = model_row_of(m);
    return row != nullptr ? row->helper_file : "";
}

std::string model_name(model_kind m) {
    const auto * row = model_row_of(m);
    return row != nullptr ? row->name : "";
}

uint64_t model_file_bytes(model_kind m) {
    const auto * row = model_row_of(m);
    return row != nullptr ? row->file_bytes : 0;
}

// whole decimal GB, as Hugging Face shows a file's size
static std::string decimal_gb(uint64_t bytes) {
    return std::to_string((bytes + 500000000ull) / 1000000000ull);
}

static uint64_t largest_model_bytes() {
    uint64_t bytes = 0;
    for (const auto & row : aidev_plan::models()) {
        bytes = std::max(bytes, row.file_bytes);
    }
    return bytes;
}

std::string model_download_size(model_kind m) {
    if (m != model_kind::none) {
        return "about " + decimal_gb(model_file_bytes(m)) + " GB";
    }
    uint64_t smallest = largest_model_bytes();
    for (const auto & row : aidev_plan::models()) {
        smallest = std::min(smallest, row.file_bytes);
    }
    return "about " + decimal_gb(smallest) + "-" + decimal_gb(largest_model_bytes()) + " GB";
}

//
// --force: the fixed setups
//

const std::vector<std::string> & force_names() {
    static const std::vector<std::string> names = { "cpu-kiwi", "cpu-mango", "cpu-lowram", "cuda-cherry", "vulkan-cherry" };
    return names;
}

bool is_force_name(const std::string & which) {
    return std::find(force_names().begin(), force_names().end(), which) != force_names().end();
}

launch_plan force_plan(const std::string & which, const hw_info & hw) {
    if (which == "cpu-kiwi" || which == "cpu-mango" || which == "cpu-lowram") {
        const model_kind m = which == "cpu-mango" ? model_kind::mango : model_kind::kiwi;
        launch_plan p = cpu_plan(m, hw, /* low_ram = */ which == "cpu-lowram");
        p.reason = "Plan forced with --force " + which + ".";
        return p;
    }
    if (which == "cuda-cherry" || which == "vulkan-cherry") {
        const std::string backend = which == "cuda-cherry" ? "CUDA" : "Vulkan";
        const hw_info::gpu * g = best_gpu(hw, backend);
        if (g == nullptr) {
            launch_plan p;
            pick_threads(p, hw);
            p.reason  = "No " + backend + " graphics card was found, so --force " + which +
                        " can't run; start aidevgen without --force to let it choose.";
            return p;
        }
        launch_plan p = gpu_plan(*g, hw);
        p.reason = "Plan forced with --force " + which + ".";
        return p;
    }
    launch_plan p;
    pick_threads(p, hw);
    // the value is not echoed: it can be a dragged-in file path
    p.reason  = "Unknown --force value; use one of cpu-kiwi, cpu-mango, cpu-lowram, cuda-cherry, vulkan-cherry.";
    return p;
}

//
// llama-server command line
//

std::string server_exe_name() {
#ifdef _WIN32
    return "llama-server.exe";
#else
    return "llama-server";
#endif
}

std::string server_impl_lib_name() {
#ifdef _WIN32
    // llama-server.exe is a small stub on Windows; the engine code is in this DLL, next to it
    return "llama-server-impl.dll";
#elif defined(__APPLE__)
    return "libllama-server-impl.dylib";
#else
    return "libllama-server-impl.so";
#endif
}

std::string join_path(const std::string & dir, const std::string & file) {
    if (dir.empty()) {
        return file;
    }
    const char last = dir.back();
    if (last == '/' || last == '\\') {
        return dir + file;
    }
    return dir + "/" + file;
}

int cache_ram_mib(model_kind m, uint64_t ram_bytes, bool low_ram) {
    if (low_ram) {
        return 0; // low-memory mode: the model barely fits already, so no prompt cache at all
    }
    const int64_t avail = (int64_t) ram_bytes - (int64_t) model_file_bytes(m) - (int64_t) (8 * GiB);
    if (avail <= 0) {
        return 0;
    }
    const int64_t mib = avail / (int64_t) MiB; // floor: avail > 0, so truncation toward zero is floor
    if (mib < CACHE_RAM_FLOOR_MIB) {
        return 0;
    }
    if (mib > CACHE_RAM_CAP_MIB) {
        return CACHE_RAM_CAP_MIB;
    }
    return (int) mib;
}

std::vector<std::string> build_args(const launch_plan & p, int port, const std::string & bindir) {
    if (p.model == model_kind::none) {
        return {};
    }

    // the verified production configs; only -hf, -dev, -t, --moe-cache-mib, --cache-ram and --port vary.
    // low_ram keeps -nr (repacked tensors are not mmap-backed) but switches -lm to
    // mmap and adds --ctx-checkpoints 1; it is the only measured 16 GiB config, so it also drops every
    // --spec-* flag below (MTP with CPU-resident experts lost 27-50% there, upstream #34485)
    std::vector<std::string> args = {
        join_path(bindir, server_exe_name()),
        "-hf", hf_repo(p.model),
        "--hf-file", hf_model_file(p.model),
        "-dev", p.device,
        "-ngl", p.model == model_kind::cherry ? "99" : "0",
        "-ot", "per_layer_token_embd.weight=CPU",
        "-lm", p.low_ram ? "mmap" : "none",
        "--lazy-mode", "off",
        "-nr",
        "-c", "8192",
        "-np", "1",
        "--jinja",
        "-t", std::to_string(p.threads),
#ifdef _WIN32
        // the engine itself maps this to ABOVE_NORMAL_PRIORITY_CLASS (common.cpp:488-506); paired with
        // the launcher turning off power throttling for the child process, see launcher-main.cpp
        "--prio", "1",
#endif
    };

    const bool cuda = p.model == model_kind::cherry && p.backend == "CUDA";

    if (!p.cpu_mask_batch.empty()) {
        // prompt reading only, on hybrid CPUs' P-cores; reply threads above are untouched (non-strict
        // default - no --cpu-strict-batch - so the OS still picks which P-core logical CPU each thread
        // lands on, see intel_hybrid_threads.md section 0)
        args.push_back("-tb");
        args.push_back(std::to_string(p.threads_batch));
        args.push_back("-Cb");
        args.push_back(p.cpu_mask_batch);
    } else if (cuda && p.threads_batch > 0) {
        args.push_back("-tb");
        args.push_back(std::to_string(p.threads_batch));
    }

    if (p.low_ram) {
        args.push_back("--ctx-checkpoints");
        args.push_back("1");
    }

    if (p.model == model_kind::cherry) {
        std::vector<std::string> gpu = {
            "-fa", "on",
            "-ub", "1024",
        };
        if (cuda) {
            // keeps the experts of the drafter (block 40) on the card. The first -ot that matches wins: keep before -cmoe
            gpu.push_back("-ot");
            gpu.push_back("blk\\.40\\.ffn_.*_exps=" + p.device);
        }
        const std::vector<std::string> cache = {
            "-cmoe",
            "--moe-cache-mib", std::to_string(p.moe_cache_mib),
            "--moe-cache-cpu-share", cuda && p.moe_cache_mib < CUDA_CACHE_SMALL ? "0.25" : "0",
            "--spec-type", "draft-mtp,ngram-mod",
            "--spec-draft-n-max", "2",
            "--spec-draft-p-min", "0",
            "--spec-draft-n-ubatch", "32",
        };
        gpu.insert(gpu.end(), cache.begin(), cache.end());
        if (cuda) {
            // idle threads sleep, they do not spin while the card computes
            gpu.push_back("--poll");
            gpu.push_back("0");
        }
        args.insert(args.end(), gpu.begin(), gpu.end());
    } else if (!p.low_ram) {
        const std::vector<std::string> cpu = {
            "--spec-type", "draft-mtp",
            "--spec-draft-n-min", "0",
            // 3, not 1: matches the HF cards' own measured command (--mtp-override's whole point is
            // a better drafter proposing more tokens ahead; at n-max 1 there's only one token for a
            // better head to improve, which is most of why this used to show ~no gain). Speculative
            // decoding verifies every token regardless of depth, so this is a speed-only change.
            "--spec-draft-n-max", "3",
            "--spec-draft-p-min", "0",
            // relative: the child runs with its working directory = bindir, and llama-server opens this
            // with a narrow ifstream, which an absolute path in a non-ASCII folder name would break
            "--spec-draft-vocab", "draft_vocab_65536.txt",
        };
        args.insert(args.end(), cpu.begin(), cpu.end());
    }

    // --mtp-override: on by default whenever the caller resolved the companion file (see
    // mtp_override_path's own comment in launcher-core.h). Never set for low_ram (no --spec-* flags
    // there at all, so there is nothing for an override to apply to) or when resolution failed/hasn't
    // happened -- the server still starts, just without the swapped drafter head, same as today.
    if (!p.low_ram && !p.mtp_override_path.empty()) {
        args.push_back("--mtp-override");
        args.push_back(p.mtp_override_path);
    }

    // the engine keeps up to 8 GiB of old prompts in RAM by default; always set explicitly so a tight PC
    // never inherits that (prompt_cache_mib is sized from free RAM by cache_ram_mib(), 0 in low_ram)
    args.push_back("--cache-ram");
    args.push_back(std::to_string(p.prompt_cache_mib));

    // default launch = the fastest measured config, zero env vars/flags required (user decision);
    // --exact on the aidevgen command line swaps this to the lossless profile instead. Applies to
    // every model/device, including low_ram -- balanced is still measured faster there too; only the
    // --spec-* drafting flags above are dropped for low_ram, unrelated to this flag. CUDA plans are
    // always exact: balanced is only 6% faster there and less accurate
    args.push_back("--dld-profile");
    args.push_back(p.exact_mode || cuda ? "exact" : "balanced");

    const std::vector<std::string> net = {
        "--port", std::to_string(port),
        "--host", "127.0.0.1",
        // same-origin only: other websites open in the browser can't call the local server; the
        // built-in chat page is served by the server itself and is unaffected
        "--cors-origins", "localhost",
    };
    args.insert(args.end(), net.begin(), net.end());
    return args;
}

const std::vector<std::string> & cpu_speed_flags() {
    static const std::vector<std::string> flags = {
        "AIDEV_RANGEKERN", "AIDEV_HC_FAST", "AIDEV_FUSED_GATE", "AIDEV_GDN_STATE_DIRECT", "AIDEV_SKIP_EMPTY",
        "AIDEV_SMALLFOLDS", "AIDEV_QSAHOIST", "AIDEV_MASK_SKIP", "AIDEV_AUTO_TOPOLOGY", "AIDEV_SPEC_GATE",
    };
    return flags;
}

std::vector<std::pair<std::string, std::string>> build_env(const launch_plan & p) {
    if (p.model == model_kind::none || p.model == model_kind::cherry) {
        return {};
    }
    std::vector<std::pair<std::string, std::string>> env;
    for (const auto & f : cpu_speed_flags()) {
        env.emplace_back(f, "1");
    }
    if (p.low_ram) {
        env.emplace_back("AIDEV_RAM_TIER", "auto");
        env.emplace_back("AIDEV_EXPERT_PREFETCH", "1");
    }
    return env;
}

int pick_port(const std::function<bool(int)> & is_free, int by_hand) {
    if (by_hand > 0) {
        return is_free(by_hand) ? by_hand : -1;
    }
    for (int port = PORT_FIRST; port <= PORT_LAST; ++port) {
        if (is_free(port)) {
            return port;
        }
    }
    return -1;
}

// the rules CommandLineToArgvW and the MSVC CRT use to split a command line, inverted
std::string win_cmdline(const std::vector<std::string> & argv) {
    std::string out;
    for (size_t i = 0; i < argv.size(); ++i) {
        const std::string & a = argv[i];
        if (i > 0) {
            out += ' ';
        }
        if (!a.empty() && a.find_first_of(" \t\n\v\"") == std::string::npos) {
            out += a;
            continue;
        }
        out += '"';
        size_t n_backslash = 0;
        for (char c : a) {
            if (c == '\\') {
                ++n_backslash;
                continue;
            }
            if (c == '"') {
                out.append(n_backslash * 2 + 1, '\\'); // escape the backslashes and the quote
            } else {
                out.append(n_backslash, '\\');         // backslashes not before a quote are literal
            }
            n_backslash = 0;
            out += c;
        }
        out.append(n_backslash * 2, '\\');             // so they don't escape the closing quote
        out += '"';
    }
    return out;
}

//
// output filter
//

// llama-server's log lines start with "<h>.<mm>.<sss>.<uuu> <L> " where L is the level (I/W/E/D);
// returns the level letter, or 0 when the line has no such prefix (raw prints, early argument errors)
static char log_level(const std::string & line) {
    const size_t sp = line.find(' ');
    if (sp == std::string::npos || sp == 0 || sp + 2 >= line.size()) {
        return 0;
    }
    int dots = 0;
    for (size_t i = 0; i < sp; ++i) {
        const char c = line[i];
        if (c == '.') {
            ++dots;
        } else if (!std::isdigit((unsigned char) c)) {
            return 0;
        }
    }
    const char level = line[sp + 1];
    if (dots != 3 || line[sp + 2] != ' ' || std::string("IWEDN").find(level) == std::string::npos) {
        return 0;
    }
    return level;
}

line_class classify_line(const std::string & line) {
    if (contains(line, "tokens per second") && contains(line, "eval time") && !contains(line, "prompt eval time")) {
        return line_class::tokens_per_second;
    }
    if (contains(line, "listening on http")) {
        return line_class::listening;
    }
    // tools/server/server-context.cpp: SRV_INF("loading model '%s'") -> "srv    load_model: loading model '...'"
    if (contains(line, "load_model: loading model")) {
        return line_class::loading;
    }
    if (contains(line, "%|") || contains(line, "MB/s")) {
        return line_class::progress;
    }
    const char level = log_level(line);
    if (level != 0) {
        // the server says how bad it is; trust that over keywords
        return level == 'E' ? line_class::error : line_class::noise;
    }
    const std::string low = to_lower(line);
    if (contains(low, "error") || contains(low, "failed")) {
        return line_class::error;
    }
    return line_class::noise;
}

static const long MIN_SPEED_TOKENS = 8; // shorter replies say nothing useful about speed

// the speed in a reply's timing line, also as the server wrote it (`word`); 0 when the line says nothing useful
static double parse_reply_speed(const std::string & line, std::string & word) {
    // "... eval time =   12210.41 ms /   256 tokens (   47.88 ms per token,    20.88 tokens per second)"
    const size_t eval = line.find("eval time");
    const size_t tps  = line.find(" tokens per second");
    if (eval == std::string::npos || tps == std::string::npos || tps < eval) {
        return 0;
    }
    // the reply length: the number after the '/'
    const size_t slash = line.find('/', eval);
    if (slash == std::string::npos || slash > tps) {
        return 0;
    }
    char * end = nullptr;
    const long n_tokens = std::strtol(line.c_str() + slash + 1, &end, 10);
    if (end == line.c_str() + slash + 1 || n_tokens < MIN_SPEED_TOKENS) {
        return 0;
    }
    // the speed: the word right before " tokens per second", a finite positive number
    size_t b = tps;
    while (b > 0 && line[b - 1] != ' ') {
        --b;
    }
    word = line.substr(b, tps - b);
    if (word.empty()) {
        return 0;
    }
    const double v = std::strtod(word.c_str(), &end);
    if (end != word.c_str() + word.size() || !std::isfinite(v) || v <= 0.0) {
        return 0;
    }
    return v;
}

std::string speed_text(const std::string & line) {
    std::string word;
    return parse_reply_speed(line, word) > 0 ? "Reply speed: " + word + " tokens per second" : "";
}

double reply_speed(const std::string & line) {
    std::string word;
    return parse_reply_speed(line, word);
}

std::string runtime_notice(const std::string & line, int limit) {
    const std::string low = to_lower(line);
    if (contains(low, "exceeds the available context size") || contains(low, "larger than the max context size")) {
        return chat_full_text(limit);
    }
    return "";
}

int chat_tokens_in_line(const std::string & line, int * slot, bool * cut) {
    static const std::string KEY = "stop processing: n_tokens = ";
    const size_t at = line.find(KEY);
    if (at == std::string::npos) {
        return -1;
    }
    const char * number = line.c_str() + at + KEY.size();
    char *       end    = nullptr;
    const long long n   = std::isdigit((unsigned char) *number) ? std::strtoll(number, &end, 10) : -1;
    if (n < 0 || n > INT_MAX || (*end != ',' && *end != '\0' && *end != ' ')) {
        return -1;
    }
    if (slot != nullptr) {
        const size_t id = line.rfind(" id ", at);
        *slot = id == std::string::npos ? 0 : std::atoi(line.c_str() + id + 4);
    }
    if (cut != nullptr) {
        static const std::string CUT = "truncated = ";
        const size_t             t   = line.find(CUT, at);
        *cut = t != std::string::npos && std::atoi(line.c_str() + t + CUT.size()) != 0;
    }
    return (int) n;
}

bool chat_fill_watch::nearly_full(int slot, int used, int limit) {
    if (limit <= 0 || (int64_t) used * 100 < (int64_t) limit * NEARLY_FULL_PERCENT) {
        said_.erase(slot);
        return false;
    }
    return said_.insert(slot).second;
}

// sum of every `"key":<number>` in s
static uint64_t sum_json_field(const std::string & s, const std::string & key) {
    const std::string pat = "\"" + key + "\"";
    uint64_t sum = 0;
    for (size_t pos = s.find(pat); pos != std::string::npos; pos = s.find(pat, pos + pat.size())) {
        size_t i = pos + pat.size();
        while (i < s.size() && (s[i] == ' ' || s[i] == ':')) {
            ++i;
        }
        uint64_t v = 0;
        while (i < s.size() && std::isdigit((unsigned char) s[i])) {
            v = v * 10 + (uint64_t) (s[i] - '0');
            ++i;
        }
        sum += v;
    }
    return sum;
}

// true when every file of a download_progress event is a helper file ("mtphead-", see mtp_companion_file):
// the keys of its progress map are the files' addresses, each followed by its own done and total
static bool only_helper_files(const std::string & event) {
    static const std::string KEY_END = ".gguf\":";
    size_t files   = 0;
    size_t helpers = 0;
    for (size_t at = event.find(KEY_END); at != std::string::npos; at = event.find(KEY_END, at + KEY_END.size())) {
        const size_t quote = event.rfind('"', at);
        const size_t slash = event.rfind('/', at);
        const size_t name  = slash != std::string::npos && (quote == std::string::npos || slash > quote) ? slash + 1 : quote + 1;
        ++files;
        helpers += event.compare(name, 8, "mtphead-") == 0;
    }
    return files > 0 && helpers == files;
}

bool parse_download_progress(const std::string & sse_line, uint64_t & done, uint64_t & total, bool * helper_only) {
    // data: {"model":"...","event":"download_progress","data":{"progress":{"<url>":{"done":N,"total":M},...}}}
    if (sse_line.rfind("data:", 0) != 0 || !contains(sse_line, "\"download_progress\"")) {
        return false;
    }
    done  = sum_json_field(sse_line, "done");
    total = sum_json_field(sse_line, "total");
    if (helper_only != nullptr) {
        *helper_only = only_helper_files(sse_line);
    }
    return total > 0;
}

std::string download_text(uint64_t done, uint64_t total, bool helper) {
    const uint64_t pct = total > 0 ? std::min<uint64_t>(100, done * 100 / total) : 0;
    char buf[128];
    if (helper) {
        // small against the model, so in MB, and it must not read as the model itself
        snprintf(buf, sizeof(buf), "Downloading a small helper file: %.0f of %.0f MB (%d%%)",
                 (double) done / 1e6, (double) total / 1e6, (int) pct);
        return buf;
    }
    // decimal GB (1e9), like Hugging Face and the "about N GB" sizes; RAM and VRAM stay in binary GB
    snprintf(buf, sizeof(buf), "Downloading the AI model (first start only): %.1f of %.1f GB (%d%%)",
             (double) done / 1e9, (double) total / 1e9, (int) pct);
    return buf;
}

bool sse_download_over(const std::string & sse_line) {
    // the server notifies "status_change" (loading) only after the download step, cached model or not
    return sse_line.rfind("data:", 0) == 0 &&
           (contains(sse_line, "\"status_change\"") || contains(sse_line, "\"download_finished\""));
}

bool parse_predicted_per_second(const std::string & json_response_body, double & out) {
    const std::string pat = "\"predicted_per_second\"";
    const size_t      pos = json_response_body.find(pat);
    if (pos == std::string::npos) {
        return false;
    }
    size_t i = pos + pat.size();
    while (i < json_response_body.size() && (json_response_body[i] == ' ' || json_response_body[i] == ':')) {
        ++i;
    }
    const size_t start = i;
    while (i < json_response_body.size() &&
           (std::isdigit((unsigned char) json_response_body[i]) || json_response_body[i] == '.' ||
            json_response_body[i] == '-' || json_response_body[i] == '+' || json_response_body[i] == 'e' ||
            json_response_body[i] == 'E')) {
        ++i;
    }
    if (i == start) {
        return false;
    }
    const std::string number = json_response_body.substr(start, i - start);
    char *            end    = nullptr;
    const double      v      = std::strtod(number.c_str(), &end);
    if (end == nullptr || *end != '\0') {
        return false;
    }
    out = v;
    return true;
}

std::string getting_ready_text(model_kind m) {
    return "Getting the AI model ready. The first start downloads it (" + model_download_size(m) +
           ") and can take a long time; later starts take a minute or two.";
}

std::string loading_text() {
    return std::string("Loading the AI model into memory") + ELLIPSIS + " (this can take a minute or two)";
}

std::string startup_notices::progress(uint64_t done, uint64_t total, bool helper) {
    saw_progress_ = true;
    return download_text(done, total, helper);
}

void startup_notices::download_over() {
    over_ = true;
}

std::string startup_notices::loading_line() {
    if (loading_) {
        return "";
    }
    loading_ = true;
    return loading_text();
}

void startup_notices::listening() {
    up_ = true;
}

std::string startup_notices::tick(int64_t elapsed_ms) {
    // anything the server already told us says more than the timer: the download is visible, or over,
    // or the model is loading (a cached start), or it is up
    if (wait_shown_ || saw_progress_ || over_ || loading_ || up_ || elapsed_ms < WAIT_NOTICE_MS) {
        return "";
    }
    wait_shown_ = true;
    return getting_ready_text(model);
}

//
// GPU list: the output of `llama-server --list-devices`
//

static bool parse_u64(const std::string & s, uint64_t & out) {
    if (s.empty() || s.size() > 20) {
        return false;
    }
    uint64_t v = 0;
    for (char c : s) {
        if (!std::isdigit((unsigned char) c)) {
            return false;
        }
        v = v * 10 + (uint64_t) (c - '0');
    }
    out = v;
    return true;
}

// the engine's device name -> the name of its card library: "CUDA0" -> "CUDA", "Vulkan12" -> "Vulkan", "MTL0" ->
// "Metal"; "" for anything else (CPU, BLAS, RPC, ...)
static std::string gpu_backend_of(const std::string & dev_name) {
    if (dev_name == "GPUOpenCL") {
        return "OpenCL"; // the only one without a number
    }
    size_t digits = dev_name.size();
    while (digits > 0 && std::isdigit((unsigned char) dev_name[digits - 1])) {
        --digits;
    }
    if (digits == dev_name.size()) {
        return ""; // no index
    }
    static const std::pair<const char *, const char *> LIBRARIES[] = {
        { "CUDA", "CUDA" }, { "Vulkan", "Vulkan" },
        { "ROCm", "ROCm" }, { "SYCL", "SYCL" }, { "MTL", "Metal" }, { "OPENVINO", "OpenVINO" }, // v1.2.7
    };
    const std::string name = dev_name.substr(0, digits);
    for (const auto & l : LIBRARIES) {
        if (name == l.first) {
            return l.second;
        }
    }
    return "";
}

// common/arg.cpp appends this to an integrated GPU's --list-devices line (ggml type IGPU)
static const char * IGPU_MARKER = " [integrated]";

static bool ends_with(const std::string & s, const std::string & suffix) {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

std::vector<std::string> integrated_devices(const std::vector<std::string> & lines) {
    // fallback: the Vulkan backend's own device list, "ggml_vulkan: <n> = <name> (<driver>) | uma: <0|1> | ..."
    // (logged at DEBUG level, so only present with verbose logging)
    std::set<std::string> uma;
    for (const auto & l : lines) {
        const size_t at = l.find("ggml_vulkan: ");
        const size_t eq = l.find(" = ", at == std::string::npos ? 0 : at);
        if (at == std::string::npos || eq == std::string::npos || !contains(l, "| uma: 1")) {
            continue;
        }
        const std::string idx = trim(l.substr(at + 13, eq - (at + 13)));
        uint64_t n = 0;
        if (parse_u64(idx, n)) {
            uma.insert("Vulkan" + idx);
        }
    }

    std::vector<std::string> names;
    bool in_list = false;
    for (const auto & raw : lines) {
        const std::string l = trim(raw);
        if (l == "Available devices:") {
            in_list = true;
            continue;
        }
        const size_t colon = l.find(": ");
        if (!in_list || colon == std::string::npos) {
            continue;
        }
        const std::string name = l.substr(0, colon);
        if ((ends_with(l, IGPU_MARKER) || uma.count(name)) &&
            std::find(names.begin(), names.end(), name) == names.end()) {
            names.push_back(name);
        }
    }
    return names;
}

// v1.2.7: the kind of chip in a Snapdragon, from the name the OpenCL library gives it: "QUALCOMM Adreno(TM) 830",
// "QUALCOMM Adreno(TM), OpenCL 3.0 Adreno(TM) 740" (the engine adds the second half where the name has no number),
// "Qualcomm(R) Adreno(TM) X1-85 GPU". the chip decides which weight formats the library computes on the card
static std::string opencl_chip(const std::string & description) {
    const std::string s = to_lower(description);
    std::string       chip = "other";
    for (size_t at = s.find("adreno"); at != std::string::npos; at = s.find("adreno", at + 1)) {
        size_t i = s.find_first_not_of(' ', at + 6);
        if (i != std::string::npos && s.compare(i, 4, "(tm)") == 0) {
            i = s.find_first_not_of(' ', i + 4);
        }
        const std::string after  = i == std::string::npos ? "" : s.substr(i); // "830", "x1-85 gpu"
        const size_t      digits = std::min(after.find_first_not_of("0123456789"), after.size());
        if (digits == 3 && after[0] == '8') {
            return "adreno-a8x";
        }
        if (after.rfind("x1", 0) == 0 || after.rfind("x2", 0) == 0) {
            return "adreno-x";
        }
        chip = "adreno-old";
    }
    return chip;
}

// v1.2.7: what a line of the list says about a card besides its name and memory. false = the device is no card
static bool read_card_kind(hw_info::gpu & g) {
    if (g.backend == "Metal") {
        // the Metal library never marks a chip that shares the RAM. every chip made by Apple does
        const bool apple = g.description.rfind("Apple ", 0) == 0;
        if (apple && g.description.size() > 7 && (g.description[6] == 'M' || g.description[6] == 'A') &&
            std::isdigit((unsigned char) g.description[7])) {
            g.shared_memory = true; // "Apple M4 Pro"
        } else {
            g.why_not = apple ? "In a Mac that is a virtual machine aidevgen runs on the processor." : // "Apple Paravirtual device"
                                "On a Mac with an Intel processor aidevgen runs on the processor.";
        }
    } else if (g.backend == "OpenCL") {
        g.shared_memory = true; // never marked either: a Snapdragon's chip, or graphics built into an Intel processor
        g.chip          = opencl_chip(g.description);
    } else if (g.backend == "OpenVINO") {
        // "GGML_OPENVINO_DEVICE=GPU.1 (selected) - Intel(R) Arc(TM) 140V GPU (16GB)": one entry for each device it knows,
        // the processor too. its [integrated] mark only says that the device is not the selected one
        static const std::string START = "GGML_OPENVINO_DEVICE=";
        if (g.description.rfind(START, 0) != 0) {
            return false;
        }
        const std::string rest = g.description.substr(START.size());
        const size_t      text = rest.find(" - ");
        g.engine_setting       = rest.substr(0, rest.find(' '));
        g.description          = text == std::string::npos ? g.engine_setting : trim(rest.substr(text + 3));
        g.shared_memory        = true;
        return g.engine_setting.rfind("GPU", 0) == 0;
    }
    return true;
}

// the cards of the list. others = false: those that v1.2.6 read, true: the rest (see launcher-core.h)
static std::vector<hw_info::gpu> parse_devices(const std::vector<std::string> & lines, bool others) {
    // integrated GPUs report the system RAM as their memory: never a candidate for the GPU plan of v1.2.6
    const std::vector<std::string> igpus = integrated_devices(lines);
    const std::set<std::string>    integrated(igpus.begin(), igpus.end());

    std::vector<hw_info::gpu> gpus;
    bool in_list = false;
    for (const auto & raw : lines) {
        std::string l = trim(raw);
        if (l == "Available devices:") {
            in_list = true;
            continue;
        }
        if (!in_list) {
            continue;
        }
        if (ends_with(l, IGPU_MARKER)) {
            l.resize(l.size() - std::string(IGPU_MARKER).size());
        }
        // "<name>: <description> (<total> MiB, <free> MiB free)"
        const size_t colon = l.find(": ");
        const size_t mem   = l.rfind(" (");
        if (colon == std::string::npos || mem == std::string::npos || mem < colon || l.back() != ')') {
            continue;
        }
        hw_info::gpu g;
        g.dev_name    = l.substr(0, colon);
        g.backend     = gpu_backend_of(g.dev_name);
        g.description = trim(l.substr(colon + 2, mem - (colon + 2)));
        if (g.backend.empty()) {
            continue;
        }
        const bool as_in_126 = (g.backend == "CUDA" || g.backend == "Vulkan") && !integrated.count(g.dev_name);
        if (as_in_126 == others) {
            continue;
        }
        if (others) {
            g.shared_memory = integrated.count(g.dev_name) != 0;
            // "-dev" reaches only the first device of a name: the OpenCL library calls every one of its devices the same
            if (!read_card_kind(g) || std::any_of(gpus.begin(), gpus.end(),
                                                  [&g](const hw_info::gpu & o) { return o.dev_name == g.dev_name; })) {
                continue;
            }
        }
        const std::string inner = l.substr(mem + 2, l.size() - 1 - (mem + 2)); // "<total> MiB, <free> MiB free"
        const size_t comma = inner.find(" MiB, ");
        if (comma == std::string::npos || inner.size() < 9 || inner.compare(inner.size() - 9, 9, " MiB free") != 0) {
            continue;
        }
        uint64_t total_mib = 0;
        uint64_t free_mib  = 0;
        if (!parse_u64(inner.substr(0, comma), total_mib) ||
            !parse_u64(inner.substr(comma + 6, inner.size() - 9 - (comma + 6)), free_mib)) {
            continue;
        }
        g.vram_total = total_mib * MiB;
        g.vram_free  = free_mib * MiB;
        gpus.push_back(g);
    }
    return gpus;
}

std::vector<hw_info::gpu> parse_list_devices(const std::vector<std::string> & lines) {
    return parse_devices(lines, false);
}

std::vector<hw_info::gpu> parse_other_devices(const std::vector<std::string> & lines) {
    return parse_devices(lines, true);
}

// a real device row (common/arg.cpp common_print_available_devices): "<name>: <description> (<total>
// MiB, <free> MiB free)", optionally ending " [integrated]". stricter than a bare "contains ': '" so a
// stray verbose-logging line that happens to contain ": " (but isn't this shape) is never mistaken for
// the end of the list, shortening the N10 wait prematurely
static bool looks_like_device_row(const std::string & l) {
    std::string tail = l;
    if (ends_with(tail, IGPU_MARKER)) {
        tail.resize(tail.size() - std::string(IGPU_MARKER).size());
    }
    const size_t colon = tail.find(": ");
    const size_t mem    = tail.rfind(" (");
    return colon != std::string::npos && mem != std::string::npos && mem > colon && ends_with(tail, " MiB free)");
}

bool list_devices_complete(const std::vector<std::string> & lines, const std::string & pending) {
    if (!pending.empty()) {
        return false; // a line is still being written; its row (or a later one) isn't in `lines` yet
    }
    bool in_list = false;
    bool saw_row = false;
    for (const auto & raw : lines) {
        const std::string l = trim(raw);
        if (l == "Available devices:") {
            in_list = true; // common_print_available_devices always prints this first
            saw_row = false;
            continue;
        }
        if (in_list && (l == "(none)" || looks_like_device_row(l))) {
            saw_row = true; // a device row, or "(none)" when there is no GPU: either ends the list
        }
    }
    return in_list && saw_row;
}

int physical_cores_from_cpuinfo(const std::string & cpuinfo, int logical) {
    std::set<std::pair<std::string, std::string>> cores; // (physical id, core id)
    std::string phys;
    std::string core;
    int siblings  = 0;
    int cpu_cores = 0;

    auto end_block = [&]() {
        if (!core.empty()) {
            cores.emplace(phys, core);
        }
        phys.clear();
        core.clear();
    };

    size_t start = 0;
    while (start <= cpuinfo.size()) {
        size_t nl = cpuinfo.find('\n', start);
        if (nl == std::string::npos) {
            nl = cpuinfo.size();
        }
        const std::string line = cpuinfo.substr(start, nl - start);
        start = nl + 1;

        const size_t colon = line.find(':');
        if (trim(line).empty()) {
            end_block(); // a blank line ends one processor's block
            continue;
        }
        if (colon == std::string::npos) {
            continue;
        }
        const std::string key   = trim(line.substr(0, colon));
        const std::string value = trim(line.substr(colon + 1));
        if (key == "physical id") {
            phys = value;
        } else if (key == "core id") {
            core = value;
        } else if (key == "siblings" && siblings == 0) {
            siblings = std::atoi(value.c_str());
        } else if (key == "cpu cores" && cpu_cores == 0) {
            cpu_cores = std::atoi(value.c_str());
        }
    }
    end_block();

    if (!cores.empty()) {
        return (int) cores.size();
    }
    if (siblings > 0 && cpu_cores > 0 && logical > 0) {
        return std::max(1, logical * cpu_cores / siblings);
    }
    return 0;
}

void detect_perf_cores(const std::vector<cpu_core_class> & cores, int & perf_cores, std::string & perf_core_mask) {
    perf_cores = 0;
    perf_core_mask.clear();
    if (cores.empty()) {
        return; // topology unknown: nothing to report
    }

    int  max_class = cores.front().efficiency_class;
    int  min_class = cores.front().efficiency_class;
    bool over_64   = false;
    for (const auto & c : cores) {
        max_class = std::max(max_class, c.efficiency_class);
        min_class = std::min(min_class, c.efficiency_class);
        for (int id : c.logical_cpus) {
            if (id < 0 || id >= 64) {
                over_64 = true;
            }
        }
    }
    if (max_class == min_class) {
        return; // every core reports the same class: no hybrid split
    }

    int      count = 0;
    uint64_t mask  = 0;
    for (const auto & c : cores) {
        if (c.efficiency_class != max_class) {
            continue;
        }
        ++count;
        for (int id : c.logical_cpus) {
            if (id >= 0 && id < 64) {
                mask |= (1ull << id);
            }
        }
    }
    perf_cores = count;
    if (!over_64) {
        char buf[20];
        snprintf(buf, sizeof(buf), "0x%llx", (unsigned long long) mask);
        perf_core_mask = buf;
    }
}

std::vector<cpu_core_class> group_linux_cpus(const std::vector<linux_cpu_info> & cpus) {
    // (package_id, core_id) -> index into `out`: groups every HT sibling into the one physical core it
    // belongs to, in first-seen order
    std::map<std::pair<int, int>, size_t> index;
    std::vector<cpu_core_class>           out;
    for (const auto & c : cpus) {
        const auto key = std::make_pair(c.package_id, c.core_id);
        const auto it  = index.find(key);
        if (it == index.end()) {
            index.emplace(key, out.size());
            cpu_core_class rec;
            rec.efficiency_class = c.capacity; // real siblings always agree; the first one wins either way
            rec.logical_cpus.push_back(c.cpu);
            out.push_back(rec);
        } else {
            out[it->second].logical_cpus.push_back(c.cpu);
        }
    }
    return out;
}

bool apply_threads_override(launch_plan & p, const std::string & value, std::string & error) {
    uint64_t n = 0;
    if (!parse_u64(value, n) || n < 1 || n > 256) {
        error = "--threads needs a whole number from 1 to 256.";
        return false;
    }
    p.threads = (int) n;
    p.threads_batch = 0;
    p.cpu_mask_batch.clear();
    return true;
}

//
// console text
//

// the GPU in use; for a CPU plan the biggest GPU found, so people see it was noticed
static const hw_info::gpu * gpu_to_name(const hw_info & hw, const launch_plan & p) {
    const bool on_card = !p.backend.empty() && p.backend != "CPU";
    const hw_info::gpu * g = nullptr;
    for (const auto & cand : hw.gpus) {
        if (on_card) {
            if (cand.dev_name == p.device) {
                g = &cand;
            }
        } else if (g == nullptr || cand.vram_total > g->vram_total) {
            g = &cand;
        }
    }
    // v1.2.7: a setup that computes on one of the other cards names that one. a plan of v1.2.6 never does
    for (const auto & cand : hw.other_gpus) {
        if (on_card && g == nullptr && cand.dev_name == p.device) {
            g = &cand;
        }
    }
    return g;
}

std::string summary_line(const hw_info & hw, const launch_plan & p) {
    const hw_info::gpu * g = gpu_to_name(hw, p);

    std::string s = "Found: ";
    if (g != nullptr) {
        s += (g->description.empty() ? g->dev_name : g->description) + " " + gb_rounded(g->vram_total) + ", ";
    }
    s += gb_rounded(hw.ram_bytes) + " RAM, " + std::to_string(physical_cores(hw)) + " cores";
    if (p.model != model_kind::none) {
        s += std::string(" ") + ARROW + " " + model_name(p.model) + " on " + p.backend;
    }
    return s;
}

// one decimal place, "failed" for a negative value (--benchmark's per-run rows and median)
static std::string tok_s_text(double v) {
    if (v < 0) {
        return "failed";
    }
    char buf[32];
    snprintf(buf, sizeof(buf), "%.2f tokens per second", v);
    return buf;
}

double benchmark_median(const std::vector<double> & tok_s) {
    std::vector<double> good;
    for (double v : tok_s) {
        if (v >= 0) {
            good.push_back(v);
        }
    }
    if (good.empty()) {
        return -1;
    }
    std::sort(good.begin(), good.end());
    const size_t n = good.size();
    return (n % 2 == 1) ? good[n / 2] : (good[n / 2 - 1] + good[n / 2]) / 2.0;
}

static std::string median_tok_s_text(const std::vector<double> & tok_s) {
    const double median = benchmark_median(tok_s);
    return median < 0 ? "no successful runs" : tok_s_text(median);
}

std::string benchmark_speed_text(const std::vector<double> & tok_s, int chats) {
    for (double v : tok_s) {
        if (v >= 0) {
            // the screen's estimate is for all chats together, the test asks one at a time
            return std::string(chats > 1 ? "Measured speed with one chat: " : "Measured speed: ") + median_tok_s_text(tok_s) + ".";
        }
    }
    return "The speed test did not work with this setup.";
}

std::string benchmark_report_text(const hw_info & hw, const launch_plan & p, const std::vector<double> & tok_s,
                                   const std::string & memory_line, const std::string & command) {
    const hw_info::gpu * g = gpu_to_name(hw, p);

    std::string s;
    s += "aidevgen benchmark report\n";
    s += "Cores: " + std::to_string(physical_cores(hw)) + " physical, " + std::to_string(hw.perf_cores) +
         " P-cores\n";
    s += "RAM: " + gb_rounded(hw.ram_bytes) + "\n";
    s += "GPU: " + std::string(g != nullptr ? (g->description.empty() ? g->dev_name : g->description) : "none") +
         "\n";
    if (!command.empty()) {
        s += "Setup: " + command + "\n";
    }
    s += "Model: " + model_name(p.model) + "\n";
    s += "Backend: " + p.backend + "\n";
    s += "Threads: " + std::to_string(p.threads) + "\n";
    s += "Batch threads: " + std::to_string(p.threads_batch) + "\n";
    s += "Cache: " + std::to_string(p.moe_cache_mib) + " MiB\n";
    s += "Prompt cache: " + std::to_string(p.prompt_cache_mib) + " MiB\n";
    s += std::string("Low-RAM mode: ") + (p.low_ram ? "yes" : "no") + "\n";
    s += "Memory: " + (memory_line.empty() ? std::string("unknown") : memory_line) + "\n";
    for (size_t i = 0; i < tok_s.size(); ++i) {
        s += "Run " + std::to_string(i + 1) + ": " + tok_s_text(tok_s[i]) + "\n";
    }
    s += "Median: " + median_tok_s_text(tok_s) + "\n";
    return s;
}

static bool any_line_has(const std::vector<std::string> & lines, std::initializer_list<const char *> needles) {
    for (const auto & l : lines) {
        const std::string low = to_lower(l);
        for (const char * n : needles) {
            if (contains(low, n)) {
                return true;
            }
        }
    }
    return false;
}

model_drive locate_model_drive(const std::function<std::string(const char *)> & getenv) {
    // the order of common/hf-cache.cpp get_cache_directory(); USERPROFILE is its home on Windows, HOME elsewhere
    static const char * vars[] = {
        "LLAMA_CACHE", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_HOME", "XDG_CACHE_HOME", "USERPROFILE", "HOME",
    };
    for (const char * var : vars) {
        const std::string path = getenv(var);
        if (path.empty()) {
            continue;
        }
        model_drive d;
        if (path.size() >= 2 && std::isalpha((unsigned char) path[0]) && path[1] == ':') {
            d.letter = std::string(1, (char) std::toupper((unsigned char) path[0])) + ":";
        } else {
            d.home = std::string(var) == "USERPROFILE" || std::string(var) == "HOME";
        }
        return d;
    }
    model_drive d;
    d.home = true; // llama-server falls back to the user's home folder
    return d;
}

std::string disk_full_message(const model_drive & drive) {
    // the largest model of the table plus 5 GB of room, rounded up to a full 10 GB (40 with today's table)
    const uint64_t    gb         = (largest_model_bytes() + 5000000000ull + 9999999999ull) / 10000000000ull * 10;
    const std::string what_to_do = " is full or can't be written to. Free up at least " + std::to_string(gb) +
                                   " GB there and open aidevgen again.";
    if (!drive.letter.empty()) {
        return "The drive where the AI model is saved (" + drive.letter + ")" + what_to_do;
    }
    if (drive.home) {
        return std::string("Your home folder's drive, where the AI model is saved,") + what_to_do;
    }
    return std::string("The drive where the AI model is saved") + what_to_do;
}

disk_kind disk_kind_from_sysfs(const std::string & rotational, const std::string & removable,
                                const std::string & device_path) {
    const std::string rot = trim(rotational);
    if (rot == "1") {
        return disk_kind::hdd; // a spinning disk is slow even over USB, so this wins outright
    }
    if (rot != "0") {
        return disk_kind::unknown; // missing/unreadable/garbage: fail open
    }
    if (contains(device_path, "/usb")) {
        return disk_kind::removable;
    }
    const std::string rem = trim(removable);
    if (rem == "1") {
        return disk_kind::removable;
    }
    if (rem == "0") {
        return disk_kind::ssd;
    }
    return disk_kind::unknown; // removable missing/unreadable/garbage, and no "/usb" in the path either
}

// why llama-server stopped, from its exit code and E-level lines; the checks run in this order
enum class exit_reason { files_missing, disk, download, memory, port, other };

static exit_reason classify_exit(long long exit_code, const std::vector<std::string> & error_lines) {
    // Windows STATUS_DLL_NOT_FOUND: a file of the zip is missing next to llama-server
    if (exit_code == 0xC0000135ll) {
        return exit_reason::files_missing;
    }
    // before the download check: a full (or unwritable) drive also ends in "download failed". the write
    // error can also be a read-only folder or an antivirus lock, which the sentence allows for
    if (any_line_has(error_lines, { "error writing to file", "no space left on device", "not enough space on the disk" })) {
        return exit_reason::disk;
    }
    // only the lines llama-server prints when the download is what stopped it (tools/server/server.cpp,
    // common/download.cpp): an offline start with a cached model logs harmless "HTTPLIB failed" lines,
    // and one failed attempt ("download failed: ... (status: N)") may be followed by a good retry
    if (any_line_has(error_lines, { "failed to download model", "failed to fetch model metadata",
                                    "download failed after", "download failed for model" })) {
        return exit_reason::download;
    }
    // a first start that gets no model has none of those: the engine only warns, and then loads a model with an empty
    // name. with -hf that means it ended up with no model file (a file that is there is named in the line), see
    // common/common.cpp and tools/server/server-context.cpp. a failed download, except when the engine got the
    // version from the address and could not note it in the model folder (common/hf-cache.cpp): then it is the drive.
    // with the model on a drive that cannot be written that line is harmless, so it counts only here
    if (any_line_has(error_lines, { "failed to load model ''", "failed to load model, ''" })) {
        return any_line_has(error_lines, { "get_repo_commit: error: failed to write file" }) ? exit_reason::disk
                                                                                            : exit_reason::download;
    }
    if (any_line_has(error_lines, { "out of memory", "failed to allocate", "unable to allocate", "bad_alloc",
                                    "outofdevicememory", "outofhostmemory" })) {
        return exit_reason::memory;
    }
    if (any_line_has(error_lines, { "couldn't bind", "address already in use" })) {
        return exit_reason::port;
    }
    return exit_reason::other;
}

std::string exit_message(long long exit_code, const std::vector<std::string> & error_lines, bool log_in_app_folder,
                         const model_drive & drive) {
    switch (classify_exit(exit_code, error_lines)) {
        case exit_reason::files_missing:
            return "Some files aidevgen needs are missing from its folder. "
                   "Extract the whole zip again into a new folder and open aidevgen from there.";
        case exit_reason::disk:
            return disk_full_message(drive);
        case exit_reason::download:
            return "The AI model couldn't be downloaded. "
                   "Check that this PC is connected to the internet, then close this window and open aidevgen again.";
        case exit_reason::memory:
            return "The AI engine ran out of free memory while it was starting. "
                   "Close other programs (especially games and other AI apps), then open aidevgen again.";
        case exit_reason::port:
            return "Another program took the chat port while aidevgen was starting. "
                   "Close this window and open aidevgen again.";
        case exit_reason::other:
            break;
    }
    return std::string("The AI engine stopped unexpectedly. Close this window and open aidevgen again; if it keeps "
                       "happening, the details are in aidevgen-log.txt in ") +
           (log_in_app_folder ? "the aidevgen folder." : "your temp folder.");
}

bool should_retry_on_cpu(long long exit_code, const std::vector<std::string> & error_lines) {
    if (exit_code == 0) {
        return false;
    }
    // out of (video) memory, a GPU error or a driver crash: the processor may still run it. a download, a
    // full drive, a taken port or missing files would fail the same way on the processor
    const exit_reason r = classify_exit(exit_code, error_lines);
    return r == exit_reason::memory || r == exit_reason::other;
}

const char * error_code_name(launcher_exit e) {
    switch (e) {
        case launcher_exit::fine:            return "";
        case launcher_exit::bad_option:      return "bad_option";
        case launcher_exit::cannot_run:      return "cannot_run";
        case launcher_exit::download_failed: return "download_failed";
        case launcher_exit::did_not_start:   return "did_not_start";
        case launcher_exit::port_taken:      return "port_taken";
        case launcher_exit::other:           break;
    }
    return "other";
}

launcher_exit exit_of_engine(long long exit_code, const std::vector<std::string> & error_lines, bool listened,
                             bool port_by_hand) {
    if (listened) {
        return exit_code == 0 ? launcher_exit::fine : launcher_exit::other;
    }
    switch (classify_exit(exit_code, error_lines)) {
        case exit_reason::disk:     return launcher_exit::cannot_run; // the drive became full during the download
        case exit_reason::download: return launcher_exit::download_failed;
        case exit_reason::port:     return port_by_hand ? launcher_exit::port_taken : launcher_exit::did_not_start;
        case exit_reason::files_missing:
        case exit_reason::memory:
        case exit_reason::other:    break;
    }
    return launcher_exit::did_not_start;
}

bool engine_ended_for_memory(int end_signal, bool stopped_by_us) {
    return V126_SYSTEM_MEMORY_STOP && !stopped_by_us && end_signal == SYSTEM_MEMORY_SIGNAL;
}

std::string system_memory_stop_text() {
    return "The system ended the engine because this PC ran out of memory. Start again with a shorter --context or "
           "fewer --chats. Run aidevgen --dothemath to see what fits.";
}

std::string port_busy_message() {
    return "Ports 8080 to 8089 are all in use by other programs. "
           "Close other AI chat or web-server programs, then open aidevgen again.";
}

std::string port_taken_message(int port) {
    return "Port " + std::to_string(port) + " is in use by another program, so aidevgen did not start. "
           "Close that program or give another number with --port.";
}

std::string no_help_page_text(const std::string & closest) {
    return "aidevgen has no help page for that." + (closest.empty() ? "" : " Did you mean --help " + closest + "?") +
           "\nThe help pages are: model, where, profile, context, chats, threads, benchmark, dothemath, json.\n";
}

std::string missing_server_message(bool windows) {
    if (windows) {
        return std::string("This folder is incomplete. Right-click the downloaded zip ") + ARROW +
               " Extract All, then open aidevgen in the extracted folder.";
    }
    return "This folder is incomplete. Extract the whole downloaded archive, then open aidevgen in the extracted folder.";
}

std::string start_failed_message() {
    return "aidevgen couldn't start " + server_exe_name() + ". "
           "Check that your antivirus didn't block or remove it, then open aidevgen again.";
}

std::string unknown_option_message() {
    // the argument is not echoed: a file dropped on aidevgen arrives as its full path
    return "aidevgen doesn't open files or take that option. Just double-click aidevgen on its own to start it "
           "(run aidevgen --help to see the options).";
}

std::string already_running_message() {
    return "aidevgen is already running in another window. Use that window, or close it first and start again.";
}

std::string already_running_opening_text() {
    return std::string("aidevgen is already running ") + EM_DASH + " opening the chat again.";
}

int parse_port_file(const std::string & text) {
    const std::string t = trim(text);
    uint64_t port = 0;
    if (!parse_u64(t, port) || port < (uint64_t) PORT_HAND_FIRST || port > (uint64_t) PORT_HAND_LAST) {
        return -1;
    }
    return (int) port;
}

int parse_http_status(const std::string & response_head) {
    // "HTTP/1.1 200 OK"
    if (response_head.rfind("HTTP/", 0) != 0) {
        return -1;
    }
    const size_t sp = response_head.find(' ');
    if (sp == std::string::npos || sp + 4 > response_head.size()) {
        return -1;
    }
    uint64_t code = 0;
    if (!parse_u64(response_head.substr(sp + 1, 3), code)) {
        return -1;
    }
    return (int) code;
}

//
// Linux: started from a file manager, no terminal
//

const char * terminal_guard_var() {
    return "AIDEVGEN_IN_TERMINAL";
}

bool should_relaunch_in_terminal(bool stdin_tty, bool stdout_tty, const std::function<std::string(const char *)> & getenv) {
    if (stdin_tty || stdout_tty) {
        return false; // a terminal is there (or a terminal user is redirecting the output)
    }
    if (!getenv(terminal_guard_var()).empty()) {
        return false; // already the re-launched copy: never loop
    }
    return !getenv("DISPLAY").empty() || !getenv("WAYLAND_DISPLAY").empty();
}

std::string shell_quote(const std::string & s) {
    std::string out = "'";
    for (char c : s) {
        if (c == '\'') {
            out += "'\\''"; // end quoting, an escaped literal ', resume quoting
        } else {
            out += c;
        }
    }
    out += "'";
    return out;
}

std::vector<std::vector<std::string>> terminal_commands(const std::string & self_exe, const std::vector<std::string> & args) {
    // the concrete emulators first, each by its own documented -e/-x/-- contract: the command after the
    // flag is exec'd as separate argv elements, with no shell re-parsing, so a path with spaces, "'",
    // "(1)" or "$" survives unchanged -
    //   gnome-terminal: "--" ends option parsing, the remainder is the argv to run
    //   konsole, xterm:  "-e" "must be the last option"; everything after it is the command and its argv
    //   xfce4-terminal:  "-x, --execute" "execute the remainder of the command line inside the terminal"
    static const std::vector<std::vector<std::string>> argv_safe_emulators = {
        { "gnome-terminal", "--" },
        { "konsole", "-e" },
        { "xfce4-terminal", "-x" },
        { "xterm", "-e" },
    };
    std::vector<std::vector<std::string>> cmds;
    for (const auto & e : argv_safe_emulators) {
        std::vector<std::string> cmd = e;
        cmd.push_back(self_exe);
        cmd.insert(cmd.end(), args.begin(), args.end());
        cmds.push_back(cmd);
    }
    // x-terminal-emulator last: Debian/Ubuntu's generic alternative can be a symlink to a wrapper script
    // (e.g. gnome-terminal.wrapper) whose "-e" joins the remaining argv elements with spaces and re-parses
    // the result as one shell command line (`sh -c "$joined"`) - splitting a path with spaces into several
    // words. passing the whole command as a single, already shell-quoted string survives that join and
    // re-parse unchanged, however the wrapper (or a real terminal behind the same name) implements it.
    // round 1: this whole function is now only the fallback for when the relaunch script below can't be
    // written (see terminal_script_commands) - kept as-is, and still directly used by that fallback
    std::vector<std::string> quoted_argv = { self_exe };
    quoted_argv.insert(quoted_argv.end(), args.begin(), args.end());
    std::string quoted_cmd;
    for (size_t i = 0; i < quoted_argv.size(); ++i) {
        if (i > 0) {
            quoted_cmd += " ";
        }
        quoted_cmd += shell_quote(quoted_argv[i]);
    }
    cmds.push_back({ "x-terminal-emulator", "-e", quoted_cmd });
    return cmds;
}

// round 1 redesign: instead of relying on each emulator's own -e/-x/-- contract (terminal_commands above),
// write a tiny shell script that does the real relaunch, and hand every emulator the exact same two plain
// ASCII tokens, "sh" and the script's path. Neither token ever needs quoting, so it makes no difference
// whether an emulator's flag takes them as separate argv elements or joins-and-re-splits them as one shell
// string (the Debian/Ubuntu x-terminal-emulator wrapper bug this whole thing started from) - both read the
// same two words either way. the real path and arguments, which can contain anything, never reach the
// emulator at all; they are shell_quote()'d once into the script itself, which a real POSIX sh always
// parses correctly
std::string relaunch_script_text(const std::string & self_exe, const std::vector<std::string> & args) {
    std::string s = "#!/bin/sh\n";
    s += "rm -f -- \"$0\"\n"; // never leave the script behind, whether or not exec below succeeds
    s += "exec " + shell_quote(self_exe);
    for (const auto & a : args) {
        s += " " + shell_quote(a);
    }
    s += "\n";
    return s;
}

// true only if every character of `path` is always one plain shell word, unquoted, on any POSIX sh -
// letters, digits, '/', '.', '_', '-'. the script's path is the one thing that still reaches the emulator
// directly (as the literal token after "sh"), so it must survive even a join-then-resplit-on-whitespace
// wrapper without quoting: no space, no shell metacharacter, nothing non-ASCII
bool is_safe_relaunch_path(const std::string & path) {
    if (path.empty()) {
        return false;
    }
    for (unsigned char c : path) {
        const bool ok = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') ||
                        c == '/' || c == '.' || c == '_' || c == '-';
        if (!ok) {
            return false;
        }
    }
    return true;
}

std::vector<std::string> relaunch_script_dirs(const std::function<std::string(const char *)> & getenv) {
    std::vector<std::string> dirs = { "/tmp" };
    const std::string xdg = getenv("XDG_RUNTIME_DIR");
    if (!xdg.empty()) {
        dirs.push_back(xdg);
    }
    const std::string home = getenv("HOME");
    if (!home.empty()) {
        dirs.push_back(home);
    }
    return dirs;
}

std::string relaunch_script_name(long pid) {
    return "aidevgen-relaunch-" + std::to_string(pid) + ".sh";
}

std::vector<std::vector<std::string>> terminal_script_commands(const std::string & script_path) {
    // same emulator list and order as the original bug report (x-terminal-emulator tried first again): it
    // no longer matters which one goes first, since every one of them gets the identical, quoting-proof
    // "<flag> sh <script_path>" tokens
    static const std::vector<std::vector<std::string>> emulators = {
        { "x-terminal-emulator", "-e" },
        { "gnome-terminal", "--" },
        { "konsole", "-e" },
        { "xfce4-terminal", "-x" },
        { "xterm", "-e" },
    };
    std::vector<std::vector<std::string>> cmds;
    for (const auto & e : emulators) {
        std::vector<std::string> cmd = e;
        cmd.push_back("sh");
        cmd.push_back(script_path);
        cmds.push_back(cmd);
    }
    return cmds;
}

std::string no_terminal_message() {
    return "aidevgen needs a terminal window to show its progress. Open a terminal in this folder and run ./aidevgen";
}

std::vector<std::vector<std::string>> notify_commands(const std::string & message) {
    return {
        { "notify-send", "aidevgen", message },
        { "zenity", "--error", "--title=aidevgen", "--text=" + message },
    };
}

//
// SHA-256 (FIPS 180-4)
//

static const uint32_t SHA256_K[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
};

static uint32_t rotr(uint32_t x, int n) {
    return (x >> n) | (x << (32 - n));
}

sha256_stream::sha256_stream() {
    static const uint32_t init[8] = {
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    };
    for (int i = 0; i < 8; ++i) {
        h_[i] = init[i];
    }
}

void sha256_stream::block(const unsigned char * p) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = ((uint32_t) p[4 * i] << 24) | ((uint32_t) p[4 * i + 1] << 16) | ((uint32_t) p[4 * i + 2] << 8) |
               (uint32_t) p[4 * i + 3];
    }
    for (int i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h_[0];
    uint32_t b = h_[1];
    uint32_t c = h_[2];
    uint32_t d = h_[3];
    uint32_t e = h_[4];
    uint32_t f = h_[5];
    uint32_t g = h_[6];
    uint32_t h = h_[7];
    for (int i = 0; i < 64; ++i) {
        const uint32_t S1  = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
        const uint32_t ch  = (e & f) ^ (~e & g);
        const uint32_t t1  = h + S1 + ch + SHA256_K[i] + w[i];
        const uint32_t S0  = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t t2  = S0 + maj;
        h = g;
        g = f;
        f = e;
        e = d + t1;
        d = c;
        c = b;
        b = a;
        a = t1 + t2;
    }
    h_[0] += a;
    h_[1] += b;
    h_[2] += c;
    h_[3] += d;
    h_[4] += e;
    h_[5] += f;
    h_[6] += g;
    h_[7] += h;
}

void sha256_stream::update(const void * data, size_t len) {
    const unsigned char * p = static_cast<const unsigned char *>(data);
    total_ += len;
    while (len > 0) {
        if (buf_len_ == 0 && len >= 64) {
            block(p);
            p += 64;
            len -= 64;
            continue;
        }
        const size_t n = std::min(len, (size_t) 64 - buf_len_);
        for (size_t i = 0; i < n; ++i) {
            buf_[buf_len_ + i] = p[i];
        }
        buf_len_ += n;
        p += n;
        len -= n;
        if (buf_len_ == 64) {
            block(buf_);
            buf_len_ = 0;
        }
    }
}

std::string sha256_stream::hex() {
    const uint64_t      bits = total_ * 8; // the message length, before the padding below adds to total_
    const unsigned char pad  = 0x80;
    update(&pad, 1);
    const unsigned char zero = 0;
    while (buf_len_ != 56) {
        update(&zero, 1);
    }
    unsigned char len_be[8];
    for (int i = 0; i < 8; ++i) {
        len_be[i] = (unsigned char) (bits >> (56 - 8 * i));
    }
    update(len_be, 8);
    static const char digits[] = "0123456789abcdef";
    std::string out;
    for (int i = 0; i < 8; ++i) {
        for (int j = 28; j >= 0; j -= 4) {
            out += digits[(h_[i] >> j) & 0xf];
        }
    }
    return out;
}

std::string sha256_hex(const std::string & data) {
    sha256_stream s;
    s.update(data.data(), data.size());
    return s.hex();
}

std::string checking_text() {
    return std::string("Checking this PC's hardware") + ELLIPSIS + " (the first start can take a minute or two)";
}

std::string still_checking_gpu_text() {
    return "Still checking the graphics card (the first start after unzipping can take a minute)" +
           std::string(ELLIPSIS);
}
