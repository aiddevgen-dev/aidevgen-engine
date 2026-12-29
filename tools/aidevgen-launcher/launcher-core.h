#pragma once

// aidevgen launcher: the pure part (no OS calls), unit-tested by tests/test-aidevgen-launcher.cpp
//
// what runs on a PC is decided by the plan (common/aidev-plan.h). what is left of the old way here is the
// `--force <plan>` path: force_plan() + build_args() + build_env(), kept as it was, because people and our own
// tests start fixed setups with it. a planned start uses setup_args() / setup_env() (launcher-options.h).

#include <cstddef>
#include <cstdint>
#include <functional>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace aidev_plan {
struct model_row; // common/aidev-plan.h
}

// the drive llama-server's -hf cache lives on (see locate_model_drive): what kind of disk it is, so a
// low-RAM plan can warn that a reply will be extra slow on a spinning disk. "removable" covers USB disks,
// spinning or not alike, there isn't a separate category for it. unknown fails open: never used to refuse
enum class disk_kind { unknown, ssd, hdd, removable };

struct hw_info {
    uint64_t ram_bytes      = 0;     // total physical RAM
    int      logical_cores  = 0;
    bool     smt            = false; // true when (some) cores run two hardware threads
    int      physical_cores = 0;     // measured core count (hybrid CPUs: P + E cores); 0 = unknown,
                                     // then logical / 2 with SMT, else logical
    int      perf_cores     = 0;     // cores in the highest EfficiencyClass, when classes differ across
                                     // the machine (a hybrid CPU); 0 = no hybrid split found, or unknown
    std::string perf_core_mask;      // hex ("0x..", same format --cpu-mask/-Cb accept) of those cores'
                                     // logical CPU ids; "" when perf_cores is 0, or the machine has more
                                     // than 64 logical CPUs (a single hex value can't address a second
                                     // Windows processor group)

    uint64_t  installed_ram_bytes = 0;                   // GetPhysicallyInstalledSystemMemory (Windows);
                                                          // 0 = unknown (always 0 on Linux this release)
    disk_kind model_disk          = disk_kind::unknown;  // the drive the model cache is on; see disk_kind

    // v1.2.6 (Linux in a container): the host's numbers, set only when a container limit lowered ram_bytes or
    // the cores (launcher-detect.h, apply_container_limits); 0 = nothing was lowered
    uint64_t ram_host_bytes = 0;
    int      cores_host     = 0;

    struct gpu {
        std::string backend;          // "CUDA" | "Vulkan", in other_gpus also another name of aidev_plan::libraries()
        std::string dev_name;         // "-dev" value, e.g. "CUDA0"
        uint64_t    vram_free  = 0;
        uint64_t    vram_total = 0;
        std::string description;      // e.g. "NVIDIA GeForce RTX 3060", shown in the summary line
        // v1.2.7, only ever set in other_gpus. the same facts as in aidev_plan::card_fact
        bool        shared_memory = false; // its memory is the PC's RAM
        std::string chip;             // OpenCL: "adreno-a8x" | "adreno-x" | "adreno-old" | "other"
        std::string engine_setting;   // OpenVINO: the value of GGML_OPENVINO_DEVICE that selects it
        std::string why_not;          // not "": this version cannot use it, it is only listed
    };
    // the cards that v1.2.6 saw: CUDA and Vulkan ones with their own memory. --force, the summary line, the speed report
    // and the PC's key (hardware_fingerprint) read this list, so nothing else may ever be put into it
    std::vector<gpu> gpus;
    // v1.2.7: every other card: built-in graphics and the cards of the other libraries. only the plan reads them
    std::vector<gpu> other_gpus;
};

// one entry per row of the model table, made from the table itself, so a new row is all a new model needs
enum class model_kind {
    none,
#define AIDEV_MODEL(id_, ...) id_,
#include "aidev-models.inc"
#undef AIDEV_MODEL
};
// the row of a model; nullptr for none. every model_* / hf_* function below only reads this row
const aidev_plan::model_row * model_row_of(model_kind m);
// the model of a row id ("kiwi"); none when there is no such row
model_kind                    model_kind_of(const std::string & id);

struct launch_plan {
    model_kind  model = model_kind::none;
    std::string backend;            // "CUDA" | "Vulkan" | "CPU" (empty for none)
    std::string device;             // "-dev" value: CUDA0 | Vulkan0 | none
    int         threads       = 4;
    int         threads_batch = 0;  // prompt-reading (batch) threads on hybrid CPUs; 0 = don't pass -tb/-Cb
    std::string cpu_mask_batch;     // for -Cb; "" = don't pass -tb/-Cb either (build_args' only gate)
    int         moe_cache_mib = 0;  // GPU plans only
    bool        low_ram       = false; // --force cpu-lowram: mapped file, RAM tier, no guessing ahead
    int         prompt_cache_mib = 0;  // --cache-ram value for any plan with a model; see cache_ram_mib()
    // local path to the model's MTP companion head, for --mtp-override; set by the caller (launcher-main.cpp,
    // after force_plan() picks the model) when the file named by mtp_companion_file() below lies next to
    // the program -- build_args() stays a pure function, so this is empty (no override passed) when it
    // does not, never a build_args-level decision.
    // Always empty for low_ram plans (see build_args(): MTP is dropped there regardless, upstream #34485).
    std::string mtp_override_path;
    // user decision: the default launch (zero env vars, zero flags) should be the fastest measured
    // config, not the lossless one -- so every plan with a model passes --dld-profile balanced unless
    // the user asked for --exact (lossless, identical-output) on the command line. Never research
    // tiers or extra_fast. Applies even to low_ram (balanced still measured faster there, per the
    // 4-core tester's 5.2 vs 3.5 tok/s); only the --spec-* drafting flags stay off for low_ram, which
    // build_args() already does regardless of this field.
    bool        exact_mode    = false; // CUDA plans pass exact whatever this says
    std::string reason;             // one plain sentence: why this plan, or why nothing can run
};

// every model of the table, in table order (model_kind::none excluded)
std::vector<model_kind> all_models();

// the exit codes of aidevgen. apps and scripts rely on them (`aidevgen --help json`), so a number never changes
// its meaning. stopping aidevgen by hand (Ctrl+C, closing the window) is no error: 0
enum class launcher_exit {
    fine            = 0,
    other           = 1, // another error
    bad_option      = 2, // a wrong option, name or value
    cannot_run      = 3, // no room on the drive for the model
    download_failed = 4,
    did_not_start   = 5, // every try failed
    port_taken      = 6, // the port given with --port
};
// the "code" of the error event that goes with it ("" for fine)
const char *  error_code_name(launcher_exit e);
// what the end of llama-server means for aidevgen. listened = the chat was up before. port_by_hand = the port
// came from --port. a start that a lower setup may still save is sorted out before (should_retry_on_cpu)
launcher_exit exit_of_engine(long long exit_code, const std::vector<std::string> & error_lines, bool listened,
                             bool port_by_hand);

// v1.2.6: Linux. when the memory runs out, the system itself ends the engine with signal 9, and the engine cannot print
// a line of its own as it does on Windows. false = not taken for that, the sentences of before
constexpr bool V126_SYSTEM_MEMORY_STOP = true;
// end_signal: the signal that ended the engine, 0 = it ended by itself (always so on Windows). stopped_by_us: aidevgen
// stopped it (Ctrl+C, a stop of aidevgen, or the end of its own test)
bool        engine_ended_for_memory(int end_signal, bool stopped_by_us);
std::string system_memory_stop_text();

// true when the failure is this setup's own (out of memory, a graphics card error, a crash), so a lower setup
// may still work; false for exit 0, a download / disk / port failure, or missing files (every setup would
// fail the same way)
bool        should_retry_on_cpu(long long exit_code, const std::vector<std::string> & error_lines);
// --force: "cpu-kiwi" | "cpu-mango" | "cpu-lowram" | "cuda-cherry" | "vulkan-cherry"; keeps the real thread
// count and the VRAM-derived cache size. returns model none + reason for an unknown name or a missing GPU
const std::vector<std::string> & force_names();
bool        is_force_name(const std::string & which);
launch_plan force_plan(const std::string & which, const hw_info & hw);

// argv for llama-server, the first element is the exe path; empty for model none
std::vector<std::string> build_args(const launch_plan & p, int port, const std::string & bindir);

// the AIDEV_* switches of the measured CPU setups, each set to 1 when the CPU computes. one list for the old
// plans (build_env) and the new setups (setup_env)
const std::vector<std::string> & cpu_speed_flags();
// AIDEV_* vars for CPU plans, empty for GPU plans
std::vector<std::pair<std::string, std::string>> build_env(const launch_plan & p);

std::string hf_repo(model_kind m);
// the first part of the model inside hf_repo(), passed as --hf-file so the engine never chooses a file itself
std::string hf_model_file(model_kind m);
std::string model_name(model_kind m);  // "Mango", ...; "" for none
// dir + "/" + file, tolerating a trailing "/" or "\\" on dir already; dir == "" returns file as-is
std::string join_path(const std::string & dir, const std::string & file);
// the filename of this model's MTP companion head (for --mtp-override), already published in the
// model's own HF repo (hf_repo()); "" when the model has none (its head is built in) and for model none
std::string mtp_companion_file(model_kind m);
// a model's .gguf download size on disk, decimal bytes (all parts); 0 for model none
uint64_t model_file_bytes(model_kind m);
// the --cache-ram value (MiB): 0 when low_ram (the engine's prompt cache is skipped entirely - see
// upstream issue #33970), else floor((ram_bytes - model_file_bytes(m) - 8 GiB) / MiB),
// below 1024 -> 0, above 8192 -> 8192 (so a big-RAM PC keeps today's behaviour: the cap matches the 8 GiB
// the engine already keeps by default)
int cache_ram_mib(model_kind m, uint64_t ram_bytes, bool low_ram);
std::string server_exe_name();         // "llama-server.exe" on Windows, "llama-server" elsewhere
// the engine code, next to the server: llama-server.exe is a small stub on Windows that loads it
std::string server_impl_lib_name();    // "llama-server-impl.dll" on Windows, "libllama-server-impl.so" elsewhere

// first port in 8080..8089 for which is_free returns true, else -1. by_hand > 0 (--port N): that port or -1, no
// other one is tried, because the app that gave it expects the chat there
int pick_port(const std::function<bool(int)> & is_free, int by_hand = 0);

// Windows command line for CreateProcessW: every element quoted/escaped so that CommandLineToArgvW and the
// MSVC CRT give back exactly the same argv (spaces, quotes, trailing backslashes, empty strings)
std::string win_cmdline(const std::vector<std::string> & argv);

// llama-server output filter
// loading = the server's "load_model: loading model '...'" line (after the download, or right away from the cache)
enum class line_class { progress, listening, tokens_per_second, loading, error, noise };
line_class classify_line(const std::string & line);

// friendly console text for a tokens_per_second line, e.g. "Reply speed: 20.88 tokens per second";
// empty (print nothing) for replies under 8 tokens, inf/nan speeds or a line that doesn't parse
std::string speed_text(const std::string & line);
// the same speed as a number; 0 for every line that speed_text() says nothing about
double      reply_speed(const std::string & line);

// error lines never reach the console raw; a known runtime condition the user can act on while the
// server keeps running gets one plain sentence, anything else "". the only one today: the chat is full
// (chat_full_text() of launcher-ui.h). limit = tokens of one chat in the running setup
std::string runtime_notice(const std::string & line, int limit);

// how full a chat is after a reply, from the server's line
//   slot      release: id  0 | task 26 | stop processing: n_tokens = 108, truncated = 0
// -1 for every other line. slot, when given, gets the number after "id" (0 when it can't be read). cut, when
// given, says whether the server ended this reply because the chat had no room left (truncated = 1)
int chat_tokens_in_line(const std::string & line, int * slot = nullptr, bool * cut = nullptr);
// says once per chat slot that the chat there is nearly full, and again only after it was emptier in between (a
// new chat took the slot)
struct chat_fill_watch {
    static constexpr int NEARLY_FULL_PERCENT = 85;

    bool nearly_full(int slot, int used, int limit); // true: say it now

private:
    std::set<int> said_;
};

// download progress from one line of llama-server's /models/sse stream; sums every file in the event.
// helper_only: set to true when every file of the event is a helper file, not the model
bool        parse_download_progress(const std::string & sse_line, uint64_t & done, uint64_t & total,
                                    bool * helper_only = nullptr);
std::string download_text(uint64_t done, uint64_t total, bool helper = false);
// true for the events that end the download phase (status change to loading, download finished)
bool        sse_download_over(const std::string & sse_line);

// the "predicted_per_second" number in a /v1/chat/completions JSON response's "timings" object (a
// non-streamed response always carries one final "timings" object); false if it isn't there or doesn't
// parse as a number. used by --benchmark (aidevgen --benchmark)
bool parse_predicted_per_second(const std::string & json_response_body, double & out);

// --benchmark's report: one line per field, one row per run (tok_s entry < 0 = that run failed), then
// the median of the runs that didn't fail. memory_line "" prints as "unknown" (memory_summary()
// at merge; "" here keeps this function testable on its own). command = the aidevgen command that starts the
// measured setup, one more line; "" (a --force plan) leaves the line out
std::string benchmark_report_text(const hw_info & hw, const launch_plan & p, const std::vector<double> & tok_s,
                                   const std::string & memory_line, const std::string & command = "");
// the result of a speed test in one line for the window; with several chats it says that one was measured
std::string benchmark_speed_text(const std::vector<double> & tok_s, int chats = 1);
// the median of the runs that did not fail; -1 when all failed
double      benchmark_median(const std::vector<double> & tok_s);
// a model's download size as Hugging Face lists it (decimal GB), e.g. "about 34 GB"; the smallest and the
// largest of the table for model none ("about 17-34 GB")
std::string model_download_size(model_kind m);
// shown once 15 s into a start with no progress, no loading line and no "download over" event yet; true
// whether the model is being downloaded or is already cached (a cached start's pre-load steps can take
// that long too)
std::string getting_ready_text(model_kind m);
// shown once when the server starts loading the model
std::string loading_text();

// what the console says while the model gets ready. three sources feed it: llama-server's output (the
// loading line), its /models/sse events (progress, download over) and a timer. not thread-safe: the
// launcher guards it with a mutex
struct startup_notices {
    static constexpr int64_t WAIT_NOTICE_MS = 15000;

    model_kind model = model_kind::none;

    // a download progress event: its text, always shown
    std::string progress(uint64_t done, uint64_t total, bool helper = false);
    void        download_over();                         // the server's download phase ended (or was skipped)
    std::string loading_line();                          // the loading line: loading_text() the first time
    void        listening();                             // the server is up
    std::string tick(int64_t elapsed_ms);                // getting_ready_text() once, at 15 s, if nothing came

private:
    bool saw_progress_ = false;
    bool over_         = false;
    bool loading_      = false;
    bool up_           = false;
    bool wait_shown_   = false;
};

// the GPUs in the output of `llama-server --list-devices` (stdout and stderr merged). after the
// "Available devices:" header each device is "  <name>: <description> (<total> MiB, <free> MiB free)"
// (common/arg.cpp common_print_available_devices). only CUDA<n> / Vulkan<n> devices are kept, and integrated
// GPUs (integrated_devices) are left out: they share the system RAM, which they report as their memory.
// this is hw_info::gpus: the list as v1.2.6 read it
std::vector<hw_info::gpu> parse_list_devices(const std::vector<std::string> & lines);
// v1.2.7: the cards that the list above leaves out, for hw_info::other_gpus: integrated GPUs, and the devices
// ROCm<n>, SYCL<n>, MTL<n> (Metal), GPUOpenCL (no number) and OPENVINO<n> (only its graphics cards, not its CPU and NPU
// entries). dev_name stays as the engine prints it. in list order, each "-dev" name once
std::vector<hw_info::gpu> parse_other_devices(const std::vector<std::string> & lines);
// the listed devices that are integrated GPUs, in list order: this fork's --list-devices ends their line
// with " [integrated]" (ggml type IGPU); as a fallback, a Vulkan device the backend logged as
// "ggml_vulkan: <n> = ... | uma: 1 | ..." (a DEBUG line, so only seen with verbose logging)
std::vector<std::string>  integrated_devices(const std::vector<std::string> & lines);

// true once `lines` (completed output lines) plus `pending` (the tail still being read, "" once the last
// byte read ended a line) hold a full --list-devices result: the "Available devices:" header followed by
// at least one device row or the "(none)" row, with nothing left partially written. this says only that
// the printed list looks finished, not that the process has exited (it can still be stuck unloading a
// driver) or that more rows couldn't still arrive - the caller trusts it only after a short idle period
bool list_devices_complete(const std::vector<std::string> & lines, const std::string & pending);

// physical cores from /proc/cpuinfo text: unique (physical id, core id) pairs; without core ids
// logical * "cpu cores" / "siblings"; 0 when neither is present
int physical_cores_from_cpuinfo(const std::string & cpuinfo, int logical);

// one physical core's hybrid-CPU class and logical CPU ids, for detect_perf_cores() below. built in
// launcher-main.cpp from GetLogicalProcessorInformationEx(RelationProcessorCore) on Windows (one record
// per physical core, EfficiencyClass + GroupMask - the only Win32 call this feature needs, kept there so
// this struct and detect_perf_cores() stay pure and unit-testable), or on Linux via group_linux_cpus()
// below (one record per physical core there too, siblings grouped by core_id + physical_package_id)
struct cpu_core_class {
    int              efficiency_class = 0;
    std::vector<int> logical_cpus;   // this core's logical CPU ids (both HT siblings, if any); an id of
                                     // 64 or more is this function's signal for "doesn't fit a single
                                     // 64-bit --cpu-mask-batch value" (a second Windows processor group,
                                     // or a real id past 63) - it blanks perf_core_mask for every core,
                                     // not just this one, same "can't trust it, don't guess" rule as
                                     // common/aidev-topology.cpp's own Group-0-only check
};

// hybrid P-core detection, pure (no OS call - see cpu_core_class above for where callers build `cores`):
// perf_cores = the count of cores in the highest efficiency_class, when classes differ across `cores`
// (0 = no hybrid split, or `cores` is empty = topology unknown); perf_core_mask = hex ("0x..") of those
// cores' logical_cpus bits ORed together, "" whenever perf_cores is 0 or any core anywhere in `cores`
// lists a logical CPU id >= 64
void detect_perf_cores(const std::vector<cpu_core_class> & cores, int & perf_cores, std::string & perf_core_mask);

// one Linux logical CPU's raw topology, read from /sys/devices/system/cpu/cpu<n>/{cpu_capacity,
// topology/core_id,topology/physical_package_id} in launcher-main.cpp (the only file I/O this feature
// needs there); grouped into physical cores by group_linux_cpus() below before detect_perf_cores() sees
// them, so an HT sibling is never double-counted as its own core
struct linux_cpu_info {
    int cpu        = 0; // logical CPU id (0-based, matches the cpuN in the /sys path)
    int core_id    = 0; // topology/core_id
    int package_id = 0; // topology/physical_package_id (core_id alone repeats across packages)
    int capacity   = 0; // cpu_capacity (higher = faster); detect_perf_cores()'s efficiency_class input
};

// groups `cpus` by (package_id, core_id) into one cpu_core_class record per physical core, each holding
// every sibling's logical cpu id (so the mask still covers every HT thread) and the group's capacity
// value (its first member's; real siblings always agree). pure - the /sys reads stay in
// launcher-main.cpp. an empty `cpus` list (or one grouped from a machine with no topology files) yields
// an empty result, which detect_perf_cores() already treats as "unknown"
std::vector<cpu_core_class> group_linux_cpus(const std::vector<linux_cpu_info> & cpus);

// --threads N: overrides the reply-thread count by hand and clears the batch mask (today's hybrid-CPU
// prompt-reading rule no longer applies once the user picks a count themselves). false + a plain-English
// error for anything but a whole number from 1 to 256; `value` is never echoed in the error (it can be a
// dragged-in file path, same reasoning as --force's unknown-value message)
bool apply_threads_override(launch_plan & p, const std::string & value, std::string & error);

// "Found: NVIDIA GeForce RTX 3060 12 GB, 64 GB RAM, 12 cores -> Cherry on CUDA"
std::string summary_line(const hw_info & hw, const launch_plan & p);

// the drive llama-server's -hf cache (where the model is saved) is on, found the way common/hf-cache.cpp
// finds the cache: LLAMA_CACHE, HF_HUB_CACHE, HUGGINGFACE_HUB_CACHE, HF_HOME, XDG_CACHE_HOME, then the
// home folder (USERPROFILE on Windows, HOME elsewhere). getenv returns "" for an unset variable
struct model_drive {
    std::string letter;        // "C:" when the cache path starts with a drive letter
    bool        home = false;  // no drive letter, but the cache is under the home folder (Linux default)
};
model_drive locate_model_drive(const std::function<std::string(const char *)> & getenv);
std::string disk_full_message(const model_drive & drive); // names the drive, never a path

// Linux model-disk classification (fix round 1): the pure part of detect_model_disk()'s non-Windows
// branch (launcher-main.cpp), so it's testable without a real filesystem. `rotational`/`removable` are
// the raw contents of /sys/.../queue/rotational and /sys/.../removable for the resolved whole-disk
// device (a partition's own directory, which has no "queue", is resolved to its parent first);
// `device_path` is that device directory's realpath(). priority: rotational "1" -> hdd (a spinning
// drive is slow over USB too, so this wins outright); else a resolved path containing "/usb" or
// removable "1" -> removable; else removable "0" -> ssd; anything missing/unreadable/garbage -> unknown
disk_kind disk_kind_from_sysfs(const std::string & rotational, const std::string & removable,
                                const std::string & device_path);

// plain-English messages: each is one sentence plus what to do. none of them carries a local path
// (paths contain the user name); full paths go to the log only
std::string exit_message(long long exit_code, const std::vector<std::string> & error_lines, bool log_in_app_folder,
                         const model_drive & drive = model_drive());
std::string port_busy_message();
std::string port_taken_message(int port); // the port given with --port
// `--help <something>` without a page: closest = closest_help_topic() of it, "" when nothing is close
std::string no_help_page_text(const std::string & closest);
// llama-server isn't next to aidevgen (e.g. started from inside Explorer's zip view, which extracts only the
// exe): say to extract the download first. windows: the zip / Extract All wording
std::string missing_server_message(bool windows);
std::string start_failed_message();
std::string already_running_message();  // a second copy was started while the first is still open
std::string already_running_opening_text(); // ... and the first copy's chat answers: open it again

// second launch: the first copy writes its port to a small file next to its single-instance lock
int parse_port_file(const std::string & text);           // 1024..65535 (what --port takes), else -1
int parse_http_status(const std::string & response_head); // "HTTP/1.1 200 OK" -> 200, else -1

// Linux started from a file manager (no terminal): re-launch inside a terminal emulator. only when neither
// stdin nor stdout is a terminal (a terminal user redirecting output keeps the terminal as stdin), a desktop
// session is there (DISPLAY or WAYLAND_DISPLAY) and the copy isn't already the re-launched one (guard var)
bool                                  should_relaunch_in_terminal(bool stdin_tty, bool stdout_tty,
                                                                  const std::function<std::string(const char *)> & getenv);
const char *                          terminal_guard_var(); // AIDEVGEN_IN_TERMINAL
// the fallback relaunch, used only when the script below (relaunch_script_text) can't be written: the
// argv-safe emulators first, x-terminal-emulator last with one shell-quoted string (see terminal_commands
// in launcher-core.cpp for why - a Debian/Ubuntu wrapper can join-then-re-split a bare argv form)
std::vector<std::vector<std::string>> terminal_commands(const std::string & self_exe, const std::vector<std::string> & args);
// POSIX shell single-quoting: wraps `s` in '...', turning every embedded ' into '\''. the result, read by
// any POSIX shell (sh -c "..."), reproduces `s` exactly as one word - spaces, $, backticks and parentheses
// included - with no further expansion. used inside relaunch_script_text(), and by terminal_commands()'s
// x-terminal-emulator fallback branch
std::string                           shell_quote(const std::string & s);

// round 1 redesign (N7): the relaunch no longer depends on how an emulator's -e/-x/-- parses its command
// line at all. a tiny script does the real relaunch (self-quoted with shell_quote(), so any path or
// argument survives); every emulator is handed the same two plain tokens, "sh" and the script's path -
// see terminal_script_commands(). terminal_commands() above is kept only as the fallback for when the
// script can't be written (see the three helpers below it).
std::string relaunch_script_text(const std::string & self_exe, const std::vector<std::string> & args);
// true if `path` is made only of characters ([A-Za-z0-9/._-]) that are always one plain shell word,
// unquoted, on any POSIX sh - required of the script's own path, since that's the one token that still
// reaches the emulator directly and must survive even a join-then-resplit wrapper without quoting
bool        is_safe_relaunch_path(const std::string & path);
// candidate directories for the relaunch script, in order: /tmp, then $XDG_RUNTIME_DIR, then $HOME
// (skipping any that's unset). the caller tries each in turn with is_safe_relaunch_path() and an actual
// write, falling back to terminal_commands() if none works
std::vector<std::string> relaunch_script_dirs(const std::function<std::string(const char *)> & getenv);
// the script's filename for this process: "aidevgen-relaunch-<pid>.sh"
std::string relaunch_script_name(long pid);
// every emulator run the exact same way now: "<flag> sh <script_path>", two plain tokens after the flag -
// identical whether the emulator reads them as separate argv elements or one re-joined-and-resplit string
std::vector<std::vector<std::string>> terminal_script_commands(const std::string & script_path);

// no terminal emulator: the note for the log and for a desktop notification / dialog, if one is there
std::string                           no_terminal_message();
std::vector<std::vector<std::string>> notify_commands(const std::string & message);

// SHA-256 (FIPS 180-4), for the build identity line in the log
class sha256_stream {
public:
    sha256_stream();
    void        update(const void * data, size_t len);
    std::string hex(); // finishes the hash; call once

private:
    void          block(const unsigned char * p);
    uint32_t      h_[8];
    unsigned char buf_[64];
    size_t        buf_len_ = 0;
    uint64_t      total_   = 0;
};
std::string sha256_hex(const std::string & data);
std::string unknown_option_message();   // an unknown option, or a file dropped on aidevgen

// shown before the GPU probe, which can take a while on the first start after unzipping
std::string checking_text();
// shown once, only if the GPU probe is still running 30 s in (N10): says so in plain words, no jargon
std::string still_checking_gpu_text();
