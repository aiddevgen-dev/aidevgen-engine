#pragma once

// aidevgen launcher: the pure part (no OS calls), unit-tested by tests/test-aidevgen-launcher.cpp
//
// decision table (total physical RAM, the best GPU's total VRAM; GiB = 1024^3):
//   CUDA GPU of the 8 GB class and a "24 GB" PC           -> Cherry on CUDA
//   else Vulkan GPU of the 8 GB class and a "24 GB" PC    -> Cherry on Vulkan
//   else a "40 GB" PC                                     -> Mango on CPU
//   else a "26 GB" PC                                     -> Kiwi on CPU
//   else                                                  -> none, with a plain-English reason
// "8 GB class" = total VRAM >= 7.5 GiB (an 8 GB card reports about 8191 MiB); the MoE cache is
// min(7488, floor(0.6 * FREE VRAM in MiB)). an "N GB" PC reports a little less than N GiB of total physical
// RAM, so the RAM cutoffs carry a tolerance too: 24 GB = 23.5 GiB, 26 GB = 25.5 GiB, 40 GB = 39 GiB (the
// sentences keep the nominal 24 / 26 / 40 GB)

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

struct hw_info {
    uint64_t ram_bytes      = 0;     // total physical RAM
    int      logical_cores  = 0;
    bool     smt            = false; // true when (some) cores run two hardware threads
    int      physical_cores = 0;     // measured core count (hybrid CPUs: P + E cores); 0 = unknown,
                                     // then logical / 2 with SMT, else logical

    struct gpu {
        std::string backend;          // "CUDA" | "Vulkan"
        std::string dev_name;         // "-dev" value, e.g. "CUDA0"
        uint64_t    vram_free  = 0;
        uint64_t    vram_total = 0;
        std::string description;      // e.g. "NVIDIA GeForce RTX 3060", shown in the summary line
    };
    std::vector<gpu> gpus;
};

enum class model_kind { none, mango, kiwi, cherry };

struct launch_plan {
    model_kind  model = model_kind::none;
    std::string backend;            // "CUDA" | "Vulkan" | "CPU" (empty for none)
    std::string device;             // "-dev" value: CUDA0 | Vulkan0 | none
    int         threads       = 4;
    int         moe_cache_mib = 0;  // GPU plans only
    std::string reason;             // one plain sentence: why this plan, or why nothing can run
};

// the decision table above
launch_plan choose(const hw_info & hw);

// the CPU rows of the table (Mango, else Kiwi, else none + the not-enough-memory sentence): the retry when
// a GPU plan's server dies before it listens
launch_plan cpu_fallback_plan(const hw_info & hw);
// true when the failure is the graphics card's (out of memory, a GPU error, a crash), so the CPU may still
// work; false for exit 0, a download / disk / port failure, or missing files (the CPU would fail the same way)
bool        should_retry_on_cpu(long long exit_code, const std::vector<std::string> & error_lines);
// `cpu_model` is what cpu_fallback_plan(hw) picked, so the text names the model that is actually about to
// load (and, via model_download_size(), its separate download size if it isn't cached yet)
std::string gpu_fallback_text(model_kind cpu_model);

// test-only override: "cpu-kiwi" | "cpu-mango" | "cuda-cherry" | "vulkan-cherry"; keeps the real thread
// count and the VRAM-derived cache size. returns model none + reason for an unknown name or a missing GPU
bool        is_force_name(const std::string & which);
launch_plan force_plan(const std::string & which, const hw_info & hw);

// argv for llama-server, the first element is the exe path; empty for model none
std::vector<std::string> build_args(const launch_plan & p, int port, const std::string & bindir);

// AIDEV_* vars for CPU plans, empty for GPU plans
std::vector<std::pair<std::string, std::string>> build_env(const launch_plan & p);

std::string hf_repo(model_kind m);
std::string model_name(model_kind m);  // "Mango" | "Kiwi" | "Cherry" | ""
std::string server_exe_name();         // "llama-server.exe" on Windows, "llama-server" elsewhere
// the engine code, next to the server: llama-server.exe is a small stub on Windows that loads it
std::string server_impl_lib_name();    // "llama-server-impl.dll" on Windows, "libllama-server-impl.so" elsewhere

// first port in 8080..8089 for which is_free returns true, else -1
int pick_port(const std::function<bool(int)> & is_free);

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

// error lines never reach the console raw; a known runtime condition the user can act on while the
// server keeps running gets one plain sentence (e.g. the chat outgrew the context), anything else ""
std::string runtime_notice(const std::string & line);

// download progress from one line of llama-server's /models/sse stream; sums every file in the event
bool        parse_download_progress(const std::string & sse_line, uint64_t & done, uint64_t & total);
std::string download_text(uint64_t done, uint64_t total);
// true for the events that end the download phase (status change to loading, download finished)
bool        sse_download_over(const std::string & sse_line);
// a model's download size as Hugging Face lists it (decimal GB), e.g. "about 34 GB";
// "about 21-34 GB" for model none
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

    std::string progress(uint64_t done, uint64_t total); // a download progress event: its text, always shown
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
// GPUs (integrated_devices) are left out: they share the system RAM, which they report as their memory
std::vector<hw_info::gpu> parse_list_devices(const std::vector<std::string> & lines);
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

// "Found: NVIDIA GeForce RTX 3060 12 GB, 64 GB RAM, 12 cores -> Cherry on CUDA"
std::string summary_line(const hw_info & hw, const launch_plan & p);

std::string help_text();

// the drive llama-server's -hf cache (where the model is saved) is on, found the way common/hf-cache.cpp
// finds the cache: LLAMA_CACHE, HF_HUB_CACHE, HUGGINGFACE_HUB_CACHE, HF_HOME, XDG_CACHE_HOME, then the
// home folder (USERPROFILE on Windows, HOME elsewhere). getenv returns "" for an unset variable
struct model_drive {
    std::string letter;        // "C:" when the cache path starts with a drive letter
    bool        home = false;  // no drive letter, but the cache is under the home folder (Linux default)
};
model_drive locate_model_drive(const std::function<std::string(const char *)> & getenv);
std::string disk_full_message(const model_drive & drive); // names the drive, never a path

// plain-English messages: each is one sentence plus what to do. none of them carries a local path
// (paths contain the user name); full paths go to the log only
std::string exit_message(long long exit_code, const std::vector<std::string> & error_lines, bool log_in_app_folder,
                         const model_drive & drive = model_drive());
std::string port_busy_message();
// llama-server isn't next to aidevgen (e.g. started from inside Explorer's zip view, which extracts only the
// exe): say to extract the download first. windows: the zip / Extract All wording
std::string missing_server_message(bool windows);
std::string start_failed_message();
std::string already_running_message();  // a second copy was started while the first is still open
std::string already_running_opening_text(); // ... and the first copy's chat answers: open it again

// second launch: the first copy writes its port to a small file next to its single-instance lock
int parse_port_file(const std::string & text);           // 8080..8089, else -1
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
