// aidevgen: double-click launcher for llama-server
//
// detects RAM, cores and GPUs, picks a model and backend (launcher-core.cpp), runs llama-server from the
// launcher's own folder with -hf (download on first start), shows only a few friendly lines, writes
// everything else to aidevgen-log.txt, and opens the chat page in the browser
//
// this file is the OS glue only; every decision lives in launcher-core.cpp and is unit-tested.
// it links no part of llama.cpp/ggml and (Windows) the C runtime statically, so aidevgen.exe needs only
// Windows' own DLLs: started alone (e.g. from inside Explorer's zip view) it can still say what to do

#include "launcher-core.h"
#include "launcher-detect.h"
#include "launcher-json.h"
#include "launcher-options.h"
#include "launcher-ui.h"
#include "launcher-memory.h"
#include "launcher-measured.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <winsock2.h>
#    include <ws2tcpip.h>
#    include <windows.h>
#    include <objbase.h>
#    include <shellapi.h>
#    include <share.h>
#    include <winioctl.h> // IOCTL_STORAGE_QUERY_PROPERTY: the model-disk type check (KERNEL32 only)
#else
#    include <arpa/inet.h>
#    include <fcntl.h>
#    include <netinet/in.h>
#    include <poll.h>
#    include <signal.h>
#    include <spawn.h>
#    if defined(__APPLE__)
#        include <mach-o/dyld.h> // _NSGetExecutablePath: the launcher's own path
#        include <mach/mach.h>   // host_statistics64: the free memory
#        include <sys/types.h>   // before sysctl.h, which needs its types
#        include <sys/sysctl.h>  // sysctlbyname: memory and cores
#    else
#    include <sys/prctl.h>
#    endif
#    include <sys/file.h>
#    include <sys/socket.h>
#    include <sys/stat.h>
#    if !defined(__APPLE__)
#    include <sys/sysinfo.h>
#    include <sys/sysmacros.h> // major()/minor(): the model-disk type check (st_dev -> /sys/dev/block/M:m)
#    endif
#    include <sys/time.h>
#    include <sys/types.h>
#    include <sys/wait.h>
#    include <unistd.h>
#    include <termios.h>
#    include <climits>
#    include <fstream>
#    include <sstream>
extern char ** environ;
#    if defined(__APPLE__)
#        undef MSG_NOSIGNAL // only newer macOS versions know it; new_socket() sets SO_NOSIGPIPE, which does the same
#        define MSG_NOSIGNAL 0
#    endif
#endif

// plain ASCII only in user-facing text (constraints.md): these used to be U+2026/U+2014
static const char * ELLIPSIS = "...";
static const char * EM_DASH  = "-";

// only a hung driver should hit this: the first probe after unzipping took 26 s on an RTX 3060 PC
// (about 1 GB of CUDA DLLs read and scanned once), later ones 0.4 s. CARD_CHECK_LIMIT_MS (launcher-detect.h) is the hard cap for a probe
// whose device list never looks finished (list_devices_complete); one that does is cut short, see below
static const int PROBE_EXIT_WAIT_MS         = 5000;  // its output closed: the probe is exiting, let the exit code land
static const int PROBE_KILL_WAIT_MS         = 10000; // after a kill; a child stuck in a driver may never die
// N10: once list_devices_complete() says the device list looks finished, wait this much longer in case a
// further line is still coming, then stop waiting for EOF and kill the probe - a driver can hang while
// unloading after it has already printed everything. round 1: raised from 5 s to 10 s - more margin for a
// multi-GPU PC whose later devices are themselves slow to enumerate (list_devices_complete can't tell a
// finished one-GPU list from a list that's about to grow a second row; see its test for that known limit)
static const int GPU_LIST_COMPLETE_GRACE_MS = 10000;
// N10: say so once, so a quiet window doesn't look stuck, if the probe is still going this long in
static const int GPU_STILL_CHECKING_MS      = 30000;
static const int SECOND_COPY_WAIT_MS        = 3000;  // a second copy that re-opened the chat closes after this
static const int MAX_KEPT_ERRORS            = 20;
static const int NOTICE_REPEAT_MS           = 3000;  // one runtime notice per occurrence, not per log line
#ifdef _WIN32
// a large pipe so llama-server never stalls on its own log output while the console is busy (e.g. paused
// by a mouse selection in QuickEdit mode)
static const DWORD PIPE_BUFFER_BYTES  = 1u << 20;
#endif

//
// text encoding (Windows APIs take UTF-16, everything else here is UTF-8)
//

#ifdef _WIN32
static std::wstring to_wide(const std::string & s) {
    if (s.empty()) {
        return {};
    }
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int) s.size(), nullptr, 0);
    std::wstring w((size_t) n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), (int) s.size(), &w[0], n);
    return w;
}

static std::string to_utf8(const std::wstring & w) {
    if (w.empty()) {
        return {};
    }
    const int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), (int) w.size(), nullptr, 0, nullptr, nullptr);
    std::string s((size_t) n, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.data(), (int) w.size(), &s[0], n, nullptr, nullptr);
    return s;
}
#endif

static std::string path_join(const std::string & dir, const std::string & file) {
#ifdef _WIN32
    return dir + "\\" + file;
#else
    return dir + "/" + file;
#endif
}

static std::string get_env(const std::string & name) {
#ifdef _WIN32
    const std::wstring wname = to_wide(name);
    const DWORD n = GetEnvironmentVariableW(wname.c_str(), nullptr, 0);
    if (n == 0) {
        return {};
    }
    std::wstring value(n, L'\0');
    const DWORD got = GetEnvironmentVariableW(wname.c_str(), &value[0], n);
    value.resize(got);
    return to_utf8(value);
#else
    const char * value = std::getenv(name.c_str());
    return value != nullptr ? value : "";
#endif
}

//
// log file: every raw line goes here, the console only gets the friendly ones
//

static std::mutex  g_log_mutex;
static FILE *      g_log = nullptr;
static std::string g_log_path;
static bool        g_log_in_app_folder = true; // false: fell back to the temp folder
// the CUDA devices that the card check found this build does not cover (older NVIDIA cards). the engine tests every
// CUDA card at start, whatever -dev says, so starts on such a PC switch that test off (see start_engine)
static std::vector<std::string> g_unusable_cuda;

static FILE * open_for_write(const std::string & path) {
#ifdef _WIN32
    // shared, so the log can be opened in Notepad while aidevgen runs; "N": not inherited by llama-server
    return _wfsopen(to_wide(path).c_str(), L"wbN", _SH_DENYNO);
#elif defined(__APPLE__)
    // close-on-exec, so llama-server and the browser don't inherit it; not every macOS knows the "e" for it
    FILE * f = fopen(path.c_str(), "wb");
    if (f != nullptr) {
        fcntl(fileno(f), F_SETFD, FD_CLOEXEC);
    }
    return f;
#else
    // "e": close-on-exec, so llama-server and xdg-open don't inherit it
    return fopen(path.c_str(), "wbe");
#endif
}

static void open_log(const std::string & bindir) {
    g_log_path = path_join(bindir, "aidevgen-log.txt");
    g_log      = open_for_write(g_log_path);
    if (g_log != nullptr) {
        return;
    }
    // the folder is read-only (e.g. under Program Files): fall back to the temp folder
#ifdef _WIN32
    wchar_t tmp[MAX_PATH + 1];
    const DWORD n = GetTempPathW(MAX_PATH + 1, tmp);
    std::string tmp_dir = n > 0 ? to_utf8(std::wstring(tmp, n)) : std::string(".");
    if (!tmp_dir.empty() && (tmp_dir.back() == '\\' || tmp_dir.back() == '/')) {
        tmp_dir.pop_back();
    }
#else
    std::string tmp_dir = get_env("TMPDIR");
    if (tmp_dir.empty()) {
        tmp_dir = "/tmp";
    }
#endif
    g_log_path          = path_join(tmp_dir, "aidevgen-log.txt");
    g_log               = open_for_write(g_log_path);
    g_log_in_app_folder = false;
}

static void log_line(const std::string & line) {
    std::lock_guard<std::mutex> lk(g_log_mutex);
    if (g_log == nullptr) {
        return;
    }
    fwrite(line.data(), 1, line.size(), g_log);
    fputc('\n', g_log);
    fflush(g_log);
}

//
// console: friendly lines only
//

static std::mutex g_out_mutex;
static bool       g_progress_open = false; // a progress line that later output must not overwrite
static size_t     g_progress_len  = 0;
static bool       g_out_console   = false; // stdout is a console/terminal, so \r updates work

// the options for apps, set once in main() before anything is printed
static bool g_json       = false; // --json: stdout carries only the events of launcher-json.h
static bool g_no_browser = false; // --no-browser
static int  g_port       = 0;     // --port N; 0 = the first free one from 8080

// every text for people goes out here and nowhere else, so this one line keeps --json clean. say() still
// writes it to the log
static void console_write(const std::string & s) {
    if (g_json) {
        return;
    }
#ifdef _WIN32
    if (g_out_console) {
        const std::wstring w = to_wide(s);
        DWORD written = 0;
        WriteConsoleW(GetStdHandle(STD_OUTPUT_HANDLE), w.data(), (DWORD) w.size(), &written, nullptr);
        return;
    }
#endif
    fwrite(s.data(), 1, s.size(), stdout);
    fflush(stdout);
}

static void setup_console() {
#ifdef _WIN32
    DWORD mode = 0;
    g_out_console = GetConsoleMode(GetStdHandle(STD_OUTPUT_HANDLE), &mode) != 0;
#else
    g_out_console = isatty(STDOUT_FILENO) != 0;
#endif
}

// the model-choice menu's own non-interactive bypass (user decision 2026-12-21): a script, Juicer, or
// any other automated caller redirects stdin (a pipe, /dev/null, NUL), which this correctly reports as
// not a console -- same GetConsoleMode/isatty pattern setup_console() already uses for stdout
static bool stdin_is_console() {
#ifdef _WIN32
    DWORD mode = 0;
    return GetConsoleMode(GetStdHandle(STD_INPUT_HANDLE), &mode) != 0;
#else
    return isatty(STDIN_FILENO) != 0;
#endif
}

#ifdef _WIN32
static DWORD g_input_mode_saved = 0;
static bool  g_input_mode_set   = false;

// a click in the window starts a QuickEdit selection, which freezes all output (and so the server's
// log writes) until a key is pressed; consumers do that by accident, so it is switched off while we run
static void disable_quick_edit() {
    HANDLE in   = GetStdHandle(STD_INPUT_HANDLE);
    DWORD  mode = 0;
    if (!GetConsoleMode(in, &mode)) {
        return;
    }
    g_input_mode_saved = mode;
    if (SetConsoleMode(in, (mode & ~(DWORD) ENABLE_QUICK_EDIT_MODE) | ENABLE_EXTENDED_FLAGS)) {
        g_input_mode_set = true;
    }
}

// started from an existing cmd window, the console outlives us: give it its QuickEdit back
static void restore_console_input() {
    if (g_input_mode_set) {
        SetConsoleMode(GetStdHandle(STD_INPUT_HANDLE), g_input_mode_saved);
        g_input_mode_set = false;
    }
}

struct console_input_restorer {
    ~console_input_restorer() { restore_console_input(); }
};
#endif

static void set_console_title() {
    if (g_json) {
        return; // the window, if there is one, belongs to the app
    }
    const std::string title = std::string("aidevgen ") + EM_DASH + " keep this window open while you chat";
#ifdef _WIN32
    SetConsoleTitleW(to_wide(title).c_str());
#else
    if (g_out_console) {
        console_write("\033]0;" + title + "\007");
    }
#endif
}

// one console line, also kept in the log
static void say(const std::string & line) {
    {
        std::lock_guard<std::mutex> lk(g_out_mutex);
        if (g_progress_open) {
            console_write("\n");
            g_progress_open = false;
            g_progress_len  = 0;
        }
        console_write(line + "\n");
    }
    log_line("[aidevgen] " + line);
}

// --json: one event, one line, from any thread. nothing comes after the last one
static std::timed_mutex g_json_mutex;
static bool             g_json_over = false;

static void json_line(const std::string & event, bool last = false) {
    if (!g_json) {
        return;
    }
    log_line("[aidevgen] event: " + event);
    std::unique_lock<std::timed_mutex> lk(g_json_mutex, std::defer_lock);
    if (!last) {
        lk.lock();
    } else if (!lk.try_lock_for(std::chrono::seconds(1))) {
        return; // an app that no longer reads must not keep aidevgen from ending
    }
    if (g_json_over) {
        return;
    }
    g_json_over = last;
    const std::string line = event + "\n";
    fwrite(line.data(), 1, line.size(), stdout);
    fflush(stdout);
}

// an error: the sentence for people, or the "error" event with the same sentence for an app
static void say_error(const std::string & code, const std::string & sentence) {
    say(sentence);
    json_line(json_error(code, sentence));
}

// download progress: one line rewritten in place on a console, a new line every 5% otherwise
static void say_progress(uint64_t done, uint64_t total, const std::string & text) {
    static int  last_pct      = -1;
    static auto last_update   = std::chrono::steady_clock::time_point();

    const int  pct      = total > 0 ? (int) (done * 100 / total) : 0;
    const auto now      = std::chrono::steady_clock::now();
    const bool finished = total > 0 && done >= total;

    bool show = false;
    if (g_out_console) {
        show = finished || now - last_update >= std::chrono::milliseconds(250);
    } else {
        show = pct / 5 != last_pct / 5 || (finished && pct != last_pct);
    }
    const bool to_log = pct / 10 != last_pct / 10;
    if (!show && !to_log) {
        return;
    }
    if (show) {
        std::lock_guard<std::mutex> lk(g_out_mutex);
        if (g_out_console) {
            std::string out = "\r" + text;
            if (text.size() < g_progress_len) {
                out += std::string(g_progress_len - text.size(), ' ');
            }
            console_write(out);
            g_progress_open = true;
            g_progress_len  = text.size();
            if (finished) {
                console_write("\n");
                g_progress_open = false;
                g_progress_len  = 0;
            }
        } else {
            console_write(text + "\n");
        }
        last_update = now;
    }
    if (to_log) {
        log_line("[aidevgen] " + text);
    }
    last_pct = pct;
}

static void wait_for_enter() {
    if (g_json) {
        return; // an app reads the exit code, nobody is there to press a key
    }
#ifdef _WIN32
    restore_console_input(); // QuickEdit back, so the message can be selected and copied with the mouse
#endif
    say("Press Enter to close.");
    // keys typed earlier (e.g. Enter pressed while it was loading) must not close the window unseen
#ifdef _WIN32
    FlushConsoleInputBuffer(GetStdHandle(STD_INPUT_HANDLE)); // fails harmlessly when stdin isn't a console
#else
    if (isatty(STDIN_FILENO)) {
        tcflush(STDIN_FILENO, TCIFLUSH);
    }
#endif
    std::string ignored;
    std::getline(std::cin, ignored);
}

// what aidevgen ends with when it is stopped by hand (Ctrl+C, closing the window): 0, or the code of the error
// that is on the window already
static std::atomic<int> g_end_code{ (int) launcher_exit::fine };

// the end of a run that failed: says why, and gives the exit code
static int stop_with(launcher_exit code, const std::string & sentence, bool wait = true) {
    g_end_code.store((int) code);
    say_error(error_code_name(code), sentence);
    if (wait) {
        wait_for_enter();
    }
    return (int) code;
}

//
// where am I: the launcher's own folder, never the working directory
//

static bool locate_self(std::string & exe, std::string & dir) {
#ifdef _WIN32
    std::vector<wchar_t> buf(MAX_PATH);
    for (;;) {
        const DWORD n = GetModuleFileNameW(nullptr, buf.data(), (DWORD) buf.size());
        if (n == 0) {
            return false;
        }
        if (n < buf.size()) {
            exe = to_utf8(std::wstring(buf.data(), n));
            break;
        }
        buf.resize(buf.size() * 2);
    }
    const size_t sep = exe.find_last_of("\\/");
#elif defined(__APPLE__)
    std::vector<char> buf(PATH_MAX);
    uint32_t          size = (uint32_t) buf.size();
    if (_NSGetExecutablePath(buf.data(), &size) != 0) { // too small: `size` is now the length it needs
        buf.resize(size);
        if (_NSGetExecutablePath(buf.data(), &size) != 0) {
            return false;
        }
    }
    // the path as it was started: a link to the program leads to its real folder
    char resolved[PATH_MAX];
    if (::realpath(buf.data(), resolved) == nullptr) {
        return false;
    }
    exe = resolved;
    const size_t sep = exe.find_last_of('/');
#else
    std::vector<char> buf(PATH_MAX);
    const ssize_t n = readlink("/proc/self/exe", buf.data(), buf.size() - 1);
    if (n <= 0) {
        return false;
    }
    exe.assign(buf.data(), (size_t) n);
    const size_t sep = exe.find_last_of('/');
#endif
    if (sep == std::string::npos) {
        return false;
    }
    dir = exe.substr(0, sep);
    if (dir.empty()) {
        dir = "/";
    }
    return true;
}

static bool file_exists(const std::string & path) {
#ifdef _WIN32
    const DWORD attr = GetFileAttributesW(to_wide(path).c_str());
    return attr != INVALID_FILE_ATTRIBUTES && (attr & FILE_ATTRIBUTE_DIRECTORY) == 0;
#else
    return access(path.c_str(), X_OK) == 0;
#endif
}

// like file_exists(), but for a data file (a .gguf), not an executable -- file_exists() checks X_OK
// on Linux, which a readable, non-executable data file correctly fails
static bool data_file_exists(const std::string & path) {
#ifdef _WIN32
    const DWORD attr = GetFileAttributesW(to_wide(path).c_str());
    return attr != INVALID_FILE_ATTRIBUTES && (attr & FILE_ATTRIBUTE_DIRECTORY) == 0;
#else
    return access(path.c_str(), R_OK) == 0;
#endif
}

// the local path of a model's helper file (the better guessing head, for --mtp-override) when it lies next to
// the program, else "". a planned start then lets the engine fetch it (--mtp-override-hf, see setup_args());
// a --force plan starts without it, as always
static std::string local_helper_path(const std::string & file, const std::string & bindir) {
    if (file.empty()) {
        return "";
    }
    // the Q4_K head was renamed in its repo (2026-12-23); a copy saved under the old name still counts
    std::string old_name = file;
    const size_t at = old_name.find("_Q4_K");
    if (at != std::string::npos) {
        old_name[at] = '-';
    }
    for (const std::string & name : { file, old_name }) {
        const std::string candidate = join_path(bindir, name);
        if (data_file_exists(candidate)) {
            return candidate;
        }
    }
    return "";
}

static void resolve_mtp_override(launch_plan & plan, const std::string & bindir) {
    if (plan.low_ram) {
        return; // build_args() drops --mtp-override for low_ram regardless; don't even look
    }
    plan.mtp_override_path = local_helper_path(mtp_companion_file(plan.model), bindir);
}

static void set_env(const std::string & name, const std::string & value) {
#ifdef _WIN32
    SetEnvironmentVariableW(to_wide(name).c_str(), to_wide(value).c_str());
#else
    setenv(name.c_str(), value.c_str(), 1);
#endif
}

static void unset_env(const std::string & name) {
#ifdef _WIN32
    SetEnvironmentVariableW(to_wide(name).c_str(), nullptr);
#else
    unsetenv(name.c_str());
#endif
}

// set at all, also to nothing
static bool has_env(const std::string & name) {
#ifdef _WIN32
    return GetEnvironmentVariableW(to_wide(name).c_str(), nullptr, 0) != 0;
#else
    return std::getenv(name.c_str()) != nullptr;
#endif
}

// the child gets this process's environment, so what one start sets must not reach the next one (a speed test,
// then another setup): every variable gets back the value it had before the first start
static std::vector<std::pair<std::string, std::string>> g_env_before;

static void restore_env() {
    for (const auto & kv : g_env_before) {
        if (!kv.second.empty()) {
            set_env(kv.first, kv.second);
        } else {
            unset_env(kv.first);
        }
    }
    g_env_before.clear();
}

//
// RAM and cores
//

#ifdef _WIN32
static int count_bits(uint64_t v) {
    int n = 0;
    for (; v != 0; v &= v - 1) {
        ++n;
    }
    return n;
}
#endif

// headers only the hardware detection needs
#ifdef _WIN32
#    include <setupapi.h> // types only: the library is loaded at run time (nvidia_card_present)
#else
#    include <dirent.h>
#    include <sys/statvfs.h>

#    if defined(__APPLE__)
// one of the system's numbers by name; 0 if this Mac does not have it. some are 4 bytes long, some 8: a Mac puts the
// low bytes first, so both come out right
static uint64_t mac_number(const char * name) {
    uint64_t value = 0;
    size_t   size  = sizeof(value);
    return sysctlbyname(name, &value, &size, nullptr, 0) == 0 ? value : 0;
}
#    else
// a small system file as text; "" if it can't be opened
static std::string read_text_file(const std::string & path) {
    std::ifstream     f(path);
    std::stringstream text;
    text << f.rdbuf();
    return text.str();
}
#    endif
#endif

static void detect_ram_and_cores(hw_info & hw) {
    hw.logical_cores = (int) std::thread::hardware_concurrency();
    hw.smt           = false;
#ifdef _WIN32
    MEMORYSTATUSEX ms = {};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        hw.ram_bytes = ms.ullTotalPhys;
    }

    // the RAM actually fitted (SMBIOS, via the sum of DIMM capacities), vs. ram_bytes above which is what
    // Windows exposes to applications and can be less (e.g. some of it reserved for the built-in graphics)
    ULONGLONG installed_kb = 0;
    if (GetPhysicallyInstalledSystemMemory(&installed_kb)) {
        hw.installed_ram_bytes = (uint64_t) installed_kb * 1024;
    }

    // one RelationProcessorCore record per physical core, flagged when it runs two hardware threads
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    std::vector<char> buf(len);
    if (len > 0 && GetLogicalProcessorInformationEx(RelationProcessorCore,
            reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *>(buf.data()), &len)) {
        int logical  = 0;
        int physical = 0;
        std::vector<cpu_core_class> perf_records; // for detect_perf_cores(): EfficiencyClass per core
        for (DWORD off = 0; off < len;) {
            const auto * info = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *>(buf.data() + off);
            if (info->Relationship == RelationProcessorCore) {
                ++physical; // one record per core, P or E, with or without SMT
                cpu_core_class rec;
                rec.efficiency_class = info->Processor.EfficiencyClass;
                for (WORD g = 0; g < info->Processor.GroupCount; ++g) {
                    const auto & gm = info->Processor.GroupMask[g];
                    logical += count_bits((uint64_t) gm.Mask);
                    if (gm.Group != 0) {
                        // a second Windows processor group (> 64 logical CPUs machine-wide): this core's
                        // real ids can't go in a single 64-bit mask, and (aidev-topology.cpp's own rule)
                        // a Group > 0 record isn't trusted anyway; 64 is detect_perf_cores()'s "doesn't
                        // fit" signal, which blanks perf_core_mask for every core, not just this one
                        rec.logical_cpus.push_back(64);
                        continue;
                    }
                    for (int bit = 0; bit < 64; ++bit) {
                        if (gm.Mask & ((KAFFINITY) 1 << bit)) {
                            rec.logical_cpus.push_back(bit);
                        }
                    }
                }
                perf_records.push_back(rec);
                if (info->Processor.Flags & LTP_PC_SMT) {
                    hw.smt = true;
                }
            }
            off += info->Size;
        }
        if (logical > 0) {
            hw.logical_cores = logical;
        }
        hw.physical_cores = physical;
        detect_perf_cores(perf_records, hw.perf_cores, hw.perf_core_mask);
    }
#elif defined(__APPLE__)
    hw.ram_bytes      = mac_number("hw.memsize");
    const int logical = (int) mac_number("hw.logicalcpu");
    if (logical > 0) {
        hw.logical_cores = logical;
    }
    hw.physical_cores = (int) mac_number("hw.physicalcpu");
    hw.smt            = hw.physical_cores > 0 && hw.logical_cores > hw.physical_cores;
    // fast and small cores: only Macs with an Apple processor name the two kinds. perf_core_mask stays empty, because
    // macOS lets no program choose the cores it runs on: the plan then only sets how many threads read the prompt
    const int fast = (int) mac_number("hw.perflevel0.physicalcpu");
    if (fast > 0 && fast < hw.physical_cores) {
        hw.perf_cores = fast;
    }
#else
    // MemTotal from /proc/meminfo; sysinfo() if that can't be read
    if (!meminfo_bytes(read_text_file("/proc/meminfo"), "MemTotal", hw.ram_bytes)) {
        struct sysinfo si = {};
        if (sysinfo(&si) == 0) {
            hw.ram_bytes = (uint64_t) si.totalram * si.mem_unit;
        }
    }
    const long online = sysconf(_SC_NPROCESSORS_ONLN);
    if (online > 0) {
        hw.logical_cores = (int) online;
    }
    // unique (physical id, core id) pairs: right for hybrid CPUs and multi-socket machines
    hw.physical_cores = physical_cores_from_cpuinfo(read_text_file("/proc/cpuinfo"), hw.logical_cores);

    // the online cpus' topology from /sys. their numbers can have gaps (cpus switched off)
    std::vector<int> ids;
    if (!parse_cpu_list(read_text_file("/sys/devices/system/cpu/online"), ids)) {
        for (int cpu = 0; cpu < hw.logical_cores; ++cpu) {
            ids.push_back(cpu);
        }
    }
    std::vector<linux_cpu_info> cpus;
    bool                        has_topology = !ids.empty();
    bool                        has_capacity = true;
    for (int cpu : ids) {
        const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(cpu);
        std::ifstream     cap(base + "/cpu_capacity");
        std::ifstream     core_id(base + "/topology/core_id");
        std::ifstream     package_id(base + "/topology/physical_package_id");
        linux_cpu_info    info;
        info.cpu = cpu;
        if (!(core_id >> info.core_id) || !(package_id >> info.package_id)) {
            has_topology = false;
            break;
        }
        if (!(cap >> info.capacity)) {
            info.capacity = 0;
            has_capacity  = false;
        }
        cpus.push_back(info);
    }
    if (has_topology) {
        // /proc/cpuinfo of ARM PCs names no cores
        if (hw.physical_cores == 0) {
            hw.physical_cores = (int) group_linux_cpus(cpus).size();
        }
        // fast and small cores: Intel x86 PCs have no cpu_capacity (or one that also ranks the fast cores
        // among themselves), they list the two kinds instead. neither there: unknown, not guessed
        const bool listed = apply_intel_hybrid(cpus, read_text_file("/sys/devices/cpu_core/cpus"),
                                               read_text_file("/sys/devices/cpu_atom/cpus"));
        if (listed || has_capacity) {
            detect_perf_cores(group_linux_cpus(cpus), hw.perf_cores, hw.perf_core_mask);
        }
    }
    hw.smt = hw.physical_cores > 0 && hw.logical_cores > hw.physical_cores;

    // v1.2.6: in a container the numbers above are the host's. the container's limits lower them
    apply_container_limits(hw, read_container_limits(), ids, has_topology ? cpus : std::vector<linux_cpu_info>());
#endif
}

#ifdef _WIN32
// GetSystemFirmwareTable('RSMB', ...) hands back this header (Microsoft's own sample code defines it the
// same way; it isn't in <windows.h>) followed by the raw SMBIOS structure table itself
#pragma pack(push, 1)
struct raw_smbios_data {
    uint8_t  used20_calling_method;
    uint8_t  smbios_major_version;
    uint8_t  smbios_minor_version;
    uint8_t  dmi_revision;
    uint32_t length;
};
#pragma pack(pop)

static std::vector<uint8_t> read_raw_smbios() {
    const DWORD sig    = 'RSMB';
    const DWORD needed = GetSystemFirmwareTable(sig, 0, nullptr, 0);
    if (needed <= sizeof(raw_smbios_data)) {
        return {};
    }
    std::vector<uint8_t> buf(needed);
    const DWORD got = GetSystemFirmwareTable(sig, 0, buf.data(), (DWORD) buf.size());
    if (got == 0 || got > buf.size() || got <= sizeof(raw_smbios_data)) {
        return {};
    }
    buf.resize(got);
    // strip the RawSMBIOSData header: parse_smbios_memory/smbios_is_virtual_machine expect only the
    // structure table bytes, the same shape as /sys/firmware/dmi/tables/DMI on Linux
    return std::vector<uint8_t>(buf.begin() + sizeof(raw_smbios_data), buf.end());
}
#else
static std::vector<uint8_t> read_raw_smbios() {
    std::ifstream f("/sys/firmware/dmi/tables/DMI", std::ios::binary);
    if (!f) {
        return {}; // not readable (permissions, or not present): treated as "unknown", not an error
    }
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}
#endif

//
// model disk: hdd/removable (spinning disk or a USB drive) vs. ssd, for the low-RAM plan's extra warning
//

#ifdef _WIN32
// the volume opened with access 0 (no read/write rights needed, no admin): only IOCTL_STORAGE_QUERY_PROPERTY
// is asked of it, first whether it incurs a seek penalty (a spinning disk, even over USB), then its bus type
// (USB with no seek penalty: a removable flash/SSD drive). any failure to open or query it: unknown
static disk_kind detect_model_disk(const model_drive & drive) {
    if (drive.letter.empty()) {
        return disk_kind::unknown; // no single drive letter to open (e.g. a non-drive-letter path)
    }
    const std::wstring path = L"\\\\.\\" + to_wide(drive.letter);
    HANDLE h = CreateFileW(path.c_str(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        return disk_kind::unknown;
    }

    STORAGE_PROPERTY_QUERY seek_query = {};
    seek_query.PropertyId = StorageDeviceSeekPenaltyProperty;
    seek_query.QueryType  = PropertyStandardQuery;
    DEVICE_SEEK_PENALTY_DESCRIPTOR seek = {};
    DWORD bytes = 0;
    if (!DeviceIoControl(h, IOCTL_STORAGE_QUERY_PROPERTY, &seek_query, sizeof(seek_query), &seek, sizeof(seek),
                          &bytes, nullptr)) {
        CloseHandle(h);
        return disk_kind::unknown;
    }
    if (seek.IncursSeekPenalty) {
        CloseHandle(h);
        return disk_kind::hdd;
    }

    STORAGE_PROPERTY_QUERY dev_query = {};
    dev_query.PropertyId = StorageDeviceProperty;
    dev_query.QueryType  = PropertyStandardQuery;
    BYTE dev_buf[1024]   = {};
    const bool ok = DeviceIoControl(h, IOCTL_STORAGE_QUERY_PROPERTY, &dev_query, sizeof(dev_query), dev_buf,
                                     sizeof(dev_buf), &bytes, nullptr) != 0;
    CloseHandle(h);
    if (!ok) {
        return disk_kind::unknown;
    }
    const auto * desc = reinterpret_cast<const STORAGE_DEVICE_DESCRIPTOR *>(dev_buf);
    return desc->BusType == BusTypeUsb ? disk_kind::removable : disk_kind::ssd;
}
#else
// the actual cache-directory path, for stat(): model_drive only keeps a drive letter / home bool, not
// the path itself, so this mirrors locate_model_drive()'s env-var order (common/hf-cache.cpp
// get_cache_directory()) to get one. USERPROFILE is harmless here (unset on Linux)
static std::string model_cache_path(const std::function<std::string(const char *)> & getenv_fn) {
    static const char * vars[] = {
        "LLAMA_CACHE", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_HOME", "XDG_CACHE_HOME", "USERPROFILE", "HOME",
    };
    for (const char * var : vars) {
        const std::string path = getenv_fn(var);
        if (!path.empty()) {
            return path;
        }
    }
    return "";
}

// the nearest existing ancestor directory: the model cache folder may not exist yet (first run, nothing
// downloaded); "" only if not even "/" can be stat'd
static std::string nearest_existing_dir(std::string path) {
    if (path.empty()) {
        return "";
    }
    for (;;) {
        struct stat st = {};
        if (::stat(path.c_str(), &st) == 0) {
            return path;
        }
        if (path == "/") {
            return "";
        }
        const size_t slash = path.find_last_of('/');
        path               = (slash == std::string::npos || slash == 0) ? std::string("/") : path.substr(0, slash);
    }
}

// a sysfs attribute is one line, e.g. "0\n" or "1\n"; "" if it can't be opened (missing, no permission -
// not expected here, no root needed, but fails open all the same)
static std::string read_sysfs_line(const std::string & path) {
    std::ifstream f(path);
    if (!f) {
        return "";
    }
    std::string line;
    std::getline(f, line);
    return line;
}

// stat()s the model cache folder (or its nearest existing parent) to its block device's major:minor,
// resolves /sys/dev/block/<maj>:<min> (a partition first goes up to its parent device directory, the one
// with a "queue" folder), then reads queue/rotational and removable there; disk_kind_from_sysfs
// (launcher-core.cpp) does the classification so it stays unit-testable. any missing/unreadable step:
// unknown. no root needed
static disk_kind detect_model_disk(const model_drive &) {
    const std::string dir = nearest_existing_dir(model_cache_path([](const char * name) { return get_env(name); }));
    if (dir.empty()) {
        return disk_kind::unknown;
    }
    struct stat st = {};
    if (::stat(dir.c_str(), &st) != 0) {
        return disk_kind::unknown;
    }
#if defined(__APPLE__)
    // no /sys here. every Mac with an Apple processor has an SSD inside, so a folder on the volume that holds the
    // system's own data is on an SSD. any other volume can be a drive that was plugged in, and some Intel Macs have a
    // spinning disk inside: unknown
#    if defined(__arm64__)
    struct stat inside = {};
    if (::stat("/System/Volumes/Data", &inside) == 0 && inside.st_dev == st.st_dev) {
        return disk_kind::ssd;
    }
#    endif
    return disk_kind::unknown;
#else
    const std::string sys_path =
        "/sys/dev/block/" + std::to_string(major(st.st_dev)) + ":" + std::to_string(minor(st.st_dev));
    char resolved[PATH_MAX];
    if (::realpath(sys_path.c_str(), resolved) == nullptr) {
        return disk_kind::unknown;
    }
    std::string device_dir = resolved;
    // a partition's own directory has a "partition" file (and no "queue" one): go up to the whole disk
    struct stat part_st = {};
    if (::stat((device_dir + "/partition").c_str(), &part_st) == 0) {
        const size_t slash = device_dir.find_last_of('/');
        if (slash == std::string::npos) {
            return disk_kind::unknown;
        }
        device_dir = device_dir.substr(0, slash);
    }
    const std::string rotational = read_sysfs_line(device_dir + "/queue/rotational");
    const std::string removable  = read_sysfs_line(device_dir + "/removable");
    return disk_kind_from_sysfs(rotational, removable, device_dir);
#endif
}
#endif

static const char * disk_kind_name(disk_kind d) {
    switch (d) {
        case disk_kind::ssd:       return "ssd";
        case disk_kind::hdd:       return "hdd";
        case disk_kind::removable: return "removable";
        case disk_kind::unknown:   break;
    }
    return "unknown";
}

//
// child processes: stdout+stderr through one pipe, stdin from the null device, in the launcher's folder
//

struct child_process {
#ifdef _WIN32
    HANDLE process = nullptr;
    HANDLE out     = nullptr; // read end of the output pipe
#else
    pid_t pid = -1;
    int   out = -1;
#endif
    int end_signal = 0; // v1.2.6: the signal that ended it, set by wait_child(); 0 = it ended by itself, and on Windows
};

#ifdef _WIN32
static HANDLE              g_job = nullptr;     // kill-on-close: children die with the launcher
static std::atomic<void *> g_server{ nullptr }; // the llama-server process, for the Ctrl+C / close handler
#else
static std::atomic<int>       g_server_pid{ -1 };
static volatile sig_atomic_t  g_interrupted = 0;
#endif

static bool spawn_child(const std::vector<std::string> & argv, const std::string & cwd, child_process & child, std::string & err) {
#ifdef _WIN32
    SECURITY_ATTRIBUTES sa = {};
    sa.nLength        = sizeof(sa);
    sa.bInheritHandle = TRUE;

    HANDLE rd = nullptr;
    HANDLE wr = nullptr;
    if (!CreatePipe(&rd, &wr, &sa, PIPE_BUFFER_BYTES)) {
        err = "CreatePipe failed, error " + std::to_string(GetLastError());
        return false;
    }
    SetHandleInformation(rd, HANDLE_FLAG_INHERIT, 0);
    HANDLE nul = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, 0, nullptr);

    STARTUPINFOW si = {};
    si.cb         = sizeof(si);
    si.dwFlags    = STARTF_USESTDHANDLES;
    si.hStdInput  = nul;
    si.hStdOutput = wr;
    si.hStdError  = wr;

    const std::wstring app  = to_wide(argv[0]);
    const std::wstring cmd  = to_wide(win_cmdline(argv));
    const std::wstring wcwd = to_wide(cwd);
    std::vector<wchar_t> cmd_buf(cmd.begin(), cmd.end());
    cmd_buf.push_back(L'\0');

    PROCESS_INFORMATION pi = {};
    // suspended until it is in the job, so not even a grandchild can escape it
    const BOOL ok = CreateProcessW(app.c_str(), cmd_buf.data(), nullptr, nullptr, TRUE, CREATE_SUSPENDED,
                                   nullptr, wcwd.empty() ? nullptr : wcwd.c_str(), &si, &pi);
    const DWORD gle = GetLastError();
    CloseHandle(wr);
    if (nul != INVALID_HANDLE_VALUE) {
        CloseHandle(nul);
    }
    if (!ok) {
        CloseHandle(rd);
        err = "CreateProcessW failed, error " + std::to_string(gle);
        return false;
    }
    if (g_job != nullptr && !AssignProcessToJobObject(g_job, pi.hProcess)) {
        log_line("[aidevgen] AssignProcessToJobObject failed, error " + std::to_string(GetLastError()));
    }
    ResumeThread(pi.hThread);
    CloseHandle(pi.hThread);
    child.process = pi.hProcess;
    child.out     = rd;
    return true;
#else
    int fds[2];
#if defined(__APPLE__)
    // no pipe2() here. children are started one after the other, so none can get the pipe of another
    if (pipe(fds) != 0) {
        err = std::string("pipe failed: ") + std::strerror(errno);
        return false;
    }
    fcntl(fds[0], F_SETFD, FD_CLOEXEC);
    fcntl(fds[1], F_SETFD, FD_CLOEXEC);
#else
    if (pipe2(fds, O_CLOEXEC) != 0) {
        err = std::string("pipe2 failed: ") + std::strerror(errno);
        return false;
    }
#endif
    std::vector<char *> cargv;
    for (const auto & a : argv) {
        cargv.push_back(const_cast<char *>(a.c_str()));
    }
    cargv.push_back(nullptr);

    const pid_t parent = getpid();
    const pid_t pid    = fork();
    if (pid < 0) {
        err = std::string("fork failed: ") + std::strerror(errno);
        close(fds[0]);
        close(fds[1]);
        return false;
    }
    if (pid == 0) {
        // child: only async-signal-safe calls until exec
#if !defined(__APPLE__) // macOS has no such signal: there an engine whose launcher was killed goes on until it is stopped
        prctl(PR_SET_PDEATHSIG, SIGTERM); // die with the launcher, even if it is killed
#endif
        if (getppid() != parent) {
            _exit(127);
        }
        const int nul = open("/dev/null", O_RDONLY | O_CLOEXEC); // dup2 clears CLOEXEC on fd 0 only
        if (nul >= 0) {
            dup2(nul, STDIN_FILENO);
        }
        dup2(fds[1], STDOUT_FILENO);
        dup2(fds[1], STDERR_FILENO);
        if (!cwd.empty() && chdir(cwd.c_str()) != 0) {
            _exit(127);
        }
        execv(cargv[0], cargv.data());
        _exit(127);
    }
    close(fds[1]);
    child.pid = pid;
    child.out = fds[0];
    return true;
#endif
}

// the next chunk of the child's output; false at end of output
static bool read_child(child_process & child, std::string & chunk) {
    char buf[4096];
#ifdef _WIN32
    DWORD n = 0;
    if (!ReadFile(child.out, buf, sizeof(buf), &n, nullptr) || n == 0) {
        return false;
    }
#else
    ssize_t n = 0;
    do {
        n = read(child.out, buf, sizeof(buf));
    } while (n < 0 && errno == EINTR);
    if (n <= 0) {
        return false;
    }
#endif
    chunk.assign(buf, (size_t) n);
    return true;
}

static void kill_child(child_process & child) {
#ifdef _WIN32
    if (child.process != nullptr) {
        TerminateProcess(child.process, 1);
    }
#else
    if (child.pid > 0) {
        kill(child.pid, SIGKILL);
    }
#endif
}

// waits up to timeout_ms (negative: forever); true and the exit code once the child has exited
static bool wait_child(child_process & child, int timeout_ms, long long & code) {
#ifdef _WIN32
    if (WaitForSingleObject(child.process, timeout_ms < 0 ? INFINITE : (DWORD) timeout_ms) != WAIT_OBJECT_0) {
        return false;
    }
    DWORD c = 0;
    GetExitCodeProcess(child.process, &c);
    code = (long long) c;
    return true;
#else
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    for (;;) {
        int status = 0;
        const pid_t r = waitpid(child.pid, &status, timeout_ms < 0 ? 0 : WNOHANG);
        if (r == child.pid) {
            code = WIFEXITED(status) ? WEXITSTATUS(status) : 128 + (WIFSIGNALED(status) ? WTERMSIG(status) : 0);
            child.end_signal = WIFSIGNALED(status) ? WTERMSIG(status) : 0;
            child.pid = -1;
            return true;
        }
        if (r < 0 && errno != EINTR) {
            code = -1;
            child.pid = -1;
            return true;
        }
        if (timeout_ms >= 0 && std::chrono::steady_clock::now() >= deadline) {
            return false;
        }
        if (r == 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
    }
#endif
}

static void close_output(child_process & child) {
#ifdef _WIN32
    if (child.out != nullptr) {
        CloseHandle(child.out);
        child.out = nullptr;
    }
#else
    if (child.out >= 0) {
        close(child.out);
        child.out = -1;
    }
#endif
}

static void close_process(child_process & child) {
#ifdef _WIN32
    if (child.process != nullptr) {
        CloseHandle(child.process);
        child.process = nullptr;
    }
#else
    (void) child; // reaped by waitpid, nothing to close
#endif
}

static void close_child(child_process & child) {
    close_process(child);
    close_output(child);
}

// splits a byte stream into lines on \n or \r (the download bar of a terminal uses \r)
static void feed_lines(std::string & pending, const std::string & chunk, const std::function<void(const std::string &)> & on_line) {
    pending += chunk;
    size_t start = 0;
    for (size_t i = 0; i < pending.size(); ++i) {
        if (pending[i] == '\n' || pending[i] == '\r') {
            if (i > start) {
                on_line(pending.substr(start, i - start));
            }
            start = i + 1;
        }
    }
    pending.erase(0, start);
}

//
// GPUs: `llama-server --list-devices`, from the launcher's folder. llama-server loads the same backend
// DLLs it will use for the chat, the launcher itself links none of them, and a driver that crashes or
// hangs costs only the GPU rows of the table
//

// 1: an NVIDIA graphics card is in the PC (with or without a working driver), 0: none, -1: cannot tell.
// asked of the system itself: it also knows the card when the engine cannot use it at all
#ifdef _WIN32
static int nvidia_card_present() {
    // SetupAPI is loaded here, so no build setting has to name it
    const HMODULE lib = LoadLibraryExW(L"setupapi.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (lib == nullptr) {
        return -1;
    }
    const auto proc = [lib](const char * name) { return reinterpret_cast<void *>(GetProcAddress(lib, name)); };
    const auto get_devices  = reinterpret_cast<decltype(&SetupDiGetClassDevsW)>(proc("SetupDiGetClassDevsW"));
    const auto next_device  = reinterpret_cast<decltype(&SetupDiEnumDeviceInfo)>(proc("SetupDiEnumDeviceInfo"));
    const auto get_property = reinterpret_cast<decltype(&SetupDiGetDeviceRegistryPropertyW)>(
        proc("SetupDiGetDeviceRegistryPropertyW"));
    const auto free_list = reinterpret_cast<decltype(&SetupDiDestroyDeviceInfoList)>(proc("SetupDiDestroyDeviceInfoList"));

    int found = -1;
    if (get_devices != nullptr && next_device != nullptr && get_property != nullptr && free_list != nullptr) {
        const HDEVINFO list = get_devices(nullptr, L"PCI", nullptr, DIGCF_PRESENT | DIGCF_ALLCLASSES);
        if (list != INVALID_HANDLE_VALUE) {
            SP_DEVINFO_DATA device = {};
            device.cbSize          = sizeof(device);
            for (DWORD i = 0; next_device(list, i, &device); ++i) {
                found = found < 0 ? 0 : found;
                wchar_t ids[2048] = {}; // several strings, each ending in a zero, the last one in two
                if (!get_property(list, &device, SPDRP_HARDWAREID, nullptr, reinterpret_cast<BYTE *>(ids),
                                  sizeof(ids) - 2 * sizeof(wchar_t), nullptr)) {
                    continue;
                }
                bool nvidia  = false;
                bool display = false; // class 03: NVIDIA's sound and USB parts are other classes
                for (const wchar_t * id = ids; *id != 0; id += wcslen(id) + 1) {
                    nvidia  = nvidia || wcsstr(id, L"VEN_10DE") != nullptr;
                    display = display || wcsstr(id, L"&CC_03") != nullptr;
                }
                if (nvidia && display) {
                    found = 1;
                }
            }
            free_list(list);
        }
    }
    FreeLibrary(lib);
    return found;
}
#else
static int nvidia_card_present() {
    DIR * d = opendir("/sys/bus/pci/devices");
    if (d == nullptr) {
        return -1;
    }
    int found = -1;
    while (const dirent * e = readdir(d)) {
        if (e->d_name[0] == '.') {
            continue;
        }
        found                  = found < 0 ? 0 : found;
        const std::string dir = std::string("/sys/bus/pci/devices/") + e->d_name;
        // class 0x03....: a display controller
        if (read_sysfs_line(dir + "/vendor") == "0x10de" && read_sysfs_line(dir + "/class").rfind("0x03", 0) == 0) {
            found = 1;
        }
    }
    closedir(d);
    // Linux under Windows (WSL) reaches the card through /dev/dxg and does not list it: cannot tell there
    return found == 0 && access("/dev/dxg", F_OK) == 0 ? -1 : found;
}
#endif

// the probe's output, shared with its reader thread; the reader is detached (and outlives this call)
// if the child can't be reaped, so this does not live on probe_gpus' stack
struct probe_output {
    std::mutex                           mutex;
    std::condition_variable              cv;
    std::vector<std::string>             lines;
    std::string                          pending;   // the undelimited tail of the line being read
    bool                                 eof = false; // the pipe closed: the probe is exiting
    std::chrono::steady_clock::time_point last_data = std::chrono::steady_clock::now(); // last new byte
};

// one run of `llama-server --list-devices`. engine_test: the engine's own test of the cards is left as it is (on,
// unless the person switched it off); false: it is switched off for this run, so that every card is listed
static probe_run run_card_list(const std::string & server, const std::string & bindir, bool engine_test) {
    probe_run run;
    child_process probe;
    std::string err;
    const auto added = env_to_set(engine_test ? std::vector<std::pair<std::string, std::string>>() :
                                  std::vector<std::pair<std::string, std::string>>{ { CARD_TEST_SWITCH, "0" } }, has_env);
    for (const auto & kv : added) {
        set_env(kv.first, kv.second);
        log_line("[aidevgen] GPU probe again with " + kv.first + "=" + kv.second);
    }
    const bool spawned = spawn_child({ server, "--list-devices" }, bindir, probe, err);
    for (const auto & kv : added) {
        unset_env(kv.first);
    }
    if (!spawned) {
        log_line("[aidevgen] GPU probe could not start: " + err);
        run.exit_code = 1;
        return run;
    }

    auto out = std::make_shared<probe_output>();
    child_process pipe_end = probe; // the reader owns the read end and closes it
    std::thread reader([out, pipe_end]() mutable {
        auto on_line = [&out](const std::string & l) {
            std::lock_guard<std::mutex> lk(out->mutex);
            out->lines.push_back(l);
        };
        std::string pending;
        std::string chunk;
        while (read_child(pipe_end, chunk)) {
            feed_lines(pending, chunk, on_line);
            std::lock_guard<std::mutex> lk(out->mutex);
            out->pending   = pending;
            out->last_data = std::chrono::steady_clock::now();
            out->cv.notify_all();
        }
        if (!pending.empty()) {
            on_line(pending);
            pending.clear();
        }
        close_output(pipe_end);
        std::lock_guard<std::mutex> lk(out->mutex);
        out->pending = pending;
        out->eof     = true;
        out->cv.notify_all();
    });

    // llama-server prints the list and exits (its stdout is a pipe, so the list normally arrives just
    // before EOF): wait for its output to close, at most the probe timeout. N10: a driver can instead hang
    // while the probe is exiting, with the device list already fully printed - once list_devices_complete()
    // says so, stop waiting for EOF after a short idle grace and use that list; the hard cap
    // (CARD_CHECK_LIMIT_MS) is for a probe whose list never looks finished (nothing printed, or a crash mid-line)
    bool       eof             = false;
    bool       complete_enough = false;
    bool       said_still_checking = false;
    const auto start = std::chrono::steady_clock::now();
    {
        std::unique_lock<std::mutex> lk(out->mutex);
        for (;;) {
            if (out->eof) {
                eof = true;
                break;
            }
            const auto elapsed = std::chrono::steady_clock::now() - start;
            if (list_devices_complete(out->lines, out->pending) &&
                std::chrono::steady_clock::now() - out->last_data >= std::chrono::milliseconds(GPU_LIST_COMPLETE_GRACE_MS)) {
                complete_enough = true;
                break;
            }
            if (elapsed >= std::chrono::milliseconds(CARD_CHECK_LIMIT_MS)) {
                break; // hard cap: the list never looked finished
            }
            if (!said_still_checking && elapsed >= std::chrono::milliseconds(GPU_STILL_CHECKING_MS)) {
                said_still_checking = true;
                lk.unlock();
                say(still_checking_gpu_text());
                lk.lock();
                continue; // re-check out->eof etc. before waiting again
            }
            out->cv.wait_for(lk, std::chrono::milliseconds(200));
        }
    }
    const bool timed_out = !eof && !complete_enough;

    // closed output (or a device list already complete, N10) means not to wait on it further: give it a
    // moment so the real exit code (a crash, too) is logged, otherwise kill it; every wait is bounded
    long long code   = -1;
    bool      reaped = wait_child(probe, eof ? PROBE_EXIT_WAIT_MS : 0, code);
    if (!reaped) {
        kill_child(probe);
        reaped = wait_child(probe, PROBE_KILL_WAIT_MS, code);
    }
    bool drained = eof;
    if (reaped && !drained) {
        std::unique_lock<std::mutex> lk(out->mutex);
        drained = out->cv.wait_for(lk, std::chrono::milliseconds(PROBE_EXIT_WAIT_MS), [&out]() { return out->eof; });
    }
    if (drained) {
        reader.join();
    } else {
        // a child stuck in a driver call may not die; never wait on it
        log_line("[aidevgen] GPU probe could not be stopped; continuing without it");
        reader.detach();
    }
    close_process(probe);

    std::vector<std::string> lines;
    {
        std::lock_guard<std::mutex> lk(out->mutex);
        lines = out->lines;
    }
    for (const auto & l : lines) {
        log_line("[gpu-probe] " + l);
    }
    log_line("[aidevgen] GPU probe exit code " + std::to_string(code));
    if (complete_enough) {
        log_line("[aidevgen] GPU probe: device list complete but the probe did not exit; stopped it after " +
                 std::to_string(GPU_LIST_COMPLETE_GRACE_MS / 1000) + " s");
    }
    if (timed_out) {
        // a driver that hangs is not trusted, even for the devices it listed before hanging
        log_line("[aidevgen] GPU probe did not finish within " + std::to_string(CARD_CHECK_LIMIT_MS / 1000) +
                 " s (a graphics driver is not answering); ignoring all graphics cards and using the CPU rows");
    }
    run.lines     = lines;
    run.timed_out = timed_out;
    // a list that was complete when the probe was stopped is a good answer, whatever code the stop left
    run.exit_code = complete_enough ? 0 : code;
    return run;
}

// `result`, when given, gets the check's own answer (state, message): "no card" and "could not check" differ
static std::vector<hw_info::gpu> probe_gpus(const std::string & server, const std::string & bindir,
                                            card_probe * result = nullptr) {
    // what an earlier start of a child added must not pass for a value the person set
    restore_env();
    probe_context context;
    context.nvidia_card = nvidia_card_present();
#ifdef _WIN32
    context.cuda_part = data_file_exists(path_join(bindir, "ggml-cuda.dll"));
#else
    context.cuda_part = data_file_exists(path_join(bindir, "libggml-cuda.so"));
#endif
    std::vector<std::string> lines; // of the last run
    const card_probe checked = check_cards([&](bool engine_test) {
        probe_run run = run_card_list(server, bindir, engine_test);
        lines = run.lines;
        return run;
    }, has_env(CARD_TEST_SWITCH), context);
    // v1.2.7: the plan sees these too (other_gpus, in the log with the hardware). it never picks one by itself
    for (const auto & name : integrated_devices(lines)) {
        log_line("[aidevgen] ignoring integrated graphics " + name + " (it shares the system RAM)");
    }
    log_line("[aidevgen] GPU probe: " + std::to_string(checked.gpus.size()) + " usable graphics card(s)");
    for (const auto & device : checked.unusable_devices) {
        log_line("[aidevgen] the engine was not built for the card of " + device);
    }
    log_line("[aidevgen] NVIDIA card in the system: " + std::to_string(context.nvidia_card) + ", CUDA part: " +
             (context.cuda_part ? "yes" : "no") + (checked.message.empty() ? "" : ", " + checked.message));
    if (result != nullptr) {
        *result = checked;
    }
    return checked.gpus;
}

static uint64_t free_ram_bytes() {
#ifdef _WIN32
    MEMORYSTATUSEX ms = {};
    ms.dwLength       = sizeof(ms);
    return GlobalMemoryStatusEx(&ms) ? (uint64_t) ms.ullAvailPhys : 0;
#elif defined(__APPLE__)
    const mach_port_t      host  = mach_host_self();
    vm_size_t              page  = 0;
    vm_statistics64_data_t vm    = {};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_page_size(host, &page) != KERN_SUCCESS ||
        host_statistics64(host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm), &count) != KERN_SUCCESS) {
        return 0;
    }
    // the free pages include the ones read ahead on a guess, which are not counted here; the inactive ones can be given back
    const uint64_t unused = vm.free_count > vm.speculative_count ? (uint64_t) vm.free_count - vm.speculative_count : 0;
    return (unused + vm.inactive_count) * (uint64_t) page;
#else
    uint64_t bytes = 0;
    return meminfo_bytes(read_text_file("/proc/meminfo"), "MemAvailable", bytes) ? bytes : 0;
#endif
}

// the folders inside `dir` (Linux: every entry; a file among them just holds no model)
static std::vector<std::string> subfolders(const std::string & dir) {
    std::vector<std::string> out;
#ifdef _WIN32
    WIN32_FIND_DATAW entry = {};
    const HANDLE     find  = FindFirstFileW(to_wide(dir + "\\*").c_str(), &entry);
    if (find == INVALID_HANDLE_VALUE) {
        return out;
    }
    do {
        const std::string name = to_utf8(entry.cFileName);
        if ((entry.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0 && name != "." && name != "..") {
            out.push_back(path_join(dir, name));
        }
    } while (FindNextFileW(find, &entry));
    FindClose(find);
#else
    if (DIR * d = opendir(dir.c_str())) {
        while (const dirent * e = readdir(d)) {
            const std::string name = e->d_name;
            if (name != "." && name != "..") {
                out.push_back(path_join(dir, name));
            }
        }
        closedir(d);
    }
#endif
    return out;
}

// a file's size, a link followed to its file (the download folder can hold links); 0 when it is not there
static uint64_t file_size_of(const std::string & path) {
#ifdef _WIN32
    const HANDLE h = CreateFileW(to_wide(path).c_str(), FILE_READ_ATTRIBUTES,
                                 FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, 0, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        return 0;
    }
    LARGE_INTEGER size = {};
    const bool    ok   = GetFileSizeEx(h, &size) != 0;
    CloseHandle(h);
    return ok ? (uint64_t) size.QuadPart : 0;
#else
    struct stat st = {};
    return ::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode) ? (uint64_t) st.st_size : 0;
#endif
}

// the files directly inside `dir` with their sizes; a link's size is that of its file
static std::vector<cache_file> files_in(const std::string & dir) {
    std::vector<cache_file> out;
#ifdef _WIN32
    WIN32_FIND_DATAW entry = {};
    const HANDLE     find  = FindFirstFileW(to_wide(dir + "\\*").c_str(), &entry);
    if (find == INVALID_HANDLE_VALUE) {
        return out;
    }
    do {
        if ((entry.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) == 0) {
            cache_file f;
            f.name = to_utf8(entry.cFileName);
            f.link = (entry.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0;
            f.size = file_size_of(path_join(dir, f.name));
            out.push_back(f);
        }
    } while (FindNextFileW(find, &entry));
    FindClose(find);
#else
    if (DIR * d = opendir(dir.c_str())) {
        while (const dirent * e = readdir(d)) {
            const std::string path = path_join(dir, e->d_name);
            struct stat       st   = {};
            if (::lstat(path.c_str(), &st) != 0 || S_ISDIR(st.st_mode)) {
                continue;
            }
            cache_file f;
            f.name = e->d_name;
            f.link = S_ISLNK(st.st_mode);
            f.size = file_size_of(path);
            out.push_back(f);
        }
        closedir(d);
    }
#endif
    return out;
}

// free bytes and size of the drive `folder` is (or will be) on; false = cannot be read
static bool drive_space(std::string folder, uint64_t & free_bytes, uint64_t & size) {
#ifdef _WIN32
    // the download folder is made at the first download: ask the nearest folder that is there
    while (!folder.empty()) {
        const DWORD attr = GetFileAttributesW(to_wide(folder).c_str());
        if (attr != INVALID_FILE_ATTRIBUTES && (attr & FILE_ATTRIBUTE_DIRECTORY) != 0) {
            break;
        }
        const size_t slash = folder.find_last_of("\\/");
        folder.resize(slash == std::string::npos ? 0 : slash);
        if (folder.size() == 2 && folder[1] == ':') {
            folder += "\\"; // the drive itself
            break;
        }
    }
    ULARGE_INTEGER free_to_us = {};
    ULARGE_INTEGER all        = {};
    if (folder.empty() || !GetDiskFreeSpaceExW(to_wide(folder).c_str(), &free_to_us, &all, nullptr)) {
        return false;
    }
    free_bytes = free_to_us.QuadPart;
    size       = all.QuadPart;
    return true;
#else
    const std::string dir = nearest_existing_dir(folder);
    struct statvfs    st  = {};
    if (dir.empty() || statvfs(dir.c_str(), &st) != 0) {
        return false;
    }
    free_bytes = (uint64_t) st.f_bavail * st.f_frsize;
    size       = (uint64_t) st.f_blocks * st.f_frsize;
    return true;
#endif
}

// free bytes of that drive; 0 = cannot be read
static uint64_t drive_free_bytes(const std::string & folder) {
    uint64_t free_bytes = 0;
    uint64_t size       = 0;
    return drive_space(folder, free_bytes, size) ? free_bytes : 0;
}

//
// v1.2.6: the folder for finished chats (launcher-options.h: chat_store_folder, chat_store_limit)
//

// a typed folder is meant from where aidevgen was started; the engine runs in another folder, so it needs the whole path
static std::string full_path(const std::string & path) {
#ifdef _WIN32
    const std::wstring in = to_wide(path);
    std::wstring       out(32768, L'\0'); // the longest path Windows knows
    const DWORD        n = GetFullPathNameW(in.c_str(), (DWORD) out.size(), &out[0], nullptr);
    if (n == 0 || n >= out.size()) {
        return "";
    }
    out.resize(n);
    std::string full = to_utf8(out);
    const bool  root = full.size() <= 3; // "C:\\" keeps its slash
#else
    std::string full = path;
    if (full.empty() || full[0] != '/') {
        char here[PATH_MAX];
        if (::getcwd(here, sizeof(here)) == nullptr) {
            return "";
        }
        full = path_join(here, path);
    }
    const bool root = full.size() <= 1;
#endif
    while (!root && full.size() > 1 && (full.back() == '/' || full.back() == '\\')) {
        full.pop_back();
    }
    return full;
}

static bool folder_exists(const std::string & path) {
#ifdef _WIN32
    const DWORD attr = GetFileAttributesW(to_wide(path).c_str());
    return attr != INVALID_FILE_ATTRIBUTES && (attr & FILE_ATTRIBUTE_DIRECTORY) != 0;
#else
    struct stat st = {};
    return ::stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
#endif
}

// makes the folder and every folder above it that is missing; false when it is not there afterwards
static bool make_folder(const std::string & path) {
    if (folder_exists(path)) {
        return true;
    }
    const size_t slash = path.find_last_of("\\/");
    // slash 0 = directly under the root folder ("/chats"), which is there
    if (slash == std::string::npos || (slash > 0 && !make_folder(path.substr(0, slash)))) {
        return false;
    }
#ifdef _WIN32
    CreateDirectoryW(to_wide(path).c_str(), nullptr);
#else
    ::mkdir(path.c_str(), 0700); // chats are for this user only
#endif
    return folder_exists(path);
}

// bytes of the stored chats in a folder and the folders inside it; other files there do not count, as in the engine's own
// count: --chat-store may name a folder that is full of other things. stops after MAX_STORE_FOLDERS folders: a store has a few,
// and somebody may name a folder that holds half the drive
static const size_t MAX_STORE_FOLDERS = 200; // estimate
static uint64_t folder_bytes(const std::string & dir) {
    std::vector<std::string> todo = { dir };
    uint64_t                 sum  = 0;
    for (size_t i = 0; i < todo.size() && i < MAX_STORE_FOLDERS; ++i) {
        for (const auto & f : files_in(todo[i])) {
            sum += f.link || !is_stored_chat(f.name) ? 0 : f.size;
        }
        if (todo.size() < MAX_STORE_FOLDERS) {
            const std::vector<std::string> inside = subfolders(todo[i]);
            todo.insert(todo.end(), inside.begin(), inside.end());
        }
    }
    return sum;
}

// puts the folder for finished chats and its limit into every setup of a plan. only looks: the folder is made when an
// engine starts with it (make_chat_store). a value that the person set by hand for the engine wins, as for every switch,
// and the engine gets it from here (start_engine), so what is shown, "ready" and the engine agree
static void add_chat_store(std::vector<aidev_plan::setup> & setups, aidev_plan::user_choice choice) {
    restore_env(); // what an earlier start (a speed test) changed must not pass for a value the person set
    choice = chat_store_by_hand(choice, has_env(CHAT_STORE_DIR_SWITCH), get_env(CHAT_STORE_DIR_SWITCH), get_env(CHAT_STORE_MAX_SWITCH));
#ifdef _WIN32
    const bool windows = true;
#else
    const bool windows = false;
#endif
    const std::string cache = model_cache_dir([](const char * name) { return get_env(name); }, windows);

    std::vector<std::pair<std::string, long long>> known; // a folder that was looked at, and its limit
    for (auto & s : setups) {
        const std::string named = chat_store_folder(choice, cache, *aidev_plan::find_model(s.model), v126_built());
        const std::string dir   = named.empty() ? "" : full_path(named);
        if (dir.empty()) {
            set_chat_store(s, "", 0);
            continue;
        }
        auto it = std::find_if(known.begin(), known.end(), [&dir](const std::pair<std::string, long long> & k) { return k.first == dir; });
        if (it == known.end()) {
            uint64_t  free_bytes = 0;
            uint64_t  size       = 0;
            long long limit      = choice.chat_store_size_mb;
            if (limit <= 0 && drive_space(dir, free_bytes, size)) {
                // the model that this start downloads first takes its room on the same drive
                const uint64_t download = choice.chat_store.empty() && s.to_download > 0 ? (uint64_t) s.to_download : 0;
                free_bytes -= std::min(free_bytes, download);
                limit = chat_store_limit(size, free_bytes, folder_exists(dir) ? folder_bytes(dir) : 0);
            }
            it = known.insert(known.end(), { dir, limit });
        }
        set_chat_store(s, dir, it->second);
    }
}

// before an engine starts with it. a folder that cannot be made (a drive that is not there, no rights) never stops the
// start: the chats then stay in memory, as in v1.2.5
static void make_chat_store(aidev_plan::setup & s) {
    if (s.chat_store_dir.empty() || make_folder(s.chat_store_dir)) {
        return;
    }
    log_line("[aidevgen] cannot make the folder " + s.chat_store_dir); // the full path only in the log
    say("The folder for finished chats could not be made, so chats are not kept on the drive this time.");
    set_chat_store(s, "", 0);
}

// MiB per second over pieces spread through a file; 0 when a read fails. read_at reads one piece
static double time_reads(uint64_t file_size, const std::function<bool(uint64_t)> & read_at) {
    const auto offsets = read_test_offsets(file_size, READ_TEST_PIECE_BYTES, READ_TEST_PIECES);
    if (offsets.size() < 2 || !read_at(offsets[0])) { // the first read is not timed: it wakes a sleeping drive
        return 0;
    }
    const auto start   = std::chrono::steady_clock::now();
    uint64_t   bytes   = 0;
    double     seconds = 0;
    for (size_t i = 1; i < offsets.size() && seconds * 1000 < READ_TEST_LIMIT_MS; ++i) {
        if (!read_at(offsets[i])) {
            return 0;
        }
        bytes += READ_TEST_PIECE_BYTES;
        seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    }
    return seconds > 0 ? (double) bytes / (1024.0 * 1024.0) / seconds : 0;
}

// how fast the drive gives a model file, read past the system's file cache; only reads. 0 = not measured
static double drive_read_speed(const std::string & path) {
    if (path.empty()) {
        return 0;
    }
    const size_t piece = (size_t) READ_TEST_PIECE_BYTES;
    double       speed = 0;
#ifdef _WIN32
    const HANDLE h = CreateFileW(to_wide(path).c_str(), GENERIC_READ,
                                 FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                                 FILE_FLAG_NO_BUFFERING, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        return 0;
    }
    // unbuffered reads need an aligned buffer: VirtualAlloc gives whole pages
    void *        buf  = VirtualAlloc(nullptr, piece, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    LARGE_INTEGER size = {};
    if (buf != nullptr && GetFileSizeEx(h, &size)) {
        speed = time_reads((uint64_t) size.QuadPart, [&](uint64_t offset) {
            OVERLAPPED at = {};
            at.Offset     = (DWORD) offset;
            at.OffsetHigh = (DWORD) (offset >> 32);
            DWORD got     = 0;
            return ReadFile(h, buf, (DWORD) piece, &got, &at) && got == piece;
        });
    }
    if (buf != nullptr) {
        VirtualFree(buf, 0, MEM_RELEASE);
    }
    CloseHandle(h);
#else
#if defined(__APPLE__)
    const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
#else
    const int fd = open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
#endif
    if (fd < 0) {
        return 0;
    }
#if defined(__APPLE__)
    fcntl(fd, F_NOCACHE, 1); // in place of O_DIRECT; what is in the file cache already still comes from there
#endif
    void *      buf = nullptr;
    struct stat st  = {};
    if (posix_memalign(&buf, 4096, piece) == 0 && fstat(fd, &st) == 0) {
        speed = time_reads((uint64_t) st.st_size, [&](uint64_t offset) {
            return pread(fd, buf, piece, (off_t) offset) == (ssize_t) piece;
        });
    }
    std::free(buf);
    close(fd);
#endif
    return speed;
}

// what the download folder holds: the models that are complete, how much of the others is there already, and
// the free room on its drive
static downloads_found look_at_downloads(aidev_plan::pc_facts & facts) {
    const auto env = [](const char * name) { return get_env(name); };
#ifdef _WIN32
    const bool windows = true;
#else
    const bool windows = false;
#endif
    const std::string     cache = model_cache_dir(env, windows);
    const downloads_found found = find_downloads(cache, aidev_plan::models(), subfolders, file_size_of);
    facts.downloads_known = !cache.empty();
    facts.downloaded      = found.ids;
    facts.part_bytes.clear();
    for (const auto & row : aidev_plan::models()) {
        if (std::find(found.ids.begin(), found.ids.end(), row.id) != found.ids.end()) {
            continue;
        }
        const uint64_t there = bytes_present(cache, row, subfolders, files_in);
        if (there > 0) {
            facts.part_bytes.emplace_back(row.id, there);
        }
    }
    facts.drive_free = drive_free_bytes(cache);
    return found;
}

// v1.2.5: this PC's own speeds into the facts; defined with the record's file, further down
static void load_measured(const hw_info & hw, aidev_plan::pc_facts & facts);

// v1.2.4: every fact the plan needs, in one call; main() calls only this for the hardware. fills `hw` the
// way the old code did (RAM, cores, model disk, cards) and returns the plan's facts.
// skip_cards: a CPU-only start was asked for, so the graphics card check is not run (probe_state not_run).
[[maybe_unused]] static aidev_plan::pc_facts detect_pc_facts(hw_info & hw, const std::string & server,
                                                              const std::string & bindir, bool skip_cards) {
    const auto env = [](const char * name) { return get_env(name); };
#ifdef _WIN32
    const bool windows = true;
#else
    const bool windows = false;
#endif
    detect_ram_and_cores(hw);
    hw.model_disk = detect_model_disk(locate_model_drive(env));
    card_probe probe; // state not_run
    if (!skip_cards) {
        hw.gpus = probe_gpus(server, bindir, &probe);
        hw.other_gpus = probe.other_gpus; // v1.2.7: never into hw.gpus, see hw_info
    }

    aidev_plan::pc_facts  facts = make_pc_facts(hw, probe, free_ram_bytes(), 0, 0, windows);
    // v1.2.5 (Windows): the card check does not see what other programs hold, so the system is asked for it, after
    // the check has ended (its own use is gone then); and how much memory the system can still promise
    for (const auto & line : apply_system_memory(facts, read_system_memory(has_card_memory(facts)))) {
        log_line("[aidevgen] " + line);
    }
    const downloads_found found = look_at_downloads(facts);
    facts.drive_read_mib_s      = drive_read_speed(found.test_file);
    g_unusable_cuda             = unusable_cuda_devices(facts.cards);

    std::string downloaded;
    for (const auto & id : found.ids) {
        downloaded += " " + id;
    }
    for (const auto & part : facts.part_bytes) {
        downloaded += ", " + part.first + " " + std::to_string(part.second) + " bytes so far";
    }
    log_line("[aidevgen] facts: RAM free " + std::to_string(facts.ram_free) + ", cores " + std::to_string(facts.cores) +
             ", drive free " + std::to_string(facts.drive_free) + ", drive read " +
             std::to_string((long long) facts.drive_read_mib_s) + " MiB/s, downloaded:" +
             (downloaded.empty() ? std::string(" none") : downloaded));
    load_measured(hw, facts);
    return facts;
}

//
// sockets: port probe and the download-progress stream
//

#ifdef _WIN32
using socket_t = SOCKET;
static const socket_t BAD_SOCKET = INVALID_SOCKET;
static void close_socket(socket_t s) { closesocket(s); }
static socket_t new_socket() {
    return WSASocketW(AF_INET, SOCK_STREAM, IPPROTO_TCP, nullptr, 0, WSA_FLAG_OVERLAPPED | WSA_FLAG_NO_HANDLE_INHERIT);
}
#else
using socket_t = int;
static const socket_t BAD_SOCKET = -1;
static void close_socket(socket_t s) { close(s); }
static socket_t new_socket() {
#if defined(__APPLE__)
    const int s = socket(AF_INET, SOCK_STREAM, 0);
    if (s >= 0) {
        const int on = 1;
        fcntl(s, F_SETFD, FD_CLOEXEC);
        setsockopt(s, SOL_SOCKET, SO_NOSIGPIPE, &on, sizeof(on)); // a closed connection is an error, not a signal
    }
    return s;
#else
    return socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
#endif
}
#endif

static sockaddr_in loopback(int port) {
    sockaddr_in addr = {};
    addr.sin_family      = AF_INET;
    addr.sin_port        = htons((uint16_t) port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    return addr;
}

static void set_nonblocking(socket_t s, bool on) {
#ifdef _WIN32
    u_long mode = on ? 1 : 0;
    ioctlsocket(s, FIONBIO, &mode);
#else
    const int flags = fcntl(s, F_GETFL, 0);
    fcntl(s, F_SETFL, on ? (flags | O_NONBLOCK) : (flags & ~O_NONBLOCK));
#endif
}

// a connected (blocking) socket to 127.0.0.1:port, or BAD_SOCKET if nothing answers within timeout_ms
static socket_t tcp_connect(int port, int timeout_ms) {
    socket_t s = new_socket();
    if (s == BAD_SOCKET) {
        return BAD_SOCKET;
    }
    const sockaddr_in addr = loopback(port);
    set_nonblocking(s, true);
    bool ok = connect(s, reinterpret_cast<const sockaddr *>(&addr), sizeof(addr)) == 0;
    if (!ok) {
#ifdef _WIN32
        if (WSAGetLastError() == WSAEWOULDBLOCK) {
            fd_set wr;
            fd_set ex;
            FD_ZERO(&wr);
            FD_ZERO(&ex);
            FD_SET(s, &wr);
            FD_SET(s, &ex);
            timeval tv = { timeout_ms / 1000, (timeout_ms % 1000) * 1000 };
            ok = select(0, nullptr, &wr, &ex, &tv) > 0 && FD_ISSET(s, &wr) && !FD_ISSET(s, &ex);
        }
#else
        if (errno == EINPROGRESS) {
            pollfd pfd = { s, POLLOUT, 0 };
            if (poll(&pfd, 1, timeout_ms) > 0) {
                int so_err = 0;
                socklen_t len = sizeof(so_err);
                ok = getsockopt(s, SOL_SOCKET, SO_ERROR, &so_err, &len) == 0 && so_err == 0;
            }
        }
#endif
    }
    if (!ok) {
        close_socket(s);
        return BAD_SOCKET;
    }
    set_nonblocking(s, false);
    return s;
}

// free = we can bind it AND nothing answers on it (Windows lets a specific-address bind coexist with
// another program's wildcard listener, so the bind alone is not proof)
static bool port_is_free(int port) {
    socket_t s = new_socket();
    if (s == BAD_SOCKET) {
        return false;
    }
#ifdef _WIN32
    BOOL exclusive = TRUE;
    setsockopt(s, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, reinterpret_cast<const char *>(&exclusive), sizeof(exclusive));
#else
    // Linux keeps a port for a minute after its last connection closed. llama-server binds it all the same, so
    // with --port a second try, or an app that starts aidevgen again at once, must not read as "taken"
    const int reuse = 1;
    setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
#endif
    const sockaddr_in addr = loopback(port);
    const bool bound = bind(s, reinterpret_cast<const sockaddr *>(&addr), sizeof(addr)) == 0;
    close_socket(s);
    if (!bound) {
        return false;
    }
    socket_t c = tcp_connect(port, 300);
    if (c != BAD_SOCKET) {
        close_socket(c);
        return false;
    }
    return true;
}

// the start-up notices, shared by the server-output reader (loading / listening lines) and the
// progress follower (/models/sse events and the 15 s timer); say() is always called outside the lock
struct shared_notices {
    std::mutex      mutex;
    startup_notices state;
};

// llama-server prints no download bar into a pipe, but it serves /models/sse while it downloads:
// follow that stream until the model is loaded
static void follow_download_progress(int port, shared_notices & notices, const std::atomic<bool> & stop) {
    const std::string request =
        "GET /models/sse HTTP/1.1\r\n"
        "Host: 127.0.0.1:" + std::to_string(port) + "\r\n"
        "Accept: text/event-stream\r\n"
        "Connection: close\r\n\r\n";

    // 15 s with nothing from the server (no progress, no "download over", no loading line): say, in
    // words true for a first or a cached start, that the model is being made ready
    const auto started = std::chrono::steady_clock::now();
    auto maybe_notice = [&]() {
        if (stop.load()) {
            return;
        }
        const int64_t elapsed_ms = (int64_t) std::chrono::duration_cast<std::chrono::milliseconds>(
                                       std::chrono::steady_clock::now() - started).count();
        std::string text;
        {
            std::lock_guard<std::mutex> lk(notices.mutex);
            text = notices.state.tick(elapsed_ms);
        }
        if (!text.empty()) {
            say(text);
        }
    };
    auto on_event = [&](const std::string & line) {
        uint64_t done   = 0;
        uint64_t total  = 0;
        bool     helper = false;
        if (parse_download_progress(line, done, total, &helper)) {
            std::string text;
            {
                std::lock_guard<std::mutex> lk(notices.mutex);
                text = notices.state.progress(done, total, helper);
            }
            say_progress(done, total, text);
        } else if (sse_download_over(line)) {
            std::lock_guard<std::mutex> lk(notices.mutex);
            notices.state.download_over();
        }
    };

    while (!stop.load()) {
        maybe_notice();
        socket_t s = tcp_connect(port, 300);
        if (s == BAD_SOCKET) {
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
            continue;
        }
#ifdef _WIN32
        DWORD rcv_timeout = 500;
        setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char *>(&rcv_timeout), sizeof(rcv_timeout));
        const bool sent = send(s, request.data(), (int) request.size(), 0) == (int) request.size();
#else
        timeval rcv_timeout = { 0, 500000 };
        setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &rcv_timeout, sizeof(rcv_timeout));
        const bool sent = send(s, request.data(), request.size(), MSG_NOSIGNAL) == (ssize_t) request.size();
#endif
        std::string pending;
        while (sent && !stop.load()) {
            maybe_notice();
            char buf[4096];
            const int n = (int) recv(s, buf, sizeof(buf), 0);
            if (n > 0) {
                feed_lines(pending, std::string(buf, (size_t) n), on_event);
                continue;
            }
#ifdef _WIN32
            if (n < 0 && WSAGetLastError() == WSAETIMEDOUT) {
                continue;
            }
#else
            if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) {
                continue;
            }
#endif
            break; // closed or failed: reconnect
        }
        close_socket(s);
        if (!stop.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
        }
    }
}

//
// browser
//

static bool open_browser(const std::string & url) {
    if (g_no_browser || g_json) {
        log_line("[aidevgen] started for an app, not opening " + url);
        return true;
    }
    // test hook: automated runs set AIDEVGEN_NO_BROWSER=1 so no browser window appears
    const std::string no_browser = get_env("AIDEVGEN_NO_BROWSER");
    if (!no_browser.empty() && no_browser != "0") {
        log_line("[aidevgen] AIDEVGEN_NO_BROWSER is set, not opening " + url);
        return true;
    }
#ifdef _WIN32
    const HINSTANCE r = ShellExecuteW(nullptr, L"open", to_wide(url).c_str(), nullptr, nullptr, SW_SHOWNORMAL);
    return reinterpret_cast<INT_PTR>(r) > 32;
#else
    // posix_spawnp, not fork: other threads are running by now
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_addopen(&fa, STDIN_FILENO,  "/dev/null", O_RDONLY, 0);
    posix_spawn_file_actions_addopen(&fa, STDOUT_FILENO, "/dev/null", O_WRONLY, 0);
    posix_spawn_file_actions_addopen(&fa, STDERR_FILENO, "/dev/null", O_WRONLY, 0);
#if defined(__APPLE__)
    std::string prog = "open";
#else
    std::string prog = "xdg-open";
#endif
    std::string arg  = url;
    char * const av[] = { &prog[0], &arg[0], nullptr };
    pid_t pid = -1;
#if defined(__APPLE__)
    const int rc = posix_spawnp(&pid, "open", &fa, nullptr, av, environ);
#else
    const int rc = posix_spawnp(&pid, "xdg-open", &fa, nullptr, av, environ);
#endif
    posix_spawn_file_actions_destroy(&fa);
    if (rc != 0) {
        return false;
    }
    std::thread([pid]() {
        int status = 0;
        waitpid(pid, &status, 0);
    }).detach();
    return true;
#endif
}

//
// Ctrl+C and closing the window stop llama-server too
//

#ifdef _WIN32
static std::atomic<bool> g_stop_asked{ false };

static BOOL WINAPI on_console_event(DWORD event) {
    (void) event;
    g_stop_asked.store(true); // first: the server's end below must not read as a start that failed
    void * server = g_server.load();
    if (server != nullptr) {
        TerminateProcess(static_cast<HANDLE>(server), 1);
    }
    restore_console_input();
    const int code = g_end_code.load();
    json_line(json_stopped(code), true);
    // Windows' own handler would end the launcher the same way, but with a code of its own (0xC000013A). the
    // job object takes anything left
    ExitProcess((UINT) code);
}
#else
static void on_signal(int sig) {
    (void) sig;
    const int saved_errno = errno; // the interrupted code may be about to read errno
    g_interrupted = 1;
    const int pid = g_server_pid.load();
    if (pid > 0) {
        kill(pid, SIGTERM);
    }
    errno = saved_errno;
}
#endif

static void install_stop_handlers() {
#ifdef _WIN32
    g_job = CreateJobObjectW(nullptr, nullptr);
    if (g_job != nullptr) {
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION info = {};
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        SetInformationJobObject(g_job, JobObjectExtendedLimitInformation, &info, sizeof(info));
    }
    SetConsoleCtrlHandler(on_console_event, TRUE);
#else
    struct sigaction sa = {};
    sa.sa_handler = on_signal;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGINT, &sa, nullptr);
    sigaction(SIGTERM, &sa, nullptr);
    sigaction(SIGHUP, &sa, nullptr);
    signal(SIGPIPE, SIG_IGN);
#endif
}

static bool interrupted() {
#ifdef _WIN32
    return g_stop_asked.load(); // the handler is about to end the launcher itself
#else
    return g_interrupted != 0;
#endif
}

//
// one copy at a time: a second double-click must not start a second server (twice the RAM); it opens the
// running copy's chat instead
//

// the per-user folder of the Linux lock file and of both OSes' port file
static std::string instance_dir() {
#ifdef _WIN32
    wchar_t     tmp[MAX_PATH + 1];
    const DWORD n   = GetTempPathW(MAX_PATH + 1, tmp); // per user
    std::string dir = n > 0 ? to_utf8(std::wstring(tmp, n)) : std::string(".");
    if (!dir.empty() && (dir.back() == '\\' || dir.back() == '/')) {
        dir.pop_back();
    }
    return dir;
#else
    std::string dir = get_env("XDG_RUNTIME_DIR");
    if (dir.empty()) {
        dir = get_env("TMPDIR");
    }
    if (dir.empty()) {
        dir = "/tmp";
    }
    return dir;
#endif
}

static std::string instance_file(const char * ext) {
#ifdef _WIN32
    return path_join(instance_dir(), std::string("aidevgen-launcher.") + ext);
#else
    return path_join(instance_dir(), "aidevgen-launcher-" + std::to_string((unsigned long) getuid()) + "." + ext);
#endif
}

#ifdef _WIN32
static HANDLE g_instance_mutex = nullptr; // held, never closed: released by Windows when the launcher ends
#else
static int    g_instance_fd    = -1;      // held, never closed: the flock goes away with the launcher
#endif

// false only when another launcher of this user already holds the lock; any other failure lets it run
static bool acquire_single_instance() {
#ifdef _WIN32
    // "Local\": per logon session (the user at the desktop); not inheritable, so children don't keep it
    g_instance_mutex = CreateMutexW(nullptr, FALSE, L"Local\\aidevgen-launcher");
    if (g_instance_mutex == nullptr) {
        return true;
    }
    if (GetLastError() == ERROR_ALREADY_EXISTS) {
        CloseHandle(g_instance_mutex);
        g_instance_mutex = nullptr;
        return false;
    }
    return true;
#else
    const std::string path = instance_file("lock");
    g_instance_fd = open(path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0600);
    if (g_instance_fd < 0) {
        return true;
    }
    if (flock(g_instance_fd, LOCK_EX | LOCK_NB) != 0) {
        const int e = errno;
        close(g_instance_fd);
        g_instance_fd = -1;
        return e != EWOULDBLOCK;
    }
    return true;
#endif
}

static FILE * open_for_read(const std::string & path) {
#ifdef _WIN32
    return _wfsopen(to_wide(path).c_str(), L"rbN", _SH_DENYNO);
#else
    return fopen(path.c_str(), "rbe");
#endif
}

static std::string read_small_file(const std::string & path) {
    FILE * f = open_for_read(path);
    if (f == nullptr) {
        return "";
    }
    char         buf[256];
    const size_t n = fread(buf, 1, sizeof(buf), f);
    fclose(f);
    return std::string(buf, n);
}

// the running copy's chat port, for a second copy to open
static void write_port_file(int port) {
    FILE * f = open_for_write(instance_file("port"));
    if (f != nullptr) {
        fprintf(f, "%d\n", port);
        fclose(f);
    }
}

static void remove_port_file() {
#ifdef _WIN32
    _wremove(to_wide(instance_file("port")).c_str());
#else
    unlink(instance_file("port").c_str());
#endif
}

// GET /health on 127.0.0.1:port answers 200: the running copy's chat is up
static bool chat_answers(int port) {
    socket_t s = tcp_connect(port, 1000);
    if (s == BAD_SOCKET) {
        return false;
    }
    const std::string request = "GET /health HTTP/1.1\r\nHost: 127.0.0.1:" + std::to_string(port) +
                                "\r\nConnection: close\r\n\r\n";
#ifdef _WIN32
    DWORD rcv_timeout = 3000;
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char *>(&rcv_timeout), sizeof(rcv_timeout));
    const bool sent = send(s, request.data(), (int) request.size(), 0) == (int) request.size();
#else
    timeval rcv_timeout = { 3, 0 };
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &rcv_timeout, sizeof(rcv_timeout));
    const bool sent = send(s, request.data(), request.size(), MSG_NOSIGNAL) == (ssize_t) request.size();
#endif
    std::string head;
    while (sent && head.find("\r\n") == std::string::npos && head.size() < 512) {
        char buf[256];
        const int n = (int) recv(s, buf, sizeof(buf), 0);
        if (n <= 0) {
            break;
        }
        head.append(buf, (size_t) n);
    }
    close_socket(s);
    return parse_http_status(head) == 200;
}

// a second double-click: open the running copy's chat again if it answers, else say to use that window. an app
// that asked for no browser did not get the start it wanted, so for it this is an error
static int second_copy() {
    const int port = parse_port_file(read_small_file(instance_file("port")));
    if (!g_json && !g_no_browser && port > 0 && chat_answers(port)) {
        say(already_running_opening_text());
        open_browser("http://127.0.0.1:" + std::to_string(port));
        std::this_thread::sleep_for(std::chrono::milliseconds(SECOND_COPY_WAIT_MS));
        return (int) launcher_exit::fine;
    }
    return stop_with(launcher_exit::other, already_running_message());
}

// build identity: the sha256 of the bytes that actually run, so evidence ties to the shipped files
static std::string file_sha256(const std::string & path) {
    FILE * f = open_for_read(path);
    if (f == nullptr) {
        return "(unreadable)";
    }
    sha256_stream     h;
    std::vector<char> buf(1 << 16);
    size_t            n = 0;
    while ((n = fread(buf.data(), 1, buf.size(), f)) > 0) {
        h.update(buf.data(), n);
    }
    fclose(f);
    return h.hex();
}

#ifndef _WIN32
#if !defined(__APPLE__) // the Mac's Finder opens a terminal window by itself
// Linux, started from a file manager (no terminal): run again inside a terminal emulator so there is a
// window to read; without one, say so in the log and on the desktop, and never run unseen
static bool spawn_detached(const std::vector<std::string> & argv) {
    std::vector<char *> av;
    for (const auto & a : argv) {
        av.push_back(const_cast<char *>(a.c_str()));
    }
    av.push_back(nullptr);
    pid_t pid = -1;
    // glibc's posix_spawnp reports a failed exec (program not installed) as its return value
    return posix_spawnp(&pid, av[0], nullptr, nullptr, av.data(), environ) == 0;
}

// round 1 (N7 redesign): writes the relaunch script to the first candidate directory
// (relaunch_script_dirs) that is both a safe, never-needs-quoting path (is_safe_relaunch_path) and
// actually writable; "" and a reason in `why` if none of them work, so the caller can fall back to the
// old quoted argv/string form (terminal_commands) and log why
static std::string write_relaunch_script(const std::string & self_exe, const std::vector<std::string> & args,
                                          std::string & why) {
    const std::string text = relaunch_script_text(self_exe, args);
    const std::string name = relaunch_script_name((long) getpid());
    for (const auto & dir : relaunch_script_dirs([](const char * n) { return get_env(n); })) {
        const std::string path = path_join(dir, name);
        if (!is_safe_relaunch_path(path)) {
            why = "the relaunch script's path would need quoting itself: " + path;
            continue;
        }
        // O_EXCL: never follow or overwrite anything already at this (predictable, pid-based) path.
        // 0600 is final: the terminal runs it as `sh <path>`, so it never needs an exec bit
        const int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
        if (fd < 0) {
            why = "could not create the relaunch script in " + dir + ": " + std::strerror(errno);
            continue;
        }
        const ssize_t written = write(fd, text.data(), text.size());
        close(fd);
        if (written < 0 || (size_t) written != text.size()) {
            why = "could not write the relaunch script in " + dir;
            unlink(path.c_str());
            continue;
        }
        return path;
    }
    return "";
}

static int relaunch_in_terminal(const std::string & self_exe, const std::vector<std::string> & args,
                                const std::string & bindir) {
    setenv(terminal_guard_var(), "1", 1); // the copy inside the terminal must not re-launch again (the
                                           // env var passes through every emulator and through "sh")
    std::string why;
    const std::string script = write_relaunch_script(self_exe, args, why);
    bool log_opened = false;
    if (script.empty()) {
        // noteworthy either way: say why, same as the current behaviour's own failure logging below
        open_log(bindir);
        log_opened = true;
        log_line("[aidevgen] relaunch script not used, falling back to the quoted command line: " + why);
    }
    const auto commands = script.empty() ? terminal_commands(self_exe, args) : terminal_script_commands(script);
    for (const auto & cmd : commands) {
        if (spawn_detached(cmd)) {
            return 0;
        }
    }
    if (!log_opened) {
        open_log(bindir);
    }
    log_line("[aidevgen] " + no_terminal_message());
    for (const auto & cmd : notify_commands(no_terminal_message())) {
        if (spawn_detached(cmd)) {
            break;
        }
    }
    return 1;
}
#endif
#endif

//
// main
//

static void log_plan(const char * what, const launch_plan & plan) {
    log_line(std::string("[aidevgen] ") + what + ": " + model_name(plan.model) + " / " + plan.backend + " / -dev " +
             plan.device + " / threads " + std::to_string(plan.threads) + " / threads_batch " +
             (plan.threads_batch == 0 ? std::string("(none)") : std::to_string(plan.threads_batch)) +
             (plan.cpu_mask_batch.empty() ? std::string() : " mask " + plan.cpu_mask_batch) +
             " / moe cache " + std::to_string(plan.moe_cache_mib) + " MiB; " + plan.reason);
}

static void log_hardware(const hw_info & hw) {
    log_line("[aidevgen] RAM bytes " + std::to_string(hw.ram_bytes) + ", logical cores " +
             std::to_string(hw.logical_cores) + ", smt " + (hw.smt ? "yes" : "no"));
    // tester data for the open question (intel_hybrid_threads.md): every start, hybrid or not
    log_line("[aidevgen] cores: P " + std::to_string(hw.perf_cores) + ", logical " +
             std::to_string(hw.logical_cores));
    if (hw.ram_host_bytes > 0) {
        log_line("[aidevgen] container limit in force: the host has RAM bytes " + std::to_string(hw.ram_host_bytes) +
                 " and " + std::to_string(hw.cores_host) + " cores");
    }
    log_line("[aidevgen] installed RAM " + std::to_string(hw.installed_ram_bytes) + ", model disk " +
             disk_kind_name(hw.model_disk));
    for (const auto & g : hw.gpus) {
        log_line("[aidevgen] GPU " + g.dev_name + " (" + g.backend + ") " + g.description + ", VRAM free " +
                 std::to_string(g.vram_free) + " of " + std::to_string(g.vram_total));
    }
    for (const auto & g : hw.other_gpus) {
        log_line("[aidevgen] untested card type " + g.dev_name + " (" + g.backend + ") " + g.description + ", memory free " +
                 std::to_string(g.vram_free) + " of " + std::to_string(g.vram_total) + (g.shared_memory ? ", shares the RAM" : "") +
                 (g.chip.empty() ? "" : ", chip " + g.chip) + (g.engine_setting.empty() ? "" : ", device " + g.engine_setting) +
                 (g.why_not.empty() ? "" : ", not used: " + g.why_not));
    }
}

//
// RAM-speed hint: SMBIOS type 17, read by read_raw_smbios() above and parsed by launcher-memory.cpp. the
// hint always goes to the log; it's shown in the window only the first time this hardware (including the
// memory state itself) is seen, tracked by a small hardware-change cache file next to aidevgen-log.txt
//

// the directory a log-style path lives in, so the hardware-cache file can sit next to it even when
// open_log() fell back to the temp folder (a read-only install folder)
static std::string dir_of_path(const std::string & path) {
    const size_t sep = path.find_last_of("/\\");
    return sep == std::string::npos ? std::string(".") : path.substr(0, sep);
}

static std::string hwcache_path() {
    return path_join(dir_of_path(g_log_path), "aidevgen-hwcache.txt");
}

// unbounded (unlike read_small_file's 256-byte buffer): a fingerprint with several GPUs can run long
static std::string read_whole_file(const std::string & path) {
    FILE * f = open_for_read(path);
    if (f == nullptr) {
        return ""; // missing or unreadable: fingerprint_changed() treats this the same as "changed"
    }
    std::string out;
    char        buf[1024];
    size_t      n;
    while ((n = fread(buf, 1, sizeof(buf), f)) > 0) {
        out.append(buf, n);
    }
    fclose(f);
    return out;
}

static std::string read_hwcache() {
    return read_whole_file(hwcache_path());
}

static void write_hwcache(const std::string & fingerprint) {
    FILE * f = open_for_write(hwcache_path());
    if (f == nullptr) {
        return; // a failed write must never stop the launcher: the hint just shows again next start
    }
    fwrite(fingerprint.data(), 1, fingerprint.size(), f);
    fclose(f);
}

// v1.2.5: the record of the speeds this PC measured itself (launcher-measured.h). a file that does not count is
// simply not used: nothing is said about it
static aidevgen_measured::pc_print g_pc_print; // this PC, as the last look at its facts saw it
static bool g_self_measure = false; // v1.2.6: --self-measure: an app wants the short speed check at a first start too

static std::string measured_path() {
    return path_join(dir_of_path(g_log_path), aidevgen_measured::FILE_NAME);
}

static void load_measured(const hw_info & hw, aidev_plan::pc_facts & facts) {
    g_pc_print = aidevgen_measured::make_pc_print(hw, parse_smbios_memory(read_raw_smbios()),
                                                  facts.card_probe == aidev_plan::probe_state::ok);
    facts.measured = aidevgen_measured::read_record(read_whole_file(measured_path()), g_pc_print);
    // v1.2.6: a row without a speed only says that the short check was tried
    const auto speeds = std::count_if(facts.measured.begin(), facts.measured.end(),
                                      [](const aidev_plan::measured_speed & m) { return m.tok_s > 0; });
    if (speeds > 0) {
        log_line("[aidevgen] speeds measured on this PC: " + std::to_string(speeds));
    }
}

static void keep_measured(const aidev_plan::measured_speed & m) {
    // read before the file is opened for writing, which empties it
    const std::string text = aidevgen_measured::add_to_record(read_whole_file(measured_path()), g_pc_print, m);
    FILE * f = open_for_write(measured_path());
    if (f == nullptr) {
        return; // a failed write must never stop the launcher: the plan stays with its estimate
    }
    fwrite(text.data(), 1, text.size(), f);
    fclose(f);
}

static void handle_memory_hint(const hw_info & hw) {
    const memory_info m = parse_smbios_memory(read_raw_smbios());
    log_line("[aidevgen] memory: " + memory_summary(m));

    const std::string advice = memory_advice(m);
    if (!advice.empty()) {
        log_line("[aidevgen] memory advice: " + advice);
    }

    const std::string now = hardware_fingerprint(hw, m);
    if (!advice.empty() && fingerprint_changed(read_hwcache(), now)) {
        say(advice);
    }
    if (!g_json) { // an app shows no advice: it stays for the first start that a person sees
        write_hwcache(now); // rewritten after every such start, whether or not the advice was shown this time
    }
}

struct run_result {
    int  exit_status = 0;     // the launcher's own exit status once finished
    bool try_lower   = false; // it died before it listened, for a reason a lower setup can survive
};

// one start of llama-server, ready to run: made from a setup of the plan or from an old --force plan
struct engine_start {
    launch_plan summary; // model, backend, threads ...: what the notices, the log and the speed report name
    std::string command; // the aidevgen command that starts this setup, for the speed report; "" for --force
    std::function<std::vector<std::string>(int port)> args; // llama-server's argv, once the port is known
    std::vector<std::pair<std::string, std::string>>  env;
    std::vector<std::string>                          devices; // the "-dev" values it computes on
    aidev_plan::setup named; // its model, place, profile, chat length and chats. a --force plan fills only these
    std::string       force; // the name of the --force plan; "" for a setup of the plan
};

static engine_start start_of_plan(const launch_plan & plan, const std::string & force, const std::string & bindir) {
    engine_start e;
    // as build_args() starts it: the card plans keep the experts in RAM and a cache of them on the card, the CUDA
    // one is always exact. setup's own defaults are the one chat of 8192 tokens
    e.named.model   = model_row_of(plan.model)->id;
    e.named.where   = plan.backend == "CPU" ? aidev_plan::place::cpu : aidev_plan::place::hybrid;
    e.named.profile = plan.exact_mode || plan.backend == "CUDA" ? "exact" : "balanced";
    e.named.chat_bits = force_chat_bits(plan); // v1.2.5: what the engine takes by itself, for "ready"
    e.force         = force;
    e.summary = plan;
    e.args    = [plan, bindir](int port) { return build_args(plan, port, bindir); };
    e.env     = build_env(plan);
    e.devices = { plan.device };
    return e;
}

static engine_start start_of_setup(const aidev_plan::setup & s, const std::string & bindir) {
    const aidev_plan::model_row row = *aidev_plan::find_model(s.model); // a setup's names come from the tables
    engine_start  e;
    launch_plan & p    = e.summary;
    p.model            = model_kind_of(row.id);
    p.backend          = s.backend;
    p.device           = s.devices.empty() ? "none" : s.devices.front();
    p.threads          = s.threads;
    p.threads_batch    = s.threads_batch;
    p.cpu_mask_batch   = s.cpu_mask_batch;
    p.moe_cache_mib    = s.card_cache_mib;
    p.low_ram          = s.model_mapped;
    p.prompt_cache_mib = s.prompt_cache_mib;
    p.reason           = s.reason;
    e.command          = setup_command(s);
    const std::string helper = s.use_helper ? local_helper_path(row.helper_file, bindir) : "";
    e.args = [s, row, bindir, helper](int port) { return setup_args(s, row, port, bindir, helper); };
    e.env     = setup_env(s);
    e.devices = s.devices;
    e.named   = s;
    return e;
}

static bool is_windows() {
#ifdef _WIN32
    return true;
#else
    return false;
#endif
}

// Starts the plan's llama-server on the given port. The chat run (run_server) and --benchmark
// (run_benchmark) both start the engine only through here, so the benchmark measures exactly the
// setup a chat runs with: the same environment, the same arguments, the same Ctrl+C handle, and on
// Windows the same power-throttling opt-out (with its log line). On failure, logs the reason and
// returns false; the caller shows its own message.
static bool start_engine(const engine_start & start, int port, const std::string & bindir, child_process & srv) {
    restore_env();
    // the engine's own card test stops a start when ANY CUDA card in the PC is older than the build covers, also
    // with "-dev none" and also when the setup uses a newer card beside it. card_test_may_be_off() says when that
    // test is switched off. a value set by hand wins, for this and every other variable. not tried on a real old card
    // v1.2.6: and what this version adds is switched off here where it ships switched off
    std::vector<std::pair<std::string, std::string>> env = with_parts_off(start.env, v126_built());
    const bool has_switch = std::any_of(env.begin(), env.end(), [](const std::pair<std::string, std::string> & kv) { return kv.first == CARD_TEST_SWITCH; });
    if (!has_switch && card_test_may_be_off(start.summary.backend, start.devices, g_unusable_cuda)) {
        env.emplace_back(CARD_TEST_SWITCH, "0");
    }
    // v1.2.6: the folder for finished chats and its limit are always the ones of this start, also when it has none
    env = with_store_cleared(env, [](const std::string & name) { return !get_env(name).empty(); });
    for (const auto & kv : env) {
        if (has_env(kv.first) && !set_by_aidevgen_only(kv.first)) {
            log_line("[aidevgen] env " + kv.first + " stays as set by hand");
        }
    }
    for (const auto & kv : env_to_set(env, has_env)) {
        g_env_before.emplace_back(kv.first, get_env(kv.first));
        if (kv.second.empty()) {
            unset_env(kv.first);
        } else {
            set_env(kv.first, kv.second);
        }
        log_line("[aidevgen] env " + kv.first + "=" + kv.second);
    }
    const std::vector<std::string> args = start.args(port);
    log_line("[aidevgen] command line: " + win_cmdline(args));

    std::string err;
    if (!spawn_child(args, bindir, srv, err)) {
        log_line("[aidevgen] could not start " + path_join(bindir, server_exe_name()) + ": " + err);
        return false;
    }
#ifdef _WIN32
    g_server.store(srv.process);
    // paired with --prio 1 in build_args (ABOVE_NORMAL_PRIORITY_CLASS, common.cpp:488-506): EcoQoS/power
    // throttling can otherwise still slow the engine down on battery or under thermal pressure
    {
        PROCESS_POWER_THROTTLING_STATE pts = {};
        pts.Version     = PROCESS_POWER_THROTTLING_CURRENT_VERSION;
        pts.ControlMask = PROCESS_POWER_THROTTLING_EXECUTION_SPEED;
        pts.StateMask   = 0;
        const BOOL ok_throttle = SetProcessInformation(srv.process, ProcessPowerThrottling, &pts, sizeof(pts));
        log_line(std::string("[aidevgen] engine power throttling off: ") + (ok_throttle ? "yes" : "no"));
    }
#else
    g_server_pid.store(srv.pid);
#endif
    return true;
}

// no port for the chat: the one given with --port is taken, or all of 8080 to 8089 are
static int no_port(bool wait) {
    return g_port > 0 ? stop_with(launcher_exit::port_taken, port_taken_message(g_port), wait) :
                        stop_with(launcher_exit::other, port_busy_message(), wait);
}

// v1.2.6: the short speed check of a first start, when it is due; defined with the benchmark, further down. it asks
// the engine that just became ready, for SELF_MEASURE_LIMIT_S at most, and nothing it meets ends the start. own = its
// replies, whose log lines come later. false = the engine ended (or aidevgen was stopped): there is no chat to open
static bool self_measure(const engine_start & start, child_process & srv, int port, aidevgen_measured::own_replies & own);

// can_try_lower: the caller has a lower setup to try, so a failure of this one before it listens is not the end
static run_result run_server(const engine_start & start, const std::string & bindir, bool can_try_lower) {
    const std::string server = path_join(bindir, server_exe_name());
    if (!file_exists(server)) {
        log_line("[aidevgen] not found: " + server); // the full path only in the log
        return { stop_with(launcher_exit::other, missing_server_message(is_windows())), false };
    }

    const int port = pick_port(port_is_free, g_port);
    if (port < 0) {
        return { no_port(true), false };
    }
    const std::string url = "http://127.0.0.1:" + std::to_string(port);
    json_line(json_starting(start.named.model, port));

    child_process srv;
    if (!start_engine(start, port, bindir, srv)) {
        return { stop_with(launcher_exit::did_not_start, start_failed_message()), false };
    }
    write_port_file(port); // a second copy opens this chat instead of starting another server

    shared_notices notices;
    notices.state.model = start.summary.model; // the 15 s notice names this model's download size
    std::atomic<bool> stop_progress{ false };
    std::thread progress([port, &notices, &stop_progress]() { follow_download_progress(port, notices, stop_progress); });

    bool opened = false;
    std::vector<std::string> errors;
    std::string last_notice;
    auto        last_notice_at = std::chrono::steady_clock::time_point();
    // the engine rounds a chat up to 256 tokens. v1.2.6: a chat that goes on past its memory is full at its own length
    const int       chat_limit = (chat_tokens_limit(start.named) + 255) / 256 * 256;
    chat_fill_watch chats_full;
    bool            memory_stop = false; // the engine said that no memory was left for the chat
    aidevgen_measured::own_replies own;  // v1.2.6: the replies of the short speed check, not of a person or an app
    auto on_line = [&](const std::string & line) {
        log_line(line);
        const bool of_check = own.covers(line);
        memory_stop = memory_stop || is_chat_memory_stop_line(line);
        int       slot = 0;
        bool      cut  = false;
        const int used = chat_tokens_in_line(line, &slot, &cut);
        if (used >= 0 && !of_check) {
            const bool first = chats_full.nearly_full(slot, used, chat_limit); // also remembers that this chat was told
            if (cut) {
                // the reply ended early because the chat has no room left: said now, not at the next message
                last_notice    = chat_full_text(chat_limit);
                last_notice_at = std::chrono::steady_clock::now();
                say_error("chat_full", last_notice); // not the end: the server goes on
            } else if (first) {
                say(chat_nearly_full_text(used, chat_limit));
                json_line(json_chat_nearly_full(used, chat_limit));
            }
        }
        switch (classify_line(line)) {
            case line_class::loading: {
                // the model is cached or downloaded: from here the 15 s notice never prints
                std::string text;
                {
                    std::lock_guard<std::mutex> lk(notices.mutex);
                    text = notices.state.loading_line();
                }
                if (!text.empty()) {
                    say(text);
                }
                break;
            }
            case line_class::listening:
                if (!opened) {
                    opened = true;
                    {
                        std::lock_guard<std::mutex> lk(notices.mutex);
                        notices.state.listening();
                    }
                    stop_progress.store(true);
                    if (!self_measure(start, srv, port, own)) {
                        opened = false; // as an engine that ended before it listened: a lower setup may still do
                        break;
                    }
                    say(g_no_browser ? "The chat is ready at " + url :
                                       std::string("Opening the chat in your browser") + ELLIPSIS + " If it doesn't open, go to " + url);
                    json_line(json_ready(start.named, port));
                    if (!open_browser(url)) {
                        log_line("[aidevgen] could not open the browser");
                    }
                }
                break;
            case line_class::tokens_per_second: {
                const std::string speed = speed_text(line); // empty for tiny replies and inf/nan
                if (!speed.empty() && !of_check) {
                    say(speed);
                    json_line(json_speed(reply_speed(line)));
                }
                break;
            }
            case line_class::progress:
                // never echoed: no raw server line reaches the console. download progress comes from
                // /models/sse (follow_download_progress); a terminal-style bar only exists on a TTY
                break;
            case line_class::error: {
                // never shown raw (technical, may carry paths, and often harmless, e.g. an offline start
                // with a cached model); kept for the exit message, plus one sentence for known conditions
                errors.push_back(line);
                if (errors.size() > (size_t) MAX_KEPT_ERRORS) {
                    errors.erase(errors.begin());
                }
                const std::string notice = runtime_notice(line, chat_limit);
                const auto        now    = std::chrono::steady_clock::now();
                if (!notice.empty() &&
                    (notice != last_notice || now - last_notice_at >= std::chrono::milliseconds(NOTICE_REPEAT_MS))) {
                    say_error("chat_full", notice); // not the end: the server goes on with the other chats
                    last_notice    = notice;
                    last_notice_at = now;
                }
                break;
            }
            case line_class::noise:
                break;
        }
    };

    std::string pending;
    std::string chunk;
    while (read_child(srv, chunk)) {
        feed_lines(pending, chunk, on_line);
    }
    if (!pending.empty()) {
        on_line(pending);
    }

    long long code = 0;
    wait_child(srv, -1, code);
#ifdef _WIN32
    g_server.store(nullptr);
#else
    g_server_pid.store(-1);
#endif
    close_child(srv);
    stop_progress.store(true);
    progress.join();

    remove_port_file();

    char code_str[64];
    snprintf(code_str, sizeof(code_str), "%lld (0x%08llX)", code, (unsigned long long) code & 0xFFFFFFFFull);
    log_line(std::string("[aidevgen] llama-server exited with code ") + code_str);

    if (interrupted()) {
        return { (int) launcher_exit::fine, false };
    }
    // it died before the chat was up, for a reason a lower setup doesn't share (memory, a card error, a crash)
    if (can_try_lower && !opened && should_retry_on_cpu(code, errors)) {
        log_line("[aidevgen] this setup (" + start.summary.backend + ") failed before listening; trying a lower one");
        return { (int) launcher_exit::did_not_start, true };
    }
    // v1.2.5: the chat was up and the PC had no memory left for it to grow: said with what to type next
    const std::string no_memory = opened ? chat_memory_stop_text(code, memory_stop, start.named, !start.force.empty()) : "";
    if (!no_memory.empty()) {
        return { stop_with(launcher_exit::other, no_memory), false };
    }
    // v1.2.6: Linux: ended by the system for lack of memory, so it said nothing itself. the same codes as on Windows:
    // 1 once the chat was up, 5 before. a start whose own lines named a full drive, a download or the port keeps the
    // code and the sentence of that cause
    if ((opened || should_retry_on_cpu(code, errors)) && engine_ended_for_memory(srv.end_signal, interrupted())) {
        return { stop_with(exit_of_engine(code, {}, opened, false), system_memory_stop_text()), false };
    }
    std::string sentence = "The AI engine has stopped.";
    if (code != 0) {
        // the drive of llama-server's model cache, for the "drive is full" sentence (never a path)
        const model_drive drive = locate_model_drive([](const char * name) { return get_env(name); });
        sentence = exit_message(code, errors, g_log_in_app_folder, drive);
    }
    const launcher_exit end = exit_of_engine(code, errors, opened, g_port > 0);
    if (end != launcher_exit::fine) {
        return { stop_with(end, sentence), false };
    }
    say(sentence);
    wait_for_enter();
    return { (int) end, false };
}

//
// --benchmark: a warm-up plus three fixed prompts via the server's own OpenAI-compatible endpoint, to
// put a number on this PC's actual plan (a dev/test tool; not part of the normal consumer launch)
//

static const int BENCHMARK_REQUEST_TIMEOUT_MS = 180000; // per request (brief), warm-up included
static const int BENCHMARK_RECV_SLICE_MS      = 2000;   // one recv()/SO_RCVTIMEO slice while it waits

// one POST /v1/chat/completions; true and the reply's tokens/second (from the response's
// "timings.predicted_per_second") on a 200 response that carries one; false (speed_out untouched) on
// any connection failure, non-200 status, or the 180 s deadline
static bool benchmark_one_request(int port, const std::string & prompt, int max_tokens, double & speed_out,
                                  aidevgen_measured::reply_timings * numbers = nullptr) {
    const std::string body = "{\"messages\":[{\"role\":\"user\",\"content\":" + json_string(prompt) +
                              "}],\"max_tokens\":" + std::to_string(max_tokens) +
                              ",\"temperature\":0,\"stream\":false}";
    const std::string request = "POST /v1/chat/completions HTTP/1.1\r\n"
                                 "Host: 127.0.0.1:" + std::to_string(port) + "\r\n"
                                 "Content-Type: application/json\r\n"
                                 "Content-Length: " + std::to_string(body.size()) + "\r\n"
                                 "Connection: close\r\n\r\n" + body;

    socket_t s = tcp_connect(port, 5000);
    if (s == BAD_SOCKET) {
        return false;
    }
#ifdef _WIN32
    DWORD rcv_timeout = BENCHMARK_RECV_SLICE_MS;
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char *>(&rcv_timeout), sizeof(rcv_timeout));
    const bool sent = send(s, request.data(), (int) request.size(), 0) == (int) request.size();
#else
    timeval rcv_timeout = { BENCHMARK_RECV_SLICE_MS / 1000, (BENCHMARK_RECV_SLICE_MS % 1000) * 1000 };
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &rcv_timeout, sizeof(rcv_timeout));
    const bool sent = send(s, request.data(), request.size(), MSG_NOSIGNAL) == (ssize_t) request.size();
#endif
    if (!sent) {
        close_socket(s);
        return false;
    }

    std::string response;
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(BENCHMARK_REQUEST_TIMEOUT_MS);
    for (;;) {
        char buf[8192];
        const int n = (int) recv(s, buf, sizeof(buf), 0);
        if (n > 0) {
            response.append(buf, (size_t) n);
            continue;
        }
        if (n == 0) {
            break; // the server closed the connection ("Connection: close"): the response is complete
        }
#ifdef _WIN32
        const bool timed_out_slice = WSAGetLastError() == WSAETIMEDOUT;
#else
        const bool timed_out_slice = errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR;
#endif
        if (!timed_out_slice || std::chrono::steady_clock::now() >= deadline) {
            break;
        }
    }
    close_socket(s);

    const size_t head_end = response.find("\r\n\r\n");
    if (head_end == std::string::npos || parse_http_status(response.substr(0, head_end)) != 200) {
        return false;
    }
    if (numbers != nullptr) {
        aidevgen_measured::read_timings(response, *numbers);
    }
    return parse_predicted_per_second(response.substr(head_end + 4), speed_out);
}

//
// v1.2.6: the engine measures long chats (the stages of --benchmark) and itself at a first start
//

static const int ASK_CONNECT_MS = 1000; // it just answered on this port
static const int ASK_SEND_MS    = 5000; // no progress for so long while a long text is sent: the engine hangs
static const int ASK_SLICE_MS   = 200;  // how often a wait looks at the clock and at the keys
static const int ENGINE_END_MS  = 2000; // a connection that broke: so long may the engine take to be gone (estimate)

// waits up to timeout_ms for something to read: > 0 yes, 0 not yet, < 0 the socket is broken
static int wait_readable(socket_t s, int timeout_ms) {
#ifdef _WIN32
    fd_set rd;
    FD_ZERO(&rd);
    FD_SET(s, &rd);
    timeval tv = { timeout_ms / 1000, (timeout_ms % 1000) * 1000 };
    return select(0, &rd, nullptr, nullptr, &tv);
#else
    pollfd    pfd = { s, POLLIN, 0 };
    const int r   = poll(&pfd, 1, timeout_ms);
    return r < 0 && errno == EINTR ? 0 : r;
#endif
}

// one request (launcher-measured.h, chat_request), with all of the response that came. false = cut off here, because
// the time was up or `stop` said so; true = the engine ended it, or there was no connection
static bool ask_engine(int port, const std::string & body, std::chrono::steady_clock::time_point until,
                       const std::function<bool()> & stop, std::string & response) {
    response.clear();
    const std::string request = "POST /v1/chat/completions HTTP/1.1\r\n"
                                 "Host: 127.0.0.1:" + std::to_string(port) + "\r\n"
                                 "Content-Type: application/json\r\n"
                                 "Content-Length: " + std::to_string(body.size()) + "\r\n"
                                 "Connection: close\r\n\r\n" + body;
    socket_t s = tcp_connect(port, ASK_CONNECT_MS);
    if (s == BAD_SOCKET) {
        return true;
    }
#ifdef _WIN32
    DWORD     send_timeout = ASK_SEND_MS;
    const int flags        = 0;
    setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char *>(&send_timeout), sizeof(send_timeout));
#else
    timeval   send_timeout = { ASK_SEND_MS / 1000, (ASK_SEND_MS % 1000) * 1000 };
    const int flags        = MSG_NOSIGNAL;
    setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, &send_timeout, sizeof(send_timeout));
#endif
    for (size_t at = 0; at < request.size();) {
        const int n = (int) send(s, request.data() + at, (int) (request.size() - at), flags);
        if (n <= 0) {
            close_socket(s);
            return true;
        }
        at += (size_t) n;
    }
    bool cut = false;
    for (;;) {
        cut = stop() || std::chrono::steady_clock::now() >= until;
        if (cut) {
            break;
        }
        const int ready = wait_readable(s, ASK_SLICE_MS);
        if (ready == 0) {
            continue;
        }
        char      buf[8192];
        const int n = ready < 0 ? 0 : (int) recv(s, buf, sizeof(buf), 0);
        if (n <= 0) {
            break; // the reply is complete ("Connection: close"), or the engine is gone
        }
        response.append(buf, (size_t) n);
    }
    close_socket(s);
    return !cut;
}

// the two replies that say what a guessed word costs (V126_PRICE_MEASURE), for the log
static void log_price(const aidev_plan::measured_speed & m) {
    char text[200];
    snprintf(text, sizeof(text), "[aidevgen] guessing: %.2f ms for a token without it, %.2f ms for a step with it, %.2f words tried and %.2f kept per step",
             m.no_guess_ms_token, m.guess_ms_step, m.guess_tried_step, m.guess_kept_step);
    log_line(text);
}

// --benchmark, after its questions: the first one again without guesses (with = its reply with them). nothing is shown
// and nothing fails; all 0 = there are no numbers
static aidevgen_measured::reply_timings ask_without_guesses(const engine_start & start, int port, const aidevgen_measured::reply_timings & with) {
    using namespace aidevgen_measured;
    reply_timings     without;
    std::string       response;
    const std::string body = no_guess_question(price_switch(), start.named, with, SELF_MEASURE_REPLY_S);
    if (body.empty()) {
        return without;
    }
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(SELF_MEASURE_REPLY_S);
    if (!ask_engine(port, body, until, interrupted, response) && !interrupted()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(SELF_MEASURE_SETTLE_MS)); // cut off by the time limit
    }
    read_timings(response, without);
    return without;
}

// --benchmark, after its questions: a chat that gets longer in stages (chat_fill). puts what it found into the row for
// the record. nothing is shown and nothing fails: without a number the plan keeps its own term for long chats
static void measure_long_chat(const engine_start & start, int port, aidev_plan::measured_speed & row) {
    const int                    kept = start.named.chat_memory > 0 ? start.named.chat_memory : start.named.context;
    aidevgen_measured::chat_fill fill(kept);
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(aidevgen_measured::FILL_LIMIT_S);
    for (;;) {
        const double      left = std::chrono::duration<double>(until - std::chrono::steady_clock::now()).count();
        const std::string body = fill.next(left);
        if (body.empty()) {
            break;
        }
        std::string                      response;
        aidevgen_measured::reply_timings t;
        const bool ended = ask_engine(port, body, until, interrupted, response);
        if (!ended || !aidevgen_measured::read_timings(response, t) || !fill.take(t)) {
            log_line("[aidevgen] benchmark: a stage of the long chat gave no number");
            break;
        }
        char text[160];
        snprintf(text, sizeof(text), "[aidevgen] benchmark: %.0f tokens in the chat: %.0f read in %.0f ms, one step takes %.2f ms",
                 t.cached + t.read, t.read, t.read_ms, aidevgen_measured::reply_step_ms(t));
        log_line(text);
    }
    fill.add_to(row);
}

// true once the engine has ended by itself; run_server still gets its exit code
static bool engine_ended(child_process & srv, int timeout_ms) {
#ifdef _WIN32
    return WaitForSingleObject(srv.process, (DWORD) timeout_ms) == WAIT_OBJECT_0;
#else
    const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    for (;;) {
        siginfo_t info = {};
        if (waitid(P_PID, (id_t) srv.pid, &info, WEXITED | WNOHANG | WNOWAIT) == 0 && info.si_pid == srv.pid) {
            return true;
        }
        if (std::chrono::steady_clock::now() >= until) {
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
#endif
}

// false when aidevgen runs in the background of a terminal ("aidevgen ... &" on Linux and Mac): the keys then belong to
// another program, and only asking for them would stop aidevgen and the engine (SIGTTIN, SIGTTOU)
static bool keys_are_ours() {
#ifdef _WIN32
    return true;
#else
    return tcgetpgrp(STDIN_FILENO) == getpgrp();
#endif
}

// keys typed before this moment do not count (Enter on the screen, or while the model loaded)
static void drop_typed_keys() {
#ifdef _WIN32
    FlushConsoleInputBuffer(GetStdHandle(STD_INPUT_HANDLE));
#else
    tcflush(STDIN_FILENO, TCIFLUSH);
#endif
}

// true when Enter was pressed since the last look; never waits. only for a stdin that is a console
static bool enter_pressed() {
#ifdef _WIN32
    HANDLE       in   = GetStdHandle(STD_INPUT_HANDLE);
    DWORD        left = 0;
    DWORD        got  = 0;
    INPUT_RECORD event;
    while (GetNumberOfConsoleInputEvents(in, &left) && left > 0 && ReadConsoleInputW(in, &event, 1, &got) && got == 1) {
        if (event.EventType == KEY_EVENT && event.Event.KeyEvent.bKeyDown && event.Event.KeyEvent.wVirtualKeyCode == VK_RETURN) {
            return true;
        }
    }
    return false;
#elif defined(__APPLE__)
    // select(), not poll(): on macOS poll() does not work for every terminal
    fd_set keys;
    FD_ZERO(&keys);
    FD_SET(STDIN_FILENO, &keys);
    timeval no_wait = {};
    char    buf[256];
    return keys_are_ours() && select(STDIN_FILENO + 1, &keys, nullptr, nullptr, &no_wait) > 0 && read(STDIN_FILENO, buf, sizeof(buf)) > 0; // a line
#else
    pollfd pfd = { STDIN_FILENO, POLLIN, 0 };
    char   buf[256];
    return keys_are_ours() && poll(&pfd, 1, 0) > 0 && (pfd.revents & POLLIN) != 0 && read(STDIN_FILENO, buf, sizeof(buf)) > 0; // a line
#endif
}

static bool self_measure(const engine_start & start, child_process & srv, int port, aidevgen_measured::own_replies & own) {
    using namespace aidevgen_measured;
    using clock = std::chrono::steady_clock;
    if (!self_measure_switch() ||
        !self_measure_due(self_measure_switch(), g_json, g_self_measure, start.named,
                          read_record(read_whole_file(measured_path()), g_pc_print))) {
        return true;
    }
    const bool can_skip = !g_json && stdin_is_console() && keys_are_ours();
    if (can_skip) {
        drop_typed_keys();
    }
    say(self_measure_text(can_skip));

    const auto until   = clock::now() + std::chrono::seconds(SELF_MEASURE_LIMIT_S) - std::chrono::milliseconds(SELF_MEASURE_SETTLE_MS);
    bool       skipped = false;
    bool       ended   = true; // the last reply ended by itself, or the connection broke
    const auto stop    = [&]() {
        skipped = skipped || (can_skip && enter_pressed());
        return skipped || interrupted();
    };
    // false = no numbers came
    const auto ask = [&](const std::string & body, clock::time_point limit, reply_timings & t) {
        std::string response;
        ended = ask_engine(port, body, limit, stop, response);
        if (parse_http_status(response) == 200) {
            own.began();
        }
        return read_timings(response, t);
    };
    reply_timings first;
    reply_timings counted;
    double        speed = 0;
    if (ask(self_measure_warm_up(), until, first) && ended && !stop()) {
        const double warm = reply_tok_s(first); // 0 = a very short hello: then the plan's estimate has to do
        const auto   box  = std::min(until, clock::now() + std::chrono::seconds(SELF_MEASURE_REPLY_S));
        if (ask(self_measure_question(warm > 0 ? warm : start.named.est_tok_s), box, counted)) {
            speed = reply_tok_s(counted);
        }
    }
    const bool whole  = ended;   // how the reply that counts ended. what comes now does not change its speed
    const bool no_use = skipped;
    reply_timings alone;         // V126_PRICE_MEASURE: the same question without guesses, when there is time left for it
    bool          silent = false; // it was asked and gave no numbers, and not because the time was up
    if (price_switch() && speed > 0 && ended && !stop()) {
        const double      left = std::chrono::duration<double>(until - clock::now()).count();
        const std::string body = no_guess_question(price_switch(), start.named, counted, left);
        if (!body.empty()) {
            silent = !ask(body, std::min(until, clock::now() + std::chrono::seconds(SELF_MEASURE_REPLY_S)), alone) && ended;
        }
    }
    if (interrupted()) {
        return false;
    }
    if (no_use) {
        speed = 0;
    }
    aidev_plan::measured_speed row = self_measure_row(start.named, speed);
    if (add_price(counted, alone, row)) {
        log_price(row);
    }
    keep_measured(row); // also without a speed, so that the next start does not try again
    char text[160];
    snprintf(text, sizeof(text), "[aidevgen] speed check: %.2f tokens per second, one step takes %.2f ms, estimate %.2f%s",
             row.tok_s, reply_step_ms(counted), row.est_tok_s, no_use ? ", skipped" : whole ? "" : ", cut off by the time limit");
    log_line(text);
    if ((row.tok_s <= 0 || silent) && ended && engine_ended(srv, ENGINE_END_MS)) {
        log_line("[aidevgen] speed check: the engine ended");
        return false;
    }
    if (!ended) {
        std::this_thread::sleep_for(std::chrono::milliseconds(SELF_MEASURE_SETTLE_MS));
    }
    say(self_measure_end_text(row.tok_s > 0 ? self_measure_end::measured :
                              skipped ? self_measure_end::skipped : self_measure_end::no_result, row.tok_s));
    return true;
}

// runs the plan's own llama-server, same as run_server() but unattended: no browser, no "press Enter"
// wait, and it stops the server itself once the benchmark is done
static int run_benchmark(const engine_start & start, const hw_info & hw, const std::string & bindir) {
    const std::string server = path_join(bindir, server_exe_name());
    if (!file_exists(server)) {
        log_line("[aidevgen] not found: " + server); // the full path only in the log
        return stop_with(launcher_exit::other, missing_server_message(is_windows()), false);
    }
    const int port = pick_port(port_is_free, g_port);
    if (port < 0) {
        return no_port(false);
    }
    json_line(json_starting(start.named.model, port));

    // the same start as the chat run, power-throttling opt-out included
    child_process srv;
    if (!start_engine(start, port, bindir, srv)) {
        return stop_with(launcher_exit::did_not_start, start_failed_message(), false);
    }

    // a model that is not on the drive yet is downloaded here: the same progress and notices as a normal start
    shared_notices notices;
    notices.state.model = start.summary.model;
    std::atomic<bool> stop_progress{ false };
    std::atomic<bool> listening{ false };
    std::atomic<bool> child_done{ false };
    std::vector<std::string> errors; // why it did not start; the reader's until it is joined
    int replies_over = 0; // v1.2.6: the reader's. the warm-up and the three questions; the stages after them are not shown
    std::thread       reader([&]() {
        std::string pending;
        std::string chunk;
        auto        on_line = [&](const std::string & line) {
            log_line(line);
            replies_over += chat_tokens_in_line(line) >= 0 ? 1 : 0;
            const line_class kind = classify_line(line);
            if (kind == line_class::loading) {
                std::string text;
                {
                    std::lock_guard<std::mutex> lk(notices.mutex);
                    text = notices.state.loading_line();
                }
                if (!text.empty()) {
                    say(text);
                }
            } else if (kind == line_class::listening) {
                {
                    std::lock_guard<std::mutex> lk(notices.mutex);
                    notices.state.listening();
                }
                stop_progress.store(true);
                if (!listening.load()) {
                    json_line(json_ready(start.named, port));
                }
                listening.store(true);
            } else if (kind == line_class::tokens_per_second && reply_speed(line) > 0 && replies_over < 4) {
                json_line(json_speed(reply_speed(line)));
            } else if (kind == line_class::error && !listening.load()) {
                errors.push_back(line);
                if (errors.size() > (size_t) MAX_KEPT_ERRORS) {
                    errors.erase(errors.begin());
                }
            }
        };
        while (read_child(srv, chunk)) {
            feed_lines(pending, chunk, on_line);
        }
        if (!pending.empty()) {
            on_line(pending);
        }
        child_done.store(true);
    });

    say(std::string("Starting the AI engine for the benchmark") + ELLIPSIS);
    std::thread progress([port, &notices, &stop_progress]() { follow_download_progress(port, notices, stop_progress); });
    while (!listening.load() && !child_done.load() && !interrupted()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }
    stop_progress.store(true);
    progress.join();

    std::vector<double> tok_s;
    aidev_plan::measured_speed long_chat; // v1.2.6: only its reading speed and its stages are filled
    aidevgen_measured::reply_timings with, without; // V126_PRICE_MEASURE: the first question, and again without guesses
    if (listening.load()) {
        say(std::string("Running the benchmark") + ELLIPSIS);
        double warm_speed = 0;
        const bool warm = benchmark_one_request(port, "Say hello.", 16, warm_speed);
        if (!warm) {
            log_line("[aidevgen] benchmark warm-up request failed or timed out");
        }
        static const char * prompts[] = {
            "Explain how a refrigerator keeps food cold.",
            "Write a Python function that checks whether a number is prime, with a short explanation.",
            "Summarize the main causes of the French Revolution in one paragraph.",
        };
        for (const char * prompt : prompts) {
            double speed = -1;
            if (!benchmark_one_request(port, prompt, 300, speed, tok_s.empty() ? &with : nullptr)) {
                speed = -1;
                log_line(std::string("[aidevgen] benchmark request failed or timed out: ") + prompt);
            }
            tok_s.push_back(speed);
        }
        aidev_plan::measured_speed counts;
        if (aidevgen_measured::price_switch() && warm && !interrupted() &&
            aidevgen_measured::benchmark_row(start.named, tok_s, !start.force.empty(), counts)) {
            without = ask_without_guesses(start, port, with);
        }
        if (aidevgen_measured::long_chat_switch() && warm && !interrupted() &&
            aidevgen_measured::benchmark_row(start.named, tok_s, !start.force.empty(), counts)) {
            measure_long_chat(start, port, long_chat);
        }
    } else {
        log_line("[aidevgen] benchmark: llama-server never reached listening; every run marked failed");
        tok_s.assign(3, -1.0);
    }

    // v1.2.6: Linux: a signal 9 is the system's only when the engine was gone before the stop here
    const bool gone = V126_SYSTEM_MEMORY_STOP && engine_ended(srv, child_done.load() ? ENGINE_END_MS : 0);
    kill_child(srv);
    reader.join();

    long long code = 0;
    wait_child(srv, -1, code);
#ifdef _WIN32
    g_server.store(nullptr);
#else
    g_server_pid.store(-1);
#endif
    close_child(srv);
    remove_port_file();
    if (interrupted()) {
        return (int) launcher_exit::fine; // stopped by hand: there is nothing to report
    }
    // v1.2.6: as in run_server(): not when the engine's own lines named a full drive, a download or the port
    const bool no_memory = (listening.load() || should_retry_on_cpu(code, errors)) && engine_ended_for_memory(srv.end_signal, !gone);

    // The same RAM-speed summary the normal start logs
    // (handle_memory_hint() above); benchmark_report_text() prints "unknown" if this ever comes back ""
    const memory_info  bench_mem = parse_smbios_memory(read_raw_smbios());
    const std::string  report    = benchmark_report_text(hw, start.summary, tok_s, memory_summary(bench_mem), start.command);
    const size_t      sep    = g_log_path.find_last_of("\\/");
    const std::string log_dir = sep == std::string::npos ? std::string(".") : g_log_path.substr(0, sep);
    const std::string report_path = path_join(log_dir, "aidevgen-benchmark.txt");
    FILE *            f     = open_for_write(report_path);
    bool              wrote = false;
    if (f != nullptr) {
        wrote = fwrite(report.data(), 1, report.size(), f) == report.size();
        fclose(f);
    }
    const double      median = benchmark_median(tok_s);
    const std::string result = benchmark_speed_text(tok_s, start.named.chats);
    launcher_exit     end    = launcher_exit::fine;
    if (median < 0) {
        // `code` is the server's own only when it ended by itself, so before it listened
        end = listening.load() ? launcher_exit::other : exit_of_engine(code, errors, false, g_port > 0);
        say_error(error_code_name(end), no_memory ? system_memory_stop_text() : result);
    } else {
        say(result);
        if (no_memory) {
            say(system_memory_stop_text()); // after some answers, or in the long chat: the codes stay as they are
        }
        aidev_plan::setup measured = start.named;
        measured.to_download = 0; // it just ran, so it is on the drive now
        json_line(json_benchmark(median, start.force.empty() ? json_setup(measured) : json_force_setup(measured, start.force)));
        aidev_plan::measured_speed speed; // v1.2.5: the next plan shows what this PC measured
        if (aidevgen_measured::benchmark_row(start.named, tok_s, !start.force.empty(), speed)) {
            speed.read_tok_s   = long_chat.read_tok_s;
            speed.chat_step_ms = long_chat.chat_step_ms;
            if (aidevgen_measured::add_price(with, without, speed)) {
                log_price(speed);
            }
            keep_measured(speed);
        }
    }
    if (wrote) {
        // the full path only in the log: it can contain the user's name
        log_line("[aidevgen] benchmark report: " + report_path);
        say(std::string("The speed report is in aidevgen-benchmark.txt in ") +
            (g_log_in_app_folder ? "the aidevgen folder." : "your temp folder."));
    } else {
        log_line("[aidevgen] could not write the benchmark report: " + report_path);
        end = end == launcher_exit::fine ? launcher_exit::other : end;
        say_error(error_code_name(launcher_exit::other), "Could not write the benchmark report.");
    }
    if (median >= 0 && std::any_of(tok_s.begin(), tok_s.end(), [](double v) { return v < 0; })) {
        end = launcher_exit::other;
        say_error(error_code_name(end), "Some of the test questions got no answer, so this speed is less certain.");
    }
    return (int) end;
}

// tells an app that the model is downloaded first; people read it in the texts of the start. bytes_left as
// setup::to_download: 0 = it is there, -1 = not known
static void say_download(const std::string & model, int64_t bytes_left) {
    if (bytes_left > 0) {
        json_line(json_download(model, bytes_left));
    }
}

// the old way, kept as it was: one fixed setup, no plan, no questions, no other setup when it fails
static int run_forced(const cli_request & req, const aidev_plan::pc_facts & facts, const hw_info & hw,
                      const std::string & bindir) {
    // a fixed setup picks its card from the list: without the CUDA cards that the card check marked as unusable
    hw_info can  = hw;
    can.gpus     = usable_gpus(hw.gpus, facts.cards);
    launch_plan plan = force_plan(req.force, can);
    plan.exact_mode  = req.exact;
    if (!req.threads.empty()) {
        std::string error; // parse_cli() already checked the value; this can't fail
        apply_threads_override(plan, req.threads, error);
    }
    resolve_mtp_override(plan, bindir);
    // the one summary line; loading takes a while even when the model is already downloaded
    say(summary_line(can, plan) + (plan.model != model_kind::none ? std::string(". Starting, please wait") + ELLIPSIS : std::string()));
    if (plan.model != model_kind::none && !plan.exact_mode && plan.backend != "CUDA") {
        say("Fast mode (balanced): small quality cost. For identical output use --exact.");
    }
    log_plan("plan", plan);
    if (plan.model == model_kind::none) {
        return stop_with(launcher_exit::other, plan.reason);
    }
    const engine_start start = start_of_plan(plan, req.force, bindir);
    say_download(start.named.model, aidev_plan::download_left(facts, *model_row_of(plan.model)));
    if (req.benchmark) {
        // unattended: no browser, no "press Enter" wait
        return run_benchmark(start, hw, bindir);
    }
    return run_server(start, bindir, false).exit_status;
}

// prints a text of launcher-ui.cpp: one or more lines, "" = nothing to say
static void say_text(std::string text) {
    while (!text.empty() && text.back() == '\n') {
        text.pop_back();
    }
    if (!text.empty()) {
        say(text);
    }
}

static void log_setup(const char * what, const aidev_plan::setup & s) {
    log_line(std::string("[aidevgen] ") + what + ": " + setup_command(s) + "; " + s.reason);
}

// says what is about to start, or to be tested (test); false when it can't (no room on the drive for the file)
static bool announce_setup(const aidev_plan::setup & s, bool test, const std::string & missing) {
    say_text(s.ans == aidev_plan::answer::cannot_run || test ? setup_title(s) : start_text(s));
    const std::string answer = answer_text(s);
    if (s.ans == aidev_plan::answer::cannot_run) {
        say_text(answer);
        json_line(json_error(error_code_name(launcher_exit::cannot_run), answer));
        log_setup("setup", s);
        return false;
    }
    // v1.2.7: an untested card type, or a --library without a card: said before the engine starts
    const std::string card = card_start_text(s, !test, missing);
    // at full speed there is no answer to print, but a place other than the one that was asked for is never silent
    // (v1.2.7: unless the line about the card says it)
    const bool said = !card.empty() && (s.shared_card || s.where == aidev_plan::place::cpu);
    say_text(answer.empty() && s.changed_where && !said ? changed_place_text(s) : answer);
    say_text(card);
    if (s.chat_over_ram) {
        say_text(chat_over_ram_text(s.where != aidev_plan::place::cpu));
    }
    if (!test) {
        say_text(chat_store_small_text(s)); // v1.2.6: "" when a full chat has room on the drive
    }
    log_setup("setup", s);
    const aidev_plan::profile_row & p = *aidev_plan::find_profile(s.profile);
    if (p.warn > 0) {
        say_text(profile_note_text(p));
    }
    say_text(chat_bits_note_text(s)); // v1.2.5: "" unless --chat-bits means something else here
    if (test) {
        say_text(download_first_text(s));
    } else {
        say_text(low_page_file_text(s)); // v1.2.5: a warning on the screen, never a refusal; "" = nothing to say
    }
    return true;
}

// v1.2.6: a speed test keeps no chats: its questions are not the person's
static aidev_plan::setup without_chat_store(aidev_plan::setup s) {
    set_chat_store(s, "", 0);
    return s;
}

static const int MAX_STEPS_DOWN = 3; // more tries only make a start that fails take longer (design 4.5)

// starts the chosen setup; when it does not come up, the next lower steps of the ladder
static int run_setup(aidev_plan::setup s, const aidev_plan::pc_facts & facts, int hand_threads, const hw_info & hw,
                     const std::string & bindir) {
    const aidev_plan::model_row &   row     = *aidev_plan::find_model(s.model);
    const aidev_plan::profile_row & profile = *aidev_plan::find_profile(s.profile);
    // loading takes a while even when the model is already downloaded
    say(std::string("Starting, please wait") + ELLIPSIS);

    std::vector<aidev_plan::setup> lower = aidev_plan::step_down(facts, row, profile, s);
    if (lower.size() > (size_t) MAX_STEPS_DOWN) {
        lower.resize(MAX_STEPS_DOWN);
    }
    make_chat_store(s);
    for (size_t next = 0;; ++next) {
        const engine_start start = start_of_setup(s, bindir);
        // "Found: <card>, <RAM>, <cores> -> <model> on <backend>": the release tests look for this line
        log_line("[aidevgen] " + summary_line(hw, start.summary));
        const run_result result = run_server(start, bindir, next < lower.size());
        if (!result.try_lower) {
            return result.exit_status;
        }
        aidev_plan::setup step = lower[next];
        aidev_plan::apply_rules(step, facts, row, profile, hand_threads);
        set_chat_store(step, s.chat_store_dir, s.chat_store_limit_mb); // the same model, so the same folder
        say_text(step_down_text(s, step));
        log_setup("lower setup", step);
        if (g_json) {
            // step_down() gives no speed, and the start that failed may have downloaded the model
            aidev_plan::pc_facts now = facts;
            look_at_downloads(now);
            aidev_plan::setup shown = step;
            shown.to_download = aidev_plan::download_left(now, row);
            shown.est_tok_s   = aidev_plan::estimate_tok_s(shown, facts, row, profile);
            // v1.2.5: the two other speeds of a setup, as the plan gives them
            shown.est_tok_s_full_chat = aidev_plan::estimate_tok_s_full_chat(shown, facts, row, profile);
            shown.est_read_tok_s      = aidev_plan::estimate_read_tok_s(shown, facts, row, profile);
            json_line(json_retry(shown));
        }
        s = step;
    }
}

// v1.2.7: the start screen says Mac on a Mac
#ifdef __APPLE__
static constexpr bool ON_A_MAC = true;
#else
static constexpr bool ON_A_MAC = false;
#endif

// the plan's way: every setup this PC can run, the recommended one unless the user picks another
static int run_planned(const cli_request & req, aidev_plan::pc_facts facts, hw_info & hw, const std::string & server,
                       const std::string & bindir) {
    aidev_plan::user_choice choice = req.choice;
    aidev_plan::plan_result plan   = aidev_plan::make_plan(facts, choice);
    add_chat_store(plan.setups, choice);
    std::string missing = library_missing_text(choice, facts, plan); // v1.2.7: "" without --library

    // shows_screen(): a model named on the command line starts directly, and so does a start without a console
    // and a start by an app
    const bool ask = !g_json && shows_screen(req, stdin_is_console());
    if (!ask && (plan.setups.empty() || !req.dothemath)) {
        say_text(facts_text(facts)); // the screen and the list begin with these lines themselves
    }
    if (!ask && !plan.setups.empty() && req.dothemath) {
        say_text(math_text(facts, plan, false, req.details, missing));
        json_line(json_choices(facts, plan, table_order(plan)), true); // the one answer of `--dothemath --json`: no "stopped" after it
        return (int) launcher_exit::fine;
    }

    int         index = -1;
    bool        math  = req.dothemath;
    // the letter of the list (models, places, profiles, chat lengths) that is open, or the keys under a speed test; "" = none
    std::string pending;
    while (ask) {
        if (pending.empty()) { // under an open list only the next line is wanted
            plan = aidev_plan::make_plan(facts, choice);
            add_chat_store(plan.setups, choice);
            missing = library_missing_text(choice, facts, plan);
            say_text(math ? math_text(facts, plan, true, req.details, missing) : screen_text(facts, plan, missing, ON_A_MAC));
        }
        std::string line;
        if (!std::getline(std::cin, line)) {
            if (interrupted()) {
                return (int) launcher_exit::fine; // Ctrl+C at the question must never start anything
            }
            if (!starts_at_end_of_input(math, pending)) {
                return (int) launcher_exit::fine; // stdin closed under the table, a list or a test result: nothing starts
            }
            break; // stdin closed on the screen: the recommendation, the same as a plain Enter
        }
        screen_reply reply = screen_input(line, pending, math, facts, plan, choice);
        if (reply.pending == "W" && facts.card_probe == aidev_plan::probe_state::not_run) {
            // started with --where cpu, so the cards were never looked at; the list of places needs to know them
            say(checking_text());
            hw    = hw_info();
            facts = detect_pc_facts(hw, server, bindir, false);
            reply = screen_input(line, pending, math, facts, plan, choice);
        }
        choice  = reply.choice;
        math    = reply.math;
        pending = reply.pending;
        say_text(reply.text);
        if (reply.action == screen_action::quit) {
            return (int) launcher_exit::fine;
        }
        const bool index_ok = reply.index >= 0 && reply.index < (int) plan.setups.size();
        if (reply.action == screen_action::start && index_ok) {
            index = reply.index;
            break;
        }
        if (reply.action == screen_action::test && index_ok) {
            const aidev_plan::setup & tested = plan.setups[(size_t) reply.index];
            const bool shown = announce_setup(tested, true, missing);
            if (shown) {
                run_benchmark(start_of_setup(without_chat_store(tested), bindir), hw, bindir);
                // the test may have downloaded the model: what S says next must not still announce the download
                look_at_downloads(facts);
                load_measured(hw, facts); // v1.2.5: the next table shows what this test measured
                for (auto & s : plan.setups) {
                    s.to_download = aidev_plan::download_left(facts, *aidev_plan::find_model(s.model));
                }
            }
            if (interrupted()) {
                return (int) launcher_exit::fine;
            }
            g_end_code.store((int) launcher_exit::fine); // a test that failed is not the end of this run
            if (shown) {
                // the measured speed stays in sight: one line of keys under it, not the whole table again
                pending = after_test_pending(reply.index);
                say(after_test_keys());
            }
        }
    }

    if (index < 0) {
        index = plan.recommended;
    }
    if (index < 0 || index >= (int) plan.setups.size()) {
        // the plan always has a setup for names that exist, and parse_cli() checked the names; only a safety net
        return stop_with(launcher_exit::other,
                         "aidevgen found nothing it can start with these options. Run aidevgen --help to see all options.");
    }
    const aidev_plan::setup & chosen = plan.setups[(size_t) index];
    json_line(json_plan(facts, chosen));
    if (!announce_setup(chosen, req.benchmark, missing)) {
        g_end_code.store((int) launcher_exit::cannot_run);
        wait_for_enter();
        return (int) launcher_exit::cannot_run;
    }
    say_download(chosen.model, chosen.to_download);
    if (req.benchmark) {
        // unattended: no browser, and no lower setup when it fails, so the report is about the setup it names
        return run_benchmark(start_of_setup(without_chat_store(chosen), bindir), hw, bindir);
    }
    return run_setup(chosen, facts, choice.threads, hw, bindir);
}

// `--help`, or the page for one option
static int show_help(const cli_request & req) {
    if (req.help_topic.empty()) {
        console_write(help_text_v2());
        return (int) launcher_exit::fine;
    }
    const std::string page = help_topic_text(req.help_topic);
    if (page.empty()) {
        console_write(no_help_page_text(closest_help_topic(req.help_topic)));
        return (int) launcher_exit::bad_option;
    }
    console_write(page.back() == '\n' ? page : page + "\n");
    return (int) launcher_exit::fine;
}

// everything between the options and the exit code (args: as given)
static int run(const cli_request & req, const std::vector<std::string> & args) {
    std::string self_exe;
    std::string bindir;
    if (!locate_self(self_exe, bindir)) {
        fprintf(stderr, "aidevgen: cannot find its own folder\n");
        json_line(json_error(error_code_name(launcher_exit::other), "aidevgen cannot find its own folder."));
        return (int) launcher_exit::other;
    }

#ifndef _WIN32
#if !defined(__APPLE__)
    // double-clicked in a file manager: no terminal to show anything in, so open one. an app that starts aidevgen
    // has no terminal either, but it wants no window
    if (!req.help && !g_json && !g_no_browser &&
        should_relaunch_in_terminal(isatty(STDIN_FILENO) != 0, isatty(STDOUT_FILENO) != 0,
                                    [](const char * name) { return get_env(name); })) {
        return relaunch_in_terminal(self_exe, args, bindir);
    }
#endif
#endif

    setup_console();
    if (req.help) {
        return show_help(req);
    }
    // explain and wait, so a window opened by dropping a file on aidevgen doesn't flash shut
    if (req.bad) {
        return stop_with(launcher_exit::bad_option, req.message);
    }

#ifdef _WIN32
    // no "missing DLL" or crash dialogs, for this process or its children: they report through exit codes
    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX);
    WSADATA wsa;
    WSAStartup(MAKEWORD(2, 2), &wsa);
    CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE); // for ShellExecuteW
#endif

    // before the log is opened: a second copy must not truncate the first one's log
    if (!acquire_single_instance()) {
        return second_copy();
    }

    install_stop_handlers();
#ifdef _WIN32
    console_input_restorer restore_input_on_return;
    disable_quick_edit();
#endif
    set_console_title();
    open_log(bindir);
    log_line("[aidevgen] folder: " + bindir);
    {
        std::string options_text;
        for (const auto & a : args) {
            options_text += (options_text.empty() ? "" : " ") + a;
        }
        log_line("[aidevgen] options: " + (options_text.empty() ? std::string("(none)") : options_text));
    }

    const std::string server = path_join(bindir, server_exe_name());
    const std::string server_impl = path_join(bindir, server_impl_lib_name());
    log_line("[aidevgen] build: " + self_exe + " sha256 " + file_sha256(self_exe));
    log_line("[aidevgen] build: " + server + " sha256 " + (file_exists(server) ? file_sha256(server) : "(missing)"));
    log_line("[aidevgen] build: " + server_impl + " sha256 " +
             (file_exists(server_impl) ? file_sha256(server_impl) : "(missing)"));

    // llama-server isn't next to aidevgen: most often started from inside Explorer's zip view, which
    // extracts only the exe to a temp folder
    if (!file_exists(server)) {
        log_line("[aidevgen] not found: " + server); // the full path only in the log
        return stop_with(launcher_exit::other, missing_server_message(is_windows()));
    }
    // said before the hardware check, which can take a while. --dothemath may never start anything
    if (g_port > 0 && !req.dothemath && !port_is_free(g_port)) {
        return no_port(true);
    }

    // a start on the processor needs no card check; skipping it also keeps GPU-less test machines quick
    const bool forced     = !req.force.empty();
    const bool skip_cards = forced ? req.force.rfind("cpu-", 0) == 0 : req.choice.where == aidev_plan::place::cpu;
    if (!skip_cards) {
        say(checking_text()); // the first probe after unzipping took 26 s on the test PC
    }
    hw_info hw;
    const aidev_plan::pc_facts facts = detect_pc_facts(hw, server, bindir, skip_cards);
    log_hardware(hw);
    handle_memory_hint(hw); // RAM-speed hint: logged always, shown in the window once per hardware change
    if (interrupted()) {
        return (int) launcher_exit::fine;
    }
    return forced ? run_forced(req, facts, hw, bindir) : run_planned(req, facts, hw, server, bindir);
}

int main(int argc, char ** argv) {
    std::vector<std::string> args; // as given, also for a re-launch inside a terminal
    for (int i = 1; i < argc; ++i) {
        args.push_back(argv[i]);
    }
#ifdef _WIN32
    // v1.2.6: the C runtime gives the options in the old encoding of the PC, everything here is UTF-8: a folder with
    // other letters than a to z (--chat-store) would name another one. plain options stay exactly as they came
    int        wide_count = 0;
    wchar_t ** wide       = CommandLineToArgvW(GetCommandLineW(), &wide_count);
    for (int i = 1; wide != nullptr && wide_count == argc && i < argc; ++i) {
        std::string & arg = args[(size_t) i - 1];
        if (std::any_of(arg.begin(), arg.end(), [](unsigned char c) { return c >= 0x80 || c == '?'; })) {
            arg = to_utf8(wide[i]);
        }
    }
    LocalFree(wide);
#endif
    const cli_request req = parse_cli(args);
    // help is always text for people. a wrong option may have kept parse_cli() from getting to --json: the app
    // still has to be able to read what is wrong
    g_json       = !req.help && (req.json || (req.bad && std::find(args.begin(), args.end(), "--json") != args.end()));
    g_no_browser = req.no_browser;
    g_port       = req.port;
    g_self_measure = req.self_measure;

    const int code = run(req, args);
    json_line(json_stopped(code), true);
    return code;
}
