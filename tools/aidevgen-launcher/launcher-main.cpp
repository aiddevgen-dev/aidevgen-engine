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
#include "launcher-memory.h"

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
#    include <sys/prctl.h>
#    include <sys/file.h>
#    include <sys/socket.h>
#    include <sys/stat.h>
#    include <sys/sysinfo.h>
#    include <sys/sysmacros.h> // major()/minor(): the model-disk type check (st_dev -> /sys/dev/block/M:m)
#    include <sys/time.h>
#    include <sys/types.h>
#    include <sys/wait.h>
#    include <unistd.h>
#    include <termios.h>
#    include <climits>
#    include <fstream>
#    include <sstream>
extern char ** environ;
#endif

// plain ASCII only in user-facing text (constraints.md): these used to be U+2026/U+2014
static const char * ELLIPSIS = "...";
static const char * EM_DASH  = "-";

// only a hung driver should hit this: the first probe after unzipping took 26 s on an RTX 3060 PC
// (about 1 GB of CUDA DLLs read and scanned once), later ones 0.4 s. this is the hard cap for a probe
// whose device list never looks finished (list_devices_complete); one that does is cut short, see below
static const int GPU_PROBE_TIMEOUT_MS       = 180000;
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

static FILE * open_for_write(const std::string & path) {
#ifdef _WIN32
    // shared, so the log can be opened in Notepad while aidevgen runs; "N": not inherited by llama-server
    return _wfsopen(to_wide(path).c_str(), L"wbN", _SH_DENYNO);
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

static void console_write(const std::string & s) {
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

// Resolves plan.mtp_override_path to the companion head's local path when the user has already
// placed it next to the launcher -- the same one-time manual step the model's own HF card
// documents ("hf download <repo> <mtp-file> --local-dir ." into the same folder as aidevgen.exe).
// Left empty, not an error, when the file isn't there yet: the launcher has no generic HTTP
// client (every real download is delegated to the spawned llama-server's own -hf mechanism, see
// CMakeLists.txt's "self-contained" design), and that mechanism is specifically unsafe to use for
// this file (common/arg.cpp's mtp- sidecar auto-discovery loads it as a standalone draft model,
// which segfaults -- fixed engine-side, but the launcher still shouldn't rely on triggering it).
// build_args() only adds --mtp-override when this is non-empty, so a missing file just means no
// speed-up this run, never a blocked startup.
static void resolve_mtp_override(launch_plan & plan, const std::string & bindir) {
    if (plan.low_ram) {
        return; // build_args() drops --mtp-override for low_ram regardless; don't even look
    }
    const std::string file = mtp_companion_file(plan.model);
    if (file.empty()) {
        return;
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
            plan.mtp_override_path = candidate;
            return;
        }
    }
}

static void set_env(const std::string & name, const std::string & value) {
#ifdef _WIN32
    SetEnvironmentVariableW(to_wide(name).c_str(), to_wide(value).c_str());
#else
    setenv(name.c_str(), value.c_str(), 1);
#endif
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
#else
    struct sysinfo si = {};
    if (sysinfo(&si) == 0) {
        hw.ram_bytes = (uint64_t) si.totalram * si.mem_unit;
    }
    const long online = sysconf(_SC_NPROCESSORS_ONLN);
    if (online > 0) {
        hw.logical_cores = (int) online;
    }
    // unique (physical id, core id) pairs: right for hybrid CPUs and multi-socket machines
    std::ifstream cpuinfo("/proc/cpuinfo");
    std::stringstream text;
    text << cpuinfo.rdbuf();
    hw.physical_cores = physical_cores_from_cpuinfo(text.str(), hw.logical_cores);
    hw.smt            = hw.physical_cores > 0 && hw.logical_cores > hw.physical_cores;

    // hybrid P-cores: /sys/devices/system/cpu/cpu<n>/cpu_capacity (higher = faster), grouped into
    // physical cores by topology/core_id + topology/physical_package_id (group_linux_cpus(), pure and
    // unit-tested) so an HT P-core's two threads count as one core, not two. any of the three files
    // missing for any online CPU -> unknown (perf_cores 0, perf_core_mask ""), rather than guessed from
    // a partial read
    if (hw.logical_cores > 0) {
        std::vector<linux_cpu_info> cpus;
        bool                        complete = true;
        for (int cpu = 0; cpu < hw.logical_cores; ++cpu) {
            const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(cpu);
            std::ifstream     cap(base + "/cpu_capacity");
            std::ifstream     core_id(base + "/topology/core_id");
            std::ifstream     package_id(base + "/topology/physical_package_id");
            linux_cpu_info    info;
            info.cpu = cpu;
            if (!(cap >> info.capacity) || !(core_id >> info.core_id) || !(package_id >> info.package_id)) {
                complete = false;
                break;
            }
            cpus.push_back(info);
        }
        if (complete) {
            detect_perf_cores(group_linux_cpus(cpus), hw.perf_cores, hw.perf_core_mask);
        }
    }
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
    if (pipe2(fds, O_CLOEXEC) != 0) {
        err = std::string("pipe2 failed: ") + std::strerror(errno);
        return false;
    }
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
        prctl(PR_SET_PDEATHSIG, SIGTERM); // die with the launcher, even if it is killed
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

static std::vector<hw_info::gpu> probe_gpus(const std::string & server, const std::string & bindir) {
    std::vector<hw_info::gpu> gpus;
    child_process probe;
    std::string err;
    if (!spawn_child({ server, "--list-devices" }, bindir, probe, err)) {
        log_line("[aidevgen] GPU probe could not start: " + err);
        return gpus;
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
    // says so, stop waiting for EOF after a short idle grace and use that list; the 180 s hard cap stays for
    // a probe whose list never looks finished (nothing printed, or a crash mid-line)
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
            if (elapsed >= std::chrono::milliseconds(GPU_PROBE_TIMEOUT_MS)) {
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
    gpus = parse_list_devices(lines);
    for (const auto & name : integrated_devices(lines)) {
        log_line("[aidevgen] ignoring integrated graphics " + name + " (it shares the system RAM)");
    }
    log_line("[aidevgen] GPU probe exit code " + std::to_string(code) + ", " + std::to_string(gpus.size()) +
             " usable graphics card(s)");
    if (complete_enough) {
        log_line("[aidevgen] GPU probe: device list complete (" + std::to_string(gpus.size()) +
                 " devices) but the probe did not exit; stopped it after " +
                 std::to_string(GPU_LIST_COMPLETE_GRACE_MS / 1000) + " s");
    }
    if (timed_out) {
        // a driver that hangs is not trusted, even for the devices it listed before hanging
        log_line("[aidevgen] GPU probe did not finish within " + std::to_string(GPU_PROBE_TIMEOUT_MS / 1000) +
                 " s (a graphics driver is not answering); ignoring all graphics cards and using the CPU rows");
        gpus.clear();
    }
    return gpus;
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
    return socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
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
        uint64_t done  = 0;
        uint64_t total = 0;
        if (parse_download_progress(line, done, total)) {
            std::string text;
            {
                std::lock_guard<std::mutex> lk(notices.mutex);
                text = notices.state.progress(done, total);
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
    std::string prog = "xdg-open";
    std::string arg  = url;
    char * const av[] = { &prog[0], &arg[0], nullptr };
    pid_t pid = -1;
    const int rc = posix_spawnp(&pid, "xdg-open", &fa, nullptr, av, environ);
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
static BOOL WINAPI on_console_event(DWORD event) {
    (void) event;
    void * server = g_server.load();
    if (server != nullptr) {
        TerminateProcess(static_cast<HANDLE>(server), 1);
    }
    restore_console_input();
    return FALSE; // the default handler then ends the launcher; the job object takes anything left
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
    return false; // Ctrl+C ends the launcher from the handler itself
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

// a second double-click: open the running copy's chat again if it answers, else say to use that window
static int second_copy() {
    const int port = parse_port_file(read_small_file(instance_file("port")));
    if (port > 0 && chat_answers(port)) {
        say(already_running_opening_text());
        open_browser("http://127.0.0.1:" + std::to_string(port));
        std::this_thread::sleep_for(std::chrono::milliseconds(SECOND_COPY_WAIT_MS));
        return 0;
    }
    say(already_running_message());
    wait_for_enter();
    return 0;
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
    log_line("[aidevgen] installed RAM " + std::to_string(hw.installed_ram_bytes) + ", model disk " +
             disk_kind_name(hw.model_disk));
    for (const auto & g : hw.gpus) {
        log_line("[aidevgen] GPU " + g.dev_name + " (" + g.backend + ") " + g.description + ", VRAM free " +
                 std::to_string(g.vram_free) + " of " + std::to_string(g.vram_total));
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
static std::string read_hwcache() {
    FILE * f = open_for_read(hwcache_path());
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

static void write_hwcache(const std::string & fingerprint) {
    FILE * f = open_for_write(hwcache_path());
    if (f == nullptr) {
        return; // a failed write must never stop the launcher: the hint just shows again next start
    }
    fwrite(fingerprint.data(), 1, fingerprint.size(), f);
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
    write_hwcache(now); // rewritten after every start, whether or not the advice was shown this time
}

struct run_result {
    int  exit_status = 0;     // the launcher's own exit status once finished
    bool gpu_retry   = false; // a GPU plan died before it listened, for a GPU reason: the caller may retry on CPU
};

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
static bool start_engine(const launch_plan & plan, int port, const std::string & bindir, child_process & srv) {
    for (const auto & kv : build_env(plan)) {
        set_env(kv.first, kv.second);
        log_line("[aidevgen] env " + kv.first + "=" + kv.second);
    }
    const std::vector<std::string> args = build_args(plan, port, bindir);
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

static run_result run_server(const launch_plan & plan, const std::string & bindir, bool allow_gpu_retry) {
    const std::string server = path_join(bindir, server_exe_name());
    if (!file_exists(server)) {
        log_line("[aidevgen] not found: " + server); // the full path only in the log
        say(missing_server_message(is_windows()));
        wait_for_enter();
        return { 1, false };
    }

    const int port = pick_port(port_is_free);
    if (port < 0) {
        say(port_busy_message());
        wait_for_enter();
        return { 1, false };
    }
    const std::string url = "http://127.0.0.1:" + std::to_string(port);

    child_process srv;
    if (!start_engine(plan, port, bindir, srv)) {
        say(start_failed_message());
        wait_for_enter();
        return { 1, false };
    }
    write_port_file(port); // a second copy opens this chat instead of starting another server

    shared_notices notices;
    notices.state.model = plan.model; // the 15 s notice names this model's download size
    std::atomic<bool> stop_progress{ false };
    std::thread progress([port, &notices, &stop_progress]() { follow_download_progress(port, notices, stop_progress); });

    bool opened = false;
    std::vector<std::string> errors;
    std::string last_notice;
    auto        last_notice_at = std::chrono::steady_clock::time_point();
    auto on_line = [&](const std::string & line) {
        log_line(line);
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
                    say(std::string("Opening the chat in your browser") + ELLIPSIS + " If it doesn't open, go to " + url);
                    if (!open_browser(url)) {
                        log_line("[aidevgen] could not open the browser");
                    }
                }
                break;
            case line_class::tokens_per_second: {
                const std::string speed = speed_text(line); // empty for tiny replies and inf/nan
                if (!speed.empty()) {
                    say(speed);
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
                const std::string notice = runtime_notice(line);
                const auto        now    = std::chrono::steady_clock::now();
                if (!notice.empty() &&
                    (notice != last_notice || now - last_notice_at >= std::chrono::milliseconds(NOTICE_REPEAT_MS))) {
                    say(notice);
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
        return { 130, false };
    }
    // a GPU plan that died before the chat was up, for a reason the processor doesn't share: retry once
    if (allow_gpu_retry && plan.model == model_kind::cherry && !opened && should_retry_on_cpu(code, errors)) {
        log_line("[aidevgen] the " + plan.backend + " attempt failed before listening; retrying on the processor");
        return { 1, true };
    }
    if (code != 0) {
        // the drive of llama-server's model cache, for the "drive is full" sentence (never a path)
        const model_drive drive = locate_model_drive([](const char * name) { return get_env(name); });
        say(exit_message(code, errors, g_log_in_app_folder, drive));
    } else {
        say("The AI engine has stopped.");
    }
    wait_for_enter();
    return { code == 0 ? 0 : 1, false };
}

//
// --benchmark: a warm-up plus three fixed prompts via the server's own OpenAI-compatible endpoint, to
// put a number on this PC's actual plan (a dev/test tool; not part of the normal consumer launch)
//

static const int BENCHMARK_REQUEST_TIMEOUT_MS = 180000; // per request (brief), warm-up included
static const int BENCHMARK_RECV_SLICE_MS      = 2000;   // one recv()/SO_RCVTIMEO slice while it waits

// minimal JSON string escaping: the fixed prompts below need none of this, but a future one might
static std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out += (char) c;
                }
        }
    }
    return out;
}

// one POST /v1/chat/completions; true and the reply's tokens/second (from the response's
// "timings.predicted_per_second") on a 200 response that carries one; false (speed_out untouched) on
// any connection failure, non-200 status, or the 180 s deadline
static bool benchmark_one_request(int port, const std::string & prompt, int max_tokens, double & speed_out) {
    const std::string body = "{\"messages\":[{\"role\":\"user\",\"content\":\"" + json_escape(prompt) +
                              "\"}],\"max_tokens\":" + std::to_string(max_tokens) +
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
    return parse_predicted_per_second(response.substr(head_end + 4), speed_out);
}

// runs the plan's own llama-server, same as run_server() but unattended: no browser, no "press Enter"
// wait, and it stops the server itself once the benchmark is done
static int run_benchmark(const launch_plan & plan, const hw_info & hw, const std::string & bindir) {
    const std::string server = path_join(bindir, server_exe_name());
    if (!file_exists(server)) {
        log_line("[aidevgen] not found: " + server); // the full path only in the log
        say(missing_server_message(is_windows()));
        return 1;
    }
    const int port = pick_port(port_is_free);
    if (port < 0) {
        say(port_busy_message());
        return 1;
    }

    // the same start as the chat run, power-throttling opt-out included
    child_process srv;
    if (!start_engine(plan, port, bindir, srv)) {
        say(start_failed_message());
        return 1;
    }

    std::atomic<bool> listening{ false };
    std::atomic<bool> child_done{ false };
    std::thread       reader([&]() {
        std::string pending;
        std::string chunk;
        auto        on_line = [&](const std::string & line) {
            log_line(line);
            if (classify_line(line) == line_class::listening) {
                listening.store(true);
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
    while (!listening.load() && !child_done.load() && !interrupted()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }

    std::vector<double> tok_s;
    if (listening.load()) {
        say(std::string("Running the benchmark") + ELLIPSIS);
        double warm_speed = 0;
        if (!benchmark_one_request(port, "Say hello.", 16, warm_speed)) {
            log_line("[aidevgen] benchmark warm-up request failed or timed out");
        }
        static const char * prompts[] = {
            "Explain how a refrigerator keeps food cold.",
            "Write a Python function that checks whether a number is prime, with a short explanation.",
            "Summarize the main causes of the French Revolution in one paragraph.",
        };
        for (const char * prompt : prompts) {
            double speed = -1;
            if (!benchmark_one_request(port, prompt, 300, speed)) {
                speed = -1;
                log_line(std::string("[aidevgen] benchmark request failed or timed out: ") + prompt);
            }
            tok_s.push_back(speed);
        }
    } else {
        log_line("[aidevgen] benchmark: llama-server never reached listening; every run marked failed");
        tok_s.assign(3, -1.0);
    }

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

    // The same RAM-speed summary the normal start logs
    // (handle_memory_hint() above); benchmark_report_text() prints "unknown" if this ever comes back ""
    const memory_info  bench_mem = parse_smbios_memory(read_raw_smbios());
    const std::string  report    = benchmark_report_text(hw, plan, tok_s, memory_summary(bench_mem));
    const size_t      sep    = g_log_path.find_last_of("\\/");
    const std::string log_dir = sep == std::string::npos ? std::string(".") : g_log_path.substr(0, sep);
    const std::string report_path = path_join(log_dir, "aidevgen-benchmark.txt");
    FILE *            f     = open_for_write(report_path);
    bool              wrote = false;
    if (f != nullptr) {
        wrote = fwrite(report.data(), 1, report.size(), f) == report.size();
        fclose(f);
    }
    if (wrote) {
        say("Benchmark report written to " + report_path);
    } else {
        log_line("[aidevgen] could not write the benchmark report: " + report_path);
        say("Could not write the benchmark report.");
    }

    bool any_failed = tok_s.empty();
    for (double v : tok_s) {
        any_failed = any_failed || v < 0;
    }
    return (wrote && !any_failed) ? 0 : 1;
}

int main(int argc, char ** argv) {
    bool                     help       = false;
    bool                     benchmark  = false;
    bool                     exact      = false;
    bool                     bad_option = false; // an unknown option, or a file dropped on aidevgen
    std::string              force;
    std::string              threads_opt;        // --threads value, as given; "" = not given
    bool                     threads_given = false;
    std::vector<std::string> args;               // as given, for a re-launch inside a terminal
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        args.push_back(a);
        if (a == "--help" || a == "-h" || a == "/?") {
            help = true;
        } else if (a == "--redetect") {
            // no saved choice this round: every start detects again
        } else if (a == "--benchmark") {
            benchmark = true;
        } else if (a == "--exact") {
            exact = true;
        } else if (a == "--force" && i + 1 < argc) {
            force = argv[++i];
            args.push_back(force);
        } else if (a.rfind("--force=", 0) == 0) {
            force = a.substr(8);
        } else if (a == "--threads" && i + 1 < argc) {
            threads_opt   = argv[++i];
            threads_given = true;
            args.push_back(threads_opt);
        } else if (a.rfind("--threads=", 0) == 0) {
            threads_opt   = a.substr(10);
            threads_given = true;
        } else {
            bad_option = true;
        }
    }

    std::string self_exe;
    std::string bindir;
    if (!locate_self(self_exe, bindir)) {
        fprintf(stderr, "aidevgen: cannot find its own folder\n");
        return 1;
    }

#ifndef _WIN32
    // double-clicked in a file manager: no terminal to show anything in, so open one
    if (!help && should_relaunch_in_terminal(isatty(STDIN_FILENO) != 0, isatty(STDOUT_FILENO) != 0,
                                             [](const char * name) { return get_env(name); })) {
        return relaunch_in_terminal(self_exe, args, bindir);
    }
#endif

    setup_console();
    if (help) {
        console_write(help_text());
        return 0;
    }
    // explain and wait, so a window opened by dropping a file on aidevgen doesn't flash shut
    if (bad_option) {
        say(unknown_option_message());
        wait_for_enter();
        return 2;
    }
    if (!force.empty() && !is_force_name(force)) {
        say(force_plan(force, hw_info()).reason);
        wait_for_enter();
        return 2;
    }
    if (threads_given) {
        launch_plan dummy;
        std::string error;
        if (!apply_threads_override(dummy, threads_opt, error)) {
            say(error);
            wait_for_enter();
            return 2;
        }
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
        if (!force.empty()) {
            options_text += "--force " + force;
        }
        if (threads_given) {
            options_text += std::string(options_text.empty() ? "" : " ") + "--threads " + threads_opt;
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
        say(missing_server_message(is_windows()));
        wait_for_enter();
        return 1;
    }

    hw_info hw;
    detect_ram_and_cores(hw);
    hw.model_disk = detect_model_disk(locate_model_drive([](const char * name) { return get_env(name); }));
    // a forced CPU plan needs no GPU; skipping the probe also keeps GPU-less test machines quick
    if (force.empty() || force.rfind("cpu-", 0) != 0) {
        say(checking_text()); // the first probe after unzipping took 26 s on the test PC
        hw.gpus = probe_gpus(server, bindir);
    }
    log_hardware(hw);
    handle_memory_hint(hw); // RAM-speed hint: logged always, shown in the window once per hardware change
    if (interrupted()) {
        return 130;
    }

    // user decision 2026-12-21: no silent auto-pick when a console is there to ask. Bypass (behaves
    // exactly as before this change) for: --force (a specific plan was already requested), --benchmark
    // (unattended by its own contract), or stdin not a console (Juicer, the release gate's automated
    // launcher tests, or any other scripted caller) -- never breaks an existing non-interactive caller.
    launch_plan plan;
    const launch_plan recommended_plan = choose(hw);
    if (!force.empty() || benchmark || !stdin_is_console() || recommended_plan.model == model_kind::none) {
        // the last condition: no model fits this PC at all (cpu_rows()'s own refusal branch) -- there is
        // nothing to meaningfully choose between, so show the same plain refusal the bypass path would,
        // not a menu whose "[recommended]" marker would default to Mango with nothing to back it.
        plan = force.empty() ? recommended_plan : force_plan(force, hw);
    } else {
        const auto           models          = all_models();
        int                  recommended_1based = 1;
        for (size_t i = 0; i < models.size(); ++i) {
            if (models[i] == recommended_plan.model) {
                recommended_1based = (int) i + 1;
                break;
            }
        }
        say(model_menu_text(hw, recommended_plan.model));
        int chosen_1based = recommended_1based;
        for (;;) {
            std::string line;
            if (!std::getline(std::cin, line)) {
                break; // stdin closed mid-prompt: fall back to the recommendation, same as a plain Enter
            }
            if (parse_menu_choice(line, (int) models.size(), recommended_1based, chosen_1based)) {
                break;
            }
            say("Please type a number from 1 to " + std::to_string(models.size()) + ", or just press Enter.");
        }
        plan = plan_for_model(models[chosen_1based - 1], hw);
    }
    plan.exact_mode = exact;
    if (threads_given) {
        std::string error; // already validated above; this can't fail
        apply_threads_override(plan, threads_opt, error);
    }
    resolve_mtp_override(plan, bindir);
    // the one summary line; loading takes a while even when the model is already downloaded
    say(summary_line(hw, plan) + (plan.model != model_kind::none ? std::string(". Starting, please wait") + ELLIPSIS : std::string()));
    if (plan.model != model_kind::none && !plan.exact_mode && plan.backend != "CUDA") {
        say("Fast mode (balanced): small quality cost. For identical output use --exact.");
    }
    log_plan("plan", plan);
    if (plan.model == model_kind::none) {
        say(plan.reason);
        wait_for_enter();
        return 1;
    }

    if (benchmark) {
        // unattended: no browser, no "press Enter" wait, no switching to the processor on a GPU failure
        return run_benchmark(plan, hw, bindir);
    }

    // a forced plan is a test of exactly that plan: no switching
    run_result result = run_server(plan, bindir, force.empty());
    if (result.gpu_retry) {
        launch_plan cpu = cpu_fallback_plan(hw);
        resolve_mtp_override(cpu, bindir);
        say(gpu_fallback_text(cpu.model));
        log_plan("retry plan", cpu);
        if (cpu.model == model_kind::none) {
            say(cpu.reason);
            wait_for_enter();
            return 1;
        }
        result = run_server(cpu, bindir, false); // once: no further switching
    }
    return result.exit_status;
}
