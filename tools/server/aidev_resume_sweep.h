#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <system_error>

// aidevgenengine piece O4 (resume) hardening (round 10 prep, continuous_uptime_scope.md section
// 1b): aidev_resume_prune() (server-context.cpp) only scans ".tgt" extensions to anchor its
// disk-budget accounting, so a temp file from tmp_path_for() (server-context.cpp) that never got
// committed/removed - because the process died between "temp file written" and "commit or
// remove" (a crash, a kill, a power cut) - is invisible to that scan and never counted or
// deleted: it is orphaned on disk forever, outside the documented AIDEV_RESUME_MAX_GB budget.
//
// A ".tmp.*" file matching this project's own tmp_path_for() naming that is still present when
// the resume directory is (re)opened by a fresh process can only be such an orphan: this
// process's own PID has not written anything yet at this point, so any matching file found here,
// regardless of which PID/slot/counter is embedded in its name, belongs to some earlier,
// non-clean shutdown and is always safe to remove. Extracted into its own header (rather than
// left inline in server-context.cpp) so the exact sweep logic can be unit-tested without pulling
// in the rest of the server.
namespace aidev_resume {

// tmp_path_for() (server-context.cpp) always names a temp file as:
//   "prefix-<hash>.<tgt|dft|spec>.tmp.<pid>.<slot_id>.<counter>"
// This checks for that exact shape so nothing else in the directory is ever touched.
inline bool is_orphaned_tmp_name(const std::string & name) {
    if (name.rfind("prefix-", 0) != 0) {
        return false;
    }
    return name.find(".tgt.tmp.")  != std::string::npos ||
           name.find(".dft.tmp.")  != std::string::npos ||
           name.find(".spec.tmp.") != std::string::npos;
}

struct sweep_result {
    uint64_t n_removed     = 0;
    uint64_t bytes_removed = 0;
};

// Scans `dir` (top level only, no recursion - the resume dir never nests subdirectories) for
// orphaned temp files matching is_orphaned_tmp_name() and removes them. Never touches a file
// whose name does not match that exact pattern, and never looks outside `dir`. Safe to call
// repeatedly (e.g. nothing to remove is a normal, silent result).
inline sweep_result sweep_orphaned_tmp(const std::string & dir) {
    namespace fs = std::filesystem;
    std::error_code ec;

    sweep_result r;

    for (const auto & e : fs::directory_iterator(dir, ec)) {
        if (ec) {
            break;
        }
        std::error_code ec_type;
        if (!e.is_regular_file(ec_type) || ec_type) {
            continue;
        }
        const std::string name = e.path().filename().string();
        if (!is_orphaned_tmp_name(name)) {
            continue;
        }

        std::error_code ec_size;
        const uint64_t sz = (uint64_t) fs::file_size(e.path(), ec_size);

        std::error_code ec_rm;
        if (fs::remove(e.path(), ec_rm)) {
            r.n_removed     += 1;
            r.bytes_removed += ec_size ? 0 : sz;
        }
    }

    return r;
}

} // namespace aidev_resume
