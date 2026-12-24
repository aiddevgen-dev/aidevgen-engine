#pragma once

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>
#include <cstdio>

// staging buffer size for direct I/O reads, 64MB works well for NVMe drives
#define LLAMA_DIRECT_IO_BUFFER_SIZE (64 * 1024 * 1024)

struct llama_file;
struct llama_mmap;
struct llama_mlock;

using llama_files  = std::vector<std::unique_ptr<llama_file>>;
using llama_mmaps  = std::vector<std::unique_ptr<llama_mmap>>;
using llama_mlocks = std::vector<std::unique_ptr<llama_mlock>>;

struct llama_file {
    llama_file(const char * fname, const char * mode, bool use_direct_io = false);
    llama_file(FILE * file);
    ~llama_file();

    size_t tell() const;
    size_t size() const;

    int file_id() const; // fileno overload

    void seek(size_t offset, int whence) const;

    void read_raw(void * ptr, size_t len);
    void read_raw_unsafe(void * ptr, size_t len);
    void read_aligned_chunk(void * dest, size_t size);
    uint32_t read_u32();

    void write_raw(const void * ptr, size_t len) const;
    void write_u32(uint32_t val) const;

    size_t read_alignment() const;
    const char * path() const;
    bool has_direct_io() const;
private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

struct llama_mmap {
    // list of [first, last) byte ranges within a file
    using ranges = std::vector<std::pair<size_t, size_t>>;

    llama_mmap(const llama_mmap &) = delete;
    llama_mmap(struct llama_file * file, size_t prefetch = (size_t) -1, bool numa = false,
               const ranges & lazy_ranges = {});
    ~llama_mmap();

    size_t size() const;
    void * addr() const;

    void unmap_fragment(size_t first, size_t last);

    // aidevgenengine: adapted from an internal prior-art implementation of the same idea, changed:
    // generalized from a single quant type to any repacked/extra-buffer tensor, and re-implemented per-OS
    // (POSIX madvise kept close to the original approach; the Windows path is new, since that prior
    // implementation was POSIX-only).
    // Unlike unmap_fragment() (which permanently shrinks the mapping via munmap and is a no-op on Windows,
    // since a MapViewOfFile view cannot be partially unmapped), discard() keeps the mapping fully valid and
    // only evicts the page-aligned range from the process's resident memory: a later read simply re-faults
    // the same bytes from the file (this mapping is opened read-only and shared, and is never written to,
    // so the content can never differ). Caller must only pass ranges nothing will read directly from this
    // mapping again (see AIDEV_DROP_PAGES in llama-model-loader.cpp for the safety argument). [first, last)
    // is rounded inward to whole pages, same as unmap_fragment, so a page straddling a byte not covered by
    // the caller's range is left untouched.
    void discard(size_t first, size_t last);

    static const bool SUPPORTED;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

struct llama_mlock {
    llama_mlock();
    ~llama_mlock();

    void init(void * ptr);
    void grow_to(size_t target_size);

    static const bool SUPPORTED;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

struct llama_memory_range {
    const void * addr;
    size_t size;
};

using llama_memory_ranges = std::vector<llama_memory_range>;

// Prefetch the host pages covering these memory ranges.
// aidevgenengine: returns 0 if the system took the request or there was nothing to ask for, -1 if it was not asked, else its
// error code. counted: the caller counts the refusals, so none is logged here, and a process with a working-set cap asks too.
int llama_prefetch(llama_memory_ranges mr, bool counted = false);

// aidevgenengine (Round 10 Session 4, "ramfixes" piece): the current process's own hard
// per-process resident-memory ceiling, in bytes, if one is actually in effect -- 0 otherwise
// (the normal case: not running inside a Windows Job Object at all, or in one that never set
// JOB_OBJECT_LIMIT_WORKINGSET). On Windows this reads BasicLimitInformation.MaximumWorkingSetSize
// via IsProcessInJob()/QueryInformationJobObject(JobObjectExtendedLimitInformation) -- the same
// mechanism tools/ramcap/winjob.py uses from outside the process to SET this cap (e.g. to simulate
// a small-RAM machine); this reads the equivalent limit back out from inside the capped process.
// Always 0 on non-Windows (no equivalent OS-level per-process working-set cap to detect there).
// Computed once and cached (job membership/limits do not change over a process's lifetime in the
// normal case this engine runs in), so callers can poll it as often as they like for free. Two
// callers: llama_prefetch() below (a hard working-set cap makes PrefetchVirtualMemory fail every
// time it would grow the resident set past the cap -- see that function's comment) and
// aidev-ramtier.cpp's compute_budget_bytes() (auto-mode budget must use this as an additional,
// tighter-if-present ceiling: GlobalMemoryStatusEx only sees system-wide free RAM, which this
// per-process cap does not reduce on a box with plenty of total RAM).
size_t llama_process_working_set_cap_bytes();
