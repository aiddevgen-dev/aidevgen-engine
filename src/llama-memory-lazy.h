#pragma once

// AIDEV_KV_LAZY: the chat memory on the CPU is taken from the system only where it is used.
// A normal buffer is allocated and then cleared, which makes all of it resident at the start, however short the chat is.
// A lazy region is only an address range at first. A page gets memory when it is first touched, and reads as zeros until
// it is written. So the memory grows with the chat, and a long chat length costs nothing until the chat is that long.
//   Windows: the range is reserved, and the first touch of a piece raises an access fault that commits the piece
//   others:  an anonymous mapping, which the system backs page by page
//
// With the switch on, the check "does this chat length fit" is no longer made at the start. If the system has no memory
// left when a piece is first touched:
//   Windows: the process prints LLAMA_LAZY_OOM_LINE to stderr and ends with LLAMA_LAZY_OOM_EXIT, without a crash window
//   Linux:   the system ends a process itself, usually this one, with signal 9 and without a line
// On Windows the system can also refuse another request for memory first, while a region is live: the work buffer of a
// step grows with the chat as well. The process ends in the same way then, see lazy_other_out_of_memory().
//
// Header only, so that tests/test-idxcache-trim.cpp can use a region without a model (llama.dll exports nothing of this).

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>

#if defined(_WIN32)
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#else
#    include <sys/mman.h>
#    include <unistd.h>
#endif

// the launcher looks for exactly this line and this exit code, do not change one without the other
#define LLAMA_LAZY_OOM_LINE "aidev: out of memory: the chat memory could not grow\n"
#define LLAMA_LAZY_OOM_EXIT 12

const size_t lazy_page = 4096;

// every live region, read by the fault handler without a lock: a slot is free while its size is 0
const int lazy_max_regions = 64;
inline std::atomic<uintptr_t> lazy_base[lazy_max_regions];
inline std::atomic<size_t>    lazy_size[lazy_max_regions];

#if defined(_WIN32)
const size_t lazy_piece = 2u * 1024 * 1024; // committed at once on a first touch

// a refused piece is asked for again this often: a system that is just making its page file larger refuses for a moment
const int   lazy_n_tries = 10;
const DWORD lazy_wait_ms = 50;

// the line may take this long, then the process ends without it. With the tries above that is about 1.5 seconds in all
const DWORD lazy_line_ms = 1000;

inline void * lazy_handler = nullptr;
inline int    lazy_n_live  = 0;

// The watchdog: a write to stderr does not return while stderr is a full pipe that nobody reads. This thread ends the process
// all the same. It is there from the start and has its stack already, as nothing can be started once the memory is gone.
inline HANDLE            lazy_watch_thread = nullptr;
inline HANDLE            lazy_watch_event  = nullptr;
inline std::atomic<bool> lazy_watch_stop { false };

inline DWORD WINAPI lazy_watch(LPVOID) {
    WaitForSingleObject(lazy_watch_event, INFINITE);
    if (!lazy_watch_stop.load()) {
        Sleep(lazy_line_ms);
        TerminateProcess(GetCurrentProcess(), LLAMA_LAZY_OOM_EXIT);
    }
    return 0;
}

inline void lazy_watch_end() {
    if (lazy_watch_thread != nullptr) {
        lazy_watch_stop.store(true);
        SetEvent(lazy_watch_event);
        WaitForSingleObject(lazy_watch_thread, 1000); // not for ever: a thread cannot end while a DLL is being unloaded
        CloseHandle(lazy_watch_thread);
        lazy_watch_thread = nullptr;
    }
    if (lazy_watch_event != nullptr) {
        CloseHandle(lazy_watch_event);
        lazy_watch_event = nullptr;
    }
}

inline bool lazy_watch_begin() {
    lazy_watch_stop.store(false);
    lazy_watch_event = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (lazy_watch_event != nullptr) {
        lazy_watch_thread = CreateThread(nullptr, 64u*1024, lazy_watch, nullptr, 0, nullptr);
    }
    if (lazy_watch_thread == nullptr) {
        lazy_watch_end();
        return false;
    }
    return true;
}

// Ends the process. Not exit(): that would run destructors on a thread that stopped in the middle of a computation,
// while the other threads still run.
[[noreturn]] inline void lazy_out_of_memory() {
    // several threads can get here at once: the first one speaks, the others wait for the end
    static std::atomic<bool> ending { false };
    if (!ending.exchange(true)) {
        SetEvent(lazy_watch_event); // before the line: the write may not return
        fputs(LLAMA_LAZY_OOM_LINE, stderr);
        fflush(stderr);
        TerminateProcess(GetCurrentProcess(), LLAMA_LAZY_OOM_EXIT);
    }
    for (;;) {
        Sleep(INFINITE);
    }
}

inline LONG CALLBACK lazy_on_fault(PEXCEPTION_POINTERS ep) {
    const auto * rec = ep->ExceptionRecord;
    if (rec->ExceptionCode != EXCEPTION_ACCESS_VIOLATION || rec->NumberParameters < 2) {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    const uintptr_t addr = (uintptr_t) rec->ExceptionInformation[1];
    for (int i = 0; i < lazy_max_regions; ++i) {
        const size_t    size = lazy_size[i].load(std::memory_order_acquire);
        const uintptr_t base = lazy_base[i].load(std::memory_order_acquire);
        if (size == 0 || addr < base || addr - base >= size) {
            continue;
        }
        const size_t offs = (addr - base) / lazy_piece * lazy_piece;
        const size_t len  = std::min(lazy_piece, size - offs);
        for (int t = 0; t < lazy_n_tries; ++t) {
            // committing a piece that another thread committed in the meantime is fine and keeps its content
            if (VirtualAlloc((void *) (base + offs), len, MEM_COMMIT, PAGE_READWRITE) != nullptr) {
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            Sleep(lazy_wait_ms);
        }
        lazy_out_of_memory();
    }
    return EXCEPTION_CONTINUE_SEARCH;
}
#endif

// To call when another request for memory was refused (std::bad_alloc) in the middle of a step. While a region is live
// on Windows, the process ends as it does when a piece of the region gets no memory: the same line, the same exit code.
// Going on would not be safe, and the caller would only get an error that does not say what happened. With no live
// region, and on the other systems, this returns and the caller reports its error as before.
inline void lazy_other_out_of_memory() {
#if defined(_WIN32)
    for (int i = 0; i < lazy_max_regions; ++i) {
        if (lazy_size[i].load(std::memory_order_acquire) != 0) {
            lazy_out_of_memory();
        }
    }
#endif
}

// one caller at a time for lazy_register and lazy_unregister, the caller holds a lock
inline bool lazy_register(void * p, size_t size) {
    for (int i = 0; i < lazy_max_regions; ++i) {
        if (lazy_size[i].load() == 0) {
#if defined(_WIN32)
            if (lazy_n_live == 0) {
                if (!lazy_watch_begin()) {
                    return false;
                }
                lazy_handler = AddVectoredExceptionHandler(1, lazy_on_fault);
                if (lazy_handler == nullptr) {
                    lazy_watch_end();
                    return false;
                }
            }
            lazy_n_live++;
#endif
            lazy_base[i].store((uintptr_t) p, std::memory_order_release);
            lazy_size[i].store(size, std::memory_order_release);
            return true;
        }
    }
    return false;
}

inline void lazy_unregister(void * p) {
    for (int i = 0; i < lazy_max_regions; ++i) {
        if (lazy_size[i].load() != 0 && lazy_base[i].load() == (uintptr_t) p) {
            lazy_size[i].store(0, std::memory_order_release);
#if defined(_WIN32)
            if (--lazy_n_live == 0 && lazy_handler != nullptr) {
                RemoveVectoredExceptionHandler(lazy_handler);
                lazy_handler = nullptr;
                lazy_watch_end();
            }
#endif
            return;
        }
    }
}

// the size of the region that starts at p, 0 if there is none
inline size_t lazy_find(void * p) {
    for (int i = 0; i < lazy_max_regions; ++i) {
        const size_t size = lazy_size[i].load(std::memory_order_acquire);
        if (size != 0 && lazy_base[i].load(std::memory_order_acquire) == (uintptr_t) p) {
            return size;
        }
    }
    return 0;
}

inline void * lazy_alloc(size_t size) {
#if defined(_WIN32)
    return VirtualAlloc(nullptr, size, MEM_RESERVE, PAGE_READWRITE);
#else
    int flags = MAP_PRIVATE | MAP_ANONYMOUS;
#    if defined(MAP_NORESERVE)
    flags |= MAP_NORESERVE;
#    endif
    void * p = mmap(nullptr, size, PROT_READ | PROT_WRITE, flags, -1, 0);
    return p == MAP_FAILED ? nullptr : p;
#endif
}

inline void lazy_free(void * p, size_t size) {
#if defined(_WIN32)
    (void) size;
    VirtualFree(p, 0, MEM_RELEASE);
#else
    munmap(p, size);
#endif
}

// the pages go back to the system and the region reads as zeros again
inline bool lazy_zero(void * p, size_t size) {
#if defined(_WIN32)
    // pieces that were never touched are not committed, which is fine here
    return VirtualFree(p, size, MEM_DECOMMIT) != 0;
#else
    int flags = MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED;
#    if defined(MAP_NORESERVE)
    flags |= MAP_NORESERVE;
#    endif
    return mmap(p, size, PROT_READ | PROT_WRITE, flags, -1, 0) != MAP_FAILED;
#endif
}

// the page size of this system, which can be larger than lazy_page
inline size_t lazy_system_page() {
#if defined(_WIN32)
    SYSTEM_INFO info;
    GetSystemInfo(&info);
    return info.dwPageSize;
#else
    const long page = sysconf(_SC_PAGESIZE);
    return page > 0 ? (size_t) page : lazy_page;
#endif
}

// how many bytes of a range inside a region have memory now, p and size are whole pages
// not counted on the systems other than Windows: there this is the length of the range, the most that it can be
inline size_t lazy_in_use(void * p, size_t size) {
#if defined(_WIN32)
    size_t res = 0;
    const uintptr_t end = (uintptr_t) p + size;
    for (uintptr_t at = (uintptr_t) p; at < end; ) {
        MEMORY_BASIC_INFORMATION info;
        if (VirtualQuery((void *) at, &info, sizeof(info)) == 0) {
            break;
        }
        const uintptr_t next = std::min(end, (uintptr_t) info.BaseAddress + info.RegionSize);
        if (info.State == MEM_COMMIT) {
            res += next - at;
        }
        at = next;
    }
    return res;
#else
    (void) p;
    return size;
#endif
}

// Gives back the pages that lie completely inside [p, p + size) and returns how many bytes that were, see lazy_in_use().
// Always rounded inward: the page at each end also holds bytes of what lies next to the range, for the chat memory that is
// the place of another chat. Those would read as zeros from then on: wrong replies with no error.
// So up to a page at each end keeps its memory and its old bytes.
inline size_t lazy_zero_inside(void * p, size_t size) {
    const size_t    page = lazy_system_page();
    const uintptr_t from = ((uintptr_t) p + page - 1) / page * page; // up
    const uintptr_t to   = ((uintptr_t) p + size)     / page * page; // down
    if (from >= to) {
        return 0;
    }
    const size_t res = lazy_in_use((void *) from, to - from);
    return res > 0 && lazy_zero((void *) from, to - from) ? res : 0;
}
