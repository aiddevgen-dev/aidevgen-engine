#define _CRT_SECURE_NO_DEPRECATE // Disables "unsafe" warnings on Windows
#define _USE_MATH_DEFINES // For M_PI on MSVC

#include "ggml-backend-impl.h"
#include "ggml-backend.h"
#include "traits.h"
#include "ggml-cpu-impl.h"
#include "ggml-impl.h"
#include "quants.h"
#include "ggml-threading.h"
#include "unary-ops.h"
#include "binary-ops.h"
#include "vec.h"
#include "ops.h"
#include "ggml.h"
#include "common.h"
#include "tiled/tiled.h"

#if defined(_MSC_VER) || defined(__MINGW32__)
#include <malloc.h> // using malloc.h with MSC/MINGW
#elif !defined(__FreeBSD__) && !defined(__NetBSD__) && !defined(__OpenBSD__)
#include <alloca.h>
#endif

#include <assert.h>
#include <errno.h>
#include <time.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <inttypes.h>
#include <stdio.h>
#include <float.h>
#include <limits.h>
#include <stdarg.h>
#include <signal.h>
#if defined(__gnu_linux__)
#include <syscall.h>
#endif

#ifdef GGML_USE_OPENMP
#include <omp.h>
#endif

#if defined(__ARM_FEATURE_SVE) || defined(__ARM_FEATURE_MATMUL_INT8)
#undef GGML_USE_LLAMAFILE
#endif

#ifdef GGML_USE_LLAMAFILE
#include "llamafile/sgemm.h"
#endif

#ifdef GGML_USE_CPU_RISCV64_SPACEMIT
#    include "spacemit/ime.h"
#endif

// Note: once we move threading into a separate C++ file
// will use std::hardware_destructive_interference_size instead of hardcoding it here
// and we'll use C++ attribute syntax.
#define GGML_CACHE_LINE  64

#if defined(__clang__) || defined(__GNUC__)
#define GGML_CACHE_ALIGN __attribute__((aligned(GGML_CACHE_LINE)))
#endif

#if defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define GGML_TSAN_ENABLED 1
#endif
#else  // __has_feature
#if defined(__SANITIZE_THREAD__)
#define GGML_TSAN_ENABLED 1
#endif
#endif // __has_feature

#define UNUSED GGML_UNUSED
#define SWAP(x, y, T) do { T SWAP = x; (x) = y; (y) = SWAP; } while (0)

// precomputed f32 table for f16 (256 KB) (simd-mappings.h)
float ggml_table_f32_f16[1 << 16];

// precomputed f32 table for e8m0 half (1 KB) (simd-mappings.h)
float ggml_table_f32_e8m0_half[1 << 8];

// precomputed f32 table for ue4m3 (1 KB) (simd-mappings.h)
float ggml_table_f32_ue4m3[1 << 8];

// Signed FP8 needs its own table: UE4M3 ignores the sign, halves values for NVFP4, and maps NaN to zero.
float ggml_table_f32_f8_e4m3[1 << 8];

#if defined(__ARM_ARCH)
struct ggml_arm_arch_features_type {
    int sve_cnt;
} ggml_arm_arch_features = { 0 };
#endif

#if defined(__riscv)
struct ggml_riscv_arch_features_type {
    int rvv_vlen;
} ggml_riscv_arch_features = { 0 };
#endif

#if defined(_WIN32)

#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
    #define NOMINMAX
#endif
#include <windows.h>

#if defined(_MSC_VER) && !defined(__clang__)
#define GGML_CACHE_ALIGN __declspec(align(GGML_CACHE_LINE))

typedef volatile LONG atomic_int;
typedef atomic_int atomic_bool;
typedef atomic_int atomic_flag;

#define ATOMIC_FLAG_INIT 0

typedef enum {
    memory_order_relaxed,
    memory_order_consume,
    memory_order_acquire,
    memory_order_release,
    memory_order_acq_rel,
    memory_order_seq_cst
} memory_order;

static void atomic_store(atomic_int * ptr, LONG val) {
    InterlockedExchange(ptr, val);
}
static void atomic_store_explicit(atomic_int * ptr, LONG val, memory_order mo) {
    // TODO: add support for explicit memory order
    InterlockedExchange(ptr, val);
}
static LONG atomic_load(atomic_int * ptr) {
    return InterlockedCompareExchange(ptr, 0, 0);
}
static LONG atomic_load_explicit(atomic_int * ptr, memory_order mo) {
    // TODO: add support for explicit memory order
    return InterlockedCompareExchange(ptr, 0, 0);
}
static LONG atomic_fetch_add(atomic_int * ptr, LONG inc) {
    return InterlockedExchangeAdd(ptr, inc);
}
static LONG atomic_fetch_add_explicit(atomic_int * ptr, LONG inc, memory_order mo) {
    // TODO: add support for explicit memory order
    return InterlockedExchangeAdd(ptr, inc);
}
// aidevgenengine: added for the AIDEV_* one-time stderr "path ran" guards (relaxed exchange,
// see ggml_aidev_rangekern_log_once() and friends below) -- not used anywhere else in this file.
static LONG atomic_exchange_explicit(atomic_int * ptr, LONG val, memory_order mo) {
    // TODO: add support for explicit memory order
    return InterlockedExchange(ptr, val);
}
static atomic_bool atomic_flag_test_and_set(atomic_flag * ptr) {
    return InterlockedExchange(ptr, 1);
}
static atomic_bool atomic_flag_test_and_set_explicit(atomic_flag * ptr, memory_order mo) {
    // TODO: add support for explicit memory order
    return InterlockedExchange(ptr, 1);
}
static void atomic_flag_clear(atomic_flag * ptr) {
    InterlockedExchange(ptr, 0);
}
static void atomic_thread_fence(memory_order mo) {
    MemoryBarrier();
}
#else // clang
#include <stdatomic.h>
#endif

typedef HANDLE pthread_t;

typedef DWORD thread_ret_t;
static int pthread_create(pthread_t * out, void * unused, thread_ret_t(*func)(void *), void * arg) {
    (void) unused;
    HANDLE handle = CreateThread(NULL, 0, (LPTHREAD_START_ROUTINE) func, arg, 0, NULL);
    if (handle == NULL)
    {
        return EAGAIN;
    }

    *out = handle;
    return 0;
}

static int pthread_join(pthread_t thread, void * unused) {
    (void) unused;
    int ret = (int) WaitForSingleObject(thread, INFINITE);
    CloseHandle(thread);
    return ret;
}

static int sched_yield (void) {
    Sleep (0);
    return 0;
}
#else

#include <pthread.h>
#include <stdatomic.h>
#include <sched.h>
#if defined(__FreeBSD__)
#include <pthread_np.h>
#endif

typedef void * thread_ret_t;

#include <sys/types.h>
#include <sys/stat.h>
#include <unistd.h>

#endif

typedef pthread_t ggml_thread_t;

#define GGML_THREADPOOL_N_THREADS_MASK (0xffffU)
#define GGML_THREADPOOL_N_THREADS_BITS (16)

#if defined(__APPLE__)
#include <unistd.h>
#include <mach/mach.h>
#include <TargetConditionals.h>
#endif

static const struct ggml_type_traits_cpu type_traits_cpu[GGML_TYPE_COUNT] = {
    [GGML_TYPE_F32] = {
        .from_float               = (ggml_from_float_t) ggml_cpu_fp32_to_fp32,
        .vec_dot                  = (ggml_vec_dot_t) ggml_vec_dot_f32,
        .vec_dot_type             = GGML_TYPE_F32,
        .nrows                    = 1,
    },
    [GGML_TYPE_F16] = {
        .from_float               = (ggml_from_float_t) ggml_cpu_fp32_to_fp16,
        .vec_dot                  = (ggml_vec_dot_t) ggml_vec_dot_f16_f32,
        .vec_dot_type             = GGML_TYPE_F32,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q1_0] = {
        .from_float               = quantize_row_q1_0,
        .vec_dot                  = ggml_vec_dot_q1_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q2_0] = {
        .from_float               = quantize_row_q2_0,
        .vec_dot                  = ggml_vec_dot_q2_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_PTQ1_S] = {
        .vec_dot                  = ggml_vec_dot_ptq1_s_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q4_0] = {
        .from_float               = quantize_row_q4_0,
        .vec_dot                  = ggml_vec_dot_q4_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
#if defined (__ARM_FEATURE_MATMUL_INT8)
        .nrows                    = 2,
#else
        .nrows                    = 1,
#endif
    },
    [GGML_TYPE_Q4_1] = {
        .from_float               = quantize_row_q4_1,
        .vec_dot                  = ggml_vec_dot_q4_1_q8_1,
        .vec_dot_type             = GGML_TYPE_Q8_1,
#if defined (__ARM_FEATURE_MATMUL_INT8)
        .nrows                    = 2,
#else
        .nrows                    = 1,
#endif
    },
    [GGML_TYPE_Q5_0] = {
        .from_float               = quantize_row_q5_0,
        .vec_dot                  = ggml_vec_dot_q5_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q5_1] = {
        .from_float               = quantize_row_q5_1,
        .vec_dot                  = ggml_vec_dot_q5_1_q8_1,
        .vec_dot_type             = GGML_TYPE_Q8_1,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q8_0] = {
        .from_float               = quantize_row_q8_0,
        .vec_dot                  = ggml_vec_dot_q8_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
#if defined (__ARM_FEATURE_MATMUL_INT8)
        .nrows                    = 2,
#else
        .nrows                    = 1,
#endif
    },
    [GGML_TYPE_Q8_1] = {
        .from_float               = quantize_row_q8_1,
        .vec_dot_type             = GGML_TYPE_Q8_1,
        .nrows                    = 1,
    },
    [GGML_TYPE_MXFP4] = {
        .from_float               = quantize_row_mxfp4,
        .vec_dot                  = ggml_vec_dot_mxfp4_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_NVFP4] = {
        .from_float               = quantize_row_nvfp4,
        .vec_dot                  = ggml_vec_dot_nvfp4_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_F8_E4M3] = {
        .from_float               = quantize_row_f8_e4m3,
        .vec_dot                  = ggml_vec_dot_f8_e4m3_f32,
        .vec_dot_type             = GGML_TYPE_F32,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q2_K] = {
        .from_float               = quantize_row_q2_K,
        .vec_dot                  = ggml_vec_dot_q2_K_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q3_K] = {
        .from_float               = quantize_row_q3_K,
        .vec_dot                  = ggml_vec_dot_q3_K_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q4_K] = {
        .from_float               = quantize_row_q4_K,
        .vec_dot                  = ggml_vec_dot_q4_K_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
#if defined (__ARM_FEATURE_MATMUL_INT8)
        .nrows                    = 2,
#else
        .nrows                    = 1,
#endif
    },
    [GGML_TYPE_Q5_K] = {
        .from_float               = quantize_row_q5_K,
        .vec_dot                  = ggml_vec_dot_q5_K_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q6_K] = {
        .from_float               = quantize_row_q6_K,
        .vec_dot                  = ggml_vec_dot_q6_K_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
#if defined (__ARM_FEATURE_MATMUL_INT8)
        .nrows                    = 2,
#else
        .nrows                    = 1,
#endif
    },
    [GGML_TYPE_IQ2_XXS] = {
        .from_float               = NULL,
        .vec_dot                  = ggml_vec_dot_iq2_xxs_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ2_XS] = {
        .from_float               = NULL,
        .vec_dot                  = ggml_vec_dot_iq2_xs_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ3_XXS] = {
        // NOTE: from_float for iq3 and iq2_s was removed because these quants require initialization in ggml_quantize_init
        //.from_float               = quantize_row_iq3_xxs,
        .vec_dot                  = ggml_vec_dot_iq3_xxs_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ3_S] = {
        //.from_float               = quantize_row_iq3_s,
        .vec_dot                  = ggml_vec_dot_iq3_s_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ2_S] = {
        //.from_float               = quantize_row_iq2_s,
        .vec_dot                  = ggml_vec_dot_iq2_s_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ1_S] = {
        .from_float               = NULL,
        .vec_dot                  = ggml_vec_dot_iq1_s_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ1_M] = {
        .from_float               = NULL,
        .vec_dot                  = ggml_vec_dot_iq1_m_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ4_NL] = {
        .from_float               = quantize_row_iq4_nl,
        .vec_dot                  = ggml_vec_dot_iq4_nl_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ4_XS] = {
        .from_float               = quantize_row_iq4_xs,
        .vec_dot                  = ggml_vec_dot_iq4_xs_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q8_K] = {
        .from_float               = quantize_row_q8_K,
    },
    [GGML_TYPE_BF16] = {
        .from_float               = (ggml_from_float_t) ggml_cpu_fp32_to_bf16,
        .vec_dot                  = (ggml_vec_dot_t) ggml_vec_dot_bf16,
        .vec_dot_type             = GGML_TYPE_BF16,
        .nrows                    = 1,
    },
    [GGML_TYPE_TQ1_0] = {
        .from_float               = quantize_row_tq1_0,
        .vec_dot                  = ggml_vec_dot_tq1_0_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_TQ2_0] = {
        .from_float               = quantize_row_tq2_0,
        .vec_dot                  = ggml_vec_dot_tq2_0_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_PTQ1_0] = {
        .from_float               = quantize_row_ptq1_0,
        .vec_dot                  = ggml_vec_dot_ptq1_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_I32] = {
        .from_float               = (ggml_from_float_t) ggml_cpu_fp32_to_i32,
    },
};

const struct ggml_type_traits_cpu * ggml_get_type_traits_cpu(enum ggml_type type) {
    return &type_traits_cpu[type];
}

//
// Threading defs
//

typedef pthread_t          ggml_thread_t;

#if defined(_WIN32)

typedef CONDITION_VARIABLE ggml_cond_t;
typedef SRWLOCK            ggml_mutex_t;

#define ggml_mutex_init(m)   InitializeSRWLock(m)
#define ggml_mutex_destroy(m)
#define ggml_mutex_lock(m)   AcquireSRWLockExclusive(m)
#define ggml_mutex_unlock(m) ReleaseSRWLockExclusive(m)
#define ggml_mutex_lock_shared(m)   AcquireSRWLockShared(m)
#define ggml_mutex_unlock_shared(m) ReleaseSRWLockShared(m)

#define ggml_cond_init(c)    InitializeConditionVariable(c)
#define ggml_cond_destroy(c)
#define ggml_cond_wait(c, m) SleepConditionVariableSRW(c, m, INFINITE, CONDITION_VARIABLE_LOCKMODE_SHARED)
#define ggml_cond_broadcast(c) WakeAllConditionVariable(c)

#define ggml_thread_create pthread_create
#define ggml_thread_join   pthread_join

#else

typedef pthread_cond_t     ggml_cond_t;
typedef pthread_mutex_t    ggml_mutex_t;

#define ggml_mutex_init(m)          pthread_mutex_init(m, NULL)
#define ggml_mutex_destroy(m)       pthread_mutex_destroy(m)
#define ggml_mutex_lock(m)          pthread_mutex_lock(m)
#define ggml_mutex_unlock(m)        pthread_mutex_unlock(m)
#define ggml_mutex_lock_shared(m)   pthread_mutex_lock(m)
#define ggml_mutex_unlock_shared(m) pthread_mutex_unlock(m)

#define ggml_lock_init(x)    UNUSED(x)
#define ggml_lock_destroy(x) UNUSED(x)
#if defined(__x86_64__) || (defined(_MSC_VER) && defined(_M_AMD64) && !defined(_M_ARM64EC))
#define ggml_lock_lock(x)    _mm_pause()
#else
#define ggml_lock_lock(x)    UNUSED(x)
#endif
#define ggml_lock_unlock(x)  UNUSED(x)

#define GGML_LOCK_INITIALIZER 0
#define ggml_cond_init(c)      pthread_cond_init(c, NULL)
#define ggml_cond_destroy(c)   pthread_cond_destroy(c)
#define ggml_cond_wait(c, m)   pthread_cond_wait(c, m)
#define ggml_cond_broadcast(c) pthread_cond_broadcast(c)

#define ggml_thread_create pthread_create
#define ggml_thread_join   pthread_join

#endif

// Threadpool def
struct ggml_threadpool {
    ggml_mutex_t mutex;       // mutex for cond.var
    ggml_cond_t  cond;        // cond.var for waiting for new work

    struct ggml_cgraph * cgraph;
    struct ggml_cplan  * cplan;

    // synchronization primitives
    atomic_int n_graph;       // updated when there is work to be done (i.e each graph) holds graph and active thread counts.
    atomic_int GGML_CACHE_ALIGN n_barrier;
    atomic_int GGML_CACHE_ALIGN n_barrier_passed;
    atomic_int GGML_CACHE_ALIGN current_chunk; // currently processing chunk during Mat_Mul, shared between all the threads.

    // these are atomic as an annotation for thread-sanitizer
    atomic_bool stop;         // Used for stopping the threadpool altogether
    atomic_bool pause;        // Used for pausing the threadpool or individual threads
    atomic_int  abort;        // Used for aborting processing of a graph

    struct ggml_compute_state * workers;   // per thread state
    int          n_threads;   // Number of threads in the pool
    int32_t      prio;        // Scheduling priority
    uint32_t     poll;        // Polling level (0 - no polling)

    enum ggml_status ec;
};

// Per-thread state
struct ggml_compute_state {
#ifndef GGML_USE_OPENMP
    ggml_thread_t thrd;
    int  last_graph;
    bool pending;
#endif
    bool cpumask[GGML_MAX_N_THREADS];
    struct ggml_threadpool * threadpool;
    int ith;
};

// Helpers for polling loops
#if defined(__aarch64__) && ( defined(__clang__) || defined(__GNUC__) )
static inline void ggml_thread_cpu_relax(void) {
    __asm__ volatile("yield" ::: "memory");
}
#elif defined(__x86_64__)
static inline void ggml_thread_cpu_relax(void) {
    _mm_pause();
}
#elif defined(__riscv)
static inline void ggml_thread_cpu_relax(void) {
    #ifdef __riscv_zihintpause
        __asm__ __volatile__ ("pause");
    #else
        /* Encoding of the pause instruction */
        __asm__ __volatile__ (".4byte 0x100000F");
    #endif
}
#else
static inline void ggml_thread_cpu_relax(void) {;}
#endif

//
// NUMA support
//

#define GGML_NUMA_MAX_NODES 8
#define GGML_NUMA_MAX_CPUS 512

struct ggml_numa_node {
    uint32_t cpus[GGML_NUMA_MAX_CPUS]; // hardware threads on this node
    uint32_t n_cpus;
};

struct ggml_numa_nodes {
    enum ggml_numa_strategy numa_strategy;
    struct ggml_numa_node nodes[GGML_NUMA_MAX_NODES];
    uint32_t n_nodes;
    uint32_t total_cpus; // hardware threads on system
    uint32_t current_node; // node on which main process is execting
#if defined(__gnu_linux__)
    cpu_set_t cpuset; // cpuset from numactl
#else
    uint32_t cpuset; // no NUMA support outside of Linux at this time. Use a portable datatype
#endif
};

//
// ggml state
//

struct ggml_state {
    struct ggml_numa_nodes numa;
};

static struct ggml_state g_state = {0};

void ggml_barrier(struct ggml_threadpool * tp) {
    int n_threads = atomic_load_explicit(&tp->n_graph, memory_order_relaxed) & GGML_THREADPOOL_N_THREADS_MASK;
    if (n_threads == 1) {
        return;
    }

#ifdef GGML_USE_OPENMP
    #pragma omp barrier
#else
    int n_passed = atomic_load_explicit(&tp->n_barrier_passed, memory_order_relaxed);

    // enter barrier (full seq-cst fence)
    int n_barrier = atomic_fetch_add_explicit(&tp->n_barrier, 1, memory_order_seq_cst);

    if (n_barrier == (n_threads - 1)) {
        // last thread
        atomic_store_explicit(&tp->n_barrier, 0, memory_order_relaxed);

        // exit barrier (full seq-cst fence)
        atomic_fetch_add_explicit(&tp->n_barrier_passed, 1, memory_order_seq_cst);
        return;
    }

    // wait for other threads
    while (atomic_load_explicit(&tp->n_barrier_passed, memory_order_relaxed) == n_passed) {
        ggml_thread_cpu_relax();
    }

    // exit barrier (full seq-cst fence)
    // TSAN doesn't support standalone fence yet, we use a dummy read-modify-write instead
    #ifdef GGML_TSAN_ENABLED
    atomic_fetch_add_explicit(&tp->n_barrier_passed, 0, memory_order_seq_cst);
    #else
    atomic_thread_fence(memory_order_seq_cst);
    #endif
#endif
}

void ggml_threadpool_chunk_set(struct ggml_threadpool * tp, int value) {
    atomic_store_explicit(&tp->current_chunk, value, memory_order_relaxed);
}

int ggml_threadpool_chunk_add(struct ggml_threadpool * tp, int value) {
    return atomic_fetch_add_explicit(&tp->current_chunk, value, memory_order_relaxed);
}

#if defined(__gnu_linux__)
static cpu_set_t ggml_get_numa_affinity(void) {
    cpu_set_t cpuset;
    pthread_t thread;
    thread = pthread_self();
    CPU_ZERO(&cpuset);
    pthread_getaffinity_np(thread, sizeof(cpu_set_t), &cpuset);
    return cpuset;
}
#else
static uint32_t ggml_get_numa_affinity(void) {
    return 0; // no NUMA support
}
#endif

void ggml_numa_init(enum ggml_numa_strategy numa_flag) {
    if (g_state.numa.n_nodes > 0) {
        fprintf(stderr, "ggml_numa_init: NUMA already initialized\n");

        return;
    }

#if defined(__gnu_linux__)
    struct stat st;
    char path[256];
    int rv;

    // set numa scheme
    g_state.numa.numa_strategy = numa_flag;

    GGML_PRINT_DEBUG("numa strategy %u\n",g_state.numa.numa_strategy);

    g_state.numa.cpuset = ggml_get_numa_affinity();

    // enumerate nodes
    while (g_state.numa.n_nodes < GGML_NUMA_MAX_NODES) {
        rv = snprintf(path, sizeof(path), "/sys/devices/system/node/node%u", g_state.numa.n_nodes);
        GGML_ASSERT(rv > 0 && (unsigned)rv < sizeof(path));
        if (stat(path, &st) != 0) { break; }
        ++g_state.numa.n_nodes;
    }

    // enumerate CPUs
    while (g_state.numa.total_cpus < GGML_NUMA_MAX_CPUS) {
        rv = snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%u", g_state.numa.total_cpus);
        GGML_ASSERT(rv > 0 && (unsigned)rv < sizeof(path));
        if (stat(path, &st) != 0) { break; }
        ++g_state.numa.total_cpus;
    }

    GGML_PRINT_DEBUG("found %u numa nodes, %u CPUs\n", g_state.numa.n_nodes, g_state.numa.total_cpus);

    // figure out which node we're on
    uint current_cpu;
    int getcpu_ret = 0;
#if __GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ > 33) || defined(__COSMOPOLITAN__)
    getcpu_ret = getcpu(&current_cpu, &g_state.numa.current_node);
#else
    // old glibc doesn't have a wrapper for this call. Fall back on direct syscall
#   if !defined(SYS_getcpu) && defined(SYS_get_cpu)
#       define SYS_getcpu SYS_get_cpu // some older glibc versions use this name
#   endif
    getcpu_ret = syscall(SYS_getcpu, &current_cpu, &g_state.numa.current_node);
#endif

    if (g_state.numa.n_nodes < 1 || g_state.numa.total_cpus < 1 || getcpu_ret != 0) {
        g_state.numa.n_nodes = 0;
        return;
    }

    GGML_PRINT_DEBUG("found our process on numa node %u, CPU %u\n", g_state.numa.current_node, current_cpu);

    for (uint32_t n = 0; n < g_state.numa.n_nodes; ++n) {
        struct ggml_numa_node * node = &g_state.numa.nodes[n];
        GGML_PRINT_DEBUG("CPUs on node %u:", n);
        node->n_cpus = 0;
        for (uint32_t c = 0; c < g_state.numa.total_cpus; ++c) {
            rv = snprintf(path, sizeof(path), "/sys/devices/system/node/node%u/cpu%u", n, c);
            GGML_ASSERT(rv > 0 && (unsigned)rv < sizeof(path));
            if (stat(path, &st) == 0) {
                node->cpus[node->n_cpus++] = c;
                GGML_PRINT_DEBUG(" %u", c);
            }
        }
        GGML_PRINT_DEBUG("\n");
    }

    if (ggml_is_numa()) {
        FILE *fptr = fopen("/proc/sys/kernel/numa_balancing", "r");
        if (fptr != NULL) {
            char buf[42];
            if (fgets(buf, sizeof(buf), fptr) && strncmp(buf, "0\n", sizeof(buf)) != 0) {
                GGML_LOG_WARN("/proc/sys/kernel/numa_balancing is enabled, this has been observed to impair performance\n");
            }
            fclose(fptr);
        }
    }
#else
    UNUSED(numa_flag);
    // TODO
#endif
}

bool ggml_is_numa(void) {
    return g_state.numa.n_nodes > 1;
}

#if defined(__ARM_ARCH)
#if defined(__aarch64__) && defined(__ARM_FEATURE_SVE)
#include <arm_sve.h>
static void ggml_init_arm_arch_features(void) {
    ggml_arm_arch_features.sve_cnt = svcntb();
}
#else
static void ggml_init_arm_arch_features(void) {}
#endif
#endif // __ARM_ARCH

#if defined(__riscv) && defined(__riscv_v)
#include <riscv_vector.h>
static void ggml_init_riscv_arch_features(void) {
    ggml_riscv_arch_features.rvv_vlen = __riscv_vlenb();
}
#else
static void ggml_init_riscv_arch_features(void) {}
#endif

struct ggml_tensor * ggml_new_i32(struct ggml_context * ctx, int32_t value) {
    GGML_ASSERT(!ggml_get_no_alloc(ctx));

    struct ggml_tensor * result = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);

    ggml_set_i32(result, value);

    return result;
}

struct ggml_tensor * ggml_new_f32(struct ggml_context * ctx, float value) {
    GGML_ASSERT(!ggml_get_no_alloc(ctx));

    struct ggml_tensor * result = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);

    ggml_set_f32(result, value);

    return result;
}

struct ggml_tensor * ggml_set_i32 (struct ggml_tensor * tensor, int32_t value) {
    const int n     = ggml_nrows(tensor);
    const int nc    = tensor->ne[0];
    const size_t n1 = tensor->nb[1];

    char * const data = tensor->data;

    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                assert(tensor->nb[0] == sizeof(int8_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_i8(nc, (int8_t *)(data + i*n1), value);
                }
            } break;
        case GGML_TYPE_I16:
            {
                assert(tensor->nb[0] == sizeof(int16_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_i16(nc, (int16_t *)(data + i*n1), value);
                }
            } break;
        case GGML_TYPE_I32:
            {
                assert(tensor->nb[0] == sizeof(int32_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_i32(nc, (int32_t *)(data + i*n1), value);
                }
            } break;
        case GGML_TYPE_F16:
            {
                assert(tensor->nb[0] == sizeof(ggml_fp16_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_f16(nc, (ggml_fp16_t *)(data + i*n1), GGML_CPU_FP32_TO_FP16(value));
                }
            } break;
        case GGML_TYPE_BF16:
            {
                assert(tensor->nb[0] == sizeof(ggml_fp16_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_bf16(nc, (ggml_bf16_t *)(data + i*n1), GGML_FP32_TO_BF16(value));
                }
            } break;
        case GGML_TYPE_F32:
            {
                assert(tensor->nb[0] == sizeof(float));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_f32(nc, (float *)(data + i*n1), value);
                }
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }

    return tensor;
}

struct ggml_tensor * ggml_set_f32(struct ggml_tensor * tensor, float value) {
    const int n     = ggml_nrows(tensor);
    const int nc    = tensor->ne[0];
    const size_t n1 = tensor->nb[1];

    char * const data = tensor->data;

    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                assert(tensor->nb[0] == sizeof(int8_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_i8(nc, (int8_t *)(data + i*n1), value);
                }
            } break;
        case GGML_TYPE_I16:
            {
                assert(tensor->nb[0] == sizeof(int16_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_i16(nc, (int16_t *)(data + i*n1), value);
                }
            } break;
        case GGML_TYPE_I32:
            {
                assert(tensor->nb[0] == sizeof(int32_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_i32(nc, (int32_t *)(data + i*n1), value);
                }
            } break;
        case GGML_TYPE_F16:
            {
                assert(tensor->nb[0] == sizeof(ggml_fp16_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_f16(nc, (ggml_fp16_t *)(data + i*n1), GGML_CPU_FP32_TO_FP16(value));
                }
            } break;
        case GGML_TYPE_BF16:
            {
                assert(tensor->nb[0] == sizeof(ggml_bf16_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_bf16(nc, (ggml_bf16_t *)(data + i*n1), GGML_FP32_TO_BF16(value));
                }
            } break;
        case GGML_TYPE_F32:
            {
                assert(tensor->nb[0] == sizeof(float));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_f32(nc, (float *)(data + i*n1), value);
                }
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }

    return tensor;
}

int32_t ggml_get_i32_1d(const struct ggml_tensor * tensor, int i) {
    if (!ggml_is_contiguous(tensor)) {
        int64_t id[4] = { 0, 0, 0, 0 };
        ggml_unravel_index(tensor, i, &id[0], &id[1], &id[2], &id[3]);
        return ggml_get_i32_nd(tensor, id[0], id[1], id[2], id[3]);
    }
    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(int8_t));
                return ((int8_t *)(tensor->data))[i];
            }
        case GGML_TYPE_I16:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(int16_t));
                return ((int16_t *)(tensor->data))[i];
            }
        case GGML_TYPE_I32:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(int32_t));
                return ((int32_t *)(tensor->data))[i];
            }
        case GGML_TYPE_F16:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(ggml_fp16_t));
                return GGML_CPU_FP16_TO_FP32(((ggml_fp16_t *)(tensor->data))[i]);
            }
        case GGML_TYPE_BF16:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(ggml_bf16_t));
                return GGML_BF16_TO_FP32(((ggml_bf16_t *)(tensor->data))[i]);
            }
        case GGML_TYPE_F32:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(float));
                return ((float *)(tensor->data))[i];
            }
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

void ggml_set_i32_1d(const struct ggml_tensor * tensor, int i, int32_t value) {
    if (!ggml_is_contiguous(tensor)) {
        int64_t id[4] = { 0, 0, 0, 0 };
        ggml_unravel_index(tensor, i, &id[0], &id[1], &id[2], &id[3]);
        ggml_set_i32_nd(tensor, id[0], id[1], id[2], id[3], value);
        return;
    }
    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(int8_t));
                ((int8_t *)(tensor->data))[i] = value;
            } break;
        case GGML_TYPE_I16:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(int16_t));
                ((int16_t *)(tensor->data))[i] = value;
            } break;
        case GGML_TYPE_I32:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(int32_t));
                ((int32_t *)(tensor->data))[i] = value;
            } break;
        case GGML_TYPE_F16:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(ggml_fp16_t));
                ((ggml_fp16_t *)(tensor->data))[i] = GGML_CPU_FP32_TO_FP16(value);
            } break;
        case GGML_TYPE_BF16:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(ggml_bf16_t));
                ((ggml_bf16_t *)(tensor->data))[i] = GGML_FP32_TO_BF16(value);
            } break;
        case GGML_TYPE_F32:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(float));
                ((float *)(tensor->data))[i] = value;
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

int32_t ggml_get_i32_nd(const struct ggml_tensor * tensor, int i0, int i1, int i2, int i3) {
    void * data   = (char *) tensor->data + i0*tensor->nb[0] + i1*tensor->nb[1] + i2*tensor->nb[2] + i3*tensor->nb[3];
    switch (tensor->type) {
        case GGML_TYPE_I8:
            return ((int8_t *) data)[0];
        case GGML_TYPE_I16:
            return ((int16_t *) data)[0];
        case GGML_TYPE_I32:
            return ((int32_t *) data)[0];
        case GGML_TYPE_F16:
            return GGML_CPU_FP16_TO_FP32(((ggml_fp16_t *) data)[0]);
        case GGML_TYPE_BF16:
            return GGML_BF16_TO_FP32(((ggml_bf16_t *) data)[0]);
        case GGML_TYPE_F32:
            return ((float *) data)[0];
        default:
            GGML_ABORT("fatal error");
    }
}

void ggml_set_i32_nd(const struct ggml_tensor * tensor, int i0, int i1, int i2, int i3, int32_t value) {
    void * data   = (char *) tensor->data + i0*tensor->nb[0] + i1*tensor->nb[1] + i2*tensor->nb[2] + i3*tensor->nb[3];
    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                ((int8_t *)(data))[0] = value;
            } break;
        case GGML_TYPE_I16:
            {
                ((int16_t *)(data))[0] = value;
            } break;
        case GGML_TYPE_I32:
            {
                ((int32_t *)(data))[0] = value;
            } break;
        case GGML_TYPE_F16:
            {
                ((ggml_fp16_t *)(data))[0] = GGML_CPU_FP32_TO_FP16(value);
            } break;
        case GGML_TYPE_BF16:
            {
                ((ggml_bf16_t *)(data))[0] = GGML_FP32_TO_BF16(value);
            } break;
        case GGML_TYPE_F32:
            {
                ((float *)(data))[0] = value;
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

float ggml_get_f32_1d(const struct ggml_tensor * tensor, int i) {
    if (!ggml_is_contiguous(tensor)) {
        int64_t id[4] = { 0, 0, 0, 0 };
        ggml_unravel_index(tensor, i, &id[0], &id[1], &id[2], &id[3]);
        return ggml_get_f32_nd(tensor, id[0], id[1], id[2], id[3]);
    }
    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                return ((int8_t *)(tensor->data))[i];
            }
        case GGML_TYPE_I16:
            {
                return ((int16_t *)(tensor->data))[i];
            }
        case GGML_TYPE_I32:
            {
                return ((int32_t *)(tensor->data))[i];
            }
        case GGML_TYPE_F16:
            {
                return GGML_CPU_FP16_TO_FP32(((ggml_fp16_t *)(tensor->data))[i]);
            }
        case GGML_TYPE_BF16:
            {
                return GGML_BF16_TO_FP32(((ggml_bf16_t *)(tensor->data))[i]);
            }
        case GGML_TYPE_F32:
            {
                return ((float *)(tensor->data))[i];
            }
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

void ggml_set_f32_1d(const struct ggml_tensor * tensor, int i, float value) {
    if (!ggml_is_contiguous(tensor)) {
        int64_t id[4] = { 0, 0, 0, 0 };
        ggml_unravel_index(tensor, i, &id[0], &id[1], &id[2], &id[3]);
        ggml_set_f32_nd(tensor, id[0], id[1], id[2], id[3], value);
        return;
    }
    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                ((int8_t *)(tensor->data))[i] = value;
            } break;
        case GGML_TYPE_I16:
            {
                ((int16_t *)(tensor->data))[i] = value;
            } break;
        case GGML_TYPE_I32:
            {
                ((int32_t *)(tensor->data))[i] = value;
            } break;
        case GGML_TYPE_F16:
            {
                ((ggml_fp16_t *)(tensor->data))[i] = GGML_CPU_FP32_TO_FP16(value);
            } break;
        case GGML_TYPE_BF16:
            {
                ((ggml_bf16_t *)(tensor->data))[i] = GGML_FP32_TO_BF16(value);
            } break;
        case GGML_TYPE_F32:
            {
                ((float *)(tensor->data))[i] = value;
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

float ggml_get_f32_nd(const struct ggml_tensor * tensor, int i0, int i1, int i2, int i3) {
    void * data   = (char *) tensor->data + i0*tensor->nb[0] + i1*tensor->nb[1] + i2*tensor->nb[2] + i3*tensor->nb[3];
    switch (tensor->type) {
        case GGML_TYPE_I8:
            return ((int8_t *) data)[0];
        case GGML_TYPE_I16:
            return ((int16_t *) data)[0];
        case GGML_TYPE_I32:
            return ((int32_t *) data)[0];
        case GGML_TYPE_F16:
            return GGML_CPU_FP16_TO_FP32(((ggml_fp16_t *) data)[0]);
        case GGML_TYPE_BF16:
            return GGML_BF16_TO_FP32(((ggml_bf16_t *) data)[0]);
        case GGML_TYPE_F32:
            return ((float *) data)[0];
        default:
            GGML_ABORT("fatal error");
    }
}

void ggml_set_f32_nd(const struct ggml_tensor * tensor, int i0, int i1, int i2, int i3, float value) {
    void * data   = (char *) tensor->data + i0*tensor->nb[0] + i1*tensor->nb[1] + i2*tensor->nb[2] + i3*tensor->nb[3];
    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                ((int8_t *)(data))[0] = value;
            } break;
        case GGML_TYPE_I16:
            {
                ((int16_t *)(data))[0] = value;
            } break;
        case GGML_TYPE_I32:
            {
                ((int32_t *)(data))[0] = value;
            } break;
        case GGML_TYPE_F16:
            {
                ((ggml_fp16_t *)(data))[0] = GGML_CPU_FP32_TO_FP16(value);
            } break;
        case GGML_TYPE_BF16:
            {
                ((ggml_bf16_t *)(data))[0] = GGML_FP32_TO_BF16(value);
            } break;
        case GGML_TYPE_F32:
            {
                ((float *)(data))[0] = value;
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

////////////////////////////////////////////////////////////////////////////////

static inline void ggml_deinterleave_f32(
        float * GGML_RESTRICT dst0,
        float * GGML_RESTRICT dst1,
        const float * GGML_RESTRICT src,
        int64_t n,
        size_t bs,
        int nrc) {
    GGML_ASSERT(nrc >= 1 && nrc <= 2);

    if (nrc == 1) {
        memcpy(dst0, src, n * sizeof(float));
        return;
    }

    for (int64_t i = 0; i < n; ++i) {
        dst0[i     ] = src[2*i + 0     ];
        dst1[i     ] = src[2*i + 1     ];
        dst0[bs + i] = src[2*i + 0 + 16];
        dst1[bs + i] = src[2*i + 1 + 16];
    }
}

// ggml_compute_forward_mul_mat

static void ggml_compute_forward_mul_mat_one_chunk(
    const struct ggml_compute_params * params,
    struct ggml_tensor * dst,
    const enum ggml_type type,
    const int64_t num_rows_per_vec_dot,
    const int64_t ir0_start,
    const int64_t ir0_end,
    const int64_t ir1_start,
    const int64_t ir1_end) {

    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    const bool src1_cont = ggml_is_contiguous(src1);

    ggml_vec_dot_t const vec_dot      = type_traits_cpu[type].vec_dot;
    enum ggml_type const vec_dot_type = type_traits_cpu[type].vec_dot_type;
    // stores a BF16 result; an F32 result is stored by ggml_deinterleave_f32
    ggml_from_float_t const from_float_dst = type_traits_cpu[dst->type].from_float;
    GGML_ASSERT(dst->type == GGML_TYPE_F32 || num_rows_per_vec_dot == 1);

    // broadcast factors
    const int64_t r2 = ne12 / ne02;
    const int64_t r3 = ne13 / ne03;

    //printf("ir0_start = %6lld, ir0_end = %6lld, ir1_start = %6lld, ir1_end = %6lld\n", ir0_start, ir0_end, ir1_start, ir1_end);

    // threads with no work simply yield (not sure if it helps)
    if (ir0_start >= ir0_end || ir1_start >= ir1_end) {
        return;
    }

    const void * wdata = (src1->type == vec_dot_type) ? src1->data : params->wdata;
    const size_t row_size = ggml_row_size(vec_dot_type, ne10);

    assert(ne12 % ne02 == 0);
    assert(ne13 % ne03 == 0);

    // block-tiling attempt
    const int64_t blck_0 = 16;
    const int64_t blck_1 = 16;

    const size_t src1_col_stride = src1_cont || src1->type != vec_dot_type ? row_size : nb11;

    // attempt to reduce false-sharing (does not seem to make a difference)
    // 16 * 2, accounting for mmla kernels
    float tmp[32];

    const int64_t nr0_split = (ir0_end - ir0_start) / num_rows_per_vec_dot; // rows per stream
    const int64_t ir0_end_split = ir0_start + nr0_split;
    const int64_t blck_0_split = blck_0 / num_rows_per_vec_dot;

    for (int64_t iir1 = ir1_start; iir1 < ir1_end; iir1 += blck_1) {
        for (int64_t iir0 = ir0_start; iir0 < ir0_end_split; iir0 += blck_0_split) {
            for (int64_t ir1 = iir1; ir1 < iir1 + blck_1 && ir1 < ir1_end; ir1 += num_rows_per_vec_dot) {
                const int64_t i13 = (ir1 / (ne12 * ne1));
                const int64_t i12 = (ir1 - i13 * ne12 * ne1) / ne1;
                const int64_t i11 = (ir1 - i13 * ne12 * ne1 - i12 * ne1);

                // broadcast src0 into src1
                const int64_t i03 = i13 / r3;
                const int64_t i02 = i12 / r2;

                const int64_t i1 = i11;
                const int64_t i2 = i12;
                const int64_t i3 = i13;

                const char * src0_row = (const char*)src0->data + (0 + i02 * nb02 + i03 * nb03);

                // desc: when src1 is not a contiguous memory block we have to calculate the offset using the strides
                //       if it is, then we have either copied the data to params->wdata and made it contiguous or we are using
                //       the original src1 data pointer, so we should index using the indices directly
                // TODO: this is a bit of a hack, we should probably have a better way to handle this
                const char * src1_col = (const char*)wdata +
                    (src1_cont || src1->type != vec_dot_type
                        ? (i11 + i12 * ne11 + i13 * ne12 * ne11) * row_size
                        : (i11 * nb11 + i12 * nb12 + i13 * nb13));
                char * dst_col = (char *) dst->data + (i1 * nb1 + i2 * nb2 + i3 * nb3);

                //for (int64_t ir0 = iir0; ir0 < iir0 + blck_0 && ir0 < ir0_end; ++ir0) {
                //    vec_dot(ne00, &dst_col[ir0], src0_row + ir0*nb01, src1_col);
                //}

                for (int64_t ir0 = iir0; ir0 < iir0 + blck_0_split && ir0 < ir0_end_split; ++ir0) {
                    vec_dot(ne00, &tmp[(ir0 - iir0) * num_rows_per_vec_dot], (num_rows_per_vec_dot > 1 ? 16 : 0), src0_row + ir0 * nb01, (num_rows_per_vec_dot > 1 ? nb01 * nr0_split : 0), src1_col, (num_rows_per_vec_dot > 1 ? src1_col_stride : 0), num_rows_per_vec_dot);
                }

                const int64_t n = MIN(iir0 + blck_0_split, ir0_end_split) - iir0;
                if (dst->type == GGML_TYPE_F32) {
                    float * dst0 = (float *) dst_col + iir0;
                    ggml_deinterleave_f32(dst0, dst0 + nr0_split, tmp, n, nb1 / nb0, num_rows_per_vec_dot);
                } else {
                    from_float_dst(tmp, dst_col + iir0 * nb0, n);
                }
            }
        }
    }
}

// aidevgenengine (piece rangekern): AIDEV_RANGEKERN=1 -- per-range K-quant matmul kernels for decode batches.
// For Q4_K / Q5_K / Q6_K / IQ4_XS weights (non-repacked layout, Q8_K activations, x86 AVX2) a chunk with at most
// GGML_CPU_AIDEV_RANGEKERN_MAX_NC activation columns is computed with one ggml_rangekern_* call per (weight-row
// range, group of columns sharing one src0 matrix) instead of one vec_dot call per (row, column); the kernel decodes
// each weight superblock once for all columns. Output is bit-identical to the vec_dot path (see the kernels in
// arch/x86/quants.c). Read once and cached; unset/0 = today's path, unchanged (rk == NULL below).
#if defined(GGML_CPU_AIDEV_RANGEKERN)
// aidevgenengine (piece isafix): forward declaration -- ggml_cpu_has_avx2()/ggml_cpu_has_fma() are
// defined later in this same file (~line 5473/5529) and this file does not include ggml-cpu.h, so a
// local extern is needed to call them from the dispatcher below (see kernel_isa_safety.md).
extern int ggml_cpu_has_avx2(void);
extern int ggml_cpu_has_fma(void);

static int ggml_aidev_rangekern_enabled(void) {
    static int v = -1;
    if (v < 0) {
        const char * e = getenv("AIDEV_RANGEKERN");
        v = e && atoi(e) ? 1 : 0;
    }
    return v;
}

// aidevgenengine: proof-of-execution logging (round 7). Two independent one-time stderr lines, each
// guarded by its own static atomic_int with a relaxed exchange (test-and-set), so after the first hit
// the steady-state cost is one predictable untaken branch per call -- no GGML_LOG_DEBUG (hidden in
// server logs by default) and no extra atomic traffic beyond the single relaxed exchange itself.
//  - the first line fires on the very first rangekern call, any nc.
//  - the second, independent, fires on the first call that covers >=2 columns -- the speed gain only
//    exists at 2-4 columns (MTP verify batches), so this is the one that proves that case occurred.
static atomic_int ggml_aidev_rangekern_logged       = 0;
static atomic_int ggml_aidev_rangekern_multi_logged = 0;
// aidevgenengine (piece isafix): one-time proof that the runtime AVX2/FMA guard below actually ran.
static atomic_int ggml_aidev_isafix_rangekern_logged = 0;

static void ggml_aidev_rangekern_log_once(enum ggml_type type, int nc) {
    if (atomic_exchange_explicit(&ggml_aidev_rangekern_logged, 1, memory_order_relaxed) == 0) {
        fprintf(stderr, "aidev: AIDEV_RANGEKERN path ran (type %s, nc=%d)\n", ggml_type_name(type), nc);
    }
    if (nc >= 2 && atomic_exchange_explicit(&ggml_aidev_rangekern_multi_logged, 1, memory_order_relaxed) == 0) {
        fprintf(stderr, "aidev: AIDEV_RANGEKERN multi-column call ran (nc=%d, type %s)\n", nc, ggml_type_name(type));
    }
}
#endif

// the per-range kernel for this weight type, or NULL (flag off, reference mode, type/arch not
// covered, or -- aidevgenengine (piece isafix) -- the running CPU lacks AVX2/FMA, which this
// single-variant -march=native build cannot otherwise detect at compile time -- this guard
// performs the runtime check the build itself skips)
static ggml_rangekern_t ggml_aidev_rangekern_get(const struct ggml_compute_params * params, enum ggml_type type) {
#if defined(GGML_CPU_AIDEV_RANGEKERN)
    if (params->use_ref || !ggml_aidev_rangekern_enabled()) {
        return NULL;
    }
    if (atomic_exchange_explicit(&ggml_aidev_isafix_rangekern_logged, 1, memory_order_relaxed) == 0) {
        fprintf(stderr, "aidev: ISAFIX RANGEKERN guard active (avx2=%d fma=%d)\n", ggml_cpu_has_avx2(), ggml_cpu_has_fma());
    }
    if (!ggml_cpu_has_avx2() || !ggml_cpu_has_fma() ||
        type_traits_cpu[type].vec_dot_type != GGML_TYPE_Q8_K) {
        return NULL;
    }
    switch (type) {
        case GGML_TYPE_Q4_K:   return ggml_rangekern_q4_K_q8_K;
        case GGML_TYPE_Q5_K:   return ggml_rangekern_q5_K_q8_K;
        case GGML_TYPE_Q6_K:   return ggml_rangekern_q6_K_q8_K;
        case GGML_TYPE_IQ4_XS: return ggml_rangekern_iq4_xs_q8_K;
        default:               return NULL;
    }
#else
    GGML_UNUSED(params);
    GGML_UNUSED(type);
    return NULL;
#endif
}

#if defined(GGML_CPU_AIDEV_RANGEKERN)
// rangekern replacement of ggml_compute_forward_mul_mat_one_chunk() for num_rows_per_vec_dot == 1 and
// ir1_end - ir1_start <= GGML_CPU_AIDEV_RANGEKERN_MAX_NC; same src0/src1/dst addressing, same output values
static void ggml_compute_forward_mul_mat_one_chunk_rk(
    const struct ggml_compute_params * params,
    struct ggml_tensor * dst,
    ggml_rangekern_t rk,
    const int64_t ir0_start,
    const int64_t ir0_end,
    const int64_t ir1_start,
    const int64_t ir1_end) {

    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    const bool src1_cont = ggml_is_contiguous(src1);

    enum ggml_type const vec_dot_type = type_traits_cpu[src0->type].vec_dot_type;

    // broadcast factors
    const int64_t r2 = ne12 / ne02;
    const int64_t r3 = ne13 / ne03;

    if (ir0_start >= ir0_end || ir1_start >= ir1_end) {
        return;
    }

    const void * wdata = (src1->type == vec_dot_type) ? src1->data : params->wdata;
    const size_t row_size = ggml_row_size(vec_dot_type, ne10);

    const int     nr = (int) (ir0_end - ir0_start);
    const char *  grp_src0 = NULL;
    const void *  ys[GGML_CPU_AIDEV_RANGEKERN_MAX_NC];
    float      *  ds[GGML_CPU_AIDEV_RANGEKERN_MAX_NC];
    int           nc = 0;

    for (int64_t ir1 = ir1_start; ir1 < ir1_end; ++ir1) {
        const int64_t i13 = (ir1 / (ne12 * ne1));
        const int64_t i12 = (ir1 - i13 * ne12 * ne1) / ne1;
        const int64_t i11 = (ir1 - i13 * ne12 * ne1 - i12 * ne1);

        // broadcast src0 into src1
        const int64_t i03 = i13 / r3;
        const int64_t i02 = i12 / r2;

        const char * src0_row = (const char *) src0->data + (0 + i02 * nb02 + i03 * nb03);

        const char * src1_col = (const char *) wdata +
            (src1_cont || src1->type != vec_dot_type
                ? (i11 + i12 * ne11 + i13 * ne12 * ne11) * row_size
                : (i11 * nb11 + i12 * nb12 + i13 * nb13));
        float * dst_col = (float *) ((char *) dst->data + (i11 * nb1 + i12 * nb2 + i13 * nb3));

        // a group shares one src0 matrix (columns of different broadcast batches go to separate calls)
        if (nc > 0 && src0_row != grp_src0) {
            rk((int) ne00, grp_src0 + ir0_start * nb01, nb01, nr, ys, ds, nc);
            nc = 0;
        }
        grp_src0 = src0_row;
        ys[nc] = src1_col;
        ds[nc] = dst_col + ir0_start;
        nc++;
    }

    if (nc > 0) {
        ggml_aidev_rangekern_log_once(src0->type, nc);
        rk((int) ne00, grp_src0 + ir0_start * nb01, nb01, nr, ys, ds, nc);
    }
}
#endif

void ggml_cpu_dot_rows(const struct ggml_compute_params * params, const struct ggml_tensor * w, int64_t r0, int64_t r1, const void * const * y, float * const * s, int nc) {
    const char * w0 = (const char *) w->data + r0*w->nb[1];
#if defined(GGML_CPU_AIDEV_RANGEKERN)
    ggml_rangekern_t const rk = ggml_aidev_rangekern_get(params, w->type);
    if (rk) {
        for (int c = 0; c < nc; c += GGML_CPU_AIDEV_RANGEKERN_MAX_NC) {
            rk((int) w->ne[0], w0, w->nb[1], (int) (r1 - r0), y + c, s + c, MIN(nc - c, GGML_CPU_AIDEV_RANGEKERN_MAX_NC));
        }
        return;
    }
#endif
    GGML_UNUSED(params);
    ggml_vec_dot_t const vec_dot = type_traits_cpu[w->type].vec_dot;
    for (int c = 0; c < nc; ++c) {
        for (int64_t r = r0; r < r1; ++r) {
            vec_dot((int) w->ne[0], &s[c][r - r0], 0, w0 + (r - r0)*w->nb[1], 0, y[c], 0, 1);
        }
    }
}

// converts n BF16 values (whole blocks of vec_dot_type) to vec_dot_type: widened directly to F32, otherwise via F32 in chunks
static void ggml_cpu_bf16_to_vec_dot_type(const ggml_bf16_t * x, void * y, int64_t n, enum ggml_type vec_dot_type) {
    if (vec_dot_type == GGML_TYPE_F32) {
        ggml_cpu_bf16_to_fp32(x, (float *) y, n);
        return;
    }

    ggml_from_float_t const from_float = type_traits_cpu[vec_dot_type].from_float;
    const int64_t bs = ggml_blck_size(vec_dot_type);

    float tmp[1024];
    const int64_t chunk = (1024/bs)*bs;
    for (int64_t i = 0; i < n; i += chunk) {
        const int64_t nc = MIN(chunk, n - i);
        ggml_cpu_bf16_to_fp32(x + i, tmp, nc);
        from_float(tmp, (char *) y + (i/bs)*ggml_type_size(vec_dot_type), nc);
    }
}

// apply the scale of a (src[2]) carried by ggml_mul_mat_ext, broadcast over dst
static void ggml_compute_forward_mul_mat_scale(
        const struct ggml_compute_params * params,
              struct ggml_tensor * dst) {
    const struct ggml_tensor * scale = dst->src[2];
    if (!scale) {
        return;
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t ne0 = dst->ne[0], ne1 = dst->ne[1], ne2 = dst->ne[2], ne3 = dst->ne[3];
    const size_t  nb1 = dst->nb[1], nb2 = dst->nb[2], nb3 = dst->nb[3];

    ggml_barrier(params->threadpool);

    const char * sd = (const char *) scale->data;
    const int64_t sne0 = scale->ne[0], sne1 = scale->ne[1], sne2 = scale->ne[2], sne3 = scale->ne[3];
    const int64_t nr = ne1 * ne2 * ne3;
    for (int64_t ir = ith; ir < nr; ir += nth) {
        const int64_t i1 = ir % ne1;
        const int64_t i2 = (ir / ne1) % ne2;
        const int64_t i3 = ir / (ne1 * ne2);
        const size_t so = (i1 % sne1)*scale->nb[1] + (i2 % sne2)*scale->nb[2] + (i3 % sne3)*scale->nb[3];
        if (dst->type == GGML_TYPE_BF16) {
            ggml_bf16_t * dp = (ggml_bf16_t *) ((char *) dst->data + i1*nb1 + i2*nb2 + i3*nb3);
            for (int64_t i0 = 0; i0 < ne0; i0++) {
                dp[i0] = GGML_FP32_TO_BF16(GGML_BF16_TO_FP32(dp[i0]) * *(const float *) (sd + (i0 % sne0)*scale->nb[0] + so));
            }
            continue;
        }
        float * dp = (float *) ((char *) dst->data + i1*nb1 + i2*nb2 + i3*nb3);
        for (int64_t i0 = 0; i0 < ne0; i0++) {
            dp[i0] *= *(const float *) (sd + (i0 % sne0)*scale->nb[0] + so);
        }
    }
}

void ggml_compute_forward_mul_mat(
        const struct ggml_compute_params * params,
              struct ggml_tensor * dst) {

    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];

    // the FWHT writes F32 only, a BF16 dst takes the general path
    const int32_t hint = ggml_get_op_params_i32(dst, 1);
    if (hint == GGML_HINT_SRC0_IS_HADAMARD && !params->use_ref && dst->type == GGML_TYPE_F32) {
        ggml_compute_forward_fwht(params, dst);
        return;
    }

    // If tiled is supported, it will execute the full op here and we return
    if (ggml_compute_forward_mul_mat_tiled(params, dst)) {
        ggml_compute_forward_mul_mat_scale(params, dst);
        return;
    }

    GGML_TENSOR_BINARY_OP_LOCALS

    const int ith = params->ith;
    const int nth = params->nth;

    enum ggml_type    const vec_dot_type     = type_traits_cpu[src0->type].vec_dot_type;
    ggml_from_float_t const from_float       = type_traits_cpu[vec_dot_type].from_float;
    int64_t           const vec_dot_num_rows = type_traits_cpu[src0->type].nrows;

    // TODO: a more efficient F16 x F16 path can be used here if ggml_prec_get_src(dst, 1) allows converting src1 to F16
    //       the code needs to be refactored to enable this (src1 is currently converted based on vec_dot_type alone)

    GGML_ASSERT(ne0 == ne01);
    GGML_ASSERT(ne1 == ne11);
    GGML_ASSERT(ne2 == ne12);
    GGML_ASSERT(ne3 == ne13);

    // we don't support permuted src0 or src1
    GGML_ASSERT(nb00 == ggml_type_size(src0->type));
    GGML_ASSERT(nb10 == ggml_type_size(src1->type));

    // dst cannot be transposed or permuted
    GGML_ASSERT(dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_BF16);
    GGML_ASSERT(nb0 == ggml_type_size(dst->type));
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    // nb01 >= nb00 - src0 is not transposed
    //   compute by src0 rows

    // TODO: extract to "extra_op"
#if GGML_USE_LLAMAFILE
    // broadcast factors
    const int64_t r2 = ne12 / ne02;
    const int64_t r3 = ne13 / ne03;

    const bool src1_cont = ggml_is_contiguous(src1);

    if (!params->use_ref && src1_cont) {
        for (int64_t i13 = 0; i13 < ne13; i13++)
            for (int64_t i12 = 0; i12 < ne12; i12++)
                if (!llamafile_sgemm(params,
                                     ne01, ne11, ne00/ggml_blck_size(src0->type),
                                     (const char *)src0->data + i12/r2*nb02 + i13/r3*nb03,
                                     nb01/ggml_type_size(src0->type),
                                     (const char *)src1->data + i12*nb12 + i13*nb13,
                                     nb11/ggml_type_size(src1->type),
                                     (char *)dst->data + i12*nb2 + i13*nb3,
                                     nb1/ggml_type_size(dst->type),
                                     src0->type,
                                     src1->type,
                                     dst->type))
                    goto UseGgmlGemm1;
        ggml_compute_forward_mul_mat_scale(params, dst);
        return;
    }
UseGgmlGemm1:;
#endif

    if (src1->type != vec_dot_type) {
        char * wdata = params->wdata;

        const size_t nbw0 = ggml_type_size(vec_dot_type);
        const size_t nbw1 = ggml_row_size(vec_dot_type, ne10);
        const size_t nbw2 = nbw1*ne11;
        const size_t nbw3 = nbw2*ne12;

        assert(params->wsize >= ne13*nbw3);
        // src1 is either packed from F32 or BF16 into vec_dot_type, or widened from F16 or BF16 into the F32 work buffer
        GGML_ASSERT(src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16 ||
                    (src1->type == GGML_TYPE_F16 && vec_dot_type == GGML_TYPE_F32));

    #if 0
        for (int64_t i13 = 0; i13 < ne13; ++i13) {
            for (int64_t i12 = 0; i12 < ne12; ++i12) {
                for (int64_t i11 = ith; i11 < ne11; i11 += nth) {
                    from_float((float *)((char *) src1->data + i13*nb13 + i12*nb12 + i11*nb11),
                               (void *)               (wdata + i13*nbw3 + i12*nbw2 + i11*nbw1),
                                ne10);
                }
            }
        }
    #else
        const int64_t bs = ggml_blck_size(vec_dot_type);

        for (int64_t i13 = 0; i13 < ne13; ++i13) {
            for (int64_t i12 = 0; i12 < ne12; ++i12) {
                for (int64_t i11 = 0; i11 < ne11; ++i11) {
                    int64_t ne10_block_start = (ith * ne10/bs) / nth;
                    int64_t ne10_block_end   = ((ith + 1) * ne10/bs) / nth;
                    const void * src1_row  = (const char *) src1->data + i13*nb13 + i12*nb12 + i11*nb11 + ne10_block_start*bs*nb10;
                    void       * wdata_row =                    wdata  + i13*nbw3 + i12*nbw2 + i11*nbw1 + ne10_block_start*nbw0;

                    const int64_t ne10_block_size = (ne10_block_end - ne10_block_start) * bs;

                    if (src1->type == GGML_TYPE_F16) {
                        ggml_cpu_fp16_to_fp32((const ggml_fp16_t *) src1_row, (float *) wdata_row, ne10_block_size);
                    } else if (src1->type == GGML_TYPE_BF16) {
                        ggml_cpu_bf16_to_vec_dot_type((const ggml_bf16_t *) src1_row, wdata_row, ne10_block_size, vec_dot_type);
                    } else {
                        from_float((const float *) src1_row, wdata_row, ne10_block_size);
                    }
                }
            }
        }
    #endif
    }

    if (ith == 0) {
        // Every thread starts at ith, so the first unprocessed chunk is nth.  This save a bit of coordination right at the start.
        atomic_store_explicit(&params->threadpool->current_chunk, nth, memory_order_relaxed);
    }

    ggml_barrier(params->threadpool);

#if GGML_USE_LLAMAFILE
    if (!params->use_ref && src1->type != vec_dot_type) {
        const void* wdata = (src1->type == vec_dot_type) ? src1->data : params->wdata;
        const size_t row_size = ggml_row_size(vec_dot_type, ne10);

        for (int64_t i13 = 0; i13 < ne13; i13++)
            for (int64_t i12 = 0; i12 < ne12; i12++)
                if (!llamafile_sgemm(params,
                                     ne01, ne11, ne00/ggml_blck_size(src0->type),
                                     (const char *)src0->data + i12/r2*nb02 + i13/r3*nb03,
                                     nb01/ggml_type_size(src0->type),
                                     (const char *)wdata + (i12*ne11 + i13*ne12*ne11)*row_size,
                                     row_size/ggml_type_size(vec_dot_type),
                                     (char *)dst->data + i12*nb2 + i13*nb3,
                                     nb1/ggml_type_size(dst->type),
                                     src0->type,
                                     vec_dot_type,
                                     dst->type))
                    goto UseGgmlGemm2;
        ggml_compute_forward_mul_mat_scale(params, dst);
        return;
    }
UseGgmlGemm2:;
#endif

    // This is the size of the first dimension of the result, so we can iterate that way. (see the ASSERT above, these are the same numbers)
    const int64_t nr0 = ne0;

    // This is the size of the rest of the dimensions of the result
    const int64_t nr1 = ne1 * ne2 * ne3;

    // Now select a reasonable chunk size.
    int chunk_size = 16;

    // We need to step up the size if it's small
    if (nr0 == 1 || nr1 == 1) {
#if defined(__s390x__)
        chunk_size = 1024;
#else
        chunk_size = 64;
#endif
    }

    // aidevgenengine (piece rangekern): NULL unless AIDEV_RANGEKERN=1 and the type has a per-range kernel. When the
    // whole op is a decode batch (<= GGML_CPU_AIDEV_RANGEKERN_MAX_NC columns) every chunk goes to the per-range
    // kernel, so use the larger single-column chunk size for it too (fewer, longer row ranges per call; the work
    // split only decides which thread computes which output element, never how an element is computed)
    ggml_rangekern_t const rk = ggml_aidev_rangekern_get(params, src0->type);
    GGML_UNUSED(rk);
#if defined(GGML_CPU_AIDEV_RANGEKERN)
    if (rk && nr1 <= GGML_CPU_AIDEV_RANGEKERN_MAX_NC && vec_dot_num_rows == 1) {
        chunk_size = 64;
    }
#endif

    // distribute the work across the inner or outer loop based on which one is larger
    // The number of chunks in the 0/1 dim.
    // CEIL(nr0/chunk_size)
    int64_t nchunk0 = (nr0 + chunk_size - 1) / chunk_size;
    int64_t nchunk1 = (nr1 + chunk_size - 1) / chunk_size;

    // If the chunking is poor for the number of threads on this setup, scrap the whole plan.  Re-chunk it by thread.
    //   Also, chunking by thread was measured to have perform better on NUMA systems.  See https://github.com/ggml-org/llama.cpp/pull/6915
    //   In theory, chunking should be just as useful on NUMA and non NUMA systems, but testing disagreed with that.
    if (nchunk0 * nchunk1 < nth * 4 || ggml_is_numa()) {
        // distribute the thread work across the inner or outer loop based on which one is larger
        nchunk0 = nr0 > nr1 ? nth : 1; // parallelize by src0 rows
        nchunk1 = nr0 > nr1 ? 1 : nth; // parallelize by src1 rows
    }

    // The number of elements in each chunk
    const int64_t dr0 = GGML_PAD((nr0 + nchunk0 - 1) / nchunk0, vec_dot_num_rows);
    const int64_t dr1 = GGML_PAD((nr1 + nchunk1 - 1) / nchunk1, vec_dot_num_rows);

    // The first chunk comes from our thread_id, the rest will get auto-assigned.
    int current_chunk = ith;

    while (current_chunk < nchunk0 * nchunk1) {
        const int64_t ith0 = current_chunk % nchunk0;
        const int64_t ith1 = current_chunk / nchunk0;

        const int64_t ir0_start = dr0 * ith0;
        const int64_t ir0_end = MIN(ir0_start + dr0, nr0);

        const int64_t ir1_start = dr1 * ith1;
        const int64_t ir1_end = MIN(ir1_start + dr1, nr1);

        // dot kernels can handle 1 row and col at a time, but mmla kernels can process 2 rows and cols
        int64_t num_rows_per_vec_dot = vec_dot_num_rows;

        // these checks are needed to avoid crossing dim1 boundaries
        // can be optimized, but the logic would become more complicated, so keeping it like this for simplicity
        if ((nr0 % 2 != 0) || (ne11 % 2 != 0) || ((ir0_end - ir0_start) % 2 != 0) || ((ir1_end - ir1_start) % 2 != 0)) {
            num_rows_per_vec_dot = 1;
        }
        // the 2-row (mmla) store de-interleaves F32 values, a BF16 dst is stored one row at a time
        if (dst->type != GGML_TYPE_F32) {
            num_rows_per_vec_dot = 1;
        }
#if defined(GGML_CPU_AIDEV_RANGEKERN)
        // the range kernel writes F32 only
        if (rk && num_rows_per_vec_dot == 1 && dst->type == GGML_TYPE_F32 && ir1_end - ir1_start <= GGML_CPU_AIDEV_RANGEKERN_MAX_NC) {
            ggml_compute_forward_mul_mat_one_chunk_rk(params, dst, rk, ir0_start, ir0_end, ir1_start, ir1_end);
        } else
#endif
        ggml_compute_forward_mul_mat_one_chunk(params, dst, src0->type, num_rows_per_vec_dot, ir0_start, ir0_end, ir1_start, ir1_end);

        if (nth >= nchunk0 * nchunk1) {
            break;
        }

        current_chunk = atomic_fetch_add_explicit(&params->threadpool->current_chunk, 1, memory_order_relaxed);
    }

    ggml_compute_forward_mul_mat_scale(params, dst);
}

// ggml_compute_forward_mul_mat_id

#define MMID_MATRIX_ROW(row_id, i1) matrix_rows[(row_id)*ids->ne[0]*ids->ne[1] + (i1)]

struct mmid_row_mapping {
    int32_t i1;
    int32_t i2;
};

static void ggml_compute_forward_mul_mat_id_one_chunk(
    struct ggml_tensor * dst,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * ids,
    const int64_t cur_a,
    const int64_t ir0_start,
    const int64_t ir0_end,
    const int64_t ir1_start,
    const int64_t ir1_end,
    const char * src0_cur,
    const struct mmid_row_mapping * matrix_rows,
    const size_t row_size,
    const bool src1_cont,
    const void * wdata) {

    GGML_TENSOR_BINARY_OP_LOCALS

    const enum ggml_type type = src0->type;

    ggml_vec_dot_t const vec_dot      = type_traits_cpu[type].vec_dot;
    enum ggml_type const vec_dot_type = type_traits_cpu[type].vec_dot_type;
    // stores the result: F32 is copied, BF16 is rounded
    ggml_from_float_t const from_float_dst = type_traits_cpu[dst->type].from_float;

    const int64_t blck_0 = 16;
    const int64_t blck_1 = 16;

    float tmp[16];

    for (int64_t iir1 = ir1_start; iir1 < ir1_end; iir1 += blck_1) {
        for (int64_t iir0 = ir0_start; iir0 < ir0_end; iir0 += blck_0) {
            for (int64_t ir1 = iir1; ir1 < iir1 + blck_1 && ir1 < ir1_end; ++ir1) {
                const int64_t _i12 = ir1; // logical row index for this expert

                struct mmid_row_mapping row_mapping = MMID_MATRIX_ROW(cur_a, _i12);
                const int id       = row_mapping.i1; // selected expert index

                const int64_t  i11 = id % ne11;
                const int64_t  i12 = row_mapping.i2; // row index in src1

                const int64_t  i1 = id;  // selected expert index
                const int64_t  i2 = i12; // row

                // desc: when src1 is not a contiguous memory block we have to calculate the offset using the strides
                //       if it is, then we have either copied the data to params->wdata and made it contiguous or we are using
                //       the original src1 data pointer, so we should index using the indices directly
                // TODO: this is a bit of a hack, we should probably have a better way to handle this
                const char * src1_col = (const char *) wdata +
                    (src1_cont || src1->type != vec_dot_type
                    ? (i11      + i12*ne11)*row_size
                    : (i11*nb11 + i12*nb12));

                char * dst_col = (char *) dst->data + (i1*nb1 + i2*nb2);

                for (int64_t ir0 = iir0; ir0 < iir0 + blck_0 && ir0 < ir0_end; ++ir0) {
                    vec_dot(ne00, &tmp[ir0 - iir0], 0, src0_cur + ir0*nb01, 0, src1_col, 0, 1);
                }

                from_float_dst(tmp, dst_col + iir0*nb0, MIN(iir0 + blck_0, ir0_end) - iir0);
            }
        }
    }
}

#if defined(GGML_CPU_AIDEV_RANGEKERN)
// aidevgenengine (piece rangekern): rangekern replacement of ggml_compute_forward_mul_mat_id_one_chunk() for
// ir1_end - ir1_start <= GGML_CPU_AIDEV_RANGEKERN_MAX_NC rows of expert cur_a; same addressing, same output values.
// All columns share the expert matrix src0_cur, so the whole chunk is one kernel call.
static void ggml_compute_forward_mul_mat_id_one_chunk_rk(
    struct ggml_tensor * dst,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * ids,
    ggml_rangekern_t rk,
    const int64_t cur_a,
    const int64_t ir0_start,
    const int64_t ir0_end,
    const int64_t ir1_start,
    const int64_t ir1_end,
    const char * src0_cur,
    const struct mmid_row_mapping * matrix_rows,
    const size_t row_size,
    const bool src1_cont,
    const void * wdata) {

    GGML_TENSOR_BINARY_OP_LOCALS

    enum ggml_type const vec_dot_type = type_traits_cpu[src0->type].vec_dot_type;

    if (ir0_start >= ir0_end || ir1_start >= ir1_end) {
        return;
    }

    const void * ys[GGML_CPU_AIDEV_RANGEKERN_MAX_NC];
    float      * ds[GGML_CPU_AIDEV_RANGEKERN_MAX_NC];
    int          nc = 0;

    for (int64_t ir1 = ir1_start; ir1 < ir1_end; ++ir1) {
        const int64_t _i12 = ir1; // logical row index for this expert

        struct mmid_row_mapping row_mapping = MMID_MATRIX_ROW(cur_a, _i12);
        const int id       = row_mapping.i1; // selected expert index

        const int64_t  i11 = id % ne11;
        const int64_t  i12 = row_mapping.i2; // row index in src1

        const int64_t  i1 = id;  // selected expert index
        const int64_t  i2 = i12; // row

        const char * src1_col = (const char *) wdata +
            (src1_cont || src1->type != vec_dot_type
            ? (i11      + i12*ne11)*row_size
            : (i11*nb11 + i12*nb12));

        float * dst_col = (float *) ((char *) dst->data + (i1*nb1 + i2*nb2));

        GGML_ASSERT(nc < GGML_CPU_AIDEV_RANGEKERN_MAX_NC);
        ys[nc] = src1_col;
        ds[nc] = dst_col + ir0_start;
        nc++;
    }

    ggml_aidev_rangekern_log_once(src0->type, nc);
    rk((int) ne00, src0_cur + ir0_start*nb01, nb01, (int) (ir0_end - ir0_start), ys, ds, nc);
}
#endif

static void * incr_ptr_aligned(void ** p, size_t size, size_t align) {

    void * ptr = *p;
    ptr = (void *) GGML_PAD((uintptr_t) ptr, align);
    *p = (void *) ((char *) ptr + size);
    return ptr;
}

// apply the scale of as (src[3]) carried by ggml_mul_mat_id_ext: per-tensor [1],
// per-expert [n_expert] or per-channel-per-expert [n_out, n_expert], indexed via ids
static void ggml_compute_forward_mul_mat_id_scale(
        const struct ggml_compute_params * params,
              struct ggml_tensor * dst) {
    const struct ggml_tensor * scale = dst->src[3];
    if (!scale) {
        return;
    }

    const struct ggml_tensor * ids = dst->src[2];

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t ne0 = dst->ne[0], ne1 = dst->ne[1], ne2 = dst->ne[2];
    const int64_t ne02 = dst->src[0]->ne[2];
    const size_t  nb1 = dst->nb[1], nb2 = dst->nb[2];

    ggml_barrier(params->threadpool);

    const char * sd = (const char *) scale->data;
    const bool per_ch_exp = scale->ne[0] == ne0 && scale->ne[1] == ne02;
    const bool per_expert = ggml_nelements(scale) == ne02;
    const int64_t nr = ne1 * ne2;
    for (int64_t ir = ith; ir < nr; ir += nth) {
        const int64_t i1 = ir % ne1;
        const int64_t i2 = ir / ne1;
        const int32_t expert = *(const int32_t *) ((const char *) ids->data + i1*ids->nb[0] + i2*ids->nb[1]);
        if (expert < 0) {
            continue;
        }
        if (dst->type == GGML_TYPE_BF16) {
            ggml_bf16_t * dp = (ggml_bf16_t *) ((char *) dst->data + i1*nb1 + i2*nb2);
            for (int64_t i0 = 0; i0 < ne0; i0++) {
                const float s = *(const float *) (sd + (per_ch_exp ? expert*scale->nb[1] + i0*scale->nb[0] : per_expert ? expert*scale->nb[0] : 0));
                dp[i0] = GGML_FP32_TO_BF16(GGML_BF16_TO_FP32(dp[i0]) * s);
            }
            continue;
        }
        float * dp = (float *) ((char *) dst->data + i1*nb1 + i2*nb2);
        if (per_ch_exp) {
            const char * sp = sd + expert*scale->nb[1];
            for (int64_t i0 = 0; i0 < ne0; i0++) {
                dp[i0] *= *(const float *) (sp + i0*scale->nb[0]);
            }
        } else {
            const float s = *(const float *) (sd + (per_expert ? expert*scale->nb[0] : 0));
            for (int64_t i0 = 0; i0 < ne0; i0++) {
                dp[i0] *= s;
            }
        }
    }
}

// aidevgenengine: AIDEV_EXPERT_CHUNK -- global (expert, row-chunk) work queue for
// ggml_compute_forward_mul_mat_id(), modeled on ik_llama.cpp's GGML_EXPERT_CHUNKING
// (ggml/src/ggml.c ~19614-19689, MIT). ik's version dispatches each chunk into its own
// iqk_mul_mat_moe microkernel library (not linked into this engine); what we take from it is
// the *scheduling* idea -- one global queue of (expert, row-chunk) units served by a single
// shared atomic counter, so any thread can pick up the next unit from ANY active expert,
// instead of each expert's work being split statically 1/nth-per-thread (today's fallback
// below when nchunk0*nchunk1 < nth*4, which is the common case at decode batch size 1-2: with
// only 8 experts active and 1-2 tokens per expert, every expert's chunk count collapses to
// exactly nth chunks assigned one-for-one to thread ids, so a thread that is slow on one
// expert cannot be helped by a thread that finished its own chunk early -- the fast thread
// just moves on to its own static share of the next expert instead).
//
// Exactness: this is pure scheduling. Every chunk's (ir0_start, ir0_end, ir1_start, ir1_end)
// is computed by ggml_mul_mat_id_chunk_plan() below, the IDENTICAL formula the existing
// per-expert fallback uses (same chunk_size/nchunk0/nchunk1/dr0/dr1, same disable_chunking
// NUMA check), so ggml_compute_forward_mul_mat_id_one_chunk() is called with exactly the same
// arguments -- same vec_dot calls, same inputs, same per-output accumulation (a single
// vec_dot call per output element; there is no cross-chunk partial-sum accumulation to
// reorder) -- either way. Only which thread executes which chunk, and when, changes.
static int ggml_aidev_expert_chunk_enabled(void) {
    static int v = -1;
    if (v < 0) {
        const char * e = getenv("AIDEV_EXPERT_CHUNK");
        v = e && atoi(e) ? 1 : 0;
    }
    return v != 0;
}

// aidevgenengine: proof-of-execution logging (round 7). One-time stderr line, fired the first time
// the phase-2 global queue (below) actually dispatches a chunk to a thread -- i.e. total_chunks > 0
// and some thread drew a valid chunk_id from the shared counter. Guarded by a static atomic_int with
// a relaxed exchange (test-and-set): one predictable branch per dispatch after the first.
static atomic_int ggml_aidev_expert_chunk_logged = 0;

static void ggml_aidev_expert_chunk_log_once(int64_t total_chunks) {
    if (atomic_exchange_explicit(&ggml_aidev_expert_chunk_logged, 1, memory_order_relaxed) == 0) {
        fprintf(stderr, "aidev: AIDEV_EXPERT_CHUNK path ran (total_chunks=%" PRId64 ")\n", total_chunks);
    }
}

// Factored out of ggml_compute_forward_mul_mat_id()'s per-expert fallback below so the
// global queue (which needs the same formula twice: once to size the queue, once to
// re-derive a drawn chunk's bounds) can't drift from it. nr0 is ne01 (the same for every
// expert); nr1 is the expert's routed-row count (matrix_row_counts[cur_a]).
static void ggml_mul_mat_id_chunk_plan(
        int64_t nr0, int64_t nr1, int nth, bool disable_chunking,
        int64_t * nchunk0, int64_t * nchunk1, int64_t * dr0, int64_t * dr1) {
    int chunk_size = 16;
    if (nr0 == 1 || nr1 == 1) {
        chunk_size = 64;
    }

    int64_t nc0 = (nr0 + chunk_size - 1) / chunk_size;
    int64_t nc1 = (nr1 + chunk_size - 1) / chunk_size;

    if (nc0 * nc1 < nth * 4 || disable_chunking) {
        nc0 = nr0 > nr1 ? nth : 1;
        nc1 = nr0 > nr1 ? 1 : nth;
    }

    *nchunk0 = nc0;
    *nchunk1 = nc1;
    *dr0 = (nr0 + nc0 - 1) / nc0;
    *dr1 = (nr1 + nc1 - 1) / nc1;
}

static void ggml_compute_forward_mul_mat_id(
        const struct ggml_compute_params * params,
              struct ggml_tensor * dst) {

    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    const struct ggml_tensor * ids = dst->src[2];

    GGML_TENSOR_BINARY_OP_LOCALS

    const int ith = params->ith;
    const int nth = params->nth;

    const enum ggml_type type = src0->type;

    const bool src1_cont = ggml_is_contiguous(src1);

    enum ggml_type    const vec_dot_type = type_traits_cpu[type].vec_dot_type;
    ggml_from_float_t const from_float   = type_traits_cpu[vec_dot_type].from_float;

    // TODO: a more efficient F16 x F16 path can be used here if ggml_prec_get_src(dst, 1) allows converting src1 to F16
    //       the code needs to be refactored to enable this (src1 is currently converted based on vec_dot_type alone)

    // we don't support permuted src0 or src1
    GGML_ASSERT(nb00 == ggml_type_size(type));
    GGML_ASSERT(nb10 == ggml_type_size(src1->type));

    // dst cannot be transposed or permuted
    GGML_ASSERT(dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_BF16);
    GGML_ASSERT(nb0 == ggml_type_size(dst->type));
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    // row groups
    const int n_ids = ids->ne[0]; // n_expert_used
    const int n_as  = ne02;       // n_expert

    void * wdata_cur = params->wdata;

    if (src1->type != vec_dot_type) {
        incr_ptr_aligned(&wdata_cur, ggml_row_size(vec_dot_type, ggml_nelements(src1)), sizeof(int64_t));
    }

    int64_t * matrix_row_counts = // [n_as]
        incr_ptr_aligned(&wdata_cur, n_as*sizeof(int64_t), sizeof(int64_t));

    struct mmid_row_mapping * matrix_rows = // [n_as][ids->ne[0]*ids->ne[1]]
        incr_ptr_aligned(&wdata_cur, n_as*ids->ne[0]*ids->ne[1]*sizeof(struct mmid_row_mapping), sizeof(int64_t));

    char (*atomic_current_chunk)[CACHE_LINE_SIZE] = // [n_as]
        incr_ptr_aligned(&wdata_cur, CACHE_LINE_SIZE * n_as, CACHE_LINE_SIZE);

    // aidevgenengine: AIDEV_EXPERT_CHUNK global queue counter -- one shared atomic_int,
    // cache-line padded like atomic_current_chunk above so it doesn't share a line with
    // other threads' writes. Reserved unconditionally (one extra cache line per
    // MUL_MAT_ID node, negligible) so wsize doesn't depend on the env var's runtime value.
    char * global_chunk_ctr_mem = incr_ptr_aligned(&wdata_cur, CACHE_LINE_SIZE, CACHE_LINE_SIZE);

    // Tiled matmul (see tiled.h); per-thread work buffers, 0 bytes when disabled. The
    // reservation is unconditional, the per expert eligibility is decided at dispatch time
    char * tiled_scratch = incr_ptr_aligned(&wdata_cur, ggml_tiled_wdata_size(nth, dst), 64);

    GGML_ASSERT(params->wsize >= (size_t)((char *) wdata_cur - (char *) params->wdata));

    if (src1->type != vec_dot_type) {
        char * wdata = params->wdata;

        const size_t nbw0 = ggml_type_size(vec_dot_type);
        const size_t nbw1 = ggml_row_size(vec_dot_type, ne10);
        const size_t nbw2 = nbw1*ne11;
        const size_t nbw3 = nbw2*ne12;

        assert(params->wsize >= ne13*nbw3);
        GGML_ASSERT(src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);

#if 0
        for (int64_t i13 = 0; i13 < ne13; ++i13) {
            for (int64_t i12 = ith; i12 < ne12; i12 += nth) {
                for (int64_t i11 = 0; i11 < ne11; ++i11) {
                    from_float((float *)((char *) src1->data + i13*nb13 + i12*nb12 + i11*nb11),
                               (void *)               (wdata + i13*nbw3 + i12*nbw2 + i11*nbw1),
                               ne10);
                }
            }
        }
#else
        for (int64_t i13 = 0; i13 < ne13; ++i13) {
            for (int64_t i12 = 0; i12 < ne12; ++i12) {
                for (int64_t i11 = 0; i11 < ne11; ++i11) {
                    size_t bs = ggml_blck_size(vec_dot_type);
                    int64_t ne10_block_start = (ith * ne10/bs) / nth;
                    int64_t ne10_block_end   = ((ith + 1) * ne10/bs) / nth;
                    const void * src1_row  = (const char *) src1->data + i13*nb13 + i12*nb12 + i11*nb11 + ne10_block_start*bs*nb10;
                    void       * wdata_row =                    wdata  + i13*nbw3 + i12*nbw2 + i11*nbw1 + ne10_block_start*nbw0;
                    if (src1->type == GGML_TYPE_BF16) {
                        ggml_cpu_bf16_to_vec_dot_type((const ggml_bf16_t *) src1_row, wdata_row, (ne10_block_end - ne10_block_start) * bs, vec_dot_type);
                    } else {
                        from_float((const float *) src1_row, wdata_row, (ne10_block_end - ne10_block_start) * bs);
                    }
                }
            }
        }
#endif
    }

    if (ith == 0) {
        // initialize matrix_row_counts
        memset(matrix_row_counts, 0, n_as*sizeof(int64_t));

        // group rows by src0 matrix
        for (int64_t iid1 = 0; iid1 < ids->ne[1]; ++iid1) {
            for (int id = 0; id < n_ids; ++id) {
                const int32_t i02 = *(const int32_t *) ((const char *) ids->data + iid1*ids->nb[1] + id*ids->nb[0]);

                GGML_ASSERT(i02 == -1 || (i02 >= 0 && i02 < n_as));

                if (i02 == -1) {
                    memset((char *) dst->data + id*nb1 + iid1*nb2, 0, ne0*nb0);
                    continue;
                }

                MMID_MATRIX_ROW(i02, matrix_row_counts[i02]) = (struct mmid_row_mapping) {id, iid1};
                matrix_row_counts[i02] += 1;
            }
        }
    }

    // reset current_chunk
    for (int cur_a = ith; cur_a < n_as; cur_a += nth) {
        atomic_int * current_chunk_ctr = (atomic_int *)(atomic_current_chunk + cur_a);
        *current_chunk_ctr = nth;
    }

    if (ith == 0) {
        *(atomic_int *) global_chunk_ctr_mem = nth;
    }

    ggml_barrier(params->threadpool);

    // AIDEV_EXPERT_CHUNK (see the comment above ggml_aidev_expert_chunk_enabled()): which
    // experts the tiled path already fully handled, needed below to size/walk the global
    // queue without calling ggml_compute_forward_mul_mat_id_tiled() a second time (it would
    // recompute, and rewrite, that expert's output -- harmless since deterministic, but it
    // would double the work). tiled()'s true/false decision is a deterministic function of
    // (cne1, src0/src1 type, params->use_ref), so every thread computes the same values here
    // independently; no extra barrier or shared storage is needed for it.
    // MSVC has no variable-length arrays (cl.exe rejected `bool tiled_done[n_as]`), so the flags live in
    // a fixed array; a model with more experts than this simply keeps today's per-expert path.
    enum { AIDEV_EXPERT_CHUNK_MAX_AS = 1024 };
    const int aidev_expert_chunk = ggml_aidev_expert_chunk_enabled() && n_as <= AIDEV_EXPERT_CHUNK_MAX_AS;
    bool tiled_done[AIDEV_EXPERT_CHUNK_MAX_AS];
    // aidevgenengine (piece rangekern): NULL unless AIDEV_RANGEKERN=1 and the type has a per-range kernel
    ggml_rangekern_t const rk = ggml_aidev_rangekern_get(params, type);
    GGML_UNUSED(rk);

    for (int cur_a = 0; cur_a < n_as; ++cur_a) {
        const int64_t cne1 = matrix_row_counts[cur_a];
        if (aidev_expert_chunk) {
            tiled_done[cur_a] = false;
        }

        if (cne1 == 0) {
            continue;
        }

        // tiled takes over if profitable for this expert (see tiled.h)
        if (ggml_compute_forward_mul_mat_id_tiled(params, dst, cur_a, cne1, (const int32_t *) &MMID_MATRIX_ROW(cur_a, 0), tiled_scratch)) {
            if (aidev_expert_chunk) {
                tiled_done[cur_a] = true;
            }
            continue;
        }

        if (aidev_expert_chunk) {
            // deferred to the global queue after this loop
            continue;
        }

        const char * src0_cur = (const char *) src0->data + cur_a * nb02;
        const void * wdata = (src1->type == vec_dot_type) ? src1->data : params->wdata;
        const size_t row_size = ggml_row_size(vec_dot_type, ne10);

        const int64_t nr0 = ne01;
        const int64_t nr1 = cne1;

        int chunk_size = 16;
        if (nr0 == 1 || nr1 == 1) {
            chunk_size = 64;
        }
#if defined(GGML_CPU_AIDEV_RANGEKERN)
        // aidevgenengine (piece rangekern): same reasoning as in ggml_compute_forward_mul_mat(). NOT done in the fused
        // up/gate op below: there the 16-row swiglu blocks follow the chunk boundaries, and ggml_vec_swiglu_f32 rounds
        // its SIMD body and scalar tail differently, so its chunking must stay as it is
        if (rk && nr1 <= GGML_CPU_AIDEV_RANGEKERN_MAX_NC) {
            chunk_size = 64;
        }
#endif

        // disable for NUMA
        const bool disable_chunking = ggml_is_numa();

        int64_t nchunk0 = (nr0 + chunk_size - 1) / chunk_size;
        int64_t nchunk1 = (nr1 + chunk_size - 1) / chunk_size;

        if (nchunk0 * nchunk1 < nth * 4 || disable_chunking) {
            nchunk0 = nr0 > nr1 ? nth : 1;
            nchunk1 = nr0 > nr1 ? 1 : nth;
        }

        const int64_t dr0 = (nr0 + nchunk0 - 1) / nchunk0;
        const int64_t dr1 = (nr1 + nchunk1 - 1) / nchunk1;

        int current_chunk = ith;

        atomic_int * current_chunk_ctr = (atomic_int *)(atomic_current_chunk + cur_a);

        while (current_chunk < nchunk0 * nchunk1) {
            const int64_t ith0 = current_chunk % nchunk0;
            const int64_t ith1 = current_chunk / nchunk0;

            const int64_t ir0_start = dr0 * ith0;
            const int64_t ir0_end = MIN(ir0_start + dr0, nr0);

            const int64_t ir1_start = dr1 * ith1;
            const int64_t ir1_end = MIN(ir1_start + dr1, nr1);

#if defined(GGML_CPU_AIDEV_RANGEKERN)
            if (rk && ir1_end - ir1_start <= GGML_CPU_AIDEV_RANGEKERN_MAX_NC) {
                ggml_compute_forward_mul_mat_id_one_chunk_rk(
                    dst, src0, src1, ids, rk, cur_a,
                    ir0_start, ir0_end, ir1_start, ir1_end,
                    src0_cur, matrix_rows, row_size, src1_cont, wdata
                );
            } else
#endif
            ggml_compute_forward_mul_mat_id_one_chunk(
                dst, src0, src1, ids, cur_a,
                ir0_start, ir0_end, ir1_start, ir1_end,
                src0_cur, matrix_rows, row_size, src1_cont, wdata
            );

            if (nth >= nchunk0 * nchunk1) {
                break;
            }

            current_chunk = atomic_fetch_add_explicit(current_chunk_ctr, 1, memory_order_relaxed);
        }
    }

    if (aidev_expert_chunk) {
        // AIDEV_EXPERT_CHUNK phase 2: flatten every active, non-tiled expert's
        // (nchunk0 x nchunk1) chunks (same ggml_mul_mat_id_chunk_plan() as the fallback
        // above) into one global queue, served by a single shared atomic counter.
        const bool disable_chunking = ggml_is_numa();
        const void * wdata_mm    = (src1->type == vec_dot_type) ? src1->data : params->wdata;
        const size_t row_size_mm = ggml_row_size(vec_dot_type, ne10);

        int64_t total_chunks = 0;
        for (int a = 0; a < n_as; ++a) {
            const int64_t cne1_a = matrix_row_counts[a];
            if (cne1_a == 0 || tiled_done[a]) {
                continue;
            }
            int64_t nc0, nc1, d0, d1;
            ggml_mul_mat_id_chunk_plan(ne01, cne1_a, nth, disable_chunking, &nc0, &nc1, &d0, &d1);
            total_chunks += nc0 * nc1;
        }

        atomic_int * global_chunk_ctr = (atomic_int *) global_chunk_ctr_mem;
        int64_t chunk_id = ith;

        while (chunk_id < total_chunks) {
            // Map the global chunk id to (expert, local chunk index): linear scan over the
            // (typically <= n_expert_used, worst case n_as) active experts. Cheap relative to
            // the matmul work it's about to dispatch; see ik's reference, which does the same
            // kind of scan for the same reason.
            int64_t acc = 0;
            int cur_a = -1;
            int64_t local_chunk = 0;
            // nchunk1 isn't needed below: ith1's ir1 bounds only need dr1/nr1, not the
            // expert's chunk-grid width in the nr1 direction.
            int64_t nchunk0 = 0, dr0 = 0, dr1 = 0;

            for (int a = 0; a < n_as; ++a) {
                const int64_t cne1_a = matrix_row_counts[a];
                if (cne1_a == 0 || tiled_done[a]) {
                    continue;
                }
                int64_t nc0, nc1, d0, d1;
                ggml_mul_mat_id_chunk_plan(ne01, cne1_a, nth, disable_chunking, &nc0, &nc1, &d0, &d1);
                const int64_t chunks_a = nc0 * nc1;
                if (chunk_id < acc + chunks_a) {
                    cur_a = a;
                    local_chunk = chunk_id - acc;
                    nchunk0 = nc0; dr0 = d0; dr1 = d1;
                    break;
                }
                acc += chunks_a;
            }

            if (cur_a < 0) {
                // total_chunks accounting above guarantees a match; defensive only.
                break;
            }

            ggml_aidev_expert_chunk_log_once(total_chunks);

            const int64_t nr1 = matrix_row_counts[cur_a];

            const int64_t ith0 = local_chunk % nchunk0;
            const int64_t ith1 = local_chunk / nchunk0;

            const int64_t ir0_start = dr0 * ith0;
            const int64_t ir0_end   = MIN(ir0_start + dr0, ne01);

            const int64_t ir1_start = dr1 * ith1;
            const int64_t ir1_end   = MIN(ir1_start + dr1, nr1);

            const char * src0_cur = (const char *) src0->data + cur_a * nb02;

            ggml_compute_forward_mul_mat_id_one_chunk(
                dst, src0, src1, ids, cur_a,
                ir0_start, ir0_end, ir1_start, ir1_end,
                src0_cur, matrix_rows, row_size_mm, src1_cont, wdata_mm
            );

            chunk_id = atomic_fetch_add_explicit(global_chunk_ctr, 1, memory_order_relaxed);
        }
    }

    ggml_compute_forward_mul_mat_id_scale(params, dst);
}

// ggml_compute_forward_moe_fused_up_gate (GGML_OP_MOE_FUSED_UP_GATE, AIDEV_FUSED_MOE, piece K3)
//
// aidevgenengine: ported from ik_llama.cpp ggml/src/ggml.c ggml_compute_forward_mul_mat_id_up_gate()
// ~:19820-20065 (MIT). Changed: reimplemented on this engine's own type_traits_cpu vec_dot/from_float
// (the iqk_mul_mat.cpp microkernel library -- ik's mul_mat_up_gate_NxM batching -- is not linked in; this
// instead mirrors ggml_compute_forward_mul_mat_id()/ggml_compute_forward_mul_mat_id_one_chunk() directly
// above, reusing their mmid_row_mapping/MMID_MATRIX_ROW/incr_ptr_aligned helpers), dropped the LoRA-bias,
// SITU activation and expert-chunking parameters ik's op also carries (qwen4exp needs plain SiLU and no
// LoRA), and -- unlike ggml_compute_forward_mul_mat_id() -- NEVER calls the "tiled" fast path (see
// tiled/tiled.h): plain per-row vec_dot only, always. This is a real exactness constraint, not just a
// missing speedup: tiled.cpp's microkernel
// is numerically close but not bit-identical to vec_dot, and ggml_compute_forward_mul_mat_id() switches to
// it per-expert whenever that expert's row count is >= 8 (ggml_tiled_min_batch(), tiled.cpp). The caller
// (llm_graph_context::build_moe_ffn(), llama-graph.cpp) MUST only route to this op when it can guarantee no
// expert's row count can reach that threshold (today: gated on n_tokens < 8, since one call's per-expert
// row count can never exceed n_tokens) -- if that guarantee is ever loosened, this kernel would need its
// own tiled dispatch to stay exact, which it does not have.
//
// the point of the fusion: today's path runs ggml_compute_forward_mul_mat_id() twice (once for up_exps,
// once for gate_exps), each of which quantizes the same activation row into vec_dot_type from scratch, then
// a separate ggml_swiglu_split() pass reads both result tensors back to combine them. Here the activation
// row is quantized once and both dot products are done back to back while it is already in registers/cache,
// and SiLU(gate)*up is combined immediately with ggml_vec_swiglu_f32() -- the same routine
// ggml_compute_forward_swiglu_f32() (ops.cpp) uses for today's path -- so the result is bit-identical
// PROVIDED the caller never needed the tiled path above: quantizing the same F32 row twice with a
// deterministic from_float produces the same bytes both times, the vec_dot summation order per output
// element is unchanged, and the SiLU(gate)*up formula is the same call.
static void ggml_compute_forward_moe_fused_up_gate_one_chunk(
    struct ggml_tensor * dst,
    const struct ggml_tensor * src0_up, // src0_gate shares its type/shape (asserted by the caller)
    const struct ggml_tensor * src1,
    const struct ggml_tensor * ids,
    const int64_t cur_a,
    const int64_t ir0_start,
    const int64_t ir0_end,
    const int64_t ir1_start,
    const int64_t ir1_end,
    const char * src0_up_cur,
    const char * src0_gate_cur,
    const struct mmid_row_mapping * matrix_rows,
    const size_t row_size,
    const bool src1_cont,
    const void * wdata) {

    const enum ggml_type type = src0_up->type;

    ggml_vec_dot_t const vec_dot      = type_traits_cpu[type].vec_dot;
    enum ggml_type  const vec_dot_type = type_traits_cpu[type].vec_dot_type;

    const int64_t ne00 = src0_up->ne[0];
    const size_t  nb01 = src0_up->nb[1]; // same row stride for src0_up and src0_gate (same type/shape)
    const int64_t ne11 = src1->ne[1];

    const int64_t blck_0 = 16;
    const int64_t blck_1 = 16;

    float tmp_up[16];
    float tmp_gate[16];

    for (int64_t iir1 = ir1_start; iir1 < ir1_end; iir1 += blck_1) {
        for (int64_t iir0 = ir0_start; iir0 < ir0_end; iir0 += blck_0) {
            for (int64_t ir1 = iir1; ir1 < iir1 + blck_1 && ir1 < ir1_end; ++ir1) {
                const int64_t _i12 = ir1; // logical row index for this expert

                struct mmid_row_mapping row_mapping = MMID_MATRIX_ROW(cur_a, _i12);
                const int id = row_mapping.i1; // selected expert slot (output column index)

                const int64_t i11 = id % ne11;
                const int64_t i12 = row_mapping.i2; // row index in src1 (token index)

                const int64_t i1 = id;
                const int64_t i2 = i12;

                // same addressing as ggml_compute_forward_mul_mat_id_one_chunk: the quantized activation
                // row is shared by both the up and gate dot products below
                const char * src1_col = (const char *) wdata +
                    (src1_cont || src1->type != vec_dot_type
                    ? (i11      + i12*ne11)*row_size
                    : (i11*src1->nb[1] + i12*src1->nb[2]));

                float * dst_col = (float *) ((char *) dst->data + (i1*dst->nb[1] + i2*dst->nb[2]));

                for (int64_t ir0 = iir0; ir0 < iir0 + blck_0 && ir0 < ir0_end; ++ir0) {
                    vec_dot(ne00, &tmp_gate[ir0 - iir0], 0, src0_gate_cur + ir0*nb01, 0, src1_col, 0, 1);
                    vec_dot(ne00, &tmp_up[ir0 - iir0],   0, src0_up_cur   + ir0*nb01, 0, src1_col, 0, 1);
                }

                const int64_t n = MIN(iir0 + blck_0, ir0_end) - iir0;
                ggml_vec_swiglu_f32((int) n, &dst_col[iir0], tmp_gate, tmp_up); // dst = silu(gate) * up
            }
        }
    }
}

#if defined(GGML_CPU_AIDEV_RANGEKERN)
// aidevgenengine (piece rangekern): rangekern variant of ggml_compute_forward_moe_fused_up_gate_one_chunk() for
// ir1_end - ir1_start <= GGML_CPU_AIDEV_RANGEKERN_MAX_NC rows of expert cur_a. Same addressing and the same 16-row
// blocks as the vec_dot version: per block, the gate rows and the up rows are each one kernel call for all
// columns (bit-identical values to the per-(row, column) vec_dot), then ggml_vec_swiglu_f32 is called per column
// with the same n, the same block start and the same inputs as before, so dst is bit-identical.
static void ggml_compute_forward_moe_fused_up_gate_one_chunk_rk(
    struct ggml_tensor * dst,
    const struct ggml_tensor * src0_up,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * ids,
    ggml_rangekern_t rk,
    const int64_t cur_a,
    const int64_t ir0_start,
    const int64_t ir0_end,
    const int64_t ir1_start,
    const int64_t ir1_end,
    const char * src0_up_cur,
    const char * src0_gate_cur,
    const struct mmid_row_mapping * matrix_rows,
    const size_t row_size,
    const bool src1_cont,
    const void * wdata) {

    const enum ggml_type type = src0_up->type;

    enum ggml_type const vec_dot_type = type_traits_cpu[type].vec_dot_type;

    const int64_t ne00 = src0_up->ne[0];
    const size_t  nb01 = src0_up->nb[1];
    const int64_t ne11 = src1->ne[1];

    const int64_t blck_0 = 16;

    if (ir0_start >= ir0_end || ir1_start >= ir1_end) {
        return;
    }

    float tmp_up  [GGML_CPU_AIDEV_RANGEKERN_MAX_NC][16];
    float tmp_gate[GGML_CPU_AIDEV_RANGEKERN_MAX_NC][16];

    const void * ys[GGML_CPU_AIDEV_RANGEKERN_MAX_NC];
    float      * dcols[GGML_CPU_AIDEV_RANGEKERN_MAX_NC];
    float      * gs[GGML_CPU_AIDEV_RANGEKERN_MAX_NC];
    float      * us[GGML_CPU_AIDEV_RANGEKERN_MAX_NC];
    int          nc = 0;

    for (int64_t ir1 = ir1_start; ir1 < ir1_end; ++ir1) {
        struct mmid_row_mapping row_mapping = MMID_MATRIX_ROW(cur_a, ir1);
        const int id = row_mapping.i1; // selected expert slot (output column index)

        const int64_t i11 = id % ne11;
        const int64_t i12 = row_mapping.i2; // row index in src1 (token index)

        const char * src1_col = (const char *) wdata +
            (src1_cont || src1->type != vec_dot_type
            ? (i11      + i12*ne11)*row_size
            : (i11*src1->nb[1] + i12*src1->nb[2]));

        GGML_ASSERT(nc < GGML_CPU_AIDEV_RANGEKERN_MAX_NC);
        ys[nc]    = src1_col;
        dcols[nc] = (float *) ((char *) dst->data + (id*dst->nb[1] + i12*dst->nb[2]));
        gs[nc]    = tmp_gate[nc];
        us[nc]    = tmp_up[nc];
        nc++;
    }

    ggml_aidev_rangekern_log_once(type, nc);

    for (int64_t iir0 = ir0_start; iir0 < ir0_end; iir0 += blck_0) {
        const int64_t n = MIN(iir0 + blck_0, ir0_end) - iir0;
        rk((int) ne00, src0_gate_cur + iir0*nb01, nb01, (int) n, ys, gs, nc);
        rk((int) ne00, src0_up_cur   + iir0*nb01, nb01, (int) n, ys, us, nc);
        for (int c = 0; c < nc; ++c) {
            ggml_vec_swiglu_f32((int) n, &dcols[c][iir0], tmp_gate[c], tmp_up[c]); // dst = silu(gate) * up
        }
    }
}
#endif

static void ggml_compute_forward_moe_fused_up_gate(
        const struct ggml_compute_params * params,
              struct ggml_tensor * dst) {

    const struct ggml_tensor * src0_up   = dst->src[0];
    const struct ggml_tensor * src0_gate = dst->src[1];
    const struct ggml_tensor * src1      = dst->src[2]; // activations, [n_embd, n_expert_used, n_tokens]
    const struct ggml_tensor * ids       = dst->src[3];

    GGML_ASSERT(src0_up->type == src0_gate->type);
    GGML_ASSERT(ggml_are_same_shape(src0_up, src0_gate));
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    const int ith = params->ith;
    const int nth = params->nth;

    const enum ggml_type type = src0_up->type;

    const bool src1_cont = ggml_is_contiguous(src1);

    enum ggml_type    const vec_dot_type = type_traits_cpu[type].vec_dot_type;
    ggml_from_float_t const from_float   = type_traits_cpu[vec_dot_type].from_float;

    // we don't support permuted src0 or src1
    GGML_ASSERT(src0_up->nb[0] == ggml_type_size(type));
    GGML_ASSERT(src1->nb[0] == ggml_type_size(src1->type));

    // dst cannot be transposed or permuted
    GGML_ASSERT(dst->nb[0] == sizeof(float));
    GGML_ASSERT(dst->nb[0] <= dst->nb[1]);
    GGML_ASSERT(dst->nb[1] <= dst->nb[2]);
    GGML_ASSERT(dst->nb[2] <= dst->nb[3]);

    const int64_t ne10 = src1->ne[0];
    const int64_t ne11 = src1->ne[1];
    const int64_t ne12 = src1->ne[2];
    const int64_t ne13 = src1->ne[3];

    // row groups
    const int n_ids = ids->ne[0]; // n_expert_used
    const int n_as  = src0_up->ne[2]; // n_expert

    void * wdata_cur = params->wdata;

    if (src1->type != vec_dot_type) {
        incr_ptr_aligned(&wdata_cur, ggml_row_size(vec_dot_type, ggml_nelements(src1)), sizeof(int64_t));
    }

    int64_t * matrix_row_counts = // [n_as]
        incr_ptr_aligned(&wdata_cur, n_as*sizeof(int64_t), sizeof(int64_t));

    struct mmid_row_mapping * matrix_rows = // [n_as][ids->ne[0]*ids->ne[1]]
        incr_ptr_aligned(&wdata_cur, n_as*ids->ne[0]*ids->ne[1]*sizeof(struct mmid_row_mapping), sizeof(int64_t));

    char (*atomic_current_chunk)[CACHE_LINE_SIZE] = // [n_as]
        incr_ptr_aligned(&wdata_cur, CACHE_LINE_SIZE * n_as, CACHE_LINE_SIZE);

    GGML_ASSERT(params->wsize >= (size_t)((char *) wdata_cur - (char *) params->wdata));

    if (src1->type != vec_dot_type) {
        char * wdata = params->wdata;

        const size_t nbw1 = ggml_row_size(vec_dot_type, ne10);
        const size_t nbw2 = nbw1*ne11;
        const size_t nbw3 = nbw2*ne12;

        assert(params->wsize >= ne13*nbw3);
        GGML_ASSERT(src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);

        // quantize the activation row ONCE for this op (today's path quantizes it twice: once inside the
        // up_exps MUL_MAT_ID, once inside the separate gate_exps MUL_MAT_ID)
        for (int64_t i13 = 0; i13 < ne13; ++i13) {
            for (int64_t i12 = 0; i12 < ne12; ++i12) {
                for (int64_t i11 = 0; i11 < ne11; ++i11) {
                    size_t bs = ggml_blck_size(vec_dot_type);
                    int64_t ne10_block_start = (ith * ne10/bs) / nth;
                    int64_t ne10_block_end   = ((ith + 1) * ne10/bs) / nth;
                    const void * src1_row  = (const char *) src1->data + i13*src1->nb[3] + i12*src1->nb[2] + i11*src1->nb[1] + ne10_block_start*bs*src1->nb[0];
                    void       * wdata_row =                    wdata  + i13*nbw3 + i12*nbw2 + i11*nbw1 + ne10_block_start*ggml_type_size(vec_dot_type);
                    if (src1->type == GGML_TYPE_BF16) {
                        ggml_cpu_bf16_to_vec_dot_type((const ggml_bf16_t *) src1_row, wdata_row, (ne10_block_end - ne10_block_start) * bs, vec_dot_type);
                    } else {
                        from_float((const float *) src1_row, wdata_row, (ne10_block_end - ne10_block_start) * bs);
                    }
                }
            }
        }
    }

    if (ith == 0) {
        // initialize matrix_row_counts
        memset(matrix_row_counts, 0, n_as*sizeof(int64_t));

        // group rows by src0 matrix (same grouping as ggml_compute_forward_mul_mat_id)
        for (int64_t iid1 = 0; iid1 < ids->ne[1]; ++iid1) {
            for (int id = 0; id < n_ids; ++id) {
                const int32_t i02 = *(const int32_t *) ((const char *) ids->data + iid1*ids->nb[1] + id*ids->nb[0]);

                assert(i02 == -1 || (i02 >= 0 && i02 < n_as));

                if (i02 == -1) {
                    // an id of -1 skips the slot: zero the matching output row (same as GGML_OP_MUL_MAT_ID)
                    memset((char *) dst->data + id*dst->nb[1] + iid1*dst->nb[2], 0, dst->ne[0]*sizeof(float));
                    continue;
                }

                MMID_MATRIX_ROW(i02, matrix_row_counts[i02]) = (struct mmid_row_mapping) {id, iid1};
                matrix_row_counts[i02] += 1;
            }
        }
    }

    // reset current_chunk
    for (int cur_a = ith; cur_a < n_as; cur_a += nth) {
        atomic_int * current_chunk_ctr = (atomic_int *)(atomic_current_chunk + cur_a);
        *current_chunk_ctr = nth;
    }

    ggml_barrier(params->threadpool);

    // aidevgenengine (piece rangekern): NULL unless AIDEV_RANGEKERN=1 and the type has a per-range kernel
    ggml_rangekern_t const rk = ggml_aidev_rangekern_get(params, type);
    GGML_UNUSED(rk);

    for (int cur_a = 0; cur_a < n_as; ++cur_a) {
        const int64_t cne1 = matrix_row_counts[cur_a];

        if (cne1 == 0) {
            continue;
        }

        const char * src0_up_cur   = (const char *) src0_up->data   + cur_a * src0_up->nb[2];
        const char * src0_gate_cur = (const char *) src0_gate->data + cur_a * src0_gate->nb[2];
        const void * wdata = (src1->type == vec_dot_type) ? src1->data : params->wdata;
        const size_t row_size = ggml_row_size(vec_dot_type, ne10);

        const int64_t nr0 = src0_up->ne[1];
        const int64_t nr1 = cne1;

        int chunk_size = 16;
        if (nr0 == 1 || nr1 == 1) {
            chunk_size = 64;
        }

        // disable for NUMA
        const bool disable_chunking = ggml_is_numa();

        int64_t nchunk0 = (nr0 + chunk_size - 1) / chunk_size;
        int64_t nchunk1 = (nr1 + chunk_size - 1) / chunk_size;

        if (nchunk0 * nchunk1 < nth * 4 || disable_chunking) {
            nchunk0 = nr0 > nr1 ? nth : 1;
            nchunk1 = nr0 > nr1 ? 1 : nth;
        }

        const int64_t dr0 = (nr0 + nchunk0 - 1) / nchunk0;
        const int64_t dr1 = (nr1 + nchunk1 - 1) / nchunk1;

        int current_chunk = ith;

        atomic_int * current_chunk_ctr = (atomic_int *)(atomic_current_chunk + cur_a);

        while (current_chunk < nchunk0 * nchunk1) {
            const int64_t ith0 = current_chunk % nchunk0;
            const int64_t ith1 = current_chunk / nchunk0;

            const int64_t ir0_start = dr0 * ith0;
            const int64_t ir0_end = MIN(ir0_start + dr0, nr0);

            const int64_t ir1_start = dr1 * ith1;
            const int64_t ir1_end = MIN(ir1_start + dr1, nr1);

#if defined(GGML_CPU_AIDEV_RANGEKERN)
            if (rk && ir1_end - ir1_start <= GGML_CPU_AIDEV_RANGEKERN_MAX_NC) {
                ggml_compute_forward_moe_fused_up_gate_one_chunk_rk(
                    dst, src0_up, src1, ids, rk, cur_a,
                    ir0_start, ir0_end, ir1_start, ir1_end,
                    src0_up_cur, src0_gate_cur, matrix_rows, row_size, src1_cont, wdata
                );
            } else
#endif
            ggml_compute_forward_moe_fused_up_gate_one_chunk(
                dst, src0_up, src1, ids, cur_a,
                ir0_start, ir0_end, ir1_start, ir1_end,
                src0_up_cur, src0_gate_cur, matrix_rows, row_size, src1_cont, wdata
            );

            if (nth >= nchunk0 * nchunk1) {
                break;
            }

            current_chunk = atomic_fetch_add_explicit(current_chunk_ctr, 1, memory_order_relaxed);
        }
    }
}

// ggml_compute_forward_multi_add (GGML_OP_MULTI_ADD, piece multiadd)
//
// aidevgenengine: ported from ik_llama.cpp ggml/src/ggml.c ggml_compute_forward_multi_add_f32() ~:14625-14662
// (MIT). Changed: reads src[0] as the 3d view [ne0, n, n_rows] that ggml_multi_add() builds (any strides
// nb[1]/nb[2]) instead of a 2d view plus implied block offsets j*ne0, and starts each output row from a copy
// of block 0 instead of zero-fill + add: the result is then bit-identical to the chain it replaces,
// cont(x_0) + x_1 + ... + x_{n-1} added left to right with one IEEE f32 rounding per add (with ik's 0 + x_0
// first, a -0.0 in x_0 would become +0.0). Rows are split across threads like ik's kernel.
static void ggml_compute_forward_multi_add(
        const struct ggml_compute_params * params,
        struct ggml_tensor * dst) {

    const struct ggml_tensor * src = dst->src[0];

    GGML_ASSERT(src->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(src->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float));
    GGML_ASSERT(src->ne[0] == dst->ne[0] && src->ne[2] == dst->ne[1]);
    GGML_ASSERT(dst->ne[2] == 1 && dst->ne[3] == 1 && src->ne[3] == 1);

    const int64_t ne0   = dst->ne[0];
    const int64_t n_add = src->ne[1];
    const int64_t nr    = dst->ne[1];

    GGML_ASSERT(n_add >= 1);

    const int ith = params->ith;
    const int nth = params->nth;

    // rows per thread
    const int64_t dr  = (nr + nth - 1)/nth;
    const int64_t ir0 = dr*ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    for (int64_t i1 = ir0; i1 < ir1; ++i1) {
        float      * dst_ptr = (float *)      ((char *)       dst->data + i1*dst->nb[1]);
        const char * src_row =                 (const char *) src->data + i1*src->nb[2];

        memcpy(dst_ptr, src_row, ne0*sizeof(float));
        for (int64_t j = 1; j < n_add; ++j) {
            ggml_vec_add_f32((int) ne0, dst_ptr, dst_ptr, (const float *) (src_row + j*src->nb[1]));
        }
    }
}

// ggml_compute_forward_fused_mul_unary (GGML_OP_FUSED_MUL_UNARY, piece fusedgate, AIDEV_FUSED_GATE)
//
// aidevgenengine: ported from ik_llama.cpp ggml/src/ggml.c ggml_compute_forward_fused_mul_unary_f32()
// ~:18201-18306 (MIT), only the "same shape" branch (see ggml_fused_mul_unary() in ggml.c for why ik's other
// branch, broadcasting a->ne[0]==1 across b, is not ported). Changed: computes the sigmoid with this tree's
// own scalar formula, 1.0f/(1.0f+expf(-x)) -- the exact expression ggml-cpu/unary-ops.cpp's op_sigmoid()
// uses, which is what ggml_compute_forward_sigmoid() (today's two-node path) actually runs for F32 on this
// CPU backend; there is no SIMD override for sigmoid in this tree (unlike SILU's ggml_vec_silu_f32 in
// vec.h/vec.cpp, which dispatches to architecture-specific vectorized code -- see ggml_fused_mul_unary()'s
// comment in ggml.c for why SILU is not implemented here). So the fused result is bit-identical,
// element-for-element, to ggml_sigmoid(ctx,a) followed by ggml_mul(ctx,a_sigmoid,b) or
// ggml_mul(ctx,b,a_sigmoid) -- float multiplication is exactly commutative, so the operand order of the
// final multiply makes no bit difference. Only GGML_UNARY_OP_SIGMOID is implemented (asserted in the
// constructor). Reads/writes src0 (a), src1 (b) and dst with their own strides (nb1/nb2/nb3) rather than
// assuming a shared packed layout; rows split across threads like every other elementwise kernel here.
static void ggml_compute_forward_fused_mul_unary_f32(
        const struct ggml_compute_params * params,
        struct ggml_tensor * dst) {

    const struct ggml_tensor * src0 = dst->src[0]; // a: sigmoid is applied to this
    const struct ggml_tensor * src1 = dst->src[1]; // b: multiplied in as-is

    GGML_ASSERT(ggml_are_same_shape(src0, dst) && ggml_are_same_shape(src1, dst));

    GGML_TENSOR_BINARY_OP_LOCALS

    GGML_ASSERT(nb00 == sizeof(float) && nb10 == sizeof(float) && nb0 == sizeof(float));
    GGML_ASSERT((enum ggml_unary_op) ggml_get_op_params_i32(dst, 0) == GGML_UNARY_OP_SIGMOID);

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t nc = ne00;
    const int64_t nr = ggml_nrows(dst);

    // rows per thread
    const int64_t dr  = (nr + nth - 1)/nth;
    const int64_t ir0 = dr*ith;
    const int64_t ir1 = MIN(ir0 + dr, nr);

    for (int64_t ir = ir0; ir < ir1; ++ir) {
        const int64_t i03 = ir/(ne02*ne01);
        const int64_t i02 = (ir - i03*ne02*ne01)/ne01;
        const int64_t i01 = (ir - i03*ne02*ne01 - i02*ne01);

        float       * z = (float       *) (      (char *) dst->data  + i01*nb1  + i02*nb2  + i03*nb3);
        const float * x = (const float *) ((const char *) src0->data + i01*nb01 + i02*nb02 + i03*nb03);
        const float * y = (const float *) ((const char *) src1->data + i01*nb11 + i02*nb12 + i03*nb13);

        for (int64_t i = 0; i < nc; ++i) {
            z[i] = (1.0f / (1.0f + expf(-x[i]))) * y[i];
        }
    }
}

// aidevgenengine (piece fusedgate, coordinator request): one-time proof-of-execution line on stderr (not
// GGML_LOG_DEBUG, which normal server logging hides) the first time this op's CPU forward function actually
// runs in this process. ggml_compute_forward() is called once per thread per node, and this node re-executes
// every decode step once AIDEV_FUSED_GATE=1, so a plain flag would race / re-print; the flag is set with a
// relaxed atomic exchange (ordering doesn't matter for a diagnostic print -- only "did at least one thread,
// at least once, take this path" does) and only the thread that flips it from 0 prints. AIDEV_FUSED_GATE=0
// (default): this op is never built into any graph (see src/models/qwen4exp.cpp), so this function is never
// called and nothing prints -- behaviour and output are unchanged either way.
static atomic_flag g_aidev_fused_gate_ran = ATOMIC_FLAG_INIT;

static void ggml_compute_forward_fused_mul_unary(
        const struct ggml_compute_params * params,
        struct ggml_tensor * dst) {

    if (!atomic_flag_test_and_set_explicit(&g_aidev_fused_gate_ran, memory_order_relaxed)) {
        fprintf(stderr, "aidev: AIDEV_FUSED_GATE path ran (GGML_OP_FUSED_MUL_UNARY, sigmoid(a)*b, ne0=%lld n_rows=%lld)\n",
                (long long) dst->ne[0], (long long) ggml_nrows(dst));
    }

    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];

    if (src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32) {
        ggml_compute_forward_fused_mul_unary_f32(params, dst);
    } else {
        GGML_ABORT("fatal error");
    }
}

/////////////////////////////////

static void ggml_compute_forward(struct ggml_compute_params * params, struct ggml_tensor * tensor) {
    GGML_ASSERT(params);

    if (tensor->op == GGML_OP_NONE || ggml_is_empty(tensor)) {
        return;
    }

    // extra_buffer op?
    if (ggml_cpu_extra_compute_forward(params, tensor)) {
        if (tensor->op == GGML_OP_MUL_MAT) {
            ggml_compute_forward_mul_mat_scale(params, tensor);
        } else if (tensor->op == GGML_OP_MUL_MAT_ID) {
            ggml_compute_forward_mul_mat_id_scale(params, tensor);
        }
        return;
    }

    switch (tensor->op) {
        case GGML_OP_DUP:
            {
                ggml_compute_forward_dup(params, tensor);
            } break;
        case GGML_OP_ADD:
            {
                ggml_compute_forward_add(params, tensor);
            } break;
        case GGML_OP_ADD_ID:
            {
                ggml_compute_forward_add_id(params, tensor);
            } break;
        case GGML_OP_ACC:
            {
                ggml_compute_forward_acc(params, tensor);
            } break;
        case GGML_OP_SUB:
            {
                ggml_compute_forward_sub(params, tensor);
            } break;
        case GGML_OP_MUL:
            {
                ggml_compute_forward_mul(params, tensor);
            } break;
        case GGML_OP_DIV:
            {
                ggml_compute_forward_div(params, tensor);
            } break;
        case GGML_OP_SQR:
            {
                ggml_compute_forward_sqr(params, tensor);
            } break;
        case GGML_OP_SQRT:
            {
                ggml_compute_forward_sqrt(params, tensor);
            } break;
        case GGML_OP_LOG:
            {
                ggml_compute_forward_log(params, tensor);
            } break;
        case GGML_OP_SIN:
            {
                ggml_compute_forward_sin(params, tensor);
            } break;
        case GGML_OP_COS:
            {
                ggml_compute_forward_cos(params, tensor);
            } break;
        case GGML_OP_SUM:
            {
                ggml_compute_forward_sum(params, tensor);
            } break;
        case GGML_OP_SUM_ROWS:
            {
                ggml_compute_forward_sum_rows(params, tensor);
            } break;
        case GGML_OP_CUMSUM:
            {
                ggml_compute_forward_cumsum(params, tensor);
            } break;
        case GGML_OP_MEAN:
            {
                ggml_compute_forward_mean(params, tensor);
            } break;
        case GGML_OP_ARGMAX:
            {
                ggml_compute_forward_argmax(params, tensor);
            } break;
        case GGML_OP_COUNT_EQUAL:
            {
                ggml_compute_forward_count_equal(params, tensor);
            } break;
        case GGML_OP_REPEAT:
            {
                ggml_compute_forward_repeat(params, tensor);
            } break;
        case GGML_OP_REPEAT_BACK:
            {
                ggml_compute_forward_repeat_back(params, tensor);
            } break;
        case GGML_OP_CONCAT:
            {
                ggml_compute_forward_concat(params, tensor);
            } break;
        case GGML_OP_SILU_BACK:
            {
                ggml_compute_forward_silu_back(params, tensor);
            } break;
        case GGML_OP_SIGMOID_BACK:
            {
                ggml_compute_forward_sigmoid_back(params, tensor);
            } break;
        case GGML_OP_NORM:
            {
                ggml_compute_forward_norm(params, tensor);
            } break;
        case GGML_OP_RMS_NORM:
            {
                ggml_compute_forward_rms_norm(params, tensor);
            } break;
        case GGML_OP_RMS_NORM_BACK:
            {
                ggml_compute_forward_rms_norm_back(params, tensor);
            } break;
        case GGML_OP_GROUP_NORM:
            {
                ggml_compute_forward_group_norm(params, tensor);
            } break;
        case GGML_OP_L2_NORM:
            {
                ggml_compute_forward_l2_norm(params, tensor);
            } break;
        case GGML_OP_MUL_MAT:
            {
                ggml_compute_forward_mul_mat(params, tensor);
            } break;
        case GGML_OP_MUL_MAT_ID:
            {
                ggml_compute_forward_mul_mat_id(params, tensor);
            } break;
        case GGML_OP_MOE_FUSED_UP_GATE:
            {
                ggml_compute_forward_moe_fused_up_gate(params, tensor);
            } break;
        case GGML_OP_MULTI_ADD:
            {
                ggml_compute_forward_multi_add(params, tensor);
            } break;
        case GGML_OP_FUSED_MUL_UNARY:
            {
                ggml_compute_forward_fused_mul_unary(params, tensor);
            } break;
        case GGML_OP_OUT_PROD:
            {
                ggml_compute_forward_out_prod(params, tensor);
            } break;
        case GGML_OP_SCALE:
            {
                ggml_compute_forward_scale(params, tensor);
            } break;
        case GGML_OP_SET:
            {
                ggml_compute_forward_set(params, tensor);
            } break;
        case GGML_OP_CPY:
            {
                ggml_compute_forward_cpy(params, tensor);
            } break;
        case GGML_OP_CONT:
            {
                ggml_compute_forward_cont(params, tensor);
            } break;
        case GGML_OP_GET_ROWS:
            {
                ggml_compute_forward_get_rows(params, tensor);
            } break;
        case GGML_OP_GET_ROWS_BACK:
            {
                ggml_compute_forward_get_rows_back(params, tensor);
            } break;
        case GGML_OP_SET_ROWS:
            {
                ggml_compute_forward_set_rows(params, tensor);
            } break;
        case GGML_OP_DIAG:
            {
                ggml_compute_forward_diag(params, tensor);
            } break;
        case GGML_OP_SOFT_MAX:
            {
                ggml_compute_forward_soft_max(params, tensor);
            } break;
        case GGML_OP_SOFT_MAX_BACK:
            {
                ggml_compute_forward_soft_max_ext_back(params, tensor);
            } break;
        case GGML_OP_ROPE:
            {
                ggml_compute_forward_rope(params, tensor);
            } break;
        case GGML_OP_ROPE_BACK:
            {
                ggml_compute_forward_rope_back(params, tensor);
            } break;
        case GGML_OP_CLAMP:
            {
                ggml_compute_forward_clamp(params, tensor);
            } break;
        case GGML_OP_CONV_TRANSPOSE_1D:
            {
                ggml_compute_forward_conv_transpose_1d(params, tensor);
            } break;
        case GGML_OP_IM2COL:
            {
                ggml_compute_forward_im2col(params, tensor);
            } break;
        case GGML_OP_IM2COL_BACK:
            {
                ggml_compute_forward_im2col_back_f32(params, tensor);
            } break;
        case GGML_OP_IM2COL_3D:
            {
                ggml_compute_forward_im2col_3d(params, tensor);
            } break;
        case GGML_OP_COL2IM_1D:
            {
                ggml_compute_forward_col2im_1d(params, tensor);
            } break;
        case GGML_OP_CONV_2D:
            {
                ggml_compute_forward_conv_2d(params, tensor);
            } break;
        case GGML_OP_CONV_3D:
            {
                ggml_compute_forward_conv_3d(params, tensor);
            } break;
        case GGML_OP_CONV_2D_DW:
            {
                ggml_compute_forward_conv_2d_dw(params, tensor);
            } break;
        case GGML_OP_CONV_TRANSPOSE_2D:
            {
                ggml_compute_forward_conv_transpose_2d(params, tensor);
            } break;
        case GGML_OP_POOL_1D:
            {
                ggml_compute_forward_pool_1d(params, tensor);
            } break;
        case GGML_OP_POOL_2D:
            {
                ggml_compute_forward_pool_2d(params, tensor);
            } break;
        case GGML_OP_POOL_2D_BACK:
            {
                ggml_compute_forward_pool_2d_back(params, tensor);
            } break;
        case GGML_OP_UPSCALE:
            {
                ggml_compute_forward_upscale(params, tensor);
            } break;
        case GGML_OP_PAD:
            {
                ggml_compute_forward_pad(params, tensor);
            } break;
        case GGML_OP_PAD_REFLECT_1D:
            {
                ggml_compute_forward_pad_reflect_1d(params, tensor);
            } break;
        case GGML_OP_ROLL:
            {
                ggml_compute_forward_roll(params, tensor);
            } break;
        case GGML_OP_ARANGE:
            {
                ggml_compute_forward_arange(params, tensor);
            } break;
        case GGML_OP_TIMESTEP_EMBEDDING:
            {
                ggml_compute_forward_timestep_embedding(params, tensor);
            } break;
        case GGML_OP_ARGSORT:
            {
                ggml_compute_forward_argsort(params, tensor);
            } break;
        case GGML_OP_TOP_K:
            {
                ggml_compute_forward_top_k(params, tensor);
            } break;
        case GGML_OP_LEAKY_RELU:
            {
                ggml_compute_forward_leaky_relu(params, tensor);
            } break;
        case GGML_OP_TRI:
            {
                ggml_compute_forward_tri(params, tensor);
            } break;
        case GGML_OP_FILL:
            {
                ggml_compute_forward_fill(params, tensor);
            } break;
        case GGML_OP_SLEEP:
            {
                ggml_compute_forward_sleep(params, tensor);
            } break;
        case GGML_OP_FLASH_ATTN_EXT:
            {
                ggml_compute_forward_flash_attn_ext(params, tensor);
            } break;
        case GGML_OP_FLASH_ATTN_BACK:
            {
                int32_t t = ggml_get_op_params_i32(tensor, 0);
                GGML_ASSERT(t == 0 || t == 1);
                bool masked = t != 0;
                ggml_compute_forward_flash_attn_back(params, masked, tensor);
            } break;
        case GGML_OP_SSM_CONV:
            {
                ggml_compute_forward_ssm_conv(params, tensor);
            } break;
        case GGML_OP_SSM_SCAN:
            {
                ggml_compute_forward_ssm_scan(params, tensor);
            } break;
        case GGML_OP_WIN_PART:
            {
                ggml_compute_forward_win_part(params, tensor);
            } break;
        case GGML_OP_WIN_UNPART:
            {
                ggml_compute_forward_win_unpart(params, tensor);
            } break;
        case GGML_OP_UNARY:
            {
                ggml_compute_forward_unary(params, tensor);
            } break;
        case GGML_OP_GLU:
            {
                ggml_compute_forward_glu(params, tensor);
            } break;
        case GGML_OP_GET_REL_POS:
            {
                ggml_compute_forward_get_rel_pos(params, tensor);
            } break;
        case GGML_OP_ADD_REL_POS:
            {
                ggml_compute_forward_add_rel_pos(params, tensor);
            } break;
        case GGML_OP_RWKV_WKV6:
            {
                ggml_compute_forward_rwkv_wkv6(params, tensor);
            } break;
        case GGML_OP_GATED_LINEAR_ATTN:
            {
                ggml_compute_forward_gla(params, tensor);
            } break;
        case GGML_OP_RWKV_WKV7:
            {
                ggml_compute_forward_rwkv_wkv7(params, tensor);
            } break;
        case GGML_OP_SOLVE_TRI:
            {
                ggml_compute_forward_solve_tri(params, tensor);
            } break;
        case GGML_OP_GATED_DELTA_NET:
            {
                ggml_compute_forward_gated_delta_net(params, tensor);
            } break;
        case GGML_OP_LIGHTNING_INDEXER:
            {
                ggml_compute_forward_lightning_indexer(params, tensor);
            } break;
        case GGML_OP_DSV4_HC_COMB:
            {
                ggml_compute_forward_dsv4_hc_comb(params, tensor);
            } break;
        case GGML_OP_DSV4_HC_PRE:
            {
                ggml_compute_forward_dsv4_hc_pre(params, tensor);
            } break;
        case GGML_OP_DSV4_HC_POST:
            {
                ggml_compute_forward_dsv4_hc_post(params, tensor);
            } break;
        case GGML_OP_TOP_K_MASK:
            {
                ggml_compute_forward_top_k_mask(params, tensor);
            } break;
        case GGML_OP_MAP_CUSTOM1:
            {
                ggml_compute_forward_map_custom1(params, tensor);
            }
            break;
        case GGML_OP_MAP_CUSTOM2:
            {
                ggml_compute_forward_map_custom2(params, tensor);
            }
            break;
        case GGML_OP_MAP_CUSTOM3:
            {
                ggml_compute_forward_map_custom3(params, tensor);
            }
            break;
        case GGML_OP_CUSTOM:
            {
                ggml_compute_forward_custom(params, tensor);
            }
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS:
            {
                ggml_compute_forward_cross_entropy_loss(params, tensor);
            }
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
            {
                ggml_compute_forward_cross_entropy_loss_back(params, tensor);
            }
            break;
        case GGML_OP_OPT_STEP_ADAMW:
            {
                ggml_compute_forward_opt_step_adamw(params, tensor);
            }
            break;
        case GGML_OP_OPT_STEP_SGD:
            {
                ggml_compute_forward_opt_step_sgd(params, tensor);
            }
            break;
        case GGML_OP_NONE:
            {
                // nop
            } break;
        case GGML_OP_RESHAPE:
            {
                // nop
            } break;
        case GGML_OP_PERMUTE:
            {
                // nop
            } break;
        case GGML_OP_VIEW:
            {
                // nop
            } break;
        case GGML_OP_TRANSPOSE:
            {
                // nop
            } break;
        case GGML_OP_COUNT:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// Android's libc implementation "bionic" does not support setting affinity
#if defined(__gnu_linux__)
static void set_numa_thread_affinity(int thread_n) {
    if (!ggml_is_numa()) {
        return;
    }

    int node_num;
    int rv;
    size_t setsize = CPU_ALLOC_SIZE(g_state.numa.total_cpus);

    switch(g_state.numa.numa_strategy) {
        case GGML_NUMA_STRATEGY_DISTRIBUTE:
            // run thread on node_num thread_n / (threads per node)
            node_num = thread_n % g_state.numa.n_nodes;
            break;
        case GGML_NUMA_STRATEGY_ISOLATE:
            // run thread on current_node
            node_num = g_state.numa.current_node;
            break;
        case GGML_NUMA_STRATEGY_NUMACTL:
            // use the cpuset that numactl gave us
            rv = pthread_setaffinity_np(pthread_self(), setsize, &g_state.numa.cpuset);
            if (rv) {
                fprintf(stderr, "warning: pthread_setaffinity_np() failed: %s\n",strerror(rv));
            }
            return;
        default:
            return;
    }

    struct ggml_numa_node * node = &g_state.numa.nodes[node_num];

    cpu_set_t * cpus = CPU_ALLOC(g_state.numa.total_cpus);
    CPU_ZERO_S(setsize, cpus);
    for (size_t i = 0; i < node->n_cpus; ++i) {
        CPU_SET_S(node->cpus[i], setsize, cpus);
    }

    rv = pthread_setaffinity_np(pthread_self(), setsize, cpus);
    if (rv) {
            fprintf(stderr, "warning: pthread_setaffinity_np() failed: %s\n", strerror(rv));
    }

    CPU_FREE(cpus);
}

static void clear_numa_thread_affinity(void) {
    if (!ggml_is_numa()) {
        return;
    }

    size_t setsize = CPU_ALLOC_SIZE(g_state.numa.total_cpus);

    cpu_set_t * cpus = CPU_ALLOC(g_state.numa.total_cpus);
    CPU_ZERO_S(setsize, cpus);
    for (unsigned i = 0; i < g_state.numa.total_cpus; ++i) {
        CPU_SET_S(i, setsize, cpus);
    }

    int rv = pthread_setaffinity_np(pthread_self(), setsize, cpus);
    if (rv) {
        fprintf(stderr, "warning: pthread_setaffinity_np() failed: %s\n", strerror(rv));
    }

    CPU_FREE(cpus);
}
#else
// TODO: Windows etc.
// (the linux implementation may also work on BSD, someone should test)
static void set_numa_thread_affinity(int thread_n) { UNUSED(thread_n);  }
static void clear_numa_thread_affinity(void) {}
#endif

static int ggml_get_n_tasks(struct ggml_tensor * node, int n_threads) {
    int n_tasks = 0;

    if (ggml_is_empty(node)) {
        // no need to multi-thread a no-op
        n_tasks = 1;
        return n_tasks;
    }

    switch (node->op) {
        case GGML_OP_CPY:
        case GGML_OP_DUP:
        case GGML_OP_CONT:
        case GGML_OP_ADD:
        case GGML_OP_ADD_ID:
        case GGML_OP_ACC:
        case GGML_OP_CUMSUM:
        case GGML_OP_TRI:
        case GGML_OP_FILL:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_SUB:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_LOG:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_SUM:
        case GGML_OP_SUM_ROWS:
        case GGML_OP_MEAN:
        case GGML_OP_ARGMAX:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_COUNT_EQUAL:
        case GGML_OP_SOLVE_TRI:
        case GGML_OP_GATED_DELTA_NET:
        case GGML_OP_DSV4_HC_COMB:
        case GGML_OP_DSV4_HC_PRE:
        case GGML_OP_DSV4_HC_POST:
        case GGML_OP_TOP_K_MASK:
        case GGML_OP_MULTI_ADD:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_REPEAT:
        case GGML_OP_REPEAT_BACK:
        case GGML_OP_LEAKY_RELU:
        case GGML_OP_SLEEP:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(node)) {
                case GGML_UNARY_OP_ABS:
                case GGML_UNARY_OP_SGN:
                case GGML_UNARY_OP_NEG:
                case GGML_UNARY_OP_STEP:
                case GGML_UNARY_OP_TANH:
                case GGML_UNARY_OP_ELU:
                case GGML_UNARY_OP_RELU:
                case GGML_UNARY_OP_SIGMOID:
                case GGML_UNARY_OP_HARDSWISH:
                case GGML_UNARY_OP_HARDSIGMOID:
                case GGML_UNARY_OP_EXP:
                case GGML_UNARY_OP_SOFTPLUS:
                case GGML_UNARY_OP_EXPM1:
                case GGML_UNARY_OP_FLOOR:
                case GGML_UNARY_OP_CEIL:
                case GGML_UNARY_OP_ROUND:
                case GGML_UNARY_OP_TRUNC:
                    {
                        n_tasks = 1;
                    } break;

                case GGML_UNARY_OP_GELU:
                case GGML_UNARY_OP_GELU_ERF:
                case GGML_UNARY_OP_GELU_QUICK:
                case GGML_UNARY_OP_SILU:
                case GGML_UNARY_OP_XIELU:
                    {
                        n_tasks = n_threads;
                    } break;
                default:
                    GGML_ABORT("fatal error");
            }
            break;
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(node)) {
                case GGML_GLU_OP_REGLU:
                case GGML_GLU_OP_GEGLU:
                case GGML_GLU_OP_SWIGLU:
                case GGML_GLU_OP_SWIGLU_OAI:
                case GGML_GLU_OP_GEGLU_ERF:
                case GGML_GLU_OP_GEGLU_QUICK:
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    {
                        n_tasks = n_threads;
                    } break;
                default:
                    GGML_ABORT("fatal error");
            }
            break;
        case GGML_OP_SILU_BACK:
        case GGML_OP_SIGMOID_BACK:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
        case GGML_OP_NORM:
        case GGML_OP_RMS_NORM:
        case GGML_OP_RMS_NORM_BACK:
        case GGML_OP_L2_NORM:
        case GGML_OP_GROUP_NORM:
        case GGML_OP_CONCAT:
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_MOE_FUSED_UP_GATE:
        case GGML_OP_FUSED_MUL_UNARY:
        case GGML_OP_OUT_PROD:
        case GGML_OP_SET_ROWS:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_GET_ROWS:
            {
                // waking the other threads costs more than a small lookup, e.g. when this is the only CPU node of an offloaded model
                n_tasks = ggml_nelements(node) >= 262144 ? n_threads : 1;
            } break;
        case GGML_OP_SCALE:
        case GGML_OP_SET:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_GET_ROWS_BACK:
        case GGML_OP_DIAG:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_SOFT_MAX_BACK:
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK:
        case GGML_OP_ADD_REL_POS:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_CLAMP:
            {
                n_tasks = 1; //TODO
            } break;
        case GGML_OP_SOFT_MAX:
            {
                n_tasks = MIN(n_threads, ggml_nrows(node->src[0]));
            } break;
        case GGML_OP_IM2COL:
        case GGML_OP_IM2COL_BACK:
        case GGML_OP_IM2COL_3D:
        case GGML_OP_CONV_2D:
        case GGML_OP_CONV_3D:
        case GGML_OP_CONV_2D_DW:
        case GGML_OP_COL2IM_1D:
        case GGML_OP_CONV_TRANSPOSE_1D:
        case GGML_OP_CONV_TRANSPOSE_2D:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_POOL_1D:
        case GGML_OP_POOL_2D:
        case GGML_OP_POOL_2D_BACK:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_UPSCALE:
        case GGML_OP_PAD:
        case GGML_OP_PAD_REFLECT_1D:
        case GGML_OP_ROLL:
        case GGML_OP_ARANGE:
        case GGML_OP_TIMESTEP_EMBEDDING:
        case GGML_OP_ARGSORT:
        case GGML_OP_TOP_K:
        case GGML_OP_FLASH_ATTN_EXT:
        case GGML_OP_FLASH_ATTN_BACK:
        case GGML_OP_SSM_CONV:
        case GGML_OP_SSM_SCAN:
        case GGML_OP_LIGHTNING_INDEXER:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_RWKV_WKV6:
        case GGML_OP_GATED_LINEAR_ATTN:
        case GGML_OP_RWKV_WKV7:
            {
                const int64_t n_heads = node->src[1]->ne[1];
                n_tasks = MIN(n_threads, n_heads);
            } break;
        case GGML_OP_WIN_PART:
        case GGML_OP_WIN_UNPART:
        case GGML_OP_GET_REL_POS:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_MAP_CUSTOM1:
            {
                struct ggml_map_custom1_op_params p;
                memcpy(&p, node->op_params, sizeof(p));
                if (p.n_tasks == GGML_N_TASKS_MAX) {
                    n_tasks = n_threads;
                } else {
                    n_tasks = MIN(p.n_tasks, n_threads);
                }
            } break;
        case GGML_OP_MAP_CUSTOM2:
            {
                struct ggml_map_custom2_op_params p;
                memcpy(&p, node->op_params, sizeof(p));
                if (p.n_tasks == GGML_N_TASKS_MAX) {
                    n_tasks = n_threads;
                } else {
                    n_tasks = MIN(p.n_tasks, n_threads);
                }
            } break;
        case GGML_OP_MAP_CUSTOM3:
            {
                struct ggml_map_custom3_op_params p;
                memcpy(&p, node->op_params, sizeof(p));
                if (p.n_tasks == GGML_N_TASKS_MAX) {
                    n_tasks = n_threads;
                } else {
                    n_tasks = MIN(p.n_tasks, n_threads);
                }
            } break;
        case GGML_OP_CUSTOM:
            {
                struct ggml_custom_op_params p;
                memcpy(&p, node->op_params, sizeof(p));
                if (p.n_tasks == GGML_N_TASKS_MAX) {
                    n_tasks = n_threads;
                } else {
                    n_tasks = MIN(p.n_tasks, n_threads);
                }
            } break;
        case GGML_OP_CROSS_ENTROPY_LOSS:
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
        case GGML_OP_OPT_STEP_ADAMW:
        case GGML_OP_OPT_STEP_SGD:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_NONE:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_COUNT:
            {
                GGML_ABORT("fatal error");
            }
        default:
            {
                fprintf(stderr, "%s: op not implemented: ", __func__);
                if (node->op < GGML_OP_COUNT) {
                    fprintf(stderr, "%s\n", ggml_op_name(node->op));
                } else {
                    fprintf(stderr, "%d\n", node->op);
                }
                GGML_ABORT("fatal error");
            }
    }

    assert(n_tasks > 0);

    return n_tasks;
}

// aidevgenengine (round 9, AIDEV_LEDGER item 4.1 / node census): thin exported passthrough so callers
// outside this backend (src/llama-context.cpp's one-time startup node census on the reserved tg graph)
// can classify a node as single-thread (n_tasks==1) vs multi-thread without duplicating the big per-op
// switch above, which has static (file-internal) linkage. Not gated by AIDEV_LEDGER itself -- it is a
// pure query function with no side effects and no behaviour of its own to turn off; the caller decides
// whether to call it. Safe to call on a reserved-but-never-executed graph: every case in the switch
// above reads only tensor shape (ne/nb) or op_params, never tensor data.
int ggml_aidev_get_n_tasks(struct ggml_tensor * node, int n_threads) {
    return ggml_get_n_tasks(node, n_threads);
}

static thread_ret_t ggml_graph_compute_secondary_thread(void* data);

#if defined(_WIN32)
#include "windows.h"

// TODO: support > 64 CPUs
static bool ggml_thread_apply_affinity(bool * mask) {
    HANDLE    h = GetCurrentThread();
    uint64_t  bitmask = 0ULL;

    assert(GGML_MAX_N_THREADS >= 64);

    for (int32_t i = 0; i < 8; i++) {
        int32_t idx = i * 8;
        uint8_t val = 0;
        val |= mask[idx + 0] << 0;
        val |= mask[idx + 1] << 1;
        val |= mask[idx + 2] << 2;
        val |= mask[idx + 3] << 3;
        val |= mask[idx + 4] << 4;
        val |= mask[idx + 5] << 5;
        val |= mask[idx + 6] << 6;
        val |= mask[idx + 7] << 7;
        bitmask |= (uint64_t)val << idx;
    }

    for (int32_t i = 64; i < GGML_MAX_N_THREADS; i++) {
        if (mask[i]) {
            fprintf(stderr, "warn: setting thread-affinity for > 64 CPUs isn't supported on windows!\n");
            break;
        }
    }

    DWORD_PTR m = (DWORD_PTR)bitmask;

    m = SetThreadAffinityMask(h, m);

    return m != 0;
}

static bool ggml_thread_apply_priority(int32_t prio) {
    // Note that on Windows the Process Priority Class must be updated in order to set Thread priority.
    // This is up to the applications.
    DWORD p = THREAD_PRIORITY_NORMAL;
    switch (prio) {
        case GGML_SCHED_PRIO_LOW:      p = THREAD_PRIORITY_BELOW_NORMAL;  break;
        case GGML_SCHED_PRIO_NORMAL:   p = THREAD_PRIORITY_NORMAL;        break;
        case GGML_SCHED_PRIO_MEDIUM:   p = THREAD_PRIORITY_ABOVE_NORMAL;  break;
        case GGML_SCHED_PRIO_HIGH:     p = THREAD_PRIORITY_HIGHEST;       break;
        case GGML_SCHED_PRIO_REALTIME: p = THREAD_PRIORITY_TIME_CRITICAL; break;
    }

    if (prio != GGML_SCHED_PRIO_LOW) {
        // Tell Windows that this thread should not be throttled (needs its own CPU core).
        // Newer Windows 11 versions aggressively park (offline) CPU cores and often place
        // all our threads onto the first 4 cores which results in terrible performance with
        // n_threads > 4
        #if _WIN32_WINNT >= 0x0602
        THREAD_POWER_THROTTLING_STATE t;
        ZeroMemory(&t, sizeof(t));
        t.Version     = THREAD_POWER_THROTTLING_CURRENT_VERSION;
        t.ControlMask = THREAD_POWER_THROTTLING_EXECUTION_SPEED;
        t.StateMask   = 0;

        if (!SetThreadInformation(GetCurrentThread(), ThreadPowerThrottling, &t, sizeof(t))) {
            GGML_LOG_DEBUG("failed to disable thread power throttling %d : (%d)\n", prio, (int) GetLastError());
            return false;
        }
        #endif
    }

    if (prio == GGML_SCHED_PRIO_NORMAL) {
        // Keep inherited policy/priority
        return true;
    }

    if (!SetThreadPriority(GetCurrentThread(), p)) {
        fprintf(stderr, "warn: failed to set thread priority %d : (%d)\n", prio, (int) GetLastError());
        return false;
    }

    return true;
}

#elif defined(__APPLE__)
#include <sys/types.h>
#include <sys/resource.h>

static bool ggml_thread_apply_affinity(const bool * mask) {
    // Not supported on Apple platforms
    UNUSED(mask);
    return true;
}

static bool ggml_thread_apply_priority(int32_t prio) {
    struct sched_param p;
    int32_t policy = SCHED_OTHER;
    switch (prio) {
        // TODO: there seems to be no way to set lower prio on Apple platforms
        case GGML_SCHED_PRIO_LOW:      policy = SCHED_OTHER; p.sched_priority = 0;  break;
        case GGML_SCHED_PRIO_NORMAL:   policy = SCHED_OTHER; p.sched_priority = 0;  break;
        case GGML_SCHED_PRIO_MEDIUM:   policy = SCHED_FIFO;  p.sched_priority = 40; break;
        case GGML_SCHED_PRIO_HIGH:     policy = SCHED_FIFO;  p.sched_priority = 80; break;
        case GGML_SCHED_PRIO_REALTIME: policy = SCHED_FIFO;  p.sched_priority = 90; break;
    }

    if (prio == GGML_SCHED_PRIO_NORMAL) {
        // Keep inherited policy/priority
        return true;
    }

    int32_t err = pthread_setschedparam(pthread_self(), policy, &p);
    if (err != 0) {
        fprintf(stderr, "warn: failed to set thread priority %d : %s (%d)\n", prio, strerror(err), err);
        return false;
    }

    return true;
}

#elif defined(__linux__)
// TODO: this may not work on BSD, to be verified

static bool ggml_thread_apply_affinity(const bool * mask) {
    cpu_set_t cpuset;
    int err;

    CPU_ZERO(&cpuset);

    for (uint32_t i = 0; i < GGML_MAX_N_THREADS; i++) {
        if (mask[i]) {
            GGML_PRINT_DEBUG("Thread %lx: adding %d to cpuset\n", pthread_self(), i);
            CPU_SET(i, &cpuset);
        }
    }

#ifdef __ANDROID__
    err = sched_setaffinity(0, sizeof(cpuset), &cpuset);
    if (err < 0) {
        err = errno;
    }
#else
    err = pthread_setaffinity_np(pthread_self(), sizeof(cpuset), &cpuset);
#endif
    if (err != 0) {
        fprintf(stderr, "warn: failed to set affinity mask 0x%llx : %s (%d)\n", (unsigned long long)mask, strerror(err), err);
        return false;
    }

    return true;
}

static bool ggml_thread_apply_priority(int32_t prio) {
    struct sched_param p;
    int32_t policy = SCHED_OTHER;
    switch (prio) {
        case GGML_SCHED_PRIO_LOW:      policy = SCHED_BATCH; p.sched_priority = 0;  break;
        case GGML_SCHED_PRIO_NORMAL:   policy = SCHED_OTHER; p.sched_priority = 0;  break;
        case GGML_SCHED_PRIO_MEDIUM:   policy = SCHED_FIFO;  p.sched_priority = 40; break;
        case GGML_SCHED_PRIO_HIGH:     policy = SCHED_FIFO;  p.sched_priority = 80; break;
        case GGML_SCHED_PRIO_REALTIME: policy = SCHED_FIFO;  p.sched_priority = 90; break;
    }

    if (prio == GGML_SCHED_PRIO_NORMAL) {
        // Keep inherited policy/priority
        return true;
    }

    int32_t err = pthread_setschedparam(pthread_self(), policy, &p);
    if (err != 0) {
        fprintf(stderr, "warn: failed to set thread priority %d : %s (%d)\n", prio, strerror(err), err);
        return false;
    }

    return true;
}

#else // unsupported platforms

static bool ggml_thread_apply_affinity(const bool * mask) {
    UNUSED(mask);
    return true;
}

static bool ggml_thread_apply_priority(int32_t prio) {
    UNUSED(prio);
    return true;
}

#endif

static bool ggml_thread_cpumask_is_valid(const bool * mask) {
    for (int i = 0; i < GGML_MAX_N_THREADS; i++) {
        if (mask[i]) { return true; }
    }
    return false;
}

static void ggml_thread_cpumask_next(const bool * global_mask, bool * local_mask, bool strict, int32_t* iter) {
    if (!strict) {
        memcpy(local_mask, global_mask, GGML_MAX_N_THREADS);
        return;
    } else {
        memset(local_mask, 0, GGML_MAX_N_THREADS);
        int32_t base_idx = *iter;
        for (int32_t i = 0; i < GGML_MAX_N_THREADS; i++) {
            int32_t idx = base_idx + i;
            if (idx >= GGML_MAX_N_THREADS) {
                // Just a cheaper modulo
                idx -= GGML_MAX_N_THREADS;
            }
            if (global_mask[idx]) {
                local_mask[idx] = 1;
                *iter = idx + 1;
                return;
            }
        }
    }
}

void ggml_threadpool_free(struct ggml_threadpool* threadpool) {
    if (!threadpool) return;

    const int n_threads = threadpool->n_threads;

#ifndef GGML_USE_OPENMP
    struct ggml_compute_state* workers = threadpool->workers;

    ggml_mutex_lock(&threadpool->mutex);

    threadpool->stop = true;
    threadpool->pause = false;

    ggml_cond_broadcast(&threadpool->cond);
    ggml_mutex_unlock(&threadpool->mutex);

    for (int j = 1; j < n_threads; j++) {
        int32_t rc = ggml_thread_join(workers[j].thrd, NULL);
        GGML_ASSERT(rc == GGML_EXIT_SUCCESS || rc == GGML_EXIT_ABORTED);
        UNUSED(rc);
    }

    ggml_mutex_destroy(&threadpool->mutex);
    ggml_cond_destroy(&threadpool->cond);
#endif // GGML_USE_OPENMP

    const size_t workers_size = sizeof(struct ggml_compute_state) * n_threads;
    ggml_aligned_free(threadpool->workers, workers_size);
    ggml_aligned_free(threadpool, sizeof(struct ggml_threadpool));
}

#ifndef GGML_USE_OPENMP
// pause/resume must be called under mutex
static void ggml_threadpool_pause_locked(struct ggml_threadpool * threadpool) {
    GGML_PRINT_DEBUG("Pausing threadpool\n");
    threadpool->pause = true;
    ggml_cond_broadcast(&threadpool->cond);
}

static void ggml_threadpool_resume_locked(struct ggml_threadpool * threadpool) {
    GGML_PRINT_DEBUG("Resuming threadpool\n");
    threadpool->pause = false;
    ggml_cond_broadcast(&threadpool->cond);
}
#endif

void ggml_threadpool_pause(struct ggml_threadpool * threadpool) {
#ifndef GGML_USE_OPENMP
    ggml_mutex_lock(&threadpool->mutex);
    if (!threadpool->pause) {
       ggml_threadpool_pause_locked(threadpool);
    }
    ggml_mutex_unlock(&threadpool->mutex);
#else
    UNUSED(threadpool);
#endif
}

void ggml_threadpool_resume(struct ggml_threadpool * threadpool) {
#ifndef GGML_USE_OPENMP
    ggml_mutex_lock(&threadpool->mutex);
    if (threadpool->pause) {
       ggml_threadpool_resume_locked(threadpool);
    }
    ggml_mutex_unlock(&threadpool->mutex);
#else
    UNUSED(threadpool);
#endif
}

struct ggml_cplan ggml_graph_plan(
          const struct ggml_cgraph * cgraph,
                               int   n_threads,
            struct ggml_threadpool * threadpool) {

    if (threadpool == NULL) {
        //GGML_PRINT_DEBUG("Threadpool is not specified. Will create a disposable threadpool : n_threads %d\n", n_threads);
    }
    if (n_threads <= 0) {
        n_threads = threadpool ? threadpool->n_threads : GGML_DEFAULT_N_THREADS;
    }

#if defined(__EMSCRIPTEN__) && !defined(__EMSCRIPTEN_PTHREADS__)
    // Emscripten without pthreads support can only use a single thread
    n_threads = 1;
#endif

#if defined(__wasi__)
    // WASI doesn't support parallelism yet
    n_threads = 1;
#endif

    size_t work_size = 0;

    struct ggml_cplan cplan;
    memset(&cplan, 0, sizeof(struct ggml_cplan));

    int max_tasks = 1;

    // thread scheduling for the different operations + work buffer size estimation
    for (int i = 0; i < cgraph->n_nodes; i++) {
        struct ggml_tensor * node = cgraph->nodes[i];

        // skipped nodes should not wake threads or grow the work buffer
        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }

        const int n_tasks = ggml_get_n_tasks(node, n_threads);

        max_tasks = MAX(max_tasks, n_tasks);

        size_t cur = 0;

        if (!ggml_cpu_extra_work_size(n_threads, node, &cur)) {
            switch (node->op) {
                case GGML_OP_CPY:
                case GGML_OP_DUP:
                    {
                        if (ggml_is_quantized(node->type) ||
                            // F16 -> BF16 and BF16 -> F16 copies go through intermediate F32
                            (node->src[0]->type == GGML_TYPE_F16  && node->src[1] && node->src[1]->type == GGML_TYPE_BF16) ||
                            (node->src[0]->type == GGML_TYPE_BF16 && node->src[1] && node->src[1]->type == GGML_TYPE_F16) ||
                            // conversion between F32 and I32
                            (node->src[0]->type == GGML_TYPE_F32 && node->src[1] && node->src[1]->type == GGML_TYPE_I32) ||
                            (node->src[0]->type == GGML_TYPE_I32 && node->src[1] && node->src[1]->type == GGML_TYPE_F32)) {
                            cur = ggml_type_size(GGML_TYPE_F32) * node->ne[0] * n_tasks;
                        }
                    } break;
                case GGML_OP_ADD:
                case GGML_OP_ADD_ID:
                    {
                        if (ggml_is_quantized(node->src[0]->type) || ggml_needs_scale(node->src[0]->type)) {
                            cur = ggml_type_size(GGML_TYPE_F32) * node->src[0]->ne[0] * n_tasks;
                        }
                    } break;
                case GGML_OP_ACC:
                    {
                        if (ggml_is_quantized(node->src[0]->type)) {
                            cur = ggml_type_size(GGML_TYPE_F32) * node->src[1]->ne[0] * n_tasks;
                        }
                    } break;
                case GGML_OP_COUNT_EQUAL:
                    {
                        cur = ggml_type_size(node->type)*n_tasks;
                    } break;
                case GGML_OP_MUL_MAT:
                    {
                        const enum ggml_type vec_dot_type = type_traits_cpu[node->src[0]->type].vec_dot_type;
                        if (node->src[1]->type != vec_dot_type) {
                            cur = ggml_row_size(vec_dot_type, ggml_nelements(node->src[1]));
                        }
                        // Workspace for tiled (see tiled.h)
                        cur = GGML_PAD(cur, 64);
                        cur += ggml_tiled_wdata_size(n_tasks, node);
                    } break;
                case GGML_OP_MUL_MAT_ID:
                    {
                        cur = 0;
                        const struct ggml_tensor * src0 = node->src[0];
                        const struct ggml_tensor * src1 = node->src[1];
                        const struct ggml_tensor * ids = node->src[2];
                        const enum ggml_type vec_dot_type = type_traits_cpu[src0->type].vec_dot_type;
                        const int n_as = src0->ne[2];
                        // src1
                        if (src1->type != vec_dot_type) {
                            cur += ggml_row_size(vec_dot_type, ggml_nelements(src1)) + sizeof(int64_t);
                        }
                        // matrix_row_counts
                        cur += n_as * sizeof(int64_t) + sizeof(int64_t);
                        // matrix_rows
                        cur += n_as*ids->ne[0]*ids->ne[1]*sizeof(struct mmid_row_mapping) + sizeof(int64_t);
                        // atomic_current_chunk
                        cur += CACHE_LINE_SIZE*n_as + CACHE_LINE_SIZE;
                        // aidevgenengine: AIDEV_EXPERT_CHUNK global queue counter (one cache
                        // line, reserved unconditionally -- see ggml_compute_forward_mul_mat_id())
                        cur += CACHE_LINE_SIZE;
                        // Workspace for tiled (see tiled.h)
                        cur = GGML_PAD(cur, 64);
                        cur += ggml_tiled_wdata_size(n_tasks, node);
                    } break;
                case GGML_OP_MOE_FUSED_UP_GATE:
                    {
                        // same layout as GGML_OP_MUL_MAT_ID, minus the "tiled" reservation (this op never
                        // dispatches through the tiled path, so no workspace for it is needed): one quantized copy of the activation
                        // (src[2], shared by the up and gate matmuls) + matrix_row_counts + matrix_rows +
                        // atomic_current_chunk
                        cur = 0;
                        const struct ggml_tensor * src0_up = node->src[0];
                        const struct ggml_tensor * src1    = node->src[2]; // activations
                        const struct ggml_tensor * ids      = node->src[3];
                        const enum ggml_type vec_dot_type = type_traits_cpu[src0_up->type].vec_dot_type;
                        const int n_as = src0_up->ne[2];
                        // src1
                        if (src1->type != vec_dot_type) {
                            cur += ggml_row_size(vec_dot_type, ggml_nelements(src1)) + sizeof(int64_t);
                        }
                        // matrix_row_counts
                        cur += n_as * sizeof(int64_t) + sizeof(int64_t);
                        // matrix_rows
                        cur += n_as*ids->ne[0]*ids->ne[1]*sizeof(struct mmid_row_mapping) + sizeof(int64_t);
                        // atomic_current_chunk
                        cur += CACHE_LINE_SIZE*n_as + CACHE_LINE_SIZE;
                    } break;
                case GGML_OP_OUT_PROD:
                    {
                        if (ggml_is_quantized(node->src[0]->type) || ggml_needs_scale(node->src[0]->type) ||
                            node->src[0]->type == GGML_TYPE_F16) {
                            cur = ggml_type_size(GGML_TYPE_F32) * node->src[0]->ne[0] * n_tasks;
                        }
                    } break;
                case GGML_OP_SET_ROWS:
                    {
                        if ((node->src[0]->type == GGML_TYPE_F16  && node->type != GGML_TYPE_F16) ||
                            (node->src[0]->type == GGML_TYPE_BF16 && node->type != GGML_TYPE_BF16)) {
                            cur = ggml_type_size(GGML_TYPE_F32) * node->src[0]->ne[0] * n_tasks;
                        }
                    } break;
                case GGML_OP_SOFT_MAX:
                case GGML_OP_ROPE:
                case GGML_OP_ROPE_BACK:
                    {
                        cur = ggml_type_size(GGML_TYPE_F32) * node->ne[0] * n_tasks;
                    } break;
                case GGML_OP_CONV_TRANSPOSE_1D:
                    {
                        GGML_ASSERT(node->src[0]->ne[3] == 1);
                        GGML_ASSERT(node->src[1]->ne[2] == 1);
                        GGML_ASSERT(node->src[1]->ne[3] == 1);

                        const int64_t ne00 = node->src[0]->ne[0];  // K
                        const int64_t ne01 = node->src[0]->ne[1];  // Cout
                        const int64_t ne02 = node->src[0]->ne[2];  // Cin
                        const int64_t ne10 = node->src[1]->ne[0];  // L
                        const int64_t ne11 = node->src[1]->ne[1];  // Cin

                        if ((node->src[0]->type == GGML_TYPE_F16 ||
                             node->src[0]->type == GGML_TYPE_BF16) &&
                            node->src[1]->type == GGML_TYPE_F32) {
                            cur += sizeof(float)*ne10*ne11;
                            cur += sizeof(ggml_fp16_t)*ne00*ne01*ne02;
                        } else if (node->src[0]->type == GGML_TYPE_F32 &&
                                   node->src[1]->type == GGML_TYPE_F32) {
                            cur += sizeof(float)*ne00*ne01*ne02;
                            cur += sizeof(float)*ne10*ne11;
                        } else {
                            GGML_ABORT("fatal error");
                        }
                    } break;
                case GGML_OP_CONV_2D:
                case GGML_OP_CONV_3D:
                    {
                        cur = GGML_IM2COL_WORK_SIZE;
                    } break;
                case GGML_OP_CONV_TRANSPOSE_2D:
                    {
                        const int64_t ne00 = node->src[0]->ne[0]; // W
                        const int64_t ne01 = node->src[0]->ne[1]; // H
                        const int64_t ne02 = node->src[0]->ne[2]; // Channels Out
                        const int64_t ne03 = node->src[0]->ne[3]; // Channels In

                        const int64_t ne10 = node->src[1]->ne[0]; // W
                        const int64_t ne11 = node->src[1]->ne[1]; // H
                        const int64_t ne12 = node->src[1]->ne[2]; // Channels In
                        const int64_t ne13 = node->src[1]->ne[3]; // Batch

                        GGML_ASSERT(node->src[0]->type == GGML_TYPE_F16 || node->src[0]->type == GGML_TYPE_F32);
                        GGML_ASSERT(node->src[1]->type == GGML_TYPE_F32);

                        cur += sizeof(float) * ne10 * ne11 * ne12 * ne13;
                        cur += ggml_type_size(node->src[0]->type) * ne00 * ne01 * ne02 * ne03;

                    } break;
                case GGML_OP_TOP_K:
                    {
                        cur += sizeof(int32_t)*node->src[0]->ne[0]*n_tasks;
                    } break;
                case GGML_OP_CUSTOM:
                    {
                        cur += ggml_cpu_internal_op_work_size(node, n_tasks);
                    } break;
                case GGML_OP_FLASH_ATTN_EXT:
                    {
                        const int64_t neq2 = node->src[0]->ne[2]; // number of query heads
                        const int64_t DK = node->src[1]->ne[0];
                        const int64_t DV = node->src[2]->ne[0];

                        // Tiled flash attention scratch (tile sizes defined in common.h)
                        // Per-thread: Q_q + KQ + mask + VKQ32 + V32 + K_f32 + k_tmp + padding
                        size_t prefill  = sizeof(float)*(GGML_FA_TILE_Q*DK + 2*GGML_FA_TILE_Q*GGML_FA_TILE_KV + GGML_FA_TILE_Q*DV + GGML_FA_TILE_KV*DV + GGML_FA_TILE_KV*DK + DK)*n_tasks;

                        // Decode path: n_kv_chunks = n_tasks (one chunk per thread)
                        // Per-thread: VKQ accmulator (DV), partial M, partial S + intra-thread scratch for V, Q and VKQ
                        size_t n_chunks = n_tasks;
                        size_t decode   = sizeof(float)*(neq2*n_chunks*(2+DV) + n_tasks*(DK + 2*DV));

                        cur += MAX(prefill, decode);
                    } break;
                case GGML_OP_FLASH_ATTN_BACK:
                    {
                        const int64_t    D = node->src[0]->ne[0];
                        const int64_t ne11 = ggml_up(node->src[1]->ne[1], GGML_SOFT_MAX_UNROLL);
                        const int64_t mxDn = MAX(D, ne11) * 2; // *2 because of S and SM in ggml_compute_forward_flash_attn_back
                        if (node->src[1]->type == GGML_TYPE_F32) {
                            cur  = sizeof(float)*mxDn*n_tasks; // TODO: this can become (n_tasks-1)
                            cur += sizeof(float)*mxDn*n_tasks; // this is overestimated by x2
                        } else if (node->src[1]->type == GGML_TYPE_F16) {
                            cur  = sizeof(float)*mxDn*n_tasks; // TODO: this can become (n_tasks-1)
                            cur += sizeof(float)*mxDn*n_tasks; // this is overestimated by x2
                        } else if (node->src[1]->type == GGML_TYPE_BF16) {
                            cur  = sizeof(float)*mxDn*n_tasks; // TODO: this can become (n_tasks-1)
                            cur += sizeof(float)*mxDn*n_tasks; // this is overestimated by x2
                        }
                    } break;

                case GGML_OP_CROSS_ENTROPY_LOSS:
                    {
                        cur = ggml_type_size(node->type)*(n_tasks + node->src[0]->ne[0]*n_tasks);
                    } break;
                case GGML_OP_GATED_DELTA_NET:
                    {
                        const int64_t S_v  = node->src[2]->ne[0];
                        const int64_t K    = ggml_get_op_params_i32(node, 0);
                        const bool    keep = node->src[6] && ggml_get_op_params_i32(node, 2) != 0;
                        const int64_t per_thread = S_v + (K > 1 || keep ? S_v * S_v : 0) + (node->src[0]->type != GGML_TYPE_F32 ? 3 * S_v : 0);
                        cur = per_thread * sizeof(float) * n_tasks;
                    } break;
                case GGML_OP_COUNT:
                    {
                        GGML_ABORT("fatal error");
                    }
                case GGML_OP_LIGHTNING_INDEXER:
                    {
                        // temp buffer for dequantizing lightning indexer keys
                        const int64_t ne10 = node->src[1]->ne[0];
                        cur += sizeof(float)*ne10*n_tasks;
                    } break;
                default:
                    break;
            }
        }

        work_size = MAX(work_size, cur);
    }

    if (work_size > 0) {
        work_size += CACHE_LINE_SIZE*(n_threads);
    }

    cplan.threadpool = threadpool;
    cplan.n_threads  = MIN(max_tasks, n_threads);
    cplan.work_size  = work_size;
    cplan.work_data  = NULL;

    return cplan;
}


// aidevgenengine (gdncpy): env flag, read once and cached. Unset/0 = today's code
// path, byte-for-byte unchanged: ggml_aidev_gdn_find_state_cpy() below is never even called, so every
// GATED_DELTA_NET node dispatches exactly as before and the separate state-cpy node still runs. Set
// to 1 = attempt the match for every GATED_DELTA_NET node; any node the matcher rejects (replay
// keep==true, K>1, an F16 cache, or any shape/alias mismatch) still falls back to the unfused
// dispatch for that node, so this is "exact by default, off by default" enforced per node.
static int aidev_gdn_state_direct_enabled(void) {
    static int v = -1;
    if (v < 0) {
        const char * e = getenv("AIDEV_GDN_STATE_DIRECT");
        v = e && atoi(e) ? 1 : 0;
    }
    return v;
}

// aidevgenengine (piece folds, round 9 item 4.4, AIDEV_SMALLFOLDS): gates the RMS_NORM + SCALE
// fusion added to ggml_cpu_try_fuse_ops() below (build_gdn_l2_norm's trailing ggml_scale, models.h).
// Read once and cached; unset/0 = today's path (RMS_NORM and SCALE dispatched as two separate nodes,
// each with its own barrier), byte-for-byte unchanged.
static int ggml_aidev_smallfolds_enabled(void) {
    static int v = -1;
    if (v < 0) {
        const char * e = getenv("AIDEV_SMALLFOLDS");
        v = e && atoi(e) ? 1 : 0;
    }
    return v;
}

// aidevgenengine (gdncpy, AIDEV_GDN_STATE_DIRECT): detect a GATED_DELTA_NET node whose final-state
// tail is drained by exactly one ggml_cpy into the persistent recurrent-state cache cell it was
// itself read from. Every qwen4exp caller reaches the op's state input (src[5]) via
// llm_graph_context::build_rs()'s from_cache branch (src/llama-graph.cpp:4349-4363), which hands
// back a direct view into that same cache cell rather than a gathered copy -- so "the cpy's
// destination is the same memory src[5] was read from" is provably true here, not merely "the two
// regions don't overlap". When matched, ggml_compute_forward_gated_delta_net_one_chunk (ops.cpp)
// writes the new state straight into that cell instead of into this op's own output tensor, and the
// caller below (ggml_cpu_try_fuse_ops) skips the cpy node entirely.
//
// Modelled on two structurally equivalent matchers already in this tree:
//   - third_party/ik_llama.cpp ggml/src/ggml.c:26372-26419 ggml_delta_net_find_state_cpy (MIT,
//     notice kept in licenses/): the general shape of the match -- walk past view/reshape/permute
//     no-ops, require exactly one CPY next, require dst->data == state-input->data.
//   - this repo's own ggml/src/ggml-cuda/fusion.cu:412-513 ggml_cuda_try_gdn_cache_fusion: the
//     tail-offset / state-size arithmetic for this specific op (S_v, H, tail_off, state_size,
//     op_params[0] == K), which that CUDA matcher already had to derive for GGML_OP_GATED_DELTA_NET.
// Changed from both: adds an ggml_node_get_use_count() check that neither reference performs (both
// their own comments flag "nothing checks the copy is the tail's only reader" as an open gap; see
// the gdncpy commit notes for why it is only partially closeable in general); requires K == 1
// (qwen4exp's only configuration, via ggml_gated_delta_net_ext).
//
// rs_replay (src[6] != NULL, see src/models/delta-net-base.cpp build_recurrent_attn_replay()) is
// matched too, covering BOTH its keep sub-cases, because the graph pattern this function looks for
// is identical either way -- build_recurrent_attn_replay() always emits exactly one
// ggml_cpy(new_state, state_dst) regardless of keep, at the same tail offset, and state_dst is a
// view of the same ssm_states_all tensor at the same kv_head as the state input (same build_rs()
// call as the non-replay path). What differs is only how the kernel (ops.cpp) uses that fact:
//   - keep == false: a full in-place redirect, same as non-replay -- the whole call (any pending
//     replay included) runs directly in the cache cell, and the copy-in is skipped too.
//   - keep == true: the kernel still copies the old state into scratch (it needs a copy separate
//     from the cache to keep mutating for the new, not-yet-committed tokens afterward), but the
//     mid-stream "committed state" snapshot it writes partway through is redirected straight into
//     the cache cell instead of this op's own output tail -- this is the one write that corresponds
//     to the cpy being skipped (ggml_gated_delta_net_ext's replay-with-keep always commits exactly
//     that snapshot, never anything from after it -- see delta-net-base.cpp build_recurrent_attn_
//     replay(), the "new_state" view is always at this offset regardless of keep).
// See the gdncpy commit notes for the production-traffic finding that made this matter: MTP decode
// (common/common.h need_n_rs_seq() == draft.n_max > 0) sets cparams.rs_replay for the whole
// context, so every main-model GDN node is a replay node, and (for draft_n_max == 1) the common
// decode-step shape hits keep == true, not keep == false -- so a non-replay-only matcher fuses
// nothing in that configuration.
static int ggml_aidev_gdn_find_state_cpy(const struct ggml_cgraph * cgraph, int node_idx) {
    const struct ggml_tensor * gdn = cgraph->nodes[node_idx];
    GGML_ASSERT(gdn->op == GGML_OP_GATED_DELTA_NET);

    if (gdn->type != GGML_TYPE_F32 || (gdn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return -1;
    }

    const int64_t K = ggml_get_op_params_i32(gdn, 0);
    if (K != 1) {
        return -1; // multi-slot snapshots: not this model's configuration, not proven safe here
    }

    const struct ggml_tensor * src_state = gdn->src[5];
    if (src_state->type != GGML_TYPE_F32 || !ggml_is_contiguous(src_state)) {
        return -1; // AIDEV_DELTANET_F16 cache (or any non-F32 state): no raw in-place write possible
    }

    const struct ggml_tensor * src_v = gdn->src[2];
    const int64_t S_v      = src_v->ne[0];
    const int64_t H        = src_v->ne[1];
    const int64_t n_tokens = src_v->ne[2];
    const int64_t n_seqs   = src_v->ne[3];

    const size_t tail_off   = ggml_row_size(GGML_TYPE_F32, S_v * H * n_tokens * n_seqs);
    const size_t state_size = ggml_row_size(GGML_TYPE_F32, S_v * S_v * H * n_seqs);

    if (tail_off + state_size != ggml_nbytes(gdn)) {
        return -1;
    }

    // the cpy must be the first real node after gdn (skip view/reshape/permute/none no-ops)
    const struct ggml_tensor * cpy      = NULL;
    int                        view_idx = -1;
    int j = node_idx + 1;
    for (; j < cgraph->n_nodes; j++) {
        const struct ggml_tensor * n = cgraph->nodes[j];
        if (ggml_op_is_empty(n->op)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return -1;
        }
        cpy = n;
        break;
    }
    if (cpy == NULL) {
        return -1;
    }

    const struct ggml_tensor * src = cpy->src[0];
    const struct ggml_tensor * dst = cpy->src[1];

    // src must be exactly gdn's state tail, reached only through the no-ops just walked over
    if (src->view_src != gdn || src->view_offs != tail_off || !ggml_is_contiguous(src) ||
        ggml_nbytes(src) != state_size || (src->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return -1;
    }
    for (int k = node_idx + 1; k < j; k++) {
        if (cgraph->nodes[k] == src) {
            view_idx = k;
            break;
        }
    }
    if (view_idx < 0) {
        return -1; // src isn't one of the nodes just walked over -- stay safe and bail
    }
    // the tail view must have exactly one reader: this cpy. Neither reference matcher checks this;
    // it's cheap here because ggml already tracks per-tensor use counts for us.
    if (ggml_node_get_use_count(cgraph, view_idx) != 1) {
        return -1;
    }

    // dst must be the exact memory the kernel reads the OLD state from (see the function comment)
    if (dst->type != GGML_TYPE_F32 || dst->data == NULL || !ggml_is_contiguous(dst) ||
        ggml_nbytes(dst) != state_size || dst->data != src_state->data) {
        return -1;
    }
    // defensive: the destination must not land on any OTHER input the kernel still reads during
    // this call (q, k, v, g, beta, and under rs_replay the pending-token inputs pend_k/pend_v/
    // pend_gb/n_rep) -- structurally impossible (separate buffers entirely) but cheap to check
    // explicitly, per the task's own exactness requirement. src[5] (src_state) is deliberately
    // excluded: that is exactly the aliasing this match requires.
    for (int s = 0; s < GGML_MAX_SRC; s++) {
        if (s == 5) {
            continue;
        }
        if (gdn->src[s] && dst->data == gdn->src[s]->data) {
            return -1;
        }
    }

    return j - node_idx;
}

// Try to fuse the current node with subsequent nodes for better performance.
// Returns the number of nodes skipped by fusion (>=1), or 0 if no fusion was applied.
static bool ggml_cpu_disable_fusion = false;  // initialized once in ggml_cpu_init(), read-only afterwards

static int ggml_cpu_try_fuse_ops(
        const struct ggml_cgraph * cgraph,
        const int node_n,
        const struct ggml_compute_params * params,
        const struct ggml_cplan * cplan) {

    if (ggml_cpu_disable_fusion || cplan->use_ref) {
        return 0;
    }

    struct ggml_tensor * node = cgraph->nodes[node_n];

    if (node->op == GGML_OP_RMS_NORM) {
        // RMS_NORM + MUL fusion
        const enum ggml_op fuse_ops[] = { GGML_OP_RMS_NORM, GGML_OP_MUL };
        if (ggml_can_fuse(cgraph, node_n, fuse_ops, 2)) {
            struct ggml_tensor * mul_node = cgraph->nodes[node_n + 1];
            const struct ggml_tensor * mul_w = (mul_node->src[0] == node)
                ? mul_node->src[1] : mul_node->src[0];
            if (node->src[0]->type  == GGML_TYPE_F32 &&
                mul_node->type      == GGML_TYPE_F32 &&
                mul_w->type         == GGML_TYPE_F32 &&
                mul_w->ne[0]        == node->ne[0]   &&
                mul_w->nb[0]        == sizeof(float)) {

                ggml_compute_forward_rms_norm_mul_fused(params, node, mul_node);
                return 1;
            }
        }

        // aidevgenengine (piece folds, item 2a, AIDEV_SMALLFOLDS): RMS_NORM + SCALE fusion.
        // build_gdn_l2_norm (src/models/models.h) emits exactly
        // `ggml_scale(ggml_rms_norm(x, eps/n), 1/sqrt(n))` -- the same shape of opportunity as the
        // RMS_NORM+MUL fusion just above, with a constant multiplier (SCALE's own op_params[0])
        // instead of a per-element weight tensor. ggml_can_fuse() already enforces single-use and
        // the SCALE node being this RMS_NORM's only consumer, so the match is exactly as safe as the
        // MUL case; the extra sc_b == 0.0f check below rejects a (here unused) biased ggml_scale_bias
        // node, which this fuse does not implement.
        if (ggml_aidev_smallfolds_enabled()) {
            const enum ggml_op fuse_ops_scale[] = { GGML_OP_RMS_NORM, GGML_OP_SCALE };
            if (ggml_can_fuse(cgraph, node_n, fuse_ops_scale, 2)) {
                struct ggml_tensor * scale_node = cgraph->nodes[node_n + 1];
                // only the bias gates the match here; the scale factor itself (op_params[0]) is
                // re-read independently by ggml_compute_forward_rms_norm_scale_fused() below.
                float sc_b = 0.0f;
                memcpy(&sc_b, (const float *) scale_node->op_params + 1, sizeof(float));
                if (node->src[0]->type == GGML_TYPE_F32 &&
                    scale_node->type   == GGML_TYPE_F32 &&
                    sc_b == 0.0f) {

                    ggml_compute_forward_rms_norm_scale_fused(params, node, scale_node);
                    return 1;
                }
            }
        }
    }

    // aidevgenengine (gdncpy, AIDEV_GDN_STATE_DIRECT): GATED_DELTA_NET + its state-cpy -> write the
    // state straight into the cache and skip the cpy node. See ggml_aidev_gdn_find_state_cpy() above
    // for the matcher and ggml_compute_forward_gated_delta_net_one_chunk() (ops.cpp) for the kernel
    // side (gated behind the op_params[3] field, set only on the on-stack `fused` copy below to the
    // number of nodes skipped -- see the proof lines in ggml_compute_forward_gated_delta_net_one_chunk()).
    if (node->op == GGML_OP_GATED_DELTA_NET && aidev_gdn_state_direct_enabled()) {
        // ggml_aidev_gdn_find_state_cpy() returns the DISTANCE from node_n to the cpy node (the
        // number of nodes to skip), not an index -- see its own `return j - node_idx;` above. The
        // caller must use that value as-is: subtracting node_n a second time (the bug this fixes)
        // turned any GDN node past index 0 into a negative "not fused" result, so the fused kernel
        // ran AND the normal (unfused) kernel + cpy ran again on the state the fused pass already
        // advanced in place -- with no barrier between the two passes, a thread race on top of it.
        const int n_skip = ggml_aidev_gdn_find_state_cpy(cgraph, node_n);
        if (n_skip >= 1) {
            GGML_ASSERT(cgraph->nodes[node_n + n_skip]->op == GGML_OP_CPY);
            struct ggml_tensor fused = *node;
            ggml_set_op_params_i32(&fused, 3, n_skip);
            ggml_compute_forward_gated_delta_net(params, &fused);
            return n_skip;
        }
    }

    return 0;
}

// aidevgenengine: AIDEV_OP_TIME -- flag-gated per-(op,type) CPU timer (piece optime). Diagnostic-only: it
// never changes a tensor value or control flow (the ggml_barrier() calls below run unconditionally either
// way; this only adds ggml_time_us() reads and bookkeeping around them) and only ever writes to stderr.
// Off by default/unset (rule 1): the whole block is gated behind one cached bool checked once per thread per
// graph-compute call (ggml_aidev_op_time_enabled()), so the off path costs a single untaken `&&` per node --
// no extra clock reads, no table writes.
//
// Purpose: measure, on the real model, whether Q5_K/Q6_K matmuls (no AVX2 kernel in this engine, scalar C
// fallback) take a disproportionate share of decode time relative to their byte share. Buckets wall-clock
// time by (op type, weight quant type) for the matmul family so those quant types can be compared directly;
// every other op is bucketed by op type alone (quant type is meaningless for e.g. ADD or SOFT_MAX).
//
// Only thread ith==0 times and accumulates (see the loop below): the ggml_barrier() that bounds each node's
// work guarantees every thread has finished that node once thread 0's own barrier call returns, so timing
// from thread 0 around "compute + barrier" approximates the node's real wall-clock cost without needing
// per-thread aggregation. Since only ith==0 ever writes g_aidev_op_time_table, the plain (non-atomic)
// increments are safe only under that single-writer invariant -- if that ever changes, these must become
// atomic or per-thread.
struct ggml_aidev_op_time_bucket {
    uint64_t count;
    int64_t  total_us;
    int64_t  bar_us;    // DLD g2: part of total_us spent waiting at the barrier after the op (thread 0)
};

// one extra column past GGML_TYPE_COUNT is the "N/A" bucket for every op outside the matmul family below
#define GGML_AIDEV_OP_TIME_NA_TYPE GGML_TYPE_COUNT

static struct ggml_aidev_op_time_bucket g_aidev_op_time_table[GGML_OP_COUNT][GGML_TYPE_COUNT + 1];
static int64_t  g_aidev_op_time_grand_total_us  = 0;
static int64_t  g_aidev_op_time_grand_bar_us    = 0;  // DLD g2
static uint64_t g_aidev_op_time_graph_computes  = 0;

static int ggml_aidev_op_time_enabled(void) {
    static int v = -1;
    if (v < 0) {
        const char * e = getenv("AIDEV_OP_TIME");
        v = (e && atoi(e)) ? 1 : 0;
    }
    return v;
}

// Optional periodic printout: AIDEV_OP_TIME_EVERY_N=<n> prints a running summary every n graph computes, in
// addition to the single atexit() flush below. Useful for a long-lived process (e.g. llama-server) that is
// stopped by signal rather than a normal exit(), so the atexit hook never fires. 0/unset = periodic printing
// disabled (the atexit flush still happens).
static int ggml_aidev_op_time_every_n(void) {
    static int v = -1;
    if (v < 0) {
        const char * e = getenv("AIDEV_OP_TIME_EVERY_N");
        const int n = e ? atoi(e) : 0;
        v = n > 0 ? n : 0;
    }
    return v;
}

// Weight operand for the matmul-family ops is src[0] in this codebase for all three:
//   GGML_OP_MUL_MAT             -- ggml_compute_forward_mul_mat: src[0]=weight, src[1]=activations
//   GGML_OP_MUL_MAT_ID          -- ggml_compute_forward_mul_mat_id (above): src[0]=experts weight,
//                                  src[1]=activations, src[2]=ids
//   GGML_OP_MOE_FUSED_UP_GATE   -- ggml_compute_forward_moe_fused_up_gate (above, AIDEV_FUSED_MOE):
//                                  src[0]=up_exps, src[1]=gate_exps, src[2]=activations, src[3]=ids
static inline int ggml_aidev_op_time_type_idx(const struct ggml_tensor * node) {
    switch (node->op) {
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_MOE_FUSED_UP_GATE:
            return node->src[0] ? (int) node->src[0]->type : GGML_AIDEV_OP_TIME_NA_TYPE;
        default:
            return GGML_AIDEV_OP_TIME_NA_TYPE;
    }
}

// single-writer (ith==0 only, enforced by the caller); plain increments are intentional, see note above
static inline void ggml_aidev_op_time_add(const struct ggml_tensor * node, int64_t elapsed_us, int64_t bar_us) {
    if (elapsed_us < 0) {
        elapsed_us = 0; // guard against a backwards clock; never let it corrupt the grand total
    }
    if (bar_us < 0 || bar_us > elapsed_us) {
        bar_us = bar_us < 0 ? 0 : elapsed_us;
    }
    const int op       = (int) node->op;
    const int type_idx  = ggml_aidev_op_time_type_idx(node);

    g_aidev_op_time_table[op][type_idx].count    += 1;
    g_aidev_op_time_table[op][type_idx].total_us += elapsed_us;
    g_aidev_op_time_table[op][type_idx].bar_us   += bar_us;
    g_aidev_op_time_grand_total_us               += elapsed_us;
    g_aidev_op_time_grand_bar_us                 += bar_us;
}

struct ggml_aidev_op_time_row {
    int      op;
    int      type_idx;
    uint64_t count;
    int64_t  total_us;
    int64_t  bar_us;
};

static int ggml_aidev_op_time_cmp_desc(const void * a, const void * b) {
    const struct ggml_aidev_op_time_row * ra = (const struct ggml_aidev_op_time_row *) a;
    const struct ggml_aidev_op_time_row * rb = (const struct ggml_aidev_op_time_row *) b;
    if (ra->total_us == rb->total_us) {
        return 0;
    }
    return ra->total_us > rb->total_us ? -1 : 1;
}

// Prints the cumulative (never reset) per-(op,type) breakdown to stderr, sorted descending by total time.
// Called from the atexit() hook below (guaranteed single flush at normal process exit) and, if
// AIDEV_OP_TIME_EVERY_N is set, every n graph computes as well.
static void ggml_aidev_op_time_print(const char * reason) {
    static struct ggml_aidev_op_time_row rows[GGML_OP_COUNT * (GGML_TYPE_COUNT + 1)];
    int n_rows = 0;

    for (int op = 0; op < GGML_OP_COUNT; op++) {
        for (int t = 0; t <= GGML_TYPE_COUNT; t++) {
            if (g_aidev_op_time_table[op][t].count == 0) {
                continue;
            }
            rows[n_rows].op       = op;
            rows[n_rows].type_idx = t;
            rows[n_rows].count    = g_aidev_op_time_table[op][t].count;
            rows[n_rows].total_us = g_aidev_op_time_table[op][t].total_us;
            rows[n_rows].bar_us   = g_aidev_op_time_table[op][t].bar_us;
            n_rows++;
        }
    }

    qsort(rows, n_rows, sizeof(rows[0]), ggml_aidev_op_time_cmp_desc);

    const double grand_total_ms = g_aidev_op_time_grand_total_us / 1000.0;
    fprintf(stderr, "[optime] ===== AIDEV_OP_TIME summary (%s): graph_computes=%" PRIu64 " total=%.1fms barrier=%.1fms =====\n",
            reason, (uint64_t) g_aidev_op_time_graph_computes, grand_total_ms, g_aidev_op_time_grand_bar_us / 1000.0);

    for (int i = 0; i < n_rows; i++) {
        const double total_ms = rows[i].total_us / 1000.0;
        const double pct      = grand_total_ms > 0.0 ? (100.0 * total_ms / grand_total_ms) : 0.0;
        if (rows[i].type_idx == GGML_AIDEV_OP_TIME_NA_TYPE) {
            fprintf(stderr, "[optime] %s: n=%" PRIu64 " total=%.1fms (%.1f%%) barrier=%.1fms\n",
                    ggml_op_name((enum ggml_op) rows[i].op), rows[i].count, total_ms, pct, rows[i].bar_us / 1000.0);
        } else {
            fprintf(stderr, "[optime] %s/%s: n=%" PRIu64 " total=%.1fms (%.1f%%) barrier=%.1fms\n",
                    ggml_op_name((enum ggml_op) rows[i].op), ggml_type_name((enum ggml_type) rows[i].type_idx),
                    rows[i].count, total_ms, pct, rows[i].bar_us / 1000.0);
        }
    }
    fflush(stderr);
}

static void ggml_aidev_op_time_atexit(void) {
    if (g_aidev_op_time_graph_computes == 0) {
        return;
    }
    ggml_aidev_op_time_print("atexit");
}

// Registering ggml_threadpool_free() as the print hook was considered (it is the natural "backend freed"
// point) but rejected: in the common "disposable threadpool" path (ggml_graph_compute(), see below) a fresh
// threadpool is created and freed around a *single* graph compute, so that hook would fire every decode
// step rather than once at shutdown. atexit() gives a genuine single flush at normal process exit instead,
// with AIDEV_OP_TIME_EVERY_N above as the opt-in periodic alternative for processes that stop via signal.
static void ggml_aidev_op_time_ensure_atexit(void) {
    static int registered = 0;
    if (!registered) {
        registered = 1;
        atexit(ggml_aidev_op_time_atexit);
    }
}

// aidevgenengine (piece folds, round 9 item 4.4, AIDEV_SKIP_EMPTY): a real (non-NOP) op whose
// output tensor has zero elements already does nothing inside ggml_compute_forward() (above): that
// dispatcher's very first check -- `if (tensor->op == GGML_OP_NONE || ggml_is_empty(tensor)) return;`
// -- returns before even reaching ggml_cpu_extra_compute_forward() or the op's own switch case, for
// EVERY op, not just the few this project happened to trace (ggml_is_empty() is true iff any ne[i]
// == 0, which is exactly when ggml_nelements() == 0). So no op-specific code ever touches memory for
// such a node today -- the only thing this flag removes is the (otherwise unconditional) dispatch
// call and the full-team ggml_barrier() that follows it, exactly like the ggml_op_is_empty() NOP
// skip immediately above in the loop below, which this is modelled on.
//
// Under MTP replay, llm_graph_context::build_rs() (src/llama-graph.cpp) emits exactly this shape of
// node every step for its 0-row cache bookkeeping: round9_prep/compiled_schedule.md section 1c/1e
// traces a steady-state MTP-1 decode layer's build_rs() calls down to a ggml_fill_inplace (zero-sized
// unless a sequence is being reset this step) and two ggml_cpy nodes (zero rows in the dominant
// `rs_in_place`/single-sequence-decode case) kept only so the graph's node *topology* stays identical
// across every rs_replay sub-case (delta-net-base.cpp's own comment on this, ~line 135-136) -- today
// every thread still calls ggml_compute_forward() (an instant no-op return, per the paragraph above)
// and then still pays the full unconditional ggml_barrier() below.
//
// Read once and cached; unset/0 = today's path, byte-for-byte unchanged.
static int ggml_aidev_skip_empty_enabled(void) {
    static int v = -1;
    if (v < 0) {
        const char * e = getenv("AIDEV_SKIP_EMPTY");
        v = (e && atoi(e)) ? 1 : 0;
    }
    return v;
}

// ============================================================================================
// aidevgenengine: AIDEV_LEDGER -- minimal per-step ledger (round 9, item 4.1). Independent of
// AIDEV_OP_TIME above (works whether AIDEV_OP_TIME is on or off): that mechanism buckets cumulative
// time by (op, type) from thread 0's point of view only; this one answers three different questions
// per graph compute -- wall time, how many real nodes actually ran, and how many full-team barriers
// were crossed -- and, at level 2, every thread's own time spent waiting inside the barrier (thread
// 0's "compute+barrier" view can't tell "I was fast and everyone else was slow" apart from "I was
// slow myself").
//
// Flag gate: AIDEV_LEDGER unset/0 = off, byte-identical -- one cached, untaken `&&` per node, same
// cost class as AIDEV_OP_TIME's own gate (comment block above). ggml_barrier() itself always runs the
// same unconditional calls either way; nothing here changes control flow or any tensor value, only
// stderr output and a few extra clock reads/counters when explicitly enabled.
//
// Levels (cumulative -- each includes everything the level below it does):
//   0 (unset)  off.
//   1          per-graph-compute wall time (thread 0 only, 2 extra ggml_time_us() calls bounding the
//              whole node loop), real-node count and full-team-barrier count (both thread-0-only
//              counters, incremented at the same two call sites AIDEV_OP_TIME already hooks). "Real
//              nodes" counts every non-empty/COMPUTE-flagged node, including ones a host node fused
//              away (ggml_cpu_try_fuse_ops); "barriers" counts literal ggml_barrier() invocations
//              (fused-away nodes share their host's single barrier, and the graph's final barrier is
//              always exactly one more call), so real_nodes >= barriers and the gap is roughly how
//              much fusion saved. Accumulated into a running summary, printed once at atexit().
//   2          adds per-thread barrier-WAIT time: every thread (not just ith==0) times its own entry
//              into/return from both ggml_barrier() call sites (the in-loop one and the graph's
//              final, unconditional one) into a flat, cache-line-padded per-thread accumulator (reset
//              by each thread itself at the top of this function -- single-writer per slot, same
//              safety rule as AIDEV_OP_TIME's table). Once the final barrier returns, thread 0 reduces
//              all threads' totals for *this* graph compute to (mean, max) and folds that into the
//              running summary. Roughly 8x the clock-read volume of level 1 (2 extra ggml_time_us()
//              calls per thread per real node, not just thread 0's) -- opt-in only, never run during a
//              timed A/B cycle (round9_plan.md §4).
//   3          also prints one line immediately after each graph compute, in addition to the running
//              summary -- "the optional per-step line" for interactive/one-off inspection.
// ============================================================================================

struct ggml_aidev_ledger_thread_wait {
    GGML_CACHE_ALIGN int64_t wait_us;
};

static int ggml_aidev_ledger_level(void) {
    static int v = -1;
    if (v < 0) {
        const char * e = getenv("AIDEV_LEDGER");
        v = e ? atoi(e) : 0;
    }
    return v;
}

// aidevgenengine: proof-of-execution logging (piece folds). One-time stderr line, fired the first
// time thread 0 finishes a graph compute that skipped at least one zero-element real-op node via the
// flag above. Guarded by a static atomic_int with a relaxed exchange (test-and-set), same discipline
// as every other AIDEV_* proof line in this file (see ggml_aidev_rangekern_log_once() and friends).
// skipped=<n> is thread 0's own per-graph-compute count -- stable step to step for a reused graph of
// fixed shape (llama_context::process_ubatch()'s can_reuse() path, round9_prep/compiled_schedule.md
// section 2), so it reports how many such nodes one decode step's graph actually has.
static atomic_int ggml_aidev_skip_empty_logged = 0;

static void ggml_aidev_skip_empty_log_once(int skipped) {
    if (atomic_exchange_explicit(&ggml_aidev_skip_empty_logged, 1, memory_order_relaxed) == 0) {
        fprintf(stderr, "aidev: AIDEV_SKIP_EMPTY path ran (skipped=%d)\n", skipped);
    }
}

// level >= 2 only: this graph compute's running per-thread wait time, reset by each thread itself
// (its own slot, single-writer) at the top of ggml_graph_compute_thread(). Cache-line padded (one
// struct per array slot) so N threads timing their own waits never false-share a line.
static struct ggml_aidev_ledger_thread_wait g_aidev_ledger_wait[GGML_MAX_N_THREADS];

// cumulative running summary across every graph compute since process start (thread 0 only writes
// these, after the final barrier of each graph compute -- same single-writer invariant as
// AIDEV_OP_TIME's table).
static uint64_t g_aidev_ledger_graph_computes     = 0;
static int64_t  g_aidev_ledger_wall_us_total       = 0; // sum of per-graph-compute wall time
static uint64_t g_aidev_ledger_real_nodes_total    = 0;
static uint64_t g_aidev_ledger_barriers_total      = 0;
static double   g_aidev_ledger_wait_mean_sum_us    = 0.0; // sum over graphs of that graph's cross-thread mean wait
static double   g_aidev_ledger_wait_max_sum_us     = 0.0; // sum over graphs of that graph's cross-thread max wait
static int64_t  g_aidev_ledger_wait_max_overall_us = 0;

static void ggml_aidev_ledger_print(const char * reason) {
    if (g_aidev_ledger_graph_computes == 0) {
        return;
    }
    const double n = (double) g_aidev_ledger_graph_computes;
    fprintf(stderr,
            "[ledger] ===== AIDEV_LEDGER summary (%s): graph_computes=%" PRIu64
            " wall_total_ms=%.3f wall_mean_us=%.1f real_nodes_total=%" PRIu64 " real_nodes_mean=%.1f"
            " barriers_total=%" PRIu64 " barriers_mean=%.2f\n",
            reason, g_aidev_ledger_graph_computes, g_aidev_ledger_wall_us_total / 1000.0,
            g_aidev_ledger_wall_us_total / n, g_aidev_ledger_real_nodes_total,
            g_aidev_ledger_real_nodes_total / n, g_aidev_ledger_barriers_total,
            g_aidev_ledger_barriers_total / n);
    if (ggml_aidev_ledger_level() >= 2) {
        fprintf(stderr,
                "[ledger] barrier_wait: mean_of_per_graph_mean_us=%.2f mean_of_per_graph_max_us=%.2f"
                " overall_max_us=%" PRId64 "\n",
                g_aidev_ledger_wait_mean_sum_us / n, g_aidev_ledger_wait_max_sum_us / n,
                g_aidev_ledger_wait_max_overall_us);
    }
    fflush(stderr);
}

static void ggml_aidev_ledger_atexit(void) {
    ggml_aidev_ledger_print("atexit");
}

static void ggml_aidev_ledger_ensure_atexit(void) {
    static int registered = 0;
    if (!registered) {
        registered = 1;
        atexit(ggml_aidev_ledger_atexit);
    }
}

// aidevgenengine: exported so tools/server's own ledger (item 4.1 #2/#5, server-context.cpp) can
// reconcile its per-speculative-step wall-clock sum against "how much of that was actually spent
// inside ggml graph computes" without the two subsystems sharing any other state. Both return 0 if
// AIDEV_LEDGER is unset/0 (the instrumentation never ran).
int64_t ggml_aidev_ledger_graph_wall_us(void) {
    return g_aidev_ledger_wall_us_total;
}

uint64_t ggml_aidev_ledger_graph_computes(void) {
    return g_aidev_ledger_graph_computes;
}

static thread_ret_t ggml_graph_compute_thread(void * data) {
    struct ggml_compute_state * state = (struct ggml_compute_state *) data;
    struct ggml_threadpool    * tp    = state->threadpool;

    const struct ggml_cgraph * cgraph = tp->cgraph;
    const struct ggml_cplan  * cplan  = tp->cplan;

#ifdef GGML_USE_CPU_RISCV64_SPACEMIT
    ggml_backend_cpu_riscv64_spacemit_set_numa_thread_affinity(state->ith);
#else
    set_numa_thread_affinity(state->ith);
#endif

    struct ggml_compute_params params = {
        /*.ith        =*/ state->ith,
        /*.nth        =*/ atomic_load_explicit(&tp->n_graph, memory_order_relaxed) & GGML_THREADPOOL_N_THREADS_MASK,
        /*.wsize      =*/ cplan->work_size,
        /*.wdata      =*/ cplan->work_data,
        /*.threadpool =*/ tp,
        /*.use_ref    =*/ cplan->use_ref,
    };

#ifdef GGML_USE_OPENMP
    GGML_PRINT_DEBUG("thread #%d compute-start cplan %p\n", state->ith, (const void *)cplan);
#else
    GGML_PRINT_DEBUG("thread #%d compute-start cplan %p last-graph %d\n", state->ith, (const void *)cplan, state->last_graph);
#endif

    // aidevgenengine: AIDEV_OP_TIME -- cached once per thread per graph compute (not per node); see the
    // block of helpers above ggml_graph_compute_thread() for the full design rationale.
    const int aidev_op_time = ggml_aidev_op_time_enabled();
    int64_t               aidev_node_t0          = 0;
    int64_t               aidev_node_t1          = 0;    // DLD g2: end of the op's own compute (thread 0)
    bool                   aidev_last_node_timing = false;
    struct ggml_tensor *   aidev_last_node        = NULL;

    if (aidev_op_time && state->ith == 0) {
        ggml_aidev_op_time_ensure_atexit();
    }

    // aidevgenengine (piece folds, AIDEV_SKIP_EMPTY): see the function comment above
    // ggml_graph_compute_thread(). Off by default; aidev_skip_empty_count is thread 0's own
    // per-graph-compute tally, used only for the one-time proof line below.
    const int aidev_skip_empty = ggml_aidev_skip_empty_enabled();
    int                    aidev_skip_empty_count = 0;
    // aidevgenengine: AIDEV_LEDGER -- cached once per thread per graph compute; see the block of
    // helpers above for the full design. Independent of aidev_op_time (both can be on, off, or mixed).
    const int aidev_ledger = ggml_aidev_ledger_level();
    int64_t  aidev_ledger_wall_t0    = 0; // thread 0 only: this graph compute's start time
    uint64_t aidev_ledger_real_nodes = 0; // thread 0 only: real (non-empty/COMPUTE) nodes seen so far
    uint64_t aidev_ledger_barriers   = 0; // thread 0 only: full-team barriers crossed so far
    int64_t  aidev_ledger_bwait_t0   = 0; // every thread: start time of the barrier it is about to enter

    if (aidev_ledger >= 1 && state->ith == 0) {
        ggml_aidev_ledger_ensure_atexit();
        aidev_ledger_wall_t0 = ggml_time_us();
    }
    if (aidev_ledger >= 2) {
        // reset this thread's own slot (single-writer, see the struct's comment above)
        g_aidev_ledger_wait[state->ith].wait_us = 0;
    }

    for (int node_n = 0; node_n < cgraph->n_nodes && atomic_load_explicit(&tp->abort, memory_order_relaxed) != node_n; node_n++) {
        struct ggml_tensor * node = cgraph->nodes[node_n];

        if (ggml_op_is_empty(node->op)) {
            // skip NOPs
            continue;
        }

        // aidevgenengine (piece folds, AIDEV_SKIP_EMPTY): a real op with zero output elements is
        // exactly as inert as the NOPs skipped above -- see the function comment above this loop for
        // why ggml_compute_forward() never touches memory for one. Skip both the dispatch call AND
        // the barrier below, same as the NOP path.
        if (aidev_skip_empty && ggml_nelements(node) == 0) {
            if (state->ith == 0) {
                aidev_skip_empty_count++;
            }
            continue;
        }

        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }

        if (aidev_op_time && state->ith == 0) {
            aidev_node_t0 = ggml_time_us();
        }

        // TODO: move fused-op detection into ggml_graph_plan so fusion decisions are made once at planning time
        // Try fused ops, fall back to normal compute
        const int n_fused = ggml_cpu_try_fuse_ops(cgraph, node_n, &params, cplan);
        if (n_fused > 0) {
            node_n += n_fused;
        } else {
            ggml_compute_forward(&params, node);
        }

        if (aidev_ledger >= 1 && state->ith == 0) {
            // count every real node, including ones fused into this host dispatch (n_fused of them,
            // on top of the host node itself)
            aidev_ledger_real_nodes += (uint64_t) (n_fused > 0 ? n_fused + 1 : 1);
        }
        if (aidev_op_time && state->ith == 0) {
            aidev_node_t1 = ggml_time_us();   // DLD g2: compute done; the rest until the barrier returns is waiting
        }

        if (state->ith == 0 && cplan->abort_callback &&
                cplan->abort_callback(cplan->abort_callback_data)) {
            atomic_store_explicit(&tp->abort, node_n + 1, memory_order_relaxed);
            tp->ec    = GGML_STATUS_ABORTED;
        }

        if (node_n + 1 < cgraph->n_nodes) {
            // aidevgenengine: AIDEV_LEDGER (level >= 2) -- time THIS thread's own entry into/return
            // from the barrier, regardless of whether it was thread 0; see the per-thread accumulator
            // comment above.
            if (aidev_ledger >= 2) {
                aidev_ledger_bwait_t0 = ggml_time_us();
            }

            ggml_barrier(state->threadpool);

            if (aidev_ledger >= 2) {
                g_aidev_ledger_wait[state->ith].wait_us += ggml_time_us() - aidev_ledger_bwait_t0;
            }
            if (aidev_ledger >= 1 && state->ith == 0) {
                aidev_ledger_barriers++;
            }

            // aidevgenengine: AIDEV_OP_TIME -- the barrier above guarantees every thread has finished
            // `node`'s compute, so timing thread 0's own compute+barrier approximates this node's real
            // wall-clock cost (see ggml_aidev_op_time_add() above).
            if (aidev_op_time && state->ith == 0) {
                const int64_t aidev_now = ggml_time_us();
                ggml_aidev_op_time_add(node, aidev_now - aidev_node_t0, aidev_now - aidev_node_t1);
            }
        } else if (aidev_op_time && state->ith == 0) {
            // Last node in the graph: its bounding barrier is the unconditional one after this loop
            // (below), not the one above -- defer the add() until that barrier returns.
            aidev_last_node_timing = true;
            aidev_last_node        = node;
        }
    }

    // aidevgenengine (piece folds, AIDEV_SKIP_EMPTY): proof-of-execution, thread 0 only. Printed
    // after the node loop so it reflects this graph-compute's own tally; does not gate or delay any
    // compute (the flush below is just stderr I/O on the already-finished pass).
    if (aidev_skip_empty && state->ith == 0 && aidev_skip_empty_count > 0) {
        ggml_aidev_skip_empty_log_once(aidev_skip_empty_count);
    }

#ifdef GGML_USE_OPENMP
    GGML_PRINT_DEBUG("thread #%d compute-done cplan %p\n", state->ith, (const void *)cplan);
#else
    GGML_PRINT_DEBUG("thread #%d compute-done cplan %p last-graph %d\n", state->ith, (const void *)cplan, state->last_graph);
#endif

    if (aidev_ledger >= 2) {
        aidev_ledger_bwait_t0 = ggml_time_us();
    }

    ggml_barrier(state->threadpool);

    if (aidev_ledger >= 2) {
        g_aidev_ledger_wait[state->ith].wait_us += ggml_time_us() - aidev_ledger_bwait_t0;
    }

    if (aidev_op_time && state->ith == 0) {
        if (aidev_last_node_timing) {
            const int64_t aidev_now = ggml_time_us();
            ggml_aidev_op_time_add(aidev_last_node, aidev_now - aidev_node_t0, aidev_now - aidev_node_t1);
        }
        g_aidev_op_time_graph_computes++;
        const int every_n = ggml_aidev_op_time_every_n();
        if (every_n > 0 && (g_aidev_op_time_graph_computes % every_n) == 0) {
            ggml_aidev_op_time_print("periodic");
        }
    }

    // aidevgenengine: AIDEV_LEDGER -- fold this graph compute's stats into the running summary. Every
    // thread has returned from the barrier immediately above (an OpenMP barrier, or the full seq-cst
    // fence of the non-OpenMP spin path), so thread 0 can safely read every thread's wait accumulator.
    if (aidev_ledger >= 1 && state->ith == 0) {
        aidev_ledger_barriers++; // the final, unconditional barrier immediately above (always exactly one)

        double  wait_mean = 0.0;
        int64_t wait_max  = 0;
        if (aidev_ledger >= 2) {
            const int nth = params.nth > 0 ? params.nth : 1;
            int64_t wait_sum = 0;
            for (int t = 0; t < nth; t++) {
                const int64_t w = g_aidev_ledger_wait[t].wait_us;
                wait_sum += w;
                if (w > wait_max) {
                    wait_max = w;
                }
            }
            wait_mean = (double) wait_sum / nth;
        }

        const int64_t wall_us = ggml_time_us() - aidev_ledger_wall_t0;

        g_aidev_ledger_graph_computes++;
        g_aidev_ledger_wall_us_total    += wall_us;
        g_aidev_ledger_real_nodes_total += aidev_ledger_real_nodes;
        g_aidev_ledger_barriers_total   += aidev_ledger_barriers;
        if (aidev_ledger >= 2) {
            g_aidev_ledger_wait_mean_sum_us += wait_mean;
            g_aidev_ledger_wait_max_sum_us  += (double) wait_max;
            if (wait_max > g_aidev_ledger_wait_max_overall_us) {
                g_aidev_ledger_wait_max_overall_us = wait_max;
            }
        }

        if (aidev_ledger >= 3) {
            if (aidev_ledger >= 2) {
                fprintf(stderr,
                        "[ledger] step: graph_compute=%" PRIu64 " wall_us=%" PRId64 " real_nodes=%" PRIu64
                        " barriers=%" PRIu64 " barrier_wait_mean_us=%.1f barrier_wait_max_us=%" PRId64 "\n",
                        g_aidev_ledger_graph_computes, wall_us, aidev_ledger_real_nodes, aidev_ledger_barriers,
                        wait_mean, wait_max);
            } else {
                fprintf(stderr,
                        "[ledger] step: graph_compute=%" PRIu64 " wall_us=%" PRId64 " real_nodes=%" PRIu64
                        " barriers=%" PRIu64 "\n",
                        g_aidev_ledger_graph_computes, wall_us, aidev_ledger_real_nodes, aidev_ledger_barriers);
            }
            fflush(stderr);
        }
    }

#ifdef GGML_USE_CPU_RISCV64_SPACEMIT
    ggml_backend_cpu_riscv64_spacemit_clear_numa_thread_affinity_threaded(state->ith);
#endif

    return 0;
}

#ifndef GGML_USE_OPENMP

// check if thread is ready to proceed (exit from polling or sleeping)
// returns true if loops should exit, sets state->pending to indicate new work
static inline bool ggml_graph_compute_thread_ready(struct ggml_compute_state * state) {
    struct ggml_threadpool * threadpool = state->threadpool;

    if (state->pending || threadpool->stop || threadpool->pause) { return true; }

    // check for new graph/work
    int n_graph   = atomic_load_explicit(&threadpool->n_graph, memory_order_relaxed);
    int n_threads = n_graph & GGML_THREADPOOL_N_THREADS_MASK;
    if (n_graph != state->last_graph) {
        state->pending    = (state->ith < n_threads);
        state->last_graph = n_graph;
        return true;
    }

    return false;
}

// sync thread state after polling
static inline void ggml_graph_compute_thread_sync(struct ggml_compute_state * state) {
    // TSAN doesn't support standalone fence yet, we use a dummy read-modify-write instead
    #ifdef GGML_TSAN_ENABLED
    atomic_fetch_add_explicit(&state->threadpool->n_graph, 0, memory_order_seq_cst);
    #else
    atomic_thread_fence(memory_order_seq_cst);
    #endif
    UNUSED(state);
}

static inline bool ggml_graph_compute_poll_for_work(struct ggml_compute_state * state) {
    struct ggml_threadpool * threadpool = state->threadpool;

    // This seems to make 0 ... 100 a decent range for polling level across modern processors.
    // Perhaps, we can adjust it dynamically based on load and things.
    const uint64_t n_rounds = 1024UL * 128 * threadpool->poll;

    for (uint64_t i=0; !ggml_graph_compute_thread_ready(state) && i < n_rounds; i++) {
        // No new work. Keep polling.
        ggml_thread_cpu_relax();
    }

    return state->pending;
}

static inline bool ggml_graph_compute_check_for_work(struct ggml_compute_state * state) {
    struct ggml_threadpool * threadpool = state->threadpool;

    if (ggml_graph_compute_poll_for_work(state)) {
        ggml_graph_compute_thread_sync(state);
        return state->pending;
    }

    ggml_mutex_lock_shared(&threadpool->mutex);
    while (!ggml_graph_compute_thread_ready(state)) {
        // No new work. Wait for the signal.
        GGML_PRINT_DEBUG("thread #%d waiting for work (sleeping)\n", state->ith);
        ggml_cond_wait(&threadpool->cond, &threadpool->mutex);
    }
    ggml_mutex_unlock_shared(&threadpool->mutex);

    return state->pending;
}

static thread_ret_t ggml_graph_compute_secondary_thread(void* data) {
    struct ggml_compute_state * state = (struct ggml_compute_state *) data;
    struct ggml_threadpool * threadpool = state->threadpool;

    ggml_thread_apply_priority(threadpool->prio);
    if (ggml_thread_cpumask_is_valid(state->cpumask)) {
        ggml_thread_apply_affinity(state->cpumask);
    }

    while (true) {
        // Check if we need to sleep
        while (threadpool->pause) {
            GGML_PRINT_DEBUG("thread #%d inside pause loop\n", state->ith);
            ggml_mutex_lock_shared(&threadpool->mutex);
            if (threadpool->pause) {
                ggml_cond_wait(&threadpool->cond, &threadpool->mutex);
            }
            GGML_PRINT_DEBUG("thread #%d resuming after wait\n", state->ith);
            ggml_mutex_unlock_shared(&threadpool->mutex);
        }

        // This needs to be checked for after the cond_wait
        if (threadpool->stop) break;

        // Check if there is new work
        // The main thread is the only one that can dispatch new work

        ggml_graph_compute_check_for_work(state);
        if (state->pending) {
            state->pending = false;
            ggml_graph_compute_thread(state);
        }
    }

    return (thread_ret_t) 0;
}

// Start processing new graph
static void ggml_graph_compute_kickoff(struct ggml_threadpool * threadpool, int n_threads)
{
    // Always take the mutex here because the worker threads are doing hybrid poll/wait

    ggml_mutex_lock(&threadpool->mutex);

    // Update the number of active threads and the graph count
    int n_graph = atomic_load_explicit(&threadpool->n_graph, memory_order_relaxed) >> GGML_THREADPOOL_N_THREADS_BITS;
    n_graph = ((n_graph + 1) << GGML_THREADPOOL_N_THREADS_BITS) | (n_threads & GGML_THREADPOOL_N_THREADS_MASK);

    GGML_PRINT_DEBUG("compute-kickoff: n_threads %d n_graph %d\n", n_threads, n_graph);

    // Indicate the graph is ready to be processed
    // We need the full seq-cst fence here because of the polling threads (used in thread_sync)
    atomic_store_explicit(&threadpool->n_graph, n_graph, memory_order_seq_cst);

    if (threadpool->pause) {
       // Update main thread prio and affinity to match the threadpool settings
       ggml_thread_apply_priority(threadpool->prio);
       if (ggml_thread_cpumask_is_valid(threadpool->workers[0].cpumask)) {
           ggml_thread_apply_affinity(threadpool->workers[0].cpumask);
       }

       // resume does cond broadcast
       ggml_threadpool_resume_locked(threadpool);
    } else {
       ggml_cond_broadcast(&threadpool->cond);
    }

    ggml_mutex_unlock(&threadpool->mutex);
}

#endif // GGML_USE_OPENMP

static struct ggml_threadpool * ggml_threadpool_new_impl(
    struct ggml_threadpool_params * tpp,
               struct ggml_cgraph * cgraph,
                struct ggml_cplan * cplan) {

    struct ggml_threadpool * threadpool =
        ggml_aligned_malloc(sizeof(struct ggml_threadpool));
    {
        threadpool->cgraph           = cgraph;
        threadpool->cplan            = cplan;
        threadpool->n_graph          = 0;
        threadpool->n_barrier        = 0;
        threadpool->n_barrier_passed = 0;
        threadpool->current_chunk    = 0;
        threadpool->stop             = false;
        threadpool->pause            = tpp->paused;
        threadpool->abort            = -1;
        threadpool->workers          = NULL;
        threadpool->n_threads        = tpp->n_threads;
        threadpool->poll             = tpp->poll;
        threadpool->prio             = tpp->prio;
        threadpool->ec               = GGML_STATUS_SUCCESS;
    }

    // Allocate and init workers state
    const size_t workers_size = sizeof(struct ggml_compute_state) * tpp->n_threads;
    struct ggml_compute_state * workers = ggml_aligned_malloc(workers_size);

    memset(workers, 0, workers_size);
    for (int j = 0; j < tpp->n_threads; j++) {
        workers[j].threadpool = threadpool;
        workers[j].ith        = j;
    }

    threadpool->workers = workers;

#ifdef GGML_USE_OPENMP
    int32_t cpumask_iter = 0;

    // Compute CPU masks for each thread
    for (int j = 0; j < tpp->n_threads; j++) {
        ggml_thread_cpumask_next(tpp->cpumask, workers[j].cpumask, tpp->strict_cpu, &cpumask_iter);
    }
#else // GGML_USE_OPENMP
    ggml_mutex_init(&threadpool->mutex);
    ggml_cond_init(&threadpool->cond);

    // Spin the threads for all workers, and update CPU placements.
    // Place the main thread last (towards the higher numbered CPU cores).

    int32_t cpumask_iter = 0;

    for (int j = 1; j < tpp->n_threads; j++) {
        ggml_thread_cpumask_next(tpp->cpumask, workers[j].cpumask, tpp->strict_cpu, &cpumask_iter);

        int32_t rc = ggml_thread_create(&workers[j].thrd, NULL, ggml_graph_compute_secondary_thread, &workers[j]);
        GGML_ASSERT(rc == 0);
    }

    ggml_thread_cpumask_next(tpp->cpumask, workers[0].cpumask, tpp->strict_cpu, &cpumask_iter);

    if (!threadpool->pause) {
        // Update main thread prio and affinity at the start, otherwise we'll do it in resume
        ggml_thread_apply_priority(threadpool->prio);
        if (ggml_thread_cpumask_is_valid(threadpool->workers[0].cpumask)) {
            ggml_thread_apply_affinity(threadpool->workers[0].cpumask);
        }
    }
#endif // GGML_USE_OPENMP

    return threadpool;
}

struct ggml_threadpool * ggml_threadpool_new(struct ggml_threadpool_params * tpp) {
    return ggml_threadpool_new_impl(tpp, NULL, NULL);
}

enum ggml_status ggml_graph_compute(struct ggml_cgraph * cgraph, struct ggml_cplan * cplan) {
    ggml_cpu_init();

    GGML_ASSERT(cplan);
    GGML_ASSERT(cplan->n_threads > 0);
    GGML_ASSERT(cplan->work_size == 0 || cplan->work_data != NULL);

    int n_threads                               = cplan->n_threads;
    struct ggml_threadpool * threadpool = cplan->threadpool;

    bool disposable_threadpool = false;

    if (threadpool == NULL) {
        //GGML_PRINT_DEBUG("Threadpool is not specified. Will create a disposable threadpool : n_threads %d\n", n_threads);
        disposable_threadpool = true;

        struct ggml_threadpool_params ttp = ggml_threadpool_params_default(n_threads);
        threadpool = ggml_threadpool_new_impl(&ttp, cgraph, cplan);
    } else {
        // Reset some of the parameters that need resetting
        // No worker threads should be accessing the parameters below at this stage
        threadpool->cgraph           = cgraph;
        threadpool->cplan            = cplan;
        threadpool->current_chunk    = 0;
        threadpool->abort            = -1;
        threadpool->ec               = GGML_STATUS_SUCCESS;
    }

#ifdef GGML_USE_OPENMP
    if (n_threads > 1) {
        #pragma omp parallel num_threads(n_threads)
        {
            #pragma omp single
            {
                // update the number of threads from the actual number of threads that we got from OpenMP
                n_threads = omp_get_num_threads();
                atomic_store_explicit(&threadpool->n_graph, n_threads, memory_order_relaxed);
            }

            // Apply thread CPU mask and priority
            int ith = omp_get_thread_num();

            ggml_thread_apply_priority(threadpool->prio);
            if (ggml_thread_cpumask_is_valid(threadpool->workers[ith].cpumask)) {
                ggml_thread_apply_affinity(threadpool->workers[ith].cpumask);
            }
            ggml_graph_compute_thread(&threadpool->workers[ith]);
        }
    } else {
        atomic_store_explicit(&threadpool->n_graph, 1, memory_order_relaxed);
        ggml_graph_compute_thread(&threadpool->workers[0]);
    }
#else
    if (n_threads > threadpool->n_threads) {
        GGML_LOG_WARN("cplan requested more threads (%d) than available (%d)\n", n_threads, threadpool->n_threads);
        n_threads = threadpool->n_threads;
    }

    // Kick all threads to start the new graph
    ggml_graph_compute_kickoff(threadpool, n_threads);

    // This is a work thread too
    ggml_graph_compute_thread(&threadpool->workers[0]);
#endif

    // don't leave affinity set on the main thread
    clear_numa_thread_affinity();

    enum ggml_status ret = threadpool->ec;

    if (disposable_threadpool) {
        ggml_threadpool_free(threadpool);
    }

    return ret;
}

enum ggml_status ggml_graph_compute_with_ctx(struct ggml_context * ctx, struct ggml_cgraph * cgraph, int n_threads) {
    struct ggml_cplan cplan = ggml_graph_plan(cgraph, n_threads, NULL);

    cplan.work_data = (uint8_t *)ggml_new_buffer(ctx, cplan.work_size);

    return ggml_graph_compute(cgraph, &cplan);
}

void ggml_cpu_fp32_to_fp32(const float * x, float * y, int64_t n) {
    memcpy(y, x, n * sizeof(float));
}

void ggml_cpu_fp32_to_fp16(const float * x, ggml_fp16_t * y, int64_t n) {
    int64_t i = 0;
#if defined(__F16C__)
#if defined(__AVX512F__)
    for (; i + 15 < n; i += 16) {
        __m512 x_vec = _mm512_loadu_ps(x + i);
        __m256i y_vec = _mm512_cvtps_ph(x_vec, _MM_FROUND_TO_NEAREST_INT);
        _mm256_storeu_si256((__m256i *)(y + i), y_vec);
    }
#endif
    for (; i + 7 < n; i += 8) {
        __m256 x_vec = _mm256_loadu_ps(x + i);
        __m128i y_vec = _mm256_cvtps_ph(x_vec, _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128((__m128i *)(y + i), y_vec);
    }
    for (; i + 3 < n; i += 4) {
        __m128 x_vec = _mm_loadu_ps(x + i);
        __m128i y_vec = _mm_cvtps_ph(x_vec, _MM_FROUND_TO_NEAREST_INT);
        _mm_storel_epi64((__m128i *)(y + i), y_vec);
    }
#elif defined(__riscv_zvfh)
    for (int vl; i < n; i += vl) {
        vl = __riscv_vsetvl_e32m2(n - i);
        vfloat32m2_t vx = __riscv_vle32_v_f32m2(&x[i], vl);
        vfloat16m1_t vy = __riscv_vfncvt_f_f_w_f16m1(vx, vl);
        __riscv_vse16_v_f16m1((ggml_riscv_f16_t *)&y[i], vy, vl);
    }
#elif defined(__VXE__) || defined(__VXE2__)
    for (; i + 7 < n; i += 8) {
        const uint32x4_t v_yl = __lzs_f32cx4_to_f16(vec_xl(0, x + i + 0));
        const uint32x4_t v_yh = __lzs_f32cx4_to_f16(vec_xl(0, x + i + 4));
        vec_xst(vec_pack(v_yl, v_yh), 0, (uint16_t *)(y + i));
    }
#endif
    for (; i < n; ++i) {
        y[i] = GGML_CPU_FP32_TO_FP16(x[i]);
    }
}

void ggml_cpu_fp16_to_fp32(const ggml_fp16_t * x, float * y, int64_t n) {
    int64_t i = 0;
#if defined(__F16C__)
#if defined(__AVX512F__)
    for (; i + 15 < n; i += 16) {
        __m256i x_vec = _mm256_loadu_si256((const __m256i *)(x + i));
        __m512 y_vec = _mm512_cvtph_ps(x_vec);
        _mm512_storeu_ps(y + i, y_vec);
    }
#endif
    for (; i + 7 < n; i += 8) {
        __m128i x_vec = _mm_loadu_si128((const __m128i *)(x + i));
        __m256 y_vec = _mm256_cvtph_ps(x_vec);
        _mm256_storeu_ps(y + i, y_vec);
    }
    for (; i + 3 < n; i += 4) {
        __m128i x_vec = _mm_loadl_epi64((const __m128i *)(x + i));
        __m128 y_vec = _mm_cvtph_ps(x_vec);
        _mm_storeu_ps(y + i, y_vec);
    }

#elif defined(__riscv_v) && defined(__riscv_zvfhmin)
    // calculate step size
    const int epr = __riscv_vsetvlmax_e16m2();
    const int step = epr * 2;
    const int np = (n & ~(step - 1));

    // unroll by 2
    for (; i < np; i += step) {
        vfloat16m2_t ax0 = __riscv_vle16_v_f16m2((const ggml_riscv_f16_t*)x + i, epr);
        vfloat32m4_t ay0 = __riscv_vfwcvt_f_f_v_f32m4(ax0, epr);
        __riscv_vse32_v_f32m4(y + i, ay0, epr);

        vfloat16m2_t ax1 = __riscv_vle16_v_f16m2((const ggml_riscv_f16_t*)x + i + epr, epr);
        vfloat32m4_t ay1 = __riscv_vfwcvt_f_f_v_f32m4(ax1, epr);
        __riscv_vse32_v_f32m4(y + i + epr, ay1, epr);
    }

    // leftovers
    int vl;
    for (i = np; i < n; i += vl) {
        vl = __riscv_vsetvl_e16m2(n - i);
        vfloat16m2_t ax0 = __riscv_vle16_v_f16m2((const ggml_riscv_f16_t*)x + i, vl);
        vfloat32m4_t ay0 = __riscv_vfwcvt_f_f_v_f32m4(ax0, vl);
        __riscv_vse32_v_f32m4(y + i, ay0, vl);
    }

#endif

    for (; i < n; ++i) {
        y[i] = GGML_CPU_FP16_TO_FP32(x[i]);
    }
}

void ggml_cpu_fp32_to_bf16(const float * x, ggml_bf16_t * y, int64_t n) {
    int64_t i = 0;
    for (; i < n; ++i) {
        y[i] = GGML_FP32_TO_BF16(x[i]);
    }
}

void ggml_cpu_fp32_to_i32(const float * x, int32_t * y, int64_t n) {
    int64_t i = 0;
    for (; i < n; ++i) {
        y[i] = x[i];
    }
}

void ggml_cpu_bf16_to_fp32(const ggml_bf16_t * x, float * y, int64_t n) {
    int64_t i = 0;
#if defined(__AVX2__)
#if defined(__AVX512F__)
    for (; i + 15 < n; i += 16) {
        _mm512_storeu_ps(y + i,
                        _mm512_castsi512_ps(
                            _mm512_slli_epi32(
                                _mm512_cvtepu16_epi32(
                                    _mm256_loadu_si256(
                                        (const __m256i *)(x + i))),
                                16)));
    }
#endif
    for (; i + 7 < n; i += 8) {
        _mm256_storeu_ps(y + i,
                        _mm256_castsi256_ps(
                            _mm256_slli_epi32(
                                _mm256_cvtepu16_epi32(
                                    _mm_loadu_si128(
                                        (const __m128i *)(x + i))),
                                16)));
    }
#elif defined(__riscv_v) && defined(__riscv_zvfbfmin)
    // calculate step size
    const int epr = __riscv_vsetvlmax_e16m2();
    const int step = epr * 2;
    const int np = (n & ~(step - 1));

    // unroll by 2
    for (; i < np; i += step) {
        vbfloat16m2_t ax0 = __riscv_vle16_v_bf16m2((const __bf16*)x + i, epr);
        vfloat32m4_t ay0 = __riscv_vfwcvtbf16_f_f_v_f32m4(ax0, epr);
        __riscv_vse32_v_f32m4(y + i, ay0, epr);

        vbfloat16m2_t ax1 = __riscv_vle16_v_bf16m2((const __bf16*)x + i + epr, epr);
        vfloat32m4_t ay1 = __riscv_vfwcvtbf16_f_f_v_f32m4(ax1, epr);
        __riscv_vse32_v_f32m4(y + i + epr, ay1, epr);
    }

    // leftovers
    int vl;
    for (i = np; i < n; i += vl) {
        vl = __riscv_vsetvl_e16m2(n - i);
        vbfloat16m2_t ax0 = __riscv_vle16_v_bf16m2((const __bf16*)x + i, vl);
        vfloat32m4_t ay0 = __riscv_vfwcvtbf16_f_f_v_f32m4(ax0, vl);
        __riscv_vse32_v_f32m4(y + i, ay0, vl);
    }
#endif
    for (; i < n; i++) {
        y[i] = GGML_BF16_TO_FP32(x[i]);
    }
}

int ggml_cpu_has_avx(void) {
#if defined(__AVX__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_avx_vnni(void) {
#if defined(__AVXVNNI__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_avx2(void) {
#if defined(__AVX2__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_avx512(void) {
#if defined(__AVX512F__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_avx512_vbmi(void) {
#if defined(__AVX512VBMI__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_avx512_vnni(void) {
#if defined(__AVX512VNNI__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_avx512_bf16(void) {
#if defined(__AVX512BF16__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_amx_int8(void) {
#if defined(__AMX_INT8__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_bmi2(void) {
#if defined(__BMI2__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_fma(void) {
#if defined(__FMA__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_arm_fma(void) {
#if defined(__ARM_FEATURE_FMA)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_riscv_v(void) {
#if defined(__riscv_v)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_get_rvv_vlen(void) {
#if defined(__riscv) && defined(__riscv_v)
    return ggml_riscv_arch_features.rvv_vlen;
#else
    return 0;
#endif
}

int ggml_cpu_has_f16c(void) {
#if defined(__F16C__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_fp16_va(void) {
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_wasm_simd(void) {
#if defined(__wasm_simd128__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_llamafile(void) {
#if defined(GGML_USE_LLAMAFILE)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_sse3(void) {
#if defined(__SSE3__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_ssse3(void) {
#if defined(__SSSE3__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_vsx(void) {
#if defined(__POWER9_VECTOR__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_vxe(void) {
#if defined(__VXE__) || defined(__VXE2__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_neon(void) {
#if defined(__ARM_ARCH) && defined(__ARM_NEON)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_dotprod(void) {
#if defined(__ARM_ARCH) && defined(__ARM_FEATURE_DOTPROD)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_sve(void) {
#if defined(__ARM_ARCH) && defined(__ARM_FEATURE_SVE)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_matmul_int8(void) {
#if defined(__ARM_ARCH) && defined(__ARM_FEATURE_MATMUL_INT8)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_get_sve_cnt(void) {
#if defined(__ARM_ARCH) && defined(__ARM_FEATURE_SVE)
    return ggml_arm_arch_features.sve_cnt;
#else
    return 0;
#endif
}

int ggml_cpu_has_sme(void) {
#if defined(__ARM_ARCH) && defined(__ARM_FEATURE_SME)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_sme2(void) {
#if defined(__ARM_ARCH) && defined(__ARM_FEATURE_SME2)
    return 1;
#else
    return 0;
#endif
}

void ggml_cpu_init(void) {
    // needed to initialize ggml_time
    {
        struct ggml_init_params params = { 0, NULL, false };
        struct ggml_context * ctx = ggml_init(params);
        ggml_free(ctx);
    }

    ggml_critical_section_start();

    static bool is_first_call = true;

    if (is_first_call) {
        // initialize GELU, Quick GELU, SILU and EXP F32 tables
        {
            const uint64_t t_start = ggml_time_us(); UNUSED(t_start);

            for (int i = 0; i < (1 << 16); ++i) {
                union {
                    uint16_t u16;
                    ggml_fp16_t fp16;
                } u = {i};
                float f = GGML_COMPUTE_FP16_TO_FP32(u.fp16);
                ggml_table_f32_f16[i] = f;
                ggml_table_gelu_f16[i] = GGML_CPU_FP32_TO_FP16(ggml_gelu_f32(f));
                ggml_table_gelu_quick_f16[i] = GGML_CPU_FP32_TO_FP16(ggml_gelu_quick_f32(f));
            }

            // initialize E8M0 half table (256 entries)
            for (int i = 0; i < (1 << 8); ++i) {
                ggml_table_f32_e8m0_half[i] = GGML_E8M0_TO_FP32_HALF(i);
            }

            // initialize UE4M3 table (256 entries)
            for (int i = 0; i < (1 << 8); ++i) {
                ggml_table_f32_ue4m3[i] = ggml_ue4m3_to_fp32(i);
                ggml_table_f32_f8_e4m3[i] = ggml_f8_e4m3_to_fp32(i);
            }

            const uint64_t t_end = ggml_time_us(); UNUSED(t_end);

            GGML_PRINT_DEBUG("%s: GELU, Quick GELU, SILU and EXP tables initialized in %f ms\n", __func__, (t_end - t_start)/1000.0);

#ifdef GGML_USE_OPENMP
            //if (!getenv("OMP_WAIT_POLICY")) {
            //    // set the wait policy to active, so that OpenMP threads don't sleep
            //    setenv("OMP_WAIT_POLICY", "active", 0)
            //}

            if (!getenv("KMP_BLOCKTIME")) {
                // set the time to wait before sleeping a thread
                // this is less aggressive than setting the wait policy to active, but should achieve similar results in most cases
#ifdef _WIN32
                _putenv_s("KMP_BLOCKTIME", "200"); // 200ms
#else
                setenv("KMP_BLOCKTIME", "200", 0); // 200ms
#endif
            }
#endif
        }

#if defined(__ARM_ARCH)
        ggml_init_arm_arch_features();
#endif

#if defined(__riscv)
        ggml_init_riscv_arch_features();
#endif

        {
            const char * env = getenv("GGML_CPU_DISABLE_FUSION");
            ggml_cpu_disable_fusion = (env != NULL && atoi(env) == 1);
        }

        is_first_call = false;
    }

    ggml_critical_section_end();
}
