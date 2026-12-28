#pragma once

// tiny check helpers shared by the v1.2.4 plan and launcher tests (standalone programs, no framework)

#include "aidev-plan.h"

#include <cstdio>
#include <string>

// v1.2.6: every default that our speed and quality tests decide, off: the plan and the command of v1.2.6 as first built.
// a test program calls it first, so that its checks keep their meaning when a V126_ constant is turned on
static inline void all_later_defaults_off() {
    aidev_plan::later_defaults & d = aidev_plan::defaults_in_use();
    d.draft_kv_4bit_cpu = d.draft_kv_4bit_card = d.draft_kv_4bit_hybrid = false;
    d.guess_by_price = d.fast_blocks_256 = d.vulkan_4bit = d.ssd_repairs = false;
}

static int g_checks = 0;
static int g_failed = 0;

#define CHECK(cond) do {                                                              \
        ++g_checks;                                                                   \
        if (!(cond)) {                                                                \
            ++g_failed;                                                               \
            fprintf(stderr, "FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond);         \
        }                                                                             \
    } while (0)

#define CHECK_EQ_STR(a, b) do {                                                       \
        ++g_checks;                                                                   \
        const std::string a_ = (a);                                                   \
        const std::string b_ = (b);                                                   \
        if (a_ != b_) {                                                               \
            ++g_failed;                                                               \
            fprintf(stderr, "FAILED %s:%d: %s\n  got:      \"%s\"\n  expected: \"%s\"\n", __FILE__, __LINE__, #a, a_.c_str(), b_.c_str()); \
        }                                                                             \
    } while (0)

static bool has(const std::string & s, const std::string & sub) {
    return s.find(sub) != std::string::npos;
}

static int test_summary(const char * name) {
    printf("%s: %d checks, %d failed\n", name, g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
