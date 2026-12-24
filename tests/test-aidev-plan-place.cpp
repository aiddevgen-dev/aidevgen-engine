// v1.2.4 tests: where the parts go and the four answers (common/aidev-plan-place.cpp)
// standalone build (no CMake tree needed), from the repository root:
//   compile this file together with the plan's .cpp files (common/aidev-plan-*.cpp) and the launcher's pure
//   .cpp files (tools/aidevgen-launcher/launcher-*.cpp except launcher-main.cpp), with -I common -I tests
// with any argument the program also prints the sentences of a few PCs.

#include "aidev-plan.h"

#include "aidev-plan-test.h"

#include <algorithm>
#include <cmath>

using namespace aidev_plan;

// the same numbers as the constants at the top of aidev-plan-place.cpp: change them together
static const int64_t SCREEN      = 922;
static const int64_t WINDOWS     = 4096;
static const int64_t LINUX       = 3072;
static const int64_t CACHE_SPARE = 650;
static const int64_t FULL_SPARE  = 1024;

static card_fact card(double gb, int64_t free_mib = 0, const std::string & backend = "CUDA", int index = 0) {
    card_fact c;
    c.backend   = backend;
    c.dev_name  = backend + std::to_string(index);
    c.vendor    = backend == "CUDA" ? "nvidia" : "amd";
    c.mem_total = (uint64_t) (gb * 1024) * MiB;
    c.mem_free  = (uint64_t) free_mib * MiB;
    return c;
}

// ram_gb as printed on the box: the PC reports 100 MiB less
static pc_facts pc_with(double ram_gb, const std::vector<card_fact> & cards = {}, drive_kind drive = drive_kind::ssd) {
    pc_facts pc;
    pc.ram_total   = (uint64_t) (ram_gb * 1024 - 100) * MiB;
    pc.cores       = 8;
    pc.logical     = 16;
    pc.model_drive = drive;
    pc.card_probe  = probe_state::ok;
    pc.cards       = cards;
    return pc;
}

static const model_row & row(const char * id) {
    return *find_model(id);
}
static const profile_row & prof(const char * name) {
    return *find_profile(name);
}
static setup put(const pc_facts & pc, const char * id, place w, const char * profile = "balanced", int chats = 1, int context = DEFAULT_CONTEXT) {
    return place_parts(pc, row(id), prof(profile), w, chats, context);
}

static int64_t mib(uint64_t bytes) {
    return (int64_t) (bytes / MiB);
}
static bool near(double a, double b, double tol) {
    return std::fabs(a - b) <= tol;
}
static bool ascii(const std::string & s) {
    for (unsigned char c : s) {
        if (c < 32 || c > 126) {
            return false;
        }
    }
    return true;
}

//
// the table of design 3.1
//

static void test_need_table() {
    struct line { const char * id; double cpu, hybrid, gpu; };
    const std::vector<line> table = {
        { "kiwi",      10.7,  9,  9.7 },
        { "ternberry", 12.4, 11, 11.2 },
        { "durian",    16.5, 15, 14.8 },
        { "cherry",    20.0, 17, 18.9 },
        { "mango",     22.7, 21, 21.7 },
    };
    const pc_facts pc = pc_with(64, { card(12) });
    for (const auto & t : table) {
        const auto need = [&](place w, bool lazy) { return full_speed_need(pc, row(t.id), prof("exact"), w, 1, lazy); };
        CHECK(near((mib(need(place::cpu, true).ram) - WINDOWS) / 1024.0, t.cpu, 0.3));
        CHECK(near((mib(need(place::hybrid, true).ram) - WINDOWS) / 1024.0, t.hybrid, 0.3));
        CHECK(near((mib(need(place::gpu, true).card) - SCREEN) / 1024.0, t.gpu, 0.3));
        CHECK(need(place::cpu, true).card == 0);
        // the lookup table counts only when it does not stay on the SSD
        CHECK(mib(need(place::cpu, false).ram - need(place::cpu, true).ram) == row(t.id).lookup_table_mib);
        CHECK(mib(need(place::hybrid, false).ram - need(place::hybrid, true).ram) == row(t.id).lookup_table_mib);
        // a second chat needs more memory where it computes
        CHECK(full_speed_need(pc, row(t.id), prof("exact"), place::cpu, 2, true).ram > need(place::cpu, true).ram);
        CHECK(full_speed_need(pc, row(t.id), prof("exact"), place::gpu, 2, true).card > need(place::gpu, true).card);
    }
    // measured: Mango hybrid with the table in RAM 31.7 GiB
    CHECK(near((mib(full_speed_need(pc, row("mango"), prof("exact"), place::hybrid, 1, false).ram) - WINDOWS) / 1024.0, 31.7, 0.3));
    pc_facts lin = pc;
    lin.windows = false;
    CHECK(mib(full_speed_need(pc, row("kiwi"), prof("exact"), place::cpu, 1, true).ram -
              full_speed_need(lin, row("kiwi"), prof("exact"), place::cpu, 1, true).ram) == WINDOWS - LINUX);
}

//
// every step of the ladder, 1 MiB above and below
//

static void test_card_steps() {
    for (const auto & m : models()) {
        const profile_row & p = prof("exact");
        const pc_facts pc0    = pc_with(64, { card(48) });
        const int64_t first   = mib(full_speed_need(pc0, m, p, place::hybrid, 1, true).card) - SCREEN;
        const int64_t all     = mib(full_speed_need(pc0, m, p, place::gpu, 1, true).card) - SCREEN;
        CHECK(first > m.every_word_mib + m.guess_experts_mib);
        CHECK(all == first + m.experts_mib);

        auto at = [&](int64_t free_mib, place w) { return place_parts(pc_with(64, { card(48, free_mib) }), m, p, w, 1); };

        // step 1 and 2: the card holds the every-word part, the guessing layer's experts and the work space
        const setup below = at(first - 1, place::hybrid);
        CHECK(below.where == place::cpu && below.changed_where && has(below.reason, m.name + " can use a graphics card from ") &&
              has(below.reason, " of free card memory. This card has "));
        CHECK(below.backend == "CPU" && below.devices.empty() && below.ans == answer::full_speed);
        const setup above = at(first, place::hybrid);
        CHECK(above.where == place::hybrid && !above.changed_where && above.every_word_on_card);
        // no useful cache there: the CPU computes the experts, the guessing layer's stay with them in RAM
        CHECK(above.card_cache_mib == 0 && !above.guess_experts_on_card && above.cpu_share == 1 && above.from_card == 0);

        // step 3: the smallest useful cache, 2 words of 8 experts and one more per layer
        const int64_t smallest = (m.experts_mib * 17 + 255) / 256;
        const setup no_cache = at(first + CACHE_SPARE + smallest - 1, place::hybrid);
        const setup cache    = at(first + CACHE_SPARE + smallest, place::hybrid);
        CHECK(no_cache.where == place::hybrid && no_cache.card_cache_mib == 0);
        CHECK(cache.card_cache_mib == smallest && cache.guess_experts_on_card && cache.cpu_share == 0 && cache.from_card > 0);
        // a profile that uses fewer experts per word is served by a smaller cache, more chats need a larger one
        CHECK(place_parts(pc_with(64, { card(48, first + CACHE_SPARE + smallest - 1) }), m, prof("balanced"), place::hybrid, 1).card_cache_mib > 0);
        CHECK(place_parts(pc_with(64, { card(48, first + CACHE_SPARE + smallest + 900) }), m, p, place::hybrid, 4).card_cache_mib == 0);

        // the cache grows with the card, without a cap, up to all experts
        CHECK(at(first + CACHE_SPARE + m.experts_mib - 1, place::hybrid).card_cache_mib == m.experts_mib - 1);
        CHECK(at(first + CACHE_SPARE + m.experts_mib + 5000, place::hybrid).card_cache_mib == m.experts_mib);

        // everything on the card, with spare room
        const setup tight = at(all + FULL_SPARE - 1, place::gpu);
        CHECK(tight.where == place::hybrid && tight.changed_where && tight.card_cache_mib > 0 && has(tight.reason, "free on the graphics card"));
        const setup full = at(all + FULL_SPARE, place::gpu);
        CHECK(full.where == place::gpu && !full.changed_where && full.experts_on_card && full.card_cache_mib == 0);
        CHECK(full.from_card == 1 && full.from_ram == 0 && full.from_ssd == 0 && full.ans == answer::full_speed);
        CHECK_EQ_STR(full.in_memory, "everything");
    }
}

static void test_ram_steps() {
    for (const auto & m : models()) {
        for (place w : { place::cpu, place::hybrid }) {
            for (drive_kind d : { drive_kind::ssd, drive_kind::hdd }) {
                pc_facts pc = pc_with(64, { card(8) }, d);
                const int64_t need = mib(full_speed_need(pc, m, prof("balanced"), w, 1, d == drive_kind::ssd).ram);
                pc.ram_total = (uint64_t) need * MiB;
                const setup in = place_parts(pc, m, prof("balanced"), w, 1);
                CHECK(in.where == w && !in.model_mapped && !in.ram_tier && in.ans == answer::full_speed && in.from_ssd == 0);
                CHECK(mib(in.ram_for_full_speed) == need);
                CHECK_EQ_STR(in.in_memory, "everything");
                CHECK_EQ_STR(in.next, "");
                pc.ram_total -= MiB;
                const setup out = place_parts(pc, m, prof("balanced"), w, 1);
                CHECK(out.where == w && out.model_mapped && out.ram_tier && out.ans == answer::slower && out.prompt_cache_mib == 0);
                CHECK(has(out.in_memory, "% of experts") && has(out.reason, "so part is read from the drive"));
                CHECK(d == drive_kind::hdd || out.from_ssd > 0);
            }
        }
        // very slow: not even the every-word part and the work space
        pc_facts pc = pc_with(64);
        const int64_t work = mib(full_speed_need(pc, m, prof("balanced"), place::cpu, 1, true).ram) - WINDOWS -
                             m.every_word_mib - m.experts_mib - m.guess_experts_mib - m.word_table_mib;
        pc.ram_total = (uint64_t) (WINDOWS + m.every_word_mib + work) * MiB;
        CHECK(place_parts(pc, m, prof("balanced"), place::cpu, 1).ans == answer::slower);
        pc.ram_total -= MiB;
        const setup s = place_parts(pc, m, prof("balanced"), place::cpu, 1);
        CHECK(s.ans == answer::very_slow && has(s.reason, "very slow") && s.model_mapped);
    }
}

// what comes out for the PCs people have
static void test_known_sizes() {
    struct line { double gb; const char * hybrid_cache; const char * gpu; const char * no_help; };
    // models with a cache on that card / completely on it / that the card cannot help
    const std::vector<line> cards = {
        { 2,  "",                                   "",                                   "mango cherry kiwi durian ternberry" },
        { 4,  "",                                   "",                                   "cherry" },
        { 6,  "mango kiwi durian ternberry",        "",                                   "" },
        { 8,  "mango cherry kiwi durian ternberry", "",                                   "" },
        { 12, "mango cherry kiwi durian ternberry", "kiwi",                               "" },
        { 16, "mango cherry kiwi durian ternberry", "kiwi ternberry",                     "" },
        { 20, "mango cherry kiwi durian ternberry", "kiwi ternberry durian",              "" },
        { 24, "mango cherry kiwi durian ternberry", "mango cherry kiwi durian ternberry", "" },
    };
    for (const auto & t : cards) {
        for (bool free_known : { false, true }) {
            // with a screen on it about 0.9 GiB of a card is used
            const pc_facts pc = pc_with(64, { card(t.gb, free_known ? (int64_t) (t.gb * 1024) - 900 : 0) });
            CHECK(possible_places(pc).size() == 3);
            for (const auto & m : models()) {
                const setup h = place_parts(pc, m, prof("exact"), place::hybrid, 1);
                const setup g = place_parts(pc, m, prof("exact"), place::gpu, 1);
                CHECK((h.card_cache_mib > 0) == has(t.hybrid_cache, m.id));
                CHECK((h.where == place::cpu) == has(t.no_help, m.id));
                CHECK((g.where == place::gpu) == has(t.gpu, m.id));
                CHECK(g.changed_where != has(t.gpu, m.id));
                CHECK(h.ans == answer::full_speed && g.ans == answer::full_speed); // 64 GB of RAM
            }
        }
    }

    struct ram_line { double gb; drive_kind drive; const char * full; };
    const std::vector<ram_line> rams = {
        { 8,  drive_kind::ssd,       "" },
        { 16, drive_kind::ssd,       "kiwi" },
        { 24, drive_kind::ssd,       "kiwi ternberry durian" },
        { 32, drive_kind::ssd,       "mango cherry kiwi durian ternberry" },
        { 64, drive_kind::ssd,       "mango cherry kiwi durian ternberry" },
        { 16, drive_kind::hdd,       "" },
        { 24, drive_kind::hdd,       "ternberry" },
        { 32, drive_kind::hdd,       "kiwi durian ternberry" },
        { 64, drive_kind::hdd,       "mango cherry kiwi durian ternberry" },
        { 16, drive_kind::removable, "" },
        { 16, drive_kind::unknown,   "kiwi" },
        { 32, drive_kind::unknown,   "mango cherry kiwi durian ternberry" },
    };
    for (const auto & t : rams) {
        for (const auto & m : models()) {
            const setup s = place_parts(pc_with(t.gb, {}, t.drive), m, prof("balanced"), place::cpu, 1);
            CHECK((s.ans == answer::full_speed) == has(t.full, m.id));
        }
    }

    // the cache sizes that the 6 GB and 8 GB stand-ins ran with came from "free - 3600"
    CHECK(put(pc_with(64, { card(8, 7168) }), "durian", place::hybrid).card_cache_mib == 3568);
    CHECK(put(pc_with(64, { card(6, 5244) }), "durian", place::hybrid).card_cache_mib == 1644);
    // Durian on a 16 GB card with a screen: too tight for everything, so nearly all of its experts are cached
    const setup d16 = put(pc_with(64, { card(16) }), "durian", place::gpu, "exact");
    CHECK(d16.where == place::hybrid && d16.card_cache_mib > 0.93 * row("durian").experts_mib);
    CHECK(has(d16.reason, "20 GB") && has(d16.reason, "16 GB"));
}

// RAM is rounded one way, in the first line of the screen and in the sentences
static void test_ram_as_shown() {
    CHECK(ram_size_gb(16 * GiB) == 16 && ram_size_gb(15 * GiB) == 16 && ram_size_gb(14 * GiB) == 14);
    CHECK(ram_size_gb(47 * GiB + 200 * MiB) == 48 && ram_size_gb(64 * GiB - 100 * MiB) == 64);

    pc_facts pc = pc_with(64);
    pc.ram_total = 15 * GiB + 400 * MiB; // a 16 GB PC with built-in graphics
    CHECK(has(put(pc, "mango", place::cpu).reason, "This PC has 16 GB, so part is read from the drive."));
    pc.ram_total = 47 * GiB + 200 * MiB;
    CHECK(has(put(pc, "mango", place::cpu).reason, "This PC has 48 GB."));

    // reads as 32 GB and is still short: it must not say that 32 GB are needed and that the PC has them
    model_row big = row("mango");
    pc.ram_total  = 32 * GiB;
    const int64_t need = mib(full_speed_need(pc, big, prof("balanced"), place::cpu, 1, true).ram);
    big.experts_mib += (int) (31 * 1024 - need);
    pc.ram_total = 30 * GiB + 200 * MiB;
    const setup s = place_parts(pc, big, prof("balanced"), place::cpu, 1);
    CHECK(s.ans == answer::slower);
    CHECK_EQ_STR(s.reason, "This PC has 32 GB of RAM, but not all of it can be used. Mango needs a bit more, so part is read "
                           "from the drive.");
}

//
// the drive
//

static void test_drive() {
    const pc_facts ssd = pc_with(64);
    CHECK(put(ssd, "mango", place::cpu).lazy_lookup);
    for (drive_kind d : { drive_kind::hdd, drive_kind::removable }) {
        for (double ram : { 16.0, 64.0 }) {
            const setup s = put(pc_with(ram, { card(8) }, d), "mango", place::hybrid);
            CHECK(!s.lazy_lookup && has(s.reason, d == drive_kind::hdd ? "hard disk" : "removable drive") && !s.tested_kind);
        }
    }
    // unknown: from the SSD only when RAM could not hold the table anyway
    pc_facts pc = pc_with(64, {}, drive_kind::unknown);
    const int64_t with_table = mib(full_speed_need(pc, row("mango"), prof("balanced"), place::cpu, 1, false).ram);
    pc.ram_total = (uint64_t) with_table * MiB;
    CHECK(!put(pc, "mango", place::cpu).lazy_lookup && !put(pc, "mango", place::cpu).model_mapped);
    pc.ram_total -= MiB;
    CHECK(put(pc, "mango", place::cpu).lazy_lookup && !put(pc, "mango", place::cpu).model_mapped);

    // the only refusal: no room for the file, and it is not there yet
    pc_facts full = pc_with(64, { card(12) });
    full.downloads_known = true;
    full.drive_free      = row("mango").file_bytes - 1;
    const setup no = put(full, "mango", place::hybrid);
    CHECK(no.ans == answer::cannot_run && has(no.reason, "34.1 GB") && has(no.reason, "34.0 GB"));
    CHECK_EQ_STR(no.next, "aidevgen --model cherry");
    full.drive_free = row("mango").file_bytes;
    CHECK(put(full, "mango", place::hybrid).ans == answer::full_speed);
    full.drive_free = 5 * GiB;
    CHECK(put(full, "mango", place::cpu).ans == answer::cannot_run);
    CHECK_EQ_STR(put(full, "mango", place::cpu).next, "");
    full.downloaded = { "kiwi" };
    CHECK_EQ_STR(put(full, "mango", place::cpu).next, "aidevgen --model kiwi");
    CHECK(put(full, "kiwi", place::cpu).ans == answer::full_speed);
    full.downloads_known = false; // not checked: not a reason to refuse
    CHECK(put(full, "mango", place::cpu).ans == answer::full_speed);
    full.downloads_known = true;
    full.drive_free      = 0;     // unknown
    CHECK(put(full, "mango", place::cpu).ans == answer::full_speed);
}

// a removable drive can be as fast as a built-in one: it is not called slow, and a measured speed is named
static void test_removable_drive() {
    pc_facts usb = pc_with(16, { card(8) }, drive_kind::removable);
    const setup s = put(usb, "mango", place::hybrid);
    CHECK(s.ans == answer::slower);
    CHECK(has(s.reason, "removable drive, which can be slower than a built-in SSD, so replies can take longer."));
    CHECK(!has(s.reason, "much slower"));
    CHECK(has(put(pc_with(64, {}, drive_kind::removable), "mango", place::cpu).reason, "so starting can take longer."));
    usb.drive_read_mib_s = 400;
    const setup read = put(usb, "mango", place::hybrid);
    CHECK(has(read.reason, "A short test read about 419 MB per second from it.") && !has(read.reason, "slower than"));
    // a hard disk is slower, and that is said as before
    CHECK(has(put(pc_with(16, {}, drive_kind::hdd), "mango", place::cpu).reason, "hard disk, which is much slower than an SSD"));
}

// an interrupted download: the drive only needs room for the rest of the file
static void test_part_download() {
    const model_row & m = row("mango"); // 34.1 GB
    pc_facts pc = pc_with(64, { card(12) });
    pc.downloads_known = true;
    pc.drive_free      = 15000000000ull;
    CHECK(download_left(pc, m) == (int64_t) m.file_bytes);
    CHECK(put(pc, "mango", place::cpu).ans == answer::cannot_run);
    // 25 of 34 GB are there and 15 GB are free: it starts
    pc.part_bytes = { { "kiwi", 1000 }, { "mango", 25000000000ull } };
    CHECK(download_left(pc, m) == (int64_t) (m.file_bytes - 25000000000ull));
    const setup s = put(pc, "mango", place::cpu);
    CHECK(s.ans == answer::full_speed && s.to_download == download_left(pc, m));
    pc.drive_free = 8000000000ull; // not even the rest has room
    const setup no = put(pc, "mango", place::cpu);
    CHECK(no.ans == answer::cannot_run);
    CHECK_EQ_STR(no.reason, "Mango still needs 9.1 GB of its 34.1 GB file and the drive has 8.0 GB free.");
    pc.part_bytes = { { "mango", m.file_bytes + 5 } };
    CHECK(download_left(pc, m) == 0 && put(pc, "mango", place::cpu).ans != answer::cannot_run);
    pc.part_bytes.clear();
    pc.downloaded = { "mango" };
    CHECK(download_left(pc, m) == 0 && put(pc, "mango", place::cpu).to_download == 0);
    pc.downloads_known = false; // the folder was not checked: nothing is claimed
    CHECK(download_left(pc, m) == -1 && put(pc, "mango", place::cpu).to_download == -1);
}

// cards of two makers: the group that holds what was asked, then the one with the larger expert cache
static void test_two_makers() {
    // a small NVIDIA card beside a large card of another maker (GTX 1650 + RX 6800)
    const pc_facts pc = pc_with(64, { card(4), card(16, 0, "Vulkan") });
    const setup g = put(pc, "kiwi", place::gpu);
    CHECK(g.where == place::gpu && !g.changed_where && g.backend == "Vulkan");
    CHECK(g.devices.size() == 1 && g.devices[0] == "Vulkan0");
    const setup h = put(pc, "kiwi", place::hybrid);
    CHECK(h.backend == "Vulkan" && h.card_cache_mib > 0);
    CHECK(put(pc_with(64, { card(16), card(8, 0, "Vulkan") }), "kiwi", place::hybrid).backend == "CUDA");
    // neither holds all of Cherry: the NVIDIA card has room for a cache, so it stays
    CHECK(put(pc_with(64, { card(8), card(16, 0, "Vulkan") }), "cherry", place::hybrid).backend == "CUDA");
    // the large one is the NVIDIA card: it stays
    const setup n = put(pc_with(64, { card(16), card(4, 0, "Vulkan") }), "kiwi", place::gpu);
    CHECK(n.backend == "CUDA" && n.where == place::gpu);
    // equal cards: CUDA, although the work space constants make the two differ by a few MiB
    for (const auto & m : models()) {
        for (place w : { place::gpu, place::hybrid }) {
            CHECK(put(pc_with(64, { card(12), card(12, 0, "Vulkan") }), m.id.c_str(), w).backend == "CUDA");
        }
    }
}

//
// each wrong "Won't fit" of v1.2.3 (design 5.3)
//

static void test_wrong_wont_fit() {
    // 1. a model that is not completely loaded still gets a setup
    for (const auto & m : models()) {
        const setup s = place_parts(pc_with(8), m, prof("balanced"), place::cpu, 1);
        CHECK(s.where == place::cpu && s.ans != answer::cannot_run && s.model_mapped && !s.reason.empty());
    }
    const setup m16 = put(pc_with(16), "mango", place::cpu);
    CHECK(m16.ans == answer::slower && m16.experts_in_memory > 0.3 && m16.experts_in_memory < 0.6);
    CHECK_EQ_STR(m16.reason, "Mango runs fully with 32 GB of RAM. This PC has 16 GB, so part is read from the drive.");
    CHECK_EQ_STR(m16.next, "aidevgen --model kiwi");

    // 2. Durian on a PC that reports slightly less than 32 GiB
    pc_facts pc = pc_with(32);
    pc.ram_total = 32 * GiB - 1;
    CHECK(put(pc, "durian", place::cpu).ans == answer::full_speed);
    pc.ram_total = 31 * GiB + 512 * MiB;
    CHECK(put(pc, "durian", place::cpu).ans == answer::full_speed);

    // 3. a small card is not ignored and does not refuse
    for (const char * id : { "mango", "kiwi", "durian", "ternberry" }) {
        const setup s = put(pc_with(32, { card(6) }), id, place::hybrid);
        CHECK(s.where == place::hybrid && s.card_cache_mib > 0 && s.ans == answer::full_speed);
        const setup t = put(pc_with(32, { card(2) }), id, place::hybrid);
        CHECK(t.where == place::cpu && t.changed_where && t.ans == answer::full_speed && has(t.reason, "This card has 2 GB"));
    }

    // 4. Cherry when the card check failed
    for (probe_state st : { probe_state::failed, probe_state::timed_out }) {
        pc_facts f = pc_with(32);
        f.card_probe = st;
        CHECK(possible_places(f).size() == 1 && possible_places(f)[0] == place::cpu);
        CHECK(put(f, "cherry", place::cpu).ans == answer::full_speed);
        const setup s = put(f, "cherry", place::hybrid);
        CHECK(s.where == place::cpu && s.changed_where && s.ans == answer::full_speed && has(s.reason, "could not be checked"));
    }

    // 5. Cherry with an NVIDIA card and little RAM: slower, not full speed
    const setup c = put(pc_with(16, { card(12) }), "cherry", place::hybrid);
    CHECK(c.where == place::hybrid && c.ans == answer::slower && c.from_ssd > 0 && c.card_cache_mib > 0);

    // Mango with 8 GB of RAM and a 2 GB card runs
    for (place w : { place::cpu, place::hybrid, place::gpu }) {
        const setup s = put(pc_with(8, { card(2) }), "mango", w);
        CHECK(s.where == place::cpu && (s.ans == answer::slower || s.ans == answer::very_slow));
        CHECK_EQ_STR(s.in_memory, "1% of experts"); // the engine keeps at least 256 MiB of them
    }
}

//
// what must hold on every PC
//

static void check_setup(const pc_facts & pc, const model_row & m, const profile_row & p, place asked, int chats, const setup & s,
                        int context = DEFAULT_CONTEXT) {
    CHECK(s.model == m.id && s.profile == p.name && s.chats == chats && s.context == context);
    CHECK(has(s.reason, "each take ") == (context != DEFAULT_CONTEXT && chats > 1));
    CHECK(has(s.reason, "A chat length of ") == (context != DEFAULT_CONTEXT && chats == 1));
    CHECK(!has(s.reason, "n't fit") && !has(s.reason, "not fit"));
    CHECK(s.where != place::any && s.changed_where == (s.where != asked));
    CHECK(s.ans != answer::cannot_run);
    CHECK(near(s.from_card + s.from_ram + s.from_ssd, 1, 1e-9) && s.from_card >= 0 && s.from_ram >= 0 && s.from_ssd >= 0);
    CHECK(s.experts_in_memory >= 0 && s.experts_in_memory <= 1);

    // no plain load while RAM is too small, and no claim of full speed while experts are read from the drive
    CHECK(s.model_mapped || pc.ram_total >= s.ram_for_full_speed);
    CHECK(s.ans != answer::full_speed || s.from_ssd < 1e-9);
    CHECK(s.ram_tier == (s.model_mapped && s.where != place::gpu));
    CHECK(s.prompt_cache_mib >= 0 && s.prompt_cache_mib <= 8192 && (!s.model_mapped || s.prompt_cache_mib == 0));
    CHECK(pc.model_drive != drive_kind::ssd || s.lazy_lookup);
    CHECK((pc.model_drive != drive_kind::hdd && pc.model_drive != drive_kind::removable) || !s.lazy_lookup);

    if (s.where == place::cpu) {
        CHECK(s.backend == "CPU" && s.devices.empty() && !s.every_word_on_card && !s.guess_experts_on_card);
        CHECK(s.card_cache_mib == 0 && !s.experts_on_card && s.card_for_full_speed == 0 && s.from_card == 0);
    } else {
        const card_fact & c = pc.cards.front();
        const int64_t room  = c.mem_free > 0 ? mib(c.mem_free) : mib(c.mem_total) - SCREEN;
        CHECK(s.backend == c.backend && s.devices.size() == 1 && s.devices[0] == c.dev_name && s.every_word_on_card);
        CHECK(s.experts_on_card == (s.where == place::gpu));
        CHECK(!s.guess_experts_on_card || s.backend == "CUDA");
        CHECK(s.card_cache_mib <= m.experts_mib);
        CHECK(s.card_cache_mib == 0 || s.card_cache_mib + mib(s.card_for_full_speed) - SCREEN + CACHE_SPARE <= room);
        CHECK(!s.experts_on_card || mib(s.card_for_full_speed) - SCREEN + FULL_SPARE <= room);
        CHECK(!s.tested_kind || (s.backend == "CUDA" && mib(c.mem_total) <= 12288));
    }

    CHECK((s.in_memory == "everything") == (s.ans == answer::full_speed));
    CHECK(!s.reason.empty() && s.reason.back() == '.' && ascii(s.reason) && !has(s.reason, "  "));
    if (s.ans == answer::full_speed) {
        CHECK(s.next.empty());
    } else if (!s.next.empty()) {
        const std::string start = "aidevgen --model ";
        const std::string end   = context == DEFAULT_CONTEXT ? "" : " --context " + context_text(context);
        const model_row * n = s.next.size() > start.size() + end.size() ?
                              find_model(s.next.substr(start.size(), s.next.size() - start.size() - end.size())) : nullptr;
        CHECK(n != nullptr && s.next == start + n->id + end);
        CHECK(n != nullptr && n->auto_pick && n->id != m.id && place_parts(pc, *n, p, asked, chats, context).ans == answer::full_speed);
    }

    const std::vector<setup> steps = step_down(pc, m, p, s);
    CHECK(steps.size() <= 3 && (s.where == place::cpu || !steps.empty()));
    CHECK(steps.empty() == (s.where == place::cpu && s.model_mapped));
    CHECK(steps.empty() || steps.back().where == place::cpu);
    int cache = s.where == place::gpu ? m.experts_mib : s.card_cache_mib;
    for (const auto & n : steps) {
        CHECK(n.model == s.model && n.profile == s.profile && n.chats == s.chats && n.context == s.context && n.where != place::any);
        CHECK(n.changed_where == (n.where != asked) && ascii(n.reason) && !n.reason.empty());
        CHECK(n.card_cache_mib <= cache); // each step uses less of the card
        cache = n.card_cache_mib;
        CHECK(n.guesses == 0 && n.est_tok_s == 0); // the rules are the caller's
    }
}

static void test_everywhere() {
    std::vector<std::vector<card_fact>> cards = { {} };
    for (double gb : { 2, 4, 6, 8, 10, 12, 16, 20, 24 }) {
        cards.push_back({ card(gb) });
        cards.push_back({ card(gb, (int64_t) (gb * 1024) - 700) });
        cards.push_back({ card(gb, (int64_t) (gb * 512)) }); // half of it is used by something else
        cards.push_back({ card(gb, 0, "Vulkan") });
    }
    for (const auto & cs : cards) {
        for (double ram : { 4, 8, 12, 16, 24, 32, 64 }) {
            for (drive_kind d : { drive_kind::ssd, drive_kind::hdd, drive_kind::removable, drive_kind::unknown }) {
                pc_facts pc = pc_with(ram, cs, d);
                pc.windows = ram != 12;
                for (const auto & m : models()) {
                    for (const char * profile : { "exact", "balanced", "turbo_plus" }) {
                        for (int chats : { 1, 2, 8 }) {
                            for (place w : { place::cpu, place::hybrid, place::gpu }) {
                                check_setup(pc, m, prof(profile), w, chats, place_parts(pc, m, prof(profile), w, chats));
                            }
                        }
                    }
                    for (int context : { MIN_CONTEXT, 65536, MAX_CONTEXT }) {
                        for (int chats : { 1, 8 }) {
                            for (place w : { place::cpu, place::hybrid, place::gpu }) {
                                check_setup(pc, m, prof("balanced"), w, chats, place_parts(pc, m, prof("balanced"), w, chats, context), context);
                            }
                        }
                    }
                }
            }
        }
    }

    // more RAM or a larger card never makes it worse
    for (const auto & m : models()) {
        for (place w : { place::cpu, place::hybrid }) {
            double last = -1;
            for (int gb = 4; gb <= 64; ++gb) {
                const setup s = place_parts(pc_with(gb, { card(6) }), m, prof("balanced"), w, 1);
                CHECK(s.experts_in_memory >= last);
                last = s.experts_in_memory;
            }
        }
        int cache = 0;
        for (int gb = 2; gb <= 24; ++gb) {
            const setup s = place_parts(pc_with(64, { card(gb) }), m, prof("exact"), place::hybrid, 1);
            CHECK(s.card_cache_mib >= cache);
            cache = s.card_cache_mib;
        }
    }

    // unknown facts do not refuse and do not crash
    const setup s = place_parts(pc_facts(), row("kiwi"), prof("exact"), place::cpu, 0);
    CHECK(s.chats == 1 && s.model_mapped && s.ans == answer::slower && has(s.reason, "could not be read"));
}

//
// several cards, other makers, the steps after a failed start
//

static void test_several_cards() {
    // the larger one is the main card, whatever the order
    const pc_facts two = pc_with(64, { card(8, 0, "CUDA", 0), card(12, 0, "CUDA", 1) });
    // with RAM for full speed the main card is enough, so it alone is used
    const setup h = put(two, "durian", place::hybrid, "exact");
    CHECK(h.devices.size() == 1 && h.devices[0] == "CUDA1" && h.tested_kind && h.ans == answer::full_speed);
    CHECK(h.card_cache_mib == put(pc_with(64, { card(12) }), "durian", place::hybrid, "exact").card_cache_mib);
    const setup enough = put(pc_with(64, { card(8, 0, "CUDA", 0), card(24, 0, "CUDA", 1) }), "kiwi", place::gpu, "exact");
    CHECK(enough.where == place::gpu && enough.devices.size() == 1 && enough.devices[0] == "CUDA1");
    CHECK(has(enough.reason, "on the graphics card (24 GB)"));
    // RAM is short, so one card alone is not full speed: both are used
    const setup both = put(pc_with(16, { card(8, 0, "CUDA", 0), card(12, 0, "CUDA", 1) }), "cherry", place::hybrid, "exact");
    CHECK(both.ans == answer::slower && both.devices.size() == 2 && both.devices[0] == "CUDA1" && !both.tested_kind);
    // Durian needs more than either card has, both together hold it
    const setup g = put(two, "durian", place::gpu, "exact");
    CHECK(g.where == place::gpu && g.experts_on_card && g.devices.size() == 2 && !g.tested_kind && has(g.reason, "2 graphics cards"));
    CHECK(g.devices.size() == 2 && g.devices[0] == "CUDA1" && g.devices[1] == "CUDA0");
    // not even both together hold Mango: card and RAM, where the main card is enough
    const setup m = put(two, "mango", place::gpu, "exact");
    CHECK(m.where == place::hybrid && m.changed_where && m.devices.size() == 1 && has(m.reason, "The 2 cards have"));

    // both cards -> the main card alone -> half the cache -> CPU
    const auto steps = step_down(two, row("durian"), prof("exact"), g);
    CHECK(steps.size() == 3);
    if (steps.size() == 3) {
        CHECK(steps[0].where == place::hybrid && steps[0].devices.size() == 1 && steps[0].devices[0] == "CUDA1" && steps[0].changed_where);
        CHECK(steps[1].where == place::hybrid && steps[1].card_cache_mib == steps[0].card_cache_mib / 2);
        CHECK(steps[2].where == place::cpu && steps[2].devices.empty() && steps[2].changed_where);
    }

    // one card that holds everything -> card and RAM -> half the cache -> CPU
    const pc_facts big = pc_with(64, { card(24) });
    const auto one = step_down(big, row("kiwi"), prof("exact"), put(big, "kiwi", place::gpu, "exact"));
    CHECK(one.size() == 3 && one[0].where == place::hybrid && one[0].card_cache_mib == row("kiwi").experts_mib);
    CHECK(one.size() == 3 && one[1].card_cache_mib == row("kiwi").experts_mib / 2 && one[2].where == place::cpu);

    // half of a small cache is no cache
    const pc_facts six = pc_with(64, { card(6) });
    const auto small = step_down(six, row("durian"), prof("exact"), put(six, "durian", place::hybrid, "exact"));
    CHECK(small.size() == 2 && small[0].where == place::hybrid && small[0].card_cache_mib == 0 && small[1].where == place::cpu);
    const pc_facts four = pc_with(64, { card(4) });
    CHECK(step_down(four, row("durian"), prof("exact"), put(four, "durian", place::hybrid, "exact")).size() == 1);

    // the CPU did not start either: once more with less in RAM, then nothing is left
    const pc_facts cpu = pc_with(64);
    const auto low = step_down(cpu, row("mango"), prof("balanced"), put(cpu, "mango", place::cpu));
    CHECK(low.size() == 1 && low[0].where == place::cpu && low[0].model_mapped && low[0].ram_tier && !low[0].changed_where);
    CHECK(low.size() == 1 && step_down(cpu, row("mango"), prof("balanced"), low[0]).empty());

    // a card that this build cannot use counts as no card
    card_fact bad = card(12);
    bad.usable = false;
    CHECK(possible_places(pc_with(64, { bad })).size() == 1);
    CHECK(put(pc_with(64, { bad }), "kiwi", place::gpu).where == place::cpu);
    // cards of two makers are not mixed; a small NVIDIA card does not hide a large card of another maker
    const setup amd = put(pc_with(64, { card(2), card(16, 0, "Vulkan") }), "kiwi", place::hybrid);
    CHECK(amd.backend == "Vulkan" && amd.devices.size() == 1 && amd.card_cache_mib > 0 && !amd.guess_experts_on_card && !amd.tested_kind);
    // a NVIDIA card with room for a cache stays, also beside a larger card of another maker (test_two_makers has the other cases)
    const setup nv = put(pc_with(64, { card(16, 0, "Vulkan"), card(8) }), "kiwi", place::hybrid);
    CHECK(nv.backend == "CUDA" && nv.devices.size() == 1);
}

static void test_tested_kind() {
    const card_fact c12 = card(12);
    CHECK(put(pc_with(64), "mango", place::cpu).tested_kind);
    CHECK(put(pc_with(64, { c12 }), "cherry", place::hybrid, "exact").tested_kind);
    CHECK(put(pc_with(64, { card(8) }), "durian", place::hybrid, "exact").tested_kind);
    CHECK(put(pc_with(64, { card(4) }), "durian", place::hybrid, "exact").tested_kind);
    CHECK(put(pc_with(64, { c12 }), "kiwi", place::gpu, "exact").tested_kind); // all on the card, run with Kiwi
    CHECK(!put(pc_with(64, { card(24) }), "kiwi", place::gpu, "exact").tested_kind);
    CHECK(!put(pc_with(64, { card(16) }), "durian", place::hybrid, "exact").tested_kind);
    CHECK(!put(pc_with(8), "mango", place::cpu).tested_kind);
    CHECK(put(pc_with(19), "durian", place::cpu).tested_kind); // the tier held to 88% of the experts
    CHECK(put(pc_with(64), "mango", place::cpu, "exact", 4).tested_kind);
    CHECK(!put(pc_with(64), "mango", place::cpu, "exact", 8).tested_kind);
    // chat lengths: 16k, 32k and 64k were run with one chat, on card + RAM and on the processor
    for (int context : { 4096, 16384, 32768, 65536 }) {
        CHECK(put(pc_with(64), "kiwi", place::cpu, "balanced", 1, context).tested_kind);
        CHECK(put(pc_with(64, { c12 }), "cherry", place::hybrid, "exact", 1, context).tested_kind);
    }
    CHECK(!put(pc_with(64), "kiwi", place::cpu, "balanced", 1, 131072).tested_kind);              // 128k: on the card only
    CHECK(put(pc_with(64, { c12 }), "cherry", place::hybrid, "exact", 1, 131072).tested_kind);
    CHECK(!put(pc_with(64, { c12 }), "cherry", place::hybrid, "exact", 1, 262144).tested_kind);   // longer: not run
    CHECK(!put(pc_with(64), "kiwi", place::cpu, "balanced", 2, 65536).tested_kind);               // two long chats: not run
    CHECK(!put(pc_with(64, { card(24) }), "kiwi", place::gpu, "exact", 1, 65536).tested_kind);    // 24 GB card: not run
    pc_facts lin = pc_with(64, { c12 });
    lin.windows = false;
    CHECK(put(lin, "mango", place::cpu).tested_kind && !put(lin, "mango", place::hybrid).tested_kind);
}

static void print_examples() {
    struct ex { const char * what; pc_facts pc; };
    const std::vector<ex> pcs = {
        { "64 GB + 12 GB card",           pc_with(64, { card(12) }) },
        { "32 GB",                        pc_with(32) },
        { "16 GB",                        pc_with(16) },
        { "16 GB + 8 GB card",            pc_with(16, { card(8) }) },
        { "8 GB + 2 GB card",             pc_with(8, { card(2) }) },
        { "32 GB + 4 GB card",            pc_with(32, { card(4) }) },
        { "32 GB + 8 GB card, 1 GB free", pc_with(32, { card(8, 1024) }) },
        { "24 GB, hard disk",             pc_with(24, {}, drive_kind::hdd) },
        { "64 GB + 12 + 8 GB cards",      pc_with(64, { card(12), card(8, 0, "CUDA", 1) }) },
        { "6 GB",                         pc_with(6) },
    };
    for (const auto & e : pcs) {
        printf("== %s\n", e.what);
        for (const auto & m : models()) {
            for (place w : possible_places(e.pc)) {
                const setup s = place_parts(e.pc, m, prof("balanced"), w, 1);
                printf("  %-9s %-6s -> %-6s ans %d card cache %5d ram %.2f/%.2f/%.2f %-16s %s [%s]%s\n", m.name.c_str(), place_name(w),
                       place_name(s.where), (int) s.ans, s.card_cache_mib, s.from_card, s.from_ram, s.from_ssd, s.in_memory.c_str(),
                       s.reason.c_str(), s.next.c_str(), s.tested_kind ? " tested" : "");
                if (m.id == "durian") {
                    for (const auto & n : step_down(e.pc, m, prof("balanced"), s)) {
                        printf("      then %-6s cache %5d %s\n", place_name(n.where), n.card_cache_mib, n.reason.c_str());
                    }
                }
            }
        }
    }
}

// a card that is too small to be used: the sentence names the model, the size from which a card is used and what this
// card has. never "needs" (the model runs without a card) and never "helps" (at that size the card is not faster yet)
static void test_small_card_sentence() {
    const setup two = put(pc_with(64, { card(2, 2048 - 860) }), "mango", place::hybrid, "exact");
    printf("small card: %s\n", two.reason.c_str());
    CHECK(two.where == place::cpu && two.changed_where && two.ans == answer::full_speed);
    CHECK(has(two.reason, "Mango can use a graphics card from 4 GB. This card has 2 GB, so the processor does the work."));

    const setup busy = put(pc_with(64, { card(12, 2500) }), "mango", place::hybrid, "exact");
    printf("busy card:  %s\n", busy.reason.c_str());
    CHECK(busy.where == place::cpu && busy.changed_where);
    CHECK(has(busy.reason, "Mango can use a graphics card from 3.1 GB of free card memory. This card has 2.4 GB free, so the processor does the work."));

    // used, but without a cache: no promise of speed
    const setup four = put(pc_with(64, { card(4, 4096 - 860) }), "mango", place::hybrid, "exact");
    printf("no cache:   %s\n", four.reason.c_str());
    CHECK(four.where == place::hybrid && four.card_cache_mib == 0);
    CHECK(has(four.reason, "so it is not faster than the processor alone."));

    for (const setup * s : { &two, &busy, &four }) {
        CHECK(!has(s->reason, "helps") && !has(s->reason, "needs a graphics card") && !has(s->reason, "at least"));
    }
}

//
// the chat length (--context)
//

static bool same_setup(const setup & a, const setup & b) {
    return a.model == b.model && a.where == b.where && a.profile == b.profile && a.chats == b.chats && a.context == b.context &&
           a.changed_where == b.changed_where && a.backend == b.backend && a.devices == b.devices &&
           a.every_word_on_card == b.every_word_on_card && a.guess_experts_on_card == b.guess_experts_on_card &&
           a.card_cache_mib == b.card_cache_mib && a.cpu_share == b.cpu_share && a.experts_on_card == b.experts_on_card &&
           a.model_mapped == b.model_mapped && a.ram_tier == b.ram_tier && a.lazy_lookup == b.lazy_lookup &&
           a.prompt_cache_mib == b.prompt_cache_mib && a.from_card == b.from_card && a.from_ram == b.from_ram && a.from_ssd == b.from_ssd &&
           a.experts_in_memory == b.experts_in_memory && a.ram_for_full_speed == b.ram_for_full_speed &&
           a.card_for_full_speed == b.card_for_full_speed && a.ans == b.ans && a.tested_kind == b.tested_kind && a.in_memory == b.in_memory &&
           a.reason == b.reason && a.next == b.next && a.to_download == b.to_download;
}

// the usual chat length gives what the plan gave before the option existed. the numbers were written down from that
// version (commit 1dcb7c89), profile exact, one chat
static void test_usual_chat_length() {
    struct line { int ram_gb; const char * id; place asked, where; int cache; int64_t ram, card; answer ans; };
    const answer full = answer::full_speed, slow = answer::slower;
    const std::vector<line> before = {
        { 64, "mango",     place::cpu,    place::cpu,    0,    27410, 0,     full },
        { 64, "mango",     place::hybrid, place::hybrid, 7470, 25646, 4002,  full },
        { 64, "mango",     place::gpu,    place::hybrid, 7470, 25646, 4002,  full },
        { 64, "cherry",    place::cpu,    place::cpu,    0,    24591, 0,     full },
        { 64, "cherry",    place::hybrid, place::hybrid, 6433, 21790, 5039,  full },
        { 64, "cherry",    place::gpu,    place::hybrid, 6433, 21790, 5039,  full },
        { 64, "kiwi",      place::cpu,    place::cpu,    0,    15067, 0,     full },
        { 64, "kiwi",      place::hybrid, place::hybrid, 7056, 13425, 3880,  full },
        { 64, "kiwi",      place::gpu,    place::gpu,    0,    6369,  10936, full },
        { 64, "durian",    place::cpu,    place::cpu,    0,    21016, 0,     full },
        { 64, "durian",    place::hybrid, place::hybrid, 7600, 19382, 3872,  full },
        { 64, "durian",    place::gpu,    place::hybrid, 7600, 19382, 3872,  full },
        { 64, "ternberry", place::cpu,    place::cpu,    0,    16874, 0,     full },
        { 64, "ternberry", place::hybrid, place::hybrid, 7612, 15252, 3860,  full },
        { 64, "ternberry", place::gpu,    place::hybrid, 7612, 15252, 3860,  full },
        { 16, "mango",     place::cpu,    place::cpu,    0,    27410, 0,     slow },
        { 16, "mango",     place::hybrid, place::hybrid, 1492, 25646, 4002,  slow },
        { 16, "mango",     place::gpu,    place::hybrid, 1492, 25646, 4002,  slow },
        { 16, "cherry",    place::cpu,    place::cpu,    0,    24591, 0,     slow },
        { 16, "cherry",    place::hybrid, place::hybrid, 0,    22318, 5039,  slow },
        { 16, "cherry",    place::gpu,    place::hybrid, 0,    22318, 5039,  slow },
        { 16, "kiwi",      place::cpu,    place::cpu,    0,    15067, 0,     full },
        { 16, "kiwi",      place::hybrid, place::hybrid, 1614, 13425, 3880,  full },
        { 16, "kiwi",      place::gpu,    place::hybrid, 1614, 13425, 3880,  full },
        { 16, "durian",    place::cpu,    place::cpu,    0,    21016, 0,     slow },
        { 16, "durian",    place::hybrid, place::hybrid, 1622, 19382, 3872,  slow },
        { 16, "durian",    place::gpu,    place::hybrid, 1622, 19382, 3872,  slow },
        { 16, "ternberry", place::cpu,    place::cpu,    0,    16874, 0,     slow },
        { 16, "ternberry", place::hybrid, place::hybrid, 1634, 15252, 3860,  full },
        { 16, "ternberry", place::gpu,    place::hybrid, 1634, 15252, 3860,  full },
    };
    for (const auto & t : before) {
        const pc_facts pc = pc_with(t.ram_gb, { t.ram_gb == 64 ? card(12, 11200) : card(6) });
        const setup s = put(pc, t.id, t.asked, "exact");
        CHECK(s.context == DEFAULT_CONTEXT && s.where == t.where && s.card_cache_mib == t.cache && s.ans == t.ans);
        CHECK(mib(s.ram_for_full_speed) == t.ram && mib(s.card_for_full_speed) == t.card);
        CHECK(!has(s.reason, "chat"));
        for (int context : { 0, 8192 }) {
            CHECK(same_setup(s, put(pc, t.id, t.asked, "exact", 1, context)));
            const level_need a = full_speed_need(pc, row(t.id), prof("exact"), t.asked, 1, true);
            const level_need b = full_speed_need(pc, row(t.id), prof("exact"), t.asked, 1, true, context);
            CHECK(a.ram == b.ram && a.card == b.card);
        }
    }
    // two sentences of that version, word for word
    CHECK_EQ_STR(put(pc_with(64, { card(12, 11200) }), "mango", place::gpu, "exact").reason,
                 "Mango needs a graphics card with 24 GB to fit completely. This card has 12 GB, so card and RAM work together. "
                 "The graphics card holds the most used 39% of the experts and RAM holds the rest.");
    CHECK_EQ_STR(put(pc_with(16, { card(6) }), "mango", place::hybrid, "exact").reason,
                 "Mango runs fully with 32 GB of RAM. This PC has 16 GB, so part is read from the drive. "
                 "The graphics card holds the most used 8% of the experts.");
}

static void test_chat_length() {
    const pc_facts pc   = pc_with(64, { card(12, 11200) });
    const int      more = context_mib(65536) - context_mib(8192);
    CHECK(more == 1694); // 7 x 242, the measured 1691 MiB on the card

    for (const auto & m : models()) {
        const char * id = m.id.c_str();
        for (int chats : { 1, 2 }) {
            const std::string takes = chats == 1 ? "A chat length of 64k takes 1.9 GB of " : "2 chats of 64k each take 3.8 GB of ";

            // on the card: the cache makes room for it, by exactly that much. two chats take twice as much
            const setup usual = put(pc, id, place::hybrid, "exact", chats);
            const setup lng   = put(pc, id, place::hybrid, "exact", chats, 65536);
            const int64_t left = 11200 - (mib(lng.card_for_full_speed) - SCREEN) - CACHE_SPARE;
            CHECK(lng.where == place::hybrid && !lng.changed_where && lng.ans == answer::full_speed && lng.context == 65536 && lng.chats == chats);
            CHECK(mib(lng.card_for_full_speed) == mib(usual.card_for_full_speed) + chats * more);
            CHECK(lng.card_cache_mib == left);
            CHECK(usual.card_cache_mib == std::min<int64_t>(m.experts_mib, left + chats * more));
            if (usual.card_cache_mib < m.experts_mib) {
                CHECK(lng.card_cache_mib == usual.card_cache_mib - chats * more);
            }
            CHECK(lng.from_card < usual.from_card && lng.ram_for_full_speed == usual.ram_for_full_speed); // RAM holds what it held
            CHECK(has(lng.reason, takes + "the card, so the cache of experts is smaller."));
            CHECK(lng.tested_kind == (usual.tested_kind && chats == 1)); // 64k was run with one chat, on card + RAM

            // where the processor computes it is RAM
            const setup cpu      = put(pc, id, place::cpu, "balanced", chats);
            const setup cpu_long = put(pc, id, place::cpu, "balanced", chats, 65536);
            CHECK(mib(cpu_long.ram_for_full_speed) == mib(cpu.ram_for_full_speed) + chats * more);
            CHECK(cpu_long.where == place::cpu && cpu_long.ans == answer::full_speed && cpu_long.card_for_full_speed == 0);
            CHECK(has(cpu_long.reason, takes + "RAM."));
            for (place w : { place::cpu, place::hybrid, place::gpu }) {
                const level_need a = full_speed_need(pc, m, prof("exact"), w, chats, true);
                const level_need b = full_speed_need(pc, m, prof("exact"), w, chats, true, 65536);
                CHECK(mib(b.ram) - mib(a.ram) == (w == place::cpu ? chats * more : 0));
                CHECK(mib(b.card) - mib(a.card) == (w == place::cpu ? 0 : chats * more));
            }
        }

        // a shorter chat leaves a little free
        const setup k4 = put(pc_with(64, { card(8) }), id, place::hybrid, "exact", 1, 4096);
        CHECK(k4.card_cache_mib == std::min(m.experts_mib, put(pc_with(64, { card(8) }), id, place::hybrid, "exact").card_cache_mib + 121));
        CHECK(has(k4.reason, " A chat length of 4k takes 0.1 GB of the card.") && !has(k4.reason, "smaller"));

        // a small card: no useful cache is left, or not even the part that every word needs has room. it still runs
        const pc_facts six = pc_with(64, { card(6) });
        const setup s = put(six, id, place::hybrid, "exact", 1, 65536);
        CHECK(s.ans == answer::full_speed && s.card_cache_mib == 0 && s.context == 65536);
        if (m.id == "cherry") {
            CHECK(s.where == place::cpu && s.changed_where);
            CHECK_EQ_STR(s.reason, "With a chat length of 64k, Cherry can use a graphics card from 8 GB. This card has 6 GB, so the "
                                   "processor does the work. Cherry runs fully with 32 GB of RAM. This PC has 64 GB. A chat length of 64k "
                                   "takes 1.9 GB of RAM.");
        } else {
            CHECK(put(six, id, place::hybrid, "exact").card_cache_mib > 0);
            CHECK(s.where == place::hybrid && !s.changed_where && s.cpu_share == 1 && !s.guess_experts_on_card);
            CHECK(has(s.reason, " A chat length of 64k takes 1.9 GB of the card, so there is no room for a cache of experts and the "
                                "processor does that part."));
        }

        // the longest chat never refuses either, only the drive does
        for (double ram : { 8, 16, 64 }) {
            for (place w : { place::cpu, place::hybrid, place::gpu }) {
                const setup l = put(pc_with(ram, { card(12) }), id, w, "exact", 1, MAX_CONTEXT);
                CHECK(l.where == place::cpu && l.ans != answer::cannot_run && l.context == MAX_CONTEXT);
                CHECK((l.ans == answer::very_slow) == (ram < 64)); // the chat alone takes 30.3 GB
                CHECK(has(l.reason, "A chat length of 1m takes 30.3 GB of RAM."));
                // the chat is never read from the drive: more of it than the PC's RAM is said plainly
                CHECK(has(l.reason, "That is more than this PC's memory, so it may not start. A smaller --context will.") == (ram < 64));
                CHECK(l.chat_over_ram == (ram < 64));
            }
        }
    }

    // all of Kiwi was on the card, with the longer chat a part has to stay in RAM
    CHECK(put(pc, "kiwi", place::gpu, "exact").where == place::gpu);
    const setup moved = put(pc, "kiwi", place::gpu, "exact", 1, 65536);
    CHECK(moved.where == place::hybrid && moved.changed_where && !moved.experts_on_card && moved.card_cache_mib == 5898);
    CHECK_EQ_STR(moved.reason, "With a chat length of 64k, Kiwi needs a graphics card with 16 GB to fit completely. This card has 12 GB, so "
                               "card and RAM work together. The graphics card holds the most used 84% of the experts and RAM holds the rest. "
                               "A chat length of 64k takes 1.9 GB of the card, so the cache of experts is smaller.");
    // a card that holds everything and the chat
    const setup all = put(pc_with(64, { card(24) }), "kiwi", place::gpu, "exact", 1, 65536);
    CHECK(all.where == place::gpu && !all.changed_where);
    CHECK_EQ_STR(all.reason, "Kiwi fits completely on the graphics card (24 GB). A chat length of 64k takes 1.9 GB of the card.");
    // two cards that hold it together
    const setup both = put(pc_with(64, { card(8, 0, "CUDA", 0), card(12, 0, "CUDA", 1) }), "durian", place::gpu, "exact", 1, 16384);
    CHECK(both.where == place::gpu && both.devices.size() == 2 && has(both.reason, " A chat length of 16k takes 0.5 GB of the cards."));
    // a length that is no whole k
    CHECK(has(put(pc, "kiwi", place::cpu, "exact", 1, 10000).reason, " A chat length of 10000 tokens takes 0.3 GB of RAM."));

    // RAM: 1.5 GiB more is what a 16 GB PC does not have for Kiwi. the sentence, and what to type, keep the length
    const pc_facts p16 = pc_with(16);
    CHECK(put(p16, "kiwi", place::cpu).ans == answer::full_speed);
    const setup k = put(p16, "kiwi", place::cpu, "balanced", 1, 65536);
    CHECK(k.ans == answer::slower && k.model_mapped && k.next.empty());
    CHECK_EQ_STR(k.reason, "Kiwi runs fully with 24 GB of RAM. This PC has 16 GB, so part is read from the drive. "
                           "A chat length of 64k takes 1.9 GB of RAM.");
    CHECK_EQ_STR(put(pc_with(24), "mango", place::cpu, "balanced", 1, 65536).next, "aidevgen --model kiwi --context 64k");
    const setup tiny = put(pc_with(8), "kiwi", place::cpu, "balanced", 1, 262144);
    CHECK(tiny.ans == answer::very_slow && has(tiny.reason, "too little even for the part that every word needs and the chat, so it is very slow here."));
    // old prompts are kept only in RAM that is left after the chat
    CHECK(put(pc_with(48), "kiwi", place::cpu).prompt_cache_mib == 8192);
    CHECK(put(pc_with(48), "kiwi", place::cpu, "balanced", 1, 524288).prompt_cache_mib < 8192);

    // the steps after a failed start keep the length
    for (place w : { place::gpu, place::hybrid, place::cpu }) {
        const auto steps = step_down(pc, row("mango"), prof("exact"), put(pc, "mango", w, "exact", 2, 65536));
        CHECK(!steps.empty() && steps.back().where == place::cpu);
        for (const auto & s : steps) {
            CHECK(s.context == 65536 && s.chats == 2 && has(s.reason, " 2 chats of 64k each take 3.8 GB of "));
            CHECK(!has(s.reason, "smaller")); // here the step made the cache smaller, not the chat
        }
    }

    // the only refusal stays the drive, and it says nothing about the chat
    pc_facts full = pc;
    full.downloads_known = true;
    full.drive_free      = 5 * GiB;
    const setup no = put(full, "mango", place::cpu, "exact", 1, 65536);
    CHECK(no.ans == answer::cannot_run && !has(no.reason, "chat"));
}

int main(int argc, char **) {
    test_usual_chat_length();
    test_chat_length();
    test_need_table();
    test_card_steps();
    test_ram_steps();
    test_known_sizes();
    test_ram_as_shown();
    test_drive();
    test_wrong_wont_fit();
    test_everywhere();
    test_several_cards();
    test_removable_drive();
    test_part_download();
    test_two_makers();
    test_tested_kind();
    test_small_card_sentence();
    if (argc > 1) {
        print_examples();
    }
    return test_summary("test-aidev-plan-place");
}
