// v1.2.4 tests: where the parts go and the four answers (common/aidev-plan-place.cpp)
// v1.2.5: chat memory by precision, what a short card gives up, the longest chat. the numbers of v1.2.4 that changed
// with the new chat memory: a 16 bit chat of 8192 tokens takes 37 MiB less on a card and 42 less in RAM, a 4 bit one
// 142 and 166 less
// v1.2.6: a chat that goes on past its memory, and the conditions of a second place
// v1.2.7: cards of the other libraries, and cards that share the RAM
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
static const int64_t NO_GUESS    = 580;
static const int64_t BATCH_512   = 139;
static const int64_t BATCH_256   = 192;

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
static setup put(const pc_facts & pc, const char * id, place w, const char * profile = "balanced", int chats = 1, int context = DEFAULT_CONTEXT,
                 int chat_bits = 0) {
    return place_parts(pc, row(id), prof(profile), w, chats, context, chat_bits);
}
static bool gave(const setup & s, const char * code) {
    return std::find(s.gave_up.begin(), s.gave_up.end(), code) != s.gave_up.end();
}
static std::string all_codes(const setup & s) {
    std::string r;
    for (const auto & c : s.gave_up) {
        r += (r.empty() ? "" : " ") + c;
    }
    return r;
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

        // step 3: the smallest useful cache: no guessing, the smallest reading batch, 600 MiB or one word of 8 experts and
        // one more per layer. v1.2.4 stopped at 2 words, with guessing (test_ladder has the steps between)
        const int64_t smallest = std::max<int64_t>(600, (m.experts_mib * 9 + 255) / 256);
        const int64_t enough   = first - NO_GUESS - BATCH_256 + CACHE_SPARE + smallest;
        const setup no_cache = at(enough - 1, place::hybrid);
        const setup cache    = at(enough, place::hybrid);
        CHECK(no_cache.where == place::hybrid && no_cache.card_cache_mib == 0);
        CHECK(cache.card_cache_mib == smallest && cache.guess_experts_on_card && cache.cpu_share == 0 && cache.from_card > 0);
        // a chat memory of 4 bit leaves room where 16 bit does not, more chats need more room
        CHECK(place_parts(pc_with(64, { card(48, enough - 1) }), m, prof("balanced"), place::hybrid, 1).card_cache_mib > 0);
        CHECK(place_parts(pc_with(64, { card(48, enough + 700) }), m, p, place::hybrid, 4).card_cache_mib == 0);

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
        { 6,  "mango cherry kiwi durian ternberry", "",                                   "" }, // cherry: since v1.2.5, without guessing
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
        { 24, drive_kind::ssd,       "cherry kiwi ternberry durian" }, // cherry: 51 MiB to spare since v1.2.5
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

    // the cache sizes that the 6 GB and 8 GB stand-ins ran with came from "free - 3600". 142 more with 4 bit chat memory
    CHECK(put(pc_with(64, { card(8, 7168) }), "durian", place::hybrid).card_cache_mib == 3568 + 142);
    CHECK(put(pc_with(64, { card(6, 5244) }), "durian", place::hybrid).card_cache_mib == 1644 + 142);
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
    // both with a known free part. a cache without guesses on the NVIDIA card does not hide the large card, as in v1.2.4,
    // where the small card had no cache: 15462 - 2993 - 650 for Durian, all experts of Kiwi
    const pc_facts known = pc_with(64, { card(4, 3900), card(16, 0, "Vulkan") });
    CHECK(put(pc_with(64, { card(4, 3900) }), "durian", place::hybrid, "exact").card_cache_mib == 1056);
    const setup d = put(known, "durian", place::hybrid, "exact");
    CHECK(d.backend == "Vulkan" && d.card_cache_mib == 11819 && d.guess_cap == -1 && d.read_batch == 1024 && d.gave_up.empty());
    const setup k = put(known, "kiwi", place::hybrid, "exact");
    CHECK(k.backend == "Vulkan" && k.card_cache_mib == 7056 && k.guess_cap == -1);
    // with room for one guess the NVIDIA card stays
    const setup one = put(pc_with(64, { card(6, 4600), card(16, 0, "Vulkan") }), "durian", place::hybrid, "exact");
    CHECK(one.backend == "CUDA" && one.guess_cap == 1);
    // v1.2.4 let it stay from a cache of two words on: 469 MiB with Kiwi, beside 2958 and the 650 that stay free
    CHECK(put(pc_with(64, { card(6, 4077), card(16, 0, "Vulkan") }), "kiwi", place::hybrid, "exact").backend == "CUDA");
    CHECK(put(pc_with(64, { card(6, 4076), card(16, 0, "Vulkan") }), "kiwi", place::hybrid, "exact").backend == "Vulkan");
    // two short cards: the one that gives up less, and with the same steps the larger cache
    const auto two_short = [](int nvidia, int amd) { return put(pc_with(64, { card(6, nvidia), card(6, amd, "Vulkan") }), "kiwi", place::hybrid, "exact"); };
    CHECK(two_short(3900, 4600).backend == "Vulkan" && two_short(3900, 4600).card_cache_mib == 1097); // no guesses against a smaller batch too
    CHECK(two_short(4050, 4600).backend == "Vulkan");                                                // both without guesses: 1059 and 1097
    CHECK(two_short(4050, 4540).backend == "CUDA" && two_short(4050, 4540).card_cache_mib == 1059);  // 1059 and 1037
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

    // v1.2.5: nothing was typed for the precision. what the card gave up is in the codes, and only that
    CHECK(!s.chat_bits_typed && s.chat_bits == (s.backend == "Vulkan" ? 16 : p.chat_bits));
    CHECK(s.grow_chat_memory == !s.chat_over_ram && !s.low_page_file);
    // few saved states where RAM is short: the file is mapped, or a long chat has no room for all 32 of them
    const int      few  = p.name == "exact" ? 1 : 2;
    const uint64_t rest = s.where != place::cpu && context > DEFAULT_CONTEXT ? (uint64_t) chats * (32 - few) * 70 * MiB : 0;
    CHECK(s.saved_states == (s.model_mapped || pc.ram_total < s.ram_for_full_speed + rest ? few : 0));
    CHECK(s.fits_at_4_bit == has(s.reason, "With 4 bit chat memory it would fit.") && (!s.fits_at_4_bit || s.chat_bits != 4));
    CHECK(s.guess_cap >= -1 && s.guess_cap <= 3 && (s.card_cache_mib > 0 || (s.guess_cap == -1 && s.read_batch == 1024)));
    CHECK((s.read_batch == 512) == gave(s, "batch_512") && (s.read_batch == 256) == gave(s, "batch_256"));
    CHECK((s.guess_cap == 1) == gave(s, "one_guess") && (s.guess_cap == 0 && chats < 5) == gave(s, "no_guesses"));
    CHECK(gave(s, "less_on_card") == (!pc.cards.empty() && (s.where != asked || (s.where == place::hybrid && s.card_cache_mib == 0))));
    CHECK(s.card_cache_mib == 0 || s.card_cache_mib >= (s.guess_cap == 0 ? 600 : std::min(1000, m.experts_mib)));
    // the longest chat is one of 8k ... 1m, and not shorter than a chat that has its place already
    CHECK(s.longest_chat == 0 || (s.longest_chat >= DEFAULT_CONTEXT && s.longest_chat <= MAX_CONTEXT && (s.longest_chat & (s.longest_chat - 1)) == 0));
    const bool none = s.longest_chat == 0 && s.ans == answer::very_slow && context <= DEFAULT_CONTEXT; // not even 8k
    // (a 2k chat may work where 8k does not: then there is no such length)
    CHECK(none || context < DEFAULT_CONTEXT || (s.chat_over_ram ? s.longest_chat < context : s.longest_chat >= context));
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
                        for (place w : { place::cpu, place::hybrid, place::gpu }) {
                            check_setup(pc, m, prof("exact"), w, 1, place_parts(pc, m, prof("exact"), w, 1, context), context);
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

    // half of a small cache: too little for guessing (v1.2.4: no cache at all). half of the smallest one is no cache
    const pc_facts six = pc_with(64, { card(6) });
    const auto small = step_down(six, row("durian"), prof("exact"), put(six, "durian", place::hybrid, "exact"));
    CHECK(small.size() == 2 && small[0].where == place::hybrid && small[0].card_cache_mib == 829 && small[1].where == place::cpu);
    CHECK(small.size() == 2 && small[0].guess_cap == 0 && small[0].read_batch == 256);
    const pc_facts tight = pc_with(64, { card(4, 3600) });
    const auto last = step_down(tight, row("durian"), prof("exact"), put(tight, "durian", place::hybrid, "exact"));
    CHECK(last.size() == 2 && last[0].where == place::hybrid && last[0].card_cache_mib == 0 && last[1].where == place::cpu);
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
    // a NVIDIA card with room for a cache and guesses stays, also beside a larger card of another maker (more in test_two_makers)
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
    CHECK(has(busy.reason, "Mango can use a graphics card from 3.0 GB of free card memory. This card has 2.4 GB free, so the processor does the work."));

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
           a.reason == b.reason && a.next == b.next && a.to_download == b.to_download &&
           a.chat_bits == b.chat_bits && a.chat_bits_typed == b.chat_bits_typed && a.read_batch == b.read_batch && a.guess_cap == b.guess_cap &&
           a.grow_chat_memory == b.grow_chat_memory && a.saved_states == b.saved_states && a.fits_at_4_bit == b.fits_at_4_bit &&
           a.longest_chat == b.longest_chat && a.gave_up == b.gave_up && a.chat_over_ram == b.chat_over_ram;
}

// the usual chat length gives what the plan gave before the option existed. the numbers were written down from that
// version (commit 1dcb7c89), profile exact, one chat. v1.2.5: 42 MiB less in RAM where the processor computes, 37 less on
// the card, so the cache is 37 larger; Cherry on the 6 GB card had no cache and gets one without guessing
static void test_usual_chat_length() {
    struct line { int ram_gb; const char * id; place asked, where; int cache; int64_t ram, card; answer ans; };
    const answer full = answer::full_speed, slow = answer::slower;
    const std::vector<line> before = {
        { 64, "mango",     place::cpu,    place::cpu,    0,    27368, 0,     full },
        { 64, "mango",     place::hybrid, place::hybrid, 7507, 25646, 3965,  full },
        { 64, "mango",     place::gpu,    place::hybrid, 7507, 25646, 3965,  full },
        { 64, "cherry",    place::cpu,    place::cpu,    0,    24549, 0,     full },
        { 64, "cherry",    place::hybrid, place::hybrid, 6470, 21790, 5002,  full },
        { 64, "cherry",    place::gpu,    place::hybrid, 6470, 21790, 5002,  full },
        { 64, "kiwi",      place::cpu,    place::cpu,    0,    15025, 0,     full },
        { 64, "kiwi",      place::hybrid, place::hybrid, 7056, 13425, 3843,  full },
        { 64, "kiwi",      place::gpu,    place::gpu,    0,    6369,  10899, full },
        { 64, "durian",    place::cpu,    place::cpu,    0,    20974, 0,     full },
        { 64, "durian",    place::hybrid, place::hybrid, 7637, 19382, 3835,  full },
        { 64, "durian",    place::gpu,    place::hybrid, 7637, 19382, 3835,  full },
        { 64, "ternberry", place::cpu,    place::cpu,    0,    16832, 0,     full },
        { 64, "ternberry", place::hybrid, place::hybrid, 7649, 15252, 3823,  full },
        { 64, "ternberry", place::gpu,    place::hybrid, 7649, 15252, 3823,  full },
        { 16, "mango",     place::cpu,    place::cpu,    0,    27368, 0,     slow },
        { 16, "mango",     place::hybrid, place::hybrid, 1529, 25646, 3965,  slow },
        { 16, "mango",     place::gpu,    place::hybrid, 1529, 25646, 3965,  slow },
        { 16, "cherry",    place::cpu,    place::cpu,    0,    24549, 0,     slow },
        { 16, "cherry",    place::hybrid, place::hybrid, 1072, 21790, 4422,  slow },
        { 16, "cherry",    place::gpu,    place::hybrid, 1072, 21790, 4422,  slow },
        { 16, "kiwi",      place::cpu,    place::cpu,    0,    15025, 0,     full },
        { 16, "kiwi",      place::hybrid, place::hybrid, 1651, 13425, 3843,  full },
        { 16, "kiwi",      place::gpu,    place::hybrid, 1651, 13425, 3843,  full },
        { 16, "durian",    place::cpu,    place::cpu,    0,    20974, 0,     slow },
        { 16, "durian",    place::hybrid, place::hybrid, 1659, 19382, 3835,  slow },
        { 16, "durian",    place::gpu,    place::hybrid, 1659, 19382, 3835,  slow },
        { 16, "ternberry", place::cpu,    place::cpu,    0,    16832, 0,     slow },
        { 16, "ternberry", place::hybrid, place::hybrid, 1671, 15252, 3823,  full },
        { 16, "ternberry", place::gpu,    place::hybrid, 1671, 15252, 3823,  full },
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
    CHECK(context_mib(65536) - context_mib(8192) == 1694); // what v1.2.4 counted: 7 x 242
    const int more     = 7 * 205;                          // exact keeps 16 bit. on the card
    const int more_ram = 7 * 76;                           // balanced has 4 bit. in RAM
    const int states   = 70 + 983;                         // RAM of a long chat's saved states where the card computes: one of
                                                           // them with exact, and 15 MiB for every 1,000 of the 65536 tokens

    for (const auto & m : models()) {
        const char * id = m.id.c_str();
        for (int chats : { 1, 2 }) {
            const std::string takes     = chats == 1 ? "A chat length of 64k takes 1.6 GB of " : "2 chats of 64k each take 3.2 GB of ";
            const std::string takes_ram = chats == 1 ? "A chat length of 64k takes 0.6 GB of " : "2 chats of 64k each take 1.2 GB of ";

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
            CHECK(lng.from_card < usual.from_card);
            CHECK(mib(lng.ram_for_full_speed) == mib(usual.ram_for_full_speed) + chats * states); // RAM holds what it held, and the states
            CHECK(has(lng.reason, takes + "the card, so the cache of experts is smaller."));
            CHECK(lng.tested_kind == (usual.tested_kind && chats == 1)); // 64k was run with one chat, on card + RAM

            // where the processor computes it is RAM
            const setup cpu      = put(pc, id, place::cpu, "balanced", chats);
            const setup cpu_long = put(pc, id, place::cpu, "balanced", chats, 65536);
            CHECK(mib(cpu_long.ram_for_full_speed) == mib(cpu.ram_for_full_speed) + chats * more_ram);
            CHECK(cpu_long.where == place::cpu && cpu_long.ans == answer::full_speed && cpu_long.card_for_full_speed == 0);
            CHECK(has(cpu_long.reason, takes_ram + "RAM."));
            for (place w : { place::cpu, place::hybrid, place::gpu }) {
                const level_need a = full_speed_need(pc, m, prof("exact"), w, chats, true);
                const level_need b = full_speed_need(pc, m, prof("exact"), w, chats, true, 65536);
                CHECK(mib(b.ram) - mib(a.ram) == chats * (w == place::cpu ? 7 * 200 : states));
                CHECK(mib(b.card) - mib(a.card) == (w == place::cpu ? 0 : chats * more));
            }
        }

        // a shorter chat leaves a little free
        const setup k4 = put(pc_with(64, { card(8) }), id, place::hybrid, "exact", 1, 4096);
        CHECK(k4.card_cache_mib == std::min(m.experts_mib, put(pc_with(64, { card(8) }), id, place::hybrid, "exact").card_cache_mib + 102));
        CHECK(has(k4.reason, " A chat length of 4k takes 0.1 GB of the card.") && !has(k4.reason, "smaller"));

        // a small card: guessing goes, then the reading batch, then most of the cache, or not even the part that every word
        // needs has room. it still runs
        const pc_facts six = pc_with(64, { card(6) });
        const setup s = put(six, id, place::hybrid, "exact", 1, 65536);
        CHECK(s.ans == answer::full_speed && s.context == 65536);
        if (m.id == "cherry") {
            CHECK(s.where == place::cpu && s.changed_where && s.card_cache_mib == 0);
            CHECK_EQ_STR(s.reason, "With a chat length of 64k, Cherry can use a graphics card from 8 GB. This card has 6 GB, so the "
                                   "processor does the work. Cherry runs fully with 32 GB of RAM. This PC has 64 GB. A chat length of 64k "
                                   "takes 1.6 GB of RAM. With 4 bit chat memory it would fit.");
        } else {
            CHECK(put(six, id, place::hybrid, "exact").card_cache_mib > s.card_cache_mib);
            CHECK(s.where == place::hybrid && !s.changed_where && s.cpu_share == 0 && s.guess_cap == 0 && s.read_batch == 256);
            CHECK(s.card_cache_mib >= 600 && s.card_cache_mib < 1010); // v1.2.4: no cache here
            CHECK(has(s.reason, " A chat length of 64k takes 1.6 GB of the card, so the cache of experts is smaller."));
            // 1 GiB less: no cache is left
            const setup n = put(pc_with(64, { card(6, 4500) }), id, place::hybrid, "exact", 1, 65536);
            CHECK(n.where == place::hybrid && !n.changed_where && n.card_cache_mib == 0 && n.cpu_share == 1 && !n.guess_experts_on_card);
            CHECK(has(n.reason, " A chat length of 64k takes 1.6 GB of the card, so there is no room for a cache of experts and the "
                                "processor does that part."));
        }

        // the longest chat never refuses either, only the drive does
        for (double ram : { 8, 16, 64 }) {
            for (place w : { place::cpu, place::hybrid, place::gpu }) {
                const setup l = put(pc_with(ram, { card(12) }), id, w, "exact", 1, MAX_CONTEXT);
                CHECK(l.where == place::cpu && l.ans != answer::cannot_run && l.context == MAX_CONTEXT);
                CHECK((l.ans == answer::very_slow) == (ram < 64)); // the chat alone takes 25 GB
                CHECK(has(l.reason, "A chat length of 1m takes 25.0 GB of RAM."));
                // the chat is never read from the drive: more of it than the PC's RAM is said plainly
                CHECK(has(l.reason, "That is more than this PC's memory, so it may not start. A smaller --context will.") == (ram < 64));
                CHECK(l.chat_over_ram == (ram < 64) && l.grow_chat_memory == (ram >= 64));
                // v1.2.5: and what would fit beside the part that every word needs. 8 GB hold that part of Cherry only without a
                // chat. at 4 bit the chat takes 9.5 GB, but then the experts have no room
                CHECK(has(l.reason, "Up to 32k fits in the memory of this PC.") == (ram == 8 && m.id != "cherry"));
                CHECK(has(l.reason, "Up to 256k fits in the memory of this PC.") == (ram == 16));
                CHECK(!has(l.reason, "With 4 bit") && !l.fits_at_4_bit);
            }
        }
    }

    // all of Kiwi was on the card, with the longer chat a part has to stay in RAM
    CHECK(put(pc, "kiwi", place::gpu, "exact").where == place::gpu);
    const setup moved = put(pc, "kiwi", place::gpu, "exact", 1, 65536);
    CHECK(moved.where == place::hybrid && moved.changed_where && !moved.experts_on_card && moved.card_cache_mib == 6194);
    CHECK_EQ_STR(moved.reason, "With a chat length of 64k, Kiwi needs a graphics card with 16 GB to fit completely. This card has 12 GB, so "
                               "card and RAM work together. The graphics card holds the most used 88% of the experts and RAM holds the rest. "
                               "A chat length of 64k takes 1.6 GB of the card, so the cache of experts is smaller.");
    // a card that holds everything and the chat
    const setup all = put(pc_with(64, { card(24) }), "kiwi", place::gpu, "exact", 1, 65536);
    CHECK(all.where == place::gpu && !all.changed_where);
    CHECK_EQ_STR(all.reason, "Kiwi fits completely on the graphics card (24 GB). A chat length of 64k takes 1.6 GB of the card.");
    // two cards that hold it together
    const setup both = put(pc_with(64, { card(8, 0, "CUDA", 0), card(12, 0, "CUDA", 1) }), "durian", place::gpu, "exact", 1, 16384);
    CHECK(both.where == place::gpu && both.devices.size() == 2 && has(both.reason, " A chat length of 16k takes 0.4 GB of the cards."));
    // a length that is no whole k
    CHECK(has(put(pc, "kiwi", place::cpu, "exact", 1, 10000).reason, " A chat length of 10000 tokens takes 0.2 GB of RAM."));

    // RAM: 1.4 GiB more is what a 16 GB PC does not have for Kiwi. the sentence, and what to type, keep the length. with
    // the 4 bit of balanced it is 0.5 GiB, and that fits
    const pc_facts p16 = pc_with(16);
    CHECK(put(p16, "kiwi", place::cpu).ans == answer::full_speed);
    CHECK(put(p16, "kiwi", place::cpu, "balanced", 1, 65536).ans == answer::full_speed);
    const setup k = put(p16, "kiwi", place::cpu, "balanced", 1, 65536, 16);
    CHECK(k.ans == answer::slower && k.model_mapped && k.next.empty());
    CHECK_EQ_STR(k.reason, "Kiwi runs fully with 24 GB of RAM. This PC has 16 GB, so part is read from the drive. "
                           "A chat length of 64k takes 1.6 GB of RAM. With 4 bit chat memory it would fit.");
    CHECK_EQ_STR(put(pc_with(24), "mango", place::cpu, "balanced", 1, 65536).next, "aidevgen --model kiwi --context 64k");
    const setup tiny = put(pc_with(8), "kiwi", place::cpu, "balanced", 1, 262144);
    CHECK(tiny.ans == answer::very_slow && has(tiny.reason, "too little even for the part that every word needs and the chat, so it is very slow here."));
    // old prompts are kept only in RAM that is left after the chat
    CHECK(put(pc_with(48), "kiwi", place::cpu).prompt_cache_mib == 8192);
    CHECK(put(pc_with(48), "kiwi", place::cpu, "balanced", 1, 524288, 16).prompt_cache_mib < 8192);

    // the steps after a failed start keep the length
    for (place w : { place::gpu, place::hybrid, place::cpu }) {
        const auto steps = step_down(pc, row("mango"), prof("exact"), put(pc, "mango", w, "exact", 2, 65536));
        CHECK(!steps.empty() && steps.back().where == place::cpu);
        for (const auto & s : steps) {
            CHECK(s.context == 65536 && s.chats == 2 && s.chat_bits == 16);
            CHECK(has(s.reason, s.where == place::cpu ? " 2 chats of 64k each take 3.1 GB of " : " 2 chats of 64k each take 3.2 GB of "));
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

//
// v1.2.5: long chats with little memory
//

static const std::vector<int> LENGTHS = { 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576 };

// the reference arithmetic of the measurement notes (card_need and ram_need with the smaller index), written down
// here a second time on purpose: the plan has to come out at the same numbers
static int64_t ref_chat(int context, int bits, bool on_card) {
    const int64_t per_8k = on_card ? (bits == 16 ? 205 : bits == 8 ? 140 : 100) : (bits == 16 ? 200 : bits == 8 ? 119 : 76);
    return per_8k * context / 8192 - 242;
}
static int64_t ref_card(const model_row & m, int64_t experts, int context, int bits, bool guessing) {
    return m.every_word_mib + m.guess_experts_mib + 1108 + experts + ref_chat(context, bits, true) - (guessing ? 0 : 580);
}
static int64_t ref_ram(const model_row & m, int context, int bits) {
    return m.every_word_mib + m.guess_experts_mib + m.word_table_mib + 1792 + m.experts_mib + ref_chat(context, bits, false);
}

static void test_chat_memory() {
    struct line { int bits, card, ram; };
    for (const line & t : { line{ 16, 205, 200 }, line{ 8, 140, 119 }, line{ 4, 100, 76 } }) {
        CHECK(chat_memory_mib(8192, t.bits, true) == t.card && chat_memory_mib(8192, t.bits, false) == t.ram);
        for (int c : LENGTHS) {
            CHECK(chat_memory_mib(c, t.bits, true) == c / 8192 * t.card && chat_memory_mib(c, t.bits, false) == c / 8192 * t.ram);
        }
    }
    CHECK(chat_memory_mib(4096, 4, true) == 50 && chat_memory_mib(2048, 16, false) == 50);
    CHECK(context_mib(8192) == 242 && context_mib(1048576) == 30976); // what v1.2.4 counted stays as it was
    CHECK_EQ_STR(chat_gb_text(65536, 1, 16, true), "1.6 GB");
    CHECK_EQ_STR(chat_gb_text(1048576, 1, 4, false), "9.5 GB");
    CHECK_EQ_STR(chat_gb_text(65536, 2, 4, false), "1.2 GB");
    CHECK_EQ_STR(context_gb_text(65536), "1.9 GB");

    CHECK(chat_bits_of(prof("exact"), 0) == 16 && chat_bits_of(prof("exact"), 4) == 4);
    for (const auto & p : profiles()) {
        CHECK(chat_bits_of(p, 0) == (p.name == "exact" ? 16 : 4));
        CHECK(chat_bits_of(p, 8) == 8 && chat_bits_of(p, 5) == p.chat_bits); // no such precision: as if nothing was typed
    }
}

static void test_chat_bits() {
    const pc_facts pc = pc_with(64, { card(12) });
    for (place w : { place::cpu, place::hybrid, place::gpu }) {
        // exact with nothing typed keeps 16 bit, whatever the length and however small the card
        for (int c : LENGTHS) {
            for (double gb : { 4, 6, 12 }) {
                const setup s = put(pc_with(64, { card(gb) }), "kiwi", w, "exact", 1, c);
                CHECK(s.chat_bits == 16 && !s.chat_bits_typed);
            }
        }
        CHECK(put(pc, "kiwi", w, "exact_fast").chat_bits == 4 && put(pc, "kiwi", w, "balanced").chat_bits == 4);
        for (int bits : { 4, 8, 16 }) {
            for (const char * profile : { "exact", "balanced" }) {
                const setup s = put(pc, "kiwi", w, profile, 1, 65536, bits);
                CHECK(s.chat_bits == bits && s.chat_bits_typed);
                for (const auto & n : step_down(pc, row("kiwi"), prof(profile), s)) {
                    CHECK(n.chat_bits == bits && n.chat_bits_typed);
                }
            }
            const int64_t chat = mib(full_speed_need(pc, row("kiwi"), prof("exact"), w, 1, true, 65536, bits).card);
            CHECK(w == place::cpu || chat == mib(put(pc_with(64, { card(24) }), "kiwi", w, "exact", 1, 65536, bits).card_for_full_speed));
        }
    }

    // a card that is not NVIDIA keeps 16 bit until a value is typed. where the processor takes over, the profile counts again
    const pc_facts amd = pc_with(64, { card(16, 0, "Vulkan") });
    for (place w : { place::hybrid, place::gpu }) {
        const setup s = put(amd, "kiwi", w, "balanced", 1, 65536);
        CHECK(s.backend == "Vulkan" && s.where == w && s.chat_bits == 16 && !s.chat_bits_typed && !s.fits_at_4_bit);
        const setup four = put(amd, "kiwi", w, "balanced", 1, 65536, 4);
        CHECK(four.backend == "Vulkan" && four.chat_bits == 4 && four.chat_bits_typed);
        CHECK(mib(s.card_for_full_speed) - mib(four.card_for_full_speed) == 8 * (205 - 100));
        const auto steps = step_down(amd, row("kiwi"), prof("balanced"), s);
        CHECK(!steps.empty() && steps.back().where == place::cpu && steps.back().chat_bits == 4 && !steps.back().chat_bits_typed);
    }
    CHECK(put(pc_with(64, { card(2, 0, "Vulkan") }), "kiwi", place::hybrid).chat_bits == 4); // the processor does the work

    // what to type for a faster choice keeps a precision that was typed
    CHECK_EQ_STR(put(pc_with(24), "mango", place::cpu, "balanced", 1, 65536, 8).next, "aidevgen --model kiwi --context 64k --chat-bits 8");
    CHECK_EQ_STR(put(pc_with(24), "mango", place::cpu, "balanced", 1, 8192, 16).next, "aidevgen --model kiwi --chat-bits 16");
}

// what a short card gives up, in this order (the same rows as CARD_STEPS in aidev-plan-place.cpp: change them together)
struct rung {
    int     guesses, min_cache, batch;
    int64_t saves;
};
static const std::vector<rung> RUNGS = {
    { 3, 1000, 1024, 0 },
    { 2, 1000, 1024, 0 },
    { 1, 1000, 1024, 0 },
    { 0, 1000, 1024, NO_GUESS },
    { 0, 1000, 512,  NO_GUESS + BATCH_512 },
    { 0, 1000, 256,  NO_GUESS + BATCH_256 },
    { 0, 600,  256,  NO_GUESS + BATCH_256 },
};

// every step, 1 MiB above and below: five models, three precisions, short and long chats
static void test_ladder() {
    for (const auto & m : models()) {
        for (const char * profile : { "exact", "balanced" }) {
            const profile_row & p = prof(profile);
            for (int bits : { 16, 8, 4 }) {
                for (int context : { 8192, 65536, 1048576 }) {
                    const int64_t first = ref_card(m, 0, context, bits, true);
                    std::vector<int64_t> from; // free card memory from which a rung works
                    for (const rung & r : RUNGS) {
                        const int64_t words = (m.experts_mib * std::min<int64_t>(256, (int64_t) (1 + r.guesses) * p.experts + 1) + 255) / 256;
                        from.push_back(first - r.saves + CACHE_SPARE + std::max<int64_t>(r.min_cache, words));
                    }
                    std::vector<int64_t> rooms = { first, first - 1 };
                    for (int64_t f : from) {
                        rooms.push_back(f);
                        rooms.push_back(f - 1);
                    }
                    for (int64_t room : rooms) {
                        const setup s = place_parts(pc_with(96, { card(48, room) }), m, p, place::hybrid, 1, context, bits);
                        CHECK(s.chat_bits == bits && s.context == context && s.ans == answer::full_speed);
                        size_t i = 0;
                        while (i < from.size() && room < from[i]) {
                            ++i;
                        }
                        if (i == from.size()) { // no cache: what every word needs, or the processor alone
                            CHECK(s.where == (room >= first ? place::hybrid : place::cpu));
                            CHECK(s.card_cache_mib == 0 && s.guess_cap == -1 && s.read_batch == 1024 && !s.guess_experts_on_card);
                            CHECK_EQ_STR(all_codes(s), "less_on_card");
                            continue;
                        }
                        const rung & r = RUNGS[i];
                        CHECK(s.where == place::hybrid && !s.changed_where && s.cpu_share == 0);
                        CHECK(s.read_batch == r.batch && s.guess_cap == (r.guesses == 3 ? -1 : r.guesses));
                        CHECK(s.card_cache_mib == room - (first - r.saves) - CACHE_SPARE);
                        CHECK(mib(s.card_for_full_speed) - SCREEN == first - r.saves);
                        CHECK(gave(s, "one_guess") == (r.guesses == 1) && gave(s, "no_guesses") == (r.guesses == 0));
                        CHECK(gave(s, "batch_512") == (r.batch == 512) && gave(s, "batch_256") == (r.batch == 256));
                        CHECK(gave(s, "smallest_cache") == (r.min_cache == 600) && !gave(s, "less_on_card"));
                    }
                }
            }
        }
    }
}

// the same for Durian with exact, with the numbers written out: 2913 MiB besides the cache
static void test_ladder_by_hand() {
    struct line { int room, cache, guess_cap, batch; const char * codes; };
    const std::vector<line> table = {
        { 5151, 1588, -1, 1024, "" },
        { 5150, 1587, 2,  1024, "" },
        { 4766, 1203, 2,  1024, "" },
        { 4765, 1202, 1,  1024, "one_guess" },
        { 4563, 1000, 1,  1024, "one_guess" },
        { 4562, 1579, 0,  1024, "no_guesses" },
        { 3983, 1000, 0,  1024, "no_guesses" },
        { 3982, 1138, 0,  512,  "no_guesses batch_512" },
        { 3844, 1000, 0,  512,  "no_guesses batch_512" },
        { 3843, 1052, 0,  256,  "no_guesses batch_256" },
        { 3791, 1000, 0,  256,  "no_guesses batch_256" },
        { 3790, 999,  0,  256,  "no_guesses batch_256 smallest_cache" },
        { 3391, 600,  0,  256,  "no_guesses batch_256 smallest_cache" },
        { 3390, 0,    -1, 1024, "less_on_card" },
    };
    for (const auto & t : table) {
        const setup s = put(pc_with(64, { card(12, t.room) }), "durian", place::hybrid, "exact");
        CHECK(s.where == place::hybrid && s.card_cache_mib == t.cache && s.guess_cap == t.guess_cap && s.read_batch == t.batch);
        CHECK_EQ_STR(all_codes(s), t.codes);
        CHECK(s.tested_kind); // every one of these was run on a stand-in
    }
    // the chat took the room, and that is said
    const setup lng = put(pc_with(64, { card(6) }), "durian", place::hybrid, "exact", 1, 65536);
    CHECK_EQ_STR(all_codes(lng), "smaller_cache no_guesses batch_256 smallest_cache");
    // the whole model was asked for: first that is given up, then the rest
    CHECK_EQ_STR(all_codes(put(pc_with(64, { card(6) }), "mango", place::gpu, "exact")), "less_on_card one_guess");
    CHECK_EQ_STR(all_codes(put(pc_with(64, { card(12) }), "kiwi", place::gpu, "exact")), "");
    CHECK_EQ_STR(all_codes(put(pc_with(64, { card(2) }), "kiwi", place::gpu, "exact")), "less_on_card");
    CHECK_EQ_STR(all_codes(put(pc_with(64), "kiwi", place::gpu, "exact")), ""); // no card is not a short card
}

// several chats: the words of all of them have to fit the cache, and a step never has more than 8
static void test_chats_share_the_ladder() {
    const pc_facts pc = pc_with(64, { card(24) });
    for (int chats = 1; chats <= 8; ++chats) {
        const setup s = put(pc, "durian", place::hybrid, "exact", chats);
        const int guesses = std::min(3, 8 / chats - 1);
        CHECK(s.where == place::hybrid && s.gave_up.empty() && s.read_batch == 1024);
        CHECK(s.guess_cap == (guesses == 0 ? 0 : -1)); // from 5 chats on there is no guess anyway, so nothing was given up
        const setup t = put(pc_with(64, { card(8) }), "durian", place::hybrid, "exact", chats);
        const int words = t.guess_cap == -1 ? 1 + guesses : 1 + t.guess_cap;
        CHECK(t.card_cache_mib == 0 || t.card_cache_mib >= chats * words * experts_per_word_mib(row("durian"), prof("exact")));
    }
}

// the longest chat per card, as the reference arithmetic gives it (smaller index)
static void test_reference_cards() {
    struct line { double gb; const char * id; int cache, guesses; const char * at16; const char * at8; const char * at4; };
    const std::vector<line> table = { // cache 0 = everything on the card
        { 6,  "durian",    1000, 1, "32k",  "32k",  "64k" },
        { 6,  "durian",    1000, 0, "32k",  "64k",  "64k" },
        { 8,  "durian",    1000, 1, "64k",  "128k", "128k" },
        { 8,  "durian",    1000, 0, "128k", "128k", "256k" },
        { 8,  "durian",    2000, 3, "64k",  "64k",  "128k" },
        { 12, "durian",    1000, 1, "256k", "256k", "512k" },
        { 12, "durian",    1000, 0, "256k", "256k", "512k" },
        { 12, "durian",    2000, 3, "128k", "256k", "256k" },
        { 12, "durian",    4000, 3, "128k", "128k", "256k" },
        { 12, "kiwi",      0,    3, "16k",  "32k",  "32k" },
        { 16, "durian",    1000, 1, "256k", "512k", "512k" },
        { 16, "durian",    1000, 0, "256k", "512k", "512k" },
        { 16, "durian",    2000, 3, "256k", "512k", "512k" },
        { 16, "durian",    4000, 3, "256k", "256k", "512k" },
        { 16, "kiwi",      0,    3, "128k", "256k", "256k" },
        { 16, "ternberry", 0,    3, "64k",  "128k", "128k" },
        { 24, "durian",    1000, 1, "512k", "1m",   "1m" },
        { 24, "durian",    1000, 0, "512k", "1m",   "1m" },
        { 24, "durian",    2000, 3, "512k", "1m",   "1m" },
        { 24, "durian",    4000, 3, "512k", "512k", "1m" },
        { 24, "kiwi",      0,    3, "256k", "512k", "1m" },
        { 24, "ternberry", 0,    3, "256k", "512k", "512k" },
    };
    for (const auto & t : table) {
        const pc_facts pc = pc_with(96, { card(t.gb) });
        const place    w  = t.cache == 0 ? place::gpu : place::hybrid;
        for (int bits : { 16, 8, 4 }) {
            int best = 0;
            for (int c : LENGTHS) {
                const setup s = put(pc, t.id, w, "balanced", 1, c, bits);
                const int   g = s.guess_cap == -1 ? 3 : s.guess_cap;
                if (w == place::gpu ? s.where == place::gpu : s.card_cache_mib >= t.cache && g >= t.guesses && s.read_batch == 1024) {
                    best = c;
                }
            }
            CHECK_EQ_STR(context_text(best), bits == 16 ? t.at16 : bits == 8 ? t.at8 : t.at4);
            if (w == place::gpu) {
                CHECK(put(pc, t.id, w, "balanced", 1, 8192, bits).longest_chat == best);
            }
        }
    }

    // cards from 2 to 24 GB, all models, lengths and precisions: what the plan counts is what the tool counts, and the place
    // follows from it
    for (double gb : { 2, 3, 4, 6, 8, 10, 12, 16, 20, 24 }) {
        const pc_facts pc   = pc_with(96, { card(gb) });
        const int64_t  room = (int64_t) (gb * 1024) - SCREEN;
        for (const auto & m : models()) {
            for (int bits : { 16, 8, 4 }) {
                for (int c : LENGTHS) {
                    const setup g = place_parts(pc, m, prof("balanced"), place::gpu, 1, c, bits);
                    CHECK((g.where == place::gpu) == (ref_card(m, m.experts_mib, c, bits, true) + FULL_SPARE <= room));
                    CHECK(g.where != place::gpu || mib(g.card_for_full_speed) - SCREEN == ref_card(m, m.experts_mib, c, bits, true));
                    const setup h = place_parts(pc, m, prof("balanced"), place::hybrid, 1, c, bits);
                    CHECK((h.where == place::hybrid) == (ref_card(m, 0, c, bits, true) <= room));
                    if (h.card_cache_mib > 0) {
                        const int64_t batch = h.read_batch == 1024 ? 0 : h.read_batch == 512 ? BATCH_512 : BATCH_256;
                        const int64_t need  = ref_card(m, h.card_cache_mib, c, bits, h.guess_cap != 0) - batch;
                        CHECK(mib(h.card_for_full_speed) - SCREEN + h.card_cache_mib == need && need + CACHE_SPARE <= room);
                        CHECK(need + CACHE_SPARE == room || h.card_cache_mib == m.experts_mib); // nothing is left unused
                    }
                }
            }
        }
    }
}

// the RAM of the processor alone, as the reference arithmetic gives it: GiB, without the system's share
static void test_reference_ram() {
    struct line { const char * id; int context; double at16, at8, at4; }; // 16 and 8 bit: ram_need() with trim = 1
    const std::vector<line> table = {
        { "kiwi",      8192,    10.67, 10.59, 10.55 }, { "kiwi",      65536,   12.04, 11.41, 11.07 },
        { "ternberry", 131072,  15.37, 14.11, 13.44 }, { "durian",    262144,  22.54, 20.01, 18.67 },
        { "cherry",    524288,  32.28, 27.22, 24.53 }, { "mango",     1048576, 47.53, 37.41, 32.04 },
    };
    const pc_facts pc = pc_with(96);
    for (const auto & t : table) {
        for (int bits : { 16, 8, 4 }) {
            const double gib = (mib(put(pc, t.id, place::cpu, "balanced", 1, t.context, bits).ram_for_full_speed) - WINDOWS) / 1024.0;
            CHECK(near(gib, bits == 16 ? t.at16 : bits == 8 ? t.at8 : t.at4, 0.05));
        }
    }
    for (const auto & m : models()) {
        for (int bits : { 16, 8, 4 }) {
            for (int c : LENGTHS) {
                pc_facts at = pc;
                at.ram_total = (uint64_t) (WINDOWS + ref_ram(m, c, bits)) * MiB;
                const setup s = place_parts(at, m, prof("balanced"), place::cpu, 1, c, bits);
                CHECK(mib(s.ram_for_full_speed) == WINDOWS + ref_ram(m, c, bits) && s.ans == answer::full_speed && !s.model_mapped);
                at.ram_total -= MiB;
                CHECK(place_parts(at, m, prof("balanced"), place::cpu, 1, c, bits).ans != answer::full_speed);
            }
        }
    }
}

// the count holds the END of a reply with a full chat. card memory read after replies on the test PC (4 bit; with the
// larger index, so today's engine takes less): nothing may be counted below it
static void test_end_of_a_reply() {
    struct line { const char * id; place w; int context, cache, measured; };
    const std::vector<line> table = {
        { "durian", place::hybrid, 65536,  1100, 4473 },  // 6 GB stand-in
        { "durian", place::hybrid, 131072, 3000, 7065 },  // 8 GB stand-in
        { "durian", place::hybrid, 135168, 4000, 8258 },  // 120,000 tokens in the chat
        { "kiwi",   place::gpu,    135168, 0,    11270 }, // 120,000 tokens in the chat
    };
    for (const auto & t : table) {
        const int64_t count = ref_card(row(t.id), t.w == place::gpu ? row(t.id).experts_mib : t.cache, t.context, 4, true);
        const int64_t room  = count + (t.w == place::gpu ? FULL_SPARE : CACHE_SPARE);
        const setup   s     = put(pc_with(64, { card(16, room) }), t.id, t.w, "balanced", 1, t.context);
        CHECK(s.where == t.w && s.card_cache_mib == t.cache && s.guess_cap == -1);
        CHECK(mib(s.card_for_full_speed) - SCREEN + s.card_cache_mib == count && count >= t.measured && count < t.measured + 320);
        // 1 MiB less on the card and the setup is another one: it is never started as it is
        const setup n = put(pc_with(64, { card(16, room - 1) }), t.id, t.w, "balanced", 1, t.context);
        CHECK(n.where != t.w || n.card_cache_mib == t.cache - 1);
    }
    // the case that Windows moved to RAM without a word: 131k at 16 bit with a 3000 MiB cache in 8,486 MiB of free card memory
    const setup s = put(pc_with(64, { card(12, 8486) }), "durian", place::hybrid, "balanced", 1, 131072, 16);
    CHECK(s.where == place::hybrid && s.card_cache_mib == 1848 && mib(s.card_for_full_speed) - SCREEN + 1848 + CACHE_SPARE == 8486);
}

// every expert is on the card, and the saved states of a long chat do not fit the RAM: that is no reason to be slow
static void test_long_chat_on_a_large_card() {
    // the smallest case of the sweep over made-up PCs: 8 GB leave 3996, the engine takes 2000 and a full chat 2036
    pc_facts pc = pc_with(8, { card(16) });
    const setup s = put(pc, "kiwi", place::gpu, "exact", 1, 131072);
    CHECK(s.where == place::gpu && s.experts_on_card && s.ans == answer::full_speed && s.chat_over_ram && s.longest_chat == 65536);
    CHECK_EQ_STR(s.in_memory, "everything");
    CHECK_EQ_STR(s.reason, "Kiwi fits completely on the graphics card (16 GB). A chat length of 128k takes 3.2 GB of the card. When the chat is full "
                           "it also takes 2.0 GB of RAM. That is more than this PC can spare, so it may stop before then. A smaller --context will "
                           "not. Up to 64k fits in the memory of this PC.");
    // the MiB where the warning ends
    pc.ram_total = (uint64_t) (WINDOWS + 2000 + 2036) * MiB;
    CHECK(put(pc, "kiwi", place::gpu, "exact", 1, 131072).ans == answer::full_speed && !put(pc, "kiwi", place::gpu, "exact", 1, 131072).chat_over_ram);
    pc.ram_total -= MiB;
    CHECK(put(pc, "kiwi", place::gpu, "exact", 1, 131072).ans == answer::full_speed && put(pc, "kiwi", place::gpu, "exact", 1, 131072).chat_over_ram);
    // the same with a cache that holds all experts, on the card of another maker, and with two chats
    const setup h = put(pc_with(8, { card(16) }), "kiwi", place::hybrid, "exact", 1, 131072);
    CHECK(h.where == place::hybrid && h.card_cache_mib == row("kiwi").experts_mib && h.ans == answer::full_speed && h.chat_over_ram);
    CHECK(put(pc_with(8, { card(24, 0, "Vulkan") }), "kiwi", place::gpu, "exact", 1, 131072).ans == answer::full_speed);
    // on a hard disk the lookup table has no room in RAM, so it is slower there with every chat length
    pc_facts disk = pc_with(8, { card(16) });
    disk.model_drive = drive_kind::hdd;
    CHECK(put(disk, "kiwi", place::gpu, "exact").ans == answer::slower);
    CHECK(put(disk, "kiwi", place::gpu, "exact", 1, 131072).ans == answer::slower && put(disk, "kiwi", place::gpu, "exact", 1, 131072).chat_over_ram);
    // 4 GB do not even hold the engine's own work space: very slow, as before
    for (int c : { 8192, 131072 }) {
        const setup f = put(pc_with(4, { card(24) }), "kiwi", place::gpu, "exact", 1, c);
        CHECK(f.where == place::gpu && f.ans == answer::very_slow && f.chat_over_ram == (c > 8192));
    }
    // between them, where the work space just does not fit: very slow, and a chat that may go on keeps what it kept
    pc_facts five = pc_with(8, { card(24) });
    five.ram_total = (uint64_t) (WINDOWS + 1999) * MiB;
    const setup v = put(five, "kiwi", place::gpu, "balanced", 1, 65536); // 1123 for the chat
    CHECK(v.ans == answer::very_slow && !v.chat_over_ram && v.longest_chat == 65536);
    five.ram_total += MiB;
    CHECK(put(five, "kiwi", place::gpu, "balanced").ans == answer::full_speed);
    CHECK(put(five, "kiwi", place::gpu, "balanced", 1, 65536).ans == answer::full_speed && put(five, "kiwi", place::gpu, "balanced", 1, 65536).chat_over_ram);
    // a part of the experts is on the drive: this PC has no RAM for them beside the chat, so it stays very slow
    const setup part = put(pc_with(8, { card(8) }), "kiwi", place::hybrid, "exact", 1, 131072);
    CHECK(part.where == place::hybrid && part.card_cache_mib > 0 && part.ans == answer::very_slow);
    // it is no longer the model to type for something faster: it may stop
    CHECK(put(pc_with(8, { card(16) }), "durian", place::hybrid, "exact", 1, 131072).next.empty());
}

// RAM of the saved states of long chats, and how many are kept
static void test_saved_states() {
    const pc_facts pc = pc_with(64, { card(48) });
    for (int c : { 4096, 8192, 16384, 131072 }) {
        const int64_t tokens = c > 8192 ? (int64_t) c * 15 / 1000 : 0; // the work space holds the usual length
        for (const char * profile : { "exact", "balanced" }) {
            const int64_t states = c > 8192 ? (profile == std::string("exact") ? 70 : 140) + tokens : 0; // the few that are needed
            for (place w : { place::hybrid, place::gpu }) {
                const int64_t usual = mib(full_speed_need(pc, row("kiwi"), prof(profile), w, 1, true).ram);
                CHECK(mib(full_speed_need(pc, row("kiwi"), prof(profile), w, 1, true, c).ram) == usual + states);
                CHECK(mib(full_speed_need(pc, row("kiwi"), prof(profile), w, 3, true, c).ram) == usual + 3 * states);
            }
        }
    }

    // a long chat with less and less RAM: first 32 saved states, then few of them, and only then the file is mapped
    for (const auto & m : models()) {
        for (const char * profile : { "exact", "balanced" }) {
            const int few = profile == std::string("exact") ? 1 : 2;
            for (int context : { 16384, 65536, 262144 }) {
                for (int chats : { 1, 2 }) {
                    pc_facts at = pc_with(64, { card(48) });
                    const auto with_ram = [&](int64_t ram, place w) {
                        at.ram_total = (uint64_t) ram * MiB;
                        return place_parts(at, m, prof(profile), w, chats, context);
                    };
                    for (place w : { place::hybrid, place::gpu }) {
                        const int64_t need = WINDOWS + 2000 + m.word_table_mib + (w == place::hybrid ? m.experts_mib : 0) +
                                             chats * (few * 70 + (int64_t) context * 15 / 1000);
                        const int64_t all  = need + chats * (32 - few) * 70;
                        for (int64_t ram : { all + 100000, all, all - 1, need, need - 1 }) {
                            const setup s = with_ram(ram, w);
                            CHECK(s.where == w && s.model_mapped == (ram < need) && s.saved_states == (ram < all ? few : 0));
                            CHECK(mib(s.ram_for_full_speed) == need && s.from_card == 1 && s.ans == answer::full_speed); // all on this card
                        }
                    }
                }
            }
        }
    }
    // measured with all 32: 3.9 GB more with 120,000 tokens in the chat
    pc_facts d = pc_with(64, { card(8) });
    d.ram_total = (uint64_t) (mib(full_speed_need(d, row("durian"), prof("exact"), place::hybrid, 1, true).ram) + 4040) * MiB;
    CHECK(put(d, "durian", place::hybrid, "exact", 1, 120000).saved_states == 0);
    d.ram_total -= MiB;
    CHECK(put(d, "durian", place::hybrid, "exact", 1, 120000).saved_states == 1 && !put(d, "durian", place::hybrid, "exact", 1, 120000).model_mapped);

    // Kiwi in 16 GB with a card: a 64k chat has no room for 32 saved states, and it still loads as a whole. 256k does not fit
    for (double gb : { 6, 8, 12 }) {
        const pc_facts small = pc_with(16, { card(gb) });
        for (const char * profile : { "exact", "balanced" }) {
            const int few = profile == std::string("exact") ? 1 : 2;
            const setup k = put(small, "kiwi", place::hybrid, profile, 1, 65536);
            CHECK(k.where == place::hybrid && k.ans == answer::full_speed && !k.model_mapped && !k.ram_tier && k.saved_states == few);
        }
        CHECK(put(small, "kiwi", place::hybrid, "balanced", 1, 32768).saved_states == 0);
    }
    // the saved states are never read from the drive. 8 GB leave 3996 MiB for programs, 2000 of it for the engine itself
    const pc_facts eight = pc_with(8, { card(24) });
    const setup g64 = put(eight, "kiwi", place::gpu, "balanced", 1, 65536); // 1123 MiB
    CHECK(g64.ans == answer::full_speed && !g64.model_mapped && g64.saved_states == 2 && !g64.chat_over_ram);
    // the card holds every expert, so a reply is as fast as with a short chat. what does not fit is a warning: it may stop
    const setup g128 = put(eight, "kiwi", place::gpu, "balanced", 1, 131072); // 2106
    CHECK(g128.where == place::gpu && g128.ans == answer::full_speed && g128.chat_over_ram && g128.longest_chat == 65536);
    CHECK(put(eight, "kiwi", place::gpu, "balanced", 1, 262144).chat_over_ram); // 4072
    const setup g1m = put(eight, "kiwi", place::gpu, "balanced", 1, MAX_CONTEXT);
    CHECK(g1m.where == place::gpu && g1m.ans == answer::full_speed && g1m.chat_over_ram && !g1m.fits_at_4_bit && g1m.longest_chat == 65536);
    CHECK_EQ_STR(g1m.reason, "Kiwi fits completely on the graphics card (24 GB). A chat length of 1m takes 12.5 GB of the card. When the chat is full "
                             "it also takes 15.5 GB of RAM. That is more than this PC can spare, so it may stop before then. A smaller --context will "
                             "not. Up to 64k fits in the memory of this PC.");
    CHECK(put(pc_with(8, { card(12) }), "durian", place::hybrid, "balanced", 1, 65536).ans == answer::slower);
    CHECK(put(pc_with(8, { card(12) }), "durian", place::hybrid, "balanced", 1, 131072).ans == answer::very_slow);
    const setup two64 = put(pc_with(8, { card(24) }), "kiwi", place::gpu, "balanced", 2, 65536); // two chats: 2246
    CHECK(two64.ans == answer::full_speed && two64.chat_over_ram);
    CHECK(has(put(eight, "kiwi", place::gpu, "balanced", 2, 262144).reason, " When the chats are full they also take 8.0 GB of RAM. That is more"));
    CHECK(put(eight, "kiwi", place::gpu).ans == answer::full_speed);
    pc_facts unknown = eight;
    unknown.ram_total = 0;
    CHECK(!put(unknown, "kiwi", place::gpu, "balanced", 1, MAX_CONTEXT).chat_over_ram && put(unknown, "kiwi", place::gpu).longest_chat == MAX_CONTEXT);

    const setup c4 = put(pc_with(16, { card(8) }), "kiwi", place::hybrid, "balanced", 1, 262144);
    CHECK(c4.ans == answer::slower && c4.model_mapped && c4.saved_states == 2 && c4.where == place::hybrid);
    for (const auto & p : profiles()) {
        CHECK(place_parts(pc_with(8), row("mango"), p, place::cpu, 1).saved_states == (p.name == "exact" ? 1 : 2));
        CHECK(place_parts(pc_with(64), row("mango"), p, place::cpu, 1).saved_states == 0);
    }
}

// what Windows has to promise: a warning, never another setup
static void test_page_file() {
    // Kiwi on the card of an 8 GB PC: 2.2 GiB of RAM, 9.7 of the card, 5.2 more. measured: 16.2 to 17.5 GiB
    pc_facts pc = pc_with(8, { card(12) });
    const setup quiet = put(pc, "kiwi", place::gpu, "exact");
    CHECK(quiet.where == place::gpu && !quiet.model_mapped && !quiet.low_page_file); // the limit is not known
    const int64_t promise = 273 + 2000 + 9977 + 5300;
    CHECK(promise > 16.2 * 1024 && promise < 17.5 * 1024);
    pc.commit_limit = (uint64_t) promise * MiB;
    CHECK(!put(pc, "kiwi", place::gpu, "exact").low_page_file);
    pc.commit_limit -= 1;
    const setup low = put(pc, "kiwi", place::gpu, "exact");
    CHECK(low.low_page_file && same_setup(low, quiet));
    // what the other programs were promised already is not there for this start
    pc.commit_used = 3 * GiB;
    CHECK(put(pc, "kiwi", place::gpu, "exact").low_page_file);
    pc.commit_limit = (uint64_t) promise * MiB + 3 * GiB;
    CHECK(!put(pc, "kiwi", place::gpu, "exact").low_page_file);
    pc.commit_used += 1;
    CHECK(put(pc, "kiwi", place::gpu, "exact").low_page_file);
    pc.commit_used = pc.commit_limit + GiB; // the page file was made smaller meanwhile: nothing is left
    CHECK(put(pc, "kiwi", place::gpu, "exact").low_page_file);
    pc.windows = false;
    CHECK(!put(pc, "kiwi", place::gpu, "exact").low_page_file);

    // without guessing it is 2.9 GiB less, besides the 580 MiB of the card
    pc_facts four = pc_with(64, { card(4, 3983) });
    const int64_t none = 970 + 2000 + 12316 + 3983 - 650 + 2400;
    four.commit_limit = (uint64_t) none * MiB;
    CHECK(!put(four, "durian", place::hybrid, "exact").low_page_file && put(four, "durian", place::hybrid, "exact").guess_cap == 0);
    four.commit_limit -= 1;
    CHECK(put(four, "durian", place::hybrid, "exact").low_page_file);
    // the processor alone: RAM + 5.2 GiB (measured 21.1 to 22.3 GiB with 16 bit)
    pc_facts cpu = pc_with(64);
    cpu.commit_limit = (uint64_t) (ref_ram(row("durian"), 8192, 16) + 5300) * MiB;
    CHECK(!put(cpu, "durian", place::cpu, "exact").low_page_file && cpu.commit_limit > 21 * GiB && cpu.commit_limit < 22.3 * GiB);
    cpu.commit_limit -= 1;
    CHECK(put(cpu, "durian", place::cpu, "exact").low_page_file);
    // a mapped file is not promised like this, and nothing was measured there: no warning
    pc_facts mapped = pc_with(8);
    mapped.commit_limit = 1 * GiB;
    CHECK(put(mapped, "mango", place::cpu).model_mapped && !put(mapped, "mango", place::cpu).low_page_file);
}

static void test_longest_chat() {
    const auto longest = [](const pc_facts & pc, const char * id, place w, const char * profile, int bits = 0, int chats = 1, int context = 8192) {
        return put(pc, id, w, profile, chats, context, bits).longest_chat;
    };
    const pc_facts big = pc_with(64, { card(12) });
    CHECK(longest(big, "kiwi", place::gpu, "exact") == 16384 && longest(big, "kiwi", place::gpu, "balanced") == 32768);
    CHECK(longest(big, "durian", place::hybrid, "balanced") == 524288); // ends where the cache would go
    CHECK(longest(pc_with(16), "kiwi", place::cpu, "exact") == 32768 && longest(pc_with(16), "kiwi", place::cpu, "balanced") == 131072);
    CHECK(longest(big, "kiwi", place::cpu, "balanced") == MAX_CONTEXT);
    // what the person fixed for the chat does not matter, only where it runs and how
    for (int context : { 2048, 10000, 16384 }) {
        CHECK(longest(big, "kiwi", place::gpu, "exact", 0, 1, context) == 16384);
    }

    // worked out by hand: free card memory = size - 922, RAM for programs = size - 100 - 4096, n = chat length / 8192
    struct line { pc_facts pc; const char * id; place w; const char * profile; int bits; int longest; };
    const pc_facts makers = pc_with(64, { card(8), card(16, 0, "Vulkan") });
    const std::vector<line> table = {
        // everything on a 24 GB card (9772 + 100 n of 22630): the card holds 1m, but the saved states need 140 + 15 MiB per 1,000
        // tokens of RAM besides 2000. 8 GB have 3996: 64k takes 3123, 128k 4106 (exact: 4036). 16 GB have 12188: 512k 10004, 1m 17868
        { pc_with(8,  { card(24) }), "kiwi",   place::gpu,    "balanced", 0, 65536 },
        { pc_with(8,  { card(24) }), "kiwi",   place::gpu,    "exact",    0, 65536 },
        { pc_with(16, { card(24) }), "kiwi",   place::gpu,    "balanced", 0, 524288 },
        // the same for a setup that reads experts from the drive already
        { pc_with(8,  { card(12) }), "durian", place::hybrid, "balanced", 0, 65536 },
        // full speed: 2000 + 273 + 7056 + 140 and the chat in 12188: 128k takes 11435, 256k 13401
        { pc_with(16, { card(8) }),  "kiwi",   place::hybrid, "balanced", 0, 131072 },
        // too little RAM for a long chat of any length. the usual length needs none of this
        { pc_with(4,  { card(12) }), "kiwi",   place::gpu,    "balanced", 0, 8192 },
        // the processor: 1418 + 1792 - 242 + 200 n in 3996: 32k takes 3768, 64k 4568
        { pc_with(8),                "kiwi",   place::cpu,    "exact",    0, 32768 },
        // two makers: from 256k on the NVIDIA card has no room for guesses, and the other card takes over at 16 bit with
        // 12024 - 205 n of cache. 512k fits on neither: 2788 + 205 n of 15462. with 4 bit typed it is 12024 - 100 n
        { makers,                    "durian", place::hybrid, "balanced", 0, 262144 },
        { makers,                    "durian", place::hybrid, "balanced", 4, 524288 },
        // one card of another maker, 16 bit: 7920 - 205 n of cache, 256k leaves 1360
        { pc_with(32, { card(12, 0, "Vulkan") }), "kiwi", place::hybrid, "balanced", 0, 262144 },
        // two NVIDIA cards: 9772 + 100 n in 6246 + 10342. 512k takes 16172
        { pc_with(64, { card(8), card(12, 0, "CUDA", 1) }), "kiwi", place::gpu, "balanced", 0, 524288 },
    };
    for (const auto & t : table) {
        const setup s = put(t.pc, t.id, t.w, t.profile, 1, 8192, t.bits);
        CHECK_EQ_STR(context_text(s.longest_chat), context_text(t.longest));
        // and a start with that length is one: the same place, not a worse answer
        const setup l = put(t.pc, t.id, t.w, t.profile, 1, t.longest, t.bits);
        CHECK(l.where == s.where && l.ans == s.ans && !l.chat_over_ram && (l.card_cache_mib > 0) == (s.card_cache_mib > 0));
    }
    const setup other = put(makers, "durian", place::hybrid, "balanced", 1, 262144);
    CHECK(other.backend == "Vulkan" && other.chat_bits == 16 && other.card_cache_mib == 12024 - 32 * 205 && other.gave_up.empty());
    CHECK(put(makers, "durian", place::hybrid, "balanced", 1, 131072).backend == "CUDA"); // guesses are left there
    CHECK(put(makers, "durian", place::hybrid, "balanced", 1, 524288).where == place::cpu);

    // nothing starts without room on the drive
    pc_facts full = big;
    full.downloads_known = true;
    full.drive_free      = 5 * GiB;
    CHECK(longest(full, "mango", place::cpu, "exact") == 0);
}

// the plan never lowers the precision. it says where 4 bit would make the chat fit
static void test_fits_at_4_bit() {
    const pc_facts big = pc_with(64, { card(12) });
    const setup s = put(big, "kiwi", place::gpu, "exact", 1, 32768);
    CHECK(s.where == place::hybrid && s.chat_bits == 16 && s.fits_at_4_bit && has(s.reason, " With 4 bit chat memory it would fit."));
    CHECK(put(big, "kiwi", place::gpu, "exact", 1, 32768, 4).where == place::gpu);
    CHECK(!put(big, "kiwi", place::gpu, "exact", 1, 32768, 4).fits_at_4_bit); // it is 4 bit already
    CHECK(!put(big, "kiwi", place::gpu, "exact").fits_at_4_bit);                 // it fits
    CHECK(!put(big, "kiwi", place::gpu, "exact", 1, 65536).fits_at_4_bit);      // neither fits
    CHECK(put(big, "ternberry", place::gpu, "exact", 1, 8192).fits_at_4_bit == false);
    // the cache on the card
    const setup h = put(pc_with(64, { card(6) }), "kiwi", place::hybrid, "exact", 1, 131072, 16);
    CHECK(h.where == place::cpu && h.fits_at_4_bit == (put(pc_with(64, { card(6) }), "kiwi", place::hybrid, "exact", 1, 131072, 4).card_cache_mib > 0));
    // RAM
    const setup r = put(pc_with(16), "kiwi", place::cpu, "exact", 1, 65536);
    CHECK(r.ans == answer::slower && r.fits_at_4_bit && !put(pc_with(16), "kiwi", place::cpu, "exact", 1, 262144).fits_at_4_bit);
    CHECK(put(pc_with(16), "kiwi", place::cpu, "exact", 1, 65536, 8).ans == answer::full_speed);
    // a chat that is larger than the RAM
    const setup o = put(pc_with(16), "kiwi", place::cpu, "exact", 1, MAX_CONTEXT);
    CHECK(o.chat_over_ram && !o.grow_chat_memory && o.ans == answer::very_slow);
    CHECK(!o.fits_at_4_bit); // the chat alone would fit then (9728 MiB), but Kiwi with it takes 20457 of 12188: very slow too
    const setup o28 = put(pc_with(28), "kiwi", place::cpu, "exact", 1, MAX_CONTEXT); // 24476 for programs
    CHECK(o28.chat_over_ram && o28.fits_at_4_bit && has(o28.reason, " With 4 bit chat memory it would fit."));
    CHECK(put(pc_with(28), "kiwi", place::cpu, "exact", 1, MAX_CONTEXT, 4).ans == answer::full_speed);
    CHECK(!put(pc_with(8), "kiwi", place::cpu, "exact", 1, MAX_CONTEXT).fits_at_4_bit);
}

//
// v1.2.6: a chat that goes on past its memory (M = what stays, N = how long it may get), and a second place
//

// a and b differ only in what a longer N changes: the three numbers of the chat, the sentences and `tested_kind`
static bool same_sizes(setup a, const setup & b) {
    a.context       = b.context;
    a.chat_memory   = b.chat_memory;
    a.chat_length   = b.chat_length;
    a.reason        = b.reason;
    a.next          = b.next;
    a.tested_kind   = b.tested_kind;
    a.fits_at_4_bit = b.fits_at_4_bit;
    return same_setup(a, b) && a.low_page_file == b.low_page_file;
}

static void test_chat_memory_for() {
    const auto memory = [](const pc_facts & pc, const char * id, place w, const char * profile, int length, int bits = 0, int chats = 1) {
        return chat_memory_for(pc, row(id), prof(profile), put(pc, id, w, profile, chats, DEFAULT_CONTEXT, bits), length);
    };
    const pc_facts big = pc_with(64, { card(12) });
    // all of it fits: the length itself, also when it is no step of the ladder
    for (int n : { 2048, 8192, 10000, 16384, 32768 }) {
        CHECK(memory(big, "kiwi", place::gpu, "balanced", n) == n);
    }
    // it does not: the longest step that does. everything on the card: 9772 + 100 n in 10342 (n = length / 8192)
    CHECK(memory(big, "kiwi", place::gpu, "balanced", 46000) == 46000); // n = 5.6
    CHECK(memory(big, "kiwi", place::gpu, "balanced", 50000) == 32768); // n = 6.1
    CHECK(memory(big, "kiwi", place::gpu, "balanced", 65536) == 32768);
    CHECK(memory(big, "kiwi", place::gpu, "balanced", MAX_CONTEXT) == 32768);
    CHECK(memory(big, "kiwi", place::gpu, "balanced", MAX_CONTEXT, 16) == 16384);
    CHECK(memory(big, "kiwi", place::gpu, "balanced", MAX_CONTEXT, 0, 2) == 16384); // each of two chats: 9830 + 200 n
    CHECK(memory(big, "durian", place::hybrid, "balanced", MAX_CONTEXT) == 524288);
    CHECK(memory(pc_with(16), "kiwi", place::cpu, "balanced", MAX_CONTEXT) == 131072);
    CHECK(memory(pc_with(8, { card(24) }), "kiwi", place::gpu, "balanced", 131072) == 65536); // the RAM of the saved states
    // nothing starts without room on the drive
    pc_facts full = big;
    full.downloads_known = true;
    full.drive_free      = 1 * GiB;
    CHECK(memory(full, "mango", place::cpu, "balanced", 65536) == 0);

    // the same measure as longest_chat, everywhere
    for (double ram : { 8, 16, 32, 64 }) {
        for (const auto & cards : std::vector<std::vector<card_fact>>{ {}, { card(6) }, { card(12) }, { card(24) }, { card(12, 0, "Vulkan") } }) {
            const pc_facts pc = pc_with(ram, cards);
            for (place w : possible_places(pc)) {
                const setup usual = put(pc, "durian", w);
                for (int n : LENGTHS) {
                    CHECK(chat_memory_for(pc, row("durian"), prof("balanced"), usual, n) ==
                          (n == DEFAULT_CONTEXT ? n : std::min(n, usual.longest_chat)));
                }
            }
        }
    }
}

static void test_place_forgetting() {
    const pc_facts big = pc_with(64, { card(12) });
    // it is the setup of a chat of M tokens in every size, and carries N as its chat length
    struct line { pc_facts pc; const char * id; place w; int memory; int chats; int bits; };
    const std::vector<line> table = {
        { big,                                    "kiwi",   place::gpu,    32768,  1, 0 },
        { big,                                    "kiwi",   place::gpu,    16384,  1, 16 },
        { big,                                    "durian", place::hybrid, 524288, 1, 0 },
        { big,                                    "durian", place::gpu,    524288, 1, 0 }, // hybrid, as with a short chat
        { big,                                    "mango",  place::hybrid, 131072, 2, 0 },
        { pc_with(16),                            "kiwi",   place::cpu,    131072, 1, 0 },
        { pc_with(24),                            "mango",  place::cpu,    65536,  1, 0 },
        { pc_with(64, { card(8), card(12, 0, "CUDA", 1) }), "kiwi", place::gpu, 262144, 1, 0 },
    };
    for (const auto & t : table) {
        const setup s = place_forgetting(t.pc, row(t.id), prof("balanced"), t.w, t.chats, t.memory, MAX_CONTEXT, t.bits);
        const setup m = put(t.pc, t.id, t.w, "balanced", t.chats, t.memory, t.bits);
        CHECK(s.context == MAX_CONTEXT && s.chat_length == MAX_CONTEXT && s.chat_memory == t.memory && tokens_kept(s) == t.memory);
        CHECK(m.chat_length == 0 && m.chat_memory == 0 && tokens_kept(m) == t.memory);
        CHECK(same_sizes(m, s) && !s.tested_kind && !s.chat_over_ram && ascii(s.reason));
        CHECK(s.next.empty() || has(s.next, " --context 1m"));
        CHECK(has(s.reason, t.chats == 1 ? " A chat length of 1m is more than there is room for here, so " :
                                           " 2 chats of 1m each are more than there is room for here, so "));
        CHECK(has(s.reason, chat_gb_text(t.memory, t.chats, s.chat_bits, t.w != place::cpu) + " of "));
    }
    CHECK_EQ_STR(place_forgetting(big, row("kiwi"), prof("balanced"), place::gpu, 1, 32768, 65536).reason,
                 "Kiwi fits completely on the graphics card (12 GB). A chat length of 64k is more than there is room for here, so 32k of it "
                 "stay word for word: the start and the newest part (0.4 GB of the card). What is between them is forgotten.");
    CHECK(has(place_forgetting(pc_with(16), row("kiwi"), prof("balanced"), place::cpu, 2, 65536, 100000).reason,
              " 2 chats of 100000 tokens each are more than there is room for here, so 64k of each stay word for word: the start and the "
              "newest part (1.2 GB of RAM). What is between them is forgotten."));
    CHECK(has(place_forgetting(big, row("durian"), prof("balanced"), place::gpu, 1, 524288, MAX_CONTEXT).reason,
              "With 512k of a chat in memory, Durian needs a graphics card with "));

    // 4 bit is named only when all of the chat would stay with it
    const setup k16 = place_forgetting(big, row("kiwi"), prof("balanced"), place::gpu, 1, 16384, 32768, 16);
    CHECK(k16.chat_bits == 16 && k16.fits_at_4_bit && has(k16.reason, " With 4 bit chat memory all of it would stay."));
    CHECK(!place_forgetting(big, row("kiwi"), prof("balanced"), place::gpu, 1, 16384, 65536, 16).fits_at_4_bit);
    CHECK(!place_forgetting(big, row("kiwi"), prof("balanced"), place::gpu, 1, 32768, 65536).fits_at_4_bit); // it is 4 bit

    // after a failed start the chat keeps both numbers, and the sizes are those of M
    const pc_facts eight = pc_with(64, { card(8) });
    for (const setup & failed : { place_forgetting(big, row("kiwi"), prof("balanced"), place::gpu, 1, 32768, 65536),
                                  place_forgetting(big, row("durian"), prof("balanced"), place::hybrid, 1, 524288, MAX_CONTEXT),
                                  place_forgetting(pc_with(16), row("kiwi"), prof("balanced"), place::cpu, 1, 131072, MAX_CONTEXT) }) {
        const pc_facts & pc = failed.where == place::cpu ? pc_with(16) : big;
        const auto steps = step_down(pc, *find_model(failed.model), prof("balanced"), failed);
        CHECK(!steps.empty() && steps.back().where == place::cpu);
        setup whole = failed; // the same start of a chat of M tokens, as v1.2.5 steps down from it
        whole.context = failed.chat_memory;
        whole.chat_memory = whole.chat_length = 0;
        const auto as_before = step_down(pc, *find_model(failed.model), prof("balanced"), whole);
        CHECK(as_before.size() == steps.size());
        for (size_t i = 0; i < std::min(steps.size(), as_before.size()); ++i) {
            CHECK(steps[i].context == failed.context && steps[i].chat_memory == failed.chat_memory && steps[i].chat_length == failed.chat_length);
            CHECK(same_sizes(as_before[i], steps[i]) && as_before[i].chat_length == 0 && steps[i].places == 0);
            CHECK(has(steps[i].reason, " is forgotten."));
        }
    }
    // --chats auto had room for a second place, and the start failed: the lower steps have one place
    setup two = put(eight, "durian", place::hybrid, "balanced", 2);
    two.places = 2;
    setup one = put(eight, "durian", place::hybrid, "balanced", 1);
    const auto from_two = step_down(eight, row("durian"), prof("balanced"), two);
    CHECK(from_two.size() == step_down(eight, row("durian"), prof("balanced"), one).size());
    for (const auto & s : from_two) {
        CHECK(s.places == 1 && s.chats == 1);
    }
    two.places = 0; // --chats 2 typed: as in v1.2.5
    for (const auto & s : step_down(eight, row("durian"), prof("balanced"), two)) {
        CHECK(s.places == 0 && s.chats == 2);
    }
}

// each condition of a second place fails alone
static void test_second_place() {
    setup one = put(pc_with(64, { card(12) }), "durian", place::hybrid);
    one.guesses = 3;
    setup two = one;
    two.chats = 2;
    CHECK(second_place_fits(one, two));
    const auto fails = [&](void (*change)(setup &)) {
        setup t = two;
        change(t);
        return !second_place_fits(one, t);
    };
    // (a) the same place, parts and cache
    CHECK(fails([](setup & t) { t.where = place::cpu; }));
    CHECK(fails([](setup & t) { t.backend = "Vulkan"; }));
    CHECK(fails([](setup & t) { t.devices.push_back("CUDA1"); }));
    CHECK(fails([](setup & t) { t.every_word_on_card = false; }));
    CHECK(fails([](setup & t) { t.guess_experts_on_card = false; }));
    CHECK(fails([](setup & t) { t.experts_on_card = true; }));
    CHECK(fails([](setup & t) { t.card_cache_mib -= 1; }));
    // (b) nothing more given up
    CHECK(fails([](setup & t) { t.gave_up.push_back("smaller_cache"); }));
    // (c) the answer
    CHECK(fails([](setup & t) { t.ans = answer::slower; }));
    // (d) no warning about memory
    CHECK(fails([](setup & t) { t.chat_over_ram = true; }));
    CHECK(fails([](setup & t) { t.low_page_file = true; }));
    // (e) the guesses of one chat
    CHECK(fails([](setup & t) { t.guesses = 1; }));
    // (f) full speed with both places: the same lower answer for one and for two is not enough
    for (answer slow : { answer::slower, answer::very_slow, answer::cannot_run }) {
        setup a = one;
        setup b = two;
        a.ans = b.ans = slow;
        CHECK(!second_place_fits(a, b));
    }
    // a warning that one place has already: stay at one
    for (bool setup::* w : { &setup::chat_over_ram, &setup::low_page_file }) {
        setup a = one;
        setup b = two;
        a.*w = b.*w = true;
        CHECK(!second_place_fits(a, b));
    }
}

// v1.2.6, V126_VULKAN_4BIT. off: a card that is not NVIDIA keeps 16 bit (test_chat_bits). on: the precision of the
// profile, as an NVIDIA card gets it, and nothing else in the plan moves where that is 16 bit or no card computes
static void test_other_card_4_bit() {
    const pc_facts amd = pc_with(64, { card(16, 0, "Vulkan") });
    for (const auto & p : profiles()) {
        for (place w : { place::hybrid, place::gpu }) {
            all_later_defaults_off();
            const setup off = put(amd, "durian", w, p.name.c_str());
            CHECK(off.chat_bits == 16);
            defaults_in_use().vulkan_4bit = true;
            const setup on = put(amd, "durian", w, p.name.c_str());
            CHECK(on.backend == "Vulkan" && on.chat_bits == p.chat_bits && !on.chat_bits_typed);
            CHECK(p.chat_bits != 16 || same_setup(on, off)); // never with exact
            CHECK(on.longest_chat >= off.longest_chat);
            // what was typed stays
            for (const int bits : { 4, 8, 16 }) {
                CHECK(put(amd, "durian", w, p.name.c_str(), 1, DEFAULT_CONTEXT, bits).chat_bits == bits);
            }
        }
        // the processor alone and an NVIDIA card: the same with and without
        for (const auto & pc : { pc_with(64), pc_with(64, { card(12) }) }) {
            for (place w : { place::cpu, place::hybrid }) {
                all_later_defaults_off();
                const setup off = put(pc, "kiwi", w, p.name.c_str(), 1, 65536);
                defaults_in_use().vulkan_4bit = true;
                CHECK(same_setup(put(pc, "kiwi", w, p.name.c_str(), 1, 65536), off));
            }
        }
    }
    // a chat that only 4 bit holds is now pointed out on such a card too
    const auto pointed_out = []() {
        for (const int gb : { 6, 8, 12, 16 }) {
            for (const int n : { 16384, 32768, 65536, 131072 }) {
                if (put(pc_with(64, { card(gb, 0, "Vulkan") }), "kiwi", place::gpu, "exact", 1, n).fits_at_4_bit) {
                    return true;
                }
            }
        }
        return false;
    };
    all_later_defaults_off();
    CHECK(!pointed_out());
    defaults_in_use().vulkan_4bit = true;
    CHECK(pointed_out());
    all_later_defaults_off();
}

//
// v1.2.7: cards of the other libraries, and cards that share the RAM
//

static const std::vector<std::string> NEW_LIBRARIES = { "ROCm", "SYCL", "Metal", "OpenCL", "OpenVINO" };

// a card of any library. an OpenCL chip and an OpenVINO setting are filled in as the launcher does
static card_fact other_card(const std::string & library, int64_t mib_total, bool shared, int64_t mib_free = 0) {
    card_fact c;
    c.backend        = library;
    c.dev_name       = library == "Metal" ? "MTL0" : library == "OpenCL" ? "GPUOpenCL" : library == "OpenVINO" ? "OPENVINO0" : library + "0";
    c.mem_total      = (uint64_t) mib_total * MiB;
    c.mem_free       = (uint64_t) mib_free * MiB;
    c.shared_memory  = shared;
    c.chip           = library == "OpenCL" ? "adreno-x" : "";
    c.engine_setting = library == "OpenVINO" ? "GPU" : "";
    return c;
}

// a separate card of a new library is placed exactly as a Vulkan card is, with the chat memory at 16 bit
static void test_other_library_own_memory() {
    for (const bool vulkan_4bit : { false, true }) {
        defaults_in_use().vulkan_4bit = vulkan_4bit;
        for (const char * library : { "ROCm", "SYCL" }) {
            for (int gb : { 2, 4, 6, 8, 12, 16, 24, 48 }) {
                for (double ram : { 8, 16, 32, 64 }) {
                    for (const auto & m : models()) {
                        for (const char * profile : { "exact", "balanced", "turbo" }) {
                            for (place w : { place::cpu, place::hybrid, place::gpu }) {
                                for (int context : { DEFAULT_CONTEXT, 65536 }) {
                                    for (int bits : { 0, 4, 8, 16 }) {
                                        const card_fact own = other_card(library, gb * 1024, false);
                                        const setup s = place_parts(pc_with(ram, { own }), m, prof(profile), w, 1, context, bits);
                                        CHECK(s.where == place::cpu || s.chat_bits == (bits > 0 ? bits : 16));
                                        CHECK(s.untested_card == (s.where != place::cpu) && !s.shared_card && !s.no_host && s.engine_env.empty());
                                        CHECK(!s.tested_kind || s.where == place::cpu);
                                        if (!card_cannot_run(own, m).empty()) {
                                            CHECK(s.where == place::cpu);
                                            continue;
                                        }
                                        // the same card through Vulkan, with 16 bit typed where nothing was
                                        setup v = place_parts(pc_with(ram, { card(gb, 0, "Vulkan") }), m, prof(profile), w, 1, context, bits == 0 ? 16 : bits);
                                        CHECK(v.where == s.where);
                                        if (v.where == place::cpu) {
                                            continue; // the precision that is typed here is another one in RAM
                                        }
                                        CHECK((v.next.empty() && s.next.empty()) || s.next == (bits == 0 ? v.next.substr(0, v.next.find(" --chat-bits")) : v.next) +
                                                                                                  " --library " + library_option(library));
                                        v.backend         = library;
                                        v.devices         = s.devices;
                                        v.chat_bits_typed = s.chat_bits_typed;
                                        v.next            = s.next;
                                        // that 4 bit would fit is only said of a card that ran with it
                                        const std::string would = " With 4 bit chat memory it would fit.";
                                        if (v.fits_at_4_bit) {
                                            v.reason        = v.reason.substr(0, v.reason.size() - would.size());
                                            v.fits_at_4_bit = false;
                                        }
                                        CHECK(same_setup(s, v));
                                        CHECK(!s.fits_at_4_bit || s.where == place::cpu);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    all_later_defaults_off();
}

// everything on the card or the processor, at the MiB where it turns
static void test_shared_memory() {
    const std::vector<std::string> all = { "CUDA", "Vulkan", "ROCm", "SYCL", "Metal", "OpenCL", "OpenVINO" };
    int on_card = 0, too_small = 0, ram_short = 0, refused = 0;
    for (const auto & library : all) {
        for (const auto & m : models()) {
            for (const char * profile : { "exact", "balanced" }) {
                const profile_row & p    = prof(profile);
                const pc_facts      big  = pc_with(256, { other_card(library, 200 * 1024, true, 200 * 1024) });
                const bool          can  = card_cannot_run(big.cards[0], m).empty();
                const level_need    need = full_speed_need(big, m, p, place::gpu, 1, true);
                const int64_t       on   = mib(need.card) - SCREEN; // what the card holds
                const int64_t       ram  = mib(need.ram);           // the system, the engine and the card's part
                CHECK(ram > on + WINDOWS);
                CHECK(full_speed_need(big, m, p, place::hybrid, 1, true).ram == need.ram);
                for (int64_t card_mib : { on + FULL_SPARE - 1, on + FULL_SPARE, on + 20000 }) {
                    for (int64_t ram_mib : { ram - 1, ram, ram + 40000 }) {
                        for (place asked : { place::gpu, place::hybrid }) {
                            pc_facts pc  = pc_with(64, { other_card(library, card_mib, true, card_mib) });
                            pc.ram_total = (uint64_t) ram_mib * MiB;
                            const setup s = place_parts(pc, m, p, asked, 1);
                            const bool fits = can && card_mib >= on + FULL_SPARE && ram_mib >= ram;
                            CHECK(s.where == (fits ? place::gpu : place::cpu));
                            CHECK(s.changed_where == (s.where != asked) && s.gave_up.empty());
                            // never a split, a cache or a mapped file with the card
                            CHECK(s.card_cache_mib == 0 && s.cpu_share == 0 && s.guess_cap == -1 && s.read_batch == 1024);
                            CHECK(s.shared_card == fits && s.untested_card == fits && s.experts_on_card == fits && s.every_word_on_card == fits);
                            CHECK(s.no_host == (fits && (library == "Vulkan" || library == "ROCm" || library == "CUDA")));
                            CHECK(s.engine_env.size() == (fits && library == "OpenVINO" ? 1u : 0u));
                            CHECK(!s.reason.empty() && s.reason.back() == '.' && ascii(s.reason) && !has(s.reason, "  "));
                            CHECK(has(s.reason, "A split between card and processor is slower") == (can && asked == place::hybrid));
                            CHECK(has(s.reason, "does not fit the memory the card shares with the PC, so the processor runs it.") == (can && !fits));
                            CHECK(can || s.reason.find(card_cannot_run(pc.cards[0], m) + " ") == 0);
                            if (fits) {
                                CHECK(s.devices == std::vector<std::string>{ pc.cards[0].dev_name } && s.backend == library);
                                CHECK(!s.model_mapped && !s.ram_tier && s.ans == answer::full_speed && !s.tested_kind && !s.chat_over_ram);
                                CHECK(s.from_card == 1 && s.from_ssd == 0 && s.in_memory == "everything" && s.next.empty());
                                CHECK(mib(s.ram_for_full_speed) == ram && pc.ram_total >= s.ram_for_full_speed);
                                CHECK(has(s.reason, "shares the RAM") && has(s.reason, m.name + " fits on the card completely."));
                                CHECK(ram_mib > ram || s.prompt_cache_mib == 0);
                                CHECK(ram + s.prompt_cache_mib <= ram_mib);
                                ++on_card;
                            } else {
                                // from here on it is the processor's setup, with the reason in front of its own sentence
                                setup c = place_parts(pc, m, p, place::cpu, 1);
                                const std::string end = c.reason + (s.fits_at_4_bit ? " With 4 bit chat memory it would fit." : "");
                                CHECK(s.reason.size() > end.size() && s.reason.compare(s.reason.size() - end.size(), end.size(), end) == 0);
                                CHECK(!s.fits_at_4_bit || library == "CUDA" || library == "Vulkan");
                                c.changed_where = true;
                                c.reason        = s.reason;
                                c.fits_at_4_bit = s.fits_at_4_bit;
                                CHECK(same_setup(s, c));
                                ++(!can ? refused : card_mib < on + FULL_SPARE ? too_small : ram_short);
                            }
                        }
                    }
                }
            }
        }
    }
    CHECK(on_card > 50 && too_small > 50 && ram_short > 50 && refused > 50);
}

// a long chat and several chats on shared memory: they are RAM, whoever computes
static void test_shared_memory_chats() {
    for (const char * library : { "Vulkan", "Metal" }) {
        for (double ram : { 24, 32, 48, 64, 128 }) {
            for (int context : { 32768, 131072, 1048576 }) {
                for (int chats : { 1, 3 }) {
                    for (drive_kind d : { drive_kind::ssd, drive_kind::unknown, drive_kind::hdd }) {
                        const int64_t  part = (int64_t) (ram * 1024 * 3 / 4);
                        const pc_facts pc   = pc_with(ram, { other_card(library, part, true, part) }, d);
                        const setup    s    = place_parts(pc, row("kiwi"), prof("balanced"), place::gpu, chats, context);
                        CHECK(s.where != place::hybrid && s.card_cache_mib == 0);
                        if (s.where != place::gpu) {
                            CHECK(has(s.reason, chats > 1 ? "With 3 chats of " : "With a chat length of ") && has(s.reason, "does not fit the memory the card shares"));
                            continue;
                        }
                        CHECK(!s.model_mapped && !s.chat_over_ram && s.ans == answer::full_speed && s.longest_chat >= context);
                        CHECK(pc.ram_total >= s.ram_for_full_speed + (uint64_t) s.prompt_cache_mib * MiB);
                        CHECK(has(s.reason, " of RAM.") && !has(s.reason, "of the card."));
                        CHECK(d != drive_kind::ssd || s.lazy_lookup);
                        CHECK(d != drive_kind::hdd || !s.lazy_lookup);
                        // the same with a processor-only PC takes less: the card needs its own work space in the RAM
                        CHECK(d != drive_kind::ssd || s.ram_for_full_speed > place_parts(pc_with(ram, {}, d), row("kiwi"), prof("balanced"), place::cpu, chats, context).ram_for_full_speed);
                    }
                }
            }
        }
    }
    // the size of the RAM is not known: not known either whether it holds the card's part
    pc_facts pc  = pc_with(64, { other_card("Metal", 48 * 1024, true) });
    pc.ram_total = 0;
    const setup s = place_parts(pc, row("kiwi"), prof("balanced"), place::gpu, 1);
    CHECK(s.where == place::cpu && has(s.reason, "it is not known how much there is"));
    // two entries of shared memory are the same RAM: they do not add up
    pc.ram_total = 64 * GiB;
    pc.cards     = { other_card("Vulkan", 8 * 1024, true, 8 * 1024), other_card("Vulkan", 8 * 1024, true, 8 * 1024) };
    CHECK(place_parts(pc, row("kiwi"), prof("balanced"), place::gpu, 1).where == place::cpu);
    pc.cards = { other_card("Vulkan", 16 * 1024, true, 16 * 1024), other_card("Vulkan", 16 * 1024, true, 16 * 1024) };
    pc.cards[1].dev_name = "Vulkan1";
    const setup two = place_parts(pc, row("kiwi"), prof("balanced"), place::gpu, 1);
    CHECK(two.where == place::gpu && two.devices == std::vector<std::string>{ "Vulkan0" });
}

// OpenVINO: which card is an environment setting, and it is treated as shared memory even when it is a separate card
static void test_openvino() {
    pc_facts pc = pc_with(64, { other_card("OpenVINO", 48 * 1024, false) });
    pc.cards[0].engine_setting = "GPU.1";
    for (place asked : { place::gpu, place::hybrid }) {
        const setup s = place_parts(pc, row("mango"), prof("balanced"), asked, 1);
        CHECK(s.where == place::gpu && s.shared_card && s.untested_card && !s.no_host && s.backend == "OpenVINO");
        CHECK(s.engine_env.size() == 1 && s.engine_env[0].first == "GGML_OPENVINO_DEVICE" && s.engine_env[0].second == "GPU.1");
    }
    CHECK(place_parts(pc, row("mango"), prof("balanced"), place::cpu, 1).engine_env.empty());
    const setup kiwi = place_parts(pc, row("kiwi"), prof("balanced"), place::gpu, 1);
    CHECK(kiwi.where == place::cpu && kiwi.changed_where && kiwi.engine_env.empty() && has(kiwi.reason, "IQ1_S"));
}

// a card that v1.2.6 knew is there: the others are not looked at by the functions of this file
static void test_untested_cards_are_not_seen() {
    std::vector<card_fact> extra;
    for (const auto & l : NEW_LIBRARIES) {
        extra.push_back(other_card(l, 200 * 1024, l != "ROCm" && l != "SYCL", 200 * 1024));
    }
    extra.push_back(other_card("Vulkan", 200 * 1024, true, 200 * 1024));
    extra.back().dev_name = "Vulkan9";
    for (const auto & cards : std::vector<std::vector<card_fact>>{ { card(12) }, { card(4) }, { card(16, 0, "Vulkan") }, { card(4), card(16, 0, "Vulkan") },
                                                                    { card(12), card(12, 0, "CUDA", 1) } }) {
        for (double ram : { 16, 64 }) {
            const pc_facts before = pc_with(ram, cards);
            pc_facts       after  = before;
            after.cards.insert(after.cards.begin(), extra.begin(), extra.end()); // whatever the order of the list
            CHECK(possible_places(after) == possible_places(before));
            for (const auto & m : models()) {
                for (const char * profile : { "exact", "balanced" }) {
                    for (place w : { place::cpu, place::hybrid, place::gpu }) {
                        for (int context : { DEFAULT_CONTEXT, 131072 }) {
                            const setup a = place_parts(before, m, prof(profile), w, 1, context);
                            const setup b = place_parts(after, m, prof(profile), w, 1, context);
                            CHECK(same_setup(a, b) && !b.untested_card && !b.shared_card && !b.no_host && b.engine_env.empty());
                            CHECK(chat_memory_for(before, m, prof(profile), a, 131072) == chat_memory_for(after, m, prof(profile), b, 131072));
                            const std::vector<setup> x = step_down(before, m, prof(profile), a);
                            const std::vector<setup> y = step_down(after, m, prof(profile), b);
                            CHECK(x.size() == y.size());
                            for (size_t i = 0; i < x.size() && i < y.size(); ++i) {
                                CHECK(same_setup(x[i], y[i]) && !y[i].untested_card);
                            }
                        }
                    }
                }
            }
        }
    }
}

// a start on an untested card that failed: the processor at once, never a step to another card
static void test_step_down_untested() {
    int seen = 0;
    for (const auto & library : { std::string("Vulkan"), std::string("ROCm"), std::string("SYCL"), std::string("Metal"), std::string("OpenCL"), std::string("OpenVINO") }) {
        for (const bool shared : { false, true }) {
            if (library == "Vulkan" && !shared) {
                continue; // v1.2.6 knew it
            }
            for (int gb : { 8, 48 }) {
                for (place w : { place::hybrid, place::gpu }) {
                    for (int bits : { 0, 4 }) {
                        for (const bool with_nvidia : { false, true }) {
                            pc_facts    pc = pc_with(64, { other_card(library, gb * 1024, shared) });
                            const setup s  = place_parts(pc, row("mango"), prof("balanced"), w, 2, 32768, bits);
                            if (s.where == place::cpu) {
                                continue;
                            }
                            ++seen;
                            if (with_nvidia) {
                                pc.cards.push_back(card(12)); // also not another card
                            }
                            const std::vector<setup> steps = step_down(pc, row("mango"), prof("balanced"), s);
                            CHECK(steps.size() == 1 && steps[0].where == place::cpu && steps[0].backend == "CPU" && steps[0].changed_where);
                            CHECK(steps[0].devices.empty() && !steps[0].untested_card && !steps[0].shared_card && !steps[0].no_host && steps[0].engine_env.empty());
                            CHECK(steps[0].chats == 2 && steps[0].context == 32768 && steps[0].chat_bits == 4 && steps[0].chat_bits_typed == (bits == 4));
                            CHECK(steps[0].reason.find("This time the processor does the work. ") == 0);
                        }
                    }
                }
            }
        }
    }
    CHECK(seen > 20);
    // a chat that forgets keeps its two numbers, and the second place of --chats auto goes
    const pc_facts pc = pc_with(64, { other_card("ROCm", 24 * 1024, false) });
    setup          s  = place_forgetting(pc, row("cherry"), prof("balanced"), place::gpu, 2, 16384, 262144);
    s.places          = 2;
    CHECK(s.where == place::gpu && s.untested_card);
    const std::vector<setup> steps = step_down(pc, row("cherry"), prof("balanced"), s);
    CHECK(steps.size() == 1 && steps[0].chat_memory == 16384 && steps[0].chat_length == 262144 && steps[0].places == 1 && steps[0].chats == 1);
}

static void test_places_of_untested_cards() {
    using places = std::vector<place>;
    const places cpu = { place::cpu }, no_split = { place::cpu, place::gpu }, all = { place::cpu, place::hybrid, place::gpu };
    const auto at = [](const std::vector<card_fact> & cards) { return possible_places(pc_with(32, cards)); };
    CHECK(at({}) == cpu && at({ card(8) }) == all && at({ card(8, 0, "Vulkan") }) == all);
    CHECK(at({ other_card("Metal", 20000, true) }) == no_split && at({ other_card("Vulkan", 20000, true) }) == no_split);
    CHECK(at({ other_card("OpenCL", 20000, true) }) == no_split && at({ other_card("SYCL", 20000, true) }) == no_split);
    CHECK(at({ other_card("ROCm", 20000, false) }) == all && at({ other_card("SYCL", 20000, false) }) == all);
    CHECK(at({ other_card("Vulkan", 20000, true), other_card("ROCm", 20000, false) }) == all);
    CHECK(at({ other_card("Vulkan", 20000, true), card(8) }) == all);
    // planned only when it is asked for by name
    CHECK(at({ other_card("OpenVINO", 20000, true) }) == cpu);
    card_fact broken = other_card("Metal", 20000, true);
    broken.usable    = false;
    CHECK(at({ broken }) == cpu);
}

int main(int argc, char **) {
    all_later_defaults_off();
    test_usual_chat_length();
    test_chat_length();
    test_chat_memory();
    test_chat_bits();
    test_ladder();
    test_ladder_by_hand();
    test_chats_share_the_ladder();
    test_reference_cards();
    test_reference_ram();
    test_end_of_a_reply();
    test_saved_states();
    test_long_chat_on_a_large_card();
    test_page_file();
    test_longest_chat();
    test_fits_at_4_bit();
    test_chat_memory_for();
    test_place_forgetting();
    test_second_place();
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
    test_other_card_4_bit();
    test_other_library_own_memory();
    test_shared_memory();
    test_shared_memory_chats();
    test_openvino();
    test_untested_cards_are_not_seen();
    test_step_down_untested();
    test_places_of_untested_cards();
    if (argc > 1) {
        print_examples();
    }
    return test_summary("test-aidev-plan-place");
}
