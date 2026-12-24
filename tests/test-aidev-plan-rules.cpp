// v1.2.4 tests: words per step, threads, profile, expected speed, list order (common/aidev-plan-rules.cpp)
// standalone build (no CMake tree needed), from the repository root:
//   compile this file together with the plan's .cpp files (common/aidev-plan-*.cpp) and the launcher's pure
//   .cpp files (tools/aidevgen-launcher/launcher-*.cpp except launcher-main.cpp), with -I common -I tests
//
// the setups are made by hand here, so these tests do not depend on the placement (aidev-plan-place.cpp). the
// tests of make_plan hold for any correct placement; the last block needs the real one and is skipped without it.

#include "aidev-plan.h"

#include "aidev-plan-test.h"

#include <algorithm>
#include <cmath>
#include <set>

using namespace aidev_plan;

static const model_row &   M(const char * id)   { return *find_model(id); }
static const profile_row & P(const char * name) { return *find_profile(name); }

//
// PCs and setups by hand
//

// the PC everything was measured on: Ryzen 5900X, 64 GB RAM, RTX 3060 12 GB
static pc_facts test_pc() {
    pc_facts pc;
    pc.ram_total        = 64 * GiB - 100 * MiB;
    pc.ram_free         = 50 * GiB;
    pc.cores            = 12;
    pc.logical          = 24;
    pc.model_drive      = drive_kind::ssd;
    pc.drive_read_mib_s = 1010;
    pc.drive_free       = 500 * GiB;
    pc.card_probe       = probe_state::ok;
    card_fact c;
    c.backend       = "CUDA";
    c.dev_name      = "CUDA0";
    c.description   = "NVIDIA GeForce RTX 3060";
    c.mem_total     = 12 * GiB;
    c.mem_free      = 12 * GiB - 860 * MiB;
    c.vendor        = "nvidia";
    c.nvidia_series = 30;
    pc.cards = { c };
    return pc;
}

static pc_facts no_card(int ram_gb, int cores, int logical) {
    pc_facts pc = test_pc();
    pc.cards.clear();
    pc.ram_total = ram_gb * GiB - 200 * MiB;
    pc.ram_free  = pc.ram_total * 3 / 4;
    pc.cores     = cores;
    pc.logical   = logical;
    pc.drive_read_mib_s = 0;
    return pc;
}

static setup cpu_setup(const char * model, const char * profile, int chats = 1) {
    setup s;
    s.model   = model;
    s.where   = place::cpu;
    s.profile = profile;
    s.chats   = chats;
    return s;
}

static setup card_setup(const char * model, const char * profile, int cache_mib, int chats = 1, const char * backend = "CUDA") {
    setup s = cpu_setup(model, profile, chats);
    s.where                 = place::hybrid;
    s.backend               = backend;
    s.devices               = { std::string(backend) + "0" };
    s.every_word_on_card    = true;
    s.guess_experts_on_card = s.backend == "CUDA";
    s.card_cache_mib        = cache_mib;
    s.from_card             = usage_share((double) cache_mib / M(model).experts_mib);
    s.from_ram              = 1 - s.from_card;
    return s;
}

static void set_from_ssd(setup & s, double share) {
    s.from_ssd = share;
    s.from_ram = 1 - s.from_card - share;
}

static setup ruled(setup s, const pc_facts & pc, int hand_threads = 0) {
    apply_rules(s, pc, M(s.model.c_str()), P(s.profile.c_str()), hand_threads);
    return s;
}

static double est(const setup & s, const pc_facts & pc) {
    return estimate_tok_s(s, pc, M(s.model.c_str()), P(s.profile.c_str()));
}

// the estimate is within `part` of a measured speed; prints the two when it is not
static bool near(double got, double measured, double part) {
    const bool ok = std::fabs(got - measured) <= part * measured;
    if (!ok) {
        fprintf(stderr, "FAILED estimate %.1f, measured %.1f\n", got, measured);
    }
    return ok;
}

//
// words per step
//

static void test_words_per_step() {
    const pc_facts pc = test_pc();

    // at most 8 words, with room for all of them in the cache and without a cache at all
    const int chats[]  = { 1, 2, 4, 8 };
    const int expect[] = { 3, 3, 1, 0 };
    for (int i = 0; i < 4; ++i) {
        CHECK(ruled(cpu_setup("durian", "balanced", chats[i]), pc).guesses == expect[i]);
        CHECK(ruled(card_setup("durian", "exact", 7056, chats[i]), pc).guesses == expect[i]);
        setup all = card_setup("kiwi", "exact", 0, chats[i]);
        all.where           = place::gpu;
        all.experts_on_card = true;
        CHECK(ruled(all, pc).guesses == expect[i]);
    }
    CHECK(ruled(cpu_setup("durian", "exact", 3), pc).guesses == 1);
    CHECK(ruled(cpu_setup("durian", "exact", 5), pc).guesses == 0);

    // they must fit the cache. Durian with exact: 384 MiB for one word. the best guesses as measured: 1 at 1000
    // MiB, 3 at 1644, 2000 and 5000
    CHECK(experts_per_word_mib(M("durian"), P("exact")) == 384);
    CHECK(ruled(card_setup("durian", "exact", 1000), pc).guesses == 1);
    CHECK(ruled(card_setup("durian", "exact", 1535), pc).guesses == 2);
    CHECK(ruled(card_setup("durian", "exact", 1536), pc).guesses == 3);
    CHECK(ruled(card_setup("durian", "exact", 1644), pc).guesses == 3);
    CHECK(ruled(card_setup("durian", "exact", 2000), pc).guesses == 3);
    CHECK(ruled(card_setup("durian", "exact", 5000), pc).guesses == 3);
    CHECK(ruled(card_setup("durian", "exact", 5000, 2), pc).guesses == 3);
    CHECK(ruled(card_setup("durian", "exact", 2000, 2), pc).guesses == 1);
    CHECK(ruled(card_setup("durian", "exact", 1000, 4), pc).guesses == 0);

    // Mango with exact: 600 MiB for one word
    CHECK(experts_per_word_mib(M("mango"), P("exact")) == 600);
    CHECK(ruled(card_setup("mango", "exact", 1000), pc).guesses == 0);
    CHECK(ruled(card_setup("mango", "exact", 1644), pc).guesses == 1);
    CHECK(ruled(card_setup("mango", "exact", 2000), pc).guesses == 2);
    CHECK(ruled(card_setup("mango", "exact", 5000), pc).guesses == 3);
    // a profile with fewer experts fits more words into the same cache
    CHECK(ruled(card_setup("mango", "balanced", 1000), pc).guesses == 1);

    // a guess has a price when experts come from the drive (test PC: 1 GB/s)
    setup s = cpu_setup("durian", "exact");
    set_from_ssd(s, 0.002);
    CHECK(ruled(s, pc).guesses == 3);
    set_from_ssd(s, 0.01);
    CHECK(ruled(s, pc).guesses == 1);
    set_from_ssd(s, 0.05);
    CHECK(ruled(s, pc).guesses == 0);
    // the same share costs more on a hard disk, and an unknown drive is not trusted to be a fast one
    pc_facts slow = pc;
    slow.model_drive = drive_kind::hdd;
    set_from_ssd(s, 0.002);
    CHECK(ruled(s, slow).guesses == 0);
    slow.model_drive      = drive_kind::unknown;
    slow.drive_read_mib_s = 0;
    CHECK(ruled(s, slow).guesses == 3);
    set_from_ssd(s, 0.004);
    CHECK(ruled(s, slow).guesses == 1);
    // the smallest limit wins: the price never raises what the cache or the chats allow
    setup c = card_setup("mango", "exact", 1000);
    set_from_ssd(c, 0.01);
    CHECK(ruled(c, pc).guesses == 0);

    // guessing fields go together
    s = ruled(cpu_setup("durian", "balanced"), pc);
    CHECK_EQ_STR(s.spec_type, "draft-mtp");
    CHECK(s.use_helper);
    s = ruled(card_setup("durian", "exact", 5000), pc);
    CHECK_EQ_STR(s.spec_type, "draft-mtp,ngram-mod");
    CHECK(s.use_helper);
    s = ruled(card_setup("cherry", "balanced", 5000, 1, "Vulkan"), pc);
    CHECK_EQ_STR(s.spec_type, "draft-mtp,ngram-mod");
    s = ruled(cpu_setup("ternberry", "balanced"), pc); // no helper file: the better head is in the model
    CHECK(s.guesses == 3);
    CHECK(!s.use_helper);
    s = ruled(cpu_setup("durian", "balanced", 8), pc);
    CHECK_EQ_STR(s.spec_type, "");
    CHECK(!s.use_helper);
}

//
// threads
//

static void test_threads() {
    const pc_facts pc = test_pc();

    // CPU: all real cores, at least 4, nothing else passed
    setup s = ruled(cpu_setup("durian", "balanced"), pc);
    CHECK(s.threads == 12);
    CHECK(s.threads_batch == 0);
    CHECK_EQ_STR(s.cpu_mask_batch, "");
    CHECK(!s.poll0);
    CHECK(ruled(cpu_setup("durian", "balanced", 4), pc).threads == 12); // the chats share them
    CHECK(ruled(cpu_setup("kiwi", "balanced"), no_card(16, 2, 4)).threads == 4);
    CHECK(ruled(cpu_setup("kiwi", "balanced"), no_card(16, 4, 8)).threads == 4);
    CHECK(ruled(cpu_setup("kiwi", "balanced"), no_card(16, 0, 16)).threads == 8); // cores unknown
    CHECK(ruled(cpu_setup("kiwi", "balanced"), no_card(16, 0, 0)).threads == 4);

    // an NVIDIA card that does the work: more reply threads only wait
    s = ruled(card_setup("cherry", "exact", 7056), pc);
    CHECK(s.threads == 1);
    CHECK(s.threads_batch == 8);
    CHECK(s.poll0);
    // Vulkan as before: like the CPU
    s = ruled(card_setup("cherry", "balanced", 5000, 1, "Vulkan"), pc);
    CHECK(s.threads == 12);
    CHECK(s.threads_batch == 0);
    CHECK(!s.poll0);
    // no room for a cache: the CPU computes the experts
    s = ruled(card_setup("durian", "balanced", 0), pc);
    CHECK(s.threads == 12);
    CHECK(!s.poll0);

    // the CPU computes a share: up to 6, and two CPUs stay free for the card
    setup share = card_setup("durian", "exact", 1000);
    share.cpu_share = 0.25;
    s = ruled(share, pc);
    CHECK(s.threads == 6);
    CHECK(s.threads_batch == 6);
    pc_facts four = pc;
    four.cores   = 4;
    four.logical = 8;
    s = ruled(share, four);
    CHECK(s.threads == 4);
    CHECK(s.threads_batch == 4);
    four.logical = 4;
    s = ruled(share, four);
    CHECK(s.threads == 2);
    CHECK(s.threads_batch == 2);
    s = ruled(card_setup("cherry", "exact", 5000), four);
    CHECK(s.threads == 1);
    CHECK(s.threads_batch == 4);
    four.cores   = 2;
    four.logical = 2;
    CHECK(ruled(share, four).threads == 1);

    // hybrid CPU: prompts on the fast cores, when there are at least 4
    pc_facts mixed = pc;
    mixed.cores          = 14;
    mixed.logical        = 20;
    mixed.perf_cores     = 6;
    mixed.perf_core_mask = "0xfff";
    s = ruled(cpu_setup("mango", "balanced"), mixed);
    CHECK(s.threads == 14);
    CHECK(s.threads_batch == 6);
    CHECK_EQ_STR(s.cpu_mask_batch, "0xfff");
    s = ruled(card_setup("cherry", "exact", 5000), mixed);
    CHECK(s.threads == 1);
    CHECK(s.threads_batch == 6);
    CHECK_EQ_STR(s.cpu_mask_batch, "0xfff");
    mixed.perf_cores = 2;
    s = ruled(cpu_setup("mango", "balanced"), mixed);
    CHECK(s.threads_batch == 0);
    CHECK_EQ_STR(s.cpu_mask_batch, "");

    // a hand value always wins, for prompts too (as --threads did before)
    mixed.perf_cores = 6;
    s = ruled(cpu_setup("mango", "balanced"), mixed, 3);
    CHECK(s.threads == 3);
    CHECK(s.threads_batch == 0);
    CHECK_EQ_STR(s.cpu_mask_batch, "");
    s = ruled(card_setup("cherry", "exact", 5000), pc, 5);
    CHECK(s.threads == 5);
    CHECK(s.threads_batch == 0);
    s = ruled(share, pc, 20);
    CHECK(s.threads == 20);
}

static void test_profile() {
    CHECK_EQ_STR(recommended_profile(card_setup("cherry", "exact", 5000)), "exact");
    setup all = card_setup("kiwi", "balanced", 0);
    all.where           = place::gpu;
    all.experts_on_card = true;
    CHECK_EQ_STR(recommended_profile(all), "exact");
    CHECK_EQ_STR(recommended_profile(card_setup("cherry", "exact", 5000, 1, "Vulkan")), "balanced");
    CHECK_EQ_STR(recommended_profile(cpu_setup("mango", "exact")), "balanced");
    // an NVIDIA card with no room for a cache: the CPU computes the experts
    CHECK_EQ_STR(recommended_profile(card_setup("durian", "exact", 0)), "balanced");
}

//
// expected speed
//

static void test_estimate_test_pc() {
    const pc_facts pc = test_pc();
    const double   in = 0.15;

    // measured with the launcher's own speed test on the test PC (three chat prompts, the middle one counts),
    // package of v1.2.4. one such test differs from the next by up to 7%

    // on the CPU
    const double cpu_exact = est(ruled(cpu_setup("durian", "exact"), pc), pc);
    CHECK(near(cpu_exact, 20.4, in));
    CHECK(near(est(ruled(cpu_setup("durian", "exact_fast"), pc), pc), 24.0, in));
    CHECK(near(est(ruled(cpu_setup("durian", "balanced"), pc), pc),   28.1, in));
    CHECK(near(est(ruled(cpu_setup("kiwi", "balanced"), pc), pc),      31.6, in));
    CHECK(near(est(ruled(cpu_setup("ternberry", "balanced"), pc), pc), 26.0, in));
    CHECK(near(est(ruled(cpu_setup("mango", "balanced"), pc), pc),     24.5, in));
    CHECK(near(est(ruled(cpu_setup("cherry", "balanced"), pc), pc),    17.6, in));

    // Durian on the card, by cache size. at 1000 MiB the rule picks one guess
    const struct { int cache; double tok_s; } card[] = {
        { 7828, 69.8 }, { 3568, 67.0 }, { 2000, 62.9 }, { 1644, 60.4 }, { 1000, 51.9 },
    };
    for (const auto & c : card) {
        CHECK(near(est(ruled(card_setup("durian", "exact", c.cache), pc), pc), c.tok_s, in));
    }
    // other numbers of guesses than the rule picks
    setup s = ruled(card_setup("durian", "exact", 1000), pc);
    CHECK(s.guesses == 1);
    s.guesses = 3;
    CHECK(near(est(s, pc), 43.5, in));
    s.guesses = 2;
    CHECK(near(est(s, pc), 44.9, in));
    s = ruled(card_setup("durian", "exact", 2000), pc);
    s.guesses = 1;
    CHECK(near(est(s, pc), 61.0, in));

    // the other models on the card: the same rules, only the row differs. Cherry: 61.5 to 70.5 in six tests
    CHECK(near(est(ruled(card_setup("kiwi", "exact", 7056), pc), pc),      74.8, in));
    CHECK(near(est(ruled(card_setup("mango", "exact", 7698), pc), pc),     67.7, in));
    CHECK(near(est(ruled(card_setup("cherry", "exact", 6661), pc), pc),    66.0, in));
    CHECK(near(est(ruled(card_setup("ternberry", "exact", 7840), pc), pc), 52.6, in));
    CHECK(near(est(ruled(card_setup("mango", "exact", 2000), pc), pc),     46.6, in)); // two guesses
    CHECK(near(est(ruled(card_setup("mango", "exact", 1620), pc), pc),     42.4, in)); // one guess
    setup all = card_setup("kiwi", "exact", 0);
    all.where           = place::gpu;
    all.experts_on_card = true;
    CHECK(near(est(ruled(all, pc), pc), 78.7, in));

    // measured earlier with the benchmark prompts of the release. many guesses are right there, so every setup
    // is faster than in the speed test (Durian on the card 102 against 70, on the CPU with exact 27.5 against
    // 20.4): only what one setup is against another is taken from these
    // the CPU computes a quarter (1000 MiB): 45.3 against 58 with the card alone
    s = card_setup("durian", "exact", 1000);
    s.cpu_share = 0.25;
    CHECK(near(est(ruled(s, pc), pc) / est(ruled(card_setup("durian", "exact", 1000), pc), pc), 45.3 / 58, in));

    // no room for a cache: about CPU speed, 24 against 27.5
    s = ruled(card_setup("durian", "exact", 0), pc);
    CHECK(near(est(s, pc) / cpu_exact, 24 / 27.5, in));
    CHECK(est(s, pc) < est(ruled(cpu_setup("durian", "balanced"), pc), pc));

    // experts held to 10.6 GiB of RAM, old guessing head, no real drive reads: 17 against 27.5
    s = cpu_setup("durian", "exact");
    s.model_mapped = true;
    s.ram_tier     = true;
    set_from_ssd(s, 1 - usage_share(10.62 * 1024 / M("durian").experts_mib));
    s = ruled(s, pc);
    CHECK(s.guesses == 3);
    s.use_helper = false;
    CHECK(near(est(s, pc) / cpu_exact, 17 / 27.5, in));

    // Mango through Vulkan against CUDA: 44.2 against 87.9
    CHECK(near(est(ruled(card_setup("mango", "exact", 6748, 1, "Vulkan"), pc), pc) /
               est(ruled(card_setup("mango", "exact", 7056), pc), pc), 44.2 / 87.9, in));
    // Ternberry with exact on the CPU against Durian: 24.3 against 27.5
    CHECK(near(est(ruled(cpu_setup("ternberry", "exact"), pc), pc) / cpu_exact, 24.3 / 27.5, in));

    // several chats, all together: 1 chat 83.2, 4 chats 69.9 on the card; 23.8, 28.3, 26.6 on the CPU
    const double card1 = est(ruled(card_setup("durian", "exact", 5000), pc), pc);
    const double cpu1  = est(ruled(cpu_setup("durian", "exact"), pc), pc);
    CHECK(near(est(ruled(card_setup("durian", "exact", 5000, 2), pc), pc) / card1, 82.9 / 83.2, in));
    CHECK(near(est(ruled(card_setup("durian", "exact", 5000, 4), pc), pc) / card1, 69.9 / 83.2, in));
    CHECK(near(est(ruled(cpu_setup("durian", "exact", 2), pc), pc) / cpu1, 28.3 / 23.8, in));
    CHECK(near(est(ruled(cpu_setup("durian", "exact", 4), pc), pc) / cpu1, 26.6 / 23.8, in));
}

static void test_estimate_other_pcs() {
    // the one real small PC: 16 GB RAM, 4 cores, no card, SSD of unknown speed, Durian. about 9 GiB are left for
    // experts there (computed). off by less than 2 times
    const pc_facts small = no_card(16, 4, 4);
    const struct { const char * profile; double tok_s; } real[] = {
        { "exact", 3.5 }, { "balanced", 5.2 }, { "turbo_plus", 10.2 },
    };
    double last = 0;
    for (const auto & t : real) {
        setup s = cpu_setup("durian", t.profile);
        s.model_mapped = true;
        s.ram_tier     = true;
        set_from_ssd(s, 1 - usage_share(9.0 * 1024 / M("durian").experts_mib));
        s = ruled(s, small);
        CHECK(s.guesses == 0); // guessing made it slower there
        const double e = est(s, small);
        printf("real 16 GB PC, %s: estimate %.1f, measured %.1f tok/s\n", t.profile, e, t.tok_s);
        CHECK(e < 2 * t.tok_s && e > t.tok_s / 2);
        CHECK(e > last); // fewer experts, faster
        last = e;
    }

    // more cores never slower, nothing gained above 8
    const setup k = cpu_setup("kiwi", "balanced");
    CHECK(est(ruled(k, no_card(32, 4, 8)), no_card(32, 4, 8)) < est(ruled(k, no_card(32, 6, 12)), no_card(32, 6, 12)));
    CHECK(est(ruled(k, no_card(32, 8, 16)), no_card(32, 8, 16)) == est(ruled(k, no_card(32, 16, 32)), no_card(32, 16, 32)));

    // a faster drive helps only when something is read from it
    pc_facts fast = small;
    fast.drive_read_mib_s = 3000;
    setup s = cpu_setup("mango", "balanced");
    CHECK(est(s, fast) == est(s, small));
    set_from_ssd(s, 0.1);
    CHECK(est(s, fast) > est(s, small));
    pc_facts disk = fast;
    disk.model_drive = drive_kind::hdd;
    CHECK(est(s, disk) < est(s, small));

    // an older card is not promised the speed of ours, a newer one is not promised more
    pc_facts pc = test_pc();
    const setup  c    = ruled(card_setup("cherry", "exact", 5000), pc);
    const double ours = est(c, pc);
    pc.cards[0].nvidia_series = 10;
    CHECK(est(c, pc) < ours);
    pc.cards[0].nvidia_series = 50;
    CHECK(est(c, pc) == ours);

    // nothing known about the CPU: no estimate where it computes
    CHECK(est(cpu_setup("mango", "balanced"), no_card(16, 0, 0)) == 0);
}

//
// make_plan, for any correct placement
//

static void check_plan(const pc_facts & pc, const user_choice & fixed) {
    const plan_result r = make_plan(pc, fixed);
    CHECK(!r.setups.empty());
    CHECK(r.recommended == 0);
    std::set<std::string> seen;
    for (size_t i = 0; i < r.setups.size(); ++i) {
        const setup & s = r.setups[i];
        CHECK(find_model(s.model) != nullptr && find_profile(s.profile) != nullptr);
        CHECK(fixed.model.empty() || s.model == find_model(fixed.model)->id);
        CHECK(fixed.profile.empty() || s.profile == fixed.profile);
        CHECK(!fixed.profile.empty() || s.profile == "exact" || s.profile == "balanced");
        CHECK(fixed.where == place::any || s.where == fixed.where || s.changed_where);
        CHECK(s.where != place::any);
        CHECK(s.chats == std::max(1, fixed.chats));
        CHECK(s.chats * (1 + s.guesses) <= MAX_WORDS_PER_STEP);
        CHECK(fixed.threads == 0 || s.threads == fixed.threads);
        CHECK(s.threads >= 1);
        CHECK(s.est_tok_s >= 0);
        CHECK(seen.insert(s.model + "/" + place_name(s.where) + "/" + s.profile).second); // no row twice
        if (i >= 2) { // after the recommended one: by answer, then by speed
            const setup & b = r.setups[i - 1];
            CHECK(b.ans < s.ans || (b.ans == s.ans && b.est_tok_s >= s.est_tok_s));
        }
    }
    if (!r.setups.empty() && fixed.model.empty()) {
        const setup & rec = r.setups[0];
        CHECK(find_model(rec.model)->auto_pick);
        for (const auto & s : r.setups) { // nothing better was passed over
            CHECK(!find_model(s.model)->auto_pick || s.ans >= rec.ans);
        }
        std::set<std::string> m;
        for (const auto & s : r.setups) {
            m.insert(s.model);
        }
        CHECK(m.size() == models().size()); // no model is left out
    }
}

static void test_make_plan() {
    pc_facts small_card = no_card(8, 4, 8);
    small_card.cards = test_pc().cards;
    small_card.cards[0].mem_total = 2 * GiB;
    small_card.cards[0].mem_free  = 2 * GiB - 860 * MiB;
    pc_facts nothing_known;

    const pc_facts pcs[] = { test_pc(), no_card(16, 4, 8), no_card(32, 8, 16), no_card(8, 4, 4), small_card, nothing_known };
    for (const auto & pc : pcs) {
        user_choice c;
        check_plan(pc, c);
        for (const auto & m : models()) {
            c = user_choice();
            c.model = m.id;
            check_plan(pc, c);
            for (place w : { place::cpu, place::gpu, place::hybrid }) {
                c.where = w;
                check_plan(pc, c);
            }
        }
        c = user_choice();
        for (int chats : { 1, 2, 4, 8 }) {
            c.chats = chats;
            check_plan(pc, c);
        }
        c = user_choice();
        c.profile = "turbo";
        c.threads = 3;
        check_plan(pc, c);
        c.model   = "Durian"; // names work like ids
        c.where   = place::cpu;
        c.chats   = 2;
        check_plan(pc, c);
        CHECK(make_plan(pc, c).setups.size() == 1);
    }

    // unknown names: the caller checks first, here it is just empty
    user_choice bad;
    bad.model = "banana";
    CHECK(make_plan(test_pc(), bad).setups.empty());
    CHECK(make_plan(test_pc(), bad).recommended == -1);
    bad = user_choice();
    bad.profile = "fastest";
    CHECK(make_plan(test_pc(), bad).setups.empty());

    // Durian is not recommended by itself, but it is when it was asked for
    user_choice durian;
    durian.model = "durian";
    const plan_result r = make_plan(test_pc(), durian);
    CHECK(!r.setups.empty() && r.setups[0].model == "durian");
}

// a place the person fixed decides the recommendation: a setup that had to run elsewhere is not picked
static void test_fixed_place() {
    pc_facts pc = test_pc();
    pc.cards[0].mem_free = 11469 * MiB; // about 11.2 GiB free, 64 GB RAM
    user_choice gpu;
    gpu.where = place::gpu;
    const plan_result r = make_plan(pc, gpu);
    CHECK(!r.setups.empty() && r.setups[0].model == "kiwi" && r.setups[0].where == place::gpu && !r.setups[0].changed_where);
    // larger models run only as hybrid there: they are listed, not recommended
    CHECK(std::any_of(r.setups.begin(), r.setups.end(), [](const setup & s) { return s.changed_where; }));

    // no card at all: every setup had to move, and one is still recommended
    const plan_result moved = make_plan(no_card(32, 8, 16), gpu);
    CHECK(moved.recommended == 0 && !moved.setups.empty() && moved.setups[0].changed_where && moved.setups[0].where == place::cpu);

    // the one setup that could stay on the card has no room on the drive: one that runs is recommended
    pc.downloads_known = true;
    pc.downloaded      = { "cherry" };
    pc.drive_free      = 1 * GiB;
    const plan_result full = make_plan(pc, gpu);
    CHECK(!full.setups.empty() && full.setups[0].model == "cherry" && full.setups[0].ans != answer::cannot_run);
}

// the results the design expects on four PCs. needs the real placement
static void test_expected_picks() {
    if (full_speed_need(test_pc(), M("mango"), P("exact"), place::cpu, 1, true).ram == 0) {
        printf("expected picks: skipped, aidev-plan-place.cpp is the placeholder\n");
        return;
    }
    const auto show = [](const char * pc, const plan_result & r) {
        for (const auto & s : r.setups) {
            printf("%s: %-9s %-6s %-8s cache %5d ssd %.4f guesses %d answer %d est %.1f\n", pc, s.model.c_str(), place_name(s.where),
                   s.profile.c_str(), s.card_cache_mib, s.from_ssd, s.guesses, (int) s.ans, s.est_tok_s);
        }
    };

    plan_result r = make_plan(test_pc(), user_choice());
    show("64 GB, 12 GB card", r);
    CHECK_EQ_STR(r.setups[0].model, "cherry");
    CHECK(r.setups[0].where == place::hybrid);
    CHECK_EQ_STR(r.setups[0].profile, "exact");
    CHECK(r.setups[0].ans == answer::full_speed);

    r = make_plan(no_card(16, 4, 8), user_choice());
    show("16 GB, no card", r);
    CHECK_EQ_STR(r.setups[0].model, "kiwi");
    CHECK(r.setups[0].where == place::cpu);
    CHECK_EQ_STR(r.setups[0].profile, "balanced");

    r = make_plan(no_card(32, 8, 16), user_choice());
    show("32 GB, no card", r);
    CHECK_EQ_STR(r.setups[0].model, "mango");
    CHECK(r.setups[0].where == place::cpu);
    CHECK_EQ_STR(r.setups[0].profile, "balanced");
    CHECK(r.setups[0].ans == answer::full_speed);

    pc_facts pc = no_card(8, 4, 8);
    pc.cards = test_pc().cards;
    pc.cards[0].mem_total = 2 * GiB;
    pc.cards[0].mem_free  = 2 * GiB - 860 * MiB;
    r = make_plan(pc, user_choice());
    show("8 GB, 2 GB card", r);
    CHECK(!r.setups.empty());
    CHECK_EQ_STR(r.setups[0].model, "kiwi");
    CHECK(r.setups[0].ans == answer::slower);
}

// estimates that are close do not decide: inside one model the place with the better quality wins when it is as fast
// as the fastest (within 15%), and it loses when it is clearly slower. needs the real placement
static void test_close_speeds() {
    if (full_speed_need(test_pc(), M("mango"), P("exact"), place::cpu, 1, true).ram == 0) {
        printf("close speeds: skipped, aidev-plan-place.cpp is the placeholder\n");
        return;
    }
    const auto row = [](const plan_result & r, const char * model, place w) -> const setup * {
        for (const auto & s : r.setups) {
            if (s.model == model && s.where == w) {
                return &s;
            }
        }
        return nullptr;
    };
    // a slow 6 GB card (GTX 16 series, rated 2 times slower than the test card) next to 12 fast cores
    pc_facts pc = test_pc();
    pc.cards[0].description   = "NVIDIA GeForce GTX 1660";
    pc.cards[0].nvidia_series = 16;
    pc.cards[0].mem_total     = 6 * GiB;
    pc.cards[0].mem_free      = 5700 * MiB;

    user_choice mango;
    mango.model = "mango";
    plan_result r = make_plan(pc, mango);
    const setup * card = row(r, "mango", place::hybrid);
    const setup * cpu  = row(r, "mango", place::cpu);
    CHECK(card != nullptr && cpu != nullptr);
    if (card != nullptr && cpu != nullptr) {
        printf("close speeds: mango hybrid %s %.1f, cpu %s %.1f\n", card->profile.c_str(), card->est_tok_s, cpu->profile.c_str(), cpu->est_tok_s);
        // the case this test is for: the CPU is rated faster, but by less than 15%
        CHECK(cpu->est_tok_s > card->est_tok_s && card->est_tok_s >= cpu->est_tok_s * 0.85);
        CHECK_EQ_STR(card->profile, "exact");
        CHECK_EQ_STR(cpu->profile, "balanced");
        CHECK(r.setups[0].where == place::hybrid);
        CHECK_EQ_STR(r.setups[0].profile, "exact");
    }
    // nothing fixed: the same row wins over a model that is a bit faster with the lower quality
    r = make_plan(pc, user_choice());
    CHECK_EQ_STR(r.setups[0].model, "mango");
    CHECK(r.setups[0].where == place::hybrid);
    CHECK_EQ_STR(r.setups[0].profile, "exact");
    // a fixed place or profile is not touched by this
    user_choice on_cpu = mango;
    on_cpu.where = place::cpu;
    CHECK(make_plan(pc, on_cpu).setups[0].where == place::cpu);
    user_choice bal = mango;
    bal.profile = "balanced";
    r = make_plan(pc, bal);
    CHECK_EQ_STR(r.setups[0].profile, "balanced");
    for (const auto & s : r.setups) { // same quality everywhere: the fastest
        CHECK(r.setups[0].est_tok_s >= s.est_tok_s);
    }

    // clearly slower is not "as fast": with 2 GB less the card has no cache and the CPU keeps the work
    pc.cards[0].mem_total = 4 * GiB;
    pc.cards[0].mem_free  = 4 * GiB - 400 * MiB;
    r    = make_plan(pc, mango);
    card = row(r, "mango", place::hybrid);
    cpu  = row(r, "mango", place::cpu);
    CHECK(card != nullptr && cpu != nullptr);
    if (card != nullptr && cpu != nullptr) {
        printf("close speeds: 4 GB, mango hybrid %s %.1f, cpu %s %.1f\n", card->profile.c_str(), card->est_tok_s, cpu->profile.c_str(), cpu->est_tok_s);
        CHECK(card->est_tok_s < cpu->est_tok_s * 0.85);
        CHECK(r.setups[0].where == place::cpu);
    }

    // the test PC: nothing changes, each model stays on the card
    for (const auto & m : models()) {
        user_choice c;
        c.model = m.id;
        r = make_plan(test_pc(), c);
        CHECK(r.setups[0].where != place::cpu);
        for (const auto & s : r.setups) {
            CHECK(r.setups[0].est_tok_s >= s.est_tok_s * 0.85);
        }
    }
}

// the chat length (--context) goes through the whole plan. the usual one gives what the plan gave before the option
// existed: the numbers were written down from that version (commit 1dcb7c89). needs the real placement
static void test_chat_length() {
    if (full_speed_need(test_pc(), M("mango"), P("exact"), place::cpu, 1, true).ram == 0) {
        printf("chat length: skipped, aidev-plan-place.cpp is the placeholder\n");
        return;
    }
    pc_facts big = test_pc();
    big.cards[0].mem_free = 11200 * MiB;
    pc_facts small = test_pc();
    small.ram_total          = 16 * GiB - 100 * MiB;
    small.cards[0].mem_total = 6 * GiB;
    small.cards[0].mem_free  = 5244 * MiB;

    struct line { bool small; const char * id; place asked, where; const char * profile; int cache, guesses, ans; double tok_s; };
    const std::vector<line> before = {
        { false, "mango",     place::cpu,    place::cpu,    "balanced", 0,    3, 0, 24.4849 },
        { false, "mango",     place::hybrid, place::hybrid, "exact",    7470, 3, 0, 66.6481 },
        { false, "mango",     place::gpu,    place::hybrid, "exact",    7470, 3, 0, 66.6481 },
        { false, "cherry",    place::cpu,    place::cpu,    "balanced", 0,    3, 0, 18.7445 },
        { false, "cherry",    place::hybrid, place::hybrid, "exact",    6433, 3, 0, 62.8152 },
        { false, "cherry",    place::gpu,    place::hybrid, "exact",    6433, 3, 0, 62.8152 },
        { false, "kiwi",      place::cpu,    place::cpu,    "balanced", 0,    3, 0, 31.2825 },
        { false, "kiwi",      place::hybrid, place::hybrid, "exact",    7056, 3, 0, 72.3463 },
        { false, "kiwi",      place::gpu,    place::gpu,    "exact",    0,    3, 0, 76.1455 },
        { false, "durian",    place::cpu,    place::cpu,    "balanced", 0,    3, 0, 28.1487 },
        { false, "durian",    place::hybrid, place::hybrid, "exact",    7600, 3, 0, 72.4185 },
        { false, "durian",    place::gpu,    place::hybrid, "exact",    7600, 3, 0, 72.4185 },
        { false, "ternberry", place::cpu,    place::cpu,    "balanced", 0,    3, 0, 26.6121 },
        { false, "ternberry", place::hybrid, place::hybrid, "exact",    7612, 3, 0, 52.5663 },
        { false, "ternberry", place::gpu,    place::hybrid, "exact",    7612, 3, 0, 52.5663 },
        { true,  "mango",     place::cpu,    place::cpu,    "balanced", 0,    0, 1, 6.0186 },
        { true,  "mango",     place::hybrid, place::hybrid, "exact",    1514, 0, 1, 8.2956 },
        { true,  "mango",     place::gpu,    place::hybrid, "exact",    1514, 0, 1, 8.2956 },
        { true,  "cherry",    place::cpu,    place::cpu,    "balanced", 0,    0, 1, 5.3971 },
        { true,  "cherry",    place::hybrid, place::hybrid, "balanced", 0,    0, 1, 3.9502 },
        { true,  "cherry",    place::gpu,    place::hybrid, "balanced", 0,    0, 1, 3.9502 },
        { true,  "kiwi",      place::cpu,    place::cpu,    "balanced", 0,    3, 0, 31.2825 },
        { true,  "kiwi",      place::hybrid, place::hybrid, "exact",    1636, 3, 0, 70.9242 },
        { true,  "kiwi",      place::gpu,    place::hybrid, "exact",    1636, 3, 0, 70.9242 },
        { true,  "durian",    place::cpu,    place::cpu,    "balanced", 0,    0, 1, 10.4867 },
        { true,  "durian",    place::hybrid, place::hybrid, "exact",    1644, 0, 1, 22.2221 },
        { true,  "durian",    place::gpu,    place::hybrid, "exact",    1644, 0, 1, 22.2221 },
        { true,  "ternberry", place::cpu,    place::cpu,    "balanced", 0,    3, 1, 18.9718 },
        { true,  "ternberry", place::hybrid, place::hybrid, "exact",    1656, 3, 0, 49.6749 },
        { true,  "ternberry", place::gpu,    place::hybrid, "exact",    1656, 3, 0, 49.6749 },
    };
    for (const auto & t : before) {
        for (int context : { 0, 8192 }) {
            user_choice c;
            c.model   = t.id;
            c.where   = t.asked;
            c.context = context;
            const plan_result r = make_plan(t.small ? small : big, c);
            CHECK(r.setups.size() == 1);
            const setup & s = r.setups[0];
            CHECK(s.context == DEFAULT_CONTEXT && s.where == t.where && s.profile == t.profile && s.card_cache_mib == t.cache);
            CHECK(s.guesses == t.guesses && (int) s.ans == t.ans && std::fabs(s.est_tok_s - t.tok_s) < 0.0001);
            CHECK(!has(s.reason, "chat"));
        }
    }

    const int more = context_mib(65536) - context_mib(8192);
    for (const pc_facts & pc : { big, small, no_card(16, 4, 8), no_card(8, 4, 4) }) {
        user_choice c;
        const plan_result usual = make_plan(pc, c);
        c.context = 8192;
        const plan_result same = make_plan(pc, c);
        CHECK(usual.setups.size() == same.setups.size());
        for (size_t i = 0; i < std::min(usual.setups.size(), same.setups.size()); ++i) {
            const setup & a = usual.setups[i];
            const setup & b = same.setups[i];
            CHECK(a.model == b.model && a.where == b.where && a.profile == b.profile && a.est_tok_s == b.est_tok_s && a.reason == b.reason && a.next == b.next);
        }
        // every length reaches every setup, and it never refuses
        for (int context : { MIN_CONTEXT, 10000, 65536, MAX_CONTEXT }) {
            for (int chats : { 1, 2 }) {
                c         = user_choice();
                c.context = context;
                c.chats   = chats;
                check_plan(pc, c);
                for (const auto & s : make_plan(pc, c).setups) {
                    CHECK(s.context == context && s.chats == chats && s.ans != answer::cannot_run);
                    CHECK(has(s.reason, chats == 1 ? "A chat length of " : "2 chats of "));
                    CHECK(!has(s.reason, "n't fit") && !has(s.reason, "not fit"));
                    CHECK(!has(s.reason, "--") || has(s.reason, "--model ") || has(s.reason, "--where ") || has(s.reason, "--context "));
                    CHECK(s.next.empty() || s.next.compare(0, 17, "aidevgen --model ") == 0);
                }
            }
        }
    }

    // the cache on the card makes room, twice as much for two chats, and the estimate only follows the cache
    for (int chats : { 1, 2 }) {
        user_choice c;
        c.model = "mango";
        c.where = place::hybrid;
        c.chats = chats;
        const setup usual = make_plan(big, c).setups[0];
        c.context = 65536;
        const setup lng = make_plan(big, c).setups[0];
        CHECK(lng.where == place::hybrid && lng.card_cache_mib == usual.card_cache_mib - chats * more);
        CHECK(lng.est_tok_s > 0 && lng.est_tok_s < usual.est_tok_s);
        setup by_hand = usual; // the same cache by hand gives the same estimate: no new term for the chat length
        by_hand.card_cache_mib = lng.card_cache_mib;
        by_hand.from_card      = lng.from_card;
        by_hand.from_ram       = lng.from_ram;
        CHECK(est(ruled(by_hand, big), big) == lng.est_tok_s);
    }
    // the processor: the same speed as long as RAM holds everything
    user_choice c;
    c.model = "kiwi";
    c.where = place::cpu;
    const setup usual = make_plan(big, c).setups[0];
    c.context = 65536;
    const setup lng = make_plan(big, c).setups[0];
    CHECK(lng.est_tok_s == usual.est_tok_s && lng.ram_for_full_speed == usual.ram_for_full_speed + (uint64_t) more * MiB);
    // all of Kiwi was on the card; with the longer chat card and RAM work together
    c.where = place::gpu;
    const setup moved = make_plan(big, c).setups[0];
    CHECK(moved.where == place::hybrid && moved.changed_where && has(moved.reason, "With a chat length of 64k, Kiwi needs a graphics card with 16 GB"));
    // no useful cache is left on the small card: the processor computes the experts, so the profile is the one for it
    c.model = "mango";
    c.where = place::hybrid;
    const setup none = make_plan(small, c).setups[0];
    CHECK(none.where == place::hybrid && none.card_cache_mib == 0 && none.cpu_share == 1);
    CHECK_EQ_STR(none.profile, "balanced");
    // what to type for a faster choice keeps the length that was asked for
    c.where = place::cpu;
    CHECK_EQ_STR(make_plan(no_card(24, 8, 16), c).setups[0].next, "aidevgen --model kiwi --context 64k");
    c.context = 0;
    CHECK_EQ_STR(make_plan(no_card(24, 8, 16), c).setups[0].next, "aidevgen --model kiwi");
    // the option is checked before the plan. a number outside the range is held to it here
    c.context = 5;
    CHECK(make_plan(big, c).setups[0].context == MIN_CONTEXT);
    c.context = MAX_CONTEXT + 1;
    CHECK(make_plan(big, c).setups[0].context == MAX_CONTEXT);

    // the list on the test PC with a long chat
    c = user_choice();
    c.context = 65536;
    for (const auto & s : make_plan(big, c).setups) {
        printf("64k: %-9s %-6s %-8s cache %5d answer %d est %.1f  %s\n", s.model.c_str(), place_name(s.where), s.profile.c_str(),
               s.card_cache_mib, (int) s.ans, s.est_tok_s, s.reason.c_str());
    }
}

int main() {
    test_words_per_step();
    test_threads();
    test_profile();
    test_estimate_test_pc();
    test_estimate_other_pcs();
    test_make_plan();
    test_expected_picks();
    test_close_speeds();
    test_fixed_place();
    test_chat_length();
    return test_summary("test-aidev-plan-rules");
}
