// aidevgen v1.2.5: tests of launcher-measured.cpp and aidev-plan-measured.cpp.

#include "launcher-measured.h"
#include "aidev-plan-test.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

using namespace aidev_plan;
using namespace aidevgen_measured;

//
// the record
//

// the PC of these tests: 64 GB, 12 cores, RTX 3060 12 GB
static hw_info test_hw() {
    hw_info hw;
    hw.ram_bytes      = 64 * GiB - 100 * MiB;
    hw.logical_cores  = 24;
    hw.physical_cores = 12;
    hw_info::gpu g;
    g.backend     = "CUDA";
    g.dev_name    = "CUDA0";
    g.description = "NVIDIA GeForce RTX 3060";
    g.vram_total  = 12 * GiB;
    g.vram_free   = 11 * GiB;
    hw.gpus = { g };
    return hw;
}

static memory_info test_mem() {
    memory_info m;
    m.known           = true;
    m.dimms_populated = 4;
    m.slots           = 4;
    m.rated_mts       = 3600;
    m.running_mts     = 3600;
    return m;
}

static pc_print test_print() { return make_pc_print(test_hw(), test_mem(), true); }

// the same PC when the cards were not looked at (--where cpu)
static pc_print no_look_print() {
    hw_info hw = test_hw();
    hw.gpus.clear();
    return make_pc_print(hw, test_mem(), false);
}

static pc_print other_card_print() {
    hw_info hw = test_hw();
    hw.gpus[0].vram_total = 10 * GiB;
    return make_pc_print(hw, test_mem(), true);
}

static measured_speed row(const char * model, const char * where, const char * profile, double tok_s) {
    measured_speed m;
    m.model   = model;
    m.where   = where;
    m.profile = profile;
    m.tok_s   = tok_s;
    m.threads    = 1;
    m.guesses    = 3;
    m.read_batch = 1024;
    m.est_tok_s  = 10;
    return m;
}

static bool same(const measured_speed & a, const measured_speed & b) {
    return a.model == b.model && a.where == b.where && a.profile == b.profile && a.context == b.context &&
           a.chats == b.chats && a.chat_bits == b.chat_bits && a.threads == b.threads && a.guesses == b.guesses &&
           std::fabs(a.tok_s - b.tok_s) < 0.006 && std::fabs(a.read_tok_s - b.read_tok_s) < 0.006 &&
           a.card_cache_mib == b.card_cache_mib && a.read_batch == b.read_batch && std::fabs(a.est_tok_s - b.est_tok_s) < 0.006;
}

static std::string replaced(std::string text, const std::string & from, const std::string & to) {
    const size_t at = text.find(from);
    CHECK(at != std::string::npos); // a test that replaces nothing tests nothing
    if (at != std::string::npos) {
        text.replace(at, from.size(), to);
    }
    return text;
}

static measured_speed full_row() {
    measured_speed a = row("kiwi", "gpu", "exact", 98.2);
    a.context    = 16384;
    a.chat_bits  = 8;
    a.read_tok_s = 1700.5;
    a.est_tok_s  = 76.1;
    return a;
}

static void test_round_trip() {
    const pc_print       pc   = test_print();
    const measured_speed a    = full_row();
    const std::string    text = add_to_record("", pc, a);

    std::vector<measured_speed> got = read_record(text, pc);
    CHECK(got.size() == 1 && same(got[0], a));
    CHECK(text.rfind(std::string(FIRST_LINE) + "\n", 0) == 0);
    CHECK(text.size() > 4 && text.compare(text.size() - 4, 4, "end\n") == 0);
    CHECK(std::all_of(text.begin(), text.end(), [](unsigned char c) { return c == '\n' || (c >= 0x20 && c <= 0x7E); }));
    CHECK(!has(text, "\\") && !has(text, "/"));  // no local path
    CHECK(!has(text, "RTX"));                    // and no card name is needed

    const measured_speed b = row("mango", "cpu", "balanced", 13.4);
    const std::string    two = add_to_record(text, pc, b);
    got = read_record(two, pc);
    CHECK(got.size() == 2 && same(got[0], a) && same(got[1], b));
    printf("a record as it is written:\n%s", two.c_str());
}

static void test_damaged() {
    const pc_print    pc   = test_print();
    const std::string good = add_to_record("", pc, full_row());
    CHECK(read_record(good, pc).size() == 1);

    const std::vector<std::string> bad = {
        "",
        "hello\n",
        std::string(100000, 'x'),
        replaced(good, "end\n", ""),                        // cut off after a row
        good.substr(0, good.size() / 2),                    // cut off inside a line
        good.substr(0, good.size() - 1),                    // only the last line break is missing
        good + "setup\n",                                   // something after the end
        replaced(good, "pc ram=", "pz ram="),
        replaced(good, "cards ", "kards "),
        replaced(good, "setup ", "setups "),
        replaced(good, "tok_s=98.20", "tok_s=abc"),
        replaced(good, "tok_s=98.20", "tok_s=98.20x"),
        replaced(good, "tok_s=98.20", "tok_s="),
        replaced(good, "tok_s=98.20", "tok_s=-1"),
        replaced(good, "tok_s=98.20", "tok_s=0"),
        replaced(good, "tok_s=98.20", "tok_s=nan"),
        replaced(good, "tok_s=98.20", "tok_s=inf"),
        replaced(good, "read_tok_s=1700.50", "read_tok_s=-5"),
        replaced(good, "chats=1", "chats=0"),
        replaced(good, "chats=1", "chats=9"),
        replaced(good, "chats=1", "chats=1.5"),
        replaced(good, "context=16384", "context=100"),
        replaced(good, "context=16384", "context=99999999999999999999"),
        replaced(good, "chat_bits=8", "chat_bits=5"),
        replaced(good, "threads=1", "threads=-2"),
        replaced(good, "guesses=3", "guesses=99"),
        replaced(good, "model=kiwi", "model=banana"),
        replaced(good, "where=gpu", "where=disk"),
        replaced(good, "profile=exact", "profile=nope"),
        replaced(good, "where=gpu ", ""),                   // a field is missing
        replaced(good, "tok_s=98.20 ", "tok_s=98.20 x=1 "), // a field too many
        replaced(good, "model=kiwi", std::string("model=ki\0wi", 11)),
        replaced(good, "card_cache_mib=0", "card_cache_mib=-1"),
        replaced(good, "read_batch=1024", "read_batch=big"),
        replaced(good, "est_tok_s=76.10", "est_tok_s=nan"),
        replaced(good, " est_tok_s=76.10", ""),             // one of the later fields is missing
    };
    for (size_t i = 0; i < bad.size(); ++i) {
        const bool ignored = read_record(bad[i], pc).empty();
        CHECK(ignored);
        if (!ignored) {
            fprintf(stderr, "  damaged text %d was read\n", (int) i);
        }
        // a new measurement starts a new record on top of a bad one
        const std::vector<measured_speed> after = read_record(add_to_record(bad[i], pc, row("mango", "cpu", "balanced", 13.4)), pc);
        CHECK(after.size() == 1 && after[0].model == "mango");
    }
}

static void test_other_version() {
    const pc_print    pc  = test_print();
    const std::string old = replaced(add_to_record("", pc, full_row()), "version 1.2.5", "version 1.2.4");
    CHECK(read_record(old, pc).empty());
    CHECK(read_record(add_to_record(old, pc, row("mango", "cpu", "balanced", 13.4)), pc).size() == 1);
}

static void test_other_pc() {
    const pc_print    pc   = test_print();
    const std::string text = add_to_record("", pc, full_row());

    hw_info more_ram = test_hw();
    more_ram.ram_bytes = 128 * GiB;
    CHECK(read_record(text, make_pc_print(more_ram, test_mem(), true)).empty());

    memory_info slower = test_mem();
    slower.running_mts = 2133;
    CHECK(read_record(text, make_pc_print(test_hw(), slower, true)).empty());

    CHECK(read_record(text, other_card_print()).empty());

    hw_info no_card = test_hw();
    no_card.gpus.clear();
    CHECK(read_record(text, make_pc_print(no_card, test_mem(), true)).empty()); // looked, and the card is gone

    // the cards were not looked at: they cannot be compared, the rest of the PC can
    CHECK(read_record(text, no_look_print()).size() == 1);
    CHECK(read_record(add_to_record("", no_look_print(), row("mango", "cpu", "balanced", 13.4)), pc).size() == 1);

    // a test on the processor without a card check keeps the rows and what is known about the cards
    const std::string both = add_to_record(text, no_look_print(), row("mango", "cpu", "balanced", 13.4));
    CHECK(read_record(both, pc).size() == 2);
    CHECK(read_record(both, other_card_print()).empty());

    // and the other way round: the first card check after it fills the cards in
    const std::string later = add_to_record(add_to_record("", no_look_print(), row("mango", "cpu", "balanced", 13.4)),
                                            pc, full_row());
    CHECK(read_record(later, pc).size() == 2);
    CHECK(read_record(later, other_card_print()).empty());

    // another PC: its rows are dropped when this one measures
    CHECK(read_record(add_to_record(text, other_card_print(), row("mango", "cpu", "balanced", 13.4)), other_card_print()).size() == 1);
}

// the earlier build of this release wrote rows without card_cache_mib, read_batch and est_tok_s: they are not used,
// nothing is said about it, and the next measurement starts the record again
static void test_record_of_the_earlier_build() {
    const pc_print    pc  = test_print();
    const std::string now = add_to_record("", pc, full_row());
    const std::string old = replaced(now, " card_cache_mib=0 read_batch=1024 est_tok_s=76.10", "");
    CHECK(read_record(old, pc).empty());
    const std::vector<measured_speed> after = read_record(add_to_record(old, pc, row("mango", "cpu", "balanced", 13.4)), pc);
    CHECK(after.size() == 1 && after[0].model == "mango");
}

static void test_replacement() {
    const pc_print       pc = test_print();
    const measured_speed a  = full_row();
    std::string          text = add_to_record("", pc, a);
    text = add_to_record(text, pc, row("mango", "cpu", "balanced", 13.4));

    measured_speed newer = a;
    newer.tok_s   = 101;
    newer.guesses = 1; // the same setup, whatever the plan guessed then
    text = add_to_record(text, pc, newer);
    std::vector<measured_speed> got = read_record(text, pc);
    CHECK(got.size() == 2 && got[0].model == "mango" && same(got[1], newer));

    std::vector<measured_speed> others(5, a);
    others[0].context   = 8192;
    others[1].chat_bits = 4;
    others[2].profile   = "balanced";
    others[3].chats     = 2;
    others[4].threads   = 8;
    for (const auto & m : others) {
        text = add_to_record(text, pc, m);
    }
    CHECK(read_record(text, pc).size() == 7);
}

static setup tested_setup() {
    setup s;
    s.model     = "kiwi";
    s.where     = place::gpu;
    s.profile   = "exact";
    s.context   = 16384;
    s.chats     = 1;
    s.chat_bits = 8;
    s.threads   = 1;
    s.guesses   = 3;
    s.est_tok_s      = 98.2; // an earlier measurement is in this one
    s.est_tok_s_plan = 76.1;
    return s;
}

static void test_benchmark_row() {
    measured_speed m;
    CHECK(benchmark_row(tested_setup(), { 90.0, 121.5, 98.2 }, false, m));
    measured_speed want = full_row(); // the middle one of the three; no reading speed comes from these questions
    want.read_tok_s = 0;
    CHECK(same(m, want));

    measured_speed untouched;
    CHECK(!benchmark_row(tested_setup(), { 90.0, 121.5, 98.2 }, true, untouched)); // --force
    setup two = tested_setup();
    two.chats = 2;
    CHECK(!benchmark_row(two, { 90.0, 121.5, 98.2 }, false, untouched));
    CHECK(!benchmark_row(tested_setup(), { -1.0, 121.5, 98.2 }, false, untouched));
    CHECK(!benchmark_row(tested_setup(), { 0.0, 121.5, 98.2 }, false, untouched));
    CHECK(!benchmark_row(tested_setup(), {}, false, untouched));
    CHECK(untouched.model.empty() && untouched.tok_s == 0);
}

//
// the plan
//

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

static bool close_to(double got, double want) {
    const bool ok = std::fabs(got - want) <= 1e-9 * std::max(1.0, std::fabs(want));
    if (!ok) {
        fprintf(stderr, "  got %.6f, want %.6f\n", got, want);
    }
    return ok;
}

// a row that names exactly this setup of the plan
static measured_speed row_of(const setup & s, double tok_s) {
    measured_speed m;
    m.model     = s.model;
    m.where     = place_word(s.where);
    m.profile   = s.profile;
    m.context   = s.context;
    m.chats     = s.chats;
    m.chat_bits = s.chat_bits;
    m.threads   = s.threads;
    m.guesses   = s.guesses;
    m.tok_s     = tok_s;
    m.card_cache_mib = s.card_cache_mib;
    m.read_batch     = s.read_batch;
    m.est_tok_s      = s.est_tok_s;
    return m;
}

// the plan without any record, with made-up numbers for a full chat and reading (the speed rules fill them)
static plan_result base_plan() {
    plan_result r = make_plan(test_pc(), user_choice());
    for (auto & s : r.setups) {
        s.est_tok_s_full_chat = 0.8 * s.est_tok_s;
        s.est_read_tok_s      = 1234;
    }
    return r;
}

static plan_result applied(const plan_result & base, const std::vector<measured_speed> & rows, const pc_facts & facts) {
    pc_facts pc = facts;
    pc.measured = rows;
    plan_result r = base;
    apply_measured(r, pc);
    return r;
}

static bool unchanged(const setup & a, const setup & b) {
    return a.est_tok_s == b.est_tok_s && a.est_tok_s_full_chat == b.est_tok_s_full_chat &&
           a.est_read_tok_s == b.est_read_tok_s && a.speed_source == b.speed_source;
}

static bool on_card(const setup & s) { return s.where != place::cpu; }

// the first setup of the plan of that kind after `from`
static int setup_of_kind(const plan_result & r, bool card, int from = -1) {
    for (int i = from + 1; i < (int) r.setups.size(); ++i) {
        if (on_card(r.setups[i]) == card && r.setups[i].est_tok_s > 0) {
            return i;
        }
    }
    CHECK(false); // the test PC has both kinds, several times
    return 0;
}

// every setup of that kind except `skip` is the base one times `factor`, short chat and full chat alike, marked
// "corrected"; the reading speed stays; the setups of the other kind are not touched at all
static void check_corrected(const plan_result & got, const plan_result & base, bool card, double factor, int skip) {
    CHECK(got.setups.size() == base.setups.size());
    for (size_t i = 0; i < base.setups.size() && i < got.setups.size(); ++i) {
        if ((int) i == skip) {
            continue;
        }
        if (on_card(base.setups[i]) != card || !(base.setups[i].est_tok_s > 0)) {
            CHECK(unchanged(got.setups[i], base.setups[i]));
            continue;
        }
        CHECK(close_to(got.setups[i].est_tok_s, factor * base.setups[i].est_tok_s));
        CHECK(close_to(got.setups[i].est_tok_s_full_chat, factor * base.setups[i].est_tok_s_full_chat));
        CHECK(got.setups[i].est_read_tok_s == base.setups[i].est_read_tok_s);
        CHECK_EQ_STR(got.setups[i].speed_source, "corrected");
    }
}

static void test_without_a_record() {
    const plan_result base = base_plan();
    CHECK(base.setups.size() > 3);
    const plan_result got = applied(base, {}, test_pc());
    CHECK(got.recommended == base.recommended);
    for (size_t i = 0; i < base.setups.size(); ++i) {
        CHECK(unchanged(got.setups[i], base.setups[i]));
        CHECK_EQ_STR(got.setups[i].speed_source, "estimate");
        CHECK(got.setups[i].est_tok_s_plan == base.setups[i].est_tok_s);
    }
}

static void test_measured_and_corrected() {
    const plan_result base = base_plan();
    const setup &     s    = base.setups[0];
    CHECK(s.est_tok_s > 0);

    measured_speed m = row_of(s, 1.5 * s.est_tok_s);
    plan_result    got = applied(base, { m }, test_pc());
    CHECK(got.setups[0].est_tok_s == m.tok_s);
    CHECK(close_to(got.setups[0].est_tok_s_full_chat, 0.8 * m.tok_s)); // a full chat keeps its relation
    CHECK(got.setups[0].est_read_tok_s == 1234);                       // reading was not measured
    CHECK_EQ_STR(got.setups[0].speed_source, "measured");
    check_corrected(got, base, on_card(s), 1.5, 0);
    for (const auto & g : got.setups) {
        CHECK(g.est_tok_s_full_chat <= g.est_tok_s); // a full chat never shows as faster than a short one
        CHECK(g.est_read_tok_s == 1234);
    }

    m.read_tok_s = 1500;
    got = applied(base, { m }, test_pc());
    CHECK(got.setups[0].est_read_tok_s == 1500);
    check_corrected(got, base, on_card(s), 1.5, 0); // and it is not carried over to other setups

    // through the file, with its two decimals
    const pc_print print = test_print();
    got = applied(base, read_record(add_to_record("", print, m), print), test_pc());
    CHECK(std::fabs(got.setups[0].est_tok_s - m.tok_s) < 0.006);
    CHECK_EQ_STR(got.setups[0].speed_source, "measured");

    // a setup without an estimate stays without one, and is not called corrected
    plan_result none = base;
    none.setups[1].est_tok_s = 0;
    none.setups[1].est_tok_s_full_chat = 0;
    got = applied(none, { m }, test_pc());
    CHECK(got.setups[1].est_tok_s == 0);
    CHECK_EQ_STR(got.setups[1].speed_source, "estimate");
}

// whichever setup of the plan was measured, at whichever place, 1.5 times its estimate is a factor of 1.5
static void test_factor_of_every_setup() {
    const plan_result base = base_plan();
    for (size_t i = 0; i < base.setups.size(); ++i) {
        const setup & s = base.setups[i];
        if (s.est_tok_s > 0) {
            check_corrected(applied(base, { row_of(s, 1.5 * s.est_tok_s) }, test_pc()), base, on_card(s), 1.5, (int) i);
        }
    }
}

static void test_factor() {
    const plan_result base = base_plan();
    const setup &     s    = base.setups[0];

    // held between 0.25 and 4: the measured setup still shows what was measured
    plan_result got = applied(base, { row_of(s, 100 * s.est_tok_s) }, test_pc());
    CHECK(close_to(got.setups[0].est_tok_s, 100 * s.est_tok_s));
    check_corrected(got, base, on_card(s), 4.0, 0);

    got = applied(base, { row_of(s, s.est_tok_s / 100) }, test_pc());
    CHECK(close_to(got.setups[0].est_tok_s, s.est_tok_s / 100));
    check_corrected(got, base, on_card(s), 0.25, 0);

    // two measured setups of one kind: the middle of their two ratios
    for (const bool card : { true, false }) {
        const int     a = setup_of_kind(base, card);
        const int     b = setup_of_kind(base, card, a);
        const setup & x = base.setups[a];
        const setup & y = base.setups[b];
        const setup & z = base.setups[setup_of_kind(base, card, b)];
        got = applied(base, { row_of(x, 2 * x.est_tok_s), row_of(y, y.est_tok_s) }, test_pc());
        CHECK(close_to(got.setups[a].est_tok_s, 2 * x.est_tok_s));
        CHECK(close_to(got.setups[b].est_tok_s, y.est_tok_s));
        CHECK_EQ_STR(got.setups[b].speed_source, "measured");
        for (size_t i = 0; i < base.setups.size(); ++i) {
            if (base.setups[i].model == z.model && base.setups[i].where == z.where) {
                CHECK(close_to(got.setups[i].est_tok_s, 1.5 * z.est_tok_s));
            }
        }
    }
}

// one factor per kind: what the processor alone measured says nothing about a card, and the other way round
static void test_two_kinds() {
    const plan_result base = base_plan();
    const int         g    = setup_of_kind(base, true);
    const int         c    = setup_of_kind(base, false);
    const setup &     card = base.setups[g];
    const setup &     cpu  = base.setups[c];

    // only the processor was measured: every card setup stays an estimate. and the other way round
    check_corrected(applied(base, { row_of(cpu, 0.5 * cpu.est_tok_s) }, test_pc()), base, false, 0.5, c);
    check_corrected(applied(base, { row_of(card, 2 * card.est_tok_s) }, test_pc()), base, true, 2.0, g);

    // both: each kind gets its own
    const plan_result got = applied(base, { row_of(cpu, 0.5 * cpu.est_tok_s), row_of(card, 2 * card.est_tok_s) }, test_pc());
    for (size_t i = 0; i < base.setups.size(); ++i) {
        const setup & b      = base.setups[i];
        const double  factor = on_card(b) ? 2.0 : 0.5;
        CHECK(close_to(got.setups[i].est_tok_s, factor * b.est_tok_s));
        CHECK(close_to(got.setups[i].est_tok_s_full_chat, factor * b.est_tok_s_full_chat));
        CHECK_EQ_STR(got.setups[i].speed_source, !(b.est_tok_s > 0) ? "estimate" : (int) i == g || (int) i == c ? "measured" : "corrected");
    }
}

static void test_other_setups() {
    const plan_result base = base_plan();
    const setup &     s    = base.setups[0];

    // a measured setup that this plan does not list still gives the factor
    const model_row &   model   = *find_model(s.model);
    const profile_row & profile = *find_profile("turbo");
    setup               t       = place_parts(test_pc(), model, profile, s.where, s.chats, s.context, s.chat_bits);
    apply_rules(t, test_pc(), model, profile, 0);
    t.est_tok_s          = estimate_tok_s(t, test_pc(), model, profile);
    measured_speed turbo = row_of(t, 1.25 * t.est_tok_s);
    plan_result    got   = applied(base, { turbo }, test_pc());
    check_corrected(got, base, on_card(t), 1.25, -1);

    // the same setup, but run with other threads or other guesses: it would not run like that now
    measured_speed m = row_of(s, 1.5 * s.est_tok_s);
    m.threads = s.threads + 7;
    got = applied(base, { m }, test_pc());
    CHECK_EQ_STR(got.setups[0].speed_source, "corrected");

    m = row_of(s, 1.5 * s.est_tok_s);
    m.guesses = s.guesses == 0 ? 1 : 0;
    got = applied(base, { m }, test_pc());
    CHECK_EQ_STR(got.setups[0].speed_source, "corrected");

    // a card row when the cards were not looked at: it cannot be compared with anything, nothing changes
    pc_facts cpu_only = test_pc();
    cpu_only.cards.clear();
    cpu_only.card_probe = probe_state::not_run;
    user_choice choice;
    choice.where = place::cpu;
    const plan_result cpu_base = make_plan(cpu_only, choice);
    measured_speed    card     = row_of(s, 50);
    card.where = "gpu";
    got = applied(cpu_base, { card }, cpu_only);
    CHECK(got.setups.size() == cpu_base.setups.size());
    for (size_t i = 0; i < cpu_base.setups.size(); ++i) {
        CHECK(unchanged(got.setups[i], cpu_base.setups[i]));
    }
}

//
// the card holds less or more than when it was measured
//

// the test PC with `held_mib` of its card memory taken by another program
static pc_facts busy_pc(int held_mib) {
    pc_facts pc = test_pc();
    pc.cards[0].mem_free -= (uint64_t) held_mib * MiB;
    return pc;
}

// durian's plan as the launcher gets it: make_plan puts the record in itself
static plan_result durian_plan(const pc_facts & facts, const std::vector<measured_speed> & rows) {
    pc_facts pc = facts;
    pc.measured = rows;
    user_choice choice;
    choice.model = "durian";
    return make_plan(pc, choice);
}

static setup at_place(const plan_result & r, place where) {
    for (const auto & s : r.setups) {
        if (s.where == where) {
            return s;
        }
    }
    CHECK(false);
    return setup();
}

// what `aidevgen --benchmark` keeps of this setup when it runs at `tok_s`
static measured_speed benchmarked(const setup & s, double tok_s) {
    measured_speed m;
    CHECK(benchmark_row(s, { tok_s, tok_s, tok_s }, false, m));
    return m;
}

static void test_card_memory_held() {
    const setup idle = at_place(durian_plan(test_pc(), {}), place::hybrid);
    const setup busy = at_place(durian_plan(busy_pc(5 * 1024), {}), place::hybrid);
    // much less of the model on the card, the same guesses
    CHECK(idle.card_cache_mib > 0 && busy.card_cache_mib < idle.card_cache_mib / 2);
    CHECK(busy.guesses == idle.guesses && busy.read_batch == idle.read_batch && busy.threads == idle.threads);

    // measured with the card free
    const measured_speed fast = benchmarked(idle, 1.2 * idle.est_tok_s);
    CHECK(fast.card_cache_mib == idle.card_cache_mib && fast.read_batch == idle.read_batch);
    CHECK(fast.est_tok_s == idle.est_tok_s);
    setup now = at_place(durian_plan(test_pc(), { fast }), place::hybrid);
    CHECK_EQ_STR(now.speed_source, "measured");
    CHECK(now.est_tok_s == fast.tok_s);

    // a little memory held: the cache is still within a tenth
    now = at_place(durian_plan(busy_pc(300), { fast }), place::hybrid);
    CHECK(now.card_cache_mib < idle.card_cache_mib && 10 * (idle.card_cache_mib - now.card_cache_mib) <= idle.card_cache_mib);
    CHECK_EQ_STR(now.speed_source, "measured");

    // 5 GB held: not "measured", and the factor is what it was when measured, not measured / today's estimate
    now = at_place(durian_plan(busy_pc(5 * 1024), { fast }), place::hybrid);
    CHECK_EQ_STR(now.speed_source, "corrected");
    CHECK(close_to(now.est_tok_s, fast.tok_s / fast.est_tok_s * busy.est_tok_s));
    CHECK(now.est_tok_s < fast.tok_s);
    CHECK(now.est_tok_s_plan == busy.est_tok_s);

    // and the other way round: measured while the card was held, shown when it is free again
    const measured_speed slow = benchmarked(busy, 0.8 * busy.est_tok_s);
    now = at_place(durian_plan(test_pc(), { slow }), place::hybrid);
    CHECK_EQ_STR(now.speed_source, "corrected");
    CHECK(close_to(now.est_tok_s, 0.8 * idle.est_tok_s));

    // another reading batch is another run too
    measured_speed batch = fast;
    batch.read_batch = 512;
    CHECK_EQ_STR(at_place(durian_plan(test_pc(), { batch }), place::hybrid).speed_source, "corrected");

    // the processor alone does not care what the card holds
    const setup cpu = at_place(durian_plan(test_pc(), {}), place::cpu);
    now = at_place(durian_plan(busy_pc(5 * 1024), { benchmarked(cpu, 1.1 * cpu.est_tok_s) }), place::cpu);
    CHECK_EQ_STR(now.speed_source, "measured");
}

// a second test of a setup that shows its measured or corrected speed keeps the plan's own estimate with it, or
// the factor would be taken against this PC's earlier number
static void test_measuring_again() {
    const setup idle = at_place(durian_plan(test_pc(), {}), place::hybrid);
    const measured_speed first = benchmarked(idle, 2 * idle.est_tok_s);
    const setup shown = at_place(durian_plan(test_pc(), { first }), place::hybrid);
    CHECK(shown.est_tok_s == first.tok_s);
    const measured_speed second = benchmarked(shown, 2 * idle.est_tok_s);
    CHECK(second.est_tok_s == idle.est_tok_s);
}

// a row without an estimate is read, and used for nothing
static void test_row_without_an_estimate() {
    const plan_result base = base_plan();
    const setup &     s    = base.setups[0];
    measured_speed    m    = row_of(s, 2 * s.est_tok_s);
    m.est_tok_s = 0;
    const plan_result got = applied(base, { m }, test_pc());
    for (size_t i = 0; i < base.setups.size(); ++i) {
        CHECK(unchanged(got.setups[i], base.setups[i]));
    }
}

//
// v1.2.6: the record with stages and tries
//

static measured_speed staged_row() {
    measured_speed m = full_row();
    m.context      = 32768;
    m.chat_step_ms = { { 2013, 19.6 }, { 8104, 19.95 }, { 16290, 20.5 } };
    return m;
}

static measured_speed tried_row() {
    measured_speed m = row("durian", "cpu", "balanced", 0);
    m.context = 8192;
    return m;
}

// the record of the v1.2.5 package, typed as it lies on a PC: read as it was, and written back in the same form
static void test_file_of_v125() {
    const pc_print    pc  = test_print();
    const std::string old = "aidevgen measured speeds, version 1.2.5\npc " + pc.pc + "\ncards " + pc.cards +
                            "\nsetup model=kiwi where=gpu profile=exact context=16384 chats=1 chat_bits=8 threads=1 guesses=3"
                            " tok_s=98.20 read_tok_s=1700.50 card_cache_mib=0 read_batch=1024 est_tok_s=76.10\nend\n";
    const std::vector<measured_speed> got = read_record(old, pc);
    CHECK(got.size() == 1 && same(got[0], full_row()) && got[0].chat_step_ms.empty());
    CHECK_EQ_STR(add_to_record("", pc, full_row()), old);

    // a row without anything new keeps the file one that v1.2.5 reads
    const std::string two = add_to_record(old, pc, row("mango", "cpu", "balanced", 13.4));
    CHECK(two.rfind(std::string(FIRST_LINE) + "\n", 0) == 0);

    // stages or a try: another version for v1.2.5, and here nothing is lost
    for (const auto & m : { staged_row(), tried_row() }) {
        const std::string more = add_to_record(two, pc, m);
        CHECK(more.rfind(std::string(FIRST_LINE_126) + "\n", 0) == 0);
        CHECK(read_record(more, pc).size() == 3);
    }

    // the new parts under the old version mark are damage, as they are for v1.2.5
    const std::string staged = add_to_record("", pc, staged_row());
    CHECK(read_record(staged, pc).size() == 1);
    CHECK(read_record(replaced(staged, "version 1.2.6", "version 1.2.5"), pc).empty());
    const std::string tried = add_to_record("", pc, tried_row());
    CHECK(read_record(replaced(tried, "version 1.2.6", "version 1.2.5"), pc).empty());
}

static void test_new_rows() {
    const pc_print    pc   = test_print();
    const std::string text = add_to_record(add_to_record("", pc, tried_row()), pc, staged_row());
    printf("a record of v1.2.6:\n%s", text.c_str());
    CHECK(has(text, "\ntried model=durian") && has(text, " chat=2013:19.60,8104:19.95,16290:20.50\n"));
    CHECK(std::all_of(text.begin(), text.end(), [](unsigned char c) { return c == '\n' || (c >= 0x20 && c <= 0x7E); }));
    const std::vector<measured_speed> got = read_record(text, pc);
    CHECK(got.size() == 2 && got[0].tok_s == 0 && same(got[1], staged_row()));
    CHECK(got.size() == 2 && got[1].chat_step_ms.size() == 3 && got[1].chat_step_ms[1].first == 8104 &&
          std::fabs(got[1].chat_step_ms[1].second - 19.95) < 0.006);

    // a measurement takes the place of a try, and then the file is one of v1.2.5 again
    measured_speed done = tried_row();
    done.tok_s = 30.5;
    const std::string after = add_to_record(add_to_record("", pc, tried_row()), pc, done);
    CHECK(read_record(after, pc).size() == 1 && read_record(after, pc)[0].tok_s == 30.5);
    CHECK(after.rfind(std::string(FIRST_LINE) + "\n", 0) == 0);

    const std::string STAGES = "chat=2013:19.60,8104:19.95,16290:20.50";
    const std::vector<std::string> bad = {
        replaced(text, "2013:19.60,", "2013:19.60;"),
        replaced(text, STAGES, "chat="),
        replaced(text, STAGES, "chat=2013:19.60"),
        replaced(text, STAGES, "chat=2013:19.60,8104:19.95,"),
        replaced(text, "8104:19.95", "2013:19.95"),   // not growing
        replaced(text, "8104:19.95", "8104:0"),
        replaced(text, "8104:19.95", "8104:nan"),
        replaced(text, "8104:19.95", "9999999:19.95"),
        replaced(text, "8104:19.95", "8104"),
        replaced(text, "chat=2013", "chats=2013"),
        replaced(text, "tried model=durian", "setup model=durian"), // a measurement without a speed
        replaced(text, "tok_s=0.00 read", "tok_s=5.00 read"),       // a try with one
        replaced(text, "version 1.2.6", "version 1.2.7"),
        replaced(text, "end\n", ""),
    };
    for (size_t i = 0; i < bad.size(); ++i) {
        const bool ignored = read_record(bad[i], pc).empty();
        CHECK(ignored);
        if (!ignored) {
            fprintf(stderr, "  damaged text %d of v1.2.6 was read\n", (int) i);
        }
    }

    // a try changes no number of the plan
    const plan_result base = base_plan();
    measured_speed    no   = row_of(base.setups[0], 0);
    const plan_result with = applied(base, { no }, test_pc());
    for (size_t i = 0; i < base.setups.size(); ++i) {
        CHECK(unchanged(with.setups[i], base.setups[i]));
    }
}

//
// v1.2.6: replies
//

static std::string timings_text(int cached, int read, double read_ms, int written, double write_ms, int tried, int right) {
    char t[512];
    snprintf(t, sizeof(t), "\"timings\":{\"cache_n\":%d,\"prompt_n\":%d,\"prompt_ms\":%.3f,\"prompt_per_token_ms\":1.0,"
             "\"prompt_per_second\":1.0,\"predicted_n\":%d,\"predicted_ms\":%.3f,\"predicted_per_token_ms\":1.0,"
             "\"predicted_per_second\":1.0", cached, read, read_ms, written, write_ms);
    return std::string(t) + (tried > 0 ? ",\"draft_n\":" + std::to_string(tried) + ",\"draft_n_accepted\":" + std::to_string(right) : "") + "}";
}

static void test_read_timings() {
    const std::string head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n1f\r\ndata: {\"choices\":[{}],";
    const std::string one  = head + timings_text(0, 15, 600, 21, 400, 12, 5) + "}\n\n";
    const std::string two  = one + "data: {\"choices\":[{}]," + timings_text(0, 15, 600, 41, 1000, 30, 20) + "}\n\n";
    reply_timings t;
    CHECK(read_timings(one, t) && t.read == 15 && t.read_ms == 600 && t.written == 21 && t.write_ms == 400 && t.right == 5);
    CHECK(close_to(reply_tok_s(t), 50));           // 20 tokens after the first one, in 400 ms
    CHECK(close_to(reply_step_ms(t), 400.0 / 15)); // 5 of the 20 came for free
    CHECK(read_timings(two, t) && t.written == 41 && t.right == 20);

    // cut off inside the last piece, at every place: the numbers are those of a complete piece, never half ones
    for (size_t n = one.size(); n < two.size(); ++n) {
        CHECK(read_timings(two.substr(0, n), t));
        CHECK((t.written == 21 && t.write_ms == 400) || (t.written == 41 && t.write_ms == 1000 && t.right == 20));
    }

    // without guessing
    CHECK(read_timings(head + timings_text(3, 12, 100, 11, 500, 0, 0) + "}", t) && t.right == 0 && t.cached == 3);
    CHECK(close_to(reply_step_ms(t), 50) && close_to(reply_tok_s(t), 20));

    CHECK(!read_timings("", t));
    CHECK(!read_timings("HTTP/1.1 500 Internal Server Error\r\n\r\n{\"error\":{}}", t));
    CHECK(!read_timings("\"timings\":{\"cache_n\":0}", t));
    CHECK(!read_timings("\"timings\":{", t));
    CHECK(!read_timings(replaced(one, "\"predicted_ms\":400.000", "\"predicted_ms\":null"), t));

    reply_timings few; // too short to say anything
    few.written  = 7;
    few.write_ms = 100;
    CHECK(reply_tok_s(few) == 0 && reply_step_ms(few) == 0);
    few.written  = 100;
    few.write_ms = 0;
    CHECK(reply_tok_s(few) == 0 && reply_step_ms(few) == 0);
}

static void test_chat_request() {
    CHECK_EQ_STR(chat_request("Say \"hi\"\n", 16, false),
                 "{\"messages\":[{\"role\":\"user\",\"content\":\"Say \\\"hi\\\"\\n\"}],\"max_tokens\":16,\"temperature\":0,"
                 "\"stream\":true,\"timings_per_token\":true,\"cache_prompt\":false}");
    CHECK(has(chat_request("x", 1, true), "\"cache_prompt\":true"));
    CHECK_EQ_STR(chat_request("x", 1, true, true), chat_request("x", 1, true).substr(0, chat_request("x", 1, true).size() - 1) + ",\"aidev_no_guess\":true}");
}

//
// v1.2.6: the stages of a long chat
//

static void test_fill_stages() {
    using list = std::vector<int>;
    CHECK(fill_stages(0).empty() && fill_stages(2048).empty());
    CHECK((fill_stages(4096) == list{ 2000 }));
    CHECK((fill_stages(8192) == list{ 2000 }));        // the usual chat: only the reading speed
    CHECK((fill_stages(16384) == list{ 2000, 8192 })); // 16384 would be all of it
    CHECK((fill_stages(65536) == list{ 2000, 8192, 16384, 32768 }));
    CHECK((fill_stages(1048576) == list{ 2000, 8192, 16384, 32768, 65536, 131072, 262144, 524288 }));
    for (int n = 0; n <= MAX_CONTEXT; n += 1777) {
        for (int s : fill_stages(n)) {
            CHECK(s + FILL_REPLY_TOKENS <= 0.9 * n);
        }
    }
}

// the text of the request, without what is around it
static std::string asked_text(const std::string & body) {
    const size_t from = body.find("\"content\":\"");
    const size_t to   = body.find("\"}],\"max_tokens\"");
    CHECK(from != std::string::npos && to != std::string::npos);
    return from == std::string::npos || to == std::string::npos ? "" : body.substr(from + 11, to - from - 11);
}

// an engine for the tests: `per_line` tokens a line of the text, `read` tokens per second, a step of `ms`
static reply_timings answer_to(const std::string & body, double per_line, double read, double ms, double cached) {
    const std::string text  = asked_text(body);
    double            lines = 0;
    for (size_t at = text.find("Note "); at != std::string::npos; at = text.find("Note ", at + 1)) {
        lines += 1;
    }
    reply_timings t;
    t.cached   = cached;
    t.read     = std::floor(40 + lines * per_line) - cached;
    t.read_ms  = 1000 * t.read / read;
    t.written  = 64;
    t.right    = 33;
    t.write_ms = 30 * ms;
    return t;
}

static void test_chat_fill() {
    // a card: every stage is reached, and each one only reads what was added
    const std::vector<int> want = fill_stages(65536);
    chat_fill   card(65536);
    std::string before;
    double      kept   = 0;
    size_t      stages = 0;
    for (std::string body = card.next(90); !body.empty() && stages < want.size(); body = card.next(90)) {
        const std::string text = asked_text(body);
        CHECK(text.size() > before.size() && text.compare(0, before.size(), before) == 0); // grown at its end
        CHECK(text.rfind("Explain", 0) == 0);                                              // the question comes first
        before = text;
        const reply_timings t      = answer_to(body, 22, 1500, 20.0 + stages, kept);
        const double        tokens = t.cached + t.read;
        CHECK(tokens < 0.9 * 65536);
        if (stages > 0) { // the first stage guessed how long a line is, the others know it
            CHECK(std::fabs(tokens - want[stages]) < 0.03 * want[stages]);
        }
        CHECK(card.take(t));
        kept = tokens - 5;
        ++stages;
    }
    CHECK(stages == want.size());
    CHECK(card.next(90).empty());
    measured_speed m;
    card.add_to(m);
    CHECK(close_to(m.read_tok_s, 1500));
    CHECK(m.chat_step_ms.size() == 4 && close_to(m.chat_step_ms[0].second, 20) && close_to(m.chat_step_ms[3].second, 23));

    // a slow processor: a stage that would not be read in the time that is left is not started
    chat_fill slow(65536);
    CHECK(slow.take(answer_to(slow.next(90), 22, 57, 100, 0)));
    CHECK(slow.next(90 - 35).empty()); // 6,000 tokens more take 108 s
    measured_speed s;
    slow.add_to(s);
    CHECK(close_to(s.read_tok_s, 57) && s.chat_step_ms.empty()); // one stage is no line

    // an engine that reads the whole chat again each time needs the time for all of it
    chat_fill again(65536);
    CHECK(again.take(answer_to(again.next(90), 22, 300, 20, 0)));
    CHECK(again.take(answer_to(again.next(60), 22, 300, 20, 0)));
    CHECK(!again.next(60).empty());
    CHECK(again.next(40).empty()); // 16,384 tokens at 300 a second are 55 s; only what was added would be 28 s

    // no time or no room, no stage
    CHECK(chat_fill(65536).next(0).empty());
    CHECK(chat_fill(2048).next(90).empty());

    // a stage without a number ends it, what was measured stays, and it goes through the file
    chat_fill broken(65536);
    CHECK(broken.take(answer_to(broken.next(90), 22, 1500, 20, 0)));
    CHECK(broken.take(answer_to(broken.next(90), 22, 1500, 21, 1700)));
    CHECK(!broken.take(reply_timings()));
    CHECK(broken.next(90).empty());
    measured_speed w = full_row();
    broken.add_to(w);
    CHECK(w.chat_step_ms.size() == 2);
    const pc_print pc = test_print();
    CHECK(read_record(add_to_record("", pc, w), pc).size() == 1);
}

//
// v1.2.6: the chat-length term
//

static plan_result long_plan(const std::vector<measured_speed> & rows) {
    pc_facts pc = test_pc();
    pc.measured = rows;
    user_choice choice;
    choice.model   = "durian";
    choice.context = 65536;
    return make_plan(pc, choice);
}

static void test_full_chat_term() {
    for (const place where : { place::hybrid, place::cpu }) {
        const setup base = at_place(long_plan({}), where);
        CHECK(base.est_tok_s_full_chat > 0 && base.est_tok_s_full_chat < base.est_tok_s);

        // measured without stages: scaled as in v1.2.5
        measured_speed m = row_of(base, 1.5 * base.est_tok_s);
        setup now = at_place(long_plan({ m }), where);
        CHECK(close_to(now.est_tok_s_full_chat, 1.5 * base.est_tok_s_full_chat));

        // stages past the whole chat: a straight line between the two around it, in ms
        m.chat_step_ms = { { 2000, 20 }, { 32768, 22 }, { 98304, 30 } };
        now = at_place(long_plan({ m }), where);
        CHECK(now.est_tok_s == m.tok_s);
        CHECK(close_to(now.est_tok_s_full_chat, m.tok_s * 20 / 26)); // 65536 is half way: 26 ms

        // stages up to half of it: from there on the plan's own term
        m.chat_step_ms = { { 2000, 20 }, { 32768, 22 } };
        now = at_place(long_plan({ m }), where);
        const model_row &   model   = *find_model("durian");
        const profile_row & profile = *find_profile(base.profile);
        setup               half    = base;
        half.context = 32768;
        const double rest = base.est_tok_s_full_chat / estimate_tok_s_full_chat(half, test_pc(), model, profile);
        CHECK(rest > 0 && rest < 1);
        CHECK(close_to(now.est_tok_s_full_chat, m.tok_s * 20 / 22 * rest));

        // a long chat that came out faster is noise: it never shows as faster than a short one
        m.chat_step_ms = { { 2000, 20 }, { 98304, 18 } };
        now = at_place(long_plan({ m }), where);
        CHECK(now.est_tok_s_full_chat == now.est_tok_s);

        // the reading speed of the stages
        m.read_tok_s = 777;
        CHECK(at_place(long_plan({ m }), where).est_read_tok_s == 777);
    }
}

// a chat that goes on past its memory: what counts is what is kept word for word (setup::chat_memory)
static void test_chat_memory_counts() {
    plan_result r = long_plan({});
    CHECK(!r.setups.empty());
    const plan_result without = r;
    const model_row & model   = *find_model("durian");
    for (setup & s : r.setups) {
        s.chat_memory = 16384;
        s.chat_length = 65536;
    }
    const plan_result got = applied(r, {}, test_pc());
    for (size_t i = 0; i < r.setups.size(); ++i) {
        const setup & s    = r.setups[i];
        setup         kept = s;
        kept.context     = 16384;
        kept.chat_memory = 0;
        kept.chat_length = 0;
        CHECK(close_to(got.setups[i].est_tok_s_full_chat, estimate_tok_s_full_chat(kept, test_pc(), model, *find_profile(s.profile))));
        CHECK(got.setups[i].est_tok_s_full_chat > without.setups[i].est_tok_s_full_chat);
        CHECK(got.setups[i].est_tok_s == s.est_tok_s && got.setups[i].context == 65536);
    }
    // measured with stages: the line is read at the memory, not at the length
    measured_speed m = row_of(r.setups[0], 50);
    m.chat_step_ms = { { 2000, 20 }, { 16384, 21 }, { 32768, 24 } };
    CHECK(close_to(applied(r, { m }, test_pc()).setups[0].est_tok_s_full_chat, 50 * 20.0 / 21));

    // the memory is the whole chat: as without it
    for (setup & s : r.setups) {
        s.chat_memory = s.chat_length = s.context;
    }
    const plan_result whole = applied(r, {}, test_pc());
    for (size_t i = 0; i < r.setups.size(); ++i) {
        CHECK(whole.setups[i].est_tok_s_full_chat == without.setups[i].est_tok_s_full_chat);
    }
}

//
// v1.2.6: the short speed check at a first start
//

static void test_self_measure_due() {
    const setup s = at_place(durian_plan(test_pc(), {}), place::hybrid);
    CHECK(s.est_tok_s_plan > 0);
    CHECK(self_measure_due(true, false, false, s, {}));  // people: by itself
    CHECK(!self_measure_due(true, true, false, s, {}));  // an app that did not ask: v1.2.5
    CHECK(self_measure_due(true, true, true, s, {}));    // an app that asked
    CHECK(self_measure_due(true, false, true, s, {}));   // the option changes nothing for people
    for (const bool json : { false, true }) {
        CHECK(!self_measure_due(false, json, true, s, {})); // switched off: never
    }

    // measured already, by the benchmark or by an earlier check, or tried without a result
    const measured_speed done = benchmarked(s, 70);
    CHECK(!self_measure_due(true, false, false, s, { done }));
    CHECK(!self_measure_due(true, true, true, s, { done }));
    CHECK(!self_measure_due(true, false, false, s, { self_measure_row(s, 0) }));
    // also when the card has less room today: one row for a setup, not one for every start
    const setup busy = at_place(durian_plan(busy_pc(5 * 1024), {}), place::hybrid);
    CHECK(!self_measure_due(true, false, false, busy, { done }));

    // another setup was measured, not this one
    const setup cpu = at_place(durian_plan(test_pc(), {}), place::cpu);
    CHECK(self_measure_due(true, false, false, cpu, { done }));
    setup longer = s;
    longer.context = 65536;
    CHECK(self_measure_due(true, false, false, longer, { done }));

    setup two = s;
    two.chats = 2;
    CHECK(!self_measure_due(true, false, false, two, {}));     // the check asks one chat at a time
    CHECK(!self_measure_due(true, false, false, setup(), {})); // a --force start: no plan behind it
}

static void test_self_measure_row() {
    const setup          s = at_place(durian_plan(test_pc(), {}), place::hybrid);
    const measured_speed m = self_measure_row(s, 71.25);
    CHECK(same(m, benchmarked(s, 71.25)));
    // the next plan shows it
    const setup now = at_place(durian_plan(test_pc(), { m }), place::hybrid);
    CHECK_EQ_STR(now.speed_source, "measured");
    CHECK(now.est_tok_s == 71.25);
    for (const double none : { 0.0, -1.0, 0.001, (double) NAN, (double) INFINITY }) {
        CHECK(self_measure_row(s, none).tok_s == 0);
    }
    // a row of any speed can be read back
    const pc_print pc = test_print();
    for (const double v : { 0.0, 0.01, 0.3, 71.25, 99999.0 }) {
        CHECK(read_record(add_to_record("", pc, self_measure_row(s, v)), pc).size() == 1);
    }
}

static int asked_tokens(const std::string & body) {
    const size_t at = body.find("\"max_tokens\":");
    CHECK(at != std::string::npos);
    return at == std::string::npos ? 0 : std::atoi(body.c_str() + at + 13);
}

static void test_self_measure_time() {
    // the whole check is bounded, and one reply is a part of it
    CHECK(SELF_MEASURE_LIMIT_S <= 30 && SELF_MEASURE_REPLY_S < SELF_MEASURE_LIMIT_S);
    CHECK(1000 * SELF_MEASURE_LIMIT_S > 1000 * SELF_MEASURE_REPLY_S + SELF_MEASURE_SETTLE_MS);
    CHECK(asked_tokens(self_measure_warm_up()) == 16);
    // the reply is made to fit its time at the speed of the warm-up
    CHECK(asked_tokens(self_measure_question(100)) == 300); // no longer than the benchmark's
    CHECK(asked_tokens(self_measure_question(20)) == 120);
    CHECK(asked_tokens(self_measure_question(0.5)) == 16);
    CHECK(asked_tokens(self_measure_question(0)) == 16);
    for (double v = 3; v < 1000; v *= 1.3) {
        CHECK(asked_tokens(self_measure_question(v)) / v <= SELF_MEASURE_REPLY_S);
    }
    // the engine does not keep them as chats
    CHECK(has(self_measure_warm_up(), "\"cache_prompt\":false") && has(self_measure_question(20), "\"cache_prompt\":false"));
}

static void test_self_measure_texts() {
    const std::string start = self_measure_text(true);
    CHECK(has(start, std::to_string(SELF_MEASURE_LIMIT_S) + " seconds") && has(start, "Press Enter to skip"));
    CHECK(!has(self_measure_text(false), "Enter"));
    const std::string done = self_measure_end_text(self_measure_end::measured, 71.25);
    CHECK(has(done, "Measured speed: 71"));
    const std::string skipped = self_measure_end_text(self_measure_end::skipped, 0);
    const std::string none    = self_measure_end_text(self_measure_end::no_result, 0);
    CHECK(skipped != none && has(skipped, "Skipped") && has(skipped, "estimate") && has(none, "estimate"));
    CHECK(has(skipped, "aidevgen --benchmark") && has(none, "aidevgen --benchmark"));
    for (const auto & t : { start, self_measure_text(false), done, skipped, none }) {
        printf("%s\n", t.c_str());
        CHECK(std::all_of(t.begin(), t.end(), [](unsigned char c) { return c >= 0x20 && c <= 0x7E; }));
    }
}

// the engine's lines of the check's own replies, as it writes them
static void test_own_replies() {
    const std::string speed = "0.11.715.271 I slot print_timing: id  0 | task 0 |        eval time =    3822.71 ms /    63 tokens (   61.66 ms per token,    16.22 tokens per second)";
    const std::string over  = "0.11.715.340 I slot      release: id  0 | task 0 | stop processing: n_tokens = 77, truncated = 0";
    CHECK(reply_speed(speed) > 0);

    own_replies none;
    CHECK(!none.covers(speed) && !none.covers(over)); // no check ran: every line is a person's or an app's

    own_replies two;
    two.began();
    two.began();
    CHECK(two.covers(speed) && two.covers(over));   // the warm-up
    CHECK(two.covers("srv  update_slots: all slots are idle"));
    CHECK(two.covers(over));                        // the question, cut off: it has no speed line
    CHECK(!two.covers(speed) && !two.covers(over)); // the first reply of the chat
}

//
// v1.2.6: what a guessed word costs, in a file that the older launchers still read
//

// the reader of v1.2.6 as first built, before these lines were there, copied as it was: with more = false it is the one
// of the launcher of v1.2.5, whose writer follows it. never change this copy: it stands for what lies on other people's PCs
namespace old_launcher {

// bounds of a number in the record; anything outside means the file is damaged. far above any real PC
static const double MAX_TOK_S   = 100000; // tokens per second
static const int    MAX_THREADS = 1024;
static const int    MAX_CARD_MIB = 100000000; // card cache
static const int    MAX_BATCH    = 1000000;   // reading batch
static const double MAX_STEP_MS  = 10000000;  // v1.2.6: one step; the slowest tok_s that is written, 0.01, is 100000
static const size_t MAX_STAGES   = 16;        // v1.2.6: 2000 and 8k to 1m are 9
static const char * const CARDS_UNKNOWN = "unknown";

// a number in plain digits (no sign, no "nan" or "inf"); false when it is anything else or above `max`
static bool number(const std::string & s, double max, double & out) {
    if (s.empty() || s.find_first_not_of("0123456789.") != std::string::npos) {
        return false;
    }
    char * end = nullptr;
    out        = std::strtod(s.c_str(), &end);
    return end == s.c_str() + s.size() && out <= max;
}

static bool whole(const std::string & s, int min, int max, int & out) {
    double v = 0;
    if (s.find('.') != std::string::npos || !number(s, max, v) || v < min) {
        return false;
    }
    out = (int) v;
    return true;
}

// v1.2.6: "2013:19.60,8104:19.95", at least two, the tokens growing
static bool read_stages(const std::string & text, std::vector<std::pair<int, double>> & stages) {
    for (size_t at = 0; at <= text.size();) {
        const size_t      end   = std::min(text.find(',', at), text.size());
        const std::string one   = text.substr(at, end - at);
        const size_t      colon = one.find(':');
        int               tokens = 0;
        double            ms     = 0;
        if (colon == std::string::npos || !whole(one.substr(0, colon), 1, aidev_plan::MAX_CONTEXT, tokens) ||
            !number(one.substr(colon + 1), MAX_STEP_MS, ms) || !(ms > 0) || stages.size() >= MAX_STAGES ||
            (!stages.empty() && tokens <= stages.back().first)) {
            return false;
        }
        stages.emplace_back(tokens, ms);
        at = end + 1;
    }
    return stages.size() >= 2;
}

// one "setup key=value ..." line, the keys in the order they are written; false = damaged. more = a file of v1.2.6,
// whose lines may also be "tried ..." ones or have the stages at their end
static bool read_row(const std::string & line, bool more, measured_speed & m) {
    static const char * const KEYS[] = { "model", "where", "profile", "context", "chats", "chat_bits", "threads",
                                         "guesses", "tok_s", "read_tok_s", "card_cache_mib", "read_batch", "est_tok_s" };
    static const int N = (int) (sizeof(KEYS) / sizeof(KEYS[0]));
    std::string value[N];
    std::string rest = line;
    const bool  tried = more && rest.rfind("tried", 0) == 0;
    if (!tried && rest.rfind("setup", 0) != 0) {
        return false;
    }
    rest.erase(0, 5);
    for (int i = 0; i < N; ++i) {
        const std::string start = std::string(" ") + KEYS[i] + "=";
        if (rest.rfind(start, 0) != 0) {
            return false;
        }
        rest.erase(0, start.size());
        const size_t space = rest.find(' ');
        value[i] = rest.substr(0, space);
        rest.erase(0, value[i].size());
    }
    if (more && !tried && rest.rfind(" chat=", 0) == 0) {
        if (!read_stages(rest.substr(6), m.chat_step_ms)) {
            return false;
        }
        rest.clear();
    }
    if (!rest.empty()) {
        return false;
    }
    m.model   = value[0];
    m.where   = value[1];
    m.profile = value[2];
    if (aidev_plan::find_model(m.model) == nullptr || aidev_plan::find_model(m.model)->id != m.model ||
        aidev_plan::find_profile(m.profile) == nullptr || (m.where != "cpu" && m.where != "gpu" && m.where != "hybrid")) {
        return false;
    }
    if (!whole(value[3], aidev_plan::MIN_CONTEXT, aidev_plan::MAX_CONTEXT, m.context) ||
        !whole(value[4], 1, aidev_plan::MAX_WORDS_PER_STEP, m.chats) || !whole(value[5], 4, 16, m.chat_bits) ||
        !aidev_plan::valid_chat_bits(m.chat_bits) || !whole(value[6], 0, MAX_THREADS, m.threads)) {
        return false;
    }
    if (value[7] == "-1") {
        m.guesses = -1; // not recorded
    } else if (!whole(value[7], 0, aidev_plan::MAX_WORDS_PER_STEP, m.guesses)) {
        return false;
    }
    return number(value[8], MAX_TOK_S, m.tok_s) && (tried ? m.tok_s == 0 : m.tok_s > 0) && number(value[9], MAX_TOK_S, m.read_tok_s) &&
           whole(value[10], 0, MAX_CARD_MIB, m.card_cache_mib) && whole(value[11], 0, MAX_BATCH, m.read_batch) &&
           number(value[12], MAX_TOK_S, m.est_tok_s);
}

struct record {
    std::string                 pc;
    std::string                 cards; // as written: the cards part, or CARDS_UNKNOWN
    std::vector<measured_speed> rows;
};

// false = damaged or from another version
static bool parse(const std::string & text, record & r) {
    std::vector<std::string> lines;
    size_t                   at = 0;
    for (size_t end = text.find('\n'); end != std::string::npos; end = text.find('\n', at)) {
        lines.push_back(text.substr(at, end - at));
        at = end + 1;
    }
    const bool more = !lines.empty() && lines.front() == FIRST_LINE_126;
    if (at != text.size() || lines.size() < 4 || (!more && lines.front() != FIRST_LINE) || lines.back() != "end" ||
        lines[1].rfind("pc ", 0) != 0 || lines[2].rfind("cards ", 0) != 0) {
        return false;
    }
    r.pc    = lines[1].substr(3);
    r.cards = lines[2].substr(6);
    for (size_t i = 3; i + 1 < lines.size(); ++i) {
        measured_speed m;
        if (!read_row(lines[i], more, m)) {
            return false;
        }
        r.rows.push_back(m);
    }
    return true;
}

// the record as far as it counts for this PC; empty otherwise
static record counted(const std::string & text, const pc_print & now) {
    record r;
    if (!parse(text, r) || r.pc != now.pc ||
        (now.cards_known && r.cards != CARDS_UNKNOWN && r.cards != now.cards)) {
        return record();
    }
    return r;
}

// a launcher of v1.2.5 knows only its own first line
static std::vector<measured_speed> read_125(const std::string & text, const pc_print & now) {
    return text.rfind(std::string(FIRST_LINE_126) + "\n", 0) == 0 ? std::vector<measured_speed>() : counted(text, now).rows;
}

// the setup a row is about: a newer measurement of it takes the older one's place
static bool same_setup(const measured_speed & a, const measured_speed & b) {
    return a.model == b.model && a.where == b.where && a.profile == b.profile && a.context == b.context &&
           a.chats == b.chats && a.chat_bits == b.chat_bits && a.threads == b.threads;
}

static std::string row_line(const measured_speed & m) {
    char speed[192];
    snprintf(speed, sizeof(speed), " tok_s=%.2f read_tok_s=%.2f card_cache_mib=%d read_batch=%d est_tok_s=%.2f",
             m.tok_s, m.read_tok_s, m.card_cache_mib, m.read_batch, m.est_tok_s);
    return "setup model=" + m.model + " where=" + m.where + " profile=" + m.profile +
           " context=" + std::to_string(m.context) + " chats=" + std::to_string(m.chats) +
           " chat_bits=" + std::to_string(m.chat_bits) + " threads=" + std::to_string(m.threads) +
           " guesses=" + std::to_string(m.guesses) + speed + "\n";
}

std::string add_to_record(const std::string & old_text, const pc_print & now, const measured_speed & m) {
    const record old = counted(old_text, now);
    // without a card check, what the record knew about the cards stays
    const std::string cards = now.cards_known ? now.cards : old.rows.empty() ? std::string(CARDS_UNKNOWN) : old.cards;

    std::string s = std::string(FIRST_LINE) + "\npc " + now.pc + "\ncards " + cards + "\n";
    for (const auto & r : old.rows) {
        if (!same_setup(r, m)) {
            s += row_line(r);
        }
    }
    return s + row_line(m) + "end\n";
}

} // namespace old_launcher

static bool near_to(double a, double b) { return std::fabs(a - b) <= 0.005 * std::fabs(b); }

// the numbers of the notes (4.3): Durian on a processor, 12 threads, 3 guesses, the questions
static measured_speed priced_row() {
    measured_speed m = row("durian", "cpu", "balanced", 32.8);
    m.context           = 8192;
    m.threads           = 12;
    m.est_tok_s         = 27.5;
    m.no_guess_ms_token = 45.7;
    m.guess_ms_step     = 69.8;
    m.guess_tried_step  = 2.26;
    m.guess_kept_step   = 1.29;
    return m;
}

static bool same_price(const measured_speed & a, const measured_speed & b) {
    return near_to(a.no_guess_ms_token, b.no_guess_ms_token) && near_to(a.guess_ms_step, b.guess_ms_step) &&
           near_to(a.guess_tried_step, b.guess_tried_step) && near_to(a.guess_kept_step, b.guess_kept_step);
}

static bool no_price(const measured_speed & m) {
    return m.no_guess_ms_token == 0 && m.guess_ms_step == 0 && m.guess_tried_step == 0 && m.guess_kept_step == 0;
}

static std::string without_first_line(const std::string & text) { return text.substr(text.find('\n') + 1); }

static void test_price_rows() {
    const pc_print    pc   = test_print();
    const std::string OWN  = "setup model=durian where=cpu profile=balanced context=8192 chats=1 chat_bits=16 threads=12 ";
    const std::string FULL = "guesses=3 tok_s=32.80 read_tok_s=0.00 card_cache_mib=0 read_batch=1024 est_tok_s=27.50\n";
    const std::string MAIN = "guesses=0 tok_s=21.88 read_tok_s=14.33 card_cache_mib=0 read_batch=1024 est_tok_s=0.00\n";
    const std::string GUES = "guesses=3 tok_s=32.38 read_tok_s=18.48 card_cache_mib=0 read_batch=1024 est_tok_s=0.00\n";
    const std::string text = add_to_record("", pc, priced_row());
    printf("a record with what a guessed word costs:\n%s", text.c_str());
    CHECK_EQ_STR(text, std::string(FIRST_LINE) + "\npc " + pc.pc + "\ncards " + pc.cards + "\n" + OWN + FULL + OWN + MAIN + OWN + GUES + "end\n");

    std::vector<measured_speed> got = read_record(text, pc);
    CHECK(got.size() == 1 && same(got[0], priced_row()) && same_price(got[0], priced_row()));

    // written again and again, nothing drifts
    std::string again = text;
    for (int i = 0; i < 5; ++i) {
        again = add_to_record(again, pc, full_row());
    }
    got = read_record(again, pc);
    CHECK(got.size() == 2 && same_price(got[0], priced_row()) && no_price(got[1]));
    CHECK(has(again, OWN + FULL + OWN + MAIN + OWN + GUES));

    // a row without the numbers is written as before
    measured_speed none = priced_row();
    none.no_guess_ms_token = none.guess_ms_step = none.guess_tried_step = none.guess_kept_step = 0;
    CHECK_EQ_STR(add_to_record("", pc, none), replaced(text, OWN + MAIN + OWN + GUES, ""));
    // no guess was right: a number, not a missing one
    measured_speed wrong = priced_row();
    wrong.guess_kept_step = 0;
    got = read_record(add_to_record("", pc, wrong), pc);
    CHECK(got.size() == 1 && same_price(got[0], wrong) && got[0].guess_tried_step > 0 && got[0].guess_kept_step == 0);

    // with the stages of a long chat, which only the line of the setup has
    measured_speed both = priced_row();
    both.chat_step_ms = staged_row().chat_step_ms;
    const std::string staged = add_to_record(add_to_record("", pc, both), pc, tried_row());
    got = read_record(staged, pc);
    CHECK(got.size() == 2 && got[0].chat_step_ms.size() == 3 && same_price(got[0], both) && got[1].tok_s == 0 && no_price(got[1]));
    CHECK(staged.find(" chat=") == staged.rfind(" chat="));

    // numbers that make no sense are not written, and the file stays whole
    for (int i = 0; i < 6; ++i) {
        measured_speed odd = priced_row();
        double * const at[]  = { &odd.no_guess_ms_token, &odd.guess_ms_step, &odd.guess_tried_step, &odd.guess_kept_step, &odd.no_guess_ms_token, &odd.guess_ms_step };
        const double   put[] = { (double) NAN, (double) INFINITY, 0, 5 /* more than were tried */, 1e9, -1 };
        *at[i] = put[i];
        const std::string t = add_to_record("", pc, odd);
        CHECK(!has(t, "est_tok_s=0.00"));
        CHECK(read_record(t, pc).size() == 1 && no_price(read_record(t, pc)[0]));
    }

    // only one of the two lines: the setup counts, the numbers do not
    for (const auto & gone : { OWN + MAIN, OWN + GUES }) {
        got = read_record(replaced(text, gone, ""), pc);
        CHECK(got.size() == 1 && same(got[0], priced_row()) && no_price(got[0]));
    }
    // damage in them is damage of the file, as in every line
    CHECK(read_record(replaced(text, "tok_s=21.88", "tok_s=nan"), pc).empty());
}

// lines that no launcher writes, put in by hand: the file is read, but a speed of 0 or next to 0 gives no time of a token
static void test_price_rows_by_hand() {
    const pc_print    pc   = test_print();
    const std::string text = add_to_record("", pc, priced_row());
    // a "tried" line may have the speed 0, in a file that starts as one of v1.2.6
    const std::string file = replaced(text, FIRST_LINE, FIRST_LINE_126);
    const std::string SAME = " model=durian where=cpu profile=balanced context=8192 chats=1 chat_bits=16 threads=12 ";
    const std::string MAIN = "setup" + SAME + "guesses=0 tok_s=21.88 ";
    const std::string GUES = "setup" + SAME + "guesses=3 tok_s=32.38 ";
    CHECK(read_record(file, pc).size() == 1 && same_price(read_record(file, pc)[0], priced_row()));

    const std::string tiny = "0." + std::string(310, '0') + "1"; // above 0, and 1000 divided by it is not a number any more
    const std::string damaged[] = {
        replaced(file, MAIN, "tried" + SAME + "guesses=0 tok_s=0.00 "),
        replaced(file, GUES, "tried" + SAME + "guesses=3 tok_s=0.00 "),
        replaced(file, "read_tok_s=14.33", "read_tok_s=0.00"),
        replaced(file, "tok_s=21.88", "tok_s=" + tiny),
        replaced(file, "read_tok_s=14.33", "read_tok_s=" + tiny),
        // after two good lines
        replaced(file, "end\n", "tried" + SAME + "guesses=0 tok_s=0.00 read_tok_s=14.33 card_cache_mib=0 read_batch=1024 est_tok_s=0.00\nend\n"),
    };
    for (const auto & one : damaged) {
        const std::vector<measured_speed> got = read_record(one, pc);
        CHECK(one != file && got.size() == 1 && same(got[0], priced_row()) && no_price(got[0]));
        // the next measurement writes a whole file again, with its own numbers
        CHECK(!has(add_to_record(one, pc, full_row()), "est_tok_s=0.00"));
        CHECK(same_price(read_record(add_to_record(one, pc, priced_row()), pc).back(), priced_row()));
    }
}

// a setup that was found faster without guessing runs without it from then on, and its next measurement cannot say what
// a guess costs: the numbers that were the reason stay, or guessing would come back at every second start
static void test_price_is_kept() {
    const pc_print pc = test_print();

    measured_speed none = priced_row(); // the same setup, now without guesses
    none.tok_s   = 21.9;
    none.guesses = 0;
    none.no_guess_ms_token = none.guess_ms_step = none.guess_tried_step = none.guess_kept_step = 0;
    measured_speed newer = priced_row();
    newer.tok_s             = 40;
    newer.no_guess_ms_token = 38;
    newer.guess_ms_step     = 61;
    newer.guess_tried_step  = 1.4;
    newer.guess_kept_step   = 1.05;

    // old with, new without: only the speed is new. also a second and a third time, and next to other setups
    std::string text = add_to_record(add_to_record("", pc, priced_row()), pc, full_row());
    for (int i = 0; i < 3; ++i) {
        text = add_to_record(text, pc, none);
        const std::vector<measured_speed> got = read_record(text, pc);
        CHECK(got.size() == 2 && same(got[0], full_row()) && no_price(got[0]));
        CHECK(got.size() == 2 && same(got[1], none) && got[1].guesses == 0 && same_price(got[1], priced_row()));
        CHECK(text.rfind(std::string(FIRST_LINE) + "\n", 0) == 0);
        // both older launchers read that file: the speed of the setup, and lines that they do not use
        for (const auto & rows : { old_launcher::read_125(text, pc), old_launcher::counted(text, pc).rows }) {
            CHECK(rows.size() == 4 && same(rows[0], full_row()) && same(rows[1], none));
            CHECK(rows.size() == 4 && rows[2].est_tok_s == 0 && rows[3].est_tok_s == 0);
        }
    }
    printf("a setup that runs without guessing now:\n%s", text.c_str());

    // old with, new with: the new ones, also after a time without guessing
    for (const auto & before : { add_to_record("", pc, priced_row()), text }) {
        const std::vector<measured_speed> got = read_record(add_to_record(before, pc, newer), pc);
        CHECK(!got.empty() && same(got.back(), newer) && same_price(got.back(), newer) && !same_price(got.back(), priced_row()));
    }

    // old without, new without: stays 0, and the file is the one of before this change
    const std::string plain = add_to_record(add_to_record("", pc, none), pc, none);
    CHECK(read_record(plain, pc).size() == 1 && no_price(read_record(plain, pc)[0]));
    CHECK_EQ_STR(plain, old_launcher::add_to_record("", pc, none));

    // the numbers of one setup never go to another one, whatever differs
    std::vector<measured_speed> others(5, none);
    others[0].context   = 16384;
    others[1].chat_bits = 4;
    others[2].profile   = "high";
    others[3].threads   = 8;
    others[4].model     = "kiwi";
    for (const auto & m : others) {
        CHECK(no_price(read_record(add_to_record(add_to_record("", pc, priced_row()), pc, m), pc).back()));
    }

    // a check that gave no speed keeps them as well, and the older v1.2.6 reads that file
    measured_speed tried = none;
    tried.tok_s = 0;
    const std::string skipped = add_to_record(text, pc, tried);
    CHECK(read_record(skipped, pc).size() == 2 && read_record(skipped, pc)[1].tok_s == 0 && same_price(read_record(skipped, pc)[1], priced_row()));
    CHECK(old_launcher::counted(skipped, pc).rows.size() == 4);
}

static void test_older_launchers_read_it() {
    const pc_print pc = test_print();
    // the copy above is the reader it stands for
    CHECK(old_launcher::read_125(add_to_record("", pc, full_row()), pc).size() == 1);
    CHECK(old_launcher::read_125(add_to_record("", pc, staged_row()), pc).empty());
    CHECK(old_launcher::counted(add_to_record("", pc, staged_row()), pc).rows.size() == 1);
    // a word that it does not know makes it refuse the whole file: why the numbers are not on the line of the setup
    const std::string plain = add_to_record("", pc, full_row());
    CHECK(old_launcher::read_125(replaced(plain, "est_tok_s=76.10", "est_tok_s=76.10 no_guess_ms_token=45.70"), pc).empty());
    CHECK(old_launcher::counted(replaced(plain, "est_tok_s=76.10", "est_tok_s=76.10 no_guess_ms_token=45.70"), pc).rows.empty());
    CHECK(old_launcher::read_125(replaced(plain, "end\n", "price 45.70\nend\n"), pc).empty());

    // both older launchers read a file with the numbers: every setup as it is, and two lines more
    const std::string text = add_to_record(add_to_record("", pc, priced_row()), pc, full_row());
    for (const auto & rows : { old_launcher::read_125(text, pc), old_launcher::counted(text, pc).rows }) {
        CHECK(rows.size() == 4 && same(rows[0], priced_row()) && same(rows[3], full_row()));
    }
    // v1.2.6 as first built also when there are stages or tries in it
    CHECK(old_launcher::counted(add_to_record(text, pc, tried_row()), pc).rows.size() == 5);

    // and the two lines change no number of its plan: they are rows without an estimate
    const plan_result base = base_plan();
    for (const setup & s : base.setups) {
        measured_speed m = row_of(s, 1.3 * s.est_tok_s);
        m.guesses = std::max(1, m.guesses);
        measured_speed priced = m;
        priced.no_guess_ms_token = 1200 / s.est_tok_s;
        priced.guess_ms_step     = 1700 / s.est_tok_s;
        priced.guess_tried_step  = 2.2;
        priced.guess_kept_step   = 1.2;
        const std::vector<measured_speed> then = old_launcher::read_125(add_to_record("", pc, m), pc);
        const std::vector<measured_speed> now  = old_launcher::read_125(add_to_record("", pc, priced), pc);
        CHECK(then.size() == 1 && now.size() == 3);
        const plan_result a = applied(base, then, test_pc());
        const plan_result b = applied(base, now, test_pc());
        for (size_t i = 0; i < base.setups.size(); ++i) {
            CHECK(unchanged(a.setups[i], b.setups[i]) && a.setups[i].speed_source == b.setups[i].speed_source);
        }
    }

    // an older launcher writes the file again after a measurement of its own: nothing is lost, and when it measures the
    // same setup, the two lines go together with the old speed
    const std::string kept = old_launcher::add_to_record(add_to_record("", pc, priced_row()), pc, full_row());
    std::vector<measured_speed> got = read_record(kept, pc);
    CHECK(got.size() == 2 && same_price(got[0], priced_row()) && same(got[1], full_row()));
    measured_speed newer = priced_row();
    newer.tok_s = 30;
    got = read_record(old_launcher::add_to_record(kept, pc, newer), pc);
    CHECK(got.size() == 2 && got[1].tok_s == 30 && no_price(got[1]));
}

static reply_timings reply_of(double written, double write_ms, double tried, double right) {
    reply_timings t;
    t.written  = written;
    t.write_ms = write_ms;
    t.tried    = tried;
    t.right    = right;
    return t;
}

static void test_no_guess_question() {
    setup s = tested_setup();
    const reply_timings with = reply_of(301, 131 * 69.8, 296, 169); // 300 tokens after the first one in 131 steps
    CHECK(near_to(reply_step_ms(with), 69.8));

    // switched off: nothing is asked, whatever the numbers are (the check is the one before this change)
    CHECK(no_guess_question(false, s, with, 1000).empty());

    const std::string body = no_guess_question(true, s, with, 1000);
    CHECK(has(body, "\"aidev_no_guess\":true}") && has(body, "\"cache_prompt\":false") && has(body, "refrigerator"));
    CHECK(body.compare(0, body.find("\"max_tokens\""), self_measure_question(20), 0, body.find("\"max_tokens\"")) == 0); // the same question
    for (const auto & other : { self_measure_warm_up(), self_measure_question(20), chat_request("x", 1, true) }) {
        CHECK(!has(other, "aidev_no_guess"));
    }

    // a setup that does not guess, or a reply in which nothing was guessed or that was too short
    s.guesses = 0;
    CHECK(no_guess_question(true, s, with, 1000).empty());
    s.guesses = 3;
    CHECK(no_guess_question(true, s, reply_of(301, 13710, 0, 0), 1000).empty());
    CHECK(no_guess_question(true, s, reply_of(5, 300, 3, 1), 1000).empty());
    CHECK(no_guess_question(true, s, reply_timings(), 1000).empty());

    // the time rule: at most 100 tokens, no longer than what is left, and not at all when fewer than 30 fit
    CHECK(asked_tokens(no_guess_question(true, s, reply_of(301, 131 * 20.0, 296, 169), 1000)) == 100);
    CHECK(no_guess_question(true, s, with, 0).empty() && no_guess_question(true, s, with, -3).empty());
    int asked = 0;
    int left  = 0;
    for (double step = 2; step < 2000; step *= 1.2) {
        for (double seconds = 0.25; seconds < SELF_MEASURE_LIMIT_S; seconds += 0.25) {
            const std::string one = no_guess_question(true, s, reply_of(301, 131 * step, 296, 169), seconds);
            if (one.empty()) {
                CHECK(30 * step > 0.74 * 1000 * std::min((double) SELF_MEASURE_REPLY_S, seconds));
                ++left;
                continue;
            }
            const int tokens = asked_tokens(one);
            CHECK(tokens >= 30 && tokens <= 100);
            CHECK(tokens * step <= 1000 * seconds && tokens * step <= 1000 * SELF_MEASURE_REPLY_S);
            ++asked;
        }
    }
    CHECK(asked > 100 && left > 100);
}

static void test_add_price() {
    const reply_timings with    = reply_of(301, 131 * 69.8, 296, 169);
    const reply_timings without = reply_of(100, 99 * 45.7, 0, 0);
    measured_speed      m       = self_measure_row(tested_setup(), reply_tok_s(with));
    const measured_speed before = m;
    CHECK(add_price(with, without, m));
    CHECK(near_to(m.no_guess_ms_token, 45.7) && near_to(m.guess_ms_step, 69.8) && near_to(m.guess_tried_step, 296 / 131.0) &&
          near_to(m.guess_kept_step, 169 / 131.0) && same(m, before));
    // the two sides of the rule (notes, 4.1), as whoever reads the row works them out: 2.29 words for the time of 1.53
    CHECK(near_to(1 + m.guess_kept_step, 2.29) && near_to(m.guess_ms_step / m.no_guess_ms_token, 1.527));

    measured_speed untouched = before;
    CHECK(!add_price(with, reply_timings(), untouched));                  // not asked, or no numbers came
    CHECK(!add_price(reply_timings(), without, untouched));
    CHECK(!add_price(with, reply_of(100, 4500, 20, 10), untouched));      // an engine that guessed anyway
    CHECK(!add_price(reply_of(301, 13710, 0, 0), without, untouched));    // nothing was guessed: there is no price
    CHECK(!add_price(with, reply_of(5, 200, 0, 0), untouched));           // too short
    // cut off by Enter or by the time limit: as many tokens as are asked for at least, or there is no price
    for (int written = 1; written < 30; ++written) {
        CHECK(!add_price(with, reply_of(written, (written - 1) * 45.7, 0, 0), untouched));
    }
    CHECK(no_price(untouched) && same(untouched, before));
    measured_speed tried = self_measure_row(tested_setup(), 0);           // skipped: no speed, no price
    CHECK(!add_price(with, without, tried) && no_price(tried));
    // numbers that the row has already stay when the new reply without guesses is too short
    measured_speed older = priced_row();
    CHECK(!add_price(with, reply_of(29, 28 * 30.0, 0, 0), older) && same_price(older, priced_row()));
    // the shortest reply that is asked for counts when it came to its end
    CHECK(asked_tokens(no_guess_question(true, tested_setup(), with, 30.5 * 69.8 / 750)) == 30);
    CHECK(add_price(with, reply_of(30, 29 * 45.7, 0, 0), older) && near_to(older.no_guess_ms_token, 45.7));

    // what the engine says, from the text of a reply without guesses: it has no draft_n
    reply_timings t;
    CHECK(read_timings("x" + timings_text(0, 15, 600, 100, 4524.3, 0, 0), t) && t.tried == 0);
    CHECK(add_price(with, t, untouched) && near_to(untouched.no_guess_ms_token, 45.7));
    CHECK(read_timings("x" + timings_text(0, 15, 600, 41, 1000, 30, 20), t) && t.tried == 30 && t.right == 20);
}

//
// v1.2.7: a setup on an untested card type
//

static setup untested_setup(const char * library) {
    setup s = tested_setup();
    s.backend       = library;
    s.untested_card = true;
    return s;
}

static measured_speed library_row(const char * library, double tok_s) {
    measured_speed m;
    CHECK(benchmark_row(untested_setup(library), { tok_s, tok_s, tok_s }, false, m));
    return m;
}

static void test_library_rows() {
    const pc_print pc = test_print();
    // the benchmark names the library, and only for such a setup
    for (const char * library : { "ROCm", "SYCL", "Metal", "OpenCL", "OpenVINO", "Vulkan" /* built-in graphics */ }) {
        const measured_speed m = library_row(library, 41.5);
        CHECK_EQ_STR(m.library, library);
        const std::string text = add_to_record("", pc, m);
        CHECK_EQ_STR(text, std::string(FIRST_LINE_127) + "\npc " + pc.pc + "\ncards " + pc.cards +
                           "\nsetup model=kiwi where=gpu profile=exact context=16384 chats=1 chat_bits=8 threads=1 guesses=3"
                           " tok_s=41.50 read_tok_s=0.00 card_cache_mib=0 read_batch=1024 est_tok_s=76.10 library=" + library + "\nend\n");
        const auto got = read_record(text, pc);
        CHECK(got.size() == 1 && same(got[0], m) && got[0].library == library);
        CHECK(old_launcher::read_125(text, pc).empty()); // the launchers before v1.2.7 do not use a file with such a line
    }
    setup tested = tested_setup();
    for (const char * library : { "CUDA", "Vulkan" }) {
        tested.backend = library;
        measured_speed m;
        CHECK(benchmark_row(tested, { 98.2, 98.2, 98.2 }, false, m));
        CHECK(m.library.empty() && !has(add_to_record("", pc, m), "library"));
    }

    // the same setup of a card that v1.2.6 knew and of two libraries: three rows, and each one replaces only its own
    std::string text = add_to_record("", pc, full_row());
    text = add_to_record(text, pc, library_row("ROCm", 41.5));
    text = add_to_record(text, pc, library_row("Vulkan", 33));
    CHECK(read_record(text, pc).size() == 3);
    text = add_to_record(text, pc, library_row("ROCm", 44));
    auto got = read_record(text, pc);
    CHECK(got.size() == 3);
    if (got.size() == 3) {
        CHECK(same(got[0], full_row()) && got[0].library.empty());
        CHECK(got[1].library == "Vulkan" && got[1].tok_s == 33);
        CHECK(got[2].library == "ROCm" && got[2].tok_s == 44);
    }
    text = add_to_record(text, pc, full_row());
    got  = read_record(text, pc);
    CHECK(got.size() == 3 && got[2].library.empty() && got[0].library == "Vulkan" && got[1].library == "ROCm");

    // with the stages of a long chat and with what a guessed word costs: every line of the setup names the library
    measured_speed full = priced_row();
    full.where        = "gpu";
    full.library      = "Metal";
    full.chat_step_ms = staged_row().chat_step_ms;
    text = add_to_record(add_to_record("", pc, full), pc, full_row());
    got  = read_record(text, pc);
    CHECK(got.size() == 2 && got[0].library == "Metal" && got[0].chat_step_ms.size() == 3 && same_price(got[0], full));
    CHECK(got.size() == 2 && got[1].library.empty() && no_price(got[1]));
    CHECK(has(text, " est_tok_s=27.50 library=Metal chat=2013:19.60,8104:19.95,16290:20.50\n"));
    size_t named = 0;
    for (size_t at = text.find(" library=Metal"); at != std::string::npos; at = text.find(" library=Metal", at + 1)) {
        ++named;
    }
    CHECK(named == 3);
    // a try without a result
    measured_speed tried = library_row("SYCL", 41.5);
    tried.tok_s = 0;
    got = read_record(add_to_record("", pc, tried), pc);
    CHECK(got.size() == 1 && got[0].tok_s == 0 && got[0].library == "SYCL");
}

static void test_damaged_library() {
    const pc_print    pc   = test_print();
    const std::string text = add_to_record("", pc, library_row("ROCm", 41.5));
    CHECK(read_record(text, pc).size() == 1);
    for (const char * bad : { " library=", " library=rocm", " library=HIP", " library=ROCm ", " library=ROCm x", " library=ROCm library=ROCm",
                              " library=CPU", "  library=ROCm", " Library=ROCm" }) {
        CHECK(read_record(replaced(text, " library=ROCm", bad), pc).empty());
    }
    CHECK(read_record(replaced(text, "where=gpu", "where=cpu"), pc).empty()); // the processor has no library
    // the word under the mark of an older version, and that mark without the word
    for (const char * older : { "version 1.2.5", "version 1.2.6" }) {
        CHECK(read_record(replaced(text, "version 1.2.7", older), pc).empty());
        CHECK(read_record(replaced(add_to_record("", pc, full_row()), "version 1.2.5", "version 1.2.7"), pc).empty());
    }
    // a file that cannot be read is replaced, as before
    const std::string again = add_to_record(replaced(text, " library=ROCm", " library=HIP"), pc, full_row());
    CHECK_EQ_STR(again, add_to_record("", pc, full_row()));
}

// a record that only has what v1.2.6 knew stays, letter for letter, what v1.2.6 wrote
static void test_libraries_and_older_launchers() {
    const pc_print    pc  = test_print();
    const std::string row = "setup model=kiwi where=gpu profile=exact context=16384 chats=1 chat_bits=8 threads=1 guesses=3"
                            " tok_s=98.20 read_tok_s=1700.50 card_cache_mib=0 read_batch=1024 est_tok_s=76.10";
    const std::string top = "\npc " + pc.pc + "\ncards " + pc.cards + "\n";
    const std::string of_125 = "aidevgen measured speeds, version 1.2.5" + top + row + "\nend\n";
    const std::string of_126 = "aidevgen measured speeds, version 1.2.6" + top + replaced(row, "context=16384", "context=32768") +
                               " chat=2013:19.60,8104:19.95,16290:20.50\nend\n";
    for (const std::string & old : { of_125, of_126 }) {
        const auto got = read_record(old, pc);
        CHECK(got.size() == 1 && got[0].library.empty());
        if (got.size() == 1) {
            CHECK_EQ_STR(add_to_record(old, pc, got[0]), old); // written back as it was
        }
        // a line with a library is added: the older rows stay as they are, under the new mark
        const std::string now = add_to_record(old, pc, library_row("Metal", 41.5));
        CHECK(now.rfind("aidevgen measured speeds, version 1.2.7\n", 0) == 0);
        CHECK(has(now, without_first_line(replaced(old, "end\n", ""))));
        CHECK(read_record(now, pc).size() == 2);
    }
}

// built-in graphics and the cards of the other libraries are not part of the PC's key: with them in it every PC that has
// built-in graphics would lose what it measured with v1.2.6
static void test_key_without_the_other_cards() {
    hw_info      hw = test_hw();
    hw_info::gpu g;
    g.backend       = "Vulkan";
    g.dev_name      = "Vulkan1";
    g.description   = "Intel(R) UHD Graphics 770";
    g.vram_total    = 32 * GiB;
    g.vram_free     = 30 * GiB;
    g.shared_memory = true;
    hw.other_gpus.push_back(g);
    g.backend       = "ROCm";
    g.dev_name      = "ROCm0";
    hw.other_gpus.push_back(g);
    const pc_print now = make_pc_print(hw, test_mem(), true), before = test_print();
    CHECK_EQ_STR(now.pc, before.pc);
    CHECK_EQ_STR(now.cards, before.cards);
    CHECK_EQ_STR(hardware_fingerprint(hw, test_mem()), hardware_fingerprint(test_hw(), test_mem()));
    CHECK(read_record(add_to_record("", before, full_row()), now).size() == 1);
}

static void test_no_check_by_itself_on_an_untested_card() {
    setup s = at_place(durian_plan(test_pc(), {}), place::hybrid);
    CHECK(self_measure_due(true, false, false, s, {}));
    s.untested_card = true;
    for (const bool json : { false, true }) {
        for (const bool asked : { false, true }) {
            CHECK(!self_measure_due(true, json, asked, s, {}));
        }
    }
}

int main() {
    test_round_trip();
    test_damaged();
    test_other_version();
    test_record_of_the_earlier_build();
    test_other_pc();
    test_replacement();
    test_benchmark_row();
    test_without_a_record();
    test_measured_and_corrected();
    test_factor_of_every_setup();
    test_factor();
    test_two_kinds();
    test_other_setups();
    test_card_memory_held();
    test_measuring_again();
    test_row_without_an_estimate();
    test_file_of_v125();
    test_new_rows();
    test_read_timings();
    test_chat_request();
    test_fill_stages();
    test_chat_fill();
    test_full_chat_term();
    test_chat_memory_counts();
    test_self_measure_due();
    test_self_measure_row();
    test_self_measure_time();
    test_self_measure_texts();
    test_own_replies();
    test_price_rows();
    test_price_rows_by_hand();
    test_price_is_kept();
    test_older_launchers_read_it();
    test_no_guess_question();
    test_add_price();
    test_library_rows();
    test_damaged_library();
    test_libraries_and_older_launchers();
    test_key_without_the_other_cards();
    test_no_check_by_itself_on_an_untested_card();
    return test_summary("test-aidevgen-launcher-measured");
}
