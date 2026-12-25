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
    return test_summary("test-aidevgen-launcher-measured");
}
