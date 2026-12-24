// v1.2.4 tests: help, help pages, start screen, lists, --dothemath, messages (tools/aidevgen-launcher/launcher-ui.cpp)
// standalone build (no CMake tree needed), from the repository root:
//   compile this file together with the plan's .cpp files (common/aidev-plan-*.cpp) and the launcher's pure
//   .cpp files (tools/aidevgen-launcher/launcher-*.cpp except launcher-main.cpp), with -I common -I tests
// most setups and plans are built by hand: the texts must not depend on what the plan decides. the screens that
// the user approved are compared as whole texts, with the real plan for the PC they show (64 GB, RTX 3060).
// "test-aidevgen-launcher-ui --print" prints the start screen, --dothemath, the help and the lists for that PC;
// "--print-pages" prints every help page and --dothemath --details.

#include "aidev-plan.h"
#include "launcher-ui.h"
#include "aidev-plan-test.h"

#include <cstring>
#include <vector>

using aidev_plan::answer;
using aidev_plan::pc_facts;
using aidev_plan::place;
using aidev_plan::plan_result;
using aidev_plan::setup;
using aidev_plan::user_choice;

//
// helpers
//

// line breaks and column padding removed, so a phrase is found however it was wrapped
static std::string flat(const std::string & s) {
    std::string out;
    for (const char c : s) {
        const bool space = c == ' ' || c == '\n';
        if (!space) {
            out += c;
        } else if (!out.empty() && out.back() != ' ') {
            out += ' ';
        }
    }
    return out;
}

static std::vector<std::string> lines_of(const std::string & s) {
    std::vector<std::string> v(1);
    for (const char c : s) {
        if (c == '\n') {
            v.emplace_back();
        } else {
            v.back() += c;
        }
    }
    return v;
}

// what every text a person sees must keep to
static void check_text(const std::string & s) {
    for (const std::string & line : lines_of(s)) {
        if (line.size() > 100) {
            fprintf(stderr, "too long (%d): %s\n", (int) line.size(), line.c_str());
        }
        CHECK(line.size() <= 100);
        CHECK(line.empty() || line.back() != ' ');
    }
    for (const char c : s) {
        CHECK(c == '\n' || (c >= ' ' && c <= '~'));
    }
    std::string low = flat(s);
    for (char & c : low) {
        c = (char) std::tolower((unsigned char) c);
    }
    for (const char * never : { "won't fit", "wont fit", "will not fit", "does not fit", "doesn't fit", "cannot fit" }) {
        CHECK(!has(low, never));
    }
    CHECK(!has(s, "\\"));
    CHECK(!has(s, "tok/s"));
    CHECK(!has(s, "tokens/s"));
}

// the start screen, the lists, the table without --details and the messages: plain words only
static void check_plain(const std::string & s) {
    check_text(s);
    // the option value itself is the one place for the word hybrid
    std::string       rest  = s;
    const std::string value = "--where hybrid";
    for (size_t at = rest.find(value); at != std::string::npos; at = rest.find(value)) {
        rest.erase(at, value.size());
    }
    for (const char * technical : { "hybrid", "GPU", "CPU", "RAM", "KL", "MiB", "expert", "VRAM", "0.099", "0.302" }) {
        if (has(rest, technical)) {
            fprintf(stderr, "technical word \"%s\" in: %s\n", technical, s.c_str());
        }
        CHECK(!has(rest, technical));
    }
}

// every word that looks like an option: "--" and what follows
static std::vector<std::string> option_words(const std::string & s) {
    std::vector<std::string> v;
    for (size_t at = s.find("--"); at != std::string::npos; at = s.find("--", at)) {
        size_t end = at + 2;
        while (end < s.size() && (std::isalnum((unsigned char) s[end]) || s[end] == '-' || s[end] == '_')) {
            ++end;
        }
        v.push_back(s.substr(at, end - at));
        at = end;
    }
    return v;
}

// how often the help lists an option: at the start of a cell (two spaces in front of it) or as a command. a
// sentence that only mentions it does not count, and neither do the examples (they use options)
static int times_listed(const std::string & help, const std::string & name) {
    std::string  s        = help;
    const size_t examples = s.find("\nEXAMPLES\n");
    if (examples != std::string::npos) {
        const size_t after = s.find("\n\n", examples + 1);
        s.erase(examples, after == std::string::npos ? std::string::npos : after - examples);
    }
    int count = 0;
    for (size_t at = s.find(name); at != std::string::npos; at = s.find(name, at + 1)) {
        const size_t end   = at + name.size();
        const bool   whole = end >= s.size() || s[end] == ' ' || s[end] == '\n';
        const bool   cell  = at >= 2 && s.compare(at - 2, 2, "  ") == 0;
        const bool   typed = at >= 9 && s.compare(at - 9, 9, "aidevgen ") == 0;
        count += whole && (cell || typed);
    }
    return count;
}

// true when the help and the list say the same: the help names no option the list lacks, and lists every option
// of the list: the four choices (one row per value) at least once, every other option exactly once
static bool help_matches(const std::string & help, const std::vector<option_row> & rows) {
    for (const auto & word : option_words(help)) {
        bool known = false;
        for (const auto & r : rows) {
            known = known || r.name == word;
        }
        if (!known) {
            return false;
        }
    }
    for (const auto & r : rows) {
        const int  count  = times_listed(help, r.name);
        const bool choice = r.group == "Model" || r.group == "Where" || r.group == "Profile" || r.group == "Context";
        if (choice ? count < 1 : count != 1) {
            return false;
        }
    }
    return true;
}

// the options of the program, in their order (launcher-options.h)
static std::vector<option_row> hand_rows() {
    return {
        { "--model", "NAME", "Model", "which AI model runs" },
        { "--where", "PLACE", "Where", "where it runs" },
        { "--profile", "NAME", "Profile", "quality against speed" },
        { "--context", "SIZE", "Context", "how much of a chat it remembers" },
        { "--chats", "N", "More", "N chats at the same time" },
        { "--threads", "N", "More", "use N processor threads" },
        { "--benchmark", "", "More", "measure the real speed, write a report, then stop" },
        { "--dothemath", "", "More", "shows every choice for this PC, with its speed" },
        { "--details", "", "More", "with --dothemath: also the technical reasons and the memory numbers" },
        { "--json", "", "Apps", "answers as data, one line per event; never asks a question" },
        { "--no-browser", "", "Apps", "does not open the chat page" },
        { "--port", "N", "Apps", "uses this port for the chat API" },
        { "--help", "", "Help", "shows all options" },
        { "--exact", "", "Older", "the same as --profile exact" },
        { "--force", "<plan>", "Older", "starts one fixed setup" },
        { "--redetect", "", "Older", "checks this PC again" },
    };
}

// the program's own list (launcher-options.cpp) is the new one
static bool new_options_are_in() {
    for (const auto & r : launcher_options()) {
        if (r.name == "--model") {
            return true;
        }
    }
    return false;
}

static aidev_plan::card_fact card(const char * description, int mib) {
    aidev_plan::card_fact c;
    c.backend       = "CUDA";
    c.dev_name      = "CUDA0";
    c.description   = description;
    c.mem_total     = mib * aidev_plan::MiB;
    c.vendor        = "nvidia";
    c.nvidia_series = 30;
    return c;
}

static pc_facts pc_of(double ram_gib, aidev_plan::drive_kind drive, int cores) {
    pc_facts pc;
    pc.ram_total   = (uint64_t) (ram_gib * (double) aidev_plan::GiB);
    pc.model_drive = drive;
    pc.cores       = cores;
    pc.logical     = cores * 2;
    pc.card_probe  = aidev_plan::probe_state::ok;
    return pc;
}

// 64 GB and one 12 GB card
static pc_facts pc_big() {
    pc_facts pc = pc_of(63.9, aidev_plan::drive_kind::ssd, 12);
    pc.cards.push_back(card("NVIDIA GeForce RTX 3060", 12288));
    pc.downloads_known = true;
    pc.downloaded      = { "cherry" };
    return pc;
}

// the PC of the approved screens: the same with every model on the drive
static pc_facts pc_approved() {
    pc_facts pc = pc_big();
    pc.downloaded.clear();
    for (const auto & m : aidev_plan::models()) {
        pc.downloaded.push_back(m.id);
    }
    return pc;
}

static pc_facts pc_16() {
    return pc_of(15.8, aidev_plan::drive_kind::ssd, 4);
}

// 8 GB and a 2 GB card
static pc_facts pc_small() {
    pc_facts pc = pc_of(7.9, aidev_plan::drive_kind::hdd, 4);
    pc.cards.push_back(card("NVIDIA GeForce GTX 1050", 2048));
    return pc;
}

static pc_facts pc_32() {
    return pc_of(31.8, aidev_plan::drive_kind::unknown, 8);
}

static setup make(const char * model, place where, const char * profile, answer ans, double tok_s,
                  const char * in_memory, const char * reason, const char * next = "", bool tested = true) {
    setup s;
    s.model       = model;
    s.where       = where;
    s.profile     = profile;
    s.ans         = ans;
    s.est_tok_s   = tok_s;
    s.in_memory   = in_memory;
    s.reason      = reason;
    s.next        = next;
    s.tested_kind = tested;
    return s;
}

static plan_result plan_of(std::vector<setup> setups) {
    plan_result p;
    p.setups      = std::move(setups);
    p.recommended = p.setups.empty() ? -1 : 0;
    return p;
}

static const char * const ALL_HERE = "Everything a word needs is on the card or in RAM.";

static plan_result plan_big() {
    return plan_of({
        make("cherry", place::hybrid, "exact", answer::full_speed, 93, "everything", ALL_HERE),
        make("durian", place::hybrid, "exact", answer::full_speed, 96, "everything", ALL_HERE),
        make("kiwi", place::gpu, "exact", answer::full_speed, 104, "everything",
             "The whole model except the word tables is on the card.", "", false),
        make("mango", place::cpu, "balanced", answer::slower, 6.2, "41% of experts",
             "Mango runs fully with 32 GB of RAM free for it, so part is read from the drive here.",
             "aidevgen --model kiwi", false),
    });
}

static plan_result plan_16() {
    return plan_of({
        make("kiwi", place::cpu, "balanced", answer::slower, 10.4, "71% of experts",
             "Kiwi runs fully with 24 GB of RAM. This PC has 16 GB, so part is read from the drive."),
        make("ternberry", place::cpu, "balanced", answer::slower, 8, "60% of experts",
             "Part of Ternberry is read from the drive."),
        make("durian", place::cpu, "balanced", answer::slower, 5.4, "38% of experts",
             "Part of Durian is read from the drive."),
        make("mango", place::cpu, "balanced", answer::slower, 3.5, "22% of experts",
             "Mango runs fully with 32 GB of RAM. This PC has 16 GB, so part is read from the drive. Kiwi is "
             "faster here.", "aidevgen --model kiwi"),
    });
}

static plan_result plan_small() {
    return plan_of({
        make("kiwi", place::cpu, "balanced", answer::slower, 2.3, "24% of experts",
             "Kiwi needs far more than 8 GB to stay in memory, so most of it is read from the drive."),
        make("kiwi", place::hybrid, "balanced", answer::slower, 2.2, "30% of experts",
             "The 2 GB card is too small to hold experts.", "", false),
        make("mango", place::cpu, "balanced", answer::very_slow, 0.45, "8% of experts",
             "Not even the part used for every word fits comfortably.", "aidevgen --model kiwi", false),
        make("durian", place::cpu, "balanced", answer::cannot_run, 0, "",
             "The drive has 12 GB free and Durian needs 27.4 GB.", "aidevgen --model kiwi", false),
    });
}

static plan_result plan_32() {
    plan_result p = plan_of({
        make("kiwi", place::cpu, "balanced", answer::full_speed, 30, "everything", ALL_HERE),
        make("mango", place::cpu, "balanced", answer::full_speed, 28, "everything", ALL_HERE),
        make("durian", place::cpu, "balanced", answer::slower, 19, "90% of experts",
             "A small part of Durian is read from the drive."),
        make("cherry", place::cpu, "turbo", answer::slower, 0, "88% of experts",
             "Cherry without a card runs on the processor.", "", false),
        make("ternberry", place::cpu, "balanced", answer::full_speed, 41, "everything", ALL_HERE),
    });
    p.setups.back().chats = 4;
    return p;
}

//
// tests
//

static void test_help() {
    const std::vector<option_row> rows = hand_rows();
    const std::string             help = help_text_from(rows);
    check_text(help);

    // the approved text, whole
    CHECK_EQ_STR(help, R"(aidevgen runs an AI model on this PC and opens a chat page in the browser.

START
  aidevgen                    picks the best setup for this PC and shows it. Enter starts it.
  aidevgen --dothemath        shows every choice for this PC, with its speed.
  aidevgen --model kiwi       starts Kiwi at once, no questions.

YOU CAN CHOOSE FOUR THINGS (leave any out and aidevgen picks it)

1. The AI model
  --model mango        Mango                 best quality     34.1 GB
  --model cherry       Cherry                best quality     31.1 GB
  --model kiwi         Kiwi                  good quality     21.2 GB
  --model durian       Durian (uncensored)   very good        27.4 GB   only if you ask for it
  --model ternberry    Ternberry             lower quality    17.3 GB

2. Where it runs
  --where cpu          processor only; works on every PC
  --where hybrid       graphics card, with memory behind it
  --where gpu          graphics card only; for a model that fits on the card

3. Quality against speed
  --profile exact          the model's own output, unchanged
  --profile exact_fast     like exact, faster on the processor
  --profile high           small quality cost
  --profile balanced       small quality cost
  --profile fast | faster | turbo | turbo_plus      faster, quality not checked

4. How much of a chat it remembers
  --context 8k         about 6,100 words of one chat; the usual size
  --context 16k | 32k | 64k | 128k      longer chats; they need more memory

MORE OPTIONS
  --chats N            N chats at the same time
  --threads N          use N processor threads
  --benchmark          measure the real speed, write a report, then stop
  --details            with --dothemath: also the technical reasons and the memory numbers

FOR APPS
  --json               answers as data, one line per event; never asks a question
  --no-browser         does not open the chat page
  --port N             uses this port for the chat API

HELP ON ONE OPTION
  aidevgen --help model  (also: where, profile, context, chats, threads, benchmark, dothemath, json)

EXAMPLES
  aidevgen --model kiwi
  aidevgen --model durian --where cpu --profile balanced
  aidevgen --model kiwi --where cpu --profile balanced --context 64k
  aidevgen --model kiwi --where cpu --port 8090 --no-browser --json

OLDER OPTIONS (still work)
  --exact     --force <plan>     --redetect

GOOD TO KNOW
  The model does not have to fit in memory. Memory size decides how fast it runs.
  Keep the aidevgen window open while you chat; closing it stops the AI.
  The chat page opens at http://127.0.0.1:8080
)");
    for (const auto & p : aidev_plan::profiles()) {
        CHECK(has(help, p.name) == p.offered);
    }
    for (const auto & m : aidev_plan::models()) {
        CHECK(!has(help, m.kl_exact)); // the numbers are on the page of --model
    }

    // the help and the options list say the same, and the check notices when they do not
    CHECK(help_matches(help, rows));
    for (const auto & without : rows) {
        std::vector<option_row> fewer;
        for (const auto & r : rows) {
            if (r.name != without.name) {
                fewer.push_back(r);
            }
        }
        CHECK(!help_matches(help, fewer)); // the help names an option the list lacks
        if (without.name != "--model") { // START names that one too
            CHECK(!help_matches(help_text_from(fewer), rows)); // an option of the list is missing from the help
        }
    }
    std::vector<option_row> twice = rows;
    twice.push_back(rows[4]);
    CHECK(!help_matches(help_text_from(twice), twice)); // listed twice

    // an option of a group added later shows up by itself, and a long line goes on in its column
    std::vector<option_row> more = rows;
    more.push_back({ "--later", "", "New", "something new that needs a long line to explain, longer than the window "
                                           "is wide, so that it goes on under itself" });
    const std::string help_more = help_text_from(more);
    check_text(help_more);
    CHECK(has(help_more, "\n  --later              something new"));
    CHECK(has(help_more, "\n                       "));
    CHECK(help_matches(help_more, more));

    // after merge: the program's own list (launcher-options.cpp) is the new one only with the options lane in
    CHECK_EQ_STR(help_text_v2(), help_text_from(launcher_options()));
    if (new_options_are_in()) {
        check_text(help_text_v2());
        CHECK(help_matches(help_text_v2(), launcher_options()));
    } else {
        printf("note: launcher_options() is still the old list, so it was not compared with the help\n");
    }
}

static void test_help_pages() {
    CHECK_EQ_STR(help_topic_text("model"), R"(--model NAME     which AI model runs

  --model mango        Mango                 best quality     34.1 GB    exact 0.099
  --model cherry       Cherry                best quality     31.1 GB    exact 0.092
  --model kiwi         Kiwi (1-bit)          good quality     21.2 GB    exact 0.302
  --model durian       Durian (uncensored)   very good        27.4 GB    exact 0.201
  --model ternberry    Ternberry (ternary)   lower quality    17.3 GB    exact 0.586

  Left out:   aidevgen picks the model for this PC. Durian only when you ask for it.
  Size:       the download on the first start; after that it is reused.
  The number: difference from the original model. Smaller is better.
  Example:    aidevgen --model kiwi
)");
    CHECK_EQ_STR(help_topic_text("context"), R"(--context SIZE     how much of one chat the AI keeps in mind

  --context 8k       about 6,100 words     0.2 GB    the usual size
  --context 16k      about 12,000 words    0.5 GB
  --context 32k      about 25,000 words    0.9 GB
  --context 64k      about 49,000 words    1.9 GB
  --context 128k     about 98,000 words    3.8 GB

  Left out:   8k.
  Size:       k means 1024 tokens; a token is a piece of a word. A plain number of tokens works too.
              The largest is 1m.
  Memory:     a longer chat takes memory where the model runs: on the graphics card, or in the PC's
              memory when the processor does the work. The GB are estimates for one chat.
  Reading:    a long text is read far more slowly on the processor than on a graphics card. A text
              that fills a 64k chat takes minutes there before the reply starts.
  Chats:      with --chats N every chat gets this size.
  Full chat:  aidevgen says so. Start a new chat, or start aidevgen with a larger --context.
  Example:    aidevgen --model kiwi --context 64k
)");
    CHECK_EQ_STR(help_topic_text("where"), R"(--where PLACE     where the AI model runs

  --where cpu        processor only; works on every PC
  --where hybrid     graphics card, with memory behind it
  --where gpu        graphics card only; for a model that fits on the card

  Left out:   aidevgen picks for this PC: the graphics card when it helps, else the processor.
  hybrid:     fastest when the model is bigger than the card.
  gpu:        a model that is bigger than the card runs as hybrid. aidevgen says so.
  No card:    gpu and hybrid run on the processor then. aidevgen says so.
  Example:    aidevgen --model kiwi --where cpu
)");

    // every option has a page, all in one layout: what it is, "Left out:", "Example:" as the last line
    const std::vector<option_row> rows = hand_rows();
    for (const auto & r : rows) {
        const std::string topic = r.name.substr(2);
        const std::string page  = help_topic_text(topic);
        check_text(page);
        const std::vector<std::string> lines = lines_of(page);
        CHECK(lines.size() > 4 && lines[1].empty() && lines.back().empty());
        CHECK(page.rfind("--", 0) == 0 && has(lines[0], "     "));
        CHECK(has(page, "\n  Left out:   "));
        CHECK(lines.size() > 2 && lines[lines.size() - 2].rfind("  Example:    aidevgen --", 0) == 0);
        CHECK(has(page, r.name)); // a shared page explains each of its options
        // every fact starts in the same column
        for (const auto & l : lines) {
            const size_t colon = l.find(":  ");
            if (l.rfind("  ", 0) == 0 && l.size() > 14 && l[2] != ' ' && l[2] != '-' && colon != std::string::npos && colon < 13) {
                CHECK(l[13] == ' ' && l[14] != ' ');
            }
        }
        // no page names an option that does not exist
        for (const auto & word : option_words(page)) {
            bool known = false;
            for (const auto & o : rows) {
                known = known || o.name == word;
            }
            if (!known) {
                fprintf(stderr, "page %s names %s\n", topic.c_str(), word.c_str());
            }
            CHECK(known);
        }
        CHECK_EQ_STR(help_topic_text(r.name), page); // as typed: `--help --model`
        CHECK_EQ_STR(closest_help_topic(topic), topic);
    }
    CHECK_EQ_STR(help_topic_text("details"), help_topic_text("dothemath"));
    CHECK_EQ_STR(help_topic_text("no-browser"), help_topic_text("json"));
    CHECK_EQ_STR(help_topic_text("port"), help_topic_text("json"));
    CHECK_EQ_STR(help_topic_text("MODEL"), help_topic_text("model"));

    // the values come from the tables
    const std::string profile = help_topic_text("profile");
    for (const auto & p : aidev_plan::profiles()) {
        CHECK(has(profile, "\n  --profile " + p.name + " ") == p.offered);
    }
    for (const auto & m : aidev_plan::models()) {
        CHECK(has(flat(profile), m.name + " " + m.kl_exact + " and " + m.kl_balanced));
    }
    CHECK(has(profile, "  --profile exact_fast     like exact, faster on the processor; same replies in every test so far\n"));
    CHECK(has(profile, "  --profile turbo_plus     fastest, expect some worse replies\n"));
    {
        // every row has words that fit its own warning; the known-broken one is never offered but can be typed
        const aidev_plan::profile_row * broken = aidev_plan::find_profile("extra_fast");
        CHECK(broken != nullptr && !broken->offered && broken->warn == 3);
        if (broken != nullptr) {
            CHECK_EQ_STR(profile_note_text(*broken),
                         "extra_fast: known to give broken replies. For the model's own output use --profile exact.");
        }
        const aidev_plan::profile_row * unchecked = aidev_plan::find_profile("fast");
        CHECK(unchecked != nullptr && has(profile_note_text(*unchecked), "fast: faster, quality not checked."));
        for (const auto & p : aidev_plan::profiles()) {
            CHECK((p.warn >= 3) == has(profile_note_text(p), "broken"));
        }
    }
    const std::string json = help_topic_text("json");
    for (const char * code : { "0 = fine", "1 = another", "2 = wrong", "3 = cannot run", "4 = the down", "5 = the AI", "6 = the port" }) {
        CHECK(has(json, code));
    }
    CHECK(has(json, "AIDEVGEN_NO_BROWSER=1") && has(json, "8080 to 8089") && has(json, "1024 to 65535"));
    CHECK(has(help_topic_text("force"), "\n  --force cpu-kiwi\n"));
    CHECK(has(flat(help_topic_text("help")), "model, where, profile, context, chats, threads, benchmark, dothemath, details, json,"));

    for (const char * unknown : { "", "--", "lemon", "modle", "kiwi", "C:/my file.txt" }) {
        CHECK_EQ_STR(help_topic_text(unknown), "");
    }

    const struct { const char * typed; const char * topic; } slips[] = {
        { "modle", "model" }, { "mdel", "model" }, { "models", "model" }, { "--Modell", "model" }, { "wher", "where" },
        { "profil", "profile" }, { "contxt", "context" }, { "context", "context" }, { "chat", "chats" }, { "thread", "threads" },
        { "bencmark", "benchmark" }, { "dothemaths", "dothemath" }, { "jsn", "json" }, { "nobrowser", "no-browser" },
        { "prot", "port" }, { "forse", "force" },
        { "", "" }, { "-", "" }, { "xyz", "" }, { "temperature", "" }, { "a-very-long-word-that-is-no-option-at-all", "" },
    };
    for (const auto & v : slips) {
        CHECK_EQ_STR(closest_help_topic(v.typed), v.topic);
    }

    // after merge: every option of the program's own list has a page
    if (new_options_are_in()) {
        for (const auto & r : launcher_options()) {
            CHECK(!help_topic_text(r.name.substr(2)).empty());
        }
    }
}

static void test_facts() {
    CHECK_EQ_STR(facts_text(pc_big()), "Your PC: 64 GB memory, 12-core processor, graphics card RTX 3060 (12 GB)");
    CHECK_EQ_STR(facts_text(pc_16()), "Your PC: 16 GB memory, 4-core processor, no graphics card");
    CHECK_EQ_STR(facts_text(pc_small()), "Your PC: 8 GB memory, 4-core processor, graphics card GTX 1050 (2 GB)");
    CHECK_EQ_STR(facts_text(pc_32()), "Your PC: 32 GB memory, 8-core processor, no graphics card");

    // sizes as people know them: built-in graphics takes a share, an unusual size stays what it is
    CHECK(has(facts_text(pc_of(15.4, aidev_plan::drive_kind::ssd, 1)), "Your PC: 16 GB memory, 1-core processor,"));
    CHECK(has(facts_text(pc_of(7.4, aidev_plan::drive_kind::ssd, 4)), "7 GB memory"));
    CHECK(has(facts_text(pc_of(35.9, aidev_plan::drive_kind::ssd, 4)), "36 GB memory"));
    CHECK(has(facts_text(pc_of(47.8, aidev_plan::drive_kind::removable, 4)), "48 GB memory,"));
    CHECK_EQ_STR(facts_text(pc_of(127.7, aidev_plan::drive_kind::ssd, 0)), "Your PC: 128 GB memory, no graphics card");

    // a check that failed or hung is not "no card"
    for (const auto state : { aidev_plan::probe_state::failed, aidev_plan::probe_state::timed_out }) {
        pc_facts pc = pc_16();
        pc.card_probe = state;
        const std::string s = facts_text(pc);
        CHECK_EQ_STR(s, "Your PC: 16 GB memory, 4-core processor\nCould not check the graphics card.");
        pc.card_message = "Update the graphics driver to use the card.";
        CHECK_EQ_STR(facts_text(pc), "Your PC: 16 GB memory, 4-core processor\nUpdate the graphics driver to use the card.");
    }
    pc_facts skipped = pc_16();
    skipped.card_probe = aidev_plan::probe_state::not_run;
    CHECK_EQ_STR(facts_text(skipped), "Your PC: 16 GB memory, 4-core processor");

    // two cards, one of them not usable
    pc_facts two = pc_big();
    two.cards.push_back(card("NVIDIA GeForce GTX 780", 3072));
    two.cards.back().usable  = false;
    two.cards.back().why_not = "This version needs a GeForce 10 series card or newer, and this older card is left "
                               "out of every setup.";
    const std::string s = facts_text(two);
    check_plain(s);
    CHECK(has(flat(s), "graphics cards RTX 3060 (12 GB), GTX 780 (3 GB, not used)"));
    CHECK(has(flat(s), "GTX 780 is not used: This version needs a GeForce 10 series card"));

    // an older card that works through its second entry is named once, without "not used"
    pc_facts old = pc_16();
    old.cards.push_back(card("NVIDIA GeForce GTX 970", 4096));
    old.cards.back().backend = "Vulkan";
    old.cards.push_back(card("NVIDIA GeForce GTX 970", 4096));
    old.cards.back().usable  = false;
    old.cards.back().why_not = "This version of aidevgen was not built for this graphics card.";
    CHECK_EQ_STR(facts_text(old), "Your PC: 16 GB memory, 4-core processor, graphics card GTX 970 (4 GB)");
    old.cards.erase(old.cards.begin()); // no second entry: it is listed and says why it is not used
    CHECK(has(flat(facts_text(old)), "graphics card GTX 970 (4 GB, not used) GTX 970 is not used: This version"));
    old.cards[0].mem_total = 0; // size not known
    CHECK(has(flat(facts_text(old)), "graphics card GTX 970 (not used) GTX 970"));

    // names from the system are shortened and kept to plain ASCII
    pc_facts other = pc_16();
    other.cards.push_back(card("Intel(R) Arc(TM) A770 Graphics", 16384));
    other.cards.push_back(card("AMD Radeon RX 6700 XT (RADV NAVI22)", 12272));
    other.cards.push_back(card("Caf\xc3\xa9 card\xc2\xae", 512));
    const std::string o = facts_text(other);
    check_text(o);
    CHECK(has(flat(o), "graphics cards Arc A770 Graphics (16 GB), Radeon RX 6700 XT (12 GB), Caf card (512 MB)"));
}

static void test_titles_and_answers() {
    const plan_result big = plan_big();
    CHECK_EQ_STR(setup_title(big.setups[0]), "Cherry on the graphics card, profile exact");
    CHECK_EQ_STR(setup_title(big.setups[2]), "Kiwi on the graphics card, profile exact");
    CHECK_EQ_STR(setup_title(big.setups[3]), "Mango on the processor, profile balanced");

    CHECK_EQ_STR(answer_text(big.setups[0]), "");
    CHECK_EQ_STR(answer_text(plan_16().setups[3]),
                 "Part of the model is read from the drive while replying. It still runs.\n"
                 "Faster on this PC:  aidevgen --model kiwi");
    CHECK(!has(answer_text(plan_16().setups[1]), "Faster on this PC"));
    CHECK_EQ_STR(answer_text(plan_small().setups[2]),
                 "The memory is very small for this model. It still runs.\n"
                 "Faster on this PC:  aidevgen --model kiwi");
    CHECK_EQ_STR(answer_text(plan_small().setups[3]),
                 "There is no room on the drive to download the model.\n"
                 "Free space on the drive (Durian needs 27.4 GB), then start again.\n"
                 "Or type:  aidevgen --model kiwi");
    for (const answer a : { answer::slower, answer::very_slow, answer::cannot_run }) {
        check_plain(answer_text(make("kiwi", place::cpu, "balanced", a, 1, "", "")));
    }

    // a place that had to change
    setup moved = big.setups[0];
    CHECK_EQ_STR(changed_place_text(moved), "");
    moved.changed_where = true;
    CHECK_EQ_STR(changed_place_text(moved),
                 "Cherry needs more than the graphics card has free, so the PC's memory works behind it.");
    moved.where = place::cpu;
    CHECK_EQ_STR(changed_place_text(moved), "No graphics card can be used for this, so the processor does the work.");

    const setup cherry = big.setups[0];
    const setup on_cpu = make("cherry", place::cpu, "exact", answer::slower, 5, "", "");
    const std::string down = step_down_text(cherry, on_cpu);
    check_plain(down);
    CHECK_EQ_STR(down, "Cherry did not start on the graphics card. Trying the processor now, which is slower.");

    setup first = cherry;
    first.card_cache_mib = 7000;
    setup second = cherry;
    second.card_cache_mib = 5000;
    CHECK(has(step_down_text(first, second), "Trying again with less on the graphics card."));
    first.devices  = { "CUDA0", "CUDA1" };
    second.devices = { "CUDA0" };
    CHECK(has(step_down_text(first, second), "Trying again with only the main graphics card."));
    CHECK_EQ_STR(step_down_text(on_cpu, on_cpu), "Cherry did not start on the processor. Trying again with less in memory.");
    const setup hybrid_from_gpu = make("kiwi", place::hybrid, "exact", answer::full_speed, 9, "", "");
    CHECK_EQ_STR(flat(step_down_text(big.setups[2], hybrid_from_gpu)),
                 "Kiwi did not start on the graphics card. Trying again with a part of the model in the PC's memory.");
    CHECK(has(flat(step_down_text(cherry, big.setups[3])), "Trying Mango on the processor now, profile balanced, which is"));
}

// "about 63" for the setup of the plan that runs this model on the card or on the processor
static std::string speed_of(const plan_result & plan, const char * model, bool card) {
    for (const auto & s : plan.setups) {
        if (s.model == model && (s.where != place::cpu) == card) {
            char buf[32];
            snprintf(buf, sizeof(buf), "about %.0f", s.est_tok_s);
            return buf;
        }
    }
    return "?";
}

// every "{cherry card}" / "{cherry processor}" of an approved text becomes the plan's own number
static std::string with_speeds(std::string text, const plan_result & plan) {
    for (const auto & m : aidev_plan::models()) {
        for (const bool card : { true, false }) {
            const std::string mark = "{" + m.id + (card ? " card}" : " processor}");
            for (size_t at = text.find(mark); at != std::string::npos; at = text.find(mark)) {
                text.replace(at, mark.size(), speed_of(plan, m.id.c_str(), card));
            }
        }
    }
    return text;
}

static const char * const KEYS = R"(Enter = start it
M = choose another AI model
W = choose where it runs (graphics card or processor)
P = choose quality against speed
C = choose how much of a chat it remembers
D = show every choice for this PC, with its speed
H = help          Q = quit)";

static void test_screen() {
    // the approved screen, with the real plan for that PC
    const plan_result approved = aidev_plan::make_plan(pc_approved(), user_choice());
    CHECK_EQ_STR(screen_text(pc_approved(), approved), with_speeds(
R"(Your PC: 64 GB memory, 12-core processor, graphics card RTX 3060 (12 GB)

Best for your PC:
   Cherry     best quality     {cherry card} tokens a second     uses the graphics card
   Already downloaded.
   Same as typing:  aidevgen --model cherry

)", approved) + KEYS);

    // the command is the shortest one that gives this setup: only what aidevgen would pick otherwise is in it
    const auto command = [](const pc_facts & pc, const user_choice & c) {
        const std::string s    = screen_text(pc, aidev_plan::make_plan(pc, c));
        check_text(s);
        const std::string mark = "   Same as typing:  ";
        const size_t      at   = s.find(mark);
        return at == std::string::npos ? "" : s.substr(at + mark.size(), s.find('\n', at) - at - mark.size());
    };
    user_choice c;
    c.model = "kiwi";
    CHECK_EQ_STR(command(pc_approved(), c), "aidevgen --model kiwi");
    c.where = place::cpu;
    CHECK_EQ_STR(command(pc_approved(), c), "aidevgen --model kiwi --where cpu");
    c.profile = "exact";
    CHECK_EQ_STR(command(pc_approved(), c), "aidevgen --model kiwi --where cpu --profile exact");
    CHECK_EQ_STR(command(pc_16(), c), "aidevgen --model kiwi --profile exact"); // no card: the processor anyway
    c.profile = "balanced";
    CHECK_EQ_STR(command(pc_approved(), c), "aidevgen --model kiwi --where cpu");
    c.chats   = 2;
    c.threads = 6;
    CHECK_EQ_STR(command(pc_approved(), c), "aidevgen --model kiwi --where cpu --chats 2 --threads 6");

    // 16 GB without a card: part is read from the drive, one line says so
    const std::string s16 = screen_text(pc_16(), plan_16());
    check_plain(s16);
    CHECK(has(s16, "no graphics card\n\nBest for your PC:\n"
                   "   Kiwi     good quality     about 10 tokens a second     processor only\n"
                   "   slower       Part of the model is read from the drive while replying. It still runs.\n"
                   "   Same as typing:  aidevgen --model kiwi\n\n"));
    CHECK(has(s16, KEYS));

    const std::string small = screen_text(pc_small(), plan_small());
    check_plain(small);
    CHECK(has(small, "about 2.3 tokens a second"));

    const std::string s32 = screen_text(pc_32(), plan_32());
    check_plain(s32);
    CHECK(has(s32, "   Kiwi     good quality     about 30 tokens a second     processor only\n   Same as typing:"));

    plan_result one = plan_of({ plan_small().setups[2] });
    const std::string very = screen_text(pc_small(), one);
    check_plain(very);
    CHECK(has(very, "   Mango     best quality     about 0.45 tokens a second     processor only\n"
                    "   very slow    The memory is very small for this model. It still runs.\n"));

    // no room on the drive: never called the best
    one = plan_of({ plan_small().setups[3] });
    one.setups[0].to_download = 27393094144ll;
    const std::string cannot = screen_text(pc_small(), one);
    check_plain(cannot);
    CHECK(has(cannot, "This one cannot run yet:\n   Durian (uncensored)     very good quality     no speed estimate     processor only\n"
                      "   cannot run   There is no room on the drive to download the model.\n"
                      "   Downloads 27.4 GB first. This happens only once.\n"));
    CHECK(!has(cannot, "Best for your PC"));

    // no estimate, several chats, a place that had to change
    one = plan_of({ plan_32().setups[3] });
    CHECK(has(screen_text(pc_32(), one), "     no speed estimate     "));
    CHECK(has(screen_text(pc_32(), one), " --profile turbo"));
    one = plan_of({ plan_32().setups[4] });
    CHECK(has(screen_text(pc_32(), one), "about 41 tokens a second"));
    CHECK(has(screen_text(pc_32(), one), "\n   4 chats at the same time. The speed is for all of them together.\n"));
    CHECK(has(screen_text(pc_32(), one), " --chats 4"));
    one = plan_of({ plan_big().setups[0] });
    one.setups[0].changed_where = true;
    check_plain(screen_text(pc_big(), one));
    CHECK(has(screen_text(pc_big(), one), "\n   " + changed_place_text(one.setups[0]) + "\n"));
    CHECK(has(math_text(pc_big(), one), "\n     " + changed_place_text(one.setups[0]) + "\n"));

    const std::string empty = screen_text(pc_16(), plan_result());
    check_plain(empty);
    CHECK(has(empty, "nothing it can start"));
    CHECK(has(empty, KEYS));
}

// what is true for every table: each block, the numbers, and --details
static void check_math(const pc_facts & pc, const plan_result & plan) {
    const std::string      s     = math_text(pc, plan);
    const std::vector<int> order = table_order(plan);
    check_plain(s);
    CHECK(has(s, facts_text(pc) + "\n\nBEST FOR YOUR PC\n  1  "));
    CHECK(has(s, "\n\nSpeeds are estimates. A token is a piece of a word.\n"));
    CHECK(!order.empty() && order[0] == plan.recommended);

    // every number stands in front of its own setup, once, and every model is in the table
    std::vector<bool> seen(plan.setups.size(), false);
    for (size_t i = 0; i < order.size(); ++i) {
        const setup &     st     = plan.setups[(size_t) order[i]];
        const std::string number = (i + 1 < 10 ? "\n  " : "\n ") + std::to_string(i + 1) + "  ";
        const size_t      at     = s.find(number + aidev_plan::find_model(st.model)->name);
        CHECK(at != std::string::npos);
        const std::string row = at == std::string::npos ? "" : s.substr(at + 1, s.find('\n', at + 1) - at - 1);
        CHECK(has(row, st.where == place::cpu ? "processor only" : "graphics card"));
        CHECK(!seen[(size_t) order[i]]);
        seen[(size_t) order[i]] = true;
    }
    for (size_t i = 0; i < plan.setups.size(); ++i) {
        if (!seen[i]) { // only a second way to use the card is left out
            CHECK(plan.setups[i].where != place::cpu);
        }
    }

    // --details adds lines and changes none
    const std::string details = math_text(pc, plan, true, true);
    check_text(details);
    const std::vector<std::string> longer = lines_of(details);
    size_t at = 0;
    for (const auto & line : lines_of(s)) {
        while (at < longer.size() && longer[at] != line) {
            ++at;
        }
        CHECK(at < longer.size());
        ++at;
    }
    for (const int i : order) {
        const setup & st = plan.setups[(size_t) i];
        CHECK(has(details, "\n     Command:  " + setup_command(st) + "\n"));
        CHECK(has(flat(details), "Why: " + flat(st.reason)));
        CHECK(st.in_memory.empty() || has(flat(details), "In memory: " + st.in_memory + "."));
    }
    CHECK(!has(s, "Command:") && !has(s, "Why:"));
}

static void test_math() {
    // the approved table, with the real plan for that PC
    const plan_result approved = aidev_plan::make_plan(pc_approved(), user_choice());
    CHECK_EQ_STR(math_text(pc_approved(), approved), with_speeds(
R"(Your PC: 64 GB memory, 12-core processor, graphics card RTX 3060 (12 GB)

BEST FOR YOUR PC
  1  Cherry                 best quality     {cherry card} tokens a second    uses the graphics card
     To start it, type:  aidevgen --model cherry

OTHER AI MODELS YOU CAN RUN      quality        speed on your PC     uses
  2  Mango                       best           {mango card}             graphics card
  3  Durian (uncensored)         very good      {durian card}             graphics card
  4  Kiwi                        good           {kiwi card}             graphics card
  5  Ternberry                   lower          {ternberry card}             graphics card

WITHOUT THE GRAPHICS CARD (slower)
  6  Kiwi                        good           {kiwi processor}             processor only
  7  Durian (uncensored)         very good      {durian processor}             processor only
  8  Ternberry                   lower          {ternberry processor}             processor only
  9  Mango                       best           {mango processor}             processor only
 10  Cherry                      best           {cherry processor}             processor only

Speeds are estimates. A token is a piece of a word.

Type a number and press Enter to start it.
Type T and a number to measure the real speed first.        Q = quit)", approved));

    check_math(pc_approved(), approved);
    check_math(pc_big(), plan_big());
    check_math(pc_16(), plan_16());
    check_math(pc_small(), plan_small());
    check_math(pc_32(), plan_32());
    for (const pc_facts & pc : { pc_big(), pc_16(), pc_small(), pc_32() }) {
        for (const place w : { place::any, place::cpu, place::hybrid, place::gpu }) {
            user_choice c;
            c.where = w;
            check_math(pc, aidev_plan::make_plan(pc, c));
            c.model = "kiwi";
            check_math(pc, aidev_plan::make_plan(pc, c));
        }
    }

    // --details: the reason, the memory numbers and the whole command under each row
    plan_result numbers = plan_of({ plan_big().setups[0] });
    numbers.setups[0].ram_for_full_speed  = 22870491136ull;
    numbers.setups[0].card_for_full_speed = 5261334937ull;
    CHECK(has(math_text(pc_big(), numbers, true, true),
              "     Why:      Everything a word needs is on the card or in RAM.\n"
              "     Memory:   full speed needs 21.3 GB, and 4.9 GB on the graphics card. In memory: everything.\n"
              "     Command:  " + setup_command(numbers.setups[0]) + "\n"));

    // no usable card: two blocks, the other models are on the processor
    const std::string s16 = math_text(pc_16(), plan_16());
    CHECK(!has(s16, "WITHOUT THE GRAPHICS CARD"));
    CHECK(has(s16, "\nOTHER AI MODELS YOU CAN RUN "));
    CHECK(has(s16, "\n     slower       Part of the model is read from the drive while replying. It still runs.\n"));
    // a card too small to help: the processor is not called the slower one
    const std::string small = math_text(pc_small(), plan_small());
    CHECK(has(small, "\nWITHOUT THE GRAPHICS CARD\n"));
    CHECK(has(small, "\n     very slow    The memory is very small for this model. It still runs.\n"));
    CHECK(has(small, "\n     cannot run   There is no room on the drive to download the model.\n"));
    CHECK(has(small, "about 0.45"));
    CHECK(has(small, "no estimate"));

    // no room for the only model: nothing says how to start it
    const std::string none = math_text(pc_small(), plan_of({ plan_small().setups[3] }));
    check_plain(none);
    CHECK(has(none, "\nTHIS ONE CANNOT RUN YET\n") && !has(none, "BEST FOR") && !has(none, "To start it"));

    const std::string s32 = math_text(pc_32(), plan_32());
    CHECK(has(s32, "no estimate"));
    CHECK(!has(s32, "chats together"));
    plan_result chats = plan_32();
    for (auto & s : chats.setups) {
        s.chats = 4;
    }
    CHECK(has(math_text(pc_32(), chats), "\nThe speed is for all 4 chats together.\n"));

    // two figures
    const struct { double tok_s; const char * words; } speeds[] = {
        { 6.0, "about 6 tokens a second" },   { 5.44, "about 5.4 tokens a second" }, { 9.96, "about 10 tokens a second" },
        { 17.3, "about 17 tokens a second" }, { 102, "about 100 tokens a second" },  { 0.1, "about 0.1 tokens a second" },
        { 0.02, "under 0.1 tokens a second" },
    };
    for (const auto & v : speeds) {
        plan_result p = plan_of({ plan_big().setups[0] });
        p.setups[0].est_tok_s = v.tok_s;
        CHECK(has(math_text(pc_big(), p), v.words));
    }

    const std::string empty = math_text(pc_16(), plan_result());
    check_plain(empty);
    CHECK(has(empty, "nothing it can start"));

    // a processor-only start was asked for, so the cards were not looked at: the command to type keeps --where cpu
    // (without it a start looks at the cards and may pick one). cards looked at and none found: it is left out
    {
        aidev_plan::user_choice want;
        want.model = "kiwi";
        want.where = place::cpu;
        pc_facts unseen = pc_16();
        unseen.card_probe = aidev_plan::probe_state::not_run;
        const plan_result p = aidev_plan::make_plan(unseen, want);
        CHECK(p.recommended >= 0);
        CHECK(has(math_text(unseen, p), "To start it, type:  aidevgen --model kiwi --where cpu\n"));
        CHECK(has(screen_text(unseen, p), "Same as typing:  aidevgen --model kiwi --where cpu\n"));
        const pc_facts    seen = pc_16();
        const plan_result q    = aidev_plan::make_plan(seen, want);
        CHECK(has(math_text(seen, q), "To start it, type:  aidevgen --model kiwi\n"));
        want.profile = "exact";
        const plan_result e = aidev_plan::make_plan(unseen, want);
        CHECK(has(math_text(unseen, e), "To start it, type:  aidevgen --model kiwi --where cpu --profile exact\n"));
    }
}

// a chat length that is not the usual one is said everywhere
static void test_context() {
    plan_result plan = plan_big();
    CHECK(!has(screen_text(pc_big(), plan), "Remembers") && !has(math_text(pc_big(), plan), "Chat length"));
    for (auto & s : plan.setups) {
        s.context = 65536;
    }
    const std::string screen = screen_text(pc_big(), plan);
    check_plain(screen);
    CHECK(has(screen, "\n   Remembers about 49,000 words of a chat (64k).\n   Same as typing:  aidevgen --model cherry"));
    CHECK(has(screen, " --context 64k"));
    const std::string table = math_text(pc_big(), plan);
    check_plain(table);
    CHECK(has(table, facts_text(pc_big()) + "\nChat length: 64k (about 49,000 words). It takes about 1.9 GB of memory, so less "
                                            "is left for speed.\n\nBEST FOR YOUR PC\n"));
    CHECK(has(table, " --context 64k"));
    CHECK(has(start_text(plan.setups[0]), "\nRemembers about 49,000 words of a chat (64k)."));

    for (auto & s : plan.setups) {
        s.chats = 4;
    }
    CHECK(has(screen_text(pc_big(), plan), "Remembers about 49,000 words of each chat (64k)."));
    CHECK(has(screen_text(pc_big(), plan), " --context 64k --chats 4"));
    CHECK(has(flat(math_text(pc_big(), plan)), "(about 49,000 words) for each of 4 chats. It takes about 7.6 GB of memory,"));
    for (auto & s : plan.setups) { // shorter than usual: nothing is lost
        s.chats   = 1;
        s.context = 4096;
    }
    CHECK(has(math_text(pc_big(), plan), "Chat length: 4k (about 3,100 words). It takes about 0.1 GB of memory.\n"));
    for (auto & s : plan.setups) {
        s.context = aidev_plan::MAX_CONTEXT;
    }
    check_plain(math_text(pc_big(), plan));
    check_plain(screen_text(pc_big(), plan));

    CHECK_EQ_STR(chat_nearly_full_text(7100, 8192),
                 "This chat is nearly full (7,100 of 8,192 tokens). Start a new chat soon, or start aidevgen with a larger --context.");
    CHECK_EQ_STR(chat_full_text(8192),
                 "This chat is full (8,192 tokens). Start a new chat, or start aidevgen with a larger --context.");
    CHECK(has(chat_nearly_full_text(999, 1048576), "(999 of 1,048,576 tokens)"));
}

static screen_reply on_screen(const char * line, const plan_result & plan, const char * pending = "", bool math = false,
                              const user_choice & current = user_choice()) {
    const screen_reply r = screen_input(line, pending, math, pc_big(), plan, current);
    if (r.text != help_text_v2()) { // test_help() looks at that one
        check_plain(r.text);
    }
    return r;
}

static void test_state_machine() {
    const plan_result plan = plan_big();
    const auto        AGAIN = screen_action::again;

    // Enter starts the recommended setup
    for (const char * line : { "", "  ", "\r" }) {
        const screen_reply r = on_screen(line, plan);
        CHECK(r.action == screen_action::start && r.index == 0);
    }
    plan_result second = plan;
    second.recommended = 1;
    CHECK(on_screen("", second).index == 1);

    for (const char * line : { "q", "Q", "quit", "QUIT", " q u i t " }) {
        CHECK(on_screen(line, plan).action == screen_action::quit);
        CHECK(on_screen(line, plan, "", true).action == screen_action::quit);
        CHECK(on_screen(line, plan, "M").action == screen_action::quit);
    }

    // the four lists, as approved
    for (const char * line : { "m", "M", " m " }) {
        const screen_reply r = on_screen(line, plan);
        CHECK(r.action == AGAIN && r.pending == "M" && !r.math);
    }
    CHECK_EQ_STR(screen_input("M", "", false, pc_approved(), plan, user_choice()).text, R"(M   Which AI model?
  0  Let aidevgen pick (just press Enter)
  1  Mango                  best quality     34.1 GB   downloaded
  2  Cherry                 best quality     31.1 GB   downloaded
  3  Kiwi                   good quality     21.2 GB   downloaded
  4  Durian (uncensored)    very good        27.4 GB   downloaded
  5  Ternberry              lower quality    17.3 GB   downloaded

Type a number and press Enter.)");
    pc_facts part = pc_big();
    part.part_bytes = { { "kiwi", 5000000000ull } };
    const std::string models = screen_input("M", "", false, part, plan, user_choice()).text;
    CHECK(has(models, "34.1 GB   not downloaded yet\n"));
    CHECK(has(models, "31.1 GB   downloaded\n"));
    CHECK(has(models, "21.2 GB   partly downloaded\n"));
    CHECK(has(screen_input("M", "", false, pc_16(), plan, user_choice()).text, "34.1 GB\n")); // the drive was not checked

    const screen_reply where = on_screen("w", plan);
    CHECK(where.action == AGAIN && where.pending == "W");
    CHECK_EQ_STR(where.text, R"(W   Where should it run?
  0  Let aidevgen pick (just press Enter)
  1  Processor only                            works on every PC
  2  Graphics card, with memory behind it      fastest when the model is bigger than the card
  3  Graphics card only                        for a model that fits on the card

Type a number and press Enter.)");
    const screen_reply only_cpu = screen_input("w", "", false, pc_16(), plan_16(), user_choice());
    CHECK(has(only_cpu.text, "  1  Processor only"));
    CHECK(!has(only_cpu.text, "Graphics card"));

    const screen_reply profile = on_screen("p", plan);
    CHECK(profile.action == AGAIN && profile.pending == "P");
    CHECK_EQ_STR(profile.text, R"(P   Quality against speed
  0  Let aidevgen pick (just press Enter)
  1  exact         the model's own output, unchanged
  2  exact_fast    like exact, faster on the processor; same replies in every test so far
  3  high          small quality cost
  4  balanced      small quality cost
  5  fast          faster, quality not checked
  6  faster        faster, quality not checked
  7  turbo         faster, quality not checked
  8  turbo_plus    fastest, expect some worse replies

Type a number and press Enter.)");

    const screen_reply context = on_screen("c", plan);
    CHECK(context.action == AGAIN && context.pending == "C");
    CHECK_EQ_STR(context.text, R"(C   How much of a chat should it remember?
  0  Let aidevgen pick (just press Enter)
  1  8k      about 6,100 words     the usual size
  2  16k     about 12,000 words    takes about 0.5 GB of memory
  3  32k     about 25,000 words    takes about 0.9 GB of memory
  4  64k     about 49,000 words    takes about 1.9 GB of memory
  5  128k    about 98,000 words    takes about 3.8 GB of memory

Type a number and press Enter.)");
    for (const std::string & list : { models, where.text, profile.text, context.text }) {
        check_plain(list);
    }

    // picks
    user_choice mine;
    mine.chats   = 4;
    mine.threads = 6;
    for (size_t i = 0; i < aidev_plan::models().size(); ++i) {
        const screen_reply r = on_screen(std::to_string(i + 1).c_str(), plan, "M", false, mine);
        CHECK(r.action == AGAIN && r.pending.empty() && r.text.empty());
        CHECK(r.choice.model == aidev_plan::models()[i].id);
        CHECK(r.choice.chats == 4 && r.choice.threads == 6);
    }
    mine.model   = "kiwi";
    mine.where   = place::cpu;
    mine.profile = "high";
    mine.context = 65536;
    for (const char * line : { "", "0" }) { // back to "let aidevgen pick", the others stay
        screen_reply r = on_screen(line, plan, "M", false, mine);
        CHECK(r.action == AGAIN && r.choice.model.empty() && r.choice.where == place::cpu && r.choice.profile == "high");
        r = on_screen(line, plan, "W", false, mine);
        CHECK(r.choice.where == place::any && r.choice.model == "kiwi");
        r = on_screen(line, plan, "P", false, mine);
        CHECK(r.choice.profile.empty() && r.choice.model == "kiwi" && r.choice.context == 65536);
        r = on_screen(line, plan, "C", false, mine);
        CHECK(r.action == AGAIN && r.pending.empty() && r.choice.context == 0 && r.choice.profile == "high");
    }
    CHECK(on_screen("1", plan, "W").choice.where == place::cpu);
    CHECK(on_screen("2", plan, "W").choice.where == place::hybrid);
    CHECK(on_screen("3", plan, "W").choice.where == place::gpu);
    CHECK(on_screen("2", plan, "P").choice.profile == "exact_fast");
    CHECK(on_screen(" 4 ", plan, "p").choice.profile == "balanced");
    const int sizes[] = { 8192, 16384, 32768, 65536, 131072 };
    for (int i = 0; i < 5; ++i) {
        const screen_reply r = on_screen(std::to_string(i + 1).c_str(), plan, "C");
        CHECK(r.action == AGAIN && r.pending.empty() && r.text.empty() && r.choice.context == sizes[i]);
    }
    CHECK(on_screen("3", plan, "m", true).math); // picked under the table: the table comes back

    // bad input under a list: a hint, the list stays open, nothing changes, never a start
    for (const char * line : { "99", "9", "x", "t3", "-1", "99999999999999999999" }) {
        for (const char * list : { "M", "W", "P", "C" }) {
            for (const bool math : { false, true }) {
                const screen_reply r = on_screen(line, plan, list, math, mine);
                CHECK(r.action == AGAIN && r.pending == list && r.math == math);
                CHECK(!r.text.empty() && !has(r.text, "\n"));
                CHECK(r.choice.model == "kiwi" && r.choice.where == place::cpu && r.choice.profile == "high" &&
                      r.choice.context == 65536);
            }
        }
    }
    CHECK_EQ_STR(on_screen("6", plan, "M").text, "Type a number from 0 to 5 and press Enter.");
    CHECK_EQ_STR(screen_input("2", "W", false, pc_16(), plan_16(), user_choice()).text, "Type a number from 0 to 1 and press Enter.");
    // a letter under a list does what it always does
    CHECK(on_screen("w", plan, "M").pending == "W");
    CHECK(on_screen("c", plan, "P").pending == "C");
    CHECK(on_screen("d", plan, "M").math);
    CHECK(on_screen("d", plan, "M").pending.empty());
    CHECK_EQ_STR(on_screen("h", plan, "M").text, help_text_v2());

    // table and help
    for (const char * line : { "d", "D" }) {
        const screen_reply r = on_screen(line, plan);
        CHECK(r.action == AGAIN && r.math && r.text.empty());
    }
    for (const char * line : { "h", "H" }) {
        const screen_reply r = on_screen(line, plan);
        CHECK(r.action == AGAIN && !r.math);
        CHECK_EQ_STR(r.text, help_text_v2());
        CHECK(on_screen(line, plan, "", true).math);
    }

    // on the screen a number or anything else is only a hint
    for (const char * line : { "1", "2", "t1", "x", "start", "mm", "?" }) {
        const screen_reply r = on_screen(line, plan);
        CHECK(r.action == AGAIN && !r.math && r.pending.empty());
        CHECK(!r.text.empty() && !has(r.text, "\n"));
    }

    // under the table: a number means the row that shows it, not the place in the plan
    const plan_result approved = aidev_plan::make_plan(pc_approved(), user_choice());
    for (const plan_result & p : { plan, plan_16(), plan_small(), plan_32(), approved }) {
        const std::string      table = math_text(pc_big(), p);
        const std::vector<int> order = table_order(p);
        for (size_t i = 0; i < order.size(); ++i) {
            const std::string  n     = std::to_string(i + 1);
            const screen_reply start = on_screen(n.c_str(), p, "", true);
            const screen_reply test  = on_screen(("t" + n).c_str(), p, "", true);
            const setup &      s     = p.setups[(size_t) order[i]];
            if (s.ans == answer::cannot_run) {
                CHECK(start.action == AGAIN && test.action == AGAIN);
                continue;
            }
            CHECK(start.action == screen_action::start && start.index == order[i]);
            CHECK(test.action == screen_action::test && test.index == order[i] && test.math);
            CHECK(has(table, " " + n + "  " + aidev_plan::find_model(s.model)->name));
        }
        CHECK(on_screen(std::to_string(order.size() + 1).c_str(), p, "", true).action == AGAIN);
    }
    // the approved table: 2 is Mango, 4 is Kiwi on the card, 6 is Kiwi on the processor
    const struct { const char * line; const char * model; bool card; } picks[] = {
        { "1", "cherry", true }, { "2", "mango", true }, { "4", "kiwi", true }, { "6", "kiwi", false }, { "10", "cherry", false },
    };
    for (const auto & v : picks) {
        const screen_reply r = on_screen(v.line, approved, "", true);
        CHECK(r.index >= 0 && approved.setups[(size_t) r.index].model == v.model &&
              (approved.setups[(size_t) r.index].where != place::cpu) == v.card);
    }
    for (const char * line : { "t3", "T 3", " T3", "t 3\r" }) {
        const screen_reply r = on_screen(line, plan, "", true);
        CHECK(r.action == screen_action::test && r.index == table_order(plan)[2] && r.math);
    }
    for (const char * line : { "0", "5", "t", "t0", "t5", "x", "tt1", "1.5", "99999999999999999999" }) {
        const screen_reply r = on_screen(line, plan, "", true);
        CHECK(r.action == AGAIN && r.math && r.index == -1);
        CHECK(!r.text.empty() && !has(r.text, "\n"));
    }
    const screen_reply back = on_screen("", plan, "", true); // Enter goes back, it does not start
    CHECK(back.action == AGAIN && !back.math && back.text.empty());
    CHECK(on_screen("m", plan, "", true).pending == "M");
    CHECK(on_screen("m", plan, "", true).math);

    // under the result of a speed test: start that setup, the table again, quit
    check_text(after_test_keys());
    CHECK_EQ_STR(after_test_keys(), "S = start this setup   Enter = show the list again   Q = quit");
    for (size_t i = 0; i < plan.setups.size(); ++i) {
        const std::string  keys = after_test_pending((int) i);
        const screen_reply go   = on_screen("s", plan, keys.c_str(), true);
        CHECK(go.action == screen_action::start && go.index == (int) i);
        for (const char * line : { "", "  ", "d" }) {
            const screen_reply r = on_screen(line, plan, keys.c_str(), true, mine);
            CHECK(r.action == AGAIN && r.math && r.pending.empty() && r.text.empty() && r.choice.model == "kiwi");
        }
        CHECK(on_screen("q", plan, keys.c_str(), true).action == screen_action::quit);
        for (const char * line : { "1", "t1", "m", "h", "x", "ss" }) { // nothing else does anything
            const screen_reply r = on_screen(line, plan, keys.c_str(), true, mine);
            CHECK(r.action == AGAIN && r.pending == keys && r.index == -1 && r.choice.model == "kiwi");
            CHECK(!r.text.empty() && !has(r.text, "\n"));
        }
    }

    // only a missing drive space stops a start
    const plan_result      small = plan_small();
    const std::vector<int> rows  = table_order(small);
    CHECK(rows.size() == 4);
    for (size_t i = 0; i < rows.size(); ++i) {
        const answer ans = small.setups[(size_t) rows[i]].ans;
        for (const std::string t : { "", "t" }) {
            const screen_reply r = on_screen((t + std::to_string(i + 1)).c_str(), small, "", true);
            if (ans == answer::cannot_run) {
                CHECK(r.action == AGAIN && has(r.text, "Free space on the drive"));
            } else { // very slow is allowed
                CHECK(r.action == (t.empty() ? screen_action::start : screen_action::test));
            }
        }
    }
    plan_result no_room = plan_of({ small.setups[3] });
    CHECK(on_screen("", no_room).action == AGAIN);
    CHECK(has(on_screen("", no_room).text, "Free space on the drive"));

    // nothing in the plan
    const plan_result empty;
    for (const char * line : { "", "1", "t1", "d" }) {
        CHECK(on_screen(line, empty).action == AGAIN);
        CHECK(on_screen(line, empty, "", true).action == AGAIN);
    }
    CHECK(!on_screen("", empty).text.empty());
    CHECK(on_screen("m", empty).pending == "M");
}

// a model named on the command line starts directly; only the screen itself starts anything when input ends
static void test_when_it_asks() {
    cli_request plain; // no option at all
    CHECK(shows_screen(plain, true) && !shows_screen(plain, false));
    cli_request place_only = plain;
    place_only.choice.where   = place::cpu;
    place_only.choice.profile = "balanced";
    place_only.choice.context = 65536;
    place_only.choice.chats   = 2;
    CHECK(shows_screen(place_only, true) && !shows_screen(place_only, false));
    cli_request kiwi = plain;
    kiwi.choice.model = "kiwi";
    CHECK(!shows_screen(kiwi, true));
    kiwi.dothemath = true;
    CHECK(shows_screen(kiwi, true) && !shows_screen(kiwi, false));
    cli_request benchmark = plain;
    benchmark.benchmark = true;
    CHECK(!shows_screen(benchmark, true));
    for (cli_request r : { plain, place_only, kiwi, benchmark }) { // an app is never asked
        r.json = true;
        CHECK(!shows_screen(r, true));
    }
    // after merge: the same through the options themselves
    if (new_options_are_in()) {
        CHECK(shows_screen(parse_cli({ "--where", "cpu" }), true));
        CHECK(!shows_screen(parse_cli({ "--model", "kiwi" }), true));
        CHECK(shows_screen(parse_cli({ "--model", "kiwi", "--dothemath" }), true));
        CHECK(!shows_screen(parse_cli({ "--json" }), true));
    }

    CHECK(starts_at_end_of_input(false, ""));
    CHECK(!starts_at_end_of_input(true, ""));
    for (const bool math : { false, true }) {
        for (const char * pending : { "M", "W", "P", "C" }) {
            CHECK(!starts_at_end_of_input(math, pending));
        }
        CHECK(!starts_at_end_of_input(math, after_test_pending(1)));
    }

    // without a console the list is shown and aidevgen exits: nothing asks to type
    const std::string s = math_text(pc_big(), plan_big(), false);
    check_plain(s);
    CHECK(!has(s, "Type"));
    CHECK_EQ_STR(s + "\n\nType a number and press Enter to start it.\n"
                     "Type T and a number to measure the real speed first.        Q = quit", math_text(pc_big(), plan_big()));
}

// what a start downloads is said before it starts
static void test_download_words() {
    plan_result plan = plan_big();
    plan.setups[0].to_download = 0;              // Cherry is here
    plan.setups[1].to_download = 27393094144ll;  // Durian is not
    plan.setups[2].to_download = 21155090688ll;  // nor is Kiwi
    plan.setups[3].to_download = 9097410304ll;   // a part of Mango is

    const std::string screen = screen_text(pc_big(), plan);
    check_plain(screen);
    CHECK(has(screen, "\n   Already downloaded.\n"));
    plan_result kiwi = plan_of({ plan.setups[2] });
    CHECK(has(screen_text(pc_big(), kiwi), "\n   Downloads 21.2 GB first. This happens only once.\n"));
    CHECK(has(screen_text(pc_big(), plan_of({ plan.setups[3] })), "\n   Downloads the other 9.1 GB first. This happens only once.\n"));
    kiwi.setups[0].to_download = 1; // a few bytes are missing: never "0.0 GB"
    CHECK(has(screen_text(pc_big(), kiwi), "Downloads the other 0.1 GB first."));
    // the drive was not checked: nothing is claimed
    CHECK(!has(screen_text(pc_big(), plan_big()), "ownload"));

    CHECK_EQ_STR(start_text(plan.setups[0]),
                 "Starting Cherry on the graphics card, profile exact.\nAbout 93 tokens a second (estimate). Already downloaded.");
    CHECK_EQ_STR(start_text(plan.setups[2]), "Starting Kiwi on the graphics card, profile exact.\n"
                                             "About 100 tokens a second (estimate). Downloads 21.2 GB first. This happens only once.");
    CHECK_EQ_STR(start_text(plan_big().setups[0]),
                 "Starting Cherry on the graphics card, profile exact.\nAbout 93 tokens a second (estimate).");
    setup four = plan.setups[3];
    four.chats = 4;
    check_plain(start_text(four));
    CHECK(has(flat(start_text(four)), "About 6.2 tokens a second for all 4 chats together (estimate). Downloads the other"));
    four.est_tok_s = 0;
    CHECK(has(start_text(four), "There is no speed estimate for this setup."));

    // before a speed test
    CHECK_EQ_STR(download_first_text(plan.setups[0]), "");
    CHECK_EQ_STR(download_first_text(plan_big().setups[0]), "");
    CHECK_EQ_STR(flat(download_first_text(plan.setups[2])),
                 "Kiwi is not downloaded yet. It is downloaded first (21.2 GB), then the speed is measured.");
    CHECK_EQ_STR(flat(download_first_text(plan.setups[3])),
                 "Mango is not fully downloaded yet. The other 9.1 GB are downloaded first, then the speed is measured.");
    check_plain(download_first_text(plan.setups[3]));

    // no room: what is still to be downloaded, not the whole file
    setup full = plan_small().setups[3];
    full.to_download = 9097410304ll;
    CHECK(has(flat(answer_text(full)), "Free space on the drive (Durian needs 9.1 GB), then start again."));
}

int main(int argc, char ** argv) {
    const pc_facts    pc   = pc_approved();
    const plan_result plan = aidev_plan::make_plan(pc, user_choice());
    if (argc > 1 && strcmp(argv[1], "--print") == 0) {
        printf("%s\n----\n%s\n----\n%s", screen_text(pc, plan).c_str(), math_text(pc, plan).c_str(),
               help_text_from(hand_rows()).c_str());
        for (const char * key : { "M", "W", "P", "C" }) {
            printf("----\n%s\n", screen_input(key, "", false, pc, plan, user_choice()).text.c_str());
        }
        for (const pc_facts & other : { pc_16(), pc_small() }) {
            const plan_result p = aidev_plan::make_plan(other, user_choice());
            printf("----\n%s\n----\n%s\n", screen_text(other, p).c_str(), math_text(other, p).c_str());
        }
        return 0;
    }
    if (argc > 1 && strcmp(argv[1], "--print-pages") == 0) {
        for (const auto & r : hand_rows()) {
            printf("%s----\n", help_topic_text(r.name).c_str());
        }
        printf("%s\n", math_text(pc, plan, true, true).c_str());
        return 0;
    }
    test_help();
    test_help_pages();
    test_facts();
    test_titles_and_answers();
    test_screen();
    test_math();
    test_context();
    test_state_machine();
    test_when_it_asks();
    test_download_words();
    return test_summary("test-aidevgen-launcher-ui");
}
