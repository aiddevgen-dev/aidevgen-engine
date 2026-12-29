// v1.2.4 tests: help, help pages, start screen, lists, --dothemath, messages (tools/aidevgen-launcher/launcher-ui.cpp)
// standalone build (no CMake tree needed), from the repository root:
//   compile this file together with the plan's .cpp files (common/aidev-plan-*.cpp) and the launcher's pure
//   .cpp files (tools/aidevgen-launcher/launcher-*.cpp except launcher-main.cpp), with -I common -I tests
// most setups and plans are built by hand: the texts must not depend on what the plan decides. the screens that
// the user approved are compared as whole texts, with the real plan for the PC they show (64 GB, RTX 3060).
// "test-aidevgen-launcher-ui --print" prints the start screen, --dothemath, the help and the lists for that PC;
// "--print-pages" prints every help page and --dothemath --details.

#include "aidev-plan.h"
#include "launcher-core.h"
#include "launcher-json.h"
#include "launcher-ui.h"
#include "aidev-plan-test.h"

#include <algorithm>
#include <cmath>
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
    // the option value itself is the one place for the word hybrid; the profile table's sentence for exact_fast
    // (v1.2.5, shown in the list P) is the one place for the word experts
    std::string rest = s;
    for (const std::string & value : { std::string("--where hybrid"), std::string("exact's settings with the speed-ups") }) {
        for (size_t at = rest.find(value); at != std::string::npos; at = rest.find(value)) {
            rest.erase(at, value.size());
        }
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
        { "--chat-bits", "N", "More", "precision of the chat memory: 4, 8 or 16" },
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
  --chat-bits N        precision of the chat memory: 4, 8 or 16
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

  --context 8k       about 6,100 words     0.1 GB    the usual size
  --context 16k      about 12,000 words    0.1 GB
  --context 32k      about 25,000 words    0.3 GB
  --context 64k      about 49,000 words    0.6 GB
  --context 128k     about 98,000 words    1.2 GB
  --context 256k     about 200,000 words   2.4 GB
  --context 512k     about 390,000 words   4.8 GB
  --context 1m       about 790,000 words   9.5 GB
  --context auto     the longest chat that fits at full speed on this PC

  Left out:   8k.
  Size:       k means 1024 tokens; a token is a piece of a word. A plain number of tokens works too.
              The largest is 1m.
  auto:       every setup gets the longest chat, from 8k to 1m, that fits at full speed on this PC.
              aidevgen --dothemath shows that length in the column longest chat.
  Memory:     a longer chat takes memory where the model runs: on the graphics card, or in the PC's
              memory when the processor does the work. The GB are estimates for one chat.
  Chat bits:  the GB above are for the usual 4 bit chat memory in the PC's memory; a graphics card
              takes somewhat more. --profile exact keeps 16 bit and takes about 2.6 times as much as
              shown. See aidevgen --help chat-bits.
  Above 128k: the quality and speed of chats longer than 128k were not measured by us.
  Reading:    a long text is read far more slowly on the processor than on a graphics card. A text
              that fills a 64k chat takes minutes there before the reply starts.
  Chats:      with --chats N every chat gets this size.
  Full chat:  aidevgen says so. Start a new chat, or start aidevgen with a larger --context.
  Example:    aidevgen --model kiwi --context 64k
)");
    all_later_defaults_off(); // the page with V126_VULKAN_4BIT off, whatever the constant says
    CHECK_EQ_STR(help_topic_text("chat-bits"), R"(--chat-bits N     how finely the chat memory is stored: 4, 8 or 16 bits

  --chat-bits 4      the smallest chat memory
  --chat-bits 8      in between
  --chat-bits 16     the largest chat memory; earlier versions always used it

  Left out:   4 for every profile except exact, which keeps 16.
  Gives:      less memory for the same chat (4: about half of 16 or less), so a longer chat fits.
  Costs:      with 4 or 8 a graphics card is a little slower, and replies can be worded differently.
              We measured no loss of quality.
  exact:      with 4 or 8 its replies can differ from the model's own output.
  Not NVIDIA: a graphics card of another make keeps 16.
  Library:    a card used through AMD ROCm, Intel SYCL, Apple Metal, OpenCL or OpenVINO keeps 16
              unless you type a value.
  Example:    aidevgen --model kiwi --chat-bits 16
)");
    // v1.2.6, V126_VULKAN_4BIT on: the one row that changes
    aidev_plan::defaults_in_use().vulkan_4bit = true;
    CHECK_EQ_STR(help_topic_text("chat-bits"), R"(--chat-bits N     how finely the chat memory is stored: 4, 8 or 16 bits

  --chat-bits 4      the smallest chat memory
  --chat-bits 8      in between
  --chat-bits 16     the largest chat memory; earlier versions always used it

  Left out:   4 for every profile except exact, which keeps 16.
  Gives:      less memory for the same chat (4: about half of 16 or less), so a longer chat fits.
  Costs:      with 4 or 8 a graphics card is a little slower, and replies can be worded differently.
              We measured no loss of quality.
  exact:      with 4 or 8 its replies can differ from the model's own output.
  Not NVIDIA: a graphics card of another make gets the same default. That was tested on one
              NVIDIA card driven through Vulkan, not on an AMD or Intel card.
  Library:    a card used through AMD ROCm, Intel SYCL, Apple Metal, OpenCL or OpenVINO keeps 16
              unless you type a value.
  Example:    aidevgen --model kiwi --chat-bits 16
)");
    all_later_defaults_off();
    CHECK_EQ_STR(help_topic_text("CHAT-BITS"), help_topic_text("chat-bits"));
    CHECK_EQ_STR(help_topic_text("--chat-bits"), help_topic_text("chat-bits"));
    CHECK_EQ_STR(closest_help_topic("chatbits"), "chat-bits");
    CHECK_EQ_STR(closest_help_topic("chat_bits"), "chat-bits");
    CHECK_EQ_STR(closest_help_topic("chat"), "chats");
    // a page that does not exist: the sentence of v1.2.4, letter for letter
    CHECK_EQ_STR(help_topic_text("nope"), "");
    CHECK_EQ_STR(no_help_page_text(closest_help_topic("nope")),
                 "aidevgen has no help page for that.\nThe help pages are: model, where, profile, context, chats, threads, "
                 "benchmark, dothemath, json.\n");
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

    // the profile that aidevgen picks: for a long chat it can be balanced on an NVIDIA card too (make_plan)
    CHECK(has(help_topic_text("profile"), R"(
  Left out:   exact when an NVIDIA graphics card does the work, else balanced. A long chat can get
              balanced there too, when exact has too little room for it.
)"));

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
    // v1.2.5: the table's own words for exact_fast (its replies can differ now), wrapped under themselves
    CHECK(has(profile, "  --profile exact_fast     exact's settings with the speed-ups and the small chat memory: replies\n"
                       "                           can differ in wording\n"));
    CHECK(!has(flat(profile), "same replies"));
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
    CHECK(has(flat(help_topic_text("help")), "exact, force, redetect, chat-bits. Example:"));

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
            // as the screen says it: two figures (two_figures in launcher-ui.cpp), so 104 reads "about 100"
            const double step = std::pow(10.0, std::floor(std::log10(s.est_tok_s)) - 1);
            snprintf(buf, sizeof(buf), "about %.0f", std::round(s.est_tok_s / step) * step);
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
                const std::string speed = speed_of(plan, m.id.c_str(), card);
                text.replace(at, mark.size(), speed);
                // the approved texts were written for "about NN" (8 letters): a longer number such as "about 100" takes
                // its extra letters from the spaces that pad the column, as the screen does
                for (size_t extra = speed.size() > 8 ? speed.size() - 8 : 0, pad = at + speed.size();
                     extra > 0 && pad + 1 < text.size() && text[pad] == ' ' && text[pad + 1] == ' '; extra--) {
                    text.erase(pad, 1);
                }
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

// a plan with only what v1.2.4 knew: every field that v1.2.5 added back at its default
static plan_result as_v124(plan_result p) {
    for (auto & s : p.setups) {
        s.longest_chat        = 0;
        s.est_tok_s_full_chat = 0;
        s.est_read_tok_s      = 0;
        s.gave_up.clear();
        s.fits_at_4_bit  = false;
        s.low_page_file  = false;
        s.speed_source   = "estimate";
        s.chat_bits_typed = false;
    }
    return p;
}

static void test_math() {
    // the approved table, with the real plan for that PC
    const plan_result approved = as_v124(aidev_plan::make_plan(pc_approved(), user_choice()));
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
    CHECK(has(table, facts_text(pc_big()) + "\nChat length: 64k (about 49,000 words). It takes about 1.6 GB of memory, so less "
                                            "is left for speed.\n\nBEST FOR YOUR PC\n"));
    CHECK(has(table, " --context 64k"));
    CHECK(has(start_text(plan.setups[0]), "\nRemembers about 49,000 words of a chat (64k)."));

    for (auto & s : plan.setups) {
        s.chats = 4;
    }
    CHECK(has(screen_text(pc_big(), plan), "Remembers about 49,000 words of each chat (64k)."));
    CHECK(has(screen_text(pc_big(), plan), " --context 64k --chats 4"));
    CHECK(has(flat(math_text(pc_big(), plan)), "(about 49,000 words) for each of 4 chats. It takes about 6.4 GB of memory,"));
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
    // v1.2.6: with several chats open it need not be the one that a person looks at
    CHECK_EQ_STR(chat_full_text(8192),
                 "A chat is full (8,192 tokens) and its reply was cut. With several chats open it may not be the one on screen. "
                 "Start a new chat there, or start aidevgen with a larger --context.");
    CHECK(!has(chat_full_text(8192), "This chat"));
    CHECK(has(chat_nearly_full_text(999, 1048576), "(999 of 1,048,576 tokens)"));
    // the sentence of v1.2.4, word for word, where the processor works; a card starts and may stop later
    const auto one_line = [](std::string s) { // the wrapped sentence back on one line
        for (size_t i = 0; (i = s.find('\n', i)) != std::string::npos;) {
            size_t j = i + 1;
            while (j < s.size() && s[j] == ' ') {
                j++;
            }
            s.replace(i, j - i, " ");
        }
        return s;
    };
    CHECK_EQ_STR(one_line(chat_over_ram_text()),
                 "A chat of this length needs more memory than this PC has, so it may not start. A smaller --context will.");
    CHECK_EQ_STR(chat_over_ram_text(), chat_over_ram_text(false));
    CHECK_EQ_STR(one_line(chat_over_ram_text(true)),
                 "A full chat of this length needs more memory than this PC has, so it may stop before it is full. A smaller --context will not.");
    check_text(chat_over_ram_text(true));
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
  2  exact_fast    exact's settings with the speed-ups and the small chat memory: replies can differ
                   in wording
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
  2  16k     about 12,000 words    takes about 0.4 GB of memory
  3  32k     about 25,000 words    takes about 0.8 GB of memory
  4  64k     about 49,000 words    takes about 1.6 GB of memory
  5  128k    about 98,000 words    takes about 3.2 GB of memory
  6  256k    about 200,000 words   takes about 6.4 GB of memory
  7  512k    about 390,000 words   takes about 12.8 GB of memory
  8  1m      about 790,000 words   takes about 25.6 GB of memory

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
    const int sizes[] = { 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576 };
    for (int i = 0; i < 8; ++i) {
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

//
// v1.2.5: long chats with little memory
//

// 32 GB and a 6 GB card
static pc_facts pc_32_6() {
    pc_facts pc = pc_of(31.8, aidev_plan::drive_kind::ssd, 8);
    pc.cards.push_back(card("NVIDIA GeForce RTX 3050", 6144));
    return pc;
}

// 8 GB and a 4 GB card
static pc_facts pc_8_4() {
    pc_facts pc = pc_of(7.9, aidev_plan::drive_kind::ssd, 4);
    pc.cards.push_back(card("NVIDIA GeForce GTX 1650", 4096));
    return pc;
}

// a setup with the new fields: chat length, its precision, the longest chat, speed with a full chat and of reading
static setup with_chat(setup s, int context, int chat_bits, int longest, double full, double read) {
    s.context             = context;
    s.chat_bits           = chat_bits;
    s.longest_chat        = longest;
    s.est_tok_s_full_chat = full;
    s.est_read_tok_s      = read;
    return s;
}

// the command to type depends on the plan's threads, which other tests check
static std::string without_command(std::string s) {
    const std::string mark = "To start it, type:  ";
    for (size_t at = s.find(mark); at != std::string::npos; at = s.find(mark, at + mark.size())) {
        const size_t end = s.find('\n', at);
        s.replace(at + mark.size(), end - at - mark.size(), "<command>");
    }
    return s;
}

static const char * const ASK = "\n\nType a number and press Enter to start it.\n"
                                "Type T and a number to measure the real speed first.        Q = quit";

// 64 GB + 12 GB card: longest chat, full chat and reading speed, measured and adjusted speeds, the note above 128k
static plan_result plan_64_12() {
    plan_result p = plan_of({
        with_chat(make("cherry", place::hybrid, "exact", answer::full_speed, 63, "everything", ALL_HERE),
                  8192, 16, 131072, 62, 1372),
        with_chat(make("kiwi", place::gpu, "exact", answer::full_speed, 111, "everything", ALL_HERE),
                  8192, 16, 32768, 111, 2134),
        with_chat(make("mango", place::cpu, "balanced", answer::full_speed, 24.5, "everything", ALL_HERE),
                  8192, 4, 524288, 22, 130),
    });
    p.setups[1].speed_source = "measured";
    p.setups[2].speed_source = "corrected";
    return p;
}

// 32 GB + 6 GB card: a small card gave things up; one setup would fit at 4 bit
static plan_result plan_32_6() {
    plan_result p = plan_of({
        with_chat(make("cherry", place::hybrid, "exact", answer::slower, 20, "80% of experts", "Part is read from the drive."),
                  65536, 16, 8192, 18, 400),
        with_chat(make("kiwi", place::hybrid, "balanced", answer::full_speed, 44, "everything", ALL_HERE),
                  65536, 4, 131072, 41.5, 905),
    });
    p.setups[0].gave_up       = { "no_guesses", "smallest_cache" };
    p.setups[0].fits_at_4_bit = true;
    p.setups[1].gave_up       = { "smaller_cache", "one_guess" };
    return p;
}

// 8 GB + 4 GB card: the card gave up much, the page file warning, a chat that may not start
static plan_result plan_8_4() {
    plan_result p = plan_of({
        with_chat(make("kiwi", place::hybrid, "balanced", answer::slower, 9, "40% of experts", "Part is read from the drive."),
                  8192, 4, 8192, 8.5, 300),
        with_chat(make("mango", place::cpu, "balanced", answer::very_slow, 0.45, "8% of experts", "Very small memory."),
                  8192, 4, 0, 0, 0),
    });
    p.setups[0].gave_up       = { "no_guesses", "batch_256", "less_on_card", "something_new" };
    p.setups[0].low_page_file = true;
    p.setups[1].chat_over_ram = true;
    return p;
}

// 16 GB, no card, --context auto: every setup has its own chat length
static plan_result plan_16_auto() {
    return plan_of({
        with_chat(make("kiwi", place::cpu, "balanced", answer::slower, 10.4, "71% of experts", "Part is read from the drive."),
                  262144, 4, 262144, 6, 110),
        with_chat(make("ternberry", place::cpu, "balanced", answer::slower, 8, "60% of experts", "Part is read from the drive."),
                  131072, 4, 131072, 7, 120),
        with_chat(make("mango", place::cpu, "balanced", answer::very_slow, 3.5, "22% of experts", "Very small memory."),
                  8192, 4, 0, 0, 0),
    });
}

static void test_v125_math() {
    const std::string t64 = math_text(pc_big(), plan_64_12());
    check_plain(t64);
    CHECK_EQ_STR(without_command(t64), std::string(
R"(Your PC: 64 GB memory, 12-core processor, graphics card RTX 3060 (12 GB)

BEST FOR YOUR PC
  1  Cherry                 best quality     about 63 tokens a second    uses the graphics card
     Longest chat: 128k (about 98,000 words).
     Full 8k chat: about 62 tokens a second. Reading: about 1,400 tokens a second.
     To start it, type:  <command>

OTHER AI MODELS YOU CAN RUN      quality        speed on your PC     uses             longest chat
  2  Kiwi                        good           about 110            graphics card    32k
     Speed measured on this PC.
     Full 8k chat: about 110 tokens a second (estimate). Reading: about 2,100 tokens a second.

WITHOUT THE GRAPHICS CARD (slower)
  3  Mango                       best           about 25             processor only   512k
     Speed corrected by this PC's speed test.
     Full 8k chat: about 22 tokens a second. Reading: about 130 tokens a second.

Speeds are estimates unless marked measured on this PC. A token is a piece of a word.
Chats longer than 128k are not measured by us.)") + ASK);
    // only a speed of this PC's own test is marked: a corrected one stays an estimate
    CHECK(!has(t64, "adjusted"));

    const std::string t32 = math_text(pc_32_6(), plan_32_6());
    check_plain(t32);
    CHECK_EQ_STR(without_command(t32), std::string(
R"(Your PC: 32 GB memory, 8-core processor, graphics card RTX 3050 (6 GB)
Chat length: 64k (about 49,000 words). It takes about 1.6 GB of memory, so less is left for speed.
That is for the first setup below; others can take more or less.

BEST FOR YOUR PC
  1  Cherry                 best quality     about 20 tokens a second    uses the graphics card
     Longest chat: 8k (about 6,100 words).
     Full 64k chat: about 18 tokens a second. Reading: about 400 tokens a second.
     slower       Part of the model is read from the drive while replying. It still runs.
     The card is short of memory. It does not guess words ahead. Only a small part of the model
     stays on the card.
     With --chat-bits 4 a 64k chat fits here.
     To start it, type:  <command>

OTHER AI MODELS YOU CAN RUN      quality        speed on your PC     uses             longest chat
  2  Kiwi                        good           about 44             graphics card    128k
     Full 64k chat: about 42 tokens a second. Reading: about 910 tokens a second.
     The card is short of memory. Less of the model stays on the card. It guesses only 1 word ahead.

Speeds are estimates. A token is a piece of a word.)") + ASK);

    const std::string t8 = math_text(pc_8_4(), plan_8_4());
    check_plain(t8);
    CHECK_EQ_STR(without_command(t8), std::string(
R"(Your PC: 8 GB memory, 4-core processor, graphics card GTX 1650 (4 GB)

BEST FOR YOUR PC
  1  Kiwi                   good quality     about 9 tokens a second    uses the graphics card
     Longest chat: 8k (about 6,100 words).
     Full 8k chat: about 8.5 tokens a second. Reading: about 300 tokens a second.
     slower       Part of the model is read from the drive while replying. It still runs.
     The card is short of memory. It does not guess words ahead. It reads long texts in small
     pieces. More of the model runs from the PC's memory.
     Warning: Windows may refuse the memory this needs, because its page file is small.
     To start it, type:  <command>

WITHOUT THE GRAPHICS CARD (slower)                                                    longest chat
  2  Mango                       best           about 0.45           processor only   -
     very slow    The memory is very small for this model. It still runs.
     May not start: the chat alone needs more memory than this PC has.

Speeds are estimates. A token is a piece of a word.)") + ASK);

    const std::string t16 = math_text(pc_16(), plan_16_auto());
    check_plain(t16);
    CHECK_EQ_STR(without_command(t16), std::string(
R"(Your PC: 16 GB memory, 4-core processor, no graphics card
Chat length: each setup has its own, the longest that fits at full speed (--context auto).

BEST FOR YOUR PC
  1  Kiwi                   good quality     about 10 tokens a second    processor only
     Longest chat: 256k (about 200,000 words).
     Full 256k chat: about 6 tokens a second. Reading: about 110 tokens a second.
     slower       Part of the model is read from the drive while replying. It still runs.
     To start it, type:  <command>

OTHER AI MODELS YOU CAN RUN      quality        speed on your PC     uses             longest chat
  2  Ternberry                   lower          about 8              processor only   128k
     Full 128k chat: about 7 tokens a second. Reading: about 120 tokens a second.
     slower       Part of the model is read from the drive while replying. It still runs.
  3  Mango                       best           about 3.5            processor only   -
     very slow    The memory is very small for this model. It still runs.

Speeds are estimates. A token is a piece of a word.
Chats longer than 128k are not measured by us.)") + ASK);

    // --details still adds lines and changes none, and the numbers still follow the table
    for (const auto & v : { std::make_pair(pc_big(), plan_64_12()), std::make_pair(pc_32_6(), plan_32_6()),
                            std::make_pair(pc_8_4(), plan_8_4()), std::make_pair(pc_16(), plan_16_auto()) }) {
        const std::string shorter = math_text(v.first, v.second);
        const std::string details = math_text(v.first, v.second, true, true);
        check_text(details);
        const std::vector<std::string> longer = lines_of(details);
        size_t at = 0;
        for (const auto & line : lines_of(shorter)) {
            while (at < longer.size() && longer[at] != line) {
                ++at;
            }
            CHECK(at < longer.size());
            ++at;
        }
        // the start screen of the same plan keeps to plain words too
        check_plain(screen_text(v.first, v.second));
    }

    // a length that is not a whole k is said in tokens
    plan_result odd = plan_of({ with_chat(plan_big().setups[0], 10000, 16, 0, 40, 0) });
    CHECK(has(math_text(pc_big(), odd), "\n     Full 10000 token chat: about 40 tokens a second.\n"));
    // no estimate, nothing new: no line, no column
    plan_result none = plan_of({ plan_big().setups[0] });
    const std::string bare = math_text(pc_big(), none);
    CHECK(!has(bare, "longest") && !has(bare, "Longest") && !has(bare, "Full") && !has(bare, "Reading"));
    // a setup that cannot run says nothing about speeds
    plan_result cannot = plan_of({ with_chat(plan_small().setups[3], 8192, 4, 0, 5, 50) });
    CHECK(!has(math_text(pc_small(), cannot), "Full 8k chat"));

    // the same words for the same thing: a stronger step replaces the weaker one
    plan_result gave = plan_of({ plan_big().setups[0] });
    gave.setups[0].gave_up = { "smaller_cache", "one_guess", "no_guesses", "batch_512", "batch_256", "smallest_cache" };
    CHECK(has(flat(math_text(pc_big(), gave)),
              "The card is short of memory. It does not guess words ahead. It reads long texts in small pieces. "
              "Only a small part of the model stays on the card."));
    gave.setups[0].gave_up = { "batch_512" };
    CHECK(has(math_text(pc_big(), gave), "\n     The card is short of memory. It reads long texts in smaller pieces.\n"));
    gave.setups[0].gave_up = { "something_new" }; // a code this file does not know is never printed
    CHECK(!has(math_text(pc_big(), gave), "short of memory") && !has(math_text(pc_big(), gave), "something_new"));
}

static void test_v125_screens() {
    // the three kinds of speed: measured here, corrected by a test of this PC, untouched. --json passes the word on
    const struct { const char * source; const char * mark; } marks[] = {
        { "measured", "Speed measured on this PC." },
        { "corrected", "Speed corrected by this PC's speed test." },
        { "estimate", "" },
    };
    for (const auto & m : marks) {
        plan_result p = plan_of({ plan_big().setups[0] });
        p.setups[0].speed_source = m.source;
        const std::string table = math_text(pc_big(), p);
        check_plain(table);
        CHECK(has(table, "\n     Speed measured on this PC.\n") == (std::string(m.source) == "measured"));
        CHECK(has(table, "\n     Speed corrected by this PC's speed test.\n") == (std::string(m.source) == "corrected"));
        CHECK(std::string(m.mark).empty() || has(table, std::string("\n     ") + m.mark + "\n"));
        // only a measured speed changes the line under the table: everything else is an estimate, as in v1.2.4
        CHECK(has(table, "\nSpeeds are estimates. A token is a piece of a word.") == (std::string(m.source) != "measured"));
        CHECK(has(json_setup(p.setups[0]), std::string(",\"speed_source\":\"") + m.source + "\"}"));
    }

    // a card that is not NVIDIA keeps 16 bit unless something else is typed, so a typed 4 has to be in the command
    // to type, also with a profile whose own precision is 4
    pc_facts other = pc_big();
    other.cards[0].backend       = "Vulkan";
    other.cards[0].dev_name      = "Vulkan0";
    other.cards[0].description   = "AMD Radeon RX 7800 XT";
    other.cards[0].vendor        = "amd";
    other.cards[0].nvidia_series = 0;
    setup amd = plan_big().setups[0];
    amd.profile         = "balanced";
    amd.chat_bits       = 4;
    amd.chat_bits_typed = true;
    CHECK(has(screen_text(other, plan_of({ amd })), " --chat-bits 4"));
    CHECK(has(math_text(other, plan_of({ amd })), " --chat-bits 4"));
    amd.chat_bits       = 16; // nothing typed: that card's own precision, not named
    amd.chat_bits_typed = false;
    CHECK(!has(screen_text(other, plan_of({ amd })), "--chat-bits"));

    // the chat length list counts with the setup that would start: here 4 bit in RAM
    plan_result ram = plan_16();
    for (auto & s : ram.setups) {
        s.chat_bits = 4;
    }
    const std::string lengths = screen_input("C", "", false, pc_16(), ram, user_choice()).text;
    check_plain(lengths);
    CHECK(has(lengths, "  4  64k     about 49,000 words    takes about 0.6 GB of memory\n"));
    CHECK(has(lengths, "  8  1m      about 790,000 words   takes about 9.5 GB of memory\n"));

    // the start line is v1.2.4's, whatever the speed comes from
    for (const char * source : { "estimate", "measured", "corrected" }) {
        setup s = plan_big().setups[0];
        s.speed_source = source;
        CHECK_EQ_STR(start_text(s), "Starting Cherry on the graphics card, profile exact.\n"
                                    "About 93 tokens a second (estimate).");
    }

    // picking a chat length ends --context auto, whatever was picked
    user_choice mine;
    mine.context_auto = true;
    for (const auto & v : { std::make_pair("2", 16384), std::make_pair("8", 1048576), std::make_pair("0", 0) }) {
        const screen_reply r = on_screen(v.first, plan_big(), "C", false, mine);
        CHECK(r.action == screen_action::again && r.pending.empty());
        CHECK(!r.choice.context_auto && r.choice.context == v.second);
    }
    // the other lists keep it
    CHECK(on_screen("1", plan_big(), "M", false, mine).choice.context_auto);

    // the command to type always keeps a chat precision that was typed
    const auto command = [](setup st) {
        const std::string screen = screen_text(pc_big(), plan_of({ st }));
        const std::string mark   = "   Same as typing:  ";
        const size_t      at     = screen.find(mark);
        return at == std::string::npos ? "" : screen.substr(at + mark.size(), screen.find('\n', at) - at - mark.size());
    };
    setup typed_bits = plan_big().setups[0]; // cherry, exact: its own precision is 16
    CHECK(!has(command(typed_bits), "--chat-bits"));
    typed_bits.chat_bits = 4; // not typed: the plan's own choice is not repeated
    CHECK(!has(command(typed_bits), "--chat-bits"));
    typed_bits.chat_bits_typed = true;
    CHECK(has(command(typed_bits), " --chat-bits 4"));
    typed_bits.chat_bits = 16; // also when the profile has that precision anyway
    CHECK(has(command(typed_bits), " --chat-bits 16"));
    setup balanced = plan_16().setups[0]; // balanced: its own precision is 4
    balanced.chat_bits       = 16;
    balanced.chat_bits_typed = true;
    CHECK(has(command(balanced), " --chat-bits 16"));
}

//
// --json: everything v1.2.4 printed is printed still, in the same order, with the same values; what is new follows
//

// a small JSON reader that keeps the order of the fields and every value as written
struct json_value {
    char        kind = 0; // 'o' object, 'a' array, 's' string, 'v' number, true, false or null
    std::string text;     // a string or a plain value, as written
    std::vector<std::string> keys;  // of an object, in the order of the line
    std::vector<json_value>  items; // of an object (one for each key) or an array
};

static bool read_string(const std::string & s, size_t & at, std::string & out) {
    if (at >= s.size() || s[at] != '"') {
        return false;
    }
    const size_t begin = at++;
    while (at < s.size() && s[at] != '"') {
        at += s[at] == '\\' ? 2 : 1;
    }
    if (at >= s.size()) {
        return false;
    }
    out = s.substr(begin, ++at - begin);
    return true;
}

static bool read_json(const std::string & s, size_t & at, json_value & v) {
    if (at >= s.size()) {
        return false;
    }
    if (s[at] == '"') {
        v.kind = 's';
        return read_string(s, at, v.text);
    }
    if (s[at] == '{' || s[at] == '[') {
        v.kind           = s[at] == '{' ? 'o' : 'a';
        const char close = s[at] == '{' ? '}' : ']';
        ++at;
        if (at < s.size() && s[at] == close) {
            ++at;
            return true;
        }
        while (at < s.size()) {
            json_value  item;
            std::string key;
            if (v.kind == 'o') {
                if (!read_string(s, at, key) || at >= s.size() || s[at++] != ':') {
                    return false;
                }
            }
            if (!read_json(s, at, item)) {
                return false;
            }
            if (v.kind == 'o') {
                v.keys.push_back(key.substr(1, key.size() - 2));
            }
            v.items.push_back(item);
            if (at < s.size() && s[at] == ',') {
                ++at;
                continue;
            }
            return at < s.size() && s[at++] == close;
        }
        return false;
    }
    v.kind = 'v';
    while (at < s.size() && s[at] != ',' && s[at] != '}' && s[at] != ']') {
        v.text += s[at++];
    }
    return !v.text.empty();
}

// true when `now` holds everything of `old` in the old order; `added` gets "path:name,name" for every object with more
static bool same_as_before(const json_value & old, const json_value & now, const std::string & path,
                           std::vector<std::string> & added) {
    if (old.kind != now.kind) {
        return false;
    }
    if (old.kind == 'a') {
        if (old.items.size() != now.items.size()) {
            return false;
        }
        for (size_t i = 0; i < old.items.size(); ++i) {
            if (!same_as_before(old.items[i], now.items[i], path + "[]", added)) {
                return false;
            }
        }
        return true;
    }
    if (old.kind != 'o') {
        return old.text == now.text;
    }
    if (now.keys.size() < old.keys.size()) {
        return false;
    }
    for (size_t i = 0; i < old.keys.size(); ++i) {
        if (old.keys[i] != now.keys[i] ||
            !same_as_before(old.items[i], now.items[i], path.empty() ? old.keys[i] : path + "." + old.keys[i], added)) {
            return false;
        }
    }
    std::string more;
    for (size_t i = old.keys.size(); i < now.keys.size(); ++i) {
        more += (more.empty() ? "" : ",") + now.keys[i];
    }
    if (!more.empty()) {
        added.push_back(path + ":" + more);
    }
    return true;
}

static const std::string SETUP_ADDED =
    "chat_bits,longest_chat,speed_estimate_full_chat,reading_speed_estimate,gave_up,may_not_start,low_page_file,speed_source";

// `now` against the line of v1.2.4: what was added, exactly
static std::vector<std::string> added_to(const std::string & old, const std::string & now) {
    json_value a, b;
    size_t     i = 0, j = 0;
    CHECK(read_json(old, i, a) && i == old.size());
    CHECK(read_json(now, j, b) && j == now.size());
    std::vector<std::string> added;
    if (!same_as_before(a, b, "", added)) {
        fprintf(stderr, "v1.2.4: %s\nnow:    %s\n", old.c_str(), now.c_str());
        CHECK(false);
    }
    return added;
}

// the PC of the recorded lines
static pc_facts pc_recorded() {
    pc_facts pc = pc_of(63.9, aidev_plan::drive_kind::ssd, 12);
    pc.cards.push_back(card("NVIDIA GeForce RTX 3060", 12288));
    pc.cards[0].mem_free = 11 * aidev_plan::GiB;
    return pc;
}

static setup recorded(const char * model, place where, const char * profile, int context, double tok_s) {
    setup s       = make(model, where, profile, answer::full_speed, tok_s, "everything", "");
    s.context     = context;
    s.to_download = 0;
    return s;
}

static void test_v125_json() {
    // real lines of the v1.2.4 package (its --json, --benchmark --json and --dothemath --json output)
    const std::string PLAN =
        R"({"event":"plan","pc":{"ram_gb":64,"cores":12,"drive":"ssd","cards":[{"name":"NVIDIA GeForce RTX 3060","memory_gb":12.0,"free_gb":11.0,"backend":"CUDA","usable":true}]},"setup":{"model":"kiwi","where":"gpu","profile":"exact","context":2048,"chats":1,"quality":"good","answer":"full_speed","speed_estimate":76.1,"downloaded":true,"command":"aidevgen --model kiwi --where gpu --profile exact --context 2k"}})";
    const std::string STARTING = R"({"event":"starting","model":"kiwi","port":8133})";
    const std::string READY =
        R"({"event":"ready","url":"http://127.0.0.1:8133","api":"http://127.0.0.1:8133/v1","model":"kiwi","where":"gpu","profile":"exact","context":2048,"chats":1})";
    const std::string SPEED = R"({"event":"speed","tokens_per_second":92.7})";
    const std::string NEARLY = R"({"event":"warning","code":"chat_nearly_full","used":1815,"limit":2048})";
    const std::string FULL =
        // v1.2.6: the sentence is new, the event, its code and its fields are those of v1.2.4
        R"({"event":"error","code":"chat_full","message":"A chat is full (2,048 tokens) and its reply was cut. With several chats open it may not be the one on screen. Start a new chat there, or start aidevgen with a larger --context."})";
    const std::string STOPPED = R"({"event":"stopped","exit_code":0})";
    const std::string BENCHMARK =
        R"({"event":"benchmark","tokens_per_second":98.2,"setup":{"model":"kiwi","where":"gpu","profile":"exact","context":8192,"chats":1,"quality":"good","answer":"full_speed","speed_estimate":76.1,"downloaded":true,"command":"aidevgen --model kiwi --where gpu --profile exact"}})";
    const std::string CHOICES =
        R"({"event":"choices","pc":{"ram_gb":64,"cores":12,"drive":"ssd","cards":[{"name":"NVIDIA GeForce RTX 3060","memory_gb":12.0,"free_gb":11.0,"backend":"CUDA","usable":true}]},"setups":[)"
        R"({"model":"cherry","where":"hybrid","profile":"exact","context":8192,"chats":1,"quality":"best","answer":"full_speed","speed_estimate":62.9,"downloaded":true,"command":"aidevgen --model cherry --where hybrid --profile exact","n":1,"recommended":true},)"
        R"({"model":"mango","where":"hybrid","profile":"exact","context":8192,"chats":1,"quality":"best","answer":"full_speed","speed_estimate":66.8,"downloaded":true,"command":"aidevgen --model mango --where hybrid --profile exact","n":2,"recommended":false},)"
        R"({"model":"durian","where":"hybrid","profile":"exact","context":8192,"chats":1,"quality":"very good","answer":"full_speed","speed_estimate":72.4,"downloaded":true,"command":"aidevgen --model durian --where hybrid --profile exact","n":3,"recommended":false},)"
        R"({"model":"kiwi","where":"gpu","profile":"exact","context":8192,"chats":1,"quality":"good","answer":"full_speed","speed_estimate":76.1,"downloaded":true,"command":"aidevgen --model kiwi --where gpu --profile exact","n":4,"recommended":false},)"
        R"({"model":"ternberry","where":"hybrid","profile":"exact","context":8192,"chats":1,"quality":"lower","answer":"full_speed","speed_estimate":52.6,"downloaded":true,"command":"aidevgen --model ternberry --where hybrid --profile exact","n":5,"recommended":false},)"
        R"({"model":"kiwi","where":"cpu","profile":"balanced","context":8192,"chats":1,"quality":"good","answer":"full_speed","speed_estimate":31.3,"downloaded":true,"command":"aidevgen --model kiwi --where cpu --profile balanced","n":6,"recommended":false},)"
        R"({"model":"durian","where":"cpu","profile":"balanced","context":8192,"chats":1,"quality":"very good","answer":"full_speed","speed_estimate":28.1,"downloaded":true,"command":"aidevgen --model durian --where cpu --profile balanced","n":7,"recommended":false},)"
        R"({"model":"ternberry","where":"cpu","profile":"balanced","context":8192,"chats":1,"quality":"lower","answer":"full_speed","speed_estimate":26.6,"downloaded":true,"command":"aidevgen --model ternberry --where cpu --profile balanced","n":8,"recommended":false},)"
        R"({"model":"mango","where":"cpu","profile":"balanced","context":8192,"chats":1,"quality":"best","answer":"full_speed","speed_estimate":24.5,"downloaded":true,"command":"aidevgen --model mango --where cpu --profile balanced","n":9,"recommended":false},)"
        R"({"model":"cherry","where":"cpu","profile":"balanced","context":8192,"chats":1,"quality":"best","answer":"full_speed","speed_estimate":18.7,"downloaded":true,"command":"aidevgen --model cherry --where cpu --profile balanced","n":10,"recommended":false}]})";

    const pc_facts pc = pc_recorded();
    const setup    s  = recorded("kiwi", place::gpu, "exact", 2048, 76.1);

    std::vector<std::string> added = added_to(PLAN, json_plan(pc, s));
    CHECK(added == std::vector<std::string>({ "setup:" + SETUP_ADDED }));
    CHECK(added_to(STARTING, json_starting("kiwi", 8133)).empty());
    CHECK(added_to(READY, json_ready(s, 8133)) == std::vector<std::string>({ ":chat_bits,chat_store,chat_store_limit_gb" }));
    CHECK(added_to(SPEED, json_speed(92.7)).empty());
    CHECK(added_to(NEARLY, json_chat_nearly_full(1815, 2048)).empty());
    CHECK(added_to(FULL, json_error("chat_full", chat_full_text(2048))).empty());
    CHECK(added_to(STOPPED, json_stopped(0)).empty());
    const setup measured = recorded("kiwi", place::gpu, "exact", 8192, 76.1);
    CHECK(added_to(BENCHMARK, json_benchmark(98.2, json_setup(measured))) ==
          std::vector<std::string>({ "setup:" + SETUP_ADDED }));

    const struct { const char * model; place where; const char * profile; double tok_s; } rows[] = {
        { "cherry", place::hybrid, "exact", 62.9 }, { "mango", place::hybrid, "exact", 66.8 },
        { "durian", place::hybrid, "exact", 72.4 }, { "kiwi", place::gpu, "exact", 76.1 },
        { "ternberry", place::hybrid, "exact", 52.6 }, { "kiwi", place::cpu, "balanced", 31.3 },
        { "durian", place::cpu, "balanced", 28.1 }, { "ternberry", place::cpu, "balanced", 26.6 },
        { "mango", place::cpu, "balanced", 24.5 }, { "cherry", place::cpu, "balanced", 18.7 },
    };
    plan_result      plan;
    std::vector<int> order;
    for (const auto & r : rows) {
        order.push_back((int) plan.setups.size());
        plan.setups.push_back(recorded(r.model, r.where, r.profile, 8192, r.tok_s));
    }
    plan.recommended = 0;
    added = added_to(CHOICES, json_choices(pc, plan, order));
    CHECK(added == std::vector<std::string>(10, "setups[]:" + SETUP_ADDED));

    // what v1.2.4 had no record of here has the same shape as in v1.2.4: retry is plan's setup
    const std::string SETUP_OLD = PLAN.substr(PLAN.find("\"setup\":") + 8, PLAN.size() - PLAN.find("\"setup\":") - 9);
    CHECK(added_to("{\"event\":\"retry\",\"reason\":\"did_not_start\",\"setup\":" + SETUP_OLD + "}", json_retry(s)) ==
          std::vector<std::string>({ "setup:" + SETUP_ADDED }));
    CHECK_EQ_STR(json_download("kiwi", 21155090688), "{\"event\":\"download\",\"model\":\"kiwi\",\"bytes_left\":21155090688}");
    // a --force start has no plan: its setup stays as it was
    CHECK_EQ_STR(json_force_setup(s, "cpu-kiwi"), "{\"model\":\"kiwi\",\"where\":\"gpu\",\"profile\":\"exact\",\"context\":2048,"
                                                  "\"chats\":1,\"command\":\"aidevgen --force cpu-kiwi\"}");

    // the new fields: their values, their types, and what they are when the plan has nothing to say
    CHECK(has(json_setup(s), ",\"chat_bits\":16,\"longest_chat\":0,\"speed_estimate_full_chat\":0.0,\"reading_speed_estimate\":0.0,"
                             "\"gave_up\":[],\"may_not_start\":false,\"low_page_file\":false,\"speed_source\":\"estimate\"}"));
    setup n               = s;
    n.chat_bits           = 4;
    n.longest_chat        = 524288;
    n.est_tok_s_full_chat = 41.26;
    n.est_read_tok_s      = 905;
    n.gave_up             = { "one_guess", "batch_512" };
    n.chat_over_ram       = true;
    n.low_page_file       = true;
    n.speed_source        = "measured";
    CHECK(has(json_setup(n), "\"command\":\"" + setup_command(n) + "\",\"chat_bits\":4,\"longest_chat\":524288,"
                             "\"speed_estimate_full_chat\":41.3,\"reading_speed_estimate\":905.0,\"gave_up\":[\"one_guess\",\"batch_512\"],"
                             "\"may_not_start\":true,\"low_page_file\":true,\"speed_source\":\"measured\"}"));
    CHECK(has(json_ready(n, 8080), "\"chats\":1,\"chat_bits\":4,\"chat_store\":\"\",\"chat_store_limit_gb\":0.0}"));
    // in "choices" the new fields come after n and recommended, at the end of each setup
    plan_result one = plan_of({ n });
    CHECK(has(json_choices(pc, one, { 0 }), "\",\"n\":1,\"recommended\":true,\"chat_bits\":4,"));
}

//
// v1.2.6
//

static const char * const STORE_DIR = "C:\\models\\models--aidevgen--Kiwi-Qwen4-35B-A3B-1bit-GGUF\\chats";

static void test_v126_help() {
    // the main help: every line it had is there still, in the same order; four new lines
    const std::vector<std::string> now = lines_of(help_text_v2());
    std::vector<option_row>        before;
    for (const auto & r : launcher_options()) {
        if (r.name != "--chat-store" && r.name != "--chat-store-size" && r.name != "--self-measure") {
            before.push_back(r);
        }
    }
    size_t                   at = 0;
    std::vector<std::string> added;
    const std::vector<std::string> old = lines_of(help_text_from(before));
    for (const auto & l : now) {
        if (at < old.size() && l == old[at]) {
            ++at;
        } else {
            added.push_back(l);
        }
    }
    CHECK(at == old.size());
    CHECK(added == std::vector<std::string>({
        "  --chat-store FOLDER  keeps finished chats in this folder; off = not on the drive",
        "  --chat-store-size N  the most drive space for finished chats, like 20g or 500m",
        "  --self-measure       with --json, run the short speed check at a first start too",
    }));

    // the pages of the new options, in the layout of every page
    for (const std::string topic : { "chat-store", "chat-store-size", "self-measure" }) {
        const std::string page = help_topic_text(topic);
        check_text(page);
        const std::vector<std::string> lines = lines_of(page);
        CHECK(lines.size() > 4 && lines[1].empty() && lines.back().empty());
        CHECK(page.rfind("--" + topic, 0) == 0 && has(lines[0], "     "));
        CHECK(has(page, "\n  Left out:   "));
        CHECK(lines.size() > 2 && lines[lines.size() - 2].rfind("  Example:    aidevgen --", 0) == 0);
        for (const auto & word : option_words(page)) {
            const auto & rows = launcher_options();
            CHECK(std::any_of(rows.begin(), rows.end(), [&](const option_row & o) { return o.name == word; }));
        }
        CHECK_EQ_STR(help_topic_text("--" + topic), page);
        CHECK_EQ_STR(closest_help_topic(topic), topic);
    }
    CHECK_EQ_STR(help_topic_text("chat-store-size"), R"(--chat-store-size N     the most drive space for finished chats

  --chat-store-size 20g    20 GB
  --chat-store-size 500m   500 MB

  Left out:   what is free on that drive at the start, less 16 GB or a tenth of the drive, whichever
              is more.
  One chat:   about 0.3 GB for a full 8k chat and 0.9 GB for a full 64k chat, with the usual 4 bit
              chat memory. These are estimates.
  Full:       aidevgen deletes no chat by itself. A chat that finds no room is not written; it is
              read again when you go on with it. That is slower, and nothing is lost.
  Folder:     see aidevgen --help chat-store.
  Example:    aidevgen --model kiwi --chat-store-size 20g
)");
    CHECK(has(help_topic_text("chat-store"), "\n  --chat-store off     keeps nothing on the drive\n"));
    CHECK(has(flat(help_topic_text("chats")), "N a whole number from 1 to 8 auto 2 when this PC has the memory for a second chat"));
    CHECK(has(flat(help_topic_text("help")), "New pages: chat-store, chat-store-size, self-measure. Pages: model, where,"));
    // the older names still find their page
    CHECK_EQ_STR(closest_help_topic("chat"), "chats");
    CHECK_EQ_STR(closest_help_topic("chatbits"), "chat-bits");
    CHECK_EQ_STR(closest_help_topic("chatstore"), "chat-store");
}

static void test_v126_store_on_screen() {
    plan_result plan = plan_16();
    const std::string without       = screen_text(pc_16(), plan);
    const std::string without_table = math_text(pc_16(), plan);
    const std::string without_start = start_text(plan.setups[0]);
    CHECK_EQ_STR(chat_store_text(plan.setups[0]), "");
    CHECK_EQ_STR(chat_store_small_text(plan.setups[0]), "");

    for (auto & s : plan.setups) {
        s.chat_bits = 4;
        set_chat_store(s, STORE_DIR, 137932);
    }
    const std::string store = std::string("Finished chats are kept on the drive, up to 134.7 GB, in this folder:\n") + STORE_DIR;
    CHECK_EQ_STR(chat_store_text(plan.setups[0]), store);
    CHECK_EQ_STR(chat_store_small_text(plan.setups[0]), "");
    // the start screen: two more lines, everything else as it was
    std::string screen = screen_text(pc_16(), plan);
    const std::string on_screen_lines = std::string("   Finished chats are kept on the drive, up to 134.7 GB, in this folder:\n   ") + STORE_DIR + "\n";
    const size_t at = screen.find(on_screen_lines);
    CHECK(at != std::string::npos && has(screen, on_screen_lines + "   Same as typing:  "));
    if (at != std::string::npos) {
        CHECK_EQ_STR(screen.erase(at, on_screen_lines.size()), without);
    }
    CHECK_EQ_STR(start_text(plan.setups[0]), without_start + "\n" + store);
    // the table names it once, above the rows
    std::string table = math_text(pc_16(), plan);
    const size_t row = table.find(store + "\n");
    CHECK(row != std::string::npos && table.find("Finished chats", row + 1) == std::string::npos);
    CHECK(!has(table, "every AI model has a folder of its own"));
    if (row != std::string::npos) {
        CHECK_EQ_STR(without_command(table.erase(row, store.size() + 1)), without_command(without_table));
    }
    set_chat_store(plan.setups[1], "C:\\models\\other\\chats", 137932);
    CHECK(has(math_text(pc_16(), plan), store + "\nThat is for the first setup below; every AI model has a folder of its own.\n"));

    // a folder with spaces or longer than the window is never cut into lines
    const std::string deep = "C:\\" + std::string(70, 'a') + " b\\" + std::string(70, 'c') + " d\\chats";
    set_chat_store(plan.setups[0], deep, 500);
    CHECK(has(screen_text(pc_16(), plan), "up to 500 MB, in this folder:\n   " + deep + "\n"));

    // no room for one full chat: one sentence
    setup small     = plan.setups[0];
    small.context   = 65536;
    set_chat_store(small, STORE_DIR, 500);
    CHECK(small.chat_store_small);
    check_plain(chat_store_small_text(small));
    CHECK_EQ_STR(flat(chat_store_small_text(small)),
                 "The drive space for finished chats (500 MB) is smaller than one full chat (about 825 MB), so a long chat is not "
                 "kept there; free space on the drive, or choose another folder with --chat-store.");
}

static void test_v126_long_chats_on_screen() {
    // forgetting: both numbers, in plain words
    plan_result plan = plan_16();
    for (auto & s : plan.setups) {
        s.chat_bits   = 4;
        s.context     = 1048576;
        s.chat_memory = 131072;
        s.chat_length = 1048576;
    }
    const std::string both = "Looks back 128k tokens word for word, the chat can go on to 1m.";
    const std::string screen = screen_text(pc_16(), plan);
    check_plain(screen);
    CHECK(has(screen, "\n   " + both + "\n") && !has(screen, "Remembers"));
    CHECK(has(start_text(plan.setups[0]), "\n" + both));
    const std::string table = math_text(pc_16(), plan);
    check_plain(table);
    CHECK(has(table, "\n     " + both + "\n"));
    CHECK(has(flat(table), "It takes about 1.2 GB of memory")); // what is kept, not the whole length
    // everything is kept (also always with exact): the words of v1.2.5
    for (auto & s : plan.setups) {
        s.chat_memory = 1048576;
    }
    CHECK(!has(screen_text(pc_16(), plan), "Looks back") && has(screen_text(pc_16(), plan), "Remembers about 790,000 words of a chat (1m)."));
    CHECK(!has(math_text(pc_16(), plan), "Looks back"));
    setup odd       = plan.setups[0];
    odd.chat_memory = 100000;
    CHECK(has(start_text(odd), "Looks back 100,000 tokens word for word, the chat can go on to 1m."));
}

static void test_v126_places() {
    // --chats auto: the places that were started are the chats of every text and of "ready"
    setup s  = plan_16().setups[0];
    s.places = 2;
    CHECK(has(screen_text(pc_16(), plan_of({ s })), "\n   2 chats at the same time. The speed is for all of them together.\n"));
    CHECK(has(screen_text(pc_16(), plan_of({ s })), " --chats 2\n"));
    CHECK(has(json_ready(s, 8080), "\"context\":8192,\"chats\":2,"));
    CHECK(has(json_setup(s), "\"context\":8192,\"chats\":2,"));
    CHECK(has(json_setup(s), " --chats 2\",\"chat_bits\""));
    setup one  = s;
    one.places = 1; // A2: the same lines as without --chats
    setup left = s;
    left.places = 0;
    CHECK_EQ_STR(json_setup(one), json_setup(left));
    CHECK_EQ_STR(json_ready(one, 8080), json_ready(left, 8080));
    CHECK_EQ_STR(screen_text(pc_16(), plan_of({ one })), screen_text(pc_16(), plan_of({ left })));
    // a table in which only some setups have a second place says it at those
    setup other = plan_16().setups[1];
    other.places = 1;
    const std::string mixed = math_text(pc_16(), plan_of({ s, other }));
    check_plain(mixed);
    CHECK(has(mixed, "\n     2 chats at the same time. The speed is for all of them together.\n"));
    CHECK(!has(mixed, "The speed is for all 2 chats together."));
    CHECK(has(math_text(pc_16(), plan_of({ s, s })), "\nThe speed is for all 2 chats together."));
}

static void test_v126_ready() {
    setup s = recorded("kiwi", place::gpu, "exact", 2048, 76.1);
    set_chat_store(s, STORE_DIR, 137932);
    CHECK(has(json_ready(s, 8133), ",\"chats\":1,\"chat_bits\":16,\"chat_store\":"
                                   "\"C:\\\\models\\\\models--aidevgen--Kiwi-Qwen4-35B-A3B-1bit-GGUF\\\\chats\",\"chat_store_limit_gb\":134.7}"));
    // no other event has it, and no other event changes with it
    setup none = s;
    set_chat_store(none, "", 0);
    CHECK_EQ_STR(json_setup(s), json_setup(none));
    CHECK_EQ_STR(json_plan(pc_recorded(), s), json_plan(pc_recorded(), none));
    CHECK_EQ_STR(json_retry(s), json_retry(none));
    set_chat_store(s, "C:/caf\xC3\xA9", 500);
    CHECK(has(json_ready(s, 8133), "\"chat_store\":\"C:/caf\\u00e9\",\"chat_store_limit_gb\":0.5}"));
}

//
// v1.2.7: card types that aidevgen never ran, and --library. every card, setup and plan here is made by hand, so the
// texts do not depend on what the plan decides
//

static aidev_plan::card_fact other_card(const char * backend, const char * dev, const char * description, int mib, bool shared) {
    aidev_plan::card_fact c;
    c.backend       = backend;
    c.dev_name      = dev;
    c.description   = description;
    c.mem_total     = mib * aidev_plan::MiB;
    c.shared_memory = shared;
    return c;
}

static aidev_plan::card_fact metal_card()  { return other_card("Metal", "MTL0", "Apple M4 Pro", 36864, true); }
static aidev_plan::card_fact opencl_card() { return other_card("OpenCL", "GPUOpenCL", "QUALCOMM Adreno(TM) 830", 11000, true); }
static aidev_plan::card_fact rocm_card()   { return other_card("ROCm", "ROCm0", "AMD Radeon RX 7900 XTX", 24560, false); }
static aidev_plan::card_fact builtin_card() {
    return other_card("Vulkan", "Vulkan1", "Intel(R) Iris(R) Xe Graphics", 8192, true);
}

// a setup of a card type that aidevgen never ran: no speed
static setup untested(const char * model, place where, const char * backend, bool shared) {
    setup s         = make(model, where, "balanced", answer::full_speed, 0, "everything", ALL_HERE, "", false);
    s.backend       = backend;
    s.untested_card = true;
    s.shared_card   = shared;
    return s;
}

static pc_facts pc_two_cards() {
    pc_facts pc = pc_big();
    pc.cards.push_back(rocm_card());
    return pc;
}

// two tested setups and two untested ones, in the order the plan gives them
static plan_result plan_two_and_two() {
    setup cherry   = make("cherry", place::hybrid, "exact", answer::full_speed, 63, "everything", ALL_HERE);
    setup mango    = make("mango", place::cpu, "balanced", answer::slower, 6.2, "41% of experts", "Part is read from the drive.");
    cherry.backend = "CUDA";
    return plan_of({ cherry, mango, untested("mango", place::hybrid, "ROCm", false), untested("kiwi", place::gpu, "ROCm", false) });
}

static void test_v127_card_lines() {
    pc_facts pc = pc_of(47.9, aidev_plan::drive_kind::ssd, 14);

    const struct { aidev_plan::card_fact card; const char * line; } lines[] = {
        { metal_card(), "Graphics card Apple M4 Pro (36 GB): Apple Metal, shares the RAM, untested card type" },
        { opencl_card(), "Graphics card QUALCOMM Adreno 830 (11 GB): OpenCL, shares the RAM, untested card type" },
        { rocm_card(), "Graphics card Radeon RX 7900 XTX (24 GB): AMD ROCm, untested card type" },
        { builtin_card(), "Graphics card Iris Xe Graphics (8 GB): Vulkan, shares the RAM, untested card type" },
        { other_card("SYCL", "SYCL0", "Intel(R) Arc(TM) A770 Graphics", 16288, false),
          "Graphics card Arc A770 Graphics (16 GB): Intel SYCL, untested card type" },
        { other_card("OpenVINO", "OPENVINO0", "Intel(R) Arc(TM) Graphics", 8192, true),
          "Graphics card Arc Graphics (8 GB): Intel OpenVINO, shares the RAM, untested card type" },
    };
    for (const auto & l : lines) {
        pc.cards             = { l.card };
        const std::string t  = facts_text(pc);
        check_text(t);
        // "no graphics card" is not said beside one
        CHECK_EQ_STR(t, std::string("Your PC: 48 GB memory, 14-core processor\n") + l.line);
    }

    // beside a tested card the first line stays as it was
    pc                       = pc_big();
    const std::string before = facts_text(pc);
    CHECK_EQ_STR(before, "Your PC: 64 GB memory, 12-core processor, graphics card RTX 3060 (12 GB)");
    pc.cards.push_back(builtin_card());
    CHECK_EQ_STR(facts_text(pc), before + "\nGraphics card Iris Xe Graphics (8 GB): Vulkan, shares the RAM, untested card type");

    // one that cannot be used says so and why; one that works through another part of aidevgen is named once
    aidev_plan::card_fact old = opencl_card();
    old.usable                = false;
    old.why_not               = "This chip is too old.";
    pc                        = pc_of(11.9, aidev_plan::drive_kind::ssd, 8);
    pc.cards                  = { old };
    CHECK_EQ_STR(facts_text(pc), "Your PC: 12 GB memory, 8-core processor\n"
                                 "Graphics card QUALCOMM Adreno 830 (11 GB): OpenCL, shares the RAM, untested card type, not used\n"
                                 "QUALCOMM Adreno 830 is not used: This chip is too old.");
    aidev_plan::card_fact arc_vulkan = other_card("Vulkan", "Vulkan0", "Intel(R) Arc(TM) A770 Graphics", 16288, false);
    aidev_plan::card_fact arc_sycl   = other_card("SYCL", "SYCL0", "Intel(R) Arc(TM) A770 Graphics", 16288, false);
    pc.cards                         = { arc_vulkan, arc_sycl };
    CHECK_EQ_STR(facts_text(pc), "Your PC: 12 GB memory, 8-core processor, graphics card Arc A770 Graphics (16 GB)\n"
                                 "Graphics card Arc A770 Graphics (16 GB): Intel SYCL, untested card type");
    pc.cards[1].usable = false;
    CHECK_EQ_STR(facts_text(pc), "Your PC: 12 GB memory, 8-core processor, graphics card Arc A770 Graphics (16 GB)");

    CHECK_EQ_STR(card_library_words("CUDA"), "NVIDIA CUDA");
    CHECK_EQ_STR(card_library_words("Vulkan"), "Vulkan");
}

static void test_v127_math() {
    const pc_facts    pc   = pc_two_cards();
    const plan_result plan = plan_two_and_two();
    const std::string t    = math_text(pc, plan);
    check_text(t);
    CHECK_EQ_STR(without_command(t).substr(0, without_command(t).find("\nUntested card types")),
R"(Your PC: 64 GB memory, 12-core processor, graphics card RTX 3060 (12 GB)
Graphics card Radeon RX 7900 XTX (24 GB): AMD ROCm, untested card type

BEST FOR YOUR PC
  1  Cherry                 best quality     about 63 tokens a second    uses the graphics card
     To start it, type:  <command>

WITHOUT THE GRAPHICS CARD (slower)
  2  Mango                       best           about 6.2            processor only
     slower       Part of the model is read from the drive while replying. It still runs.
)");
    CHECK_EQ_STR(t.substr(t.find("\nUntested card types")), std::string(R"(
Untested card types (never run with aidevgen by us, no speed estimate):
  3  Mango                       best           not measured         graphics card
     To start it, type:  aidevgen --model mango --where hybrid --library rocm
  4  Kiwi                        good           not measured         graphics card
     To start it, type:  aidevgen --model kiwi --where gpu --library rocm
aidevgen --benchmark with the same choices measures it on this PC.

Speeds are estimates. A token is a piece of a word.)") + ASK);

    // the rows before the untested block are letter for letter those of the plan without the untested setups
    plan_result tested = plan;
    tested.setups.resize(2);
    pc_facts one = pc_big();
    const std::string old = without_command(math_text(one, tested, false));
    const std::string now = without_command(math_text(one, plan, false));
    const size_t      at  = old.find("\nSpeeds are estimates.");
    CHECK(at != std::string::npos && now.compare(0, at, old, 0, at) == 0);
    CHECK(!has(old, "Untested") && !has(old, "not measured") && !has(old, "--library"));

    // the numbers: the untested rows follow, and are started and measured by their number
    CHECK(table_order(plan) == std::vector<int>({ 0, 1, 2, 3 }));
    screen_reply r = screen_input("3", "", true, pc, plan, user_choice());
    CHECK(r.action == screen_action::start && r.index == 2);
    r = screen_input("t4", "", true, pc, plan, user_choice());
    CHECK(r.action == screen_action::test && r.index == 3);
    r = screen_input("5", "", true, pc, plan, user_choice());
    CHECK(r.action == screen_action::again && r.index == -1);

    // a model is listed once for each card library; the plan's order decides which way
    plan_result twice = plan;
    twice.setups.push_back(untested("mango", place::gpu, "ROCm", false));
    CHECK(table_order(twice) == std::vector<int>({ 0, 1, 2, 3 }));
    twice.setups.push_back(untested("mango", place::gpu, "Vulkan", true));
    CHECK(table_order(twice) == std::vector<int>({ 0, 1, 2, 3, 5 }));

    // one that this PC measured stands among the others, with its speed, and still says what it is
    plan_result measured            = plan;
    measured.setups[3].est_tok_s    = 12;
    measured.setups[3].speed_source = "measured";
    const std::string m             = math_text(pc, measured, false);
    check_text(m);
    CHECK(has(m, "OTHER AI MODELS YOU CAN RUN"));
    CHECK(has(m, "about 12             graphics card\n     Speed measured on this PC.\n     Untested card type (AMD ROCm).\n"));
    CHECK(m.find("Kiwi") < m.find("Untested card types"));
    // a number that nobody measured is never shown for such a card
    plan_result wrong                     = plan;
    wrong.setups[2].est_tok_s             = 33;
    wrong.setups[2].est_tok_s_full_chat   = 31;
    wrong.setups[2].est_read_tok_s        = 900;
    CHECK(!has(math_text(pc, wrong), "about 33") && !has(math_text(pc, wrong), "about 31") && !has(math_text(pc, wrong), "about 900"));

    // only untested card types beside the processor: the processor's rows are not "without the graphics card"
    pc_facts mac = pc_of(47.9, aidev_plan::drive_kind::ssd, 14);
    mac.cards    = { metal_card() };
    setup cpu    = make("kiwi", place::cpu, "balanced", answer::full_speed, 30, "everything", ALL_HERE);
    setup other  = make("mango", place::cpu, "balanced", answer::full_speed, 25, "everything", ALL_HERE);
    const std::string mt = math_text(mac, plan_of({ cpu, other, untested("kiwi", place::gpu, "Metal", true) }), false);
    check_text(mt);
    CHECK(has(mt, "OTHER AI MODELS YOU CAN RUN") && !has(mt, "WITHOUT THE GRAPHICS CARD"));
    CHECK(has(mt, "\nUntested card types (never run with aidevgen by us, no speed estimate):\n  3  Kiwi "));
    CHECK(has(mt, "     To start it, type:  aidevgen --model kiwi --where gpu --library metal\n"));

    // an untested one that is recommended (--library, or --where gpu without a tested card): the first block
    plan_result best       = plan_of({ untested("mango", place::gpu, "Metal", true), cpu });
    const std::string top  = math_text(mac, best, false);
    check_text(top);
    CHECK(has(top, "BEST FOR YOUR PC\n  1  Mango                  best quality     speed not measured    uses the graphics card\n"
                   "     Untested card type (Apple Metal): never run with aidevgen by us.\n"
                   "     To start it, type:  aidevgen --model mango --where gpu --library metal\n"));
    CHECK(has(top, "\nWITHOUT THE GRAPHICS CARD\n") && !has(top, "(slower)"));
    // a profile that is not the one such a setup gets by itself is named
    best.setups[0].profile = "fast";
    best.setups[0].context = 65536;
    CHECK(has(math_text(mac, best, false), "aidevgen --model mango --where gpu --profile fast --context 64k --library metal\n"));

    // --details: the full command names the library too
    CHECK(has(math_text(pc, plan, false, true), "Command:  aidevgen --model kiwi --where gpu --profile balanced --library rocm\n"));
}

static void test_v127_start_lines() {
    const setup shared = untested("mango", place::gpu, "Metal", true);
    CHECK_EQ_STR(card_start_text(shared, true),
                 "Untested card type (Apple Metal): aidevgen was never run on it by us. If it does not start, aidevgen\n"
                 "goes on with the processor. The card shares the RAM, so the whole model is on the card.");
    // a speed test tries nothing else
    CHECK_EQ_STR(card_start_text(shared, false),
                 "Untested card type (Apple Metal): aidevgen was never run on it by us. The card shares the RAM, so\n"
                 "the whole model is on the card.");
    CHECK_EQ_STR(card_start_text(untested("mango", place::hybrid, "ROCm", false), true),
                 "Untested card type (AMD ROCm): aidevgen was never run on it by us. If it does not start, aidevgen\n"
                 "goes on with the processor.");
    for (const setup & s : { plan_two_and_two().setups[0], plan_two_and_two().setups[1] }) {
        CHECK_EQ_STR(card_start_text(s, true), "");
    }
    CHECK(has(start_text(shared), "There is no speed estimate for this setup."));

    // a hybrid choice on a card that shares the RAM: nothing is behind it
    setup changed         = shared;
    changed.changed_where = true;
    CHECK_EQ_STR(changed_place_text(changed), "The card shares the RAM, so the whole model is on the card.");

    // of a card type that never ran nobody says that the processor is slower than it
    setup cpu   = make("mango", place::cpu, "balanced", answer::full_speed, 25, "everything", ALL_HERE);
    CHECK_EQ_STR(step_down_text(shared, cpu), "Mango did not start on the graphics card. Trying the processor now.");

    // the start screen of a recommended untested setup
    pc_facts mac = pc_of(47.9, aidev_plan::drive_kind::ssd, 14);
    mac.cards    = { metal_card() };
    const std::string screen = screen_text(mac, plan_of({ shared, cpu }));
    check_text(screen);
    CHECK_EQ_STR(screen.substr(0, screen.find("\n\nEnter = start it")),
                 "Your PC: 48 GB memory, 14-core processor\n"
                 "Graphics card Apple M4 Pro (36 GB): Apple Metal, shares the RAM, untested card type\n\n"
                 "Best for your PC:\n"
                 "   Mango     best quality     speed not measured     uses the graphics card\n"
                 "   Untested card type (Apple Metal): never run with aidevgen by us.\n"
                 "   Same as typing:  aidevgen --model mango --where gpu --library metal");
    // on a Mac the start screen says Mac, and nothing else changes
    std::string as_mac = screen;
    for (size_t at = as_mac.find(" Mac"); at != std::string::npos; at = as_mac.find(" Mac")) {
        as_mac.erase(at, 4); // none before
    }
    CHECK_EQ_STR(as_mac, screen);
    as_mac = screen_text(mac, plan_of({ shared, cpu }), "", true);
    check_text(as_mac);
    CHECK(has(as_mac, "Your Mac: ") && has(as_mac, "Best for your Mac:") && has(as_mac, "for this Mac, with its speed"));
    CHECK(!has(as_mac, "PC"));
}

static void test_v127_library_not_here() {
    const pc_facts pc  = pc_big();
    setup          cpu = make("mango", place::cpu, "balanced", answer::full_speed, 25, "everything", ALL_HERE);
    const plan_result on_cpu = plan_of({ cpu });
    user_choice       c;
    CHECK_EQ_STR(library_missing_text(c, pc, on_cpu), ""); // no --library
    c.library                = "Metal";
    const std::string none   = "No Apple Metal graphics card can be used for this, so the processor does the work.";
    CHECK_EQ_STR(library_missing_text(c, pc, on_cpu), none);
    c.where = place::cpu; // the processor was asked for
    CHECK_EQ_STR(library_missing_text(c, pc, on_cpu), "");
    c.where = place::gpu;
    CHECK_EQ_STR(library_missing_text(c, pc, plan_of({ untested("mango", place::gpu, "Metal", true), cpu })), "");

    // a card of that library is there: its weight format, or its memory
    pc_facts mac = pc_of(15.8, aidev_plan::drive_kind::ssd, 8);
    mac.cards    = { metal_card() };
    CHECK_EQ_STR(library_missing_text(c, mac, on_cpu),
                 "The Apple Metal graphics card has too little memory for this, so the processor does the work.");
    c.model                             = "ternberry";
    const aidev_plan::model_row * m     = aidev_plan::find_model("ternberry");
    const std::string             why   = aidev_plan::card_cannot_run(metal_card(), *m);
    CHECK(!why.empty());
    CHECK_EQ_STR(library_missing_text(c, mac, on_cpu), why);

    // it takes the place of the line of --where gpu without a card, on the screen, in the table and at the start
    setup changed         = cpu;
    changed.changed_where = true;
    const std::string generic = "No graphics card can be used for this";
    CHECK(has(screen_text(pc, plan_of({ changed })), generic)); // without --library: as before
    const std::string screen = screen_text(pc, plan_of({ changed }), none);
    check_text(screen);
    CHECK(has(flat(screen), none) && !has(screen, generic));
    const std::string table = math_text(pc, plan_of({ changed }), false, false, none);
    check_text(table);
    CHECK(has(table, "(12 GB)\n" + none + "\n") && !has(table, generic));
    CHECK_EQ_STR(card_start_text(changed, true, none), none);
    CHECK_EQ_STR(card_start_text(cpu, true, none), none);
}

static void test_v127_same_words_other_library() {
    // an NVIDIA card and an AMD card through Vulkan, both tested: "--where hybrid" alone picks the NVIDIA one, so a
    // setup of the other one (from --library vulkan) names its library
    pc_facts pc = pc_approved();
    pc.cards.push_back(other_card("Vulkan", "Vulkan0", "AMD Radeon RX 6600", 8176, false));
    setup s   = make("mango", place::hybrid, "balanced", answer::full_speed, 40, "everything", ALL_HERE);
    s.backend = "Vulkan";
    CHECK(has(screen_text(pc, plan_of({ s })), " --where hybrid --profile balanced --library vulkan\n"));
    s.backend = "CUDA";
    CHECK(!has(screen_text(pc, plan_of({ s })), "--library"));
}

static void test_v127_json() {
    pc_facts pc = pc_recorded();
    setup    s  = recorded("kiwi", place::gpu, "exact", 8192, 76.1);
    s.backend   = "CUDA";
    // a PC and a setup without such a card: no new field, so the lines are those of v1.2.6
    CHECK(!has(json_pc(pc), "shared_memory") && !has(json_pc(pc), "tested"));
    CHECK(!has(json_setup(s), "untested_card") && !has(json_setup(s), "shared_card"));
    const std::string old_setup = json_setup(s);

    aidev_plan::card_fact m = metal_card();
    m.mem_free              = 30720 * aidev_plan::MiB;
    pc.cards.push_back(m);
    CHECK_EQ_STR(json_pc(pc),
        "{\"ram_gb\":64,\"cores\":12,\"drive\":\"ssd\",\"cards\":["
        "{\"name\":\"NVIDIA GeForce RTX 3060\",\"memory_gb\":12.0,\"free_gb\":11.0,\"backend\":\"CUDA\",\"usable\":true,"
        "\"shared_memory\":false,\"tested\":true},"
        "{\"name\":\"Apple M4 Pro\",\"memory_gb\":36.0,\"free_gb\":30.0,\"backend\":\"Metal\",\"usable\":true,"
        "\"shared_memory\":true,\"tested\":false}]}");

    const setup u = untested("mango", place::gpu, "Metal", true);
    CHECK_EQ_STR(json_setup(u),
        "{\"model\":\"mango\",\"where\":\"gpu\",\"profile\":\"balanced\",\"context\":8192,\"chats\":1,\"quality\":\"best\","
        "\"answer\":\"full_speed\",\"speed_estimate\":0.0,\"downloaded\":false,"
        "\"command\":\"aidevgen --model mango --where gpu --profile balanced --library metal\",\"chat_bits\":16,"
        "\"longest_chat\":0,\"speed_estimate_full_chat\":0.0,\"reading_speed_estimate\":0.0,\"gave_up\":[],"
        "\"may_not_start\":false,\"low_page_file\":false,\"speed_source\":\"estimate\",\"untested_card\":true,"
        "\"shared_card\":true}");
    CHECK_EQ_STR(json_setup(s), old_setup);
    setup separate = untested("mango", place::hybrid, "ROCm", false);
    CHECK(has(json_setup(separate), ",\"speed_source\":\"estimate\",\"untested_card\":true,\"shared_card\":false}"));
    CHECK(has(json_plan(pc, u), ",\"untested_card\":true,\"shared_card\":true}}"));
    CHECK(has(json_retry(u), ",\"untested_card\":true,\"shared_card\":true}}"));
    CHECK(has(json_benchmark(12, json_setup(u)), ",\"untested_card\":true,\"shared_card\":true}}"));
    CHECK_EQ_STR(json_ready(u, 8080).substr(json_ready(u, 8080).find(",\"chat_bits\"")),
                 ",\"chat_bits\":16,\"chat_store\":\"\",\"chat_store_limit_gb\":0.0}"); // as it was

    // "choices": when one setup has them, every setup of the list has them, at its end
    const std::string both = json_choices(pc, plan_of({ s, u }), { 0, 1 });
    CHECK(has(both, "\"n\":1,\"recommended\":true,\"chat_bits\":16,"));
    CHECK(has(both, "\"speed_source\":\"estimate\",\"untested_card\":false,\"shared_card\":false},{"));
    CHECK(has(both, "\"speed_source\":\"estimate\",\"untested_card\":true,\"shared_card\":true}]}"));
    const std::string plain_list = json_choices(pc, plan_of({ s, s }), { 0, 1 });
    CHECK(!has(plain_list, "untested_card") && !has(plain_list, "shared_card"));
}

static void test_v127_help() {
    const std::string page = help_topic_text("library");
    check_text(page);
    CHECK_EQ_STR(page, R"(--library NAME     only the graphics cards of one card library

  --library cuda       NVIDIA cards, through NVIDIA CUDA
  --library vulkan     cards of most makers, through Vulkan
  --library rocm       AMD cards, through AMD ROCm
  --library sycl       Intel cards, through Intel SYCL
  --library metal      Apple chips, through Apple Metal
  --library opencl     Snapdragon chips and some others, through OpenCL
  --library openvino   Intel chips, through Intel OpenVINO

  Left out:   aidevgen picks for this PC. It does not pick an untested card type by itself until
              this PC has measured it.
  What:       a card library is the software through which aidevgen computes on a graphics card.
              Which of these work depends on the aidevgen download you have.
  Untested:   a card type marked "untested card type" was never run with aidevgen by us, so it has
              no speed estimate.
  Measure:    aidevgen --benchmark with the same choices measures it on this PC.
  No card:    with no card for the library, the processor does the work. aidevgen says so.
  OpenVINO:   an OpenVINO card is used only with --library openvino.
  Example:    aidevgen --model mango --where gpu --library metal
)");
    CHECK_EQ_STR(help_topic_text("--library"), page);
    CHECK_EQ_STR(closest_help_topic("library"), "library");
    CHECK_EQ_STR(closest_help_topic("libary"), "library");
    CHECK(has(flat(help_topic_text("help")), "Cards: library. New pages: chat-store, chat-store-size, self-measure."));
    CHECK(has(help_text_v2(), "\n  --library NAME       only the cards of one card library, like rocm or metal\n"));

    // the page and the options list say the same: the page has a row for every name the option takes, and no other
    size_t rows = 0;
    for (const std::string & line : lines_of(page)) {
        const std::string lead = "  --library ";
        if (line.rfind(lead, 0) == 0) {
            const std::string name = line.substr(lead.size(), line.find(' ', lead.size()) - lead.size());
            const cli_request r    = parse_cli({ "--library", name });
            CHECK(!r.bad && aidev_plan::library_option(r.choice.library) == name);
            ++rows;
        }
    }
    CHECK(rows == aidev_plan::libraries().size());
    for (const auto & word : option_words(page)) {
        const auto & all = launcher_options();
        CHECK(std::any_of(all.begin(), all.end(), [&](const option_row & o) { return o.name == word; }));
    }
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
    test_v125_math();
    test_v125_screens();
    test_v125_json();
    test_v126_help();
    test_v126_store_on_screen();
    test_v126_long_chats_on_screen();
    test_v126_places();
    test_v126_ready();
    test_v127_card_lines();
    test_v127_math();
    test_v127_start_lines();
    test_v127_library_not_here();
    test_v127_same_words_other_library();
    test_v127_json();
    test_v127_help();
    return test_summary("test-aidevgen-launcher-ui");
}
