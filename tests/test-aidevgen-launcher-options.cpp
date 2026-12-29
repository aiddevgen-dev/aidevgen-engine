// v1.2.4 tests: the options list, old and new names, setup -> llama-server options (tools/aidevgen-launcher/launcher-options.cpp)
// v1.2.5: --chat-bits, --context auto, the new start options, and every v1.2.4 command still giving its v1.2.4 answer
// v1.2.6: --chats auto, --chat-store, --chat-store-size, --self-measure, the folder for finished chats and its limit,
// and the engine options of a setup with and without the new fields
// standalone build (no CMake tree needed), from the repository root:
//   compile this file together with the plan's .cpp files (common/aidev-plan-*.cpp) and the launcher's pure
//   .cpp files (tools/aidevgen-launcher/launcher-*.cpp except launcher-main.cpp), with -I common -I tests

#include "aidev-plan.h"
#include "launcher-core.h"
#include "launcher-detect.h"
#include "launcher-options.h"
#include "aidev-plan-test.h"

#include <algorithm>
#include <cctype>
#include <string>
#include <utility>
#include <vector>

using aidev_plan::GiB;
using aidev_plan::MiB;
using aidev_plan::place;

typedef std::vector<std::string> words;

static std::string line(const words & args) {
    std::string s;
    for (const auto & a : args) {
        s += (s.empty() ? "" : " ") + a;
    }
    return s;
}

static bool has_token(const words & args, const std::string & token) {
    return std::find(args.begin(), args.end(), token) != args.end();
}

static bool has_pair(const words & args, const std::string & key, const std::string & value) {
    for (size_t i = 0; i + 1 < args.size(); ++i) {
        if (args[i] == key && args[i + 1] == value) {
            return true;
        }
    }
    return false;
}

static int count_token(const words & args, const std::string & token) {
    return (int) std::count(args.begin(), args.end(), token);
}

// shown to people: plain ASCII and no local path
static bool plain_text(const std::string & s) {
    return !s.empty() && s.find('\\') == std::string::npos && !has(s, ":/") &&
           std::all_of(s.begin(), s.end(), [](unsigned char c) { return c == '\n' || (c >= 0x20 && c <= 0x7E); });
}

static const aidev_plan::model_row & model(const std::string & id) {
    return *aidev_plan::find_model(id);
}

//
// the options list
//

static void test_every_row_is_accepted() {
    const auto & rows = launcher_options();
    for (const auto & r : rows) {
        const std::string value = r.value.empty()      ? "" :
                                  r.name == "--model"   ? "kiwi" :
                                  r.name == "--where"   ? "cpu" :
                                  r.name == "--profile" ? "balanced" :
                                  r.name == "--context" ? "16k" :
                                  r.name == "--chat-bits" ? "8" :
                                  r.name == "--chat-store" ? "off" :
                                  r.name == "--chat-store-size" ? "20g" :
                                  r.name == "--port"    ? "8090" :
                                  r.name == "--force"   ? "cpu-kiwi" :
                                  r.name == "--library" ? "metal" : "2";
        words spaced = value.empty() ? words{ r.name } : words{ r.name, value };
        if (r.name == "--details") {
            spaced.push_back("--dothemath"); // it goes with that one only
        }
        const cli_request s = parse_cli(spaced);
        CHECK(!s.bad && s.message.empty());
        if (!value.empty()) {
            CHECK(!parse_cli({ r.name + "=" + value }).bad);
            CHECK(parse_cli({ r.name }).bad); // the value is missing
        } else if (r.name != "--help") {      // "--help=model" names a page
            CHECK(parse_cli({ r.name + "=1" }).bad); // no value belongs there
        }
        CHECK(r.name.rfind("--", 0) == 0);
        CHECK(plain_text(r.help));
        CHECK(!has(r.help, "\n"));
        CHECK(std::count_if(rows.begin(), rows.end(), [&](const option_row & o) { return o.name == r.name; }) == 1);
    }
}

// one row per option, in the order of the help. models, places and profiles are not rows of their own
static void test_rows_in_order() {
    words got;
    for (const auto & r : launcher_options()) {
        got.push_back(r.group + ": " + r.name + (r.value.empty() ? "" : " " + r.value));
    }
    const words want = {
        "Model: --model NAME", "Where: --where PLACE", "Profile: --profile NAME", "Context: --context SIZE",
        "More: --chats N", "More: --chat-bits N", "More: --chat-store FOLDER", "More: --chat-store-size N",
        "More: --threads N", "More: --benchmark", "More: --dothemath",
        "More: --details", "More: --library NAME", // v1.2.7
        "Apps: --json", "Apps: --no-browser", "Apps: --port N", "Apps: --self-measure",
        "Help: --help",
        "Older: --exact", "Older: --force <plan>", "Older: --redetect",
    };
    CHECK_EQ_STR(line(got), line(want));
    CHECK(got == want);
    for (const auto & r : launcher_options()) {
        if (r.name == "--chats") {
            CHECK_EQ_STR(r.help, "N chats at the same time");
        }
        if (r.name == "--chat-bits") {
            CHECK_EQ_STR(r.help, "4, 8 or 16 bits for the chat memory; fewer bits take less memory");
        }
        if (r.name == "--json") {
            CHECK_EQ_STR(r.help, "answers as data, one line per event; never asks a question");
        }
    }
}

//
// reading the options
//

static void test_new_options() {
    const cli_request none = parse_cli({});
    CHECK(!none.bad && !none.help && !none.dothemath && !none.benchmark && !none.redetect && !none.exact);
    CHECK(!none.details && !none.json && !none.no_browser && none.port == 0 && none.help_topic.empty());
    CHECK(none.force.empty() && none.threads.empty() && none.message.empty());
    CHECK(none.choice.model.empty() && none.choice.where == place::any && none.choice.profile.empty());
    CHECK(none.choice.chats == 0 && none.choice.threads == 0 && none.choice.context == 0);
    CHECK(none.choice.chat_bits == 0 && !none.choice.context_auto);

    // the model: its id or its name, case ignored
    for (const auto & m : aidev_plan::models()) {
        std::string loud = m.id;
        for (auto & c : loud) {
            c = (char) std::toupper((unsigned char) c);
        }
        for (const std::string & typed : { m.id, m.name, loud }) {
            for (const words & args : { words{ "--model", typed }, words{ "--model=" + typed } }) {
                const cli_request r = parse_cli(args);
                CHECK(!r.bad);
                CHECK_EQ_STR(r.choice.model, m.id);
                CHECK(r.choice.where == place::any && r.choice.profile.empty());
            }
        }
    }
    const std::pair<const char *, place> places[] = {
        { "cpu", place::cpu }, { "gpu", place::gpu }, { "hybrid", place::hybrid },
        { "CPU", place::cpu }, { "Gpu", place::gpu }, { "HYBRID", place::hybrid },
    };
    for (const auto & p : places) {
        for (const words & args : { words{ "--where", p.first }, words{ std::string("--where=") + p.first } }) {
            const cli_request r = parse_cli(args);
            CHECK(!r.bad && r.choice.where == p.second && r.choice.model.empty());
        }
    }

    for (const auto & p : aidev_plan::profiles()) { // also the ones that are not offered
        CHECK_EQ_STR(parse_cli({ "--profile", p.name }).choice.profile, p.name);
        CHECK_EQ_STR(parse_cli({ "--profile=" + p.name }).choice.profile, p.name);
    }
    for (int n = 1; n <= 8; ++n) {
        CHECK(parse_cli({ "--chats", std::to_string(n) }).choice.chats == n);
        CHECK(parse_cli({ "--chats=" + std::to_string(n) }).choice.chats == n);
    }
    CHECK(parse_cli({ "--dothemath" }).dothemath);
    CHECK(parse_cli({ "--dothemath", "--details" }).details);
    CHECK(parse_cli({ "--details", "--dothemath" }).details);
    CHECK(parse_cli({ "--json" }).json);
    CHECK(parse_cli({ "--no-browser" }).no_browser);
    for (const int port : { 1024, 8080, 8090, 65535 }) {
        CHECK(parse_cli({ "--port", std::to_string(port) }).port == port);
        CHECK(parse_cli({ "--port=" + std::to_string(port) }).port == port);
    }

    // everything together, in any order
    for (const words & args : { words{ "--model", "durian", "--where", "hybrid", "--profile", "high", "--context", "64k",
                                       "--chats", "2", "--threads", "6", "--json", "--no-browser", "--port", "9000" },
                                words{ "--port=9000", "--no-browser", "--json", "--threads=6", "--chats=2", "--context=64k",
                                       "--profile=high", "--where=hybrid", "--model=durian" } }) {
        const cli_request r = parse_cli(args);
        CHECK(!r.bad);
        CHECK_EQ_STR(r.choice.model, "durian");
        CHECK(r.choice.where == place::hybrid);
        CHECK_EQ_STR(r.choice.profile, "high");
        CHECK(r.choice.context == 65536);
        CHECK(r.choice.chats == 2);
        CHECK(r.choice.threads == 6);
        CHECK_EQ_STR(r.threads, "6");
        CHECK(r.json && r.no_browser && r.port == 9000);
    }
    // the same thing said twice is fine, and the last number counts
    CHECK(!parse_cli({ "--model", "kiwi", "--model=Kiwi", "--where", "cpu", "--where=CPU", "--context", "8k", "--context",
                       "8192", "--profile", "fast", "--profile", "fast" }).bad);
    CHECK(parse_cli({ "--chats", "2", "--chats", "3" }).choice.chats == 3);
    CHECK(parse_cli({ "--port", "9000", "--port", "9001" }).port == 9001);
    CHECK(!parse_cli({ "--dothemath", "--model", "mango", "--where", "gpu", "--profile", "exact", "--context", "32k" }).bad);
    CHECK(!parse_cli({ "--benchmark", "--model", "kiwi", "--where", "cpu", "--json" }).bad);
}

static void test_old_options() {
    for (const auto & name : force_names()) {
        for (const words & args : { words{ "--force", name }, words{ "--force=" + name } }) {
            const cli_request r = parse_cli(args);
            CHECK(!r.bad);
            CHECK_EQ_STR(r.force, name);
            CHECK(r.choice.model.empty() && r.choice.where == place::any && r.choice.profile.empty());
        }
    }
    CHECK(parse_cli({ "--force=" }).force.empty() && !parse_cli({ "--force=" }).bad); // as before: not given
    // the options that always went together with --force still do
    const cli_request r = parse_cli({ "--force", "cpu-mango", "--threads", "8", "--exact", "--benchmark", "--redetect" });
    CHECK(!r.bad && r.exact && r.benchmark && r.redetect);
    CHECK_EQ_STR(r.force, "cpu-mango");
    CHECK_EQ_STR(r.threads, "8");

    CHECK(parse_cli({ "--exact" }).exact);
    CHECK_EQ_STR(parse_cli({ "--exact" }).choice.profile, "exact");
    CHECK(!parse_cli({ "--exact", "--profile", "exact" }).bad);
    CHECK(parse_cli({ "--threads", "12" }).choice.threads == 12);
    CHECK(parse_cli({ "--threads=12" }).choice.threads == 12);
    CHECK(parse_cli({ "--threads", "256" }).choice.threads == 256);
    CHECK(parse_cli({ "--benchmark" }).benchmark);
    CHECK(parse_cli({ "--redetect" }).redetect);
    for (const char * h : { "--help", "-h", "/?" }) {
        CHECK(parse_cli({ h }).help && !parse_cli({ h }).bad);
        // asking for help gives the help, whatever else is wrong
        CHECK(parse_cli({ "--nonsense", h }).help && !parse_cli({ "--nonsense", h }).bad);
        CHECK(parse_cli({ h, "--kiwi", "--mango" }).message.empty());
    }
}

static void test_help_topics() {
    for (const char * h : { "--help", "-h", "/?" }) {
        CHECK(parse_cli({ h }).help_topic.empty());
        for (const char * typed : { "model", "--model", "-model", "MODEL", "--Model", "--model=kiwi" }) {
            const cli_request r = parse_cli({ h, typed });
            CHECK(r.help && !r.bad && r.message.empty());
            CHECK_EQ_STR(r.help_topic, "model");
        }
    }
    for (const words & args : { words{ "--help=model" }, words{ "--help=--model" }, words{ "--help=MODEL" },
                                words{ "--nonsense", "--help", "model" }, words{ "--help", "model", "--help" } }) {
        const cli_request r = parse_cli(args);
        CHECK(r.help && !r.bad);
        CHECK_EQ_STR(r.help_topic, "model");
    }
    // the word is handed on as it is: the screens know which pages there are
    for (const char * topic : { "where", "profile", "context", "chats", "chat-bits", "threads", "benchmark", "dothemath",
                                "json", "port", "no-browser", "banana" }) {
        CHECK_EQ_STR(parse_cli({ "--help", topic }).help_topic, topic);
        CHECK_EQ_STR(parse_cli({ "--help", std::string("--") + topic }).help_topic, topic);
        CHECK_EQ_STR(parse_cli({ std::string("--help=") + topic }).help_topic, topic);
    }
    // another word for help is no topic
    for (const words & args : { words{ "--help", "--help" }, words{ "--help", "-h" }, words{ "-h", "/?" }, words{ "--help=" } }) {
        const cli_request r = parse_cli(args);
        CHECK(r.help && !r.bad && r.help_topic.empty());
    }
    // asking for help gives the help, also where a value was expected
    for (const char * o : { "--model", "--where", "--profile", "--context", "--chats", "--chat-bits", "--threads", "--port",
                            "--force" }) {
        for (const char * h : { "--help", "-h", "/?" }) {
            const cli_request r = parse_cli({ o, h });
            CHECK(r.help && !r.bad && r.message.empty());
        }
        CHECK_EQ_STR(parse_cli({ o, "--help=model" }).help_topic, "model");
    }
    // the topic is not read as an option of its own
    CHECK(!parse_cli({ "--help", "--json" }).json);
    CHECK(parse_cli({ "--json", "--help" }).json);
    // and "--json" is never taken as a value, so an app gets its answer as data
    for (const char * o : { "--model", "--where", "--context", "--chat-bits", "--port" }) {
        const cli_request r = parse_cli({ o, "--json" });
        CHECK(r.bad && r.json && has(r.message, std::string(o) + " needs a value"));
    }
}

// a refused line: bad, with one plain sentence that holds `part`
static void check_bad(const words & args, const std::string & part) {
    const cli_request r = parse_cli(args);
    CHECK(r.bad);
    CHECK(plain_text(r.message));
    if (!has(r.message, part)) {
        CHECK_EQ_STR(r.message, "... " + part + " ... (for " + line(args) + ")");
    }
}

// a refused line with exactly this sentence
static void check_says(const words & args, const std::string & sentence) {
    const cli_request r = parse_cli(args);
    CHECK(r.bad);
    CHECK(plain_text(r.message));
    if (r.message != sentence) {
        CHECK_EQ_STR(r.message, sentence + " (for " + line(args) + ")");
    }
}

static std::string did_you_mean(const std::string & instead) {
    return "aidevgen doesn't know that option. Did you mean " + instead + "? Run aidevgen --help to see all options.";
}

static void test_context() {
    const std::pair<const char *, int> good[] = {
        { "8k", 8192 }, { "64K", 65536 }, { "1m", 1048576 }, { "65536", 65536 }, { "2k", 2048 }, { "128k", 131072 },
    };
    for (const auto & g : good) {
        for (const words & args : { words{ "--context", g.first }, words{ std::string("--context=") + g.first } }) {
            const cli_request r = parse_cli(args);
            CHECK(!r.bad && r.choice.context == g.second);
        }
    }
    const std::string wrong = "--context needs a size like 8k, 16k, 32k or 64k (from 2k to 1m).";
    for (const char * size : { "64", "0k", "2m", "abc", "", "-8k", "8 k", "8kb", "99999999999999999999" }) {
        check_says({ "--context", size }, wrong);
        check_says({ std::string("--context=") + size }, wrong);
    }
    check_says({ "--context", "8k", "--context", "64k" }, "Choose one chat length: --context 8k or --context 64k, not both.");
    check_says({ "--context=1m", "--context=10000" }, "Choose one chat length: --context 1m or --context 10000, not both.");
}

//
// v1.2.5: what is new to type
//

static void test_chat_bits() {
    for (const int bits : { 4, 8, 16 }) {
        const std::string n = std::to_string(bits);
        for (const words & args : { words{ "--chat-bits", n }, words{ "--chat-bits=" + n } }) {
            const cli_request r = parse_cli(args);
            CHECK(!r.bad && r.message.empty() && r.choice.chat_bits == bits);
            CHECK(r.choice.context == 0 && r.choice.profile.empty()); // it changes nothing else
        }
        CHECK(!parse_cli({ "--chat-bits", n, "--chat-bits=" + n }).bad); // the same said twice
        // every profile takes it, exact too: the launcher says at the start what it means there
        for (const auto & p : aidev_plan::profiles()) {
            const cli_request r = parse_cli({ "--profile", p.name, "--chat-bits", n });
            CHECK(!r.bad && r.choice.profile == p.name && r.choice.chat_bits == bits);
        }
        CHECK(!parse_cli({ "--exact", "--chat-bits", n }).bad);
        CHECK(!parse_cli({ "--dothemath", "--where", "gpu", "--chat-bits", n }).bad);
        CHECK(!parse_cli({ "--benchmark", "--model", "kiwi", "--chat-bits", n, "--json" }).bad);
    }
    const std::string wrong = "--chat-bits needs 4, 8 or 16.";
    for (const char * n : { "", "0", "1", "2", "5", "6", "12", "15", "17", "32", "-4", "4.0", "4bit", "q4", "four", " 4",
                            "99999999999999999999", "C:\\Users\\someone\\x.gguf" }) {
        check_says({ "--chat-bits", n }, wrong);
        check_says({ std::string("--chat-bits=") + n }, wrong);
    }
    check_says({ "--chat-bits" }, "--chat-bits needs a value after it. Run aidevgen --help to see all options.");
    check_says({ "--chat-bits", "4", "--chat-bits", "8" },
               "Choose one precision of the chat memory: --chat-bits 4 or --chat-bits 8, not both.");
    check_says({ "--chat-bits=16", "--chat-bits=4" },
               "Choose one precision of the chat memory: --chat-bits 16 or --chat-bits 4, not both.");
    // --force is one fixed setup: the new choice can't go with it either. the old sentence stays for the old choices
    const std::string forced = "--force starts one fixed setup, so it can't be used together with --chat-bits. "
                               "Leave --force out to choose it yourself.";
    check_says({ "--force", "cpu-kiwi", "--chat-bits", "4" }, forced);
    check_says({ "--chat-bits=16", "--force=cuda-cherry" }, forced);
    check_bad({ "--force", "cpu-kiwi", "--chat-bits", "4", "--model", "kiwi" }, "a model, a place, --profile");
}

static void test_context_auto() {
    for (const words & args : { words{ "--context", "auto" }, words{ "--context=auto" },
                                words{ "--context", "auto", "--context=auto" } }) {
        const cli_request r = parse_cli(args);
        CHECK(!r.bad && r.message.empty());
        CHECK(r.choice.context_auto && r.choice.context == 0);
    }
    CHECK(!parse_cli({ "--context", "8k" }).choice.context_auto);
    CHECK(!parse_cli({ "--dothemath", "--context", "auto", "--model", "kiwi", "--where", "cpu", "--profile", "balanced",
                       "--chats", "2", "--chat-bits", "8" }).bad);
    // only this one new word: every other word is refused as before, letter for letter
    for (const char * size : { "AUTO", "Auto", "automatic", "auto ", " auto", "autok", "max", "longest" }) {
        check_says({ "--context", size }, "--context needs a size like 8k, 16k, 32k or 64k (from 2k to 1m).");
    }
    check_says({ "--context", "8k", "--context", "auto" }, "Choose one chat length: --context 8k or --context auto, not both.");
    check_says({ "--context=auto", "--context=64k" }, "Choose one chat length: --context auto or --context 64k, not both.");
    // it is a chat length, so --force refuses it with the sentence it always had
    check_says({ "--force", "cpu-kiwi", "--context", "auto" },
               "--force starts one fixed setup, so it can't be used together with a model, a place, --profile, a chat length, "
               "--chats or --dothemath. Leave --force out to choose them yourself.");
}

//
// v1.2.5: nothing old changes (the record of v1.2.4: 60 commands and 39 values of --context, run\surface_probe.sh
// and run\context_probe.sh on the published package)
//

// the words of one command line, as the probe typed them
static words split(const std::string & text) {
    words  v;
    size_t from = 0;
    while (from < text.size()) {
        const size_t to = text.find(' ', from);
        v.push_back(text.substr(from, to - from));
        from = to == std::string::npos ? text.size() : to + 1;
    }
    return v;
}

static void test_v124_commands() {
    const char * good[] = {
        "--dothemath", "--dothemath --details", "--dothemath --json",
        "--dothemath --model mango", "--dothemath --model cherry", "--dothemath --model kiwi",
        "--dothemath --model durian", "--dothemath --model ternberry",
        "--dothemath --where cpu", "--dothemath --where hybrid", "--dothemath --where gpu",
        "--dothemath --profile exact", "--dothemath --profile exact_fast", "--dothemath --profile high",
        "--dothemath --profile balanced", "--dothemath --profile fast", "--dothemath --profile faster",
        "--dothemath --profile turbo", "--dothemath --profile turbo_plus", "--dothemath --profile extra_fast",
        "--dothemath --context 2k", "--dothemath --context 8k", "--dothemath --context 16k", "--dothemath --context 32k",
        "--dothemath --context 64k", "--dothemath --context 128k", "--dothemath --context 256k",
        "--dothemath --context 512k", "--dothemath --context 1m", "--dothemath --context 16384", "--dothemath --context 64K",
        "--dothemath --chats 1", "--dothemath --chats 8", "--dothemath --threads 1", "--dothemath --threads 256",
        "--dothemath --no-browser", "--dothemath --port 8090", "--dothemath --exact", "--dothemath --redetect",
        "--dothemath --model kiwi --where cpu --profile balanced --context 64k --chats 2 --threads 8 --json",
    };
    for (const char * cmd : good) {
        const cli_request r = parse_cli(split(cmd));
        CHECK(!r.bad && r.message.empty() && r.dothemath);
        CHECK(r.choice.chat_bits == 0 && !r.choice.context_auto); // nothing new comes in by itself
    }
    CHECK(parse_cli({ "--help" }).help && parse_cli({ "--help" }).help_topic.empty());
    CHECK_EQ_STR(parse_cli({ "--help", "json" }).help_topic, "json");

    const std::string context  = "--context needs a size like 8k, 16k, 32k or 64k (from 2k to 1m).";
    const std::string chats    = "--chats needs a whole number from 1 to 8.";
    const std::string threads  = "--threads needs a whole number from 1 to 256.";
    const std::string port     = "--port needs a whole number from 1024 to 65535.";
    const std::string no_model = "There is no AI model with that name. The models are: mango, cherry, kiwi, durian, ternberry.";
    const std::string kiwi     = "aidevgen doesn't know that option. Did you mean --model kiwi? Run aidevgen --help to see all options.";
    const std::pair<const char *, std::string> wrong[] = {
        { "--dothemath --model foo", no_model },
        { "--dothemath --model", "--model needs a value after it. Run aidevgen --help to see all options." },
        { "--dothemath --kiwi", kiwi },
        { "--dothemath --cpu", "aidevgen doesn't know that option. Did you mean --where cpu? Run aidevgen --help to see all options." },
        { "--dothemath --where tpu", "--where needs cpu, gpu or hybrid." },
        { "--dothemath --profile nope", "There is no profile with that name. The profiles are: exact, exact_fast, high, "
                                        "balanced, fast, faster, turbo, turbo_plus." },
        { "--dothemath --context 1k", context },
        { "--dothemath --context 2m", context },
        { "--dothemath --context abc", context },
        { "--dothemath --chats 0", chats },
        { "--dothemath --chats 9", chats },
        { "--dothemath --threads 0", threads },
        { "--dothemath --threads 257", threads },
        { "--dothemath --port 80", port },
        { "--dothemath --port 70000", port },
        { "--dothemath --bogus", "aidevgen doesn't know that option. Run aidevgen --help to see all options." },
        { "--dothemath --force nope", "Unknown --force value; use one of cpu-kiwi, cpu-mango, cpu-lowram, cuda-cherry, vulkan-cherry." },
        { "--dothemath --json --model foo", no_model },
        { "--dothemath --json --kiwi", kiwi },
        { "--dothemath --json --port 80", port },
        { "--dothemath --json --context 2m", context },
    };
    for (const auto & w : wrong) {
        check_says(split(w.first), w.second);
    }
}

// the 39 values of --context of the record. the one line that may differ is "auto"
static void test_v124_context_values() {
    const std::pair<const char *, int> values[] = { // 0 = refused
        { "1k", 0 }, { "2k", 2048 }, { "3k", 3072 }, { "4k", 4096 }, { "8k", 8192 }, { "12k", 12288 }, { "16k", 16384 },
        { "32k", 32768 }, { "64k", 65536 }, { "100k", 102400 }, { "128k", 131072 }, { "200k", 204800 }, { "256k", 262144 },
        { "512k", 524288 }, { "1000k", 1024000 }, { "1024k", 1048576 }, { "1025k", 0 }, { "1m", 1048576 }, { "1M", 1048576 },
        { "2m", 0 }, { "0.5m", 0 }, { "1.5k", 0 }, { "2047", 0 }, { "2048", 2048 }, { "5000", 5000 }, { "8192", 8192 },
        { "64000", 64000 }, { "65536", 65536 }, { "1048576", 1048576 }, { "1048577", 0 }, { "8K", 8192 }, { "64K", 65536 },
        { "64kb", 0 }, { "8 k", 0 }, { "k", 0 }, { "abc", 0 }, { "", 0 },
    };
    for (const auto & v : values) {
        const cli_request r = parse_cli({ "--context", v.first });
        if (v.second == 0) {
            check_says({ "--context", v.first }, "--context needs a size like 8k, 16k, 32k or 64k (from 2k to 1m).");
        } else {
            CHECK(!r.bad && r.choice.context == v.second && !r.choice.context_auto);
        }
    }
    CHECK(parse_cli({}).choice.context == 0); // left out = 8k
}

// the new option's name must not take over an answer that another name had: on a tie the older one still wins
static void test_new_name_keeps_old_answers() {
    CHECK_EQ_STR(closest_option("--chat"), "--chats");
    CHECK_EQ_STR(closest_option("--chat-ts"), "--chats"); // two slips from both: --chats, as before
    CHECK_EQ_STR(closest_option("--chatz"), "--chats");
    CHECK_EQ_STR(closest_option("--chat-bit"), "--chat-bits");
    CHECK_EQ_STR(closest_option("--chatbits"), "--chat-bits");
    check_says({ "--chat-bit" }, did_you_mean("--chat-bits"));
}

//
// v1.2.6: what is new to type
//

static void test_chats_auto() {
    for (const words & args : { words{ "--chats", "auto" }, words{ "--chats=auto" }, words{ "--chats", "auto", "--chats=auto" } }) {
        const cli_request r = parse_cli(args);
        CHECK(!r.bad && r.message.empty() && r.choice.chats_auto && r.choice.chats == 0);
    }
    // left out, or a number: exactly as before
    CHECK(!parse_cli({}).choice.chats_auto && parse_cli({}).choice.chats == 0);
    for (int n = 1; n <= 8; ++n) {
        const cli_request r = parse_cli({ "--chats", std::to_string(n) });
        CHECK(!r.bad && !r.choice.chats_auto && r.choice.chats == n);
    }
    CHECK(!parse_cli({ "--chats", "auto", "--context", "auto", "--model", "kiwi", "--where", "cpu", "--json" }).bad);
    CHECK(!parse_cli({ "--dothemath", "--chats", "auto" }).bad);

    // together with a number, in both orders
    check_says({ "--chats", "auto", "--chats", "3" }, "Choose one number of chats: --chats auto or --chats 3, not both.");
    check_says({ "--chats=3", "--chats=auto" }, "Choose one number of chats: --chats 3 or --chats auto, not both.");
    check_says({ "--chats", "1", "--chats", "auto", "--json" }, "Choose one number of chats: --chats 1 or --chats auto, not both.");

    // only this one new word: every other one is refused as before, letter for letter
    for (const char * n : { "AUTO", "Auto", "auto ", " auto", "autos", "0", "9", "max", "2auto", "" }) {
        check_says({ "--chats", n }, "--chats needs a whole number from 1 to 8.");
    }
    // it is a number of chats, so --force refuses it with the sentence it always had
    check_says({ "--force", "cpu-kiwi", "--chats", "auto" },
               "--force starts one fixed setup, so it can't be used together with a model, a place, --profile, a chat length, "
               "--chats or --dothemath. Leave --force out to choose them yourself.");
}

static void test_chat_store_options() {
    CHECK(parse_cli({}).choice.chat_store.empty() && parse_cli({}).choice.chat_store_size_mb == 0);
    for (const char * folder : { "C:\\my chats", "C:/chats", "/home/me/chats", "chats", "..\\chats", "\\\\server\\share\\chats", "off-line" }) {
        for (const words & args : { words{ "--chat-store", folder }, words{ std::string("--chat-store=") + folder },
                                    words{ "--chat-store", folder, "--chat-store", folder } }) {
            const cli_request r = parse_cli(args);
            CHECK(!r.bad && r.message.empty());
            CHECK_EQ_STR(r.choice.chat_store, folder); // as typed: the program makes the whole path of it
        }
    }
    for (const char * off : { "off", "OFF", "Off" }) {
        CHECK_EQ_STR(parse_cli({ "--chat-store", off }).choice.chat_store, "off");
    }
    // a forgotten folder never takes the next option for one, and a quote is a sign of a cut line of Windows
    const std::string wrong = "--chat-store needs a folder, or off.";
    for (const char * value : { "", "--model", "-np", "C:\\my chats\" --json", "a\nb" }) {
        check_says({ "--chat-store", value }, wrong);
        check_says({ std::string("--chat-store=") + value }, wrong);
    }
    check_says({ "--chat-store" }, "--chat-store needs a value after it. Run aidevgen --help to see all options.");
    CHECK(parse_cli({ "--chat-store", "--json" }).json && parse_cli({ "--chat-store", "--json" }).bad);
    CHECK(parse_cli({ "--chat-store", "--help" }).help);
    // two folders: refused, and neither is repeated
    const std::string twice = "Choose one folder for finished chats: --chat-store is there twice, with two different values.";
    check_says({ "--chat-store", "C:/Users/someone/a", "--chat-store", "C:/Users/someone/b" }, twice);
    check_says({ "--chat-store", "C:/a", "--chat-store=off" }, twice);
    check_says({ "--chat-store=off", "--chat-store", "C:/a" }, twice);

    // the size: a whole number with g or m
    const std::pair<const char *, long long> sizes[] = {
        { "20g", 20480 }, { "20G", 20480 }, { "1g", 1024 }, { "500m", 500 }, { "500M", 500 }, { "1m", 1 }, { "2048m", 2048 },
        { "9999999g", 9999999ll * 1024 },
    };
    for (const auto & v : sizes) {
        for (const words & args : { words{ "--chat-store-size", v.first }, words{ std::string("--chat-store-size=") + v.first } }) {
            const cli_request r = parse_cli(args);
            CHECK(!r.bad && r.choice.chat_store_size_mb == v.second && r.choice.chat_store.empty());
        }
    }
    const std::string wrong_size = "--chat-store-size needs a size with g or m, like 20g or 500m.";
    for (const char * n : { "", "g", "m", "0g", "0m", "20", "20k", "20gb", "1.5g", "-1g", " 1g", "1 g", "1t", "auto", "off",
                            "10000000g", "99999999999999999999g", "C:/Users/someone/x" }) {
        check_says({ "--chat-store-size", n }, wrong_size);
        check_says({ std::string("--chat-store-size=") + n }, wrong_size);
    }
    CHECK(!parse_cli({ "--chat-store-size", "1g", "--chat-store-size", "1024m" }).bad); // the same said twice
    check_says({ "--chat-store-size", "20g", "--chat-store-size", "500m" },
               "Choose one size for finished chats: --chat-store-size 20g or --chat-store-size 500m, not both.");

    const std::string forced = "--force starts one fixed setup, so it can't be used together with --chat-store or --chat-store-size. "
                               "Leave --force out to choose them yourself.";
    check_says({ "--force", "cpu-kiwi", "--chat-store", "off" }, forced);
    check_says({ "--chat-store-size=1g", "--force=cuda-cherry" }, forced);
    const cli_request all = parse_cli({ "--model", "kiwi", "--chat-store", "C:/chats", "--chat-store-size", "2g", "--chats", "auto", "--json" });
    CHECK(!all.bad && all.json && all.choice.chat_store == "C:/chats" && all.choice.chat_store_size_mb == 2048 && all.choice.chats_auto);
}

static void test_self_measure() {
    CHECK(!parse_cli({}).self_measure);
    CHECK(parse_cli({ "--self-measure" }).self_measure && !parse_cli({ "--self-measure" }).bad);
    CHECK(parse_cli({ "--json", "--self-measure", "--model", "kiwi" }).self_measure);
    check_bad({ "--self-measure=1" }, "without a value");
}

// the names of v1.2.6 must not take over an answer that an older name had
static void test_v126_names_keep_old_answers() {
    const std::pair<const char *, const char *> old[] = {
        { "--chat", "--chats" }, { "--chatz", "--chats" }, { "--chat-ts", "--chats" }, { "--chat-bit", "--chat-bits" },
        { "--chatbits", "--chat-bits" }, { "--chat-bots", "--chat-bits" },
    };
    for (const auto & o : old) {
        CHECK_EQ_STR(closest_option(o.first), o.second);
    }
    CHECK_EQ_STR(closest_option("--chatstore"), "--chat-store");
    CHECK_EQ_STR(closest_option("--chat-stor"), "--chat-store");
    CHECK_EQ_STR(closest_option("--chat-storesize"), "--chat-store-size");
    CHECK_EQ_STR(closest_option("--selfmeasure"), "--self-measure");
}

static void test_port() {
    const std::string wrong = "--port needs a whole number from 1024 to 65535.";
    for (const char * n : { "0", "80", "1023", "65536", "-1", "abc", "", "8080.5", " 8080", "99999999999999999999" }) {
        check_says({ "--port", n }, wrong);
        check_says({ std::string("--port=") + n }, wrong);
    }
}

static void test_errors() {
    const std::string no_model = "There is no AI model with that name. The models are: mango, cherry, kiwi, durian, ternberry.";
    for (const char * name : { "banana", "", "kiw", "--kiwi" }) {
        check_says({ "--model", name }, no_model);
        check_says({ std::string("--model=") + name }, no_model);
    }
    check_says({ "--model", "mango", "--model", "kiwi" }, "Choose one AI model: --model mango or --model kiwi, not both.");
    check_says({ "--model=Kiwi", "--model=MANGO" }, "Choose one AI model: --model kiwi or --model mango, not both.");
    for (const char * where : { "banana", "", "card", "any", "c" }) {
        check_says({ "--where", where }, "--where needs cpu, gpu or hybrid.");
        check_says({ std::string("--where=") + where }, "--where needs cpu, gpu or hybrid.");
    }
    check_says({ "--where", "cpu", "--where", "gpu" }, "Choose one place to run: --where cpu or --where gpu, not both.");
    check_says({ "--where=hybrid", "--where=cpu" }, "Choose one place to run: --where hybrid or --where cpu, not both.");
    check_says({ "--details" }, "--details goes together with --dothemath.");
    check_says({ "--details", "--model", "kiwi" }, "--details goes together with --dothemath.");
    check_says({ "--force", "cpu-kiwi", "--context", "64k" },
               "--force starts one fixed setup, so it can't be used together with a model, a place, --profile, a chat length, "
               "--chats or --dothemath. Leave --force out to choose them yourself.");

    check_bad({ "--profile", "banana" }, "exact, exact_fast, high, balanced");
    check_bad({ "--profile=" }, "no profile with that name");
    check_bad({ "--profile", "high", "--profile", "fast" }, "high or fast");
    for (const char * n : { "0", "9", "-1", "two", "", "2.5", "99999999999999999999", " 2" }) {
        check_bad({ "--chats", n }, "1 to 8");
        check_bad({ std::string("--chats=") + n }, "1 to 8");
    }
    for (const char * n : { "0", "257", "-4", "all", "" }) {
        check_bad({ "--threads", n }, "1 to 256");
    }
    check_bad({ "--force", "gpu-banana" }, "cpu-kiwi, cpu-mango, cpu-lowram, cuda-cherry, vulkan-cherry");
    for (const char * o : { "--model", "--where", "--profile", "--context", "--chats", "--threads", "--port", "--force" }) {
        check_bad({ o }, std::string(o) + " needs a value");
    }
    for (const char * o : { "--dothemath=1", "--details=1", "--benchmark=3", "--json=1", "--no-browser=yes", "--exact=1",
                            "--redetect=1" }) {
        check_bad({ o }, "without a value");
    }

    // --force is one fixed setup: nothing of it can be chosen
    for (const words & more : { words{ "--model", "kiwi" }, words{ "--where", "cpu" }, words{ "--where=gpu" },
                                words{ "--where", "hybrid" }, words{ "--profile", "high" }, words{ "--context", "8k" },
                                words{ "--context=64k" }, words{ "--chats", "2" }, words{ "--dothemath" } }) {
        words args = { "--force", "cpu-kiwi" };
        args.insert(args.end(), more.begin(), more.end());
        check_bad(args, "--force starts one fixed setup");
        std::rotate(args.begin(), args.begin() + 2, args.end()); // the order makes no difference
        check_bad(args, "--force starts one fixed setup");
    }
    // what only concerns an app goes with it
    CHECK(!parse_cli({ "--force", "cpu-kiwi", "--json", "--no-browser", "--port", "9000" }).bad);
    check_bad({ "--exact", "--profile", "balanced" }, "--exact means --profile exact");
    check_bad({ "--dothemath", "--benchmark" }, "--dothemath or --benchmark");
    // the first thing that is wrong is the one that is named
    check_bad({ "--chats", "0", "--profile", "banana" }, "--chats");
}

// --mango ... --ternberry and --cpu, --gpu, --hybrid are gone: each one answers with its new spelling
static void test_removed_forms() {
    for (const char * id : { "mango", "cherry", "kiwi", "durian", "ternberry" }) {
        const std::string old = std::string("--") + id;
        CHECK_EQ_STR(removed_option_hint(old), std::string("--model ") + id);
        check_says({ old }, did_you_mean(std::string("--model ") + id));
        check_says({ old + "=1" }, did_you_mean(std::string("--model ") + id));
        CHECK(parse_cli({ old }).choice.model.empty());
    }
    for (const auto & m : aidev_plan::models()) { // and so does a row added later
        CHECK_EQ_STR(removed_option_hint("--" + m.id), "--model " + m.id);
    }
    for (const char * w : { "cpu", "gpu", "hybrid" }) {
        const std::string old = std::string("--") + w;
        CHECK_EQ_STR(removed_option_hint(old), std::string("--where ") + w);
        check_says({ old }, did_you_mean(std::string("--where ") + w));
        check_says({ old + "=yes" }, did_you_mean(std::string("--where ") + w));
        CHECK(parse_cli({ old }).choice.where == place::any);
    }
    CHECK_EQ_STR(removed_option_hint("--KIWI"), "--model kiwi");
    for (const char * other : { "", "-", "--", "--model", "--where", "--help", "kiwi", "-kiwi", "--kiwii", "--banana" }) {
        CHECK_EQ_STR(removed_option_hint(other), "");
    }
}

static void test_mistyped() {
    CHECK_EQ_STR(closest_option("--modle"), "--model");
    CHECK_EQ_STR(closest_option("--model"), "--model");
    CHECK_EQ_STR(closest_option("-model"), "--model");
    CHECK_EQ_STR(closest_option("model"), "--model");
    CHECK_EQ_STR(closest_option("--MODEL"), "--model");
    CHECK_EQ_STR(closest_option("--wher"), "--where");
    CHECK_EQ_STR(closest_option("--profil"), "--profile");
    CHECK_EQ_STR(closest_option("--profil=fast"), "--profile");
    CHECK_EQ_STR(closest_option("--contxt"), "--context");
    CHECK_EQ_STR(closest_option("--do-the-math"), "--dothemath");
    CHECK_EQ_STR(closest_option("--nobrowser"), "--no-browser");
    CHECK_EQ_STR(closest_option("--jsn"), "--json");
    for (const char * far : { "", "-", "--", "--banana", "--abc", "--kiwi", "--cpu", "--temperature", "C:\\models\\mango",
                              "/home/me/kiwi", "kiwi.gguf", "hello there" }) {
        CHECK_EQ_STR(closest_option(far), "");
    }

    check_says({ "--modle" }, did_you_mean("--model"));
    check_says({ "--modle=kiwi" }, did_you_mean("--model"));
    check_says({ "--wher", "cpu" }, did_you_mean("--where"));
    // a mistyped short form that is gone leads to the new spelling too
    const std::pair<const char *, const char *> near[] = {
        { "--mnago", "--model mango" },  { "--chery", "--model cherry" },       { "--kiwii", "--model kiwi" },
        { "--durain", "--model durian" }, { "--ternbery", "--model ternberry" }, { "--cpi", "--where cpu" },
        { "--hibryd", "--where hybrid" }, { "-kiwi", "--model kiwi" },           { "mango", "--model mango" },
    };
    for (const auto & n : near) {
        check_says({ n.first }, did_you_mean(n.second));
    }
    CHECK_EQ_STR(parse_cli({ "--banana" }).message, "aidevgen doesn't know that option. Run aidevgen --help to see all options.");
    // a file dropped on aidevgen keeps its own message
    for (const char * file : { "C:\\Users\\someone\\secret\\mango.gguf", "/home/someone/kiwi", "notes.txt", "" }) {
        CHECK(parse_cli({ file }).bad);
        CHECK_EQ_STR(parse_cli({ file }).message, unknown_option_message());
    }
    // what was typed is never repeated: it can be a path with the user's name in it
    const std::string path = "C:\\Users\\someone\\my models\\x.gguf";
    for (const words & args : { words{ path }, words{ "--model", path }, words{ "--model=" + path }, words{ "--where", path },
                                words{ "--where=" + path }, words{ "--profile", path }, words{ "--profile=" + path },
                                words{ "--context", path }, words{ "--context=" + path }, words{ "--port", path },
                                words{ "--chats", path }, words{ "--threads", path }, words{ "--force", path },
                                words{ "--json=" + path }, words{ "--cpu=" + path }, words{ "--mnago=" + path } }) {
        const cli_request r = parse_cli(args);
        CHECK(r.bad);
        CHECK(plain_text(r.message));
        CHECK(!has(r.message, "someone") && !has(r.message, "gguf"));
    }
}

//
// setup -> llama-server: the same options as the measured --force plans
//

static hw_info pc(uint64_t ram, int cores, std::vector<hw_info::gpu> cards = {}, int perf_cores = 0, const std::string & mask = "") {
    hw_info hw;
    hw.ram_bytes      = ram;
    hw.logical_cores  = cores * 2;
    hw.physical_cores = cores;
    hw.smt            = true;
    hw.gpus           = std::move(cards);
    hw.perf_cores     = perf_cores;
    hw.perf_core_mask = mask;
    return hw;
}

static hw_info::gpu card(const std::string & backend, uint64_t free_bytes) {
    hw_info::gpu g;
    g.backend     = backend;
    g.dev_name    = backend + "0";
    g.description = "a card";
    g.vram_total  = 12 * GiB;
    g.vram_free   = free_bytes;
    return g;
}

// the setup that describes the same start as an old plan. the old plans know no word "setup", so the fields
// are written out here by hand: this is the list of what a setup must say to get exactly those options
static aidev_plan::setup setup_of(const launch_plan & p) {
    const bool on_card = p.backend != "CPU";
    const bool cuda    = p.backend == "CUDA";

    aidev_plan::setup s;
    s.model            = model_row_of(p.model)->id;
    s.where            = on_card ? place::hybrid : place::cpu;
    s.profile          = cuda ? "exact" : "balanced";
    s.backend          = p.backend;
    s.threads          = p.threads;
    s.threads_batch    = cuda || !p.cpu_mask_batch.empty() ? p.threads_batch : 0;
    s.cpu_mask_batch   = p.cpu_mask_batch;
    s.prompt_cache_mib = p.prompt_cache_mib;
    s.model_mapped     = p.low_ram;
    s.ram_tier         = p.low_ram;
    if (on_card) {
        s.devices               = { p.device };
        s.every_word_on_card    = true;
        s.guess_experts_on_card = cuda;
        s.card_cache_mib        = p.moe_cache_mib;
        s.cpu_share             = cuda && p.moe_cache_mib < 1500 ? 0.25 : 0;
        s.guesses               = 2;
        s.spec_type             = "draft-mtp,ngram-mod";
        s.poll0                 = cuda;
    } else if (!p.low_ram) {
        s.guesses   = 3;
        s.spec_type = "draft-mtp";
    }
    s.use_helper = s.guesses > 0;
    return s;
}

static void check_same_start(launch_plan p) {
    CHECK(p.model != model_kind::none);
    const aidev_plan::setup       s   = setup_of(p);
    const aidev_plan::model_row & m   = *model_row_of(p.model);
    const std::string             dir = "C:/aidevgen folder";

    p.mtp_override_path = "C:/aidevgen folder/helper.gguf"; // build_args leaves it out in low-memory mode by itself
    // v1.2.5: a planned start always names the precision of the chat memory, which the old plans left to the engine
    words planned = setup_args(s, m, 8081, dir, p.mtp_override_path);
    CHECK(has_pair(planned, "-ctk", "f16") && has_pair(planned, "-ctv", "f16"));
    for (const char * o : { "-ctk", "-ctv" }) {
        const auto at = std::find(planned.begin(), planned.end(), o);
        if (at != planned.end() && at + 1 != planned.end()) {
            planned.erase(at, at + 2);
        }
    }
    CHECK_EQ_STR(line(planned), line(build_args(p, 8081, dir)));
    CHECK(planned == build_args(p, 8081, dir)); // word for word
    auto env = build_env(p);
    if (p.backend != "CUDA") { // a planned start without CUDA also switches the engine's card test off
        env.emplace_back("AIDEV_GPU_CC_CHECK", "0");
    }
    CHECK(setup_env(s) == env);
}

static void test_same_options_as_the_fixed_plans() {
    // the CPU plan, the low-memory plan, Cherry on CUDA, Cherry on Vulkan
    check_same_start(force_plan("cpu-mango", pc(48 * GiB, 12)));
    check_same_start(force_plan("cpu-lowram", pc(16 * GiB, 8)));
    check_same_start(force_plan("cuda-cherry", pc(64 * GiB, 12, { card("CUDA", 11 * GiB) })));
    check_same_start(force_plan("vulkan-cherry", pc(64 * GiB, 12, { card("Vulkan", 11 * GiB) })));
    // the smaller one, a full card (the CPU computes a share), and CPUs with fast and slow cores
    check_same_start(force_plan("cpu-kiwi", pc(30 * GiB, 8)));
    check_same_start(force_plan("cuda-cherry", pc(64 * GiB, 12, { card("CUDA", 4000 * MiB) })));
    check_same_start(force_plan("cpu-mango", pc(48 * GiB, 14, {}, 6, "FFF")));
    check_same_start(force_plan("cuda-cherry", pc(64 * GiB, 14, { card("CUDA", 11 * GiB) }, 6, "FFF")));
    check_same_start(force_plan("vulkan-cherry", pc(64 * GiB, 14, { card("Vulkan", 11 * GiB) }, 6, "FFF")));
}

// v1.2.5: a --force start passes no kind of chat memory, so the engine takes that of its profile. the launcher
// still has to say which one that is ("ready", chat_bits)
static void test_force_chat_bits() {
    const std::pair<launch_plan, int> cases[] = {
        { force_plan("cpu-kiwi", pc(30 * GiB, 8)), 4 },
        { force_plan("cpu-mango", pc(48 * GiB, 12)), 4 },
        { force_plan("cpu-lowram", pc(16 * GiB, 8)), 4 },
        { force_plan("cuda-cherry", pc(64 * GiB, 12, { card("CUDA", 11 * GiB) })), 16 },     // it starts exact
        { force_plan("vulkan-cherry", pc(64 * GiB, 12, { card("Vulkan", 11 * GiB) })), 16 }, // a card that is not NVIDIA
    };
    CHECK(sizeof(cases) / sizeof(cases[0]) == force_names().size());
    for (const auto & c : cases) {
        CHECK(c.first.model != model_kind::none);
        const words args = build_args(c.first, 8080, "C:/x");
        CHECK(!has_token(args, "-ctk") && !has_token(args, "-ctv")); // the start itself is that of v1.2.4
        CHECK(force_chat_bits(c.first) == c.second);
        // the old --exact together with --force: the exact profile, 16 bit
        launch_plan p = c.first;
        p.exact_mode = true;
        CHECK(force_chat_bits(p) == 16);
    }
}

//
// setup -> llama-server: every place, chats, guesses, helper
//

static aidev_plan::setup a_setup(const std::string & id, place where, const std::string & profile, int chats, int guesses) {
    aidev_plan::setup s;
    s.model   = id;
    s.where   = where;
    s.profile = profile;
    s.chats   = chats;
    s.guesses = guesses;
    s.threads = 12;
    if (guesses > 0) {
        s.spec_type  = where == place::cpu ? "draft-mtp" : "draft-mtp,ngram-mod";
        s.use_helper = true;
    }
    s.lazy_lookup      = true;
    s.prompt_cache_mib = 2048;
    if (where != place::cpu) {
        s.backend               = "CUDA";
        s.devices               = { "CUDA0" };
        s.every_word_on_card    = true;
        s.guess_experts_on_card = guesses > 0;
        s.threads               = 1;
        s.threads_batch         = 8;
        s.poll0                 = true;
        s.card_cache_mib        = where == place::hybrid ? 7000 : 0;
        s.experts_on_card       = where == place::gpu;
    }
    return s;
}

static void test_every_place() {
    for (place where : { place::cpu, place::hybrid, place::gpu }) {
        for (int chats : { 1, 4 }) {
            for (int guesses : { 0, 1, 3 }) {
                for (const std::string helper : { "", "C:/x/helper.gguf" }) {
                    const auto & m    = model("durian");
                    const auto   s    = a_setup("durian", where, "exact", chats, guesses);
                    const auto   args = setup_args(s, m, 8080, "C:/x", helper);

                    CHECK_EQ_STR(args[0], join_path("C:/x", server_exe_name()));
                    CHECK(has_pair(args, "-hf", m.hf_repo) && has_pair(args, "--hf-file", m.hf_file));
                    CHECK(has_pair(args, "-c", std::to_string(8192 * chats)) && has_pair(args, "-np", std::to_string(chats)));
                    CHECK(has_pair(args, "--lazy-mode", "on") && has_pair(args, "-lm", "none"));
                    CHECK(has_pair(args, "--cache-ram", "2048") && has_pair(args, "--dld-profile", "exact"));
                    CHECK(has_pair(args, "--port", "8080") && has_pair(args, "--host", "127.0.0.1"));
                    CHECK(has_pair(args, "--cors-origins", "localhost"));
                    CHECK(!has_token(args, "--ctx-checkpoints"));

                    // the place
                    const bool on_card = where != place::cpu;
                    CHECK(has_pair(args, "-dev", on_card ? "CUDA0" : "none") && has_pair(args, "-ngl", on_card ? "99" : "0"));
                    CHECK(has_pair(args, "-fa", "on") == on_card && has_pair(args, "-ub", "1024") == on_card);
                    CHECK(has_pair(args, "--poll", "0") == on_card);
                    CHECK(has_token(args, "-cmoe") == (where == place::hybrid));
                    CHECK(has_pair(args, "--moe-cache-mib", "7000") == (where == place::hybrid));
                    CHECK(has_pair(args, "--moe-cache-cpu-share", "0") == (where == place::hybrid));
                    CHECK(has_token(args, "-tb") == on_card);
                    CHECK(setup_env(s).size() == (on_card ? 0u : 11u));

                    // words guessed ahead
                    const bool guess = guesses > 0;
                    CHECK(has_token(args, "--spec-type") == guess);
                    CHECK(has_pair(args, "--spec-draft-n-max", std::to_string(guesses)) == guess);
                    CHECK(has_pair(args, "--spec-draft-p-min", "0") == guess);
                    CHECK(has_pair(args, "--spec-draft-n-ubatch", "32") == (guess && on_card));
                    CHECK(has_pair(args, "--spec-draft-n-min", "0") == (guess && !on_card));
                    CHECK(has_pair(args, "--spec-draft-vocab", "draft_vocab_65536.txt") == (guess && !on_card));
                    CHECK(has_pair(args, "-ot", "blk\\.40\\.ffn_.*_exps=CUDA0") == (guess && on_card));
                    // the helper: the local copy when there is one, else the engine fetches it; never without guessing
                    CHECK(has_pair(args, "--mtp-override", helper) == (guess && !helper.empty()));
                    CHECK(has_pair(args, "--mtp-override-hf", m.helper_file) == (guess && helper.empty()));
                    if (!guess) {
                        CHECK(!has(line(args), "--spec-") && !has(line(args), "--mtp-"));
                    }
                    for (const char * once : { "-hf", "-dev", "-ngl", "-lm", "-c", "-np", "-t", "--cache-ram", "--dld-profile", "--port" }) {
                        CHECK(count_token(args, once) == 1);
                    }
                }
            }
        }
    }
}

static void test_setup_details() {
    // no helper for a model that has it built in, or when the plan says no
    auto s = a_setup("ternberry", place::cpu, "balanced", 1, 1);
    CHECK(!has(line(setup_args(s, model("ternberry"), 8080, "C:/x", "")), "--mtp-"));
    s = a_setup("kiwi", place::cpu, "balanced", 1, 1);
    s.use_helper = false;
    CHECK(!has(line(setup_args(s, model("kiwi"), 8080, "C:/x", "C:/x/helper.gguf")), "--mtp-"));

    // RAM is short: the file stays on the SSD, one saved state, experts read ahead
    s = a_setup("kiwi", place::cpu, "balanced", 1, 0);
    s.model_mapped = true;
    s.ram_tier     = true;
    auto args = setup_args(s, model("kiwi"), 8080, "C:/x", "");
    CHECK(has_pair(args, "-lm", "mmap") && has_pair(args, "--ctx-checkpoints", "1"));
    auto env = setup_env(s);
    CHECK(env.size() == 13);
    CHECK(std::count(env.begin(), env.end(), std::make_pair(std::string("AIDEV_RAM_TIER"), std::string("auto"))) == 1);
    CHECK(std::count(env.begin(), env.end(), std::make_pair(std::string("AIDEV_EXPERT_PREFETCH"), std::string("1"))) == 1);
    // the same with a card: only the two for reading ahead
    s = a_setup("kiwi", place::hybrid, "exact", 1, 1);
    s.model_mapped = true;
    s.ram_tier     = true;
    CHECK(setup_env(s).size() == 2);
    CHECK(has_pair(setup_args(s, model("kiwi"), 8080, "C:/x", ""), "-lm", "mmap"));

    // a card that has no room for a cache: the experts stay in RAM. without -cmoe the engine would load all of
    // them onto the card
    s = a_setup("mango", place::hybrid, "exact", 1, 0);
    s.card_cache_mib = 0;
    args = setup_args(s, model("mango"), 8080, "C:/x", "");
    CHECK(count_token(args, "-cmoe") == 1 && !has_token(args, "--moe-cache-mib"));
    // everything on the card: neither
    args = setup_args(a_setup("mango", place::gpu, "exact", 1, 0), model("mango"), 8080, "C:/x", "");
    CHECK(!has_token(args, "-cmoe") && !has_token(args, "--moe-cache-mib"));

    // two cards: both are named, the main one gets the guessing layer. the first -ot that matches wins, so that
    // one stands before -cmoe
    s = a_setup("cherry", place::hybrid, "exact", 1, 2);
    s.devices   = { "CUDA1", "CUDA0" };
    s.cpu_share = 0.25;
    args = setup_args(s, model("cherry"), 8080, "C:/x", "");
    CHECK(has_pair(args, "-dev", "CUDA1,CUDA0"));
    CHECK(has_pair(args, "-ot", "blk\\.40\\.ffn_.*_exps=CUDA1"));
    CHECK(has_pair(args, "--moe-cache-cpu-share", "0.25"));
    CHECK(std::find(args.begin(), args.end(), "blk\\.40\\.ffn_.*_exps=CUDA1") < std::find(args.begin(), args.end(), "-cmoe"));
    // the guessing layer's own rule is for CUDA only
    s.backend = "Vulkan";
    s.devices = { "Vulkan0" };
    CHECK(!has(line(setup_args(s, model("cherry"), 8080, "C:/x", "")), "blk"));

    // the profile's name goes to the engine as it is
    for (const auto & p : aidev_plan::profiles()) {
        CHECK(has_pair(setup_args(a_setup("mango", place::cpu, p.name, 1, 0), model("mango"), 8080, "C:/x", ""), "--dld-profile", p.name));
    }
}

// the chat length of the setup: -c is that size for every chat together, and nothing else changes
static void test_chat_length() {
    for (place where : { place::cpu, place::hybrid, place::gpu }) {
        auto       s     = a_setup("durian", where, "exact", 2, 1);
        const auto usual = setup_args(s, model("durian"), 8080, "C:/x", "");
        CHECK(has_pair(usual, "-c", "16384") && has_pair(usual, "-np", "2"));
        s.context   = 65536;
        auto longer = setup_args(s, model("durian"), 8080, "C:/x", "");
        CHECK(has_pair(longer, "-c", "131072") && has_pair(longer, "-np", "2"));
        CHECK(count_token(longer, "-c") == 1 && longer.size() == usual.size());
        const auto at = std::find(longer.begin(), longer.end(), "-c");
        if (at != longer.end() && at + 1 != longer.end()) {
            *(at + 1) = "16384";
        }
        CHECK(longer == usual);
    }
    auto s    = a_setup("kiwi", place::cpu, "balanced", 8, 0);
    s.context = aidev_plan::MAX_CONTEXT;
    CHECK(has_pair(setup_args(s, model("kiwi"), 8080, "C:/x", ""), "-c", "8388608"));
    s.chats   = 1;
    s.context = aidev_plan::MIN_CONTEXT;
    CHECK(has_pair(setup_args(s, model("kiwi"), 8080, "C:/x", ""), "-c", "2048"));
}

// v1.2.5: what the plan says about long chats reaches the engine as it is
static void test_reading_batch_and_threshold() {
    auto s = a_setup("durian", place::hybrid, "balanced", 1, 1);
    CHECK(has_pair(setup_args(s, model("durian"), 8080, "C:/x", ""), "-ub", "1024"));
    for (const int batch : { 512, 256 }) { // the card is short
        s.read_batch = batch;
        const auto args = setup_args(s, model("durian"), 8080, "C:/x", "");
        CHECK(has_pair(args, "-ub", std::to_string(batch)) && count_token(args, "-ub") == 1);
    }
    auto cpu = a_setup("durian", place::cpu, "balanced", 1, 1);
    cpu.read_batch = 512; // only where a card computes
    CHECK(!has_token(setup_args(cpu, model("durian"), 8080, "C:/x", ""), "-ub"));

    // guesses below this sureness are not tried
    CHECK(has_pair(setup_args(cpu, model("durian"), 8080, "C:/x", ""), "--spec-draft-p-min", "0"));
    cpu.draft_p_min = 0.75;
    const auto args = setup_args(cpu, model("durian"), 8080, "C:/x", "");
    CHECK(has_pair(args, "--spec-draft-p-min", "0.75") && count_token(args, "--spec-draft-p-min") == 1);
    cpu.guesses = 0; // nothing to threshold without guessing
    cpu.spec_type.clear();
    CHECK(!has_token(setup_args(cpu, model("durian"), 8080, "C:/x", ""), "--spec-draft-p-min"));
}

static void test_saved_states() {
    auto s = a_setup("kiwi", place::cpu, "balanced", 1, 0);
    CHECK(!has_token(setup_args(s, model("kiwi"), 8080, "C:/x", ""), "--ctx-checkpoints"));
    for (const bool mapped : { false, true }) { // the number of the plan, mapped or not
        s.model_mapped = mapped;
        s.saved_states = 2;
        const auto args = setup_args(s, model("kiwi"), 8080, "C:/x", "");
        CHECK(has_pair(args, "--ctx-checkpoints", "2") && count_token(args, "--ctx-checkpoints") == 1);
    }
    // a mapped model and no number of the plan: the one saved state of v1.2.4 stays
    s.model_mapped = true;
    s.saved_states = 0;
    CHECK(has_pair(setup_args(s, model("kiwi"), 8080, "C:/x", ""), "--ctx-checkpoints", "1"));
}

static void test_chat_memory_precision() {
    const std::pair<int, const char *> types[] = { { 16, "f16" }, { 8, "q8_0" }, { 4, "q4_0" } };
    for (place where : { place::cpu, place::hybrid, place::gpu }) {
        for (const auto & t : types) {
            for (const int guesses : { 0, 2 }) {
                auto s      = a_setup("durian", where, "balanced", 1, guesses);
                s.chat_bits = t.first;
                const auto args = setup_args(s, model("durian"), 8080, "C:/x", "");
                // always named, also 16: what the plan counted is what the engine gets
                CHECK(has_pair(args, "-ctk", t.second) && has_pair(args, "-ctv", t.second));
                CHECK(count_token(args, "-ctk") == 1 && count_token(args, "-ctv") == 1);
                // the narrow kinds are passed with -fa on in every place, as they were measured
                const bool card = where != place::cpu;
                CHECK(has_pair(args, "-fa", "on") == (card || t.first < 16));
                CHECK(count_token(args, "-fa") == (card || t.first < 16 ? 1 : 0));
                CHECK(!has_token(args, "-ctkd") && !has_token(args, "-ctvd")); // the guessing part is not touched
            }
        }
    }
}

static void test_growing_chat_memory() {
    const auto off = std::make_pair(std::string("AIDEV_KV_LAZY"), std::string("0"));
    for (place where : { place::cpu, place::hybrid, place::gpu }) {
        auto       s     = a_setup("kiwi", where, "balanced", 1, 1);
        const auto usual = setup_env(s);
        for (const auto & kv : usual) {
            CHECK(kv.first != "AIDEV_KV_LAZY"); // the engine's own default
        }
        s.grow_chat_memory = false; // the chat may not fit the RAM: all of it is taken at the start
        const auto env = setup_env(s);
        CHECK(env.size() == usual.size() + 1 && std::count(env.begin(), env.end(), off) == 1);
        // set by hand, it stays the person's
        const auto kept = env_to_set(env, [](const std::string & name) { return name == "AIDEV_KV_LAZY"; });
        CHECK(kept.size() == env.size() - 1 && std::count(kept.begin(), kept.end(), off) == 0);
    }
}

// a note at the start where --chat-bits does not do what it does elsewhere
static void test_chat_bits_note() {
    for (const auto & p : aidev_plan::profiles()) {
        for (place where : { place::cpu, place::hybrid }) {
            auto s = a_setup("kiwi", where, p.name, 1, 0);
            CHECK_EQ_STR(chat_bits_note_text(s), ""); // nothing typed, nothing said
            for (const int bits : { 4, 8, 16 }) {
                s.chat_bits       = bits;
                s.chat_bits_typed = true;
                const std::string note = chat_bits_note_text(s);
                CHECK(note.empty() == (p.chat_bits != 16)); // exact keeps 16 bit by itself
                CHECK(note.empty() || (plain_text(note) && !has(note, "\n") && has(note, "--chat-bits " + std::to_string(bits))));
            }
        }
    }
    auto s            = a_setup("kiwi", place::cpu, "exact", 1, 0);
    s.chat_bits_typed = true;
    s.chat_bits       = 4;
    CHECK_EQ_STR(chat_bits_note_text(s),
                 "exact keeps the chat memory at 16 bit by itself: with --chat-bits 4 its replies can be worded differently.");
    s.chat_bits = 16;
    CHECK_EQ_STR(chat_bits_note_text(s), "exact keeps the chat memory at 16 bit by itself, so --chat-bits 16 changes nothing.");

    // a card that is not used through CUDA (not NVIDIA): 4 and 8 bit were not run there, 16 is what it gets
    for (const auto & p : aidev_plan::profiles()) {
        for (place where : { place::hybrid, place::gpu }) {
            auto v            = a_setup("kiwi", where, p.name, 1, 0);
            v.backend         = "Vulkan";
            v.devices         = { "Vulkan0" };
            CHECK_EQ_STR(chat_bits_note_text(v), "");
            v.chat_bits_typed = true;
            v.chat_bits       = 8;
            CHECK_EQ_STR(chat_bits_note_text(v),
                         "This graphics card keeps the chat memory at 16 bit by itself: --chat-bits 8 was not tested on it.");
            v.chat_bits = 16;
            CHECK_EQ_STR(chat_bits_note_text(v),
                         "This graphics card keeps the chat memory at 16 bit by itself, so --chat-bits 16 changes nothing.");
        }
    }
}

// a card older than the build covers must not stop a start on the processor or through Vulkan
static void test_card_test_switch() {
    const auto off = std::make_pair(std::string("AIDEV_GPU_CC_CHECK"), std::string("0"));
    const auto has_off = [&off](const std::vector<std::pair<std::string, std::string>> & env) {
        return std::count(env.begin(), env.end(), off) == 1;
    };
    const auto cpu = a_setup("kiwi", place::cpu, "balanced", 1, 1);
    auto vulkan    = a_setup("kiwi", place::hybrid, "balanced", 1, 1);
    vulkan.backend = "Vulkan";
    vulkan.devices = { "Vulkan0" };
    CHECK(has_off(setup_env(cpu)));
    CHECK(has_off(setup_env(vulkan)));
    for (place where : { place::hybrid, place::gpu }) { // CUDA keeps the test
        for (const auto & kv : setup_env(a_setup("kiwi", where, "exact", 1, 1))) {
            CHECK(kv.first != CARD_TEST_SWITCH);
        }
    }

    // a value the person set by hand wins; the other variables are set as before
    const auto all  = setup_env(cpu);
    const auto kept = env_to_set(all, [](const std::string & name) { return name == "AIDEV_GPU_CC_CHECK"; });
    CHECK(kept.size() == all.size() - 1 && !has_off(kept));
    CHECK(env_to_set(all, [](const std::string &) { return false; }) == all);

    // every variable a setup sets, not only the card test: the RAM tier and the CPU speed switches too
    auto low     = a_setup("kiwi", place::cpu, "balanced", 1, 1);
    low.ram_tier = true;
    const auto set = setup_env(low);
    CHECK(set.size() > 3);
    for (const auto & one : set) {
        const auto rest = env_to_set(set, [&one](const std::string & name) { return name == one.first; });
        CHECK(rest.size() == set.size() - 1);
        CHECK(std::none_of(rest.begin(), rest.end(), [&one](const std::pair<std::string, std::string> & kv) { return kv.first == one.first; }));
    }
    CHECK(env_to_set(set, [](const std::string &) { return true; }).empty());

    // the card test is switched off for starts without CUDA and for starts that leave a refused card alone, never
    // for one that computes on a refused card
    const std::vector<std::string> none;
    const std::vector<std::string> bad = { "CUDA1" };
    CHECK(card_test_may_be_off("CPU", {}, none));
    CHECK(card_test_may_be_off("Vulkan", { "Vulkan0" }, bad));
    CHECK(!card_test_may_be_off("CUDA", { "CUDA0" }, none));
    CHECK(card_test_may_be_off("CUDA", { "CUDA0" }, bad));
    CHECK(!card_test_may_be_off("CUDA", { "CUDA1" }, bad));
    CHECK(!card_test_may_be_off("CUDA", { "CUDA0", "CUDA1" }, bad));
}

static void test_setup_command() {
    CHECK_EQ_STR(setup_command(a_setup("durian", place::hybrid, "balanced", 1, 3)),
                 "aidevgen --model durian --where hybrid --profile balanced");
    CHECK_EQ_STR(setup_command(a_setup("kiwi", place::cpu, "exact", 4, 0)),
                 "aidevgen --model kiwi --where cpu --profile exact --chats 4");
    // the chat length is named only when it is not the usual one
    auto s    = a_setup("kiwi", place::cpu, "balanced", 1, 0);
    s.context = 65536;
    CHECK_EQ_STR(setup_command(s), "aidevgen --model kiwi --where cpu --profile balanced --context 64k");
    s.chats = 2;
    CHECK_EQ_STR(setup_command(s), "aidevgen --model kiwi --where cpu --profile balanced --context 64k --chats 2");
    s.chats   = 1;
    s.context = 10000;
    CHECK_EQ_STR(setup_command(s), "aidevgen --model kiwi --where cpu --profile balanced --context 10000");
    // a typed precision is part of it, the profile's own is not
    s         = a_setup("kiwi", place::cpu, "balanced", 1, 0);
    s.context = 65536;
    s.chats   = 2;
    s.chat_bits = 4;
    CHECK_EQ_STR(setup_command(s), "aidevgen --model kiwi --where cpu --profile balanced --context 64k --chats 2");
    s.chat_bits_typed = true;
    s.chat_bits       = 8;
    CHECK_EQ_STR(setup_command(s), "aidevgen --model kiwi --where cpu --profile balanced --context 64k --chat-bits 8 --chats 2");
    // typed back in, it asks for the same setup
    for (const int bits : { 0, 4, 8, 16 }) {
        auto one            = a_setup("durian", place::hybrid, "high", 1, 0);
        one.chat_bits_typed = bits > 0;
        one.chat_bits       = bits > 0 ? bits : 4;
        words args = split(setup_command(one));
        args.erase(args.begin()); // "aidevgen"
        const cli_request r = parse_cli(args);
        CHECK(!r.bad && r.choice.chat_bits == bits);
    }
    for (const auto & m : aidev_plan::models()) {
        for (place where : { place::cpu, place::gpu, place::hybrid }) {
            for (const auto & p : aidev_plan::profiles()) {
                for (int chats : { 1, 4 }) {
                    for (int context : { 2048, 8192, 10000, 65536, 1048576 }) {
                        auto one    = a_setup(m.id, where, p.name, chats, 0);
                        one.context = context;
                        const std::string cmd = setup_command(one);
                        words  args;
                        size_t from = cmd.find(' ') + 1;
                        while (from != 0 && from < cmd.size()) {
                            const size_t to = cmd.find(' ', from);
                            args.push_back(cmd.substr(from, to - from));
                            from = to == std::string::npos ? 0 : to + 1;
                        }
                        const cli_request r = parse_cli(args);
                        CHECK(!r.bad && r.choice.model == m.id && r.choice.where == where && r.choice.profile == p.name &&
                              std::max(1, r.choice.chats) == chats &&
                              (r.choice.context > 0 ? r.choice.context : aidev_plan::DEFAULT_CONTEXT) == context);
                    }
                }
            }
        }
    }
}

//
// v1.2.6: the engine options of a setup with the new fields, the folder for finished chats
//

static std::string env_text(const std::vector<std::pair<std::string, std::string>> & env) {
    std::string s;
    for (const auto & kv : env) {
        s += (s.empty() ? "" : " ") + kv.first + "=" + kv.second;
    }
    return s;
}

static void test_places_and_chat_memory() {
    for (place where : { place::cpu, place::hybrid, place::gpu }) {
        // the recorded line of v1.2.5 for a processor start; every new field at its default changes nothing
        const auto s     = a_setup("kiwi", where, "balanced", 1, 1);
        const auto usual = setup_args(s, model("kiwi"), 8080, "C:/x", "");
        const auto env   = setup_env(s);
        CHECK(chats_started(s) == 1 && chat_tokens_kept(s) == 8192 && chat_tokens_limit(s) == 8192);
        CHECK(!has(env_text(env), "CHAT") && !has(env_text(env), "GIVE_BACK") && !has(env_text(env), "AIDEV_ASK") &&
              !has(env_text(env), "UNREAD"));

        // only -c and -np change, whatever the plan says
        const auto with = [&](int memory, int length, int places, int chats) {
            auto n        = s;
            n.chat_memory = memory;
            n.chat_length = length;
            n.places      = places;
            n.chats       = chats;
            return n;
        };
        const struct { int memory, length, places, chats; const char * c; const char * np; } rows[] = {
            { 0, 0, 0, 1, "8192", "1" },                    // as v1.2.5
            { 0, 0, 0, 3, "24576", "3" },
            { 0, 0, 1, 1, "8192", "1" },                    // --chats auto, one place (A2)
            { 0, 0, 2, 1, "16384", "2" },                   // --chats auto, two places (A1)
            { 0, 0, 2, 2, "16384", "2" },
            { 131072, 1048576, 0, 1, "131072", "1" },       // a chat longer than its memory
            { 131072, 1048576, 2, 1, "262144", "2" },
            { 131072, 1048576, 0, 2, "262144", "2" },
            { 8192, 8192, 1, 1, "8192", "1" },              // everything fits: nothing is ever forgotten
        };
        for (const auto & r : rows) {
            const auto n    = with(r.memory, r.length, r.places, r.chats);
            auto       args = setup_args(n, model("kiwi"), 8080, "C:/x", "");
            CHECK(has_pair(args, "-c", r.c) && has_pair(args, "-np", r.np));
            CHECK(count_token(args, "-c") == 1 && count_token(args, "-np") == 1);
            for (const auto & kv : { std::make_pair("-c", "8192"), std::make_pair("-np", "1") }) {
                const auto at = std::find(args.begin(), args.end(), kv.first);
                if (at != args.end() && at + 1 != args.end()) {
                    *(at + 1) = kv.second;
                }
            }
            CHECK_EQ_STR(line(args), line(usual));
            auto want = env;
            if (r.length > 0) {
                want.emplace_back("AIDEV_CHAT_LENGTH", std::to_string(r.length));
            }
            CHECK_EQ_STR(env_text(setup_env(n)), env_text(want));
            CHECK(chat_tokens_limit(n) == (r.length > 0 ? r.length : 8192));
        }
    }
    // the command names the places that were started
    auto two   = a_setup("kiwi", place::cpu, "balanced", 1, 0);
    two.places = 2;
    CHECK_EQ_STR(setup_command(two), "aidevgen --model kiwi --where cpu --profile balanced --chats 2");
    two.places = 1;
    CHECK_EQ_STR(setup_command(two), "aidevgen --model kiwi --where cpu --profile balanced");
}

static void test_chat_store_env() {
    auto       s     = a_setup("kiwi", place::cpu, "balanced", 1, 1);
    const auto usual = setup_env(s);
    const auto args  = setup_args(s, model("kiwi"), 8080, "C:/x", "");
    set_chat_store(s, "C:\\models\\chats", 137932);
    auto want = usual;
    want.emplace_back("AIDEV_CHAT_STORE_DIR", "C:\\models\\chats");
    want.emplace_back("AIDEV_CHAT_STORE_MAX_MB", "137932");
    CHECK_EQ_STR(env_text(setup_env(s)), env_text(want));
    CHECK(setup_args(s, model("kiwi"), 8080, "C:/x", "") == args); // no option, so an older engine is not disturbed
    // no room at all: still a number above 0
    set_chat_store(s, "C:\\models\\chats", 0);
    CHECK(has(env_text(setup_env(s)), "AIDEV_CHAT_STORE_MAX_MB=1") && s.chat_store_small);
    // no store: nothing is passed and nothing is left over
    set_chat_store(s, "", 500);
    CHECK(s.chat_store_dir.empty() && s.chat_store_limit_mb == 0 && !s.chat_store_small);
    CHECK(setup_env(s) == usual);

    s.give_back = false;
    want = usual;
    want.emplace_back("AIDEV_KV_GIVE_BACK", "0");
    CHECK(setup_env(s) == want);
}

// the table at the top of launcher-options.cpp: a part that is off is off in every engine
static void test_parts_off() {
    auto s = a_setup("kiwi", place::cpu, "balanced", 1, 1);
    set_chat_store(s, "C:/chats", 1000);
    const auto env = setup_env(s);
    CHECK(with_parts_off(env, v126_parts()) == env); // everything on: nothing is added
    const std::vector<std::pair<std::string, std::string>> none;
    CHECK(with_parts_off(none, v126_parts()).empty());

    v126_parts on;
    on.store = false;
    CHECK(!has(env_text(with_parts_off(env, on)), "AIDEV_CHAT_STORE") && with_parts_off(env, on).size() == env.size() - 2);
    CHECK_EQ_STR(chat_store_folder(aidev_plan::user_choice(), "C:/hub", model("kiwi"), on), "");
    on           = v126_parts();
    on.give_back = false;
    CHECK_EQ_STR(env_text(with_parts_off(none, on)), "AIDEV_KV_GIVE_BACK=0");
    s.give_back = false; // said once, not twice
    CHECK(with_parts_off(setup_env(s), on) == setup_env(s));
    on     = v126_parts();
    on.ask = false;
    CHECK_EQ_STR(env_text(with_parts_off(none, on)), "AIDEV_ASK=0");
    on        = v126_parts();
    on.unread = false;
    CHECK_EQ_STR(env_text(with_parts_off(none, on)), "AIDEV_UNREAD_GRACE=0");
}

static void test_chat_store_folder() {
    const v126_parts        on;
    aidev_plan::user_choice c;
    // beside the model's files in the download folder, and nowhere else
    CHECK_EQ_STR(chat_store_folder(c, "C:/hub", model("kiwi"), on), "C:/hub/models--aidevgen--Kiwi-Qwen4-35B-A3B-1bit-GGUF/chats");
    for (const auto & m : aidev_plan::models()) {
        CHECK_EQ_STR(chat_store_folder(c, "/hub", m, on), join_path(join_path("/hub", hf_repo_folder(m.hf_repo)), "chats"));
    }
    CHECK_EQ_STR(chat_store_folder(c, "", model("kiwi"), on), ""); // no download folder is known: no store
    c.chat_store = "off";
    CHECK_EQ_STR(chat_store_folder(c, "C:/hub", model("kiwi"), on), "");
    c.chat_store = "E:/my chats";
    CHECK_EQ_STR(chat_store_folder(c, "C:/hub", model("kiwi"), on), "E:/my chats");
    CHECK_EQ_STR(chat_store_folder(c, "", model("mango"), on), "E:/my chats");
}

// the two variables of the store set by hand: what aidevgen shows, what "ready" says and what the engine gets agree
static void test_chat_store_by_hand() {
    const v126_parts        on;
    aidev_plan::user_choice typed;
    typed.chat_store         = "E:/typed";
    typed.chat_store_size_mb = 500;
    // nothing by hand: the options stay
    auto c = chat_store_by_hand(typed, false, "", "");
    CHECK(c.chat_store == "E:/typed" && c.chat_store_size_mb == 500);
    c = chat_store_by_hand(aidev_plan::user_choice(), false, "", "");
    CHECK(c.chat_store.empty() && c.chat_store_size_mb == 0);
    // by hand: it wins, and each one alone
    c = chat_store_by_hand(typed, true, "my chats", "2048");
    CHECK(c.chat_store == "my chats" && c.chat_store_size_mb == 2048);
    c = chat_store_by_hand(typed, false, "", "2048");
    CHECK(c.chat_store == "E:/typed" && c.chat_store_size_mb == 2048);
    c = chat_store_by_hand(typed, true, "my chats", "");
    CHECK(c.chat_store == "my chats" && c.chat_store_size_mb == 500);
    // there, but empty, or off: no store
    for (const char * none : { "", "off", "OFF" }) {
        c = chat_store_by_hand(typed, true, none, "");
        CHECK_EQ_STR(chat_store_folder(c, "C:/hub", model("kiwi"), on), "");
    }
    // a limit that is not above 0 is none: the engine would take 0 as "no limit"
    for (const char * none : { "0", "-5", "many", " " }) {
        CHECK(chat_store_by_hand(typed, false, "", none).chat_store_size_mb == 500);
        CHECK(chat_store_by_hand(aidev_plan::user_choice(), false, "", none).chat_store_size_mb == 0);
    }
    const long long most = chat_store_by_hand(typed, false, "", "99999999999999999999999").chat_store_size_mb;
    CHECK(most > 0 && (uint64_t) most < UINT64_MAX / aidev_plan::MiB); // no overflow in bytes

    // the engine gets the folder and the limit of the setup, whatever is set by hand
    const auto by_hand = [](const std::string &) { return true; };
    const auto nothing = [](const std::string &) { return false; };
    auto       s       = a_setup("kiwi", place::cpu, "balanced", 1, 1);
    const auto usual   = setup_env(s);
    set_chat_store(s, "C:/full/my chats", 2048);
    const auto env = setup_env(s);
    CHECK(with_store_cleared(env, by_hand) == env && with_store_cleared(env, nothing) == env);
    CHECK_EQ_STR(env_text(env_to_set(with_store_cleared(env, by_hand), by_hand)),
                 "AIDEV_CHAT_STORE_DIR=C:/full/my chats AIDEV_CHAT_STORE_MAX_MB=2048");
    CHECK(env_to_set(env, nothing) == env);
    // a start without a store: a value set by hand does not reach the engine, and without one nothing is passed
    CHECK(with_store_cleared(usual, nothing) == usual);
    const auto cleared = env_to_set(with_store_cleared(usual, by_hand), by_hand);
    CHECK(cleared.size() == 2 && cleared[0].first == CHAT_STORE_DIR_SWITCH && cleared[0].second.empty() &&
          cleared[1].first == CHAT_STORE_MAX_SWITCH && cleared[1].second.empty());
    // also when the store ships switched off
    v126_parts off;
    off.store = false;
    CHECK(env_to_set(with_store_cleared(with_parts_off(env, off), by_hand), by_hand) == cleared);

    CHECK(is_chat_store_switch("AIDEV_CHAT_STORE_DIR") && is_chat_store_switch("AIDEV_CHAT_STORE_MAX_MB"));
    CHECK(!is_chat_store_switch("AIDEV_CHAT_LENGTH") && !is_chat_store_switch(""));
}

// only what the engine writes counts as stored: --chat-store may name a folder with other files in it
static void test_stored_chat_names() {
    CHECK(is_stored_chat("0123456789abcdef.chat") && is_stored_chat("0123456789abcdef.draft"));
    for (const char * other : { "", ".chat", ".draft", "film.mp4", "0123456789abcdef.chat.tmp", "chat", "a.chats", "a.chat " }) {
        CHECK(!is_stored_chat(other));
    }
}

// SPEC of v1.2.6, test D3
static void test_chat_store_limit() {
    const auto gib = [](uint64_t size, uint64_t free_gib, uint64_t stored = 0) {
        return (double) chat_store_limit(size * GiB, free_gib * GiB, stored * GiB) / 1024.0;
    };
    const auto near_to = [](double a, double b) { return a > b - 0.05 && a < b + 0.05; };
    CHECK(near_to(gib(953, 230), 134.7));
    CHECK(near_to(gib(256, 60), 34.4));
    CHECK(near_to(gib(128, 20), 4.0));
    CHECK(chat_store_limit(128 * GiB, 16 * GiB, 0) == 0); // only the reserve is left
    CHECK(chat_store_limit(953 * GiB, 10 * GiB, 0) == 0);
    CHECK(chat_store_limit(0, 0, 0) == 0);
    // what the store holds already does not make its limit smaller at the next start
    CHECK(near_to(gib(953, 230 - 100, 100), 134.7));

    // the size of one chat with its two saved states (measured at 4 bit: 0.24 GB at 2,048 tokens, 0.54 GB at 32,768;
    // calculated: 0.87 GB at 65,536; 16 bit from one older file: 2.07 GB at 65,536)
    const auto gb = [](int tokens, int bits) { return (double) chat_file_bytes(tokens, bits) / 1e9; };
    CHECK(near_to(gb(2048, 4), 0.24) && near_to(gb(32768, 4), 0.54));
    CHECK(near_to(gb(65536, 4), 0.87) && near_to(gb(65536, 16), 2.07));
    CHECK(gb(65536, 8) > gb(65536, 4) && gb(65536, 8) < gb(65536, 16));
    CHECK(chat_file_bytes(1048576, 16) > 29ull * 1000 * 1000 * 1000); // no overflow

    // too small for one full chat of the setup
    auto s      = a_setup("kiwi", place::cpu, "balanced", 1, 0);
    s.chat_bits = 4;
    s.context   = 65536;
    set_chat_store(s, "C:/chats", 826); // the file: 865,943,960 bytes, 825.8 MiB
    CHECK(!s.chat_store_small);
    set_chat_store(s, "C:/chats", 825);
    CHECK(s.chat_store_small);
    s.context = 1048576; // a chat that goes on past its memory: the file holds what the memory holds
    set_chat_store(s, "C:/chats", 1000);
    CHECK(s.chat_store_small);
    s.chat_memory = 65536;
    s.chat_length = 1048576;
    set_chat_store(s, "C:/chats", 1000);
    CHECK(!s.chat_store_small);
}

//
// v1.2.6: the defaults that our speed and quality tests decide (V126_* in aidev-plan.h). off, the command and the
// switches are those of the version as first built (all the checks above); on, exactly these are added
//

// `with` is `without` with these words put in at one place
static bool only_adds(const words & with, const words & without, const words & added) {
    if (with.size() != without.size() + added.size()) {
        return false;
    }
    const auto at = std::search(with.begin(), with.end(), added.begin(), added.end());
    if (at == with.end()) {
        return false;
    }
    words rest(with.begin(), at);
    rest.insert(rest.end(), at + (std::ptrdiff_t) added.size(), with.end());
    return rest == without;
}

static void test_later_draft_chat_memory() {
    using aidev_plan::later_defaults;
    const std::pair<place, bool later_defaults::*> each[] = {
        { place::cpu, &later_defaults::draft_kv_4bit_cpu },
        { place::gpu, &later_defaults::draft_kv_4bit_card },
        { place::hybrid, &later_defaults::draft_kv_4bit_hybrid },
    };
    for (const auto & on : each) {
        for (place where : { place::cpu, place::gpu, place::hybrid }) {
            for (const auto & p : aidev_plan::profiles()) {
                for (const int bits : { 4, 8, 16 }) {
                    for (const int guesses : { 0, 3 }) {
                        auto s      = a_setup("durian", where, p.name, 1, guesses);
                        s.chat_bits = bits;
                        all_later_defaults_off();
                        const words without = setup_args(s, model("durian"), 8080, "C:/x", "");
                        const auto  env     = setup_env(s);
                        CHECK(!has_token(without, "-ctkd") && !has_token(without, "-ctvd"));
                        aidev_plan::defaults_in_use().*on.second = true;
                        const words with = setup_args(s, model("durian"), 8080, "C:/x", "");
                        // its own place, something to guess with, and a 4 bit chat memory: else nothing changes
                        if (where == on.first && guesses > 0 && bits == 4) {
                            CHECK(only_adds(with, without, { "-ctkd", "q4_0", "-ctvd", "q4_0" }));
                        } else {
                            CHECK(with == without);
                        }
                        CHECK(setup_env(s) == env);
                    }
                }
            }
        }
    }
    all_later_defaults_off();
}

static void test_later_fast_blocks() {
    for (place where : { place::cpu, place::gpu, place::hybrid }) {
        for (const auto & p : aidev_plan::profiles()) {
            const auto s = a_setup("kiwi", where, p.name, 1, 3);
            all_later_defaults_off();
            const words without = setup_args(s, model("kiwi"), 8080, "C:/x", "");
            CHECK(!has_token(without, "--override-kv"));
            aidev_plan::defaults_in_use().fast_blocks_256 = true;
            const words with  = setup_args(s, model("kiwi"), 8080, "C:/x", "");
            const bool  fewer = where == place::cpu &&
                                (p.name == "fast" || p.name == "faster" || p.name == "turbo" || p.name == "turbo_plus");
            if (fewer) {
                CHECK(only_adds(with, without, { "--override-kv", "qwen4exp.attention.indexer.top_k=int:1024" }));
            } else {
                CHECK(with == without);
            }
        }
    }
    all_later_defaults_off();
}

static void test_later_ssd_repairs() {
    typedef std::vector<std::pair<std::string, std::string>> vars;
    const vars repairs = { { "AIDEV_RAM_TIER_IDS", "1" }, { "AIDEV_EXPERT_PREFETCH_REUSE", "1" }, { "AIDEV_EXPERT_PREFETCH_LIST", "1" } };
    for (place where : { place::cpu, place::hybrid }) {
        for (const bool short_of_ram : { false, true }) {
            auto s         = a_setup("kiwi", where, "balanced", 1, 1);
            s.model_mapped = short_of_ram;
            s.ram_tier     = short_of_ram;
            all_later_defaults_off();
            const vars  without = setup_env(s);
            const words args    = setup_args(s, model("kiwi"), 8080, "C:/x", "");
            for (const auto & one : repairs) {
                CHECK(std::none_of(without.begin(), without.end(), [&](const std::pair<std::string, std::string> & kv) { return kv.first == one.first; }));
            }
            aidev_plan::defaults_in_use().ssd_repairs = true;
            const vars with = setup_env(s);
            CHECK(setup_args(s, model("kiwi"), 8080, "C:/x", "") == args);
            if (!short_of_ram) {
                CHECK(with == without);
                continue;
            }
            vars expected = without;
            const auto at = std::find(expected.begin(), expected.end(), std::make_pair(std::string("AIDEV_EXPERT_PREFETCH"), std::string("1")));
            CHECK(at != expected.end());
            if (at != expected.end()) {
                expected.insert(at + 1, repairs.begin(), repairs.end());
            }
            CHECK(with == expected);
            // set by hand, it stays the person's
            for (const auto & one : repairs) {
                const vars kept = env_to_set(with, [&](const std::string & name) { return name == one.first; });
                CHECK(kept.size() == with.size() - 1 && std::count(kept.begin(), kept.end(), one) == 0);
            }
        }
    }
    all_later_defaults_off();
}

// a card that is not NVIDIA: with the switch on, what is said about it is what is said about an NVIDIA card. and the
// command a person can type never changes with any of the switches
static void test_later_other_card() {
    for (const auto & p : aidev_plan::profiles()) {
        for (place where : { place::hybrid, place::gpu }) {
            auto nvidia            = a_setup("kiwi", where, p.name, 1, 1);
            nvidia.chat_bits_typed = true;
            for (const int bits : { 4, 8, 16 }) {
                nvidia.chat_bits = bits;
                auto other       = nvidia;
                other.backend    = "Vulkan";
                other.devices    = { "Vulkan0" };
                all_later_defaults_off();
                CHECK(chat_bits_note_text(other) != chat_bits_note_text(nvidia));
                const words  without = setup_args(other, model("kiwi"), 8080, "C:/x", "");
                const std::string command = setup_command(other);
                aidev_plan::defaults_in_use().vulkan_4bit = true;
                CHECK_EQ_STR(chat_bits_note_text(other), chat_bits_note_text(nvidia));
                CHECK_EQ_STR(chat_memory_stop_text(12, true, other, false), chat_memory_stop_text(12, true, nvidia, false));
                CHECK(setup_args(other, model("kiwi"), 8080, "C:/x", "") == without); // the plan decides the number
                CHECK_EQ_STR(setup_command(other), command);
            }
        }
    }
    auto s    = a_setup("kiwi", place::hybrid, "balanced", 1, 1);
    s.backend = "Vulkan";
    all_later_defaults_off();
    CHECK(!has(chat_memory_stop_text(12, true, s, false), "--chat-bits"));
    aidev_plan::defaults_in_use().vulkan_4bit = true;
    CHECK(has(chat_memory_stop_text(12, true, s, false), "--chat-bits 4"));
    all_later_defaults_off();
}

//
// v1.2.7: the engine options of the other card libraries
//

// a setup as the plan makes it for such a card: everything on it, 16 bit chat memory
static aidev_plan::setup library_setup(const char * library, const char * device, bool shared) {
    auto s = a_setup("kiwi", place::gpu, "balanced", 1, 1);
    s.backend       = library;
    s.devices       = { device };
    s.untested_card = true;
    s.shared_card   = shared;
    s.no_host       = shared;
    return s;
}

static void test_library_options() {
#ifdef _WIN32
    const std::string prio = " --prio 1";
#else
    const std::string prio;
#endif
    const auto & m = model("kiwi");
    // the whole list, word for word. host = what stands where "--no-host" goes
    const auto expected = [&](const std::string & device, const std::string & host) {
        return join_path("C:/x", server_exe_name()) + " -hf " + m.hf_repo + " --hf-file " + m.hf_file + " -dev " + device +
               " -ngl 99 -ot per_layer_token_embd.weight=CPU -lm none --lazy-mode on -nr -c 8192 -np 1 -ctk f16 -ctv f16"
               " --jinja -t 1" + prio + " -tb 8 -fa on -ub 1024" + host +
               " --spec-type draft-mtp,ngram-mod --spec-draft-n-max 1 --spec-draft-p-min 0 --spec-draft-n-ubatch 32";
    };
    const struct {
        const char * library;
        const char * device;
        bool         shared;
    } cards[] = {
        { "Metal", "MTL0", true },
        { "OpenCL", "GPUOpenCL", true },
        { "ROCm", "ROCm0", false },
        { "SYCL", "SYCL0", false },
        { "SYCL", "SYCL1", true },
        { "OpenVINO", "OPENVINO1", true },
        { "Vulkan", "Vulkan1", true }, // built-in graphics
    };
    std::string rest; // what follows the guessing options is the same for all of them, and the same as with Vulkan
    {
        auto vulkan    = a_setup("kiwi", place::gpu, "balanced", 1, 1);
        vulkan.backend = "Vulkan";
        vulkan.devices = { "Vulkan0" };
        const std::string all = line(setup_args(vulkan, m, 8080, "C:/x", "")), want = expected("Vulkan0", "");
        CHECK(all.rfind(want, 0) == 0);
        rest = all.substr(std::min(all.size(), want.size()));
        CHECK(has(rest, "--cache-ram 2048") && has(rest, "--dld-profile balanced") && has(rest, "--port 8080"));
        CHECK(!has(rest, "blk") && !has(rest, "-cmoe") && !has(rest, "--no-host") && !has(rest, "-dev"));
    }
    for (const auto & c : cards) {
        const auto s = library_setup(c.library, c.device, c.shared);
        const auto args = setup_args(s, m, 8080, "C:/x", "");
        CHECK_EQ_STR(line(args), expected(c.device, c.shared ? " --no-host" : "") + rest);
        CHECK(count_token(args, "--no-host") == (c.shared ? 1 : 0) && count_token(args, "-dev") == 1);
        // the engine's own test is about NVIDIA cards only
        CHECK_EQ_STR(env_text(setup_env(s)), std::string(CARD_TEST_SWITCH) + "=0");
        CHECK(card_test_may_be_off(s.backend, s.devices, {}));

        // a separate card with too little room for the experts: they stay in RAM, as with Vulkan
        if (!c.shared) {
            auto h = a_setup("kiwi", place::hybrid, "balanced", 1, 1);
            h.backend       = c.library;
            h.devices       = { c.device };
            h.untested_card = true;
            auto v    = h;
            v.backend = "Vulkan"; // the name of the device alone differs
            CHECK_EQ_STR(line(setup_args(h, m, 8080, "C:/x", "")), line(setup_args(v, m, 8080, "C:/x", "")));
            CHECK(has_token(setup_args(h, m, 8080, "C:/x", ""), "-cmoe") && !has(line(setup_args(h, m, 8080, "C:/x", "")), "blk"));
        }
    }

    // a setup that v1.2.6 could make has neither the option nor another variable
    for (place where : { place::cpu, place::hybrid, place::gpu }) {
        for (const char * backend : { "CUDA", "Vulkan" }) {
            auto s = a_setup("kiwi", where, "balanced", 1, 1);
            if (where != place::cpu) {
                s.backend = backend;
            }
            CHECK(!has_token(setup_args(s, m, 8080, "C:/x", ""), "--no-host"));
            CHECK(!has(env_text(setup_env(s)), "OPENVINO"));
        }
    }
}

static void test_library_env() {
    // what the plan says goes to the engine as it is, after everything else
    auto s = library_setup("OpenVINO", "OPENVINO1", true);
    s.engine_env = { { "GGML_OPENVINO_DEVICE", "GPU.1" } };
    const std::string test_off = std::string(CARD_TEST_SWITCH) + "=0";
    CHECK_EQ_STR(env_text(setup_env(s)), test_off + " GGML_OPENVINO_DEVICE=GPU.1");
    s.chat_length = 65536;
    CHECK_EQ_STR(env_text(setup_env(s)), test_off + " AIDEV_CHAT_LENGTH=65536 GGML_OPENVINO_DEVICE=GPU.1");
    const auto args = setup_args(s, model("kiwi"), 8080, "C:/x", "");
    CHECK(!has(line(args), "GGML_OPENVINO_DEVICE") && has_pair(args, "-dev", "OPENVINO1"));

    // a value set by hand wins, as ever. but not the one that selects the OpenVINO card: "-dev" would name another card
    // than that one, and the engine stops then
    const auto by_hand = [](const std::string &) { return true; };
    CHECK_EQ_STR(env_text(env_to_set(setup_env(s), by_hand)), "GGML_OPENVINO_DEVICE=GPU.1");
    CHECK(set_by_aidevgen_only("GGML_OPENVINO_DEVICE") && set_by_aidevgen_only("AIDEV_CHAT_STORE_DIR") &&
          set_by_aidevgen_only("AIDEV_CHAT_STORE_MAX_MB"));
    CHECK(!set_by_aidevgen_only(CARD_TEST_SWITCH) && !set_by_aidevgen_only("AIDEV_KV_LAZY") && !set_by_aidevgen_only(""));
    // a start that does not use such a card leaves the variable alone
    CHECK(env_text(env_to_set(setup_env(a_setup("kiwi", place::cpu, "balanced", 1, 1)), by_hand)).empty());
}

// chat memory on the other libraries: 16 bit unless the person typed another number, said in the words of a Vulkan card
static void test_library_chat_bits() {
    for (const char * library : { "Metal", "ROCm", "SYCL", "OpenCL", "OpenVINO" }) {
        for (const auto & p : aidev_plan::profiles()) {
            auto other  = library_setup(library, "X0", true);
            other.profile         = p.name;
            other.chat_bits_typed = true;
            auto vulkan    = other;
            vulkan.backend = "Vulkan";
            for (const int bits : { 4, 8, 16 }) {
                other.chat_bits = vulkan.chat_bits = bits;
                CHECK_EQ_STR(chat_bits_note_text(other), chat_bits_note_text(vulkan));
                CHECK_EQ_STR(chat_memory_stop_text(12, true, other, false), chat_memory_stop_text(12, true, vulkan, false));
                const auto args = setup_args(other, model("kiwi"), 8080, "C:/x", "");
                CHECK(has_pair(args, "-ctk", bits == 4 ? "q4_0" : bits == 8 ? "q8_0" : "f16"));
            }
        }
        // the switch for Vulkan cards is about Vulkan cards
        auto s = library_setup(library, "X0", true);
        aidev_plan::defaults_in_use().vulkan_4bit = true;
        CHECK(!has(chat_memory_stop_text(12, true, s, false), "--chat-bits"));
        all_later_defaults_off();
    }
}

//
// v1.2.7: --library
//

static const char * const LIBRARY_NEEDS = "--library needs cuda, vulkan, rocm, sycl, metal, opencl or openvino.";

static void test_library() {
    const std::pair<const char *, const char *> values[] = {
        { "cuda", "CUDA" }, { "vulkan", "Vulkan" }, { "rocm", "ROCm" }, { "sycl", "SYCL" }, { "metal", "Metal" },
        { "opencl", "OpenCL" }, { "openvino", "OpenVINO" },
        // capitals are taken
        { "CUDA", "CUDA" }, { "Vulkan", "Vulkan" }, { "ROCm", "ROCm" }, { "METAL", "Metal" }, { "OpenCL", "OpenCL" },
        { "OpenVINO", "OpenVINO" }, { "Sycl", "SYCL" },
    };
    for (const auto & v : values) {
        const cli_request spaced = parse_cli({ "--library", v.first });
        const cli_request joined = parse_cli({ std::string("--library=") + v.first });
        CHECK(!spaced.bad && !joined.bad);
        CHECK_EQ_STR(spaced.choice.library, v.second);
        CHECK_EQ_STR(joined.choice.library, v.second);
    }
    CHECK(parse_cli({}).choice.library.empty());
    CHECK(parse_cli({ "--model", "kiwi" }).choice.library.empty());

    // a wrong value: the sentence of --where with the names, exit code 2 (launcher-main.cpp: every bad line)
    for (const char * wrong : { "", "banana", "cud", "gpu", "cpu", "nvidia", "metal ", "open cl", "directx" }) {
        check_says({ "--library", wrong }, LIBRARY_NEEDS);
        check_says({ std::string("--library=") + wrong }, LIBRARY_NEEDS);
    }
    CHECK((int) launcher_exit::bad_option == 2);
    // every name of the plan's list is in that sentence and is taken; no other list is kept here
    for (const auto & name : aidev_plan::libraries()) {
        const std::string word = aidev_plan::library_option(name);
        CHECK(!word.empty() && has(LIBRARY_NEEDS, word));
        CHECK(parse_cli({ "--library", word }).choice.library == name);
    }

    check_says({ "--library" }, "--library needs a value after it. Run aidevgen --help to see all options.");
    check_says({ "--library", "--json" }, "--library needs a value after it. Run aidevgen --help to see all options.");
    CHECK(parse_cli({ "--library", "--help" }).help);
    check_says({ "--library", "rocm", "--library", "metal" },
               "Choose one card library: --library rocm or --library metal, not both.");
    CHECK(!parse_cli({ "--library", "rocm", "--library=ROCM" }).bad);
    check_says({ "--force", "cpu-kiwi", "--library", "rocm" },
               "--force starts one fixed setup, so it can't be used together with --library. Leave --force out to choose it "
               "yourself.");
    // it goes with every other choice
    const cli_request all = parse_cli({ "--model", "mango", "--where", "gpu", "--library", "metal", "--profile", "balanced",
                                        "--context", "16k", "--dothemath", "--details" });
    CHECK(!all.bad && all.choice.library == "Metal" && all.choice.where == place::gpu);
    CHECK(!parse_cli({ "--library", "vulkan", "--benchmark" }).bad);
    CHECK(!parse_cli({ "--library", "vulkan", "--json" }).bad);

    CHECK_EQ_STR(closest_option("--libary"), "--library");
    CHECK_EQ_STR(closest_option("--librarie"), "--library");
    CHECK_EQ_STR(parse_cli({ "--help", "library" }).help_topic, "library");
    CHECK(parse_cli({ "--help", "library" }).help);

    // the command of a setup: only a card type that aidevgen does not pick by itself needs the library named
    aidev_plan::setup s;
    s.model   = "mango";
    s.where   = place::gpu;
    s.profile = "balanced";
    for (const char * backend : { "CPU", "CUDA", "Vulkan", "ROCm" }) {
        s.backend = backend;
        CHECK_EQ_STR(setup_command(s), "aidevgen --model mango --where gpu --profile balanced");
    }
    s.untested_card = true;
    for (const auto & name : aidev_plan::libraries()) {
        s.backend = name;
        CHECK_EQ_STR(setup_command(s), "aidevgen --model mango --where gpu --profile balanced --library " +
                                           aidev_plan::library_option(name));
    }
    s.backend = "Metal";
    s.context = 16384;
    s.chats   = 2;
    CHECK_EQ_STR(setup_command(s), "aidevgen --model mango --where gpu --profile balanced --context 16k --chats 2 --library metal");
    // what that command says is read back
    const cli_request back = parse_cli({ "--model", "mango", "--where", "gpu", "--profile", "balanced", "--library", "metal" });
    CHECK(!back.bad && back.choice.library == "Metal");
}

int main() {
    all_later_defaults_off();
    test_every_row_is_accepted();
    test_rows_in_order();
    test_new_options();
    test_old_options();
    test_help_topics();
    test_context();
    test_chat_bits();
    test_context_auto();
    test_v124_commands();
    test_v124_context_values();
    test_new_name_keeps_old_answers();
    test_chats_auto();
    test_chat_store_options();
    test_self_measure();
    test_v126_names_keep_old_answers();
    test_port();
    test_errors();
    test_removed_forms();
    test_mistyped();
    test_same_options_as_the_fixed_plans();
    test_force_chat_bits();
    test_every_place();
    test_setup_details();
    test_chat_length();
    test_reading_batch_and_threshold();
    test_saved_states();
    test_chat_memory_precision();
    test_growing_chat_memory();
    test_chat_bits_note();
    test_card_test_switch();
    test_setup_command();
    test_places_and_chat_memory();
    test_chat_store_env();
    test_parts_off();
    test_chat_store_folder();
    test_chat_store_by_hand();
    test_stored_chat_names();
    test_chat_store_limit();
    test_later_draft_chat_memory();
    test_later_fast_blocks();
    test_later_ssd_repairs();
    test_later_other_card();
    test_library_options();
    test_library_env();
    test_library_chat_bits();
    test_library();
    return test_summary("test-aidevgen-launcher-options");
}
