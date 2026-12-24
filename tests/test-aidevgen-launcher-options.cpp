// v1.2.4 tests: the options list, old and new names, setup -> llama-server options (tools/aidevgen-launcher/launcher-options.cpp)
// standalone build (no CMake tree needed), from the repository root:
//   compile this file together with the plan's .cpp files (common/aidev-plan-*.cpp) and the launcher's pure
//   .cpp files (tools/aidevgen-launcher/launcher-*.cpp except launcher-main.cpp), with -I common -I tests

#include "aidev-plan.h"
#include "launcher-core.h"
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
                                  r.name == "--port"    ? "8090" :
                                  r.name == "--force"   ? "cpu-kiwi" : "2";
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
        "More: --chats N", "More: --threads N", "More: --benchmark", "More: --dothemath", "More: --details",
        "Apps: --json", "Apps: --no-browser", "Apps: --port N",
        "Help: --help",
        "Older: --exact", "Older: --force <plan>", "Older: --redetect",
    };
    CHECK_EQ_STR(line(got), line(want));
    CHECK(got == want);
    for (const auto & r : launcher_options()) {
        if (r.name == "--chats") {
            CHECK_EQ_STR(r.help, "N chats at the same time");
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
    for (const char * topic : { "where", "profile", "context", "chats", "threads", "benchmark", "dothemath", "json",
                                "port", "no-browser", "banana" }) {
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
    for (const char * o : { "--model", "--where", "--profile", "--context", "--chats", "--threads", "--port", "--force" }) {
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
    for (const char * o : { "--model", "--where", "--context", "--port" }) {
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

static std::string did_you_mean(const std::string & instead) {
    return "aidevgen doesn't know that option. Did you mean " + instead + "? Run aidevgen --help to see all options.";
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
    CHECK_EQ_STR(line(setup_args(s, m, 8081, dir, p.mtp_override_path)), line(build_args(p, 8081, dir)));
    CHECK(setup_args(s, m, 8081, dir, p.mtp_override_path) == build_args(p, 8081, dir)); // word for word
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
    // typed back in, it asks for the same setup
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

int main() {
    test_every_row_is_accepted();
    test_rows_in_order();
    test_new_options();
    test_old_options();
    test_help_topics();
    test_context();
    test_port();
    test_errors();
    test_removed_forms();
    test_mistyped();
    test_same_options_as_the_fixed_plans();
    test_every_place();
    test_setup_details();
    test_chat_length();
    test_card_test_switch();
    test_setup_command();
    return test_summary("test-aidevgen-launcher-options");
}
