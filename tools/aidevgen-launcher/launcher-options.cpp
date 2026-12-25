// aidevgen launcher v1.2.4: the one options list and setup -> llama-server options. v1.2.5 adds --chat-bits,
// --context auto and the start options of long chats with little memory.

#include "launcher-options.h"

#include "launcher-core.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <functional>
#include <initializer_list>

using aidev_plan::place;

// from the user's rule "chats x (1 + guesses) is at most 8 words in a step": more chats than words make no sense
static const int MAX_CHATS    = aidev_plan::MAX_WORDS_PER_STEP;

//
// the options list
//

// what happens while the options are read, next to the request itself
struct parse_state {
    cli_request req;
    std::string profile_opt;  // the name given with --profile; "" = not given
    bool        profile_given = false;
};

struct option_entry {
    option_row row;
    // takes the option into the request; `value` is "" for an option without one. returns what is wrong in
    // one plain sentence, "" = fine. it never repeats the typed value: that can be a dragged-in file path
    std::function<std::string(parse_state &, const std::string & value)> take;
};

static bool whole_number(const std::string & s, int lo, int hi, int & out) {
    if (s.empty() || s.size() > 9 || !std::all_of(s.begin(), s.end(), [](unsigned char c) { return std::isdigit(c) != 0; })) {
        return false;
    }
    const int v = std::stoi(s);
    if (v < lo || v > hi) {
        return false;
    }
    out = v;
    return true;
}

static std::string join(const std::vector<std::string> & words, const char * sep) {
    std::string s;
    for (const auto & w : words) {
        s += (s.empty() ? "" : sep) + w;
    }
    return s;
}

static std::string lower(std::string s) {
    for (auto & c : s) {
        c = (char) std::tolower((unsigned char) c);
    }
    return s;
}

// the names a person can choose from (a known-broken profile still works when typed, but is not offered)
static std::string offered_profiles() {
    std::vector<std::string> names;
    for (const auto & p : aidev_plan::profiles()) {
        if (p.offered) {
            names.push_back(p.name);
        }
    }
    return join(names, ", ");
}

// the words that ask for help. no other option takes one of them as its value
static bool is_help_word(const std::string & word) {
    return word == "--help" || word == "-h" || word == "/?" || word.rfind("--help=", 0) == 0;
}

// an option that only switches something on
static option_entry switch_option(const std::string & name, const std::string & group, const std::string & help,
                                  bool cli_request::* field) {
    return { { name, "", group, help },
             [field](parse_state & st, const std::string &) -> std::string {
                 st.req.*field = true;
                 return "";
             } };
}

static std::string take_model(parse_state & st, const std::string & value) {
    const auto * m = aidev_plan::find_model(value);
    if (m == nullptr) {
        std::vector<std::string> ids;
        for (const auto & row : aidev_plan::models()) {
            ids.push_back(row.id);
        }
        return "There is no AI model with that name. The models are: " + join(ids, ", ") + ".";
    }
    std::string & model = st.req.choice.model;
    if (!model.empty() && model != m->id) {
        return "Choose one AI model: " + aidev_plan::model_option(model) + " or " + aidev_plan::model_option(m->id) + ", not both.";
    }
    model = m->id;
    return "";
}

static std::string take_where(parse_state & st, const std::string & value) {
    const std::string word  = lower(value);
    place             asked = place::any;
    for (const place w : { place::cpu, place::gpu, place::hybrid }) {
        if (word == aidev_plan::place_word(w)) {
            asked = w;
        }
    }
    if (asked == place::any) {
        return "--where needs cpu, gpu or hybrid.";
    }
    place & where = st.req.choice.where;
    if (where != place::any && where != asked) {
        return std::string("Choose one place to run: ") + aidev_plan::place_option(where) + " or " +
               aidev_plan::place_option(asked) + ", not both.";
    }
    where = asked;
    return "";
}

static std::string take_context(parse_state & st, const std::string & value) {
    // v1.2.5: "auto" = every setup gets its own longest chat. only this spelling is new, every other word is
    // refused as before
    const bool automatic = value == "auto";
    int        tokens    = 0;
    if (!automatic && !aidev_plan::parse_context(value, tokens)) {
        return "--context needs a size like 8k, 16k, 32k or 64k (from 2k to 1m).";
    }
    int &  context = st.req.choice.context;
    bool & longest = st.req.choice.context_auto;
    if ((context > 0 || longest) && (context != tokens || longest != automatic)) {
        return "Choose one chat length: --context " + (longest ? std::string("auto") : aidev_plan::context_text(context)) +
               " or --context " + (automatic ? std::string("auto") : aidev_plan::context_text(tokens)) + ", not both.";
    }
    context = tokens;
    longest = automatic;
    return "";
}

// v1.2.5: precision of the chat memory
static std::string take_chat_bits(parse_state & st, const std::string & value) {
    int bits = 0;
    if (!whole_number(value, 4, 16, bits) || !aidev_plan::valid_chat_bits(bits)) {
        return "--chat-bits needs 4, 8 or 16.";
    }
    int & chosen = st.req.choice.chat_bits;
    if (chosen > 0 && chosen != bits) {
        return "Choose one precision of the chat memory: --chat-bits " + std::to_string(chosen) + " or --chat-bits " +
               std::to_string(bits) + ", not both.";
    }
    chosen = bits;
    return "";
}

static std::string take_port(parse_state & st, const std::string & value) {
    // below 1024 a system asks for special rights
    if (!whole_number(value, 1024, 65535, st.req.port)) {
        return "--port needs a whole number from 1024 to 65535.";
    }
    return "";
}

// `--help model`, `--help --model` and `--help=model` all ask for the page "model"
static std::string take_help(parse_state & st, const std::string & value) {
    std::string topic = value;
    topic.erase(0, std::min(topic.find_first_not_of('-'), topic.size()));
    topic = lower(topic.substr(0, topic.find('=')));
    st.req.help = true;
    if (!topic.empty()) {
        st.req.help_topic = topic;
    }
    return "";
}

static std::string take_profile(parse_state & st, const std::string & value) {
    const auto * p = aidev_plan::find_profile(value);
    if (p == nullptr) {
        return "There is no profile with that name. The profiles are: " + offered_profiles() + ".";
    }
    if (st.profile_given && st.profile_opt != p->name) {
        return "Choose one profile: " + st.profile_opt + " or " + p->name + ", not both.";
    }
    st.profile_given = true;
    st.profile_opt   = p->name;
    return "";
}

static std::string take_chats(parse_state & st, const std::string & value) {
    if (!whole_number(value, 1, MAX_CHATS, st.req.choice.chats)) {
        return "--chats needs a whole number from 1 to " + std::to_string(MAX_CHATS) + ".";
    }
    return "";
}

static std::string take_threads(parse_state & st, const std::string & value) {
    // the one rule for --threads, shared with the --force plans
    launch_plan p;
    std::string error;
    if (!apply_threads_override(p, value, error)) {
        return error;
    }
    st.req.threads        = value;
    st.req.choice.threads = p.threads;
    return "";
}

static std::string take_force(parse_state & st, const std::string & value) {
    if (!value.empty() && !is_force_name(value)) {
        return force_plan(value, hw_info()).reason; // "Unknown --force value; use one of ..."
    }
    st.req.force = value;
    return "";
}

// in the order of the help. the models, places and profiles are not rows of their own: the help lists them
// under their option from the tables
static const std::vector<option_entry> & entries() {
    static const std::vector<option_entry> list = [] {
        std::vector<option_entry> v;
        v.push_back({ { "--model", "NAME", "Model", "which AI model runs" }, take_model });
        v.push_back({ { "--where", "PLACE", "Where", "where it runs" }, take_where });
        v.push_back({ { "--profile", "NAME", "Profile", "quality against speed" }, take_profile });
        v.push_back({ { "--context", "SIZE", "Context", "how much of one chat the AI keeps in mind" }, take_context });
        v.push_back({ { "--chats", "N", "More", "N chats at the same time" }, take_chats });
        // v1.2.5. it stays after --chats: a mistyped name that is as close to both still leads to --chats
        v.push_back({ { "--chat-bits", "N", "More", "4, 8 or 16 bits for the chat memory; fewer bits take less memory" },
                      take_chat_bits });
        v.push_back({ { "--threads", "N", "More", "use N processor threads" }, take_threads });
        v.push_back(switch_option("--benchmark", "More", "measure the real speed, write a report, then stop",
                                  &cli_request::benchmark));
        v.push_back(switch_option("--dothemath", "More", "shows every choice for this PC, with its speed",
                                  &cli_request::dothemath));
        v.push_back(switch_option("--details", "More", "with --dothemath: also the technical reasons and the memory numbers",
                                  &cli_request::details));
        v.push_back(switch_option("--json", "Apps", "answers as data, one line per event; never asks a question",
                                  &cli_request::json));
        v.push_back(switch_option("--no-browser", "Apps", "does not open the chat page", &cli_request::no_browser));
        v.push_back({ { "--port", "N", "Apps", "uses this port for the chat API" }, take_port });
        // the one option whose value may be left out (parse_cli)
        v.push_back({ { "--help", "", "Help", "shows the help, or the help on one option" }, take_help });
        v.push_back(switch_option("--exact", "Older", "the same as --profile exact", &cli_request::exact));
        v.push_back({ { "--force", "<plan>", "Older", "start one fixed setup: " + join(force_names(), ", ") }, take_force });
        v.push_back(switch_option("--redetect", "Older", "check the hardware again (every start does this)",
                                  &cli_request::redetect));
        return v;
    }();
    return list;
}

const std::vector<option_row> & launcher_options() {
    static const std::vector<option_row> rows = [] {
        std::vector<option_row> v;
        for (const auto & e : entries()) {
            v.push_back(e.row);
        }
        return v;
    }();
    return rows;
}

//
// a mistyped option
//

// how many single-letter slips (a wrong, missing or extra letter, or two swapped neighbours) are between two words
static size_t slips(const std::string & a, const std::string & b) {
    std::vector<std::vector<size_t>> d(a.size() + 1, std::vector<size_t>(b.size() + 1, 0));
    for (size_t i = 0; i <= a.size(); ++i) {
        for (size_t j = 0; j <= b.size(); ++j) {
            if (i == 0 || j == 0) {
                d[i][j] = i + j;
                continue;
            }
            d[i][j] = std::min({ d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (a[i - 1] == b[j - 1] ? 0 : 1) });
            if (i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1]) {
                d[i][j] = std::min(d[i][j], d[i - 2][j - 2] + 1);
            }
        }
    }
    return d[a.size()][b.size()];
}

// words a person may type, each with what to answer for it
typedef std::vector<std::pair<std::string, std::string>> spellings;

// the short forms that are gone ("kiwi", "cpu"), each with its new spelling
static spellings removed_forms() {
    spellings v;
    for (const auto & m : aidev_plan::models()) {
        v.emplace_back(m.id, aidev_plan::model_option(m.id));
    }
    for (const place w : { place::cpu, place::gpu, place::hybrid }) {
        v.emplace_back(aidev_plan::place_word(w), aidev_plan::place_option(w));
    }
    return v;
}

static spellings real_options() {
    spellings v;
    for (const auto & row : launcher_options()) {
        v.emplace_back(row.name.substr(2), row.name);
    }
    return v;
}

// the answer of the word that is closest to what was typed; "" when nothing is close. the first one wins a tie
static std::string nearest(const std::string & typed, const spellings & known) {
    // the word itself: no dashes in front, no "=value" behind, small letters
    std::string word = typed.substr(0, typed.find('='));
    word.erase(0, std::min(word.find_first_not_of('-'), word.size()));
    word = lower(word);
    // a file path is not a mistyped option
    if (word.empty() || word.size() > 32 || word.find_first_of("/\\.: ") != std::string::npos) {
        return "";
    }
    // short names ("cpu") are one slip away from many words, so only one slip counts there
    const size_t limit = word.size() <= 4 ? 1 : 2;
    size_t       best  = limit + 1;
    std::string  answer;
    for (const auto & k : known) {
        const size_t n = slips(word, k.first);
        if (n < best) {
            best   = n;
            answer = k.second;
        }
    }
    return answer;
}

std::string closest_option(const std::string & typed) {
    return nearest(typed, real_options());
}

std::string removed_option_hint(const std::string & typed) {
    const std::string word = lower(typed);
    for (const auto & f : removed_forms()) {
        if (word == "--" + f.first) {
            return f.second;
        }
    }
    return "";
}

static std::string not_an_option_message(const std::string & typed) {
    // a real option or one of the removed short forms, whichever is closer
    spellings known = real_options();
    for (const auto & f : removed_forms()) {
        known.push_back(f);
    }
    const std::string near = nearest(typed, known);
    if (near.empty() && (typed.empty() || typed[0] != '-')) {
        return unknown_option_message(); // most likely a file dropped on aidevgen
    }
    return "aidevgen doesn't know that option. " + (near.empty() ? "" : "Did you mean " + near + "? ") +
           "Run aidevgen --help to see all options.";
}

//
// reading the options
//

static std::string check_together(const parse_state & st) {
    const cli_request & r = st.req;
    if (!r.force.empty() && (!r.choice.model.empty() || r.choice.where != place::any || st.profile_given ||
                             r.choice.context > 0 || r.choice.context_auto || r.choice.chats > 0 || r.dothemath)) {
        return "--force starts one fixed setup, so it can't be used together with a model, a place, --profile, a chat length, "
               "--chats or --dothemath. Leave --force out to choose them yourself.";
    }
    // v1.2.5: its own sentence, the one above stays as it was
    if (!r.force.empty() && r.choice.chat_bits > 0) {
        return "--force starts one fixed setup, so it can't be used together with --chat-bits. Leave --force out to "
               "choose it yourself.";
    }
    if (r.exact && st.profile_given && st.profile_opt != "exact") {
        return "--exact means --profile exact, so it can't be used together with another profile.";
    }
    if (r.dothemath && r.benchmark) {
        return "Use --dothemath or --benchmark, not both. The list that --dothemath shows can test the speed of a setup too.";
    }
    if (r.details && !r.dothemath) {
        return "--details goes together with --dothemath.";
    }
    return "";
}

cli_request parse_cli(const std::vector<std::string> & args) {
    parse_state st;
    std::string error; // the first thing that is wrong
    for (size_t i = 0; i < args.size(); ++i) {
        const size_t eq        = args[i].rfind("--", 0) == 0 ? args[i].find('=') : std::string::npos;
        const bool   has_value = eq != std::string::npos;
        std::string  name      = args[i].substr(0, eq);
        std::string  value     = has_value ? args[i].substr(eq + 1) : "";
        if (name == "-h" || name == "/?") {
            name = "--help";
        }

        const auto & list = entries();
        const auto   it   = std::find_if(list.begin(), list.end(), [&](const option_entry & e) { return e.row.name == name; });
        std::string  wrong;
        if (it == list.end()) {
            wrong = not_an_option_message(args[i]);
        } else if (name == "--help") {
            // what follows it names the page, unless that asks for help again
            const bool follows = !has_value && i + 1 < args.size() && !is_help_word(args[i + 1]);
            wrong = it->take(st, has_value ? value : follows ? args[++i] : "");
        } else if (it->row.value.empty()) {
            wrong = has_value ? name + " is used on its own, without a value." : it->take(st, "");
        } else if (!has_value && (i + 1 >= args.size() || is_help_word(args[i + 1]) || args[i + 1] == "--json")) {
            // "--model --help" still gives the help, and an app still gets its answer as data
            wrong = name + " needs a value after it. Run aidevgen --help to see all options.";
        } else {
            wrong = it->take(st, has_value ? value : args[++i]);
        }
        if (error.empty()) {
            error = wrong;
        }
    }
    if (error.empty()) {
        error = check_together(st);
    }

    cli_request & r = st.req;
    r.choice.profile = r.exact ? "exact" : st.profile_opt;
    // asking for help always gives the help, whatever else is on the line
    r.bad     = !error.empty() && !r.help;
    r.message = r.bad ? error : "";
    return r;
}

//
// a setup -> llama-server
//

static std::string share_text(double share) {
    char buf[32];
    snprintf(buf, sizeof(buf), "%g", share); // 0 -> "0", 0.25 -> "0.25"
    return buf;
}

std::vector<std::string> setup_args(const aidev_plan::setup & s, const aidev_plan::model_row & m, int port,
                                    const std::string & bindir, const std::string & helper_path) {
    // the options and their order are those of the measured setups (build_args in launcher-core.cpp); a unit
    // test compares the two. why each fixed option is there is written in build_args
    const int  chats    = std::max(1, s.chats);
    const bool guessing = s.guesses > 0 && !s.spec_type.empty();

    std::vector<std::string> args;
    auto add = [&args](std::initializer_list<std::string> words) { args.insert(args.end(), words.begin(), words.end()); };

    add({ join_path(bindir, server_exe_name()) });
    add({ "-hf", m.hf_repo, "--hf-file", m.hf_file });
    add({ "-dev", s.devices.empty() ? "none" : join(s.devices, ",") });
    add({ "-ngl", s.every_word_on_card ? "99" : "0" });
    add({ "-ot", "per_layer_token_embd.weight=CPU" });
    add({ "-lm", s.model_mapped ? "mmap" : "none" });
    add({ "--lazy-mode", s.lazy_lookup ? "on" : "off" });
    add({ "-nr" });
    // -c is the room for all chats together: each one gets the chat length of the setup
    add({ "-c", std::to_string(s.context * chats), "-np", std::to_string(chats) });
    // v1.2.5: the kind of the chat memory is always named, also 16 bit: the engine would else take the profile's
    // own, which can be another than the plan counted with
    const std::string chat_type = s.chat_bits == 4 ? "q4_0" : s.chat_bits == 8 ? "q8_0" : "f16";
    add({ "-ctk", chat_type, "-ctv", chat_type });
    add({ "--jinja" });
    add({ "-t", std::to_string(s.threads) });
#ifdef _WIN32
    add({ "--prio", "1" });
#endif
    if (s.threads_batch > 0) {
        add({ "-tb", std::to_string(s.threads_batch) });
    }
    if (!s.cpu_mask_batch.empty()) {
        add({ "-Cb", s.cpu_mask_batch });
    }
    // RAM is short here: few saved states per chat in place of the engine's 32. the plan says how many (v1.2.5:
    // the engine keeps the oldest one, which takes 2); a mapped model without a number keeps the one of v1.2.4
    const int saved_states = s.saved_states > 0 ? s.saved_states : s.model_mapped ? 1 : 0;
    if (saved_states > 0) {
        add({ "--ctx-checkpoints", std::to_string(saved_states) });
    }

    if (s.every_word_on_card) {
        // a card with little room reads in smaller pieces
        add({ "-fa", "on", "-ub", std::to_string(s.read_batch) });
    } else if (s.chat_bits < 16) {
        // 4 and 8 bit chat memory were measured with this in every place (design notes 4.1)
        add({ "-fa", "on" });
    }
    if (s.guess_experts_on_card && s.backend == "CUDA" && !s.devices.empty()) {
        // the first -ot that matches wins, so this stays before -cmoe
        add({ "-ot", "blk\\.40\\.ffn_.*_exps=" + s.devices.front() });
    }
    if (s.card_cache_mib > 0) {
        add({ "-cmoe", "--moe-cache-mib", std::to_string(s.card_cache_mib), "--moe-cache-cpu-share", share_text(s.cpu_share) });
    } else if (s.every_word_on_card && !s.experts_on_card) {
        // a card too small for a cache: the experts stay in RAM and the CPU computes them. without this option
        // the engine would try to put all of them on the card
        add({ "-cmoe" });
    }

    if (guessing) {
        add({ "--spec-type", s.spec_type });
        if (!s.every_word_on_card) {
            add({ "--spec-draft-n-min", "0" });
        }
        add({ "--spec-draft-n-max", std::to_string(s.guesses), "--spec-draft-p-min", share_text(s.draft_p_min) });
        if (s.every_word_on_card) {
            add({ "--spec-draft-n-ubatch", "32" });
        } else {
            add({ "--spec-draft-vocab", "draft_vocab_65536.txt" });
        }
    }
    if (s.poll0) {
        add({ "--poll", "0" });
    }
    if (guessing && s.use_helper && !m.helper_file.empty()) {
        // next to the program: use that copy. else the engine fetches it from the model's own repository
        if (!helper_path.empty()) {
            add({ "--mtp-override", helper_path });
        } else {
            add({ "--mtp-override-hf", m.helper_file });
        }
    }

    add({ "--cache-ram", std::to_string(s.prompt_cache_mib) });
    add({ "--dld-profile", s.profile });
    add({ "--port", std::to_string(port), "--host", "127.0.0.1", "--cors-origins", "localhost" });
    return args;
}

std::vector<std::pair<std::string, std::string>> setup_env(const aidev_plan::setup & s) {
    std::vector<std::pair<std::string, std::string>> env;
    if (s.where == place::cpu) {
        for (const auto & f : cpu_speed_flags()) {
            env.emplace_back(f, "1");
        }
    }
    if (s.ram_tier) {
        env.emplace_back("AIDEV_RAM_TIER", "auto");
        env.emplace_back("AIDEV_EXPERT_PREFETCH", "1");
    }
    // v1.2.5: the chat may not fit the RAM. all of its memory is then taken at the start, so it fails there and not
    // in the middle of a chat
    if (!s.grow_chat_memory) {
        env.emplace_back("AIDEV_KV_LAZY", "0");
    }
    // the engine stops at start when the PC has a card older than its build covers, also with "-dev none". a
    // setup that does not use CUDA needs no such test. a CUDA setup keeps it. this could not be tried on a real
    // card of that kind
    if (s.backend != "CUDA") {
        env.emplace_back(CARD_TEST_SWITCH, "0");
    }
    return env;
}

std::vector<std::pair<std::string, std::string>> env_to_set(std::vector<std::pair<std::string, std::string>> env,
                                                            const std::function<bool(const std::string &)> & set_by_hand) {
    env.erase(std::remove_if(env.begin(), env.end(), [&](const std::pair<std::string, std::string> & kv) {
        return set_by_hand(kv.first);
    }), env.end());
    return env;
}

bool card_test_may_be_off(const std::string & backend, const std::vector<std::string> & devices,
                          const std::vector<std::string> & unusable_cuda) {
    if (backend != "CUDA") {
        return true;
    }
    // the engine tests every CUDA card in the PC, so one that this start does not use must not stop it
    return !unusable_cuda.empty() && std::none_of(devices.begin(), devices.end(), [&](const std::string & d) {
        return std::find(unusable_cuda.begin(), unusable_cuda.end(), d) != unusable_cuda.end();
    });
}

std::string setup_command(const aidev_plan::setup & s) {
    std::string cmd = "aidevgen " + aidev_plan::model_option(s.model) + " " + aidev_plan::place_option(s.where) +
                      " --profile " + s.profile;
    if (s.context != aidev_plan::DEFAULT_CONTEXT) {
        cmd += " --context " + aidev_plan::context_text(s.context);
    }
    if (s.chat_bits_typed) {
        cmd += " --chat-bits " + std::to_string(s.chat_bits); // the profile's own is not named
    }
    if (s.chats > 1) {
        cmd += " --chats " + std::to_string(s.chats);
    }
    return cmd;
}

//
// v1.2.5: what else belongs to a start
//

// a card used through Vulkan (not NVIDIA): 4 and 8 bit chat memory were not run there
static bool card_not_nvidia(const aidev_plan::setup & s) {
    return s.where != place::cpu && s.backend == "Vulkan";
}

std::string chat_bits_note_text(const aidev_plan::setup & s) {
    if (!s.chat_bits_typed) {
        return "";
    }
    const std::string typed = "--chat-bits " + std::to_string(s.chat_bits);
    // the engine keeps 16 bit on such a card unless the person typed another value
    if (card_not_nvidia(s)) {
        const std::string keeps = "This graphics card keeps the chat memory at 16 bit by itself";
        return keeps + (s.chat_bits == 16 ? ", so " + typed + " changes nothing." : ": " + typed + " was not tested on it.");
    }
    const aidev_plan::profile_row * p = aidev_plan::find_profile(s.profile);
    if (p == nullptr || p->chat_bits != 16) {
        return "";
    }
    const std::string keeps = p->name + " keeps the chat memory at 16 bit by itself";
    return keeps + (s.chat_bits == 16 ? ", so " + typed + " changes nothing." : ": with " + typed +
                                                                                " its replies can be worded differently.");
}

bool is_chat_memory_stop_line(const std::string & line) {
    return line.find(CHAT_MEMORY_STOP_LINE) != std::string::npos;
}

std::string chat_memory_stop_text(long long exit_code, bool line_seen, const aidev_plan::setup & s, bool forced) {
    if (exit_code != CHAT_MEMORY_STOP_CODE && !(line_seen && exit_code != 0)) {
        return "";
    }
    const std::string what = "The PC ran out of memory in the middle of the chat, so the AI engine stopped; ";
    // what to type: a chat half as long (whole "k", never below the shortest), a smaller chat memory, or both.
    // a --force start takes neither, and 4 bit is not used on a card that is not NVIDIA
    const bool shorter = !forced && s.context > aidev_plan::MIN_CONTEXT;
    const bool smaller = !forced && s.chat_bits != 4 && !card_not_nvidia(s);
    if (!shorter && !smaller) {
        return what + "close other programs, then open aidevgen again.";
    }
    std::string todo = "open aidevgen again";
    if (shorter) {
        const int half = std::max(aidev_plan::MIN_CONTEXT, s.context / 2 / 1024 * 1024);
        todo += " with --context " + aidev_plan::context_text(half) + " for a shorter chat";
    }
    if (smaller) {
        todo += std::string(shorter ? ", or" : "") + " with --chat-bits 4 for a smaller chat memory";
    }
    return what + todo + ".";
}

int force_chat_bits(const launch_plan & plan) {
    // the profile is read from the start itself, so this cannot drift from build_args()
    const std::vector<std::string> args = build_args(plan, 0, "");
    const auto                     at   = std::find(args.begin(), args.end(), "--dld-profile");
    const aidev_plan::profile_row * p   = at != args.end() && at + 1 != args.end() ? aidev_plan::find_profile(*(at + 1)) : nullptr;
    return plan.backend == "Vulkan" || p == nullptr ? 16 : p->chat_bits;
}

std::string low_page_file_text(const aidev_plan::setup & s) {
    return s.low_page_file ? "Warning: Windows may refuse the memory this needs, because its page file is small." : "";
}
