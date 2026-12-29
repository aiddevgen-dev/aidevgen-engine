// aidevgen launcher v1.2.4: the one options list and setup -> llama-server options. v1.2.5 adds --chat-bits,
// --context auto and the start options of long chats with little memory. v1.2.6 adds --chats auto, --chat-store,
// --chat-store-size, --self-measure, and what an engine needs for chats that go on past their memory and for finished
// chats on the drive.

#include "launcher-options.h"

#include "launcher-core.h"
#include "launcher-detect.h" // hf_repo_folder

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <initializer_list>

using aidev_plan::place;

// v1.2.6: the parts of this version that can ship switched off. false = the launcher starts every engine with that
// part off, and the engine then works as in v1.2.5:
//   V126_STORE      finished chats go to the drive. off: no folder and no limit is given to the engine
//   V126_GIVE_BACK  a place that is free gives its chat memory back. off: AIDEV_KV_GIVE_BACK=0
//   V126_ASK        an app is told to ask when every place is taken. off: AIDEV_ASK=0
//   V126_UNREAD     a reply that nobody reads ends by itself. off: AIDEV_UNREAD_GRACE=0
static constexpr bool V126_STORE     = true;
static constexpr bool V126_GIVE_BACK = true;
static constexpr bool V126_ASK       = true;
static constexpr bool V126_UNREAD    = true;

// the room that finished chats leave free on their drive: the larger of 16 GiB and a tenth of the drive. a choice of
// the project (SPEC of v1.2.6, section 4), not measured
static constexpr uint64_t STORE_RESERVE_MIN  = 16 * aidev_plan::GiB;
static constexpr uint64_t STORE_RESERVE_PART = 10;
// the size of one stored chat: a fixed part, its saved states, and so many bytes for each token. measured with Durian
// at 4 bit, 3 guesses, eight files (2026-12-25): 69.9 MiB + 69.84 MiB for each saved state + 9,860 bytes for each
// token (7,250 chat memory, 2,610 guess state). a stored chat keeps two saved states. 16 bit comes from one older file
// (65,536 tokens, four saved states); 8 bit is an estimate between the two by the size of the numbers (4.5, 8.5 and 16
// bits each). other models were not measured
static constexpr uint64_t CHAT_FILE_STATE     = 73232000;                          // 69.84 MiB
static constexpr uint64_t CHAT_FILE_FIXED     = 73295000 + 2 * CHAT_FILE_STATE;    // 69.9 MiB and two saved states
static constexpr uint64_t CHAT_FILE_TOKEN_4   = 9860;
static constexpr uint64_t CHAT_FILE_TOKEN_8   = 16270;
static constexpr uint64_t CHAT_FILE_TOKEN_16  = 28290;

// from the user's rule "chats x (1 + guesses) is at most 8 words in a step": more chats than words make no sense
static const int MAX_CHATS    = aidev_plan::MAX_WORDS_PER_STEP;

// v1.2.6, what the defaults of aidev-plan.h (V126_DRAFT_KV_4BIT_*, V126_FAST_BLOCKS_256, V126_SSD_REPAIRS) pass
// to the engine when they are on:
// the kind of the drafting block's chat memory (test E of 2026-12-25 ran with these two)
static const char * const DRAFT_CHAT_TYPE = "q4_0";
// the chat is searched in blocks of 4 tokens: 1024 tokens = 256 blocks, the models' own number is 2048 = 512
static const char * const FAST_BLOCKS_OVERRIDE = "qwen4exp.attention.indexer.top_k=int:1024";
// the profiles that may lose a little quality for speed (design notes 4.6): exact, exact_fast, high and balanced keep 512
static const char * const FAST_BLOCKS_PROFILES[] = { "fast", "faster", "turbo", "turbo_plus" };
// the engine's three repairs of reading ahead from the drive, all off by itself (src/aidev-ramtier.h)
static const char * const SSD_REPAIR_SWITCHES[] = { "AIDEV_RAM_TIER_IDS", "AIDEV_EXPERT_PREFETCH_REUSE", "AIDEV_EXPERT_PREFETCH_LIST" };

// true: this setup's drafting block keeps its chat memory at 4 bit. only beside a 4 bit chat memory, so what a person
// typed with --chat-bits stays
static bool draft_kv_4bit(const aidev_plan::setup & s) {
    const aidev_plan::later_defaults & d = aidev_plan::defaults_in_use();
    const bool here = s.where == place::cpu ? d.draft_kv_4bit_cpu : s.where == place::gpu ? d.draft_kv_4bit_card : d.draft_kv_4bit_hybrid;
    return here && s.chat_bits == 4;
}

static bool reads_fewer_blocks(const aidev_plan::setup & s) {
    // on a card the search costs nothing that shows: only where the processor computes
    return aidev_plan::defaults_in_use().fast_blocks_256 && s.where == place::cpu &&
           std::find(std::begin(FAST_BLOCKS_PROFILES), std::end(FAST_BLOCKS_PROFILES), s.profile) != std::end(FAST_BLOCKS_PROFILES);
}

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

// v1.2.7: --library NAME: only the cards of one card library are planned. the names come from the plan's own list
static std::string library_names() {
    const auto & all = aidev_plan::libraries();
    std::string  s;
    for (size_t i = 0; i < all.size(); ++i) {
        s += (i == 0 ? "" : i + 1 == all.size() ? " or " : ", ") + aidev_plan::library_option(all[i]);
    }
    return s;
}

static std::string take_library(parse_state & st, const std::string & value) {
    const std::string asked = aidev_plan::library_of_option(value);
    if (asked.empty()) {
        return "--library needs " + library_names() + ".";
    }
    std::string & library = st.req.choice.library;
    if (!library.empty() && library != asked) {
        return "Choose one card library: --library " + aidev_plan::library_option(library) + " or --library " +
               aidev_plan::library_option(asked) + ", not both.";
    }
    library = asked;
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
    int &  chats   = st.req.choice.chats;
    bool & by_plan = st.req.choice.chats_auto;
    // v1.2.6: "auto" = one or two, the plan decides. only this spelling is new, every other word is refused as before
    if (value == "auto") {
        if (chats > 0) {
            return "Choose one number of chats: --chats " + std::to_string(chats) + " or --chats auto, not both.";
        }
        by_plan = true;
        return "";
    }
    int n = 0;
    if (!whole_number(value, 1, MAX_CHATS, n)) {
        return "--chats needs a whole number from 1 to " + std::to_string(MAX_CHATS) + ".";
    }
    if (by_plan) {
        return "Choose one number of chats: --chats auto or --chats " + std::to_string(n) + ", not both.";
    }
    chats = n; // of two numbers the last one counts, as before
    return "";
}

// v1.2.6: where finished chats are kept. the folder is never repeated in a sentence: it can hold a user's name
static std::string take_chat_store(parse_state & st, const std::string & value) {
    // an option in the place of the folder means that the folder was forgotten. a quote is what the shell of Windows
    // leaves of "C:\my chats\", together with everything typed behind it
    if (value.empty() || value[0] == '-' || value.find_first_of("\"\r\n") != std::string::npos) {
        return "--chat-store needs a folder, or off.";
    }
    const std::string folder = lower(value) == "off" ? "off" : value;
    std::string &     chosen = st.req.choice.chat_store;
    if (!chosen.empty() && chosen != folder) {
        return "Choose one folder for finished chats: --chat-store is there twice, with two different values.";
    }
    chosen = folder;
    return "";
}

// v1.2.6: "20g", "500m" -> MiB. the letter is needed: a plain number would leave open what it counts
static bool parse_store_size(const std::string & text, long long & mib) {
    const char unit = text.empty() ? '\0' : (char) std::tolower((unsigned char) text.back());
    int        n    = 0;
    if ((unit != 'g' && unit != 'm') || text.size() > 8 || !whole_number(text.substr(0, text.size() - 1), 1, 9999999, n)) {
        return false;
    }
    mib = unit == 'g' ? n * 1024ll : n;
    return true;
}

static std::string store_size_text(long long mib) {
    return mib % 1024 == 0 ? std::to_string(mib / 1024) + "g" : std::to_string(mib) + "m";
}

static std::string take_chat_store_size(parse_state & st, const std::string & value) {
    long long mib = 0;
    if (!parse_store_size(value, mib)) {
        return "--chat-store-size needs a size with g or m, like 20g or 500m.";
    }
    long long & chosen = st.req.choice.chat_store_size_mb;
    if (chosen > 0 && chosen != mib) {
        return "Choose one size for finished chats: --chat-store-size " + store_size_text(chosen) + " or --chat-store-size " +
               store_size_text(mib) + ", not both.";
    }
    chosen = mib;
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
        // v1.2.6. both stay behind the older names for the same reason
        v.push_back({ { "--chat-store", "FOLDER", "More", "keeps finished chats in this folder; off = not on the drive" },
                      take_chat_store });
        v.push_back({ { "--chat-store-size", "N", "More", "the most drive space for finished chats, like 20g or 500m" },
                      take_chat_store_size });
        v.push_back({ { "--threads", "N", "More", "use N processor threads" }, take_threads });
        v.push_back(switch_option("--benchmark", "More", "measure the real speed, write a report, then stop",
                                  &cli_request::benchmark));
        v.push_back(switch_option("--dothemath", "More", "shows every choice for this PC, with its speed",
                                  &cli_request::dothemath));
        v.push_back(switch_option("--details", "More", "with --dothemath: also the technical reasons and the memory numbers",
                                  &cli_request::details));
        // v1.2.7. behind the older names, so that a mistyped one still leads where it led
        v.push_back({ { "--library", "NAME", "More", "only the cards of one card library, like rocm or metal" }, take_library });
        v.push_back(switch_option("--json", "Apps", "answers as data, one line per event; never asks a question",
                                  &cli_request::json));
        v.push_back(switch_option("--no-browser", "Apps", "does not open the chat page", &cli_request::no_browser));
        v.push_back({ { "--port", "N", "Apps", "uses this port for the chat API" }, take_port });
        v.push_back(switch_option("--self-measure", "Apps", "with --json, run the short speed check at a first start too",
                                  &cli_request::self_measure));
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
                             r.choice.context > 0 || r.choice.context_auto || r.choice.chats > 0 || r.choice.chats_auto ||
                             r.dothemath)) {
        return "--force starts one fixed setup, so it can't be used together with a model, a place, --profile, a chat length, "
               "--chats or --dothemath. Leave --force out to choose them yourself.";
    }
    // v1.2.5: its own sentence, the one above stays as it was
    if (!r.force.empty() && r.choice.chat_bits > 0) {
        return "--force starts one fixed setup, so it can't be used together with --chat-bits. Leave --force out to "
               "choose it yourself.";
    }
    // v1.2.6: a fixed setup starts as it always did, without a folder for finished chats
    if (!r.force.empty() && (!r.choice.chat_store.empty() || r.choice.chat_store_size_mb > 0)) {
        return "--force starts one fixed setup, so it can't be used together with --chat-store or --chat-store-size. "
               "Leave --force out to choose them yourself.";
    }
    // v1.2.7: a fixed setup uses the cards as it always did
    if (!r.force.empty() && !r.choice.library.empty()) {
        return "--force starts one fixed setup, so it can't be used together with --library. Leave --force out to "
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

int chats_started(const aidev_plan::setup & s) {
    return s.places > 0 ? s.places : s.chats;
}

int chat_tokens_kept(const aidev_plan::setup & s) {
    return s.chat_memory > 0 ? s.chat_memory : s.context;
}

int chat_tokens_limit(const aidev_plan::setup & s) {
    return s.chat_length > 0 ? s.chat_length : s.context;
}

static std::string share_text(double share) {
    char buf[32];
    snprintf(buf, sizeof(buf), "%g", share); // 0 -> "0", 0.25 -> "0.25"
    return buf;
}

std::vector<std::string> setup_args(const aidev_plan::setup & s, const aidev_plan::model_row & m, int port,
                                    const std::string & bindir, const std::string & helper_path) {
    // the options and their order are those of the measured setups (build_args in launcher-core.cpp); a unit
    // test compares the two. why each fixed option is there is written in build_args
    const int  chats    = std::max(1, chats_started(s));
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
    // -c is the room for all chats together: each one gets the chat length of the setup. v1.2.6: or what the plan
    // keeps word for word of a chat that can go on past its memory (setup_env passes how long it may get)
    add({ "-c", std::to_string(chat_tokens_kept(s) * chats), "-np", std::to_string(chats) });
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
    if (s.no_host) {
        add({ "--no-host" }); // v1.2.7: shared memory: what stays with the processor must not take the card's part of it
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
        if (draft_kv_4bit(s)) {
            add({ "-ctkd", DRAFT_CHAT_TYPE, "-ctvd", DRAFT_CHAT_TYPE });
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
    if (reads_fewer_blocks(s)) {
        add({ "--override-kv", FAST_BLOCKS_OVERRIDE });
    }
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
        if (aidev_plan::defaults_in_use().ssd_repairs) {
            for (const char * name : SSD_REPAIR_SWITCHES) {
                env.emplace_back(name, "1");
            }
        }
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
    // v1.2.6: how long one chat may get when that is more than its memory holds, and the folder for finished chats
    if (s.chat_length > 0) {
        env.emplace_back("AIDEV_CHAT_LENGTH", std::to_string(s.chat_length));
    }
    if (!s.chat_store_dir.empty()) {
        env.emplace_back(CHAT_STORE_DIR_SWITCH, s.chat_store_dir);
        // never 0, which could be read as "no limit": 1 MiB is less than any chat, so nothing is stored then
        env.emplace_back(CHAT_STORE_MAX_SWITCH, std::to_string(std::max(1ll, s.chat_store_limit_mb)));
    }
    if (!s.give_back) {
        env.emplace_back("AIDEV_KV_GIVE_BACK", "0");
    }
    // v1.2.7: what the card's library itself has to be told
    env.insert(env.end(), s.engine_env.begin(), s.engine_env.end());
    return env;
}

v126_parts v126_built() {
    v126_parts on;
    on.store     = V126_STORE;
    on.give_back = V126_GIVE_BACK;
    on.ask       = V126_ASK;
    on.unread    = V126_UNREAD;
    return on;
}

std::vector<std::pair<std::string, std::string>> with_parts_off(std::vector<std::pair<std::string, std::string>> env,
                                                                const v126_parts & on) {
    const auto off = [&env](const char * name) {
        if (std::none_of(env.begin(), env.end(), [&](const std::pair<std::string, std::string> & kv) { return kv.first == name; })) {
            env.emplace_back(name, "0");
        }
    };
    if (!on.store) {
        env.erase(std::remove_if(env.begin(), env.end(), [](const std::pair<std::string, std::string> & kv) {
            return is_chat_store_switch(kv.first);
        }), env.end());
    }
    if (!on.give_back) {
        off("AIDEV_KV_GIVE_BACK");
    }
    if (!on.ask) {
        off("AIDEV_ASK");
    }
    if (!on.unread) {
        off("AIDEV_UNREAD_GRACE");
    }
    return env;
}

//
// v1.2.6: the folder for finished chats
//

std::string chat_store_folder(const aidev_plan::user_choice & choice, const std::string & cache_dir,
                              const aidev_plan::model_row & m, const v126_parts & on) {
    if (!on.store || choice.chat_store == "off") {
        return "";
    }
    if (!choice.chat_store.empty()) {
        return choice.chat_store;
    }
    // the model's own folder in the download folder, which holds the model file. not the folder of one version of the
    // file inside it: that one is not known before the first download, and an update would leave the chats behind
    return cache_dir.empty() ? "" : join_path(join_path(cache_dir, hf_repo_folder(m.hf_repo)), "chats");
}

aidev_plan::user_choice chat_store_by_hand(aidev_plan::user_choice choice, bool dir_set, const std::string & dir,
                                           const std::string & max_mb) {
    if (dir_set) {
        choice.chat_store = dir.empty() || lower(dir) == "off" ? "off" : dir;
    }
    const long long mib = std::strtoll(max_mb.c_str(), nullptr, 10); // 0 also when it is no number
    if (mib > 0) {
        choice.chat_store_size_mb = std::min(mib, 9999999 * 1024ll); // the most that --chat-store-size takes
    }
    return choice;
}

bool is_chat_store_switch(const std::string & name) {
    return name == CHAT_STORE_DIR_SWITCH || name == CHAT_STORE_MAX_SWITCH;
}

std::vector<std::pair<std::string, std::string>> with_store_cleared(std::vector<std::pair<std::string, std::string>> env,
                                                                    const std::function<bool(const std::string &)> & set_by_hand) {
    for (const char * name : { CHAT_STORE_DIR_SWITCH, CHAT_STORE_MAX_SWITCH }) {
        if (set_by_hand(name) &&
            std::none_of(env.begin(), env.end(), [&](const std::pair<std::string, std::string> & kv) { return kv.first == name; })) {
            env.emplace_back(name, "");
        }
    }
    return env;
}

bool is_stored_chat(const std::string & file_name) {
    for (const std::string end : { ".chat", ".draft" }) {
        if (file_name.size() > end.size() && file_name.compare(file_name.size() - end.size(), end.size(), end) == 0) {
            return true;
        }
    }
    return false;
}

long long chat_store_limit(uint64_t drive_size, uint64_t drive_free, uint64_t stored) {
    const uint64_t reserve = std::max(STORE_RESERVE_MIN, drive_size / STORE_RESERVE_PART);
    const uint64_t room    = drive_free + stored; // else a store that is half full would count as full at the next start
    return room > reserve ? (long long) ((room - reserve) / aidev_plan::MiB) : 0;
}

uint64_t chat_file_bytes(int tokens, int chat_bits) {
    const uint64_t each = chat_bits == 4 ? CHAT_FILE_TOKEN_4 : chat_bits == 8 ? CHAT_FILE_TOKEN_8 : CHAT_FILE_TOKEN_16;
    return CHAT_FILE_FIXED + each * (uint64_t) std::max(0, tokens);
}

void set_chat_store(aidev_plan::setup & s, const std::string & dir, long long limit_mb) {
    s.chat_store_dir      = dir;
    s.chat_store_limit_mb = dir.empty() ? 0 : std::max(0ll, limit_mb);
    // of a chat that goes on past its memory only what the memory holds is written
    s.chat_store_small    = !dir.empty() &&
                            (uint64_t) s.chat_store_limit_mb * aidev_plan::MiB < chat_file_bytes(chat_tokens_kept(s), s.chat_bits);
}

std::vector<std::pair<std::string, std::string>> env_to_set(std::vector<std::pair<std::string, std::string>> env,
                                                            const std::function<bool(const std::string &)> & set_by_hand) {
    env.erase(std::remove_if(env.begin(), env.end(), [&](const std::pair<std::string, std::string> & kv) {
        return set_by_hand(kv.first) && !set_by_aidevgen_only(kv.first);
    }), env.end());
    return env;
}

bool set_by_aidevgen_only(const std::string & name) {
    return is_chat_store_switch(name) || name == OPENVINO_DEVICE_SWITCH;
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
    if (chats_started(s) > 1) {
        cmd += " --chats " + std::to_string(chats_started(s));
    }
    // v1.2.7: without it this command would not reach a card type that aidevgen does not pick by itself
    if (s.untested_card) {
        cmd += " --library " + aidev_plan::library_option(s.backend);
    }
    return cmd;
}

//
// v1.2.5: what else belongs to a start
//

// a card used through Vulkan (not NVIDIA) keeps 16 bit by itself: 4 and 8 bit chat memory were not run there
// (v1.2.6: with V126_VULKAN_4BIT it is treated as an NVIDIA card). v1.2.7: so does a card of one of the other
// libraries, always: nothing but 16 bit is planned there unless the person typed it
static bool card_keeps_16_bit(const aidev_plan::setup & s) {
    const bool other_library = s.backend != "CPU" && s.backend != "CUDA" && s.backend != "Vulkan";
    return s.where != place::cpu && (other_library || aidev_plan::other_card_keeps_16_bit(s.backend));
}

std::string chat_bits_note_text(const aidev_plan::setup & s) {
    if (!s.chat_bits_typed) {
        return "";
    }
    const std::string typed = "--chat-bits " + std::to_string(s.chat_bits);
    // the engine keeps 16 bit on such a card unless the person typed another value
    if (card_keeps_16_bit(s)) {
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
    // a --force start takes neither, and 4 bit is not used on a card that keeps 16
    const bool shorter = !forced && s.context > aidev_plan::MIN_CONTEXT;
    const bool smaller = !forced && s.chat_bits != 4 && !card_keeps_16_bit(s);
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
