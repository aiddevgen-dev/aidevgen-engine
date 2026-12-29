// aidevgen launcher v1.2.4: what people see (see launcher-ui.h). pure text: nothing here reads or prints.
// v1.2.5: chats up to 1m, --help chat-bits, and --dothemath with the longest chat and what a card gave up.
// v1.2.6: the folder for finished chats, a chat that goes on past its memory, and the pages of the new options.
// every name, number and option comes from the plan, the two tables and the options list, so the screen,
// --dothemath, --help and the messages say the same things in the same words.
// the words: short plain sentences; "graphics card", "processor", "memory", "drive". technical numbers only on
// the help page of one option and with --dothemath --details.

#include "launcher-ui.h"

#include "launcher-core.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <utility>

using aidev_plan::answer;
using aidev_plan::pc_facts;
using aidev_plan::place;
using aidev_plan::plan_result;
using aidev_plan::setup;
using aidev_plan::user_choice;

namespace {

// every line fits a console window of this many columns (the release's rule for texts)
constexpr size_t WIDTH = 100;

const char * const KEYS =
    "Enter = start it\n"
    "M = choose another AI model\n"
    "W = choose where it runs (graphics card or processor)\n"
    "P = choose quality against speed\n"
    "C = choose how much of a chat it remembers\n"
    "D = show every choice for this PC, with its speed\n"
    "H = help          Q = quit";

// only for a plan without a single setup, which parse_cli() rules out
const char * const NOTHING = "aidevgen found nothing it can start with these choices.\n";

// the chat lengths of the C list and of --help context (v1.2.5: up to 1m); --context takes every size in between
// too. the main help names the first MAIN_HELP_SIZES of them, as before
const int CONTEXT_SIZES[] = { 8 * 1024, 16 * 1024, 32 * 1024, 64 * 1024, 128 * 1024, 256 * 1024, 512 * 1024, 1024 * 1024 };
constexpr size_t MAIN_HELP_SIZES = 5;
// longer chats were not measured by us, neither their quality nor their speed (measured up to 131k tokens, which
// is 128k: v1.2.5 plan section 13)
constexpr int MEASURED_CONTEXT = 128 * 1024;
// the precision of the chat memory with every profile but exact (aidev-profiles.inc): the sizes of --help context
constexpr int USUAL_CHAT_BITS = 4;

// the three places: in the W list (title, note) and in the help
struct place_text {
    place        where;
    const char * title;
    const char * note;
    const char * help;
};
const place_text PLACES[] = {
    { place::cpu, "Processor only", "works on every PC", "processor only; works on every PC" },
    { place::hybrid, "Graphics card, with memory behind it", "fastest when the model is bigger than the card",
      "graphics card, with memory behind it" },
    { place::gpu, "Graphics card only", "for a model that fits on the card",
      "graphics card only; for a model that fits on the card" },
};

// text from the system (card names, driver messages) can hold other bytes; only plain ASCII is printed
std::string plain(const std::string & s) {
    std::string out;
    for (const char c : s) {
        if (c == '\n' || (c >= ' ' && c <= '~')) {
            out += c;
        } else if (c == '\t') {
            out += ' ';
        }
    }
    return out;
}

std::string pad(const std::string & s, size_t width) {
    return s.size() < width ? s + std::string(width - s.size(), ' ') : s + " ";
}

std::string rtrim(std::string s) {
    while (!s.empty() && s.back() == ' ') {
        s.pop_back();
    }
    return s;
}

// puts `units` on lines of at most WIDTH columns, never splitting a unit. the first line starts with
// `lead`, the others with `hang` spaces. no newline at the end
std::string flow(const std::vector<std::string> & units, const std::string & lead, const std::string & sep, size_t hang) {
    std::string out;
    std::string line  = lead;
    bool        empty = true;
    for (const auto & u : units) {
        if (!empty && line.size() + sep.size() + u.size() > WIDTH) {
            out  += rtrim(line) + "\n";
            line  = std::string(hang, ' ');
            empty = true;
        }
        line += (empty ? "" : sep) + u;
        empty = false;
    }
    return out + rtrim(line);
}

// flow() for a sentence: breaks at spaces, a '\n' in the text stays a new line
std::string wrap(const std::string & text, const std::string & lead = "", size_t hang = 0) {
    std::string out;
    std::string first = lead;
    size_t      begin = 0;
    while (begin <= text.size()) {
        size_t end = text.find('\n', begin);
        if (end == std::string::npos) {
            end = text.size();
        }
        std::vector<std::string> words;
        std::string              word;
        for (size_t i = begin; i <= end; ++i) {
            if (i == end || text[i] == ' ') {
                if (!word.empty()) {
                    words.push_back(word);
                }
                word.clear();
            } else {
                word += text[i];
            }
        }
        out  += (begin == 0 ? "" : "\n") + flow(words, first, " ", hang);
        first = std::string(hang, ' ');
        begin = end + 1;
    }
    return out;
}

// "Durian (uncensored)". the other kinds say how a file was made: only `--help model` names them (every_kind)
std::string model_label(const aidev_plan::model_row & m, bool every_kind = false) {
    const bool named = !m.kind.empty() && (every_kind || m.kind == "uncensored");
    return named ? m.name + " (" + m.kind + ")" : m.name;
}

std::string model_name_of(const setup & s) {
    const aidev_plan::model_row * m = aidev_plan::find_model(s.model);
    return m != nullptr ? m->name : plain(s.model);
}

std::string quality_words(const setup & s) {
    const aidev_plan::model_row * m = aidev_plan::find_model(s.model);
    return m != nullptr ? std::string(aidev_plan::quality_word(*m)) + " quality" : "";
}

// the same in a column: "very good" says enough without the second word
std::string quality_cell(const aidev_plan::model_row & m) {
    const std::string word = aidev_plan::quality_word(m);
    return word.find(' ') == std::string::npos ? word + " quality" : word;
}

// gpu and hybrid are one thing on the screens: the graphics card does the work
bool on_card(const setup & s) {
    return s.where != place::cpu;
}

std::string place_words(const setup & s) {
    return on_card(s) ? "the graphics card" : "the processor";
}

std::string number_text(int64_t n) {
    std::string s = std::to_string(n);
    for (int at = (int) s.size() - 3; at > 0; at -= 3) {
        s.insert((size_t) at, ",");
    }
    return s;
}

std::string context_words(int tokens) {
    return "about " + number_text(aidev_plan::about_words(tokens)) + " words";
}

// the chat memory of `chats` chats of this length, as people read it (v1.2.5: by precision and place). every GB
// that a screen names for a chat comes from here: the plan's own text, so a screen and a setup's sentence agree
std::string chat_gb(int tokens, int chats, int chat_bits, bool in_card_memory) {
    return aidev_plan::chat_gb_text(tokens, chats, chat_bits, in_card_memory);
}

// v1.2.6: a chat that can go on past its memory has two numbers: "Looks back 128k tokens word for word, the chat can
// go on to 1m."; "" when everything is kept, as always with exact
std::string looks_back_text(const setup & s) {
    if (s.chat_memory <= 0 || s.chat_length <= s.chat_memory) {
        return "";
    }
    const std::string kept = s.chat_memory % 1024 == 0 ? aidev_plan::context_text(s.chat_memory) : number_text(s.chat_memory);
    return "Looks back " + kept + " tokens word for word, the chat can go on to " + aidev_plan::context_text(s.chat_length) + ".";
}

// "Remembers about 49,000 words of a chat (64k)."; "" for the usual length
std::string remembers_text(const setup & s) {
    if (!looks_back_text(s).empty()) {
        return looks_back_text(s);
    }
    if (s.context == aidev_plan::DEFAULT_CONTEXT) {
        return "";
    }
    return "Remembers " + context_words(s.context) + (chats_started(s) > 1 ? " of each chat (" : " of a chat (") +
           aidev_plan::context_text(s.context) + ").";
}

// download sizes are decimal, as web pages and file managers show them
std::string download_size(uint64_t bytes) {
    char buf[32];
    snprintf(buf, sizeof(buf), "%.1f GB", (double) bytes / 1e9);
    return buf;
}

// what a start still downloads, never "0.0 GB"
std::string left_size(const setup & s) {
    return download_size(std::max<uint64_t>((uint64_t) s.to_download, 100000000));
}

bool partly_here(const setup & s) {
    const aidev_plan::model_row * m = aidev_plan::find_model(s.model);
    return m != nullptr && s.to_download > 0 && (uint64_t) s.to_download < m->file_bytes;
}

// "" when the drive was not checked
std::string download_text(const setup & s) {
    if (s.to_download <= 0) {
        return s.to_download == 0 ? "Already downloaded." : "";
    }
    return (partly_here(s) ? "Downloads the other " : "Downloads ") + left_size(s) + " first. This happens only once.";
}

std::string card_size(uint64_t bytes) {
    if (bytes < aidev_plan::GiB) {
        return std::to_string((long long) (bytes / aidev_plan::MiB)) + " MB";
    }
    return std::to_string((long long) ((bytes + aidev_plan::GiB / 2) / aidev_plan::GiB)) + " GB";
}

// "NVIDIA GeForce RTX 3060" -> "RTX 3060": the part people know their card by
std::string card_name(const aidev_plan::card_fact & c) {
    std::string s = plain(c.description);
    for (const std::string mark : { "(R)", "(TM)" }) {
        for (size_t at = s.find(mark); at != std::string::npos; at = s.find(mark)) {
            s.erase(at, mark.size());
        }
    }
    for (const std::string maker : { "NVIDIA ", "GeForce ", "AMD ", "Intel " }) {
        if (s.rfind(maker, 0) == 0) {
            s.erase(0, maker.size());
        }
    }
    // a driver's own code name in brackets at the end says nothing to people
    const size_t bracket = s.rfind(" (");
    if (bracket != std::string::npos && s.back() == ')') {
        s.erase(bracket);
    }
    return s.empty() ? "graphics card" : s;
}

// v1.2.7: the line of a card type that aidevgen never ran: which card, through which library, and what is special
std::string untested_card_line(const aidev_plan::card_fact & c) {
    const std::string name = card_name(c);
    return "Graphics card" + (name == "graphics card" ? std::string() : " " + name) +
           (c.mem_total > 0 ? " (" + card_size(c.mem_total) + ")" : "") + ": " + card_library_words(c.backend) +
           (c.shared_memory ? ", shares the RAM" : "") + (aidev_plan::card_tested(c) ? "" : ", untested card type") +
           (c.usable ? "" : ", not used");
}

// two figures are as much as an estimate can carry
std::string two_figures(double v) {
    const double step   = std::pow(10.0, std::floor(std::log10(v)) - 1);
    const double rounded = std::round(v / step) * step;
    const int    digits  = rounded >= 10 ? 0 : rounded >= 1 ? 1 : 2;
    char buf[32];
    snprintf(buf, sizeof(buf), "%.*f", digits, rounded);
    std::string s = buf;
    if (digits > 0) {
        while (s.back() == '0') {
            s.pop_back();
        }
        if (s.back() == '.') {
            s.pop_back();
        }
    }
    return s;
}

// true when this PC ran exactly that setup in its own speed test. every other speed is an estimate
bool measured_here(const setup & s) {
    return s.est_tok_s > 0 && s.speed_source == "measured";
}

// v1.2.7: a setup on a card type that aidevgen never ran and that this PC has not measured: there is no speed for it
bool no_speed_kind(const setup & s) {
    return s.untested_card && !measured_here(s);
}

// "about 63": the cell under "speed on your PC"
std::string speed_cell(const setup & s) {
    if (no_speed_kind(s)) {
        return "not measured";
    }
    if (!(s.est_tok_s > 0)) {
        return "no estimate";
    }
    return s.est_tok_s < 0.1 ? "under 0.1" : "about " + two_figures(s.est_tok_s);
}

std::string speed_words(const setup & s) {
    if (no_speed_kind(s)) {
        return "speed not measured";
    }
    return s.est_tok_s > 0 ? speed_cell(s) + " tokens a second" : "no speed estimate";
}

// a speed that a full chat or a long text gives: "about 1,400"; "under 0.1"
std::string about_speed(double v) {
    if (v < 0.1) {
        return "under 0.1";
    }
    const std::string t = two_figures(v);
    return "about " + (t.size() > 3 && t.find('.') == std::string::npos ? number_text(std::atoll(t.c_str())) : t);
}

// what is said under a row whose speed this PC's speed test has a part in; "" for an untouched estimate
std::string speed_mark(const setup & s) {
    if (measured_here(s)) {
        return "Speed measured on this PC.";
    }
    return s.est_tok_s > 0 && s.speed_source == "corrected" ? "Speed corrected by this PC's speed test." : "";
}

// the chat length in a sentence: "64k", "10000 token"
std::string chat_size(int tokens) {
    return aidev_plan::context_text(tokens) + (tokens % 1024 == 0 ? "" : " token");
}

// the column "longest chat"; "-" when not even 8k fits or the plan did not count it
std::string longest_cell(const setup & s) {
    return s.longest_chat > 0 ? aidev_plan::context_text(s.longest_chat) : "-";
}

// what a full chat and a long text cost with this setup; "" when the plan has neither
std::string full_chat_text(const setup & s) {
    if (s.ans == answer::cannot_run || no_speed_kind(s)) {
        return "";
    }
    std::string t;
    if (s.est_tok_s_full_chat > 0) {
        // the measurement is of a short chat only, so this stays an estimate under a measured speed
        t = "Full " + chat_size(s.context) + " chat: " + about_speed(s.est_tok_s_full_chat) + " tokens a second" +
            (measured_here(s) ? " (estimate)." : ".");
    }
    if (s.est_read_tok_s > 0) {
        t += std::string(t.empty() ? "" : " ") + "Reading: " + about_speed(s.est_read_tok_s) + " tokens a second.";
    }
    return t;
}

// what a short card gave up (setup::gave_up), one short sentence for each code; a stronger step replaces the
// weaker one of the same kind. a code this file does not know is never printed
std::string gave_up_text(const setup & s) {
    const auto gave = [&s](const char * code) {
        return std::find(s.gave_up.begin(), s.gave_up.end(), code) != s.gave_up.end();
    };
    const struct { const char * code; const char * stronger; const char * sentence; } steps[] = {
        { "smaller_cache", "smallest_cache", "Less of the model stays on the card." },
        { "one_guess", "no_guesses", "It guesses only 1 word ahead." },
        { "no_guesses", "", "It does not guess words ahead." },
        { "batch_512", "batch_256", "It reads long texts in smaller pieces." },
        { "batch_256", "", "It reads long texts in small pieces." },
        { "smallest_cache", "", "Only a small part of the model stays on the card." },
        { "less_on_card", "", "More of the model runs from the PC's memory." },
    };
    std::string t;
    for (const auto & st : steps) {
        if (gave(st.code) && !(st.stronger[0] != '\0' && gave(st.stronger))) {
            t += std::string(" ") + st.sentence;
        }
    }
    return t.empty() ? "" : "The card is short of memory." + t;
}

// the three answers that are not full speed: the word and its sentence
const char * answer_word(answer a) {
    return a == answer::slower ? "slower" : a == answer::very_slow ? "very slow" : a == answer::cannot_run ? "cannot run" : "";
}

const char * answer_sentence(answer a) {
    switch (a) {
        case answer::slower:     return "Part of the model is read from the drive while replying. It still runs.";
        case answer::very_slow:  return "The memory is very small for this model. It still runs.";
        case answer::cannot_run: return "There is no room on the drive to download the model.";
        case answer::full_speed: break;
    }
    return "";
}

// the one extra line under a setup that is not full speed; "" for full speed
std::string answer_line(const setup & s) {
    return s.ans == answer::full_speed ? "" : pad(answer_word(s.ans), 13) + answer_sentence(s.ans);
}

// v1.2.7: what starts a setup on a card type that aidevgen does not pick by itself: --library names it. a profile is
// named when it is not the one that such a setup gets by itself
std::string untested_command(const setup & s) {
    std::string cmd = "aidevgen " + aidev_plan::model_option(s.model) + " " + aidev_plan::place_option(s.where);
    if (s.profile != aidev_plan::recommended_profile(s)) {
        cmd += " --profile " + s.profile;
    }
    if (s.context != aidev_plan::DEFAULT_CONTEXT) {
        cmd += " --context " + aidev_plan::context_text(s.context);
    }
    if (s.chat_bits_typed) {
        cmd += " --chat-bits " + std::to_string(s.chat_bits);
    }
    if (chats_started(s) > 1) {
        cmd += " --chats " + std::to_string(chats_started(s));
    }
    return cmd + " --library " + aidev_plan::library_option(s.backend);
}

// the shortest command that gives this setup on this PC: what aidevgen picks by itself anyway is left out. asks
// the plan, so what the screen says to type is what the screen shows
std::string short_command(const pc_facts & pc, const setup & s) {
    if (s.untested_card) {
        return untested_command(s); // v1.2.7
    }
    user_choice c;
    c.model   = s.model;
    c.chats   = chats_started(s);
    c.context = s.context;
    c.chat_bits = s.chat_bits_typed ? s.chat_bits : 0;

    bool hand_threads = false;
    // v1.2.7: the setup of a card library that the same words would not pick here gets --library ("" = the processor)
    const std::string library       = s.where != place::cpu ? aidev_plan::library_option(s.backend) : "";
    bool              other_library = false;
    const std::pair<place, std::string> tries[] = {
        { place::any, "" }, { s.where, "" }, { place::any, s.profile }, { s.where, s.profile },
    };
    for (const auto & t : tries) {
        c.where   = t.first;
        c.profile = t.second;
        const plan_result plan = aidev_plan::make_plan(pc, c);
        if (plan.recommended < 0) {
            continue;
        }
        const setup & got = plan.setups[(size_t) plan.recommended];
        if (got.where == s.where && got.profile == s.profile) {
            other_library = !library.empty() && got.backend != s.backend;
            if (!other_library) {
                hand_threads = got.threads != s.threads || got.threads_batch != s.threads_batch;
                break;
            }
        }
    }
    // the cards were not looked at (a processor-only start was asked for): a start without the option looks at
    // them and may pick one, so the option stays in the command
    if (pc.card_probe == aidev_plan::probe_state::not_run && s.where == place::cpu) {
        c.where = place::cpu;
    }

    std::string cmd = "aidevgen " + aidev_plan::model_option(s.model);
    if (c.where != place::any) {
        cmd += std::string(" ") + aidev_plan::place_option(c.where);
    }
    if (!c.profile.empty()) {
        cmd += " --profile " + c.profile;
    }
    if (s.context != aidev_plan::DEFAULT_CONTEXT) {
        cmd += " --context " + aidev_plan::context_text(s.context);
    }
    if (s.chat_bits_typed) {
        cmd += " --chat-bits " + std::to_string(s.chat_bits); // a typed one is always said, as setup_command() does
    }
    if (chats_started(s) > 1) {
        cmd += " --chats " + std::to_string(chats_started(s));
    }
    if (other_library) {
        cmd += " --library " + library; // v1.2.7
    }
    if (hand_threads) {
        cmd += " --threads " + std::to_string(s.threads);
    }
    return cmd;
}

// what a profile gives and costs. from the row's own columns, so a new row gets its words by itself
std::string profile_words(const aidev_plan::profile_row & p, bool in_full) {
    if (p.warn >= 3) {
        return "known to give broken replies"; // never offered, but a typed name is taken
    }
    if (p.warn >= 2) {
        return p.name == "turbo_plus" ? "fastest, expect some worse replies" : "faster, quality not checked";
    }
    if (p.warn == 1) {
        return "small quality cost";
    }
    if (!p.cpu_step) {
        return "the model's own output, unchanged";
    }
    // v1.2.5: in full, the table's own words (exact_fast now has the small chat memory, so its replies can differ)
    return in_full ? p.shown_as : "like exact, faster on the processor";
}

// a row of a list or of a help page: `lead` (option or name), then the words, which go on under themselves when
// they are too long for one line. `outer` = columns the caller puts in front of the row
std::string hanging(const std::string & lead, const std::string & words, size_t outer) {
    return wrap(words, std::string(outer, ' ') + lead, outer + lead.size()).substr(outer);
}

std::vector<const aidev_plan::profile_row *> offered_profiles() {
    std::vector<const aidev_plan::profile_row *> v;
    for (const auto & p : aidev_plan::profiles()) {
        if (p.offered) {
            v.push_back(&p);
        }
    }
    return v;
}

std::vector<place_text> offered_places(const pc_facts & pc) {
    const std::vector<place> here = aidev_plan::possible_places(pc);
    std::vector<place_text>  v;
    for (const auto & p : PLACES) {
        if (std::find(here.begin(), here.end(), p.where) != here.end()) {
            v.push_back(p);
        }
    }
    return v;
}

// the key letter of a list: a model, a place, a profile, a chat length
bool is_list(const std::string & key) {
    return key == "M" || key == "W" || key == "P" || key == "C";
}

// the rows behind M, W, P and C, without their numbers. row 1 is entry 0 here and in take_pick()
std::vector<std::string> list_rows(const std::string & key, const pc_facts & pc, const plan_result & plan) {
    std::vector<std::string> rows;
    if (key == "M") {
        for (const auto & m : aidev_plan::models()) {
            const int64_t     left  = aidev_plan::download_left(pc, m);
            const std::string state = left < 0 ? "" : left == 0 ? "downloaded"
                                    : (uint64_t) left < m.file_bytes ? "partly downloaded" : "not downloaded yet";
            rows.push_back(pad(model_label(m), 23) + pad(quality_cell(m), 17) + pad(download_size(m.file_bytes), 10) + state);
        }
    } else if (key == "W") {
        for (const auto & p : offered_places(pc)) {
            rows.push_back(pad(p.title, 42) + p.note);
        }
    } else if (key == "P") {
        for (const auto * p : offered_profiles()) {
            rows.push_back(hanging(pad(p->name, 14), profile_words(*p, true), 5)); // 5: "  2  " of list_text()
        }
    } else {
        // what a longer chat takes with the setup that would start now: its precision, on the card or in RAM
        const setup * now  = plan.recommended >= 0 ? &plan.setups[(size_t) plan.recommended] : nullptr;
        const int     bits = now != nullptr ? now->chat_bits : USUAL_CHAT_BITS;
        const bool    card = now != nullptr && on_card(*now);
        for (const int size : CONTEXT_SIZES) {
            rows.push_back(pad(aidev_plan::context_text(size), 8) + pad(context_words(size), 22) +
                           (size == aidev_plan::DEFAULT_CONTEXT ? "the usual size"
                                                                : "takes about " + chat_gb(size, 1, bits, card) + " of memory"));
        }
    }
    return rows;
}

std::string list_text(const std::string & key, const pc_facts & pc, const plan_result & plan) {
    std::string s = key + "   " + (key == "M" ? "Which AI model?"
                                 : key == "W" ? "Where should it run?"
                                 : key == "P" ? "Quality against speed"
                                              : "How much of a chat should it remember?") + "\n";
    s += "  0  Let aidevgen pick (just press Enter)\n";
    int n = 0;
    for (const auto & row : list_rows(key, pc, plan)) {
        s += rtrim("  " + std::to_string(++n) + "  " + row) + "\n";
    }
    return s + "\nType a number and press Enter.";
}

// puts row n (0 = let aidevgen pick) of the list behind `key` into `choice`; n was checked by the caller
void take_pick(const std::string & key, int n, const pc_facts & pc, user_choice & choice) {
    if (key == "M") {
        choice.model = n == 0 ? "" : aidev_plan::models()[n - 1].id;
    } else if (key == "W") {
        choice.where = n == 0 ? place::any : offered_places(pc)[n - 1].where;
    } else if (key == "P") {
        choice.profile = n == 0 ? "" : offered_profiles()[n - 1]->name;
    } else {
        choice.context      = n == 0 ? 0 : CONTEXT_SIZES[n - 1];
        choice.context_auto = false; // a length was picked (or "let aidevgen pick", as with no option)
    }
}

// the three blocks of --dothemath as indexes into plan.setups
struct table_blocks {
    int              best = -1;    // the recommended setup
    std::vector<int> others;       // the other models, best quality first
    std::vector<int> without_card; // on the processor, when others can use the card; fastest first
    std::vector<int> untested;     // v1.2.7: card types never run by us and not measured here, in the plan's order
};

table_blocks blocks_of(const plan_result & plan) {
    table_blocks t;
    const auto & all = plan.setups;
    if (plan.recommended >= 0 && plan.recommended < (int) all.size()) {
        t.best = plan.recommended;
    }
    // v1.2.7: a row of an untested card type in its own block does not make the processor's rows "without the card"
    const bool card = (t.best >= 0 && on_card(all[t.best])) ||
                      std::any_of(all.begin(), all.end(), [](const setup & s) { return on_card(s) && !no_speed_kind(s); });

    std::vector<std::string> on_card_already; // a model is listed once on the card: gpu or hybrid, the better one
    if (t.best >= 0 && on_card(all[t.best]) && !no_speed_kind(all[t.best])) {
        on_card_already.push_back(all[t.best].model);
    }
    // v1.2.7: and once for each untested card library
    std::vector<std::pair<std::string, std::string>> untested_already;
    if (t.best >= 0 && no_speed_kind(all[t.best])) {
        untested_already.emplace_back(all[t.best].model, all[t.best].backend);
    }
    for (int i = 0; i < (int) all.size(); ++i) {
        if (i == t.best) {
            continue;
        }
        if (no_speed_kind(all[i])) {
            const std::pair<std::string, std::string> key(all[i].model, all[i].backend);
            if (std::find(untested_already.begin(), untested_already.end(), key) == untested_already.end()) {
                untested_already.push_back(key);
                t.untested.push_back(i);
            }
            continue;
        }
        if (!on_card(all[i])) {
            (card ? t.without_card : t.others).push_back(i);
        } else if (std::find(on_card_already.begin(), on_card_already.end(), all[i].model) == on_card_already.end()) {
            on_card_already.push_back(all[i].model); // the plan has the better one first
            t.others.push_back(i);
        }
    }

    const auto loss = [&](int i) {
        const aidev_plan::model_row * m = aidev_plan::find_model(all[i].model);
        return m != nullptr ? std::atof(m->kl_exact.c_str()) : 1e9;
    };
    std::stable_sort(t.others.begin(), t.others.end(), [&](int a, int b) {
        return all[a].ans != all[b].ans ? all[a].ans < all[b].ans : loss(a) < loss(b);
    });
    return t;
}

// a typed number; the length limit keeps it far from overflow
bool parse_number(const std::string & s, int & n) {
    if (s.empty() || s.size() > 4) {
        return false;
    }
    n = 0;
    for (const char c : s) {
        if (c < '0' || c > '9') {
            return false;
        }
        n = n * 10 + (c - '0');
    }
    return true;
}

// spaces (and a stray '\r') are dropped and letters are upper case: "t 3" is "T3"
std::string typed(const std::string & line) {
    std::string s;
    for (const char c : line) {
        if (!std::isspace((unsigned char) c)) {
            s += (char) std::toupper((unsigned char) c);
        }
    }
    return s;
}

//
// the help pages
//

// every page of `--help <name>`; --details shares the page of --dothemath, --no-browser and --port that of --json.
// a new page goes at the end, so that a mistyped name finds the page it found before
const char * const TOPICS[] = {
    "model", "where", "profile", "context", "chats", "threads", "benchmark", "dothemath", "details",
    "json", "no-browser", "port", "help", "exact", "force", "redetect", "chat-bits",
    "chat-store", "chat-store-size", "self-measure", // v1.2.6
    "library", // v1.2.7
};
// the pages that `--help help` names in the line of v1.2.5; the later ones have a line of their own
constexpr size_t FIRST_TOPICS = 17;
// v1.2.7: the line of v1.2.6 ends here; the page of v1.2.7 has its own
constexpr size_t LATER_TOPICS = 20;

// one layout for all pages: the option and what it does, its values, then the facts ("Left out:", "Example:")
std::string help_page(const std::string & first, const std::vector<std::string> & values,
                      const std::vector<std::pair<std::string, std::string>> & facts) {
    std::string s = first + "\n\n";
    for (const auto & v : values) {
        s += "  " + v + "\n";
    }
    s += values.empty() ? "" : "\n";
    for (const auto & f : facts) {
        s += wrap(f.second, "  " + pad(f.first, 12), 14) + "\n";
    }
    return s;
}

std::string model_page() {
    std::vector<std::string> values;
    std::string              asked; // the models that are never picked by themselves
    for (const auto & m : aidev_plan::models()) {
        values.push_back(pad(aidev_plan::model_option(m.id), 21) + pad(model_label(m, true), 22) + pad(quality_cell(m), 17) +
                         pad(download_size(m.file_bytes), 11) + "exact " + m.kl_exact);
        if (!m.auto_pick) {
            asked += " " + m.name + " only when you ask for it.";
        }
    }
    return help_page("--model NAME     which AI model runs", values, {
        { "Left out:", "aidevgen picks the model for this PC." + asked },
        { "Size:", "the download on the first start; after that it is reused." },
        { "The number:", "difference from the original model. Smaller is better." },
        { "Example:", "aidevgen --model kiwi" },
    });
}

std::string where_page() {
    std::vector<std::string> values;
    for (const auto & p : PLACES) {
        values.push_back(pad(aidev_plan::place_option(p.where), 19) + p.help);
    }
    return help_page("--where PLACE     where the AI model runs", values, {
        { "Left out:", "aidevgen picks for this PC: the graphics card when it helps, else the processor." },
        { "hybrid:", "fastest when the model is bigger than the card." },
        { "gpu:", "a model that is bigger than the card runs as hybrid. aidevgen says so." },
        { "No card:", "gpu and hybrid run on the processor then. aidevgen says so." },
        { "Example:", "aidevgen --model kiwi --where cpu" },
    });
}

std::string profile_page() {
    std::vector<std::string> values;
    for (const auto * p : offered_profiles()) {
        values.push_back(hanging(pad("--profile " + p->name, 25), profile_words(*p, true), 2)); // 2: help_page()
    }
    std::string cost;
    for (const auto & m : aidev_plan::models()) {
        cost += (cost.empty() ? "" : ", ") + m.name + " " + m.kl_exact + " and " + m.kl_balanced;
    }
    return help_page("--profile NAME     quality against speed", values, {
        // recommended_profile() and make_plan() in aidev-plan-rules.cpp
        { "Left out:", "exact when an NVIDIA graphics card does the work, else balanced. A long chat can get balanced there too, when "
                       "exact has too little room for it." },
        { "The cost:", "difference from the original model with exact and with balanced. Smaller is better.\n" + cost + "." },
        { "Example:", "aidevgen --model kiwi --profile balanced" },
    });
}

std::string context_page() {
    std::vector<std::string> values;
    for (const int size : CONTEXT_SIZES) {
        values.push_back(rtrim(pad("--context " + aidev_plan::context_text(size), 19) + pad(context_words(size), 22) +
                               pad(chat_gb(size, 1, USUAL_CHAT_BITS, false), 10) +
                               (size == aidev_plan::DEFAULT_CONTEXT ? "the usual size" : "")));
    }
    values.push_back(pad("--context auto", 19) + "the longest chat that fits at full speed on this PC");
    return help_page("--context SIZE     how much of one chat the AI keeps in mind", values, {
        { "Left out:", aidev_plan::context_text(aidev_plan::DEFAULT_CONTEXT) + "." },
        { "Size:", "k means 1024 tokens; a token is a piece of a word. A plain number of tokens works too.\n"
                   "The largest is " + aidev_plan::context_text(aidev_plan::MAX_CONTEXT) + "." },
        { "auto:", "every setup gets the longest chat, from " + aidev_plan::context_text(aidev_plan::DEFAULT_CONTEXT) +
                   " to " + aidev_plan::context_text(aidev_plan::MAX_CONTEXT) + ", that fits at full speed on this PC. "
                   "aidevgen --dothemath shows that length in the column longest chat." },
        { "Memory:", "a longer chat takes memory where the model runs: on the graphics card, or in the PC's memory "
                     "when the processor does the work. The GB are estimates for one chat." },
        // chat_memory_mib per 8192 tokens: 16 bit 200 (RAM) and 205 (card) against the 76 shown, about 2.6 times
        { "Chat bits:", "the GB above are for the usual 4 bit chat memory in the PC's memory; a graphics card takes "
                        "somewhat more. --profile exact keeps 16 bit and takes about 2.6 times as much as shown. See "
                        "aidevgen --help chat-bits." },
        { "Above " + aidev_plan::context_text(MEASURED_CONTEXT) + ":",
          "the quality and speed of chats longer than " + aidev_plan::context_text(MEASURED_CONTEXT) +
          " were not measured by us." },
        { "Reading:", "a long text is read far more slowly on the processor than on a graphics card. A text that "
                      "fills a 64k chat takes minutes there before the reply starts." },
        { "Chats:", "with --chats N every chat gets this size." },
        { "Full chat:", "aidevgen says so. Start a new chat, or start aidevgen with a larger --context." },
        { "Example:", "aidevgen --model kiwi --context 64k" },
    });
}

std::string chat_bits_page() {
    return help_page("--chat-bits N     how finely the chat memory is stored: 4, 8 or 16 bits", {
        pad("--chat-bits 4", 19) + "the smallest chat memory",
        pad("--chat-bits 8", 19) + "in between",
        pad("--chat-bits 16", 19) + "the largest chat memory; earlier versions always used it",
    }, {
        // the default: the profile table (aidev-profiles.inc, chat_bits_of)
        { "Left out:", "4 for every profile except exact, which keeps 16." },
        // sizes measured at 4, 8 and 16 bit: 100, 140, 205 MiB per 8192 tokens on the card, 76, 119, 200 in RAM
        { "Gives:", "less memory for the same chat (4: about half of 16 or less), so a longer chat fits." },
        { "Costs:", "with 4 or 8 a graphics card is a little slower, and replies can be worded differently.\n"
                    "We measured no loss of quality." },
        { "exact:", "with 4 or 8 its replies can differ from the model's own output." },
        // 4 and 8 bit were never run on an AMD or Intel card. V126_VULKAN_4BIT off: 16 is kept on a card that is not
        // NVIDIA. on: it gets the profile's precision, as run on one NVIDIA card through Vulkan
        { "Not NVIDIA:", aidev_plan::defaults_in_use().vulkan_4bit
              ? "a graphics card of another make gets the same default. That was tested on one\n"
                "NVIDIA card driven through Vulkan, not on an AMD or Intel card."
              : "a graphics card of another make keeps 16." },
        // v1.2.7: 4 and 8 bit were never run through these libraries (keeps_16_bit in aidev-plan-place.cpp)
        { "Library:", "a card used through AMD ROCm, Intel SYCL, Apple Metal, OpenCL or OpenVINO keeps 16\n"
                      "unless you type a value." },
        { "Example:", "aidevgen --model kiwi --chat-bits 16" },
    });
}

// v1.2.7: one row for each name of the plan's own list
std::string library_page() {
    std::vector<std::string> values;
    for (const auto & name : aidev_plan::libraries()) {
        const std::string what = name == "CUDA"     ? "NVIDIA cards, through NVIDIA CUDA"
                               : name == "Vulkan"   ? "cards of most makers, through Vulkan"
                               : name == "ROCm"     ? "AMD cards, through AMD ROCm"
                               : name == "SYCL"     ? "Intel cards, through Intel SYCL"
                               : name == "Metal"    ? "Apple chips, through Apple Metal"
                               : name == "OpenCL"   ? "Snapdragon chips and some others, through OpenCL"
                               : name == "OpenVINO" ? "Intel chips, through Intel OpenVINO"
                                                    : "cards through " + name;
        values.push_back(pad("--library " + aidev_plan::library_option(name), 21) + what);
    }
    return help_page("--library NAME     only the graphics cards of one card library", values, {
        { "Left out:", "aidevgen picks for this PC. It does not pick an untested card type by itself until this PC has "
                       "measured it." },
        { "What:", "a card library is the software through which aidevgen computes on a graphics card. Which of these "
                   "work depends on the aidevgen download you have." },
        { "Untested:", "a card type marked \"untested card type\" was never run with aidevgen by us, so it has no "
                       "speed estimate." },
        { "Measure:", "aidevgen --benchmark with the same choices measures it on this PC." },
        { "No card:", "with no card for the library, the processor does the work. aidevgen says so." },
        { "OpenVINO:", "an OpenVINO card is used only with --library openvino." },
        { "Example:", "aidevgen --model mango --where gpu --library metal" },
    });
}

std::string chats_page() {
    return help_page("--chats N     N chats at the same time", {
        "N     a whole number from 1 to " + std::to_string(aidev_plan::MAX_WORDS_PER_STEP),
        "auto  2 when this PC has the memory for a second chat and stays as fast with it, else 1", // v1.2.6
    }, {
        { "Left out:", "1." },
        { "Speed:", "the chats share the speed of this PC." },
        { "Memory:", "every chat needs memory of its own. See aidevgen --help context." },
        { "Example:", "aidevgen --model kiwi --chats 2" },
    });
}

// v1.2.6
std::string chat_store_page() {
    return help_page("--chat-store FOLDER     where finished chats are kept on the drive", {
        pad("--chat-store FOLDER", 21) + "keeps them in this folder; it is made when it is not there",
        pad("--chat-store off", 21) + "keeps nothing on the drive",
    }, {
        { "Left out:", "the folder chats, next to the files of the AI model that runs. aidevgen shows the full path when "
                       "it starts, and so does aidevgen --dothemath." },
        { "What for:", "a chat whose reply is finished is written to the drive, so its memory is free for another chat. "
                       "When you go on with it, it is loaded. That is much faster than reading the whole chat again." },
        { "Size:", "see aidevgen --help chat-store-size." },
        { "Private:", "the files hold what was said in your chats. To remove them all, close aidevgen and delete the folder." },
        { "Example:", "aidevgen --model kiwi --chat-store off" },
    });
}

std::string chat_store_size_page() {
    // decimal GB, as file managers show the files
    const auto file = [](int tokens) { return download_size(chat_file_bytes(tokens, USUAL_CHAT_BITS)); };
    return help_page("--chat-store-size N     the most drive space for finished chats", {
        pad("--chat-store-size 20g", 25) + "20 GB",
        pad("--chat-store-size 500m", 25) + "500 MB",
    }, {
        // chat_store_limit() in launcher-options.cpp
        { "Left out:", "what is free on that drive at the start, less 16 GB or a tenth of the drive, whichever is more." },
        { "One chat:", "about " + file(8 * 1024) + " for a full 8k chat and " + file(64 * 1024) + " for a full 64k chat, with the "
                       "usual 4 bit chat memory. These are estimates." },
        { "Full:", "aidevgen deletes no chat by itself. A chat that finds no room is not written; it is read again when you "
                   "go on with it. That is slower, and nothing is lost." },
        { "Folder:", "see aidevgen --help chat-store." },
        { "Example:", "aidevgen --model kiwi --chat-store-size 20g" },
    });
}

std::string self_measure_page() {
    return help_page("--self-measure     with --json: runs the short speed check at a first start too", {}, {
        { "Left out:", "with --json a first start runs no speed check, so that an app does not have to wait for it." },
        { "What for:", "the speeds that aidevgen shows are then corrected by what this PC really does." },
        { "Without:", "without --json the check runs by itself, so the option changes nothing there." },
        { "Example:", "aidevgen --model kiwi --self-measure --no-browser --json" },
    });
}

std::string threads_page() {
    return help_page("--threads N     use N processor threads", {
        "N     a whole number from 1 to 256",
    }, {
        { "Left out:", "aidevgen picks the number for this PC." },
        { "Speed:", "more threads are not always faster. --benchmark measures it." },
        { "Example:", "aidevgen --model kiwi --where cpu --threads 8" },
    });
}

std::string benchmark_page() {
    return help_page("--benchmark     measure the real speed, write a report, then stop", {}, {
        { "Left out:", "aidevgen starts the AI model for a chat." },
        { "The test:", "starts the AI model, gives it a few test questions and shows the tokens a second." },
        { "Report:", "aidevgen-benchmark.txt, next to aidevgen." },
        { "The model:", "the one aidevgen picks, or the one you name with --model, --where and --profile." },
        { "Example:", "aidevgen --model kiwi --benchmark" },
    });
}

std::string dothemath_page() {
    return help_page("--dothemath     shows every choice for this PC, with its speed", {
        "--dothemath               every AI model, what it uses and about how fast it is here",
        "--dothemath --details     the same with the technical reasons, the memory numbers and the commands",
    }, {
        { "Left out:", "aidevgen shows only the best setup for this PC." },
        { "Speed:", "the speeds are estimates. A token is a piece of a word." },
        { "Then:", "type a number to start that one, or T and a number to measure its real speed first." },
        { "Fewer rows:", "together with --model, --where or --profile it shows only what matches." },
        { "Example:", "aidevgen --dothemath --details" },
    });
}

std::string json_page() {
    return help_page("--json     for apps: answers as data, one line per event; never asks a question", {
        "--json           every line is one JSON object; no screen, and the chat page is not opened",
        "--no-browser     does not open the chat page",
        "--port N         uses this port for the chat API, from 1024 to 65535",
    }, {
        { "Left out:", "aidevgen opens the chat page and takes the first free port from 8080 to 8089." },
        { "Events:", "plan, download, starting, retry, ready, speed, warning, error, stopped.\n"
                     "The last line is always stopped. --benchmark adds benchmark.\n"
                     "--dothemath gives one line: choices." },
        { "Address:", "the event ready names the address of the chat API." },
        { "Port:", "when the port given with --port is taken, aidevgen stops. It never tries another one." },
        { "Browser:", "the environment variable AIDEVGEN_NO_BROWSER=1 does the same as --no-browser." },
        { "Log:", "aidevgen-log.txt is written as always." },
        { "Exit codes:", "0 = fine\n"
                         "1 = another error\n"
                         "2 = wrong option, name or value\n"
                         "3 = cannot run: no room on the drive\n"
                         "4 = the download failed\n"
                         "5 = the AI model did not start, every try failed\n"
                         "6 = the port given with --port is taken" },
        { "Example:", "aidevgen --model kiwi --where cpu --port 8090 --no-browser --json" },
    });
}

std::string help_help_page() {
    std::string pages; // the line of v1.2.5
    std::string later;
    std::string cards; // v1.2.7
    for (size_t i = 0; i < sizeof(TOPICS) / sizeof(TOPICS[0]); ++i) {
        std::string & line = i < FIRST_TOPICS ? pages : i < LATER_TOPICS ? later : cards;
        line += (line.empty() ? "" : ", ") + std::string(TOPICS[i]);
    }
    return help_page("--help     shows all options", {
        "--help          all options on one page",
        "--help NAME     the page of one option",
    }, {
        { "Left out:", "aidevgen starts." },
        { "Cards:", cards + "." },
        { "New pages:", later + "." },
        { "Pages:", pages + "." },
        { "Example:", "aidevgen --help model" },
    });
}

std::string exact_page() {
    return help_page("--exact     the older way to write --profile exact", {}, {
        { "Left out:", "aidevgen picks the profile. See aidevgen --help profile." },
        { "Example:", "aidevgen --model kiwi --exact" },
    });
}

std::string force_page() {
    std::vector<std::string> values;
    for (const auto & name : force_names()) {
        values.push_back("--force " + name);
    }
    return help_page("--force <plan>     an older option: starts one fixed setup", values, {
        { "Left out:", "aidevgen picks the setup for this PC." },
        { "Alone:", "it goes with none of --model, --where, --profile, --context, --chats and --dothemath." },
        { "Better:", "choose with --model and --where." },
        { "Example:", "aidevgen --force " + force_names().front() },
    });
}

std::string redetect_page() {
    return help_page("--redetect     an older option: checks this PC again", {}, {
        { "Left out:", "the same: every start checks this PC." },
        { "Example:", "aidevgen --redetect" },
    });
}

// small letters, without the dashes in front: "--Model" is "model"
std::string topic_word(const std::string & text) {
    std::string s = text.substr(std::min(text.find_first_not_of('-'), text.size()));
    for (auto & c : s) {
        c = (char) std::tolower((unsigned char) c);
    }
    return s;
}

// single-letter slips between two words: a wrong, missing or extra letter, or two swapped neighbours
size_t slips(const std::string & a, const std::string & b) {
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

} // namespace

std::string help_text_from(const std::vector<option_row> & rows) {
    // the four choices are explained from the tables, everything else from its own row. a row that is in none of
    // the known places still shows up, under MORE OPTIONS
    bool        model = false, where = false, profile = false, context = false, math = false, help = false;
    std::string more, apps, older;
    for (const auto & r : rows) {
        const std::string word = r.value.empty() ? r.name : r.name + " " + r.value;
        const std::string line = wrap(r.help, "  " + pad(word, 21), 23) + "\n";
        if (r.name == "--model") {
            model = true;
        } else if (r.name == "--where") {
            where = true;
        } else if (r.name == "--profile") {
            profile = true;
        } else if (r.name == "--context") {
            context = true;
        } else if (r.name == "--dothemath") {
            math = true;
        } else if (r.name == "--help") {
            help = true;
        } else if (r.group == "Apps") {
            apps += line;
        } else if (r.group == "Older") {
            older += (older.empty() ? "" : "     ") + word; // each has its help page
        } else {
            more += line;
        }
    }

    std::string s = "aidevgen runs an AI model on this PC and opens a chat page in the browser.\n";
    s += "\nSTART\n";
    s += "  aidevgen                    picks the best setup for this PC and shows it. Enter starts it.\n";
    if (math) {
        s += "  aidevgen --dothemath        shows every choice for this PC, with its speed.\n";
    }
    s += "  aidevgen --model kiwi       starts Kiwi at once, no questions.\n";

    s += "\nYOU CAN CHOOSE FOUR THINGS (leave any out and aidevgen picks it)\n";
    if (model) {
        s += "\n1. The AI model\n";
        for (const auto & m : aidev_plan::models()) {
            s += "  " + pad(aidev_plan::model_option(m.id), 21) + pad(model_label(m), 22) + pad(quality_cell(m), 17) +
                 download_size(m.file_bytes) + (m.auto_pick ? "" : "   only if you ask for it") + "\n";
        }
    }
    if (where) {
        s += "\n2. Where it runs\n";
        for (const auto & p : PLACES) {
            s += "  " + pad(aidev_plan::place_option(p.where), 21) + p.help + "\n";
        }
    }
    if (profile) {
        s += "\n3. Quality against speed\n";
        std::string rest; // the profiles without a passed quality check share one row
        for (const auto * p : offered_profiles()) {
            if (p->warn >= 2) {
                rest += (rest.empty() ? "" : " | ") + p->name;
            } else {
                s += "  " + pad("--profile " + p->name, 25) + profile_words(*p, false) + "\n";
            }
        }
        s += rest.empty() ? "" : "  --profile " + rest + "      faster, quality not checked\n";
    }
    if (context) {
        s += "\n4. How much of a chat it remembers\n";
        std::string longer;
        for (size_t i = 0; i < MAIN_HELP_SIZES; ++i) {
            const int size = CONTEXT_SIZES[i];
            if (size != aidev_plan::DEFAULT_CONTEXT) {
                longer += (longer.empty() ? "" : " | ") + aidev_plan::context_text(size);
            }
        }
        s += "  " + pad("--context " + aidev_plan::context_text(aidev_plan::DEFAULT_CONTEXT), 21) +
             context_words(aidev_plan::DEFAULT_CONTEXT) + " of one chat; the usual size\n";
        s += "  --context " + longer + "      longer chats; they need more memory\n";
    }

    s += more.empty() ? "" : "\nMORE OPTIONS\n" + more;
    s += apps.empty() ? "" : "\nFOR APPS\n" + apps;
    if (help) {
        s += "\nHELP ON ONE OPTION\n";
        s += "  aidevgen --help model  (also: where, profile, context, chats, threads, benchmark, dothemath, json)\n";
    }

    s += "\nEXAMPLES\n";
    s += "  aidevgen --model kiwi\n";
    s += "  aidevgen --model durian --where cpu --profile balanced\n";
    s += "  aidevgen --model kiwi --where cpu --profile balanced --context 64k\n";
    s += "  aidevgen --model kiwi --where cpu --port 8090 --no-browser --json\n";

    s += older.empty() ? "" : "\nOLDER OPTIONS (still work)\n  " + older + "\n";

    s += "\nGOOD TO KNOW\n";
    s += "  The model does not have to fit in memory. Memory size decides how fast it runs.\n";
    s += "  Keep the aidevgen window open while you chat; closing it stops the AI.\n";
    s += "  The chat page opens at http://127.0.0.1:8080\n";
    return s;
}

std::string help_text_v2() {
    return help_text_from(launcher_options());
}

std::string help_topic_text(const std::string & topic) {
    const std::string t = topic_word(topic);
    if (t == "model") {
        return model_page();
    }
    if (t == "where") {
        return where_page();
    }
    if (t == "profile") {
        return profile_page();
    }
    if (t == "context") {
        return context_page();
    }
    if (t == "chats") {
        return chats_page();
    }
    if (t == "threads") {
        return threads_page();
    }
    if (t == "benchmark") {
        return benchmark_page();
    }
    if (t == "dothemath" || t == "details") {
        return dothemath_page();
    }
    if (t == "json" || t == "no-browser" || t == "port") {
        return json_page();
    }
    if (t == "help") {
        return help_help_page();
    }
    if (t == "exact") {
        return exact_page();
    }
    if (t == "force") {
        return force_page();
    }
    if (t == "redetect") {
        return redetect_page();
    }
    if (t == "chat-bits") {
        return chat_bits_page();
    }
    if (t == "chat-store") {
        return chat_store_page();
    }
    if (t == "chat-store-size") {
        return chat_store_size_page();
    }
    if (t == "self-measure") {
        return self_measure_page();
    }
    if (t == "library") {
        return library_page();
    }
    return "";
}

std::string closest_help_topic(const std::string & typed) {
    const std::string word = topic_word(typed);
    if (word.empty() || word.size() > 32) {
        return "";
    }
    // a short word is one slip away from many others, so only one slip counts there
    const size_t limit = word.size() <= 4 ? 1 : 2;
    size_t       best  = limit + 1;
    std::string  name;
    for (const char * t : TOPICS) {
        const size_t n = slips(word, t);
        if (n < best) {
            best = n;
            name = t;
        }
    }
    return name;
}

std::string facts_text(const pc_facts & pc) {
    std::vector<std::string> facts;
    if (pc.ram_total > 0) {
        facts.push_back(std::to_string(aidev_plan::ram_size_gb(pc.ram_total)) + " GB memory");
    }
    if (pc.cores > 0) {
        facts.push_back(std::to_string(pc.cores) + "-core processor");
    }

    // an older card is not used through one part of aidevgen and is used through another: it has two entries
    // then, and is named once, by the one that works
    std::vector<aidev_plan::card_fact> cards;
    // v1.2.7: a card type that aidevgen never ran has a line of its own, so the first line stays as it was
    std::vector<aidev_plan::card_fact> untested;
    for (const auto & c : pc.cards) {
        const bool tested          = aidev_plan::card_tested(c);
        const bool works_elsewhere = !c.usable && std::any_of(pc.cards.begin(), pc.cards.end(),
            [&](const aidev_plan::card_fact & o) {
                return o.usable && o.backend != c.backend && card_name(o) == card_name(c) &&
                       (!tested || aidev_plan::card_tested(o));
            });
        if (!works_elsewhere) {
            (tested ? cards : untested).push_back(c);
        }
    }

    // "no card" is said only when the check really ran
    if (!cards.empty()) {
        std::string list = cards.size() == 1 ? "graphics card " : "graphics cards ";
        for (size_t i = 0; i < cards.size(); ++i) {
            const auto &      c    = cards[i];
            const std::string size = c.mem_total > 0 ? card_size(c.mem_total) : "";
            const std::string note = size + (size.empty() || c.usable ? "" : ", ") + (c.usable ? "" : "not used");
            list += (i > 0 ? ", " : "") + card_name(c) + (note.empty() ? "" : " (" + note + ")");
        }
        facts.push_back(list);
    } else if (pc.card_probe == aidev_plan::probe_state::ok && untested.empty()) {
        facts.push_back("no graphics card");
    }

    std::string all;
    for (size_t i = 0; i < facts.size(); ++i) {
        all += (i > 0 ? ", " : "") + facts[i];
    }
    std::string s = wrap(all, "Your PC: ", 9);
    for (const auto & c : untested) { // v1.2.7
        s += "\n" + wrap(untested_card_line(c), "", 2);
    }

    if (!pc.card_message.empty()) {
        s += "\n" + wrap(plain(pc.card_message));
    } else if (pc.card_probe == aidev_plan::probe_state::failed || pc.card_probe == aidev_plan::probe_state::timed_out) {
        s += "\nCould not check the graphics card.";
    }
    cards.insert(cards.end(), untested.begin(), untested.end()); // v1.2.7
    for (const auto & c : cards) {
        if (!c.usable && !c.why_not.empty()) {
            s += "\n" + wrap(card_name(c) + " is not used: " + plain(c.why_not));
        }
    }
    return s;
}

std::string setup_title(const setup & s) {
    return model_name_of(s) + " on " + place_words(s) + ", profile " + s.profile;
}

std::string changed_place_text(const setup & s) {
    if (!s.changed_where) {
        return "";
    }
    if (s.shared_card && on_card(s)) { // v1.2.7: nothing is behind such a card
        return "The card shares the RAM, so the whole model is on the card.";
    }
    return on_card(s) ? model_name_of(s) + " needs more than the graphics card has free, so the PC's memory works behind it."
                      : "No graphics card can be used for this, so the processor does the work.";
}

std::string answer_text(const setup & s) {
    if (s.ans == answer::full_speed) {
        return "";
    }
    std::string out = answer_sentence(s.ans);
    if (s.ans == answer::cannot_run) {
        const aidev_plan::model_row * m = aidev_plan::find_model(s.model);
        std::string todo = "Free space on the drive";
        if (m != nullptr) {
            // rounded up, so that this much is really enough. a part of a file that is there already does not count
            const uint64_t need = s.to_download > 0 ? (uint64_t) s.to_download : m->file_bytes;
            todo += " (" + m->name + " needs " + download_size((need + 99999999) / 100000000 * 100000000) + ")";
        }
        out += "\n" + wrap(todo + ", then start again.");
        if (!s.next.empty()) {
            out += "\nOr type:  " + plain(s.next);
        }
        return out;
    }
    if (!s.next.empty()) {
        out += "\nFaster on this PC:  " + plain(s.next);
    }
    return out;
}

std::string card_library_words(const std::string & backend) {
    return backend == "CUDA"     ? "NVIDIA CUDA"
         : backend == "ROCm"     ? "AMD ROCm"
         : backend == "SYCL"     ? "Intel SYCL"
         : backend == "Metal"    ? "Apple Metal"
         : backend == "OpenVINO" ? "Intel OpenVINO"
                                 : plain(backend); // "Vulkan", "OpenCL"
}

std::string card_start_text(const setup & s, bool goes_on, const std::string & missing) {
    if (!missing.empty() && s.where == place::cpu) {
        return wrap(missing);
    }
    if (!s.untested_card) {
        return "";
    }
    std::string t = "Untested card type (" + card_library_words(s.backend) + "): aidevgen was never run on it by us.";
    if (goes_on) {
        t += " If it does not start, aidevgen goes on with the processor.";
    }
    if (s.shared_card) {
        t += " The card shares the RAM, so the whole model is on the card.";
    }
    return wrap(t);
}

std::string library_missing_text(const user_choice & asked, const pc_facts & pc, const plan_result & plan) {
    if (asked.library.empty() || asked.where == place::cpu ||
        std::any_of(plan.setups.begin(), plan.setups.end(),
                    [&asked](const setup & s) { return on_card(s) && s.backend == asked.library; })) {
        return "";
    }
    const std::string words = card_library_words(asked.library);
    // the cards of that library that work: none = the line of a PC without a card, with the library's name
    const aidev_plan::model_row * m     = asked.model.empty() ? nullptr : aidev_plan::find_model(asked.model);
    bool                          found = false;
    bool                          can   = false; // one of them computes this model
    std::string                   why;
    for (const auto & c : pc.cards) {
        if (c.usable && c.backend == asked.library) {
            const std::string no = m != nullptr ? aidev_plan::card_cannot_run(c, *m) : "";
            found = true;
            can   = can || no.empty();
            why   = no.empty() ? why : no;
        }
    }
    if (!found) {
        return "No " + words + " graphics card can be used for this, so the processor does the work.";
    }
    if (!can) {
        return why; // the plan's own sentence: it ends with "so it runs on the processor here"
    }
    return "The " + words + " graphics card has too little memory for this, so the processor does the work.";
}

std::string start_text(const setup & s) {
    std::string speed = "There is no speed estimate for this setup.";
    if (s.est_tok_s > 0 && !no_speed_kind(s)) {
        const int chats = chats_started(s);
        speed = speed_words(s) + (chats > 1 ? " for all " + std::to_string(chats) + " chats together" : "") + " (estimate).";
        speed[0] = (char) std::toupper((unsigned char) speed[0]);
    }
    std::string out = "Starting " + setup_title(s) + ".";
    for (const std::string & line : { speed + " " + download_text(s), remembers_text(s) }) {
        out += line.empty() ? "" : "\n" + wrap(line);
    }
    return out + (s.chat_store_dir.empty() ? "" : "\n" + chat_store_text(s)); // v1.2.6
}

std::string download_first_text(const setup & s) {
    if (s.to_download <= 0) {
        return "";
    }
    return wrap(model_name_of(s) + (partly_here(s) ?
                " is not fully downloaded yet. The other " + left_size(s) + " are downloaded first, then the speed is measured." :
                " is not downloaded yet. It is downloaded first (" + left_size(s) + "), then the speed is measured."));
}

std::string profile_note_text(const aidev_plan::profile_row & p) {
    return wrap(p.name + ": " + profile_words(p, true) + ". For the model's own output use --profile exact.");
}

std::string chat_over_ram_text(bool card_computes) {
    return wrap(card_computes ? "A full chat of this length needs more memory than this PC has, so it may stop before it is full. "
                                "A smaller --context will not." :
                                "A chat of this length needs more memory than this PC has, so it may not start. A smaller --context will.");
}

std::string chat_nearly_full_text(int used, int limit) {
    return "This chat is nearly full (" + number_text(used) + " of " + number_text(limit) +
           " tokens). Start a new chat soon, or start aidevgen with a larger --context.";
}

// v1.2.6: with several chats open the full one need not be the one a person looks at, so it does not say "this chat"
std::string chat_full_text(int limit) {
    return "A chat is full (" + number_text(limit) + " tokens) and its reply was cut. With several chats open it may not be "
           "the one on screen. Start a new chat there, or start aidevgen with a larger --context.";
}

// "134.7 GB"; "500 MB" below 1 GB
static std::string store_size_words(uint64_t bytes) {
    if (bytes < aidev_plan::GiB) {
        return std::to_string((long long) (bytes / aidev_plan::MiB)) + " MB";
    }
    char buf[32];
    snprintf(buf, sizeof(buf), "%.1f GB", (double) bytes / (double) aidev_plan::GiB);
    return buf;
}

std::string chat_store_text(const setup & s) {
    if (s.chat_store_dir.empty()) {
        return "";
    }
    // the folder on a line of its own and as it is: it is there to be found and copied
    return "Finished chats are kept on the drive, up to " +
           store_size_words((uint64_t) s.chat_store_limit_mb * aidev_plan::MiB) + ", in this folder:\n" + s.chat_store_dir;
}

std::string chat_store_small_text(const setup & s) {
    if (s.chat_store_dir.empty() || !s.chat_store_small) {
        return "";
    }
    return wrap("The drive space for finished chats (" + store_size_words((uint64_t) s.chat_store_limit_mb * aidev_plan::MiB) +
                ") is smaller than one full chat (about " + store_size_words(chat_file_bytes(chat_tokens_kept(s), s.chat_bits)) +
                "), so a long chat is not kept there; free space on the drive, or choose another folder with --chat-store.");
}

bool shows_screen(const cli_request & req, bool console) {
    // only when somebody is there to answer (a script or a test redirects stdin; --json is an app). a model named
    // on the command line starts directly; --dothemath asks to see the list
    return console && !req.json && !req.benchmark && (req.dothemath || req.choice.model.empty());
}

bool starts_at_end_of_input(bool math, const std::string & pending) {
    // only the screen itself may start its recommendation: under the table, a list or a test result nothing does
    return !math && pending.empty();
}

std::string step_down_text(const setup & failed, const setup & next) {
    std::string s = model_name_of(failed) + " did not start on " + place_words(failed) + ". ";
    if (next.model != failed.model) {
        s += "Trying " + model_name_of(next) + " on " + place_words(next) + " now";
    } else if (on_card(next) != on_card(failed)) {
        s += "Trying " + place_words(next) + " now";
    } else if (next.devices.size() < failed.devices.size()) {
        s += "Trying again with only the main graphics card";
    } else if (next.where != failed.where) {
        s += "Trying again with a part of the model in the PC's memory";
    } else if (next.card_cache_mib < failed.card_cache_mib) {
        s += "Trying again with less on the graphics card";
    } else {
        s += "Trying again with less in memory";
    }
    if (next.profile != failed.profile) {
        s += ", profile " + next.profile;
    }
    if (on_card(failed) && !on_card(next) && !failed.untested_card) { // v1.2.7: of an untested card nothing is known
        s += ", which is slower";
    }
    return wrap(s + ".");
}

std::string screen_text(const pc_facts & pc, const plan_result & plan, const std::string & missing, bool mac) {
    std::string out = facts_text(pc) + "\n\n";
    if (plan.recommended < 0 || plan.recommended >= (int) plan.setups.size()) {
        return out + NOTHING + "Let aidevgen pick again with M, W, P or C.\n\n" + KEYS;
    }
    const setup & s      = plan.setups[plan.recommended];
    const auto *  m      = aidev_plan::find_model(s.model);
    const auto    add    = [&out](const std::string & text) {
        out += text.empty() ? "" : wrap(text, "   ", 3) + "\n";
    };

    out += s.ans == answer::cannot_run ? "This one cannot run yet:\n" : "Best for your PC:\n";
    out += flow({ m != nullptr ? model_label(*m) : plain(s.model), quality_words(s), speed_words(s),
                  on_card(s) ? "uses the graphics card" : "processor only" }, "   ", "     ", 3) + "\n";
    if (s.ans != answer::full_speed) {
        out += "   " + answer_line(s) + "\n"; // not wrapped, so that its column stays
    }
    add(missing.empty() ? changed_place_text(s) : missing); // v1.2.7: --library without such a card names the library
    if (s.untested_card) {
        add("Untested card type (" + card_library_words(s.backend) + "): never run with aidevgen by us.");
    }
    if (chats_started(s) > 1) {
        add(std::to_string(chats_started(s)) + " chats at the same time. The speed is for all of them together.");
    }
    add(download_text(s));
    add(remembers_text(s));
    if (!s.chat_store_dir.empty() && s.ans != answer::cannot_run) { // v1.2.6
        std::string store = chat_store_text(s);
        store.insert(store.find('\n') + 1, "   "); // not wrapped: a folder is one piece
        out += "   " + store + "\n";
    }
    out += "   Same as typing:  " + short_command(pc, s) + "\n";
    out += "\n" + std::string(KEYS);
    if (mac) { // v1.2.7: a Mac is not called a PC on this screen
        for (const char * words : { "Your PC:", "for your PC:", "for this PC," }) {
            const size_t at = out.find(words);
            if (at != std::string::npos) {
                out.replace(out.find("PC", at), 2, "Mac");
            }
        }
    }
    return out;
}

std::vector<int> table_order(const plan_result & plan) {
    const table_blocks t = blocks_of(plan);
    std::vector<int>   order;
    if (t.best >= 0) {
        order.push_back(t.best);
    }
    order.insert(order.end(), t.others.begin(), t.others.end());
    order.insert(order.end(), t.without_card.begin(), t.without_card.end());
    order.insert(order.end(), t.untested.begin(), t.untested.end()); // v1.2.7
    return order;
}

std::string math_text(const pc_facts & pc, const plan_result & plan, bool ask, bool details, const std::string & missing) {
    std::string out = facts_text(pc) + "\n";
    out += missing.empty() ? "" : wrap(missing) + "\n"; // v1.2.7
    if (plan.setups.empty()) {
        return out + "\n" + NOTHING + "Start aidevgen with no options to let it pick.";
    }
    const setup & any = plan.setups.front(); // the chats are the same in every setup, their length unless --context auto
    const int  any_chats  = chats_started(any);
    // v1.2.6: with --chats auto each setup has its own number of chats
    const bool own_chats  = std::any_of(plan.setups.begin(), plan.setups.end(),
                                        [any_chats](const setup & s) { return chats_started(s) != any_chats; });
    const bool own_length = std::any_of(plan.setups.begin(), plan.setups.end(),
                                        [&any](const setup & s) { return s.context != any.context; });
    if (own_length) {
        out += wrap("Chat length: each setup has its own, the longest that fits at full speed (--context auto).") + "\n";
    } else if (any.context != aidev_plan::DEFAULT_CONTEXT) {
        // the GB are those of the best setup; another one may keep its chat memory elsewhere or in another precision
        const setup & best = plan.recommended >= 0 ? plan.setups[(size_t) plan.recommended] : any;
        const auto    size = [](const setup & s) { return chat_gb(chat_tokens_kept(s), chats_started(s), s.chat_bits, on_card(s)); };
        out += wrap("Chat length: " + aidev_plan::context_text(any.context) + " (" + context_words(any.context) + ")" +
                    (chats_started(best) > 1 ? " for each of " + std::to_string(chats_started(best)) + " chats" : "") + ". It takes about " +
                    size(best) + " of memory" +
                    (any.context > aidev_plan::DEFAULT_CONTEXT ? ", so less is left for speed." : ".")) + "\n";
        for (const int i : table_order(plan)) {
            if (plan.setups[(size_t) i].ans != answer::cannot_run && size(plan.setups[(size_t) i]) != size(best)) {
                out += "That is for the first setup below; others can take more or less.\n";
                break;
            }
        }
    }

    // v1.2.6: the folder for finished chats. with the folder of --chat-store it is the same for every setup
    const setup & first = plan.recommended >= 0 && plan.recommended < (int) plan.setups.size() ?
                          plan.setups[(size_t) plan.recommended] : any;
    if (!first.chat_store_dir.empty()) {
        out += chat_store_text(first) + "\n";
        if (std::any_of(plan.setups.begin(), plan.setups.end(),
                        [&first](const setup & s) { return s.chat_store_dir != first.chat_store_dir; })) {
            out += "That is for the first setup below; every AI model has a folder of its own.\n";
        }
    }

    const std::string indent(5, ' ');
    // what stands under a row: a full chat and reading, that it is slower, a place that had to change, what a
    // short card gave up, and what may stop the start
    const auto notes = [&](const setup & s) {
        std::string t;
        const auto  note = [&](const std::string & text) {
            t += text.empty() ? "" : wrap(text, indent, indent.size()) + "\n";
        };
        note(speed_mark(s));
        if (s.untested_card && !no_speed_kind(s)) { // v1.2.7: measured here, so it stands among the others
            note("Untested card type (" + card_library_words(s.backend) + ").");
        }
        if (own_chats && chats_started(s) > 1) {
            note(std::to_string(chats_started(s)) + " chats at the same time. The speed is for all of them together.");
        }
        note(looks_back_text(s));
        note(full_chat_text(s));
        if (s.ans != answer::full_speed) {
            t += indent + answer_line(s) + "\n";
        }
        if (s.changed_where && (missing.empty() || on_card(s))) { // v1.2.7: `missing` is said once, above
            note(changed_place_text(s));
        }
        note(gave_up_text(s));
        if (s.fits_at_4_bit) {
            note("With --chat-bits 4 a " + chat_size(s.context) + " chat fits here.");
        }
        if (s.chat_over_ram) {
            note(s.where == place::cpu ? "May not start: the chat alone needs more memory than this PC has." :
                                         "May stop before the chat is full: a full chat needs more memory than this PC has.");
        }
        if (s.low_page_file) {
            note("Warning: Windows may refuse the memory this needs, because its page file is small.");
        }
        return t;
    };
    // --details: the technical reason, the memory numbers and the full command
    const auto numbers = [&](const setup & s) {
        std::string t;
        if (!details) {
            return t;
        }
        const auto gb = [](uint64_t bytes) {
            char buf[32];
            snprintf(buf, sizeof(buf), "%.1f GB", (double) bytes / (double) aidev_plan::GiB);
            return std::string(buf);
        };
        const auto fact = [&](const char * name, const std::string & text) {
            t += wrap(text, indent + pad(name, 10), indent.size() + 10) + "\n";
        };
        fact("Why:", (s.reason.empty() ? std::string("no reason given.") : plain(s.reason)) +
                     (s.tested_kind ? "" : " This kind of setup was not tested by us."));
        fact("Memory:", "full speed needs " + gb(s.ram_for_full_speed) +
                        (s.card_for_full_speed > 0 ? ", and " + gb(s.card_for_full_speed) + " on the graphics card" : "") +
                        ". In memory: " + (s.in_memory.empty() ? std::string("not known") : plain(s.in_memory)) + ".");
        t += indent + pad("Command:", 10) + setup_command(s) + "\n"; // never wrapped: it is there to be copied
        return t;
    };

    int        n    = 0;
    const auto lead = [&n] {
        const std::string number = std::to_string(++n);
        return std::string(number.size() < 3 ? 3 - number.size() : 0, ' ') + number + "  ";
    };
    const std::vector<int> order = table_order(plan);
    const auto             shown = [&](const std::function<bool(const setup &)> & is) {
        return std::any_of(order.begin(), order.end(), [&](int i) { return is(plan.setups[i]); });
    };
    // the column "longest chat", only when the plan counted it for a row; it starts behind "uses"
    const bool   longest        = shown([](const setup & s) { return s.longest_chat > 0; });
    const size_t LONGEST_COLUMN = 86;
    const auto   heading        = [&](const std::string & title) {
        return "\n" + (longest ? pad(title, LONGEST_COLUMN) + "longest chat" : title) + "\n";
    };

    const auto rows = [&](const std::vector<int> & block) {
        for (const int i : block) {
            const setup &                 s = plan.setups[i];
            const aidev_plan::model_row * m = aidev_plan::find_model(s.model);
            std::string row = lead() + pad(m != nullptr ? model_label(*m) : plain(s.model), 28) +
                              pad(m != nullptr ? aidev_plan::quality_word(*m) : "", 15) + pad(speed_cell(s), 21) +
                              (on_card(s) ? "graphics card" : "processor only");
            if (longest) {
                row = pad(row, LONGEST_COLUMN) + longest_cell(s);
            }
            // v1.2.7: a card type that aidevgen never ran is not picked by itself, so its row says what starts it
            const std::string how = no_speed_kind(s) && s.ans != answer::cannot_run
                                        ? indent + "To start it, type:  " + untested_command(s) + "\n" : std::string();
            out += row + "\n" + notes(s) + how + numbers(s);
        }
    };

    const table_blocks t = blocks_of(plan);
    if (t.best >= 0) {
        const setup &                 s = plan.setups[t.best];
        const aidev_plan::model_row * m = aidev_plan::find_model(s.model);
        out += s.ans == answer::cannot_run ? "\nTHIS ONE CANNOT RUN YET\n" : "\nBEST FOR YOUR PC\n";
        out += flow({ quality_words(s) + " ", speed_words(s), on_card(s) ? "uses the graphics card" : "processor only" },
                    lead() + pad(m != nullptr ? model_label(*m) : plain(s.model), 23), "    ", 28) + "\n";
        if (s.longest_chat > 0) {
            out += indent + "Longest chat: " + aidev_plan::context_text(s.longest_chat) + " (" + context_words(s.longest_chat) + ").\n";
        }
        if (no_speed_kind(s)) { // v1.2.7
            out += wrap("Untested card type (" + card_library_words(s.backend) + "): never run with aidevgen by us.",
                        indent, indent.size()) + "\n";
        }
        out += notes(s);
        if (s.ans != answer::cannot_run) {
            out += indent + "To start it, type:  " + short_command(pc, s) + "\n";
        }
        out += numbers(s);
    }
    if (!t.others.empty()) {
        out += heading("OTHER AI MODELS YOU CAN RUN      quality        speed on your PC     uses");
        rows(t.others);
    }
    if (!t.without_card.empty()) {
        // on a PC whose card is too small to help, the processor is not the slower one
        // v1.2.7: beside an untested card type nobody knows which is slower
        const std::string title = t.best < 0 || (on_card(plan.setups[t.best]) && !no_speed_kind(plan.setups[t.best]))
                                      ? "WITHOUT THE GRAPHICS CARD (slower)" : "WITHOUT THE GRAPHICS CARD";
        // the column's name is on the block above; here only when there is none
        out += t.others.empty() ? heading(title) : "\n" + title + "\n";
        rows(t.without_card);
    }
    if (!t.untested.empty()) { // v1.2.7: after all the others, with one heading
        const std::string title = "Untested card types (never run with aidevgen by us, no speed estimate):";
        out += t.others.empty() && t.without_card.empty() ? heading(title) : "\n" + title + "\n";
        rows(t.untested);
        out += "aidevgen --benchmark with the same choices measures it on this PC.\n";
    }

    out += shown(measured_here) ? "\nSpeeds are estimates unless marked measured on this PC. A token is a piece of a word."
                                : "\nSpeeds are estimates. A token is a piece of a word.";
    if (any_chats > 1 && !own_chats) {
        out += "\nThe speed is for all " + std::to_string(any_chats) + " chats together.";
    }
    if (shown([](const setup & s) { return std::max(s.context, s.longest_chat) > MEASURED_CONTEXT; })) {
        out += "\nChats longer than " + aidev_plan::context_text(MEASURED_CONTEXT) + " are not measured by us.";
    }
    if (!ask) {
        return out;
    }
    return out + "\n\nType a number and press Enter to start it.\n"
                 "Type T and a number to measure the real speed first.        Q = quit";
}

std::string after_test_keys() {
    return "S = start this setup   Enter = show the list again   Q = quit";
}

std::string after_test_pending(int index) {
    return "T" + std::to_string(index + 1);
}

screen_reply screen_input(const std::string & line, const std::string & pending, bool math, const pc_facts & pc,
                          const plan_result & plan, const user_choice & current) {
    screen_reply r;
    r.math   = math;
    r.choice = current;

    const std::string      in     = typed(line);
    const std::string      menu   = typed(pending);
    const int              setups = (int) plan.setups.size();
    const std::vector<int> order  = table_order(plan); // the numbers that math_text() shows

    if (in == "Q" || in == "QUIT") {
        r.action = screen_action::quit;
        return r;
    }

    // under the result of a speed test (pending "T<setup + 1>"): only the keys of that line. Enter starts
    // nothing, as under the table
    if (menu.size() > 1 && menu[0] == 'T') {
        int n = 0;
        if (in.empty() || in == "D") {
            r.math = true;
        } else if (in == "S" && parse_number(menu.substr(1), n) && n >= 1 && n <= setups) {
            r.action = screen_action::start;
            r.index  = n - 1;
        } else {
            r.pending = menu; // the result is still on the window: stay under it
            r.text    = "Type S or Q, or just press Enter.";
        }
        return r;
    }

    // under an open list a number picks and another key letter does what it always does. anything else gives a
    // hint and the list stays open, so what was typed for the list can never start or test a setup
    if (is_list(menu) && !is_list(in) && in != "H" && in != "D") {
        const int last = (int) list_rows(menu, pc, plan).size();
        int       n    = 0;
        if ((in.empty() || parse_number(in, n)) && n <= last) {
            take_pick(menu, n, pc, r.choice);
        } else {
            r.pending = menu;
            r.text    = "Type a number from 0 to " + std::to_string(last) + " and press Enter.";
        }
        return r;
    }

    if (is_list(in)) {
        r.pending = in;
        r.text    = list_text(in, pc, plan);
        return r;
    }
    if (in == "H") {
        r.text = help_text_v2();
        return r;
    }
    if (in == "D") {
        r.math = true;
        return r;
    }

    // Enter on the screen starts; under the table it only goes back, so nothing starts by accident
    int  index = -1;
    bool test  = false;
    if (in.empty()) {
        if (math) {
            r.math = false;
            return r;
        }
        index = plan.recommended;
        if (index < 0 || index >= setups) {
            r.text = "There is nothing to start with these choices. M, W, P or C changes them.";
            return r;
        }
    } else if (math) {
        test = in[0] == 'T';
        int n = 0;
        if (parse_number(test ? in.substr(1) : in, n) && n >= 1 && n <= (int) order.size()) {
            index = order[n - 1];
        }
        if (index < 0) {
            r.text = "Type a number from the list, T and a number to measure its speed, or just press Enter to go back.";
            return r;
        }
    } else {
        r.text = "Type M, W, P, C, D, H or Q, or just press Enter to start. D shows the list with numbers.";
        return r;
    }

    // a missing drive space is the one thing that cannot be started
    if (plan.setups[index].ans == answer::cannot_run) {
        r.text = answer_text(plan.setups[index]);
        return r;
    }
    r.action = test ? screen_action::test : screen_action::start;
    r.index  = index;
    return r;
}
