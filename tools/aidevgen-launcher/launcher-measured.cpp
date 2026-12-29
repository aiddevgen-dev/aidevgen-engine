// aidevgen v1.2.5: see launcher-measured.h

#include "launcher-measured.h"

#include "launcher-json.h" // json_string

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

using aidev_plan::measured_speed;

namespace aidevgen_measured {

// v1.2.6: the short speed check at a first start (self_measure_due). false = it never runs, every start is the one of
// v1.2.5
static constexpr bool V126_SELF_MEASURE = true;
// v1.2.6: the stages of a long chat after the three questions of --benchmark (chat_fill). false = the benchmark ends
// after its questions, as in v1.2.5
static constexpr bool V126_LONG_CHAT_STAGES = true;
// v1.2.6: the short speed check and --benchmark also ask one reply without guesses (no_guess_question). false = they
// ask what they asked before, and nothing new is written
static constexpr bool V126_PRICE_MEASURE = true;

// bounds of a number in the record; anything outside means the file is damaged. far above any real PC
static const double MAX_TOK_S   = 100000; // tokens per second
static const int    MAX_THREADS = 1024;
static const int    MAX_CARD_MIB = 100000000; // card cache
static const int    MAX_BATCH    = 1000000;   // reading batch
static const double MAX_STEP_MS  = 10000000;  // v1.2.6: one step; the slowest tok_s that is written, 0.01, is 100000
static const size_t MAX_STAGES   = 16;        // v1.2.6: 2000 and 8k to 1m are 9
static const double SMALLEST     = 0.01;      // v1.2.6: the record has two decimals, less would be written as 0.00

static const char * const CARDS_UNKNOWN = "unknown";

pc_print make_pc_print(const hw_info & hw, const memory_info & mem, bool cards_known) {
    hw_info without = hw;
    without.gpus.clear();
    pc_print p;
    p.pc          = hardware_fingerprint(without, mem);
    p.cards       = cards_known ? hardware_fingerprint(hw, mem).substr(p.pc.size()) : std::string();
    p.cards_known = cards_known;
    return p;
}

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
// whose lines may also be "tried ..." ones or have the stages at their end. libraries = a file of v1.2.7, which may
// also name a card library before the stages
static bool read_row(const std::string & line, bool more, bool libraries, measured_speed & m) {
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
    static const std::string LIBRARY = " library=";
    if (libraries && rest.rfind(LIBRARY, 0) == 0) {
        const size_t space = rest.find(' ', LIBRARY.size());
        m.library = rest.substr(LIBRARY.size(), space == std::string::npos ? space : space - LIBRARY.size());
        rest.erase(0, LIBRARY.size() + m.library.size());
        if (m.library.empty() || aidev_plan::library_of_option(m.library) != m.library || value[1] == "cpu") {
            return false;
        }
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

// the setup a row is about: a newer measurement of it takes the older one's place
static bool same_setup(const measured_speed & a, const measured_speed & b) {
    return a.model == b.model && a.where == b.where && a.profile == b.profile && a.context == b.context &&
           a.chats == b.chats && a.chat_bits == b.chat_bits && a.threads == b.threads && a.library == b.library;
}

static bool has_price(const measured_speed & m) {
    return m.no_guess_ms_token > 0 && m.guess_ms_step > 0 && m.guess_tried_step > 0 && std::isfinite(m.no_guess_ms_token) &&
           std::isfinite(m.guess_ms_step) && std::isfinite(m.guess_tried_step) && std::isfinite(m.guess_kept_step);
}

static void drop_price(measured_speed & m) {
    m.no_guess_ms_token = m.guess_ms_step = m.guess_tried_step = m.guess_kept_step = 0;
}

// v1.2.6: one of the two lines after a setup's own line (price_rows). a line changed by hand may have the speed 0, or one
// so small that the time is not finite: then the numbers are not measured (parse drops them all), and the setup stays
static void take_price_row(measured_speed & m, const measured_speed & line) {
    if (line.guesses == 0) {
        drop_price(m); // the first of the two: they count only together
        if (line.tok_s > 0 && line.read_tok_s > 0) {
            m.no_guess_ms_token = 1000 / line.tok_s;
            m.guess_ms_step     = 1000 / line.read_tok_s;
        }
    } else if (m.guess_ms_step > 0) {
        m.guess_tried_step = line.tok_s * m.guess_ms_step / 1000;
        m.guess_kept_step  = line.read_tok_s * m.guess_ms_step / 1000;
    }
}

// v1.2.7: a row that a launcher of v1.2.6 could not read
static bool needs_127(const measured_speed & m) {
    return !m.library.empty();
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
    const bool libraries = !lines.empty() && lines.front() == FIRST_LINE_127;
    const bool more      = libraries || (!lines.empty() && lines.front() == FIRST_LINE_126);
    if (at != text.size() || lines.size() < 4 || (!more && lines.front() != FIRST_LINE) || lines.back() != "end" ||
        lines[1].rfind("pc ", 0) != 0 || lines[2].rfind("cards ", 0) != 0) {
        return false;
    }
    r.pc    = lines[1].substr(3);
    r.cards = lines[2].substr(6);
    for (size_t i = 3; i + 1 < lines.size(); ++i) {
        measured_speed m;
        if (!read_row(lines[i], more, libraries, m)) {
            return false;
        }
        if (!r.rows.empty() && m.est_tok_s == 0 && same_setup(r.rows.back(), m)) {
            take_price_row(r.rows.back(), m); // a setup has one line of its own, so a second one is of these
            continue;
        }
        r.rows.push_back(m);
    }
    // v1.2.7: a file only says so when one of its lines needs it (add_to_record)
    if (libraries && std::none_of(r.rows.begin(), r.rows.end(), needs_127)) {
        return false;
    }
    for (auto & m : r.rows) {
        if (!has_price(m)) {
            drop_price(m); // only one of the two lines was there, or one with a number that says nothing
        }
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

std::vector<measured_speed> read_record(const std::string & text, const pc_print & now) {
    return counted(text, now).rows;
}

static std::string row_line(const measured_speed & m) {
    char speed[192];
    snprintf(speed, sizeof(speed), " tok_s=%.2f read_tok_s=%.2f card_cache_mib=%d read_batch=%d est_tok_s=%.2f",
             m.tok_s, m.read_tok_s, m.card_cache_mib, m.read_batch, m.est_tok_s);
    std::string stages;
    for (const auto & one : m.chat_step_ms) {
        char ms[64];
        snprintf(ms, sizeof(ms), ":%.2f", one.second);
        stages += (stages.empty() ? " chat=" : ",") + std::to_string(one.first) + ms;
    }
    return std::string(m.tok_s > 0 ? "setup" : "tried") + " model=" + m.model + " where=" + m.where + " profile=" + m.profile +
           " context=" + std::to_string(m.context) + " chats=" + std::to_string(m.chats) +
           " chat_bits=" + std::to_string(m.chat_bits) + " threads=" + std::to_string(m.threads) +
           " guesses=" + std::to_string(m.guesses) + speed + (m.library.empty() ? "" : " library=" + m.library) + stages + "\n";
}

static bool can_be_written(double tok_s) {
    return tok_s >= SMALLEST && tok_s <= MAX_TOK_S; // false also for nan
}

// v1.2.6: what a guessed word costs, as two rows that every launcher can read (see launcher-measured.h); none when it
// was not measured
static std::vector<measured_speed> price_rows(const measured_speed & m) {
    if (!has_price(m)) {
        return {};
    }
    measured_speed own = m;
    own.chat_step_ms.clear();
    own.est_tok_s  = 0;
    own.guesses    = 0;
    own.tok_s      = 1000 / m.no_guess_ms_token;
    own.read_tok_s = 1000 / m.guess_ms_step;
    measured_speed guessed = own;
    guessed.guesses    = m.guesses > 0 ? m.guesses : -1; // a setup that runs without guesses now (add_to_record)
    guessed.tok_s      = m.guess_tried_step * own.read_tok_s;
    guessed.read_tok_s = m.guess_kept_step * own.read_tok_s;
    if (!can_be_written(own.tok_s) || !can_be_written(own.read_tok_s) || !can_be_written(guessed.tok_s) ||
        !(guessed.read_tok_s >= 0 && guessed.read_tok_s <= guessed.tok_s)) {
        return {};
    }
    return { own, guessed };
}

static std::string row_lines(const measured_speed & m) {
    std::string s = row_line(m);
    for (const auto & more : price_rows(m)) {
        s += row_line(more);
    }
    return s;
}

// v1.2.6: a row that a launcher of v1.2.5 could not read
static bool needs_126(const measured_speed & m) {
    return !(m.tok_s > 0) || !m.chat_step_ms.empty();
}

std::string add_to_record(const std::string & old_text, const pc_print & now, const measured_speed & new_row) {
    const record   old = counted(old_text, now);
    measured_speed m   = new_row;
    for (const auto & r : old.rows) {
        if (same_setup(r, m) && has_price(r) && !has_price(m)) {
            // what a guessed word costs stays until it is measured again. an engine that runs without guessing cannot
            // measure it, and without the numbers the plan would forget why this setup does not guess
            m.no_guess_ms_token = r.no_guess_ms_token;
            m.guess_ms_step     = r.guess_ms_step;
            m.guess_tried_step  = r.guess_tried_step;
            m.guess_kept_step   = r.guess_kept_step;
        }
    }
    // without a card check, what the record knew about the cards stays
    const std::string cards = now.cards_known ? now.cards : old.rows.empty() ? std::string(CARDS_UNKNOWN) : old.cards;

    std::string s    = "pc " + now.pc + "\ncards " + cards + "\n";
    bool        more = needs_126(m);
    bool        libraries = needs_127(m);
    for (const auto & r : old.rows) {
        if (!same_setup(r, m)) {
            s += row_lines(r);
            more      = more || needs_126(r);
            libraries = libraries || needs_127(r);
        }
    }
    return std::string(libraries ? FIRST_LINE_127 : more ? FIRST_LINE_126 : FIRST_LINE) + "\n" + s + row_lines(m) + "end\n";
}

bool benchmark_row(const aidev_plan::setup & s, const std::vector<double> & tok_s, bool forced, measured_speed & m) {
    bool answered = !tok_s.empty();
    for (double v : tok_s) {
        answered = answered && std::isfinite(v) && v > 0;
    }
    if (forced || s.chats != 1 || !answered) {
        return false;
    }
    m         = measured_speed();
    m.model   = s.model;
    m.where   = aidev_plan::place_word(s.where);
    m.profile = s.profile;
    m.context = s.context;
    m.chats   = s.chats;
    m.chat_bits = s.chat_bits;
    m.threads = s.threads;
    m.guesses = s.guesses;
    m.tok_s   = benchmark_median(tok_s);
    m.card_cache_mib = s.card_cache_mib;
    m.read_batch     = s.read_batch;
    m.est_tok_s      = s.est_tok_s_plan; // not est_tok_s: that may hold this PC's earlier measurement already
    // v1.2.7: a speed of an untested card type counts for that library only. the tested ones stay without a name, as
    // v1.2.6 wrote them
    m.library        = s.untested_card ? s.backend : "";
    // no reading speed: the test's questions are one line each, and reading them says nothing about reading a
    // text (in v1.2.4 logs: 12 to 15 tokens in about half a second, some 25 "tokens per second"). v1.2.6 measures it
    // with a long text: chat_fill
    return true;
}

//
// v1.2.6: replies
//

// shorter replies say nothing about speed (as MIN_SPEED_TOKENS in launcher-core.cpp)
static const double SHORTEST_REPLY = 8;

std::string chat_request(const std::string & question, int max_tokens, bool keep, bool no_guess) {
    return "{\"messages\":[{\"role\":\"user\",\"content\":" + json_string(question) +
           "}],\"max_tokens\":" + std::to_string(max_tokens) +
           ",\"temperature\":0,\"stream\":true,\"timings_per_token\":true,\"cache_prompt\":" + json_bool(keep) +
           (no_guess ? ",\"aidev_no_guess\":true}" : "}");
}

// the number of "name": in one flat JSON object; false = not there, or not a number that makes sense
static bool field(const std::string & object, const char * name, double & out) {
    const std::string key = std::string("\"") + name + "\":";
    const size_t      at  = object.find(key);
    if (at == std::string::npos) {
        return false;
    }
    const char * from = object.c_str() + at + key.size();
    char *       end  = nullptr;
    const double v    = std::strtod(from, &end);
    if (end == from || !std::isfinite(v) || v < 0) {
        return false;
    }
    out = v;
    return true;
}

bool read_timings(const std::string & response, reply_timings & t) {
    static const std::string KEY = "\"timings\":{";
    // from the end: a piece that was cut off is not complete, the one before it is
    for (size_t at = response.rfind(KEY); at != std::string::npos; at = at == 0 ? std::string::npos : response.rfind(KEY, at - 1)) {
        const size_t end = response.find('}', at);
        if (end == std::string::npos) {
            continue;
        }
        const std::string object = response.substr(at + KEY.size(), end - at - KEY.size());
        reply_timings     one;
        if (field(object, "cache_n", one.cached) && field(object, "prompt_n", one.read) &&
            field(object, "prompt_ms", one.read_ms) && field(object, "predicted_n", one.written) &&
            field(object, "predicted_ms", one.write_ms)) {
            field(object, "draft_n_accepted", one.right); // only there when something was guessed
            field(object, "draft_n", one.tried);
            t = one;
            return true;
        }
    }
    return false;
}

// the first token comes with the reading, so it is not counted; the engine counts its own speed the same way
double reply_tok_s(const reply_timings & t) {
    return t.written >= SHORTEST_REPLY && t.write_ms > 0 ? 1000 * (t.written - 1) / t.write_ms : 0;
}

double reply_step_ms(const reply_timings & t) {
    const double steps = t.written - 1 - t.right;
    return t.written >= SHORTEST_REPLY && t.write_ms > 0 && steps >= 1 ? t.write_ms / steps : 0;
}

//
// v1.2.6: the long chat in stages
//

bool long_chat_switch() {
    return V126_LONG_CHAT_STAGES;
}

static const int    FIRST_FILL      = 2000; // the prompt that reading speeds were measured with (notes 3.6)
static const int    FIRST_LONG_FILL = 8192;
static const double MOST_FILLED     = 0.9;  // of the chat length (notes, section 6)
static const int    NOTE_TOKENS     = 25;   // one line of the text, before the first reply told the real number (estimate)
static const double LEAST_READ      = 1000; // fewer tokens than this do not give a reading speed (estimate)

std::vector<int> fill_stages(int chat_tokens) {
    std::vector<int> stages;
    const double     most = MOST_FILLED * chat_tokens - FILL_REPLY_TOKENS;
    if (FIRST_FILL <= most) {
        stages.push_back(FIRST_FILL);
    }
    for (int64_t n = FIRST_LONG_FILL; n <= most; n *= 2) {
        stages.push_back((int) n);
    }
    return stages;
}

// the first n lines of an endless text. the lines differ, or every guessed word would be right
static std::string fill_text(int n) {
    static const char * const WHO[]   = { "The baker", "A sailor", "The teacher", "My neighbour", "The old judge",
                                          "A young painter", "The clerk" };
    static const char * const DID[]   = { "sold", "counted", "painted", "carried", "repaired", "borrowed", "hid",
                                          "weighed", "lost", "found", "ordered" };
    static const char * const WHAT[]  = { "baskets", "lamps", "letters", "chairs", "ropes", "maps", "clocks", "bottles",
                                          "coats", "boxes", "bells", "candles", "books" };
    static const char * const WHERE[] = { "near the harbour", "behind the school", "at the market", "in the garden",
                                          "on the bridge" };
    std::string text;
    for (int i = 0; i < n; ++i) {
        text += std::string("Note ") + std::to_string(i + 1) + ": " + WHO[i % 7] + " " + DID[i % 11] + " " +
                std::to_string(10 + i * 37 % 89) + " " + WHAT[i % 13] + " " + WHERE[i % 5] + ".\n";
    }
    return text;
}

std::string chat_fill::next(double seconds_left) {
    if (at_ >= stages_.size() || seconds_left <= 0) {
        return "";
    }
    const int target = stages_[at_];
    if (tokens_ > 0) {
        const double read  = again_ ? target : target - tokens_;
        const double reply = FILL_REPLY_TOKENS * step_ms_.back().second / 1000; // at most: as if no guess was right
        if (read_tok_s_ <= 0 || read / read_tok_s_ + reply > seconds_left) {
            return "";
        }
        sentences_ = (int) ((double) target * sentences_ / tokens_);
    } else {
        sentences_ = target / NOTE_TOKENS;
    }
    return chat_request("Explain how a refrigerator keeps food cold. The notes below have nothing to do with it.\n\n" +
                            fill_text(sentences_),
                        FILL_REPLY_TOKENS, true);
}

bool chat_fill::take(const reply_timings & t) {
    const int    tokens = (int) (t.cached + t.read);
    const double ms     = reply_step_ms(t);
    const bool   good   = at_ < stages_.size() && ms >= SMALLEST && tokens > tokens_ && t.read_ms > 0;
    if (!good) {
        stages_.clear(); // what was measured so far stays
        return false;
    }
    if (tokens_ == 0) {
        read_tok_s_ = t.read >= LEAST_READ ? 1000 * t.read / t.read_ms : 0;
    }
    again_  = t.cached < tokens_ / 2.0;
    tokens_ = tokens;
    step_ms_.emplace_back(tokens, ms);
    ++at_;
    return true;
}

void chat_fill::add_to(measured_speed & m) const {
    if (read_tok_s_ > 0) {
        m.read_tok_s = read_tok_s_;
    }
    if (step_ms_.size() >= 2) {
        m.chat_step_ms = step_ms_;
    }
}

//
// v1.2.6: the short speed check at a first start
//

static const int WARM_UP_TOKENS   = 16;  // as the benchmark's
static const int LONGEST_QUESTION = 300; // tokens of the reply, as the benchmark's
static const double REPLY_SHARE   = 0.75; // of SELF_MEASURE_REPLY_S: reading the question takes a part of it (estimate)

bool self_measure_switch() {
    return V126_SELF_MEASURE;
}

bool self_measure_due(bool switched_on, bool json, bool asked, const aidev_plan::setup & s,
                      const std::vector<measured_speed> & rows) {
    // no estimate: a --force start, or a lower setup after one that did not start. its row would never be used. and
    // the check asks one chat at a time, as the benchmark (benchmark_row). v1.2.7: a setup on an untested card type is
    // left to --benchmark: once it has a speed aidevgen may pick it by itself, and the person should have asked for that
    if (!switched_on || (json && !asked) || s.chats != 1 || !(s.est_tok_s_plan > 0) || s.untested_card) {
        return false;
    }
    const measured_speed now = self_measure_row(s, 0);
    return std::none_of(rows.begin(), rows.end(), [&](const measured_speed & r) { return same_setup(r, now); });
}

std::string self_measure_warm_up() {
    return chat_request("Say hello.", WARM_UP_TOKENS, false);
}

// the first question of the benchmark: in the notes (3.3) its speed was the middle one of the three in every place
static const char * const QUESTION = "Explain how a refrigerator keeps food cold.";

std::string self_measure_question(double warm_up_tok_s) {
    const double fits = warm_up_tok_s * SELF_MEASURE_REPLY_S * REPLY_SHARE;
    return chat_request(QUESTION,
                        (int) std::max((double) WARM_UP_TOKENS, std::min((double) LONGEST_QUESTION, fits)), false);
}

//
// v1.2.6: what a guessed word costs
//

// without guesses every token takes about the same time, so a part of the reply is enough: 1 to 2 seconds where a card
// computes, about 5 on a processor with 12 cores (calculated from the notes, 4.3)
static const int NO_GUESS_TOKENS = 100;
// fewer say too little: they are not asked for, and a reply that was cut off before them does not count (estimate: as
// many steps as the reply after a stage of a long chat has)
static const int NO_GUESS_LEAST  = 30;

bool price_switch() {
    return V126_PRICE_MEASURE;
}

std::string no_guess_question(bool switched_on, const aidev_plan::setup & s, const reply_timings & with, double seconds_left) {
    // a token without guesses takes no longer than a step that also reads the guessed words
    const double step_ms = reply_step_ms(with);
    if (!switched_on || s.guesses <= 0 || !(with.tried > 0) || !(step_ms > 0)) {
        return "";
    }
    const double fits = 1000 * std::min((double) SELF_MEASURE_REPLY_S, seconds_left) * REPLY_SHARE / step_ms;
    if (fits < NO_GUESS_LEAST) {
        return "";
    }
    // the same question: on a processor the time of a token depends on the text (notes, 4.3)
    return chat_request(QUESTION, (int) std::min((double) NO_GUESS_TOKENS, fits), false, true);
}

bool add_price(const reply_timings & with, const reply_timings & without, measured_speed & m) {
    const double steps = with.written - 1 - with.right; // as reply_step_ms counts them
    if (!(m.tok_s > 0) || without.tried > 0 || !(without.written >= NO_GUESS_LEAST) || !(with.tried > 0) ||
        !(reply_step_ms(with) > 0) || !(reply_step_ms(without) > 0)) {
        return false;
    }
    measured_speed priced = m;
    priced.no_guess_ms_token = reply_step_ms(without);
    priced.guess_ms_step     = reply_step_ms(with);
    priced.guess_tried_step  = with.tried / steps;
    priced.guess_kept_step   = with.right / steps;
    if (price_rows(priced).empty()) {
        return false; // not a row that can keep them
    }
    m = priced;
    return true;
}

measured_speed self_measure_row(const aidev_plan::setup & s, double tok_s) {
    measured_speed m;
    benchmark_row(s, { 1.0 }, false, m); // how the setup runs; the speed is put in below
    m.tok_s = std::isfinite(tok_s) && tok_s >= SMALLEST && tok_s <= MAX_TOK_S ? tok_s : 0;
    return m;
}

std::string self_measure_text(bool can_skip) {
    return "First start with this setup: aidevgen measures its speed on this PC now. That takes at most " +
           std::to_string(SELF_MEASURE_LIMIT_S) + " seconds, then the chat opens." +
           (can_skip ? " Press Enter to skip it." : "");
}

std::string self_measure_end_text(self_measure_end end, double tok_s) {
    if (end == self_measure_end::measured) {
        return benchmark_speed_text({ tok_s }, 1) + " aidevgen uses it from now on when it compares setups.";
    }
    return std::string(end == self_measure_end::skipped ? "Skipped." : "This PC's speed could not be measured in that time.") +
           " aidevgen goes on with its estimate. To measure later, type aidevgen --benchmark.";
}

bool own_replies::covers(const std::string & line) {
    if (left_ <= 0) {
        return false;
    }
    if (chat_tokens_in_line(line, nullptr, nullptr) >= 0) {
        --left_;
    }
    return true;
}

} // namespace aidevgen_measured
