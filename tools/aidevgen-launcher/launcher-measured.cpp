// aidevgen v1.2.5: see launcher-measured.h

#include "launcher-measured.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>

using aidev_plan::measured_speed;

namespace aidevgen_measured {

// bounds of a number in the record; anything outside means the file is damaged. far above any real PC
static const double MAX_TOK_S   = 100000; // tokens per second
static const int    MAX_THREADS = 1024;
static const int    MAX_CARD_MIB = 100000000; // card cache
static const int    MAX_BATCH    = 1000000;   // reading batch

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

// one "setup key=value ..." line, the keys in the order they are written; false = damaged
static bool read_row(const std::string & line, measured_speed & m) {
    static const char * const KEYS[] = { "model", "where", "profile", "context", "chats", "chat_bits", "threads",
                                         "guesses", "tok_s", "read_tok_s", "card_cache_mib", "read_batch", "est_tok_s" };
    static const int N = (int) (sizeof(KEYS) / sizeof(KEYS[0]));
    std::string value[N];
    std::string rest = line;
    if (rest.rfind("setup", 0) != 0) {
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
    return number(value[8], MAX_TOK_S, m.tok_s) && m.tok_s > 0 && number(value[9], MAX_TOK_S, m.read_tok_s) &&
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
    if (at != text.size() || lines.size() < 4 || lines.front() != FIRST_LINE || lines.back() != "end" ||
        lines[1].rfind("pc ", 0) != 0 || lines[2].rfind("cards ", 0) != 0) {
        return false;
    }
    r.pc    = lines[1].substr(3);
    r.cards = lines[2].substr(6);
    for (size_t i = 3; i + 1 < lines.size(); ++i) {
        measured_speed m;
        if (!read_row(lines[i], m)) {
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

std::vector<measured_speed> read_record(const std::string & text, const pc_print & now) {
    return counted(text, now).rows;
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
    // no reading speed: the test's questions are one line each, and reading them says nothing about reading a
    // text (in v1.2.4 logs: 12 to 15 tokens in about half a second, some 25 "tokens per second")
    return true;
}

} // namespace aidevgen_measured
