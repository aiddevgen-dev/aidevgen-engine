// aidevgen v1.2.5: this PC's own measured speeds in the plan. see apply_measured in aidev-plan.h.
// v1.2.6: and what a long chat costs, from the stages of the benchmark or from the plan's own term.
// pure C++17, standard library only, like the other aidev-plan files.

#include "aidev-plan.h"

#include <algorithm>
#include <cstdlib>

namespace aidev_plan {

// a factor of this PC is measured / estimated over the setups it measured. it is held between these two: a ratio
// further out more likely comes from a disturbed test (another program at work, the system moving memory to the
// drive) than from the PC, and one such number must not turn the whole list around. the bounds are an estimate
// (measurement notes of 2026-12-25, section 6; the notes are not in this repository)
static const double FACTOR_MIN = 0.25;
static const double FACTOR_MAX = 4.0;

// a card cache this close to the one of the measured run still counts as the same: the free memory of a card moves
// a little from start to start (an estimate)
static const double SAME_CACHE = 0.10;

// a row is used when it says what its speed was compared with
static bool usable(const measured_speed & m) {
    return m.tok_s > 0 && m.est_tok_s > 0;
}

// where a card computes: it holds as much of the model as then, and reads as much at once. a game that takes card
// memory makes the same setup a slower one
static bool card_as_then(const setup & s, const measured_speed & m) {
    return s.where == place::cpu || (m.read_batch == s.read_batch &&
                                     std::abs(s.card_cache_mib - m.card_cache_mib) <= SAME_CACHE * m.card_cache_mib);
}

// v1.2.7: the row is of the kind of card that this setup uses. a card of an untested type is named by its library; a row
// without a library is of the processor or of a card that v1.2.6 knew
static bool same_library(const setup & s, const measured_speed & m) {
    return m.library == (s.untested_card ? s.backend : std::string());
}

// this PC measured this setup, and it would run now as it ran then. the newest row wins
static const measured_speed * measured_of(const pc_facts & pc, const setup & s) {
    for (auto m = pc.measured.rbegin(); m != pc.measured.rend(); ++m) {
        if (usable(*m) && same_library(s, *m) && m->model == s.model && m->where == place_word(s.where) && m->profile == s.profile &&
            m->context == s.context && m->chats == s.chats && m->chat_bits == s.chat_bits &&
            (m->threads <= 0 || m->threads == s.threads) && (m->guesses < 0 || m->guesses == s.guesses) &&
            card_as_then(s, *m)) {
            return &*m;
        }
    }
    return nullptr;
}

// there are two factors, because one kind of computing says nothing about the other: one for the setups where a
// card computes (gpu, hybrid) and one for the processor alone (cpu). 0 = nothing was measured of this kind.
// v1.2.7: a run on an untested type of card says nothing about the cards that the estimates were made for
static double pc_factor(const pc_facts & pc, bool card) {
    double sum = 0;
    int    n   = 0;
    for (const auto & row : pc.measured) {
        if (usable(row) && row.library.empty() && (row.where != place_word(place::cpu)) == card) {
            sum += row.tok_s / row.est_tok_s; // both of the same run
            ++n;
        }
    }
    return n == 0 ? 0 : std::max(FACTOR_MIN, std::min(FACTOR_MAX, sum / n));
}

// v1.2.6: the tokens a step looks at when the chat is full: what is kept word for word (setup::chat_memory). a chat
// that goes on past it does not get slower
static int full_chat(const setup & s) {
    return s.chat_memory > 0 ? s.chat_memory : s.context;
}

// the plan's estimate of this setup with `tokens` in the chat (notes 3.5: what each 1,000 tokens add to a step)
static double estimate_at(const setup & s, const pc_facts & pc, int tokens) {
    const model_row *   m = find_model(s.model);
    const profile_row * p = find_profile(s.profile);
    if (m == nullptr || p == nullptr) {
        return 0;
    }
    setup at       = s;
    at.context     = tokens;
    at.chat_memory = 0;
    at.chat_length = 0;
    at.untested_card = false; // v1.2.7: only how the time grows with the chat is asked, for a setup that was measured
    return estimate_tok_s_full_chat(at, pc, *m, *p);
}

// v1.2.6: how much slower than a short chat (1 = as fast) this PC writes with `tokens` in the chat, from the stages
// of the benchmark. between two stages the time of a step is a straight line. past the last stage the plan's own
// term goes on: a line through two stages that lie close together would carry their noise far out. 0 = not measured
static double slowdown_at(const measured_speed & m, const setup & s, const pc_facts & pc, int tokens) {
    const auto & stages = m.chat_step_ms;
    if (stages.size() < 2 || !(stages.front().second > 0)) {
        return 0;
    }
    double ms = stages.front().second;
    for (size_t i = 1; i < stages.size() && tokens > stages[i - 1].first; ++i) {
        const auto & a    = stages[i - 1];
        const auto & b    = stages[i];
        const double part = b.first > a.first ? std::min(1.0, (double) (tokens - a.first) / (b.first - a.first)) : 1.0;
        ms = a.second + (b.second - a.second) * part;
    }
    double slower = ms / stages.front().second;
    if (tokens > stages.back().first) {
        const double here = estimate_at(s, pc, stages.back().first);
        const double full = estimate_at(s, pc, tokens);
        slower *= here > 0 && full > 0 ? here / full : 1;
    }
    return std::max(1.0, slower); // a full chat never shows as the faster one: the difference is noise then
}

void apply_measured(plan_result & r, const pc_facts & pc) {
    for (setup & s : r.setups) {
        s.est_tok_s_plan = s.est_tok_s; // kept for the next measurement, before anything of this PC goes in
        if (full_chat(s) != s.context && s.est_tok_s_full_chat > 0) {
            s.est_tok_s_full_chat = estimate_at(s, pc, full_chat(s));
        }
        // v1.2.7: est_tok_s_plan stays, a benchmark row needs a number to be compared with. nothing else shows it
        if (s.untested_card && measured_of(pc, s) == nullptr) {
            s.est_tok_s = s.est_tok_s_full_chat = s.est_read_tok_s = 0;
            s.speed_source = "estimate";
        }
    }
    if (pc.measured.empty()) {
        return;
    }
    const double card_factor = pc_factor(pc, true);
    const double cpu_factor  = pc_factor(pc, false);
    for (setup & s : r.setups) {
        const measured_speed * m      = measured_of(pc, s);
        const double           factor = s.where == place::cpu ? cpu_factor : card_factor;
        // the speed with a full chat is always scaled as the short one is, so it never comes out as the faster
        // one. a setup that nothing touches stays an "estimate"
        if (m != nullptr) {
            const double slower = slowdown_at(*m, s, pc, full_chat(s)); // v1.2.6
            s.est_tok_s_full_chat = slower > 0 ? m->tok_s / slower :
                                    s.est_tok_s_full_chat * (s.est_tok_s > 0 ? m->tok_s / s.est_tok_s : 0);
            s.est_tok_s = m->tok_s;
            if (m->read_tok_s > 0) {
                s.est_read_tok_s = m->read_tok_s;
            }
            s.speed_source = "measured";
        } else if (factor > 0 && s.est_tok_s > 0) {
            s.est_tok_s *= factor;
            s.est_tok_s_full_chat *= factor;
            s.speed_source = "corrected";
        }
    }
}

} // namespace aidev_plan
