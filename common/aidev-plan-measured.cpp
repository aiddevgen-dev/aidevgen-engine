// aidevgen v1.2.5: this PC's own measured speeds in the plan. see apply_measured in aidev-plan.h.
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

// this PC measured this setup, and it would run now as it ran then. the newest row wins
static const measured_speed * measured_of(const pc_facts & pc, const setup & s) {
    for (auto m = pc.measured.rbegin(); m != pc.measured.rend(); ++m) {
        if (usable(*m) && m->model == s.model && m->where == place_word(s.where) && m->profile == s.profile &&
            m->context == s.context && m->chats == s.chats && m->chat_bits == s.chat_bits &&
            (m->threads <= 0 || m->threads == s.threads) && (m->guesses < 0 || m->guesses == s.guesses) &&
            card_as_then(s, *m)) {
            return &*m;
        }
    }
    return nullptr;
}

// there are two factors, because one kind of computing says nothing about the other: one for the setups where a
// card computes (gpu, hybrid) and one for the processor alone (cpu). 0 = nothing was measured of this kind
static double pc_factor(const pc_facts & pc, bool card) {
    double sum = 0;
    int    n   = 0;
    for (const auto & row : pc.measured) {
        if (usable(row) && (row.where != place_word(place::cpu)) == card) {
            sum += row.tok_s / row.est_tok_s; // both of the same run
            ++n;
        }
    }
    return n == 0 ? 0 : std::max(FACTOR_MIN, std::min(FACTOR_MAX, sum / n));
}

void apply_measured(plan_result & r, const pc_facts & pc) {
    for (setup & s : r.setups) {
        s.est_tok_s_plan = s.est_tok_s; // kept for the next measurement, before anything of this PC goes in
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
            s.est_tok_s_full_chat *= s.est_tok_s > 0 ? m->tok_s / s.est_tok_s : 0;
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
