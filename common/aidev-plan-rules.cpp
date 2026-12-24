// aidevgen v1.2.4: the rules that only change speed (words per step, threads, recommended profile),
// the expected speed and the order of the list. see aidev-plan.h for the contract.

#include "aidev-plan.h"

#include <algorithm>
#include <cstdlib>
#include <limits>

namespace aidev_plan {

//
// constants. "test PC" = Ryzen 5900X (12 cores), 64 GB RAM, RTX 3060 12 GB, with the Durian file unless another
// is named, engine v1.2.3 and the CPU speed-up build, December 2026. "estimate" = not measured
//
// the level of the expected speed is that of the launcher's own speed test (--benchmark: three chat prompts, 300
// words each, the middle one counts), measured for every row of the table on the test PC. replies to other texts
// run up to a quarter faster: benchmark prompts with many right guesses were the fastest
//

// guessing ahead
static const int    MAX_GUESSES         = 3;     // the deepest that was measured
// the price of a guess = ms of waiting for the drive per MiB of experts that a word needs. on a drive with 1 GB/s
// these two read as the share of the expert uses that comes from the drive (0.5% and 2%). ESTIMATES, to be tuned:
// guessing still paid at 0.2% (test PC, RAM held back), it did not on the real 16 GB PC (about 2.5%, computed)
static const double GUESS_PRICE_FEW     = 0.005; // above this only one word is guessed
static const double GUESS_PRICE_NONE    = 0.02;  // above this no word is guessed

// threads (the launcher's rules of v1.2.3)
static const int    MIN_THREADS         = 4;     // also on a 2-core PC
static const int    MIN_FAST_CORES      = 4;     // fewer fast cores than this do not read prompts alone
static const int    CARD_REPLY_THREADS  = 1;     // measured: 8 threads gave the same speed as 1, they only wait
static const int    CARD_PROMPT_THREADS = 8;     // as measured, with a card
static const int    CPU_HELP_THREADS    = 6;     // as measured, when the CPU computes a share for the card
static const int    CPU_HELP_SPARE      = 2;     // free CPUs the card's driver needs (src/llama-moe-cache.cpp,
                                                 // host_threads_spare), else the engine waits at every layer

// expected speed: what guessing does in one step, by the number of guesses allowed. measured: words tried and
// words right per step, with the better guessing head (the helper file, or built in)
static const double GUESS_TRIED[MAX_GUESSES + 1] = { 0, 0.99, 1.46, 1.76 };
static const double GUESS_RIGHT[MAX_GUESSES + 1] = { 0, 0.75, 1.10, 1.32 };
static const double GUESS_OLD_HEAD      = 0.76;  // both numbers with the model's old head (measured)

// expected speed when the CPU computes, ms for one step (a fit to the speed test of all five models)
static const double CPU_STEP_MS         = 2.0;   // everything that does not grow with the model file
static const double CPU_EVERY_MS_MIB    = 0.043; // per MiB of the every-word part: read completely in every step.
                                                 // Cherry's is 1 GiB larger than the others' and Cherry is that
                                                 // much slower on the CPU
static const double CPU_GUESS_MS        = 9.4;   // per word tried (measured steps of Durian)
static const double CPU_EXPERT_MS_MIB   = 0.030; // per MiB of experts, for every word in the step
static const double CPU_STEP_SPEEDUP    = 0.79;  // the CPU speed-up of the profiles, on all but the experts:
                                                 // exact_fast against exact was 1.18 times as fast
static const int    CPU_ENOUGH_CORES    = 8;     // measured: 8 and 12 threads are equally fast. below, 1 over the
                                                 // cores: 4 threads on the test PC were 1.6 times slower, a real
                                                 // 4-core PC also has slower memory, so 2 times (estimate)
static const double CARD_NO_CACHE       = 1.06;  // a card without room for a cache against the CPU alone (measured)

// expected speed when the card computes, ms for one step (a fit to the speed test of all five models on the
// RTX 3060, and of Durian and Mango with caches from 1000 MiB)
static const double CARD_STEP_MS        = 16.7;  // everything that does not grow with the model file
static const double CARD_EVERY_MS_MIB   = 0.004; // per MiB of the every-word part: Cherry's is 1 GiB larger than
                                                 // the others' and Cherry is the slowest of them on the card
static const double CARD_CACHE_MS       = 1.6;   // experts through the cache, against all of them placed on the
                                                 // card (Kiwi, measured both ways)
static const double CARD_GUESS_MS       = 4.6;   // per word tried
static const double CARD_COPY_MS_MIB    = 0.016; // per MiB of experts copied from RAM to the card
static const double CARD_COPY_FREE      = 90;    // MiB per word that are copied while the card computes
static const double CARD_COPY_AGAIN     = 2.5;   // times the copying when a step does not fit the cache (measured
                                                 // with 2 and 3 guesses at 1000 MiB)
static const double CARD_CPU_HELP       = 1.3;   // the CPU computes a share (measured at 1000 MiB)
static const double VULKAN_SLOWER       = 2.1;   // the same card through Vulkan against CUDA (measured, Mango)

// ternary experts need more computing for one MiB than the other kinds (measured on Ternberry)
static const double TERNARY_CPU_MS_MIB  = 0.024;
static const double TERNARY_CARD_MS_MIB = 0.0163;

// experts from the SSD
static const double RAM_TIER_SLOWER     = 1.4;   // cost of the mapped file and the RAM tier themselves, without
                                                 // drive reads (measured: 1.3 once warm, 1.6 with the first replies)
static const double DRIVE_MIB_S         = 500;   // drive speed unknown: careful estimate
static const double DRIVE_MAX_MIB_S     = 2000;  // experts are small pieces, so a fast drive stays below its test
                                                 // speed (estimate)
static const double HARD_DISK_MIB_S     = 60;    // the disk has to move for every expert (estimate)

// several chats: the time a second chat adds to a step, as a share of the step. measured with 2 chats: no gain in
// total on the card, 19% on the CPU
static const double CHAT_SHARE_CARD     = 1.0;
static const double CHAT_SHARE_CPU      = 0.68;

// two models whose quality numbers are this close count as equally good
static const double SAME_QUALITY_KL     = 0.02;
// two setups whose expected speeds are this close count as equally fast: the estimate is not finer than this
// (it is tested to this on the test PC, and one speed test differs from the next by up to 7%)
static const double SAME_SPEED          = 0.15;

//
// helpers
//

// the experts are computed on the card (from its cache, or all of them live there). a card that only holds the
// every-word part leaves the experts, and so most of the time of a step, to the CPU
static bool card_computes(const setup & s) {
    return s.backend != "CPU" && (s.experts_on_card || s.card_cache_mib > 0);
}

// 0 = unknown
static int real_cores(const pc_facts & pc) {
    if (pc.cores > 0) {
        return pc.cores;
    }
    return pc.logical > 1 ? pc.logical / 2 : pc.logical;
}

// ms to read one MiB of experts from the drive of the models
static double drive_ms_per_mib(const pc_facts & pc) {
    double speed = pc.drive_read_mib_s > 0 ? std::min(pc.drive_read_mib_s, DRIVE_MAX_MIB_S) : DRIVE_MIB_S;
    if (pc.model_drive == drive_kind::hdd || (pc.model_drive == drive_kind::removable && pc.drive_read_mib_s <= 0)) {
        speed = std::min(speed, HARD_DISK_MIB_S);
    }
    return 1000.0 / speed;
}

//
// words per step, threads
//

static int pick_guesses(const setup & s, const pc_facts & pc, const model_row & m, const profile_row & p) {
    const int chats = std::max(1, s.chats);

    // 1. the engine leaves its fast path above this many words
    int words = MAX_WORDS_PER_STEP;

    // 2. words that do not fit the cache together throw out each other's experts. measured with a 1000 MiB
    // cache: 58 tok/s with 1 guess, 33 with 3
    const int per_word = experts_per_word_mib(m, p);
    if (s.card_cache_mib > 0 && !s.experts_on_card && per_word > 0) {
        words = std::min(words, s.card_cache_mib / per_word);
    }
    int guesses = std::min(MAX_GUESSES, words / chats - 1);

    // 3. a guess reads its experts even when it turns out wrong: a quarter of the guesses with the better head,
    // more than half with the old one on the real 16 GB PC. every row of the table has the better head
    const double price = s.from_ssd * drive_ms_per_mib(pc);
    if (price > GUESS_PRICE_NONE) {
        guesses = 0;
    } else if (price > GUESS_PRICE_FEW) {
        guesses = std::min(guesses, 1);
    }
    return std::max(0, guesses);
}

// the engine has one team of threads for all chats, so several chats share it: no thread is added for them
static void pick_threads(setup & s, const pc_facts & pc, int hand_threads) {
    s.threads       = std::max(MIN_THREADS, real_cores(pc));
    s.threads_batch = 0;
    s.cpu_mask_batch.clear();
    s.poll0         = s.backend == "CUDA" && card_computes(s);

    if (hand_threads > 0) {
        // as --threads always did: one number for everything, no mask
        s.threads = hand_threads;
        return;
    }

    // hybrid CPU: replies use every core, prompts are read faster by the fast cores alone
    if (pc.perf_cores >= MIN_FAST_CORES) {
        s.threads_batch  = pc.perf_cores;
        s.cpu_mask_batch = pc.perf_core_mask;
    }

    const int fast = s.threads_batch > 0 ? s.threads_batch : s.threads;
    if (s.cpu_share > 0) {
        // the engine takes -t for one word and -tb for more, and both must leave the spare CPUs free
        const int logical = pc.logical > 0 ? pc.logical : s.threads;
        s.threads       = std::max(1, std::min({ CPU_HELP_THREADS, fast, logical - CPU_HELP_SPARE }));
        s.threads_batch = s.threads;
    } else if (s.backend == "CUDA" && card_computes(s)) {
        s.threads       = CARD_REPLY_THREADS;
        s.threads_batch = std::min(CARD_PROMPT_THREADS, fast);
    }
}

void apply_rules(setup & s, const pc_facts & pc, const model_row & m, const profile_row & p, int hand_threads) {
    s.guesses    = pick_guesses(s, pc, m, p);
    s.spec_type  = s.guesses == 0 ? "" : s.backend == "CPU" ? "draft-mtp" : "draft-mtp,ngram-mod";
    s.use_helper = s.guesses > 0 && !m.helper_file.empty();
    pick_threads(s, pc, hand_threads);
}

std::string recommended_profile(const setup & placed) {
    // on an NVIDIA card fewer experts gain only 6% (measured), so nothing is given up for it. where the CPU
    // computes the experts, a card without room for a cache included, they are a large part of the time
    return placed.backend == "CUDA" && card_computes(placed) ? "exact" : "balanced";
}

//
// expected speed
//

// how much slower than the RTX 3060 of the test PC. no other card was measured, so never faster (estimates)
static double card_slower(const setup & s, const pc_facts & pc) {
    if (s.backend != "CUDA") {
        return VULKAN_SLOWER;
    }
    int series = 0;
    for (const auto & c : pc.cards) {
        if (!s.devices.empty() && c.backend == s.backend && c.dev_name == s.devices[0]) {
            series = c.nvidia_series;
        }
    }
    if (series >= 30) {
        return 1.0;
    }
    return series == 10 || series == 16 ? 2.0 : 1.3;
}

double estimate_tok_s(const setup & s, const pc_facts & pc, const model_row & m, const profile_row & p) {
    const int    guesses = std::max(0, std::min(MAX_GUESSES, s.guesses));
    const int    chats   = std::max(1, s.chats);
    const bool   card    = card_computes(s);
    const bool   ternary = m.kind == "ternary";
    const double head    = s.use_helper || m.helper_file.empty() ? 1.0 : GUESS_OLD_HEAD;
    const double tried   = GUESS_TRIED[guesses] * head;
    const double right   = GUESS_RIGHT[guesses] * head;

    // MiB of experts: one word, and one chat's step
    const double word_mib = experts_per_word_mib(m, p);
    const double step_mib = word_mib * (1 + tried);

    // computing, and copying from RAM to the card
    double ms = 0;
    if (card) {
        ms = CARD_STEP_MS + CARD_EVERY_MS_MIB * m.every_word_mib + CARD_GUESS_MS * tried +
             (ternary ? TERNARY_CARD_MS_MIB * step_mib : 0);
        if (!s.experts_on_card) {
            ms += CARD_CACHE_MS;
            double copy = CARD_COPY_MS_MIB * (1 + tried) * std::max(0.0, word_mib * (1 - s.from_card) - CARD_COPY_FREE);
            if (chats * (1 + guesses) * word_mib > s.card_cache_mib && s.cpu_share <= 0) {
                copy *= CARD_COPY_AGAIN;
            }
            ms += copy;
        }
        if (s.cpu_share > 0) {
            ms *= CARD_CPU_HELP;
        }
        ms *= card_slower(s, pc);
    } else {
        const int cores = std::min({ real_cores(pc), std::max(1, s.threads), CPU_ENOUGH_CORES });
        if (cores <= 0) {
            return 0; // nothing is known about the CPU that does the work
        }
        ms = CPU_STEP_MS + CPU_EVERY_MS_MIB * m.every_word_mib + CPU_GUESS_MS * tried;
        if (s.backend != "CPU") {
            ms *= CARD_NO_CACHE; // and no CPU speed-up: the part it works on is on the card here
        } else if (p.cpu_step) {
            ms *= CPU_STEP_SPEEDUP;
        }
        ms += (CPU_EXPERT_MS_MIB + (ternary ? TERNARY_CPU_MS_MIB : 0)) * step_mib;
        ms *= (double) CPU_ENOUGH_CORES / cores;
    }

    // reading from the SSD
    if (s.ram_tier) {
        ms *= RAM_TIER_SLOWER;
    }
    ms += step_mib * s.from_ssd * drive_ms_per_mib(pc);

    // the chats answer in the same steps, each with its own words
    ms *= 1 + (chats - 1) * (card ? CHAT_SHARE_CARD : CHAT_SHARE_CPU);
    return chats * (1 + right) * 1000.0 / ms;
}

//
// the list
//

// KL against the base model with the setup's profile, lower = closer. a row without a number never wins
static double quality_kl(const setup & s) {
    const model_row * m = find_model(s.model);
    if (m == nullptr) {
        return std::numeric_limits<double>::max();
    }
    const std::string & kl = s.profile == "exact" || s.profile == "exact_fast" ? m->kl_exact : m->kl_balanced;
    return kl.empty() ? std::numeric_limits<double>::max() : std::atof(kl.c_str());
}

// true when a is the faster of two setups in the same answer group. without a difference in the estimate the one
// with more of its experts in memory, then the one with the better quality
static bool faster(const setup & a, const setup & b) {
    if (a.est_tok_s != b.est_tok_s) {
        return a.est_tok_s > b.est_tok_s;
    }
    if (a.experts_in_memory != b.experts_in_memory) {
        return a.experts_in_memory > b.experts_in_memory;
    }
    return quality_kl(a) < quality_kl(b);
}

// index of the setup to recommend; v is not empty
static int recommend(const std::vector<setup> & v, bool model_fixed, bool place_fixed) {
    std::vector<int> cand;
    for (int i = 0; i < (int) v.size(); ++i) {
        const model_row * m = find_model(v[i].model);
        if (model_fixed || (m != nullptr && m->auto_pick)) {
            cand.push_back(i);
        }
    }
    if (cand.empty()) {
        return 0;
    }
    // a place the person fixed decides: a setup that had to run elsewhere is picked only when none runs there
    if (place_fixed) {
        std::vector<int> there;
        for (int i : cand) {
            if (!v[i].changed_where && v[i].ans != answer::cannot_run) {
                there.push_back(i);
            }
        }
        if (!there.empty()) {
            cand = there;
        }
    }

    answer ans = v[cand[0]].ans; // the best answer there is
    for (int i : cand) {
        ans = std::min(ans, v[i].ans);
    }

    // each model at its fastest place
    std::vector<int> best;
    for (int i : cand) {
        if (v[i].ans != ans) {
            continue;
        }
        auto same = std::find_if(best.begin(), best.end(), [&](int j) { return v[j].model == v[i].model; });
        if (same == best.end()) {
            best.push_back(i);
        } else if (faster(v[i], v[*same])) {
            *same = i;
        }
    }
    // ... or at a place that is as fast (see SAME_SPEED) and gives the better quality: the card with `exact` before
    // the CPU with `balanced` when the estimates are close
    for (int & b : best) {
        const double as_fast = v[b].est_tok_s * (1 - SAME_SPEED);
        int pick = b;
        for (int i : cand) {
            if (v[i].ans != ans || v[i].model != v[b].model || v[i].est_tok_s < as_fast) {
                continue;
            }
            const double qi = quality_kl(v[i]), qp = quality_kl(v[pick]);
            if (qi < qp || (qi == qp && faster(v[i], v[pick]))) {
                pick = i;
            }
        }
        b = pick;
    }

    // at full speed the best quality wins. when experts come from the SSD, speed is what is short and the best
    // quality is also the largest file with the slowest replies: there no model is left out for its quality, and
    // the fastest sets the speed the others are compared with
    double limit = std::numeric_limits<double>::max();
    if (ans == answer::full_speed) {
        for (int i : best) {
            limit = std::min(limit, quality_kl(v[i]));
        }
        limit += SAME_QUALITY_KL + 1e-9;
    }
    // of the models that are good enough, the best quality among those that are as fast as the fastest: an
    // estimate that is 5% higher does not decide between two models
    double top = 0;
    for (int i : best) {
        if (quality_kl(v[i]) <= limit) {
            top = std::max(top, v[i].est_tok_s);
        }
    }
    int pick = -1;
    for (int i : best) {
        if (quality_kl(v[i]) > limit || v[i].est_tok_s < top * (1 - SAME_SPEED)) {
            continue;
        }
        if (pick < 0 || quality_kl(v[i]) < quality_kl(v[pick]) ||
            (quality_kl(v[i]) == quality_kl(v[pick]) && faster(v[i], v[pick]))) {
            pick = i;
        }
    }
    return pick;
}

plan_result make_plan(const pc_facts & pc, const user_choice & fixed) {
    plan_result r;

    const model_row   * fixed_model   = fixed.model.empty()   ? nullptr : find_model(fixed.model);
    const profile_row * fixed_profile = fixed.profile.empty() ? nullptr : find_profile(fixed.profile);
    if ((!fixed.model.empty() && fixed_model == nullptr) || (!fixed.profile.empty() && fixed_profile == nullptr)) {
        return r;
    }

    // a place the user fixed is asked for even when this PC cannot offer it: place_parts answers with the nearest
    // one and says why
    const bool place_fixed = fixed.where != place::any;
    const std::vector<place> places = place_fixed ? std::vector<place>{ fixed.where } : possible_places(pc);
    const int chats = std::max(1, std::min(MAX_WORDS_PER_STEP, fixed.chats));
    // the chat length only takes memory in the plan: what it does to the speed of a word was not measured
    const int context = fixed.context > 0 ? std::max(MIN_CONTEXT, std::min(MAX_CONTEXT, fixed.context)) : DEFAULT_CONTEXT;

    std::vector<setup> changed;
    for (const auto & m : models()) {
        if (fixed_model != nullptr && fixed_model != &m) {
            continue;
        }
        for (place w : places) {
            // who computes decides the profile, and that is known once the parts are placed. asked only once: on a
            // card where the cache just fits, a second answer could switch back
            const profile_row * p = fixed_profile != nullptr ? fixed_profile : find_profile("exact");
            setup s = place_parts(pc, m, *p, w, chats, context);
            if (fixed_profile == nullptr && recommended_profile(s) != p->name) {
                p = find_profile(recommended_profile(s));
                s = place_parts(pc, m, *p, w, chats, context);
            }
            apply_rules(s, pc, m, *p, fixed.threads);
            s.est_tok_s = estimate_tok_s(s, pc, m, *p);
            (s.changed_where && !place_fixed ? changed : r.setups).push_back(s);
        }
    }

    // a "GPU" that became "hybrid" is the hybrid row again, unless there is none
    for (const auto & s : changed) {
        const bool listed = std::any_of(r.setups.begin(), r.setups.end(), [&](const setup & o) {
            return o.model == s.model && o.where == s.where && o.profile == s.profile;
        });
        if (!listed) {
            r.setups.push_back(s);
        }
    }
    if (r.setups.empty()) {
        return r;
    }

    std::stable_sort(r.setups.begin(), r.setups.end(), [](const setup & a, const setup & b) {
        return a.ans != b.ans ? a.ans < b.ans : a.est_tok_s > b.est_tok_s;
    });
    const auto first = r.setups.begin() + recommend(r.setups, fixed_model != nullptr, place_fixed);
    std::rotate(r.setups.begin(), first, first + 1);
    r.recommended = 0;
    return r;
}

} // namespace aidev_plan
