// aidevgen v1.2.4: the rules that only change speed (words per step, threads, recommended profile),
// the expected speed and the order of the list. see aidev-plan.h for the contract.
// v1.2.7: the plan of v1.2.6 is made with the cards that v1.2.6 knew (card_tested); the setups of the other cards come
// after it (make_plan at the end of the file).

#include "aidev-plan.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iterator>
#include <limits>

namespace aidev_plan {

// v1.2.6, the switch of a chat that goes on past its memory. false: no setup ever gets a chat_length, and every plan is
// the plan of v1.2.5
static const bool V126_FORGET = true;
// the smallest chat memory (tokens of one chat) a chat may forget with; with less the setup stays as v1.2.5 makes it. the
// tests of 2026-12-25 kept the first 2,048 tokens for good and ran with 6,144 tokens of memory on the processor, 12,288 on
// the card and 20,480 on card + RAM. this is the first step of the ladder above what the card ran with, and 8 times the
// part that is kept for good. that a chat is still useful with this much, and not with 8k, is an estimate
static const int LEAST_CHAT_MEMORY = 16384;
// nothing is forgotten while the chat fits: the setup that v1.2.5 recommends stays the pick when it holds the whole chat,
// and a setup that holds all of it goes before one that forgets, at the same answer. false: of the recommended model the
// faster setup is picked, whether it forgets or not (the model itself is always the one of v1.2.5)
static const bool WHOLE_CHAT_FIRST = true;

//
// constants. "test PC" = Ryzen 5900X (12 cores), 64 GB RAM, RTX 3060 12 GB, with the Durian file unless another
// is named, engine v1.2.3 and the CPU speed-up build, December 2026. "estimate" = not measured
//
// the level of the expected speed is that of the launcher's own speed test (--benchmark: three chat prompts, 300
// words each, the middle one counts), measured for every row of the table on the test PC. replies to other texts
// run up to a quarter faster: benchmark prompts with many right guesses were the fastest
//
// v1.2.5: "notes x.y" = section x.y of our measurement notes of 2026-12-25 on the test PC (engine v1.2.4; the notes are
// not in this repository)
//

// guessing ahead
static const int    MAX_GUESSES         = 3;     // the deepest that was measured
// the price of a guess = ms of waiting for the drive per MiB of experts that a word needs. on a drive with 1 GB/s
// these two read as the share of the expert uses that comes from the drive (0.5% and 2%). ESTIMATES, to be tuned:
// guessing still paid at 0.2% (test PC, RAM held back), it did not on the real 16 GB PC (about 2.5%, computed)
static const double GUESS_PRICE_FEW     = 0.005; // above this only one word is guessed
static const double GUESS_PRICE_NONE    = 0.02;  // above this no word is guessed

// threads (the launcher's rules of v1.2.3)
static const int    MIN_THREADS         = 4;     // also on a PC with 2 cores and 4 logical processors
static const int    MIN_FAST_CORES      = 4;     // fewer fast cores than this do not read prompts alone
static const int    CARD_REPLY_THREADS  = 1;     // measured: 8 threads gave the same speed as 1, they only wait
static const int    CARD_PROMPT_THREADS = 8;     // as measured, with a card
static const int    CPU_HELP_THREADS    = 6;     // as measured, when the CPU computes a share for the card
static const int    CPU_HELP_SPARE      = 2;     // free CPUs the card's driver needs (src/llama-moe-cache.cpp,
                                                 // host_threads_spare), else the engine waits at every layer

// expected speed: what guessing does in one step, by the number of guesses allowed. measured: words tried and
// words right per step, with the better guessing head (the helper file, or built in)
// v1.2.5: words tried on the speed test were 0.99 to 1.03, 1.63 to 1.68 and 2.11 to 2.26 (notes 4.3)
static const double GUESS_TRIED[MAX_GUESSES + 1] = { 0, 0.99, 1.65, 2.2 };
static const double GUESS_RIGHT[MAX_GUESSES + 1] = { 0, 0.75, 1.10, 1.32 };
static const double GUESS_OLD_HEAD      = 0.76;  // both numbers with the model's old head (measured)

// a guess is only tried when the guessing head is this sure of it (--spec-draft-p-min), 0 = every guess. one number for
// each place; exact always has 0 and so keeps the reply it gave. where the CPU alone computes, 0.75 is a project
// decision (notes 4.4: never slower there, up to 36% faster on 4 cores). a card gains nothing (0% to 6% slower)
static const double DRAFT_P_MIN_CPU     = 0.75;
static const double DRAFT_P_MIN_CARD    = 0;     // a card that holds everything
static const double DRAFT_P_MIN_HYBRID  = 0;     // card + processor
static const double SURE_TRIED          = 1.34;  // words tried per step then, with 3 guesses allowed (measured, 4.4)
static const double SURE_RIGHT          = 1.05;  // words right per step then (measured, 4.4). with 1 or 2 guesses
                                                 // allowed these two only cap the numbers above (not measured)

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
// v1.2.5: the fixed part and the experts of one word fitted again to Kiwi and Durian, caches of 600 to 4000 MiB
// (notes 7, 68 rows, the step time within 5%). the other constants were kept
static const double CARD_STEP_MS        = 4.4;   // everything that does not grow with the model file
static const double CARD_WORD_MS_MIB    = 0.0093; // per MiB of the experts of one word (experts_per_word_mib)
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
// v1.2.5, a second test of 2026-12-25 (balanced, 4000 MiB cache, with and without
// guessing): Mango and Cherry measured up to 23% above the fit. one number for each on the card's step, measured
// against shown is then 0.99 to 1.11. the processor's numbers were not fitted again
static const double MANGO_CARD_STEP     = 0.90;
static const double CHERRY_CARD_STEP    = 0.90;

// ternary experts need more computing for one MiB than the other kinds (measured on Ternberry)
static const double TERNARY_CPU_MS_MIB  = 0.024;
static const double TERNARY_CARD_MS_MIB = 0.0163;

// v1.2.5: a full chat. every step looks at all of it, so each 1,000 tokens in the chat add this to a step
// (notes 3.5: the card 0.030 to 0.053, the CPU from one pair of rows at 32,000 and 64,000 tokens)
static const double CHAT_CARD_MS_1000   = 0.04;  // where the card computes
static const double CHAT_CPU_MS_1000    = 0.18;  // the CPU alone, CPU_ENOUGH_CORES or more (12 threads)
static const double CHAT_FEW_MS_1000    = 0.24;  // the CPU alone, FEW_CORES or fewer (4 cores, a stand-in)
static const int    FEW_CORES           = 4;
// chat memory at 4 or 8 bit: 2.5% to 6.4% a step longer where a card computes or on 4 cores, nothing that could be
// told from 12 threads (design notes 4.5). between 4 and 8 cores it is counted (estimate)
static const double SMALL_CHAT_SLOWER   = 1.04;

// v1.2.5: reading a text in, tokens per second with exact (8 experts) and with turbo_plus (2 experts): the measured
// ranges of notes 3.6. card only = Kiwi, card + CPU = Durian, CPU = 12 threads, few = 4 cores (a stand-in)
static const double READ_CARD_ALL[2]    = { 1372, 2134 };
static const double READ_CARD_CACHE[2]  = { 689, 1436 };
static const double READ_CPU[2]         = { 124, 197 };
static const double READ_CPU_FEW[2]     = { 57, 87 };
static const int    READ_MOST_EXPERTS   = 8;
static const int    READ_FEWEST_EXPERTS = 2;
// a smaller reading batch where a card computes (notes 5.1: 1149, 867 and 613 tok/s with 1024, 512, 256)
static const double READ_BATCH_512      = 0.75;
static const double READ_BATCH_256      = 0.53;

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

// a card holds all of the model, and at most this share of the RAM for a full chat's saved states is missing: no reason to
// leave `exact`. they get that large only when the chat is full to the end, and the count is not finer than this (chosen, not
// measured)
static const double SMALL_CHAT_SHORTAGE = 0.10;

// v1.2.6: a card cache this close to the one of a measured run counts as the same (SAME_CACHE in
// aidev-plan-measured.cpp, an estimate)
static const double PRICE_SAME_CACHE    = 0.10;

// v1.2.6: guessing goes off only when a step with it costs this much more than its words would cost one by one, so
// that one disturbed measurement near break-even does not switch it off for good (a chosen number, not measured)
static const double GUESS_PRICE_MARGIN  = 1.10;

//
// helpers
//

// the experts are computed on the card (from its cache, or all of them live there). a card that only holds the
// every-word part leaves the experts, and so most of the time of a step, to the CPU
static bool card_computes(const setup & s) {
    return s.backend != "CPU" && (s.experts_on_card || s.card_cache_mib > 0);
}

// v1.2.7: the card's memory is the RAM (the same rule as in aidev-plan-place.cpp)
static bool shares_ram(const card_fact & c) {
    return c.shared_memory || c.backend == "OpenVINO";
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

    // 4. v1.2.5: what the card has room for (the placement gives guessing up when the card is short)
    if (s.guess_cap >= 0) {
        guesses = std::min(guesses, s.guess_cap);
    }
    return std::max(0, guesses);
}

// the engine has one team of threads for all chats, so several chats share it: no thread is added for them
static void pick_threads(setup & s, const pc_facts & pc, int hand_threads) {
    s.threads       = std::max(MIN_THREADS, real_cores(pc));
    if (pc.logical > 0) {
        s.threads   = std::min(s.threads, pc.logical); // the engine's threads spin while they wait, so one too many costs
                                                       // the others a processor (reasoned, not measured on such a PC)
    }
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

//
// v1.2.6: guessing by its price (V126_GUESS_BY_PRICE)
//

// this row holds the price. words kept may be 0 (no guess was ever right, the clearest "does not pay"), the other
// three numbers may not
static bool holds_price(const measured_speed & m) {
    for (const double v : { m.no_guess_ms_token, m.guess_ms_step, m.guess_tried_step }) {
        if (!std::isfinite(v) || v <= 0) {
            return false;
        }
    }
    return std::isfinite(m.guess_kept_step) && m.guess_kept_step >= 0;
}

// this PC's row of this setup that holds what a guessed word costs, the newest one; nullptr = none. it is the setup's
// own row as in aidev-plan-measured.cpp, except for the number of guesses: that is what is being decided here, and the
// price belongs to the PC and the place
static const measured_speed * price_row(const pc_facts & pc, const setup & s) {
    const std::string library = s.untested_card ? s.backend : ""; // v1.2.7: as same_library in aidev-plan-measured.cpp
    for (auto m = pc.measured.rbegin(); m != pc.measured.rend(); ++m) {
        if (m->library == library && m->model == s.model && m->where == place_word(s.where) && m->profile == s.profile && m->context == s.context &&
            m->chats == s.chats && m->chat_bits == s.chat_bits && (m->threads <= 0 || m->threads == s.threads) &&
            (s.where == place::cpu || (m->read_batch == s.read_batch &&
                                       std::abs(s.card_cache_mib - m->card_cache_mib) <= PRICE_SAME_CACHE * m->card_cache_mib)) &&
            holds_price(*m)) {
            return &*m;
        }
    }
    return nullptr;
}

// the switch is on, this PC measured the price for this setup, and guessing does not pay: a step with guessing writes
// 1 + kept words and takes longer than that many words one by one, by more than the margin. never with exact: what
// decides this was measured with balanced only
static bool guessing_off_by_price(const pc_facts & pc, const setup & s) {
    if (!defaults_in_use().guess_by_price || s.profile == "exact") {
        return false;
    }
    const measured_speed * m = price_row(pc, s);
    return m != nullptr && m->guess_ms_step / m->no_guess_ms_token > (1 + m->guess_kept_step) * GUESS_PRICE_MARGIN;
}

static void without_guessing(setup & s) {
    s.guesses     = 0;
    s.spec_type.clear();
    s.use_helper  = false;
    s.draft_p_min = 0;
}

void apply_rules(setup & s, const pc_facts & pc, const model_row & m, const profile_row & p, int hand_threads) {
    s.guesses    = pick_guesses(s, pc, m, p);
    s.spec_type  = s.guesses == 0 ? "" : s.backend == "CPU" ? "draft-mtp" : "draft-mtp,ngram-mod";
    s.use_helper = s.guesses > 0 && !m.helper_file.empty();
    // v1.2.5: the CPU alone = no card in the setup. exact keeps the reply it always gave
    const double sure = s.backend == "CPU" ? DRAFT_P_MIN_CPU : s.where == place::gpu ? DRAFT_P_MIN_CARD : DRAFT_P_MIN_HYBRID;
    s.draft_p_min     = s.guesses > 0 && p.name != "exact" ? sure : 0;
    pick_threads(s, pc, hand_threads);
    // v1.2.6: after the threads, the price was measured with a number of them
    if (s.guesses > 0 && guessing_off_by_price(pc, s)) {
        without_guessing(s);
    }
}

std::string recommended_profile(const setup & placed) {
    // on an NVIDIA card exact stays: it is the lossless profile and the card is fast with it (fewer experts gain 11%
    // to 17% there once guessing is left out, notes 3.1). where the CPU computes the experts, a card without
    // room for a cache included, they are a large part of the time
    return placed.backend == "CUDA" && card_computes(placed) ? "exact" : "balanced";
}

//
// expected speed
//

// how much slower than the RTX 3060 of the test PC. no other card was measured, so never faster (estimates)
static double card_slower(const setup & s, const pc_facts & pc) {
    if (s.backend != "CUDA") {
        return VULKAN_SLOWER; // v1.2.7: also for the new libraries, only to order their setups among each other (never shown)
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

// the card's step of this model against the fit
static double card_step_of(const model_row & m) {
    return m.id == "mango" ? MANGO_CARD_STEP : m.id == "cherry" ? CHERRY_CARD_STEP : 1.0;
}

// cores that compute a step on the CPU with this many threads; 0 = nothing is known about the CPU
static int cpu_cores(const pc_facts & pc, int threads) {
    return std::min({ real_cores(pc), std::max(1, threads), CPU_ENOUGH_CORES });
}

// ms that each 1,000 tokens in the chat add to a step. it is done where the every-word part is: on the card when
// there is one in the setup, also when the CPU computes the experts
static double chat_ms_1000(const setup & s, const pc_facts & pc) {
    if (s.backend != "CPU") {
        return CHAT_CARD_MS_1000 * card_slower(s, pc);
    }
    // between FEW_CORES and CPU_ENOUGH_CORES a straight line (estimate)
    const int    cores = std::max(FEW_CORES, cpu_cores(pc, s.threads));
    const double few   = (double) (CPU_ENOUGH_CORES - cores) / (CPU_ENOUGH_CORES - FEW_CORES);
    return CHAT_CPU_MS_1000 + (CHAT_FEW_MS_1000 - CHAT_CPU_MS_1000) * few;
}

// expected words per second with `in_chat` tokens in the chat; 0 = a short chat, which the step constants hold
static double expected_tok_s(const setup & s, const pc_facts & pc, const model_row & m, const profile_row & p,
                             int in_chat) {
    const int    guesses = std::max(0, std::min(MAX_GUESSES, s.guesses));
    const int    chats   = std::max(1, s.chats);
    const bool   card    = card_computes(s);
    const bool   ternary = m.kind == "ternary";
    const double head    = s.use_helper || m.helper_file.empty() ? 1.0 : GUESS_OLD_HEAD;
    const bool   sure    = s.draft_p_min > 0; // unsure guesses are not tried
    const double tried   = (sure ? std::min(GUESS_TRIED[guesses], SURE_TRIED) : GUESS_TRIED[guesses]) * head;
    const double right   = (sure ? std::min(GUESS_RIGHT[guesses], SURE_RIGHT) : GUESS_RIGHT[guesses]) * head;

    // MiB of experts: one word, and one chat's step
    const double word_mib = experts_per_word_mib(m, p);
    const double step_mib = word_mib * (1 + tried);

    // computing, and copying from RAM to the card
    double ms = 0;
    if (card) {
        ms = CARD_STEP_MS + CARD_EVERY_MS_MIB * m.every_word_mib + CARD_WORD_MS_MIB * word_mib + CARD_GUESS_MS * tried +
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
        ms *= card_slower(s, pc) * card_step_of(m);
    } else {
        const int cores = cpu_cores(pc, s.threads);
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
    // the chat: every step looks at all of it, and a smaller chat memory takes a little longer to read
    ms += chat_ms_1000(s, pc) * in_chat / 1000.0;
    if (s.chat_bits < 16 && (s.backend != "CPU" || cpu_cores(pc, s.threads) < CPU_ENOUGH_CORES)) {
        ms *= SMALL_CHAT_SLOWER;
    }
    ms += step_mib * s.from_ssd * drive_ms_per_mib(pc);

    // the chats answer in the same steps, each with its own words
    ms *= 1 + (chats - 1) * (card ? CHAT_SHARE_CARD : CHAT_SHARE_CPU);
    return chats * (1 + right) * 1000.0 / ms;
}

// v1.2.7: a card of an untested type gets no estimate at all: nothing like it was ever measured
double estimate_tok_s(const setup & s, const pc_facts & pc, const model_row & m, const profile_row & p) {
    return s.untested_card ? 0 : expected_tok_s(s, pc, m, p, 0);
}

double estimate_tok_s_full_chat(const setup & s, const pc_facts & pc, const model_row & m, const profile_row & p) {
    return s.untested_card ? 0 : expected_tok_s(s, pc, m, p, tokens_kept(s)); // what was forgotten is not looked at
}

// between the two measured profiles: the time of one token grows evenly with the experts (estimate)
static double read_between(const double (&range)[2], int experts) {
    const double most   = 1000.0 / range[0]; // ms a token
    const double fewest = 1000.0 / range[1];
    const int    n      = std::max(READ_FEWEST_EXPERTS, std::min(READ_MOST_EXPERTS, experts));
    return 1000.0 / (fewest + (most - fewest) * (n - READ_FEWEST_EXPERTS) / (READ_MOST_EXPERTS - READ_FEWEST_EXPERTS));
}

double estimate_read_tok_s(const setup & s, const pc_facts & pc, const model_row & m, const profile_row & p) {
    (void) m; // reading was measured by place, not by model
    if (s.from_ssd > 0 || s.untested_card) {
        return 0; // never measured with experts read from the drive
    }
    double speed = 0;
    if (card_computes(s)) {
        speed = read_between(s.experts_on_card ? READ_CARD_ALL : READ_CARD_CACHE, p.experts) / card_slower(s, pc);
        speed *= s.read_batch <= 256 ? READ_BATCH_256 : s.read_batch <= 512 ? READ_BATCH_512 : 1.0;
    } else {
        // a text is read with the threads for prompts, where the setup has its own
        const int cores = cpu_cores(pc, s.threads_batch > 0 ? s.threads_batch : s.threads);
        if (cores <= 0) {
            return 0;
        }
        const double few    = read_between(READ_CPU_FEW, p.experts);
        const double enough = read_between(READ_CPU, p.experts);
        speed = cores >= CPU_ENOUGH_CORES ? enough :
                cores >= FEW_CORES ? few + (enough - few) * (cores - FEW_CORES) / (CPU_ENOUGH_CORES - FEW_CORES) :
                few * cores / FEW_CORES;
        if (s.backend != "CPU") {
            speed /= CARD_NO_CACHE; // the card only holds the every-word part, as for the replies
        }
    }
    return s.ram_tier ? speed / RAM_TIER_SLOWER : speed;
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

// the card was so short that the placement gave guessing up for the cache
static bool gave_up_guessing(const setup & s) {
    return std::find(s.gave_up.begin(), s.gave_up.end(), "no_guesses") != s.gave_up.end();
}

// all of the chat stays word for word. a setup that may stop as the chat grows does not count: its RAM holds only a part of the
// chat too. among very slow setups it does, as in v1.2.5: there the RAM is short with every choice
static bool keeps_whole_chat(const setup & s) {
    return s.chat_length == 0 && (!s.chat_over_ram || s.ans >= answer::very_slow);
}

// index of the setup to recommend; v is not empty. v1.2.6: of_model = only the setups of this model, "" = of every model.
// v1.2.7: card_first = the person asked for the card (by its library or by the place) and it is of an untested type: it has
// no speed that it could win by, so a setup where it computes goes before the processor, unless it would be very slow
static int recommend(const std::vector<setup> & v, bool model_fixed, bool place_fixed, bool card_first, const std::string & of_model = "") {
    std::vector<int> cand;
    for (int i = 0; i < (int) v.size(); ++i) {
        const model_row * m = find_model(v[i].model);
        if (of_model.empty() ? model_fixed || (m != nullptr && m->auto_pick) : v[i].model == of_model) {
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
    if (card_first) {
        std::vector<int> on_card;
        for (int i : cand) {
            if (card_computes(v[i]) && v[i].ans < answer::very_slow) {
                on_card.push_back(i);
            }
        }
        if (!on_card.empty()) {
            cand = on_card;
        }
    }

    answer ans = v[cand[0]].ans; // the best answer there is
    for (int i : cand) {
        ans = std::min(ans, v[i].ans);
    }

    // v1.2.6: a setup that forgets is only looked at when none with this answer keeps the whole chat
    const auto whole = [&](int i) { return v[i].ans == ans && keeps_whole_chat(v[i]); };
    if (WHOLE_CHAT_FIRST && std::any_of(cand.begin(), cand.end(), whole)) {
        cand.erase(std::remove_if(cand.begin(), cand.end(), [&](int i) { return !whole(i); }), cand.end());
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
    // v1.2.5: a setup that had to give up guessing does not win by its quality. it gives way to a model that is good
    // enough and either faster, or about as fast with its guesses kept. so a card that is short stays with Mango, the
    // pick of v1.2.4, although the placement now finds Cherry a cache there
    const auto gives_way = [&](int i) {
        return gave_up_guessing(v[i]) && std::any_of(best.begin(), best.end(), [&](int k) {
            return quality_kl(v[k]) <= limit &&
                   (v[k].est_tok_s > v[i].est_tok_s ||
                    (!gave_up_guessing(v[k]) && v[k].est_tok_s >= v[i].est_tok_s * (1 - SAME_SPEED)));
        });
    };

    // of the models that are good enough, the best quality among those that are as fast as the fastest: an
    // estimate that is 5% higher does not decide between two models
    double top = 0;
    for (int i : best) {
        if (quality_kl(v[i]) <= limit && !gives_way(i)) {
            top = std::max(top, v[i].est_tok_s);
        }
    }
    int pick = -1;
    for (int i : best) {
        if (quality_kl(v[i]) > limit || gives_way(i) || v[i].est_tok_s < top * (1 - SAME_SPEED)) {
            continue;
        }
        if (pick < 0 || quality_kl(v[i]) < quality_kl(v[pick]) ||
            (quality_kl(v[i]) == quality_kl(v[pick]) && faster(v[i], v[pick]))) {
            pick = i;
        }
    }
    return pick;
}

// v1.2.6: `s` is the setup that v1.2.5 makes for a chat of `context` tokens. when so long a chat does not fit where the
// model runs with the usual one, this is the setup that keeps that place and forgets the oldest part instead. `exact`
// never forgets, so it stays as it is. when nobody typed a profile, `p` is the one that v1.2.5 ended on: `balanced` where the
// chat left the card no room to compute with `exact`, so the card may keep the model then too
static setup keep_place(const setup & s, const pc_facts & pc, const model_row & m, const profile_row & p, place where, int chats, int context,
                        int chat_bits) {
    if (p.name == "exact" || context <= LEAST_CHAT_MEMORY) {
        return s;
    }
    const setup usual = place_parts(pc, m, p, where, chats, DEFAULT_CONTEXT, chat_bits);
    // a card that only holds the every-word part is not faster than the processor alone: nothing is worth forgetting for it
    if (usual.where != place::cpu && !card_computes(usual)) {
        return s;
    }
    // nothing is forgotten while the chat fits: the same place and no worse an answer. a cache on the card that got smaller
    // or was lost to the chat costs speed, not a part of the chat
    if (s.where == usual.where && s.ans <= usual.ans && !s.chat_over_ram) {
        return s;
    }
    const int memory = chat_memory_for(pc, m, p, usual, context);
    if (memory >= context || memory < LEAST_CHAT_MEMORY) {
        return s; // all of it fits, or too little
    }
    return place_forgetting(pc, m, p, where, chats, memory, context, chat_bits);
}

// v1.2.6: the price switched guessing off, so the measured row, run with guessing, is not this setup's for
// apply_measured, and the plan's own numbers would show it slower than that run although this PC says that it is
// faster. the row says how fast the PC writes without guessing. else the switch could move the pick to another model
static void show_no_guess_speed(plan_result & r, const pc_facts & pc) {
    for (setup & s : r.setups) {
        if (s.speed_source == "measured" || !guessing_off_by_price(pc, s)) {
            continue; // "measured": the newest run was already one without guessing
        }
        const double tok_s = 1000 / price_row(pc, s)->no_guess_ms_token;
        if (s.est_tok_s > 0) {
            s.est_tok_s_full_chat *= tok_s / s.est_tok_s;
        }
        s.est_tok_s    = tok_s;
        s.speed_source = "measured";
    }
}

// v1.2.7: what one plan is made of, besides the facts of the PC (whose cards are those that this plan may use)
struct plan_scope {
    std::vector<place>    places;             // what is tried where nobody typed a place
    bool                  card_first = false; // see recommend()
    std::vector<pc_facts> measured;           // the PC with one group of untested cards each, that has a setup measured here:
                                              // these setups take part in the order and in the pick, the others do not
};

// v1.2.7: both setups use cards of the same kind. always true between two setups of cards that v1.2.6 planned
static bool same_cards(const setup & a, const setup & b) {
    return a.untested_card == b.untested_card && (!a.untested_card || (a.backend == b.backend && a.shared_card == b.shared_card));
}

// v1.2.7: a card of an untested type computes and this PC did not measure it
static bool no_speed(const setup & s) {
    return s.untested_card && s.speed_source != "measured";
}

// the rows of one plan, in the order of the list. moved = setups that had to run elsewhere when nobody typed a place: a "GPU"
// that became "hybrid" is the hybrid row again, unless there is none
static void make_list(plan_result & r, const std::vector<setup> & moved, const pc_facts & pc, const plan_scope & scope) {
    for (const auto & s : moved) {
        const auto listed = std::find_if(r.setups.begin(), r.setups.end(), [&](const setup & o) {
            return o.model == s.model && o.where == s.where && o.profile == s.profile && same_cards(o, s);
        });
        if (listed == r.setups.end()) {
            r.setups.push_back(s);
        } else if (scope.card_first && s.where == place::cpu) {
            listed->reason = s.reason; // v1.2.7: the card was asked for, so the processor's row says why it is not the card
        }
    }
    apply_measured(r, pc); // this PC's own speeds, before they order the list
    show_no_guess_speed(r, pc);
    // v1.2.7: only here, for the order: the plan's own number (as for a Vulkan card). plan_once takes it away again
    for (setup & s : r.setups) {
        s.est_tok_s = no_speed(s) ? s.est_tok_s_plan : s.est_tok_s;
    }
    std::stable_sort(r.setups.begin(), r.setups.end(), [](const setup & a, const setup & b) {
        return a.ans != b.ans ? a.ans < b.ans : a.est_tok_s > b.est_tok_s;
    });
}

// v1.2.7: this PC ran exactly this setup
static bool measured_here(const setup & s, const pc_facts & pc) {
    plan_result one;
    one.setups = { s };
    apply_measured(one, pc);
    return one.setups[0].speed_source == "measured";
}

// v1.2.7: the places of a group of untested cards: no split where they share the RAM
static std::vector<place> card_places(const pc_facts & group) {
    const card_fact & c = group.cards.front();
    return shares_ram(c) ? std::vector<place>{ place::gpu } : std::vector<place>{ place::hybrid, place::gpu };
}

// one plan with the profile that was typed, or with the one that recommended_profile gives every setup by itself
static plan_result plan_once(const pc_facts & facts, const user_choice & fixed, bool may_forget, const plan_scope & scope) {
    plan_result r;

    const model_row   * fixed_model   = fixed.model.empty()   ? nullptr : find_model(fixed.model);
    const profile_row * fixed_profile = fixed.profile.empty() ? nullptr : find_profile(fixed.profile);
    if ((!fixed.model.empty() && fixed_model == nullptr) || (!fixed.profile.empty() && fixed_profile == nullptr)) {
        return r;
    }

    // a place the user fixed is asked for even when this PC cannot offer it: place_parts answers with the nearest
    // one and says why
    const bool place_fixed = fixed.where != place::any;
    const auto places_of = [&](const std::vector<place> & open) { return place_fixed ? std::vector<place>{ fixed.where } : open; };
    // v1.2.7: the same for the measured setups of the untested cards, each group with the facts that hold only its cards
    struct way { const pc_facts * pc; place where; };
    std::vector<way> ways;
    for (place w : places_of(scope.places)) {
        ways.push_back({ &facts, w });
    }
    for (const pc_facts & group : scope.measured) {
        for (place w : places_of(card_places(group))) {
            ways.push_back({ &group, w });
        }
    }
    const int chats = fixed.chats_auto ? 1 : std::max(1, std::min(MAX_WORDS_PER_STEP, fixed.chats));
    // the chat length takes memory in the plan; only the speed of a full chat depends on it. v1.2.5: with --context
    // auto every setup is first placed at the usual length, then at its own longest chat
    const int context = fixed.context_auto || fixed.context <= 0 ?
                        DEFAULT_CONTEXT : std::max(MIN_CONTEXT, std::min(MAX_CONTEXT, fixed.context));

    std::vector<setup> changed;
    plan_result        whole;   // v1.2.6: the same rows as v1.2.5 makes them, nothing forgotten. they decide the model
    std::vector<setup> whole_changed;
    plan_result        seconds; // v1.2.6, --chats auto: the setups that have room for a second place, with it
    for (const auto & m : models()) {
        if (fixed_model != nullptr && fixed_model != &m) {
            continue;
        }
        for (const way & at : ways) {
            const pc_facts & pc = *at.pc;
            const place      w  = at.where;
            // v1.2.7: a setup of a group that is only here for what this PC measured
            const auto left_out = [&](const setup & o) {
                return &pc != &facts && (!o.untested_card || (o.changed_where && !place_fixed) || !measured_here(o, pc));
            };
            // who computes decides the profile, and that is known once the parts are placed. asked only once: on a
            // card where the cache just fits, a second answer could switch back
            const profile_row * p = nullptr;
            const auto at_length = [&](int length) {
                p = fixed_profile != nullptr ? fixed_profile : find_profile("exact");
                setup s = place_parts(pc, m, *p, w, chats, length, fixed.chat_bits);
                if (fixed_profile == nullptr && recommended_profile(s) != p->name) {
                    p = find_profile(recommended_profile(s));
                    s = place_parts(pc, m, *p, w, chats, length, fixed.chat_bits);
                }
                return s;
            };
            setup s = at_length(context);
            const int longest = longest_chat(pc, m, *p, s); // 0 = not even the usual length
            if (fixed.context_auto && longest > 0 && longest != s.context) {
                s = at_length(longest);
            }
            s.longest_chat = longest;
            const auto finish = [&](setup & o) {
                apply_rules(o, pc, m, *p, fixed.threads);
                // v1.2.7: the number without the question whether the card is of a tested type: it orders the list, and
                // apply_measured takes it out of a setup that must not show it
                o.est_tok_s           = expected_tok_s(o, pc, m, *p, 0);
                o.est_tok_s_full_chat = expected_tok_s(o, pc, m, *p, tokens_kept(o));
                o.est_read_tok_s      = estimate_read_tok_s(o, pc, m, *p);
            };
            finish(s);
            if (may_forget && !fixed.context_auto) {
                setup all = s; // to choose the model by, one that may stop as the chat grows is still no better than very slow
                all.ans   = all.chat_over_ram ? std::max(all.ans, answer::very_slow) : all.ans;
                if (!left_out(all)) {
                    (all.changed_where && !place_fixed ? whole_changed : whole.setups).push_back(all);
                }
                s = keep_place(s, pc, m, *p, w, chats, context, fixed.chat_bits);
                finish(s);
            }
            if (fixed.chats_auto) {
                // the same setup with a second place and the chat length that one place got
                setup two = s.chat_length > 0 ? place_forgetting(pc, m, *p, w, 2, s.chat_memory, s.chat_length, fixed.chat_bits) :
                                                place_parts(pc, m, *p, w, 2, s.context, fixed.chat_bits);
                finish(two);
                // v1.2.6: the price was measured with one chat, a benchmark has no other. a second place does not bring
                // guessing back
                if (two.guesses > 0 && guessing_off_by_price(pc, s)) {
                    without_guessing(two);
                    two.est_tok_s           = expected_tok_s(two, pc, m, *p, 0);
                    two.est_tok_s_full_chat = expected_tok_s(two, pc, m, *p, tokens_kept(two));
                    two.est_read_tok_s      = estimate_read_tok_s(two, pc, m, *p);
                }
                if (second_place_fits(s, two) && !left_out(s)) {
                    two.places = 2;
                    seconds.setups.push_back(two);
                }
                s.places = 1;
            }
            if (!left_out(s)) {
                (s.changed_where && !place_fixed ? changed : r.setups).push_back(s);
            }
        }
    }

    make_list(r, changed, facts, scope);
    if (r.setups.empty()) {
        return r;
    }
    int pick = -1;
    if (whole.setups.empty() && whole_changed.empty()) {
        pick = recommend(r.setups, fixed_model != nullptr, place_fixed, scope.card_first);
    } else {
        // v1.2.6: another model is a download of many GB, so what a chat forgets never decides the model. the one that
        // v1.2.5 recommends is taken, with that very setup when it holds the whole chat, else with its best one now
        make_list(whole, whole_changed, facts, scope);
        const setup & old = whole.setups[(size_t) recommend(whole.setups, fixed_model != nullptr, place_fixed, scope.card_first)];
        // all of the chat is only worth more at the same answer (WHOLE_CHAT_FIRST), so not when this model has a better one
        answer best = answer::cannot_run;
        for (const setup & s : r.setups) {
            best = s.model == old.model ? std::min(best, s.ans) : best;
        }
        // v1.2.7: the card was asked for and only the processor holds the whole chat: recommend() looks for the card's setup first
        const bool whole_first = WHOLE_CHAT_FIRST && (!scope.card_first || card_computes(old));
        for (int i = 0; whole_first && pick < 0 && i < (int) r.setups.size(); ++i) {
            const setup & s = r.setups[i];
            if (s.ans == best && keeps_whole_chat(s) && s.model == old.model && s.where == old.where && s.profile == old.profile &&
                s.changed_where == old.changed_where && same_cards(s, old)) {
                pick = i;
            }
        }
        if (pick < 0) {
            pick = recommend(r.setups, fixed_model != nullptr, place_fixed, scope.card_first, old.model);
        }
    }
    const auto first = r.setups.begin() + pick;
    std::rotate(r.setups.begin(), first, first + 1);
    r.recommended = 0;

    // the second place comes in last: the list and the pick are those of one chat, so that it never moves the model
    apply_measured(seconds, facts);
    for (setup & s : r.setups) {
        const auto two = std::find_if(seconds.setups.begin(), seconds.setups.end(), [&](const setup & o) {
            return o.model == s.model && o.where == s.where && o.profile == s.profile && o.changed_where == s.changed_where && same_cards(o, s);
        });
        if (two != seconds.setups.end()) {
            s = *two;
        }
        s.est_tok_s = no_speed(s) ? 0 : s.est_tok_s; // v1.2.7: the number was only for the order
    }
    return r;
}

// a is the worse start of two: by the answer, else the processor against a card, else only a warns that a chat may stop. where
// a card holds all of the model (else that warning comes with "very slow") a small shortage does not count
static bool worse_start(const setup & a, const setup & b) {
    if (a.ans != b.ans) {
        return a.ans > b.ans;
    }
    if ((a.where == place::cpu) != (b.where == place::cpu)) {
        return a.where == place::cpu;
    }
    const bool nearly_fits = a.ans < answer::very_slow && a.chat_ram_missing <= SMALL_CHAT_SHORTAGE;
    return a.chat_over_ram && !nearly_fits && !b.chat_over_ram;
}

// the plan of the cards in `pc`, whatever they are
static plan_result plan_cards(const pc_facts & pc, const user_choice & fixed, bool may_forget, const plan_scope & scope) {
    plan_result r = plan_once(pc, fixed, may_forget, scope);
    // an NVIDIA card gets `exact` when nobody typed a profile (recommended_profile). `exact` keeps the chat at 16 bit and
    // never forgets, so a long chat can cost it the card, the RAM or the start itself, where `balanced` still has room.
    // that shows only in the finished plan: when the one with `balanced` starts better, it is the plan. with the usual
    // chat length `exact` always stays, and a profile that was typed is never changed
    if (may_forget && fixed.profile.empty() && !fixed.context_auto && fixed.context > DEFAULT_CONTEXT && !r.setups.empty()) {
        user_choice typed = fixed;
        typed.profile     = "balanced";
        const plan_result b = plan_once(pc, typed, may_forget, scope);
        if (!b.setups.empty() && worse_start(r.setups[0], b.setups[0])) {
            return b;
        }
    }
    return r;
}

//
// v1.2.7: the cards of the other libraries, and cards that share the RAM
//

// the PC with only the cards that `keep` says yes to, every other fact unchanged
template <typename keep_card>
static pc_facts only_cards(const pc_facts & pc, const keep_card & keep) {
    pc_facts some = pc;
    some.cards.clear();
    std::copy_if(pc.cards.begin(), pc.cards.end(), std::back_inserter(some.cards), keep);
    return some;
}

// the usable cards of the untested types, each group (one library, own memory or shared) as the PC with only its cards. a
// separate card goes before built-in graphics, then the order of libraries(). library = what was typed with --library, "" =
// nothing: then OpenVINO is left out, it is planned only when it is asked for by name
static std::vector<pc_facts> untested_groups(const pc_facts & pc, const std::string & library) {
    std::vector<pc_facts> groups;
    for (const bool shared : { false, true }) {
        for (const auto & l : libraries()) {
            if (library.empty() ? l == "OpenVINO" : l != library) {
                continue;
            }
            const pc_facts g = only_cards(pc, [&](const card_fact & c) {
                return c.usable && !card_tested(c) && c.backend == l && shares_ram(c) == shared;
            });
            if (!g.cards.empty()) {
                groups.push_back(g);
            }
        }
    }
    return groups;
}

// the plan of one such group. with_cpu = the processor's setups are rows of it too, not only the way out where a model does
// not go on the card
static plan_result plan_group(const pc_facts & group, const user_choice & fixed, bool may_forget, bool with_cpu,
                              const std::vector<pc_facts> & measured = {}) {
    plan_scope scope;
    scope.places     = card_places(group);
    scope.card_first = true;
    scope.measured   = measured;
    if (with_cpu) {
        scope.places.insert(scope.places.begin(), place::cpu);
    }
    return plan_cards(group, fixed, may_forget, scope);
}

// how much the card does in a plan that was asked to use it: 2 = it computes, 1 = it holds a part, 0 = the processor alone
static int card_use(const plan_result & r) {
    if (r.setups.empty()) {
        return 0;
    }
    const setup & s = r.setups[(size_t) r.recommended];
    return card_computes(s) ? 2 : s.where != place::cpu ? 1 : 0;
}

// the same row of two plans
static bool same_row(const setup & a, const setup & b) {
    return a.model == b.model && a.where == b.where && a.profile == b.profile && same_cards(a, b);
}

static bool has_row(const std::vector<setup> & v, const setup & s) {
    return std::any_of(v.begin(), v.end(), [&](const setup & o) { return same_row(o, s); });
}

// this PC measured this setup of an untested card
static bool measured_untested(const setup & s) {
    return s.untested_card && !no_speed(s);
}

// a measured setup of an untested card into a finished list: by its answer and its speed, never before the pick
static void insert_by_speed(std::vector<setup> & v, const setup & s) {
    v.erase(std::remove_if(v.begin() + 1, v.end(), [&](const setup & o) { return same_row(o, s); }), v.end());
    v.insert(std::find_if(v.begin() + 1, v.end(), [&](const setup & o) { return o.ans != s.ans ? o.ans > s.ans : o.est_tok_s < s.est_tok_s; }), s);
}

// a library was typed and no card for it is there: every setup is the processor's, and says so
static void say_no_card(plan_result & r, const pc_facts & pc, const std::string & library) {
    static const std::vector<std::pair<std::string, std::string>> makers = { { "CUDA", "NVIDIA CUDA" }, { "ROCm", "AMD ROCm" },
        { "SYCL", "Intel SYCL" }, { "Metal", "Apple Metal" }, { "OpenVINO", "Intel OpenVINO" } };
    if (pc.card_probe != probe_state::ok) {
        return; // it is not known what is there, and the launcher says that by itself
    }
    std::string name = library;
    for (const auto & m : makers) {
        name = m.first == library ? m.second : name;
    }
    const std::string now    = "No graphics card that the " + name + " library can use was found, so the processor does the work. ";
    const std::string before = "No graphics card that aidevgen can use was found, so the processor does the work. "; // place_parts
    for (setup & s : r.setups) {
        if (s.ans != answer::cannot_run) {
            s.reason = now + (s.reason.compare(0, before.size(), before) == 0 ? s.reason.substr(before.size()) : s.reason);
        }
    }
}

plan_result make_plan(const pc_facts & pc, const user_choice & fixed) {
    return make_plan(pc, fixed, V126_FORGET);
}

plan_result make_plan(const pc_facts & pc, const user_choice & typed, bool may_forget) {
    user_choice fixed = typed;
    fixed.library     = library_of_option(typed.library); // "" stays ""
    if (!typed.library.empty() && fixed.library.empty()) {
        return plan_result(); // an unknown name, as with a model
    }

    // the cards that v1.2.6 knew. without a typed library and without other cards this is the whole plan, and it is the
    // plan of v1.2.6: nothing below ever changes a setup of it
    const pc_facts tested = only_cards(pc, [&](const card_fact & c) {
        return card_tested(c) && (fixed.library.empty() || c.backend == fixed.library);
    });
    const bool tested_there = std::any_of(tested.cards.begin(), tested.cards.end(), [](const card_fact & c) { return c.usable; });
    const std::vector<pc_facts> groups = fixed.where == place::cpu ? std::vector<pc_facts>() : untested_groups(pc, fixed.library);

    // the person asked for a card, by the library or by the place, and only untested ones are there: the first group that
    // can do it is planned like the cards of v1.2.6 are, together with the processor
    size_t lead = groups.size();
    if (!tested_there && (!fixed.library.empty() || fixed.where != place::any)) {
        int most = -1;
        for (size_t i = 0; i < groups.size(); ++i) {
            const int use = card_use(plan_group(groups[i], fixed, may_forget, true));
            if (use > most) {
                most = use;
                lead = i;
            }
        }
    }

    // the setups of every other group, to be listed after the plan
    std::vector<setup>    more;
    std::vector<pc_facts> measured;
    for (size_t i = 0; i < groups.size(); ++i) {
        // a split was asked for and another card can do it: not a row for a card that cannot
        if (i == lead || (fixed.where == place::hybrid && shares_ram(groups[i].cards.front()))) {
            continue;
        }
        bool any_measured = false;
        for (const setup & s : plan_group(groups[i], fixed, may_forget, false).setups) {
            if (s.untested_card) { // else the processor's, which is in the list already
                more.push_back(s);
                any_measured = any_measured || !no_speed(s);
            }
        }
        if (any_measured) {
            measured.push_back(groups[i]);
        }
    }

    const auto plan_with = [&](const pc_facts & main, const std::vector<pc_facts> & with) {
        if (lead < groups.size()) {
            return plan_group(main, fixed, may_forget, true, with);
        }
        plan_scope scope;
        scope.places   = possible_places(main);
        scope.measured = with;
        return plan_cards(main, fixed, may_forget, scope);
    };
    const pc_facts & main = lead < groups.size() ? groups[lead] : tested;
    plan_result      r    = plan_with(main, measured);
    // a measured setup of an untested card may be the pick itself. where it is not, it must not move the pick from one setup to
    // another either (its speed is a bar that others are held against): then the pick is the one without its row, and it is
    // only listed. not where that pick is the very setup that was measured: its row says how fast it really is
    if (std::any_of(r.setups.begin(), r.setups.end(), measured_untested) && !measured_untested(r.setups[0])) {
        pc_facts bare = main;
        bare.measured.erase(std::remove_if(bare.measured.begin(), bare.measured.end(), [](const measured_speed & m) { return !m.library.empty(); }),
                            bare.measured.end());
        std::vector<setup> rows;
        std::copy_if(r.setups.begin(), r.setups.end(), std::back_inserter(rows), measured_untested);
        plan_result without = plan_with(bare, {});
        if (!without.setups.empty() && !has_row(rows, without.setups[0])) {
            r = without;
            for (const setup & s : rows) {
                insert_by_speed(r.setups, s);
            }
        }
    }
    if (!fixed.library.empty() && !tested_there && groups.empty() && fixed.where != place::cpu) {
        say_no_card(r, pc, fixed.library);
    }
    for (const setup & s : more) {
        if (!r.setups.empty() && !has_row(r.setups, s)) { // a measured one is there already
            r.setups.push_back(s);
        }
    }
    return r;
}

} // namespace aidev_plan
