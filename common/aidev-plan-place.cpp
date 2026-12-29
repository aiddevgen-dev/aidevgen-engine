// aidevgen v1.2.4: where the parts of a model go on this PC (the ladder) and the four answers.
// v1.2.5: the chat memory by precision, what a short card gives up, the longest chat.
// v1.2.6: a chat that is longer than its memory: how much of it stays, and the setup that goes on with it.
// v1.2.7: cards of the other libraries (placed as a Vulkan card is), and cards that share the RAM: everything or nothing.
// see aidev-plan.h for the contract. "notes x.y" = section x.y of our measurement notes of 2026-12-25 (not in this repository), measured on the
// test PC (Ryzen 9 5900X, 64 GB, RTX 3060 12 GB, Windows 10) in December 2026.
//
// all sizes in this file are MiB unless a name says otherwise. the sizes of a model come from its table row,
// everything else is one of the constants below.

#include "aidev-plan.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace aidev_plan {

//
// constants to tune after measuring on the PC
//

// RAM the engine needs besides the weights (conversation memory, buffers, the server itself): the design's
// table (3.1) minus the part sizes gives 1.7 to 1.8 GiB on the CPU and 1.7 to 2.1 GiB hybrid.
// checked on the test PC against the engine's own peak memory (Cherry, Kiwi and Durian hybrid, Durian on the
// CPU): the plan's RAM need was within 0.2 GiB
static const int CPU_WORK_MIB    = 1792;
static const int HYBRID_WORK_MIB = 2000; // also used for gpu (not measured there)
// card memory besides the weights, one chat, -ub 1024: Mango used 3050 MiB besides its cache on the RTX 3060
static const int CARD_WORK_MIB   = 1108;
// Vulkan's buffers are larger: 533-542 against 204-227 MiB at 512 words per batch (RTX 3060); the part for
// 1024 words is an estimate
static const int VULKAN_MORE_WORK_MIB = 512;
// each further chat: 220 MiB of conversation memory for 8192 words + 70 MiB of state (RTX 3060 log)
static const int CHAT_WORK_MIB   = 300;

// the constants above hold 16 bit chats of DEFAULT_CONTEXT tokens, counted as v1.2.4 did (context_mib). this is what
// chats of this length and precision take more, on the card when the every-word part is there, else in RAM. short
// chats and the small precisions make it negative: they leave some free
static int64_t chat_more(int chats, int context, int bits, bool on_card) {
    return (int64_t) chats * (chat_memory_mib(context, bits, on_card) - context_mib(DEFAULT_CONTEXT));
}

// v1.2.5: what a card gives up when its memory is short, in this order: the first row that fits is taken. the order
// is the order of the rows, so two steps are turned around by swapping them.
// (a) before (b) was measured (2026-12-25, the speed test's questions, Durian, card + RAM, pairs with the same card
// memory): one guess beat 580 MiB more cache by 19% to 33%, at 2000 and at 1000 MiB of cache.
// after the last row comes less on the card: no cache there, then the processor alone (place_at)
struct card_step {
    int guesses;    // words guessed ahead that the cache still holds
    int min_cache;  // MiB: a smaller cache was no gain with this many guesses (1000 with guesses: v1.2.4's own
                    // measurement; 600 without: notes 5.1, 64 tokens per second against 67 at 900 and 1000 MiB)
    int read_batch; // -ub: tokens read at once
};
static const card_step CARD_STEPS[] = {
    { 3, 1000, 1024 }, // (a) a smaller cache while it still holds the guesses
    { 2, 1000, 1024 }, // (a)
    { 1, 1000, 1024 }, // (a)
    { 0, 1000, 1024 }, // (b) no guessing
    { 0, 1000, 512  }, // (c) a smaller reading batch: replies stay as fast, reading a text gets slower
    { 0, 1000, 256  }, // (c)
    { 0, 600,  256  }, // (d) the smallest cache that was run
};
static const int USUAL_READ_BATCH = 1024;
static const int MOST_GUESSES     = 3; // the deepest that was measured, as in aidev-plan-rules.cpp
// card memory that a setup without guessing does not take: Kiwi and Durian 536 to 623 MiB less at the end of a reply,
// the same for 1 and for 3 guesses (notes 2.3). the guessing layer's experts are the larger part of it
static const int NO_GUESS_CARD_MIB = 580;
// card memory that a smaller reading batch does not take (notes 5.1, Durian, NVIDIA; on other cards an estimate)
static const int BATCH_512_LESS_MIB = 139;
static const int BATCH_256_LESS_MIB = 192;

// what a screen and the desktop take of a card: 820 to 1020 MiB on the test PC. used when the free memory
// of a card is not known
static const int SCREEN_SHARE_MIB = 922;
// room left on the card next to the cache: "cache = free - 3600 MiB" fitted in the 6 GB and 8 GB stand-ins,
// and 3600 minus Durian's first part is this
static const int CACHE_SPARE_MIB = 650;
// room left on each card when the whole model goes there: the margin of the engine's own fitting (1024 MiB).
// it keeps Durian off a 16 GB card with a screen (0.2 GiB would be left) and lets Kiwi on a 12 GB one (1.4)
static const int FULL_SPARE_MIB  = 1024;

// RAM the system and the other programs need: about 4 GiB on Windows (design 3.1)
static const int WINDOWS_SHARE_MIB = 4096;
static const int LINUX_SHARE_MIB   = 3072; // estimate: a Linux desktop and the browser tab of the chat page
// with a mapped file the engine keeps experts in RAM up to total - max(4 GiB, a fifth of the total)
// (pre_floor_budget in src/aidev-ramtier.cpp)
static const int TIER_RESERVE_MIB  = 4096;
static const int TIER_RESERVE_PART = 5;
static const int TIER_MIN_MIB      = 256; // the engine always leaves the experts this much (same file)
// true: RAM also keeps the experts that the card's cache holds (harvest in src/aidev-ramtier.cpp), so the two
// do not add up. false once the engine stops doing that
static const bool TIER_HOLDS_CARD_EXPERTS = true;

// v1.2.5: saved states of a chat in RAM (notes 3.5). a chat of 120,000 tokens took 3.9 GB more RAM than a short one
// where a card computes: the engine's 32 states of 70 MiB, and 15 MiB for every 1,000 tokens that are in the chat.
// only for chats longer than DEFAULT_CONTEXT: the work space above was measured with chats of that length. not for the
// processor alone: there the count without it was within 0.3 GiB at 131k tokens (notes 5.4)
static const int ENGINE_STATES      = 32; // what the engine keeps when it is not told a number (common.h)
static const int STATE_MIB          = 70;
static const int LONG_CHAT_MIB_1000 = 15;
// where RAM is short: the newest state only, as in v1.2.4 with a mapped file. every profile but exact also keeps the
// state after the system prompt, and that needs a second one (measured with everything on the card: 2 states gave the
// same 52 replies as 32, design notes). going back far in a chat then reads more of it again
static const int FEW_STATES_EXACT = 1;
static const int FEW_STATES       = 2;

// v1.2.5: what Windows has to promise a start besides its RAM and its card memory (notes 2.4: 2.4 GiB without guessing,
// 4.6 to 6 GiB with it, the middle is taken)
static const int PROMISE_MORE_MIB       = 2400;
static const int PROMISE_MORE_GUESS_MIB = 5300;

// prompt cache in RAM: the rule of v1.2.3 (cache_ram_mib in launcher-core.cpp)
static const int PROMPT_CACHE_FLOOR_MIB = 1024;
static const int PROMPT_CACHE_CAP_MIB   = 8192;
static const int PROMPT_CACHE_KEEP_MIB  = 8192; // stays free besides the whole file

// what was really run on the test PC (Ryzen 9 5900X, 64 GB, RTX 3060 12 GB). only for `tested_kind`
static const int    TESTED_CARD_MIB    = 12288; // the largest card; 4, 6 and 8 GB were stand-ins on it
static const int    TESTED_CACHE_MIB   = 1000;  // the smallest cache that was a gain with guessing
static const int    TESTED_CACHE_NO_GUESS_MIB = 600; // the same without guessing (notes 5.1)
static const int    TESTED_CHATS       = 4;
static const double TESTED_TIER_SHARE  = 0.85;  // RAM held to 12 GB: 10.6 of Durian's 12.0 GiB of experts
static const bool   TESTED_ALL_ON_CARD = true;  // Kiwi ran completely on the 12 GB card (published engine)
// chat lengths that were run (2026-12-24, one chat, memory after loading, a long text read, its start recalled):
// 16k, 32k, 64k and 128k with Cherry on card + RAM; 16k, 32k and 64k with Kiwi on the processor (reading 64k took
// 12.7 minutes there). not run: longer chats, a long chat with everything on the card, several long chats at once
static const int    TESTED_CONTEXT_CARD = 131072;
static const int    TESTED_CONTEXT_CPU  = 65536;

// sizes people know. a PC reports a little less than its size: up to half a GiB of RAM (the launcher's old
// tolerance), a few MiB on a card
static const std::vector<int> RAM_SIZES_GB  = { 8, 12, 16, 24, 32, 48, 64, 96, 128 };
static const std::vector<int> CARD_SIZES_GB = { 2, 4, 6, 8, 12, 16, 20, 24, 32, 48 };
static const int RAM_REPORT_GAP_MIB  = 512;
static const int CARD_REPORT_GAP_MIB = 64;

//
// numbers as text
//

// the smallest size people know that holds `need`, in GB
static int known_size(int64_t need, const std::vector<int> & sizes, int report_gap) {
    for (int gb : sizes) {
        if ((int64_t) gb * 1024 - report_gap >= need) {
            return gb;
        }
    }
    return (int) ((need + report_gap + 1023) / 1024);
}

// a "16 GB" PC reports a little under 16 GiB and should read as 16
static int whole_gb(int64_t mib) {
    return (int) ((mib + 512) / 1024);
}

static std::string gb(int n) {
    return std::to_string(n) + " GB";
}

// one decimal, rounded up for a need and down for what is there, so that "needs X, has Y" never shows X = Y
static std::string tenth_gb(double v, bool up) {
    char buf[32];
    snprintf(buf, sizeof(buf), "%.1f GB", (up ? std::ceil(v * 10 - 1e-9) : std::floor(v * 10 + 1e-9)) / 10);
    return buf;
}

// a share that is not everything never reads as 100%
static std::string percent(double share) {
    return std::to_string(share < 1 ? std::min((int) std::lround(share * 100), 99) : 100) + "%";
}

//
// the cards
//

// memory of a card that the engine can use
static int64_t card_room(const card_fact & c) {
    if (c.mem_free > 0) {
        return (int64_t) ((c.mem_total > 0 ? std::min(c.mem_free, c.mem_total) : c.mem_free) / MiB);
    }
    return std::max<int64_t>(0, (int64_t) (c.mem_total / MiB) - SCREEN_SHARE_MIB);
}

struct card_look {
    std::vector<const card_fact *> cards; // usable cards of one backend, the largest first; empty = none
    bool    not_cuda      = false; // what was measured on NVIDIA cards does not hold: Vulkan, v1.2.7: every other library too
    bool    shared        = false; // v1.2.7: the card's memory is the RAM (one card then, never a cache and never a split)
    int     bits          = 16;    // precision of the chat memory on these cards
    int64_t first         = 0;     // steps 1 and 2 of the ladder + work space: a card must hold this to help
    int64_t all           = 0;     // the same + all experts
    const card_step * step = nullptr; // what the card had to give up for its cache; nullptr = there is no cache
    int64_t beside        = 0;     // what the card holds besides the cache: `first` without what `step` gave up
    bool    holds_first   = false; // the main (first) card alone
    bool    holds_all     = false; // all cards together, with spare room
    int     cache         = 0;     // experts next to `first` on the main card; 0 = too few to be useful
    bool    had_cache     = false; // v1.2.4 gave this card a cache (two words, counted with its larger chat memory)
    bool    guess_on_card = true;  // hybrid: the guessing layer's experts are on the card
};

// v1.2.7: the card's memory is the RAM. OpenVINO always counts as such a card: the engine gives it the whole model or nothing
static bool shares_ram(const card_fact & c) {
    return c.shared_memory || c.backend == "OpenVINO";
}

// v1.2.7: a card of this library keeps 16 bit chat memory unless the person typed another value. 4 and 8 bit were never run
// with the new libraries; for Vulkan the switch decides, as in v1.2.6
static bool keeps_16_bit(const std::string & backend) {
    return other_card_keeps_16_bit(backend) || (backend != "CPU" && backend != "CUDA" && backend != "Vulkan");
}

// v1.2.7: a card of a type that v1.2.6 planned is there. then the others are not looked at: make_plan plans each group of
// them for itself, with facts that hold only that group
static bool has_tested_card(const pc_facts & pc) {
    return std::any_of(pc.cards.begin(), pc.cards.end(), [](const card_fact & c) { return c.usable && card_tested(c); });
}

// the engine looks experts up on the card only while the words of a step fit the places that each layer has,
// and it adds one place per layer itself (src/llama-moe-cache.cpp)
static int cache_for_words(const model_row & m, const profile_row & p, int words) {
    const int64_t places = std::min<int64_t>(EXPERTS_PER_LAYER, (int64_t) words * p.experts + 1);
    return (int) ((m.experts_mib * places + EXPERTS_PER_LAYER - 1) / EXPERTS_PER_LAYER);
}

// the guesses that a step has room for beside the words of the chats (the engine's own limit)
static int most_guesses(int chats) {
    return std::max(0, std::min(MOST_GUESSES, MAX_WORDS_PER_STEP / chats - 1));
}

// what a step of the ladder leaves free on the card
static int64_t step_saves(const card_step & st, const model_row & m, bool not_cuda) {
    // with Vulkan the guessing layer's experts are in RAM and were not counted on the card
    const int64_t no_guess = std::max(0, NO_GUESS_CARD_MIB - (not_cuda ? m.guess_experts_mib : 0));
    return (st.guesses > 0 ? 0 : no_guess) + (st.read_batch <= 256 ? BATCH_256_LESS_MIB : st.read_batch <= 512 ? BATCH_512_LESS_MIB : 0);
}

// what a lower step of the ladder takes away after a failed start
struct step_limits {
    int  max_cache = INT_MAX;
    bool map_file  = false; // use the mapped file even if RAM looks large enough
};

// user_bits = what was typed with --chat-bits, 0 = nothing
static card_look look_at_backend(const pc_facts & pc, const std::string & backend, const model_row & m, const profile_row & p, int chats, int context,
                                 int user_bits, const step_limits & lim, bool tested_only) {
    card_look r;
    for (const auto & c : pc.cards) {
        if (c.usable && c.backend == backend && (!tested_only || card_tested(c))) {
            r.cards.push_back(&c);
        }
    }
    // v1.2.7: of an untested library a separate card goes before built-in graphics. two cards that share the RAM do not add
    // up, their memory is the same one: the first in the list ("best first") is used
    if (std::any_of(r.cards.begin(), r.cards.end(), [](const card_fact * c) { return shares_ram(*c); })) {
        const auto own = std::stable_partition(r.cards.begin(), r.cards.end(), [](const card_fact * c) { return !shares_ram(*c); });
        r.shared       = own == r.cards.begin();
        r.cards.erase(r.shared ? r.cards.begin() + 1 : own, r.cards.end());
    }
    std::stable_sort(r.cards.begin(), r.cards.end(), [](const card_fact * a, const card_fact * b) {
        return std::max(a->mem_total, a->mem_free) > std::max(b->mem_total, b->mem_free);
    });

    // the option that pins the guessing layer's experts to the card is for CUDA only; with Vulkan they stay in
    // RAM like the others. v1.2.7: a card of a new library is counted like a Vulkan card (nothing was measured on one)
    r.not_cuda = backend != "CUDA";
    // 8 and 4 bit were run on NVIDIA cards only: another card keeps 16 bit unless the person typed a value. v1.2.6: with
    // V126_VULKAN_4BIT it takes the profile's own, as an NVIDIA card does (16 for exact)
    r.bits = keeps_16_bit(backend) && !valid_chat_bits(user_bits) ? 16 : chat_bits_of(p, user_bits);
    // this is the END of a reply with a full chat: the work space was read from the card after replies, and the engine
    // takes the chat memory for the whole length. so a card that holds it at the start never overflows later. Windows
    // would move what does not fit to RAM without a word, and a reply is then 2.5 to 3.2 times slower (notes 2.5)
    const int64_t work = CARD_WORK_MIB + (r.not_cuda ? VULKAN_MORE_WORK_MIB : 0) + (int64_t) (chats - 1) * CHAT_WORK_MIB +
                         chat_more(chats, context, r.bits, true);
    r.first  = m.every_word_mib + (r.not_cuda ? 0 : m.guess_experts_mib) + work;
    r.beside = r.first;
    r.all    = m.every_word_mib + m.guess_experts_mib + m.experts_mib + work;
    if (r.cards.empty()) {
        return r;
    }

    int64_t together = 0;
    for (const card_fact * c : r.cards) {
        together += std::max<int64_t>(0, card_room(*c) - FULL_SPARE_MIB);
    }
    r.holds_all = together >= r.all;
    if (r.shared) {
        return r; // v1.2.7: no cache and no part of the model there: it would be a copy of what the RAM holds anyway
    }

    const int64_t room = card_room(*r.cards.front());
    const int     most = most_guesses(chats);
    for (const card_step & st : CARD_STEPS) {
        if (st.guesses > most) {
            continue; // more words than a step can have, whatever the card
        }
        const int64_t beside = r.first - step_saves(st, m, r.not_cuda);
        const int64_t left   = std::min<int64_t>({ m.experts_mib, room - beside - CACHE_SPARE_MIB, lim.max_cache });
        // the cache holds the words of a whole step, else they throw out each other's experts
        if (left >= std::min(m.experts_mib, std::max(st.min_cache, cache_for_words(m, p, chats * (1 + st.guesses))))) {
            r.step   = &st;
            r.beside = beside;
            r.cache  = (int) left;
            break;
        }
    }
    r.holds_first = room >= r.first || r.cache > 0;
    const int64_t first_v124 = r.first - chat_more(chats, context, r.bits, true) + (int64_t) chats * (context_mib(context) - context_mib(DEFAULT_CONTEXT));
    r.had_cache = room - first_v124 - CACHE_SPARE_MIB >= cache_for_words(m, p, std::max(2, chats));
    // no useful cache = the CPU computes the experts. the guessing layer's experts then stay in RAM too: the
    // 4 GB stand-in was run that way, and it gives such a small card the spare room it needs
    r.guess_on_card = !r.not_cuda && r.cache > 0;
    return r;
}

// what a group of cards gives the asked place: 2 = everything on the cards, 1 = the every-word part, 0 = no help
static int card_level(const card_look & r, place asked) {
    return asked == place::gpu && r.holds_all ? 2 : r.holds_first ? 1 : 0;
}

// how far down the ladder a card went: 0 = its cache still holds guesses (or this many chats have none anyway), else
// the row it ended on, and more than any row when it has no cache
static int steps_down(const card_look & r, int chats) {
    if (r.step == nullptr) {
        return INT_MAX;
    }
    const bool usual = r.step->guesses >= std::min(1, most_guesses(chats)) && r.step->read_batch == USUAL_READ_BATCH;
    return usual ? 0 : (int) (r.step - CARD_STEPS);
}

// the engine uses the cards of one backend. of those that can help: first the one that holds everything the asked
// place needs. after that CUDA stays whenever its card has room for an expert cache and guesses: it is estimated
// faster than a larger card of another maker then (the cache on Vulkan is not tested). a NVIDIA card that had to give
// up guessing gives way to a card that gives up less, or as much with a larger cache, so a tiny NVIDIA card does not
// hide a large card of another maker. where v1.2.4 had a cache on the NVIDIA card, that card stays
static card_look look_at_cards(const pc_facts & pc, const model_row & m, const profile_row & p, int chats, int context, int user_bits, place asked,
                               const step_limits & lim = step_limits()) {
    const bool tested_only = has_tested_card(pc);
    std::vector<std::string> backends = { "CUDA" };
    for (const auto & c : pc.cards) {
        if (c.usable && (!tested_only || card_tested(c)) && std::find(backends.begin(), backends.end(), c.backend) == backends.end()) {
            backends.push_back(c.backend);
        }
    }
    card_look best;
    card_look none; // no backend can help: the first one that has a card, for the numbers in the sentence
    for (const auto & b : backends) {
        const card_look r = look_at_backend(pc, b, m, p, chats, context, user_bits, lim, tested_only);
        if ((r.holds_first || r.holds_all) &&
            (best.cards.empty() || card_level(r, asked) > card_level(best, asked) ||
             (card_level(r, asked) == card_level(best, asked) && !best.had_cache && steps_down(best, chats) > 0 &&
              (steps_down(r, chats) < steps_down(best, chats) || (steps_down(r, chats) == steps_down(best, chats) && r.cache > best.cache))))) {
            best = r;
        }
        if (none.cards.empty() && (b == "CUDA" || !r.cards.empty())) {
            none = r;
        }
    }
    return best.cards.empty() ? none : best;
}

std::vector<place> possible_places(const pc_facts & pc) {
    // v1.2.7: a card that shares the RAM offers no split. an OpenVINO card offers nothing here: it is planned only when it is
    // asked for by name (--library openvino)
    bool card = false, split = false;
    for (const auto & c : pc.cards) {
        if (c.usable && (card_tested(c) || c.backend != "OpenVINO")) {
            card  = true;
            split = split || !shares_ram(c);
        }
    }
    std::vector<place> v = { place::cpu };
    if (split) {
        v.push_back(place::hybrid);
    }
    if (card) {
        v.push_back(place::gpu);
    }
    return v;
}

//
// RAM
//

static int system_share(const pc_facts & pc) {
    return pc.windows ? WINDOWS_SHARE_MIB : LINUX_SHARE_MIB;
}

static int few_states(const profile_row & p) {
    return p.name == "exact" ? FEW_STATES_EXACT : FEW_STATES;
}

// v1.2.5: RAM of the saved states of long chats, `states` for each chat (see ENGINE_STATES)
static int64_t states_ram(place where, int chats, int context, int states) {
    if (where == place::cpu || context <= DEFAULT_CONTEXT) {
        return 0;
    }
    return chats * ((int64_t) states * STATE_MIB + (int64_t) context * LONG_CHAT_MIB_1000 / 1000);
}

// v1.2.5: RAM that the chats alone take when they are full: the chat memory where the processor computes, a long chat's
// saved states (few of them) where a card does. bits = precision of the chat memory when it is in RAM
static int64_t chat_ram(const profile_row & p, place where, int chats, int context, int bits) {
    return where == place::cpu ? (int64_t) chats * chat_memory_mib(context, bits, false) : states_ram(where, chats, context, few_states(p));
}

// RAM that is used for every word, so a PC with less is very slow: nothing of it can stay on the drive
static int64_t ram_always(const model_row & m, const profile_row & p, place where, int chats, int context, int bits) {
    return where == place::cpu ? m.every_word_mib + CPU_WORK_MIB + chat_more(chats, context, bits, false) :
                                 HYBRID_WORK_MIB + chat_ram(p, where, chats, context, bits);
}

// every expert has its place on the card (all of the model is there, or a cache that holds them all): no reply waits for
// RAM or the drive. the saved states of a long chat are written while the chat grows and only read when it goes back, so
// where they do not fit the replies are as fast and the chat may stop: a warning (chat_over_ram), not a slow setup
static bool all_on_card(const model_row & m, const setup & s) {
    return s.experts_on_card || (m.experts_mib > 0 && s.card_cache_mib >= m.experts_mib);
}

// RAM that the chats alone may take, of the `usable` MiB that programs have. beside a card that holds every expert it is
// what the engine's own work space leaves (where not even that fits the setup is very slow, and that says enough)
static int64_t room_for_chats(const model_row & m, const setup & s, int64_t usable) {
    return std::max<int64_t>(0, usable - (all_on_card(m, s) && usable >= HYBRID_WORK_MIB ? HYBRID_WORK_MIB : 0));
}

// RAM besides the experts of the 40 layers, the lookup table and the saved states
static int64_t ram_base(const model_row & m, place where, int chats, int context, int bits, bool guess_on_card) {
    if (where == place::cpu) {
        return m.every_word_mib + m.guess_experts_mib + m.word_table_mib + CPU_WORK_MIB + (int64_t) (chats - 1) * CHAT_WORK_MIB +
               chat_more(chats, context, bits, false);
    }
    return m.word_table_mib + HYBRID_WORK_MIB + (where == place::hybrid && !guess_on_card ? m.guess_experts_mib : 0);
}

// RAM for no reads from the drive, without the system's share, when the chat is full. in hybrid the engine keeps all
// experts in RAM, also those that the card's cache holds
static int64_t ram_full(const model_row & m, place where, int chats, int context, int bits, bool guess_on_card, bool lazy_lookup, int states) {
    return ram_base(m, where, chats, context, bits, guess_on_card) + (where == place::gpu ? 0 : m.experts_mib) +
           (lazy_lookup ? 0 : m.lookup_table_mib) + states_ram(where, chats, context, states);
}

// `look` was made with the same context. cpu_bits = precision of the chat memory when it is in RAM. few saved states are
// enough for full speed, more of them only when there is RAM for it
static level_need need_of(const pc_facts & pc, const model_row & m, const profile_row & p, place asked, int chats, int context, int cpu_bits,
                          bool lazy_lookup, const card_look & look) {
    // v1.2.7: on shared memory there is no split, and what the card holds is in the RAM too
    const place   where  = asked == place::hybrid && look.shared ? place::gpu : asked;
    const int64_t shared = where != place::cpu && look.shared ? look.all : 0;
    level_need n;
    n.ram = (uint64_t) (system_share(pc) + ram_full(m, where, chats, context, cpu_bits, look.guess_on_card, lazy_lookup, few_states(p)) + shared) * MiB;
    if (where != place::cpu) {
        n.card = (uint64_t) (SCREEN_SHARE_MIB + (where == place::gpu ? look.all : look.beside)) * MiB;
    }
    return n;
}

static int context_or_default(int context) {
    return context > 0 ? context : DEFAULT_CONTEXT;
}

level_need full_speed_need(const pc_facts & pc, const model_row & m, const profile_row & p, place where, int chats, bool lazy_lookup, int context, int chat_bits) {
    const int n = std::max(1, chats);
    const int c = context_or_default(context);
    const place at = where == place::any ? place::cpu : where;
    return need_of(pc, m, p, at, n, c, chat_bits_of(p, chat_bits), lazy_lookup, look_at_cards(pc, m, p, n, c, chat_bits, at));
}

// old prompts that the engine keeps in RAM: only from RAM that the model and longer chats can never need
static int prompt_cache(const pc_facts & pc, const model_row & m, place where, int chats, int context, int bits, int states, bool ram_short) {
    const int64_t left = ((int64_t) pc.ram_total - (int64_t) m.file_bytes) / (int64_t) MiB - PROMPT_CACHE_KEEP_MIB -
                         (where == place::cpu ? chat_more(chats, context, bits, false) : states_ram(where, chats, context, states));
    if (ram_short || left < PROMPT_CACHE_FLOOR_MIB) {
        return 0;
    }
    return (int) std::min<int64_t>(left, PROMPT_CACHE_CAP_MIB);
}

//
// the drive
//

static bool slow_drive(const pc_facts & pc) {
    return pc.model_drive == drive_kind::hdd || pc.model_drive == drive_kind::removable;
}

int64_t download_left(const pc_facts & pc, const model_row & m) {
    if (!pc.downloads_known) {
        return -1;
    }
    if (std::find(pc.downloaded.begin(), pc.downloaded.end(), m.id) != pc.downloaded.end()) {
        return 0;
    }
    uint64_t there = 0; // a download that was interrupted goes on where it stopped
    for (const auto & part : pc.part_bytes) {
        if (part.first == m.id) {
            there = part.second;
        }
    }
    return (int64_t) (there < m.file_bytes ? m.file_bytes - there : 0);
}

// the only refusal
static bool no_room_on_drive(const pc_facts & pc, const model_row & m) {
    const int64_t left = download_left(pc, m);
    return left > 0 && pc.drive_free > 0 && pc.drive_free < (uint64_t) left;
}

//
// sentences
//

// a chat length as people read it: "64k", "10000 tokens"
static std::string length_text(int tokens) {
    return context_text(tokens) + (tokens % 1024 == 0 ? "" : " tokens");
}
static std::string chat_length(const setup & s) {
    return length_text(s.context);
}

// v1.2.6: a chat that goes on past its memory: how much of it stays and where that is. the system prompt at its start is
// kept too, so it is not only the newest part
static std::string forget_sentence(const setup & s) {
    const std::string size = chat_gb_text(s.chat_memory, s.chats, s.chat_bits, s.where != place::cpu);
    return (s.chats > 1 ? std::to_string(s.chats) + " chats of " + length_text(s.chat_length) + " each are" :
                          "A chat length of " + length_text(s.chat_length) + " is") +
           " more than there is room for here, so " + length_text(s.chat_memory) + (s.chats > 1 ? " of each stay" : " of it stay") +
           " word for word: the start and the newest part (" + size + " of " +
           (s.where == place::cpu || s.shared_card ? "RAM" : s.experts_on_card && s.devices.size() > 1 ? "the cards" : "the card") +
           "). What is between them is forgotten.";
}

// what the chat length takes, said only when it is not the usual one. `so` = what it changed, "" = nothing to add
static std::string chat_sentence(const setup & s, const std::string & so = "") {
    if (s.chat_length > 0) {
        return forget_sentence(s);
    }
    if (s.context == DEFAULT_CONTEXT) {
        return "";
    }
    const std::string size = chat_gb_text(s.context, s.chats, s.chat_bits, s.where != place::cpu);
    return (s.chats > 1 ? std::to_string(s.chats) + " chats of " + chat_length(s) + " each take " : "A chat length of " + chat_length(s) + " takes ") +
           size + " of " + (s.where == place::cpu || s.shared_card ? "RAM" : s.experts_on_card && s.devices.size() > 1 ? "the cards" : "the card") + so + ".";
}

// in front of a card size that a model needs: another chat length is part of that number
static std::string with_chat_length(const setup & s) {
    if (s.chat_length > 0) {
        return "With " + length_text(s.chat_memory) + (s.chats > 1 ? " of each chat" : " of a chat") + " in memory, ";
    }
    if (s.context == DEFAULT_CONTEXT) {
        return "";
    }
    return s.chats > 1 ? "With " + std::to_string(s.chats) + " chats of " + chat_length(s) + " each, " : "With a chat length of " + chat_length(s) + ", ";
}

// why the whole model does not go on the card(s)
static std::string not_all_sentence(const model_row & m, const setup & s, const card_look & look) {
    const std::string who = with_chat_length(s) + m.name;
    const int n     = (int) look.cards.size();
    int64_t   total = 0;
    int64_t   room  = 0;
    for (const card_fact * c : look.cards) {
        total += (int64_t) (c->mem_total / MiB);
        room  += card_room(*c);
    }
    const std::string then = ", so card and RAM work together.";
    if (n > 1) {
        return who + " needs " + tenth_gb((look.all + (int64_t) n * FULL_SPARE_MIB) / 1024.0, true) +
               " free on the graphics cards to fit completely. The " + std::to_string(n) + " cards have " +
               tenth_gb(room / 1024.0, false) + " free" + then;
    }
    const int64_t need = look.all + FULL_SPARE_MIB;
    const int     size = known_size(need + SCREEN_SHARE_MIB, CARD_SIZES_GB, CARD_REPORT_GAP_MIB);
    if (total == 0 || whole_gb(total) >= size || total >= need + SCREEN_SHARE_MIB) {
        // the card is large enough, but other programs use it: only the free part explains it
        return who + " needs " + tenth_gb(need / 1024.0, true) + " free on the graphics card to fit completely. This card has " +
               tenth_gb(room / 1024.0, false) + " free" + then;
    }
    return who + " needs a graphics card with " + gb(size) + " to fit completely. This card has " + gb(whole_gb(total)) + then;
}

// why the card(s) cannot help at all
static std::string no_help_sentence(const pc_facts & pc, const model_row & m, const setup & s, const card_look & look) {
    const std::string then = ", so the processor does the work.";
    if (look.cards.empty()) {
        return (pc.card_probe == probe_state::failed || pc.card_probe == probe_state::timed_out ?
                "The graphics card could not be checked" : "No graphics card that aidevgen can use was found") + then;
    }
    const std::string who = with_chat_length(s) + m.name;
    const int64_t total = (int64_t) (look.cards.front()->mem_total / MiB);
    const int     size  = known_size(look.first + SCREEN_SHARE_MIB, CARD_SIZES_GB, CARD_REPORT_GAP_MIB);
    if (total == 0 || whole_gb(total) >= size || total >= look.first + SCREEN_SHARE_MIB) {
        return who + " can use a graphics card from " + tenth_gb(look.first / 1024.0, true) + " of free card memory. This card has " +
               tenth_gb(card_room(*look.cards.front()) / 1024.0, false) + " free" + then;
    }
    // never "needs a card with ...": the model runs without one. and not "helps from": at this size the card has no
    // expert cache yet and is not faster than the processor alone
    return who + " can use a graphics card from " + gb(size) + ". This card has " + gb(whole_gb(total)) + then;
}

// v1.2.7: on shared memory a split was half as fast as the processor alone (published tests on built-in graphics)
static const char * const NO_SPLIT_SENTENCE =
    "The graphics card shares the RAM. A split between card and processor is slower there than the processor alone, so everything goes to one place.";

// v1.2.7: why the model does not go on a card that shares the RAM
static std::string not_shared_sentence(const pc_facts & pc, const model_row & m, const setup & s) {
    if (pc.ram_total == 0) {
        return "The graphics card shares the RAM and it is not known how much there is, so the processor runs " + m.name + ".";
    }
    return with_chat_length(s) + m.name + " does not fit the memory the card shares with the PC, so the processor runs it.";
}

static std::string ram_sentence(const pc_facts & pc, const model_row & m, const setup & s) {
    if (pc.ram_total == 0) {
        return "The size of the RAM could not be read, so " + m.name + " is read from the drive as needed.";
    }
    const int size = known_size((int64_t) (s.ram_for_full_speed / MiB), RAM_SIZES_GB, RAM_REPORT_GAP_MIB);
    const int has  = ram_size_gb(pc.ram_total); // the same number as in the first line of the screen
    if (s.ans == answer::full_speed) {
        return has < size ? "The " + gb(has) + " of RAM of this PC are just enough for " + m.name + "."
                          : m.name + " runs fully with " + gb(size) + " of RAM. This PC has " + gb(has) + ".";
    }
    if (pc.ram_total >= s.ram_for_full_speed) { // only after a failed start, see step_down
        return "To use less RAM, part of " + m.name + " is read from the drive.";
    }
    if (has >= size) { // the size reads as enough, but part of it is held back from programs
        return "This PC has " + gb(has) + " of RAM, but not all of it can be used. " + m.name +
               " needs a bit more, so part is read from the drive.";
    }
    return m.name + " runs fully with " + gb(size) + " of RAM. This PC has " + gb(has) +
           (s.ans == answer::very_slow ? ", too little even for the part that every word needs" +
                                             std::string(s.context > DEFAULT_CONTEXT ? " and the chat" : "") + ", so it is very slow here."
                                       : std::string(", so part is read from the drive."));
}

static std::string card_sentence(const model_row & m, const setup & s, const card_look & look) {
    if (s.shared_card) { // changed_where: a split was asked for, and NO_SPLIT_SENTENCE is in front of this
        return (s.changed_where ? "" : "The graphics card shares the RAM, and ") + m.name + " fits on the card completely.";
    }
    if (s.experts_on_card) {
        int64_t total = 0;
        for (const card_fact * c : look.cards) {
            total += (int64_t) (c->mem_total / MiB);
        }
        if (look.cards.size() > 1) {
            return m.name + " fits completely on the " + std::to_string(look.cards.size()) + " graphics cards (" + gb(whole_gb(total)) + " together).";
        }
        return m.name + " fits completely on the graphics card" + (total > 0 ? " (" + gb(whole_gb(total)) + ")." : ".");
    }
    if (s.card_cache_mib == 0) {
        return "The graphics card holds only what every word needs and the processor computes the rest, so it is not faster than the processor alone.";
    }
    const double share = (double) s.card_cache_mib / std::max(1, m.experts_mib);
    return "The graphics card holds " + (share < 1 ? "the most used " + percent(share) : std::string("all")) + " of the experts" +
           (share < 1 && s.ans == answer::full_speed ? " and RAM holds the rest." : ".");
}

static std::string drive_sentence(const pc_facts & pc, const setup & s) {
    if (pc.model_drive == drive_kind::hdd) {
        return s.ans == answer::full_speed ?
            " The model is on a hard disk, so starting takes long." :
            " The model is on a hard disk, which is much slower than an SSD, so a reply can take several minutes.";
    }
    if (pc.model_drive != drive_kind::removable) {
        return "";
    }
    // a removable drive can be as fast as a built-in one: what was measured says more than its kind
    if (pc.drive_read_mib_s > 0) {
        return " The model is on a removable drive. A short test read about " +
               std::to_string(std::llround(pc.drive_read_mib_s * 1.048576)) + " MB per second from it.";
    }
    return s.ans == answer::full_speed ?
        " The model is on a removable drive, which can be slower than a built-in SSD, so starting can take longer." :
        " The model is on a removable drive, which can be slower than a built-in SSD, so replies can take longer.";
}

//
// the placement
//

static bool was_run_on_test_pc(const pc_facts & pc, const setup & s, const card_look & look) {
    if (s.chat_length > 0) {
        return false; // v1.2.6: a chat that forgets was run by a test program, not yet as a whole start
    }
    const bool long_chat = s.context > DEFAULT_CONTEXT;
    if (slow_drive(pc) || s.chats > TESTED_CHATS || (long_chat && s.chats > 1) ||
        s.context > (s.where == place::cpu ? TESTED_CONTEXT_CPU : TESTED_CONTEXT_CARD) ||
        (s.ram_tier && s.experts_in_memory < TESTED_TIER_SHARE)) {
        return false;
    }
    if (s.where == place::cpu) {
        return true;
    }
    // Linux with a card, Vulkan as the plan uses it, two cards and cards above 12 GB were never run
    if (!pc.windows || look.not_cuda || s.untested_card || look.cards.size() > 1 || (int64_t) (look.cards.front()->mem_total / MiB) > TESTED_CARD_MIB) {
        return false;
    }
    return s.where == place::gpu ? TESTED_ALL_ON_CARD && !long_chat :
           s.card_cache_mib == 0 || s.card_cache_mib >= (s.guess_cap == 0 ? TESTED_CACHE_NO_GUESS_MIB : TESTED_CACHE_MIB);
}

// v1.2.5: what the card gave up, as the codes of setup::gave_up. each thing once, with where it ended
static std::vector<std::string> given_up(const setup & s, const card_look & look, place asked, int usual_cache) {
    std::vector<std::string> v;
    if (look.cards.empty()) {
        return v; // no card is not a short card
    }
    const bool computes = s.experts_on_card || s.card_cache_mib > 0;
    if ((asked != place::cpu && asked != s.where) || (s.where == place::hybrid && !computes)) {
        v.push_back("less_on_card");
    }
    if (s.where != place::hybrid || look.step == nullptr) {
        return v;
    }
    if (s.card_cache_mib < usual_cache) {
        v.push_back("smaller_cache"); // than with a chat of the usual length: the chat took the room
    }
    if (look.step->guesses < std::min(2, most_guesses(s.chats))) {
        v.push_back(look.step->guesses == 1 ? "one_guess" : "no_guesses");
    }
    if (look.step->read_batch < USUAL_READ_BATCH) {
        v.push_back(look.step->read_batch <= 256 ? "batch_256" : "batch_512");
    }
    if (look.step->min_cache < TESTED_CACHE_MIB) {
        v.push_back("smallest_cache");
    }
    return v;
}

// everything but `next`, `longest_chat` and `fits_at_4_bit`. user_bits = what was typed with --chat-bits, 0 = nothing.
// v1.2.6: goes_on_to > 0 = a chat that may get this long with a memory of `context` tokens: every size is counted with
// `context`, and only the sentences and the finished setup know the longer number
static setup place_at(const pc_facts & pc, const model_row & m, const profile_row & p, place asked, int chats, int context, int user_bits,
                      const step_limits & lim, int goes_on_to = 0) {
    setup s;
    s.model   = m.id;
    s.where   = asked == place::any ? place::cpu : asked;
    s.profile = p.name;
    s.chats   = std::max(1, chats);
    s.context = context_or_default(context);
    if (goes_on_to > 0) {
        s.chat_memory = s.context;
        s.chat_length = goes_on_to;
    }

    // 1. does the asked place work out? if not, the next lower one, never a refusal
    const card_look look = look_at_cards(pc, m, p, s.chats, s.context, user_bits, s.where, lim);
    // the cache with the usual chat length, only to say what another length changes
    const int   usual_cache = s.context == DEFAULT_CONTEXT ? look.cache :
                              look_at_cards(pc, m, p, s.chats, DEFAULT_CONTEXT, user_bits, s.where, lim).cache;
    std::string why;
    // v1.2.7: a card whose library cannot compute this model does not get it. always "" for CUDA and Vulkan
    const std::string cannot = s.where == place::cpu || look.cards.empty() ? "" : card_cannot_run(*look.cards.front(), m);
    if (!cannot.empty()) {
        s.where = place::cpu;
        why     = cannot + " ";
    } else if (s.where != place::cpu && look.shared) {
        // v1.2.7: the card's memory is the RAM: everything goes on the card or nothing does, and the RAM holds what is on the
        // card besides what a start with a card takes there anyway. unknown drive: the lookup table may stay on it
        const bool    lazy = pc.model_drive == drive_kind::ssd || pc.model_drive == drive_kind::unknown;
        const int64_t need = look.all + ram_full(m, place::gpu, s.chats, s.context, look.bits, look.guess_on_card, lazy, few_states(p));
        why     = s.where == place::hybrid ? std::string(NO_SPLIT_SENTENCE) + " " : "";
        s.where = look.holds_all && need <= (int64_t) (pc.ram_total / MiB) - system_share(pc) ? place::gpu : place::cpu;
        why    += s.where == place::cpu ? not_shared_sentence(pc, m, s) + " " : "";
    }
    if (s.where == place::gpu && !look.holds_all) {
        s.where = place::hybrid;
        why     = look.cards.empty() ? "" : not_all_sentence(m, s, look) + " ";
    }
    if (s.where == place::hybrid && !look.holds_first) {
        s.where = place::cpu;
        why     = no_help_sentence(pc, m, s, look) + " ";
    }
    s.changed_where = asked != place::any && s.where != asked;

    s.chat_bits_typed = valid_chat_bits(user_bits);
    s.chat_bits       = s.where == place::cpu ? chat_bits_of(p, user_bits) : look.bits;

    // 2. the card
    if (s.where != place::cpu) {
        s.backend = look.cards.front()->backend;
        for (const card_fact * c : look.cards) {
            s.devices.push_back(c->dev_name);
        }
        s.every_word_on_card = true;
        // v1.2.7
        s.untested_card = !card_tested(*look.cards.front());
        s.shared_card   = look.shared;
        // with these libraries the engine would put the processor's part into memory that the card may use too
        s.no_host       = look.shared && (s.backend == "Vulkan" || s.backend == "ROCm" || s.backend == "CUDA");
        if (s.backend == "OpenVINO" && !look.cards.front()->engine_setting.empty()) {
            s.engine_env.push_back({ "GGML_OPENVINO_DEVICE", look.cards.front()->engine_setting });
        }
        if (s.where == place::gpu) {
            s.experts_on_card       = true;
            s.guess_experts_on_card = !look.not_cuda;
        } else {
            s.card_cache_mib        = look.cache;
            s.guess_experts_on_card = look.guess_on_card;
            s.cpu_share             = look.cache > 0 ? 0 : 1; // no cache: the CPU computes every expert
            if (look.step != nullptr) {
                s.read_batch = look.step->read_batch;
                // the memory was counted for this many guesses. as many as a step can have at all = no limit from here
                s.guess_cap  = look.step->guesses > 0 && look.step->guesses >= most_guesses(s.chats) ? -1 : look.step->guesses;
            }
        }
    }
    // v1.2.7: a card that cannot compute the model, or that shares the RAM, is not a card that is short of memory
    if (cannot.empty() && !look.shared) {
        s.gave_up = given_up(s, look, asked, usual_cache);
    }

    // 3. RAM. the lookup table stays on an SSD. a hard disk is too slow for single rows, so there it goes to RAM.
    // unknown drive: only when RAM could not hold the table anyway
    const int64_t total  = (int64_t) (pc.ram_total / MiB);
    const int64_t usable = total - system_share(pc);
    const int  few      = few_states(p);
    // v1.2.7: on shared memory the card's part is in the RAM too
    const int64_t on_shared = s.shared_card ? look.all : 0;
    const auto full_ram = [&](bool lazy, int states) {
        return ram_full(m, s.where, s.chats, s.context, s.chat_bits, look.guess_on_card, lazy, states) + on_shared;
    };
    s.lazy_lookup = pc.model_drive == drive_kind::ssd || (pc.model_drive == drive_kind::unknown && usable < full_ram(false, few));
    const bool ram_short = usable < full_ram(s.lazy_lookup, few);
    s.model_mapped     = ram_short || lim.map_file;
    s.ram_tier         = s.model_mapped && s.where != place::gpu; // gpu: no expert is used from RAM
    // a long chat gives up most of its saved states before the file is mapped: experts from the drive cost speed in every
    // reply, a missing state only when the chat goes back
    s.saved_states     = s.model_mapped || usable < full_ram(s.lazy_lookup, ENGINE_STATES) ? few : 0;
    s.prompt_cache_mib = prompt_cache(pc, m, s.where, s.chats, s.context, s.chat_bits, s.saved_states > 0 ? few : ENGINE_STATES, s.model_mapped);
    if (s.shared_card) { // v1.2.7: the chat memory and the work space on the card are RAM as well, the rule above does not count them
        const int64_t left = usable - full_ram(s.lazy_lookup, s.saved_states > 0 ? few : ENGINE_STATES);
        s.prompt_cache_mib = left < PROMPT_CACHE_FLOOR_MIB ? 0 : (int) std::min<int64_t>(s.prompt_cache_mib, left);
    }

    const level_need need = need_of(pc, m, p, s.where, s.chats, s.context, s.chat_bits, s.lazy_lookup, look);
    s.ram_for_full_speed  = need.ram;
    s.card_for_full_speed = need.card;

    // Windows promises memory to a program before it is used, card memory too, and refuses when all programs together
    // reach its limit, also while RAM is free: this start gets what the others left (an unknown commit_used is 0, so then
    // the whole limit). a mapped file is not counted like this (not measured): no warning there
    if (pc.windows && pc.commit_limit > 0 && !s.model_mapped) {
        const int64_t on_card = s.where == place::cpu || s.shared_card ? 0 : s.experts_on_card ? look.all : look.beside + look.cache;
        const int64_t promise = full_ram(s.lazy_lookup, few) - states_ram(s.where, s.chats, s.context, few) + on_card +
                                (s.guess_cap == 0 ? PROMISE_MORE_MIB : PROMISE_MORE_GUESS_MIB);
        s.low_page_file = (uint64_t) promise * MiB > pc.commit_limit - std::min(pc.commit_used, pc.commit_limit);
    }

    // 4. where the experts are when a word needs them
    const double experts = std::max(1, m.experts_mib);
    const double on_card = s.experts_on_card ? 1.0 : std::min(1.0, s.card_cache_mib / experts);
    double       in_ram  = s.experts_on_card ? 0.0 : 1.0;
    if (s.ram_tier) {
        const int64_t keep = std::max<int64_t>({ TIER_RESERVE_MIB, total / TIER_RESERVE_PART, system_share(pc) });
        const int64_t room = std::max<int64_t>(TIER_MIN_MIB, total - keep - ram_base(m, s.where, s.chats, s.context, s.chat_bits, look.guess_on_card) -
                                                             states_ram(s.where, s.chats, s.context, s.saved_states));
        in_ram = std::min(1.0, room / experts);
    }
    s.experts_in_memory = !s.ram_tier || TIER_HOLDS_CARD_EXPERTS ? std::max(on_card, in_ram) : std::min(1.0, on_card + in_ram);
    s.from_card = usage_share(on_card);
    s.from_ram  = usage_share(s.experts_in_memory) - s.from_card;
    s.from_ssd  = 1.0 - s.from_card - s.from_ram;

    // 5. the answer
    if (pc.ram_total > 0 && usable < (all_on_card(m, s) ? HYBRID_WORK_MIB : ram_always(m, p, s.where, s.chats, s.context, s.chat_bits))) {
        s.ans = answer::very_slow;
    } else if (s.experts_in_memory < 1 || (ram_short && !s.lazy_lookup)) {
        s.ans = answer::slower; // experts, or on a hard disk rows of the lookup table, are read while replying
    }
    s.in_memory   = s.ans == answer::full_speed ? "everything" : percent(s.experts_in_memory) + " of experts";
    s.tested_kind = was_run_on_test_pc(pc, s, look);

    s.reason = why;
    if (s.where == place::cpu) {
        s.reason += ram_sentence(pc, m, s);
    } else if (s.ans == answer::full_speed) {
        s.reason += card_sentence(m, s, look);
    } else {
        s.reason += ram_sentence(pc, m, s) + (s.card_cache_mib > 0 ? " " + card_sentence(m, s, look) : "");
    }
    const std::string chat = chat_sentence(s, s.where != place::hybrid || s.card_cache_mib >= usual_cache ? "" :
                                              s.card_cache_mib > 0 ? ", so the cache of experts is smaller" :
                                              ", so there is no room for a cache of experts and the processor does that part");
    // the chat itself is never read from the drive: when it alone is more than the RAM, the start may fail. where a card
    // computes it starts, and the saved states fill the RAM as the chat grows
    const int64_t for_chat = chat_ram(p, s.where, s.chats, s.context, s.chat_bits);
    s.chat_over_ram    = !chat.empty() && pc.ram_total > 0 && for_chat > room_for_chats(m, s, usable);
    s.chat_ram_missing = s.chat_over_ram ? (double) (for_chat - room_for_chats(m, s, usable)) / for_chat : 0;
    s.grow_chat_memory = !s.chat_over_ram; // then it fails at the start, not in the middle of a chat (no effect on a card)
    s.reason += chat.empty() ? "" : " " + chat;
    if (s.chat_over_ram) {
        s.reason += s.where == place::cpu ?
                        " That is more than this PC's memory, so it may not start. A smaller --context will." :
                        std::string(s.chats > 1 ? " When the chats are full they also take " : " When the chat is full it also takes ") + tenth_gb(for_chat / 1024.0, true) +
                            " of RAM. That is more than this PC can spare, so it may stop before then. A smaller --context will not.";
        int fits = 0; // the longest that is not very slow
        for (int c = DEFAULT_CONTEXT; c < s.context && ram_always(m, p, s.where, s.chats, c, s.chat_bits) <= usable; c *= 2) {
            fits = c;
        }
        s.reason += fits > 0 ? " Up to " + context_text(fits) + " fits in the memory of this PC." : "";
    }
    s.reason += drive_sentence(pc, s);

    s.to_download = download_left(pc, m);
    if (no_room_on_drive(pc, m)) {
        const std::string size = tenth_gb(m.file_bytes / 1e9, true);
        s.ans    = answer::cannot_run;
        s.reason = ((uint64_t) s.to_download < m.file_bytes ?
                    m.name + " still needs " + tenth_gb(s.to_download / 1e9, true) + " of its " + size + " file" :
                    "The " + m.name + " file is " + size) +
                   " and the drive has " + tenth_gb(pc.drive_free / 1e9, false) + " free.";
    }
    if (goes_on_to > 0) {
        s.context = goes_on_to; // what the person asked for
    }
    return s;
}

// what to type for the best model (closest to the base model) that runs at full speed at this place. without
// room on the drive any other model that runs is better, so there the lower answers count too
static std::string better_choice(const pc_facts & pc, const model_row & m, const profile_row & p, place asked, const setup & s) {
    const int user_bits = s.chat_bits_typed ? s.chat_bits : 0;
    if (s.ans == answer::full_speed) {
        return "";
    }
    const answer      worst     = s.ans == answer::cannot_run ? answer::very_slow : answer::full_speed;
    const model_row * best      = nullptr;
    answer            best_ans  = answer::cannot_run;
    double            best_loss = 0;
    for (const auto & o : models()) {
        if (o.id == m.id || !o.auto_pick) {
            continue;
        }
        const setup  t    = place_at(pc, o, p, asked, s.chats, tokens_kept(s), user_bits, step_limits());
        const answer ans  = t.chat_over_ram ? std::max(t.ans, answer::very_slow) : t.ans; // it may stop: nothing to advise
        const double loss = o.kl_exact.empty() ? 1e9 : std::atof(o.kl_exact.c_str());
        if (ans <= worst && (best == nullptr || ans < best_ans || (ans == best_ans && loss < best_loss))) {
            best      = &o;
            best_ans  = ans;
            best_loss = loss;
        }
    }
    if (best == nullptr) {
        return "";
    }
    // the answer was worked out for this chat length and precision, and they stay as the person fixed them
    return "aidevgen " + model_option(best->id) + (s.context == DEFAULT_CONTEXT ? "" : " --context " + context_text(s.context)) +
           (s.chat_bits_typed ? " --chat-bits " + std::to_string(s.chat_bits) : "") +
           (s.untested_card ? " --library " + library_option(s.backend) : ""); // v1.2.7: such a card is only used when it is asked for
}

// the PC with one card only: the main card of a placed setup (every other fact unchanged)
static pc_facts main_card_only(const pc_facts & pc, const setup & s) {
    pc_facts one = pc;
    one.cards.clear();
    for (const auto & c : pc.cards) {
        if (one.cards.empty() && c.usable && !s.devices.empty() && c.backend == s.backend && c.dev_name == s.devices.front()) {
            one.cards.push_back(c);
        }
    }
    return one;
}

// the placement with the cards that are worth using. everything but `next`, `longest_chat` and `fits_at_4_bit`
static setup place_on_cards(const pc_facts & pc, const model_row & m, const profile_row & p, place where, int chats, int context, int user_bits,
                            int goes_on_to = 0) {
    setup s = place_at(pc, m, p, where, chats, context, user_bits, step_limits(), goes_on_to);
    // several cards, and the largest one alone already gives full speed at the same place: only that one is used.
    // one card is simpler, and several were never run
    if (s.devices.size() > 1) {
        setup one = place_at(main_card_only(pc, s), m, p, where, chats, context, user_bits, step_limits(), goes_on_to);
        if (one.ans == answer::full_speed && one.where == s.where) {
            if (one.where == place::hybrid) {
                // when --where gpu was asked, why it became hybrid is still about all the cards
                one.reason = s.reason;
            }
            s = one;
        }
    }
    return s;
}

// what the card does for a setup: 2 = it holds everything, 1 = it has a cache of experts, 0 = the processor computes
// the experts (a card that only holds the every-word part is not faster than the processor alone)
static int card_help(const setup & s) {
    return s.experts_on_card ? 2 : s.card_cache_mib > 0 ? 1 : 0;
}

// a start with chats of `c` tokens keeps the place and the answer of `placed`. it is placed as such a start would be: a
// precision that nobody typed (user_bits 0) may be another one there, on the card of another maker
static bool keeps_setup(const pc_facts & pc, const model_row & m, const profile_row & p, const setup & placed, int c, int user_bits) {
    const int64_t usable = pc.ram_total == 0 ? INT64_MAX : (int64_t) (pc.ram_total / MiB) - system_share(pc);
    const setup   s      = place_on_cards(pc, m, p, placed.where, placed.chats, c, user_bits);
    // the chats alone must fit the RAM, the usual length too (chat_over_ram does not say it there)
    return s.where == placed.where && card_help(s) >= card_help(placed) && s.ans <= placed.ans &&
           chat_ram(p, s.where, s.chats, c, s.chat_bits) <= room_for_chats(m, s, usable);
}

int longest_chat(const pc_facts & pc, const model_row & m, const profile_row & p, const setup & placed) {
    if (placed.ans == answer::cannot_run) {
        return 0; // nothing starts here, whatever the length
    }
    // a longer chat never takes less memory, so the first length that does not work ends the search. place_at counts
    // the end of a reply with a full chat
    int best = 0;
    for (int c = DEFAULT_CONTEXT; c <= MAX_CONTEXT; c *= 2) {
        if (!keeps_setup(pc, m, p, placed, c, placed.chat_bits_typed ? placed.chat_bits : 0)) {
            break;
        }
        best = c;
    }
    return best;
}

int chat_memory_for(const pc_facts & pc, const model_row & m, const profile_row & p, const setup & usual, int length) {
    if (usual.ans == answer::cannot_run) {
        return 0;
    }
    // the length itself first: it need not be one of the steps (100000 between 64k and 128k)
    if (length <= DEFAULT_CONTEXT || keeps_setup(pc, m, p, usual, length, usual.chat_bits_typed ? usual.chat_bits : 0)) {
        return length;
    }
    return std::min(longest_chat(pc, m, p, usual), length);
}

// the plan never lowers the precision of the chat memory by itself. this only finds out whether 4 bit would run at full
// speed and bring back what the setup had to give away: its place, the cache on the card, full speed
static bool fits_at_4_bit(const pc_facts & pc, const model_row & m, const profile_row & p, place where, const setup & s) {
    if (s.chat_bits == 4 || s.ans == answer::cannot_run) {
        return false;
    }
    const setup b = place_on_cards(pc, m, p, where, s.chats, s.context, 4);
    if (keeps_16_bit(b.backend)) {
        return false; // 4 bit was never run on such a card
    }
    return b.ans == answer::full_speed && !b.chat_over_ram && (s.ans != answer::full_speed || card_help(b) > card_help(s));
}

setup place_parts(const pc_facts & pc, const model_row & m, const profile_row & p, place where, int chats, int context, int chat_bits) {
    setup s = place_on_cards(pc, m, p, where, chats, context, chat_bits);
    s.longest_chat  = longest_chat(pc, m, p, s);
    s.fits_at_4_bit = fits_at_4_bit(pc, m, p, where, s);
    if (s.fits_at_4_bit) {
        s.reason += " With 4 bit chat memory it would fit.";
    }
    s.next = better_choice(pc, m, p, where, s);
    return s;
}

setup place_forgetting(const pc_facts & pc, const model_row & m, const profile_row & p, place where, int chats, int memory, int length,
                       int chat_bits) {
    setup s = place_on_cards(pc, m, p, where, chats, memory, chat_bits, length);
    s.longest_chat = longest_chat(pc, m, p, s);
    // would the whole chat stay in memory at 4 bit, with everything else as it is? never run on a card of another maker
    s.fits_at_4_bit = s.chat_bits != 4 && !keeps_16_bit(s.backend) && s.ans != answer::cannot_run &&
                      keeps_setup(pc, m, p, s, length, 4);
    if (s.fits_at_4_bit) {
        s.reason += " With 4 bit chat memory all of it would stay.";
    }
    s.next = better_choice(pc, m, p, where, s);
    return s;
}

bool second_place_fits(const setup & one, const setup & two) {
    // (a) the model stays where it is: the same place, the same parts on the card, the same cache
    const bool same_place = two.where == one.where && two.backend == one.backend && two.devices == one.devices &&
                            two.every_word_on_card == one.every_word_on_card && two.guess_experts_on_card == one.guess_experts_on_card &&
                            two.experts_on_card == one.experts_on_card && two.card_cache_mib == one.card_cache_mib;
    // (d) a warning that already holds for one place is a reason to stay at one
    const auto warns = [](const setup & s) { return s.chat_over_ram || s.low_page_file; };
    return same_place &&
           two.gave_up == one.gave_up &&     // (b) the card gives nothing up for it
           two.ans == one.ans &&             // (c) the same answer
           !warns(one) && !warns(two) &&     // (d)
           two.guesses == one.guesses &&     // (e) one chat is as fast as before
           two.ans == answer::full_speed;    // (f) else the second chat takes RAM from experts that are read from the drive then
}

std::vector<setup> step_down(const pc_facts & all, const model_row & m, const profile_row & p, const setup & failed) {
    std::vector<setup> steps;
    // v1.2.7: a lower step never goes to a card of an untested type
    pc_facts pc = all;
    pc.cards.erase(std::remove_if(pc.cards.begin(), pc.cards.end(), [](const card_fact & c) { return !card_tested(c); }), pc.cards.end());
    const int user_bits = failed.chat_bits_typed ? failed.chat_bits : 0;
    // v1.2.6: a chat that forgets keeps its two numbers. the second place of --chats auto was only taken because there
    // was room for it, and a start that failed says that there was not
    const int kept   = tokens_kept(failed);
    const int length = failed.chat_length;
    const int places = std::min(failed.places, 1);
    const int chats  = failed.places > 0 ? 1 : failed.chats;
    auto add = [&](setup s, const std::string & what) {
        s.longest_chat  = longest_chat(pc, m, p, s);
        s.changed_where = failed.changed_where || s.where != failed.where;
        s.places        = places;
        s.next          = better_choice(pc, m, p, s.where, s);
        s.reason        = what + (s.reason.empty() ? "" : " " + s.reason);
        steps.push_back(s);
    };

    if (failed.where == place::cpu) {
        // the CPU is the lowest place. what is left is to load less into RAM; after that there is no lower step
        if (!failed.model_mapped) {
            step_limits lim;
            lim.map_file = true;
            setup s = place_at(pc, m, p, place::cpu, chats, kept, user_bits, lim, length);
            s.reason = chat_sentence(s); // nothing else: the numbers said that it fits, and it did not start
            add(s, "This time less of " + m.name + " is loaded into RAM, and the rest is read from the drive when needed.");
        }
        return steps;
    }

    // v1.2.7: a card of an untested type did not start. less on it is one more guess at what is wrong: the processor, at once
    if (failed.untested_card) {
        add(place_at(pc, m, p, place::cpu, chats, kept, user_bits, step_limits(), length), "This time the processor does the work.");
        return steps;
    }

    // from here on only the main card counts
    const pc_facts one = main_card_only(pc, failed);

    const setup hybrid = place_at(one, m, p, place::hybrid, chats, kept, user_bits, step_limits(), length);
    int         cache  = hybrid.card_cache_mib;
    if (failed.devices.size() > 1) {
        const setup s = place_at(one, m, p, failed.where, chats, kept, user_bits, step_limits(), length);
        if (s.where != place::cpu) {
            add(s, "This time only the main graphics card is used.");
        }
    } else if (failed.where == place::gpu) {
        if (hybrid.where == place::hybrid) {
            add(hybrid, "This time part of the model stays in RAM.");
        }
    } else {
        cache = failed.card_cache_mib;
    }
    if (cache > 0) {
        step_limits lim;
        lim.max_cache = cache / 2;
        const setup s = place_at(one, m, p, place::hybrid, chats, kept, user_bits, lim, length);
        if (s.where == place::hybrid) {
            add(s, "This time less of the graphics card is used.");
        }
    }
    add(place_at(pc, m, p, place::cpu, chats, kept, user_bits, step_limits(), length), "This time the processor does the work.");
    return steps;
}

} // namespace aidev_plan
