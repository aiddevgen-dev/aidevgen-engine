// aidevgen v1.2.4: where the parts of a model go on this PC (the ladder) and the four answers.
// see aidev-plan.h for the contract.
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

// the constants above hold chats of DEFAULT_CONTEXT tokens. this is what chats of another length take more, on the
// card when the every-word part is there, else in RAM. below DEFAULT_CONTEXT it is negative: they leave some free
static int64_t chat_length_more(int chats, int context) {
    return (int64_t) chats * (context_mib(context) - context_mib(DEFAULT_CONTEXT));
}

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

// the smallest useful cache holds the experts of a step with one guess (2 words). on Durian 600 MiB was slower
// than no cache (22 against 26 tokens per second) and 1000 MiB twice as fast; this rule gives 816 there
static const int MIN_CACHE_WORDS = 2;

// prompt cache in RAM: the rule of v1.2.3 (cache_ram_mib in launcher-core.cpp)
static const int PROMPT_CACHE_FLOOR_MIB = 1024;
static const int PROMPT_CACHE_CAP_MIB   = 8192;
static const int PROMPT_CACHE_KEEP_MIB  = 8192; // stays free besides the whole file

// what was really run on the test PC (Ryzen 9 5900X, 64 GB, RTX 3060 12 GB). only for `tested_kind`
static const int    TESTED_CARD_MIB    = 12288; // the largest card; 4, 6 and 8 GB were stand-ins on it
static const int    TESTED_CACHE_MIB   = 1000;  // the smallest cache that was a gain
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
    bool    vulkan        = false;
    int64_t first         = 0;     // steps 1 and 2 of the ladder + work space: a card must hold this to help
    int64_t all           = 0;     // the same + all experts
    bool    holds_first   = false; // the main (first) card alone
    bool    holds_all     = false; // all cards together, with spare room
    int     cache         = 0;     // experts next to `first` on the main card; 0 = too few to be useful
    bool    guess_on_card = true;  // hybrid: the guessing layer's experts are on the card
};

// the engine looks experts up on the card only while the words of a step fit the places that each layer has,
// and it adds one place per layer itself (src/llama-moe-cache.cpp)
static int smallest_cache(const model_row & m, const profile_row & p, int chats) {
    const int64_t places = std::min<int64_t>(EXPERTS_PER_LAYER, (int64_t) std::max(MIN_CACHE_WORDS, chats) * p.experts + 1);
    return (int) ((m.experts_mib * places + EXPERTS_PER_LAYER - 1) / EXPERTS_PER_LAYER);
}

static card_look look_at_backend(const pc_facts & pc, const std::string & backend, const model_row & m, const profile_row & p, int chats, int context) {
    card_look r;
    for (const auto & c : pc.cards) {
        if (c.usable && c.backend == backend) {
            r.cards.push_back(&c);
        }
    }
    std::stable_sort(r.cards.begin(), r.cards.end(), [](const card_fact * a, const card_fact * b) {
        return std::max(a->mem_total, a->mem_free) > std::max(b->mem_total, b->mem_free);
    });

    // the option that pins the guessing layer's experts to the card is for CUDA only; with Vulkan they stay in
    // RAM like the others
    r.vulkan = backend == "Vulkan";
    const int64_t work = CARD_WORK_MIB + (r.vulkan ? VULKAN_MORE_WORK_MIB : 0) + (int64_t) (chats - 1) * CHAT_WORK_MIB +
                         chat_length_more(chats, context);
    r.first = m.every_word_mib + (r.vulkan ? 0 : m.guess_experts_mib) + work;
    r.all   = m.every_word_mib + m.guess_experts_mib + m.experts_mib + work;
    if (r.cards.empty()) {
        return r;
    }

    int64_t together = 0;
    for (const card_fact * c : r.cards) {
        together += std::max<int64_t>(0, card_room(*c) - FULL_SPARE_MIB);
    }
    r.holds_all = together >= r.all;

    const int64_t room = card_room(*r.cards.front());
    r.holds_first = room >= r.first;
    const int64_t left = std::min<int64_t>(m.experts_mib, room - r.first - CACHE_SPARE_MIB);
    r.cache = left >= smallest_cache(m, p, chats) ? (int) left : 0;
    // no useful cache = the CPU computes the experts. the guessing layer's experts then stay in RAM too: the
    // 4 GB stand-in was run that way, and it gives such a small card the spare room it needs
    r.guess_on_card = !r.vulkan && r.cache > 0;
    return r;
}

// what a group of cards gives the asked place: 2 = everything on the cards, 1 = the every-word part, 0 = no help
static int card_level(const card_look & r, place asked) {
    return asked == place::gpu && r.holds_all ? 2 : r.holds_first ? 1 : 0;
}

// the engine uses the cards of one backend. of those that can help: first the one that holds everything the asked
// place needs. after that CUDA stays whenever its card has room for an expert cache: with a cache it is estimated
// faster than a larger card of another maker (the cache on Vulkan is not tested). only a NVIDIA card with no room
// for a cache gives way, so a tiny NVIDIA card does not hide a large card of another maker
static card_look look_at_cards(const pc_facts & pc, const model_row & m, const profile_row & p, int chats, int context, place asked) {
    std::vector<std::string> backends = { "CUDA" };
    for (const auto & c : pc.cards) {
        if (c.usable && std::find(backends.begin(), backends.end(), c.backend) == backends.end()) {
            backends.push_back(c.backend);
        }
    }
    card_look best;
    card_look none; // no backend can help: the first one that has a card, for the numbers in the sentence
    for (const auto & b : backends) {
        const card_look r = look_at_backend(pc, b, m, p, chats, context);
        if ((r.holds_first || r.holds_all) &&
            (best.cards.empty() || card_level(r, asked) > card_level(best, asked) ||
             (card_level(r, asked) == card_level(best, asked) && best.cache == 0 && r.cache > 0))) {
            best = r;
        }
        if (none.cards.empty() && (b == "CUDA" || !r.cards.empty())) {
            none = r;
        }
    }
    return best.cards.empty() ? none : best;
}

std::vector<place> possible_places(const pc_facts & pc) {
    std::vector<place> v = { place::cpu };
    for (const auto & c : pc.cards) {
        if (c.usable) {
            v.push_back(place::hybrid);
            v.push_back(place::gpu);
            break;
        }
    }
    return v;
}

//
// RAM
//

static int system_share(const pc_facts & pc) {
    return pc.windows ? WINDOWS_SHARE_MIB : LINUX_SHARE_MIB;
}

// RAM besides the experts of the 40 layers and the lookup table
static int64_t ram_base(const model_row & m, place where, int chats, int context, bool guess_on_card) {
    if (where == place::cpu) {
        return m.every_word_mib + m.guess_experts_mib + m.word_table_mib + CPU_WORK_MIB + (int64_t) (chats - 1) * CHAT_WORK_MIB +
               chat_length_more(chats, context);
    }
    return m.word_table_mib + HYBRID_WORK_MIB + (where == place::hybrid && !guess_on_card ? m.guess_experts_mib : 0);
}

// RAM for no reads from the drive, without the system's share. in hybrid the engine keeps all experts in RAM,
// also those that the card's cache holds
static int64_t ram_full(const model_row & m, place where, int chats, int context, bool guess_on_card, bool lazy_lookup) {
    return ram_base(m, where, chats, context, guess_on_card) + (where == place::gpu ? 0 : m.experts_mib) + (lazy_lookup ? 0 : m.lookup_table_mib);
}

// `look` was made with the same context
static level_need need_of(const pc_facts & pc, const model_row & m, place where, int chats, int context, bool lazy_lookup, const card_look & look) {
    level_need n;
    n.ram = (uint64_t) (system_share(pc) + ram_full(m, where, chats, context, look.guess_on_card, lazy_lookup)) * MiB;
    if (where != place::cpu) {
        n.card = (uint64_t) (SCREEN_SHARE_MIB + (where == place::gpu ? look.all : look.first)) * MiB;
    }
    return n;
}

static int context_or_default(int context) {
    return context > 0 ? context : DEFAULT_CONTEXT;
}

level_need full_speed_need(const pc_facts & pc, const model_row & m, const profile_row & p, place where, int chats, bool lazy_lookup, int context) {
    const int n = std::max(1, chats);
    const int c = context_or_default(context);
    const place at = where == place::any ? place::cpu : where;
    return need_of(pc, m, at, n, c, lazy_lookup, look_at_cards(pc, m, p, n, c, at));
}

// old prompts that the engine keeps in RAM: only from RAM that the model and longer chats can never need
static int prompt_cache(const pc_facts & pc, const model_row & m, place where, int chats, int context, bool ram_short) {
    const int64_t left = ((int64_t) pc.ram_total - (int64_t) m.file_bytes) / (int64_t) MiB - PROMPT_CACHE_KEEP_MIB -
                         (where == place::cpu ? chat_length_more(chats, context) : 0);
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

// the chat length as people read it: "64k", "10000 tokens"
static std::string chat_length(const setup & s) {
    return context_text(s.context) + (s.context % 1024 == 0 ? "" : " tokens");
}

// what the chat length takes, said only when it is not the usual one. `so` = what it changed, "" = nothing to add
static std::string chat_sentence(const setup & s, const std::string & so = "") {
    if (s.context == DEFAULT_CONTEXT) {
        return "";
    }
    const std::string size = context_gb_text(s.context, s.chats); // as in --help context
    return (s.chats > 1 ? std::to_string(s.chats) + " chats of " + chat_length(s) + " each take " : "A chat length of " + chat_length(s) + " takes ") +
           size + " of " + (s.where == place::cpu ? "RAM" : s.experts_on_card && s.devices.size() > 1 ? "the cards" : "the card") + so + ".";
}

// in front of a card size that a model needs: another chat length is part of that number
static std::string with_chat_length(const setup & s) {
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

// what a lower step of the ladder takes away
struct step_limits {
    int  max_cache = INT_MAX;
    bool map_file  = false; // use the mapped file even if RAM looks large enough
};

static bool was_run_on_test_pc(const pc_facts & pc, const setup & s, const card_look & look) {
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
    if (!pc.windows || look.vulkan || look.cards.size() > 1 || (int64_t) (look.cards.front()->mem_total / MiB) > TESTED_CARD_MIB) {
        return false;
    }
    return s.where == place::gpu ? TESTED_ALL_ON_CARD && !long_chat : s.card_cache_mib == 0 || s.card_cache_mib >= TESTED_CACHE_MIB;
}

// everything but `next`
static setup place_at(const pc_facts & pc, const model_row & m, const profile_row & p, place asked, int chats, int context, const step_limits & lim) {
    setup s;
    s.model   = m.id;
    s.where   = asked == place::any ? place::cpu : asked;
    s.profile = p.name;
    s.chats   = std::max(1, chats);
    s.context = context_or_default(context);

    // 1. does the asked place work out? if not, the next lower one, never a refusal
    card_look   look = look_at_cards(pc, m, p, s.chats, s.context, s.where);
    // the cache with the usual chat length, only to say what another length changes
    int         usual_cache = s.context == DEFAULT_CONTEXT ? look.cache : look_at_cards(pc, m, p, s.chats, DEFAULT_CONTEXT, s.where).cache;
    std::string why;
    if (s.where == place::gpu && !look.holds_all) {
        s.where = place::hybrid;
        why     = look.cards.empty() ? "" : not_all_sentence(m, s, look) + " ";
    }
    if (s.where == place::hybrid && !look.holds_first) {
        s.where = place::cpu;
        why     = no_help_sentence(pc, m, s, look) + " ";
    }
    s.changed_where = asked != place::any && s.where != asked;

    // 2. the card
    if (look.cache > lim.max_cache) {
        look.cache         = lim.max_cache >= smallest_cache(m, p, s.chats) ? lim.max_cache : 0;
        look.guess_on_card = look.guess_on_card && look.cache > 0;
        usual_cache        = look.cache; // this step made it smaller, not the chat
    }
    if (s.where != place::cpu) {
        s.backend = look.cards.front()->backend;
        for (const card_fact * c : look.cards) {
            s.devices.push_back(c->dev_name);
        }
        s.every_word_on_card = true;
        if (s.where == place::gpu) {
            s.experts_on_card       = true;
            s.guess_experts_on_card = !look.vulkan;
        } else {
            s.card_cache_mib        = look.cache;
            s.guess_experts_on_card = look.guess_on_card;
            s.cpu_share             = look.cache > 0 ? 0 : 1; // no cache: the CPU computes every expert
        }
    }

    // 3. RAM. the lookup table stays on an SSD. a hard disk is too slow for single rows, so there it goes to RAM.
    // unknown drive: only when RAM could not hold the table anyway
    const int64_t total  = (int64_t) (pc.ram_total / MiB);
    const int64_t usable = total - system_share(pc);
    s.lazy_lookup = pc.model_drive == drive_kind::ssd ||
                    (pc.model_drive == drive_kind::unknown && usable < ram_full(m, s.where, s.chats, s.context, look.guess_on_card, false));
    const bool ram_short = usable < ram_full(m, s.where, s.chats, s.context, look.guess_on_card, s.lazy_lookup);
    s.model_mapped     = ram_short || lim.map_file;
    s.ram_tier         = s.model_mapped && s.where != place::gpu; // gpu: no expert is used from RAM
    s.prompt_cache_mib = prompt_cache(pc, m, s.where, s.chats, s.context, s.model_mapped);

    const level_need need = need_of(pc, m, s.where, s.chats, s.context, s.lazy_lookup, look);
    s.ram_for_full_speed  = need.ram;
    s.card_for_full_speed = need.card;

    // 4. where the experts are when a word needs them
    const double experts = std::max(1, m.experts_mib);
    const double on_card = s.experts_on_card ? 1.0 : std::min(1.0, s.card_cache_mib / experts);
    double       in_ram  = s.experts_on_card ? 0.0 : 1.0;
    if (s.ram_tier) {
        const int64_t keep = std::max<int64_t>({ TIER_RESERVE_MIB, total / TIER_RESERVE_PART, system_share(pc) });
        const int64_t room = std::max<int64_t>(TIER_MIN_MIB, total - keep - ram_base(m, s.where, s.chats, s.context, look.guess_on_card));
        in_ram = std::min(1.0, room / experts);
    }
    s.experts_in_memory = !s.ram_tier || TIER_HOLDS_CARD_EXPERTS ? std::max(on_card, in_ram) : std::min(1.0, on_card + in_ram);
    s.from_card = usage_share(on_card);
    s.from_ram  = usage_share(s.experts_in_memory) - s.from_card;
    s.from_ssd  = 1.0 - s.from_card - s.from_ram;

    // 5. the answer
    if (pc.ram_total > 0 &&
        usable < (s.where == place::cpu ? m.every_word_mib + CPU_WORK_MIB + chat_length_more(s.chats, s.context) : HYBRID_WORK_MIB)) {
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
    // the chat itself is never read from the drive: when it alone is more than the RAM, the start may fail
    s.chat_over_ram = s.where == place::cpu && !chat.empty() && pc.ram_total > 0 &&
                      (int64_t) s.chats * context_mib(s.context) > usable;
    s.reason += (chat.empty() ? "" : " " + chat) +
                (s.chat_over_ram ? " That is more than this PC's memory, so it may not start. A smaller --context will." : "") +
                drive_sentence(pc, s);

    s.to_download = download_left(pc, m);
    if (no_room_on_drive(pc, m)) {
        const std::string size = tenth_gb(m.file_bytes / 1e9, true);
        s.ans    = answer::cannot_run;
        s.reason = ((uint64_t) s.to_download < m.file_bytes ?
                    m.name + " still needs " + tenth_gb(s.to_download / 1e9, true) + " of its " + size + " file" :
                    "The " + m.name + " file is " + size) +
                   " and the drive has " + tenth_gb(pc.drive_free / 1e9, false) + " free.";
    }
    return s;
}

// what to type for the best model (closest to the base model) that runs at full speed at this place. without
// room on the drive any other model that runs is better, so there the lower answers count too
static std::string better_choice(const pc_facts & pc, const model_row & m, const profile_row & p, place asked, const setup & s) {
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
        const answer ans  = place_at(pc, o, p, asked, s.chats, s.context, step_limits()).ans;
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
    // the answer was worked out for this chat length, and the length stays as the person fixed it
    return "aidevgen " + model_option(best->id) + (s.context == DEFAULT_CONTEXT ? "" : " --context " + context_text(s.context));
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

setup place_parts(const pc_facts & pc, const model_row & m, const profile_row & p, place where, int chats, int context) {
    setup s = place_at(pc, m, p, where, chats, context, step_limits());
    // several cards, and the largest one alone already gives full speed at the same place: only that one is used.
    // one card is simpler, and several were never run
    if (s.devices.size() > 1) {
        setup one = place_at(main_card_only(pc, s), m, p, where, chats, context, step_limits());
        if (one.ans == answer::full_speed && one.where == s.where) {
            if (one.where == place::hybrid) {
                // when --where gpu was asked, why it became hybrid is still about all the cards
                one.reason = s.reason;
            }
            s = one;
        }
    }
    s.next = better_choice(pc, m, p, where, s);
    return s;
}

std::vector<setup> step_down(const pc_facts & pc, const model_row & m, const profile_row & p, const setup & failed) {
    std::vector<setup> steps;
    auto add = [&](setup s, const std::string & what) {
        s.changed_where = failed.changed_where || s.where != failed.where;
        s.next          = better_choice(pc, m, p, s.where, s);
        s.reason        = what + (s.reason.empty() ? "" : " " + s.reason);
        steps.push_back(s);
    };

    if (failed.where == place::cpu) {
        // the CPU is the lowest place. what is left is to load less into RAM; after that there is no lower step
        if (!failed.model_mapped) {
            step_limits lim;
            lim.map_file = true;
            setup s = place_at(pc, m, p, place::cpu, failed.chats, failed.context, lim);
            s.reason = chat_sentence(s); // nothing else: the numbers said that it fits, and it did not start
            add(s, "This time less of " + m.name + " is loaded into RAM, and the rest is read from the drive when needed.");
        }
        return steps;
    }

    // from here on only the main card counts
    const pc_facts one = main_card_only(pc, failed);

    const setup hybrid = place_at(one, m, p, place::hybrid, failed.chats, failed.context, step_limits());
    int         cache  = hybrid.card_cache_mib;
    if (failed.devices.size() > 1) {
        const setup s = place_at(one, m, p, failed.where, failed.chats, failed.context, step_limits());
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
        const setup s = place_at(one, m, p, place::hybrid, failed.chats, failed.context, lim);
        if (s.where == place::hybrid) {
            add(s, "This time less of the graphics card is used.");
        }
    }
    add(place_at(pc, m, p, place::cpu, failed.chats, failed.context, step_limits()), "This time the processor does the work.");
    return steps;
}

} // namespace aidev_plan
