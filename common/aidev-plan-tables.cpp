// aidevgen v1.2.4: the two tables of the plan (see aidev-plan.h). rows live in the .inc files.

#include "aidev-plan.h"

#include <cctype>
#include <cmath>
#include <cstdlib>

namespace aidev_plan {

// the RAM sizes PCs are sold with, in GB
static const int RAM_SOLD_GB[] = { 4, 6, 8, 12, 16, 20, 24, 32, 40, 48, 64, 96, 128, 192, 256, 384, 512 };
// a PC reports less RAM than it has: firmware and built-in graphics hold some back. a reading at most this
// share below a sold size is shown as that size (estimate)
static const double RAM_HELD_BACK = 1.0 / 16;

static std::string lower(std::string s) {
    for (auto & c : s) {
        c = (char) std::tolower((unsigned char) c);
    }
    return s;
}

const std::vector<model_row> & models() {
    static const std::vector<model_row> rows = [] {
        std::vector<model_row> v;
#define AIDEV_MODEL(id_, name_, repo_, file_, helper_, bytes_, every_, experts_, guess_, word_, lookup_, kind_, kl_e_, kl_b_, auto_) \
        {                                                                                                     \
            model_row r;                                                                                      \
            r.id = #id_; r.name = name_; r.hf_repo = repo_; r.hf_file = file_; r.helper_file = helper_;       \
            r.file_bytes = bytes_##ull; r.every_word_mib = every_; r.experts_mib = experts_;                  \
            r.guess_experts_mib = guess_; r.word_table_mib = word_; r.lookup_table_mib = lookup_;             \
            r.kind = kind_; r.kl_exact = kl_e_; r.kl_balanced = kl_b_; r.auto_pick = auto_;                   \
            v.push_back(r);                                                                                   \
        }
#include "aidev-models.inc"
#undef AIDEV_MODEL
        return v;
    }();
    return rows;
}

const std::vector<profile_row> & profiles() {
    static const std::vector<profile_row> rows = [] {
        std::vector<profile_row> v;
#define AIDEV_PROFILE(name_, experts_, cpu_step_, offered_, warn_, shown_, chat_bits_) \
        {                                                                  \
            profile_row r;                                                 \
            r.name = name_; r.experts = experts_; r.cpu_step = cpu_step_;  \
            r.offered = offered_; r.warn = warn_; r.shown_as = shown_;     \
            r.chat_bits = chat_bits_;                                      \
            v.push_back(r);                                                \
        }
#include "aidev-profiles.inc"
#undef AIDEV_PROFILE
        return v;
    }();
    return rows;
}

const model_row * find_model(const std::string & id_or_name) {
    const std::string want = lower(id_or_name);
    for (const auto & m : models()) {
        if (want == m.id || want == lower(m.name)) {
            return &m;
        }
    }
    return nullptr;
}

const profile_row * find_profile(const std::string & name) {
    for (const auto & p : profiles()) {
        if (name == p.name) {
            return &p;
        }
    }
    return nullptr;
}

int experts_per_word_mib(const model_row & m, const profile_row & p) {
    return (int) ((int64_t) m.experts_mib * p.experts / EXPERTS_PER_LAYER);
}

int ram_size_gb(uint64_t bytes) {
    const double gib = (double) bytes / (double) GiB;
    for (const int size : RAM_SOLD_GB) {
        if (gib <= size + 0.5 && gib >= size * (1.0 - RAM_HELD_BACK)) {
            return size;
        }
    }
    return (int) std::llround(gib);
}

double usage_share(double fraction) {
    if (fraction <= 0) {
        return 0;
    }
    if (fraction >= 1) {
        return 1;
    }
    return 1.0 - std::pow(1.0 - fraction, 2.82);
}

const char * place_name(place w) {
    switch (w) {
        case place::cpu:    return "CPU";
        case place::gpu:    return "GPU";
        case place::hybrid: return "hybrid";
        case place::any:    break;
    }
    return "";
}

const char * place_option(place w) {
    switch (w) {
        case place::cpu:    return "--where cpu";
        case place::gpu:    return "--where gpu";
        case place::hybrid: return "--where hybrid";
        case place::any:    break;
    }
    return "";
}

const char * place_word(place w) {
    switch (w) {
        case place::cpu:    return "cpu";
        case place::gpu:    return "gpu";
        case place::hybrid: return "hybrid";
        case place::any:    break;
    }
    return "";
}

std::string model_option(const std::string & id) {
    return "--model " + id;
}

// KL against the base model with `exact`: Mango 0.099 and Cherry 0.092 read as best, Durian about 0.2 as very
// good, Kiwi 0.302 as good, Ternberry 0.586 as lower
const char * quality_word(const model_row & m) {
    const double kl = std::atof(m.kl_exact.c_str());
    return kl < 0.15 ? "best" : kl < 0.25 ? "very good" : kl < 0.45 ? "good" : "lower";
}

std::string context_text(int tokens) {
    if (tokens >= 1024 * 1024 && tokens % (1024 * 1024) == 0) {
        return std::to_string(tokens / (1024 * 1024)) + "m";
    }
    if (tokens >= 1024 && tokens % 1024 == 0) {
        return std::to_string(tokens / 1024) + "k";
    }
    return std::to_string(tokens);
}

bool parse_context(const std::string & text, int & tokens) {
    size_t n = 0;
    while (n < text.size() && text[n] >= '0' && text[n] <= '9') {
        ++n;
    }
    if (n == 0 || n > 9) {
        return false;
    }
    const std::string unit = text.substr(n);
    int64_t v = std::atoll(text.substr(0, n).c_str());
    if (unit == "k" || unit == "K") {
        v *= 1024;
    } else if (unit == "m" || unit == "M") {
        v *= 1024 * 1024;
    } else if (!unit.empty()) {
        return false;
    }
    if (v < MIN_CONTEXT || v > MAX_CONTEXT) {
        return false;
    }
    tokens = (int) v;
    return true;
}

int about_words(int tokens) {
    int64_t words = (int64_t) tokens * 3 / 4;
    int64_t unit  = 1;
    while (words / unit >= 100) {
        unit *= 10;
    }
    return (int) ((words + unit / 2) / unit * unit);
}

// measured with the v1.2.4 engine on the test PC (2026-12-24), memory after loading, the chat length the only change:
//   RTX 3060, Cherry, expert cache fixed: 16k +225 MiB, 32k +672 MiB, 64k +1691 MiB over 8k
//   processor only, Kiwi (RAM):           16k +226 MiB, 32k +665 MiB, 64k +1554 MiB over 8k
//   the same card with a smaller cache:   64k +1702 MiB, 128k +3348 MiB over 8k
// 242 MiB for 8192 tokens holds the largest of them (the card at 64k) and is a little high for the others (about
// 280 MiB at 128k), which is the safe side: the plan then leaves a little more room. beyond 128k it is an estimate
static const int CONTEXT_MIB_PER_DEFAULT = 242;

int context_mib(int tokens) {
    return (int) (((int64_t) tokens * CONTEXT_MIB_PER_DEFAULT + DEFAULT_CONTEXT / 2) / DEFAULT_CONTEXT);
}

// v1.2.5: the same by precision and place, with the engine's smaller index (AIDEV_IDXCACHE_TRIM, on for every profile).
// measured on the test PC between chat lengths of 8k and 1m (design notes 4.2), MiB per 8192 tokens:
//   card, everything on it (Kiwi):  16 bit 193, 8 bit 132, 4 bit 85 to 95
//   card + RAM (Durian):            16 bit 187, 8 bit 117 to 121, 4 bit 77 to 83
//   processor only, RAM (Durian):   16 bit 184 to 190, 8 bit 108 to 113, 4 bit 67 to 72
// each number is the largest of its place and about 5% more. who switches the smaller index off by hand takes 242 / 165 /
// 116 on a card and 242 / 142 / 90 in RAM: the plan does not see that switch and counts too little then
struct chat_mib_row {
    int bits, card, ram;
};
static const chat_mib_row CHAT_MIB_PER_DEFAULT[] = {
    { 16, 205, 200 },
    { 8,  140, 119 },
    { 4,  100, 76  },
};

int chat_memory_mib(int tokens, int chat_bits, bool on_card) {
    const chat_mib_row * row = &CHAT_MIB_PER_DEFAULT[0]; // an unknown precision counts as the largest
    for (const auto & r : CHAT_MIB_PER_DEFAULT) {
        if (r.bits == chat_bits) {
            row = &r;
        }
    }
    return (int) (((int64_t) tokens * (on_card ? row->card : row->ram) + DEFAULT_CONTEXT / 2) / DEFAULT_CONTEXT);
}

int chat_bits_of(const profile_row & p, int user_chat_bits) {
    return valid_chat_bits(user_chat_bits) ? user_chat_bits : p.chat_bits;
}

static std::string gb_text(int64_t mib) {
    const int64_t tenths = (mib * 10 + 512) / 1024;
    return std::to_string(tenths / 10) + "." + std::to_string(tenths % 10) + " GB";
}

std::string context_gb_text(int tokens, int chats) {
    return gb_text((int64_t) context_mib(tokens) * (chats < 1 ? 1 : chats));
}

std::string chat_gb_text(int tokens, int chats, int chat_bits, bool on_card) {
    return gb_text((int64_t) chat_memory_mib(tokens, chat_bits, on_card) * (chats < 1 ? 1 : chats));
}

} // namespace aidev_plan
