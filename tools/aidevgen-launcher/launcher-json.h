#pragma once

// aidevgen launcher v1.2.4: what `--json` prints. one JSON object per line, one line per event, for an app that
// starts aidevgen and reads its output. pure text, no I/O: launcher-main.cpp prints the lines, the tests are in
// tests/test-aidevgen-launcher.cpp.
// the names of the events and fields are a promise to the writers of those apps (`aidevgen --help json`): a field
// may be added, none may be renamed or removed. v1.2.5 added fields at the END of SETUP and of "ready", v1.2.6 two
// at the end of "ready". v1.2.7 added two at the end of a card object ("shared_memory", "tested") and two at the end of
// SETUP ("untested_card", "shared_card"); they are there only where they say something, as ram_host_gb is: see
// json_card_kind() and json_setup_kind()
// plain ASCII: every other character is written as \uXXXX, so no app has to know an encoding.

#include "aidev-plan.h"
#include "launcher-core.h"
#include "launcher-options.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

//
// values
//

// a text in quotes. a byte that is no valid UTF-8 becomes \ufffd, the sign for "unreadable"
inline std::string json_string(const std::string & s) {
    std::string out = "\"";
    const auto  hex = [&out](uint32_t unit) {
        char buf[8];
        snprintf(buf, sizeof(buf), "\\u%04x", (unsigned) (unit & 0xFFFF));
        out += buf;
    };
    for (size_t i = 0; i < s.size();) {
        const uint32_t first = (unsigned char) s[i];
        size_t         n     = first < 0x80 ? 1 : first < 0xC0 ? 0 : first < 0xE0 ? 2 : first < 0xF0 ? 3 : first < 0xF8 ? 4 : 0;
        bool           ok    = n > 0 && i + n <= s.size();
        uint32_t       c     = n == 1 ? first : first & (0x7Fu >> n);
        for (size_t k = 1; ok && k < n; ++k) {
            const uint32_t next = (unsigned char) s[i + k];
            ok = (next & 0xC0) == 0x80;
            c  = (c << 6) | (next & 0x3F);
        }
        ok = ok && !(n == 2 && c < 0x80) && !(n == 3 && (c < 0x800 || (c >= 0xD800 && c < 0xE000))) &&
             !(n == 4 && (c < 0x10000 || c > 0x10FFFF));
        if (!ok) {
            c = 0xFFFD;
            n = 1;
        }
        i += n;
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c >= 0x20 && c < 0x7F) {
                    out += (char) c;
                } else if (c < 0x10000) {
                    hex(c);
                } else {
                    hex(0xD800 + ((c - 0x10000) >> 10));
                    hex(0xDC00 + ((c - 0x10000) & 0x3FF));
                }
        }
    }
    return out + "\"";
}

// one decimal; 0.0 for a value that is not known (JSON has no word for "not a number")
inline std::string json_number(double v) {
    char buf[64];
    snprintf(buf, sizeof(buf), "%.1f", std::isfinite(v) && v > 0 && v < 1e12 ? v : 0.0);
    return buf;
}

inline const char * json_bool(bool b) {
    return b ? "true" : "false";
}

inline const char * json_drive(aidev_plan::drive_kind d) {
    switch (d) {
        case aidev_plan::drive_kind::ssd:       return "ssd";
        case aidev_plan::drive_kind::hdd:       return "hdd";
        case aidev_plan::drive_kind::removable: return "removable";
        case aidev_plan::drive_kind::unknown:   break;
    }
    return "unknown";
}

inline const char * json_answer(aidev_plan::answer a) {
    switch (a) {
        case aidev_plan::answer::full_speed: return "full_speed";
        case aidev_plan::answer::slower:     return "slower";
        case aidev_plan::answer::very_slow:  return "very_slow";
        case aidev_plan::answer::cannot_run: break;
    }
    return "cannot_run";
}

//
// PC and SETUP
//

// v1.2.7: the last two fields of a card object. they are there when the list holds a card type that aidevgen never ran
// (it shares the RAM, or it is used through another library), and then on every card of the list. without them a card
// is one of those before: shared_memory false, tested true. so a PC without such a card gets the line of v1.2.6
inline std::string json_card_kind(const aidev_plan::pc_facts & pc, const aidev_plan::card_fact & c) {
    const bool news = std::any_of(pc.cards.begin(), pc.cards.end(),
                                  [](const aidev_plan::card_fact & o) { return !aidev_plan::card_tested(o); });
    return news ? ",\"shared_memory\":" + std::string(json_bool(c.shared_memory)) + ",\"tested\":" +
                  json_bool(aidev_plan::card_tested(c))
                : std::string();
}

// free_gb 0.0 = not known. `cards` is also empty when nobody looked (a start on the processor only).
// ram_host_gb and cores_host (v1.2.6) are there only when a container limit lowered ram_gb or cores
inline std::string json_pc(const aidev_plan::pc_facts & pc) {
    std::string cards;
    for (const auto & c : pc.cards) {
        cards += std::string(cards.empty() ? "" : ",") + "{\"name\":" + json_string(c.description.empty() ? c.dev_name : c.description) +
                 ",\"memory_gb\":" + json_number((double) c.mem_total / (double) aidev_plan::GiB) +
                 ",\"free_gb\":" + json_number((double) c.mem_free / (double) aidev_plan::GiB) +
                 ",\"backend\":" + json_string(c.backend) + ",\"usable\":" + json_bool(c.usable) + json_card_kind(pc, c) + "}";
    }
    const std::string host = pc.ram_host == 0 ? std::string() :
        ",\"ram_host_gb\":" + std::to_string(aidev_plan::ram_size_gb(pc.ram_host)) + ",\"cores_host\":" + std::to_string(pc.cores_host);
    return "{\"ram_gb\":" + std::to_string(aidev_plan::ram_size_gb(pc.ram_total)) + ",\"cores\":" + std::to_string(pc.cores) +
           ",\"drive\":\"" + json_drive(pc.model_drive) + "\",\"cards\":[" + cards + "]" + host + "}";
}

// what a setup is: the part that "ready" and SETUP share. no braces around it. chats = the places that the engine
// gets, also with --chats auto (v1.2.6)
inline std::string json_identity(const aidev_plan::setup & s) {
    return "\"model\":" + json_string(s.model) + ",\"where\":\"" + aidev_plan::place_word(s.where) + "\",\"profile\":" +
           json_string(s.profile) + ",\"context\":" + std::to_string(s.context) + ",\"chats\":" + std::to_string(chats_started(s));
}

// no braces around it either: "choices" adds two fields. speed_estimate 0.0 = no estimate; downloaded is false
// also when the download folder could not be checked. these are the fields of v1.2.4
inline std::string json_setup_fields(const aidev_plan::setup & s) {
    const aidev_plan::model_row * m = aidev_plan::find_model(s.model);
    return json_identity(s) + ",\"quality\":\"" + (m != nullptr ? aidev_plan::quality_word(*m) : "") + "\",\"answer\":\"" +
           json_answer(s.ans) + "\",\"speed_estimate\":" + json_number(s.est_tok_s) + ",\"downloaded\":" +
           json_bool(s.to_download == 0) + ",\"command\":" + json_string(setup_command(s));
}

// v1.2.7: true for a setup that the two newest fields say something about
inline bool json_new_card_setup(const aidev_plan::setup & s) {
    return s.untested_card || s.shared_card;
}

// v1.2.7: the last two fields of SETUP, on a setup of a card type that aidevgen never ran or that shares the RAM. in
// "choices" every setup of the list carries them when one does (`always`). without them both are false
inline std::string json_setup_kind(const aidev_plan::setup & s, bool always = false) {
    return always || json_new_card_setup(s)
               ? ",\"untested_card\":" + std::string(json_bool(s.untested_card)) + ",\"shared_card\":" + json_bool(s.shared_card)
               : std::string();
}

// v1.2.5: the fields added to SETUP, after every field of v1.2.4 (in "choices" after "n" and "recommended").
// longest_chat 0 and a speed of 0.0 = not counted; gave_up holds codes (aidev-plan.h, setup::gave_up);
// may_not_start = the chat alone is more than the RAM; speed_source "estimate" | "measured" | "corrected"
inline std::string json_setup_added(const aidev_plan::setup & s) {
    std::string gave_up;
    for (const auto & code : s.gave_up) {
        gave_up += (gave_up.empty() ? "" : ",") + json_string(code);
    }
    return ",\"chat_bits\":" + std::to_string(s.chat_bits) + ",\"longest_chat\":" + std::to_string(s.longest_chat) +
           ",\"speed_estimate_full_chat\":" + json_number(s.est_tok_s_full_chat) +
           ",\"reading_speed_estimate\":" + json_number(s.est_read_tok_s) + ",\"gave_up\":[" + gave_up +
           "],\"may_not_start\":" + json_bool(s.chat_over_ram) + ",\"low_page_file\":" + json_bool(s.low_page_file) +
           ",\"speed_source\":" + json_string(s.speed_source);
}

inline std::string json_setup(const aidev_plan::setup & s) {
    return "{" + json_setup_fields(s) + json_setup_added(s) + json_setup_kind(s) + "}";
}

// a --force start has no plan behind it: only what is known of it, and the command that starts it
inline std::string json_force_setup(const aidev_plan::setup & s, const std::string & force) {
    return "{" + json_identity(s) + ",\"command\":" + json_string("aidevgen --force " + force) + "}";
}

//
// the events
//

inline std::string json_plan(const aidev_plan::pc_facts & pc, const aidev_plan::setup & s) {
    return "{\"event\":\"plan\",\"pc\":" + json_pc(pc) + ",\"setup\":" + json_setup(s) + "}";
}

// --dothemath: the rows of the table that people see, with the same numbers. `order` = launcher-ui's table_order():
// row number - 1 -> index into plan.setups (typing 3 on the screen and "n":3 here are the same setup)
inline std::string json_choices(const aidev_plan::pc_facts & pc, const aidev_plan::plan_result & plan,
                                const std::vector<int> & order) {
    std::string setups;
    int         n     = 0;
    const bool  kinds = std::any_of(plan.setups.begin(), plan.setups.end(), json_new_card_setup); // v1.2.7
    for (int i : order) {
        if (i < 0 || i >= (int) plan.setups.size()) {
            continue;
        }
        n++;
        setups += std::string(n == 1 ? "" : ",") + "{" + json_setup_fields(plan.setups[(size_t) i]) + ",\"n\":" + std::to_string(n) +
                  ",\"recommended\":" + json_bool(i == plan.recommended) + json_setup_added(plan.setups[(size_t) i]) +
                  json_setup_kind(plan.setups[(size_t) i], kinds) + "}";
    }
    return "{\"event\":\"choices\",\"pc\":" + json_pc(pc) + ",\"setups\":[" + setups + "]}";
}

inline std::string json_download(const std::string & model, int64_t bytes_left) {
    return "{\"event\":\"download\",\"model\":" + json_string(model) + ",\"bytes_left\":" + std::to_string(bytes_left) + "}";
}

inline std::string json_starting(const std::string & model, int port) {
    return "{\"event\":\"starting\",\"model\":" + json_string(model) + ",\"port\":" + std::to_string(port) + "}";
}

// a start failed; `next` is the lower setup that is tried now
inline std::string json_retry(const aidev_plan::setup & next) {
    return "{\"event\":\"retry\",\"reason\":\"did_not_start\",\"setup\":" + json_setup(next) + "}";
}

// chat_store: the full path of the folder for finished chats, "" = they are not kept; its limit in GB (v1.2.6)
inline std::string json_ready(const aidev_plan::setup & s, int port) {
    const std::string url = "http://127.0.0.1:" + std::to_string(port);
    return "{\"event\":\"ready\",\"url\":\"" + url + "\",\"api\":\"" + url + "/v1\"," + json_identity(s) +
           ",\"chat_bits\":" + std::to_string(s.chat_bits) + ",\"chat_store\":" + json_string(s.chat_store_dir) +
           ",\"chat_store_limit_gb\":" + json_number((double) s.chat_store_limit_mb / 1024) + "}";
}

inline std::string json_speed(double tokens_per_second) {
    return "{\"event\":\"speed\",\"tokens_per_second\":" + json_number(tokens_per_second) + "}";
}

// setup_text: json_setup() or json_force_setup() of the measured setup
inline std::string json_benchmark(double tokens_per_second, const std::string & setup_text) {
    return "{\"event\":\"benchmark\",\"tokens_per_second\":" + json_number(tokens_per_second) + ",\"setup\":" + setup_text + "}";
}

inline std::string json_chat_nearly_full(int used, int limit) {
    return "{\"event\":\"warning\",\"code\":\"chat_nearly_full\",\"used\":" + std::to_string(used) + ",\"limit\":" +
           std::to_string(limit) + "}";
}

// the message is the sentence that people see, without its line breaks
inline std::string json_error(const std::string & code, const std::string & sentence) {
    std::string line;
    for (char c : sentence) {
        const bool space = c == ' ' || c == '\n' || c == '\r' || c == '\t';
        if (!space) {
            line += c;
        } else if (!line.empty() && line.back() != ' ') {
            line += ' ';
        }
    }
    if (!line.empty() && line.back() == ' ') {
        line.pop_back();
    }
    return "{\"event\":\"error\",\"code\":" + json_string(code) + ",\"message\":" + json_string(line) + "}";
}

// the last line of every run, except after "choices"
inline std::string json_stopped(int exit_code) {
    return "{\"event\":\"stopped\",\"exit_code\":" + std::to_string(exit_code) + "}";
}
