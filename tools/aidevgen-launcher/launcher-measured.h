#pragma once

// aidevgen v1.2.5: the record of what this PC measured itself. `aidevgen --benchmark` adds a line, every
// later start reads the record into aidev_plan::pc_facts::measured. pure C++17, no OS includes in this header.
//
// the file (plain ASCII, no paths, no names of people):
//   aidevgen measured speeds, version 1.2.5
//   pc ram=...;logical=...;physical=...;mem=...      the hardware cache's fingerprint without the cards
//   cards ;gpu=CUDA,CUDA0,12884901888                its cards part; "cards unknown" = never looked at
//   setup model=kiwi where=gpu profile=exact context=8192 chats=1 chat_bits=16 threads=1 guesses=3 tok_s=98.20
//         read_tok_s=0.00 card_cache_mib=0 read_batch=1024 est_tok_s=76.10                             (one line)
//   end                                              a file that was cut off has no end line

#include "aidev-plan.h"
#include "launcher-core.h"
#include "launcher-memory.h"

#include <string>
#include <vector>

namespace aidevgen_measured {

constexpr const char * FILE_NAME = "aidevgen-measured.txt"; // next to aidevgen-hwcache.txt

// the first line. the speeds belong to this release's engine: a release that changes how fast it is must change
// this line, or old numbers are shown as measured
constexpr const char * FIRST_LINE = "aidevgen measured speeds, version 1.2.5";

// which PC a record is from: the text of the hardware cache (hardware_fingerprint), split in two. the cards are
// only looked at when something could run on them, so their part cannot always be compared
struct pc_print {
    std::string pc;                  // RAM, cores, memory sticks
    std::string cards;               // every card with its memory; "" = no card
    bool        cards_known = false; // false: the card check was not run or failed
};
pc_print make_pc_print(const hw_info & hw, const memory_info & mem, bool cards_known);

// text in, rows out. no rows when the text is damaged, from another version or from another PC: never an error
std::vector<aidev_plan::measured_speed> read_record(const std::string & text, const pc_print & now);

// the new text of the record: what still counts of `old_text`, and `m` in place of an older one of the same setup
std::string add_to_record(const std::string & old_text, const pc_print & now, const aidev_plan::measured_speed & m);

// what a finished speed test of setup `s` may keep in the record. false (m untouched) when the number does not
// stand for that setup: a --force plan (forced), several chats (the test asks one at a time, the plan's speed is
// for all of them together), or a question without an answer
bool benchmark_row(const aidev_plan::setup & s, const std::vector<double> & tok_s, bool forced,
                   aidev_plan::measured_speed & m);

} // namespace aidevgen_measured
