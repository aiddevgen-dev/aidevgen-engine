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
//
// v1.2.6 adds two things. a file that holds one of them says "version 1.2.6" in its first line, so a launcher of
// v1.2.5 takes it for another version's and does not use it; a file without them is still the one of v1.2.5, letter
// for letter. both versions are read here
//   setup ... est_tok_s=76.10 chat=2013:19.60,8104:19.95     ms of one step with so many tokens in the chat
//   tried model=... (the same words, tok_s=0.00)             the short speed check gave no number for this setup, or
//                                                            was skipped: it is not asked for again
//
// v1.2.6, what a guessed word costs (measured_speed::no_guess_ms_token and the three after it): two more lines right
// after the line of their setup, of the same setup and with est_tok_s=0.00. the older launchers refuse a file with a
// word they do not know, but a line without an estimate is one that they read, keep and never use, and that goes away
// together with the line of its setup. so the first line of the file stays as it is. all four are tokens per second:
//   setup ... guesses=0 tok_s=21.80 read_tok_s=14.33 ... est_tok_s=0.00    the words of the main model itself: in a
//                                                       reply without guesses / in one with them (one word per step)
//   setup ... guesses=3 tok_s=32.38 read_tok_s=18.48 ... est_tok_s=0.00    the guessed words: tried / kept
// they are measured while the setup guesses, and stay when a later measurement of it has none (a plan may turn guessing
// off because of them): the second line then says guesses=-1
//
// v1.2.7, a setup on an untested card type (setup::untested_card): each of its lines says which library ran it
//   setup ... est_tok_s=41.00 library=ROCm chat=...          the plan's own number for it, which nobody is shown
// the older launchers would show that speed for a card they know, or refuse the word, so a file with such a line says
// "version 1.2.7" in its first line and they do not use it. every other file is written as before, letter for letter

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
constexpr const char * FIRST_LINE_126 = "aidevgen measured speeds, version 1.2.6"; // the same engine speeds, more in a line
constexpr const char * FIRST_LINE_127 = "aidevgen measured speeds, version 1.2.7"; // the same, with a setup on an untested card type

// which PC a record is from: the text of the hardware cache (hardware_fingerprint), split in two. the cards are
// only looked at when something could run on them, so their part cannot always be compared. v1.2.7: the cards of
// hw_info::other_gpus are not in it (see hardware_fingerprint)
struct pc_print {
    std::string pc;                  // RAM, cores, memory sticks
    std::string cards;               // every card with its memory; "" = no card
    bool        cards_known = false; // false: the card check was not run or failed
};
pc_print make_pc_print(const hw_info & hw, const memory_info & mem, bool cards_known);

// text in, rows out (v1.2.6: a row with tok_s 0 is a "tried" one, the plan does not use it). no rows when the text is damaged, from another version or from another PC: never an error
std::vector<aidev_plan::measured_speed> read_record(const std::string & text, const pc_print & now);

// the new text of the record: what still counts of `old_text`, and `m` in place of an older one of the same setup. when
// `m` does not say what a guessed word costs and the older one did, those four numbers stay
std::string add_to_record(const std::string & old_text, const pc_print & now, const aidev_plan::measured_speed & m);

// what a finished speed test of setup `s` may keep in the record. false (m untouched) when the number does not
// stand for that setup: a --force plan (forced), several chats (the test asks one at a time, the plan's speed is
// for all of them together), or a question without an answer
bool benchmark_row(const aidev_plan::setup & s, const std::vector<double> & tok_s, bool forced,
                   aidev_plan::measured_speed & m);

//
// v1.2.6: what the engine says about one reply
//

// the body of a chat request. the reply is streamed with its numbers in every piece, so a reply that is cut off by
// the time limit still gives a speed. keep = false: the engine does not keep this chat for later. no_guess = true: it
// writes this reply without any guessed word
std::string chat_request(const std::string & question, int max_tokens, bool keep, bool no_guess = false);

struct reply_timings {
    double cached   = 0; // tokens of the chat that were in the engine already
    double read     = 0; // tokens read in, and the time it took
    double read_ms  = 0;
    double written  = 0; // tokens of the reply, and the time from the first one to the last one
    double write_ms = 0;
    double right    = 0; // guessed tokens that were kept
    double tried    = 0; // guessed tokens, kept or not
};
// the last complete "timings" of a response, also of one that was cut off. false = there is none
bool   read_timings(const std::string & response, reply_timings & t);
double reply_tok_s(const reply_timings & t);   // 0 = too short to say anything
double reply_step_ms(const reply_timings & t); // ms of one step, which gives 1 + the kept guesses; 0 as above

//
// v1.2.6: a long chat, measured in stages (the benchmark)
//

// all stages together, seconds. the measurement notes of 2026-12-25, section 6, count about 25 s for a setup on a
// card and 60 s on the processor; this has room for a slower PC (estimate)
constexpr int FILL_LIMIT_S      = 90;
constexpr int FILL_REPLY_TOKENS = 64; // the reply after a stage: about 30 steps (estimate)

bool long_chat_switch(); // V126_LONG_CHAT_STAGES

// how full the chat is made, in tokens: 2,000 (what reading speeds are measured with), then 8k, 16k, 32k ... never
// above 90% of `chat_tokens`, the reply included
std::vector<int> fill_stages(int chat_tokens);

// one text that grows at its end, the question before it, so that each stage only reads what was added
class chat_fill {
  public:
    explicit chat_fill(int chat_tokens) : stages_(fill_stages(chat_tokens)) {}
    // the next request; "" = nothing more to measure in the time that is left
    std::string next(double seconds_left);
    // its reply; false = it gave no number, and no more is asked
    bool take(const reply_timings & t);
    // into the row of the benchmark: the reading speed, and the stages when there are two or more
    void add_to(aidev_plan::measured_speed & m) const;

  private:
    std::vector<int> stages_;
    size_t           at_         = 0;     // the stage that comes next
    int              sentences_  = 0;     // of the text that was asked last
    int              tokens_     = 0;     // the chat after the last measured stage
    double           read_tok_s_ = 0;     // reading speed of the first stage
    bool             again_      = false; // the engine read the whole chat again, not only what was added
    std::vector<std::pair<int, double>> step_ms_;
};

//
// v1.2.6: the short speed check at a first start
//

// the most it may take, seconds, and what one reply may take of it (estimates: calculated from the notes' speeds the
// whole check takes 5 to 12 seconds on the test PC)
constexpr int SELF_MEASURE_LIMIT_S = 20;
constexpr int SELF_MEASURE_REPLY_S = 8;
// the engine looks once a second whether somebody still reads a reply: after one that was cut off, its place is free
// again after this time
constexpr int SELF_MEASURE_SETTLE_MS = 1500;

bool self_measure_switch(); // V126_SELF_MEASURE

// true when a start of `s` measures itself: for people always, for an app (json) only when it asked (--self-measure),
// and only while the record has nothing about this setup. switched_on = self_measure_switch()
bool self_measure_due(bool switched_on, bool json, bool asked, const aidev_plan::setup & s,
                      const std::vector<aidev_plan::measured_speed> & rows);

// the two requests: a few words that wake the engine up, then the question whose speed counts. its reply is as long
// as the time allows at the speed of the first one
std::string self_measure_warm_up();
std::string self_measure_question(double warm_up_tok_s);

//
// v1.2.6: what a guessed word costs on this PC (measurement notes of 2026-12-25, 4.1): the same question once more,
// written without guesses. the record keeps the raw numbers of both replies, nothing here decides anything with them.
// the reply without guesses is a little slower than on an engine that was started without guessing: its words still go
// into the memory of the guessing side
//

bool price_switch(); // V126_PRICE_MEASURE

// the request after the reply `with` guesses. "" = nothing is asked: switched off, a setup that does not guess, no
// guess was tried, or the time that is left is too short for a reply that says something
std::string no_guess_question(bool switched_on, const aidev_plan::setup & s, const reply_timings & with, double seconds_left);

// the numbers of both replies into the row; false = one of them says nothing, and the row stays as it is
bool add_price(const reply_timings & with, const reply_timings & without, aidev_plan::measured_speed & m);

// what goes into the record: the speed, or tok_s 0 ("tried") when there is none
aidev_plan::measured_speed self_measure_row(const aidev_plan::setup & s, double tok_s);

// what people read; an app gets none of it
enum class self_measure_end { measured, skipped, no_result };
std::string self_measure_text(bool can_skip);
std::string self_measure_end_text(self_measure_end end, double tok_s);

// the engine's log lines of the check's own replies: they must not show up as "Reply speed" or as a `speed` event.
// they are read after the check has ended; every reply that began ends with one "stop processing" line
class own_replies {
  public:
    void began() { ++left_; }
    bool covers(const std::string & line);

  private:
    int left_ = 0;
};

} // namespace aidevgen_measured
