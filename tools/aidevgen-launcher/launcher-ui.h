#pragma once

// aidevgen launcher v1.2.4: what people see. pure text, no I/O (launcher-main.cpp prints it and reads the
// replies), tested by tests/test-aidevgen-launcher-ui.cpp.
// the app asks the same four questions everywhere, in the same order and words: which model, where it
// runs, which profile, how much of a chat it remembers. leave one out and aidevgen picks it. screen, options,
// --dothemath, --help and the messages all read the same tables (aidev-plan.h, launcher-options.h).
// plain ASCII only in everything printed. words, not numbers: KL and memory numbers are only on the help page of
// one option and with --dothemath --details. a model that is big for the PC is "slower" or "very slow", never refused.

#include "aidev-plan.h"
#include "launcher-options.h"

#include <string>
#include <vector>

// --help, printed from launcher_options() and the two tables, in blocks: START, 1. The AI model, 2. Where it
// runs, 3. Quality against speed, 4. How much of a chat it remembers, MORE OPTIONS, FOR APPS, HELP ON ONE
// OPTION, EXAMPLES, OLDER OPTIONS, GOOD TO KNOW. every option once, with its meaning on the same row
std::string help_text_v2();
// `aidevgen --help model`: the page for one option. topic = the option's name without dashes, small letters
// (every name of launcher_options()). "" = no such option
std::string help_topic_text(const std::string & topic);
// the closest topic to a mistyped one ("modle" -> "model"); "" when nothing is close
std::string closest_help_topic(const std::string & typed);
// the same from a given options list (help_text_v2() passes launcher_options()); for the tests
std::string help_text_from(const std::vector<option_row> & rows);

// "Your PC: 64 GB memory, 12-core processor, graphics card RTX 3060 (12 GB)" (+ a second line when the card check
// failed, hung, or a card cannot be used). v1.2.7: every card type that aidevgen never ran has a line of its own
std::string facts_text(const aidev_plan::pc_facts & pc);

// "Cherry on the graphics card, profile exact" (gpu and hybrid are both "the graphics card")
std::string setup_title(const aidev_plan::setup & s);
// v1.2.7: the library of a card in words: "AMD ROCm", "Intel SYCL", "Apple Metal", "OpenCL", "Intel OpenVINO", "Vulkan"
std::string card_library_words(const std::string & backend);
// v1.2.7: what is said about card types before the engine starts: that an untested one is started, or (missing =
// library_missing_text()) why the processor does the work; "" for every other setup. goes_on: a lower setup is tried
// when this one does not start (not so in a speed test)
std::string card_start_text(const aidev_plan::setup & s, bool goes_on, const std::string & missing = "");
// v1.2.7: --library named cards and the plan uses none of them: why the processor does the work; "" = nothing to say
std::string library_missing_text(const aidev_plan::user_choice & asked, const aidev_plan::pc_facts & pc,
                                 const aidev_plan::plan_result & plan);
// one plain sentence when the setup runs at another place than the one that was asked for; "" when it does not.
// setup::reason says the same with its numbers
std::string changed_place_text(const aidev_plan::setup & s);

// the selection screen: facts, the recommended setup, the command that gives the same, and the keys Enter, M
// (model), W (where it runs), P (profile), C (chat length), D (every choice), H (help), Q. a setup that is not full
// speed gets one line that says so. v1.2.7: missing = library_missing_text(), "" = nothing; mac: says Mac, not PC
std::string screen_text(const aidev_plan::pc_facts & pc, const aidev_plan::plan_result & plan, const std::string & missing = "",
                        bool mac = false);

// --dothemath: the facts, then the setups in three blocks, numbered through: BEST FOR YOUR PC, OTHER AI MODELS YOU
// CAN RUN (best quality first; each model once on the card, at its better place), WITHOUT THE GRAPHICS CARD (fastest
// first; only when the card is used above). then how to start or measure one, only when `ask`: without a console
// aidevgen shows the list and exits, so nothing can be typed.
// with `details` (--dothemath --details) every row also gets its reason in technical words, the memory numbers and
// its full command. v1.2.7: untested card types that this PC has not measured follow in a fourth block, under one
// heading and without a speed; missing = library_missing_text()
std::string math_text(const aidev_plan::pc_facts & pc, const aidev_plan::plan_result & plan, bool ask = true,
                      bool details = false, const std::string & missing = "");
// the numbers of that table: row number - 1 -> index into plan.setups. math_text() and screen_input() both count
// with it. shorter than plan.setups when a model could run on the card in two ways
std::vector<int> table_order(const aidev_plan::plan_result & plan);

// said at a start with a profile that costs quality: "balanced: small quality cost. For the model's own output
// use --profile exact." the words are those of the list P and the help, from the row's own columns
std::string profile_note_text(const aidev_plan::profile_row & p);
// said at a start when the chats alone take more than the PC's memory (setup::chat_over_ram)
// card_computes: there it starts, and the saved states of a long chat fill the RAM as the chat grows
std::string chat_over_ram_text(bool card_computes = false);

// a chat that is nearly full (used >= 85% of limit) and one that is full; limit = tokens of one chat
std::string chat_nearly_full_text(int used, int limit);
std::string chat_full_text(int limit);
// v1.2.6: where finished chats are kept and how much of the drive they may take, two lines: a sentence and the full
// path of the folder, as it is. "" when they are not kept
std::string chat_store_text(const aidev_plan::setup & s);
// v1.2.6: said at a start when not even one full chat has room there (setup::chat_store_small); "" = nothing to say
std::string chat_store_small_text(const aidev_plan::setup & s);

// what is said when a setup starts without the screen's line for it: "Starting <title>." and, under it, the
// expected speed, what is downloaded first and a chat length that is not the usual one
std::string start_text(const aidev_plan::setup & s);
// before a speed test of a model that is not on the drive yet: it is downloaded first, with its size; "" when
// it is downloaded or the drive was not checked
std::string download_first_text(const aidev_plan::setup & s);

// true when the screen (or the --dothemath table) asks: a console, and no model was named or --dothemath
bool shows_screen(const cli_request & req, bool console);
// what the end of input does there: true only on the screen itself (math false, pending ""), which then starts
// the recommendation as a plain Enter does; under the table, a list or a test result aidevgen quits
bool starts_at_end_of_input(bool math, const std::string & pending);

// the sentence for a setup that is not full speed (slower, very slow, cannot run), ending with what to
// type next; "" for full speed
std::string answer_text(const aidev_plan::setup & s);

// "<model> did not start with <setup>. Trying <next setup>." ...
std::string step_down_text(const aidev_plan::setup & failed, const aidev_plan::setup & next);

// one line typed on the screen or under the math table
enum class screen_action {
    again,   // show `text`, then the screen (or the math table when `math` is true) for `choice` again
    start,   // start plan.setups[index]
    test,    // measure plan.setups[index] with the benchmark, then after_test_keys() under the result
    quit,
};
struct screen_reply {
    screen_action           action = screen_action::again;
    int                     index  = -1;
    bool                    math   = false;   // which view comes next for `again`
    aidev_plan::user_choice choice;           // the user's fixed choices after this line
    std::string             text;             // what to print first ("" = nothing): a sub-menu, a hint
    std::string             pending;          // "M" | "W" | "P" | "C": that list is open (`text` is the list, or a
                                              // hint when the line was no row of it); "" = no list
};
// state machine of the screen. `pending` is "" on the screen itself, or "M" / "W" / "P" / "C" while a sub-menu
// (models / places / profiles / chat lengths, numbered) is open; the reply's `text` carries the sub-menu and the caller
// passes the same letter back as `pending` with the next line.
// a number picks, 0 or an empty line gives that choice back to aidevgen; anything else leaves the list open.
// the caller's loop: take `choice`; print `text`; when reply.pending is not "", a list is open: read the
// next line and pass reply.pending with it, without showing the screen again. else plan again for `choice`
// and show the screen (or the table when `math`), and read the next line with pending "".
screen_reply screen_input(const std::string & line, const std::string & pending, bool math,
                          const aidev_plan::pc_facts & pc, const aidev_plan::plan_result & plan,
                          const aidev_plan::user_choice & current);

// after a speed test of plan.setups[index] the result stays in sight: the caller prints after_test_keys()
// under it and passes after_test_pending(index) as `pending` with the next line. S then starts that setup,
// Enter shows the table again, Q quits; anything else gives a hint and the same `pending` back
std::string after_test_keys();
std::string after_test_pending(int index);
