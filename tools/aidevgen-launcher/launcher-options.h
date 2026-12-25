#pragma once

// aidevgen launcher v1.2.4: the ONE options list. the program reads its options from it (parse_cli) and
// the help is printed from it (launcher-ui.cpp), so the two cannot differ. a new model row in
// common/aidev-models.inc shows up here, and so in the help, by itself.
// also here: how a setup of the plan becomes llama-server's options (setup_args / setup_env); nothing
// else may add engine options for a planned start. `--force <plan>` keeps its own old path
// (force_plan + build_args in launcher-core.cpp), unchanged.

#include "aidev-plan.h"

#include <functional>
#include <string>
#include <utility>
#include <vector>

struct launch_plan; // launcher-core.h: a --force start

struct option_row {
    std::string name;    // "--model", "--profile", ...
    std::string value;   // "" = no value; else the value's name for the help ("NAME", "N", "<plan>")
    std::string group;   // "Model" | "Where" | "Profile" | "Context" | "More" | "Apps" | "Help" | "Older"
    std::string help;    // one plain line
};
// in the order of the help: --model, --where, --profile, --context, then More (--chats, --chat-bits, --threads,
// --benchmark, --dothemath, --details), Apps (--json, --no-browser, --port), Help (--help), Older (--exact,
// --force, --redetect)
const std::vector<option_row> & launcher_options();

struct cli_request {
    bool help      = false;
    std::string help_topic;      // `--help model`: the option to explain, small letters, no dashes; "" = whole help
    bool details   = false;      // --details: with --dothemath, the reasons in technical words too
    bool json      = false;      // --json: one line of JSON per event on stdout, never a question, no screen
    bool no_browser = false;     // --no-browser: the chat page is not opened
    int  port      = 0;          // --port N (1024..65535); 0 = the first free one from 8080
    bool dothemath = false;
    bool benchmark = false;
    bool redetect  = false;
    bool exact     = false;      // the old --exact: same as --profile exact
    std::string force;           // the old --force value; "" = not given
    std::string threads;         // --threads value as typed; "" = not given
    aidev_plan::user_choice choice; // --model, --where, --profile, --context, --chats, --chat-bits (and --exact, --threads)
    bool        bad = false;     // stop: print `message`, wait for Enter, exit code 2
    std::string message;         // for bad: names the closest real option when one is close; never echoes
                                 // the typed text (it can be a dragged-in file path)
};
// args = argv without argv[0]. both "--opt value" and "--opt=value" are accepted. two different models,
// two different places, an unknown profile, --chats outside 1..8, --force together with a new choice:
// bad, with a plain sentence.
cli_request parse_cli(const std::vector<std::string> & args);
// the closest real option name to a mistyped one ("--modle" -> "--model"); "" when nothing is close
std::string closest_option(const std::string & typed);
// the short forms that v1.2.4 never published and that are gone: "--kiwi" -> "--model kiwi", "--cpu" ->
// "--where cpu" (every model id of the table, and cpu / gpu / hybrid); "" for anything else. parse_cli answers
// "Did you mean --model kiwi?" with it and stops (exit code 2)
std::string removed_option_hint(const std::string & typed);

// llama-server's argv for one setup of the plan; the first element is the exe path. helper_path = the local
// path of the model's helper file, "" when it is not next to the program. with use_helper the file is passed
// as --mtp-override <helper_path>, or as --mtp-override-hf <the row's helper_file> when helper_path is "":
// the engine then fetches it from the model's own repository.
// the meaning of every setup field is written next to it in common/aidev-plan.h.
std::vector<std::string> setup_args(const aidev_plan::setup & s, const aidev_plan::model_row & m, int port,
                                    const std::string & bindir, const std::string & helper_path);
// AIDEV_* variables for the child process
std::vector<std::pair<std::string, std::string>> setup_env(const aidev_plan::setup & s);
// the switch of the engine's own test of the graphics cards (src/aidev-gpu-cc-check.cpp); "0" = off
constexpr const char * CARD_TEST_SWITCH = "AIDEV_GPU_CC_CHECK";
// what of `env` aidevgen may set for a child: every variable that the person set by hand stays theirs
std::vector<std::pair<std::string, std::string>> env_to_set(std::vector<std::pair<std::string, std::string>> env,
                                                            const std::function<bool(const std::string &)> & set_by_hand);
// true when a start may run with the engine's own card test switched off: it does not use CUDA, or the PC has a
// refused card and the start uses none of them. never when it uses a card marked unusable
bool card_test_may_be_off(const std::string & backend, const std::vector<std::string> & devices,
                          const std::vector<std::string> & unusable_cuda);
// the aidevgen command that starts exactly this setup, e.g. "aidevgen --model durian --where hybrid --profile
// balanced"; with "--context 64k" when the chat length is not the default, "--chat-bits N" when the user typed it
// (v1.2.5), and "--chats N" above one chat
std::string setup_command(const aidev_plan::setup & s);

// v1.2.5: the one line said at a start where a typed --chat-bits does something else than elsewhere: with a profile
// that keeps 16 bit by itself (exact), and on a graphics card that is not used through CUDA. "" = nothing to say
std::string chat_bits_note_text(const aidev_plan::setup & s);

// v1.2.5: the engine ends by itself when the PC has no memory left for a chat that grew: its exit code and its line
// on stderr (the engine's side of this is in the same release)
constexpr long long    CHAT_MEMORY_STOP_CODE = 12;
constexpr const char * CHAT_MEMORY_STOP_LINE = "aidev: out of memory: the chat memory could not grow";
bool is_chat_memory_stop_line(const std::string & line);
// what a person is told after that stop, one sentence that says what to type next; "" = the engine ended for another
// reason. s = the setup that ran; forced = a --force start, which takes no other options
std::string chat_memory_stop_text(long long exit_code, bool line_seen, const aidev_plan::setup & s, bool forced);

// v1.2.5: the precision of the chat memory of a --force start. nothing is passed for it: the engine takes that of
// its profile, and keeps 16 bit on a card that is not NVIDIA
int force_chat_bits(const launch_plan & plan);

// v1.2.5: Windows may refuse the memory a start needs (setup::low_page_file): the line a person reads. "" = nothing
// to say. an app gets no event for it, the setup has the field
std::string low_page_file_text(const aidev_plan::setup & s);
