#pragma once

// aidevgen v1.2.4: the one plan. v1.2.5 adds long chats with little memory: every addition is marked "v1.2.5".
//
//   facts of the PC + model table + profile table + what the user fixed
//       ->  one plan: every setup that can run here, best first, with where each part of the model goes, the
//           engine settings, an expected speed and one of four answers.
//
// the launcher's screen, its options, --dothemath, --help and its messages are all views of this one result.
//
// pure C++17, standard library only: no llama/ggml/OS includes. the launcher links no engine library, so it
// compiles these files directly (tools/aidevgen-launcher/CMakeLists.txt); the engine can use them later.
//
// the idea everything hangs on: the model file stays on the SSD and is never needed completely. each word
// needs a small part of it (8 of 256 experts per layer with `exact`, fewer with the faster profiles), and
// the speed depends on where that part is when it is needed: on the card, in RAM, or still on the SSD.
// so memory size never decides WHETHER a model runs, only how fast. nothing in here refuses a model for
// memory; the only refusal is a drive with no room for the file.
//
// who decides what:
//   A. the user's choices change what you get: the model, the profile, where it runs (CPU, GPU, hybrid).
//      what the user fixed stays fixed; what was left out is picked here.
//   B. the engine's choices only change speed and memory, never a reply: placement, cache size, how many
//      words are guessed ahead, threads, the lookup table on the SSD. they scale with the hardware.
//
// who writes what:
//   aidev-plan-tables.cpp   the two tables (rows: aidev-models.inc, aidev-profiles.inc)
//   aidev-plan-place.cpp    where the parts go (the ladder) and the four answers
//   aidev-plan-rules.cpp    words per step, threads, recommended profile, expected speed, the list order

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace aidev_plan {

constexpr uint64_t MiB = 1024ull * 1024;
constexpr uint64_t GiB = 1024ull * 1024 * 1024;

// the engine leaves its fast path above this many words in one step (src/llama-moe-cache.cpp, max_in_graph)
constexpr int MAX_WORDS_PER_STEP = 8;
// every layer has this many experts; a profile uses profile_row::experts of them for one word
constexpr int EXPERTS_PER_LAYER = 256;
// how much of ONE chat the model keeps in mind, in tokens (--context). 8192 is what every start had before the
// option existed and the only length that was run by us; the model files allow MAX_CONTEXT (their
// context_length). `k` in a size means 1024: 8k = 8192, 64k = 65536, 1m = 1048576
constexpr int DEFAULT_CONTEXT = 8192;
constexpr int MIN_CONTEXT     = 2048;
constexpr int MAX_CONTEXT     = 1048576;

// v1.2.5: precision of the chat memory in bits per number (--chat-bits; the engine's -ctk / -ctv). 16 is what
// every start had before; 8 and 4 hold the same chat in less memory. a profile row carries its own (16 for exact,
// 4 for the others: a project decision); a value typed by the user wins
inline bool valid_chat_bits(int bits) { return bits == 4 || bits == 8 || bits == 16; }

//
// v1.2.6: defaults that our speed and quality tests decide ("test TB1" etc. = rows of the design notes of 2026-12-25,
// not in this repository). all false: the plan and the engine's command are those of v1.2.6 as first built. turning one
// on is the change of its line here, nothing else. what a person typed still wins
//
// the drafting block's chat memory at 4 bit too (-ctkd q4_0 -ctvd q4_0), where the chat memory is 4 bit. one for the
// processor alone, one for a card that holds everything, one for card + processor. decided by test TB1 (2026-12-26,
// 19 rows): about 2 to 3 MiB less per 1,000 tokens of chat in every place.
// processor: the same replies word for word and the same speed. so: on
// card: no slower on the CUDA build (questions, and a chat of 45,000 tokens), and the Vulkan build starts and answers
// with it (one NVIDIA card; no AMD or Intel card was run). the wording of replies changes, as with every change of
// the guesses on a card. so: on
// card + processor: fewer guessed words kept per step in four of four pairs and one pair more than 3% slower. so: off
constexpr bool V126_DRAFT_KV_4BIT_CPU    = true;
constexpr bool V126_DRAFT_KV_4BIT_CARD   = true;
constexpr bool V126_DRAFT_KV_4BIT_HYBRID = false;
// guessing goes off where the price of a guessed word, measured on this PC (measured_speed), says that it does not
// pay, by more than a margin. without the measured numbers, and with exact, the rule as before. the rule is from the
// notes on the plan's math. decided by test TB2 (2026-12-26): on the test PC guessing pays in every measured setup, so
// the rule changes nothing there. the price is one pair of short replies, kept for good: one disturbed reply would
// switch guessing off on that PC, and no option brings it back yet. so: off, the numbers are measured and kept
constexpr bool V126_GUESS_BY_PRICE = false;
// fast, faster, turbo and turbo_plus on the processor look at 256 blocks of the chat in place of 512. decided by test
// TB3 (2026-12-26): 6% to 10% less time per step; a small measured loss (about 0.01 in next-word loss over 9,000
// tokens, 2.2 standard errors), every one of 154 facts still right. so: on for these four profiles only
constexpr bool V126_FAST_BLOCKS_256 = true;
// a card that is not NVIDIA gets the chat memory of its profile (4 bit, exact 16) as an NVIDIA card does. decided by
// test TC6 (2026-12-26, the Vulkan build on an NVIDIA card: it starts and answers at 4, 8 and 16 bit, 4 bit against 16
// bit shows no loss of quality; no AMD or Intel card was run). so: on
constexpr bool V126_VULKAN_4BIT = true;
// the three repairs of reading ahead from the drive, where RAM is short (built in v1.2.4, off since: the test made
// for v1.2.4, with a stand-in for a real drive, was 4 times slower with them on; that was the working set being cut,
// repaired in v1.2.6, see AIDEV_WS_KEEP_MAX). decided by a new test (2026-12-26, Windows, RAM really held on a 64 GB
// PC, an NVMe drive): with 7 to 9 GB available clearly faster with them and half as much read from the drive, even
// at about 10 GB, 3% to 4% slower when the model fits in RAM, a case in which the plan uses no tier. without them
// Windows refuses every read-ahead call. no real small PC and no other kind of drive was run. so: on
constexpr bool V126_SSD_REPAIRS = true;

struct later_defaults {
    bool draft_kv_4bit_cpu    = V126_DRAFT_KV_4BIT_CPU;
    bool draft_kv_4bit_card   = V126_DRAFT_KV_4BIT_CARD;
    bool draft_kv_4bit_hybrid = V126_DRAFT_KV_4BIT_HYBRID;
    bool guess_by_price       = V126_GUESS_BY_PRICE;
    bool fast_blocks_256      = V126_FAST_BLOCKS_256;
    bool vulkan_4bit          = V126_VULKAN_4BIT;
    bool ssd_repairs          = V126_SSD_REPAIRS;
};
// the ones this program runs with. only a unit test writes into them
inline later_defaults & defaults_in_use() {
    static later_defaults d;
    return d;
}
// true: a card of this backend keeps 16 bit chat memory unless the person typed another value
inline bool other_card_keeps_16_bit(const std::string & backend) { return backend == "Vulkan" && !defaults_in_use().vulkan_4bit; }

//
// facts of the PC (filled by the launcher's detection; nothing in the plan guesses a fact)
//

enum class drive_kind { unknown, ssd, hdd, removable };

// the graphics card check is its own answer: "no card" and "could not check" are different facts
enum class probe_state {
    not_run,    // skipped on purpose (a CPU-only start was asked for)
    ok,         // finished; cards holds what was found (possibly nothing usable)
    failed,     // the check ended with an error (cards is empty); card_message says what to do if known
    timed_out,  // the check hung and was stopped (cards is empty)
};

// v1.2.7: the card libraries. card_fact::backend and setup::backend hold one of these names; the engine's own name of
// the device ("MTL0", "GPUOpenCL", "ROCm0" ...) is card_fact::dev_name and goes to "-dev" unchanged
//   "CUDA" | "Vulkan"                                    as before
//   "ROCm" | "SYCL" | "Metal" | "OpenCL" | "OpenVINO"   v1.2.7 (AMD's, Intel's, Apple's, Qualcomm's library, Intel's OpenVINO)
struct card_fact {
    std::string backend;            // one of the names above
    std::string dev_name;           // the engine's "-dev" value, e.g. "CUDA0"
    std::string description;        // e.g. "NVIDIA GeForce RTX 3060"
    uint64_t    mem_total = 0;      // bytes
    uint64_t    mem_free  = 0;      // bytes; 0 = unknown
    std::string vendor;             // "nvidia" | "amd" | "intel" | "" (unknown)
    int         nvidia_series = 0;  // 10, 16, 20, 30, 40, 50; 0 = not NVIDIA, or not recognised
    bool        usable = true;      // false: this build cannot use the card (see why_not), it is only listed
    std::string why_not;            // one plain sentence when usable is false
    // v1.2.7
    bool        shared_memory = false; // the card's memory is the PC's RAM: built-in graphics, a Mac's chip, a Snapdragon.
                                       // mem_total / mem_free are then what the engine says the card may take of the RAM
    std::string chip;               // OpenCL only: "adreno-a8x" | "adreno-x" | "adreno-old" | "other"; "" for every other library
    std::string engine_setting;     // OpenVINO only: the value of GGML_OPENVINO_DEVICE that selects this card ("GPU", "GPU.1")
};

// v1.2.7: true = the kind of card that v1.2.6 planned and that was run with aidevgen: an NVIDIA card through CUDA, or a
// card with its own memory through Vulkan. every other card is an "untested card type": it is listed and can be started
// with one choice, and it is never picked by aidevgen itself until this PC measured it (aidevgen --benchmark)
inline bool card_tested(const card_fact & c) { return (c.backend == "CUDA" || c.backend == "Vulkan") && !c.shared_memory; }

// v1.2.5: one speed this PC measured itself. `aidevgen --benchmark` writes it (launcher-measured.cpp), the next
// plan reads it back. a record from another PC or another version is not loaded at all
struct measured_speed {
    std::string model;                    // model_row::id
    std::string where;                    // "cpu" | "gpu" | "hybrid" (place_word)
    std::string profile;                  // profile_row::name
    int         context   = DEFAULT_CONTEXT; // tokens of one chat
    int         chats     = 1;
    int         chat_bits = 16;
    std::string library;                  // v1.2.7: card_fact::backend of the card that computed; "" = the processor, or a
                                          // record of a tested card type (CUDA, Vulkan with its own memory), as before
    double      tok_s      = 0;           // replies, words per second
    double      read_tok_s = 0;           // reading a text in, tokens per second; 0 = not measured
    // v1.2.5: how the measured setup ran. a setup that would run otherwise (--threads by hand, a card with
    // less free memory now) did not run like this, so it does not show this speed as measured
    int         threads    = 0;           // reply threads; 0 = not recorded
    int         guesses    = -1;          // words guessed ahead; -1 = not recorded
    // where a card computes, its free memory decides these two, so they are part of how the run was
    int         card_cache_mib = 0;       // experts kept on the card; 0 = no cache (the processor, or all on the card)
    int         read_batch     = 0;       // -ub
    // the plan's own estimate of that run, before anything of this PC. a factor of this PC is tok_s / est_tok_s,
    // never divided by a later estimate (today's free memory made that one). 0 = not recorded: the row is not used
    double      est_tok_s      = 0;
    // v1.2.6: ms of one step with this many tokens in the chat (tokens, ms), both from a long chat that the benchmark
    // filled in stages; tokens grow. fewer than two = not measured
    std::vector<std::pair<int, double>> chat_step_ms;
    // v1.2.6: what a guessed word costs on this PC, as the raw numbers of one reply without guessing and one with
    // (the price and the rule are derived from them, never kept). 0 = not measured; guess_kept_step is also 0 where no
    // guess was right, with the other three above 0
    double      no_guess_ms_token = 0;    // ms per token of a reply written without guessing
    double      guess_ms_step     = 0;    // ms per step of a reply written with guessing
    double      guess_tried_step  = 0;    // words guessed ahead per step in that reply
    double      guess_kept_step   = 0;    // of those, words kept per step
};

struct pc_facts {
    uint64_t    ram_total = 0;         // bytes, as the system reports it
    uint64_t    ram_free  = 0;         // bytes; 0 = unknown. shown and used for a warning, not for placement
    int         cores     = 0;         // physical cores; 0 = unknown
    int         logical   = 0;         // logical processors
    int         perf_cores = 0;        // fast cores of a hybrid CPU; 0 = no split
    std::string perf_core_mask;        // their mask for -Cb; "" = none

    drive_kind  model_drive       = drive_kind::unknown; // the drive the models are saved on
    double      drive_read_mib_s  = 0; // short read test; 0 = not measured
    uint64_t    drive_free        = 0; // bytes; 0 = unknown
    bool        downloads_known   = false;       // true when `downloaded` was really checked
    std::vector<std::string> downloaded;         // ids of models whose file is already on the drive
    // id and bytes already in the download folder (whole parts and partly downloaded ones) of a model that is
    // not complete yet: the drive only needs room for the rest
    std::vector<std::pair<std::string, uint64_t>> part_bytes;

    probe_state            card_probe = probe_state::not_run;
    std::string            card_message;         // e.g. "Update the graphics driver ..." ; "" = nothing to say
    std::vector<card_fact> cards;                // every card found, best first. v1.2.7: built-in graphics and the cards of
                                                 // the other libraries are in the list too (card_tested() is false for them)

    bool        windows = true;

    // v1.2.6 (Linux in a container): ram_total and cores are what the container may use. the host's numbers, set only
    // when a limit lowered one of the two; 0 = nothing was lowered
    uint64_t    ram_host   = 0;
    int         cores_host = 0;

    // v1.2.5
    uint64_t    commit_limit = 0;      // bytes the system can promise to all programs (RAM + page file); 0 = unknown
    uint64_t    commit_used  = 0;      // bytes it has promised already; 0 = unknown
    std::vector<measured_speed> measured; // this PC's own speeds; empty = none
};

//
// the two tables
//

// one row per model. a sixth model = one new row in aidev-models.inc; every part of the program reads it.
struct model_row {
    std::string id;           // "mango": chosen with --model mango
    std::string name;         // "Mango"
    std::string hf_repo;      // "aidevgen/Mango-Qwen4-35B-A3B-GGUF"
    std::string hf_file;      // first part of the model inside the repo (passed as --hf-file)
    std::string helper_file;  // file in the same repo that makes guessing better (--mtp-override); "" = built in
    uint64_t    file_bytes = 0;         // download size of all parts, decimal bytes
    // part sizes in MiB, read from the file header by tools_publish/model_sizes.py (never typed by hand)
    int         every_word_mib    = 0;  // used completely for every word
    int         experts_mib       = 0;  // 40 layers x 256 experts
    int         guess_experts_mib = 0;  // the guessing layer's experts
    int         word_table_mib    = 0;  // single rows are read
    int         lookup_table_mib  = 0;  // single rows are read; stays on the SSD with --lazy-mode on
    std::string kind;         // "" | "1-bit" | "ternary" | "uncensored": one word for the screen
    std::string kl_exact;     // quality with exact, as text ("0.099"): KL against the base model, lower = closer
    std::string kl_balanced;  // quality with balanced
    bool        auto_pick = true; // false: started only when asked for by name, never the automatic recommendation
};

// one row per DLD profile, same names and numbers as the engine's table (common/dld-profiles.cpp); a unit
// test compares the two.
struct profile_row {
    std::string name;         // "exact", "exact_fast", "high", "balanced", "fast", "faster", "turbo", "turbo_plus"
    int         experts  = 8; // experts per layer for one word
    bool        cpu_step = false; // the CPU speed-up is on (off only for exact)
    bool        offered  = true;  // false: works when typed, never shown or picked (extra_fast)
    int         warn     = 0;     // 0 none, 1 small quality cost, 2 no passed quality check, 3 known broken
    std::string shown_as;     // one line for the screen and the help
    int         chat_bits = 16;   // v1.2.5: precision of the chat memory with this profile (16 for exact, 4 for the others)
};

const std::vector<model_row> &   models();    // menu order
const std::vector<profile_row> & profiles();  // quality order, exact first
const model_row *   find_model(const std::string & id_or_name);  // case ignored; nullptr = unknown
const profile_row * find_profile(const std::string & name);      // nullptr = unknown

// v1.2.7: can the library of this card compute this model's experts on the card? "" = yes. else one plain sentence that
// says why not ("Ternberry's weight format is computed by NVIDIA and AMD ROCm cards only."); the model then runs on the
// processor. decided from the weight formats of the model file's experts (aidev-model-formats.inc, written from the file
// headers) and the list of formats that each library's own documents name for experts. CUDA and Vulkan: always "",
// as in v1.2.6. a model without a row of formats: "" for CUDA and Vulkan, a sentence for every other library
std::string card_cannot_run(const card_fact & c, const model_row & m);
// the --library value of a card library and back: "rocm" <-> "ROCm", "metal" <-> "Metal" ... ("" = unknown name)
std::string library_option(const std::string & backend);     // "ROCm" -> "rocm"
std::string library_of_option(const std::string & typed);    // "rocm", "ROCm", "ROCM" -> "ROCm"; "" = unknown
const std::vector<std::string> & libraries();                // every name, in the order aidevgen prefers them

// MiB of experts that ONE word needs with this profile: experts_mib * experts / 256
int experts_per_word_mib(const model_row & m, const profile_row & p);

// RAM in GB as people know it: a PC that reports a little less than a size it is sold with reads as that size
// (15.4 GiB = 16). every text a person sees uses this one rounding
int ram_size_gb(uint64_t bytes);

// the quality of a model in one plain word, from its kl_exact: "best" | "very good" | "good" | "lower".
// a new model row gets its word by itself. the numbers are shown only in `aidevgen --help model`
const char * quality_word(const model_row & m);

// chat length (--context). context_text: 8192 -> "8k", 65536 -> "64k", 1048576 -> "1m", 10000 -> "10000".
// parse_context: "64k", "64K", "1m", "65536" -> tokens; false when it is no size or outside
// MIN_CONTEXT..MAX_CONTEXT. about_words: what a person can picture, 8192 -> 6100 (3 words for 4 tokens,
// rounded to two digits).
std::string context_text(int tokens);
bool        parse_context(const std::string & text, int & tokens);
int         about_words(int tokens);
// MiB that ONE chat of this length takes where the model computes (the card for gpu and hybrid, RAM for cpu).
// 220 MiB per 8192 tokens, measured once on the RTX 3060 and taken as growing in a straight line
int         context_mib(int tokens);
// that memory for `chats` chats as people read it: "1.9 GB". tenths rounded half up, the same on every system
std::string context_gb_text(int tokens, int chats = 1);
// v1.2.5: MiB that ONE chat of this length takes at this precision, on the card (on_card) or in RAM. measured per
// 8192 tokens with the engine's smaller index: card 205 / 140 / 100 MiB, RAM 200 / 119 / 76 MiB for 16 / 8 / 4 bit.
// context_mib() stays what v1.2.4 counted (16 bit, 242 MiB) for the callers that still mean that
int         chat_memory_mib(int tokens, int chat_bits, bool on_card);
// v1.2.5: chat_memory_mib for `chats` chats as people read it, rounded like context_gb_text: "1.6 GB"
std::string chat_gb_text(int tokens, int chats, int chat_bits, bool on_card);
// v1.2.5: the precision a setup is counted with: the user's value when it is valid, else the profile row's
int         chat_bits_of(const profile_row & p, int user_chat_bits);

// share of all expert USES that is served when the most used `fraction` (0..1) of the experts is in a
// faster place. a few experts do most of the work: measured on Durian, 75% of the experts cover 98% of the
// uses. estimate: 1 - (1 - fraction)^2.82. both lanes use this one curve, so their numbers agree.
double usage_share(double fraction);

//
// what the user fixed
//

enum class place { any, cpu, gpu, hybrid };
// cpu     SSD -> RAM          the CPU computes
// hybrid  SSD -> RAM -> card  the card computes, a cache of experts on the card, the rest in RAM
// gpu     SSD -> card         everything the words need is on the card(s)
const char * place_name(place w);    // "CPU" | "GPU" | "hybrid" | "" for any
const char * place_option(place w);  // "--where cpu" | "--where gpu" | "--where hybrid" | ""
const char * place_word(place w);    // "cpu" | "gpu" | "hybrid" | "": the value typed after --where
// "--model mango": every command text that aidevgen prints uses this spelling
std::string  model_option(const std::string & id);

struct user_choice {
    std::string model;               // model id; "" = aidevgen picks
    place       where = place::any;  // any = aidevgen picks
    std::string profile;             // profile name; "" = aidevgen picks
    int         chats   = 0;         // chats at the same time; 0 = 1
    int         threads = 0;         // reply threads by hand; 0 = aidevgen picks. a hand value always wins
    int         context = 0;         // tokens of one chat (--context); 0 = DEFAULT_CONTEXT. what the user fixed
                                     // stays fixed: the plan makes room for it and says what it costs
    int         chat_bits = 0;       // v1.2.5: --chat-bits 4, 8 or 16; 0 = the profile's own
    bool        context_auto = false; // v1.2.5: --context auto: every setup gets its own longest chat
                                      // (setup::longest_chat); `context` is not looked at then
    bool        chats_auto = false;   // v1.2.6: --chats auto: one or two places, the plan decides (setup::places);
                                      // `chats` is not looked at then
    std::string chat_store;           // v1.2.6: --chat-store: a folder, "off", or "" = the folder `chats` beside the
                                      // model file
    long long   chat_store_size_mb = 0; // v1.2.6: --chat-store-size in MiB; 0 = by the free space of the store's drive
    std::string library;              // v1.2.7: --library NAME as card_fact::backend ("ROCm", "Metal" ...): only the cards of
                                      // this library are planned; "" = aidevgen picks
};

//
// one setup = one way to run one model on this PC
//

// what it says when a choice is big for the PC. memory never gives cannot_run.
enum class answer {
    full_speed,  // everything a word needs is on the card or in RAM
    slower,      // some experts are read from the SSD while replying
    very_slow,   // not even the every-word part and the work space fit in card + RAM: allowed, never recommended
    cannot_run,  // no room on the drive for the file (and it is not downloaded yet): the only refusal
};

struct setup {
    // identity: the user's three choices, all filled in
    std::string model;                // model_row::id
    place       where = place::cpu;   // never any. when --where gpu was asked and the model does not fit on the
                                      // card(s) completely, this is hybrid and `changed_where` says so
    std::string profile;              // profile_row::name
    int         chats = 1;
    int         context = DEFAULT_CONTEXT; // tokens of ONE chat: -c context x chats -np chats
    bool        changed_where = false; // the place differs from what the user fixed; `reason` explains

    // placement (aidev-plan-place.cpp). each field is one engine setting; launcher-options.cpp turns them
    // into llama-server's options (see setup_args there), nothing else may add engine options.
    std::string backend = "CPU";      // "CPU", or the card_fact::backend of the cards in `devices`
    std::vector<std::string> devices; // "-dev" values, the main card first; empty = "-dev none"
    bool        every_word_on_card  = false; // -ngl 99 (else -ngl 0), -fa on, -ub 1024
    bool        guess_experts_on_card = false; // -ot blk\.40\.ffn_.*_exps=<main card> (CUDA only)
    int         card_cache_mib      = 0;     // > 0: -cmoe --moe-cache-mib N (the cache of experts on the card)
    double      cpu_share           = 0;     // --moe-cache-cpu-share: share of the experts the CPU computes
    bool        experts_on_card     = false; // gpu level: all experts live on the card, no cache needed
    bool        model_mapped        = false; // -lm mmap (RAM cannot hold what this level needs); else -lm none
    bool        ram_tier            = false; // AIDEV_RAM_TIER=auto + AIDEV_EXPERT_PREFETCH=1 (with model_mapped)
    bool        lazy_lookup         = false; // --lazy-mode on: lookup table rows are read from the SSD
    int         prompt_cache_mib    = 0;     // --cache-ram

    // where an expert comes from when a word needs it; the three add up to 1 (estimates, by usage_share)
    double      from_card = 0;
    double      from_ram  = 1;
    double      from_ssd  = 0;
    double      experts_in_memory = 1;       // share of the experts (by size) on the card or in RAM
    uint64_t    ram_for_full_speed  = 0;     // bytes of RAM this model needs at this place for no SSD reads
    uint64_t    card_for_full_speed = 0;     // bytes of card memory, same meaning; 0 for cpu

    // rules (aidev-plan-rules.cpp)
    int         guesses       = 0;    // words guessed ahead in a step; 0 = guessing off (--spec-draft-n-max)
    std::string spec_type;            // "draft-mtp" | "draft-mtp,ngram-mod"; "" when guesses is 0
    bool        use_helper    = false; // pass the row's helper file with --mtp-override (when it is there)
    int         threads       = 4;    // -t
    int         threads_batch = 0;    // -tb; 0 = not passed
    std::string cpu_mask_batch;       // -Cb; "" = not passed
    bool        poll0         = false; // --poll 0: idle threads sleep while the card computes

    // v1.2.5: long chats with little memory. aidev-plan-place.cpp fills the first block, aidev-plan-rules.cpp the
    // second. launcher-options.cpp turns them into engine options, launcher-ui.cpp / launcher-json.h show them
    int         chat_bits = 16;          // precision of the chat memory this setup was counted with (-ctk / -ctv)
    bool        chat_bits_typed = false; // the user fixed it (--chat-bits)
    int         read_batch = 1024;       // -ub where a card computes: 1024, or 512 / 256 when the card is short
    int         guess_cap = -1;          // the most guesses the card has room for: -1 = no limit from memory, 0 = none
    bool        grow_chat_memory = true; // false: AIDEV_KV_LAZY=0 is passed, because the chat may not fit the RAM
                                         // (the start then fails at once, as in v1.2.4, not in the middle of a chat)
    int         saved_states = 0;        // --ctx-checkpoints: 0 = not passed (the engine keeps up to 32). also set without
                                         // model_mapped, when a long chat has no RAM for all of them
    bool        low_page_file = false;   // Windows: what this start asks the system to promise is above what is left of
                                         // it (commit_limit - commit_used). a warning, never a refusal
    bool        fits_at_4_bit = false;   // this chat length does not fit here at chat_bits, but would at 4 bit
    int         longest_chat = 0;        // tokens: the longest of 8k, 16k ... 1m that keeps this setup's place and
                                         // answer, checked for the END of a reply; 0 = not counted
    std::vector<std::string> gave_up;    // what a short card gave up, in the order it happened. codes, turned into
                                         // sentences by launcher-ui.cpp: "smaller_cache", "one_guess", "no_guesses",
                                         // "batch_512", "batch_256", "smallest_cache", "less_on_card"

    double      draft_p_min = 0;         // --spec-draft-p-min: 0.75 where the CPU alone computes, except for exact
    double      est_tok_s_full_chat = 0; // expected words per second when the chat is full; 0 = no estimate
    double      est_read_tok_s = 0;      // expected tokens per second while a text is read in; 0 = no estimate
    std::string speed_source = "estimate"; // "estimate" | "measured" (this PC ran exactly this setup) |
                                         // "corrected" (the estimate times this PC's own factor)
    double      est_tok_s_plan = 0;      // v1.2.5: est_tok_s before this PC's speeds went in (apply_measured
                                         // sets it). what a new measurement is compared with

    // v1.2.6: a chat can go on past its memory, and a finished chat goes to the drive. aidev-plan-place.cpp /
    // aidev-plan-rules.cpp fill chat_memory, chat_length and places; the launcher fills the store fields once it
    // knows where the model file lies. launcher-options.cpp turns them into engine options and switches
    int         chat_memory = 0;         // M: tokens of one chat that are kept word for word (the engine's -c is M x
                                         // places); 0 = the whole chat length, as in v1.2.5
    int         chat_length = 0;         // N: how long one chat may get (AIDEV_CHAT_LENGTH). 0 or equal to
                                         // chat_memory: nothing is ever forgotten. always 0 for exact
    int         places = 0;              // --chats auto: the places the engine gets (-np), 1 or 2; 0 = what --chats says
    std::string chat_store_dir;          // full path of the folder for finished chats (AIDEV_CHAT_STORE_DIR); "" = no store
    long long   chat_store_limit_mb = 0; // its limit (AIDEV_CHAT_STORE_MAX_MB)
    bool        chat_store_small = false; // the limit is below one chat of this setup's length: said at the start
    bool        give_back = true;        // false: AIDEV_KV_GIVE_BACK=0 is passed

    // the result
    answer      ans = answer::full_speed;
    double      est_tok_s = 0;        // expected words per second, all chats together; 0 = no estimate.
                                      // always shown as an estimate: it is not measured on this PC
    bool        chat_over_ram = false; // the chats alone take more than the PC's RAM: the start may fail (the
                                       // chat is never read from the drive). `reason` says so too. where a card
                                       // computes: the saved states of a long chat, and it may stop as the chat grows.
                                       // beside a card that holds every expert the engine's work space counts too: such a
                                       // setup is as fast as with a short chat, so this is all that says it
    double      chat_ram_missing = 0;  // with chat_over_ram: the share of the full chats' RAM that is not there, 0 to 1
    bool        tested_kind = false;  // true: this kind of setup was run on our test PC; false: arithmetic only
                                      // (chat lengths up to 64k, on the card up to 128k, were run)
    std::string in_memory;            // "everything" | "81% of experts": for the --dothemath column
    std::string reason;               // plain sentences: why it is fast or slow here, with the numbers. for a chat
                                      // length other than DEFAULT_CONTEXT one of them says what it takes
    std::string next;                 // what to type for a faster choice ("" = nothing better), e.g.
                                      // "aidevgen --model kiwi", with "--context 64k" when that was asked for
    int64_t     to_download = -1;     // bytes of the model file a start downloads first (download_left); -1 = not known

    // v1.2.7: the other card libraries and shared memory
    bool        untested_card = false; // a card computes and its type never ran with aidevgen (card_tested() is false):
                                       // shown as "untested card type", never recommended by itself, no speed estimate
                                       // (est_tok_s 0) until this PC measured this setup
    bool        shared_card   = false; // the card's memory is the RAM: everything is on the card (where is gpu), never a split
    bool        no_host       = false; // --no-host: on shared memory the processor's part must not take the card's memory
    std::vector<std::pair<std::string, std::string>> engine_env; // settings the engine is started with, name and value
                                       // (OpenVINO: GGML_OPENVINO_DEVICE); the launcher sets them for the start and the
                                       // card check, and removes them again
};

// v1.2.6: tokens of one chat that the engine keeps in memory (its -c is this x chats): all of it, or M when it forgets
inline int tokens_kept(const setup & s) { return s.chat_memory > 0 ? s.chat_memory : s.context; }

struct plan_result {
    std::vector<setup> setups;   // every setup worth showing under the user's fixed choices, best first
    int recommended = -1;        // index into setups; -1 only when setups is empty
};

//
// aidev-plan-place.cpp: where the parts go
//

// the places this PC can offer: cpu always; hybrid and gpu when at least one usable card was found
std::vector<place> possible_places(const pc_facts & pc);

// RAM and card memory for "no SSD reads" at one place (the lookup table stays on the SSD when lazy_lookup).
// context = tokens of one chat (0 = DEFAULT_CONTEXT); every chat takes that much where the model computes
struct level_need {
    uint64_t ram  = 0;   // bytes of RAM, the system's own share included
    uint64_t card = 0;   // bytes of card memory, the screen's share included; 0 for cpu
};
// v1.2.5: chat_bits = precision of the chat memory, 0 = the profile row's
level_need full_speed_need(const pc_facts & pc, const model_row & m, const profile_row & p, place where,
                           int chats, bool lazy_lookup, int context = DEFAULT_CONTEXT, int chat_bits = 0);

// bytes of this model's file that are not in the download folder yet: 0 = downloaded, -1 = not known (the
// folder was not checked)
int64_t download_left(const pc_facts & pc, const model_row & m);

// places the parts of one model at one place on this PC, by the ladder: 1. the every-word part (card if
// there is one, else RAM), 2. the guessing layer's experts next to it, 3. the most used experts (card
// cache, then RAM), 4. everything else stays on the SSD. fills identity, placement, the from_* shares,
// *_for_full_speed, ans, in_memory, reason and next. `where` is cpu, gpu or hybrid, never any.
// the chat length is never changed: a longer chat leaves less room for the cache of experts, or takes the next
// lower place. never refuses for memory. leaves the rules fields at their defaults.
// v1.2.5: chat_bits = what the user typed with --chat-bits, 0 = the profile row's. when the card is the limit
// the ladder gives things up in a fixed order and writes them into setup::gave_up; it never lowers the precision
setup place_parts(const pc_facts & pc, const model_row & m, const profile_row & p, place where, int chats,
                  int context = DEFAULT_CONTEXT, int chat_bits = 0);

// v1.2.5: the longest chat (tokens: 8k, 16k ... 1m) that keeps the place and the answer of `placed` on this PC,
// with its chats and its precision, the card checked for the END of a reply. 0 = not even 8k
int longest_chat(const pc_facts & pc, const model_row & m, const profile_row & p, const setup & placed);

// v1.2.6: M for a chat of `length` tokens. `usual` = the setup with a chat of the usual length. `length` when a chat this long
// keeps the place and the answer of `usual`, else the longest step of 8k, 16k ... that does (longest_chat); 0 = not even 8k
int chat_memory_for(const pc_facts & pc, const model_row & m, const profile_row & p, const setup & usual, int length);

// v1.2.6: place_parts for a chat that may get `length` tokens long with a memory of `memory` tokens (M < N): every size is
// counted with `memory`. context and chat_length are `length`, chat_memory is `memory`. the caller has checked that
// `memory` fits (chat_memory_for) and that the profile may forget
setup place_forgetting(const pc_facts & pc, const model_row & m, const profile_row & p, place where, int chats, int memory, int length,
                       int chat_bits = 0);

// v1.2.6, --chats auto: `two` is the setup `one` with a second place, both with their rules applied. true = the second
// place costs the first one nothing, so it is taken: (a) the same place, parts on the card and cache, (b) nothing more
// given up, (c) the same answer, (d) no warning about memory in either, (e) as many guesses for one chat, (f) full speed
// with both: no experts are read from the drive
bool second_place_fits(const setup & one, const setup & two);

// after `failed` did not start: the next lower steps of the ladder, at most 3, the last one always on the
// CPU (identity unchanged except `where`, the chat length too; rules fields left at their defaults, the caller
// applies them)
std::vector<setup> step_down(const pc_facts & pc, const model_row & m, const profile_row & p, const setup & failed);

//
// aidev-plan-rules.cpp: the rules that only change speed
//

// fills guesses, spec_type, use_helper, threads, threads_batch, cpu_mask_batch, poll0 of a placed setup.
// words in a step = chats x (1 + guesses); three limits, the smallest wins: at most MAX_WORDS_PER_STEP; the
// words of a step must fit the card cache; a guess must be worth its price when experts come from the SSD.
// hand_threads > 0 wins over the thread rule.
void apply_rules(setup & s, const pc_facts & pc, const model_row & m, const profile_row & p, int hand_threads);

// the profile aidevgen picks when the user fixed none: "exact" where an NVIDIA card computes, "balanced"
// where the CPU computes (also AMD and Intel cards through Vulkan). make_plan has the last word for a long chat
std::string recommended_profile(const setup & placed);

// expected words per second of a finished setup (placement + rules), all chats together; 0 = no estimate
double estimate_tok_s(const setup & s, const pc_facts & pc, const model_row & m, const profile_row & p);
// v1.2.5: the same when the chat is full (every word looks at all of it), and the speed of reading a text in
double estimate_tok_s_full_chat(const setup & s, const pc_facts & pc, const model_row & m, const profile_row & p);
double estimate_read_tok_s(const setup & s, const pc_facts & pc, const model_row & m, const profile_row & p);

// the one plan. for every model x place the user left open (possible_places), one setup with the
// recommended profile (or the fixed one); placed, ruled, estimated, ordered best first; recommended set.
// an unknown model or profile name in `fixed` gives an empty result (the caller checks names first).
// with no profile typed and a chat longer than the usual one, it is the plan of a typed "balanced" when that one starts
// better: a better answer, or at the same answer a card and not the processor, or no warning that the chat may stop (a small
// shortage of RAM for a full chat is no reason: SMALL_CHAT_SHORTAGE)
plan_result make_plan(const pc_facts & pc, const user_choice & fixed);
// v1.2.6: the same with the switch of forgetting given by hand (V126_FORGET in aidev-plan-rules.cpp decides above).
// false = no chat forgets anything, and a long chat is no reason to change the profile (as in v1.2.5)
plan_result make_plan(const pc_facts & pc, const user_choice & fixed, bool may_forget);

// v1.2.5 (aidev-plan-measured.cpp): this PC's own speeds (pc_facts::measured) into a finished plan. a setup that
// was measured shows its measured speed (speed_source "measured"); the others are multiplied by this PC's own
// factor of their kind (card computes / processor alone), held between 0.25 and 4 (speed_source "corrected"), and
// stay "estimate" when nothing of that kind was measured. make_plan calls it before it orders the list
void apply_measured(plan_result & r, const pc_facts & pc);

} // namespace aidev_plan
