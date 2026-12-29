// plan sweep for the hardware coverage campaign: make_plan() on made-up PC facts, one CSV line per plan.
// no model is loaded and nothing is started. with a file name it is not a pass/fail test by itself: a checker script reads the
// CSV. v1.2.7: without arguments it is one: cards of the types that v1.2.6 did not plan never change its plans.
//
// standalone build like test-aidev-plan-place.cpp, from the repository root: this file together with
// common/aidev-plan-{tables,place,rules,measured}.cpp and tools/aidevgen-launcher/launcher-*.cpp (all but
// launcher-main.cpp), with -I tools/aidevgen-launcher -I common -I tests
//
//   test-aidev-plan-sweep <out.csv> [--jobs N]   the full product of the lists below (N threads, default 4,
//                                                the lines keep the same order with any N)
//   test-aidev-plan-sweep --typical <out.md>     a short table of typical PCs
//   test-aidev-plan-sweep                        v1.2.7: the check of the untested cards (writes nothing), exit 1 = it failed
//
// exit 0 = written, and the RAM formulas copied here agreed with the plan in every line

#include "aidev-plan.h"
#include "launcher-detect.h"
#include "launcher-options.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

using namespace aidev_plan;

//
// the same numbers as the constants at the top of aidev-plan-place.cpp: change them together. they are only used for
// the two columns planned_ram_mib and planned_card_mib, and every line checks them against ram_for_full_speed
//
static const int64_t SCREEN_MIB       = 922;
static const int64_t WINDOWS_MIB      = 4096;
static const int64_t LINUX_MIB        = 3072;
static const int64_t CPU_WORK_MIB     = 1792;
static const int64_t HYBRID_WORK_MIB  = 2000;
static const int64_t CHAT_WORK_MIB    = 300;
static const int64_t TIER_RESERVE_MIB = 4096;
static const int64_t TIER_MIN_MIB     = 256;
static const int     ENGINE_STATES    = 32;
static const int64_t STATE_MIB        = 70;
static const int64_t LONG_CHAT_1000   = 15;

struct planned {
    int64_t ram        = 0; // MiB that the plan's own numbers put into RAM, the system's share included
    int64_t card       = 0; // MiB on the card(s): every-word part, work space, chat memory, cache or all experts
    bool    formula_ok = true;
};

static planned planned_memory(const pc_facts & pc, const setup & s) {
    planned             r;
    const model_row &   m     = *find_model(s.model);
    const profile_row & p     = *find_profile(s.profile);
    const int           chats = s.chats;
    const int           kept  = tokens_kept(s);
    const int64_t       share = pc.windows ? WINDOWS_MIB : LINUX_MIB;
    const int64_t       total = (int64_t) (pc.ram_total / MiB);

    const auto states_ram = [&](int states) -> int64_t {
        if (s.where == place::cpu || kept <= DEFAULT_CONTEXT) {
            return 0;
        }
        return chats * ((int64_t) states * STATE_MIB + (int64_t) kept * LONG_CHAT_1000 / 1000);
    };
    int64_t base;
    if (s.where == place::cpu) {
        base = m.every_word_mib + m.guess_experts_mib + m.word_table_mib + CPU_WORK_MIB + (chats - 1) * CHAT_WORK_MIB +
               (int64_t) chats * (chat_memory_mib(kept, s.chat_bits, false) - context_mib(DEFAULT_CONTEXT));
    } else {
        base = m.word_table_mib + HYBRID_WORK_MIB + (s.where == place::hybrid && !s.guess_experts_on_card ? m.guess_experts_mib : 0);
    }
    const int64_t experts = s.where == place::gpu ? 0 : m.experts_mib;
    const int64_t lookup  = s.lazy_lookup ? 0 : m.lookup_table_mib;
    const int     few     = p.name == "exact" ? 1 : 2;

    r.formula_ok = share + base + experts + lookup + states_ram(few) == (int64_t) (s.ram_for_full_speed / MiB);

    const int states = s.saved_states > 0 ? s.saved_states : ENGINE_STATES;
    if (!s.model_mapped) {
        r.ram = share + base + experts + lookup + states_ram(states) + s.prompt_cache_mib;
    } else {
        // the file is mapped: experts and lookup rows can stay on the drive. with the RAM tier the engine keeps experts
        // up to what is left after the reserve, at least TIER_MIN_MIB
        int64_t in_ram = 0;
        if (s.ram_tier) {
            const int64_t keep = std::max<int64_t>({ TIER_RESERVE_MIB, total / 5, share });
            const int64_t room = std::max<int64_t>(TIER_MIN_MIB, total - keep - base - states_ram(s.saved_states));
            in_ram             = std::min<int64_t>(m.experts_mib, room);
        }
        r.ram = share + base + in_ram + states_ram(states) + s.prompt_cache_mib;
    }

    if (s.where == place::gpu) {
        r.card = (int64_t) (s.card_for_full_speed / MiB) - SCREEN_MIB;
    } else if (s.where == place::hybrid) {
        r.card = (int64_t) (s.card_for_full_speed / MiB) - SCREEN_MIB + s.card_cache_mib;
        // without a cache the guessing layer's experts stay in RAM, although the need still counts them
        if (s.card_cache_mib == 0 && s.backend == "CUDA" && !s.guess_experts_on_card) {
            r.card -= m.guess_experts_mib;
        }
    }
    return r;
}

//
// made-up PCs
//

struct card_spec {
    std::string backend; // "CUDA" | "Vulkan"
    int         mib;     // total
    std::string name;    // "" = a made-up card
    int         series;  // NVIDIA series; -1 = from the name
};

static card_fact make_card(const card_spec & c, int index) {
    card_fact f;
    f.backend       = c.backend;
    f.dev_name      = c.backend + std::to_string(index);
    f.description   = c.name;
    f.vendor        = c.backend == "CUDA" ? "nvidia" : "amd";
    f.nvidia_series = c.series >= 0 ? c.series : nvidia_series_from_name(c.name);
    f.mem_total     = (uint64_t) c.mib * MiB;
    f.mem_free      = (uint64_t) std::max(1, c.mib - (int) SCREEN_MIB) * MiB; // a desktop holds some of the card
    return f;
}

static pc_facts make_pc(int ram_gb, int cores, int logical, const std::vector<card_spec> & cards, drive_kind drive) {
    pc_facts pc;
    pc.ram_total   = (uint64_t) ((int64_t) ram_gb * 1024 - 100) * MiB; // a PC reports a little less than its size
    pc.cores       = cores;
    pc.logical     = logical;
    pc.model_drive = drive;
    pc.card_probe  = probe_state::ok;
    int cuda = 0, vulkan = 0;
    for (const auto & c : cards) {
        pc.cards.push_back(make_card(c, c.backend == "CUDA" ? cuda++ : vulkan++));
    }
    return pc;
}

// MiB of the planned cards that the plan may use: free memory, else total less the screen's share
static void card_memory(const pc_facts & pc, const setup & s, int64_t & total, int64_t & room) {
    total = room = 0;
    for (const auto & name : s.devices) {
        for (const auto & c : pc.cards) {
            if (c.dev_name == name && c.backend == s.backend) {
                total += (int64_t) (c.mem_total / MiB);
                room += c.mem_free > 0 ? (int64_t) (std::min(c.mem_free, c.mem_total) / MiB) :
                                         std::max<int64_t>(0, (int64_t) (c.mem_total / MiB) - SCREEN_MIB);
                break;
            }
        }
    }
}

static const char * answer_word(answer a) {
    return a == answer::full_speed ? "full_speed" : a == answer::slower ? "slower" : a == answer::very_slow ? "very_slow" : "cannot_run";
}

struct engine_numbers {
    int t = 0, tb = 0, moe_mib = 0, c = 0, np = 0;
};

// what the launcher would really hand the engine for this setup
static engine_numbers engine_of(const setup & s) {
    const std::vector<std::string> args = setup_args(s, *find_model(s.model), 8080, "bin", "");
    engine_numbers e;
    for (size_t i = 0; i + 1 < args.size(); ++i) {
        const std::string & k = args[i];
        const int           v = std::atoi(args[i + 1].c_str());
        if (k == "-t") {
            e.t = v;
        } else if (k == "-tb") {
            e.tb = v;
        } else if (k == "--moe-cache-mib") {
            e.moe_mib = v;
        } else if (k == "-c") {
            e.c = v;
        } else if (k == "-np") {
            e.np = v;
        }
    }
    return e;
}

static std::string joined(const std::vector<std::string> & v) {
    std::string r;
    for (const auto & x : v) {
        r += (r.empty() ? "" : " ") + x;
    }
    return r;
}

static const char * CSV_HEADER =
    "ram_gb,cores,logical,cards,drive,model_in,where_in,context_in,"
    "empty,model,where,profile,changed_where,backend,devices,"
    "threads,threads_batch,engine_t,engine_tb,card_cache_mib,engine_moe_cache_mib,engine_c,engine_np,"
    "ram_total_mib,planned_ram_mib,ram_full_speed_mib,card_total_mib,card_room_mib,planned_card_mib,card_full_speed_mib,"
    "chat_length,chat_kept,chat_bits,longest_chat,answer,speed,speed_full_chat,read_speed,"
    "in_memory,experts_in_memory,from_ssd,model_mapped,ram_tier,lazy_lookup,saved_states,prompt_cache_mib,"
    "guesses,read_batch,cpu_share,gave_up,may_not_start,low_page_file,tested_kind,setups,best_answer_in_list,next\n";

static std::atomic<long> g_plans{ 0 };
static std::atomic<long> g_formula_wrong{ 0 };

static void csv_line(std::string & out, const std::string & inputs, const pc_facts & pc, const user_choice & fixed) {
    ++g_plans;
    const plan_result r = make_plan(pc, fixed);
    out += inputs;
    if (r.setups.empty() || r.recommended < 0 || r.recommended >= (int) r.setups.size()) {
        out += ",1,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,\n";
        return;
    }
    const setup &        s = r.setups[(size_t) r.recommended];
    const planned        p = planned_memory(pc, s);
    const engine_numbers e = engine_of(s);
    if (!p.formula_ok) {
        ++g_formula_wrong;
    }
    int64_t card_total = 0, card_room = 0;
    card_memory(pc, s, card_total, card_room);
    answer best = answer::cannot_run; // of the setups that may be picked without asking
    for (const auto & o : r.setups) {
        if (find_model(o.model)->auto_pick || !fixed.model.empty()) {
            best = std::min(best, o.ans);
        }
    }
    char buf[1024];
    snprintf(buf, sizeof(buf), ",0,%s,%s,%s,%d,%s,%s,%d,%d,%d,%d,%d,%d,%d,%d,", s.model.c_str(), place_word(s.where),
             s.profile.c_str(), s.changed_where ? 1 : 0, s.backend.c_str(), joined(s.devices).c_str(), s.threads, s.threads_batch,
             e.t, e.tb, s.card_cache_mib, e.moe_mib, e.c, e.np);
    out += buf;
    snprintf(buf, sizeof(buf), "%lld,%lld,%lld,%lld,%lld,%lld,%lld,%d,%d,%d,%d,%s,%.2f,%.2f,%.1f,",
             (long long) (pc.ram_total / MiB), (long long) p.ram, (long long) (s.ram_for_full_speed / MiB), (long long) card_total,
             (long long) card_room, (long long) p.card, (long long) (s.card_for_full_speed / MiB), s.context, tokens_kept(s),
             s.chat_bits, s.longest_chat, answer_word(s.ans), s.est_tok_s, s.est_tok_s_full_chat, s.est_read_tok_s);
    out += buf;
    snprintf(buf, sizeof(buf), "%s,%.3f,%.4f,%d,%d,%d,%d,%d,%d,%d,%.2f,%s,%d,%d,%d,%d,%s,%s\n", s.in_memory.c_str(),
             s.experts_in_memory, s.from_ssd, s.model_mapped ? 1 : 0, s.ram_tier ? 1 : 0, s.lazy_lookup ? 1 : 0, s.saved_states,
             s.prompt_cache_mib, s.guesses, s.read_batch, s.cpu_share, joined(s.gave_up).c_str(), s.chat_over_ram ? 1 : 0,
             s.low_page_file ? 1 : 0, s.tested_kind ? 1 : 0, (int) r.setups.size(), answer_word(best), s.next.c_str());
    out += buf;
}

//
// the lists of the plan (PLAN_HW_V126.md, task 3)
//

static const int RAMS[]     = { 4, 8, 12, 16, 24, 32, 48, 64, 128, 256 };
static const int CORES[]    = { 2, 4, 6, 8, 12, 16, 24, 32, 64 };
static const int CUDA_GB[]  = { 2, 3, 4, 6, 8, 10, 11, 12, 16, 20, 24, 32, 48, 80 };
static const int VK_GB[]    = { 6, 8, 12, 16, 24 };
static const int CONTEXTS[] = { 8192, 32768, 131072, 1048576 };

struct card_set {
    std::string            name;
    std::vector<card_spec> cards;
};

static std::vector<card_set> card_sets() {
    std::vector<card_set> v = { { "none", {} } };
    // every made-up NVIDIA card is of the 30 series, so that only the memory changes between two of them
    for (int gb : CUDA_GB) {
        v.push_back({ "cuda" + std::to_string(gb), { { "CUDA", gb * 1024, "", 30 } } });
    }
    for (int gb : VK_GB) {
        v.push_back({ "vk" + std::to_string(gb), { { "Vulkan", gb * 1024, "", 0 } } });
    }
    v.push_back({ "cuda12+cuda12", { { "CUDA", 12 * 1024, "", 30 }, { "CUDA", 12 * 1024, "", 30 } } });
    v.push_back({ "cuda8+vk16", { { "CUDA", 8 * 1024, "", 30 }, { "Vulkan", 16 * 1024, "", 0 } } });
    return v;
}

static std::string one_chunk(int ram, int cores) {
    static const std::vector<card_set> sets = card_sets();
    const std::pair<const char *, drive_kind> drives[] = { { "ssd", drive_kind::ssd }, { "hdd", drive_kind::hdd },
                                                           { "unknown", drive_kind::unknown } };
    const std::pair<const char *, place> places[] = { { "auto", place::any }, { "cpu", place::cpu }, { "gpu", place::gpu },
                                                      { "hybrid", place::hybrid } };
    std::vector<std::string> model_ids = { "" };
    for (const auto & m : models()) {
        model_ids.push_back(m.id);
    }
    std::string out;
    out.reserve(4u << 20);
    for (const auto & set : sets) {
        for (const auto & d : drives) {
            const pc_facts pc = make_pc(ram, cores, 2 * cores, set.cards, d.second);
            for (const auto & model : model_ids) {
                for (const auto & w : places) {
                    for (int context : CONTEXTS) {
                        user_choice fixed;
                        fixed.model   = model;
                        fixed.where   = w.second;
                        fixed.context = context;
                        const std::string inputs = std::to_string(ram) + "," + std::to_string(cores) + "," + std::to_string(2 * cores) +
                                                   "," + set.name + "," + d.first + "," + (model.empty() ? "auto" : model) + "," +
                                                   w.first + "," + std::to_string(context);
                        csv_line(out, inputs, pc, fixed);
                    }
                }
            }
        }
    }
    return out;
}

static int sweep(const char * path, int jobs) {
    std::vector<std::pair<int, int>> chunks;
    for (int ram : RAMS) {
        for (int cores : CORES) {
            chunks.push_back({ ram, cores });
        }
    }
    models(); // the two tables are built before the threads start
    profiles();
    std::vector<std::string>  results(chunks.size());
    std::atomic<size_t>       next{ 0 };
    std::vector<std::thread>  pool;
    for (int j = 0; j < jobs; ++j) {
        pool.emplace_back([&] {
            for (size_t i = next++; i < chunks.size(); i = next++) {
                results[i] = one_chunk(chunks[i].first, chunks[i].second);
            }
        });
    }
    for (auto & t : pool) {
        t.join();
    }
    FILE * f = fopen(path, "wb");
    if (f == nullptr) {
        fprintf(stderr, "cannot write %s\n", path);
        return 1;
    }
    fputs(CSV_HEADER, f);
    for (const auto & r : results) {
        fwrite(r.data(), 1, r.size(), f);
    }
    fclose(f);
    printf("test-aidev-plan-sweep: %ld plans, %ld lines where the copied RAM formula differs from the plan\n", g_plans.load(),
           g_formula_wrong.load());
    return g_formula_wrong.load() == 0 ? 0 : 1;
}

//
// typical PCs, nothing fixed
//

struct typical_pc {
    const char *           text;
    int                    ram, cores, logical, perf_cores;
    std::vector<card_spec> cards;
    drive_kind             drive;
};

static std::string gb_of(int64_t mib) {
    if (mib <= 0) {
        return "-";
    }
    char buf[32];
    snprintf(buf, sizeof(buf), "%lld MiB", (long long) mib);
    return buf;
}

static int typical(const char * path) {
    const auto nv  = [](const char * name, int mib) { return card_spec{ "CUDA", mib, name, -1 }; };
    const auto amd = [](const char * name, int mib) { return card_spec{ "Vulkan", mib, name, 0 }; };
    const drive_kind ssd = drive_kind::ssd, hdd = drive_kind::hdd;
    const std::vector<typical_pc> pcs = {
        { "4 GB, 2 cores, no card", 4, 2, 4, 0, {}, ssd },
        { "8 GB, 2 cores without hyper-threading, no card", 8, 2, 2, 0, {}, ssd },
        { "8 GB, 4 cores, no card", 8, 4, 8, 0, {}, ssd },
        { "8 GB, 4 cores, GTX 1650 4 GB", 8, 4, 8, 0, { nv("NVIDIA GeForce GTX 1650", 4096) }, ssd },
        { "12 GB, 6 cores, no card", 12, 6, 12, 0, {}, ssd },
        { "16 GB, 4 cores, no card", 16, 4, 8, 0, {}, ssd },
        { "16 GB, 4 cores, GTX 1650 4 GB", 16, 4, 8, 0, { nv("NVIDIA GeForce GTX 1650", 4096) }, ssd },
        { "16 GB, 6 cores, GTX 1060 6 GB", 16, 6, 12, 0, { nv("NVIDIA GeForce GTX 1060 6GB", 6144) }, ssd },
        { "16 GB, 8 cores, no card", 16, 8, 16, 0, {}, ssd },
        { "16 GB, 8 cores, RTX 4060 8 GB", 16, 8, 16, 0, { nv("NVIDIA GeForce RTX 4060", 8188) }, ssd },
        { "16 GB, 8 cores, no card, hard disk", 16, 8, 16, 0, {}, hdd },
        { "16 GB, 8 cores, RTX 4060 8 GB, hard disk", 16, 8, 16, 0, { nv("NVIDIA GeForce RTX 4060", 8188) }, hdd },
        { "16 GB, 10 cores (6 fast + 4 small), no card", 16, 10, 16, 6, {}, ssd },
        { "16 GB laptop, 14 cores (6 fast + 8 small), RTX 4060 8 GB", 16, 14, 20, 6, { nv("NVIDIA GeForce RTX 4060 Laptop GPU", 8188) }, ssd },
        { "16 GB, 4 cores, RTX 3060 12 GB", 16, 4, 8, 0, { nv("NVIDIA GeForce RTX 3060", 12288) }, ssd },
        { "24 GB, 8 cores, RTX 4070 12 GB", 24, 8, 16, 0, { nv("NVIDIA GeForce RTX 4070", 12282) }, ssd },
        { "32 GB, 8 cores, no card", 32, 8, 16, 0, {}, ssd },
        { "32 GB, 8 cores, RTX 3060 12 GB", 32, 8, 16, 0, { nv("NVIDIA GeForce RTX 3060", 12288) }, ssd },
        { "32 GB, 8 cores, RTX 4070 Ti SUPER 16 GB", 32, 8, 16, 0, { nv("NVIDIA GeForce RTX 4070 Ti SUPER", 16376) }, ssd },
        { "32 GB, 16 cores, RTX 4090 24 GB", 32, 16, 32, 0, { nv("NVIDIA GeForce RTX 4090", 24564) }, ssd },
        { "16 GB, 8 cores, AMD RX 7600 8 GB (Vulkan)", 16, 8, 16, 0, { amd("AMD Radeon RX 7600", 8192) }, ssd },
        { "32 GB, 8 cores, AMD RX 7600 8 GB (Vulkan)", 32, 8, 16, 0, { amd("AMD Radeon RX 7600", 8192) }, ssd },
        { "16 GB, 8 cores, AMD RX 7800 XT 16 GB (Vulkan)", 16, 8, 16, 0, { amd("AMD Radeon RX 7800 XT", 16384) }, ssd },
        { "32 GB, 8 cores, AMD RX 7800 XT 16 GB (Vulkan)", 32, 8, 16, 0, { amd("AMD Radeon RX 7800 XT", 16384) }, ssd },
        { "64 GB, 12 cores, RTX 3060 12 GB (the test PC)", 64, 12, 24, 0, { nv("NVIDIA GeForce RTX 3060", 12288) }, ssd },
        { "64 GB, 16 cores, RTX 5080 16 GB", 64, 16, 32, 0, { nv("NVIDIA GeForce RTX 5080", 16303) }, ssd },
        { "64 GB, 24 cores, RTX 5090 32 GB", 64, 24, 48, 0, { nv("NVIDIA GeForce RTX 5090", 32607) }, ssd },
        { "128 GB, 32 cores, NVIDIA A100 80 GB", 128, 32, 64, 0, { nv("NVIDIA A100 80GB PCIe", 81920) }, ssd },
        { "256 GB, 64 cores, no card", 256, 64, 128, 0, {}, ssd },
        { "32 GB, 8 cores, two RTX 3060 12 GB", 32, 8, 16, 0, { nv("NVIDIA GeForce RTX 3060", 12288), nv("NVIDIA GeForce RTX 3060", 12288) }, ssd },
        { "32 GB, 8 cores, RTX 4060 8 GB + AMD RX 7800 XT 16 GB", 32, 8, 16, 0,
          { nv("NVIDIA GeForce RTX 4060", 8188), amd("AMD Radeon RX 7800 XT", 16384) }, ssd },
    };
    FILE * f = fopen(path, "wb");
    if (f == nullptr) {
        fprintf(stderr, "cannot write %s\n", path);
        return 1;
    }
    fprintf(f, "# What the launcher plans on typical PCs (made-up PC facts, nothing typed)\n\n"
               "Produced by `test-aidev-plan-sweep --typical` from the planner's own code. No model was loaded and nothing was\n"
               "measured: every speed below is the launcher's estimate, not a measurement. Assumed for all rows: Windows, the\n"
               "PC reports 100 MiB less RAM than its size, a screen holds 922 MiB of each card, the drive's read speed is not\n"
               "measured, nothing is downloaded yet, page file unknown, two processor threads per core unless said.\n"
               "\"threads\" = reply threads (threads for reading a text). \"-\" under card cache = no cache of experts: either\n"
               "the card holds all of them (place gpu) or the card holds none.\n\n");
    fprintf(f, "| PC | model | place | profile | threads | card cache | chat length (longest offered) | answer | "
               "speed (launcher's estimate, not a measurement) | given up / notes |\n");
    fprintf(f, "|---|---|---|---|---|---|---|---|---|---|\n");
    for (const auto & t : pcs) {
        pc_facts pc   = make_pc(t.ram, t.cores, t.logical, t.cards, t.drive);
        pc.perf_cores = t.perf_cores;
        if (t.perf_cores > 0) {
            pc.perf_core_mask = "0xFFF";
        }
        const plan_result    r = make_plan(pc, user_choice());
        const setup &        s = r.setups[(size_t) r.recommended];
        const engine_numbers e = engine_of(s);
        std::string threads = std::to_string(e.t) + (e.tb > 0 ? " (reading " + std::to_string(e.tb) + ")" : "");
        std::string notes   = joined(s.gave_up);
        if (s.devices.size() > 1) {
            notes += (notes.empty() ? "" : "; ") + std::string("uses ") + joined(s.devices);
        }
        if (s.where == place::cpu && !t.cards.empty()) {
            notes += (notes.empty() ? "" : "; ") + std::string("card not used");
        }
        if (s.chat_over_ram) {
            notes += (notes.empty() ? "" : "; ") + std::string("may not start");
        }
        if (s.model_mapped) {
            notes += (notes.empty() ? "" : "; ") + std::string("part read from the drive");
        }
        std::string chat = context_text(s.context);
        if (s.chat_length > 0) {
            chat += ", " + context_text(s.chat_memory) + " kept";
        }
        chat += " (" + (s.longest_chat > 0 ? context_text(s.longest_chat) : std::string("-")) + ")";
        fprintf(f, "| %s | %s | %s | %s | %s | %s | %s | %s | about %.0f words/s | %s |\n", t.text, s.model.c_str(),
                place_word(s.where), s.profile.c_str(), threads.c_str(), gb_of(s.card_cache_mib).c_str(), chat.c_str(),
                answer_word(s.ans), s.est_tok_s, notes.empty() ? "-" : notes.c_str());
    }
    fclose(f);
    printf("test-aidev-plan-sweep: %d typical PCs\n", (int) pcs.size());
    return 0;
}

//
// v1.2.7, without arguments: every plan of a PC that v1.2.6 knew, again with cards of the other types in the list. the setups
// of the first plan must be the first setups of the second one, field by field, with the same pick; and what comes after
// them must be what an untested card may be
//

static bool same_setup(const setup & a, const setup & b) {
    return a.model == b.model && a.where == b.where && a.profile == b.profile && a.chats == b.chats && a.context == b.context &&
           a.changed_where == b.changed_where && a.backend == b.backend && a.devices == b.devices && a.every_word_on_card == b.every_word_on_card &&
           a.guess_experts_on_card == b.guess_experts_on_card && a.card_cache_mib == b.card_cache_mib && a.cpu_share == b.cpu_share &&
           a.experts_on_card == b.experts_on_card && a.model_mapped == b.model_mapped && a.ram_tier == b.ram_tier && a.lazy_lookup == b.lazy_lookup &&
           a.prompt_cache_mib == b.prompt_cache_mib && a.from_card == b.from_card && a.from_ram == b.from_ram && a.from_ssd == b.from_ssd &&
           a.experts_in_memory == b.experts_in_memory && a.ram_for_full_speed == b.ram_for_full_speed && a.card_for_full_speed == b.card_for_full_speed &&
           a.guesses == b.guesses && a.spec_type == b.spec_type && a.use_helper == b.use_helper && a.threads == b.threads &&
           a.threads_batch == b.threads_batch && a.cpu_mask_batch == b.cpu_mask_batch && a.poll0 == b.poll0 && a.chat_bits == b.chat_bits &&
           a.chat_bits_typed == b.chat_bits_typed && a.read_batch == b.read_batch && a.guess_cap == b.guess_cap &&
           a.grow_chat_memory == b.grow_chat_memory && a.saved_states == b.saved_states && a.low_page_file == b.low_page_file &&
           a.fits_at_4_bit == b.fits_at_4_bit && a.longest_chat == b.longest_chat && a.gave_up == b.gave_up && a.draft_p_min == b.draft_p_min &&
           a.est_tok_s_full_chat == b.est_tok_s_full_chat && a.est_read_tok_s == b.est_read_tok_s && a.speed_source == b.speed_source &&
           a.est_tok_s_plan == b.est_tok_s_plan && a.chat_memory == b.chat_memory && a.chat_length == b.chat_length && a.places == b.places &&
           a.chat_store_dir == b.chat_store_dir && a.chat_store_limit_mb == b.chat_store_limit_mb && a.chat_store_small == b.chat_store_small &&
           a.give_back == b.give_back && a.ans == b.ans && a.est_tok_s == b.est_tok_s && a.chat_over_ram == b.chat_over_ram &&
           a.chat_ram_missing == b.chat_ram_missing && a.tested_kind == b.tested_kind && a.in_memory == b.in_memory && a.reason == b.reason &&
           a.next == b.next && a.to_download == b.to_download && a.untested_card == b.untested_card && a.shared_card == b.shared_card &&
           a.no_host == b.no_host && a.engine_env == b.engine_env;
}

static bool may_be_untested(const pc_facts & pc, const setup & s) {
    const card_fact * card = nullptr;
    for (const auto & c : pc.cards) {
        card = !s.devices.empty() && c.backend == s.backend && c.dev_name == s.devices[0] ? &c : card;
    }
    if (card == nullptr || card_tested(*card) || !s.untested_card || s.backend == "OpenVINO") { // OpenVINO: only by name
        return false;
    }
    const bool one_place = s.where == place::gpu && s.experts_on_card && s.card_cache_mib == 0 && s.cpu_share == 0 && !s.model_mapped &&
                           s.ram_for_full_speed <= pc.ram_total;
    return card_cannot_run(*card, *find_model(s.model)).empty() && s.where != place::cpu && s.where != place::any && s.est_tok_s == 0 &&
           s.est_tok_s_full_chat == 0 && s.est_read_tok_s == 0 && s.speed_source == "estimate" && !s.tested_kind && s.engine_env.empty() &&
           s.shared_card == card->shared_memory && (s.backend == "Vulkan" || s.chat_bits == 16) && (!s.shared_card || one_place) &&
           s.no_host == (s.shared_card && s.backend == "Vulkan");
}

static card_fact untested_card(const char * library, const char * dev, int mib, bool shared, const char * chip = "") {
    card_fact c;
    c.backend       = library;
    c.dev_name      = dev;
    c.mem_total     = (uint64_t) mib * MiB;
    c.mem_free      = c.mem_total;
    c.shared_memory = shared;
    c.chip          = chip;
    return c;
}

static int untested_check() {
    std::atomic<long> checks{ 0 }, failed{ 0 }, more_rows{ 0 };
    const std::vector<card_set> sets = card_sets();
    models();
    profiles();
    libraries();
    std::atomic<size_t>      next{ 0 };
    std::vector<std::thread> pool;
    const auto one = [&](const card_set & set) {
        for (int ram : { 8, 16, 32, 64, 128 }) {
            std::vector<card_fact> others = { untested_card("Vulkan", "Vulkan9", ram * 512, true), untested_card("Metal", "MTL0", ram * 700, true),
                                              untested_card("OpenCL", "GPUOpenCL", ram * 1000, true, "adreno-x"),
                                              untested_card("ROCm", "ROCm0", 24 * 1024, false), untested_card("SYCL", "SYCL0", 8 * 1024, false) };
            others.push_back(untested_card("OpenVINO", "OPENVINO0", ram * 900, true));
            others.back().engine_setting = "GPU";
            for (drive_kind drive : { drive_kind::ssd, drive_kind::hdd, drive_kind::unknown }) {
                const pc_facts before = make_pc(ram, ram == 16 ? 4 : 8, ram == 16 ? 8 : 16, set.cards, drive);
                pc_facts       after  = before;
                after.cards.insert(after.cards.begin(), others.begin(), others.end());
                for (int m = -1; m < (int) models().size(); ++m) {
                    for (place w : { place::any, place::cpu, place::gpu, place::hybrid }) {
                        if (before.cards.empty() && (w == place::gpu || w == place::hybrid)) {
                            continue; // a card was asked for and now there is one: not the plan of v1.2.6 any more
                        }
                        for (int context : { 0, 32768, 1048576 }) {
                            user_choice c;
                            c.model   = m < 0 ? "" : models()[(size_t) m].id;
                            c.where   = w;
                            c.context = context;
                            const plan_result a = make_plan(before, c), b = make_plan(after, c);
                            bool ok = a.recommended == b.recommended && a.setups.size() <= b.setups.size();
                            for (size_t i = 0; ok && i < b.setups.size(); ++i) {
                                ok = i < a.setups.size() ? same_setup(a.setups[i], b.setups[i]) : may_be_untested(after, b.setups[i]);
                            }
                            ++checks;
                            more_rows += (long) (b.setups.size() - std::min(a.setups.size(), b.setups.size()));
                            if (!ok && ++failed <= 10) {
                                fprintf(stderr, "FAILED: %d GB, cards %s, model \"%s\", place \"%s\", context %d\n", ram, set.name.c_str(), c.model.c_str(),
                                        place_word(w), context);
                            }
                        }
                    }
                }
            }
        }
    };
    for (int j = 0; j < 4; ++j) {
        pool.emplace_back([&] {
            for (size_t i = next++; i < sets.size(); i = next++) {
                one(sets[i]);
            }
        });
    }
    for (auto & t : pool) {
        t.join();
    }
    failed += more_rows > 0 ? 0 : 1; // no setup of an untested card at all: nothing was checked
    printf("test-aidev-plan-sweep: %ld checks, %ld failed (%ld setups of untested cards after the plans)\n", checks.load(), failed.load(), more_rows.load());
    return failed.load() == 0 ? 0 : 1;
}

int main(int argc, char ** argv) {
    if (argc == 1) {
        return untested_check();
    }
    if (argc == 3 && std::strcmp(argv[1], "--typical") == 0) {
        return typical(argv[2]);
    }
    if (argc == 2 || (argc == 4 && std::strcmp(argv[2], "--jobs") == 0)) {
        const int jobs = argc == 4 ? std::max(1, std::atoi(argv[3])) : 4;
        return sweep(argv[1], jobs);
    }
    fprintf(stderr, "usage: %s [<out.csv> [--jobs N] | --typical <out.md>]\n", argv[0]);
    return 2;
}
