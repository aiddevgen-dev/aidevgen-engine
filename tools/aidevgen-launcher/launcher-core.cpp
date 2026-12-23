#include "launcher-core.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <map>
#include <set>

// pure logic only: no OS calls in this file, so the unit test builds with nothing but this file

static const uint64_t MiB = 1024ull * 1024;
static const uint64_t GiB = 1024ull * 1024 * 1024;

// "8 GB class" card: an 8 GB card reports a little under 8 GiB total (e.g. 8191 MiB), so TOTAL VRAM is
// compared with 7.5 GiB
static const uint64_t CHERRY_MIN_VRAM = 7680 * MiB;
// an "N GB" PC reports a little under N GiB of total physical RAM (hardware reservations, an iGPU), so the
// cutoffs carry a tolerance like the VRAM one; the sentences keep the nominal 24 / 26 / 40 GB
static const uint64_t CHERRY_MIN_RAM  = 23 * GiB + 512 * MiB; // "24 GB"
static const uint64_t MANGO_MIN_RAM   = 39 * GiB;             // "40 GB"
static const uint64_t KIWI_MIN_RAM    = 25 * GiB + 512 * MiB; // "26 GB"
// low-memory mode: no fractional tolerance (like MANGO_MIN_RAM, not the 0.5 GiB CHERRY/KIWI ones) - a
// "16 GB" PC reports a little less than 16 GiB, so the cutoff sits a full GiB below the nominal number
static const uint64_t LOWRAM_MIN_RAM  = 15 * GiB;             // "16 GB"
// Durian's own file (27.4 GB, 2-part gguf) is between Kiwi's and Mango's; no independently-measured RAM
// threshold exists for it yet (unlike Mango/Kiwi/Cherry's, each backed by real testing), so this is
// estimated from its file size with the same ~5 GB margin pattern Mango/Kiwi's own thresholds use --
// labelled here, not presented as equally solid. Menu-only: choose()'s own auto-pick table is unchanged.
static const uint64_t DURIAN_MIN_RAM  = 32 * GiB;
// Ternberry: real measured figures, re-confirmed on the release packages
// (2026-12-22) -- CPU peak working set 13.4-13.6 GB with -lm none (anonymous memory, not mmap-backed,
// so it doesn't shrink under memory pressure the way a mapped file would), on top of Windows' own
// ~3-4 GB baseline -- totals to ~17-17.6 GB, which does NOT fit a genuine 16 GB system (LOWRAM_MIN_RAM
// was set from the model's own peak alone, without accounting for the OS baseline -- never tested at
// 16 GB, corrected here before shipping). Raised to a "fits comfortably" bar instead, between Kiwi's
// 26 GB and the low-RAM cutoff; GPU setup separately measured at 12.7 GB RAM + 10.5-10.7 GB VRAM.
static const uint64_t TERNBERRY_MIN_RAM  = 23 * GiB + 512 * MiB; // "24 GB"
static const uint64_t TERNBERRY_MIN_VRAM = 11 * GiB;       // a "12 GB" card, not just an "8 GB" one
static const int      MOE_CACHE_CAP   = 7488; // MiB
// CUDA: the cache gets the free video memory that the rest of the model does not need
static const int      CUDA_CACHE_CAP     = 7056; // MiB, the largest size measured
static const int      CUDA_CACHE_RESERVE = 4000; // MiB for the other weights, the buffers and the drafter
static const int      CUDA_CACHE_FLOOR   = 1000; // MiB, the smallest size measured
static const int      CUDA_CACHE_SMALL   = 1500; // MiB, below this the CPU computes a share of the experts
// the engine keeps up to 8 GiB of old prompts in RAM by default (common.h:669); --cache-ram sizes that
// down from free RAM instead, so a tight PC isn't left thrashing on a model that barely fits (upstream
// issue #33970: 30 GB RAM, mmap'd experts, 3s -> 364s per request until --cache-ram 0)
static const int      CACHE_RAM_FLOOR_MIB = 1024;
static const int      CACHE_RAM_CAP_MIB   = 8192;
static const int      MIN_THREADS     = 4;
static const int      PORT_FIRST      = 8080;
static const int      PORT_LAST       = 8089;

// Same cutoff as LOWRAM_MIN_RAM above, as one constant, so
// the iGPU-gap wording in refusal_text() appears exactly when cpu_rows() refuses the PC (< LOWRAM_MIN_RAM)
static const uint64_t REFUSAL_VISIBLE_RAM_MAX   = LOWRAM_MIN_RAM; // below this, visible RAM alone could be the gap
static const uint64_t REFUSAL_INSTALLED_RAM_MIN = 16 * GiB; // at/above this, a gap this big must be the iGPU

// plain ASCII only in user-facing text (constraints.md): these used to be U+2192/U+2026/U+2014
static const char * ARROW    = "->";
static const char * ELLIPSIS = "...";
static const char * EM_DASH  = "-";

//
// helpers
//

static std::string to_lower(std::string s) {
    for (auto & c : s) {
        c = (char) std::tolower((unsigned char) c);
    }
    return s;
}

static bool contains(const std::string & s, const char * sub) {
    return s.find(sub) != std::string::npos;
}

static std::string trim(const std::string & s) {
    size_t b = 0;
    size_t e = s.size();
    while (b < e && std::isspace((unsigned char) s[b])) {
        ++b;
    }
    while (e > b && std::isspace((unsigned char) s[e - 1])) {
        --e;
    }
    return s.substr(b, e - b);
}

// whole GB, rounded: a "16 GB" PC reports a little under 16 GiB and should read as 16
static std::string gb_rounded(uint64_t bytes) {
    return std::to_string((bytes + GiB / 2) / GiB) + " GB";
}

static std::string gb_one_decimal(uint64_t bytes) {
    char buf[32];
    snprintf(buf, sizeof(buf), "%.1f GB", (double) bytes / (double) GiB);
    return buf;
}

// the RAM a PC has, worded so it never reads as enough next to the "needs at least N GB" it failed:
// 25.6 GiB rounds to "26 GB", so below a threshold that rounding would hide, one decimal is shown
static std::string ram_below(uint64_t bytes, uint64_t needed) {
    const uint64_t rounded = (bytes + GiB / 2) / GiB;
    if (rounded * GiB >= needed) {
        return gb_one_decimal(bytes);
    }
    return std::to_string(rounded) + " GB";
}

static int physical_cores(const hw_info & hw) {
    if (hw.physical_cores > 0) {
        return hw.physical_cores; // measured: right for hybrid CPUs where only the P-cores have SMT
    }
    return hw.smt ? hw.logical_cores / 2 : hw.logical_cores;
}

// reply threads: unchanged (today's rule, P+E physical core count, floored at MIN_THREADS). prompt-
// reading (batch) threads: the P-core-only mask, only once there are at least 4 of them - the research
// round found a hard P-core mask a loss for replies on newer hybrid chips (decode stays on every core),
// but still a win for prompt reading (intel_hybrid_threads.md verdict for decision 1)
static void pick_threads(launch_plan & p, const hw_info & hw) {
    p.threads = std::max(MIN_THREADS, physical_cores(hw));
    if (hw.perf_cores >= 4) {
        p.threads_batch  = hw.perf_cores;
        p.cpu_mask_batch = hw.perf_core_mask;
    }
}

// min(7488, floor(0.6 * free VRAM in MiB)), exact in integers: floor(free * 3 / 5 / MiB)
static int moe_cache_mib(uint64_t vram_free) {
    const uint64_t mib = (vram_free / 5 * 3 + (vram_free % 5) * 3 / 5) / MiB;
    return (int) std::min<uint64_t>((uint64_t) MOE_CACHE_CAP, mib);
}

static int cuda_moe_cache_mib(uint64_t vram_free) {
    const int64_t left = (int64_t) (vram_free / MiB) - CUDA_CACHE_RESERVE;
    return (int) std::max<int64_t>(CUDA_CACHE_FLOOR, std::min<int64_t>(CUDA_CACHE_CAP, left));
}

// the GPU of one backend with the most VRAM, at least min_vram; nullptr if none
static const hw_info::gpu * best_gpu(const hw_info & hw, const std::string & backend, uint64_t min_vram) {
    const hw_info::gpu * best = nullptr;
    for (const auto & g : hw.gpus) {
        if (g.backend != backend || g.vram_total < min_vram) {
            continue;
        }
        if (best == nullptr || g.vram_total > best->vram_total) {
            best = &g;
        }
    }
    return best;
}

static launch_plan cpu_plan(model_kind m, const hw_info & hw, bool low_ram = false) {
    launch_plan p;
    p.model            = m;
    p.backend          = "CPU";
    p.device           = "none";
    pick_threads(p, hw);
    p.low_ram          = low_ram;
    p.prompt_cache_mib = cache_ram_mib(m, hw.ram_bytes, low_ram);
    return p;
}

static launch_plan gpu_plan(const hw_info::gpu & g, const hw_info & hw) {
    launch_plan p;
    p.model            = model_kind::cherry;
    p.backend          = g.backend;
    p.device           = g.dev_name;
    pick_threads(p, hw);
    p.moe_cache_mib    = moe_cache_mib(g.vram_free);
    if (g.backend == "CUDA") {
        p.moe_cache_mib = cuda_moe_cache_mib(g.vram_free);
        // the card does the work: more reply threads only wait for it
        const bool small = p.moe_cache_mib < CUDA_CACHE_SMALL;
        const int  cores = p.threads_batch > 0 ? p.threads_batch : p.threads;
        p.threads       = small ? std::min(6, cores) : 1;
        p.threads_batch = std::min(small ? 6 : 8, cores);
    }
    p.prompt_cache_mib = cache_ram_mib(model_kind::cherry, hw.ram_bytes, false); // never low-RAM
    return p;
}

//
// decision table
//

// rows 3-6: Mango, else Kiwi, else low-memory Kiwi (15 GiB <= RAM < KIWI_MIN_RAM, whether or not a usable
// graphics card is present - a GPU alongside too little RAM gets no GPU-specific sentence any more), else
// none with the not-enough-memory sentence
static launch_plan cpu_rows(const hw_info & hw) {
    if (hw.ram_bytes >= MANGO_MIN_RAM) {
        launch_plan p = cpu_plan(model_kind::mango, hw);
        p.reason = "This PC has " + gb_rounded(hw.ram_bytes) + " of RAM, so the AI runs on the processor.";
        return p;
    }
    if (hw.ram_bytes >= KIWI_MIN_RAM) {
        launch_plan p = cpu_plan(model_kind::kiwi, hw);
        p.reason = "This PC has " + gb_rounded(hw.ram_bytes) + " of RAM, so the AI runs on the processor using the smaller model.";
        return p;
    }
    if (hw.ram_bytes >= LOWRAM_MIN_RAM) {
        launch_plan p = cpu_plan(model_kind::kiwi, hw, /* low_ram = */ true);
        // A spinning/USB disk replaces the generic "slow
        // replies" sentence with the specific disk warning; launcher-main.cpp fills hw.model_disk before
        // choose()/cpu_fallback_plan() run, so this is never stale
        const std::string disk_sentence = disk_warning_sentence(hw.model_disk);
        p.reason = "This PC has " + gb_rounded(hw.ram_bytes) +
                   " of RAM, so the AI runs in low-memory mode with the smaller model. " +
                   (disk_sentence.empty() ? "Replies will be slow." : disk_sentence);
        return p;
    }
    launch_plan p;
    pick_threads(p, hw);
    // refusal_text() adds the iGPU-gap wording when
    // installed RAM is well above what's visible, else the same plain not-enough-memory sentence as before
    p.reason = refusal_text(hw.ram_bytes, hw.installed_ram_bytes);
    return p;
}

launch_plan choose(const hw_info & hw) {
    const hw_info::gpu * g = best_gpu(hw, "CUDA", CHERRY_MIN_VRAM);
    if (g == nullptr) {
        g = best_gpu(hw, "Vulkan", CHERRY_MIN_VRAM);
    }

    if (g != nullptr && hw.ram_bytes >= CHERRY_MIN_RAM) {
        launch_plan p = gpu_plan(*g, hw);
        p.reason = "This PC has a graphics card with " + gb_rounded(g->vram_total) +
                   " of video memory, so the AI runs on it (" + g->backend + ").";
        return p;
    }
    return cpu_rows(hw);
}

launch_plan cpu_fallback_plan(const hw_info & hw) {
    return cpu_rows(hw);
}

//
// model-choice menu (user decision 2026-12-21: no silent auto-pick)
//

std::vector<model_kind> all_models() {
    return { model_kind::mango, model_kind::cherry, model_kind::kiwi, model_kind::durian, model_kind::ternberry };
}

bool model_fits(model_kind m, const hw_info & hw) {
    switch (m) {
        case model_kind::mango:     return hw.ram_bytes >= MANGO_MIN_RAM;
        case model_kind::kiwi:      return hw.ram_bytes >= LOWRAM_MIN_RAM; // low-memory mode covers 15 GiB+
        case model_kind::durian:    return hw.ram_bytes >= DURIAN_MIN_RAM;
        case model_kind::ternberry: return hw.ram_bytes >= TERNBERRY_MIN_RAM; // CPU path only, see plan_for_model()
        case model_kind::cherry:    return best_gpu(hw, "CUDA", CHERRY_MIN_VRAM) != nullptr ||
                                            (best_gpu(hw, "Vulkan", CHERRY_MIN_VRAM) != nullptr && hw.ram_bytes >= CHERRY_MIN_RAM);
        case model_kind::none:      break;
    }
    return false;
}

std::string model_speed_text(model_kind m) {
    // measured reference numbers, explicitly labelled -- never presented as this PC's own speed (it is
    // unmeasured). Durian/Mango/Cherry/Kiwi: v1.2.1 release notes, Ryzen 9 5900X + RTX 3060. Ternberry:
    // measured 2026-12-21, same machine.
    switch (m) {
        case model_kind::mango:     return "fast class (~28 tok/s on our Ryzen 9 5900X)";
        case model_kind::kiwi:      return "fast class, smaller model (~30 tok/s on our Ryzen 9 5900X)";
        case model_kind::cherry:    return "fastest class, needs a supported GPU (~65-95 tok/s on our RTX 3060)";
        case model_kind::durian:    return "fast class (~22-25 tok/s on our Ryzen 9 5900X)";
        case model_kind::ternberry: return "fast class (~27-29 tok/s on our Ryzen 9 5900X; ~57 tok/s on our RTX 3060 if you add GPU flags by hand)";
        case model_kind::none:      break;
    }
    return "";
}

std::string model_quality_text(model_kind m) {
    // KL divergence vs the unquantized base model, this project's own measured figures (lower = closer).
    // The default launch is --dld-profile balanced (user decision), which adds its own small KL
    // cost on top of each model's own base quantization -- these figures are the balanced-profile
    // numbers, with the lossless --exact figure noted too. CUDA plans always run exact.
    switch (m) {
        case model_kind::mango:     return "lower quality (KL 0.195 vs base; 0.099 with --exact)";
        case model_kind::kiwi:      return "lower quality (1-bit, KL 0.343 vs base; 0.302 with --exact)";
        case model_kind::cherry:    return "lower quality (KL 0.092 vs base on NVIDIA cards, 0.186 on others)";
        case model_kind::durian:    return "lower quality, uncensored safety behavior (KL 0.269 vs base; 0.201 with --exact)";
        case model_kind::ternberry: return "lower quality (ternary, KL 0.651 vs base; 0.586 with --exact)";
        case model_kind::none:      break;
    }
    return "";
}

bool parse_menu_choice(const std::string & input, int count, int recommended_1based, int & chosen_1based) {
    const std::string t = trim(input);
    if (t.empty()) {
        chosen_1based = recommended_1based;
        return count >= 1 && recommended_1based >= 1 && recommended_1based <= count;
    }
    for (char c : t) {
        if (!std::isdigit((unsigned char) c)) {
            return false;
        }
    }
    long v;
    try {
        v = std::stol(t);
    } catch (...) {
        return false;
    }
    if (v < 1 || v > count) {
        return false;
    }
    chosen_1based = (int) v;
    return true;
}

std::string model_menu_text(const hw_info & hw, model_kind recommended) {
    const auto models = all_models();
    std::string s = "Which AI model would you like to run?\n\n";
    for (size_t i = 0; i < models.size(); ++i) {
        const model_kind m  = models[i];
        const bool       fit = model_fits(m, hw);
        s += "  " + std::to_string(i + 1) + ". " + model_name(m);
        if (m == recommended) {
            s += " [recommended]";
        }
        s += "\n";
        if (!fit) {
            s += "     Won't fit this PC (needs more RAM or a supported graphics card).\n";
        }
        s += "     " + model_speed_text(m) + "\n";
        s += "     " + model_quality_text(m) + "\n";
        s += "     Download size: " + model_download_size(m) + " (skipped if already downloaded)\n";
    }
    s += "\nType a number and press Enter, or just press Enter for the recommended choice.\n";
    return s;
}

launch_plan plan_for_model(model_kind m, const hw_info & hw) {
    if (m == model_kind::cherry) {
        const hw_info::gpu * g = best_gpu(hw, "CUDA", CHERRY_MIN_VRAM);
        if (g == nullptr) {
            g = best_gpu(hw, "Vulkan", CHERRY_MIN_VRAM);
        }
        if (g == nullptr) {
            launch_plan p;
            p.reason = "Cherry needs a supported graphics card, and none was found on this PC.";
            return p;
        }
        launch_plan p = gpu_plan(*g, hw);
        p.reason = "Cherry runs on the graphics card (" + g->backend + ").";
        return p;
    }
    if (m == model_kind::kiwi) {
        launch_plan p = cpu_plan(m, hw, /* low_ram = */ hw.ram_bytes < KIWI_MIN_RAM);
        p.reason = p.low_ram ? "Kiwi runs in low-memory mode on this PC." : "Kiwi runs on the processor.";
        return p;
    }
    if (m == model_kind::mango || m == model_kind::durian || m == model_kind::ternberry) {
        // CPU only for now (Ternberry can also run on a GPU with hand-set flags; the menu's own GPU
        // selection for it is a follow-up, not scoped into v1.2.2 -- see model_speed_text()'s note).
        launch_plan p = cpu_plan(m, hw);
        p.reason = model_name(m) + " runs on the processor.";
        return p;
    }
    launch_plan p;
    p.reason = "No model was chosen.";
    return p;
}

std::string gpu_fallback_text(model_kind cpu_model) {
    std::string s = "The graphics card couldn't run the AI model, so aidevgen is switching to the processor.";
    const std::string name = model_name(cpu_model);
    if (!name.empty()) {
        // sizes always come from model_download_size(), never a literal here
        s += " That uses the " + name + " model, a separate download of " + model_download_size(cpu_model) +
             " if it isn't on this computer yet.";
    }
    return s;
}

bool is_force_name(const std::string & which) {
    return which == "cpu-kiwi" || which == "cpu-mango" || which == "cpu-lowram" || which == "cuda-cherry" ||
           which == "vulkan-cherry";
}

launch_plan force_plan(const std::string & which, const hw_info & hw) {
    if (which == "cpu-kiwi" || which == "cpu-mango" || which == "cpu-lowram") {
        const model_kind m = which == "cpu-mango" ? model_kind::mango : model_kind::kiwi;
        launch_plan p = cpu_plan(m, hw, /* low_ram = */ which == "cpu-lowram");
        p.reason = "Plan forced with --force " + which + ".";
        return p;
    }
    if (which == "cuda-cherry" || which == "vulkan-cherry") {
        const std::string backend = which == "cuda-cherry" ? "CUDA" : "Vulkan";
        const hw_info::gpu * g = best_gpu(hw, backend, 0);
        if (g == nullptr) {
            launch_plan p;
            pick_threads(p, hw);
            p.reason  = "No " + backend + " graphics card was found, so --force " + which +
                        " can't run; start aidevgen without --force to let it choose.";
            return p;
        }
        launch_plan p = gpu_plan(*g, hw);
        p.reason = "Plan forced with --force " + which + ".";
        return p;
    }
    launch_plan p;
    pick_threads(p, hw);
    // the value is not echoed: it can be a dragged-in file path
    p.reason  = "Unknown --force value; use one of cpu-kiwi, cpu-mango, cpu-lowram, cuda-cherry, vulkan-cherry.";
    return p;
}

//
// llama-server command line
//

std::string server_exe_name() {
#ifdef _WIN32
    return "llama-server.exe";
#else
    return "llama-server";
#endif
}

std::string server_impl_lib_name() {
#ifdef _WIN32
    // llama-server.exe is a small stub on Windows; the engine code is in this DLL, next to it
    return "llama-server-impl.dll";
#else
    return "libllama-server-impl.so";
#endif
}

std::string join_path(const std::string & dir, const std::string & file) {
    if (dir.empty()) {
        return file;
    }
    const char last = dir.back();
    if (last == '/' || last == '\\') {
        return dir + file;
    }
    return dir + "/" + file;
}

std::string hf_repo(model_kind m) {
    switch (m) {
        case model_kind::mango:     return "aidevgen/Mango-Qwen4-35B-A3B-GGUF";
        case model_kind::kiwi:      return "aidevgen/Kiwi-Qwen4-35B-A3B-1bit-GGUF";
        case model_kind::cherry:    return "aidevgen/Cherry-Qwen4-35B-A3B-GPU-GGUF";
        case model_kind::durian:    return "aidevgen/Durian-Qwen4-35B-A3B-Uncensored-GGUF";
        case model_kind::ternberry: return "aidevgen/Ternberry-Qwen4-35B-A3B-Ternary-GGUF";
        case model_kind::none:      break;
    }
    return "";
}

std::string hf_model_file(model_kind m) {
    const std::string name = model_name(m);
    return name.empty() ? "" : name + "-Qwen4-35B-A3B-00001-of-00002.gguf";
}

std::string mtp_companion_file(model_kind m) {
    switch (m) {
        // matches the file this model's expert tensors were actually built/measured with (v1.2.1
        // release notes): Mango/Cherry share dense Q5_K bands, Kiwi (and Durian, not launcher-picked)
        // share Q4_K -- the companion head's own quant type has to match the base model's block-40
        // layout, not just "any updated head".
        // Named "mtphead-", not "mtp-": llama.cpp's own generic sidecar auto-discovery (common/
        // download.cpp's "mtp" sidecar table entry, common/preset.cpp's draft_prefixes) matches any
        // filename that STARTS WITH or CONTAINS "mtp-" and tries to load it as a *separate* draft
        // model via -hf/--models-dir, independent of --mtp-override. This file is shaped for
        // --mtp-override's in-place block-40 tensor patch (only blk.40.* tensors), not for standalone
        // loading as a draft model, so it must never match that scan. Checked against
        // the sidecar scan: "mtphead-" contains neither "mtp-" nor "dflash-"/
        // "dspark-"/"eagle3-", so it's clear of every sidecar prefix llama.cpp currently scans for.
        case model_kind::mango:  return "mtphead-Qwen4-35B-A3B-Q5_K.gguf";
        case model_kind::cherry: return "mtphead-Qwen4-35B-A3B-Q5_K.gguf";
        case model_kind::kiwi:   return "mtphead-Qwen4-35B-A3B_Q4_K.gguf";
        case model_kind::durian: return "mtphead-Qwen4-35B-A3B_Q4_K.gguf"; // same Q4_K band as Kiwi
        // Ternberry's updated head is built into the model file itself;
        // --mtp-override is not used for it at all.
        case model_kind::ternberry: break;
        case model_kind::none:      break;
    }
    return "";
}

std::string model_name(model_kind m) {
    switch (m) {
        case model_kind::mango:     return "Mango";
        case model_kind::kiwi:      return "Kiwi";
        case model_kind::cherry:    return "Cherry";
        case model_kind::durian:    return "Durian";
        case model_kind::ternberry: return "Ternberry";
        case model_kind::none:      break;
    }
    return "";
}

uint64_t model_file_bytes(model_kind m) {
    switch (m) {
        case model_kind::kiwi:      return 21150000000ull;
        case model_kind::mango:     return 34100000000ull;
        case model_kind::cherry:    return 31140000000ull;
        case model_kind::durian:    return 27400000000ull;
        case model_kind::ternberry: return 17300000000ull;
        case model_kind::none:      break;
    }
    return 0;
}

int cache_ram_mib(model_kind m, uint64_t ram_bytes, bool low_ram) {
    if (low_ram) {
        return 0; // low-memory mode: the model barely fits already, so no prompt cache at all
    }
    const int64_t avail = (int64_t) ram_bytes - (int64_t) model_file_bytes(m) - (int64_t) (8 * GiB);
    if (avail <= 0) {
        return 0;
    }
    const int64_t mib = avail / (int64_t) MiB; // floor: avail > 0, so truncation toward zero is floor
    if (mib < CACHE_RAM_FLOOR_MIB) {
        return 0;
    }
    if (mib > CACHE_RAM_CAP_MIB) {
        return CACHE_RAM_CAP_MIB;
    }
    return (int) mib;
}

std::vector<std::string> build_args(const launch_plan & p, int port, const std::string & bindir) {
    if (p.model == model_kind::none) {
        return {};
    }

    // the verified production configs; only -hf, -dev, -t, --moe-cache-mib, --cache-ram and --port vary.
    // low_ram keeps -nr (repacked tensors are not mmap-backed) but switches -lm to
    // mmap and adds --ctx-checkpoints 1; it is the only measured 16 GiB config, so it also drops every
    // --spec-* flag below (MTP with CPU-resident experts lost 27-50% there, upstream #34485)
    std::vector<std::string> args = {
        join_path(bindir, server_exe_name()),
        "-hf", hf_repo(p.model),
        "--hf-file", hf_model_file(p.model),
        "-dev", p.device,
        "-ngl", p.model == model_kind::cherry ? "99" : "0",
        "-ot", "per_layer_token_embd.weight=CPU",
        "-lm", p.low_ram ? "mmap" : "none",
        "--lazy-mode", "off",
        "-nr",
        "-c", "8192",
        "-np", "1",
        "--jinja",
        "-t", std::to_string(p.threads),
#ifdef _WIN32
        // the engine itself maps this to ABOVE_NORMAL_PRIORITY_CLASS (common.cpp:488-506); paired with
        // the launcher turning off power throttling for the child process, see launcher-main.cpp
        "--prio", "1",
#endif
    };

    const bool cuda = p.model == model_kind::cherry && p.backend == "CUDA";

    if (!p.cpu_mask_batch.empty()) {
        // prompt reading only, on hybrid CPUs' P-cores; reply threads above are untouched (non-strict
        // default - no --cpu-strict-batch - so the OS still picks which P-core logical CPU each thread
        // lands on, see intel_hybrid_threads.md section 0)
        args.push_back("-tb");
        args.push_back(std::to_string(p.threads_batch));
        args.push_back("-Cb");
        args.push_back(p.cpu_mask_batch);
    } else if (cuda && p.threads_batch > 0) {
        args.push_back("-tb");
        args.push_back(std::to_string(p.threads_batch));
    }

    if (p.low_ram) {
        args.push_back("--ctx-checkpoints");
        args.push_back("1");
    }

    if (p.model == model_kind::cherry) {
        std::vector<std::string> gpu = {
            "-fa", "on",
            "-ub", "1024",
        };
        if (cuda) {
            // keeps the experts of the drafter (block 40) on the card. The first -ot that matches wins: keep before -cmoe
            gpu.push_back("-ot");
            gpu.push_back("blk\\.40\\.ffn_.*_exps=" + p.device);
        }
        const std::vector<std::string> cache = {
            "-cmoe",
            "--moe-cache-mib", std::to_string(p.moe_cache_mib),
            "--moe-cache-cpu-share", cuda && p.moe_cache_mib < CUDA_CACHE_SMALL ? "0.25" : "0",
            "--spec-type", "draft-mtp,ngram-mod",
            "--spec-draft-n-max", "2",
            "--spec-draft-p-min", "0",
            "--spec-draft-n-ubatch", "32",
        };
        gpu.insert(gpu.end(), cache.begin(), cache.end());
        if (cuda) {
            // idle threads sleep, they do not spin while the card computes
            gpu.push_back("--poll");
            gpu.push_back("0");
        }
        args.insert(args.end(), gpu.begin(), gpu.end());
    } else if (!p.low_ram) {
        const std::vector<std::string> cpu = {
            "--spec-type", "draft-mtp",
            "--spec-draft-n-min", "0",
            // 3, not 1: matches the HF cards' own measured command (--mtp-override's whole point is
            // a better drafter proposing more tokens ahead; at n-max 1 there's only one token for a
            // better head to improve, which is most of why this used to show ~no gain). Speculative
            // decoding verifies every token regardless of depth, so this is a speed-only change.
            "--spec-draft-n-max", "3",
            "--spec-draft-p-min", "0",
            // relative: the child runs with its working directory = bindir, and llama-server opens this
            // with a narrow ifstream, which an absolute path in a non-ASCII folder name would break
            "--spec-draft-vocab", "draft_vocab_65536.txt",
        };
        args.insert(args.end(), cpu.begin(), cpu.end());
    }

    // --mtp-override: on by default whenever the caller resolved the companion file (see
    // mtp_override_path's own comment in launcher-core.h). Never set for low_ram (no --spec-* flags
    // there at all, so there is nothing for an override to apply to) or when resolution failed/hasn't
    // happened -- the server still starts, just without the swapped drafter head, same as today.
    if (!p.low_ram && !p.mtp_override_path.empty()) {
        args.push_back("--mtp-override");
        args.push_back(p.mtp_override_path);
    }

    // the engine keeps up to 8 GiB of old prompts in RAM by default; always set explicitly so a tight PC
    // never inherits that (prompt_cache_mib is sized from free RAM by cache_ram_mib(), 0 in low_ram)
    args.push_back("--cache-ram");
    args.push_back(std::to_string(p.prompt_cache_mib));

    // default launch = the fastest measured config, zero env vars/flags required (user decision);
    // --exact on the aidevgen command line swaps this to the lossless profile instead. Applies to
    // every model/device, including low_ram -- balanced is still measured faster there too; only the
    // --spec-* drafting flags above are dropped for low_ram, unrelated to this flag. CUDA plans are
    // always exact: balanced is only 6% faster there and less accurate
    args.push_back("--dld-profile");
    args.push_back(p.exact_mode || cuda ? "exact" : "balanced");

    const std::vector<std::string> net = {
        "--port", std::to_string(port),
        "--host", "127.0.0.1",
        // same-origin only: other websites open in the browser can't call the local server; the
        // built-in chat page is served by the server itself and is unaffected
        "--cors-origins", "localhost",
    };
    args.insert(args.end(), net.begin(), net.end());
    return args;
}

std::vector<std::pair<std::string, std::string>> build_env(const launch_plan & p) {
    if (p.model == model_kind::none || p.model == model_kind::cherry) {
        return {};
    }
    static const char * flags[] = {
        "AIDEV_RANGEKERN", "AIDEV_HC_FAST", "AIDEV_FUSED_GATE", "AIDEV_GDN_STATE_DIRECT", "AIDEV_SKIP_EMPTY",
        "AIDEV_SMALLFOLDS", "AIDEV_QSAHOIST", "AIDEV_MASK_SKIP", "AIDEV_AUTO_TOPOLOGY", "AIDEV_SPEC_GATE",
    };
    std::vector<std::pair<std::string, std::string>> env;
    for (const char * f : flags) {
        env.emplace_back(f, "1");
    }
    if (p.low_ram) {
        env.emplace_back("AIDEV_RAM_TIER", "auto");
        env.emplace_back("AIDEV_EXPERT_PREFETCH", "1");
    }
    return env;
}

int pick_port(const std::function<bool(int)> & is_free) {
    for (int port = PORT_FIRST; port <= PORT_LAST; ++port) {
        if (is_free(port)) {
            return port;
        }
    }
    return -1;
}

// the rules CommandLineToArgvW and the MSVC CRT use to split a command line, inverted
std::string win_cmdline(const std::vector<std::string> & argv) {
    std::string out;
    for (size_t i = 0; i < argv.size(); ++i) {
        const std::string & a = argv[i];
        if (i > 0) {
            out += ' ';
        }
        if (!a.empty() && a.find_first_of(" \t\n\v\"") == std::string::npos) {
            out += a;
            continue;
        }
        out += '"';
        size_t n_backslash = 0;
        for (char c : a) {
            if (c == '\\') {
                ++n_backslash;
                continue;
            }
            if (c == '"') {
                out.append(n_backslash * 2 + 1, '\\'); // escape the backslashes and the quote
            } else {
                out.append(n_backslash, '\\');         // backslashes not before a quote are literal
            }
            n_backslash = 0;
            out += c;
        }
        out.append(n_backslash * 2, '\\');             // so they don't escape the closing quote
        out += '"';
    }
    return out;
}

//
// output filter
//

// llama-server's log lines start with "<h>.<mm>.<sss>.<uuu> <L> " where L is the level (I/W/E/D);
// returns the level letter, or 0 when the line has no such prefix (raw prints, early argument errors)
static char log_level(const std::string & line) {
    const size_t sp = line.find(' ');
    if (sp == std::string::npos || sp == 0 || sp + 2 >= line.size()) {
        return 0;
    }
    int dots = 0;
    for (size_t i = 0; i < sp; ++i) {
        const char c = line[i];
        if (c == '.') {
            ++dots;
        } else if (!std::isdigit((unsigned char) c)) {
            return 0;
        }
    }
    const char level = line[sp + 1];
    if (dots != 3 || line[sp + 2] != ' ' || std::string("IWEDN").find(level) == std::string::npos) {
        return 0;
    }
    return level;
}

line_class classify_line(const std::string & line) {
    if (contains(line, "tokens per second") && contains(line, "eval time") && !contains(line, "prompt eval time")) {
        return line_class::tokens_per_second;
    }
    if (contains(line, "listening on http")) {
        return line_class::listening;
    }
    // tools/server/server-context.cpp: SRV_INF("loading model '%s'") -> "srv    load_model: loading model '...'"
    if (contains(line, "load_model: loading model")) {
        return line_class::loading;
    }
    if (contains(line, "%|") || contains(line, "MB/s")) {
        return line_class::progress;
    }
    const char level = log_level(line);
    if (level != 0) {
        // the server says how bad it is; trust that over keywords
        return level == 'E' ? line_class::error : line_class::noise;
    }
    const std::string low = to_lower(line);
    if (contains(low, "error") || contains(low, "failed")) {
        return line_class::error;
    }
    return line_class::noise;
}

static const long MIN_SPEED_TOKENS = 8; // shorter replies say nothing useful about speed

std::string speed_text(const std::string & line) {
    // "... eval time =   12210.41 ms /   256 tokens (   47.88 ms per token,    20.88 tokens per second)"
    const size_t eval = line.find("eval time");
    const size_t tps  = line.find(" tokens per second");
    if (eval == std::string::npos || tps == std::string::npos || tps < eval) {
        return "";
    }
    // the reply length: the number after the '/'
    const size_t slash = line.find('/', eval);
    if (slash == std::string::npos || slash > tps) {
        return "";
    }
    char * end = nullptr;
    const long n_tokens = std::strtol(line.c_str() + slash + 1, &end, 10);
    if (end == line.c_str() + slash + 1 || n_tokens < MIN_SPEED_TOKENS) {
        return "";
    }
    // the speed: the word right before " tokens per second", a finite positive number
    size_t b = tps;
    while (b > 0 && line[b - 1] != ' ') {
        --b;
    }
    const std::string word = line.substr(b, tps - b);
    if (word.empty()) {
        return "";
    }
    const double v = std::strtod(word.c_str(), &end);
    if (end != word.c_str() + word.size() || !std::isfinite(v) || v <= 0.0) {
        return "";
    }
    return "Reply speed: " + word + " tokens per second";
}

std::string runtime_notice(const std::string & line) {
    const std::string low = to_lower(line);
    if (contains(low, "exceeds the available context size") || contains(low, "larger than the max context size")) {
        return "This conversation is too long for the AI's memory. Start a new chat.";
    }
    return "";
}

// sum of every `"key":<number>` in s
static uint64_t sum_json_field(const std::string & s, const std::string & key) {
    const std::string pat = "\"" + key + "\"";
    uint64_t sum = 0;
    for (size_t pos = s.find(pat); pos != std::string::npos; pos = s.find(pat, pos + pat.size())) {
        size_t i = pos + pat.size();
        while (i < s.size() && (s[i] == ' ' || s[i] == ':')) {
            ++i;
        }
        uint64_t v = 0;
        while (i < s.size() && std::isdigit((unsigned char) s[i])) {
            v = v * 10 + (uint64_t) (s[i] - '0');
            ++i;
        }
        sum += v;
    }
    return sum;
}

bool parse_download_progress(const std::string & sse_line, uint64_t & done, uint64_t & total) {
    // data: {"model":"...","event":"download_progress","data":{"progress":{"<url>":{"done":N,"total":M},...}}}
    if (sse_line.rfind("data:", 0) != 0 || !contains(sse_line, "\"download_progress\"")) {
        return false;
    }
    done  = sum_json_field(sse_line, "done");
    total = sum_json_field(sse_line, "total");
    return total > 0;
}

std::string download_text(uint64_t done, uint64_t total) {
    const uint64_t pct = total > 0 ? std::min<uint64_t>(100, done * 100 / total) : 0;
    char buf[128];
    // decimal GB (1e9), like Hugging Face and the "about N GB" sizes; RAM and VRAM stay in binary GB
    snprintf(buf, sizeof(buf), "Downloading the AI model (first start only): %.1f of %.1f GB (%d%%)",
             (double) done / 1e9, (double) total / 1e9, (int) pct);
    return buf;
}

bool sse_download_over(const std::string & sse_line) {
    // the server notifies "status_change" (loading) only after the download step, cached model or not
    return sse_line.rfind("data:", 0) == 0 &&
           (contains(sse_line, "\"status_change\"") || contains(sse_line, "\"download_finished\""));
}

bool parse_predicted_per_second(const std::string & json_response_body, double & out) {
    const std::string pat = "\"predicted_per_second\"";
    const size_t      pos = json_response_body.find(pat);
    if (pos == std::string::npos) {
        return false;
    }
    size_t i = pos + pat.size();
    while (i < json_response_body.size() && (json_response_body[i] == ' ' || json_response_body[i] == ':')) {
        ++i;
    }
    const size_t start = i;
    while (i < json_response_body.size() &&
           (std::isdigit((unsigned char) json_response_body[i]) || json_response_body[i] == '.' ||
            json_response_body[i] == '-' || json_response_body[i] == '+' || json_response_body[i] == 'e' ||
            json_response_body[i] == 'E')) {
        ++i;
    }
    if (i == start) {
        return false;
    }
    const std::string number = json_response_body.substr(start, i - start);
    char *            end    = nullptr;
    const double      v      = std::strtod(number.c_str(), &end);
    if (end == nullptr || *end != '\0') {
        return false;
    }
    out = v;
    return true;
}

std::string model_download_size(model_kind m) {
    // Hugging Face sizes, two files each (the model + the shared 11.52 GB part) for Mango/Kiwi/Cherry;
    // Durian and Ternberry are each a plain 2-part gguf with no separate shared file:
    // Kiwi 9.63 + 11.52 = 21.2 GB, Cherry 19.62 + 11.52 = 31.1 GB, Mango 22.58 + 11.52 = 34.1 GB,
    // Durian 15.9 + 11.5 = 27.4 GB, Ternberry 11.5 + 5.8 = 17.3 GB (measured)
    switch (m) {
        case model_kind::kiwi:      return "about 21 GB";
        case model_kind::cherry:    return "about 31 GB";
        case model_kind::mango:     return "about 34 GB";
        case model_kind::durian:    return "about 27 GB";
        case model_kind::ternberry: return "about 17 GB";
        case model_kind::none:      break;
    }
    return "about 17-34 GB";
}

std::string getting_ready_text(model_kind m) {
    return "Getting the AI model ready. The first start downloads it (" + model_download_size(m) +
           ") and can take a long time; later starts take a minute or two.";
}

std::string loading_text() {
    return std::string("Loading the AI model into memory") + ELLIPSIS + " (this can take a minute or two)";
}

std::string startup_notices::progress(uint64_t done, uint64_t total) {
    saw_progress_ = true;
    return download_text(done, total);
}

void startup_notices::download_over() {
    over_ = true;
}

std::string startup_notices::loading_line() {
    if (loading_) {
        return "";
    }
    loading_ = true;
    return loading_text();
}

void startup_notices::listening() {
    up_ = true;
}

std::string startup_notices::tick(int64_t elapsed_ms) {
    // anything the server already told us says more than the timer: the download is visible, or over,
    // or the model is loading (a cached start), or it is up
    if (wait_shown_ || saw_progress_ || over_ || loading_ || up_ || elapsed_ms < WAIT_NOTICE_MS) {
        return "";
    }
    wait_shown_ = true;
    return getting_ready_text(model);
}

//
// GPU list: the output of `llama-server --list-devices`
//

static bool parse_u64(const std::string & s, uint64_t & out) {
    if (s.empty() || s.size() > 20) {
        return false;
    }
    uint64_t v = 0;
    for (char c : s) {
        if (!std::isdigit((unsigned char) c)) {
            return false;
        }
        v = v * 10 + (uint64_t) (c - '0');
    }
    out = v;
    return true;
}

// "CUDA0" -> "CUDA", "Vulkan12" -> "Vulkan"; "" for anything else (CPU, BLAS, RPC, ...)
static std::string gpu_backend_of(const std::string & dev_name) {
    size_t digits = dev_name.size();
    while (digits > 0 && std::isdigit((unsigned char) dev_name[digits - 1])) {
        --digits;
    }
    if (digits == dev_name.size()) {
        return ""; // no index
    }
    const std::string backend = dev_name.substr(0, digits);
    return backend == "CUDA" || backend == "Vulkan" ? backend : "";
}

// common/arg.cpp appends this to an integrated GPU's --list-devices line (ggml type IGPU)
static const char * IGPU_MARKER = " [integrated]";

static bool ends_with(const std::string & s, const std::string & suffix) {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

std::vector<std::string> integrated_devices(const std::vector<std::string> & lines) {
    // fallback: the Vulkan backend's own device list, "ggml_vulkan: <n> = <name> (<driver>) | uma: <0|1> | ..."
    // (logged at DEBUG level, so only present with verbose logging)
    std::set<std::string> uma;
    for (const auto & l : lines) {
        const size_t at = l.find("ggml_vulkan: ");
        const size_t eq = l.find(" = ", at == std::string::npos ? 0 : at);
        if (at == std::string::npos || eq == std::string::npos || !contains(l, "| uma: 1")) {
            continue;
        }
        const std::string idx = trim(l.substr(at + 13, eq - (at + 13)));
        uint64_t n = 0;
        if (parse_u64(idx, n)) {
            uma.insert("Vulkan" + idx);
        }
    }

    std::vector<std::string> names;
    bool in_list = false;
    for (const auto & raw : lines) {
        const std::string l = trim(raw);
        if (l == "Available devices:") {
            in_list = true;
            continue;
        }
        const size_t colon = l.find(": ");
        if (!in_list || colon == std::string::npos) {
            continue;
        }
        const std::string name = l.substr(0, colon);
        if ((ends_with(l, IGPU_MARKER) || uma.count(name)) &&
            std::find(names.begin(), names.end(), name) == names.end()) {
            names.push_back(name);
        }
    }
    return names;
}

std::vector<hw_info::gpu> parse_list_devices(const std::vector<std::string> & lines) {
    // integrated GPUs report the system RAM as their memory: never a candidate for the GPU plan
    const std::vector<std::string> igpus = integrated_devices(lines);
    const std::set<std::string>    integrated(igpus.begin(), igpus.end());

    std::vector<hw_info::gpu> gpus;
    bool in_list = false;
    for (const auto & raw : lines) {
        const std::string l = trim(raw);
        if (l == "Available devices:") {
            in_list = true;
            continue;
        }
        if (!in_list) {
            continue;
        }
        // "<name>: <description> (<total> MiB, <free> MiB free)"
        const size_t colon = l.find(": ");
        const size_t mem   = l.rfind(" (");
        if (colon == std::string::npos || mem == std::string::npos || mem < colon || l.back() != ')') {
            continue;
        }
        hw_info::gpu g;
        g.dev_name    = l.substr(0, colon);
        g.backend     = gpu_backend_of(g.dev_name);
        g.description = trim(l.substr(colon + 2, mem - (colon + 2)));
        if (g.backend.empty() || integrated.count(g.dev_name)) {
            continue;
        }
        const std::string inner = l.substr(mem + 2, l.size() - 1 - (mem + 2)); // "<total> MiB, <free> MiB free"
        const size_t comma = inner.find(" MiB, ");
        if (comma == std::string::npos || inner.size() < 9 || inner.compare(inner.size() - 9, 9, " MiB free") != 0) {
            continue;
        }
        uint64_t total_mib = 0;
        uint64_t free_mib  = 0;
        if (!parse_u64(inner.substr(0, comma), total_mib) ||
            !parse_u64(inner.substr(comma + 6, inner.size() - 9 - (comma + 6)), free_mib)) {
            continue;
        }
        g.vram_total = total_mib * MiB;
        g.vram_free  = free_mib * MiB;
        gpus.push_back(g);
    }
    return gpus;
}

// a real device row (common/arg.cpp common_print_available_devices): "<name>: <description> (<total>
// MiB, <free> MiB free)", optionally ending " [integrated]". stricter than a bare "contains ': '" so a
// stray verbose-logging line that happens to contain ": " (but isn't this shape) is never mistaken for
// the end of the list, shortening the N10 wait prematurely
static bool looks_like_device_row(const std::string & l) {
    std::string tail = l;
    if (ends_with(tail, IGPU_MARKER)) {
        tail.resize(tail.size() - std::string(IGPU_MARKER).size());
    }
    const size_t colon = tail.find(": ");
    const size_t mem    = tail.rfind(" (");
    return colon != std::string::npos && mem != std::string::npos && mem > colon && ends_with(tail, " MiB free)");
}

bool list_devices_complete(const std::vector<std::string> & lines, const std::string & pending) {
    if (!pending.empty()) {
        return false; // a line is still being written; its row (or a later one) isn't in `lines` yet
    }
    bool in_list = false;
    bool saw_row = false;
    for (const auto & raw : lines) {
        const std::string l = trim(raw);
        if (l == "Available devices:") {
            in_list = true; // common_print_available_devices always prints this first
            saw_row = false;
            continue;
        }
        if (in_list && (l == "(none)" || looks_like_device_row(l))) {
            saw_row = true; // a device row, or "(none)" when there is no GPU: either ends the list
        }
    }
    return in_list && saw_row;
}

int physical_cores_from_cpuinfo(const std::string & cpuinfo, int logical) {
    std::set<std::pair<std::string, std::string>> cores; // (physical id, core id)
    std::string phys;
    std::string core;
    int siblings  = 0;
    int cpu_cores = 0;

    auto end_block = [&]() {
        if (!core.empty()) {
            cores.emplace(phys, core);
        }
        phys.clear();
        core.clear();
    };

    size_t start = 0;
    while (start <= cpuinfo.size()) {
        size_t nl = cpuinfo.find('\n', start);
        if (nl == std::string::npos) {
            nl = cpuinfo.size();
        }
        const std::string line = cpuinfo.substr(start, nl - start);
        start = nl + 1;

        const size_t colon = line.find(':');
        if (trim(line).empty()) {
            end_block(); // a blank line ends one processor's block
            continue;
        }
        if (colon == std::string::npos) {
            continue;
        }
        const std::string key   = trim(line.substr(0, colon));
        const std::string value = trim(line.substr(colon + 1));
        if (key == "physical id") {
            phys = value;
        } else if (key == "core id") {
            core = value;
        } else if (key == "siblings" && siblings == 0) {
            siblings = std::atoi(value.c_str());
        } else if (key == "cpu cores" && cpu_cores == 0) {
            cpu_cores = std::atoi(value.c_str());
        }
    }
    end_block();

    if (!cores.empty()) {
        return (int) cores.size();
    }
    if (siblings > 0 && cpu_cores > 0 && logical > 0) {
        return std::max(1, logical * cpu_cores / siblings);
    }
    return 0;
}

void detect_perf_cores(const std::vector<cpu_core_class> & cores, int & perf_cores, std::string & perf_core_mask) {
    perf_cores = 0;
    perf_core_mask.clear();
    if (cores.empty()) {
        return; // topology unknown: nothing to report
    }

    int  max_class = cores.front().efficiency_class;
    int  min_class = cores.front().efficiency_class;
    bool over_64   = false;
    for (const auto & c : cores) {
        max_class = std::max(max_class, c.efficiency_class);
        min_class = std::min(min_class, c.efficiency_class);
        for (int id : c.logical_cpus) {
            if (id < 0 || id >= 64) {
                over_64 = true;
            }
        }
    }
    if (max_class == min_class) {
        return; // every core reports the same class: no hybrid split
    }

    int      count = 0;
    uint64_t mask  = 0;
    for (const auto & c : cores) {
        if (c.efficiency_class != max_class) {
            continue;
        }
        ++count;
        for (int id : c.logical_cpus) {
            if (id >= 0 && id < 64) {
                mask |= (1ull << id);
            }
        }
    }
    perf_cores = count;
    if (!over_64) {
        char buf[20];
        snprintf(buf, sizeof(buf), "0x%llx", (unsigned long long) mask);
        perf_core_mask = buf;
    }
}

std::vector<cpu_core_class> group_linux_cpus(const std::vector<linux_cpu_info> & cpus) {
    // (package_id, core_id) -> index into `out`: groups every HT sibling into the one physical core it
    // belongs to, in first-seen order
    std::map<std::pair<int, int>, size_t> index;
    std::vector<cpu_core_class>           out;
    for (const auto & c : cpus) {
        const auto key = std::make_pair(c.package_id, c.core_id);
        const auto it  = index.find(key);
        if (it == index.end()) {
            index.emplace(key, out.size());
            cpu_core_class rec;
            rec.efficiency_class = c.capacity; // real siblings always agree; the first one wins either way
            rec.logical_cpus.push_back(c.cpu);
            out.push_back(rec);
        } else {
            out[it->second].logical_cpus.push_back(c.cpu);
        }
    }
    return out;
}

bool apply_threads_override(launch_plan & p, const std::string & value, std::string & error) {
    uint64_t n = 0;
    if (!parse_u64(value, n) || n < 1 || n > 256) {
        error = "--threads needs a whole number from 1 to 256.";
        return false;
    }
    p.threads = (int) n;
    p.threads_batch = 0;
    p.cpu_mask_batch.clear();
    return true;
}

//
// console text
//

std::string summary_line(const hw_info & hw, const launch_plan & p) {
    // the GPU in use; for a CPU plan the biggest GPU found, so people see it was noticed
    const hw_info::gpu * g = nullptr;
    for (const auto & cand : hw.gpus) {
        if (p.model == model_kind::cherry) {
            if (cand.dev_name == p.device) {
                g = &cand;
            }
        } else if (g == nullptr || cand.vram_total > g->vram_total) {
            g = &cand;
        }
    }

    std::string s = "Found: ";
    if (g != nullptr) {
        s += (g->description.empty() ? g->dev_name : g->description) + " " + gb_rounded(g->vram_total) + ", ";
    }
    s += gb_rounded(hw.ram_bytes) + " RAM, " + std::to_string(physical_cores(hw)) + " cores";
    if (p.model != model_kind::none) {
        s += std::string(" ") + ARROW + " " + model_name(p.model) + " on " + p.backend;
    }
    return s;
}

// one decimal place, "failed" for a negative value (--benchmark's per-run rows and median)
static std::string tok_s_text(double v) {
    if (v < 0) {
        return "failed";
    }
    char buf[32];
    snprintf(buf, sizeof(buf), "%.2f tokens per second", v);
    return buf;
}

// the median of the non-negative entries (failed runs, < 0, are left out); "no successful runs" when
// every run failed
static std::string median_tok_s_text(const std::vector<double> & tok_s) {
    std::vector<double> good;
    for (double v : tok_s) {
        if (v >= 0) {
            good.push_back(v);
        }
    }
    if (good.empty()) {
        return "no successful runs";
    }
    std::sort(good.begin(), good.end());
    const size_t n = good.size();
    const double median = (n % 2 == 1) ? good[n / 2] : (good[n / 2 - 1] + good[n / 2]) / 2.0;
    return tok_s_text(median);
}

std::string benchmark_report_text(const hw_info & hw, const launch_plan & p, const std::vector<double> & tok_s,
                                   const std::string & memory_line) {
    // the GPU in use, the same way summary_line() picks it
    const hw_info::gpu * g = nullptr;
    for (const auto & cand : hw.gpus) {
        if (p.model == model_kind::cherry) {
            if (cand.dev_name == p.device) {
                g = &cand;
            }
        } else if (g == nullptr || cand.vram_total > g->vram_total) {
            g = &cand;
        }
    }

    std::string s;
    s += "aidevgen benchmark report\n";
    s += "Cores: " + std::to_string(physical_cores(hw)) + " physical, " + std::to_string(hw.perf_cores) +
         " P-cores\n";
    s += "RAM: " + gb_rounded(hw.ram_bytes) + "\n";
    s += "GPU: " + std::string(g != nullptr ? (g->description.empty() ? g->dev_name : g->description) : "none") +
         "\n";
    s += "Model: " + model_name(p.model) + "\n";
    s += "Backend: " + p.backend + "\n";
    s += "Threads: " + std::to_string(p.threads) + "\n";
    s += "Batch threads: " + std::to_string(p.threads_batch) + "\n";
    s += "Cache: " + std::to_string(p.moe_cache_mib) + " MiB\n";
    s += "Prompt cache: " + std::to_string(p.prompt_cache_mib) + " MiB\n";
    s += std::string("Low-RAM mode: ") + (p.low_ram ? "yes" : "no") + "\n";
    s += "Memory: " + (memory_line.empty() ? std::string("unknown") : memory_line) + "\n";
    for (size_t i = 0; i < tok_s.size(); ++i) {
        s += "Run " + std::to_string(i + 1) + ": " + tok_s_text(tok_s[i]) + "\n";
    }
    s += "Median: " + median_tok_s_text(tok_s) + "\n";
    return s;
}

std::string help_text() {
    return
        "aidevgen runs the Qwen4-35B-A3B AI model on this computer and opens a chat page in your browser.\n"
        "\n"
        "Usage: double-click aidevgen (or run it with no options). Keep its window open while you chat;\n"
        "close the window to stop the AI.\n"
        "\n"
        "Options:\n"
        "  --help              show this text and exit\n"
        "  --force <plan>      skip the automatic choice (for testing); <plan> is one of\n"
        "                      cpu-kiwi, cpu-mango, cpu-lowram, cuda-cherry, vulkan-cherry\n"
        "  --redetect          same as no options (the hardware is checked on every start)\n"
        "  --threads N         use N reply threads instead of the automatic count (a whole number from\n"
        "                      1 to 256); also turns off the automatic prompt-reading speedup on hybrid\n"
        "                      Intel processors\n"
        "  --benchmark         run a few test prompts and write a speed report, then exit (no chat)\n"
        "  --exact             identical output every time, at the cost of some speed (NVIDIA cards\n"
        "                      always run this way; elsewhere the default is a fast mode with a\n"
        "                      small, measured quality cost)\n"
        "\n"
        "How aidevgen chooses (first row that fits wins):\n"
        "  1. NVIDIA graphics card (CUDA) with at least 8 GB of video memory, and at least 24 GB of RAM\n"
        "     -> Cherry on the graphics card (CUDA)\n"
        "  2. Any other graphics card that works with Vulkan, with at least 8 GB of video memory,\n"
        "     and at least 24 GB of RAM -> Cherry on the graphics card (Vulkan)\n"
        "  3. At least 40 GB of RAM -> Mango on the processor (CPU)\n"
        "  4. At least 26 GB of RAM -> Kiwi on the processor (CPU)\n"
        "  5. At least 16 GB of RAM -> Kiwi on the processor, in low-memory mode\n"
        "  6. Less than that: aidevgen says what is missing and stops.\n"
        "\n"
        "Models (downloaded on first start, then reused):\n"
        "  Cherry  " + hf_repo(model_kind::cherry) + "  " + model_download_size(model_kind::cherry) +
        " download; graphics card with 8 GB+ video memory, and 24 GB+ RAM\n"
        "  Mango   " + hf_repo(model_kind::mango)  + "       " + model_download_size(model_kind::mango) +
        " download; 40 GB+ RAM\n"
        "  Kiwi    " + hf_repo(model_kind::kiwi)   + "   " + model_download_size(model_kind::kiwi) +
        " download; 26 GB+ RAM\n"
        "\n"
        "The chat opens at http://127.0.0.1:8080 (or the next free port up to 8089).\n"
        "Everything the AI engine prints is saved in aidevgen-log.txt next to aidevgen.\n"
        "\n"
        "For automated tests: with the environment variable AIDEVGEN_NO_BROWSER=1 set, aidevgen starts\n"
        "everything but does not open the browser.\n";
}

static bool any_line_has(const std::vector<std::string> & lines, std::initializer_list<const char *> needles) {
    for (const auto & l : lines) {
        const std::string low = to_lower(l);
        for (const char * n : needles) {
            if (contains(low, n)) {
                return true;
            }
        }
    }
    return false;
}

model_drive locate_model_drive(const std::function<std::string(const char *)> & getenv) {
    // the order of common/hf-cache.cpp get_cache_directory(); USERPROFILE is its home on Windows, HOME elsewhere
    static const char * vars[] = {
        "LLAMA_CACHE", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_HOME", "XDG_CACHE_HOME", "USERPROFILE", "HOME",
    };
    for (const char * var : vars) {
        const std::string path = getenv(var);
        if (path.empty()) {
            continue;
        }
        model_drive d;
        if (path.size() >= 2 && std::isalpha((unsigned char) path[0]) && path[1] == ':') {
            d.letter = std::string(1, (char) std::toupper((unsigned char) path[0])) + ":";
        } else {
            d.home = std::string(var) == "USERPROFILE" || std::string(var) == "HOME";
        }
        return d;
    }
    model_drive d;
    d.home = true; // llama-server falls back to the user's home folder
    return d;
}

std::string disk_full_message(const model_drive & drive) {
    // 40 GB: the largest model (Mango, 34.1 GB) plus room for the partial file while it downloads
    const char * what_to_do = " is full or can't be written to. Free up at least 40 GB there and open aidevgen again.";
    if (!drive.letter.empty()) {
        return "The drive where the AI model is saved (" + drive.letter + ")" + what_to_do;
    }
    if (drive.home) {
        return std::string("Your home folder's drive, where the AI model is saved,") + what_to_do;
    }
    return std::string("The drive where the AI model is saved") + what_to_do;
}

disk_kind disk_kind_from_sysfs(const std::string & rotational, const std::string & removable,
                                const std::string & device_path) {
    const std::string rot = trim(rotational);
    if (rot == "1") {
        return disk_kind::hdd; // a spinning disk is slow even over USB, so this wins outright
    }
    if (rot != "0") {
        return disk_kind::unknown; // missing/unreadable/garbage: fail open
    }
    if (contains(device_path, "/usb")) {
        return disk_kind::removable;
    }
    const std::string rem = trim(removable);
    if (rem == "1") {
        return disk_kind::removable;
    }
    if (rem == "0") {
        return disk_kind::ssd;
    }
    return disk_kind::unknown; // removable missing/unreadable/garbage, and no "/usb" in the path either
}

std::string disk_warning_sentence(disk_kind d) {
    if (d == disk_kind::hdd || d == disk_kind::removable) {
        return "This PC keeps the AI model on a hard disk or USB drive, not a solid-state drive, so each "
               "reply could take several minutes.";
    }
    return ""; // ssd, unknown: fail open, keep today's wording
}

std::string refusal_text(uint64_t visible_bytes, uint64_t installed_bytes) {
    if (visible_bytes < REFUSAL_VISIBLE_RAM_MAX && installed_bytes >= REFUSAL_INSTALLED_RAM_MIN) {
        return "This PC shows " + gb_rounded(visible_bytes) + " of memory to Windows, but " +
               gb_rounded(installed_bytes) + " is installed. Some of it may be reserved for the built-in "
               "graphics. If your BIOS has a setting for shared graphics memory (UMA Frame Buffer, DVMT or "
               "Shared Memory), lowering it leaves more for the AI.";
    }
    // ram_below()'s own escape threshold must be the real cutoff this PC failed to
    // reach (REFUSAL_VISIBLE_RAM_MAX, same constant as LOWRAM_MIN_RAM), not the "16 GB" wording value -
    // otherwise a PC at e.g. 14.5 GiB rounds to the literal "15 GB" instead of escaping to one decimal
    return "This PC doesn't have enough memory to run this AI model. It needs at least 16 GB of RAM; this "
           "PC has " + ram_below(visible_bytes, REFUSAL_VISIBLE_RAM_MAX) + ".";
}

// why llama-server stopped, from its exit code and E-level lines; the checks run in this order
enum class exit_reason { files_missing, disk, download, memory, port, other };

static exit_reason classify_exit(long long exit_code, const std::vector<std::string> & error_lines) {
    // Windows STATUS_DLL_NOT_FOUND: a file of the zip is missing next to llama-server
    if (exit_code == 0xC0000135ll) {
        return exit_reason::files_missing;
    }
    // before the download check: a full (or unwritable) drive also ends in "download failed". the write
    // error can also be a read-only folder or an antivirus lock, which the sentence allows for
    if (any_line_has(error_lines, { "error writing to file", "no space left on device", "not enough space on the disk" })) {
        return exit_reason::disk;
    }
    // only the lines llama-server prints when the download is what stopped it (tools/server/server.cpp,
    // common/download.cpp): an offline start with a cached model logs harmless "HTTPLIB failed" lines,
    // and one failed attempt ("download failed: ... (status: N)") may be followed by a good retry
    if (any_line_has(error_lines, { "failed to download model", "failed to fetch model metadata",
                                    "download failed after", "download failed for model" })) {
        return exit_reason::download;
    }
    if (any_line_has(error_lines, { "out of memory", "failed to allocate", "unable to allocate", "bad_alloc",
                                    "outofdevicememory", "outofhostmemory" })) {
        return exit_reason::memory;
    }
    if (any_line_has(error_lines, { "couldn't bind", "address already in use" })) {
        return exit_reason::port;
    }
    return exit_reason::other;
}

std::string exit_message(long long exit_code, const std::vector<std::string> & error_lines, bool log_in_app_folder,
                         const model_drive & drive) {
    switch (classify_exit(exit_code, error_lines)) {
        case exit_reason::files_missing:
            return "Some files aidevgen needs are missing from its folder. "
                   "Extract the whole zip again into a new folder and open aidevgen from there.";
        case exit_reason::disk:
            return disk_full_message(drive);
        case exit_reason::download:
            return "The AI model couldn't be downloaded. "
                   "Check that this PC is connected to the internet, then close this window and open aidevgen again.";
        case exit_reason::memory:
            return "The AI model didn't fit in this PC's free memory. "
                   "Close other programs (especially games and other AI apps), then open aidevgen again.";
        case exit_reason::port:
            return "Another program took the chat port while aidevgen was starting. "
                   "Close this window and open aidevgen again.";
        case exit_reason::other:
            break;
    }
    return std::string("The AI engine stopped unexpectedly. Close this window and open aidevgen again; if it keeps "
                       "happening, the details are in aidevgen-log.txt in ") +
           (log_in_app_folder ? "the aidevgen folder." : "your temp folder.");
}

bool should_retry_on_cpu(long long exit_code, const std::vector<std::string> & error_lines) {
    if (exit_code == 0) {
        return false;
    }
    // out of (video) memory, a GPU error or a driver crash: the processor may still run it. a download, a
    // full drive, a taken port or missing files would fail the same way on the processor
    const exit_reason r = classify_exit(exit_code, error_lines);
    return r == exit_reason::memory || r == exit_reason::other;
}

std::string port_busy_message() {
    return "Ports 8080 to 8089 are all in use by other programs. "
           "Close other AI chat or web-server programs, then open aidevgen again.";
}

std::string missing_server_message(bool windows) {
    if (windows) {
        return std::string("This folder is incomplete. Right-click the downloaded zip ") + ARROW +
               " Extract All, then open aidevgen in the extracted folder.";
    }
    return "This folder is incomplete. Extract the whole downloaded archive, then open aidevgen in the extracted folder.";
}

std::string start_failed_message() {
    return "aidevgen couldn't start " + server_exe_name() + ". "
           "Check that your antivirus didn't block or remove it, then open aidevgen again.";
}

std::string unknown_option_message() {
    // the argument is not echoed: a file dropped on aidevgen arrives as its full path
    return "aidevgen doesn't open files or take that option. Just double-click aidevgen on its own to start it "
           "(run aidevgen --help to see the options).";
}

std::string already_running_message() {
    return "aidevgen is already running in another window. Use that window, or close it first and start again.";
}

std::string already_running_opening_text() {
    return std::string("aidevgen is already running ") + EM_DASH + " opening the chat again.";
}

int parse_port_file(const std::string & text) {
    const std::string t = trim(text);
    uint64_t port = 0;
    if (!parse_u64(t, port) || port < (uint64_t) PORT_FIRST || port > (uint64_t) PORT_LAST) {
        return -1;
    }
    return (int) port;
}

int parse_http_status(const std::string & response_head) {
    // "HTTP/1.1 200 OK"
    if (response_head.rfind("HTTP/", 0) != 0) {
        return -1;
    }
    const size_t sp = response_head.find(' ');
    if (sp == std::string::npos || sp + 4 > response_head.size()) {
        return -1;
    }
    uint64_t code = 0;
    if (!parse_u64(response_head.substr(sp + 1, 3), code)) {
        return -1;
    }
    return (int) code;
}

//
// Linux: started from a file manager, no terminal
//

const char * terminal_guard_var() {
    return "AIDEVGEN_IN_TERMINAL";
}

bool should_relaunch_in_terminal(bool stdin_tty, bool stdout_tty, const std::function<std::string(const char *)> & getenv) {
    if (stdin_tty || stdout_tty) {
        return false; // a terminal is there (or a terminal user is redirecting the output)
    }
    if (!getenv(terminal_guard_var()).empty()) {
        return false; // already the re-launched copy: never loop
    }
    return !getenv("DISPLAY").empty() || !getenv("WAYLAND_DISPLAY").empty();
}

std::string shell_quote(const std::string & s) {
    std::string out = "'";
    for (char c : s) {
        if (c == '\'') {
            out += "'\\''"; // end quoting, an escaped literal ', resume quoting
        } else {
            out += c;
        }
    }
    out += "'";
    return out;
}

std::vector<std::vector<std::string>> terminal_commands(const std::string & self_exe, const std::vector<std::string> & args) {
    // the concrete emulators first, each by its own documented -e/-x/-- contract: the command after the
    // flag is exec'd as separate argv elements, with no shell re-parsing, so a path with spaces, "'",
    // "(1)" or "$" survives unchanged -
    //   gnome-terminal: "--" ends option parsing, the remainder is the argv to run
    //   konsole, xterm:  "-e" "must be the last option"; everything after it is the command and its argv
    //   xfce4-terminal:  "-x, --execute" "execute the remainder of the command line inside the terminal"
    static const std::vector<std::vector<std::string>> argv_safe_emulators = {
        { "gnome-terminal", "--" },
        { "konsole", "-e" },
        { "xfce4-terminal", "-x" },
        { "xterm", "-e" },
    };
    std::vector<std::vector<std::string>> cmds;
    for (const auto & e : argv_safe_emulators) {
        std::vector<std::string> cmd = e;
        cmd.push_back(self_exe);
        cmd.insert(cmd.end(), args.begin(), args.end());
        cmds.push_back(cmd);
    }
    // x-terminal-emulator last: Debian/Ubuntu's generic alternative can be a symlink to a wrapper script
    // (e.g. gnome-terminal.wrapper) whose "-e" joins the remaining argv elements with spaces and re-parses
    // the result as one shell command line (`sh -c "$joined"`) - splitting a path with spaces into several
    // words. passing the whole command as a single, already shell-quoted string survives that join and
    // re-parse unchanged, however the wrapper (or a real terminal behind the same name) implements it.
    // round 1: this whole function is now only the fallback for when the relaunch script below can't be
    // written (see terminal_script_commands) - kept as-is, and still directly used by that fallback
    std::vector<std::string> quoted_argv = { self_exe };
    quoted_argv.insert(quoted_argv.end(), args.begin(), args.end());
    std::string quoted_cmd;
    for (size_t i = 0; i < quoted_argv.size(); ++i) {
        if (i > 0) {
            quoted_cmd += " ";
        }
        quoted_cmd += shell_quote(quoted_argv[i]);
    }
    cmds.push_back({ "x-terminal-emulator", "-e", quoted_cmd });
    return cmds;
}

// round 1 redesign: instead of relying on each emulator's own -e/-x/-- contract (terminal_commands above),
// write a tiny shell script that does the real relaunch, and hand every emulator the exact same two plain
// ASCII tokens, "sh" and the script's path. Neither token ever needs quoting, so it makes no difference
// whether an emulator's flag takes them as separate argv elements or joins-and-re-splits them as one shell
// string (the Debian/Ubuntu x-terminal-emulator wrapper bug this whole thing started from) - both read the
// same two words either way. the real path and arguments, which can contain anything, never reach the
// emulator at all; they are shell_quote()'d once into the script itself, which a real POSIX sh always
// parses correctly
std::string relaunch_script_text(const std::string & self_exe, const std::vector<std::string> & args) {
    std::string s = "#!/bin/sh\n";
    s += "rm -f -- \"$0\"\n"; // never leave the script behind, whether or not exec below succeeds
    s += "exec " + shell_quote(self_exe);
    for (const auto & a : args) {
        s += " " + shell_quote(a);
    }
    s += "\n";
    return s;
}

// true only if every character of `path` is always one plain shell word, unquoted, on any POSIX sh -
// letters, digits, '/', '.', '_', '-'. the script's path is the one thing that still reaches the emulator
// directly (as the literal token after "sh"), so it must survive even a join-then-resplit-on-whitespace
// wrapper without quoting: no space, no shell metacharacter, nothing non-ASCII
bool is_safe_relaunch_path(const std::string & path) {
    if (path.empty()) {
        return false;
    }
    for (unsigned char c : path) {
        const bool ok = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') ||
                        c == '/' || c == '.' || c == '_' || c == '-';
        if (!ok) {
            return false;
        }
    }
    return true;
}

std::vector<std::string> relaunch_script_dirs(const std::function<std::string(const char *)> & getenv) {
    std::vector<std::string> dirs = { "/tmp" };
    const std::string xdg = getenv("XDG_RUNTIME_DIR");
    if (!xdg.empty()) {
        dirs.push_back(xdg);
    }
    const std::string home = getenv("HOME");
    if (!home.empty()) {
        dirs.push_back(home);
    }
    return dirs;
}

std::string relaunch_script_name(long pid) {
    return "aidevgen-relaunch-" + std::to_string(pid) + ".sh";
}

std::vector<std::vector<std::string>> terminal_script_commands(const std::string & script_path) {
    // same emulator list and order as the original bug report (x-terminal-emulator tried first again): it
    // no longer matters which one goes first, since every one of them gets the identical, quoting-proof
    // "<flag> sh <script_path>" tokens
    static const std::vector<std::vector<std::string>> emulators = {
        { "x-terminal-emulator", "-e" },
        { "gnome-terminal", "--" },
        { "konsole", "-e" },
        { "xfce4-terminal", "-x" },
        { "xterm", "-e" },
    };
    std::vector<std::vector<std::string>> cmds;
    for (const auto & e : emulators) {
        std::vector<std::string> cmd = e;
        cmd.push_back("sh");
        cmd.push_back(script_path);
        cmds.push_back(cmd);
    }
    return cmds;
}

std::string no_terminal_message() {
    return "aidevgen needs a terminal window to show its progress. Open a terminal in this folder and run ./aidevgen";
}

std::vector<std::vector<std::string>> notify_commands(const std::string & message) {
    return {
        { "notify-send", "aidevgen", message },
        { "zenity", "--error", "--title=aidevgen", "--text=" + message },
    };
}

//
// SHA-256 (FIPS 180-4)
//

static const uint32_t SHA256_K[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
};

static uint32_t rotr(uint32_t x, int n) {
    return (x >> n) | (x << (32 - n));
}

sha256_stream::sha256_stream() {
    static const uint32_t init[8] = {
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    };
    for (int i = 0; i < 8; ++i) {
        h_[i] = init[i];
    }
}

void sha256_stream::block(const unsigned char * p) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = ((uint32_t) p[4 * i] << 24) | ((uint32_t) p[4 * i + 1] << 16) | ((uint32_t) p[4 * i + 2] << 8) |
               (uint32_t) p[4 * i + 3];
    }
    for (int i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h_[0];
    uint32_t b = h_[1];
    uint32_t c = h_[2];
    uint32_t d = h_[3];
    uint32_t e = h_[4];
    uint32_t f = h_[5];
    uint32_t g = h_[6];
    uint32_t h = h_[7];
    for (int i = 0; i < 64; ++i) {
        const uint32_t S1  = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
        const uint32_t ch  = (e & f) ^ (~e & g);
        const uint32_t t1  = h + S1 + ch + SHA256_K[i] + w[i];
        const uint32_t S0  = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t t2  = S0 + maj;
        h = g;
        g = f;
        f = e;
        e = d + t1;
        d = c;
        c = b;
        b = a;
        a = t1 + t2;
    }
    h_[0] += a;
    h_[1] += b;
    h_[2] += c;
    h_[3] += d;
    h_[4] += e;
    h_[5] += f;
    h_[6] += g;
    h_[7] += h;
}

void sha256_stream::update(const void * data, size_t len) {
    const unsigned char * p = static_cast<const unsigned char *>(data);
    total_ += len;
    while (len > 0) {
        if (buf_len_ == 0 && len >= 64) {
            block(p);
            p += 64;
            len -= 64;
            continue;
        }
        const size_t n = std::min(len, (size_t) 64 - buf_len_);
        for (size_t i = 0; i < n; ++i) {
            buf_[buf_len_ + i] = p[i];
        }
        buf_len_ += n;
        p += n;
        len -= n;
        if (buf_len_ == 64) {
            block(buf_);
            buf_len_ = 0;
        }
    }
}

std::string sha256_stream::hex() {
    const uint64_t      bits = total_ * 8; // the message length, before the padding below adds to total_
    const unsigned char pad  = 0x80;
    update(&pad, 1);
    const unsigned char zero = 0;
    while (buf_len_ != 56) {
        update(&zero, 1);
    }
    unsigned char len_be[8];
    for (int i = 0; i < 8; ++i) {
        len_be[i] = (unsigned char) (bits >> (56 - 8 * i));
    }
    update(len_be, 8);
    static const char digits[] = "0123456789abcdef";
    std::string out;
    for (int i = 0; i < 8; ++i) {
        for (int j = 28; j >= 0; j -= 4) {
            out += digits[(h_[i] >> j) & 0xf];
        }
    }
    return out;
}

std::string sha256_hex(const std::string & data) {
    sha256_stream s;
    s.update(data.data(), data.size());
    return s.hex();
}

std::string checking_text() {
    return std::string("Checking this PC's hardware") + ELLIPSIS + " (the first start can take a minute or two)";
}

std::string still_checking_gpu_text() {
    return "Still checking the graphics card (the first start after unzipping can take a minute)" +
           std::string(ELLIPSIS);
}
