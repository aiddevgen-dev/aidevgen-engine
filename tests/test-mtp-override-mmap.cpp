// aidevgenengine: "mtpoverride" piece, the case that test-mtp-override.cpp cannot cover: the model's own
// tensors lie in a read-only file mapping. Writes a tiny model with one MTP block and a companion file with
// other values for that block, loads the model with each load mode, applies the companion file and saves the
// result: the MTP block must have the companion's bytes and every other tensor the model's own bytes. Uses only
// the public API, so it also builds against a shared llama library on Windows. Before the fix the mmap modes
// crashed here (0xc0000005 / SIGSEGV). A companion file that cannot be read completely must leave every tensor of
// the model as it was, never a head that is half its own and half the companion's.
#include "testing.h"

#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "llama.h"

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace {

constexpr int64_t n_embd   = 64;
constexpr int64_t n_head   = 2;
constexpr int64_t n_ff     = 96;
constexpr int64_t n_expert = 4;
constexpr int64_t n_vocab  = 128;

const std::string mtp_prefix = "blk.1."; // block 0 is the trunk, block 1 the MTP block

using tensor_bytes = std::map<std::string, std::vector<uint8_t>>;

struct temporary_file {
    std::filesystem::path path;

    explicit temporary_file(const std::string & name) {
        const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
        path = std::filesystem::temp_directory_path() / ("test-mtp-override-mmap-" + std::to_string(now) + "-" + name + ".gguf");
    }

    ~temporary_file() {
        std::error_code error;
        std::filesystem::remove(path, error);
    }
};

// the tensors of the smallest architecture with experts and an MTP block
std::vector<std::pair<std::string, std::vector<int64_t>>> model_tensors() {
    std::vector<std::pair<std::string, std::vector<int64_t>>> res = {
        { "token_embd.weight",  { n_embd, n_vocab } },
        { "output_norm.weight", { n_embd } },
        { "output.weight",      { n_embd, n_vocab } },
    };
    for (int il = 0; il < 2; ++il) {
        const std::string blk = "blk." + std::to_string(il) + ".";
        res.push_back({ blk + "attn_norm.weight",     { n_embd } });
        res.push_back({ blk + "attn_q.weight",        { n_embd, n_embd } });
        res.push_back({ blk + "attn_k.weight",        { n_embd, n_embd } });
        res.push_back({ blk + "attn_v.weight",        { n_embd, n_embd } });
        res.push_back({ blk + "attn_output.weight",   { n_embd, n_embd } });
        res.push_back({ blk + "attn_k_norm.weight",   { n_embd/n_head } });
        res.push_back({ blk + "attn_q_norm.weight",   { n_embd/n_head } });
        res.push_back({ blk + "ffn_norm.weight",      { n_embd } });
        res.push_back({ blk + "ffn_gate_inp.weight",  { n_embd, n_expert } });
        res.push_back({ blk + "ffn_gate_exps.weight", { n_embd, n_ff, n_expert } });
        res.push_back({ blk + "ffn_down_exps.weight", { n_ff, n_embd, n_expert } });
        res.push_back({ blk + "ffn_up_exps.weight",   { n_embd, n_ff, n_expert } });
    }
    res.push_back({ mtp_prefix + "nextn.eh_proj.weight",          { 2*n_embd, n_embd } });
    res.push_back({ mtp_prefix + "nextn.enorm.weight",            { n_embd } });
    res.push_back({ mtp_prefix + "nextn.hnorm.weight",            { n_embd } });
    res.push_back({ mtp_prefix + "nextn.shared_head_norm.weight", { n_embd } });
    return res;
}

void write_gguf(const std::filesystem::path & path, bool companion, float base) {
    ggml_init_params params = {
        /*.mem_size   =*/ 16*1024*1024,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ false,
    };
    ggml_context_ptr ctx  { ggml_init(params) };
    gguf_context_ptr gctx { gguf_init_empty() };

    if (!companion) {
        gguf_set_val_str(gctx.get(), "general.architecture",                    "mellum");
        gguf_set_val_u32(gctx.get(), "mellum.context_length",                   64);
        gguf_set_val_u32(gctx.get(), "mellum.embedding_length",                 (uint32_t) n_embd);
        gguf_set_val_u32(gctx.get(), "mellum.block_count",                      2);
        gguf_set_val_u32(gctx.get(), "mellum.nextn_predict_layers",             1);
        gguf_set_val_u32(gctx.get(), "mellum.feed_forward_length",              (uint32_t) n_ff);
        gguf_set_val_u32(gctx.get(), "mellum.expert_feed_forward_length",       (uint32_t) n_ff);
        gguf_set_val_u32(gctx.get(), "mellum.expert_count",                     (uint32_t) n_expert);
        gguf_set_val_u32(gctx.get(), "mellum.expert_used_count",                2);
        gguf_set_val_u32(gctx.get(), "mellum.attention.head_count",             (uint32_t) n_head);
        gguf_set_val_u32(gctx.get(), "mellum.attention.head_count_kv",          (uint32_t) n_head);
        gguf_set_val_f32(gctx.get(), "mellum.attention.layer_norm_rms_epsilon", 1e-6f);
        gguf_set_val_u32(gctx.get(), "mellum.vocab_size",                       (uint32_t) n_vocab);
        gguf_set_val_str(gctx.get(), "tokenizer.ggml.model",                    "no_vocab");
    }

    float v = base;
    for (const auto & [name, ne] : model_tensors()) {
        if (companion && name.compare(0, mtp_prefix.size(), mtp_prefix) != 0) {
            continue;
        }
        ggml_tensor * tensor = ggml_new_tensor(ctx.get(), GGML_TYPE_F32, (int) ne.size(), ne.data());
        ggml_set_name(tensor, name.c_str());
        for (int64_t i = 0; i < ggml_nelements(tensor); ++i) {
            ((float *) tensor->data)[i] = v;
            v += 1.0f;
        }
        gguf_add_tensor(gctx.get(), tensor);
    }

    if (!gguf_write_to_file(gctx.get(), path.string().c_str(), /* only_meta = */ false)) {
        throw std::runtime_error("failed to write '" + path.string() + "'");
    }
}

tensor_bytes read_gguf(const std::filesystem::path & path) {
    ggml_context * ctx_data = nullptr;
    gguf_init_params params = {
        /*.no_alloc =*/ false,
        /*.ctx      =*/ &ctx_data,
    };
    gguf_context_ptr gctx { gguf_init_from_file(path.string().c_str(), params) };
    if (!gctx) {
        throw std::runtime_error("failed to read '" + path.string() + "'");
    }
    ggml_context_ptr ctx { ctx_data };

    tensor_bytes res;
    for (int64_t i = 0; i < gguf_get_n_tensors(gctx.get()); ++i) {
        const char * name = gguf_get_tensor_name(gctx.get(), i);
        const ggml_tensor * tensor = ggml_get_tensor(ctx.get(), name);
        const uint8_t * data = (const uint8_t *) tensor->data;
        res[name] = std::vector<uint8_t>(data, data + ggml_nbytes(tensor));
    }
    return res;
}

std::vector<char> read_file(const std::filesystem::path & path) {
    std::ifstream f(path, std::ios::binary);
    return { std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>() };
}

llama_model_ptr load_model(const std::filesystem::path & path, llama_load_mode load_mode) {
    ggml_backend_dev_t no_devices[] = { nullptr };

    llama_model_params params = llama_model_default_params();
    params.devices      = no_devices;
    params.n_gpu_layers = 0;
    params.load_mode    = load_mode;
    params.load_mtp     = true;
    return llama_model_ptr(llama_model_load_from_file(path.string().c_str(), params));
}

void test_load_mode(testing & t, llama_load_mode load_mode) {
    temporary_file f_model("model");
    temporary_file f_mtp("mtp");
    temporary_file f_saved("saved");
    write_gguf(f_model.path, /* companion = */ false, 1.0f);
    write_gguf(f_mtp.path,   /* companion = */ true,  500000.0f);

    const std::vector<char> file_before = read_file(f_model.path);

    {
        llama_model_ptr model = load_model(f_model.path, load_mode);
        if (!t.assert_true("the model loads", model != nullptr)) {
            return;
        }

        char error[512] = "";
        const bool ok = llama_model_apply_mtp_override(model.get(), f_mtp.path.string().c_str(), error, sizeof(error));
        t.assert_equal("no error", std::string(), std::string(error));
        t.assert_true("the override succeeds", ok);

        llama_model_save_to_file(model.get(), f_saved.path.string().c_str());
    }

    const tensor_bytes own   = read_gguf(f_model.path);
    const tensor_bytes mtp   = read_gguf(f_mtp.path);
    const tensor_bytes saved = read_gguf(f_saved.path);

    t.assert_equal("every tensor is saved", own.size(), saved.size());
    size_t n_mtp = 0;
    for (const auto & [name, bytes] : saved) {
        const bool is_mtp = name.compare(0, mtp_prefix.size(), mtp_prefix) == 0;
        t.assert_true(name + (is_mtp ? " has the companion's data" : " is unchanged"), bytes == (is_mtp ? mtp : own).at(name));
        n_mtp += is_mtp;
    }
    t.assert_equal("the whole MTP block was checked", mtp.size(), n_mtp);
    t.assert_true("the model file is unchanged", file_before == read_file(f_model.path));
}

// applies a companion file that cannot be used: an error that names the file, and the model keeps all of its own data
void check_refused(testing & t, llama_load_mode load_mode, const temporary_file & f_model, const temporary_file & f_mtp) {
    temporary_file f_saved("saved");
    {
        llama_model_ptr model = load_model(f_model.path, load_mode);
        if (!t.assert_true("the model loads", model != nullptr)) {
            return;
        }

        char error[1024] = "";
        const bool ok = llama_model_apply_mtp_override(model.get(), f_mtp.path.string().c_str(), error, sizeof(error));
        t.assert_true("the override fails", !ok);
        t.assert_true("the error names the file: " + std::string(error),
                      std::string(error).find(f_mtp.path.filename().string()) != std::string::npos);

        llama_model_save_to_file(model.get(), f_saved.path.string().c_str());
    }

    const tensor_bytes own   = read_gguf(f_model.path);
    const tensor_bytes saved = read_gguf(f_saved.path);

    t.assert_equal("every tensor is saved", own.size(), saved.size());
    for (const auto & [name, bytes] : saved) {
        t.assert_true(name + " is unchanged", bytes == own.at(name));
    }
}

void test_unreadable(testing & t, llama_load_mode load_mode) {
    temporary_file f_model("model");
    temporary_file f_mtp("mtp");
    write_gguf(f_model.path, /* companion = */ false, 1.0f);
    write_gguf(f_mtp.path,   /* companion = */ true,  500000.0f);

    // the last 64 bytes belong to the last tensor of the file, every other tensor is complete
    const uintmax_t tail = std::filesystem::file_size(f_mtp.path) - 64;

#ifdef _WIN32
    // a real read error: Windows refuses to read a range that another handle has locked
    t.test("read error", [&](testing & t) {
        HANDLE file = CreateFileW(f_mtp.path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                  nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (!t.assert_true("the file opens", file != INVALID_HANDLE_VALUE)) {
            return;
        }
        OVERLAPPED range = {};
        range.Offset     = (DWORD) (tail & 0xffffffff);
        range.OffsetHigh = (DWORD) ((uint64_t) tail >> 32);
        if (t.assert_true("its end is locked", LockFileEx(file, LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY, 0, 64, 0, &range) != 0)) {
            check_refused(t, load_mode, f_model, f_mtp);
        }
        CloseHandle(file); // frees the lock
    });
#endif

    t.test("cut short", [&](testing & t) {
        std::filesystem::resize_file(f_mtp.path, tail);
        check_refused(t, load_mode, f_model, f_mtp);
    });
}

} // namespace

int main(int argc, char ** argv) {
    testing t;

    const char * verbose = getenv("LLAMA_TEST_VERBOSE");
    if (verbose) {
        t.verbose = std::string(verbose) == "1";
    }
    if (argc > 1) {
        t.set_filter(argv[1]);
    }

    ggml_backend_load_all();
    llama_backend_init();

    t.test("none", [](testing & t) { test_load_mode(t, LLAMA_LOAD_MODE_NONE); });
    if (llama_supports_mmap()) {
        t.test("mmap",       [](testing & t) { test_load_mode(t, LLAMA_LOAD_MODE_MMAP); });
        t.test("mmap_mlock", [](testing & t) { test_load_mode(t, LLAMA_LOAD_MODE_MMAP_MLOCK); });
        t.test("auto",       [](testing & t) { test_load_mode(t, LLAMA_LOAD_MODE_AUTO); });
    }

    t.test("unreadable, none", [](testing & t) { test_unreadable(t, LLAMA_LOAD_MODE_NONE); });
    if (llama_supports_mmap()) {
        t.test("unreadable, mmap", [](testing & t) { test_unreadable(t, LLAMA_LOAD_MODE_MMAP); });
    }

    llama_backend_free();

    return t.summary();
}
