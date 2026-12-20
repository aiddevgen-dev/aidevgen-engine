// aidevgenengine: standalone unit test for the "mtpoverride" piece (--mtp-override, DLD
// consolidated release, task 2). Builds a tiny in-memory llama_model with a handful of real,
// CPU-backend-allocated "blk.<N>.*" tensors (standing in for Durian's own drafter-head block)
// and a tiny synthetic companion GGUF file on disk, then checks aidev_apply_mtp_override's four
// required outcomes: an exact (name/shape/type) match succeeds and overwrites every tensor's
// data; a missing tensor, a shape mismatch, and a type mismatch each fail with a descriptive
// error and leave every tensor untouched -- never a partial patch (Review Focus #6). No real
// model/mmap dependency, so this needs no gating and runs as a normal ctest.
#include "testing.h"

#include "mtp-override.h"

#include "../src/llama-model.h"

#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml.h"
#include "gguf.h"
#include "llama.h"

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <system_error>
#include <vector>

namespace {

struct temporary_file {
    std::filesystem::path path;

    temporary_file() {
        const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
        path = std::filesystem::temp_directory_path() / ("test-mtp-override-" + std::to_string(now) + ".gguf");
    }

    ~temporary_file() {
        std::error_code error;
        std::filesystem::remove(path, error);
    }
};

struct tensor_spec {
    std::string          suffix; // appended to "blk.<N>." to form the full tensor name
    ggml_type             type;
    std::vector<int64_t>  ne;
};

// llama_model itself is abstract (load_arch_hparams/load_arch_tensors/build_arch_graph are pure
// virtual, left for each architecture's own subclass, e.g. llama_model_qwen4exp). This test needs
// no real loading or graph-building, so a trivial concrete subclass is enough to get a usable
// object -- aidev_apply_mtp_override only ever touches hparams and tensors_by_name, which this
// test populates directly below.
struct test_model : public llama_model_base {
    explicit test_model(const llama_model_params & p) : llama_model_base(p) {}

    void load_arch_hparams(llama_model_loader &) override {}
    void load_arch_tensors(llama_model_loader &) override {}
    std::unique_ptr<llm_graph_context> build_arch_graph(const llm_graph_params &) const override { return nullptr; }
};

// A minimal llama_model whose single nextn/MTP block lives at index `blk`, with one real,
// CPU-backend-allocated tensor per `specs` entry, filled with a recognizable byte pattern (the
// "old" drafter head) so a test can tell whether aidev_apply_mtp_override touched it or not.
struct model_fixture {
    ggml_context_ptr             ctx;
    ggml_backend_ptr              backend;
    ggml_backend_buffer_ptr       buf;
    std::unique_ptr<llama_model>  model;

    model_fixture(int blk, const std::vector<tensor_spec> & specs) {
        backend = ggml_backend_ptr(ggml_backend_cpu_init());

        ggml_init_params params = {
            /*.mem_size   =*/ ggml_tensor_overhead() * (specs.size() + 8),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ctx = ggml_context_ptr(ggml_init(params));

        for (const auto & s : specs) {
            int64_t ne[GGML_MAX_DIMS] = { 1, 1, 1, 1 };
            for (size_t d = 0; d < s.ne.size(); ++d) {
                ne[d] = s.ne[d];
            }
            ggml_tensor * tensor = ggml_new_tensor(ctx.get(), s.type, (int) s.ne.size(), ne);
            ggml_set_name(tensor, ("blk." + std::to_string(blk) + "." + s.suffix).c_str());
        }

        buf = ggml_backend_buffer_ptr(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()));

        model = std::make_unique<test_model>(llama_model_default_params());
        model->hparams.n_layer_nextn = 1;
        model->hparams.n_layer_all   = (uint32_t) blk + 1;

        for (ggml_tensor * t = ggml_get_first_tensor(ctx.get()); t; t = ggml_get_next_tensor(ctx.get(), t)) {
            std::vector<uint8_t> old_bytes(ggml_nbytes(t), (uint8_t) 0xAA);
            ggml_backend_tensor_set(t, old_bytes.data(), 0, old_bytes.size());
            model->tensors_by_name.emplace_back(std::string(t->name), t);
        }
    }

    bool tensor_is_untouched(const char * name) const {
        return tensor_equals_fill(name, (uint8_t) 0xAA);
    }

    bool tensor_equals_fill(const char * name, uint8_t fill) const {
        const ggml_tensor * t = model->get_tensor(name);
        std::vector<uint8_t> bytes(ggml_nbytes(t));
        ggml_backend_tensor_get(t, bytes.data(), 0, bytes.size());
        for (uint8_t b : bytes) {
            if (b != fill) {
                return false;
            }
        }
        return true;
    }
};

struct companion_spec {
    std::string           name; // full tensor name, e.g. "blk.3.nextn.enorm.weight"
    ggml_type               type;
    std::vector<int64_t>    ne;
    uint8_t                 fill;
};

// Writes a tiny, real GGUF file with exactly the given tensors (name/shape/type/data) -- no
// model-level metadata, since aidev_apply_mtp_override never inspects the companion file's KV.
void write_companion_gguf(const std::filesystem::path & path, const std::vector<companion_spec> & specs) {
    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead() * (specs.size() + 8) + 64 * 1024,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ false,
    };
    ggml_context_ptr ctx  { ggml_init(params) };
    gguf_context_ptr gctx { gguf_init_empty() };

    for (const auto & s : specs) {
        int64_t ne[GGML_MAX_DIMS] = { 1, 1, 1, 1 };
        for (size_t d = 0; d < s.ne.size(); ++d) {
            ne[d] = s.ne[d];
        }
        ggml_tensor * tensor = ggml_new_tensor(ctx.get(), s.type, (int) s.ne.size(), ne);
        ggml_set_name(tensor, s.name.c_str());
        std::memset(tensor->data, s.fill, ggml_nbytes(tensor));
        gguf_add_tensor(gctx.get(), tensor);
    }

    if (!gguf_write_to_file(gctx.get(), path.string().c_str(), /* only_meta = */ false)) {
        throw std::runtime_error("failed to write companion GGUF fixture '" + path.string() + "'");
    }
}

} // namespace

static void test_override_success(testing & t) {
    model_fixture fx(3, {
        { "nextn.enorm.weight", GGML_TYPE_F32, { 4 } },
        { "attn_k_norm.weight", GGML_TYPE_F32, { 2, 3 } },
    });

    temporary_file tmp;
    write_companion_gguf(tmp.path, {
        { "blk.3.nextn.enorm.weight", GGML_TYPE_F32, { 4 },    0x11 },
        { "blk.3.attn_k_norm.weight", GGML_TYPE_F32, { 2, 3 }, 0x22 },
    });

    std::string error;
    const bool ok = aidev_apply_mtp_override(fx.model.get(), tmp.path.string(), error);

    t.assert_true("override succeeds on an exact name/shape/type match", ok);
    t.assert_true("error is empty on success", error.empty());
    t.assert_true("enorm overwritten with the companion file's data",  fx.tensor_equals_fill("blk.3.nextn.enorm.weight", 0x11));
    t.assert_true("k_norm overwritten with the companion file's data", fx.tensor_equals_fill("blk.3.attn_k_norm.weight", 0x22));
}

static void test_override_missing_tensor(testing & t) {
    model_fixture fx(3, {
        { "nextn.enorm.weight", GGML_TYPE_F32, { 4 } },
        { "attn_k_norm.weight", GGML_TYPE_F32, { 2, 3 } },
    });

    temporary_file tmp;
    write_companion_gguf(tmp.path, {
        { "blk.3.nextn.enorm.weight", GGML_TYPE_F32, { 4 }, 0x11 },
        // "blk.3.attn_k_norm.weight" deliberately omitted
    });

    std::string error;
    const bool ok = aidev_apply_mtp_override(fx.model.get(), tmp.path.string(), error);

    t.assert_true("override fails when the companion file is missing a tensor", !ok);
    t.assert_true("error names the missing tensor", error.find("blk.3.attn_k_norm.weight") != std::string::npos);
    t.assert_true("enorm left untouched (no partial patch)",  fx.tensor_is_untouched("blk.3.nextn.enorm.weight"));
    t.assert_true("k_norm left untouched (no partial patch)", fx.tensor_is_untouched("blk.3.attn_k_norm.weight"));
}

static void test_override_shape_mismatch(testing & t) {
    model_fixture fx(3, {
        { "nextn.enorm.weight", GGML_TYPE_F32, { 4 } },
        { "attn_k_norm.weight", GGML_TYPE_F32, { 2, 3 } },
    });

    temporary_file tmp;
    write_companion_gguf(tmp.path, {
        { "blk.3.nextn.enorm.weight", GGML_TYPE_F32, { 4 },    0x11 },
        { "blk.3.attn_k_norm.weight", GGML_TYPE_F32, { 2, 4 }, 0x22 }, // wrong shape: model has {2,3}
    });

    std::string error;
    const bool ok = aidev_apply_mtp_override(fx.model.get(), tmp.path.string(), error);

    t.assert_true("override fails on a shape mismatch", !ok);
    t.assert_true("error names the mismatched tensor", error.find("blk.3.attn_k_norm.weight") != std::string::npos);
    t.assert_true("enorm left untouched (no partial patch)",  fx.tensor_is_untouched("blk.3.nextn.enorm.weight"));
    t.assert_true("k_norm left untouched (no partial patch)", fx.tensor_is_untouched("blk.3.attn_k_norm.weight"));
}

static void test_override_type_mismatch(testing & t) {
    model_fixture fx(3, {
        { "nextn.enorm.weight", GGML_TYPE_F32, { 4 } },
        { "attn_k_norm.weight", GGML_TYPE_F32, { 2, 3 } },
    });

    temporary_file tmp;
    write_companion_gguf(tmp.path, {
        { "blk.3.nextn.enorm.weight", GGML_TYPE_F32, { 4 },    0x11 },
        { "blk.3.attn_k_norm.weight", GGML_TYPE_F16, { 2, 3 }, 0x22 }, // wrong type: model has F32
    });

    std::string error;
    const bool ok = aidev_apply_mtp_override(fx.model.get(), tmp.path.string(), error);

    t.assert_true("override fails on a type mismatch", !ok);
    t.assert_true("error names the mismatched tensor", error.find("blk.3.attn_k_norm.weight") != std::string::npos);
    t.assert_true("enorm left untouched (no partial patch)",  fx.tensor_is_untouched("blk.3.nextn.enorm.weight"));
    t.assert_true("k_norm left untouched (no partial patch)", fx.tensor_is_untouched("blk.3.attn_k_norm.weight"));
}

int main(int argc, char ** argv) {
    testing t;

    const char * verbose = getenv("LLAMA_TEST_VERBOSE");
    if (verbose) {
        t.verbose = std::string(verbose) == "1";
    }
    if (argc > 1) {
        t.set_filter(argv[1]);
    }

    t.test("override_success",        test_override_success);
    t.test("override_missing_tensor", test_override_missing_tensor);
    t.test("override_shape_mismatch", test_override_shape_mismatch);
    t.test("override_type_mismatch",  test_override_type_mismatch);

    return t.summary();
}
