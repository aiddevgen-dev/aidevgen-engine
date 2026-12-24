#include "llama.h"

#include "llama-impl.h"
#include "llama-mmap.h"
#include "llama-model.h"

#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml.h"
#include "gguf.h"

#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

// Does the real work: on any mismatch returns false with a descriptive `error`, having written
// nothing; on success returns true, having overwritten every matched tensor's data.
bool apply_mtp_override_impl(llama_model * model, const char * gguf_path, std::string & error) {
    try {
        // Durian's own block-N drafter-head tensors -- everything the model itself created with
        // the "blk.<n_layer()>." prefix (the single nextn/MTP block; see src/models/qwen4exp.cpp).
        const std::string prefix = "blk." + std::to_string(model->hparams.n_layer()) + ".";

        std::vector<std::string> names;
        for (const auto & it : model->tensors_by_name) {
            if (it.first.compare(0, prefix.size(), prefix) == 0) {
                names.push_back(it.first);
            }
        }

        if (names.empty()) {
            error = "mtp-override: model has no '" + prefix + "*' tensors to override "
                    "(the nextn/MTP block's tensors were not loaded -- this should not happen, since "
                    "--mtp-override also sets load_mtp; if you see this, the model may genuinely have "
                    "no nextn layer)";
            return false;
        }

        ggml_context * ctx_data = nullptr;
        gguf_init_params gguf_params = {
            /* .no_alloc = */ true,
            /* .ctx      = */ &ctx_data,
        };

        gguf_context_ptr ctx_gguf { gguf_init_from_file(gguf_path, gguf_params) };
        if (!ctx_gguf) {
            error = "mtp-override: failed to open or parse GGUF '" + std::string(gguf_path) + "'";
            return false;
        }
        ggml_context_ptr ctx { ctx_data };

        llama_file file(gguf_path, "rb");

        // validate every tensor (presence, type, shape, file bounds) before writing any of them
        struct pending {
            ggml_tensor * dst;
            size_t        offs;
            size_t        size;
        };
        std::vector<pending> plan;
        plan.reserve(names.size());

        for (const auto & name : names) {
            const ggml_tensor * src = ggml_get_tensor(ctx.get(), name.c_str());
            if (!src) {
                error = "mtp-override: companion file '" + std::string(gguf_path) + "' is missing tensor '" + name + "'";
                return false;
            }

            ggml_tensor * dst = model->get_tensor_mut(name.c_str());

            if (dst->type != src->type) {
                error = "mtp-override: tensor '" + name + "' type mismatch: model is " +
                    std::string(ggml_type_name(dst->type)) + ", companion file is " + std::string(ggml_type_name(src->type));
                return false;
            }

            // Compare total element count, not per-axis ne[]: a GGUF file's own tensor-info records
            // a tensor's "natural" on-disk shape, but the engine's create_tensor() may request a
            // different logical grouping of the same data for its own graph code (e.g. Durian's
            // "hc_attn_norm" is a flat [8192] vector on disk -- confirmed identical in both Durian's
            // own file and this companion file -- but qwen4exp.cpp's loader reinterprets it as
            // [n_embd=2048, hc=4] in memory). Same type (checked above) + same total element count
            // means the same total byte layout for ggml's row-major, unpadded-between-tensors
            // storage, so a straight byte copy is exact regardless of which axis grouping either
            // side used to describe it.
            if (ggml_nelements(dst) != ggml_nelements(src)) {
                error = "mtp-override: tensor '" + name + "' element count mismatch: model has " +
                    std::to_string(ggml_nelements(dst)) + " elements [" +
                    std::to_string(dst->ne[0]) + "," + std::to_string(dst->ne[1]) + "," +
                    std::to_string(dst->ne[2]) + "," + std::to_string(dst->ne[3]) + "], companion file has " +
                    std::to_string(ggml_nelements(src)) + " elements [" +
                    std::to_string(src->ne[0]) + "," + std::to_string(src->ne[1]) + "," +
                    std::to_string(src->ne[2]) + "," + std::to_string(src->ne[3]) + "]";
                return false;
            }

            const int64_t tidx = gguf_find_tensor(ctx_gguf.get(), name.c_str());
            const size_t offs = gguf_get_data_offset(ctx_gguf.get()) + gguf_get_tensor_offset(ctx_gguf.get(), tidx);
            const size_t size = ggml_nbytes(dst);
            if (offs + size < offs || offs + size > file.size()) {
                error = "mtp-override: tensor '" + name + "' data is not within '" + std::string(gguf_path) + "', file is corrupted or incomplete";
                return false;
            }

            plan.push_back({ dst, offs, size });
        }

        // every tensor matched and validated. the new data is read completely before the model is changed, so
        // that a read error leaves the model as it was: nothing below can fail halfway
        std::vector<std::vector<uint8_t>> data;
        data.reserve(plan.size());
        for (const auto & p : plan) {
            data.emplace_back(p.size);
            file.seek(p.offs, SEEK_SET);
            file.read_raw(data.back().data(), p.size);
        }

        // with a mapped model file the tensors on the CPU point into the read-only mapping: they need
        // memory of their own before they can be written. Tensors in allocated or device memory stay
        std::vector<ggml_tensor *> dsts;
        for (const auto & p : plan) {
            dsts.push_back(p.dst);
        }
        if (model->move_out_of_mappings(dsts) < 0) {
            error = "mtp-override: not enough memory for the tensors of '" + std::string(gguf_path) + "'";
            return false;
        }

        for (size_t i = 0; i < plan.size(); ++i) {
            ggml_backend_tensor_set(plan[i].dst, data[i].data(), 0, plan[i].size);
            std::vector<uint8_t>().swap(data[i]); // freed at once: the head is hundreds of MB, not to be held twice
        }

        LLAMA_LOG_INFO("%s: patched %zu tensor(s) ('%s*') from '%s'\n", __func__, plan.size(), prefix.c_str(), gguf_path);
        return true;
    } catch (const std::exception & e) {
        error = "mtp-override: failed to apply '" + std::string(gguf_path) + "': " + e.what();
        return false;
    }
}

} // namespace

bool llama_model_apply_mtp_override(llama_model * model, const char * gguf_path, char * error_buf, size_t error_buf_size) {
    std::string error;
    const bool ok = apply_mtp_override_impl(model, gguf_path, error);
    if (!ok && error_buf != nullptr && error_buf_size > 0) {
        std::snprintf(error_buf, error_buf_size, "%s", error.c_str());
    }
    return ok;
}
