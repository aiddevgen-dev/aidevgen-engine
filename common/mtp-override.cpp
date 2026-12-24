#include "mtp-override.h"

#include "ggml-cpp.h"
#include "gguf.h"
#include "llama.h"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <system_error>
#include <vector>

bool aidev_apply_mtp_override(llama_model * model, const std::string & gguf_path, std::string & error) {
    std::vector<char> buf(4096);
    const bool ok = llama_model_apply_mtp_override(model, gguf_path.c_str(), buf.data(), buf.size());
    if (!ok) {
        error.assign(buf.data());
    }
    return ok;
}

bool aidev_mtp_hf_name_ok(const std::string & file) {
    const std::string ext = ".gguf";
    return file.size() > ext.size() &&
           file.compare(file.size() - ext.size(), ext.size(), ext) == 0 &&
           file.find_first_of("/\\:") == std::string::npos &&
           file.find("..") == std::string::npos;
}

aidev_mtp_hf_decision aidev_mtp_hf_decide(
        const std::string & file,
        const std::string & explicit_path,
        const std::string & hf_repo,
        bool                found,
        bool                offline) {
    if (file.empty() || !explicit_path.empty()) {
        return { AIDEV_MTP_HF_NONE, "" };
    }
    if (!aidev_mtp_hf_name_ok(file)) {
        return { AIDEV_MTP_HF_SKIP, "it must be a plain file name that ends in .gguf" };
    }
    if (hf_repo.empty()) {
        return { AIDEV_MTP_HF_SKIP, "no repository is given with -hf" };
    }
    if (!found) {
        return { AIDEV_MTP_HF_SKIP, offline ? "it was not downloaded before and this start is offline"
                                            : "it is not in " + hf_repo + ", or that repository cannot be reached" };
    }
    return { AIDEV_MTP_HF_USE, "" };
}

static gguf_context_ptr read_gguf_header(const std::string & path) {
    struct gguf_init_params params = {
        /* .no_alloc = */ true,
        /* .ctx      = */ nullptr,
    };
    return gguf_context_ptr(gguf_init_from_file(path.c_str(), params));
}

// a count in the header, 0 when it is not there
static uint32_t gguf_header_count(const gguf_context * ctx, const std::string & key) {
    const int64_t id = gguf_find_key(ctx, key.c_str());
    if (id < 0) {
        return 0;
    }
    switch (gguf_get_kv_type(ctx, id)) {
        case GGUF_TYPE_UINT16: return gguf_get_val_u16(ctx, id);
        case GGUF_TYPE_UINT32: return gguf_get_val_u32(ctx, id);
        default:               return 0;
    }
}

std::string aidev_mtp_hf_misfit(const std::string & model_path, const std::string & file_path) {
    const gguf_context_ptr first = read_gguf_header(model_path);
    const int64_t id_arch = first ? gguf_find_key(first.get(), "general.architecture") : -1;
    if (id_arch < 0 || gguf_get_kv_type(first.get(), id_arch) != GGUF_TYPE_STRING) {
        return "";
    }

    const gguf_context_ptr file = read_gguf_header(file_path);
    if (!file) {
        return "it is not a readable GGUF file";
    }
    std::error_code ec;
    const uint64_t file_size = std::filesystem::file_size(file_path, ec);
    if (ec) {
        return "its size cannot be read";
    }

    // the MTP block is the one after the trunk, see llama_hparams::n_layer()
    const std::string arch    = gguf_get_val_str(first.get(), id_arch);
    const uint32_t    n_all   = gguf_header_count(first.get(), arch + ".block_count");
    const uint32_t    n_nextn = gguf_header_count(first.get(), arch + ".nextn_predict_layers");
    const std::string prefix  = "blk." + std::to_string(n_all - n_nextn) + ".";

    // a model in parts has the block in any of them
    const int n_parts = std::max(1, (int) gguf_header_count(first.get(), "split.count"));
    std::vector<char> parts_prefix(model_path.size() + 1);
    std::vector<char> part_path(model_path.size() + 32);
    if (n_parts > 1 && llama_split_prefix(parts_prefix.data(), parts_prefix.size(), model_path.c_str(), 0, n_parts) == 0) {
        return "";
    }

    bool has_block = false;
    for (int i = 0; i < n_parts; ++i) {
        gguf_context_ptr part;
        if (i > 0) {
            llama_split_path(part_path.data(), part_path.size(), parts_prefix.data(), i, n_parts);
            part = read_gguf_header(part_path.data());
            if (!part) {
                return "";
            }
        }
        const gguf_context * model = part ? part.get() : first.get();

        for (int64_t id = 0; id < gguf_get_n_tensors(model); ++id) {
            const std::string name = gguf_get_tensor_name(model, id);
            if (name.compare(0, prefix.size(), prefix) != 0) {
                continue;
            }
            has_block = true;

            const int64_t id_file = gguf_find_tensor(file.get(), name.c_str());
            if (id_file < 0) {
                return "it has no tensor '" + name + "'";
            }
            const enum ggml_type type_model = gguf_get_tensor_type(model, id);
            const enum ggml_type type_file  = gguf_get_tensor_type(file.get(), id_file);
            if (type_file != type_model) {
                return "tensor '" + name + "' is " + ggml_type_name(type_file) + ", in the model it is " + ggml_type_name(type_model);
            }
            // with the same type, the same number of bytes is the same number of elements, however they are grouped
            const uint64_t size = gguf_get_tensor_size(file.get(), id_file);
            if (size != gguf_get_tensor_size(model, id)) {
                return "tensor '" + name + "' has another size than in the model";
            }
            if (gguf_get_data_offset(file.get()) + gguf_get_tensor_offset(file.get(), id_file) + size > file_size) {
                return "it is incomplete, tensor '" + name + "' ends after the end of the file";
            }
        }
    }
    return has_block ? "" : "the model file has no MTP block";
}
