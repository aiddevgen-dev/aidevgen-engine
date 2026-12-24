#pragma once

#include <string>

struct llama_model;

// Overwrites the model's own block-N drafter-head (MTP/nextn) tensors in place, from a
// companion GGUF file, after the model's own tensors have been loaded and backend-allocated.
// "Block N" is the model's own nextn/MTP block, found generically as every one of the model's
// own tensors whose name starts with "blk.<n_layer()>." (see src/models/qwen4exp.cpp's
// load_arch_tensors -- the single nextn block is created right after the trunk, at index
// n_layer()).
//
// Every one of those tensors must be present in the companion file under the exact same name,
// with the exact same shape (ne[0..3]) and ggml type; on ANY mismatch (missing tensor, shape
// mismatch, type mismatch, file I/O error) this returns false, fills `error` with a description,
// and has written nothing. On full success it returns true, having overwritten every matched
// tensor's data via ggml_backend_tensor_set.
//
// Thin wrapper around the exported llama_model_apply_mtp_override() (src/llama-mtp-override.cpp)
// -- the validation/patch logic itself lives in src/, since it needs llama_model's internals
// (hparams, tensors_by_name, get_tensor_mut), which aren't visible across the llama/llama-common
// shared-library boundary on a BUILD_SHARED_LIBS build -- the same reason LoRA adapter loading
// lives in src/llama-adapter.cpp rather than common/.
bool aidev_apply_mtp_override(llama_model * model, const std::string & gguf_path, std::string & error);

// --mtp-override-hf <file name>: the same companion file, fetched from the -hf repository by its name (the fetch
// is in common/arg.cpp, common_models_handler_apply). It must never stop a start: whatever is missing, the start
// goes on without the file.

// only a plain file name that ends in ".gguf" is accepted, never a path
bool aidev_mtp_hf_name_ok(const std::string & file);

enum aidev_mtp_hf_action {
    AIDEV_MTP_HF_NONE, // nothing to do: the option is not given, or --mtp-override names a file and wins
    AIDEV_MTP_HF_USE,  // use the file, fetch it first when it is not in the cache
    AIDEV_MTP_HF_SKIP, // start without it, `reason` says why
};

struct aidev_mtp_hf_decision {
    aidev_mtp_hf_action action;
    std::string         reason;
};

// file: the value of --mtp-override-hf; explicit_path: of --mtp-override; hf_repo: of -hf (each empty when not given)
// found: the repository, or offline the cache, has the file
aidev_mtp_hf_decision aidev_mtp_hf_decide(
        const std::string & file,
        const std::string & explicit_path,
        const std::string & hf_repo,
        bool                found,
        bool                offline);

// Does the fetched file fit the model file? Decided before the model is loaded, from the file headers alone, with the
// rules of aidev_apply_mtp_override(), which still checks the loaded model. Returns why it does not fit, "" when it
// does. Also "" when the model file itself cannot be read: that stops the start with or without this file.
std::string aidev_mtp_hf_misfit(const std::string & model_path, const std::string & file_path);
