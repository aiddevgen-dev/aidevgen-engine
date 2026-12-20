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
