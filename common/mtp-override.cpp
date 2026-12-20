#include "mtp-override.h"

#include "llama.h"

#include <vector>

bool aidev_apply_mtp_override(llama_model * model, const std::string & gguf_path, std::string & error) {
    std::vector<char> buf(4096);
    const bool ok = llama_model_apply_mtp_override(model, gguf_path.c_str(), buf.data(), buf.size());
    if (!ok) {
        error.assign(buf.data());
    }
    return ok;
}
