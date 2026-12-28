#include "llama-memory.h"

#include "llama-ext.h"
#include "llama-io.h"
#include "llama-memory-lazy.h"

#include <cstdlib>
#include <cstring>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

llama_memory_status llama_memory_status_combine(llama_memory_status s0, llama_memory_status s1) {
    bool has_update = false;

    switch (s0) {
        case LLAMA_MEMORY_STATUS_SUCCESS:
            {
                has_update = true;
                break;
            }
        case LLAMA_MEMORY_STATUS_NO_UPDATE:
            {
                break;
            }
        case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
        case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
            {
                return s0;
            }
    }

    switch (s1) {
        case LLAMA_MEMORY_STATUS_SUCCESS:
            {
                has_update = true;
                break;
            }
        case LLAMA_MEMORY_STATUS_NO_UPDATE:
            {
                break;
            }
        case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
        case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
            {
                return s1;
            }
    }

    // if either status has an update, then the combined status has an update
    return has_update ? LLAMA_MEMORY_STATUS_SUCCESS : LLAMA_MEMORY_STATUS_NO_UPDATE;
}

bool llama_memory_status_is_fail(llama_memory_status status) {
    switch (status) {
        case LLAMA_MEMORY_STATUS_SUCCESS:
        case LLAMA_MEMORY_STATUS_NO_UPDATE:
            {
                return false;
            }
        case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
        case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
            {
                return true;
            }
    }

    return false;
}

//
// llama_memory_bufs
//

ggml_backend_buffer_ptr llama_memory_bufs::alloc_buf(ggml_context * ctx, ggml_backend_buffer_type_t buft, bool no_alloc, const char * name) {
    ggml_backend_buffer_ptr buf;
    if (no_alloc) {
        buf.reset(ggml_backend_buft_alloc_buffer(buft, /*size =*/ 0)); // dummy buffer
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            t->buffer = buf.get(); // set dummy buffer so that the backend scheduler won't try to allocate the tensors
        }
    } else {
        buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft)); // real buffer
    }
    if (!buf) {
        throw std::runtime_error(std::string("failed to allocate buffer for ") + name);
    }
    return buf;
}

namespace {

// AIDEV_KV_LAZY=1 turns the lazy regions of llama-memory-lazy.h on (unset or 0 = as before; read once and cached)
bool lazy_enabled() {
    static const bool on = [] {
        const char * v = getenv("AIDEV_KV_LAZY");
        return v != nullptr && *v != '\0' && strcmp(v, "0") != 0;
    }();
    return on;
}

const size_t lazy_min_size = 64u * 1024 * 1024; // smaller buffers gain nothing

std::mutex lazy_mutex; // for adding and removing regions

} // namespace

llama_memory_bufs::~llama_memory_bufs() {
    // the buffers first, they point into the regions
    bufs.clear();
    for (auto & [p, size] : lazy) {
        {
            std::lock_guard<std::mutex> lock(lazy_mutex);
            lazy_unregister(p);
        }
        lazy_free(p, size);
    }
}

bool llama_memory_lazy_clear(ggml_backend_buffer_t buf, size_t * n_bytes) {
    void * base = ggml_backend_buffer_get_base(buf);
    const size_t size = base != nullptr ? lazy_find(base) : 0;
    if (size == 0) {
        return false;
    }
    const size_t n = n_bytes != nullptr ? lazy_in_use(base, size) : 0;
    if (!lazy_zero(base, size)) {
        // should not happen: clear it the usual way
        return false;
    }
    if (n_bytes != nullptr) {
        *n_bytes = n;
    }
    return true;
}

size_t llama_memory_lazy_give_back(ggml_backend_buffer_t buf, void * p, size_t size) {
    void * base = ggml_backend_buffer_get_base(buf);
    const size_t size_all = base != nullptr ? lazy_find(base) : 0;
    if (size_all == 0) {
        return 0;
    }
    const size_t offs = (char *) p - (char *) base;
    GGML_ASSERT(offs <= size_all && size <= size_all - offs);

    return lazy_zero_inside(p, size);
}

void llama_memory_out_of_memory() {
    lazy_other_out_of_memory();
}

ggml_backend_buffer_t llama_memory_bufs::emplace(ggml_context_ptr ctx, ggml_backend_buffer_type_t buft, const char * name, bool lazy_ok) {
    if (lazy_ok && !no_alloc && lazy_enabled() && buft == ggml_backend_cpu_buffer_type()) {
        // same layout rule as a file-backed buffer: every tensor starts on a page
        size_t size = 0;
        for (ggml_tensor * t = ggml_get_first_tensor(ctx.get()); t != nullptr; t = ggml_get_next_tensor(ctx.get(), t)) {
            if (t->view_src == nullptr) {
                size += GGML_PAD(ggml_nbytes(t), lazy_page);
            }
        }
        void * addr = size >= lazy_min_size ? lazy_alloc(size) : nullptr;
        if (addr != nullptr) {
            std::lock_guard<std::mutex> lock(lazy_mutex);
            if (!lazy_register(addr, size)) {
                lazy_free(addr, size);
                addr = nullptr;
            }
        }
        if (addr != nullptr) {
            ggml_backend_buffer_ptr buf(ggml_backend_cpu_buffer_from_ptr(addr, size));
            if (!buf) {
                {
                    std::lock_guard<std::mutex> lock(lazy_mutex);
                    lazy_unregister(addr);
                }
                lazy_free(addr, size);
                throw std::runtime_error(std::string("failed to allocate buffer for ") + name);
            }
            size_t offs = 0;
            for (ggml_tensor * t = ggml_get_first_tensor(ctx.get()); t != nullptr; t = ggml_get_next_tensor(ctx.get(), t)) {
                if (t->view_src == nullptr) {
                    ggml_backend_tensor_alloc(buf.get(), t, (char *) addr + offs);
                    offs += GGML_PAD(ggml_nbytes(t), lazy_page);
                }
            }
            for (ggml_tensor * t = ggml_get_first_tensor(ctx.get()); t != nullptr; t = ggml_get_next_tensor(ctx.get(), t)) {
                if (t->view_src != nullptr) {
                    ggml_backend_view_init(t);
                }
            }
            lazy.emplace_back(addr, size);

            // no clear: a page reads as zeros until it is written
            bufs.emplace_back(std::move(ctx), std::move(buf));

            return bufs.back().second.get();
        }
        // too small, or the system refused: the normal buffer below
    }

    ggml_backend_buffer_ptr buf = alloc_buf(ctx.get(), buft, no_alloc, name);

    // initialize the buffer to avoid NaNs in the padding
    ggml_backend_buffer_clear(buf.get(), 0);

    bufs.emplace_back(std::move(ctx), std::move(buf));

    return bufs.back().second.get();
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_bufs::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> ret;
    for (const auto & [ctx, buf] : bufs) {
        ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(buf.get());

        if (no_alloc) {
            GGML_ASSERT(ggml_backend_buffer_get_base(buf.get()) == nullptr);
            ret[buft] += ggml_backend_alloc_ctx_tensors_from_buft_size(ctx.get(), buft);
        } else {
            ret[buft] += ggml_backend_buffer_get_size(buf.get());
        }
    }
    return ret;
}

// collects the tensors that a state write visits, without keeping the data
struct llama_memory_tensors_writer : public llama_io_write_i {
    std::set<ggml_tensor *> tensors;
    size_t size = 0;

    void write(const void *, size_t n) override {
        size += n;
    }

    void write_tensor(ggml_tensor * tensor, size_t, size_t n) override {
        tensors.insert(tensor);
        size += n;
    }

    size_t n_bytes() override {
        return size;
    }
};

std::vector<ggml_backend_buffer_t> llama_memory_get_buffers(const llama_memory_t mem) {
    std::set<ggml_backend_buffer_t> buffers;
    for (ggml_tensor * tensor : llama_memory_get_tensors(mem)) {
        buffers.insert(tensor->buffer);
    }

    return std::vector<ggml_backend_buffer_t>(buffers.begin(), buffers.end());
}

std::vector<ggml_tensor *> llama_memory_get_tensors(const llama_memory_t mem) {
    if (mem == nullptr) {
        return {};
    }

    llama_memory_tensors_writer writer;

    mem->state_write(writer);

    return std::vector<ggml_tensor *>(writer.tensors.begin(), writer.tensors.end());
}
