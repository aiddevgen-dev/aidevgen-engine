#pragma once

// aidevgenengine: turns the experts a layer misses into read-ahead requests (v1.2.4, SSD side). Pure: no
// ggml, no OS header, so tests/test-aidev-ramtier.cpp can include it directly. src/aidev-ramtier.cpp hands
// each request to llama_prefetch() as one call.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace aidev_ramtier {

// Pieces (one expert's bytes in one tensor) per request. Measured on one drive (about 1.06 GB/s, 512 KB
// pieces): one request for 24 pieces read 13-40% faster than page faults, one for 192 pieces was not faster.
constexpr size_t MAX_REQUEST_PIECES = 24;

// one expert weight tensor: expert e is [base + e*stride, base + (e + 1)*stride), 0 <= e < n
struct piece_source {
    uintptr_t base   = 0;
    size_t    stride = 0;
    int64_t   n      = 0;
};

struct piece_range {
    uintptr_t addr;
    size_t    size;
};

using piece_request = std::vector<piece_range>;

// The different experts named in ids[0..count), ascending. Ids outside [0, n_expert) are left out.
inline std::vector<int> distinct_experts(const int32_t * ids, size_t count, int64_t n_expert) {
    std::vector<int> out;
    out.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        if (ids[i] >= 0 && (int64_t) ids[i] < n_expert) {
            out.push_back(ids[i]);
        }
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

// The pieces of `experts` in all `sources`, at most max_pieces per request, all pieces of one expert next to
// each other. Each range is rounded out to whole pages: its first and last page each hold a byte of the
// piece, so it never leaves the pages of a mapping that holds the tensor. An expert a tensor does not have,
// and a tensor that is not there (base or stride 0), give no piece.
inline std::vector<piece_request> group_requests(const std::vector<piece_source> & sources,
        const std::vector<int> & experts, size_t page, size_t max_pieces = MAX_REQUEST_PIECES) {
    std::vector<piece_request> out;
    if (page == 0 || max_pieces == 0) {
        return out;
    }
    for (int e : experts) {
        for (const piece_source & s : sources) {
            if (s.base == 0 || s.stride == 0 || e < 0 || (int64_t) e >= s.n) {
                continue;
            }
            const uintptr_t first = (s.base + (size_t) e * s.stride) / page * page;
            const uintptr_t last  = (s.base + ((size_t) e + 1) * s.stride + page - 1) / page * page;
            if (out.empty() || out.back().size() >= max_pieces) {
                out.emplace_back();
            }
            out.back().push_back({ first, (size_t) (last - first) });
        }
    }
    return out;
}

} // namespace aidev_ramtier
