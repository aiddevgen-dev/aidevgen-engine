#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

// Which rows of K and V hold a cell of a stream. A plain cache has one row of each per cell.
// A trimmed one (the qwen4exp indexer, whose V is one pooled key per block of cells) keeps fewer rows:
//   K, a ring of the latest cells:    cell c is in row c % n_k, a newer cell takes the row of an older one
//   V, one row per block of cells:    the block of cell c is in row c / block, then N_SPARE rows that no block uses
// Its cells must be 0, 1, 2, ... in the order of the stream's one sequence, the owner of the cache checks that.
struct llama_kv_row_map {
    // the graph pads its list of new blocks, and each padded entry writes a row of its own
    // S sequences of a ubatch pad by at most 2*S - 1 entries, see kpool_build_state
    static constexpr uint32_t N_SPARE = 2;

    uint32_t block = 1; // cells per block, 1 for a plain cache
    uint32_t n_k   = 0; // rows per stream
    uint32_t n_v   = 0;

    static llama_kv_row_map plain(uint32_t kv_size) {
        llama_kv_row_map res;
        res.n_k = kv_size;
        res.n_v = kv_size;
        return res;
    }

    // The ring holds the largest ubatch, plus room for rejected drafts and the earlier members of the ubatch's first block.
    // Returns a plain map if a block could wrap around the end of the ring.
    static llama_kv_row_map trimmed(uint32_t kv_size, uint32_t block, uint32_t n_ubatch) {
        uint64_t ring = 1024;
        while (ring < (uint64_t) n_ubatch + 256) {
            ring *= 2;
        }

        if (block < 2 || ring % block != 0) {
            return plain(kv_size);
        }

        llama_kv_row_map res;
        res.block = block;
        res.n_k   = (uint32_t) std::min<uint64_t>(ring, kv_size); // a cache smaller than the ring never wraps
        res.n_v   = kv_size/block + (kv_size % block != 0) + N_SPARE;
        return res;
    }

    bool is_trimmed() const { return block > 1; }

    // rows over all streams, as the tensors hold them
    int64_t row_k(uint32_t strm, uint32_t cell) const { return (int64_t) strm*n_k + cell % n_k; }
    int64_t row_v(uint32_t strm, uint32_t cell) const { return (int64_t) strm*n_v + cell / block; }

    int64_t row_v_spare(uint32_t strm, uint32_t i) const { return (int64_t) strm*n_v + n_v - N_SPARE + i; }

    // first cell of the block that holds cell c
    uint32_t block_start(uint32_t cell) const { return cell - cell % block; }
};

// The cells [lo, hi) of a stream whose K rows are still in the ring.
// Pooling a block reads the K rows of all its members, so a sequence can only go on from the middle of a block while the
// block's earlier members are here. From the start of a block nothing old is read.
struct llama_kv_ring {
    uint32_t lo = 0;
    uint32_t hi = 0;

    // true if a sequence of n cells can go on
    bool has_tail(const llama_kv_row_map & rm, uint32_t n) const {
        const uint32_t b = rm.block_start(n);
        return b == n || (lo <= b && n <= hi);
    }

    // the cells from n on are gone
    // lo stays: the rows they took came from cells before lo
    void cut(uint32_t n) {
        hi = std::min(hi, n);
        lo = std::min(lo, hi);
    }

    // the cells [a, b) are written, false if one of their blocks would miss a member
    bool append(const llama_kv_row_map & rm, uint32_t a, uint32_t b) {
        if (b < a || b - rm.block_start(a) > rm.n_k || !has_tail(rm, a)) {
            return false;
        }
        if (a < lo || a > hi) {
            lo = a;
        }
        hi = b;
        lo = std::max(lo, hi - std::min(hi, rm.n_k));
        return true;
    }

    // the latest cells of a stream of n cells are written, as if it had read them itself, see llama_kv_rows_from_plain
    void restore_all(const llama_kv_row_map & rm, uint32_t n) {
        lo = n - std::min(n, rm.n_k);
        hi = n;
    }

    // the members of the incomplete last block of n cells are written, as a restored state brings them
    void restore(const llama_kv_row_map & rm, uint32_t n) {
        const uint32_t b = rm.block_start(n);
        if (b < lo || n > hi) {
            lo = b;
            hi = n;
        }
    }
};

// The rows of a plain cache whose cells 0 .. n - 1 are in order, into the rows of a trimmed one: K if !is_v, else V.
// Afterwards the trimmed rows are what they would be had the trimmed cache read these cells itself.
//   read (dst, size)       gives the next bytes of the plain rows, which are read in order and to the end
//   write(row, src, n_row) sets rows of the stream
template <typename read_t, typename write_t>
void llama_kv_rows_from_plain(const llama_kv_row_map & rm, uint32_t n, bool is_v, size_t size_row, const read_t & read, const write_t & write) {
    // whole blocks at a time, so that a long chat needs no second copy of its rows in memory
    const uint32_t n_chunk = rm.block*std::max(1u, 4096/rm.block);

    std::vector<uint8_t> buf(std::min(n, n_chunk)*size_row);

    for (uint32_t c0 = 0; c0 < n; c0 += n_chunk) {
        const uint32_t c1 = std::min(n, c0 + n_chunk);
        read(buf.data(), (c1 - c0)*size_row);

        if (is_v) {
            // a plain cache keeps the pooled key of a block in the row of its last cell, an incomplete block has none yet
            const uint32_t n_block = (c1 - c0)/rm.block;
            for (uint32_t j = 0; j < n_block; ++j) {
                memmove(buf.data() + j*size_row, buf.data() + (size_t) (j*rm.block + rm.block - 1)*size_row, size_row);
            }
            if (n_block > 0) {
                write(c0/rm.block, buf.data(), n_block);
            }
            continue;
        }

        // the latest cells that the ring holds, up to the end of the ring and then from its start
        for (uint32_t c = std::max(c0, n - std::min(n, rm.n_k)); c < c1; ) {
            const uint32_t row   = c % rm.n_k;
            const uint32_t n_row = std::min(c1 - c, rm.n_k - row);
            write(row, buf.data() + (size_t) (c - c0)*size_row, n_row);
            c += n_row;
        }
    }
}
