#pragma once

#include "llama.h"

#include "llama-kv-row-map.h"

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <set>
#include <utility>
#include <vector>

// The rows of a trimmed indexer cache for a stream that lost whole blocks in the middle, as a chat does that forgets its oldest part.
//
// Before that, token i of the stream is in cell i and llama_kv_row_map finds its rows by the cell. Afterwards the next tokens take
// the cells that became free, so the cell says nothing any more: two tokens of one ubatch can be a whole ring apart and would share
// a raw row, and two blocks can end in the same four cells and would share a pooled one. So from the first such removal on:
//   raw key:     the ring counts every token that was ever written, in the order they came. The token at place i of those that are
//                left has the number i + n_gone. This is true for all tokens behind the removed blocks, and no other token is in the
//                ring, because can_rm() refuses a range that reaches into it.
//   pooled key:  a block keeps the row it has, so nothing is moved or pooled again. A new block takes a row that no block uses.
// "Place" is the rank of a token in its sequence, from 0. The cells of a sequence are ordered by position, then cell.
//
// It takes 4 bytes of RAM per token of the chat memory (12 for a block of 4 and 4 for a free row), and nothing before the first removal.
struct llama_idx_blocks {
    using token_t  = std::pair<llama_pos, uint32_t>; // position and cell
    using tokens_t = std::set<token_t>;              // the cells of a sequence, as llama_kv_cells has them

    struct block_t {
        token_t  first; // the first member
        uint32_t row;   // row of the pooled key in the stream
    };

    std::vector<block_t>  blocks; // in the order of the sequence, the last one can be incomplete
    std::vector<uint32_t> rows_free;

    uint32_t n_tokens = 0;
    uint32_t n_gone   = 0; // tokens removed from the middle, whole blocks, so a place and its number are alike within a block

    // nothing was ever removed from the middle: token i is in cell i, and the row map alone finds the rows
    bool empty() const { return blocks.empty(); }

    int64_t row_k(const llama_kv_row_map & rm, uint32_t strm, uint32_t i) const {
        return rm.row_k(strm, i + n_gone);
    }

    int64_t row_v(const llama_kv_row_map & rm, uint32_t strm, uint32_t i_block) const {
        return rm.row_v(strm, (empty() ? i_block : blocks[i_block].row)*rm.block);
    }

    // the place of a token, the number of tokens for the end
    uint32_t place(const llama_kv_row_map & rm, const tokens_t & tokens, tokens_t::const_iterator it) const {
        if (it == tokens.end()) {
            return (uint32_t) tokens.size();
        }
        if (empty()) {
            return it->second;
        }

        const auto next = std::upper_bound(blocks.begin(), blocks.end(), *it, [](const token_t & t, const block_t & b) { return t < b.first; });
        const auto cur  = std::prev(next);

        uint32_t res = (uint32_t) (cur - blocks.begin())*rm.block;
        for (; *it != cur->first; --it) {
            ++res;
        }
        return res;
    }

    // Whether the tokens at the places [i0, i1) can go while tokens behind them stay.
    //   - whole blocks only: the blocks behind them then keep their members, and so their pooled keys
    //   - not the first block: an edit at the first position regroups the whole sequence, see mem_idx_stale_pos, and a trimmed cache
    //     has no raw keys left to pool all of it again
    //   - nothing of the ring: the numbers of the tokens before the range move up by its length, so none of them may be in there
    //   - the ring has to be made of whole blocks, else a block wraps around its end once the numbers pass the number of cells
    bool can_rm(const llama_kv_row_map & rm, const llama_kv_ring & ring, uint32_t i0, uint32_t i1) const {
        return i0 >= rm.block && i0 < i1 && i0 % rm.block == 0 && i1 % rm.block == 0 && i1 + n_gone <= ring.lo && rm.n_k % rm.block == 0;
    }

    // the rows are where they are before the first removal, and also after a state was read: block j is in row j
    void init(const llama_kv_row_map & rm, const tokens_t & tokens) {
        *this = {};
        blocks.reserve(rm.n_v);
        rows_free.reserve(rm.n_v);
        for (const auto & t : tokens) {
            if (n_tokens++ % rm.block == 0) {
                blocks.push_back({ t, (uint32_t) blocks.size() });
            }
        }
        for (uint32_t row = rm.n_v - llama_kv_row_map::N_SPARE; row > blocks.size(); ) {
            rows_free.push_back(--row);
        }
    }

    // the tokens at the places [i0, i1) go, see can_rm()
    void rm(const llama_kv_row_map & rm, uint32_t i0, uint32_t i1) {
        const auto b0 = blocks.begin() + i0/rm.block;
        const auto b1 = blocks.begin() + i1/rm.block;
        // from the last to the first: new blocks then take these rows from the first one up, and a state has them in one piece
        for (auto it = b1; it != b0; ) {
            rows_free.push_back((--it)->row);
        }
        blocks.erase(b0, b1);
        n_tokens -= i1 - i0;
        n_gone   += i1 - i0;
    }

    // only the first n tokens stay
    void cut(const llama_kv_row_map & rm, uint32_t n) {
        if (n == 0) {
            *this = {}; // all cells are free, the next token goes to cell 0 again
            return;
        }
        while (blocks.size() > (n + rm.block - 1)/rm.block) {
            rows_free.push_back(blocks.back().row);
            blocks.pop_back();
        }
        n_tokens = n;
    }

    // false if there is no row left, which cannot be: there is one for every block that the cells can hold
    bool append(const llama_kv_row_map & rm, const token_t & t) {
        if (n_tokens % rm.block == 0) {
            if (rows_free.empty()) {
                return false;
            }
            blocks.push_back({ t, rows_free.back() });
            rows_free.pop_back();
        }
        ++n_tokens;
        return true;
    }

    // The rows of the stream that its state needs, in the order of the tokens: the same bytes as those of a stream that read the
    // tokens that are left itself and has them in order, so a state is read the same way with and without a removal before it.
    void state_rows(const llama_kv_row_map & rm,
            std::vector<std::pair<uint32_t, uint32_t>> & rows_k, std::vector<std::pair<uint32_t, uint32_t>> & rows_v) const {
        const uint32_t b = rm.block_start(n_tokens);

        rows_k.clear();
        rows_v.clear();

        if (b < n_tokens) {
            const uint32_t r = (uint32_t) row_k(rm, 0, b);
            rows_k.emplace_back(r, r + (n_tokens - b));
        }

        for (uint32_t j = 0; j < b/rm.block; ++j) {
            const uint32_t r = blocks[j].row;
            if (!rows_v.empty() && rows_v.back().second == r) {
                rows_v.back().second = r + 1;
            } else {
                rows_v.emplace_back(r, r + 1);
            }
        }
    }
};
