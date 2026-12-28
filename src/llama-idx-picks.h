#pragma once

#include "llama.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

// The pick log of one sequence, for the second rule of forgetting (AIDEV_FORGET_RULE=B): free the blocks that the index of the
// sparse layers picks least often. Without the switch there is no log, and nothing here runs.
//
// One count per whole block of the sequence, in the order of the chat, as the pool layout of llama_memory_hybrid_idx lists them.
// Each time a sparse layer picks a block for a token its count goes up by 1. A new block starts at 0.
//
// The picks of a small step wait until the next one: words that were guessed and are taken back leave no picks behind then.
struct llama_idx_picks {
    // every so many tokens of the chat all counts are halved, so a block that was read a lot long ago fades
    // both numbers come from our tests of forgetting in long chats
    static constexpr llama_pos N_FADE = 1024;
    static constexpr float     FADE   = 0.5f;

    // the picks of a step up to this size wait, those of a larger one are counted at once: nobody takes back a part of a prompt
    // estimate: far more than the tokens that are ever guessed at a time
    static constexpr uint32_t N_WAIT_MAX = 64;

    static bool wanted() {
        const char * e = getenv("AIDEV_FORGET_RULE");
        return e != nullptr && strcmp(e, "B") == 0;
    }

    std::vector<llama_pos> first; // position of the first token of each block
    std::vector<float>     count;

    // positions below n_faded*N_FADE have had their halving
    llama_pos n_faded = 0;

    // the picks that wait: position of the token, block
    std::vector<std::pair<llama_pos, uint32_t>> wait;
    llama_pos wait_end = 0; // position after the last token that waits, 0 = none

    // The chat has the blocks 0 .. n - 1 now, first_of(j) is the position of the first token of block j.
    // The blocks known so far are the first ones of these, as seq_rm tells of each removal. Should they ever not be, each count
    // stays with the block that starts at the same position.
    template <typename F>
    void sync(uint32_t n, const F & first_of) {
        if (first.size() > n) {
            first.resize(n);
            count.resize(n);
        }

        if (!first.empty() && (first.front() != first_of(0) || first.back() != first_of((uint32_t) first.size() - 1))) {
            const auto old_first = std::move(first);
            const auto old_count = std::move(count);
            first.clear();
            count.clear();
            size_t i = 0;
            for (uint32_t j = 0; j < n; ++j) {
                const llama_pos p = first_of(j);
                while (i < old_first.size() && old_first[i] < p) {
                    ++i;
                }
                first.push_back(p);
                count.push_back(i < old_first.size() && old_first[i] == p ? old_count[i] : 0.0f);
            }
            return;
        }

        for (uint32_t j = (uint32_t) first.size(); j < n; ++j) {
            first.push_back(first_of(j));
            count.push_back(0.0f);
        }
    }

    // a layer picked block j, n times
    void pick(uint32_t j, uint32_t n = 1) {
        if (j < count.size()) {
            count[j] += (float) n;
        }
    }

    void pick_later(llama_pos pos, uint32_t j, uint32_t n = 1) {
        wait.insert(wait.end(), n, { pos, j });
    }

    // the chat has the positions below p
    void fade(llama_pos p) {
        for (; n_faded < p / N_FADE; ++n_faded) {
            for (float & c : count) {
                c *= FADE;
            }
        }
    }

    // the step that waited is there to stay
    void flush() {
        for (const auto & w : wait) {
            pick(w.second);
        }
        wait.clear();
        if (wait_end > 0) {
            fade(wait_end);
        }
        wait_end = 0;
    }

    // the counts as they are after a flush, for a state that must not change anything
    std::vector<float> flushed() const {
        if (wait.empty() && wait_end == 0) {
            return count;
        }
        llama_idx_picks tmp = *this;
        tmp.flush();
        return tmp.count;
    }

    // the end of the chat from position p on is gone. n_block: tokens per block
    void cut(llama_pos p, uint32_t n_block) {
        wait.erase(std::remove_if(wait.begin(), wait.end(), [&](const std::pair<llama_pos, uint32_t> & w) { return w.first >= p; }), wait.end());
        wait_end = std::min(wait_end, p);

        // a block that loses a token is a new one once it is whole again
        while (!first.empty() && first.back() + (llama_pos) n_block > p) {
            first.pop_back();
            count.pop_back();
        }
        n_faded = std::min(n_faded, p / N_FADE);
    }

    // the blocks at the positions [p0, p1) are gone, the chat goes on behind them
    void rm(llama_pos p0, llama_pos p1) {
        flush();

        const auto b0 = std::lower_bound(first.begin(), first.end(), p0) - first.begin();
        const auto b1 = std::lower_bound(first.begin(), first.end(), p1) - first.begin();
        if (b0 < b1) {
            first.erase(first.begin() + b0, first.begin() + b1);
            count.erase(count.begin() + b0, count.begin() + b1);
        }
    }

    // n of the blocks in `from` (in the order of the chat) with the lowest counts, equal counts: the oldest first
    // returns them in the order of the chat
    std::vector<uint32_t> choose(std::vector<uint32_t> from, size_t n) const {
        if (n < from.size()) {
            std::nth_element(from.begin(), from.begin() + n, from.end(), [&](uint32_t a, uint32_t b) {
                return count[a] != count[b] ? count[a] < count[b] : a < b;
            });
            from.resize(n);
            std::sort(from.begin(), from.end());
        }
        return from;
    }

    // neighbours of a sorted list as runs [first, last]
    static std::vector<std::pair<uint32_t, uint32_t>> runs(const std::vector<uint32_t> & blocks) {
        std::vector<std::pair<uint32_t, uint32_t>> res;
        for (const uint32_t b : blocks) {
            if (!res.empty() && res.back().second + 1 == b) {
                res.back().second = b;
            } else {
                res.emplace_back(b, b);
            }
        }
        return res;
    }
};
