#include "server-forget.h"

#include "server-common.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>

static int32_t block_down(int32_t n) {
    return n / SERVER_FORGET_BLOCK * SERVER_FORGET_BLOCK;
}

static int32_t block_up(int32_t n) {
    return block_down(n + SERVER_FORGET_BLOCK - 1);
}

void server_forget_hole::set_parts(std::vector<std::pair<int32_t, int32_t>> all, int32_t n) {
    *this = {};

    while (!all.empty() && all.back().first >= n) {
        all.pop_back();
    }
    if (all.empty()) {
        return;
    }
    all.back().second = std::min(all.back().second, n);

    lo0 = all.front().first;
    lo  = all.back().second;

    // one part is what rule A makes, it is kept and written the same way
    if (all.size() > 1) {
        for (const auto & part : all) {
            n_parts += part.second - part.first;
        }
        parts = std::move(all);
    }
}

server_forget_limits server_forget_init(int64_t n_chat, int32_t n_mem, int32_t n_ctx_train, int32_t n_batch, int32_t n_keep_newest) {
    server_forget_limits res;

    n_chat = std::min<int64_t>(n_chat, n_ctx_train);

    // with less than two batches the protected start or the newest tokens would have to go
    if (n_mem <= 0 || n_batch <= 0 || n_chat <= n_mem || n_mem / 2 < n_batch) {
        return res;
    }

    // a small chat memory is read in smaller steps, so that at least half of it stays for the start of the chat
    const int32_t n_read = block_down(std::min(n_batch, (n_mem - SERVER_FORGET_SPARE) / 4));

    // the newest tokens stay: one step, or what the memory of the model keeps when that is more. a range that reaches into
    // those is refused by it, so none is ever asked for
    const int32_t n_newest = std::max(n_read, block_up(std::max(0, n_keep_newest)));

    // the start, the newest tokens and the next step must fit side by side. n_batch: after the chat went back to an older point
    // the first batch can be a full one
    const int32_t n_start_max = block_down(n_mem - SERVER_FORGET_SPARE - std::max(n_newest + n_read + SERVER_FORGET_BLOCK, n_batch));

    if (n_read < SERVER_FORGET_BLOCK || n_start_max < SERVER_FORGET_BLOCK) {
        return res;
    }

    res.n_chat      = (int32_t) n_chat;
    res.n_mem       = n_mem;
    res.n_batch     = n_batch;
    res.n_read      = n_read;
    res.n_newest    = n_newest;
    res.n_start_max = n_start_max;

    return res;
}

server_forget_limits server_forget_from_env(const std::string & profile, bool can_forget, int32_t n_mem, int32_t n_ctx_train, int32_t n_batch, int32_t n_keep_newest) {
    const char *    e      = getenv("AIDEV_CHAT_LENGTH");
    const long long n_chat = e ? std::strtoll(e, nullptr, 10) : 0;

    if (n_chat <= n_mem) {
        return {};
    }

    if (profile == "exact") {
        SRV_INF("%s", "AIDEV_CHAT_LENGTH is ignored: the profile exact never forgets, a chat ends when its memory is full\n");
        return {};
    }

    if (!can_forget) {
        SRV_WRN("%s", "AIDEV_CHAT_LENGTH is ignored: it does not go together with this model or with --context-shift\n");
        return {};
    }

    const auto res = server_forget_init(n_chat, n_mem, n_ctx_train, n_batch, n_keep_newest);
    if (!res.on()) {
        if (n_keep_newest > 0 && server_forget_init(n_chat, n_mem, n_ctx_train, n_batch).on()) {
            SRV_WRN("AIDEV_CHAT_LENGTH is ignored: the memory of this model keeps its newest %d tokens, a chat memory of %d tokens has no room to forget beside them. a chat ends when its memory is full\n",
                    n_keep_newest, n_mem);
            return res;
        }
        SRV_WRN("AIDEV_CHAT_LENGTH is ignored: a chat of %d tokens is the longest for this model, or the chat memory of %d tokens does not hold two batches of %d\n",
                n_ctx_train, n_mem, n_batch);
        return res;
    }

    SRV_INF("a chat can get %d tokens long with a chat memory of %d tokens: when the memory is full, the oldest part of the chat is forgotten\n",
            res.n_chat, res.n_mem);

    return res;
}

int32_t server_forget_start(int32_t n_keep, int32_t n_prompt, int32_t n_saved, int32_t n_system) {
    if (n_keep != 0) {
        return n_keep < 0 ? n_prompt : n_keep;
    }

    // the first saved state is the one after the system prompt and the tools. when that one is missing, the first state lies
    // somewhere in the chat, and what comes before it is no start to protect
    if (n_system >= 0 && (n_saved <= 0 || n_saved > n_system)) {
        return n_system;
    }

    return std::max(0, n_saved);
}

server_forget_range server_forget_plan(const server_forget_limits & lim, const server_forget_hole & hole, int32_t n_have, int32_t n_add, int32_t n_start) {
    server_forget_range res;
    res.hole = hole;

    const int32_t n_lack = n_have - hole.size() + n_add + SERVER_FORGET_SPARE - lim.n_mem;
    if (n_lack <= 0) {
        return res;
    }

    if (hole.size() > 0) {
        // the hole grows at its end. it can end at any token (see cut()), the blocks behind it are counted from there
        res.p0 = hole.lo;
    } else {
        // rounded up, so that going back to the saved state at the end of the start finds every token before it
        // one block always stays: the engine does not let the first position of a sequence go
        res.p0       = block_up(std::clamp(n_start, SERVER_FORGET_BLOCK, lim.n_start_max));
        res.hole.lo0 = res.p0;
    }

    const int32_t n_want = block_up(std::max(n_lack, SERVER_FORGET_MIN));
    const int32_t n_most = block_down(std::max(0, n_have - lim.n_newest - res.p0)); // the newest tokens stay

    res.p1     = res.p0 + std::min(n_want, n_most);
    res.enough = res.p1 - res.p0 >= n_lack;

    if (res.empty()) {
        res.hole = hole;
    } else {
        res.hole.grow(res.p1);
    }

    return res;
}

server_forget_range server_forget_plan_by_picks(const server_forget_limits & lim, const server_forget_hole & hole, int32_t n_have, int32_t n_add, int32_t n_start) {
    server_forget_range res;

    const int32_t n_lack = n_have - hole.size() + n_add + SERVER_FORGET_SPARE - lim.n_mem;
    if (n_lack <= 0) {
        return res;
    }

    res.p0 = block_up(std::clamp(n_start, SERVER_FORGET_BLOCK, lim.n_start_max));

    // the tokens behind the start that are still there
    auto before = hole;
    before.cut(res.p0);
    const int32_t n_behind = std::max(0, n_have - hole.size() - (res.p0 - before.size()));

    // as many as rule A takes
    const int32_t n_want = block_up(std::max(n_lack, SERVER_FORGET_MIN));
    const int32_t n_most = block_down(std::max(0, n_behind - lim.n_newest)); // the newest tokens stay
    const int32_t n_free = std::min(n_want, n_most);

    res.p1     = res.p0 + n_free;
    res.enough = n_free >= n_lack;
    res.n_lack = n_lack;

    // the newest half stays whatever the picks say, unless a long protected start leaves too little for that
    res.n_newest = std::max(lim.n_newest, std::min(lim.n_mem / 2, n_behind - n_free));

    return res;
}

int32_t server_forget_n_read(const server_forget_limits & lim, const server_forget_hole & hole, int32_t n_have, int32_t n_total) {
    // a prompt that is there already is still read by one token
    const int32_t n_rest = std::max(1, n_total - n_have);
    const int32_t n_full = std::min(n_rest, lim.n_batch);

    return n_have - hole.size() + n_full + SERVER_FORGET_SPARE <= lim.n_mem ? n_full : std::min(n_rest, lim.n_read);
}

int32_t server_forget_n_free(const server_forget_limits & lim, bool on, const server_forget_hole & hole, int32_t n_ctx, int32_t n_tokens) {
    const int32_t n_free = n_ctx - (n_tokens - hole.size());

    return on ? std::min(n_free, lim.n_chat - n_tokens) : n_free;
}

bool server_forget_chat_full(const server_forget_limits & lim, bool on, const server_forget_hole & hole, int32_t n_ctx, int32_t n_tokens) {
    return on ? n_tokens + 1 >= lim.n_chat : n_tokens - hole.size() + 1 >= n_ctx;
}

bool server_forget_reply_full(const server_forget_limits & lim, bool on, uint64_t n_gen) {
    return on && n_gen >= (uint64_t) lim.n_mem;
}

bool server_forget_prefix_file(const server_forget_limits & lim, bool on, const server_forget_hole & hole, int32_t n_prefix) {
    // a slot that was refused later can still have a hole, so the hole counts with `on` = false too
    return hole.size() == 0 && (!on || n_prefix <= lim.n_start_max);
}

bool server_forget_free(llama_context * ctx_tgt, llama_context * ctx_dft, llama_seq_id seq_id, int32_t p0, int32_t p1) {
    // not common_memory::seq_rm(): that one ends the process when the memory refuses
    if (!llama_memory_seq_rm(llama_get_memory(ctx_tgt), seq_id, p0, p1)) {
        return false;
    }

    if (ctx_dft) {
        common_context_dft_seq_rm(ctx_dft, seq_id, p0, p1);
    }

    return true;
}

void server_forget_rule_from_env(server_forget_limits & lim, llama_context * ctx_tgt) {
    const char * e = getenv("AIDEV_FORGET_RULE");
    if (!lim.on() || e == nullptr || strcmp(e, "B") != 0) {
        return;
    }

    // asks for nothing, only whether the engine counts
    lim.by_picks = llama_memory_seq_forget_auto(llama_get_memory(ctx_tgt), 0, 0, 0, 0) >= 0;

    if (lim.by_picks) {
        SRV_INF("%s", "AIDEV_FORGET_RULE=B: the parts that the index of the model reads least often are forgotten first, the newest half of the chat memory stays\n");
    } else {
        SRV_WRN("%s", "AIDEV_FORGET_RULE=B is ignored: this model does not count what its index reads, the oldest part is forgotten first\n");
    }
}

bool server_forget_free_by_picks(llama_context * ctx_tgt, llama_context * ctx_dft, llama_seq_id seq_id, int32_t n_have, const server_forget_range & range, server_forget_hole & hole) {
    auto * mem = llama_get_memory(ctx_tgt);

    // tokens behind n_have can still be there, they go before the next batch is read (regenerate, edit)
    const int32_t n_end   = llama_memory_seq_pos_max(mem, seq_id) + 1;
    const int32_t n_after = std::max(0, n_end - n_have);
    const int32_t n_freed = llama_memory_seq_forget_auto(mem, seq_id, range.p1 - range.p0, range.p0, range.n_newest + n_after);
    if (n_freed <= 0) {
        return false;
    }

    std::vector<llama_pos> gaps(2 * std::max<size_t>(64, 2 * hole.parts.size()));
    int32_t n_gaps = llama_memory_seq_gaps(mem, seq_id, gaps.data(), (int32_t) gaps.size() / 2);
    if ((size_t) n_gaps > gaps.size() / 2) {
        gaps.resize(2 * n_gaps);
        n_gaps = llama_memory_seq_gaps(mem, seq_id, gaps.data(), n_gaps);
    }

    std::vector<std::pair<int32_t, int32_t>> parts;
    for (int32_t i = 0; i < n_gaps; ++i) {
        parts.emplace_back(gaps[2 * i], gaps[2 * i + 1]);
    }
    if (n_end < n_have) {
        // the chat went back into a part that is gone and nothing was read since, so no token lies behind that part
        parts.emplace_back(n_end, n_have);
    }

    if (ctx_dft) {
        // what was gone already lies inside the new parts. it is left out, so that nothing before the new ones is worked on again
        auto old = hole.parts;
        if (old.empty() && hole.size() > 0) {
            old.emplace_back(hole.lo0, hole.lo);
        }
        size_t i = 0;
        for (const auto & part : parts) {
            int32_t p = part.first;
            for (; i < old.size() && old[i].first < part.second; ++i) {
                if (p < old[i].first) {
                    common_context_dft_seq_rm(ctx_dft, seq_id, p, old[i].first);
                }
                p = std::max(p, old[i].second);
            }
            if (p < part.second) {
                common_context_dft_seq_rm(ctx_dft, seq_id, p, part.second);
            }
        }
    }

    hole.set_parts(std::move(parts), n_have);

    SRV_INF("the chat memory of slot %d is full: forgot %d tokens that the index reads least often, %d of the chat in all, in %d places\n",
            seq_id, n_freed, hole.size(), (int) std::max<size_t>(1, hole.parts.size()));

    return n_freed >= range.n_lack;
}
