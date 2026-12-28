#pragma once

#include "llama.h"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

// forgetting: a chat may get longer than its chat memory (AIDEV_CHAT_LENGTH)
//
// when the chat memory is full, the oldest tokens behind a protected start leave it and the chat goes on. nothing is shifted
// and nothing is read again: every position stays, the running state of the recurrent layers stays, and the token list of the
// slot stays complete, so the next request of the chat still matches it.
//
// rule A, the default, takes the oldest tokens. with rule B (AIDEV_FORGET_RULE=B) the engine chooses: it takes the blocks that
// its index reads least often, and never one of the newest half of the chat memory. as many tokens go as with rule A, but they
// lie in many places
//
// everything here is a decision on plain numbers, tested in tests/test-server-forget.cpp. only server_forget_free(),
// server_forget_free_by_picks() and the two functions that read the environment touch the engine or the environment.

// tokens leave the chat memory in whole blocks: the index of the sparse layers groups the tokens that are left by 4, in the
// order of the chat. a range that is no multiple of 4 would regroup every block behind it
constexpr int32_t SERVER_FORGET_BLOCK = 4;

// at least this many tokens at a time: the first step after a removal is 2 to 3 times slower than the others (measured with
// 256 and more tokens per removal, the reading speed stayed the same)
constexpr int32_t SERVER_FORGET_MIN = 256;

// tokens that stay free in the chat memory: a reply without forgetting ends one token before the memory is full, and a draft
// leaves one more (see server_slot::get_n_draft_max)
constexpr int32_t SERVER_FORGET_SPARE = 2;

// the part of a chat that has left the chat memory: the tokens [lo0, lo) of its token list. size() == 0: nothing has
// it is a member of server_tokens, so it goes wherever the token list goes: prompt cache, slot file, another slot
struct server_forget_hole {
    int32_t lo0 = 0;
    int32_t lo  = 0;

    // rule B only: more than one part is gone, [first, second) each, in order. lo0 and lo are then the ends of all of them
    std::vector<std::pair<int32_t, int32_t>> parts;
    int32_t n_parts = 0; // tokens in them

    int32_t size() const { return parts.empty() ? lo - lo0 : n_parts; }

    // the chat goes back to its first n tokens (regenerate, edit)
    void cut(int32_t n) {
        if (n <= lo0) {
            *this = {};
        } else if (n < lo) {
            if (!parts.empty()) {
                set_parts(std::move(parts), n);
                return;
            }
            lo = n; // the chat goes on at n, with only the protected start before it
        }
    }

    // the last part ends at n now, n is behind it
    void grow(int32_t n) {
        if (!parts.empty()) {
            n_parts += n - lo;
            parts.back().second = n;
        }
        lo = n;
    }

    // these parts of the first n tokens are gone
    void set_parts(std::vector<std::pair<int32_t, int32_t>> all, int32_t n);
};

// what one slot may do, fixed when the model is loaded
struct server_forget_limits {
    int32_t n_chat      = 0; // how long one chat may get, in tokens. 0 = forgetting is off
    int32_t n_mem       = 0; // the chat memory of the slot
    int32_t n_batch     = 0; // the most tokens that one batch can add
    int32_t n_read      = 0; // tokens read in one step once tokens have to go
    int32_t n_newest    = 0; // the newest tokens that never leave: n_read, or more when the memory of the model keeps more
    int32_t n_start_max = 0; // the longest protected start that leaves room for the two

    // the memory of the model did not let a range go: off until the request that met it ends
    bool refused = false;

    // rule B: the engine chooses which tokens go
    bool by_picks = false;

    bool on() const { return n_chat > 0 && !refused; }

    // the longest chat that the slot can take
    int32_t chat_max(int32_t n_ctx) const { return on() ? n_chat : n_ctx; }
};

// tokens [p0, p1) to take out of the chat memory, p0 == p1: none. hole: what is gone after that
struct server_forget_range {
    int32_t p0 = 0;
    int32_t p1 = 0;
    bool enough = true; // false: the next batch does not fit even then

    server_forget_hole hole;

    // rule B: p1 - p0 tokens go, but not these: p0 is the end of the protected start, and the engine says which ones it took
    int32_t n_lack   = 0; // the batch fits when at least so many go
    int32_t n_newest = 0; // the newest tokens that stay

    bool empty() const { return p1 <= p0; }
};

// n_chat: the wanted chat length. off (n_chat = 0 in the result) when it is not above the chat memory, or when the chat memory
// does not hold two batches. n_ctx_train: the most positions the model knows, no chat gets longer
// n_keep_newest: the newest tokens that the memory of the model never lets go from the middle of a chat, 0 = it has no such
// limit (llama_memory_seq_rm_keep_newest()). off as well when they leave no room for a start and a step
server_forget_limits server_forget_init(int64_t n_chat, int32_t n_mem, int32_t n_ctx_train, int32_t n_batch, int32_t n_keep_newest = 0);

// the same with n_chat from AIDEV_CHAT_LENGTH, says in the log what it decided. can_forget: false for a memory or an option
// that cannot go together with it
server_forget_limits server_forget_from_env(const std::string & profile, bool can_forget, int32_t n_mem, int32_t n_ctx_train, int32_t n_batch, int32_t n_keep_newest = 0);

// the start of the chat that is never forgotten, in tokens
// n_keep: of the request, 0 = not given, < 0 = the whole prompt (n_prompt)
// n_saved: tokens of the first saved state of the slot, 0 = none. n_system: tokens before the first user message, -1 = not known
int32_t server_forget_start(int32_t n_keep, int32_t n_prompt, int32_t n_saved, int32_t n_system);

// n_have tokens of the chat are processed, `hole` of them are gone, up to n_add tokens come with the next batch
server_forget_range server_forget_plan(const server_forget_limits & lim, const server_forget_hole & hole, int32_t n_have, int32_t n_add, int32_t n_start);

// the same for rule B: how many tokens the engine shall take, as many as with rule A. the hole in the result is only known after
// server_forget_free_by_picks()
server_forget_range server_forget_plan_by_picks(const server_forget_limits & lim, const server_forget_hole & hole, int32_t n_have, int32_t n_add, int32_t n_start);

// tokens that the next batch reads when n_have of n_total are there: a full batch while that fits, else one step
int32_t server_forget_n_read(const server_forget_limits & lim, const server_forget_hole & hole, int32_t n_have, int32_t n_total);

// how many tokens still fit before the next removal. on: the slot forgets now
int32_t server_forget_n_free(const server_forget_limits & lim, bool on, const server_forget_hole & hole, int32_t n_ctx, int32_t n_tokens);

// the chat can take no further token, its reply ends
bool server_forget_chat_full(const server_forget_limits & lim, bool on, const server_forget_hole & hole, int32_t n_ctx, int32_t n_tokens);

// a reply that never ends by itself was ended by the full chat memory. a chat that forgets has no such end, so one reply may
// write at most as many tokens as the chat memory holds
bool server_forget_reply_full(const server_forget_limits & lim, bool on, uint64_t n_gen);

// the start of a chat (n_prefix tokens) may be saved to or loaded from a prefix file (AIDEV_RESUME_DIR). such a file says that
// every token is there, and it is also read by a server that never forgets: nothing with a hole may get into one
// a start above n_start_max loses tokens while it is read. loaded in one piece it leaves no room for the next batch
// hole: of the slot when saving, {} when loading (the file takes the place of what the slot holds)
bool server_forget_prefix_file(const server_forget_limits & lim, bool on, const server_forget_hole & hole, int32_t n_prefix);

// takes [p0, p1) of a sequence out of the chat memory. false: the memory of the model refused and nothing has changed
// the drafting context (may be nullptr) only makes guesses, when it refuses it starts over by itself
bool server_forget_free(llama_context * ctx_tgt, llama_context * ctx_dft, llama_seq_id seq_id, int32_t p0, int32_t p1);

// rule B when AIDEV_FORGET_RULE=B and the engine counts what its index reads, says so in the log
void server_forget_rule_from_env(server_forget_limits & lim, llama_context * ctx_tgt);

// rule B: the engine takes tokens as range asks, hole says what is gone of the first n_have tokens after that
// false: too few went, the next batch does not fit. the drafting context as above, it loses the same tokens
bool server_forget_free_by_picks(llama_context * ctx_tgt, llama_context * ctx_dft, llama_seq_id seq_id, int32_t n_have, const server_forget_range & range, server_forget_hole & hole);
