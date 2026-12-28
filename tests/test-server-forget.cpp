// a chat that is longer than its chat memory: what leaves the memory, when, and what a reply may still write
// (tools/server/server-forget.h). no model: the chat memory is a list of token numbers here

#include "testing.h"

#include "server-common.h"
#include "server-forget.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static void set_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value) {
        setenv(name, value, 1);
    } else {
        unsetenv(name);
    }
#endif
}

static void test_limits(testing & t) {
    const int32_t n_train = 262144;

    t.assert_true("no chat length", !server_forget_init(0, 16384, n_train, 2048).on());
    t.assert_true("below the chat memory", !server_forget_init(8192, 16384, n_train, 2048).on());
    t.assert_true("equal to the chat memory", !server_forget_init(16384, 16384, n_train, 2048).on());
    t.assert_true("one more", server_forget_init(16385, 16384, n_train, 2048).on());
    t.assert_true("no room for two batches", !server_forget_init(65536, 4095, n_train, 2048).on());
    t.assert_true("the memory holds all the model knows", !server_forget_init(int64_t(1) << 40, n_train, n_train, 2048).on());
    t.assert_equal("never longer than the model knows", n_train, server_forget_init(int64_t(1) << 40, 16384, n_train, 2048).n_chat);

    for (const int32_t n_batch : { 32, 512, 2048 }) {
        for (int32_t n_mem = 2 * n_batch; n_mem <= 40 * n_batch; n_mem += 256) {
            const auto lim = server_forget_init(n_train, n_mem, n_train, n_batch);
            if (!t.assert_true("on", lim.on())) {
                return;
            }
            t.assert_true("steps are whole blocks", lim.n_read % 4 == 0 && lim.n_read > 0 && lim.n_read <= n_batch);
            t.assert_true("starts are whole blocks", lim.n_start_max % 4 == 0 && lim.n_start_max > 0);
            t.assert_true("start, newest step and next step fit", lim.n_start_max + 2 * lim.n_read + 3 + SERVER_FORGET_SPARE <= n_mem);
            t.assert_true("start and a full batch fit", lim.n_start_max + n_batch + SERVER_FORGET_SPARE <= n_mem);
        }
    }

    auto lim = server_forget_init(65536, 16384, n_train, 2048);
    t.assert_equal("the slot takes a chat of", 65536, lim.chat_max(16384));
    lim.refused = true;
    t.assert_true("off after a refusal", !lim.on());
    t.assert_equal("then as without forgetting", 16384, lim.chat_max(16384));
}

// the memory of the model keeps its newest tokens (the ring of a trimmed indexer cache: 1024, 2048 or 4096 by the batch size)
static void test_limits_newest(testing & t) {
    const int32_t n_train = 262144;

    // nothing changes for a memory without such a limit, and for one that keeps no more than a step
    for (const int32_t n_mem : { 2048, 4096, 8192, 16384, 65536 }) {
        const auto a = server_forget_init(n_train, n_mem, n_train, 512);
        const auto c = server_forget_init(n_train, n_mem, n_train, 512, a.n_read);
        // the limits of v1.2.5, written out
        const int32_t n_read_old  = std::min(512, (n_mem - SERVER_FORGET_SPARE) / 4) / SERVER_FORGET_BLOCK * SERVER_FORGET_BLOCK;
        const int32_t n_start_old = (n_mem - SERVER_FORGET_SPARE - std::max(2 * n_read_old + SERVER_FORGET_BLOCK, 512)) / SERVER_FORGET_BLOCK * SERVER_FORGET_BLOCK;
        t.assert_true("0 is no limit: the numbers of before", a.on() && a.n_read == n_read_old && a.n_start_max == n_start_old && a.n_newest == a.n_read);
        t.assert_true("a limit of one step changes nothing", c.on() && a.n_start_max == c.n_start_max && c.n_newest == a.n_read);
    }

    // the chat memories of the launcher with a ring of 2048
    auto lim = server_forget_init(n_train, 4096, n_train, 2048, 2048);
    t.assert_true("4096: on", lim.on());
    t.assert_equal("4096: a step", 1020, lim.n_read);
    t.assert_equal("4096: the newest tokens that stay", 2048, lim.n_newest);
    t.assert_equal("4096: the longest start", 1020, lim.n_start_max);

    lim = server_forget_init(n_train, 8192, n_train, 2048, 2048);
    t.assert_equal("8192: the longest start", 4092, lim.n_start_max);

    lim = server_forget_init(n_train, 16384, n_train, 2048, 2048);
    t.assert_equal("16384: as without the limit", server_forget_init(n_train, 16384, n_train, 2048).n_start_max, lim.n_start_max);

    t.assert_true("a ring as long as the chat memory: off", !server_forget_init(n_train, 2048, n_train, 512, 2048).on());
    t.assert_true("a ring of 1024 in 2048: on", server_forget_init(n_train, 2048, n_train, 512, 1024).on());
    t.assert_true("a ring of 4096 in 4096: off", !server_forget_init(n_train, 4096, n_train, 2048, 4096).on());
    t.assert_equal("a ring that is no whole block counts as the next one", 2052, server_forget_init(n_train, 16384, n_train, 2048, 2049).n_newest);

    for (const int32_t n_batch : { 32, 512, 2048 }) {
        for (const int32_t n_ring : { 1024, 2048, 4096 }) {
            for (int32_t n_mem = 2 * n_batch; n_mem <= 40 * n_batch; n_mem += 256) {
                const auto cur = server_forget_init(n_train, n_mem, n_train, n_batch, n_ring);
                if (!cur.on()) {
                    // only when the start, the ring and a step have no room side by side
                    const auto plain = server_forget_init(n_train, n_mem, n_train, n_batch);
                    t.assert_true("off for lack of room only", n_ring + plain.n_read + 4 + 4 + SERVER_FORGET_SPARE > n_mem);
                    continue;
                }
                t.assert_true("steps are whole blocks", cur.n_read % 4 == 0 && cur.n_read > 0 && cur.n_read <= n_batch);
                t.assert_true("starts are whole blocks", cur.n_start_max % 4 == 0 && cur.n_start_max > 0);
                t.assert_true("the newest tokens hold the ring and a step", cur.n_newest >= n_ring && cur.n_newest >= cur.n_read && cur.n_newest % 4 == 0);
                t.assert_true("start, newest tokens and next step fit", cur.n_start_max + cur.n_newest + cur.n_read + 3 + SERVER_FORGET_SPARE <= n_mem);
                t.assert_true("start and a full batch fit", cur.n_start_max + n_batch + SERVER_FORGET_SPARE <= n_mem);
            }
        }
    }
}

static void test_env(testing & t) {
    const auto get = [](const char * value, const char * profile, bool can_forget) {
        set_env("AIDEV_CHAT_LENGTH", value);
        const auto res = server_forget_from_env(profile, can_forget, 16384, 262144, 2048);
        set_env("AIDEV_CHAT_LENGTH", nullptr);
        return res;
    };

    t.assert_true("missing",                    !get(nullptr, "balanced", true).on());
    t.assert_true("0",                          !get("0", "balanced", true).on());
    t.assert_true("no number",                  !get("yes", "balanced", true).on());
    t.assert_true("negative",                   !get("-1", "balanced", true).on());
    t.assert_true("equal to the chat memory",   !get("16384", "balanced", true).on());
    t.assert_true("exact never forgets",        !get("65536", "exact", true).on());
    t.assert_true("a memory that cannot",       !get("65536", "balanced", false).on());
    t.assert_equal("balanced",    65536, get("65536", "balanced", true).n_chat);
    t.assert_equal("exact_fast",  65536, get("65536", "exact_fast", true).n_chat);
    t.assert_equal("no profile",  65536, get("65536", "", true).n_chat);
}

static void test_start(testing & t) {
    t.assert_equal("n_keep of the request",            100, server_forget_start(100, 5000, 2048, 2048));
    t.assert_equal("n_keep < 0 is the whole prompt",  5000, server_forget_start(-1, 5000, 2048, 2048));
    t.assert_equal("first saved state",               2048, server_forget_start(0, 5000, 2048, 2048));
    t.assert_equal("first saved state, no spans",     2048, server_forget_start(0, 5000, 2048, -1));
    t.assert_equal("first saved state is in the chat", 300, server_forget_start(0, 5000, 2048, 300));
    t.assert_equal("no saved state",                   300, server_forget_start(0, 5000, 0, 300));
    t.assert_equal("nothing known",                      0, server_forget_start(0, 5000, 0, -1));
}

static void test_plan(testing & t) {
    const auto lim = server_forget_init(65536, 16384, 262144, 2048);

    t.assert_true("fits", server_forget_plan(lim, {}, 14334, 2048, 2048).empty());

    auto r = server_forget_plan(lim, {}, 14335, 2048, 2048);
    t.assert_equal("one too many: from", 2048, r.p0);
    t.assert_equal("one too many: at least 256", 2048 + 256, r.p1);
    t.assert_equal("gone", 256, r.hole.size());

    r = server_forget_plan(lim, r.hole, 14335 + 257, 2048, 2048);
    t.assert_equal("goes on where it stopped", 2304, r.p0);
    t.assert_equal("the start does not move", 2048, r.hole.lo0);
    t.assert_equal("gone in all", 512, r.hole.size());

    r = server_forget_plan(lim, {}, 16000, 2048, 2048);
    t.assert_equal("more than 256 when more is missing, whole blocks", 1668, r.p1 - r.p0);

    r = server_forget_plan(lim, {}, 14335, 2048, 0);
    t.assert_equal("the first block always stays", 4, r.p0);

    r = server_forget_plan(lim, {}, 14335, 2048, 2045);
    t.assert_equal("the start ends with a whole block", 2048, r.p0);

    r = server_forget_plan(lim, {}, 16380, 2048, 100000);
    t.assert_equal("a start that is too long is cut", lim.n_start_max, r.p0);
    t.assert_true("and the batch fits", r.enough);
    t.assert_true("the newest step stays", r.p1 <= 16380 - 2048);

    // a chat from a file that does not say what is gone: more is counted than there is, so enough goes in any case
    r = server_forget_plan(lim, {}, 40000, 500, 2048);
    t.assert_true("unknown hole: enough", r.enough && 40000 - r.hole.size() + 500 + SERVER_FORGET_SPARE <= 16384);

    r = server_forget_plan(lim, { 14000, 20000 }, 22200, 2048, 2048);
    t.assert_true("a start from a larger chat memory: not enough", !r.enough);

    // a chat memory of 4096 whose model keeps its newest 2048 tokens, and a first message that nearly fills it: the range of a
    // planner that does not know of them reaches into them, the model refuses it and the chat ends
    const auto plain = server_forget_init(65536, 4096, 262144, 2048);
    r = server_forget_plan(plain, {}, 4066, 32, 4040);
    t.assert_true("without the limit: a range that the model refuses", r.p0 == 2044 && r.p1 == 2300 && r.p1 > 4066 - 2048);

    const auto ring = server_forget_init(65536, 4096, 262144, 2048, 2048);
    r = server_forget_plan(ring, {}, 4066, 32, 4040);
    t.assert_equal("with it: the start is cut further", ring.n_start_max, r.p0);
    t.assert_true("with it: the newest tokens stay", r.p1 <= 4066 - 2048 && r.p1 - r.p0 == 256 && r.enough);

    // a step of the prompt when the chat memory is not full yet: little can go, never more than what lies before the newest tokens
    r = server_forget_plan(ring, {}, 3100, 1020, 1020);
    t.assert_true("a small chat: only what lies before the newest tokens", r.p0 == 1020 && r.p1 == 1052 && r.p1 <= 3100 - 2048 && r.enough);
    r = server_forget_plan(ring, {}, 3068, 2000, 1020);
    t.assert_true("nothing lies before them: nothing is asked for, and the step does not fit", r.empty() && !r.enough);
    t.assert_true("the same step without the limit takes a range", !server_forget_plan(plain, {}, 3068, 2000, 1020).empty());

    // 8192: a start of half the memory and a step when 6200 tokens are there. the old range ended 4 tokens inside the ring
    const auto plain_8k = server_forget_init(65536, 8192, 262144, 2048);
    const auto ring_8k  = server_forget_init(65536, 8192, 262144, 2048, 2048);
    r = server_forget_plan(plain_8k, {}, 6200, 2044, 5000);
    t.assert_true("8192 without the limit: refused", r.p0 == 4096 && r.p1 == 4156 && r.p1 > 6200 - 2048);
    r = server_forget_plan(ring_8k, {}, 6200, 2044, 5000);
    t.assert_true("8192 with it", r.p0 == 4092 && r.p1 <= 6200 - 2048 && r.enough);

    server_forget_hole hole = { 2048, 6000 };
    hole.cut(7000);
    t.assert_equal("back to a point behind the hole", 3952, hole.size());
    hole.cut(3001);
    t.assert_equal("back into the hole: the start stays", 2048, hole.lo0);
    t.assert_equal("back into the hole: goes on there", 3001, hole.lo);
    hole.cut(2048);
    t.assert_equal("back to the start: nothing is gone", 0, hole.size());
}

// rule B: more than one part of the chat is gone
static void test_parts(testing & t) {
    using parts = std::vector<std::pair<int32_t, int32_t>>;

    server_forget_hole hole;
    hole.set_parts({}, 100);
    t.assert_true("no part", hole.size() == 0 && hole.lo == 0);

    hole.set_parts({ { 40, 80 } }, 100);
    t.assert_true("one part is what rule A makes", hole.parts.empty() && hole.lo0 == 40 && hole.lo == 80 && hole.size() == 40);

    const parts all = { { 40, 80 }, { 100, 104 }, { 200, 300 } };
    hole.set_parts(all, 1000);
    t.assert_true("three parts", hole.parts == all && hole.lo0 == 40 && hole.lo == 300);
    t.assert_equal("gone in all", 144, hole.size());

    // back to every point of the chat, against a plain count
    for (int32_t n = 0; n <= 310; n++) {
        auto cut = hole;
        cut.cut(n);
        int32_t n_gone = 0;
        for (const auto & part : all) {
            n_gone += std::clamp(n, part.first, part.second) - part.first;
        }
        t.assert_true("back to " + std::to_string(n), cut.size() == n_gone && (n_gone == 0 || (cut.lo0 == 40 && cut.lo == std::min(n, n <= 100 ? 80 : n <= 200 ? 104 : 300))));
        t.assert_true("one part is a plain hole again", cut.parts.empty() == (n <= 100));
    }

    hole.grow(316);
    t.assert_true("rule A goes on behind the last part", hole.size() == 160 && hole.lo == 316 && hole.parts.back().second == 316);

    // with several parts a file says so in its own way, and what a chat of rule A writes stays as it was
    server_tokens a(llama_tokens(5000, 7), false);
    a.hole = { 40, 80 };
    const auto plain = a.serialize();
    a.hole.set_parts({ { 40, 80 } }, 5000);
    t.assert_true("one part: the same file", plain == a.serialize());

    const auto load = [](const std::vector<char> & data) {
        const auto * p = reinterpret_cast<const llama_token *>(data.data());
        return server_tokens::deserialize(llama_tokens(p, p + data.size() / sizeof(llama_token)), false);
    };
    a.hole.set_parts(all, 5000);
    const auto data = a.serialize();
    t.assert_equal("marker, count, two numbers per part instead of the hole", plain.size() - 12 + 8 + 3*8, data.size());
    const auto b = load(data);
    t.assert_true("loaded", b.hole.parts == all && b.hole.size() == 144 && b.hole.lo0 == 40 && b.hole.lo == 300 && b.get_tokens() == a.get_tokens());
    t.assert_true("copied", a.clone().hole.parts == all);

    // numbers that cannot be: refused, never a crash
    const size_t n_ints = data.size() / 4;
    const auto bad = [&](size_t i_back, int32_t value) {
        auto cur = data;
        memcpy(cur.data() + (n_ints - i_back)*4, &value, 4);
        try {
            load(cur);
        } catch (const std::exception &) {
            return true;
        }
        return false;
    };
    t.assert_true("the last part behind the end of the chat", bad(1, 5001));
    t.assert_true("a part that ends before it starts",        bad(1, 200));
    t.assert_true("parts that overlap",                       bad(2, 103));
    t.assert_true("parts that touch",                         bad(2, 104));
    t.assert_true("a negative start",                         bad(6, -4));
    t.assert_true("more parts than numbers",                  bad(7, 4));
    t.assert_true("fewer parts than numbers",                 bad(7, 2));
    t.assert_true("no part",                                  bad(7, 0));
    t.assert_true("a negative count",                         bad(7, -1));
    t.assert_true("a huge count",                             bad(7, INT32_MAX));
}

// rule B: as many tokens go as with rule A, whatever the engine chooses
static void test_plan_by_picks(testing & t) {
    const auto lim = server_forget_init(65536, 16384, 262144, 2048);
    t.assert_true("rule A is the default", !lim.by_picks);

    t.assert_true("fits", server_forget_plan_by_picks(lim, {}, 14334, 2048, 2048).empty());

    auto r = server_forget_plan_by_picks(lim, {}, 14335, 2048, 2048);
    t.assert_equal("one too many: behind the start", 2048, r.p0);
    t.assert_equal("one too many: at least 256", 256, r.p1 - r.p0);
    t.assert_equal("one is enough", 1, r.n_lack);
    t.assert_equal("the newest half stays", 8192, r.n_newest);

    // a long start: the newest half would leave nothing to choose from
    r = server_forget_plan_by_picks(lim, {}, 16380, 2048, 100000);
    t.assert_equal("a start that is too long is cut", lim.n_start_max, r.p0);
    t.assert_true("the newest step stays", r.enough && r.n_newest >= lim.n_read && r.n_newest <= 16380 - r.p1);

    std::mt19937 rng(5);
    int n_long = 0;
    for (int i = 0; i < 20000; i++) {
        const int32_t n_batch = std::vector<int32_t>{ 64, 512, 2048 }[rng() % 3];
        const int32_t n_mem   = n_batch * 2 + (int32_t) (rng() % (n_batch * 10));
        const auto cur = server_forget_init(4 * n_mem, n_mem, 1 << 20, n_batch);

        const int32_t n_start = (int32_t) (rng() % (rng() % 2 ? n_mem : 300));
        const int32_t n_add   = 1 + (int32_t) (rng() % cur.n_read);
        const int32_t n_cells = cur.n_start_max + cur.n_read + (int32_t) (rng() % (n_mem - 1 - cur.n_start_max - cur.n_read));

        // gone before: the same number of tokens, for rule A in one place, for rule B in two
        server_forget_hole one;
        server_forget_hole two;
        const int32_t p0 = std::clamp((n_start + 3) / 4 * 4, 4, cur.n_start_max);
        if (rng() % 3) {
            one = { p0, p0 + 400 };
            two.set_parts({ { p0 + 4, p0 + 104 }, { p0 + 204, p0 + 504 } }, INT32_MAX);
        }
        const int32_t n_have = n_cells + one.size();

        const auto a = server_forget_plan(cur, one, n_have, n_add, n_start);
        const auto b = server_forget_plan_by_picks(cur, two, n_have, n_add, n_start);

        const auto at = "n_mem = " + std::to_string(n_mem) + ", n_batch = " + std::to_string(n_batch) + ", n_have = " + std::to_string(n_have) + ", n_start = " + std::to_string(n_start);
        t.assert_true("as many as rule A: " + at, a.p1 - a.p0 == b.p1 - b.p0 && a.enough == b.enough);
        if (!b.empty()) {
            // blocks can straddle the ends of what may go, so there must be a little more than what goes, or all of it
            const int32_t n_from = n_have - two.size() - (b.p0 - 0) - b.n_newest;
            t.assert_true("there are enough to choose from: " + at, n_from >= b.p1 - b.p0);
            t.assert_true("the newest step stays: " + at, b.n_newest >= cur.n_read && b.n_newest <= std::max(cur.n_read, n_mem / 2));
            n_long += b.n_newest < n_mem / 2;
        }
    }
    t.assert_true("long starts were tested too", n_long > 100);
}

static void test_ends(testing & t) {
    const int32_t n_ctx = 16384;

    const server_forget_limits off;
    for (const int32_t n : { 0, 1, 16381, 16382, 16383, 16384, 20000 }) {
        t.assert_true("off: the chat ends as before", server_forget_chat_full(off, false, {}, n_ctx, n) == (n + 1 >= n_ctx));
        t.assert_equal("off: the drafts are as before", n_ctx - n, server_forget_n_free(off, false, {}, n_ctx, n));
    }
    t.assert_true("off: a reply has no own end", !server_forget_reply_full(off, false, 1000000));

    const auto lim = server_forget_init(65536, n_ctx, 262144, 2048);
    t.assert_true("on: past the chat memory", !server_forget_chat_full(lim, true, {}, n_ctx, 16383));
    t.assert_true("on: one token before the chat length", !server_forget_chat_full(lim, true, {}, n_ctx, 65534));
    t.assert_true("on: at the chat length", server_forget_chat_full(lim, true, {}, n_ctx, 65535));
    t.assert_equal("on: the draft must fit the memory", 1000, server_forget_n_free(lim, true, { 2048, 22048 }, n_ctx, 35384));
    t.assert_equal("on: and the chat length", 10, server_forget_n_free(lim, true, { 2048, 60000 }, n_ctx, 65526));

    t.assert_true("one reply: as many tokens as the memory holds", !server_forget_reply_full(lim, true, n_ctx - 1));
    t.assert_true("one reply: then it ends", server_forget_reply_full(lim, true, n_ctx));

    // refused after something was forgotten: the reply ends when the memory is full, counted without what is gone
    t.assert_true("refused later: goes on", !server_forget_chat_full(lim, false, { 2048, 12048 }, n_ctx, 26382));
    t.assert_true("refused later: ends",     server_forget_chat_full(lim, false, { 2048, 12048 }, n_ctx, 26383));
}

// a file with the start of a chat: only when all of it is in the memory, and stays there
static void test_prefix_file(testing & t) {
    const server_forget_limits off;
    for (const int32_t p : { 64, 12280, 12281, 16383, 200000 }) {
        t.assert_true("off: as before", server_forget_prefix_file(off, false, {}, p));
    }

    for (const int32_t n_mem : { 4096, 5000, 8192, 10010, 16384, 65536 }) {
        for (const int32_t n_batch : { 64, 512, 2048 }) {
            const auto lim = server_forget_init(262144, n_mem, 262144, n_batch);
            const auto at  = "n_mem = " + std::to_string(n_mem) + ", n_batch = " + std::to_string(n_batch);

            t.assert_true("the longest start: " + at, server_forget_prefix_file(lim, true, {}, lim.n_start_max));
            t.assert_true("one more: " + at,         !server_forget_prefix_file(lim, true, {}, lim.n_start_max + 1));

            // room was made before the load, for the few tokens that the slot shared with the prompt
            t.assert_true("loaded: a full batch still fits: " + at, server_forget_plan(lim, {}, lim.n_start_max, n_batch, 0).empty());

            // read in steps, as the server does. true: the first p tokens may be saved
            const auto read = [&](int32_t p, bool on, server_forget_hole & hole) {
                hole = {};
                for (int32_t n_have = 0; n_have < p;) {
                    const int32_t n_add = server_forget_n_read(lim, hole, n_have, p);
                    hole    = server_forget_plan(lim, hole, n_have, n_add, server_forget_start(0, p + 100, 0, p)).hole;
                    n_have += n_add;
                }
                return server_forget_prefix_file(lim, on, hole, p);
            };

            server_forget_hole hole;
            t.assert_true("read whole, saved: " + at, read(lim.n_start_max, true, hole) && hole.size() == 0);
            t.assert_true("longer than the memory, not saved: " + at,             !read(n_mem + 100, true, hole)  && hole.size() > 0);
            t.assert_true("refused after that, still not saved: " + at,           !read(n_mem + 100, false, hole) && hole.size() > 0);
        }
    }

    // a small n_keep of the request: tokens before the end of a short start are gone
    const auto lim = server_forget_init(65536, 16384, 262144, 2048);
    t.assert_true("a hole in a short start", !server_forget_prefix_file(lim, true, { 4, 300 }, 300));

    // the chat goes back to a point before the hole: everything is there again
    server_forget_hole hole = { 2048, 9000 };
    hole.cut(2048);
    t.assert_true("back before the hole", server_forget_prefix_file(lim, true, hole, 2048));
}

// the hole goes where the token list goes
static void test_tokens(testing & t) {
    llama_tokens list(5000);
    for (size_t i = 0; i < list.size(); i++) {
        list[i] = (llama_token) (i % 1000);
    }

    const auto load = [](const std::vector<char> & data) {
        const auto * p = reinterpret_cast<const llama_token *>(data.data());
        return server_tokens::deserialize(llama_tokens(p, p + data.size() / sizeof(llama_token)), false);
    };

    server_tokens a(list, false);
    const auto plain = a.serialize();
    t.assert_equal("without a hole: marker, version, count, tokens, no media", (3 + 5000 + 1) * sizeof(llama_token), plain.size());
    t.assert_equal("loaded: nothing is gone", 0, load(plain).hole.size());

    a.hole = { 1000, 3001 };
    t.assert_equal("copy", 2001, a.clone().hole.size());

    const auto data = a.serialize();
    t.assert_equal("a hole adds 12 bytes at the end", plain.size() + 12, data.size());
    t.assert_true("and changes nothing before", std::equal(plain.begin(), plain.end(), data.begin()));

    auto b = load(data);
    t.assert_equal("loaded: start", 1000, b.hole.lo0);
    t.assert_equal("loaded: end", 3001, b.hole.lo);
    t.assert_true("loaded: tokens", b.get_tokens() == list);

    a.hole = { 1000, 5001 };
    bool thrown = false;
    try {
        load(a.serialize());
    } catch (const std::exception &) {
        thrown = true;
    }
    t.assert_true("a hole behind the end of the chat is refused", thrown);

    b.keep_first(2000);
    t.assert_equal("back into the hole", 1000, b.hole.size());
    b.keep_first(1000);
    t.assert_equal("back to the start", 0, b.hole.size());

    a.hole = { 1000, 3000 };
    a.clear();
    t.assert_equal("cleared", 0, a.hole.size());
}

static void test_json(testing & t) {
    server_slot_stats stats;
    t.assert_true("off: not reported", !stats.to_json().contains("forgotten_tokens"));

    const std::string before = stats.to_json().dump();
    stats.n_forgotten = 0;
    const std::string after = stats.to_json().dump();
    t.assert_equal("on: at the end, the rest stays", before.substr(0, before.size() - 1) + ",\"forgotten_tokens\":0}", after);

    stats.n_draft_tokens = 1;
    stats.n_forgotten    = 512;
    const std::string draft = stats.to_json().dump();
    t.assert_true("after the drafts too", draft.size() > 24 && draft.substr(draft.size() - 24) == ",\"forgotten_tokens\":512}");
}

// one slot with a chat memory of token numbers, driven like the server: go back to a point, read in batches, write with drafts
struct sim {
    testing & t;
    server_forget_limits lim;

    server_forget_hole   hole;
    std::vector<int32_t> cells; // the tokens in the memory, in the order of the chat
    int32_t n_tokens = 0;       // length of the token list
    int32_t n_start  = 0;
    bool    ok       = true;
    int32_t n_ring   = 0;       // the newest tokens that the memory of the model does not let go, 0 = it has no such limit
    bool    quiet    = false;   // a failed check only sets ok

    std::mt19937 picks = std::mt19937(1); // rule B: any block may be the one that is read least often
    int32_t n_forgot = 0;

    void check(const char * what, bool cond) {
        if (!cond && ok) {
            if (!quiet) {
                t.assert_true(std::string(what) + ", n_mem = " + std::to_string(lim.n_mem) + ", n_batch = " + std::to_string(lim.n_batch) +
                        ", n_tokens = " + std::to_string(n_tokens) + ", hole = " + std::to_string(hole.lo0) + " to " + std::to_string(hole.lo), false);
            }
            ok = false;
        }
    }

    int32_t rank(int32_t pos) const {
        return (int32_t) (std::lower_bound(cells.begin(), cells.end(), pos) - cells.begin());
    }

    void free_range(const server_forget_range & r, int32_t n_have) {
        // what the index needs: whole blocks, counted over the tokens that are there, and never the first one
        check("starts with a block", rank(r.p0) % 4 == 0);
        check("ends with a block", rank(r.p1) % 4 == 0);
        check("the first position stays", r.p0 >= 4);
        check("the newest tokens stay", r.p1 <= n_have - lim.n_newest && lim.n_newest >= lim.n_read);
        check("the memory of the model lets the range go", r.p1 <= n_have - n_ring);
        n_forgot += r.p1 - r.p0;
        cells.erase(cells.begin() + rank(r.p0), cells.begin() + rank(r.p1));
        hole = r.hole;
    }

    server_forget_range plan(const server_forget_hole & kept, int32_t n_have, int32_t n_add) const {
        return lim.by_picks ? server_forget_plan_by_picks(lim, kept, n_have, n_add, n_start) : server_forget_plan(lim, kept, n_have, n_add, n_start);
    }

    // what llama_memory_seq_forget_auto() may do, and what server_forget_free_by_picks() makes of it
    void free_blocks(const server_forget_range & r, int32_t n_have) {
        const int32_t n_after = n_tokens - n_have; // they are still there
        const int32_t p_max   = cells.back() - r.n_newest - n_after;
        check("the engine is told to keep what the memory of the model keeps", r.n_newest >= n_ring);

        std::vector<int32_t> blocks;
        for (int32_t j = 1; 4*j + 3 < (int32_t) cells.size() && cells[4*j + 3] <= p_max; j++) {
            if (cells[4*j] >= r.p0) {
                blocks.push_back(j);
            }
        }
        std::shuffle(blocks.begin(), blocks.end(), picks);
        blocks.resize(std::min(blocks.size(), (size_t) (r.p1 - r.p0)/4));
        std::sort(blocks.begin(), blocks.end());

        const int32_t n_freed = 4*(int32_t) blocks.size();
        check("enough blocks went", n_freed >= r.n_lack);
        check("as many as rule A takes", n_freed == r.p1 - r.p0);
        n_forgot += n_freed;

        for (size_t k = blocks.size(); k-- > 0; ) {
            cells.erase(cells.begin() + 4*blocks[k], cells.begin() + 4*blocks[k] + 4);
        }
        std::vector<std::pair<int32_t, int32_t>> parts;
        for (size_t i = 1; i < cells.size(); i++) {
            if (cells[i] != cells[i - 1] + 1) {
                parts.emplace_back(cells[i - 1] + 1, cells[i]);
            }
        }
        hole.set_parts(std::move(parts), n_have);
    }

    void free_plan(const server_forget_range & r, int32_t n_have) {
        if (r.empty()) {
            return;
        }
        if (lim.by_picks) {
            free_blocks(r, n_have);
        } else {
            free_range(r, n_have);
        }
    }

    void add(int32_t n) {
        for (int32_t i = 0; i < n; i++) {
            cells.push_back(n_tokens++);
        }
        check("the memory holds the batch", (int32_t) cells.size() + SERVER_FORGET_SPARE <= lim.n_mem);
        check("the count is right", (int32_t) cells.size() == n_tokens - hole.size());
        check("the start stays", hole.size() == 0 || (rank(hole.lo0) == hole.lo0 && (lim.by_picks || hole.lo0 <= lim.n_start_max)));
        check("whole blocks are gone behind the start", hole.lo0 % 4 == 0);
        check("nothing of the protected start is gone", hole.size() == 0 || hole.lo0 >= std::min(n_start, lim.n_start_max));
    }

    // n_shared: tokens shared with the slot, p <= n_shared: the saved state that is used
    void read(int32_t n_shared, int32_t p, int32_t n_total) {
        bool started = true;
        while (ok && (started || n_tokens < n_total)) {
            const int32_t n_have = started ? n_shared : n_tokens;

            auto kept = hole;
            kept.cut(n_have);

            const int32_t n_add = server_forget_n_read(lim, kept, n_have, n_total);
            const int32_t split = n_add < lim.n_batch ? n_have + n_add : -1;

            const auto r = plan(kept, n_have, n_add);
            check("enough", r.enough);
            free_plan(r, n_have);

            if (started) {
                n_tokens = p;
                hole.cut(p);
                cells.erase(cells.begin() + rank(p), cells.end());
                started = false;
            }

            const int32_t n_end = split >= n_tokens ? split : INT32_MAX;
            add(std::min({ n_total - n_tokens, lim.n_batch, n_end - n_tokens }));
        }
    }

    void write(int32_t n, int32_t n_draft_max, std::mt19937 & rng) {
        for (int32_t i = 0; ok && i < n && !server_forget_chat_full(lim, true, hole, lim.n_mem, n_tokens); ) {
            const auto r = plan(hole, n_tokens, std::min(1 + n_draft_max, lim.n_read));
            check("enough", r.enough);
            free_plan(r, n_tokens);

            const int32_t n_room = server_forget_n_free(lim, true, hole, lim.n_mem, n_tokens) - 2;
            check("a full draft fits, or the chat length is near", n_room >= std::min(n_draft_max, lim.n_read - 1) || lim.n_chat - n_tokens < n_draft_max + 3);

            const int32_t n_draft = std::clamp(n_room, 0, n_draft_max);
            const int32_t n_taken = n_draft > 0 ? (int32_t) (rng() % (n_draft + 1)) : 0;
            const int32_t n_new   = 1 + n_draft;

            add(n_new);

            // the rejected guesses go again
            n_tokens -= n_draft - n_taken;
            cells.resize(cells.size() - (n_draft - n_taken));
            i += 1 + n_taken;
        }
    }
};

static void test_sim(testing & t, bool by_picks) {
    std::mt19937 rng(20261225);

    int32_t n_long = 0; // chats that got longer than their memory
    int32_t n_back = 0; // chats that went back into the forgotten part

    for (int run = 0; run < 400; run++) {
        const int32_t n_batch = std::vector<int32_t>{ 64, 512, 2048 }[rng() % 3];
        const int32_t n_mem   = n_batch * 2 + (int32_t) (rng() % (n_batch * 10));
        const int32_t n_chat  = n_mem * (int32_t) (2 + rng() % 4);
        const int32_t n_draft = std::vector<int32_t>{ 0, 1, 4, 16 }[rng() % 4];

        sim s { t, server_forget_init(n_chat, n_mem, 1 << 20, n_batch), {}, {} };
        if (!t.assert_true("on", s.lim.on())) {
            return;
        }
        s.n_start = (int32_t) (rng() % n_mem); // also longer than allowed
        s.lim.by_picks = by_picks;

        for (int turn = 0; turn < 40 && s.ok; turn++) {
            int32_t p = s.n_tokens;
            int32_t n_shared = p;

            // most turns go on at the end, some at an older point, few start another chat
            const auto dice = rng() % 10;
            if (dice >= 7 && s.n_tokens > 0) {
                n_shared = (int32_t) (rng() % (s.n_tokens + 1));
                p        = dice == 9 ? (int32_t) (rng() % (n_shared + 1)) : n_shared;
            }
            n_back += p > s.hole.lo0 && p < s.hole.lo;

            const int32_t n_total = n_shared + 1 + (int32_t) (rng() % (turn % 5 == 0 ? 2 * n_mem : n_batch));
            if (n_total >= n_chat) {
                p = n_shared = 0;
                s.read(0, 0, 1 + (int32_t) (rng() % n_mem));
            } else {
                s.read(n_shared, p, n_total);
            }

            s.write((int32_t) (rng() % n_batch), n_draft, rng);
            n_long += s.n_tokens > n_mem;
        }
        t.assert_true("run " + std::to_string(run), s.ok);
    }

    t.assert_true("many chats were longer than their memory", n_long > 1000);
    t.assert_true("many went back into the forgotten part", n_back > 100);
}

// the same chats in a memory that keeps its newest tokens: no range ever reaches into them, and every batch still fits
static void test_sim_ring(testing & t, bool by_picks) {
    std::mt19937 rng(20261227);

    int32_t n_long = 0;
    int32_t n_off  = 0; // off only because of the ring
    int32_t n_runs = 0;

    for (int run = 0; run < 600; run++) {
        const int32_t n_batch = std::vector<int32_t>{ 256, 512, 1024, 2048 }[rng() % 4];
        const int32_t n_mem   = std::vector<int32_t>{ 2048, 4096, 8192, 16384 }[rng() % 4] + (rng() % 3 == 0 ? (int32_t) (rng() % 2048) : 0);
        const int32_t n_chat  = n_mem * (int32_t) (2 + rng() % 4);
        const int32_t n_draft = std::vector<int32_t>{ 0, 1, 4, 16 }[rng() % 4];
        const int32_t n_ring  = std::vector<int32_t>{ 1024, 2048, 4096 }[rng() % 3];

        sim s { t, server_forget_init(n_chat, n_mem, 1 << 20, n_batch, std::min(n_ring, n_mem)), {}, {} };
        if (!s.lim.on()) {
            n_off += server_forget_init(n_chat, n_mem, 1 << 20, n_batch).on();
            continue;
        }
        n_runs++;
        s.n_ring  = std::min(n_ring, n_mem);
        s.n_start = (int32_t) (rng() % n_mem); // also longer than allowed
        s.lim.by_picks = by_picks;

        for (int turn = 0; turn < 40 && s.ok; turn++) {
            int32_t p = s.n_tokens;
            int32_t n_shared = p;

            const auto dice = rng() % 10;
            if (dice >= 7 && s.n_tokens > 0) {
                n_shared = (int32_t) (rng() % (s.n_tokens + 1));
                p        = dice == 9 ? (int32_t) (rng() % (n_shared + 1)) : n_shared;
            }

            // some first messages nearly fill the chat memory, as the one that switched forgetting off before
            const int32_t n_new   = turn == 0 && rng() % 3 == 0 ? n_mem - 4 - (int32_t) (rng() % 128) : 1 + (int32_t) (rng() % (turn % 5 == 0 ? 2 * n_mem : n_batch));
            const int32_t n_total = n_shared + n_new;
            if (n_total >= n_chat) {
                p = n_shared = 0;
                s.read(0, 0, 1 + (int32_t) (rng() % n_mem));
            } else {
                s.read(n_shared, p, n_total);
            }

            s.write((int32_t) (rng() % n_batch), n_draft, rng);
            n_long += s.n_tokens > n_mem;
        }
        t.assert_true("run " + std::to_string(run), s.ok);
    }

    // the simulation does catch a planner that does not know what the memory keeps: a first message that nearly fills a chat
    // memory of 4096, then the reply
    for (const bool knows : { false, true }) {
        sim s { t, server_forget_init(16384, 4096, 1 << 20, 2048, knows ? 2048 : 0), {}, {} };
        s.n_ring  = 2048;
        s.n_start = 4040;
        s.quiet   = true;
        s.lim.by_picks = by_picks;
        s.read(0, 0, 4040);
        s.write(96, 0, rng);
        t.assert_true(knows ? "a planner that knows the ring passes" : "a planner that does not know the ring is caught", s.ok == knows);
    }

    t.assert_true("most setups can forget", n_runs > 300);
    t.assert_true("some cannot, and only because the ring fills the chat memory", n_off > 60);
    t.assert_true("many chats were longer than their memory", n_long > 1000);
}

// rule B on chats that go on at their end: the same number of tokens is gone as with rule A, after every step
static void test_sim_same(testing & t) {
    std::mt19937 rng(77);

    for (int run = 0; run < 200; run++) {
        const int32_t n_batch = std::vector<int32_t>{ 64, 512, 2048 }[rng() % 3];
        const int32_t n_mem   = n_batch * 2 + (int32_t) (rng() % (n_batch * 10));
        const int32_t n_chat  = n_mem * 6;

        sim a { t, server_forget_init(n_chat, n_mem, 1 << 20, n_batch), {}, {} };
        a.n_start = (int32_t) (rng() % n_mem);
        sim b = a;
        b.lim.by_picks = true;

        for (int turn = 0; turn < 30 && a.ok && b.ok; turn++) {
            const int32_t n_total = a.n_tokens + 1 + (int32_t) (rng() % (turn % 5 == 0 ? n_mem : n_batch));
            const int32_t n_write = (int32_t) (rng() % n_batch);
            if (n_total + n_write >= n_chat) {
                break;
            }
            auto rng_b = rng;
            a.read(a.n_tokens, a.n_tokens, n_total);
            b.read(b.n_tokens, b.n_tokens, n_total);
            a.write(n_write, 4, rng);
            b.write(n_write, 4, rng_b);
            if (!t.assert_true("the same count, run " + std::to_string(run), a.hole.size() == b.hole.size() && a.n_tokens == b.n_tokens && a.n_forgot == b.n_forgot)) {
                return;
            }
        }
        t.assert_true("run " + std::to_string(run), a.ok && b.ok);
    }
}

int main(int argc, char ** argv) {
    testing t;

    if (argc > 1) {
        t.set_filter(argv[1]);
    }

    t.test("limits",   test_limits);
    t.test("limits_newest", test_limits_newest);
    t.test("env",      test_env);
    t.test("start",    test_start);
    t.test("plan",     test_plan);
    t.test("parts",    test_parts);
    t.test("plan_by_picks", test_plan_by_picks);
    t.test("ends",     test_ends);
    t.test("prefix_file", test_prefix_file);
    t.test("tokens",   test_tokens);
    t.test("json",     test_json);
    t.test("sim",      [](testing & t) { test_sim(t, false); });
    t.test("sim_by_picks", [](testing & t) { test_sim(t, true); });
    t.test("sim_same", test_sim_same);
    t.test("sim_ring", [](testing & t) { test_sim_ring(t, false); });
    t.test("sim_ring_by_picks", [](testing & t) { test_sim_ring(t, true); });

    return t.summary();
}
