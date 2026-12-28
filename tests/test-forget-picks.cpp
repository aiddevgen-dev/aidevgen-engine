// The second rule of forgetting (AIDEV_FORGET_RULE=B): the engine counts which blocks its index picks and frees those with the
// lowest counts (llama_memory_seq_forget_auto).
//
//   test-forget-picks             the log alone, without a model
//   test-forget-picks -m MODEL    also runs MODEL (test-llama-archs -a qwen4exp -s 1 -o DIR): the blocks that go must be the ones
//                                 that a count from outside chooses, made without the engine's own log. And with
//                                 the switch off, every reply and every saved chat must be what the engine gives without all this.
//                                 The switches of the index are read once, so each setting is a process of its own
//   test-forget-picks --bench     what counting costs per step with the sizes of the real model

#include "common.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "llama.h"
#include "llama-cpp.h"

#include "../src/llama-ext.h"
#include "../src/llama-idx-picks.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

#undef NDEBUG
#include <cassert>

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

//
// the log alone
//

static uint32_t pos_of(uint32_t j) {
    return 4*j;
}

static void test_wanted() {
    for (const char * v : { (const char *) nullptr, "", "A", "b", "BB", "1", "0" }) {
        set_env("AIDEV_FORGET_RULE", v);
        assert(!llama_idx_picks::wanted());
    }
    set_env("AIDEV_FORGET_RULE", "B");
    assert(llama_idx_picks::wanted());
    set_env("AIDEV_FORGET_RULE", nullptr);
}

static void test_log() {
    llama_idx_picks log;

    // a new block starts at 0
    log.sync(4, pos_of);
    assert(log.count == std::vector<float>(4, 0.0f));
    log.pick(1);
    log.pick(1);
    log.pick(3, 5);
    log.pick(4); // not there
    log.sync(6, pos_of);
    assert((log.count == std::vector<float>{ 0, 2, 0, 5, 0, 0 }));

    // each 1024 tokens of the chat halve the counts, once
    log.fade(1023);
    assert(log.count[3] == 5.0f);
    log.fade(1024);
    log.fade(1025);
    log.fade(2047);
    assert(log.count[3] == 2.5f && log.count[1] == 1.0f);
    log.fade(4096); // three times 1024 in one step
    assert(log.count[3] == 0.3125f);

    // the end of the chat goes: a block that loses a token starts again
    log.cut(4*5 + 3, 4);
    assert(log.count.size() == 5);
    log.cut(4*4, 4);
    assert(log.count.size() == 4 && log.count[3] == 0.3125f);
    log.cut(4*3 + 1, 4);
    log.sync(4, pos_of);
    assert(log.count[3] == 0.0f && log.count[1] == 0.125f);
    assert(log.n_faded == 0); // the chat passes 1024 again

    // blocks go from the middle: the others keep their counts, the ids are ranks after that
    log = {};
    log.sync(8, pos_of);
    for (uint32_t j = 0; j < 8; ++j) {
        log.pick(j, j);
    }
    log.rm(8, 20); // the blocks 2, 3, 4
    assert((log.count == std::vector<float>{ 0, 1, 5, 6, 7 }));
    assert((log.first == std::vector<llama_pos>{ 0, 4, 20, 24, 28 }));
    log.sync(6, [](uint32_t j) { return j < 2 ? 4*j : 4*(j + 3); });
    log.pick(2);
    assert((log.count == std::vector<float>{ 0, 1, 6, 6, 7, 0 }));

    // blocks that are not what the log thinks: a count stays with the block at the same position
    log.sync(5, [](uint32_t j) { return j == 0 ? 0 : 4*(j + 4); });
    assert((log.count == std::vector<float>{ 0, 6, 6, 7, 0 }) || (log.count == std::vector<float>{ 0, 6, 7, 0, 0 }));
}

static void test_wait() {
    llama_idx_picks log;
    log.sync(255, pos_of);

    // a step at the positions 1021 .. 1025: the guesses from 1023 on are taken back
    for (llama_pos p = 1021; p < 1026; ++p) {
        log.pick_later(p, 10 + (p - 1021), 2);
    }
    log.wait_end = 1026;
    assert(log.count[10] == 0.0f);

    auto taken = log;
    taken.cut(1023, 4);
    assert(taken.flushed()[10] == 2.0f && taken.flushed()[12] == 0.0f);
    assert(taken.count[10] == 0.0f); // looking changes nothing
    taken.flush();
    assert(taken.count[10] == 2.0f && taken.count[11] == 2.0f && taken.count[12] == 0.0f);
    assert(taken.n_faded == 0); // and 1024 was not passed

    log.flush();
    assert(log.count[10] == 1.0f && log.count[14] == 1.0f && log.n_faded == 1);

    // a block goes while a step waits: the step is counted before the ids change
    log.pick_later(1026, 20);
    log.wait_end = 1027;
    log.rm(4*10, 4*12);
    assert(log.count[10] == 1.0f && log.count[18] == 1.0f);
}

static void test_choose() {
    llama_idx_picks log;
    log.sync(10, pos_of);
    log.count = { 0, 3, 1, 1, 0, 1, 9, 1, 0, 0 };

    std::vector<uint32_t> from = { 2, 3, 4, 5, 6, 7 };
    assert((log.choose(from, 1) == std::vector<uint32_t>{ 4 }));
    assert((log.choose(from, 3) == std::vector<uint32_t>{ 2, 3, 4 })); // equal counts: the oldest first
    assert((log.choose(from, 5) == std::vector<uint32_t>{ 2, 3, 4, 5, 7 }));
    assert(log.choose(from, 6) == from && log.choose(from, 100) == from);
    assert(log.choose({}, 5).empty() && log.choose(from, 0).empty());

    using run = std::pair<uint32_t, uint32_t>;
    assert((llama_idx_picks::runs({ 2, 3, 4, 7, 9, 10 }) == std::vector<run>{ { 2, 4 }, { 7, 7 }, { 9, 10 } }));
    assert(llama_idx_picks::runs({}).empty());
}

// against a plain list of all tokens, with every kind of step in any order
static void test_random() {
    struct block { llama_pos first; double n; };

    std::mt19937 rng(1);
    int n_gone = 0;

    for (int run = 0; run < 50; ++run) {
        llama_idx_picks log;
        std::vector<llama_pos> pos;    // the tokens that are left
        std::vector<block>     blocks; // the whole ones
        llama_pos next = 0;
        llama_pos faded = 0;

        const auto whole = [&]() {
            while (blocks.size() < pos.size()/4) {
                blocks.push_back({ pos[blocks.size()*4], 0.0 });
            }
        };

        for (int i = 0; i < 300; ++i) {
            const uint32_t n = 1 + rng() % (i % 7 == 0 ? 700 : 5);
            const uint32_t n_keep = n <= llama_idx_picks::N_WAIT_MAX ? rng() % (n + 1) : n;

            log.flush();
            for (uint32_t k = 0; k < n; ++k) {
                pos.push_back(next + k);
            }
            log.sync((uint32_t) pos.size()/4, [&](uint32_t j) { return pos[4*j]; });

            std::vector<std::pair<llama_pos, uint32_t>> picks;
            for (uint32_t k = 0; k < n; ++k) {
                const uint32_t n_seen = ((uint32_t) pos.size() - n + k + 1)/4;
                for (int q = 0; q < 6 && n_seen > 0; ++q) {
                    picks.emplace_back(next + (llama_pos) k, rng() % n_seen);
                }
            }
            for (const auto & p : picks) {
                if (n <= llama_idx_picks::N_WAIT_MAX) {
                    log.pick_later(p.first, p.second);
                } else {
                    log.pick(p.second);
                }
            }
            if (n <= llama_idx_picks::N_WAIT_MAX) {
                log.wait_end = next + n;
            } else {
                log.fade(next + n);
            }

            // some of a small step are taken back
            next += n_keep;
            pos.resize(pos.size() - (n - n_keep));
            log.cut(next, 4);
            whole();

            // what follows this step: blocks go, then back to an older point. a small step still waits when nothing goes
            const bool      go    = rng() % 10 == 0 && blocks.size() > 80;
            const llama_pos to    = rng() % 40 == 0 ? rng() % (next + 1) : next;
            const llama_pos n_cnt = go || n > llama_idx_picks::N_WAIT_MAX ? next : to;
            for (const auto & p : picks) {
                if (p.first < n_cnt && p.second < blocks.size()) {
                    blocks[p.second].n += 1.0;
                }
            }
            for (; faded < n_cnt/1024; ++faded) {
                for (auto & b : blocks) {
                    b.n *= 0.5;
                }
            }

            // blocks go
            if (go) {
                log.flush();
                log.sync((uint32_t) blocks.size(), [&](uint32_t j) { return pos[4*j]; });
                std::vector<uint32_t> from(blocks.size() - 40);
                std::iota(from.begin(), from.end(), 10);

                auto want = from;
                std::stable_sort(want.begin(), want.end(), [&](uint32_t a, uint32_t b) { return blocks[a].n < blocks[b].n; });
                want.resize(32);
                std::sort(want.begin(), want.end());

                const auto got = log.choose(from, 32);
                assert(got == want);

                std::vector<std::pair<llama_pos, llama_pos>> ranges;
                for (const auto & r : llama_idx_picks::runs(got)) {
                    ranges.emplace_back(pos[4*r.first], pos[4*r.second + 3] + 1);
                }
                for (const auto & r : ranges) {
                    log.rm(r.first, r.second);
                }
                for (size_t k = want.size(); k-- > 0; ) {
                    blocks.erase(blocks.begin() + want[k]);
                    pos.erase(pos.begin() + 4*want[k], pos.begin() + 4*want[k] + 4);
                }
                n_gone += 32;
            }

            // back to an older point
            if (to < next) {
                next = to;
                pos.erase(std::lower_bound(pos.begin(), pos.end(), next), pos.end());
                blocks.resize(std::min(blocks.size(), pos.size()/4));
                log.cut(next, 4);
                faded = std::min(faded, next/1024);
            }

            const auto count = log.flushed();
            for (size_t j = 0; j < blocks.size(); ++j) {
                assert(j >= count.size() ? blocks[j].n == 0.0 : (count[j] == (float) blocks[j].n && log.first[j] == blocks[j].first));
            }
        }
    }
    assert(n_gone > 1000);
}

// ten sparse layers, 512 picks each, as the real model. the ids are random, which is the worst case for the processor cache
static void bench() {
    for (const uint32_t n_blocks : { 4096u, 32768u, 262144u }) {
        for (const uint32_t n_tokens : { 1u, 512u }) {
            llama_idx_picks log;
            log.sync(n_blocks, pos_of);
            std::mt19937 rng(1);
            std::vector<uint32_t> ids(10*512*n_tokens);
            for (auto & id : ids) {
                id = rng() % n_blocks;
            }

            const int n_step = n_tokens == 1 ? 2000 : 20;
            const auto t0 = std::chrono::steady_clock::now();
            for (int s = 0; s < n_step; ++s) {
                log.flush();
                for (size_t i = 0; i < ids.size(); ++i) {
                    if (n_tokens == 1) {
                        log.pick_later(4*n_blocks, ids[i]);
                    } else {
                        log.pick(ids[i]);
                    }
                }
            }
            const auto t1 = std::chrono::steady_clock::now();
            float sum = std::accumulate(log.count.begin(), log.count.end(), 0.0f);
            log.fade(4*n_blocks);
            log.fade(4*n_blocks + 1024*200);
            const auto t2 = std::chrono::steady_clock::now();
            printf("%7u blocks, step of %3u tokens: %.4f ms per step for the counts, %.4f ms per halving (%g)\n", n_blocks, n_tokens,
                    std::chrono::duration<double, std::milli>(t1 - t0).count()/n_step,
                    std::chrono::duration<double, std::milli>(t2 - t1).count()/(n_blocks/256 + 200), sum + log.count[0]);
        }
    }
}

//
// the engine
//

using range = std::pair<llama_pos, llama_pos>;

// what the index picked, seen from outside
struct watcher {
    struct picks {
        int     il;
        int64_t n_top;
        int64_t n_tokens;
        std::vector<int32_t> ids;
    };

    std::vector<picks> seen;
    int  n_kept = 0; // nodes that the graph gives out
    bool on     = false;

    static bool is_top_k(const ggml_tensor * t) {
        return strncmp(t->name, "indexer_top_k-", 14) == 0 && strchr(t->name, ' ') == nullptr;
    }

    static bool on_eval(ggml_tensor * t, bool ask, void * data) {
        auto * w = (watcher *) data;
        if (ask || !is_top_k(t)) {
            return is_top_k(t);
        }
        w->n_kept += (t->flags & GGML_TENSOR_FLAG_OUTPUT) != 0;
        if (w->on) {
            picks p = { atoi(t->name + 14), t->ne[0], t->ne[1], std::vector<int32_t>(t->ne[0]*t->ne[1]) };
            ggml_backend_tensor_get(t, p.ids.data(), 0, p.ids.size()*sizeof(int32_t));
            w->seen.push_back(std::move(p));
        }
        return true;
    }
};

static size_t      g_n_sparse = 0; // sparse layers of the model
static size_t      g_n_shared = 0; // ubatches in which they shared one selection (AIDEV_QSA_SHARE_ALL)
static std::string g_path;         // for files

static llama_context_ptr make(llama_model * model, const char * rule, uint32_t n_ctx, uint32_t n_ubatch, uint32_t n_seq, watcher * w) {
    auto params = llama_context_default_params();
    params.n_ctx           = n_ctx*n_seq;
    params.n_batch         = 2048;
    params.n_ubatch        = n_ubatch;
    params.n_seq_max       = n_seq;
    params.n_rs_seq        = 4;
    params.n_threads       = 4;
    params.n_threads_batch = 4;
    params.type_k          = GGML_TYPE_F16;
    params.type_v          = GGML_TYPE_F16;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    params.no_perf         = true;
    if (w) {
        params.cb_eval           = watcher::on_eval;
        params.cb_eval_user_data = w;
    }

    set_env("AIDEV_FORGET_RULE", rule);
    llama_context_ptr ctx(llama_init_from_model(model, params));
    set_env("AIDEV_FORGET_RULE", nullptr);
    assert(ctx);
    return ctx;
}

// a chat in one context, and the count from outside
struct chat {
    llama_context * ctx;
    int32_t         n_vocab;
    watcher       * w   = nullptr; // null: only the engine counts
    llama_seq_id    seq = 0;

    std::vector<llama_pos> pos   = {}; // the tokens that are left
    std::vector<float>     count = {}; // per whole block
    llama_pos              next  = 0;

    std::vector<float> logits = {}; // of the last step

    llama_token token(uint32_t text, llama_pos p) const {
        // words that come back, so that some blocks are picked more often
        return (llama_token) ((std::mt19937(text*7919 + (p % 97))() >> 4) % n_vocab);
    }

    // n tokens, the last n - n_keep are taken back
    void add(uint32_t text, uint32_t n, uint32_t n_keep) {
        const uint32_t n_batch = llama_n_batch(ctx);
        for (uint32_t i0 = 0; i0 < n; i0 += n_batch) {
            const uint32_t n_cur = std::min(n_batch, n - i0);
            common_batch batch(ctx);
            for (uint32_t i = 0; i < n_cur; ++i) {
                batch.add(token(text, next + i), next + i, seq, i + 1 == n_cur || n <= 8);
            }
            if (w) {
                w->seen.clear();
                w->on = true;
            }
            assert(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
            if (w) {
                w->on = false;
            }

            const float * l = llama_get_logits_ith(ctx, n_cur - 1);
            logits.assign(l, l + n_vocab);

            const uint32_t n_stay = n <= 8 ? n_keep : n_cur;
            if (n_stay < n_cur) {
                assert(llama_memory_seq_rm(llama_get_memory(ctx), seq, next + n_stay, -1));
            }
            seen(n_cur, n_stay);
            next += n_stay;
        }
    }

    void add(uint32_t text, uint32_t n) { add(text, n, n); }

    // the picks by the rule: 1 per pick and layer, not for a block that is not there or newer than the token
    void seen(uint32_t n, uint32_t n_stay) {
        const size_t n_before = pos.size();
        for (uint32_t i = 0; i < n_stay; ++i) {
            pos.push_back(next + i);
        }
        count.resize(pos.size()/4, 0.0f);
        if (!w) {
            return;
        }

        // one entry per ubatch and sparse layer, or one per ubatch that stands for all layers
        size_t i_tok = 0;
        for (size_t i = 0; i < w->seen.size(); ) {
            const int64_t n_ub = w->seen[i].n_tokens;
            size_t n_same = 1;
            while (i + n_same < w->seen.size() && w->seen[i + n_same].il > w->seen[i + n_same - 1].il) {
                ++n_same;
            }
            assert(n_same == g_n_sparse || n_same == 1);
            g_n_shared += n_same < g_n_sparse;
            for (size_t k = i; k < i + n_same; ++k) {
                const auto & p = w->seen[k];
                for (int64_t r = 0; r < p.n_tokens; ++r) {
                    const size_t i_pos = i_tok + r;
                    if (i_pos >= n_stay) {
                        continue; // taken back
                    }
                    for (int64_t q = 0; q < p.n_top; ++q) {
                        const int32_t id = p.ids[r*p.n_top + q];
                        if (id >= 0 && (size_t) id*4 + 4 <= n_before + i_pos + 1) {
                            count[id] += (float) (g_n_sparse/n_same);
                        }
                    }
                }
            }
            // each 1024 tokens of the chat, after the ubatch that passes them
            const llama_pos p0 = next + (llama_pos) std::min<size_t>(i_tok, n_stay);
            const llama_pos p1 = next + (llama_pos) std::min<size_t>(i_tok + n_ub, n_stay);
            for (llama_pos k = p0/1024; k < p1/1024; ++k) {
                for (auto & c : count) {
                    c *= 0.5f;
                }
            }
            i_tok += n_ub;
            i     += n_same;
        }
        assert(i_tok == n);
    }

    // the blocks that must go, as the parts of the chat that are missing after that
    std::vector<range> expect(int32_t n, llama_pos p_start, int32_t n_newest) const {
        std::vector<uint32_t> from;
        for (uint32_t j = 1; j < pos.size()/4; ++j) {
            if (pos[4*j] >= p_start && pos[4*j + 3] <= pos.back() - n_newest) {
                from.push_back(j);
            }
        }
        std::stable_sort(from.begin(), from.end(), [&](uint32_t a, uint32_t b) { return count[a] < count[b]; });
        from.resize(std::min<size_t>(from.size(), (n + 3)/4));

        auto left = pos;
        std::sort(from.begin(), from.end());
        for (size_t k = from.size(); k-- > 0; ) {
            left.erase(left.begin() + 4*from[k], left.begin() + 4*from[k] + 4);
        }
        return gaps_of(left);
    }

    static std::vector<range> gaps_of(const std::vector<llama_pos> & left) {
        std::vector<range> res;
        for (size_t i = 1; i < left.size(); ++i) {
            if (left[i] != left[i - 1] + 1) {
                res.emplace_back(left[i - 1] + 1, left[i]);
            }
        }
        return res;
    }

    std::vector<range> gaps() const {
        std::vector<llama_pos> buf(2);
        const int32_t n = llama_memory_seq_gaps(llama_get_memory(ctx), seq, buf.data(), 1);
        buf.resize(2*std::max(n, 1));
        assert(llama_memory_seq_gaps(llama_get_memory(ctx), seq, buf.data(), n) == n);
        std::vector<range> res;
        for (int32_t i = 0; i < n; ++i) {
            res.emplace_back(buf[2*i], buf[2*i + 1]);
        }
        return res;
    }

    // the list after the engine freed something
    void take(const std::vector<range> & all) {
        std::vector<llama_pos> left;
        std::vector<float>     left_count;
        for (size_t i = 0; i < pos.size(); ++i) {
            const bool gone = std::any_of(all.begin(), all.end(), [&](const range & r) { return pos[i] >= r.first && pos[i] < r.second; });
            if (!gone) {
                left.push_back(pos[i]);
                if (i % 4 == 3) {
                    left_count.push_back(count[i/4]);
                }
            }
        }
        pos   = std::move(left);
        count = std::move(left_count);
        assert(gaps_of(pos) == all);
    }

    int32_t forget(int32_t n, llama_pos p_start, int32_t n_newest) {
        const auto want = w ? expect(n, p_start, n_newest) : std::vector<range>();
        const size_t n_before = pos.size();

        const int32_t res = llama_memory_seq_forget_auto(llama_get_memory(ctx), seq, n, p_start, n_newest);
        assert(res >= 0 && res % 4 == 0);

        const auto got = gaps();
        assert(!w || got == want);
        take(got);
        assert(pos.size() + res == n_before);
        return res;
    }

    // the same parts go by hand, for a context that does not count
    void forget_as(const std::vector<range> & all) {
        for (const auto & r : all) {
            assert(llama_memory_seq_rm(llama_get_memory(ctx), seq, r.first, r.second));
        }
        take(all);
    }

    void back(llama_pos p) {
        next = p;
        pos.erase(std::lower_bound(pos.begin(), pos.end(), p), pos.end());
        count.resize(pos.size()/4);
    }

    std::vector<uint8_t> save(llama_state_seq_flags flags = 0) const {
        std::vector<uint8_t> res(llama_state_seq_get_size_ext(ctx, seq, flags));
        assert(!res.empty());
        assert(llama_state_seq_get_data_ext(ctx, res.data(), res.size(), seq, flags) == res.size());
        return res;
    }

    void load(const std::vector<uint8_t> & state, llama_state_seq_flags flags = 0) {
        assert(llama_state_seq_set_data_ext(ctx, state.data(), state.size(), seq, flags) == state.size());
    }
};

struct writer {
    std::ofstream out;

    void operator()(const chat & c) {
        out.write((const char *) c.logits.data(), c.logits.size()*sizeof(float));
        for (const auto & r : c.gaps()) {
            out.write((const char *) &r, sizeof(r));
        }
    }
};

static size_t size_counts(const chat & c) {
    return 4*sizeof(uint32_t) + c.pos.size()/4*sizeof(float); // magic, sequences, sequence, blocks
}

static std::vector<uint8_t> state_with_zeros(std::vector<uint8_t> state, const chat & c) {
    std::vector<uint32_t> add(size_counts(c)/sizeof(uint32_t), 0);
    add[0] = 0x4b434950; // "PICK"
    add[1] = 1;
    add[3] = (uint32_t) c.pos.size()/4;
    state.insert(state.end(), (const uint8_t *) add.data(), (const uint8_t *) (add.data() + add.size()));
    return state;
}

// a chat of four times its memory. A does not count and loses the same parts by hand, B does both itself
static void run_long(llama_model * model, uint32_t n_ubatch, writer & out) {
    const uint32_t n_ctx   = 4096;
    const uint32_t n_start = 200;
    const int32_t  n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    watcher wa;
    watcher wb;
    auto ctx_a = make(model, "A", n_ctx, n_ubatch, 1, &wa);
    auto ctx_b = make(model, "B", n_ctx, n_ubatch, 1, &wb);
    auto ctx_p = make(model, "B", n_ctx, n_ubatch, 1, nullptr); // nobody looks in from outside
    chat a = { ctx_a.get(), n_vocab };
    chat b = { ctx_b.get(), n_vocab, &wb };
    chat p = { ctx_p.get(), n_vocab };
    chat * all[] = { &a, &b, &p };

    assert(llama_memory_seq_forget_auto(llama_get_memory(a.ctx), 0, 0, 0, 0) == -1);
    assert(llama_memory_seq_forget_auto(llama_get_memory(a.ctx), 0, 100, 0, 0) == -1);
    assert(llama_memory_seq_forget_auto(llama_get_memory(b.ctx), 0, 100, 0, 0) == 0); // an empty chat
    assert(llama_memory_seq_forget_auto(llama_get_memory(b.ctx), 5, 100, 0, 0) == -1);
    assert(llama_state_seq_compat_id(a.ctx) == llama_state_seq_compat_id(b.ctx));

    std::mt19937 rng(3);
    int n_forgot = 0;
    int n_parts  = 0;

    const auto step = [&](uint32_t text, uint32_t n, uint32_t n_keep) {
        for (chat * c : all) {
            c->add(text, n, n_keep);
        }
        assert(a.logits == b.logits && a.logits == p.logits);
        assert(b.gaps() == p.gaps() && a.gaps() == b.gaps());
        out(b);
    };
    const auto forget = [&](int32_t n, llama_pos p_start, int32_t n_newest) {
        const int32_t res = b.forget(n, p_start, n_newest);
        assert(p.forget(n, p_start, n_newest) == res);
        a.forget_as(b.gaps());
        n_forgot += res;
        n_parts = std::max(n_parts, (int) b.gaps().size());
        return res;
    };

    step(1, 1800, 1800);
    assert(b.forget(0, n_start, 0) == 0 && b.forget(300, 1800, 0) == 0 && b.forget(300, 0, 1800) == 0);

    for (uint32_t i = 0; b.next < (llama_pos) (4*n_ctx); ++i) {
        // a prompt in pieces, single words, words with guesses that are taken back
        const uint32_t n = 100 + rng() % 900;
        while (b.pos.size() + n + 40 > n_ctx) {
            assert(forget(std::max<int32_t>(256, (int32_t) (b.pos.size() + n + 40 - n_ctx)), n_start, n_ctx/2) >= 256);
        }
        step(2 + i, n, n);
        for (int k = 0; k < 5; ++k) {
            step(2 + i, 1, 1);
        }
        for (int k = 0; k < 6; ++k) {
            step(2 + i, 5, 1 + rng() % 5);
        }
    }
    assert(n_forgot > (int) (2*n_ctx) && n_parts > 10);

    // room for what follows
    assert(forget(1200, n_start, n_ctx/2) == 1200);

    // the graph gives the picks out only when they are counted
    assert(wa.n_kept == 0 && wb.n_kept > 0);

    // the counts are the end of the state, all before it is what an engine without them writes
    const auto state_a = a.save();
    const auto state_b = b.save();
    assert(state_b.size() == state_a.size() + size_counts(b));
    assert(std::equal(state_a.begin(), state_a.end(), state_b.begin()));
    assert(p.save() == state_b);
    assert(a.save(LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == b.save(LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
    assert(llama_state_seq_compat_id(a.ctx) == llama_state_seq_compat_id(b.ctx));

    // with the counts into an engine that does not count: the chat goes on, and what it saves is as if it had read them itself
    {
        auto ctx = make(model, nullptr, n_ctx, n_ubatch, 1, nullptr);
        chat c = a;
        c.ctx = ctx.get();
        c.load(state_b);
        assert(c.save() == state_a);
        chat a2 = a;
        a2.add(50, 30);
        c.add(50, 30);
        assert(a2.logits == c.logits);
        a.load(state_a);
    }

    // saved and loaded, in memory and through a file with something after it: the same blocks go
    const int32_t n_go = 512;
    const auto want = b.expect(n_go, n_start, n_ctx/2);
    const std::string path = g_path + ".state";
    for (int how = 0; how < 3; ++how) {
        watcher w;
        auto ctx = make(model, "B", 2*n_ctx, n_ubatch, 1, &w);
        chat c = b;
        c.ctx = ctx.get();
        c.w   = &w;
        if (how == 0) {
            c.load(state_b);
        } else {
            const size_t n = llama_state_seq_save_file(how == 1 ? b.ctx : a.ctx, path.c_str(), 0, nullptr, 0);
            assert(n > 0);
            std::ofstream(path, std::ios::binary | std::ios::app) << "something of the server";
            llama_token tok = 0;
            size_t n_tok = 0;
            assert(llama_state_seq_load_file(c.ctx, path.c_str(), 0, &tok, 1, &n_tok) == n);
            if (how == 2) {
                std::fill(c.count.begin(), c.count.end(), 0.0f); // from an engine that did not count: the oldest go
            }
        }
        assert(c.save() == (how == 2 ? state_with_zeros(state_a, c) : state_b));
        c.forget(n_go, n_start, n_ctx/2);
        assert(how == 2 ? c.gaps() != want : c.gaps() == want);
        c.add(60, 700);
        c.add(60, 5, 2);
        c.forget(n_go, n_start, n_ctx/2);
        out(c);
    }
    std::remove(path.c_str());

    // the whole context
    {
        std::vector<uint8_t> data(llama_state_get_size(b.ctx));
        assert(llama_state_get_data(b.ctx, data.data(), data.size()) == data.size());
        for (const char * rule : { "B", "A" }) {
            auto ctx = make(model, rule, n_ctx, n_ubatch, 1, nullptr);
            assert(llama_state_set_data(ctx.get(), data.data(), data.size()) == data.size());
            chat c = b;
            c.ctx = ctx.get();
            assert(c.save() == (*rule == 'B' ? state_b : state_a));
        }
    }

    // back to an older point, then on: with a saved state of the running part, as the server does
    {
        const auto ckpt = b.save(LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        const llama_pos at = b.next;
        for (int i = 0; i < 3; ++i) {
            b.forget(600, n_start, 1500);
            b.add(70 + i, 900);
            b.forget(400, n_start, 1500);
            b.load(ckpt, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            assert(llama_memory_seq_rm(llama_get_memory(b.ctx), 0, at, -1));
            b.back(at);
            b.add(80 + i, 3);
            b.add(80 + i, 200);
            b.load(ckpt, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            assert(llama_memory_seq_rm(llama_get_memory(b.ctx), 0, at, -1));
            b.back(at);
            out(b);
        }
    }

    // all of it goes, another chat starts at 0
    llama_memory_clear(llama_get_memory(b.ctx), true);
    b.back(0);
    b.add(90, 1500);
    b.forget(256, 8, 1200);
    assert(llama_memory_seq_rm(llama_get_memory(b.ctx), 0, -1, -1));
    b.back(0);
    b.add(91, 3000);
    b.forget(256, 8, 1200);
    out(b);
}

// two chats in one step: each counts for itself. and a copy of a chat takes the counts along
static void run_two(llama_model * model, writer & out) {
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    watcher w0;
    watcher w1;
    auto ctx  = make(model, "B", 4096, 512, 3, nullptr);
    auto ctx0 = make(model, "B", 4096, 512, 1, &w0);
    auto ctx1 = make(model, "B", 4096, 512, 1, &w1);
    chat two[] = { { ctx.get(), n_vocab, nullptr, 0 }, { ctx.get(), n_vocab, nullptr, 1 } };
    chat one[] = { { ctx0.get(), n_vocab, &w0 },       { ctx1.get(), n_vocab, &w1 } };

    // read one after the other, not equally long, then words of both in one step
    for (int s = 0; s < 2; ++s) {
        two[s].add(s, 2600 + 333*s);
        one[s].add(s, 2600 + 333*s);
    }
    for (int i = 0; i < 40; ++i) {
        const uint32_t n = 1 + i % 5;
        common_batch batch(ctx.get());
        for (auto & c : two) {
            for (uint32_t k = 0; k < n; ++k) {
                batch.add(c.token(10 + c.seq, c.next + k), c.next + k, c.seq, true);
            }
        }
        assert(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
        for (int s = 0; s < 2; ++s) {
            two[s].seen(n, n);
            two[s].next += n;
            one[s].add(10 + s, n);
        }
    }

    auto * mem = llama_get_memory(ctx.get());
    llama_memory_seq_cp(mem, 1, 2, -1, -1);
    chat copy = two[1];
    copy.seq = 2;

    for (int s = 0; s < 2; ++s) {
        const auto want = one[s].expect(1000, 100, 1100);
        one[s].forget(1000, 100, 1100);
        assert(one[s].gaps() == want);
        assert(two[s].forget(1000, 100, 1100) == 1000);
        assert(two[s].gaps() == want);
        out(one[s]);
    }
    copy.forget(1000, 100, 1100);
    assert(copy.gaps() == one[1].gaps());

    // all three in one state
    std::vector<uint8_t> data(llama_state_get_size(ctx.get()));
    assert(llama_state_get_data(ctx.get(), data.data(), data.size()) == data.size());
    auto ctx2 = make(model, "B", 4096, 512, 3, nullptr);
    assert(llama_state_set_data(ctx2.get(), data.data(), data.size()) == data.size());
    for (int s = 0; s < 2; ++s) {
        chat c = two[s];
        c.ctx = ctx2.get();
        c.forget(400, 100, 1100);
        one[s].forget(400, 100, 1100);
        assert(c.gaps() == one[s].gaps());
    }
}

static int run_model(const std::string & path_model, const std::string & path_out) {
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level == GGML_LOG_LEVEL_ERROR) {
            fputs(text, stderr);
        }
    }, nullptr);
    llama_backend_init();

    // select 64 blocks only, so that the scores decide. up to there all of them are taken, and the layers can share that
    llama_model_kv_override overrides[2] = {};
    overrides[0].tag     = LLAMA_KV_OVERRIDE_TYPE_INT;
    overrides[0].val_i64 = 256;
    snprintf(overrides[0].key, sizeof(overrides[0].key), "qwen4exp.attention.indexer.top_k");

    ggml_backend_dev_t devs[] = { nullptr };

    auto params = llama_model_default_params();
    params.devices      = devs;
    params.n_gpu_layers = 0;
    params.kv_overrides = overrides;

    llama_model_ptr model(llama_model_load_from_file(path_model.c_str(), params));
    if (!model) {
        fprintf(stderr, "failed to load %s\n", path_model.c_str());
        return 1;
    }

    g_path = path_out;

    // the sparse layers, counted in a step that does not share the selection
    {
        watcher w;
        auto ctx = make(model.get(), nullptr, 4096, 512, 1, &w);
        chat c = { ctx.get(), llama_vocab_n_tokens(llama_model_get_vocab(model.get())) };
        c.add(0, 500);
        w.on = true;
        c.add(0, 1);
        g_n_sparse = w.seen.size();
        assert(g_n_sparse > 0);
    }

    writer out;
    out.out.open(path_out, std::ios::binary);

    run_long(model.get(), 512, out);
    run_long(model.get(),  64, out);
    run_two (model.get(), out);
    printf("  %zu sparse layers, %zu steps with one selection for all of them\n", g_n_sparse, g_n_shared);

    out.out.close();
    return out.out ? 0 : 1;
}

static std::string read_all(const std::string & path) {
    std::ifstream in(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

int main(int argc, char ** argv) {
    if (argc == 2 && std::string(argv[1]) == "--bench") {
        bench();
        return 0;
    }
    if (argc == 4 && std::string(argv[1]) == "--run") {
        return run_model(argv[2], argv[3]);
    }

    test_wanted();
    test_log();
    test_wait();
    test_choose();
    test_random();
    printf("the pick log: ok\n");

    if (argc != 3 || std::string(argv[1]) != "-m") {
        return 0;
    }

    // the smaller index and the shared selection change neither a reply nor what is forgotten
    std::string first;
    bool ok = true;
    int  i  = 0;
    for (const char * trim : { "0", "1" }) {
        for (const char * share : { "0", "1" }) {
            set_env("AIDEV_IDXCACHE_TRIM", trim);
            set_env("AIDEV_QSA_SHARE_ALL", share);

            const std::string out = std::string(argv[2]) + ".forget-picks." + std::to_string(i++);
            std::string cmd = std::string("\"") + argv[0] + "\" --run \"" + argv[2] + "\" \"" + out + "\"";
#ifdef _WIN32
            cmd = "\"" + cmd + "\""; // cmd.exe strips the outer quotes
#endif
            fflush(stdout);
            const bool ran = std::system(cmd.c_str()) == 0;
            const auto cur = read_all(out);
            first = first.empty() ? cur : first;
            const bool same = ran && !cur.empty() && cur == first;
            printf("AIDEV_IDXCACHE_TRIM=%s AIDEV_QSA_SHARE_ALL=%s: %s, %zu bytes, %s\n", trim, share, ran ? "ran" : "FAILED", cur.size(), same ? "the same" : "NOT the same");
            ok = ok && same;
            std::remove(out.c_str());
        }
    }

    printf("%s\n", ok ? "ok" : "FAILED");
    return ok ? 0 : 1;
}
