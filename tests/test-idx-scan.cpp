// The faster scan of the block index of a very long chat (AIDEV_IDX_SCAN4, src/llama-idx-scan.h) against the plain graph: the scores
// must be the same bit for bit, and the best blocks the same numbers in the same order, also where scores are equal.
//
//   test-idx-scan                   made-up keys, up to a chat of 1m tokens
//   test-idx-scan -m MODEL          also runs test-idxcache-trim (in the same folder) on MODEL with and without the switch: logits,
//                                   scores, picks and stored chats must be the same bytes
//   test-idx-scan --keys DIR        keys and question vectors saved from a real chat (scan_TEXT_indexer_k-3.bin)
//   test-idx-scan --bench [THREADS..]  how long both take. A test program without a model: an estimate, not a speed of the engine

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include "../src/llama-idx-blocks.h"
#include "../src/llama-idx-scan.h"
#include "../src/llama-kv-row-map.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <random>
#include <string>
#include <vector>

#undef NDEBUG
#include <cassert>

static constexpr int64_t N_EMBD = 128;
static constexpr int64_t N_TOP  = 512; // blocks a sparse layer reads

static ggml_backend_t g_cpu;

static void set_threads(int n) {
    auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(g_cpu));
    auto * fun = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
    assert(fun);
    fun(g_cpu, n);
}

// the index of a chat and the question vectors of one step
struct chat {
    int64_t n_head   = 4;
    int64_t n_tokens = 1;

    std::vector<float>   keys; // [N_EMBD, rows]
    std::vector<int32_t> rows; // the row of each block
    std::vector<float>   q;    // [N_EMBD, n_head, n_tokens]
    std::vector<uint8_t> seen; // [blocks, n_tokens], empty: every token sees every block

    int64_t n_rows()   const { return (int64_t) keys.size()/N_EMBD; }
    int64_t n_blocks() const { return (int64_t) rows.size(); }

    void put_in_order() {
        rows.resize(n_rows());
        for (size_t i = 0; i < rows.size(); ++i) {
            rows[i] = (int32_t) i;
        }
    }
};

// a graph of the scan of n_layer sparse layers, plain or fast. Every layer has its own keys, the rest is shared as in the engine
struct scan {
    ggml_context_ptr        ctx_in;
    ggml_context_ptr        ctx;
    ggml_backend_buffer_ptr buf_in;
    ggml_gallocr_ptr        galloc;
    ggml_cgraph *           gf;

    std::vector<ggml_tensor *> score;
    std::vector<ggml_tensor *> top;

    scan(const std::vector<const chat *> & layers, ggml_type type, bool fast, bool keep_scores) {
        const int     n_layer  = (int) layers.size();
        const chat &  c0       = *layers[0];
        const int64_t n_blocks = c0.n_blocks();
        const int64_t n_tokens = c0.n_tokens;

        ctx_in.reset(ggml_init({ (size_t) (2*n_layer + 4)*ggml_tensor_overhead(), nullptr, true }));
        ctx.reset(ggml_init({ (size_t) (16*n_layer)*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true }));

        ggml_tensor * rows = ggml_new_tensor_1d(ctx_in.get(), GGML_TYPE_I32, n_blocks);
        ggml_tensor * w    = ggml_new_tensor_2d(ctx_in.get(), GGML_TYPE_F32, c0.n_head, n_tokens);
        ggml_tensor * mask = ggml_new_tensor_2d(ctx_in.get(), GGML_TYPE_F16, n_blocks, n_tokens);

        std::vector<ggml_tensor *> keys;
        std::vector<ggml_tensor *> q;
        for (const chat * c : layers) {
            assert(c->n_blocks() == n_blocks && c->n_tokens == n_tokens && c->n_head == c0.n_head);
            keys.push_back(ggml_new_tensor_2d(ctx_in.get(), type, N_EMBD, c->n_rows()));
            q.push_back(ggml_new_tensor_3d(ctx_in.get(), GGML_TYPE_F32, N_EMBD, c->n_head, n_tokens));
        }
        buf_in.reset(ggml_backend_alloc_ctx_tensors(ctx_in.get(), g_cpu));
        assert(buf_in);

        memcpy(rows->data, c0.rows.data(), ggml_nbytes(rows));
        for (int64_t i = 0; i < ggml_nelements(w); ++i) {
            ((float *) w->data)[i] = 1.0f/sqrtf((float) N_EMBD);
        }
        for (int64_t i = 0; i < ggml_nelements(mask); ++i) {
            ((ggml_fp16_t *) mask->data)[i] = ggml_fp32_to_fp16(c0.seen.empty() || c0.seen[i] ? 0.0f : -INFINITY);
        }
        for (int il = 0; il < n_layer; ++il) {
            const chat & c = *layers[il];
            if (type == GGML_TYPE_F32) {
                memcpy(keys[il]->data, c.keys.data(), ggml_nbytes(keys[il]));
            } else {
                ggml_quantize_chunk(type, c.keys.data(), keys[il]->data, 0, c.n_rows(), N_EMBD, nullptr);
            }
            memcpy(q[il]->data, c.q.data(), ggml_nbytes(q[il]));
        }

        gf = ggml_new_graph(ctx.get());
        const int64_t k = std::min(N_TOP, n_blocks);
        for (int il = 0; il < n_layer; ++il) {
            ggml_tensor * s;
            ggml_tensor * t;
            if (fast) {
                s = llama_idx_scan4_score(ctx.get(), q[il], keys[il], rows, w, mask);
                t = llama_idx_scan4_top_k(ctx.get(), s, k);
            } else {
                ggml_tensor * pooled = ggml_get_rows(ctx.get(), keys[il], rows);
                pooled = ggml_reshape_3d(ctx.get(), pooled, N_EMBD, 1, n_blocks);
                s = ggml_lightning_indexer(ctx.get(), q[il], pooled, w, mask);
                t = ggml_top_k(ctx.get(), s, k);
            }
            if (keep_scores) {
                ggml_set_output(s);
            }
            ggml_set_output(t);
            ggml_build_forward_expand(gf, t);
            score.push_back(s);
            top.push_back(t);
        }
        for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
            assert(ggml_backend_supports_op(g_cpu, ggml_graph_node(gf, i)));
        }
        galloc.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(g_cpu)));
        assert(ggml_gallocr_alloc_graph(galloc.get(), gf));
    }

    void run() {
        assert(ggml_backend_graph_compute(g_cpu, gf) == GGML_STATUS_SUCCESS);
    }
};

static int g_checks = 0;
static int g_equal  = 0; // rows with equal scores among the best or at the border

static void check(const chat & c, ggml_type type, const std::vector<int> & threads, const char * what) {
    scan plain({ &c }, type, false, true);
    scan fast ({ &c }, type, true,  true);

    set_threads(threads.back());
    plain.run();

    const int64_t k = plain.top[0]->ne[0];
    for (int64_t t = 0; t < c.n_tokens; ++t) {
        std::vector<float> s((const float *) plain.score[0]->data + t*c.n_blocks(), (const float *) plain.score[0]->data + (t + 1)*c.n_blocks());
        std::partial_sort(s.begin(), s.begin() + std::min<int64_t>(k + 1, s.size()), s.end(), std::greater<float>());
        g_equal += std::adjacent_find(s.begin(), s.begin() + std::min<int64_t>(k + 1, s.size())) != s.begin() + std::min<int64_t>(k + 1, s.size());
    }

    for (int n : threads) {
        set_threads(n);
        memset(fast.score[0]->data, 0xAA, ggml_nbytes(fast.score[0]));
        memset(fast.top[0]->data,   0xAA, ggml_nbytes(fast.top[0]));
        fast.run();
        const bool same_scores = memcmp(plain.score[0]->data, fast.score[0]->data, ggml_nbytes(fast.score[0])) == 0;
        const bool same_picks  = memcmp(plain.top[0]->data,   fast.top[0]->data,   ggml_nbytes(fast.top[0]))   == 0;
        if (!same_scores || !same_picks) {
            fprintf(stderr, "FAILED: %s, %s keys, %lld blocks, %lld tokens, %d threads: scores %s, picks %s\n", what, ggml_type_name(type),
                    (long long) c.n_blocks(), (long long) c.n_tokens, n, same_scores ? "the same" : "DIFFER", same_picks ? "the same" : "DIFFER");
            exit(1);
        }
        ++g_checks;
    }
}

//
// made-up keys
//

static void norm(float * x) { // to a mean square of 1, as the engine stores them
    float sum = 0.0f;
    for (int i = 0; i < N_EMBD; ++i) {
        sum += x[i]*x[i];
    }
    const float f = sum > 0.0f ? sqrtf(N_EMBD/sum) : 0.0f;
    for (int i = 0; i < N_EMBD; ++i) {
        x[i] *= f;
    }
}

struct maker {
    std::mt19937 rng;

    explicit maker(uint32_t seed) : rng(seed) {}

    // sum of 4 uniform numbers, near enough to a normal one and quick
    float noise() {
        const uint32_t a = rng();
        return (((a & 255) + ((a >> 8) & 255) + ((a >> 16) & 255) + (a >> 24)) - 510.0f)/147.0f;
    }

    void random(std::vector<float> & x, int64_t n) {
        x.resize(n*N_EMBD);
        for (int64_t i = 0; i < n; ++i) {
            for (int j = 0; j < N_EMBD; ++j) {
                x[i*N_EMBD + j] = noise();
            }
            norm(&x[i*N_EMBD]);
        }
    }

    // like the keys of a real chat: one direction that all share, a subject that lasts for some blocks, and each block's own part
    void like_real(chat & c, int64_t n) {
        std::vector<float> subject;
        std::vector<float> all;
        random(subject, 64);
        random(all, 1);
        random(c.keys, n);
        int64_t s = 0;
        for (int64_t i = 0; i < n; ++i) {
            if (rng() % 40 == 0) {
                s = rng() % 64;
            }
            float * x = &c.keys[i*N_EMBD];
            for (int j = 0; j < N_EMBD; ++j) {
                x[j] = 0.7f*x[j] + 0.5f*all[j] + 0.6f*subject[s*N_EMBD + j];
            }
            norm(x);
        }
        random(c.q, c.n_head*c.n_tokens);
        for (int64_t i = 0; i < c.n_head*c.n_tokens; ++i) {
            const int64_t u = (i % c.n_head)*7 % 64; // the tokens of a step ask for much the same
            for (int j = 0; j < N_EMBD; ++j) {
                c.q[i*N_EMBD + j] = 0.6f*c.q[i*N_EMBD + j] - 0.2f*all[j] + 0.6f*subject[u*N_EMBD + j];
            }
            norm(&c.q[i*N_EMBD]);
        }
        c.put_in_order();
    }
};

// off, or with less chat memory than the length: the engine builds the plain graph
static void test_rule() {
    const int64_t n = IDX_SCAN4_MIN;
    assert(!llama_idx_scan4_rule("0", nullptr, 4*n) && !llama_idx_scan4_rule("0", "1", 4*n));
    assert(!llama_idx_scan4_rule("1", nullptr, n - 1) && !llama_idx_scan4_rule(nullptr, nullptr, n - 1));
    assert( llama_idx_scan4_rule("1", nullptr, n));
    assert( llama_idx_scan4_rule(nullptr, nullptr, n) == IDX_SCAN4_DEFAULT && llama_idx_scan4_rule("", "", n) == IDX_SCAN4_DEFAULT);
    assert( llama_idx_scan4_rule("1", "4096", 4096) && !llama_idx_scan4_rule("1", "4096", 4095));
    printf("switch and length: ok\n");
}

static const std::vector<ggml_type> TYPES = { GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_F16 };

static void test_short() {
    maker mk(1);
    for (ggml_type type : { GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_F32, GGML_TYPE_Q5_0 }) {
        for (int64_t n : { 1, 2, 5, 31, 32, 33, 255, 511, 512, 513, 1024, 3001, 8191, 8192, 9999 }) {
            for (int64_t n_tokens : { 1, 3, 9 }) {
                chat c;
                c.n_tokens = n_tokens;
                mk.random(c.keys, n);
                mk.random(c.q, c.n_head*n_tokens);
                c.put_in_order();
                check(c, type, { 1, 5, 12 }, "random keys");
                mk.like_real(c, n);
                check(c, type, { 4 }, "keys like real ones");
            }
        }
    }
    printf("short chats: ok\n");
}

// a chat with n of its blocks in use: the rest is padding that no token sees, and each token sees the blocks before it only
static void hide_end(chat & c, int64_t n) {
    c.seen.assign(c.n_blocks()*c.n_tokens, 1);
    for (int64_t t = 0; t < c.n_tokens; ++t) {
        for (int64_t i = std::max<int64_t>(0, n - (c.n_tokens - t)/4); i < c.n_blocks(); ++i) {
            c.seen[t*c.n_blocks() + i] = 0;
        }
    }
}

static void test_hidden() {
    maker mk(2);
    for (ggml_type type : TYPES) {
        for (int64_t n_tokens : { 1, 4, 32 }) {
            chat c;
            c.n_tokens = n_tokens;
            mk.like_real(c, 16384);
            for (int64_t n : { 0, 1, 100, 511, 512, 513, 600, 5000, 16383 }) { // also fewer blocks than a layer reads
                hide_end(c, n);
                check(c, type, { 1, 4, 12 }, "blocks that a token does not see");
            }
            // two places in one step: every token sees the blocks of its own chat
            for (int64_t t = 0; t < n_tokens; ++t) {
                for (int64_t i = 0; i < c.n_blocks(); ++i) {
                    c.seen[t*c.n_blocks() + i] = (i < 7000) == (t % 2 == 0);
                }
            }
            check(c, type, { 1, 4, 12 }, "two places");
        }
    }
    printf("hidden blocks and several places: ok\n");
}

static void test_equal() {
    maker mk(3);
    const int before = g_equal;
    for (ggml_type type : TYPES) {
        for (int64_t n_tokens : { 1, 4, 20 }) {
            for (int64_t n_kinds : { 1, 3, 200, 700, 6000 }) { // a text that says the same again and again
                chat c;
                c.n_tokens = n_tokens;
                std::vector<float> kinds;
                mk.random(kinds, n_kinds);
                c.keys.resize(16384*N_EMBD);
                for (int64_t i = 0; i < 16384; ++i) {
                    memcpy(&c.keys[i*N_EMBD], &kinds[(mk.rng() % n_kinds)*N_EMBD], N_EMBD*sizeof(float));
                }
                mk.random(c.q, c.n_head*n_tokens);
                c.put_in_order();
                check(c, type, { 1, 4, 12 }, "equal scores");
            }
            chat c;
            c.n_tokens = n_tokens;
            c.keys.assign(10000*N_EMBD, 0.0f);
            mk.random(c.q, c.n_head*n_tokens);
            c.put_in_order();
            check(c, type, { 1, 4, 12 }, "all scores zero");
        }
    }
    assert(g_equal - before > 100);
    printf("equal scores: ok\n");
}

// the rows of the blocks after a chat forgot blocks in its middle and went on, by the engine's own rule
static void test_removed() {
    maker mk(4);
    for (ggml_type type : TYPES) {
        for (uint32_t n_tok : { 40000u, 262144u }) {
            const auto rm = llama_kv_row_map::trimmed(n_tok, 4, 512);

            llama_idx_blocks::tokens_t tokens;
            for (uint32_t i = 0; i < n_tok; ++i) {
                tokens.insert({ (llama_pos) i, i });
            }
            llama_idx_blocks b;
            b.init(rm, tokens);
            llama_pos pos = (llama_pos) n_tok;
            for (uint32_t i0 : { 4u, 2000u, 9000u }) {
                const uint32_t n = 4*(500 + i0 % 77);
                b.rm(rm, i0, i0 + n);
                for (uint32_t i = 0; i < n - 400; ++i) {
                    assert(b.append(rm, { pos++, 0 }));
                }
            }

            chat c;
            c.n_tokens = 4;
            mk.like_real(c, rm.n_v);
            c.rows.clear();
            for (uint32_t j = 0; j < b.n_tokens/4; ++j) {
                c.rows.push_back((int32_t) b.row_v(rm, 0, j));
            }
            assert(!std::is_sorted(c.rows.begin(), c.rows.end()));
            c.rows.resize(GGML_PAD(c.rows.size() + 1, 64), (int32_t) rm.row_v_spare(0, 0));
            hide_end(c, b.n_tokens/4);
            check(c, type, { 1, 4, 12 }, "after a removal in the middle");
        }
    }
    printf("after a removal in the middle: ok\n");
}

static void test_long() {
    maker mk(5);
    for (int64_t n : { 16384, 65536, 262144 }) { // blocks: 64k, 262k and 1m tokens
        for (int64_t n_tokens : { 1, 4 }) {
            chat c;
            c.n_tokens = n_tokens;
            mk.like_real(c, n);
            hide_end(c, n - 1);
            for (ggml_type type : TYPES) {
                check(c, type, { 4, 12 }, "keys like real ones");
            }
            if (n_tokens == 1) {
                mk.random(c.keys, n);
                check(c, GGML_TYPE_Q4_0, { 4, 12 }, "random keys");
            }
        }
    }
    printf("chats of 64k, 262k and 1m tokens: ok\n");
}

// the list of the best alone, on rows that are bad for a sample
static void test_top() {
    std::mt19937 rng(6);
    const int64_t n = 50000;
    for (int kind = 0; kind < 9; ++kind) {
        for (int64_t n_rows : { 1, 5, 30 }) {
            for (int64_t k : { 1, 2, 512 }) {
                ggml_context_ptr ctx(ggml_init({ 8*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true }));
                ggml_tensor * s = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n, n_rows);
                ggml_tensor * a = ggml_top_k(ctx.get(), s, (int) k);
                ggml_tensor * b = llama_idx_scan4_top_k(ctx.get(), s, k);
                ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), g_cpu));
                float * x = (float *) s->data;
                for (int64_t i = 0; i < n*n_rows; ++i) {
                    const float r = (float) (rng() >> 8);
                    switch (kind) {
                        case 0: x[i] = r; break;
                        case 1: x[i] = (float) i; break;                           // rising
                        case 2: x[i] = (float) -i; break;                          // falling
                        case 3: x[i] = i % 64 == 0 ? r + 2e7f : r; break;          // the sample sees the best only
                        case 4: x[i] = i % 64 == 0 ? -r : r; break;                // the sample sees none of the best
                        case 5: x[i] = (float) (rng() % 1000); break;              // many equal
                        case 6: x[i] = i % n < 500 ? r : -INFINITY; break;         // fewer than k to see
                        case 7: x[i] = i % 7000 == 11 ? NAN : r; break;
                        case 8: x[i] = i % n > n - 700 ? r + 2e7f : r; break;      // the best are the last ones
                        default: assert(false);
                    }
                }
                ggml_cgraph * gf = ggml_new_graph(ctx.get());
                ggml_build_forward_expand(gf, a);
                ggml_build_forward_expand(gf, b);
                for (int nt : { 1, 3, 12 }) {
                    set_threads(nt);
                    assert(ggml_backend_graph_compute(g_cpu, gf) == GGML_STATUS_SUCCESS);
                    if (memcmp(a->data, b->data, ggml_nbytes(a)) != 0) {
                        fprintf(stderr, "FAILED: the list of the best, kind %d, %lld rows, best %lld, %d threads\n", kind, (long long) n_rows, (long long) k, nt);
                        exit(1);
                    }
                    ++g_checks;
                }
            }
        }
    }
    printf("list of the best: ok\n");
}

//
// keys of a real chat
//

static bool read_file(const std::string & path, int64_t * ne, std::vector<float> & x) {
    std::ifstream f(path, std::ios::binary);
    int64_t head[5];
    if (!f.read((char *) head, sizeof(head))) {
        return false;
    }
    memcpy(ne, head + 1, 4*sizeof(int64_t));
    x.resize(ne[0]*ne[1]*ne[2]*ne[3]);
    return bool(f.read((char *) x.data(), x.size()*sizeof(float)));
}

static bool read_chat(const std::string & dir, const std::string & text, int il, int64_t n_tokens, int64_t n_repeat, chat & c) {
    int64_t nk[4];
    int64_t nq[4];
    const std::string name = dir + "/scan_" + text + "_indexer_";
    if (!read_file(name + "k-" + std::to_string(il) + ".bin", nk, c.keys) || !read_file(name + "q-" + std::to_string(il) + ".bin", nq, c.q)) {
        return false;
    }
    assert(nk[0] == N_EMBD && nq[0] == N_EMBD);
    // the padding at the end is one row again and again, and hidden in the engine
    while (c.n_rows() > 1 && memcmp(&c.keys[c.keys.size() - N_EMBD], &c.keys[c.keys.size() - 2*N_EMBD], N_EMBD*sizeof(float)) == 0) {
        c.keys.resize(c.keys.size() - N_EMBD);
    }
    c.keys.resize(c.keys.size() - N_EMBD);
    c.n_head   = nq[1];
    c.n_tokens = n_tokens;
    c.q.resize(N_EMBD*c.n_head);
    for (int64_t t = 1; t < n_tokens; ++t) { // the next tokens of a step ask for much the same
        for (int64_t i = 0; i < N_EMBD*c.n_head; ++i) {
            c.q.push_back(c.q[i]*(1.0f + 0.01f*((t*7 + i*13) % 17 - 8)));
        }
    }
    const size_t n = c.keys.size();
    for (int64_t r = 1; r < n_repeat; ++r) { // a longer chat: every copy a little smaller, so that the scores are not equal
        const float f = powf(0.9995f, (float) r);
        for (size_t i = 0; i < n; ++i) {
            c.keys.push_back(c.keys[i]*f);
        }
    }
    c.put_in_order();
    return true;
}

static int test_real(const std::string & dir) {
    int n = 0;
    for (const char * text : { "long", "chat", "code", "story", "manual" }) {
        for (int il = 3; il < 40; il += 4) {
            for (int64_t n_tokens : { 1, 4 }) {
                chat c;
                if (!read_chat(dir, text, il, n_tokens, 1, c)) {
                    continue;
                }
                for (ggml_type type : TYPES) {
                    check(c, type, { 4, 12 }, text);
                    ++n;
                }
                if (il == 3 && n_tokens == 1) {
                    printf("%s: %lld blocks\n", text, (long long) c.n_blocks());
                }
            }
        }
    }
    printf("keys of real chats: %d comparisons, %s\n", n, n > 0 ? "ok" : "NO FILES");
    return n > 0 ? 0 : 1;
}

//
// bench, not run by default
//

static int bench(const std::vector<int> & threads, const std::string & dir) {
    const int n_layer = 10;
    printf("an estimate from a test program without a model: the scan and the choice of the best %d blocks, all %d sparse layers\n", (int) N_TOP, n_layer);
    printf("%s\n", dir.empty() ? "made-up keys" : ("keys of a real chat, repeated: " + dir).c_str());
    printf("%9s %5s %7s %7s | %12s %12s | %s\n", "tokens", "keys", "threads", "a step", "plain ms/tok", "fast ms/tok", "times faster");
    for (int64_t n : { 1024, 4096, 16384, 65536, 131072, 262144 }) {
        for (int64_t n_tokens : { 1, 2, 4, 64 }) { // 64: reading a text
            maker mk(7);
            std::vector<chat> chats(dir.empty() ? 1 : n_layer);
            for (int il = 0; il < (int) chats.size(); ++il) {
                chats[il].n_tokens = n_tokens;
                if (dir.empty()) {
                    mk.like_real(chats[il], n);
                    continue;
                }
                assert(read_chat(dir, "long", 3 + 4*il, n_tokens, (n + 64999)/65000, chats[il]));
                assert(chats[il].n_rows() >= n);
                chats[il].keys.resize(n*N_EMBD);
                chats[il].put_in_order();
            }
            std::vector<const chat *> layers;
            for (int il = 0; il < n_layer; ++il) {
                layers.push_back(&chats[il % chats.size()]);
            }
            for (ggml_type type : TYPES) {
                scan plain(layers, type, false, false);
                scan fast (layers, type, true,  false);
                for (int nt : threads) {
                    set_threads(nt);
                    double best[2] = { 1e30, 1e30 };
                    for (int r = 0; r < (n_tokens*n > 4*262144 ? 2 : 7); ++r) {
                        for (int i = 0; i < 2; ++i) {
                            scan & s = i == 0 ? plain : fast;
                            const int64_t t0 = ggml_time_us();
                            s.run();
                            const double ms = 1e-3*(ggml_time_us() - t0)/n_tokens;
                            if (r > 0) {
                                best[i] = std::min(best[i], ms);
                            }
                        }
                    }
                    printf("%9lld %5s %7d %7lld | %12.2f %12.2f | %.1f\n", (long long) (4*n), ggml_type_name(type), nt, (long long) n_tokens,
                            best[0], best[1], best[0]/best[1]);
                    fflush(stdout);
                }
            }
        }
    }
    return 0;
}

//
// with a model
//

static void set_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

static bool same_files(const std::string & a, const std::string & b, size_t & size) {
    std::ifstream fa(a, std::ios::binary);
    std::ifstream fb(b, std::ios::binary);
    std::vector<char> ba(1 << 20);
    std::vector<char> bb(1 << 20);
    size = 0;
    while (fa && fb) {
        fa.read(ba.data(), ba.size());
        fb.read(bb.data(), bb.size());
        if (fa.gcount() != fb.gcount() || memcmp(ba.data(), bb.data(), fa.gcount()) != 0) {
            return false;
        }
        size += fa.gcount();
    }
    return !fa && !fb && size > 0;
}

// test-idxcache-trim writes the logits of many chats (all chat memory types, several places, forgetting, drafting) and a hash of
// every score, pick and selection of the sparse layers
static bool test_model(const std::string & exe, const std::string & model) {
    const size_t      slash = exe.find_last_of("/\\");
    const std::string trim  = (slash == std::string::npos ? std::string() : exe.substr(0, slash + 1)) + "test-idxcache-trim";
    const std::string out   = model + ".idx-scan";

    set_env("AIDEV_IDX_SCAN4_MIN", "1");
    bool ok = true;
    for (const char * t : { "0", "1" }) { // the full index and the smaller one
        for (const char * on : { "0", "1" }) {
            set_env("AIDEV_IDXCACHE_TRIM", t);
            set_env("AIDEV_IDX_SCAN4", on);
            std::string cmd = "\"" + trim + "\" --run \"" + model + "\" \"" + out + on + "\" all";
#ifdef _WIN32
            cmd = "\"" + cmd + "\""; // cmd.exe strips the outer quotes
#endif
            printf("AIDEV_IDXCACHE_TRIM=%s AIDEV_IDX_SCAN4=%s\n", t, on);
            fflush(stdout);
            ok = ok && std::system(cmd.c_str()) == 0;
        }
        size_t size = 0;
        ok = ok && same_files(out + "0." + t, out + "1." + t, size);
        printf("logits, scores, picks: %zu bytes, %s\n", size, ok ? "the same" : "NOT the same");
        for (const char * state : { "full", "partial", "gap", "lost" }) {
            for (const char * type : { "f16", "q4_0" }) {
                const std::string end = std::string(".") + t + "." + state + "." + type;
                ok = ok && same_files(out + "0" + end, out + "1" + end, size);
                if (!ok) {
                    fprintf(stderr, "the stored chat %s is not the same\n", end.c_str());
                    return false;
                }
            }
        }
    }
    for (const char * on : { "0", "1" }) {
        for (const char * t : { ".0", ".1" }) {
            std::remove((out + on + t).c_str());
            for (const char * end : { ".full.f16", ".partial.f16", ".gap.f16", ".lost.f16", ".full.q4_0", ".partial.q4_0", ".gap.q4_0", ".lost.q4_0" }) {
                std::remove((out + on + t + end).c_str());
            }
        }
    }
    return ok;
}

int main(int argc, char ** argv) {
    ggml_backend_load_all();
    g_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    assert(g_cpu);

    const std::string mode = argc > 1 ? argv[1] : "";
    if (mode == "--keys" && argc == 3) {
        return test_real(argv[2]);
    }
    if (mode == "--bench") {
        std::vector<int> threads;
        std::string      dir;
        for (int i = 2; i < argc; ++i) {
            if (atoi(argv[i]) > 0) {
                threads.push_back(atoi(argv[i]));
            } else {
                dir = argv[i];
            }
        }
        return bench(threads.empty() ? std::vector<int>{ 4, 12 } : threads, dir);
    }

    test_rule();
    test_top();
    test_short();
    test_hidden();
    test_equal();
    test_removed();
    test_long();
    printf("%d comparisons, %d rows with equal scores among the best\n", g_checks, g_equal);

    bool ok = true;
    if (mode == "-m" && argc == 3) {
        ok = test_model(argv[0], argv[2]);
    }
    ggml_backend_free(g_cpu);
    printf("%s\n", ok ? "ok" : "FAILED");
    return ok ? 0 : 1;
}
