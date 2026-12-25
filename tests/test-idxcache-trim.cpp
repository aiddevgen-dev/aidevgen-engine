// The trimmed indexer cache of qwen4exp (AIDEV_IDXCACHE_TRIM=1): one pooled key per pool, a ring of the latest raw keys.
//
//   test-idxcache-trim             the row map and the ring alone, and the chat memory that grows with the chat (AIDEV_KV_LAZY)
//   test-idxcache-trim -m MODEL    also runs MODEL (test-llama-archs -a qwen4exp -s 1 -o DIR) with both settings, every logit must
//                                  be the same bit for bit. The switch is read once, so each run is a process of its own

#include "common.h"
#include "ggml.h"
#include "ggml-cpp.h"
#include "llama.h"
#include "llama-cpp.h"

#include "../src/llama-kv-row-map.h"
#include "../src/llama-memory-lazy.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <new>
#include <random>
#include <string>
#include <thread>
#include <vector>

#undef near // a leftover macro of windows.h, which the memory header brings in: the name is used below

#undef NDEBUG
#include <cassert>

//
// row map and ring
//

static void test_row_map() {
    // plain: a row per cell
    {
        const auto rm = llama_kv_row_map::plain(4096);
        assert(!rm.is_trimmed() && rm.n_k == 4096 && rm.n_v == 4096);
        for (uint32_t c : { 0u, 1u, 7u, 4095u }) {
            assert(rm.row_k(2, c) == 2*4096 + c && rm.row_v(2, c) == 2*4096 + c);
        }
    }

    // the ring holds the ubatch and 256 cells more
    assert(llama_kv_row_map::trimmed(1 << 20, 4,   64).n_k == 1024);
    assert(llama_kv_row_map::trimmed(1 << 20, 4,  512).n_k == 1024);
    assert(llama_kv_row_map::trimmed(1 << 20, 4,  768).n_k == 1024);
    assert(llama_kv_row_map::trimmed(1 << 20, 4,  769).n_k == 2048);
    assert(llama_kv_row_map::trimmed(1 << 20, 4, 2048).n_k == 4096);
    assert(llama_kv_row_map::trimmed(    512, 4, 2048).n_k ==  512); // never more than the cells
    assert(llama_kv_row_map::trimmed(    512, 4, 2048).n_v ==  130);
    assert(llama_kv_row_map::trimmed(    510, 4, 2048).n_v ==  130);

    // no blocks, or blocks that would wrap around the end of the ring
    assert(!llama_kv_row_map::trimmed(4096, 0, 512).is_trimmed());
    assert(!llama_kv_row_map::trimmed(4096, 1, 512).is_trimmed());
    assert(!llama_kv_row_map::trimmed(4096, 3, 512).is_trimmed());

    // every row is in its stream, pooled rows are shared by the block alone, a block is one run in the ring
    for (uint32_t kv_size : { 256u, 510u, 5000u }) {
        const auto rm = llama_kv_row_map::trimmed(kv_size, 4, 512);
        for (uint32_t s = 0; s < 3; ++s) {
            for (uint32_t c = 0; c < kv_size; ++c) {
                const int64_t k = rm.row_k(s, c);
                const int64_t v = rm.row_v(s, c);
                assert(k >= (int64_t) s*rm.n_k && k < (int64_t) (s + 1)*rm.n_k);
                assert(v >= (int64_t) s*rm.n_v && v < rm.row_v_spare(s, 0));
                assert(v - (int64_t) s*rm.n_v == c/4);
                assert(k - rm.row_k(s, rm.block_start(c)) == c%4);
            }
            assert(rm.row_v_spare(s, llama_kv_row_map::N_SPARE - 1) == (int64_t) (s + 1)*rm.n_v - 1);
        }
    }
}

// the byte offsets of a 1048576 token cache (262144 blocks), against the offsets of real tensors that are never allocated
static void test_offsets() {
    const uint32_t kv_size  = 1u << 20;
    const uint32_t n_stream = 64;

    const auto rm = llama_kv_row_map::trimmed(kv_size, 4, 2048);
    assert(rm.n_v == 262144 + llama_kv_row_map::N_SPARE);

    ggml_context_ptr ctx(ggml_init({ 8*ggml_tensor_overhead(), nullptr, true }));

    for (ggml_type type : { GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0 }) {
        const ggml_tensor * k = ggml_new_tensor_3d(ctx.get(), type, 128, rm.n_k, n_stream);
        const ggml_tensor * v = ggml_new_tensor_3d(ctx.get(), type, 128, rm.n_v, n_stream);

        for (uint32_t s : { 0u, 1u, n_stream - 1 }) {
            for (uint32_t c : { 0u, 1023u, 1024u, kv_size/2 + 3, kv_size - 1 }) {
                assert(rm.row_k(s, c)*k->nb[1] == s*k->nb[2] + (c % rm.n_k)*k->nb[1]);
                assert(rm.row_v(s, c)*v->nb[1] == s*v->nb[2] + (c/4)*v->nb[1]);
            }
        }

        const size_t last = rm.row_v_spare(n_stream - 1, llama_kv_row_map::N_SPARE - 1)*v->nb[1];
        assert(last + v->nb[1] == ggml_nbytes(v));
        if (type == GGML_TYPE_F32) {
            assert(last > UINT32_MAX);
        }
    }
}

// The ring against a model that stores the cell of each row: whatever the ring allows must find the raw keys it needs.
static void test_ring() {
    std::mt19937 rng(1);

    for (uint32_t kv_size : { 512u, 100000u }) {
        const uint32_t n_ubatch = 512;
        const auto     rm       = llama_kv_row_map::trimmed(kv_size, 4, n_ubatch);

        std::vector<int64_t> rows(rm.n_k, -1);
        llama_kv_ring ring;
        uint32_t n = 0;

        uint32_t n_prev     = 0; // cells before the last ubatch
        uint32_t n_high     = 0; // most cells since the start or the last restored state
        uint32_t n_restored = 0; // cells of that state

        uint32_t n_refused = 0;
        uint32_t n_cut     = 0;

        for (int it = 0; it < 200000; ++it) {
            const uint32_t op = rng() % 8;
            if (op < 5) {
                const uint32_t n_new = op < 3 ? 1 + rng() % 5 : 1 + rng() % n_ubatch;
                if (n + n_new > kv_size) {
                    n = n_prev = n_high = n_restored = 0;
                    ring.cut(0);
                    continue;
                }
                assert(ring.append(rm, n, n + n_new));
                for (uint32_t c = n; c < n + n_new; ++c) {
                    rows[rm.row_k(0, c)] = c;
                }
                // the pools this ubatch completes read all their members after the writes
                for (uint32_t c = rm.block_start(n); c + 4 <= n + n_new; ++c) {
                    assert(rows[rm.row_k(0, c)] == c);
                }
                n_prev = n;
                n += n_new;
                n_high = std::max(n_high, n);
            } else if (n > 0) {
                // mostly short rollbacks, some far ones
                const uint32_t n_keep = op < 7 ? n - std::min(n, (uint32_t) (rng() % 8)) : rng() % n;
                const uint32_t b      = rm.block_start(n_keep);
                bool there = true;
                for (uint32_t c = b; c < n_keep; ++c) {
                    there = there && rows[rm.row_k(0, c)] == c;
                }
                if (ring.has_tail(rm, n_keep)) {
                    assert(there);
                    ring.cut(n_keep);
                    n = n_keep;
                    n_prev = std::min(n_prev, n);
                    ++n_cut;
                } else {
                    // rejected drafts are never refused, and nothing else that did not leave the ring
                    assert(n_keep < n_prev);
                    assert(b < n_restored || b + rm.n_k < n_high);
                    ++n_refused;

                    // a restored state brings the members of the incomplete block
                    for (uint32_t c = b; c < n_keep; ++c) {
                        rows[rm.row_k(0, c)] = c;
                    }
                    ring.restore(rm, n_keep);
                    assert(ring.has_tail(rm, n_keep));
                    ring.cut(n_keep);
                    n = n_prev = n_high = n_restored = n_keep;
                }
            }
            assert(ring.lo <= ring.hi && ring.hi - ring.lo <= rm.n_k);
            assert(ring.has_tail(rm, n));
            for (uint32_t c = ring.lo; c < ring.hi; ++c) {
                assert(rows[rm.row_k(0, c)] == c);
            }
        }

        assert(n_cut > 0 && (n_refused > 0) == (kv_size > rm.n_k));
    }

    // more cells than the ring in one go, or a gap in front of the new cells
    {
        const auto rm = llama_kv_row_map::trimmed(100000, 4, 512);
        llama_kv_ring ring;
        assert(!ring.append(rm, 0, rm.n_k + 1));
        assert( ring.append(rm, 0, rm.n_k));
        assert(!ring.append(rm, rm.n_k + 2, rm.n_k + 3));
        assert( ring.append(rm, rm.n_k + 4, rm.n_k + 5)); // from the start of a block nothing old is needed
        assert(!ring.has_tail(rm, rm.n_k + 3));
    }
}

// A rejected draft is taken back whatever its place in a block is, up to the length that common_context_dft_seq_rm names.
// d drafted tokens come after the sampled one, which stays, or goes as well when the server restores a saved point.
static void test_ring_draft() {
    const uint32_t n_ubatch = 512;
    const auto     rm       = llama_kv_row_map::trimmed(100000, 4, n_ubatch);
    assert(rm.n_k == 1024);

    uint32_t n_refused = 0;
    for (uint32_t n0 = 5000; n0 < 5004; ++n0) {
        for (uint32_t d = 1; d <= 1100; ++d) {
            llama_kv_ring ring;
            for (uint32_t c = 0; c < n0; c += n_ubatch) {
                assert(ring.append(rm, c, std::min(n0, c + n_ubatch)));
            }
            const uint32_t n1 = n0 + 1 + d;
            for (uint32_t c = n0; c < n1; c += n_ubatch) {
                assert(ring.append(rm, c, std::min(n1, c + n_ubatch)));
            }
            const bool ok = ring.has_tail(rm, n0) && ring.has_tail(rm, n0 + 1);
            assert(ok || d > 1020);
            n_refused += !ok;
        }
    }
    assert(n_refused > 0); // so the longest drafts that the options allow need the fallback
}

// The rows of a plain cache, as a saved chat of v1.2.4 has them, into a trimmed one: byte for byte the rows of a trimmed cache
// that read the same tokens itself.
static void test_from_plain() {
    std::mt19937 rng(3);

    for (ggml_type type : { GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0 }) {
        const size_t size_row = ggml_row_size(type, 128);

        // any bytes do, as long as every key has its own
        const auto put = [&](std::vector<uint8_t> & rows, uint32_t row, uint32_t kind, uint32_t id) {
            std::mt19937 key(kind*1000003 + id);
            for (size_t i = 0; i < size_row; ++i) {
                rows[row*size_row + i] = (uint8_t) (key() >> 7);
            }
        };

        for (uint32_t kv_size : { 512u, 1022u, 20000u }) {
            for (uint32_t n_ubatch : { 7u, 512u, 1024u }) {
                const auto rm = llama_kv_row_map::trimmed(kv_size, 4, n_ubatch);
                for (uint32_t n : { 0u, 1u, 3u, 4u, 5u, 511u, 1022u, 1023u, 1024u, 1025u, 2503u, 4096u, 4099u, 9999u, 20000u }) {
                    if (n > kv_size) {
                        continue;
                    }

                    std::vector<uint8_t> k_plain(n*size_row), v_plain(n*size_row);
                    std::vector<uint8_t> k_want(rm.n_k*size_row), v_want(rm.n_v*size_row);
                    llama_kv_ring        ring_want;

                    // both caches read the same tokens
                    for (uint32_t a = 0; a < n; ) {
                        const uint32_t b = std::min(n, a + 1 + (uint32_t) (rng() % n_ubatch));
                        assert(ring_want.append(rm, a, b));
                        for (uint32_t c = a; c < b; ++c) {
                            put(k_plain, c, 0, c);
                            put(k_want, (uint32_t) rm.row_k(0, c), 0, c);
                            put(v_plain, c, 2, c); // what a cell without a pooled key has is never read
                            if (c % 4 == 3) {
                                put(v_plain, c, 1, c/4);
                                put(v_want, (uint32_t) rm.row_v(0, c), 1, c/4);
                            }
                        }
                        a = b;
                    }

                    const auto convert = [&](const std::vector<uint8_t> & plain, bool is_v, uint32_t n_row_max) {
                        std::vector<uint8_t> res(n_row_max*size_row);
                        size_t offs = 0;
                        llama_kv_rows_from_plain(rm, n, is_v, size_row,
                            [&](void * dst, size_t size) {
                                assert(offs + size <= plain.size());
                                memcpy(dst, plain.data() + offs, size);
                                offs += size;
                            },
                            [&](uint32_t row, const void * src, uint32_t n_row) {
                                assert(n_row > 0 && row + n_row <= n_row_max);
                                memcpy(res.data() + row*size_row, src, n_row*size_row);
                            });
                        assert(offs == plain.size()); // the next layer comes right after it
                        return res;
                    };
                    assert(convert(k_plain, false, rm.n_k) == k_want);
                    assert(convert(v_plain, true,  rm.n_v) == v_want);

                    llama_kv_ring ring;
                    ring.restore_all(rm, n);
                    assert(ring.lo == ring_want.lo && ring.hi == ring_want.hi && ring.has_tail(rm, n));
                }
            }
        }
    }
}

//
// one run of the model
//

static std::string g_log;

static const uint32_t FLAGS_PARTIAL = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;

struct runner {
    llama_model * model;
    bool          trim;
    std::ofstream out;

    int32_t n_vocab = 0;

    std::vector<float> * keep = nullptr; // also puts the logits here

    llama_context_ptr make(uint32_t n_ctx, uint32_t n_batch, uint32_t n_ubatch, uint32_t n_seq_max, uint32_t n_rs_seq, ggml_type type, bool unified = false) {
        auto params = llama_context_default_params();
        params.n_ctx           = n_ctx;
        params.n_batch         = n_batch;
        params.n_ubatch        = n_ubatch;
        params.n_seq_max       = n_seq_max;
        params.n_rs_seq        = n_rs_seq;
        params.n_threads       = 4;
        params.n_threads_batch = 4;
        params.type_k          = type;
        params.type_v          = type;
        params.kv_unified      = unified;
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        params.no_perf         = true;

        g_log.clear();
        llama_context_ptr ctx(llama_init_from_model(model, params));
        assert(ctx);

        const bool is_trimmed = g_log.find("trimmed indexer KV cache") != std::string::npos;
        const bool is_ignored = g_log.find("AIDEV_IDXCACHE_TRIM is not used") != std::string::npos;
        assert(is_trimmed == (trim && !(unified && n_seq_max > 1)));
        assert(is_ignored == (trim &&  (unified && n_seq_max > 1)));

        return ctx;
    }

    llama_token token(uint32_t text, uint32_t i) const {
        return (llama_token) ((std::mt19937(text*7919 + i)() >> 4) % n_vocab);
    }

    void write_logits(llama_context * ctx, int32_t n) {
        for (int32_t i = 0; i < n; ++i) {
            const float * logits = llama_get_logits_ith(ctx, i);
            assert(logits != nullptr);
            for (int32_t k = 0; k < n_vocab; ++k) {
                assert(logits[k] == logits[k]);
            }
            out.write((const char *) logits, n_vocab*sizeof(float));
            if (keep) {
                keep->insert(keep->end(), logits, logits + n_vocab);
            }
        }
    }

    // decode the tokens [p0, p1) of a text, returns what llama_process() returned
    int32_t decode(llama_context * ctx, uint32_t text, uint32_t p0, uint32_t p1, llama_seq_id seq = 0) {
        const uint32_t n_batch = llama_n_batch(ctx);
        common_batch batch(ctx);
        for (uint32_t p = p0; p < p1; p += n_batch) {
            batch.clear();
            const uint32_t n = std::min(n_batch, p1 - p);
            for (uint32_t i = 0; i < n; ++i) {
                batch.add(token(text, p + i), p + i, seq, true);
            }
            const int32_t res = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (res != 0) {
                return res;
            }
            write_logits(ctx, n);
        }
        return 0;
    }

    static bool rm(llama_context * ctx, llama_seq_id seq, llama_pos p0, llama_pos p1 = -1) {
        return llama_memory_seq_rm(llama_get_memory(ctx), seq, p0, p1);
    }

    static std::vector<uint8_t> save(llama_context * ctx, llama_seq_id seq, llama_state_seq_flags flags) {
        std::vector<uint8_t> res(llama_state_seq_get_size_ext(ctx, seq, flags));
        assert(!res.empty());
        assert(llama_state_seq_get_data_ext(ctx, res.data(), res.size(), seq, flags) == res.size());
        return res;
    }

    static void load(llama_context * ctx, const std::vector<uint8_t> & state, llama_seq_id seq, llama_state_seq_flags flags) {
        assert(llama_state_seq_set_data_ext(ctx, state.data(), state.size(), seq, flags) == state.size());
    }

    void run_one_seq(uint32_t n_batch, uint32_t n_ubatch, ggml_type type) {
        const uint32_t n_draft = 4;

        auto ctx = make(8192, n_batch, n_ubatch, 1, n_draft, type);

        // a prompt that is longer than the ring, then single tokens
        uint32_t n = 2501;
        assert(decode(ctx.get(), 0, 0, n) == 0);
        for (int i = 0; i < 9; ++i, ++n) {
            assert(decode(ctx.get(), 0, n, n + 1) == 0);
        }

        // drafts with 0 to 4 rejected tokens, the rejected ones come from another text
        std::mt19937 rng(2);
        for (int i = 0; i < 60; ++i) {
            const uint32_t n_keep = 1 + rng() % (n_draft + 1);
            common_batch batch(ctx.get());
            for (uint32_t k = 0; k <= n_draft; ++k) {
                batch.add(token(k < n_keep ? 0 : 1, n + k), n + k, 0, true);
            }
            assert(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
            write_logits(ctx.get(), n_draft + 1);
            n += n_keep;
            assert(rm(ctx.get(), 0, n));
        }

        // edits that the caches cannot do are refused and change nothing
        // a plain cache can lose cells in the middle, a trimmed one cannot, so only that one is asked
        if (trim) {
            g_log.clear();
            assert(!rm(ctx.get(), 0, 10, 20));
            assert(g_log.find("the trimmed indexer cache cannot remove") != std::string::npos);
        }
        assert(!rm(ctx.get(), 0, 1001));
        assert(decode(ctx.get(), 0, n, n + 3) == 0);
        n += 3;

        // checkpoints at every place in a block, restored after the raw keys there are long gone, then another text goes on
        const uint32_t n_ring = llama_kv_row_map::trimmed(llama_n_ctx(ctx.get()), 4, n_ubatch).n_k;
        for (uint32_t i = 0; i < 8; ++i) {
            const uint32_t flags = FLAGS_PARTIAL | (i >= 4 ? LLAMA_STATE_SEQ_FLAGS_ON_DEVICE : 0);
            const uint32_t n0    = 1200 + 129*i;

            assert(rm(ctx.get(), 0, 0));
            assert(decode(ctx.get(), 0, 0, n0) == 0);
            const auto ckpt = save(ctx.get(), 0, flags);
            const uint32_t n1 = n0 + n_ring + 500 + i;
            assert(decode(ctx.get(), 0, n0, n1) == 0);

            for (uint32_t text = 2; text < 4; ++text) {
                load(ctx.get(), ckpt, 0, flags);

                // the checkpoint is restored but the sequence is not cut: going on from its old end needs raw keys that are gone
                // the batch is refused and changes nothing
                if (trim && text == 2 && n1 % 4 != 0) {
                    g_log.clear();
                    assert(decode(ctx.get(), text, n1, n1 + 1) != 0);
                    assert(g_log.find("does not continue the trimmed indexer cache") != std::string::npos);
                }

                assert(rm(ctx.get(), 0, n0));
                assert(decode(ctx.get(), text, n0, n0 + 1) == 0);
                assert(decode(ctx.get(), text, n0 + 1, n0 + 1100) == 0);
            }

            // and back to where the raw keys still are
            const auto near = save(ctx.get(), 0, flags);
            assert(decode(ctx.get(), 3, n0 + 1100, n0 + 1111) == 0);
            load(ctx.get(), near, 0, flags);
            assert(rm(ctx.get(), 0, n0 + 1100));
            assert(decode(ctx.get(), 5, n0 + 1100, n0 + 1140) == 0);
            n = n0 + 1140;
        }

        // the whole sequence, into this context and into a new one
        for (uint32_t i = 0; i < 4; ++i) {
            const auto state = save(ctx.get(), 0, 0);
            const auto ckpt  = save(ctx.get(), 0, FLAGS_PARTIAL);
            fprintf(stderr, "  n_ubatch %4u, %s, %u tokens: state %zu bytes, partial state %zu bytes\n",
                    n_ubatch, ggml_type_name(type), n, state.size(), ckpt.size());

            assert(decode(ctx.get(), 6, n, n + 700) == 0);
            load(ctx.get(), state, 0, 0);
            assert(decode(ctx.get(), 7, n, n + 9) == 0);

            auto ctx2 = make(4096, n_batch, n_ubatch, 1, n_draft, type);
            load(ctx2.get(), state, 0, 0);
            assert(decode(ctx2.get(), 7, n, n + 9) == 0);

            // a checkpoint from before the state was saved still fits
            load(ctx2.get(), ckpt, 0, FLAGS_PARTIAL);
            assert(rm(ctx2.get(), 0, n));
            assert(decode(ctx2.get(), 8, n, n + 30) == 0);

            // the whole context
            std::vector<uint8_t> all(llama_state_get_size(ctx2.get()));
            assert(llama_state_get_data(ctx2.get(), all.data(), all.size()) == all.size());
            llama_memory_clear(llama_get_memory(ctx2.get()), true);
            assert(decode(ctx2.get(), 9, 0, 50) == 0);
            assert(llama_state_set_data(ctx2.get(), all.data(), all.size()) == all.size());
            assert(decode(ctx2.get(), 8, n + 30, n + 40) == 0);

            n += 9;
        }
    }

    // an image: many tokens at one position, then a jump, as M-RoPE has it
    void run_same_position() {
        auto ctx = make(8192, 512, 128, 1, 0, GGML_TYPE_F16);

        const uint32_t  n_image = 150;
        const llama_pos p_image = 1203;
        const llama_pos p_after = p_image + 13;

        const auto image = [&](uint32_t text) {
            common_batch batch(ctx.get());
            for (uint32_t i = 0; i < n_image; ++i) {
                batch.add(token(text, i), p_image, 0, true);
            }
            assert(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
            write_logits(ctx.get(), n_image);
        };

        assert(decode(ctx.get(), 0, 0, p_image) == 0);
        const auto ckpt0 = save(ctx.get(), 0, FLAGS_PARTIAL);
        image(1);
        const auto ckpt1 = save(ctx.get(), 0, FLAGS_PARTIAL);
        assert(decode(ctx.get(), 0, p_after, p_after + 1500) == 0);

        load(ctx.get(), ckpt1, 0, FLAGS_PARTIAL);
        assert(rm(ctx.get(), 0, p_image + 1));
        assert(decode(ctx.get(), 2, p_after, p_after + 1100) == 0);

        load(ctx.get(), ckpt0, 0, FLAGS_PARTIAL);
        assert(rm(ctx.get(), 0, p_image));
        image(3);

        const auto state = save(ctx.get(), 0, 0);
        assert(rm(ctx.get(), 0, 0));
        load(ctx.get(), state, 0, 0);
        assert(decode(ctx.get(), 4, p_after, p_after + 30) == 0);
    }

    // sequences in streams of their own, with copies that are pending while a state is saved or restored
    void run_streams(ggml_type type) {
        auto ctx = make(4*4096, 1024, 128, 4, 0, type);
        auto * mem = llama_get_memory(ctx.get());

        assert(decode(ctx.get(), 0, 0,  701, 0) == 0);
        const auto ckpt0 = save(ctx.get(), 0, FLAGS_PARTIAL);
        assert(decode(ctx.get(), 0, 701, 2002, 0) == 0);
        assert(decode(ctx.get(), 1, 0, 903, 1) == 0);

        // both sequences in one ubatch, not at the same place in a block
        for (uint32_t i = 0; i < 40; ++i) {
            common_batch batch(ctx.get());
            const uint32_t n_tok = 1 + i % 7;
            for (uint32_t k = 0; k < n_tok; ++k) {
                batch.add(token(0, 2002 + i*7 + k), llama_memory_seq_pos_max(mem, 0) + 1 + k, 0, true);
            }
            for (uint32_t k = 0; k < n_tok; ++k) {
                batch.add(token(1,  903 + i*7 + k), llama_memory_seq_pos_max(mem, 1) + 1 + k, 1, true);
            }
            assert(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
            write_logits(ctx.get(), 2*n_tok);
        }

        const uint32_t n0 = llama_memory_seq_pos_max(mem, 0) + 1;
        const uint32_t n1 = llama_memory_seq_pos_max(mem, 1) + 1;

        // restored into the copy, and saved from another copy, before the copies ran
        llama_memory_seq_cp(mem, 0, 2, -1, -1);
        load(ctx.get(), ckpt0, 2, FLAGS_PARTIAL);
        assert(rm(ctx.get(), 2, 701));
        llama_memory_seq_cp(mem, 0, 3, -1, -1);
        const auto ckpt3 = save(ctx.get(), 3, FLAGS_PARTIAL);
        const auto same3 = save(ctx.get(), 0, FLAGS_PARTIAL);
        // the bytes after the magic and the sequence id, a wrong raw key does not always change the logits
        assert(n0 % 4 != 0 && ckpt3.size() == same3.size() && memcmp(ckpt3.data() + 8, same3.data() + 8, same3.size() - 8) == 0);
        const auto ckpt2 = save(ctx.get(), 2, FLAGS_PARTIAL);

        assert(decode(ctx.get(), 2, 701, 701 + 1300, 2) == 0);
        assert(decode(ctx.get(), 3, n0, n0 + 1200, 3) == 0);
        assert(decode(ctx.get(), 0, n0, n0 + 5, 0) == 0);
        assert(decode(ctx.get(), 1, n1, n1 + 5, 1) == 0);

        load(ctx.get(), ckpt3, 3, FLAGS_PARTIAL);
        assert(rm(ctx.get(), 3, n0));
        assert(decode(ctx.get(), 4, n0, n0 + 50, 3) == 0);
        load(ctx.get(), ckpt2, 2, FLAGS_PARTIAL);
        assert(rm(ctx.get(), 2, 701));
        assert(decode(ctx.get(), 5, 701, 750, 2) == 0);

        // restored into the source of a pending copy
        llama_memory_seq_cp(mem, 0, 1, -1, -1);
        load(ctx.get(), ckpt0, 0, FLAGS_PARTIAL);
        assert(rm(ctx.get(), 0, 701));
        assert(decode(ctx.get(), 6, n0 + 5, n0 + 60, 1) == 0);
        assert(decode(ctx.get(), 6, 701, 760, 0) == 0);

        // a full state goes to another stream
        const auto state = save(ctx.get(), 1, 0);
        assert(rm(ctx.get(), 2, 0));
        load(ctx.get(), state, 2, 0);
        assert(decode(ctx.get(), 7, n0 + 60, n0 + 90, 2) == 0);
        assert(decode(ctx.get(), 7, n0 + 60, n0 + 90, 1) == 0);

        // the whole context
        std::vector<uint8_t> all(llama_state_get_size(ctx.get()));
        assert(llama_state_get_data(ctx.get(), all.data(), all.size()) == all.size());
        assert(decode(ctx.get(), 8, 760, 800, 0) == 0);
        assert(llama_state_set_data(ctx.get(), all.data(), all.size()) == all.size());
        assert(decode(ctx.get(), 9, 760, 800, 0) == 0);
        assert(decode(ctx.get(), 9, n0 + 90, n0 + 99, 2) == 0);
    }

    // sequences that share a stream keep the plain cache
    void run_unified() {
        auto ctx = make(4096, 512, 128, 2, 0, GGML_TYPE_F16, true);
        assert(decode(ctx.get(), 0, 0, 301, 0) == 0);
        llama_memory_seq_cp(llama_get_memory(ctx.get()), 0, 1, -1, -1);
        assert(decode(ctx.get(), 1, 301, 340, 1) == 0);
        assert(decode(ctx.get(), 2, 301, 340, 0) == 0);
    }

    // a batch that does not fit fails after some of its ubatches found cells, and the stream goes on where it was
    void run_failed_batch() {
        auto ctx = make(2*2048, 1024, 128, 2, 0, GGML_TYPE_F16);
        assert(decode(ctx.get(), 0, 0, 1500, 0) == 0);
        assert(decode(ctx.get(), 1, 0, 1300, 1) == 0);
        assert(decode(ctx.get(), 1, 1300, 2200, 1) != 0);
        // long enough that the search for cells does not start over from cell 0
        assert(decode(ctx.get(), 1, 1300, 1428, 1) == 0);
        assert(decode(ctx.get(), 1, 1428, 1700, 1) == 0);
        assert(decode(ctx.get(), 0, 1500, 1510, 0) == 0);
    }

    // the drafting context: a rollback that it refuses empties the sequence, which goes on from the same position
    void run_draft_context() {
        auto ctx_tgt = make(4096, 512, 128, 1, 0, GGML_TYPE_F16);
        auto ctx_dft = make(4096, 512, 128, 1, 0, GGML_TYPE_F16);
        assert(decode(ctx_dft.get(), 0, 0, 2503) == 0);

        common_memory mem;
        mem.init(ctx_tgt.get(), ctx_dft.get());
        mem.seq_rm(0, 1001, -1);
        assert(llama_memory_seq_pos_max(llama_get_memory(ctx_dft.get()), 0) == -1);
        assert(decode(ctx_dft.get(), 1, 1001, 1100) == 0);
    }

    static std::string state_path(const std::string & path, bool trim, const char * kind) {
        return path + (trim ? ".1." : ".0.") + kind;
    }

    static std::vector<uint8_t> read_file(const std::string & path) {
        std::ifstream file(path, std::ios::binary);
        std::vector<uint8_t> res((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
        assert(!res.empty());
        return res;
    }

    // refused with a message, and the context can go on
    void refuse(llama_context * ctx, const std::vector<uint8_t> & state, uint32_t flags, const char * reason) {
        g_log.clear();
        assert(llama_state_seq_set_data_ext(ctx, state.data(), state.size(), 0, flags) == 0);
        if (g_log.find(reason) == std::string::npos) {
            fprintf(stderr, "refused without \"%s\"; the log of the call was:\n%s\n", reason, g_log.c_str());
        }
        assert(g_log.find(reason) != std::string::npos);
        assert(llama_memory_seq_pos_max(llama_get_memory(ctx), 0) == -1);
        assert(decode(ctx, 0, 0, 303) == 0);
    }

    std::vector<float> logits_of(llama_context * ctx, uint32_t text, uint32_t p0, uint32_t p1) {
        std::vector<float> res;
        keep = &res;
        assert(decode(ctx, text, p0, p1) == 0);
        keep = nullptr;
        return res;
    }

    // the states that a run with the other setting saved: a chat with the full index, as v1.2.4 has it, goes on with the
    // smaller one as if it had been read with it. The other direction, and another precision, are refused
    void run_foreign(const std::string & path, bool save_only) {
        const uint32_t n = 2503; // longer than the ring, and in the middle of a block

        for (const ggml_type type : { GGML_TYPE_F16, GGML_TYPE_Q4_0 }) {
            const auto make_ctx = [&] { return make(4096, 512, 128, 1, 0, type); };

            const std::string full    = std::string("full.")    + ggml_type_name(type);
            const std::string partial = std::string("partial.") + ggml_type_name(type);

            auto native = make_ctx();
            assert(decode(native.get(), 0, 0, n) == 0);

            if (save_only) {
                for (const uint32_t flags : { 0u, FLAGS_PARTIAL }) {
                    const auto state = save(native.get(), 0, flags);
                    std::ofstream(state_path(path, trim, (flags ? partial : full).c_str()), std::ios::binary).write((const char *) state.data(), state.size());
                }
                continue;
            }

            const auto state_full    = read_file(state_path(path, !trim, full.c_str()));
            const auto state_partial = read_file(state_path(path, !trim, partial.c_str()));

            if (!trim) {
                auto ctx = make_ctx();
                refuse(ctx.get(), state_full, 0, "AIDEV_IDXCACHE_TRIM");
                // a plain cache does not know about the raw keys at the end of a trimmed partial state
            } else {
                auto ctx = make_ctx();
                assert(decode(ctx.get(), 9, 0, 77) == 0); // another chat was here before
                g_log.clear();
                load(ctx.get(), state_full, 0, 0);
                assert(g_log.find("it was converted to the smaller one") != std::string::npos);

                // the memory, then what comes out of it
                assert(save(ctx.get(), 0, 0) == save(native.get(), 0, 0));
                assert(save(ctx.get(), 0, FLAGS_PARTIAL) == save(native.get(), 0, FLAGS_PARTIAL));

                // back to the saved point while the ring still has its keys, as v1.2.4 saves such points along with a chat
                for (llama_context * cur : { ctx.get(), native.get() }) {
                    assert(decode(cur, 2, n, n + 400) == 0);
                    load(cur, state_partial, 0, FLAGS_PARTIAL);
                    assert(rm(cur, 0, n));
                }
                assert(logits_of(ctx.get(), 3, n, n + 1200) == logits_of(native.get(), 3, n, n + 1200));

                // and never read back: the same again
                auto fresh = make_ctx();
                assert(decode(fresh.get(), 0, 0, n) == 0);
                auto again = make_ctx();
                load(again.get(), state_full, 0, 0);
                assert(logits_of(again.get(), 4, n, n + 1200) == logits_of(fresh.get(), 4, n, n + 1200));

                // the keys are gone by now
                refuse(again.get(), state_partial, FLAGS_PARTIAL, "AIDEV_IDXCACHE_TRIM");
            }

            // another precision, from a run with the same setting
            const ggml_type other = type == GGML_TYPE_F16 ? GGML_TYPE_Q4_0 : GGML_TYPE_F16;
            auto ctx = make_ctx();
            refuse(ctx.get(), read_file(state_path(path, trim, (std::string("full.") + ggml_type_name(other)).c_str())), 0,
                    "another precision of the chat memory");
        }
    }
};

static int run_model(const std::string & path_model, const std::string & path_out, const std::string & what) {
    llama_log_set([](ggml_log_level, const char * text, void *) { g_log += text; }, nullptr);
    llama_backend_init();

    // select a few pools only, so the scores decide what the attention sees
    llama_model_kv_override overrides[2] = {};
    overrides[0].tag     = LLAMA_KV_OVERRIDE_TYPE_INT;
    overrides[0].val_i64 = 64;
    snprintf(overrides[0].key, sizeof(overrides[0].key), "qwen4exp.attention.indexer.top_k");

    ggml_backend_dev_t devs[] = { nullptr };

    auto params = llama_model_default_params();
    params.devices      = devs;
    params.n_gpu_layers = 0;
    params.kv_overrides = overrides;

    llama_model_ptr model(llama_model_load_from_file(path_model.c_str(), params));
    if (!model) {
        fprintf(stderr, "failed to load %s\n%s\n", path_model.c_str(), g_log.c_str());
        return 1;
    }

    const char * env = getenv("AIDEV_IDXCACHE_TRIM");

    runner r;
    r.model   = model.get();
    r.trim    = env && atoi(env);
    r.n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));

    if (what == "foreign") {
        r.run_foreign(path_out, false);
        return 0;
    }

    r.out.open(path_out + (r.trim ? ".1" : ".0"), std::ios::binary);

    r.run_one_seq(2048,   64, GGML_TYPE_F16);
    r.run_one_seq(2048,  512, GGML_TYPE_F16);
    r.run_one_seq(2048, 1024, GGML_TYPE_Q8_0);
    r.run_one_seq(2048,  512, GGML_TYPE_Q4_0);
    r.run_one_seq(   7,    7, GGML_TYPE_F16); // ubatches that start and end anywhere in a block
    r.run_same_position();
    r.run_streams(GGML_TYPE_F16);
    r.run_streams(GGML_TYPE_Q8_0);
    r.run_streams(GGML_TYPE_Q4_0);
    r.run_failed_batch();
    r.run_draft_context();
    r.run_unified();
    r.run_foreign(path_out, true);

    r.out.close();
    return r.out ? 0 : 1;
}

static void set_trim(const char * value) {
#ifdef _WIN32
    _putenv_s("AIDEV_IDXCACHE_TRIM", value);
#else
    setenv("AIDEV_IDXCACHE_TRIM", value, 1);
#endif
}

static bool same_files(const std::string & a, const std::string & b, size_t & size) {
    std::ifstream fa(a, std::ios::binary);
    std::ifstream fb(b, std::ios::binary);
    std::vector<char> ba(1 << 20);
    std::vector<char> bb(1 << 20);
    size = 0;
    while (true) {
        fa.read(ba.data(), ba.size());
        fb.read(bb.data(), bb.size());
        if (fa.gcount() != fb.gcount() || memcmp(ba.data(), bb.data(), fa.gcount()) != 0) {
            fprintf(stderr, "the files differ within the 1 MiB after byte %zu\n", size);
            return false;
        }
        size += fa.gcount();
        if (fa.gcount() == 0) {
            return size > 0;
        }
    }
}

//
// chat memory that grows with the chat (AIDEV_KV_LAZY)
//

#if defined(_WIN32)
static bool is_committed(const void * p) {
    MEMORY_BASIC_INFORMATION info;
    assert(VirtualQuery(p, &info, sizeof(info)) == sizeof(info));
    return info.State == MEM_COMMIT;
}
#endif

static void test_lazy_region() {
    const size_t size = 64u*1024*1024 + 3*lazy_page; // the last piece is a short one

    char * a = (char *) lazy_alloc(size);
    char * b = (char *) lazy_alloc(size);
    assert(a != nullptr && b != nullptr);
    assert(lazy_register(a, size) && lazy_register(b, size));
    assert(lazy_find(a) == size && lazy_find(b) == size && lazy_find(a + lazy_page) == 0);

    const size_t places[] = { 0, 1, 5u*1024*1024 + 7, size - 1 };

    for (int round = 0; round < 2; ++round) {
#if defined(_WIN32)
        for (size_t i : places) {
            assert(!is_committed(a + i)); // nothing is taken before the first touch
        }
#endif
        for (size_t i : places) {
            assert(a[i] == 0); // reads as zeros
            a[i] = (char) (i % 100 + 1);
        }
        for (size_t i : places) {
            assert(a[i] == (char) (i % 100 + 1));
        }
#if defined(_WIN32)
        assert(is_committed(a) && !is_committed(a + 20u*1024*1024)); // only the touched pieces are taken
#endif
        assert(lazy_zero(a, size)); // given back, and the same again
    }

    // the first touch of the same pieces by several threads loses nothing
    {
        std::vector<std::thread> threads;
        for (size_t t = 0; t < 4; ++t) {
            threads.emplace_back([=] {
                for (size_t i = t; i < size; i += lazy_page) {
                    b[i] = (char) (t + 1);
                }
            });
        }
        for (auto & t : threads) {
            t.join();
        }
        for (size_t t = 0; t < 4; ++t) {
            for (size_t i = t; i < size; i += lazy_page) {
                assert(b[i] == (char) (t + 1));
            }
        }
    }

    // one region goes, the other one still works
    lazy_unregister(b);
    lazy_free(b, size);
    assert(lazy_find(b) == 0 && lazy_find(a) == size);
    a[7] = 7;
    assert(a[7] == 7);

    lazy_unregister(a);
    lazy_free(a, size);
    assert(lazy_find(a) == 0);

    lazy_other_out_of_memory(); // no region is live: it returns, and the caller reports its error as before
}

#if defined(_WIN32)
// a process of its own: it may take 256 MiB from the system and writes to 1 GiB of chat memory, with several threads
static int run_lazy_oom() {
    HANDLE job = CreateJobObjectA(nullptr, nullptr);
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limit = {};
    limit.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_PROCESS_MEMORY;
    limit.ProcessMemoryLimit               = 256u*1024*1024;
    if (job == nullptr || !SetInformationJobObject(job, JobObjectExtendedLimitInformation, &limit, sizeof(limit)) ||
            !AssignProcessToJobObject(job, GetCurrentProcess())) {
        return 2;
    }

    const size_t size = 1024u*1024*1024;
    char * p = (char *) lazy_alloc(size);
    if (p == nullptr || !lazy_register(p, size)) {
        return 3;
    }
    std::vector<std::thread> threads;
    for (size_t t = 0; t < 4; ++t) {
        threads.emplace_back([=] {
            for (size_t i = t*(size/4); i < (t + 1)*(size/4); i += lazy_page) {
                p[i] = 1;
            }
        });
    }
    for (auto & t : threads) {
        t.join();
    }
    return 0; // must not be reached
}

// a process of its own: the chat memory is there, but another request for memory is the one that the system refuses
static int run_lazy_oom_other() {
    HANDLE job = CreateJobObjectA(nullptr, nullptr);
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limit = {};
    limit.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_PROCESS_MEMORY;
    limit.ProcessMemoryLimit               = 256u*1024*1024;
    if (job == nullptr || !SetInformationJobObject(job, JobObjectExtendedLimitInformation, &limit, sizeof(limit)) ||
            !AssignProcessToJobObject(job, GetCurrentProcess())) {
        return 2;
    }

    const size_t size = 1024u*1024*1024;
    char * p = (char *) lazy_alloc(size);
    if (p == nullptr || !lazy_register(p, size)) {
        return 3;
    }
    for (size_t i = 0; i < 64u*1024*1024; i += lazy_page) {
        p[i] = 1;
    }
    try {
        volatile size_t n = 512u*1024*1024; // as the work buffer of a step, which also grows with the chat
        std::vector<char> work(n);
        work[n - 1] = 1;
        return 4; // must not be reached: the limit is smaller
    } catch (const std::bad_alloc &) {
        lazy_other_out_of_memory();
    }
    return 0; // must not be reached
}

// no memory left: one line, a fixed exit code, no crash. The launcher relies on both, so they are written out here
static void test_lazy_oom(const char * exe, const char * how) {
    const char * file = "test-idxcache-trim.oom.txt";
    const int    code = std::system((std::string("\"\"") + exe + "\" " + how + " 2> " + file + "\"").c_str());

    std::ifstream f(file);
    const std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    f.close();
    std::remove(file);

    printf("out of memory (%s): exit code %d, stderr '%s'\n", how, code, text.c_str());
    fflush(stdout);
    assert(code == 12);
    assert(text == "aidev: out of memory: the chat memory could not grow\n");
}

// the same with a stderr that takes no byte any more: a pipe that is full and that nobody reads, as with an app that hangs
static void test_lazy_oom_full_pipe() {
    SECURITY_ATTRIBUTES sa = { sizeof(sa), nullptr, TRUE };
    HANDLE pipe_r = nullptr;
    HANDLE pipe_w = nullptr;
    assert(CreatePipe(&pipe_r, &pipe_w, &sa, 4096));
    assert(SetHandleInformation(pipe_r, HANDLE_FLAG_INHERIT, 0));

    // fill it without waiting, then make it wait again for the child
    DWORD mode = PIPE_READMODE_BYTE | PIPE_NOWAIT;
    assert(SetNamedPipeHandleState(pipe_w, &mode, nullptr, nullptr));
    size_t n_filled = 0;
    for (DWORD n = 1; n > 0; n_filled += n) {
        if (!WriteFile(pipe_w, "x", 1, &n, nullptr)) {
            n = 0;
        }
    }
    mode = PIPE_READMODE_BYTE | PIPE_WAIT;
    assert(SetNamedPipeHandleState(pipe_w, &mode, nullptr, nullptr));

    char exe[MAX_PATH];
    assert(GetModuleFileNameA(nullptr, exe, sizeof(exe)) > 0);
    std::string cmd = std::string("\"") + exe + "\" --lazy-oom";

    STARTUPINFOA si = {};
    si.cb         = sizeof(si);
    si.dwFlags    = STARTF_USESTDHANDLES;
    si.hStdInput  = GetStdHandle(STD_INPUT_HANDLE);
    si.hStdOutput = GetStdHandle(STD_OUTPUT_HANDLE);
    si.hStdError  = pipe_w;

    PROCESS_INFORMATION pi = {};
    const ULONGLONG t0 = GetTickCount64();
    assert(CreateProcessA(nullptr, cmd.data(), nullptr, nullptr, TRUE, 0, nullptr, nullptr, &si, &pi));

    const DWORD     res = WaitForSingleObject(pi.hProcess, 20000);
    const ULONGLONG t1  = GetTickCount64();
    if (res != WAIT_OBJECT_0) {
        TerminateProcess(pi.hProcess, 99);
        WaitForSingleObject(pi.hProcess, 5000);
    }
    DWORD code = 0;
    assert(GetExitCodeProcess(pi.hProcess, &code));

    printf("out of memory with a full stderr pipe (%zu bytes): exit code %lu after %.1f s\n", n_filled, code, (t1 - t0)/1000.0);
    fflush(stdout);

    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    CloseHandle(pipe_r);
    CloseHandle(pipe_w);

    assert(n_filled > 0);
    assert(res == WAIT_OBJECT_0 && code == 12);
}
#endif

int main(int argc, char ** argv) {
#if defined(_WIN32)
    if (argc == 2 && std::string(argv[1]) == "--lazy-oom") {
        return run_lazy_oom();
    }
    if (argc == 2 && std::string(argv[1]) == "--lazy-oom-other") {
        return run_lazy_oom_other();
    }
#endif
    if (argc == 5 && std::string(argv[1]) == "--run") {
        return run_model(argv[2], argv[3], argv[4]);
    }

    test_row_map();
    test_offsets();
    test_ring();
    test_ring_draft();
    test_from_plain();
    printf("row map and ring: ok\n");

    test_lazy_region();
#if defined(_WIN32)
    test_lazy_oom(argv[0], "--lazy-oom");
    test_lazy_oom(argv[0], "--lazy-oom-other");
    test_lazy_oom_full_pipe();
#endif
    printf("chat memory that grows: ok\n");

    if (argc != 3 || std::string(argv[1]) != "-m") {
        return 0;
    }

    const std::string out = std::string(argv[2]) + ".idxcache-trim";

    const auto run = [&](const char * trim, const char * what) {
        set_trim(trim);
        fflush(stdout);
        std::string cmd = std::string("\"") + argv[0] + "\" --run \"" + argv[2] + "\" \"" + out + "\" " + what;
#ifdef _WIN32
        cmd = "\"" + cmd + "\""; // cmd.exe strips the outer quotes
#endif
        printf("AIDEV_IDXCACHE_TRIM=%s, %s\n", trim, what);
        fflush(stdout);
        return std::system(cmd.c_str()) == 0;
    };

    bool ok = run("0", "all") && run("1", "all");

    size_t size = 0;
    ok = ok && same_files(out + ".0", out + ".1", size);
    printf("logits: %zu bytes, %s\n", size, ok ? "the same" : "NOT the same");

    ok = ok && run("0", "foreign") && run("1", "foreign");

    for (const char * suffix : { ".0", ".1", ".0.full.f16", ".1.full.f16", ".0.partial.f16", ".1.partial.f16",
                                 ".0.full.q4_0", ".1.full.q4_0", ".0.partial.q4_0", ".1.partial.q4_0" }) {
        if (ok) {
            std::remove((out + suffix).c_str());
        }
    }

    printf("%s\n", ok ? "ok" : "FAILED");
    return ok ? 0 : 1;
}
