// The memory of one place of the chat memory goes back to the system while the other places go on
// (AIDEV_KV_GIVE_BACK, only where the chat memory grows with the chat: AIDEV_KV_LAZY).
//
//   test-kv-give-back              everything below, without a model file
//   test-kv-give-back --off        a process of its own, as the switches are read once: AIDEV_KV_GIVE_BACK=0
//   test-kv-give-back --not-lazy   the same with AIDEV_KV_LAZY=0
//
// What must never happen: a byte of a neighbouring place changes. That chat would go on with wrong replies and no error.

#include "llama-kv-cache.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-model.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include "llama-memory-lazy.h" // last, it brings in windows.h

static void set_env(const char * name, const char * value) {
#if defined(_WIN32)
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

//
// tensors with places
//

// one tensor with its places one after the other, as K and V of a layer
struct slab {
    uint8_t * data;
    size_t    nb;      // bytes of one place
    uint32_t  n_place;

    uint8_t * place(uint32_t s) const { return data + s*nb; }
};

// never 0, and another one for each tensor and place
static uint8_t pattern(size_t t, uint32_t s, size_t i) {
    return (uint8_t) (i*2 + (i >> 11) + t*38 + s*86) | 1;
}

static void fill(const std::vector<slab> & slabs, uint32_t s) {
    for (size_t t = 0; t < slabs.size(); ++t) {
        uint8_t * p = slabs[t].place(s);
        for (size_t i = 0; i < slabs[t].nb; ++i) {
            p[i] = pattern(t, s, i);
        }
    }
}

static void fill(const std::vector<slab> & slabs) {
    for (uint32_t s = 0; s < slabs[0].n_place; ++s) {
        fill(slabs, s);
    }
}

// the whole pages inside place s of a tensor, counted from the start of the place. Written out in another way than the engine
static std::pair<size_t, size_t> whole_pages(const slab & sl, uint32_t s) {
    const uintptr_t page = lazy_system_page();
    const uintptr_t p    = (uintptr_t) sl.place(s);
    size_t from = 0;
    while (from < sl.nb && (p + from) % page != 0) {
        from++;
    }
    size_t to = sl.nb;
    while (to > from && (p + to) % page != 0) {
        to--;
    }
    return { from, to };
}

static size_t n_whole_pages(const std::vector<slab> & slabs, uint32_t s) {
    size_t res = 0;
    for (const auto & sl : slabs) {
        const auto [from, to] = whole_pages(sl, s);
        res += to - from;
    }
    return res;
}

// every byte of every place is as it was filled, only the whole pages of the place s_free read as zeros
static void check(const std::vector<slab> & slabs, int32_t s_free = -1) {
    for (size_t t = 0; t < slabs.size(); ++t) {
        for (uint32_t s = 0; s < slabs[t].n_place; ++s) {
            const auto [from, to] = (int32_t) s == s_free ? whole_pages(slabs[t], s) : std::make_pair<size_t, size_t>(0, 0);
            const uint8_t * p = slabs[t].place(s);
            size_t n_bad = 0;
            for (size_t i = 0; i < slabs[t].nb; ++i) {
                n_bad += p[i] != (i >= from && i < to ? 0 : pattern(t, s, i));
            }
            if (n_bad > 0) {
                fprintf(stderr, "tensor %zu, place %u: %zu of %zu bytes are wrong\n", t, s, n_bad, slabs[t].nb);
            }
            GGML_ASSERT(n_bad == 0);
        }
    }
}

// whether this system can say which pages have memory: Windows and Linux
#if defined(_WIN32) || defined(__linux__)
static const bool CAN_TELL = true;
#else
static const bool CAN_TELL = false;
#endif

// how many bytes of whole pages that start at p have memory now. Linux does not count that in lazy_in_use(), so the
// system is asked which pages are in RAM. ask before they are read again: a page that was only read counts there too
static size_t in_memory(const uint8_t * p, size_t size) {
#if defined(_WIN32)
    return size > 0 ? lazy_in_use((void *) p, size) : 0;
#elif defined(__linux__)
    const size_t page = lazy_system_page();
    std::vector<unsigned char> in((size + page - 1) / page);
    GGML_ASSERT(size == 0 || mincore((void *) p, size, in.data()) == 0);
    size_t res = 0;
    for (unsigned char c : in) {
        res += (c & 1) * page;
    }
    return res;
#else
    (void) p; (void) size;
    return 0;
#endif
}

// the same for the whole pages of place s, in all tensors
static size_t in_memory(const std::vector<slab> & slabs, uint32_t s) {
    size_t res = 0;
    for (const auto & sl : slabs) {
        const auto [from, to] = whole_pages(sl, s);
        res += in_memory(sl.place(s) + from, to - from);
    }
    return res;
}

//
// a region without a cache
//

struct region {
    region(uint32_t n_tensor, uint32_t n_place, size_t nb) {
        size = n_tensor*GGML_PAD(n_place*nb, lazy_page);
        base = (uint8_t *) lazy_alloc(size);
        GGML_ASSERT(base != nullptr && lazy_register(base, size));
        for (uint32_t t = 0; t < n_tensor; ++t) {
            slabs.push_back({ base + t*GGML_PAD(n_place*nb, lazy_page), nb, n_place });
        }
    }

    ~region() {
        lazy_unregister(base);
        lazy_free(base, size);
    }

    size_t give_back(uint32_t s) const {
        size_t res = 0;
        for (const auto & sl : slabs) {
            res += lazy_zero_inside(sl.place(s), sl.nb);
        }
        return res;
    }

    uint8_t * base;
    size_t    size;

    std::vector<slab> slabs;
};

static void test_region() {
    // places that do not start or end on a page, that do, and one that is as large as two pieces of the region
    for (size_t nb : { size_t(1024*1024 + 1234), size_t(16*65536), size_t(4*1024*1024 + 1) }) {
        for (uint32_t s = 0; s < 3; ++s) {
            region r(3, 3, nb);
            fill(r.slabs);
            GGML_ASSERT(!CAN_TELL || in_memory(r.slabs, s) > 0);
            GGML_ASSERT(r.give_back(s) == n_whole_pages(r.slabs, s));
            GGML_ASSERT(in_memory(r.slabs, s) == 0); // the pages went back to the system
#if defined(_WIN32)
            GGML_ASSERT(lazy_in_use(r.base, r.size) == r.size - n_whole_pages(r.slabs, s));
            GGML_ASSERT(r.give_back(s) == 0); // there is nothing left to give back
#endif
            check(r.slabs, s);

            // and the place can be used again
            fill(r.slabs, s);
            check(r.slabs);
        }
    }

    // a place that was used in part: only what it had is counted
#if defined(_WIN32)
    {
        region r(1, 2, 8*lazy_piece);
        r.slabs[0].place(1)[3*lazy_piece] = 1;
        GGML_ASSERT(r.give_back(0) == 0);
        GGML_ASSERT(r.give_back(1) == lazy_piece);
        GGML_ASSERT(lazy_in_use(r.base, r.size) == 0);
    }
#endif

    // Smaller than two pages. Less than one page never holds a whole one. Between one and two pages it depends on where the
    // place lies: the pages that it shares with a neighbour stay in every case
    const size_t page = lazy_system_page();
    for (size_t nb : { size_t(1), size_t(100), page - 1, page, page + 1, 2*page - 1 }) {
        for (uint32_t s = 0; s < 5; ++s) {
            region r(2, 5, nb);
            fill(r.slabs);
            const size_t n = r.give_back(s);
            GGML_ASSERT(n == n_whole_pages(r.slabs, s) && n <= 2*page);
            GGML_ASSERT(nb >= page || n == 0);
            check(r.slabs, s);
        }
    }
    {
        // larger than a page, but with no whole page inside: it takes a part of two pages
        region r(1, 3, page + page/4);
        fill(r.slabs);
        GGML_ASSERT(r.give_back(1) == 0);
        check(r.slabs);
    }
}

static void test_rounds() {
    const int n_round = 1000;

    region r(4, 3, 256*1024 + 777);
    fill(r.slabs);
    const size_t in_use = lazy_in_use(r.base, r.size);

    for (int i = 0; i < n_round; ++i) {
        const uint32_t s = i % 3;
        GGML_ASSERT(r.give_back(s) == n_whole_pages(r.slabs, s));
#if defined(_WIN32)
        GGML_ASSERT(lazy_in_use(r.base, r.size) == in_use - n_whole_pages(r.slabs, s));
#endif
        fill(r.slabs, s);
        GGML_ASSERT(lazy_in_use(r.base, r.size) == in_use);
    }
    check(r.slabs);
    printf("%d rounds: %zu bytes in use at the start and at the end\n", n_round, in_use);
}

//
// the caches of the engine, on a model without a file and without weights
//

static std::unique_ptr<llama_model> make_model(llm_arch arch, uint32_t n_layer, uint32_t n_embd_head) {
    std::unique_ptr<llama_model> model(llama_model_create(arch, llama_model_default_params()));
    model->hparams = {};
    model->hparams.n_layer_all        = n_layer;
    model->hparams.n_embd_head_k_full = n_embd_head;
    model->hparams.n_embd_head_v_full = n_embd_head;
    model->hparams.n_head_arr.fill(1);
    model->hparams.n_head_kv_arr.fill(1);
    std::iota(model->hparams.kv_source_impl.begin(), model->hparams.kv_source_impl.end(), 0);
    model->layers.resize(n_layer);
    return model;
}

// a chat of n tokens in the place of seq_id
static void add_chat(llama_kv_cache & kv, llama_seq_id seq_id, uint32_t n) {
    std::vector<llama_token>    token(n, 1);
    std::vector<llama_pos>      pos(n);
    std::vector<int32_t>        n_seq_id(n, 1);
    std::vector<llama_seq_id *> seq_ids(n, &seq_id);
    std::iota(pos.begin(), pos.end(), 0);

    llama_ubatch ubatch = {};
    ubatch.n_tokens     = n;
    ubatch.n_seq_tokens = n;
    ubatch.n_seqs       = 1;
    ubatch.n_seqs_unq   = 1;
    ubatch.n_pos        = 1;
    ubatch.token        = token.data();
    ubatch.pos          = pos.data();
    ubatch.n_seq_id     = n_seq_id.data();
    ubatch.seq_id       = seq_ids.data();
    ubatch.seq_id_unq   = &seq_id;

    const auto sinfo = kv.find_slot(ubatch, false);
    GGML_ASSERT(!sinfo.empty());
    kv.apply_ubatch(sinfo, ubatch);
}

static std::vector<slab> slabs_of(const llama_kv_cache & kv) {
    std::vector<slab> res;
    for (uint32_t il : kv.get_layer_ids()) {
        for (ggml_tensor * t : { kv.get_k_storage(il), kv.get_v_storage(il) }) {
            GGML_ASSERT(t != nullptr && (uint32_t) t->ne[2] == kv.get_n_stream());
            res.push_back({ (uint8_t *) t->data, t->nb[2], kv.get_n_stream() });
        }
    }
    return res;
}

static bool grows(const llama_kv_cache & kv) {
    return lazy_find(ggml_backend_buffer_get_base(kv.get_k_storage(0)->buffer)) != 0;
}

// a multiple of neither a page nor a block, and large enough: a buffer below 64 MiB does not grow with the chat
static const uint32_t N_CELLS = 40003;

struct test_cache {
    explicit test_cache(uint32_t n_cells = N_CELLS, uint32_t n_place = 3) :
        model(make_model(LLM_ARCH_LLAMA, 2, 96)),
        kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_Q8_0, false, false, false,
                n_cells, n_place, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr),
        slabs(slabs_of(kv)) {
        for (uint32_t s = 0; s < n_place; ++s) {
            add_chat(kv, s, 10);
        }
        fill(slabs);
    }

    std::unique_ptr<llama_model> model;
    llama_kv_cache               kv;
    std::vector<slab>            slabs;
};

static void test_places() {
    test_cache c;
    GGML_ASSERT(grows(c.kv));

    // no place, or a chat is still there
    GGML_ASSERT(llama_memory_seq_give_back(nullptr, 0) == 0);
    for (llama_seq_id seq_id : { -1, 0, 1, 2, 3, LLAMA_MAX_SEQ, LLAMA_MAX_SEQ + 1 }) {
        GGML_ASSERT(llama_memory_seq_give_back(&c.kv, seq_id) == 0);
    }
    GGML_ASSERT(c.kv.seq_rm(1, 1, -1)); // all but one token
    GGML_ASSERT(llama_memory_seq_give_back(&c.kv, 1) == 0);
    check(c.slabs);

    for (llama_seq_id seq_id : { 1, 0, 2 }) {
        GGML_ASSERT(c.kv.seq_rm(seq_id, -1, -1));
        check(c.slabs); // removing alone gives nothing back
        GGML_ASSERT(!CAN_TELL || in_memory(c.slabs, seq_id) > 0);

        const size_t n = llama_memory_seq_give_back(&c.kv, seq_id);
        GGML_ASSERT(n > 0 && n == n_whole_pages(c.slabs, seq_id));
        GGML_ASSERT(in_memory(c.slabs, seq_id) == 0);
        check(c.slabs, seq_id);

        // the next chat in this place
        add_chat(c.kv, seq_id, 20);
        fill(c.slabs, seq_id);
        check(c.slabs);
        GGML_ASSERT(llama_memory_seq_give_back(&c.kv, seq_id) == 0);
        for (llama_seq_id s = 0; s < 3; ++s) {
            GGML_ASSERT(c.kv.seq_pos_max(s) >= 0);
        }
    }

    // a copy that waits for the next step still reads its source, although no cell of it is in use any more
    GGML_ASSERT(c.kv.seq_rm(2, -1, -1));
    c.kv.seq_cp(0, 2, -1, -1);
    GGML_ASSERT(c.kv.seq_rm(0, -1, -1));
    GGML_ASSERT(llama_memory_seq_give_back(&c.kv, 0) == 0);
    check(c.slabs);
}

static void test_one_place() {
    test_cache c(3*N_CELLS, 1);
    GGML_ASSERT(grows(c.kv));

    GGML_ASSERT(llama_memory_seq_give_back(&c.kv, 0) == 0);
    check(c.slabs);

    // as clear(true): the whole buffer, up to the last byte
    GGML_ASSERT(c.kv.seq_rm(0, -1, -1));
    ggml_backend_buffer_t buf  = c.kv.get_k_storage(0)->buffer;
    const uint8_t *       base = (const uint8_t *) ggml_backend_buffer_get_base(buf);
    const size_t          size = ggml_backend_buffer_get_size(buf);
    GGML_ASSERT(llama_memory_seq_give_back(&c.kv, 0) == size);
    GGML_ASSERT(in_memory(base, size) == 0);
    size_t n_bad = 0;
    for (size_t i = 0; i < size; ++i) {
        n_bad += base[i] != 0;
    }
    GGML_ASSERT(n_bad == 0);

    fill(c.slabs);
    check(c.slabs);
}

// clearing the whole chat memory gives its pages back too, also with more places than one
static void test_clear() {
    test_cache c;
    ggml_backend_buffer_t buf  = c.kv.get_k_storage(0)->buffer;
    const uint8_t *       base = (const uint8_t *) ggml_backend_buffer_get_base(buf);
    const size_t          size = ggml_backend_buffer_get_size(buf);
    GGML_ASSERT(!CAN_TELL || in_memory(base, size) > 0);

    c.kv.clear(true);
    GGML_ASSERT(in_memory(base, size) == 0);
    size_t n_bad = 0;
    for (size_t i = 0; i < size; ++i) {
        n_bad += base[i] != 0;
    }
    GGML_ASSERT(n_bad == 0);

    fill(c.slabs);
    check(c.slabs);
}

// a cache that shares the layers and the cells of another one, as a drafting context can: the owner gives them back
static void test_shared() {
    test_cache c;
    llama_kv_cache shared(*c.model, false, c.model->hparams, GGML_TYPE_F16, GGML_TYPE_Q8_0, false, false, false,
            N_CELLS, 3, 0, LLAMA_SWA_TYPE_NONE, &c.kv, nullptr, nullptr, [](int32_t il) { return il; });
    GGML_ASSERT(shared.get_k_storage(0) == c.kv.get_k_storage(0));

    GGML_ASSERT(c.kv.seq_rm(1, -1, -1));
    GGML_ASSERT(llama_memory_seq_give_back(&shared, 1) == 0);
    check(c.slabs);
    GGML_ASSERT(llama_memory_seq_give_back(&c.kv, 1) == n_whole_pages(c.slabs, 1));
    check(c.slabs, 1);
}

// the memory of the qwen4exp models: the chat memory and the smaller index
static void test_index() {
    auto model = make_model(LLM_ARCH_QWEN4EXP, 1, 160);
    model->hparams.indexer_head_size      = 1056; // large, so that the index of one layer is above 64 MiB
    model->hparams.indexer_kpool          = 4;
    model->hparams.indexer_kpool_row      = 2;
    model->hparams.indexer_kpool_by_order = true;

    const auto yes = [](int32_t) { return true;  };
    const auto no  = [](int32_t) { return false; };

    llama_memory_hybrid_idx mem(*model, false, GGML_TYPE_F16, GGML_TYPE_F16, false, N_CELLS, 0, LLAMA_SWA_TYPE_NONE,
            GGML_TYPE_F32, GGML_TYPE_F32, 3, 3, 0, false, false, false, yes, no, yes, nullptr, nullptr, 512);

    auto & kv  = *mem.get_mem_attn();
    auto & idx = *mem.get_mem_idx();
    GGML_ASSERT(mem.idx_trimmed() && grows(kv) && grows(idx));

    const auto slabs_kv  = slabs_of(kv);
    const auto slabs_idx = slabs_of(idx);
    for (llama_seq_id s = 0; s < 3; ++s) {
        add_chat(kv,  s, 10);
        add_chat(idx, s, 10);
    }
    fill(slabs_kv);
    fill(slabs_idx);

    GGML_ASSERT(llama_memory_seq_give_back(&mem, 1) == 0);
    GGML_ASSERT(llama_memory_seq_rm(&mem, 1, -1, -1));
    GGML_ASSERT(llama_memory_seq_give_back(&mem, 1) == n_whole_pages(slabs_kv, 1) + n_whole_pages(slabs_idx, 1));
    check(slabs_kv,  1);
    check(slabs_idx, 1);
}

// a buffer that does not grow with the chat: nothing happens
static void test_small() {
    test_cache c(1000);
    GGML_ASSERT(!grows(c.kv));
    GGML_ASSERT(c.kv.seq_rm(1, -1, -1));
    GGML_ASSERT(llama_memory_seq_give_back(&c.kv, 1) == 0);
    check(c.slabs);
}

// with a switch off nothing happens either
static int run_off(bool lazy) {
    test_cache c;
    GGML_ASSERT(grows(c.kv) == lazy);
    GGML_ASSERT(c.kv.seq_rm(1, -1, -1));
    GGML_ASSERT(llama_memory_seq_give_back(&c.kv, 1) == 0);
    check(c.slabs);
    return 0;
}

static void run_self(const char * exe, const char * arg) {
    std::string cmd = std::string("\"") + exe + "\" " + arg;
#if defined(_WIN32)
    cmd = "\"" + cmd + "\""; // cmd.exe strips the outer quotes
#endif
    GGML_ASSERT(std::system(cmd.c_str()) == 0);
    printf("%s: ok\n", arg);
    fflush(stdout);
}

int main(int argc, char ** argv) {
    const std::string arg = argc == 2 ? argv[1] : "";

    // read once, so before the first cache
    set_env("AIDEV_KV_LAZY",       arg == "--not-lazy" ? "0" : "1");
    set_env("AIDEV_KV_GIVE_BACK",  arg == "--off"      ? "0" : "1");
    set_env("AIDEV_IDXCACHE_TRIM", "1");

    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    llama_backend_init();

    if (arg == "--off" || arg == "--not-lazy") {
        return run_off(arg == "--off");
    }

    test_region();
    printf("a region with places: ok\n");
    test_rounds();
    fflush(stdout);

    test_places();
    test_one_place();
    test_clear();
    test_shared();
    test_small();
    printf("the chat memory: ok\n");
    test_index();
    printf("the chat memory with the smaller index: ok\n");
    fflush(stdout);

    run_self(argv[0], "--off");
    run_self(argv[0], "--not-lazy");

    llama_backend_free();
    printf("test-kv-give-back: all ok\n");
    return 0;
}
