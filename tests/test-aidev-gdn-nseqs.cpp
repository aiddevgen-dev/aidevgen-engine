// test-aidev-gdn-nseqs.cpp -- deterministic multi-sequence (n_seqs > 1) decode harness for the
// AIDEV_GDN_STATE_DIRECT x AIDEV_FUSED_GDN concurrency investigation (round 10 session 4, piece/gdnfix).
//
// The server reproduction of that bug depends on HTTP arrival timing, which decides how the two
// requests' tokens get packed into batches/ubatches (split_equal lockstep: e.g. a decode token of one slot
// plus the first prompt token of the other -> an n_seqs=2 ubatch, the rest of the prompt alone, ...). This
// harness takes the timing out: it drives llama_decode() directly with a fixed, named set of batch
// compositions that mirror how llama-server builds its batches (generating slots' tokens first, then the
// prompt chunks of prompt-processing slots, in slot order; a recurrent-model prompt is fed as
// [0, n-4) then [n-4, n) because the server breaks there to create a context checkpoint), greedy (argmax)
// sampling, and prints every generated token of both sequences plus a 64-bit hash of the full logits row
// each one was sampled from. Run the same binary once per env-flag configuration and diff the outputs:
//   - a difference between flag configurations for the SAME composition is a real flag bug;
//   - a difference between compositions under the SAME flags is batch-composition numerics
//     (non-batch-invariant kernels), independent of the flags.
//
// Usage (args are the normal llama common args, parsed as the server would parse them):
//   test-aidev-gdn-nseqs -m model.gguf -c 4096 -np 2 -t 8
// env:
//   GDNH_NGEN   tokens to generate per sequence (default 24)
//   GDNH_SCEN   comma list of scenario names to run (default: all)
//   GDNH_REPEAT run the whole scenario list this many times in the same process (default 1)

#include "arg.h"
#include "common.h"
#include "llama.h"

#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(__clang__) || defined(__GNUC__)
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
#if defined(_MSC_VER)
#pragma warning(disable: 4996)
#endif

static const char * PROMPT_A = "The capital of France is Paris. The capital of Germany is";
static const char * PROMPT_B = "Once upon a time, in a small village, there lived a";

struct seq_run {
    char                     name       = '?';
    llama_seq_id             seq        = 0;
    std::vector<llama_token> prompt;
    std::vector<int>         chunk_end;          // prompt chunk boundaries (exclusive ends)
    int                      start_step = 0;     // step at which this seq's first prompt chunk joins the batch
    size_t                   n_chunks_done = 0;
    int                      n_past     = 0;
    std::vector<llama_token> out;
    std::vector<uint64_t>    hashes;
    std::vector<float>       gaps;
    int                      logit_idx  = -1;    // batch index holding this seq's next-token logits

    bool generating(int n_gen) const { return n_chunks_done == chunk_end.size() && !out.empty() && (int) out.size() < n_gen; }
    bool finished(int n_gen)   const { return (int) out.size() >= n_gen; }
};

static uint64_t fnv1a(const void * data, size_t n) {
    const uint8_t * p = (const uint8_t *) data;
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ULL; }
    return h;
}

static void sample(llama_context * ctx, int n_vocab, seq_run & s) {
    const float * logits = llama_get_logits_ith(ctx, s.logit_idx);
    int   best = 0;
    float b1 = logits[0], b2 = -1e30f;
    for (int i = 1; i < n_vocab; ++i) {
        if (logits[i] > b1) { b2 = b1; b1 = logits[i]; best = i; }
        else if (logits[i] > b2) { b2 = logits[i]; }
    }
    s.out.push_back(best);
    s.hashes.push_back(fnv1a(logits, sizeof(float) * (size_t) n_vocab));
    s.gaps.push_back(b1 - b2);
}

// one llama_decode per step, like one server update_slots() iteration: first every generating seq's last
// sampled token (in seq-list = slot order), then the next prompt chunk of every seq still in its prompt.
static bool run_scenario(llama_context * ctx, int n_vocab, std::vector<seq_run> & seqs, int n_gen) {
    llama_memory_clear(llama_get_memory(ctx), true);

    llama_batch batch = llama_batch_init(4096, 0, 1);
    bool ok = true;
    for (int step = 0; step < 8 * n_gen + 64; ++step) {
        batch.n_tokens = 0;
        auto add = [&](llama_token t, llama_pos p, llama_seq_id sid, bool want) {
            const int i = batch.n_tokens++;
            batch.token[i]     = t;
            batch.pos[i]       = p;
            batch.n_seq_id[i]  = 1;
            batch.seq_id[i][0] = sid;
            batch.logits[i]    = want;
            return i;
        };
        for (auto & s : seqs) {
            if (s.generating(n_gen)) {
                s.logit_idx = add(s.out.back(), s.n_past, s.seq, true);
                s.n_past++;
            }
        }
        for (auto & s : seqs) {
            if (s.start_step <= step && s.n_chunks_done < s.chunk_end.size()) {
                const int b = s.n_chunks_done == 0 ? 0 : s.chunk_end[s.n_chunks_done - 1];
                const int e = s.chunk_end[s.n_chunks_done];
                const bool last_chunk = s.n_chunks_done + 1 == s.chunk_end.size();
                for (int j = b; j < e; ++j) {
                    const bool want = last_chunk && j + 1 == e;
                    const int i = add(s.prompt[j], (llama_pos) j, s.seq, want);
                    if (want) {
                        s.logit_idx = i;
                    }
                }
                s.n_past = e;
                s.n_chunks_done++;
            }
        }
        if (batch.n_tokens == 0) {
            bool all_done = true;
            for (auto & s : seqs) all_done = all_done && s.finished(n_gen);
            if (all_done) break;
            continue; // nothing to do this step (a seq still waiting to join)
        }
        const int rc = llama_decode(ctx, batch);
        if (rc != 0) {
            fprintf(stderr, "llama_decode failed rc=%d at step %d\n", rc, step);
            ok = false;
            break;
        }
        for (auto & s : seqs) {
            if (s.logit_idx >= 0) {
                sample(ctx, n_vocab, s);
                s.logit_idx = -1;
            }
        }
    }
    llama_batch_free(batch);
    return ok;
}

int main(int argc, char ** argv) {
    common_params params;
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_SERVER)) {
        return 1;
    }
    if (params.n_parallel < 1) params.n_parallel = 2;

    const int n_gen = getenv("GDNH_NGEN") ? atoi(getenv("GDNH_NGEN")) : 24;
    const std::string scen_filter = getenv("GDNH_SCEN") ? getenv("GDNH_SCEN") : "";
    const int n_repeat = getenv("GDNH_REPEAT") ? atoi(getenv("GDNH_REPEAT")) : 1;

    llama_backend_init();
    auto init = common_init_from_params(params);
    llama_model   * model = init->model();
    llama_context * ctx   = init->context();
    if (!model || !ctx) {
        fprintf(stderr, "failed to load model/context\n");
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const int n_seq_max = (int) llama_n_seq_max(ctx);

    const auto tok_a = common_tokenize(vocab, PROMPT_A, true, true);
    const auto tok_b = common_tokenize(vocab, PROMPT_B, true, true);
    printf("# n_seq_max=%d n_ctx=%u n_batch=%u n_ubatch=%u threads=%d kv_unified=%d | A=%zu tok, B=%zu tok | "
           "AIDEV_GDN_STATE_DIRECT=%s AIDEV_FUSED_GDN=%s\n",
           n_seq_max, llama_n_ctx(ctx), llama_n_batch(ctx), llama_n_ubatch(ctx), params.cpuparams.n_threads,
           (int) params.kv_unified, tok_a.size(), tok_b.size(),
           getenv("AIDEV_GDN_STATE_DIRECT") ? getenv("AIDEV_GDN_STATE_DIRECT") : "-",
           getenv("AIDEV_FUSED_GDN") ? getenv("AIDEV_FUSED_GDN") : "-");

    auto chunks = [](size_t n, bool split4) {
        std::vector<int> c;
        if (split4 && n > 4) c.push_back((int) n - 4);
        c.push_back((int) n);
        return c;
    };

    struct scen { std::string name; std::vector<seq_run> seqs; };
    std::vector<scen> scens;
    for (int split = 1; split >= 0; --split) {
        const char * sp = split ? "s4" : "w";
        // solo runs (B alone, on each seq id; A alone)
        for (int sid = 0; sid < n_seq_max && sid < 2; ++sid) {
            seq_run b; b.name = 'B'; b.seq = sid; b.prompt = tok_b; b.chunk_end = chunks(tok_b.size(), split);
            scens.push_back({ std::string("soloB_seq") + std::to_string(sid) + "_" + sp, { b } });
        }
        {
            seq_run a; a.name = 'A'; a.seq = 0; a.prompt = tok_a; a.chunk_end = chunks(tok_a.size(), split);
            scens.push_back({ std::string("soloA_seq0_") + sp, { a } });
        }
        if (n_seq_max < 2) continue;
        // pairs: slot order (A on seq0 first, or B on seq0 first), B's start relative to A's
        for (int a_first = 1; a_first >= 0; --a_first) {
            for (int d = -3; d <= 6; ++d) {
                seq_run a; a.name = 'A'; a.prompt = tok_a; a.chunk_end = chunks(tok_a.size(), split);
                seq_run b; b.name = 'B'; b.prompt = tok_b; b.chunk_end = chunks(tok_b.size(), split);
                a.seq = a_first ? 0 : 1;
                b.seq = a_first ? 1 : 0;
                a.start_step = d < 0 ? -d : 0;
                b.start_step = d > 0 ?  d : 0;
                char nm[64];
                snprintf(nm, sizeof(nm), "pair_%s_dB%+d_%s", a_first ? "A0B1" : "B0A1", d, sp);
                scens.push_back({ nm, a_first ? std::vector<seq_run>{ a, b } : std::vector<seq_run>{ b, a } });
            }
        }
    }

    for (int rep = 0; rep < n_repeat; ++rep) {
        for (auto sc : scens) {
            if (!scen_filter.empty() && ("," + scen_filter + ",").find("," + sc.name + ",") == std::string::npos) {
                continue;
            }
            if (!run_scenario(ctx, n_vocab, sc.seqs, n_gen)) {
                return 1;
            }
            for (auto & s : sc.seqs) {
                printf("rep%d %-22s %c(seq%d) tok:", rep, sc.name.c_str(), s.name, s.seq);
                for (auto t : s.out) printf(" %d", t);
                printf("\n");
                printf("rep%d %-22s %c(seq%d) hash:", rep, sc.name.c_str(), s.name, s.seq);
                for (auto h : s.hashes) printf(" %016" PRIx64, h);
                printf("\n");
                printf("rep%d %-22s %c(seq%d) gap:", rep, sc.name.c_str(), s.name, s.seq);
                for (auto g : s.gaps) printf(" %.4f", g);
                printf("\n");
            }
            fflush(stdout);
        }
    }

    llama_backend_free();
    return 0;
}
