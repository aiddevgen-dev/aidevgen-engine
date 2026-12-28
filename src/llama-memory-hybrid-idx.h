#pragma once

#include "llama-memory-hybrid.h"
#include "llama-idx-picks.h"

#include <array>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

//
// llama_memory_hybrid_idx
//

// llama_memory_hybrid plus a third cache with one indexer key per token, for block-sparse attention (qwen4exp QSA)
// the indexer is a side buffer over the attention cells: same size, padding, streams and slots, so cell j is one token in both

class llama_memory_hybrid_idx : public llama_memory_hybrid {
public:
    llama_memory_hybrid_idx(
        const llama_model & model,
                     bool   no_alloc,
                            /* attn */
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                 uint32_t   kv_size,
                 uint32_t   n_swa,
           llama_swa_type   swa_type,
                            /* recurrent */
                ggml_type   type_r,
                ggml_type   type_s,
                 uint32_t   rs_size,
                            /* common */
                 uint32_t   n_seq_max,
                 uint32_t   n_rs_seq,
                     bool   rs_replay,
                     bool   offload,
                     bool   unified,
                            /* layer filters */
    const layer_filter_cb & filter_attn,
    const layer_filter_cb & filter_recr,
                            /* the indexer cache exists only if this is given */
    const layer_filter_cb & filter_idx,
                            /* K/V of the sparse attention layers in a mapped file in this dir */
               const char * attn_mmap_dir = nullptr,
    const layer_filter_cb & filter_attn_mmap = nullptr,
                            /* largest ubatch, 0 keeps the raw indexer keys of all cells, see AIDEV_IDXCACHE_TRIM */
                 uint32_t   n_ubatch = 0,
                            /* keep a pick log when AIDEV_FORGET_RULE=B asks for one */
                     bool   pick_log = false);

    // Defined out of line because kpool_layout is incomplete here.
    ~llama_memory_hybrid_idx();

    //
    // llama_memory_i
    //

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    llama_memory_context_ptr init_full() override;

    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override;

    void clear(bool data) override;

    bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) override;
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id)                                                          override;
    void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;

    // state write/load

    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0)       override;

    //
    // llama_memory_hybrid_idx specific API
    //

    // v1.2.6: the state of one sequence in parts, see llama_state_seq_rows_write() in llama.h
    uint32_t state_parts_tokens(llama_seq_id seq_id) const;
    std::vector<llama_kv_cache::state_rows_t> state_rows(llama_seq_id seq_id, uint32_t n0, uint32_t n1, uint32_t n_use) const;
    void state_rest_write(llama_io_write_i & io, llama_seq_id seq_id) const;
    void state_rest_read (llama_io_read_i  & io, llama_seq_id seq_id);
    void state_parts_drop(llama_seq_id seq_id) { state_drop(seq_id); }

    llama_kv_cache * get_mem_idx() const;   // nullptr when the model carries no indexer

    // The model's indexer pool size.
    uint32_t get_kpool() const { return hparams_idx.indexer_kpool; }

    // Whether pools are kpool consecutive cells in sequence order (qwen4exp) instead of kpool consecutive positions.
    bool get_kpool_by_order() const { return hparams_idx.indexer_kpool_by_order; }

    // Which cells of a sequence make up which pool of kpool consecutive positions (or cells, in order mode).
    // It is kept here because it outlives the batch: pools are fixed by the positions relative to the
    // sequence's first one, so a ubatch only ever appends to it. A sequence edit drops it from the stale
    // position on, or all of it for an edit at or before the first position, see mem_idx_stale.
    struct kpool_layout;

    const kpool_layout & kpool_layout_update();
    const kpool_layout & kpool_layout_get() const;

    // Most pools the layout can hold, the graph reserve is made for it.
    // A stream of N cells gives N / kpool pools while each cell has one sequence. Sequences that share cells
    // (seq_cp in a unified cache, tokens of several sequences) each list the shared pools: then it is per sequence.
    uint32_t kpool_n_max() const;

    // Set when kpool_n_max() grew: the context must reserve its worst-case graph again.
    bool kpool_reserve_stale() const { return kpool_stale; }
    void kpool_reserve_done() { kpool_stale = false; }

    // The pooled keys persist in the idx cache across batches. A sequence edit can regroup the pools
    // from some position on, which stales every pooled key at or after it. POS_CLEAN means none.
    using stale_pos_t = std::array<llama_pos, LLAMA_MAX_SEQ>;

    static constexpr llama_pos POS_CLEAN = std::numeric_limits<llama_pos>::max();

    static stale_pos_t stale_pos_clean() {
        stale_pos_t res;
        res.fill(POS_CLEAN);
        return res;
    }

    // Whether the idx cache has a pooled key per pool and only the latest raw keys, see AIDEV_IDXCACHE_TRIM.
    bool idx_trimmed() const { return !idx_rings.empty(); }

    // Trimmed idx cache only: the raw keys of these cells are about to be written.
    bool idx_append(const llama_kv_cache::slot_info & sinfo);

    // Trimmed idx cache only: the rows of a stream that lost blocks in the middle, empty for all others.
    const llama_idx_blocks & idx_blocks_get(uint32_t strm) const { return idx_blocks[strm]; }

    const stale_pos_t & mem_idx_stale_get() const { return mem_idx_stale; }
    void mem_idx_stale_clear() { mem_idx_stale.fill(POS_CLEAN); }

    // the pick log of forgetting, one per sequence (llama-idx-picks.h). empty unless AIDEV_FORGET_RULE=B
    bool              picks_on() const { return !idx_picks.empty(); }
    llama_idx_picks & picks_get(llama_seq_id seq_id) { return idx_picks.at(seq_id); }

private:
    // forget seq_id (all of it if seq_id < 0) in every cache at once, so a failed restore cannot leave the caches out of step
    // seq_id < 0 drops the whole context, as the caches themselves do on a failed restore
    void state_drop(llama_seq_id seq_id);

    // the indexer cache holds one key head per layer, so it needs its own hparams:
    // llama_kv_cache keeps a reference to what it is given
    llama_hparams hparams_idx;

    const std::unique_ptr<llama_kv_cache> mem_idx;

    // trimmed idx cache only: the raw keys that are still there, per stream
    // stream s holds sequence s alone, and cell j is its token j, so the pool of a cell is known without the layout
    std::vector<llama_kv_ring> idx_rings;

    // trimmed idx cache only: a stream that lost whole pools in the middle has its cells in any order, and its rows listed here
    std::vector<llama_idx_blocks> idx_blocks;

    // trimmed idx cache only: the stream came from a saved chat, which can have lost pools before it was saved although its cells are
    // in order now. Only an older checkpoint of that chat needs to know, see idx_tail_read
    std::vector<uint8_t> idx_loaded;

    // the places [first, second) in the sequence of the tokens at the positions [p0, p1)
    std::pair<uint32_t, uint32_t> idx_places(uint32_t strm, llama_pos p0, llama_pos p1) const;

    // false if an edit or a batch would leave a pool without its raw keys, then nothing may be changed
    bool idx_can_rm    (llama_seq_id seq_id, llama_pos p0, llama_pos p1) const;
    bool idx_can_append(const std::vector<llama_ubatch> & ubatches, const llama_kv_cache::slot_info_vec_t & sinfos) const;

    // the cells of the stream are the tokens of its sequence in order
    bool idx_in_order(uint32_t strm) const;

    // the raw keys of the incomplete last pool, for a partial state: the sequence goes on from there later
    void idx_tail_write(llama_io_write_i & io, llama_seq_id seq_id) const;
    void idx_tail_read (llama_io_read_i  & io, llama_seq_id seq_id);

    // unique_ptr because kpool_layout is incomplete here
    std::unique_ptr<kpool_layout> kpool_lay;

    // seq_id < 0 stales every sequence, p0 < 0 stales the sequence from its first position
    void mem_idx_stale_set(llama_seq_id seq_id, llama_pos p0);

    // the position an edit at p0 stales the sequence from
    llama_pos mem_idx_stale_pos(llama_seq_id seq_id, llama_pos p0) const;

    stale_pos_t mem_idx_stale = stale_pos_clean();

    // true when the sequences pass the pool bound of unshared cells with these ubatches, kpool_n_max() grows then
    bool kpool_shared_update(const std::vector<llama_ubatch> & ubatches);

    bool kpool_shared = false; // kpool_n_max() is per sequence
    bool kpool_stale  = false;

    std::vector<llama_idx_picks> idx_picks;

    // after the tokens at [p0, p1) left the caches
    void picks_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1);

    // the counts in a saved chat, after everything else
    void picks_write(llama_io_write_i & io, llama_seq_id seq_id) const;
    void picks_read (llama_io_read_i  & io, llama_seq_id seq_id);

public:
    // llama_memory_i: also the place in the indexer cache
    size_t give_back(llama_seq_id seq_id) override;

    // llama_memory_i: forgetting by the pick log
    int32_t seq_forget_auto(llama_seq_id seq_id, int32_t n_tokens, llama_pos p_keep_start, int32_t n_keep_newest) override;
    int32_t seq_gaps       (llama_seq_id seq_id, llama_pos * gaps, int32_t n_max) const override;

    // llama_memory_i: a trimmed indexer cache holds on to the tokens whose raw keys are in its ring, see idx_can_rm()
    int32_t seq_rm_keep_newest() const override;
};

class llama_memory_hybrid_idx_context : public llama_memory_hybrid_context {
public:
    class kpool_access {
    public:
        ggml_tensor * gather_key_gate(ggml_tensor * idxs) const;
        ggml_tensor * scatter_pooled(ggml_tensor * values, ggml_tensor * idxs) const;
        ggml_tensor * gather_pooled(ggml_tensor * idxs) const;

        // the rows that gather_pooled() reads, as they are stored: see llama-idx-scan.h
        ggml_tensor * stored_pooled() const { return pooled; }

        // aidevgenengine multiadd: true when the cache rows live in host memory, i.e. the ops reading them run on
        // the CPU backend (a CPU-only op such as ggml_multi_add then adds no backend split)
        bool is_host() const;

        // aidevgenengine idxcache: true when the pooled keys have a tensor of their own (the indexer cache's V,
        // qwen4exp), so a K row is the per-token key alone and cpy_k takes the projection as it is;
        // false for the merged [per-token | pooled] K rows, which cpy_k must receive whole
        bool pooled_separate() const { return pooled_sep; }

    private:
        friend class llama_memory_hybrid_idx_context;

        // v: the cache's V storage, null for the merged K-only layout
        kpool_access(ggml_context * ctx, ggml_tensor * k, ggml_tensor * v, int64_t n_embd);

        ggml_context * ctx;
        ggml_tensor  * key_gate;
        ggml_tensor  * pooled;
        bool           pooled_sep;
    };

    using slot_info_vec_t = llama_kv_cache::slot_info_vec_t;

    // The indexer cache's own context. It differs from its base only for a trimmed cache that lost pools in the middle of a
    // sequence: there the cells do not say where the raw keys of the ubatch go, so this set_input_k_idxs() hides the base's.
    class idx_context : public llama_kv_cache_context {
    public:
        template <typename... Args>
        idx_context(const llama_memory_hybrid_idx_context * owner, Args &&... args) :
            llama_kv_cache_context(std::forward<Args>(args)...), owner(owner) {}

        void set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const;

    private:
        const llama_memory_hybrid_idx_context * owner;
    };

    // used for errors
    explicit llama_memory_hybrid_idx_context(llama_memory_status status);

    // used to create a full-cache context
    explicit llama_memory_hybrid_idx_context(llama_memory_hybrid_idx * mem);

    // used to create an update context
    llama_memory_hybrid_idx_context(
            llama_memory_hybrid_idx * mem,
                      llama_context * lctx,
                               bool   optimize);

    // used to create a batch processing context from a batch
    llama_memory_hybrid_idx_context(
            llama_memory_hybrid_idx * mem,
                    slot_info_vec_t   sinfos_attn,
                    slot_info_vec_t   sinfos_idx,
          std::vector<llama_ubatch>   ubatches);

    ~llama_memory_hybrid_idx_context(); // Defined out of line because kpool_state is incomplete here.

    //
    // llama_memory_context_i
    //

    bool next()  override;
    bool apply() override;

    llama_memory_status get_status() const override;

    //
    // llama_memory_hybrid_idx_context specific API
    //

    // nullptr with no indexer, not for an update context
    const idx_context * get_idx() const;

    // streams in the current slot info, the `ns` of get_k/get_v; 1 if unified
    uint32_t get_n_stream() const;

    // glm5-next and qwen4exp, complete pools of kpool cells per sequence, scored as whole pools.
    uint32_t get_n_kpool    () const; // Padded pool count, where the last pool is always unused.
    uint32_t get_n_kpool_new() const; // Pools to re-pool this ubatch, padded to a stable bound, never below 1.
    kpool_access get_kpool_access(ggml_context * ctx, int32_t il, int64_t n_embd) const;
    // sel_mask (F32 [n_sel, 1, 1, n_tokens], can be null): 0 for the live selection slots, -inf for the dead ones
    // new_pool_pos (I32 [4*n_new]): M-RoPE position of each new pool's first member, for pooled keys rotated at pooling time
    void set_input_kpool(ggml_tensor * pool_cells, ggml_tensor * pool_idxs, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
                         ggml_tensor * sel_mask, ggml_tensor * new_pool_idxs, ggml_tensor * new_pool_rep,
                         const llama_ubatch * ubatch, ggml_tensor * new_pool_pos = nullptr) const;

    // whether the memory keeps a pick log, then the graph gives out what the index picked, see llm_graph_result::t_idx_picks
    bool picks_on() const { return mem != nullptr && mem->picks_on(); }

    // counts the picks of the current ubatch, after its graph has run
    void picks_count(const std::vector<std::pair<ggml_tensor *, uint32_t>> & picks, ggml_backend_sched_t sched);

private:
    llama_memory_hybrid_idx * mem = nullptr;

    // streams per ubatch, read from the slot infos before ctx_idx takes them
    // declared first, so it is initialised while sinfos_idx is still intact
    const std::vector<uint32_t> ns_ubatch;

    // the indexer cells of each ubatch, kept for pools in cache order (qwen4exp): token s*n + i of ubatch u
    // sits in cell idxs[s][i] of stream strm[s] of sinfos_kpool[u], and several cells can share a position
    const slot_info_vec_t sinfos_kpool;

    // null unless the model has an indexer
    const llama_memory_context_ptr ctx_idx;

    // update context only: the pool bound grew, see llama_memory_hybrid_idx::kpool_reserve_stale
    const bool reserve_stale = false;

    // mirrors the base class's ubatch cursor, which is private there
    size_t i_cur = 0;

    // Which pools of the layout this ubatch must re-pool. The layout itself belongs to the memory.
    struct kpool_state;
    kpool_state kpool_build_sizes() const;
    void kpool_build_state(const llama_ubatch & ubatch);
    const kpool_state & kpool_cur() const;

    // unique_ptr because kpool_state is incomplete here.
    std::unique_ptr<kpool_state> kpool_st;

    // The ubatch kpool_st was built for, guards against reads before apply.
    size_t i_kpool = SIZE_MAX;

    // Whether this context tracks k-pool states.
    bool kpool_track() const;

    // Positions each sequence must re-pool from, cleared only after the first ubatch succeeds
    llama_memory_hybrid_idx::stale_pos_t mem_idx_stale_batch = llama_memory_hybrid_idx::stale_pos_clean();
};
