#include "llama-memory-hybrid-idx.h"

#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-model.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <iterator>
#include <stdexcept>
#include <type_traits>

//
// llama_memory_hybrid_idx
//

// aidevgenengine idxcache: qwen4exp caches its raw indexer keys and its pooled keys in two tensors of the indexer
// cache, K (raw, one row per cell) and V (pooled, one row per cell), instead of one [raw | pooled] K row, so the
// raw-key write is a plain set_rows of the projection, with no zero half to fill and concat every token in every
// QSA layer. The pooled half that the merged row zeroed is dead: a cell's pooled slot is read only once the pool it
// represents is complete, and the ubatch that completes or touches a pool re-pools it and scatters the result over
// that slot before the gather (kpool_build_state); the padded pools read a dummy row under a -inf mask.
// Same values, same type (V takes type_k), same rows; glm5-next (key | gate | pooled) and kimi-k31 keep the merged
// K-only layout. AIDEV_IDXCACHE_MERGED=1 restores the merged layout for qwen4exp too (read once).
// The layout is modelled on ik_llama.cpp src/llama.cpp:1707-1718 (MIT), which keeps qwen4exp's raw keys (kr_l) and
// pooled keys (kp_l) in separate tensors; changed: here both are the K and V of the existing indexer llama_kv_cache,
// so allocation, clearing, stream copies, state save/load and the meta-backend split stay the generic code paths.
static bool aidev_idxcache_merged() {
    static int v = -1;
    if (v < 0) {
        const char * e = getenv("AIDEV_IDXCACHE_MERGED");
        v = e && atoi(e) ? 1 : 0;
    }
    return v == 1;
}

// type_k must quantize an indexer_head_size row in whole blocks (true for every cache type the CLI accepts, blocks
// of at most 32): then the split rows are byte for byte the two halves of the merged row, no block spans the two.
// A wider-block type passed through the API keeps the merged row, which is the only layout it can be stored in.
static bool llama_memory_hybrid_idx_pooled_sep(const llama_model & model, ggml_type type_k) {
    return model.arch == LLM_ARCH_QWEN4EXP &&
           model.hparams.indexer_kpool > 0 &&
           model.hparams.indexer_kpool_row == 2 && // raw key | pooled key
           model.hparams.indexer_head_size % ggml_blck_size(type_k) == 0 &&
           !aidev_idxcache_merged();
}

// AIDEV_IDXCACHE_TRIM=1 keeps one pooled key per pool and only the latest raw keys (read once), see llama_kv_row_map.
// A raw key is read when its pool is pooled, right after the pool's last token, and never again: a kpool of 4 then needs
// 1/4 pooled row per token instead of a raw and a pooled one. The picks and the scores are the same.
// Rows are found by cell, so this needs cell j to be token j of the stream's one sequence.
static bool aidev_idxcache_trim() {
    static int v = -1;
    if (v < 0) {
        const char * e = getenv("AIDEV_IDXCACHE_TRIM");
        v = e && atoi(e) ? 1 : 0;
    }
    return v == 1;
}

static llama_kv_row_map llama_memory_hybrid_idx_row_map(
        const llama_model & model, bool pooled_sep, llama_swa_type swa_type, uint32_t kv_size, uint32_t n_seq_max, bool unified, uint32_t n_ubatch) {
    const auto plain = llama_kv_row_map::plain(kv_size);
    if (!aidev_idxcache_trim()) {
        return plain;
    }

    const char * reason = nullptr;
    if (!pooled_sep || !model.hparams.indexer_kpool_by_order || swa_type != LLAMA_SWA_TYPE_NONE || n_ubatch == 0) {
        reason = "the indexer cache of this model or cache type has another layout";
    } else if (unified && n_seq_max > 1) {
        reason = "the sequences share one stream";
    }

    const auto res = reason ? plain : llama_kv_row_map::trimmed(kv_size, model.hparams.indexer_kpool, n_ubatch);
    if (!reason && !res.is_trimmed()) {
        reason = "the pool size does not fit";
    }
    if (reason) {
        LLAMA_LOG_INFO("%s: AIDEV_IDXCACHE_TRIM is not used, %s\n", __func__, reason);
    }

    return res;
}

llama_memory_hybrid_idx::llama_memory_hybrid_idx(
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
    const layer_filter_cb & filter_idx,
               const char * attn_mmap_dir,
    const layer_filter_cb & filter_attn_mmap,
                 uint32_t   n_ubatch,
                     bool   pick_log) :
    llama_memory_hybrid(
        model,
        no_alloc,
        type_k, type_v, v_trans, kv_size, n_swa, swa_type,
        type_r, type_s, rs_size,
        n_seq_max, n_rs_seq, rs_replay, offload, unified,
        filter_attn, filter_recr, attn_mmap_dir, filter_attn_mmap),
    hparams_idx(model.hparams),
    mem_idx(filter_idx == nullptr ? nullptr : [&] {
        // MQA with a single key head of indexer_head_size, as llama_kv_cache_dsa shapes its own
        std::fill(hparams_idx.n_head_kv_arr.begin(), hparams_idx.n_head_kv_arr.end(), 1);

        ggml_type type_v_idx  = type_v;
        bool      v_trans_idx = v_trans;

        const bool pooled_sep = llama_memory_hybrid_idx_pooled_sep(model, type_k);
        if (pooled_sep) {
            // aidevgenengine idxcache: K holds the raw key, V the pooled key, each indexer_head_size wide
            const uint32_t idx_dim = model.hparams.indexer_head_size;
            hparams_idx.n_embd_head_k_full = idx_dim;
            hparams_idx.n_embd_head_k_swa  = idx_dim;
            hparams_idx.n_embd_head_v_full = idx_dim;
            hparams_idx.n_embd_head_v_swa  = idx_dim;

            // a real V tensor this time, so not the MLA trick below
            hparams_idx.n_embd_head_k_mla_impl = 0;
            hparams_idx.n_embd_head_v_mla_impl = 0;

            // the pooled keys keep the type they had as the K row's second half, and stay plain rows for
            // get_rows/set_rows: never the transposed V layout
            type_v_idx  = type_k;
            v_trans_idx = false;
        } else {
            // a k-pool indexer caches its per-token rows and the pooled key side by side
            // (glm5-next: key | gate | pooled, qwen4exp with AIDEV_IDXCACHE_MERGED=1: key | pooled)
            hparams_idx.n_embd_head_k_full = model.hparams.indexer_head_size * (model.hparams.indexer_kpool > 0 ? model.hparams.indexer_kpool_row : 1);
        }

        // the cached indexer keys are raw, rotation happens after pooling at read time, so a
        // K-shift must not rotate them while the stream copies in the same update still apply
        hparams_idx.rope_type = LLAMA_ROPE_TYPE_NONE;

        if (!pooled_sep) {
            // fool llama_kv_cache into thinking this is a MLA cache, so it won't cache V tensors
            hparams_idx.n_embd_head_k_mla_impl = model.hparams.indexer_head_size;
            hparams_idx.n_embd_head_v_mla_impl = model.hparams.indexer_head_size;
        }

        LLAMA_LOG_INFO("%s: creating indexer KV cache, size = %u cells%s\n", __func__, kv_size,
                pooled_sep ? ", raw keys in K, pooled keys in V" : "");

        const auto row_map = llama_memory_hybrid_idx_row_map(model, pooled_sep, swa_type, kv_size, n_seq_max, unified, n_ubatch);
        if (row_map.is_trimmed()) {
            LLAMA_LOG_INFO("%s: trimmed indexer KV cache, %u raw and %u pooled keys per stream\n", __func__, row_map.n_k, row_map.n_v);
        }

        return new llama_kv_cache(
            model, no_alloc, hparams_idx, type_k, type_v_idx, v_trans_idx, offload, unified,
            kv_size, n_seq_max, n_swa, swa_type,
            nullptr, filter_idx, nullptr, nullptr, "idx_", false, nullptr, nullptr, row_map);
    }()) {
    if (mem_idx && mem_idx->get_row_map().is_trimmed()) {
        idx_rings.resize(mem_idx->get_n_stream());
        idx_blocks.resize(mem_idx->get_n_stream());
        idx_loaded.resize(mem_idx->get_n_stream(), 0);
        mem_idx->set_row_blocks(&idx_blocks);
    }

    if (pick_log && llama_idx_picks::wanted() && mem_idx && get_kpool() > 0 && get_kpool_by_order()) {
        LLAMA_LOG_INFO("%s: AIDEV_FORGET_RULE=B, counting which blocks the index picks\n", __func__);
        idx_picks.resize(n_seq_max);
    }
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) {
    // note: repeats llama_memory_hybrid::init_batch, as the indexer needs the attention slot infos that the base context hides
    do {
        balloc.split_reset();

        // follow the recurrent pattern for creating the ubatch splits
        std::vector<llama_ubatch> ubatches;

        while (true) {
            llama_ubatch ubatch;

            if (embd_all) {
                // if all tokens are output, split by sequence
                ubatch = balloc.split_seq(n_ubatch);
            } else {
                // Use non-sequential split when KV cache is unified (needed for hellaswag/winogrande/multiple-choice)
                const bool unified = (get_mem_attn()->get_n_stream() == 1);

                // [TAG_RECURRENT_ROLLBACK_SPLITS]
                // the trailing (1 + n_rs_seq) tokens of each seq must stay in the same ubatch
                //   so that the rollback snapshots remain valid
                const uint32_t n_rs_seq = get_mem_recr()->n_rs_seq;

                ubatch = balloc.split_equal(n_ubatch, !unified, n_rs_seq > 0 ? n_rs_seq + 1 : 0);
            }

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        // the graph reserve is too small for this batch: the context runs a memory update, which reserves again, then retries
        if (kpool_shared_update(ubatches)) {
            break;
        }

        // prepare the recurrent batches first
        if (!get_mem_recr()->prepare(ubatches)) {
            // TODO: will the recurrent cache be in an undefined context at this point?
            LLAMA_LOG_ERROR("%s: failed to prepare recurrent ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        // prepare the attention cache
        auto heads_attn = get_mem_attn()->prepare(ubatches);
        if (heads_attn.empty()) {
            LLAMA_LOG_ERROR("%s: failed to prepare attention ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        // the indexer uses the attention cache's slot layout; a separate one can drift from it
        llama_kv_cache::slot_info_vec_t heads_idx;
        if (mem_idx) {
            heads_idx = heads_attn;
        }

        if (idx_trimmed() && !idx_can_append(ubatches, heads_idx)) {
            LLAMA_LOG_ERROR("%s: the batch does not continue the trimmed indexer cache\n", __func__);
            return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        return std::make_unique<llama_memory_hybrid_idx_context>(
                this, std::move(heads_attn), std::move(heads_idx), std::move(ubatches));
    } while(false);

    return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_full() {
    return std::make_unique<llama_memory_hybrid_idx_context>(this);
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_update(llama_context * lctx, bool optimize) {
    return std::make_unique<llama_memory_hybrid_idx_context>(this, lctx, optimize);
}

void llama_memory_hybrid_idx::clear(bool data) {
    llama_memory_hybrid::clear(data);

    if (mem_idx) {
        mem_idx->clear(data);
        mem_idx_stale_set(-1, 0);
        std::fill(idx_rings.begin(), idx_rings.end(), llama_kv_ring());
        std::fill(idx_blocks.begin(), idx_blocks.end(), llama_idx_blocks());
        std::fill(idx_loaded.begin(), idx_loaded.end(), 0);
        std::fill(idx_picks.begin(), idx_picks.end(), llama_idx_picks());
    }
}

bool llama_memory_hybrid_idx::idx_in_order(uint32_t strm) const {
    const auto & cells = mem_idx->get_cells(strm);

    // sorted by position, then cell
    uint32_t n = 0;
    for (const auto & it : cells.seq_pos_get((llama_seq_id) strm)) {
        if (it.second != n++) {
            return false;
        }
    }

    return n == cells.get_used();
}

// The rows of a trimmed cache are right only if pool j is made of the cells kpool*j .. kpool*j + kpool - 1. That holds by itself:
// a stream has one sequence, new tokens take the first free cells, their positions only grow, and idx_can_rm lets seq_rm cut
// nothing but the end. It is checked for every batch before a cell is written, as a token in any other cell would overwrite the
// keys of another one.
// Once a stream lost pools in the middle, its rows are listed in idx_blocks and any free cell will do. Its tokens must still come
// after all others in the order of the sequence. One case is refused: an image, all of it at one position, that goes on in a later
// batch after pools were removed in between, as its new cells can be before the old ones and would regroup the pools.
bool llama_memory_hybrid_idx::idx_can_append(const std::vector<llama_ubatch> & ubatches, const llama_kv_cache::slot_info_vec_t & sinfos) const {
    auto rings = idx_rings;

    std::vector<uint32_t>  n_cells;
    std::vector<llama_pos> pos_last;
    std::vector<uint32_t>  cell_last;
    for (uint32_t s = 0; s < rings.size(); ++s) {
        const auto & sp = mem_idx->get_cells(s).seq_pos_get((llama_seq_id) s);
        n_cells.push_back(mem_idx->get_cells(s).get_used());
        pos_last.push_back(mem_idx->get_cells(s).seq_pos_max((llama_seq_id) s));
        cell_last.push_back(sp.empty() ? 0 : sp.rbegin()->second);
    }

    for (size_t u = 0; u < ubatches.size(); ++u) {
        const auto & sinfo = sinfos[u];
        const uint32_t n = (uint32_t) sinfo.size();

        for (uint32_t i = 0; i < sinfo.n_stream(); ++i) {
            const uint32_t strm = sinfo.strm[i];
            const uint32_t gone = idx_blocks[strm].n_gone;
            const bool     lost = !idx_blocks[strm].empty();

            for (uint32_t k = 0; k < n; ++k) {
                const llama_pos pos  = ubatches[u].pos[i*n + k];
                const uint32_t  cell = sinfo.idxs[i][k];
                if ((lost ? pos == pos_last[strm] && cell < cell_last[strm] : cell != n_cells[strm] + k) || pos < pos_last[strm]) {
                    return false;
                }
                pos_last[strm]  = pos;
                cell_last[strm] = cell;
            }

            if (!rings[strm].append(mem_idx->get_row_map(), n_cells[strm] + gone, n_cells[strm] + gone + n)) {
                return false;
            }
            n_cells[strm] += n;
        }
    }

    return true;
}

bool llama_memory_hybrid_idx::idx_append(const llama_kv_cache::slot_info & sinfo) {
    for (uint32_t i = 0; i < sinfo.n_stream(); ++i) {
        auto & lost = idx_blocks[sinfo.strm[i]];
        const uint32_t a = lost.empty() ? sinfo.idxs[i].front() : lost.n_tokens + lost.n_gone;
        if (!idx_rings[sinfo.strm[i]].append(mem_idx->get_row_map(), a, a + (uint32_t) sinfo.size())) {
            LLAMA_LOG_ERROR("%s: the raw keys before cell %u of stream %d are gone\n", __func__, a, sinfo.strm[i]);
            return false;
        }

        if (lost.empty()) {
            continue;
        }

        // the cells have their positions already
        const auto & cells = mem_idx->get_cells(sinfo.strm[i]);
        for (const uint32_t cell : sinfo.idxs[i]) {
            if (!lost.append(mem_idx->get_row_map(), { cells.pos_get(cell), cell })) {
                LLAMA_LOG_ERROR("%s: no row left for a pooled key of stream %d\n", __func__, sinfo.strm[i]);
                return false;
            }
        }
    }

    return true;
}

std::pair<uint32_t, uint32_t> llama_memory_hybrid_idx::idx_places(uint32_t strm, llama_pos p0, llama_pos p1) const {
    const auto & rm = mem_idx->get_row_map();
    const auto & sp = mem_idx->get_cells(strm).seq_pos_get((llama_seq_id) strm);

    return {
        idx_blocks[strm].place(rm, sp, sp.lower_bound(std::make_pair(p0, uint32_t(0)))),
        idx_blocks[strm].place(rm, sp, sp.lower_bound(std::make_pair(p1, uint32_t(0)))),
    };
}

// The end of a sequence can go, back to a cell whose pool still has its raw keys. So can whole pools in the middle, which is how a
// chat forgets its oldest part, once all their raw keys have left the ring, see llama_idx_blocks::can_rm. The first pool cannot.
bool llama_memory_hybrid_idx::idx_can_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) const {
    p0 = std::max<llama_pos>(p0, 0);
    p1 = p1 < 0 ? std::numeric_limits<llama_pos>::max() : p1;

    for (uint32_t s = 0; s < idx_rings.size(); ++s) {
        if (seq_id >= 0 && seq_id != (llama_seq_id) s) {
            continue;
        }

        const auto & rm = mem_idx->get_row_map();
        const auto & sp = mem_idx->get_cells(s).seq_pos_get((llama_seq_id) s);

        const auto [i0, i1] = idx_places(s, p0, p1);
        if (i0 >= i1) {
            continue;
        }

        const bool ok = i1 == sp.size() ?
            idx_rings[s].has_tail(rm, i0 + idx_blocks[s].n_gone) :
            seq_id >= 0 && idx_blocks[s].can_rm(rm, idx_rings[s], i0, i1);
        if (!ok) {
            LLAMA_LOG_ERROR("%s: the trimmed indexer cache cannot remove [%d, %d) of sequence %d: raw keys are left for the cells [%u, %u) of %u\n",
                    __func__, p0, p1, seq_id, idx_rings[s].lo, idx_rings[s].hi, (uint32_t) sp.size());
            return false;
        }
    }

    return true;
}

// A pooled key is only valid while the grouping that produced it holds. Grouping is sequence relative,
// so an edit at p0 leaves every pool that ends before p0 alone.
void llama_memory_hybrid_idx::mem_idx_stale_set(llama_seq_id seq_id, llama_pos p0) {
    p0 = std::max<llama_pos>(p0, 0);

    if (seq_id < 0) {
        for (auto & p : mem_idx_stale) {
            p = std::min(p, p0);
        }

        return;
    }

    GGML_ASSERT(seq_id < (llama_seq_id) LLAMA_MAX_SEQ);

    mem_idx_stale[seq_id] = std::min(mem_idx_stale[seq_id], p0);
}

// An edit at or below the first position moves pos_min, which regroups the whole sequence.
llama_pos llama_memory_hybrid_idx::mem_idx_stale_pos(llama_seq_id seq_id, llama_pos p0) const {
    if (seq_id < 0 || p0 <= mem_idx->seq_pos_min(seq_id)) {
        return 0;
    }

    return p0;
}

bool llama_memory_hybrid_idx::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    if (!idx_can_rm(seq_id, p0, p1)) {
        return false;
    }

    // same order as llama_memory_hybrid::seq_rm: the recurrent cache can refuse, so try it first
    if (!get_mem_recr()->seq_rm(seq_id, p0, p1)) {
        return false;
    }

    if (mem_idx) {
        const llama_pos stale = mem_idx_stale_pos(seq_id, p0);

        // pools that go from the middle, idx_can_rm let them: from here on the rows of the stream are listed
        // while the cells are still there, as their order says which pools these are
        if (seq_id >= 0 && (size_t) seq_id < idx_rings.size()) {
            const auto & rm = mem_idx->get_row_map();
            const auto & sp = mem_idx->get_cells(seq_id).seq_pos_get(seq_id);

            const auto [i0, i1] = idx_places(seq_id, std::max<llama_pos>(p0, 0), p1 < 0 ? std::numeric_limits<llama_pos>::max() : p1);
            if (i0 < i1 && i1 < sp.size()) {
                auto & lost = idx_blocks[seq_id];
                if (lost.empty()) {
                    lost.init(rm, sp);
                }
                lost.rm(rm, i0, i1);
            }
        }

        mem_idx->seq_rm(seq_id, p0, p1);
        mem_idx_stale_set(seq_id, stale);
        picks_rm(seq_id, p0, p1);

        for (uint32_t s = 0; s < idx_rings.size(); ++s) {
            const uint32_t n = mem_idx->get_cells(s).get_used();
            if (!idx_blocks[s].empty()) {
                idx_blocks[s].cut(mem_idx->get_row_map(), n);
            }
            idx_rings[s].cut(n + idx_blocks[s].n_gone);
            if (n == 0) {
                idx_loaded[s] = 0;
            }
        }
    }

    return get_mem_attn()->seq_rm(seq_id, p0, p1);
}

void llama_memory_hybrid_idx::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    // only whole sequences are copied: the recurrent state ignores the range, and a shared cell holds a single pool grouping
    GGML_ASSERT(p0 <= 0 && p1 < 0 && "partial seq_cp is not supported");

    llama_memory_hybrid::seq_cp(seq_id_src, seq_id_dst, p0, p1);

    if (mem_idx) {
        mem_idx->seq_cp(seq_id_src, seq_id_dst, p0, p1);
        // a whole sequence copy gives the destination the source's pools, rep rows included: the source keeps its
        // pooled keys, the destination rebuilds its layout and re-pools into the same rows
        mem_idx_stale_set(seq_id_dst, 0);

        if (idx_trimmed()) {
            idx_rings [seq_id_dst] = idx_rings [seq_id_src];
            idx_blocks[seq_id_dst] = idx_blocks[seq_id_src];
            idx_loaded[seq_id_dst] = idx_loaded[seq_id_src];
        }
        if (picks_on()) {
            idx_picks[seq_id_dst] = idx_picks[seq_id_src];
        }
    }
}

void llama_memory_hybrid_idx::seq_keep(llama_seq_id seq_id) {
    llama_memory_hybrid::seq_keep(seq_id);

    if (mem_idx) {
        mem_idx->seq_keep(seq_id);
        // every other sequence loses its cells, so their layouts must rebuild
        mem_idx_stale_set(-1, 0);
        for (size_t s = 0; s < idx_picks.size(); ++s) {
            if ((llama_seq_id) s != seq_id) {
                idx_picks[s] = {};
            }
        }
    }
}

void llama_memory_hybrid_idx::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    llama_memory_hybrid::seq_add(seq_id, p0, p1, shift);

    if (mem_idx) {
        // a negative shift moves the cells below p0, so they regroup as well
        const llama_pos stale = mem_idx_stale_pos(seq_id, shift < 0 ? p0 + shift : p0);
        mem_idx->seq_add(seq_id, p0, p1, shift);
        mem_idx_stale_set(seq_id, stale);
        picks_rm(seq_id, 0, -1); // the log goes by the positions, a chat that is shifted does not forget
    }
}

void llama_memory_hybrid_idx::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    llama_memory_hybrid::seq_div(seq_id, p0, p1, d);

    if (mem_idx) {
        mem_idx->seq_div(seq_id, p0, p1, d);
        mem_idx_stale_set(seq_id, 0);
        picks_rm(seq_id, 0, -1);
    }
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_hybrid_idx::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> mb = llama_memory_hybrid::memory_breakdown();

    if (mem_idx) {
        for (const auto & buft_size : mem_idx->memory_breakdown()) {
            mb[buft_size.first] += buft_size.second;
        }
    }

    return mb;
}

void llama_memory_hybrid_idx::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    // A stream that lost pools and has a checkpoint restored but was not cut back to it yet can miss the raw keys of its last pool.
    // Its state would load wrong, so it is refused before a byte of it is written.
    for (uint32_t s = 0; s < idx_blocks.size(); ++s) {
        if (!idx_blocks[s].empty() && (seq_id < 0 || seq_id == (llama_seq_id) s) && !io.layout_only() &&
                !idx_rings[s].has_tail(mem_idx->get_row_map(), idx_blocks[s].n_tokens + idx_blocks[s].n_gone)) {
            throw std::runtime_error("the raw keys of the last pool are gone");
        }
    }

    llama_memory_hybrid::state_write(io, seq_id, flags);

    // [TAG_HYBRID_IDX_STATE] the indexer section goes last, so it is a pure suffix: an old reader stops early instead of misparsing it
    if (mem_idx) {
        mem_idx->state_write(io, seq_id, flags);
    }

    if (idx_trimmed() && (flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)) {
        idx_tail_write(io, seq_id);
    }

    // a partial state has none: the counts stay here while the chat grows. the compat id of a state does not depend on them
    if (picks_on() && !(flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) && !io.layout_only()) {
        picks_write(io, seq_id);
    }
}

// A partial state holds no keys, as they stay in the caches while the sequence grows. The raw keys do not, so the state has
// the few that a pool still needs when the sequence is cut back to this point.
static constexpr uint32_t LLAMA_IDX_STATE_TAIL = 0x4c494154; // "TAIL"

void llama_memory_hybrid_idx::idx_tail_write(llama_io_write_i & io, llama_seq_id seq_id) const {
    const auto & rm = mem_idx->get_row_map();

    io.write(&LLAMA_IDX_STATE_TAIL, sizeof(LLAMA_IDX_STATE_TAIL));
    io.write(&rm.block, sizeof(rm.block));

    for (uint32_t s = 0; s < idx_rings.size(); ++s) {
        if (seq_id >= 0 && seq_id != (llama_seq_id) s) {
            continue;
        }

        const uint32_t n = mem_idx->get_cells(s).get_used();
        const uint32_t b = rm.block_start(n);

        // as the ring counts, see llama_idx_blocks
        const uint32_t gone = idx_blocks[s].n_gone;

        if (!idx_rings[s].has_tail(rm, n + gone)) {
            throw std::runtime_error("the raw keys of the last pool are gone");
        }

        io.write(&n, sizeof(n));
        if (b < n) {
            mem_idx->k_rows_write(io, s, b + gone, n + gone);
        }
    }
}

void llama_memory_hybrid_idx::idx_tail_read(llama_io_read_i & io, llama_seq_id seq_id) {
    const auto & rm = mem_idx->get_row_map();

    uint32_t magic = 0;
    uint32_t block = 0;
    bool     is_plain = false;
    try {
        io.read(&magic, sizeof(magic));
        io.read(&block, sizeof(block));
    } catch (const std::exception &) {
        is_plain = true; // the end of the state: it is from a full index, as v1.2.4 saves them along with a chat
    }

    // the sequence is cut back to the position of this state next, that works without a tail while the ring still has the raw keys
    for (uint32_t s = 0; is_plain && s < idx_rings.size(); ++s) {
        if (seq_id >= 0 && seq_id != (llama_seq_id) s) {
            continue;
        }

        const auto &   sp = mem_idx->get_cells(s).seq_pos_get((llama_seq_id) s);
        const auto     it = sp.lower_bound(std::make_pair(get_mem_recr()->seq_pos_max((llama_seq_id) s) + 1, uint32_t(0)));
        const uint32_t n  = idx_blocks[s].place(rm, sp, it);
        if (!idx_rings[s].has_tail(rm, n + idx_blocks[s].n_gone)) {
            throw std::runtime_error("the saved point in the chat is from the full index and the smaller one has not enough keys left "
                    "to go on from there, see AIDEV_IDXCACHE_TRIM");
        }
    }
    if (is_plain) {
        return;
    }

    if (magic != LLAMA_IDX_STATE_TAIL || block != rm.block) {
        throw std::runtime_error("the partial state has no raw indexer keys for this trimmed cache, see AIDEV_IDXCACHE_TRIM");
    }

    for (uint32_t s = 0; s < idx_rings.size(); ++s) {
        if (seq_id >= 0 && seq_id != (llama_seq_id) s) {
            continue;
        }

        uint32_t n;
        io.read(&n, sizeof(n));
        if (n > mem_idx->get_size()) {
            throw std::runtime_error("the partial state has more cells than this cache");
        }

        const uint32_t b = rm.block_start(n);

        // The place where the sequence goes on from this state. It is n unless pools before it were removed after the state was saved:
        // then the same tokens are at an earlier place, or their pool is one of those that went. The positions tell which.
        const auto &    sp    = mem_idx->get_cells(s).seq_pos_get((llama_seq_id) s);
        const llama_pos p     = get_mem_recr()->seq_pos_max((llama_seq_id) s);
        const auto      it    = sp.lower_bound(std::make_pair(p + 1, uint32_t(0)));
        const uint32_t  place = idx_blocks[s].place(rm, sp, it);

        if (!idx_blocks[s].empty() || (idx_loaded[s] && p >= 0 && place < n)) {
            const uint32_t i = place + idx_blocks[s].n_gone;

            if (b < n) {
                mem_idx->k_rows_read(io, s, rm.block_start(i), rm.block_start(i) + (n - b));
            }

            if (i % rm.block == n % rm.block && it != sp.begin() && std::prev(it)->first == p) {
                idx_rings[s].restore(rm, i); // the last token before the state is still there, and so is its pool
            } else {
                idx_rings[s].lo = i; // no raw key is left: the sequence can go on from the start of a pool only, which needs none
                idx_rings[s].hi = i;
            }
            continue;
        }

        if (b < n) {
            mem_idx->k_rows_read(io, s, b, n);
        }
        idx_rings[s].restore(rm, n);
    }
}

void llama_memory_hybrid_idx::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    // note: repeats llama_memory_hybrid::state_read
    // the indexer needs the attention cache's cells, and a half-failed restore must leave all three caches alike

    // [TAG_HYBRID_IDX_SINFO]
    // the indexer restore adopts the attention cache's layout instead of searching for cells of its own
    // two find_slot calls agree only while both caches see the same occupancy, which a restore cannot promise
    llama_kv_cache::slot_info_vec_t sinfos_attn;

    try {
        // the indexer cache has the SWA type of the attention cache, so both read the same partial state
        get_mem_attn()->state_read_sinfo(io, seq_id, flags, mem_idx ? &sinfos_attn : nullptr, nullptr);

        get_mem_recr()->state_read(io, seq_id, flags);

        // [TAG_HYBRID_IDX_STATE] must mirror the write order in state_write
        bool from_plain = false; // the state has the raw keys of all cells
        if (mem_idx) {
            mem_idx->state_read_sinfo(io, seq_id, flags, nullptr, &sinfos_attn, &from_plain);
            // a restore that rewrites cells does it behind the pool layout's back
            if (!sinfos_attn.empty()) {
                mem_idx_stale_set(seq_id, 0);
            }
        }

        if (idx_trimmed() && (flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)) {
            idx_tail_read(io, seq_id);
        } else {
            for (uint32_t s = 0; s < idx_rings.size(); ++s) {
                if (seq_id >= 0 && seq_id != (llama_seq_id) s) {
                    continue;
                }
                const uint32_t n = mem_idx->get_cells(s).get_used();
                idx_blocks[s] = {};
                idx_loaded[s] = 1;
                if (!idx_in_order(s)) {
                    // the chat lost pools in the middle before it was saved, its rows come in the order of its tokens
                    // a full index has them in the order of the cells, that cannot be converted
                    const auto & sp = mem_idx->get_cells(s).seq_pos_get((llama_seq_id) s);
                    if (from_plain || sp.size() != n) {
                        throw std::runtime_error("the state has cells that a trimmed indexer cache cannot hold");
                    }
                    idx_blocks[s].init(mem_idx->get_row_map(), sp);
                }
                idx_rings[s] = {};
                if (from_plain) {
                    idx_rings[s].restore_all(mem_idx->get_row_map(), n);
                } else {
                    idx_rings[s].restore(mem_idx->get_row_map(), n);
                }
            }
            if (from_plain) {
                LLAMA_LOG_INFO("%s: the saved chat has the full index, it was converted to the smaller one\n", __func__);
            }
        }

        if (mem_idx && !(flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)) {
            picks_read(io, seq_id);
        }

    } catch (...) {
        // a half-restored context is the one state the indexer cannot fix by itself: attention holds new cells, the indexer old ones
        // drop what was being restored from all of them, which is a state they do agree on.
        state_drop(seq_id);

        throw;
    }
}

void llama_memory_hybrid_idx::state_drop(llama_seq_id seq_id) {
    // dropped directly, not via seq_rm: the recurrent cache may refuse it and then only the other two get cleared
    if (seq_id < 0) {
        clear(true);

        return;
    }

    get_mem_attn()->state_clear(seq_id);
    get_mem_recr()->seq_rm(seq_id, -1, -1);

    if (mem_idx) {
        mem_idx->state_clear(seq_id);
        mem_idx_stale_set(seq_id, 0);
        picks_rm(seq_id, 0, -1);

        if ((size_t) seq_id < idx_rings.size()) {
            idx_rings [seq_id] = {};
            idx_blocks[seq_id] = {};
            idx_loaded[seq_id] = 0;
        }
    }
}

uint32_t llama_memory_hybrid_idx::state_parts_tokens(llama_seq_id seq_id) const {
    const uint32_t n = get_mem_attn()->state_parts_tokens(seq_id);

    // the recurrent state has to be the one after the last token
    if (n == 0 || get_mem_recr()->seq_pos_max(seq_id) != (llama_pos) n - 1) {
        return 0;
    }

    if (mem_idx && mem_idx->state_parts_tokens(seq_id) != n) {
        return 0;
    }

    // a trimmed cache finds its rows by the number of the token only while nothing was taken out of the middle
    if (idx_trimmed() && (!idx_blocks[seq_id].empty() || !idx_in_order(seq_id) || !idx_rings[seq_id].has_tail(mem_idx->get_row_map(), n))) {
        return 0;
    }

    return n;
}

std::vector<llama_kv_cache::state_rows_t> llama_memory_hybrid_idx::state_rows(llama_seq_id seq_id, uint32_t n0, uint32_t n1, uint32_t n_use) const {
    std::vector<llama_kv_cache::state_rows_t> res;

    get_mem_attn()->state_rows(seq_id, n0, n1, n_use, res);

    if (mem_idx) {
        // a pool that was not complete at n0 got its pooled key later, and that can be in the row of an older member
        const uint32_t n0_pool = n0 - n0 % std::max(1u, get_kpool());

        mem_idx->state_rows(seq_id, n0_pool, n1, n_use, res);
    }

    return res;
}

void llama_memory_hybrid_idx::state_rest_write(llama_io_write_i & io, llama_seq_id seq_id) const {
    get_mem_attn()->state_cells_write(io, seq_id);
    if (mem_idx) {
        mem_idx->state_cells_write(io, seq_id);
    }

    // the recurrent state and the raw keys of the last pool
    state_write(io, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
}

void llama_memory_hybrid_idx::state_rest_read(llama_io_read_i & io, llama_seq_id seq_id) {
    // as in state_read(): the three caches are restored together or not at all, and the indexer takes the cells of the attention
    try {
        llama_kv_cache::slot_info sinfo_attn;
        get_mem_attn()->state_cells_read(io, seq_id, sinfo_attn, nullptr);

        if (mem_idx) {
            llama_kv_cache::slot_info sinfo_idx;
            mem_idx->state_cells_read(io, seq_id, sinfo_idx, &sinfo_attn);
            mem_idx_stale_set(seq_id, 0);

            if (idx_trimmed()) {
                if (!idx_in_order(seq_id)) {
                    throw std::runtime_error("the cells of a trimmed indexer cache are not in order");
                }
                idx_blocks[seq_id] = {};
                idx_loaded[seq_id] = 1;
                idx_rings [seq_id] = {};
            }
        }

        state_read(io, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);

        // the rest carries no counts of what the index read: those of the chat that was here before must not stay
        if (picks_on() && mem_idx && seq_id >= 0 && (size_t) seq_id < idx_picks.size()) {
            idx_picks[seq_id] = {};
            idx_picks[seq_id].n_faded = (mem_idx->seq_pos_max(seq_id) + 1)/llama_idx_picks::N_FADE;
        }
    } catch (...) {
        state_drop(seq_id);

        throw;
    }
}

llama_kv_cache * llama_memory_hybrid_idx::get_mem_idx() const {
    return mem_idx.get();
}

//
// llama_memory_hybrid_idx_context
//

// streams in each ubatch's slot info, matching get_k/get_v's `ns`
static std::vector<uint32_t> llama_memory_hybrid_idx_ns(const llama_kv_cache::slot_info_vec_t & sinfos) {
    std::vector<uint32_t> res;
    res.reserve(sinfos.size());

    for (const auto & sinfo : sinfos) {
        res.push_back(sinfo.s1 - sinfo.s0 + 1);
    }

    return res;
}

// Which cells of a sequence make up which pool, for the whole cache.
struct llama_memory_hybrid_idx::kpool_layout {
    struct seq {
        llama_pos pos_min = 0;
        uint32_t  strm    = 0; // Stream holding this sequence's cells
        std::vector<std::pair<llama_pos, uint32_t>> cells; // Position and stream local cell pairs, sorted by position.
        std::vector<uint32_t> pools;

        // Where the pool scan stopped, so an append resumes instead of starting over.
        size_t j_next = 0;
    };

    std::array<seq, LLAMA_MAX_SEQ> seqs;

    uint32_t n_pool_real = 0;
};

// Which pools of the layout the current ubatch must re-pool, in the layout's pool order.
struct llama_memory_hybrid_idx_context::kpool_state {
    std::vector<uint32_t> is_new;
    std::vector<uint32_t> rep_gen; // per global cell, the generation that last marked a pool with that rep
    uint32_t generation = 0;

    uint32_t n_pool_real = 0;
    uint32_t n_pool_ub   = 0; // pools of the ubatch's sequences, the only ones the indexer scores
    uint32_t n_new       = 0;
    uint32_t n_new_g     = 1; // graph size of the new pool list, stable across decode steps
};

namespace {

// The last padded pool is always unused.
uint32_t kpool_pad(uint32_t n_pool) {
    return std::max<uint32_t>(64u, GGML_PAD(n_pool + 1, 64u));
}

// Rank of (pos, cell) in a sequence's cells sorted by position then cell, or -1 when absent.
// In order mode the rank alone places a token: cells sharing a position (M-RoPE images) have distinct ranks.
int64_t kpool_rank(const std::vector<std::pair<llama_pos, uint32_t>> & cells, llama_pos pos, uint32_t cell) {
    auto it = std::lower_bound(cells.begin(), cells.end(), std::make_pair(pos, cell));
    return it != cells.end() && it->second == cell && it->first == pos ? it - cells.begin() : -1;
}

}

llama_memory_hybrid_idx::~llama_memory_hybrid_idx() = default;

const llama_memory_hybrid_idx::kpool_layout & llama_memory_hybrid_idx::kpool_layout_get() const {
    GGML_ASSERT(kpool_lay != nullptr);

    return *kpool_lay;
}

// Pools are fixed by the positions relative to the sequence's first one, so the layout survives a plain
// append. A sequence edit can regroup them, and mem_idx_stale tells us it happened.
const llama_memory_hybrid_idx::kpool_layout & llama_memory_hybrid_idx::kpool_layout_update() {
    GGML_ASSERT(mem_idx != nullptr);

    if (!kpool_lay) {
        kpool_lay = std::make_unique<kpool_layout>();
    }

    auto & lay = *kpool_lay;

    const uint32_t kpool       = get_kpool();
    const uint32_t n_stream_kv = mem_idx->get_n_stream();
    const bool     unified     = n_stream_kv == 1;

    lay.n_pool_real = 0;

    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        auto & sq = lay.seqs[s];

        // a non unified cache gives each sequence its own stream, with stream local cell indices
        if (!unified && s >= (llama_seq_id) n_stream_kv) {
            sq = kpool_layout::seq();
            continue;
        }

        const auto & cells = mem_idx->get_cells(unified ? 0 : s);
        const auto & sp    = cells.seq_pos_get(s);

        sq.strm = unified ? 0 : mem_idx->get_stream(s);

        // an append (POS_CLEAN) or an edit after pos_min keeps every cell and pool before the stale position
        // speculative decoding edits the end of the sequence on each rejected draft, a full rebuild there costs O(n_ctx) per step
        const llama_pos stale = mem_idx_stale[s];
        bool keep = !sq.cells.empty() && !sp.empty() && sq.pos_min == sp.begin()->first && stale > sq.pos_min;
        if (keep) {
            if (stale != POS_CLEAN) {
                const auto cut = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(stale, uint32_t(0)));
                sq.cells.erase(cut, sq.cells.end());
                while (!sq.pools.empty() && sq.pools.back() + kpool > sq.cells.size()) {
                    sq.pools.pop_back();
                }
                sq.j_next = sq.pools.empty() ? 0 : sq.pools.back() + kpool;
            }
            auto it = stale == POS_CLEAN ? sp.upper_bound(sq.cells.back()) : sp.lower_bound(std::make_pair(stale, uint32_t(0)));
            for (; it != sp.end(); ++it) {
                sq.cells.push_back(*it);
            }
            keep = sq.cells.size() == sp.size();
        }

        // a new sequence, an edit at or before pos_min, or cells that do not match: group the whole sequence again
        if (!keep) {
            sq.cells.assign(sp.begin(), sp.end());
            sq.pools.clear();
            sq.j_next  = 0;
            sq.pos_min = sp.empty() ? 0 : sp.begin()->first;
        }

        // Pools start at the first valid token
        size_t j = sq.j_next;
        if (hparams_idx.indexer_kpool_by_order) {
            // consecutive cells in sequence order, whatever their positions
            for (; j + kpool <= sq.cells.size(); j += kpool) {
                sq.pools.push_back((uint32_t) j);
            }
        } else {
            while (j + kpool <= sq.cells.size()) {
                const llama_pos p0 = sq.cells[j].first;
                if ((p0 - sq.pos_min) % (llama_pos) kpool != 0) {
                    ++j;
                    continue;
                }
                bool ok = true;
                for (uint32_t k = 1; k < kpool; ++k) {
                    if (sq.cells[j + k].first != p0 + (llama_pos) k) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    sq.pools.push_back((uint32_t) j);
                    j += kpool;
                } else {
                    ++j;
                }
            }
        }
        sq.j_next = j;

        lay.n_pool_real += (uint32_t) sq.pools.size();
    }

    return lay;
}

uint32_t llama_memory_hybrid_idx::kpool_n_max() const {
    const uint64_t n_pool_stream = mem_idx->get_size() / get_kpool();
    GGML_ASSERT(n_pool_stream * mem_idx->get_n_seq_max() <= UINT32_MAX - 64);

    return (uint32_t) (n_pool_stream * (kpool_shared ? mem_idx->get_n_seq_max() : mem_idx->get_n_stream()));
}

bool llama_memory_hybrid_idx::kpool_shared_update(const std::vector<llama_ubatch> & ubatches) {
    // only a unified cache shares cells between sequences
    if (!mem_idx || get_kpool() == 0 || kpool_shared || mem_idx->get_n_stream() != 1) {
        return false;
    }

    const auto & cells = mem_idx->get_cells(0);

    std::array<uint32_t, LLAMA_MAX_SEQ> n_cells;
    uint64_t n_cells_all = 0;
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        n_cells[s] = (uint32_t) cells.seq_pos_get(s).size();
        n_cells_all += n_cells[s];
    }

    bool shared = n_cells_all > cells.get_used();
    for (const auto & ubatch : ubatches) {
        for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
            for (int32_t k = 0; k < ubatch.n_seq_id[i]; ++k) {
                n_cells[ubatch.seq_id[i][k]]++;
            }
            shared = shared || ubatch.n_seq_id[i] > 1;
        }
    }

    // without shared cells the pools cannot pass the bound, a batch that does not fit fails in prepare
    if (!shared) {
        return false;
    }

    uint64_t n_pool = 0;
    for (const uint32_t n : n_cells) {
        n_pool += n / get_kpool();
    }

    if (n_pool <= kpool_n_max()) {
        return false;
    }

    const uint32_t n_pool_max = kpool_n_max();

    kpool_shared = true;
    kpool_stale  = true;

    LLAMA_LOG_INFO("%s: sequences share cells, the graph reserve grows from %u to %u pools\n", __func__, n_pool_max, kpool_n_max());

    return true;
}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(llama_memory_status status) :
    llama_memory_hybrid_context(status) {}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(llama_memory_hybrid_idx * mem) :
    llama_memory_hybrid_context(mem),
    mem(mem),
    // graph reservation walks a full context, and qwen4exp builds the sparse attention only when this is set
    // without it the reserved worst case is the dense graph, so ggml-alloc must grow the buffer on the first decode
    ns_ubatch(mem->get_mem_idx() == nullptr ?
        std::vector<uint32_t>() : std::vector<uint32_t>{ mem->get_mem_idx()->get_n_stream() }),
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        new idx_context(this, mem->get_mem_idx())) {
    if (kpool_track()) {
        mem->kpool_layout_update();
        auto st = kpool_build_sizes();
        st.n_pool_real = std::max(st.n_pool_real, mem->kpool_n_max());
        st.n_pool_ub   = st.n_pool_real;
        st.n_new   = st.n_pool_real;
        st.n_new_g = std::max(st.n_new, 1u);
        kpool_st = std::make_unique<kpool_state>(std::move(st));
        i_kpool  = 0;
    }
}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(
        llama_memory_hybrid_idx * mem,
                  llama_context * lctx,
                           bool   optimize) :
    llama_memory_hybrid_context(mem, lctx, optimize),
    mem(mem),
    // update() applies a pending cross-stream seq_cp, else the copy keeps stale indexer keys
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        mem->get_mem_idx()->init_update(lctx, optimize)),
    reserve_stale(mem->kpool_reserve_stale()) {}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(
        llama_memory_hybrid_idx * mem,
                slot_info_vec_t   sinfos_attn,
                slot_info_vec_t   sinfos_idx,
      std::vector<llama_ubatch>   ubatches) :
    // note: the base copies the ubatches; ctx_idx gets a copy of its own
    llama_memory_hybrid_context(mem, std::move(sinfos_attn), ubatches),
    mem(mem),
    ns_ubatch(llama_memory_hybrid_idx_ns(sinfos_idx)),
    sinfos_kpool(mem->get_mem_idx() != nullptr && mem->get_kpool() > 0 && mem->get_kpool_by_order() ? sinfos_idx : slot_info_vec_t()),
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        new idx_context(this, mem->get_mem_idx(), std::move(sinfos_idx), ubatches)) {
    // Sequence edits force the touched positions to re-pool.
    mem_idx_stale_batch = mem->mem_idx_stale_get();
}

llama_memory_hybrid_idx_context::~llama_memory_hybrid_idx_context() = default;

bool llama_memory_hybrid_idx_context::next() {
    // Clear only after a successful ubatch.
    if (i_cur == 0 && mem != nullptr) {
        mem->mem_idx_stale_clear();
    }

    if (ctx_idx) {
        ctx_idx->next();
    }

    ++i_cur;

    return llama_memory_hybrid_context::next();
}

bool llama_memory_hybrid_idx_context::apply() {
    bool res = llama_memory_hybrid_context::apply();

    if (ctx_idx) {
        res = res & ctx_idx->apply();
    }

    if (reserve_stale) {
        mem->kpool_reserve_done();
    }

    if (res && !sinfos_kpool.empty() && mem->idx_trimmed()) {
        res = mem->idx_append(sinfos_kpool[i_cur]);
    }

    // Extend the pool layout with this ubatch's cells, then pick what it must re-pool.
    if (res && kpool_track()) {
        mem->kpool_layout_update();
        if (!kpool_st) {
            kpool_st = std::make_unique<kpool_state>();
        }
        kpool_build_state(get_ubatch());
        i_kpool  = i_cur;
    }

    return res;
}

llama_memory_status llama_memory_hybrid_idx_context::get_status() const {
    const llama_memory_status res = llama_memory_hybrid_context::get_status();

    // a new pool bound is an update: the context reserves its worst-case graph again after it
    if (res == LLAMA_MEMORY_STATUS_NO_UPDATE && reserve_stale) {
        return LLAMA_MEMORY_STATUS_SUCCESS;
    }

    return res;
}

bool llama_memory_hybrid_idx_context::kpool_track() const {
    // Derived from mem instead of being cached.
    return mem != nullptr && mem->get_mem_idx() != nullptr && mem->get_kpool() > 0 && !ns_ubatch.empty();
}

const llama_memory_hybrid_idx_context::idx_context * llama_memory_hybrid_idx_context::get_idx() const {
    return static_cast<const idx_context *>(ctx_idx.get());
}

void llama_memory_hybrid_idx_context::idx_context::set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    llama_kv_cache_context::set_input_k_idxs(dst, ubatch);

    if (!owner->mem->idx_trimmed()) {
        return;
    }

    const auto &   rm    = owner->mem->get_mem_idx()->get_row_map();
    const auto &   sinfo = owner->sinfos_kpool[owner->i_cur];
    const uint32_t n     = (uint32_t) sinfo.size();

    for (uint32_t i = 0; i < sinfo.n_stream(); ++i) {
        const auto & lost = owner->mem->idx_blocks_get(sinfo.strm[i]);
        if (lost.empty()) {
            continue;
        }

        // the ubatch is the end of the sequence
        for (uint32_t k = 0; k < n; ++k) {
            ((int64_t *) dst->data)[i*n + k] = lost.row_k(rm, sinfo.strm[i], lost.n_tokens - n + k);
        }
    }
}

uint32_t llama_memory_hybrid_idx_context::get_n_stream() const {
    GGML_ASSERT(i_cur < ns_ubatch.size());

    return ns_ubatch[i_cur];
}

llama_memory_hybrid_idx_context::kpool_access::kpool_access(ggml_context * ctx, ggml_tensor * k, ggml_tensor * v, int64_t n_embd) :
    ctx(ctx), pooled_sep(v != nullptr) {
    if (v != nullptr) {
        // aidevgenengine idxcache: K rows are the raw keys, V rows the pooled keys, one row of each per cell
        // (see llama_memory_hybrid_idx_pooled_sep): the same rows as the two halves of the merged K row
        // a trimmed cache has fewer rows of both, see llama_kv_row_map
        GGML_ASSERT(k->ne[0] == n_embd && v->ne[0] == n_embd);
        GGML_ASSERT(v->type == k->type);
        GGML_ASSERT(v->ne[2] == k->ne[2]);
        GGML_ASSERT(ggml_is_contiguous(k) && ggml_is_contiguous(v));

        // full-storage views across all streams, as below
        key_gate = ggml_view_2d(ctx, k, n_embd, k->ne[1]*k->ne[2], k->nb[1], 0);
        pooled   = ggml_view_2d(ctx, v, n_embd, v->ne[1]*v->ne[2], v->nb[1], 0);

        return;
    }

    // rows are the per-token part (glm5-next: key | gate, qwen4exp: key), then the pooled key
    const int64_t n_tok = k->ne[0] - n_embd;
    GGML_ASSERT(n_tok > 0 && n_tok % n_embd == 0);

    const int64_t n_cells = k->ne[1]*k->ne[2];

    // Pool indices can refer to other streams. Revisit these full-storage views if that changes:
    // https://github.com/ggml-org/llama.cpp/pull/27773#discussion_r4130905603
    key_gate = ggml_view_2d(ctx, k, n_tok,  n_cells, k->nb[1], 0);
    pooled   = ggml_view_2d(ctx, k, n_embd, n_cells, k->nb[1], ggml_row_size(k->type, n_tok));
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::gather_key_gate(ggml_tensor * idxs) const {
    return ggml_get_rows(ctx, key_gate, idxs);
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::scatter_pooled(ggml_tensor * values, ggml_tensor * idxs) const {
    return ggml_set_rows(ctx, pooled, values, idxs);
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::gather_pooled(ggml_tensor * idxs) const {
    return ggml_get_rows(ctx, pooled, idxs);
}

bool llama_memory_hybrid_idx_context::kpool_access::is_host() const {
    const ggml_tensor * k = key_gate->view_src ? key_gate->view_src : key_gate;
    return k->buffer != nullptr && ggml_backend_buffer_is_host(k->buffer);
}

llama_memory_hybrid_idx_context::kpool_access llama_memory_hybrid_idx_context::get_kpool_access(
        ggml_context * ctx, int32_t il, int64_t n_embd) const {
    GGML_ASSERT(mem != nullptr && mem->get_mem_idx() != nullptr);

    // the V storage is null for the merged K-only layouts (MLA trick), non-null when the pooled keys are split off
    const auto * idx = mem->get_mem_idx();
    return kpool_access(ctx, idx->get_k_storage(il), idx->get_v_storage(il), n_embd);
}

// k-pool DSA indexer (glm5-next, qwen4exp QSA)

// Sizes only, used by the full cache context so get_n_kpool() works during graph reserve.
llama_memory_hybrid_idx_context::kpool_state llama_memory_hybrid_idx_context::kpool_build_sizes() const {
    const auto & lay = mem->kpool_layout_get();

    kpool_state st;
    st.n_pool_real = lay.n_pool_real;

    return st;
}

// Which pools this ubatch must re-pool.
// Pool cache lifecycle:
// 1. cpy_k writes each token's key | gate into its idx cache row, pooled slot are zeroed.
//    (qwen4exp, aidevgenengine idxcache: cpy_k writes the raw key into the K row only; the cell's pooled slot is the
//    separate V row and keeps its old value, which nothing reads before step 3 rewrites it, see dummy_cell)
// 2. This marks the pools the ubatch touches or completes as new, during decode that's one pool every kpool tokens, zero elsewise.
// 3. The graph pools only the new pools and set_rows each result into the pooled slot of the pool's last member row.
// 4. All pools are gathered in one get_rows via pool_cells, fresh ones just written, older ones from whatever batch last wrote them.
// A seq_* edit regroups the pools from the edited position on, so it stales them and the first ubatch of the next batch
// rebuilds them from the still-valid key | gate rows, rewriting the (possibly different) rep rows.
// Orphaned pooled slots are never cleared, a slot is only ever read through pool_cells, which follows the current grouping.
// A trimmed idx cache has no raw rows to rebuild from, and needs none: an edit only cuts the end of a sequence, so the pools
// before it stay as they are, and the first pool after it gets its last token, thus its pooled key, from a later ubatch.
// Or it takes whole pools out of the middle: those behind them keep their members and their rows, see llama_idx_blocks.
// A copied or restored sequence brings its pooled rows along.
void llama_memory_hybrid_idx_context::kpool_build_state(const llama_ubatch & ubatch) {
    const auto & lay = mem->kpool_layout_get();
    auto & st = *kpool_st;

    const auto *   idx     = mem->get_mem_idx();
    const uint32_t kv_size = idx->get_size();
    const uint32_t kpool   = mem->get_kpool();

    st.n_pool_real = lay.n_pool_real;
    st.n_new       = 0;
    if (++st.generation == 0) {
        std::fill(st.is_new.begin(),  st.is_new.end(),  0);
        std::fill(st.rep_gen.begin(), st.rep_gen.end(), 0);
        st.generation = 1;
    }
    st.is_new.resize(lay.n_pool_real, 0);
    st.rep_gen.resize((size_t) kv_size*idx->get_n_stream(), 0);

    std::array<uint32_t, LLAMA_MAX_SEQ> pool_start;

    // a pool is marked once per rep: sequences sharing cells (a seq_cp, or tokens decoded for several sequences)
    // share their pools, whose single pooled row they all read through pool_cells, so the scatter rows stay unique
    auto mark = [&](llama_seq_id s, size_t k) {
        const auto & sq  = lay.seqs[s];
        const size_t rep = (size_t) sq.strm*kv_size + sq.cells[sq.pools[k] + kpool - 1].second;
        if (st.rep_gen[rep] != st.generation) {
            st.rep_gen[rep] = st.generation;
            st.is_new[pool_start[s] + k] = st.generation;
            ++st.n_new;
        }
    };

    uint32_t ip = 0;
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        const auto & sq = lay.seqs[s];
        pool_start[s] = ip;
        ip += (uint32_t) sq.pools.size();

        // A sequence edit invalidates only pools ending after the edited position.
        const llama_pos stale_from = i_cur == 0 && !mem->idx_trimmed() ?
            mem_idx_stale_batch[s] : llama_memory_hybrid_idx::POS_CLEAN;
        if (stale_from == llama_memory_hybrid_idx::POS_CLEAN) {
            continue;
        }

        auto first = std::lower_bound(sq.pools.begin(), sq.pools.end(), stale_from,
                [&](uint32_t j, llama_pos p) { return sq.cells[j + kpool - 1].first < p; });
        for (auto it = first; it != sq.pools.end(); ++it) {
            mark(s, it - sq.pools.begin());
        }
    }
    GGML_ASSERT(ip == st.is_new.size());

    // the indexer scores only the pools of the ubatch's sequences
    st.n_pool_ub = 0;
    for (uint32_t i = 0; i < ubatch.n_seqs_unq; ++i) {
        st.n_pool_ub += (uint32_t) lay.seqs[ubatch.seq_id_unq[i]].pools.size();
    }

    // in order mode a token's cell gives its rank, and the rank its pool: positions cannot, as an image shares one
    const bool by_order = mem->get_kpool_by_order();
    const auto *   sinfo = by_order ? &sinfos_kpool[i_cur] : nullptr;
    const uint32_t n_tps = by_order ? (uint32_t) sinfo->size() : 0;

    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        const llama_pos p = ubatch.pos[i];
        for (int32_t k = 0; k < ubatch.n_seq_id[i]; ++k) {
            const llama_seq_id s = ubatch.seq_id[i][k];
            const auto & sq = lay.seqs[s];
            if (by_order) {
                const int64_t r = kpool_rank(sq.cells, p, sinfo->idxs[i / n_tps][i % n_tps]);
                GGML_ASSERT(r >= 0);
                if ((size_t) r / kpool < sq.pools.size()) {
                    mark(s, (size_t) r / kpool);
                }
                continue;
            }
            auto it = std::upper_bound(sq.pools.begin(), sq.pools.end(), p,
                    [&](llama_pos pos, uint32_t j) { return pos < sq.cells[j].first; });
            if (it == sq.pools.begin()) {
                continue;
            }
            --it;
            if (p <= sq.cells[*it + kpool - 1].first) {
                mark(s, it - sq.pools.begin());
            }
        }
    }

    // a ubatch touches at most t_s/kpool + 1 pools per sequence, pad to that bound so the graph keeps its shape
    // as the count moves; reserve sizes the list for every pool the cache can hold, so never pad past n_pool_max
    const uint32_t n_pool_max = mem->kpool_n_max();
    const uint32_t bound = ubatch.n_tokens/kpool + ubatch.n_seqs_unq;
    st.n_new_g = std::max({st.n_new, 1u, std::min({bound, kpool_pad(st.n_pool_real) - 1, n_pool_max})});
}

const llama_memory_hybrid_idx_context::kpool_state & llama_memory_hybrid_idx_context::kpool_cur() const {
    GGML_ASSERT(kpool_st != nullptr && i_kpool == i_cur && "k-pool state read before apply()");

    return *kpool_st;
}

uint32_t llama_memory_hybrid_idx_context::get_n_kpool() const {
    return kpool_pad(kpool_cur().n_pool_ub);
}

uint32_t llama_memory_hybrid_idx_context::get_n_kpool_new() const {
    return kpool_cur().n_new_g;
}

void llama_memory_hybrid_idx_context::set_input_kpool(ggml_tensor * pool_cells, ggml_tensor * pool_idxs, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
        ggml_tensor * sel_mask, ggml_tensor * new_pool_idxs, ggml_tensor * new_pool_rep,
        const llama_ubatch * ubatch, ggml_tensor * new_pool_pos) const {
    GGML_ASSERT(mem != nullptr && mem->get_mem_idx() != nullptr);
    GGML_ASSERT(ggml_backend_buffer_is_host(pool_cells->buffer));
    GGML_ASSERT(ggml_backend_buffer_is_host(pool_idxs->buffer));
    GGML_ASSERT(ggml_backend_buffer_is_host(pool_mask->buffer));
    GGML_ASSERT(ggml_backend_buffer_is_host(tail_idxs->buffer));

    const uint32_t kpool = mem->get_kpool();
    const uint32_t n_kv  = get_idx()->get_n_kv();

    const auto & st  = kpool_cur();
    const auto & lay = mem->kpool_layout_get();

    const uint32_t n_tokens = ubatch->n_tokens;
    const uint32_t n_pool   = (uint32_t) pool_cells->ne[0];
    const uint32_t n_new    = st.n_new;
    // the graph always pools at least one entry, padded to a stable bound, see kpool_build_state
    const uint32_t n_new_g  = st.n_new_g;

    const bool by_order = mem->get_kpool_by_order();

    GGML_ASSERT(n_pool == kpool_pad(st.n_pool_ub));
    GGML_ASSERT(st.is_new.size() == st.n_pool_real);
    GGML_ASSERT(pool_mask->ne[0] == (int64_t) n_pool && pool_mask->ne[1] == (int64_t) n_tokens);
    GGML_ASSERT(tail_idxs->ne[0] == (int64_t) kpool - 1 && tail_idxs->ne[1] == (int64_t) n_tokens);
    GGML_ASSERT(pool_idxs->ne[0] == (int64_t) kpool && pool_idxs->ne[1] == (int64_t) n_pool);
    GGML_ASSERT(ggml_backend_buffer_is_host(new_pool_idxs->buffer));
    GGML_ASSERT(ggml_nelements(new_pool_idxs) == (int64_t) kpool*n_new_g);
    // the graph always scatters the fresh pooled keys back into the cache, see build_qsa_sel
    GGML_ASSERT(new_pool_rep != nullptr && ggml_backend_buffer_is_host(new_pool_rep->buffer));
    GGML_ASSERT(new_pool_rep->ne[0] == (int64_t) n_new_g);
    if (new_pool_pos != nullptr) {
        GGML_ASSERT(ggml_backend_buffer_is_host(new_pool_pos->buffer));
        GGML_ASSERT(new_pool_pos->ne[0] == 4*(int64_t) n_new_g);
    }

    const uint32_t n_stream_kv = mem->get_mem_idx()->get_n_stream();

    // the raw row of a cell and the pooled row of a pool's last cell: both the cell itself, unless the cache is trimmed
    const auto & rm      = mem->get_mem_idx()->get_row_map();
    const bool   trimmed = rm.is_trimmed();

    // Sequences present in this ubatch, only their pools are scored.
    std::vector<uint8_t> seq_in_ub(LLAMA_MAX_SEQ, 0);
    for (uint32_t i = 0; i < n_tokens; ++i) {
        for (int32_t k = 0; k < ubatch->n_seq_id[i]; ++k) {
            seq_in_ub[ubatch->seq_id[i][k]] = 1;
        }
    }

    // a cell of this ubatch, written before any read, so the padded pools read a finite K row
    // aidevgenengine idxcache: with the pooled keys in their own V tensor (qwen4exp) this ubatch does not write the
    // dummy cell's pooled row, it keeps its last value: zero (buffers are cleared at allocation, clear() and failed
    // restores), a pooled key from an earlier scatter (rms-normed and rotated, so bounded), or such a row restored
    // from a state file. Finite in every case, and the padded pools are -inf in pool_mask for every token, so the
    // lightning indexer's score (sum of max(q.k, 0)*w, plus the mask) is the same -inf as with the zeroed row
    int64_t dummy_cell = 0;
    {
        const llama_seq_id s = ubatch->seq_id[0][0];
        const auto & sq = lay.seqs[s];
        auto it = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(ubatch->pos[0], 0u));
        GGML_ASSERT(it != sq.cells.end() && it->first == ubatch->pos[0]);
        // a trimmed cache has a pooled row that no pool uses, the padded entries of new_pool_rep write a finite key to it
        dummy_cell = trimmed ? rm.row_v_spare(sq.strm, 0) : rm.row_v(sq.strm, it->second);
    }

    // in order mode a token sees the pools and the tail up to its own rank in the sequence, which its cell pins down
    std::vector<int64_t> rank;
    if (by_order) {
        const auto &   sinfo = sinfos_kpool[i_cur];
        const uint32_t n_tps = (uint32_t) sinfo.size();

        rank.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; ++i) {
            rank[i] = kpool_rank(lay.seqs[ubatch->seq_id[i][0]].cells, ubatch->pos[i], sinfo.idxs[i / n_tps][i % n_tps]);
            GGML_ASSERT(rank[i] >= 0);
        }
    }

    // padding and absent cells point at the n_kv sentinel row, one past the live cells
    const int32_t sentinel = (int32_t) n_kv;

    float *  gm    = nullptr;
    uint32_t n_sel = 0;
    uint32_t n_top = 0; // Pools per token in the selection.
    if (sel_mask != nullptr) {
        GGML_ASSERT(ggml_backend_buffer_is_host(sel_mask->buffer));
        GGML_ASSERT(sel_mask->type == GGML_TYPE_F32);
        GGML_ASSERT(sel_mask->ne[3] == (int64_t) n_tokens && sel_mask->ne[1] == 1 && sel_mask->ne[2] == 1);
        n_sel = (uint32_t) sel_mask->ne[0];
        // The tail slots, when selected, are the n_sel % kpool != 0 remainder.
        n_top = n_sel / kpool;
        GGML_ASSERT(n_sel % kpool == 0 || n_sel % kpool == kpool - 1);
        gm = (float *) sel_mask->data;
    }

    // pools are laid out per sequence
    std::vector<uint32_t>  seq_pool_start(LLAMA_MAX_SEQ, 0);
    std::vector<llama_pos> pool_end;
    pool_end.reserve(n_pool);

    int32_t * pcell = (int32_t *) pool_cells->data;
    int32_t * pidx  = (int32_t *) pool_idxs->data;
    int32_t * nidx  = (int32_t *) new_pool_idxs->data;
    int64_t * nrep  = (int64_t *) new_pool_rep->data;
    int32_t * npos  = new_pool_pos != nullptr ? (int32_t *) new_pool_pos->data : nullptr;

    if (npos != nullptr) {
        std::fill(npos, npos + 4*n_new_g, 0);
    }

    // the reps of all pools, the padded new entries must not write them
    const int64_t n_cells = (int64_t) rm.n_v*n_stream_kv;
    std::vector<uint8_t> is_rep(n_new_g > n_new && !trimmed ? n_cells : 0, 0);

    uint32_t i_new  = 0;
    uint32_t ip_all = 0;
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        const auto & sq = lay.seqs[s];
        seq_pool_start[s] = (uint32_t) pool_end.size();

        // a trimmed stream that lost pools in the middle says itself where its rows are, the place of a token is its index in cells
        const llama_idx_blocks * lost = trimmed && !sq.pools.empty() && !mem->idx_blocks_get(sq.strm).empty() ? &mem->idx_blocks_get(sq.strm) : nullptr;

        for (size_t pi = 0; pi < sq.pools.size(); ++pi, ++ip_all) {
            const uint32_t j = sq.pools[pi];

            // The pooled key lives in the last member's row.
            const uint32_t rep = sq.cells[j + kpool - 1].second;
            if (!is_rep.empty()) {
                is_rep[rm.row_v(sq.strm, rep)] = 1;
            }

            if (st.is_new[ip_all] == st.generation) {
                GGML_ASSERT(i_new < n_new);
                GGML_ASSERT(lost == nullptr || (lost->n_tokens == sq.cells.size() && lost->blocks[pi].first == sq.cells[j]));
                for (uint32_t k = 0; k < kpool; ++k) {
                    const uint32_t c = sq.cells[j + k].second;
                    GGML_ASSERT(!trimmed || lost != nullptr || c == j + k);
                    nidx[(size_t) i_new*kpool + k] = (int32_t) (lost ? lost->row_k(rm, sq.strm, j + k) : rm.row_k(sq.strm, c));
                }
                nrep[i_new] = lost ? lost->row_v(rm, sq.strm, (uint32_t) pi) : rm.row_v(sq.strm, rep);
                if (npos != nullptr) {
                    // a pooled key is rotated to the M-RoPE position of its first member
                    const uint32_t c = sq.cells[j].second;
                    const auto &   e = mem->get_mem_idx()->get_cells(s).ext_get(c);
                    npos[0*n_new_g + i_new] = sq.cells[j].first;
                    npos[1*n_new_g + i_new] = e.y;
                    npos[2*n_new_g + i_new] = e.x;
                    npos[3*n_new_g + i_new] = sq.cells[j].first;
                }
                ++i_new;
            }

            if (!seq_in_ub[s]) {
                continue;
            }

            const uint32_t ip = (uint32_t) pool_end.size();
            GGML_ASSERT(ip + 1 < n_pool);

            pcell[ip] = (int32_t) (lost ? lost->row_v(rm, sq.strm, (uint32_t) pi) : rm.row_v(sq.strm, rep));
            for (uint32_t k = 0; k < kpool; ++k) {
                pidx[(size_t) ip*kpool + k] = (int32_t) sq.cells[j + k].second;
            }

            pool_end.push_back(sq.cells[j + kpool - 1].first);
        }
    }
    GGML_ASSERT(i_new == n_new);
    GGML_ASSERT(ip_all == st.n_pool_real && pool_end.size() == st.n_pool_ub);

    // Padded entries re-pool cells whose pooled slot is never read: only the reps of complete pools are read.
    // Each entry takes its own cell, entries sharing one would write it from several threads in the scatter.
    if (trimmed) {
        const uint32_t n_spare = llama_kv_row_map::N_SPARE;
        GGML_ASSERT(n_new_g - n_new <= n_spare*n_stream_kv);
        for (uint32_t i = n_new; i < n_new_g; ++i) {
            for (uint32_t k = 0; k < kpool; ++k) {
                nidx[(size_t) i*kpool + k] = 0; // any raw row, all are finite
            }
            nrep[i] = rm.row_v_spare((i - n_new)/n_spare, (i - n_new)%n_spare);
        }
    } else if (n_new_g > n_new) {
        int64_t pad_cell = 0;
        for (uint32_t i = n_new; i < n_new_g; ++i, ++pad_cell) {
            while (pad_cell < n_cells && is_rep[pad_cell]) {
                ++pad_cell;
            }
            GGML_ASSERT(pad_cell < n_cells);
            for (uint32_t k = 0; k < kpool; ++k) {
                nidx[(size_t) i*kpool + k] = (int32_t) pad_cell;
            }
            nrep[i] = pad_cell;
        }
    }

    const uint32_t n_pool_real = (uint32_t) pool_end.size();
    for (uint32_t ip = n_pool_real; ip < n_pool; ++ip) {
        pcell[ip] = (int32_t) dummy_cell; // pool_cells always addresses the K storage
        for (uint32_t k = 0; k < kpool; ++k) {
            pidx[(size_t) ip*kpool + k] = sentinel;
        }
    }

    // a pool is visible when it belongs to the token's sequence and ends at or before it
    auto fill_mask = [&](auto * data) {
        using T = std::remove_pointer_t<decltype(data)>;
        const T keep = llama_cast<T>(0.0f);
        const T drop = llama_cast<T>(-INFINITY);

        for (uint32_t i = 0; i < n_tokens; ++i) {
            const llama_seq_id s = ubatch->seq_id[i][0];
            const llama_pos    p = ubatch->pos[i];

            T * row = data + (size_t) i*n_pool;
            std::fill(row, row + n_pool, drop);

            const uint32_t p0 = seq_pool_start[s];
            const uint32_t p1 = p0 + (uint32_t) lay.seqs[s].pools.size();
            const uint32_t nv = by_order ? std::min(p1 - p0, (uint32_t) ((rank[i] + 1)/kpool)) :
                (uint32_t) (std::upper_bound(pool_end.begin() + p0, pool_end.begin() + p1, p) - (pool_end.begin() + p0));
            std::fill(row + p0, row + p0 + nv, keep);

            // Finite visible pools occupy the first min(nv, n_top) ranked slots.
            if (gm != nullptr) {
                const uint32_t nvc = std::min(nv, n_top);
                float * grow = gm + (size_t) i*n_sel;
                std::fill(grow,                        grow + (size_t) nvc*kpool,  0.0f);
                std::fill(grow + (size_t) nvc*kpool,   grow + (size_t) n_top*kpool, -INFINITY);
            }
        }
    };
    if (pool_mask->type == GGML_TYPE_F16) {
        fill_mask((ggml_fp16_t *) pool_mask->data);
    } else {
        fill_mask((float *) pool_mask->data);
    }

    int32_t * tidx = (int32_t *) tail_idxs->data;
    for (uint32_t i = 0; i < n_tokens; ++i) {
        const llama_seq_id s = ubatch->seq_id[i][0];
        const llama_pos    p = ubatch->pos[i];
        const auto & sq = lay.seqs[s];

        const uint32_t n_tail = by_order ?
            (uint32_t) ((rank[i] + 1) % kpool) :
            (uint32_t) ((p - sq.pos_min + 1) % (llama_pos) kpool);

        for (uint32_t k = 0; k < kpool - 1; ++k) {
            int32_t cell = sentinel;
            bool    real = false;
            if (k < n_tail && by_order) {
                const uint32_t c = sq.cells[rank[i] - k].second;
                cell = (int32_t) c;
                real = true;
            } else if (k < n_tail) {
                const llama_pos pt = p - (llama_pos) k;
                auto it = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(pt, 0u));
                if (it != sq.cells.end() && it->first == pt) {
                    cell = (int32_t) it->second;
                    real = true;
                }
            }
            tidx[(size_t) i*(kpool - 1) + k] = cell;

            if (gm != nullptr && n_sel % kpool != 0) {
                gm[(size_t) i*n_sel + (size_t) n_top*kpool + k] = real ? 0.0f : -INFINITY;
            }
        }
    }
}

// The indexer cache is a llama_kv_cache of its own with the same places, full or trimmed (AIDEV_IDXCACHE_TRIM): only the
// number of rows per place differs. Removing the whole sequence has already made its pools stale and its ring empty, so its
// next tokens write every key that they read, as after clear(true).
size_t llama_memory_hybrid_idx::give_back(llama_seq_id seq_id) {
    size_t res = llama_memory_hybrid::give_back(seq_id);

    if (mem_idx) {
        res += mem_idx->give_back(seq_id);
    }

    return res;
}

//
// the pick log of forgetting (AIDEV_FORGET_RULE=B), see llama_idx_picks
//

void llama_memory_hybrid_idx::picks_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    p0 = std::max<llama_pos>(p0, 0);
    p1 = p1 < 0 ? std::numeric_limits<llama_pos>::max() : p1;

    for (size_t s = 0; s < idx_picks.size(); ++s) {
        if (seq_id >= 0 && seq_id != (llama_seq_id) s) {
            continue;
        }

        // nothing is left behind the range: it was the end of the chat
        if (p1 == std::numeric_limits<llama_pos>::max() || mem_idx->seq_pos_max((llama_seq_id) s) < p0) {
            idx_picks[s].cut(p0, get_kpool());
        } else {
            idx_picks[s].rm(p0, p1);
        }
    }
}

int32_t llama_memory_hybrid_idx::seq_forget_auto(llama_seq_id seq_id, int32_t n_tokens, llama_pos p_keep_start, int32_t n_keep_newest) {
    if (seq_id < 0 || (size_t) seq_id >= idx_picks.size()) {
        return -1;
    }

    const auto &   sq    = kpool_layout_update().seqs[seq_id];
    const uint32_t kpool = get_kpool();
    if (n_tokens <= 0 || sq.pools.empty()) {
        return 0;
    }

    const auto first = [&](uint32_t j) { return sq.cells[sq.pools[j]].first; };
    const auto last  = [&](uint32_t j) { return sq.cells[sq.pools[j] + kpool - 1].first; };

    auto & log = idx_picks[seq_id];
    log.flush();
    log.sync((uint32_t) sq.pools.size(), first);

    // The first block always stays, see idx_can_rm. A block that shares a position with its neighbour is a part of an image, it
    // cannot go alone. A trimmed index lets a block go once its raw keys have left the ring.
    const int64_t p_max = (int64_t) sq.cells.back().first - std::max(n_keep_newest, 0);

    std::vector<uint32_t> blocks;
    for (uint32_t j = 1; j < sq.pools.size() && last(j) <= p_max; ++j) {
        const uint32_t i0 = sq.pools[j];
        const uint32_t i1 = i0 + kpool;
        if (first(j) < p_keep_start || sq.cells[i0 - 1].first == first(j) || (i1 < sq.cells.size() && sq.cells[i1].first == last(j))) {
            continue;
        }
        if (idx_trimmed() && !idx_blocks[seq_id].can_rm(mem_idx->get_row_map(), idx_rings[seq_id], i0, i1)) {
            continue;
        }
        blocks.push_back(j);
    }
    blocks = log.choose(std::move(blocks), ((size_t) n_tokens + kpool - 1)/kpool);

    // as positions, the layout and the log change with the first removal
    std::vector<std::array<llama_pos, 2>> ranges;
    std::vector<uint32_t>                 n_blocks;
    for (const auto & run : llama_idx_picks::runs(blocks)) {
        ranges.push_back({ first(run.first), last(run.second) + 1 });
        n_blocks.push_back(run.second - run.first + 1);
    }

    int32_t res = 0;
    for (size_t i = 0; i < ranges.size() && seq_rm(seq_id, ranges[i][0], ranges[i][1]); ++i) {
        res += (int32_t) (n_blocks[i]*kpool);
    }
    return res;
}

int32_t llama_memory_hybrid_idx::seq_rm_keep_newest() const {
    // the ring is never longer than this, see llama_kv_ring::append()
    return idx_trimmed() ? (int32_t) mem_idx->get_row_map().n_k : 0;
}

int32_t llama_memory_hybrid_idx::seq_gaps(llama_seq_id seq_id, llama_pos * gaps, int32_t n_max) const {
    if (!mem_idx || seq_id < 0 || (uint32_t) seq_id >= mem_idx->get_n_seq_max()) {
        return 0;
    }

    int32_t   res  = 0;
    llama_pos next = -1; // the position after the last one seen
    for (const auto & it : mem_idx->get_cells(mem_idx->get_n_stream() == 1 ? 0 : seq_id).seq_pos_get(seq_id)) {
        if (next >= 0 && it.first > next) {
            if (res < n_max) {
                gaps[2*res + 0] = next;
                gaps[2*res + 1] = it.first;
            }
            ++res;
        }
        next = it.first + 1;
    }
    return res;
}

// The counts are the last part of the state of a sequence, a reader that does not know them stops before it:
//   magic, number of sequences, then for each: sequence, number of blocks, one float per block in the order of the chat
static constexpr uint32_t LLAMA_IDX_STATE_PICKS = 0x4b434950; // "PICK"

void llama_memory_hybrid_idx::picks_write(llama_io_write_i & io, llama_seq_id seq_id) const {
    const auto n_blocks = [&](llama_seq_id s) {
        return (uint32_t) (mem_idx->get_cells(mem_idx->get_n_stream() == 1 ? 0 : s).seq_pos_get(s).size()/get_kpool());
    };

    uint32_t n_seq = 0;
    for (llama_seq_id s = 0; s < (llama_seq_id) idx_picks.size(); ++s) {
        n_seq += seq_id < 0 ? n_blocks(s) > 0 : seq_id == s;
    }

    io.write(&LLAMA_IDX_STATE_PICKS, sizeof(LLAMA_IDX_STATE_PICKS));
    io.write(&n_seq, sizeof(n_seq));

    for (llama_seq_id s = 0; s < (llama_seq_id) idx_picks.size(); ++s) {
        const uint32_t n = n_blocks(s);
        if (seq_id < 0 ? n == 0 : seq_id != s) {
            continue;
        }

        auto count = idx_picks[s].flushed();
        count.resize(n, 0.0f);

        const llama_seq_id id = seq_id < 0 ? s : 0;
        io.write(&id, sizeof(id));
        io.write(&n,  sizeof(n));
        io.write(count.data(), n*sizeof(float));
    }
}

// also without a log, then the counts are read and dropped. a state without them is from an engine that kept no log: all start at 0
void llama_memory_hybrid_idx::picks_read(llama_io_read_i & io, llama_seq_id seq_id) {
    for (size_t s = 0; s < idx_picks.size(); ++s) {
        if (seq_id < 0 || seq_id == (llama_seq_id) s) {
            idx_picks[s] = {};
            idx_picks[s].n_faded = (mem_idx->seq_pos_max((llama_seq_id) s) + 1)/llama_idx_picks::N_FADE;
        }
    }

    if (!io.read_if(LLAMA_IDX_STATE_PICKS)) {
        return;
    }

    uint32_t n_seq;
    io.read(&n_seq, sizeof(n_seq));

    for (uint32_t i = 0; i < n_seq; ++i) {
        llama_seq_id id;
        uint32_t     n;
        io.read(&id, sizeof(id));
        io.read(&n,  sizeof(n));
        if (n > mem_idx->get_size()) {
            throw std::runtime_error("the state counts more blocks than this cache can hold");
        }
        std::vector<float> count(n);
        io.read(count.data(), n*sizeof(float));
        for (auto & c : count) {
            if (!std::isfinite(c) || c < 0.0f) {
                c = 0.0f; // a damaged file must not upset the order of the blocks
            }
        }

        const llama_seq_id s = seq_id < 0 ? id : seq_id;
        if (s < 0 || (size_t) s >= idx_picks.size()) {
            continue;
        }

        const auto & sq = kpool_layout_update().seqs[s];
        if (n == sq.pools.size()) {
            auto & log = idx_picks[s];
            log.sync(n, [&](uint32_t j) { return sq.cells[sq.pools[j]].first; });
            log.count = std::move(count);
        }
    }
}

void llama_memory_hybrid_idx_context::picks_count(const std::vector<std::pair<ggml_tensor *, uint32_t>> & picks, ggml_backend_sched_t sched) {
    const auto &   lay      = mem->kpool_layout_get();
    const auto &   ubatch   = get_ubatch();
    const auto &   sinfo    = sinfos_kpool[i_cur];
    const uint32_t kpool    = mem->get_kpool();
    const uint32_t n_tokens = ubatch.n_tokens;
    const uint32_t n_tps    = (uint32_t) sinfo.size();

    // the ids of the picks count the blocks of the sequences of this ubatch one after the other, see set_input_kpool
    std::array<uint32_t, LLAMA_MAX_SEQ> start = {};
    {
        std::array<bool, LLAMA_MAX_SEQ> in_ub = {};
        for (uint32_t i = 0; i < ubatch.n_seqs_unq; ++i) {
            in_ub[ubatch.seq_id_unq[i]] = true;
        }
        uint32_t ip = 0;
        for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
            start[s] = ip;
            if (in_ub[s]) {
                const auto & sq = lay.seqs[s];
                ip += (uint32_t) sq.pools.size();

                auto & log = mem->picks_get(s);
                log.flush(); // the step before this one is there to stay
                log.sync((uint32_t) sq.pools.size(), [&](uint32_t j) { return sq.cells[sq.pools[j]].first; });
            }
        }
    }

    // a token sees the blocks that end at or before it. while there are few blocks, the picks are filled up with others
    struct token {
        llama_idx_picks * log;
        uint32_t          start;
        uint32_t          n;
        llama_pos         pos;
    };
    std::vector<token> tokens(n_tokens);
    for (uint32_t i = 0; i < n_tokens; ++i) {
        const llama_seq_id s    = ubatch.seq_id[i][0];
        const int64_t      rank = kpool_rank(lay.seqs[s].cells, ubatch.pos[i], sinfo.idxs[i / n_tps][i % n_tps]);
        tokens[i] = { &mem->picks_get(s), start[s], (uint32_t) ((rank + 1)/kpool), ubatch.pos[i] };
    }

    const bool later = n_tokens <= llama_idx_picks::N_WAIT_MAX;

    ggml_backend_sched_synchronize(sched);

    std::vector<int32_t> ids;
    for (const auto & [t, n_layers] : picks) {
        GGML_ASSERT(t->type == GGML_TYPE_I32 && t->ne[1] == (int64_t) n_tokens && ggml_is_contiguous(t));

        const size_t n_top = t->ne[0];
        ids.resize(n_top*n_tokens);
        ggml_backend_tensor_get(t, ids.data(), 0, ids.size()*sizeof(int32_t));

        for (uint32_t i = 0; i < n_tokens; ++i) {
            const auto & tok = tokens[i];
            for (size_t k = 0; k < n_top; ++k) {
                const uint32_t j = (uint32_t) ids[i*n_top + k] - tok.start; // below the start: a large number
                if (j >= tok.n) {
                    continue;
                }
                if (later) {
                    tok.log->pick_later(tok.pos, j, n_layers);
                } else {
                    tok.log->pick(j, n_layers);
                }
            }
        }
    }

    for (const auto & tok : tokens) {
        if (later) {
            tok.log->wait_end = std::max(tok.log->wait_end, tok.pos + 1);
        } else {
            tok.log->fade(tok.pos + 1);
        }
    }
}
