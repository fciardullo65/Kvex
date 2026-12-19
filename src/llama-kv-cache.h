#pragma once

#include "llama-batch.h"
#include "llama-graph.h"
#include "llama-kv-cells.h"
#include "llama-memory.h"

#include <unordered_map>
#include <vector>

struct llama_cparams;
struct llama_hparams;
struct llama_model;
struct llama_context;

//
// llama_kv_cache
//

class llama_kv_cache : public llama_memory_i {
public:
    struct stream_copy_info {
        bool empty() const {
            assert(ssrc.size() == sdst.size());
            return ssrc.empty();
        }

        std::vector<uint32_t> ssrc;
        std::vector<uint32_t> sdst;
    };

    // for each ubatch, create a slot_info that contains information about where the ubatch should be inserted in the
    //   KV cells. for example, cell indices for each token, such that: token[i] -> goes to cells[idxs[i]]
    struct slot_info {
        // data for ggml_set_rows
        using idx_vec_t = std::vector<uint32_t>;

        // number of streams: ns = s1 - s0 + 1
        uint32_t s0;
        uint32_t s1;

        std::vector<llama_seq_id> strm; // [ns]
        std::vector<idx_vec_t>    idxs; // [ns]

        uint32_t head() const {
            GGML_ASSERT(idxs.size() == 1);
            GGML_ASSERT(!idxs[0].empty());

            return idxs[0][0];
        }

        void resize(size_t n) {
            strm.resize(n);
            idxs.resize(n);
        }

        size_t size() const {
            GGML_ASSERT(idxs.size() == strm.size());
            GGML_ASSERT(!idxs.empty());

            return idxs[0].size();
        }

        size_t n_stream() const {
            return strm.size();
        }

        bool empty() const {
            return idxs.empty();
        }

        void clear() {
            idxs.clear();
        }

        // check if indices are contiguous starting from head()
        bool is_contiguous() const {
            if (idxs.empty() || idxs[0].empty()) {
                return true;
            }
            if (idxs.size() > 1) {
                return false;
            }
            const uint32_t h = idxs[0][0];
            for (size_t i = 0; i < idxs[0].size(); ++i) {
                if (idxs[0][i] != h + i) {
                    return false;
                }
            }
            return true;
        }
    };

    using slot_info_vec_t = std::vector<slot_info>;

    // TODO: refactor the memory instances to not depend on `llama_model`
    //       instead pass all necessary info (e.g. hparams, dev layers, arch, etc.) directly
    //       likely through `struct llama_memory_params`
    llama_kv_cache(
            const llama_model & model,
                         bool   no_alloc,
          const llama_hparams & hparams,
                    ggml_type   type_k,
                    ggml_type   type_v,
                         bool   v_trans,
                         bool   offload,
                         bool   unified,
                     uint32_t   kv_size,
                     uint32_t   n_seq_max,
                     uint32_t   n_swa,
               llama_swa_type   swa_type,
               llama_memory_t   mem_other,
        const layer_filter_cb & filter,
        const  layer_reuse_cb & reuse,
        const  layer_share_cb & share,
        // a model can hold more than one cache, so the tensor names have to stay unique
                 const char *   name_tag = "",
                         bool           kv_host_attn = false,
                      int32_t        kv_host_block_size = 0,
                         bool           kvex_comp_kv = false,
                      double       kvex_comp_vram_mib = 0,
                      int32_t      kvex_mat_streams = 0,
                      int32_t      kvex_mat_init = 0,
                      bool         kvex_gather_fa = false,
                      uint32_t     kvex_n_ubatch = 0);

    ~llama_kv_cache() = default;

    //
    // llama_memory_i
    //

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    llama_memory_context_ptr init_full() override;

    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override;

    bool get_can_shift() const override;

    void clear(bool data) override;

    bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) override;
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id)                                                          override;
    void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) override;

    llama_pos seq_pos_min(llama_seq_id seq_id) const override;
    llama_pos seq_pos_max(llama_seq_id seq_id) const override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;

    // state write/load

    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) override;

    //
    // llama_kv_cache specific API
    //

    uint32_t get_size()     const;
    uint32_t get_n_seq_max() const;
    uint32_t get_n_stream() const;

    // Kvex Module B: the id of this cache in the host-KV stream manager (-1 if not registered)
    int32_t get_kvex_cache_id() const { return kvex_cache_id; }

    // Kvex Module B: true once a mat buffer grow failed: the cache stays on the streaming path
    bool kvex_mat_path_disabled() const { return kvex_mat_grow_failed; }

    // Kvex Module B: grow the materialized KV buffer of one device to fit
    // n_needed tokens. the buffer is scratch (the fill op rewrites it for every
    // ubatch), so no data migration: the in-flight compute still reading the
    // old buffer is synchronized before it is released. returns the new
    // capacity, 0 on failure
    uint32_t kvex_mat_grow(ggml_backend_dev_t dev, uint32_t n_needed, ggml_backend_sched_t sched);

    // Kvex Module B: grow the gather-FA dense pool of one layer to fit n_needed
    // tokens. unlike the mat buffer the pool is data (it holds the context), so
    // the grow migrates the used region D2D to the new buffer before the old one
    // is released. handle identifies the layer's pool. returns the new capacity,
    // 0 on failure
    uint32_t kvex_gather_grow(int32_t handle, uint32_t n_needed, ggml_backend_sched_t sched);

    // Kvex Module B: the RAM arena (tier 1) ggml tensors of one gather layer,
    // holding the tokens [n_vram, n_kv) that do not fit the VRAM pool. reserves
    // the manager arena capacity first (so it cannot move during the step), then
    // creates / re-points the host tensors wrapping the pinned arena (the buffer
    // does not own the pointer: the manager frees it). layout [head_dim,
    // n_head_kv, ram_ctx, n_stream] store type, same as the pool. returns the
    // arena capacity in tokens, 0 on error
    uint32_t kvex_gather_arena(int32_t handle, uint32_t n_kv, ggml_backend_sched_t sched,
                               ggml_tensor ** k, ggml_tensor ** v, uint32_t * ram_ctx);

    bool get_has_shift() const;

    ggml_type type_k() const;
    ggml_type type_v() const;

    std::vector<uint32_t> get_layer_ids() const;
    ggml_tensor * get_k_storage(int32_t il) const;

    const llama_kv_cells & get_cells(llama_seq_id seq_id) const;

    // The stream holding seq_id's cells.
    uint32_t get_stream(llama_seq_id seq_id) const;

    // Kvex Module B: valid KV count (unpadded) of a stream
    uint32_t get_n_kv_stream(uint32_t stream_idx) const;

    // state_read, plus the cells the restored tokens were placed in
    // a cache that mirrors another one (the qwen4exp indexer) must not search for its own cells: two searches agree only by luck
    //   sinfos_out: if set, filled with the layout used; a stream with no cells leaves an empty entry
    //   sinfos_in : if set, the layout to use instead of searching. one entry per stream, cell count must match the blob
    void state_read_sinfo(
            llama_io_read_i & io,
               llama_seq_id   seq_id,
      llama_state_seq_flags   flags,
          slot_info_vec_t *   sinfos_out,
    const slot_info_vec_t *   sinfos_in);

    // undo a state_read() of seq_id (-1 for the whole cache) that another memory module failed to complete
    void state_clear(llama_seq_id seq_id);

    //
    // graph_build API
    //

    uint32_t get_n_kv(const slot_info & sinfo) const;

    // get views of the current state of the cache
    ggml_tensor * get_k(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo) const;
    ggml_tensor * get_v(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo) const;

    // store k_cur and v_cur in the cache based on the provided head location
    ggml_tensor * cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il, const slot_info & sinfo) const;
    ggml_tensor * cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il, const slot_info & sinfo) const;

    //
    // preparation API
    //

    // find places for the provided ubatches in the cache, returns the slot infos
    // return empty vector on failure
    slot_info_vec_t prepare(const std::vector<llama_ubatch> & ubatches);

    bool update(llama_context * lctx, bool do_shift, const stream_copy_info & sc_info);

    // find a slot of kv cells that can hold the ubatch
    // if cont == true, then the slot must be continuous
    // return empty slot_info on failure
    slot_info find_slot(const llama_ubatch & ubatch, bool cont) const;

    // emplace the ubatch context into slot: [sinfo.idxs[0...ubatch.n_tokens - 1]]
    void apply_ubatch(const slot_info & sinfo, const llama_ubatch & ubatch);

    //
    // input API
    //

    ggml_tensor * build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;
    ggml_tensor * build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;

    std::vector<ggml_tensor *> get_k_rot() const;
    std::vector<ggml_tensor *> get_v_rot() const;

    void set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const;
    void set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const;

    void set_input_k_shift(ggml_tensor * dst) const;

    void set_input_kq_mask   (ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn) const;
    void set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const;

    // true if llama_kv_cell_ext holds information that has to survive a state save/restore
    bool has_cell_ext() const;

    // for every token of the ubatch, the ids of the n tokens that precede it in its sequence
    // example for M-RoPE image case: tokens A B X X X C, where X is a 3-token image at pos 2 spanning positions 2..4:
    //   tok: A B X X X C
    //   pos: 0 1 2 2 2 5
    //   prev, n=2: A -> [NULL, NULL], B -> [NULL, A], 3rd X -> [X, X], C -> [X, X]
    // note: used by n-gram input embeddings
    void get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const;

private:
    const llama_model & model;
    const llama_hparams & hparams;

    struct kv_layer {
        // layer index in the model
        // note: can be different from the layer index in the KV cache
        uint32_t il;

        ggml_tensor * k;
        ggml_tensor * v;

        std::vector<ggml_tensor *> k_stream;
        std::vector<ggml_tensor *> v_stream;

        ggml_tensor * k_rot = nullptr;
        ggml_tensor * v_rot = nullptr;
    };

    bool v_trans = true;  // the value tensor is transposed

    const uint32_t n_seq_max = 1;
    const uint32_t n_stream  = 1;

    // SWA
    const uint32_t n_swa = 0;

    // env: LLAMA_ATTN_ROT_DISABLE
    uint32_t n_rot_k = 0;
    uint32_t n_rot_v = 0;

    // if all layers participating in the cache have constant head size, the value is stored here
    // otherwise the value is -1
    int32_t n_embd_head_k_all = 0;
    int32_t n_embd_head_v_all = 0;

    // Kvex Module B: id of this cache in the host-KV stream manager (-1 if not registered)
    int32_t kvex_cache_id = -1;

    // Kvex Module B: materialized KV buffer of the native FA path. one buffer per
    // (cache, device), shared across the layers: the fill op of each layer
    // decompresses the whole context of the ubatch streams into it, the standard
    // flash attention reads it, and the fill of the next layer overwrites it
    struct kvex_mat_dev {
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf_k;
        ggml_backend_buffer_ptr buf_v;
        ggml_tensor * k_mat = nullptr; // [head_dim, n_head_kv, ctx, mat_streams], token-major
        ggml_tensor * v_mat = nullptr;
    };
    std::map<ggml_backend_dev_t, kvex_mat_dev> kvex_mat;

    // Kvex Module B: set when a mat buffer grow fails: the cache stays on the
    // streaming path for the rest of the run
    bool kvex_mat_grow_failed = false;

    // Kvex Module B: physical token count of the k/v tensors when the compressed
    // KV ring is active (0 = full host store)
    uint32_t kvex_ring_size = 0;

    // Kvex Module B: hard cap on the gather pool token capacity (env
    // KVEX_GATHER_MAX, 0 = no cap). the pool stops growing at the cap and the
    // excess tokens spill into the RAM arena (tier 1)
    uint32_t kvex_gather_max = 0;

    // Kvex Module B: dense raw pool of the gather-FA path. one per layer (the
    // layers of a cache span the devices), layout [head_dim, n_head_kv, pool_ctx,
    // n_stream] store type: the complete chunks land at their fixed offsets at
    // the append time, the fill writes only the partial tail, and the native
    // flash attention reads the pool directly. VRAM-only: allocated up front at
    // the full context, no RAM tier, no grow
    struct kvex_gather_layer {
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf_k;
        ggml_backend_buffer_ptr buf_v;
        ggml_tensor * k = nullptr; // [head_dim, n_head_kv, pool_ctx_k, n_stream], store layout
        ggml_tensor * v = nullptr;
        uint32_t il = 0;
        uint32_t pool_ctx_k = 0;
        uint32_t pool_ctx_v = 0;
        // grow metadata: the pool starts small and grows on demand (see
        // kvex_gather_grow) up to the full-ctx capacity, in chunk-size steps
        uint32_t cblk_k = 0;
        uint32_t cblk_v = 0;
        uint32_t full_pool_ctx_k = 0; // grow cap: ceil(kv_size / cblk) * cblk
        uint32_t full_pool_ctx_v = 0;
        // RAM arena (tier 1) tensors: host view of the manager pinned arena,
        // created lazily on the first spill and re-pointed when the arena grows
        // (moves). buf_arena_* wrap the manager pointer (cpu_buffer_from_ptr,
        // no ownership). null / 0 until the first spill
        ggml_backend_buffer_ptr buf_arena_k;
        ggml_backend_buffer_ptr buf_arena_v;
        ggml_tensor * k_arena = nullptr; // [head_dim, n_head_kv, ram_ctx_k, n_stream]
        ggml_tensor * v_arena = nullptr;
        uint32_t arena_ctx_k = 0; // capacity the tensors currently point to
        uint32_t arena_ctx_v = 0;
    };
    std::vector<kvex_gather_layer> kvex_gather;

    // pre-computed hadamard martrices
    std::unordered_map<int64_t, std::vector<float>> attn_rot_hadamard;

    // keep constants separate from mutable KV buffers
    llama_memory_bufs attn_rot_bufs;

    void init_rotation(const char * name_tag);

    // env: LLAMA_KV_CACHE_DEBUG
    int debug = 0;

    // this is the SWA type of the cache - not to be confused with the model SWA type
    const llama_swa_type swa_type = LLAMA_SWA_TYPE_NONE;

    // ggml contexts for the KV cache along with the allocated backend buffers:
    llama_memory_bufs ctxs_bufs;

    // the current index from where we start searching for a free slot in the ring buffer of KV cells (see find_slot())
    // note: this is not part of the KV state and it's only used to speed-up the find_slot() method
    std::vector<uint32_t> v_heads;

    // TODO: temporary until we refactor to be able to share the same cells between 2 kv caches [TAG_KV_CACHE_SHARE_CELLS]
    llama_kv_cache * other;

    std::shared_ptr<llama_kv_cells_vec> v_cells_impl;

    llama_kv_cells_vec & v_cells;

    // maps from a sequence id to a stream id
    std::vector<uint32_t> seq_to_stream;

    // pending stream copies that will be applied during the next update
    stream_copy_info sc_info;

    std::vector<kv_layer> layers;

    // model layer id -> KV cache layer id
    std::unordered_map<int32_t, int32_t> map_layer_ids;

    size_t total_size() const;

    size_t size_k_bytes() const;
    size_t size_v_bytes() const;

    ggml_tensor * build_rope_shift(
            const llama_cparams & cparams,
                   ggml_context * ctx,
                    ggml_tensor * cur,
                    ggml_tensor * shift,
                    ggml_tensor * rot,
                    ggml_tensor * factors,
                          float   freq_base,
                          float   freq_scale,
                       uint32_t   il) const;

    ggml_cgraph * build_graph_shift(
               llm_graph_result * res,
                  llama_context * lctx) const;

    struct cell_ranges_t {
        uint32_t strm;

        std::vector<std::pair<uint32_t, uint32_t>> data; // ranges, from inclusive, to exclusive
    };

    void state_write_meta(llama_io_write_i & io, const cell_ranges_t & cr, llama_seq_id seq_id = -1) const;
    void state_write_data(llama_io_write_i & io, const cell_ranges_t & cr) const;

    // sinfo_in, when set, replaces the find_slot call: the cells are given by the caller
    bool state_read_meta(llama_io_read_i & io, uint32_t strm, uint32_t cell_count,       slot_info & sinfo, llama_seq_id dest_seq_id = -1, const slot_info * sinfo_in = nullptr);
    bool state_read_data(llama_io_read_i & io, uint32_t strm, uint32_t cell_count, const slot_info & sinfo);

#ifdef KVEX_HOST_ATTN
    // Kvex ring: write the K/V rows of one layer from the store (export) into
    // the io instead of the k/v tensors (which hold only the ring window).
    // is_k: K or V. throws on failure (the write path reports errors by throwing)
    void kvex_write_store_rows(llama_io_write_i & io, const kv_layer & l, const cell_ranges_t & cr, bool is_k) const;
    // Kvex ring: read the K/V rows of one layer from the io into the store
    // (import) instead of the k/v tensors. range_from/range_to: n_ranges
    // ascending, non-overlapping cell ranges within [0, n_kv). is_k: K or V
    bool kvex_read_store_rows(llama_io_read_i & io, const kv_layer & l, uint32_t strm,
                              const int32_t * range_from, const int32_t * range_to, int32_t n_ranges, bool is_k);
#endif

    void state_clear(llama_seq_id seq_id, uint32_t strm, const slot_info & sinfo);
};

class llama_kv_cache_context : public llama_memory_context_i {
public:
    // some shorthands
    using slot_info_vec_t  = llama_kv_cache::slot_info_vec_t;
    using stream_copy_info = llama_kv_cache::stream_copy_info;

    // used for errors
    llama_kv_cache_context(llama_memory_status status);

    // used to create a full-cache context
    llama_kv_cache_context(
            llama_kv_cache * kv);

    // used to create an update context
    llama_kv_cache_context(
            llama_kv_cache * kv,
            llama_context * lctx,
            bool do_shift,
            stream_copy_info sc_info);

    // used to create a batch processing context from a batch
    llama_kv_cache_context(
            llama_kv_cache * kv,
            slot_info_vec_t sinfos,
            std::vector<llama_ubatch> ubatches);

    virtual ~llama_kv_cache_context();

    //
    // llama_memory_context_i
    //

    bool next()  override;
    bool apply() override;

    llama_memory_status  get_status() const override;
    const llama_ubatch & get_ubatch() const override;

    //
    // llama_kv_cache_context specific API
    //

    uint32_t get_n_kv() const;

    // Kvex Module B: stream range and valid KV count of the current ubatch
    // (get_n_kv is padded to a multiple of 256 for the graph dimensions)
    // the graph K/V view covers the streams s0..s0+ns-1
    struct kvex_ubatch_state {
        uint32_t s0 = 0;
        uint32_t ns = 0;
        std::vector<int> n_kv;
    };
    kvex_ubatch_state get_kvex_ubatch_state() const;

    // Kvex Module B: id of the cache in the host-KV stream manager (-1 if not registered)
    int32_t get_kvex_cache_id() const { return kv ? kv->get_kvex_cache_id() : -1; }

    // Kvex Module B: grow the materialized KV buffer of the cache (see llama_kv_cache::kvex_mat_grow)
    uint32_t kvex_mat_grow(ggml_backend_dev_t dev, uint32_t n_needed, ggml_backend_sched_t sched) const {
        return kv ? kv->kvex_mat_grow(dev, n_needed, sched) : 0;
    }

    // Kvex Module B: true once a mat buffer grow failed: the cache stays on the streaming path
    bool kvex_mat_path_disabled() const {
        return kv ? kv->kvex_mat_path_disabled() : true;
    }

    ggml_type type_k() const;
    ggml_type type_v() const;

    // get views of the current state of the cache
    ggml_tensor * get_k(ggml_context * ctx, int32_t il) const;
    ggml_tensor * get_v(ggml_context * ctx, int32_t il) const;

    // store k_cur and v_cur in the cache based on the provided head location
    // note: the heads in k_cur and v_cur should be laid out contiguously in memory
    //   - k_cur  [n_embd_head_k, n_head_k, n_tokens]
    //   - k_idxs [n_tokens]
    //   - v_cur  [n_embd_head_v, n_head_v, n_tokens]
    //   - v_idxs [n_tokens] or [n_tokens*n_embd_v_gqa] depending if V cache is transposed
    ggml_tensor * cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il) const;
    ggml_tensor * cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il) const;

    // create destination indices for each head of the current batch for where it would be written in the KV cache
    // the indices address the global KV cache (not per stream) - this is not relevant for the user of this API, but
    //   helps understand the implementation logic of cpy_k and cpy_v
    ggml_tensor * build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;
    ggml_tensor * build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const;

    std::vector<ggml_tensor *> get_k_rot() const;
    std::vector<ggml_tensor *> get_v_rot() const;

    void set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const;
    void set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const;

    void set_input_k_shift   (ggml_tensor * dst) const;
    void set_input_kq_mask   (ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn) const;
    void set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const;

    // see llama_kv_cache::get_prev_tokens()
    void get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const;

private:
    llama_memory_status status;

    llama_kv_cache * kv   = nullptr;
    llama_context *  lctx = nullptr;

    //
    // update context
    //

    bool do_shift = false;

    stream_copy_info sc_info;

    //
    // batch processing context
    //

    // the index of the cur ubatch to process
    size_t i_cur = 0;

    slot_info_vec_t sinfos;

    std::vector<llama_ubatch> ubatches;

    //
    // data needed for building the compute graph for the current ubatch:
    //

    // a heuristic, to avoid attending the full cache if it is not yet utilized
    // as the cache gets filled, the benefit from this heuristic disappears
    int32_t n_kv;
};
