# KVEX/UERM Step 4 - Persistent Engineering Work State

> Working-state record for the serial-execution streaming MoE engine.
> The approved design (`expert-stream/design/DUAL_ASYNC_STREAMING_DESIGN.md`)
> remains authoritative; this file records implementation state only.
>
> Tag legend: [VERIFIED] = read from source this session/earlier, location given.
> [DECISION] = finalized engineering choice. [ASSUMPTION] = needs test confirmation.
> [UNRESOLVED] = open.

## 1. Objective and status

Wire the UERM engine (UERM core + FLOW 1/2 + RAM substrate + expert index +
per-device VRAM banks) into the real decode path in SERIAL execution mode
(GPU group -> CPU group -> combine). Pass DESIGN 20.6/20.7 acceptance tests
(scenarios A-J serial). No concurrency (step 5). Server `--parallel 1`.
Preserve original expert selection, quantized weights, router coefficients,
reduction order. Do NOT commit without explicit user approval.

STATUS (block-by-block execution; blocks 4.1-4.7, one block per session):
- Steps 0-3 committed, HEAD `ccec6c466`, branch `feature/expert-stream`.
- Step 4 changes uncommitted, additive. Header `src/llama-moe-stream.h`
  COMPLETE. Implementation `src/llama-moe-stream.cpp`:
  BLOCKS 4.1-4.6 DONE (skeleton, bank_tp + build_banks + dtor teardown,
  build_flows + dispatch_uerm_events, build_scratch, run_layer COMPLETE
  pipeline: GPU group steps 1-7, CPU group steps 8-9, combine step 10; all
  compiled). The output is complete (all units). Graph/context wiring DONE
  (4.6): the engine is reachable (the fill op branch in build_moe_ffn + the
  context construction). BLOCK 4.7 CODE DONE: the 20.6 runtime verification
  harness + check script + runner (expert-stream/step4/, section 2) - all
  compiled/linked, the check script self-tested on synthetic data (PASS).
  THE GPU RUNS ARE PENDING: the workstation GPUs are occupied by the Qwen
  server running this session - the USER will free the GPUs, run
  run_20_6.ps1 (expert-stream/step4/RUNBOOK.md has the exact commands +
  the 20.6 acceptance criteria) and supply the results. NO 20.6 PASS is
  declared until the real results are in. NEXT: the user runs the tests ->
  results in -> block 4.8 (the 20.7 scenarios + the validation report).
- CMake integration DONE (`src/CMakeLists.txt`: llama-moe-stream.cpp in
  LLAMA_CORE_SOURCES). Graph/context wiring DONE (block 4.6, section 2).
- BUILD VERIFIED: `cmake --build build --target llama --config Release` and
  `--target llama-cli` clean (see section 12). llama-cli.exe runs.
- BLOCK 4.7: code DONE (incl. the prompt tokenize fix, the batch-logits fix,
  the harness sha256 stack-overflow fix, and the on-all
  files-move-before-build fix), GPU runs PENDING on the user (next: re-run
  -Only off -Force, then on-all).

## 2. Source files created or modified (step 4, uncommitted)

Model-load streaming + index (done, steps 0-3 boundary):
- `src/llama.cpp` (373-432): when `params.stream_moe_experts && !ml.streamed_tensors.empty()`:
  group streamed tensor names per trunk layer (`blk.<il>.`, MTP filtered by
  `il >= n_layer`), rank order (gate_up/gate 0, up 1, down 2), store name+type
  pairs in `model_ptr->moe_expert_layer_tensors[il]`; build
  `model_ptr->moe_expert_index` via `build(ml, n_layer, (int32_t)hparams.n_expert, layer_names)`
  (throw on failure); LAST, retain `ml.files` into `model_ptr->files` (build()
  reads `ml.files` for the bounds check, so the move must come after it - the
  fix 4 reorder).
- `src/llama-model.h`: `llama_files files` @888; `moe_expert_index` @894
  (unique_ptr<llama_moe_expert_index>); `moe_expert_layer_tensors` @895
  (vector<vector<pair<string,ggml_type>>>); `llama_device{is_meta, dev}` @672;
  `devices` @884; `no_alloc()` @929; `dev_layer(il)` @938.
- `src/llama-model-loader.cpp` (1360-1372): skip branch returns nullptr before
  `ggml_dup_tensor` for streamed tensors (suffix `_exps.weight`; scales
  `*_exps_s.weight` NOT streamed, stay in model); metadata stays in loader
  weights_map.

Flags (done): `src/llama-cparams.h` @60-67: moe_cache_size, moe_fill_op,
moe_predict, moe_stream, moe_window, moe_ram_cap, moe_vram_cap, moe_cooldown.
`--moe-vram-mib`, `--moe-stream`, `--moe-window`, `--moe-ram-cap`,
`--moe-cooldown` chains in main/args (steps 0-3 work).

Unified fill dispatch (done): `src/llama-moe-cache.{h,cpp}`:
- `src/llama-moe-cache.h` @57-62: `namespace llama_moe_fill { int32_t register_fill(
  std::function<void(ggml_tensor * dst, void * stream)>); void unregister_fill(int32_t);
  void install(); }` (idempotent; registers the dispatcher with ggml).
- `src/llama-moe-cache.cpp` @20-42: `moe_fill_registry` (mutex, map handle->fn,
  next_handle), `moe_fill_handler` reads `dst->op_params[0]` = handle, dispatches.
- S2 registration pattern @718-731: ctor does `fill_handle =
  llama_moe_fill::register_fill([this](ggml_tensor * dst, void * stream) { ...
  il = (int32_t)dst->op_params[1]; this->fill(dst, dst->src[0], il); });
  llama_moe_fill::install();` dtor: `llama_moe_fill::unregister_fill(fill_handle);`

Engine header (done): `src/llama-moe-stream.h`.
Members (all present, see file): device_bank{buf, base, n_slots, stride,
gate_up, gate, up, down}, layer_geom{n_embd, n_ff, n_expert, n_expert_used, dev,
gate_up_type, up_type, down_type, gate_up_bytes, up_bytes, down_bytes, fused,
gate_up_s, down_s}, build_index_and_layers/build_banks/build_flows/
dispatch_uerm_events, device_info{backend, buft}, model, cparams (added 4.2),
gpu_devices, backend_cpu, index, ram, uerm, flow1, flow2, banks map,
layer_geoms vector (RENAMED from layer_geom in 4.2 - the member name hid the
nested type name for MSVC, see section 4), device_scratch{ctx, buf, size}
vector, cpu_ctx, cur_host, weights_host, sel_host, unit_host, cpu_scratch,
zero_buf, gu_scale, down_scale, T_max, uerm_vram_budget (added 4.2),
bank_state, load_failed_mu + load_failed set, fill_handle, ev_seen,
token_pos, ctx.
NOTE: header includes `ggml-cpp.h` for `ggml_backend_buffer_ptr`.

Engine implementation: `src/llama-moe-stream.cpp` (BLOCKS 4.1-4.4 DONE):
ctor (index check, CUDA/Win check, device scan -> gpu_devices/backend_cpu,
build_index_and_layers, build_banks, build_scratch [4.4], build_flows,
fill_handle register + install, log); defensive dtor (unregister_fill,
flow2->stop, bank_tp shutdown [4.2: stream sync drains host fns, before
flow1 dtor], flow1.reset, uerm.reset, ram->shutdown, scratch ctx free +
clear [4.4], banks.clear [buffer release], ggml_free ctx);
build_index_and_layers (per-layer geom: n_embd/n_ff/n_expert/k uniform check/
dev owner match/fused-vs-split types from moe_expert_layer_tensors);
build_banks [4.2 REAL]: stride = index->alloc_bytes uniform over ALL MoE keys
+ 256-divisible (throw), per-layer slab bytes from ggml_row_size with
gate_up_bytes + [up_bytes] + down_bytes == stride check (throw), per-device
budget (moe_vram_cap per device else free VRAM), n_slots = budget/stride,
buffer = (n_slots+1)*stride via ggml_backend_alloc_buffer + buffer_clear(0)
[zero slot row 0], base 256-aligned (throw), expert views in the persistent
no_alloc ctx (ggml_new_tensor_3d + MANUAL nb[2]=stride/data/buffer): fused
gate_up [n_embd,2n_ff] @0 + down [n_ff,n_embd] @gate_up_bytes; split gate
[n_embd,n_ff] @0 + up @gate_up_bytes + down @gate_up_bytes+up_bytes;
uerm_vram_budget[dev] = n_slots*stride; bank_tp::init (copy streams + free
lists rows 1..n_slots) -> bank_state. bank_tp [4.2, file-local namespace,
#if CUDA&&Win]: dynamic nvcuda.dll (8 ptrs: setdevice, streamcreate,
streamdestroy, streamsync, memcpyasync, hostfunc, mallochost, freehost),
per_dev heap-allocated {stream, base, stride, n_slots, free_rows, mutex},
transport callbacks for llama_moe_flow1::transport (slot_alloc pop /
slot_free host-fn with on_free FIRST then push-back / h2d / d2h / on_complete
/ map_h2d no-op), pinned ram_alloc/ram_free (llama_moe_ram::alloc_fn),
init/shutdown. build_flows [4.3 REAL]: RAM substrate (config
cap_bytes=moe_ram_cap, floor_bytes=max_expert_bytes; init, throw on failure;
set_alloc_fn = bank_tp pinned hooks, #if CUDA), UERM (ctor n_layer/n_expert/
k/n_gpu_devices/moe_window/moe_cooldown; set_layer_device + set_expert_size
for MoE keys; set_vram_budget from uerm_vram_budget; set_ram_budget
moe_ram_cap or INT64_MAX/4), FLOW 1 (transport rebuilt with the bank_tp
static fns + user=bank_state, #if CUDA; n_key = n_layer*n_expert;
set_on_error -> LLAMA_LOG_ERROR), FLOW 2 (expert_source = file-static
flow2_idx_desc adapter over index->get; range_reader = default_read +
const_cast llama_files* (the worker is the only inference-time file
accessor, the FILE* has no mutex); set_on_error -> load_failed insert +
LLAMA_LOG_ERROR; set_checksum_sink -> flow1->set_checksum (null-guarded);
start()). dispatch_uerm_events [4.3 REAL]: null-guarded, loop
uerm->events_since(ev_seen) until empty (the on_promote allocation failure
appends ROLLBACK), PROMOTE -> flow1->on_promote, DEMOTE -> flow1->on_demote,
TAIL_RELEASE -> flow2->on_tail_release, LOAD/ROLLBACK no action, advance
ev_seen. build_scratch [4.4+4.5 REAL]: per banked device, fixed 256-aligned
offsets (ids I32 [k,T_max] / gu F32 [2n_ff,k,T_max] fused or gate+up [n_ff,k,T_max]
split / hidden / experts / weighted / adds (k-1) x [n_embd,T_max]), one
ggml_backend_alloc_buffer + a no_alloc subgraph ctx (mem_size 8k+64 tensors
+ 64KB for the cgraph); [4.5] the CPU group: cpu_ctx no_alloc (32 tensors +
16KB), cpu_scratch (3n_ff+n_embd floats: mm1/mm_g+mm_u | hidden | mm2),
cpu_rows (k x n_embd, the per-token H2D staging). run_layer [4.5 REAL,
COMPLETE pipeline, steps 1-10]:
(1) T==0 return, T>T_max throw; (2) warmup (sel->ne[0] != k): zero-fill
moe_out + sync, return, NO UERM activity, token_pos unchanged;
(3) D2H full sel + sync; (4) per token: observe_routing(il, token_pos+t, 0,
sel), key = il*n_expert+expert, push take_load_requests() to flow2,
dispatch_uerm_events; THEN token_pos += T; (5) per MISSING unit: wait loop
(load_failed -> throw, residency re-read, dispatch_uerm_events,
take_loaded_notifications drain, push load requests, wait_release_for
(release_seq, 100ms)) until RAM or VRAM, then release_execution ONCE per
unit; (6) ids I32 [k,T] on host: residency re-read (source of truth), VRAM
-> acquire_computation (unique keys) + id = (slot_ptr - bank.base)/stride,
else 0 AND the unit goes to cpu_units {t, r, key} [4.5];
(7) graph A on the persistent scratch (ggml_reset +
ggml_new_graph_custom(256, false)): ids leaf (set_async FIRST, ordered
before the graph on the stream), fused: gate_up = mul_mat_id(bank.gate_up,
cur, ids) [2n_ff,k,T] + gate/up view_3d (offset 0 / n_ff*nb[0]); split:
separate gate/up mul_mat_id; hidden = swiglu_split, experts =
mul_mat_id(bank.down, hidden, ids) [n_embd,k,T], weighted = mul(experts,
weights); graph_compute_async(be, gfA) + compute-ref release host fn
enqueued on comp_stream AFTER graph A (the bank rows are read only by graph
A; file-static comp_rel_ctx/host_comp_rel + bank_tp::launch_host_fn, inline
on launch failure); (8) [4.5] if cpu_units non-empty: D2H weights [1,k,T]
-> weights_host (layout weights_host[t*k+r]) + cur [n_embd,1,T] ->
cur_host (column t at t*n_embd), tensor_get_async + sync; (9) [4.5] per CPU
unit (in t,r order): slab = ram->ptr_of(key) (the bank pack layout),
acquire_computation BEFORE the RAM read, ggml_reset(cpu_ctx) +
ggml_new_graph_custom(16, false), weight tensors no_alloc buffer=nullptr
data=slab offsets (fused: w_gu [n_embd,2n_ff] @0, w_d [n_ff,n_embd]
@gate_up_bytes; split: w_g @0, w_u @gate_up_bytes, w_d
@gate_up_bytes+up_bytes), cur_t F32 [n_embd] @ cur_host column, fused:
mm1=mul_mat(w_gu,cur_t) @cpu_scratch 0 + gate/up view_1d + hidden=
swiglu_split @2n_ff; split: mm_g/mm_u @0/n_ff + hidden @2n_ff;
mm2=mul_mat(w_d,hidden) [n_embd] @3n_ff; ggml_backend_graph_compute
(backend_cpu, cgf) (SYNC, legacy ggml_graph_plan path, data read direct);
staging row = w * mm2 into cpu_rows (per-token region, row_idx); H2D via
tensor_set_async(be, weighted, staging, r*nb[1]+t*nb[2], n_embd*4)
(ordered after graph A on the compute stream); release_computation AFTER
the set_async; the stream sync at the next token keeps the staging valid;
(10) [4.5] graph B (combine, same scratch ctx, ggml_new_graph_custom(128)):
rank-order view_2d(weighted, n_embd, T, nb[2], r*nb[1]) + left-fold
ggml_add (dst in the adds offsets) + ggml_cpy(acc, moe_out);
graph_compute_async(be, gfB) + ggml_backend_synchronize (drains the last
token H2Ds + the release host fn). The output is COMPLETE (all units).
handles_layer (false while banks empty), backend. Full pipeline design in
sections 3-8.

Graph/context wiring [4.6 DONE] (the only path that reaches the engine):
- `src/llama-graph.h`: fwd decl + `const llama_moe_stream * moe_stream;` in
  llm_graph_params (after moe_cache) and llm_graph_context (after moe_cache).
- `src/llama-graph.cpp`: include + ctor init; `build_moe_ffn` engine branch
  (after the weight_before_ffn block, before the experts path), entered only
  when `moe_stream != nullptr && moe_stream->handles_layer(il)`: throws on
  the unsupported combos (any *_exps_b / *_exps_s bias or scale,
  post_exp_norm, type_op != LLM_FFN_SILU [the enum is LLM_FFN_*, NOT
  LLAMA_FFN_OP_*], weight_before_ffn, non-empty loras, amax archs
  MISTRAL4/MELLUM/FLINT/LAGUNA); contiguity/type checks (selected_experts
  I32 [k, n_tokens, 1], weights F32 [1, k, n_tokens, 1], cur F32
  [n_embd, 1, n_tokens], ggml_is_contiguous); moe_out =
  ggml_new_tensor_2d(ctx0, F32, n_embd, n_tokens) with the MANUAL fill op
  (op = GGML_OP_MOE_FILL, op_params[0] = handle, op_params[1] = il,
  src[0..2] = {selected_experts, weights, cur} - op_params is a plain
  int32_t[16] array in this ggml, NOT a union); cb +
  ggml_build_forward_expand + ggml_backend_sched_set_tensor_backend (the
  fill op must run on the device backend; the CPU path would abort) +
  return moe_out.
- `src/llama-context.h/.cpp`: unique_ptr member (fwd decl, near moe_cache) +
  `#include "llama-moe-stream.h"`; the pipeline-parallel guard gains
  `!cparams.moe_stream`; the engine is constructed after the moe_cache site
  (throw when --moe-stream but no expert index); graph_params passes
  moe_stream.get(). The flag-off path is unchanged (nullptr -> the branch
  is never entered). The dispatch is consistent: moe_fill_handler
  (llama-moe-cache.cpp:30-42) reads op_params[0] as the handle, the engine
  handler (llama-moe-stream.cpp:320-322) reads src[0..2] + op_params[1].

20.6 runtime verification [4.7 CODE DONE, GPU runs pending on the user]:
- `expert-stream/step4/harness/CMakeLists.txt` + `step4_dump.cpp`: the
  capture harness (the step2 pattern, standalone CMake, LC_BUILD_DIR = the
  ENGINE build `D:/AI/llama.cpp/build`, DLLs copied next to the binary).
  Loads the model (the same single shard 00001-of-00003 as step2), warmup
  prefill+1decode + llama_memory_clear (identical in both runs; with
  --moe-stream the warmup runs the engine zero-fill pass, no UERM activity),
  measured prefill + greedy-argmax decodes (argmax over the last dumped
  row), dumps logits.bin F32 [n_rows, n_vocab], token_ids.bin [n_rows, 2]
  int32 (row r = the forward consuming token r, the logits of row r predict
  token r+1), manifest.json (moe flags + argv + sizes + SHA256, self-tested
  SHA256). The SAME binary runs the baseline (flag off, the S2 SLRU cache
  --moe-cache-mib 20480 --moe-fill-op, the 20.12 regression at the same
  time) and the streaming runs (--moe-stream, --moe-vram-mib auto/1536).
  BUILT: compiles + links clean (step4_dump.exe).
- `expert-stream/step4/check_20_6.py`: stdlib-only (no numpy) comparator.
  Config identity from the two manifests (model, n_vocab, n_rows, prompt,
  n_gen, warmup), teacher-forced input-chain identity, per-row byte
  bit-identity (streamed, no full-file load), the LONGEST BIT-IDENTICAL
  SUFFIX (the all-resident acceptance), max-abs + cosine only on the
  non-identical rows (option --row-stride), token-chain agreement + first
  divergence, --expect-bit-suffix / --max-abs / --min-cosine /
  --allow-token-divergence / --out checks.json, exit 0/1. SELF-TESTED on
  synthetic run dirs (D:/Temp/opencode/step4_check_selftest.py, PASS:
  bit counts, suffix, max-abs row, token divergence, exit codes).
- `expert-stream/step4/run_20_6.ps1`: the driver (the run_capture.ps1
  pattern, idempotent, NOT auto-run): nvidia-smi free-VRAM (>= 27 GB) +
  free-RAM (>= 35 GB) checks, the 3 runs (off / on-all vram auto / on-mixed
  vram 1536 MiB per device) with the step0 common args (-m shard 00001,
  -ngl 99 -ncmoe 48 -lzm on -ctk/-ctv q8_0 -c 8192 -b/-ub 512 --temp 0
  --repeat-penalty 1.0 -s 42, prompt p1_tech, -n-gen 256), then
  check_20_6.py on both pairs (all: --expect-bit-suffix 256 + token
  identity; mixed: --max-abs 0.5 --min-cosine 0.999
  --allow-token-divergence), summary.txt + DONE/FAILED. PowerShell parse
  check PASS (the strict .NET parser also rejects the step2 script's
  `$Run:` form; this one uses `${Run}:`).
- `expert-stream/step4/RUNBOOK.md`: the exact commands (one-shot + manual),
  the execution conditions (GPUs FREE - stop the Qwen inference server;
  RAM/VRAM budgets; model/prompt paths), the section 20.6 acceptance
  criteria (all-resident: bit-identical suffix >= n_gen + token chain
  identical, the prefix rows reported without threshold; mixed: the
  tolerance policy max-abs 0.5 / cosine 0.999, token agreement reported;
  router invariance via the logits/token proxy - the sel tensors are not
  exposed by the public API; reduction order asserted from the graph
  structure), and the failure-interpretation guide (a hang = a UERM/flow
  event bug in the step-5 wait loop, not numerical).

## 3. Architectural decisions (finalized)

[DECISION] Step 4 = serial execution (D11): per-layer partition from
`observe_routing`, then GPU units, then CPU units, then combine. No concurrency.

[DECISION] All-resident (GPU-only) path MUST be bit-identical to the standard
graph: grouped `mul_mat_id` over the dense per-device bank with ids = bank rows;
non-VRAM units get id 0 (zero slot) -> kernel computes exactly 0; all-resident
has no zero-slot ids -> bit-identity preserved.

[DECISION] Bank layout: ONE dense buffer per device, `n_slots + 1` rows of
`stride` bytes. `stride` = slot_size = `index->alloc_bytes(key)`, asserted
UNIFORM for ALL keys and divisible by 256. Row 0 = zero slot (buffer cleared at
init, never in the free list; mmvq.cu:943 loads ids into `uint32_t`, no -1
support).

[DECISION] Bank memory: `ggml_backend_alloc_buffer(backend_dev, (n_slots+1)*stride)`
(proper ggml buffer; base = `ggml_backend_buffer_get_base`). Views via
`ggml_new_tensor_3d` in the persistent no_alloc ctx, then MANUALLY:
`t->nb[2] = stride; t->data = base + offset; t->buffer = buf.get();`
(bypass `ggml_backend_tensor_alloc` to avoid the quantized padding-memset at
ggml-cuda.cu:808-818 clobbering adjacent slots).
[VERIFIED] `ggml_new_tensor_3d` takes only ne0/ne1/ne2 (ggml.h:861-866);
nb[0]=type_size, nb[1]=nb[0]*(ne[0]/blck) are set automatically
(ggml.c:1863-1871) - correct for the per-expert slab layout.

[DECISION] Bit-identity justification: mmvq indexes weights by
`channel_x*nb[2]` (mmvq.cu:943-947); per-expert slab layout (nb[0], nb[1], ne[0],
ne[1]) identical to the model tensor; only nb[2]/ne[2] differ -> grid
parallelization only. `mul_mat_id` result [rows=as->ne[1], ids->ne[0], b->ne[2]]
F32 (ggml.c:3459-3483) matches standard fused gate_up [2n_ff,k,T].

[DECISION] Swiglu: `ggml_swiglu_split(ctx, gate, up)` (ggml.c:3096 ->
ggml_glu_impl 2941-2966) with b != null returns SAME shape as inputs (a->ne),
element-wise silu(a)*b; requires contiguous_1 + same shape + same type. Gate/up
views of gate_up [2n_ff,k,T] are each [n_ff,k,T] -> hidden [n_ff,k,T].

[DECISION] COMPUTE-REF lifecycle: GPU units acquire `acquire_computation(key)`
(unique keys) at partition finalization; release via a host fn enqueued on
comp_stream (== backend compute stream, passed into run_layer) AFTER graph A
through bank_tp dynamic `cudaLaunchHostFunc` (inline run on launch failure).
CPU units: acquire before the RAM read, release after the unit's H2D is
enqueued. MISSING units: execution ref from `observe_routing` (uerm.cpp:113)
released ONCE PER UNIT at first executable state (residency RAM or VRAM).

[DECISION] Execution-time re-check (source of truth): for EVERY unit re-read
`uerm->residency(key)` at id-computation time. VRAM -> GPU row (windows contain
only the owner's experts, uerm.cpp:522-538, so VRAM implies VRAM-on-owner);
RAM (or TRANSFERRING - RAM source valid under the transfer ref) -> CPU group;
else WAIT. Wait loop: check `load_failed` set -> throw `std::runtime_error`;
residency re-poll; `dispatch_uerm_events()`; `take_loaded_notifications()` drain;
push `take_load_requests()` to flow2; `wait_release_for(release_seq, 100ms)`.
No deadlock: FLOW 2 worker event-driven with bounded rounds; compute-ref
releases fire from the GPU stream independently.
Safety notes: a VRAM unit stays VRAM within one run_layer (demote requires
compute refs zero via drain, drain only from observe_routing; the release host
fn of the PREVIOUS run_layer completed because the current call's first
backend_synchronize drains the stream). A RAM-partition unit that becomes VRAM
by id computation is computed from the bank row WITHOUT a compute ref - safe:
no drain can run between observe_routing and id computation.

[DECISION] CPU-group H2D uses `ggml_backend_tensor_set_async(backend_dev,
weighted_row_view, ...)` - enqueued on the backend compute stream, ordered
after graph A's zero-writes into the CPU rows. Graph A writes ALL k weighted
rows (zero-slot rows = 0); CPU group overwrites its rows; graph B sums all rows.

[DECISION] CPU group uses the CPU BACKEND (`ggml_backend_graph_compute` on
`backend_cpu` - the CPU backend found in `backends` by device type
GGML_BACKEND_DEVICE_TYPE_CPU, stored in the `backend_cpu` member). The legacy
`ggml_graph_compute` is NOT in the public ggml.h API (comments only @69/76).
Per unit: reset cpu_ctx; w_gu/w_d tensors (no_alloc, `data` = RAM slab offsets,
`buffer` = nullptr - CPU compute reads `data`); cur_t = F32 [n_embd,1] view of
`cur_host` column t; fused: mm1=mul_mat(w_gu,cur_t) [2n_ff,1],
gate=view_1d(mm1,n_ff,0), up=view_1d(mm1,n_ff,n_ff*4), hidden=swiglu_split,
mm2=mul_mat(w_d,hidden) [n_embd,1]; split: separate gate/up matmuls. CPU
backend computes (all intermediates manual no_alloc data in `cpu_scratch`).
Read mm2 DIRECTLY from the `cpu_scratch` vector (no tensor_get needed - data is
already host memory). `unit_host[i] = weights_host[r+t*k] * mm2[i]`, H2D into
the weighted view [n_embd,1] at `r*nb[1] + t*nb[2]`.

[DECISION] D2H `sel` ALWAYS (tensor_get_async + `ggml_backend_synchronize`;
read-only, no bit-identity impact). D2H `weights` [1,k,T] + `cur` [n_embd,1,T]
ONLY if CPU units exist (group finalized after id computation).

[DECISION] Bank transport (`bank_tp`, file-local namespace in the cpp,
`#if defined(GGML_USE_CUDA) && defined(_WIN32)`): dynamic nvcuda.dll (pattern
from flow1.cpp:361-523) with 8 pointers (setdevice, streamcreate, streamdestroy,
streamsync, memcpyasync, hostfunc, mallochost, freehost); per-dev {copy stream,
base, stride, n_slots, free_rows vector rows 1..n_slots, mutex};
`slot_alloc` = pop free list, return `base + row*stride` (bytes arg ignored,
rows uniform); `slot_free` = row from `(ptr-base)/stride`, heap
`bank_free_ctx{on_free, st, dev, row}`, host fn FIRST calls `on_free.fn`
(FLOW 1 slot_freed -> EMPTY) THEN pushes row back under the per-dev mutex
(inline on launch failure); h2d/d2h = setdevice + `cudaMemcpyAsync` dir
1/2 on the copy stream; `on_complete` = setdevice + `cudaLaunchHostFunc`;
`map_h2d` = no-op (ids computed on host - FLOW 1 on_promote still calls it,
flow1.cpp:77); RAM `alloc_fn` = pinned `cudaMallocHost`/`cudaFreeHost` via the
same dynamic api (user ptr = bank_tp state). Ctor throws on non-CUDA/Windows
(step 4 is CUDA-only).

[DECISION] UERM budgets: VRAM `set_vram_budget(dev, n_slots * alloc_bytes)`
(recompute_windows packs by used + ex.bytes <= budget with ex.bytes =
alloc_bytes -> window = exactly n_slots experts); bank budget = `moe_vram_cap`
or free VRAM via `ggml_backend_dev_memory`; n_slots = bank_budget / stride.
RAM: dynamic (`moe_ram_cap==0`) -> `set_ram_budget(INT64_MAX/4)`; explicit cap
-> budget = cap. RAM config: `cap_bytes = moe_ram_cap>0 ? moe_ram_cap : 0`,
`safe_reserve = 0`, `floor_bytes = index->max_expert_bytes()`.

[DECISION] UERM setup: ctor `(n_layer, n_expert, n_expert_used, n_gpu_devices,
moe_window, moe_cooldown)`; ctor initializes `ranking_` with all
n_layer*n_expert keys in index order and `layer_device_` to -1 (uerm.cpp:8-32).
k uniform across MoE layers required (assert, `hparams.n_expert_used(il)`);
`set_layer_device(il, dev)` for MoE layers (owner = `model.dev_layer(il)`
matched by device handle to a gpu_device; MoE layer without a GPU -> throw;
non-MoE layers stay -1); `set_expert_size(key, index->alloc_bytes(key))` for
MoE-layer keys only (non-MoE keys stay 0, never routed). FLOW 1
`n_key = n_layer*n_expert`; key = layer*n_expert + expert.

[DECISION] GPU-group scratch: persistent per-device buffer, fixed size at
construction for T_max = max(cparams.n_ubatch, 1); scratch ctx no_alloc,
`ggml_reset` + `ggml_new_graph_custom(ctx, 1024, false)` per call. Scratch
tensors via `ggml_new_tensor_Nd` in the scratch ctx, `data`/`buffer` set at
fixed 256-aligned offsets computed once (F32 contiguous -> nb automatic).
T > T_max -> throw. Main-graph tensors (cur, weights, sel) used directly as
subgraph srcs.
Scratch tensors (fused): ids I32 [k,T_max]; gate_up F32 [2n_ff,k,T_max];
hidden F32 [n_ff,k,T_max]; experts F32 [n_embd,k,T_max]; weighted
F32 [n_embd,k,T_max] (gate/up are views of gate_up, no alloc). Split: gate
[n_ff,k,T_max] + up [n_ff,k,T_max] instead of gate_up.
Sizing estimate (T_max=512, n_embd=4096, n_ff~1536, k=10): ~400 MB per device.

[DECISION] run_layer (final, 10 steps):
1. T==0 -> return.
2. k' = selected_experts->ne[0]; k' != k (warmup pass runs with
   k = n_expert = 512) -> zero-fill `moe_out` via `tensor_set_async` with
   persistent `zero_buf` (n_embd*T_max, zeroed once), return, NO UERM
   activity, token_pos unchanged.
3. D2H full sel + sync (backend stream sync).
4. Per token t: `partition = uerm->observe_routing(il, token_pos + t, 0,
   sel_host + t*k)` (stored per token); push `take_load_requests()` to flow2;
   `dispatch_uerm_events()`; then `token_pos += T` (AFTER the partition of all
   tokens - see step order note below).
5. Per unit wait/re-check per lifecycle + per-unit `release_execution` for
   was-MISSING (exactly once, at first executable state).
6. Acquire compute refs for GPU keys (unique); ids I32 [k,T]: VRAM ->
   `(char*)flow1->slot_ptr(flow1->slot_of(key)) - (char*)bank.base) / stride`;
   else 0.
7. Graph A on scratch: ids (`tensor_set_async` FIRST),
   `gate_up = mul_mat_id(bank_gu, cur, ids)` (cur [n_embd,1,T] broadcasts,
   ids->ne[0] % b->ne[1] == 0), gate/up views (view_3d offsets 0 and
   n_ff*nb[0]), `hidden = swiglu_split(gate, up)`,
   `experts = mul_mat_id(bank_d, hidden, ids)` [n_embd,k,T],
   `weighted = mul(experts, weights)`; nested
   `ggml_backend_graph_compute(backend_dev, graphA)` (async enqueue + stream
   sync); enqueue comp_stream host fn releasing the compute refs.
8. D2H weights + cur (only if CPU units exist).
9. CPU group per unit per section 3.
10. Graph B: rank-order views `ggml_view_2d(weighted, n_embd, T, weighted->nb[2],
    i*weighted->nb[1])` + left-fold add chain + `ggml_cpy(ctx, acc, moe_out)`
    (`ggml_cpy(ctx,a,b)` copies a INTO b, ggml.c:3649-3668); compute on the
    device backend (ggml_backend_graph_compute).
All-resident path = steps 3,4,6,7,10 only -> bit-identical to standard.

[DECISION] Exact standard ops to reproduce (build_moe_ffn, 26-arg overload at
llama-graph.cpp:2166, re-verified line-by-line this session):
- selected_experts @2287-2292 (argsort_top_k [k,T] I32, or selected_experts_in).
- weights @2303: get_rows [1,k,T]; SOFTMAX_WEIGHT @2307-2312 (reshape_2d,
  soft_max, reshape_3d); norm_w @2314-2333 (reshape_2d, sum_rows,
  clamp 6.103515625e-5 [DEEPSEEK41: scale_bias 1e-20], div, reshape_3d);
  w_scale @2334-2337; build_forward_expand @2340.
- cur reshape [n_embd,1,T] @2345.
- weight_before_ffn block @2347-2352 (LLAMA4 only) - UNSUPPORTED by engine.
- INSERTION POINT: after @2352, before `ggml_tensor * up = nullptr;` @2354.
- fused: `gate_up = build_lora_mm_id(gate_up_exps, cur, selected_experts,
  up_exps_s, slots)` @2359 [2n_ff,k,T]; gate/up views @2372-2374
  (view_3d, offsets 0 and n_ff*gate_up->nb[0]); swiglu switch @2409-2490
  (SILU + has_gate -> ggml_swiglu_split(gate, up)); down @2504; weighted
  @2529-2532 (mul(experts, weights)); combine @2534-2567 (views over WEIGHTED
  @2546, left-fold add @2552-2558, cont if k==1 @2560-2563).
- Unsupported combos in the engine branch -> THROW at graph build (no
  fallback: weights streamed): `*_exps_b` biases, `post_exp_norm`, amax archs
  {MISTRAL4, MELLUM, FLINT, LAGUNA}, non-SILU type_op, weight_before_ffn
  (LLAMA4), non-empty loras, ANY non-null up_exps_s/gate_exps_s/down_exps_s
  (per-expert scales unsupported; target model IQ4_XS has none; geometry scale
  fields stay nullptr). Plus contiguity/type checks: selected_experts
  contiguous I32 [k,T], weights contiguous F32 [1,k,T], cur contiguous F32
  [n_embd,1,T] (checked at build time on the tensor structure).
  (exp_probs_b and w_scale are SUPPORTED - they act on weights/selection in
  the main graph before the insertion point.)

[DECISION] Split path supported end-to-end: bank pack [gate (gate_up_bytes) |
up (up_bytes) | down (down_bytes)]; in split mode `gate_up_type`/
`gate_up_bytes` are reinterpreted as the gate's type/size; graph A does
separate gate/up mul_mat_id; CPU group does two matmuls.

[DECISION] UERM partition semantics (uerm.cpp:98-117, VERIFIED): GPU =
`phys::VRAM` (vram_dev == layer_device, owner guaranteed); CPU = `phys::RAM`;
else MISSING (execution ref +1, P0 load via request_load_locked).
`request_load_locked` no-ops for RAM/VRAM/RAM_READING/RAM_PARTIAL, coalesces;
FLOW 2 `process` drops stale requests -> P0 for a TRANSFERRING key
harmlessly dropped. `notify_loaded` (uerm.cpp:126-153): RAM + population +
tail release + pending promotion + loaded notification only when execution ref
held + notify_release. PROMOTE/DEMOTE emitted only from drain inside
observe_routing (main thread only); `release_tail` (622-630) sets SSD +
cooldown_token + TAIL_RELEASE event. No mid-run_layer demote race (drain only
from observe_routing; FLOW 1/2 callbacks never emit PROMOTE/DEMOTE;
compute/transfer refs protect tail release, drain check uerm.cpp:580).
`reconcile` (540-570): demote = VRAM not in window; promote = window member
not VRAM (RAM -> pending_promotions if cooldown_allows; SSD -> P0 load).
`drain` (572-599): demotions first (protected by compute/transfer refs,
retried, never forced), promotions (deferred when vram_used + bytes > budget).

[DECISION] Persistent load-failure propagation (20.7): engine
`mutex + set<uint32_t> load_failed`; flow2 `set_on_error` inserts key +
LLAMA_LOG_ERROR; wait loop throws `std::runtime_error` when a waited key is in
the set (explicit abort, unwinds through the nested compute).

[DECISION] Event dispatch: `std::vector<event> events_since(size_t idx) const`
on llama_uerm (locked copy of events_[idx..], uerm.h:168);
`dispatch_uerm_events` loops `events_since(ev_seen)` until empty (on_promote
alloc-failure can emit ROLLBACK); PROMOTE -> `flow1->on_promote(key, dev)`,
DEMOTE -> `flow1->on_demote(key, dev)`, TAIL_RELEASE -> `flow2->on_tail_release(key)`
(LOAD/ROLLBACK: no physical action); watermark `ev_seen`, main-thread-only,
non-blocking.

[DECISION] CUDA-graph behavior: `ggml_cuda_moe_fill` runs the handler on
`ctx.stream()` (moe-fill-thin.cu:7-17, VERIFIED: set_device +
handler(dst, (void*)ctx.stream())); MOE_FILL in the main split disables
main-split capture (ggml-cuda.cu:2905-2912, VERIFIED: use_cuda_graph = false)
-> handler never runs inside a capture -> synchronizes/host-fns legal.
Subgraphs computed via plain `ggml_backend_graph_compute` (never captured;
fresh per-call tensors -> graph key never matches a captured graph).
Acceptable for step 4; revisit in step 5.

[DECISION] Graph insertion (engine branch in build_moe_ffn, after @2352):
unsupported-combo throws (see above); then
`moe_out = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_tokens)`; set
`moe_out->op = GGML_OP_MOE_FILL` manually (S2's `ggml_moe_fill` ggml.c:5744
hardcodes I32 [1,n_expert] dst - wrong shape for the engine);
`moe_out->op_params[0] = moe_stream->handle()`; `moe_out->op_params[1] = il`;
`moe_out->src[0..2] = {selected_experts, weights, cur}` (router stays in the
main graph); `cb(moe_out, "ffn_moe_out", il)`;
`ggml_build_forward_expand(gf, moe_out)`;
`ggml_backend_sched_set_tensor_backend(sched, moe_out, moe_stream->backend(il))`
(REQUIRED: the op must live on the device backend; ggml-cpu.cpp:445 has a
MOE_FILL case that would abort on CPU); return moe_out.
CUDA dispatch: MOE_FILL -> ggml-cuda.cu:2671-2673 -> `ggml_cuda_moe_fill`
(handler); `ggml_cuda_op_supported` returns true unconditionally (6232-6233).

[DECISION] Unified MOE_FILL dispatch: `llama_moe_fill` namespace (above).
S2 and engine coexist via per-instance handles. Engine fill fn:
`[this](ggml_tensor * dst, void * stream) { this->run_layer(dst, dst->src[0],
dst->src[1], dst->src[2], (int32_t)dst->op_params[1], stream); }`

[DECISION] Context wiring: construct engine AFTER the moe_cache site
(llama-context.cpp:611-613) when `cparams.moe_stream && model.moe_expert_index`;
throw if `--moe-stream` but no index; add `!cparams.moe_stream` to the
pipeline-parallel guard (@577-583, currently ends
`cparams.moe_cache_size == 0`); pass `moe_stream.get()` in `graph_params`
(@2874-2898, which already passes backend_cpu @2886 and moe_cache @2891).
`llm_graph_params` gains `const llama_moe_stream * moe_stream = nullptr;`
(near moe_cache @808) and `llm_graph_context` (near @1071) + ctor init
(near @1544). CUDA-only: ctor requires CUDA runtime dynamically loadable (else
throw); GPU/IGPU backends (via `ggml_backend_dev_type`) in `backends` order
define device indices.
[VERIFIED] `llama_context` ALREADY has `ggml_backend_t backend_cpu` member
(@409, created @501-505) and passes it to graph_params - the engine finds its
own CPU backend from the `backends` vector by type (or the same one).

[DECISION] Dtor order: `unregister_fill` -> `flow2->stop()` -> drain
`dispatch_uerm_events()` to fixed point -> `cudaStreamSynchronize` the copy
streams (drains host fns, free lists restored) -> flow1 destroy (asserts
in_flight empty) -> bank_tp destroy (streams, FreeLibrary) -> bank buffers
free -> `ram->shutdown()` -> `ggml_free` all ctxs. Dtor must be defensive
about partial ctor state (members null-checked).

[DECISION] `token_pos`: += T per run_layer call (per layer, as finalized);
cooldown rate is a tuning detail, not a numerical-correctness issue.

[DECISION] run_layer step-4 order note: token_pos MUST advance only after ALL
tokens of the call have been partitioned (observe_routing asserts
token >= token_; token_ = token each call). So: partition loop over t (with
token_pos + t), THEN token_pos += T. Load-request pushes + event dispatches
happen during/after the loop, before the wait phase.

## 4. Verified API signatures (this session)

UERM (`src/llama-uerm.h`, full @16-247, VERIFIED):
- ctor `(n_layer, n_expert, n_expert_used, n_device, window_len, cooldown_tokens)`
- `set_layer_device(layer, dev)`, `set_vram_budget(dev, bytes)`,
  `set_ram_budget(bytes)`, `set_expert_size(key, bytes)`
- `std::vector<unit_partition> observe_routing(layer, token, seq, const int32_t * selected)`
  (k_ entries; MISSING -> refs.execution += 1 + P0 request_load_locked)
- `phys residency(key) const` (locks mu_)
- `notify_loaded(key)`, `notify_transferred(key, dev, ok)`,
  `notify_ram_corrupt(key)`, `release_computation(key, dev)`,
  `acquire_computation(key)`, `release_execution(key)`,
  `request_load(key, cls)`
- `struct load_request { uint32_t key; load_class cls; }`
  `std::vector<load_request> take_load_requests()`
- `grant admit_ram(key, cls)`, `uint32_t pressure_release()`,
  `begin_load(key)`, `abort_load(key, partial)`
- `std::vector<uint32_t> take_loaded_notifications()`
- `uint64_t release_seq() const`, `wait_release(seq)`,
  `bool wait_release_for(seq, timeout_ms)`, `notify_release()`
- state accessors: n_layer/n_expert/n_expert_used/n_device/window_len/
  cooldown_tokens/vram_budget/ram_budget/layer_device/token/hits/ranking/
  rank/window/vram_resident/population/refs/cooldown/pending_promotions/
  pending_demotions/pending_loads/vram_used/population_bytes
- `enum class ev { PROMOTE, DEMOTE, LOAD, TAIL_RELEASE, ROLLBACK }`
  `struct event { uint64_t token; ev type; uint32_t key; int32_t dev; load_class cls; }`
  `std::vector<event> events() const`, `std::vector<event> events_since(size_t idx) const`
- `uint64_t state_hash() const`
- phys enum: SSD, RAM_READING, RAM_PARTIAL, RAM, TRANSFERRING, VRAM.
- load_class: P0..P4. unit_partition: GPU, CPU, MISSING.

FLOW 1 (`src/llama-moe-flow1.h`, VERIFIED):
- `struct host_fn { void (*fn)(void * user); void * user; }` @24-27
- `struct transport` @31-44: slot_alloc(bytes,dev,user),
  slot_free(ptr,bytes,dev,on_free,user), h2d(src,dst,bytes,dev,user),
  d2h(src,dst,bytes,dev,user), on_complete(dev,fn,user), map_h2d(dev,map,n,user),
  user
- ctor `(llama_uerm & uerm, llama_moe_ram & ram, int32_t n_device,
  uint32_t n_key, transport tp)` @64
- `on_promote(key, dev)` @72, `on_demote(key, dev)` @73
- `set_checksum(key, sum)` @76, `checksum(key)` @77,
  `set_on_error(std::function<void(const char *)>)` @79
- `slot_of(key)` @82 (-1 absent), `slot_state_of(slot)`, `slot_ptr(slot)` @85
  (nullptr out of range), `n_slots()`, `n_slots_free(dev)`, `get_stats()`
- `#if defined(GGML_USE_CUDA) && defined(_WIN32)`:
  `static bool cuda_init(int32_t n_device, uint32_t n_key, transport & tp)` @95,
  `static bool cuda_shutdown(void * user)` @96
- on_promote flow (flow1.cpp:18-106, VERIFIED): RAM source check (src_missing
  -> notify_transferred false + notify_ram_corrupt); find_empty_locked(dev,bytes)
  else `tp_.slot_alloc(bytes, dev, tp_.user)` (nullptr -> alloc_failure ->
  notify_transferred false); `tp_.map_h2d(dev, map_snap...)` BEFORE h2d;
  `tp_.h2d(src, dst, bytes, dev, tp_.user)` (fail -> slot_free + notify false);
  TRANSFERRING + in_flight + `tp_.on_complete(dev, cb_trampoline{stage 0})`.
- cuda transport pattern (flow1.cpp:361-523, VERIFIED): cuda_tp struct {HMODULE
  lib, 8 pointers (setdevice, streamcreate, streamdestroy, streamsync, malloc,
  free, freeasync, memcpyasync, hostfunc)}, per_dev{stream, map_dev},
  cuda_tp_resolve (LoadLibraryA("nvcuda.dll") + GetProcAddress x9 + null check
  -> FreeLibrary), cuda_tp_slot_alloc/free (freeasync on copy stream + host fn;
  inline on_free on launch failure), h2d/d2h (memcpyasync dir 1/2 on copy
  stream), on_complete (hostfunc on copy stream, no setdevice-fail guard beyond
  == 0), map_h2d (memcpyasync into map_dev), cuda_init (resize devs, per-dev
  setdevice + streamcreate + malloc map, cleanup on failure, set tp fns +
  user = new cuda_tp), cuda_shutdown (per-dev streamsync + streamdestroy +
  free, FreeLibrary, delete).
- dtor asserts in_flight_ empty (flow1.cpp:11-16) - the engine must sync
  copy streams + drain host fns first.

FLOW 2 (`src/llama-moe-flow2.h`, VERIFIED):
- config @23-26 { queue_cap = 256, retry_max = 3 }
- `struct expert_source { const llama_moe_expert_desc * (*desc)(uint32_t key,
  void * user); void * user; }` @30-33
- `struct range_reader { bool (*read)(uint16_t file_idx, size_t offset,
  size_t length, void * dest, void * user); void * user; }` @38-41
- ctor `(llama_uerm & uerm, llama_moe_ram & ram, const expert_source & src,
  const range_reader & reader, const config & cfg)` @55
- `start()`/`stop()` @63-64 (stop: in-flight finishes, queue dropped),
  `running()`
- `push(const std::vector<llama_uerm::load_request> & reqs)` @70 (class
  upgrade on promoted request), `promote(uint32_t key)` @73,
  `on_tail_release(uint32_t key)` @75
- `set_on_error(std::function<void(uint32_t, const char *)>)` @77,
  `set_checksum_sink(std::function<void(uint32_t, uint64_t)>)` @78,
  `set_reader(reader)` @79
- accessors: queue_size, has_p0, in_flight, in_flight_class, partial_alloc,
  partial_completed, get_stats, run_pending
- `static bool default_read(uint16_t file_idx, size_t offset, size_t length,
  void * dest, void * user)` @95 - VERIFIED impl (flow2.cpp:7-16):
  `user` = `llama_files *` (vector<unique_ptr<llama_file>>), seek + read_raw,
  catch std::exception -> false.

RAM (`src/llama-moe-ram.h`, VERIFIED):
- `struct alloc_fn { void * (*alloc)(size_t bytes, void * user);
  void (*free)(void * ptr, size_t bytes, void * user); void * user; }` @19-23
- config @25-29 { cap_bytes = 0 (0 = dynamic), safe_reserve = 0,
  floor_bytes = 0 }
- `init(config)`, `shutdown()`, `set_alloc_fn(alloc_fn)`, `pinned() const`
- `allocate(bytes)` (nullptr when bounded), `free_list_put`, `contract(target)`
- `bind(key, ptr, bytes)`, `ptr_of(key)`, `bytes_of(key)`, `unbind(key)`,
  `unbind_os(key)`
- `set_on_release(std::function<void()>)` @60 (FLOW 2 ctor wires it to
  uerm_.notify_release(), flow2.cpp:23-25)
- accessors: available_os, additional_allocatable, free_list_bytes,
  committed_bytes, floor_bytes, cap_bytes

Index (`src/llama-moe-index.h`, VERIFIED):
- `struct llama_moe_expert_region { uint16_t file_idx; size_t offset;
  size_t length; size_t dest; }` @10-15
- `struct llama_moe_expert_desc { uint32_t key; vector<region> regions;
  size_t alloc_bytes; }` @19-24
- `bool build(llama_model_loader & ml, int32_t n_layer, int32_t n_expert,
  const vector<vector<string>> & layer_tensors)` @36-37 (NOT called by the
  engine - built at model load)
- `ok()`, `get(key)`, `alloc_bytes(key)`, `max_expert_bytes()` @39-44
- `uint64_t llama_moe_checksum(const void * data, size_t len)` @53

ggml (VERIFIED this session):
- `ggml_mul_mat_id(ctx, as, b, ids)` ggml.c:3459-3483: as [cols,rows,n_expert]
  3d (ne[3]==1), b [cols, n_expert_used, n_tokens] 3d, ids I32 2d
  [ne0, ne1 == b->ne[2]], ids->ne[0] % b->ne[1] == 0 broadcast; result
  [as->ne[1], ids->ne[0], b->ne[2]] F32; id -1 = zero (but bank uses 0).
- `ggml_swiglu_split(ctx, gate, up)` ggml.c:3096 -> ggml_glu_impl 2941-2966:
  b != null -> result shape = a->ne (element-wise silu(a)*b);
  contiguous_1 + same shape + same type asserts.
- `ggml_view_2d(ctx, a, ne0, ne1, nb1, offset)` ggml.h:1703 / impl ggml.c:3879;
  `ggml_view_3d` ggml.h:1711 / ggml.c:3899; view inherits type + nb[0] from
  source, sets nb[1]/nb[2] (view_impl 3848-3863).
- `ggml_get_rows(ctx, a, b)` ggml.h:1751.
- `ggml_new_tensor_3d(ctx, type, ne0, ne1, ne2)` ggml.h:861-866 (nb automatic);
  `ggml_new_tensor_impl` ggml.c:1863-1871: nb[0]=ggml_type_size(type),
  nb[1]=nb[0]*(ne[0]/ggml_blck_size(type)).
- `ggml_cpy(ctx, a, b)` ggml.c:3649-3668: copies a INTO b.
- `ggml_row_size(type, ne)` ggml.h:769 (bytes of one row of ne elements).
- `ggml_new_graph_custom(ctx, size, grads)` ggml.c:7698 -> ggml_cgraph*.
- `ggml_moe_fill(ctx, sel, handle, il, n_expert)` ggml.c:5744-5763: dst
  I32 [1, n_expert], op_params[0]=handle, op_params[1]=il (S2 shape - the
  engine sets op_params manually instead).
- `ggml_moe_fill_set_handler/get_handler` ggml.h:2584-2586.
- `ggml_reset(ctx)` ggml.h:832; `ggml_build_forward_expand` ggml.h:2971.
- `ggml_row_size(type, ne)` ggml.h:769 (bytes for a row); `ggml_type_size`
  @768; `ggml_blck_size` @767.
- Legacy `ggml_graph_compute` NOT in public API (comments only @69/76).

ggml-backend (VERIFIED):
- `ggml_backend_tensor_set_async(backend, tensor, data, offset, size)` @89;
  `ggml_backend_tensor_get_async(backend, tensor, data, offset, size)` @90
  (enqueue on the backend stream).
- `ggml_backend_synchronize(backend)` @103.
- `ggml_backend_graph_compute(backend, cgraph)` @109 - VERIFIED impl
  (ggml-backend.cpp:799-803): `graph_compute_async` + `ggml_backend_synchronize`
  (enqueue + stream sync). `ggml_backend_graph_compute_async` @110 /
  ggml-backend.cpp:805-808: direct iface call, no sync.
- `ggml_backend_alloc_buffer(backend, size)` @85;
  `ggml_backend_buffer_get_base/get_size` @59-60; `ggml_backend_buffer_clear`
  @65.
- `ggml_backend_sched_set_tensor_backend(sched, tensor, backend)` @358.
- device types @139-150: CPU=0, GPU=1, IGPU=2, ACCEL=3, META=4.
- `ggml_backend_dev_memory(device, size_t * free, size_t * total)` @188.
- `ggml_backend_dev_get_props(device, &props)` @190.
- `ggml_backend_get_device(backend)`; `ggml_backend_dev_type(dev)`.
- `ggml_backend_buffer_ptr` typedef in ggml-cpp.h:37 (unique_ptr with
  ggml_backend_buffer_free deleter) - REQUIRES `#include "ggml-cpp.h"`.
- `ggml_backend_tensor_alloc` asserts ggml-backend.cpp:2508-2521 (why the
  manual data/buffer bypass matters).

CUDA backend (VERIFIED this session):
- `ggml_backend_cuda_graph_compute` ggml-cuda.cu:5027-5088: set_device;
  CUDA-graph path keyed on the cgraph (fresh subgraph tensors never match a
  captured graph); enqueue via `ggml_cuda_graph_evaluate_and_capture`
  (4781+) on `cuda_ctx->stream()`; NO explicit sync here.
- `ggml_backend_cuda_synchronize` ggml-cuda.cu:2851-2857:
  `cudaStreamSynchronize(cuda_ctx->stream())` - a STREAM sync, not a device
  sync. So `ggml_backend_graph_compute` on CUDA = enqueue on the backend
  stream + wait for that stream.
- `ggml_backend_cuda_graph_compute` uses `cuda_ctx->stream()` - the SAME
  stream the scheduler uses for the main graph -> all engine subgraph work
  ordered after the router ops automatically (same stream).
- MOE_FILL fwd: ggml-cuda.cu:2671-2673 -> `ggml_cuda_moe_fill(ctx, dst)`;
  capture disable @2905-2912 (use_cuda_graph = false for the split);
  graph key = nodes[0] @2922-2924; init_tensor padding-memset hazard @800-820;
  mmvq ids load @943-947 (`uint32_t`, channel_x*nb[2]);
  `ggml_cuda_op_supported` MOE_FILL true @6232-6233.
- moe-fill-thin.cu:7-17 VERIFIED: `ggml_cuda_set_device(ctx.device);`
  `handler(dst, (void *) ctx.stream());` - aborts if no handler registered.
- ggml-cpu.cpp:445 has a `case GGML_OP_MOE_FILL:` (would abort on CPU) -
  hence sched_set_tensor_backend is REQUIRED for the fill op.

Graph context (VERIFIED this session):
- `llm_graph_params` llama-graph.h:791+: `sched` @801, `backend_cpu` @802,
  `moe_cache` @808 (const llama_moe_cache *), cvec/loras/mctx/cross @804-807,
  prec_policy @810, hdmd @812, samplers @814, n_outputs @831, cb @833, res.
- `llm_graph_context` llama-graph.h:1026-1084: arch, hparams (const ref),
  cparams, ubatch, n_embd, n_layer, n_expert, n_expert_used, ..., sched @1063,
  backend_cpu @1065, cvec/loras/mctx/cross @1067-1070, moe_cache @1071,
  prec_policy @1073, hdmd @1075, samplers @1077, cb_func @1079, res @1081,
  ctx0 @1083, gf @1084, ctor @1086, cb() @1089.
- ctor init list llama-graph.cpp:1538-1551 (sched @1538, backend_cpu @1539,
  moe_cache @1544, ctx0 @1550, gf @1551; body calls res->set_params(params)).
- build_moe_ffn 26-arg overload @2166-2192 (params listed in section 3).
- S2 fill pattern @2597-2616 (VERIFIED exact order):
  `ggml_moe_fill` -> `sched_set_tensor_backend(fill, backend)` ->
  (slots ops + supports_op checks) -> `cb(fill, ...)` ->
  `ggml_build_forward_expand(gf, fill)` -> `ggml_build_forward_expand(gf, slots)`
  -> return.
- llama-graph.cpp includes @1-31 (llama-impl.h, llama-model.h,
  llama-moe-cache.h, ...; `#ifdef KVEX_HOST_ATTN` block @20-22).
- llama-graph.h fwd decls @25 (`class llama_moe_cache;`).

Context (VERIFIED this session):
- llama-context.cpp: backends init loop @547-571 (backend_buft/
  backend_ptrs/ backend_buf_exp_size); `backend_cpu =
  ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr)` @501-505,
  pushed into backends @505; pipeline_parallel guard @577-583; moe_cache
  construction @611-613 (`moe_cache = std::make_unique<llama_moe_cache>(model,
  model.no_alloc(), backend_ptrs, backend_buft, cparams.moe_cache_size);`);
  graph_params @2874-2898 (returns designated init; backend_cpu @2886,
  moe_cache @2891).
- llama-context.h: members @310+ (model @310, cparams @312, moe_cache @320),
  `ggml_backend_t backend_cpu` @409, `std::vector<ggml_backend_ptr> backends`
  @410, `std::vector<ggml_backend_t> backend_ptrs` @424, sched @381.

hparams (VERIFIED, CORRECTED 4.1): `n_embd` @72, `n_layer()` @526 METHOD
(NOT a field; the @52 n_layer belongs to the nested posnet/convnext structs;
fields: n_layer_all @73), `n_expert` @80 (SINGLE uint32_t, uniform),
`n_ff_exp(il)` @466, `n_expert_used(il)` @468, `n_expert_used_max()` @471.

cparams (VERIFIED): n_ubatch @14; moe fields @60-67. moe_vram_cap is size_t
and PER-DEVICE ("VRAM budget in bytes per device for the resident expert
window (0 = auto from free VRAM)" @66); moe_ram_cap is size_t (0 = dynamic).

Model (VERIFIED): files @888, moe_expert_index @894,
moe_expert_layer_tensors @895, devices @884, dev_layer @938, no_alloc @929,
layers @868, llama_device{is_meta, dev} @672-676.
`llama_files = std::vector<std::unique_ptr<llama_file>>` (llama-mmap.h:16).

## 5. Memory layout, ownership, lifetime invariants

- Bank buffer: one per device, (n_slots+1)*stride bytes, owned via
  `ggml_backend_buffer_ptr` (device_bank.buf). Base 256-aligned (CUDA buft
  alignment); stride divisible by 256 (asserted at construction). Row 0 =
  zero slot: cleared once at init (`ggml_backend_buffer_clear(buf, 0)`),
  NEVER in the free list, never written (graph A reads the bank, FLOW 1
  H2D writes rows >= 1 only).
- Bank views (device_bank.gate_up/gate/up/down): persistent tensors in the
  engine ctx (no_alloc). Fused: gate_up @ offset 0 (gate_up_bytes), down @
  gate_up_bytes (down_bytes). Split: gate @ 0, up @ gate_up_bytes, down @
  gate_up_bytes + up_bytes. ne = [K, M, n_slots+1] (gate_up: [n_embd, 2n_ff,
  n_slots+1]; down: [n_ff, n_embd, n_slots+1]), nb[2] = stride (manual),
  data/buffer manual.
- Slab sizes: fused gate_up = `ggml_row_size(gate_up_type, n_embd) * (2*n_ff)`;
  down = `ggml_row_size(down_type, n_ff) * n_embd`; split gate/up =
  `ggml_row_size(type, n_embd) * n_ff`. Must equal the index pack sizes
  (cross-check `index->alloc_bytes(key) == slot_size` for ALL MoE keys ->
  throw on mismatch; uniformity assert).
- Scratch (per device): one buffer sized once for T_max; 256-aligned offsets
  computed once (ids, gate_up or gate+up, hidden, experts, weighted); the
  ctx is reset per run_layer and the ops rebuilt with data/buffer set to the
  SAME offsets (stable pointers; fresh tensor objects each call).
- CPU staging: `cur_host` (n_embd*T_max), `weights_host` (k*T_max),
  `sel_host` (k*T_max int32), `unit_host` (n_embd), `cpu_scratch`
  (2*n_ff + n_ff + n_embd floats, reused per unit), `zero_buf`
  (n_embd*T_max, zeroed once), `gu_scale`/`down_scale` (unused in step 4 -
  scales unsupported; kept for step 5).
- Ownership: engine owns ram/uerm/flow1/flow2 (unique_ptr), banks, ctxs,
  bank_state. The MODEL owns the index (engine holds `const *`), the files
  (FLOW 2 reader user ptr = `&model.files`). Dtor order per section 3
  (defensive: null checks for partial ctor state).
- Single-copy rule: on publish (checksum match) `ram_.unbind(key)` -> VRAM
  single valid copy; on demote slot discarded -> SSD state. During
  TRANSFERRING the RAM source stays valid (transfer ref) but step 4 does NOT
  compute from it as VRAM (waits / CPU path - the CPU path IS safe on the RAM
  source since both are reads).

## 6. FLOW 1 / FLOW 2 / UERM integration decisions

- FLOW 1 ctor: `( *uerm, *ram, n_gpu_devices, n_layer*n_expert, tp )` with
  tp = bank_tp transport fns + user = bank_state. `set_on_error` ->
  LLAMA_LOG_ERROR only (no abort). Checksums: FLOW 2
  `set_checksum_sink([this](key, sum) { flow1->set_checksum(key, sum); })`.
- FLOW 2 ctor: `( *uerm, *ram, expert_source{adapter over index->get,
  index}, range_reader{llama_moe_flow2::default_read, &model.files},
  config{} )`. `set_on_error([this](key, msg) { lock; load_failed.insert(key);
  LLAMA_LOG_ERROR })`. `start()` after construction.
- FLOW 1 `map_h2d` = no-op in bank_tp (ids computed on host; FLOW 1 still
  calls it at flow1.cpp:77 - must not crash, must not block).
- bank_tp `slot_alloc` returns nullptr when the free list is empty -> FLOW 1
  alloc_failure path (notify_transferred false -> ROLLBACK event) -> dispatch
  loop handles it (no physical action on ROLLBACK).
- RAM alloc_fn = pinned cudaMallocHost (bank_tp), so FLOW 1 H2D DMA sources
  are pinned. `ram->set_alloc_fn(...)` BEFORE flow2 start.
- Event dispatch (main thread only, watermark ev_seen, non-blocking):
  PROMOTE -> flow1->on_promote; DEMOTE -> flow1->on_demote; TAIL_RELEASE ->
  flow2->on_tail_release; LOAD/ROLLBACK -> nothing.
- Concurrency reality: main thread runs all layers' fill handlers back-to-back
  while GPU stream work is pending; FLOW 2 worker + FLOW 1 host callbacks run
  concurrently. Only UERM short critical sections; the bank free-list mutexes;
  the load_failed mutex. No new locks added.

## 7. GPU/CPU execution and synchronization decisions

- Everything device-side is enqueued on the BACKEND STREAM (the same stream
  as the main graph, cuda_ctx->stream()) -> ordering automatic, no events:
  1. sel D2H: `ggml_backend_tensor_get_async` + `ggml_backend_synchronize`
     (stream sync; waits for router ops too - fine).
  2. graph A: `ggml_backend_graph_compute(backend_dev, graphA)` = enqueue +
     stream sync.
  3. compute-ref release: `cudaLaunchHostFunc(comp_stream, fn, ctx)` (comp_stream
     == backend stream) - runs after graph A; inline fn on launch failure.
  4. weights/cur D2H (if CPU units): tensor_get_async + sync.
  5. CPU group: `ggml_backend_graph_compute(backend_cpu, cpu_graph)` per unit
     (CPU backend; trivially complete).
  6. unit H2D: `ggml_backend_tensor_set_async(backend_dev, weighted_row_view,
     unit_host, 0, n_embd*4)` - ordered after graph A (same stream).
  7. graph B: `ggml_backend_graph_compute(backend_dev, graphB)`.
- moe_out is written by graph B on the backend stream; the rest of the main
  graph (residual add, next layer) continues on the same stream -> ordering
  preserved.
- The first backend_synchronize (sel D2H) also drains the PREVIOUS layer's
  release host fn -> compute refs are balanced at run_layer entry.
- No device-wide (cudaDeviceSynchronize) calls; stream syncs only.
- Warmup (k' != k): zero-fill moe_out via tensor_set_async(zero_buf) + sync,
  no UERM activity, token_pos unchanged.

## 8. Rejected alternatives (and why)

- Legacy `ggml_graph_compute` for the CPU group: NOT in the public ggml.h
  API (comments only) -> CPU backend instead.
- `ggml_moe_fill` helper for the op tensor: hardcodes I32 [1,n_expert] dst
  (ggml.c:5754) - wrong for the engine (F32 [n_embd, n_tokens]) -> manual
  op/op_params/src setup.
- `ggml_backend_tensor_alloc` for bank rows: the CUDA
  `buffer_init_tensor` padding-memset (ggml-cuda.cu:808-818) would clobber
  adjacent bank slots -> manual data/buffer on views.
- Events for the sel D2H (design pseudocode 2291-2298): the stream-sync
  fallback is acceptable in step 4 (documented as THE backend-wide sync of
  section 21) and simpler; events may return in step 5.
- Computing TRANSFERRING units from the RAM source on CPU: rejected in the
  wait loop (waits instead) - the partition says MISSING; at id computation
  a TRANSFERRING key is treated as CPU (RAM source valid) which is a
  refinement, not a conflict (both readers).
  [ASSUMPTION] the F32 CPU-vs-GPU mixed tolerance covers the 20.6 mixed case.
- Per-expert scales, biases, post_exp_norm, amax archs, non-SILU, LLAMA4,
  loras: throw at build (target model has none; step 4 scope).
- MTP MoE layers: not routed (index filters `il >= n_layer`); would hit
  nullptr model tensors if reached - out of scope, document as limitation.

## 9. Remaining implementation tasks

1. [DONE 4.1-4.5] `src/llama-moe-stream.cpp`: the complete engine (bank_tp,
   build_banks, build_scratch, build_flows + dispatch_uerm_events, the
   complete run_layer pipeline steps 1-10, CPU group). REMAINING: the
   graph/context wiring (block 4.6).
2. Edit `src/llama-graph.h`: `class llama_moe_stream;` fwd decl (near
   `class llama_moe_cache;` @25); `const llama_moe_stream * moe_stream =
   nullptr;` in llm_graph_params (near moe_cache @808) and llm_graph_context
   (near @1071).
3. Edit `src/llama-graph.cpp`: ctor init (near @1544); `#include
   "llama-moe-stream.h"`; engine branch in build_moe_ffn after @2352 (see
   section 3 "Graph insertion").
4. Edit `src/llama-context.h`: `class llama_moe_stream;` fwd +
   `std::unique_ptr<llama_moe_stream> moe_stream;` (near moe_cache @320).
5. Edit `src/llama-context.cpp`: construct after @613 when
   `cparams.moe_stream` (throw if model has no index); guard add
   `!cparams.moe_stream` @583; graph_params add `moe_stream.get()` @2891.
6. [DONE 4.1] Add `src/llama-moe-stream.cpp` to LLAMA_CORE_SOURCES in
   `src/CMakeLists.txt` (inserted after llama-moe-ram.cpp).
7. Build (VS17 2022, Release, GGML_CUDA=ON, GGML_CUDA_GRAPHS=ON,
   `D:\AI\llama.cpp\build`), fix compile errors. Flag-off regression first
   (20.12: without --moe-stream, graph shape/logits unchanged).
8. Create `expert-stream/step4/` tests (step3 CMake pattern, logits_dump
   harness): 20.6 (all-resident bit-identical logits on fixed
   teacher-forced tokens after warm-up - requires a real routing prefix so
   FLOW 2 loads + FLOW 1 promotions fill the window; `--moe-vram-mib` must
   cover the selected set per layer; mixed within tolerance
   max-abs/cosine/token-agreement; sel tensors identical to baseline;
   reduction order; churn J) and 20.7 (scenarios A-J serial: P0 progress
   C/E, preemption H, persistent I/O failure, floor F/G, TRANSFERRING I).
9. Write Step 4 validation report; present changes, tests, numerical
   results, limitations (MTP MoE unsupported under streaming; per-expert
   scales unsupported; nested subgraphs never CUDA-graph-captured; token_pos
   advances per layer so cooldown units are (layer,token) pairs), git state;
   request approval. NO COMMITS without explicit user approval.

## 10. EXACT next action

BLOCK 4.7 CODE IS DONE. The GPU runs are PENDING on the user (the workstation
GPUs are occupied by the Qwen server running this session - MANDATORY
CONSTRAINT: never start real inference / model loads / GPU benchmarks
autonomously; compile + static/CPU-only verification only).

1. USER: free the GPUs (stop the Qwen inference server), then from
   `D:\AI\llama.cpp` re-run ONLY the off run (results/off has the data but
   no manifest - the fix 3 sha256 crash happened after the writes):
   ```
   powershell -NoProfile -ExecutionPolicy Bypass -File expert-stream\step4\run_20_6.ps1 -Only off -Force -MinFreeVramMib 26500
   ```
   (exercises fix 3; the inference part is already proven by run 4). Then
   on-all (fix 4 reorders the files move in llama_model_load, the --moe-stream
   load path is fixed and must get past the model load):
   ```
   powershell -NoProfile -ExecutionPolicy Bypass -File expert-stream\step4\run_20_6.ps1 -Only on-all -MinFreeVramMib 26500
   ```
   and, when off + on-all are complete (manifests present), the last run:
   ```
   powershell -NoProfile -ExecutionPolicy Bypass -File expert-stream\step4\run_20_6.ps1 -MinFreeVramMib 26500
   ```
   (the script default -MinFreeVramMib 27000 is too tight for the current
   desktop-VRAM load, the user's modified version of run_20_6.ps1 is
   CANONICAL - it fixed the FAILED.txt DateTime bug, added the complete-run
   skip and the EAP Continue around native calls; do not revert it. Manual
   commands + the 20.6 acceptance criteria:
   `expert-stream/step4/RUNBOOK.md`). Expected ~30-60 min for the three
   runs, the results in `expert-stream/step4/results/` (summary.txt,
   check_all.json, check_mixed.json, the three run dirs with console.log).
   The runs are idempotent: a run with a manifest.json is skipped
   (-Force re-runs it).
2. WHEN THE RESULTS ARRIVE: triage per RUNBOOK section 5.
   - Both checks PASS: record the real numbers (the suffix length, the
     metrics, the token agreement) in sections 1 and 12 -> 4.7 closed.
   - FAIL: a HANG (no progress in a console.log) = a UERM/flow event bug in
     the step-5 wait loop (the last logged layer of the failing row is the
     clue), not numerical; a short bit suffix with a large -VramMibAll =
     budget vs per-layer working set (re-run on-all with -Only on-all
     -Force -VramMibAll <larger>); a max-abs/cosine FAIL on the mixed pair =
     the CPU group is numerically off (the CPU kernels / the accumulation
     types). Fix in src/, rebuild `llama` + the harness, re-run (the runs
     are idempotent, -Force on the affected runs only).
3. NEXT BLOCK 4.8 (after 20.6 passes): the 20.7 missing-expert progress
   scenarios (the P0 load, the preemption H, the persistent I/O failure,
   the floor ops F/G, the TRANSFERRING selection I) + the validation report.

BLOCK 4.7 (code, DONE this session) - the deliverables in
`expert-stream/step4/`:
1. `harness/CMakeLists.txt`: the step2 pattern (expert-stream/step2/
   harness/CMakeLists.txt) with LC_BUILD_DIR = `D:/AI/llama.cpp/build`
   (THE ENGINE BUILD, not build-step0) - the shared llama.lib must contain
   the engine + the fill op.
2. `harness/step4_dump.cpp`: a minimal inference driver (study the step2
   capture_dump.cpp for the context setup + the common params: -ngl 99,
   -ncmoe, -lzm on, -ctk/-ctv q8_0, -c 8192, -b/-ub 512, --temp 0, -s 42):
   - model `D:\models\unsloth-UD-IQ4_XS\Qwen3.8-Flash-Next-UD-IQ4_XS-
     00001-of-00003.gguf` (the same file the step2 capture used; verify the
     multi-shard loading at block start - step2 ran the single shard),
   - a fixed teacher-forced prompt (reuse expert-stream/bench/prompts/),
     prefill + ~256 decodes,
   - dumps: the FULL logits F32 [n_vocab x n_pos] to logits.bin (the
     public API: llama_get_logits_ith / llama_get_logits - verify at block
     start), the token chain, manifest.json (model path, exact flags,
     n_vocab, n_pos, timings),
   - accepts `--moe-stream` + `--moe-vram-mib` passthrough so the SAME
     binary runs the baseline (flag off) and the streaming (flag on) runs.
3. `check_20_6.py`: compares two run dirs (off baseline vs on streaming):
   the bit-identical mode (SHA256 of logits.bin + token chain identity)
   and the tolerance mode (max-abs logit diff, per-position cosine,
   generated-token agreement; the tolerance policy of 20.6), writes
   checks.json + a human summary.
4. `run_20_6.ps1` (the run_capture.ps1 pattern, idempotent, resource
   checks via nvidia-smi): 
   a. RUN off: the baseline, no --moe-stream (the original path; this is
      the 20.12 regression at the same time),
   b. RUN on-all: --moe-stream --moe-vram-mib sized to cover the selected
      expert set per layer (the all-resident GPU-only path; expect
      BIT-IDENTICAL logits, 20.6 first item),
   c. RUN on-mixed: --moe-stream with a SMALL --moe-vram-mib (the CPU/GPU
      mixed path; within the tolerance policy, 20.6 second item),
   d. the router invariance (20.6 third item): the sel tensors of every
      layer identical off-vs-on - VERIFY at block start how to capture
      them (the step2 taps mechanism in capture_dump.cpp, or a cb hook);
      if not capturable with the public API, document it and use the token
      chain identity + the logits as the proxy,
   e. check_20_6.py on each pair, summary.txt + DONE/FAILED.
5. Run it, iterate on engine bugs (expect the first real-token bugs here;
   fix them in src/, rebuild, re-run - the runs are idempotent).
6. Update sections 1/12 with the results. STOP (the 20.7 progress scenarios
   + the validation report are the next block, 4.8).
NOTE: the engine logs (the per-device scratch sizes, the bank slots, the
UERM state) are the first smoke signal; a hang in the step-5 wait loop
means a UERM/flow event bug, not a numerical one.

## 11. Environment / reference

- Platform: Windows 10; i5-12400F; 64 GB RAM; RTX 4060 Ti 16 GB (Ada cc 8.9)
  + RTX 3060 12 GB (not pooled, per-GPU budgets); USB SSD ~470 MB/s.
- Model: `D:\models\unsloth-UD-IQ4_XS\Qwen3.8-Flash-Next-UD-IQ4_XS-0000{1,2,3}-of-00003.gguf`
  (~93.7 GB), arch qwen4exp, 48 MoE trunk layers, 512 experts, top-10,
  59.5 GB expert weights, largest expert 3,481,600 B (divisible by 256),
  fused layout, SOFTMAX gating, norm_w=true, no scale tensors, no
  swiglu_clamp.
- ggml convention: column-major; weight [M,K] stored ne0=K, ne1=M; per-expert
  slab = nb[2]; index packs [gate_up | down] (split: [gate | up | down]) at
  consecutive dest offsets (no padding); sel [k,T] rank-fastest
  (ids[r + t*k]); weights [1,k,T] F32 -> weights_host[r + t*k].
- Three baselines (20.2): upstream no-flags, S2
  (`--moe-cache-mib 20480 --moe-fill-op`), engine (`--moe-stream` +
  `--moe-window`/`--moe-ram-cap`/`--moe-cooldown`/`--moe-vram-mib`).
  Reference flags: `-m <shard1> -ngl 99 -ncmoe 48 -lzm on -ctk q8_0 -ctv
  q8_0 -c 8192 -b 512 -ub 512 --temp 0 --repeat-penalty 1.0 -s 42`; Ngen 256,
  prompt p1_tech. Engine runs drop -ncmoe and the moe-cache flags.
- Scenario-to-step: step 4 = A-J serial; step 5 concurrent (20.11); step 6 H
  with live predictions; step 7 full benchmark.
- Build: `D:\AI\llama.cpp\build` (VS17 2022, Release, GGML_CUDA=ON,
  GGML_CUDA_GRAPHS=ON); step-3 test CMake pattern compiles module sources from
  tree + links pre-built ggml DLLs.
- `src/kvex/` = historical experimental KVEX host-KV streaming, NOT a
  dependency.
- Windows PowerShell: use `;` not `&&`.
- Warmup pass runs the graph with k = n_expert (512) - the fill handler
  detects `selected_experts->ne[0] != k` and zero-fills moe_out without
  touching UERM (output discarded by the caller).

## 12. Test/build log (append results here)

[BLOCK 4.1] First-ever step-4 build. Fixed 3 pre-existing compile errors in
uncommitted step-0..3 code (never built before) + 2 in the new skeleton:
- `src/llama.cpp:380` `hparams.n_layer` -> `hparams.n_layer()` (n_layer is a
  METHOD on llama_hparams, not a field; the field is n_layer_all).
- `src/llama.cpp:409` sort comparator lambda `[]` -> `[&]` (captures `rank`).
- `src/llama-moe-cache.cpp` the `namespace llama_moe_fill` (register/unregister/
  install) was nested INSIDE the file's anonymous namespace, making the name
  ambiguous (C2872) vs the global `llama_moe_fill` declared in the header.
  Moved it to global scope (registry+handler stay file-local).
RESULT: `cmake --build build --target llama --config Release` clean;
`--target llama-cli` clean; `llama-cli.exe --version` runs (0.8.0-dev).
Default behavior unchanged: `--moe-stream` defaults false, nothing constructs
the engine, flag-off path untouched.

[VERIFIED] MSVC quirk (reproduced standalone, no ggml involved): when a
function is declared with the SAME NAME as an enum tag (as ggml does:
`enum ggml_backend_dev_type {...}` AND `ggml_backend_dev_type ggml_backend_
dev_type(ggml_backend_dev_t)`), the BARE tag name is NOT usable as a type in
a later declaration in the same TU (C4430/C3646) even though the tag and its
enumerators ARE visible (call + constants work). Workaround: use `auto` for
the variable (the codebase already does this everywhere) or prefix `enum`.
Do NOT write `ggml_backend_dev_type x = ...` in engine code.

[BLOCK 4.2] bank_tp + build_banks + dtor teardown. Compile iterations (all
fixed, final clean):
- `per_dev` used unqualified -> `state::per_dev` (nested type).
- member `layer_geom` hides nested type `layer_geom` for MSVC (C2065/C2761,
  reproduced standalone): renamed the member to `layer_geoms` (singular type
  / plural member, the S2 pattern); see the quirk note above.
- `char * base` assigned from `const char *` -> const_cast (init params are
  const).
- `base + (char *) bytes` = pointer+pointer (C2110) -> plain `base + bytes`.
- `per_dev` (with std::mutex) not movable -> `std::vector<per_dev *>`, heap
  per device, cleanup loops updated.
RESULT: `cmake --build build --target llama --config Release` clean;
`--target llama-cli` clean; `llama-cli.exe --version` runs (0.8.0-dev).
Flag-off path untouched (no engine construction without --moe-stream).

[BLOCK 4.2] MSVC 14.44 name-hiding quirk (reproduced standalone): when a
class has a DATA MEMBER with the SAME NAME as a nested type (as the engine
header had `struct layer_geom` + `std::vector<layer_geom> layer_geom`), the
member HIDES the type inside member functions: `layer_geom & g = ...` fails
(C2065) and even the qualified `llama_moe_stream::layer_geom` in type
position fails (C2761 "redeclare the member" - the scoped lookup resolves to
the member). FIX: singular type / plural member (the S2 pattern:
device/group/layer types vs devices/groups/layers members). The engine member
was renamed to `layer_geoms`. Also: a struct with a `std::mutex` member is
non-movable and CANNOT live in a `std::vector` (resize instantiates the move,
C2280) - the bank_tp per_dev is heap-allocated behind `per_dev *` in the
vector instead.

[BLOCK 4.3] build_flows + dispatch_uerm_events. Compile iterations:
- `rdr.user = &model.files` C2440 (model is a `const llama_model &`): fixed
  with `const_cast<llama_files *>` - the engine holds a const model per the
  API contract, but at runtime the FLOW 2 worker is the ONLY inference-time
  accessor of model.files (all other reads go through mmap; llama_file on
  Windows is FILE*-based with no internal mutex, so no concurrent seek/read).
  Documented in a code comment at the call site.
- Defensive: `set_checksum_sink` null-guards `flow1` (null in non-CUDA
  builds; the path is dead there but the sink is always set).
RESULT: `cmake --build build --target llama --config Release` clean;
`--target llama-cli` clean; `llama-cli.exe --version` runs. No runtime test
yet: the engine is not reachable without the graph/context wiring (later
blocks), the FLOW 2 worker thread starts in build_flows. Flag-off path
untouched.

[BLOCK 4.4] build_scratch + run_layer GPU group (steps 1-7 + combine).
Compiled CLEAN on the first attempt (no iterations). Key points:
- `ggml_view_3d(ctx, a, ne0, ne1, ne2, nb1, nb2, offset)` (ggml.h:1711,
  nb[0] inherited - the checkpoint section 4 note of nb0 was wrong).
- mul_mat_id contract re-verified (ggml.c:3459-3483): b 3d [cols, n, T]
  with ids->ne[0] % b->ne[1] == 0 (cur [n_embd,1,T] broadcasts, hidden
  [n_ff,k,T] per-expert); result [as->ne[1], k, T] F32 4d (ne[3]=1).
- The compute-ref release host fn (file-static comp_rel_ctx/host_comp_rel,
  bank_tp::launch_host_fn on the raw comp_stream, inline on launch failure)
  is enqueued after graph A, drained by the final ggml_backend_synchronize.
- Interim semantics: non-VRAM units contribute 0 (ids-0 zero slot); the
  combine sums all k rows, so the 4.4 output is the GPU-units-only sum
  (documented in section 2 + the run_layer comment).
RESULT: `cmake --build build --target llama --config Release` clean;
`--target llama-cli` clean. No runtime test yet (engine unreachable until
the graph/context wiring of block 4.6). Flag-off path untouched.

[BLOCK 4.5] run_layer CPU group (steps 8-9) + combine split (graph A /
graph B). Compiled CLEAN on the first attempt (no iterations). Key points:
- step 6 now collects cpu_units {t, r, key} (residency != VRAM at the
  re-read); the ids stay 0, the CPU group overwrites the weighted rows.
- The combine moved OUT of graph A into graph B (same scratch ctx, no reset
  between; the weighted tensor stays alive); the VRAM compute-ref release
  host fn is enqueued right after graph A (the bank rows are read only by
  graph A), drained by the final sync.
- H2D staging race: a single staging buffer reused per unit would race with
  the async H2D of the previous unit (the copy engine reads host memory at
  execution time). FIX: per-token staging region in cpu_rows (k x n_embd)
  + one ggml_backend_synchronize per token (before the next token's CPU
  compute); the last token's H2Ds are drained by the final sync.
- The weighted row H2D uses tensor_set_async(be, weighted, staging,
  r*nb[1]+t*nb[2], n_embd*4) - a byte-offset write into the graph A output
  tensor, no extra ctx tensor (the scratch ctx mem_size stays bounded).
- CPU group compute-ref: acquire_computation per unit BEFORE the RAM read,
  release_computation per unit AFTER the set_async (the RAM read is sync
  complete, the H2D source is the staging buffer).
- VERIFIED: ggml_backend_cpu_graph_compute (ggml-cpu.cpp:170-191) =
  ggml_graph_plan + ggml_graph_compute (legacy path, tensor data read
  direct, work_data only for op temporaries) - the no_alloc CPU tensors with
  buffer=nullptr + manual data are valid. ggml_glu_impl (ggml.c:2941-2966):
  b != null -> result shape = a->ne; asserts ggml_is_contiguous_1 (ggml.c:
  1527-1529: dim-0 contiguous + upper dims contiguous when ne != 1).
RESULT: `cmake --build build --target llama --config Release` clean;
`--target llama-cli` clean. No runtime test yet (engine unreachable until
the graph/context wiring of block 4.6). Flag-off path untouched.

[BLOCK 4.6] graph/context wiring (the engine becomes reachable). 2 compile
iterations (both fixed, final clean):
- `LLAMA_FFN_OP_SILU` undeclared (C2065): the enum is `LLM_FFN_SILU` (llama-
  graph.h:60-67, the LLM_FFN_* family; Qwen3 MoE passes LLM_FFN_SILU,
  src/models/qwen3moe.cpp:144).
- `moe_out->op_params.is[0]` (C2228): in this ggml, `op_params` is a PLAIN
  `int32_t[16]` array (ggml.h:708), not a union - use `op_params[0]` /
  `op_params[1]` directly (consistent with the moe_fill_handler read,
  llama-moe-cache.cpp:31).
- Added the missing `#include "llama-moe-stream.h"` in llama-context.cpp
  (the make_unique needs the complete type; the graph header only fwd-declares).
[VERIFIED] dispatch consistency: moe_fill_handler (llama-moe-cache.cpp:30-42)
reads `dst->op_params[0]` as the handle; the engine handler (llama-moe-
stream.cpp:320-322) reads `dst->src[0..2]` + `dst->op_params[1]`; the build
branch sets exactly those. The CUDA thin hook (ggml/src/ggml-cuda/moe-fill-
thin.cu) forwards dst + the backend stream.
[VERIFIED] llm_graph_params is aggregate-initialized in exactly ONE place
(llama_context::graph_params) - the new member needs no default initializer;
the designated initializers stay in declaration order (.moe_stream right
after .moe_cache).
RESULT: `cmake --build build --target llama --config Release` clean;
`--target llama-cli` clean (llama-cli.exe built). No runtime test yet: the
flag-off path is structurally unchanged (the branch is never entered), the
runtime acceptance tests (20.6/20.7) are block 4.7.

[BLOCK 4.7] the 20.6 runtime verification harness (code only - MANDATORY
CONSTRAINT: the workstation GPUs are occupied by the Qwen server running
this session, so NO real inference was started; the user will run the tests
and supply the results; until then NO 20.6 PASS is declared). Deliverables
(expert-stream/step4/): harness/ (CMakeLists.txt + step4_dump.cpp),
check_20_6.py, run_20_6.ps1, RUNBOOK.md. Compile iterations (3, all fixed):
- argmax bug caught in self-review: at j=0 the code used row 0 of the logits
  instead of the last prefill row (n_prompt - 1); the formula
  `n_prompt + j - 1` already covers j=0, the special case was deleted.
- `common_params_parse` undeclared (C3861): it lives in common/arg.h, not
  common.h (capture_dump.cpp includes it explicitly); added
  `#include "arg.h"` + `#include "llama-ext.h"` (llama_n_last_graph_nodes is
  declared in src/llama-ext.h, LLAMA_API, src/llama-context.cpp:4569).
- The PowerShell strict parser rejects `$Run:` inside a double-quoted
  string (scope-qualifier ambiguity; the step2 script carries the same
  latent form and still runs - the runtime parser tolerates it); this one
  uses `${Run}:` and passes the strict parse.
[VERIFIED] the check script end-to-end on synthetic run dirs (pure CPU,
D:/Temp/opencode/step4_check_selftest.py, PASS): bit-identical row counts,
first non-identical row, the longest bit-identical suffix, max-abs + cosine
on the non-identical rows (f32 rounding), token divergence detection
(input vs output kind, first row), the criteria, the exit codes.
[VERIFIED] the flag wiring: `params.moe_stream` ->
`mparams.stream_moe_experts` (common/common.cpp:1747) -> the loader streams
the expert tensors (llama-model-loader.cpp:1366-1371, no allocation, the
metadata stays for the expert index, src/llama.cpp:375-431) - so the off
run (no --moe-stream) loads the experts normally (the S2 baseline needs
-ncmoe 48 + the SLRU cache, the 56 GB expert set does not fit in VRAM) and
the engine runs drop -ncmoe/moe-cache (the tensors are never allocated).
RESULT: the harness compiles + links clean (step4_dump.exe, the runtime
DLLs copied next to it); check_20_6.py py_compile OK + self-test PASS;
run_20_6.ps1 strict-parse OK. The llama + llama-cli engine builds are
unchanged since 4.6 (clean). GPU runs PENDING on the user (RUNBOOK.md: the
exact commands, the execution conditions, the 20.6 acceptance criteria).

[BLOCK 4.7 FIX] the user's first run attempt (GPU freed, run 2 with
-MinFreeVramMib 26500) got past the model load (n_vocab=248320 n_ctx=8192
n_layer=48 n_embd=2560 moe_stream=0) and then died with "step4_dump: prompt
tokenization failed". ROOT CAUSE (not fixed in shared code, out of scope):
`llama_vocab::tokenize` (src/llama-vocab.cpp:4645-4668) - the check
`if (n_tokens_max < (int) res.size()) return -((int) res.size());` is NOT
guarded by `tokens != nullptr`, so the two-pass pattern "query with
nullptr,0 then reallocate" ALWAYS returns negative for a non-empty prompt
in this build. The repo's own code does not use the nullptr/0 query:
common/common.cpp:1903-1915 (common_tokenize) pre-allocates a buffer of
`text.length() + 2*add_special` and, on a negative return, resizes to the
exact size and retries. FIX (harness only): step4_dump.cpp now mirrors
common_tokenize exactly (pre-allocated buffer, resize + retry on negative,
the int32_t::min() error branch, the n_ctx check after). The step2
capture_dump.cpp:325 carries the same latent bug (step2 is DONE, its
reference data was trace-derived via make_test_capture.py, never a real
capture - note only, do NOT touch). Rebuilt the harness (clean),
`step4_dump.exe --help` exits 0 before any GPU init.

[BLOCK 4.7 FIX 2] run 3 (tokenize fixed) got past the model load and the
warmup (77.9 s) and then died in the measured prefill with "step4_dump: no
logits at row 0" / "get_logits_ith: invalid logits id 0, reason:
batch.logits[0] != true". TWO harness bugs (harness only, no engine change):
(1) this fork's C-style `llama_batch` (include/llama.h:265-274) has a raw
`int8_t * logits` and `llama_batch_get_one` (src/llama-batch.cpp:1077-1089)
returns it NULLPTR; the conversion (llama-batch.cpp:1477-1480) defaults a
null logits array to "only the last token is an output", so the ~300-token
prefill batch produced logits for 1 row and the dump of row 0 failed.
(2) the dump lambda indexed `llama_get_logits_ith` with the ABSOLUTE row
number (n_prompt + j) in the 1-token decode batches, where the index is
WITHIN the last batch (src/llama-context.cpp:1094-1114, output_resolve_row:
the context output state is per-last-batch, so the decode would have failed
the same way once the prefill was fixed). FIX (harness only): the prefill is
now chunked at `llama_n_batch(ctx)` (like the common code; pos=nullptr
continues the position from the memory, llama-batch.cpp:1424-1428), each
chunk gets a `std::vector<int8_t>` all-1 logits array (valid during the
decode call only - the conversion is synchronous, llama-context.cpp:4885-4888)
and is dumped per chunk (batch index 0..n_chunk-1, absolute row off..off+n
- 1); the dump lambda now takes (input_ids, i0 batch-local, r0 absolute row,
n); the decode dumps with i0=0, r0=n_prompt+j. The warmup uses the same
chunking (its logits are never dumped, the default last-token flag is fine).
The greedy argmax is unchanged (it reads the last dumped row, now valid for
all prefill rows). Rebuilt (clean), --help exits 0. USER: re-run with
`-Only off -Force` first (results/off is incomplete).

[BLOCK 4.7 FIX 3] run 4 (off) completed the full inference: prefill 250
tokens in 6431.6 ms, all 256 decodes (6.2 tps, nodes=39168), and WROTE
logits.bin (502599680 B = 506 rows x 248320 x 4) + token_ids.bin (4048 B) -
then crashed POST-WRITE with 0xC00000FD (stack overflow, module
step4_dump.exe, offset 0xbc37). Root cause: `sha256_file` (harness) used
`char buf[1 << 20]` - a 1 MiB STACK array, larger than the default main-thread
stack. Fix: `std::vector<char>` (heap). Rebuilt (clean), --help exits 0. The
off run data on disk is COMPLETE but there is no manifest.json (it is written
after the sha256), so the script re-runs it; the re-run must now complete and
write the manifest.

[BLOCK 4.7 FIX 4] run 5 (on-all, --moe-stream) crashed ~2 s in with
0xC0000005 (AV), module llama.dll, offset 0x1f4de6, before the harness
"model=" print - during model load. STATIC ROOT-CAUSE (no debugger needed):
the Release DLL has no symbols, so the crash site was resolved from the
12-byte .pdata RUNTIME_FUNCTION entries (function range 0x1f49d0-0x1f507f) +
a full dumpbin /disasm (92 MB) + string xrefs (scripts in D:\Temp\opencode\:
func_strings.py, crash_func.txt). The crash function is
`llama_moe_expert_index::build` (src/llama-moe-index.cpp, our step 4 code;
the caller is llama_model_load, identified by its "MoE expert index" format
strings). The faulting instruction pair `mov rcx,[rcx+60h]; mov rcx,[rcx+
rax*8]` (0x1f4de2/0x1f4de6) is `ml.files[weight->idx]` at
llama-moe-index.cpp:45 (the bounds check `weight->offs + n_expert*slab >
ml.files[idx]->size()`; the uint16 idx load, the n_expert*slab+offs boundary
and the size() call all match the source). BUG (src/llama.cpp, our code):
`llama_model_load` did `model_ptr->files = std::move(ml.files)` BEFORE
calling `moe_expert_index->build(ml, ...)`; the move leaves `ml.files`
(empty, null data pointer), so `ml.files[weight->idx]` dereferenced NULL.
Only the --moe-stream path hits this (the off run never enters the block).
FIX: the std::move moved to the END of the block, after build() and the log
line (build() only needs the loader metadata: get_weight + files[i]->size();
model.files is read later by the FLOW 2 reader at llama-moe-stream.cpp:730,
at context creation, so the later assignment is safe). Engine + harness
rebuilt (clean), --help exits 0. USER: re-run on-all; if it still crashes
the fallback is a symbolized diagnostic build (Release+/Zi, separate build
dir) + cdb - not attempted yet.

[BLOCK 4.7 FIX 5 / SLAB AUDIT] user request before step 4.8: (1) fix the
current on-all failure, (2) conformance audit of the slab handling against
DUAL_ASYNC_STREAMING_DESIGN.md sections 2 / 11 / 21 (uniform slabs are
superseded as the physical allocation unit; the per-expert exact size is
required). AUDIT VERDICTS:
- spec anchors: section 2 (the per-GPU VRAM pools, "Allocations are
  exact-size (the per-expert byte size from the model metadata, section
  12), 16-byte aligned, with per-entry used/cap tracking"); section 11
  (the RAM: exact-size, no padding, no free-list minimum, floor = the
  largest expert, cited as 3,481,600 B = exactly the max expert of the
  reference model); section 21 line 4547 ("Uniform largest-expert RAM
  slabs: superseded by per-expert exact-size").
- RAM pool (llama-moe-ram): COMPLIANT (exact-size allocate, free-list
  exact-match reuse, floor-protected contraction, 64B align, pinned
  cudaMallocHost).
- FLOW 2 (llama-moe-flow2): COMPLIANT (allocate(desc->alloc_bytes),
  direct region reads into the final allocation, no staging).
- FLOW 1 (llama-moe-flow1): COMPLIANT (find_empty_locked exact-byte
  reuse, the cuda_tp alternative transport cudaMalloc(bytes)).
- UERM core (llama-uerm): COMPLIANT (per-expert bytes ex_[key].bytes,
  the per-device byte budget, recompute_windows, the drain deferral when
  vram_used + bytes > budget -> the spec deferral / ROLLBACK path).
- VRAM bank (bank_tp + build_banks): VIOLATION - the single uniform
  stride = the max expert size across all layers; threw on the
  non-uniform model ("the expert slab size is not uniform across the MoE
  layers" = the on-all failure of run 6) and over-reserved up to ~33% of
  the VRAM even on a uniform model.

MODEL GEOMETRY (Qwen3.8-Flash-Next-UD-IQ4_XS, arch qwen4exp, 48 MoE
layers, n_expert=512, k=10, n_embd=2560, n_ff_exp=640; the tensor tables
are PER-SHARD: shard1 = metadata only (0 tensors), shard2 = 373, shard3
= 851; the loader merges them; audit script D:\Temp\opencode\
gguf_expert_audit2.py via the repo gguf-py): the expert tensors are
split (no fused): ffn_gate_exps.weight (2560,640,512), ffn_up_exps.
weight (2560,640,512), ffn_down_exps.weight (640,2560,512). Per-expert
size (the sum of the per-tensor slab / 512):
- class A: 2,329,600 B x43 layers (22,016 experts): gate/up IQ3_S 704,000
  each + down IQ4_NL 921,600
- class B: 3,148,800 B x4 layers [4, 30, 46, 47] (2,048 experts): gate/
  up IQ3_S + down Q8_0 1,740,800
- class C: 3,481,600 B x1 layer [2] (512 experts): gate/up IQ4_XS 870,400
  each + down Q8_0. max = 3,481,600 B = the spec section 11 reference.
  Ratio max/min = 1.495. All three sizes are 256-divisible.

QUANTIFICATION (per device at the 1536 MiB budget, --moe-vram-mib 1536):
- OLD uniform(max): 462 slots x 3,481,600 B = 1,534.0 MiB reserved, 462
  resident experts, worst-case internal frag 507.6 MiB (all rows holding
  the smallest expert).
- NEW per-class (footprint-proportional budget split, the slots capped
  at the class population): class A 595 + class B 55 + class C 13 = 663
  slots, 1,530.2 MiB reserved, 663 resident experts, frag = alignment
  only = 0 MiB (the sizes are 256-divisible).
- RAM unchanged (already exact-size): full population 24,576 experts =
  ~55.4 GiB, floor = 3,481,600 B (the largest expert).

FIX (the per-size-class banks; no spec change; the engine stays generic
for the mixed expert sizes): the physical allocation unit is the
exact-size class row (stride = align256(class size); the 256 is kept as
the necessary kernel alignment); the stride is uniform WITHIN a class,
so the standard mul_mat_id kernels (the expert addressing via the src0
nb[2], ggml-cuda.cu) work unchanged. The logical slabs (the GGUF
regions, llama-moe-index) are untouched; only the physical VRAM
allocation unit changes. slot_alloc / slot_free match the exact size to
its class (the transport interface slot_alloc(bytes, dev) is unchanged;
the class is recoverable from the exact size; the same size with a
different layout on one device -> the explicit throw). Files:
llama-moe-stream.h (device_bank +size, layer_geom +cls, the banks
per (device, size class)); llama-moe-stream.cpp (bank_tp state/cls/
free_ctx/slot_alloc/slot_free/cls_init/init; the build_banks rewrite:
the per-layer within-layer uniform size check, the class grouping per
device with the identical-geometry verification, the footprint-
proportional budget split, n_slots = min(share/stride, class
population), the (n_slots+1)*stride buffer, the per-class views,
uerm_vram_budget[dev] = the sum of the class bytes; run_layer
banks[dev][g.cls]). Accepted nuance: the UERM byte budget is per device
while the pools are per class, so the window can over-admit one class;
the FLOW 1 slot_alloc then returns null and UERM defers the promotion
(the spec deferral / ROLLBACK path) - no correctness impact.
RESULT: engine + harness compiled clean; step4_dump.exe --help exits 0.
NO GPU inference (not authorized; the user runs). USER: re-run on-all
and on-mixed; the on-all init must now log the per-class banks instead
of throwing.

[BLOCK 4.7 FIX 6] the user's on-all run with the FIX 5 binary (run 7,
00:35) got PAST the slab check (the per-class grouping works on the real
model) and then threw "llama_moe_stream: failed to load the CUDA runtime
of the bank transport" - bank_tp::init -> resolve() failure. This code
path had never executed before (the old binaries threw earlier). STATIC
ROOT CAUSE (no GPU needed): C:\Windows\System32\nvcuda.dll on this
machine is the driver LOADER (dumpbin /exports: 773 functions, ALL
cu* driver API names, ZERO cuda* names; dump saved in D:\Temp\opencode\
nvcuda_exports.txt). The cuda* runtime entry points (cudaSetDevice,
cudaStreamCreate, cudaMallocHost, ...) live in the VERSIONED cudart64_*.
dll, not in nvcuda.dll - so every GetProcAddress in resolve() returned
null. FIX (the transport rewrite, src/llama-moe-stream.cpp bank_tp):
the transport now uses the CUDA DRIVER API (cu*, the stable nvcuda.dll
ABI): cuInit, cuDevicePrimaryCtxRetain/Release (the retained primary
context per device = the context the ggml-cuda backend allocates the
bank buffers in), cuCtxSetCurrent (the cudaSetDevice replacement, the
set_ctx helper), cuStreamCreate (CU_STREAM_NON_BLOCKING = 0x2),
cuStreamSynchronize/Destroy, cuMemcpyHtoDAsync/cuMemcpyDtoHAsync (the
pinned-host contract: cuMemHostAlloc 0x05 = CU_MEM_HOST_DEFAULT |
CU_MEM_HOST_DEVICEMAP = the cudaMallocHost equivalent), cuLaunchHostFunc.
All 12 required exports verified present in the system nvcuda.dll. The
failure cleanup (init) and shutdown now release the retained contexts.
All 13 driver functions verified in the export table. RESULT: engine +
harness compiled clean, --help exits 0.

[BLOCK 4.7 FIX 7] the user's -Only off -Force run (run 8) completed the
full inference (logits + token_ids written, the sha256 of both files
MATCH the known off reference: 754ac239... / a300a8e2...) but the script
FAILED at the manifest read (line 166 Get-Content | ConvertFrom-Json)
with .NET "Sequenza di escape non riconosciuta. (699)". REPRODUCED
locally without GPU (D:\Temp\opencode\mf_test.ps1): the harness
manifest writer (step4_dump.cpp) escaped the argv entries but wrote the
"model" and "prompt_file" paths RAW - the single backslashes of the
Windows paths are invalid JSON escapes (\m at char 699). FIX (harness
only): the json_escape helper (backslash + quote escaping, the argv
logic) applied to run_tag/model/prompt_file in the manifest writer.
The EXISTING results/off/manifest.json on disk was re-escaped in place
(D:\Temp\opencode\fix_off_manifest.py, only the two path fields; the
data files are untouched and hash-validated) - it now parses
(ConvertFrom-Json OK, rows=506), so the script skips the off run (its
skip logic only checks file presence) and the summary section parses
it. run_20_6.ps1 is UNCHANGED (the user-canonical script was correct;
the invalid JSON came from the harness). RESULT: engine + harness
compiled clean, --help exits 0. USER: re-run on-all + on-mixed (the off
run is skipped, complete on disk).

[BLOCK 4.7 FIX 8] the user's on-all run (01:13:14, free VRAM 27244 MiB,
free RAM ~51 GB) threw the SAME "failed to load the CUDA runtime of the
bank transport". DISAMBIGUATION (step 1 of the plan): the executed
binary was CURRENT - the harness Release llama.dll + step4_dump.exe were
built 01:07:46/47, the run started 01:13:14, and the source contains the
FIX 6 driver-API code. So the failure is a genuine RUNTIME failure of
bank_tp::init, not a stale DLL. The on-all console.log shows ggml_cuda_init
OK (2 devices) and the throw at 0.53 s, with NO bank INFO lines visible
(suspect stdout-vs-stderr interleave loss under Tee-Object, unproven).
STATIC review of the rewritten init found no definitive bug (resolve:
all 12 exports verified in nvcuda.dll; cuInit: the process already has
CUDA up via ggml-cuda; cuDevicePrimaryCtxRetain/CuCtxSetCurrent/
cuStreamCreate: standard primary-context usage). FIX (instrumentation,
src/llama-moe-stream.cpp bank_tp only): a namespace g_err captures the
failing step + the exact code at every failure point - LoadLibraryA
(GetLastError), GetProcAddress per missing export (name + GetLastError),
cuInit (CUresult), per-device cuDevicePrimaryCtxRetain / null-ctx /
cuCtxSetCurrent / cuStreamCreate (CUresult + device index); the partial
failure paths now also release the retained ctx of the failing device
before cleanup (no double-release: the device is not yet in st.devs).
The throw at build_banks now reports "failed to init the bank transport:
<step>" (bank_tp::last_error()), so the user's next run pins the exact
failing call. Positive progress logs added: bank_tp::init entry (device
count), per-device "ctx + copy stream ready", "bank transport ready"
after success. RESULT: engine + harness compiled clean (two compile
errors fixed: the ep struct field names, pointer+pointer at the throw
site), the fresh llama.dll (01:35:55) is next to step4_dump.exe,
--help exits 0. NO code-path behavior change - the init logic is
identical, only the error reporting is new. USER: re-run on-all; the
new error message (or the ready logs) pin the failure.

[BLOCK 4.7 FIX 9] the user's on-all re-run (01:38:32, free VRAM 27356
MiB) pinned the failure via the FIX 8 instrumentation: "llama_moe_stream:
failed to init the bank transport: cuStreamCreate failed for device 0,
CUresult 1" (CUDA_ERROR_INVALID_VALUE). ROOT CAUSE (a bug introduced by
the FIX 6 driver-API rewrite): the stream flag constant was wrong. The
code called cuStreamCreate(&stream, 0x2u /* CU_STREAM_NON_BLOCKING */),
but in the CUDA DRIVER API CU_STREAM_NON_BLOCKING = 0x1 and 0x2 is
CU_STREAM_LEGACY (CU_STREAM_DEFAULT=0, NON_BLOCKING=1, LEGACY=2,
PER_THREAD=4 - the stable cu* ABI). The driver rejects the legacy flag
with INVALID_VALUE (legacy streams are deprecated/removed in recent
CUDA). FIX (one line, src/llama-moe-stream.cpp bank_tp::init):
cuStreamCreate flag 0x2u -> 0x1u (CU_STREAM_NON_BLOCKING). This matches
the project convention: ggml-cuda creates all its per-device streams
with cudaStreamCreateWithFlags(s, cudaStreamNonBlocking) (common.cuh:1531,
allreduce.cu:445) - the runtime flag cudaStreamNonBlocking is 0x1 too.
The retain/ctxsetcurrent steps had already succeeded in the user's run
(the error was at the streamcreate step only), so the rest of the init
path is validated on the real machine. RESULT: engine + harness
compiled clean, the fresh llama.dll (01:44:58) is next to
step4_dump.exe, --help exits 0. USER: re-run on-all; the init should
now complete (per-device "ctx + copy stream ready" + "bank transport
ready" logs), and the run should proceed to the real streaming
inference.

[BLOCK 4.7 FIX 10] the user's on-all re-run (01:48:15) got PAST the bank
transport init (the FIX 9 stream-flag fix worked: no more transport
error) but threw a NEW error during the context-init graph reserve:
"llama_moe_stream: the selected_experts tensor is not contiguous I32
[n_expert_used, n_tokens]" (llama-graph.cpp build_moe_ffn, the MOE_FILL
precondition check). ROOT CAUSE (static, no GPU needed): the
selected_experts of the router is the output of ggml_argsort_top_k
(ggml.c:5509) - a ggml_view_4d of the FIRST k rows of the full
[n_expert, n_tokens] argsort: ne = [10, T] but nb[1] = 512*4 (the full
expert stride), so ggml_is_contiguous (ggml.c:1499, m=0: nb[1] must be
k*4) = false. The engine contract (run_layer step 3, the flat
ggml_backend_tensor_get_async of k*T I32s on the layer GPU, line 1065)
requires the dense layout, so the guard correctly threw. The S2/off
path is unaffected (moe_stream == nullptr, the strided view goes to
mul_mat_id which reads ids via the nb). The weights check ([1,k,T]:
nb[1] = 4*ne[0] = 4, passes) and the cur check ([n_embd,1,T] view of a
dense [n_embd,T]: the ne[1]=1 dim skips the stride test, passes) were
verified to pass by hand - only the selected_experts contiguity fails.
FIX (src/llama-graph.cpp, the MOE_FILL branch only, the S2 graph
untouched -> the off baseline stays bit-identical): materialize the
view with the EXISTING idiom of the S2 MoE cache slot lookup
(build_moe_cache_slots, llama-graph.cpp:2645-2648):
if (!ggml_is_contiguous(selected_experts)) selected_experts =
ggml_cont(ctx0, selected_experts) + cb("ffn_moe_topk_cont"). The
cont op runs on the same GPU as the argsort (GGML_OP_ARGSORT is
implemented in ggml-cuda, line 2661) -> no cross-backend copy; the
MOE_FILL op (pinned to the layer backend) now gets a dense I32
[k,T,1] tensor and all three precondition checks pass. RESULT: engine
+ harness compiled clean (one pre-existing C4244 warning at
llama-graph.cpp:2902, not from this change), the fresh llama.dll
(02:11:23) is next to step4_dump.exe, --help exits 0. USER: re-run
on-all; the graph reserve should now pass and the run should reach the
streaming inference (warmup/prefill/decode).

[BLOCK 4.7 FIX 11 / DEADLOCK] the user's on-all re-run (02:13) reached
the context-init completion (the FIX 10 graph-reserve fix worked) but
DEADLOCKED: GPU at 1%, CPU ~0.03 s over 10 s, no progress. OFF/ON log
comparison is decisive: the OFF console.log has `[FA-DBG] #9` (Q ne1=2,
K ne1=256) = the FA of the BUILT-IN WARMUP DECODE (common.cpp:1533,
params.warmup default true, the harness passes no --no-warmup: 2 tokens
BOS+EOS, zero state, llama_process DECODE, then llama_memory_clear),
then the harness `model=` stderr line (step4_dump.cpp:339), then `#10`
(Q ne1=250) = the harness prefill. The ON console.log (28 lines) ENDS
at `#9` with NO `model=` line -> the hang is in the built-in warmup
decode, in the first real run_layer of the engine path (the first
llama_decode of the process in moe-stream mode). NOTE: the exact op
position is not yet proven - the run_layer entry markers below will
show whether the hang is inside run_layer or between the FA kernel
selection (#9) and the MOE_FILL op. CPU signature (main thread idle in
a cv wait loop, the FLOW 2 worker idle, no reads) => either the load
request never reached the worker, or it was processed but the main
thread never observed RAM residency. Static audit of every bounded
claim (FLOW 2 worker_loop/wait_work/process, UERM
request_load_locked/admit_ram/wait_release_for, RAM substrate,
bank_tp, FLOW 1, run_layer steps 6-10) found no unbounded block on
paper. INSTRUMENTATION (this fix, engine files only, NO behavior
change): [MKS-DBG] fprintf(stderr) markers (stderr is unbuffered and
survives a kill; the stdout LLAMA_LOG lines are block-buffered when
piped and lost): run_layer entry (il/T/token_pos/dev), step3 before
the backend sync (the sync waits the whole GPU stream incl. the FA
kernel - a hang there is a GPU-side hang, not the engine), step4 done
+ missing count, step5 first wait per key (key/resid/flow2 qsize) +
every 50 ticks (~5 s) + key ready (ticks), step7 enqueued (gpu/cpu
group sizes), run_layer done; dispatch_uerm_events per event
(type/key/dev); flow2 worker started, push (n/qsize), process entry
(key/cls/resid), admit defer, alloc (ptr/bytes), read ok (regions),
settle RAM; flow1 promote entry, h2d enqueued (slot), dma done,
readback (match/have). RESULT: engine + harness compiled clean, fresh
llama.dll (04:08) next to step4_dump.exe, --help exits 0. USER:
re-run on-all with the canonical run_20_6.ps1 command, kill after the
hang, send the console.log (UTF-16, Get-Content -Encoding Unicode);
the last [MKS-DBG] mark + the stuck key/resid/queue state pin the
deadlocked step.

[BLOCK 4.7 FIX 12 / DEADLOCK ROOT CAUSE] the user's on-all re-run (09:51,
the FIX 11 instrumented binary) was killed by the script timeout at
09:54:40. The [MKS-DBG] stderr log is decisive:
  - main thread: `run_layer il=0 step4 done missing=20` then `step5 wait
    key=411 resid=0 flow2q=600 ticks=0..1850` - stuck ~3 min, resid never
    leaves 0 (SSD).
  - FLOW 2 worker: 655x `proc key=... cls=0 resid=0` (all P0, all SSD) then
    TOTAL SILENCE - zero `admit=... defer`, `alloc ptr=`, `read ok`, `settle
    RAM` markers. Queue frozen at 600.
  - the pull is 591 keys incl. layer-29 keys 14848..15295 during il=0.
Diagnosis: the only SILENT defer in flow2 process() (llama-moe-flow2.cpp)
is the allocation-failure branch (411-443): admit_ram returns GRANTED (the
admit defer at 391 prints a marker - none appeared), then ram_.allocate()
returns null and the P0 path requeues with NO marker. With cap=0 (dynamic)
and ~51 GB free RAM, allocate() passes the budget check, so only os_alloc
(bank_tp::ram_alloc = cuMemHostAlloc) can fail. DIAGNOSTIC (D:\Temp\opencode\
mhs_diag.c, driver-only, no GPU compute): cuMemHostAlloc requires a CURRENT
CUDA context on the calling thread. With none, EVERY flag fails with 201
INVALID_CONTEXT (incl. 0x00 and 0x05); with dev0 primary ctx current,
0x00/0x01/0x02/0x04/0x05 all succeed. So the 0x05 flag was a RED HERRING;
the real bug is the missing context: the FLOW 2 worker is a plain std::thread
with no current CUDA context, so every ram_alloc/ram_free fails with
INVALID_CONTEXT -> silent P0 defer -> wait for a release event that never
comes (nothing loads, nothing releases) -> deadlock.
FIX (src/llama-moe-stream.cpp, bank_tp ram_alloc/ram_free only): set device
0's primary context current before cuMemHostAlloc/cuMemFreeHost (the
codebase pattern: h2d/d2h/on_complete/launch_host_fn already call set_ctx
first - only ram_alloc/ram_free were missing it). The RAM is shared across
devices and the H2D (h2d, line 202) sets its own device context for the
copy, so pinning under dev0's ctx is correct. Also corrected the flag to
CU_MEM_HOST_DEFAULT (0x00, the cudaMallocHost equivalent the comment
intended; 0x05 was ALLOCATED_SYSTEM|DEVICEMAP - the zero-copy DEVICEMAP
mapping is unnecessary for an explicit H2D) and fixed the misleading
comment.
SECONDARY (by design, NOT a bug, no action): reconcile()
(llama-uerm.cpp:540) P0-loads all SSD members of the per-device VRAM
window; recompute_windows (522) builds that window from the GLOBAL ranking
bounded by the device VRAM budget, so it spans multiple layers (the
layer-29 keys). The total RAM population is bounded by the VRAM budget
(~591 experts per the log, a few GB), well within the 51 GB free RAM -> no
secondary RAM-exhaustion deadlock. This is the hot-set pre-staging for
VRAM promotion, not a correctness issue.
RESULT: engine + harness compiled clean, fresh llama.dll (11:07) next to
step4_dump.exe, --help exits 0. USER: re-run on-all; the built-in warmup
decode should now load the missing experts (watch for the [MKS-DBG]
`alloc ptr=`, `read ok`, and `step5 key=... ready` markers) and proceed
past layer 0.

[BLOCK 4.7 FIX 13 / POST-DEADLOCK CRASH] the user's on-all re-run (FIX 12
binary) VERIFIED the deadlock fix: the [MKS-DBG] log shows the worker
loads (repeated `proc key=... cls=0 resid=0` + `alloc ptr=... bytes=2329600`
+ `read ok=1 regions=3` + `settle RAM`), the main thread gets
`step5 key=419 ready resid=3` (RAM), `key=483 ready resid=3`, `key=504
ready resid=3`, then `step7 enqueued gpu=0 cpu=20` - and the process dies
with exit -1073741819 = 0xC0000005 ACCESS_VIOLATION between `step7
enqueued` and `run_layer il=0 done`, i.e. inside steps 8-10 (the D2H of
weights/cur, the per-unit CPU group, the graph B combine). T=2 (cpu=20 =
2 tokens x k=10), all 20 units RAM-resident (the built-in warmup decode,
zero VRAM window filled yet). Static audit (no smoking gun yet):
- the engine `ram` (ctor line 905) is the SAME instance flow2 binds into
  (build_flows line 963 passes `*ram`); the slabs ARE bound (`settle RAM`
  markers) -> `ram->ptr_of(key)` should return valid pinned host memory.
- `uerm->acquire_computation` (uerm.cpp:209-213) is a plain counter under
  the lock - benign.
- the CPU backend graph_compute (ggml-cpu.cpp:170-191) = legacy
  ggml_graph_plan + ggml_graph_compute, tensors with data + no buffer
  compute in place - valid for the no_alloc CPU tensors.
- sizes re-checked: cpu_scratch (3*n_ff + n_embd floats) exactly covers
  mm_g/mm_u | hidden | mm2; cpu_rows (k x n_embd) with row_idx reset per
  token; the set_async offset r*nb[1]+t*nb[2] is in-bounds under either
  weighted layout.
- NOTE: GGML_ASSERT is a no-op in Release (NDEBUG), so a null slab would
  have crashed silently inside the CPU mul_mat - now guarded explicitly.
FIX (instrumentation only, src/llama-moe-stream.cpp run_layer, NO behavior
change): [MKS-DBG] markers around steps 8-10: `step8 done` after the D2H
sync; per CPU unit: `step9 t= r= key= slab=0x.. bytes=` before the CPU
compute, `step9 ... cpu done` after ggml_backend_graph_compute, `step9 ...
h2d done` after the set_async; `step10 enqueued` before graph B. The
silent `GGML_ASSERT(slab != nullptr)` became an explicit null check that
logs `step9 slab NULL key=...` and throws (a clean error instead of an AV).
RESULT: engine + harness compiled clean, --help exits 0. USER: re-run
on-all and send the new console.log; the LAST [MKS-DBG] mark before the
death pins the exact crashing statement.

[BLOCK 4.7 FIX 14 / SECOND ENGINE (MTP CONTEXT) + CRASH WINDOW NARROWED]
the user's on-all re-run (FIX 13 binary): all 20 CPU units (T=2, k=10)
completed step 9 with VALID slabs (0xA2xxxxxxx/0xA9xxxxxxx,
bytes=2329600, same key -> same slab across tokens); the log ENDS at
`step10 enqueued` (line 3696), the process died (exit -1073741819 =
0xC0000005 AV) -> the crash is inside the graph B combine
(`ggml_backend_graph_compute_async(be, gf2)` or
`ggml_backend_synchronize(be)`) of the FIRST MoE forward (built-in
warmup, T=2, il=0). Static audit of the CUDA graph_compute host path
(ggml-cuda.cu 4781-5088) found nothing wrong; graph A (same backend,
same scratch ctx) enqueued fine earlier in the same call.
NEW FINDING: `[MKS-DBG] flow2 worker started` appears TWICE in the log
= TWO complete engines (each engine builds its own uerm/ram/flow1/
flow2, one worker each). The model has MTP/nextn layers; a second
context with ctx_type = LLAMA_CONTEXT_TYPE_MTP is created, and
cparams.moe_stream is copied to ALL ctx types (llama-context.cpp:379)
with the engine constructed unconditionally (llama-context.cpp:617) ->
duplicated FLOW 2 worker, duplicated RAM/bank population, and the MTP
graph hits the MOE_FILL branch -> its forward calls the same
run_layer (T from the MTP ubatch). Evidence: the last [FA-DBG] before
run_layer has K ne1=256 (an MTP-sized KV cache; the main ctx is 8192,
K ne1=8192 in the other FA lines). The off run shows the same FA
pattern and completes -> the MTP forward is fine on the STANDARD MoE
path. The MOE_FILL branch (llama-graph.cpp:2358) is keyed on the
`moe_stream != nullptr` pointer (graph_params), so gating the
construction alone makes the MTP graph fall back to standard.
FIX (src/llama-context.cpp:617): the engine is only built for
`cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT`; the MTP ctx keeps
cparams.moe_stream = true (the MTP block 397-402 is untouched) so the
pipeline_parallel guard (584) and every other cparams-driven path are
UNCHANGED for the MTP context (minimal delta: only the engine goes
away).
EXTRA INSTRUMENTATION (stderr): the engine ctor now prints `[MKS-DBG]
engine constructed seq=N ctx_type= n_ctx= n_batch= n_ubatch=` (a
static counter) -> the next run identifies every engine and its
context; the run_layer entry marker now prints T_max; a new `step10
computed` marker between compute_async and synchronize pins the crash
in enqueue vs sync.
OPEN MYSTERY (for the next log, not blocking): 4 init forwards
([FA-DBG] #1-#8: decode-1 + prefill-512, x2, K ne1=8192) run before
the built-in warmup in BOTH the off and on-all runs; origin not found
(fit ctx is not created - fit aborts on the user-set n_gpu_layers per
the off log; resolve_fused_ops only reserves, no compute; the memory
module has no compute path; the harness has one context). The `engine
constructed` markers will show which context(es) run them.
RESULT: engine + harness compiled clean; fresh llama.dll (13:21) next
to step4_dump.exe; --help exits 0. USER: free the GPUs and re-run
on-all. EXPECTED in the new console.log (UTF-16): EXACTLY ONE `flow2
worker started` and ONE `engine constructed seq=1 ctx_type=0`; the
`step4_dump: model=` line; `run_layer il=0..47` for the built-in
warmup (T=2); then harness warmup/prefill/decode completing with
logits.bin + manifest.json. If a NEW crash: the last [MKS-DBG] mark
pins it (`step10 enqueued` vs `computed` vs `done`), and the
`engine constructed` lines show whether a second engine still exists
(its ctx_type/n_ctx) and whether a non-DEFAULT context still reaches
run_layer (the T_max print).

[BLOCK 4.7 FIX 15 / ALLOCATOR AUDIT + CRASH/H2D INSTRUMENTATION] (this
session, 2026-11-25). User-mandated audit of the RAM/VRAM allocators for
the FLOW 1 H2D failure + the step-10 host AV, then minimal diagnostics
only (no new static exploration after this point; the crash site must be
pinned experimentally).
AUDIT VERDICT (the "RAM still uniform-slab / different convention"
hypothesis is FALSE in the code):
- RAM (llama-moe-ram): exact-size committed blocks + exact-size free list
  (no slabs); bind/ptr_of/bytes_of; unbind only under refs.all_zero();
  unbind_os exists but is NEVER called. Pinned via bank_tp::ram_alloc =
  cuMemHostAlloc(flag 0x00) on dev-0 primary ctx (set before the cu*
  call, the FIX 12 pattern).
- VRAM (bank_tp + build_banks, FIX 5): exact-size class banks, slot =
  base + row*stride, stride = align256(class size), slot_alloc exact-size
  match (a size mismatch returns nullptr = "destination allocation
  failed", NOT the observed error).
- Transfer bytes = ram_.bytes_of(key) = index->alloc_bytes(key) = the sum
  of the exact GGUF slab strides (llama-moe-index.cpp:50-66). RAM slab
  layout == VRAM bank row layout == GGUF pack order (gate_up@0,
  down@gate_up_bytes); build_banks verifies geometry == index slab size.
- Contexts: ggml-cuda = runtime API (cudaSetDevice/cudaMalloc = primary
  ctx); bank_tp = cuDevicePrimaryCtxRetain of the SAME primary ctx ->
  compatible. The in-flight H2D slab is protected by the UERM transfer
  reference; no stale-slab offset anywhere.
H2D FAILURE PIN (log 13:27, t=8.871 s): flow1::on_promote key=0 dev=0
dispatched from dispatch_uerm_events() DURING step 4 of run_layer il=0
(the PROMOTE from the drain at the 2nd observe_routing; key=0 loaded
first by FLOW 2). src = pinned class-A slab (2,329,600 B), dst = class-A
bank row on dev 0. Failure = the ENQUEUE-time CUresult of
cuMemcpyHtoDAsync, SWALLOWED by bank_tp::h2d (flow1 only prints "the H2D
submission failed"). The rollback worked (ev 4 ROLLBACK, vram_used
decremented, p=RAM, cooldown set).
CRASH PIN: 0xC0000005 host AV, exit -1073741819, inside
ggml_backend_graph_compute_async(be, gf2) (graph B combine), FIRST MoE
forward (built-in warmup T=2, il=0): `step8 done` + all 20 `step9 h2d
done` printed, `step10 enqueued` printed, `step10 computed` NEVER.
Poisoned-context theory DEAD (a graph A device fault would make step 9's
CUDA_CHECK(cudaMemcpyAsync) abort visibly; all 20 H2Ds enqueued).
SECOND ENGINE CORRECTION: the second engine (the doubled `flow2 worker
started`) is the FIT context, not MTP: common/fit.cpp:349 creates a
no_alloc ctx with the FULL cparams (incl. moe_stream) before the
`n_gpu_layers already set by user to 99` abort (fit.cpp:549). The MTP
gate (FIX 14) stays as defense; the fit ctx never calls
observe_routing (no pre-stage in the fit engine, the log shows exactly
ONE `flow2 push n=591`), its banks are transient (freed on dtor), no
pinned RAM leak.
FIX 15 CHANGES (minimal, diagnostic + the agreed gate guard):
- llama-context.cpp:620: engine gate += `!model.no_alloc()` (the fit ctx
  no longer builds an engine; one-line guard, FIX 15 part 1).
- bank_tp (llama-moe-stream.cpp): p_errname/p_errstring =
  cuGetErrorName/cuGetErrorString resolved via GetProcAddress AFTER the
  mandatory export check (optional, a missing one only degrades the
  message); cu_report() prints the NUMERIC CUresult always + the name/msg
  from the driver; set_ctx, h2d, d2h now report their OWN failure kind
  (a set_ctx failure is never disguised as a memcpy code): src/dst/
  bytes/dev/stream/ctx printed with the copy failure.
- run_layer: step7 enqueued now carries the ggml_status of the graph A
  compute_async; step8 done / step10 pre-compute / step10 computed (with
  the ggml_status of the graph B compute_async) / done carry the thread
  id. NOTE: ggml_backend_synchronize returns void in this version
  (ggml-backend.h:103) - no sync status is capturable, the marker only
  proves the sync call returned.
- ggml-cuda.cu ggml_backend_cuda_graph_compute (the crash site, the
  complete ggml_cgraph type is NOT available in src/: opaque in ggml.h,
  defined in ggml-impl.h): [MKS-DBG] node dump for every SMALL graph
  (0 < n_nodes <= 64; the full model graph is skipped): per node the op
  id + name, ptr, data, buffer, ne, nb; src[0]/src[1] when non-null
  (ggml_tensor has no n_src member in this ggml); a VIOLATION marker when
  a node with a non-null buffer has data outside [base, base+size).
  A null buffer is NOT treated as an error by itself. The first 32 small
  graphs are dumped (covers graph A + B of the first ~16 layers), then
  the one-line "n_nodes=.. dev=.. (dump suppressed)" form. NOTE: the
  build defines GGML_CUDA_USE_GRAPHS (CUDA graph capture is ON).
- Harness (step4_dump.cpp, our code): SetUnhandledExceptionFilter ->
  prints [MKS-DBG] CRASH code/faulting_addr/tid to stderr and writes
  step4_crash.dmp (MiniDumpWriteDump, MiniDumpWithFullMemory |
  MiniDumpWithThreadInfo - this SDK's dbghelp.h has no
  MiniDumpWithStacks / MINIDUMP_EXCEPTION_INFO) in the process CWD;
  CMake links dbghelp; NOMINMAX before windows.h (the min/max macros
  broke std::min).
BUILD: `cmake --build build --target llama --config Release` clean (incl.
ggml-cuda, the node dump); harness clean; step4_dump.exe --help exits 0.
USER: free the GPUs and re-run on-all (run_20_6.ps1, DO NOT MODIFY):
  powershell -NoProfile -ExecutionPolicy Bypass -File
  D:\AI\llama.cpp\expert-stream\step4\run_20_6.ps1 -Only on-all
  -MinFreeVramMib 26500
EXPECTED in the new console.log (UTF-16): EXACTLY ONE `flow2 worker
started` (the fit engine is gone); if the H2D failure recurs:
`bank_tp h2d cuMemcpyHtoDAsync failed: CUresult=<N> name=<...> msg=<...>`
+ `bank_tp h2d: src=.. dst=.. bytes=.. dev=.. stream=.. ctx=..`;
`cuda compute: n_nodes=.. (dump 1..)` + the full node dumps of graphs A
and B (the gB dump shows every add/cpy/view node's data/buffer before the
first crash); if it crashes: `[MKS-DBG] CRASH: code=0xc0000005
faulting_addr=.. tid=..` + `step4_crash.dmp` in the CWD (the stack with
the PDBs of build/ pin the function + line); the step7/step10 status
values (0 = GGML_STATUS_SUCCESS) show whether the enqueues reported
failure before the AV.
