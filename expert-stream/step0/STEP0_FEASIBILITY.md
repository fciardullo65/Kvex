# Step 0 - Feasibility gate (section 19, step 0)

Date: 2026-11-21
Tree: feature/expert-stream @ 90efe9052 + S2 uncommitted (s2_uncommitted.patch)

Source-level verification of the four constraints the streaming engine
(sections 14-15) relies on. Each constraint gets a verdict with the
exact API usage the engine will adopt, so the implementation steps
build on verified facts. Line numbers refer to the tree of the S2
snapshot.

Verdicts:

    Constraint 1 (unit MoE compute from the fill point)   GO
    Constraint 2 (cross-stream synchronization)           GO
    Constraint 3 (DMA completion without polling)         GO
    Constraint 4 (CUDA graph capture of engine layers)    ACCEPTED


## Constraint 1 - driving unit MoE compute from the fill point

The engine must run the per-expert (unit) matmuls and the combine
from the MoE fill point, not from the scheduler copy callback. The
S2 fill op provides exactly that hook.

The fill op is a host function executed inline in the CUDA split node
loop on the main inference thread. Its handler receives the RAW
compute stream of the split:

    typedef void (*ggml_moe_fill_handler_t)(struct ggml_tensor * dst,
                                            void * comp_stream);
    (ggml/include/ggml.h, S2 diff)

and the CUDA backend forwards it:

    handler(dst, (void *) ctx.stream());   // ggml/src/ggml-cuda/moe-fill-thin.cu:16

The fill thread already blocks today: fill() reads the router
selection with ggml_backend_tensor_get_async +
ggml_backend_synchronize (src/llama-moe-cache.cpp:649-650). Blocking
further (a condvar wait on the ready list) and driving unit
subgraphs from this thread is the same pattern.

Unit subgraph shape (static, per engine layer):

- one mul_mat_id per expert e over the bank weights
  (llama_moe_cache::get_experts, src/llama-moe-cache.cpp:528-531)
  with 1-row ids: ids_e[0][t] = the slot of expert e for token t, or
  -1 (the existing zero-fill + skip inside the CUDA mul_mat_id);
- the expert weights are the same slice the router produces;
- the combine is the router-order add chain (the semantics of
  src/llama-graph.cpp:2540-2546) writing to a moe_out graph input.

Engine-mode MoE region in the main graph:

    router ops -> GGML_OP_MOE_FILL (fill point) -> moe_out (input)

The grouped (original) region is kept for large ubatches: the graph
builder branches on ubatch size (decode <= max_batch = 32,
src/llama-moe-cache.cpp:263, engine region; prefill, original
grouped region - the same bypass S2 already has in get_slot_map,
src/llama-moe-cache.cpp:515-526).

Nested compute safety (the core validation item of this gate):

- ggml_backend_graph_compute (ggml/src/ggml-backend.cpp:799) on the
  CUDA backend is a host-side node loop
  (ggml_backend_cuda_graph_compute,
  ggml/src/ggml-cuda/ggml-cuda.cu:5027-5088) with no lock on the
  non-capture path.
- ggml_cuda_lock (ggml-cuda.cu:742) is taken only in the capture path
  (5078 start, 4989 end) and in the context destructor (747). Its
  purpose is to keep cuBLAS handle destruction away from an active
  capture (comment at 739-740).
- A graph containing a MOE_FILL node is never captured
  (ggml-cuda.cu:2905-2912: use_cuda_graph = false for the whole
  graph), so the outer compute that reaches the fill point is never
  in capture mode, and the nested compute from the fill handler
  cannot race a capture on the same backend.
- Pipeline parallelism is disabled when the MoE cache is active
  (the cparams.moe_cache_size == 0 condition,
  src/llama-context.cpp:573), so no other thread computes graphs on
  that backend concurrently.

Verdict: GO. The mechanism exists (S2 fill op + raw stream) and the
nested compute is structurally safe. The core validation item remains
a POC: drive a unit subgraph through ggml_backend_graph_compute from
inside the fill handler. It is scheduled as a step 2 deliverable with
the live tap capture.


## Constraint 2 - cross-stream synchronization

The engine's DMA (copy) streams must synchronize with the inference
streams: the fill waits on the ready-list, and the inference waits on
the expert uploads before the grouped region runs.

- The backend event API records and waits only on the backend's own
  stream: cudaEventRecord(event, cuda_ctx->stream())
  (ggml-cuda.cu:5090-5094) and
  cudaStreamWaitEvent(cuda_ctx->stream(), event) (5096-5100); the
  cross-backend wait path is unimplemented (GGML_ABORT, 5102-5111).
  It is therefore not the tool for the engine's private streams.
- The raw stream handed to the fill handler (constraint 1) is the
  backend compute stream itself, and the backend streams are
  persistent per (device, stream_no)
  (ggml/src/ggml-cuda/common.cuh:1455-1536, ggml_backend_cuda_context
  streams[] and stream()). The engine keeps its own streams (created
  once, like the copy streams the backend already creates) and
  synchronizes with them using standard CUDA on the raw
  cudaStream_t values:
      cudaEventRecord / cudaStreamWaitEvent / cudaEventSynchronize
  No backend API change.
- Raw CUDA runtime calls from src-level code are an established fork
  pattern: src/kvex (kv_stream_manager.h:430 anchor_events;
  kvex-host-attn-test.cpp:226-232 cudaStreamCreate / cudaMemcpy) and
  the build already links CUDA::cudart_static into that target
  (src/kvex/CMakeLists.txt:84, 97; src/CMakeLists.txt:84-85 links
  llama-kvex into llama). The engine follows the same pattern.

Verdict: GO.


## Constraint 3 - DMA completion without polling

The fill waits for the ready-list (which experts are resident)
without busy polling the copy stream.

- The backend API has no non-blocking event query:
  ggml_backend_event_synchronize blocks (ggml/include/ggml-backend.h);
  the CUDA backend exposes nothing else.
- The engine's copy stream is engine-owned, so completion is
  reported with cudaLaunchHostFunc on the copy stream: the 4-action
  callback of section 14 (G4/G5) runs on the host as soon as the
  preceding DMA finishes, updates the resident set and signals the
  ready-list condition variable the fill waits on. No polling, no
  extra thread.

Verdict: GO.


## Constraint 4 - CUDA graph capture of engine layers

- A graph containing a MOE_FILL node sets use_cuda_graph = false for
  the whole graph (ggml-cuda.cu:2905-2912). With the engine on, every
  MoE layer has a fill op, so engine layers are never captured.
- This is the same behavior the S2 fill op already has, and it is
  documented in section 14. The engine layers run the host-evaluated
  path; the capture exclusion is accepted as a known cost. The grouped
  decode region is exactly the one the engine replaces.

Verdict: ACCEPTED (documented behavior, no action).


## Step 0 gate

All four constraints are GO or ACCEPTED. The engine can be built on
the S2 fill op as the fill point, with engine-owned streams and
raw CUDA runtime synchronization following the src/kvex pattern. The
single open validation item is the nested-compute POC (constraint 1),
scheduled as a step 2 deliverable with the live tap capture.
