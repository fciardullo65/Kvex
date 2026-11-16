# Phase 3 architecture proposal

Status: proposal, pending review. No engine code is written.
Companions: `README.md` (Phase 1 investigation), `baseline-results.md` (Phase 2 data).

Goal (restated): largest practical context at the highest practical speed, on 64 GB RAM +
RTX 4060 Ti 16 GB + RTX 3060 12 GB, model on USB SSD. The engine must be generic
(any GGUF MoE + PLE arch), additive, flag-gated, and byte-identical to baseline when off.

---

## 1. Source verification of the PLE / Engram mechanism

Verified in source (branch `feature/expert-stream`, commit `c6a1d7670`), not assumed:

### 1.1 Model metadata (GGUF, verified with the local gguf-py dump)

- arch `qwen4exp`, 48 blocks, ctx 262144, embd 2560, vocab 248320
- attention: 24 heads, GQA 2 KV heads, key_length = value_length = 256
  -> 2 KB/token/layer in f16; 12 full-attention layers (i%4==3) -> 24 KB/token
- SSM: conv_kernel 4, state_size 128, group_count 16, inner_size 6144; 36 recurrent layers
- MoE: 512 experts, top-10, expert FFN 640
- PLE: layers [1] only, ngram_size 3, heads_per_ngram 8 -> 16 rows/token,
  conv_kernel 4, eos 248044, embedding_length_per_layer_input 160,
  layer_multipliers [23703573157769, 20109073645365, 8052911324071],
  16 head buckets of ~20,000,0xx rows each
- table `per_layer_token_embd.weight` [160, 320001536] IQ4_NL = 28.80 GB,
  90 B/row, in shard 2 at offset 528,499,744

### 1.2 Row computation (src/models/qwen4exp.cpp:1323, `set_input`)

Host-side, per token, window of `ngram_size` (3) tokens:

    ctx[0] = current token (or the image token id for embd positions)
    ctx[s] = predecessor s positions back, from the attention KV cells (ext.tok),
             via llama_kv_cache::get_prev_tokens (llama-kv-cache.cpp:2300)
             (apply_ubatch already stored this ubatch, so it counts too)
    an EOS in the window resets everything at or before it; a missing
    predecessor (before sequence start) reads as EOS

    for n in 2..3:
        mixed = ctx[0]*mult[0] ^ ctx[1]*mult[1] ^ ... ^ ctx[n-1]*mult[n-1]   (uint64)
        for each of the 8 heads of bucket n:
            row = mixed % head_vocab_sizes[h] + head_offsets[h]

Pure function of (token window, hparams). Deterministic, no state beyond the token window.
This is the function the engine duplicates for lookahead (section 4.4).

### 1.3 Access path (verified)

1. `llm_graph_input_qwen4exp_ple::set_input(ubatch)` runs on the caller thread of
   `llama_decode` (via `llama_context::process_ubatch`, llama-context.cpp:1621),
   before the graph compute. It computes `idx[]` (I32, 16 x n_tokens), then:
   - `llama_prefetch_rows(ple, idx, n)` (llama-impl.cpp:22) ->
     `llama_prefetch` (llama-mmap.cpp:837) -> Windows `PrefetchVirtualMemory`
     (best-effort, non-blocking, no completion signal, no wait). The gap between this
     call and the actual read is a few ms, so on a cold page the fault still happens
     synchronously below.
   - `ggml_backend_tensor_set(rows, idx, ...)` (I32 buffer, trivial size)
2. Graph: `build_inp_ple` (qwen4exp.cpp:1452) does
   `ggml_get_rows(table, rows)` then reshape to [2560, T]. The table is a host buffer
   (`TENSOR_READ_LAZY`, qwen4exp.cpp:217), so the `get_rows` op runs on the CPU backend,
   in the CPU split, on the caller thread. First touch of a 4 KB page = synchronous
   disk read (0.18 ms cold, USB SSD) x up to 16 pages per token, serial.
3. `emb` goes H2D (10 KB/token, trivial) into block 1: LoRA key/value, grouped rmsnorm,
   signed-sqrt sigmoid gate, dilated depthwise conv (kernel 4, dilation 3) whose history
   lives per sequence in the recurrent cache (`get_p_l(1)`), injection into the hidden.

Consequences:
- PLE is a graph input of block 1 (built before layer 0 computes): its read latency is
  on the critical path of every token.
- The index buffer is already computed host-side in `set_input`: a RAM row bank
  (approach B) needs no graph topology change at all (section 4.3).
- The only existing hook is the best-effort prefetch call in `set_input`. Decode
  lookahead (rows of token t+1 after sampling t) needs a new hook (section 4.4).

### 1.4 MoE cache path (for the shared scheduler design, verified)

- `ggml_backend_sched_set_copy_callback(sched, sched_copy_experts, ...)`
  (llama-context.cpp:766). The callback runs per split, at scheduling time, before the
  split computes.
- `llama_moe_cache::copy` (llama-moe-cache.cpp:532): reads selected expert ids
  (`get_async` + `synchronize`), plans the SLRU, uploads misses with
  `ggml_backend_tensor_set_async(backend, bank, w->data + ...)`. `w->data` is the mmap:
  the driver stages the source in an internal pinned buffer on the calling (scheduler)
  thread, page faults included. Copies serialize on the backend compute stream.
- This is where the expert pool + dedicated copy stream will plug in (step 3).

---

## 2. Phase 2 measurements: analysis

Full data: `baseline-results.md` (definitive run 20261116_125723). The load-bearing
numbers, plus three derivations this proposal relies on:

### 2.1 The COLD prompt decomposes exactly into expert disk time

COLD p1 prompt (301 tokens, one ubatch, b=512): 146.5 s measured.

    all 512 experts x 48 layers = 59.5 GB from disk @ 467 MB/s = 127.0 s
    PLE: 301 x 16 rows x 4 KB pages = 19 MB @ 467 MB/s  =   0.04 s
    WARM prompt (same compute, page-cache resident)              =  19.3 s

    127.0 + 0.04 + ~19 (compute overlap residual) ~= 146.5 s  (matches)

So the COLD first-touch storm is ~87% expert weight disk traffic, ~0.03% PLE.
Honest consequence: PLE is NOT the dominant COLD cost. Its value is elsewhere
(section 5): steady-state decode under memory pressure (the 49 GB resident set
actively evicts PLE pages; OS free dips to 2.6 GB), long-context prefill traffic
(section 2.3), and latency determinism. The COLD gen tail (5.5 vs 12.6 t/s) is the
9-13% expert miss stream reading ~100 MB/token from disk - that is the expert pool's
target (step 3), as you ordered: PLE first, expert misses after.

### 2.2 The baseline VRAM was already at the ceiling

Exit breakdown (125723), both GPUs end at 0 MiB free:

    total VRAM                28666 MiB
    fixed, non-cache:          7952 MiB  (model 4459 + compute 1499 + unaccounted 1994)
    MoE cache (L1)           20470 MiB
    KV headroom                 244 MiB  (= 28666 - 7952 - 20470)

KV measured at ctx 8192: 243 MiB (both GPUs) -> 24 KB/token + ~50 MiB/sequence
constant (36 SSM layers x 1.57 MB state + conv + PLE conv history). The baseline
8192 context consumed 243 of the 244 MiB of headroom.

=> With the full 20 GB L1 cache, the maximum context with GPU-resident KV is ~8-10K.
Every longer context forces one of: (a) shrink the L1 cache to make room for KV, or
(b) move KV to host RAM using the existing Kvex Module B (`--kv-host-attn`,
`--kvex-comp-kv`, `--kvex-mat-streams` - untouched, per your instruction). This is
the central long-context trade-off, and it is measured, not assumed (section 6).

### 2.3 Prefill expert traffic is context-linear, cache-bypass-free

A 512-token ubatch selects 5120 experts across 512 -> effectively all experts per
layer. The MoE cache IS used for prompts (bypass rule `min(n_tok*n_used, 512) >
n_slots` is false at 512 < 4855), which is why 125723 shows ubatch>8 stats
(32.95% hit on p2_code): the cold cache fills during the prompt. But each ubatch still
moves 59.5 GB of expert bytes through mmap -> H2D, and the uploads serialize on the
compute stream (section 1.4). Per 512-token chunk that is ~1.5 s of PCIe + disk on a
cold page cache, regardless of context. PLE prefill traffic grows linearly with
context: 16 rows/token x ctx. At 256K: 4.19M row reads, worst case 16 GB of page
traffic (Zipfian dedup brings it down to ~4-8 GB), one-time per prefill.

### 2.4 Decode regime (2048 tokens)

94.05% cache hit, 13.1 t/s gen, 49.1 GB resident, OS free min 2.6 GB.
The miss tail (5.8% x 1.16 GB = ~67 MB/token) comes from SSD in COLD and from page
cache under pressure in WARM. PLE page faults under that same pressure: up to
16 x 4 KB, serial, on the critical path (~3-8 ms/token, section 5).

---

## 3. Memory budgets, short vs long context

### 3.1 VRAM per context (two variants)

KV(ctx) MiB ~= 50 + 0.0234 x ctx (measured slope, section 2.2).
Variant G (GPU KV): L1 cache shrinks to fit KV inside 28666 MiB.
Variant H (host KV, `--kv-host-attn`): L1 stays at 20470 MiB, KV lives in RAM.

    ctx     KV (MiB)   G: cache (MiB)   H: cache (MiB)   notes
    8192     238        20476 (full)     20470            baseline anchor
    16384    424        20281            20470
    32768    817        19897            20470
    65536   1584        19130            20470
    131072  3118        17596            20470
    262144  6185        14529            20470

Variant G keeps decode attention on VRAM (fast) but buys less L1 at long context
(94% hit at 20.5 GB -> expected ~91-92% at 14.2 GB, to be measured). Variant H keeps
the full L1 and pays the Module B streaming cost per attention pass (measured by the
existing work, re-validated by the matrix). The matrix (section 6) measures both at
64K/128K/256K and finds the crossover. Neither variant touches the KV/FA code.

### 3.2 RAM

    fixed process (non-evictable while running):
      host mmap resident (dense + experts + PLE, page cache, evictable):  ~20-49 GB variable
      KV host (variant H, 256K):                                          ~6.0 GB
    dynamic (engine, all capped, all start at 0):
      expert pinned pool (step 3):                                        0 .. --expert-pool-mib (cap)
      PLE bank (approach B, step 2):                                      0 .. --ple-bank-mib (cap, e.g. 2048)
    OS + apps:                                                             6-8 GB

The engine never pre-allocates. The budget controller (section 4.5) grows pinned
memory in 512 MB chunks only while OS free RAM stays above a floor, and shrinks it
when pressure returns. The 14 GB figure from Phase 1 becomes an upper bound for
experiments, not a starting allocation.

Note on double residency: a read into the pinned pool also fills the page cache
(same file). Net cost is controlled by a working-set trim after growth
(section 4.5): the process gives back file-backed pages it just made redundant; they
stay in the system cache, so re-faults are RAM-speed, not disk.

---

## 4. Architecture

### 4.1 Principles

- The existing MoE cache is preserved unchanged in this phase. No SLRU rewrite, no
  frequency-weighted eviction, unless step 3 measurements show the current policy
  leaving measurable time on the table. The 20470 MiB stays the total L1 budget.
- PLE first, expert pool second (your ordering).
- The model's `set_input` index buffer is the single source of truth. Engine
  predictions are pure performance hints: verified against it at ensure-time, and a
  mismatch degrades to baseline behavior, never to wrong rows.
- One I/O thread serves PLE and experts. No I/O on the scheduler thread after step 3.
- Every new component is behind a flag, default off, default off == byte-identical
  baseline (proven by golden texts + PPL + log diff at every step).

### 4.2 Components (all new files, minimal edits to existing ones)

    src/llama-stream.h / .cpp       the engine: I/O thread, priority queue, per-shard
                                    file handles, completion events, budget controller,
                                    PLE row provider registry, stats
    src/llama-context.cpp           engine create/teardown next to moe_cache; on_tokens
                                    hook at decode entry; on_sampled API; feed expert
                                    ids from the copy callback (step 3)
    src/models/qwen4exp.cpp         set_input seam: llama_prefetch_rows call becomes
                                    engine->ple_set_input() when enabled (same args);
                                    row provider registration
    src/models/gemma3n.cpp, gemma4.cpp, deepseek41.cpp  same seam (one line each,
                                    the hook already exists there)
    include/llama.h, src/llama-cparams.h   new flags
    common/arg.cpp, common/common.*  --ple-prefetch, --ple-bank-mib, --expert-pool-mib
    common decode loop + server slot loop   one call each: engine on_sampled hook

No changes to: ggml/, llama-graph.cpp, the KV/FA/Module B code, the MoE cache SLRU,
dense archs.

### 4.3 PLE subsystem: approach A and approach B

Both approaches share one seam: `set_input` already passes the exact row indices it
just computed. When the engine is enabled, that call becomes:

    engine->ple_set_input(table_tensor, idx[], n_rows, ubatch_pos[], seq_ids[])

    A off, B off : llama_prefetch_rows() as today (byte-identical)
    A on         : ensure_resident(): wait (bounded) for the async reads of exactly
                   these rows to have completed, then proceed. The get_rows op then
                   faults no page that was not already read.
    B on         : slot_map(): for each row, look up its bank slot; rows not in the
                   bank get a slot, a fill is queued, and we wait for the fill
                   (bounded). idx[i] is rewritten to the slot in place (get_rows reads
                   the bank view instead of the lazy table - build_inp_ple swaps the
                   source tensor; topology unchanged). Then proceed.

Approach A (page-cache residency + async prefetch):
- The I/O thread reads each needed 4 KB page range via its own per-shard file handle
  (Windows: CreateFile + ReadFile with OVERLAPPED; the normal file cache is shared
  with the mmap, so a plain read makes the mmap page resident).
- No graph change, no new tensor, no slot map. Residency = the OS page cache.
- Weakness: the OS can evict PLE pages under memory pressure (it already does:
  49 GB resident, OS free 2.6 GB in regime) - the guarantee is "read early", not
  "kept".

Approach B (dedicated RAM row bank + slot mapping):
- Bank: n_slots x 90 B, VirtualAlloc committed + touched, VirtualLock best-effort
  (private pages: under pressure they pagefile, never corrupt). n_slots =
  --ple-bank-mib / 90 B (2048 MiB -> 22.2M rows = 7% of the table; 512 MiB -> 5.5M).
- Slot assignment: open-addressing hash row -> slot; eviction victim = lowest
  frequency from a count-min sketch with exponential decay (not LRU; frequency is
  what the Zipfian n-gram distribution actually has).
- Fills go through the shared I/O thread at P2/P3 priority.
- Strength: eviction-proof residency for the hot set; the bank hit rate is measurable
  and independent of the OS.
- Cost: a second copy of hot rows (page cache + bank); the budget controller keeps
  this bounded (section 4.5).

Decision rule (measured, step 2 vs 3): if A's PLE fault time under pressure is
< ~1-2 ms/token sustained and the page-cache eviction rate of PLE pages is low, A
suffices and B adds complexity for little. If pressure evictions dominate, B wins.
The matrix gives both numbers at identical bank/page budget (2 GB cap).

### 4.4 PLE prefetch pipeline and synchronization

Timeline (decode, single sequence), T = token index:

    sample T            on_sampled(seq, tok_T)
                        engine appends tok_T to the per-seq speculative history,
                        computes the 16 rows of T+1 (window [T, T-1, T-2] - all
                        known now) with the model's registered row provider,
                        enqueues the reads at P2.
    decode T+1 starts   on_tokens(batch) (ground truth):
                        the engine verifies its predicted history against the batch;
                        on mismatch it discards the stale prediction and re-plans
                        from the actual tokens (safe fallback, section 4.1).
                        Enqueues rows of every position of the batch at P0
                        (deadline: the get_rows of the ubatch containing them).
    set_input(ubatch)   model computes idx[] (unchanged code) ->
                        engine->ple_set_input: ensure() waits for the P0 completions
                        (normally already done during token T's compute),
                        slot-maps idx[] (B), tensor_set, compute proceeds fault-free.

- Lookahead depth: 1 token in decode (rows of T+1 issued while T computes, ~60-85 ms
  window; 16 x 4 KB cold = ~3-8 ms of I/O - fits with 10x margin). In prefill the
  whole prompt is known at on_tokens: rows for all positions are enqueued at once,
  ordered by position, so ubatch k+1 is being read while ubatch k computes. The only
  uncovered cost is the first ubatch (~32 MB, ~70 ms cold), which starts reading at
  decode entry - measured, and it is the only PLE disk hit of a cold prefill.
- Synchronization: one I/O thread, one priority queue, per-request completion event.
  ensure() waits on events with a deadline (max ~500 ms); on timeout it proceeds and
  logs (the get_rows faults, exactly today's behavior - bounded, never wrong).
  No lock is held across the wait: the queue, the frequency table and the slot table
  are guarded by one mutex, taken only for microsecond operations.
- Multi-sequence: history is per seq_id; on_tokens carries per-position seq ids; the
  existing assert (PLE rejects tokens shared by multiple sequences) stays.
- EOS: the provider resets the window exactly as set_input does (verified section 1.2).
- Speculative decoding: on_sampled predictions are speculative by nature; on_tokens
  is ground truth. A rejected draft wastes a prefetch (16 x 4 KB), never a row.
- Rollback: same - the history only commits in on_tokens, which reflects what the
  model actually consumes.
- The row provider is registered by the model (qwen4exp: a closure over hparams
  replicating section 1.2; ~20 lines). The engine stays arch-agnostic; gemma3n/4 and
  deepseek41 engram register their own.

### 4.5 Shared I/O scheduler and dynamic RAM budget

One thread, one priority queue (per-shard handles, OVERLAPPED reads, coalescing of
adjacent ranges within a 64 KB gap, sorted by offset):

    P0  PLE rows of the current ubatch        deadline: its get_rows
    P1  expert misses of the current split    deadline: its mul_mat_id (step 3;
                                              rare: only pool misses, falls back to
                                              the mmap path like today)
    P2  PLE rows of the next token            lookahead
    P3  expert selection of the current token as hint for the next (step 3)
    P4  warm fills of pool/bank from the frequency table (background)

The expert side (step 3) plugs into `sched_copy_experts`: misses no longer
`set_async` from the mmap on the scheduler thread; they become pool fills (P1/P3)
and, once resident, a `set_async` from the pinned pool on a dedicated copy stream,
event-ordered with the compute stream. The ids read in the existing callback feed
the P3 hint. The mmap path remains the fallback whenever the pool is off, full, or
the fill is still in flight at copy time.

Budget controller (new, inside the engine, 1 Hz):

    inputs : OS free RAM + standby (GlobalMemoryStatusEx), page-cache pressure
             (delta of process working set), I/O queue depth and per-class latency,
             pool/bank hit rates
    policy : pinned allocations grow in 512 MB chunks, only while
                 OS free > max(6 GB, 12% of physical)
             and the class hit rate justifies it (miss rate > threshold with a
             saturated queue).
             growth is followed by a working-set trim (SetProcessWorkingSetSize)
             of the now-redundant file-backed pages, so net RAM cost ~= the
             chunk size, not chunk + page cache.
             shrink: drop the newest chunk when OS free < floor or an allocation
             fails; the bank releases slots to the page cache before the pool does
             (the bank's data is re-fillable from disk, the pool's pinned pages are
             the scarcer resource).
    caps   : --expert-pool-mib, --ple-bank-mib (both default 0 = off). The 14 GB and
             2 GB figures are experimental upper bounds only.

No cache can starve the OS: the floor is checked before every growth, and the trim
makes growth roughly RAM-neutral for the evicted page-cache pages (they move to the
system standby list, re-fault at RAM speed).

### 4.6 CLI surface

    --ple-prefetch        enable approach A (off)
    --ple-bank-mib N      approach B cap in MiB, 0 = off (e.g. 2048)
    --expert-pool-mib N   step 3: pinned expert pool cap, 0 = off
                          (dynamic growth within the cap, section 4.5)
    (existing) --moe-cache-mib stays the total L1 budget, untouched

Defaults all off => baseline. The engine is created only for models that have
host-resident experts or a PLE table; dense models and all-in-VRAM configs never
see it.

### 4.7 Correctness invariants (checked, not assumed)

1. No slot map -1 (or unfilled row) reaches get_rows/mul_mat_id: ensure() guarantees
   residency/fill before compute; timeout falls back to the synchronous fault path,
   never to a substitute row. No silent substitution, per your requirement.
2. The model's idx[] is authoritative (section 4.1). Engine predictions are verified
   at ensure-time (debug assert + sampled release check, mismatch logged and
   re-planned).
3. Stream ordering (step 3): copy-stream event precedes the matmul that reads the
   slot; the existing slot-map update order is preserved.
4. Determinism: the engine moves bytes, never math. Golden texts (3 x 256 tokens,
   temp 0, seed 42) + PPL 3.4107 +/- 0.46345 must match exactly with every
   combination of flags off, and with flags on (the engine must not perturb
   numerics: same rows, same experts, same order of GPU ops).
5. Rollback: every step is a separate commit on `feature/expert-stream`; flag off
   restores baseline; the baseline build (`build-baseline`) stays for A/B runs.

---

## 5. Expected gains and their assumptions

Honest estimates, each tagged with the measurement that will confirm or kill it.

    item                              expected effect                          assumption to verify
    PLE A (decode, under pressure)    -3..-8 ms/token (8-13% of a 60-85 ms   page-cache evictions of PLE pages are
                                      token) in the pressured regime; ~0      actually happening (regime OS free
                                      when healthy. COLD gen: ~1.5-3%         2.6 GB says yes; measured via PLE
                                      (2.9 ms of 180 ms).                     fault-time instrumentation, step 1)
    PLE A (cold prefill)              first ubatch ~70 ms; the rest of the   467 MB/s holds for 4 KB random reads
                                      prompt's PLE traffic hidden behind     pipelined (QD16); measured in step 1
                                      ubatch compute. At 256K removes up to  via the I/O thread stats
                                      ~15-25 s of unhidden disk time.
    PLE B (2 GB cap)                  eviction-proof hot set: 22.2M rows =   Zipfian n-gram distribution: the
                                      7% of the table should cover ~95-99%   distinct-row count per session
                                      of distinct rows in natural text       (step 1 stats) bounds this directly
    expert pool (step 3, decode)      COLD gen 5.5 -> ~10-14 t/s if 50-80%   overlap of top-10 selections between
                                      of the miss tail re-selects experts    consecutive tokens; measured by
                                      selected in the previous token         instrumenting the existing id read
                                      (typical for continuous text); the     in the copy callback (step 3)
                                      remainder stays on the mmap fallback
    expert pool (step 3, prefill)     per-ubatch H2D upload overlapped with  the copy stream actually overlaps on
                                      compute: WARM prompt 15-16 t/s ->      this hardware with 2 GPUs (no
                                      ~18-22 t/s expected, if the upload is  cross-device ordering pitfalls)
                                      the bottleneck (the matrix, step 0,
                                      will show whether it is)
    long context                      the matrix (step 0) quantifies the      KV per token (24 KB, measured),
                                      G vs H crossover; no gain claim here -  sparse attention (top_k 2048) bounds
                                      it is a measurement step               the attention growth with ctx
    steady-state RAM                  pinned growth is RAM-neutral via the   the trim behavior on Windows
                                      working-set trim (section 4.5)         (measured in step 3 RAM profiles)

Nothing above promises a number; each is falsifiable at its step.

---

## 6. Long-context benchmark matrix (step 0, before any engine code)

### 6.1 Prompt

One long document, >= 262144 tokens (a public-domain text of ~1.1 MB, downloaded
once; repetition of the short prompts is rejected - it destroys the n-gram locality
we are trying to measure). Each row uses the prefix of length (ctx - 256).
Generation: 256 tokens, temp 0, seed 42, top_k 20 / top_p 0.95 (model defaults) or
the existing batch params - fixed across all rows.

### 6.2 Rows

    ctx      variant G (GPU KV, cache per 3.1)   variant H (--kv-host-attn, full cache)
    8192     anchor row (= baseline config)      -
    16384    G                                     -
    32768    G                                     -
    65536    G                                     H
    131072   G                                     H
    262144   G                                     H

Each row runs twice in sequence (COLD, then WARM, same process generation) so the
page-cache effect is visible within the row; the sampler records OS free at row
start and the disk bytes actually read (below), which makes the COLD/WARM label
measurable instead of assumed.

Plus one correctness anchor: the short 301-token p1 prompt at -c 8192 (256 gen
tokens) must reproduce the golden text exactly (the prompt fits, the KV outside the
prompt is empty, so the math is identical to the baseline run).

### 6.3 Measured per row

    from logs (-lv 4):      prompt t/s, TTFT, gen t/s, total gen time, MoE cache
                            hit/miss (ubatch <= 8 and > 8), exit memory breakdown
                            (KV + cache per GPU), PLE row stats (step 0 adds:
                            distinct rows per run, per-ubatch row count - a log
                            line in set_input, -lv 4 gated)
    from the sampler:       process WS peak, OS free min, and NEW: physical-disk
                            read bytes integrated at 1 Hz (Get-Counter
                            '\PhysicalDisk(D:)\Disk Read Bytes/sec' - captures
                            mmap fault reads, which GetProcessIoCounters misses)
    nvidia-smi:             per-GPU used/free at row start and end
    disk truth:             the integrated disk bytes split the row's traffic into
                            page-cache vs SSD automatically (bytes read == 0 within
                            tolerance => fully page-cache served)

### 6.4 Expected runtime

9 rows x 2 passes x (prompt 30-150 s + gen 256/10-20 s) + load ~5 s => ~3-5 h.
The batch is a new file (`run_matrix.bat`), the existing `run_baseline.bat` is
untouched. The per-ctx `--moe-cache-mib` for variant G is computed by the batch
from the 3.1 formula (logged per row).

---

## 7. Incremental steps (each independently testable and reversible)

    step 0  matrix + instrumentation (no engine, no behavior change)
            build: baseline source + the step-0 log line + the extended sampler
            batch: run_matrix.bat, the long prompt, the golden@8192 anchor
            deliverable: the context-speed frontier, KV/VRAM/RAM/disk per row,
            PLE row distribution. You review this before any engine code.

    step 1  I/O scheduler core + PLE approach A
            code: llama-stream.{h,cpp}, the decode-entry + sampled hooks, the
            set_input seam (qwen4exp + the other 3 archs), --ple-prefetch
            test: golden + PPL with flag off AND on; unit test: engine rows ==
            model set_input rows over a fixed token stream; A vs baseline:
            COLD/WARM gen t/s, first-touch time, PLE fault time, RAM profile.

    step 2  PLE approach B (bank)
            code: bank + slot table + count-min eviction, --ple-bank-mib
            test: same as step 1 + bank hit rate vs A's page-fault rate at equal
            2 GB caps, and at 512 MB. Decision: A, B, or both (A's prefetch +
            B's residency compose cleanly).

    step 3  expert pinned pool + copy-stream overlap + next-token hints
            code: pool growth/trim in the budget controller, sched_copy_experts
            fallback path, P3 hints from the existing id read, --expert-pool-mib
            test: golden + PPL; COLD gen, prefill t/s at 8K/32K/128K, RAM
            profiles at pool caps 0/2/4/8/14 GB (the sweep that replaces the
            unvalidated 14 GB), expert selection overlap measurement.

    step 4  combined tuning + final matrix
            re-run the step 0 matrix with the winning flags; headline table
            before/after per row; the long-context operating point (G vs H,
            pool size, bank size) documented for operation.

Each step: one commit (with your approval), flag off == baseline proven by
golden + PPL + log diff, revert = `git revert` or the flag.

---

## 8. Decisions (approved 2026-11-16, supersede the open questions above)

1. Two corpora, statistics kept separate (never combined):
   - primary, natural language: one public-domain book/collection, >= 256K tokens,
     fixed file, tokenized with the model's own tokenizer (tools/tokenize) - used
     for the complete context matrix;
   - secondary, source code: a fixed public repo snapshot (tag pinned), files
     concatenated in sorted path order - used for PLE working-set and access
     pattern rows at 32K/128K/256K only.
2. Three KV variants, in controlled order (plain host KV baseline before the
   optimized one):
   - G: GPU KV (existing implementation);
   - H: --kv-host-attn (plain, Kvex Module B, default block size);
   - HO: --kv-host-attn --kvex-comp-kv --kvex-mat-streams 1 (Kvex optimized).
   No modification of the KV/FA code in this phase.
3. Generation: 256 tokens for all rows; additionally 512-token generations at
   64K/128K/256K to sample the decode operating regime. Recorded per row: TTFT,
   average decode t/s, decode speed over time (streamed chunk arrival times),
   total generation time.
4. RAM floor: max(6 GB, 12% of physical), CLI-configurable when the engine is
   built; Windows available-memory based (not nominal free); pinned growth
   incremental and reversible. 14 GB stays an experimental upper bound.
5. Ordering: Step 0 (this matrix) only, before any engine code.
6. Additional measurement requirements:
   - A: test as close to 262144 as the configuration permits; report the best
     practical (ctx, prompt speed, decode speed, VRAM, RAM) combination.
   - B: per row record the actual KV size, actual MoE cache allocation, free
     memory; any cache-size difference between rows must be explicit.
   - C: cold/warm/steady-state separated; coldness established from physical
     disk read bytes (the sampler integrates '\PhysicalDisk(*)\Disk Read
     Bytes/sec' at 1 Hz), never inferred.
   - D: the 8K G anchor row (short 301-token p1 prompt, 256 gen, baseline
     config) must reproduce the golden text exactly; a mismatch aborts the
     campaign. PPL 3.4107 +/- 0.46345 stays the reference but is not taken as
     per-configuration validation: each row additionally verifies determinism
     by comparing the COLD-pass and WARM-pass generated texts (same config,
     same prompt - they must be identical; a difference means a stale or
     mis-mapped weight).
   - E: per context length, quantify the speed effect of: reduced MoE cache
     (G rows carry the per-ctx cache of section 3.1), KV on host (H/HO vs G),
     Kvex compression + mat-streams (HO vs H), RAM residency (disk bytes).
