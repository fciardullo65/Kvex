# Dynamic Expert List per Layer - what blocks it and the simplest path

Status: analysis report, no code. Branch target: a new branch off
`feature/expert-stream` (additive, does not touch the baseline path of other
models). Evidence below cites file:line in the current tree.

## 1. The ask

The MoE experts of one layer should live in a DYNAMIC LIST where you can
ADD / REMOVE / REPLACE with elementary operations, instead of the structure the
baseline forces. This report states (a) what already exists, (b) what actually
blocks a clean dynamic list in the baseline integration, (c) the simplest way
to remove the limit without breaking other components or models.

## 2. What already exists: the region IS a dynamic list

`moe_vram::region` (src/llama-moe-vram.h:51-138) is already a per-layer dynamic
row list with the elementary operations:

- ADD:    `row_alloc(key)`            (llama-moe-vram.h:79)  grow on demand
- REMOVE: `row_free(key)`             (llama-moe-vram.h:83)  mark a hole
- REPLACE:`row_rebind(r, key)`        (llama-moe-vram.h:117) swap the key, no realloc
- BULK:   `reserve(n_rows)`           (llama-moe-vram.h:102) block fill, one alloc
- SHRINK: `trim()` / `compact()`      (llama-moe-vram.h:87,96) return tail VRAM
- LOOKUP: `row_of(key)`, `key_at(r)`, `row_ptr(key)` (llama-moe-vram.h:104-112)

Bookkeeping is `row_key_` (row -> key, UINT32_MAX = free) (llama-moe-vram.h:135).
Rows are uniform (same `stride_`, 256-aligned), no size class, no fixed size.

So the DATA STRUCTURE the user wants already exists. The obstacle is not the
list; it is everything wrapped around it. This report is about the wrapper.

## 3. The kernel contract (the hard limit, and why it is already met)

`ggml_mul_mat_id` lowers to `mm_ids_helper` (ggml/src/ggml-cuda/mmid.cu:33-128).
The kernel takes `ids` and, for each expert axis slot `e` in [0, n_experts),
computes `expert_bounds[e]` (how many tokens go to experts with a lower index)
and reads `src0` at that offset (mmid.cu:101-127).

Two facts matter:

1. `n_experts` is the VIEW's expert axis (`ne[2]`), NOT the model's `n_expert`.
   The ids are indices into the view's expert axis. They are NOT required to be
   dense model-expert ids. The tier engine already exploits this: dispatch
   writes `ids = tier->vram_row(il, key)` (the region ROW index) for a resident
   expert, and `ids = r` (the rank's zero row) for a miss
   (src/llama-moe-stream.cpp:1483-1489).

2. The view is `[ne0, ne1, n_rows]` with `nb[2] = slab_bytes` (uniform stride)
   (src/llama-moe-stream.cpp:896-903). When the region grows/shrinks, the view
   is re-pointed: `ne[2] = new_n_rows`, new base (src/llama-moe-stream.cpp:1152-1188).

Conclusion: the kernel contract is ALREADY compatible with a dynamic list. The
ids are positional (row indices), the view tracks `n_rows`, and the graph is
rebuilt every layer call so the shape change is absorbed. No kernel change is
needed to have a dynamic list. This is the key finding: the limit is NOT in the
kernel.

## 4. What actually blocks a CLEAN dynamic list

The list exists and the kernel accepts it. What prevents a clean, simple
dynamic-list design is the wrapper, in four parts:

### 4.1 The list is bookkeeping only; data movement lives elsewhere

`region::row_rebind` only changes `row_key_[r]` (llama-moe-vram.cpp:144-147).
It does NOT copy the new expert's bytes into the row. The actual H2D/D2H
(promote/demote) is in the tier engine (`do_promote`, `do_block_fill`,
`reconcile_ram`, src/llama-moe-tier.cpp). So "replace" at the list level is a
key swap; the data move is external policy. A "clean" dynamic list must decide
whether the list owns the data move or not. Today they are split, and the split
is where the complexity (and the promote failure) lives.

### 4.2 Policy is entangled with the list

The decisions of WHEN to add/remove/replace are in `select_vram_set` (fair-share
budget slice, src/llama-moe-tier.cpp:272-357), `reconcile` / `reconcile_ram`
(promote/demote, src/llama-moe-tier.cpp:440-612), and the budget accounting
(src/llama-moe-stream.cpp:1417-1462). This is the layer that produced the
region_full / promote-1% problem (CHECKPOINT.md section 10). The list itself is
fine; the policy on top of it is the fragile part.

### 4.3 The per-rank zero rows (min_rows = k)

`min_rows_cb` returns `g.n_expert_used` = k (src/llama-moe-stream.cpp:1064-1071).
Rows 0..k-1 are zero rows: a missing expert's rank r maps to row r, contributing
an exact zero, and the pair is recomputed on the CPU (the `missing` list,
src/llama-moe-stream.cpp:1487-1488, 1800-1806). Reason: the ids-mm dedup kernel
requires each (row, token) pair referenced by at most one slot; a shared single
zero row would break that (llama-moe-vram.h:12-15).

Cost: k dead rows per layer (k=10, each `slab_bytes`), plus the conceptual
complexity of "the list is k zero rows + expert rows". This is a kernel-driven
workaround, not a property of a dynamic list. It is the most visible blemish.

### 4.4 The base is not stable (relocation on grow)

`row_alloc` can trigger `relocate` (src/llama-moe-vram.cpp:169-182), which
allocates a new buffer, copies the prefix, frees the old one, gated by
`can_relocate` (no in-flight DMA/kernel) (llama-moe-vram.cpp:54-69). The view
must be re-pointed after a move (repoint_views). So the list's backing storage
moves; a "stable pointer" list is not what we have. Growth is dynamic but the
base is not.

## 5. Baseline integration points (what is shared, what is isolated)

- ISOLATED (expert-stream only, safe to change on a branch):
  `llama-moe-stream.cpp`, `llama-moe-tier.cpp`, `llama-moe-vram.cpp`,
  `llama-moe-score.h`, the region/view/dispatch path. These do not affect the
  baseline MoE path of other models.

- SHARED (touch with care):
  - `GGML_OP_MOE_FILL` + the fill registry (src/llama-moe-cache.cpp:20-68): the
    dispatch op shared by the S2 cache and the streaming engine. Any change to
    the op signature or the registry affects both.
  - `ggml_mul_mat_id` / `mm_ids_helper` (ggml/src/ggml-cuda/mmid.cu): the kernel
    contract. Section 3 shows NO kernel change is needed, so this stays untouched.
  - `build_lora_mm_id` (src/llama-graph.cpp:1680-1730): the baseline MoE graph
    build. The tier engine builds its OWN view + ids and does not go through
    `moe_cache->get_experts`, so the baseline path is not modified by the tier
    engine. Keep it that way.

- The baseline's own dynamic structure: `llama_moe_cache` (slot map + SLRU,
  src/llama-moe-cache.cpp:72-205). It is an ALTERNATIVE dynamic-list design
  (fixed `n_slots` buffer + `slot_map[il][e]` expert->slot). The tier engine
  does NOT use it; it has its own `region`. Two parallel designs exist.

## 6. The simplest path (recommended)

Principle: do NOT invent a new list. The region already is one. Make it clean
by SEPARATING the list (bookkeeping) from the POLICY (when to move data), and
stabilize the base. All additive, on a branch.

### Step 1 - fix the list API as the single source of truth
Keep `region` as the dynamic list. Add the two operations that are implicit
today but not named, so the list reads as a real list:
- `contains(key)` / `row_of(key) > 0` already exists; expose it as `has(key)`.
- `replace(r, new_key, new_row_bytes)` if a replace must also move data, OR keep
  `row_rebind` (key swap) and document that the data move is the caller's job.
Recommendation: keep them separate (list = bookkeeping, move = caller). Do not
fold data movement into the list; that re-introduces the entanglement.

### Step 2 - extract the policy out of the list
Move `select_vram_set` / `reconcile` / budget accounting behind a thin policy
interface that CALLS the list operations. The policy decides "promote key K to
layer L" and then calls `region::row_alloc` / `row_free` / `row_rebind`. The
list stays policy-free and unit-testable (the existing tier tests,
expert-stream/tier/test_tier.cpp, 246 checks, already test the list with a mock
transport - keep that harness as the safety net).

### Step 3 - stabilize the base (kill the relocation in steady state)
Size the region ONCE with `reserve(n_rows)` (block fill) to the steady working
set, so steady-state add/remove/replace never calls `relocate`. Growth beyond
the reserved size is the only relocation left, and it is rare. This makes the
base stable, the view stable (no re-point in steady state), and the gate
(`can_relocate`) almost never blocks. This is the simplest way to get a
"stable-pointer" list without a fixed hard capacity: reserve covers the steady
set, relocation is the exception.

### Step 4 - reduce the zero-row blemish (optional, lower priority)
The k zero rows are kernel-driven (section 4.3). Two options, in order of
simplicity:
- (a) Keep them. k=10 rows/layer is small VRAM. Lowest risk. RECOMMENDED first.
- (b) Issue ids ONLY for resident pairs (the GPU group covers resident ranks;
      missing ranks are CPU-only). This removes the zero rows but changes the
      GPU group shape and the combine. Higher risk, touches the dispatch + the
      kernel call pattern. Defer until (a) is proven.

### Branch strategy
- New branch off `feature/expert-stream`, e.g. `feature/expert-list`.
- Additive: a policy wrapper + list API polish. No change to `mmid.cu`,
  `llama-graph.cpp` baseline path, or the `GGML_OP_MOE_FILL` signature.
- The tier tests (expert-stream/tier) are the regression gate: they must stay
  at 246/0. Any change that breaks them is rejected (this is how the two failed
  fixes of CHECKPOINT section 10 were caught).

## 7. What NOT to do

- Do NOT reuse `llama_moe_cache`'s slot map for the tier engine. It is built for
  the baseline MoE graph contract (`get_experts` + `get_slot_map`,
  src/llama-graph.cpp:1689-1691). Adapting the tier engine to it is more
  invasive and risks the baseline. The region is already a cleaner fit.
- Do NOT fold data movement (H2D/D2H) into the list. That re-creates the
  policy/list entanglement that caused the promote failure.
- Do NOT change the kernel (`mmid.cu`). Section 3 shows the contract already
  accepts a dynamic list. A kernel change would affect every model.
- Do NOT cap the target by current `n_rows` in `select_vram_set` (the naive fix
  of CHECKPOINT section 10): it deadlocks a fresh region and breaks the
  region_full safety net (tests 20-22). The policy extraction (Step 2) is the
  clean place to fix the policy, not a cap in the target.

## 8. Concrete next steps

1. Branch `feature/expert-list` off `feature/expert-stream`.
2. Polish the `region` API (Step 1): name the operations, keep bookkeeping/move
   split. Tier tests stay 246/0.
3. Extract the policy (Step 2): a thin wrapper that calls the list ops. The
   region_full / promote fix belongs HERE (in the policy), not in a target cap.
4. Stabilize the base (Step 3): `reserve` the steady working set at block fill.
5. Only if misses stay high: reduce the zero rows (Step 4b), with the dispatch +
   combine rework, behind the tier tests.

Each step is additive and gated by the tier tests, so the baseline path of other
models is never touched.