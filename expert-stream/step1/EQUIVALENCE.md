# Step 1: Head 184 standalone equivalence report

Replays the recorded input captures through the GGML head and compares against
the PyTorch reference produced by `gen_reference.py`.

## Setup

- Model: head 184 (route drafter), 3 layers, d=512, n_heads=8, d_ff=2048,
  VB=16384, DIM=2560 (5 taps), NSTATS=240, NKEYS=24576 (48 layers x 512
  experts), gamma=4, 98,304-logit output (see `reference/ref_meta.json`).
- Capture set: 256 rows; each row has the 5 activation taps (DIM=2560, f32),
  the 240 statistics (f32), and the prev/current token ids. Files under
  `reference/`: `in_taps.bin`, `in_stats.bin`, `in_ids.bin`, `ref_logits.bin`,
  `ref_top24.bin`, `ref_top24_scores.bin`, `ref_meta.json`.
- Compared: the full 98,304 logits per row, and the per-layer top-24 expert
  index sets (position 0, 48 layers x 24).
- Tolerance (section 19 step 1 acceptance): CPU tight (1e-3); GPU per backend,
  documented here.

## Result: CPU (full f32)

- max abs logit diff: 4.1e-05 (worst row 118)
- rows with max abs > 1e-3: 0
- top-24: 48/48 full-set layers per row (minimum), 0 set mismatches
- max score diff at ref indices: 1.4e-05
- Gate: PASS (exit 0)

## Result: GPU / CUDA (RTX 4060 Ti, cc 8.9)

- max abs logit diff: 5.7e-02 (worst row 101)
- rows with max abs > 1e-1: 0
- top-24: 148 rows have at least one layer set mismatch; in every mismatched
  layer the reference 24th/25th boundary gap is at the tolerance level (max
  boundary gap 1.3e-02), so each mismatch is explained by a tolerance-level
  logit difference. Rows with an unexplained mismatch: 0.
- Gate: PASS (exit 0), with the documented CUDA tolerance below.

## CUDA tolerance: 1e-1 (TF32)

The GPU difference is not an export or graph defect: the CPU path (full f32)
matches the reference at 4e-05, which validates the export and the graph. The
extra GPU error comes from f32 GEMMs running in TF32:

- the cuBLAS handle is created with `CUBLAS_TF32_TENSOR_OP_MATH`
  (`ggml-cuda.cu:1544`, unconditional);
- the head's GEMMs are small-batch f32 (batch dimension 1..7), which the
  dispatcher routes to cuBLAS rather than the full-precision custom kernel
  (`ggml-cuda.cu:2126-2166`);
- TF32 has a 10-bit mantissa, giving ~1e-2..1e-1 logit error, consistent with
  the observed 5.7e-02.

A real defect (wrong weights, wrong op, mis-routed backend) would produce
errors orders of magnitude larger, and/or top-24 set mismatches with boundary
gaps far above the tolerance. The harness gate catches both: it fails if any
row's max abs diff exceeds the backend tolerance, or if any set mismatch has a
reference boundary gap above the tolerance (an unexplained mismatch).

Note for the production path: a head loaded as f32 on the CUDA backend selects
experts at TF32 precision. All observed set differences here sit at the
tolerance level, so the selection is stable within that tolerance.

## How to reproduce

Build (links the pre-built shared ggml libs; no production changes):

    cmake -S expert-stream/step1 -B expert-stream/step1/build
    cmake --build expert-stream/step1/build --config Release

Run (from `expert-stream/step1`, defaults to `head184.gguf` + `reference/`):

    .\build\Release\head184_replay.exe            # CPU
    .\build\Release\head184_replay.exe --gpu 0    # CUDA device 0

Exit code 0 = pass, 2 = fail. Flags: `--model <gguf>`, `--ref <dir>`,
`--gpu [dev]`, `--n <rows>`, `--threads <n>`.

## Files

- `export_head184.py`: offline GGUF export of the checkpoint (`head184.gguf`).
- `gen_reference.py`: PyTorch reference (the `reference/` binaries).
- `check_layout.py`: numeric bisection (ggml layout vs PyTorch, per layer).
- `head184_replay.cpp`: standalone replay harness (CPU + GPU).
- `head184.gguf`: exported model (66 tensors, 134 MB, f32).
