# S2 baseline snapshot (step 0 prerequisite)

Recorded: 2026-11-21
Branch: feature/expert-stream
HEAD: 90efe9052ee7179bc5f993b63dfac57a0dac445c

The S2 baseline is the working tree at the time of this snapshot:
HEAD + the uncommitted changes of `s2_uncommitted.patch` (47,978 B) +
the two untracked fill-op kernel sources listed below.

Untracked S2 sources (not in git):

    sha256: 77458623DE1D5750184A35C5A04892678F2421AF3CF1395469A64BEC67579F28
    300 B  ggml/src/ggml-cuda/moe-fill-thin.cuh

    sha256: 6090F7053312275E1E945ACD2CDC99DF586864941889530E2A36F452A36A03CA
    718 B  ggml/src/ggml-cuda/moe-fill-thin.cu

Existing builds:

    build:          Visual Studio 17 2022, llama-cli.exe 2026-11-12 21:41:57
    build-baseline: Visual Studio 17 2022, llama-cli.exe 2026-11-15 21:23:26

Baseline runs use `build` (the current working tree): one build serves
both baselines; without --moe-fill-op the S2 fill path is not in the
graph, so the run is upstream-compatible.

Run configurations (section 20.2 baselines 1-2):

- upstream-compatible (baseline 1): no KVEX MoE options:
    -ngl 99 -ncmoe 48 -lzm on -ctk q8_0 -ctv q8_0
    -c 8192 -b 512 -ub 512 --temp 0 --repeat-penalty 1.0 -s 42
  (no --moe-cache-mib, no --moe-fill-op, no --moe-stream)
- S2 (baseline 2): the same + --moe-cache-mib 20480 --moe-fill-op

Model: D:\models\unsloth-UD-IQ4_XS\Qwen3.8-Flash-Next-UD-IQ4_XS
(3 shards, 93.67 GB, spec section 10)
