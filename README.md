# Kvex

> Optimizing local LLM inference through persistent KV cache, intelligent memory tiering,
> GPU streaming, and efficient resource utilization. Making powerful AI accessible to
> everyone. Local AI for everybody.

Kvex is a derivative of [llama.cpp](https://github.com/ggml-org/llama.cpp) that adds
**hierarchical KV memory**. It lets the context window grow beyond the total VRAM of the
GPU by tiering the KV cache across **GPU -> RAM -> SSD**, with no token dropping. Attention
over the host-resident history is computed by a streaming CUDA pipeline.

All added features are **opt-in**. With every feature disabled, Kvex behaves identically to
the base llama.cpp commit it is forked from.

## What this fork adds

### Module A - Persistent prefix cache (server) - implemented

A server-side persistent KV prefix cache so that a shared prompt prefix is computed once and
reused across requests:

- Deterministic **model fingerprinting** (SHA-256 based identity) so cached KV is only ever
  reused for the exact model it was computed from.
- An on-disk **LKV1** binary format with CRC32 integrity checks.
- Four strategic save points in the `llama-server` lifecycle, including pure-prompt
  persistence at the end-of-prefill transition.
- Byte-identical restoration verified across 139 model architectures and a
  production-scale hybrid model.

Enable it with:

```sh
llama-server -m model.gguf --kv-prefix-cache-dir ./kv-prefix-cache
```

### Module B - Host KV streaming attention - in development

A host-resident KV streaming attention pipeline for contexts larger than total VRAM:

- KV history lives in pinned host RAM (with optional SSD spill); only small blocks are
  streamed to VRAM on demand.
- Full causal attention with online softmax, no token dropping.
- A standalone proof-of-concept has validated the approach numerically and
  performance-wise, with measured speedups of ~4x-10x for speculative-decode candidate
  batches versus serial re-streaming.

Design and findings (in Italian): [docs/MODULO_B_SPEC.md](docs/MODULO_B_SPEC.md),
[docs/MODULO_B_FINDINGS.md](docs/MODULO_B_FINDINGS.md). The core integration (a thin
dispatch op plus an application-side streaming manager) is in progress.

## Building

Kvex builds like llama.cpp. See [docs/build.md](docs/build.md).

```sh
cmake -B build -G Ninja
cmake --build build --config Release -j
```

## Relationship to llama.cpp

Kvex is a fork of llama.cpp and tracks upstream as its base (the `upstream` remote).
All changes are additive and opt-in.

## License

MIT. See [LICENSE](LICENSE). Kvex is a derivative of
[llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT licensed).
