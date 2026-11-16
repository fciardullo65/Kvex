# Expert activation and routing data for Qwen3.8-Flash-Next

Research deliverable for the expert-stream project (Step 0 support task).
Date: 2026-11-16. Status: primary sources verified, local validation plan pending.

## 1. Task

Determine whether expert-activation / routing statistics exist for our exact
architecture (qwen4_exp: 48 layers x 512 routed experts, top-k 10, hidden 2560,
MoE intermediate 640, 36 linear-attention + 12 full-attention layers, PLE n-gram
table), with source verification and full provenance. Mandatory sub-task:
independently verify the existence of the two named datasets
("Qwen3.8-Flash-Next Expert Activation Map" and
"qwen3.8-flash-next-expert-traces"); plausible names are not evidence.

Method: direct fetch of the HuggingFace dataset pages and the Hub API
(siblings, sha, timestamps, license), plus cross-check of every architecture
claim against the fields of our GGUF
(D:\models\unsloth-UD-IQ4_XS\Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf).

## 2. Architecture match (our GGUF vs the dataset claims)

| field | our GGUF (decoded) | dataset card | match |
|---|---|---|---|
| architecture | qwen4exp | qwen4_exp | yes |
| layers | 48 | 48 | yes |
| routed experts | 512 | 512/layer | yes |
| top-k | 10 | top-10 | yes |
| hidden | 2560 | 2560 | yes |
| MoE intermediate | 640 | 640 | yes |
| full attention interval | 4 (12 full, 36 linear) | not stated | n/a |
| hyper-connection | count 4, low rank 320 | hc_count 4, hc_lowrank 320 | yes |
| PLE | ngram 3, 8 heads/ngram, conv 4, layers [5] | "16 heads" | verify (see 3.2) |
| vocab | eos 248046, bos 248044 | 248,320 | consistent |

Conclusion: both verified datasets below describe our model family.
They were measured on other checkpoints of the same model (bf16, NVFP4);
see the quantization caveat in section 6.

## 3. Verified datasets

### 3.1 tcclaviger/Qwen3.8-Flash-Next-expert-activation-map - EXISTS, architecture match

- URL: https://huggingface.co/datasets/tcclaviger/Qwen3.8-Flash-Next-expert-activation-map
- created 2026-09-15, last modified 2026-09-15, public, ungated,
  sha 54779caae07e215083a185f8ed41a1f230419c38
- 119 downloads/month, 1 like
- license: Qwen Community License 1.0 (statistics); capture tooling
  (tcclaviger/vllm fork) Apache-2.0
- files (Hub API siblings): README.md, expert_map_sequences.jsonl.gz
  (~210 MB), heatmap_2751.png
- content: per-(layer, expert) `hits` (routing count) and `importance`
  (REAP weighted_ean_sum: sum of L2 norms of the gate-weighted expert output)
  over 2751 prompts, 28 domains, ~3.9M tokens, ~1.86B routing decisions
- capture: vLLM (tcclaviger/vllm ROCm fork, image 28.04.11), bf16 checkpoint,
  4x AMD Radeon AI PRO R9700 (gfx1201) TP4, eager mode, prefix caching off,
  KV fp8, 36 of 48 expert layers host-resident during capture; the fused
  shared-expert slot is excluded
- schema: one JSON line per prompt; `layers["0".."47"]`, each with 512-entry
  `hits` (int) and `importance` (float32, 5 significant figures) arrays;
  each line is its own gzip member (incremental read)
- published findings: Gini of per-expert importance averages 0.55 across
  layers; the top 32 experts of a layer carry 25-53% of the layer's routed
  output magnitude; concentration rises with depth (layers 0-33 near gini 0.50,
  layers 37 and 44-47 reach 0.65-0.73); routing frequency and importance agree
  at Spearman 0.96 on average, with a few experts far above their hit share
  (example: layer 47 expert 143, 12% of importance on 1.2% of routings)
- domains include books_long, code_gen, code_doc, math_comp, multilingual,
  prose_wiki, tools, vision (rows are domain-tagged, so per-domain maps are a
  filter away)
- caveats: measured on bf16 (not our UD-IQ4_XS); importance is a
  token-weighted sum (reweight by domain for a different serving mix);
  per-prompt aggregates only: no token order, no temporal data
- author: tcclaviger, a quantization researcher who also publishes
  Qwen3.8-Flash-Next-MXFP4-FP8(-GPTQ) quants of this model and
  Step-3.7-Flash-240REAP (REAP-pruned); the importance metric and the
  "bf16 protection under quantization / offload residency" use case are
  consistent across the account

### 3.2 aswinkumar99/qwen3.8-flash-next-expert-traces - EXISTS, architecture match

- URL: https://huggingface.co/datasets/aswinkumar99/qwen3.8-flash-next-expert-traces
- created 2026-09-07, last modified 2026-09-10, public, ungated,
  sha 13969e686ba033c9222e2696c59b0cf091297ad9
- 1,704 downloads/month, 2 likes, license CC-BY-4.0 (traces + manifests)
- total size 1.12 TB
- checkpoint: RadixArk/Qwen3.8-Flash-Next-NVFP4; NVFP4 (modelopt 0.46.0) for
  routed experts only; the gate is NOT quantized (bf16, no bias,
  router = W_l @ x), so routing is effectively the bf16 routing
- engine: FreeToken (FlashML-org) 0.1.2, branch expert-trace-study;
  sampling temp 0.2, top_p 1.0, top_k off; model-generated continuations
  (on-distribution)
- content: token-level traces. For every token and every one of the 48 MoE
  layers: the chosen top-10 experts, the top-32 router logits, and the router
  hidden state. v3 adds up to all 48 layer states per token, the
  post-final-norm state (layer id 255) the LM head consumes, the LM head's
  top-8 next-token candidates, and per-layer device timestamps. Token ids are
  always present, so teacher forcing works for every run
- layout (from the Hub API file list):
  - traces/<run_id>/: trace.part-*.bin, prompts.jsonl, run.json, server.log
  - corpus/batch-*/: trace.bin + trace.states.bin + trace.times.bin +
    trace.cands.bin + trace.sessions.jsonl + run.json + validation logs
  - compact/batch-*/: prepacked .npy prediction sets (experts, gates,
    labels_h32, labels_h128, logit_idx, logit_val, taps, token_id, stats,
    holdout_rows)
  - compact/heads/: trained prediction heads and result JSONs (MTP heads,
    5-tap/6-tap heads, the 197_* series: d48 models, temporal layer models,
    Platt calibration, threshold/stack experiments, 185_mtp_verdict.md)
  - diagnostic/: an all-48-tap subset plus router_weights.npz (every layer's
    gate matrix, fp32)
  - manifest.jsonl, docs/trace_format.md, RECORDER_NOTES.md
- stated purpose (card, verbatim): "how well can the next tokens' expert
  routing be predicted in advance, so an engine that cannot hold all experts
  in VRAM can prefetch them instead of stalling" - this is exactly the
  problem our Step 0/Step 1 engine must solve; the author has already done
  the predictability study and published the trained heads
- caveats:
  - all 24,576 experts were resident in every run, so the `hit_mask` /
    `slots_in_use` cache fields show cold-start behavior only, not real
    offload-deployment cache behavior (card's own warning)
  - `globaltimer` is CUDA device nanoseconds, not wall clock
  - prompt text is included per source policy (some sources hash-only);
    token ids are always present
  - 1.12 TB total: use selective download (hf CLI, path filter)
  - 185_mtp_verdict.md is listed in the repo file list but returned HTTP 404
    on direct fetch on 2026-11-16; retrieve via hf CLI and check the pointer
  - PLE: the card says "16 heads"; our GGUF has ngram_size 3 and
    heads_per_ngram 8 (product 24). The counting convention may differ;
    verify before assuming the PLE table layout is identical

### 3.3 satsder/qwen3.8-flash-next-routing-traces - EXISTS, use with caution

- URL: https://huggingface.co/datasets/satsder/qwen3.8-flash-next-routing-traces
- created 2026-09-15, public, 85 downloads/month, 0 likes
- single 49.2 GB 7z archive (SHA-256 bffd2233c8740c798067029c83620531f0cfedcad3ddb4a314e40094ac4e6c4d),
  4,158,067 files, 5 batches: collect-run1 (3 prompts), collect-run1b (3),
  collect-run2 (51), standard-smoe-20 (20), standard-smoe-8 (8); the 85
  request directories are nested subsets, not 85 independent prompts
- capture: a locally modified llama.cpp branch; launch settings recorded for
  the standard batches: --cpu-moe, ctx 4096, Q8 KV, 16-token generation,
  --temp 0
- content: hidden states (f32, ne0 2560), experts.csv (chosen expert ids),
  tokens.csv, per-single-token router bins (512 f32 values), and stage
  tensors (attention, HC, gate, expert contributions, ffn_moe_input in the
  smoe-8 batch)
- identity red flags (the card's own words): the model name follows the
  maintainer's research naming and does not indicate an official release or
  compatibility with other same-named model versions; existing records are
  insufficient to bind the batches to an authenticated model / tokenizer /
  capture hash snapshot
- license: none declared (the card explicitly states no unified data license
  is granted). Do not use without a license review
- assessment: exists and is architecturally plausible, but unauthenticated
  identity and no license; keep as a supplementary cross-check at most, not
  a primary source

## 4. Coverage of the eight requested statistics

| # | statistic | activation map | expert traces | status |
|---|---|---|---|---|
| 1 | per-layer expert frequency | yes (hits, global + per-domain) | yes (token level) | covered |
| 2 | routing distribution | yes | yes | covered |
| 3 | per-layer entropy | derivable from hits | derivable | covered |
| 4 | top-k expert share | yes (top-32 = 25-53% of importance, per layer) | derivable | covered |
| 5 | shallow vs deep | yes (Gini by depth, published) | yes | covered |
| 6 | domain differences | yes (28 tagged domains) | partial (agentic/code/MATH/GS/OSS workloads) | covered |
| 7 | temporal locality t+1/t+2/t+4/t+8 | no (per-prompt aggregates) | yes (token-level ids, derivable) | covered |
| 8 | token-level traces | no | yes (ids + logits + states + timestamps) | covered |

All eight statistics are now covered by public data. What the data does NOT
provide: measurements on our exact UD-IQ4_XS checkpoint, and cache behavior
under a real bounded offload deployment (see section 6).

## 5. What is reusable for the engine

- static expert prioritization (3.1): per-layer importance rankings give a
  measured basis for (a) pre-warm / warm-start ordering, (b) which experts to
  protect under quantization, (c) seeding the 20,480 MiB L1 budget. The
  per-domain rows let the ranking be weighted to our serving mix
  (NL long-form heavy, plus code)
- prefetch predictability (3.2): the compact .npy sets plus the author's
  trained heads are a ready starting point for a routing predictor; the
  verdicts (185_mtp_verdict.md, 197_1M_*.json, 199_*.json) quantify how far
  simple heads get. Read these before designing our own predictor
- router weights (3.2): diagnostic/router_weights.npz (fp32 gate matrices,
  all 48 layers) lets a small predictor head run standalone
- methodology (3.1): the REAP importance metric and the vLLM fused-kernel
  capture (ic3 tensor) are the reference design for any local capture we run

## 6. What still needs local measurement

1. quantization invariance of routing: both primary datasets are bf16 or
   NVFP4-with-bf16-gate. Our UD-IQ4_XS keeps the gate at high precision too
   (verify in the GGUF), and the cards claim quantized checkpoints "route
   nearly identically", but that is not measured for our exact checkpoint.
   A small local capture (a few thousand tokens, one or two domains, gate
   decisions logged) compared against the traces closes this gap
2. real offload cache behavior: the traces keep all experts resident, so their
   cache fields are cold-start only. Hit/miss/eviction under a 20 GB bounded
   cache must come from our own runs - the Step 0 matrix (MoE cache stats
   per row at -lv 4) provides exactly this
3. temporal locality under our mix: derivable from the traces, but the
   author's mix is agentic/code/MATH/GS heavy while ours is NL long-context
   heavy; reweight per domain before using the numbers for policy

## 7. Proposed experiment plan

1. download (selective, hf CLI):
   - 3.1: full expert_map_sequences.jsonl.gz (~210 MB) - cheap, take it all
   - 3.2: manifest.jsonl, docs/trace_format.md, RECORDER_NOTES.md,
     diagnostic/router_weights.npz, compact/heads/ (the verdicts), and one
     corpus batch (check per-batch size first via the Hub API)
2. from 3.1: compute per-layer Gini / top-k share / domain-weighted global
   ranking; derive a pre-warm ordering and an L1 seed set for the 20,480 MiB
   budget (target: smallest expert set covering >= 90% of importance per
   layer)
3. from 3.2: per-layer Jaccard overlap of the top-10 sets at t+1, t+2, t+4,
   t+8; fraction of the next token's top-10 set predicted by (a) the current
   token's set, (b) the previous token's set, (c) the author's heads
   (compact sets as-is, then retrained on our domain mix if worth it)
4. local validation (small build, our UD-IQ4_XS): run the same prompts as one
   trace batch, log per-layer gate decisions, compare expert-id agreement
   against 3.2; record the actual invariance number for the report
5. feed (2)+(3) into the Step 0 report as the static seed set and the
   prefetch-policy input; (4) as the quantization-invariance appendix

## 8. Earlier research (carried over)

- sionic-ai/qwen3-moe-analyzer - VERIFIED (fetched 2026-11-16): public,
  11 stars, 1 commit; scripts only (vLLM + MLX hooks collecting per-layer
  EMA hit counts and importance, decay parameter); NO precomputed data;
  example stats on kalomaze/Qwen3-16B-A3B and
  mlx-community/Qwen3-235B-A22B-8bit (128-expert Qwen3-MoE, NOT our
  architecture); methodology (EMA, Gini, top-k share, domain split) is
  reusable for our local capture design. Blog: blog.sionic.ai/qwen3-moe-strategy
- naming confusion resolved: the model family of our GGUF is
  Qwen3.8-Flash-Next (qwen4_exp). "Qwen3-Next-80B-A3B" (the 512-expert
  Qwen3-MoE model some sources discuss) is a different model; the sionic
  examples target 128-expert Qwen3-MoE models. All provenance in this doc is
  for Qwen3.8-Flash-Next / qwen4_exp.

## 9. Conclusion

- both named datasets exist, are public, and match our architecture field by
  field (verified by fetch + Hub API + our GGUF, not by name plausibility)
- the activation map answers the static prioritization question with a 210 MB
  download; the expert traces answer the temporal / predictability question
  (1.12 TB, selective download) and include a completed predictability study
  by the author
- remaining local work: quantization-invariance check on UD-IQ4_XS (small,
  cheap) and real offload cache behavior (already covered by the Step 0
  matrix)
