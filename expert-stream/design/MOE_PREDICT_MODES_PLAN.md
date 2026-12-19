# MoE predict modes: adaptive / neural / RouterLookahead

Goal: three selectable expert-prefetch strategies in the tiered streaming MoE
engine, switchable at runtime, with a training-free strategy as the default.

## The three modes

1. **adaptive** (score-driven, no prefetch). The current behaviour when the
   predictor is off. The tier ranks experts by an EMA + recency score
   (llama-moe-score.cpp) and evicts/fills coldest-first. Best measured adaptive
   variant: ~14 tps. No extra I/O, no predictor. This is the fallback.

2. **neural** (head184 drafter). The trained neural predictor
   (llama-moe-predictor.cpp, head184.gguf). One forward predicts the top
   experts of every layer for the next gamma=4 positions, from router-input
   taps at layers {0,12,24,36,47}. Needs a per-model trained head184.gguf.
   Still to optimize (fill conversion, puse/pexp).

3. **lookahead** (Strata RouterLookahead). NEW, training-free. Reuses the
   model's OWN router weights: while layer L runs, apply the router matrix
   W_{L+1} to the layer-L hidden state and top-k it, to predict layer L+1's
   experts before they are needed. No network, no per-model training, works on
   any model. Candidate for the default.

## Current state (how modes are selected today)

Selection is implicit, in llama-moe-stream.cpp `build_predictor()`:

    MOE_PREDICT=1  AND  head184.gguf next to the model  AND  geometry match
        -> neural predictor loads, prediction ON
    otherwise
        -> predictor off -> adaptive

So there are effectively two modes (neural / adaptive), chosen by the presence
of head184.gguf plus an env var. There is no explicit three-way switch and no
lookahead.

The prediction pipeline that BOTH neural and (future) lookahead would feed:

    predict_capture -> pred_worker -> pred_result
        -> tier->set_pred_source lambda (llama-moe-stream.cpp:1346)
        -> tier pred_window_update + predicted fill enqueue (llama-moe-tier.cpp:942)
        -> eviction protection (pred_fill_pending_, the section-107 fix)

The tier side is strategy-agnostic: it only needs a source of (key, conf)
predictions. So adding a new predictor does NOT touch the tier.

## Proposed design

### 1. Mode selection knob

One knob selects the strategy. The existing `MOE_PREDICT` stays for the neural
mode; a new value or env var selects lookahead. Proposed (USER decides the
exact form):

    MOE_PREDICT_MODE = adaptive | neural | lookahead

with `MOE_PREDICT=1` kept as a back-compat alias for `neural`. Default when the
knob is unset: lookahead if the router weights are reachable, else adaptive.

### 2. RouterLookahead predictor

Lookahead does not need a neural network. It needs, per decode step:

  - the router matrix W_{L+1} of each MoE layer (a model tensor, quantized)
  - the hidden state h_L (the `cur` tensor that run_layer already has)
  - a matmul + top-k

The prediction for layer L+1 is made while layer L runs (a head start), then
published into the SAME pred_result -> pred_source pipeline as the neural
predictor. The tier consumes it unchanged.

Two implementation routes (USER decides):

  (a) GPU subgraph: build `W_{L+1} * cur -> topk` as a small ggml subgraph and
      run it on the layer's device. Reuses the quantized matmul kernels; keeps
      the weights where they are. More graph plumbing.

  (b) CPU matmul (Strata-style): copy/dequant W_{L+1} to host once, run the
      matmul + topk on a worker thread (like pred_worker). Matches Strata, no
      new graph ops, but needs a host copy of the router weights and a dequant.

Accuracy note (honest): the lookahead prediction TopK(W_{L+1} h_L) is an
approximation of the real TopK(W_{L+1} h_{L+1}); consecutive hidden states are
similar but not identical, so the hit rate will be lower than a trained head.
That is the training-free trade-off. Strata reports ~+14% decode and ~-50%
planned SSD reads with it.

### 3. Neural predictor optimization (separate effort)

Out of scope for the mode plumbing; tracked separately (fill conversion,
puse/pexp, the section-106/107 levers).

## Phasing

  Phase 1: the mode-selection knob (adaptive/neural explicit). Low risk, no new
           predictor, makes the existing modes selectable. Foundation.
  Phase 2: RouterLookahead predictor + wiring into pred_source. The big piece;
           needs the route decision (a) vs (b).
  Phase 3: neural predictor optimization. Separate.

Each phase is one reviewable change; no phase is committed without approval.

## Decisions (USER, 2026-12-16)

  1. RouterLookahead route: (b) CPU matmul, Strata-style. Copy the router
     weights to host once, matmul + topk on a worker thread. No new graph ops.
  2. Default mode when unset: adaptive (safest, no behaviour change until the
     lookahead is proven).
  3. Phasing: direct Phase 2. The mode switch (adaptive/neural/lookahead) and
     the RouterLookahead predictor land together as one change; no separate
     Phase 1.

Mode knob form: a single env var MOE_PREDICT_MODE=adaptive|neural|lookahead,
with MOE_PREDICT=1 kept as a back-compat alias for neural. (Open detail: the
exact knob name is still adjustable before the code lands.)

## Constraints respected

  - No model-specific CLI arg (the knob is an env var / cparam, not a per-model
    flag), per the code-review skill.
  - The tier stays untouched by the predictor choice (strategy-agnostic
    pred_source), so the change is additive.
  - USER runs all GPU tests; the agent only builds. Tier tests stay green.
  - After any llama.dll rebuild, rebuild the harness too (SHA256 match).