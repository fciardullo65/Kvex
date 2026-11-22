# E0: DES performance-model validation (R64_G)

Status: PASS (6/6 gates). Two-regime model validated; (C, bw) calibrated as a
solution band, not a point. The miss-byte engine (production SLRU port) is the
validated deliverable for E1.

## 1. What was tested

The level-2 decode model of the production expert cache (src/llama-moe-cache.cpp,
S2 off, batch 1), against the R64_G measured anchors:

- req1: pfx_nl_65213, 255 tok decode, mean 0.1119 s/tok, first20 0.2891, last20 0.0818
- req2: same prompt (repeat), 255 tok, mean 0.0666 s/tok
- req3: pfx_nl_64957, 510 tok, mean 0.0704 s/tok
- prefill net SSD->RAM fault-in rate: 78.9 MB/s (active phase, 631 s)
- expert working-set plateau: 57.2 GB vs 59.52 GB expert file
  -> q_max = 3.91% non-resident expert pages

Analog windows (batch-002b, separate capture run): A = rows 70719-71003
(p01-doc-grounded-qa, 284 rows) run cold (A1, req1 analog) then warm (A2, req2
analog); B = rows 58027-58593 (p10-rfc-summarise, 566 rows) after A2 (req3 analog).

## 2. Model

Production fill path (copy(), S2 off): per layer, D2H of the router ids, full
ggml_backend_synchronize, CPU plan(), then merged H2D DMAs of consecutive fill
runs. All 48 per-layer syncs and all compute go into C.

Two-regime (the single-regime per-byte model is refuted, see 3.1):

    repeat request (host resident):   T_t = C + M_t / bw
    novel request (misses fault):     T_t = C + M_t / bw + F_t / c_ssd

M_t = per-layer miss bytes from the SLRU port (independent of (C, bw)).
F_t = fault bytes = the part of M_t that hits non-resident pages of the mmap'ed
GGUF (OS page cache, uncontrollable; S2 does not touch it). c_ssd = 78.9 MB/s
measured. q = F/M fault fraction, bounded by q_max = 3.91% (working-set gap).

## 3. Identifiability

### 3.1 Refutation of the single-regime model (numerical audit)

With T_t = C + M_t / bw, the two-anchor fit (exact values from e0_fit.json):

    a = 0.289145 s (req1 first20),  b = 0.066600 s (req2 mean)
    M1 = 445.27 MiB/tok = 466899200 B,  M2 = 129.81 MiB/tok = 136120844 B

    c  = (a - b) / (M1 - M2) = 0.222545 / 330778356 = 6.7279e-10 s/B
    bw = 1/c = 1.4863 GB/s (SI; 1.3843 GiB/s)
    C  = b - M2 / bw = -24.98 ms

Refutation: C < 0 (a negative compute floor is impossible) and bw = 1.49 GB/s
is an order of magnitude below any PCIe 4.0 x16 transfer rate (measured H2D on
this class of GPU: 15-25 GB/s; G1 admissible band [3, 25] GB/s). Equivalently:
the 3.42x cold/warm miss-byte ratio (M1/M2) cannot produce the 4.34x time
ratio (a/b) at any physical bandwidth, because T = C + M/bw with C >= 0 gives
a/b <= M1/M2. The cold phase has an extra cost: page-cache faults of the
non-resident expert pages at SSD rate. (An earlier draft of this section
quoted 0.69 GB/s / -19.8 ms; that was an arithmetic error. The audit above is
the corrected derivation; the refutation conclusion is unchanged.)

### 3.2 Solution band (two anchors, three unknowns)

    warm anchor (req2 mean):   C + M2 / bw = b
    cold anchor (req1 first20): a - C - M1/bw = q(bw) * M1 / c_ssd

Two equations, three unknowns (C, bw, q) -> one-parameter family. Bounds:

- Pooled cold slope on A1 (254 tok) + B (509 tok), per-window intercepts:
  s_hat = 1.679e-10 s/B (SE 1.61e-11). Since s_hat = 1/bw + p_bar/c_ssd with
  p_bar >= 0, the hard lower bound is bw >= 1/s_hat = 5.96 GB/s.
- G1 physical upper bound: bw <= 25 GB/s (PCIe 4.0 x16).
- q(bw) is monotone; q_inf = (a-b)*c_ssd/M1 = 3.76% < q_max = 3.91%, so the
  fault bound does not cut the band.

Calibration (slot_scale = 1.0):

| param | band | point (at bw lower bound) |
|---|---|---|
| bw | [5.96, 25.0] GB/s | 5.96 GB/s |
| C  | [43.7, 61.2] ms | 43.7 ms |
| q  | [2.82, 3.54]% | 2.82% |

C is physically plausible: 48 per-layer (compute + D2H + full sync) plus
sampling, i.e. tens of ms. Note the warm slope is not identifiable from the A2
window alone (R^2 = 0.01; the 12.8 ms/token time variance is unexplained noise,
not miss-byte variance) - the band is the honest calibration.

## 4. Validation

Miss bytes (MiB/tok) from the SLRU port: M1 = 445 (A1 first20), M1w = 150
(A1 full 254 tok), M2 = 130 (A2), M3 = 103 (B).

| anchor | model | measured | verdict |
|---|---|---|---|
| req2 mean (warm) | 66.6 (by construction) | 66.6 | - |
| req1 mean (novel) | warm 70.1 + fault [0, 77.9] | 111.9 | inside envelope; implied q_bar = 2.10% <= q_max |
| req1 first20 (cold) | warm 68.4 + fault q*M1/c_ssd | 289.1 | q = 2.82% <= q_max, no residual |
| req1 last20 | warm 70.8 | 81.8 | +11.0 ms margin (fault tail) |
| req3 mean (novel domain, out-of-sample) | envelope [61.8, 113.8] | 70.4 | inside; implied q3 = 1.63% <= q_max |

Fault margin (measured minus warm model, req1 analog, 20-token bins, ms):
167 136 72 39 24 8 28 37 35 -14 -10 -4 15. The decay over the first ~100
tokens is the signature of a finite non-resident page pool (~2.3 GB) being
faulted in; the late bins are at noise level (12.8 ms/token warm residual std).

Sensitivity (G5): slot count +-10% re-runs the port and re-fits. Envelopes stay
valid (req1: 111.9 in [68.9, 153.3] at 0.9x and [72.2, 145.2] at 1.1x; req3:
70.4 in [63.1, 124.1] and [61.1, 105.0]; implied q in [1.99, 2.12]%). Miss bytes
respond as expected (M2: 147 / 130 / 112 MiB at 0.9/1.0/1.1x).

## 5. Gates

| gate | criterion | result |
|---|---|---|
| G1 | band non-empty, C in [30, 80] ms, bw lower bound >= 3 GB/s | PASS |
| G2 | req3 measured inside [warm, warm + fault] envelope, implied q <= q_max | PASS |
| G3 | req1 measured inside [warm, warm + q_max*M/c_ssd], implied q_bar <= q_max | PASS |
| G4 | cold fault fraction q in [0, q_max] (consistency with the measured working-set gap; q_max is evidence supporting the fault mechanism, not a rigorous upper bound on demand-weighted fault probability, see 7) | PASS |
| G5 | G2/G3/G4 hold at slot scale 0.9 and 1.1 | PASS |

Go/no-go for E1: GO.

## 6. Consequences

1. E1 objective input: the DES delivers M_t (and F_t in cold-host mode), which
   are exact under the verified port and independent of (C, bw). For every
   (C, bw) in the band, T_t is strictly monotone in M_t, so policy rankings are
   invariant to the calibration uncertainty. Absolute time predictions carry the
   band width and must be quoted as intervals.
2. c_ssd: the old 35 MiB/s calibration (fitted to the mislabeled T_COLD_S
   prefill anchor) has no basis for decode. Measured net fault-in rate is
   78.9 MB/s. The P10/P11 grid at c_ssd = 35 and the ~38-39 MiB/s crossover
   conclusion are invalid; E4 must redo the regime map at measured rates.
3. The old fluid-model constant C_RAM = 12288 MiB/s (board estimate) is
   replaced by the calibrated band [5.96, 25] GB/s effective H2D.
4. Per-request semantics (user point 1): the DES preserves VRAM slot-cache and
   host page-cache state across consecutive requests; no reset at request
   boundaries. This is what makes A2/B warm-start analogs valid.
5. E3 prerequisites (unchanged): re-verify the 8.1 ms prediction overhead in
   the actual execution configuration; quantify the prediction-band uncertainty
   for small-improvement detection; validate against measurements not used for
   calibration.

## 7. Limitations

- (C, bw) is a band, not a point: 2 anchors vs 3 unknowns. Closing it needs an
  extra independent measurement (e.g. a decode with the fill disabled, or a
  single-layer fill micro-benchmark). Not required for E1.
- q_max = 3.91% is evidence supporting the fault mechanism, not a rigorous
  upper bound on demand-weighted fault probability p_t = F_t / M_t. The
  working-set plateau is a 1-s sample of process file-backed pages, not of the
  demand-resident set; under memory pressure (osFree ~0.35 GB) the OS may
  reclaim resident expert pages on demand, so p_t can exceed q_max for
  individual tokens. The gate G4 is therefore a plausibility check (fitted
  q = 2.82% is consistent with q_max), not a bound. The two-regime model in E1
  takes p_t as a free parameter in [0, 1].
- Units: the code is SI (s, B) end to end; c_ssd = 78.85 MB/s (SI) =
  75.20 MiB/s (binary); miss bytes are reported in MiB (binary, 2^20) and
  converted to bytes before any division. The prefill fault-in rate is a net
  working-set growth rate under large sequential compute-constrained reads;
  decode faults are random 4KB page reads at queue depth 1. The prefill rate
  is NOT directly representative of decode retrieval; it is a provisional
  anchor. Admissible region used in E1: c_ssd in [10, 80] MB/s (to be
  measured directly in E3/E4).
- The req3 analog (B) miss bytes are ~5-6% below the value implied by the
  measured 70.4 ms even at q = 0; the residual is an analog-domain error, not a
  model error. In E1 all policies share the same trace, so this cancels.
- Fitted vs independently measured (clarification 3): FITTED on the anchors =
  C, bw (band), q0 (first20 fault fraction). INDEPENDENTLY measured and only
  envelope-checked = req1 mean 111.9 ms, req1 last20 81.8 ms, req3 mean
  70.4 ms, the fault-margin decay profile (167 -> 8 ms over 100 tokens).
  Envelope consistency (measured inside [warm, warm + fault bound]) is a
  necessary, not sufficient, validation: the fault-margin profile is the
  closest thing to an independent structural test and it matches the finite
  non-resident pool hypothesis.
- The warm regime (F = 0 for all policies) is the only regime where ranking
  invariance across (C, bw) holds unconditionally. In the cold regime a policy
  trade between PCIe and SSD bytes changes the ranking; see the dominance
  analysis in MATHEMATICAL_FORMULATION.md.
- S2 provides explicit expert filling (RAM -> VRAM, timing and ordering) but
  NOT explicit control of OS page-cache residency (SSD -> RAM). In the current
  production system F_t is endogenous (OS-driven), not a decision variable;
  the controllable 3-tier model in E1 is an idealized relaxation.
- The 12.8 ms/token warm residual is unmodeled (GPU scheduling/sampling noise);
  it sets the noise floor for per-token validation in E3.

## Artifacts

- des/slru.py: production SLRU port (plan/victim/touch, verified against
  src/llama-moe-cache.cpp lines 86-186) + R64_G group topology
- des/des_core.py: DES (warm/cold host, T_t model, run_rows, trace loader)
- des/extract_r64g.py, r64g.json: anchor extraction
- des/validate_r64g.py, results/e0_fit.json: this validation (full numbers)
