# KVEX - Nota di revisione R1 alla spec congelata

> Data: 2026-12-09. autorita': UTENTE (decisione esplicita, sessione KVEX T4).
> La spec resta `docs/KVEX_SPEC_CONGELATA.md`; questa nota modifica SOLO il
> "mezzo" delle task T3/T4. Gate (A1-A5), formule di merge (Parte 5), regimi
> (Parte 7), break-even e criteri di accettazione restano INVARIALI.

## R1.1 - T4: mezzo = run densi per tier + FA nativa + merge (non kernel block-table custom)

Testo spec T4 (letterale): "l'attention legge i chunk del pool via block-table
(...) File: src/kvex/ (kernel chunk-table + merge op, ...)".

Revisione: il kernel attention NON viene riscritto. Il mezzo diventa:

1. **Arena densa che cresce on-demand** (prerequisito fondamentale dichiarato
   dall'utente): il pool denso per (layer, stream, tensor) cresce geometricamente
   invece di pre-allocare il full-ctx a boot (limite del path gather-FA attuale,
   validato T4-a: gate A2 = 0 B KV PCIe, +56% t/s, ma alloc statico full-ctx).
2. **Invariante di contiguita' per tier**: la policy di placement mantiene i
   chunk contigui per tier (il prefisso/suffisso denso gia' esiste: VRAM prefix
   + RAM suffix nel manager; la migrazione T5 dei chunk PIU' VECCHI preserva la
   contiguita'). Un run denso = una vista 4D letta dalla FA nativa esistente.
3. **Split + merge multi-backend** (Parte 1 punto 4, invariato): ogni tier
   calcola la propria attention locale con la FA nativa del suo device (GPU:
   fattn.cu; RAM: ggml-cpu ops.cpp,compute sul posto senza PCIe), GPU e CPU in
   parallelo, parziali (out f16 + LSE f32) al device home, merge f32 con la
   formula della Parte 5 (kernel nuovo piccolo ~50 righe, NON un attention
   kernel). Q replicato solo sui branch remoti (~12.3 KB/branch/tok, n_q=1).

Motivazione (finding gia' nella spec, Parte T4 "Rischio: alto"): il kernel
custom senza GQA packing paga 10-12x il traffico DRAM del nativo (KVEX_ARCHITEC-
TURE 5.1, MISURATO/DERIVATO). La FA nativa gia' fa GQA packing. Riusarla azze-
ra il rischio alto del T4 e riduce lo sforzo a: arena dinamica + export run +
merge op.

Vincolo nuovo accettato: la policy T5 DEVE preservare run contigui per tier
(migrazione a chunk contigui, mai buchi). Se un future policy rompe la
contiguita', si paga un branch extra per run (il merge e' associativo: N run
= N parziali, formula invariata).

## R1.2 - T3: scope LSE ridotto a FA nativo CUDA + CPU

Testo spec T3 (letterale): "Variante FA con LSE (CUDA nativo + custom KVEX +
CPU)".

Revisione: LSE richiesto solo dove alimenta un branch del design target:
- **FA nativo CUDA** (`ggml/src/ggml-cuda/fattn.cu`): variante additiva,
  output opzionale `lse [n_q, n_h]` f32 (come da spec: "1 output tensor extra
  ... ordine di decine di righe ... variante, non rewrite"). Famiglie in ordine
  di Priorita': mma_f16 (quella usata dal modello: q8_0 + hd 256 + GQA 24/4,
  gate fa-q8 soddsfitto - Run T4-a: "q8 in-kernel dequant branch TAKEN"),
  poi tile/vec per completezza.
- **CPU** (`ggml/src/ggml-cpu/ops.cpp`): i componenti M/S del path split-KV
  esistono gia' (`ggml_flash_attn_ext_reduce_partials`, ops.cpp:9360-9430) e
  vengono scartati dopo il merge; variante = esporre LSE = M + log(S).
- **Kernel custom KVEX** (`src/kvex/kvex_fa_kernel.cu`): FUORI scope. Il path
  C (streaming custom) e' quello che T4 sostituisce; il suo LSE non alimenta
  nessun branch. Resta come fallback flag; se un domani servisse, l'hook esiste
  gia' (finalize: lse = M_State + log(L_State), kvex_fa_kernel.cu:126-139).

Done di T3 invariato tranne la combinazione custom: test equivalenza isolato
(Parte 6.1): merge(partials) vs attention_full, N=2 e 3 rami, KV q8_0/f16,
n_q in {1,4}, GQA 24/4, max-abs <= 3e-3, cosine >= 0.9999; `out` bit-identico
al kernel senza LSE. Gate di merge PRIMA di qualsiasi wiring.

## R1.3 - Ordine di implementazione (confermato)

1. **Inc 1 (T4-b1)**: arena densa growing + FA nativa, regime tutto-VRAM.
   Nessuna dipendenza da T3 (single-tier: nessun merge). Gate: A2 = 0,
   alloc picco proporzionale al ctx servito, output bit-identico al Run T4-a.
2. **Inc 2 (T3)**: LSE nativo CUDA + CPU + merge op + test 6.1.
3. **Inc 3 (T4-b2 + T6)**: export run dal manager, dispatch multi-branch nel
   grafo, GPU||CPU, merge home, policy break-even/anti-split (T5/T6 dopo).

Nota: la spec pone T3 come dipendenza di T4; Inc 1 puo' precedere T3 perche'
il regime single-tier non usa merge (la dipendenza vale per Inc 3).

## R1.4 - Evidenza della validazione incidente (T4-a, Run gather-FA)

- Log: "[KVEX] gather-FA path active: native flash attention over the dense
  raw pool (fill writes the tail only, 1 streams, pool 16384 ctx)".
- JSON `D:\Temp\opencode\kvex_bytes_27b_gatherfa.json`: token_count 433;
  total 961014600 B (-80.0% vs Run 4); pcie 747975496 B (-84.4%);
  **kv_pool.h2d = 0** (gate A2 soddisfatto in regime 1); kv_pool solo d2d
  213039104 B; hidden.h2d 48202568 B; hidden.d2h 699772928 B.
- t/s: gen 9.1 -> 14.2 (+56%), prompt 89.8 -> 132.6 (+48%).
- Limite trovato (motiva R1.1): pool pre-allocato full-ctx a boot (0.53 GiB a
  16k; ~9.15 GiB a 262144) -> leva A violata -> arena growing on-demand.
