# KVEX - SPECIFICA CONGELATA: footprint minimo + byte PCIe minimi

> Documento congelato (2026-12). Testo concordato in chat e salvato verbatim: NON
> modificare i numeri né i tag senza una nuova revisione congelata.
> Tag: [MISURATO] / [DERIVATO] / [IPOTESI DA VALIDARE] / [DA MISURARE] /
> [DA VERIFICARE NEL TREE] / [DECISIONE UTENTE].
> Stato implementativo T1 (strumentazione byte): vedi `KVEX_T1_CHECKPOINT.md`.

---

Modello: **Qwen3.8-27B** (`qwen35`), quant UD-Q4_K_XL. Hardware: 2 GPU consumer senza NVLink + RAM 64 GB. Leve ammesse: **(A)** byte allocati, **(B)** byte su PCIe. Tutto il resto è fuori scope (dichiarato dove rilevante).

## 0. SINTESI DECISIONALE

1. Il modello è ibrido: 65 blocchi = **16 layer full-attention** (GQA 24/4, head_dim 256) + **48 layer gated-delta-net** (stato fisso ~1 MiB/layer) + 1 MTP. Solo i 16+1 layer hanno KV. [MISURATO dal GGUF]
2. KV q8_0 = **2176 B/tok/layer-attn** [MISURATO: `bpt 1088 B` ×2, `docs/KVEX_ARCHITECTURE.md` + GGUF]. Il pool dinamico a chunk di 32 token (già implementato) è il modello di memoria corretto: lo si congela, non si riparte.
3. La spesa PCIe dominante oggi è il **fill O(ctx)** (la KV del tier RAM attraversa il PCIe a ogni token: C×2.176 KB/tok/layer). È l'unico termine che scala con il contesto; va eliminato. [MISURATO: fill 1.81 ms/layer @97.7k]
4. Sostituto: **merge multi-backend** — ogni tier (GPU0, GPU1, RAM) calcola la propria attention locale (KV non si muove) e scambia solo Q + parziali (out+LSE): **~24.1 KB/branch/tok (n_q=1)**, costante in ctx.
5. Break-even derivato per layer: il merge conviene se la quota di ctx nel tier RAM supera **~11.3k token (n_q=1)** / ~46k (n_q=4); sotto, lo streaming attuale è più economico in byte. [DERIVATO: 24.1 KB / 2.176 KB/tok]
6. Soglia di spill derivata, non inventata: `C_spill = (free0+free1 − S_reserve) / (16×2176 B)`; sotto soglia il ramo RAM resta spento (zero overhead).
7. Accettazione in byte (falsificabile): A1 allocazioni ≤ W + 16·C·2176·(1+slack) + S; A2 byte PCIe/token ≤ confini + parziali, e **byte KV nel decode = 0**; A3 migrazioni ≤ 2×34.8 KB/tok ammortizzati; A4 gate di equivalenza numerica.
8. Primo task: **strumentazione byte + misure fisiche** (larghezza PCIe, P2P, pinned vs pageable, sched reserve), non il kernel.

## PRIMA DI INIZIARE — PARAMETRI MANCANTI (simbolici finché non misurati)

| Simbolo | Significato | Stato |
|---|---|---|
| `W_p0, W_p1` | Larghezza/link PCIe reale di dev0/dev1 (x8/x16/x4, Gen) | [DA MISURARE: `nvidia-smi -q` Link Width/Speed + H2D pinned 4 KB..1 GB, entrambe direzioni, per GPU]. Documentato x8 dev0 (~25 GB/s), ma il PoC misura **12.6 GB/s flat** [MISURATO `MODULO_B_FINDINGS` 4.1]; dev1 "~55 GB/s" [documentato `KVEX_ARCHITECTURE` §1] **supera il teorico Gen4 x16 (~31 GB/s): da rifare** |
| `P2P` | Accesso peer GPU0↔GPU1 | [DA MISURARE: `cudaDeviceCanAccessPeer`; su GeForce atteso NO → ogni confine GPU↔GPU = 2 gambe via host] |
| `B_ram` | Banda DRAM effettiva (CPU branch, spill) | [DA MISURARE]. La macchina è al limite di RAM: osFree min 0.26–0.41 GB [MISURATO, `matrix/REPORT.md` 4.2, modello diverso stessa macchina] |
| `S_reserve` | Reserve fisse per device (sched compute buffer + CUDA context + pinned + MTP draft) | [DA MISURARE] (T1). Il compute buffer del grafo prefill (ub 512) è l'item dominante: ~1–8 GB [DERIVATO: Σ op grafo, SSM qkv_mixed 10240×512×4 B×48 layer + FFN 512×17408×4 B×3×64 layer; da confermare] |
| `F16_buf` | Identità/dimensione del "F16 buffer per device" del balance solver | [DA VERIFICARE NEL TREE: `common/fit.cpp` ~1623, parametro `f16_buf` di `kvex_balance_solve`] |
| `C_d` | ctx del draft MTP (pool separato) | [DECISIONE UTENTE; piccolo, ~4–8k atteso] |
| `T_q4` | Gate di accuratezza per KV q4_0 | [DECISIONE UTENTE + eval; fuori scope byte, dentro scope come tipo esistente] |

Parametri modello **letti dal GGUF** [MISURATO, `Qwen3.8-27B-UD-Q4_K_XL.gguf`, 16.34 GB]: L=65 (64 trunk + 1 MTP), H=`n_embd`=5120, n_ff=17408, vocab=248320, n_h=24, n_kv=4, d=256, `full_attention_interval`=4 → full-attn trunk = blocchi 3,7,…,63 (16) + blocco 64 MTP; recurrent = 48; SSM: n_group=16, d_state=128 (K e V), d_inner=6144, conv_kernel=4, dt_rank=48; ctx_max=262144; rope parziale 64/256.

Costanti derivate [DERIVATO dai valori sopra]:
- `bpt_kv(C)`: KV/tok/layer-attn = 2×4×256×b_elem → **f16 4096 B, q8_0 2176 B, q4_0 1152 B** (q8_0 = 1.0625 B/elem)
- Pool main: `16 × C × 2176 B` → 6.03 GB @174080; 9.15 GB @262144 (coerente con "~9.4 GB @256k" [MISURATO layout])
- Stato SSM/layer ≈ 16×128×128×4 B = 1.0 MiB (+conv 120 KB) → 48 layer ≈ 54 MiB, fisso in ctx
- Logits: 248320×4 B = **993 KB** (f32, 1 row/token)
- Hidden: 5120×4 B = **20 KB** (f32); Q f16 (n_q=1): 24×256×2 = **12.3 KB**

---

## PARTE 1 — INVENTARIO DEGLI SPRECHI

Ordinato per byte recuperabili decrescenti. "Recuperabile" = rispetto al baseline vanilla (KV preallocata su `-c` intero, split proporzionale, nessun pool).

| # | Allocazione | Formula | Ordine di grandezza | Recupero | Stato |
|---|---|---|---|---|---|
| 1 | **KV preallocata vanilla** vs pool dinamico | vanilla: `16×C_max×bpt` sempre; pool: `16×C_served×bpt` + chunk parziali | @C_max=262144, q8_0: **9.15 GB** fissi; servendo C=8192: 28.8 MB | `16×(C_max−C)×2176 B` → **8.8 GB @ C=8k**, 6 GB @ C=174k | [MISURATO layout: pool 9.4 GB @256k = stessi byte della KV vanilla]; già implementato (`--kvex-gather-fa`/pool). Recuperato se il pool cresce on-demand (verificabile: T7) |
| 2 | **Mat buffer** (materializzazione full-ctx, riscritta a ogni token) | `16×C_max×2176 B` per device (store q8) + draft | **1.1 GB main + 0.38 GB draft @174k** [MISURATO layout] | 1.1–1.7 GB (eliminato dal FA pool-direct, `--kvex-gather-fa` implementato, flag off) | Recuperato a costo zero di byte extra: il pool resta l'unico store |
| 3 | **Compute buffer reserve del scheduler** (`buf_compute` per backend in `ggml/src/ggml-backend.cpp`) | Σ dimensioni op del grafo più grande in sched (prefill ub 512), mantenuta anche in decode | prefill: **~1–8 GB** [DERIVATO: SSM qkv_mixed 10240×512×4 B×48 + FFN 512×17408×4 B×3×64 + attn; da confermare T1]; grafo decode (n=1): ~10–50 MB [IPOTESI DA VALIDARE] | delta(preffill−decode), potenziale **GB-scale**, per tutta la fase decode | [DA MISURARE T1]. Leva A reale residua dopo #1–#2 |
| 4 | **F16 materialization buffer per device** (nel balance solver) | `F16_buf` per device | [DA VERIFICARE NEL TREE: `common/fit.cpp` ~1623] | da misurare; eliminabile con dequant in-kernel q8_0 (esiste `--kvex-fa-q8`) | [DA MISURARE T1] |
| 5 | **Logits buffer** | `vocab × 4 B × n_logits` = 248320×4 | **993 KB** (decode, 1 row) | ~0 (fisso, piccolo); dimezzabile in f16 se il sampler lo accetta (fuori scope, 1 riga) | [DERIVATO: vocab misurato] |
| 6 | **CUDA context + driver + workspace per device** | fisso per context | **~0.2–0.5 GB**/device [IPOTESI DA VALIDARE: `nvidia-smi` prima/dopo init context] | non recuperabile (necessario); conteggiare in `S_reserve` | [DA MISURARE T1] |
| 7 | **Pinned/staging host** | pool riusabile (budget §3.3) | **≤16 MB** (budget dichiarato) | sostituisce staging pageable implicito del driver; zero spreco strutturale | [DERIVATO da formula di budget] |
| 8 | **Stato SSM** | 48×~1.12 MiB | **~54 MiB**, fisso | non recuperabile (necessario, indipendente da ctx) | [DERIVATO da GGUF] |
| 9 | **Rig ring (544 tok/layer)** | 544×1088 B×32+2 tensori | **18.8 MB** [MISURATO] | non recuperabile (buffer di append) | [MISURATO] |
| 10 | **Frammentazione** | pool: chunk fissi 34.8 KB, slab per (layer,stream,tensor) | intra: ≤256 B/chunk (alignment); intera: **0** (chunk fissi + free list); sched buffer: flat, no riuso tra grafi → crescita monotona della reserve [DA VERIFICARE NEL TREE: `ggml_backend_sched` realloc policy] | n/d (per costruzione) | [IPOTESI DA VALIDARE T1] |
| 11 | **Duplicazioni/copy temporanee** | Q replicato sui branch remoti (12.3 KB/branch); metadati fill pageable (h_fill_* non pinned) | KB-scale/token | la replica Q è il costo del design (§3); i metadati pageable passano a pinned (T5) | [VERIFICATO: `kv_stream_manager.h:255` "plain host memory (not pinned)"] |
| 12 | **Pesie** | 16.34 GB totali [MISURATO: somma tensori GGUF] | fisso | non recuperabile; solo placement | — |

Note: (a) la RAM di sistema è già al limite con il modello MoE diverso [MISURATO osFree 0.26 GB] — il pinned pool e il tier RAM vanno conteggiati in un budget RAM esplicito (§4). (b) Gli esperti MoE non esistono in questo modello (27B denso): `expert-stream` è un'altra linea di lavoro, non entra in questa specifica.

## PARTE 2 — MODELLO DI MEMORIA A SPRECO MINIMO

**Scelta: pool paged a chunk fissi B=32 token per (layer, stream, tensor), a tier (GPU0, GPU1, RAM-pinned); pesi in arena statica per device (invariato).** Motivo: è il modello già implementato (`cblk=32`, pool per (layer,stream,tensor) con tier VRAM/pinned RAM [VERIFICATO: `kv_stream_manager.h:177,191,319`]); congelarlo = zero nuovo regime di frammentazione e migrazione = movimento di chunk esistenti.

Alternative scartate:
- **Arena per-layer**: crescita = realloc/copia o over-provision geometrico (spreco fino a pool/2 = ~3 GB @174k); granularità di migrazione = layer intero (6.03 GB/16 → chunk da GB su PCIe, inaccettabile per la regola di posizione invariante). Scartata.
- **Paged con B ≠ 32**: tabella sotto; B=32 domina (vedi numeri).
- **Slab pool generico**: è un rinominamento del pool esistente; nessuna proprietà aggiuntiva. Scartata come astrazione extra.

### 2.1 Dimensione blocco (numeri per B, q8_0, 16 layer main + MTP, 1 stream, C_max=262144)

| B (tok) | Spreco interno medio (B/2 tok × 2176 B × 17) | Block-table (17 × ceil(C/B) × 8 B) | Chunk (K+V/layer) | Granularità migrazione |
|---|---|---|---|---|
| 16 | 295 KB | 2.2 MB | 34.8 KB | 34.8 KB |
| **32** | **591 KB** | **1.1 MB** | **69.6 KB** | **69.6 KB** |
| 64 | 1.18 MB | 566 KB | 139 KB | 139 KB |
| 128 | 2.36 MB | 283 KB | 278 KB | 278 KB |
| 256 | 4.72 MB | 139 KB | 557 KB | 557 KB |

[DERIVATO: formule in riga di intestazione; bpt 2176 B [MISURATO]]. Coalescing: tutti i chunk ≥ 34.8 KB ≥ 256 sector da 128 B → nessun regime in cui B=16 perde su lettura; il discrimine è (i) spreco+tabella trascurabili per tutti, (ii) granularità di migrazione: 69.6 KB è il passo più fine che mantiene i metadati a 8 B/chunk/tensor senza moltiplicarli ×16. **B=32 confermato** (uguale a `cblk` esistente: la posizione logica `t` vive già a offset `(s*pool_ctx + t)*bpt` [VERIFICATO: `kvex-api.h:114-121`]).

### 2.2 Crescita e rilascio
- **Crescita**: on-demand per (layer, stream, tensor): append di chunk completi; il pool del tier VRAM cresce via CUDA pool (cap-check), il tier RAM è slab pinned growable [VERIFICATO: `kvex-api.h:26-29`, `kv_stream_manager.h:191`]. Nessuna riserva di capacità non usata: mai allocare per `C_max`, solo per `C_served + 1 chunk`.
- **Rilascio**: rewind/reset/seq_rm liberano i chunk della range (LIFO; append-only in decode → la liberazione è di suffisso → coalescenza automatica).
- **Defrag**: mai necessario — chunk di dimensione fissa + free list = nessun defrag per costruzione (nessun op defrag esiste; costo = 0). Unica eccezione: context-shift (se supportato dal prodotto) sposta posizioni logiche → richiede ri-rotazione esplicita della range spostata (K post-RoPE: il cache memorizza K già rotato, quindi una migrazione **non** richiede ri-rotazione; uno shift sì) — one-shot, fuori percorso critico. [DA VERIFICARE NEL TREE: gestione rewind/shift nel pool KVEX, `src/kvex/` + `src/llama-kv-cache.cpp`]
- **Posizione invariante**: la migrazione muove solo i byte del chunk; l'indice (layer, stream, chunk_idx) è la posizione logica e non cambia mai durante una migrazione.

### 2.3 N-device nativo
Ogni chunk ha `(tier, slab, offset)` con tier ∈ {GPU0, GPU1, RAM}; la block-table per (layer, stream) mappa `chunk_idx → tier`. Nessun indirizzo fisico contiguo tra device (vincolo rispettato). I 3 tier sono primi: un layer può avere chunk in tutti e 3 → fino a 3 branch di attention (§5).

## PARTE 3 — BUDGET DEI TRASFERIMENTI

### 3.1 Tabella dei trasferimenti (design target, decode batch=1, n_q = 1..4)

| Tipo | Byte | Quando | Bus | Frequenza |
|---|---|---|---|---|
| Hidden al confine di device | 20 KB (1 gamba) / 40 KB (2 gambe, se `P2P`=no) | ogni token, per ogni cambio di device nella sequenza di layer | PCIe | `n_bound` × tok, con `n_bound ≤ 2` GPU↔GPU (+2 se layers su CPU) nel split contiguo [VERIFICATO: il loader consuma `tensor_split` a blocchi contigui, `common/fit.cpp:1224`] |
| Q → branch remoto | 12.3 KB f16 (n_q=1) / 49.2 KB (n_q=4) | per layer con KV multi-tier, per branch non-home | PCIe (o D2H+H2D se GPU remoto, `P2P`=no) | `f_split×16` × tok |
| Parziali (out+LSE) → home | (24×256×2 + 24×4) = 12.4 KB (n_q=1) / 49.3 KB (n_q=4) | idem | PCIe | idem |
| **KV (dati di pool)** | **0 nel decode** — i chunk restano nel proprio tier | — | — | **invariante** |
| Migrazione chunk (rebalance) | 34.8 KB (1 tensor) / 69.6 KB (K+V, 1 layer, 32 tok) | eventi di rebalance, stream dedicato, fuori critical path | PCIe | raro (evento, non token) |
| Metadati/block-table | ≤ 8 B/chunk migrato + header | con le migrazioni | PCIe | raro |
| Append KV nuovi token | 0 PCIe se tier VRAM (D2D dal ring); 34.8 KB/tok se tier RAM (H2D one-shot al tempo dell'append) | prefill + crescita | PCIe | prefill only |
| Sincronizzazioni | 0 B (latenza, non byte) | `n_bound + 1`/token | — | contate come invariante (§6) |

[DERIVATO: dimensioni dai parametri GGUF misurati; `n_bound` dal meccanismo di split contiguo verificato]

### 3.2 Giustificazione in byte (il confronto richiesto)

Per layer-attn, quota `C_ram` di token nel tier RAM, `C_gpu` nei tier VRAM (home o altro GPU):

- **Alternativa (a) "KV tutta in VRAM + FA normale"**: 0 B/token su PCIe, ma +`16×C×2176 B` allocati (leva A): 6.03 GB @174k, **9.15 GB @256k → non sta** (28 GB − 16.34 pesi − ~0.05 SSM − `S_reserve` ≈ 9.5–11 GB liberi [DERIVATO]). Vincola `C_max` a ~174k.
- **Alternativa (b) "streaming KV per token" (stato attuale, tier RAM)**: `C_ram×2176 B`/tok/layer di PCIe. @C_ram=100k: **217 MB/tok/layer**, 3.48 GB/tok su 16 layer.
- **Design target**: per layer split: `24.1 KB`/tok (n_q=1; 2 branch) **indipendente da C**; layer non-split: 0.

Break-even per layer [DERIVATO]: `24.1 KB / 2.176 KB = 11.1k tok` (n_q=1); `49.3/2.176 ≈ 46k` (n_q=4). → Il merge è la scelta a byte minimi **iff** `C_ram(layer) > 11.1k` (o 46k con n_q=4). Sotto, il path streaming esistente è a byte inferiori: la policy lo usa (§7, regimi).

Esempio numerico (C=174080, 8 layer solo GPU0, 4 solo GPU1, 4 con tier RAM, `P2P`=no, n_q=1): confini 2×40 KB + parziali 4×24.1 KB = **~136 KB/token** vs (b): 3.48 GB/token → **~25.000× meno byte**, con 6.03 GB di VRAM non allocati nel tier RAM.

### 3.3 Pinned vs pageable e pool riusabile

- [MISURATO PoC, 4060 Ti x8]: H2D flat 12.59–12.61 GB/s, pipelined 10.2–10.3 GB/s (overhead flag-spin 18%) — transfer grandi.
- Transfer piccoli: pageable ~10–30 µs/call (overhead API domina), pinned ~2–5 µs [IPOTESI DA VALIDARE: misura dedicata T1 a 4 KB/64 KB/4 MB/1 GB, entrambe le direzioni, entrambe le GPU — oggi esistono solo stime in `KVEX_ARCHITECTURE` §1].
- **Pool pinned riusabile, budget massimo 16 MB** [DERIVATO]: staging hidden 4×20 KB + parziali peggiori (16 layer×3 branch×(12.3+12.4) KB ≈ 1.2 MB, n_q=1; ×4 se n_q=4 → 4.9 MB) + batch migrazione (64 chunk×69.6 KB = 4.4 MB) + metadati 64 KB ≈ 10.5 MB → arrotondato 16 MB. Allocated one-shot a init (`cudaMallocHost`), mai per-call. Il tier RAM del pool è già pinned slab growable [VERIFICATO: `kv_stream_manager.h:191`].
- Vincolo RAM: 16 MB (pool) + `C_ram×2176×16` (tier) ≤ budget RAM esplicito (sotto osFree misurato; §4).

### 3.4 Migrazione di KV viva

- **Quando**: (i) ammissione di una richiesta con `C_prompt > C_spill` → il tier è deciso a ammissione (nessuna migrazione post-hoc); (ii) crescita oltre soglia durante generazione lunga → rebalance; (iii) rilascio di sequenza → chunk tornano alla free list (0 byte su PCIe, solo VRAM↔VRAM se cross-tier).
- **Quanto**: 69.6 KB per chunk K+V di un layer; per portare un layer intero di 100k tok in RAM: 100000/32×69.6 KB = 217 MB (one-shot).
- **Fuori dal percorso critico**: stream CUDA dedicato per device (esiste il pattern 2-stream in `MODULO_B_SPEC` §4), batch di chunk, sovrapposto al decode: budget per token = `BW × t_token` = 12.6 GB/s × 66 ms ≈ **830 MB** [DERIVATO: BW PoC [MISURATO], t_token da 15 t/s [MISURATO]] vs domanda steady-state = crescita 34.8 KB/tok → **marginano ~4 ordini di grandezza**. La migrazione non rallenta mai un token; nel caso limite si ritarda il rebalance (degrado graduale di leva A, non di correttezza).
- **Larghezza PCIe reale (sensibilità)**: se uno slot è x4 (~4–6 GB/s effettivi [IPOTESI]): (1) i byte steady-state **non cambiano** (KB-scale); (2) cambiano i tempi one-shot: prefill 174k con pool in RAM = 6 GB/5 GB/s ≈ 1.2 s di TTFT extra, rebalance 217 MB ≈ 43 ms; (3) cambia la **soglia di spill** (il tier RAM diventa più "costoso" in tempo, non in byte → la soglia scende: più layer restano interamente VRAM) e il dimensionamento del pool pinned (più piccolo basta). Da misurare prima di congelare i numeri di soglia (Q1, §8).

## PARTE 4 — PLACEMENT POLICY A FOOTPRINT MINIMO

Ordine di attivazione (byte prima, banda dopo):
1. **Riduzione byte**: KV q8_0 (default attuale [MISURATO: tutti i run usano `-ctk q8_0 -ctv q8_0`]); layout chunk fisso B=32 (Parte 2). q4_0 solo dietro gate di accuratezza (Q4, §8) — dimezza `bpt` (2176→1152 B) e la soglia di spill, ma è una decisione di qualità, non di byte.
2. **Uso banda aggregata GPU0+GPU1**: pesi split dal balance solver esistente (equalizza la VRAM libera finale, pesi + pool KV full-ctx + MTP; [VERIFICATO: `common/fit.cpp:1298` `common_kvex_balance_vram`]); KV: tier per layer = home device first, altro GPU second, RAM terza.
3. **Spill su RAM**: solo oltre `C_spill`.

**Soglia di spill (derivata)**:
```
C_spill = (free0 + free1 - S_reserve) / (16 * bpt_kv)        [bpt_kv = 2176 B, q8_0]
```
dove `free_i` = VRAM libera dopo pesi+SSM+ring [misurabile a load], `S_reserve` = `S_sched_decode + context + pinned(16 MB) + F16_buf + margin(=1 chunk/tensor)` [DA MISURARE T1]. **Sotto `C_spill` il ramo RAM è SPENTO**: nessun slab pinned allocato, nessun branch CPU, nessun costo di parziali — overhead zero per costruzione (la policy è una decisione a ammissione, non un costo a token).

**Partizionamento GPU0/GPU1 — conflitto esplicito**: capacità (16 vs 12 GB) vs banda (288 vs 360 GB/s) sono in conflitto: la 3060 (dev1) ha banda maggiore ma capacità minore. Risoluzione: la metrica primaria (byte allocati totali) è **placement-neutra** — i pesi sono 16.34 GB comunque, il pool è `16×C×bpt` comunque → la scelta non cambia i byte. Si ottimizza quindi la secondaria (tempo) vincolata alla capacità: il solver equalizza la VRAM libera (comportamento esistente, conservato); il tier hot della KV segue il home device del layer. Non si introduce splitting per-banda dei pesi (would aumentare i confini hidden, §3.1, senza beneficio in byte).

**Transizione graduale (mai OOM hard)**:
- A ammissione: `C_prompt` noto → tier deciso; se `C_prompt > C_spill` i chunk oltre la capacità VRAM nascono direttamente nel tier RAM (H2D one-shot, §3.1 "append") — nessun movimento post-hoc.
- A metà generazione: se il ctx supera `C_spill` durante il decode (generazione lunga), rebalance in background: i chunk più vecchi (basso indice posizionale) migrano VRAM→RAM in batch sullo stream dedicato (§3.4); il decode continua; il degrado è solo la comparsa dei parziali sui layer ormai split (byte costanti, §3.2).
- Se la RAM non basta (tier RAM non allocabile): il chunk resta nel tier VRAM disponibile (finestra ridotta) oppure, all'ammissione della **prossima** sequenza, rifiuto deterministico con motivo esplicito. Mai fail a metà token.

## PARTE 5 — MERGE MULTI-BACKEND (strumento, non obiettivo)

Serve a tenere la KV nel proprio tier (leva B: 0 byte KV su PCIe) e a pagare solo parziali ridotti.

**Formula** (per layer, branch b sul tier e_b, chunk disgiunti C_b; `n_q` query, batch=1):
```
per branch:  m_b = max_j S_j ;  l_b = sum_j exp(S_j - m_b) ;  o_b = (1/l_b) sum_j exp(S_j - m_b) v_j ;  lse_b = m_b - log(l_b)
merge (f32, home):  M = max_b lse_b ;  w_b = exp(lse_b - M) ;  out = sum_b w_b * o_b / sum_b w_b
```
Quantità scambiate per branch: `q` (12.3 KB f16, n_q=1), `o_b` (12.3 KB f16), `lse_b` (96 B f32) → **24.7 KB/branch (n_q=1)**, 98.5 KB (n_q=4). [DERIVATO: 24×256×2 + 24×4]

**Perché non score o KV**: gli score sono `C×n_h` elementi (vs `n_h×d` dei parziali): a C=174k il rapporto è 174080/256 ≈ **680× più byte**; la KV è `C×n_kv×d` = peggio ancora. I parziali ridotti sono l'unico formato O(1) in C. Trasferire score o KV = sbagliato (dichiarato nel brief, confermato dai numeri).

**Byte per layer per token**: 2 branch (VRAM+RAM): Q→CPU 12.3 + out/LSE→home 12.4 = **24.7 KB**; 3 branch (2 VRAM + RAM, `P2P`=no): +2×(12.3+12.4) per la gamba doppia dell'altro GPU ≈ 73.5 KB. ×16 layer × `f_split` → steady state §3.2.

**Equivalenza**: il merge è esatto in f32 (stessa identità algebrica della softmax a somma partizionale); l'unico errore è l'arrotondamento f16 di `o_b`. Tolleranza dichiarata: max-abs su `out` ≤ 3e-3 (f16), cosine ≥ 0.9999 vs FA full sullo stesso KV q8_0; per il golden greedy si adotta la policy di tolleranza già documentata del progetto (max-abs logit 0.5, cosine 0.999, token agreement riportato, divergenza ammessa dopo la prima riga non identica — [VERIFICATO: `expert-stream/step4/RUNBOOK.md` §4]). La quantizzazione q8_0 è condivisa tra i due path (stesso pool) → non è una variabile del confronto.

**GQA**: lo stato (m, l, acc) è **per query head** (24 righe); il mapping KV head = `h/6` (gruppo di 6) è già nel dispatch del FA (gqa_ratio 6 [MISURATO: `KVEX_ARCHITECTURE` §5.1 "i 6 Q head del gruppo"]); i parziali coprono tutte le 24 righe → nessun traffico extra per GQA.

**Lato kernel**:
- FA nativo CUDA (`ggml/src/ggml-cuda/fattn.cu`): dà `out` normalizzato; **non espone LSE** (verificato: nessuna occorrenza di LSE in `ggml/src/ggml-cuda/`; nessun split-K/flash-decoding riutilizzabile nel tree). Il kernel flash-attention tiene già lo stato online (max/sum) per block → **variante minima**: 1 output tensor extra `lse [n_q, n_h]` f32 scritto a fine kernel (ordine di decine di righe). Invasività: **variante** (nuovo puntatore opzionale), non rewrite.
- Kernel custom KVEX (`src/kvex/kvex_fa_kernel.cu`): lo stato online è già esplicito nel codice (`m_run`, rescale per block, [VERIFICATO: righe 99–114]) → LSE = stessa variante minima.
- CPU: `ggml_compute_forward_flash_attn_ext_f16` esiste in `ggml/src/ggml-cpu/ops.cpp` (con reduce di parziali interni [VERIFICATO: riga 9362]) → variante LSE analoga; il branch RAM legge la pinned RAM senza PCIe (è il "compute sul posto").
- **Ordine di implementazione**: CUDA+CUDA prima (2 GPU), CUDA+CPU come caso degenerato. **Prefill fuori scope** (dichiarato): il merge serve solo il path decode/verify `n_q ≤ 4`.

## PARTE 6 — VERIFICA

1. **Test equivalenza isolato** (estensione di `src/kvex/kvex-host-attn-test.cpp`, pattern esistente): `merge(partials)` vs `attention_full` su KV sintetica + reale, N=2 e 3 rami, KV q8_0/f16, `n_q` ∈ {1,4}, GQA 24/4: assert max-abs ≤ 3e-3 e cosine ≥ 0.9999 (§5). Gate di merge **prima** di qualsiasi wiring.
2. **Golden greedy, seed fisso**: `--temp 0 --seed 42` (pattern dei run esistenti [VERIFICATO: RUNBOOK §2]), 512 token su 3 prompt (p1_tech/p2_code/p3_ita), dump logits per riga con l'infra esistente (`step4_dump.exe` + `check_20_6.py` [VERIFICATI]). **Decisione bit-exactness**: NON richiesta — l'ordine delle operazioni cambia (merge multi-branch vs FA singola, parziali f16). Criterio: (i) righe bit-identiche dove il layer-set è identico (tutti i layer single-tier → deve essere bit-identico al baseline: è un bug se non lo è); (ii) policy 0.5/0.999 sulle righe con merge attivo; (iii) catena token: identità obbligatoria sulle prime 64 righe, agreement ≥ 99% su 512, divergenza ammessa solo con margin top-2 < 1e-2 (riportato).
3. **CONTATORE DI BYTE (test automatizzato, non stima)**: instrumentazione a livello dei copy (punti di misura [DA VERIFICARE NEL TREE: funzioni di copy di `ggml/src/ggml-cuda` — `ggml_backend_buffer_copy`/path device; più i `cudaMemcpyAsync` del manager KVEX e dei flow MoE]): ogni transfer taggato `{dir (H2D/D2H/P2P), size, classe (hidden|partial|Q|kv-pool|metadata|weight), stream}`; aggregato per token generato (1 decode = 1 forward target + 0..3 draft). Test: run N token in steady state → assert A2 (sotto) e **classe `kv-pool` == 0 nel decode** (invariante; i byte di pool contano solo nelle classi prefill/rebalance).
4. **CONTATORE DI ALLOCAZIONI**: `cudaMemGetInfo` per device (pre-load, post-load, pre-prefill, steady decode) + working set host (pattern sampler 1 Hz del `matrix/REPORT.md` [MISURATO infra esistente]); curva peak_vs_ctx a {8k, 16k, 32k, 64k, 128k, 174k, 256k}; confronto obbligato con **vanilla alla stessa quant e contesto** (vanilla prealloca la KV su `-c`: 9.15 GB @256k [MISURATO layout] — il delta è il recupero leva A).
5. **Invariante attraversamenti**: conteggio confini GPU/CPU per forward = `n_bound` (hidden) + `f_split×16` (branch remote), assert stabile tra token consecutivi in steady state.
6. **Criterio di accettazione numerico (in byte, falsificabile)**:
   - **A1**: `alloc_tot(C) ≤ W + 16·C·bpt·(1 + 32/C) + S`, con `S` = `S_reserve` misurato (T1) + 16 MB pinned; scarto se eccede del >5%.
   - **A2**: `byte_pcie/token ≤ n_bound·(20 KB·gambe) + f_split·16·24.7 KB·n_q` (steady state), **e** `byte_kv_pool/token == 0` nel decode.
   - **A3**: `byte_migrazione/token (ammortizzato, 60 s) ≤ 2 × 34.8 KB` (nessun chunk trasferito più di una volta per fase; watermark).
   - **A4**: gate di equivalenza §6.1 + golden §6.2.
   - Rifiuto se **uno qualsiasi** fallisce. (tok/s è riportato, mai accettato/rifiutato su di esso.)

## PARTE 7 — DOVE NON CONVIENE (regimi derivati)

1. **`C ≤ C_fit` con pool interamente VRAM** (`C_fit = (free0+free1−S)/16/2176 B`): nessun layer split → parziali=0, migrazioni=0, tier RAM=0. La macchina mista attiva aggiungerebbe solo confini (≤80 KB/tok) + 16 MB pinned + 1.1 MB tabella **senza ridurre alcun byte** (la KV è già dove viene letta). Regime: FA nativo single-device (path gather-FA esistente); la policy deve **non** splitare layer single-tier (regola banale ma esplicita).
2. **`C_ram(layer)` in (0, 11.1k) con n_q=1, o (0, 46k) con n_q=4**: il merge costa più byte dello streaming della quota RAM (`24.7 KB > C_ram×2.176 KB`). In questa finestra il path streaming attuale (fill) è a byte inferiori: la policy mantiene il fill per quei layer (switch per-layer a runtime, entrambi i path coesistono già come flag). Il regime si sposta verso l'alto con n_q: con MTP (`n_q=4`) la finestra dove il merge non conviene è 4× più larga.
3. **RAM al limite** (osFree ~0.3 GB [MISURATO, macchina]): pool pinned 16 MB + tier RAM non allocabili → `C_spill` piccolo → `f_split→1` → parziali 16×24.7 = 395 KB/tok (n_q=1) **e** layers spinti su CPU: per un layer CPU-owned la KV è già in RAM → l'attention CPU diretta costa gli stessi byte del merge **meno** Q+parziali → il merge aggiunge byte senza ridurne. Regola: **mai splitare la KV di un layer CPU-owned**; se il tier RAM manca, restringere la finestra VRAM invece di accendere il branch CPU.
4. **Pesi non rientranti in 28 GB totali** (es. quant più alto: Q8 ≈ 27 GB + KV): layers CPU obbligatori → il compute misto sui layers CPU non risparmia byte (i pesi non si muovono: sono già sul posto); l'unico effetto è il confine hidden (40 KB/crossing). Regime in cui la leva B si applica solo alla KV dei layer GPU, e la leva A è dominata dai pesi (fuori dalle leve ammesse: segnalato, non progettato).

## PARTE 8 — QUESTIONI APERTE (richiedono misura o decisione)

1. **Q1 — Larghezza/BW PCIe reali per GPU** (x8/x16/x4; 12.6 GB/s misurato vs ~25 documentati su dev0; 55 GB/s documentati su dev1 > teorico Gen4 x16). Cambia: `C_spill` (in tempo), tempi one-shot, budget pinned. Misura: T1.
2. **Q2 — P2P GPU0↔GPU1**: su GeForce atteso assente; se presente, i confini e i branch cross-GPU dimezzano i byte (1 gamba). Misura: T1 (`cudaDeviceCanAccessPeer`).
3. **Q3 — `S_reserve` (sched compute buffer prefill vs decode)**: dimensione reale e policy di realloc del buffer sched. Decide il task T2 (potenziale GB-scale). Misura: T1. [DA VERIFICARE NEL TREE: `ggml/src/ggml-backend.cpp`, comportamento di `ggml_backend_sched_reserve`/alloc su grafi di dimensioni diverse]
4. **Q4 — KV q8_0 vs q4_0**: dimezza `bpt` e `C_spill` ma è un trade di qualità. Decisione utente + gate di eval (ppl/golden) prima di attivarlo. (Tipo esistente, dentro scope.)
5. **Q5 — Finestra hot = capacità vs recency**: in decode full-attention **tutto** il KV è letto a ogni token → la recency non esiste; la placement è puramente di capacità (tier per ammissione + rebalance alla crescita). Confermare di abbandonare qualsiasi politica LRU sui chunk (il LRU ha senso solo per gli esperti MoE, altro modello).
6. **Q6 — `F16_buf` del balance solver**: identità e dimensione [DA VERIFICARE NEL TREE: `common/fit.cpp` ~1623]; se è la materializzazione F16 della KV, è eliminabile con `--kvex-fa-q8` (esistente).
7. **Q7 — `C_d` (ctx draft MTP) e sua pool**: dimensione scelta dall'utente; il draft ha pool separato (1 layer) → entra in `S_reserve` come costo fisso piccolo.
8. **Q8 — Context shift / rewind sul pool**: comportamento attuale su seq_rm/shift [DA VERIFICARE NEL TREE: `src/kvex/` + `src/llama-kv-cache.cpp`]; se lo shift è supportato, definire la ri-rotazione one-shot (K post-RoPE) fuori percorso critico.

## PARTE 9 — TASK ATOMICI (ordinati per byte recuperati / sforzo)

**T1 — Strumentazione byte + misure fisiche** *(miglior rapporto recupero/sforzo: zero rischio, gate di tutti gli altri task, e le misure stesse determinano le soglie; recupera l'incertezza, non byte — ma ogni byte recuperato dopo dipende da qui)*
- Scopo: contatori byte (H2D/D2H/P2P, per classe, per token) + conteggio allocazioni peak + misure: larghezza/BW PCIe per GPU (pinned, 4 KB..1 GB, 2 direzioni), P2P, pinned vs pageable, CUDA context size, sched reserve (prefill vs decode), `F16_buf`.
- File: `ggml/src/ggml-cuda` (punti copy — [DA VERIFICARE NEL TREE il simbolo esatto]), `src/kvex/kvex-api.cpp` (hook manager), harness stile `expert-stream/step4/harness/` (pattern esistente), script di misura in `expert-stream/tools/`.
- Dipendenze: nessuna. Done verificabile: run decode 256 token che produce `bytes.json` per token (classe×dir×size) + `alloc.json` (peak per device per fase) + `hw.json` (tabella misure). Test: transfer sintetici di size note → contatore esatto; run flag-off identico al baseline (nessun overhead >1%). Rischio: basso (additivo, flag-gated). Revert: 1 commit.

**T2 — Right-sizing del compute buffer (separazione prefill/decode)** *(il solo item GB-scale residuo dopo pool+mat, se T1 lo conferma)*
- Scopo: il grafo decode non paga la reserve del grafo prefill (o: sched separati, o reserve ridefinita al grafo corrente con shrink).
- File: `ggml/src/ggml-backend.cpp` (sched buffer policy), `src/llama-context.cpp` (costruzione sched) — [DA VERIFICARE NEL TREE i punti esatti in T1].
- Dipendenze: T1 (dimensione misurata). Done: peak VRAM decode = reserve(decode grafo) + ε, TTFT prefill invariato, output bit-identico (nessun cambio numerico). Test: curva alloc T1 pre/post; golden 64 token. Rischio: medio (semantica del sched condivisa). Revert: flag unico (1 commit).

**T3 — Variante FA con LSE (CUDA nativo + custom KVEX + CPU)** *(abilita T4; invasività minima)*
- Scopo: output `lse [n_q,n_h]` f32 aggiuntivo dai 3 kernel (§5); nessun cambio di numerica dell'`out`.
- File: `ggml/src/ggml-cuda/fattn.cu` (variante), `src/kvex/kvex_fa_kernel.cu` (stato già esplicito [VERIFICATO righe 99–114]), `ggml/src/ggml-cpu/ops.cpp` (flash_attn_ext_f16).
- Dipendenze: T1 (harness). Done: test §6.1 (merge vs full, N=2,3) PASS su tutte le combinazioni; `out` bit-identico al kernel senza LSE. Test: equivalenza isolata + compute-sanitizer. Rischio: medio-basso (variante additiva, puntatore opzionale). Revert: 1 commit per kernel.

**T4 — FA pool-direct multi-tier + merge (il core del design target)**
- Scopo: l'attention legge i chunk del pool via block-table (nessun mat buffer, nessun fill O(ctx)); i layer multi-tier producono parziali per tier e il merge f32 sul device home; Q replicato solo sui branch remoti.
- File: `src/kvex/` (kernel chunk-table + merge op, `kvex-api.h` esteso), `src/llama-kv-cache.cpp` (wiring pool), grafo (`src/llama-graph.cpp`).
- Dipendenze: T3. Done: §6.1 + §6.2 (righe single-tier bit-identiche; righe merge tollerate); A2/A3 in regime; mat buffer non allocato (A1). Test: harness esteso (casi multi-tier sintetici), golden greedy. Rischio: alto (kernel nuovo con addressing a tabella — il finding §5.1 di `KVEX_ARCHITECTURE` avverte: il kernel custom esistente è 10–12× il nativo in traffico DRAM senza GQA sharing → la variante DEVE fare GQA packing come il nativo [MISURATO/DERIVATO lì]). Revert: flag (path mat esistente resta).

**T5 — Pool a 3 tier + motore di rebalance + soglie**
- Scopo: tier {GPU0, GPU1, RAM} per chunk; ammissione con `C_spill` (§4); rebalance batch su stream dedicato (fuori critical path, §3.4); pool pinned 16 MB riusabile; metadati fill da pageable a pinned.
- File: `src/kvex/kv_stream_manager.*` (estensione dei tier esistenti [VERIFICATI]), `common/fit.cpp` (estensione del balance solver: pool per device + soglia), server (ammissione).
- Dipendenze: T1 (BW, P2P, `S_reserve`), T4 (i branch usano i tier). Done: A1 con `C` fino a 256k senza OOM; A3; nessuna migrazione sul critical path (invariante §6.5); under `C_spill` zero byte extra vs T4 (regime 1, §7). Test: scenario di crescita oltre soglia a metà generazione; scenario RAM piena (regime 3, §7) → degrado graduale, no crash. Rischio: medio (stato del manager, race su chunk in migrazione). Revert: flag (pool single-tier).

**T6 — Branch CPU (caso degenerato) + regole anti-split**
- Scopo: branch RAM via `ggml-cpu` FA+LSE (KV letta in RAM, 0 byte KV); regola: layer CPU-owned mai split; layer con `C_ram` sotto break-even → path fill (regime 2, §7).
- File: `ggml/src/ggml-cpu/ops.cpp` (LSE, già in T3), `src/kvex/` (dispatch branch), policy di ammissione (T5).
- Dipendenze: T3, T5. Done: §6.2 con layer CPU-owned e layer split-RAM; byte A2 rispettati nel regime 3. Test: golden mixed (policy 0.5/0.999 [VERIFICATA: RUNBOOK §4]). Rischio: medio-basso. Revert: flag.

**T7 — Suite di verifica finale (gate A1–A4)**
- Scopo: cristallizzare i test §6 in un suite automatizzato (estensione del pattern `check_20_6.py` + `kvex-host-attn-test`), run di accettazione su {8k…256k} × {vanilla, KVEX-target}.
- File: `tests/kvex/` (nuovo, pattern `src/kvex/kvex-host-attn-test.cpp`), `expert-stream/step4/check_20_6.py` (riuso).
- Dipendenze: T1–T6. Done: `DONE.txt`/`FAILED.txt` con A1–A4 espliciti per riga; confronto vanilla vs target nella stessa build. Test: se stesso (il suite è il test). Rischio: basso. Revert: n/a (solo test).

---

### Note di onestà (anti-allucinazione)
- Tutto ciò che è [MISURATO] cita il luogo: GGUF (lettura diretta, script in `D:\Temp\opencode/gguf_meta.py`), `docs/KVEX_ARCHITECTURE.md`, `docs/MODULO_B_FINDINGS.md` §4, `expert-stream/matrix/REPORT.md`, `expert-stream/step4/RUNBOOK.md`.
- I [DERIVATO] riportano formula+input nella tabella. Gli [IPOTESI DA VALIDARE] e [DA MISURARE] sono tutti assegnati a T1 (Q1–Q3, Q6).
- I numeri di tok/s citati (15.1, 8.23, 21.97 t/s) provengono da run sul modello MoE diverso (Flash-Next) e sono usati **solo** come anchor di budget temporale (66 ms/token) e di saturazione RAM — mai come baseline del 27B.
- Fuori scope, segnalato in una riga: il kernel FA pool-direct DEVE riusare il GQA packing del nativo o perde 10–12× in traffico DRAM (`KVEX_ARCHITECTURE` §5.1) — non è una proposta di nuova quantizzazione né di speculative decoding; è un vincolo di correttezza del traffico.