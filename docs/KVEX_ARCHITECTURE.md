# KVEX - SCHEMA ARCHITETTURA (pool + path materializzato)

Stato: riferimento operativo per l'ottimizzazione. Compagna di `MODULO_B_FINDINGS.md`.

Scopo: (1) schema a blocchi del flusso dati di un token di decode, (2) descrizione
dettagliata di ogni blocco e del suo ruolo, (3) costi stimati dei flussi dati a 7k /
68k / 256k di contesto. Numeri: [mis] misurato, [anc] anchor, [stima] modello da validare.

Configurazione di riferimento: Qwen3.8-27B ibrido (64 layer: 48 SSM + 16 attn, GQA
24/4, head_dim 256), KV q8_0, ctx 174080, 2 GPU (dev0 = 4060 Ti 16 GB, dev1 = 3060
12 GB), MTP (1 attn layer draft), mat_streams = 1.

Costanti del meccanismo:

| Parametro | Valore |
|---|---|
| bpt (byte/tok/tensore, q8_0) | 1088 B |
| cblk (token/chunk) | 32 |
| chunk_raw | 34,816 B |
| ring | 544 tok = 512 ubatch + 32 chunk queue |
| tensori pool | 32 main (16 layer x K+V) + 2 draft |
| mat buffer | mat_ctx x bpt per tensore: 189.4 MB @ 174080 (K+V: 378 MB/device) |
| pool VRAM @ 68k / 256k (raw) | ~2.5 GB / ~9.4 GB (comp: ~1.3 / ~4.7, LZ4 ~2:1 [stima]) |
| weights | ~14.3 GB (dev0 ~7.2, dev1 ~7.1) |

---

## 1. Risorse fisiche

| Risorsa | Specifica | Note |
|---|---|---|
| GPU dev0 | 4060 Ti 16 GB, GDDR6 288 GB/s (bus totale, read+write) | 9 layer main + 1 layer draft |
| GPU dev1 | 3060 12 GB, GDDR6 360 GB/s | 7 layer main |
| RAM (sistema) | pinned, on-demand | tier di overflow del pool + metadati + scratch |
| CPU | orchestrazione, LZ4 CPU, metadati | sync puntuali, nessun lavoro pesante in coda |
| PCIe dev0 | **PCIe 4.0 x8** (~25 GB/s effettivi) | x8 non x16: l'overflow RAM tier e' 4-5x piu' lento del D2D |
| PCIe dev1 | PCIe 4.0 x16 (~55 GB/s effettivi) | |

Bande di riferimento:

| Trasferimento | Max teorico | Effettivo atteso |
|---|---|---|
| D2D copy (4060 Ti) | ~144 GB/s payload (la copia legge E scrive: 2N sul bus) | ~90-120 GB/s payload |
| D2D copy (3060) | ~180 GB/s payload | ~120-150 GB/s payload |
| H2D PCIe x8 (4060 Ti) | ~32 GB/s | ~25 GB/s |
| H2D pageable (piccoli array) | - | overhead API ~10-30 us/call, banda irrilevante |

---

## 2. Schema a blocchi

Flusso dati di un token di decode. Frecce etichettate = trasferimento + costo.

```
+===============================================================================+
| [DECODE]  MTP step = 1 forward target (n_q fino a 4) + 0..3 forward [DRAFT]  |
+================+==============================================================+
                 |
                 |  (i layer si susseguono; ogni layer ATTN esegue il flusso di
                 |   destra, ogni layer SSM solo l'aggiornamento di stato)
                 v
+---------------------------------------------------------------+
| [LAYER SSM] x48 (main)                                        |
|   stato ricorrente in-place, no KV cache, O(1)/token          |
|   ~80% della baseline per token, pagata anche da vanilla      |
+---------------------------------------------------------------+
                 |
                 v
+---------------------------------------------------------------+
| [LAYER ATTN]  x16 (main)  +  x1 (draft MTP, stesso flusso)    |
|   x -> Q, K, V                                                |
+----+----------------------------------------------------------+
     |                                                        |
     | Q                                                      | K,V dei nuovi token
     |                                                        v
     |                                       +---------------------------+
     |                                       | [RING] (VRAM)             |
     |                                       |   544 tok = 512 ubatch +  |
     |                                       |   32 chunk, per           |
     |                                       |   (layer, device)         |
     |                                       |   write 2.2 KB/tok/layer: |
     |                                       |   D2D ~0 ms               |
     |                                       +--+-------------------+----+
     |                                          |                   |
     |              chunk pieno (ogni 32 tok)   |                   | [TAIL]
     |                                          v                   |   ultimi <32
     |                                +-----------------+           |   tok, ancora
     |                                | [COMP]          |           |   nel ring:
     |                                |   nvCOMP LZ4 GPU|           |   copy raw
     |                                |   (fallback     |           |   D2D, <0.1 ms
     |                                |    CPU LZ4)     |           |
     |                                +--------+--------+           |
     |                                         |                   |
     |                                         v                   |
     |                                +-----------------+           |
     |                                | [POOL]          |           |
     |                                |  [TIER VRAM]:   |           |
     |                                |   CUDA pool per |           |
     |                                |   device, chunk |           |
     |                                |   di 32 tok     |           |
     |                                |  [TIER RAM]:    |           |
     |                                |   slab pinned,  |           |
     |                                |   overflow      |           |
     |                                +--------+--------+           |
     |                                         |                   |
     |                                         | [FILL] ogni token,
     |                                         | O(ctx):
     |                                         |  raw:  [GATHER]
     |                                         |        1 launch / 128 chunk
     |                                         |  comp: nvCOMP
     |                                         |        decompress / 128
     |                                         v                   v
     |                                +---------------------------+
     |                                | [BUFFER] (mat)            |
     |                                |   contiguo, full ctx,     |
     |                                |   per (cache, device),    |
     |                                |   riscritto ogni token    |
     |                                +---------------+-----------+
     |                                            |
     v                                            v
+---------------------------------------------------------------+
| [FA]  flash attention nativa ggml (view su [BUFFER])          |
|   read C x 34.8 KB/tok (7k ~2 ms, 68k ~10, 256k ~36 [stima])  |
+---------------------------------------------------------------+
     |
     v
 out attn -> layer successivo

===============================================================================
 [CPU] (host) - sync puntuali, fuori dal percorso critico GPU:
   - probe del tier (worst-case size) prima di ogni [COMP]
   - array metadati cptrs/csz (pageable): H2D per batch di 128 chunk
     ad ogni fill (K e V alternano lo scratch: rebuild ad ogni fill)
   - LZ4 CPU per i chunk che vanno in [TIER RAM]
   - stream sync + status D2H solo se un chunk nuovo ha cambiato i metadati
 [RAM] (sistema):
   - [TIER RAM] del pool (slab pinned growable)
   - scratch host: h_raw, h_comp, h_fill_* (array metadati)
 [WEIGHTS] (~14.3 GB, split dev0/dev1):
   - letti a ogni forward da tutti i layer: la baseline BW del decode
===============================================================================
```

Nota: [POOL], [RING] e [BUFFER] esistono per (layer, stream, tensor): 32 entry per
cache main (16 layer x K+V) + 2 per cache draft. Lo schema mostra un layer.

---

## 3. Descrizione dettagliata dei blocchi

### DECODE
Cosa: una passata forward. Con MTP un step = 1 forward target (n_q = 1..4
posizioni verificate insieme) + fino a 3 forward [DRAFT].
Ruolo: contiene tutti gli altri blocchi. Il costo per token = costo step /
lunghezza media accettata (L = 2.43 a 68k [mis], 2.82 a 7k [mis]).
Note: il forward target a n_q=4 esegue 4 aggiornamenti di stato SSM (uno per
posizione): la parte ricorrente scala con n_q, la lettura dei weights no.

### LAYER SSM (48 layer main)
Cosa: layer a stato ricorrente, no KV cache: lo stato vive in VRAM e viene
aggiornato in-place a ogni posizione.
Ruolo: la massa del modello. ~80% della baseline per token (~25-28 ms [stima]
da vanilla 31 ms/tok a 7.5k [mis]).
Costo: O(1)/token, indipendente dal contesto. Non e' un costo KVEX: vanilla lo
paga uguale. E' il pavimento irriducibile del decode.

### LAYER ATTN (16 main + 1 draft)
Cosa: layer di attenzione con KV cache. Produce Q, K, V; K,V vanno nel [RING],
Q nel [FA].
Ruolo: l'unico layer che tocca il meccanismo KVEX. Ogni layer ha il proprio
[RING], la propria entry di [POOL] (K e V separati) e usa il [BUFFER] e il [FA]
condivisi del device.
Costo: K,V write nel ring: 2.2 KB/tok/layer, D2D, ~0.

### RING
Cosa: tensori k/v del layer ridotti a 544 token (512 ubatch + 32) in VRAM, per
(layer, device). I token recenti vivono qui; il resto vive nel [POOL].
Ruolo: buffer di scrittura dei nuovi token (set_rows del grafo) + sorgente del
[TAIL] e dei chunk in fase di [COMP]. E' l'unico store che il grafo llama.cpp
scrive direttamente: il pool e' trasparente al core.
Costo: write 2.2 KB/tok/layer x 16 layer = 35 KB/tok, D2D: ~0 ms.
Dimensione: 544 tok x 1088 B x 32 tensori = ~18.8 MB totali. Trascurabile.

### COMP
Cosa: compressione LZ4 dei chunk completi. GPU (nvCOMP) per i chunk del
[TIER VRAM], CPU (LZ4) per i chunk del [TIER RAM]. Fallback: se nvCOMP fallisce
(device OOM) la compressione del device passa in CPU fino a free/reset.
Ruolo: riduce i byte del pool (~2:1 [stima]) e decide il tier. Si attiva ogni
32 token per (layer, stream, tensor), non a ogni token: e' ammortizzato.
Costo per token (ammortizzato): ~90-100 KB di traffico bus (staging + write
pool) + eventuale D2H PCIe per il suffisso RAM: <0.01 ms. Trascurabile.
Tutte le righe di costo della compressione misurate (-22%/-37% a 7-15k) sono
della decompressione nel [FILL], non di qui.

### POOL (+ TIER VRAM / TIER RAM)
Cosa: lo store permanente del contesto completo, a chunk di 32 token. Per
(layer, stream, tensor): lista di puntatori (off), size (n_comp) e tier.
[TIER VRAM]: CUDA memory pool per device, device-matched (il chunk vive sul
device del layer). [TIER RAM]: slab pinned growable (shrink su alloc failure).
Ruolo: e' il contesto. Il pool e' append-only in decode; rewind/reset liberano
i chunk. VRAM prima, RAM al secondo (no eviction, no token drop).
Costo: occupazione 68k: raw ~2.5 GB, comp ~1.3 GB [stima]; 256k: raw ~9.4 GB,
comp ~4.7 GB [stima]. Il risparmio VRAM della comp e' ~1.3 GB a 68k (~4.5% dei
28 GB) e ~4.7 GB a 256k (~16-18%).

### GATHER
Cosa: kernel CUDA raw (kvex_raw_gather_kernel): 1 block/chunk, copia il chunk
dalla slot del pool alla posizione contigua del [BUFFER]. uint4 (16 B) + coda
byte. L'equivalente raw della decompressione batched.
Ruolo: il [FILL] in modalita' raw pool (senza compressione).
Costo: vedi [FILL] (e' la parte raw del FILL).

### FILL
Cosa: la materializzazione del contesto nel [BUFFER], eseguita a ogni token per
ogni (layer, stream, tensor). raw: [GATHER] batch di 128 chunk (1 launch per
batch). comp: nvCOMP decompress batch di 128 chunk. Poi [TAIL] dal ring.
Ruolo: rende il [BUFFER] contiguo per il [FA] nativo. E' O(ctx) per token:
il collo di bottiglia strutturale del path materializzato.
Costo (per token, 16 layer main, bus = C x 69.6 KB):
- raw: anchor 97.7k: 1.81 ms/layer (K+V, dev0) [anc] -> 29 ms/tok (x16) o
  ~26.5 con lo split 9 dev0 + 7 dev1 (3060 piu' veloce). Banda effettiva
  ~235 GB/s di bus = 82% del peak 4060 Ti: a ctx grandi il fill e'
  bandwidth-bound. La pendenza 0.8 ms/1k misurata a 7-15k [mis] era dominata
  dall'overhead per batch a ctx piccoli (H2D metadati pageable + 1 launch per
  128 chunk) e non si estende: modello corretto ~0.3 ms/1k + 2-3 ms fissi ->
  68k ~22 ms, 174k ~55 ms, 256k ~80 ms [stima].
- comp: 68k ~177 ms/token [anc: 11.06 ms/layer x 16], pendenza ~2.6 ms/1k,
  256k ~660 ms [stima]. nvCOMP decompress realizza ~13.5 GB/s di output
  decompresso [anc]: e' compute-bound, non BW-bound. ~6x piu' lento del fill
  raw a parita' di ctx [anc/anc].

### BUFFER (mat)
Cosa: buffer contiguo full-ctx per (cache, device), raw store type, condiviso
tra i layer (ogni layer lo sovrascrive). K e V: 2 buffer da mat_ctx x bpt.
Ruolo: scratch di materializzazione: il [FILL] lo riscrive a ogni token, il
[FA] lo legge. Non torna mai nel pool (scratch, non store).
Costo: occupazione 174080 ctx: 189.4 MB/tensore x 2 (K,V) x 2 device = 756 MB
main + 378 MB draft = ~1.1 GB [mis layout]. Fisso, non scala col contesto
usato (scala col -c).

### TAIL
Cosa: la coda parziale (< 32 token) ancora nel [RING], copiata raw nel
[BUFFER] a ogni fill (D2D, con gestione wrap del ring).
Ruolo: completa il [BUFFER] oltre i chunk completi.
Costo: < 35 KB/tok/tensore, D2D: <0.1 ms. Trascurabile.

### FA
Cosa: flash attention nativa ggml (ggml_flash_attn_ext) su view del
[BUFFER]. Nessun kernel custom: e' il FA standard del backend CUDA.
Ruolo: l'operazione di attenzione vera. Legge Q + K,V dal [BUFFER].
Costo: read C x 34.8 KB/tok (32 tensori): 7k ~1-2 ms, 68k ~10 ms, 256k ~36 ms
[stima a ~250 GB/s]. Nota: vanilla paga lo stesso read (sulla KV cache
nativa): non e' un costo KVEX.

### DRAFT (MTP)
Cosa: il modello draft MTP: 1 layer attn (con proprio ring/pool/buffer/FA,
cache separata) + modulo MTP (condivide i weights principali).
Ruolo: genera fino a 3 token draft per step; il target li verifica in un
singolo forward (n_q fino a 4).
Costo: per draft forward: 1/16 del fill main + 1/16 del FA + ~3-5 ms di
compute [stima]. A 68k: ~3-4 ms x 3/step. Il valore del MTP cresce col
contesto: l'overhead O(ctx) del fill si ammortizza su L ~ 2.4-2.8 token/step.

### CPU
Cosa: il host. Fa: probe del tier (worst-case) prima di ogni [COMP],
costruzione array metadati (cptrs/csz, pageable), H2D degli array per batch,
LZ4 CPU (suffisso RAM), sync puntuali (stream sync al chunk nuovo, status D2H
solo se metadati changed).
Ruolo: orchestrazione. Non e' sul percorso critico GPU in steady state: i
sync si attivano solo quando un chunk nuovo cambia i metadati (ogni 32 token).
Costo: H2D metadati del fill: 8 B/chunk (raw; 32 B comp), pageable, per batch
di 128: a 68k 544 call/token. Incluso nella pendenza del FILL raw (0.8 ms/1k).
Candidato di ottimizzazione: array pinned + batch unico (vedi sezione 6).

### RAM (sistema)
Cosa: memoria host: slab pinned del [TIER RAM], scratch (h_raw, h_comp,
h_fill_*), array metadati.
Ruolo: overflow del pool (no token drop) + staging dei metadati.
Costo: i chunk del TIER RAM entrano nel fill via H2D PCIe (x8 su dev0: ~25
GB/s, 4-5x piu' lenti del D2D). Monitorare ram_chunks nella riga anchor: se
> 0, parte del costo misurato e' PCIe, non meccanismo.

### WEIGHTS
Cosa: i weights del modello (~14.3 GB) in VRAM, split dev0/dev1.
Ruolo: letti a ogni forward da tutti i layer: la baseline BW del decode
(~25 ms [stima]: max(7.2 GB/288 GB/s, 7.1 GB/360 GB/s)).
Costo: fisso, indipendente da contesto e da KVEX. Pavimento condiviso con
vanilla.

### GPU / VRAM / PCIe
Vedi sezione 1. I tre vincoli fisici del sistema: (a) banda VRAM 288/360 GB/s
(FILL, FA, SSM), (b) VRAM residua 9/5 GB (pool + mat buffer + compute),
(c) PCIe x8 su dev0 (TIER RAM + metadati).

---

## 4. Sequenza ordinata di un token di decode (steady state)

Per ogni layer ATTN (16 main, poi 1 draft nei forward draft):

1. x -> Q, K, V (compute, VRAM)
2. K, V nuovi token -> [RING] (set_rows, D2D, ~0)
3. se un chunk di 32 e' completato: [COMP] ring -> [POOL]
   (probe tier, staging, compress, write slot; ammortizzato 1/32 tok)
4. [FILL]: [POOL] (chunk, VRAM o RAM tier) + [RING] (tail) -> [BUFFER]
   (O(ctx); raw: gather, comp: decompress; H2D metadati per batch)
5. [FA]: Q + [BUFFER] -> out attn
6. out attn -> layer successivo

I layer SSM (48): aggiornamento di stato in-place, nessun passaggio 2-5.

---

## 5. Costo totale per token (tabelle)

Misure di riferimento (frogger, contesto medio ~7-15k, stessa build):

| Run | 1 file (ms/tok) | 2 file (ms/tok) | Note |
|---|---|---|---|
| vanilla+MTP (7.5k) | 31.2 [mis] | 24.3 [mis] | la "no-MTP" era etichettata male: MTP attivo |
| KVEX raw+MTP (7.5k) | 39.2 [mis] | 31.4 [mis] | L=2.82, acc 0.606; nuova run: 14.264 @ 26.05 |
| KVEX comp+MTP (7.5k) | 50.3 [mis] | 49.8 [mis] | delta comp-raw: 11-19 ms/tok |
| vanilla+MTP @ ~93k | ~50 [mis, ~20 t/s] | - | run lunga |
| vanilla+MTP 98.7k->106.3k | 53.3 [mis, 18.75 t/s] | - | tg_3s 15.8-23.5 (varianza MTP) |
| KVEX raw+MTP, start 97.0k | 75.8 [mis, 13.2 t/s] | - | anchor: fill 1.81 ms/layer, vram_chunks=97728, ram_chunks=0 |
| KVEX comp+MTP @ 68k | 152 [mis] (step ~370 ms) | - | acc 0.477, L=2.43, fill 177 ms [anc] |

Finding chiave (run 97k): delta KVEX-vanilla ≈ 25 ms/tok ≈ fill misurato
(26.5-29 ms/tok anchor, +draft ~2): **la penalizzazione del meccanismo e'
tutta nel fill, nessun costo nascosto**.

Nota corretta: vanilla+MTP gira a 174k (l'ipotesi "MTP non attivabile per
VRAM piena" era sbagliata).

Predisizione 68k raw+MTP (metodo delta: step comp 370 - fill comp 177 + fill
raw 22 = 215 ms/step -> /2.43): **~11 t/s [stima]**.

Predisizioni 256K (fill da modello corretto, L=2.4):

| Configurazione | fill/step [stima] | totale (ms/tok) [stima] | t/s [stima] | VRAM |
|---|---|---|---|---|
| mat raw (stato attuale) | ~85 | ~114 | ~8.8 | pool 9.4 + mat 1.7: non sta [da verificare] |
| mat comp (stato attuale) | ~780 | ~405 | ~2.5 | pool 4.7 + mat 1.7: sta |
| gather-FA raw | 0 (FA legge il pool) | ~83 | ~12 | pool 9.4, senza mat: libera 1.7 GB |
| gather-FA comp | decompress ~660 (throughput nvCOMP invariato) | ~340 | ~3 | pool 4.7: sta |

A 174k: vanilla ~16 t/s, KVEX mat-raw ~11.5, gather-FA raw ~15.5-16 (circa
vanilla) [stima].

Il vincolo a 256K e' la VRAM, non la velocita': il pool raw occupa gli stessi
byte della KV cache vanilla (9.4 GB) + 1.7 GB di mat buffer in piu'. Il gather-
FA elimina il mat buffer e il costo O(ctx) del fill: e' il passo
architetturale successivo. Nota: la decompress nvCOMP e' un muro di throughput
(~13.5 GB/s [anc]): spostarla dentro il FA (gather-FA comp) non la elimina.

### 5.1 Gap kernel FA custom vs nativo (NON misurato, da validare)

Nessun A/B diretto kernel-vs-kernel e' mai stato eseguito. I dati esistenti
sono indiretti: il custom op di streaming "collassa da 282 a 67 t/s su 20k"
in prefill (MODULO_B_FINDINGS 12.1, include decompress+dequant+streaming) e
il PoC decode era PCIe-bound (8.6 GB/s, il kernel nascosto dietro l'H2D).

Analisi strutturale dal codice (kvex_fa_kernel.cu vs fattn.cu):
- custom: 1 block per (query, head) = 24 block a n_q=1; dequant q8_0->F16 in
  pass separata (round-trip globale); i 6 Q head sullo stesso KV head
  rileggono i suoi K/V -> ~6x x 2x = 11-12x i byte unici in DRAM quando il
  working set
  supera L2 (48 MB: completo sopra ~47k ctx, nascosto sotto ~12k)
- nativo: Q8_0 nativo (dequant in-kernel) + GQA packing completo: sul dispatch
  reale (fattn.cu, Ada, gqa_ratio 6 > 4) ncols=8, i 6 Q head del gruppo
  condividono un solo carico K -> ~1x i byte unici
- -> a 68k+ il custom e' ~10-12x il nativo in traffico DRAM. A 97.7k: custom
  ~10-13 ms/layer (2.4 GB letti, FA pass) + dequant pass vs nativo ~0.9-1.0
  ms/layer (0.21 GB, 1x)

Conseguenze:
- riutilizzare il kernel custom esistente per il gather-FA: NON fattibile a
  68k+ (il solo FA ~160-210 ms/step a 97.7k -> ~8 t/s, peggio dello stato
  attuale)
- il gather-FA richiede un kernel nuovo: GQA sharing (ncols=8, come il
  nativo) + dequant q8_0 in-kernel + addressing a tabella di chunk. Il
  beneficio (risparmio fill ~10-12 ms/tok a 97.7k, ~35 a 256k) vale a
  condizione di leggere ~1x i byte unici come il nativo: a 2x il FA raddoppia
  (~+5 ms/tok a 97.7k) e mangia meta' del guadagno

Test di validazione proposto (estensione di kvex-host-attn-test): A/B a
parita' di dati (q8_0, C=96k, n_q=1, GQA 24/4, hd 256): (a) op FA nativo su
buffer contiguo (K->ne[1] multiplo di 256, come nel mat path), (b) kernel
custom esistente (dequant + FA F16) -> rapporto atteso ~10-12.

### 5.2 Gather-FA (implementato): il FA nativo legge il pool

Design "pool contiguo + vista densa". Niente mat buffer, niente fill O(ctx):
il FA nativo legge il contesto direttamente dal pool raw.

Layout: un pool per layer (K e V separati), allocato a boot a dimensione
piena, solo VRAM (niente tier RAM, niente grow). Tensori ggml
[head_dim, n_head_kv, pool_ctx, n_stream] store type, byte-identico al layout
del mat buffer (quindi il dispatch del FA e' identico). pool_ctx = ceil_cblk
del ctx, sempre >= n_kv. Il token t dello stream s (assoluto) vive a
(s*pool_ctx + t)*bpt.

Scrittura:
- chunk completi: al tempo dell'append (ogni 32 token), copia H2D (store
  host) o D2D (ring) direttamente allo offset fisso del pool. Niente
  compressione, niente metadati: n_comp = chunk_raw, tier 0.
- coda parziale (< 32 token): il fill op la copia nel pool a ogni token
  (tail-only: ~35 KB, trascurabile).

Letura: il grafo costruisce una vista 4D del pool [head_dim, n_kv,
n_head_kv, n_stream] (offset s0*nb[3]: il pool e' a stream assoluti, il
ubatch copre s0..s0+ns-1) e la passa a ggml_flash_attn_ext. Il fill op
restano nel grafo per la coda.

Gate e vincoli:
- flag --kvex-gather-fa, off di default. Con --kvex-comp-kv il flag e'
  ignorato con warning (il pool e' raw-only; la decompress nel FA non e'
  fattibile oggi: muro nvCOMP ~13.5 GB/s).
- richiede --kvex-mat-streams > 0 (il fill op riuso il gate del path mat).
- alloc fallita a boot -> log loud + fallback al path mat (mat buffer
  allocato di nuovo).
- layer con KV condivisa: ogni il ha il proprio pool (duplicato, dati
  identici); il secondo il casca sul mat path (comportamento corretto,
  non ottimizzato).
- i layer draft MTP hanno cache separata -> pool proprio (1 layer).

Costo atteso (256K): pool 9.4 GB (stesso byte della KV cache vanilla),
senza i 1.7 GB del mat buffer. Fill ~0 (solo tail). FA invariato.
Predizione: ~12 t/s a 256K, ~15.5-16 a 174k (circa vanilla) [stima, da
validare con run A/B].

Verifica:
- riga anchor: il fill mostra ~0 ms/layer (solo tail); i chunk densi
  contano come vram_chunks (tier 0).
- test standalone: 5 casi nel modo raw di kvex-host-attn-test (byte del
  pool == byte dello store a offset fissi, chunk incrementali, multislot
  s0=1 che verifica l'offset a stream assoluto, store su ring D2D).

---

## 6. Punti caldi e candidati di ottimizzazione (da discutere)

1. Overhead per batch del FILL raw (H2D metadati pageable + 1 launch per 128
   chunk: 768 call/token a 97.7k). Corretto dall'anchor 97.7k: il fill e' gia'
   a 82% del peak bus, quindi il guadagno e' ~4-5 ms/tok a 97k (non il 2x
   stimato col modello vecchio). Candidato: 1 H2D unico (array pinned) + 1
   gather launch con n_ch block per tensore nel caso tutto-VRAM. Il batch
   resta solo per i chunk RAM tier. Guadagno reale, ma secondario rispetto al
   gather-FA (che elimina l'intero fill).
2. Array metadati pageable (h_fill_*): passare a pinned riduce il costo per
   call da ~10-30 us a ~2-5 us.
3. nvCOMP decompress ~13.5 GB/s output [anc]: il muro della comp a ctx alti.
   A 256K rende il mat comp invivibile (~660 ms/tok). Opzioni: decompress
   incrementale (solo i chunk nuovi + riuso del resto del buffer), o
   gather-FA che decomprime per block di FA.
4. [TIER RAM] su PCIe x8 (dev0): 4-5x piu' lento del D2D. Il pool raw e' 2x
   piu' grande del comp: l'overflow arriva prima. Monitorare ram_chunks
   (anchor); se > 0 in una run, parte del costo e' PCIe.
5. Mat buffer ~1.1 GB a 174k: fisso, accettabile, ma da tenere in conto nel
   bilancio VRAM a 256K (stesso: scala col -c, non col contesto usato).
6. Thermal: run lunghe (3-16 min) a 165 W -> i t/s misurati sono a regime
   throttled. Confronti A/B solo a parita' di durata/build.

---

## 7. Anchor e validazione

Riga anchor (stderr, ogni 32 forward, layer 0 cache 0):

```
[KVEX] anchor (last 32 fwd, dev 0): ctx=68590 host=1.36ms gpu=11.06ms per layer (x16 layers) vram_chunks=68576 ram_chunks=0
```

- gpu = tempo GPU del fill (K+V, chunk + compress write) del layer 0,
  media su 32 forward. x n_layer attn = fill totale per token.
- host = tempo host della chiamata (metadati + H2D + sync).
- vram_chunks / ram_chunks = conteggio tier (somma su tutti i tensori della
  cache): se ram_chunks > 0, parte del fill passa via PCIe.

Misura mancante proposta: byte usati del pool (ev.used) nella riga anchor, per
rendere esatto il risparmio VRAM comp vs raw (oggi stima LZ4 ~2:1).
