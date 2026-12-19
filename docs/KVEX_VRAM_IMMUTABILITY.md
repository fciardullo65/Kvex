# Indagine: immutabilita' dei chunk VRAM dopo lo spill RAM

Checkpoint persistente dell'indagine (task USER del 2026-12-16). Solo
ispezione / strumentazione / misura / report: NESSUN cambio alla policy di
allocazione, NESSUN fix correttivo prima della root cause dimostrata.
Riferimenti: `docs/KVEX_T4_CHECKPOINT.md` (stato generale), config di
riferimento = comando canonico dell'utente (gather-FA, q8_0, MTP,
--parallel 2, --kvex-mat-streams 2, dual GPU).

Modello di riferimento: Qwen3.8-27B IQ4_XS, DK=DV=256, 4 KV head, 64+1
layer (16 layer attn nel trunk: 3,7,...,63), KV q8_0.

## 0. Domanda e osservazioni baseline (USER)

Ipotesi da verificare: "dopo che il pool gather-FA tracima nell'arena RAM,
i chunk VRAM vengono riscritti" (traffic imprevisto / slowdown).

Osservazioni baseline fornite dall'utente (run GPU, log anchor):
- ctx 65593 -> 67001 con ram_chunks 12 -> 480;
- incremento RAM per 128 token: 48 -> 44 -> 40 (decrescente);
- identita' osservata: vram_chunks + ram_chunks == ctx - 25 (consistente).

## 1. Semantica dei contatori anchor [ANALISI CODICE, completa]

Sorgente: `src/kvex/kv_stream_manager.cu`, `anchor_print` (1739-1757),
chiamato da `fill_mat` (1848-1877) solo per il layer anchor (cache 0,
lidx 0), ogni 32 fill (`++anchor_count % 32 == 0`).

Cosa contano ESATTAMENTE:
- somma su TUTTI i layer della cache 0 (`le.cache_id == l.cache_id`), cioe'
  n_attn = 16 layer attn del trunk (l'MTP e' un'altra cache, NON contata);
- per ciascuno, su TUTTI gli stream attivi [0, c.ns) (ns = stream dell'ubatch
  corrente, con --parallel 2 puo' essere 1 o 2);
- per ciascuno, K e V separati: chunk COMPLETI = `n_compressed / cblk`
  (divisione intera: la coda parziale NON e' contata);
- classificazione: `tier[j] == 0` -> n_vram, altrimenti -> n_ram.

Cosa NON contano:
- la finestra "last 32 fwd" del label riguarda SOLO il timing
  (anchor_t_host/32, anchor_t_gpu/32): i contatori dei chunk sono lo
  STATO CORRENTE dei tier al momento del print, non una finestra;
- ctx stampato = `c.n_kv[c.s0]` = KV count PER-STREAM dello slot s0;
- i chunk dell'MTP draft cache;
- la coda parziale per (stream, tensor).

Semantica di tier[] (write-once):
- scritto UNA volta per chunk in `comp_stream_compress` (941-943) quando il
  chunk si completa: `tok0 >= pool_ctx` (e arena presente) -> tier 1 (arena
  RAM), altrimenti tier 0 (pool VRAM);
- mai riclassificato in seguito: le uniche modifiche sono reset (clear,
  633) e comp_rewind (resize/troncamento a confine di chunk, 681-683).

Chunk size cblk [MISURATO da codice]:
- `pool_cblk` (llama-kv-cache.cpp:475-485): massimo divisore di block
  (kv_host_block_size, default 1024) tale che 65536/bpt >= d;
- q8_0 con DK=256: bpt = 8 blocchi x 34 B = 272 B/token -> limit = 240 ->
  cblk = 128 (K e V identici). Robusto: resta 128 anche con block 256/512.

Formula esatta:
    vram + ram = somma_{16 layer} somma_{st < ns} (floor(n_kv_st/cblk_k)
                                                  + floor(n_kv_st/cblk_v))

ESITO apertO (O1): con cblk=128, n_attn=16, ns=1 la formula produce ~ctx/4; con
ns=2 ~ctx/2. L'identita' osservata dall'utente (somma ~ ctx - 25) NON e'
riprodotta dalla formula per la config corrente: servirebbe n_attn x ns x 2
= 128, cioe' n_attn x ns = 64 (ns=4 con 16 layer, o n_attn=32). Le righe anchor
RAW del run e la decomposizione per-layer/per-stream (parte 4) servono per
spiegare l'identita' osservata: NON inferire la residenza fisica dai
contatori prima di averla verificata (vincolo del task).

## 2. Invarianti di spill attesi [ANALISI CODICE, completa]

1. Un chunk viene classificato UNA volta, al completamento, da
   `comp_stream_compress` (907-951): tok0 < pool_ctx -> pool VRAM (D2D dal
   ring o H2D da store host); tok0 >= pool_ctx -> arena RAM (D2H dal ring o
   memcpy da store host, one-shot). Confine chunk-aligned (assert 911-914:
   un chunk non puo' attraversare la capacity).
2. `n_compressed` cresce monotono; `comp_rewind` (647-709, spec rollback)
   tronca a confine di chunk (n_keep = (n_kv/cblk)*cblk) e resize
   off/n_comp/tier; il reset (595-645) azzera tutto.
3. Split read-side: `get_gather_tiers` (2050-2082) restituisce n_vram =
   pool_ctx CORRENTE (non lo stato dei chunk); il graph (llama-graph.cpp
   3365-3561) clamp per stream con n_kv:
   - single-branch (n_kv <= pool): vista GPU min(n_kv, pool) (3543): la coda
     spazzola del pool (token non ancora scritti) NON e' mai letta;
   - two-branch (n_kv > pool): GPU FA su pool [0, n_vram), CPU FA sull'arena
     [n_vram, n_kv) (indice locale t - n_vram), merge LSE su GPU.
4. Arena: pinned host (cudaHostAlloc), `arena_ensure` (194-240) la fa
   crescere raddoppiando on demand e REMAPPA i token esistenti al cambio di
   capacita' (stride per-stream). Invariante dichiarato: arena = [bound,
   n_kv) per stream, dove bound = pool_ctx al momento dell'append.
5. Append arena incrementale a livello di token: `mat_fill_tensor`
   (1632-1667) copia in arena i token [bound + arena_upto, n_kv) (dal ring,
   D2H; o memcpy da store host), una volta per token; check difensivo se i
   token sono gia' stati evitti dal ring (1640-1644).
6. Grow dopo spill [PUNTO CHIAVE]: `kvex_gather_grow` (llama-kv-cache.cpp
   814-964) NON ha connaissance dell'arena, MA `set_gather_pool`
   (kv_stream_manager.cu 1941-2017) mantiene l'invariante in modo
   incondizionato quando il bound si sposta:
   - fase 1: H2D dei token arena sotto il nuovo bound nel nuovo pool
     (token [old_b, min(new_b, n_kv)) -> pool);
   - fase 2: memmove del resto dell'arena al nuovo bound + reset
     arena_upto = n_kv - new_b per stream.
   Il commento (1949-1954) dice che strutturalmente non dovrebbe succedere
   ("il pool raggiunge la cap con arena vuota") ma il codice lo gestisce
   comunque. Il grow viene tentato a OGNI graph build con n_kv > cap
   (llama-graph.cpp 3358-3363), anche dopo lo spill: con VRAM free che
   fluttua (WDDM) puo' riuscire dopo il primo spill.
   - Effetto collaterale (O3): i chunk gia' appenditi con tier=1/off=arena
     e poi tornati in VRAM con la fase 1 restano tier=1/off=vecchio arena
     nell'array: l'anchor sottostima vram_chunks e sovrastima ram_chunks
     dopo un grow-over-spill. Innocuo per la correttezza (il path dense non
     rilegge off[]/tier[] dei chunk completi: solo il fill non-dense e
     l'anchor lo fanno), ma distorce la contabilita'.
7. Ring store: `kvex_ring_size = kvex_n_ubatch + max(cblk_k, cblk_v)`
   (llama-kv-cache.cpp:272): il ring tiene gli ubatch + un chunk di headroom.

## 3. Audit dei write path VRAM - config dense/gather-FA [ANALISI CODICE, completa]

Scritture del pool VRAM (k/v_gather_base, per layer per stream):
| # | path | quando | entita' | tipo copia |
|---|------|--------|---------|------------|
| 1 | APPEND: comp_stream_compress 907-951 | chunk completi, una tantum | 1 chunk (cblk token) | tier 0: D2D dal ring / H2D da store; tier 1: D2H/memcpy verso arena |
| 2 | TAIL FILL: mat_fill_tensor 1605-1630 | ogni fill step | < 1 chunk ([n_compressed, min(n_kv, bound))) | D2D dal ring / H2D da store |
| 3 | GROW: gather_migrate 2112-2151 + set_gather_pool 1941-2017 | evento di grow riuscito | intera regione usata [0, pool) + arena sotto il nuovo bound | D2D old->new pool; H2D arena->pool; memmove arena |
| 4 | MTP REWIND + re-append: comp_rewind 647-709 | rollback spec (MTP: frequente) | regione chunk/arena oltre il boundary accettato | riscrittura al re-append (come 1/2) |
| 5 | RESET 595-645 | cache clear | tutto | free + clear (arena dense restano allocate) |

Lettture (mai scritture): FA nativa GPU (pool VRAM), FA CPU (arena host
pinned), anchor (tier[]/n_compressed), merge LSE.

Altri write path del pool: NESSUNO trovato (verifica: dense_base /
k_gather_base / out+ nei path fill; il set_rows della graph scrive il ring
store, non il pool; le view FA sono read-only).

CONCLUSIONE (risposta alla domanda del task):
I chunk VRAM COMPLETI (sotto n_compressed) sono immutabili dopo lo spill,
OVE: (a) nessun evento di grow (la migrate riscrive tutto, ma e' D2D
on-device, una volta per evento, non PCIe e non per-step); (b) nessun
rollback MTP oltre il boundary (il re-append riscrive quella regione - e'
by design, non e' "riscrittura post-spill"); (c) il tail fill (< 1 chunk,
by design). NON esiste una riscrittura bulk per-step dei chunk VRAM dopo
che lo spill inizia: il fill dense copia solo la coda (commento esplicito
1478-1481), i chunk RAM restano in arena (la CPU li legge direttamente,
nessun H2D per-step).
I chunk RAM sono scritti una volta (D2H one-shot all'append) + memmove del
grow (fase 2).

## 4. Strumentazione env-gated [IMPLEMENTATA, build OK]

Due flag statici letti una volta per processo (kv_stream_manager.cu, anon
namespace), default OFF, costo zero sul path normale:
- `KVEX_ANCHOR_DETAIL=1`: anchor_print esteso con una riga per (layer,
  stream): n_kv, chunk per tensor (K/V: ch/vram/ram), pool_ctx, arena_upto,
  ram_ctx + riga header con ns/cblk/bpt. E' la decomposizione esatta dei
  due totali dell'anchor: risolve O1 (identita' ctx-25) sul run reale.
- `KVEX_WRITE_LOG=1`: log per evento di scrittura strutturale:
  - `wlog append` (comp_stream_compress, ramo dense): una riga per chunk
    completo scritto (K/V, layer, stream, chunk idx, tok0, tier, pool_ctx,
    dst, byte) - l'audit di univocita' dell'indirizzo: ogni chunk VRAM deve
    risultare scritto UNA volta (eccezioni note: grow, rewind);
  - `wlog rewind` (comp_rewind): troncamento spec (K/V, n_kv_new, keep,
    chunk droppati);
  - `wlog arena-migrate` (set_gather_pool): fase 1 (byte H2D arena->pool) +
    fase 2 (byte memmove) per tensor;
  - `wlog pool-migrate` (gather_migrate, aggiunto 17/12): byte D2D
    old->new pool per tensor (chiusura della copertura degli eventi di
    grow, domanda J).
  Il grow del pool e' gia' loggato da kvex_gather_grow ("gather pool grew").
  Il tail fill (< 1 chunk, by design) NON e' loggato: sarebbe per-step.
  Scritture dei kernel CUDA sul pool persistente: NESSUNA (verificato: i
  kernel FA leggono K/V const __restrict__, scrivono solo out/Acc/M/L;
  kvex_raw_gather_kernel scrive lo slice di fill, legge il pool).

Contatori grow (richiesta USER 17/12, domande E/K): cumulativi di processo,
loggati sulla riga "gather pool grew" e sui due percorsi di fallimento
(OOM alloc e migrate fallita), formato `[KVEX] grow stats: ...`:
- grow_attempts: eventi di grow che raggiungono lo stadio di allocazione
  (gli early return "no room"/cap non contati: accadono a ogni graph build);
- grow_successes / grow_failures: esiti (alloc OOM e migrate failure sono
  failures);
- grow_malloc_us: microsecondi cumulativi di TUTTE le prove di
  ggml_backend_buft_alloc_buffer (include i retry con shrink);
- grow_migration_us: microsecondi cumulativi della rilocazione di un grow
  riuscito (gather_migrate D2D + set_gather_pool fase 1/2, esclusa la
  sched_synchronize pre-migrate);
- grow_bytes_d2d / grow_bytes_h2d: byte cumulativi gestiti dal manager
  (kv_stream_manager::grow_bytes_d2d/h2d, incrementati senza gate in
  gather_migrate e set_gather_pool fase 1; API
  kvex_kv_host_attn_grow_bytes). d2d = pool vecchio->nuovo, h2d =
  arena->pool nuovo.
Semantica: attempts >= successes + failures (gli early return non contano).

Build (17/12, post-contatori grow): llama-kvex.dll = AAFED41F13551B3E...,
llama.dll = B8CA42F35642278E... (contatori grow in llama-kv-cache.cpp);
le altre 5 DLL invariate. Harness step4_dump ricompilato (POST_BUILD copy):
7/7 DLL MATCH main<->harness. test_tier 341/0, kvex-lse-cpu-test 2/2 (GREEN).

NOTA stato build principale (verificato 17/12): ggml-cpu.dll main =
14AB38DA1E86AE0C... ricompilato alle 17:40 da QUALCOS'altro (non da questa
sessione: la mia build ha toccato solo llama-kvex); contiene B1 (stringhe
KVEX_FA_GROUPED/KVEX_FA_TILE presenti nel DLL). llama-common.dll =
FAA1F408... (fix balance reserve, invariato). llama.dll F44CF0BB...,
ggml-cuda.dll 3DB59696..., ggml.dll EB4FE994..., ggml-base.dll BE335D76...
invariati.

## 5. Test di integrita' contenuto [IMPLEMENTATO: caso rollback aggiunto]

Esistente: `src/kvex/kvex-gather-tier-test.cpp` (target CMake
KVEX_BUILD_TIER_TEST, test CUDA - lo esegue l'USER): verifica che il
contesto completo (prefisso pool + suffisso arena) eguagli il reference host
BYTE PER BYTE dopo ogni fase e dopo il regrow, con casi spill / growth /
grow-over / no-spill, f16 e q8_0. La verifica per-fase Copre gia'
l'integrita' dei chunk completi (qualsiasi corruzione del prefisso o dell'
arena fallisce).

Limite noto (prescelto dal task): un checksum invariato NON esclude scritture
ridondanti identiche - per quello serve KVEX_WRITE_LOG (parte 4) combinato
con la verifica di contenuto: il log prova che ogni chunk VRAM e' scritto una
sola volta, il test prova che il contenuto e' corretto.

Aggiunto: caso `rollback` (f16 + q8_0): spill (pool 2 chunk), fasi
{5c, 8c, 6c, 9c} - n_kv decresce (comp_rewind tronca i chunk oltre il
boundary, arena_upto clampato), poi ricresce: verify() controlla che il
prefisso sotto il troncamento resti byte-identico e che la regione oltre sia
riscritta coerentemente (eccezione (b) dell'immutabilita'). Ricompilato:
build\bin\Release\kvex-gather-tier-test.exe.

## 6. Test riproducibili con budget VRAM limitato [comandi per USER]

1. Test manager tier (CUDA, veloce, ~1 min):
   `build\bin\Release\kvex-gather-tier-test.exe -d 0` (e `-d 1`):
   atteso `10/10 cases passed` (5 casi x f16/q8_0, incluso rollback).
2. Run server con spill anticipato + instrumentazione (PowerShell):
   ```
   $env:KVEX_ANCHOR_DETAIL = "1"
   $env:KVEX_WRITE_LOG = "1"        # opzionale, molto verbose: una riga per chunk
   $env:KVEX_GATHER_INIT = "512"    # pool iniziale piccolo: spill presto
   $env:KVEX_GATHER_MAX = "8192"    # cap: pool congelato, boundary stabile (O1/O2 puliti)
   llama-server.exe -m D:\models\Qwen3.8-27B-UD-IQ4_XS.gguf --port 8082 -ctk q8_0 -ctv q8_0 --parallel 2 --kv-host-attn --kvex-mat-streams 2 --mmproj D:\models\mmproj-BF16.gguf --no-mmproj-offload --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-n-min 0 --spec-draft-ngl all --kvex-gather-fa --kvex-balance-vram --kvex-fa-q8 --no-kv-unified
   ```
   Con GATHER_MAX fissato, il boundary non si muove: le righe anchor detail
   danno la decomposizione esatta di vram/ram per (layer, stream) e il log
   wlog prova la scrittura one-shot dei chunk.
3. Test fix balance reserve (pendente, invariato): aggiungere
   `--kvex-balance-reserve 1300` al comando canonico e verificare la colonna
   `pools fit` del log di bilanciamento (~34-40% per device) prima
   dell'inferenza completa.

NOTA: i test GPU li esegue l'USER; l'agente prepara i comandi e non avvia
inferenza GPU.

## 7. Lista domande A-L (USER, verbatim) [PERSISTITA 2026-12-17]

> A. Are committed VRAM chunks ever rewritten after spill?
>
> B. If yes, which operations rewrite them and why?
>
> C. Are any redundant writes occurring even when the resulting contents
>    remain identical?
>
> D. Can a layer resume allocating VRAM after entering RAM spill? Under which
>    exact conditions?
>
> E. Is the observed 48 -> 44 -> 40 progression correct? Explain it
>    mathematically using the actual counter semantics and allocation policy.
>
> F. Is there any evidence of silent historical KV corruption or cross-slot
>    contamination?
>
> G. What is the actual relationship between physical residency, logical
>    positions and anchor counters?
>
> H. Is there any avoidable VRAM write traffic after spill?
>
> I. Once the VRAM pool is frozen, should the number of VRAM-resident
>    committed chunks per layer and stream remain constant after reaching
>    capacity, assuming no rewinds, migrations or releases?
>
> J. Does KVEX_WRITE_LOG cover every actual persistent VRAM write path,
>    including CUDA kernels, or only structural write events issued by the
>    host?
>
> K. Can the observed decrease in incremental RAM chunk growth be explained
>    entirely by counter aggregation, speculative decoding or chunk boundary
>    alignment, without any change in physical residency?
>
> L. Explain precisely the ctx-25 identity observed in the original
>    single-slot measurements.

Vincoli del task (USER): persistere questa lista nel doc prima di continuo;
distinguere evidenza da codice vs evidenza da runtime; NESSUN cambio alla
policy di allocazione fino a indagine completa; i risultati dei test GPU
instrumentati li fornira' l'USER.

### Risposte (tag: [CODICE] = evidenza da analisi sorgente; [RUNTIME] = in attesa dei dati USER)

A. [CODICE] NO riscrittura bulk per-step. I chunk VRAM COMPLETI (sotto
   n_compressed) sono scritti una volta all'append. Eccezioni strutturali
   (non "post-spill rewriting"): (a) evento grow (pool-migrate D2D +
   fase 1 H2D: rilocano la regione usata, on-device, una volta per evento);
   (b) rewind MTP: i chunk oltre il boundary accettato sono droppati e
   riscritti al re-append (by design); (c) tail fill < 1 chunk (non e'
   riscrittura di chunk completi). Conferma runtime: KVEX_WRITE_LOG
   (univocita' dell'indirizzo dst per chunk).

B. [CODICE] Operazioni che riscrivono regione gia' usata:
   1. `kvex_gather_grow` -> `gather_migrate` (D2D old->new pool) +
      `set_gather_pool` (fase 1 H2D arena->pool sotto il nuovo bound, fase 2
      memmove arena): perche' il pool viene fisicamente riassegnato piu'
      grande, la regione usata va rilocata (traffico D2D on-device, NON
      PCIe, una tantum per evento);
   2. `comp_rewind` (rollback spec MTP): perche' i token oltre il boundary
      accettato vengono droppati (n_keep = floor(n_kv/cblk)*cblk) e i nuovi
      token draft riscrivono quella regione;
   3. reset (cache clear): re-inizializzazione totale, fuori contesto
      "dopo spill".
   Nessun'altra operazione (audit completo sezione 3).

C. [CODICE] Sui chunk VRAM completi: nessuna scrittura ridondante nota.
   Sul lato RAM esiste UNA scrittura ridondante di contenuto identico:
   `arena_ensure` quando raddoppia la capacita' REMAPPA i token esistenti
   (stesso contenuto, stride nuova): host-side, una tantum per evento di
   raddoppio, non per-step. Conferma/smentita runtime: KVEX_WRITE_LOG +
   test byte-exact (kvex-gather-tier-test).

D. [CODICE] SI'. Condizione esatta: a OGNI graph build con n_kv > cap viene
   tentato `kvex_gather_grow` (llama-graph.cpp 3358-3363); se la cudaMalloc
   riesce (VRAM free fluttuante, WDDM) e new pool < KVEX_GATHER_MAX, il pool
   raddoppia, il bound diventa il nuovo pool_ctx, e i chunk successivi con
   tok0 < nuovo bound sono di nuovo tier 0 (VRAM). Nota O3: i chunk gia'
   appenditi con tier=1 restano tier=1 nell'array (distorsione contabile
   anchor), ma fisicamente la fase 1 di set_gather_pool li riporta in VRAM
   via H2D.

E. [RUNTIME] Attesi: con pool congelato e n_kv uniforme tra gli stream,
   l'incremento RAM per 128 token = n_attn x ns x 2 = 64 (ns=2) o 32
   (ns=1), COSTANTE. La sequenza osservata (48->44->40, tutte < 64) NON e'
   compatibile con pool congelato e stream uniformi. Ipotesi discriminate
   dai test instrumentati: (1) eventi grow riusciti (bound si sposta, i
   chunk nuovi tornano in VRAM: l'incremento RAM cala); (2) n_kv non
   uniforme tra gli stream (attraversamenti parziali di confine di chunk);
   (3) pattern rewind/re-append MTP.

F. [CODICE: nessuna evidenza; RUNTIME in attesa] Nessun path nel codice che
   possa produrre corruzione silenziosa o contaminazione cross-slot: gli
   stream sono separati da stride (s*ctx*bpt), lo split two-branch e'
   deterministico per posizione, nessun writer concorrente sul pool (una
   sola compute stream per fill). Verifica esistente: kvex-gather-tier-test
   (byte-exact vs reference host su spill/growth/grow-over/no-spill +
   rollback nuovo). Conferma runtime: 10/10 casi del test.

G. [CODICE] Tre nozioni distinte:
   - posizione logica t (stream s): indice del token nel contesto;
   - residenza fisica: t < bound CORRENTE -> slot pool VRAM
     (s*pool_ctx + t)*bpt; t >= bound -> slot arena (s*ram_ctx + t - bound)
     *bpt. La residenza REALE e' decisa al READ time per posizione
     (get_gather_tiers -> pool_ctx corrente; graph: GPU [0,n_vram) + CPU
     [n_vram,n_kv));
   - contatori anchor: STATO CONTABILE write-once dei chunk completi
     (floor(n_kv/cblk) e tier[] al momento dell'append), NON una mappa di
     residenza. Dopo grow-over-spill tier[] e' stale (O3): l'anchor
     sottostima vram_chunks. Dunque: anchor counters != physical
     residency dopo un grow; coincidono solo con pool congelato.

H. [CODICE] Per-step dopo spill: NESSUNA scrittura evitabile (no bulk
   rewrite; il tail fill < 1 chunk e' necessario). Una tantum per evento:
   pool-migrate D2D del grow - evitabile SOLO con cambio di policy
   (prenotazione/virtualizzazione del pool), vietato fino a indagine
   completa; arena remap al raddoppio (host-side, una tantum). Verdetto:
   nessun traffic evitabile per-step dimostrato; traffic evitabile per-evento
   esiste solo nel path grow (policy-dependent).

I. [CODICE] SI', by construction: raggiunto il bound (tok0 >= pool_ctx),
   ogni chunk completo e' tier 1; il numero di chunk committed VRAM per
   (layer, stream, tensor) resta fisso a floor(pool_ctx/cblk), monotono e
   costante con pool congelato. Esclusioni della domanda (rewind, migrate,
   release) + reset coprono tutte le eccezioni note. Verifica runtime: le
   righe ANCHOR_DETAIL devono mostrare ch/vram costanti per (layer, stream)
   dopo il raggiungimento della cap.

J. [CODICE] Risposta onesta: KVEX_WRITE_LOG copre GLI EVENTI STRUTTURALI
   emessi dall'host (append, rewind, arena-migrate fase 1/2, pool-migrate
   D2D - aggiunto il 17/12). NON copre il tail fill per-step (by design:
   sarebbe una riga per step). Scritture dei kernel CUDA sul pool
   persistente: NESSUNA - verificato: kvex_fa_block_kernel/finalize/reset/
   dequant leggono K/V come `const __restrict__` (scrivono solo
   Acc/M_State/L_State/out); kvex_raw_gather_kernel LEGGE gli slot del pool
   (srcs) e scrive lo slice di fill contiguo (buffer di compute), non il
   pool; il set_rows della graph scrive il ring store, non il gather pool.
   Quindi: copertura strutturale = completa sui write persistenti del pool;
   i kernel non scrivono mai nel pool persistente.

K. [CODICE + RUNTIME] Spiegazioni SENZA cambio di residenza fisica:
   (1) aggregazione contatori: l'anchor somma su [0, ns) e ns puo' variare
   tra anchor (dinamica ubatch/slot): la somma cambia senza che la
   residenza cambi; (2) allineamento confini con n_kv non uniforme: gli
   stream attraversano i confini di chunk a token diversi, l'incremento per
   128 token non e' uniforme (floor effects); (3) spec decoding: il rewind
   droppa chunk e il re-append li ridistribuisce tra VRAM/RAM secondo il
   bound corrente. L'allineamento da solo con stream uniformi produce
   incremento COSTANTE, non decrescente: la decrescita richiede (1) o (3) o
   grow. Risposta definitiva: dai dati instrumentati (E).

L. [RUNTIME] NON Risolto (O1). Formula con cblk=128, n_attn=16:
   vram+ram ~ ctx/4 (ns=1) o ~ ctx/2 (ns=2), NON ~ ctx. L'identita'
   osservata (somma ~ ctx - 25, consistente) non e' riproducibile dalla
   formula per la config corrente: servirebbe n_attn x ns = 64 (ns=4 con 16
   layer, o n_attn=32). Il termine -25 non ha spiegazione nota. Vincolo del
   task rispettato: NON si inferisce la residenza fisica dai contatori.
   Risoluzione: run instrumentato (ANCHOR_DETAIL: header ns/cblk/bpt +
   decomposizione per-(layer, stream)); se la somma misurata eguaglia la
   formula, l'osservazione originale proveniva da una config diversa
   (cblk/block_size o n_attn differenti) e l'identita' va ricalcolata su
   quella config.

## Aperti

- O1: identita' vram+ram == ctx-25: la formula (cblk=128, n_attn=16) non la
  riproduce per la config corrente; servono le righe anchor RAW + la
  decomposizione (parte 4). NON concludere sulla residenza fisica dai
  contatori prima.
- O2: incremento RAM decrescente 48->44->40 per 128 token: ipotesi
  dominante = eventi di grow riusciti che spostano il bound (i chunk nuovi
  rientrano in VRAM) + possibile fluttuazione di ns; da confermare col
  write-log. In alternativa: congelamento differito dei pool per-layer.
- O3: tier[]/off[] stale dopo grow-over-spill: distorce l'anchor (vram
  sottostimato), innocuo per la correttezza dense. Candidato a fix
  (RIClassificazione o log dedicado) ma SOLO dopo discussione: vietati fix
  non richiesti da questa indagine.
- O4: con MTP i chunk oltre il boundary accettato sono riscrivibili dal
  re-append: "immutabilita'" vale solo sotto il boundary. Da dichiarare
  esplicitamente nel report.

## Stato working tree (17/12, post-indagine parti 1-7)

Modifiche di QUESTA indagine (uncommitted, nessuna toccata oltre lo scope):
- src/kvex/kv_stream_manager.h: firma comp_stream_compress + argomenti debug
  di default; contatori grow_bytes_d2d/h2d;
- src/kvex/kv_stream_manager.cu: flag KVEX_WRITE_LOG/KVEX_ANCHOR_DETAIL +
  log append/rewind/arena-migrate/pool-migrate + dettaglio anchor +
  incremento contatori byte grow;
- src/kvex/kvex-api.h/.cpp: kvex_kv_host_attn_grow_bytes (query byte grow);
- src/llama-kv-cache.cpp: contatori grow (attempts/successes/failures/
  malloc_us/migrate_us) + riga "grow stats" su grow riuscito e fallito;
- src/kvex/kvex-gather-tier-test.cpp: caso rollback + header;
- docs/KVEX_VRAM_IMMUTABILITY.md (questo doc), docs/KVEX_T4_CHECKPOINT.md
  (puntatore parte 16).
Build: llama-kvex.dll AAFED41F..., llama.dll B8CA42F3... (main), harness
7/7 MATCH, kvex-gather-tier-test.exe ricompilato. test_tier 341/0,
kvex-lse-cpu-test 2/2.
Le modifiche uncommitted preesistenti (fix A/B1 in ggml/src/ggml-cpu, fix a
retry-with-shrink in src/llama-kv-cache.cpp, balance reserve in common/,
MTP instrumentation in common/speculative.cpp) sono documentate in
docs/KVEX_T4_CHECKPOINT.md e NON toccate da questa indagine.