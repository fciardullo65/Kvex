# KVEX T4 - CHECKPOINT (pool-direct multi-tier + merge)

> Memoria di stato del lavoro T4. Spec di riferimento: `docs/KVEX_SPEC_CONGELATA.md`
> (Parte 5 merge, T4, gate A1-A4). Baseline byte: `docs/KVEX_T1_CHECKPOINT.md`
> (Run 4: kv_pool.h2d = 3183157248 B = 66.3% del PCIe totale, token_count 435).
> Ultimo aggiornamento: 2026-12-09 (mappa albero verificata; design NON ancora
> congelato: 3 decisioni aperte sotto).

## VINCOLO DI ESECUZIONE (vincolante, tutte le sessioni)

> [!CAUTION]
> ZERO esecuzione parallela. Le funzioni multi-agente sono DISABILITATE sul
> modello stesso: usarle = timeout e perdita di tempo (decisione esplicita
> dell'utente, 2026-12-13). Regole operative:
> - MAI chiamare il tool `subagent` (niente agent explore/general in background).
> - MAI lanciate tool-call in parallelo nello stesso blocco: una alla volta,
>   in sequenza, aspettando il risultato prima della successiva.
> - Build/conversione: `--parallel 1` (non 2).
> - Le search/read indipendenti si fanno in serie, non accodate.
> Questo vincolo ha la precedenza su qualunque abitudine di parallelizzare.

## Scopo T4 (dalla spec, verbatim)

L'attention legge i chunk del pool via block-table (nessun mat buffer, nessun
fill O(ctx)); i layer multi-tier producono parziali per tier e il merge f32 sul
device home; Q replicato solo sui branch remoti. Dipendenze: T3 (LSE).
Done: A2 (byte KV nel decode = 0), A3, righe single-tier bit-identiche, mat
buffer non allocato (A1). Rischio: alto (kernel con addressing a tabella; il
finding KVEX_ARCHITECTURE 5.1: il kernel custom e' 10-12x il nativo in traffico
DRAM senza GQA packing -> la variante DEVE fare GQA packing come il nativo).

## Mappa albero verificata (2026-12-09, explore agent, tutto con file:line)

### I tre path di attention (src/llama-graph.cpp, build_attn_mha :3107)

Gate comune: handle dal k-base (:3141-3145), plain-causal gate `kvex_plain_fa`
(:3146-3148: no kq_b/sinks/v_mla, n_kv_max==0, no alibi/softcap, causal).

1. **Path A - gather-FA** (:3161-3220): cond `kvex_gather_fa && !kvex_comp_kv
   && kq_mask && kvex_mat_streams > 0 && n_stream <= kvex_mat_streams`. Pool
   denso per layer allocato llama-side a boot, full ctx, SOLO VRAM, sul device
   del layer (llama-kv-cache.cpp:470-554); offset fisico = identita aritmetica
   `(s*pool_ctx + t)*bpt` (kvex-api.h:114-121, write kv_stream_manager.cu:812-836,
   D2D dal ring al tempo dell'append). Fill op = coda sola (dense=true salta il
   chunk-copy: kv_stream_manager.cu:1345-1348, tail :1472-1494). FA nativo
   `ggml_flash_attn_ext` su viste 4D del pool (:3207-3212). Log: "[KVEX]
   gather-FA path active...". NO fill O(ctx), NO mat buffer, kernel custom ZERO.
2. **Path B - mat** (:3222-3287): fill riscrive il contesto intero in scratch a
   ogni step (O(ctx): kv_stream_manager.cu fill_core :1348-1470), poi FA nativo.
   E' il fill che T4 vuole eliminare.
3. **Path C - custom streaming** (:3296-3306, log :3299): op custom
   `ggml_kv_host_attn` -> manager `attn()` (kv_stream_manager.cu:1998-2113):
   O(ctx) per step, blocchi di block_size (1024 default) streaming H2D/decompress
   in 2 slot di staging double-buffered, kernel custom `kvex_fa_block_kernel` per
   blocco. E' la baseline T1 (kv_pool.h2d = fill O(ctx) via PCIe).

Dispatch CUDA: GGML_OP_KV_HOST_ATTN / _FILL (ggml-cuda.cu:2693-2696) -> hook
sottile (flash-attn-host-thin.cu:7-17) -> handler registrato (kvex-handler.cpp:35-43)
-> kvex_kv_host_attn_attn / fill_ptrs. Entrambe le op disabilitano le CUDA graph
(ggml-cuda.cu:2926-2934). CPU backend le rifiuta (ggml-cpu.cpp:442-447).

### Pool e block-table

- `comp_stream` (kv_stream_manager.h:174-181): `off[]` (tier 0 = puntatore
  device nel cudaMemPool per-device; tier 1 = offset nello slab pinned RAM),
  `n_comp[]`, `tier[]`, `n_compressed` (high-water), `n_seen`, `mat_dirty`.
  ISTANZE: n_layer*n_stream per cache, per (layer, stream, tensor K/V).
  La block-table ESISTE ma e' solo host-side (std::vector), ricostruita in array
  puntatori nvCOMP/gather e H2D'd per uso. NESSUNA block-table su device.
- Chunk j copre token logici [j*cblk, (j+1)*cblk); cblk NON e' costante 32:
  pick_cblk = massimo divisore di block_size con cblk*bpt <= 64 KiB
  (kv_stream_manager.cu:378-398). Per il modello di riferimento (q8_0, bpt 1088)
  -> cblk=32. chunk_raw = 34816 B (K o V), K+V = 69.6 KB/chunk/layer.
- Tier VRAM: un cudaMemPool_t per (cache, device); chunk allocati one-by-one
  (cudaMallocFromPoolAsync, vram_alloc :77-95) -> FISICAMENTE SPARSEI. Cap per
  entry da comp_vram_mib. Tier RAM: slab pinned bump-allocated (pool_append_ram
  :115-156), 512 MiB iniziali, chunk non attraversano slab.
- Append: `comp_stream_compress` (:775-1016), lazy al prossimo attn()/fill:
  chunk completi -> probe capacita VRAM decide prefisso VRAM, resto RAM; in
  modalita' dense pool (gather-FA) -> write a offset fisso, tier 0, D2D dal ring.
  Rewind (:567-619) tiene il prefisso valido. Reset (:514-565).
- Ring store: in pool mode il k/v del grafo e' un ring device di
  n_ubatch + max(cblk_k, cblk_v) token (llama-kv-cache.cpp:249-276); il contesto
  intero vive solo nei pool.

### Kernel custom (src/kvex/kvex_fa_kernel.cu)

- Griglia n_q*n_head block (1 per query row x head), blockDim 128/256; KV in
  slot F16 [B_actual, n_head_kv, head_dim] (staging, non pool); scan O(ctx) per
  forward (n_blocks = ceil(n_kv/block_size)), prefetch del blocco b+1.
- Stato online-softmax PERSISTENTE tra i launch in M_State/L_State/Acc
  (workspace cudaMallocAsync per chiamata attn(), :1960-1969): rescale per
  blocco (:107-123 = la zona citata dalla spec). GQA generico: kv_h = h/(n_head/
  n_head_kv) (:69). Finalize :126-139 (Out = Acc/L) -> HOOK NATURALE per LSE
  (lse = M_State + log(L_State), disponibile a finalize).
- Vincolo DRAM (KVEX_ARCHITECTURE 5.1): 1 block per (query,head) + dequant in
  pass separata + i 6 Q head del gruppo rileggono K/V -> ~11-12x i byte unici in
  DRAM sopra ~47k ctx (L2 48 MB). Il nativo fa GQA packing (ncols=8, un carico K
  condiviso dai 6 Q head) -> ~1x. A 97.7k: custom ~10-13 ms/layer vs nativo
  ~0.9-1.0 ms/layer.

### FA nativo e LSE

- CUDA (ggml/src/ggml-cuda/fattn.cu): NESSUN LSE da nessuna parte (grep
  logsumexp = 0 hit in ggml/src). Gli stati online-softmax sono interni, scrive
  solo dst. Un LSE opzionale richiederebbe src[5] (libero; src[4]=sinks gia'
  usato, ggml.c:5638-5652) o un secondo op/param, gate in
  ggml_cuda_flash_attn_ext_supported, write nelle 3 famiglie kernel (tile/vec/
  mma_f16, dispatch fattn.cu:784-799).
- CPU (ggml/src/ggml-cpu/ops.cpp): `ggml_compute_forward_flash_attn_ext_f16`
  (:9432-9566) non espone LSE, MA il path split-KV decode (n_q==1, nek1>=512,
  :9481) calcola i parziali [M, S, VKQ] per chunk e li unisce in
  `ggml_flash_attn_ext_reduce_partials` (:9360-9430): M e S sono esattamente i
  componenti di LSE (lse = M + log(S)) ma vengono scartati dopo il merge.
- Gate q8 in-kernel (--kvex-fa-q8, ggml_kvex_fa_q8_set -> ggml.c:5668-5679):
  MMA-F16 solo, K e V entrambi q8_0, head_dim 256, GQA ratio > 4
  (fattn-common.cuh:87-119). Il modello 27B soddisfa TUTTI i gate (q8_0, hd 256,
  ratio 6) -> il path fa-q8 si applica (niente scratch F16).

### MTP draft

KVEX NON copre il layer MTP: il contesto draft force-disable tutto in
llama-context.cpp:405-412 (kv_host_attn=false, gather_fa=false, mat_streams=0);
il draft tiene la cache KV VRAM standard. Registration solo in
llama_kv_cache::init per i 16 layer attn del trunk (llama-kv-cache.cpp:418-431).
T4 non deve toccare il draft.

### Test esistenti

- `kvex-host-attn-test` (KVEX_BUILD_TEST, src/kvex/CMakeLists.txt:91-98):
  manager vs reference CPU F32, max-abs tol 1e-2; casi decode 4097/32768/131072,
  prefill n_q=64, spec n_q=4, multistream, multislot; fill/gather (:641-801),
  ring gather (:805-928), rewind/reset, multilayer, dual-device. KV sintetica
  LCG in [-1,1), q8_0 in block 34 byte ggml-compatible. NESSUNA cosine today.
- Smoke `kvex-host-attn-smoke` (KVEX_BUILD_SMOKE).

## Analisi: cosa manca davvero per T4

1. **Regime 1 (pool tutto VRAM, ctx che ci sta): GIA' IMPLEMENTATO = gather-FA.**
   kv_pool.h2d nel decode = 0 per costruzione (chunk append D2D ring->pool a
   offset fisso; coda D2D; FA nativo legge VRAM). La spec Parte 7 regime 1 lo
   conferma: "Regime: FA nativo single-device (path gather-FA esistente)".
   Vincoli odierni: alloc full-ctx a boot, solo VRAM, no grow, raw only, una
   device per layer (il balance solver pone i pool sul device del layer).
2. **Il trigger vero del multi-tier e' il ctx oltre la VRAM** (tier RAM) o la KV
   condivisa su 2 GPU (policy overflow T5). In regime 1 nessun layer e' split
   (f_split=0 -> parziali=0): il merge non serve.
3. **Vincolo fisico critico per il design multi-tier**: i chunk del tier VRAM
   (modalita' comp/mat) sono allocati one-by-one dal cudaMemPool -> FISICAMENTE
   SPARSEI. Il FA nativo legge solo viste stride-dense: NON puo' leggere chunk
   sparsi. Le opzioni sono: (a) kernel custom con addressing a tabella (letterale
   della spec, ma deve fare GQA packing o paga 10-12x DRAM - rischio alto), (b)
   mantenere l'invariante di contiguita' per tier (run densi) e usare il FA
   nativo su una vista per run + merge delle parziali (nessun kernel attention
   custom; richiede che la policy di placement/migrazione preservi i run
   contigui - la spec gia' migra i chunk PIU' VECCHI, il che preserva la
   contiguita' del suffisso VRAM).
4. **Correttezza masking con run multipli** (verificato analiticamente): con run
   contigui per tier e query in coda, per n_q=1 il FA nativo causal su ogni run
   = attend-all sul run -> l'union delle branch e' esattamente la target causal
   vera. Per n_q>1 (verify MTP, n_q<=4): il run che contiene l'ultima posizione
   usa il causal nativo (ancorato alla fine della vista = corretto); i run
   precedenti necessitano una mask esplicita per-row (kq_mask gia' passabile al
   FA nativo) per non over/under-attendare quando il confine cade dentro la
   finestra delle query.
5. **LSE (T3)**:hook naturale = finalize del kernel custom (M_State + log
   L_State); per il FA nativo CUDA serve un output opzionale (src[5] o param
   nuovo) scritto dalle 3 famiglie kernel; per la CPU i componenti M/S esistono
   gia' nel reduce_partials (scoperti).

## ESITO Run T4-a (2026-12-09, USER, gate A2 SODDISFATTO)

Comando come da sezione sotto. Log: "[KVEX] gather-FA path active", pool denso
0.53 GiB (16 layer, 16384 tok), q8 in-kernel dequant TAKEN (mma_f16), split
10+6 layer, ram_chunks=0, fill GPU 0.01 ms/layer (era 0.57 nel path C).
JSON `D:\Temp\opencode\kvex_bytes_27b_gatherfa.json`: token_count 433,
total 961014600 B (0.90 GiB) vs Run 4 4801648016 (4.47 GiB) = -80.0%;
pcie 747975496 (0.70 GiB) = -84.4%; **kv_pool.h2d = 0** (gate A2);
kv_pool solo d2d 213039104 (append ring->pool + tail, non e' PCIe);
hidden.h2d 48202568 (-90.6%), hidden.d2h 699772928 (-36.8%).
t/s: gen 9.1 -> 14.2 (+56%), prompt 89.8 -> 132.6 (+48%).

## DIREZIONE UTENTE CONFERMATA (2026-12-09)

1. La crescita dinamica della KV e' un PREREQUISITO FONDAMENTALE del progetto:
   il pool statico full-ctx di gather-FA NON e' la forma finale (leva A violata:
   a -c 262144 allocate 9.15 GiB anche servendo 1k tok).
2. Serve la FA NATIVA sulla KV dinamica (il gap di performance vs allocazione
   statica e' dovuto al limite del kernel custom, non al pool).
3. Lo streaming della KV chiude il cerchio se fatto bene: trasferimento
   parziale della KV del layer in RAM + calcolo PARALLELO CPU/GPU (= merge
   multi-backend della spec Parte 1 punto 4: ogni tier calcola la sua attention
   locale, KV non si muove, si scambiano solo Q + parziali out+LSE).
   Interpretazione: architettura Option (b) (run densi per tier + FA nativo +
   merge LSE), NON il kernel block-table custom letterale della spec T4.
   Richiede nota di revisione alla spec congelata (testo T4 cambia).

## Piano incrementi consolidato (in attesa GO finale su Q1-Q3)

- **Inc 1 - T4-b1: arena densa che cresce on-demand + FA nativa** (nessuna
  dipendenza da T3). Pool denso per (layer, stream, tensor) con crescita
  geometrica (2x) invece di alloc full-ctx a boot; append invariato (offset
  fisso, D2D dal ring, fill solo coda); growth conteggiato negli alloc hook
  (leva A misurabile nel JSON). Gate: A2 = 0 mantenuto; alloc picco
  proporzionale al ctx SERVITO; output bit-identico al Run T4-a (single-tier,
  stesso kernel = regressione). Owner consigliato: manager KVEX (unifica con
  la gestione tier/dinamica esistente e l'accounting del balance solver).
- **Inc 2 - T3: LSE** su FA nativo CUDA (output opzionale src[5] o param,
  famiglie kernel in uso: fa_q8/mma_f16 primario) + CPU ops.cpp (i parziali
  M/S esistono gia' nel reduce_partials, vanno esposti). Scope question: il
  kernel custom KVEX resta fuori (path C = quello da sostituire) o va fatto
  lo stesso per fedelta' alla spec?
- **Inc 3 - T4-b2 + T6: split multi-tier + merge** (il "chiude il cerchio"):
  il manager esporta i run per tier (prefisso/suffisso denso); dispatch nel
  grafo: branch per run, FA nativo GPU sul run VRAM IN PARALLELO con FA CPU
  (LSE) sul run RAM, merge f32 sul device home (formula spec Parte 5:
  M=max lse_b, w_b=exp(lse_b-M), out=sum w_b o_b / sum w_b; kernel nuovo
  piccolo ~50 righe, niente attention kernel custom). Solo decode/verify
  n_q<=4 (prefill fuori scope, spec Parte 6). Policy break-even (C_ram >
  11.1k tok n_q=1) e anti-split CPU-owned: T5/T6, dopo.

## SCOPERTA T3 (LSE) - kernel di merge CUDA hanno gia' max/rowsum (2026-12-09)

Investigazione `ggml/src/ggml-cuda/fattn-common.cuh` (launch_fattn e' condiviso
da tile+vec+mma_f16). Flusso: kernel principale -> parziali in dst_tmp/dst_tmp_meta
(meta = max logit scalato + rowsum per colonna) -> pass di merge che unisce i
parziali. I TRE kernel di merge scrivono tutti `*dst = dst_val/rowsum` e hanno
il (max, rowsum) COMBINATO in quel punto:
- `flash_attn_stream_k_fixup_uniform` (:779-857): max_val, rowsum combinati nel
  loop su b_first..b_last; LSE = max_val + logf(rowsum) prima di :856.
- `flash_attn_stream_k_fixup_general` (:863-968): idem, LSE prima di :967.
- `flash_attn_combine_results` (:972-1026): kqmax, VKQ_denominator; LSE =
  kqmax + logf(VKQ_denominator) prima di :1025.
=> LSE CUDA = aggiungere un puntatore opzionale (da dst->src[5]) e scrivere
lse[idx] = max + logf(rowsum) in questi 3 punti. idx va derivato dalla stessa
decomposizione (sequence, jt, j, zt_Q, c) usata per dst.
- Caso NON-splitto (kernel principale scrive dst direttamente, nessun merge):
  manca il punto di merge -> serve l'LSE nel kernel principale (mma_f16: la
  write finale e' in fattn-mma-f16.cuh ~:1852 `dstk[...] = dstk_val`, con
  KQ_cmn/KQ_crs = max/rowsum gia' in KQ_cmr). Da trattare per correttezza, ma
  il caso decode su Ada (cc 8.9) usa stream_k (should_use_stream_k=true) ->
  merge kernel SEMPRE preso per ctx lungo.
- Scale: meta.x e' il max dei logit DOPO scale (e softcap/bias se attivi);
  LSE = max + log(rowsum) = logsumexp dei logit finali. Per il path plain
  causal KVEX (max_bias=0, softcap=0) e' pulito.
- CPU (ops.cpp): i parziali M/S esistono nel reduce_partials (:9360-9430),
  LSE = M + log(S) da esporre.
ORDINE LAVORO DECISO: Inc 1 (arena dinamica, prerequisito) -> T3 (LSE) -> Inc 3
(merge multi-tier). L'indagine T3 qui sopra e' per Inc 3.

## DECISIONE FINALE UTENTE (2026-12-09): STRADA B

Confermata esplicitamente: GPU calcola sulla parte VRAM, CPU calcola sulla
parte RAM, TUTTO con FA nativa (zero riscritture di attention kernel), GPU e
CPU in parallelo, i due risultati riconciliati (merge LSE) danno l'output.
=> D1 = T4-a fatto (validato, gate A2). D2 = (b) run-dense + native FA +
merge. D3 = T3 scope ridotto a nativo CUDA + CPU (kernel custom KVEX fuori:
il path C e' quello da sostituire; il suo LSE non alimenta nessun branch).
Nota di revisione alla spec congelata: docs/KVEX_SPEC_REVISIONE_R1.md.

## Decisioni aperte (UTENTE)  [CHIUSE - vedi sopra]

- **D1 - Primo incremento.** (i) T4-a: VALIDARE gather-FA subito (zero o minimo
  codice): run con --kvex-gather-fa --kvex-mat-streams 1 [--kvex-fa-q8] e
  misurare kv_pool.h2d atteso ~0 (gate A2 su hardware reale, regime 1).
  (ii) Direttamente al T4 spec-letterale (kernel block-table + merge).
  Raccomandazione dell'agente: (i) prima - e' il percorso piu' economico al
  grosso guadagno byte e congela un secondo baseline per il confronto; poi T3/T4-b.
- **D2 - Architettura T4-b (multi-tier).** (a) Letterale spec: kernel custom con
  block-table device-side + GQA packing + dequant in-kernel (rischio alto, sforzo
  alto, flessibilita' di placement massima). (b) Run-dense + merge: invariante di
  contiguita' per tier, FA nativo (CUDA su run VRAM, CPU su run RAM in T6) per
  run + merge f32 delle parziali (kernel nuovo piccolo ~50 righe, niente kernel
  attention custom; riusa gather-FA/views/native FA; vincola la policy T5 a run
  contigui). Se (b): nuova revisione congelata della spec (il testo T4 cambia).
- **D3 - Scope T3.** La spec lista 3 kernel per LSE (fattn.cu nativo, kernel
  custom KVEX, CPU ops.cpp). Se D2=(b), il kernel custom non serve per T4 (il
  path C e' quello da sostituire) e T3 si riduce a nativo CUDA + CPU. Se D2=(a),
  servono e tutti e tre (il kernel custom pool-direct BEVE l'LSE come ogni branch).

## Piano proposto (in attesa di D1-D3)

1. T4-a: comando pronto (sotto), run UTENTE (GPU condivise). Atteso: log
   "[KVEX] gather-FA path active", JSON con kv_pool assente/0, totale ~1.6 GB
   (solo hidden, invariato vs Run 4), -64% vs 4.47 GiB. Se il pool non sta o
   fallback al path mat nel log -> diagnosticare (alloc :470-554).
2. Congelare D2/D3 in una nuova revisione della spec (o nota al checkpoint).
3. T3 (scope da D3): variante LSE + test equivalenza merge-vs-full in
   kvex-host-attn-test (pattern esistente, max-abs + cosine da aggiungere).
4. T4-b: wiring build_attn_mha (rilevamento run per tier dal manager, viste per
   run, branch per tier, merge home) + API manager per l'export dei run.

## Comando T4-a (da eseguire dall'utente)

```powershell
$env:KVEX_COUNT_FILE = "D:\Temp\opencode\kvex_bytes_27b_gatherfa.json"
.\build\bin\Release\llama-cli.exe -m D:\models\Qwen3.8-27B-UD-Q4_K_XL.gguf `
  -c 16384 -p "Tell me a story about a llama." -n 512 --temp 0 -s 42 -t 0 `
  -ngl 99 --kvex-balance-vram --kv-host-attn --kvex-gather-fa --kvex-mat-streams 1 `
  --kvex-fa-q8 -ctk q8_0 -ctv q8_0 -st --fit off
$env:KVEX_COUNT_FILE = $null
```

Note: --kvex-mat-streams 1 e' richiesto dal gate del path (llama-graph.cpp:3169);
--kvex-fa-q8 abilita il dequant q8_0 in-kernel nel FA nativo (gate soddisfatto:
q8_0 + hd 256 + GQA ratio 6 > 4) e toglie lo scratch F16; --fit off come Run 4.
Atteso nel log: "[KVEX] gather-FA path active..." al posto di "custom streaming
attention path". Se compare "fallback" -> il pool full-ctx non si e' allocato:
mandare il log completo.

## Vincoli operativi (invariati, da KVEX_T1_CHECKPOINT.md)

- I test GPU li fa l'utente: l'agente non avvia inference.
- run_20_6.ps1 canonico e di proprieta' dell'utente: NON modificare.
- Dopo OGNI rebuild di llama.dll: rebuild harness step4_dump (SHA256 match).
- Tier tests (expert-stream/tier): devono restare verdi.
- Niente commit senza approvazione esplicita.
- Risposte in italiano; commenti del codice in inglese ASCII.
- Trappola .deps: dopo modifiche a kvex_byte_counter.h toccare ggml-cuda.cu e
  kv_stream_manager.cu (non serve per modifiche a llama-graph.cpp/llama-kv-cache.cpp).

## Inc 1 (T4-b1) - arena densa che cresce on-demand: IMPLEMENTAZIONE (2026-12-09)

Stato: CODICE + BUILD VERDI, in attesa dei gate GPU (UTENTE). Design confermato
dall'utente ("ok parti"): pool gather-FA piccolo + crescita geometrica 2x con
migrazione D2D, FA nativa invariata (zero kernel nuovi).

### Cosa fa

- Il pool gather-FA non si alloca piu' full-ctx a boot: capacity iniziale 2048
  token (multiplo del chunk size), crescita 2x on-demand fino al full-ctx.
  Lever A (byte allocati) Ora proporzionale al ctx SERVITO, non al ctx totale.
- Trigger: in build_attn_mha path A, se n_kv (dalla mask) > capacity del pool ->
  `llama_kv_cache::kvex_gather_grow(handle, n_needed, sched)` PRIMA del fill op e
  delle viste FA (quest'ultime leggono il tensor re-pointato).
- Crescita (3 passi, rispecchia kvex_mat_grow ma con migrazione dati perche' il
  pool e' data, non scratch): (1) sched_synchronize (l'in-flight dell'ubatch
  precedente puo' ancora leggere il vecchio pool); (2) alloca buffer nuovo 2x +
  `kvex_kv_host_attn_gather_migrate` (D2D old->new, per stream, stride
  rimappato old_pc->new_pc, contatore MIGRATION/D2D = NON PCIe, sincrono);
  (3) re-point tensor in place (ne[2], nb[3], buffer, data) + set_gather_pool
  (aggiorna base/capacity del manager per le write dense successive).
- Override env `KVEX_GATHER_INIT` (capacity iniziale; >= full ctx = pool statico,
  riproduce il comportamento T4-a) per il test di non-regressione e tuning.

### Fattori di correttezza verificati nel tree

- n_stream=1 (caso trunk di questo modello): l'offset del token t dello stream 0
  e' `t*bpt`, INDEPENDENTE da pool_ctx (il termine s_abs*pool_ctx si annulla per
  s_abs=0). Quindi la crescita e' TRASPARENTE per n_stream=1 (stessi offset logici,
  la migrazione e' un memcpy rettilineo). Il re-run T4-a (n_kv ~519 < 2048, NESSUNA
  crescita) deve essere bit-identico.
- Multi-stream (s_abs>0): la crescita cambia lo stride per stream; la migrazione
  rimappa per stream (old s*old_pc*bpt -> new s*new_pc*bpt) + set_gather_pool.
- cs.off[] (chunk table del manager) in modalità densa contiene puntatori nel pool:
  DOPO la crescita sono stale (vecchio pool). MA il path denso NON li legge mai:
  `mat_fill_tensor` ha il blocco chunk sotto `if (!dense && n_ch > 0)` (:1348) e la
  coda scrive a `out + n_full*bpt` (base nuovo pool, :1472-1494). Il free di off[]
  (cleanup :270) e' protetto da `ev.used==0` (0 in dense: nessuna alloc da cudaMemPool).
  Quindi off[] stale sono innocui.
- La coda (tail) [n_compressed, n_kv) riscritta dal fill su ogni ubatch dalla
  host-store (autorevole); la migrazione copia anche la vecchia coda (ridondante ma
  innocua: il fill la sovrascrive). I chunk [0, n_compressed) invece la migrazione
  e' NECESSARIA (il fill non li tocca in dense).
- Ordering: la crescita avviene in BUILD (prima del compute dell'ubatch N); la
  migrazione e' sincrona (cudaStreamSynchronize); il fill dell'ubatch N esegue dopo.
- Device: la migrazione deriva il device CUDA dal puntatore vecchio
  (cudaPointerGetAttributes + cudaSetDevice) perche' in build il device corrente
  non e' necessariamente quello del pool.

### File toccati (Inc 1, tutti uncommitted)

- src/kvex/kv_stream_manager.h: dichiarazione `gather_migrate`.
- src/kvex/kv_stream_manager.cu: implementazione `gather_migrate` (D2D, contatore
  MIGRATION, device dal puntatore, sincrono).
- src/kvex/kvex-api.h/.cpp: C API `kvex_kv_host_attn_gather_migrate`.
- src/llama-kv-cache.h: struct kvex_gather_layer + metadati grow (cblk, full_pool);
  dichiarazione `kvex_gather_grow`.
- src/llama-kv-cache.cpp: init pool piccolo (2048, override KVEX_GATHER_INIT) +
  metadati; `kvex_gather_grow` (dopo kvex_mat_grow).
- src/llama-graph.cpp: trigger crescita in path A (prima del fill op) + GGML_ABORT
  su OOM; commento aggiornato.

### Verifiche CPU-side (fatte dall'agente, VERDI)

- Build: `cmake --build build --target llama llama-cli --config Release` OK
  (warning C4244/MSB8027 preesistenti). llama.dll + llama-kvex.dll + llama-cli.exe.
- `llama-cli --version` -> build 12075.
- dumpbin: `kvex_kv_host_attn_gather_migrate` esportato da llama-kvex.dll.
- Harness step4_dump ricompilato; SHA256 llama.dll main == harness
  (A81CD670...FA068).
- Tier tests (expert-stream/tier/build/Release/test_tier.exe): 267 checks, 0 failures.
  (I sorgenti dei tier non includono file toccati: invariati.)

### Gate GPU (da eseguire dall'UTENTE - GPU condivise, l'agente NON avvia inference)

G1 - non-regressione (bit-identico vs T4-a, NESSUNA crescita perche' n_kv<2048):
  stesso comando T4-a (sotto), KVEX_COUNT_FILE nuovo. Atteso: output bit-identico
  al run T4-a, kv_pool.h2d = 0, log "dense raw pool ... 0.0x GiB initial ... grows
  on demand to 16384".

G2 - lever A (alloc proporzionale al ctx servito): `-c 262144` con run corto.
  Atteso: il pool resta a 2048 token (~0.07 GiB, NON 9 GiB); nvidia-smi mostra
  l'alloc reale; kv_pool.h2d = 0. (NON usare KVEX_GATHER_INIT: deve restare il
  default 2048.)

G3 - correttezza della crescita (bit-identico grow vs no-grow): run con n_kv > 2048
  (es. `-n 2500`) due volte: (a) default (cresce a 2048->4096); (b) con
  `KVEX_GATHER_INIT=999999` (pool statico full-ctx, nessuna crescita). Atteso:
  output (a) == (b) bit-identico; nel log (a) compare "gather pool grew 2048 -> 4096".

### ESITO gate 2026-12-13 (run UTENTE, analisi agente) [MISURATO]

Artefatti trovati su SSD (D:\Temp\opencode\): SOLO i due file G3
(inc1_g3_grow.txt, inc1_g3_static.txt, 12:19). G1 (JSON) e G2 (output) NON
presenti da nessuna parte su D: (ricerca completa, finestra 11:00-13:00).

- G3 - INCONCLUSIVO, il grow NON e' mai partito: i due output sono identici
 (tranne la riga timing prompt 137.3 vs 141.3 t/s = rumore), MA la storia si
  ferma a EOS dopo ~500 token ("Exiting..." dopo "remembering the way home."),
  prompt ~7 token -> n_kv ~507 < 2048 (capacita' iniziale). Il trigger di grow
  (n_kv > 2048) non e' mai scattato: il test ha solo ri-confermato il regime
  senza crescita (gia' coperto da T4-a). Prove: file 5.3 KB, storia ~330 parole;
  i due run finiti a 35 s di distanza (~36 s caduno = 500 token @ 14 t/s), non
  ~3 min (2500 token). Il path di crescita resta NON testato.
- G1 - artifact mancante: kvex_bytes_27b_inc1_g1.json assente. Probabile che
  KVEX_COUNT_FILE non fosse setato in quella shell (o run non completato).
- G2 - nessun artifact (comando senza redirection, atteso: evidenza = console +
  nvidia-smi). DA RICHIAMARE all'utente (ha visto la riga di log? nvidia-smi?).
- Nota contro: il campo `alloc` del JSON NON include il pool gather - track_alloc
  (kv_stream_manager.cu:93/104/154) copre solo i chunk VRAM dello streaming path
  e gli slab RAM; il pool densa e' allocato in llama-kv-cache.cpp senza track_alloc.
  Quindi G2 (lever A) si verifica da riga di log + nvidia-smi, NON dal JSON alloc.
  (Opzione futura: wire track_alloc nel pool gather per gate A1 via JSON.)

REDO G3 PROGETTATO (deterministico, indipendente da EOS): prompt lungo ~4000
token (> capacita' iniziale 2048) -> il grow scatta in prefill al 2o+ ubatch,
con dati reali nel pool (migrazione di chunk veri, non di pool vuoto). Confronto
(a) default vs (b) KVEX_GATHER_INIT=999999;stdout identici; nel log (a) compare
"gather pool grew". JSON (a): migration.d2d > 0, kv_pool.h2d = 0 (gate A2 regge
anche in grow). Vedi comandi nel message dell'agente.

## LEVA A: root cause + fix + verifica su 3060 sola (2026-12-13, sessione agente)

### Bug confermato (redo G1/G3b ore 12:34-12:35) [MISURATO]

- G1 (ctx corto, ~407 token serviti): il pool e' cresciuto 2048 -> 16384 x16
  layer. JSON total 1032317768 = T4-a (961014600) + migration 71303168;
  kv_pool.h2d = 0.
- G3b (prompt ~4000 token): grow x16, migration.d2d = 71303168, kv_pool.h2d = 0.
- Sintomo: il pool va sempre a ctx pieno anche con ctx corto -> leva A rotta.

### Root cause [MISURATO]

- Il trigger di grow (llama-graph.cpp, n_kv = kq_mask->ne[0]) scatta anche during
  la build worst-case della grafo di RESERVE (graph_reserve, llama-context.cpp),
  non solo nella decode reale.
- graph_reserve usa memory->init_full(): un ctx con n_kv = kv->get_size() = ctx
  PIENO e sinfos dummy. La grafo viene buildata + sched_reserve'd ma MAI calcolata.
- Il trigger vede n_kv = ctx pieno > 2048 -> grow a ctx pieno, una volta per
  layer (16x). Nella decode reale (process_ubatch -> apply() per primo) invece
  n_kv = get_n_kv(sinfo) = pad(used_max_p1, 256) = conteggio servito corretto:
  li il trigger e' giusto, sbaglia solo in reserve.
- Prova: migration.d2d = 16 x 2048 x 2176 = 71303168 B (capacita' vecchia intera)
  identico in G1 e G3b, indipendente dal ctx servito.

### Fix (2 modifiche, tutte uncommitted)

1. **Flag reserve** (~10 righe, 3 file): `bool reserve = false` in
   llm_graph_params (llama-graph.h) + `const bool reserve` in llm_graph_context
   (init nel ctor, llama-graph.cpp); `gparams.reserve = true` in graph_reserve
   (llama-context.cpp, rimosso `const` da gparams); nel gather block si salta
   SIA il grow SIA l'assert quando reserve. La grafo di reserve mantiene la forma
   worst-case per il sizing ma non tocca il pool.
2. **Clamp della view** (~5 righe, llama-graph.cpp): il flag reserve da solo NON
   bastava - la grafo di reserve costruisce comunque la view FA con n_kv
   worst-case sul pool piu' piccolo, e ggml FA bounds-check delle view alla
   CREAZIONE (ggml.c:1822: data_size + view_offs <= ggml_nbytes(view_src)) ->
   crash 0xC0000409 in graph_reserve. Fix: clampare n_kv della view alla capacita'
   del pool (n_kv_view = min(n_kv, min(k_g->ne[2], v_g->ne[2]))). No-op nel path
   reale (il grow qui sopra garantisce n_kv <= capacita'), quindi output reale
   bit-identico; sicuro in reserve perche' la view non viene mai calcolata e
   l'output FA e' sized da q (ggml.c:5594), quindi la reservation non cambia.
   NOTA: l'assunzione di design originale "ggml non bounds-checka le view" era
   SBAGLIATA; il clamp e' un'aggiunta necessaria al fix approvato (minima, stesso
   gather block, no-op nel path reale).

### CPU checks [MISURATO]

- Build OK (llama.dll + llama-cli.exe).
- Harness step4_dump ricompilata; SHA256 llama.dll main == harness:
  6E7884D07F04FDD45BFA9EF5697C8654ACA4A57CD4D1AE85174632150D6A197F (MATCH).
- Tier test: 333 checks, 0 failures.

### Verifica GPU su 3060 sola (config -ot) [MISURATO]

La gate calibrata a 2 GPU e' BLOCCATA (4060 Ti al 90%, server Qwen, 14.7/16.4
GiB; il modello 16.35 GiB > 12 GiB della 3060, quindi -ngl 99 sulla sola 3060 non
sta). Trovata config single-GPU percorribile:

- **KVEX richiede tutti i layer attn su GPU** (llama-kv-cache.cpp:211-227,
  kvex_all_gpu; l'hook op non ha handler CPU): con -ngl < n_layer i layer attn
  stanno a meta' CPU/GPU -> kv_host_attn disabilitato -> handle=-1 -> fallback a
  attenzione standard. Verificato con -ngl 40 (la WARN si vede solo con -v).
- Layout Qwen3.8-27B: 65 blk layer (64 trunk + 1 MTP). Layer attn (attn_q/k/v/
  output): 3,7,11,...,63 (ogni 4) + MTP 64. Layer SSM (ssm_*, attn_qkv,
  attn_gate): gli altri 48.
- **Config**: `-ngl 99` (tutti i layer assegnati a GPU, il gate all-gpu passa) +
  `-ot "blk\.(0|1|2|4|5|6|...|60|61|62)\.=CPU"` per spostare in RAM i 48 layer
  SSM. In VRAM restano ~5.6 GiB (16 layer attn attn+ffn 3.61 + emb/output 1.64 +
  MTP 0.33) + pool 0.07 + buffer < 12 GiB. -ot e' first-match-wins
  (llama-model-loader.cpp:1261-1283); dev_layer deriva dallo split -ngl, non da
  -ot (llama-model.cpp:1959-1969).
- Esiti (JSON in D:\Temp\opencode\inc1_3060_ot_*.json):
  - G1 (ctx corto, "hi", -n 4): grow=0, kv_pool.h2d=0, no crash. Leva A: nessun
    grow a ctx corto.
  - G3b (prompt ~3055 token, -n 8, -c 16384): grow 2048 -> 4096 x16 layer,
    migration.d2d = 71303168 (esatto), kv_pool.h2d=0, no crash. Il grow funziona,
    A2 regge.
  - G2 (-c 262144, "hi", -n 4): grow=0, pool resta 2048 (0.07 GiB), kv_pool.h2d=0,
    no crash. Leva A fissata anche a ctx grande (senza fix sarebbe cresciuto a
    262144).
- Caveat: in questa config `hidden.h2d` e' enorme (11.7-81 GB) = artefatto
  partial-offload (ping-pong attivazioni CPU SSM <-> GPU attn), non KVEX; i totali
  byte NON sono confrontabili con la baseline congelata (run4/T4-a). I gate
  strutturali (grow, A2, migration) sono invece validi.
- Generazione 3060 -ot: ~1.5 t/s (48 layer SSM su CPU). Il path reale e'
  bit-identico al fix (clamp no-op), quindi l'output e' corretto by construction.

### Nota log level [MISURATO]

- La verbosity di default di llama-cli SOPPRIME i log della libreria
  (LLAMA_LOG I/W/E): la WARN "kv_host_attn requires all attention layers to be on
  a GPU device" si vede solo con -v. L'assenza di una WARN nel log NON prova che
  non sia scattata. Le righe [KVEX] sono fprintf(stderr), sempre visibili.

### Next

- Ri-eseguire la gate calibrata a 2 GPU (confronto baseline congelata: total,
  pcie, gen t/s) quando la 4060 Ti si liberi. Atteso con il fix: G1 total ==
  961014600 (no migration), kv_pool.h2d=0; G3b grow in decode, output identico,
  migration>0, h2d=0; G2 pool ~2048.
- Inc 2 (T3 LSE): gate merge-math CPU FATTO (9/9, vedi sezione sotto); poi wiring
  LSE CUDA (src[5] + 3 merge kernel + mma_f16 direct-write) + CPU ops.cpp.

## File toccati (fix leva A, uncommitted)

- src/llama-graph.h: flag reserve in llm_graph_params + llm_graph_context.
- src/llama-graph.cpp: init reserve nel ctor; guard !reserve su grow+assert;
  clamp view n_kv_view.
- src/llama-context.cpp: graph_reserve imposta gparams.reserve = true.

## File toccati finora (tutti uncommitted)

- (T1) src/kvex/kvex_byte_counter.h, kvex_count.cpp, kv_stream_manager.cu,
  kvex-api.h/.cpp, src/llama-context.cpp, ggml/src/ggml-cuda/ggml-cuda.cu,
  ggml/src/ggml-cuda/CMakeLists.txt, ggml/src/CMakeLists.txt, docs/*.
- (Inc 1 / T4-b1) src/kvex/kv_stream_manager.h, kv_stream_manager.cu, kvex-api.h,
  kvex-api.cpp, src/llama-kv-cache.h, llama-kv-cache.cpp, llama-graph.cpp, docs/*.

## Inc 2 (T3 LSE) - INIZIO + gate merge-math CPU (2026-12-13, sessione agente)

### Gate merge-math CPU - 9/9 PASS [MISURATO]

Primo passo di Inc 2 = il "gate di merge PRIMA di qualsiasi wiring" della spec
congelata (§6.1, KVEX_SPEC_CONGELATA.md:188). Aggiunto a
src/kvex/kvex-host-attn-test.cpp (lambda run_merge_case + flag --merge-only,
binario gia' esiste, KVEX_BUILD_TEST=ON). Simula lo split multi-tier: N rami KV
contigui, ognuno attende il proprio run (causal, ancorato alla riga query) e
produce un parziale normalizzato (arrotondato F16 = tipo del partial store) +
LSE (F32); il merge della spec Parte 5
(M = max_b lse_b; w_b = exp(lse_b - M); out = sum_b w_b o_b / sum_b w_b)
ricostruisce l'attention completa. Confronto vs reference F32 naive:
max-abs <= 3e-3, coseno per-riga >= 0.9999. Forme del modello: GQA 24/4,
head_dim 256, n_q in {1, 4}, KV f16 + q8_0.

Esiti (9 casi, N in {2,3}, split di coda con parziali vuoti per n_q>1):
- max_abs ~2.4e-4 (tol 3e-3): l'errore e' dominato dall'arrotondamento F16 dei
  parziali, come progettato. min_cos >= 0.999999 (tol 0.9999).
- La formula e' esatta in F32; l'unico errore e' il F16 dei parziali + rounding
  f32 di exp/log. La spec Parte 5 e' VALIDATA su CPU.
- Eseguito con --merge-only (pure host, nessuna GPU richiesta). Build OK
  (kvex-host-attn-test.exe; llama.dll NON ricompilato, harness invariato).

### Piano CUDA (mappato, non ancora implementato) [DERIVATO dal codice]

Dispatch (fattn.cu:784 ggml_cuda_flash_attn_ext): tile / vec / mma_f16. Il
modello usa mma_f16 con dequant q8 in-kernel (fattn-common.cuh:90
ggml_cuda_fattn_mma_f16_q8_dequant); l'entry q8 (fattn-mma-f16.cuh:2194) passa
SEMPRE stream_k=true a launch_fattn. should_use_stream_k (fattn-common.cuh:1197):
su Ada (cc >= 8.9) sempre true; su 3060 (cc 8.6) true se efficiency < 75% (vero
per decode: ntiles_dst piccolo). => decode su entrambe le GPU: path split.

Punti di hook LSE (lse = max + logf(rowsum), src[5] opzionale):
1. I 3 kernel di merge, lanciati DIRETTAMENTE da launch_fattn (non via
   fattn_kernel_t) - hook pulito, basta leggere dst->src[5] in launch_fattn:
   - flash_attn_stream_k_fixup_uniform (:856 *dst = dst_val/rowsum; max_val,
     rowsum combinati nel loop b_first..b_last). idx da (sequence, jt, j, zt_Q, c).
   - flash_attn_stream_k_fixup_general (:967; idem).
   - flash_attn_combine_results (:1025; kqmax, VKQ_denominator; idx da
     sequence, col, head).
   Coprono il path SPLIT per TUTTE le famiglie.
2. Caso NON-splitto (run <= nbatch_fa => 1 blocco per tile, blocks_num.x ==
   ntiles_dst, nessun fixup): il kernel principale scrive dst direttamente.
   Serve l'LSE dentro il kernel principale. Per il modello = mma_f16: la write
   finale e' in fattn-mma-f16.cuh ~:1852 dstk[...] = dstk_val, con KQ_cmn/KQ_crs
   (max/rowsum combinati) disponibili a :1679-1704. Il puntatore lse va passato
   al kernel via fattn_kernel_t (typedef :21): cambio firma = 3 template
   (flash_attn_tile, flash_attn_ext_vec, flash_attn_ext_f16) + 1 launch site
   (launch_fattn :1299). Le istanziazioni sono automatiche (template).
   Il kernel ha gia' ne01 (fastdiv di Q->ne[1] = n_q) e ne02 (Q->ne[2] = n_head)
   per derivare l'indice LSE.

Scopo (decisione checkpoint :244 D3 + "mma_f16 primario"): nativo CUDA + CPU;
kernel custom KVEX FUORI (path C = da sostituire). Family scope: merge kernel
(tutte le famiglie, split) + mma_f16 direct-write (famiglia del modello); tile/vec
non-splitto = gap documentato (non selezionati per le forme del modello).

Layout LSE proposto: un float per (riga query, head Q, stream), memoria
[n_stream, n_q, n_head] (riga = q_idx*n_head + head), speculare la struttura a
righe di dst. Tensor f32, setter ggml_flash_attn_ext_add_lse (copia del pattern
add_sinks ggml.c:5638), src[5].

### Prossimi passi Inc 2

1. ggml.h + ggml.c: setter ggml_flash_attn_ext_add_lse (src[5]), copia add_sinks.
2. fattn-common.cuh: lse nei 3 merge kernel + plumbing da launch_fattn (src[5]).
3. fattn_kernel_t: aggiungere float *lse; firme dei 3 template; write LSE nel
   direct-write mma_f16 (~:1852) + (se pulito) tile/vec.
4. Build llama + harness (SHA256) + tier 333/0.
5. Gate LSE su 3060: grafo ggml FA con src[5], ricostruire out da (o, lse) e
   confrontare con FA senza LSE (valida l'estrazione LSE + il merge end-to-end).
6. CPU ops.cpp: esporre LSE = M + log(S) dal reduce_partials (:9360-9430).

## Inc 2 (T3 LSE) - wiring CUDA IMPLEMENTATO (2026-12-13, sessione agente)

Approvato dall'utente: "Avviare Inc 2 (T3 LSE)" + "Procedi con la chirurgia ai
kernel (punti 1-3)". Tutte le modifiche uncommitted.

### Design finale (come implementato)

- **API**: `ggml_flash_attn_ext_add_lse` (ggml.h + ggml.c), mirror di add_sinks;
  src[5]; assert: op == FLASH_ATTN_EXT, src[5] == NULL, type F32, contiguo,
  nelements >= n_q*n_head*n_batch. Layout: F32 contiguo shape naturale
  {n_head, n_q, n_batch}, indice flat `seq*n_q*n_head + row*n_head + head`.
- **Valore**: `lse = max + logf(rowsum)` = logsumexp delle logit finali scalate
  della riga. Righe vuote (rowsum=0) -> -inf; la formula di merge le gestisce
  (validato dal gate merge-math, casi parziali vuoti).
- **3 merge kernel** (fattn-common.cuh): param `float * lse_ptr` + write a
  tid==0: fixup_uniform/fixup_general
  `lse[sequence*ne02*ne01 + (jt*ncols1 + j)*ne02 + zt_Q + c] = max_val + logf(rowsum)`;
  combine_results `lse[j_dst_unrolled] = kqmax + logf(VKQ_denominator)`.
  Coprono il path SPLIT per TUTTE le famiglie kernel.
- **mma_f16 direct-write** (fattn-mma-f16.cuh): SOLO per np == 1 (meta_j[0] e'
  il max assoluto). Per np > 1 meta_j[0] e' una scala relativa (KQ_cms) e il max
  combinato KQ_cmn vive solo nei registri -> NON implementato; guard host con
  GGML_ABORT. Write in process_tile, gated
  `np == 1 && k00 == 0 && stride_k == warp_size && k0 == k0_start && threadIdx.x == 0`:
  `lse[lse_row_base + (jt*ncols1 + j_dst)*ne02 + c_dst] = meta_j[0] + logf(KQ_rowsum_j)`
  con lse_row_base = sequence*ne01.z*ne02 + zt_Q.
- **Guard host** (launch_fattn, fattn-common.cuh): `lse_split_path` rispecchia le
  condizioni di lancio fixup/combine (stream_k: blocks_num.x multipla di ntiles_dst
  e > ntiles_dst, oppure ntiles_dst % blocks_num.x != 0; non-stream_k:
  parallel_blocks > 1). Se lse e' set e NE' il path e' split NE' il kernel
  supporta direct-write -> GGML_ABORT (meglio abort che LSE non inizializzato).
- **support_lse_direct**: param di launch_fattn (default false; tile/vec lo
  lasciano false). Per mma_f16 calcolato TYPE-BASED da
  `mma_tile_sizes<DKQ, ncols>::T_B_KQ::I` (constexpr host-usable, mma.cuh),
  rispecchiando la formula np del kernel (fattn-mma-f16.cuh process_tile):
  `np = I > ncols ? nwarps : nwarps*I/ncols`. NON da min(ncols, get_cols_per_warp)
  (diversano: es. DKQ=256/ncols=16 -> I=8 vs 16). Modello (DKQ=256, DV=256,
  ncols=8): nwarps=4 -> np=4 > 1 SEMPRE -> support_lse_direct=false; il modello
  passa sempre dal path split in decode (stream_k=true), quindi la guard non
  scatta mai nel path reale.
- **Modello**: np=4 > 1; sia l'entry q8 sia f16 mma passano stream_k=true;
  tile/vec stream_k=false. Il direct-write e' raggiungibile solo con
  ntiles_KV == 1 (n_kv <= nbatch_fa=64) o grid degenere -> IRREALE per le forme
  Inc 3 (run VRAM >= pool gather 2048 tok): la guard abort è sicura.
- **Selezione kernel / sizing dst**: ggml_cuda_get_best_fattn_kernel legge solo
  src[0..3], ggml_cuda_flash_attn_ext_get_alloc_size solo src[0..2] -> src[5] non
  influenza selezione ne' dst alloc size. LSE e' un tensor separato normale.
- **Gap documentati (out of scope del gate CUDA)**: SYCL (proprio fattn-common.hpp
  con typedef separato) e CPU ignorano src[5] silenziosamente, fino allo step CPU
  (ops.cpp). tile/vec senza direct-write LSE: coperti dalla guard (abort), non
  selezionati per le forme del modello.

### File toccati (wiring LSE, tutti uncommitted)

- ggml/include/ggml.h: dichiarazione ggml_flash_attn_ext_add_lse.
- ggml/src/ggml.c: implementazione setter (src[5] + assert).
- ggml/src/ggml-cuda/fattn-common.cuh: typedef fattn_kernel_t + lse; 3 merge
  kernel + lse_ptr + write; launch_fattn: lettura src[5] + assert, lse_split_path
  + guard, plumbed lse ptr nel launch principale e nei 3 merge, param
  support_lse_direct=false.
- ggml/src/ggml-cuda/fattn-tile.cuh, fattn-vec.cuh: firma kernel + lse_ptr
  (unused, GGML_UNUSED_VARS); nessun direct-write (guard copre).
- ggml/src/ggml-cuda/fattn-mma-f16.cuh: flash_attn_ext_f16 + lse_ptr/lse;
  process_tile + lse/lse_row_base + write direct (np==1); 3 call site
  process_tile passano lse; entry case: support_lse_direct type-based (np_kernel)
  + passed to BOTH launch_fattn (q8 + f16).

### Stato build/verifica

- Build llama.dll: IN CORSO (al momento di questa scrittura).
- Da fare dopo build: verifica .deps tracking per le .cuh (nvcc .deps non
  tracciano kvex_byte_counter.h; se una .cuh viene persa, toccare i .cu che la
  includono: fattn.cu + ~90 template-instances), rebuild harness step4_dump
  (expert-stream\step4\harness\build), SHA256 match, tier 333/0.
- Poi: gate LSE su 3060 (step 5 sopra) e CPU ops.cpp (step 6).

### Update 2026-12-13 (sessione serale): build failure diagnosticate, gate test scritto

- **Build #1 "riuscito" ma STALE**: gli obj fattn (.deps trap) linkavano i
  vecchi obj del 02/12; la DLL non conteneva la stringa abort. Workaround:
  touch dei 123 .cu che includono le .cuh modificate.
- **Build #2/#3 falliti SILENZIOSAMENTE** (exit 1, zero righe di errore, log
  troncato a meta' compilazione istanze fattn-mma-f16). Ipotesi: esaurimento
  RAM (14.8 GB liberi) da parallelismo MSBuild di default + nvcc che compila
  sm_86 + sm_89 per TU. NIENTE errore di compilazione nelle edit (fattn.obj
  completo contiene gia' la stringa "LSE output not supported", verificato via
  ASCII scan).
- **Build #4 fallito per sintassi**: `cmake --build ... /m:1` = "Unknown
  argument /m:1" (cmake vuole `--parallel N`, non il flag MSBuild).
- **Build #5 IN CORSO**: 39 obj fattn cancellati (richiesta recompile
  pulita), `cmake --build build --target llama --config Release --parallel 2`,
  log D:\Temp\opencode\build_lse_wiring5.log. Criterio di successo: stringa
  ASCII "LSE output not supported" in build\bin\Release\llama.dll + obj
  fattn freschi + exit 0.
- **Gate test scritto**: src/kvex/kvex-lse-test.cpp (nuovo, uncommitted) +
  target CMake KVEX_BUILD_LSE_TEST (src/kvex/CMakeLists.txt). Design:
  - Forma modello: DKQ=DV=256, GQA 24/4, n_q=1, n_batch=1, Q F32, K/V F16,
    no mask, scale=1/sqrt(256), max_bias=0, logit_softcap=0.
  - n_kv full = 4097 (non multiplo di 256 -> can_use_vector_kernel false ->
    mma_f16), split 2051 + 2046. ntiles_KV = 65/33 > 1 e su sm_86
    should_use_stream_k = true (efficienza ~14% < 75%) -> path stream_k con
    fixup_uniform che scrive LSE (guard :821 blocca le lane GQA pad,
    zt_Q+c <= 23, nessun OOB sul tensor LSE da 24 float).
  - Test A: FA completa con LSE vs riferimento host (Q arrotondato a half e
    scalato come fa il kernel a :1390-1391, dot f32): max|lse_err| < 1e-2,
    max|out_err| < 3e-3.
  - Test B: merge Parte 5 (M=max lse, w=exp(lse-M), out=(w_a out_a + w_b
    out_b)/(w_a+w_b)) dei due branch vs output FA completa: max_abs < 3e-3,
    cosine >= 0.9999. Dry run Inc 3.
  - Verifiche di coerenza fatte: launch_fattn assert Q F32 (:1067), LSE
    F32 + nelements (:1075-1076), setter ggml.c:5654-5669, stream_k = 8o
    param (mma passa true), guard lse_split_path (:1299-1305) specchia le
    condizioni di launch fixup_uniform/fixup_general/combine.
- Esecuzione prevista: CUDA_VISIBLE_DEVICES=1 (3060), build target
  kvex-lse-test dopo che il build #5 finisce (evitare reconfigure in corsa).

### Update 2026-12-13 (sessione notte): ROOT CAUSE gate LSE risolta, gate VERDE

- **Sintomo precedente**: Test A max_lse_err=0.007282 "PASS" ma max_out_err=
  0.021377 FAIL (tol 3e-3); Test B max_abs_err=0.022566 FAIL, cosine=0.999936
  PASS. LSE passava ma output falliva -> segnale ambiguo.
- **ROOT CAUSE: layout K/V nel test, NON nel kernel.** Il test dichiara i
  tensor K/V come (head_dim, n_kv, n_head_kv) column-major (d piu' veloce) e
  il kernel mma_f16 legge esattamente cosi' (K + nb12*z_KV, stride token
  nb11/4, fattn-mma-f16.cuh:2014/2063; nb11/nb12 da launch_fattn:1092-1093).
  Invece il reference host indicizzava lo STESSO buffer come (p, kv_h, d)
  (offset 1024p + 256kv_h + d) e i branch copiavano linearmeta' del buffer:
  due interpretazioni diverse dello stesso buffer random.
- **Prova decisiva (probe spike)**: un solo half di K a 1000 a offset flat
  1048832, Q=1, V=0 -> le teste Q con LSE ~62.5 sono 6..11 (non 0..5):
  1048832 = 256*4097*1 = (d=0, p=0, kv_h=1) nel layout del tensore, teste
  Q 6..11 usano kv_h=1 (gqa_ratio=6). Il kernel legge il layout dichiarato.
- **Perche' i numeri vecchi ingannavano**: con softmax diffusa (logit sigma ~
  0.33 su dati random, 4097 chiavi) LSE ~ log(n) + sigma^2/2 si concentra
  indipendentemente dai dati -> il "PASS" LSE a 0.007 era un falso pass;
  out_err 0.021 era il vero segnale (dati diversi); Test B confrontava
  merge di branch con dati spazzatura vs FA completa, ma outputs tutti ~
  media(V) -> cosine 0.9999 privo di significato. Il gate non aveva.power.
- **Fix nel test** (src/kvex/kvex-lse-test.cpp, uncommitted):
  1. reference_attn_range indicizza K/V come (d, p, kv_h): offset
     (kv_h*n_kv_total + p)*head_dim + d, con n_kv_total = pool full (il loop
     [lo,hi) resta il range di token).
  2. Nuovi branch: gather_token_range ricompatta il range di token [lo,hi)
     del buffer full in un tensor branch own-layout (head stride
     head_dim*n_kv_branch); niente piu' memcpy lineare.
  3. Probe spike tenuta come diagnostica (argv[1] = offset, default 1048832).
- **Esito (dev0 4060 Ti, sm_89, path stream_k + fixup_general)**:
  - Test A: max_lse_err=0.000011, max_out_err=0.000431 (tol 3e-3) PASS.
  - Test B: max_abs_err=0.000512, cosine=1.000000 (tol 3e-3 / 0.9999) PASS.
  - Exit 0. IL GATE LSE CUDA (Inc 2 / T3) E' VERDE: l'LSE escrito dai merge
    kernel e' corretto a 1.1e-5 e la formula merge Parte 5 regge sui outputs
    del kernel a 5.1e-4. Prerequisito Inc 3 sbloccato.
- **Stato binari**: llama.dll NON toccata (SHA256 1F83...832E0 invariato,
  harness coerente); ggml.dll mai ricompilata da sorgenti nuovi (solo re-link
  da stessi sorgenti); tier test 333/0 verde.
- **Prossimo**: (1) scomposizione Inc 3 in sotto-pass da far revisionare
  PRIMA di scrivere codice (manager run densi per tier + dispatch multi-branch
  GPU/CPU + merge f32 + policy break-even); (2) CPU ops.cpp: esporre LSE =
  M + log(S) da ggml_flash_attn_ext_reduce_partials (step 6, dopo il gate
  CUDA ora verde).
### Update 2026-12-13 (sessione'): Inc 3 APPROVATO, decomposizione in 5 sotto-pass

- Decisioni utente: D1a (dequant q8_0 nel tile path CPU FA, niente cast node),
  D2a (nuova op ggml minima kvex_lse_merge), ordine A -> D -> B -> C -> E.
- Passo A: LSE CPU (src[5]) da reduce_partials (M+S per q_head, ops.cpp:9404)
  e dal tiled path (S[]/M[] per tile, ops.cpp:9166); gate: estensione
  kvex-lse-test con FA CPU vs reference host (caso split >=512 e tiled <512).
- Passo D: op ggml kvex_lse_merge (f32, formula Parte 5, N=2 e N=3); gate:
  Test B esteso a N=3 con la nuova op.
- Passo B: manager arena RAM pinned append-only per (layer, stream, tensor);
  API kvex_kv_host_attn_gather_tiers; prefisso VRAM [0,n_vram) + suffisso RAM
  [n_vram,n_kv) stabili tra i token (append monotono in decode); gate unitario.
- Passo C: grafo multi-branch (FA GPU view VRAM + FA CPU view RAM pinned +
  merge); Q D2H 12.3 KB/layer/tok classe Q (dentro budget A2); gate byte:
  kv-pool h2d/d2h == 0 nel decode con spill forzato.
- Passo E: policy Parte 7 (split solo se n_ram>0, mai single-tier/CPU-owned)
  + golden greedy vs baseline single-tier.
- Nota: il tiled CPU FA oggi converta solo F16 e tratta il resto come f32
  (ops.cpp:9244-9253): il caso Q8_0 va aggiunto (D1a).

### Update 2026-12-13 (sessione'): Passo A (LSE CPU) FATTO e gate VERDE

- **Cablaggio LSE CPU** (ggml/src/ggml-cpu/ops.cpp, uncommitted) su TUTTI e
  tre i path di decode/prefill, formula unica lse = M + log(S):
  1. reduce_partials (path split, decode f32/f16 n_kv>=512): scrive
     lse_data[q_head] (N=1, seq=1 -> indice = q_head) dopo il merge dei chunk.
  2. one_chunk (path diretto scalar, write_partials==false): scrive
     lse_data[iq3*neq1*neq2 + iq1*neq2 + iq2]. e' il path che gira per KV
     q8_0 (vec_dot nativo) -> la branch RAM Inc 3 q8_0 usa questo.
  3. tiled (prefill, N>=tile): stessa formula, indice
     iq3*neq1*neq2 + (iq1+tq)*neq2 + iq2. Cablato ma NON gate-ato qui
     (Inc 3 e' decode-only; formula identica a one_chunk, coperto per simmetria).
- **CONVENZIONE INDICE LSE** verificata identica sui TRE siti di scrittura CUDA:
  fixup_uniform (fattn-common.cuh:862), fixup_general (:979), combine_results
  (:1043, j_dst_unrolled=(seq*ne01+col)*ne02+head). Univoca:
  lse[seq*N*M + row*M + head], N=q->ne[1], M=q->ne[2], head piu' veloce.
  (dst FA invece e' permuted (DV, M, N, O) - l'LSE e' un buffer 1D separato.)
- **D1a NON serve per correttezza**: KV q8_0 su CPU passa da one_chunk
  (kq_vec_dot + v_to_float nativi q8_0, ops.cpp:8908-8914), NON dal tiled
  (che richiede kv f32/f16). Lo split path richiede anch'esso f32/f16.
  Quindi la branch RAM q8_0 funziona via one_chunk senza toccare il tiled.
  (q8_0 nel tiled = solo ottimizzazione performance, fuori scope Passo A.)
- **Nuovo gate** src/kvex/kvex-lse-cpu-test.cpp (+ option CMake
  KVEX_BUILD_LSE_CPU_TEST ON, link ggml+ggml-cpu, NO CUDA): backend CPU,
  K/V F32 (isola il wiring LSE dal dot pre-esistente), due config decode
  n_q=1: A n_kv=256 (one_chunk), B n_kv=1024 (reduce_partials). Reference
  host f32 puro (reference_attn_range, scale sul dot come il kernel).
  Esito: A max_lse_err=1e-6 max_out_err=1e-6 PASS; B uguali PASS. exit 0.
  (f32 -> molto sotto tol 1e-2/3e-3 come atteso; il gate acchiappa bug di
  wiring che sarebbero O(1), non precision.)
- **Binari**: llama.dll INVARIATA (SHA256 1F83...832E0, harness coerente,
  vincolo NON attivato); ggml.dll hash IDENTICO (EB4F...BCA3, re-link
  byte-identico, non toccati sorgenti core); ggml-cpu.dll ricostruita
  (1724...1078 = wiring LSE). Modifica retro-compatibile: LSE scritto solo
  se src[5] set (solo path multi-branch Inc 3, non ancora nel grafo).
- **Tier test**: non toccati (compilano llama-moe-tier.cpp standalone, no ggml).
- **Prossimo**: Passo D (op merge kvex_lse_merge). NUOVO pattern (op ggml
  custom) -> presentare design concreto (signature, file, CPU-first) prima
  di coding, per il vincolo "new pattern = conferma design". Esplorare il
  pattern dell'op custom esistente ggml_kv_host_attn come precedente.


### Decisione 2026-12-13 (sessione'): Passo D = D2b (NO op dedicata)

- L'utente ha confermato **D2b**: il merge LSE (spec Parte 5) NON diventa un op
  ggml dedicata (GGML_OP_KV_LSE_MERGE). Viene costruito con ops ggml
  esistenti (max/exp/sub/mul/add/div + reshape, ~8 nodi) direttamente nella
  costruzione del grafo di Passo C in llama-graph.cpp.
- Motivazione: (1) le linee guida del repo preferiscono il riuso a componenti
  nuovi; (2) zero toccare la op-table cross-backend = meno rischio di rompere
  il comportamento esistente; (3) il valore di un op CUDA dedicata (merge
  sull'home-GPU per risparmiare il D2H di out_gpu ~12.3 KB/layer) e' un'ott
  imizzazione di BYTE prematura prima delle misure del Passo E - il merge su
  CPU e' gia' dentro il budget Parte 5 (out/LSE -> home = 12.4 KB).
- Conseguenza sull'ordine: il Passo D separato SPARISCE. Nuovo ordine
  **A -> B -> C (merge incluso) -> E**. Il gate vero del merge resta
  end-to-end (Passo C/E), non un test standalone.
- Se le misure del Passo E mostrano che il D2H del merge pesa, si puo'
  promuovere a D2a (op CUDA dedicata) come ottimizzazione successiva.
- PROSSIMO: Passo B (manager RAM-pinned arena + API gather tiers). E' un
  cambio grande (nuova API + memory layout del manager) -> presentare un
  design concreto (signature, file, layout) e confermarlo PRIMA di coding.

### Update 2026-12-13 (sessione'): Passo B (arena RAM + gather tiers) FATTO, gate VERDE

- **Design approvato dall'utente** ("ok prosegui") + risoluzione tail/freeze
  presentata e assorbita nel design (nessun nuovo pattern):
  - Tail: append incrementale one-shot D2H (budget spec Parte 3 line 110,
    34.8 KB/tok = 16 layer x 2176 B). L'opzione "branch GPU sull'anello" e'
    MORTA (l'anello tiene solo n_ubatch + max(cblk) token, mai il tail
    completo in spill profondo); il tail intero per step e' dominato (riscrive
    fino a cblk-1 token/step). Ogni token attraversa PCIe una volta sola.
  - Byte: nuova classe TransferClass::KV_APPEND ("kv_append") per gli append
    arena. Gate A2 resta stretta: kv_pool h2d == 0 E d2h == 0 in decode;
    kv_append e' la sua riga di budget (check positivo, non violazione).
    pcie_bytes() include KV_APPEND (e' PCIe vero). HostToHost mapperebbe a
    D2D: per host-store -> arena si usa memcpy plain (non contata, coerente
    con il ram-slab).
  - Freeze: NESSUNA API nuova. Bound B = pool_ctx live del layer (aggiornato
    da set_gather_pool a ogni grow). Routing: token t -> pool se t < B,
    altrimenti arena. Cap (meccanismo a) lato cache (limite grow, Passo C/E);
    OOM (meccanismo b) automatico: grow fallito -> B invariato -> overflow in
    arena. Il GGML_ABORT di llama-graph.cpp:3185 resta (sostituito in Passo C).
  - Grow-over-arena: strutturalmente irraggiungibile con la logica cap, ma
    set_gather_pool con B maggiore e arena non vuota migra i token
    [B_old, min(B_new, n_kv)) nel pool nuovo (H2D, classe MIGRATION) e
    memmove il resto a local 0: l'invariante "arena = [B, n_kv)" resta
    incondizionale, gather_tiers semplice.
  - Chunk routing: chunk interamente < B -> pool (tier 0); >= B -> arena
    (tier 1). Straddle impossibile (B e cblk-aligned): fail loud se mai.
  - comp_rewind: riconteggio used_r slab gated su !dense (i chunk dense
    tengono puntatori pool/arena, non offset slab); arena_upto clampato su
    min(arena_upto, n_kv_new - B) e azzerato a reset.
- **Implementazione** (tutto uncommitted):
  - kvex_byte_counter.h: enum KV_APPEND + case "kv_append".
  - kv_stream_manager.h: comp_stream.arena_upto; layer_entry ram_k_base/
    ram_v_base/ram_ctx_k/ram_ctx_v; arena_ensure/arena_free private;
    get_gather_tiers pubblica; firme comp_stream_compress/mat_fill_tensor
    estese (arena base/ctx, bound, s_abs).
  - kv_stream_manager.cu: arena_ensure (cudaHostAlloc pinned, layout denso
    [head_dim, n_head_kv, ram_ctx, n_stream], grow x2 floor un chunk, cap
    ctx_size - bound, remap dei token esistenti al cambio stride, track_alloc
    RAM); arena_free (cudaFreeHost + untrack); dense write-path con routing
    chunk pool/arena (ring_copy generalizzato con classe); mat_fill_tensor
    split tail: parte pool [n_full, min(n_kv, B)) D2D/D2H invariata + append
    arena incrementale [B+arena_upto, n_kv) D2H classe KV_APPEND (guard:
    token mai evicted dall'anello); comp_compress_new risolve il layer_entry
    MUTABLE e chiama arena_ensure prima della scrittura chunk; fill_core
    passa i parametri arena; comp_rewind/reset aggiornati; set_gather_pool
    con migrazione grow-over-arena; get_gather_tiers (n_vram = pool_ctx,
    clamp per-stream in Passo C); shutdown libera le arena.
  - kvex-api.h/.cpp: kvex_kv_host_attn_gather_tiers (forwarding diretto).
  - NUOVO gate src/kvex/kvex-gather-tier-test.cpp + option CMake
    KVEX_BUILD_TIER_TEST (stesso pattern di kvex-host-attn-test: CXX puro +
    cudart_static, link llama-kvex). 8 casi (spill/growth/grow-over/no-spill
    x f16/q8): pool piccolo forzato, verify token-per-token pool prefisso +
    arena suffisso vs reference host dopo OGNI fase, regrow 2x via
    gather_migrate + set_gather_pool (migrazione arena->pool + shift),
    no-spill = arena mai allocata (backward compat).
- **Esiti (dev1 3060, -d 1)**:
  - kvex-gather-tier-test: 8/8 PASS, bad_tokens=0, exit 0.
  - kvex-host-attn-test regressione: 20/20 default, 32/32 --raw, 32/32
    --raw --q8 (inclusi i 5 gather case f16+q8: il path dense modificato e'
    retro-compatibile, pool_ctx = full ctx -> nessun comportamento cambiato).
  - kvex-lse-test (gate LSE CUDA): Test A max_lse_err=0.000011 /
    max_out_err=0.000431, Test B max_abs_err=0.000512 / cosine=1.000000,
    LSE-GATE OK, exit 0 (valori IDENTICI al baseline).
  - test_tier: 333 checks, 0 failures, exit 0.
  - llama.dll NON ricostruita (timestamp 15:40 invariato): solo
    llama-kvex.dll + ggml re-link + i test. Harness coerente, hash check
    non attivato. Build con --parallel 1 (direttiva ZERO parallelismo).
- **Prossimo**: Passo C - grafo multi-branch in llama-graph.cpp: FA GPU view
  VRAM [0, min(n_kv, B)) + FA CPU view arena pinned (wrap con
  ggml_backend_cuda_host_buffer_type + ggml_backend_cpu_buffer_from_ptr) +
  merge D2b con ops ggml esistenti (~8 nodi), sostituendo il GGML_ABORT
  :3183 con freeze + branch RAM. Q D2H 12.3 KB/layer/tok classe Q (dentro
  budget A2). Gate byte: kv_pool h2d == 0 E d2h == 0 in decode con spill
  forzato; kv_append.d2h ~ 34.8 KB/tok. Poi Passo E (policy Parte 7 +
  golden greedy + cap VRAM lato cache nel grow).

### Update 2026-12-13 (sessione''): Passo C cache-side + graph-side FATTO, smoke in corso

- **Cache-side (llama-kv-cache.cpp/.h, uncommitted)**:
  - `kvex_gather_arena`: match layer via gather_pool, guard may_move,
    reserve, re-query tiers, tensor ggml persistente per layer + buffer via
    `ggml_backend_cpu_buffer_from_ptr` (32B/TENSOR_ALIGNMENT, buft is_host ->
    backend CPU), re-point su ne[2]/nb[3]/buffer/data quando l'arena cresce.
  - Cap `KVEX_GATHER_MAX` env (cblk-aligned, clampa il grow, membro
    `kvex_gather_max`); init headroom 4x overhead; clamp grow.
  - FIX `arena_ensure` (kv_stream_manager.cu:206): early-return
    `if (*ctx >= need) return true;` - prima faceva realloc + sposta
    dell'arena ad OGNI append a fill-time.
- **Graph-side (llama-graph.cpp, uncommitted)**: blocco 2-branch
  (~:3195-3379) con helper `kvex_sched_cpu_backend` / `kvex_pin_node_backend`
  / `kvex_pin_attn_backend`; grow-failure -> freeze a B (niente piu'
  GGML_ABORT); GPU FA view pool [0, B) + maschera completa + LSE `l_v`
  pinned GPU; CPU FA: `q_cpu = ggml_cont(q)` pinned GPU (D2D, zero PCIe),
  view arena, `cont` fetta maschera pinned CPU, LSE `l_r` pinned CPU; merge
  D2b ~12 nodi tutti pinned GPU (incl. `d`); fused node su `out`
  (innocuo: resolve_fused_ops legge solo il grafo di reserve,
  llama-context.cpp:718-766); path single-branch clamp mantenuto per
  no-spill/reserve; log one-time "[KVEX] gather-FA 2-branch active".
- **Correzioni forma (sessione'')**:
  - `ne_lse`: il layout q di QUESTO fork e' [head_dim, n_q, H, S] (dim1 = n_q,
    dim2 = n_head - confermato da rv2 = neq2/nev2 = GQA 24/4 = 6 in ops.cpp e
    da ggml.c:5594 `ne = { v->ne[0], q->ne[2], q->ne[1], q->ne[3] }`). La forma
    LSE corretta e' `[S, n_q, H, 1]` = `{ q->ne[3], q->ne[1], q->ne[2], 1 }`
    (memoia piatta seq*(n_q*H) + row*H + head = layout LSE di entrambi i
    kernel), poi permute(3,2,1,0) -> view [1, H, n_q, S]. Il "fix" intermedio
    {ne[3], ne[2], ne[1], 1} era SBAGLIATO (invertiva n_q/H) ed e' stato
    riport indietro.
  - `ggml_mul(a, b)` richiede `a->ne % b->ne == 0` (ripete b = src[1]): il
    merge usa `nv = mul(cur_v, w_v)` / `nr = mul(cur_r, w_r)` (il broadcast
    del peso sta su src[1]); la `div` (num % den) era gia' corretta.
- **Root cause abort prefill CUDA LSE (fattn-common.cuh)** [MISURATO via log
  + lettura kernel]:
  - Il kernel MMA `flash_attn_ext_f16` e' ESCLUSIVAMENTE stream-K (il lavoro
    e' partizionato solo su blockIdx.x, :1993-1994): il ramo non-stream-K
    (parallel_blocks) e' valido solo per i kernel VEC/TILE (stride
    blockIdx.y, fattn-vec.cuh:254-257).
  - Scrittura LSE diretta nel kernel MMA solo se np == 1 (meta_j[0] = max
    assoluto di riga); con np > 1 il meta porta scale relative -> LSE solo dai
    kernel fixup/combine.
  - `fixup_general` copre SOLO i tile con seam (early-return se il blocco ha
    scritto l'inizio del tile): i tile posseduti interamente NON ricevono LSE
    con np > 1. `fixup_uniform` copre TUTTI i tile solo quando ogni tile si
    estende su bpt >= 2 blocchi: G = bpt*ntiles_dst con 2 <= bpt <= ntiles_KV
    (G > lavoro totale -> blocchi vuoti -> partial spazzatura nel fixup).
  - Prefill q8_0 su cc 8.6: kernel MMA (fattn.cu:682), stream_k=true, ma
    `should_use_stream_k` = false (efficiency >= 75%) -> blocks
    (ntiles_dst, 1, 1) -> nessun fixup, support_lse_direct=false -> ABORT.
    Decode q8_0: kernel VEC (fattn.cu:673-675, cc < Ada) -> ramo else, LSE via
    combine_results con parallel_blocks >= 2 (gia' naturale con KV lungo).
  - **Fix**: nel ramo stream_k, se `lse && !support_lse_direct && ntiles_KV >
    1` forza `use_stream_k = true` e sovrascrive nblocks_stream_k con
    schedule uniforme: `bpt = min(max(2, max_blocks/ntiles_dst), ntiles_KV)`,
    G = bpt*ntiles_dst. Con schedule naturale gia' uniforme >= 2 la formula
    lo RIPproduce identicamente (path decode/gate invariato). ntiles_KV == 1
    (singolo tile KV): nulla da split-tare -> l'abort resta la safety net.
    Ramo else (VEC/TILE): forzatura parallel_blocks >= 2 gia' presente.
- **TRAPPOLA .deps AGGIORNATA** [MISURATO]: oltre a fattn.cu +
  lightning-indexer.cu, anche i TU in `template-instances/fattn-{mma-f16,
  tile,vec}-instance-*.cu` (85 file in tutto con i top-level) includono la
  catena .cuh e istanziano il template `launch_fattn` - toccare solo i due
  top-level lascia gli instance obj STALE linkati nella ggml-cuda.dll.
  Sintomo: GGML_ABORT riporta il numero di riga VECCHIO del .cuh (1304 vs
  1333 nel sorgente). Toccare SEMPRE tutti gli 85 file `fattn*.cu` (top +
  template-instances) dopo ogni modifica a fattn-common.cuh /
  fattn-{mma-f16,tile,vec}.cuh.
- **Build**: ggml-cuda.dll rebuild completa in corso (85 TU, --parallel 1,
  log D:\Temp\opencode\build_fattn_instances.log). llama.dll invariata
  (SHA256 482e53ea... == copia harness, da riverificare dopo la build).
  Gate kvex-lse-test verde PRIMA del rebuild completo (valori identici al
  baseline - ma girato su istanze stale: da ri-verificare).
- **Smoke 2-branch**: script D:\Temp\opencode\passoc_2branch.ps1 (3060,
  CUDA_VISIBLE_DEVICES=1, KVEX_GATHER_INIT=2048, KVEX_GATHER_MAX=2048,
  KVEX_COUNT_FILE=D:\Temp\opencode\passoc_2branch_3060.json, prompt fox ~320
  rep > 2048 cap, -n 8 --temp 0 -s 42, Q4_K_XL, -ngl 99, -ot SSM->CPU,
  --kv-host-attn --kvex-gather-fa --kvex-mat-streams 1 --kvex-fa-q8
  -ctk q8_0 -ctv q8_0 -st --fit off). I due run precedenti sono morti
  sull'abort LSE prefill (ila' sopra). Da rieseguire dopo il rebuild.
- **Prossimo**: (1) fine build -> ri-gate (lse-test, gather-tier 8/8 -d 1,
  host-attn 20/20, tier 333) + riverifica SHA256 harness; (2) smoke 2-branch
  vs baseline A (stesso prompt/seed/temp 0, KVEX_GATHER_MAX unset): log
  "2-branch active", output greedy A == B, JSON: kv_pool.h2d/d2h assenti/0
  (stretta), kv_append.d2h ~ token [2048, n_tok) x 2176 B x 16 layer;
  (3) Passo E: policy Parte 7 (split solo se n_ram > 0, mai single-tier/
  layer CPU-owned) + golden greedy gate (max-abs logit 0.5 / cosine 0.999) +
  cap VRAM nel grow + decisione partials f16 sulle misure; (4) gate 2-GPU
  calibrato quando dev0 si libera.

### Update 2026-12-14 (sessione'''): ROOT CAUSE divergenza 2-branch TROVATA + FIXATA (A == B)

- **Sintomo**: smoke 2-branch completava + gate byte A2 strict PASS, ma
  output greedy DIVERGAVA dal baseline single-branch (A: "We need respond
  to user..." 8 tok; B: "." + EOS, poi "" + EOS). Stesso prompt (3252 tok),
  seed 42, temp 0. Due bug indipendenti, entrambi nel percorso 2-branch.

- **Root cause #1 - layout LSE trasposto per n_q > 1** [MISURATO: lettura di
  tutti i siti di scrittura + gate esteso]:
  - Tutti i kernel FA scrivono l'LSE con ordine piatto
    `seq*(n_q*H) + row*H + head` (head FASTEST): CUDA MMA direct
    (fattn-mma-f16.cuh:1853/:2035), stream-K uniform fixup
    (fattn-common.cuh:862), split combine (fattn-common.cuh:1043), CPU
    one_chunk/tiled (ops.cpp:9068) + reduce_partials (ops.cpp:9447).
  - Il grafo creava l'LSE come `[S, n_q, H, 1]` contiguo + permute(3,2,1,0):
    offset grezzo di (s,r,h) = `s + r*S + h*S*n_q` (head SLOWEST). I due
    ordini coincidono SOLO per n_q == 1 AND S == 1 (decode) -> i gate decode
    (n_q=1) erano strutturalmente ciechi; il prefill (n_q=3252) mergeva un
    LSE trasposto -> pesi sbagliati -> primo token gia' sbagliato.
  - **Fix** (llama-graph.cpp ~:3279): LSE contiguo `[H, n_q, S, 1]` =
    `{ q->ne[2], q->ne[1], q->ne[3], 1 }` (raw `h + r*H + s*H*n_q` = ordine
    kernel) + `permute(1, 2, 3, 0)` -> view `[1, H, n_q, S]`. Entrambi i
    permute l_v_al/l_r_al da (3,2,1,0) a (1,2,3,0). Questo SUPERSEDE la
    ipotesi "fill->CPU-FA dependency edge" (REFUTED).

- **Root cause #2 - NaN della merge con l_r = -inf** [MISURATO: ops.cpp:8964-
  8968/9064-9068 + gate merge -inf]:
  - Query sotto il boundary (t < n_vram): nessuna chiave arena causalmente
    valida -> la CPU FA salta tutte le righe maschera -> M = -INFINITY,
    S = 0 -> scrive **LSE = -inf** e dst = 0 (guardia S_inv ops.cpp:9064).
  - La merge `m = l_r + relu(l_v - l_r)` con l_r = -inf e l_v finito:
    `l_v - l_r = +inf`, `m = -inf + inf = NaN` -> w_v = w_r = den = num =
    NaN -> intera riga attention NaN per le 2048 query prefill < n_vram. NaN
    si propaga via K/V ai layer successivi -> logits NaN -> token spazzatura.
  - **Fix** (llama-graph.cpp ~:3339): max riferito a l_v:
    `d = l_r - l_v`, `m = l_v + relu(d)`. Identico per LSE finiti; per
    l_r = -inf dà m = l_v, w_r = exp(-inf) = 0, out = o_v (corretto). l_v e'
    SEMPRE finito (la diagonale causale garantisce >= 1 chiave pool per
    query). Stessi 12 nodi, nessuna costante extra.

- **Gate esteso (kvex-lse-test.cpp, ora 6 check)**:
  - Layout contract (host-only): la view LSE del grafo (contiguo [H,n_q,S,1]
    + permute(1,2,3,0)) deve esporre l'ordine piatto kernel per ogni (h,r,s).
  - Prefill n_q=8: Test A (FA completa + LSE vs riferimento host
    generalizzato `reference_attn_range_nq`, riduce al n_q=1 precedente) +
    Test B (split 2-branch + merge Parte 5 vs FA completa).
  - Merge -inf: righe l_r = -inf -> out = o_v esatto, nessun NaN.
  - ESITO su 3060: 6/6 PASS. Layout contract PASS; Test A max_lse_err=
    0.000011; Test B max_abs_err=0.000844 cos=1.000000; Prefill A
    max_lse_err=0.000013 max_out_err=0.000389; Prefill B max_abs_err=
    0.000442 cos=1.000000; Merge -inf max_abs_err=0.000000.

- **Tutti i gate verdi sulla build corrente** (llama.dll E13CF743...,
  ggml-cuda.dll C91034CC... invariata, hash harness == build, ALL_MATCH):
  tier 333/0; gather-tier 8/8 (-d 1); host-attn 20/20; lse-cpu 2/2;
  kvex-lse-test 6/6.

- **Smoke A == B (DECISIVO)**: stesso prompt/seed/temp 0, build corrente.
  - Baseline A (single-branch, no cap): "We need respond to user. User sent"
    (8 tok, reasoning_content).
  - 2-branch B (cap 2048): identico byte-per-byte. GEN_MATCH=True
    (confronto via D:\Temp\opencode\compare_ab.ps1).
  - **Gate A2 strict PASS**: JSON kv_pool ha SOLO d2d = 72,835,072 B
    (2092 tok-quiv), NESSUN h2d/d2h - la KV non attraversa mai PCIe nel
    decode loop. kv_append.d2h = 43,415,552 B. Prompt 3252 tok @ 86 t/s.

- **Aperti (indipendenti dai fix, da investigate)**:
  - hidden.h2d anomalo: B = 119 GB vs A = 218 MB (~545x). Invariato dai fix
    (prima-run B: 118.9 GB). La classe HIDDEN conta set_tensor/get_tensor del
    buffer CUDA (ggml-cuda.cu:852/861). hidden.d2h di B (1.29 GB) = copia D2H
    di q_cpu (16 layer x ~80 MB, confermato). Ma l'h2d di 119 GB NON e'
    spiegabile dalle copie 2-branch attese (~1.28 GB): c'e' un extra ~93x che
    richiede strumentazione (log shape/size delle copie H2D). L'anomalia e'
    dell'hidden state, NON della KV (invariante KV intatta). Il baseline -ot
    da' 218 MB: l'artifact da solo non spiega il delta A-vs-B.
  - kv_append.d2h: 1247 tok-quiv vs ~1215 attesi (n_tok 3263 - 2048): +32
    (prima-run: +35). Anomalia di contatore (byte, non valori), ordine di
    grandezza stabile.

- **Prossimo**: (1) investigate hidden.h2d (strumentare le copie H2D: quale
  tensor, quante volte); (2) Passo E: policy Parte 7 (split solo se n_ram > 0,
  mai single-tier/layer CPU-owned) + golden greedy gate (max-abs logit 0.5 /
  cosine 0.999) + cap VRAM nel grow + decisione partials f16 sulle misure;
  (3) gate 2-GPU calibrato quando dev0 si libera.

### Update 2026-12-14 (sessione''''): hidden.h2d ANOMALIA RISOLTA - root cause + fix + A==B ri-validato (config pulita)

- **Domanda**: hidden.h2d di B = 119 GB e' traffico PCIe reale o artifact del
  contatore? (e perché B "2.17x piu' veloce" di A despite 120 GB?)

- **Strumentazione** [MISURATO]: helper `kvex_trace_h2d` in ggml-cuda.cu
  (gated da env KVEX_TRACE_H2D) ai 6 siti on_copy(HIDDEN, H2D) con tensor
  (set_tensor sync/async, 2d sync/async, n sync); aggregazione in-process per
  signature (ne/type/name) + dump all'exit. Le 5 copie H2D tracciate matchano
  il contatore per costruzione. build ggml-cuda.dll sola (solo .cu, no .cuh ->
  niente rebuild degli 85 TU).

- **ESITO 1: le 119 GB sono traffico REALE, non artifact.** Trace: 12628 copie,
  2519 signature distinte, totale 120.5 GB. TOP per byte = PESI DEL MODELLO,
  NON tensor KV/attention: output.weight x1 (1.04 GB, one-shot load) + FFN
  blk.56-60 gate/up/down x8 (~0.5-0.6 GB cada). x8 = 8 graph executions
  (1 prefill chunked + 7 decode). Le copie 2-branch attese (cur_r/l_r ~1.28 GB)
  sono trascurabili.

- **ROOT CAUSE #1 - bug `-ot` in ENTRAMBI gli script smoke** [MISURATO: log
  override + llama-model-loader.cpp:1259-1284 regex_search]:
  - L'alternazione delle layer SSM NON era avvolta in un gruppo cattura.
  - B: `blk\.0|1|2|4|...|62\.` -> `|` nudo = alternativa regex -> matcha
    QUALSIASI nome con la cifra 1/2/4/5/6/8/9 -> ~15 GB di pesi (62 layer su
    64, tranne blk.3/blk.7) finiscono in CUDA_Host (pinned host). 826 override.
  - A: `blk\.0\|1\|2\|...\.` -> `\|` = pipe LETTERALE in regex -> non matcha
    NULLA (no-op) -> tutto il modello su VRAM (15718 MiB CUDA0 buffer su una
    scheda 12 GB -> WDDM oversubscription di Windows, paging VRAM/RAM).
  - Le due run avevano donc PLACEMENT DIVERSO -> non confrontabili. Il vecchio
    "B 2.17x piu' veloce" era un CONFOUND (A in thrashing WDDM, B pesi su host).

- **ROOT CAUSE #2 - `op_offload` (ON di default)** [MISURATO:
  ggml-backend.cpp:1359-1390 + ggml-cuda.cu:6361-6364/276-279]:
  - backend_id_from_cur: "operations with weights are preferably run on the
    same backend as the weights", MA se `sched->op_offload` && pesi su host
    buffer && un backend piu'prio ha offload_op -> l'op viene OFFLOADATO al GPU.
  - CUDA offload_op: `get_op_batch_size(op) >= GGML_OP_OFFLOAD_MIN_BATCH`
    (default 32). Per MUL_MAT batch = op->ne[1] = n_tokens.
  - In PREFILL il batch e' grande (>= 32) -> le matmul SSM (pesi su CPU/host)
    vengono offloadate al GPU -> i pesi CPU copiati H2D ad OGNI execution di
    prefill (~12 GB x 7 ubatch = 85 GB). Decode (batch 1) resta su CPU.
  - Con --no-host (pesi su plain CPU) + op_offload ON: residuo 85 GB h2d.

- **FIX applicato a ENTRAMBI gli script** (passoc_2branch.ps1 +
  passoc_baseline.ps1):
  1. `-ot` con gruppo cattura: `blk\.(0|1|2|...)\.=CPU` (ora matcha SOLO le 48
     layer SSM, tranne 3/7/11/.../63 = attn + blk.64 MTP restano su GPU).
  2. `--no-host`: -ot=CPU risolve a plain CPU RAM (non CUDA_Host) -> placement
     pulito, niente copie per-execution da buffer host non supportato.
  3. `--no-op-offload`: le ops SSM restano su CPU (no offload, no copie pesi).

- **ESITO 2: hidden.h2d 119 -> 22.7 GB.** Placement ora CORRETTO (buffer
  summary): CUDA0 4687 MiB (attn+embd+output), host ~9749 MiB (pesi SSM) +
  1963 MiB CPU_REPACK. Override: 672 tensor tutti su CPU/CPU_REPACK, layers
  0-62 tranne 3,7,11,...,63. Il RESIDUO 22.7 GB h2d + 17.9 GB d2h = traffico
  di ACTIVATIONS ai boundary GPU<->CPU (SSM su CPU, attn su GPU -> il grafo si
  spezza a ogni transizione SSM<->attn e le activations attraversano PCIe).
  BENIGNO: ~184 MB/s su 220 s di prefill (<1% PCIe), NON e' un collo di
  bottiglia (il costo dominante e' la compute SSM su CPU: 67.8 ms/tok).

- **ESITO 3: A == B RI-VALIDATO con config pulita** (DECISIVO):
  - Stesso prompt/seed/temp 0/build. Baseline A (single-branch, no cap) e
    2-branch B (cap 2048) producono generation BYTE-IDENTICA:
    "We need answer to user. User provided" (9/9 chunk reasoning_content
    identici via compare_ab.ps1, GEN_MATCH=True con confronto -ceq stringente).
  - NOTA: la generation e' CAMBIATA rispetto alla config vecchia ("We need
    respond to user. User sent") perche' SSM e' passato da GPU a CPU (numerica
    diversa, greedy flip) - ATTESO. Ciò che conta e' A == B (stessa config).
  - **Gate A2 strict PASS** su ENTRAMBI: kv_pool ha SOLO d2d (A: 122,413,056 B;
    B: 72,835,072 B), NESSUN h2d/d2h. B: kv_append.d2h 43,415,552 B + ram.peak
    53,477,376 B. A: migration.d2d 71,303,168 B (classe solo baseline), no
    kv_append, ram.peak 0. hidden h2d/d2h quasi identici (A 22.1/17.3 GB, B
    22.7/17.9 GB = activations, stesso ordine).
  - 2-branch path ANCORA ATTIVO: log "[KVEX] gather-FA path active" + pool cap
    2048 + 1 riga "2-branch".

- **ESITO 4: timing VERI (config identica A vs B)**:
  - A (single-branch, KV tutto in pool VRAM): prefill 65.24 ms/tok (14.75 t/s).
  - B (2-branch, KV split VRAM/RAM, CPU FA + LSE merge su arena): prefill
    67.80 ms/tok (14.75 t/s) -> B ~4% PIU' LENTO di A. Questo e' il VERO costo
    del percorso KV-in-RAM. Decode ~709 ms/tok entrambi (CPU FA su arena in B).
  - Il vecchio "B 2.17x piu' veloce" (12.23 vs 26.50 ms/tok) era un CONFOUND
    della config rotta (placement diverso). Ora la comparison e' pulita.

- **Strumentazione KVEX_TRACE_H2D**: TEMPORANEA (rimuovere dopo diagnosi). Gated
  da env, inerte di default. Vive in ggml-cuda.cu (helper + 6 siti + dumper
  all'exit). ggml-cuda.dll rebuildata con essa (SHA256 cambiata vs C91034CC...).

- **Aperti (residui)**:
  - kv_append.d2h +32 tok-quiv (1247 vs ~1215 attesi): NON affrontato questa
    sessione (anomalia di contatore, ordine di grandezza stabile).
  - Rimozione strumentazione KVEX_TRACE_H2D da ggml-cuda.cu (pulizia).
  - Passo E (policy Parte 7 + golden greedy gate + cap VRAM grow + partials
    f16) + gate 2-GPU calibrato quando dev0 si libera.

- **Prossimo**: (1) Passo E; (2) rimuovere KVEX_TRACE_H2D; (3) gate 2-GPU
  calibrato quando dev0 si libera.

- **Chiusura sessione (post-diagnosi)**: strumentazione KVEX_TRACE_H2D
  RIMOSSA da ggml-cuda.cu (helper + dumper + 5 siti di chiamata; il file e'
  tornato allo stato pre-strumentazione, verificato con grep: nessun
  riferimento residuo). ggml-cuda.dll ricompilata pulita (--parallel 1); la
  build NON e' byte-deterministica (hash nuova 3DB59696... vs C91034CC...
  precedente a parita' di sorgente) quindi harness step4_dump Ricompilato
  (POST_BUILD copy) e RI-SINCRONIZZATO: check_hashes ALL_MATCH=True su tutti
  e 5 pair. test_tier (CPU-only) rieseguito: 333 checks / 0 failures.

### Update 2026-12-14 (sessione''''): decode lento INDAGINE - il 2-branch NON costa (artifact del placement smoke)

- **Domanda**: perche' il decode e' a ~566-709 ms/tok? Il 2-branch (B) e'
  colpevole del gap 709 vs 566 della smoke?

- **Metodo**: probe -n 64 (decode_probe_a/b.ps1, stessa config/prompt/seed
  delle smoke), costo marginale = (E64 - E8) / 56; confronto medio intra-run.

- **DATI** [MISURATO]:
  - Smoke -n 8:  A 3960.70 ms (565.81/tok, prefill 65.24), B 4965.24 ms
    (709.32/tok, prefill 67.80).
  - Probe -n 64: A 39805.65 ms (631.84/tok, prefill 74.35), B 38144.48 ms
    (605.47/tok, prefill 73.86). Prefill quasi identico tra le due probe
    (74.35 vs 73.86) -> finestre di misura equivalenti.
  - Marginal: A 640.09 ms/tok, B 592.49 ms/tok.
  - graphs reused = 63/64 in ENTRAMBE le probe; reallocs in decode = 0 in
    ENTRAMBE. I 3 reallocs di B sono tutti in PREFILL (t=2.41/3.29/4.07 =
    grow arena ai chunk boundary; il realloc "a inizio decode" della smoke
    t=3.47.12 era in realta' l'ultimo chunk di prefill, prompt eval finiva
    a 3.53). Il primo token di decode costruisce il grafo batch=1 (atteso,
    non contabile come realloc perche' backend_ids cambiano).
  - Gate A2 in probe B: kv_pool SOLO d2d (72,835,072 B, identico alla smoke)
    PASS. kv_append.d2h = 47,523,840 B = 1365 tok-quiv esatti (34,816
    B/tok): attesi 3319-2048 = 1271 -> excess +94 vs +32/+35 della smoke
    (~+1.1 tok-quiv per token di decode extra). Anomalia APERTA con secondo
    data point; classificazione/contatore del path append, non correttezza.
  - **GENERATION A==B a 64 token** (compare_probe_gen.ps1): byte-identica,
    len 640 entrambi, estende la generation smoke (greedy) -> il 2-branch e'
    ora validato anche su 64 token, non solo 8.

- **ESITO 1: il 2-branch NON aggiunge costo per-token misurabile.** Lo
  steady state di B (605.47 medio / 592.49 marginale) e' PARI o appena
  MENO di A (631.84 / 640.09) nella stessa finestra. Overhead teorico del
  2-branch: CPU FA legge ~41 MB/tok di arena KV (16 layer x ~1268 tok x
  2176 B) ~ 1-2 ms su questa CPU + merge ~15 nodi/layer; in piu' la GPU FA
  di B attende un pool PIU' CORTO [0,2048) vs [0,3316) di A -> offset.
  Tutto sotto il rumore.

- **ESITO 2: il gap smoke 709 vs 566 era un artifact di media su 8 token +
  variabilita' tra run.** La macchina e' variabile del ~10-15% tra run
  (prefill A: 65.24 smoke vs 74.35 probe a parita' di config). Il primo
  token di decode (costruzione grafo batch=1, in B con 5593 nodi/514 split)
  pesa sulla media a n=8. LEZIONE: timing di decode validi solo con
  -n >= 64; le medie a 8 token non sono confrontabili tra config.

- **ESITO 3: il costo ASSOLUTO ~600 ms/tok e' del placement smoke, non di
  KVEX.** La config smoke (3060 sola, 12 GB) force ~11.4 GiB di pesi SSM su
  CPU (host 9749 MiB + CPU_REPACK 1963 MiB) su i5-12400F (6 core) +
  DDR4-2666 dual channel (42.7 GB/s teorici, ~25-35 effettivi): lo
  streaming pesi da solo vale ~330-450 ms/tok. Piu' 514 split per grafo con
  event-sync + copy a ogni boundary CPU<->GPU (ggml-backend.cpp
  compute_splits:2131-2157, serializzazione) e CUDA graphs DISABILITATI sul
  path KVEX (ggml-cuda.cu:2926-2934, GGML_OP_KV_HOST_ATTN ->
  use_cuda_graph=false) -> ~5593 kernel launch singoli per step. Nella
  config target dual-GPU (28 GB) il modello sta in VRAM, SSM su GPU, e
  questo sparisce. NON e' un blocker per il Passo E.

- **Rischio di scaling (per la policy del Passo E)**: la CPU FA sull'arena
  scala con la dimensione dell'arena: a ctx 262144 con arena grande la
  lettura+compute per token sarebbe ~GB/tok -> secondi/token su CPU debole.
  La policy "split solo se necessario, preferire VRAM" del Passo E
  limita gia' l'arena al necessario; resta da decidere il cap VRAM nel grow.

- **Prossimo**: Passo E (policy Parte 7 + golden greedy gate + cap VRAM nel
  grow + decisione partials f16 sulle misure).

### Update 2026-12-14 (sessione E2): E2 (policy CPU-owned) IMPLEMENTATA poi RIMOSSA - era dead code, kvex_all_gpu la rende irraggiungibile

- **E2 (sessione precedente)**: guard in llama-graph.cpp che rileva una layer
  "CPU-owned" dal buffer del pool KV (ggml_backend_buft_is_host) e la tiene su
  single-branch CPU FA (niente split arena) + fail-loud se il pool non regge
  n_kv. Build + harness + gate CPU verdi + smoke A==B ri-validati.

- **Test config mista (tentativo di esercitare la guard)**: blk.3 (attention,
  3%4==3) su CPU via -ot. La guard NON e' scattata: i PESI di blk.3 vanno su
  CPU_REPACK ma il POOL KV resta su GPU (log "first mat fill on device 0" per
  tutte e 16 le layer, nessun "[KVEX] CPU-owned layer").

- **ROOT CAUSE: la guard E2 e' IRRAGGIUNGIBILE (dead code).**
  1. Il device del pool KV = model.dev_layer(il) (llama-kv-cache.cpp:451).
  2. dev_layer e' assegnato da -ngl/split (llama-model.cpp:1976-1979), NON da
     -ot: -ot sposta i pesi ma non il pool.
  3. Il check kvex_all_gpu (llama-kv-cache.cpp:211-227) DISABILITA l'intero
     kv_host_attn se anche una sola layer con KV ha dev_layer = CPU.
  Quindi una attention layer CPU-owned (dev_layer=CPU) disattiverebbe KVEX del
  tutto (guard mai raggiunta); con tutte le layer su GPU i pool sono su GPU
  (buft_is_host sempre false). NESSUNA config (-ot ne' -ngl) esercita la guard.

- **DECISIONE UTENTE**: rimuovere la guard E2. Motivo: era dead code; lo
  scenario dual-GPU target non ha layer CPU-owned (tutte su GPU0/GPU1) e il
  requisito "VRAM finita -> RAM" e' gia' coperto dal 2-branch (pool GPU +
  spill arena RAM + merge LSE).

- **RIMOZIONE (llama-graph.cpp)**: rimossi i 4 elementi E2: (1) blocco
  detection layer_cpu_owned + log one-shot; (2) !layer_cpu_owned nella
  condizione 2-branch (tornata a !reserve && n_kv > min(...)); (3) blocco
  fail-loud CPU-owned; (4) frammento commento tier-split. Helper
  kvex_sched_cpu_backend INTATTO (usato dalla branch CPU FA). Grep
  layer_cpu_owned / cpu_owned / regime 3 / CPU-owned -> nessun resto.

- **VERIFICA post-removal**:
  - Build llama.dll (--parallel 1) ok; harness step4_dump rebuild + re-sync:
    check_hashes ALL_MATCH=True su 5 pair (llama.dll nuovo hash 3060CB6F...;
    le altre 4 DLL invariate - solo llama-graph.cpp cambiato).
  - Gate CPU verdi: kvex-lse-test 6/6, kvex-lse-cpu-test 2/2,
    kvex-host-attn-test 20/20, kvex-gather-tier-test -d 1 8/8, test_tier 333/0.
  - Smoke A==B ri-validato: GEN_MATCH=True, EXITCODE=0 entrambi; gate A2
    strict PASS (kv_pool solo d2d 72,835,072 B, h2d==0 d2h==0; kv_append.d2h
    43,415,552 B + ram.peak 53,477,376 = 2-branch attivo). Counter BYTE-
    IDENTICI alla run pre-removal -> la guard era inerte, la rimozione non
    cambia il comportamento. Timing A 64.37 / B 67.61 ms/tok.

- **Nota**: il test misto aveva dato generation DIVERSA dal baseline ("We need
  respond..." vs "We need answer...") perche' spostare i pesi di blk.3 su CPU
  cambia il path numerico del q-projection. Effetto atteso; conferma che la
  config mista non e' un confronto pulito.

- **Prossimo**: il piano Passo E cambia (E2 rimossa). Restano: E3 (golden
  greedy gate), E1 (cap VRAM nel grow - scope da decidere: (a) validare
  KVEX_GATHER_MAX end-to-end vs (b) cap automatico da VRAM libera), E5 (gate
  completi). Il follow-up "config mista per esercitare E2" non ha piu' senso.

### Update 2026-12-14 (sessione E3): E3 golden gate FAIL - root cause in corso

**NOTA**: E1 (cap VRAM automatico) ELIMINATO per decisione utente ("non deve
esistere alcun cap su VRAM"); KVEX_GATHER_MAX resta solo knob di test
(default 0 = off). Grow-to-fit approvato come follow-up opzionale
(min(2x, VRAM libera) via ggml_backend_dev_memory, llama-kv-cache.cpp:854-857).

- **Setup E3** [MISURATO]: cap=512 (KVEX_GATHER_INIT=KVEX_GATHER_MAX=512) ->
  la prima riga di merge e' esattamente la riga 512; righe 0..511 bit-identiche
  al baseline A. e3_master.ps1: 3 prompt x (A single-tier, B cap 512),
  `-ctk q8_0 -ctv q8_0 --kvex-fa-q8 --fit off --no-host --no-op-offload -ngl 99
  -ot <48 SSM -> CPU> --kv-host-attn --kvex-gather-fa --kvex-mat-streams 1`,
  762 righe, n_gen 512, seed 42, temp 0. Comparator standalone
  D:\Temp\opencode\e3_check.py (criteri i/ii/iii della spec 6.2).

- **GATE p1 FAIL** (check_p1.json, exit 1 fail-fast):
  - (i) prefisso < cap: PASS 512/762 bit-identiche.
  - (ii) righe di merge: max_abs=34.3376 (riga 724), min_cosine=0.39124130
    (riga 616) -> FAIL. MA: i valori pesanti vengono dalle righe 616+ DOPO il
    flip della catena (contesto diverso) -> criterio (ii) contaminato.
  - (iii) catena token: first_div=557, divergence_margin=0.00069046
    (< 1e-2 = tollerate), agreement=0.6113 (< 0.99) -> FAIL. CONTRADDIZIONE
    INTERNA: una divergenza tollerata alla riga 557 force i token post-flip a
    differire, quindi agreement non puo' mai arrivare a 0.99. Semantica del
    gate da rifare (decisione utente, dopo la root cause).

- **Trend stesso-contesto** (e3_trend2.py, righe 505-560, e3_trend2_out.txt)
  [MISURATO]:
  - righe 505-511: bit-identiche (sotto cap).
  - riga 512 (arena=1, PRIMA riga di merge): max_abs=0.2983, cos=0.99977.
  - righe 512-526 (arena 1-15): 0.26-0.42, cos >= 0.9995.
  - riga 527 (arena 16): spike 1.5352 con margin_a 0.381 (errore REALE,
    pre-flip: viola gia' max_abs <= 0.5).
  - righe 528-556 (arena 17-45): 0.22-0.81 jittery non-monotonico,
    cos >= 0.9993.
  - riga 557 (arena 46): token flip a margin 0.00069 -> le righe 558+ sono
    contesti diversi (confronto privo di senso).
  - La realloc arena 32->64 (~riga 531) avviene DOPO che l'errore ha gia'
    lasciato la tolleranza -> la realloc non e' il trigger.
  - Regime: floor ~0.22-0.42 logit GIALLA dalla primissima riga di merge,
    jittery, spike isolati. NON e' un errore che cresce con l'arena.

- **Ipotesi RIFIUTE** [MISURATO]:
  - H-BCAST (broadcast testa 0 nell'LSE merge): MORTA. Le forme sono corrette:
    l_v/l_r = [24,1,1,1] = [H, n_q, S, 1], permute(1,2,3,0) -> [1,24,1,1]
    (testa su dim 1, come l'output FA [256,24,1,1]); ggml_can_repeat(w_v,
    cur_v) = cur_v->ne % w_v->ne = tutti zero; mul/add/div passano. La nota
    "[1,1,1,24]" era un errore di lettura (ordine argomenti di ggml_can_repeat).
  - Sinks/softcap/alibi: MORTA. Il path gather KVEX fa GGML_ABORT su config FA
    non-plain (llama-graph.cpp:3160); run B completata -> il modello non le ha.
  - Routing arena (kv_stream_manager.cu:1605-1667): AUDITATO CORRETTO
    (a0 = bound + arena_upto, offset per-stream, arena_upto monotono, ogni slot
    scritto una volta, nessun eviction del ring alle righe 512-543 perche'
    ring 544 > n_kv).
  - Race D2H: improbabile. Il fill gira sullo stream CUDA del backend
    (kvex-handler.cpp:15-24), stesso stream delle copie scheduler -> FIFO.
  - Layout LSE nel decode: IMPOSSIBILE sbagliato. Con n_q=1 e S=1 gli indici
    (sequence*ne01 + col)*ne02 + head e seq*(n_q*H) + row*H + head coincidono
    sempre (il bug di layout che il gate prefill guarda e' invisibile per
    n_q==1 && S==1).

- **Nuovi fatti di codice verificati questa sessione** [MISURATO a livello di
  codice]:
  - Dispatch decode cc=86 (fattn.cu:653-682): q8_0 KV + n_q=1 -> VEC kernel;
    f16 KV + n_q=1 + gqa_opt -> MMA_F16 (il controllo f16 cambia quindi sia la
    quantizzazione sia la famiglia kernel: confondente noto).
  - VEC + LSE: il kernel VEC non scrive LSE direttamente
    (fattn-vec.cuh:55); nel branch non-stream_k il forcing a :1312
    (parallel_blocks=2) richiede ntiles_KV > 1, e con nbatch_fa = D = 256
    (fattn-vec.cuh:546) ntiles_KV = ceil(n_kv/256). Con n_kv <= 256 e'
    GGML_ABORT (:1333), non spazzatura. E3 pool=512 -> ntiles=2 -> split +
    flash_attn_combine_results scrive l_v (coerente con run B completata).
  - flash_attn_combine_results (fattn-common.cuh:985-1045): scrive
    lse[j_dst_unrolled] = kqmax + log(denominator) con j_dst_unrolled =
    (sequence*n_q + col)*n_head + head = contratto flat; meta/dst indicizzati
    come (j_dst*parallel_blocks + l) sia nel kernel VEC (:506, :517, con
    ne01.z = n_q da init_fastdiv_values) sia nel combine. Il logsumexp a
    blocchi e' matematicamente corretto. H-VEC-LSE结构ausalmente SOLIDO
    [DERIVATO]; resta la verifica empirica.
  - CPU FA q8_0: use_split_kv_path richiede kv_is_f32_or_f16 (ops.cpp:9509)
    -> con q8_0 la CPU usa SEMPRE one_chunk scalare (il ramo arena di E3,
    1..45 token, e' one_chunk a qualunque dimensione).
  - H-QMISMATCH meccanismo confermato a livello di codice [MISURATO]:
    GPU VEC quantizza scale*Q in int8 simmetrico, scala f32 per blocco da
    amax/127, + termine di correzione suma del blocco (quantize_q8_1_to_shared
    fattn-common.cuh:381-422, vec_dot_fattn_vec_KQ_q8_0 :353-378 con
    vec_dot_q8_0_q8_1_impl). CPU one_chunk quantizza Q NON scalato in q8_0
    (scala f16, simmetrica) e fa il dot q8_0.q8_0 semplice (ops.cpp:8914-8916,
    8957-8958: q_to_vec_dot = from_float del vec_dot_type di K; 8975: s =
    s*scale dopo). Griglie relative quasi identiche (scaling commuta con la
    quantizzazione relativa) ma differiscono per: storage scala f32 vs f16,
    termine di correzione suma GPU vs assente CPU, ordine dello scaling.
    MAGNITUDINE = [IPOTESI DA VALIDARE]: il gate LSE non l'ha mai misurata
    (F16 KV + n_q=8 MMA only).

- **Strumenti pronti**:
  - kvex-lse-test.cpp: nuovo caso run_q8_vec_case (Test C) - n_q=1,
    n_kv_full=2560 (multiplo di 256 -> dispatch VEC), pool [0,2048) GPU VEC,
    arena [2048,2560) GPU VEC vs CPU FA sugli STESSI byte q8_0; misure:
    (1) max_dLSE/max_dOut GPU-VEC-vs-CPU (accordo score), (2) merge
    host (partial GPU + partial CPU) vs full GPU FA (errore 2-branch
    end-to-end sul path VEC), (3) full GPU FA vs riferimento f32 su dati
    dequantizzati (errore intrinseco q8_0/q8_1 monoramo). Due distribuzioni Q
    (sim-uniform, asym-uniform). Fallisce solo su NaN/inf (misura, non gate).
    Compilato ok (build\bin\Release\kvex-lse-test.exe). Da eseguire quando la
    GPU e' libera.
  - e3_f16ctl.ps1: controllo f16 (stessa config E3 ma -ctk/-ctv f16, senza
    --kvex-fa-q8) + e3_trend3.py parametrico. Se l'errore collassa a ~1e-2
    -> asymmetria q8_0-specific confermata (ma confondente: cambia anche la
    famiglia kernel GPU). Se NON collassa -> l'ipotesi quantizzazione muore,
    resta struttura (dati arena / merge / VEC+LSE).

### Update 2026-12-14 (sessione E3, parte 2): Test C + controllo f16 + audit

**Test C (run_q8_vec_case) ESEGUITO su 3060** [MISURATO]. Due bug del TEST
STESSO corretti prima della run valida: (a) K_b2/V_b2 (i tensor CPU
dell'arena) non venivano mai impostati -> la CPU FA leggeva memoria non
inizializzata (la prima run dava GPU-vs-CPU 0.545, spazzatura); (b) il
dequant q8_0 del comparator leggeva la scala solo dal blocco 0 con offset
blk*32 invece di blk*34 (34 B per blocco: f16 d + 32 int8). Run valida:
- GPU-VEC vs CPU sugli STESSI byte q8_0: max_dLSE 0.000392/0.000513,
  max_dOut 0.000002/0.000001 (sym/asym) -> accordo ~4e-4.
- merge host (partial GPU + partial CPU) vs full GPU FA: max_abs 0.000003/
  0.000004, cos 1.000000 -> la pipeline 2-branch completa ricostruisce la FA
  full a 3e-6 su forme reali.
- full GPU FA vs riferimento f32: max_lse 0.003, max_out 0.00002 -> errore
  intrinseco q8_0 trascurabile. LSE-GATE OK (6 checks).
- Hash ggml/ggml-cuda/ggml-cpu invariati (relink inoffensivo del solo target
  kvex-lse-test); llama.dll non ricompilata -> sync harness intatto.

**Conclusione Test C**: H-QMISMATCH MORTA. La griglia Q (q8_1 GPU vs q8_0
CPU) produce disaccordo ~4e-4, ordini di grandezza sotto il floor di 0.3. La
pipeline 2-branch (GPU + CPU + merge) e' ESATTA a 3e-6 su dati sintetici.

**Controllo f16 (e3_f16ctl.ps1)** [MISURATO]: stessa config E3 ma -ctk/-ctv
f16 (ramo GPU = MMA_F16, nessun int8). Trend righe 505-560
(e3_f16ctl/trend.txt):
- righe 505-511: errore 0.0000 esatto (single-branch).
- riga 512 (arena=1, prima merge): max_abs 0.3394, cos 0.99977.
- righe 512-560: max_abs 0.21-0.67 a OGNI riga, mai ~0, cos 0.9994-0.9999,
  argmax_a == argmax_b su tutto l'intervallo (flip alla riga 568).
- gate: (i) PASS 512/762; (ii) max_abs 33.6654 (riga 718), min_cos 0.4817
  (riga 720) FAIL (contaminazione post-flip); (iii) first_div 568, margin
  0.160515 (FAIL > 1e-2: flip REALE dove ~0.3 ha superato un margine 0.16),
  agreement 0.6309 FAIL.

**Conclusione f16**: H-QMISMATCH MORTA come causa principale. Il floor ~0.3
dalla primissima riga di merge e' presente ANCHE in f16/MMA, praticamente
identico al run q8_0 (0.2983). Lo spike q8_0 1.5352 sparisce in f16 (max
0.67) = quella era la componente q8_0-specifica. Il floor comune e'
strutturale nel 2-branch, NON nella quantizzazione.

**Audit esaustivo del path dati** (questa sessione) [MISURATO a livello di
codice]:
- Merge D2b (llama-graph.cpp:3327-3368): formula corretta (m = l_v + relu(l_r
  - l_v), pesi exp, broadcast). ggml_permute (ggml.c:3970-3978): ne[axis_i] =
  a->ne[i], quindi permute(1,2,3,0) di [H,n_q,S,1] da' [1,H,n_q,S] (testa su
  dim 1, allineata all'output FA [head_dim,H,n_q,S]). H-BCAST confermato MORTA.
- Layout arena: kvex_gather_arena crea k_arena [head_dim, n_head_kv, ram_ctx,
  n_stream] (ne_k = g->k->ne, llama-kv-cache.cpp:980-983), nb[3] = ram_ctx*
  nb[2] (:1008); il fill usa l.ram_k_base/l.ram_ctx_k (kv_stream_manager.cu:
  1706-1717); get_gather_tiers restituisce gli STESSI valori (:2069-2080). La
  vista del graph (k_r = view_4d stride nb[2]/nb[1]/nb[3], offset s0*nb[3],
  llama-graph.cpp:3302-3306) coincide con il fill (dst = arena_base +
  (s_abs*arena_ctx + slot)*bpt, :1645). H-ARENA-READ MORTA.
- Coerenza puntatori al realloc: arena_ensure remappa i token sul nuovo base e
  aggiorna l.ram_k_base (:227-238); kvex_gather_arena fa reserve-at-build-time
  + re-query (may_move -> sched_synchronize -> arena_reserve -> re-get tiers,
  llama-kv-cache.cpp:947-966), quindi fill e graph vedono sempre lo stesso
  base/capacita.
- Mask: kq_mask = [n_kv, n_q, 1, n_stream] (can_reuse_kq_mask :66-69); lo
  slice [n_vram, n_kv) via offset n_vram*nb[0] e' corretto (dim 0 = token,
  contiguo); il cont (mask_r_c) materializza lo slice non contiguo per n_q>1.
- Race D2H->CPU (H-SYNC): il fill enqueque il D2H dell'arena con
  cudaMemcpyAsync sullo stream comp_stream (kvex_counted_copy :27-33, nessun
  sync; fill_mat_ptrs non sincronizza dopo fill_core, :1868-1880). MA la CPU
  FA (cur_r) dipende da q_cpu (cont GPU, llama-graph.cpp:3299) enqueque DOPO
  il fill (:3240) sullo STESSO stream -> FIFO: il D2H completa prima di q_cpu,
  quindi prima della CPU FA. Inoltre la firma dell'errore (costante a ogni
  riga, mai ~0) e' incompatibile con un race (che sarebbe intermittente).
  H-SYNC improbabile.

**Root cause reframed** [IPOTESI DA VALIDARE - la conferma definitiva richiede
la misura per-layer su dati reali]: il floor ~0.3 e' l'AMPLIFICAZIONE FP
dell'ORDINE DI ACCUMULO cambia dal split 2-branch. Il baseline fa la FA over
[0, n_kv) in un pass (online softmax); il 2-branch fa FA over [0, n_vram) e
[n_vram, n_kv) separatamente + merge: ordine di accumulo diverso -> errori di
arrotondamento diversi, INTRINSECII allo split (non un bug). Amplificato
through 16 attn + 48 SSM + MLP + lm_head fino a ~0.3 logit. Evidenze:
- Tutta la compute/data/merge verificata corretta (audit sopra + Test C 3e-6).
- Il floor e' identico in f16 e q8_0 (indipendente dalla quantizzazione).
- Firma: costante per riga, coseno 0.9997 (perturbazione piccola, non
  corruption strutturale), non cresce con l'arena (1->49 token).
- Lo spike q8_0 1.54 = componente q8_0-specifica aggiuntiva (quantizzazione su
  token outlier), assente in f16.
MANCANO: la conferma definitiva (misura errore per-layer su dati reali) e la
spiegazione quantitativa del factor di amplificazione (~357x-100000x a seconda
che il per-layer sia 8.4e-4 del gate Test B o 3e-6 del Test C).

**Prossimo** (DECISIONE UTENTE richiesta, NON alzare tolleranze
unilateralmente):
1. La deviazione ~0.3-0.6 logit e' il costo INTRINSECO dello split 2-branch
   (cambio ordine di accumulo FP), non un bug individuabile. Il gate assoluto
   (max_abs <= 0.5, cos >= 0.999, agreement >= 0.99) non e' rispettato perche'
   il ~0.3 fa flip di token alle righe a margine top-2 piccolo. Opzioni:
   (a) accettare il costo intrinseco e ridefinire il gate (es. valutare solo
   le righe pre-flip, o tolleranza proporzionale al margine top-2 invece di
   assoluta); (b) confermare prima con la misura per-layer (instrumentazione
   graph: dump attention output 2-branch vs single-branch su dati reali).
2. Criterio (iii) di e3_check.py: la contraddizione (divergenza tollerata
   force i token post-flip a differire -> agreement mai >= 0.99) va risolta
   insieme alla semantica del gate.
3. Dopo la decisione: grow-to-fit (min(2x, VRAM libera) via
   ggml_backend_dev_memory, llama-kv-cache.cpp:854-857) + re-run E5.

### Update 2026-12-14 (sessione E3, parte 3): misura per-layer KVEX_DUMP_ATTN

L'utente ha approvato la misura decisiva per-layer (opzione 1b sopra).
Strumentazione IMPLEMENTATA in src/llama-graph.cpp (dev-only, dentro
#ifdef KVEX_HOST_ATTN, subito dopo i pin helper):

- Meccanismo: nodo ggml_cpy verso un tensor host su buffer malloc persistente
  (pattern arena: ggml_backend_cpu_buffer_from_ptr + riassegnazione
  ->buffer/->data del tensor dst). Verificato nel sorgente:
  (a) lo scheduler calcola TUTTI i nodi del piano, consumatori o no
      (ggml_backend_sched_compute_splits; preceduta: il nodo fill :3240);
  (b) i tensor pre-allocati (->buffer != NULL, data != NULL) NON vengono
      riassegnati da gallocr (ggml-alloc.c:984-993) e le view sopra di loro
      risolvono via ggml_backend_view_init (ggml-alloc.c:974-982);
  (c) una src GPU di un nodo CPU diventa split input e lo scheduler inserisce
      la copia D2H automaticamente (ggml-backend.cpp:1783-1803, 2149-2151);
  (d) ggml_cpy(ctx, a, b) copia a -> b (view di b); la compute CPU scrive in
      dst = view (ggml-cpu/ops.cpp:5171 ggml_compute_forward_cpy -> dup);
  (e) ggml_backend_cpu_buffer_from_ptr richiede base allineata 32
      (ggml-backend.cpp:2895) -> malloc + arrotondamento a 64.
- Env: KVEX_DUMP_ATTN=<path> (abilita), KVEX_DUMP_ATTN_LO/HI (default
  n_kv 513..528 = righe 512..527: prime righe di merge + spike riga 527).
- Call site: 2-branch (merge out, dopo add_fused_node, prima del reshape;
  il blocco e' gia' !reserve per costruzione) e single-branch (FA cur,
  dopo il pin, gated !reserve esplicito - il reserve build non e' mai
  calcolato). Nessun gate su il: il path gather e' attivo solo sui layer
  con handle host-attn (16 su questo modello).
- File binario a atexit: magic "KVEXDMP1" + u32 n_slots + i64 lo/hi; per
  slot: i32 il/n_kv/type + i64 ne[4] + i64 nbytes + dati raw. Buffer 64 MiB,
  4096 slot max, warning se pieno. Nessun realloc, mai free (dev-only).
- Build: llama.dll nuovo hash 82D28C9C584C221E827478D2C2FDED6812161906C6D1AE8
  27AEE88C38F0320EA; harness step4_dump ricompilato, SHA256 ALL_MATCH=True.
- Comparatore: D:\Temp\opencode\e3_attn_cmp.py (max_abs/cosine/rel/argmax
  per (il, n_kv), summary per layer, verdict: mediana ~1e-3 -> H-AMPLIFY,
  ~0.1+ -> bug reale nel path 2-branch).
- Run: D:\Temp\opencode\e3_attn_dump.ps1 (p1 prompt, run A no-cap + run B
  cap 512, stessa seed/temp degli E3 originali -> la chain di token deve
  coincidere con e3\p1_A / p1_B; il dump e' una copia pura, nessun feedback
  nella compute). Output atteso: D:\Temp\opencode\e3_attn\dump_A.bin /
  dump_B.bin (~256 slot ciascuno = 16 layer x 16 righe x 24 KB).

Criterio di lettura [da confermare con i dati]:
- delta per-layer ~1e-3 (scala Test B/C) -> H-AMPLIFY CONFIRMATO: il floor
  ~0.3 e' amplificazione intrinseca dell'ordine di accumulo dello split;
  la decisione sul gate (tolleranze) viene dopo, con certezza.
- delta per-layer ~0.3 gia' al primo layer attn -> bug reale nel path
  2-branch:remaining suspect = uguaglianza dei byte di fill / valori della
  mask / H-SYNC (test sync-before-CPU-FA).

### Update 2026-12-15 (sessione E3, parte 4): dump vuoti (0 slot) + debug

Primi run con KVEX_DUMP_ATTN (shell sh_276bc72a, exit 0 entrambi): i file
dump_A.bin / dump_B.bin sono 28 byte = solo header KVEXDMP1, n_slots = 0.
La compute non e' stata perturbata (run puliti), ma il dump non ha registrato
nessun attention output.

Evidenze dai log (A_dumprun.txt / B_dumprun.txt):
- "KVEX_DUMP_ATTN: dumping the attention output to ... for n_kv in [513, 528]"
  -> init OK, env e finestra corretti, buffer allocato (nessun "buffer
  allocation failed").
- "KVEX_DUMP_ATTN: wrote 0 slots to ..." -> l'atexit writer e' partito ma
  d.n_slots = 0: kvex_attn_dump_mha non ha mai registrato uno slot.
- B: "gather-FA 2-branch active: GPU FA over the pool [0, 512) + CPU FA ... +
  LSE merge" presente, e gli anchor ctx passano per 502 -> 534 -> ... -> 694:
  il path 2-branch E' attivo e la finestra [513, 528] E' attraversata dal ctx.
  Quindi n_kv (mask ne[0]) passa per la finestra: il dump DEVE essere stato
  chiamato con n_kv in finestra.

Conclusione [MISURATO dai log]: la funzione viene chiamata ma esce senza
registrare. Le uniche uscite silenziose in kvex_attn_dump_mha sono:
  (a) !d.buf (esclusa: nessun messaggio di buffer failed, e l'init ha
      allocato il buffer -altrimenti abort);
  (b) n_kv fuori finestra (esclusa per B: anchor ctx 502->534 attraversa
      [513,528] e il 2-branch e' attivo in quel range);
  (c) ggml_new_tensor(ctx, ...) restituisce NULL -> return silenzioso.
L'ipotesi dominante e' (c): il ctx del grafo (ctx0 = res->get_ctx() =
ctx_compute) e' dimensionato esattamente a max_nodes*ggml_tensor_overhead()
(llama-graph.cpp:1388, reset() lo realizza a ogni rebuild). Con una graph
gia' piena fino a max_nodes, ogni ggml_new_tensor extra (il dst del dump)
restituisce NULL e il dump esce in silenzio. max_nodes per QWEN35 =
max(n_tokens*40, 32*n_tensors) (llama-context.cpp:2802-2816).

Strumentazione di debug AGGIUNTA in kvex_attn_dump_mha (TEMPORANEA, da
rimuovere dopo il fix):
- prime 3 chiamate: stampano il, n_kv, buf, used, lo, hi (in dipendenza dalla
  finestra);
- ogni "window hit": stampa il, n_kv, used, ggml_used_mem(ctx);
- ramo !dst: stampa "new_tensor FAILED" + il, n_kv, ggml_used_mem(ctx).
Build: llama.dll nuovo hash 2415310966D96ECE89BC2747F093F61B1EB5F9F1F3D88C
231E22B73579A9BEDC; harness step4_dump ricompilato, SHA256 ALL_MATCH=True.
(ggml_used_mem, non ggml_used_size - la prima build e' fallita con C3861.)

Run diagnostici relanciati (shell sh_276d2b21, 3060 libera 0 MiB). Esito
atteso: se appare "new_tensor FAILED" -> confermato ctx pieno, fix = usare
un dst senza nuova allocazione nel ctx (o riservare headroom); se appaiono
"window hit" con slot registrati -> il dump funziona e il problema era
altrove (es. finestra fuori range per A).

### Update 2026-12-15 (parte 5): ROOT CAUSE dei dump vuoti - mask n_kv PADDED a 256

L'ipotesi "ctx pieno" e' FALSA. La diagnostica (parte 4) ha mostrato:
- dbg call 1/2/3: il=3/7/11, n_kv=256, buf != null (prefill, fuori finestra);
- ZERO "window hit": la finestra [513,528] non e' mai stata hit;
- ZERO nodi kvex_dump in graph_decode.txt (A e B): nessun nodo cpy aggiunto;
- n_prompt_tokens=250 (manifest) ma mask ne[0]=256 al prefill.

ROOT CAUSE [MISURATO]: in build_attn_mha, n_kv = kq_mask->ne[0], e la mask e'
costruita con llama_kv_cache::get_n_kv(sinfo) che fa il pad a 256:
  result = max(256, GGML_PAD(cells.used_max_p1(), 256))   (llama-kv-cache.cpp:1988-2002)
Quindi i valori possibili di mask ne[0] sono solo {256, 512, 768, ...}:
- prefill (250 tok): 256;
- decode used 1..256 -> 256; used 257..512 -> 512; used 513..768 -> 768.
La finestra [513,528] non contiene NESSUN multiplo di 256 -> mai hit -> 0 slot,
senza alcun messaggio (la finestra e' un return silenzioso). Il dump non e'
mai stato chiamato dentro la finestra: NON era un problema di ctx/new_tensor.

Implicazioni sul design 2-branch (nessun cambio necessario): il padded n_kv e'
usato in modo COERENTE da tutto il path KVEX (trigger 2-branch a padded>512,
grow del pool a padded, arena [512, padded), slice mask). Le righe di pad sono
-inf nella mask e la FA le ignora; il merge gestisce l_r=-inf. Run A: il pool
grows a 768 (padded) quando used arriva a 513, single-branch sempre. Run B:
pool frozen a 512, 2-branch da used=513. Correttezza invariata (E3 gia' validato).

FIX: i call site del dump usano il conteggio VALIDO (unpadded) invece del
n_kv della mask: llama_kv_cache::get_n_kv_stream(s0) (= used_max_p1(), API
pubblica "Kvex Module B: valid KV count (unpadded)", llama-kv-cache.h:213-214).
Aggiunto n_kv_dump dopo s0/stream_off (llama-graph.cpp ~:3413); i due call
site (2-branch e single-branch) passano n_kv_dump. La finestra [513,528]
cattura ora le prime 16 righe di merge (used 513..528) in entrambi i run;
la chain di token e' identica pre-flip (row 557) quindi A e B vedono le
stesse righe.

Build: llama.dll hash 68FFEA6FD87951082C8AD992F1F240B049494CBE5605AA98DD1CFB
011CD49E51; harness ricompilato, ALL_MATCH=True. Run di verifica lanciati
(shell sh_276e542c). Esito atteso: "dbg window hit" con n_kv 513..528 + slot
registrati + dump_*.bin ~6 MiB (256 slot x 24 KB). Poi: rimuovere la stampa
debug temporanea, rebuild finale, e confronto per-layer (H-AMPLIFY vs bug).

### Update 2026-12-15 (parte 6): fix n_kv unpadded FUNZIONA, ma il dump
### catturava la riga 761 (graph reuse) - il paradosso attn-vs-logit si spiega

Run sh_276e542c completato (exit 0): dump_A.bin / dump_B.bin = 394,076 byte
(28 -> 394K): 16 slot per run, TUTTI a n_kv=513 (16 layer x 1 riga), non le
16 righe attese. Causa: il grafo viene costruito UNA volta alla prima riga
con pad 768 (row 512) e poi RIUTILIZZATO (graph reuse) per tutte le righe
513..761 (pad resta 768): build_attn_mha non viene richiamato, ma il nodo
cpy del dump E' nel grafo e viene rieseguito a OGNI forward, sovrascrivendo
lo stesso buffer host (slot registrati a build time, writer atexit legge il
buffer a process exit). Il dump etichettato n_kv=513 conteneva quindi i dati
dell'ULTIMA esecuzione = riga 761 (n_kv=762).

Evidenze [MISURATO]:
- Token chain dei dumprun = E3 originali 762/762 IDENTICI (A e B): il dump
  NON perturba la compute, i run sono fedeli.
- Logit del dumprun A-vs-B riproducono ESATTAMENTE i numeri E3 originali:
  row 512 max_abs 0.2983 (prima riga di merge), rows 513-526 0.26-0.42,
  row 527 spike 1.5352, flip row 557 (argmax 733 vs 1690), post-flip fino
  a 34.34. Il floor di logit ~0.3 e' GENUINO, non un artefatto.
- Confronto attn A-vs-B sui dump (etichettati 513): delta enorme (il=3:
  max_abs 0.79, cos 0.893, norm delta 9.3 su ~20; layer profondi fino a 9.6,
  argmax FALSE ovunque). MA e' il confronto riga 761(A) vs riga 761(B): le
  chain token divergono dal flip 557, quindi sono forward di SEQUENZE
  DIVERSE - delta enorme atteso. NON e' un bug 2-branch: e' un artefatto
  del dump (buffer sovrascritto dalla riga 761 sotto l'etichetta 513).
- Il paradosso "delta attn 45% al layer 3 ma logit 0.3" si risolve: il delta
  attn misurato NON era della riga 512.

FIX (nessuna ricompilazione, nessuna modifica al codice): LLAMA_GRAPH_REUSE
_DISABLE=1 (gia' supportato, llama-context.cpp:420-426) forza la rebuild del
grafo a ogni forward -> ogni riga della finestra [513,528] viene registrata
con il proprio slot + offset buffer e il cpy gira UNA volta sola (la riga
corretta).
Atteso: 256 slot per run (16 righe x 16 layer), dump ~6.3 MB. La compute e'
invariata (stesso op graph): la chain token check lo verifica.

Script e3_attn_dump.ps1 aggiornato con $env:LLAMA_GRAPH_REUSE_DISABLE="1".
Prossimi passi: rilancio dump -> verifica chain (762/762) -> comparatore
per-layer sui VERI rows 513..528 -> verdetto H-AMPLIFY vs bug -> rimozione
stampe debug temporanee + rebuild finale + re-sync hash.

### Update 2026-12-15 (parte 7): VERDETTO MISURATO - H-AMPLIFY, il 2-branch
### e' CORRETTO. Il floor ~0.3 e' amplificazione caotica di un seed FP
### irriducibile (~4e-4), NON un bug del path 2-branch.

Run con LLAMA_GRAPH_REUSE_DISABLE=1 (shell sh_276f90b9): dump 6,304,796 B =
256 slot/run (16 righe 513..528 x 16 layer). Chain token 762/762 IDENTICA agli
E3 originali (A e B): disabilitare il reuse non perturba la compute.

MISURAZIONI CHIAVE [MISURATO] (e3_attn_cmp.py + e3_attn_struct.py):
- il=3 (PRIMO layer attn, input bit-identico ad A e B: le 48 layer SSM non
  usano KV e lo stato ricorrente a row 511 era identico): delta locale della
  merge = norm 3.9e-4, max_abs 5.5e-5 (rel ~2e-5), argmax identico. La merge
  e' MATEMATICAMENTE ESATTA: il delta e' rumore di associativita' FP32 di
  qualsiasi riordino delle operazioni (coerente con Test C: merge-vs-full
  max_dOut ~2e-6 su sintetico).
- ERRORE DISTRIBUTITO SU TUTTI GLI HEAD (concentrazione top4/total 1.2-1.7,
  tra uniforme 0.82 e full-concentration 2.0): NESSUNA firma di bug di
  allineamento head / layout LSE / slice mask (quelli concentrerebbero).
- NESSUNA crescita del delta con n_ram a il=3/7: esclude un errore
  sistematico del branch CPU pesato da w_r (~n_ram/n_kv).
- PROFILO PER-LAYER = propagazione del seed: med max_abs 1.5e-4 (il=3) ->
  2.5e-1 (il=63), ~1600x su 15 transizioni attn (~1.6x/layer); poi il=63 ->
  logits ~13x (norm finale + lm_head). Totale seed->logit ~63,000x (riga 512:
  logit delta norm 24.6 su seed 3.9e-4). Internamente coerente su tutto il
  profilo: propagazione genuina, non errore localizzato.
- HOTSPOT a n_kv=528 (riga 527): delta attn esplode (il=47: 0.72 -> 49.98;
  il=63: 2.7 -> 12.1) - STESSO momento dello spike di logit 1.5352 gia' visto
  in E3. Caos del modello su quella riga, non errore sistematico.
- Floor di logit 0.26-0.54 (norm 25-50) su righe 512-526; flip a riga 557
  (margin 0.00069 = coin flip sotto QUALSIASI riordino FP); f16 control
  (sessione precedente): stesso floor ~0.3 -> NON e' artefatto q8_0.

PERCHE' il verdetto automatico del comparatore ("REAL BUG", soglia med 0.05)
e' FUORVIANTE: la soglia era tarata sull'errore LOCALE del layer, ma il delta
per-layer misurato include l'errore PROPAGATO dai layer precedenti (l'input a
ogni layer differa gia' dal seed). L'unico layer con input identico e' il=3:
il suo delta (1.5e-4 med) E' l'errore locale della merge - ed e' FP noise.

IMPLICAZIONE: il floor ~0.3 e' ineliminabile per QUALSIASI implementazione che
riona il compute (2-branch, kernel fusi, GPU diverse, batch diverso): e' il
floor di caos del modello. Il 2-branch non aggiunge errore oltre a quello di
qualsiasi riordino. La gate va decisata su questa base (opzioni al punto
"decisione gate" sotto) - NESSUNA tolleranza alzata unilateralmente.

NOTA METODOLOGICA (da tenere per i prossimi dump): con graph reuse attivo il
nodo cpy del dump viene rieseguito a ogni forward del grafo riusato e il
buffer atexit contiene l'ULTIMA riga, non quella della build. Per dump
per-riga usare SEMPRE LLAMA_GRAPH_REUSE_DISABLE=1.

Prossimi passi: (1) decisione gate dell'utente sul criterio E3 (opzione sotto);
(2) rimuovere le stampe debug temporanee da kvex_attn_dump_mha + rebuild
llama.dll/harness + re-sync SHA256; (3) grow-to-fit (min(2x, free) via
ggml_backend_dev_memory); (4) E5 gate re-run.

### Update 2026-12-15 (grow-to-fit implementato + gate re-run completi)

**Grow-to-fit** [MISURATO - implementato, inerte nei test]: in
`llama_kv_cache::kvex_gather_grow` (llama-kv-cache.cpp:867-888) il target 2x
e' ora clampato alla VRAM libera del device via `ggml_backend_buft_get_device`
+ `ggml_backend_dev_memory` (cuMemGetInfo sotto). Semantica:

- clamp = min(target, fit) con fit = free_bytes / (n_stream * (bpt_k + bpt_v))
  - entrambi i buffer nuovi K+V devono stare nella VRAM libera (i vecchi sono
    allocati fino alla migrazione D2D: picco old+new coperto dal clamp);
- allineato al chunk size (cblk), mai shrink (std::max con pool_ctx corrente),
  resta sotto full_pool_ctx;
- se non c'e' spazio nemmeno per un chunk: return precoce -> spill in arena RAM;
- `ggml_backend_dev_memory` ritorna void (GGML_ASSERT su device null): il
  clamp e' saltato se dev==null o free==0 (fallback comportamento precedente);
- NON e' un cap (decisione utente "nessun cap su VRAM"): usa piu' VRAM quando
  disponibile; l'unico limite e' la VRAM fisica. Ordine clamp: target 2x ->
  knob KVEX_GATHER_MAX (test-only) -> VRAM libera.

**Build**: llama.dll nuovo hash `22053B79F73D7A0892974BE32F47FBA5B56C352CB95A
64833110B0FCD59F0D9F`; harness step4_dump ricompilato; ALL_MATCH=True.
(Stampe debug rimosaic: rimosse prima di questo build, cleanup verificata.)

**Gate re-run (E5) - tutti verdi o invariati** [MISURATO]:

- CPU: kvex-lse-test 6/6, kvex-lse-cpu-test 2/2, kvex-host-attn-test 20/20,
  kvex-gather-tier-test -d 1 8/8 (i casi growth/grow-over esercitano il path
  grow con la query dev_memory attiva), test_tier 333/0.
- Smoke A==B (passoc, 3252 tok prompt, 3060): GEN_MATCH=True, EXITCODE=0.
  Timing A 61.37 / B 63.03 ms/tok (~2.7% costo 2-branch).
- Gate A2 strict PASS su entrambi i run: kv_pool.h2d==0, kv_pool.d2h==0
  (A: solo d2d 122,413,056 B; B: solo d2d 72,835,072 B + kv_append.d2h
  43,415,552 B = anomalia backlog, fuori dalla definizione A2).
- E3 master re-run (p1 A+B, 762 righe): catene token_ids BIT-IDENTICHE al
  baseline originale del 14/12 (A: BECC...B7DD, B: 4D73...7ED) -> il build
  grow-to-fit e' comportamentalmente neutro (clamp inerte: VRAM libera
  abbondante vs pool 512 tok). Gate p1: stessi numeri noti H-AMPLIFY
  (max_abs 34.3376 riga 724, min_cos 0.3912 riga 616, flip 557, margin
  0.00069, agreement 0.6113; criteri PASS: prefix/no_nan/identical_prefix/
  divergence_margin). Backup baseline in e3\p1_A_orig1214 / p1_B_orig1214.

**Aperto (NON bloccante)**: decisione utente sul criterio gate E3 (opzioni
(a)-(d) sopra: tolleranza relativa al margine / valutazione pre-flip / floor
assoluto / ridefinizione criterio iii). Nessuna tolleranza alzata
unilateralmente.

Prossimi passi: (1) decisione gate E3 dell'utente; (2) backlog: anomalia
kv_append.d2h, decisione partials f16, scaling arena CPU-FA a ctx lungo,
gate 2-GPU calibrato quando dev0 si libera.

### Update 2026-12-15 (parte 8): gate E3 ridefinita DECISION-BASED + E3 COMPLETA (p1/p2/p3 PASS)

L'utente ha deciso il criterio gate E3 in due passaggi (NESUNA tolleranza
alzata unilateralmente; ogni soglia e' stata esplicitamente approvata):

**Passo 1 - margin-relative**: il comparatore e' stato riscritto (e3_check.py,
legacy salvato in e3_check_strict_legacy.py) per valutare i criteri logittici
solo sulle righe con input identico (finestra [0, first_input_div)) e
tollerare il primo flip solo se il margine top-2 baseline < soglia. L'utente
ha fissato le soglie (ii): max_abs <= 2.0, cos >= 0.99 (bound dal floor di
caos MISURATO su p1: worst riga 527 = 1.535 / 0.99477). p1 PASS.

**Passo 2 - evidence p2 -> decision-based**: p2 (prompt code 478 tok, n_kv a
990) ha dato un regime DIVERSO [MISURATO]:
- CATENA TOKEN BYTE-IDENTICA (SHA256 4CAB50F9... entrambi, 512/512 tok,
  first_div=None) -> il 2-branch e' funcionalmente CORRETTO.
- MA delta logittici ampi nel tail: max_abs 14.62 (riga 967), min_cos 0.689
  (riga 885), ~150 righe con max_abs > 1.0. Su TUTTE queste righe is_top1 =
  False (il delta massimo non tocca mai il top-1); margini baseline 1.76-15.45
  (grandi), head top-5 muove < 3.2. I delta si concentrano nel tail del vocab
  248k (riga 967: delta 14.6 su vocab 54802, fuori top-5).
- Interpretazione: stesso floor di caos H-AMPLIFY di p1, ma su contesto piu'
  lungo il seed ~4e-4 amplificato ~63,000x seed->logit arriva a O(10-15). Le
  soglie assolute (ii) calibrate su p1 NON generalizzano: il caos e'
  dipendente dalla lunghezza del contesto, NON e' un invariante di qualita'
  del 2-branch.

**Decisione utente finale - gate DECISION-BASED**: la gate misura cio' che il
2-branch controlla realmente - le DECISIONI. Criteri gated:
- (i)  prefisso < cap bit-identico (bug = differenza);
- (ii) no NaN su nessuna riga (merge rotto = NaN/spazzatura);
- (iii) catena token: identica nelle prime 64 righe; il primo flip e'
  tollerato solo se margine top-2 baseline < 0.5 (un flip con margine maggiore
  e' un bug non spiegato).
Report-only (NON gated): agreement generata (post-flip i contesti differiscono,
agreement < 1 e' forzato); max_abs/cosine sulle righe comparabili (diagnostica
di caos). La fedelta' di grandezza resta coperta dai gate per-layer (Test C
9/9 + dump il=3) dove e' controllabile.

**E3 COMPLETA - tutti e 3 i prompt PASS** [MISURATO] (decision-based):
- p1 (tech, 250 tok): flip riga 557, margine 0.00069 (tollerato), agreement
  0.6113; diag max_abs 1.535 / cos 0.9948 (riga 527).
- p2 (code, 478 tok): NESSUN flip, agreement 1.0000 (512/512); diag max_abs
  14.62 / cos 0.689 (caos tail, non gated).
- p3 (ita, 251 tok): flip riga 528, margine 0.00912 (tollerato), agreement
  0.5508; diag max_abs 0.412 / cos 0.9996 (finestra pre-flip corta, 16 righe).

NOTA comparatore: e3_check.py ora emette RESULT: PASS/FAIL sui 4 criteri
gated; i numeri di caos (max_abs/cos/agreement) sono in diagnostics_report_only
nel JSON. e3_master.ps1 / e3_p23.ps1 / e3_p3.ps1 usano il comparatore nuovo.

Prossimi passi: backlog - anomalia kv_append.d2h, decisione partials f16,
scaling arena CPU-FA a ctx lungo, gate 2-GPU calibrato quando dev0 si libera.

### Update 2026-12-15 (parte 9): --kvex-balance-vram rifatto per il regime DINAMICO (DP proporzionale + mmproj + MTP)

L'utente ha approvato il redesign (2026-12-15): il bilanciamento deve mirare al caso
"gestione dinamica della VRAM" (grow-to-fit + spill in RAM), contando il draft MTP e
il modulo vision esterno. Implementato DENTRO --kvex-balance-vram (nessun flag nuovo).

**Obiettivo nuovo**: massimizzare il MINIMO su i device di

    ratio_i = (free_i - mmproj_i - extra_i - static_i) / pool_rate_i

dove pool_rate_i = byte del pool KV a ctx pieno dei layer attn assegnati a i, e
ratio_i = frazione di ctx pieno che sta nella VRAM di i (ctx di spill = ratio * ctx).
Ratio uguali = tutti i device esauriscono il pool allo STESSO ctx = stesso punto di
spill (il difetto del loader default: dev0 satura a ~221k tok mentre dev1 sta idle
fino a 383k - il complaint utente). Solver: DP esatta su blocchi contigui di slot,
O(n * act^2) (n device, act slot GPU); transizione infattibile se budget < 0; il
device tail deve tenere >= n_pinned slot (nextn + output: il loader li piazza in
coda al range); device con pool_rate == 0 -> ratio +inf (mai spill); infattibile nel
complesso -> split default invariato + warning.

**Gate rilassata al footprint STATICO** (pesi + SSM + MTP + draft pool + F16): il
pool a ctx pieno NON deve piu' stare in VRAM (lo spill in RAM e' by design, requisito
"quando finisce la VRAM si usa la RAM"). La vecchia gate full-ctx bloccava il
bilanciamento esattamente nel caso d'uso dynamic.

**mmproj vision** [MISURATO]: nuovo campo common_params.mmproj_mem_usage (map
dev -> byte); server-context.cpp lo riempie con la stima mtmd (mtmd_get_memory_usage)
prima di common_init_from_params; il balancer la sottrae dal device stimato DOPO la
scelta MTP (la scelta MTP usa la free RAW: il mmproj non e' ancora resident al
momento del bilancer) e ricalcola total_free; riga INFO per device ("mmproj estimate
X MiB on CUDAi").

**Fix bug preesistente (MTP double-count)**: quando il device MTP coincideva col
tail, mtp_weights veniva contato due volte (la base includeva gia' gli slot pinned e
extra li riaggiungeva). Ora extra += mtp_weights solo se mtp != tail; il solver
greedy vecchio riceve il paramentro n_pinned. Accounting MTP invariato: mtp = argmax
free RAW; extra[mtp] += draft pool (+ pesi se mtp != tail); extra[tail] -= pesi
(credito pinned).

**Correzione token_embd** [MISURATO dal loader]: token_embd.weight resta su CPU
(dev_input = cpu_dev, llama-model.cpp:1971-1973, "always keep it on the CPU") - il
balancer NON lo modella su GPU (l'assunzione precedente era sbagliata; la simulazione
e' stata corretta: D:\Temp\opencode\balance_sim2.py supersede balance_sim.py).

**Fallback**: nessun pool denso (pool_total == 0, es. senza gather-Fa) -> il vecchio
solver greedy equal-free (con i fix n_pinned/mtp).

**Simulazione offline** [MISURATO, balance_sim2.py, GPU clean + 500 MiB overhead/GPU]:
DP -> split 35/31 (attn 8/8), entrambi i ratio 1.1148 -> ctx pieno FITT in VRAM su
entrambi (~292k tok vs 262k ctx, ~0.49 GiB idle ciascuno); loader default 38/28
(attn 9/7) -> spill a ~221k su dev0 con dev1 idle fino a 383k.

**Test live** [MISURATO]:

- 0.8B qwen35 (24 blk, attn a 3/7/.../23, BF16) con strata che aveva momentaneamente
  rilasciato dev0 (~15.1 GiB free): split 15/10, attn 3/3 per device (dev1 = vincolo,
  ratio 1755%/1316% - posizioni attn grossolane, 3/3 e' l'ottimo max-min), READY 8 s,
  generazione coerente.
- 27B + mmproj + MTP (config utente + --kvex-balance-vram + --mmproj): log =
  "mmproj estimate 1109 MiB on CUDA0" (stima worst-case mtmd, > gli 861 MiB del file);
  "MTP block (weights 1329 MiB + draft pool 544 MiB) on CUDA0" (argmax free raw);
  split 35/31 (slot 0..34 / 35..65), attn 8/8, ENTRAMBI "pools fit 71% of the ctx"
  (ratio identici: la DP ha eguagliato il punto di spill); extra CUDA0 +1873 /
  CUDA1 -1329 (credito pinned, mtp != tail); gate statica passata. Il 71% riflesso la
  VRAM libera al momento del run (strata dinamica su dev0); su GPU clean la simulazione
  da' ~111% (fit totale).

**Nota formato log**: l'header stampa kv_size = PAD(n_ctx / n_seq_max, 256) (cache per
sequenza); i MiB per attn layer = n_stream * kv_size * bpt - con n_stream == n_seq_max
coincidono con i byte a ctx pieno per attn layer (544 MiB a 262144 q8_0). La colonna
"mtp" per-device e' l'extra netto (spostamento MTP + draft pool + buffer F16).

**Build/test**: modifiche solo in common/ + tools/server/ -> llama.dll hash INVARIATO
(22053B79...), ggml-cuda.dll invariato (3DB59696...), harness gia' in sync (nessun
re-sync necessario); test_tier 333/0 re-run come safety net (compila src/ direttamente,
non e' toccato da queste modifiche); i gate CPU (lse/host-attn/gather) linkeano la
llama.dll bit-identica, non ri-eseguiti.

**File (uncommitted)**: common/fit.cpp (solver DP kvex_balance_solve_proportional +
fix n_pinned/mtp + mmproj + gate statica + log nuovo), common/common.h
(mmproj_mem_usage + commento kvex_balance_vram), common/arg.cpp (help text),
tools/server/server-context.cpp (handoff della stima mmproj).

Prossimi passi: (1) gate 2-GPU calibrato su GPU clean (run UTENTE, strata fuori da
dev0); (2) backlog invariato: anomalia kv_append.d2h, decisione partials f16, scaling
arena CPU-FA a ctx lungo, protocollo head184 (sezione 94 di CHECKPOINT.md).

### Update 2026-12-15 (parte 10): run calibrato UTENTE sul 27B + correzione mmproj

**Run utente 27B + --kvex-balance-vram + --mmproj** [MISURATO]: il bilanciere e'
corretto - split 35/31 (attn 8/8), ratio 74% (dev0) / 71% (dev1, vincolante); la DP
massimizza il MINIMO e con la granularita' a blocchi di slot non puo' pareggiare
oltre: boundary 36/30 -> min 61.7% (attn 9/7), boundary 34/32 -> min 66.6% (pesi
sbilanciati, attn ancora 8/8). Free atteso a ctx pieno: dev0 -1098 MiB / dev1 -1221
MiB = spill ~1.1-1.2 GiB per device con STESSO ctx di spill (~186-194k tok): regime
dinamico come da design. Il runtime conferma: "grows on demand to 262144", "no VRAM
cap (CUDA pool, RAM on overflow)". strata occupava ~2.2 GB di dev0 (free 14125 MiB
al bilancer).

**Correzione mmproj** [MISURATO - probe GGUF]: `unsloth-IQ4_NL_QWEN4\
mmproj-qwen4-BF16.gguf` e `models\qwen4-35b-a3b\mmproj-BF16.gguf` hanno
clip.vision.projection_dim = 2048 -> sono per modelli classe A3B (n_embd 2048), NON
per il 27B (n_embd 5120): mtmd_init_from_file fallisce con "mismatch between text
model (n_embd = 5120) and mmproj (n_embd = 2048)". Il mmproj corretto per il 27B e'
`D:\models\mmproj-BF16.gguf` (888 MB, projection_dim 5120, projector
qwen3vl_merger, vision 27 block image 768). La config utente originale di lavoro NON
aveva --mmproj: la vision e' opzionale su questo modello.

**Nota accounting**: la stima mmproj del bilanciere (1109 MiB su CUDA0 nel run) e'
calcolata dal server sul file PASSEDATO prima della validazione mtmd - ha seguito il
file sbagliato ma il percorso di accounting e' verificato; col file corretto la stima
sara' leggermente piu' alta (projector 5120) e la DP si riadattera' da sola.

### Update 2026-12-15 (parte 11): over-reserve MTP quando non richiesto - FIX

**Sintomo riportato dall'utente** [MISURATO, 3 run]: bilanciamento "sbagliato" in
tutte le configurazioni (no moduli: 5.0/3.7 GB free dev0/dev1; MTP: dev1 con piu'
free di dev0; visione+MTP: idem). Il run NO moduli (senza --spec-type, senza
--mmproj) mostra la prova del bug: il loader stampa "model has unused tensor
blk.64.* -- ignoring" (MTP NON caricato) ma il bilanciere stampa comunque
"mtp 1873 MiB" su CUDA0 e sceglie 36/30 compensando 1.8 GB fantasma.

**Catena evidenze**: (1) common/common.cpp:1746 - i tensor MTP si caricano solo se
`mparams.load_mtp = params.load_mtp || spec-type == DRAFT_MTP`; (2)
src/llama-model.cpp:4311 - `if (!ml.load_mtp) mtp |= TENSOR_SKIP` (i tensor nextn
non vengono creati); (3) common/fit.cpp:1697 (prima del fix) - il accounting MTP del
bilanciere era innescato solo dai metadati GGUF (`n_layer_nextn > 0`), senza guardare
se MTP viene realmente caricato. Correlato: src/llama-model.cpp:1987 spostava il
blocco MTP + l'OUTPUT layer sul device con piu' VRAM libera ANCHE senza load_mtp
(codice del commit 3690dd95d, non upstream): con MTP spento l'output (~950 MiB) finiva
su dev0 mentre il bilanciere se l'aspetta su tail.

**Sospetto doppio caricamento MTP: NOTATO E SCARTATO** [MISURATO, aritmetica dai log
utente]: il contesto draft riusa i pesi del modello target
(`llama_init_from_model(model_tgt, ...)` speculative.cpp:2767), nessun secondo
copia dei pesi. Il calo di VRAM activating MTP e' tutto spiegato da: (a) stato
ricorrente DeltaNet 4x - `n_rs_seq = need_n_rs_seq() = draft.n_max = 3` snapshot di
rollback per seq (common.cpp:1757; allocazione reale
`n_planes = n_stream*(1 + n_rs_seq)`, llama-kv-cache-dsv4.cpp:1005): 12 -> 49 MiB per
layer, sui 48 layer DeltaNet di ENTRAMBE le GPU; (b) pesi nextn ~335 MiB su dev0;
(c) draft pool 544 MiB on-demand. Verifica: dev0 free 4627 -> 3266 = -1361 MiB ~
27 SSM layer * 37 + 335 nextn; dev1 2864 -> 2070 = -794 ~ 23 * 37. Coerente.

**FIX applicato** (uncommitted):
- common/fit.cpp: nuova bool `mtp_loaded = mparams.load_mtp && n_layer_nextn > 0 &&
  n_mtp_first >= i_gpu_start && arch != "graniteswitch"` (mparams.load_mtp gia' OR-ato
  da common.cpp:1746 prima della chiamata del bilanciere, common.cpp:1313). Con
  MTP non caricato: slot[] dei layer nextn azzerati (i byte GGUF di blk.64 erano
  fantasma nel DP), mtp_weights = draft_pool = 0, n_pinned = 1 (solo output su tail).
  Con MTP caricato: comportamento invariato.
- src/llama-model.cpp:1987: lo spostamento device di blocco MTP + output ora richiede
  `params.load_mtp`; senza, l'output segue lo split (tail) come il bilanciere assume.

**Obiettivo confermato dall'utente**: la RAM si usa per i chunk KV solo quando la VRAM
di ENTRAMBE le schede e' esaurita (massimizzare l'uso della VRAM prima dello spill,
per i tps) = obiettivo (b) gia' implementato (equalize del pool exhaust point).

**Build/test** [MISURATO]: llama.dll + llama-server rebuild (--parallel 1); llama.dll
NUOVO hash 6A76EA7E69AC7A56 (llama-model.cpp toccato); harness step4_dump rebuildato,
check_hashes ALL_MATCH=True su 5 pair; gate tutti verdi: test_tier 333/0,
kvex-lse-test 6/6, kvex-lse-cpu-test 2/2, kvex-host-attn-test 20/20,
kvex-gather-tier-test 8/8. Warning C4244 alla compilazione di llama-model.cpp:683
preesistente (llama_meta_device_get_split_state), non correlato.

**Origine del bug [VERIFICATO con git]**: entrambi i punti sono codice del fork, non
della baseline upstream. (1) common/fit.cpp e' un file upstream (creato da cfe9838d2,
feature --fit "estimated memory per device") ma la funzione common_kvex_balance_vram e
il flag --kvex-balance-vram sono solo del fork (de6ff46e8 + 69b3538f2; grep "kvex" su
upstream/master = vuoto). (2) Lo spostamento MTP+output sul "device con piu' VRAM
libera" (llama-model.cpp:1987) non esiste in upstream (grep "most free VRAM" su
upstream/master src/ = vuoto); aggiunto dal fork in 3690dd95d (antenato di HEAD,
verificato con merge-base). Il meccanismo load_mtp e' invece upstream e coerente
(common.cpp:1745 OR con spec-type, common.h:593, llama.h:357, TENSOR_SKIP a
llama-model.cpp:3979 in upstream/master): la baseline diceva gia' al loader di
saltare i tensor MTP non richiesti, il codice del fork ignorava quella fonte di
verita'. Il warning "unused tensor blk.64.* -- ignoring" e' comportamento upstream
del loader. Nessuna correzione dovuta a upstream; il bug si manifestava solo col
flag del fork --kvex-balance-vram (e, per la parte 2, in ogni run senza --spec-type).

**Prossimi passi**: (1) run di verifica UTENTE sulle 3 configurazioni (no moduli /
MTP / visione+MTP, GPU clean): senza --spec-type NON deve piu' comparire la riga
"MTP block ..." e lo split deve riequilibrarsi; con --spec-type invariato; (2) backlog
invariato: anomalia kv_append.d2h, decisione partials f16, scaling arena CPU-FA,
protocollo head184 (sezione 94 di CHECKPOINT.md).

### Update 2026-12-15 (parte 12): OOM 3-slot riverificata + fix (a) retry-with-shrink

**OOM riverificata dagli screenshot UTENTE** [MISURATO]: PID 8720, 3 slot in un
server (slot id 0/78/126), fallimento quando il ctx supera 65536 token (capacita'
attuale del pool). Alcuni layer sono cresciuti 65536->131072, altri sono falliti;
il chunk fallito da 136 MiB = 131072 * 1088 B = K-only q8_0 su dev0 (4060 Ti).
L'evento OOM NON ha ucciso il processo: l'arena RAM a 2 branch ha funzionato e i
task sono ripresi (degradazione graceful, non crash - la precedente ipotesi
GGML_ABORT e' CORRETTA: erano grow failure rumorosi, non abort).

**VRAM al momento del fallimento** [MISURATO, screenshot]: 4060 Ti (scheda display,
~20 processi desktop) 331 MiB liberi; 3060 1154 MiB liberi. La clamp del grow-to-fit
legge la VRAM libera una volta (cuMemGetInfo) ed e' ottimistica sulle GPU WDDM con
display (frammentazione + riserva desktop): radice dei grow failure rumorosi.

**Verdetto --kvex-fa-q8**: il flag NON e' la causa dell'OOM; il gate runtime dei
kernel passa per questo modello. Esiste un mismatch LATENTE tra il gate del
bilanciere (common/fit.cpp:1719: head_dim==256 && GQA>4) e il gate runtime
(ggml/src/ggml-cuda/fattn-common.cuh:91-134: richiede anche mask!=null,
max_bias==0, logit_softcap==0, K->ne[1]%256==0, allineamento) -> backlog.

**Fix (a) APPROVATO + IMPLEMENTATO** (uncommitted): retry-with-shrink in
`llama_kv_cache::kvex_gather_grow` (src/llama-kv-cache.cpp, ~righe 890-922). La
clamp fissa il target; se l'alloc fallisce, dimezza l'headroom sopra la capacita'
attuale (floor = pool_ctx_k / pool_ctx_v), chunk-aligned (cblk), max 4 tentativi
(bounded: il backend CUDA logga GGML_LOG_ERROR per ogni cudaMalloc fallito,
ggml-cuda.cu:1056); al successo aggiorna new_k/new_v alla size vincente e procede
alla migration esistente; logga l'esito finale una sola volta. Invariante
"never shrinks" preservato (mai sotto pool_ctx_k). Zero toccate al solver.

**Fix (b) DEFERRED**: prima l'ambiente (spostare il cavo display sulla 3060 =
4060 Ti pura compute; minimizzare l'uso GPU di Windows: HW acceleration off nelle
app, effetti visivi off, impostazioni per-app), poi misurare, poi decidere se
serve una riserva di headroom per il gather nel bilanciere. Nessuna euristica del
solver per ora.

**Build/test** [MISURATO]: llama.dll + llama-server rebuild (--parallel 1);
llama.dll NUOVO hash E180612A912AB88E. Harness step4_dump rebuildato (prima run:
llama-common.dll DIFF perche' la build di llama-server ha rigenerato llama-common
dopo l'harness; seconda run dopo il build principale completo: OK). Check finale
ALL_MATCH=True su 7 pair (llama, ggml, ggml-cuda, llama-kvex, ggml-base, ggml-cpu,
llama-common). Gate CPU verdi: test_tier 333/0, kvex-lse-cpu-test 2/2. I gate che
toccano la GPU (kvex-gather-tier-test, kvex-host-attn-test, kvex-lse-test) sono
lasciati all'UTENTE (vincolo: GPU condivise col server Qwen).

**Working tree**: solo src/llama-kv-cache.cpp modificato (+29/-2), uncommitted.

**Prossimi passi**: (1) test GPU UTENTE con il fix (a) - procedura pulita: strata
OFF, entrambe le GPU ~0 VRAM, run a 3 slot - per verificare che il retry ripulisca
i grow failure transitori; (2) UTENTE applica i cambiamenti ambientali (display
alla 3060 / minimizzazione GPU Windows) e rimisura; poi decisione sul fix (b);
(3) backlog invariato: mismatch latente gate fa-q8, anomalia kv_append.d2h,
decisione partials f16, scaling arena CPU-FA, protocollo head184, bundle su
secondo disco.

---

## Parte 13 - Ispezione kernel CPU FA q8_0 + microbenchmark (2026-12-17)

Obiettivo: trovare il collo di bottiglia reale dell'attention CPU sull'arena RAM
(ramo CPU della 2-branch, `cur_r` in llama-graph.cpp:3453-3488) prima di
ottimizzare. Solo ispezione + misura: NESSUNA modifica al repo in questa fase.

**Struttura reale dei loop** [verificato nel codice]:
- Path attivo per q8_0: `ggml_compute_forward_flash_attn_ext_f16_one_chunk`
  (ggml/src/ggml-cpu/ops.cpp:8834). QUERY-MAJOR: il loop esterno scorre le righe
  di query `ir` (= stream x head x posizione query, riga 8924), per ogni riga
  riscansiona TUTTE le `nek1` chiavi dell'arena (riga 8964).
- Per ogni (riga, chiave): mask + `kq_vec_dot` q8_0 (fuso AVX2+FMA, nessun
  buffer di dequant per K: arch/x86/quants.c:1372) + `expf` scalare +
  `v_to_float` + `ggml_vec_mad_f32`.
- Path `tiled` (ops.cpp:9082, riordino KV-major con tile 64x64): DISABILITATO
  per q8_0 (gate `kv_is_f32_or_f16`, ops.cpp:9566-9570) e comunque richiede
  `neq1 >= 64` (GGML_FA_TILE_Q=64, ggml-cpu/common.h:9) - inaccessibile con
  MTP (n_q <= 4). Path `split_kv` (ops.cpp:9509): richiede KV f16/f32 e
  neq1==1 - inaccessibile con MTP.
- Divisione del lavoro (ops.cpp:9543-9592): SOLO sulle righe di query
  (`nr = neq1*neq2*neq3`), 4 chunk per thread, `ggml_threadpool_chunk_add`
  dinamico. Mai sulle chiavi, mai per KV head.

**Ridondanze confermate**:
1. V dequantizzata PER (riga, chiave): `v_to_float` = `dequantize_row_q8_0`
   (ggml.c:750 -> ggml-quants.c:556, loop SCALARE, nessuna versione SIMD x86)
   in un buffer scratch V32 da 1 KB, poi mad. Lo STESSO blocco V viene
   dequantizzato GQA x n_q volte: 6 head query x 4 posizioni = 24 volte per
   blocco V (config UTENTE: 24 query head, 4 KV head, DK=DV=256).
2. Round-trip scratch: 1 KB scritto + 1 KB riletto per (riga, chiave).
3. K: nessuna dequant ridondante (dot fuso i8), MA l'arena completa viene
   rilettura per ogni riga: 24x traffico memoria sullo stesso KV head.
4. `expf` scalare per chiave (non vettorializzato).

**Microbenchmark** [MISURATO, CPU-only]: `D:\Temp\opencode\kvex_fa_bench.cpp`
(fuori dal repo), replica esatta del nodo 2-branch: q F32 [256, n_q, 24, 1],
k/v q8_0 [256, n_ram, 4, 1], mask F16 zero, LSE F32, prec F32, n_kv_max=0,
`ggml_backend_cpu_init` + `ggml_backend_graph_compute`. i5-12400F (6C/12T):

```
q8_0  n_q=1 n_ram=  8192 th=12    3.297 ms   0.0168 us/(riga*chiave)
q8_0  n_q=1 n_ram= 32768 th=12   13.612 ms   0.0173
q8_0  n_q=1 n_ram= 65536 th=12   30.253 ms   0.0192
q8_0  n_q=4 n_ram=  8192 th=12   13.404 ms   0.0170
q8_0  n_q=4 n_ram= 32768 th=12   54.500 ms   0.0173
q8_0  n_q=4 n_ram= 65536 th=12  101.972 ms   0.0162
q8_0  n_q=1 n_ram=131072 th=12   51.096 ms   0.0162
f16   n_q=1 n_ram=  8192 th=12    2.018 ms   0.0103
f16   n_q=4 n_ram=  8192 th=12    6.456 ms   0.0082
f16   n_q=4 n_ram= 32768 th=12   31.832 ms   0.0101
q8_0  n_q=4 n_ram= 32768 th= 1  327.445 ms   0.1041
q8_0  n_q=4 n_ram= 32768 th= 2  169.258 ms   0.0538
q8_0  n_q=4 n_ram= 32768 th= 4  100.473 ms   0.0319
q8_0  n_q=4 n_ram= 32768 th= 6   77.499 ms   0.0246
q8_0  n_q=4 n_ram= 32768 th=12   51.775 ms   0.0165
```

**Lettura dei numeri**:
- 1 thread: ~0.10 us/(riga*chiave) ~ 420 cicli @ 4 GHz. La dequant V scalare
  stimata 250-350 cicli => 60-75% del costo per (riga, chiave). Conferma
  indipendente: q8_0 e' 1.7-2.1x piu' lento di f16 a parita' di forma (la
  dequant f16 e' vettorializzata e ~8x piu' economica).
- Scaling 1->12 thread: 6.3x (SMT + banda memoria). A n_ram=32768 ogni call
  legge ~1.7 GB (96 righe x 17.8 MB di arena riletti) => ~33 GB/s a 52 ms:
  vicino alla banda di piattaforma; a n_ram grandi il kernel e' anche
  memory-bound e la ridondanza 24x pesa ancora di piu.
- Corrispondenza con i 75 ms dell'UTENTE: n_q=4 (MTP attivo) + n_ram ~45k
  a 12 thread = ~75 ms per layer. Il ramo CPU e' il costo per-layer dominante
  (ramo GPU ~0.04-2 ms); i 750 us dell'anchor sono solo il fill, non l'attention.

**Opzioni di ottimizzazione** (da confermare con UTENTE prima del codice):
- A) chirurgica: dequant V fusa AVX2 + mad diretta (niente scratch V32, niente
  `dequantize_row_q8_0` scalare) dentro one_chunk, solo per q8_0. Nessun cambio
  strutturale, fallback portabile invariato. Atteso 1.5-2x.
- B) strutturale: kernel a gruppi GQA+n_q (il riordino proposto: per KV head,
  per blocco KV, dequant 1 volta, poi 24 righe di query) + split-KV sull'arena
  con il meccanismo partials gia' esistente (ggml_flash_attn_ext_reduce_partials,
  ops.cpp:9539). Atteso 2.5-3.5x + 24x meno traffico memoria. Cambia grande:
  richiede conferma design.
- Scartata: dequant dell'arena a f16 allo spill (raddoppia il footprint RAM,
  obiettivo contrario; e f16 resta solo 1.7x piu' veloce).

**Stato**: in attesa di decisione UTENTE su A/B. Benchmark rieseguibile con
`kvex_fa_bench.exe` (lib dal build Release) per confronto prima/dopo.

---

## Parte 14 - Fix A IMPLEMENTATO: dequant V q8_0 fusa AVX2 (2026-12-17)

Decisione UTENTE: procedere con A (chirurgica) poi B (strutturale); A e' il passo
incrementale verso B. Vincoli confermati: architettura KVEX invariata, footprint
q8_0 invariato, nessuna assunzione di speedup - tutto misurato.

**Modifica** (ggml/src/ggml-cpu/ops.cpp, UNCOMMITTED):
1. Nuova helper statica `fattn_vec_mad_q8_0_f32(n, y, x, vs)`: dequant q8_0 nei
   registri + accumulo pesato diretto in VKQ32, niente scratch V32. Path AVX2
   (4x cvtepi8_epi32 + cvtepi32_ps + mul d + fmadd vs per blocco da 32) + fallback
   scalare portabile. Ordine di arrotondamento identico a dequantize_row_q8_0 +
   ggml_vec_mad_f32 (t = qs*d, poi fma(t, vs, acc)) -> bit-identico su AVX2.
   L'helper resta in ops.cpp ed e' riutilizzabile dal kernel raggruppato B.
2. Gate in one_chunk: `v_mad_q8_0 = (v->type == Q8_0 && DV % 32 == 0)` sotto
   `#if defined(__AVX2__)`; altrimenti il path originale v_to_float+mad invariato.
3. Include "ggml-quants.h" (pattern come amx/mmq.cpp) per block_q8_0/QK8_0.
   Niente altri cambios: wdata layout, path f16/f32, split-KV, tiled, maschere,
   LSE, partials - tutto intatto. Il ramo V16 non e' toccato.

**Correttezza** [MISURATO]: harness `D:\Temp\opencode\kvex_fa_corr.cpp` (5 config:
n_q 1/2/4, n_ram 512..32768, maschera causale -inf + maschera finita con bias,
out + LSE dumpati): **BITWISE IDENTICAL** prima/dopo su tutti i config (0 valori
diversi, abs/ulp = 0). Gate CPU: test_tier **341/0**; kvex-lse-cpu-test **2/2**
(Test A = path one_chunk, Test B = reduce_partials).

**Benchmark prima/dopo** [MISURATO, matrice richiesta 6 n_ram x 3 n_q x 3 thread
= 54 config, file `D:\Temp\opencode\bench_before.txt` / `bench_after.txt`]:
- Speedup **2.2x - 3.1x** su tutta la matrice; ~2.7-3.0x a n_ram 2k-16k, ~2.5x a
  65536 (il muro di banda MEMORIA limita il gain ai grandi n_ram).
- 12 thread, n_q=4: 512: 0.788->0.295 ms; 8192: 13.16->4.44; 32768: 52.38->19.48;
  65536: 103.70->41.42.
- 12 thread, n_q=1: 32768: 13.54->5.28 ms.
- 1 thread, n_q=4: 32768: 321.26->122.10 ms.
- costo per (riga,chiave) 1 thread: 0.098-0.107 -> 0.035-0.042 us (~150 cicli).
  Costi residui stimati: K dot fuso ~50-70 cicli, V dequant+mad fuso ~45, expf
  scalare ~25-35, mask/bookkeeping ~20-25.
- Scenario UTENTE (n_q=4, n_ram ~45k, 12 thread): ~75 ms -> ~27 ms per layer.
- Scaling thread invariato (~6.3x a 12 thread): il collo restano banda + SMT.

**Build/hash** [MISURATO]: ricompilato solo ggml-cpu.dll (ggml-base no-op,
timestamp invariato); llama.dll NON ricompilata. Harness step4 ricompilato
(POST_BUILD copy DLL): SHA256 ggml-cpu.dll engine == harness =
9C2A3C221B1BE7BE5827615C56AC29044B12A058F958DFB8AB7008A82D7B3AAD (MATCH).

**Pendente UTENTE** (GPU condivise, l'agente NON avvia inferenza GPU):
1. End-to-end decode: run canonico (run_20_6.ps1) con la nuova ggml-cpu.dll,
   confrontare tok/s prima/dopo (il ramo CPU era ~75 ms/layer, ora ~27 ms:
  (token time dovrebbe scendere proporzionalmente se il ramo CPU domina).
2. Reconcile waiting: non c'e' ancora instrumentation del ramo CPU/merge nel
   server; se serve misurarla separatamente e' necessario un anchor dedicato
   (da discutere - cambio di codice da approvare).
3. Test GPU del fix (a) retry-with-shrink (parte 12) ancora in sospeso.

**Working tree**: src/llama-kv-cache.cpp (+29/-2, fix a), ggml/src/ggml-cpu/ops.cpp
(fix A), docs/KVEX_T4_CHECKPOINT.md - tutti uncommitted.

**Prossimo passo**: design B (kernel raggruppato GQA + n_q) da presentare e fare
confermare. Stima onesta POST-A: B elimina la dequant V ripetuta 24x (ora ~30% del
residuo) e il traffico memoria 24x (conta ai grandi n_ram): atteso ~1.3-1.5x su A a
n_ram medio-basso, ~1.5-2x a n_ram alto. NON garantito: da misurare. Complessita'
media-alta (nuovo kernel o estensione del tiled, split-KV con partials, scheduling).

---

## Parte 15 - Fix B1 IMPLEMENTATO: kernel raggruppato GQA + speculative query (2026-12-17)

B1 = primo passo strutturale di B: le righe che condividono una testata KV
(gruppo GQA x posizioni speculative) sono processate insieme su tile di KV, in
modo che ogni tile V venga dequantizzato UNA volta e riutilizzato su tutte le
righe del gruppo, invece di una dequant per riga (come fa A). Approccio
incrementale B1 -> B2 (split-KV) -> B3 (scheduling adattivo), con benchmark e
checkpoint per stages.

**Modifiche** (ggml/src/ggml-cpu/, UNCOMMITTED; build principale NON toccata):
1. `ops.cpp`:
   - helper `fattn_dequant_q8_0_f32(n, y, x)`: dequant q8_0 -> FP32 AVX2 per il
     tile V condiviso (4x cvtepi8_epi32 + cvtepi32_ps + mul d per blocco da 32),
     fallback scalare portabile. Stesso arrotondamento di `dequantize_row_q8_0`
     (y = qs*d, rounding singolo) -> identico ai valori del path A/originale.
   - nuovo kernel statico `ggml_compute_forward_flash_attn_ext_f16_one_chunk_grouped`
     (SEPARATO da one_chunk, che resta bit-identico ad A): sub-block di
     `GGML_FA_GROUP_BLOCK=32` righe -> loop sui gruppi KV -> tile KV con dequant V
     condivisa -> per riga score/softmax/`ggml_vec_mad_f32` contro il tile ->
     finalization (sinks, LSE, dst write) copia verbatim da one_chunk. Ordine di
     operazione per riga identico a one_chunk (chiavi ascendenti, stessa sequenza
     softmax) -> bit-identico. Supporta sinks, LSE, max_bias (ALiBi per riga),
     logit_softcap. Niente partials (il path split e' f16/f32 only).
   - reader env statici (lambda-init, una volta per processo): `KVEX_FA_GROUPED`
     (default on; "0" = fallback A), `KVEX_FA_TILE` (clamp [1, 64], default 8).
   - gate dispatcher (ramo non-split): `use_grouped = KVEX_FA_GROUPED && !use_ref &&
     v->type==Q8_0 && k->type==v->type && DV%QK8_0==0 && neq3==1 && rk2==rv2`.
     Chunking group-aware: un chunk per thread (massima V-reuse) invece dei 4x chunk
     di A. Path F32/f16, split-KV, tiled, maschere, LSE, partials: invariati
     (use_grouped=false -> ramo else = chunking + one_chunk originali).
   - vincolo `k->type==v->type` (NOTA: aggiunto in revisione): lo scratch Qq per
     riga e' dimensionato `DK/2` float = 2 B/elem (headroom per Q quantizzato).
     Suffice per K q8_0 (~1.06 B/elem) e f16 (2 B/elem), MA NON per K f32
     (from_float scriverebbe DK*4 byte -> overflow). one_chunk dimensiona Q_q con
     `DK + CL_F32` float (molta piu' headroom). Il gate richiede K e V dello
     stesso tipo (q8_0 nel scenario KVEX) per escludere l'overflow; K!=V ricade
     sul path A (corretto, non ottimizzato). Caso K=f32/V=q8_0 non standard ma
     l'overflow latente e' un rischio correctness/security: fix con una riga.
2. `ggml-cpu.c`: budget wdata raggruppato nel caso FLASH_ATTN_EXT, SOLO quando
   `node->src[2]->type == Q8_0`: scratch per thread = acc (G_BLOCK x DV) + qq
   (G_BLOCK x DK/2) + vt (KV_TILE_MAX x DV), posizionato dopo le regioni one_chunk
   + partials. Per V F32 il budget e' 0 (invariato).
3. `common.h`: costanti `GGML_FA_GROUP_BLOCK=32`, `GGML_FA_GROUP_KV_TILE_MAX=64`,
   `GGML_FA_GROUP_KV_TILE_DEF=8` (vedi sweep sotto). Include `<cstdlib>`/`<cstring>`
   in ops.cpp per getenv/atoi/strcmp.

**Build** [MISURATO]: cmake separato `D:\Temp\opencode\build-b` (VS2022, Release,
GGML_CUDA=OFF, BUILD_SHARED_LIBS=ON, GGML_NATIVE=ON), target ggml/ggml-base/ggml-cpu
con `--parallel 1`. Il build PRINCIPALE (`build/bin/Release`) NON e' stato
ricompilato: SHA256 ggml-cpu.dll principale ancora
9C2A3C221B1BE7BE5827615C56AC29044B12A058F958DFB8AB7008A82D7B3AAD (VERIFICATO
invariato - i test GPU dell'utente non sono toccati). Tool corr/bench/lse ricompilati
a mano con cl contro le libreria di build-b.

**Correttezza** [MISURATO]: harness `kvex_fa_corr.cpp` esteso a 10 config
(n_q 1/2/4, n_ram 512..32768, 1/6/12 thread, maschera causale -inf, maschera finita
con bias, righe FULLY-MASKED -> LSE=-inf, ALiBi max_bias>0). Tre dump: A-main
(DLL principale), A-nuovo-DLL (build-b, KVEX_FA_GROUPED=0), B1 (build-b, default).
Esiti: A-main == A-nuovo-DLL **BITWISE IDENTICAL** (il nuovo DLL non ha toccato
A); A == B1 **BITWISE IDENTICAL** su tutti i 10 config (0 valori diversi,
abs/rel/ulp = 0). Gate: test_tier **341/0** (ricompilato dai sorgenti corrente);
kvex-lse-cpu-test **2/2** (path F32 one_chunk + reduce_partials invariati).

**Benchmark** [MISURATO, matrice 54 config = 6 n_ram x 3 n_q x 3 thread, file
`bench_b1_a0.txt` (A) / `bench_b1_final.txt` (B1 default)]:
- **Punto di produzione (n_q=4, 12 thread)**: n_ram=32768 21.72->16.74 ms (**1.30x**);
  n_ram=65536 42.81->32.67 ms (**1.31x**).
- n_q=4, 1 thread: 1.19x-1.45x (65536: 253.29->174.61). n_q=4, 6 thread: 0.92x-1.38x.
- n_q=4, 12 thread su tutta la gamma: 1.12x-1.31x.
- n_q=2: 1.0x-1.35x (vantaggio a 1/12 thread, ~neutro a 6 thread sui piccoli n_ram).
- n_q=1: 1 thread 1.16x-1.26x; 6/12 thread ~neutro con lieve regressione su qualche
  config (peggiore 0.89x a 512/6, 0.96x a 32768/12) - reuse basso (vedi sotto).
- Cumulativo su A: A gia' era 2.2x-3.1x sull'originale, quindi B1 porta il totale a
  ~2.9x-4.0x sull'originale al punto di produzione. NON e' uno speedup garantito:
  misurato su questa macchina (i5-12400F, RAM spill), da riverificare end-to-end.

**Sweep KV_TILE** [MISURATO, n_q=4, n_ram 2k-64k, 6/12 thread, un processo per tile]:
- tile in {4,8,16,32} entro ~5% l'uno dall'altro (rumore di run: t8 ha un outlier
  10% su 65536/12, t16 stabile 0.2-2%).
- tile=8 migliore o pareggiato ovunque: chiaramente migliore a 8192 (6.4/4.2 ms),
  ~2-5% migliore di t16 ai size di produzione (32768/12: 16.6 vs 17.5).
- Default portato a **8** (piu' consistente + scratch dequant piu' piccolo).

**Fattore di reuse** (analytico, = min(dr, G), dr = nr/nth righe per thread,
G = rk2*n_q righe per gruppo):
- n_q=4: 1 thread reuse=24 (capped da G); 6 thread reuse=16; 12 thread reuse=8.
- n_q=1: 12 thread reuse=2; 6 thread reuse=4.
Il reuse e' CAPPIATO da dr (righe per thread), non da G: e' il limite di B1 che B2
(split-KV + partials) rimuove, permettendo la reuse piena del gruppo fra thread.

**Analisi traffico memoria: logico vs DRAM** [ONESTA]:
- B1 legge V (e K) UNA volta per testata KV per thread invece di dr volte: riduzione
  del traffico logico/DRAM fino al fattore di reuse (8x al punto di produzione, 24x a
  1 thread) - MAI claiming di una riduzione DRAM di 24x.
- Lo speedup MISURATO e' pero' solo 1.2-1.45x, perche' DOPO A il kernel e'
  COMPUTE-BOUND (expf scalare + KQ vec_dot + softmax dominano), non DRAM-bound:
  ridurre il traffico V/K non si traduce linealmente in speedup.
- A bassi numero di thread la testata KV (n_ram*(DK+DV)*0.5 ~ 8-16 MB) e' in parte
  cachata in L3 (18 MB), quindi gia' in A le relettture fra righe sono in buona parte
  L3-hit e il savings di B1 e' minore. Ad alti thread la share L3 per thread cala ma
  la banda/SMT limita lo scaling.
- Working set per thread (regione grouped): acc 32 KB (G_BLOCK x DV x 4) + qq 16 KB
  (G_BLOCK x DK/2 x 4) + vt 8 KB (tile=8 x DV x 4) = 56 KB allocati; footprint per
  iterazione (riga, chiave) ~10 KB (riga acc 1 KB + tile vt 8 KB + K[ic] 128 B +
  Qq[r] 1 KB). L1d = 48 KB/core: acc da solo sfora L1 (va in L2), vt+K ci stanno.

**Limiti di B1** (da risolvere in B2/B3):
- Reuse capped da dr: a n_q=1 / 12 thread reuse=2 -> B1 ~neutro o lievemente
  regressivo. Il gate attuale (q8_0 + decode + rk2==rv2) non distingue questo caso.
- Nessun split-KV: un thread processa l'intero range di chiavi del suo chunk; la
  reuse fra thread del gruppo non esiste. B2 (split-KV + `ggml_flash_attn_ext_reduce_partials`)
  dara' la reuse piena del gruppo, ma CAMBIA l'ordine di addizione -> non piu'
  bit-identico, va validato con tolerance (gate 1e-2 LSE / 3e-3 out).
- Scheduling ancora statico (un chunk per thread). B3: scheduling adattivo.

**Runtime-selectable**: `KVEX_FA_GROUPED=0` riporta al path A (regressione/perf di
riferimento). `KVEX_FA_TILE=<n>` regola il tile (default 8). Entrambi letti una volta
per processo.

**Working tree**: ggml/src/ggml-cpu/ops.cpp (fix A + B1), ggml/src/ggml-cpu/ggml-cpu.c
(budget grouped), ggml/src/ggml-cpu/common.h (costanti B1), docs/KVEX_T4_CHECKPOINT.md,
src/llama-kv-cache.cpp (fix a) - tutti uncommitted.

**Prossimo passo**: B2 (split-KV + reduce_partials per reuse piena del gruppo fra
thread) da presentare e fare confermare; poi B3 (scheduling adattivo). Ognuno con il
proprio benchmark + checkpoint. In parallelo resta Pendente UTENTE (parte 14): test
end-to-end GPU di A (+B1) sul run canonico, e test GPU del fix (a) retry-with-shrink.

---

## Parte 16: indagine immutabilita' chunk VRAM dopo spill RAM (IN CORSO)

Nuovo task USER (2026-12-16): indagine focalizzata su "i chunk VRAM vengono
riscritti dopo lo spill RAM?" - solo ispezione/strumentazione/misura/report,
nessun cambio di policy di allocazione, nessun fix correttivo prima della root
cause dimostrata. Osservazioni baseline USER: ctx 65593->67001 con ram_chunks
12->480; incremento RAM per 128 token 48->44->40; identita' osservata
vram_chunks + ram_chunks == ctx - 25.

Stato: parti 1-3 completate (semantica contatori anchor, invarianti di spill,
audit completo dei write path VRAM). Conclusione strutturale: i chunk VRAM
completi sono immutabili dopo lo spill, TRanne (a) migrate del grow (D2D
on-device, una volta per evento), (b) re-append post-rollback MTP oltre il
boundary, (c) tail fill < 1 chunk per step (by design). La grow-after-spill e'
gestita da set_gather_pool (H2D arena->pool + memmove): l'invariante arena =
[bound, n_kv) regge. Aperti: O1 identita' ctx-25 non riproducibile dalla
formula con cblk=128/n_attn=16 (serve la decomposizione raw), O2 incremento
RAM decrescente (ipotesi: eventi grow), O3 tier[] stale dopo grow-over-spill
(distorce l'anchor, innocuo per la correttezza), O4 immutabilita' valida solo
sotto il boundary con MTP.

Detaili completi + plan strumentazione (KVEX_ANCHOR_DETAIL / KVEX_WRITE_LOG)
+ plan test: **docs/KVEX_VRAM_IMMUTABILITY.md** (checkpoint persistente
dell'indagine). Le domande A-H del report: lista esatta da richedere all'USER
(non archiviata); risposte strutturali gia' nelle sezioni 1-3 di quel doc.

Nessuna modifica di codice per questa indagine (solo doc). Working tree
invariato rispetto alla parte 15 (fix A/B1, fix a, balance reserve, MTP
instrumentation: tutti uncommitted, non toccati).
