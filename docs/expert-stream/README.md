# Expert + PLE Streaming Engine - Report tecnico (Fase 1: indagine)

Stato: indagine completata, proposta di architettura in attesa di approvazione.
Compagna di `KVEX_ARCHITECTURE.md` e `MODULO_B_FINDINGS.md`.

Obiettivo: far girare Qwen3.8-Flash-Next UD-IQ4_XS (93.67 GB) su 64 GB RAM + 16 GB
RTX 4060 Ti + 12 GB RTX 3060, streamando da disco (USB SSD a 467 MB/s) i due grandi
sistemi di pesi ad accesso dinamico:

- A. tensori MoE degli esperti (59.5 GB, selezione per token dal router)
- B. tabella PLE/engram `per_layer_token_embd.weight` (28.8 GB, lookup casuali a righe)

Vincoli: nessun carico sincrono uno-per-uno; niente LRU "a libro"; engine generico e
separato dall'architettura del modello; disattivabile; nessun cambio di comportamento
per modelli densi o MoE in memoria; nessun surrogato silenzioso di pesi mancanti.

---

## 1. Stato del fork (cosa gia' esiste)

Il fork Kvex contiene gia' l'infrastruttura su cui costruire (estenderla, non sostituirla):

| Componente | Dove | Cosa fa |
|---|---|---|
| MoE cache SLRU | `src/llama-moe-cache.cpp` | Banche VRAM per gli esperti residenti in host; slot map per layer; budget per device/gruppo; statistica hit/miss |
| Copy callback | `src/llama-context.cpp:2823` (`sched_copy_experts`) | A schedulazione, legge le id degli esperti selezionati, pianifica hit/miss (SLRU), carica i miss |
| Slot map nel graph | `src/llama-graph.cpp:2558` (`build_moe_cache_slots`) | `get_rows(slot_map, ids)` su host weight: forza un nuovo split e il callback di copy |
| `TENSOR_READ_LAZY` | `src/llama-model-loader.h:70` | I tensori marcati restano su disco (mmap), righe lette on-demand; `-lzm on|auto` (auto: tensori > 4 GiB) |
| Prefetch righe | `src/llama-impl.cpp:22` (`llama_prefetch_rows`) | `PrefetchVirtualMemory` (Windows) / `madvise` (Linux): best-effort, senza attesa di completamento |
| buft override | `common/common.h:1271` (`LLM_FFN_EXPS_REGEX`), `-ncmoe` | Forza gli expert tensor su host (CPU buffer) |
| VRAM balance fit | `common/fit.cpp` (lavoro in corso, non committato) | `common_kvex_balance_vram`: split dei layer per VRAM libera residua |

Numeri chiave della MoE cache esistente:

- i gruppi di layer condividono le banche: il budget (bytes) viene convertito in
  `n_slots` = numero di slot esperto per gruppo (NON per layer), con costo per slot
  pari ai byte dei 3 expert tensor (gate+up+down)
- con un budget di ~20 GB si ottengono ~7.4k slot per il gruppo standard di 43 layer
  (~32% dello spazio esperti del gruppo, condiviso tra i layer)
- regola di bypass: `min(n_tokens * n_expert_used, n_expert) > n_slots` => la cache
  viene saltata (prefill ubatch >= 512 tocca tutti i 512 esperti per layer)
- `max_batch = 32` token per ubatch oltre i quali la cache non si usa

### Il collo di bottiglia attuale (messo a punto nell'indagine)

Nel percorso corrente, alla schedulazione di ogni ubatch:

1. `ggml_backend_tensor_get_async` + `ggml_backend_synchronize` per leggere le id
   (sincronizza l'intero stream CUDA del backend)
2. i miss vengono caricati con `ggml_backend_tensor_set_async` da `w->data`, che e'
   la memoria mmap del file GGUF (non pinned): il driver CUDA fa lo staging della
   sorgente in una buffer pinned interna SUL THREAD CHE CHIAMA (lo scheduler), e le
   page fault da USB SSD (467 MB/s sequenziale) bloccano lo scheduler
3. il trasferimento H2D e' serializzato sullo stream di compute del backend:
   nessun overlap tra trasferimento e compute degli altri layer

In caso di miss completi, 48 layer x 10 esperti x ~2.42 MB = 1.16 GB/token
=> ~2.5 s/token di stall sul thread scheduler. Tutto il gioco e' ridurre i miss e
de-bloccare gli I/O dal percorso critico.

---

## 2. Inventario del modello

File: `D:\models\unsloth-UD-IQ4_XS\` (3 shard, totale 93.67 GB)

| Shard | Contenuto |
|---|---|
| 00001 (10 MB) | solo metadati, 0 tensori |
| 00002 (46.41 GB) | 373 tensori: embd, PLE, blk 0-14 (parziale) |
| 00003 (40.83 GB) | 851 tensori: blk 14-47 |

Architettura: `qwen4exp` (già supportata dal fork, `src/models/qwen4exp.cpp`)

- 48 blocchi ibridi: 36 SSM (linear attention) + 12 full attention (i%4==3, QSA sparse,
  indexer top_k 2048)
- MoE: 512 esperti per layer, top-10 con gating softmax, FFN esperto 640
- embd 2560, vocab 248320, ctx max 262144
- hyper-connections: count 4, low_rank 320
- PLE: solo nel blocco 1 (vedi sezione 5)
- no MTP

### Distribuzione dei pesi (misurata dai dump JSON)

| Categoria | n tensori | Dimensione |
|---|---|---|
| esperti (`ffn_{gate,up,down}_exps`) | 144 | 59,520 MB (63.5%) |
| tabella PLE (`per_layer_token_embd`) | 1 | 28,800 MB (30.7%) |
| attention (qkv/out/gate/indexer) | 192 | 2,279 MB |
| embd + output | 2 | 1,197 MB |
| hyper-connections | 387 | 695 MB |
| SSM | 252 | 643 MB |
| router (`ffn_gate_inp`) | 48 | 252 MB |
| shared experts | 192 | 251 MB |
| PLE conv/norm (blk 1) | 6 | 35 MB |

### Layout degli esperti (verificato)

Tensori 3D consolidati per layer, non uno per esperto:

- `blk.N.ffn_gate_exps.weight` [2560, 640, 512]
- `blk.N.ffn_up_exps.weight`   [2560, 640, 512]
- `blk.N.ffn_down_exps.weight` [640, 2560, 512]

Quantizzazione mista (UD):

| Matrice | Tipo | n layer | MB/layer | MB/experto |
|---|---|---|---|---|
| gate | IQ3_S (21) | 47 | 360.45 | 0.704 |
| gate | IQ4_XS (23) | 1 (blk 2) | 445.64 | 0.870 |
| up   | IQ3_S (21) | 47 | 360.45 | 0.704 |
| up   | IQ4_XS (23) | 1 (blk 2) | 445.64 | 0.870 |
| down | IQ4_NL (20) | 43 | 471.86 | 0.922 |
| down | Q8_0 (8) | 5 (blk 2,4,30,46,47) | 891.29 | 1.741 |

Esperto standard (43 layer): 0.704 + 0.704 + 0.922 = 2.33 MB.
blk 2: 0.870 + 0.870 + 1.741 = 3.48 MB. blk 4/30/46/47 (down Q8_0): 3.14 MB.

Per token (decode): 48 layer x 10 esperti x ~2.42 MB medi = **1.16 GB di dati esperto**.
Per ubatch di prefill (512 token, cache in bypass): tutti i 512 esperti/layer =>
59.5 GB di traffico per ubatch, ~116 MB/token (stesso ordine del decode).

---

## 3. Mappatura tensori esperti -> file/offset/dimensione

Estratta dai dump JSON generati da `expert-stream/tools/gguf_summary.py`
(`D:\models\unsloth-UD-IQ4_XS\*.gguf.json`, tabella completa per tensore:
nome, tipo, dimensioni, offset, dimensione).

- Shard 00002: PLE (off 528499744, 28.80 GB), `token_embd` (675 MB),
  `output` (521 MB), expert tensor blk 0-14
- Shard 00003: expert tensor blk 14-47

Ogni tensore esperto e' continuo nel file: offset + nb[2]*e identifica i byte dell'
esperto e. A runtime l'engine ottiene (file idx, offset) da
`llama_model_loader::weights_map` (`llama_tensor_weight{idx, offs}`), accessibile via
`llama_model_base::ml`; le letture asincrone usano handle propri (il `llama_file`
del loader non e' thread-safe: seek+read su fd condiviso).

---

## 4. Hardware e banda

| Risorsa | Valore |
|---|---|
| GPU 0 | RTX 4060 Ti 16 GB, PCIe 4.0 x8 (~25 GB/s, da docs KVEX) |
| GPU 1 | RTX 3060 12 GB, PCIe 4.0 x16 (~55 GB/s) |
| RAM | 64 GB |
| Disco (D:) | Initio 3639S SSD via USB, 932 GB |
| Read sequenziale misurato | **467 MB/s** (8 GB letti, 2 trial, `expert-stream/tools/disk_bench.py`) |
| Read random 4 KB | DA MISURARE (Fase 2, test dedicato): da 0.2 a 1 ms/lettura atteso su USB |

### Analisi di prestazioni (decode, 1 token)

| Scenario | Tempo/token |
|---|---|
| tutto in VRAM | ~4 ms (compute bound) |
| RAM -> GPU (PCIe, no disco) | ~46 ms (1.16 GB / ~25 GB/s effective) |
| disco -> tutto (nessuna cache) | ~2.5 s (1.16 GB / 467 MB/s) |

La hit rate sui tier veloci e' l'unico fattore che determina la velocita'.
Budget VRAM disponibile per la MoE cache: 28 GB - 5.4 GB (pesi densi)
- KV (12 layer attn, ctx moderato) - compute ~ 18-22 GB.

### Analisi di prestazioni (prefill)

- ubatch 512 tocca tutti gli esperti: 59.5 GB per ubatch da disco
  => ~127 s/ubatch di tempo disco se tutto cold, ma:
  - il prefill e' compute-heavy: il tempo disco si sovrappone al compute
  - H2D a 80 GB/s aggregati (2 GPU): 0.74 s/ubatch di sola banda PCIe
  - il costo dominante e' il primo prefill; i prefili successivi leggono
    dalla page cache / dalle banche
- PLE prefill: 16 righe/token x 4096 token = 65.5k righe, traffico pagina
  worst case ~268 MB (se tutte cold) => ~0.6 s da disco, sovrappiabile

---

## 5. Tabella PLE / engram (indagine indipendente)

### 5.1 Rappresentazione GGUF e posizione fisica

- Tensore: `per_layer_token_embd.weight`
- Dimensioni: [160, 320001536] (160 dim, 320.001.536 righe), IQ4_NL (20)
- Dimensione: 28,800,138,240 B = **28.80 GB**, esattamente 90 B per riga
  (160 elementi x 4.5 bit)
- Posizione: **shard 00002** (00002-of-00003.gguf, `split.no = 1`), offset
  528,499,744, terminale a 29,328,637,984 (dentro i 46.41 GB del file)
- Non c'e' "shard 4": il modello ha 3 shard; la tabella e' dentro lo shard 2,
  non fornita separatamente

### 5.2 Supporto nel fork

- Non esiste un flag `--ple` in questo fork: la PLE e' abilitata automaticamente
  dai metadati GGUF (`qwen4exp.ple.*`) e richiede il lazy-mode (`-lzm on` o
  `auto`, la tabella a 28.8 GB passa il filtro > 4 GiB di `auto`)
- L'implementazione e' completa e gia' nel fork per 4 arch: qwen4exp
  (`src/models/qwen4exp.cpp`), gemma3n, gemma4, deepseek41 (engram)
- Il tensore e' creato con `TENSOR_READ_LAZY` (qwen4exp.cpp:217): buffer host,
  backed da mmap; il prefetch best-effort (`llama_prefetch_rows`) e' gia'
  cablato nella `set_input` del graph (qwen4exp.cpp:1389)
- Conclusione: il percorso da estendere e' TENSOR_READ_LAZY + prefetch, non un
 'opzione da introdurre

### 5.3 Hash e lookup (esatti, dal code)

Costanti del modello (metadati GGUF):

- `ple.layers = [1]` (solo blk 1), `ngram_size = 3`, `heads_per_ngram = 8`
- `n_heads = (3-1) * 8 = 16` righe per token
- `conv_kernel = 4`, `eos = 248044`, `image_token = 248056`
- `layer_multipliers = [23703573157769, 20109073645365, 8052911324071]`
- 16 bucket: offset da 0 a 300,001,275, vocab ~20,000,0xx per bucket

Algoritmo (host-side, `set_input` di qwen4exp.cpp:1323):

```
finestra ctx[] di n_gram token, EOS resetta la finestra (e' come se mancasse)
per n in 2..3:
    mixed = (ctx[0]*m[0]) ^ (ctx[1]*m[1]) ^ ... ^ (ctx[n-1]*m[n-1])   (int64)
    per head g del bucket di n:
        riga = mixed % vocab[h] + offset[h]
```

Le 16 righe (una per head) sono lette con `ggml_get_rows` dalla tabella lazy,
appiattite in [2560, T] (160 dim x 16 head), poi nel blk 1: lora key/value,
rmsnorm grouped, gate sigmoid, conv1d depthwise dilata (kern 4, dil 3) con
storia per sequenza nel recurrent cache, iniezione nell'hidden.

### 5.4 Pattern di accesso

| Grandezza | Valore |
|---|---|
| righe/token | 16 (una per head) |
| dati tabella/token | 16 x 90 B = **1,440 B** |
| traffico pagina cold/token | 16 x 4 KB = **64 KB** (amplificazione 44x sui dati) |
| localita' | nessuna: l'hash distribuisce uniformemente nei 16 bucket da ~20M righe; righe adiacenti nello stesso 4 KB page: probabilita' trascurabile |
| batch | dentro un token niente dedup; tra token di uno stesso ubatch le righe sono quasi tutte distinte; prefill 4096 tok = 65.536 righe |
| prefetch | **esatto a 1 token di anticipo**: le righe del token t+1 dipendono solo da token id gia' noti al sampling (finestra di 3 token). A differenza degli esperti (predizione euristica), qui la previsione e' deterministica |

### 5.5 Valutazione dei tier PLE

- Banda: 1.44 KB/token e' irrilevante anche a 100 tok/s. Il problema e' la
  **latenza**: fino a 16 read random da 4 KB per token; la PLE e' un input del
  graph (si costruisce PRIMA del layer 0) => la sua latenza e' sul percorso
  critico di OGNI token
- IOPS: da misurare in Fase 2. Con 16 read pipeline (QD >= 16) e 467 MB/s
  sequenziale, il tempo e' ~0.1-1 ms/token; seriali a 0.5 ms/read => 8 ms/token
  (accettabile ma deleterio a 50 tok/s)
- **L1 GPU: non utile**. Le righe alimentano una sub-rete piccola nel blk 1;
  un'upload da 4 KB/token e' trascurabile; una banca GPU aggiungerebbe
  complessita' (slot map, eviction) senza guadagno misurabile. Scartata
  (riaprire solo se i dati lo richiedono)
- **L2 RAM: utile e sufficiente**. Due opzioni, in ordine di complessita':
  1. (semplice) garantire la residency delle pagine: l'engine legge asincrono
     le 16 pagine (4 KB) del token t+1 durante il compute del token t; la page
     cache di Windows fa il resto; nessun cambio di graph
  2. (robusto) banca di righe in RAM con slot map (pattern della MoE cache):
     [160, n_slots] in RAM + righe -> slot; eviction con frequenza pesata
     (count-min sketch sulle righe + decadimento temporale, NON LRU puro);
     1 GB = 11.1M righe (3.5% della tabella), 4 GB = 44.4M (13.9%)
- **L3 disco**: mmap esistente (fallback di sempre; un miss = attesa della
  lettura, mai surrogato)
- Hit rate: il testo naturale e' Zipfiano sugli n-gram; l'insieme caldo
  (righe distinte di bigram/trigram in una sessione) e' dell'ordine 1e5-1e6
  => 1-4 GB coprono la quasi totalita' del traffico reale; testo "ostile"
  (contenuto unico) degrada la hit rate, ma la latenza resta bounded dal
  percorso di lettura asincrona

### 5.6 Integrazione con lo streaming MoE

I due sistemi condividono:

- file (la PLE e' nello stesso shard 2 degli esperti blk 0-14)
- budget RAM (vedi sezione 10)
- scheduler I/O: una sola coda di letture con priorita':
  1. righe PLE del token corrente (deadline: prima del submit del graph)
  2. esperti del token corrente (deadline: dopo il router, prima del FFN)
  3. prefetch PLE + esperti del token successivo (lookahead)
- lettura dei file: handle dedicati per shard, coalescing di letture adiacenti
  (esperti consecutivi dello stesso layer = 1 lettura; pagine PLE in un 4 KB =
  gia' granulari)

Estendere, non sostituire: il percorso `TENSOR_READ_LAZY` + mmap resta il
fallback; l'engine PLE si aggancia dove gia' esiste il hook
(`llama_prefetch_rows` nella `set_input`) e, solo se abilitato, sostituisce la
sorgente del `get_rows` con la banca RAM (slot map, come per gli esperti).
Generico: funziona per ogni arch con `per_layer_tok_embd` +
`hparams.ple_n_heads > 0` (qwen4exp, gemma3n/4, deepseek41).

---

## 6. Architettura proposta

### 6.1 Tier

| Tier | MoE esperti | PLE |
|---|---|---|
| L1 VRAM | banche della MoE cache (SLRU esistente, estesa con eviction frequenza-pesata) | scartato (vedi 5.5) |
| L2 RAM | pool pinned di esperti (nuovo, `--expert-stream-mib`, default 0) | pagine garantite (fase 1 del subsistema) o banca righe con slot map (fase 2) |
| L3 disco | mmap GGUF (esistente) | mmap GGUF (esistente) |

### 6.2 Componenti

1. **`llama_stream_engine`** (nuovo file, `src/llama-stream-*.cpp`):
   - pool pinned esperti (cudaHostAlloc per device target; slot [expert] per
     layer-group), dimensione da CLI
   - banca righe PLE (RAM, slot map) opzionale
   - 1 thread I/O con coda a priorita' (letture da file con handle propri per
     shard; coalescing; completamento via event/condvar)
   - tabella di frequenza: EMA per (layer, esperto) e count-min per riga PLE;
     usata per (a) priorita' di lettura, (b) eviction, (c) riempimento iniziale
   - API: `plan_experts(il, ids)` / `ensure_experts(il, ids)` (blocca solo se
     necessario) / `source_expert(il, e)` / `plan_ple(rows)` / `ensure_ple(rows)`
2. **MoE cache estesa** (`llama-moe-cache.cpp`):
   - `copy()`: i miss si caricano da `source_expert()` (pinned,
     `cudaMemcpyAsync` su stream di copy dedicato, event-ordered con lo stream
     di compute) invece che da `w->data` (mmap non pinned); fallback a
     `w->data` se l'engine e' disabilitato
   - `slru.plan()`: selezione della vittima con frequenza pesata (tra i
     probation, evict chi ha frequenza EMA minore), resta SLRU come struttura
   - le id lette nel callback alimentano l'engine (apprendimento + prefetch del
     token successivo)
3. **Prefetch temporale (esperti)**: la selezione del token t (letta nel
   callback) e' la hint per il token t+1: l'engine mette in coda le letture
   degli esperti selezionati in t (per ogni layer) durante il compute di t.
   A regime, i miss del token t+1 sono coperti se la selezione sovrappone
   (tipico) o arrivano in tempo
4. **Prefetch PLE (esatto)**: dopo il sampling del token t, l'engine calcola
   le 16 righe di t+1 (hash noto, finestra di 3 token) e le mette in coda
   durante il gap di compute; hook nel decode context
5. **Invarianti di correttezza** (da preservare):
   - nessun `-1` di slot map arriva al `mul_mat_id` (tutti gli slot della
     selezione corrente validi prima del compute: l'engine garantisce,
     aspettando l'I/O se serve, con log; mai surrogato)
   - update della slot map dopo i caricamenti, prima della lookup op
   - order stream: copy event prima del matmul che usa lo slot

### 6.3 Disattivazione e non regressione

- `--expert-stream-mib 0` (default) + PLE engine off => comportamento
  identico a oggi, a byte (stesso percorso `w->data`)
- modelli densi: nessun expert tensor => engine inerte
- MoE in VRAM: la cache si attiva solo su esperti host-resident
- PLE senza lazy-mode: percorso invariato
- rollback: tutto il nuovo codice e' additivo; i file modificati hanno diff
  minimi e guardati da flag

---

## 7. Modifiche al source (elenco)

| File | Tipo | Cambiamento |
|---|---|---|
| `src/llama-stream-engine.h/.cpp` | NUOVO | pool pinned, banca PLE, thread I/O, coda priorita', frequenze, API plan/ensure/source |
| `src/llama-moe-cache.cpp` | MOD | miss caricati da source pinned (async su copy stream); vittima SLRU frequenza-pesata; feed delle id all'engine |
| `src/llama-moe-cache.h` | MOD | puntatore engine + API |
| `src/llama-context.cpp` | MOD | creazione engine accanto alla moe_cache; hook `on_sampled(token)` dopo il sampling; teardown |
| `src/models/qwen4exp.cpp` | MOD | `set_input` PLE: piano righe all'engine; se banca abilitata, `get_rows` dalla banca (slot map); percorso invariato se off |
| `src/models/gemma4.cpp`, `src/models/gemma3n.cpp`, `src/models/deepseek41.cpp` | MOD | idem (stesso hook, gia' presente come `llama_prefetch_rows`) |
| `include/llama.h`, `src/llama-cparams.h` | MOD | `expert_stream_mib`, `ple_bank_mib` in cparams |
| `common/arg.cpp`, `common/common.{h,cpp}` | MOD | `--expert-stream-mib N`, `--ple-bank-mib N` (default 0) |
| `src/CMakeLists.txt` | MOD | file nuovi |
| `tests/` | NUOVO | test unitari: coalescing, priorita', invarianti slot map; test-llama-archs gia' copre MoE cache host-experts |

Nessuna modifica a: `ggml/` (i copy usano le API backend esistenti),
`llama-graph.cpp` (la slot map PLE usa il pattern esistente di
`build_moe_cache_slots` solo se la banca PLE viene abilitata), arch densi.

---

## 8. Piano a fasi

### Fase 2 - PoC di configurazione (senza nuovo codice, o quasi)
- Rebuild di `build-kvhost` da HEAD (la build corrente e' di 0903813fe,
  antenata di HEAD + diff non committati: da rifare comunque)
- Configurare: densi su entrambe le GPU, esperti su host
  (`-ncmoe`/buft override), PLE lazy (`-lzm on`), `--moe-cache-mib`,
  split 2 GPU, ctx moderato
- Verificare esecuzione corretta (perplexity su prompt breve, confronto con
  reference se disponibile) e metriche baseline: hit rate MoE cache, stall
  schedulazione, tempo prefill, consumo RAM/VRAM
- **Misurare IOPS random 4 KB** del USB SSD (script dedicato): decide la
  strategia PLE (page-cache vs banca)

### Fase 3 - Core MoE asincrono
- pool pinned + thread I/O + overlap (copy stream dedicato)
- prefetch temporale (selezione del token corrente)
- eviction frequenza-pesata nella SLRU
- verifica: stessa output di Fase 2 (determinismo), tok/s decode, hit rate,
  zero stall su scheduler

### Fase 4 - Sottosistema PLE
- prefetch esatto 1-token (letture asincrone delle 16 pagine durante il
  compute del token corrente); garanzia di residency prima del submit
- se i dati di Fase 2/4 mostrano evizioni di page cache: banca righe con
  slot map + eviction count-min
- verifica: latenza PLE fuori dal percorso critico, output identico

### Fase 5 - Apprendimento, tuning, superficie CLI
- calibrazione iniziale delle frequenze (passo sui primi N token)
- statistica a regime (hit rate per tier, bytes letti da disco, latenze)
- tuning budgeti (20 GB VRAM / 14 GB pinned / 2 GB banca PLE come punto di
  partenza), documentazione operativa

---

## 9. Budget di memoria (64 GB RAM, 28 GB VRAM)

VRAM:
| Voce | Dimensione |
|---|---|
| pesi densi (2 GPU) | ~5.4 GB |
| KV (12 layer attn, ctx 8-32k) | ~0.5-2 GB |
| compute buffer | ~0.5-1 GB |
| **MoE cache (L1)** | **~19-21 GB** |

RAM:
| Voce | Dimensione |
|---|---|
| OS + applicazioni | ~6-8 GB |
| page cache pesi densi (mmap) | ~5.4 GB (condiviso) |
| **pool pinned esperti (L2)** | **~12-16 GB** (20-27% degli esperti) |
| **banca righe PLE (L2)** | **~1-2 GB** (11-22M righe) |
| page cache PLE + esperti (L3) | resto (~25-30 GB) |

La somma dei tier dedicati e' ~20 GB; il resto e' page cache elastica.
Nota: 5.4 + 14 + 2 = 21.4 GB di RAM "garantiti", dentro i 64 GB con margine.

---

## 10. Analisi dei rischi

| Rischio | Impatto | Mitigazione |
|---|---|---|
| IOPS random USB bassi (< 2k) | PLE cold: fino a ~8 ms/token; prefill PLE lento | pipeline QD>=16; letture 64 KB attorno alla riga (riempie 64 righe nella page cache, utile se Zipfiano); misurare in Fase 2 prima di progettare |
| RAM 64 GB stretta: evizione page cache | miss PLE/esperti inattesi | pool pinned (non eviliabile) per i tier dedicati; banca PLE con VirtualLock; budget espliciti via CLI |
| Thread scheduler che blocca (stato attuale) | latenze di schedulazione | Fase 3 sposta TUTTI gli I/O nel thread dedicato; il callback aspetta solo eventi (non I/O) |
| Invariante slot map (-1 al mul_mat_id) | output corrotto | `ensure` bloccante con timeout+log; test dedicati; il percorso off e' invariato |
| Budget MoE cache per gruppo (slot condivisi tra 43 layer) | hit rate per layer piu' bassa del "32%" nominale | frequenza-pesata + prefetch temporale; metriche per layer in Fase 2 |
| PLE sul percorso critico (input del graph, blk 1) | ogni fault e' latenza token | prefetch esatto 1-token; garanzia residency; fallback bounded (16 x 4 KB) |
| Multi-sequenza / spec decode (PLE) | hash per sequenza, rollback | l'engine tiene storia per-sequenza; le righe PLE sono pure input (niente stato da rollback); l'assert `n_seq_id == 1` esistente resta |
| blk 2/4/30/46/47 con layout diverso (IQ4_XS/Q8_0) | gruppi di cache separati, slot "sprecati" | il meccanismo di grouping esistente lo gestisce gia' (layout nel gruppo) |
| Build obsoleta + lavoro non committato in `common/fit.cpp` | PoC su codice sbagliato | rebuild da HEAD in Fase 2; decidere con l'utente lo stato del diff fit.cpp (committare/tenere) |
| 1.16 GB/token di traffico minimo (tutti i tier a regime) | floor di banda | non evitabile: e' la natura del modello; i tier riducono la parte da DISCO, non quella da RAM/VRAM |

---

## 11. Domande aperte (da approvare prima della Fase 3)

1. **Budget iniziali**: MoE cache 20 GB VRAM, pool pinned 14 GB, banca PLE
   2 GB: ok o diverso?
2. **PLE**: partire con la variante "page cache garantita" (nessun cambio di
   graph) e introdurre la banca solo se i dati lo richiedono, oppure direttamente
   la banca?
3. **Stato del diff in corso** su `common/fit.cpp` (VRAM balance, +397 righe)
   e file CUDA: committare prima di iniziare, o tenere come base sporca?
4. **Branch**: creare `feature/expert-stream` da HEAD per il nuovo lavoro?
5. **Prefill**: accettabile che il primo prefill legga 59.5 GB da disco
   (~2-3 min di overlap col compute) e che i prefili successivi siano molto
   piu' veloci?
6. **Test di correttezza**: c'e' un output di reference (es. da GPU con tutto
   in VRAM, o da API) contro cui confrontare token per token?

## 12. Riferimenti

- Dump tensori completi: `D:\models\unsloth-UD-IQ4_XS\*.gguf.json`
- Tool di analisi: `expert-stream/tools/` (gguf_summary.py, tensor_dims.py,
  size_report.py, disk_bench.py, shards-23-summary.txt)
- Codice MoE cache: `src/llama-moe-cache.cpp`, `src/llama-context.cpp:2823`,
  `src/llama-graph.cpp:2558`
- Codice PLE: `src/models/qwen4exp.cpp:1295-1540`, `src/llama-impl.cpp:22`,
  `src/llama-model-loader.cpp:1101`
- Build: `build-kvhost/` (0903813fe, obsoleta rispetto a HEAD a6439d882)
