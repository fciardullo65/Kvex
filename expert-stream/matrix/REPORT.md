# Step 0 - Report: benchmark matrix long-context

Dati: 2026-11-17 15:32 -> 2026-11-18 11:35 (wall, inclusi i gap tra le wave).
Scope: solo misurazioni. Nessuna modifica all'engine: fork `feature/expert-stream`
@ 740a12758, nessun flag nuovo. 9 righe, tutte `ok` (`results/summary.tsv`
contiene anche l'unico tentativo R128C_G interrotto, come storia; vedi sezione 7).

## 1. Scopo

Misurare il comportamento attuale (baseline) del modello MoE con contesto lungo
(8K-256K) su 2 GPU, esperti MoE su host (mmap) e MoE cache in VRAM, per
quantificare il costo di streaming degli esperti (disco -> RAM -> VRAM) in
funzione di: contesto, corpus (NL vs code) e stato della richiesta (COLD vs WARM).
Input al design dell'engine di streaming disk-backed (Kvex).

## 2. Setup

Modello: Qwen3.8-Flash-Next UD-IQ4_XS (unsloth), 93.67 GB, 3 shard
(10.4 MB metadata / 46.413 GB / 40.826 GB) in `D:\models\unsloth-UD-IQ4_XS\`.
Architettura ibrida (qwen4exp): `full_attn_interval = 4` (1 layer su 4 a
attenzione piena, 3 su 4 lineari con QSA k-pool che cresce con ctx) e layer PLE
(n-gram hash embeddings, lazy mmap, `-lzm on`). 48 blocchi MoE su host
(`-ncmoe 48`): esperti host 33950.00 MiB su CUDA0 + 22812.50 MiB su CUDA1 =
56762.5 MiB totali.

Hardware: 4060 Ti 16 GB (CUDA0) + 3060 12 GB (CUDA1), layer split di default;
RAM 63.8 GiB; disco D: con lettura sequenziale fredda ~470 MB/s
(misurata in campagna, sezione 6.6).

Argomenti server, comuni a tutte le righe (`matrix_driver.ps1`):

    -m <shard1> -ngl 99 -ncmoe 48 --moe-cache-mib <per riga> -lzm on
    -c <ctx> -ctk q8_0 -ctv q8_0 --parallel 1 -b 512 -ub 512
    --temp 0 --repeat-penalty 1.0 --seed 42 -lv 4 --no-warmup

KV in q8_0 su tutte le righe (con f16 le righe 256K non stanno in 16 GB di VRAM).
`--parallel 1`: slot singolo, nessuna richiesta concorrente. Sampling
deterministico (temp 0, seed 42). Un server fresco per riga (`--no-warmup`).

MoE cache effettiva per riga (dal log; VRAM residua dopo l'allocazione KV):

    riga     budget MiB   effettiva (C0+C1) MiB    ctx
    R08_G    20476        11920.3+8547.2 = 20467.6  8192
    R16_G    20281        11809.6+8467.8 = 20277.4  16384
    R32_G    19897        11582.1+8305.9 = 19888.0  32768
    R64_G    19130        11139.8+7986.6 = 19126.4  65536
    R128_G   17596        10242.6+7346.5 = 17589.1  131072
    R256_G   14529        8454.5+6066.2  = 14520.8  262144

(Stessi budget per R32C_G, R128C_G, R256C_G rispettivamente come R32_G, R128_G,
R256_G; valori effettivi identici alle controparti NL, stessa riga di ctx.)

Buffer KV per riga (dal log; le due coppie crescono linearmente con ctx,
rapporto 4:1):

    ctx      coppia main (C0+C1) MiB   coppia secondaria (C0+C1) MiB
    8192     59.5+42.5    = 102.0      14.9+10.6    = 25.5
    16384    119.0+85.0   = 204.0      29.8+21.3    = 51.0
    32768    238.0+170.0  = 408.0      59.5+42.5    = 102.0
    65536    476.0+340.0  = 816.0      119.0+85.0   = 204.0
    131072   952.0+680.0  = 1632.0     238.0+170.0  = 408.0
    262144   1904.0+1360.0= 3264.0     476.0+340.0  = 816.0

Il rapporto 1:4 e' coerente con `full_attn_interval = 4`: la coppia secondaria e'
il KV dei 12 layer a attenzione piena, la coppia main lo stato dei 36 layer
lineari/QSA.

## 3. Metodologia

### 3.1 Righe (rows.tsv)

    riga     corpus  ctx     budget MoE  prompt req1/req2        prompt req3        wave
    R08_G    nl      8192    20476      p1_tech                 -                1
    R16_G    nl      16384   20281      pfx_nl_16061            -                1
    R32_G    nl      32768   19897      pfx_nl_32445            -                1
    R64_G    nl      65536   19130      pfx_nl_65213            pfx_nl_64957     1
    R128_G   nl      131072  17596      pfx_nl_130749           pfx_nl_130493    2
    R256_G   nl      262144  14529      pfx_nl_261821           pfx_nl_261565    3
    R32C_G   code    32768   19897      pfx_code_32445          -                2
    R128C_G  code    131072  17596      pfx_code_130749         pfx_code_130493  3
    R256C_G  code    262144  14529      pfx_code_261821         pfx_code_261565  4

Corpora: NL = Guerra e Pace (inglese, pubblico dominio); CODE = sorgenti redis
7.4.0. Statistiche tenute separate. I prefissi sono dimensionati per ctx: il
conteggio token del file renderizzato (template + file, conteggio RAW, vedi
`prompts/corpus-manifest.txt`) e' scelto cosi' che task + n_gen <= ctx con
margine >= 16 token. Il prompt di req3 (512 gen) e' esattamente il prefisso del
prompt req1 troncato degli ultimi 256 token renderizzati.

### 3.2 Flusso per riga

1. Server fresco (nuovo processo, `--no-warmup`), attesa di "model loaded".
2. Evict: lettura di 70 GB di scratch (spinge le pagine del modello fuori dal
   page cache).
3. Canary di coldness: lettura di 1 GB da ogni shard; ABORT se il max e'
   >= 1000 MB/s (cache ancora calda).
4. Re-evict di 70 GB (il canary ha ri-cachato oltre 1 GB del modello).
5. Richieste: req1 (256 token gen) = COLD, req2 (stesso prompt, 256 gen) = WARM,
   req3 (prompt 512, 512 gen) solo per le righe con `has_req3 = yes`.
6. Stop server, parsing del log, fit check post-hoc per richiesta
   (`task + n_gen <= ctx`).

Gate per riga (in `metrics.json`): COLDNESS (canary < 1000 MB/s), FIT
(task + n_gen <= ctx), DETERMINISM (testo req1 == testo req2), ANCHOR (solo
R08_G: task.n_tokens = 301 e testo che inizia con `golden/p1_golden.txt`,
ri-baselined su q8_0 il 2026-11-17). Qualsiasi fallimento interrompe la riga.

Nota sul WARM: con `--parallel 1` e slot singolo, il server riusa il checkpoint
KV del prompt tra req1/req2/req3 (il log mostra `cached n_tokens = N,
memory_seq_rm [N, end)`): req2 ri-evalua solo la coda generata, req3 riusa il
checkpoint del prefisso da 256-K. Quindi il TTFT di req2/req3 (~0.3-4.2 s) e' il
costo di ripartenza, NON un prefill; il `prompt_tps` di req2/req3 in
`metrics.json` non e' comparabile con la velocita' di prefill. La MoE cache,
invece, resta calda tra req1 e req2 (stesso processo server): il confronto
COLD/WARM di decode e' valido.

Caricamento pesi: la prima riga di ogni wave (dopo un intervallo lungo) carica
fredda dal disco (~115 s), le altre 10-20 s (page cache calda dalla riga
precedente). Non impatta req1: il driver fa l'evict DOPO il load e prima delle
richieste.


## 4. Risultati: matrice principale

Tutte le righe: status ok, tutti i gate passati, n_gen completo (256/256/512),
stop_reason = length. "task" = token del prompt renderizzato (dal log server,
autoritativo). TTFT, tps e tempi dal log server (`log_chunks` in metrics.json).

    riga     corpus  ctx     task    TTFT req1  prompt   dec COLD  dec WARM  dec req3  canary
                 (tok)        (s)     tps r1    r1 (t/s)  r2 (t/s)  (t/s)     (MB/s)
    R08_G    NL      8192    301     153.4     1.96      5.04      21.97     -         911.1
    R16_G    NL      16384   16113   452.2     35.64     8.57      19.76     -         910.7
    R32_G    NL      32768   32497   651.7     49.87     9.56      17.90     -         895.7
    R64_G    NL      65536   65265   1012.9    64.44     8.97      15.08     14.26     907.9
    R128_G   NL      131072  130801  1724.8    75.85     8.00      12.02     11.47     907.0
    R256_G   NL      262144  261872  3192.1    82.05     5.63      8.23      7.51      895.7
    R32C_G   CODE    32768   32499   1011.5    32.13     10.92     19.13     -         908.6
    R128C_G  CODE    131072  130800  2280.6    57.36     8.88      12.38     11.93     905.9
    R256C_G  CODE    262144  261872  4273.9    61.39     5.05      7.37      7.49      899.1

Tempo totale req1 (prefill + 256 gen): 204.0 / 481.9 / 678.4 / 1041.2 / 1756.4 /
3236.8 / 1034.8 / 2309.0 / 4315.9 s (stesso ordine delle righe).

### 4.1 Dettaglio per richiesta

task = token prompt (log server); n_gen generati; TTFT = prompt_ms; eval = tempo
decode; curva = primo -> ultimo punto della decode curve (t/s), da
`decode_curve` in metrics.json (punti intermedi nei file).

    riga     req  task    n_gen  TTFT (s)  eval (s)  dec tps   curva (first->last)
    R08_G    r1   301     256    153.29    50.64     5.04      3.94 -> 4.93
             r2   301     256    0.31      11.61     21.97     19.77 -> 22.04
    R16_G    r1   16113   256    452.12    29.76     8.57      4.98 -> 8.35
             r2   16113   256    0.38      12.90     19.76     18.22 -> 19.91
    R32_G    r1   32497   256    651.69    26.68     9.56      6.29 -> 8.98
             r2   32497   256    0.51      14.24     17.90     16.91 -> 17.49
    R64_G    r1   65265   256    1012.74   28.42     8.97      6.06 -> 8.42
             r2   65265   256    0.51      16.91     15.08     14.49 -> 15.10
             r3   65009   512    4.22      35.83     14.26     14.44 -> 14.33
    R128_G   r1   130801  256    1724.51   31.88     8.00      6.11 -> 7.98
             r2   130801  256    0.66      21.21     12.02     11.53 -> 12.04
             r3   130545  512    6.05      44.56     11.47     11.37 -> 11.50
    R256_G   r1   261872  256    3191.53   45.31     5.63      3.74 -> 5.59
             r2   261872  256    0.91      30.97     8.23      7.33 -> 8.17
             r3   261616  512    6.93      68.01     7.51      7.46 -> 7.51
    R32C_G   r1   32499   256    1011.46   23.35     10.92     7.32 -> 10.66
             r2   32499   256    0.77      13.33     19.13     17.90 -> 18.78
    R128C_G  r1   130800  256    2280.31   28.73     8.88      6.84 -> 8.45
             r2   130800  256    0.67      20.60     12.38     12.20 -> 12.34
             r3   130544  512    10.42     42.84     11.93     13.02 -> 11.91
    R256C_G  r1   261872  256    4265.42   50.47     5.05      3.86 -> 5.04
             r2   261872  256    0.74      34.60     7.37      7.60 -> 7.36
             r3   261616  512    6.13      68.19     7.49      6.01 -> 7.45

n_deltas contati dal driver via SSE (req*.json): quasi sempre == n_gen; su
alcune righe e' 2-4 in meno (es. R256: 255/255/509, R256C: 252/252/505) per
perdita di eventi SSE lato driver. Il log server (n_gen) e' completo e
autoritativo; le righe restano valide.

### 4.2 Memoria (sampler, 1 Hz sul PID esatto del server)

    riga     ws peak (GB)  osFree min (GB)  vram0 peak (GB/16)  vram1 peak (GB/12)
    R08_G    38.2          18.73            15.56               10.72
    R16_G    56.5          0.41             15.52               10.72
    R32_G    57.2          0.35             15.46               10.73
    R64_G    57.2          0.33             15.33               10.76
    R128_G   57.3          0.29             15.05               10.79
    R256_G   57.2          0.26             14.98               10.89
    R32C_G   57.4          0.33             15.45               10.73
    R128C_G  57.9          0.29             15.01               10.79
    R256C_G  57.9          0.31             14.94               10.89

Working set di picco 57-58 GB sulle righe >= 16K (pagine mmap faultate);
osFree (fisica libera, escluse le pagine di cache) scende a 0.26-0.41 GB: la
macchina e' al limite di RAM. R08_G fa eccezione (38.2 GB, osFree min 18.7 GB).
VRAM: tutte le righe stanno (15.0-15.6 su 16 GB per CUDA0, 10.7-10.9 su 12 GB
per CUDA1); R08_G e' la piu' stretta su CUDA0.

## 5. Coldness e disco

- Evict (70 GB scratch, lettura sequenziale): 463-479 MB/s su tutte le righe
  (2 letture per riga: pre-canary e re-evict post-canary; tempi 146-151 s).
- Canary (1 GB per shard, dopo evict): 895.7-911.1 MB/s, tutte le righe sotto
  la gate di 1000 MB/s (se fosse stata cache calda si sarebbero letti > 2 GB/s).
  Il canary e' ~2x la velocita' sostenuta dell'evict: finestra piu' corta,
  read-ahead; la gate resta conservativa.
- I valori canary per shard sono in `metrics.json` (campo checks.canary_shards).
- Le colonne disco del sampler (diskMBs/diskIntGB) sono morte (perflib host
  non disponibile): la coldness e' attestata solo da evict + canary.


## 6. Finding

F1 - TTFT COLD cresce con il contesto (NL): 153.4 s (8K) -> 452.2 (16K) ->
651.7 (32K) -> 1012.9 (64K) -> 1724.8 (128K) -> 3192.1 s (256K). Due contributi:
calcolo del prefill e streaming degli esperti al primo accesso (MoE cache
vuota, `--no-warmup`; budget 14.5-20.5 GB < set di esperti 56.7 GB, quindi
miss strutturali durante il prefill).

F2 - Stesso ctx, corpus diversi: il prefill e' 32-55% piu' lento sul code
(TTFT +55% a 32K: 1011.5 vs 651.7 s; +32% a 128K: 2280.6 vs 1724.8 s; +34% a
256K: 4273.9 vs 3192.1 s; prompt tps r1: 32.13 vs 49.87, 57.36 vs 75.85,
61.39 vs 82.05) con lo stesso numero di token (32497 vs 32499, 130801 vs
130800, 261872 vs 261872). Il costo di calcolo e' lo stesso (a parita' di ctx
il decode e' equivalente tra i due corpora, sezione F3), quindi la differenza
e' nell'accesso agli esperti: il testo code attiva un set di esperti diverso,
con piu' fetch freddi dal disco. Ipv: i log non riportano la hit-rate della
MoE cache, quindi e' un'ipotesi da confermare con instrumentazione.

F3 - Decode COLD vs WARM (req1 vs req2): fattore 1.4-4.4, e il gap si riduce
al crescere del contesto:

    riga     dec COLD  dec WARM  fattore
    R08_G    5.04      21.97     4.36
    R16_G    8.57      19.76     2.31
    R32_G    9.56      17.90     1.87
    R64_G    8.97      15.08     1.68
    R128_G   8.00      12.02     1.50
    R256_G   5.63       8.23     1.46
    R32C_G   10.92     19.13     1.75
    R128C_G  8.88      12.38     1.39
    R256C_G  5.05       7.37     1.46

A parita' di ctx i due corpora sono equivalenti nel decode (a 256K code
5.05/7.37 vs NL 5.63/8.23; a 32K code e' leggermente piu' veloce). La tps
WARM scende con il contesto (NL: 21.97 -> 8.23 da 8K a 256K; code: 19.13 ->
7.37 da 32K a 256K): crescita dell'attenzione sul KV (buffer ~4 GB a 256K) +
ri-fetch di esperti.

F4 - req3 (512 token generati a 64K/128K/256K): tps ~= req2 (rapporti
0.91-1.02, curve piatte) -> nessuna degradazione per generazioni lunghe; il
+256 token di contesto non cambia il regime.

F5 - TTFT di req2/req3 (0.3-4.2 s) e' il costo di ripartenza dal checkpoint KV
del prompt (sezione 3.2), non un prefill: i valori `prompt_tps` di req2/req3
in metrics.json non sono velocita' di prefill.

F6 - Curve di decode: in req1 (COLD) la tps cresce durante la generazione
(es. R08: 3.94 -> 4.93; R32: 6.29 -> 8.98; R256: 3.74 -> 5.59): la MoE cache
si popola durante il primo decode e i miss diminuiscono. In req2/req3 le
curve sono piatte (stato stazionario).

F7 - RAM: working set di picco 57-58 GB (righe >= 16K) e osFree min 0.26-0.41
GB: la macchina e' al limite (63.8 GiB). VRAM sufficiente su tutte le righe
(15.0-15.6/16 GB e 10.7-10.9/12 GB); R08_G la piu' stretta.

## 7. Problemi di campagna e fix

1. R128C_G, tentativo 1 (2026-11-17): ABORT per fit check (task.n_tokens
   130832/130575 + n_gen > ctx). Causa root: `llama-tokenize` applica per
   default `string_process_escapes()` all'input di `-f` (common_params
   escape=true): le coppie di backslash letterali nei file code collassano in
   1 carattere, cosi' i conteggi usati per dimensionare i prefissi
   sotto-stimavano i token reali del server. NL: zero backslash, drift 0.
   Code: drift +2 (32K), +31 (130K), +220 (261K). Fix: i 4 prefissi code
   (>32K) ri-trimmati (taglio di coda, binary search) fino a conteggio RAW
   renderizzato <= ctx - n_gen - 16; oracle = `llama-tokenize -bf
   --no-escape` (identico al conteggio server, verificato 4/4 sui task reali).
   Margini finali: 16 token. Originali pre-trim in
   `D:\Temp\opencode\prefixes_bak_pretrim\`; evidenza del tentativo abortito
   (req con n_deltas 240/240/491, stop_reason=length, log con task 130832/
   130575) in `D:\Temp\opencode\R128C_G_attempt1_aborted\`. I file NL e il
   prefisso 32K non sono toccati (validi, gia' misurati).
2. Driver: campo `checks.fit` invertito (True quando il check falliva; la
   riga abort del tentativo 1 lo conferma: fit=True, status=aborted). Fix
   applicato il 2026-11-18 a `matrix_driver.ps1` (un rigo, non committato). Il
   campo `status` era corretto: le 9 righe ok sono valide.
3. n_deltas (contatore SSE del driver) occasionalmente 2-4 sotto n_gen
   (sezione 4.1): artefatto del driver, non della generazione; il log server
   e' autoritativo e completo.
4. Colonne disco del sampler (diskMBs/diskIntGB) morte: perflib non
   disponibile su questo host. La coldness e' attestata da evict + canary
   (sezione 5); non aggiungere dipendenze da Win32_Perf*/Get-Counter.

## 8. Limitazioni

- Hit-rate della MoE cache non loggata: il finding F2 resta ipotesi
  (strumentare i contatori miss/hit per confermare).
- Un passaggio per riga: determinism check (testo req1 == req2) passato su
  tutte le righe e curve stabili, ma nessuna stima di varianza.
- Varianti KV H/HO rinviate (kv-host-attn con MoE cache incompleta: assert in
  `src/llama-moe-cache.cpp:560` su R64_H).
- KV q8_0 su tutte le righe (f16 non sta a 256K in 16 GB di VRAM): i numeri
  di decode riflettono la quantizzazione KV.

## 9. Implicazioni per l'engine (Kvex)

Numeri da portare al design (Step 1+):
- Lettura sequenziale fredda sostenuta: ~470 MB/s.
- Set di esperti: 56.7 GB su host (mmap); MoE cache VRAM: 14.5-20.5 GB a
  seconda del ctx (budget < set => miss strutturali senza politica attiva).
- Regime COLD: prefill 256K = 53-71 min; decode 3.7-10.9 t/s. Regime WARM:
  decode 7.4-22.0 t/s.
- Il working set di esperti dipende dal contenuto (code > NL nel prefill,
  F2): una politica di prefetch/eviction basata solo sulle dimensioni non
  basta; serve essere adattivi al pattern di attivazione.
- RAM al limite (osFree min 0.26 GB): tutto deve restare su mmap + page
  cache; buffer residenti non possibili.
- KV su GPU lineare in ctx: ~4 GB totali a 256K (coppie 3264+816 MiB).

## 10. Riproducibilita

- Driver: `expert-stream/matrix/matrix_driver.ps1` (righe in `rows.tsv`,
  prompt in `prompts/` con conteggi e sha256 in `prompts/corpus-manifest.txt`),
  entry point `run_matrix.bat <wave>`. Righe gia' ok sono saltate (ri-exec con
  `-ForceRow <id>` per forzare).
- Sampler: `matrix_sample.ps1` (1 Hz sul PID esatto: ws, osFree, VRAM);
  evict: `expert-stream/bench/evict_cache.py` (scratch 70 GB riutilizzato).
- Risultati per riga: `results/<row>/{metrics.json, req*.json, req*.sse,
  req*.txt, server.err.log, sample.csv, evict.log}`; matrice in
  `results/summary.tsv` (storia inclusa).
- Ancoraggio: R08_G deve loggare task.n_tokens=301 e iniziare il testo con
  `golden/p1_golden.txt` (q8_0; il golden f16 e' conservato come
  `p1_golden_f16.bak.txt`).
- Git: branch `feature/expert-stream` @ 740a12758, nessun push; i file di
  expert-stream sono uncommitted in attesa di approvazione; `results/` e
  `research/data/` sono untracked per design.
