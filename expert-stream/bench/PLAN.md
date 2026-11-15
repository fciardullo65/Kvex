# Fase 2 - baseline: prompt, parametri, scenari

Lancer: `run_baseline.bat` (si lancia da soli, scrive TUTTO su file in
`results\<timestamp>\`). Qui la definizione esatta di cio' che misura.

## Prompt fissi (stessi file in ogni run)

- prompts/p1_tech.txt  (inglese, tecnico, ~330 token)
- prompts/p2_code.txt  (C++, ~380 token)
- prompts/p3_ita.txt   (italiano, ~330 token)

## Parametri di sampling fissi (determinismo)

- --temp 0 (greedy, argmax)
- --repeat-penalty 1.0 (nessuna penalita')
- -s 42
- nessun top-p/min-p (inutili con temp 0)

## Configurazione del modello (percorso attuale del fork, senza nuove modifiche)

- -ngl 99                  (tutto su GPU tracci gli esperti)
- -ncmoe 48                (tutti i 48 blocchi MoE su host, buffer CPU/mmap)
- --moe-cache-mib 20480    (budget MoE cache VRAM, verificato dai log)
- -lzm on                  (PLE 28.8 GB lazy, mmap host, prefetch best-effort)
- -c 8192                  (ctx)
- -b 512 -ub 512           (batch / ubatch)
- 2 GPU (4060 Ti + 3060), split layer di default

Nota: llama-bench NON abilita la MoE cache (to_llama_cparams non imposta
moe_cache_size), quindi i benchmark con cache usano llama-cli; llama-bench
resta utile solo per il confronto senza cache.

## Scenari (ordine di esecuzione, uno per file di log)

1. COLD:   prima si evicta la page cache legendo per intero un file scratch di
           70 GB (creato una volta, riutilizzato, su D:); poi 3 run con i 3
           prompt (-n 256). Primo prefill completo = peggior caso da disco
           (59.5 GB di esperti + tabella PLE).
2. WARM:   stessi 3 run subito dopo (page cache riscaldata).
3. REGIME: singolo run di 2048 token (MoE cache + page cache a regime dentro
           lo stesso processo; ogni processo parte con MoE cache VRAM vuota,
           quindi il regime va misurato in un run lungo).
4. REFERENCE (golden): 3 run deterministici (-n 128, temp 0), testo generato
           su reference\<prompt>.txt, log su logs\reference_<prompt>.log; poi
           llama-perplexity sui 3 prompt concatenati (-c 2048).

## Cosa si estrae per ogni run (in summary.txt)

- load time, prompt eval time (tok/s), eval time (tok/s)
- righe "llama_moe_cache: ... hits/misses/hit rate/uploaded" (stampate alla
  chiusura del processo)
- RAM (pid, wsGB, osFreeGB) a 1 Hz in ram\*.csv
- VRAM: nvidia-smi all'inizio (vram_start.txt) e alla fine (vram_end.txt)

## Preflight e fail-fast

- Il batch logga la VRAM e i processi GPU all'avvio; se trova altri processi
  llama avvisa (es. il server di inference dell'agent).
- Dopo il primo run (COLD p1_tech) verifica che sia stato raggiunto il
  "prompt eval time": se manca (es. VRAM insufficiente) abortisce subito con
  un messaggio chiaro invece di sprecare ~1 ora.

## Golden reference e verifica futura

- Prodotto sulla build della baseline, PRIMA di qualsiasi modifica all'engine.
- Non esiste -oj in questo fork: il reference e' il testo generato (temp 0,
  quindi deterministico) + le diagnostica (tempi, righe moe_cache, RAM/VRAM).
- Verifica futura: stesso testo = correttezza; piccole differenze numeriche =
  rumore FP/backend; differenze strutturali = errore di
  caricamento/associazione degli esperti.
