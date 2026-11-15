# Come lanciare la baseline (Fase 2)

Questo README spiega come lanciare `run_baseline.bat` e cosa aspettarsi.
Il batch e' autosufficiente: scrive tutti i risultati su file.

## Requisiti prima di lanciare

1. **VRAM libera: ~26-28 GB in totale sulle due GPU.**
   Questa e' la cosa importante. Il modello in configurazione baseline usa:
   ~5.4 GB di pesi densi + 20 GB di MoE cache + KV/compute (~3 GB) = ~28 GB.
   Se c'e' un altro `llama-server`/`llama-cli` in esecuzione sulle GPU
   (es. il server di inference su cui gira l'agent, checkout
   `D:\llama.cpp\llama.cpp\`), non ci sara' VRAM sufficiente e il caricamento
   fallira'. Il batch lo rileva e avvisa, poi abortisce presto se il primo
   run non parte.
   - Per liberare la VRAM: fermare quel server (o ridurre la sua VRAM).
   - In alternativa: abbassare `MOE_MIB` in cima al batch (es. 8192) per
     ridurre il budget MoE cache, anche cosi' serve piu' VRAM di quella
     disponibile con il server attivo.

2. **Python 3** raggiungibile con `py -3` (per lo script di evict della
   cache). Già presente su questa macchina.

3. **La build della baseline** in `build-baseline\bin\Release` (già fatta:
   `llama-cli.exe`, `llama-perplexity.exe`). Il batch controlla che esista.

## Come lanciare

- Doppio clic su `run_baseline.bat`, oppure
- da una console: `D:\AI\llama.cpp\expert-stream\bench\run_baseline.bat`

La finestra resta aperta per tutta la durata e alla fine fa `pause`.

## Cosa fa (in ordine)

1. **Preflight**: logga VRAM (`nvidia-smi`) e i processi GPU; avvisa se trova
   altri processi llama.
2. **COLD**: crea una volta un file scratch da 70 GB su D: e lo legge per
   intero per svuotare la page cache (stato freddo vero), poi 3 run con i 3
   prompt (`-n 256`).
3. **WARM**: stessi 3 run subito dopo (page cache calda).
4. **REGIME**: un solo run lungo di 2048 token (MoE cache + page cache a
   regime nello stesso processo).
5. **REFERENCE**: 3 run deterministici (`-n 128`, temp 0) con testo salvato su
   file, poi `llama-perplexity` sui 3 prompt.

Se il primo run (COLD p1_tech) non raggiunge il "prompt eval time" (es. VRAM
insufficiente), il batch **abortisce subito** con un messaggio chiaro invece
di sprecare un'ora.

## Dove finiscono i risultati

In `expert-stream\bench\results\<timestamp>\`:

| File | Contenuto |
|---|---|
| `summary.txt` | numeri chiave di ogni run (tempi, hit rate MoE cache) |
| `vram_start.txt` / `vram_end.txt` | stato GPU `nvidia-smi` prima/dopo |
| `vram_procs.txt` | processi GPU all'avvio (per vedere gli altri llama) |
| `logs\*.log` | output completo di ogni passo |
| `reference\*.txt` | golden reference (testo deterministico) + `ppl.txt` |
| `ram\*.csv` | campionamenti RAM a 1 Hz (pid, wsGB, osFreeGB) |
| `DONE.txt` | timestamp di fine (o "FAILED (model load)" se abortito) |

## Durata prevista

~60-90 minuti (11 caricamenti del modello da disco; il file scratch da 70 GB
viene creato solo al primo lancio, ~5 min, poi riutilizzato).

## Cosa inviare indietro

L'intera cartella `results\<timestamp>\` (e' piccola: solo log e csv, i file
grandi sono lo scratch che resta in `bench\scratch\`).

## Interruttore per ritocchi (in cima al batch)

- `MOE_MIB` (20480): budget MoE cache VRAM. Abbassarlo se la VRAM non basta.
- `CTX` (8192): context size.
- `N_PRED` (256): token di decodifica nei run cold/warm.
- `N_REGIME` (2048): token del run di regime.
- `N_REF` (128): token del golden reference.

Se la macchina o i percorsi cambiano, aggiornare `ROOT`, `MDL`, `BIN` in cima.
