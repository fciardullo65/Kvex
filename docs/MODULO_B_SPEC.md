# SPECIFICHE POCTEST: MODULO B - Hierarchical KV Streaming (Standalone)

## 1. Obiettivo
Creare un micro-benchmark CUDA/C++ isolato (`test-stream-attn.cu`) che dimostri la fattibilità numerica e prestazionale dello streaming asincrono della KV-cache da Host RAM (Pinned Memory) a GPU VRAM durante l'Attention, senza toccare llama.cpp o GGML core.

**Output Atteso:** Un binario eseguibile che stampa:
1.  Errore massimo vs Flash Attention standard (deve essere < 1e-2 per F16).
2.  Throughput effettivo (GB/s) sulla banda PCIe.
3.  Latenza totale per token decode a contesti crescenti (32K, 64K, 128K).

## 2. Hardware Target & Vincoli
-   **GPU Primario:** RTX 4060 Ti (16 GB VRAM, PCIe 4.0 x8).
-   **Host RAM:** DDR4/DDR5 (≥ 64 GB), allocata come **Pinned Memory** (`cudaMallocHost`).
-   **Backend:** CUDA Toolkit ≥ 12.x.
-   **Vincolo Critico:** Nessun kernel deve bloccare lo stream di compute aspettando dati non pronti. Tutto deve essere orchestrato via Stream Multipli ed Eventi.

## 3. Architettura Dati

### 3.1 Input Tensori
-   **Query (Q):** Residente in GPU VRAM. Forma `[head_dim, n_q, n_head]`. Tipo `half` (F16).
-   **Key (K):** Residente in Host Pinned Memory. Forma `[head_dim, n_kv_total, n_head_kv]`. Tipo `half` (F16).
-   **Value (V):** Residente in Host Pinned Memory. Stessa forma di K. Tipo `half` (F16).
-   **Mask:** Causal Mask generata on-the-fly o pre-calcolata su GPU.

### 3.2 Blocchi di Streaming (Tile)
La KV-cache non viene caricata tutta insieme. Viene divisa in blocchi contigui lungo l'asse `n_kv`.
-   **Block Size (`B_SIZE`):** Default **1024 token**. Configurabile tra 256 e 4096.
-   **Numero di Blocchi (`N_BLOCKS`):** `ceil(n_kv_total / B_SIZE)`.
-   **Ultimo Blocco:** Può essere parziale (`tail`). Il kernel deve gestire `min(B_SIZE, remaining_tokens)`.

## 4. Orchestrazione Asincrona (Il Cuore del PoC)

Lo scheduler host gestisce due stream CUDA separati:
1.  **Compute Stream (`S_COMP`):** Dove gira il kernel di Attention.
2.  **Transfer Stream (`S_TRANS`):** Dedicato esclusivamente alle copie H2D (`cudaMemcpyAsync`).

### Buffer di Staging (Double Buffering)
Per nascondere la latenza PCIe, usiamo un pool di buffer staging in VRAM:
-   `buf_k[2]`, `buf_v[2]`: Due coppie di buffer in VRAM, ciascuno di dimensione `B_SIZE * head_dim * sizeof(half)`.
-   Indice alternato: `idx = block_id % 2`.

### Flusso di Esecuzione per Step di Decode
```text
for b in 0 .. N_BLOCKS - 1:
    // 1. Prefetch Next Block (se esiste)
    if b + 1 < N_BLOCKS:
        next_idx = (b + 1) % 2
        // Attendere che il buffer 'next_idx' sia libero dal calcolo precedente (b-1)
        cudaStreamWaitEvent(S_TRANS, event_comp[next_idx], 0)
        
        // Avviare copia asincrona H2D per il blocco successivo
        cudaMemcpyAsync(buf_k[next_idx], host_k_ptr + offset_next, size, S_TRANS)
        cudaMemcpyAsync(buf_v[next_idx], host_v_ptr + offset_next, size, S_TRANS)
        
        // Registrare evento di completamento trasferimento
        cudaEventRecord(event_trans[next_idx], S_TRANS)

    // 2. Compute Current Block
    curr_idx = b % 2
    
    // Attendere che il blocco corrente sia stato trasferito
    cudaStreamWaitEvent(S_COMP, event_trans[curr_idx], 0)
    
    // Lanciare Kernel FA_Block su buf_k[curr_idx], buf_v[curr_idx]
    launch_fa_block_kernel(Q, buf_k[curr_idx], buf_v[curr_idx], mask, workspace_acc, m_state, l_state, ...)
    
    // Aggiornare stati online softmax (m, l, acc) nel workspace device
    // Nota: L'accumulo avviene in-place sul registro/shared mem del kernel
    
    // Registrare evento di completamento computazione
    cudaEventRecord(event_comp[curr_idx], S_COMP)
```

## 5. Specifiche del Kernel `FA_Block`

Il kernel implementa una variante di Flash Attention limitata a un singolo blocco di K/V alla volta, utilizzando l'**Online Softmax** per accumulare risultati parziali.

### Firma Logica
```cpp
__global__ void fa_block_kernel(
    const half* __restrict__ Q,       // [head_dim, n_q, n_head]
    const half* __restrict__ K_blk,   // [head_dim, B_SIZE_actual, n_head_kv] (in VRAM staging)
    const half* __restrict__ V_blk,   // [head_dim, B_SIZE_actual, n_head_kv] (in VRAM staging)
    float* __restrict__ Acc,          // Accumulatore output [n_q, n_head, head_dim_v]
    float* __restrict__ M_State,      // Max running stats [n_q, n_head]
    float* __restrict__ L_State,      // Sum exp running stats [n_q, n_head]
    int n_q,                          // Numero query tokens (solitamente 1 per decode)
    int n_head,                       // Numero teste Q
    int n_head_kv,                    // Numero teste KV (GQA supportato)
    int head_dim,                     // Dimensione embedding
    int B_SIZE_actual                 // Token reali in questo blocco (<= B_SIZE)
);
```

### Algoritmo Online Softmax (Inside Kernel)
Per ogni riga di Query `q_i` e testa `h`:
1.  Caricare `Q_tile` in Shared Memory/Register.
2.  Iterare sui chunk di `K_blk` / `V_blk` (tiling interno se necessario, ma per PoC assumiamo blocco intero in SMEM se fit, altrimenti tiling standard FA).
3.  Calcolare `S_ij = Q_i dot K_j`.
4.  Aggiornare `M_new = max(M_old, row_max(S_ij))`.
5.  Calcolare `P_ij = exp(S_ij - M_new)`.
6.  Aggiornare `L_new = L_old * exp(M_old - M_new) + row_sum(P_ij)`.
7.  Aggiornare `Acc_new = Acc_old * (L_old * exp(M_old - M_new) / L_new) + (P_ij dot V_j) / L_new`.
    *(Nota: La normalizzazione finale può essere fatta post-loop per efficienza)*.
8.  Scrivere `M_new`, `L_new` negli stati globali.

### Supporto GQA
Se `n_head > n_head_kv`, il kernel mappa le teste Q multiple sulle stesse teste KV (`kv_head_idx = q_head_idx / group_size`).

## 6. Criteri di Acceptance (Gatekeeper)

Il PoC passa SOLO SE:
1.  **Correttezza Numerica:**
    -   Confronto con `ggml_flash_attn_ext` (standard) su dati casuali F16.
    -   Max Absolute Error < `1e-2` (tolleranza FP16).
    -   Test su `n_kv` non multiplo di `B_SIZE` (es. 1023, 1025, 4097).
2.  **Performance Bandwidth:**
    -   Misurare tempo totale `T_total` per processare `N_TOKENS` di contesto.
    -   Calcolare BW_effettivo = `(N_TOKENS * bytes_per_token) / T_total`.
    -   Deve avvicinarsi al picco PCIe teorico (~12-13 GB/s per x8 Gen4) almeno all'80% quando il compute non è bottleneck.
3.  **No Deadlock/Race:**
    -   Eseguire 1000 iterazioni consecutive senza crash o hang.
    -   Verificare con `compute-sanitizer` che non ci siano accessi illegali.

## 7. Struttura File PoC

```text
tests/poc-stream-attn/
├── main.cu              # Entry point, setup memoria, loop benchmark
├── stream_scheduler.h   # Wrapper classi Stream/Event/Buffer
├── stream_scheduler.cu  # Implementazione orchestrazione async
├── fa_block_kernel.cu   # Kernel CUDA ottimizzato
├── reference_impl.h     # Call a ggml_flash_attn_ext per confronto
└── CMakeLists.txt       # Build standalone, link a libcuda/libcudart
```

## 8. Comandi di Build & Run

```bash
# Build
mkdir build-poc && cd build-poc
cmake ../tests/poc-stream-attn -DCMAKE_BUILD_TYPE=Release
make -j

# Run Benchmark (esempio parametri)
./poc-stream-attn --ctx-len 128000 --block-size 1024 --dtype f16 --iterations 10
```

---

**Istruzioni per Qwen:**
1.  Salva questo testo in `docs/MODULO_B_SPEC.md`.
2.  Crea la struttura cartelle `tests/poc-stream-attn/`.
3.  Inizia scrivendo `main.cu` e `stream_scheduler.*` per validare l'infrastruttura di allocazione pinned memory e copy asincrone.
4.  Solo dopo aver verificato che le copie H2D funzionano correttamente e misuri la banda, scrivi il kernel `fa_block_kernel.cu`.
5.  Non integrare nulla in llama.cpp finché questo PoC non supera i criteri di Section 6.

---

## 9. TEST CRITICO: Compatibilità con Speculative Decoding (SD)

Il nostro setup attuale usa spesso `--spec-type draft-mtp`. Dobbiamo verificare se il Modulo B (KV Host Streaming) rompe o degrada le performance dello SD.

### Ipotesi di Lavoro
Lo SD funziona verificando N token candidati in un unico batch di prefill sul modello Target.
- Con KV in VRAM: La lettura K/V è velocissima (~TB/s banda interna GPU). Il batch verify è molto più veloce di N step seriali.
- Con KV in Host RAM (Modulo B): La lettura K/V avviene via PCIe (~13-15 GB/s su x8). Per ogni token candidato, dobbiamo streamare l'INTERO contesto storico? O possiamo riusare i blocchi caricati?

Se il kernel `flash_attn_host` ricarica gli stessi blocchi KV per ogni token del batch di verifica, il costo PCIe diventa N_candidati * Context_Length * Bytes. Questo potrebbe rendere la verifica SD PIÙ LENTA del decode seriale semplice per contesti > 32K.

### Requisiti del Test PoC
Nel benchmark `main.cu`, aggiungi uno scenario specifico "SD Simulation":

1.  **Configurazione:**
    -   Context History: Variabile (32K, 64K, 128K).
    -   Batch Verify Size (`n_candidates`): 5, 10, 20 token (simulando tipici valori SD).
    -   Query Shape: `[head_dim, n_candidates, n_head]` invece di `[head_dim, 1, n_head]`.

2.  **Metriche da Misurare:**
    -   Tempo totale per processare il batch di verifica SD.
    -   Tempo equivalente per processare gli stessi token singolarmente (Serial Decode Reference).
    -   Throughput effettivo (tok/s) per entrambi i metodi.
    -   Banda PCIe utilizzata durante la fase SD vs Serial.

3.  **Criterio di Successo/Fallimento:**
    -   **SUCCESSO:** Il tempo di verifica SD è significativamente inferiore al tempo di decode seriale per gli stessi token (gain > 1.5x).
    -   **ATTENZIONE:** I tempi sono simili. Lo SD perde senso con Modulo B attivo sopra una certa soglia di contesto.
    -   **FALLIMENTO:** Il tempo di verifica SD è SUPERIORE al decode seriale. In questo caso, documentare chiaramente che Kvex v1 deve disabilitare automaticamente lo SD quando `kv_host_mode == true` e `context_len > THRESHOLD`.

4.  **Ottimizzazione Opzionale (da valutare solo se FALLIMENTO):**
    -   Implementare nel kernel una logica di "Shared Prefix Loading": caricare i blocchi KV storici UNA SOLA VOLTA per tutto il batch di query, invece di ricaricarli per ogni riga Q. Questo ridurrebbe il traffico PCIe di un fattore `n_candidates`. Ma aumenta la complessità del kernel. Valutare se ne vale la pena per la v1 o se basta disabilitare SD.

Procedi con l'implementazione di questo test nello scheduler e nel kernel FA_Block (supporto multi-query batch). Non integrare nulla in llama.cpp finché questi numeri non sono chiari.

---

## Note di implementazione (aggiunte in fase di lavoro)

-   **Riferimento numerico:** la Section 6.1 cita `ggml_flash_attn_ext`, ma la Section 7/8 richiede una build
    standalone che linka solo libcuda/libcudart. Scelta: `reference_impl.h` implementa una reference
    naive in FP32 (attenzione completa, no streaming, stessa data F16 upcast) - matematicamente
    piu' esatta della FA F16 e senza dipendenze da ggml. `ggml_flash_attn_ext` resta disponibile
    come API pubblica (ggml.h) per un eventuale confronto successivo.
-   **Build reale (Windows/MSVC):** la Section 8 usa la sintassi Unix. Su questa macchina:
    `cmake -S tests/poc-stream-attn -B build-poc -G "Visual Studio 17 2022" -A x64`
    `cmake --build build-poc --config Release`
    (stesso toolchain della build principale build-kvhost; CUDA 13.4 in D:\CUDA).
-   **Architetture CUDA:** 86 (RTX 3060, presente in macchina) e 89 (RTX 4060 Ti, target primario).
-   **GPU condivisa:** la GPU e' condivisa con il server di inference dell'agente (mai fermato);
    l'impronta VRAM del PoC e' ~10-50 MB, ben dentro la VRAM residua.
-   **Semantica della verifica SD (Section 9):** il test simula la verifica draft-mtp reale,
    dove i N candidati formano una catena causale: la query del candidato i attende l'intero
    contesto storico (n_kv posizioni) + i candidati 0..i (incluso il proprio). I blocchi
    storici sono quindi letti da VRAM/L2 per ogni riga Q, ma streamati da host UNA sola volta
    (double buffering): il traffico PCIe non scala con n_candidates, scala con il context.
    Il "Serial Decode Reference" invece streama l'intero contesto per ogni singolo token.
-   **Pump priming:** il flusso della Section 4 presuppone che il blocco 0 sia gia' prefetched;
    l'implementazione fa un `prefetch(0)` esplicito prima del loop (manca nel pseudocodice).
