# E2 - Richiesta 2: struttura di M2b e famiglia di hardening parziale

Solo ricerca. Dati: `e2_partial.json` (famiglia k su L4 C), `m2b_*.json`
(M2b complete). Codice: `cpsat2.group_subproblem` (parametri lam,
hard_rows), `dual2.run_m2b_partial`, driver `m2b_partial.py`.

## 1. Perche' i vincoli VRAM di gruppo esatti tagliano il gap di dualita'

Il gap di M2a (dualizzazione completa) e' la perdita di packing per riga:
dualizzando ogni (gruppo, riga) con un prezzo lam e la RAM con mu, ogni
esperto ottimizza il proprio cammino indipendentemente dagli altri; il duale
non "vede" che i 10+esperti di un gruppo devono stare insieme nei K_g slot
alla riga r. Il duale paga i prezzi ma non risolve il problema di packing
dentro il gruppo (un knapsack), quindi la somma dei minimi individuali
supera z* di quanto vale il packing perso.

M2b tiene il vincolo VRAM di gruppo COME VINCOLO DURO nel sottoproblema del
gruppo (CP-SAT): il packing dentro ogni gruppo e' ESATTO (ogni riga del
gruppo e' un knapsack risolto a soluzione, non approssimato da prezzi).
Rimane dualizzata solo la RAM globale (una famiglia di vincoli, prezzi
interi per riga). Il gap residuo viene solo da:
- granularita' intera dei prezzi (1 byte) -> banda di oscillazione ~2%;
- convergenza subgradiente (Polyak con damping, step_cap).

Il fatto che le dimensioni degli esperti siano quasi uguali per layer
(3 classi di dimensione, 2.33/3.15/3.48 MB) rende il knapsack di gruppo
quasi cardinalitario: la rilassazione LP del gruppo e' quasi tight, quindi
tenere il vincolo duro non "costa" al duale nulla in termini di struttura e
il sottoproblema e' ben condizionato.

Risultato: M2a L4 C lascia 17.3% (duale completo) mentre M2b L4 C da gap
certificato 0.56% con primal best_feas ricostruito e verificato
indipendentemente da M1. A L16 B M2b batte il primal riparato M2a
(1465674240000 < 1467087872000).

## 2. Famiglia di hardening parziale (interpolazione duale valida M2a -> M2b)

Definizione: k = numero di righe tenute dure nel sottoproblema di gruppo
(top-k per violazione alla riga, ai prezzi M2a). Le altre righe sono
prezzate con lam (prezzo VRAM per riga). k = 0 -> tutte prezzate
(equivalente M2a); k = N -> tutte dure (M2b).

Validita': per OGNI policy fattibile tutti gli slack di capacita' sono <= 0,
quindi togliere i termini delle righe dure dall'obiettivo (che li
prezzano) non aumenta il valore duale oltre z*. Formalmente, il Lagrangiano
parziale L_p(λ, μ) = L_M2a + (termini delle righe dure) e
L_p <= L_M2a punto per punto sulle policy fattibili, quindi
g_partial(λ,μ) >= g_M2a(λ,μ) punto per punto: ogni membro della famiglia e'
un limite inferiore valido, e la famiglia interpola M2a (k=0) e M2b (k=N).

Cosa si preserva: le dimensioni reali degli esperti (byte esatti) e la
struttura dei gruppi cache di produzione (R64_G, slot condivisi) restano
vincoli esatti per le righe dure; non c'e' astrazione.

### Evidenza (famiglia k su L4 C, z_ub = 820417715200 dal primal M2a
verificato)

| k | gap certificato | costo primal verificato | note |
|---|---|---|---|
| 0 | (in corso) | (in corso) | ~M2a |
| 16 | (in corso) | (in corso) | |
| 32 | (in corso) | (in corso) | |
| 64 | (in corso) | (in corso) | ~M2b, atteso ~0.56% |

STATO: run completata (720-1153s per k) ma i numeri NON sono validi: bug nel
driver (dual2.run_m2b_partial) - l'aggiornamento di mu (prezzo RAM globale)
era dentro il ciclo "for r in priced", quindi per k=64 mu non veniva mai
aggiornato (duale fermo a 5.151e11 = valore it-0) e per k=16/32 parzialmente.
Bug corretto in dual2.py (mu aggiornato su tutte le righe, lam solo sulle
righe prezzate). La famiglia va ri-run con il codice corretto; nessun
conclusione da trarre da e2_partial.json attuale.

## 3. Altre decomposizioni/relaxation giustificate senza perdere la certificazione

- Lato RAM (PL concavo): la RAM globale e' UNA famiglia di vincoli
  condivisa; il duale e' concavo (massimo di Lagrangiani) e il metodo
  subgradiente con Polyak converge linearmente in 1/rho. Si possono
  giustificare metodi bundle/level-set per ridurre le iterazioni (meno
  rumore, passo migliore), ma la certificazione resta la stessa.
- Partizionamento per quota di layer: questo e' una RESTRICTION (vincola di
  piu'), non una relaxation: produce solo una euristica primal, NON un
  limite duale valido. Non va usata per certificare.
- Non si introduce alcuna nuova struttura: si riutilizza l'infrastruttura
  CP-SAT gia' presente (group_subproblem) e il duale subgradiente gia'
  validato (dual2).

## Giudizio

M2b taglia il gap tenendo esatto il packing di gruppo (dove M2a perde) e
dualizzando solo la RAM (dove il duale e' concavo e ben comportato). La
famiglia di hardening parziale e' una famiglia di limiti inferiori validi che
interpola M2a e M2b e permette di scegliere il livello di hardening in base
al budget di risoluzione dei sottoproblemi, senza mai perdere la
certificazione.
