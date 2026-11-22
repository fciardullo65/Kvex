# E2 - Richiesta 1: scalabilita' della decomposizione (M2a/M2b) a 16/24/48 layer

Solo ricerca. Dati: `e2_scal.json` (M2a), `m2b_B_L16_probe.json`, `m2b_A_L16.json`
(M2b). Nessuna modifica al codice di produzione.

## Setup

- Istanze: 16/24/48 layer, dimensioni reali degli esperti, gruppi cache di
  produzione (R64_G), finestra comune di 64 righe (start 8252, layer 39),
  rho = 317. Esperti "state" (con accessi multipli): 1131/1644/2971.
- Metodo: M2a (dualizzazione completa, prezzi temporali, subgradiente Polyak,
  600 iterazioni, damping 0.3, step_cap 1.0). Primal ricostruito dai
  sottoproblemi, riparato con evizioni greedy marginali, verificato in modo
  indipendente da sim2. M1 (soluzione congiunta) NON usata: a questa scala
  non e' fattibile (già L4 C non ha una prova OPTIMAL in 600s).
- Gap certificato = (z_primal_verificato - g*) / z_primal_verificato, con
  g* = miglior valore duale (limite inferiore valido).

## Risultati (600 iterazioni)

| cella | g* (limite inf.) | z primal verificato | gap | evizioni | costo raw -> post-riparazione |
|---|---|---|---|---|---|
| L16 A | 1460402534400 | 1460402534400 | 0.0000 | 0 | = (nessuna riparazione) |
| L16 B | 1465293420505 | 1467087872000 | 0.0012 | 334 | 1.4664e12 + 6.62e8 |
| L16 C | 1527535173288 | 2355880217600 | 0.3516 | 263 | 2.3312e12 + 2.46e10 |
| L24 A | 2028605952000 | 2028605952000 | 0.0000 | 0 | = |
| L24 B | 2043170202268 | 2043240140800 | 0.00003 | 126 | 2.0430e12 + 1.98e8 |
| L24 C | 2028605952000 | 4285055616000 | 0.5266 | 10150 | 2.0286e12 + 2.256e12 |
| L48 A | 3555421132800 | 3555421132800 | 0.0000 | 0 | = |
| L48 B | 3583857464550 | 3583976140800 | 0.00003 | 115 | 3.5838e12 + 1.64e8 |
| L48 C | 3555421132800 | 6766200473600 | 0.4745 | 16371 | 3.5554e12 + 3.211e12 |

### Risorse

| scala | RSS di picco | duale (s/iter) | riparazione |
|---|---|---|---|
| L16 | ~1.3 GB | 0.14 | 0-1 s |
| L24 | ~1.9 GB | 0.20 | 0-109 s |
| L48 | ~3.9 GB | 0.40 | 0-438 s |

La memoria scala linearmente (~80 MB/layer); il tempo duale scala linearmente
con i layer.

## Analisi per regime

### Regime A (banche di produzione + host caldo, tutto entra in RAM)

Triviale a ogni scala: il prezzo zero e' ottimale (best_it = 0), la policy
"tutto in VRAM" e' fattibile, gap = 0, convergenza in 21 iterazioni (3-8 s).
Nessuna sorpresa: la capacità è sufficiente per la finestra osservata.

### Regime B (copertura di produzione scalata alla finestra)

Gap certificato <= 0.12% a tutte le scale, senza M1. Il primal e'
ricostruito in modo indipendente dalla decomposizione e verificato da sim2:
- M2a + riparazione: 0.12% (L16), 0.003% (L24, L48);
- M2b (VRAM di gruppo duro, RAM dualizzata) a L16: best_feas all'iterazione 0
  = 1465674240000 (verificato da sim2), STRETTAMENTE MIGLIORE del primal
  riparato M2a (1467087872000); gap 0.10% vs z_ub, 21 iterazioni, ~7 s/iter.

Questo risponde alla domanda critica: per il regime B la decomposizione,
da sola, ricostruisce primal fattibili di qualita' (gap <= 0.12%) senza
affidarsi ai primal congiunti M1.

### Regime C (tutto in VRAM quasi, RAM minima)

Il duale M2a si indebolisce con la scala:
- L16 C: g* = 1.5275e12 (best_it = 594), gap certificato 35.2%;
- L24 C e L48 C: il duale NON supera mai il valore a prezzo zero (best_it = 0,
  g* = z_A esattamente); il primal all'iterazione 0 e' la policy "tutto in
  VRAM" (costo z_A ma inammissibile); la riparazione deve evictare 10150 /
  16371 esperti e il costo sale del 111% / 90% (2.256e12 / 3.211e12 aggiuntivi).

Interpretazione: nel regime C il collo di bottiglia e' la VRAM di gruppo, e
dualizzarla per riga (M2a) lascia al duale poca struttura da sfruttare; il
limite inferiore si appiattisce. Il metodo adatto al regime C e' M2b
(con la VRAM di gruppo tenuta come vincolo duro nel sottoproblema):
a L8 C M2b da gap certificato 0.56% con best_feas ricostruito e verificato
indipendentemente da M1 (vedi E2 finale). L16 C: sonda in corso.

La violazione pre-riparazione e' coerente con questo: nel regime C la
violazione VRAM di picco e' 1.07-3.6 GB (contro K_g ~ 0.2-1.1 GB), e la
riparazione greedy a marginali esatti e' costosa proprio perche' deve
invertire la scelta "tutto in VRAM".

## Giudizio

- Regime A: scalabile, gap 0 a ogni scala (triviale).
- Regime B: SCALABILITA' DIMOSTRATA per i primal: gap certificato <= 0.12%
  a 16/24/48 layer con primal ricostruiti indipendentemente (M2a+riparazione
  e M2b it-0, entrambi verificati da sim2, senza M1).
- Regime C: M2a da sola NON scala (gap 35-53% certificato, duale stagnante,
  riparazione costosa). M2b e' la via: gia' a 0.56% a L8; L16 in verifica.
- Non si claima scalabilita' dal solo limite duale: per A e B il claim si
  basa sui primal fattibili verificati indipendentemente.

## Note

- z_U (costo "evict subito dopo ogni accesso"): L16 = 5576741068800,
  L24 = 7952527718400; usati come z_ub per Polyak nelle run M2b.
- La run M2a L4 C di controllo (600 iter) conferma i valori E2 originali
  (z = 820417715200, 63 evizioni, g* = 6.787e11): il driver scalabile e'
  coerente con l'implementazione E2.
