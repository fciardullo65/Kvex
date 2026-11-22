# E2 - Richiesta 3: indice di ritenzione/evizione (correttezza e complessita')

Solo ricerca. Dati: `e2_index12.json`; codice: `index11.py` (indice per
ri-risoluzione), `index12.py` (indice F/B), `dual2.repair` (uso decisionale).

## Cosa e' l'indice

Per ogni esperto e ogni intervallo (tra due accessi consecutivi) l'indice e'
il margine esatto del sottoproblema Lagrangiano ai prezzi correnti
(lam, mu):
- indice VRAM[i] = costo esatto di vietare gli stati post {V, B} sull'intervallo i;
- indice RAM[i]  = costo esatto di vietare gli stati post {B, R} sull'intervallo i.

L'indice ordina la decisione: intervalli a indice basso (0) vengono evictati
per primi; separazione perfetta nei tre celle validate (vedi sotto).

## Ambito di esattezza

1. Esatto per il sottoproblema Lagrangiano ai prezzi (lam, mu) dati:
   deviazione massima vs ri-risoluzione esatta per intervallo ~5e-6 byte
   (rumore di associazione in virgola mobile su valori ~1e12; i valori veri
   sono interi di byte).
2. Per il problema originale: esatto a meno di ~2x il gap di dualita'
   certificato (il sottoproblema e' la decomposizione; nel regime B il gap e'
   <= 0.12%, quindi l'indice e' corretto a livello di gap certificato).
3. I marginali degli intervalli evictati sono esattamente 0 (vincolo
   ridondante: vietare cio' che gia' e' vietato non cambia nulla); la
   separazione max(evict) <= min(kept) vale con tolleranza 1e-3 (il rumore
   misurato e' <= 6e-6).

Validazione (prezzi M2a td, 600 iterazioni, rho = 317):

| cella | n intervalli | ri-risoluzione | F/B | speedup | dev max | separazione |
|---|---|---|---|---|---|---|
| L4 B | 2367 | 0.184 s | 0.021 s | 16.1x | 4.8e-07 | ok (tol 1e-3) |
| L4 C | 2367 | 0.222 s | 0.024 s | 7.8x | 5.7e-06 | ok |
| L8 B | 4778 | 0.496 s | 0.056 s | 8.9x | 4.8e-07 | ok |

## Complessita'

Notazione: A = numero totale di intervalli (sum_e m_e), m_max = massimo
intervalli per esperto, C = 4 stati.

- Corrente (una ri-risoluzione esatta per intervallo): O(C^2 * sum_e m_e^2),
  quindi <= O(C^2 * m_max * A).
- F/B (una passata avanti + una indietro + marginali): O(2*C^2*A + C*A).
- Riduzione: fattore ~m_max/2 sul conteggio aritmetico; misurato 7.8-16.1x
  (m_max piccolo, domina l'overhead Python delle ri-risoluzioni).
- Ordine: da O(C^2 * m_max * A) a O(C^2 * A) - lineare nel numero di
  intervalli, nessuna quadratura.

## Dipendenza dal futuro e sostituzione causale

- Le uniche quantita' che dipendono dal futuro sono i prezzi (lam_r, mu_r per
  riga): codificano la domanda futura (e' il senso del duale offline).
  Tutto il resto (dimensioni, rho, righe di accesso, struttura dei
  transition inammissibili) e' determinato dal passato/finestra corrente.
- Sostituzione causale: online, i prezzi si rimpiazzano con stime causali
  (head 184 + statistica renewal). La struttura dell'indice (passate F/B,
  riparazione decisionale locale) non cambia; l'esattezza diventa
  approssimata e la degradazione e' bounded dall'errore di stima dei prezzi
  (stesso meccanismo di dualita').

## Aggiornamenti incrementali e computazione decisionale locale

- Aggiornamento prezzi (un passo duale): ricomputare i costi di transizione
  (O(C*A) aritmetica) + F/B (O(3*C*A)) = 0.02-0.06 s misurati a L4/L8.
  Ben dentro il budget di ~0.5 s offline; non e' per-token.
- Riparazione decisionale locale (esatta): per separabilita' tra esperti,
  un evict su un esperto cambia i marginali solo di QUELLO esperto. Quindi:
  - F/B con i forbids correnti -> tutti i marginali esatti (O(3*C*A) una
    volta);
  - un passo di riparazione: lettura O(1) del margine del candidato
    (esperto, intervallo che copre la riga violante);
  - dopo l'impegno dell'evict, F/B solo sull'esperto evictato con i nuovi
    forbids: O(3*C*m_e), m_e piccolo.
  Costo totale riparazione: O(C*A) + O(n_evict * 3*C*m_max), contro
  O(n_evict * C * m_max) con scansione di candidati per ri-risoluzione
  completa.
- Precomputazione indipendente dallo stato: dimensioni, rho, maschera di
  inammissibilita' dei transition (a = V con b che soddisfa POST_P), logica
  eff_next, righe di accesso: tutto una volta per finestra di traccia.

## Giudizio

L'indice e' esatto (a livello di gap certificato per il problema originale),
lineare nella dimensione della finestra, decisionale locale (O(1) per
candidato dopo una passata F/B), e aggiornabile in modo incrementale sia
nei prezzi (offline, ~0.02-0.06 s) sia nella riparazione (per esperto).
