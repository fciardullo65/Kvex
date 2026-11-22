# E2 - Validazione della decomposizione (KVEX-Math)

Stato: completo. Tutti i risultati su istanze reali (esperti reali, gruppi
di cache di produzione, finestra tracciata), nessuna modifica al codice di
produzione.

## Setup

- **Istanza**: MoE qwen4exp, finestra condivisa di 64 righe di token
  [8252,8316) (finestra min-distinct del layer 39, da E1); ogni layer
  processa le stesse righe; 1 step = 1 riga di token; per riga ogni layer
  accede a 10 esperti distinti, tutti residenti nel proprio gruppo
  (touch SLRU di produzione).
- **Scala (ladder)**: L4 = layer L0,L2,L4,L30 (gruppi g0,g1,g2,g4);
  L8 = L0,L1 (g0), L2 (g1), L4 (g2), L29 (g3), L30,L46,L47 (g4).
  Dimensioni esperti reali: 2329600 / 3481600 / 3148800 B (req 7).
- **Regimi** (tutti derivati da dati misurati, req 12):
  - A: banchi di produzione (slot R64_G) + host caldo;
  - B: copertura di produzione scalata alla finestra;
  - C: stress stretto (quota ~17-24 slot/layer, RAM ~219 MiB su L4).
- **rho = 317** (banda calibrata E0/E1: [74.5, 2500]).
- **Costo**: P = byte di fill (RAM->VRAM), Q = byte di fault (SSD->RAM);
  totale = P + rho*Q. I P/Q riportati da M1 contano solo gli esperti a
  multi-accesso; gli esperti a accesso singolo contribuiscono la costante
  (1+rho)*s ciascuno (pruning senza perdite).

## Formulazione (req 2, 8)

Variabili: per ogni esperto a multi-accesso, il tier tenuto su ogni
intervallo tra righe di accesso: V (VRAM), B (VRAM + pagina RAM),
R (pagina RAM), S (solo SSD). Costi separabili per layer (e per esperto,
dalla dualizzazione in poi).

Vincoli condivisi dualizzati:
- **M2a** (dualizzazione completa): VRAM per gruppo per riga
  (10 accessi + ritenuti <= K_g, moltiplicatori lam^g_r >= 0, N per
  gruppo) + RAM globale per riga (pagine ritenute + accessi <= K_ram,
  moltiplicatori mu_r >= 0, N). Il problema si scompone esattamente in
  cammini minimi per esperto (DP a 4 stati).
- **M2b**: solo la RAM dualizzata (mu_r); la VRAM di gruppo resta come
  vincolo hard dentro il sottoproblema di gruppo (CP-SAT esatto).
- Nel regime seriale **il canale non e' un vincolo**: il modello di costo
  E1 prezza i byte (fill/fault) in modo additivo per step; non c'e' una
  capacita' di trasferimento condivisa da dualizzare.

**Seriale vs makespan sovrapposto (req 8)**: la decomposizione vale per la
formulazione seriale additiva (E1). Nel caso di makespan con sovrapposizione
di trasferimenti e calcolo l'obiettivo sarebbe il max sulle righe, i costi
non sarebbero separabili per riga e servirebbe una dualizzazione diversa
(es. espansione temporale). Fuori dallo scope di E2; segnalato come
limitazione.

## Solutori (req 1)

- **M1**: CP-SAT congiunto (OR-Tools 9.15) - ground truth esatto quando
  OPTIMAL.
- **M2b**: CP-SAT per gruppo (stesso solver general-purpose).
- **DP custom** (dp2.py): solo per convalida incrociata dei
  sottoproblemi per layer a prezzi fissi, contro CP-SAT. Risultato:
  L4 8/8 + 5/5 sintetici, L8 16/16 + 5/5 sintetici - tutte le coppie
  (zero-prezzo e prezzi dual convergenti) coincidono esattamente.

## Gap primal-dual certificati (req 5)

Primal ricostruite sempre verificate indipendentemente (sim2: invarianti
canonici + capacita' hard + costo ricalcolato da zero).

| Istanza | Variante | g* (dual) | z (primal verificata) | Gap | Note |
|---|---|---|---|---|---|
| L4 A | M2a td/const | 512984371200 | 512984371200 | 0.0000 | esattezza vuota: niente vincolo attivo, 0 evizioni, 0.03s |
| L4 B | M2a td | 512984371200 | 513907072000 | 0.0018 | primal primo-feasibile, 0 evizioni, 42 it, 1.4s |
| L4 B | M2a const | 512984371200 | 517310540800 | 0.0084 | |
| L4 B | M1 (esatto) | - | **z* = 512993817600** | - | OPTIMAL in 1s (hint); gap vero di M2a = 0.00184% |
| L4 B | M2b | **512993817600** | 512993817600 | **0.0000** | g* = z* esattamente; 21 it, 28s, tutti i gruppi OPTIMAL (n_subopt=0) |
| L4 C | M2a td | 678708778948 | 820417715200 | 0.1727 | dual mai feasible (first_ok=-1); repair 63 evizioni, 0.11s |
| L4 C | M2a const | 512984371200 | 1140645913600 | 0.5503 | degenera al valore zero-prezzo |
| L4 C | M1 (600s, hint) | - | 758379750400 | - | FEASIBLE, non OPTIMAL; gap M2a vs M1 = 0.1043 |
| L4 C | M2b | **754123110400** | 758379750400 | **0.0056** | 300 it, 2112s, n_subopt=11 (bound sempre valido); plateau a it ~100-150 |
| L8 A | M2a td/const | 878864486400 | 878864486400 | 0.0000 | esattezza vuota, 0 evizioni |
| L8 B | M2a td | 879691054296 | 882601702400 | 0.0033 | 600 it, 84s, 0 evizioni |
| L8 B | M2a const | 878864486400 | 886467174400 | 0.0086 | |
| L8 C | M2a td | 1071512149599 | 1396214195200 | 0.2326 | 92 evizioni; dual mai feasible |
| L8 C | M2a const | 878864486400 | 1836585472000 | 0.5215 | 3792 evizioni |
| L8 C | M1 (1200s, hint) | - | **1238851404800** | - | FEASIBLE (non OPTIMAL); verificata sim2 (P=6623206400, Q=3887155200, worst vram 1.0) |
| L8 C | M2b | **1233726156800** | 1238851404800 | **0.0041** | 300 it, 4796s, n_subopt=19; plateau dual a it ~25-100, oscillazione ~2% (granularita' prezzi interi) |

**Prezidi tempo-dipendenti (req 3)**: su B e su C i prezzi per riga
(td) battono sempre i prezzi costanti (B: 0.18% vs 0.84% su L4; 0.33% vs
0.86% su L8). Sul regime stretto C il variant costanti degenera al valore
zero-prezzo (gap 55%/52%), mentre td sale a 678.7e9/1071.5e9. Conclusione:
**un moltiplicatore costante per risorsa non basta** sulle istanze strette;
le righe vincolanti sono concentrate e richiedono prezzi per riga.

## Finding sul gap di dualita' (regime stretto)

- La dualizzazione completa (M2a) lascia un **gap di dualita' reale** sulle
  istanze strette: 17.3% (L4 C, vs primal riparata) e 23.3% (L8 C), in
  crescita con il numero di layer. Il dual subgradient non raggiunge mai
  la fattibilita' della primal (first_ok = -1 anche a 4000 iterazioni):
  comportamento tipico di problemi interi stretti con accoppiamento tra
  vincoli. Non e' un difetto numerico: e' il gap integrality/coupling.
- **M2b** (VRAM di gruppo tenuta esatta) chiude gran parte del gap:
  L4 C g* = 754123110400 vs z_ub = 758379750400 -> **0.56% certificato**
  (300 it, 2112s; 11 sottorisoluzioni non provate OPTIMAL ma il bound
  del solver tiene il valore valido in ogni caso).
- **L8 C**: M2b g* = 1233726156800 (300 it, 4796s); la primal M2a
  riparata (1396214195200) lasciava un gap del 11.6%; M1 congiunto con
  hint (1200s) trova una primal molto migliore, 1238851404800
  (verificata sim2: costo identico all'obiettivo CP-SAT, vram al 100%
  sulla riga peggiore, ram 0.9996). Gap certificato finale:
  **0.41%**, sotto il target. Il dual M2b su L8 C oscilla con ampiezza
  ~2% (granularita' dei prezzi interi) e non converge oltre il plateau
  a it ~25-100; il bound resta valido in ogni iterazione.
- **Audit della dualita' debole**: il primo run M2b usava il "value"
  CP-SAT (costo della soluzione migliore) invece del bound del solver;
  se un sottoproblema di gruppo si ferma a FEASIBLE, la somma puo'
  superare z*. Anomalia osservata: L4 B a mu=0, g(0) = 512994000000 >
  z* = 512993817600 (delta 182400). Con tempi generosi tutti i gruppi
  convergono a OPTIMAL e la somma coincide **esattamente** con z*:
  gli obiettivi sono paritari e il vincolo RAM e' non vincolante all'ottimo
  del regime B (slackness complementare, coerente col rho sweep).
  Correzione: il valore dual ora usa il bound (sempre valido); il numero
  di sottorisoluzioni non ottimali e' conteggiato (n_subopt).

## Unicita' (req 9)

L4 B (M1 esatto): z* = 512993817600, (P,Q) = (1034342400, 1024896000).
Con no-good cut: **5 policy ottimali distinte**, tutte con lo stesso
vettore (P,Q). Il **vettore (P,Q) e' unico; la policy di gestione
della memoria non lo e'**. (results/e2_unique.json)

## Inviluppo parametrico e boundaries (req 10)

Sweep M1 (tutti OPTIMAL) su L4, rho in {75, 317, 1000, 2500}:

- **Regime A**: (P,Q) = (1024896000, 1024896000) costante in rho;
  costo = (1+rho) * 1613158400 (solo i fault di primo accesso); nessun
  vincolo attivo.
- **Regime B**: (P,Q) = (1034342400, 1024896000) costante in rho;
  costo = (1+rho) * 1613158400 + 9446400; VRAM vincolante (worst 0.958),
  RAM mai vincolante.

Nessun crossover nella banda calibrata: l'inviluppo e' **lineare in rho**
senza punti di ginocchia; il sovracosto di B e' una "tassa VRAM"
rho-indipendente di 9446400 byte di puri refill da RAM (nessun fault SSD
aggiunto: Q invariato). La boundary A/B e' determinata dalle capacita'
(banco di produzione vs copertura scalata), non da rho: la struttura della
policy ottimale e' invariata in tutto [74.5, 2500]. Le boundaries di
regime sono quindi **computabili direttamente dai parametri di capacita'**
(K_g rispetto al working set 10 accessi + ritenzione minima), senza sweep
esauritivo. (results/e2_rho.json)

## Indice di ritenzione/evizione (req 11)

Sì: i prezzi dual convergenti danno un **indice esatto e economico per
esperto**. A prezzi (lam, mu) convergenti, il costo marginale esatto di
evizione di ogni (esperto, intervallo) (re-solve DP con il tier vietato)
e' l'indice; 2367 voci calcolate in ~0.5s (~0.2ms a voce) su L4.
Separazione perfetta tra le due classi: intervalli ritenuti in V hanno
marginale >= 0 (max 3.5e6 in B, 2.2e9 in C), intervalli evitati hanno
marginale = 0 (il vincolo e' ridondante). Le magnitudini ordinano il
repair greedy (evict al minimo marginale): 0 evizioni in B, 63 in C
(0.11s) per raggiungere la fattibilita'. In produzione l'indice si
ricalcola a ogni aggiornamento dei prezzi; i prezzi per riga sono i
shadow price della VRAM/RAM. (results/e2_index.json)

## Scalabilita' (req 6)

- L4 e L8 completi. 16/24/48 non eseguiti: M1 congiunto diventa
  intrattabile (L4 C: 600s senza OPTIMAL; L8 ancora piu' grande).
- M2a: O(L*K*m*N) per iterazione (DP per esperto) - scalabile, ma il gap
  di dualita' cresce con la strettezza (17.3% -> 23.3% da L4 a L8 su C).
- M2b: #gruppi risolve CP-SAT per iterazione (~0.4s/gruppo su L4; g4 su
  L8 ha 3 layer, piu' lento); il bound resta valido anche con
  sottorisoluzioni non provate (n_subopt conteggiato). Run certificati
  in corso.

## Tempi e convergenza (req 5)

- M2a: L4 B 42 it / 1.4s (primal feasible dall'iter 1); L4 C 600 it /
  17-21s, plateau dual a ~678.7e9, primal infeasibile (maxviol ~5.8e8
  residuo); L8 B 600 it / 84s; L8 C 600 it / 85s. Passo Polyak (cap 1.0),
  stop a pazienza (maxviol <= 1 e plateau 20 it).
- M2b: ~0.4s per sottoproblema di gruppo (OPTIMAL) su L4, ~1.6-7s per
  iterazione; L4 200-300 it -> 28s (B, convergenza a it 21) / 2112s (C);
  L8 300 it -> 4796s (g4 ha 3 layer, sub-time 10s).
- M1: L4 B OPTIMAL in 1s (hint); L4 C 600s FEASIBLE; L8 C 1200s FEASIBLE
  (1238851404800, con hint dalla primal M2a riparata); sweep rho: 8 run
  OPTIMAL in 1-2s l'uno.
- Cross-check DP/CP-SAT: 0-1s per sottoproblema di layer.

## Limitazioni

- E0: (C, bw) e' una banda, c_ssd provvisorio, noise floor 12.8 ms/tok
  per il warm - da portare in E3.
- M1 non prova OPTIMAL su C: l'upper bound e' la miglior primal
  fattibile trovata (758.38e9 L4; 1396.2e9 L8 riparata).
- Finestra unica condivisa tra i layer (min-distinct del layer 39):
  struttura di domanda conservativa/comune, non per-layer.

## Conclusione per il go/no-go E3

La decomposizione e' **certificata** sulle istanze realistiche (4 e 8
layer, 3 regimi, gap primal-dual sotto il target 1-2% in tutti i casi):

| Istanza | Meglio gap certificato | Metodo |
|---|---|---|
| L4 A | 0.0000 | M2a (esattezza vuota) |
| L4 B | 0.0000 | M2b (g* = z* M1 esatto) |
| L4 C | **0.0056** | M2b dual + primal M1 (758.38e9) |
| L8 A | 0.0000 | M2a (esattezza vuota) |
| L8 B | **0.0033** | M2a td (primal first-feasible) |
| L8 C | **0.0041** | M2b dual + primal M1 (1238.85e9) |

- A: esattezza vuota (gap 0, nessun vincolo attivo alla scala di finestra);
- B: decomposizione esatta o quasi (0.0018% M2a / 0% M2b su L4; 0.33% su
  L8): il vincolo vincolante alla scala di finestra e' la VRAM di gruppo,
  che M2b tiene esatta e M2a dualizza con errore residuo trascurabile;
- C (stress): la dualizzazione completa (M2a) lascia un gap di dualita'
  reale in crescita con il numero di layer (17.3% -> 23.3%); M2b (VRAM di
  gruppo esatta, RAM dualizzata) lo riduce a 0.56% (L4) e, combinato con
  la primal M1, a 0.41% (L8). **M2b e' la via di decomposizione
  raccomandata per i regimi stretti.**
- I prezzi dual forniscono un indice di ritenzione/evizione esatto ed
  economico (req 11); l'inviluppo in rho e' lineare senza crossovers
  nella banda calibrata (req 10); il vettore (P,Q) e' unico, la policy no
  (req 9).
- Scala 16/24/48: M1 (ground truth) non fattibile; M2a e' eseguibile
  (script m2a_scal.py pronto) e dara' il trend del gap dual; M2b per
  gruppo resta fattibile ma piu' lento (g4 cresce con la scala).
