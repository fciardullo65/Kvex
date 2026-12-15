# Offline tier policy simulator (the move-cost study). Research only: no
# production code, no GPU. Pure Python + numpy.
#
# Input: the score-dump SNAP series of a run (per-snapshot per-(layer, expert)
# scores, the decay is exact and invertible) + the timing-dump TIMING lines
# (the time-model calibration). The per-window access counts are recovered
# from the SNAP deltas: A = S(t2) - S(t1) * exp(-(t2-t1)/tau).
#
# The simulator replays the recovered access streams through a model of the
# tier (VRAM regions per layer, the RAM pool with the bound, the fill queue,
# the hysteresis + the cooldown) and compares the policies:
#   P0      the current policy (the proactive fill takes every score > 0 key,
#           the VRAM target is the per-layer top-score set)
#   P1      the move-cost-aware fill (only the keys whose expected reuse pays
#           the SSD move are filled proactively; the sweep varies the cutoff)
#   oracle  the clairvoyant upper bound (the targets follow the true future
#           accesses of the window; not a candidate policy, a ceiling)
#
# Validation: P0 must reproduce the measured per-window miss rate and the
# on-demand SSD count of the run before the policy comparison means anything.
#
# Time model: the TIMING windows fit dt = a*dlayers + b*dmiss + c*dssd; the
# predicted t/s = 1 / (48 * (a + b*miss_rate + c*ssd_per_access)).
#
# Approximations (documented, kept simple on purpose):
# - the reconcile checkpoints are 1 s (the real tick is 25 ms): the hysteresis
#   becomes ~1 s instead of 75 ms, the 30 s cooldown is kept exact
# - the accesses of a window are shuffled (the within-window order is not in
#   the dump; the score-driven policies only see the aggregate anyway)
# - the on-demand load on a full pool evicts the coldest non-target key
#   (the real system fails the load and retries at the next dispatch)
# - the RAM residency at the decode start is reconstructed: the pool holds the
#   top scorers of the first decode SNAP (the prefill left its hot set), the
#   VRAM the top n_used per layer

import math
import os
import re
import sys

import numpy as np

SCORE_DUMP = r"C:\Users\Utente\Desktop\moe-score-dump.txt"
TIMING_DUMP = r"C:\Users\Utente\Desktop\moe-timing-dump.txt"

TAU = 300.0
N_LAYER = 48
N_EXPERT = 512
N_KEY = N_LAYER * N_EXPERT

# the measured constants of the run: the fill thread drains at ~312 loads/s
# (3.2 ms per 2.6 MB read), the on-demand load blocks the critical path ~5 ms
# (the TIMING regression), the fill enqueue cap 640/s (16 per 25 ms tick),
# the queue cap 512, the hysteresis 3 ticks, the cooldown 30 s
FILL_RATE = 312.0
ENQUEUE_RATE = 640.0
QUEUE_CAP = 512
HYST_S = 0.075
COOLDOWN_S = 30.0

# Strata adaptive tier parameters (from HOW_IT_WORKS.md)
STRATA_ADAPT_EVERY = 1      # windows between adaptations (more aggressive)
STRATA_ADAPT_SWAPS = 96     # max swaps per adaptation
STRATA_ADAPT_DECAY = 0.3    # count decay factor (very aggressive, fast adaptation)
STRATA_ADAPT_MIN_GAIN = 1.2 # minimum gain ratio for a swap (lower = more swaps)

LOC_SSD = 0
LOC_RAM = 1
LOC_VRAM = 2


def parse_score_dump(path):
    # the list of snapshots: {t, pairs, miss, ssd, cost, nrows, nused, dev,
    # scores (48, 512)}
    snaps = []
    cur = None
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if line.startswith("# SNAP"):
                m = re.match(r"# SNAP t=([\d.]+) pairs=(\d+) miss=(\d+) ssd=(\d+)(.*)", line)
                cur = {
                    "t": float(m.group(1)),
                    "pairs": int(m.group(2)),
                    "miss": int(m.group(3)),
                    "ssd": int(m.group(4)),
                    "rows": [],
                }
                # the optional residency + move fields (the new dump format;
                # the old dumps do not have them, they stay -1)
                rest = m.group(5)
                for name in ("ram", "ram_bytes", "ram_pending",
                             "prom", "dem", "swap", "fill", "evict"):
                    mm = re.search(name + r"=(-?\d+)", rest)
                    cur[name] = int(mm.group(1)) if mm else -1
                mv = re.search(r"vram=(\d+)/(\d+)", rest)
                cur["vram_used"] = int(mv.group(1)) if mv else -1
                cur["vram_rows"] = int(mv.group(2)) if mv else -1
                snaps.append(cur)
            elif cur is not None and line and not line.startswith("#"):
                f_ = line.split()
                if len(f_) < 6 + N_EXPERT:
                    continue
                cur["rows"].append((int(f_[0]), int(f_[1]), int(f_[2]),
                                    int(f_[3]), int(f_[4]), int(f_[5]),
                                    np.array([float(x) for x in f_[6:6 + N_EXPERT]])))
    for s in snaps:
        s["cost"] = np.array([r[2] for r in s["rows"]], dtype=np.int64)
        s["nrows"] = np.array([r[4] for r in s["rows"]], dtype=np.int64)
        s["nused"] = np.array([r[5] for r in s["rows"]], dtype=np.int64)
        s["scores"] = np.stack([r[6] for r in s["rows"]])
        s["dev"] = np.array([r[1] for r in s["rows"]])
    return snaps


def build_windows(snaps):
    # the per-window access mass from the consecutive SNAP deltas, the windows
    # with a real decode traffic (pairs delta > 1000)
    wins = []
    for s1, s2 in zip(snaps, snaps[1:]):
        dt = s2["t"] - s1["t"]
        dpairs = s2["pairs"] - s1["pairs"]
        if dt <= 0 or dpairs <= 1000:
            continue
        A = s2["scores"] - s1["scores"] * math.exp(-dt / TAU)
        np.maximum(A, 0.0, out=A)
        wins.append({
            "t0": s1["t"], "t1": s2["t"], "dt": dt,
            "A": A,
            "pairs": dpairs,
            "miss": s2["miss"] - s1["miss"],
            "ssd": s2["ssd"] - s1["ssd"],
        })
    return wins


def parse_timing(path):
    # the TIMING lines -> the per-window (dt, dlayers, dmiss, dssd)
    rows = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.startswith("# TIMING"):
                continue
            rows.append({k: int(v) for k, v in re.findall(r"(\w+)=(-?\d+)", line)})
    out = []
    for a, b in zip(rows, rows[1:]):
        dt = b["t"] - a["t"]  # the dump t is in seconds
        if dt <= 0:
            continue
        out.append({
            "dt": dt,
            "dlayers": b["layers"] - a["layers"],
            "dmiss": b["miss"] - a["miss"],
            "dssd": b["ssd"] - a["ssd"],
        })
    return out


def fit_time_model(wins_timing):
    # the wall per layer fit: wall_l = dt/dlayers = a + b*(miss/dlayers) +
    # c*(ssd/dlayers) (least squares; the prefill windows dropped: dlayers <
    # 20000). dt itself is the dump interval (~60 s, nearly constant), so the
    # regression target is the per-layer wall, not dt
    X, y = [], []
    for w in wins_timing:
        if w["dlayers"] < 20000:
            continue
        L = w["dlayers"]
        X.append([1.0, w["dmiss"] / L, w["dssd"] / L])
        y.append(w["dt"] / L)
    X = np.array(X, dtype=np.float64)
    y = np.array(y, dtype=np.float64)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ coef
    r2 = 1.0 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return {"base": coef[0], "miss": coef[1], "ssd": coef[2], "r2": r2}


class TierSim:
    # the tier model. The policy: {"name", "fill_gate"(metric_val, score_val)
    # -> bool}. The oracle policy also swaps the target metric to the true
    # future accesses of the window.
    def __init__(self, last_snap, ram_cap_bytes, policy, dt_ckpt=1.0, seed=7):
        self.cost = last_snap["cost"]
        self.vram_cap = last_snap["nrows"].copy()
        self.ram_cap = ram_cap_bytes
        self.policy = policy
        self.dt_ckpt = dt_ckpt
        self.loc = np.full(N_KEY, LOC_SSD, dtype=np.int8)
        self.ram_used = 0
        self.pend = np.zeros(N_KEY, dtype=np.float64)
        self.last_move = np.full(N_KEY, -1e9, dtype=np.float64)
        self.fill_q = []
        self.in_fill = set()
        self.in_set = np.zeros(N_KEY, dtype=bool)
        self.scores = None
        self.t = 0.0
        # the counters (cumulative; the caller takes the window deltas)
        self.c_hits = 0
        self.c_miss = 0
        self.c_ssd = 0
        self.c_fill = 0
        self.c_evict = 0
        self.c_promote = 0
        self.c_demote = 0
        # Strata adaptive tier state
        self.strata_counts = None
        self.strata_windows = 0

    def init_decode_state(self, snap0):
        # the decode-start reconstruction: the VRAM holds the top n_used per
        # layer of the SNAP scores; the RAM pool the next scorers, GLOBAL score
        # order (the prefill hot set, like the fill queue); the rest on the SSD
        s0 = snap0["scores"]
        for il in range(N_LAYER):
            row = s0[il]
            k = int(min(self.vram_cap[il], int(np.sum(row > 0))))
            if k <= 0:
                continue
            top = il * N_EXPERT + np.argsort(-row, kind="stable")[:k]
            self.loc[top] = LOC_VRAM
        order = np.argsort(-s0.ravel(), kind="stable")
        used = 0
        for key in order:
            key = int(key)
            if self.loc[key] == LOC_VRAM:
                continue
            if s0.ravel()[key] <= 0:
                break
            cost = int(self.cost[key // N_EXPERT])
            if used + cost > self.ram_cap:
                break
            self.loc[key] = LOC_RAM
            used += cost
        self.ram_used = used
        self.scores = s0.copy()
        # Strata: initialize the count tracker
        if self.policy["name"] == "strata":
            self.strata_counts = np.zeros(N_KEY, dtype=np.float64)

    def _victim(self, protect):
        # the coldest RAM key not protected (the eviction victim)
        ram_keys = np.nonzero(self.loc == LOC_RAM)[0]
        if len(ram_keys) == 0:
            return -1
        cand = ram_keys[~protect[ram_keys]]
        if len(cand) == 0:
            return -1
        return int(cand[np.argmin(self.scores.ravel()[cand])])

    def _bind_ram(self, key, protect):
        # the RAM bind of a key (the fill or the on-demand load): evict the
        # victim when the pool is over the cap
        il = int(key // N_EXPERT)
        cost = int(self.cost[il])
        if self.ram_used + cost > self.ram_cap:
            victim = self._victim(protect)
            if victim < 0:
                return False
            self.ram_used -= int(self.cost[victim // N_EXPERT])
            self.loc[victim] = LOC_SSD
            self.c_evict += 1
        self.loc[key] = LOC_RAM
        self.ram_used += cost
        return True

    def reconcile(self, metric):
        # one checkpoint at the end: the targets from the metric, the hysteresis
        # + the cooldown gate, the moves, the RAM evict/fill, the queue drain
        t = self.t
        s = self.scores.ravel()
        m = metric.ravel()
        # Strata: use strata_counts as the metric instead of the EMA score
        if self.strata_counts is not None:
            m = self.strata_counts.ravel()
        # the VRAM targets: the per-layer top cap of the metric
        self.in_set[:] = False
        for il in range(N_LAYER):
            k = int(self.vram_cap[il])
            if k <= 0:
                continue
            top = np.argsort(-m[il * N_EXPERT:(il + 1) * N_EXPERT], kind="stable")[:k]
            self.in_set[il * N_EXPERT + top] = True
        # Strata: skip hysteresis + cooldown for faster adaptation
        if self.strata_counts is not None:
            can = np.ones(N_KEY, dtype=bool)
        else:
            # the hysteresis timer
            resident = self.loc == LOC_VRAM
            mismatch = resident != self.in_set
            self.pend = np.where(mismatch, self.pend + self.dt_ckpt, 0.0)
            can = (self.pend >= HYST_S) & ((t - self.last_move) >= COOLDOWN_S)
        # the demotes first (they free the VRAM rows), then the promotes
        for key in np.nonzero((~self.in_set) & (self.loc == LOC_VRAM) & can)[0]:
            if not self._bind_ram(int(key), self.in_set):
                continue  # no RAM room: the demote defers
            self.c_demote += 1
            self.last_move[key] = t
        for key in np.nonzero(self.in_set & (self.loc != LOC_VRAM) & can)[0]:
            if self.loc[key] == LOC_SSD:
                continue  # the promote needs a RAM copy (the fill brings it)
            # the single-location invariant: the VRAM expert has no RAM copy,
            # the promote frees the RAM slot
            self.ram_used -= int(self.cost[key // N_EXPERT])
            self.loc[key] = LOC_VRAM
            self.c_promote += 1
            self.last_move[key] = t
        # the RAM evict: while over the cap, drop the coldest non-target
        while self.ram_used > self.ram_cap:
            victim = self._victim(self.in_set)
            if victim < 0:
                break
            self.ram_used -= int(self.cost[victim // N_EXPERT])
            self.loc[victim] = LOC_SSD
            self.c_evict += 1
        # the RAM fill: the candidates in metric order, the policy gate, the
        # rate cap, the queue cap
        n_enq = int(ENQUEUE_RATE * self.dt_ckpt)
        enqueued = 0
        for key in np.argsort(-m, kind="stable"):
            if enqueued >= n_enq or len(self.fill_q) >= QUEUE_CAP:
                break
            key = int(key)
            if self.loc[key] != LOC_SSD or key in self.in_fill:
                continue
            if self.policy["fill_gate"](float(m[key]), float(s[key])):
                self.fill_q.append(key)
                self.in_fill.add(key)
                enqueued += 1
        # the drain: the queue pops at the SSD rate (FIFO, the front hottest)
        for _ in range(min(len(self.fill_q), int(FILL_RATE * self.dt_ckpt))):
            key = self.fill_q.pop(0)
            self.in_fill.discard(key)
            if self.loc[key] != LOC_SSD:
                continue  # moved meanwhile: the load would be wasted
            if self._bind_ram(key, self.in_set):
                self.c_fill += 1

    def strata_adapt(self):
        # Strata adaptive tier: batch swap every N windows, min gain threshold
        if self.strata_counts is None:
            return
        swaps_done = 0
        # debug: show count statistics
        if os.environ.get("STRATA_DEBUG"):
            counts = self.strata_counts[self.strata_counts > 0]
            if len(counts) > 0:
                print("     strata counts: n=%d max=%.1f p99=%.1f p50=%.1f" % (
                    len(counts), counts.max(), np.percentile(counts, 99), np.percentile(counts, 50)))
        for il in range(N_LAYER):
            if swaps_done >= STRATA_ADAPT_SWAPS:
                break
            base = il * N_EXPERT
            # experts in VRAM for this layer
            vram_keys = base + np.where(self.loc[base:base + N_EXPERT] == LOC_VRAM)[0]
            # experts NOT in VRAM (RAM or SSD)
            non_vram_keys = base + np.where(self.loc[base:base + N_EXPERT] != LOC_VRAM)[0]
            if len(vram_keys) == 0 or len(non_vram_keys) == 0:
                continue
            # sort by count: incoming by desc, outgoing by asc
            incoming = non_vram_keys[np.argsort(-self.strata_counts[non_vram_keys])]
            outgoing = vram_keys[np.argsort(self.strata_counts[vram_keys])]
            # swap while gain threshold is met
            for i in range(min(len(incoming), len(outgoing))):
                if swaps_done >= STRATA_ADAPT_SWAPS:
                    break
                in_key, out_key = incoming[i], outgoing[i]
                in_count = self.strata_counts[in_key]
                out_count = self.strata_counts[out_key]
                # min gain: incoming must be at least 1.5x the outgoing
                if in_count < out_count * STRATA_ADAPT_MIN_GAIN:
                    break
                # swap: incoming enters VRAM, outgoing leaves
                self.loc[in_key] = LOC_VRAM
                self.loc[out_key] = LOC_RAM  # goes to RAM pool
                swaps_done += 1
                self.c_promote += 1
                self.c_demote += 1
        # debug: show swap count
        if os.environ.get("STRATA_DEBUG"):
            print("     strata adapt: %d swaps done" % swaps_done)
        # decay all counts after adaptation
        self.strata_counts *= STRATA_ADAPT_DECAY
        self.strata_windows = 0

    def run_window(self, win, seed):
        # replay one window: the shuffled stream in checkpoint batches; the
        # returns the window deltas of the counters
        rng = np.random.default_rng(seed)
        counts = np.round(win["A"].ravel()).astype(np.int64)
        stream = np.repeat(np.arange(N_KEY, dtype=np.int64), counts)
        rng.shuffle(stream)
        n = len(stream)
        per_ckpt = max(1, int(round(n * self.dt_ckpt / win["dt"])))
        decay = math.exp(-self.dt_ckpt / TAU)
        metric = win["A"] if self.policy["name"] == "oracle" else self.scores
        h0, m0, s0 = self.c_hits, self.c_miss, self.c_ssd
        for start in range(0, n, per_ckpt):
            batch = stream[start:start + per_ckpt]
            self.scores *= decay
            np.add.at(self.scores.reshape(-1), batch, 1.0)
            # Strata: update counts (no decay here, decay happens in adapt)
            if self.strata_counts is not None:
                np.add.at(self.strata_counts, batch, 1.0)
            loc_b = self.loc[batch]
            self.c_hits += int(np.count_nonzero(loc_b == LOC_VRAM))
            for key in batch[loc_b != LOC_VRAM]:
                self.c_miss += 1
                if self.loc[key] == LOC_SSD:
                    self.c_ssd += 1
                    self._bind_ram(int(key), self.in_set)
            self.reconcile(metric)
            self.t += self.dt_ckpt
        # Strata: decay counts every N windows (the adaptation happens via
        # reconcile using the decayed counts as metric)
        if self.strata_counts is not None:
            self.strata_windows += 1
            if self.strata_windows >= STRATA_ADAPT_EVERY:
                self.strata_counts *= STRATA_ADAPT_DECAY
                self.strata_windows = 0
        return {
            "hits": self.c_hits - h0,
            "miss": self.c_miss - m0,
            "ssd": self.c_ssd - s0,
        }

    def totals(self):
        return {
            "hits": self.c_hits, "miss": self.c_miss, "ssd": self.c_ssd,
            "fill": self.c_fill, "evict": self.c_evict,
            "promote": self.c_promote, "demote": self.c_demote,
        }


def make_policies(cutoffs=(17.0, 48.0, 130.0)):
    # the P1 cutoffs on the real score scale (the last SNAP percentiles:
    # p50=16.7, p75=47.7, p90=129.7): fill only the keys hotter than the
    # percentile, the rest waits for the on-demand load
    pols = {"P0": {"name": "P0", "fill_gate": lambda mv, sv: sv > 0.0}}
    for c in cutoffs:
        pols["P1_%g" % c] = {
            "name": "P1_%g" % c,
            "fill_gate": lambda mv, sv, c=c: sv >= c,
        }
    pols["oracle"] = {"name": "oracle", "fill_gate": lambda mv, sv: mv > 0.0}
    # Strata: fill gate uses the Strata counts (not the EMA score)
    pols["strata"] = {"name": "strata", "fill_gate": lambda mv, sv: sv > 0.0}
    return pols


def run_policy(pol_name, pol, snaps, wins, tm, ram_cap):
    sim = TierSim(snaps[-1], ram_cap, pol)
    sim.init_decode_state(snaps[1])
    sim.t = snaps[1]["t"]
    print("== %s ==" % pol_name)
    print("%-4s %10s %10s %9s %9s %9s %9s" % (
        "win", "meas_miss", "sim_miss", "meas_ssd", "sim_ssd",
        "sim_fill", "t/s_pred"))
    prev_fill = 0
    steady = {"m_pairs": 0, "m_miss": 0, "m_ssd": 0, "s_miss": 0, "s_acc": 0,
              "s_ssd": 0, "n": 0}
    for i, w in enumerate(wins):
        r = sim.run_window(w, seed=1234 + i)
        acc = max(1, r["hits"] + r["miss"])
        miss_rate = r["miss"] / acc
        # the predicted wall per layer: the model units are per layer call;
        # the layer calls = the routed pairs / k (k measured: 10.38 pairs
        # per layer call from the run dumps)
        dlayers = acc / 10.38
        wall_l = tm["base"] + tm["miss"] * (r["miss"] / dlayers) \
                 + tm["ssd"] * (r["ssd"] / dlayers)
        ts = 1.0 / (48.0 * wall_l) if wall_l > 0 else 0.0
        print("%-4d %9.1f%% %9.1f%% %9d %9d %9d %9.2f" % (
            i, 100.0 * w["miss"] / w["pairs"], 100.0 * miss_rate,
            w["ssd"], r["ssd"], sim.c_fill - prev_fill, ts))
        if os.environ.get("SIM_DIAG"):
            n_hot_ssd = int(np.count_nonzero((sim.loc == LOC_SSD) & (sim.scores.ravel() > 0)))
            print("     diag: ram=%.1fGB q=%d infill=%d hot_ssd=%d vram=%d" % (
                sim.ram_used / 1024 ** 3, len(sim.fill_q), len(sim.in_fill),
                n_hot_ssd, int(np.count_nonzero(sim.loc == LOC_VRAM))))
        prev_fill = sim.c_fill
        if i >= 6:  # the steady-state summary (the cold start dropped)
            steady["m_pairs"] += w["pairs"]
            steady["m_miss"] += w["miss"]
            steady["m_ssd"] += w["ssd"]
            steady["s_miss"] += r["miss"]
            steady["s_acc"] += acc
            steady["s_ssd"] += r["ssd"]
            steady["n"] += 1
    tt = sim.totals()
    print("totals: miss=%.1f%% ssd=%d fill=%d evict=%d promote=%d demote=%d" % (
        100.0 * tt["miss"] / max(1, tt["hits"] + tt["miss"]),
        tt["ssd"], tt["fill"], tt["evict"], tt["promote"], tt["demote"]))
    print("steady(win6+): meas_miss=%.1f%% sim_miss=%.1f%%  meas_ssd=%.0f/win sim_ssd=%.0f/win" % (
        100.0 * steady["m_miss"] / steady["m_pairs"],
        100.0 * steady["s_miss"] / max(1, steady["s_acc"]),
        steady["m_ssd"] / steady["n"], steady["s_ssd"] / steady["n"]))
    print()
    return steady


def main():
    snaps = parse_score_dump(SCORE_DUMP)
    wins = build_windows(snaps)
    print("snaps=%d decode_windows=%d" % (len(snaps), len(wins)))

    tm = fit_time_model(parse_timing(TIMING_DUMP))
    print("time model: base=%.1f us/layer  miss=%.1f us  ssd=%.0f us  r2=%.3f" % (
        tm["base"] * 1e6, tm["miss"] * 1e6, tm["ssd"] * 1e6, tm["r2"]))

    # the score distribution of the last SNAP (the P1 cutoff calibration)
    s_last = snaps[-1]["scores"].ravel()
    pos = s_last[s_last > 0]
    print("last SNAP scores > 0: n=%d  p50=%.2f p75=%.2f p90=%.2f p99=%.2f max=%.2f" % (
        len(pos), *np.percentile(pos, [50, 75, 90, 99]), pos.max()))

    ram_caps = [float(x) for x in sys.argv[1:] if not x.startswith("--")] or [25.0]
    pol_filter = os.environ.get("POLS", "")
    pols = make_policies()
    if pol_filter:
        want = set(pol_filter.split(","))
        pols = {k: v for k, v in pols.items() if k in want}
    for gb in ram_caps:
        ram_cap = int(gb * 1024 ** 3)
        print("\n########## ram_cap=%.1f GB ##########" % gb)
        for pol_name, pol in pols.items():
            run_policy(pol_name, pol, snaps, wins, tm, ram_cap)


if __name__ == "__main__":
    main()
