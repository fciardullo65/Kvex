# M2a: subgradient ascent on the fully dualized Lagrangian (both capacity
# families), time-dependent prices by default plus a restricted constant-
# price variant (one scalar per group plus one for RAM). Greedy exact-
# marginal repair of the reconstructed primal. Research only.
#
# The dual value at prices (lam, mu) is the sum of the per-expert subproblem
# minima (DP, dp2) plus the single-access price terms, minus the price times
# capacity constants: g(lam, mu) <= z* (lower bound). The certified gap of
# a feasible repaired primal z_repaired is (z_repaired - g*) / z_repaired.
import time

from dp2 import LayerSub, V, B, R, S, POST_V, POST_P


def _all_s_cost(inst, rho):
    # cost of the feasible "evicted right after each access" policy: an
    # access costs (1 + rho) * s unless the expert was also accessed on the
    # previous row (still in VRAM then). Valid upper bound z_U.
    tot = 0
    for l in inst.layers:
        for e in range(l.K):
            acc = l.acc[e]
            for i, r in enumerate(acc):
                if i == 0 or r - acc[i - 1] > 1:
                    tot += (1 + rho) * l.size
    return tot


def run_m2a(inst, regime, rho, variant="td", max_iter=600, step_cap=1.0,
            patience=20):
    N = inst.N
    groups = inst.groups
    reg = inst.reg[regime]
    K_g, K_ram = reg["K_g"], reg["K_ram"]
    zU = _all_s_cost(inst, rho)
    sv = [l.single_row_counts() for l in inst.layers]
    if variant == "td":
        lam = {g: [0.0] * N for g in groups}
        mu = [0.0] * N
    else:
        lam = {g: 0.0 for g in groups}
        mu = 0.0
    best = {"g": float("-inf"), "prices": None, "subs": None, "it": -1}
    # first iterate with maxviol <= 1: the cheapest feasible primal
    # candidate (occupancy only grows as prices rise after it)
    first_ok = {"g": None, "prices": None, "subs": None, "it": -1}
    record = []
    t0 = time.time()
    maxviol = float("inf")
    stagnant = 0
    for it in range(max_iter):
        subs = {}
        gval = 0.0
        for li, layer in enumerate(inst.layers):
            L = lam[layer.group] if variant == "td" else [lam[layer.group]] * N
            M = mu if variant == "td" else [mu] * N
            sub = LayerSub(layer, L, M, rho)
            subs[li] = sub
            gval += sub.value
            svl = sv[li]
            # single-access experts: constant access cost + price at their row
            gval += layer.size * (1 + rho) * len(layer.single)
            if variant == "td":
                gval += layer.size * sum(svl[r] * (L[r] + M[r])
                                         for r in range(N))
            else:
                gval += layer.size * sum(svl) * (lam[layer.group] + mu)
        if variant == "td":
            gval -= sum(sum(lam[g]) * K_g[g] for g in groups) \
                + sum(mu) * K_ram
        else:
            gval -= sum(lam[g] * N * K_g[g] for g in groups) \
                + mu * N * K_ram
        # occupancy (state experts + single-access constants)
        vram = {g: [0.0] * N for g in groups}
        ram = [0.0] * N
        for li, layer in enumerate(inst.layers):
            vb, pb = subs[li].occupancy_bytes()
            svl = sv[li]
            for r in range(N):
                vram[layer.group][r] += vb[r] + layer.size * svl[r]
                ram[r] += pb[r] + layer.size * svl[r]
        # subgradient of the dual value = violations (can be negative)
        viol = []
        maxviol = 0.0
        nv = 0
        for g in groups:
            for r in range(N):
                v = vram[g][r] - K_g[g]
                viol.append((v, g, r))
                if v > maxviol:
                    maxviol = v
                if v > 0:
                    nv += 1
        for r in range(N):
            v = ram[r] - K_ram
            viol.append((v, None, r))
            if v > maxviol:
                maxviol = v
            if v > 0:
                nv += 1
        if gval > best["g"]:
            best = {"g": gval,
                    "prices": ({g: (list(lam[g]) if variant == "td"
                                     else lam[g]) for g in groups},
                               list(mu) if variant == "td" else mu),
                    "subs": subs, "it": it}
            stagnant = 0
        if maxviol <= 1.0 and first_ok["it"] < 0:
            first_ok = {"g": gval,
                        "prices": ({g: (list(lam[g]) if variant == "td"
                                         else lam[g]) for g in groups},
                                   list(mu) if variant == "td" else mu),
                        "subs": subs, "it": it}
        record.append({"it": it, "g": gval, "maxviol": maxviol, "nv": nv})
        norm2 = sum(v * v for v, _, _ in viol)
        if norm2 <= 0:
            break
        # Polyak step with a 0.5 damping factor and a price cap: a price
        # above (1 + rho) for VRAM (rho for RAM) can only evict everything
        step = 0.5 * (zU - gval) / norm2
        if step > step_cap:
            step = step_cap
        lam_cap = 1 + rho
        mu_cap = rho
        for v, g, r in viol:
            if g is None:
                if variant == "td":
                    mu[r] = min(mu_cap, max(0.0, mu[r] + step * v))
                else:
                    mu = min(mu_cap, max(0.0, mu + step * v))
            else:
                if variant == "td":
                    lam[g][r] = min(lam_cap, max(0.0, lam[g][r] + step * v))
                else:
                    lam[g] = min(lam_cap, max(0.0, lam[g] + step * v))
        # stop once the primal is feasible and g has plateaued; extra
        # iterations only raise prices and the primal cost
        if maxviol <= 1.0:
            stagnant += 1
            if stagnant > patience:
                break
    rt = time.time() - t0
    return {"best_g": best["g"], "best_it": best["it"],
            "prices": best["prices"], "subs": best["subs"],
            "first_ok_g": first_ok["g"], "first_ok_it": first_ok["it"],
            "first_ok_subs": first_ok["subs"], "zU": zU,
            "record": record, "runtime_s": rt, "maxviol": maxviol,
            "converged": maxviol <= 1.0}


def run_m2b(inst, regime, rho, max_iter=400, step_cap=1.0, patience=20,
            sub_time=10.0, z_ub=None, damping=0.5):
    # M2b: the group VRAM capacity is kept as a hard constraint (solved
    # exactly by the per-group CP-SAT subproblem, cpsat2.group_subproblem);
    # only the global RAM is dualized with per-row prices mu. Tighter than
    # M2a on tight instances, at the cost of a CP-SAT per group per iterate.
    # z_ub: a tight feasible-primal cost for the Polyak step (default: the
    # all-S cost, a loose bound that overshoots on tight instances).
    import cpsat2
    N = inst.N
    groups = inst.groups
    reg = inst.reg[regime]
    K_ram = reg["K_ram"]
    zU = z_ub if z_ub is not None else _all_s_cost(inst, rho)
    mu = [0.0] * N
    best = {"g": float("-inf"), "mu": None, "it": -1, "ram": None}
    best_feas = {"cost": float("inf"), "mu": None, "it": -1}
    record = []
    t0 = time.time()
    stagnant = 0
    maxviol = float("inf")
    for it in range(max_iter):
        p = [int(max(0, round(v))) for v in mu]  # integer prices for CP-SAT
        graw = 0.0
        ram = [0.0] * N
        ok = True
        n_subopt = 0
        for gi in groups:
            out = cpsat2.group_subproblem(inst, gi, regime, p, rho,
                                          time_limit=sub_time)
            if out["value"] is None:
                ok = False
                break
            if out["status"] != "OPTIMAL":
                n_subopt += 1
            # the solver bound is a valid lower bound even when the solve
            # stopped at FEASIBLE; using value would overestimate g
            graw += out["bound"]
            for r in range(N):
                ram[r] += out["ram_occ"][r]
        if not ok:
            break
        # cost_true: exact cost of the combined group policies; g =
        # cost_true + p . (K_ram - ram), so when the combined policy is
        # RAM-feasible it is a feasible primal with cost cost_true
        cost_true = graw - sum(v * ram[r] for r, v in enumerate(p))
        gval = cost_true + sum(v * (K_ram - ram[r]) for r, v in enumerate(p))
        viol = [ram[r] - K_ram for r in range(N)]
        maxviol = max(0.0, max(viol))
        nv = sum(1 for v in viol if v > 0)
        # valid primal cost only when every group solve is OPTIMAL (then
        # bound == value == exact group cost) and the combined policy is
        # strictly RAM-feasible
        if maxviol <= 0.0 and n_subopt == 0 and cost_true < best_feas["cost"]:
            best_feas = {"cost": cost_true, "mu": list(p), "it": it}
        if gval > best["g"]:
            best = {"g": gval, "mu": list(p), "it": it, "ram": list(ram)}
            stagnant = 0
        record.append({"it": it, "g": gval, "ct": cost_true,
                       "maxviol": maxviol, "nv": nv, "subopt": n_subopt})
        norm2 = sum(v * v for v in viol)
        if norm2 <= 0:
            break
        step = damping * (zU - gval) / norm2
        if step > step_cap:
            step = step_cap
        for r in range(N):
            mu[r] = max(0.0, mu[r] + step * viol[r])
        if maxviol <= 1.0:
            stagnant += 1
            if stagnant > patience:
                break
    rt = time.time() - t0
    return {"best_g": best["g"], "best_it": best["it"],
            "best_mu": best["mu"], "best_ram": best["ram"],
            "best_feas_cost": best_feas["cost"],
            "best_feas_mu": best_feas["mu"], "best_feas_it": best_feas["it"],
            "zU": zU,
            "record": record, "runtime_s": rt, "maxviol": maxviol,
            "converged": maxviol <= 1.0}


def run_m2b_partial(inst, regime, rho, hard_rows, max_iter=300,
                    step_cap=1.0, patience=20, sub_time=10.0, z_ub=None,
                    damping=0.3):
    # Partial Lagrangian (requirement 2): the group VRAM capacity is kept
    # hard on the rows of hard_rows (CP-SAT) and priced with per-row lam on
    # the other rows; the global RAM is priced with mu. Interpolates M2a
    # (hard_rows = all rows priced) and M2b (hard_rows = none priced). The
    # dual value is a valid lower bound: for any feasible policy all
    # capacity slacks are <= 0.
    import cpsat2
    N = inst.N
    groups = inst.groups
    reg = inst.reg[regime]
    K_g, K_ram = reg["K_g"], reg["K_ram"]
    zU = z_ub if z_ub is not None else _all_s_cost(inst, rho)
    hard_rows = set(hard_rows)
    priced = [r for r in range(N) if r not in hard_rows]
    lam = {g: [0.0] * N for g in groups}
    mu = [0.0] * N
    best = {"g": float("-inf"), "it": -1}
    best_feas = {"cost": float("inf"), "it": -1, "lam": None, "mu": None}
    record = []
    t0 = time.time()
    stagnant = 0
    maxviol = float("inf")
    for it in range(max_iter):
        pl = {g: [int(max(0, round(v))) for v in lam[g]] for g in groups}
        pm = [int(max(0, round(v))) for v in mu]
        graw = 0.0
        ram_g = {}
        vram_g = {}
        ok = True
        n_subopt = 0
        for gi in groups:
            out = cpsat2.group_subproblem(inst, gi, regime, pm, rho,
                                          time_limit=sub_time,
                                          lam=pl[gi], hard_rows=hard_rows)
            if out["value"] is None:
                ok = False
                break
            if out["status"] != "OPTIMAL":
                n_subopt += 1
            graw += out["bound"]
            ram_g[gi] = list(out["ram_occ"])
            vram_g[gi] = list(out["vram_occ"])
        if not ok:
            break
        # -mu*K_ram constant here; -lam*K_g constants live inside the group
        # objectives on the priced rows
        gval = graw - sum(pm[r] * K_ram for r in range(N))
        # exact cost of the combined group policies
        cost_true = graw
        for gi in groups:
            for r in range(N):
                cost_true -= pm[r] * ram_g[gi][r]
                if r not in hard_rows:
                    cost_true -= pl[gi][r] * (vram_g[gi][r] - K_g[gi])
        ram = [sum(ram_g[g][r] for g in groups) for r in range(N)]
        ramviol = [ram[r] - K_ram for r in range(N)]
        vviol = [vram_g[g][r] - K_g[g] for g in groups for r in priced]
        maxviol = max(0.0, max(ramviol + vviol))
        nv = sum(1 for v in ramviol + vviol if v > 0)
        # feasible primal only when every group solve is OPTIMAL and the
        # combined policy is RAM-feasible and VRAM-feasible on the priced
        # rows (hard rows are feasible by construction)
        if (maxviol <= 0.0 and n_subopt == 0
                and cost_true < best_feas["cost"]):
            best_feas = {"cost": cost_true, "it": it,
                         "lam": {g: list(lam[g]) for g in groups},
                         "mu": list(mu)}
        if gval > best["g"]:
            best = {"g": gval, "it": it}
            stagnant = 0
        record.append({"it": it, "g": gval, "ct": cost_true,
                       "maxviol": maxviol, "nv": nv, "subopt": n_subopt})
        viol = ramviol + vviol
        norm2 = sum(v * v for v in viol)
        if norm2 <= 0:
            break
        step = damping * (zU - gval) / norm2
        if step > step_cap:
            step = step_cap
        # mu is global (all rows), lam only on the priced rows
        for r in range(N):
            mu[r] = max(0.0, mu[r] + step * ramviol[r])
        for r in priced:
            for g in groups:
                lam[g][r] = min(1 + rho,
                                max(0.0,
                                    lam[g][r]
                                    + step * (vram_g[g][r] - K_g[g])))
        if maxviol <= 1.0:
            stagnant += 1
            if stagnant > patience:
                break
    rt = time.time() - t0
    return {"best_g": best["g"], "best_it": best["it"],
            "best_feas_cost": best_feas["cost"], "best_feas_it": best_feas["it"],
            "best_feas_lam": best_feas["lam"], "best_feas_mu": best_feas["mu"],
            "zU": zU, "n_hard": len(hard_rows),
            "record": record, "runtime_s": rt, "maxviol": maxviol,
            "converged": maxviol <= 1.0}


def _policy(inst, per_exp):
    # per_exp: {li: {e: (edp, states)}}; single-access experts are trivial
    pol = {}
    for li, layer in enumerate(inst.layers):
        d = {}
        for e in layer.state:
            edp, states = per_exp[li][e]
            inV, inP = edp.occupancy(states)
            d[e] = ([bool(b) for b in inV], [bool(b) for b in inP])
        for e in layer.single:
            v = [False] * layer.N
            p = [False] * layer.N
            r = layer.acc[e][0]
            v[r] = True
            p[r] = True
            d[e] = (v, p)
        pol[li] = d
    return pol


def policy_from_sub(inst, subs):
    per_exp = {}
    for li, layer in enumerate(inst.layers):
        per_exp[li] = {e: (subs[li].experts[e][0], subs[li].experts[e][2])
                       for e in layer.state}
    return _policy(inst, per_exp)


def policy_from_items(inst, items):
    per_exp = {li: {e: (items[li][e][0], items[li][e][1])
                    for e in inst.layers[li].state}
               for li in range(inst.n)}
    return _policy(inst, per_exp)


def repair(inst, regime, rho, subs, max_iters=20000):
    # greedy: at the worst violating row, repeatedly evict the occupant
    # with the smallest exact marginal (DP re-solve with the tier forbidden
    # over the covering interval) until that row is feasible. Eviction only
    # lowers tiers and forbids accumulate, so the process terminates; the
    # all-S policy is always feasible, so it cannot get stuck.
    N = inst.N
    reg = inst.reg[regime]
    K_g, K_ram = reg["K_g"], reg["K_ram"]
    sv = [l.single_row_counts() for l in inst.layers]
    # items[li][e] = [edp, states, val, forbids]; forbids accumulate across
    # evictions so a re-solve never undoes an earlier eviction
    items = {}
    occ = {}
    for li, layer in enumerate(inst.layers):
        items[li] = {}
        for e, (edp, val, states) in subs[li].experts.items():
            inV, inP = edp.occupancy(states)
            items[li][e] = [edp, list(states), val, {}]
            occ[(li, e)] = ([bool(x) for x in inV], [bool(x) for x in inP])
    vram = {g: [0.0] * N for g in inst.groups}
    ram = [0.0] * N
    for li, layer in enumerate(inst.layers):
        svl = sv[li]
        s = layer.size
        g = layer.group
        for r in range(N):
            vram[g][r] += s * svl[r]
            ram[r] += s * svl[r]
    for (li, e), (inV, inP) in occ.items():
        s = inst.layers[li].size
        g = inst.layers[li].group
        for r in range(N):
            if inV[r]:
                vram[g][r] += s
            if inP[r]:
                ram[r] += s
    n_evict = 0
    stuck = None
    feasible = False
    it = 0
    while it < max_iters:
        it += 1
        worst = None
        for g in inst.groups:
            for r in range(N):
                v = vram[g][r] - K_g[g]
                if v > 0 and (worst is None or v > worst[0]):
                    worst = (v, "v", g, r)
        for r in range(N):
            v = ram[r] - K_ram
            if v > 0 and (worst is None or v > worst[0]):
                worst = (v, "p", None, r)
        if worst is None:
            feasible = True
            break
        _, kind, g, r = worst
        while True:
            cur = (vram[g][r] - K_g[g]) if kind == "v" else (ram[r] - K_ram)
            if cur <= 0:
                break
            cand = None
            for li, layer in enumerate(inst.layers):
                if kind == "v" and layer.group != g:
                    continue
                for e in layer.state:
                    edp, states, val, forbids = items[li][e]
                    acc = edp.acc
                    i = None
                    for j in range(edp.m):
                        T = acc[j]
                        Tn = acc[j + 1] if j + 1 < edp.m else N
                        if T < r < Tn:
                            i = j
                            break
                    if i is None:
                        continue
                    oldInV, oldInP = occ[(li, e)]
                    if kind == "v" and not oldInV[r]:
                        continue
                    if kind == "p" and not oldInP[r]:
                        continue
                    forb = {V, B} if kind == "v" else {B, R}
                    nforb = dict(forbids)
                    nforb[i] = nforb.get(i, set()) | forb
                    v2, s2 = edp.solve(forbids=nforb)
                    if v2 is None:
                        continue
                    marg = v2 - val
                    if cand is None or marg < cand[0]:
                        cand = (marg, li, e, v2, s2, nforb)
            if cand is None:
                stuck = (kind, g, r)
                break
            _, li, e, v2, s2, nforb = cand
            edp = items[li][e][0]
            layer = inst.layers[li]
            oldInV, oldInP = occ[(li, e)]
            newInV, newInP = edp.occupancy(s2)
            s = layer.size
            gg = layer.group
            for rr in range(N):
                dv = (1 if newInV[rr] else 0) - (1 if oldInV[rr] else 0)
                dp = (1 if newInP[rr] else 0) - (1 if oldInP[rr] else 0)
                if dv:
                    vram[gg][rr] += s * dv
                if dp:
                    ram[rr] += s * dp
            items[li][e] = [edp, s2, v2, nforb]
            occ[(li, e)] = ([bool(x) for x in newInV],
                            [bool(x) for x in newInP])
            n_evict += 1
    if stuck is not None:
        return {"ok": False, "items": items, "iters": it,
                "n_evict": n_evict, "stuck": stuck}
    return {"ok": feasible, "items": items, "iters": it,
            "n_evict": n_evict, "stuck": stuck}
