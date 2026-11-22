# E2 M1: joint CP-SAT formulation of the row-based problem, plus the
# per-layer subproblem at fixed prices (cross-validation of the custom DP)
# and the M2b group subproblem (group VRAM capacity kept, RAM dualized).
# Research only.
#
# Variables per state expert e of a layer, per row r:
#   x[r][e]: e in VRAM during row r
#   y[r][e]: page of e in RAM during row r
# Rules:
#   cold row 0 (e not accessed at 0): x = y = 0
#   access row r of e: x = 1; y = y_prev OR (1 - x_prev) (derived: the page
#     is present iff a pre-page persists or a fault loads one)
#   non-access row r: x <= x_prev, y <= y_prev
# Cost (per access row, pre = row r-1 or cold): fill = 1 - pre_x (bytes s),
# fault = (1 - pre_x)(1 - pre_y) (bytes rho * s); single-access experts are
# a constant (1 + rho) * s each (plus their price terms in subproblems).
# Capacity (per row r): per group g, s_l * (sum_state x + single accessed)
# <= K_g; globally s_l * (sum_state y + single accessed) <= K_ram.
import time

from ortools.sat.python import cp_model


def _layer_grids(m, layer):
    x = {}
    y = {}
    for e in layer.state:
        x[e] = [m.NewBoolVar("x_%d_%d_%d" % (layer.layer, e, r))
                for r in range(layer.N)]
        y[e] = [m.NewBoolVar("y_%d_%d_%d" % (layer.layer, e, r))
                for r in range(layer.N)]
    return x, y


def _layer_rules(m, layer, x, y):
    # canonical rules + access cost variables; returns (cost_terms, n_first)
    # cost_terms: (fv, g, size); n_first: state experts accessed at row 0
    # (constant cost (1 + rho) * s, no variables at cold pre-state)
    N = layer.N
    s = layer.size
    cost = []
    n_first = 0
    for e in layer.state:
        rows = layer.acc[e]
        accessed = set(rows)
        for r in rows:
            if r == 0:
                n_first += 1
                m.Add(x[e][0] == 1)
                m.Add(y[e][0] == 1)
                continue
            pre_v = x[e][r - 1]
            pre_y = y[e][r - 1]
            m.Add(x[e][r] == 1)
            m.Add(y[e][r] >= pre_y)
            m.Add(y[e][r] >= 1 - pre_v)
            m.Add(y[e][r] <= pre_y + 1 - pre_v)
            fv = m.NewBoolVar("fv_%d_%d_%d" % (layer.layer, e, r))
            m.Add(fv + pre_v == 1)
            g = m.NewBoolVar("g_%d_%d_%d" % (layer.layer, e, r))
            m.AddBoolOr([pre_v, pre_y, g])
            m.AddImplication(g, pre_v.Not())
            m.AddImplication(g, pre_y.Not())
            cost.append((fv, g))
        if 0 not in accessed:
            m.Add(x[e][0] == 0)
            m.Add(y[e][0] == 0)
        for r in range(1, N):
            if r not in accessed:
                m.Add(x[e][r] <= x[e][r - 1])
                m.Add(y[e][r] <= y[e][r - 1])
    return cost, n_first


def _single_consts(inst):
    # per row: VRAM bytes of single-access experts per group, RAM bytes all
    out = {g: [0] * inst.N for g in inst.groups}
    ram = [0] * inst.N
    for layer in inst.layers:
        sv = layer.single_row_counts()
        for r in range(inst.N):
            out[layer.group][r] += sv[r] * layer.size
            ram[r] += sv[r] * layer.size
    return out, ram


def _solve(m, time_limit):
    s = cp_model.CpSolver()
    s.parameters.max_time_in_seconds = time_limit
    t0 = time.time()
    status = s.Solve(m)
    rt = time.time() - t0
    return s, status, rt


def build_joint(inst, regime, rho, time_limit=120.0, hints=None, nogood=None):
    # nogood: a previous optimal policy {li: {e: (v_list, p_list)}}; a cut is
    # added so the new solution differs in at least one x or y variable
    # (requirement 9: enumerate distinct optimal policies).
    assert abs(rho - round(rho)) < 1e-9, "CP-SAT needs integral rho"
    rho = int(round(rho))
    m = cp_model.CpModel()
    N = inst.N
    reg = inst.reg[regime]
    K_g, K_ram = reg["K_g"], reg["K_ram"]
    grids = []
    obj = []
    consts = 0
    for li, layer in enumerate(inst.layers):
        x, y = _layer_grids(m, layer)
        cost, n_first = _layer_rules(m, layer, x, y)
        grids.append((li, layer, x, y))
        for fv, g in cost:
            obj.append(fv * layer.size)
            obj.append(g * rho * layer.size)
        consts += n_first * (1 + rho) * layer.size
        consts += (1 + rho) * layer.size * len(layer.single)
    sconst_v, sconst_ram = _single_consts(inst)
    for r in range(N):
        for gi in inst.groups:
            vt = []
            for li, layer, x, y in grids:
                if layer.group != gi:
                    continue
                for e in layer.state:
                    vt.append(layer.size * x[e][r])
            m.Add(sum(vt) + sconst_v[gi][r] <= K_g[gi])
        m.Add(sum(layer.size * y[e][r]
                  for li, layer, x, y in grids for e in layer.state)
              + sconst_ram[r] <= K_ram)
    m.Minimize(sum(obj) + consts)
    if hints:
        for li, layer, x, y in grids:
            for e, (vl, pl) in hints.get(li, {}).items():
                if e not in x:
                    continue
                for r in range(N):
                    m.AddHint(x[e][r], 1 if vl[r] else 0)
                    m.AddHint(y[e][r], 1 if pl[r] else 0)
    if nogood:
        lits = []
        for li, layer, x, y in grids:
            for e, (vl, pl) in nogood.get(li, {}).items():
                if e not in x:
                    continue
                for r in range(N):
                    lits.append(x[e][r].Not() if vl[r] else x[e][r])
                    lits.append(y[e][r].Not() if pl[r] else y[e][r])
        m.AddBoolOr(lits)
    s, status, rt = _solve(m, time_limit)
    st = s.StatusName(status)
    out = {"status": st, "runtime_s": rt, "consts": consts}
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        out.update(cost=None, P=None, Q=None, states=None,
                   bound=s.BestObjectiveBound())
        return out
    out["cost"] = s.ObjectiveValue()
    P = Q = 0
    states = {}
    for li, layer, x, y in grids:
        d = {}
        for e in layer.state:
            d[e] = ([bool(s.Value(v)) for v in x[e]],
                    [bool(s.Value(v)) for v in y[e]])
        states[li] = d
        for e in layer.state:
            for r in layer.acc[e]:
                pre_v = d[e][0][r - 1] if r > 0 else False
                pre_y = d[e][1][r - 1] if r > 0 else False
                if not pre_v:
                    P += layer.size
                if not pre_v and not pre_y:
                    Q += layer.size
    out.update(P=P, Q=Q, states=states)
    return out


def subproblem(layer, lam, mu, rho, time_limit=120.0):
    # per-layer Lagrangian minimum at fixed integer prices (no capacity);
    # for cross-validation against the DP (dp2.LayerSub.value). lam/mu:
    # integer price per row, length N.
    assert all(abs(v - round(v)) < 1e-9 for v in list(lam) + list(mu))
    rho = int(round(rho))
    m = cp_model.CpModel()
    N = layer.N
    x, y = _layer_grids(m, layer)
    cost, n_first = _layer_rules(m, layer, x, y)
    obj = []
    for fv, g in cost:
        obj.append(fv * layer.size)
        obj.append(g * rho * layer.size)
    for e in layer.state:
        for r in range(N):
            if lam[r]:
                obj.append(int(lam[r]) * layer.size * x[e][r])
            if mu[r]:
                obj.append(int(mu[r]) * layer.size * y[e][r])
    m.Minimize(sum(obj) + n_first * (1 + rho) * layer.size)
    s, status, rt = _solve(m, time_limit)
    st = s.StatusName(status)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return {"status": st, "runtime_s": rt, "value": None,
                "bound": s.BestObjectiveBound()}
    return {"status": st, "runtime_s": rt, "value": s.ObjectiveValue()}


def group_subproblem(inst, gi, regime, mu, rho, time_limit=120.0,
                     lam=None, hard_rows=None):
    # M2b: the layers of group gi; the group VRAM capacity is kept as a hard
    # constraint, the global RAM is dualized with integer per-row prices mu.
    # Partial Lagrangian (requirement 2): with lam (integer VRAM price per
    # row) and hard_rows (set of rows), the rows in hard_rows keep the VRAM
    # constraint hard, the other rows are priced with lam. lam None = all
    # rows hard (plain M2b).
    # Returns the min value and the per-row RAM and VRAM occupancy
    # (state + single) of the group, used by the caller for the subgradient
    # and the dual.
    assert all(abs(v - round(v)) < 1e-9 for v in mu)
    if lam is not None:
        assert all(abs(v - round(v)) < 1e-9 for v in lam)
        hard_rows = set(hard_rows)
    rho = int(round(rho))
    m = cp_model.CpModel()
    N = inst.N
    K_g = inst.reg[regime]["K_g"][gi]
    grids = []
    obj = []
    consts = 0
    for li, layer in enumerate(inst.layers):
        if layer.group != gi:
            continue
        x, y = _layer_grids(m, layer)
        cost, n_first = _layer_rules(m, layer, x, y)
        grids.append((li, layer, x, y))
        for fv, g in cost:
            obj.append(fv * layer.size)
            obj.append(g * rho * layer.size)
        consts += (n_first + len(layer.single)) * (1 + rho) * layer.size
    sconst_v, _ = _single_consts(inst)
    # per-row single-access RAM of this group's layers only
    sram = [0] * N
    for li, layer in enumerate(inst.layers):
        if layer.group != gi:
            continue
        sv = layer.single_row_counts()
        for r in range(N):
            sram[r] += sv[r] * layer.size
    vram_occ = [sconst_v[gi][r] for r in range(N)]
    for r in range(N):
        vt = []
        yt = []
        for li, layer, x, y in grids:
            for e in layer.state:
                vt.append(layer.size * x[e][r])
                yt.append(layer.size * y[e][r])
        if lam is None or r in hard_rows:
            m.Add(sum(vt) + sconst_v[gi][r] <= K_g)
        else:
            # priced row: the -K_g constant is kept inside the objective so
            # the group value is the exact partial-Lagrangian minimum
            if lam[r]:
                obj.append(int(lam[r]) * (sum(vt) + sconst_v[gi][r] - K_g))
        if mu[r]:
            obj.append(int(mu[r]) * (sum(yt) + sram[r]))
    m.Minimize(sum(obj) + consts)
    s, status, rt = _solve(m, time_limit)
    st = s.StatusName(status)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return {"status": st, "runtime_s": rt, "value": None,
                "bound": s.BestObjectiveBound(), "ram_occ": None,
                "vram_occ": None}
    ram_occ = [sram[r] for r in range(N)]
    states = {}
    for li, layer, x, y in grids:
        d = {}
        for e in layer.state:
            d[e] = ([bool(s.Value(v)) for v in x[e]],
                    [bool(s.Value(v)) for v in y[e]])
        states[li] = d
        for r in range(N):
            for e in layer.state:
                if s.Value(y[e][r]):
                    ram_occ[r] += layer.size
                if s.Value(x[e][r]):
                    vram_occ[r] += layer.size
    # bound: valid lower bound even if the solve stopped at FEASIBLE
    return {"status": st, "runtime_s": rt, "value": s.ObjectiveValue(),
            "bound": s.BestObjectiveBound(), "ram_occ": ram_occ,
            "vram_occ": vram_occ, "states": states}
