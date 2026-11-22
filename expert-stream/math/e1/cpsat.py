# E1 M1: CP-SAT formulation of the 3-tier toy model (model.py).
# Research only.
#
# Variables (post-state of token t, t = 0..N-1; cold pre-state x[-1] = y[-1] = 0):
#   x[t, e]  : expert e resident in VRAM after t
#   y[t, e]  : expert e resident in RAM (page) after t
#   fv[t, e] : e enters VRAM at t   (implies a fill, cost s_e)
#   g[t, e]  : e is faulted from SSD at t (cost rho * s_e); charged whenever
#              e leaves SSD, whether it lands in VRAM, RAM, or both
# Cost: sum_{t,e} ( fv[t, e] * s_e + g[t, e] * rho * s_e )  = P + rho * Q.
# Canonical (default): x[t, e] <= x[t-1, e] and y[t, e] <= y[t-1, e] for
# e != demand[t] (no early entries). Unrestricted: those constraints dropped.
import time

from ortools.sat.python import cp_model


def cpsat(inst, rho, canonical=True, time_limit=60.0, hints_states=None):
    # hints_states: per-token (v, r) masks from another (nearby) instance
    # solution; used as CP-SAT hints to speed up the proof.
    assert abs(rho - round(rho)) < 1e-9, "CP-SAT needs integral rho"
    m = cp_model.CpModel()
    N, K = inst.N, inst.K
    x = [[m.NewBoolVar("x_%d_%d" % (t, e)) for e in range(K)] for t in range(N)]
    y = [[m.NewBoolVar("y_%d_%d" % (t, e)) for e in range(K)] for t in range(N)]
    fv = [[m.NewBoolVar("fv_%d_%d" % (t, e)) for e in range(K)]
          for t in range(N)]
    g = [[m.NewBoolVar("g_%d_%d" % (t, e)) for e in range(K)] for t in range(N)]

    if hints_states is not None:
        for t in range(N):
            v, r = hints_states[t]
            for e in range(K):
                if (v >> e) & 1:
                    m.AddHint(x[t][e], 1)
                if (r >> e) & 1:
                    m.AddHint(y[t][e], 1)

    for t in range(N):
        m.Add(sum(int(inst.sizes[e]) * x[t][e] for e in range(K)) <= int(inst.C_V))
        m.Add(sum(int(inst.sizes[e]) * y[t][e] for e in range(K)) <= int(inst.C_R))
        e = inst.demand[t]
        m.Add(x[t][e] == 1)  # accessed expert ends the token in VRAM

    cost = []
    for t in range(N):
        for e in range(K):
            x_prev = x[t - 1][e] if t > 0 else 0
            y_prev = y[t - 1][e] if t > 0 else 0
            # fv = 1 iff x_t = 1 and x_{t-1} = 0
            m.Add(fv[t][e] >= x[t][e] - x_prev)
            m.Add(fv[t][e] <= x[t][e])
            m.Add(fv[t][e] <= 1 - x_prev)
            # g: fault required when e enters VRAM from non-RAM, or enters RAM
            m.Add(g[t][e] + y_prev >= fv[t][e])
            yent = m.NewBoolVar("ye_%d_%d" % (t, e))
            m.Add(yent >= y[t][e] - y_prev)
            m.Add(yent <= y[t][e])
            m.Add(yent <= 1 - y_prev)
            m.Add(g[t][e] >= yent)
            m.Add(g[t][e] <= fv[t][e] + yent)
            cost.append(fv[t][e] * int(inst.sizes[e]))
            cost.append(g[t][e] * int(round(rho)) * int(inst.sizes[e]))
            if canonical and e != inst.demand[t]:
                m.Add(x[t][e] <= x_prev)
                m.Add(y[t][e] <= y_prev)

    m.Minimize(sum(cost))
    s = cp_model.CpSolver()
    s.parameters.max_time_in_seconds = time_limit
    t0 = time.time()
    status = s.Solve(m)
    rt = time.time() - t0
    st = s.StatusName(status)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return {"status": st, "runtime_s": rt, "cost": None, "P": None,
                "Q": None, "states": None, "bound": s.BestObjectiveBound()}
    # extract
    states = []
    P = 0.0
    Q = 0.0
    for t in range(N):
        v = 0
        r = 0
        for e in range(K):
            if s.Value(x[t][e]):
                v |= 1 << e
            if s.Value(y[t][e]):
                r |= 1 << e
            if s.Value(fv[t][e]):
                P += inst.sizes[e]
            if s.Value(g[t][e]):
                Q += inst.sizes[e]
        states.append((v, r))
    return {
        "status": st,
        "runtime_s": rt,
        "cost": s.ObjectiveValue(),
        "P": P,
        "Q": Q,
        "states": states,
        "bound": s.BestObjectiveBound(),
    }
