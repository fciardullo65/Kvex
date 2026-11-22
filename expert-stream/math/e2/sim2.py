# Independent feasibility and cost verifier for E2 policies (row-based).
# Research only.
#
# A policy maps each layer to, for every local expert id, two row-length
# boolean lists (v, p): v[r] = expert in VRAM during row r, p[r] = page in
# RAM during row r. The verifier re-derives everything from scratch with no
# shared code against the optimizers:
#   - canonical invariants: cold start, accessed expert in VRAM at its rows,
#     page present exactly when a fault or a pre-page makes it so at access
#     rows, no tier entry without an access
#   - hard capacities: per row, per group VRAM and global RAM
#   - cost: P (fill bytes), Q (SSD fault bytes) from per-row pre-states
class Violation(Exception):
    pass


def verify(inst, policy, regime, rho):
    # policy: {layer_index: {expert: (v_list, p_list)}}
    N = inst.N
    reg = inst.reg[regime]
    K_g = reg["K_g"]
    K_ram = reg["K_ram"]
    P = 0.0
    Q = 0.0
    for li, layer in enumerate(inst.layers):
        pol = policy[li]
        acc_rows = [set(layer.demand[r]) for r in range(N)]
        for e in range(layer.K):
            if e not in pol:
                raise Violation("L%d expert %d missing" % (layer.layer, e))
            v, p = pol[e]
            for r in range(N):
                pre_v = v[r - 1] if r > 0 else False
                pre_p = p[r - 1] if r > 0 else False
                acc = e in acc_rows[r]
                if acc:
                    if not v[r]:
                        raise Violation(
                            "L%d e%d r%d: accessed, not in VRAM"
                            % (layer.layer, e, r))
                    want_p = pre_p or (not pre_v)
                    if p[r] != want_p:
                        raise Violation(
                            "L%d e%d r%d: page %d, want %d"
                            % (layer.layer, e, r, p[r], want_p))
                    if not pre_v:
                        P += layer.size
                    if not pre_v and not pre_p:
                        Q += layer.size
                else:
                    if v[r] and not pre_v:
                        raise Violation(
                            "L%d e%d r%d: VRAM entry without access"
                            % (layer.layer, e, r))
                    if p[r] and not pre_p:
                        raise Violation(
                            "L%d e%d r%d: page entry without access"
                            % (layer.layer, e, r))
    # hard capacities
    worst = {"vram": 0.0, "ram": 0.0}
    for r in range(N):
        ram = 0
        for gi in inst.groups:
            vram = 0
            for li, layer in enumerate(inst.layers):
                if layer.group != gi:
                    continue
                pol = policy[li]
                for e in range(layer.K):
                    v, p = pol[e]
                    if v[r]:
                        vram += layer.size
                    if p[r]:
                        ram += layer.size
            if vram > K_g[gi]:
                raise Violation(
                    "r%d g%d: VRAM %d > %d" % (r, gi, vram, K_g[gi]))
            worst["vram"] = max(worst["vram"], vram / K_g[gi])
        if ram > K_ram:
            raise Violation("r%d: RAM %d > %d" % (r, ram, K_ram))
        worst["ram"] = max(worst["ram"], ram / K_ram)
    return {"P": P, "Q": Q, "cost": P + rho * Q, "worst": worst}
