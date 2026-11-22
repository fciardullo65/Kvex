# Debug: regime B L4 - compare repair occupancy vs verifier at r32 g1
import dual2
import model2

inst = model2.build(4)
rho = 317
m = dual2.run_m2a(inst, "B", rho, variant="td", max_iter=600)
print("best_g=%.0f best_it=%d iters=%d maxviol_end=%.0f"
      % (m["best_g"], m["best_it"], len(m["record"]), m["maxviol"]))
rep = dual2.repair(inst, "B", rho, m["subs"])
print("repair ok=%s iters=%d n_evict=%d stuck=%s"
      % (rep["ok"], rep["iters"], rep["n_evict"], rep["stuck"]))
N = inst.N
layer = inst.layers[1]  # L2, group 1
r = 32
kept = 0
for e in layer.state:
    edp, states, val = rep["items"][1][e]
    inV, inP = edp.occupancy(states)
    if inV[r]:
        kept += 1
svl = layer.single_row_counts()
print("L2 r%d: kept_v=%d single=%d total=%d K=%d"
      % (r, kept, svl[r], kept + svl[r],
         inst.reg["B"]["K_g"][1] / layer.size))
# what does the repair itself compute at the end?
import dual2 as D
items = rep["items"]
vram = {g: [0.0] * N for g in inst.groups}
ram = [0.0] * N
sv = [l.single_row_counts() for l in inst.layers]
for li, lyr in enumerate(inst.layers):
    inVc = [0] * N
    inPc = [0] * N
    for e in lyr.state:
        edp, states, val = items[li][e]
        a, b = edp.occupancy(states)
        for t in range(N):
            if a[t]:
                inVc[t] += 1
            if b[t]:
                inPc[t] += 1
    svl2 = sv[li]
    for rr in range(N):
        vram[lyr.group][rr] += lyr.size * (inVc[rr] + svl2[rr])
        ram[rr] += lyr.size * (inPc[rr] + svl2[rr])
K_g = inst.reg["B"]["K_g"]
K_ram = inst.reg["B"]["K_ram"]
bad = []
for g in inst.groups:
    for rr in range(N):
        if vram[g][rr] > K_g[g]:
            bad.append(("v", g, rr, vram[g][rr], K_g[g]))
for rr in range(N):
    if ram[rr] > K_ram:
        bad.append(("p", None, rr, ram[rr], K_ram))
print("repair accounting violations:", bad[:10], "count=%d" % len(bad))
# per-expert v at r32 in L2: which experts
pol = dual2.policy_from_items(inst, items)
vl = [e for e in range(layer.K) if pol[1][e][0][r]]
print("verifier v count at r%d: %d" % (r, len(vl)))
keptl = [e for e in layer.state if pol[1][e][0][r]]
singl = [e for e in layer.single if pol[1][e][0][r]]
print("state kept=%d single=%d" % (len(keptl), len(singl)))
