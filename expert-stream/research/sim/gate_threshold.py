# P11 gate threshold analysis across phi and c_ssd (investigation item 1).
#
# The admission rule, with the expert size b cancelled:
#   px - py > r * (1 - px + py),   r = (1-phi)*C_RAM/(phi*c_ssd)
# Minimum admissible px for a given py:
#   px_min(py) = py + r/(1+r)
# For each (phi, c_ssd) this prints px_min for a few py values and which
# ranks of the corrected per-layer p_x (p10_gate.json, train-calibrated)
# clear the bar with a cold victim (py=0).
import json

C_RAM = 12288.0
PHIS = (0.90, 0.95, 0.9833)
CSSDS = (35, 50, 100, 200, 470)

px = json.load(open(r"D:\AI\llama.cpp\expert-stream\research\sim\p10_gate.json"))[
    "by_rank_train"]

print("px (train, per-layer): " +
      " ".join("%.2f" % v for v in px[:12]))
print()
hdr = "%-9s %-8s %-8s" % ("phi", "c_ssd", "r=B/A")
for py in (0.0, 0.25, 0.5):
    hdr += "  px_min(py=%.2f)" % py
print(hdr)
for phi in PHIS:
    for c in CSSDS:
        r = (1.0 - phi) * C_RAM / (phi * c)
        line = "%-9.4f %-8d %-8.2f" % (phi, c, r)
        for py in (0.0, 0.25, 0.5):
            line += "   %10.3f" % (py + r / (1.0 + r))
        print(line)

print("\nRanks admissible with a cold victim (py=0), corrected p_x:")
print("%-9s %-8s %s" % ("phi", "c_ssd", "ranks with px > px_min"))
for phi in PHIS:
    for c in CSSDS:
        r = (1.0 - phi) * C_RAM / (phi * c)
        bar = r / (1.0 + r)
        ranks = [k for k, v in enumerate(px) if v > bar]
        print("%-9.4f %-8d %s" % (phi, c,
              ",".join(str(k) for k in ranks) if ranks else "- (closed)"))
