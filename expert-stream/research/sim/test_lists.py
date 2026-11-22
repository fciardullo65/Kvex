# Self-test of the GroupCache doubly linked list: reseed (P3/P6/P7 path),
# fill from empty (P1 path), and random touch/fill sequences.
# Checks after each step: every slot reachable exactly once from the segment
# heads, prev/next symmetric, key/res consistent.
import numpy as np

import simulator as S


def integrity(c):
    seen = set()
    for seg in (0, 1):
        s = int(c.head[seg])
        while s >= 0:
            assert s not in seen, "slot %d in two segments" % s
            seen.add(s)
            p = int(c.prev[s])
            if p >= 0:
                assert int(c.next[p]) == s, "prev/next asymmetric at %d" % s
            else:
                assert int(c.head[seg]) == s, "head mismatch at %d" % s
            s = int(c.next[s])
        t = int(c.tail[seg])
        if t >= 0:
            assert int(c.next[t]) == -1, "tail/next mismatch"
            assert int(c.prev[t]) >= 0 or t == int(c.head[seg])
    assert len(seen) == c.n, "%d/%d slots reachable" % (len(seen), c.n)
    occ = 0
    for s in range(c.n):
        if int(c.key[s]) >= 0:
            occ += 1
    assert occ == c.occupied, "occupied mismatch %d vs %d" % (occ, c.occupied)
    for l in c.layers:
        for e in range(S.N_EXPERT):
            s = int(c.res[c.pos[l]][e])
            if s >= 0:
                assert int(c.key[s]) == l * S.N_EXPERT + e


def random_traffic(c, n_rows, seed):
    rng = np.random.default_rng(seed)
    ph = np.full(S.N_EXPERT, 1e-3) if c.eviction in ("m3", "belady") else None
    for row in range(1, n_rows + 1):
        for l in c.layers:
            picks = rng.choice(S.N_EXPERT, S.K_TOP, replace=False)
            sl = c.res[c.pos[l]]
            uniq = sorted(set(int(x) for x in picks))
            for e in uniq:
                if int(sl[e]) >= 0:
                    c.touch(int(sl[e]), row)
            exclude = set(uniq)
            for e in uniq:
                if int(sl[e]) < 0:
                    c.fill(l, e, row, ph, 0.01 if ph is not None else None,
                           lambda a, b, r: 1 << 60, exclude, False)
        if row % 25 == 0:
            integrity(c)
    integrity(c)


def main():
    for gi in range(len(S.GROUPS)):
        for ev in ("slru", "lru", "classlru", "m3", "belady"):
            # reseed path (P3/P6/P7): reset + full seed + traffic
            c = S.GroupCache(gi, ev)
            c.reset(0)
            for l in c.layers:
                for j in range(int(S.K_STATIC[l])):
                    c._place_free(l, j, 0)  # distinct experts per layer
            assert c.occupied == c.n
            integrity(c)
            random_traffic(c, 200, seed=gi * 10 + 1)
            print("group %d (%s) %s: reseed+traffic OK" % (gi, S.GROUPS[gi][0], ev))
            # fill-from-empty path (P1): fresh cache + traffic
            c = S.GroupCache(gi, ev)
            random_traffic(c, 300, seed=gi * 10 + 2)
            print("group %d (%s) %s: empty+traffic OK" % (gi, S.GROUPS[gi][0], ev))
    print("all list tests passed")


if __name__ == "__main__":
    main()
