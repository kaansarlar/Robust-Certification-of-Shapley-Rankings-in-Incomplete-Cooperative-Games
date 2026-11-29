"""Independent checks of pairwise bounds against permutation allocation."""
from itertools import permutations, product
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from pairwise import bracket, necessary_leader_screen


def allocation(q):
    n = len(q).bit_length()-1
    v = [max(q[t] for t in range(len(q)) if t & s == t)
         for s in range(len(q))]
    p = np.zeros(n)
    orders = list(permutations(range(n)))
    for order in orders:
        s = 0
        for k in order:
            t = s | (1 << k)
            p[k] += v[t] - v[s]
            s = t
    return p / len(orders)


class CertificateTests(unittest.TestCase):
    def test_random_grid(self):
        rng = np.random.default_rng(20261130)
        for n, count in [(2, 20), (3, 30), (4, 10)]:
            for _ in range(count):
                l = rng.integers(0, 4, 1 << n)/3
                u = l.copy()
                for k in rng.choice(np.arange(1, 1 << n),
                                    min(4, (1 << n)-1), replace=False):
                    u[k] = 1.
                grids = [sorted({float(a), float(b), *[float(x)
                         for x in np.r_[l, u] if a <= x <= b]})
                         for a, b in zip(l, u)]
                phis = np.array([allocation(q) for q in product(*grids)])
                for i, j in permutations(range(n), 2):
                    r = bracket(l, u, i, j)
                    exact = min(phis[:, i] - phis[:, j])
                    self.assertLessEqual(r["lower_bound"], exact+1e-12)
                    self.assertLessEqual(exact, r["witness_margin"]+1e-12)
                    q = r["witness_scores"]
                    self.assertTrue(np.all(l <= q) and np.all(q <= u))
                    p = allocation(q)
                    self.assertAlmostEqual(p[i]-p[j], r["witness_margin"])
                    if abs(r["gap"]) < 1e-12:
                        self.assertAlmostEqual(exact, r["lower_bound"])

    def test_full_coverage_and_dominance(self):
        q = np.array([0., .8, .1, .7, .2, .4, .3, .9])
        p = allocation(q)
        for i, j in permutations(range(3), 2):
            r = bracket(q, q, i, j)
            self.assertAlmostEqual(r["lower_bound"], p[i]-p[j])
            self.assertAlmostEqual(r["gap"], 0.)
        l = np.array([0., .8, 0., 0., 0., 0., 0., 0.])
        u = np.array([0., .8, .3, 1., .3, 1., .3, 1.])
        self.assertEqual(necessary_leader_screen(l, u)["certified"], [0])

    def test_legacy_milp(self):
        path = Path(__file__).resolve().parents[1]/"src"
        sys.path.insert(0, str(path))
        from completion import solve
        observed = {0: .1, 1: .6, 3: .4, 7: .9}
        l = np.array([observed.get(k, 0.) for k in range(8)])
        u = np.array([observed.get(k, 1.) for k in range(8)])
        for i, j in permutations(range(3), 2):
            r = bracket(l, u, i, j)
            exact = solve(3, observed, 1., i, "min", contrast=j)["value"]
            self.assertLessEqual(r["lower_bound"], exact+2e-7)
            self.assertLessEqual(exact, r["witness_margin"]+2e-7)

    def test_nonzero_relaxation_gap(self):
        l = np.zeros(16)
        l[[1, 2]] = .1
        l[[5, 10]] = .8
        l[[6, 9]] = .2
        u = l.copy()
        u[[4, 8]] = 1.
        r = bracket(l, u, 0, 1)
        self.assertAlmostEqual(r["lower_bound"], -.1)
        self.assertAlmostEqual(r["witness_margin"], 0.)
        self.assertAlmostEqual(r["gap"], .1)
        values = []
        for a, b in product([0., .1, .2, .8, 1.], repeat=2):
            q = l.copy()
            q[4], q[8] = a, b
            p = allocation(q)
            values.append(p[0] - p[1])
        self.assertAlmostEqual(min(values), -.1)


if __name__ == "__main__":
    unittest.main()
