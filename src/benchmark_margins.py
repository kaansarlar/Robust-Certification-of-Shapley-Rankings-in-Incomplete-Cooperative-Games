"""Paired screening and MILP comparison on bounded support-score games."""
import csv
import json
import sys
from pathlib import Path
from itertools import permutations
from time import perf_counter
import numpy as np
import scipy
from pairwise import bracket

from completion import solve, verification_tests


def run(out, seed=20261130, replicates=2):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    rows = []
    tol = 2e-7
    checks = verification_tests()
    for n in (3, 4, 5):
        N = 1 << n
        for coverage in (.25, .60):
            for regime in ('uniform', 'heterogeneous'):
                for rep in range(replicates):
                    measured = rng.choice(np.arange(1, N), round(coverage*(N-1)), replace=False)
                    observed = {int(s): float(rng.uniform(0, 1)) for s in measured}
                    observed[0] = .1 if rep % 2 else 0.
                    caps = {s: float(rng.uniform(.15, 1.)) if regime == 'heterogeneous' else 1. for s in range(N) if s not in observed}
                    l = np.array([observed.get(s, 0.) for s in range(N)])
                    u = np.array([observed[s] if s in observed else caps[s] for s in range(N)])
                    for i, j in permutations(range(n), 2):
                        t = perf_counter(); r = bracket(l, u, i, j); screen_s = perf_counter()-t
                        t = perf_counter(); e = solve(n, observed, 1., i, 'min', contrast=j, missing_upper=caps); milp_s = perf_counter()-t
                        L, H, m = r['lower_bound'], r['witness_margin'], e['value']
                        assert L <= m+tol and m <= H+tol, (n, i, j, L, m, H)
                        assert np.all(l <= r['witness_scores']) and np.all(r['witness_scores'] <= u)
                        cert = L > tol; excluded = H < -tol
                        assert not cert or m > 0
                        assert not excluded or m < 0
                        rows.append(dict(n=n, coverage=coverage, regime=regime, replicate=rep, i=i, j=j, lower=L, exact=m, upper=H, gap=H-L, closed=H-L <= tol, positive_certificate=cert, negative_witness=excluded, screen_seconds=screen_s, milp_seconds=milp_s))
    with (out/'margin_comparison.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    summary = dict(seed=seed, replicates=replicates, numpy=np.__version__, scipy=scipy.__version__, tolerance=tol, legacy_checks=checks, instances=12*replicates, pairs=len(rows), closed=sum(r['closed'] for r in rows), positive_certificates=sum(r['positive_certificate'] for r in rows), negative_witnesses=sum(r['negative_witness'] for r in rows), undecided=sum(not (r['positive_certificate'] or r['negative_witness'] or r['closed']) for r in rows), max_gap=max(r['gap'] for r in rows), median_screen_seconds=float(np.median([r['screen_seconds'] for r in rows])), median_milp_seconds=float(np.median([r['milp_seconds'] for r in rows])))
    (out/'margin_summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    run(sys.argv[1] if len(sys.argv)>1 else 'src/results')
