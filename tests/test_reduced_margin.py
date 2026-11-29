"""Independent validation of reduced worst-case contrast optimization."""
import json
import sys
from itertools import permutations, product
from pathlib import Path
from time import perf_counter
import numpy as np
import scipy
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from completion import solve, weights, envelope as full_envelope
from pairwise import bracket
from reduced_margin import solve_pair


def run():
    rng = np.random.default_rng(20261201)
    records = []
    eps = 2e-7
    for n in (3, 4, 5):
        N = 1 << n
        W = weights(n)
        for rep in range(8):
            observed = {0: .1 if rep % 2 else 0.}
            for s in rng.choice(np.arange(1, N), size=round((.25 if rep < 4 else .6)*(N-1)), replace=False):
                observed[int(s)] = float(rng.uniform())
            caps = {s: (float(rng.uniform(.15, 1.)) if rep % 2 else 1.) for s in range(N) if s not in observed}
            l = np.array([observed.get(s, 0.) for s in range(N)])
            u = np.array([observed[s] if s in observed else caps[s] for s in range(N)])
            for i, j in permutations(range(n), 2):
                t = perf_counter(); r = solve_pair(l, u, i, j); reduced_time = perf_counter()-t
                t = perf_counter(); m = solve(n, observed, 1., i, 'min', contrast=j, missing_upper=caps)['value']; milp_time = perf_counter()-t
                assert r['resolved'] and abs(r['witness_margin']-m) <= eps, (n, rep, i, j, r, m)
                assert r['lower_bound'] <= m+eps <= r['witness_margin']+2*eps
                q = r['witness_scores']
                assert np.all(l <= q) and np.all(q <= u)
                assert abs((W[i]-W[j]) @ full_envelope(q)-r['witness_margin']) <= eps
                r0 = solve_pair(l, u, i, j, max_splits=0)
                assert r0['lower_bound'] <= m+eps and m <= r0['witness_margin']+eps
                records.append((n, rep, r['splits'], r['gap'], r0['gap'], reduced_time, milp_time, abs(r['witness_margin']-m)))
    # Deliberately mixed neutral effects, rather than only random boxes.
    l = np.zeros(16); l[[1,2]] = .1; l[[5,10]] = .8; l[[6,9]] = .2
    u = l.copy(); u[[4,8]] = 1.
    r = solve_pair(l,u,0,1)
    assert r['resolved'] and abs(r['witness_margin']+.1)<eps and r['splits']>0
    # Independent exhaustive grid with positive lower bounds on missing scores.
    count = 0
    for _ in range(24):
        l = rng.integers(0,4,16)/3; u = l.copy()
        for k in rng.choice(np.arange(1,16),4,replace=False):
            u[k] = 1.
        grid = [sorted(set([a,b]+[z for z in np.r_[l,u] if a<=z<=b])) for a,b in zip(l,u)]
        vals = np.array([weights(4) @ full_envelope(q) for q in product(*grid)])
        for i,j in permutations(range(4),2):
            r = solve_pair(l,u,i,j)
            assert r['resolved'] and abs(r['witness_margin']-min(vals[:,i]-vals[:,j]))<eps
            count += 1
    a=np.array(records)
    summary = dict(seed=20261201,numpy=np.__version__,scipy=scipy.__version__,milp_instances=24,
                   milp_pairs=len(records),independent_grid_pairs=count,
                   max_abs_milp_difference=float(a[:,7].max()),max_certified_gap=float(a[:,3].max()),
                   initially_open=int(np.sum(a[:,4]>1e-10)),pairs_requiring_splits=int(np.sum(a[:,2]>0)),
                   maximum_splits=int(a[:,2].max()),median_reduced_seconds=float(np.median(a[:,5])),
                   median_milp_seconds=float(np.median(a[:,6])),constructed_margin=-.1)
    print(json.dumps(summary,indent=2))
    out = Path(__file__).resolve().parent/'results'
    out.mkdir(exist_ok=True)
    (out/'reduced_validation.json').write_text(json.dumps(summary,indent=2)+'\n')


if __name__ == '__main__':
    run()
