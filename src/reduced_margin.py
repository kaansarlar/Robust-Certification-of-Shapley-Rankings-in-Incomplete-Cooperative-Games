"""Finite-knot branch and bound for one worst-case Shapley contrast."""
from heapq import heappop, heappush
from itertools import count
from math import comb
import numpy as np
from pairwise import envelope, bracket


def solve_pair(lower, upper, i, j, max_splits=10000, tol=1e-10):
    """Return a feasible witness and a lower bound, even at the split limit.

    Independent box constraints only. The reported interval is numerical,
    not a directed-rounding interval. No claim of polynomial complexity.
    """
    root = bracket(lower, upper, i, j)
    if not isinstance(max_splits, int) or max_splits < 0 or not np.isfinite(tol) or tol < 0:
        raise ValueError('Invalid split budget or tolerance.')
    l, u = np.asarray(lower, float), np.asarray(upper, float)
    n = len(l).bit_length()-1
    bi, bj = 1 << i, 1 << j
    ids = np.arange(len(l))
    neutral = ids[(ids & (bi | bj)) == 0]
    a, b = envelope(l[neutral | bi]), envelope(u[neutral | bj])
    w = np.array([1 / ((n-1)*comb(n-2, int(s).bit_count())) for s in neutral])
    knots = np.unique(np.r_[l[neutral], u[neutral], a, b])
    lo, hi = np.searchsorted(knots, l[neutral]), np.searchsorted(knots, u[neutral])
    best, witness = root['witness_margin'], root['witness_scores'][neutral].copy()
    queue, serial = [], count()
    discarded = np.inf

    def evaluate(x, y):
        nonlocal best, witness, discarded
        c, d = envelope(knots[x]), envelope(knots[y])
        f = np.maximum(a, c)-np.maximum(b, c)
        g = np.maximum(a, d)-np.maximum(b, d)
        bound = float(w @ np.minimum(f, g))
        for value, z in ((float(w @ f), x), (float(w @ g), y)):
            if value < best:
                best, witness = value, knots[z].copy()
        if bound >= best-tol:
            discarded = min(discarded, bound)
        else:
            heappush(queue, (bound, next(serial), x, y))

    evaluate(lo, hi)
    splits = 0
    while queue and splits < max_splits:
        bound, _, x, y = heappop(queue)
        if bound >= best-tol:
            discarded = min(discarded, bound)
            continue
        free = np.flatnonzero(x < y)
        if not len(free):
            discarded = min(discarded, bound)
            continue
        # Split the widest remaining interval; break ties by mask order.
        k = free[np.argmax(knots[y[free]]-knots[x[free]])]
        mid = (int(x[k])+int(y[k]))//2
        left, right = y.copy(), x.copy()
        left[k], right[k] = mid, mid+1
        evaluate(x, left)
        evaluate(right, y)
        splits += 1
    q = l.copy()
    q[((ids & bj) != 0) & ((ids & bi) == 0)] = u[((ids & bj) != 0) & ((ids & bi) == 0)]
    q[neutral] = witness
    low = min(best, discarded, queue[0][0] if queue else np.inf)
    return dict(lower_bound=float(low), witness_margin=float(best), witness_scores=q,
                gap=float(best-low), resolved=bool(best-low <= tol), splits=splits,
                pending=len(queue), knots=len(knots))
