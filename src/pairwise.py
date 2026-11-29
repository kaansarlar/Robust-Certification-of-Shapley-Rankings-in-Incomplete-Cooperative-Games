"""Pairwise Shapley certificates for independent support-score intervals."""
from math import comb
import numpy as np


def envelope(x):
    v = np.array(x, dtype=float, copy=True)
    n = len(v).bit_length() - 1
    for k in range(n):
        b = 1 << k
        a = v.reshape(-1, 2*b)
        np.maximum(a[:, :b], a[:, b:], out=a[:, b:])
    return v


def bracket(lower, upper, i, j):
    """Bracket the minimum of phi_i - phi_j, with feasible endpoint witnesses.

    Return a rigorous algebraic lower bound (up to floating-point error)
    and a feasible upper bound on the minimum. Independent score intervals
    are required; no claim is made for additional coupled constraints.
    """
    l, u = np.asarray(lower, float), np.asarray(upper, float)
    if l.ndim != 1 or l.shape != u.shape or len(l) < 4:
        raise ValueError("Expected equal binary support tables for n >= 2.")
    n = len(l).bit_length() - 1
    if (1 << n != len(l) or not np.isfinite(l).all()
            or not np.isfinite(u).all() or np.any(l < 0)
            or np.any(l > u) or l[0] != u[0]):
        raise ValueError("Invalid score intervals or unfixed baseline.")
    if not (0 <= i < n and 0 <= j < n and i != j):
        raise ValueError("Invalid player pair.")
    bi, bj = 1 << i, 1 << j
    ids = np.arange(len(l))
    neutral = ids[(ids & (bi | bj)) == 0]
    exclusive_i = ((ids & bi) != 0) & ((ids & bj) == 0)
    exclusive_j = ((ids & bj) != 0) & ((ids & bi) == 0)
    qlo = l.copy()
    qlo[exclusive_j] = u[exclusive_j]
    qhi = qlo.copy()
    qhi[neutral] = u[neutral]
    vl, vh = envelope(qlo), envelope(qhi)
    w = np.array([1 / ((n-1)*comb(n-2, int(s).bit_count()))
                  for s in neutral])
    dl = vl[neutral | bi] - vl[neutral | bj]
    dh = vh[neutral | bi] - vh[neutral | bj]
    bound = float(w @ np.minimum(dl, dh))
    a, b = float(w @ dl), float(w @ dh)
    witness = qlo if a <= b else qhi
    return {"lower_bound": bound, "witness_margin": min(a, b),
            "witness_scores": witness, "gap": min(a, b)-bound}


def necessary_leader_screen(lower, upper, tolerance=1e-9):
    """Return sound sufficient certificates; unresolved pairs need exact solves."""
    n = len(lower).bit_length() - 1
    if tolerance < 0:
        raise ValueError("Tolerance must be nonnegative.")
    rows = {(i, j): bracket(lower, upper, i, j)
            for i in range(n) for j in range(n) if i != j}
    certified = [i for i in range(n)
                 if all(rows[i, j]["lower_bound"] > tolerance
                        for j in range(n) if i != j)]
    excluded = [i for i in range(n)
                if any(rows[i, j]["witness_margin"] < -tolerance
                       for j in range(n) if i != j)]
    return {"certified": certified, "excluded": excluded,
            "pairs": rows}
