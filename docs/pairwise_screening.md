# Pairwise screening of robust Shapley margins

Working mathematical supplement for the next manuscript revision. This is not a release or a claim of completed validation.

## Model and proposition

Let N contain n >= 2 players. Independent score intervals l_T <= q_T <= u_T are specified for each exact support T, with the empty-support score fixed. The access game is v_q(S) = max_{T subset S} q_T. Subtracting the empty baseline if desired does not change Shapley allocations.

For distinct i,j, grouping the terms of the Shapley formula by S subset N minus {i,j} yields

phi_i(v_q) - phi_j(v_q) = sum_S w_S [v_q(S+i) - v_q(S+j)],
where w_S = 1 / ((n-1) binomial(n-2, |S|)) > 0.

Indeed the terms v(S) and v(S+i+j) cancel; the coefficients of v(S+i) add to |S|!(n-|S|-2)!/(n-1)!, with the opposite coefficient for v(S+j).

For minimization, fix all scores of supports containing i but not j at their lower bounds, and those containing j but not i at their upper bounds. The former can only increase the difference, the latter can only decrease it. Supports containing both are irrelevant to this contrast. Only scores of supports containing neither player remain to be optimized.

For each S, denote the maximum of its neutral support scores by C_S, and the maxima of its i-exclusive and j-exclusive support scores after fixing endpoints by A_S and B_S. The local difference is d_S(C) = max(A_S,C) - max(B_S,C). This function is nonincreasing if A_S >= B_S and nondecreasing otherwise. Thus its minimum over feasible C is attained at one of the neutral envelope endpoints. Let d_S^l and d_S^u be the differences evaluated when all neutral scores are at their lower and upper endpoints respectively.

The global minimum m_ij is bracketed by

L_ij = sum_S w_S min(d_S^l,d_S^u) <= m_ij <= min(sum_S w_S d_S^l, sum_S w_S d_S^u) = H_ij.

The lower inequality holds term by term for every completion, and the upper inequality follows from the two explicit feasible completions. If L_ij = H_ij the bracket is exact, including when all local differences favor the same neutral endpoint. Otherwise the lower bound is a relaxation, not an exact margin. The two completions also provide feasible counterexamples when H_ij < 0.

A necessary unique leader is certified if every L_ij is strictly positive for its competitors. A negative witness excludes a necessary leader, not a possible leader. Remaining pairs require the exact completion solver. For a single pair the two subset-maximum transforms cost O(n 2^n) time and O(2^n) memory, with no MILP assembly; a full ordered-pair screen repeats this work. Exponential input size remains a limitation. Floating-point implementation uses a positive decision tolerance; this is not interval arithmetic.

## Verification

From the repository root:

    python tests/test_pairwise.py

Tests compare small cases against direct permutation-based allocation and exhaustive endpoint-knot grids, and against the preserved MILP solver. The grid is exact for the independent box model: on each chamber defined by a weak ordering of support scores, each max is affine. Each vertex of a chamber has coordinates among interval endpoints (an unanchored block of equal coordinates could be perturbed in either direction, contradicting extremality). A linear objective has an optimum at such a vertex. This proof applies to linear contrasts, not to every nonlinear ranking objective.

## Literature and next validation

- Cerny (2024), Positivity and convexity in incomplete cooperative games, DOI 10.1007/s10479-024-06082-6: compare extension assumptions, not merely ranking terminology.
- Cerny and Grabisch (2024), Incomplete cooperative games with player-centered information, https://www.sciencedirect.com/science/article/pii/S0166218X23004742: compare evidence restrictions.
- Uradnik et al., Reducing Optimism Bias in Incomplete Cooperative Games, https://arxiv.org/abs/2402.01930: compare objectives and observation policies.

The contrast identity is an elementary consequence of the Shapley formula; novelty of the resulting screening bound has not been established. Before submission: run the test suite, benchmark exact-solver avoidance on paired instances, check numerical margins against the legacy solver, develop a certificate-oriented acquisition policy with no hidden-score access, and audit relevant literature. Preserve the prior empirical results and distinguish noiseless score revelation from noisy observations.

## Initial local validation (2026-11-30)

The pairwise module was copied into a local Python environment and its Git blob hash verified against the committed module. Independent permutation-based checks covered 60 seeded box instances, 1,579 grid completions and 340 ordered pairwise minima, with all brackets and endpoint witnesses consistent. All 340 brackets happened to close on this small sample; this is not evidence that the relaxation is always exact. A constructed four-player example has a lower bound of -0.1, endpoint witness margin 0, and exact grid minimum -0.1, demonstrating a nonzero bracket width. Full-coverage and constructed dominance checks passed. The legacy MILP comparison test is supplied but has not yet been executed locally; the full repository could not be cloned in that environment. These are initial checks, not a scalability benchmark or submission-ready results.

The implementation retains witness arrays for each ordered pair when calling the full-screen helper, so its memory usage is not the single-pair O(2^n) bound. A streaming full-audit implementation is needed before large-n experiments.
