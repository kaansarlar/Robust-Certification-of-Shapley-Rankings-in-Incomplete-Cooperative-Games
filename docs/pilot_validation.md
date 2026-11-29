# Pilot comparison with the preserved MILP solver

Run from the repository root:

    python src/benchmark_margins.py src/results

The deterministic design has 24 independent generated interval-box instances, n=3,4,5, two nominal nonempty-support coverage levels (25% and 60%, rounded to integer counts), uniform or independently generated heterogeneous missing-score upper bounds, and two replicates per cell. The empty baseline is fixed at zero or 0.1. All 304 ordered pairwise contrasts are evaluated against the preserved MILP solver. The tolerance is 2e-7; comparisons assert bracket containment and feasible endpoint witnesses.

## Executed pilot

The local copies of pairwise.py and the preserved completion.py were verified against Git blob hashes 5f41c8793773c040a56909d962a3de01e179db3a and add655b34afa8b111ed84a563ae68cb8e79f219a, respectively. The executed benchmark script has Git blob hash 6ca82998de8303e3f92ad997093ac65a5baf2ed0. NumPy 2.3.5 and SciPy 1.17.0 were used; OPENBLAS_NUM_THREADS=1. All four analytic legacy verification checks passed. See pilot_margin_summary.json for actual output.

- 304/304 comparisons satisfied the bracket inequalities.
- 274/304 brackets closed within tolerance, whereas 30 had nonzero widths. The largest width was approximately 0.121757.
- 33 positive lower bounds and 271 negative feasible-witness margins settled the sign in all 304 ordered contrasts in this particular pilot. These are pairwise decisions, not counts of certified leaders.
- Median screening and legacy MILP times were approximately 0.080 ms and 2.917 ms, respectively. These exploratory timings include implementation overhead and are not a large-scale speedup claim.

This is a small pilot, not a representative performance estimate. Random continuous scores can favor easily resolved negative witnesses; deliberately ambiguous, tie-heavy, near-boundary and positive-certificate-rich cases must be studied separately. Heterogeneous caps are hypothetical independent bounds, not noisy confidence intervals. No material measurement or novel physical result is implied. The code regenerates per-pair CSV results; this commit archives only the small summary. An exact margin requires the fallback whenever the bracket is not closed, even if its sign is resolved. A strict necessary leader requires positive minimum margins against every rival.
