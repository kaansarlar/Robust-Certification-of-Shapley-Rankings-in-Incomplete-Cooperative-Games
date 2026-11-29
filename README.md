# Robust Certification of Shapley Rankings in Incomplete Cooperative Games under Measurement Constraints

Research code and data for worst-case pairwise Shapley contrasts in maximum-access games with independently bounded exact-support scores. This repository is a research working copy, not a submission-ready release.

## Contents

- `src/`: pairwise screening, reduced finite-knot solver, reference MILP, empirical and synthetic experiments.
- `tests/`: independent enumeration and reference-solver checks.
- `data/`: HEA portfolio and the attributed NIMS La-Fe-Si source data.
- `benchmarks/`: archived small-pilot summaries from the source snapshot, not fresh execution results.
- `docs/`: mathematical notes, source attribution and migration manifest.

## Reproduction

From the repository root (Python 3.11+; pinned analysis dependencies):

```bash
python -m pip install -r requirements.txt
python tests/test_pairwise.py
python tests/test_reduced_margin.py
python src/benchmark_margins.py src/results
python src/run_magnetic.py
python src/run_nims_threshold.py
python src/plot_completion.py
```

For the earlier noisy-observation experiments, run `python src/run_policy_comparison.py` followed by `python src/run_policy_diagnostics.py`. These experiments evaluate observed-catalog rankings, not distribution-free certificates. Their full default configurations are computationally more expensive. Generated outputs are not tracked.

## Evidence and provenance

The earlier source snapshot is identified in `docs/migration_manifest.json`; prior public archival records remain separate. See `docs/data_provenance.md` for licenses and dataset attribution. Code is MIT licensed; NIMS data and derivatives retain CC BY 4.0 attribution. No new materials measurements are claimed. All conclusions are conditional on the game and information assumptions. Noisy observations are not exact support-score revelations.

The manuscript, expanded experiments and release verification remain in preparation.
