# Robust Certification of Shapley Rankings in Incomplete Cooperative Games under Measurement Constraints

Reproducibility package for worst-case pairwise Shapley contrasts in maximum-access games with independently bounded exact-support scores.

## Contents

- `src/`: pairwise screening, finite-knot branch and bound, reference MILP, empirical and synthetic experiments.
- `tests/`: direct enumeration and reference-solver checks.
- `data/`: HEA portfolio and attributed NIMS La-Fe-Si source.
- `benchmarks/`: pilot records, rerun summaries, certificate acquisition, scaling and application results.
- `docs/`: mathematical notes, provenance and migration manifest.

## Reproduction

Install the pinned dependencies in an isolated Python 3.12 environment. The expanded results were verified using NumPy 2.3.5 and SciPy 1.17.0 on Windows. Commands below are run from the repository root.

```bash
python -m pip install -r requirements.txt
python tests/test_pairwise.py
python tests/test_reduced_margin.py
python src/benchmark_margins.py src/results
python src/benchmark_reduced_scaling.py
python src/run_certificate_acquisition.py --worlds 64 --seed 20261130 --bootstrap 1000
python src/run_magnetic.py
python src/run_nims_threshold.py
python src/run_utility_sensitivity.py
python src/reproduce_noisy_context.py
python src/run_application_certificates.py
python src/plot_completion.py
python src/plot_certificate_savings.py
```

The exact-revelation experiment uses four synthetic utility families, 64 worlds per family, two initial layouts and four policies. Its paired outcomes and configurations are archived under `benchmarks/`. The scaling experiment checks **one ordered pair per instance** through 20 players, with an explicit split cap and unresolved intervals retained; it does not establish tractability of complete rank audits at that size. The two reference-MILP validation sets use separate seeds. The application audit requires the generated NIMS files from `run_magnetic.py`.

The manuscript's utility sensitivity and independent-noise point-ranking context can be reproduced with the two targeted runners above. The full-precision recovery and paired budget-16 extracts and seven-setting allocation results are in `benchmarks/`. For the broader noisy-observation experiments, run `python src/run_policy_comparison.py` followed by `python src/run_policy_diagnostics.py`. These assess observed-catalog rankings, not distribution-free certificates. Generated `results/` and `magnetic_results/` are ignored by Git. Timing varies by hardware and software.

## Evidence and provenance

The earlier source snapshot and its archival identifiers are recorded for historical provenance in `docs/data_provenance.md` and `docs/migration_manifest.json`. No earlier archive is needed to execute the analyses in this repository. See `docs/data_provenance.md` for dataset attribution. Code is MIT licensed; NIMS data and derivatives retain CC BY 4.0 attribution. No new materials measurements are claimed. The certificate assumes a finite support-score table and independently valid bounds. Revealing a complete support score is not equivalent to conducting one noisy physical measurement.

Cite the exact commit used. The repository supports an unpublished research manuscript; it is not evidence of journal acceptance.
