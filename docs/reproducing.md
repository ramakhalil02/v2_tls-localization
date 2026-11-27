# Reproducing the results

Tested with Python 3.12.3, numpy 2.5.4, scipy 1.18.1, pandas 3.0.6 and matplotlib 3.11.2.

    pip install -e ".[dev]"
    pytest                      # includes a regression test against stored detections

## The benchmark (no experimental data)

| step | script | writes | time |
|---|---|---|---|
| 1 | `01_validate_generator.py` | `results/generator/validation.csv` | 10 s |
| 2 | `02_select_parameters.py` | `results/selection/`: sweeps of k, of the floor and of the window, `selected_parameters.json` | 2 min |
| 3 | `03_heldout_benchmark.py` | `results/benchmark/`: `performance.csv`, `recall_by_g*.csv`, `f1_difference_*.json`, `defect_free.csv` | 2.5 min |
| 4 | `04_stress_tests.py --part variants` | `benchmark/variants.csv` | 1 min |
|   | `--part strong` | `benchmark/strong_defects.csv` | 30 s |
|   | `--part strength` | `benchmark/strength_accuracy*.csv` | 3 min |
|   | `--part early [--data DIR]` | `benchmark/early_time_structure_vs_defect_t1.csv` | seconds |
|   | `--part calibration` | `benchmark/strength_calibration.json`, `strength_estimator_accuracy.csv`, `strength_matched_*.csv` | 3.5 min |
|   | `--part splithalf` | `benchmark/split_half_simulated.csv`, `split_half_strengths_simulated.csv` | 4 min |
| 6 | `06_strong_defects.py --stage sim --which dev`, `--which held`, `--stage calibrate` | `results/strong/calibration.json` | 8 min |
| 7 | `07_robustness.py --part density`, `--part calibration` | `benchmark/variants_density.csv`, `calibration_variants.csv` | 4 min |

Scripts 3 and 4 read the parameters selected in step 2, so run step 2 first. `strong_defects_argmax.csv` was written by
`04 --part strong` with `localisation = "argmax"` in `config.CV2D` (the first submission's rule). `--quick` runs scripts 2 to 4 on a handful of maps and
writes to `results/quick/`. Intermediate results are cached in `results/cache/`; delete it to recompute. An interrupted run resumes.

## The experimental analysis (needs the maps)

    export TLS_DATA_ROOT=/path/to/maps                        # contains Untrimmed/ and Trimmed/
    python scripts/05_analyse_experiment.py --stage detect     # 5 min; --time-budget 230 stops and resumes cleanly
    python scripts/05_analyse_experiment.py --stage contrasts  # 4 min
    python scripts/05_analyse_experiment.py --stage comparison --areas path/to/junction_sizes.json   # 30 s; --areas is optional
    python scripts/05_analyse_experiment.py --stage contrasts2d   # 2 min; needs 04 --part calibration
    python scripts/05_analyse_experiment.py --stage sensitivity   # 4 min, resumable
    python scripts/05_analyse_experiment.py --stage splithalf --time-budget 230   # 6 min, resumable
    python scripts/06_strong_defects.py --stage experiment     # 5 min; then --stage sensitivity
    python scripts/08_strength_curves.py                       # 1 min
    python scripts/09_timing_and_convergence.py                # 1.5 min

`make experiment` runs all of them. Random seeds: 11 (permutation cuts of 2D-CV, in map order; saved with the cache so that a resumed run continues the
same sequence), 31 (group tests), 3 (sensitivity table). Each block starts its own generator; do not reorder the calls inside a block.

Without the maps, `make example` runs the first two stages on a synthetic dataset (`python -m tls_localization.synthetic`).

## Environment variables

`TLS_DATA_ROOT` experimental maps, `TLS_GRID_CSV` another acquisition-grid table, `TLS_RESULTS` write results elsewhere (for example
`TLS_RESULTS=results/example` for the synthetic dataset).
