# tls-localization

Code for *Automating detection of Two-Level Systems in Superconducting Qubits* (R. Khalil, C. J. Kopas, A. Pathapati, R. Cochrane,
X. Wang, H. Taghinejad, V. Iaia, J. Mutus, Y. J. Rosen, J. H. Cole, D. P. Pappas, A. V. Balatsky), submitted to Physical Review Applied.

The package has two detectors for TLS defects in SWAP-spectroscopy maps of flux-tunable transmons, a simulator that produces maps
with known defects, and the benchmark and statistics behind the results of the paper.

- **1D-DRF** fits an exponential to every frequency channel and compares the decay rate with a rolling baseline.
- **2D-CV** subtracts a spectral background and fits the excess decay rate of every channel on the whole map, weighting the late rows.
- The **simulator** solves the qubit-TLS dynamics on the acquisition grid of an experimental map, with the measured noise. Its defects
  are known, so thresholds can be chosen and completeness and false alarms measured on maps that were not used for the choice.

## Data

The experimental maps belong to Rigetti Computing and are covered by a non-disclosure agreement; they are not in this repository.
What can be run without them:

| | without the maps | with the maps |
|---|---|---|
| detectors, simulator, tests | yes | yes |
| benchmark (parameter selection, held-out performance, strength calibration, robustness) | yes | yes |
| experimental analysis | on a synthetic dataset (`make example`) | yes |

Details, file formats and the list of withheld tables are in [docs/data.md](docs/data.md).

## Install and test

    pip install -e ".[dev]"      # Python 3.10 or later
    pytest                       # about 90 s; `pytest -m "not slow"` skips the slowest tests

## A first look

    import numpy as np
    from tls_localization.benchmark import load_grids, simulate
    from tls_localization.detectors import decay_rate_curve, detect_cv2d, detect_drf

    grid = load_grids().iloc[0]                  # acquisition grid of one experimental map
    rec, seed = simulate(1, 0.05, grid, 0, 0)    # a simulated map with known defects (early-time structure 0.05, map 0)
    f_drf, _ = detect_drf(decay_rate_curve(rec), rec["freqs"])
    f_cv, result, cut = detect_cv2d(rec, np.random.default_rng(seed + 5))
    print(len(rec["truth"]["f_hz"]), "defects;", len(f_drf), "1D-DRF and", len(f_cv), "2D-CV detections")

## Reproducing the analysis

`make` targets, with rough run times; the scripts and their outputs are listed in [docs/reproducing.md](docs/reproducing.md).

| target | what it does | time |
|---|---|---|
| `make example` | experimental analysis on a synthetic dataset | 1 min |
| `make benchmark` | scripts 01 to 04: simulator checks, parameter selection, held-out benchmark, stress tests | 20 min |
| `make strong` | strongly coupled defects: simulated calibration of the oscillation criterion | 10 min |
| `make robustness` | benchmark under other defect densities, linewidths and noise levels | 4 min |
| `make experiment` | scripts 05, 06 (experimental stage), 08, 09 on the maps (`TLS_DATA_ROOT`) | 30 min |

## Layout

    src/tls_localization/   the package: detectors/, generator.py, benchmark.py, strength.py, oscillation.py, matching.py, stats.py, experiment.py, ...
    scripts/                numbered analysis scripts (01 to 09); outputs go to results/
    tests/                  physics checks, detector behaviour, statistics, regression against stored detections
    results/                tables written by the scripts (aggregated; nothing at the level of a single qubit)
    data/                   acquisition-grid table of the experimental maps
    explore/                short investigations behind individual statements of the paper (simulator only)
    docs/                   methods, reproducing, data

## Citation and contact

See `CITATION.cff`. The code is under the MIT licence. Questions to Rama Khalil, rama.khalil.990@gmail.com.
