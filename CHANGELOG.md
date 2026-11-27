# Changelog

## 2.1.0 (November 2026)

The version behind the revised manuscript.

- 2D-CV places a detection at the middle of a run of significant channels instead of at the maximum of the statistic
  (`localisation="midpoint"`; `"argmax"` reproduces the earlier behaviour). Oscillating defects above 1 MHz are found at 0.98 instead of 0.88.
- Recall is reported in excess of chance, with a paired bootstrap for the difference between the detectors.
- Calibrated 2D strength: the integrated excess rate of a run is converted to a strength with a monotone calibration from simulation
  (`strength.py`); strength accuracy against the truth (`04_stress_tests.py --part calibration`).
- Split-half replication of detections and strengths (`replication.py`).
- Strongly coupled defects read from the oscillation of the 4 ns rows, with a criterion calibrated on simulated maps and on the background of the
  experimental maps (`oscillation.py`, `scripts/06_strong_defects.py`).
- Robustness of the benchmark to the defect density, the linewidth and the noise (`scripts/07_robustness.py`); strength-resolved comparison of
  the two groups with one curve-level test (`scripts/08_strength_curves.py`); convergence and run time (`scripts/09_timing_and_convergence.py`).

## 2.0.0

The analysis behind the first submission of the manuscript. It was not released separately; `tests/golden/benchmark_detections.json` holds its
detections on eight simulated maps.
