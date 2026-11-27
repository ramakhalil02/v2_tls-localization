# Run `pip install -e ".[dev]"` first. TLS_DATA_ROOT points at the experimental maps (Untrimmed/ and Trimmed/), TLS_AREAS at the optional junction sizes.
.PHONY: test example quick benchmark strong robustness experiment

test:
	pytest

example:        # the experimental analysis on a synthetic dataset
	python -m tls_localization.synthetic --outdir data/example --n-per-group 6
	TLS_RESULTS=results/example python scripts/05_analyse_experiment.py --data data/example --stage detect
	TLS_RESULTS=results/example python scripts/05_analyse_experiment.py --data data/example --stage comparison

quick:          # scripts 02 to 04 on a handful of maps; the results go to results/quick
	python scripts/02_select_parameters.py --quick
	python scripts/03_heldout_benchmark.py --quick
	python scripts/04_stress_tests.py --quick

benchmark:
	python scripts/01_validate_generator.py
	python scripts/02_select_parameters.py
	python scripts/03_heldout_benchmark.py
	python scripts/04_stress_tests.py

strong:         # calibration of the oscillation criterion on simulated maps
	python scripts/06_strong_defects.py --stage sim --which dev
	python scripts/06_strong_defects.py --stage sim --which held
	python scripts/06_strong_defects.py --stage calibrate

robustness:
	python scripts/07_robustness.py --part density
	python scripts/07_robustness.py --part calibration

experiment:     # needs the maps
	python scripts/05_analyse_experiment.py --stage all --data $(TLS_DATA_ROOT) $(if $(TLS_AREAS),--areas $(TLS_AREAS))
	python scripts/06_strong_defects.py --stage experiment
	python scripts/06_strong_defects.py --stage sensitivity
	python scripts/08_strength_curves.py
	python scripts/09_timing_and_convergence.py
