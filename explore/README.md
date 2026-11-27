# Explorations

Short investigations behind individual statements of the paper. They run on the simulator only and write to `results/explore/`.

| script | question | answer |
|---|---|---|
| `01_diagnose_misses.py` | why does 2D-CV miss strong and weak defects? | strong: the detection sits at a flank of the chevron; weak: confusion with the population of weaker defects |
| `02_variants.py` | does the middle of a run, or a frequency matched filter, help? | the middle of the run does (adopted); the matched filter does not (recall 0.46 / 0.47, F1 0.62 / 0.62 on the development maps) |
| `03_chance_recall.py` | how much of the recall is coincidence? | none below 50 kHz; the calculation is now part of `scripts/03_heldout_benchmark.py` |
| `04_control_run_widths.py` | why is a non-oscillating control with the same extra decay lost under the new rule? | its run splits around a central hole |
| `05_drf_midpoint.py` | is the comparison fair if 1D-DRF also uses the middle of a run? | no gain for 1D-DRF; it keeps the maximum |
