# Data

## What is in the repository

The experimental SWAP maps were taken on Rigetti Computing hardware and are covered by a non-disclosure agreement between the collaborating
institutions. They are not in this repository, and neither are device or qubit identifiers.

| | in the repository |
|---|---|
| detectors, simulator, benchmark, statistics, scripts | yes |
| aggregated results (benchmark, group comparisons, curves) | yes, `results/` |
| acquisition-grid table: axes, noise and T1 of each map, no measured populations | yes, `data/acquisition_grids.csv` |
| tables at the level of single qubits or detections (identifiers, devices, frequencies) | no |
| experimental maps | no |

The grid table is what the simulator needs to produce maps like the experimental ones.

The withheld tables are listed at the end of `.gitignore`: `results/experiment/maps.csv`, `detections.csv`, `detection_classes.csv` and
`matched_pairs.csv`, and `results/strong/experiment_detections.csv` and `strong_per_map.csv`. Scripts 05 and 06 write them when they run on the maps;
the aggregated tables derived from them are committed.

With legitimate access to the maps, point `TLS_DATA_ROOT` at a folder with the layout below. Do not commit data files or device identifiers.
Requests for the data go to the corresponding author and to Rigetti Computing.

## Formats

### Experimental maps

One JSON file per qubit, in a folder per group:

    <root>/Untrimmed/<uuid>.json
    <root>/Trimmed/<uuid>.json

Keys of a file:

| key | content |
|---|---|
| `pulse_duration` | list of N_t pulse durations in seconds (non-uniform: 4 ns rows up to 2 us, then a geometric ramp) |
| `frequencies` | list of N_f qubit frequencies in Hz (ascending or descending; the loader sorts them) |
| `data` | dict, keys "0" ... "N_f-1": the excited-state population versus pulse duration at frequency number k (N_t numbers) |
| `controlled_device` | string identifying the device; qubits of the same device are not independent in the group comparison |
| `measured_transmon` | string identifying the qubit |

`io.load_swap_maps_from_root(root)` returns one dict per map with `group, file, uuid, device, transmon, t_s, t_us, freqs, Z`;
`Z` has shape (N_t, N_f). Maps with fewer than 100 time points (`config.MIN_TIME_POINTS`) are a different acquisition: they get
the 1D analysis only and are left out of the group comparison.

Optional, for the junction-area check of script 05 (`--areas`): a JSON list with `uuid`, `jj1_size`, `jj2_size` per qubit.

### Acquisition-grid table (`data/acquisition_grids.csv`)

One row per experimental map; it describes the axes and the noise of the map and contains no measured populations.

| column | meaning |
|---|---|
| `grid_id` | label |
| `n_coarse` | number of geometrically spaced rows after the 4 ns rows |
| `t_max_us` | longest pulse duration |
| `n_freq`, `span_MHz`, `f0_GHz` | frequency axis: number of channels, tuning range, lowest frequency |
| `noise_late_sigma` | readout noise at late times (the noise profile of `config.NOISE` is scaled to it) |
| `T1_fit_us`, `T1_in_us` | background T1 from the exponential fits; the value used in the simulator is `T1_in_us` |

The first 20 grids of every second row (the development grids) are used to select parameters; the first 24 of the remaining ones
are held out and used to report performance (`benchmark.split_grids`).

### Synthetic dataset

`python -m tls_localization.synthetic --outdir data/example` writes maps in the format above. Both groups are drawn from the same
distribution.
