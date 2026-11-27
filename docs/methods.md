# Methods

Section numbers refer to the manuscript.

## Input

A SWAP map Z(t, f) is the excited-state population after a flux pulse of duration t that tunes the qubit to frequency f. The time
axis is not uniform (4 ns rows up to 2 us, then a geometric ramp to 500-600 us), so nothing in the analysis counts time rows.

## 1D decay-rate fitting (`detectors/drf.py`, Sec. III A)

1. Fit every column with P(t) = A exp(-t/tau) and set Gamma_1(f) = 1/tau. Columns whose fit fails are interpolated.
2. Baseline: rolling 15th percentile of Gamma_1 over 50 channels. Local noise sigma: rolling median absolute deviation of the
   residual, times 1.4826.
3. Excess rate Gamma_TLS(f) = max(Gamma_1 - baseline - k sigma, 0). Every contiguous run with Gamma_TLS > 0 is one detection,
   located at the maximum of the run. k = 2.5 (selected, see below).

Because the baseline is a low percentile, the threshold lies only about (k - 1) sigma above the typical Gamma_1, so k decides how
many noise excursions are accepted.

## 2D weighted temporal persistence, "2D-CV" (`detectors/cv2d.py`, Sec. III B)

1. Background B(t, f): the median over 31 channels (30-60 MHz) at every time t. Defects are a few channels wide and the background
   varies slowly, so no smoothing in time is needed.
2. Residual R = B - Z; row noise s(t) = 1.4826 median_f |R - median_f R|.
3. A defect with excess decay rate Gamma and a free amplitude offset a changes the population to first order by
   R(t) = a B(t) + Gamma t B(t). Weighted least squares over all rows (weights 1/s^2) with a profiled out gives Gamma_hat(f),
   its uncertainty, and z = Gamma_hat / sigma. The profiled offset is what makes the detector insensitive to the column-to-column
   amplitude structure of the early rows.
4. A channel is a candidate if z exceeds a per-map cut and Gamma_hat >= 2 kHz. The cut is the 95% quantile (40 shuffles) of max_f z
   after shuffling R across channels within each row. The floor is an effect size in physical units: a Lorentzian line of half-width
   gamma has peak rate pi g^2 / gamma, so 2 kHz corresponds to g of about 40 kHz at the median gamma of 2.4 MHz. It is needed because
   the permutation null destroys the column-to-column scatter of the background rate and so underestimates the fluctuations of z.
5. Contiguous candidates form one detection each, located at the middle of the run (the first submission placed it at the maximum of z). For a strongly coupled
   defect the significance has two flanking maxima (the chevron), so the maximum is off the resonance by up to several MHz; the middle is not.
   1D-DRF keeps the maximum, which is the better rule for it (`explore/05_drf_midpoint.py`).

## Strength (`strength.py`, Sec. III D)

A Lorentzian a / (1 + ((f - f0)/gamma)^2) is fitted to the 1D-DRF excess curve within +-10 channels of a detection;
I_TLS = pi a gamma (Hz^2). In the weak-coupling limit I_TLS = pi^2 g^2 with g the avoided-crossing splitting in ordinary
frequency. Both detectors are quantified on the same curve, so the strengths of a matched pair are not independent: their
agreement tests the stability of the fit, not the detections. The estimate is biased: fits to noise inflate the area of weak lines, and the fit window and the detection floor truncate strong ones. Its accuracy
against the truth is in `results/benchmark/strength_matched_held_out.csv` and in Table II of the paper. For strongly coupled defects the splitting is
read from the oscillation of the 4 ns rows instead (below). A fit is "significant" if its amplitude exceeds the local noise.

## Matching (`matching.py`, Sec. III C)

One-to-one nearest-neighbour association within 10 MHz (about four half-widths). The chance level of a coincidence is obtained by
shifting one list cyclically by a random offset within the tuning range (150 shifts).

## Synthetic benchmark (`generator.py`, `benchmark.py`, Sec. IV)

Maps are simulated on the acquisition grid of an experimental map. At every frequency the dominant defect is solved exactly in
the single-excitation subspace of the qubit-TLS system with Lindblad decay (a 4x4 linear system); further defects add their
weak-coupling decay. The defect density per GHz falls from 15 to 5.5 to 0.9 above g = 100, 250 and 500 kHz (measured above
100 kHz, extrapolated as 1/g below), with log-normal linewidths of median 2.4 MHz. Readout noise is Gaussian with the measured
dependence on the signal level. Two scenarios: A has no early-time structure, B has a smooth correlated amplitude variation
across frequency with standard deviation 0.05 (0.055 measured; its origin is not understood).

Scoring: the tuning range is cut into 10 MHz bins; a bin is positive if it holds a defect with g >= 50 kHz, negative if it holds
none above 20 kHz, predicted positive if it contains a detection. This gives recall, precision, F1 and false-alarm bins per map.
Recovery as a function of g counts a defect as found if a detection lies within max(5 MHz, 2 HWHM). Because a detector that returns many
detections finds some defects by coincidence, recall is also reported in excess of chance: the recall of the same detections shifted cyclically by a random
offset (20 shifts) is subtracted, with a bootstrap interval over maps and a paired version for the difference between detectors.

## Parameter selection (`scripts/02_select_parameters.py`, Sec. IV C)

Parameters are chosen on the 20 development grids, performance is reported on 24 held-out grids with different random seeds.
- 1D-DRF: k maximising the worst-case F1 over the two scenarios.
- 2D-CV: the window has little influence (F1 0.75-0.81 for 21-101 channels) and is fixed at 31; the significance level is the
  nominal 5%; the floor is the smallest one for which a defect-free development map contains on average fewer than 0.5 detections.

The rule was fixed before any comparison of the trimmed and untrimmed qubits. It is a choice, not a law: a user who prefers a
false-alarm budget over a balanced F1 reads a different setting off `results/selection/`.

## Group comparison (`stats.py`, `experiment.py`, Sec. V)

The qubits of one device are not independent. p-values come from a permutation test that shuffles the group label within each
device (and Welch t-tests for comparison); intervals of ratios come from a bootstrap that resamples devices, then qubits within
device and group.

## Strongly coupled defects (`oscillation.py`, `scripts/06_strong_defects.py`)

A strongly coupled defect shows a vacuum-Rabi oscillation of the population at the splitting g. Every column of the 4 ns rows (0.02 to 2 us) is
detrended with a cubic, multiplied by a Hann window and Fourier transformed with 16-fold zero padding. The largest peak above 0.3 MHz gives the
oscillation frequency, and the ratio rho of the peak to the median of the spectrum its significance. The splitting of a detection is the lowest
frequency among the columns within +-3 channels with rho at or above a threshold (a column detuned by D oscillates at sqrt(D^2 + g^2)).
A detection counts as a strongly coupled defect if the splitting is between 1 and 5 MHz and at most 25% of the reference columns 6 to 12 channels
away also exceed the threshold: pickup in the time rows is common to neighbouring channels, a defect is local in frequency.

The threshold is the 99.5% quantile of rho over negatives. Calibrated on simulated detections without an oscillating defect it is 4.5; calibrated on
3263 sites of the experimental maps more than 20 MHz from any detection it is 17.2. The first is too lenient for the experimental maps, which contain
structure in the fine rows that the simulator lacks, so the second is adopted. In simulation the adopted criterion finds 94% of the oscillating defects
of 1 to 4 MHz and none of 8598 non-oscillating detections. Below 1 MHz the splitting is overestimated (median ratio 1.4) and the estimator is not used.

The criterion went through three versions, and the last two were written after the result of the first had been seen:

| version | threshold | trimmed / untrimmed |
|---|---|---|
| peak significance only, simulation threshold | 4.5 | 1.38 [0.92, 1.97] |
| with the locality and range conditions, simulation threshold | 4.5 | 1.38 [0.92, 1.98] |
| adopted: threshold from the experimental background | 17.2 | 1.12 [0.30, 2.96] |

`results/strong/strong_contrast.csv` and `strong_contrast_v1_first_criterion.csv` hold the tables, Table IX of the paper lists the versions.

## Strength-resolved comparison (`scripts/08_strength_curves.py`)

Defects per GHz above a strength, bands from a bootstrap over devices, and one curve-level test: the largest |log ratio| over the range from
1e11 Hz^2 to the saturation of the calibrated 2D-CV strength, with the group label permuted within devices. The three thresholds of the
1D area above that range (1e12, 2e12 and 5e12 Hz^2) were chosen after the curves had been seen and are reported as post hoc.

## Robustness (`scripts/07_robustness.py`)

F1 of both detectors with the defect density multiplied by 0.5 and 2, and the bias of the calibrated 2D-CV strength under other linewidths, noise
levels and densities (seed offset 93000).

## Known limitations

- The generator omits spectral diffusion, T1 fluctuations and flux-pulse distortion, so precision on simulated maps is an upper bound.
- The densities in `config.POPULATION` are tagged measured above 100 kHz and assumed (1/g) below; the benchmark is repeated with the density
  multiplied by 0.5 and 2.
- The calibrated 2D-CV strength saturates near 1.1e12 Hz^2 (g of about 340 kHz) and is biased low when the assumed density is doubled.
- The significance flag of a Lorentzian fit is applied at the fit for 1D-DRF and at the detection for 2D-CV (`strength.py`), so the numbers of
  significant detections are not comparable between the two. The counts in the paper use all detections.
- The oscillation estimator is not usable below 1 MHz, and the experimental maps need a threshold calibrated on their own background.
