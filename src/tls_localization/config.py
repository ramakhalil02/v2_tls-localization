"""Parameters of the analysis and of the simulator, in one place.

Provenance tags used in the comments:
    [measured]  taken from the experimental maps
    [assumed]   a modelling assumption
    [tuned]     adjusted so that simulated maps resemble the experimental ones
    [selected]  chosen with the benchmark rule (scripts/02_select_parameters.py)

Changing a value changes results; see docs/reproducing.md for what to re-run.
"""
from dataclasses import dataclass


# ---------------------------------------------------------------- random numbers
SEED_BASE = 20_261_120
# Every analysis draws its simulated maps from its own seed range: seed = SEED_BASE + offset + 1000 * scenario_index + map_index.
SEED_OFFSET = {
    "development": 0,              # parameter selection
    "held_out": 70_000,            # performance reported in the paper
    "defect_free_drf": 5_000,      # defect-free maps behind the 1D-DRF numbers quoted in the paper
    "defect_free_2d": 80_000,      # defect-free maps behind the 2D-CV numbers quoted in the paper
    "variants": 90_000,            # linewidth / noise variants
    "early_time_test": 55_000,     # test of short-lived defects against the early-time structure
}
STRONG_DEFECT_SEED = 777           # strongly coupled defect test (positions and couplings), see benchmark.strong_defect_test

# Early-time structure: standard deviation of the column-to-column amplitude variation at t < 1 us.
# Scenario A has none, scenario B has the measured one (0.055 measured, 0.05 simulated).
SCENARIOS = {"A": 0.0, "B": 0.05}


# ---------------------------------------------------------------- simulator
@dataclass(frozen=True)
class Acquisition:
    fine_dt_ns: float = 4.0            # [measured] 4 ns rows up to fine_t_end_us, then a geometric ramp to t_max
    fine_t_end_us: float = 2.0         # [measured]
    n_development_maps: int = 20       # grids used for parameter selection (every second grid of the table)
    n_held_out_maps: int = 24          # grids used for the reported performance (the remaining ones)


@dataclass(frozen=True)
class Noise:
    """Readout noise as a function of the noiseless signal level [measured; an upper bound, it can contain real structure]."""
    levels: tuple = (-0.1, 0.025, 0.1, 0.225, 0.4, 0.6, 0.775, 0.9, 1.0, 1.175)
    sigma: tuple = (0.0361, 0.0393, 0.05, 0.0647, 0.0766, 0.0814, 0.0742, 0.0599, 0.0517, 0.0545)
    ref_index: int = 1                 # sigma[ref_index] corresponds to the late-time noise level stored in the grid table


@dataclass(frozen=True)
class Population:
    """Cumulative density of defects per GHz above a splitting g (g = avoided-crossing splitting)."""
    g_nodes_khz: tuple = (10, 30, 100, 250, 500, 1000, 3000)
    n_cum_per_ghz: tuple = (150, 45, 15, 5.5, 0.9, 0.2, 0.02)   # >= 100 kHz [measured]; below, ~1/g [assumed]
    g_min_khz: float = 10.0
    hwhm_median_mhz: float = 2.4       # [measured]
    hwhm_sigma_ln: float = 1.1         # [assumed]
    hwhm_clip_mhz: tuple = (0.1, 10.0)
    tls_t1_median_us: float = 10.0     # [assumed] energy relaxation time of the defect itself
    tls_t1_sigma_ln: float = 1.0       # [assumed]
    tls_t1_clip_us: tuple = (0.5, 100.0)


@dataclass(frozen=True)
class Nuisance:
    col_jitter: float = 0.04           # [tuned] channel-to-channel relative scatter of the background decay rate
    ar_phi: float = 0.85               # [tuned] correlation of the early-time structure between channels
    amp: float = 1.0                   # [measured]
    offset: float = 0.017              # [measured] late-time floor
    band_amp: float = 0.0              # [tuned] slow T1(f) bands; 0 because the defects already create band structure


ACQUISITION = Acquisition()
NOISE = Noise()
POPULATION = Population()
NUISANCE = Nuisance()


# ---------------------------------------------------------------- scoring
@dataclass(frozen=True)
class Scoring:
    bin_mhz: float = 10.0              # the tuning range is cut into bins of this width
    g0_khz: float = 50.0               # target strength: a bin is positive if it holds a defect with g >= g0
    g_lo_khz: float = 20.0             # a bin is ignored if it holds only defects between g_lo and g0
    g_bins_khz: tuple = (10, 20, 30, 50, 100, 200, 500, 1000, 3100)   # bins of the recovery-versus-g curves
    match_tol_floor_mhz: float = 5.0   # a defect is recovered if a detection lies within max(this, 2 HWHM)
    min_completeness: float = 0.7      # used to state from which strength detection is "complete"


SCORING = Scoring()


# ---------------------------------------------------------------- detectors
@dataclass(frozen=True)
class DrfSettings:
    """1D decay-rate fitting."""
    rolling_window: int = 50           # channels
    baseline_quantile: float = 0.15
    k: float = 2.5                     # [selected] threshold in units of the local noise
    k_sweep: tuple = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0)


@dataclass(frozen=True)
class Cv2dSettings:
    """2D computer-vision detector (weighted temporal persistence)."""
    window: int = 31                   # channels of the median background across frequency; 30-60 MHz
    alpha: float = 0.05                # nominal family-wise level of the per-map permutation cut
    n_permutations: int = 40
    floor_khz: float = 2.0             # [selected] minimum excess decay rate, in kHz (1e3 s^-1)
    localisation: str = "midpoint"     # position of a detection: middle of the run above the cut ("argmax": maximum of z, as in the first submission)
    window_sweep: tuple = (21, 31, 51, 101)
    floor_sweep_khz: tuple = (0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0)

    @property
    def floor_rate(self) -> float:
        return self.floor_khz * 1e3


@dataclass(frozen=True)
class StrengthSettings:
    half_window: int = 10              # channels on each side of a detection used for the Lorentzian fit


DRF = DrfSettings()
CV2D = Cv2dSettings()
STRENGTH = StrengthSettings()
# Maps with fewer time points are a different acquisition and are excluded from the 2D analysis and the group comparison.
MIN_TIME_POINTS = 100
