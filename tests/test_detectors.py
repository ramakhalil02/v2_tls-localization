"""Behaviour of the two detectors on simulated maps with known content."""
import numpy as np
import pytest

from tls_localization.benchmark import load_grids, simulate
from tls_localization.config import SCENARIOS
from tls_localization.detectors import (decay_rate_curve, detect_cv2d, detect_drf, fit_exp_decay, localise, peak_positions, run_centres, runs,
                                        weighted_persistence)
from tls_localization.generator import build_freq_axis, build_time_axis, simulate_map


def test_runs_and_peaks():
    mask = np.array([0, 1, 1, 0, 0, 1, 0, 1, 1, 1], bool)
    assert runs(mask) == [(1, 2), (5, 5), (7, 9)]
    curve = np.array([0, 1, 3, 0, 0, 2, 0, 1, 5, 2.0])
    assert list(peak_positions(runs(mask), curve)) == [2, 5, 8]


def test_exponential_fit_recovers_tau():
    t = np.geomspace(1e-7, 4e-4, 150)
    tau, amp, ok = fit_exp_decay(t, 0.95 * np.exp(-t / 60e-6))
    assert ok and abs(tau / 60e-6 - 1) < 1e-3 and abs(amp - 0.95) < 1e-3


@pytest.fixture(scope="module")
def one_defect_map():
    """One defect with g = 500 kHz in the middle of a map without any other defect."""
    grid = load_grids().iloc[7]
    t_s = build_time_axis(grid.n_coarse, grid.t_max_us)
    fr = build_freq_axis(grid.f0_GHz, grid.span_MHz, grid.n_freq)
    f_def = fr[len(fr) // 2]
    tls = dict(f=np.array([f_def]), g=np.array([0.5e6]), hwhm=np.array([2.4e6]), t1_tls=np.array([10e-6]))
    sm = simulate_map(fr, t_s, tls, grid.T1_in_us, grid.noise_late_sigma, 0.0, 3, noisy=True)
    return dict(Z=sm["Z"], freqs=fr, t_s=t_s), f_def


def test_both_detectors_find_a_clear_defect(one_defect_map):
    rec, f_def = one_defect_map
    drf, _ = detect_drf(decay_rate_curve(rec), rec["freqs"])
    cv, _, _ = detect_cv2d(rec, np.random.default_rng(0))
    assert len(drf) and np.min(np.abs(drf - f_def)) < 5e6
    assert len(cv) and np.min(np.abs(cv - f_def)) < 5e6


def test_2d_detector_is_quiet_on_defect_free_maps():
    """Defect-free maps, with and without early-time structure: at most one detection per map (nominal level 5%)."""
    grids = load_grids()
    counts = []
    for i, (name, sd) in enumerate(SCENARIOS.items()):
        for n in range(5):
            rec, seed = simulate(i, sd, grids.iloc[n * 2], n, 80_000, defect_free=True)
            counts.append(len(detect_cv2d(rec, np.random.default_rng(seed + 5))[0]))
    assert max(counts) <= 1 and np.mean(counts) < 0.5


def test_column_amplitude_differences_do_not_create_detections(one_defect_map):
    """The free per-column amplitude is profiled out: scaling every channel by a smooth factor of +-5% leaves z of the
    clean channels bounded."""
    rec, f_def = one_defect_map
    rng = np.random.default_rng(1)
    n_f = rec["Z"].shape[1]
    factor = 1 + 0.05 * np.convolve(rng.standard_normal(n_f), np.ones(8) / 8, "same") / (1 / np.sqrt(8))
    scaled = dict(rec, Z=rec["Z"] * factor[None, :])
    z_ref = weighted_persistence(rec["Z"], rec["t_s"]).z
    z_scl = weighted_persistence(scaled["Z"], scaled["t_s"]).z
    far = np.abs(rec["freqs"] - f_def) > 30e6
    assert np.max(np.abs(z_scl[far] - z_ref[far])) < 4.0


def test_run_scores_integrate_the_rate_over_the_run():
    from tls_localization.detectors import Cv2dResult, run_scores
    freqs = 3.3e9 + 2e6 * np.arange(10)
    rate = np.zeros(10)
    rate[2:5] = [1e3, 4e3, 1e3]
    rate[7] = 2e3
    z = np.zeros((1, 1))
    res = Cv2dResult(z=z, rate=rate, rate_sigma=z, background=z, residual=z, row_noise=z, weight=z, norm=z)
    assert np.allclose(run_scores(res, [(2, 4), (7, 7)], freqs), [6e3 * 2e6, 2e3 * 2e6])


def test_midpoint_places_a_split_feature_on_its_centre():
    """A strongly coupled defect gives a significance with two flanking maxima; the middle of the run is the resonance."""
    freqs = 3.3e9 + 1.5e6 * np.arange(20)
    z = np.zeros(20)
    z[5:12] = [9, 5, 2, 1, 2, 5, 9]
    regions = runs(z > 0.5)
    assert regions == [(5, 11)]
    assert run_centres(regions, freqs)[0] == freqs[8]
    assert localise(regions, z, freqs, "midpoint")[0] == freqs[8]
    assert localise(regions, z, freqs, "argmax")[0] == freqs[5]
    with pytest.raises(ValueError):
        localise(regions, z, freqs, "centroid")
    assert len(localise([], z, freqs, "midpoint")) == 0 and len(localise([], z, freqs, "argmax")) == 0


@pytest.mark.slow
def test_strongly_coupled_defects_are_recovered():
    """Oscillating defects above 1 MHz are found within 5 MHz (0.88 with the argmax rule, 0.98 with the midpoint)."""
    from tls_localization.benchmark import load_grids, split_grids, strong_defect_test
    S = strong_defect_test(split_grids(load_grids())[0].iloc[7], 12)
    co = S[S.coherent & (S.g_MHz > 1.0)]
    assert co.cv2d.mean() >= 0.95 and co.drf.mean() >= 0.95
