"""The simulator reproduces its analytic limits (these checks are also run by scripts/01_validate_generator.py)."""
import numpy as np
import pytest

from tls_localization.benchmark import load_grids
from tls_localization.config import NOISE
from tls_localization.detectors import fit_exp_decay
from tls_localization.generator import (_G_NODES, _N_CUM, build_freq_axis, build_time_axis, make_record, sample_population,
                                         simulate_map)


@pytest.fixture(scope="module")
def axes():
    t_s = build_time_axis(199, 500.0)
    fr = build_freq_axis(3.3, 600, 300)
    return t_s, fr, fr[150]


def test_weak_coupling_area_is_pi2_g2(axes):
    """Area of the excess decay rate of a weakly coupled defect equals pi^2 g^2 (within 10%)."""
    t_s, fr, f0 = axes
    tls = dict(f=np.array([f0]), g=np.array([40e3]), hwhm=np.array([1.5e6]), t1_tls=np.array([20e-6]))
    sim = simulate_map(fr, t_s, tls, 90.0, 0.035, 0.0, 1, noisy=False, col_jitter=0.0, offset=0.0, amp=1.0)
    gam = np.array([1 / fit_exp_decay(t_s, sim["Z"][:, i])[0] for i in range(len(fr))])
    win = np.abs(fr - f0) <= 60e6
    area = np.trapezoid((gam - np.median(gam[~win]))[win], fr[win])
    assert 0.9 <= area / (np.pi ** 2 * 40e3 ** 2) <= 1.1


def test_strong_coupling_oscillates_at_g(axes):
    """A 2 MHz splitting oscillates at 2 MHz (within 5%)."""
    t_s, fr, f0 = axes
    tls = dict(f=np.array([f0]), g=np.array([2e6]), hwhm=np.array([0.3e6]), t1_tls=np.array([20e-6]))
    sim = simulate_map(fr, t_s, tls, 90.0, 0.035, 0.0, 1, noisy=False, col_jitter=0.0)
    fine = (t_s >= 0.02e-6) & (t_s <= 3e-6)
    tf = t_s[fine]
    y = sim["Z"][fine, 150]
    y = y - np.polyval(np.polyfit(tf * 1e6, y, 3), tf * 1e6)
    spec = np.abs(np.fft.rfft(y * np.hanning(len(y)), len(y) * 16))
    freq = np.fft.rfftfreq(len(y) * 16, np.median(np.diff(tf))) / 1e6
    assert 0.95 <= freq[1:][np.argmax(spec[1:])] / 2.0 <= 1.05


@pytest.mark.parametrize("g_khz,tol", [(100, 0.12), (250, 0.12), (500, 0.2)])
def test_defect_density_matches_configuration(g_khz, tol):
    rng = np.random.default_rng(0)
    span = 0.7e9
    draws = [sample_population(span, 3.3e9, rng)["g"] for _ in range(400)]
    density = np.mean([(g >= g_khz * 1e3).sum() for g in draws]) / (span / 1e9)
    target = np.exp(np.interp(np.log(g_khz * 1e3), np.log(_G_NODES), np.log(_N_CUM)))
    assert abs(density / target - 1) <= tol


@pytest.mark.parametrize("lo,hi", [(0.3, 0.5), (0.85, 1.05)])
def test_noise_follows_the_measured_profile(lo, hi):
    grid = load_grids().iloc[0]
    rec = make_record(grid, 0.05, 5, noisy=True)
    diff = (rec["Z"] - rec["Z_clean"]).ravel()
    level = rec["Z_clean"].ravel()
    m = (level >= lo) & (level < hi)
    expected = np.mean(np.interp(level[m], NOISE.levels, NOISE.sigma)) * grid.noise_late_sigma / NOISE.sigma[NOISE.ref_index]
    assert abs(diff[m].std() / expected - 1) <= 0.05
