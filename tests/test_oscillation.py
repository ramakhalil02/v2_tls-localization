"""The oscillation-based reading of strongly coupled defects."""
import numpy as np

from tls_localization.oscillation import G_MAX_MHZ, column_stat, resolve, strongly_coupled


def trace(f_mhz, n=496, noise=0.03, seed=0):
    t = np.arange(2, n + 2) * 4e-9
    rng = np.random.default_rng(seed)
    return t, 0.5 + 0.25 * np.cos(2 * np.pi * f_mhz * 1e6 * t) * np.exp(-t / 2e-6) + noise * rng.standard_normal(len(t))


def test_oscillation_frequency_is_recovered():
    for f in (1.5, 2.0, 3.0):
        t, y = trace(f)
        g, rho = column_stat(t, y)
        assert abs(g - f) < 0.15 * f and rho > 10


def test_noise_is_not_significant():
    rhos = [column_stat(*[trace(2.0, noise=0.05, seed=s)[0], 0.5 + 0.05 * np.random.default_rng(s).standard_normal(496)])[1] for s in range(40)]
    assert np.median(rhos) < 8


def test_resolve_takes_the_lowest_significant_column():
    stats = np.array([[3.0, 30.0], [1.4, 25.0], [0.9, 2.0], [2.2, 40.0]])
    g, rho = resolve(stats, 17.0)
    assert g == 1.4 and rho == 40.0
    assert np.isnan(resolve(stats, 100.0)[0])


def test_strongly_coupled_needs_a_local_oscillation_in_the_physical_range():
    stats = np.array([[1.4, 30.0], [2.0, 25.0]])
    clean = np.array([[1.0, 2.0]] * 14)
    common = np.array([[1.4, 30.0]] * 14)                     # pickup: the neighbouring columns oscillate too
    assert strongly_coupled(stats, clean, 17.0) == 1.4
    assert np.isnan(strongly_coupled(stats, common, 17.0))
    assert np.isnan(strongly_coupled(np.array([[0.7, 40.0]]), clean, 17.0))            # below the validity of the estimator
    assert np.isnan(strongly_coupled(np.array([[G_MAX_MHZ + 1, 40.0]]), clean, 17.0))  # above the physical range
