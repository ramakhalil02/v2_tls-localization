import numpy as np
import pandas as pd

from tls_localization.matching import match_one_to_one, matched_fraction_vs_chance, shifted_list
from tls_localization.stats import device_bootstrap_ci, group_values, stratified_permutation_p


def test_matching_is_one_to_one_and_respects_tolerance():
    a = np.array([10.0, 11.0, 50.0])
    b = np.array([10.5, 80.0])
    pairs = match_one_to_one(a, b, 2.0)
    assert pairs == [(0, 0)]                      # the second entry of `a` finds its neighbour already used
    assert match_one_to_one(a, np.array([]), 2.0) == []


def test_identical_lists_match_above_chance():
    rng = np.random.default_rng(0)
    f = np.sort(rng.uniform(3.3e9, 4.0e9, 15))
    obs, chance, p = matched_fraction_vs_chance(f, f.copy(), 3.3e9, 4.0e9, 5e6, rng)
    assert obs == 1.0 and chance < 0.3 and p < 0.05


def test_shifted_list_stays_inside_the_range():
    rng = np.random.default_rng(1)
    f = np.array([3.4e9, 3.9e9])
    s = shifted_list(f, 3.3e9, 4.0e9, rng)
    assert np.all((s >= 3.3e9) & (s <= 4.0e9))


def _table(effect, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for dev in range(6):
        for grp, n in (("Untrimmed", 4), ("Trimmed", 3)):
            for _ in range(n):
                rows.append(dict(dev=f"d{dev}", group=grp, x=10 + 3 * rng.standard_normal() + dev + (effect if grp == "Trimmed" else 0)))
    return pd.DataFrame(rows)


def test_stratified_permutation_detects_an_effect_and_not_its_absence():
    mean = lambda d: d.x.mean()
    p_null = stratified_permutation_p(_table(0.0), mean, np.random.default_rng(2), n=500)
    p_eff = stratified_permutation_p(_table(8.0), mean, np.random.default_rng(2), n=500)
    assert p_null > 0.05 and p_eff < 0.01


def test_device_bootstrap_interval_contains_the_true_ratio():
    d = _table(0.0)
    lo, hi = device_bootstrap_ci(d, lambda x: x.x.mean(), "T/U", np.random.default_rng(3), n_boot=300)
    assert lo < 1.0 < hi
    u, t = group_values(d, lambda x: x.x.mean())
    assert lo < t / u < hi
