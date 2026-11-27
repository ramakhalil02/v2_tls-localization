import numpy as np

from tls_localization import replication as rp
from tls_localization.strength import apply_score_calibration, fit_score_calibration


def test_halves_split_the_rows():
    rec = dict(Z=np.arange(20.0).reshape(10, 2), t_s=np.arange(10.0), freqs=np.array([1.0, 2.0]))
    a, b = rp.halves(rec)
    assert a["Z"].shape == (5, 2) and list(a["t_s"]) == [0, 2, 4, 6, 8] and list(b["t_s"]) == [1, 3, 5, 7, 9]


def _maps(shift=0.0, n=6, seed=0):
    rng = np.random.default_rng(seed)
    maps = {}
    for i in range(n):
        f = np.sort(rng.uniform(3.3e9, 4.0e9, 12))
        maps[("A", i)] = dict(f0=3.3e9, span=0.7e9, halves=[dict(f1=f, f2=f, I1=10 ** rng.uniform(10, 12, 12), S2=10 ** rng.uniform(10, 12, 12)),
                                                              dict(f1=f + shift, f2=f + shift, I1=10 ** rng.uniform(10, 12, 12), S2=10 ** rng.uniform(10, 12, 12))])
    return maps


def test_identical_detections_reappear_and_unrelated_ones_do_not():
    same = rp.reappearance_table(_maps(0.0), np.random.default_rng(1), n_shifts=10, n_boot=50).set_index("pair")
    assert same.loc["1D-DRF -> 1D-DRF", "reappear"] == 1.0 and same.loc["1D-DRF -> 1D-DRF", "chance"] < 0.5
    moved = rp.reappearance_table(_maps(40e6), np.random.default_rng(1), n_shifts=10, n_boot=50).set_index("pair")
    assert moved.loc["1D-DRF -> 1D-DRF", "reappear"] < 0.5 < same.loc["1D-DRF -> 1D-DRF", "reappear"]


def test_strength_agreement_of_identical_estimates_is_one():
    maps = _maps()
    for m in maps.values():
        m["halves"][1]["I1"], m["halves"][1]["S2"] = m["halves"][0]["I1"], m["halves"][0]["S2"]
    t = rp.strength_agreement_table({"x": maps}).set_index("comparison")
    assert t.loc["1D-DRF area, half against half", "pearson_r_log"] > 0.999


def test_score_calibration_is_monotone_and_saturates():
    rng = np.random.default_rng(0)
    true = 10 ** rng.uniform(10.5, 12.5, 400)
    score = np.minimum(true, 1e11 * (1 + np.log10(true / 1e11))) * 10 ** rng.normal(0, 0.1, 400)
    cal = fit_score_calibration(score, true)
    assert np.all(np.diff(cal["log10_strength"]) >= 0)
    est = apply_score_calibration(np.array([2e10, 2e11, 1e13]), cal)
    assert est[0] < est[1] <= est[2] and est[2] == est[2]
