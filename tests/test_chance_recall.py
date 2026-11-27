import numpy as np

from tls_localization.benchmark import chance_corrected_recall, load_grids, simulate, split_grids
from tls_localization.config import SCENARIOS


def _maps(n=8):
    dev, _ = split_grids(load_grids())
    out = []
    for n_ in range(n):
        rec, _ = simulate(1, SCENARIOS["B"], dev.iloc[n_], n_, 0)
        out.append(dict(f0=rec["f0"], span=rec["span"], truth=rec["truth"]))
    return out


def test_random_detections_have_no_excess_recall():
    rng = np.random.default_rng(0)
    maps = _maps()
    for m in maps:
        m["detections"] = {"random": rng.uniform(m["f0"], m["f0"] + m["span"], 15)}
    t = chance_corrected_recall(maps, "random", np.random.default_rng(1), n_shifts=10, n_boot=200).set_index("g_bin_khz")
    for b in ("50-100", "100-200"):
        assert t.loc[b, "ci_lo"] <= 0 <= t.loc[b, "ci_hi"] and abs(t.loc[b, "excess"]) < 0.15


def test_detections_at_the_defects_have_large_excess_recall():
    maps = _maps()
    for m in maps:
        m["detections"] = {"perfect": m["truth"]["f_hz"][m["truth"]["g_hz"] >= 100e3]}
    t = chance_corrected_recall(maps, "perfect", np.random.default_rng(1), n_shifts=10, n_boot=200).set_index("g_bin_khz")
    assert t.loc["200-500", "recall"] > 0.9 and t.loc["200-500", "excess"] > 0.5 and t.loc["200-500", "ci_lo"] > 0.3
    assert t.loc["30-50", "recall"] < 0.5
