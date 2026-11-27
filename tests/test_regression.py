"""Detections of eight simulated maps (development and held-out grids, both scenarios), map by map.

benchmark_detections.json: the analysis behind the first submission (never regenerated).
benchmark_detections_midpoint.json: the current detectors (tests/golden/make_golden.py). If the current test fails after a change,
the numbers of the paper change too: rerun the scripts (docs/reproducing.md) and regenerate the file deliberately.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from tls_localization.benchmark import detect_all, load_grids, simulate, split_grids
from tls_localization.config import SCENARIOS, SEED_OFFSET

GOLDEN_DIR = Path(__file__).parent / "golden"
GOLDEN_V200 = json.load(open(GOLDEN_DIR / "benchmark_detections.json"))               # first submission (argmax), never regenerated
GOLDEN_CURRENT = json.load(open(GOLDEN_DIR / "benchmark_detections_midpoint.json"))   # written by golden/make_golden.py
DEVELOPMENT, HELD_OUT = split_grids(load_grids())


def _run(key, **kw):
    split, scenario, n = key.rsplit("_", 2)
    n = int(n)
    grids = DEVELOPMENT if split == "development" else HELD_OUT
    rec, seed = simulate(list(SCENARIOS).index(scenario), SCENARIOS[scenario], grids.iloc[n], n, SEED_OFFSET[split])
    return rec, detect_all(rec, seed, **kw)


@pytest.mark.parametrize("key", sorted(GOLDEN_V200))
def test_version_2_0_0_detections_are_reproducible(key):
    """localisation='argmax' returns the detections behind the first submission."""
    rec, out = _run(key, localisation="argmax")
    ref = GOLDEN_V200[key]
    assert len(rec["truth"]["f_hz"]) == ref["n_defects"]
    np.testing.assert_allclose(out["drf_k2.5"], ref["drf"], rtol=0, atol=1.0)
    np.testing.assert_allclose(out["cv2d_w31_f2_argmax"], ref["cv2d"], rtol=0, atol=1.0)


@pytest.mark.parametrize("key", sorted(GOLDEN_CURRENT))
def test_current_detections(key):
    """The default detectors (midpoint localisation) return the detections stored by golden/make_golden.py; the runs are the same as
    in the first submission, so the number of detections per map is unchanged."""
    rec, out = _run(key)
    ref = GOLDEN_CURRENT[key]
    np.testing.assert_allclose(out["drf_k2.5"], ref["drf"], rtol=0, atol=1.0)
    np.testing.assert_allclose(out["cv2d_w31_f2"], ref["cv2d"], rtol=0, atol=1.0)
    assert len(out["cv2d_w31_f2"]) == len(GOLDEN_V200[key]["cv2d"])


def test_defect_free_counts_of_the_2d_detector_match():
    ref = json.load(open(Path(__file__).parent / "golden" / "defect_free_2d_counts.json"))
    for scenario, counts in ref.items():
        index = list("AB").index(scenario)
        for n in range(3):
            rec, seed = simulate(index, SCENARIOS[scenario], DEVELOPMENT.iloc[n], n, SEED_OFFSET["defect_free_2d"], defect_free=True)
            assert len(detect_all(rec, seed, ks=())["cv2d_w31_f2"]) == counts[n]
