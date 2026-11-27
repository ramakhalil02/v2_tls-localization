"""A synthetic dataset in the experimental JSON format goes through the loader and the per-map analysis."""
import numpy as np
import pytest

from tls_localization import experiment as ex
from tls_localization.io import load_swap_maps_from_root
from tls_localization.synthetic import write_example_dataset


@pytest.mark.slow
def test_example_dataset_round_trip(tmp_path):
    files = write_example_dataset(tmp_path, n_per_group=2, n_devices=2)
    assert len(files) == 4
    records = load_swap_maps_from_root(tmp_path)
    assert [r["group"] for r in records] == ["Trimmed"] * 2 + ["Untrimmed"] * 2 or sorted({r["group"] for r in records}) == ["Trimmed", "Untrimmed"]
    assert all(r["Z"].shape == (len(r["t_s"]), len(r["freqs"])) and np.all(np.diff(r["freqs"]) > 0) for r in records)
    rng = np.random.default_rng(11)
    results = {r["uuid"]: ex.analyse_map(r, rng) for r in records}
    cal = dict(log10_score=[9.0, 10.0, 11.0, 12.0], log10_strength=[10.5, 11.0, 11.8, 12.0])
    D, DET = ex.build_tables(results, calibration=cal)
    assert all(len(r["S_cv"]) == len(r["f_cv"]) for r in results.values())
    assert {"L2d_kHz", "Itot_cal_per_GHz", "n_cal11"} <= set(D.columns) and (D.L2d_kHz > 0).all() and DET.loc[DET.method == "2D-CV", "I_cal"].notna().all()
    assert len(D) == 4 and D.long_map.all() and set(D.dev) == {"SYNTHETIC-DEVICE-1", "SYNTHETIC-DEVICE-2"}
    assert (D.n_drf > 0).all() and (D.n_cv > 0).all()
    assert set(DET.method) == {"1D-DRF", "2D-CV"}
