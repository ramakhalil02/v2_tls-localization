"""Shared helpers of the scripts: paths, a resumable cache, the selected parameters."""
import json
import os
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
RESULTS = Path(os.environ.get("TLS_RESULTS", ROOT / "results"))     # set TLS_RESULTS to write somewhere else


def out_dir(name, quick=False):
    """results/<name>, or results/quick/<name> for --quick runs (which never overwrite the real results)."""
    d = (RESULTS / "quick" if quick else RESULTS) / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def cached(name, fn, quick=False):
    """Run fn() once and keep the result in results/cache (not tracked by git); delete the file to recompute."""
    d = RESULTS / "cache"
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{name}{'_quick' if quick else ''}.pkl"
    if path.exists():
        return pickle.load(open(path, "rb"))
    value = fn()
    pickle.dump(value, open(path, "wb"))
    return value


def selected_parameters(quick=False):
    """Parameters chosen by scripts/02_select_parameters.py (defaults of config.py if that script has not been run)."""
    from tls_localization.config import CV2D, DRF
    p = dict(drf_k=DRF.k, cv2d_window=CV2D.window, cv2d_floor_khz=CV2D.floor_khz)
    f = (RESULTS / "quick" if quick else RESULTS) / "selection" / "selected_parameters.json"
    if f.exists():
        p.update(json.load(open(f)))
    return p


def cv2d_name(p):
    return f"cv2d_w{p['cv2d_window']}_f{p['cv2d_floor_khz']:g}"


def drf_name(p):
    return f"drf_k{p['drf_k']:g}"
