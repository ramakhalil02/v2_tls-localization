"""Strength-resolved comparison of trimmed and untrimmed qubits: defects per GHz above a strength, with bands from a bootstrap over devices, the trimmed / untrimmed ratio
and one curve-level test (largest |log ratio| over the common strength range, group label permuted within devices).

    python scripts/08_strength_curves.py
Common range: 1e11 Hz^2 to the saturation of the calibrated 2D-CV strength; the 1D-DRF area (Lorentzian, significant fits) is shown in the same range.
The three thresholds of the 1D area above the common range are reported as post hoc (chosen after the curves had been seen) and are not valid measures of strength
(the Lorentzian does not describe defects with g above about 340 kHz).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[1] / "results"
maps = pd.read_csv(R / "experiment" / "maps.csv")
L = maps[maps.long_map].reset_index(drop=True)
det = pd.read_csv(R / "experiment" / "detections.csv")
det = det[det.long_map]
sat = 10 ** json.load(open(R / "benchmark" / "strength_calibration.json"))["log10_strength"][-1]
rng = np.random.default_rng(31)
grp = (L.group.values == "Trimmed")
dev = L.dev.values
span = L.span_GHz.values
devs = np.unique(dev)
dev_idx = {d: np.where(dev == d)[0] for d in devs}
N_BOOT, N_PERM = 2000, 4000


def counts(method, col, sel, grid):
    d = det[(det.method == method) & sel(det)]
    d = d[d[col] > 0]
    out = np.zeros((len(L), len(grid)))
    pos = {u: i for i, u in enumerate(L.uuid)}
    for u, x in d.groupby("uuid"):
        v = np.log10(x[col].values)
        out[pos[u]] = [(v >= t).sum() for t in grid]
    return out


def group_curves(C, idx, g):
    u, t = idx[~g[idx]], idx[g[idx]]
    return C[u].sum(0) / span[u].sum(), C[t].sum(0) / span[t].sum()


def analyse(label, C, grid, valid):
    idx = np.arange(len(L))
    u, t = group_curves(C, idx, grp)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = t / u
    bu, bt = [], []
    for _ in range(N_BOOT):
        ii = np.concatenate([dev_idx[d] for d in rng.choice(devs, len(devs))])
        a, b = group_curves(C, ii, grp)
        bu.append(a)
        bt.append(b)
    bu, bt = np.array(bu), np.array(bt)
    with np.errstate(divide="ignore", invalid="ignore"):
        br = bt / bu
    stat = lambda r: np.nanmax(np.abs(np.log(r[valid])))
    obs = stat(ratio)
    null = []
    for _ in range(N_PERM):
        g = grp.copy()
        for d in devs:
            g[dev_idx[d]] = rng.permutation(grp[dev_idx[d]])
        a, b = group_curves(C, idx, g)
        with np.errstate(divide="ignore", invalid="ignore"):
            null.append(stat(b / a))
    df = pd.DataFrame(dict(method=label, log10_I=grid, untrimmed=u, trimmed=t, untrimmed_lo=np.percentile(bu, 2.5, 0), untrimmed_hi=np.percentile(bu, 97.5, 0), trimmed_lo=np.percentile(bt, 2.5, 0),
                           trimmed_hi=np.percentile(bt, 97.5, 0), ratio=ratio, ratio_lo=np.nanpercentile(br, 2.5, 0), ratio_hi=np.nanpercentile(br, 97.5, 0)))
    return df, dict(statistic=float(obs), p_curve=float((np.sum(np.array(null) >= obs) + 1) / (N_PERM + 1)))


grid2 = np.linspace(11.0, np.log10(sat), 41)
frames, tests = [], {}
for label, method, col, sel in (("1D-DRF", "1D-DRF", "I", lambda d: d.sig == True), ("2D-CV", "2D-CV", "I_cal", lambda d: d.I_cal.notna())):   # noqa: E712
    C = counts(method, col, sel, grid2)
    df, t = analyse(label, C, grid2, np.ones(len(grid2), bool))
    frames.append(df)
    tests[label] = t
pd.concat(frames).to_csv(R / "experiment" / "strength_curves.csv", index=False)
# post hoc tail of the 1D area, outside the range in which the Lorentzian is valid
tail = []
gt = np.array([12.0, np.log10(2e12), np.log10(5e12)])
C = counts("1D-DRF", "I", lambda d: d.sig == True, gt)  # noqa: E712
for k, thr in enumerate(("1e12", "2e12", "5e12")):
    per_q = C[:, k] / span
    u, t = per_q[~grp].mean(), per_q[grp].mean()
    bs = []
    for _ in range(N_BOOT):
        ii = np.concatenate([dev_idx[d] for d in rng.choice(devs, len(devs))])
        a, b = per_q[ii][~grp[ii]], per_q[ii][grp[ii]]
        bs.append(b.mean() / a.mean() if a.mean() > 0 else np.nan)
    null = []
    for _ in range(N_PERM):
        g = grp.copy()
        for d in devs:
            g[dev_idx[d]] = rng.permutation(grp[dev_idx[d]])
        null.append(np.log(per_q[g].mean() / per_q[~g].mean()))
    tail.append(dict(threshold=thr, untrimmed_per_GHz=u, trimmed_per_GHz=t, ratio=t / u, ci_lo=np.nanpercentile(bs, 2.5), ci_hi=np.nanpercentile(bs, 97.5), p_strat=float((np.sum(np.abs(null) >= abs(np.log(t / u))) + 1) / (N_PERM + 1)),
                     n_untrimmed=int(C[~grp, k].sum()), n_trimmed=int(C[grp, k].sum())))
pd.DataFrame(tail).to_csv(R / "experiment" / "strength_tail_1d_post_hoc.csv", index=False)
json.dump(dict(common_range_hz2=[1e11, sat], tests=tests), open(R / "experiment" / "strength_curve_test.json", "w"), indent=1)
print(json.dumps(tests, indent=1))
print(pd.DataFrame(tail).round(3).to_string(index=False))
