"""Group comparison of qubits that are not independent: they sit on a few devices.

Both procedures respect the device structure: the permutation test shuffles the group label only within a device, and the
bootstrap resamples devices (and then qubits within device and group).
"""
import numpy as np
import pandas as pd


def group_values(d, fn):
    """(untrimmed, trimmed) value of the statistic fn on the two groups of the table d."""
    return fn(d[d.group == "Untrimmed"]), fn(d[d.group == "Trimmed"])


def stratified_permutation_p(d, fn, rng, n=2000):
    """Two-sided p-value of fn(untrimmed) - fn(trimmed), averaged over devices (weighted by qubits), with the group label
    permuted within each device."""
    def diff(dd):
        s = []
        for _, g in dd.groupby("dev"):
            a, b = g[g.group == "Untrimmed"], g[g.group == "Trimmed"]
            if len(a) and len(b):
                s.append((fn(a) - fn(b), len(g)))
        return sum(x * w for x, w in s) / sum(w for _, w in s)
    obs = diff(d)
    null = []
    for _ in range(n):
        dd = d.copy()
        dd["group"] = dd.groupby("dev").group.transform(lambda s: rng.permutation(s.values))
        null.append(diff(dd))
    return (np.sum(np.abs(null) >= abs(obs)) + 1) / (n + 1)


def device_bootstrap_ci(d, fn, kind, rng, n_boot=700):
    """95% interval of the trimmed/untrimmed ('T/U') or untrimmed/trimmed ('U/T') ratio of fn, resampling devices."""
    devs = d.dev.unique()
    out = []
    for _ in range(n_boot):
        parts = []
        for dv in rng.choice(devs, len(devs)):
            g = d[d.dev == dv]
            for grp in ("Untrimmed", "Trimmed"):
                s = g[g.group == grp]
                if len(s):
                    parts.append(s.iloc[rng.integers(0, len(s), len(s))])
        bb = pd.concat(parts)
        try:
            u, t = group_values(bb, fn)
            out.append(t / u if kind == "T/U" else u / t)
        except Exception:
            pass
    return np.nanpercentile(out, [2.5, 97.5])
