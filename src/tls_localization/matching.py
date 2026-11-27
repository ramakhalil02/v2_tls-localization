"""Cross-method matching of detection lists, and the chance level of a coincidence."""
import numpy as np


def match_one_to_one(a, b, tol):
    """Greedy one-to-one association of the entries of `a` with their nearest unused entry of `b` within `tol`.
    Returns a list of index pairs (i, j)."""
    used, pairs = set(), []
    for i, f in enumerate(a):
        if len(b) == 0:
            break
        dd = np.abs(b - f)
        j = int(np.argmin(dd))
        if dd[j] <= tol and j not in used:
            used.add(j)
            pairs.append((i, j))
    return pairs


def shifted_list(f, fmin, fmax, rng):
    """Detections `f` shifted cyclically by a random offset within the tuning range (the null for a coincidence)."""
    span = fmax - fmin
    return fmin + np.mod(f - fmin + rng.uniform(0, span), span)


def matched_fraction_vs_chance(f_ref, f_other, fmin, fmax, tol, rng, n_shifts=150):
    """Fraction of `f_ref` matched by `f_other` within tol, the mean fraction for randomly shifted `f_other`, and the one-sided
    permutation p-value of the observed fraction."""
    obs = len(match_one_to_one(f_ref, f_other, tol)) / len(f_ref)
    null = np.array([len(match_one_to_one(f_ref, shifted_list(f_other, fmin, fmax, rng), tol)) / len(f_ref) for _ in range(n_shifts)])
    return obs, float(null.mean()), float((np.sum(null >= obs) + 1) / (n_shifts + 1))
