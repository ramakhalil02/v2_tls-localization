"""Contiguous runs of a boolean mask and the position of the maximum in each run."""
import numpy as np


def runs(mask):
    """Index pairs (first, last) of the contiguous True stretches of a boolean sequence."""
    out, start = [], None
    for i, a in enumerate(mask):
        if a and start is None:
            start = i
        elif (not a) and start is not None:
            out.append((start, i - 1))
            start = None
    if start is not None:
        out.append((start, len(mask) - 1))
    return out


def run_centres(regions, freqs):
    """Middle of each run, in Hz (not snapped to a channel). For a broad, split feature such as the chevron of a strongly coupled
    defect the maximum of the significance sits on a flank, the middle of the run on the resonance."""
    return np.array([0.5 * (freqs[a] + freqs[b]) for a, b in regions], dtype=float)


def localise(regions, curve, freqs, rule):
    """Frequencies of the detections: rule 'midpoint' (middle of the run) or 'argmax' (maximum of `curve` in the run)."""
    if rule == "midpoint":
        return run_centres(regions, freqs)
    if rule == "argmax":
        return freqs[peak_positions(regions, curve)]
    raise ValueError(f"unknown localisation rule: {rule!r}")


def peak_positions(regions, curve):
    """Index of the maximum of `curve` inside each region."""
    return np.array([a + int(np.argmax(curve[a:b + 1])) for a, b in regions], dtype=int)
