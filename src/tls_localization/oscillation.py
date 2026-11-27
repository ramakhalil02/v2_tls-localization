"""Strongly coupled defects, read from the oscillation of the population in the 4 ns rows (vacuum-Rabi oscillation at frequency g).

The Lorentzian strength of a weakly coupled defect is not defined for g of the order of the linewidth or larger. In the 4 ns rows (up to 2 us) such a defect
shows an oscillation of the population at the splitting, so a column is read by the position of the largest peak of its spectrum. A column counts as
oscillating only if the peak stands out of the spectrum (peak over median of the spectrum above 0.3 MHz, `rho`); the threshold is calibrated on simulated maps.
The splitting of a defect is the lowest oscillation frequency among the oscillating columns within +-3 channels of its detection, because the frequency of a
column detuned by D is sqrt(D^2 + g^2).
"""
import numpy as np

FINE = (0.02e-6, 2.0e-6)
Q_MIN_MHZ = 0.3
HALF = 3


def column_stat(tf, y):
    """(frequency of the largest spectral peak in MHz, peak over median of the spectrum) of one column of the fine rows."""
    dtf = np.median(np.diff(tf))
    y = y - np.polyval(np.polyfit(tf * 1e6, y, 3), tf * 1e6)
    F = np.abs(np.fft.rfft(y * np.hanning(len(y)), len(y) * 16))
    q = np.fft.rfftfreq(len(y) * 16, dtf) / 1e6
    m = q > Q_MIN_MHZ
    k = int(np.argmax(F[m]))
    return float(q[m][k]), float(F[m][k] / np.median(F[m]))


def detection_columns(t_s, Z, col, half=HALF):
    """Array (columns, 2) of (frequency, rho) for the columns within +-half channels of `col`."""
    fine = (t_s >= FINE[0]) & (t_s <= FINE[1])
    tf = t_s[fine]
    c0, c1 = max(col - half, 0), min(col + half + 1, Z.shape[1])
    return np.array([column_stat(tf, Z[fine, c]) for c in range(c0, c1)])


REF_OFFSETS = tuple(range(-12, -5)) + tuple(range(6, 13))     # reference columns, 6 to 12 channels away on both sides
G_MAX_MHZ = 5.0                                                # physical range of the splittings; larger values are pickup in the time rows
MAX_REF_FRACTION = 0.25                                         # an oscillation common to the neighbouring columns is not a property of the defect


def reference_columns(t_s, Z, col):
    """(frequency, rho) of the reference columns around `col`: a defect is local in frequency, a pickup in the time rows is not."""
    fine = (t_s >= FINE[0]) & (t_s <= FINE[1])
    tf = t_s[fine]
    cs = [col + o for o in REF_OFFSETS if 0 <= col + o < Z.shape[1]]
    return np.array([column_stat(tf, Z[fine, c]) for c in cs]) if cs else np.zeros((0, 2))


def strongly_coupled(stats, ref, rho_thr, g_min=1.0):
    """Splitting in MHz if the detection is a strongly coupled defect resolved by its oscillation (significant, local, within the physical range), else nan."""
    g, _ = resolve(stats, rho_thr)
    if not np.isfinite(g) or not (g_min <= g <= G_MAX_MHZ):
        return np.nan
    if len(ref) and np.mean(ref[:, 1] >= rho_thr) > MAX_REF_FRACTION:
        return np.nan
    return g


def resolve(stats, rho_thr):
    """(splitting in MHz or nan, largest rho) of one detection, given the (frequency, rho) of its columns."""
    ok = stats[:, 1] >= rho_thr
    return (float(stats[ok, 0].min()) if ok.any() else np.nan), float(stats[:, 1].max())
