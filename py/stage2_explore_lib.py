import numpy as np


def fourier5(c):
    """Equal-5 alignment of a consonance curve, excluding the unison:
    (mean of c at 240, 480, 720, 960 cents - mean of c over the octave) / SD over the octave.
    (Up to the unison term this is the sum of the curve's cosine components at 5, 10, ... cycles/octave.)"""
    co = c[:1200]
    return float((co[[240, 480, 720, 960]].mean() - co.mean()) / co.std())


def align5(pcs, w, excl=50):
    """5-fold alignment of a set of coincidence intervals (pitch classes), excluding octave classes."""
    pcs, w = np.asarray(pcs).ravel(), np.asarray(w).ravel()
    m = np.minimum(pcs, 1200 - pcs) > excl
    return float((w[m] * np.cos(2 * np.pi * 5 * pcs[m] / 1200)).sum() / w[m].sum())
