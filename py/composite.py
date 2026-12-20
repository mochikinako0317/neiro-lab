"""Stage 2: psychoacoustic composite model of dyad consonance, calibrated on human data.

Own implementation (from the published descriptions; no third-party code) of
  * interference: Hutchinson & Knopoff (1978) roughness with the Bigand/Mashinter kernel
    g(y) = (4y e^{1-4y})^2, y = df / (1.72 * fmean^0.65); amplitude exponent r
    (Marjieh et al. 2024 revise r and add a negative "slow beats" lobe below y < p);
  * harmonicity: Harrison & Pearce (2018) — pitch-class spectrum (Gaussian, sd 6.83 cents),
    cross-correlated with a 12-harmonic template (weights n^-0.75); harmonicity = KL divergence
    of the normalised virtual-pitch profile from uniform.

Stimulus spectra follow Marjieh et al. 2024 Methods (additive synthesis, base tone MIDI 55-65,
intervals 0-15 semitones):
  harmonic3db (Study 1A, 10 partials, 3 dB/oct), stretched/compressed (2A, gamma 2.1/1.9),
  pure (4A), five equal harmonics (4A "w3rd"), same without the 3rd (4A "wo3rd"),
  roll-off study (3, 10 partials, 0-15 dB/oct), bonang over a 4-equal-harmonic tone (2C).

Model features are averaged over base F0 and smoothed with the same 0.2-semitone Gaussian as
the behavioural curves. Weights are shared across experiments (one free intercept each).
"""
import os, sys, json
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data/raw/osf/ext/consonance-and-timbre-data/data-csv")
GRID = np.round(np.arange(0.0, 15.0 + 1e-9, 0.01), 2)      # semitones (as data/curves)
BW = 0.2
F0S = 440 * 2 ** ((np.arange(55, 66) - 69) / 12)


# ------------------------------------------------------------------ spectra
def harm(n, rolloff_db=0.0):
    k = np.arange(1, n + 1)
    return k.astype(float), 10 ** (-rolloff_db * np.log2(k) / 20)


def gamma_tone(gamma, n=10, rolloff_db=3.0):
    k = np.arange(1, n + 1)
    return gamma ** np.log2(k), 10 ** (-rolloff_db * np.log2(k) / 20)


BONANG = (np.array([1.0, 1.52, 3.46, 3.92]), np.ones(4))
SARON_LIKE = None  # placeholder (no measured spectrum used)

# (lower tone, upper tone) as (ratios, amplitudes)
STIM = {
    "harmonic": (harm(10, 3), harm(10, 3)),
    "stretched": (gamma_tone(2.1), gamma_tone(2.1)),
    "compressed": (gamma_tone(1.9), gamma_tone(1.9)),
    "pure": (harm(1), harm(1)),
    "w3rd": (harm(5), harm(5)),
    "wo3rd": ((np.array([1., 2, 4, 5]), np.ones(4)), (np.array([1., 2, 4, 5]), np.ones(4))),
    "bonang": (harm(4), BONANG),                 # Study 2C: upper bonang, lower 4 equal harmonics
    "bonang_x_bonang": (BONANG, BONANG),         # never measured: the prediction target
}
for ro in (2.5, 7.5, 12.5):
    STIM[f"rolloff{ro}"] = (harm(10, ro), harm(10, ro))

FILES = {"harmonic": "rating_dyh3dd.csv", "stretched": "rating_dys3dd.csv", "compressed": "rating_dyc3dd.csv",
         "pure": "pure_dyad_purdyrt.csv", "w3rd": "rating_w3rdd.csv", "wo3rd": "rating_wo3rdd.csv",
         "bonang": "gamelan_dyad_gamdyrt.csv"}


# ------------------------------------------------------------------ interference
def kernel(y, slow=None):
    g = (4 * y * np.exp(1 - 4 * y)) ** 2
    if slow is not None:
        p, q = slow
        m = y < p
        g = np.where(m, (y / p) * g - q * (1 - y / p) * (1 + np.sin(2 * np.pi * y / p - np.pi / 2)), g)
    return g


def roughness(lower, upper, cents, f0, r=2.0, slow=None):
    """Dyad interference for each interval in `cents` (array) at base f0."""
    (rl, al), (ru, au) = lower, upper
    fl = f0 * rl
    fu = f0 * ru[None, :] * 2 ** (cents[:, None] / 1200)          # (n, ku)
    F = np.concatenate([np.broadcast_to(fl, (len(cents), len(fl))), fu], 1)
    A = np.concatenate([al, au])
    i, j = np.triu_indices(F.shape[1], 1)
    df = np.abs(F[:, j] - F[:, i]); fm = (F[:, j] + F[:, i]) / 2
    y = df / (1.72 * fm ** 0.65)
    w = (A[i] * A[j]) ** (r / 2)
    return (w * kernel(y, slow)).sum(1) / (A ** r).sum()


# ------------------------------------------------------------------ harmonicity
PC = np.arange(1200)


def _pcs(ratios, amps, shift_cents, sd=6.83):
    v = np.zeros(1200)
    for f, a in zip(ratios, amps):
        c = (1200 * np.log2(f) + shift_cents) % 1200
        d = np.abs(PC - c); d = np.minimum(d, 1200 - d)
        v += a * np.exp(-0.5 * (d / sd) ** 2)
    return v


_T = _pcs(np.arange(1, 13), np.arange(1, 13) ** -0.75, 0.0)
_TF = np.conj(np.fft.rfft(_T))


def harmonicity(lower, upper, cents):
    out = np.empty(len(cents))
    sl = _pcs(*lower, 0.0)
    for n, c in enumerate(cents):
        s = sl + _pcs(*upper, c)
        prof = np.fft.irfft(np.fft.rfft(s) * _TF, n=1200)    # virtual-pitch profile (cross-corr.)
        prof = np.clip(prof, 1e-12, None); prof /= prof.sum()
        out[n] = np.sum(prof * np.log(prof * 1200))           # KL from uniform
    return out


# ------------------------------------------------------------------ smoothing / curves
def smooth_on_grid(y, grid=GRID, bw=BW):
    w = np.exp(-0.5 * ((grid[:, None] - grid[None, :]) / bw) ** 2)
    return (w @ y) / w.sum(1)


def features(name, r=2.0, slow=None, cache={}):
    key = (name, r, slow)
    if key in cache:
        return cache[key]
    lower, upper = STIM[name]
    cents = GRID * 100
    R = np.mean([roughness(lower, upper, cents, f0, r, slow) for f0 in F0S], 0)
    hk = (name, "H")
    if hk not in cache:
        cache[hk] = smooth_on_grid(harmonicity(lower, upper, cents))
    cache[key] = (smooth_on_grid(R), cache[hk])
    return cache[key]


def behaviour(name):
    """Participant-z smoothed behavioural curve (same recipe as py/curves.py)."""
    if name.startswith("rolloff"):
        ro = float(name[7:])
        d = pd.read_csv(os.path.join(RAW, "rolloff_dyad_rodyrt.csv")).rename(columns={"intervals": "v1"})
        g = d.groupby("participant_id")["rating"]
        d["z"] = (d.rating - g.transform("mean")) / g.transform("std").replace(0, np.nan)
        d = d[(d.rolloff >= ro - 2.5) & (d.rolloff < ro + 2.5)].dropna(subset=["z"])
    else:
        d = pd.read_csv(os.path.join(RAW, FILES[name]))
        g = d.groupby("participant_id")["rating"]
        d["z"] = (d.rating - g.transform("mean")) / g.transform("std").replace(0, np.nan)
        d = d.dropna(subset=["z"])
    x, z = d.v1.values, d.z.values
    w = np.exp(-0.5 * ((GRID[:, None] - x[None, :]) / BW) ** 2)
    return (w @ z) / w.sum(1)
