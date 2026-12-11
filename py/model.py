"""Scale likelihood model: F(S) = M(S) + beta * H_c(S)  (see docs/PREREG.md).

Scales are step vectors in cents summing to PERIOD. Curves are consonance values on a
1-cent grid over 0..1500 cents (index = cents).
"""
import os
import numpy as np, pandas as pd
from scipy.special import log_ndtr, gammaln, logsumexp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PERIOD = 1200.0
SIGMA, L_MEL = 54.0, 13            # McBride et al. 2024 Interval Spacing (fixed)
BETAS = np.concatenate([[0.0], np.logspace(0, 3, 30)])   # 31-point grid
TIMBRES = ["harmonic", "stretched", "compressed", "bonang", "pure"]


# ---------------------------------------------------------------- curves
def load_curve(t):
    return pd.read_csv(os.path.join(ROOT, f"data/curves/consonance_{t}.csv"))["z"].values


def load_boot(t):
    return np.load(os.path.join(ROOT, f"results/cache/boot_{t}.npy")).astype(float)


# ---------------------------------------------------------------- scales
def load_scales():
    d = pd.read_csv(os.path.join(ROOT, "data/raw/damusc/measured_scales.csv"))
    d["steps"] = d.Intervals.str.split(";").apply(lambda x: np.array([float(v) for v in x]))
    d["k"] = d.steps.apply(len)
    d["span"] = d.steps.apply(np.sum)
    d = d[d.k.isin([5, 7]) & (d.span >= 1100) & (d.span <= 1300)].copy()
    d = d.drop_duplicates(subset="Intervals", keep="first")
    d["steps_n"] = d.apply(lambda r: r.steps * PERIOD / r.span, axis=1)
    indo = d.Country.eq("Indonesia")
    name = d.Name.fillna("")
    d["set"] = "other"
    d.loc[indo & d.k.eq(5) & (d.Culture.eq("Gamelan") | name.str.contains("lendro"))
          & ~name.str.contains("elog"), "set"] = "S"
    d.loc[indo & d.k.eq(7), "set"] = "P"
    d.loc[~indo, "set"] = "C"
    d["idiophone"] = d.Inst_type.eq("Idiophone")
    return d.reset_index(drop=True)


# ---------------------------------------------------------------- scores
def melody(steps):
    """steps: (..., k) cents -> sum_s L log Phi(I/2sigma)."""
    return (L_MEL * log_ndtr(steps / (2 * SIGMA))).sum(-1)


def pair_intervals(steps, period=PERIOD):
    """All ordered-pair intervals (mod period), shape (..., k(k-1))."""
    k = steps.shape[-1]
    pos = np.concatenate([np.zeros(steps.shape[:-1] + (1,)), np.cumsum(steps[..., :-1], -1)], -1)
    i, j = np.where(~np.eye(k, dtype=bool))
    return np.mod(pos[..., j] - pos[..., i], period)


def harmony(steps, curve, period=PERIOD):
    iv = pair_intervals(steps, period)
    idx = np.clip(np.rint(iv).astype(int), 0, len(curve) - 1)
    return curve[idx].mean(-1)


# ---------------------------------------------------------------- normaliser
class Simplex:
    """Importance samples on the k-simplex (period-scaled) for log Z(beta)."""

    def __init__(self, k, n=400_000, alpha=8.0, seed=0):
        rng = np.random.default_rng(seed + k)
        n1 = n // 2
        x = np.concatenate([rng.dirichlet(np.ones(k), n1), rng.dirichlet(np.full(k, alpha), n - n1)])
        lu = gammaln(k)  # log density of uniform Dirichlet(1)
        la = gammaln(k * alpha) - k * gammaln(alpha) + (alpha - 1) * np.log(x).sum(1)
        lq = np.logaddexp(np.log(0.5) + lu, np.log(0.5) + la)
        self.k, self.x = k, x * PERIOD
        self.logw = lu - lq                     # uniform / proposal
        self.M = melody(self.x)
        self._H = {}

    def H(self, key, curve):
        if key not in self._H:
            self._H[key] = harmony(self.x, curve)
        return self._H[key]

    def logZ(self, beta, Hs):
        a = self.logw + self.M + beta * Hs
        return logsumexp(a) - np.log(len(a))

    def ess(self, beta, Hs):
        a = self.logw + self.M + beta * Hs
        w = np.exp(a - a.max())
        return w.sum() ** 2 / (w ** 2).sum()


def dlogp(steps_list, ks, curve, beta, sims, key):
    """delta log P for each scale (list of step arrays, possibly mixed k)."""
    out = np.empty(len(steps_list))
    for k in np.unique(ks):
        m = ks == k
        X = np.stack([s for s, mm in zip(steps_list, m) if mm])
        Hs = sims[k].H(key, curve)
        out[m] = melody(X) + beta * harmony(X, curve) - sims[k].logZ(beta, Hs)
    return out


def culture_mean(v, cultures):
    return pd.Series(v).groupby(np.asarray(cultures)).mean().mean()


# ---------------------------------------------------------------- SMC normaliser
def smc_logZ(k, curve, betas_out=BETAS, n=20000, n_temps=300, n_mh=3, seed=0, period=PERIOD,
             return_particles=False):
    """log Z(beta) for beta in betas_out via annealed SMC from pi_0 ∝ exp(M) (uniform base).

    Z(beta) = E_uniform[exp(M + beta H)].  Z(0) from importance sampling (ESS ~ 2e5).
    Returns array aligned with betas_out (and final particles per beta if requested).
    """
    rng = np.random.default_rng(seed)
    sim = Simplex(k, seed=seed)
    a0 = sim.logw + sim.M
    logZ0 = logsumexp(a0) - np.log(len(a0))
    p = np.exp(a0 - a0.max()); p /= p.sum()
    X = sim.x[rng.choice(len(p), n, p=p)].copy()
    Mx, Hx = melody(X), harmony(X, curve, period)
    sched = np.unique(np.concatenate([[0.0], np.logspace(-1, np.log10(max(betas_out.max(), 1)), n_temps),
                                      betas_out]))
    logW = np.full(n, -np.log(n)); logZ = logZ0
    out = {0.0: logZ0}; parts = {}
    for b_old, b in zip(sched[:-1], sched[1:]):
        inc = (b - b_old) * Hx
        lz = logsumexp(logW + inc)
        logZ += lz
        logW = logW + inc - lz
        ess = 1.0 / np.exp(logsumexp(2 * logW))
        if ess < n / 2:
            idx = rng.choice(n, n, p=np.exp(logW))
            X, Mx, Hx = X[idx], Mx[idx], Hx[idx]
            logW = np.full(n, -np.log(n))
        for _ in range(n_mh):   # Metropolis: move mass between two random steps
            i = rng.integers(0, k, n); j = (i + rng.integers(1, k, n)) % k
            s = rng.choice([3.0, 12.0, 40.0], n)
            dlt = rng.normal(0, 1, n) * s
            Y = X.copy(); r = np.arange(n)
            Y[r, i] += dlt; Y[r, j] -= dlt
            ok = (Y > 0).all(1)
            My, Hy = melody(Y), harmony(Y, curve, period)
            acc = ok & (np.log(rng.random(n)) < (My + b * Hy) - (Mx + b * Hx))
            X[acc], Mx[acc], Hx[acc] = Y[acc], My[acc], Hy[acc]
        if np.any(np.isclose(betas_out, b)):
            out[float(b)] = logZ
            if return_particles:
                parts[float(b)] = (X.copy(), np.exp(logW))
    res = np.array([out[min(out, key=lambda z: abs(z - bb))] for bb in betas_out])
    return (res, parts) if return_particles else res
