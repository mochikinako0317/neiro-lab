"""Robustness R1-R3 (preregistered) + post-hoc specificity tests (surrogate curves, other timbres).

All at fixed beta_h from results/primary.json; k=5 log Z by importance sampling (ESS reported).
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from model import *
from primary import dlogp_matrix, boot_ci

rng = np.random.default_rng(777)
R = json.load(open(os.path.join(ROOT, "results/primary.json")))
BH = R["beta_h"]
d = load_scales()
S = (d.set == "S").values
XS = np.stack(d.steps_n[S].values)
sim5 = Simplex(5, n=1_000_000, seed=5)


def S_dlogp(curve, beta=BH, key=None):
    Hs = harmony(sim5.x, curve)
    lz = sim5.logZ(beta, Hs)
    return melody(XS) + beta * harmony(XS, curve) - lz, sim5.ess(beta, Hs)


MEL = melody(XS) - sim5.logZ(0, np.zeros(len(sim5.x)))
out = {"beta_h": BH}

# ---- R1: bootstrap curve replicates
bh, bb = load_boot("harmonic"), load_boot("bonang")
r1 = []
for i in range(len(bh)):
    dh, _ = S_dlogp(bh[i]); db, _ = S_dlogp(bb[i])
    r1.append(((db - dh).mean(), (db - MEL).mean()))
r1 = np.array(r1)
out["R1"] = {"n": len(r1), "H1a_sign_kept": float((r1[:, 0] > 0).mean()), "H2_sign_kept": float((r1[:, 1] > 0).mean()),
             "H1a_range": [float(r1[:, 0].min()), float(r1[:, 0].max())],
             "H2_range": [float(r1[:, 1].min()), float(r1[:, 1].max())]}

# ---- R2: beta grid (uses SMC log Z tables cached by primary.py; k=5 only)
lzh = np.load(os.path.join(ROOT, "results/cache/logZ_harmonic.npz"))["k5"]
lzb = np.load(os.path.join(ROOT, "results/cache/logZ_bonang.npz"))["k5"]
ch, cb = load_curve("harmonic"), load_curve("bonang")
Mh, Hh, Hb = melody(XS), harmony(XS, ch), harmony(XS, cb)
r2 = [(float(b), float(((Mh + b * Hb - zb) - (Mh + b * Hh - zh)).mean()), float(((Mh + b * Hb - zb) - MEL).mean()))
      for b, zh, zb in zip(BETAS, lzh, lzb)]
out["R2"] = {"beta_H1a_H2": r2,
             "H1a_positive_betas": [b for b, x, _ in r2 if x > 0 and b > 0],
             "H2_positive_betas": [b for b, _, y in r2 if y > 0 and b > 0]}

# ---- R3: theory (Plomp-Levelt / Sethares) curves from the actual stimulus spectra
def spectrum(kind, f0):
    if kind == "harm10":
        n = np.arange(1, 11); return f0 * n, 10 ** (-3 * np.log2(n) / 20)
    if kind == "harm4":
        n = np.arange(1, 5); return f0 * n, np.ones(4)
    if kind == "bonang":
        return f0 * np.array([1, 1.52, 3.46, 3.92]), np.ones(4)
    if kind == "stretched":
        n = np.arange(1, 11); return f0 * 2.1 ** np.log2(n), 10 ** (-3 * np.log2(n) / 20)


def pl_diss(fa, aa, fb, ab):
    f1, f2 = np.meshgrid(fa, fb); a1, a2 = np.meshgrid(aa, ab)
    fmin = np.minimum(f1, f2); s = 0.24 / (0.0207 * fmin + 18.96); df = np.abs(f2 - f1)
    return (np.minimum(a1, a2) * (np.exp(-3.51 * s * df) - np.exp(-5.75 * s * df))).sum()


def theory_curve(lower, upper):
    cents = np.arange(0, 1501)
    base = 440 * 2 ** ((np.linspace(55, 65, 11) - 69) / 12)
    D = np.zeros(len(cents))
    for f0 in base:
        fl, al = spectrum(lower, f0)
        for i, c in enumerate(cents):
            fu, au = spectrum(upper, f0 * 2 ** (c / 1200))
            D[i] += pl_diss(fl, al, fu, au)
    cons = -D
    emp_sd = load_curve("harmonic").std()
    return (cons - cons.mean()) / cons.std() * emp_sd


th = {"harmonic10": theory_curve("harm10", "harm10"),
      "bonang_x_harm4": theory_curve("harm4", "bonang"),
      "bonang_x_bonang": theory_curve("bonang", "bonang")}
np.savez(os.path.join(ROOT, "results/cache/theory_curves.npz"), **th)
# re-fit beta on theory-harmonic would need k=7 SMC; use beta_h and a 3x range
r3 = {}
for b in (BH / 3, BH, BH * 3):
    dh, eh = S_dlogp(th["harmonic10"], b)
    row = {}
    for kname in ("bonang_x_harm4", "bonang_x_bonang"):
        db, eb = S_dlogp(th[kname], b)
        row[kname] = {"H1a": float((db - dh).mean()), "H2": float((db - MEL).mean()), "ess": float(eb)}
    row["harmonic10_vs_melody"] = float((dh - MEL).mean()); row["ess_h"] = float(eh)
    r3[f"beta={b:.1f}"] = row
out["R3"] = r3

# ---- post-hoc P1: other empirical timbres (gain over melody-only on slendro)
out["posthoc_timbres_gain_on_S"] = {}
for t in TIMBRES:
    v, e = S_dlogp(load_curve(t))
    out["posthoc_timbres_gain_on_S"][t] = {"gain": float((v - MEL).mean()), "ess": float(e)}

# ---- post-hoc P2: surrogate curves (bonang power spectrum, random phase; random circular shift)
cb_oct = cb[:1201].copy()


def phase_surrogate(c):
    F = np.fft.rfft(c - c.mean())
    ph = rng.uniform(0, 2 * np.pi, len(F)); ph[0] = 0
    s = np.fft.irfft(np.abs(F) * np.exp(1j * ph), n=len(c))
    s = s / s.std() * c.std() + c.mean()
    return np.concatenate([s, cb[1201:]])


def shift_surrogate(c):
    sh = rng.integers(100, 1100)
    return np.concatenate([np.roll(c, sh), cb[1201:]])


bon_gain = out["posthoc_timbres_gain_on_S"]["bonang"]["gain"]
for name, fn in (("phase", phase_surrogate), ("shift", shift_surrogate)):
    g = []
    for _ in range(300):
        v, _ = S_dlogp(fn(cb_oct)); g.append((v - MEL).mean())
    g = np.array(g)
    out[f"posthoc_surrogate_{name}"] = {"n": len(g), "bonang_gain": bon_gain, "p_ge": float((g >= bon_gain).mean()),
                                        "q50": float(np.median(g)), "q95": float(np.percentile(g, 95)), "max": float(g.max())}
json.dump(out, open(os.path.join(ROOT, "results/robust.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "R2"}, indent=1))
print("R2 H1a>0 betas:", out["R2"]["H1a_positive_betas"])
print("R2 H2>0 betas:", out["R2"]["H2_positive_betas"])
