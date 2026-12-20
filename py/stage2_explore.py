"""Stage 2 exploratory analyses E6 (period), E7 (pelog), E8 (why equal: 5-fold Fourier component).
Writes results/stage2_explore.json.
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from model import *
from primary import logZ_table, dlogp_matrix, boot_ci
from stage2_explore_lib import fourier5

rng = np.random.default_rng(31)
P = json.load(open(os.path.join(ROOT, "results/stage2_pred.json")))
BC = P["beta_c"]; BH = json.load(open(os.path.join(ROOT, "results/primary.json")))["beta_h"]
C2 = np.load(os.path.join(ROOT, "results/cache/composite_curves.npz"))
th = np.load(os.path.join(ROOT, "results/cache/theory_curves.npz"))
d = load_scales()
S = (d.set == "S").values; Pm = (d.set == "P").values
XS = np.stack(d.steps_n[S].values)
out = {}

curves = {"emp_harmonic": (load_curve("harmonic"), BH), "emp_bonang": (load_curve("bonang"), BH),
          "emp_pure": (load_curve("pure"), BH), "emp_stretched": (load_curve("stretched"), BH),
          "emp_compressed": (load_curve("compressed"), BH),
          "comp_harmonic": (C2["harmonic"], BC), "comp_bonang_x_harm4": (C2["bonang"], BC),
          "comp_bxb": (C2["bonang_x_bonang"], BC),
          "th_harmonic10": (th["harmonic10"], BH), "th_bonang_x_bonang": (th["bonang_x_bonang"], BH)}

# ---------------------------------------------------------------- E6 period
I0 = 79.0
Ps = np.arange(1150, 1281, 1.0)
out["E6_best_period_eq5"] = {}
for name, (cu, b) in curves.items():
    F = []
    for Pp in Ps:
        st = np.full(5, Pp / 5)
        iv = pair_intervals(st[None], Pp)[0]
        vals = np.concatenate([cu[np.rint(iv).astype(int)], np.full(5, cu[int(round(Pp))])])
        F.append(melody(st[None])[0] - Pp / I0 + b * vals.mean())
    out["E6_best_period_eq5"][name] = int(Ps[int(np.argmax(F))])
spans = d.loc[S, "span"].values
out["E6_slendro_period_median"] = float(np.median(spans))
print("E6", out["E6_best_period_eq5"])


# ---------------------------------------------------------------- E8 5-fold component
sim5 = Simplex(5, n=1_000_000, seed=5)
MEL5 = melody(XS) - sim5.logZ(0, np.zeros(len(sim5.x)))


def s_gain(curve, beta):
    Hs = harmony(sim5.x, curve)
    return float((melody(XS) + beta * harmony(XS, curve) - sim5.logZ(beta, Hs) - MEL5).mean())


out["E8_A5_over_sd"] = {n: fourier5(c) for n, (c, b) in curves.items()}
out["E8_gain_on_S"] = {n: s_gain(c, b) for n, (c, b) in curves.items()}
cb = load_curve("bonang"); cb_oct = cb[:1201].copy()


def phase_surrogate(c):
    F = np.fft.rfft(c - c.mean())
    ph = rng.uniform(0, 2 * np.pi, len(F)); ph[0] = 0
    s = np.fft.irfft(np.abs(F) * np.exp(1j * ph), n=len(c))
    s = s / s.std() * c.std() + c.mean()
    return np.concatenate([s, cb[1201:]])


g, a5 = [], []
for _ in range(300):
    s = phase_surrogate(cb_oct)
    g.append(s_gain(s, BH)); a5.append(fourier5(s))
g, a5 = np.array(g), np.array(a5)
A5b = fourier5(cb)
rho, p = spearmanr(g, a5)
# linear prediction of gain from A5 alone
coef = np.polyfit(a5, g, 1)
out["E8_surrogates"] = {"n": 300, "spearman_gain_A5": float(rho), "p": float(p),
                        "r2_linear": float(np.corrcoef(a5, g)[0, 1] ** 2),
                        "bonang_A5": A5b, "frac_A5_ge_bonang": float((a5 >= A5b).mean()),
                        "frac_gain_ge_bonang": float((g >= out["E8_gain_on_S"]["emp_bonang"]).mean()),
                        "frac_gain_ge_among_A5_ge_bonang": float((g[a5 >= A5b] >= out["E8_gain_on_S"]["emp_bonang"]).mean())
                        if (a5 >= A5b).any() else None}
# partial pitch classes: 5-fold alignment of each tone's own spectrum
def align5(ratios, amps):
    pc = 1200 * np.log2(ratios) % 1200
    return float((amps * np.cos(2 * np.pi * 5 * pc / 1200)).sum() / amps.sum()), [round(float(x)) for x in pc]


k = np.arange(1, 11)
out["E8_spectrum_alignment"] = {
    "bonang": align5(np.array([1, 1.52, 3.46, 3.92]), np.ones(4)),
    "harmonic10_3db": align5(k.astype(float), 10 ** (-3 * np.log2(k) / 20)),
    "harmonic4": align5(np.arange(1, 5.0), np.ones(4)),
}
print("E8", json.dumps({k_: v for k_, v in out.items() if k_.startswith("E8")}, indent=1))

# ---------------------------------------------------------------- E7 pelog
Dm = dlogp_matrix(d, C2["bonang_x_bonang"], logZ_table("comp_bxb", None))
Dh = dlogp_matrix(d, C2["harmonic"], logZ_table("comp_harmonic", None))
jc = int(np.argmin(np.abs(BETAS - BC)))
out["E7_pelog_means"] = {"bxb_c": float(Dm[Pm, jc].mean()), "harm_c": float(Dh[Pm, jc].mean()),
                         "melody": float(Dm[Pm, 0].mean())}
# 9-EDO subset hypothesis: distance of each pelog scale to its nearest 7-of-9 subset (cents RMS of positions)
XP = np.stack(d.steps_n[Pm].values)


def nearest_subset_rms(steps, n_edo):
    """RMS distance (cents) of the scale's positions to the n-EDO lattice under free transposition,
    requiring distinct lattice points (i.e. a k-of-n subset)."""
    pos = np.concatenate([[0], np.cumsum(steps)[:-1]])
    step = 1200 / n_edo
    best = 1e9
    for rot in np.linspace(0, step, 200, endpoint=False):
        q = np.rint((pos - rot) / step)
        if len(np.unique(q % n_edo)) < len(pos):
            continue
        e = pos - rot - q * step
        best = min(best, float(np.sqrt(np.mean((e - e.mean()) ** 2))))
    return best


rms9 = [nearest_subset_rms(s, 9) for s in XP]
rms12 = [nearest_subset_rms(s, 12) for s in XP]
# null: random 7-note scales drawn from the melody-only model
sim7 = Simplex(7, n=200_000, seed=7)
a = sim7.logw + sim7.M; pr = np.exp(a - a.max()); pr /= pr.sum()
null = sim7.x[rng.choice(len(pr), 200, p=pr)]
n9 = [nearest_subset_rms(s, 9) for s in null]; n12 = [nearest_subset_rms(s, 12) for s in null]
out["E7_subset_fit"] = {"pelog_rms9_median": float(np.median(rms9)), "pelog_rms12_median": float(np.median(rms12)),
                        "null_rms9_median": float(np.median(n9)), "null_rms12_median": float(np.median(n12)),
                        "n_pelog": int(len(XP))}
print("E7", out["E7_pelog_means"], out["E7_subset_fit"])
json.dump(out, open(os.path.join(ROOT, "results/stage2_explore.json"), "w"), indent=1)
