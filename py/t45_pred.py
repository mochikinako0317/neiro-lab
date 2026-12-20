"""T-0045 step 1 (model side only; no likelihood on the target scales):
  * composite-model curves for ideal-bar spectra (calibrated weights from stage 2),
  * beta_7: beta calibrated on C minus the target set B7 with the composite harmonic curve,
  * equal-k alignment A_k of each curve, most probable 7-note scale, H8 rho1 predictions (k=7).
Writes results/t45_pred.json and results/cache/t45_curves.npz.
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import composite as cm
import fit_composite as fc
from model import *
from primary import logZ_table, dlogp_matrix, mode_scale

BAR = np.array([1.0, 2.756, 5.404, 8.933])            # ideal free-free bar (Euler-Bernoulli)
H6 = (np.arange(1, 7.0), np.ones(6))
SPECS = {
    "bar_x_bar": ((BAR, np.ones(4)), (BAR, np.ones(4))),                     # primary
    "bar_x_harm6": (H6, (BAR, np.ones(4))),                                    # Sethares' Thai setup
    "bar3_x_bar3": ((BAR[:3], np.ones(3)), (BAR[:3], np.ones(3))),
    "bardecay_x_bardecay": ((BAR, 0.5 ** np.arange(4)), (BAR, 0.5 ** np.arange(4))),
    "ponglang_x_ponglang": ((np.array([1, 2.85, 5.48, 8.88]), np.ones(4)),) * 2,   # Sethares Fig 15.1 (w/o 1.47)
    "saron_x_saron": ((np.array([1, 2.76, 4.72, 5.92]), np.ones(4)),) * 2,      # Sethares 10.3.1 median
}


def target_sets(d):
    c7 = (d.set == "C") & (d.k == 7)
    inst = d.Instrument.fillna("")
    B7 = c7 & d.Inst_type.eq("Idiophone") & ~inst.isin(["Mbira", "Yunluo"])
    N7 = c7 & ~d.Inst_type.eq("Idiophone")
    return B7.values, N7.values


def a_k(c, k):
    co = c[:1200]; pts = np.rint(np.arange(1, k) * 1200 / k).astype(int)
    return float((co[pts].mean() - co.mean()) / co.std())


def rho1_pred(curve, beta, k=7, n=2_000_000, seed=17):
    sim = Simplex(k, n=n, seed=seed)
    sd = sim.x.std(1); m = sd < 40
    X = sim.x[m]
    a = sim.logw[m] + sim.M[m] + (beta * harmony(X, curve) if beta else 0)
    w = np.exp(a - a.max()); w /= w.sum()
    e = X - 1200 / k
    c1 = (e * np.roll(e, -1, 1)).mean(1); v = (e ** 2).mean(1)
    return {"rho1": float((w * c1).sum() / (w * v).sum()), "ess": float(1 / np.sum(w ** 2))}


if __name__ == "__main__":
    sel = json.load(open(os.path.join(ROOT, "results/composite.json")))["selected"]
    r, slow = sel["r"], tuple(sel["slow"]) if sel["slow"] else None
    w, st = fc.fit(fc.CAL, r, slow)
    C2 = np.load(os.path.join(ROOT, "results/cache/composite_curves.npz"))
    curves = {"harm_c": C2["harmonic"]}
    for name, spec in SPECS.items():
        cm.STIM[name] = spec
        curves[name] = fc.predict(name, w, st, r, slow)
    np.savez(os.path.join(ROOT, "results/cache/t45_curves.npz"), **curves)

    d = load_scales()
    B7, N7 = target_sets(d)
    cal = (d.set == "C").values & ~B7
    D = dlogp_matrix(d, curves["harm_c"], logZ_table("comp_harmonic", None))
    cult = d.Culture.values
    prof = [culture_mean(D[cal, j], cult[cal]) for j in range(len(BETAS))]
    b7 = float(BETAS[int(np.argmax(prof))])
    out = {"beta_7": b7, "n_B7": int(B7.sum()), "cultures_B7": sorted(set(cult[B7])),
           "n_N7": int(N7.sum()), "n_N7_cultures": int(len(set(cult[N7]))),
           "A_k": {n: {f"A{k}": a_k(c, k) for k in (5, 7, 9, 12)} for n, c in curves.items()},
           "mode7": {}, "rho1_pred_k7": {"exchangeable_step_only": -1 / 6, "note_jitter": -0.5}}
    for n in ("harm_c", "bar_x_bar", "bar_x_harm6"):
        s, f = mode_scale(curves[n], b7, k=7, n_start=150)
        out["mode7"][n] = {"steps": [round(float(x), 1) for x in s], "sd": round(float(np.std(s)), 1)}
        out["rho1_pred_k7"][n] = rho1_pred(curves[n], b7)
    out["rho1_pred_k7"]["melody_only"] = rho1_pred(None, 0.0)
    json.dump(out, open(os.path.join(ROOT, "results/t45_pred.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps(out, indent=1, ensure_ascii=False))
