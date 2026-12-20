"""Stage 2, step 1 (no slendro statistics computed here):
  * beta_c: calibrate beta on C with the composite-model harmonic curve (as in stage 1),
  * H6 model predictions of rho1 (adjacent-step deviation correlation, scales with step SD < 40)
    from each model's p(S) by self-normalised importance sampling on the 5-simplex.
Writes results/stage2_pred.json.
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from model import *
from primary import logZ_table, dlogp_matrix

C2 = np.load(os.path.join(ROOT, "results/cache/composite_curves.npz"))
harm_c, bxb_c = C2["harmonic"], C2["bonang_x_bonang"]
d = load_scales()
C = (d.set == "C").values
cultC = d.Culture[C].values
out = {}

lz = logZ_table("comp_harmonic", harm_c)
D = dlogp_matrix(d, harm_c, lz)
prof = [culture_mean(D[C, j], cultC) for j in range(len(BETAS))]
jc = int(np.argmax(prof)); beta_c = float(BETAS[jc])
out["beta_c"] = beta_c; out["profile_C_comp_harmonic"] = [round(x, 4) for x in prof]
print("beta_c", beta_c)

R1 = json.load(open(os.path.join(ROOT, "results/primary.json")))
BH = R1["beta_h"]


def rho1_pred(curve, beta, n=2_000_000, seed=11):
    sim = Simplex(5, n=n, seed=seed)
    sd = sim.x.std(1)
    m = sd < 40
    X = sim.x[m]
    a = sim.logw[m] + sim.M[m] + (beta * harmony(X, curve) if beta else 0)
    w = np.exp(a - a.max()); w /= w.sum()
    e = X - 240.0
    c1 = (e * np.roll(e, -1, 1)).mean(1)
    v = (e ** 2).mean(1)
    ess = 1 / np.sum(w ** 2)
    # also the model's mean step SD inside the region
    return {"rho1": float((w * c1).sum() / (w * v).sum()), "ess": float(ess),
            "mean_sd": float((w * sd[m]).sum())}


out["H6_pred"] = {
    "melody_only": rho1_pred(None, 0.0),
    "bonang_measured_beta_h": rho1_pred(load_curve("bonang"), BH),
    "harmonic_measured_beta_h": rho1_pred(load_curve("harmonic"), BH),
    "bxb_composite_beta_c": rho1_pred(bxb_c, beta_c),
    "harm_composite_beta_c": rho1_pred(harm_c, beta_c),
    "theory_note_jitter": {"rho1": -0.5},
    "theory_exchangeable": {"rho1": -0.25},
}
json.dump(out, open(os.path.join(ROOT, "results/stage2_pred.json"), "w"), indent=1)
print(json.dumps(out["H6_pred"], indent=1))
