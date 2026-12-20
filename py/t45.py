"""T-0045 preregistered analysis (docs/PREREG.md, 事前登録 3): H7a-c, H8, H10, R6, R7, E10-E12.
Writes results/t45.json.
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from model import *
from primary import logZ_table, dlogp_matrix
from t45_pred import target_sets

rng = np.random.default_rng(4545)
P = json.load(open(os.path.join(ROOT, "results/t45_pred.json")))
B7b = P["beta_7"]; j7 = int(np.argmin(np.abs(BETAS - B7b)))
CV = dict(np.load(os.path.join(ROOT, "results/cache/t45_curves.npz")))
CV["bxb_c"] = np.load(os.path.join(ROOT, "results/cache/composite_curves.npz"))["bonang_x_bonang"]
d = load_scales()
B7, N7 = target_sets(d)
cult = d.Culture.values
cal = (d.set == "C").values & ~B7
D = {n: dlogp_matrix(d, c, logZ_table("t45_" + n if n not in ("harm_c", "bxb_c") else
                                      {"harm_c": "comp_harmonic", "bxb_c": "comp_bxb"}[n], c)) for n, c in CV.items()}
out = {"beta_7": B7b}


def cult_boot(v, groups, n=2000):
    g = pd.Series(v).groupby(np.asarray(groups)).mean()
    vals = g.values
    bs = [vals[rng.integers(0, len(vals), len(vals))].mean() for _ in range(n)]
    return {"mean": float(vals.mean()), "ci": np.percentile(bs, [2.5, 97.5]).tolist(), "n_cultures": int(len(vals)),
            "per_culture": {k: round(float(x), 3) for k, x in g.items()}}


# H7a, H7c
out["H7a"] = cult_boot(D["bar_x_bar"][B7, j7] - D["harm_c"][B7, j7], cult[B7])
out["H7c"] = cult_boot(D["bar_x_bar"][B7, j7] - D["bar_x_bar"][B7, 0], cult[B7])
out["B7_means"] = {n: float(pd.Series(D[n][B7, j7]).groupby(cult[B7]).mean().mean()) for n in D}
out["B7_means"]["melody"] = float(pd.Series(D["harm_c"][B7, 0]).groupby(cult[B7]).mean().mean())

# H7b: LOCO over N7 cultures, beta per curve chosen on cal minus that culture
loco = {"h": [], "b": []}
for cu in sorted(set(cult[N7])):
    tr = cal & (cult != cu); te = N7 & (cult == cu)
    for key, n in (("h", "harm_c"), ("b", "bar_x_bar")):
        pr = [culture_mean(D[n][tr, j], cult[tr]) for j in range(len(BETAS))]
        loco[key].append(D[n][te, int(np.argmax(pr))].mean())
dl = np.array(loco["h"]) - np.array(loco["b"])
bs = [dl[rng.integers(0, len(dl), len(dl))].mean() for _ in range(2000)]
out["H7b"] = {"mean": float(dl.mean()), "ci": np.percentile(bs, [2.5, 97.5]).tolist(), "n_cultures": int(len(dl))}
a, b, c = out["H7a"]["ci"][0] > 0, out["H7b"]["ci"][0] > 0, out["H7c"]["ci"][0] > 0
out["H7_verdict"] = "支持" if a and b and c else "部分支持" if a and c else "不支持" if not a else "その他"
print("H7", out["H7a"]["mean"], out["H7a"]["ci"], out["H7b"], out["H7c"]["mean"], out["H7c"]["ci"], out["H7_verdict"])

# H8
X7 = np.stack(d.steps_n[B7].values); m = X7.std(1) < 40
E = X7[m] - 1200 / 7


def rho1(E):
    return (E * np.roll(E, -1, 1)).mean() / (E ** 2).mean()


r = rho1(E); bsr = [rho1(E[rng.integers(0, len(E), len(E))]) for _ in range(4000)]
ci = np.percentile(bsr, [2.5, 97.5]).tolist()
out["H8"] = {"n_used": int(m.sum()), "rho1": float(r), "ci": ci, "reject_step_only": bool(not (ci[0] <= -1 / 6 <= ci[1])),
             "pred_inside": {k: bool(ci[0] <= (v if isinstance(v, float) else v["rho1"]) <= ci[1])
                             for k, v in P["rho1_pred_k7"].items()}}
print("H8", out["H8"])

# H10: evenness culture (L fitted on B7), culture bootstrap with re-optimisation
sim7 = Simplex(7, n=1_000_000, seed=7)
LG = np.logspace(0, 3, 31)
lzL = np.array([logsumexp(sim7.logw + sim7.M * (L / L_MEL)) - np.log(len(sim7.x)) for L in LG])
DL = melody(X7)[:, None] * (LG / L_MEL)[None, :] - lzL[None, :]
tv = D["bar_x_bar"][B7, j7]; nB = int(B7.sum()); pen = np.log(nB) / (2 * nB)
cb = cult[B7]; cus = sorted(set(cb))
def cm_(v, idx_c):
    return np.mean([v[cb == cu].mean(0) for cu in idx_c], 0)
best = int(np.argmax(cm_(DL, cus)))
delta = cm_(tv, cus) - cm_(DL, cus)[best] + pen
bs = []
for _ in range(2000):
    pick = [cus[i] for i in rng.integers(0, len(cus), len(cus))]
    bs.append(cm_(tv, pick) - cm_(DL, pick).max() + pen)
out["H10"] = {"L_hat": float(LG[best]), "delta": float(delta), "ci": np.percentile(bs, [2.5, 97.5]).tolist()}
print("H10", out["H10"])

# R6, R7
out["R6"] = {n: cult_boot(D[n][B7, j7] - D["harm_c"][B7, j7], cult[B7])["mean"]
             for n in ("bar_x_harm6", "bar3_x_bar3", "bardecay_x_bardecay", "ponglang_x_ponglang")}
nt = B7 & (cult != "Thai")
out["R7_noThai"] = cult_boot(D["bar_x_bar"][nt, j7] - D["harm_c"][nt, j7], cult[nt])
out["R7_noThai"].pop("per_culture")
print("R6", out["R6"], "R7", out["R7_noThai"])

# exploratory
out["E10_B7_bar_minus_bxb"] = cult_boot(D["bar_x_bar"][B7, j7] - D["bxb_c"][B7, j7], cult[B7])
five_xyl = (d.set == "C").values & (d.k == 5).values & d.Inst_type.eq("Idiophone").values
out["E11_k5_idiophones"] = {"n": int(five_xyl.sum()), "cultures": sorted(set(cult[five_xyl])),
                            "bar_minus_harm": float((D["bar_x_bar"][five_xyl, j7] - D["harm_c"][five_xyl, j7]).mean()) if five_xyl.any() else None}
Pm = (d.set == "P").values
out["E12_pelog"] = {n: float(D[n][Pm, j7].mean()) for n in ("saron_x_saron", "harm_c", "bxb_c", "bar_x_bar")}
out["E12_pelog"]["melody"] = float(D["harm_c"][Pm, 0].mean())
print("E", out["E10_B7_bar_minus_bxb"]["mean"], out["E10_B7_bar_minus_bxb"]["ci"], out["E11_k5_idiophones"], out["E12_pelog"])
json.dump(out, open(os.path.join(ROOT, "results/t45.json"), "w"), indent=1, ensure_ascii=False)
