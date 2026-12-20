"""Stage 2 preregistered analyses H4, H5, H6 + robustness R4, R5 (docs/PREREG.md, 事前登録 2).
Writes results/stage2.json.
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from model import *
from primary import logZ_table, dlogp_matrix, boot_ci
import composite as cm
import fit_composite as fc

rng = np.random.default_rng(2020)
P = json.load(open(os.path.join(ROOT, "results/stage2_pred.json")))
R1 = json.load(open(os.path.join(ROOT, "results/primary.json")))
BC, BH = P["beta_c"], R1["beta_h"]
jc = int(np.argmin(np.abs(BETAS - BC))); jh = int(np.argmin(np.abs(BETAS - BH)))
C2 = np.load(os.path.join(ROOT, "results/cache/composite_curves.npz"))
harm_c, bxb_c = C2["harmonic"], C2["bonang_x_bonang"]
d = load_scales()
S, C = (d.set == "S").values, (d.set == "C").values
cultC = d.Culture[C].values
XS = np.stack(d.steps_n[S].values); nS = len(XS)
out = {"beta_c": BC, "beta_h": BH, "n_S": int(nS)}

# ------------------------------------------------------------------ H4
Dh = dlogp_matrix(d, harm_c, logZ_table("comp_harmonic", harm_c))
Db = dlogp_matrix(d, bxb_c, logZ_table("comp_bxb", bxb_c))
out["H4a"] = dict(zip(["mean", "ci"], boot_ci(Db[S, jc] - Dh[S, jc])))
out["H4c"] = dict(zip(["mean", "ci"], boot_ci(Db[S, jc] - Db[S, 0])))
out["S_means_beta_c"] = {"bxb_c": float(Db[S, jc].mean()), "harm_c": float(Dh[S, jc].mean()),
                         "melody": float(Db[S, 0].mean())}
cults = sorted(set(cultC)); loco = {"h": [], "b": []}
for cu in cults:
    tr = cultC != cu
    for key, D in (("h", Dh), ("b", Db)):
        pr = [culture_mean(D[C][tr, j], cultC[tr]) for j in range(len(BETAS))]
        loco[key].append(D[C][~tr, int(np.argmax(pr))].mean())
out["H4b"] = dict(zip(["mean", "ci"], boot_ci(np.array(loco["h"]) - np.array(loco["b"]))))
out["H4_verdict"] = ("支持" if out["H4a"]["ci"][0] > 0 and out["H4b"]["ci"][0] > 0 and out["H4c"]["ci"][0] > 0 else
                     "部分支持" if out["H4a"]["ci"][0] > 0 and out["H4c"]["ci"][0] > 0 else
                     "不支持" if out["H4a"]["ci"][0] <= 0 else "その他")
print("H4", out["H4a"], out["H4b"], out["H4c"], out["H4_verdict"])

# ------------------------------------------------------------------ H5
sim5 = Simplex(5, n=1_000_000, seed=5)
M13 = melody(XS)                         # L = 13
LG = np.logspace(0, 3, 31)
lzL = np.array([logsumexp(sim5.logw + sim5.M * (L / L_MEL)) - np.log(len(sim5.x)) for L in LG])
DL = M13[:, None] * (LG / L_MEL)[None, :] - lzL[None, :]           # (nS, nL)
Dhm = dlogp_matrix(d, load_curve("harmonic"), logZ_table("harmonic", None))[S]   # cached tables
Dbm = dlogp_matrix(d, load_curve("bonang"), logZ_table("bonang", None))[S]
pen = np.log(nS) / (2 * nS)
tim = {"bonang_measured": Dbm[:, jh], "bxb_composite": Db[S, jc]}
comp = {"H5a_evenness_L": DL, "H5b_harmonic_beta": Dhm}
out["H5"] = {}
for cn, CM in comp.items():
    best = int(np.argmax(CM.mean(0)))
    grid = LG if cn.startswith("H5a") else BETAS
    for tn, tv in tim.items():
        delta = tv.mean() - CM[:, best].mean() + pen
        bs = []
        for _ in range(2000):
            i = rng.integers(0, nS, nS)
            bs.append(tv[i].mean() - CM[i].mean(0).max() + pen)
        out["H5"][f"{cn}__vs__{tn}"] = {"param_hat": float(grid[best]), "competitor_mean": float(CM[:, best].mean()),
                                        "timbre_mean": float(tv.mean()), "delta": float(delta),
                                        "ci": np.percentile(bs, [2.5, 97.5]).tolist()}
print("H5", json.dumps(out["H5"], indent=1))

# ------------------------------------------------------------------ H6
sd = XS.std(1); m = sd < 40
E = XS[m] - 240.0


def rho1(E):
    return (E * np.roll(E, -1, 1)).mean() / (E ** 2).mean()


r_obs = rho1(E)
bs = [rho1(E[rng.integers(0, len(E), len(E))]) for _ in range(4000)]
ci = np.percentile(bs, [2.5, 97.5]).tolist()
inside = {k: bool(ci[0] <= v["rho1"] <= ci[1]) for k, v in P["H6_pred"].items()}
out["H6"] = {"n_used": int(m.sum()), "n_excluded_sd_ge_40": int((~m).sum()), "rho1": float(r_obs), "ci": ci,
             "pred_inside_ci": inside, "reject_step_only": bool(not (ci[0] <= -0.25 <= ci[1]))}
# same statistic on C 5-note scales with sd<40 (descriptive)
X5C = np.stack([s for s, k, c in zip(d.steps_n, d.k, C) if k == 5 and c])
mc = X5C.std(1) < 40
out["H6_C5_descriptive"] = {"n": int(mc.sum()), "rho1": float(rho1(X5C[mc] - 240.0)) if mc.sum() > 2 else None}
print("H6", out["H6"], out["H6_C5_descriptive"])

# ------------------------------------------------------------------ R4 / R5
MEL5 = melody(XS) - sim5.logZ(0, np.zeros(len(sim5.x)))


def s_gain(curve, beta):
    Hs = harmony(sim5.x, curve)
    return melody(XS) + beta * harmony(XS, curve) - sim5.logZ(beta, Hs)


def h4_signs(hc, bc):
    row = {}
    for f in (1 / 3, 1, 3):
        b = BC * f
        gb, gh = s_gain(bc, b), s_gain(hc, b)
        row[f"x{f:.2f}"] = {"H4a": float((gb - gh).mean()), "H4c": float((gb - MEL5).mean())}
    return row


out["R4"] = {}
for r, slow in fc.CFG:
    w, st = fc.fit(fc.CAL, r, slow)
    hc, bc = fc.predict("harmonic", w, st, r, slow), fc.predict("bonang_x_bonang", w, st, r, slow)
    out["R4"][f"r={r},slow={slow is not None}"] = h4_signs(hc, bc)
print("R4", json.dumps(out["R4"], indent=1))

# R5: participant bootstrap of calibration behaviour, refit shared weights at the selected config
sel = json.load(open(os.path.join(ROOT, "results/composite.json")))["selected"]
r_s, slow_s = sel["r"], (tuple(sel["slow"]) if sel["slow"] else None)


def boot_behaviour(name):
    if name.startswith("rolloff"):
        ro = float(name[7:])
        dd = pd.read_csv(os.path.join(cm.RAW, "rolloff_dyad_rodyrt.csv")).rename(columns={"intervals": "v1"})
    else:
        dd = pd.read_csv(os.path.join(cm.RAW, cm.FILES[name]))
    g = dd.groupby("participant_id")["rating"]
    dd["z"] = (dd.rating - g.transform("mean")) / g.transform("std").replace(0, np.nan)
    if name.startswith("rolloff"):
        dd = dd[(dd.rolloff >= ro - 2.5) & (dd.rolloff < ro + 2.5)]
    dd = dd.dropna(subset=["z"])
    by = [g_ for _, g_ in dd.groupby("participant_id")]
    pick = rng.integers(0, len(by), len(by))
    s = pd.concat([by[i] for i in pick])
    x, z = s.v1.values, s.z.values
    wk = np.exp(-0.5 * ((cm.GRID[:, None] - x[None, :]) / cm.BW) ** 2)
    return (wk @ z) / wk.sum(1)


r5 = []
B0 = dict(fc.B)
for rep in range(50):
    for n in fc.CAL:
        fc.B[n] = boot_behaviour(n)
    w, st = fc.fit(fc.CAL, r_s, slow_s)
    hc, bc = fc.predict("harmonic", w, st, r_s, slow_s), fc.predict("bonang_x_bonang", w, st, r_s, slow_s)
    gb, gh = s_gain(bc, BC), s_gain(hc, BC)
    r5.append(((gb - gh).mean(), (gb - MEL5).mean()))
fc.B.update(B0)
r5 = np.array(r5)
out["R5"] = {"n": len(r5), "H4a_sign_kept": float((r5[:, 0] > 0).mean()), "H4c_sign_kept": float((r5[:, 1] > 0).mean()),
             "H4a_range": [float(r5[:, 0].min()), float(r5[:, 0].max())],
             "H4c_range": [float(r5[:, 1].min()), float(r5[:, 1].max())]}
print("R5", out["R5"])
json.dump(out, open(os.path.join(ROOT, "results/stage2.json"), "w"), indent=1, ensure_ascii=False)
