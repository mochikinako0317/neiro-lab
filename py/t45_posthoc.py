"""T-0045 post-hoc (NOT preregistered): (1) Sethares' bar x harmonic setup on B7 with CIs;
(2) why the bar variants flip sign (A7 vs H7a); (3) the saron -> pelog lead: individual saron/gender
key spectra from Sethares ch. 10 on pelog (P) and slendro (S). Writes results/t45_posthoc.json."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import composite as cm
import fit_composite as fc
from model import *
from primary import logZ_table, dlogp_matrix
from t45_pred import target_sets, a_k

rng = np.random.default_rng(99)
P = json.load(open(os.path.join(ROOT, "results/t45_pred.json"))); j7 = int(np.argmin(np.abs(BETAS - P["beta_7"])))
sel = json.load(open(os.path.join(ROOT, "results/composite.json")))["selected"]
r, slow = sel["r"], tuple(sel["slow"]) if sel["slow"] else None
w, st = fc.fit(fc.CAL, r, slow)
d = load_scales(); B7, N7 = target_sets(d); cult = d.Culture.values
cal = (d.set == "C").values & ~B7
S, Pm = (d.set == "S").values, (d.set == "P").values
CV = dict(np.load(os.path.join(ROOT, "results/cache/t45_curves.npz")))
out = {}


def cboot(v, g):
    s = pd.Series(v).groupby(np.asarray(g)).mean().values
    bs = [s[rng.integers(0, len(s), len(s))].mean() for _ in range(2000)]
    return float(s.mean()), np.percentile(bs, [2.5, 97.5]).tolist()


def sboot(v):
    bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(2000)]
    return float(v.mean()), np.percentile(bs, [2.5, 97.5]).tolist()


Dh = dlogp_matrix(d, CV["harm_c"], logZ_table("comp_harmonic", None))
# (1) bar x harm6 on B7 and N7 (LOCO)
Db6 = dlogp_matrix(d, CV["bar_x_harm6"], logZ_table("t45_bar_x_harm6", None))
out["bar_x_harm6_B7_minus_harm"] = cboot(Db6[B7, j7] - Dh[B7, j7], cult[B7])
loco = []
for cu in sorted(set(cult[N7])):
    tr = cal & (cult != cu); te = N7 & (cult == cu)
    bh = int(np.argmax([culture_mean(Dh[tr, j], cult[tr]) for j in range(len(BETAS))]))
    bb = int(np.argmax([culture_mean(Db6[tr, j], cult[tr]) for j in range(len(BETAS))]))
    loco.append(Dh[te, bh].mean() - Db6[te, bb].mean())
loco = np.array(loco)
out["bar_x_harm6_N7_harm_minus_bar_LOCO"] = (float(loco.mean()), np.percentile([loco[rng.integers(0, len(loco), len(loco))].mean() for _ in range(2000)], [2.5, 97.5]).tolist())

# (2) A7 vs H7a across bar variants
names = ["bar_x_bar", "bar_x_harm6", "bar3_x_bar3", "bardecay_x_bardecay", "ponglang_x_ponglang"]
R = json.load(open(os.path.join(ROOT, "results/t45.json")))
h7 = {"bar_x_bar": R["H7a"]["mean"], **R["R6"]}
out["A7_vs_H7a"] = {n: {"A7": a_k(CV[n], 7), "A7_minus_harm": a_k(CV[n], 7) - a_k(CV["harm_c"], 7), "H7a": h7[n]} for n in names}

# (3) saron / gender key spectra (Sethares ch.10) on pelog and slendro
keys = {
    "saron_median_Swastigitha": [1, 2.76, 4.72, 5.92],
    "saron_key1_Swastigitha": [1, 2.71, 4.84],
    "saron_key2_Swastigitha": [1, 2.62, 4.53, 4.83, 5.91],
    "saron_generic_KKM": [1, 2.39, 2.78, 4.75, 5.08, 5.96],
    "saron_key1_KKM": [1, 2.34, 2.76, 4.75, 5.08, 5.91],
    "saron_key2_KKM": [1, 2.31, 2.63, 4.65, 5.02, 6.22],
    "gender_hit1": [1, 2.01, 2.57, 4.05, 4.8, 6.27],
    "gender_hit2": [1, 1.97, 2.78, 4.49, 5.33, 6.97],
}
Dmel_P = Dh[Pm, 0]; Dmel_S = Dh[S, 0]
out["saron_family"] = {}
for n, rat in keys.items():
    rat = np.array(rat, float); amp = np.ones(len(rat))
    cm.STIM["k_" + n] = ((rat, amp), (rat, amp))
    c = fc.predict("k_" + n, w, st, r, slow)
    D = dlogp_matrix(d, c, logZ_table("t45k_" + n, c))
    out["saron_family"][n] = {"A5": a_k(c, 5), "A7": a_k(c, 7), "A9": a_k(c, 9),
                              "pelog_gain_over_melody": sboot(D[Pm, j7] - Dmel_P),
                              "slendro_gain_over_melody": sboot(D[S, j7] - Dmel_S)}
    print(n, {k: (round(v, 2) if isinstance(v, float) else (round(v[0], 2), [round(x, 2) for x in v[1]])) for k, v in out["saron_family"][n].items()}, flush=True)
sf = out["saron_family"]
out["spearman_A9_pelog_gain"] = float(spearmanr([v["A9"] for v in sf.values()], [v["pelog_gain_over_melody"][0] for v in sf.values()])[0])
json.dump(out, open(os.path.join(ROOT, "results/t45_posthoc.json"), "w"), indent=1, ensure_ascii=False)
print(json.dumps({k: v for k, v in out.items() if k != "saron_family"}, indent=1, ensure_ascii=False))
