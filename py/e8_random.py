"""E8b: random inharmonic spectra (tone paired with itself). Does the 5-fold alignment of the
partial-coincidence set (D5) predict the curve's equal-5 alignment (A5) and the slendro gain?
Also D7 / A7 for later use (equal heptatonic). Writes results/e8_random.json."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.stats import spearmanr
import composite as cm
import fit_composite as fc
from model import *
from stage2_explore_lib import fourier5, align5

rng = np.random.default_rng(8)
sel = json.load(open(os.path.join(ROOT, "results/composite.json")))["selected"]
r, slow = sel["r"], tuple(sel["slow"]) if sel["slow"] else None
w, st = fc.fit(fc.CAL, r, slow)
BC = json.load(open(os.path.join(ROOT, "results/stage2_pred.json")))["beta_c"]
d = load_scales(); XS = np.stack(d.steps_n[(d.set == "S").values].values)
sim5 = Simplex(5, n=400_000, seed=5)
MEL5 = melody(XS) - sim5.logZ(0, np.zeros(len(sim5.x)))


def gain(curve):
    Hs = harmony(sim5.x, curve)
    return float((melody(XS) + BC * harmony(XS, curve) - sim5.logZ(BC, Hs) - MEL5).mean())


def a_k(c, k):
    co = c[:1200]; pts = np.rint(np.arange(1, k) * 1200 / k).astype(int)
    return float((co[pts].mean() - co.mean()) / co.std())


def d_k(ratios, amps, k):
    pcs = (1200 * np.log2(ratios[None, :] / ratios[:, None])) % 1200
    W = amps[:, None] * amps[None, :]
    m = np.minimum(pcs, 1200 - pcs) > 50
    return float((W[m] * np.cos(2 * np.pi * k * pcs[m] / 1200)).sum() / W[m].sum())


rows = []
specs = [("bonang", np.array([1, 1.52, 3.46, 3.92]))]
for i in range(int(sys.argv[1]) if len(sys.argv) > 1 else 300):
    specs.append((f"rand{i}", np.concatenate([[1.0], np.sort(np.exp(rng.uniform(np.log(1.2), np.log(5), 3)))])))
for name, rat in specs:
    amps = np.ones(len(rat))
    key = f"self_{name}"
    cm.STIM[key] = ((rat, amps), (rat, amps))
    c = fc.predict(key, w, st, r, slow)
    rows.append({"name": name, "ratios": rat.round(4).tolist(), "D5": d_k(rat, amps, 5), "A5": a_k(c, 5),
                 "D7": d_k(rat, amps, 7), "A7": a_k(c, 7), "gain_S": gain(c)})
    cm.features.__defaults__[2].clear() if len(rows) % 20 == 0 else None
    if len(rows) % 50 == 0:
        print(len(rows), flush=True)
R = {k: np.array([x[k] for x in rows[1:]]) for k in ("D5", "A5", "D7", "A7", "gain_S")}
b = rows[0]
summ = {"n": len(rows) - 1, "bonang": b,
        "spearman_D5_A5": spearmanr(R["D5"], R["A5"])[0], "spearman_A5_gain": spearmanr(R["A5"], R["gain_S"])[0],
        "spearman_D5_gain": spearmanr(R["D5"], R["gain_S"])[0], "spearman_D7_A7": spearmanr(R["D7"], R["A7"])[0],
        "frac_gain_ge_bonang": float((R["gain_S"] >= b["gain_S"]).mean()),
        "frac_D5_ge_bonang": float((R["D5"] >= b["D5"]).mean()),
        "frac_gain_ge_bonang_given_D5_ge_0.8": float((R["gain_S"][R["D5"] >= 0.8] >= b["gain_S"]).mean()) if (R["D5"] >= 0.8).any() else None,
        "n_D5_ge_0.8": int((R["D5"] >= 0.8).sum())}
json.dump({"summary": summ, "rows": rows}, open(os.path.join(ROOT, "results/e8_random.json"), "w"), indent=1)
print(json.dumps(summ, indent=1))
