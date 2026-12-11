"""Preregistered primary analysis: H1a, H1b, H2, H3 (+ exploratory E1, E2). See docs/PREREG.md."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy.optimize import minimize
from model import *

CURVES = sys.argv[1].split(",") if len(sys.argv) > 1 else ["harmonic", "bonang"]
CACHE = os.path.join(ROOT, "results/cache")
rng = np.random.default_rng(12345)


def logZ_table(name, curve, seed=0):
    f = os.path.join(CACHE, f"logZ_{name}.npz")
    if os.path.exists(f):
        return dict(np.load(f))
    z = {f"k{k}": smc_logZ(k, curve, seed=seed) for k in (5, 7)}
    np.savez(f, **z)
    return z


def dlogp_matrix(d, curve, lz):
    """(n_scales, n_betas) delta log P."""
    out = np.empty((len(d), len(BETAS)))
    for k in (5, 7):
        m = (d.k == k).values
        X = np.stack(d.steps_n[m].values)
        out[m] = melody(X)[:, None] + BETAS[None, :] * harmony(X, curve)[:, None] - lz[f"k{k}"][None, :]
    return out


def boot_ci(v, groups=None, n=2000):
    v = np.asarray(v)
    if groups is None:
        bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)]
        return float(v.mean()), np.percentile(bs, [2.5, 97.5]).tolist()
    g = pd.Series(v).groupby(np.asarray(groups)).mean().values
    bs = [g[rng.integers(0, len(g), len(g))].mean() for _ in range(n)]
    return float(g.mean()), np.percentile(bs, [2.5, 97.5]).tolist()


def mode_scale(curve, beta, k=5, n_start=400):
    f = lambda u: -(melody(PERIOD * np.exp(u) / np.exp(u).sum()) +
                    beta * harmony(PERIOD * np.exp(u) / np.exp(u).sum(), curve))
    best = None
    for _ in range(n_start):
        r = minimize(f, rng.normal(0, 0.4, k), method="Nelder-Mead",
                     options=dict(xatol=1e-5, fatol=1e-7, maxiter=4000))
        if best is None or r.fun < best.fun:
            best = r
    s = PERIOD * np.exp(best.x) / np.exp(best.x).sum()
    # rotate so the largest step is last (canonical form for display)
    s = np.roll(s, -(np.argmax(s) + 1))
    return s, -best.fun


def classify(steps):
    iv = pair_intervals(np.asarray(steps)[None])[0]
    sd = float(np.std(steps))
    fifth = bool(np.any(np.abs(iv - 702) <= 30))
    kind = "equal" if sd < 25 else ("pentatonic" if (sd > 35 and fifth) else "other")
    return dict(steps=[round(float(x), 1) for x in steps], sd=round(sd, 1), has_fifth=fifth, type=kind)


def main():
    d = load_scales()
    curves = {c: load_curve(c) for c in CURVES}
    lz = {c: logZ_table(c, curves[c]) for c in CURVES}
    D = {c: dlogp_matrix(d, curves[c], lz[c]) for c in CURVES}
    C, S, P = (d.set == "C").values, (d.set == "S").values, (d.set == "P").values
    cultC = d.Culture[C].values
    res = {"n": {"C": int(C.sum()), "C_cultures": int(len(set(cultC))), "S": int(S.sum()), "P": int(P.sum())}}

    # beta profile on C
    prof = {c: [culture_mean(D[c][C, j], cultC) for j in range(len(BETAS))] for c in CURVES}
    res["profile_C"] = {c: [round(x, 4) for x in prof[c]] for c in CURVES}
    res["betas"] = BETAS.round(3).tolist()
    jh = int(np.argmax(prof["harmonic"])); bh = float(BETAS[jh])
    jb = int(np.argmax(prof["bonang"]))
    res["beta_h"] = bh; res["beta_b_on_C"] = float(BETAS[jb])

    # H1a: S, bonang vs harmonic at beta_h
    diff = D["bonang"][S, jh] - D["harmonic"][S, jh]
    res["H1a"] = dict(zip(["mean", "ci"], boot_ci(diff)))
    res["S_means_at_beta_h"] = {c: float(D[c][S, jh].mean()) for c in CURVES}
    res["S_melody_only"] = float(D["harmonic"][S, 0].mean())
    # H2: S, bonang(beta_h) - melody only
    res["H2"] = dict(zip(["mean", "ci"], boot_ci(D["bonang"][S, jh] - D["bonang"][S, 0])))
    res["H2_harmonic_vs_melody"] = dict(zip(["mean", "ci"], boot_ci(D["harmonic"][S, jh] - D["harmonic"][S, 0])))

    # H1b: leave-one-culture-out on C
    cults = sorted(set(cultC)); loco = {c: [] for c in CURVES}
    for cu in cults:
        tr = cultC != cu
        for c in CURVES:
            pr = [culture_mean(D[c][C][tr, j], cultC[tr]) for j in range(len(BETAS))]
            loco[c].append(D[c][C][~tr, int(np.argmax(pr))].mean())
    dl = np.array(loco["harmonic"]) - np.array(loco["bonang"])
    res["H1b"] = dict(zip(["mean", "ci"], boot_ci(dl)))
    res["H1b_loco_means"] = {c: float(np.mean(loco[c])) for c in CURVES}

    # H3: mode scales at beta_h (k=5)
    res["H3"] = {}
    for c in CURVES:
        s, f = mode_scale(curves[c], bh)
        res["H3"][c] = classify(s) | {"F": round(float(f), 3)}

    # E1: pelog
    res["E1_pelog_bonang_minus_harmonic"] = dict(zip(["mean", "ci"], boot_ci(D["bonang"][P, jh] - D["harmonic"][P, jh])))
    res["E1_pelog_means"] = {c: float(D[c][P, jh].mean()) for c in CURVES} | {"melody": float(D["harmonic"][P, 0].mean())}
    # E2: idiophones in C (culture-level)
    dd = D["bonang"][C, jh] - D["harmonic"][C, jh]
    idio = d.idiophone[C].values
    res["E2"] = {"idiophone": dict(zip(["mean", "ci"], boot_ci(dd[idio], cultC[idio]))),
                 "non_idiophone": dict(zip(["mean", "ci"], boot_ci(dd[~idio], cultC[~idio]))),
                 "n_idio": int(idio.sum()), "n_non": int((~idio).sum())}
    # per-scale table for later plots
    tab = d[["MeasuredID", "Name", "Culture", "Country", "Inst_type", "k", "set"]].copy()
    for c in CURVES:
        tab[f"dlogp_{c}"] = D[c][:, jh]
    tab["dlogp_melody"] = D["harmonic"][:, 0]
    tab["steps_n"] = d.steps_n.apply(lambda s: ";".join(f"{x:.0f}" for x in s))
    tab.to_csv(os.path.join(ROOT, "results/primary_per_scale.csv"), index=False)
    with open(os.path.join(ROOT, "results/primary.json"), "w") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in res.items() if k not in ("profile_C", "betas")}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
