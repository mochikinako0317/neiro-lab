"""Calibrate the composite model on non-bonang timbres, validate on the measured bonang curve.

Model selection (r, slow-beat lobe) uses leave-one-experiment-out prediction on the
calibration set only. The bonang (Study 2C) curve is never used for fitting.
Writes results/composite.json and results/cache/composite_curves.npz.
"""
import sys, os, json, itertools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from composite import *
from curves import peaks

CAL = ["harmonic", "stretched", "compressed", "pure", "w3rd", "wo3rd", "rolloff2.5", "rolloff7.5", "rolloff12.5"]
B = {n: behaviour(n) for n in CAL + ["bonang"]}
CFG = list(itertools.product([1.0, 1.36, 2.0], [None, (0.096, 1.632)]))


def design(names, r, slow, stats=None):
    R = np.concatenate([features(n, r, slow)[0] for n in names])
    H = np.concatenate([features(n, r, slow)[1] for n in names])
    if stats is None:
        stats = (R.mean(), R.std(), H.mean(), H.std())
    return (R - stats[0]) / stats[1], (H - stats[2]) / stats[3], stats


def fit(names, r, slow):
    """Shared slopes, per-experiment intercepts: demean within experiment then OLS."""
    Rz, Hz, st = design(names, r, slow)
    y = np.concatenate([B[n] for n in names])
    g = np.repeat(np.arange(len(names)), len(GRID))
    def dm(v):
        m = np.bincount(g, v) / np.bincount(g); return v - m[g]
    X = np.stack([dm(Rz), dm(Hz)], 1)
    w, *_ = np.linalg.lstsq(X, dm(y), rcond=None)
    return w, st


def predict(name, w, st, r, slow):
    R, H = features(name, r, slow)
    return w[0] * (R - st[0]) / st[1] + w[1] * (H - st[2]) / st[3]


def main():
    res = {"configs": []}
    for r, slow in CFG:
        loo = []
        for n in CAL:
            tr = [m for m in CAL if m != n]
            w, st = fit(tr, r, slow)
            loo.append(np.corrcoef(predict(n, w, st, r, slow), B[n])[0, 1])
        w, st = fit(CAL, r, slow)
        pb = predict("bonang", w, st, r, slow)
        row = {"r": r, "slow": slow, "loo_r_mean": float(np.mean(loo)), "loo_r": dict(zip(CAL, map(float, loo))),
               "w_rough": float(w[0]), "w_harm": float(w[1]),
               "bonang_val_r": float(np.corrcoef(pb, B["bonang"])[0, 1])}
        res["configs"].append(row)
        print(f"r={r} slow={slow is not None}  LOO r={np.mean(loo):.3f}  w=({w[0]:.3f},{w[1]:.3f})  "
              f"bonang validation r={row['bonang_val_r']:.3f}")

    best = max(res["configs"], key=lambda c: c["loo_r_mean"])
    r, slow = best["r"], (tuple(best["slow"]) if best["slow"] else None)
    w, st = fit(CAL, r, slow)
    res["selected"] = {"r": r, "slow": slow, "w": list(map(float, w))}
    curves = {n: predict(n, w, st, r, slow) for n in STIM}
    pb = curves["bonang"]
    res["validation_bonang"] = {
        "pearson": float(np.corrcoef(pb, B["bonang"])[0, 1]),
        "baseline_harmonic_behaviour_as_predictor": float(np.corrcoef(B["harmonic"], B["bonang"])[0, 1]),
        "peaks_measured": peaks(B["bonang"]).tolist(), "peaks_pred": peaks(pb, min_prom=0.02).tolist(),
        "peaks_pred_bonang_x_bonang": peaks(curves["bonang_x_bonang"], min_prom=0.02).tolist(),
        "peaks_pred_harmonic": peaks(curves["harmonic"], min_prom=0.02).tolist(),
    }
    # rescale predicted curves to the behavioural SD of the harmonic curve for use in the scale model
    np.savez(os.path.join(ROOT, "results/cache/composite_curves.npz"), grid=GRID, **curves)
    json.dump(res, open(os.path.join(ROOT, "results/composite.json"), "w"), indent=1)
    print(json.dumps(res["selected"]), json.dumps(res["validation_bonang"], indent=1))


if __name__ == "__main__":
    main()
