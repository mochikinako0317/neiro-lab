"""Stage 0: timbre-specific consonance curves from Marjieh et al. 2024 dyad ratings.

Gaussian-kernel smoothing (bandwidth 0.2 st, as in the paper) of participant-z-scored
ratings over interval v1 (semitones). Bootstrap over participants for peak CIs.
Writes data/curves/consonance_<timbre>.csv and results/curves.png.
"""
import os, sys
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data/raw/osf/ext/consonance-and-timbre-data/data-csv")
OUT = os.path.join(ROOT, "data/curves")
FILES = {
    "harmonic": "rating_dyh3dd.csv",
    "stretched": "rating_dys3dd.csv",
    "compressed": "rating_dyc3dd.csv",
    "bonang": "gamelan_dyad_gamdyrt.csv",
    "pure": "pure_dyad_purdyrt.csv",
}
GRID = np.round(np.arange(0.0, 15.0 + 1e-9, 0.01), 2)
BW = 0.2


def load(timbre):
    d = pd.read_csv(os.path.join(RAW, FILES[timbre]))
    # z-score within participant (removes individual scale use)
    g = d.groupby("participant_id")["rating"]
    sd = g.transform("std").replace(0, np.nan)
    d["z"] = (d["rating"] - g.transform("mean")) / sd
    return d.dropna(subset=["z"])


def smooth(x, y, grid=GRID, bw=BW):
    w = np.exp(-0.5 * ((grid[:, None] - x[None, :]) / bw) ** 2)
    return (w @ y) / w.sum(1)


def peaks(curve, grid=GRID, min_prom=0.05):
    from scipy.signal import find_peaks
    idx, _ = find_peaks(curve, prominence=min_prom)
    return grid[idx]


def bootstrap(d, n=200, seed=0):
    rng = np.random.default_rng(seed)
    pids = d["participant_id"].unique()
    by = {p: g for p, g in d.groupby("participant_id")}
    curves = []
    for _ in range(n):
        s = pd.concat([by[p] for p in rng.choice(pids, len(pids))])
        curves.append(smooth(s["v1"].values, s["z"].values))
    return np.array(curves)


def main():
    os.makedirs(OUT, exist_ok=True)
    nboot = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    allc = {}
    for t in FILES:
        d = load(t)
        c = smooth(d["v1"].values, d["z"].values)
        B = bootstrap(d, nboot)
        lo, hi = np.percentile(B, [2.5, 97.5], axis=0)
        os.makedirs(os.path.join(ROOT, "results/cache"), exist_ok=True)
        np.save(os.path.join(ROOT, f"results/cache/boot_{t}.npy"), B[:100].astype(np.float32))
        pd.DataFrame({"interval_st": GRID, "z": c, "lo": lo, "hi": hi,
                      "sd": B.std(0)}).to_csv(os.path.join(OUT, f"consonance_{t}.csv"), index=False)
        pk = peaks(c)
        # bootstrap CI of each main peak location (nearest local max within ±0.4 st)
        rows = []
        for p in pk:
            m = (GRID > p - 0.4) & (GRID < p + 0.4)
            locs = GRID[m][B[:, m].argmax(1)]
            rows.append(f"{p:.2f} [{np.percentile(locs,2.5):.2f},{np.percentile(locs,97.5):.2f}]")
        print(f"{t:10s} n={d.participant_id.nunique():4d} ratings={len(d)} peaks: " + "; ".join(rows))
        allc[t] = (c, lo, hi)
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(len(allc), 1, figsize=(9, 2.0 * len(allc)), sharex=True)
    for a, (t, (c, lo, hi)) in zip(ax, allc.items()):
        a.fill_between(GRID, lo, hi, color="0.8"); a.plot(GRID, c, "k", lw=1)
        for p in peaks(c): a.axvline(p, color="tab:red", lw=0.5)
        a.set_ylabel(t); a.set_xticks(range(16)); a.grid(alpha=.3)
    ax[-1].set_xlabel("interval (semitones)")
    fig.tight_layout(); fig.savefig(os.path.join(ROOT, "results/curves.png"), dpi=120)


if __name__ == "__main__":
    main()
