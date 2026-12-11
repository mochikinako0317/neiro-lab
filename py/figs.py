"""Figures for the primary analysis + interval decomposition table."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from model import *

R = json.load(open(os.path.join(ROOT, "results/primary.json")))
T = pd.read_csv(os.path.join(ROOT, "results/primary_per_scale.csv"))
BH = R["beta_h"]
COL = {"harmonic": "#3b6ea8", "bonang": "#c2722b", "melody": "#777777"}
PENTA = np.array([200., 200, 300, 200, 300]); EQ5 = np.full(5, 240.)


def fig_curves():
    fig, ax = plt.subplots(figsize=(9, 3.6))
    x = np.arange(0, 1501) / 100
    for c in ("harmonic", "bonang"):
        ax.plot(x, load_curve(c), color=COL[c], lw=1.6, label={"harmonic": "harmonic tone", "bonang": "bonang (metallophone)"}[c])
    for v in (2.4, 4.8, 7.2, 9.6, 12):
        ax.axvline(v, color=COL["bonang"], ls=":", lw=1)
    for v in (2, 4, 7, 9, 12):
        ax.axvline(v, color=COL["harmonic"], ls="--", lw=0.6, alpha=.6)
    ax.set_xlim(0, 15); ax.set_xticks(range(16))
    ax.set_xlabel("interval (semitones)"); ax.set_ylabel("pleasantness (z)")
    ax.set_title("Human consonance by timbre (Marjieh et al. 2024 data). dotted = slendro 5-TET degrees, dashed = pentatonic")
    ax.title.set_fontsize(9); ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(ROOT, "results/fig_curves.png"), dpi=130)


def fig_profile():
    b = np.array(R["betas"]); fig, ax = plt.subplots(figsize=(5, 3.4))
    for c in ("harmonic", "bonang"):
        ax.plot(b[1:], R["profile_C"][c][1:], color=COL[c], label=c)
    ax.axhline(R["profile_C"]["harmonic"][0], color=COL["melody"], ls="--", label="melody only")
    ax.axvline(BH, color="k", lw=.6)
    ax.set_xscale("log"); ax.set_ylim(-5, 8)
    ax.set_xlabel("harmony strength β"); ax.set_ylabel("mean δlogP, non-Indonesian scales")
    ax.legend(frameon=False, fontsize=8); fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "results/fig_profile.png"), dpi=130)


def fig_scatter():
    fig, ax = plt.subplots(figsize=(5.2, 5))
    for s, m, lab in (("C", "o", "non-Indonesian (calibration)"), ("S", "s", "Indonesian slendro"), ("P", "^", "Indonesian pelog")):
        t = T[T.set == s]
        ax.scatter(t.dlogp_harmonic, t.dlogp_bonang, marker=m, s=18, alpha=.7, label=f"{lab} (n={len(t)})")
    lim = [min(T.dlogp_harmonic.min(), T.dlogp_bonang.min()) - 1, max(T.dlogp_harmonic.max(), T.dlogp_bonang.max()) + 1]
    ax.plot(lim, lim, "k", lw=.5); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("δlogP with harmonic-tone consonance"); ax.set_ylabel("δlogP with bonang consonance")
    ax.set_title(f"Each measured scale (β = {BH:.0f}); above the line = bonang fits better", fontsize=9)
    ax.legend(frameon=False, fontsize=8); fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "results/fig_scatter.png"), dpi=130)


def decomposition():
    rows = []
    for c in ("harmonic", "bonang"):
        cu = load_curve(c)
        for name, s in (("pentatonic 200/300", PENTA), ("5-TET 240", EQ5)):
            iv = pair_intervals(s[None])[0]
            rows.append({"curve": c, "scale": name, "H": float(cu[np.rint(iv).astype(int)].mean()),
                         "melody": float(melody(s[None])[0])})
    df = pd.DataFrame(rows)
    df["F_at_beta_h"] = df.melody + BH * df.H
    print(df.round(3).to_string(index=False))
    # which intervals matter: curve values at the scale intervals
    for c in ("harmonic", "bonang"):
        cu = load_curve(c)
        print(c, "c(200,300,500,700,900,1000)=", [round(cu[v], 2) for v in (200, 300, 500, 700, 900, 1000)],
              " c(240,480,720,960)=", [round(cu[v], 2) for v in (240, 480, 720, 960)])
    df.to_csv(os.path.join(ROOT, "results/decomposition.csv"), index=False)


if __name__ == "__main__":
    fig_curves(); fig_profile(); fig_scatter(); decomposition()
