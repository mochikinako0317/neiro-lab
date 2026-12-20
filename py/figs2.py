"""Stage-2 figures: composite-model validation + bonang-bonang prediction; H6 adjacent-step
correlation; E8 equal-5 alignment vs slendro gain."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from model import ROOT
import composite as cm

COL = {"harmonic": "#3b6ea8", "bonang": "#c2722b", "pred": "#c2722b", "grey": "#888888", "ink": "#222222"}
OUT = os.path.join(ROOT, "results")
C2 = np.load(os.path.join(OUT, "cache/composite_curves.npz"))
x = cm.GRID


def z(v):
    return (v - v.mean()) / v.std()


def fig_composite():
    fig, ax = plt.subplots(2, 1, figsize=(8, 5.2), sharex=True)
    ax[0].plot(x, z(cm.behaviour("bonang")), color=COL["ink"], lw=1.4, label="measured (bonang over harmonic, Study 2C)")
    ax[0].plot(x, z(C2["bonang"]), color=COL["pred"], lw=1.4, ls="--", label="model prediction (bonang data not used)")
    ax[0].set_title("A. Validation: composite model fitted on 9 non-bonang timbres", loc="left", fontsize=10)
    ax[1].plot(x, z(C2["harmonic"]), color=COL["harmonic"], lw=1.4, label="harmonic × harmonic (predicted)")
    ax[1].plot(x, z(C2["bonang_x_bonang"]), color=COL["bonang"], lw=1.8, label="bonang × bonang (predicted, never measured)")
    ax[1].set_title("B. Prediction for the unmeasured case", loc="left", fontsize=10)
    for a in ax:
        for v in (2.4, 4.8, 7.2, 9.6, 12):
            a.axvline(v, color=COL["grey"], ls=":", lw=0.8)
        a.legend(frameon=False, fontsize=8, loc="upper right"); a.set_ylabel("consonance (z)")
        a.spines[["top", "right"]].set_visible(False)
    ax[1].set_xlim(0, 15); ax[1].set_xticks(range(16)); ax[1].set_xlabel("interval (semitones); dotted = slendro 5-TET degrees")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig2_composite.png"), dpi=140)


def fig_h6():
    S2 = json.load(open(os.path.join(OUT, "stage2.json"))); P = json.load(open(os.path.join(OUT, "stage2_pred.json")))["H6_pred"]
    obs, ci = S2["H6"]["rho1"], S2["H6"]["ci"]
    rows = [("step-only models\n(melody, any evenness L)", P["melody_only"]["rho1"]),
            ("harmonic curve (measured)", P["harmonic_measured_beta_h"]["rho1"]),
            ("bonang curve (measured)", P["bonang_measured_beta_h"]["rho1"]),
            ("bonang×bonang (predicted)", P["bxb_composite_beta_c"]["rho1"]),
            ("fixed template +\nindependent note error", -0.5)]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.axvspan(ci[0], ci[1], color="#f1dcc7"); ax.axvline(obs, color=COL["bonang"], lw=2)
    ax.text(obs, len(rows) - 0.35, f"slendro observed {obs:.2f}\n95% CI [{ci[0]:.2f}, {ci[1]:.2f}]", ha="center", fontsize=8)
    for i, (lab, v) in enumerate(rows):
        ax.plot(v, i, "o", color=COL["ink"], ms=7)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows], fontsize=8)
    ax.set_ylim(-0.6, len(rows) + 0.2); ax.set_xlim(-0.65, -0.15)
    ax.set_xlabel("correlation of adjacent step deviations ρ1 (slendro, 36 scales)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig2_h6.png"), dpi=140)


def fig_e8():
    E = json.load(open(os.path.join(OUT, "e8_random.json")))
    rows = E["rows"]
    a5 = np.array([r["A5"] for r in rows[1:]]); g = np.array([r["gain_S"] for r in rows[1:]])
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(a5, g, s=10, color=COL["grey"], alpha=.6, label="300 random 4-partial spectra (tone × itself)")
    b = rows[0]
    ax.scatter([b["A5"]], [b["gain_S"]], s=60, color=COL["bonang"], zorder=3, label="bonang × bonang")
    ax.set_xlabel("equal-5 alignment of the predicted curve, A5 (SD units)")
    ax.set_ylabel("slendro: gain over melody-only (nats/scale)")
    ax.set_title(f"Spearman ρ = {E['summary']['spearman_A5_gain']:.2f}; bonang above {100*(1-E['summary']['frac_gain_ge_bonang']):.0f}% of spectra",
                 fontsize=9, loc="left")
    ax.legend(frameon=False, fontsize=8); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig2_e8.png"), dpi=140)


if __name__ == "__main__":
    fig_composite(); fig_h6(); fig_e8()
