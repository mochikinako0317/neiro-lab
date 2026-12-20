"""T-0045 figures: (1) per-culture H7a; (2) equal-k alignment shift vs gain across three scale systems."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from model import ROOT
R = json.load(open(os.path.join(ROOT, "results/t45.json"))); H = json.load(open(os.path.join(ROOT, "results/t45_posthoc.json")))
OUT = os.path.join(ROOT, "results")

def fig_h7():
    pc = R["H7a"]["per_culture"]; items = sorted(pc.items(), key=lambda x: x[1])
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.barh(range(len(items)), [v for _, v in items], color=["#c2722b" if v > 0 else "#3b6ea8" for _, v in items], height=0.6)
    ax.set_yticks(range(len(items))); ax.set_yticklabels([k for k, _ in items], fontsize=9)
    ax.axvline(0, color="#222", lw=0.8)
    m, (lo, hi) = R["H7a"]["mean"], R["H7a"]["ci"]
    ax.set_title(f"7-note idiophone scales: ideal bar − harmonic, mean {m:+.2f} [{lo:.2f}, {hi:.2f}]", fontsize=9, loc="left")
    ax.set_xlabel("δlogP difference per scale (nats), culture mean"); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig3_h7_cultures.png"), dpi=140)

def fig_ak():
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    harmA7 = None
    pts = []
    for n, v in H["A7_vs_H7a"].items():
        pts.append(("7-note idiophones (bar variants)", v["A7_minus_harm"], v["H7a"], "o", "#c2722b"))
    for n, v in H["saron_family"].items():
        pts.append(("pelog (saron/gender keys), A9", v["A9"], v["pelog_gain_over_melody"][0], "s", "#6a4c93"))
        pts.append(("slendro (saron/gender keys), A5", v["A5"], v["slendro_gain_over_melody"][0], "^", "#3b6ea8"))
    seen = set()
    for lab, x, y, mk, col in pts:
        ax.scatter(x, y, marker=mk, color=col, s=40, label=None if lab in seen else lab); seen.add(lab)
    ax.axhline(0, color="#888", lw=0.7); ax.axvline(0, color="#888", lw=0.7, ls=":")
    ax.set_xlabel("equal-k alignment of the instrument's predicted curve\n(7-note: A7 minus harmonic A7; pelog: A9; slendro: A5)")
    ax.set_ylabel("gain on the scales (nats/scale)\n(7-note: vs harmonic; pelog/slendro: vs melody-only)")
    ax.legend(frameon=False, fontsize=8); ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Post hoc: one quantity orders the fits in three scale systems", fontsize=9, loc="left")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig3_ak.png"), dpi=140)

fig_h7(); fig_ak()
