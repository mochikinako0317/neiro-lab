"""E4 (exploratory): does the consonance curve predict slendro's stretched period?

Equal 5-note scale with free period P. F(P) = M(steps) - P/I0 + beta * H_P, where H_P
averages c over all ordered within-period pairs plus each note's period partner c(P).
Reports argmax P per curve; measured slendro median period = 1213 cents.
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from model import *

I0 = 79.0
BH = json.load(open(os.path.join(ROOT, "results/primary.json")))["beta_h"]
th = np.load(os.path.join(ROOT, "results/cache/theory_curves.npz"))
curves = {"emp_harmonic": load_curve("harmonic"), "emp_bonang": load_curve("bonang"),
          "emp_stretched": load_curve("stretched"),
          "th_harmonic10": th["harmonic10"], "th_bonang_x_harm4": th["bonang_x_harm4"],
          "th_bonang_x_bonang": th["bonang_x_bonang"]}
Ps = np.arange(1150, 1281, 1.0)
out = {}
for name, cu in curves.items():
    for kname, base in (("eq5", np.full(5, 0.2)), ("penta", np.array([2, 2, 3, 2, 3]) / 12)):
        F = []
        for P in Ps:
            st = base * P
            iv = pair_intervals(st[None], P)[0]
            vals = np.concatenate([cu[np.rint(iv).astype(int)], np.full(5, cu[int(round(P))])])
            F.append(melody(st[None])[0] - P / I0 + BH * vals.mean())
        out[f"{name}/{kname}"] = int(Ps[int(np.argmax(F))])
print(json.dumps(out, indent=1))
json.dump(out, open(os.path.join(ROOT, "results/e4_octave.json"), "w"), indent=1)
