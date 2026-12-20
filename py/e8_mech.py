"""E8 mechanism: (a) which composite component carries the 5-fold component A5;
(b) 5-fold alignment D5 of the partial-difference set (pitch classes of f_upper/f_lower ratios)."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import composite as cm
from stage2_explore_lib import fourier5, align5

sel = json.load(open(os.path.join(cm.ROOT, "results/composite.json")))["selected"]
r, slow = sel["r"], tuple(sel["slow"]) if sel["slow"] else None
out = {"A5_components": {}, "D5": {}}
for name in ("harmonic", "bonang", "bonang_x_bonang", "pure", "stretched", "compressed"):
    R, H = cm.features(name, r, slow)
    out["A5_components"][name] = {"roughness(-)": fourier5(-R), "harmonicity": fourier5(H)}
    (rl, al), (ru, au) = cm.STIM[name]
    pcs = (1200 * np.log2(ru[None, :] / rl[:, None])) % 1200
    w = al[:, None] * au[None, :]
    out["D5"][name] = align5(pcs, w)
    out["A5_total"] = out.get("A5_total", {}); out["A5_total"][name] = fourier5(cm.np.load(os.path.join(cm.ROOT, "results/cache/composite_curves.npz"))[name])
print(json.dumps(out, indent=1))
json.dump(out, open(os.path.join(cm.ROOT, "results/e8_mech.json"), "w"), indent=1)
