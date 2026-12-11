"""E5: iterated learning of 5-note scales with psychoacoustic selection (exploratory).

Each generation every learner hears n_teach random members of the previous generation
(perception noise TAU cents per note), averages them (social pooling), produces N_CAND
variants (production noise NU cents per note) and keeps one with probability ∝ exp(F).
Runs (vectorised over chains):
  A. stationary: start uniform, timbre harmonic / bonang, N=1 chain and N=10 pooled.
  B. timbre switch: start at anhemitonic pentatonic under bonang, start at 5-TET under harmonic.
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from model import *

R = json.load(open(os.path.join(ROOT, "results/primary.json")))
BH = R["beta_h"]
TAU, NU, N_CAND = 12.0, 15.0, 8
rng = np.random.default_rng(2026)
PENTA = np.array([200., 200, 300, 200, 300])
EQ5 = np.full(5, 240.)


def F(X, curve):
    return melody(X) + BH * harmony(X, curve)


def renorm(pos):
    """note positions (chains, k) with pos[:,0]=0 -> sorted steps summing to PERIOD."""
    pos = np.sort(np.mod(pos - pos[:, :1], PERIOD), 1)
    st = np.diff(np.concatenate([pos, np.full((len(pos), 1), PERIOD)], 1), axis=1)
    return np.maximum(st, 1.0) * PERIOD / np.maximum(st, 1.0).sum(1, keepdims=True)


def to_pos(steps):
    return np.concatenate([np.zeros((len(steps), 1)), np.cumsum(steps[:, :-1], 1)], 1)


def generation(pop, curve, n_teach):
    """pop: (chains, N, k) steps -> new pop."""
    C, N, k = pop.shape
    t = rng.integers(0, N, (C, N, n_teach))
    teach = np.take_along_axis(pop[:, None, :, :].repeat(N, 1), t[..., None].repeat(k, -1), 2)  # C,N,T,k
    heard = to_pos(teach.reshape(-1, k)) + rng.normal(0, TAU, (C * N * n_teach, k))
    heard[:, 0] = 0
    heard = renorm(heard).reshape(C, N, n_teach, k).mean(2)              # pooled steps
    base = to_pos(heard.reshape(-1, k))
    cand = base[:, None, :] + rng.normal(0, NU, (C * N, N_CAND, k)); cand[..., 0] = 0
    cs = renorm(cand.reshape(-1, k)).reshape(C * N, N_CAND, k)
    f = F(cs.reshape(-1, k), curve).reshape(C * N, N_CAND)
    p = np.exp(f - f.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    pick = (p.cumsum(1) > rng.random((C * N, 1))).argmax(1)
    return cs[np.arange(C * N), pick].reshape(C, N, k)


def canon(steps):
    """rotation minimising distance to sorted order — return rotation closest to target set later."""
    return steps


def rot_dist(X, target):
    """min over rotations of RMS difference of note positions (cents), X (n,k)."""
    pt = to_pos(target[None])[0]
    best = np.full(len(X), np.inf)
    for r in range(X.shape[1]):
        p = to_pos(np.roll(X, -r, 1))
        best = np.minimum(best, np.sqrt(((p - pt) ** 2).mean(1)))
    return best


def summarize(X):
    sd = X.std(1)
    iv = pair_intervals(X)
    fifth = (np.abs(iv - 702) <= 30).any(1)
    return {"n": len(X), "sd_median": float(np.median(sd)),
            "frac_equal": float((sd < 25).mean()), "frac_pentatonic": float(((sd > 35) & fifth).mean()),
            "dist_eq5_median": float(np.median(rot_dist(X, EQ5))), "dist_penta_median": float(np.median(rot_dist(X, PENTA))),
            "closer_to_penta": float((rot_dist(X, PENTA) < rot_dist(X, EQ5)).mean())}


def run(curve, chains, N, n_teach, gens, init, record=(0, 1, 2, 5, 10, 20, 50, 100, 200, 400)):
    pop = init(chains, N)
    traj = {}
    for g in range(gens + 1):
        if g in record:
            traj[g] = summarize(pop.reshape(-1, 5))
        if g < gens:
            pop = generation(pop, curve, n_teach)
    return pop, traj


def main():
    curves = {c: load_curve(c) for c in ("harmonic", "bonang")}
    uniform = lambda C, N: rng.dirichlet(np.ones(5), (C, N)) * PERIOD
    fixed = lambda s: (lambda C, N: np.broadcast_to(s, (C, N, 5)).copy())
    out = {"params": dict(beta=BH, tau=TAU, nu=NU, n_cand=N_CAND)}
    finals = {}
    for c, cu in curves.items():
        for N, T in ((1, 1), (10, 3)):
            pop, tr = run(cu, 200, N, T, 400, uniform)
            out[f"A_{c}_N{N}"] = tr; finals[f"A_{c}_N{N}"] = pop.reshape(-1, 5)
            print(c, N, tr[400])
    out["B_penta_under_bonang"] = run(curves["bonang"], 200, 10, 3, 400, fixed(PENTA))[1]
    out["B_eq5_under_harmonic"] = run(curves["harmonic"], 200, 10, 3, 400, fixed(EQ5))[1]
    out["B_penta_under_harmonic"] = run(curves["harmonic"], 200, 10, 3, 400, fixed(PENTA))[1]
    out["B_eq5_under_bonang"] = run(curves["bonang"], 200, 10, 3, 400, fixed(EQ5))[1]
    for k in [k for k in out if k.startswith("B_")]:
        print(k, {g: (round(v["closer_to_penta"], 2), round(v["sd_median"], 1)) for g, v in out[k].items()})
    # Boltzmann reference (SMC particles at beta_h) for comparison with A
    for c, cu in curves.items():
        _, parts = smc_logZ(5, cu, betas_out=np.array([0.0, BH]), return_particles=True)
        X, w = parts[float(BH)]
        idx = rng.choice(len(X), 4000, p=w / w.sum())
        out[f"boltzmann_{c}"] = summarize(X[idx]); finals[f"boltzmann_{c}"] = X[idx]
        print("boltzmann", c, out[f"boltzmann_{c}"])
    np.savez(os.path.join(ROOT, "results/cache/il_finals.npz"), **finals)
    json.dump(out, open(os.path.join(ROOT, "results/il.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
