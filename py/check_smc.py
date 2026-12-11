import sys, os, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import *
c = load_curve('harmonic')
for k in (5, 7):
    t = time.time(); z = smc_logZ(k, c, seed=1); z2 = smc_logZ(k, c, seed=2)
    s = Simplex(k); H = s.H('h', c)
    for b, a, a2 in zip(BETAS, z, z2):
        if b in BETAS[[0, 5, 10, 15, 20, 25, 30]]:
            print(k, f'{b:8.2f} smc={a:9.3f} smc2={a2:9.3f} is={s.logZ(b,H):9.3f} ess={s.ess(b,H):8.0f}')
    print('time', time.time() - t)
