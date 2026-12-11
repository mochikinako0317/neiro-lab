import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from model import *
d = load_scales()
print(d.groupby(['set','k']).size().to_string())
print('C cultures:', d[d.set=='C'].Culture.nunique())
cur = {t: load_curve(t) for t in ['harmonic','bonang']}
for k in (5,7):
    s = Simplex(k)
    for t in cur:
        H = s.H(t, cur[t])
        for b in (0, 10, 100, 1000):
            print(k, t, b, 'logZ=%.2f ess=%.0f' % (s.logZ(b,H), s.ess(b,H)))
