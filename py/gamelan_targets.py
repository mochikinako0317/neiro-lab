"""List measured gamelan (slendro/pelog) scales in DaMuSc; write data/targets/*.csv."""
import os, pandas as pd, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
d = pd.read_csv(os.path.join(ROOT, 'data/raw/damusc/measured_scales.csv'))
print(d.shape); print(d.Culture.value_counts().head(12).to_string())
m = d[d.Name.str.contains('lendro|elog|alendro', regex=True, na=False) | d.Culture.str.contains('amelan', na=False)]
pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 70)
print(len(m)); print(m[['MeasuredID', 'Name', 'Culture', 'Country', 'Instrument', 'Intervals', 'RefID', 'Octave_modified']].to_string())
