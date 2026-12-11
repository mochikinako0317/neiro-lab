import os, pandas as pd, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
d = pd.read_csv(os.path.join(ROOT, 'data/raw/damusc/measured_scales.csv'))
print(pd.read_csv(os.path.join(ROOT,'data/raw/damusc/column_key.csv')).to_string()[:2500])
d['steps'] = d.Intervals.str.split(';').apply(lambda x: [float(v) for v in x])
d['k'] = d.steps.apply(len); d['span'] = d.steps.apply(sum)
print(d.Inst_type.value_counts(dropna=False).to_string())
print(d.Measured_type.value_counts(dropna=False).to_string())
print(d['Melodic / Harmonic'].value_counts(dropna=False).to_string() if 'Melodic / Harmonic' in d else '')
oct_ = d[(d.span>1100)&(d.span<1300)]
print('near-octave scales by k:', oct_.k.value_counts().sort_index().to_string())
print(pd.crosstab(oct_.k, oct_.Inst_type).to_string())
print(oct_[oct_.Inst_type.astype(str).str.contains('dio',na=False)][['MeasuredID','Name','Culture','Instrument','k','Intervals']].to_string())
