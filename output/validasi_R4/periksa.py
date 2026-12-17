from pathlib import Path
import numpy as np,pandas as pd
o=Path(__file__).resolve().parent/'hasil'
z=np.load(o/'F_picks.npz')
d=pd.read_csv(o/'F_panels.csv')
assert len(d)==210
for r in d.itertuples():
 ix=z[r.policy][r.panel]
 assert len(np.unique(ix))==32
 a=z['A'][r.panel,ix];b=z['B'][r.panel,ix]
 assert (a.sum(),b.sum(),(a+b).sum(),(3*a+b).sum(),sum(a+b>0))==(r.authentic,r.synthetic,r.hits,r.weighted,r.sources)
p=d.groupby('policy').mean(numeric_only=True)
for r in pd.read_csv(o/'F_effect.csv').itertuples():
 assert np.isclose(r.delta,p.loc[r.method,r.metric]-p.loc[r.control,r.metric])
print('Foto: 210 antrean, 32 sumber unik per antrean, galat dan selisih cocok.')
