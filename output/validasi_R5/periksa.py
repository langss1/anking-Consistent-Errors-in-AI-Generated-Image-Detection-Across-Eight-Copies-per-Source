from pathlib import Path
import numpy as np
import pandas as pd
p=Path(__file__).resolve().parent
o=p/'hasil'
b=np.load(o/'base_R.npz')
y=b['y']
pred=b['pred']
wrong=y!=pred
stable=b['stab']
assert (stable.sum(),wrong.sum(),(wrong&stable).sum())==(13335,8807,3053)
z=np.load(o/'protected.npz')
slots=stable.sum(1)//5
pin=z['D']&pred
assert slots.sum()==2598 and pin.sum()==1353
d=pd.read_csv(o/'protected_total.csv')
d=d[(d.iloc[:,0]=='R')&(d.iloc[:,1]=='open')&(d.iloc[:,2]==20)].set_index(d.columns[3])
for tag in z.files:
 s=z[tag]
 assert (s.sum(1)==slots).all()
 if tag.startswith('P'): assert s[pin].all()
 hit=wrong&s
 assert list(d.loc[tag].values[-3:])==[(hit&~y).sum(),(hit&y).sum(),hit.sum()]
assert (wrong&pin).sum()==952 and (wrong&z['PR']).sum()==1921
q=pd.read_csv(o/'directions.csv')
assert len(q)==1080
for row in pd.read_csv(o/'summary.csv').itertuples():
 cells=q[(q.data==row.data)&(q.rule==row.rule)&(q.quota==row.quota)]
 assert len(cells)==30 and np.isclose(cells.H.mean(),row.H)
 assert cells.caught_A.sum()==row.caught_A and cells.caught_B.sum()==row.caught_B
 assert np.allclose(cells.H,100*(cells.caught_A+cells.caught_B)/(cells.total_A+cells.total_B))
print('Galat dan kuota cocok. Semua 952 temuan salah tuduh acuan masuk antrean terlindung.')
