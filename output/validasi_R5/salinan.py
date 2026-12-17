import numpy as np,pandas as pd
from pathlib import Path
p=Path(__file__).resolve().parent
a=np.load(p.parent/'lanjutan/bukti/R.npz')
d=pd.read_csv(p.parents[1]/'experiments_20261216/data/ReWIND_calibrated_AT.csv')
cols=['DMID','CoDE','D3','B-Free','DRCT','CO-SPY']
g=d.groupby('src',sort=True)
assert g.md5.nunique().eq(g.size()).all() and d.md5.nunique()==len(d)
assert np.allclose(d[cols].values[a['rows']],a['x'])
assert np.array_equal(a['y'],g.first().label.eq('FAKE').values)
for i,ids in enumerate(g.indices.values()):
 assert np.isin(a['rows'][:,i],ids).all()
 assert (np.diff(np.sort(a['rows'][:,i],axis=1),axis=1)>0).all()
n=g.size().values
pos=d[cols].gt(0).groupby(d.src,sort=True).sum().values
np.savez_compressed(p/'input/hold.npz',n=n,pos=pos)
print(n.sum(),n.min(),n.max())
