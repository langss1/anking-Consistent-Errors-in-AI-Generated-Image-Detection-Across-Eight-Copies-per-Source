from forensik import *
from sklearn.model_selection import GroupKFold
def level(k):
 file=out/f'A{k}.npz'
 if file.exists():return dict(np.load(file))
 d=pd.read_csv(o.parents[1]/'experiments_20261216/data/AncesTree_test_calibrated.csv')
 d=d[d.level==k].copy()
 g=d.groupby('src',sort=True)
 ix=np.array([np.concatenate([r.choice(a,8,replace=False) for a in g.indices.values()]) for r in map(np.random.default_rng,range(1201,1231))])
 z=dict(x=d[D].values[ix].reshape(30,len(g),8,6),u=d.IQA_TReS.to_numpy()[ix].reshape(30,len(g),8),y=g.first().label.eq('FAKE').values,c=panel(False)['c'],rows=d.index.values[ix].reshape(30,len(g),8))
 np.savez_compressed(file,**z)
 return z
a=setup(panel(False))
rows=[]
for k in ['R',3,5]:
 b=setup(panel(True) if k=='R' else level(k))
 if k=='R':fit(a,b,np.arange(len(a['y'])),np.arange(len(b['y'])),['gabung','lama'])
 else:
  assert np.array_equal(a['y'],b['y'])
  for t,h in GroupKFold(5).split(a['y'],groups=a['c']):fit(a,b,t,h,['gabung','lama'])
 d=b['b'];cnt=d.groupby('panel').err.sum()
 d['mean']=-b['m'].mean(2)[d.panel,d.s]*d.arah
 d['asinh']=-b['z'].mean(2)[d.panel,d.s]*d.arah
 for name in ['D','gabung','lama','mayor','mean','asinh']:
  order=d.sort_values(['panel','j',name,'tie'],ascending=[True,True,False,True])
  g=order.groupby(['panel','j'])
  rank=g.cumcount()
  for quota in [10,20,30]:
   sel=rank<(g.err.transform('size')*quota//100)
   caught=(sel&order.err).groupby(order.panel).sum()
   rows.append(dict(domain=k,method=name,quota=quota,recall=100*(caught/cnt).mean(),caught=caught.mean(),capacity=sel.sum()/30,errors=cnt.mean()))
t=pd.DataFrame(rows)
print(t.pivot_table(index=['domain','quota'],columns='method',values='recall').round(2).to_string())
t.to_csv(out/'stres.csv',index=False)
