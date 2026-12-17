import numpy as np,pandas as pd
from pathlib import Path
o=Path(__file__).resolve().parent/'hasil'
r=pd.read_csv(o/'F_test.csv')
v=np.load(o/'F_choices.npz')
e=v['b']!=v['y'][:,None]
assert not (v['D']&v['b']&~v['PA']).any()
assert ((v['D']&v['b'])==(v['PA']&v['b'])).all()
assert np.array_equal(v['D'].sum(0),v['PA'].sum(0))
for row in r[(r['mode']=='all')&(r.quota==20)].itertuples():
 s=v[row.rule];assert (s.sum(),(s&e&v['b']).sum(),(s&e&~v['b']).sum(),(s&e).sum(),(s&e).any(1).sum())==(row.slots,row.real,row.fake,row.hits,row.images)
boot=np.load(o/'F_boot.npy')
assert boot[0].tolist()==[8021,8315,8315]
print('PA-D',np.quantile((boot[1:,1]-boot[1:,0])*100/len(e),[.025,.975]))
print('false flags and total per member')
m=[]
for j in range(6):
 for method in ['D','R','PR','PA']:
  hit=v[method][:,j]&e[:,j]
  m.append([j,method,e[:,j].sum(),(hit&v['b'][:,j]).sum(),hit.sum()])
pd.DataFrame(m,columns='member rule errors false_flags hits'.split()).to_csv(o/'F_members.csv',index=False)
print(np.array(m).reshape(6,4,5)[:,:,4])
