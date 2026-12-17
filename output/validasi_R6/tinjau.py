import numpy as np,pandas as pd
from pathlib import Path
from scipy.stats import rankdata
p=Path(__file__).resolve().parent
o=p/'hasil'
def build(m):
 b=m>0
 d=np.where(b,6-b.sum(1)[:,None],b.sum(1)[:,None])
 r=(rankdata(m,axis=0)-.5).mean(1)/len(m)
 s=b.mean(1)
 return dict(D=d,S=s,V=r,M=.5*(s+r))
def choose(m,stable,tie,y,quota=20,ref=None):
 b=m>0
 scores=build(m)
 if ref is not None:scores.update(ref)
 take={};K=(stable.sum(0)*quota//100)
 for key,c in scores.items():
  risk=c if c.ndim==2 else np.where(b,1-c[:,None],c[:,None])
  for flag in [0,1] if key!='D' else [0]:
   pin=b&take['D'] if flag else np.zeros_like(b)
   order=np.lexsort((tie,-risk,~pin),axis=0)
   sel=order.argsort(axis=0)<K
   if flag:assert sel[pin].all()
   take[('P' if flag else '')+key]=sel
 return take
def summary(take,b,y):
 err=b!=y[:,None]
 return [[key,s.sum(),(s&err&b).sum(),(s&err&~b).sum(),(s&err).sum(),(s&err).any(1).sum()] for key,s in take.items()]
if __name__=='__main__':
 results=[]
 for name in ['A','R']:
  z=dict(np.load(p.parent/'lanjutan/bukti'/f'{name}.npz'))
  old=dict(np.load(p.parent/'validasi_R5/hasil'/f'base_{name}.npz'))
  for i,m in enumerate(z['x'].mean(2)):
   take=choose(m,old['stab'][i],old['tie'][i],z['y'],ref={'R':old['R'][i],'T':old['S'][i]})
   results+=[[name,i]+r for r in summary(take,m>0,z['y'])]
 df=pd.DataFrame(results,columns='domain panel rule slots real fake hits images'.split())
 df.to_csv(o/'panel.csv',index=False)
 s=df.groupby(['domain','rule']).sum().drop(columns='panel')
 assert s.loc[('R','PR'),'hits']==1921
 print(s)
