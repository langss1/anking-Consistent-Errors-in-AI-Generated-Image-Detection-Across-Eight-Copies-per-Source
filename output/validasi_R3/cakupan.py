from pathlib import Path
import numpy as np,pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
root=Path(__file__).resolve().parent
b=root.parent/'lanjutan'/'bukti'
out=root/'hasil'
a=np.load(b/'A.npz');r=np.load(b/'R.npz')
x=np.arcsinh(a['x'].mean(2)).reshape(-1,6)
model=make_pipeline(StandardScaler(),LogisticRegression(class_weight='balanced',C=1,max_iter=300))
model.fit(x,np.tile(a['y'],30),logisticregression__sample_weight=np.full(len(x),1/30))
m=r['x'].mean(2);z=np.arcsinh(m)
q=model.predict_proba(z.reshape(-1,6))[:,1].reshape(30,-1,1)
pred=m>0
y=r['y'][None,:,None]
err=pred!=y
stable=(r['x']>0).all(2)|(r['x']<=0).all(2)
v=pred.sum(2,keepdims=True)
D=np.where(pred,6-v,v)
R=np.where(pred,1-q,q)
M=np.where(pred,-z.mean(2,keepdims=True),z.mean(2,keepdims=True))
tie=np.random.default_rng(74).random(m.shape)
tie[stable]=np.random.default_rng(73).random(stable.sum())
N=len(r['y'])
W=np.random.default_rng(73).multinomial(N,np.full(N,1/N),size=2000).astype(np.int16)[:,r['c']]
den=W @ err.sum((0,2))
rows=[];picks={}
for name,score in [('locked',np.where(stable,R,-np.inf)),('R',R),('D',D),('M',M)]:
 sel=np.zeros_like(err);counts=np.zeros(len(W))
 for i in range(30):
  for j in range(6):
   ix=np.lexsort((tie[i,:,j],-score[i,:,j]))
   k=stable[i,:,j]
   sel[i,ix[:k.sum()//5],j]=1
   e=err[i,ix,j]
   v=W[:,ix];ends=v.cumsum(1,dtype=np.int16)
   counts+=np.clip(W[:,k].sum(1)[:,None]//5-ends[:,e]+v[:,e],0,v[:,e]).sum(1)
 if name=='locked':
  ref=counts.copy()
  assert (sel&err).sum()==1593 and not (sel&~stable).any()
 assert sel.sum()==2598
 picks[name]=sel
 hit=sel&err
 lo,hi=np.quantile(100*(counts-ref)/den,[.025,.975])
 rows.append([name,err.sum(),hit.sum(),(hit&stable).sum(),(hit&~stable).sum(),(hit&~y).sum(),100*hit.sum()/err.sum(),lo,hi])
np.savez_compressed(out/'F_scope.npz',stable=stable,err=err,**picks)
s=pd.DataFrame(rows,columns='rule errors hits stable unstable authentic pooled lo hi'.split())
print(s.to_string(index=False));s.to_csv(out/'F_scope.csv',index=False)

