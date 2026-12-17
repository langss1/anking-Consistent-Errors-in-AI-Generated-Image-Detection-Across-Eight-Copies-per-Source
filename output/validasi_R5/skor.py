import numpy as np,pandas as pd,time
from pathlib import Path
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
root=Path(__file__).resolve().parent
b=root.parent/'lanjutan/bukti';o=root/'hasil';o.mkdir(exist_ok=True)
a=np.load(b/'A.npz')
tic=time.perf_counter()
rows=[];raw=[]
def model(x,t):
 f=make_pipeline(StandardScaler(),LogisticRegression(class_weight='balanced',C=1,max_iter=300))
 f.fit(x[:,t].reshape(-1,6),np.tile(a['y'][t],30),logisticregression__sample_weight=np.full(30*len(t),1/30))
 return f
for domain in ['A','R']:
 z=np.load(b/(domain+'.npz'))
 m=z['x'].mean(2);pred=m>0;N=len(z['y'])
 stab=(z['x']>0).all(2)|(z['x']<=0).all(2)
 y=z['y'][None,:,None];err=pred!=y
 votes=pred.sum(2,keepdims=True)
 rules={'D':np.where(pred,6-votes,votes)}
 for tag,fun in [('R',np.arcsinh),('S',lambda x:(x>0).astype(float))]:
  X=fun(a['x'].mean(2));U=fun(m)
  q=np.zeros(m.shape[:2])
  folds=[(np.arange(len(a['y'])),np.arange(N))] if domain=='R' else GroupKFold(5).split(a['y'],groups=a['c'])
  for t,h in folds:q[:,h]=model(X,t).predict_proba(U[:,h].reshape(-1,6))[:,1].reshape(30,-1)
  rules[tag]=np.where(pred,1-q[:,:,None],q[:,:,None])
 tie=np.random.default_rng(74).random(m.shape);tie[stab]=np.random.default_rng(73).random(stab.sum())
 np.savez_compressed(o/f'base_{domain}.npz',tie=tie,pred=pred,stab=stab,y=y,**rules)
