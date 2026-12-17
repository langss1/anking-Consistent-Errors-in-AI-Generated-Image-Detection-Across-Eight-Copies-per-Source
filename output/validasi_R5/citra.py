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
for domain in ['A3','A','A5','R']:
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
 picks={};counts=stab.sum(1)
 for k,score in rules.items():
  ix=np.lexsort((tie,-score,~stab),axis=1)
  rank=np.argsort(ix,axis=1)
  for pct in [10,20,30]:
   sel=rank<(counts*pct//100)[:,None,:]
   assert (sel<=stab).all()
   hits=sel&err
   for i in range(30):
    raw.append([domain,k,pct,i,sel[i].sum(),(stab[i]&err[i]&~y[0]).sum(),(stab[i]&err[i]&y[0]).sum(),(hits[i]&~y[0]).sum(),(hits[i]&y[0]).sum(),100*hits[i].sum()/(stab[i]&err[i]).sum()])
   picks[k+str(pct)]=sel
 np.savez_compressed(o/f'choices_{domain}.npz',**picks,stable=stab,err=err,y=z['y'])
r=pd.DataFrame(raw,columns='data rule quota panel slots total_A total_B caught_A caught_B H'.split())
r.to_csv(o/'directions.csv',index=False)
summary=r.groupby(['data','quota','rule']).agg({'total_A':'sum','total_B':'sum','caught_A':'sum','caught_B':'sum','H':'mean'})
summary.to_csv(o/'summary.csv')
print(summary.round(2).to_string(),flush=True)
assert np.isclose(summary.loc[('R',20,'R'),'H'],52.20717963)
assert np.isclose(summary.loc[('A',20,'R'),'H'],97.73,atol=.006)
hold=np.load(root/'input/hold.npz')
left=hold['n'][None,:,None]-8
remaining=np.where(pred,hold['pos'][None,:,:],hold['n'][None,:,None]-hold['pos'][None,:,:])-8
assert (remaining[stab]>=0).all() and (remaining[stab]<=np.broadcast_to(left,stab.shape)[stab]).all()
prob=np.where(stab,remaining*(remaining-1)/(left*(left-1)),0.)
np.savez_compressed(o/'persistent.npz',prob=prob)
print('persistent population', (err*prob).sum(),(err&stab).sum(),flush=True)
W=np.vstack([np.ones(N),np.random.default_rng(73).multinomial(N,np.full(N,1/N),size=2000)]).astype('int16')
scores={}
for k,score in rules.items():
 for locked in [True,False]:
  if not locked and k=='S':continue
  value=np.zeros((len(W),4))
  for i in range(30):
   for j in range(6):
    stable=stab[i,:,j]
    ix=np.lexsort((tie[i,:,j],-score[i,:,j],~stable if locked else np.zeros(N)))
    v=W[:,ix]
    lim=W[:,stable].sum(1)[:,None]//5
    se=np.clip(lim-v.cumsum(1,dtype='int16')+v,0,v)
    e=err[i,ix,j].astype(float)
    col=np.column_stack([e*prob[i,ix,j],e*~z['y'][ix],e*z['y'][ix],e])
    value+=se @ col
  name=k if locked else 'open'+k
  scores[name]=value/30
  print(name,value[0],flush=True)
  if locked:assert np.isclose(value[0,0],(prob*err*picks[k+'20']).sum())
v=scores
for k,d,col,alpha in [('R-D',v['R']-v['D'],0,.025),('R-S',v['R']-v['S'],0,.025),('stable_A',v['R']-v['D'],1,.05),('open_A',v['openR']-v['openD'],1,.05),('interaction_A',v['R']-v['D']-v['openR']+v['openD'],1,.05)]:
 lo,hi=np.quantile(d[1:,col],[alpha/2,1-alpha/2])
 rows.append([k,d[0,col],lo,hi,1-alpha])
df=pd.DataFrame(rows,columns=['contrast','delta','lo','hi','level'])
df.to_csv(o/'F_uncertainty.csv',index=False)
pd.DataFrame({k:v[k][0] for k in v},index=['persistent','A','B','total']).T.to_csv(o/'F_expected.csv')
print(df.to_string(index=False),time.perf_counter()-tic)
