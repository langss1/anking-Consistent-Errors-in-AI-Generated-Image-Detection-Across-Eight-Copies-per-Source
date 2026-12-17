from pathlib import Path
import numpy as np,pandas as pd,time
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
root=Path(__file__).resolve().parent
b=root.parent/'lanjutan'/'bukti'
out=root/'hasil';out.mkdir(exist_ok=True)
tic=time.perf_counter()
a=np.load(b/'A.npz');r=np.load(b/'R.npz')
d=pd.read_csv(b/'citra_uji_skor.csv.gz',float_precision='round_trip')
m=r['x'].mean(2)
def train(func):
 x=func(a['x'].mean(2)).reshape(-1,6)
 z=func(m).reshape(-1,6)
 model=make_pipeline(StandardScaler(),LogisticRegression(class_weight='balanced',C=1,max_iter=300))
 model.fit(x,np.tile(a['y'],30),logisticregression__sample_weight=np.full(len(x),1/30))
 q=model.predict_proba(z)[:,1].reshape(30,-1)[d.panel,d.s]
 return np.where(d.pred,1-q,q)
d['R']=train(np.arcsinh)
assert np.max(abs(d.R-d.gabung))<1e-8
d['R']=d.gabung
d['S']=train(lambda x:(x>0).astype(float))
d['M']=-np.arcsinh(m).mean(2)[d.panel,d.s]*d.arah
d['U']=-abs(d.R-.5)
names=['D','R','S','M','U','DR','DM']
N=len(r['y']);assert np.array_equal(np.unique(r['c']),np.arange(N))
rng=np.random.default_rng(73)
W=rng.multinomial(N,np.full(N,1/N),size=2000).astype(np.int16)
signs=rng.choice([-1,1],size=(9999,N))
con={k:np.zeros(N) for k in names}
rates={k:np.zeros((len(W),30)) for k in names}
errors=np.zeros((len(W),30))
chosen={k:np.zeros(len(d),bool) for k in names}
for i,dd in d.groupby('panel'):
 errors[:,i]=W[:,dd.group.values[dd.err]].sum(1)
 for j,f in dd.groupby('j'):
  for k in names:
   ix=np.lexsort((f.tie,*[-f[c].values for c in k[::-1]]))
   ids=f.index.values[ix[:len(f)//5]]
   chosen[k][ids]=True
   hits=d.loc[ids];hits=hits[hits.err]
   con[k]+=np.bincount(hits.group,minlength=N)/dd.err.sum()/30
   err=f.err.values[ix]
   if not err.any():continue
   v=W[:,f.group.values[ix]]
   ends=np.cumsum(v,axis=1,dtype=np.int16)
   rates[k][:,i]+=np.clip(ends[:,[-1]]//5-ends[:,err]+v[:,err],0,v[:,err]).sum(1)
assert (errors>0).all()
for k,prior in [('D','D'),('R','gabung')]:assert np.array_equal(chosen[k],d['pilih_'+prior])
rows=[]
for k in names:
 sel=chosen[k]
 hit=d.err&sel
 rows.append([k,100*con[k].sum(),sel.sum(),hit.sum(),sum(hit&~d.y),sum(hit&d.y),sum(hit&(d.D==0)),sum(~sel&d.err&~d.y)*100/(30*87*6)])
 d['sel_'+k]=sel
s=pd.DataFrame(rows,columns='rule H slots hits authentic synth consensus residual'.split())
print(s);s.to_csv(out/'F_summary.csv',index=False)
d[['panel','s','j','group','y','err','pred','D','R','S','M','U','tie']+['sel_'+k for k in names]].to_csv(out/'F_events.csv.gz',index=False)
rows=[]
for k,l in [('R','M'),('R','S'),('R','U'),('DR','D'),('R','DR'),('DR','DM'),('R','D')]:
 delta=100*(con[k]-con[l])
 lo,hi=np.quantile(100*((rates[k]-rates[l])/errors).mean(1),[.025,.975])
 pv=(1+sum(abs(signs@delta)>=abs(delta.sum())-1e-10))/10000
 rows.append([k,l,delta.sum(),lo,hi,pv,sum(d.err&chosen[k]&~chosen[l]),sum(d.err&~chosen[k]&chosen[l])])
v=pd.DataFrame(rows,columns='rule ref delta lo hi p gained lost'.split())
idx=v.p.iloc[:6].sort_values().index
v.loc[idx,'holm']=np.minimum(1,np.maximum.accumulate(v.p[idx].values*np.arange(6,0,-1)))
print(v);v.to_csv(out/'F_stats.csv',index=False)
print('seconds',time.perf_counter()-tic)
