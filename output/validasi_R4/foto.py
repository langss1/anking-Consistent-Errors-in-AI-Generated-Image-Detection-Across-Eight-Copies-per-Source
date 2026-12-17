from pathlib import Path
import pandas as pd,numpy as np
root=Path(__file__).resolve().parent
out=root/'hasil';out.mkdir(exist_ok=True)
d=pd.read_csv(root.parent/'validasi_R3/hasil/F_events.csv.gz',float_precision='round_trip')
assert d.s.nunique()<=162 and d.groupby('s').group.nunique().max()==1
N=162;K=N//5
rng=np.random.default_rng(404)
tie=rng.random((30,N))
W=np.random.default_rng(73).multinomial(N,np.full(N,1/N),size=2000).astype('int16')
W=np.vstack([np.ones(N,dtype='int16'),W])
def aggregate(x,how='sum'):
 a=d.assign(val=x).groupby(['panel','s']).val.agg(how)
 return a.reindex(pd.MultiIndex.from_product([range(30),range(N)]),fill_value=0).values.reshape(30,N)
A=aggregate(d.err&~d.y);B=aggregate(d.err&d.y)
assert (A+B).sum()==3053
avail=aggregate(np.ones(len(d)))>0
assert (W @ avail.T).min()>=K
yields={};rows=[];log={}
for k in ['D','S','R','D3','S3','R3','maxR']:
 base='R' if k=='maxR' else k[0]
 x=d[base].values/(5 if base=='D' else 1)
 if k.endswith('3'):x=x*np.where(d.pred,3,1)
 sc=aggregate(x,'max' if k=='maxR' else 'sum')
 sc[~avail]=-1
 ix=np.lexsort((tie,-sc),axis=1)
 log[k]=ix[:,:K]
 metrics=np.zeros((len(W),5))
 for i,order in enumerate(ix):
  counts=W[:,order]
  r=np.clip(K-counts.cumsum(1,dtype='int16')+counts,0,counts)
  assert (r.sum(1)==K).all()
  a=A[i,order];b=B[i,order]
  metrics+=r @ np.column_stack([a+b,a,b,3*a+b,(a+b)>0])
  rows.append([i,k,*np.array([a+b,a,b,3*a+b,(a+b)>0])[:,:K].sum(1)])
 yields[k]=metrics/30
np.savez_compressed(out/'F_picks.npz',**log,A=A,B=B)
cols=['hits','authentic','synthetic','weighted','sources']
df=pd.DataFrame(rows,columns=['panel','policy',*cols])
df.to_csv(out/'F_panels.csv',index=False)
print(df.groupby('policy')[cols].mean().round(3))
stats=[]
for l,r in [('R','S'),('R','D'),('R','maxR'),('R3','R'),('S3','S'),('D3','D'),('R3','S3')]:
 for j,k in enumerate(cols):
  v=(yields[l]-yields[r])[:,j]
  lo,hi=np.quantile(v[1:],[.025,.975])
  stats.append([l,r,k,v[0],lo,hi])
t=pd.DataFrame(stats,columns=['method','control','metric','delta','lo','hi'])
t.to_csv(out/'F_effect.csv',index=False);print(t.iloc[:20].round(4).to_string(index=False))

