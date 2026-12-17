import numpy as np,pandas as pd,sys,time
from pathlib import Path
o=Path(__file__).parent/'bukti'
def infer(st):
 tic=time.perf_counter()
 df=pd.read_csv(o/f'citra_{st}_skor.csv.gz',float_precision='round_trip')
 block=np.load(o/('A.npz' if st=='dev' else 'R.npz'))
 N=len(np.unique(block['c']))
 rng=np.random.default_rng(73)
 W=rng.multinomial(N,np.full(N,1/N),size=2000).astype(np.int16)
 signs=rng.choice([-1,1],size=(9999,N))
 names=['D','gabung','lama','mayor','silang']
 contribution={k:np.zeros(N) for k in names}
 rates={k:np.zeros((len(W),30)) for k in names}
 errors=np.zeros((len(W),30))
 for r,d in df.groupby('panel'):
  x=d.group.to_numpy()
  e=d.err.to_numpy()
  errors[:,r]=W[:,x[e]].sum(1)
  for k in names:
   contribution[k]+=np.bincount(x[e&d['pilih_'+k]],minlength=N)/e.sum()/30
  for j,f in d.groupby('j'):
   for k in names:
    ix=np.lexsort((f.tie,-f[k].to_numpy()))
    err=f.err.values[ix]
    if not err.any():continue
    v=W[:,f.group.values[ix]]
    ends=np.cumsum(v,axis=1,dtype=np.int16)
    remaining=ends[:,[-1]]//5-ends[:,err]+v[:,err]
    rates[k][:,r]+=np.clip(remaining,0,v[:,err]).sum(1)
 assert (errors>0).all()
 rows=[]
 for k in ['D','lama','mayor','silang']:
  delta=(contribution['gabung']-contribution[k])*100
  reps=((rates['gabung']-rates[k])/errors).mean(1)*100
  l,h=np.quantile(reps,[.025,.975])
  pv=(1+np.sum(abs(signs@delta)>=abs(delta.sum())-1e-10))/10000
  rows.append(dict(k=k,groups=N,delta=delta.sum(),lo=l,hi=h,p=pv))
 d=pd.DataFrame(rows)
 print(st,d.round(5).to_string(index=False),'s',time.perf_counter()-tic,flush=True)
 d.to_csv(o/f'citra_{st}_stat.csv',index=False)
 for k in names:
  a=df[df['pilih_'+k]]
  print(k,'asli',sum(~a.y&a.err)/30,'palsu',sum(a.y&a.err)/30,'sumber',len(a[a.err].drop_duplicates(['panel','s']))/30)
 print(df[df.err].groupby('j')[[f'pilih_{k}' for k in names]].sum()/30)
if __name__=='__main__':
 for s in sys.argv[1:]:infer(s)
