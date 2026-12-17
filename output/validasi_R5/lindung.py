from pathlib import Path
import numpy as np,pandas as pd,time
o=Path(__file__).resolve().parent/'hasil'
tic=time.perf_counter()
results=[];logs=[]
for k in ['A','R']:
 b=np.load(o/f'base_{k}.npz')
 D,R,S,pred,stab,y,tie=[b[j] for j in ['D','R','S','pred','stab','y','tie']]
 err=pred!=y;N=len(y[0])
 random=np.random.default_rng(502).random(D.shape)
 for mode in ['stable','open']:
  for pct in [10,20,30]:
   W=np.ones((1,N),dtype=np.int16)
   if k=='R' and pct==20 and mode=='open':
    W=np.vstack((W,np.random.default_rng(73).multinomial(N,np.full(N,1/N),size=2000).astype('int16')))
   sums={tag:np.zeros((len(W),2)) for tag in ['D','R','S','PR','PS','PX']}
   selected={tag:np.zeros(D.shape,bool) for tag in sums}
   for i in range(30):
    for j in range(6):
     valid=stab[i,:,j]
     limit=(W[:,valid].sum(1)*pct//100).astype('int16')[:,None]
     e=err[i,:,j];pos=pred[i,:,j]
     def take(score,weights,quota):
      ix=np.lexsort((tie[i,:,j],-score,~valid if mode=='stable' else np.zeros(N)))
      v=weights[:,ix]
      r=np.clip(quota-v.cumsum(axis=1,dtype='int16')+v,0,v)
      return r[:,np.argsort(ix)]
     d=take(D[i,:,j],W,limit)
     pin=d*pos
     rest=limit-pin.sum(1,dtype='int16')[:,None]
     def protect(s):return pin+take(s,W-pin,rest)
     for tag,sel in [('D',d),('R',take(R[i,:,j],W,limit)),('S',take(S[i,:,j],W,limit)),('PR',protect(R[i,:,j])),('PS',protect(S[i,:,j])),('PX',protect(random[i,:,j]))]:
      assert (sel.sum(1)==limit[:,0]).all() and (sel<=W).all()
      if tag.startswith('P'):assert (sel>=pin).all()
      h=sel[:,pos&e].sum(1);g=sel[:,~pos&e].sum(1)
      sums[tag][:,0]+=h;sums[tag][:,1]+=g
      selected[tag][i,:,j]=sel[0]>0
      logs.append([k,mode,pct,i,j,tag,limit[0,0],pin[0].sum(),h[0],g[0]])
   if mode=='open' and pct==20 and k=='R':
    assert sums['D'][0].tolist()==[952,868] and sums['R'][0].tolist()==[712,1354]
    np.savez_compressed(o/'protected.npz',**selected)
    for ref in ['D','R','PS','PX']:
     delta=(sums['PR']-sums[ref])/30
     for tag,v in zip(['authentic','synthetic','total'],[delta[:,0],delta[:,1],delta.sum(1)]):
      lo,hi=np.quantile(v[1:],[.025,.975])
      results.append([ref,tag,v[0],lo,hi])
 print(k,time.perf_counter()-tic,flush=True)
f=pd.DataFrame(logs,columns='data mode pct panel detector method slots pins authentic synthetic'.split())
f.to_csv(o/'protected_queue.csv.gz',index=False)
g=f.groupby(['data','mode','pct','method'])[['slots','pins','authentic','synthetic']].sum()
g['total']=g.authentic+g.synthetic
g.to_csv(o/'protected_total.csv')
print(g.loc['R','open'].to_string())
t=pd.DataFrame(results,columns='reference outcome delta lo hi'.split())
t.to_csv(o/'protected_effect.csv',index=False)
print(t.to_string(index=False))
