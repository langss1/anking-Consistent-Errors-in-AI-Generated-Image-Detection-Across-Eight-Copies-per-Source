from kedua import *
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import time
def infer(m,cal,y,sign):
 def transform(x):return (x>0).astype(float) if sign else np.arcsinh(x)
 model=make_pipeline(StandardScaler(),LogisticRegression(class_weight='balanced',C=1,max_iter=300))
 model.fit(transform(cal),y)
 return model.predict_proba(transform(m))[:,1]
def paired(m,stab,tie,y,q,sel):
 # Paired source multiplicities, reselect D and retain its positive verdicts in each draw.
 n=len(m);b=m>0;d=build(m)['D'];err=b!=y[:,None];rng=np.random.default_rng(73)
 samples=[]
 for k in range(0,2001,32):
  w=rng.multinomial(n,np.full(n,1/n),min(32,2001-k)).astype('int16')
  if k==0:w[0]=1
  vals=np.zeros((len(w),3),dtype='int32')
  for j in range(6):
   pos=b[:,j];er=err[:,j]
   cap=(w[:,stab[:,j]].sum(1)//5)[:,None].astype('int16')
   def pick(score,weights,limit):
    ix=np.lexsort((tie[:,j],-score))
    tmp=weights[:,ix]
    use=np.clip(limit-tmp.cumsum(1,dtype='int16')+tmp,0,tmp)
    return use[:,ix.argsort()]
   ref=pick(d[:,j],w,cap)
   pin=ref*pos
   free=cap-pin.sum(1,dtype='int16')[:,None]
   pa=pin+pick(q+2*(~pos),w-pin,free)
   pr=pin+pick(np.where(pos,1-q,q),w-pin,free)
   for h,s in enumerate((ref,pa,pr)):
    assert (s.sum(1)==cap[:,0]).all() and (s>=pin).all()
    vals[:,h]+=(s*er).sum(1,dtype='int32')
  samples.append(vals)
 z=np.vstack(samples)
 assert z[0].tolist()==[int((sel[k]&err).sum()) for k in ['D','PA','PR']]
 np.save(o/'F_boot.npy',z)
 for j in [0,2]:
  v=(z[:,1]-z[:,j])*100/n
  print('PA minus',j,v[0],np.quantile(v[1:],[.025,.975]),flush=True)
def run():
 start=time.perf_counter()
 a=np.load(p/'input/cal.npz');u=np.load(p/'input/test.npz')
 x=u['x'];y=u['y'];rows=[]
 for mode in ['all','original']:
  v=x if mode=='all' else x[:,:1]
  m=v.mean(1);b=m>0;stable=(v>0).all(1)|(v<=0).all(1)
  tie=np.random.default_rng(73).random(m.shape)
  c=a['x'].mean(1) if mode=='all' else a['x'][:,0,:]
  q,s=[infer(m,c,a['y'],k) for k in [False,True]]
  for quota in [10,20,30]:
   take=fokus(m,stable,tie,y,q,s,quota)
   rows+=[[mode,quota]+z for z in summary(take,b,y)]
   if mode=='all' and quota==20:
    np.savez_compressed(o/'F_choices.npz',b=b,q=q,sign=s,stable=stable,tie=tie,y=y,**take)
    print('denom',len(y),y.sum(),(b!=y[:,None]).sum(),(b&~y[:,None]).sum(),stable.sum(),(b&take['D']).sum(),flush=True)
    print(summary(take,b,y),flush=True)
    print('accuracy',np.mean(b==y[:,None],axis=0),flush=True)
    paired(m,stable,tie,y,q,take)
 df=pd.DataFrame(rows,columns='mode quota rule slots real fake hits images'.split())
 df.to_csv(o/'F_test.csv',index=False)
 print('elapsed',time.perf_counter()-start,flush=True)
if __name__=='__main__':run()
