from tinjau import *
import cv2,pyarrow.parquet as pq,hashlib,time
from sklearn.ensemble import ExtraTreesClassifier,HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
cv2.setNumThreads(1)
def load(k):
 a=pq.read_table(p/'raw'/f'{k}.parquet')
 imgs=np.stack([cv2.imdecode(np.frombuffer(r['bytes'],np.uint8),cv2.IMREAD_COLOR) for r in a['image'].to_pylist()])
 y=a['label'].to_numpy()==0
 assert imgs.shape[1:]==(32,32,3)
 hashes=np.array([hashlib.sha256(x).digest() for x in imgs],dtype='S32')
 return imgs,y,hashes
def variants(x,i):
 if i==0:return x
 if i<5:
  q=[95,85,75,65][i-1]
  return np.stack([cv2.imdecode(cv2.imencode('.jpg',u,[cv2.IMWRITE_JPEG_QUALITY,q])[1],1) for u in x])
 if i<7:
  s=[28,24][i-5]
  return np.stack([cv2.resize(cv2.resize(u,(s,s),interpolation=cv2.INTER_AREA),(32,32),interpolation=cv2.INTER_LINEAR) for u in x])
 return np.stack([cv2.GaussianBlur(u,(5,5),.6) for u in x])
def feats(x):
 u=x.astype('float32')/255
 g=u.mean(3)
 def moments(v):
  return [v.mean((1,2)),v.std((1,2)),v.min((1,2)),v.max((1,2))]
 color=moments(u)+moments(u-u[:,:,:,[1,2,0]])+moments(np.ptp(u,axis=3))
 texture=[]
 for step in [1,2,4]:
  for ax in [1,2]:
   delta=np.abs(np.diff(g[:,::step,::step],axis=ax))
   texture+=moments(delta)+[(delta<.01).mean((1,2)),(delta>.10).mean((1,2))]
 texture+=moments(np.abs(np.diff(np.diff(g,axis=1),axis=2)))
 power=np.log1p(np.abs(np.fft.fft2(g,axes=(1,2))))[:,:16,:16]
 spec=power.reshape(-1,8,2,8,2).mean((2,4)).reshape(len(g),64)
 return np.column_stack(color+texture+[spec]).astype('float32')
def extract(x,i):
 return np.vstack([feats(variants(x[j:j+512],i)) for j in range(0,len(x),512)])
def partition(v):
 return np.split(v,[28,56],axis=1)
def train(x,y):
 out=[]
 for u in partition(extract(x,0)):
  for model in [ExtraTreesClassifier(n_estimators=40,random_state=73,n_jobs=1),HistGradientBoostingClassifier(max_iter=60,max_leaf_nodes=15,early_stopping=False,random_state=73)]:
   out.append(model.fit(u,y))
 return out
def predict(x,m):
 views=[]
 for i in range(8):
  feat=partition(extract(x,i))
  v=np.stack([a.predict_proba(feat[j//2])[:,1] for j,a in enumerate(m)],axis=1)
  v=v.clip(1e-4,1-1e-4)
  views.append(np.log(v/(1-v)))
  print('view',i,time.perf_counter()-start,flush=True)
 return np.stack(views,axis=1)
def run():
 x,y,h=load('train')
 ix=np.random.default_rng(73).permutation(len(x))
 _,first=np.unique(h[ix],return_index=True)
 ix=ix[np.sort(first)]
 a,b=ix[:40000],ix[-20000:]
 assert not np.intersect1d(h[a],h[b]).size
 print(len(ix),y[a].sum(),y[b].sum(),flush=True)
 models=train(x[a],y[a])
 print('trained',time.perf_counter()-start,flush=True)
 cal=predict(x[b],models)
 np.savez_compressed(p/'input/cal.npz',x=cal,y=y[b])
 del x
 u,z,w=load('test')
 _,ids=np.unique(w,return_index=True)
 ids=np.sort(ids[~np.isin(w[ids],h)])
 assert not np.intersect1d(w[ids],h).size
 print('test',len(w),len(ids),z[ids].sum(),flush=True)
 test=predict(u[ids],models)
 np.savez_compressed(p/'input/test.npz',x=test,y=z[ids])
 print('elapsed',time.perf_counter()-start,flush=True)
if __name__=='__main__':
 start=time.perf_counter();run()
