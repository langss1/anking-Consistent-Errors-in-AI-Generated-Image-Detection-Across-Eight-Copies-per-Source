from pathlib import Path
import numpy as np,pandas as pd,time,sys,psutil
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
o=Path(__file__).parent
sys.path.insert(0,str(o.parent))
from ukur import hasil
start=time.perf_counter()
stage=sys.argv[1]
det=['DMID','CoDE','D3','B-Free','DRCT','CO-SPY']
def panel(s):
 path=o/(s+'_panel.csv')
 if not path.exists():
  d=pd.read_csv(o.parent.parent/'experiments_20261216'/'data'/('AncesTree_test_calibrated.csv' if s=='dev' else 'ReWIND_calibrated_AT.csv'))
  if s=='dev': d=d[d.level==4].copy()
  assert d.groupby('src').label.nunique().max()==1
  d['group']=pd.factorize(d.src.map(lambda x:Path(x).stem))[0]
  d['source']=pd.factorize(d.src)[0]
  d['kind']=pd.factorize(d.type)[0] if s=='dev' else -1
  d['row']=d.index
  d.groupby('source').sample(n=8,random_state=41)[['row','source','group','kind','label','IQA_TReS',*det]].to_csv(path,index=False)
 d=pd.read_csv(path)
 assert not d.isna().any().any() and d.groupby('source').size().eq(8).all()
 g=d.groupby('source')
 m=g[det].mean().values
 v=g[det].std().values
 a=g.first()
 y=a.label.eq('FAKE').to_numpy()
 p=m>0
 same=d[det].gt(0).groupby(d.source).nunique().values==1
 u=[]
 for j in range(6):
  other=np.delete(p,j,axis=1)!=p[:,j,None]
  b=pd.DataFrame(dict(source=a.index,group=a.group,kind=a.kind,y=y,j=j,pred=p[:,j],err=p[:,j]!=y,stable=same[:,j],margin=abs(m[:,j]),sd=v[:,j],quality=g.IQA_TReS.mean(),D=other.mean(1),one=other[:,0],major=other.sum(1)>=3))
  for k in range(6):
   b['X'+str(k)]=int(k==j)
   b['ex'+str(k)]=(other.sum(1)-((p[:,k]!=p[:,j])*1))/(5-(k!=j))
  u.append(b)
 return pd.concat(u,ignore_index=True)
a=panel('dev')
b=a.copy() if stage=='dev' else panel(stage)
print(pd.crosstab([b.stable,b.y],b.err))
a=a[a.stable].reset_index(drop=True)
b=b[b.stable].reset_index(drop=True)
base=['margin','sd','quality','pred']+['X'+str(k) for k in range(6)]
sets={'dasar':base,'suara':base+['D'],'satu':base+['one'],'tanpaQ':[k for k in base if k!='quality']+['D'],'tanpaS':[k for k in base if k!='sd']+['D']}
for k in range(6): sets['minus'+str(k)]=base+['ex'+str(k)]
splits=list(GroupKFold(5).split(a,groups=a.group)) if stage=='dev' else [(a.index,b.index)]
for t,h in splits:
 for name,x in sets.items():
  model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=500))
  model.fit(a.loc[t,x],a.loc[t,'err'])
  b.loc[h,name]=model.predict_proba(b.loc[h,x])[:,1]
b['acak']=np.random.default_rng(41).random(len(b))
b['jarak']=-b.margin
b['mayor']=b.major.astype(int)
b['mutu']=-b.quality
def score(name,save=False):
 order=np.lexsort((b.acak,-b[name].to_numpy(),b.j))
 mask=np.zeros(len(b),bool)
 groups=pd.factorize(b.group)[0]
 rng=np.random.default_rng(73)
 m=groups.max()+1
 weights=rng.multinomial(m,np.ones(m)/m,2000)
 total=np.zeros(2000); caught=total.copy()
 for j in range(6):
  idx=order[b.j.values[order]==j]
  mask[idx[:len(idx)//5]]=True
  if save:
   w=weights[:,groups[idx]]
   k=w.sum(1)[:,None]//5
   e=b.err.values[idx].astype(int)
   caught+=(np.clip(k-w.cumsum(1)+w,0,w)*e).sum(1)
   total+=(w*e).sum(1)
 b['pick_'+name]=mask
 return caught/total if save else None
rows=[]
boot={}
for name in list(sets)+['acak','jarak','mayor','mutu']:
 boot[name]=score(name,name in ['dasar','suara'])
 flag=b['pick_'+name]
 rows.append(dict(policy=name,N=len(b),selected=sum(flag),errors=sum(b.err),caught=sum(flag&b.err),recall=(flag&b.err).sum()/b.err.sum(),real=sum(flag&~b.y),fp=sum(~flag&b.err&~b.y),fn=sum(~flag&b.err&b.y)))
d=pd.DataFrame(rows)
print(d.to_string(index=False))
d.to_csv(o/(stage+'_metrik.csv'),index=False)
b.to_csv(o/(stage+'_skor.csv'),index=False)
v=(b.err*(b.pick_suara.astype(int)-b.pick_dasar.astype(int))).groupby(b.group).sum()
print('delta',hasil(v*len(v)/b.err.sum(),boot['suara']-boot['dasar']))
print(b.groupby('j')[['err','pick_suara']].agg(['sum','size']))
print(time.perf_counter()-start,time.process_time(),psutil.Process().memory_info().peak_wset)
