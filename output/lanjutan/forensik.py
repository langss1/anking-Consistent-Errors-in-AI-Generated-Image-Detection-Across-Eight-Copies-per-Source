from pathlib import Path
import time,sys,numpy as np,pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
o=Path(__file__).parent
out=o/'bukti'
D=['DMID','CoDE','D3','B-Free','DRCT','CO-SPY']
def panel(ext):
 file=out/('R.npz' if ext else 'A.npz')
 if file.exists(): return dict(np.load(file))
 name='ReWIND_calibrated_AT.csv' if ext else 'AncesTree_test_calibrated.csv'
 d=pd.read_csv(o.parents[1]/'experiments_20261216'/'data'/name)
 if not ext:d=d[d.level==4].copy()
 d['group']=pd.factorize(d.src.map(lambda v:Path(v).stem))[0]
 g=d.groupby('src',sort=True)
 assert g.label.nunique().max()==1 and g.size().min()>=8
 ix=np.array([np.concatenate([r.choice(a,8,replace=False) for a in g.indices.values()]) for r in map(np.random.default_rng,range(1201,1231))])
 sel=d[D].values[ix].reshape(30,len(g),8,6)
 a=g.first()
 z=dict(x=sel,u=d.IQA_TReS.to_numpy()[ix].reshape(30,len(g),8),rows=d.index.values[ix].reshape(30,len(g),8),y=a.label.eq('FAKE').values,c=a.group.values)
 assert np.isfinite(sel).all()
 np.savez_compressed(file,**z)
 return z
def setup(a):
 x=a['x']
 m=x.mean(2);sd=x.std(2,ddof=1);p=m>0
 stable=(x>0).all(2)|(x<=0).all(2)
 y=a['y']
 r,i,j=np.where(stable)
 v=p[r,i,j]
 conf=(p[r,i]!=v[:,None])
 b=pd.DataFrame(dict(panel=r,s=i,j=j,group=a['c'][i],y=y[i],err=v!=y[i],pred=v,D=conf.sum(1),margin=abs(m[r,i,j]),sd=sd[r,i,j],quality=a['u'].mean(-1)[r,i],tie=np.random.default_rng(73).random(len(i))))
 b['acak']=b.tie;b['mayor']=(b.D>=3)*1;b['jarak']=-b.margin
 for k in range(1,6):b['satu'+str(k)]=conf[np.arange(len(i)),(j+k)%6]*1
 b['arah']=v*2-1
 for k in range(6):b['t'+str(k)]=(j==k)*1
 a['m']=m;a['z']=np.arcsinh(m);a['b']=b
 return a
def lr(x,y,u,balanced=True):
 model=make_pipeline(StandardScaler(),LogisticRegression(class_weight='balanced' if balanced else None,C=1,max_iter=300))
 model.fit(x,y,logisticregression__sample_weight=np.full(len(y),1/30))
 return model.predict_proba(u)[:,1]
def fit(a,b,t,h,names,tag=''):
 train=a['b'];test=b['b']
 it=train.s.isin(t);ih=test.s.isin(h)
 train=train.loc[it];test=test.loc[ih]
 base=['margin','sd','quality','pred']+['t'+str(j) for j in range(6)]
 for name,fields in [('dasar',base),('lama',base+['D'])]:
  if name in names:b['b'].loc[ih,name+tag]=lr(train[fields],train.err,test[fields],False)
 for k in ([-1] if 'gabung' in names else [])+(list(range(6)) if 'silang' in names else []):
  fields=np.arange(6)!=k
  x=a['z'][:,t][:,:,fields].reshape(-1,fields.sum())
  u=b['z'][:,h][:,:,fields].reshape(-1,fields.sum())
  pred=lr(x,np.tile(a['y'][t],30),u).reshape(30,len(h))
  sub=test if k==-1 else test[test.j==k]
  q=pred[sub.panel.to_numpy(),np.searchsorted(h,sub.s.to_numpy())]
  b['b'].loc[sub.index,('gabung' if k==-1 else 'silang')+tag]=np.where(sub.pred,1-q,q)
def make(a,b,stage):
 names=['dasar','lama','gabung','silang']
 if stage=='dev':
  for t,h in GroupKFold(5).split(a['y'],groups=a['c']):fit(a,b,t,h,names)
 else:
  fit(a,b,np.arange(len(a['y'])),np.arange(len(b['y'])),names)
  for t,h in GroupKFold(5).split(b['y'],groups=b['c']):fit(b,b,t,h,['gabung','silang'],'_adapt')
  names+=['gabung_adapt','silang_adapt']
 return ['acak','jarak','mayor','D']+['satu'+str(i) for i in range(1,6)]+names
def score(b,names,stage):
 d=b['b']
 assert d[names].notna().all().all()
 groups=list(d.groupby(['panel','j']).indices.values())
 rows=[]
 for name in names:
  selected=np.zeros(len(d),bool)
  v=d[name].values;r=d.tie.values
  for ix in groups:
   order=ix[np.lexsort((r[ix],-v[ix]))]
   selected[order[:len(ix)//5]]=True
  d['pilih_'+name]=selected
  flags=pd.DataFrame(dict(panel=d.panel,caught=selected&d.err,errors=d.err,selected=selected,fp=(~selected)&d.err&(~d.y),fn=(~selected)&d.err&d.y,real=selected&(~d.y),tp_real=selected&d.err&(~d.y)))
  r=flags.groupby('panel').sum().reset_index()
  r['recall']=100*r.caught/r.errors;r['fp100']=100*r.fp/(6*(~b['y']).sum());r['policy']=name
  rows.append(r)
 allrows=pd.concat(rows,ignore_index=True)
 allrows.to_csv(out/f'citra_{stage}_panel.csv',index=False)
 d.to_csv(out/f'citra_{stage}_skor.csv.gz',index=False)
 res=allrows.groupby('policy').mean(numeric_only=True)
 res['delta']=res.recall-res.loc['D','recall']
 res['wins']=(allrows.pivot(index='panel',columns='policy',values='recall').sub(allrows[allrows.policy=='D'].set_index('panel').recall,axis=0)>0).sum()
 res.to_csv(out/f'citra_{stage}.csv')
 print(res[['selected','errors','caught','recall','fp100','fn','delta','wins']].round(3).to_string())
def main(stage):
 t=time.perf_counter()
 a=setup(panel(False));b=a if stage=='dev' else setup(panel(True))
 names=make(a,b,stage)
 score(b,names,stage)
 print('sec',time.perf_counter()-t,time.process_time())
if __name__=='__main__':main(sys.argv[1])
