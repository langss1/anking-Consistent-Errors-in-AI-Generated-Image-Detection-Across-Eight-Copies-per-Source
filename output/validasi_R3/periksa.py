from pathlib import Path
import numpy as np,pandas as pd
o=Path(__file__).resolve().parent/'hasil'
df=pd.read_csv(o/'F_events.csv.gz')
summary=pd.read_csv(o/'F_summary.csv').set_index('rule')
assert (len(df),df.err.sum(),df[df.err].s.nunique())==(13335,3053,107)
for k,r in summary.iterrows():
 v=df['sel_'+k]
 hits=df.err&v
 assert hits.sum()==r.hits and v.sum()==2598
 assert np.isclose(r.H,100*(hits.groupby(df.panel).sum()/df.err.groupby(df.panel).sum()).mean())
 assert r.authentic==sum(hits&~df.y)
 assert r.consensus==sum(hits&(df.D==0))==0
for _,r in pd.read_csv(o/'F_stats.csv').iterrows():
 assert np.isclose(r.delta,summary.loc[r.rule,'H']-summary.loc[r.ref,'H'])
 assert r.gained-r.lost==summary.loc[r.rule,'hits']-summary.loc[r.ref,'hits']
expected=np.zeros(30);slots=split=0
for (panel,j),g in df.groupby(['panel','j']):
 v=g.sel_D;cut=g.D[v].min()
 above=g.D>cut;eq=g.D==cut;rest=v.sum()-above.sum()
 if rest<eq.sum():slots+=rest;split+=1
 expected[panel]+=g.err[above].sum()+rest*g.err[eq].mean()
assert (slots,split)==(846,147)
print('Seri',slots,split,100*(expected/df.err.groupby(df.panel).sum()).mean())
z=np.load(o/'F_scope.npz')
for r in pd.read_csv(o/'F_scope.csv').itertuples():
 hit=z[r.rule]&z['err']
 assert hit.sum()==r.hits and sum((hit&z['stable']).ravel())==r.stable
 assert z[r.rule].sum()==2598 and np.isclose(r.pooled,100*hit.sum()/z['err'].sum())
print('Forensik sesuai.')
