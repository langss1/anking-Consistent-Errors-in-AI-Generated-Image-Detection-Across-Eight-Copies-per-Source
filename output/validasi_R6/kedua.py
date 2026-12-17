from tinjau import *
def fokus(m,stable,tie,y,score,sign=None,quota=20):
 b=m>0; D=build(m)['D']
 extra={'R':np.where(b,1-score[:,None],score[:,None])}
 if sign is not None:extra['T']=np.where(b,1-sign[:,None],sign[:,None])
 sel=choose(m,stable,tie,y,quota,extra)
 share=b.mean(1)
 for name,c in [('A',score),('B',.75*score+.25*share),('C',6*share+score*.5)]:
  pin=b&sel['D']
  order=np.lexsort((tie,-np.broadcast_to(c[:,None],b.shape),b,~pin),axis=0)
  sel['P'+name]=order.argsort(axis=0)<(stable.sum(0)*quota//100)
  assert sel['P'+name][pin].all() and np.array_equal(sel['P'+name].sum(0),sel['D'].sum(0))
 return sel
def panels():
 results=[]
 for name in ['A','R']:
  z=dict(np.load(p.parent/'lanjutan/bukti'/f'{name}.npz'))
  old=dict(np.load(p.parent/'validasi_R5/hasil'/f'base_{name}.npz'))
  for i,m in enumerate(z['x'].mean(2)):
   def recover(k):return np.where(m[:,0]>0,1-old[k][i,:,0],old[k][i,:,0])
   take=fokus(m,old['stab'][i],old['tie'][i],z['y'],recover('R'),recover('S'))
   results+=[[name,i]+r for r in summary(take,m>0,z['y'])]
 d=pd.DataFrame(results,columns='domain panel rule slots real fake hits images'.split())
 d.to_csv(o/'panel2.csv',index=False)
 print(d.groupby(['domain','rule']).sum().drop(columns='panel'))
if __name__=='__main__':
 panels()
