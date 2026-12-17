from pathlib import Path
import numpy as np,pandas as pd,sys
o=Path(__file__).parent
sys.path.insert(0,str(o.parent))
from ukur import hasil
for stage in ['dev','uji']:
 b=pd.read_csv(o/(stage+'_skor.csv'))
 v=(b.err*(b.pick_suara.astype(int)-b.pick_mayor.astype(int))).groupby(b.group).sum()
 print(stage,'kondisional',hasil(v*len(v)/b.err.sum()))
 print('seri')
 for j,d in b.groupby('j'):
  majority=d.D>=.6
  print(j,len(d)//5,majority.sum(),(majority&d.err).sum())
 print('peringkat menurut angka mentah tetap, beda temuan',v.sum())
