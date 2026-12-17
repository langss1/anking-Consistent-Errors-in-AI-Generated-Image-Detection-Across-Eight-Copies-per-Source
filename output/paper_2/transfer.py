"""Diagnostik sekunder. Hanya K0 dan foto asli sebagai target. Model dan kuota tetap."""
from pathlib import Path
import sys
assert sys.argv[1]=='dev'
s=(Path(__file__).parent/'citra.py').read_text(encoding='utf8')
s=s.replace("for t,h in splits:","for t,h in splits:\n t=t[a.kind.values[t]!=0]").replace("b['acak']=","b=b[b.kind.isin([0,10])].reset_index(drop=True)\nb['acak']=")
s=s.replace("stage+'_metrik","'k0_metrik").replace("stage+'_skor","'k0_skor")
exec(s)
