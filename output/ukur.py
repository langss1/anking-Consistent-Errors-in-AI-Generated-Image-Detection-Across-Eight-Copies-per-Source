import numpy as np
def hasil(x,boot=None):
 x=np.asarray(x,float)
 rng=np.random.default_rng(73)
 if boot is None: boot=x[rng.integers(0,len(x),(2000,len(x)))].mean(axis=1)
 lo,hi=np.quantile(boot,[.025,.975])
 sign=rng.choice([-1,1],size=(9999,len(x)))
 p=(1+(np.abs(sign@x)>=abs(x.sum())-1e-9).sum())/10000
 return np.round([x.mean(),lo,hi,p],6).tolist()
