from dataclasses import dataclass
import numpy as np
@dataclass
class H1Result:task:str;g_a:float;g_b:float;l_transfer:float;scores:dict;ci_low:float;ci_high:float
class H1Measurer:
 def __init__(self,a,b,n_bootstrap=1000,seed=0):self.a=a;self.b=b;self.n=n_bootstrap;self.seed=seed
 def measure(self,task,p0,pa,ids):
  ap0=self.a(p0,ids);apa=self.a(pa,ids);bp0=self.b(p0,ids);bpa=self.b(pa,ids);m=lambda x:float(np.mean([s.correctness for s in x]));s={'P0_MA':m(ap0),'PA_MA':m(apa),'P0_MB':m(bp0),'PA_MB':m(bpa)};ga=s['PA_MA']-s['P0_MA'];gb=s['PA_MB']-s['P0_MB'];r=np.random.default_rng(self.seed);d=[]
  for _ in range(self.n):
   ix=r.integers(0,len(ids),len(ids));d.append(np.mean([apa[i].correctness-ap0[i].correctness-bpa[i].correctness+bp0[i].correctness for i in ix]))
  lo,hi=np.percentile(d,[2.5,97.5]);return H1Result(task,ga,gb,ga-gb,s,float(lo),float(hi))
