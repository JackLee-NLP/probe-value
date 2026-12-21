from dataclasses import dataclass,field
from enum import StrEnum
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from .core import stable_hash
@dataclass(frozen=True)
class Belief:
 names:tuple;mean:np.ndarray;covariance:np.ndarray;design_X:np.ndarray=field(repr=False,compare=False);design_y:np.ndarray=field(repr=False,compare=False)
 @property
 def hash(self):return stable_hash({'names':self.names,'mean':self.mean.tobytes().hex(),'cov':self.covariance.tobytes().hex(),'n':len(self.design_y)})
 def predict_proba(self,X):return expit(np.asarray(X)@self.mean)
class LaplaceLogistic:
 def __init__(self,prior_sd=2,condition_max=1e8):self.prior_sd=prior_sd;self.condition_max=condition_max
 def fit(self,X,y,names):
  X=np.asarray(X,float);y=np.asarray(y,float);pr=1/self.prior_sd**2
  f=lambda w:float(np.logaddexp(0,X@w).sum()-y@(X@w)+.5*pr*w@w);g=lambda w:X.T@(expit(X@w)-y)+pr*w
  z=minimize(f,np.zeros(X.shape[1]),jac=g,method='BFGS')
  if not z.success:raise RuntimeError(z.message)
  p=expit(X@z.x);H=X.T@(X*(p*(1-p))[:,None])+pr*np.eye(X.shape[1])
  if np.linalg.cond(H)>self.condition_max:raise RuntimeError('ill conditioned')
  return Belief(tuple(names),z.x,np.linalg.inv(H),X.copy(),y.copy())
 def predictive_log_loss(self,b,X,y):
  p=np.clip(b.predict_proba(X),1e-6,1-1e-6);y=np.asarray(y);return -float(np.mean(y*np.log(p)+(1-y)*np.log(1-p)))
class NUTSValidator:
 def __init__(self,chains=4,warmup=1000,draws_per_chain=2000,target_accept=.9,max_treedepth=12,seed=0,prior_sd=2):self.__dict__.update(locals());self.__dict__.pop('self')
 @classmethod
 def from_protocol(cls,p):
  m=p.raw['mcmc'];return cls(**{k:m[k] for k in ('chains','warmup','draws_per_chain','target_accept','max_treedepth')},seed=p.raw['seeds']['mcmc'],prior_sd=p.raw['belief_model']['prior_sd'])
 def fit(self,X,y,names):
  try:
   import jax.numpy as jnp;from jax import random;import numpyro,numpyro.distributions as dist;from numpyro.infer import MCMC,NUTS
  except ImportError as e:raise NotImplementedError('install .[nuts]') from e
  Xn=np.asarray(X);yn=np.asarray(y);Xj=jnp.asarray(Xn);yj=jnp.asarray(yn);d=Xj.shape[1];sd=self.prior_sd
  def model():
   w=numpyro.sample('w',dist.Normal(0,sd).expand([d]).to_event(1));numpyro.sample('y',dist.Bernoulli(logits=Xj@w),obs=yj)
  m=MCMC(NUTS(model,target_accept_prob=self.target_accept,max_tree_depth=self.max_treedepth),num_warmup=self.warmup,num_samples=self.draws_per_chain,num_chains=self.chains,progress_bar=False);m.run(random.PRNGKey(self.seed));s=np.asarray(m.get_samples()['w'])
  return Belief(tuple(names),s.mean(0),np.atleast_2d(np.cov(s,rowvar=False)),Xn,yn)
class FallbackCascade:
 class Level(StrEnum):PRIMARY='primary';F1='F1_no_interactions';F2='F2_pooled';F3='F3_greedy'
 def __init__(self,prior_sd=2,condition_max=1e8):self.args=(prior_sd,condition_max);self.current_level=self.Level.PRIMARY;self.trigger_log=[]
 def fit(self,X,y,names):
  plans=[(self.Level.PRIMARY,range(len(names))),(self.Level.F1,[i for i,n in enumerate(names) if ':' not in n]),(self.Level.F2,[i for i,n in enumerate(names) if ':' not in n and n!='_difficulty'])]
  for level,keep in plans:
   keep=list(keep)
   try:b=LaplaceLogistic(*self.args).fit(np.asarray(X)[:,keep],y,tuple(names[i] for i in keep));self.current_level=level;return b,level
   except Exception as e:self.trigger_log.append({'level':level.value,'reason':str(e)})
  self.current_level=self.Level.F3;return None,self.Level.F3
