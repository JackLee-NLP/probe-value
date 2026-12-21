from collections import defaultdict
import numpy as np
def disrupt_outcomes(rows,seed,keys=('task','model_pair','probe_type','batch_size','iteration_bucket')):
 out=[dict(r) for r in rows];g=defaultdict(list);rng=np.random.default_rng(seed)
 for i,r in enumerate(out):
  try:k=tuple(r[x] for x in keys)
  except KeyError as e:raise KeyError(f'row missing stratum key: {e}')
  g[k].append(i)
 for ids in g.values():
  for i,v in zip(ids,rng.permutation([out[i]['outcome'] for i in ids])):out[i]['outcome']=v
 return out
class LockedBatch:
 def __init__(self):self.frozen=self.opened=False
 def freeze(self):self.frozen=True
 def open_once(self):
  if not self.frozen:raise RuntimeError('not frozen')
  if self.opened:raise RuntimeError('already opened')
  self.opened=True
