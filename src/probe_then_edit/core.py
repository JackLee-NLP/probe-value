from dataclasses import dataclass,field,asdict
from enum import StrEnum
from hashlib import sha256
from collections import defaultdict
from pathlib import Path
import json,yaml,numpy as np
def stable_hash(x):return sha256(json.dumps(x,sort_keys=True,default=str,separators=(',',':')).encode()).hexdigest()
class Role(StrEnum):EDIT='edit';PROBE='probe';TERMINAL='terminal'
@dataclass(frozen=True)
class Score:
 correctness:int;format_compliance:int;raw:str;parse_status:str
 def __post_init__(self):
  if self.correctness not in (0,1) or self.format_compliance not in (0,1):raise ValueError('binary score required')
  if self.parse_status not in {'ok','unparseable','refused','truncated'}:raise ValueError('bad parse status')
@dataclass(frozen=True)
class Prompt:
 text:str;components:dict;parent_hash:str|None=None;edit_id:str|None=None
 @property
 def hash(self):return stable_hash(asdict(self))
 def feature_vector(self,names):
  out=[]
  for n in names:
   if n=='_intercept':out.append(1.)
   elif ':' in n:
    a,b=n.split(':');out.append(float(self.components.get(a)=='active' and self.components.get(b)=='active'))
   else:out.append(float(self.components.get(n)=='active'))
  return np.asarray(out,float)
class PromptRegistry:
 def __init__(self):self.prompts={}
 def register(self,p):self.prompts[p.hash]=p;return p.hash
 def get(self,h):return self.prompts[h]
@dataclass(frozen=True)
class Action:
 id:str;role:Role;cost:int;contrast_prompts:int=1;prompt_hashes:tuple[str,...]=()
 def __post_init__(self):
  if self.cost<=0:raise ValueError('positive cost required')
  if self.role==Role.PROBE and self.contrast_prompts<2:raise ValueError('probe requires contrast')
@dataclass(frozen=True)
class Observation:
 episode_id:str;action_id:str;prompt_hash:str;example_id:str;score:Score;target_calls:int=1;tokens:int=0;stratum:dict=field(default_factory=dict)
class ObservationStore:
 def __init__(self):self.rows=[]
 def add(self,o):self.rows.append(o)
 def stats(self):
  d=defaultdict(list)
  for o in self.rows:d[o.prompt_hash].append(o.score.correctness)
  return {h:{'n':len(v),'mean':sum(v)/len(v)} for h,v in d.items()}
@dataclass
class Protocol:
 raw:dict
 @classmethod
 def load(cls,path):
  x=yaml.safe_load(Path(path).read_text());b=x['budget']
  if b['burn_in']+b['search_allowance']!=b['adaptive_budget_B']:raise ValueError('budget arithmetic')
  if b['adaptive_budget_B']+b['common_selection_allowance']!=b['total_target_evaluation_ceiling_per_policy']:raise ValueError('total arithmetic')
  if x['belief_model'].get('includes_example_difficulty') and x['belief_model'].get('example_difficulty_parameterization')!='fixed_effect_covariate':raise ValueError('difficulty parameterization must be explicit')
  return cls(x)
 @property
 def hash(self):return stable_hash(self.raw)
 @property
 def M(self):return self.raw['planner']['outer_samples']
 @property
 def M2(self):return self.raw['planner']['inner_samples']
 @property
 def batch_size(self):return self.raw['planner']['batch_size']
