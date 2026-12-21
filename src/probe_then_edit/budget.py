from dataclasses import dataclass,field
@dataclass
class BudgetLedger:
 adaptive_limit:int=400;selection_limit:int=60;burn_in_required:int=80;adaptive_spent:int=0;selection_spent:int=0;burn_in_spent:int=0;entries:list=field(default_factory=list)
 def charge(self,units,phase,action_id,failed=False,retry=False):
  if units<=0 or phase not in {'burn_in','search','selection'}:raise ValueError('invalid charge')
  if phase=='burn_in':
   if self.burn_in_spent+units>self.burn_in_required:raise RuntimeError('burn-in exceeds required')
   self.burn_in_spent+=units;self.adaptive_spent+=units
  elif phase=='search':
   if self.burn_in_spent!=self.burn_in_required:raise RuntimeError('burn-in incomplete')
   if self.adaptive_spent+units>self.adaptive_limit:raise RuntimeError('adaptive exceeded')
   self.adaptive_spent+=units
  else:
   if self.selection_spent+units>self.selection_limit:raise RuntimeError('selection exceeded')
   self.selection_spent+=units
  self.entries.append(dict(units=units,phase=phase,action_id=action_id,failed=failed,retry=retry))
 @property
 def remaining_adaptive(self):return self.adaptive_limit-self.adaptive_spent
 @property
 def burn_in_complete(self):return self.burn_in_spent==self.burn_in_required
