class DSelectEvaluator:
 def __init__(self,ids,batch_size):self.ids=ids;self.batch_size=batch_size
 def evaluate(self,shortlist,score,ledger):
  if len(self.ids)!=self.batch_size:raise ValueError('slice size mismatch')
  z=[]
  for h in shortlist:ledger.charge(len(self.ids),'selection',f'select:{h}');z.append((score(h,self.ids),h))
  return sorted(z,key=lambda x:(-x[0],x[1]))[0][1] if z else None
