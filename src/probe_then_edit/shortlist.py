class ShortlistBuilder:
 def __init__(self,k=3,min_evaluations=20,slice_size=20):self.k=k;self.min_n=min_evaluations;self.slice_size=slice_size
 def build(self,store):return [h for _,h in sorted([(v['mean'],h) for h,v in store.stats().items() if v['n']>=self.min_n],key=lambda x:(-x[0],x[1]))[:self.k]]
