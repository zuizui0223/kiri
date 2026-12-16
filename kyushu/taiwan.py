# Reuse the original Taiwan estimates for a one-hour comparison, matched NE Asia scripts.
import pandas as pd,numpy as np
e=pd.read_csv('../relief/events.csv.gz').query("kind=='onset' and n>0")
out=[]
for cut,b in e.groupby('cut'):
 for q in [.3,.5,.75,1]:
  x=b.estimated>=q;y=b.observed>=q
  out.append([cut,q,len(b),x.sum(),(x&~y).sum(),(y&~x).sum(),x.sum()-y.sum(),((b.estimated-q).clip(lower=0)-(b.observed-q).clip(lower=0)).sum()])
t=pd.DataFrame(out,columns='cut threshold n risk avoided reverse net_hours net_load'.split())
print(t);t.to_csv('taiwan.csv',index=False)
