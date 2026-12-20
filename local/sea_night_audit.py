import pandas as pd,numpy as np
from sklearn.metrics import average_precision_score as ap
from pathlib import Path
out=Path('out')
z=pd.read_csv(out/'heldout.csv.gz')
rows=[]
for reg,g in [('all',z),*z.groupby('region')]:
    for name in ['recal','mechanisms','new','sea_only','cold_only']:
        y=g.fog.eq(1)
        budget=int((~y).sum()*.01)
        hit=g[name]>g.loc[~y,name].nlargest(budget+1).min()
        aps=[ap(s.fog,s[name]) for _,s in g.groupby('station') if s.fog.sum()]
        rows.append([reg,name,len(aps),np.mean(aps),budget,(hit&y).sum(),(hit&~y).sum()])
pd.DataFrame(rows,columns="region model positive_sites macro_AP budget hits false".split()).to_csv(out/'matched.csv',index=False)
