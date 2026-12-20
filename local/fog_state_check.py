"""Additional discrimination and false alarm checks on saved out-of-fold predictions."""
import numpy as np,pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score
from pathlib import Path
p=Path("out")
a=pd.read_csv(p/"spaceyear_all.csv")
a["conditional"]=a.hmm/(a.hmm+a.wet)
r=[]
for panel,stations in [('peaks',['Unzen','Aso']),('five',a.station.unique()),('Unzen',['Unzen']),('Aso',['Aso'])]:
    b=a[a.station.isin(stations)]
    d=b[b.symbol.isin([1,2])]
    y=d.symbol.eq(2)
    for k in ['hmm','conditional','noRain','direct','binaryRain']:
        r.append(dict(panel=panel,model=k,n=len(d),fog=y.sum(),AP=average_precision_score(y,d[k]),AUC=roc_auc_score(y,d[k])))
    print(panel,pd.crosstab(b.symbol,b.hmm_hit))
print(pd.DataFrame(r))
pd.DataFrame(r).to_csv(p/"low_visibility.csv",index=False)
