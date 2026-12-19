import pandas as pd,numpy as np
s=pd.read_csv('lag/inv_features.csv',dtype={'STATION':str})
for year in [2023,2024]:
 b=s[s.year==year]
 o=pd.read_csv(f'source/obs{year}.csv.gz',index_col=0)[b.STATION]
 t=pd.to_datetime(o.index,utc=True)
 start=1+(3*(12*year+t.month))%7
 days=((t.day-start)%7==0)&(t.day-start<28)
 keep=~days&t.hour.isin([9,12,18])
 obs=o.loc[keep].groupby([t.month[keep],t.hour[keep]]).mean()
 v=np.average(obs.values,axis=0,weights=np.tile([1,2,1],12))
 print(year,abs(v-b.matched).max(),abs(o[keep].count().values-b.known).max(),o.count().sum())
 assert np.allclose(v,b.matched) and np.array_equal(o[keep].count().values,b.known)
