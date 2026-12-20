import pandas as pd,numpy as np
from pathlib import Path
p=Path('mountains')
a=pd.read_csv(p/'annual.csv')
d=pd.read_csv(p/'synop.csv.gz',dtype=str)
d['t']=pd.to_datetime(d.DATE)+pd.Timedelta(hours=9)
d=d[d.t.dt.year.between(1983,1985)&(d.t.dt.minute==0)&(d.t.dt.hour%3==0)].copy()
d['year']=d.t.dt.year
def value(c):
 x=d[c].str.split(',',expand=True)
 return pd.to_numeric(x[0],errors='coerce').where(x[1].isin(['0','1','4','5','9']))
d['v']=value('VIS').replace(999999,np.nan)
d['w']=value('MW1')
d['valid']=d.v.notna().astype(int)+d.w.notna().astype(int)
d=d.sort_values('valid',kind='stable').drop_duplicates(['site','t'],keep='last')
d['low']=(d.v<1000).where(d.v.notna())
d['fog']=d.w.between(42,49).where(d.w.notna())
d['strict']=((d.v<1000)&d.w.between(42,49)).where(d.v.notna()&d.w.notna())
d['drylow']=(d.v<1000).where(d.v.notna()&d.w.between(0,49))
d['date']=d.t.dt.date
d['hour']=d.t.dt.hour
def stats(x):
 r={'reports':len(x),'elevation':x.ELEVATION.mode().iloc[0]}
 for k in ['low','fog','strict','drylow']:
    r[k+'_n']=x[k].count()
    r[k+'_rate']=x[k].mean()
    r[k+'_days']=x.loc[x[k].eq(True),'date'].nunique() if x[k].count() else np.nan
 return pd.Series(r)
for cols,f in [(['site','year'],'years'),(['site','hour'],'hours'),(['site'],'summary')]:
 v=d.groupby(cols).apply(stats,include_groups=False).reset_index()
 if f=='years':v=v.merge(a[['site','year','days']],how='left')
 if f=='summary':
    v=v.merge(a[a.year.between(1983,1985)].groupby('site').days.agg(['mean','count']),on='site',how='left')
    print(v.to_string(index=False))
 v.to_csv(p/(f+'.csv'),index=False)

sites=['伊吹山','剣山','阿蘇山','奥日光']
z=d[d.site.isin(sites)&d.hour.isin([9,15])&d.strict.notna()].copy()
z=z[z.groupby('t').site.transform('size')==4]
assert z.t.nunique()>1000
z['month']=z.t.dt.month
z['rain_low']=z.low & z.w.ge(50)
z[['site','t','v','w','strict','low','rain_low']].sort_values(['t','site']).to_csv(p/'paired.csv',index=False)
m=z.groupby('site').agg(n=('t','size'),fog_count=('strict','sum'),fog_rate=('strict','mean'),low_rate=('low','mean'),precip_low_rate=('rain_low','mean'))
m.to_csv(p/'matched.csv')
print(m.to_string())
z.groupby(['site','year','month','hour']).agg(n=('t','size'),fog=('strict','sum'),low=('low','sum')).to_csv(p/'monthly.csv')
w=a.dropna(subset=['days']).pivot(index='year',columns='site',values='days')
print(w.count(),w.dropna().index)
w.dropna(subset=['伊吹山','剣山','阿蘇山','雲仙岳']).to_csv(p/'overlap.csv')
