import numpy as np,pandas as pd
e=pd.read_csv('events.csv',parse_dates=['slot'])
counts=pd.read_csv('counts.csv')
assert counts.discord.sum()==len(e) and not e.duplicated(['pair','slot']).any()
e['month']=e.slot.dt.month
e['block']=e.slot.dt.hour//6
e['date']=e.slot.dt.date
e['dt']=e.th-e.tl
e['inv']=e.dt.gt(0).where(e.dt.notna()).astype(float)
rows=[]
for (pair,year),g in e.groupby(['pair','year']):
    for spec in ['main','exact_hour','codes']:
        f=g[g.both_codes] if spec=='codes' else g
        f=f.assign(hr=f.slot.dt.hour if spec=='exact_hour' else f.block)
        for col in ['dt','inv','wl','wh']:
            t=f.dropna(subset=[col])
            m=t[t.highfog==1].groupby(['month','hr'])[col].mean().rename('ref')
            a=t[t.highfog==0].join(m,on=['month','hr']).dropna(subset=['ref'])
            diff=a[col]-a.ref
            rows.append([pair,year,spec,col,len(a),a.date.nunique(),a[col].mean(),a.ref.mean(),diff.mean(),diff.groupby(a.date).mean().mean()])
r=pd.DataFrame(rows,columns='pair year spec metric n_low days_low low_only high_only delta day_delta'.split())
r.to_csv('weather.csv',index=False,float_format='%.6f')
print(counts.to_string(index=False))
print(r[r.spec=='main'].round(3).to_string(index=False))
print(r.groupby(['pair','spec','metric'])[['low_only','high_only','delta','day_delta']].mean().round(3))

# Exploratory sensitivity. Rebuild matched controls after deleting each UTC date.
# Pair-hour matching uses each low-only report once even when controls are reused.
def estimate(a,b):
    m=a[:,0]>0
    n=b[:,0]>0
    j=m&n
    if not j.any():return np.nan
    return (a[j,1]-a[j,0]*b[j,1]/b[j,0]).sum()/a[j,0].sum()
out=[]
for (pair,year),g in e.groupby(['pair','year']):
    for col in ['dt','wl','wh']:
        t=g.dropna(subset=[col])
        day=pd.factorize(t.date)[0]
        h=pd.factorize(t.month*4+t.block)[0]
        data=np.zeros((day.max()+1,h.max()+1,2,2))
        z=t.highfog.astype(int).values
        np.add.at(data,(day,h,z,0),1)
        np.add.at(data,(day,h,z,1),t[col].values)
        totals=data.sum(axis=0)
        delta=estimate(totals[:,0],totals[:,1])
        vals=[estimate(x[:,0],x[:,1]) for x in totals-data]
        assert np.isclose(delta,r.query("pair==@pair and year==@year and spec=='main' and metric==@col").delta.iloc[0])
        out.append([pair,year,col,delta,np.nanmin(vals),np.nanmax(vals)])
v=pd.DataFrame(out,columns='pair year metric delta omit_min omit_max'.split())
v.to_csv('weather_dates.csv',index=False,float_format='%.6f')
print(v.round(3).to_string(index=False))
