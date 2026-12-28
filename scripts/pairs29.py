"""Secondary event-control diagnostic, never use matched counts for prevalence."""
import numpy as np,pandas as pd
from pathlib import Path
out=Path('res');out.mkdir(exist_ok=True)
def read(f):return pd.read_csv(f,dtype={'sid':str})
a=read('data/labels.csv')
a.t=pd.to_datetime(a.t,utc=True)
g=read('data/pairs.csv')
dem=read('terrain/dem.csv')
a=a.merge(dem,on='sid',validate='m:1')
p=pd.concat([read(f) for f in Path('data').glob('profile*.csv')])
p.t=pd.to_datetime(p.t,utc=True)
assert not p.duplicated(['sid','t','level']).any()
assert set(a.t)==set(p.t)
p=p.merge(a,on=['sid','t'],validate='m:1')
p=p[p.z>=p.zsfc_era5-5].copy()
p['level_ok']=(p.rh>=90)&(p.specific_cloud_liquid_water_content>=1e-5)
for tag,h,tol in [('terrain','dem',200),('ground','zsfc_era5',300),('station','elev',200)]:
 p['dist']=(p.z-p[h]).abs()
 q=p[p.dist<=tol].sort_values('dist').drop_duplicates(['sid','t'])
 a=a.merge(q[['sid','t','level_ok']].rename(columns={'level_ok':tag}),how='left',on=['sid','t'],validate='1:1')
 a[tag]=a[tag].astype(float)
 a[tag+'_union']=np.maximum(a.old,a[tag])
 a[tag+'_add']=np.maximum(a.old,a[tag].fillna(0))
a['aligned']=(a.elev-a.dem).abs()<=100
z=a[a.fog==1]
assert len(z)==112
audit=[]
for region,b in [('all',z),('JP',z[z.country=='JP']),('TW',z[z.country=='TW'])]:
 audit.append(dict(region=region,n=len(b),no_top=b.CldTopHght.isna().sum(),no_base=b.cbh_era5.isna().sum(),low_top=(b.CldTopHght<b.elev-100).sum(),high_base=(b.cbh_era5+b.zsfc_era5>b.elev+100).sum(),cloudy=(b.CloudMask>=2).sum(),surface_above=(b.zsfc_era5>b.dem+200).sum(),dem_level=b.terrain.count(),ground_level=b.ground.count(),old_hits=b.old.sum()))
pd.DataFrame(audit).to_csv(out/'audit.csv',index=False)
g['event']=pd.to_datetime(g.event,utc=True);g['control']=pd.to_datetime(g.control,utc=True)
assert not g.duplicated(['sid','control']).any() and (g.event.dt.hour==g.control.dt.hour).all()
def join(key):
 return g[['sid',key]].rename(columns={key:'t'}).merge(a,on=['sid','t'],validate='1:1')
e=join('event');c=join('control')
assert (e.fog==1).all() and (c.fog==0).all() and len(g)==len(e)==len(c)
rows=[]
for tag in ['terrain','ground','station']:
 for subset,mask in [('all',e.fog==1),('JP',e.country=='JP'),('TW',e.country=='TW'),('aligned',e.aligned)]:
  for common in [True,False]:
   idx=mask&(e[tag].notna()&c[tag].notna()) if common else mask
   if not idx.any():continue
   for k in (['old',tag,tag+'_union'] if common else ['old',tag+'_add']):
    pos=e.loc[idx,k];neg=c.loc[idx,k]
    rows.append(dict(level=tag,subset=subset,support='both' if common else 'fallback',method=k,pairs=len(pos),stations=e[idx].sid.nunique(),hits=pos.sum(),control_calls=neg.sum(),sensitivity=pos.mean(),control_rate=neg.mean(),balanced_accuracy=(pos.mean()+1-neg.mean())/2,correct_discordant=((pos==1)&(neg==0)).sum(),wrong_discordant=((pos==0)&(neg==1)).sum()))
r=pd.DataFrame(rows);print(r.query("subset=='all'").to_string(index=False))
r.to_csv(out/'pairs.csv',index=False)
