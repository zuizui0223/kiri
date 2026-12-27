from types import SimpleNamespace
from pathlib import Path
import pandas as pd
rows=[]
for f in sorted(Path('layers').glob('*.csv.gz')):
        a=pd.read_csv(f)
        if not len(a):continue
        r=SimpleNamespace(station=f.name[:4],country='korea' if f.name.startswith('RK') else 'china')
        t=pd.to_datetime(a.DATE,utc=True)+pd.Timedelta(hours=9 if r.country=='korea' else 8)
        rem=a.REM.fillna('').str.split(r'\b(?:RMK|BECMG|TEMPO|FCST|NOSIG)\b',regex=True).str[0]
        valid=a.temperature_Report_Type.isin(['FM15','FM16','FM-15','FM-16'])&rem.str.contains(r'\b(?:SKC|CLR|CAVOK|NSC|NCD|(?:FEW|SCT|BKN|OVC)\d{3})')&rem.str.contains(r.station)
        low=rem.str.extractall(r'\b(?:SCT|BKN|OVC)(\d{3})')[0].astype(float).mul(30.48).between(500,2000).groupby(level=0).any()
        slot=t.dt.round('h')
        b=pd.DataFrame(dict(station=r.station,slot=slot,truth=a.index.isin(low[low].index).astype(int),gap=(t-slot).abs().dt.total_seconds()))
        b=b[valid&slot.dt.month.between(5,10)&slot.dt.hour.isin([8,10,11,12,15])&(b.gap<=300)]
        print(r.station,len(b),b.slot.max())

        layer=pd.concat([a[f'sky_cover_layer_{i}'].str.split(':').str[0].isin(['SCT','BKN','OVC']) & pd.to_numeric(a[f'sky_cover_layer_baseht_{i}'],errors='coerce').between(500,2000) for i in range(1,5) if a[f'sky_cover_layer_{i}'].notna().any()]+[pd.Series(False,index=a.index)],axis=1).any(axis=1)
        b=b.copy()
        b['layer']=layer.loc[b.index].astype(int)
        rows.append(b)
x=pd.concat(rows,ignore_index=True)
x['disagree']=x.truth!=x.layer
print(x.groupby([x.station,x.slot.dt.year]).disagree.agg(['size','sum']))
Path('recent').mkdir(exist_ok=True)
x.to_csv('recent/new0.csv.gz',index=False)
"""Matched overseas validation. Keep offsets and controls independent of evaluation years."""
from pathlib import Path
import pandas as pd,numpy as np
out=Path('out');out.mkdir(exist_ok=True)
def read(c):
    p=pd.read_csv(c+'/predictions.csv',dtype={'id':str})
    q=np.load(c+'/px.npz')
    def relief(r):
        v=((q['i'].astype(float)-r.i)**2+((q['j'].astype(float)-r.j)*np.cos(np.deg2rad(r.lat)))**2)<(20/.555)**2
        return np.ptp(np.percentile(q['z'][v],[5,95]))
    p['relief20']=p.apply(relief,axis=1)
    m=pd.concat([pd.read_csv(f,dtype={'id':str}) for f in sorted(Path(c).glob('obs*.csv.gz'))])
    return p,m.merge(p[['station','id']],on='id',validate='m:1')
parts=[read(c) for c in ['korea','china']]
d=pd.concat([v[0] for v in parts],ignore_index=True).query('elev>=200')
assert d.station.is_unique and not d[['box','station']].duplicated().any()
old=pd.concat([v[1] for v in parts],ignore_index=True)
old.slot=pd.to_datetime(old.slot,utc=True)
new=pd.concat([pd.read_csv(f) for f in sorted(Path('recent').glob('new*.csv.gz'))],ignore_index=True)
new.slot=pd.to_datetime(new.slot,utc=True)
# Replace the partial 2025 archive with GHCNh only for fully updated series.
m=pd.concat([old[old.slot.dt.year<=2024],new],ignore_index=True)
m=m[m.gap==m.groupby(['station','slot']).gap.transform('min')]
m=m.groupby(['station','slot']).truth.mean().reset_index()
m['year']=m.slot.dt.year;m['month']=m.slot.dt.month;m['hour']=m.slot.dt.hour
x.groupby([x.station,x.slot.dt.year.rename('year')]).disagree.agg(['size','sum']).to_csv(out/'layer_check.csv')
summ=[];sites=[];boxes=[]
for label,yrs,strict in [('full6',range(2021,2027),True),('five',range(2021,2026),True),('four',range(2021,2025),True),('available',range(2021,2027),False),('early',range(2021,2024),True),('sat',range(2024,2026),True),('late',[2026],True)]:
    z=m[m.year.isin(yrs)]
    cover=z.groupby(['station','year','month']).size().groupby(level=0).size()
    if strict:z=z[z.station.isin(cover[cover==6*len(yrs)].index)]
    if not len(z):continue
    b=z.groupby(['station','month','hour']).truth.agg(['size','mean'])
    n=b['size'].groupby(level=0).agg(['min','size','sum'])
    v=b['mean'].groupby(level=[0,2]).mean().unstack()
    good=n[(n['size']==30)&(n['min']>=5)]
    u=d[d.station.isin(good.index)&d.base.notna()].copy()
    if not len(u):continue
    u['truth']=u.station.map((v[8]+(v[10]+v[11])/2+v[12]+v[15])/4)
    u['reports']=u.station.map(good['sum'])
    u['period']=label
    for k in ['base','uniform','full']:
        assert u.groupby('box')[k].rank().equals(u.groupby('box').base.rank())
        u[k+'_ae']=(u[k]-u.truth).abs()*100
    sites.append(u)
    for tag,mask in {'all':u.elev>=0,'upland':u.elev>=200,'high':u.elev>=500,'relief':u.relief20>=500,'upland_relief':(u.elev>=200)&(u.relief20>=500),'korea':u.country=='korea','china':u.country=='china','multisite':u.groupby('box').station.transform('size')>=2,'upland_multi':(u.elev>=200)&((u.elev>=200).groupby(u.box).transform('sum')>=2),'nearDEM':(u.elev>=200)&((u.elev-u.ground).abs()<=100),'all_hours':(u.elev>=200)&(u.gk_slots==4)}.items():
        a=u[mask]
        if not len(a):continue
        box=a.groupby('box')[['base_ae','uniform_ae','full_ae']].mean()
        box['n']=a.groupby('box').size()
        box['delta']=box.full_ae-box.uniform_ae
        boxes.append(box.reset_index().assign(period=label,panel=tag))
        v1=box.delta.to_numpy()
        lo,hi=np.quantile(np.random.default_rng(132).choice(v1,(20000,len(v1))).mean(1),[.025,.975]) if len(v1)>1 else (np.nan,np.nan)
        summ.append(dict(period=label,panel=tag,sites=len(a),reports=a.reports.sum(),boxes=len(box),multi=(box.n>1).sum(),ties=(box.delta.abs()<1e-10).sum(),wins=(box.delta< -1e-10).sum(),base=box.base_ae.mean(),uniform=box.uniform_ae.mean(),full=box.full_ae.mean(),delta=v1.mean(),lo=lo,hi=hi))
r=pd.DataFrame(summ)
print(r[r.period.isin(['four','full6'])].round(4).to_string(index=False))
for name,x in [('summary',r),('sites',pd.concat(sites)),('boxes',pd.concat(boxes))]:x.to_csv(out/(name+'.csv'),index=False)

from itertools import combinations
pairs=[]
for (period,box),v in pd.concat(sites).groupby(['period','box']):
    for a,b in combinations(v.itertuples(),2):
        la,lb,dl=np.deg2rad([a.lat,b.lat,b.lon-a.lon])
        dist=12742*np.arcsin(np.sqrt(np.sin((la-lb)/2)**2+np.cos(la)*np.cos(lb)*np.sin(dl/2)**2))
        order=np.sign(a.base-b.base)
        assert order==np.sign(a.uniform-b.uniform)==np.sign(a.full-b.full)
        pairs.append(dict(period=period,box=box,a=a.station,b=b.station,km=dist,min_elev=min(a.elev,b.elev),min_relief=min(a.relief20,b.relief20),order=order,observed=np.sign(a.truth-b.truth)))
pd.DataFrame(pairs).to_csv(out/'pairs.csv',index=False)

# Sensitivity on jointly reported times in the only upland pair (ISD).
import pandas as pd,glob
u=pd.concat([pd.read_csv(f,dtype={'id':str}) for f in glob.glob("korea/obs*.gz")])
u=u[u.id.isin(['47122399999','47109499999'])].copy()
u.slot=pd.to_datetime(u.slot,utc=True)
u=u[u.slot.dt.year<=2024]
u=u[u.gap==u.groupby(['id','slot']).gap.transform('min')]
w=u.groupby(['slot','id']).truth.mean().unstack().dropna()
print(len(w),w.groupby(w.index.year).size())
n=w.groupby([w.index.month,w.index.hour]).size()
assert len(n)==30 and n.min()>=5
v=w.groupby([w.index.month,w.index.hour]).mean().groupby(level=1).mean()
obs=((v.loc[8]+(v.loc[10]+v.loc[11])/2+v.loc[12]+v.loc[15])/4)
a=pd.read_csv('out/sites.csv',dtype={'id':str}).query("period=='available'").set_index("id").loc[obs.index,['station','base','uniform','full']]
a['common']=obs
for k in ['base','uniform','full']:
 a[k+'_ae']=100*(a[k]-obs).abs()
print(a.to_string(),a.filter(like='_ae').mean())
a.to_csv('out/common.csv')
