"""External test of L_same_mean. No external labels enter prediction."""
import pandas as pd
import numpy as np
from pathlib import Path
from scipy.stats import spearmanr
from hidden_v14_physics_factorial import predict, cols, shards, join, bounded

out=Path('external_results')
out.mkdir(exist_ok=True)
def japan():
    loc=pd.read_csv('pred/grid.csv').set_index('station')
    era=shards('era','era_*.csv.gz');rh=shards('rh','rh_*.csv.gz')
    inv=shards('inv','inv_*.csv.gz').rename(columns={'above':'above_inv','below':'below_inv'})
    assert len(list(Path('upwind').rglob('parcel_*.csv.gz')))==12
    up=shards('upwind','parcel_*.csv.gz')
    m=pd.read_csv('pred/mountain.csv.gz',parse_dates=['utc']);m=m[m.utc.dt.hour.eq(1)].copy()
    m=join(join(join(join(m,era),rh),inv),up);m['elev']=m.station.map(loc.elev)

    d=m.sort_values(['station','utc']).reset_index(drop=True)
    d['yr']=d.utc.dt.year
    d['month']=d.utc.dt.month
    d['fold']=d.area.map({a:i%5 for i,a in enumerate(sorted(d.area.unique()))})
    d['trainmask']=d.groupby(['station','yr','month']).hidden.transform(lambda x:np.roll(x.to_numpy(),3))
    return d[d.hidden.eq(0)&d.fake.notna()].copy()

def forecasts(d):
    loc=pd.read_csv('new/sites.csv')
    a=pd.concat([pd.read_csv(f,parse_dates=['utc']) for f in sorted(Path('new').glob('era*.csv'))],ignore_index=True)
    assert len(a)==48*len(loc) and not a.duplicated(['station','utc']).any()
    a=a.merge(loc,on='station',validate='m:1')
    assert not set(a.station)&set(d.station)
    a['yr']=a.utc.dt.year
    a['month']=a.utc.dt.month
    a['hidden']=a.upper>=.5
    a['era']=a[['near','lower','middle']].max(axis=1)
    check=[]
    for label,sub in [('base',set()),('L',{'L'})]:
        use=[k for k in cols(sub) if k!='hour']
        assert set(use)<=set(a) and set(use)<=set(d)
        a[label]=0.
        d[label]=np.nan
        for (yr,fold,month),te in d.groupby(['yr','fold','month']):
            tr=d[(d.yr!=yr)&(d.fold!=fold)&(d.month!=month)&(d.trainmask==1)]
            ext=a[(a.yr==yr)&(a.month==month)]
            p=predict(tr,pd.concat([te[use],ext[use]],ignore_index=True),sub,'baseline')
            d.loc[te.index,label]=p[:len(te)]
            a.loc[ext.index,label]+=p[len(te):]/5
        assert a[label].between(0,1).all() and d[label].notna().all()
        for yr,t in d.groupby('yr'):
            old=pd.read_csv(f'fact/mountain_{yr}_sites.csv').set_index('station')
            raw=t.baseline.where(t.fake==0,t[label]).groupby(t.station).mean()
            diff=abs(raw.loc[old.index]-old['raw_'+label])
            check.append([yr,label,len(old),diff.mean(),diff.max()])
    print('Japan replay',check)
    assert max(r[-1] for r in check)<1e-9
    pd.DataFrame(check,columns='year model sites mean_abs max_abs'.split()).to_csv(out/'replay.csv',index=False)
    a.to_csv(out/'frozen.csv',index=False)
    return a
a=forecasts(japan())
sat=pd.read_csv('new/sat.csv',parse_dates=['utc'])
sat=sat[sat.bright.between(1,255)].copy()
sat=sat[sat.bright.between(1,255)].copy()
ref=sat.groupby('station').bright.transform(lambda x:x.quantile(.12))
sat['terra']=((sat.bright>140)&(sat.bright>ref+40)).astype(float)
a=a.merge(sat,on=['station','utc'],how='left',validate='1:1')
obs=pd.concat([pd.read_csv('new/'+k+'.csv',parse_dates=['utc']) for k in ('lidar','airport')])
obs=obs.rename(columns={'lat':'olat','lon':'olon','elev':'oelev'})
a=a.merge(obs,on=['station','utc'],validate='1:1')
a['km']=np.hypot((a.lat-a.olat)*111,(a.lon-a.olon)*111*np.cos(np.deg2rad(a.lat)))
a['instrument']=np.where(a.station.str.islower(),'Cloudnet','METAR')
a.groupby(['area','station','instrument']).agg(km=('km','max'),days=('utc','size'),elevation=('elev','first')).to_csv(out/'inventory.csv')
a=a[a.km<=5].copy()
rows=[]
def run(t,tag,proxy='terra'):
    t=t.dropna(subset=[proxy]).copy()
    t=t[t.groupby('station').utc.transform('size')>=24]
    t=t[t.groupby('area').station.transform('nunique')>=3]
    t=t[t.groupby(['area','utc']).station.transform('size')==t.groupby('area').station.transform('nunique')].copy()
    t=t[t.groupby(['area','yr']).utc.transform('nunique')>=6].copy()
    t=t[t.groupby('area').yr.transform('nunique')==2].copy()
    if t.empty:return
    t['visible']=t[proxy].where(~t.hidden)
    for k in ['base','L']:
        t[k]=t[proxy].where(~t.hidden,t[k])
    x=t.groupby(['yr','area','station','instrument']).agg(truth=('truth','mean'),days=('utc','size'),obscured=('hidden','sum'),visible=('visible','mean'),raw_base=('base','mean'),raw_L=('L','mean'),elev=('elev','first')).reset_index()
    assert not x.isna().any().any()
    x['base']=.5*(x.visible+x.raw_base)
    x['shape']=.5*(x.visible+x.raw_L)
    x['adjusted']=bounded(x,'shape','base')
    assert (x.adjusted-x.base).groupby([x.area,x.yr]).mean().abs().max()<1e-10
    x['tag']=tag
    rows.append(x)
run(a,'main')
run(a,'era','era')
run(a[a.instrument=='METAR'],'airport')
for cutoff in [.25,.50]:
    alt=a.copy()
    i=alt.instrument=='Cloudnet'
    alt.loc[i,'truth']=(alt.loc[i,'fraction']>=cutoff).astype(float)
    run(alt,'lidar_'+str(cutoff))
main=rows[0]
with_lidar=main[main.area.isin(main[main.instrument=='Cloudnet'].area.unique())].copy()
with_lidar['tag']='mixed_only'
rows.append(with_lidar)
d=pd.concat(rows,ignore_index=True)
d.to_csv(out/'sites.csv',index=False)
scores=[]
for (tag,yr,area),t in d.groupby(['tag','yr','area']):
    row=[tag,yr,area,len(t),t.days.min(),t.obscured.sum()]
    for k in ['base','adjusted']:
        row.extend([100*abs(t[k]-t.truth).mean(),spearmanr(t.truth,t[k]).statistic])
    scores.append(row)
r=pd.DataFrame(scores,columns='tag yr area n days hidden mae0 rho0 mae rho'.split())
r['dmae']=r.mae-r.mae0
r['drho']=r.rho-r.rho0
r.to_csv(out/'areas.csv',index=False)
print(r[r.tag=='main'].to_string(index=False))
summary=[]
for tag,t in r.groupby('tag'):
    t=t.dropna(subset=['drho'])
    t=t[t.groupby('area').yr.transform('size')==2]
    g=t.groupby('area')[['mae0','rho0','mae','rho','dmae','drho']].mean()
    if len(g)<2:continue
    z=g[['dmae','drho']].to_numpy()
    draws=z[np.random.default_rng(1227).integers(len(z),size=(20000,len(z)))].mean(1)
    summary.append([tag,len(g),*g.mean(),*np.quantile(draws[:,0],[.025,.975]),*np.quantile(draws[:,1],[.025,.975]),((g.dmae<0)&(g.drho>0)).sum()])
table=pd.DataFrame(summary,columns='tag areas mae0 rho0 mae rho dmae drho mae_lo mae_hi rho_lo rho_hi wins'.split())
print(table.to_string(index=False))
table.to_csv(out/'summary.csv',index=False)

primary=d[d.tag=='main'].copy()
primary['err']=100*abs(primary.truth-primary.adjusted)
primary['before']=100*abs(primary.truth-primary.base)
primary.groupby(['instrument','area']).agg(n=('station','nunique'),mae0=('before','mean'),mae=('err','mean')).to_csv(out/'instrument.csv')
assert set(primary.area) and primary.groupby(['area','yr']).apply(lambda t:abs(t.adjusted.mean()-t.base.mean())).max()<1e-10
