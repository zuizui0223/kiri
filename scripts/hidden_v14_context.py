"""Missingness-aware one-sided temporal/spatial context; not optical flow.
Synthetic training masks are rotated WITHIN year/month/station/hour only.
All source labels at the target and other synthetically hidden sites are unavailable."""
from pathlib import Path
import numpy as np,pandas as pd,rasterio
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss,average_precision_score
from hidden_v13_compare import COLS,metric_table
from hidden_v14_weather_event import read_shards,anchor
OUT=Path('results');OUT.mkdir(exist_ok=True)
BASE=COLS+['rh']
T=['prev','next','prev_gap','next_gap']
S=['neighbor_frac','neighbor_support']
MODELS={'ref':BASE,'matched':BASE,'temporal':BASE+T,'spatial':BASE+S,'context':BASE+T+S}
def temporal(d,avail):
    d=d.copy().sort_values(['station','utc'])
    v=d.baseline.where(avail.reindex(d.index))
    h=d.utc.astype('datetime64[ns]').astype('int64')/3.6e12
    h=h.where(v.notna())
    keys=[d.station,d.day]
    for k,x in [('prev',v),('next',v),('prev_gap',h),('next_gap',h)]:
        before=k.startswith('prev')
        a=x.groupby(keys).ffill() if before else x.groupby(keys).bfill()
        a=a.groupby(keys).shift(1 if before else -1)
        if k.endswith('gap'):a=abs(d.utc.astype('datetime64[ns]').astype('int64')/3.6e12-a)
        d[k]=a
    return d[T].reindex(avail.index)
def spatial(d,avail,loc):
    out=pd.DataFrame(index=d.index,columns=S,dtype=float)
    for area,g in d.groupby('area'):
        stations=pd.Index(sorted(g.station.unique()))
        xy=loc.loc[stations,['lon','lat']].to_numpy(float)
        xy[:,0]*=111*np.cos(np.deg2rad(xy[:,1].mean()));xy[:,1]*=111
        n=len(xy)
        if n<2:continue
        dist,ix=cKDTree(xy).query(xy,k=min(n,9))
        wt=np.where((dist<=8)&(ix!=np.arange(n)[:,None]),1/np.maximum(dist,0.5),0)
        v=g.baseline.where(avail.reindex(g.index))
        p=g.assign(value=v).pivot(index='utc',columns='station',values='value').reindex(columns=stations)
        arr=p.to_numpy()[:,ix]
        w=np.isfinite(arr)*wt[None,:,:]
        den=w.sum(2)
        frac=np.divide((np.nan_to_num(arr)*w).sum(2),den,out=np.full(den.shape,np.nan),where=den>0)
        count=(w>0).sum(2)
        mi=pd.MultiIndex.from_frame(g[['utc','station']])
        for k,z in [('neighbor_frac',frac),('neighbor_support',count)]:
            q=pd.DataFrame(z,index=p.index,columns=stations).stack(future_stack=True)
            out.loc[g.index,k]=q.reindex(mi).to_numpy()
    return out
def context(d,avail,loc):
    return d.join(temporal(d,avail)).join(spatial(d,avail,loc))
def prep(d):
    d=d.sort_values(['station','utc']).reset_index(drop=True)
    j=d.utc+pd.Timedelta(hours=9)
    d['day']=j.dt.floor('D');d['yr']=j.dt.year;d['month']=j.dt.month;d['hour']=d.utc.dt.hour
    d['fold']=d.area.map({a:i%5 for i,a in enumerate(sorted(d.area.unique()))})
    return d
def predict(d,loc,panel):
    d=d.copy()
    if panel=='mountain':
        d['trainmask']=d.groupby(['station','yr','month','hour']).hidden.transform(lambda x:np.roll(x.to_numpy(),3))
        trctx=context(d,d.hidden.eq(0)&d.trainmask.eq(0),loc)
        fctx=context(d,d.hidden.eq(0)&d.fake.eq(0),loc)
    else:
        trctx=context(d,d.hidden.eq(0),loc)
        fctx=None
    real=context(d,d.hidden.eq(0),loc)
    for name in MODELS:
        d['real_'+name]=np.nan;d['fake_'+name]=np.nan
    target='baseline' if panel=='mountain' else 'low'
    audit=[]
    for (yr,fold,mo),te in d.groupby(['yr','fold','month']):
        tr=trctx[(trctx.yr!=yr)&(trctx.fold!=fold)&(trctx.month!=mo)]
        if panel=='mountain':
            tr=tr[tr.hidden.eq(0)];masked=tr[tr.trainmask.eq(1)]
        else:tr=tr[tr.hidden.eq(1)];masked=tr
        assert set(tr.area).isdisjoint(te.area) and set(tr.yr).isdisjoint(te.yr) and set(tr.month).isdisjoint(te.month)
        assert tr[target].nunique()==2 and masked[target].nunique()==2
        for name,cols in MODELS.items():
            train=tr if name=='ref' else masked
            # Missing features are omitted on training support only (never test support).
            dropped=[k for k in cols if train[k].notna().sum()==0]
            cols=[k for k in cols if k not in dropped]
            assert cols
            if dropped:print('ALL_MISSING',panel,yr,fold,mo,name,dropped,flush=True)
            model=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,min_samples_leaf=45,l2_regularization=4,early_stopping=False,random_state=1226).fit(train[cols],train[target])
            d.loc[te.index,'real_'+name]=model.predict_proba(real.loc[te.index,cols])[:,1]
            if fctx is not None:d.loc[te.index,'fake_'+name]=model.predict_proba(fctx.loc[te.index,cols])[:,1]
        audit.append([panel,yr,fold,mo,len(tr),len(masked),len(te)])
        print('FOLD',audit[-1],flush=True)
    pd.DataFrame(audit,columns=['panel','year','fold','month','train','masked_train','test']).to_csv(OUT/f'{panel}_audit.csv',index=False)
    for label,c,mask in [('real',real,d.hidden.eq(1)),('fake',fctx,d.hidden.eq(0)&d.fake.eq(1) if fctx is not None else None)]:
        if c is not None:
            print('CONTEXT SUPPORT',panel,label,c.loc[mask,T+S].notna().mean().to_dict(),flush=True)
    return d
def anchored(s):
    s=s.copy()
    from hidden_v14_visible_anchor import redistribute_station
    for name in MODELS:s['anchor_'+name]=redistribute_station(s,'raw_'+name,.5)
    return s
def main():
    loc=pd.read_csv('pred/grid.csv').set_index('station')
    era=read_shards('era/**/era_*.csv.gz')
    rh=read_shards('rh/**/rh_*.csv.gz')
    m=pd.read_csv('pred/mountain.csv.gz',parse_dates=['utc']).drop(columns=['fake','sat_p','sat_completed'])
    m=m.merge(era,on=['station','utc'],validate='1:1').merge(loc[['elev']],left_on='station',right_index=True,validate='m:1')
    n=len(m);m=m.merge(rh,on=['station','utc'],validate='1:1');assert len(m)==n
    m['yr']=m.utc.dt.year;m['slot']=m.utc.dt.strftime('%m%d%H%M')
    oth=m[['station','yr','slot','hidden']].rename(columns={'yr':'other','hidden':'fake'})
    m['other']=4049-m.yr;m=m.merge(oth,on=['station','other','slot'],how='left',validate='1:1')
    m=predict(prep(m),loc,'mountain')
    rows=[];pairs=[];event=[]
    raw=['raw_'+k for k in MODELS];anch=['anchor_'+k for k in MODELS]
    def ev(h,panel,yr,pre,target):
        for k in MODELS:
            p=h[pre+'_'+k]
            event.append(dict(panel=panel,year=yr,model=k,n=len(h),brier=brier_score_loss(h[target],p),ap=average_precision_score(h[target],p)))
    def score(s,models,test,yr,base):
        a,b=metric_table(s,models,test,yr,base);rows.extend(a);pairs.extend(b);s.to_csv(OUT/f'{test}_{yr}_sites.csv')
    for yr,g in m[(m.hidden==0)&m.fake.notna()].groupby('yr'):
        g=g.copy();ev(g[g.fake.eq(1)],'artificial',yr,'fake','baseline')
        g['visible']=g.baseline.where(g.fake.eq(0))
        for k in MODELS:g['raw_'+k]=np.where(g.fake,g['fake_'+k],g.baseline)
        s=g.groupby('station')[['baseline','visible']+raw].mean().rename(columns={'baseline':'truth'}).join(loc[['area','elev']])
        s=s.loc[g.groupby('station').size()>=30].dropna()
        score(anchored(s),['visible']+raw+anch,'artificial',yr,'anchor_ref')
    g=m[m.hour==1].copy();g['visible']=g.baseline.where(g.hidden==0)
    for k in MODELS:g['raw_'+k]=np.where(g.hidden,g['real_'+k],g.baseline)
    s=g.groupby(['station','month'])[['visible']+raw].mean().dropna()
    s=s.groupby(level=0).filter(lambda a:len(a)==6).groupby(level=0).mean().join(loc[['area','elev']]).dropna()
    s=anchored(s)
    ls=pd.read_csv('prior/station_metrics.csv');s['truth']=ls[ls.test=='landsat'].set_index('station').truth
    score(s,['visible']+raw+anch,'landsat_proxy',0,'anchor_ref')
    for name,records in [('metrics',rows),('paired',pairs),('event',event)]:
        pd.DataFrame(records).to_csv(OUT/('mountain_'+name+'.csv'),index=False)
    a=pd.read_csv('pred/airport.csv.gz',parse_dates=['utc'])
    n=len(a);a=a.merge(rh,on=['station','utc'],validate='m:1');assert len(a)==n
    a=predict(prep(a),loc,'airport')
    for yr,g in a.groupby('yr'):
        g=g.copy();ev(g[g.hidden.eq(1)],'airport_hidden',yr,'real','low')
        for k in MODELS:g['raw_'+k]=np.where(g.hidden,g['real_'+k],g.baseline)
        s=g.groupby('station')[['low','baseline']+raw].mean().rename(columns={'low':'truth'}).join(loc[['area','elev']])
        s=s.loc[g.groupby('station').size()>=30]
        score(s,['baseline']+raw,'airport_real',yr,'raw_ref')
    for name,records in [('metrics',rows),('paired',pairs),('event',event)]:
        q=pd.DataFrame(records);q.to_csv(OUT/(name+'.csv'),index=False);print(q.to_string(index=False),flush=True)
    assert len(event)>0
if __name__=='__main__':main()
