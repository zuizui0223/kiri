"""Physical-regime MoE pilot. Separate VIIRS ceiling and historical AHI fog panels."""
import argparse, glob, json, warnings
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score, mean_absolute_error, brier_score_loss
from sklearn.model_selection import GroupKFold
warnings.filterwarnings('ignore',category=RuntimeWarning)
OUT=Path('moeout')
SEED=20261227
NEW=['inv_strength','inv_depth','inv_gradient','windward_relief','uplift_proxy','cold_inflow','cold_outlet','cold_retention','radiative_cold','advective_proxy']
SURF=['2m_temperature','2m_dewpoint_temperature','10m_u_component_of_wind','10m_v_component_of_wind','skin_temperature','geopotential_at_surface']
LEVELS=[1000,975,950,925,900,875,850,825,800,775,750,700]
BASE=['elev','terrain','mask','tau','radius','cth','vza','distance_km','month_sin','month_cos','hour','era','dogma','micro','dogma_score','micro_score','lowcloud']
def inv(t,z,t2,z0):
    """Adjacent resolved positive temperature increments in lowest 1.5 km AGL."""
    good=np.isfinite(t)&np.isfinite(z)&(z>z0+20)&(z<=z0+1500)
    if good.sum()<2 or not np.isfinite(t2+z0):return (np.nan,)*3
    zz=np.r_[z0+2,z[good]]; tt=np.r_[t2,t[good]]
    o=np.argsort(zz);dz=np.diff(zz[o]);dt=np.diff(tt[o]);ok=(dz>10)&(dz<=750)
    if not ok.any():return (np.nan,)*3
    a=ok&(dt>0)
    return np.sum(dt[a]),np.sum(dz[a]),np.max(np.maximum(dt[ok],0)/dz[ok])*100
def terrain_lookup(d):
    # Existing Japanese 500 m grid; nearest 0.005-degree cell with explicit land support.
    q=np.load(glob.glob('p/**/px.npz',recursive=True)[0])
    dem=np.full((4400,5000),np.nan,np.float32);dem[q['i'],q['j']]=q['z']
    result={};angles=np.arange(8)*np.pi/4
    for s in d.drop_duplicates('sid').itertuples():
        i=int((46-s.lat)/.005);j=int((s.lon-122)/.005)
        if not (20<=i<4380 and 20<=j<4980):continue
        a=dem[i-20:i+21,j-20:j+21]
        east,north=np.meshgrid(np.arange(-20,21)*.555*np.cos(np.deg2rad(s.lat)), -np.arange(-20,21)*.555)
        dist=np.hypot(east,north);theta=np.arctan2(east,north)
        near=(dist>=.6)&(dist<=5)&np.isfinite(a)
        if near.sum()<20:continue
        z=float(s.elev);rel=[];rise=[];out=[]
        for ang in angles:
            k=near&(np.cos(theta-ang)>=np.cos(np.pi/4))
            rel.append(np.nanmedian(a[k]-z) if k.sum()>=3 else np.nan)
            rise.append(np.mean(np.maximum(a[k]-z,0)/dist[k]) if k.sum()>=3 else np.nan)
            out.append(np.mean(np.maximum(z-a[k],0)/dist[k]) if k.sum()>=3 else np.nan)
        if np.isfinite(rel).sum()<4:continue
        result[s.sid]=(np.array(rel),np.array(rise),np.array(out))
    return result
def physics(d):
    import xarray as xr
    d=d.copy();d['t']=pd.to_datetime(d.t,utc=True);d['hourkey']=d.t.dt.round('h')
    for c in NEW:d[c]=np.nan
    if d.empty:
        print('NO_LABELED_MATCHUPS',flush=True);return d
    dem=terrain_lookup(d)
    try: 
        ds=xr.open_zarr('gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3',chunks=None,storage_options={'token':'anon'})
        print('ERA schema', {v:ds[v].dims for v in ['temperature','geopotential']+SURF},flush=True)
    except Exception as e:
        print('ERA unavailable',repr(e),flush=True);return d
    st=d.drop_duplicates('sid').set_index('sid')
    lat=ds.latitude.values;lon=ds.longitude.values
    ii=np.array([np.abs(lat-v).argmin() for v in st.lat]);jj=np.array([np.abs(lon-v).argmin() for v in st.lon])
    # Compact rectangular region; use existing ARCO hourly array access pattern.
    y0,y1=ii.min(),ii.max()+1;x0,x1=jj.min(),jj.max()+1
    kk={s:(i-y0,j-x0) for s,i,j in zip(st.index,ii,jj)}
    lev=[v for v in LEVELS if v in ds.level.values]
    required=['temperature','geopotential']+([v for v in SURF if v not in d or d[v].isna().any()])
    allgroups=list(d.groupby('hourkey'))
    for n,(hour,g) in enumerate(allgroups):
        date=np.datetime64(hour.tz_localize(None),'h')
        def retrieve(v):
            x=ds[v]
            if 'time' in x.dims:x=x.sel(time=date)
            x=x.isel(latitude=slice(y0,y1),longitude=slice(x0,x1))
            if 'level' in x.dims:x=x.sel(level=lev).transpose('level','latitude','longitude')
            else:x=x.transpose('latitude','longitude')
            return v,np.asarray(x.values,dtype=np.float32)
        vals={}
        try:
            with ThreadPoolExecutor(4) as ex:vals=dict(ex.map(retrieve,required))
        except Exception as e:
            print('ERA hour failed',str(hour),str(e)[:200],flush=True);continue
        for row in g.itertuples():
            i,j=kk[row.sid]
            def surf(v):
                x=getattr(row,v,None) # names starting with 2m or 10m not valid namedtuple attrs
                x=d.at[row.Index,v] if v in d else np.nan
                return float(x) if pd.notna(x) else float(vals[v][i,j]) if v in vals else np.nan
            t2,td,u,v,skin,z0=[surf(k) for k in SURF];z0/=9.80665
            strength,depth,gradient=inv(vals['temperature'][:,i,j],vals['geopotential'][:,i,j]/9.80665,t2,z0)
            d.loc[row.Index,['inv_strength','inv_depth','inv_gradient']]=[strength,depth,gradient]
            if row.sid not in dem or not np.isfinite(u+v+t2+skin+td):continue
            rel,rise,out=dem[row.sid];wind=np.hypot(u,v);ang=np.arctan2(-u,-v)
            w=np.maximum(np.cos(np.arange(8)*np.pi/4-ang),0);ok=np.isfinite(rel)&(w>0)
            wr=np.average(rel[ok],weights=w[ok]) if ok.any() else np.nan
            inflow=np.nanmean(rise);outlet=np.nanmax(out)
            retention=inflow-outlet;cool=max(t2-skin,0)
            d.loc[row.Index,NEW[3:]]=[wr,wind*max(-wr,0)/5000,inflow,outlet,retention,cool*np.exp(-wind/3)*max(retention,0),wind*np.exp(-max(t2-td,0)/3)]
        if n%10==0:print('ERA progress',n+1,len(allgroups),flush=True)
    return d
def prepare(panel):
    OUT.mkdir(exist_ok=True)
    if panel=='ceiling':
        d=pd.read_csv('source/matched.csv',dtype={'sid':str});d=d[d.cbh_obs.notna()].reset_index(drop=True)
        dt=pd.to_datetime(d.t,utc=True);d['month_sin']=np.sin(2*np.pi*(dt.dt.month-1)/12);d['month_cos']=np.cos(2*np.pi*(dt.dt.month-1)/12);d['hour']=dt.dt.hour+dt.dt.minute/60
    else:
        import fog_ml_model
        d=fog_ml_model.load(everything=True);d=d[d.fog.notna()&d.lat.between(24,46)&d.lon.between(122,147)].reset_index(drop=True)
        # Historical ISD truth only; no inferred microphysics, no 2026 VIIRS claims.
    d=physics(d)
    print('COVERAGE',panel,len(d),d[NEW].notna().sum().to_dict(),flush=True)
    d.to_csv(OUT/'features.csv.gz',index=False)
def matrix(d,cols):
    a=d[cols].replace([np.inf,-np.inf],np.nan).to_numpy(float)
    return np.c_[np.nan_to_num(a,nan=-99999),np.isnan(a)].astype(np.float32)
def gate(d):
    # Fixed soft gating proxies, no label-dependent assignment; each row has nonzero support.
    rad=expit(d.inv_strength.to_numpy()/2)*expit(d.radiative_cold.to_numpy()/20)
    ad=expit((d.advective_proxy.to_numpy()-2)/2)
    oro=expit((d.uplift_proxy.to_numpy()-.03)/.04)
    w=np.clip(np.c_[rad,ad,oro],.05,1)
    return w/w.sum(1,keepdims=True)
def learner(name,fog):
    if name=='hist':
        from sklearn.ensemble import HistGradientBoostingClassifier,HistGradientBoostingRegressor
        return (HistGradientBoostingClassifier if fog else HistGradientBoostingRegressor)(max_iter=150,max_leaf_nodes=15,min_samples_leaf=20,l2_regularization=5,learning_rate=.05,random_state=SEED)
    if name=='xgb':
        from xgboost import XGBClassifier,XGBRegressor
        return (XGBClassifier if fog else XGBRegressor)(n_estimators=150,max_depth=3,learning_rate=.05,min_child_weight=5,reg_lambda=5,subsample=.8,colsample_bytree=.8,random_state=SEED,n_jobs=2)
    from catboost import CatBoostClassifier,CatBoostRegressor
    return (CatBoostClassifier if fog else CatBoostRegressor)(iterations=150,depth=5,learning_rate=.05,l2_leaf_reg=5,verbose=False,random_seed=SEED,thread_count=2,allow_writing_files=False)
def predict(d,raw,task,models,group):
    fog=task=='fog';y=d['fog' if fog else 'cbh_obs'].to_numpy()
    X=matrix(d,raw);Z=matrix(d,raw+NEW);w=gate(d)
    L=matrix(d,[c for c in raw if c not in ['dogma','micro','dogma_score','micro_score','lowcloud']]) if not fog else None
    groups=d[group].to_numpy()
    if len(np.unique(groups))<3 or len(d)<60:return {}
    folds=list(GroupKFold(min(5,len(np.unique(groups)))).split(X,y,groups))
    if fog and (y.sum()<20 or any(y[tr].sum()<10 or (1-y[tr]).sum()<10 for tr,te in folds)):return {}
    result={}
    for name in models:
        preds={k:np.full(len(d),np.nan) for k in ['base','enriched','equal_experts','moe']+(['legacy_raw'] if not fog else [])}
        for tr,te in folds:
            def fit(x,sw=None):
                m=learner(name,fog);m.fit(x[tr],y[tr],sample_weight=sw)
                return m.predict_proba(x[te])[:,1] if fog else m.predict(x[te])
            preds['base'][te]=fit(X);preds['enriched'][te]=fit(Z)
            if L is not None:preds['legacy_raw'][te]=fit(L)
            es=np.stack([fit(Z,w[tr,k]/w[tr,k].mean()) for k in range(3)],axis=1)
            preds['equal_experts'][te]=es.mean(1);preds['moe'][te]=np.sum(es*w[te],axis=1)
        result.update({name+'_'+k:v for k,v in preds.items()})
    return result
def score(d,task,pred,scheme):
    rows=[];pairs=[];fog=task=='fog';truth='fog' if fog else 'cbh_obs';rng=np.random.default_rng(SEED)
    for label,g in [('all',d),('mountain',d[d.elev>=500])]:
        y=g[truth].to_numpy()
        enough=len(g)>=30 and g.sid.nunique()>=3 and (not fog or (y.sum()>=10 and (1-y).sum()>=10))
        if not enough:continue
        def metric(y,p):return average_precision_score(y,p) if fog else mean_absolute_error(y,p)
        for k in pred:
            p=g[k].to_numpy();row=dict(scheme=scheme,stratum=label,model=k,n=len(g),sites=g.sid.nunique(),positive=int(y.sum()) if fog else None,metric=metric(y,p))
            if fog:
                row.update(auc=roc_auc_score(y,p),brier=brier_score_loss(y,p))
                site=g.groupby('sid').agg(n=(truth,'size'),obs=(truth,'mean'),p=(k,'mean'));site=site[site.n>=10]
                if len(site)>=5 and site.obs.nunique()>1:row['site_rank']=spearmanr(site.obs,site.p).statistic
            else:row['bias']=float(np.mean(p-y))
            rows.append(row)
        for name in sorted(set(x.split('_')[0] for x in pred)):
            for a,b in [('enriched','base'),('moe','enriched'),('moe','equal_experts'),('moe','base')]+([('moe','legacy_raw')] if not fog else []):
                pa=g[name+'_'+a].to_numpy();pb=g[name+'_'+b].to_numpy()
                def delta(ix):
                    yy=y[ix]
                    if fog and (yy.sum()==0 or yy.sum()==len(yy)):return np.nan
                    return metric(yy,pa[ix])-metric(yy,pb[ix])
                row=dict(scheme=scheme,stratum=label,learner=name,model=a,baseline=b,n=len(g),delta=delta(np.arange(len(g))))
                for block in ['sid','date']:
                    ix=list(g.groupby(block).indices.values())
                    if len(ix)<5:continue
                    val=[delta(np.concatenate([ix[i] for i in rng.integers(0,len(ix),len(ix))])) for _ in range(100)]
                    if np.isfinite(val).sum()>=50:row[block+'_lo'],row[block+'_hi']=np.nanquantile(val,[.025,.975])
                pairs.append(row)
    return rows,pairs
def run(panel,models):
    OUT.mkdir(exist_ok=True)
    files=glob.glob('parts/**/features.csv.gz',recursive=True) or glob.glob('moeout/features.csv.gz')
    if not files:
        (OUT/'summary.json').write_text(json.dumps({'status':'NO_INPUT'}));return
    d=pd.concat([pd.read_csv(f,dtype={'sid':str}) for f in files],ignore_index=True)
    dt=pd.to_datetime(d.t,utc=True);d['date']=dt.dt.strftime('%Y-%m-%d')
    d['block']=np.floor(d.lat*111/100).astype(int).astype(str)+'_'+np.floor(d.lon*111*.81/100).astype(int).astype(str)
    d=d.drop_duplicates(['sid','t'])
    truth='fog' if panel=='fog' else 'cbh_obs'
    skip=set(NEW+['sid','lat','lon','t','date','block','hourkey','fog','cbh_obs','visibility'])
    raw=[c for c in d if c not in skip and pd.api.types.is_numeric_dtype(d[c])] if panel=='fog' else BASE
    n0=len(d);coverage={c:int(d[c].notna().sum()) for c in NEW}
    d=d.dropna(subset=NEW+[truth]).reset_index(drop=True)
    # Identical physical-feature support across all models, no missingness shortcut for gating.
    rows=[];pairs=[];out=[]
    for scheme in ['block','date']:
        pred=predict(d,raw,'fog' if panel=='fog' else 'base',models,scheme)
        if not pred:continue
        s=d.assign(**pred);r,p=score(s,'fog' if panel=='fog' else 'base',pred,scheme);rows+=r;pairs+=p
        out.append(s[['sid','date','block','elev',truth]+list(pred)].assign(scheme=scheme))
    pd.DataFrame(rows).to_csv(OUT/'scores.csv',index=False);pd.DataFrame(pairs).to_csv(OUT/'paired.csv',index=False)
    if out:pd.concat(out).to_csv(OUT/'oof.csv.gz',index=False)
    summary=dict(status='DESCRIPTIVE_PILOT' if rows else 'INSUFFICIENT_SUPPORT',panel=panel,source_rows=n0,complete_rows=len(d),sites=d.sid.nunique(),mountain_rows=int((d.elev>=500).sum()),positives=int(d[truth].sum()) if panel=='fog' else None,coverage=coverage,raw_columns=raw,warning='historical fog and 2026 ceiling are different cohorts; fixed proxy gates, no causal identification, no product approval')
    (OUT/'summary.json').write_text(json.dumps(summary));print(json.dumps(summary),flush=True);print(pd.DataFrame(rows).to_string(index=False),flush=True)
def test():
    r=np.random.default_rng(3);n=300
    d=pd.DataFrame({k:r.uniform(0,4,n) for k in NEW+['x']});d['fog']=(r.random(n)<.2).astype(int);d['cbh_obs']=r.normal(1000,300,n);d['sid']=np.repeat(np.arange(15),20);d['date']=np.tile(np.arange(20),15);d['elev']=600;d['block']=np.repeat(np.arange(5),60)
    assert np.allclose(gate(d).sum(1),1)
    assert inv(np.array([280,282,278]),np.array([100,300,600]),279,0)[0]==3
    for t in ['fog','base']:
        p=predict(d,['x'],t,['hist'],'block');assert len(p)==(4 if t=='fog' else 5) and all(np.isfinite(x).all() for x in p.values())
        a,b=score(d.assign(**p),t,p,'block');assert len(a) and len(b)
    print('synthetic tests passed')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','score','test']);p.add_argument('--panel',choices=['fog','ceiling'],default='ceiling');p.add_argument('--models',default='xgb,cat,hist');a=p.parse_args()
    if a.mode=='prepare':prepare(a.panel)
    elif a.mode=='score':run(a.panel,a.models.split(','))
    else:test()
