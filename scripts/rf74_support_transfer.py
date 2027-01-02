"""RF74: support-weighted local analog correction, with genuinely new Rokko holdout.
No changes to released v1.2, no refitting RF63, no external labels used for fitting.
"""
from pathlib import Path
import sys,json,hashlib,shutil
import numpy as np,pandas as pd
from scipy.spatial.distance import cdist
from sklearn.linear_model import Ridge
import rf71_surface_cooling as p
import rf72_pool_persistence as m
O=Path('rf74');O.mkdir(exist_ok=True)
GEO=['v12']+m.GEO+m.TERR
PHY=GEO+p.CLOUD+p.RH+p.COOL+m.WX
PERSIST=['persist_raw','persist_pool','pool_contact','moist_contact','cooling_persist']
COOL=p.COOL+['pool_delta','cold_gain','dawn_cooling','cooling_persist','shallow_corrected']
SETS={'geo':GEO,'full':PHY,'no_duration':[c for c in PHY if c not in PERSIST],
      'no_cooling':[c for c in PHY if c not in COOL],'cloud':GEO+p.CLOUD}
PANELS=['camera_only','camera_plus_lowvis']
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def train(B,Q,panel):
    T=B[B.y.notna() & (B.kind.eq('camera') | ((panel=='camera_plus_lowvis')&B.kind.eq('station')))].copy()
    T=T[~T.region.isin(Q.region.unique())]
    for a in Q[['lat','lon']].drop_duplicates().itertuples():T=T[p.km(T.lat,T.lon,a.lat,a.lon)>80]
    assert T.region.nunique()>=2
    return T
def local(D,Q,cols):
    # Every training region has unit total weight. Bandwidth is determined
    # solely by feature distances in the training panel; no external outcomes.
    a=D[cols].to_numpy(float);b=Q[cols].to_numpy(float)
    w=1/D.region.map(D.region.value_counts()).to_numpy(float)
    mu=np.average(a,axis=0,weights=w);sd=np.sqrt(np.average((a-mu)**2,axis=0,weights=w))
    sd=np.maximum(sd,np.maximum(np.abs(mu)*.01,1e-6))
    a=(a-mu)/sd;b=(b-mu)/sd
    d=cdist(a,a)/np.sqrt(len(cols));reg=D.region.to_numpy()
    # Exclude same region and geographically proximal points in bandwidth estimation.
    # use explicit pairwise km rather than p.km scalar cos approximation
    dis=np.hypot((D.lat.to_numpy()[:,None]-D.lat.to_numpy()[None,:])*111.2,(D.lon.to_numpy()[:,None]-D.lon.to_numpy()[None,:])*111.2*np.cos(np.radians((D.lat.to_numpy()[:,None]+D.lat.to_numpy()[None,:])/2)))
    d[(reg[:,None]==reg[None,:]) | (dis<=80)]=np.inf
    inside=np.min(d,axis=1)
    per=[np.median(inside[(reg==r)&np.isfinite(inside)]) for r in np.unique(reg) if np.any((reg==r)&np.isfinite(inside))]
    bw=float(np.clip(np.median(per) if per else 1.,.15,3.))
    q=cdist(b,a)/np.sqrt(len(cols));nearest=q.min(axis=1)
    support=np.exp(-.5*(nearest/bw)**2)
    # Stable kernel even far beyond training support.
    logw=-.5*(q/bw)**2+np.log(w)[None,:]
    z=np.exp(logw-logw.max(axis=1,keepdims=True));z/=z.sum(axis=1,keepdims=True)
    residual=D.y.to_numpy()-D.v12.to_numpy()
    analog=z@residual
    ridge=Ridge(alpha=4.).fit(a,residual,sample_weight=w).predict(np.clip(b,-3,3))
    return dict(support=support,nearest=nearest,bw=bw,analog=analog,ridge=ridge)
def predict(D,Q):
    base=Q.v12.to_numpy(float);P=Q[['id','region','site','kind','hr']].copy();P['v12']=base
    lim=np.minimum(.08,.5*np.minimum(base,1-base))
    audit=Q[['id','region','site','hr']].copy();audit['limit']=lim
    for name,cols in SETS.items():
        x=local(D,Q,cols);s=x['support'];r=x['ridge'];a=x['analog']
        P['ridge_'+name]=p.rel(base,r)
        P['support_ridge_'+name]=base+s*(p.rel(base,r)-base)
        P['support_analog_'+name]=base+s*(p.rel(base,a)-base)
        audit['support_'+name]=s;audit['distance_'+name]=x['nearest'];audit['bandwidth_'+name]=x['bw']
        audit['raw_ridge_'+name]=r;audit['raw_analog_'+name]=a
        audit['ridge_cap_'+name]=abs(r)>=lim-1e-12
    P['rf72_geometry']=p.fit(D,Q,m.ARMS['geometry_refit'])
    P['rf72_full']=p.fit(D,Q,m.ARMS['pool_persistence'])
    P['pool_prior']=p.rel(base,Q.pool_contact)
    P['shallow_prior']=p.rel(base,Q.shallow_corrected)
    # Fixed fallback arms: when no analog support, either keep v1.2 (primary)
    # or add a bounded physics-only shallow component, without using target y.
    P['hybrid_shallow']=p.rel(base,(P.support_analog_full-base)+(1-audit.support_full)*Q.pool_contact)
    for key in ['rf57','rf63','rf70']:
        P[key]=Q[key].to_numpy() if key in Q else np.nan
    P['rf63_support']=base+audit.support_full*(P.rf63-base)
    P['rf70_support']=base+audit.support_full*(P.rf70-base)
    return P,audit
def features_from_weather(folder,groups,schedule):
    X=pd.concat([pd.read_csv(f) for f in Path(folder).rglob('part-*.csv.gz')],ignore_index=True)
    expected=groups[['id','hr']].merge(schedule,left_on='hr',right_on='hour')[['id','t']]
    assert len(X)==len(expected) and not X.duplicated(['id','t']).any()
    assert len(X.merge(expected,on=['id','t'],validate='1:1'))==len(expected)
    X=X.merge(schedule[['t','period']],on='t',validate='m:1')
    R=[]
    for period,F in X.groupby('period'):
        G=groups.merge(F.groupby('id')[m.FEAT].mean().reset_index(),on='id',validate='1:1')
        G['period']=period;R.append(G)
    return pd.concat(R,ignore_index=True)
def run_predictions(B,groups):
    out=[];audit=[];fold=[]
    for panel in PANELS:
        for (reg,period),Q in groups.groupby(['region','period']):
            D=train(B,Q,panel);P,A=predict(D,Q)
            P['fitpanel']=panel;P['period']=period;A['fitpanel']=panel;A['period']=period
            out.append(P);audit.append(A)
            fold.append(dict(fitpanel=panel,region=reg,period=period,train_regions=D.region.nunique(),regions=';'.join(sorted(D.region.unique())),train_groups=len(D)))
    return pd.concat(out,ignore_index=True),pd.concat(audit,ignore_index=True),pd.DataFrame(fold)
def score_core():
    B=pd.read_csv('rf72base/features.csv');assert len(B)==190
    protected=pd.read_csv('rf72base/protected_unchanged.csv');assert len(protected)==108 and (protected.v12==protected.rf72).all()
    assert sha('scripts/rf63_bias_biology_transfer.py')=='d6e24f376358940179cc49c6aaa7ed77cdba798f18ac56e7335a4430978c4f80'
    protected.assign(rf74=protected.v12).to_csv(O/'protected_unchanged.csv',index=False)
    B['period']='normal'
    S=pd.read_csv('suga/features.csv').assign(period='normal')
    G=pd.read_csv('tsurugi/groups.csv')
    T=features_from_weather('wx73',G,pd.read_csv('tsurugi/schedule.csv'))
    groups=pd.concat([B,S,T],ignore_index=True)
    P,A,F=run_predictions(B,groups)
    P.to_csv(O/'frozen_core_predictions.csv',index=False);A.to_csv(O/'support_core.csv',index=False);F.to_csv(O/'fold_audit_core.csv',index=False)
    groups.to_csv(O/'core_features.csv',index=False)
    arms=[c for c in P if c not in ('id','region','site','kind','hr','fitpanel','period')]
    # Separate endpoints: camera, station lowvis/saturated lowvis, previously
    # known Yashima, older Tsurugi (same labels for both weather periods).
    L=B[B.y.notna()][['id','y','n','kind']].copy();L['endpoint']=np.where(L.kind.eq('station'),'lowvis','fog_observation')
    prior=pd.read_csv('rf72base/scores.csv')
    Z=prior[(prior.arm=='v12')&(prior.fitpanel=='camera_only') & (prior.endpoint.eq('satlowvis') | prior.kind.eq('target'))][['id','y','n','kind','endpoint']]
    L=pd.concat([L,Z],ignore_index=True)
    U=pd.read_csv('tsurugi/scores.csv').query("arm=='v12' and period=='historical' and fitpanel=='camera_only'")
    U=U.merge(G[['id','hr']],on='hr',validate='m:1')
    L=pd.concat([L,U.assign(kind='historical_station')[['id','y','n','kind','endpoint']]],ignore_index=True)
    K=P.merge(L.drop(columns='kind'),on='id',validate='m:m').melt(id_vars=['id','region','site','kind','hr','endpoint','y','n','fitpanel','period'],value_vars=arms,var_name='arm',value_name='prediction').dropna(subset=['prediction'])
    K['ae']=abs(K.prediction-K.y);K['bias']=K.prediction-K.y
    K['comparison']=np.where(K.kind.eq('camera'),np.where(K.region.eq('Rausu'),'Rausu','RF70_camera'),K.kind)
    K.to_csv(O/'core_scores.csv',index=False)
    M=K.groupby(['comparison','endpoint','fitpanel','period','region','arm']).agg(mae=('ae','mean'),bias=('bias','mean'),groups=('ae','size')).reset_index()
    M.to_csv(O/'site_scores.csv',index=False)
    M=M.groupby(['comparison','endpoint','fitpanel','period','arm']).agg(mae=('mae','mean'),bias=('bias','mean'),regions=('region','nunique'),groups=('groups','sum')).reset_index()
    M.to_csv(O/'macro_core.csv',index=False)
    R=pd.read_csv('suga/dry_baseline.csv')
    J=P[P.region.eq('Sugadaira')].merge(R,on=['id','hr'],validate='m:1')
    rows=[]
    for panel,Q in J.groupby('fitpanel'):
        ratio=np.divide(Q.warm_dry.to_numpy(),Q.warm_total.to_numpy(),out=np.zeros(len(Q)),where=Q.warm_total.to_numpy()>0)
        for arm in arms:
            if Q[arm].isna().any():continue
            pred=float(Q.annual_dry.iloc[0]+184/365.25/8*np.sum(ratio*(Q[arm]-Q.warm_total)))
            rows.append(dict(fitpanel=panel,arm=arm,prediction=pred,y=.0226,ae=abs(pred-.0226)))
    pd.DataFrame(rows).to_csv(O/'sugadaira_annual_dry.csv',index=False)
    print(M.to_string(index=False));print(pd.DataFrame(rows).to_string(index=False))
    (O/'core_decision.json').write_text(json.dumps(dict(release_modified=False,RF63_fixed=True,external_targets_excluded=['Yashima','Sugadaira','Shikoku-Tsurugisan','Rokko'],primary='support_analog_full',geometry_control='support_analog_geo',frozen_sha256=sha(O/'frozen_core_predictions.csv'),notes='Support bandwidth based only on training feature distances. RF63 and RF70 blends compare frozen values; never reconstruct unavailable site predictions. Retrospective externals and period/endpoint mismatch; no product adoption.'),indent=2))
def prep_rokko():
    import rasterio as rio
    import rf33_seasonal_physics as r33
    lat,lon,h=34.757,135.229,800.
    ref=pd.read_csv('rf33prep/reference.csv');pr=ref[ref.cam.isin(r33.p.PROTECTED)]
    assert np.min(p.km(pr.lat,pr.lon,lat,lon))>5
    cache={};z=m.load_dem(lat,lon,cache);feat,valid=m.terrain(z)
    iy,ix=np.indices(z.shape);d=90*np.hypot(iy-(z.shape[0]-1)/2,ix-(z.shape[1]-1)/2)
    centre=z[z.shape[0]//2,z.shape[1]//2];near=z[(d<=350)&np.isfinite(z)]
    v=z[(d<=5000)&np.isfinite(z)];p10,med,p90=np.percentile(v,[10,50,90])
    sample=valid&(d<=180)
    rows=[];ras=[]
    with rio.open(p.onefile('v12/**/*_method.tif')) as a,rio.open(p.onefile('v12/**/*_fog_by_hour_may-oct.tif')) as f,rio.open(p.onefile('v12/**/*_fog.tif')) as g:
        method=int(next(a.sample([(lon,lat)]))[0]);warm=np.asarray(next(f.sample([(lon,lat)])),float)/10000
        annual=float(next(g.sample([(lon,lat)],indexes=3))[0])/10000
        eligible=bool(method==1 and abs(centre-h)<=100 and sample.any() and 0<=annual<=1 and np.all((warm>=0)&(warm<=1)))
        pd.DataFrame([dict(lat=lat,lon=lon,height=h,dem90=centre,dem350_min=near.min(),dem350_max=near.max(),method=method,eligible=eligible,annual_v12=annual,protected_camera_km=np.min(p.km(pr.lat,pr.lon,lat,lon)))]).to_csv(O/'rokko_location_audit.csv',index=False)
        (O/'eligible.txt').write_text('true' if eligible else 'false')
        if not eligible:return
        terrain=dict(zip(m.TERR,feat[sample].mean(0)))
        for i,hr in enumerate(p.HR):
            val=warm[hr//3]
            rows.append(dict(site='Rokko_Visitor_Center',region='Rokko',kind='literature',cam=-1,h=h,hr=hr,lat=lat,lon=lon,z_native=h,dz=h-centre,subgrid_sd=np.std(near),tpi=np.clip((h-med)/max(p90-p10,100),-2,2),v12=val,id=300000+i,**terrain))
            ras.append(dict(id=300000+i,hr=hr,warm_total=val,annual_total=annual))
    D=pd.DataFrame(rows);D.to_csv(O/'groups.csv',index=False);pd.DataFrame(ras).to_csv(O/'rokko_baseline.csv',index=False)
    S=pd.read_csv('rf72base/schedule.csv').assign(period='normal')
    # 20 fixed dates per month/clock in 2004, no observed events selected.
    rng=np.random.default_rng(7404);R=[]
    for mo in range(5,11):
        for hr in p.HR:
            for day in sorted(rng.choice(np.arange(1,pd.Period(f'2004-{mo:02d}').days_in_month+1),20,replace=False)):
                R.append(dict(t=(pd.Timestamp(2004,mo,int(day),hr)-pd.Timedelta(hours=9)).isoformat(),hour=hr,month=mo,period='2004_warm'))
    S=pd.concat([S,pd.DataFrame(R)],ignore_index=True);assert S.groupby(['period','hour']).size().eq(120).all()
    # One 2004 timestamp sample may duplicate a normal-period sample. Deduplicate
    # weather requests and restore period membership via the separate schedule.
    S.to_csv(O/'schedule_membership.csv',index=False);S.drop_duplicates('t').to_csv(O/'schedule.csv',index=False)
    shutil.copyfile('rf72base/histograms.csv.gz',O/'histograms.csv.gz')
def weather(part,n):m.O=O;m.weather(part,n)
def score_rokko():
    B=pd.read_csv('rf72base/features.csv');G=pd.read_csv(O/'groups.csv');S=pd.read_csv(O/'schedule.csv')
    X=pd.concat([pd.read_csv(f) for f in Path('wx74').rglob('part-*.csv.gz')],ignore_index=True)
    expected=G[['id','hr']].merge(S,left_on='hr',right_on='hour')[['id','t']]
    assert len(X)==len(expected) and not X.duplicated(['id','t']).any() and len(X.merge(expected,on=['id','t'],validate='1:1'))==len(expected)
    X=X.merge(pd.read_csv(O/'schedule_membership.csv')[['t','period']],on='t',validate='m:m')
    groups=[]
    for period,F in X.groupby('period'):
        assert len(F)==360
        groups.append(G.merge(F.groupby('id')[m.FEAT].mean().reset_index(),on='id',validate='1:1').assign(period=period))
    P,A,F=run_predictions(B,pd.concat(groups,ignore_index=True))
    P.to_csv(O/'frozen_rokko_predictions.csv',index=False);A.to_csv(O/'rokko_support.csv',index=False);F.to_csv(O/'rokko_fold_audit.csv',index=False)
    # exact annual observation from dissertation, chapter 4, section 4.2.1, Fig 4.7.
    # LWC >=0.017g/m3 approx visibility <1000m, not a direct vis measurement.
    R=pd.read_csv(O/'rokko_baseline.csv');Q=P.merge(R,on=['id','hr'],validate='m:1')
    arms=[c for c in P if c not in ('id','region','site','kind','hr','fitpanel','period')]
    rows=[]
    for (panel,period),J in Q.groupby(['fitpanel','period']):
        for arm in arms:
            if J[arm].isna().any():continue
            pred=float(J.annual_total.iloc[0]+184/365.25/8*np.sum(J[arm]-J.warm_total))
            rows.append(dict(fitpanel=panel,period=period,arm=arm,prediction=pred,y=.188,ae=abs(pred-.188)))
    U=pd.DataFrame(rows);U.to_csv(O/'rokko_annual_scores.csv',index=False);print(U.to_string(index=False))
    (O/'rokko_decision.json').write_text(json.dumps(dict(frozen_sha256=sha(O/'frozen_rokko_predictions.csv'),weather_rows=len(X),source='https://ir.library.osaka-u.ac.jp/repo/ouka/all/2254/24599_Dissertation.pdf',section='Ch.4 Fig.4.7, pp44–45',site='34.757N,135.229E 800m',observed_period='2004-04 to 2005-03',observed_annual=.188,endpoint='LWC >= 0.017 g/m3 (~visibility <1km)',notes='Annual aggregate, v1.2 climatology compared across periods; corrections only warm 09/12/15. 2004 warm features are sensitivity, not a matched-period reconstruction. No Rokko label used in calibration. No release changes.'),indent=2))
if __name__=='__main__':
    cmd=sys.argv[1]
    if cmd=='core':score_core()
    elif cmd=='prep_rokko':prep_rokko()
    elif cmd=='weather':weather(int(sys.argv[2]),int(sys.argv[3]))
    elif cmd=='score_rokko':score_rokko()
