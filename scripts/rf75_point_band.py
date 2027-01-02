"""RF75: distinguish camera elevation-band and actual point observations.
Outcome-independent elevation support; compare mixed versus matched protocol.
Rokko held entirely out; do not alter v1.2 or frozen RF63.
"""
from pathlib import Path
import sys,hashlib,json
import pandas as pd,numpy as np
import rf74_support_transfer as r
import rf71_surface_cooling as p
O=Path('rf75');O.mkdir(exist_ok=True)
def fit(B,Q):
    point=not Q.kind.eq('camera').all()
    D=r.train(B,Q,'camera_plus_lowvis')
    same=D[D.kind.eq('station' if point else 'camera')]
    base=Q.v12.to_numpy(float)
    P=Q[['id','region','site','kind','hr']].copy();P['v12']=base
    A=Q[['id','region','site','kind','hr']].copy()
    for c in ['rf57','rf63','rf70']:P[c]=Q[c].to_numpy() if c in Q else np.nan
    for name,cols in {'geo':r.GEO,'full':r.PHY}.items():
        mix=r.local(D,Q,cols);P['mixed_'+name]=base+mix['support']*(p.rel(base,mix['analog'])-base)
        A['mixed_support_'+name]=mix['support']
        if same.region.nunique()<2:
            P['matched_'+name]=base;P['matched_range_'+name]=base;P['matched_soft_range_'+name]=base
            A['matched_support_'+name]=0.;A['in_elev_range']=False
            continue
        fit=r.local(same,Q,cols);delta=p.rel(base,fit['analog'])-base
        P['matched_'+name]=base+fit['support']*delta
        lo,hi=same.z_native.min(),same.z_native.max()
        h=Q.z_native.to_numpy();out=np.maximum.reduce([lo-h,h-hi,np.zeros(len(h))])
        # Strict interpolation and smooth extrapolation sensitivity.
        inside=out==0;soft=np.exp(-.5*(out/max(200.,(hi-lo)/2))**2)
        P['matched_range_'+name]=base+inside*fit['support']*delta
        P['matched_soft_range_'+name]=base+soft*fit['support']*delta
        A['matched_support_'+name]=fit['support'];A['in_elev_range']=inside;A['height_distance']=out
        A['h_train_min']=lo;A['h_train_max']=hi
    P['pool_prior']=p.rel(base,Q.pool_contact)
    P['shallow_prior']=p.rel(base,Q.shallow_corrected)
    A['same_regions']=same.region.nunique();A['same_groups']=len(same);A['source_protocol']='point' if point else 'camera_band'
    A['train_regions']=';'.join(sorted(same.region.unique()))
    return P,A
def predict(B,Q):
    out=[];audit=[]
    for (reg,period),G in Q.groupby(['region','period']):
        P,A=fit(B,G);P['period']=period;A['period']=period
        out.append(P);audit.append(A)
    return pd.concat(out,ignore_index=True),pd.concat(audit,ignore_index=True)
def core():
    Q=pd.read_csv('rf74core/core_features.csv')
    B=Q[Q.kind.isin(['camera','station','target'])].copy();assert len(B)==190
    P,A=predict(B,Q);P.to_csv(O/'frozen_predictions.csv',index=False);A.to_csv(O/'range_audit.csv',index=False)
    L=pd.read_csv('rf74core/core_scores.csv').query("arm=='v12' and fitpanel=='camera_plus_lowvis'")[['id','period','endpoint','y','n']].drop_duplicates()
    assert not L.duplicated(['id','period','endpoint']).any()
    arms=[c for c in P if c not in ['id','region','site','kind','hr','period']]
    K=P.merge(L,on=['id','period'],validate='1:m').melt(id_vars=['id','region','kind','period','hr','endpoint','y','n'],value_vars=arms,var_name='arm',value_name='prediction').dropna(subset=['prediction'])
    K['ae']=abs(K.prediction-K.y);K['comparison']=np.where(K.kind.eq('camera'),np.where(K.region.eq('Rausu'),'Rausu','RF70_camera'),K.kind)
    K.to_csv(O/'scores.csv',index=False)
    M=K.groupby(['comparison','endpoint','period','region','arm']).agg(mae=('ae','mean'),groups=('ae','size')).reset_index().groupby(['comparison','endpoint','period','arm']).agg(mae=('mae','mean'),groups=('groups','sum'),regions=('region','nunique')).reset_index()
    M.to_csv(O/'macro_scores.csv',index=False);print(M.to_string(index=False))
    R=pd.read_csv('suga/dry_baseline.csv');J=P[P.region.eq('Sugadaira')].merge(R,on=['id','hr'],validate='1:1')
    ratio=np.divide(J.warm_dry.to_numpy(),J.warm_total.to_numpy(),out=np.zeros(len(J)),where=J.warm_total.to_numpy()>0)
    rows=[]
    for arm in arms:
        if J[arm].isna().any():continue
        val=float(J.annual_dry.iloc[0]+184/365.25/8*np.sum(ratio*(J[arm]-J.warm_total)))
        rows.append(dict(arm=arm,prediction=val,y=.0226,ae=abs(val-.0226)))
    pd.DataFrame(rows).to_csv(O/'suga_annual_dry.csv',index=False)
    (O/'decision.json').write_text(json.dumps(dict(primary='matched_range_full',geo_control='matched_range_geo',observational_protocol='camera elevation-band vs point lowvis proxy; matched model not automatically the map estimator',release_modified=False,RF63_fixed=True,external_training=False,frozen_sha256=hashlib.sha256((O/'frozen_predictions.csv').read_bytes()).hexdigest()),indent=2))
def rokko():
    B=pd.read_csv('rf74core/core_features.csv');B=B[B.kind.isin(['camera','station','target'])]
    G=pd.read_csv('rokko/groups.csv');S=pd.read_csv('rokko/schedule.csv')
    X=pd.concat([pd.read_csv(f) for f in Path('wx74').rglob('part-*.csv.gz')],ignore_index=True)
    E=G[['id','hr']].merge(S,left_on='hr',right_on='hour')[['id','t']]
    assert len(X)==len(E) and not X.duplicated(['id','t']).any() and len(X.merge(E,on=['id','t'],validate='1:1'))==len(E)
    X=X.merge(pd.read_csv('rokko/schedule_membership.csv')[['t','period']],on='t',validate='m:m')
    Q=[]
    for period,F in X.groupby('period'):
        assert len(F)==360
        Q.append(G.merge(F.groupby('id')[r.m.FEAT].mean().reset_index(),on='id',validate='1:1').assign(period=period))
    P,A=predict(B,pd.concat(Q,ignore_index=True));P.to_csv(O/'frozen_rokko_predictions.csv',index=False);A.to_csv(O/'rokko_range_audit.csv',index=False)
    R=pd.read_csv('rokko/rokko_baseline.csv');J=P.merge(R,on=['id','hr'],validate='m:1')
    rows=[];arms=[c for c in P if c not in ['id','region','site','kind','hr','period']]
    for period,Q in J.groupby('period'):
        for arm in arms:
            if Q[arm].isna().any():continue
            val=float(Q.annual_total.iloc[0]+184/365.25/8*np.sum(Q[arm]-Q.warm_total))
            rows.append(dict(period=period,arm=arm,prediction=val,y=.188,ae=abs(val-.188)))
    U=pd.DataFrame(rows);U.to_csv(O/'rokko_annual_scores.csv',index=False);print(U.to_string(index=False))
    (O/'rokko_decision.json').write_text(json.dumps(dict(frozen_sha256=hashlib.sha256((O/'frozen_rokko_predictions.csv').read_bytes()).hexdigest(),observed_period='2004/4–2005/3',normal_period='1991–2020',source='https://ir.library.osaka-u.ac.jp/repo/ouka/all/2254/24599_Dissertation.pdf',note='Annual LWC threshold proxy. Warm 09/12/15 changes only. 2004 weather sensitivity not period-matched reconstruction. No output release changes.'),indent=2))
if __name__=='__main__':
    if sys.argv[1]=='core':core()
    elif sys.argv[1]=='rokko':rokko()
