"""RF70 protected-domain physical transfer; RF63 is immutable.

Only warm/day observational support. All comparisons are on the same
unprotected camera domain; protected groups exactly retain released values.
Fixed ridge penalty (4), region-balanced, 80 km geographic buffer, no target
labels used in any fit. Physical direction controls optional RF63 magnitude;
Yashima cold season is deliberately not corrected (no cold camera fit).
"""
import sys, json, hashlib, glob
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
OUT=Path('rf70'); OUT.mkdir(exist_ok=True)
KEY=['region','site','cam','h','hr','k']
GEO=['z_native','dz','subgrid_sd']
BLOCKS={'contact':['contact','base_gap','top_gap','contact_delta','persistence_h','full_cell_contact','full_cell_persistence_h'],
        'inversion':['inv_strength','inv_occurrence'],
        'transport':['ivt700','qwind_native']}
PHYS=sum(BLOCKS.values(),[])
SPECS={'geometry':GEO,'contact':GEO+BLOCKS['contact'],'inversion':GEO+BLOCKS['inversion'],
       'transport':GEO+BLOCKS['transport'],'physics':GEO+PHYS,
       **{'without_'+k:GEO+[c for c in PHYS if c not in v] for k,v in BLOCKS.items()}}
ARMS=['v12','rf57','rf63','bias_only']+list(SPECS)+['physics_bio25','physics_gate_rf63','native_delta25','contact_prior25','physics_consensus']
def frozen_file():
    f=Path('scripts/rf63_bias_biology_transfer.py')
    if not f.exists():f=Path('rf63.py')
    src=f.read_text()
    assert hashlib.sha256(src.encode()).hexdigest()=='d6e24f376358940179cc49c6aaa7ed77cdba798f18ac56e7335a4430978c4f80'
    ns={'__name__':'frozen_rf63'};exec(compile(src.split("G=pd.read_csv(",1)[0],str(f),'exec'),ns)
    return ns
def load():
    ns=frozen_file()
    G=pd.read_csv('prep/grids.csv')
    A=pd.read_csv('rf48/predictions.csv').merge(G[['k']+ns['ENV']],on='k',validate='m:1')
    A['fern_filmy']=A.filmy
    W=pd.read_csv('rf53-ablation/coverage.csv' if Path('rf53-ablation/coverage.csv').exists() else 'rf50/coverage.csv')
    W=W[W.panel.eq('known_40km_min3')].rename(columns={'moisture':'lichen_moisture','cyan':'lichen_cyan'}).dropna(subset=['lichen_moisture','lichen_cyan']).copy()
    for a,b in [('record_log','records'),('dataset_log','datasets'),('matched_log','matched_species')]:W[a]=np.log1p(W[b])
    B=A.merge(W[['region','k','matched_species','lichen_moisture','lichen_cyan','record_log','dataset_log','matched_log']],on=['region','k'],validate='m:1')
    assert len(B)==213 and B.n.sum()==30635 and B.region.nunique()==5
    path='rf33/camera_features.csv' if Path('rf33/camera_features.csv').exists() else 'rf55-rf33/camera_features.csv'
    C=pd.read_csv(path)
    cols=KEY[:-1]+['eligible','protected_weight','lat','lon','baseline']+GEO+PHYS
    C=C[cols]
    B=B.merge(C,on=KEY[:-1],validate='1:1')
    assert np.allclose(B.v12,B.baseline,atol=1e-9)
    assert (B.loc[B.eligible,'protected_weight']==0).all()
    path='rf63/camera_predictions.csv.gz' if Path('rf63/camera_predictions.csv.gz').exists() else 'rf63-github/camera_predictions.csv.gz'
    F=pd.read_csv(path);F=F[F.panel.eq('known_40km_min3')]
    B=B.merge(F[KEY+['rf57','joint_bias']].rename(columns={'joint_bias':'rf63'}),on=KEY,validate='1:1')
    assert len(B)==213
    for a in ['rf57','rf63']:B[a]=B[a].where(B.eligible,B.v12)
    assert np.isfinite(B[GEO+PHYS+ns['NU']+ns['BIO']]).all().all()
    return B,C,ns
def correction(D,Q,ns,with_bio=True):
    # All arms trained without Q's region, and with the same two-sided 80 km buffer.
    w=ns['weight'](D);y=D.y.to_numpy()-D.v12.to_numpy()
    def raw(cols,bi=False):
        if not cols and not bi:return np.full(len(Q),np.clip(np.average(y,weights=w),-.08,.08))
        if cols:
            s=StandardScaler().fit(D[cols],sample_weight=w)
            a=np.clip(s.transform(D[cols]),-3,3);b=np.clip(s.transform(Q[cols]),-3,3)
        else:a=np.zeros((len(D),0));b=np.zeros((len(Q),0))
        if bi:
            # Biology remains an auxiliary term, attenuated relative to physics.
            # Same nuisance residualization and lichen-support factors as RF63.
            x,z=ns['features'](D,Q,ns['BIO'],w,False)
            a=np.column_stack([a,.5*x]);b=np.column_stack([b,.5*z])
        m=Ridge(alpha=4.,fit_intercept=True).fit(a,y,sample_weight=w)
        return np.clip(m.predict(b),-.08,.08)
    R={'bias_only':raw([])}
    R.update({a:raw(cols) for a,cols in SPECS.items()})
    if with_bio:
        joint=raw(GEO+PHYS,True)
        # Fixed 25% blend only; no tuning on region/target outcome.
        R['physics_bio25']=R['physics']+.25*(joint-R['physics'])
        # Biology can amplify or attenuate only when it agrees on direction.
        bio=Q.rf63.to_numpy()-Q.v12.to_numpy();p=R['physics']
        R['physics_gate_rf63']=p+np.where(bio*p>0,np.sign(p)*np.minimum(.25*np.abs(p),np.abs(bio)),0)
    else:
        R['physics_bio25']=R['physics'];R['physics_gate_rf63']=R['physics']
    # Mechanistic sensitivity arms: native vs coarse cloud-contact difference,
    # and independent contact proxy vs v1.2. Neither is a calibrated fog fraction.
    direct=Q.contact.to_numpy()-Q.v12.to_numpy()
    R['native_delta25']=.25*Q.contact_delta.to_numpy()
    R['contact_prior25']=np.clip(.25*direct,-.08,.08)
    R['physics_consensus']=np.where(direct*R['physics_gate_rf63']>0,R['physics_gate_rf63'],0.)
    return {a:ns['rel'](Q.v12,d) for a,d in R.items()}
def run_camera():
    B,C,ns=load()
    results=[];audit=[]
    # Primary training restricted to strictly unprotected groups;
    # sensitivity uses same entire historical RF63 training cohort.
    for fitpanel,base in [('unprotected_train',B[B.eligible]),('all_RF63_train_sensitivity',B)]:
        for reg,Q in B.groupby('region',sort=True):
            D=base[base.region.ne(reg)&ns['buffer'](base,Q)]
            P=Q[KEY+['y','v12','rf57','rf63','n','eligible','protected_weight']].copy()
            P['fitpanel']=fitpanel
            if D.region.nunique()>=2:
                pred=correction(D,Q,ns)
            else:pred={a:Q.v12.to_numpy() for a in ARMS if a not in ['v12','rf57','rf63']}
            for a,v in pred.items():P[a]=np.where(Q.eligible,v,Q.v12)
            assert (P.loc[~P.eligible,ARMS].to_numpy()==P.loc[~P.eligible,'v12'].to_numpy()[:,None]).all()
            results.append(P)
            audit.append(dict(fitpanel=fitpanel,region=reg,train_regions=D.region.nunique(),train_groups=len(D),train_labels=int(D.n.sum()),regions=';'.join(sorted(D.region.unique())),target_groups=len(Q),target_unprotected=int(Q.eligible.sum()),alpha=4.))
    P=pd.concat(results,ignore_index=True);P.to_csv(OUT/'camera_predictions.csv',index=False)
    pd.DataFrame(audit).to_csv(OUT/'fold_audit.csv',index=False)
    records=[]
    for panel,Q in [('unprotected',P[P.eligible]),('all_with_protection',P),('protected',P[~P.eligible])]:
        for a in ARMS:
            for (fit,reg,site),g in Q.groupby(['fitpanel','region','site']):
                e=g[a]-g.y
                records.append(dict(panel=panel,fitpanel=fit,region=reg,site=site,arm=a,mae=abs(e).mean(),mse=(e**2).mean(),bias=e.mean(),groups=len(g),labels=g.n.sum()))
    S=pd.DataFrame(records);S.to_csv(OUT/'camera_site_scores.csv',index=False)
    R=S.groupby(['panel','fitpanel','region','arm']).agg(mae=('mae','mean'),mse=('mse','mean'),bias=('bias','mean'),groups=('groups','sum'),labels=('labels','sum')).reset_index()
    M=R.groupby(['panel','fitpanel','arm']).agg(mae=('mae','mean'),mse=('mse','mean'),bias=('bias','mean'),regions=('region','nunique'),groups=('groups','sum'),labels=('labels','sum')).reset_index()
    M.to_csv(OUT/'camera_macro_scores.csv',index=False)
    # Additional geography with RF33 physical features, absent from RF48 trait cohort.
    # Not promoted as biology holdout; compare geometry/physical to actual v1.2 only.
    raw=pd.read_csv('rf33/camera_features.csv' if Path('rf33/camera_features.csv').exists() else 'rf55-rf33/camera_features.csv')
    Q=raw[raw.region.eq('Rausu')&raw.eligible].copy()
    assert len(Q)==66 and not B.region.eq('Rausu').any()
    Q['v12']=Q.baseline;Q['y']=Q.seen
    # Rausu is Hokkaido; verify all RF63 cameras >80 km by great circle.
    la=np.deg2rad(B.lat.to_numpy());lo=np.deg2rad(B.lon.to_numpy())
    lat=np.deg2rad(Q.lat.iloc[0]);lon=np.deg2rad(Q.lon.iloc[0])
    km=6371*2*np.arcsin(np.sqrt(np.sin((la-lat)/2)**2+np.cos(la)*np.cos(lat)*np.sin((lo-lon)/2)**2))
    assert km.min()>80
    D=B[B.eligible];R=correction(D,Q,ns,False);R['v12']=Q.v12
    pd.DataFrame([dict(site='Rausu',arm=a,mae=float(abs(P-Q.y).mean()),bias=float((P-Q.y).mean()),groups=len(Q),min_train_km=float(km.min())) for a,P in R.items() if a not in ['physics_bio25','physics_gate_rf63']]).to_csv(OUT/'rausu_scores.csv',index=False)
    J=dict(release_modified=False,rf63_fixed=True,training_full_groups=len(B),training_full_labels=int(B.n.sum()),eligible_groups=int(B.eligible.sum()),eligible_labels=int(B.loc[B.eligible,'n'].sum()),protected_groups=int((~B.eligible).sum()),primary_scores=json.loads(M[(M.panel=='unprotected')&(M.fitpanel=='unprotected_train')].to_json(orient='records')),limitations='RF33 camera warm daytime only; reused camera labels, geographically buffered regional holdout but not necessarily independent of v1.2 development. Fixed penalty, 2–3 training regions in each primary fold. Rausu has no matched RF63 cohort; separate physical-only diagnostic.')
    (OUT/'decision.json').write_text(json.dumps(J,indent=2));print(json.dumps(J,indent=2))
if __name__=='__main__':run_camera()
