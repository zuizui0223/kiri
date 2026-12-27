"""Blocked spatial-frequency learning. External mean never uses Japan labels.
Artificial satellite masks and airport instrument measurements are reported separately."""
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from hidden_v13_compare import metric_table
from hidden_v14_vertical_mask import fit,C
OUT=Path('results');OUT.mkdir(exist_ok=True)
F=['elev','speed','rise','barrier','cb','contact','zerr','low_lwc','low_rh','low_omega','inv','above_inv','below_inv','near_inv','strength','rh']
def shards(folder,pattern):
    p=sorted(Path(folder).rglob(pattern));assert p,(folder,pattern)
    d=pd.concat([pd.read_csv(x,parse_dates=['utc']) for x in p],ignore_index=True)
    assert not d.duplicated(['station','utc']).any()
    return d
def join(d,w):
    n=len(d);d=d.merge(w,on=['station','utc'],validate='m:1');assert len(d)==n
    return d
def centered(s,col):
    return s[col]-s.groupby(['yr','area'])[col].transform('mean')
def bounded(s,shape,mean):
    p=pd.Series(index=s.index,dtype=float)
    for _,g in s.groupby(['yr','area']):
        mu=float(g[mean].mean());z=g[shape]-g[shape].mean()
        mu=np.clip(mu,0,1)
        scale=min(1,mu/(-z.min()) if z.min()<0 else 1,(1-mu)/z.max() if z.max()>0 else 1)
        p.loc[g.index]=mu+scale*z
        assert abs(p.loc[g.index].mean()-mu)<1e-9
    return p
def features(g,target,panel):
    if panel=='mountain':
        g=g[g.hidden.eq(0)&g.fake.notna()].copy()
        g['visible']=g.baseline.where(g.fake.eq(0))
        g['external_fill']=np.where(g.fake.eq(1),g.external,g.baseline)
        g['expanded_fill']=np.where(g.fake.eq(1),g.expanded,g.baseline)
        g['tree_fill']=np.where(g.fake.eq(1),g.sat_p,g.baseline)
    else:
        g=g.copy();g['visible']=g.baseline.where(g.hidden.eq(0));g['tree_fill']=g.tree
    g['truth']=g[target]
    g['missing']=g.fake if panel=='mountain' else g.hidden
    cols=list(dict.fromkeys(['truth','visible','tree_fill','missing']+F+(['external_fill','expanded_fill'] if panel=='mountain' else [])))
    s=g.groupby(['yr','area','station'])[cols].mean()
    counts=g.groupby(['yr','area','station']).size()
    s=s.loc[counts>=15].dropna(subset=['truth','visible','tree_fill']).reset_index()
    s=s.groupby(['yr','area']).filter(lambda x:len(x)>=5).reset_index(drop=True)
    s['anchor_shape']=.5*centered(s,'visible')+.5*centered(s,'tree_fill')
    s['anchor']=bounded(s,'anchor_shape','visible')
    for k in ['visible','missing']+F:
        s['rel_'+k]=centered(s,k)
    return s
def predict(s,panel):
    s=s.copy();s['y']=centered(s,'truth')-centered(s,'visible')
    cols=['rel_'+k for k in ['visible','missing']+F]
    s['ridge_shape']=np.nan;s['tree_shape']=np.nan
    audit=[]
    for (yr,area),te in s.groupby(['yr','area']):
        tr=s[(s.yr!=yr)&(s.area!=area)]
        assert yr not in tr.yr.values and area not in tr.area.values
        # Equalize contribution of each training mountain region.
        w=1/tr.groupby('area').station.transform('size');w=w/w.mean()
        for key,model in [('ridge',make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),StandardScaler(),Ridge(alpha=30))),('tree',HistGradientBoostingRegressor(max_iter=70,max_leaf_nodes=7,max_depth=3,min_samples_leaf=30,l2_regularization=5,early_stopping=False,random_state=1227))]:
            if key=='ridge':model.fit(tr[cols],tr.y,ridge__sample_weight=w)
            else:model.fit(tr[cols],tr.y,sample_weight=w)
            s.loc[te.index,key+'_shape']=centered(te,'visible')+.5*model.predict(te[cols])
        audit.append(dict(panel=panel,year=yr,area=area,training_areas=tr.area.nunique(),n_train=len(tr),n_test=len(te)))
    pd.DataFrame(audit).to_csv(OUT/(panel+'_audit.csv'),index=False)
    assert s[['ridge_shape','tree_shape']].notna().all().all()
    means=['visible']+(['external_fill','expanded_fill'] if panel=='mountain' else [])
    models=['anchor']
    for mu in means:
        for shape in ['anchor','ridge','tree']:
            k=shape+'_'+mu;s[k]=bounded(s,shape+'_shape',mu);models.append(k)
    rows=[];pairs=[]
    for yr,g in s.groupby('yr'):
        a,b=metric_table(g,models,panel,yr,'anchor');rows+=a;pairs+=b
    s.to_csv(OUT/(panel+'_sites.csv'),index=False)
    return rows,pairs
def main():
    old=sorted(Path('data').glob('ccm_*.csv.gz'));assert len(old)==4
    new=sorted(Path('new').rglob('ccm_*.csv.gz'));assert len(new)>=9,len(new)
    a=pd.concat([pd.read_csv(p) for p in old]);a['source']='ccm'
    e=pd.read_csv('data/earth.csv.gz');e['source']='earthcare';e['land']=False
    n=pd.concat([pd.read_csv(p) for p in new]);n['source']='ccm'
    assert not set(n.orbit.astype(str))&set(a.orbit.astype(str))
    def train(d):
        d=d.copy();assert not (d.lat.between(23,47)&d.lon.between(122,149)).any()
        d['latcell']=(d.lat*4).round();d['loncell']=(d.lon*4).round()
        d['wt']=1/d.groupby(['orbit','hour','latcell','loncell']).station.transform('size')
        return fit(d)
    external=train(pd.concat([a,e],ignore_index=True));expanded=train(pd.concat([a,e,n],ignore_index=True))
    print('EXTERNAL TRACKS',len(old),e.orbit.nunique(),len(new),flush=True)
    loc=pd.read_csv('pred/grid.csv').set_index('station')
    era=shards('era','era_*.csv.gz')
    rh=shards('rh','rh_*.csv.gz')
    inv=shards('inv','inv_*.csv.gz').rename(columns={'above':'above_inv','below':'below_inv'})
    vert=shards('data','vertical_*.csv.gz')
    m=pd.read_csv('pred/mountain.csv.gz',parse_dates=['utc'])
    m=m[m.utc.dt.hour.eq(1)].copy()
    m=join(m,era);m=join(m,rh);m=join(m,inv);m=join(m,vert)
    m['elev']=m.station.map(loc.elev);m['yr']=m.utc.dt.year
    for k,model in [('external',external),('expanded',expanded)]:m[k]=model.predict_proba(m[C])[:,1]
    rows,pairs=predict(features(m,'baseline','mountain'),'mountain')
    # Airport is a distinct direct instrument target; do not transfer mountain satellite labels.
    p=pd.read_csv('pred/airport.csv.gz',parse_dates=['utc'])
    p=join(p,rh);p=join(p,inv)
    p['yr']=p.utc.dt.year
    # Vertical features absent in airport artifact are represented as missing, not invented.
    for k in F:
        if k not in p:p[k]=np.nan
    p['elev']=p.station.map(loc.elev)
    if 'area' not in p:p['area']=p.station.map(loc.area)
    r,b=predict(features(p,'low','airport'),'airport');rows+=r;pairs+=b
    for name,x in [('metrics',rows),('paired',pairs)]:
        q=pd.DataFrame(x);q.to_csv(OUT/(name+'.csv'),index=False);print(q.to_string(index=False),flush=True)
if __name__=='__main__':main()
