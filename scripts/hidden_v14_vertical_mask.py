"""Apply frozen external vertical retrieval model to artificial mountain masks.
No Landsat outcomes or Japan labels enter the external fit or moment adjustment."""
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss,average_precision_score
from hidden_v13_compare import metric_table
OUT=Path('results');OUT.mkdir(exist_ok=True)
C=['low_lwc','low_rh','low_omega']
def fit(d):
    w=d.wt/d.wt.mean()
    return HistGradientBoostingClassifier(max_iter=65,max_leaf_nodes=7,max_depth=3,learning_rate=.06,l2_regularization=5,min_samples_leaf=80,early_stopping=False,random_state=1227).fit(d[C],d.low.astype(int),sample_weight=w)
def rank_moments(s,mean_src,scale):
    ans=pd.Series(index=s.index,dtype=float)
    for a,t in s.groupby('area'):
        z=t.anchor-t.anchor.mean();mu=float(t[mean_src].mean())
        # Positive affine transformation, bounded without clipping individual values.
        mu=np.clip(mu,1e-7,1-1e-7)
        q=min(scale,mu/(-z.min()) if z.min()<0 else scale,(1-mu)/z.max() if z.max()>0 else scale)
        p=mu+q*z
        assert np.allclose(rankdata(p),rankdata(t.anchor)) and abs(p.mean()-mu)<1e-10
        ans.loc[t.index]=p
    return ans
def main():
    cc=sorted(Path('data').glob('ccm_*.csv.gz'));assert len(cc)==4
    a=pd.concat([pd.read_csv(p) for p in cc]);a['source']='ccm'
    e=pd.read_csv('data/earth.csv.gz');e['source']='earthcare';e['land']=False
    tr=pd.concat([a,e],ignore_index=True)
    tr['latcell']=(tr.lat*4).round();tr['loncell']=(tr.lon*4).round()
    tr['wt']=1/tr.groupby(['orbit','hour','latcell','loncell']).station.transform('size')
    assert tr.orbit.nunique()==6 and not (tr.lat.between(23,47)&tr.lon.between(122,149)).any()
    models={'external':fit(tr),'land_external':fit(tr[(tr.source=='ccm')&tr.land.astype(bool)])}
    m=pd.read_csv('pred/mountain.csv.gz',parse_dates=['utc'])
    m=m[(m.utc.dt.hour==1)&(m.hidden==0)&m.fake.notna()].copy()
    v=sorted(Path('data').glob('vertical_*.csv.gz'));assert len(v)==12
    v=pd.concat([pd.read_csv(p,parse_dates=['utc']) for p in v])
    n=len(m);m=m.merge(v,on=['station','utc'],validate='1:1');assert n==len(m)
    assert m.loc[m.fake.eq(1),'sat_p'].notna().all()
    for k,model in models.items():m[k]=model.predict_proba(m[C])[:,1]
    loc=pd.read_csv('pred/grid.csv').set_index('station')
    rows=[];pairs=[];event=[]
    for yr,g in m.groupby(m.utc.dt.year):
        g=g.copy();h=g[g.fake.eq(1)]
        for k in ['sat_p']+list(models):
            event.append(dict(year=yr,model=k,n=len(h),brier=brier_score_loss(h.baseline,h[k]),ap=average_precision_score(h.baseline,h[k])))
        g['visible']=g.baseline.where(g.fake.eq(0))
        for key,p in [('tree','sat_p'),('external','external'),('land_external','land_external')]:g['fill_'+key]=np.where(g.fake.eq(1),g[p],g.baseline)
        s=g.groupby('station')[['baseline','visible','fill_tree','fill_external','fill_land_external']].mean().rename(columns={'baseline':'truth'}).join(loc[['area','elev']])
        s=s.loc[g.groupby('station').size()>=15].dropna()
        s['anchor']=.5*s.visible+.5*(s.fill_tree+s.groupby('area').visible.transform('mean')-s.groupby('area').fill_tree.transform('mean'))
        # Ensure same support; bounded mean-preserving shape from anchor.
        s['anchor']=rank_moments(s,'visible',1.)
        for key,src,factor in [('scale_only','visible',2/3),('mean_only','fill_external',1.),('mean_scale','fill_external',2/3),('land_mean_scale','fill_land_external',2/3)]:
            s[key]=rank_moments(s,src,factor)
        cols=['visible','fill_tree','fill_external','fill_land_external','anchor','scale_only','mean_only','mean_scale','land_mean_scale']
        x,y=metric_table(s,cols,'artificial_1030',yr,'anchor');rows+=x;pairs+=y
        s.to_csv(OUT/f'sites_{yr}.csv')
    for name,x in [('metrics',rows),('paired',pairs),('events',event)]:
        q=pd.DataFrame(x);q.to_csv(OUT/(name+'.csv'),index=False);print(q.to_string(index=False),flush=True)
    assert {x['year'] for x in rows}=={2024,2025}
if __name__=='__main__':main()
