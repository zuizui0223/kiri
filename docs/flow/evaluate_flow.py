import pandas as pd, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score
from sklearn.preprocessing import StandardScaler
from scipy.stats import spearmanr
def read(path):
    return pd.read_csv(path,dtype={'STATION':str},parse_dates=['slot'])
raw=read('probabilities.csv.gz')
raw=raw.join(pd.read_csv('derived.csv',index_col='idx'))
sat=pd.concat([read(f'scan{i}.csv') for i in range(12)])
d=raw.merge(sat,on=['STATION','slot'],validate='one_to_one')
assert (d.fog==d.y).all()
print(len(raw),len(d),d.slot.nunique(),d[['mask','low','mask3','low3','mask11','low11']].isna().sum())
d=d.dropna(subset=['mask3','low3','mask11','low11']).reset_index(drop=True)
d=d.dropna(subset=['up','down']).reset_index(drop=True)
assert (d.source==d.mask_key).all() and np.allclose(d.mask_check,d.mask11)
d['md']=d.mask3-d.mask11
d['ld']=d.low3-d.low11
d['date']=d.slot.dt.date
print(len(d),d.y.sum(),d.STATION.nunique(),d.date.nunique(),d.slot.nunique())
time=['season','h9','h18']
base=['mci','root']+time
local=['mask3','low3']
context=['md','ld']

def terms(flow,cloud):
    cols=[flow,cloud,'lift']
    for a,b in [(flow,cloud),(flow,'lift'),(cloud,'lift')]:
        d[a+b]=d[a]*d[b]
        cols.append(a+b)
    key=flow+cloud+'lift'
    d[key]=d[flow]*d[cloud]*d.lift
    return cols+[key]
up=terms('moist','up')
models={'baseline':base,'joint_sat':base+local+context,'main':base+up[:3],
        'pairwise':base+up[:-1],'triple':base+up,'dry_flow':base+terms('dry','up'),
        'saturated':base+terms('satgate','up'),'downwind':base+terms('moist','down'),
        'rh_only':base+['rh'],'humidity':base+['rh','lcl','speed','nd2'],'humidity_flow':base+['rh','lcl','speed','nd2']+up}
h=models['humidity']
models.update(h_main=h+up[:3],h_pair=h+up[:-1],h_dry=h+terms('dry','up'),
              h_down=h+terms('moist','down'),h_cloud=h+['up'],h_gate=h+['moist'],
              h_no_mci=h[2:]+up,h_nocloud=h+['moist','lift','moistlift'],
              h_sat=h+terms('satgate','up'),h_nolift=h+['moist','up','moistup'])
models.update(p_dry=h+terms('dry','up')[:-1],p_down=h+terms('moist','down')[:-1],p_nogate=h+['up','lift','uplift'],p_sat=h+terms('satgate','up')[:-1],p_lift=h+['lift'])
d['mount']=(d.H>=100)&(d.speed>=1)&(d.nm2>0)
d['wet']=d.mount&(d.frac>0)
d['switch']=d.mount&(d.moist>=.5)&(d.dry<.5)
counts=[]
for key,sel in [('all',d.y.notna()),('Hpositive',d.H>0),('lift',d.lift>0),('moist_adjusted',d.moist!=d.dry),('modified_product',(d.moistuplift!=d.dryuplift)),('mount',d.mount),('wet',d.wet),('switch',d.switch),('blocked',d.mount&(d.moist<.5)),('sector_difference',d.up!=d.down)]:
    z=d[sel]
    counts.append([key,len(z),z.y.sum(),z.STATION.nunique(),z.date.nunique()])
pd.DataFrame(counts,columns=['subset','n','fog','stations','dates']).to_csv('support.csv',index=False)
for (year,box),te in d.groupby(['year','box']):
    tr=d[(d.year!=year)&(d.box!=box)]
    assert set(tr.STATION).isdisjoint(te.STATION)
    for m,cols in models.items():
        sc=StandardScaler().fit(tr[cols])
        clf=LogisticRegression(C=.05,max_iter=500).fit(sc.transform(tr[cols]),tr.y)
        d.loc[te.index,m]=clf.predict_proba(sc.transform(te[cols]))[:,1]
def metrics(g,m):
    t=g.groupby(['STATION','year'])[['y',m]].mean()
    return [len(g),int(g.y.sum()),roc_auc_score(g.y,g[m]),average_precision_score(g.y,g[m]),np.mean((g.y-g[m])**2),spearmanr(t.y,t[m]).statistic,100*(t.y-t[m]).abs().mean()]
rows=[]
for scope,groups in [('all',[('all',d)]),('fold',d.groupby(['year','box'])),('box',d.groupby('box')),('hour',d.groupby('hour')),('subset',[(v,d[d[v]]) for v in ['mount','wet'] if d[d[v]].y.nunique()==2])]:
    for k,g in groups:
        for m in models:rows.append([scope,str(tuple(map(int,k))) if isinstance(k,tuple) else str(k),m,*metrics(g,m)])
r=pd.DataFrame(rows,columns='scope group model n fog auc ap brier rho mae_pp'.split())
r.to_csv('results.csv',index=False,float_format='%.7f')
print(r.query('scope=="all"').round(5))
# Paired bootstrap of UTC dates. Use date-by-date concordance sums for exact AUC.
dates=pd.Index(d.date.unique())
rng=np.random.default_rng(4242)
w=rng.multinomial(len(dates),np.ones(len(dates))/len(dates),size=5000)
a,b=[d[d.y==v] for v in [1,0]]
u,v=[pd.get_dummies(pd.Categorical(t.date,categories=dates),dtype=float).values for t in (a,b)]
den=(w@u.sum(0))*(w@v.sum(0))
def boot(m):
    diff=a[m].values[:,None]-b[m].values
    cross=u.T@(.5+.5*np.sign(diff))@v
    assert np.isclose(cross.sum()/diff.size,roc_auc_score(d.y,d[m]))
    return np.einsum('ij,ij->i',w@cross,w)/den
stats={m:boot(m) for m in models}
res=[]
for m,c in [('triple','baseline'),('triple','joint_sat'),('triple','pairwise'),('triple','dry_flow'),('triple','downwind'),('saturated','dry_flow'),('humidity_flow','humidity'),('humidity','baseline'),('rh_only','baseline'),('humidity','rh_only')]+[('humidity_flow',k) for k in models if k.startswith('h_') or k=='baseline']+[('h_pair',k) for k in ['baseline','humidity','p_dry','p_down','p_nogate','p_sat','p_lift','h_nocloud','h_nolift']]:
    diff=stats[m]-stats[c]
    res.append([m,c,roc_auc_score(d.y,d[m])-roc_auc_score(d.y,d[c]),*np.quantile(diff,[.025,.975])])
print(res)
pd.DataFrame(res,columns=['model','comparison','delta','lo','hi']).to_csv('bootstrap.csv',index=False)

fold=r[r.scope=='fold'].pivot(index='group',columns='model',values='auc')
print(fold.round(4).to_string())
print(fold.mean())
fold.to_csv('folds.csv',float_format='%.7f')
