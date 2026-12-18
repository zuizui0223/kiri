import sys
prefix="complete_" if "--complete" in sys.argv else ""
import pandas as pd, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score
from sklearn.preprocessing import StandardScaler
from scipy.stats import spearmanr
def read(path):
    return pd.read_csv(path,dtype={'STATION':str},parse_dates=['slot'])
raw=read('probabilities.csv.gz')
sat=pd.concat([read(f'scan{i}.csv') for i in range(12)])
d=raw.merge(sat,on=['STATION','slot'],validate='one_to_one')
assert (d.fog==d.y).all()
print(len(raw),len(d),d.slot.nunique(),d[['mask','low','mask3','low3','mask11','low11']].isna().sum())
d=d.dropna(subset=['mask3','low3','mask11','low11']).reset_index(drop=True)
d['md']=d.mask3-d.mask11
d['ld']=d.low3-d.low11
d['date']=d.slot.dt.date
print(len(d),d.y.sum(),d.STATION.nunique(),d.date.nunique(),d.slot.nunique())
if prefix:
    d=d[d.valid3.eq(1)&d.valid11.eq(1)].reset_index(drop=True)
    print("complete",len(d),d.y.sum(),d.STATION.nunique())
time=['season','h9','h18']
base=['mci','root']+time
local=['mask3','low3']
context=['md','ld']
models={'baseline':base,'mask_only':base+['mask3','md'],'local_sat':base+local,'joint_sat':base+local+context,'sat_time':time+local+context,'broad':base+['mask11','low11']}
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
for scope,groups in [('all',[('all',d)]),('fold',d.groupby(['year','box'])),('box',d.groupby('box')),('hour',d.groupby('hour'))]:
    for k,g in groups:
        for m in models:rows.append([scope,str(k),m,*metrics(g,m)])
r=pd.DataFrame(rows,columns='scope group model n fog auc ap brier rho mae_pp'.split())
r.to_csv(prefix+'results.csv',index=False,float_format='%.7f')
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
for m,c in [('joint_sat','baseline'),('mask_only','baseline'),('local_sat','baseline'),('joint_sat','broad'),('joint_sat','sat_time')]:
    diff=stats[m]-stats[c]
    res.append([m,c,roc_auc_score(d.y,d[m])-roc_auc_score(d.y,d[c]),*np.quantile(diff,[.025,.975])])
print(res)
pd.DataFrame(res,columns=['model','comparison','delta','lo','hi']).to_csv(prefix+'bootstrap.csv',index=False)
pairs=[]
for k,g in d.groupby(['slot',d.lat.mul(4).round(),d.lon.mul(4).round()]):
    if g.y.nunique()<2:continue
    for _,a in g[g.y==1].iterrows():
        for _,b in g[g.y==0].iterrows():
            pairs.append([k[0],a.STATION,b.STATION,a.z-b.z]+[.5+.5*np.sign(a[m]-b[m]) for m in models])
pairs=pd.DataFrame(pairs,columns=['slot','fog_sid','clear_sid','height_diff']+list(models))
print(pairs.to_string(index=False))
pairs.to_csv(prefix+'pairs.csv',index=False)
print(r[r.scope=='fold'].groupby('model').auc.mean())
print('valid',d.valid3.eq(1).mean(),d.valid11.eq(1).mean())
