import json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import expit
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score,average_precision_score
f=Path('locked.json').read_bytes()
assert hashlib.sha256(f).hexdigest()=='9a90b1bf5bd884bc23a91664b5f9507290cc5b8e83bee27cda01393d4e6bfe25'
lock=json.loads(f)
models=lock['models']
d=pd.read_csv('panel.csv.gz',dtype={'STATION':str},parse_dates=['slot'])
assert set(d.STATION).isdisjoint(lock['stations'])
assert not d.duplicated(['STATION','slot']).any()
d['date']=d.slot.dt.date
d['season']=np.cos((d.slot.dt.month-7)*np.pi/6)
d['h9']=(d.slot.dt.hour==9).astype(int)
d['h18']=(d.slot.dt.hour==18).astype(int)
d['root']=np.sqrt(d.mci.clip(lower=0))
for a in ['moist','dry','up','down']:
    for b in ['up','down','lift']:
        d[a+b]=d[a]*d[b]
for name,s in models.items():
    x=(d[s['cols']].to_numpy()-s['mean'])/s['scale']
    d[name]=expit(x@np.array(s['coef'])+s['intercept'])
d=d.dropna(subset=['fog',*models]).reset_index(drop=True)
assert np.isfinite(d[list(models)]).all().all()
d['align']=(d.z-d.dem).abs()<=100
d['rugged']=d.relief>=500
d['stable']=(d.H>=100)&(d.nm2>0)&(d.speed>=1)
d['flip']=d.stable&(d.dry<.5)&(d.moist>=.5)
d.to_csv('predictions.csv.gz',index=False)
print(d.groupby('region').agg({'STATION':'nunique','fog':['size','sum'],'align':'mean','rugged':'mean','flip':'sum','below':'mean'}).to_string())
scores=[];intervals=[]
def calc(label,x,boot=False):
    if x.fog.nunique()<2:return
    freq=x.groupby(['STATION','year'])[['fog',*models]].mean()
    auc={}
    for m in models:
        auc[m]=roc_auc_score(x.fog,x[m])
        scores.append([label,m,x.STATION.nunique(),x.date.nunique(),len(x),int(x.fog.sum()),auc[m],average_precision_score(x.fog,x[m]),np.mean((x.fog-x[m])**2),100*x[m].mean(),100*(freq[m]-freq.fog).abs().mean(),spearmanr(freq.fog,freq[m]).statistic])
    if not boot:return
    for k in ['STATION','date']:
        rng=np.random.default_rng(817)
        ids,n=pd.factorize(x[k])
        a=ids[x.fog==1];b=ids[x.fog==0]
        w=rng.multinomial(len(n),np.ones(len(n))/len(n),size=5000).astype(float)
        den=(w@np.bincount(a,minlength=len(n)))*(w@np.bincount(b,minlength=len(n)))
        valid=den>0
        index=(a[:,None]*len(n)+b).ravel()
        samples={}
        for m in ['h_pair','baseline','p_nogate','p_dry','humidity','p_down']:
            diff=x.loc[x.fog==1,m].values[:,None]-x.loc[x.fog==0,m].values
            cross=np.bincount(index,weights=.5+.5*np.sign(diff.ravel()),minlength=len(n)**2).reshape(len(n),len(n))
            assert np.isclose(cross.sum()/diff.size,auc[m])
            samples[m]=np.einsum('ij,ij->i',w@cross,w)[valid]/den[valid]
        for m in list(samples)[1:]:
            intervals.append([label,k,m,auc['h_pair']-auc[m],*np.quantile(samples['h_pair']-samples[m],[.025,.975]),valid.sum()])
calc('all',d,True)
for k,x in d.groupby('region'):
    calc(k,x,True)
    calc(k+'_rugged',x[x.rugged])
    calc('omit_'+k,d[d.region!=k])
for y,x in d.groupby('year'):calc(str(y),x)
for k,mask in [('align',d['align']),('rugged',d.rugged),('both',d.rugged&d['align']),('stable',d.stable),('high',d.z>=1000)]:
    calc(k,d[mask],True)
top=d.groupby('STATION').fog.sum().idxmax()
calc('omit_top_fog_site',d[d.STATION!=top])
pd.DataFrame(scores,columns='group model stations dates n fog auc ap brier mean_pct mae_pp rho'.split()).to_csv('scores.csv',index=False,float_format='%.7f')
pd.DataFrame(intervals,columns='group resample comparison delta lo hi reps'.split()).to_csv('intervals.csv',index=False,float_format='%.7f')
d.groupby('region').agg(stations=('STATION','nunique'),n=('fog','size'),fog=('fog','sum'),aligned=('align','sum'),rugged=('rugged','sum'),stable=('stable','sum'),switch=('flip','sum'),below=('below','mean')).to_csv('support.csv')
