import pandas as pd,numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from scipy.stats import spearmanr
s=pd.read_csv('repeat_sites.csv',dtype={'STATION':str})
e=pd.read_csv('probabilities.csv.gz',dtype={'STATION':str}).groupby(['STATION','year']).z.median()
s=s.join(e,on=['STATION','year'])
met=['mci','rh','lcl','speed','nd2']
terr=['H','sd0','sd3','rel0','rel3']
sat=['up','mask3','low3']
sets={'height':['z'],'terrain':terr,'met':met,'land':met+['lift']+terr,'full':met+['lift']+terr+sat,'noMCI':met[1:]+['lift']+terr+sat}
for name,f in sets.items():
 for (yr,box),t in s.groupby(['year','box']):
    a=s[(s.year!=yr)&(s.box!=box)]
    sc=StandardScaler().fit(a[f])
    X,T=[sc.transform(z[f]).clip(-4,4) for z in (a,t)]
    s.loc[t.index,name]=Ridge(alpha=30).fit(X,np.log(a.matched.values+.001)).predict(T)
np.testing.assert_allclose(s.full,s.ridge)
rows=[]
for model in ['mci','direct']+list(sets):
 r={'model':model}
 for year,g in s.groupby('year'):
    r[str(year)]=spearmanr(g.matched,g[model]).statistic
    r[str(year)+'_min_omit']=min(spearmanr(h.matched,h[model]).statistic for h in [g[g.box!=k] for k in range(4)])
 acc=[]
 for _,g in s.groupby(['year','box']):
    y=g.matched.values;p=g[model].values
    i,j=np.where(y[:,None]>y)
    acc.extend(.5+.5*np.sign(p[i]-p[j]))
 r['within']=np.mean(acc)
 rows.append(r)
print(pd.DataFrame(rows).round(3))
pd.DataFrame(rows).to_csv('ablation.csv',index=False)
