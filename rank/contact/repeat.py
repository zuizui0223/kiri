from prepare import *
key=['STATION','year']
scores=read('probabilities.csv.gz')
sites=pd.read_csv('sites.csv',dtype={'STATION':str})
obs=pd.concat([read(f'obs/{i}.csv.gz') for i in [2023,2024]])
obs=obs[obs.STATION.isin(sites.STATION)].dropna(subset=['fog']).copy()
assert not obs.duplicated(['STATION','slot']).any()
obs['year']=obs.slot.dt.year
obs['month']=obs.slot.dt.month
obs['hour']=obs.slot.dt.hour
chk=obs.merge(d[['STATION','slot','y']],on=['STATION','slot'])
assert len(chk)==8166 and (chk.fog==chk.y).all()
obs=obs[~obs.slot.dt.date.isin(scores.slot.dt.date)]
obs['weight']=obs.hour.map({9:1,12:2,18:1})
same=obs.dropna(subset=['weight'])
def balance(o):
 a=o.groupby(key+['month','hour']).fog.mean().unstack(['month','hour'])
 print(a.shape,a.isna().sum().sum(),a.isna().sum(axis=1).max())
 w=np.array([({9:1,12:2,18:1}[h] if len(a.columns)==36 else 1) for m,h in a.columns])
 return a.mul(w).sum(axis=1,min_count=len(w))/w.sum()
s=sites.set_index(key).join(balance(same).rename('matched')).join(balance(obs).rename('daily')).join(same.groupby(key).fog.size().rename('known')).reset_index()
print(len(obs),len(same),same.fog.sum(),s.known.describe())
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
keep=s.groupby('STATION').matched.count()
s=s[s.STATION.isin(keep[keep==2].index)].copy()
s=s.merge(d.groupby(key)[['rh','lcl','speed','nd2','lift','up','mask3','low3','H','sd0','sd3','rel0','rel3']].mean().reset_index(),on=key,validate='1:1')
print(s.shape,s.daily.isna().sum())
features=['mci','rh','lcl','speed','nd2','lift','up','mask3','low3','H','sd0','sd3','rel0','rel3']
for (yr,b),t in s.groupby(['year','box']):
 a=s[(s.year!=yr)&(s.box!=b)]
 assert not set(t.STATION)&set(a.STATION)
 sc=StandardScaler().fit(a[features])
 X,T=[sc.transform(z[features]).clip(-4,4) for z in [a,t]]
 y=np.log(a.matched.values+.001)
 s.loc[t.index,'ridge']=Ridge(alpha=30).fit(X,y).predict(T)
 pred=[]
 for seed in range(12):
    model=MLPRegressor(hidden_layer_sizes=(8,4),activation='tanh',solver='lbfgs',max_iter=2000,alpha=3,random_state=seed)
    pred.append(model.fit(X,y-y.mean()).predict(T)+y.mean())
 s.loc[t.index,'direct']=np.mean(pred,axis=0)
s.to_csv('repeat_sites.csv',index=False)
