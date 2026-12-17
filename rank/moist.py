import local
from local import data,augment,fit,haversine_distances,coord,np,pd
local.extra=['moist']
s=[data(src,k,augment) for src,k in [('regional',16618562655),('regionaltest',16620115927),('globaltest',16611130362)]]
old=pd.concat([pd.read_csv(f,dtype={'STATION':str}) for f in ['local.csv','reverse.csv']])
scores=[]
for a,b,name in [(0,1,'regionaltest'),(0,2,'globaltest'),(1,0,'reverse2024')]:
 train,test=s[a],s[b]
 dist=haversine_distances(coord(train),coord(test)).min(1)*6371
 pool=train[(dist>=100)&~train.STATION.isin(test.STATION)]
 te=fit(pool,test,'night',name)
 p=old[(old.panel==name)&(old.regime=='night')].set_index('STATION').loc[te.STATION].copy()
 np.testing.assert_allclose(p[['pair','local']],te[['pair','local']],atol=1e-7)
 p['cold']=te.moist.values
 p['both']=te.cold.values
 scores.append(p.reset_index())
pd.concat(scores).rename(columns={'cold':'moist','both':'mlp_moist'}).to_csv('moist.csv',index=False)
