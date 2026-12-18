import pandas as pd,numpy as np
from scipy.special import ndtr
from sklearn.metrics import roc_auc_score,average_precision_score
x=pd.read_csv('offset_main10.csv.gz',dtype={'STATION':str}).merge(pd.read_csv('ir_input.csv.gz',dtype={'STATION':str}),on=['STATION','slot'],validate='one_to_one')
assert len(x)==9390
x['era']=ndtr((x.z-x.base10)/300)*ndtr((x.top10-x.z)/300)
rows=[]
for yr,d in x.groupby('year'):
 for sub,b in [('all',d),('day',d[d.night==0]),('night',d[d.night==1])]:
    a=b.dropna(subset=['overlap','warm','era'])
    for k in ['raw','era','overlap','warm','warmcontact']:
        rows.append([yr,sub,k,len(b),int(b.fog.sum()),len(a),int(a.fog.sum()),roc_auc_score(a.fog,a[k]),average_precision_score(a.fog,a[k])])
pd.DataFrame(rows,columns='year subset predictor total fog_total matched fog_matched AUC AP'.split()).to_csv('ir_contact.csv',index=False,float_format='%.6f')
import pandas as pd,numpy as np
def distance(a):
 lat,lon=np.deg2rad(a.lat.to_numpy()),np.deg2rad(a.lon.to_numpy())
 return 12742*np.arcsin(np.sqrt(np.sin((lat[:,None]-lat)/2)**2+np.cos(lat[:,None])*np.cos(lat)*np.sin((lon[:,None]-lon)/2)**2))
def geom(a):
 groups,g=np.unique(a.STATION,return_inverse=True)
 ss=a.drop_duplicates('STATION').set_index('STATION').loc[groups]
 reg=ss.region.values;z=ss.z.values
 H=(reg[:,None]==reg)
 P=H&(distance(ss)<=150)&(np.abs(z[:,None]-z)<=100)
 return g,ss,H,np.where(np.triu(P,1))
rows=[]
for year,d in x.groupby('year'):
 d=d.copy()
 d['era0']=d.era.fillna(0)
 g,ss,H,(i,j)=geom(d)
 avg=lambda v:np.bincount(g,weights=v)/np.bincount(g)
 y=avg(d.fog)
 for k in ['raw','era0']:
    v=avg(d[k])
    e=v-y
    a=d.pivot(index='STATION',columns='slot',values='fog').loc[ss.index].values
    p=d.pivot(index='STATION',columns='slot',values=k).loc[ss.index].values
    dy=np.nansum(a[i]-a[j],axis=1)
    dp=np.nansum(p[i]-p[j],axis=1)
    hits=(1+np.sign(dy*dp))/2
    from scipy.stats import spearmanr
    center=lambda z:z-H@z/H.sum(1)
    rows.append([year,k,len(d),roc_auc_score(d.fog,d[k]),average_precision_score(d.fog,d[k]),spearmanr(center(v),center(y))[0],sum(dy!=0),hits[dy!=0].sum()])
pd.DataFrame(rows,columns='year predictor n AUC AP within_rho pairs hits'.split()).to_csv('ir_all.csv',index=False,float_format='%.7f')
