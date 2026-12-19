import pandas as pd,numpy as np
from scipy.stats import spearmanr
d=pd.read_csv('crest_sites.csv',dtype={'id':str}).query('valid').copy()
d=d.merge(pd.read_csv('crest_dry.csv')[['id','dry']],on='id',how='left')
ratio=(d.uniform/d.raw).median()
d['terrain']=d.raw.mean()*ratio**(-d.tpi/100).clip(-1,1)
d['dem_only']=d.raw*ratio**((d.avg3-d.dem)/100).clip(-1,1)
out=[]
for label,x in [('all',d),('summit',d[d.type=='summit']),('Germany',d[d.region=='Germany']),('other',d[d.region!='Germany']),('dry_available',d.dropna(subset=['dry'])),('dry_summit',d[(d.type=='summit')&d.dry.notna()])]:
 for y in ['observed','dry'] if label.startswith('dry') else ['observed']:
    for key in ['raw','terrain','reverse','smooth','dem_only']:
        e=100*(x[key]-x[y])
        c=e-e.groupby(x.region).transform('mean')
        rho=spearmanr(x[key],x[y])[0] if x[key].nunique()>1 else np.nan
        out.append([label,y,key,len(x),x[y].mean()*100,x[key].mean()*100,abs(e).mean(),np.sqrt((c*c).mean()),rho])
pd.DataFrame(out,columns='subset target model n obs pred MAE withinRegionRMSE rho'.split()).to_csv('crest_checks.csv',index=False,float_format='%.5f')
print(d.groupby('type').known.sum(),d.known.sum())
