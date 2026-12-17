from local import pd,np,augment,data
from scipy.stats import spearmanr
rows=[]
for src,k,name in [('regional',16618562655,'reverse2024'),('regionaltest',16620115927,'regionaltest'),('globaltest',16611130362,'globaltest')]:
 d=data(src,k,augment)
 for reg,g in d.groupby('regime'):
    for c in ['stable','moist','near','far','wet_near','wet_far','ELEVATION','surface_rh_water','wind10_ms','stability_proxy_K']:
        v=g.dropna(subset=[c])
        rows.append([name,reg,c,len(v),v[c].median(),spearmanr(v[c],v.obs).statistic])
pd.DataFrame(rows,columns=['panel','regime','feature','n','median','rho']).to_csv('diagnostics.csv',index=False,float_format='%.5f')
