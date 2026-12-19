from crest_eval import *
rows=[]
for n,r in enumerate(a.itertuples()):
 f=Path('vis/dry_'+r.id+'.csv')
 if not f.exists() or not r.valid:continue
 for target,file in [('all',Path('vis/'+r.id+'.csv')),('dry',f)]:
    b=pd.read_csv(file,parse_dates=['DATE']).set_index('DATE').reindex(times).vis
    ok=b.notna().to_numpy()
    pr=p[ok,n,0].mean()
    rows.append([r.id,r.type,target,int(ok.sum()),(b[ok]<1000).mean(),pr,pr*ratio**np.clip(-r.tpi/100,-1,1)])
d=pd.DataFrame(rows,columns='id type target slots obs raw reverse'.split())
d.to_csv('crest_matched.csv',index=False)
for t,g in d.groupby('target'):
 for q in [g,g[g.type=='summit']]:
    print(t,len(q),q.slots.sum(),q.slots.min(),q.obs.mean(),(q.raw-q.obs).abs().mean(),(q.reverse-q.obs).abs().mean())
ref=pd.read_csv('crest_dry.csv')
b=d[d.target=='dry'].merge(ref,on='id')
from scipy.stats import spearmanr
results=[]
for label,q in [('all',b),('summit',b[b.type=='summit'])]:
 for k in ['raw','reverse']:
    for y in ['obs','dry']:
        e=100*(q[k]-q[y])
        results.append([label,k,y,len(q),q.slots.sum(),q[k].mean()*100,q[y].mean()*100,e.abs().mean(),e.std(ddof=0),spearmanr(q[k],q[y])[0],int((abs(q.reverse-q[y])<abs(q.raw-q[y])).sum())])
pd.DataFrame(results,columns='subset model target sites slots pred obs MAE centeredRMSE rho reverse_better'.split()).to_csv('crest_dry_scores.csv',index=False,float_format='%.5f')
