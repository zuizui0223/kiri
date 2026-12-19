from pathlib import Path
import pandas as pd,numpy as np,json
from scipy.stats import spearmanr
out=Path('transfer')
out.mkdir(exist_ok=True)
beta=json.load(open('fixed30.json'))
rows=[]
for panel in ['original','expanded','broad']:
 files=sorted(Path(panel).rglob('pred.csv'))
 if not files:continue
 for path in files:
    d=pd.read_csv(path,dtype={'key':str})
    with np.load(path.parent/'transects.npz') as f:
        assert np.array_equal(d.key,f['keys'])
        h=f['height'][:,:,:334]
        d['relief10']=np.ptp(h,axis=(1,2))
    d['panel']=panel
    d['continent']=np.where(d.x<0,'NA','EA')
    assert np.allclose(d.adjusted,d.cif_day+sum(d[k]*v for k,v in beta.items()))
    if panel!='broad': assert d.strict.all()
    rows.append(d)
a=pd.concat(rows,ignore_index=True)
assert not a.duplicated(['panel','key']).any()
a['base']=a.cif_day-a.groupby(['panel','area']).cif_day.transform('mean')
a['fixed']=a.adjusted-a.groupby(['panel','area']).adjusted.transform('mean')
a['observed']=a.fog-a.groupby(['panel','area']).fog.transform('mean')
a.to_csv(out/'sites.csv',index=False)
scores=[]
for tag,b,target in [('main',a,'fog'),('humid',a,'humid'),('low',a,'low'),('mountain',a[a.relief10>=300],'fog'),('aligned',a[abs(a.difference)<=100],'fog'),('partial',a[a.below_lowest_level_share<1-1e-6],'fog')]:
 for (panel,continent,area),d in b.groupby(['panel','continent','area']):
    if len(d)<3:continue
    y=d[target]
    def metrics(p):
        return [100*(y-p).std(ddof=0),spearmanr(y,p).statistic if y.nunique()>1 else np.nan]
    scores.append([panel,tag,continent,area,len(d),d.n.sum(),int(d.strict.sum()),int((y>0).sum()),*metrics(d.cif_day),*metrics(d.adjusted)])
s=pd.DataFrame(scores,columns='panel test continent area n hours strict positive rmse0 rho0 rmse1 rho1'.split())
s['gain']=s.rmse0-s.rmse1
s['rankgain']=s.rho1-s.rho0
s['both']=(s.gain>0)&(s.rankgain>0)
s.to_csv(out/'scores.csv',index=False)
print(s[s.test=='main'].round(4).to_string(index=False))
r=s.groupby(['panel','test','continent']).agg(regions=('area','size'),n=('n','sum'),rankable=('rho0','count'),rmse0=('rmse0','mean'),rmse1=('rmse1','mean'),rho0=('rho0','mean'),rho1=('rho1','mean'),both=('both','sum'))
print(r.round(4))
r.to_csv(out/'summary.csv')
