from pathlib import Path
import pandas as pd,numpy as np
from hashlib import sha256
paths=sorted(Path('raw').glob('ferns-*.csv.gz'))+[Path('raw/vpd.npz'),Path('raw/ppt.npz')]+sorted(Path('raw').glob('Copernicus*.tif'))+[Path('../../Kiri_MCI_N30_N34.zip')]
with open('inputs.sha256','w') as f:
    for p in paths:
        h=sha256()
        with p.open('rb') as a:
            for chunk in iter(lambda:a.read(1024**2),b''): h.update(chunk)
        print(h.hexdigest(),p,sep='  ',file=f)
s=pd.read_csv('summary.csv')
m=pd.read_csv('months.csv')
d=pd.read_csv('raw/points.csv.gz')
q=pd.read_csv('raw/env.csv.gz')
hab=pd.concat([pd.read_csv('../traits/habitat.csv'),pd.read_csv('../substrate/extra.csv')])
a=q[~q.species.isin(hab.taxon)]
assert set(a.unit).isdisjoint(pd.read_csv('../season/env.csv.gz').unit)
assert not a.target.any() and not d.key.duplicated().any()
rows=[]
for area,b in a.groupby('region'):
    t=d[(d.region==area)&(d.species=='Hymenophyllum barbatum')]
    u=set(b.unit)
    rows.append([area,len(t),t.unit.nunique(),len(u),len(u&set(t.unit)),len(u&set(t[t.coordinateUncertaintyInMeters.notna()].unit)),len(u&set(t[t.year>2010].unit))])
    for _,r in s[s.region==area].iterrows():
        z=m[(m.region==area)&(m.scenario==r.scenario)]
        assert set(z.offset)==set(range(12)) and r.n==len(u) and r.cases==len(u&set(t.unit))
        assert np.isclose(z[z.offset==0].loss.iloc[0],r.loss_peak) and r['rank']==1+sum(z.loss<r.loss_peak)
        assert np.isclose(r.gain_pct,100*(1-r.loss_peak/r.loss_base),atol=1e-4)
c=pd.DataFrame(rows,columns='region target_records target_cells n cases cases_known cases_since2011'.split())
print(c)
c.to_csv('coverage.csv',index=False)
