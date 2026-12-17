from learn import *
from stations import mesh
from collections import Counter,defaultdict
import features
rows=list(csv.DictReader(open('private_stewartia.csv',encoding='utf-8-sig')))
assert open('choice.txt').read().strip()=='trees'
m,sd,trees,*_=fit(load('y2012'))
D=defaultdict(list)
for r in rows:
 if not (r['decimalLongitude'] and r['decimalLatitude'] and r['countryCode']=='JP'):continue
 k=mesh(float(r['decimalLongitude']),float(r['decimalLatitude']))
 a=features.features(k)
 if a is None:continue
 p=trees.predict(((a-m)/sd).clip(-4,4)).clip(1e-5,1-1e-5)
 D[r['species']].append((k,np.average(p,weights=np.tile([31,28,31,30,31,30,31,31,30,31,30,31],2))))
with open('coverage.csv','w') as f:
 w=csv.writer(f);w.writerow('species global_rows JP_rows JP_coordinates matched_rows unique_mesh median_predicted_report_rate'.split())
 for t in sorted(set(r['species'] for r in rows)):
    a=[r for r in rows if r['species']==t]
    b=[r for r in a if r['countryCode']=='JP']
    u=dict(D[t])
    w.writerow([t,len(a),len(b),sum(bool(r['decimalLongitude'] and r['decimalLatitude']) for r in b),len(D[t]),len(u),np.median(list(u.values())) if u else ''])
