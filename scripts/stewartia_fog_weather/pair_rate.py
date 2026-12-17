import itertools,sys,csv,numpy as np
from pathlib import Path
p=Path(sys.argv[1])
rows=list(csv.DictReader(open(p/'spatial_stations.csv')))
with open(p/'pairs.csv','w') as f:
 w=csv.writer(f);w.writerow('year subset sites pairs model concordance'.split())
 for yr in ['2020','2021','2022']:
    for name in ['all','high']:
        a=[v for v in rows if v['year']==yr and (name=='all' or float(v['elevation'])>=300)]
        pairs=[(i,j) for i,j in itertools.combinations(a,2) if abs(float(i['elevation'])-float(j['elevation']))<=150 and i['obs']!=j['obs']]
        for model in list(a[0])[6:]:
            ok=[np.sign((float(i['obs'])-float(j['obs']))*(float(i[model])-float(j[model]))) for i,j in pairs]
            w.writerow([yr,name,len(a),len(pairs),model,round(np.mean(ok)*.5+.5,5)])
