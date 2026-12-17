from multi_year import *
from pathlib import Path
import sys
p=Path(sys.argv[1])
rows=list(csv.DictReader(open(p/'spatial_stations.csv')))
lookup={v[-1]:s for s,v in R.items()}
assert len({r['site'] for r in rows})==len(rows)//3
with open(p/'persistence.csv','w') as f:
 w=csv.writer(f)
 w.writerow('year subset sites rho_prior_obs mae_prior_obs_pp rho_persistent_errors rho_lowvis mae_lowvis_pp'.split())
 for year in [2020,2021,2022]:
    for name in ['all','high','low']:
        a=[v for v in rows if int(v['year'])==year and (name=='all' or (float(v['elevation'])>=300)==(name=='high'))]
        ids=[lookup[v['site']] for v in a]
        obs=np.array([float(v['obs']) for v in a])
        prior=np.array([A[s].sum(0) for s in ids])
        before=prior[:,1]/prior[:,0]
        m=np.array([float(v['prior_ET']) for v in a])
        val=load(f'y{year}')
        lv=np.array([val[s][:,2].sum()/val[s][:,0].sum() for s in ids])
        l0=prior[:,2]/prior[:,0]
        w.writerow([year,name,len(ids),*np.round([spearmanr(obs,before).statistic,100*abs(obs-before).mean(),spearmanr(before-m,obs-m).statistic,spearmanr(lv,l0).statistic,100*abs(lv-l0).mean()],5)])
