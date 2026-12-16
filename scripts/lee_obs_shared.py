"""Repeat comparisons on the intersection of annual site lists, resampling by site."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scripts.lee_obs_rotation import summarize
from scripts.lee_obs_score import paired

def calculate(root):
    def pair(name):
        return [pd.read_csv(f/(name+'.csv'),dtype={'station':str}) for f in (root/'repeat2021',root)]
    a,b=pair('sites')
    assert not a.duplicated(['station','subset','target']).any()
    scores=a.merge(b,on=['station','target','subset'],suffixes=('_21','_23'),validate='1:1')
    assert np.allclose(scores.relief_m_21,scores.relief_m_23)
    out=[]
    for (target,subset),g in scores.groupby(['target','subset']):
        if subset not in ['all','relief300']:continue
        for metric in ['auc','brier']:
            for model in ['static','weather','profile','opposite']:
                delta=[]
                for year in ['21','23']:
                    delta.append(g[f'ordered_{metric}_{year}']-g[f'{model}_{metric}_{year}'])
                ok=delta[0].notna()&delta[1].notna()
                if not ok.any():continue
                first,last=[v[ok].to_numpy() for v in delta]
                out.append(dict(target=target,subset=subset,metric=metric,before=model,
                    mean21=first.mean(),mean23=last.mean(),both_positive=((first>0)&(last>0)).sum(),
                    both_negative=((first<0)&(last<0)).sum(),**paired((first+last)/2)))
    pd.DataFrame(out).to_csv(root/'common_skills.csv',index=False,float_format='%.9f')
    # Post hoc influence check: use the three largest static gains in 2023 in both years.
    pick=b.query('subset=="all" and target=="current"').copy()
    chosen=pick.loc[(pick.weather_brier-pick.static_brier).nlargest(3).index,'station'].tolist()
    influence=[]
    for year,v in zip([2021,2023],[a,b]):
        cur=v.query('subset=="all" and target=="current"')
        for subset,z in [('all',cur),('top3_2023',cur[cur.station.isin(chosen)]),
                         ('omit3_2023',cur[~cur.station.isin(chosen)])]:
            for model in ['static','ordered']:
                gain=cur.weather_brier-cur[model+'_brier']
                gain_sub=z.weather_brier-z[model+'_brier']
                influence.append(dict(year=year,subset=subset,model=model,sites=len(z),
                    stations_chosen='|'.join(chosen),improved=(gain_sub>0).sum(),
                    weather_brier=z.weather_brier.mean(),model_brier=z[model+'_brier'].mean(),
                    relative_gain_pct=100*gain_sub.sum()/z.weather_brier.sum(),
                    share_pct=100*gain_sub.sum()/gain.sum()))
    pd.DataFrame(influence).to_csv(root/'influence.csv',index=False,float_format='%.10f')
    u,v=pair('rotation_sites')
    q=u.merge(v,on=['station','match','distance_m'],suffixes=('_21','_23'),validate='1:1')
    q.to_csv(root/'common_rotations_by_site.csv',index=False,float_format='%.8f')
    rows=[]
    for (spec,d),x in q.groupby(['match','distance_m']):
        paired_sites=set(q[q.distance_m.eq(d)&q['match'].eq('weather')].station)
        for support,subset in [('annual_intersection',x),('weather_intersection',x[x.station.isin(paired_sites)]),
                               ('relief300',x[x.relief_m_21>=300])]:
            if subset.empty:continue
            ang=[subset[[f'offset_{j}_m_{y}' for j in range(16)]].to_numpy() for y in ['21','23']]
            # Draw a single offset per station, applied in both years.
            s,t=[r[:,0] for r in ang]
            rows.append(dict(match=spec,distance_m=d,support=support,mean21=s.mean(),
                mean23=t.mean(),positive_both=((s>0)&(t>0)).sum(),
                negative_both=((s<0)&(t<0)).sum(),**summarize((ang[0]+ang[1])/2,52341)))
    pd.DataFrame(rows).to_csv(root/'common_rotations.csv',index=False,float_format='%.8f')

if __name__=='__main__':
    calculate(Path(sys.argv[1]))
