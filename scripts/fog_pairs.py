"""Explore pairs chosen on first-year fog share, tracking the same IDs."""
from itertools import combinations
from pathlib import Path
import pandas as pd

ROOT = Path('lee_obs/duration')


def compare(kind):
    x = pd.read_csv(ROOT/(kind+'.csv'),dtype={'station':str})
    x['low'] = x.repeats / x.fog
    x['high'] = 1-(x.fog_origins-x.repeats)/x.fog
    good = x[(x.known>=.9*8760)&(x.fog_origins>=20)&(x.fog_origins>=.9*x.fog)]
    w = good.pivot(index='station',columns='year',
                   values=['share','persistence','low','high']).dropna()
    rows = []
    for a,b in combinations(w.index,2):
        ratio = w['share'][2021][a]/w['share'][2021][b]
        if not 1/1.5 <= ratio <= 1.5:
            continue
        if w['persistence'][2021][a] < w['persistence'][2021][b]:
            a,b = b,a
        r = dict(first=a, second=b)
        for y in [2021,2023]:
            for key in ['share','persistence']:
                for i,s in enumerate([a,b]):
                    r[f'{key}_{i+1}_{y}'] = w[key][y][s]
            r[f'diff_{y}'] = w['persistence'][y][a]-w['persistence'][y][b]
            r[f'min_diff_{y}'] = w['low'][y][a]-w['high'][y][b]
        rows.append(r)
    p = pd.DataFrame(rows)
    print(kind,len(w),len(p))
    if rows:
        p.to_csv(ROOT/(kind+'_pairs.csv'),index=False,float_format='%.8f')
        print(p[['first','second','diff_2021','diff_2023','min_diff_2023']].round(3).to_string(index=False))
    z = good[good.station.isin(w.index)]
    print(z.groupby('year')[['known','fog','fog_origins','repeats','expected_pairs','eligible3','all3','eligible6','all6']].sum().to_string())
    print('observed above reference', (z.repeats>z.expected_pairs).sum(),len(z))
    print(w['persistence'].corr(method='spearman'))


if __name__=='__main__':
    for name in ['main','tight']:
        compare(name)
    # Conditional on the two complete groups in these data, keep all shared sites.
    import itertools
    import numpy as np
    tab = pd.read_csv(ROOT/'main_pairs.csv', dtype={'first':str,'second':str})
    ids = sorted(set(tab['first'])|set(tab['second']))
    groups = {s:frozenset([s]) for s in ids}
    for a,b in zip(tab['first'],tab['second']):
        for s in groups[a]|groups[b]:
            groups[s] = groups[a]|groups[b]
    blocks = sorted(sorted(v) for v in set(groups.values()))
    assert sum(len(v)*(len(v)-1)//2 for v in blocks)==len(tab)
    value = dict(zip(tab['first'],tab.persistence_1_2023))
    value.update(zip(tab['second'],tab.persistence_2_2023))
    edges = list(zip(tab['first'],tab['second']))
    def concordance(mapping):
        return sum(value[mapping[a]]>value[mapping[b]] for a,b in edges)
    observed = concordance(dict(zip(ids,ids)))
    scores = [concordance(dict(zip(sum(blocks,[]),sum(perm,()))))
              for perm in itertools.product(*(itertools.permutations(v) for v in blocks))]
    print(blocks, observed, len(scores), int(np.sum(np.array(scores)>=observed)))
