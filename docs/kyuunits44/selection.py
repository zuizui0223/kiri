"""Post hoc diagnostics. Only the first year enters each site decision."""
import csv
from pathlib import Path
from statistics import mean
root=Path(__file__).parent
def read(name):
    with open(root/name) as f:return list(csv.DictReader(f))
scores=read('scores.csv')
tests=read('mountains.csv')
f=lambda x,k:float(x[k])
with open(root/'selection.csv','w') as out:
    w=csv.writer(out)
    w.writerow(['rule','test','site','model','mae','bias','rank_pct','strict_pct','dem_pct'])
    for rule in ['mae_rank','also_bias']:
        choice={}
        for site in sorted({x['site'] for x in scores}):
            rows=[x for x in scores if x['site']==site and x['year'].isdigit()]
            first=min(x['year'] for x in rows)
            rows=[x for x in rows if x['year']==first]
            b=next(x for x in rows if x['model']=='v12')
            good=[x for x in rows if f(x,'mae')<f(b,'mae') and f(x,'rank_pct')>f(b,'rank_pct') and (rule=='mae_rank' or abs(f(x,'bias'))<=abs(f(b,'bias')))]
            choice[site]=min(good or [b],key=lambda x:f(x,'mae'))['model']
        print(rule,choice)
        for tag in ['forward','complete2026','partial2026']:
            rows=[x for x in tests if x['test']==tag and choice[x['site']]==x['model']]
            metrics=['mae','bias','rank_pct','strict_pct','dem_pct']
            for x in rows:w.writerow([rule,tag,x['site'],x['model'],*[x[k] for k in metrics]])
            avg=[mean(f(x,k) for x in rows) for k in metrics]
            w.writerow([rule,tag,'average','selected',*avg])
            print(tag,*map(lambda x:round(x,3),avg))
