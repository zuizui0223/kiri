import csv
from statistics import mean
from pathlib import Path
p=Path(__file__).parent
rows=list(csv.DictReader(open(p/'mountains.csv')))
with open(p/'leave_one_out.csv','w') as f:
 w=csv.writer(f)
 w.writerow(['test','omitted','mae_change','rank_change','strict_change'])
 for test in ['forward','complete2026','partial2026']:
  for omit in ['none']+sorted(set(r['site'] for r in rows if r['test']==test)):
   def avg(m,k):return mean(float(r[k]) for r in rows if r['test']==test and r['site']!=omit and r['model']==m)
   w.writerow([test,omit,*[avg('first_year_choice',k)-avg('v12',k) for k in ['mae','rank_pct','strict_pct']]])
