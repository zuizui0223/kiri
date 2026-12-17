from multi_year import *
from era_inputs import common
with open('station_rates.csv','w') as f:
 w=csv.writer(f)
 w.writerow('station_id name lon lat elevation_m reference_years valid_reports fog_reports smoothed_fraction'.split())
 for s in common:
    n,k,_=A[s].sum(0)
    w.writerow([s,R[s][-1],*R[s][:3],'+'.join(str(y) for y in [2012,2016,2019] if s in load('y'+str(y))),n,k,(k+.5)/(n+1)])
