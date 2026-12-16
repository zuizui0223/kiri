"""Extract fixed station geometry only from the archived Kiri reference tables."""
import csv
import gzip
import sys
from pathlib import Path

def prepare(early,late):
    dest=Path('lee_obs')
    dest.mkdir(exist_ok=True)
    all_sites=[]
    for filename,year,n in [(early,2019,48),(late,2023,180)]:
        with gzip.open(filename,'rt') as f:
            sites=[dict(station=v['STATION'],ghcn_id=v['GHCN_ID'],lat=v['LATITUDE'],lon=v['LONGITUDE'],
                        elevation_m=v['ELEVATION'],block=v['block'],year=year)
                   for v in csv.DictReader(f) if float(v['ELEVATION'])>=1500]
        assert len(sites)==n
        for field in ['station','ghcn_id','block']:
            assert len(set(s[field] for s in sites))==len(sites)
            assert not set(s[field] for s in sites)&set(s[field] for s in all_sites)
        all_sites.extend(sites)
        with (dest/f'plan_{year}.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(sites[0]),lineterminator='\n')
            w.writeheader()
            w.writerows(sites)

if __name__=='__main__':
    prepare(*sys.argv[1:])
