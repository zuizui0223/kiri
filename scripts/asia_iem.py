"""Independent report archive, same METAR eligibility, supplemental 2025/26."""
import io,sys,requests,pandas as pd
from pathlib import Path
out=Path('out');out.mkdir(exist_ok=True)
k=int(sys.argv[1])
d=pd.concat([pd.read_csv(f'{c}/grid.csv').assign(country=c) for c in ['korea','china']])
rows=[]
for r in d[d.elev>=200].iloc[k::4].itertuples():
    for y in [2025,2026]:
        try:
            p=dict(station=r.station,data='metar',year1=y,year2=y,month1=5,day1=1,month2=11,day2=1,tz='Etc/UTC',format='onlycomma',latlon='no',elev='no',report_type=[1,2])
            res=requests.get('https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py',params=p,timeout=85)
            res.raise_for_status()
            a=pd.read_csv(io.BytesIO(res.content),comment='#',dtype=str)
            if not len(a):print(r.station,y,'empty');continue
            assert a.station.eq(r.station).all()
            t=pd.to_datetime(a.valid,utc=True)+pd.Timedelta(hours=9 if r.country=='korea' else 8)
            rem=a.metar.fillna('').str.split(r'\b(?:RMK|BECMG|TEMPO|FCST|NOSIG)\b',regex=True).str[0]
            ok=rem.str.contains(r'\b(?:SKC|CLR|CAVOK|NSC|NCD|(?:FEW|SCT|BKN|OVC)\d{3})')
            low=rem.str.extractall(r'\b(?:SCT|BKN|OVC)(\d{3})')[0].astype(float).mul(30.48).between(500,2000).groupby(level=0).any()
            slot=t.dt.round('h')
            b=pd.DataFrame(dict(station=r.station,slot=slot,truth=a.index.isin(low[low].index).astype(int),gap=(t-slot).abs().dt.total_seconds()))
            b=b[ok&slot.dt.month.between(5,10)&slot.dt.hour.isin([8,10,11,12,15])&(b.gap<=300)]
            print(r.station,y,len(b));rows.append(b)
        except Exception as e: print(r.station,y,str(e)[:140])
rows.append(pd.DataFrame(columns=['station','slot','truth','gap']))
pd.concat(rows).to_csv(out/f'new{k}.csv.gz',index=False)
