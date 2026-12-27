"""Complete 2025 and test out-of-satellite-period 2026 with GHCNh original reports."""
import io,sys,requests,re
from concurrent.futures import ThreadPoolExecutor
import pandas as pd,numpy as np
from pathlib import Path
out=Path('out');out.mkdir(exist_ok=True)
base='https://www.ncei.noaa.gov/oa/global-historical-climatology-network/hourly/'
d=pd.concat([pd.read_csv(f'{c}/grid.csv').assign(country=c) for c in ['korea','china']])
idx=requests.get(base+'doc/ghcnh-station-list.txt',timeout=60);idx.raise_for_status()
stations={l.split()[0][-4:]:l.split()[0] for l in idx.text.splitlines() if len(l)>12 and l[2:7]=='I0000' and l[:2] in ['KS','CH','CN','KR']}
d['key']=d.station.map(stations)
print(d[['station','key']].to_string(index=False))
def one(r):
    try:
        u=base+f'access/by-station/GHCNh_{r.key}_por.psv'
        lines=[]
        with requests.get(u,timeout=120,stream=True) as res:
            res.raise_for_status()
            for j,line in enumerate(res.iter_lines(chunk_size=1024*512)):
                if not j or (line[0:11]==str(r.key).encode() and re.search(rb'\|202[56]-',line[:140])):lines.append(line)
        if len(lines)<=1:return
        a=pd.read_csv(io.BytesIO(b'\n'.join(lines)),sep='|',dtype=str,usecols=lambda x:x in ['DATE','REM','temperature_Report_Type','sky_condition','ceiling'] or re.match(r'sky_cover_layer_(baseht_)?[1-4])
        t=pd.to_datetime(a.DATE,utc=True)+pd.Timedelta(hours=9 if r.country=='korea' else 8)
        print(r.station,len(a),t.max(),a.columns.tolist(),a.tail(1).to_string(index=False)[-370:])
        a=a[t.dt.month.between(5,10)&t.dt.hour.isin([8,10,11,12,15])].copy()
        a.to_csv(out/f'{r.station}.csv.gz',index=False)
    except Exception as e:print(r.station,str(e)[:150])
k=int(sys.argv[1])
with ThreadPoolExecutor(2) as ex:
    tables=[v for v in ex.map(one,d[d.elev>=200].dropna(subset=['key']).iloc[k::4].itertuples()) if v is not None]
d.to_csv(out/f'lookup{k}.csv',index=False)
,x) is not None)
        t=pd.to_datetime(a.DATE,utc=True)+pd.Timedelta(hours=9 if r.country=='korea' else 8)
        rem=a.REM.fillna('').str.split(r'\b(?:RMK|BECMG|TEMPO|FCST|NOSIG)\b',regex=True).str[0]
        valid=rem.str.contains(r'\b(?:SKC|CLR|CAVOK|NSC|NCD|(?:FEW|SCT|BKN|OVC)\d{3})')&rem.str.contains(r.station)
        low=rem.str.extractall(r'\b(?:SCT|BKN|OVC)(\d{3})')[0].astype(float).mul(30.48).between(500,2000).groupby(level=0).any()
        slot=t.dt.round('h')
        b=pd.DataFrame(dict(station=r.station,slot=slot,truth=a.index.isin(low[low].index).astype(int),gap=(t-slot).abs().dt.total_seconds()))
        b=b[valid&slot.dt.month.between(5,10)&slot.dt.hour.isin([8,10,11,12,15])&(b.gap<=300)]
        print(r.station,len(b),b.slot.max())
        return b
    except Exception as e:print(r.station,str(e)[:150])
k=int(sys.argv[1])
with ThreadPoolExecutor(2) as ex:
    tables=[v for v in ex.map(one,d.dropna(subset=['key']).iloc[k::6].itertuples()) if v is not None]
pd.concat([pd.DataFrame(columns=['station','slot','truth','gap'])]+tables).to_csv(out/f'new{k}.csv.gz',index=False)
