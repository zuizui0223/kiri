import io,time,requests,numpy as np,pandas as pd
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
out=Path("obs");out.mkdir(exist_ok=True)
def iem_panel():
    """Independent source transport for METAR cloud-ceiling height and visibility; not new airport sites by definition."""
    base="https://mesonet.agron.iastate.edu"
    alt="https://iem.weather.im"
    features=None
    for host in (base,alt):
        try:
            r=requests.get(host+"/geojson/network/JP__ASOS.geojson",timeout=45);r.raise_for_status()
            features=r.json()["features"];break
        except Exception as e: print("IEM_META_FAIL",host,str(e)[:120],flush=True)
    if not features:
        print("IEM metadata unavailable; cannot certify location",flush=True);return pd.DataFrame(),pd.DataFrame()
    rows=[]
    for x in features:
        p=x["properties"];coords=x["geometry"]["coordinates"]
        sid=str(p.get("sid",x.get("id",""))).strip()
        if not sid:continue
        rows.append(dict(sid="IEM:"+sid,station=sid,name=p.get("sname",p.get("name","")),lat=coords[1],lon=coords[0],elev=p.get("elevation",p.get("elev",np.nan))))
    S=pd.DataFrame(rows);S.elev=pd.to_numeric(S.elev,errors="coerce")
    S=S[S.lat.between(24,46)&S.lon.between(122,147)].dropna(subset=["elev"]).drop_duplicates("sid")
    days=pd.date_range('2026-05-01','2026-10-01',freq='MS')
    def one(day):
        end=day+pd.offsets.MonthBegin(1)
        params=[("network","JP__ASOS"),*[("data",f) for f in ["metar","skyc1","skyc2","skyc3","skyc4","skyl1","skyl2","skyl3","skyl4","vsby","wxcodes"]],("year1",day.year),("month1",day.month),("day1",day.day),("year2",end.year),("month2",end.month),("day2",end.day),("tz","Etc/UTC"),("format","onlycomma"),("latlon","yes"),("elev","yes"),("missing","M"),("trace","T"),("direct","no"),("report_type",3)]
        for host in (base,alt):
            try:
                rr=requests.get(host+"/cgi-bin/request/asos.py",params=params,timeout=100);rr.raise_for_status()
                a=pd.read_csv(io.StringIO(rr.text),comment="#",dtype=str)
                if not {"station","valid","vsby","skyc1","skyl1","wxcodes"}.issubset(a.columns):raise ValueError(str(list(a.columns)[:12]))
                a=a[a.station.isin(S.station)].copy();a["t"]=pd.to_datetime(a.valid,utc=True,errors="coerce");
                a=a[a.t.dt.hour.isin([0,6]) & (a.t.dt.minute==0)].copy()
                if a.empty:raise ValueError("empty")
                print(day,len(a),flush=True)
                return a
            except Exception as e:print(day,str(e)[:100],flush=True)
        return None
    with ThreadPoolExecutor(2) as pool: frames=list(pool.map(one,days))
    S.to_csv(out/'meta.csv',index=False)
    pd.concat(frames).to_csv(out/'data.csv.gz',index=False)
    assert all(x is not None for x in frames)
iem_panel()
