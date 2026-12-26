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
    return S
s=iem_panel()
assert len(s)>10
s.to_csv(out/"sites.csv",index=False)
print(len(s))
