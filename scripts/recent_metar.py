import sys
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
    days=pd.to_datetime([f"{y}-{m:02d}-01" for y in [int(sys.argv[1])] for m in range(5,11)])
    def one(day):
        end=day+pd.offsets.MonthBegin(1)
        params=[("network","JP__ASOS"),*[("data",f) for f in ["metar","skyc1","skyc2","skyc3","skyc4","skyl1","skyl2","skyl3","skyl4","vsby","wxcodes"]],("year1",day.year),("month1",day.month),("day1",day.day),("year2",end.year),("month2",end.month),("day2",end.day),("tz","Etc/UTC"),("format","onlycomma"),("latlon","yes"),("elev","yes"),("missing","M"),("trace","T"),("direct","no"),("report_type",3),("report_type",4)]
        for host in (base,alt):
            try:
                rr=requests.get(host+"/cgi-bin/request/asos.py",params=params,timeout=100);rr.raise_for_status()
                a=pd.read_csv(io.StringIO(rr.text),comment="#",dtype=str)
                if not {"station","valid","vsby","skyc1","skyl1","wxcodes"}.issubset(a.columns):raise ValueError(str(list(a.columns)[:12]))
                a=a[a.station.isin(S.station)].copy();a["t"]=pd.to_datetime(a.valid,utc=True,errors="coerce");
                valid=pd.Series(False,index=a.index)
                middle=valid.copy();low=valid.copy(); ceiling=low.copy()
                for k in range(1,5):
                    h=pd.to_numeric(a.get(f"skyl{k}",pd.Series(np.nan,index=a.index)),errors="coerce")*.3048
                    cover=a.get(f"skyc{k}",pd.Series("",index=a.index))
                    valid |= cover.isin(["SKC","CLR","NSC","NCD"])|(cover.isin(["FEW","SCT","BKN","OVC"])&h.notna())
                    middle |= cover.isin(["SCT","BKN","OVC"])&h.between(500,2000)
                    low |= cover.isin(["SCT","BKN","OVC"])&h.between(0,2000)
                    ceiling |= cover.isin(["BKN","OVC"])&h.between(0,2000)
                valid |= a.metar.str.contains(r"\b(?:CAVOK|SKC|NSC|NCD)\b",na=False)
                a["middle"]=middle.astype(int);a["low"]=low.astype(int);a["ceiling"]=ceiling.astype(int)
                a=a[valid].dropna(subset=["t"])
                print(day,len(a),flush=True)
                return a[["station","t","low","ceiling","middle"]]
            except Exception as e: print("retry",day,repr(e),flush=True)
        raise ValueError(day)
    with ThreadPoolExecutor(2) as ex: q=list(ex.map(one,days))
    return S,pd.concat(q,ignore_index=True)
s,a=iem_panel()
s.to_csv(out/"sites.csv",index=False)
assert a.t.dt.month.nunique()==6
a.to_csv(out/f"metar-{sys.argv[1]}.csv.gz",index=False)
print(len(s),len(a))
