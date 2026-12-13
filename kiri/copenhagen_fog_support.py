"""Public event-archive and historical station support; no abundance fit."""
import io, pathlib, zipfile
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from kiri.fog_climate_contrast import distance
from kiri.satellite_metrics import solar_elevation

LAT,LON=55.702512,12.558956
YEARS=range(1993,2009)
FOCUS=("Orthosia cerasi","Tyria jacobaeae")
NS={"d":"http://rs.tdwg.org/dwc/text/"}

def dwca_tables(blob):
    """Use meta.xml term/index mappings rather than guess CSV columns."""
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        if sum(x.file_size for x in z.infolist())>100*1024**2:raise ValueError("unpacked archive cap")
        meta=ET.fromstring(z.read("meta.xml"))
        tables={}
        for el in meta:
            kind=el.tag.split("}")[-1]
            if kind not in ("core","extension"):continue
            typ=el.attrib.get("rowType","").split("/")[-1]
            if typ not in ("Event","Occurrence"):continue
            if typ in tables:raise ValueError("multiple tables of same type")
            loc=el.find("d:files/d:location",NS)
            if loc is None:raise ValueError("missing archive member")
            names={}
            for k in el:
                tag=k.tag.split("}")[-1]
                if tag=="field" and "index" in k.attrib:
                    idx=int(k.attrib["index"])
                    name=k.attrib["term"].split("/")[-1]
                elif tag in ("id","coreid"):
                    idx=int(k.attrib["index"]);name="_id" if tag=="id" else "_coreid"
                else:continue
                if idx in names:
                    if tag=="field":continue
                names[idx]=name
            sep=el.attrib.get("fieldsTerminatedBy",r"\t").replace(r"\t","\t")
            quote=el.attrib.get("fieldsEnclosedBy","")
            if len(sep)!=1 or quote not in ('','"'):raise ValueError("unsupported archive dialect")
            import csv
            t=pd.read_csv(io.BytesIO(z.read(loc.text)),sep=sep,encoding=el.attrib.get("encoding","UTF-8"),
                header=None,skiprows=int(el.attrib.get("ignoreHeaderLines","0")),dtype=str,keep_default_na=False,
                quoting=csv.QUOTE_MINIMAL if quote else csv.QUOTE_NONE)
            if not set(names)<=set(t.columns):raise ValueError("invalid meta field index")
            t=t[list(names)].rename(columns=names)
            if t.columns.duplicated().any():raise ValueError("duplicate semantic field")
            tables[typ]=t
    if set(tables)!={"Event","Occurrence"}:raise ValueError("expected Event and Occurrence archive")
    return tables

def event_intervals(events):
    if "_id" not in events or "eventDate" not in events:raise ValueError("event fields")
    if events._id.eq("").any() or events._id.duplicated().any():raise ValueError("invalid event IDs")
    p=events.eventDate.str.extract(r"^(\d{4}-\d{2}-\d{2})/(\d{4}-\d{2}-\d{2})$")
    a=pd.to_datetime(p[0],format="%Y-%m-%d",errors="coerce");b=pd.to_datetime(p[1],format="%Y-%m-%d",errors="coerce")
    d=events[["_id","eventDate"]].copy()
    d["start"]=a;d["end"]=b;d["span_days"]=(b-a).dt.days
    d["valid_interval"]=d.span_days.between(2,31)&a.dt.year.isin(YEARS)&a.dt.year.eq(b.dt.year)
    # Interior dates only: avoid assigning boundary nights without verified
    # start/end convention. Not a claim that every interior night was sampled.
    return d

def select_history(h):
    q=h.copy()
    need={"USAF","WBAN","LAT","LON","BEGIN","END","ELEV(M)"}
    if not need<=set(q):raise ValueError("station history fields")
    q["station"]=q.USAF.str.zfill(6)+q.WBAN.str.zfill(5)
    for k in ("LAT","LON","BEGIN","END","ELEV(M)"):q[k]=pd.to_numeric(q[k],errors="coerce")
    q=q[q.LAT.between(55.3,56.1)&q.LON.between(11.9,13.2)&q["ELEV(M)"].between(-100,2000)&q.BEGIN.le(20081130)&q.END.ge(19930401)].copy()
    q["km"]=[distance(LAT,LON,a,b) for a,b in zip(q.LAT,q.LON)]
    q=q[q.km.le(20)].copy()
    rows=[]
    for s,g in q.groupby("station"):
        if not g[["LAT","LON","ELEV(M)"]].notna().all(axis=None):continue
        if (g[["LAT","LON","ELEV(M)"]].max()-g[["LAT","LON","ELEV(M)"]].min()).gt([.02,.02,50]).any():continue
        r=g.sort_values("BEGIN").iloc[0]
        years=[y for y in YEARS if ((g.BEGIN<=int(f"{y}0401"))&(g.END>=int(f"{y}1130"))).any()]
        if years:
            rows.append(dict(station=s,lat=float(r.LAT),lon=float(r.LON),elevation=float(r["ELEV(M)"]),distance_km=float(r.km),
                years=years,scope="primary_10km" if r.km<=10 else "sensitivity_20km"))
    if len(rows)>15:raise ValueError("historic station cap")
    return sorted(rows,key=lambda x:(x["distance_km"],x["station"]))

def fog_support(events,weather,site):
    """Weather support per event on strict interior local calendar dates.
    All nominal UTC night hours <=-5 deg at trap AND station.
    Date labels use local civil noon boundary to group overnight reports.
    No inferred trap operation, no response fit.
    """
    out=[]
    for r in events[events.valid_interval].itertuples(index=False,name=None):
        _,_,a,b,_,_=r
        year=int(a.year)
        if year not in weather:continue
        full=pd.date_range(f"{year}-01-01",f"{year+1}-01-01",freq="h",inclusive="left",tz="UTC")
        local=(full.tz_convert("Europe/Copenhagen").tz_localize(None)-pd.Timedelta(hours=12)).normalize()
        night=(solar_elevation(full,LON,LAT)<=-5)&(solar_elevation(full,site["lon"],site["lat"])<=-5)
        mask=(local>a)&(local<b)&np.asarray(night)
        y=weather[year].reindex(full)
        ok=mask&y.notna().to_numpy()
        n=int(mask.sum());k=int(ok.sum());fog=int(y[ok].eq(1).sum())
        # Require at least 80% known overall and each planned interior night.
        daily=pd.DataFrame({"date":local[mask],"known":ok[mask]}).groupby("date").known.mean()
        gate=bool(n and k/n>=.8 and len(daily) and daily.min()>=.75)
        out.append(dict(event_key=r[0],year=year,planned=n,known=k,positive=fog,
            supported=gate,rate=fog/k if gate else None))
    return pd.DataFrame(out,columns=["event_key","year","planned","known","positive","supported","rate"])
