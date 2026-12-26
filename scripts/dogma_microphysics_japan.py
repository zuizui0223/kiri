"""Fixed Japan daytime pilot. Source schema and failures are explicit; unresolved is NaN."""
import argparse, io, json, re, tarfile, hashlib, os
from datetime import datetime, timezone
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, requests, fsspec, h5py
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score, cohen_kappa_score

OUT=Path("dogout"); B="noaa-nesdis-n20-pds"
START=os.getenv("KIRI_SAMPLE_START","2026-09-25"); END=os.getenv("KIRI_SAMPLE_END","2026-12-26")
def sample_days():
    days=pd.date_range(START,END)
    if os.getenv("KIRI_SAMPLE_START"):return days[days.dayofweek==0]
    return days[(days.dayofweek.isin([0,3]))|(days>=pd.Timestamp("2026-12-21"))]
PRODS=("CloudMask","CloudDCOMP","CloudHeight","CloudBase")
def xyz(a,o):
    a,o=np.radians(a),np.radians(o)
    return np.stack([np.cos(a)*np.cos(o),np.cos(a)*np.sin(o),np.sin(a)],axis=-1)
def micro(tau,r,cth,f=.6,gamma=2e-6):
    # radiative LWP in kg/m2; r in micrometres
    return cth-np.sqrt(2*(2/3)*1000*(r*1e-6)*tau/(f*gamma))
def hinge(z,tau):
    z,tau=np.asarray(z),np.asarray(tau)
    if len(z)<30 or np.ptp(z)<300: return np.nan
    sst=np.sum((tau-tau.mean())**2)
    if sst<=0: return np.nan
    best=(np.inf,np.nan)
    for b in np.unique(np.quantile(z,np.linspace(.15,.85,15))):
        x=np.maximum(z-b,0); hi=z>b
        if hi.sum()<10 or (~hi).sum()<10 or np.std(x)==0: continue
        slope=np.dot(x-x.mean(),tau-tau.mean())/np.sum((x-x.mean())**2)
        if slope>=0 or np.std(tau[hi])==0 or spearmanr(z[hi],tau[hi]).statistic>-.35: continue
        pred=tau.mean()+slope*(x-x.mean()); sse=np.sum((tau-pred)**2)
        if sse<best[0]: best=(sse,b)
    return float(best[1]) if best[0]<=.8*sst else np.nan
def test():
    z=np.linspace(0,1800,151); tau=20-.01*np.maximum(z-700,0)
    assert abs(hinge(z,tau)-700)<90
    assert np.isnan(hinge(z,8+.006*z))
    assert np.isnan(hinge(z,np.ones(len(z))))
    assert abs(micro(15,12,1500)-(1500-np.sqrt(200000)))<1e-6
    assert micro(20,12,1800)<micro(10,12,1800)<1800
    assert micro(10,12,1800,.3)<micro(10,12,1800,.6)
    print("PASS synthetic hinge, microphysics monotonicity")
def ls(p,day):
    import xml.etree.ElementTree as E
    pref=f"VIIRS-JRR-{p}/{day:%Y/%m/%d}/"; tok=None; keys=[]
    while True:
        r=requests.get(f"https://{B}.s3.amazonaws.com/",params={"list-type":2,"prefix":pref,**({"continuation-token":tok} if tok else {})},timeout=90);r.raise_for_status()
        x=E.fromstring(r.content)
        keys.extend(y.text for y in x.findall(".//{*}Key"))
        tok=x.findtext(".//{*}NextContinuationToken")
        if not tok: break
    d={}
    for k in keys:
        m=re.search(r"_s(\d{15})_e(\d{15})",k)
        if m and 3<=int(m[1][8:10])<=5: d[m.group(0)]=k
    return d
def url(k): return f"https://{B}.s3.amazonaws.com/{k}"
def get(k):
    r=requests.get(url(k),timeout=150);r.raise_for_status();return h5py.File(io.BytesIO(r.content),"r")
def attrs(d):
    return {k:str(v) for k,v in d.attrs.items()}
def field(f, names, contains=(), optional=False):
    for name in names:
        if name in f and f[name].ndim==2: return f[name]
    match=[]
    for name,d in f.items():
        if not isinstance(d,h5py.Dataset) or d.ndim!=2: continue
        ln=str(d.attrs.get("long_name","")).lower()
        if all(w in ln for w in contains) and not any(w in ln for w in ("uncertainty","quality","error","minimum","maximum","flag","bias")): match.append(name)
    if contains and len(match)==1: return f[match[0]]
    if optional: return None
    raise ValueError(f"missing/ambiguous {names} match={match}; schema={list(f.keys())}")
def arr(d):
    a=d[:].astype("float32")
    for k in ("_FillValue","missing_value"):
        if k in d.attrs:
            for v in np.ravel(d.attrs[k]): a[a==v]=np.nan
    a=a*float(np.ravel(d.attrs.get("scale_factor",1))[0])+float(np.ravel(d.attrs.get("add_offset",0))[0])
    return a
def unit(d,allowed):
    u=str(d.attrs.get("units","")).lower()
    if not any(x in u for x in allowed): raise ValueError(f"unknown units {d.name}: {u}")
def corners(k):
    try:
        with fsspec.open(url(k),"rb",block_size=65536) as h, h5py.File(h) as f:
            a=[float(np.ravel(f.attrs[f"geospatial_{s}_scanline_{e}_fov_lat"])[0]) for s in ("first","last") for e in ("first","last")]
            o=[float(np.ravel(f.attrs[f"geospatial_{s}_scanline_{e}_fov_lon"])[0]) for s in ("first","last") for e in ("first","last")]
        return min(a)<46.5 and max(a)>27 and min(o)<148 and max(o)>122 and max(o)-min(o)<180
    except Exception as e: print("CORNER_FAIL",k,str(e)[:100],flush=True);return False
def station_meta():
    from mountain_truth import isd_stations
    s=isd_stations()
    return s[(s.ctry=="JA")&s.lat.between(24,46)&s.lon.between(122,147)&s.elev.ge(0)].dropna(subset=["lat","lon","elev"]).reset_index(drop=True)
def read_station(s):
    from mountain_truth import GH, get as req
    a=None
    for u in [GH.format(y=2026,sid=s),f"https://www.ncei.noaa.gov/data/global-hourly/access/2026/{s}.csv"]:
        try:
            r=req(u,tries=2,sleep=0)
            if r is None:continue
            v=pd.read_csv(io.StringIO(r.text),dtype=str,low_memory=False)
            if not {"DATE","VIS"}.issubset(v.columns):
                print("NOAA_SCHEMA_REJECT",s,u,list(v.columns)[:5],flush=True);continue
            a=v;break
        except (pd.errors.ParserError,pd.errors.EmptyDataError,ValueError) as e:
            print("NOAA_NON_CSV",s,u,str(e)[:100],flush=True)
    if a is None:return pd.DataFrame()
    a["t"]=pd.to_datetime(a.DATE,utc=True,errors="coerce")
    a=a[a.t.between(START,str((pd.Timestamp(END)+pd.Timedelta(days=1)).date()))].copy()
    if not len(a): return pd.DataFrame()
    def col(c):return a[c].fillna("") if c in a else pd.Series("",index=a.index)
    vis=col("VIS").str.split(","); v=pd.to_numeric(vis.str[0],errors="coerce")
    valid=(v<999999)&vis.str[1].isin(["0","1","4","5","9"])
    mw=col("MW1").str.split(","); aw=col("AW1").str.split(",")
    fog=(pd.to_numeric(mw.str[0],errors="coerce").between(41,49)&mw.str[1].isin(["0","1","4","5","9"]))|(pd.to_numeric(aw.str[0],errors="coerce").between(30,35)&aw.str[1].isin(["0","1","4","5","9"]))
    y=np.where(valid&(v<1000)&fog,1.,np.where(valid&(v>=1000)&~fog,0.,np.nan))
    layer=[]
    for n in range(1,7):
        g=col(f"GA{n}").str.split(","); h=pd.to_numeric(g.str[2],errors="coerce")
        ok=g.str[0].isin(["07","08"])&g.str[1].isin(["0","1","4","5","9"])&g.str[3].isin(["0","1","4","5","9"])&h.between(0,10000)
        layer.append(h.where(ok))
    cb=pd.concat(layer,axis=1).min(axis=1).where(col("REPORT_TYPE").isin(["FM-15","FM-16"]))
    return pd.DataFrame(dict(sid=s,t=a.t,vis=v.where(valid),fog=y,cbh_agl=cb,report=col("REPORT_TYPE"))).dropna(subset=["t"])
def jma_fallback():
    """Official hourly tables: visibility and explicitly reported fog, no cloud-base imputation."""
    from mountain_truth import ETRN,get,parse_viewpoints,header_labels,parse_value
    from bs4 import BeautifulSoup
    top=get(f"{ETRN}/select/prefecture00.php")
    if top is None:return pd.DataFrame(),pd.DataFrame()
    prefs=sorted({int(p) for p in re.findall(r"prec_no=(\d{2})",top.text) if int(p)<99})
    stations=[]
    for p in prefs:
        page=get(f"{ETRN}/select/prefecture.php?prec_no={p}&block_no=&year=&month=&day=&view=",sleep=.3)
        if page is None:continue
        for s in parse_viewpoints(page.content.decode("utf-8","replace")):
            if s["elev"]>=250 and s["end_year"]>=2026:
                s.update(prec_no=p,sid="JMA"+str(s["block_no"]));stations.append(s)
    S=pd.DataFrame(stations).drop_duplicates("sid") if stations else pd.DataFrame(columns=["sid","lat","lon","elev"])
    days=sample_days()
    def one(st):
        rows=[]
        for day in days:
            p=get(f"{ETRN}/view/hourly_s1.php?prec_no={st.prec_no}&block_no={st.block_no}&year={day.year}&month={day.month}&day={day.day}&view=",tries=2,sleep=.35)
            if p is None:continue
            tab=BeautifulSoup(p.content.decode("utf-8","replace"),"html.parser").select_one("#tablefix1")
            if tab is None:continue
            labels,rs=header_labels(tab)
            vv=[i for i,x in enumerate(labels) if "視程" in x and "km" in x.lower()]
            wx=[i for i,x in enumerate(labels) if "天気" in x]
            if len(vv)!=1:continue
            for tr in rs:
                cells=tr.find_all(["td","th"])
                if len(cells)!=len(labels):continue
                hour=cells[0].get_text(strip=True)
                if not hour.isdigit() or int(hour) not in range(11,17):continue
                v,flag=parse_value(cells[vv[0]].get_text(strip=True))
                if not np.isfinite(v) or v<0 or flag not in ("",")"):continue
                w=""
                if len(wx)==1:
                    cell=cells[wx[0]];w=cell.get_text(strip=True)+" ".join(str(img.get("alt",""))+" "+str(img.get("title","")) for img in cell.find_all("img"))
                f=("霧" in w and "霧雨" not in w)
                y=1. if v<1 and f else 0. if v>=1 and not f else np.nan
                t=(day+pd.Timedelta(hours=int(hour)-9)).tz_localize("UTC")
                rows.append(dict(sid=st.sid,t=t,vis=v*1000,fog=y,cbh_agl=np.nan,report="JMA_hourly",wx=w))
        print("JMA",st.sid,len(rows),flush=True);return pd.DataFrame(rows)
    with ThreadPoolExecutor(4) as ex: a=list(ex.map(one,S.itertuples()))
    a=[x for x in a if len(x)]
    return S,pd.concat(a) if a else pd.DataFrame(columns=["sid","t","vis","fog","cbh_agl","report"])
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
    days=sample_days()
    def one(day):
        end=day+pd.Timedelta(days=1)
        params=[("network","JP__ASOS"),("data","all"),("year1",day.year),("month1",day.month),("day1",day.day),("year2",end.year),("month2",end.month),("day2",end.day),("tz","Etc/UTC"),("format","onlycomma"),("latlon","yes"),("elev","yes"),("missing","M"),("trace","T"),("direct","no"),("report_type",3),("report_type",4)]
        for host in (base,alt):
            try:
                rr=requests.get(host+"/cgi-bin/request/asos.py",params=params,timeout=100);rr.raise_for_status()
                a=pd.read_csv(io.StringIO(rr.text),comment="#",dtype=str)
                if not {"station","valid","vsby","skyc1","skyl1","wxcodes"}.issubset(a.columns):raise ValueError(str(list(a.columns)[:12]))
                a=a[a.station.isin(S.station)].copy();a["t"]=pd.to_datetime(a.valid,utc=True,errors="coerce");a=a[a.t.dt.hour.between(2,6)]
                vis=pd.to_numeric(a.vsby,errors="coerce")*1609.344
                wx=a.wxcodes.fillna("").str.upper();isfog=wx.str.contains(r"(?:^|\s)[+-]?(?:FZ)?FG(?:\s|$)",regex=True)
                # MIFG, BCFG and PRFG are not general station fog; ambiguous low visibility is excluded.
                fog=np.where((vis<1000)&isfog,1.,np.where((vis>=1000)&~isfog,0.,np.nan))
                layer=[]
                for k in range(1,5):
                    h=pd.to_numeric(a.get(f"skyl{k}",pd.Series(np.nan,index=a.index)),errors="coerce")*.3048
                    cv=a.get(f"skyc{k}",pd.Series("",index=a.index))
                    layer.append(h.where(cv.isin(["BKN","OVC"])&h.between(0,10000)))
                cb=pd.concat(layer,axis=1).min(axis=1)
                out=pd.DataFrame(dict(sid="IEM:"+a.station,t=a.t,vis=vis,fog=fog,cbh_agl=cb,report="METAR_IEM",source="IEM"))
                print("IEM",day.date(),len(out),"fog",int(out.fog.sum()),"CBH",int(out.cbh_agl.notna().sum()),flush=True);return out
            except Exception as e:print("IEM_FAIL",day.date(),host,str(e)[:160],flush=True)
        return pd.DataFrame()
    with ThreadPoolExecutor(3) as ex: q=list(ex.map(one,days))
    q=[x for x in q if len(x)]
    return S,pd.concat(q,ignore_index=True) if q else pd.DataFrame()
def prep():
    OUT.mkdir(exist_ok=True)
    s=station_meta()
    with ThreadPoolExecutor(6) as ex: a=list(ex.map(read_station,s.sid))
    a=[x for x in a if len(x)]
    o=pd.concat(a,ignore_index=True) if a else pd.DataFrame(columns=["sid","t","vis","fog","cbh_agl","report"])
    # Keep IEM as a separate supplementary airport cohort; do not count duplicate locations as distinct evidence.
    s=s[s.sid.isin(o.sid)].copy();s["source"]="NOAA";o["source"]="NOAA"
    iS,iO=iem_panel()
    if len(iO):
        iS=iS[iS.sid.isin(iO.sid)].copy()
        if len(s):
            dist,_=cKDTree(xyz(s.lat,s.lon)).query(xyz(iS.lat,iS.lon));iS=iS[dist*6371>2]
        iO=iO[iO.sid.isin(iS.sid)];iS["source"]="IEM";s=pd.concat([s,iS],ignore_index=True);o=pd.concat([o,iO],ignore_index=True)
    # JMA mountain visibility is not dependent on NOAA/IEM airport availability.
    try:
        jS,jO=jma_fallback()
        if len(jO):
            jS=jS[jS.sid.isin(jO.sid)].copy()
            if len(s):
                ds,_=cKDTree(xyz(s.lat,s.lon)).query(xyz(jS.lat,jS.lon));jS=jS[ds*6371>2]
            jO=jO[jO.sid.isin(jS.sid)].copy();jS["source"]="JMA";jO["source"]="JMA"
            s=pd.concat([s,jS],ignore_index=True);o=pd.concat([o,jO],ignore_index=True)
    except Exception as e:print("JMA_PANEL_FAIL",str(e)[:200],flush=True)
    s.to_csv(OUT/"stations.csv",index=False);o.to_csv(OUT/"obs.csv",index=False)
    print("STATIONS",len(s),"with reports",o.sid.nunique(),"rows",len(o),"fog",int(o.fog.sum()),"CBH",int(o.cbh_agl.notna().sum()),flush=True)
    if len(o):print("SOURCE_COUNTS",o.groupby("source").agg(rows=("sid","size"),sites=("sid","nunique"),fog=("fog","sum"),cbh=("cbh_agl","count")).to_string(),flush=True)
    if o.empty:print("NO matched-year observations; satellite retrieval schema audit only",flush=True)

def probe():
    OUT.mkdir(exist_ok=True); day=pd.Timestamp("2026-09-30")
    ks={p:ls(p,day) for p in PRODS};common=sorted(set.intersection(*(set(ks[p]) for p in PRODS)))
    print("PROBE_LIST",{p:len(v) for p,v in ks.items()},"common",len(common),flush=True)
    with ThreadPoolExecutor(8) as ex: ok=list(ex.map(corners,[ks["CloudMask"][g] for g in common]))
    chosen=[g for g,h in zip(common,ok) if h];print("PROBE_JAPAN",len(chosen),flush=True)
    if not chosen:raise RuntimeError("no co-located Japan granules")
    g=chosen[len(chosen)//2]; report={}
    for p in PRODS:
        with get(ks[p][g]) as f:
            report[p]={n:{"shape":v.shape,"attrs":attrs(v)} for n,v in f.items() if isinstance(v,h5py.Dataset) and v.ndim==2}
            print("PROBE_FIELDS",p,json.dumps(report[p]),flush=True)
    (OUT/"satellite_schema.json").write_text(json.dumps(report,indent=2))
def extraction(part):
    OUT.mkdir(exist_ok=True)
    days=sample_days()
    days=np.array_split(days,4)[part]
    st=pd.read_csv("inputs/stations.csv",dtype={"sid":str}); obs=pd.read_csv("inputs/obs.csv",dtype={"sid":str});obs.t=pd.to_datetime(obs.t,utc=True)
    st=st[st.sid.isin(obs.sid)].reset_index(drop=True)
    # Native swath pixels use land DEM nearest 500m grid cell (no fabricated marine elevations).
    q=np.load("p/px.npz"); dem=np.full((4400,5000),np.nan,np.float32);dem[q["i"],q["j"]]=q["z"]
    target=xyz(st.lat.to_numpy(),st.lon.to_numpy()); rows=[]; audit=[]; schema={}
    try:
        import xarray as xr
        era=xr.open_zarr("gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3",chunks=None,storage_options={"token":"anon"})
    except Exception as e: era=None;print("ERA unavailable",str(e)[:120],flush=True)
    era_cache={}
    def era_b(t,lat,lon):
        if era is None:return np.nan
        hour=t.round("h").tz_localize(None); key=str(hour)
        if key not in era_cache:
            try:
                x=era.sel(time=np.datetime64(hour)); era_cache[key]=(x.cloud_base_height.values,x.geopotential_at_surface.values)
            except Exception as e: print("ERA_MISSING",key,str(e)[:80],flush=True);era_cache[key]=None
        if era_cache[key] is None:return np.nan
        i=int(np.argmin(abs(era.latitude.values-lat)));j=int(np.argmin(abs(era.longitude.values-lon)))
        a,b=era_cache[key];v=float(a[i,j]+b[i,j]/9.80665)
        return v if np.isfinite(v) and a[i,j]>=0 and v<10000 else np.nan
    for day in days:
        try: ks={p:ls(p,day) for p in PRODS}
        except Exception as e: print("LIST_FAIL",day,str(e),flush=True);continue
        common=sorted(set.intersection(*(set(ks[p]) for p in PRODS)))
        with ThreadPoolExecutor(8) as ex: ok=list(ex.map(corners,[ks["CloudMask"][g] for g in common]))
        chosen=[g for g,h in zip(common,ok) if h]
        print("DAY",day,len(common),len(chosen),flush=True)
        for g in chosen:
            files=[]
            try:
                for p in PRODS:files.append(get(ks[p][g]))
                m,d,h,b=files
                if not schema:
                    schema={p:{n:attrs(v) for n,v in f.items() if isinstance(v,h5py.Dataset) and v.ndim==2} for p,f in zip(PRODS,files)}
                    (OUT/f"schema_{part}.json").write_text(json.dumps(schema,indent=1))
                A,L=arr(m["Latitude"]),arr(m["Longitude"]); Y=xyz(A,L)
                for f in (d,h,b):
                    if f["Latitude"].shape!=A.shape or not np.allclose(f["Latitude"][::32,::32],A[::32,::32],atol=.003,equal_nan=True) or not np.allclose(f["Longitude"][::32,::32],L[::32,::32],atol=.003,equal_nan=True):raise ValueError("granule geolocation mismatch")
                mask=arr(m["CloudMask"]);wat=arr(m["WatCloudProbability"])
                td=field(d,["CldOptDpth","CloudOpticalDepth","CloudOpticalThickness","CldOpticalDepth","CldOptDpthVis","CldOpticalThickness","COT","COD"],("optical",))
                rd=field(d,["CldEffRad","CloudEffectiveRadius","CloudParticleEffectiveRadius","CldEffRadius","CldEffRadVis","CldEffRad_2_2","CER","REF"],("effective","radius"))
                hd=field(h,["CldTopHght","CloudTopHeight","CloudTopHght"],("cloud","top","height"))
                unit(hd,["meter"," m","'m'"]);unit(rd,["micron","micrometer","micrometre","um","µm"]);unit(td,["1","unitless","dimensionless"])
                tau,r,top=arr(td),arr(rd),arr(hd)
                cb=arr(b["CldBaseHght"]);cb[arr(b["SummaryQC_Cloud_Base"])!=0]=np.nan
                print("FIELDS",td.name,rd.name,hd.name,"tau valid",int(((tau>.1)&(tau<=40)).sum()),"water percentiles",np.nanpercentile(wat,[10,50,90]).tolist(),flush=True)
                # Probability representation: accept only validated native [0,1], or percent units explicitly.
                if "%" in str(m["WatCloudProbability"].attrs.get("units","")):wat/=100
                nad=Y[:,1599:1601].mean(1);nad/=np.linalg.norm(nad,axis=1,keepdims=True)
                ang=np.arccos(np.clip((Y*nad[:,None]).sum(-1),-1,1));vz=np.degrees(np.arctan2(np.sin(ang),np.cos(ang)-6371/7205))
                region=(A>=24)&(A<=46)&(L>=122)&(L<=147)&(vz<30)&np.isfinite(A)&np.isfinite(L)
                flat=np.flatnonzero(region); tree=cKDTree(Y.reshape(-1,3)[flat])
                dist,near=tree.query(target,distance_upper_bound=1.5/6371)
                ii=np.clip(((46-A)/.005).astype(int),0,4399);jj=np.clip(((L-122)/.005).astype(int),0,4999);z=dem[ii,jj]
                water=(mask>=2)&(mask<=3)&(wat>=.8)&(wat<=1)&(tau>.1)&(tau<=40)&(r>=2)&(r<=60)&(top>=0)&(top<=6000)&np.isfinite(z)
                # Pixel coordinates preserved, local neighbors taken within 12 km.
                t=pd.Timestamp(datetime.strptime(g[2:16],"%Y%m%d%H%M%S"),tz="UTC")
                for k in np.flatnonzero(np.isfinite(dist)):
                    s=st.iloc[k]; ix=flat[near[k]]; a,c=np.unravel_index(ix,A.shape)
                    obs1=obs[obs.sid==s.sid]; delta=(obs1.t-t).abs(); match=obs1.loc[delta.idxmin()] if len(delta) and delta.min()<=pd.Timedelta(minutes=30) else None
                    if match is None:continue
                    base=dog=np.nan; top1=float(top[a,c]); clear=mask[a,c] in (0,1)
                    valid=bool(water[a,c])
                    if valid:
                        base=float(micro(tau[a,c],r[a,c],top1))
                        ix2=flat[tree.query_ball_point(Y[a,c],12/6371)]
                        zz=z.ravel()[ix2];tt=tau.ravel()[ix2]
                        w=water.ravel()[ix2]&(np.abs(top.ravel()[ix2]-top1)<=350)&np.isfinite(zz)
                        dog=hinge(zz[w],tt[w])
                    zst=float(s.elev)
                    def sc(bb):return -10000. if clear else min(zst-bb,top1-zst) if valid and np.isfinite(bb) else np.nan
                    eb=era_b(t,float(s.lat),float(s.lon)) if valid else np.nan
                    ob=float(cb[a,c]) if -1000<cb[a,c]<10000 and cb[a,c]<=top1+100 else np.nan
                    rows.append(dict(sid=s.sid,lat=s.lat,lon=s.lon,elev=zst,t=str(t),obs_t=str(match.t),granule=g,
                        distance_km=dist[k]*6371,vza=float(vz[a,c]),mask=float(mask[a,c]),water_valid=valid,
                        terrain=float(z[a,c]),tau=float(tau[a,c]),radius=float(r[a,c]),cth=top1,
                        dogma=dog,micro=base,micro_f03=float(micro(tau[a,c],r[a,c],top1,.3)) if valid else np.nan,micro_f1=float(micro(tau[a,c],r[a,c],top1,1.)) if valid else np.nan,
                        noaa=ob,era=eb,lowcloud=-10000. if clear else min(3000-top1,top1-zst) if valid else np.nan,
                        dogma_score=sc(dog),micro_score=sc(base),noaa_score=sc(ob),era_score=sc(eb),
                        fog=match.fog,visibility=match.vis,cbh_obs=float(match.cbh_agl)+zst if pd.notna(match.cbh_agl) else np.nan,report=match.report,source=match.get("source","unknown")))
                audit.append(dict(granule=g,status="ok",rows=len(rows)))
            except Exception as e: print("GRANULE_FAIL",g,type(e).__name__,str(e)[:500],flush=True);audit.append(dict(granule=g,status=type(e).__name__+":"+str(e)[:300]))
            finally:
                for f in files:f.close()
        pd.DataFrame(rows).to_csv(OUT/f"rows_{part}.csv",index=False)
        pd.DataFrame(audit).to_csv(OUT/f"audit_{part}.csv",index=False)
    if not (OUT/f"rows_{part}.csv").exists():pd.DataFrame(rows).to_csv(OUT/f"rows_{part}.csv",index=False)
    print("EXTRACT",part,len(rows),flush=True)
def scoring():
    OUT.mkdir(exist_ok=True); paths=list(Path("parts").rglob("rows_*.csv")); a=[]
    for p in paths:
        try:a.append(pd.read_csv(p,dtype={"sid":str}))
        except pd.errors.EmptyDataError:pass
    if not a or not sum(len(x) for x in a):
        (OUT/"summary.json").write_text(json.dumps({"status":"NO_MATCHED_OBSERVATIONS","parts":len(paths)}));return
    d=pd.concat(a).sort_values("distance_km").drop_duplicates(["sid","obs_t"])
    d.to_csv(OUT/"matched.csv",index=False)
    rows=[]
    for name,sub in [("mountain",d[d.elev>=500]),("mid",d[d.elev.between(250,499.999)]),("all",d)]+[(str(k),v) for k,v in d.groupby("source")]:
        for task,truth,models in [("base","cbh_obs",["dogma","micro","noaa","era"]),("fog","fog",["lowcloud","dogma_score","micro_score","noaa_score","era_score"])]:
            sample=sub[sub[truth].notna()].copy()
            for support in ["individual","common"]:
                common=sample.dropna(subset=models) if support=="common" else sample
                for m in models:
                    x=common.dropna(subset=[m]);y=x[truth].to_numpy();p=x[m].to_numpy()
                    row=dict(group=name,task=task,model=m,support=support,n=len(x),total=len(sample),sites=x.sid.nunique())
                    if task=="base" and len(x):
                        row.update(mae=np.mean(abs(p-y)),bias=np.mean(p-y))
                    if task=="fog" and len(x):
                        row.update(positives=int(y.sum()),pred_positive=int((p>=0).sum()))
                        if sum(y)>=10 and sum(1-y)>=10 and x.sid.nunique()>=3:
                            yh=p>=0; row.update(ap=average_precision_score(y,p),auc=roc_auc_score(y,p),kappa=cohen_kappa_score(y,yh),pod=float(yh[y==1].mean()),far=float((y[yh]==0).mean()) if yh.any() else np.nan)
                            z=x.assign(pred=yh).groupby("sid").agg(n=("fog","size"),obs=("fog","mean"),pred=("pred","mean"));z=z[z.n>=10]
                            if len(z)>=5 and z.obs.nunique()>1 and z.pred.nunique()>1: row["rank"]=spearmanr(z.obs,z.pred).statistic
                    rows.append(row)
    # Pairwise common support, independent of other competitors. Bootstrap dates and sites separately.
    comparisons=[];rng=np.random.default_rng(20261226)
    for group,sub in [("mountain",d[d.elev>=500]),("mid",d[d.elev.between(250,499.999)]),("all",d)]+[(str(k),v) for k,v in d.groupby("source")]:
        for truth,models,base_models in [("cbh_obs",["dogma","micro"],["noaa","era"]),("fog",["dogma_score","micro_score"],["lowcloud","noaa_score","era_score"])]:
            for m in models:
                for b in base_models:
                    x=sub.dropna(subset=[truth,m,b]).copy(); y=x[truth].to_numpy()
                    if not len(x):continue
                    pp=x[m].to_numpy();bb=x[b].to_numpy()
                    if truth=="fog" and (y.sum()<10 or (1-y).sum()<10 or x.sid.nunique()<3):continue
                    metric=lambda i: float(np.mean(abs(pp[i]-y[i]))-np.mean(abs(bb[i]-y[i]))) if truth=="cbh_obs" else float(average_precision_score(y[i],pp[i])-average_precision_score(y[i],bb[i])) if 0<y[i].sum()<len(i) else np.nan
                    row=dict(group=group,target=truth,model=m,baseline=b,n=len(x),sites=x.sid.nunique(),delta=metric(np.arange(len(x))))
                    for block in ["sid","date"]:
                        x["date"]=x.t.str[:10];groups=list(x.groupby(block).indices.values()); vals=[]
                        if len(groups)>=5:
                            for _ in range(300):
                                ids=np.concatenate([groups[k] for k in rng.integers(0,len(groups),len(groups))]);vals.append(metric(ids))
                            if np.isfinite(vals).sum()>=100:row[block+"_lo"],row[block+"_hi"]=np.nanquantile(vals,[.025,.975])
                    comparisons.append(row)
    pd.DataFrame(comparisons).to_csv(OUT/"paired.csv",index=False)
    scores=pd.DataFrame(rows);scores.to_csv(OUT/"scores.csv",index=False); print(scores.to_string(index=False),flush=True)
    summary=dict(status="scored_descriptive",rows=len(d),sites=d.sid.nunique(),mountain_sites=d[d.elev>=500].sid.nunique(),camera_truth="pending blinded annotation",warning="coverage and sparse positives; no inferential claims")
    (OUT/"summary.json").write_text(json.dumps(summary))
def camera():
    from PIL import Image,ImageDraw
    OUT.mkdir(exist_ok=True); dest=OUT/"camera_review";dest.mkdir(exist_ok=True)
    rows=[]
    for tar in sorted(Path("camera_archives").glob("*.tar")):
        with tarfile.open(tar) as f:
            for m in f.getmembers():
                if not m.isfile() or not m.name.endswith(".jpg"):continue
                match=re.search(r"img/([^/]+)/\d{8}/(\d{14})\.jpg$",m.name)
                if not match:continue
                cam,shot=match.groups(); hour=int(shot[8:10])
                if not 9<=hour<=16:continue
                id=hashlib.sha256((cam+shot).encode()).hexdigest()[:12]
                rows.append((cam,shot,id,tar,m.name))
    selected=pd.DataFrame(rows,columns=["cam","shot","id","archive","member"]).drop_duplicates("id")
    if len(selected):
        selected["date"]=selected.shot.str[:8]
        selected=selected.sort_values("id").groupby(["cam","date"]).head(2).sort_values(["cam","shot"])
        for i,row in enumerate(selected.itertuples()):
            with tarfile.open(row.archive) as f:
                img=Image.open(f.extractfile(row.member)).convert("RGB");img.thumbnail((480,480));img.save(dest/f"{row.id}.jpg")
        selected=selected[["cam","shot","id"]].copy()
    else: selected=pd.DataFrame(columns=["cam","shot","id"])
    for c in ["target_lat","target_lon","target_elev_m","visibility_label","cloud_base_lower_m","cloud_base_upper_m","quality","reviewer"]:selected[c]=""
    selected.to_csv(OUT/"camera_labels_BLIND.csv",index=False)
    print("BLIND_IMAGES",len(selected),"cameras",selected.cam.nunique(),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=["test","prep","extract","score","camera","probe"]);p.add_argument("--part",type=int,default=0);a=p.parse_args()
    {"test":test,"prep":prep,"extract":lambda:extraction(a.part),"score":scoring,"camera":camera,"probe":probe}[a.mode]()
