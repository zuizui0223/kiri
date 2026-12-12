"""Public Himawari archive inventory and optional calibrated HSD extraction."""
import argparse, datetime as dt, json, pathlib, re, urllib.request, urllib.parse
import xml.etree.ElementTree as ET

def list_scan(time):
    h9 = time >= dt.datetime(2022,12,13,5,tzinfo=dt.timezone.utc)
    bucket = "noaa-himawari9" if h9 else "noaa-himawari8"
    base = f"https://{bucket}.s3.amazonaws.com/"
    prefix=time.strftime("AHI-L1b-FLDK/%Y/%m/%d/%H%M/")
    items=[]; token=None
    while True:
        q={"list-type":"2","prefix":prefix}
        if token: q["continuation-token"]=token
        with urllib.request.urlopen(base+"?"+urllib.parse.urlencode(q),timeout=60) as r:
            root=ET.fromstring(r.read())
        ns={"s":"http://s3.amazonaws.com/doc/2006-03-01/"}
        for c in root.findall("s:Contents",ns):
            items.append({"key":c.findtext("s:Key",namespaces=ns),
                          "bytes":int(c.findtext("s:Size",namespaces=ns))})
        token=root.findtext("s:NextContinuationToken",namespaces=ns)
        if not token: break
    if not items: raise RuntimeError(f"No files for {bucket}/{prefix}")
    return base, items

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--time",required=True,help="10-min UTC scan time, ISO 8601")
    p.add_argument("--out",required=True)
    p.add_argument("--bands",default="B07,B13,B15")
    p.add_argument("--segments",default="2,3,4",help="full disk segment numbers; verify AOI coverage")
    p.add_argument("--bbox",default="138.0,36.0,139.5,37.5",help="west,south,east,north")
    p.add_argument("--extract",action="store_true")
    a=p.parse_args()
    t=dt.datetime.fromisoformat(a.time.replace("Z","+00:00"))
    if t.tzinfo is None: raise ValueError("timezone required")
    t=t.astimezone(dt.timezone.utc)
    if t.minute%10 or t.second or t.microsecond: raise ValueError("10-minute scan boundary required")
    bands=a.bands.split(","); segs={int(s) for s in a.segments.split(",")}
    out=pathlib.Path(a.out); out.mkdir(parents=True,exist_ok=True)
    base,items=list_scan(t)
    selected=[]
    for item in items:
        m=re.search(r"_(B\d\d)_FLDK_R\d+_S(\d\d)\d\d\.DAT(?:\.bz2)?$",item["key"],re.I)
        if m and m.group(1) in bands and int(m.group(2)) in segs:
            selected.append(item)
    if len(selected)!=len(bands)*len(segs): raise RuntimeError("incomplete selected band/segment inventory")
    manifest={"time_utc":t.isoformat(),"source":base,"files":selected,
              "bytes":sum(x["bytes"] for x in selected),"status":"inventory_only"}
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2))
    print(json.dumps(manifest,indent=2))
    if not a.extract:return
    from satpy import Scene
    from pyresample.geometry import AreaDefinition
    from pyproj import Transformer
    import rasterio
    from rasterio.transform import from_bounds
    import numpy as np
    import math
    raw=out/"raw";raw.mkdir(exist_ok=True)
    paths=[]
    for item in selected:
        path=raw/pathlib.Path(item["key"]).name
        if not path.exists() or path.stat().st_size!=item["bytes"]:
            tmp=path.with_suffix(path.suffix+".partial")
            urllib.request.urlretrieve(base+urllib.parse.quote(item["key"],safe="/"),tmp)
            if tmp.stat().st_size!=item["bytes"]:raise RuntimeError("download size mismatch")
            tmp.replace(path)
        paths.append(str(path))
    w,s,e,n=map(float,a.bbox.split(","))
    epsg=32600+int(((w+e)/2+180)//6)+1
    tr=Transformer.from_crs(4326,epsg,always_xy=True)
    xy=[tr.transform(lon,lat) for lon in (w,e) for lat in (s,n)]
    xmin=math.floor(min(x[0] for x in xy)/2000)*2000
    ymin=math.floor(min(x[1] for x in xy)/2000)*2000
    xmax=math.ceil(max(x[0] for x in xy)/2000)*2000
    ymax=math.ceil(max(x[1] for x in xy)/2000)*2000
    width=int((xmax-xmin)/2000); height=int((ymax-ymin)/2000)
    area=AreaDefinition("pilot","Pilot","utm",f"EPSG:{epsg}",width,height,(xmin,ymin,xmax,ymax))
    sc=Scene(reader="ahi_hsd",filenames=paths)
    sc.load(bands)
    sub=sc.resample(area,resampler="nearest",radius_of_influence=5000)
    coverage={}
    with rasterio.open(out/"ahi_features.tif","w",driver="GTiff",width=width,height=height,
                      count=len(bands),dtype="float32",crs=f"EPSG:{epsg}",
                      transform=from_bounds(xmin,ymin,xmax,ymax,width,height),
                      nodata=np.nan,compress="deflate") as dst:
        for i,b in enumerate(bands,1):
            ar=np.asarray(sub[b].values,dtype="float32")
            coverage[b]=float(np.isfinite(ar).mean())
            dst.write(ar,i);dst.set_band_description(i,b)
            dst.update_tags(i,units=str(sub[b].attrs.get("units","unknown")))
    if min(coverage.values())<0.95:
        raise RuntimeError(f"insufficient coverage: {coverage}; choose more segments")
    manifest.update(status="calibrated_radiances_resampled_not_fog",
                    output_grid_m=2000,coverage=coverage,parallax_corrected=False)
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2))
if __name__=="__main__": main()
