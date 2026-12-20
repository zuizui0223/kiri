"""Nominal-time calibrated Himawari-9 thermal observations. Selection independent of fog."""
from pathlib import Path
import sys, hashlib, subprocess, tempfile
import numpy as np
import pandas as pd
import rasterio as rio
from pyproj import Transformer
OUT=Path("out");OUT.mkdir(exist_ok=True)
d=pd.read_csv("air/sample.csv.gz",parse_dates=["utc"])
allowed=set("RJFF RJFO RJFR RJFS RJFT RJFU RJFK RJFM RJFC RJFG RJFE RJDB RJDT RJFY RJFZ RJFN RJFA".split())
assert set(d.station)<=allowed
# Half of all nominal slots, selected by a fixed hash, not observed weather.
slots=[t for t in sorted(d.utc.unique()) if int(hashlib.sha256(str(t).encode()).hexdigest()[:8],16)%2==0]
slots=slots[int(sys.argv[1])::int(sys.argv[2])]
rows=[]; ledger=[]
for t in slots:
    t=pd.Timestamp(t)
    q=d[d.utc.eq(t)][["station","utc","lon","lat"]].copy()
    r=dict(utc=str(t),n=len(q),status="failed")
    try:
        with tempfile.TemporaryDirectory() as tmp:
            cmd=[sys.executable,"scripts/mountain_step1_ahi_extract.py","--time",t.strftime("%Y-%m-%dT%H:%M:%SZ"),
                 "--bbox","128.4,29.8,132.4,34.2","--out",tmp,"--extract"]
            subprocess.run(cmd,check=True,timeout=220)
            with rio.open(Path(tmp)/"ahi_features.tif") as f:
                tr=Transformer.from_crs(4326,f.crs,always_xy=True)
                x,y=tr.transform(q.lon.values,q.lat.values)
                vals=np.array(list(f.sample(zip(x,y))))
                assert list(f.descriptions)==["B07","B13","B15"]
                for i,b in enumerate(f.descriptions):
                    q[b]=np.where((vals[:,i]>=150)&(vals[:,i]<=360),vals[:,i],np.nan)
                r["valid"]=int(q[["B07","B13","B15"]].notna().all(axis=1).sum())
            rows.append(q);r["status"]="ok"
    except Exception as e:r["error"]=repr(e)[:240]
    ledger.append(r)
    pd.DataFrame(ledger).to_csv(OUT/"ahi_ledger.csv",index=False)
    if rows:pd.concat(rows,ignore_index=True).to_csv(OUT/"ahi.csv.gz",index=False)
    print(r,flush=True)
if not rows:raise RuntimeError("no valid Himawari scans")
