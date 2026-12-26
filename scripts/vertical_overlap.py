import requests,h5py,os,zipfile,fsspec,traceback,numpy as np
def get(rec):
    return requests.get(f"https://zenodo.org/api/records/{rec}",timeout=35).json()["files"]
def download(x,dest):
    r=requests.get(x["links"]["self"],stream=True,timeout=80)
    r.raise_for_status()
    with open(dest,"wb") as f:
        for b in r.iter_content(1024**2):f.write(b)
    assert os.path.getsize(dest)==x["size"]
import pandas as pd
from pathlib import Path
out=Path("overlap");out.mkdir(exist_ok=True)
x=next(x for x in get(12768877) if x["key"]=="radarlidar_monthly_5x5.zip")
download(x,"data.zip")
rows=[]
with zipfile.ZipFile("data.zip") as z:
    for member in z.namelist():
        if not member.endswith(".nc"):continue
        month=Path(member).name[:7]
        if month[5:] not in ["05","06","07","08","09","10"]:continue
        with h5py.File(z.extract(member)) as h:
            assert list(h['type'][:].view('S12').ravel())==[b'any',b'thick',b'high',b'middle',b'low',b'uniquehigh',b'uniquemiddle',b'uniquelow']
            counts=h['cloud_counts_in_column'][:,0].astype(float)
            denom=h['total_counts_in_column'][:,0]
            for i,lat in enumerate(h['lat'][:]):
                if not 25<=lat<=50:continue
                for j,lon in enumerate(h['lon'][:]):
                    if not 120<=lon<=150:continue
                    n=denom[[0,2,4,6],i,j]
                    if n.min()<100 or n.max()!=n.min():continue
                    any_,high,low,mid=counts[[0,2,4,6],i,j]
                    joint=high+low+mid-any_
                    if high>=20 and 0<=joint<=min(high,low):
                        rows.append([month,lat,lon,n[0],any_,high,low,mid,joint])
a=pd.DataFrame(rows,columns="ym lat lon n any high low middle_only joint".split())
print(len(a),a.ym.nunique(),a.high.sum(),a.joint.sum(),a.joint.sum()/a.high.sum())
assert len(a)>50
a.to_csv(out/"monthly.csv",index=False)
