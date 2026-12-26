import requests,h5py,os,zipfile,fsspec,traceback,numpy as np
def get(rec):
    return requests.get(f"https://zenodo.org/api/records/{rec}",timeout=35).json()["files"]
def download(x,dest):
    r=requests.get(x["links"]["self"],stream=True,timeout=80)
    r.raise_for_status()
    with open(dest,"wb") as f:
        for b in r.iter_content(1024**2):f.write(b)
    assert os.path.getsize(dest)==x["size"]
import os
from pathlib import Path
out=Path("data");out.mkdir(exist_ok=True)
for product in ["AC__TC__2B","CPR_FMR_2A","CPR_TC__2A"]:
    try:
        r=requests.get("https://catalog.maap.eo.esa.int/catalogue/search",params={"collections":"EarthCAREL2Validated_MAAP","filter":f"productType = '{product}'","filter-lang":"cql2-text","bbox":"129,30,145,45","datetime":"2025-05-01T00:00:00Z/2025-10-31T23:59:59Z","limit":3},timeout=35)
        print(product,r.status_code,r.text[:180])
        for ex in r.json()["features"][:1]:
            print(ex["id"],list(ex["assets"]))
            for a in ex["assets"].values():
                url=a["href"]
                if url.endswith(".h5"):
                    with requests.get(url,stream=True,timeout=40) as test: print("HDF status",test.status_code,test.headers.get("Content-Type"))
    except Exception:traceback.print_exc()
x=next(x for x in get(12768877) if x["key"]=="radarlidar_monthly_5x5.zip")
download(x,"x.zip")
with zipfile.ZipFile("x.zip") as z:
    print(z.namelist()[:6])
    path=next(k for k in z.namelist() if k.endswith((".nc",".nc4")))
    import shutil
    shutil.copy(z.extract(path),out/"sample.nc")
    with h5py.File(out/"sample.nc") as ds:
        for k,v in ds.items():print(k,v.shape,v[...].ravel()[:10])
