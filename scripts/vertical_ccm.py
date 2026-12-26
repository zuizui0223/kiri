import requests,h5py,os,zipfile,fsspec,traceback,numpy as np
def get(rec):
    return requests.get(f"https://zenodo.org/api/records/{rec}",timeout=35).json()["files"]
def download(x,dest):
    r=requests.get(x["links"]["self"],stream=True,timeout=80)
    r.raise_for_status()
    with open(dest,"wb") as f:
        for b in r.iter_content(1024**2):f.write(b)
    assert os.path.getsize(dest)==x["size"]
from pathlib import Path
import sys,time
rec=10552039
files=sorted(get(rec),key=lambda x:x["key"])
name=sys.argv[1]
x=files[int(name)]
print("Orbit",x["key"],x["size"])
Path("orbit").mkdir(exist_ok=True)
path="orbit/"+x["key"]
url="https://zenodo.org/records/10552039/files/"+x["key"]+"?download=1"
r=requests.get(url,stream=True,timeout=90)
r.raise_for_status()
started=time.time()
with open(path,"wb") as dest:
    for b in r.iter_content(1024**2):
        dest.write(b)
        if dest.tell()%(30*1024**2)==0:print(dest.tell(),time.time()-started)
assert x["size"]==os.path.getsize(path)
import hashlib
assert hashlib.md5(open(path,"rb").read()).hexdigest()==x["checksum"].split(":")[1]
with h5py.File(path) as f:
    def show(k,v):
        if isinstance(v,h5py.Dataset):
            print("VAR",k,v.shape,str(dict(v.attrs))[:95])
            if k.lower().split("/")[-1] in ["lat","lon","latitude","longitude"]:print("COORD",v[...].ravel()[::2000][:36])
    f.visititems(show)
